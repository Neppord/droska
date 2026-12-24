use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use droska_infer::error::InferError;
use droska_infer::generate::{ChatSession, SamplingConfig, TurnOutput};
use droska_infer::model::Qwen4Model;
use droska_infer::serve::{ClientRequest, ServerEvent, TurnErrorKind, TurnStats};
use droska_infer::tokenizer::{
    ChatMessage, ParsedAssistantResponse, Qwen4Tokenizer, ReasoningEffort,
};
use droska_protocol::{
    MikadoStartExperimentOutput, ToolBackendKind, ToolDescriptor, ToolError,
};
use droska_tools::{ToolRegistry, WizardExecutor, WizardToolRequest, sim};
use serde_json::{Map, Value};

use crate::error::AgentError;
use crate::openai::{OpenAiChatBackend, OpenAiClient};
use crate::pi_backend::{PiBackend, PiConfig};
use crate::requester::{
    GateRevisionOutcome, MikadoRequester, PrerequisiteDiscoveryOutput,
    run_gate_revision_with_backend, run_prerequisite_discovery_with_backend,
    run_requester_with_backend,
};
use crate::verifier::{VerificationOutcome, SimVerifier, run_verifier_for_event_loop_with_backend};
use crate::shared_model::SharedQwen4;
use crate::executor::{
    agent_err_to_tool_err, execute_multi_shot_wizard_tool_with_backend,
    execute_single_shot_wizard_tool_with_backend,
};

const MAX_PARSE_RETRIES: usize = 2;

pub(crate) fn schema_tool_names(schemas: &[Value]) -> Vec<String> {
    schemas
        .iter()
        .filter_map(|s| {
            s.get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| s.get("name"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .collect()
}

pub(crate) fn unknown_tool_hint(tool_name: &str, allowed_tools: &[String]) -> String {
    format!(
        "Unknown tool '{tool_name}'. Allowed tools: {}. Use `<function=NAME>` with `<parameter=KEY>\\nVALUE\\n</parameter>` tags.",
        allowed_tools.join(", ")
    )
}

fn finish_turn_with_retry<S, G, A, P>(
    state: &mut S,
    allowed_tools: &[String],
    mut generate: G,
    mut append_correction: A,
    mut parse: P,
) -> Result<ParsedAssistantResponse, AgentError>
where
    G: FnMut(&mut S) -> Result<TurnOutput, InferError>,
    A: FnMut(&mut S, &str) -> Result<(), InferError>,
    P: FnMut(&[u32]) -> Result<ParsedAssistantResponse, InferError>,
{
    for attempt in 0..=MAX_PARSE_RETRIES {
        let turn = generate(state)?;
        if turn.aborted_loop {
            if attempt < MAX_PARSE_RETRIES {
                eprintln!(
                    "\n[qwen4] aborted repetition loop after {} tokens; requesting retry {}/{MAX_PARSE_RETRIES}",
                    turn.generated_ids.len(),
                    attempt + 1
                );
                let mut msg = "Your previous response entered a repetition loop and was aborted. \
                    Stop repeating and emit a single concise, valid response or tool call using:\n\
                    <tool_call>\n<function=TOOL_NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>"
                    .to_owned();
                if !allowed_tools.is_empty() {
                    msg.push_str(&format!("\nAllowed tools: {}", allowed_tools.join(", ")));
                }
                append_correction(state, &msg)?;
                continue;
            }
            return Err(AgentError::ContractViolation(
                "local Qwen4 entered a repetition loop".to_owned(),
            ));
        }
        if turn.stop_token.is_none() {
            return Err(AgentError::ContractViolation(
                "local Qwen4 response hit max_tokens before stop token".to_owned(),
            ));
        }
        match parse(&turn.generated_ids) {
            Ok(parsed) => return Ok(parsed),
            Err(InferError::Tokenizer(err)) if attempt < MAX_PARSE_RETRIES => {
                eprintln!(
                    "\n[qwen4] malformed response ({err}); requesting retry {}/{MAX_PARSE_RETRIES}",
                    attempt + 1
                );
                let mut msg = format!(
                    "Your previous response had a formatting error ({err}). \
                     Re-emit your response using valid tool-call XML:\n\
                     <tool_call>\n<function=TOOL_NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>"
                );
                if !allowed_tools.is_empty() {
                    msg.push_str(&format!("\nAllowed tools: {}", allowed_tools.join(", ")));
                }
                append_correction(state, &msg)?;
            }
            Err(err) => return Err(err.into()),
        }
    }
    unreachable!("loop returns on final attempt")
}

/// One serialized tool execution result paired back to its optional model call ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResultMessage {
    pub call_id: Option<String>,
    pub content: String,
}

/// Unified single- and multi-turn chat backend for wizard tools, Verifier, and Requester.
pub trait ChatBackend {
    fn start_turn(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError>;

    fn continue_with_tool_results(
        &mut self,
        results: &[ToolResultMessage],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError>;

    fn continue_with_user_message(
        &mut self,
        message: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError>;
}

struct LiveStatsWriter {
    path: Option<PathBuf>,
}

impl LiveStatsWriter {
    fn from_env() -> Self {
        Self {
            path: std::env::var_os("DROSKA_STATS_FILE")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        pp_tokens: usize,
        pp_ms: f64,
        tg_tokens: usize,
        tg_ms: f64,
        queue_ms: f64,
        draft_steps: usize,
        draft_proposed: usize,
        draft_accepted: usize,
    ) {
        let Some(path) = &self.path else {
            return;
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let body = serde_json::json!({
            "pp_tokens": pp_tokens,
            "pp_ms": pp_ms,
            "tg_tokens": tg_tokens,
            "tg_ms": tg_ms,
            "queue_ms": queue_ms,
            "draft_steps": draft_steps,
            "draft_proposed": draft_proposed,
            "draft_accepted": draft_accepted,
        })
        .to_string();
        let mut tmp_os = path.as_os_str().to_owned();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);
        if std::fs::write(&tmp_path, body).is_ok() {
            let _ = std::fs::rename(&tmp_path, path);
        }
    }

    fn clear(&self) {
        if let Some(path) = &self.path {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Local Qwen4 backend preserving KV/GDN/PLE state across turns via [`ChatSession`].
pub struct Qwen4ChatBackend<'a> {
    model: &'a Qwen4Model,
    tokenizer: &'a Qwen4Tokenizer,
    session: Option<ChatSession<'a>>,
    effort: ReasoningEffort,
    max_tokens: usize,
    sampling: SamplingConfig,
    tools: Vec<Value>,
    allowed_tool_names: Vec<String>,
    live_stats: LiveStatsWriter,
}

impl Drop for Qwen4ChatBackend<'_> {
    fn drop(&mut self) {
        self.live_stats.clear();
    }
}

impl<'a> Qwen4ChatBackend<'a> {
    pub fn new(
        model: &'a Qwen4Model,
        tokenizer: &'a Qwen4Tokenizer,
        effort: ReasoningEffort,
        max_tokens: usize,
        temperature: Option<f32>,
    ) -> Self {
        let sampling = SamplingConfig::qwen4_with_temperature(effort, temperature);
        Self {
            model,
            tokenizer,
            session: None,
            effort,
            max_tokens,
            sampling,
            tools: Vec::new(),
            allowed_tool_names: Vec::new(),
            live_stats: LiveStatsWriter::from_env(),
        }
    }

    fn finish_turn(
        &self,
        session: &mut ChatSession<'a>,
        pp_tokens: &mut usize,
        pp_elapsed_ms: &mut f64,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let mut state = (session, pp_tokens, pp_elapsed_ms);
        finish_turn_with_retry(
            &mut state,
            &self.allowed_tool_names,
            |(s, pending_toks, pending_ms)| {
                let pp_toks = **pending_toks;
                let pp_ms = **pending_ms;
                let turn = s.generate_turn_with_progress(
                    self.max_tokens,
                    &self.sampling,
                    &mut *on_chunk,
                    |p| {
                        self.live_stats.write(
                            pp_toks,
                            pp_ms,
                            p.tg_tokens,
                            p.tg_ms,
                            0.0,
                            p.draft_steps,
                            p.draft_proposed,
                            p.draft_accepted,
                        );
                    },
                )?;
                **pending_toks = 0;
                **pending_ms = 0.0;
                let pp_tps = if pp_ms > 0.0 {
                    (pp_toks as f64) * 1000.0 / pp_ms
                } else {
                    0.0
                };
                let tg_toks = turn.generated_ids.len() + usize::from(turn.stop_token.is_some());
                let tg_tps = if turn.decode_ms > 0.0 {
                    (tg_toks as f64) * 1000.0 / turn.decode_ms
                } else {
                    0.0
                };
                let pld_suffix = if turn.draft_proposed > 0 {
                    let mean_accept = if turn.draft_steps > 0 {
                        (turn.draft_accepted as f64) / (turn.draft_steps as f64)
                    } else {
                        0.0
                    };
                    format!(
                        " | pld={}/{} ({} hits, avg {:.2})",
                        turn.draft_accepted, turn.draft_proposed, turn.draft_steps, mean_accept
                    )
                } else {
                    String::new()
                };
                eprintln!(
                    "\n[qwen4] pp={pp_toks} tok ({pp_tps:.1} tok/s, {pp_ms:.0}ms) | tg={tg_toks} tok ({tg_tps:.1} tok/s, {:.0}ms){pld_suffix}",
                    turn.decode_ms
                );
                self.live_stats.clear();
                Ok(turn)
            },
            |(s, pending_toks, pending_ms), msg| {
                let suffix = self.tokenizer.encode_user_turn_suffix(msg, self.effort)?;
                let prior_toks = **pending_toks;
                let prior_ms = **pending_ms;
                let ms = s.append_tokens_with_progress(&suffix, |p| {
                    self.live_stats.write(
                        prior_toks + p.pp_tokens,
                        prior_ms + p.pp_ms,
                        0,
                        0.0,
                        0.0,
                        0,
                        0,
                        0,
                    );
                })?;
                **pending_toks += suffix.len();
                **pending_ms += ms;
                self.live_stats
                    .write(**pending_toks, **pending_ms, 0, 0.0, 0.0, 0, 0, 0);
                Ok(())
            },
            |ids| {
                self.tokenizer
                    .parse_generated_turn_with_tools(ids, self.effort, &self.tools)
            },
        )
    }
}

impl ChatBackend for Qwen4ChatBackend<'_> {
    fn start_turn(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        self.tools = tools.to_vec();
        self.allowed_tool_names = schema_tool_names(tools);
        let mut session = ChatSession::new(self.model, self.tokenizer, None)?;
        let msgs = [
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_prompt),
        ];
        let prompt_ids = self
            .tokenizer
            .encode_chat(&msgs, tools, true, self.effort, true)?;
        let mut pp_tokens = prompt_ids.len();
        let mut pp_ms = session.append_tokens_with_progress(&prompt_ids, |p| {
            self.live_stats
                .write(p.pp_tokens, p.pp_ms, 0, 0.0, 0.0, 0, 0, 0);
        })?;
        self.live_stats
            .write(pp_tokens, pp_ms, 0, 0.0, 0.0, 0, 0, 0);
        let parsed = self.finish_turn(&mut session, &mut pp_tokens, &mut pp_ms, on_chunk)?;
        self.session = Some(session);
        Ok(parsed)
    }

    fn continue_with_tool_results(
        &mut self,
        results: &[ToolResultMessage],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let mut session = self.session.take().ok_or_else(|| {
            AgentError::ContractViolation(
                "continue_with_tool_results called before start_turn".to_owned(),
            )
        })?;
        let outputs: Vec<&str> = results.iter().map(|r| r.content.as_str()).collect();
        let res = self
            .tokenizer
            .encode_tool_turns_suffix(&outputs, self.effort)
            .map_err(AgentError::from)
            .and_then(|suffix_ids| {
                let ms = session.append_tokens_with_progress(&suffix_ids, |p| {
                    self.live_stats
                        .write(p.pp_tokens, p.pp_ms, 0, 0.0, 0.0, 0, 0, 0);
                })?;
                self.live_stats
                    .write(suffix_ids.len(), ms, 0, 0.0, 0.0, 0, 0, 0);
                Ok((suffix_ids.len(), ms))
            })
            .and_then(|(mut pp_tokens, mut pp_ms)| {
                self.finish_turn(&mut session, &mut pp_tokens, &mut pp_ms, on_chunk)
            });
        self.session = Some(session);
        res
    }

    fn continue_with_user_message(
        &mut self,
        message: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let mut session = self.session.take().ok_or_else(|| {
            AgentError::ContractViolation(
                "continue_with_user_message called before start_turn".to_owned(),
            )
        })?;
        let res = self
            .tokenizer
            .encode_user_turn_suffix(message, self.effort)
            .map_err(AgentError::from)
            .and_then(|suffix_ids| {
                let ms = session.append_tokens_with_progress(&suffix_ids, |p| {
                    self.live_stats
                        .write(p.pp_tokens, p.pp_ms, 0, 0.0, 0.0, 0, 0, 0);
                })?;
                self.live_stats
                    .write(suffix_ids.len(), ms, 0, 0.0, 0.0, 0, 0, 0);
                Ok((suffix_ids.len(), ms))
            })
            .and_then(|(mut pp_tokens, mut pp_ms)| {
                self.finish_turn(&mut session, &mut pp_tokens, &mut pp_ms, on_chunk)
            });
        self.session = Some(session);
        res
    }
}

#[allow(clippy::too_many_arguments)]
fn print_qwen4_turn_summary(
    pp_tokens: usize,
    pp_ms: f64,
    tg_tokens: usize,
    tg_ms: f64,
    queue_ms: f64,
    draft_steps: usize,
    draft_proposed: usize,
    draft_accepted: usize,
) {
    let pp_tps = if pp_ms > 0.0 {
        (pp_tokens as f64) * 1000.0 / pp_ms
    } else {
        0.0
    };
    let tg_tps = if tg_ms > 0.0 {
        (tg_tokens as f64) * 1000.0 / tg_ms
    } else {
        0.0
    };
    let queue_suffix = if queue_ms > 0.0 {
        format!(" | q={queue_ms:.0}ms")
    } else {
        String::new()
    };
    let pld_suffix = if draft_proposed > 0 {
        let mean_accept = if draft_steps > 0 {
            (draft_accepted as f64) / (draft_steps as f64)
        } else {
            0.0
        };
        format!(
            " | pld={draft_accepted}/{draft_proposed} ({draft_steps} hits, avg {mean_accept:.2})"
        )
    } else {
        String::new()
    };
    eprintln!(
        "\n[qwen4] pp={pp_tokens} tok ({pp_tps:.1} tok/s, {pp_ms:.0}ms) | tg={tg_tokens} tok ({tg_tps:.1} tok/s, {tg_ms:.0}ms){queue_suffix}{pld_suffix}"
    );
}

enum RemoteStream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(std::os::unix::net::UnixStream),
}

impl RemoteStream {
    fn connect(addr: &str) -> Result<Self, AgentError> {
        if let Some(sock_path) = addr.strip_prefix("unix:") {
            #[cfg(unix)]
            {
                let stream = std::os::unix::net::UnixStream::connect(sock_path).map_err(|err| {
                    AgentError::ContractViolation(format!(
                        "failed to connect to inference server at {addr}: {err}"
                    ))
                })?;
                Ok(Self::Unix(stream))
            }
            #[cfg(not(unix))]
            {
                let _ = sock_path;
                Err(AgentError::ContractViolation(
                    "unix: inference addresses are only supported on Unix".to_owned(),
                ))
            }
        } else {
            let stream = TcpStream::connect(addr).map_err(|err| {
                AgentError::ContractViolation(format!(
                    "failed to connect to droska-infer server at {addr}: {err}"
                ))
            })?;
            let _ = stream.set_nodelay(true);
            Ok(Self::Tcp(stream))
        }
    }

    fn try_clone(&self) -> std::io::Result<Self> {
        match self {
            Self::Tcp(s) => s.try_clone().map(Self::Tcp),
            #[cfg(unix)]
            Self::Unix(s) => s.try_clone().map(Self::Unix),
        }
    }
}

impl Read for RemoteStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.read(buf),
        }
    }
}

impl Write for RemoteStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Self::Unix(s) => s.flush(),
        }
    }
}

/// Remote Qwen4 client talking to `droska-infer serve` or `droska proxy` over NDJSON TCP or Unix socket.
pub struct RemoteQwen4ChatBackend {
    addr: String,
    conn: Option<(BufReader<RemoteStream>, RemoteStream)>,
    effort: ReasoningEffort,
    max_tokens: usize,
    temperature: Option<f32>,
    tools: Vec<Value>,
    allowed_tool_names: Vec<String>,
    live_stats: LiveStatsWriter,
}

impl RemoteQwen4ChatBackend {
    pub fn new(
        addr: String,
        effort: ReasoningEffort,
        max_tokens: usize,
        temperature: Option<f32>,
    ) -> Self {
        Self {
            addr,
            conn: None,
            effort,
            max_tokens,
            temperature,
            tools: Vec::new(),
            allowed_tool_names: Vec::new(),
            live_stats: LiveStatsWriter::from_env(),
        }
    }

    fn ensure_conn(&mut self) -> Result<&mut (BufReader<RemoteStream>, RemoteStream), AgentError> {
        if self.conn.is_none() {
            let stream = RemoteStream::connect(&self.addr)?;
            let read_stream = stream.try_clone().map_err(|err| {
                AgentError::ContractViolation(format!(
                    "failed to clone stream to {}: {err}",
                    self.addr
                ))
            })?;
            self.conn = Some((BufReader::new(read_stream), stream));
        }
        Ok(self.conn.as_mut().unwrap())
    }

    fn send_req(writer: &mut RemoteStream, req: &ClientRequest) -> Result<(), AgentError> {
        let line = serde_json::to_string(req)?;
        writer.write_all(line.as_bytes()).map_err(|err| {
            AgentError::ContractViolation(format!("failed to write to droska-infer server: {err}"))
        })?;
        writer.write_all(b"\n").map_err(|err| {
            AgentError::ContractViolation(format!("failed to write to droska-infer server: {err}"))
        })?;
        writer.flush().map_err(|err| {
            AgentError::ContractViolation(format!("failed to flush to droska-infer server: {err}"))
        })
    }

    fn run_turn_with_retry(
        &mut self,
        initial_req: ClientRequest,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let mut next_req = initial_req;
        for attempt in 0..=MAX_PARSE_RETRIES {
            let outcome: Result<ParsedAssistantResponse, (TurnErrorKind, String, TurnStats)> = {
                self.ensure_conn()?;
                let live_stats = &self.live_stats;
                let (reader, writer) = self.conn.as_mut().unwrap();
                Self::send_req(writer, &next_req)?;
                let mut line = String::new();
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line).map_err(|err| {
                        AgentError::ContractViolation(format!(
                            "failed to read from droska-infer server: {err}"
                        ))
                    })?;
                    if n == 0 {
                        return Err(AgentError::ContractViolation(
                            "droska-infer server closed connection unexpectedly".to_owned(),
                        ));
                    }
                    let ev: ServerEvent = serde_json::from_str(line.trim()).map_err(|err| {
                        AgentError::ContractViolation(format!(
                            "invalid event JSON from droska-infer server: {err}"
                        ))
                    })?;
                    match ev {
                        ServerEvent::Pong { .. } => {}
                        ServerEvent::Chunk { text } => on_chunk(&text),
                        ServerEvent::Progress {
                            pp_tokens,
                            pp_ms,
                            tg_tokens,
                            tg_ms,
                            queue_ms,
                            draft_steps,
                            draft_proposed,
                            draft_accepted,
                        } => {
                            live_stats.write(
                                pp_tokens,
                                pp_ms,
                                tg_tokens,
                                tg_ms,
                                queue_ms,
                                draft_steps,
                                draft_proposed,
                                draft_accepted,
                            );
                        }
                        ServerEvent::Done { parsed, stats } => {
                            if stats.pp_tokens > 0 || stats.tg_tokens > 0 {
                                print_qwen4_turn_summary(
                                    stats.pp_tokens,
                                    stats.pp_ms,
                                    stats.tg_tokens,
                                    stats.tg_ms,
                                    stats.queue_ms,
                                    stats.draft_steps,
                                    stats.draft_proposed,
                                    stats.draft_accepted,
                                );
                            }
                            live_stats.clear();
                            break Ok(parsed);
                        }
                        ServerEvent::TurnError {
                            kind,
                            message,
                            stats,
                        } => {
                            if stats.pp_tokens > 0 || stats.tg_tokens > 0 {
                                print_qwen4_turn_summary(
                                    stats.pp_tokens,
                                    stats.pp_ms,
                                    stats.tg_tokens,
                                    stats.tg_ms,
                                    stats.queue_ms,
                                    stats.draft_steps,
                                    stats.draft_proposed,
                                    stats.draft_accepted,
                                );
                            }
                            live_stats.clear();
                            break Err((kind, message, stats));
                        }
                        ServerEvent::Error { message } => {
                            live_stats.clear();
                            return Err(AgentError::ContractViolation(format!(
                                "droska-infer server error: {message}"
                            )));
                        }
                    }
                }
            };

            match outcome {
                Ok(parsed) => return Ok(parsed),
                Err((TurnErrorKind::MaxTokens, msg, _)) => {
                    return Err(AgentError::ContractViolation(msg));
                }
                Err((TurnErrorKind::AbortedLoop, msg, _)) if attempt < MAX_PARSE_RETRIES => {
                    eprintln!(
                        "\n[qwen4] aborted repetition loop; requesting retry {}/{MAX_PARSE_RETRIES}",
                        attempt + 1
                    );
                    let mut correction =
                        "Your previous response entered a repetition loop and was aborted. \
                         Stop repeating and emit a single concise, valid response or tool call using:\n\
                         <tool_call>\n<function=TOOL_NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>"
                            .to_owned();
                    if !self.allowed_tool_names.is_empty() {
                        correction.push_str(&format!(
                            "\nAllowed tools: {}",
                            self.allowed_tool_names.join(", ")
                        ));
                    }
                    let _ = msg;
                    next_req = ClientRequest::ContinueUser {
                        message: correction,
                    };
                }
                Err((TurnErrorKind::Malformed, err, _)) if attempt < MAX_PARSE_RETRIES => {
                    eprintln!(
                        "\n[qwen4] malformed response ({err}); requesting retry {}/{MAX_PARSE_RETRIES}",
                        attempt + 1
                    );
                    let mut correction = format!(
                        "Your previous response had a formatting error ({err}). \
                         Re-emit your response using valid tool-call XML:\n\
                         <tool_call>\n<function=TOOL_NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>"
                    );
                    if !self.allowed_tool_names.is_empty() {
                        correction.push_str(&format!(
                            "\nAllowed tools: {}",
                            self.allowed_tool_names.join(", ")
                        ));
                    }
                    next_req = ClientRequest::ContinueUser {
                        message: correction,
                    };
                }
                Err((_, msg, _)) => return Err(AgentError::ContractViolation(msg)),
            }
        }
        unreachable!("loop returns on final attempt")
    }
}

impl Drop for RemoteQwen4ChatBackend {
    fn drop(&mut self) {
        self.live_stats.clear();
        if let Some((_, mut writer)) = self.conn.take() {
            let _ = Self::send_req(&mut writer, &ClientRequest::Close);
        }
    }
}

impl ChatBackend for RemoteQwen4ChatBackend {
    fn start_turn(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        self.tools = tools.to_vec();
        self.allowed_tool_names = schema_tool_names(tools);
        let req = ClientRequest::StartTurn {
            system: system_prompt.to_owned(),
            user: user_prompt.to_owned(),
            tools: self.tools.clone(),
            effort: self.effort.as_str().to_owned(),
            max_tokens: self.max_tokens,
            temperature: self.temperature,
        };
        self.run_turn_with_retry(req, on_chunk)
    }

    fn continue_with_tool_results(
        &mut self,
        results: &[ToolResultMessage],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        if self.conn.is_none() {
            return Err(AgentError::ContractViolation(
                "continue_with_tool_results called before start_turn".to_owned(),
            ));
        }
        let outputs: Vec<String> = results.iter().map(|r| r.content.clone()).collect();
        let call_ids: Vec<Option<String>> = results.iter().map(|r| r.call_id.clone()).collect();
        self.run_turn_with_retry(
            ClientRequest::ContinueToolResults { outputs, call_ids },
            on_chunk,
        )
    }

    fn continue_with_user_message(
        &mut self,
        message: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        if self.conn.is_none() {
            return Err(AgentError::ContractViolation(
                "continue_user called before start_turn".to_owned(),
            ));
        }
        self.run_turn_with_retry(
            ClientRequest::ContinueUser {
                message: message.to_owned(),
            },
            on_chunk,
        )
    }
}

/// Configured LLM backend provider shared across wizard tools, Verifier, and Requester.
#[derive(Clone)]
pub enum BackendProvider {
    Qwen4 {
        model: Arc<SharedQwen4>,
        reasoning_effort: ReasoningEffort,
        max_tokens: usize,
        temperature: Option<f32>,
    },
    Qwen4Remote {
        addr: String,
        reasoning_effort: ReasoningEffort,
        max_tokens: usize,
        temperature: Option<f32>,
    },
    OpenAi {
        client: Arc<OpenAiClient>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
    },
    Pi(PiConfig),
}

impl BackendProvider {
    pub fn with_backend<T>(
        &self,
        f: impl FnOnce(&mut dyn ChatBackend, &mut dyn FnMut(&str)) -> Result<T, AgentError>,
    ) -> Result<T, AgentError> {
        match self {
            Self::Qwen4 {
                model,
                reasoning_effort,
                max_tokens,
                temperature,
            } => {
                let (tokenizer, loaded_model) = model.get_or_load()?;
                let mut backend = Qwen4ChatBackend::new(
                    loaded_model,
                    tokenizer,
                    *reasoning_effort,
                    *max_tokens,
                    *temperature,
                );
                let out = f(&mut backend, &mut stderr_chunk)?;
                eprintln!();
                Ok(out)
            }
            Self::Qwen4Remote {
                addr,
                reasoning_effort,
                max_tokens,
                temperature,
            } => {
                let mut backend = RemoteQwen4ChatBackend::new(
                    addr.clone(),
                    *reasoning_effort,
                    *max_tokens,
                    *temperature,
                );
                let out = f(&mut backend, &mut stderr_chunk)?;
                eprintln!();
                Ok(out)
            }
            Self::OpenAi {
                client,
                max_tokens,
                temperature,
            } => {
                let mut backend =
                    OpenAiChatBackend::new(Arc::clone(client), *max_tokens, *temperature);
                let out = f(&mut backend, &mut stderr_chunk)?;
                eprintln!();
                Ok(out)
            }
            Self::Pi(cfg) => {
                let mut backend = PiBackend::new(cfg.clone());
                let mut noop = |_: &str| {};
                f(&mut backend, &mut noop)
            }
        }
    }

    pub fn log_tag(&self, role: &str) -> String {
        match self {
            Self::Qwen4 { .. } | Self::Qwen4Remote { .. } => role.to_owned(),
            Self::OpenAi { .. } => format!("{role}/openai"),
            Self::Pi(_) => format!("{role}/pi"),
        }
    }

    pub fn model_hint(&self) -> Option<&str> {
        match self {
            Self::Qwen4 { .. } | Self::Qwen4Remote { .. } => None,
            Self::OpenAi { client, .. } => Some(client.config().model.as_str()),
            Self::Pi(cfg) => cfg.model.as_deref(),
        }
    }
}

/// Unified [`WizardExecutor`] backed by a [`BackendProvider`].
pub struct AgentWizardExecutor {
    root: PathBuf,
    provider: BackendProvider,
}

impl AgentWizardExecutor {
    pub fn new(root: PathBuf, provider: BackendProvider) -> Self {
        Self { root, provider }
    }
}

impl WizardExecutor for AgentWizardExecutor {
    fn execute_wizard_tool(&self, req: &WizardToolRequest<'_>) -> Result<Value, ToolError> {
        let cwd = req.cwd.unwrap_or(&self.root);
        let role_label = match req.descriptor.backend {
            ToolBackendKind::SingleShotWizard => "single-shot-wizard",
            ToolBackendKind::MultiShotWizard => "multi-shot-wizard",
            ToolBackendKind::Rust => {
                unreachable!("Rust-backed tool must not be dispatched to WizardExecutor")
            }
        };
        let label = self.provider.log_tag(role_label);
        match self.provider.model_hint() {
            Some(model) => eprintln!(
                "[{label}] executing '{}' ({model}) in {}",
                req.descriptor.name,
                cwd.display()
            ),
            None => eprintln!(
                "[{label}] executing '{}' in {}",
                req.descriptor.name,
                cwd.display()
            ),
        }

        let res = self
            .provider
            .with_backend(|backend, on_chunk| match req.descriptor.backend {
                ToolBackendKind::SingleShotWizard => {
                    execute_single_shot_wizard_tool_with_backend(cwd, req, backend, on_chunk)
                        .map_err(AgentError::Tool)
                }
                ToolBackendKind::MultiShotWizard => {
                    execute_multi_shot_wizard_tool_with_backend(cwd, req, backend, on_chunk)
                        .map_err(AgentError::Tool)
                }
                ToolBackendKind::Rust => {
                    unreachable!("Rust-backed tool must not be dispatched to WizardExecutor")
                }
            })
            .map_err(agent_err_to_tool_err);

        match &res {
            Ok(out) => eprintln!(
                "[{label}] completed '{}' (exit_code={})",
                req.descriptor.name,
                out.get("exit_code").and_then(Value::as_i64).unwrap_or(0)
            ),
            Err(err) => eprintln!("[{label}] failed '{}': {}", req.descriptor.name, err.message),
        }
        res
    }
}

/// Unified [`SimVerifier`] backed by a [`BackendProvider`] and the shared workspace [`ToolRegistry`].
pub struct AgentVerifierRunner {
    provider: BackendProvider,
    registry: Arc<ToolRegistry>,
}

impl AgentVerifierRunner {
    pub fn new(provider: BackendProvider, registry: Arc<ToolRegistry>) -> Self {
        Self { provider, registry }
    }
}

impl SimVerifier for AgentVerifierRunner {
    fn verify_ticket(&self, root: &Path, ticket_id: &str) -> Result<VerificationOutcome, AgentError> {
        let repo_root = sim::resolve_git_root(root)?;
        let label = self.provider.log_tag("verifier");
        match self.provider.model_hint() {
            Some(model) => eprintln!(
                "[{label}] verifying ticket {ticket_id} ({model}) in {}",
                repo_root.display()
            ),
            None => eprintln!(
                "[{label}] verifying ticket {ticket_id} in {}",
                repo_root.display()
            ),
        }

        let outcome = self.provider.with_backend(|backend, on_chunk| {
            run_verifier_for_event_loop_with_backend(
                &self.registry,
                &repo_root,
                Some(ticket_id),
                backend,
                on_chunk,
            )
        })?;

        match &outcome {
            VerificationOutcome::Kept { ticket, turns } => {
                eprintln!("[{label}] kept {} after {turns} turn(s)", ticket.id)
            }
            VerificationOutcome::RevertRequested { ticket, turns } => {
                eprintln!(
                    "[{label}] requested revert for {} after {turns} turn(s)",
                    ticket.id
                )
            }
            VerificationOutcome::InvalidatedAndRevertRequested { ticket, turns, .. } => eprintln!(
                "[{label}] invalidated and requested revert for {} after {turns} turn(s)",
                ticket.id
            ),
            VerificationOutcome::Reverted { ticket, turns, .. } => {
                eprintln!("[{label}] reverted {} after {turns} turn(s)", ticket.id)
            }
            VerificationOutcome::InvalidatedAndReverted { ticket, turns, .. } => eprintln!(
                "[{label}] invalidated and reverted {} after {turns} turn(s)",
                ticket.id
            ),
        }
        Ok(outcome)
    }
}

/// Unified [`MikadoRequester`] backed by a [`BackendProvider`] and the shared workspace [`ToolRegistry`].
pub struct AgentRequesterRunner {
    provider: BackendProvider,
    registry: Arc<ToolRegistry>,
}

impl AgentRequesterRunner {
    pub fn new(provider: BackendProvider, registry: Arc<ToolRegistry>) -> Self {
        Self { provider, registry }
    }
}

impl MikadoRequester for AgentRequesterRunner {
    fn create_experiment_ticket(
        &self,
        root: &Path,
        goal_id: &str,
        node_id: &str,
    ) -> Result<MikadoStartExperimentOutput, AgentError> {
        let repo_root = sim::resolve_git_root(root)?;
        let label = self.provider.log_tag("requester");
        match self.provider.model_hint() {
            Some(model) => eprintln!(
                "[{label}] creating SIM ticket for Mikado {goal_id}/{node_id} ({model}) in {}",
                repo_root.display()
            ),
            None => eprintln!(
                "[{label}] creating SIM ticket for Mikado {goal_id}/{node_id} in {}",
                repo_root.display()
            ),
        }

        let out = self.provider.with_backend(|backend, on_chunk| {
            run_requester_with_backend(
                &self.registry,
                &repo_root,
                goal_id,
                node_id,
                backend,
                on_chunk,
            )
        })?;
        eprintln!(
            "[{label}] opened SIM ticket {} for Mikado {goal_id}/{node_id}",
            out.ticket.id
        );
        Ok(out)
    }

    fn discover_prerequisites(
        &self,
        root: &Path,
        goal_id: &str,
        node_id: &str,
        failed_sim_ticket_id: &str,
    ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
        let repo_root = sim::resolve_git_root(root)?;
        let label = self.provider.log_tag("requester");
        match self.provider.model_hint() {
            Some(model) => eprintln!(
                "[{label}] discovering prerequisites for Mikado {goal_id}/{node_id} after SIM revert {failed_sim_ticket_id} ({model}) in {}",
                repo_root.display()
            ),
            None => eprintln!(
                "[{label}] discovering prerequisites for Mikado {goal_id}/{node_id} after SIM revert {failed_sim_ticket_id} in {}",
                repo_root.display()
            ),
        }

        let out = self.provider.with_backend(|backend, on_chunk| {
            run_prerequisite_discovery_with_backend(
                &self.registry,
                &repo_root,
                goal_id,
                node_id,
                failed_sim_ticket_id,
                backend,
                on_chunk,
            )
        })?;
        eprintln!(
            "[{label}] added {} prerequisite(s) for Mikado {goal_id}/{node_id}",
            out.added_count
        );
        Ok(out)
    }

    fn revise_gate_failed_ticket(
        &self,
        root: &Path,
        ticket_id: &str,
    ) -> Result<GateRevisionOutcome, AgentError> {
        let repo_root = sim::resolve_git_root(root)?;
        let label = self.provider.log_tag("requester");
        match self.provider.model_hint() {
            Some(model) => eprintln!(
                "[{label}] revising gate-failed SIM ticket {ticket_id} ({model}) in {}",
                repo_root.display()
            ),
            None => eprintln!(
                "[{label}] revising gate-failed SIM ticket {ticket_id} in {}",
                repo_root.display()
            ),
        }
        let out = self.provider.with_backend(|backend, on_chunk| {
            run_gate_revision_with_backend(&self.registry, &repo_root, ticket_id, backend, on_chunk)
        })?;
        match &out {
            GateRevisionOutcome::Revised { ticket } => eprintln!(
                "[{label}] revised SIM ticket {} (attempt {}/{})",
                ticket.id, ticket.gate_revisions, ticket.max_gate_revisions
            ),
            GateRevisionOutcome::Escalated { added_count } => eprintln!(
                "[{label}] escalated gate-failed SIM ticket {ticket_id} into {added_count} prerequisite(s)"
            ),
        }
        Ok(out)
    }
}

pub(crate) fn stderr_chunk(chunk: &str) {
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(chunk.as_bytes());
    let _ = err.flush();
}

pub(crate) fn truncate_utf8(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}

pub(crate) const MAX_LOG_TOOL_RESULT_BYTES: usize = 4096;

pub(crate) fn truncate_with_marker(raw: String, max_bytes: usize) -> String {
    if raw.len() <= max_bytes {
        return raw;
    }
    let (head, _) = truncate_utf8(&raw, max_bytes);
    format!("{head}\n...[truncated]")
}

fn truncate_log_body(raw: String) -> String {
    if raw.len() <= MAX_LOG_TOOL_RESULT_BYTES {
        return raw;
    }
    let total = raw.len();
    let (head, _) = truncate_utf8(&raw, MAX_LOG_TOOL_RESULT_BYTES);
    format!("{head}\n...[truncated, {total} bytes total]")
}

pub(crate) fn format_tool_result_for_log(tag: &str, tool_name: &str, payload: &Value) -> String {
    let status = payload
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("ok");

    if status == "err" {
        let mut header = format!("[{tag}] <- {tool_name} (err)");
        let mut body_parts = Vec::new();
        match payload.get("error") {
            Some(Value::Object(err_obj)) => {
                if let Some(code) = err_obj.get("code").and_then(Value::as_str) {
                    header.push_str(&format!(" {code}"));
                }
                if let Some(msg) = err_obj.get("message").and_then(Value::as_str)
                    && !msg.is_empty()
                {
                    body_parts.push(msg.trim_end_matches('\n').to_owned());
                }
            }
            Some(Value::String(msg)) if !msg.is_empty() => {
                body_parts.push(msg.trim_end_matches('\n').to_owned());
            }
            Some(other) if !other.is_null() => {
                body_parts.push(other.to_string());
            }
            _ => {}
        }
        if let Some(hint) = payload.get("hint").and_then(Value::as_str)
            && !hint.is_empty()
        {
            body_parts.push(format!("hint: {hint}"));
        }
        if body_parts.is_empty() {
            return header;
        }
        return format!("{header}\n{}", truncate_log_body(body_parts.join("\n")));
    }

    if status == "ok"
        && let Some(Value::Object(map)) = payload.get("output")
    {
        let mut inline = Vec::new();
        let mut blocks = Vec::new();
        for (k, v) in map {
            match v {
                Value::Bool(b) => inline.push(format!("{k}={b}")),
                Value::Number(n) => inline.push(format!("{k}={n}")),
                Value::Null => inline.push(format!("{k}=null")),
                Value::String(s) => {
                    if s.is_empty() {
                        continue;
                    }
                    if !s.contains('\n') && s.len() <= 120 {
                        inline.push(format!("{k}={s}"));
                    } else {
                        blocks.push(format!("{k}:\n{}", s.trim_end_matches('\n')));
                    }
                }
                Value::Array(_) | Value::Object(_) => {
                    let pretty = serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string());
                    blocks.push(format!("{k}:\n{pretty}"));
                }
            }
        }
        let header = if inline.is_empty() {
            format!("[{tag}] <- {tool_name} (ok)")
        } else {
            format!("[{tag}] <- {tool_name} (ok) {}", inline.join(" "))
        };
        if blocks.is_empty() {
            return header;
        }
        return format!("{header}\n{}", truncate_log_body(blocks.join("\n")));
    }

    let pretty = serde_json::to_string_pretty(payload).unwrap_or_else(|_| payload.to_string());
    format!(
        "[{tag}] <- {tool_name} ({status})\n{}",
        truncate_log_body(pretty)
    )
}

pub(crate) fn log_tool_result(tag: &str, tool_name: &str, payload: &Value) {
    eprintln!("{}", format_tool_result_for_log(tag, tool_name, payload));
}

pub(crate) fn log_tool_text_result(tag: &str, tool_name: &str, status: &str, text: &str) {
    if text.is_empty() {
        eprintln!("[{tag}] <- {tool_name} ({status})");
    } else {
        eprintln!(
            "[{tag}] <- {tool_name} ({status})\n{}",
            truncate_log_body(text.trim_end_matches('\n').to_owned())
        );
    }
}

pub(crate) fn tool_descriptor_to_schema(desc: &ToolDescriptor) -> Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": desc.name,
            "description": desc.description,
            "parameters": desc.parameters,
        }
    })
}

pub(crate) fn require_non_blank_str(
    obj: &Map<String, Value>,
    context: &str,
    field: &str,
) -> Result<String, AgentError> {
    obj.get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| {
            AgentError::ContractViolation(format!("{context} missing non-empty '{field}'"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_turn(ids: Vec<u32>) -> TurnOutput {
        TurnOutput {
            generated_ids: ids,
            generated_logprobs: Vec::new(),
            stop_token: Some(248046),
            aborted_loop: false,
            text: String::new(),
            decode_ms: 0.0,
            draft_steps: 0,
            draft_proposed: 0,
            draft_accepted: 0,
        }
    }

    #[test]
    fn finish_turn_retries_malformed_xml_and_succeeds() {
        let mut calls = 0usize;
        let mut corrections = Vec::new();
        let mut state = 0usize;
        let allowed = vec!["list_dir".to_owned(), "sim__edit_file".to_owned()];
        let resp = finish_turn_with_retry(
            &mut state,
            &allowed,
            |s| {
                let id = *s as u32;
                *s += 1;
                calls += 1;
                Ok(ok_turn(vec![id]))
            },
            |_, msg| {
                corrections.push(msg.to_owned());
                Ok(())
            },
            |ids| {
                if ids == [0] {
                    Err(InferError::Tokenizer("bad xml".to_owned()))
                } else {
                    Ok(ParsedAssistantResponse {
                        reasoning_content: None,
                        content: Some("ok".to_owned()),
                        tool_calls: Vec::new(),
                    })
                }
            },
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(corrections.len(), 1);
        assert!(corrections[0].contains("bad xml"));
        assert!(corrections[0].contains("sim__edit_file"));
        assert_eq!(resp.content.as_deref(), Some("ok"));
    }

    #[test]
    fn finish_turn_fails_after_exhausting_parse_retries() {
        let mut calls = 0usize;
        let mut corrections = Vec::new();
        let mut state = ();
        let err = finish_turn_with_retry(
            &mut state,
            &[],
            |_| {
                calls += 1;
                Ok(ok_turn(vec![calls as u32]))
            },
            |_, msg| {
                corrections.push(msg.to_owned());
                Ok(())
            },
            |_| Err(InferError::Tokenizer("still bad".to_owned())),
        )
        .unwrap_err();
        assert_eq!(calls, MAX_PARSE_RETRIES + 1);
        assert_eq!(corrections.len(), MAX_PARSE_RETRIES);
        assert!(matches!(err, AgentError::Infer(InferError::Tokenizer(_))));
    }

    #[test]
    fn finish_turn_does_not_retry_max_tokens_cutoff() {
        let mut calls = 0usize;
        let mut corrections = 0usize;
        let mut state = ();
        let err = finish_turn_with_retry(
            &mut state,
            &[],
            |_| {
                calls += 1;
                Ok(TurnOutput {
                    generated_ids: vec![1],
                    generated_logprobs: Vec::new(),
                    stop_token: None,
                    aborted_loop: false,
                    text: String::new(),
                    decode_ms: 0.0,
                    draft_steps: 0,
                    draft_proposed: 0,
                    draft_accepted: 0,
                })
            },
            |_, _| {
                corrections += 1;
                Ok(())
            },
            |_| unreachable!("parser must not run when stop_token is None"),
        )
        .unwrap_err();
        assert_eq!(calls, 1);
        assert_eq!(corrections, 0);
        assert!(matches!(err, AgentError::ContractViolation(_)));
    }

    #[test]
    fn finish_turn_retries_aborted_repetition_loop_and_succeeds() {
        let mut calls = 0usize;
        let mut corrections = Vec::new();
        let mut state = 0usize;
        let allowed = vec!["sim__edit_file".to_owned()];
        let resp = finish_turn_with_retry(
            &mut state,
            &allowed,
            |s| {
                let idx = *s;
                *s += 1;
                calls += 1;
                if idx == 0 {
                    Ok(TurnOutput {
                        generated_ids: vec![42; 128],
                        generated_logprobs: Vec::new(),
                        stop_token: None,
                        aborted_loop: true,
                        text: String::new(),
                        decode_ms: 0.0,
                        draft_steps: 0,
                        draft_proposed: 0,
                        draft_accepted: 0,
                    })
                } else {
                    Ok(ok_turn(vec![1]))
                }
            },
            |_, msg| {
                corrections.push(msg.to_owned());
                Ok(())
            },
            |_| {
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("recovered".to_owned()),
                    tool_calls: Vec::new(),
                })
            },
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(corrections.len(), 1);
        assert!(corrections[0].contains("repetition loop"));
        assert!(corrections[0].contains("sim__edit_file"));
        assert_eq!(resp.content.as_deref(), Some("recovered"));
    }

    #[test]
    fn format_tool_result_for_log_formats_bash_doctests_errors_and_truncates() {
        let bash_payload = serde_json::json!({
            "tool": "bash",
            "status": "ok",
            "output": {
                "exit_code": 0,
                "stdout": "line1\nline2\n",
                "stderr": "",
                "truncated": false,
                "timed_out": false
            }
        });
        let bash_log = format_tool_result_for_log("review", "bash", &bash_payload);
        assert!(bash_log.starts_with("[review] <- bash (ok) "));
        assert!(bash_log.contains("exit_code=0"));
        assert!(bash_log.contains("stdout:\nline1\nline2"));
        assert!(!bash_log.contains("stderr"));

        let doctest_payload = serde_json::json!({
            "tool": "python__run_doctests",
            "status": "ok",
            "output": {
                "path": "solution.py",
                "success": true,
                "attempted": 2,
                "failed": 0,
                "output": "",
                "truncated": false,
                "timed_out": false
            }
        });
        let dt_log = format_tool_result_for_log("review", "python__run_doctests", &doctest_payload);
        assert!(dt_log.starts_with("[review] <- python__run_doctests (ok) "));
        assert!(dt_log.contains("success=true"));
        assert!(dt_log.contains("attempted=2"));
        assert!(dt_log.contains("failed=0"));
        assert!(!dt_log.contains('\n'));

        let err_payload = serde_json::json!({
            "tool": "rust__diagnostics",
            "status": "err",
            "error": {
                "code": "not_found",
                "message": "unknown tool: rust__diagnostics"
            },
            "hint": "Allowed tools: list_dir, read_file"
        });
        let err_log = format_tool_result_for_log("requester", "rust__diagnostics", &err_payload);
        assert_eq!(
            err_log,
            "[requester] <- rust__diagnostics (err) not_found\nunknown tool: rust__diagnostics\nhint: Allowed tools: list_dir, read_file"
        );

        let huge_payload = serde_json::json!({
            "tool": "read_file",
            "status": "ok",
            "output": {
                "content": "a".repeat(MAX_LOG_TOOL_RESULT_BYTES + 200)
            }
        });
        let huge_log = format_tool_result_for_log("requester", "read_file", &huge_payload);
        assert!(huge_log.contains("...[truncated, "));
        assert!(huge_log.contains(" bytes total]"));
        assert!(huge_log.len() < MAX_LOG_TOOL_RESULT_BYTES + 200);
    }
}
