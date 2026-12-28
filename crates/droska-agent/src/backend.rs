use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use droska_infer_proto::serve::{
    ClientRequest, ServerEvent, TurnErrorKind, TurnStats, TurnTokenTrace,
};
use droska_infer_proto::tokenizer::{ChatMessage, ParsedAssistantResponse, ReasoningEffort};
use droska_protocol::{
    MikadoStartExperimentOutput, RolloutTokenTrace, ToolBackendKind, ToolDescriptor, ToolError,
};
use droska_store::ticket;
use droska_tools::{ToolRegistry, WizardExecutor, WizardProgressEvent, WizardToolRequest};
use serde_json::{Map, Value};

use crate::error::AgentError;
use crate::openai::{OpenAiChatBackend, OpenAiClient};
use crate::pi_backend::{PiBackend, PiConfig};
use crate::requester::{
    GateRevisionOutcome, MikadoRequester, PrerequisiteDiscoveryOutput,
    run_gate_revision_with_backend, run_prerequisite_discovery_with_backend,
    run_requester_with_backend,
};
use crate::verifier::{VerificationOutcome, TicketVerifier, run_verifier_for_event_loop_with_backend};
use crate::shared_model::SharedQwen4;
use crate::executor::{
    agent_err_to_tool_err, execute_multi_shot_wizard_tool_with_progress,
    execute_single_shot_wizard_tool_with_progress,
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

struct SchemaToolInfo<'a> {
    name: &'a str,
    required: Vec<String>,
    optional: Vec<String>,
    props: Option<&'a Map<String, Value>>,
}

fn schema_tool_info(schema: &Value) -> Option<SchemaToolInfo<'_>> {
    let func = schema.get("function").unwrap_or(schema);
    let name = func.get("name").and_then(Value::as_str)?;
    let params = func.get("parameters");
    let props = params
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object);
    let required: Vec<String> = params
        .and_then(|p| p.get("required"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let mut optional: Vec<String> = props
        .into_iter()
        .flat_map(|m| m.keys())
        .filter(|k| !required.contains(k))
        .cloned()
        .collect();
    optional.sort();
    Some(SchemaToolInfo {
        name,
        required,
        optional,
        props,
    })
}

fn sanitize_parse_error_for_model(err: &str, schemas: &[Value]) -> String {
    let prefix = err.split_once(": \"").map_or(err, |(head, _)| head);
    if let Some(rest) = prefix.strip_prefix("unclosed <parameter=")
        && let Some((key, _)) = rest.split_once('>')
    {
        let is_known = schemas.iter().any(|s| {
            schema_tool_info(s)
                .and_then(|info| info.props)
                .is_some_and(|props| props.contains_key(key))
        });
        if !is_known {
            return "unclosed <parameter=...> in tool call".to_owned();
        }
    }
    prefix.to_owned()
}

fn render_tool_valid_params_block(schema: &Value) -> Option<String> {
    let info = schema_tool_info(schema)?;
    let req_str = if info.required.is_empty() {
        "(none)".to_owned()
    } else {
        info.required
            .iter()
            .map(|p| format!("`{p}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let tag_keys: Vec<&String> = if !info.required.is_empty() {
        info.required.iter().collect()
    } else {
        info.optional.iter().take(3).collect()
    };
    let mut lines = vec![
        format!("Valid parameters for `<function={}>`:", info.name),
        format!("- Required: {req_str}"),
    ];
    if !info.optional.is_empty() {
        let opt_str = info
            .optional
            .iter()
            .map(|p| format!("`{p}`"))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("- Optional: {opt_str}"));
    }
    if !tag_keys.is_empty() {
        let tags_str = tag_keys
            .iter()
            .map(|p| format!("`<parameter={p}>...</parameter>`"))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("- Exact parameter tags: {tags_str}"));
    }
    Some(lines.join("\n"))
}

fn format_valid_params_blocks(selected: &[&Value]) -> String {
    selected
        .iter()
        .take(2)
        .filter_map(|s| render_tool_valid_params_block(s))
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn select_example_schemas<'a>(hint_text: &str, schemas: &'a [Value]) -> Vec<&'a Value> {
    let mut matched: Vec<(&str, &'a Value)> = schemas
        .iter()
        .filter_map(|s| {
            let info = schema_tool_info(s)?;
            (!info.name.is_empty() && hint_text.contains(info.name)).then_some((info.name, s))
        })
        .collect();
    if !matched.is_empty() {
        matched.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        return matched.into_iter().take(2).map(|(_, s)| s).collect();
    }

    let find_by_name = |target: &str| {
        schemas
            .iter()
            .find(|s| schema_tool_info(s).is_some_and(|info| info.name == target))
    };

    let mut picked = Vec::new();
    for preferred in ["ticket__edit_file", "ticket__write_file"] {
        if let Some(s) = find_by_name(preferred) {
            picked.push(s);
        }
    }
    if !picked.is_empty() {
        return picked;
    }

    let ticket_tools: Vec<&Value> = schemas
        .iter()
        .filter(|s| schema_tool_info(s).is_some_and(|info| info.name.starts_with("ticket__")))
        .take(2)
        .collect();
    if !ticket_tools.is_empty() {
        return ticket_tools;
    }

    for preferred in ["keep", "revert"] {
        if let Some(s) = find_by_name(preferred) {
            picked.push(s);
        }
    }
    if !picked.is_empty() {
        return picked;
    }

    if let Some(s) = find_by_name("add_prerequisite") {
        return vec![s];
    }

    schemas.iter().take(2).collect()
}

fn render_tool_signature_line(schema: &Value) -> Option<String> {
    let info = schema_tool_info(schema)?;
    let name = info.name;
    let required = info.required;
    let optional = info.optional;
    let req_str = if required.is_empty() {
        "(none)".to_owned()
    } else {
        required
            .iter()
            .map(|p| format!("`{p}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if optional.is_empty() {
        Some(format!("- `{name}` — required: {req_str}"))
    } else {
        let opt_str = optional
            .iter()
            .map(|p| format!("`{p}`"))
            .collect::<Vec<_>>()
            .join(", ");
        Some(format!("- `{name}` — required: {req_str}; optional: {opt_str}"))
    }
}

fn format_allowed_tools_block(schemas: &[Value]) -> String {
    schemas
        .iter()
        .filter_map(render_tool_signature_line)
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_missing_think_close_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("</think>") || lower.contains("<think>")
}

fn is_tool_call_xml_parse_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("tool_call")
        || lower.contains("tool call")
        || lower.contains("<function")
        || lower.contains("</function")
        || lower.contains("<parameter")
        || lower.contains("</parameter")
        || lower.contains("xml")
        || lower.contains("invalid json for parameter")
}

fn format_malformed_retry_message(err: &str, schemas: &[Value]) -> String {
    if is_tool_call_xml_parse_error(err) {
        return format_malformed_xml_retry_message(err, schemas);
    }
    let clean_err = sanitize_parse_error_for_model(err, schemas);
    if is_missing_think_close_error(err) {
        format!(
            "Your previous response was rejected ({clean_err}). Keep your reasoning concise, close `</think>` promptly, and then provide your reply."
        )
    } else {
        format!(
            "Your previous response could not be parsed ({clean_err}) and was discarded. Close `</think>` cleanly and provide a concise, valid response."
        )
    }
}

fn format_malformed_xml_retry_message(err: &str, schemas: &[Value]) -> String {
    let clean_err = sanitize_parse_error_for_model(err, schemas);
    let mut msg = format!(
        "STOP — INVALID TOOL CALL XML. YOUR PREVIOUS RESPONSE WAS REJECTED AND NO TOOL WAS EXECUTED.\n\
         Parse error: {clean_err}\n\n\
         Format rules:\n\
         1. Open with `<function=TOOL_NAME>` (closing `>` immediately after the name).\n\
         2. Pass each argument as `<parameter=PARAM_NAME>` followed by a newline, its value, and `</parameter>`.\n\
         3. Close with `</function>`."
    );
    if !schemas.is_empty() {
        let allowed = format_allowed_tools_block(schemas);
        if !allowed.is_empty() {
            msg.push_str(&format!("\n\nAllowed tools and valid parameter names:\n{allowed}"));
        }
        let selected = select_example_schemas(err, schemas);
        let params_block = format_valid_params_blocks(&selected);
        if !params_block.is_empty() {
            msg.push_str(&format!("\n\n{params_block}"));
        }
    }
    msg
}

fn format_repetition_loop_retry_message(schemas: &[Value], conversational: bool) -> String {
    if conversational {
        let mut msg = if schemas.is_empty() {
            "Your previous response entered a repetition loop and was discarded.\n\
             Continue concisely by answering the user directly."
                .to_owned()
        } else {
            "Your previous response entered a repetition loop and was discarded; no tool was executed.\n\
             Continue concisely by either answering the user directly or emitting one valid tool call using ONLY the exact tool and parameter names below."
                .to_owned()
        };
        if !schemas.is_empty() {
            let allowed = format_allowed_tools_block(schemas);
            if !allowed.is_empty() {
                msg.push_str(&format!("\n\nAllowed tools and valid parameter names:\n{allowed}"));
            }
        }
        return msg;
    }

    let mut msg = "STOP — REPETITION LOOP ABORTED. Your previous response entered a repetition loop and was discarded; NO tool was executed.\n\
        Emit ONE concise, valid tool call using ONLY the exact tool and parameter names below."
        .to_owned();
    if !schemas.is_empty() {
        let allowed = format_allowed_tools_block(schemas);
        if !allowed.is_empty() {
            msg.push_str(&format!("\n\nAllowed tools and valid parameter names:\n{allowed}"));
        }
        let selected = select_example_schemas("", schemas);
        let params_block = format_valid_params_blocks(&selected);
        if !params_block.is_empty() {
            msg.push_str(&format!("\n\n{params_block}"));
        }
    }
    msg
}

fn prefix_splits(name: &str) -> Vec<(&str, &str)> {
    let bytes = name.as_bytes();
    let mut splits = Vec::new();
    for (idx, &b) in bytes.iter().enumerate() {
        if b != b'_' {
            continue;
        }
        if idx + 1 < bytes.len() && bytes[idx + 1] == b'_' {
            continue;
        }
        let split_at = idx + 1;
        if split_at < bytes.len() {
            let prefix = &name[..split_at];
            let suffix = &name[split_at..];
            if !prefix.is_empty() && !suffix.is_empty() && !suffix.starts_with('_') {
                splits.push((prefix, suffix));
            }
        }
    }
    splits
}

pub(crate) fn missing_parameter_prefix_diagnostics(
    tool_name: &str,
    args: &Value,
    schemas: &[Value],
) -> Vec<(String, String)> {
    let Some(schema) = schemas
        .iter()
        .find(|s| schema_tool_info(s).is_some_and(|info| info.name == tool_name))
    else {
        return Vec::new();
    };
    let Some(info) = schema_tool_info(schema) else {
        return Vec::new();
    };
    let Some(provided) = args.as_object() else {
        return Vec::new();
    };
    let valid_params: std::collections::HashSet<&str> = info
        .required
        .iter()
        .chain(info.optional.iter())
        .map(String::as_str)
        .collect();
    let missing_params = info
        .required
        .iter()
        .chain(info.optional.iter())
        .map(String::as_str)
        .filter(|p| !provided.contains_key(*p));

    let mut candidates = Vec::new();
    let mut suffix_counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for param in missing_params {
        if let Some((prefix, suffix)) = prefix_splits(param)
            .into_iter()
            .find(|(_, suffix)| provided.contains_key(*suffix) && !valid_params.contains(suffix))
        {
            *suffix_counts.entry(suffix).or_insert(0) += 1;
            candidates.push((suffix, prefix, param));
        }
    }

    candidates
        .into_iter()
        .filter(|(suffix, _, _)| suffix_counts.get(suffix).copied() == Some(1))
        .map(|(_, prefix, param)| (prefix.to_owned(), param.to_owned()))
        .collect()
}

pub(crate) fn format_missing_param_prefix_lines(
    tool_name: &str,
    args: &Value,
    schemas: &[Value],
) -> Vec<String> {
    missing_parameter_prefix_diagnostics(tool_name, args, schemas)
        .into_iter()
        .map(|(prefix, param)| format!("prefix `{prefix}` missing for parameter `{param}`"))
        .collect()
}

pub(crate) fn missing_tool_prefix_diagnostic(
    tool_name: &str,
    schemas: &[Value],
) -> Option<(String, String)> {
    let mut matches = Vec::new();
    for schema in schemas {
        let Some(info) = schema_tool_info(schema) else {
            continue;
        };
        if let Some((prefix, _)) = prefix_splits(info.name)
            .into_iter()
            .find(|(_, suffix)| *suffix == tool_name)
        {
            matches.push((prefix, info.name));
        }
    }
    if matches.len() == 1 {
        let (prefix, full_name) = matches.pop().unwrap();
        Some((prefix.to_owned(), full_name.to_owned()))
    } else {
        None
    }
}

pub(crate) fn format_tool_schema_correction_hint(
    tool_name: &str,
    args: &Value,
    schemas: &[Value],
) -> String {
    let prefix_lines = format_missing_param_prefix_lines(tool_name, args, schemas);
    let matched = schemas
        .iter()
        .find(|s| schema_tool_info(s).is_some_and(|info| info.name == tool_name));
    if let Some(schema) = matched {
        let mut msg = format!(
            "REJECTED — `{tool_name}` was not executed. Supply every required parameter using ONLY these exact valid parameter names:"
        );
        if !prefix_lines.is_empty() {
            for line in &prefix_lines {
                msg.push_str(&format!("\n- {line}"));
            }
        }
        if let Some(params_block) = render_tool_valid_params_block(schema) {
            msg.push_str(&format!("\n\n{params_block}"));
        }
        msg
    } else if let Some((prefix, full_name)) = missing_tool_prefix_diagnostic(tool_name, schemas) {
        let mut msg = format!(
            "REJECTED — prefix `{prefix}` missing for tool `{full_name}` (tool was not executed). Use ONLY this exact tool and its valid parameter names:"
        );
        if let Some(full_schema) = schemas
            .iter()
            .find(|s| schema_tool_info(s).is_some_and(|info| info.name == full_name))
            && let Some(params_block) = render_tool_valid_params_block(full_schema)
        {
            msg.push_str(&format!("\n\n{params_block}"));
        }
        msg
    } else {
        let mut msg = "REJECTED — Tool call was not executed. Use ONLY an allowed tool and its exact valid parameter names:".to_owned();
        if !schemas.is_empty() {
            let allowed = format_allowed_tools_block(schemas);
            if !allowed.is_empty() {
                msg.push_str(&format!("\n\nAllowed tools and valid parameter names:\n{allowed}"));
            }
            let selected = select_example_schemas(tool_name, schemas);
            let params_block = format_valid_params_blocks(&selected);
            if !params_block.is_empty() {
                msg.push_str(&format!("\n\n{params_block}"));
            }
        }
        msg
    }
}

pub(crate) fn unknown_tool_hint(tool_name: &str, schemas: &[Value]) -> String {
    let prefix_match = missing_tool_prefix_diagnostic(tool_name, schemas);
    let mut msg = match &prefix_match {
        Some((prefix, full_name)) => format!(
            "REJECTED — prefix `{prefix}` missing for tool `{full_name}` (tool was not executed). Pick ONLY from these valid tools and their exact parameter names:"
        ),
        None => "REJECTED — Unknown tool was not executed. Pick ONLY from these valid tools and their exact parameter names:".to_owned(),
    };
    if !schemas.is_empty() {
        let allowed = format_allowed_tools_block(schemas);
        if !allowed.is_empty() {
            msg.push_str(&format!("\n\nAllowed tools and valid parameter names:\n{allowed}"));
        }
        let select_key = prefix_match
            .as_ref()
            .map_or(tool_name, |(_, full_name)| full_name.as_str());
        let selected = select_example_schemas(select_key, schemas);
        let params_block = format_valid_params_blocks(&selected);
        if !params_block.is_empty() {
            msg.push_str(&format!("\n\n{params_block}"));
        }
    }
    msg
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

    fn start_turn_with_history(
        &mut self,
        system_prompt: &str,
        history: &[ChatMessage],
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        if history.is_empty() {
            self.start_turn(system_prompt, user_prompt, tools, on_chunk)
        } else {
            Err(AgentError::ContractViolation(
                "chat backend does not implement start_turn_with_history".to_owned(),
            ))
        }
    }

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

    fn starts_in_thinking(&self) -> bool {
        false
    }

    fn take_token_trace(&mut self) -> Option<RolloutTokenTrace> {
        None
    }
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
    conversational: bool,
    live_stats: LiveStatsWriter,
    record_token_trace: bool,
    trace_buf: Option<RolloutTokenTrace>,
}

fn parse_record_token_trace_flag(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_some_and(|v| v == "1")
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
            conversational: false,
            live_stats: LiveStatsWriter::from_env(),
            record_token_trace: parse_record_token_trace_flag(
                std::env::var_os("DROSKA_RECORD_TOKEN_TRACE").as_deref(),
            ),
            trace_buf: None,
        }
    }

    pub fn with_conversational(mut self, conversational: bool) -> Self {
        self.conversational = conversational;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_record_token_trace(mut self, enabled: bool) -> Self {
        self.record_token_trace = enabled;
        self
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

    fn append_turn_trace(
        trace_buf: &mut Option<RolloutTokenTrace>,
        token_trace: Option<TurnTokenTrace>,
    ) -> Result<(), AgentError> {
        if let (Some(buf), Some(trace)) = (trace_buf, token_trace) {
            if trace.generated_logprobs.len() != trace.generated_ids.len() {
                return Err(AgentError::ContractViolation(format!(
                    "token_trace generated_logprobs len ({}) != generated_ids len ({})",
                    trace.generated_logprobs.len(),
                    trace.generated_ids.len(),
                )));
            }
            buf.token_ids.extend_from_slice(&trace.prompt_ids);
            buf.assistant_mask
                .resize(buf.assistant_mask.len() + trace.prompt_ids.len(), false);
            buf.token_ids.extend_from_slice(&trace.generated_ids);
            buf.assistant_mask
                .resize(buf.assistant_mask.len() + trace.generated_ids.len(), true);
            buf.student_logprobs
                .extend_from_slice(&trace.generated_logprobs);
        }
        Ok(())
    }

    fn run_turn_with_retry(
        &mut self,
        initial_req: ClientRequest,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let mut next_req = initial_req;
        let mut last_failed_trace: Option<TurnTokenTrace> = None;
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
                        ServerEvent::Done {
                            parsed,
                            stats,
                            token_trace,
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
                            last_failed_trace = None;
                            if let Err(err) = Self::append_turn_trace(&mut self.trace_buf, token_trace)
                            {
                                live_stats.clear();
                                return Err(err);
                            }
                            live_stats.clear();
                            break Ok(parsed);
                        }
                        ServerEvent::SequenceScores { .. }
                        | ServerEvent::AdapterReloaded { .. } => {
                            live_stats.clear();
                            return Err(AgentError::ContractViolation(
                                "unexpected non-turn event from droska-infer server".to_owned(),
                            ));
                        }
                        ServerEvent::TurnError {
                            kind,
                            message,
                            stats,
                            token_trace,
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
                            if let Some(trace) = token_trace
                                && !trace.generated_ids.is_empty()
                            {
                                last_failed_trace = Some(trace);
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
                    Self::append_turn_trace(&mut self.trace_buf, last_failed_trace.take())?;
                    return Err(AgentError::ContractViolation(msg));
                }
                Err((TurnErrorKind::AbortedLoop, msg, _)) if attempt < MAX_PARSE_RETRIES => {
                    eprintln!(
                        "\n[qwen4] aborted repetition loop; requesting retry {}/{MAX_PARSE_RETRIES}",
                        attempt + 1
                    );
                    let _ = msg;
                    let correction =
                        format_repetition_loop_retry_message(&self.tools, self.conversational);
                    next_req = ClientRequest::ContinueUser {
                        message: correction,
                    };
                }
                Err((TurnErrorKind::Malformed, err, _)) if attempt < MAX_PARSE_RETRIES => {
                    eprintln!(
                        "\n[qwen4] malformed response ({err}); requesting retry {}/{MAX_PARSE_RETRIES}",
                        attempt + 1
                    );
                    let correction = format_malformed_retry_message(&err, &self.tools);
                    next_req = ClientRequest::ContinueUser {
                        message: correction,
                    };
                }
                Err((_, msg, _)) => {
                    Self::append_turn_trace(&mut self.trace_buf, last_failed_trace.take())?;
                    return Err(AgentError::ContractViolation(msg));
                }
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
        self.start_turn_with_history(system_prompt, &[], user_prompt, tools, on_chunk)
    }

    fn start_turn_with_history(
        &mut self,
        system_prompt: &str,
        history: &[ChatMessage],
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        self.tools = tools.to_vec();
        self.trace_buf = self.record_token_trace.then(|| RolloutTokenTrace {
            token_ids: Vec::new(),
            assistant_mask: Vec::new(),
            student_logprobs: Vec::new(),
        });
        let req = ClientRequest::StartTurn {
            system: system_prompt.to_owned(),
            history: history.to_vec(),
            user: user_prompt.to_owned(),
            tools: self.tools.clone(),
            effort: self.effort.as_str().to_owned(),
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            return_token_trace: self.record_token_trace,
            include_logprobs: self.record_token_trace,
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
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

    fn starts_in_thinking(&self) -> bool {
        self.effort != ReasoningEffort::Off
    }

    fn take_token_trace(&mut self) -> Option<RolloutTokenTrace> {
        self.trace_buf
            .take()
            .filter(|t| t.assistant_mask.iter().any(|&m| m))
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
    fn with_backend_mode<T>(
        &self,
        conversational: bool,
        f: impl FnOnce(&mut dyn ChatBackend, &mut dyn FnMut(&str)) -> Result<T, AgentError>,
    ) -> Result<T, AgentError> {
        match self {
            Self::Qwen4 {
                model,
                reasoning_effort,
                max_tokens,
                temperature,
            } => {
                let addr = model.get_or_start()?;
                let mut backend = RemoteQwen4ChatBackend::new(
                    addr.to_owned(),
                    *reasoning_effort,
                    *max_tokens,
                    *temperature,
                )
                .with_conversational(conversational);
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
                )
                .with_conversational(conversational);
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

    pub fn with_backend<T>(
        &self,
        f: impl FnOnce(&mut dyn ChatBackend, &mut dyn FnMut(&str)) -> Result<T, AgentError>,
    ) -> Result<T, AgentError> {
        self.with_backend_mode(false, f)
    }

    pub fn with_chat_backend<T>(
        &self,
        f: impl FnOnce(&mut dyn ChatBackend, &mut dyn FnMut(&str)) -> Result<T, AgentError>,
    ) -> Result<T, AgentError> {
        self.with_backend_mode(true, f)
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

    pub fn model_identity(&self) -> String {
        match self {
            Self::Qwen4 { .. } | Self::Qwen4Remote { .. } => "Qwen4".to_owned(),
            Self::OpenAi { client, .. } => client.config().model.clone(),
            Self::Pi(cfg) => cfg
                .model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("pi")
                .to_owned(),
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
        self.execute_wizard_tool_with_progress(req, &mut |_| {})
    }

    fn execute_wizard_tool_with_progress(
        &self,
        req: &WizardToolRequest<'_>,
        on_event: &mut dyn FnMut(WizardProgressEvent),
    ) -> Result<Value, ToolError> {
        let cwd = req.cwd.unwrap_or(&self.root);
        let role_label = match req.descriptor.backend {
            ToolBackendKind::SingleShotWizard => "single-shot-wizard",
            ToolBackendKind::MultiShotWizard => "multi-shot-wizard",
            ToolBackendKind::Rust => {
                unreachable!("Rust-backed tool must not be dispatched to WizardExecutor")
            }
        };
        let label = self.provider.log_tag(role_label);
        let start_msg = match self.provider.model_hint() {
            Some(model) => format!(
                "executing '{}' ({model}) in {}",
                req.descriptor.name,
                cwd.display()
            ),
            None => format!("executing '{}' in {}", req.descriptor.name, cwd.display()),
        };
        eprintln!("[{label}] {start_msg}");
        on_event(WizardProgressEvent::Log(start_msg));

        let res = self
            .provider
            .with_backend(|backend, on_chunk| match req.descriptor.backend {
                ToolBackendKind::SingleShotWizard => {
                    execute_single_shot_wizard_tool_with_progress(
                        cwd, req, backend, on_chunk, on_event,
                    )
                    .map_err(AgentError::Tool)
                }
                ToolBackendKind::MultiShotWizard => {
                    execute_multi_shot_wizard_tool_with_progress(
                        cwd, req, backend, on_chunk, on_event,
                    )
                    .map_err(AgentError::Tool)
                }
                ToolBackendKind::Rust => {
                    unreachable!("Rust-backed tool must not be dispatched to WizardExecutor")
                }
            })
            .map_err(agent_err_to_tool_err);

        let end_msg = match &res {
            Ok(out) => format!(
                "completed '{}' (exit_code={})",
                req.descriptor.name,
                out.get("exit_code").and_then(Value::as_i64).unwrap_or(0)
            ),
            Err(err) => format!("failed '{}': {}", req.descriptor.name, err.message),
        };
        eprintln!("[{label}] {end_msg}");
        on_event(WizardProgressEvent::Log(end_msg));
        res
    }
}

/// Unified [`TicketVerifier`] backed by a [`BackendProvider`] and the shared workspace [`ToolRegistry`].
pub struct AgentVerifierRunner {
    provider: BackendProvider,
    registry: Arc<ToolRegistry>,
}

impl AgentVerifierRunner {
    pub fn new(provider: BackendProvider, registry: Arc<ToolRegistry>) -> Self {
        Self { provider, registry }
    }
}

impl TicketVerifier for AgentVerifierRunner {
    fn verify_ticket(&self, root: &Path, ticket_id: &str) -> Result<VerificationOutcome, AgentError> {
        let repo_root = ticket::resolve_git_root(root)?;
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
        let repo_root = ticket::resolve_git_root(root)?;
        let label = self.provider.log_tag("requester");
        match self.provider.model_hint() {
            Some(model) => eprintln!(
                "[{label}] creating ticket for Mikado {goal_id}/{node_id} ({model}) in {}",
                repo_root.display()
            ),
            None => eprintln!(
                "[{label}] creating ticket for Mikado {goal_id}/{node_id} in {}",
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
            "[{label}] opened ticket {} for Mikado {goal_id}/{node_id}",
            out.ticket.id
        );
        Ok(out)
    }

    fn discover_prerequisites(
        &self,
        root: &Path,
        goal_id: &str,
        node_id: &str,
        failed_ticket_id: &str,
    ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
        let repo_root = ticket::resolve_git_root(root)?;
        let label = self.provider.log_tag("requester");
        match self.provider.model_hint() {
            Some(model) => eprintln!(
                "[{label}] discovering prerequisites for Mikado {goal_id}/{node_id} after ticket revert {failed_ticket_id} ({model}) in {}",
                repo_root.display()
            ),
            None => eprintln!(
                "[{label}] discovering prerequisites for Mikado {goal_id}/{node_id} after ticket revert {failed_ticket_id} in {}",
                repo_root.display()
            ),
        }

        let out = self.provider.with_backend(|backend, on_chunk| {
            run_prerequisite_discovery_with_backend(
                &self.registry,
                &repo_root,
                goal_id,
                node_id,
                failed_ticket_id,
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
        let repo_root = ticket::resolve_git_root(root)?;
        let label = self.provider.log_tag("requester");
        match self.provider.model_hint() {
            Some(model) => eprintln!(
                "[{label}] revising gate-failed ticket {ticket_id} ({model}) in {}",
                repo_root.display()
            ),
            None => eprintln!(
                "[{label}] revising gate-failed ticket {ticket_id} in {}",
                repo_root.display()
            ),
        }
        let out = self.provider.with_backend(|backend, on_chunk| {
            run_gate_revision_with_backend(&self.registry, &repo_root, ticket_id, backend, on_chunk)
        })?;
        match &out {
            GateRevisionOutcome::Revised { ticket } => eprintln!(
                "[{label}] revised ticket {} (attempt {}/{})",
                ticket.id, ticket.gate_revisions, ticket.max_gate_revisions
            ),
            GateRevisionOutcome::Escalated { added_count } => eprintln!(
                "[{label}] escalated gate-failed ticket {ticket_id} into {added_count} prerequisite(s)"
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

    #[cfg(unix)]
    fn spawn_mock_infer_server(
        events_per_turn: Vec<Vec<ServerEvent>>,
    ) -> (
        PathBuf,
        Arc<std::sync::Mutex<Vec<ClientRequest>>>,
        std::thread::JoinHandle<()>,
    ) {
        use std::os::unix::net::UnixListener;
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let sock_path = std::env::temp_dir().join(format!(
            "droska-remote-backend-test-{}-{}.sock",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded_srv = Arc::clone(&recorded);
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            let mut turns = events_per_turn.into_iter();
            loop {
                line.clear();
                if reader.read_line(&mut line).unwrap() == 0 {
                    break;
                }
                let req: ClientRequest = serde_json::from_str(line.trim()).unwrap();
                let is_close = matches!(req, ClientRequest::Close);
                recorded_srv.lock().unwrap().push(req);
                if is_close {
                    break;
                }
                for event in turns.next().expect("unexpected request turn") {
                    let encoded = serde_json::to_string(&event).unwrap();
                    stream.write_all(encoded.as_bytes()).unwrap();
                    stream.write_all(b"\n").unwrap();
                }
                stream.flush().unwrap();
            }
        });
        (sock_path, recorded, handle)
    }

    #[cfg(unix)]
    #[test]
    fn remote_backend_retries_malformed_xml_and_succeeds() {
        let tools = vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } },
                        "required": ["path"]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "ticket__edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ticket_subject": { "type": "string" },
                            "ticket_rationale": { "type": "string" },
                            "ticket_predicted_outcome": { "type": "string" },
                            "path": { "type": "string" },
                            "old_text": { "type": "string" },
                            "new_text": { "type": "string" },
                            "replace_all": { "type": "boolean" }
                        },
                        "required": [
                            "ticket_subject",
                            "ticket_rationale",
                            "ticket_predicted_outcome",
                            "path",
                            "old_text",
                            "new_text"
                        ]
                    }
                }
            }),
        ];
        let (sock_path, recorded, handle) = spawn_mock_infer_server(vec![
            vec![ServerEvent::TurnError {
                kind: TurnErrorKind::Malformed,
                message: "bad xml".to_owned(),
                stats: TurnStats::default(),
                token_trace: None,
            }],
            vec![ServerEvent::Done {
                parsed: ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("ok".to_owned()),
                    tool_calls: Vec::new(),
                },
                stats: TurnStats::default(),
                token_trace: None,
            }],
        ]);
        let mut backend = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_path.display()),
            ReasoningEffort::High,
            512,
            None,
        );
        let resp = backend.start_turn("sys", "usr", &tools, &mut |_| {}).unwrap();
        drop(backend);
        handle.join().unwrap();
        let _ = std::fs::remove_file(&sock_path);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        let ClientRequest::ContinueUser { message } = &reqs[1] else {
            panic!("expected ContinueUser retry, got {:?}", reqs[1]);
        };
        assert!(message.contains("STOP — INVALID TOOL CALL XML"));
        assert!(message.contains("bad xml"));
        assert!(message.contains("ticket__edit_file"));
        assert!(!message.contains("<tool_call>"));
        assert!(!message.contains("</tool_call>"));
        assert!(message.contains("<function=ticket__edit_file>"));
        for param in [
            "ticket_subject",
            "ticket_rationale",
            "ticket_predicted_outcome",
            "path",
            "old_text",
            "new_text",
        ] {
            assert!(
                message.contains(&format!("<parameter={param}>...</parameter>")),
                "missing parameter tag {param} in:\n{message}"
            );
        }
        assert_eq!(resp.content.as_deref(), Some("ok"));
    }

    #[test]
    fn loud_hints_include_all_required_ticket_edit_params_on_hallucinated_patch_tag() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "ticket__edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_subject": { "type": "string" },
                        "ticket_rationale": { "type": "string" },
                        "ticket_predicted_outcome": { "type": "string" },
                        "path": { "type": "string" },
                        "old_text": { "type": "string" },
                        "new_text": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    },
                    "required": [
                        "ticket_subject",
                        "ticket_rationale",
                        "ticket_predicted_outcome",
                        "path",
                        "old_text",
                        "new_text"
                    ]
                }
            }
        })];
        let xml_msg = format_malformed_xml_retry_message(
            "invalid parameter name in <parameter=...>: \"ticket_patch=@@ -5,6 +5,6 @@\"",
            &tools,
        );
        let schema_msg =
            format_tool_schema_correction_hint("ticket__edit_file", &serde_json::json!({}), &tools);
        let unknown_msg = unknown_tool_hint("ticket__patch_file", &tools);

        for msg in [&xml_msg, &schema_msg, &unknown_msg] {
            assert!(
                msg.contains("WAS EXECUTED") || msg.contains("was not executed"),
                "missing rejection header: {msg}"
            );
            assert!(
                !msg.contains("<tool_call>") && !msg.contains("</tool_call>"),
                "must not embed <tool_call> blocks in:\n{msg}"
            );
            for bad in ["ticket_patch", "ticket_hunk", "ticket_diff_text", "ticket__patch_file"] {
                assert!(
                    !msg.contains(bad),
                    "bad token {bad} must not appear in:\n{msg}"
                );
            }
            assert!(
                msg.contains("<function=ticket__edit_file>"),
                "expected <function=ticket__edit_file> tag in:\n{msg}"
            );
            for param in [
                "ticket_subject",
                "ticket_rationale",
                "ticket_predicted_outcome",
                "path",
                "old_text",
                "new_text",
            ] {
                assert!(
                    msg.contains(&format!("<parameter={param}>...</parameter>")),
                    "expected <parameter={param}>...</parameter> tag in:\n{msg}"
                );
                assert!(
                    msg.matches(param).count() >= 2,
                    "expected >=2 occurrences of {param} in:\n{msg}"
                );
            }
        }
        assert!(xml_msg.contains("invalid parameter name in <parameter=...>"));
        assert!(xml_msg.contains("Optional: `replace_all`"));
        assert!(schema_msg.contains("REJECTED — `ticket__edit_file` was not executed"));
        assert!(unknown_msg.contains("Unknown tool was not executed"));
    }

    #[test]
    fn missing_prefix_diagnostics_report_all_missing_prefixes_without_echoing_bad_names() {
        let tools = vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "ticket__write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ticket_subject": { "type": "string" },
                            "ticket_rationale": { "type": "string" },
                            "ticket_predicted_outcome": { "type": "string" },
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": [
                            "ticket_subject",
                            "ticket_rationale",
                            "ticket_predicted_outcome",
                            "path",
                            "content"
                        ]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "ticket__edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ticket_subject": { "type": "string" },
                            "path": { "type": "string" }
                        },
                        "required": ["ticket_subject", "path"]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "python__run_tests",
                    "parameters": { "type": "object", "properties": {} }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "rust__run_tests",
                    "parameters": { "type": "object", "properties": {} }
                }
            }),
        ];

        let bad_args = serde_json::json!({
            "subject": "x",
            "rationale": "y",
            "predicted_outcome": "z",
            "path": "solution.py",
            "content": "pass"
        });
        let lines = format_missing_param_prefix_lines("ticket__write_file", &bad_args, &tools);
        assert_eq!(
            lines,
            vec![
                "prefix `ticket_` missing for parameter `ticket_subject`",
                "prefix `ticket_` missing for parameter `ticket_rationale`",
                "prefix `ticket_` missing for parameter `ticket_predicted_outcome`",
            ]
        );
        let hint = format_tool_schema_correction_hint("ticket__write_file", &bad_args, &tools);
        for line in &lines {
            assert!(hint.contains(line), "missing {line} in:\n{hint}");
        }
        for bare in ["`subject`", "`rationale`", "`predicted_outcome`"] {
            assert!(!hint.contains(bare), "must not echo bare {bare} in:\n{hint}");
        }

        let tool_diag = missing_tool_prefix_diagnostic("edit_file", &tools);
        assert_eq!(
            tool_diag,
            Some(("ticket__".to_owned(), "ticket__edit_file".to_owned()))
        );
        let tool_hint = unknown_tool_hint("edit_file", &tools);
        assert!(tool_hint.contains("prefix `ticket__` missing for tool `ticket__edit_file`"));
        assert!(!tool_hint.contains("`edit_file`"));

        let schema_tool_hint =
            format_tool_schema_correction_hint("edit_file", &serde_json::json!({}), &tools);
        assert!(schema_tool_hint.contains("prefix `ticket__` missing for tool `ticket__edit_file`"));
        assert!(!schema_tool_hint.contains("`edit_file`"));

        assert_eq!(missing_tool_prefix_diagnostic("run_tests", &tools), None);
    }

    #[cfg(unix)]
    #[test]
    fn remote_backend_fails_after_exhausting_parse_retries() {
        let events = (0..=MAX_PARSE_RETRIES)
            .map(|_| {
                vec![ServerEvent::TurnError {
                    kind: TurnErrorKind::Malformed,
                    message: "still bad".to_owned(),
                    stats: TurnStats::default(),
                    token_trace: None,
                }]
            })
            .collect();
        let (sock_path, recorded, handle) = spawn_mock_infer_server(events);
        let mut backend = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_path.display()),
            ReasoningEffort::High,
            512,
            None,
        );
        let err = backend.start_turn("sys", "usr", &[], &mut |_| {}).unwrap_err();
        drop(backend);
        handle.join().unwrap();
        let _ = std::fs::remove_file(&sock_path);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), MAX_PARSE_RETRIES + 2);
        assert!(matches!(err, AgentError::ContractViolation(msg) if msg == "still bad"));
    }

    #[cfg(unix)]
    #[test]
    fn remote_backend_does_not_retry_max_tokens_cutoff() {
        let (sock_path, recorded, handle) = spawn_mock_infer_server(vec![vec![
            ServerEvent::TurnError {
                kind: TurnErrorKind::MaxTokens,
                message: "hit max_tokens".to_owned(),
                stats: TurnStats::default(),
                token_trace: None,
            },
        ]]);
        let mut backend = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_path.display()),
            ReasoningEffort::High,
            512,
            None,
        );
        let err = backend.start_turn("sys", "usr", &[], &mut |_| {}).unwrap_err();
        drop(backend);
        handle.join().unwrap();
        let _ = std::fs::remove_file(&sock_path);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(matches!(err, AgentError::ContractViolation(msg) if msg == "hit max_tokens"));
    }

    #[cfg(unix)]
    #[test]
    fn remote_backend_retries_aborted_repetition_loop_and_succeeds() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "ticket__edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_subject": { "type": "string" },
                        "path": { "type": "string" }
                    },
                    "required": ["ticket_subject", "path"]
                }
            }
        })];
        let (sock_path, recorded, handle) = spawn_mock_infer_server(vec![
            vec![ServerEvent::TurnError {
                kind: TurnErrorKind::AbortedLoop,
                message: "looped".to_owned(),
                stats: TurnStats::default(),
                token_trace: None,
            }],
            vec![ServerEvent::Done {
                parsed: ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("recovered".to_owned()),
                    tool_calls: Vec::new(),
                },
                stats: TurnStats::default(),
                token_trace: None,
            }],
        ]);
        let mut backend = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_path.display()),
            ReasoningEffort::High,
            512,
            None,
        );
        let resp = backend.start_turn("sys", "usr", &tools, &mut |_| {}).unwrap();
        drop(backend);
        handle.join().unwrap();
        let _ = std::fs::remove_file(&sock_path);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        let ClientRequest::ContinueUser { message } = &reqs[1] else {
            panic!("expected ContinueUser retry, got {:?}", reqs[1]);
        };
        assert!(message.contains("STOP — REPETITION LOOP ABORTED"));
        assert!(message.contains("repetition loop"));
        assert!(message.contains("ticket__edit_file"));
        assert!(!message.contains("<tool_call>"));
        assert!(!message.contains("</tool_call>"));
        assert!(message.contains("<function=ticket__edit_file>"));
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

    #[cfg(unix)]
    #[test]
    fn remote_backend_missing_think_close_and_conversational_loop_retry_prompts() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }
            }
        })];

        // 1. Missing </think> error must NOT scream INVALID TOOL CALL XML.
        let (sock_think, rec_think, handle_think) = spawn_mock_infer_server(vec![
            vec![ServerEvent::TurnError {
                kind: TurnErrorKind::Malformed,
                message: "incomplete assistant block: missing </think>".to_owned(),
                stats: TurnStats::default(),
                token_trace: None,
            }],
            vec![ServerEvent::Done {
                parsed: ParsedAssistantResponse {
                    reasoning_content: Some("brief".to_owned()),
                    content: Some("Direct answer".to_owned()),
                    tool_calls: Vec::new(),
                },
                stats: TurnStats::default(),
                token_trace: None,
            }],
        ]);
        let mut backend_think = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_think.display()),
            ReasoningEffort::High,
            512,
            None,
        )
        .with_conversational(true);
        assert!(backend_think.starts_in_thinking());

        let prior = vec![ChatMessage::user("earlier"), ChatMessage::assistant(Some("ok".to_owned()), None, Vec::new())];
        let resp = backend_think
            .start_turn_with_history("sys", &prior, "usr", &tools, &mut |_| {})
            .unwrap();
        assert_eq!(resp.content.as_deref(), Some("Direct answer"));
        drop(backend_think);
        handle_think.join().unwrap();
        let _ = std::fs::remove_file(&sock_think);

        let reqs_think = rec_think.lock().unwrap();
        assert_eq!(reqs_think.len(), 3);
        match &reqs_think[0] {
            ClientRequest::StartTurn { history, .. } => assert_eq!(history, &prior),
            other => panic!("expected StartTurn, got {other:?}"),
        }
        let ClientRequest::ContinueUser { message } = &reqs_think[1] else {
            panic!("expected ContinueUser retry, got {:?}", reqs_think[1]);
        };
        assert!(!message.contains("STOP — INVALID TOOL CALL XML"), "{message}");
        assert!(message.contains("</think>"), "{message}");

        // 2. Conversational mode AbortedLoop must NOT force emitting a tool call.
        let (sock_loop, rec_loop, handle_loop) = spawn_mock_infer_server(vec![
            vec![ServerEvent::TurnError {
                kind: TurnErrorKind::AbortedLoop,
                message: "repetition loop".to_owned(),
                stats: TurnStats::default(),
                token_trace: None,
            }],
            vec![ServerEvent::Done {
                parsed: ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("Concise answer".to_owned()),
                    tool_calls: Vec::new(),
                },
                stats: TurnStats::default(),
                token_trace: None,
            }],
        ]);
        let mut backend_loop = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_loop.display()),
            ReasoningEffort::Off,
            512,
            None,
        )
        .with_conversational(true);
        assert!(!backend_loop.starts_in_thinking());

        let resp_loop = backend_loop
            .start_turn("sys", "usr", &tools, &mut |_| {})
            .unwrap();
        assert_eq!(resp_loop.content.as_deref(), Some("Concise answer"));
        drop(backend_loop);
        handle_loop.join().unwrap();
        let _ = std::fs::remove_file(&sock_loop);

        let reqs_loop = rec_loop.lock().unwrap();
        let ClientRequest::ContinueUser { message } = &reqs_loop[1] else {
            panic!("expected ContinueUser retry, got {:?}", reqs_loop[1]);
        };
        assert!(!message.contains("Emit ONE concise, valid tool call"), "{message}");
        assert!(message.contains("answering the user directly"), "{message}");
        assert!(message.contains("read_file"), "{message}");
    }

    #[test]
    fn backend_provider_model_identity_matches_configured_backend() {
        let qwen_local = BackendProvider::Qwen4 {
            model: Arc::new(SharedQwen4::new(None)),
            reasoning_effort: ReasoningEffort::High,
            max_tokens: 1024,
            temperature: None,
        };
        assert_eq!(qwen_local.model_identity(), "Qwen4");

        let qwen_remote = BackendProvider::Qwen4Remote {
            addr: "127.0.0.1:9999".to_owned(),
            reasoning_effort: ReasoningEffort::High,
            max_tokens: 1024,
            temperature: None,
        };
        assert_eq!(qwen_remote.model_identity(), "Qwen4");

        let openai = BackendProvider::OpenAi {
            client: Arc::new(OpenAiClient::new(crate::openai::OpenAiConfig {
                api_base: "http://127.0.0.1:8080/v1".to_owned(),
                model: "Qwen/Qwen3-Coder-Next".to_owned(),
                api_key: None,
            })),
            max_tokens: None,
            temperature: None,
        };
        assert_eq!(openai.model_identity(), "Qwen/Qwen3-Coder-Next");

        let pi_named = BackendProvider::Pi(PiConfig {
            pi_bin: "pi".to_owned(),
            model: Some("gemini-2.5-pro".to_owned()),
            provider: None,
        });
        assert_eq!(pi_named.model_identity(), "gemini-2.5-pro");

        let pi_default = BackendProvider::Pi(PiConfig::default());
        assert_eq!(pi_default.model_identity(), "pi");
    }

    #[cfg(unix)]
    #[test]
    fn remote_backend_captures_multiturn_token_trace_excluding_failed_retry() {
        use crate::transcript_recorder::TranscriptRecorder;
        use droska_infer_proto::serve::TurnTokenTrace;
        use droska_protocol::{Role, TranscriptOutcome};
        use std::ffi::OsStr;

        assert!(!parse_record_token_trace_flag(None));
        assert!(!parse_record_token_trace_flag(Some(OsStr::new("0"))));
        assert!(!parse_record_token_trace_flag(Some(OsStr::new("true"))));
        assert!(parse_record_token_trace_flag(Some(OsStr::new("1"))));

        let init_git_repo = |label: &str| {
            let dir = std::env::temp_dir().join(format!(
                "droska-trace-rec-{label}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let run = |args: &[&str]| {
                let status = std::process::Command::new("git")
                    .current_dir(&dir)
                    .args(args)
                    .status()
                    .unwrap();
                assert!(status.success(), "git {args:?} failed");
            };
            run(&["init", "-b", "main"]);
            run(&["config", "user.email", "test@example.com"]);
            run(&["config", "user.name", "Test"]);
            std::fs::write(dir.join("README.md"), "init\n").unwrap();
            run(&["add", "README.md"]);
            run(&["commit", "-m", "init"]);
            dir
        };

        // 1. Enabled: requests return_token_trace + include_logprobs, skips failed attempt,
        //    persists RolloutTokenTrace on transcript with exact invariants.
        let (sock_on, rec_on, handle_on) = spawn_mock_infer_server(vec![
            // Turn 1 succeeds
            vec![ServerEvent::Done {
                parsed: ParsedAssistantResponse {
                    reasoning_content: Some("r1".to_owned()),
                    content: Some("call".to_owned()),
                    tool_calls: Vec::new(),
                },
                stats: TurnStats::default(),
                token_trace: Some(TurnTokenTrace {
                    prompt_ids: vec![1, 2, 3],
                    generated_ids: vec![10, 11],
                    generated_logprobs: vec![-0.2, -0.5],
                }),
            }],
            // Turn 2 fails (Malformed) -> retried internally, MUST be excluded from trace
            vec![ServerEvent::TurnError {
                kind: TurnErrorKind::Malformed,
                message: "missing </think>".to_owned(),
                stats: TurnStats::default(),
                token_trace: None,
            }],
            // Turn 2 retry succeeds; prompt_ids includes the rolled-back turn's prompt + close tokens + retry suffix
            vec![ServerEvent::Done {
                parsed: ParsedAssistantResponse {
                    reasoning_content: Some("r2".to_owned()),
                    content: Some("done".to_owned()),
                    tool_calls: Vec::new(),
                },
                stats: TurnStats::default(),
                token_trace: Some(TurnTokenTrace {
                    prompt_ids: vec![20, 21, 22, 23],
                    generated_ids: vec![30, 31, 32],
                    generated_logprobs: vec![-0.1, -0.3, -0.7],
                }),
            }],
        ]);
        let mut backend_on = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_on.display()),
            ReasoningEffort::High,
            128,
            Some(0.0),
        )
        .with_record_token_trace(true);
        let mut recorder = TranscriptRecorder::new(Role::Requester, "plan_experiment");
        recorder.push_system("sys");
        recorder.push_user("u1");
        let p1 = backend_on.start_turn("sys", "u1", &[], &mut |_| {}).unwrap();
        recorder.push_assistant_parsed(&p1);
        let p2 = backend_on
            .continue_with_tool_results(
                &[ToolResultMessage {
                    call_id: None,
                    content: "tool out".to_owned(),
                }],
                &mut |_| {},
            )
            .unwrap();
        recorder.push_assistant_parsed(&p2);
        recorder.set_token_trace(backend_on.take_token_trace());
        let repo_on = init_git_repo("on");
        recorder.finish_and_record(&repo_on, TranscriptOutcome::Succeeded, None);
        drop(backend_on);
        handle_on.join().unwrap();
        let _ = std::fs::remove_file(&sock_on);

        let reqs_on = rec_on.lock().unwrap();
        match &reqs_on[0] {
            ClientRequest::StartTurn {
                return_token_trace,
                include_logprobs,
                ..
            } => {
                assert!(*return_token_trace);
                assert!(*include_logprobs);
            }
            other => panic!("expected StartTurn, got {other:?}"),
        }

        let trs_on = droska_store::transcript::list_transcripts(&repo_on).unwrap();
        assert_eq!(trs_on.len(), 1);
        let trace = trs_on[0].token_trace.as_ref().expect("token_trace recorded");
        assert_eq!(trace.token_ids, vec![1, 2, 3, 10, 11, 20, 21, 22, 23, 30, 31, 32]);
        assert_eq!(
            trace.assistant_mask,
            vec![
                false, false, false, true, true, false, false, false, false, true, true, true
            ]
        );
        assert_eq!(trace.assistant_mask.len(), trace.token_ids.len());
        let score_pos_count = (1..trace.token_ids.len())
            .filter(|&i| trace.assistant_mask[i])
            .count();
        assert_eq!(trace.student_logprobs.len(), score_pos_count);
        assert_eq!(trace.student_logprobs, vec![-0.2, -0.5, -0.1, -0.3, -0.7]);
        let _ = std::fs::remove_dir_all(&repo_on);

        // 2. Disabled: sends false flags and leaves transcript.token_trace as None (omitted in JSON).
        let (sock_off, rec_off, handle_off) = spawn_mock_infer_server(vec![vec![
            ServerEvent::Done {
                parsed: ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("ok".to_owned()),
                    tool_calls: Vec::new(),
                },
                stats: TurnStats::default(),
                token_trace: None,
            },
        ]]);
        let mut backend_off = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_off.display()),
            ReasoningEffort::Off,
            64,
            Some(0.0),
        )
        .with_record_token_trace(false);
        let mut recorder_off = TranscriptRecorder::new(Role::Verifier, "verify");
        let p_off = backend_off.start_turn("sys", "u1", &[], &mut |_| {}).unwrap();
        recorder_off.push_assistant_parsed(&p_off);
        recorder_off.set_token_trace(backend_off.take_token_trace());
        let repo_off = init_git_repo("off");
        recorder_off.finish_and_record(&repo_off, TranscriptOutcome::Succeeded, None);
        drop(backend_off);
        handle_off.join().unwrap();
        let _ = std::fs::remove_file(&sock_off);

        let reqs_off = rec_off.lock().unwrap();
        match &reqs_off[0] {
            ClientRequest::StartTurn {
                return_token_trace,
                include_logprobs,
                ..
            } => {
                assert!(!*return_token_trace);
                assert!(!*include_logprobs);
            }
            other => panic!("expected StartTurn, got {other:?}"),
        }
        let trs_off = droska_store::transcript::list_transcripts(&repo_off).unwrap();
        assert_eq!(trs_off.len(), 1);
        assert_eq!(trs_off[0].token_trace, None);
        assert!(serde_json::to_value(&trs_off[0]).unwrap().get("token_trace").is_none());
        let _ = std::fs::remove_dir_all(&repo_off);
    }

    #[cfg(unix)]
    #[test]
    fn remote_backend_preserves_failed_trace_on_max_tokens_and_exhausted_retries() {
        use droska_infer_proto::serve::TurnTokenTrace;

        // 1. MaxTokens with generated tokens flushes trace into take_token_trace().
        let (sock_mt, _, handle_mt) = spawn_mock_infer_server(vec![vec![ServerEvent::TurnError {
            kind: TurnErrorKind::MaxTokens,
            message: "max".to_owned(),
            stats: TurnStats::default(),
            token_trace: Some(TurnTokenTrace {
                prompt_ids: vec![1, 2],
                generated_ids: vec![3, 4],
                generated_logprobs: vec![-0.2, -0.4],
            }),
        }]]);
        let mut b_mt = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_mt.display()),
            ReasoningEffort::High,
            8,
            Some(0.0),
        )
        .with_record_token_trace(true);
        assert!(b_mt.start_turn("sys", "u", &[], &mut |_| {}).is_err());
        let tr_mt = b_mt.take_token_trace().expect("max_tokens trace preserved");
        assert_eq!(tr_mt.token_ids, vec![1, 2, 3, 4]);
        assert_eq!(tr_mt.assistant_mask, vec![false, false, true, true]);
        assert_eq!(tr_mt.student_logprobs, vec![-0.2, -0.4]);
        drop(b_mt);
        handle_mt.join().unwrap();
        let _ = std::fs::remove_file(&sock_mt);

        // 2. MaxTokens with zero generated tokens is filtered out by assistant_mask check.
        let (sock_empty, _, handle_empty) =
            spawn_mock_infer_server(vec![vec![ServerEvent::TurnError {
                kind: TurnErrorKind::MaxTokens,
                message: "max0".to_owned(),
                stats: TurnStats::default(),
                token_trace: Some(TurnTokenTrace {
                    prompt_ids: vec![1, 2],
                    generated_ids: Vec::new(),
                    generated_logprobs: Vec::new(),
                }),
            }]]);
        let mut b_empty = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_empty.display()),
            ReasoningEffort::High,
            0,
            Some(0.0),
        )
        .with_record_token_trace(true);
        assert!(b_empty.start_turn("sys", "u", &[], &mut |_| {}).is_err());
        assert_eq!(b_empty.take_token_trace(), None);
        drop(b_empty);
        handle_empty.join().unwrap();
        let _ = std::fs::remove_file(&sock_empty);

        // 3. Exhausted retries keep the last non-empty failed trace even if final attempt had empty generated_ids.
        let (sock_exh, _, handle_exh) = spawn_mock_infer_server(vec![
            vec![ServerEvent::TurnError {
                kind: TurnErrorKind::Malformed,
                message: "bad1".to_owned(),
                stats: TurnStats::default(),
                token_trace: Some(TurnTokenTrace {
                    prompt_ids: vec![5, 6],
                    generated_ids: vec![7, 8],
                    generated_logprobs: vec![-0.5, -0.6],
                }),
            }],
            vec![ServerEvent::TurnError {
                kind: TurnErrorKind::AbortedLoop,
                message: "loop2".to_owned(),
                stats: TurnStats::default(),
                token_trace: Some(TurnTokenTrace {
                    prompt_ids: vec![5, 6, 9],
                    generated_ids: vec![10],
                    generated_logprobs: vec![-0.9],
                }),
            }],
            vec![ServerEvent::TurnError {
                kind: TurnErrorKind::Malformed,
                message: "empty3".to_owned(),
                stats: TurnStats::default(),
                token_trace: Some(TurnTokenTrace {
                    prompt_ids: vec![5, 6, 9, 11],
                    generated_ids: Vec::new(),
                    generated_logprobs: Vec::new(),
                }),
            }],
        ]);
        let mut b_exh = RemoteQwen4ChatBackend::new(
            format!("unix:{}", sock_exh.display()),
            ReasoningEffort::High,
            16,
            Some(0.0),
        )
        .with_record_token_trace(true);
        assert!(b_exh.start_turn("sys", "u", &[], &mut |_| {}).is_err());
        let tr_exh = b_exh
            .take_token_trace()
            .expect("last non-empty failed trace preserved");
        assert_eq!(tr_exh.token_ids, vec![5, 6, 9, 10]);
        assert_eq!(tr_exh.assistant_mask, vec![false, false, false, true]);
        assert_eq!(tr_exh.student_logprobs, vec![-0.9]);
        drop(b_exh);
        handle_exh.join().unwrap();
        let _ = std::fs::remove_file(&sock_exh);
    }
}
