//! `pi` CLI LLM backend implementing [`ChatBackend`].
//!
//! Invokes `pi --mode json --print --no-session --no-tools --no-mcp` so `pi` acts purely as an
//! LLM engine using whatever provider/auth/model is configured in `pi`, while Droska retains full
//! control over tool execution, role gating, and ticket reverts.

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use droska_infer_proto::tokenizer::{ChatMessage, ChatRole, ParsedAssistantResponse, ToolCall};
use serde_json::Value;

use crate::backend::{ChatBackend, ToolResultMessage};
use crate::error::AgentError;

/// Configuration for invoking `pi` as an LLM engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PiConfig {
    pub pi_bin: String,
    pub model: Option<String>,
    pub provider: Option<String>,
}

impl Default for PiConfig {
    fn default() -> Self {
        Self {
            pi_bin: "pi".to_owned(),
            model: None,
            provider: None,
        }
    }
}

const PI_TURN_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_PI_STDERR_BYTES: u64 = 64 * 1024;
const MAX_PI_FORMAT_RETRIES: usize = 2;
const MAX_PI_TRANSIENT_RETRIES: usize = 3;
const PI_TRANSIENT_BASE_DELAY: Duration = Duration::from_secs(2);
const PI_PROTOCOL_FOOTER: &str = r#"IMPORTANT: Native tool calling is disabled in this mode. Whenever your instructions require calling a tool (including terminal tools), emit each call verbatim as `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` in your visible response text. Do NOT leave your response text empty after thinking."#;

struct KillOnDrop(Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Droska LLM backend backed by the `pi` CLI (`--mode json --print --no-tools --no-mcp`).
pub struct PiBackend {
    cfg: PiConfig,
    system_prompt: String,
    tools_prompt: String,
    history: Vec<(String, String)>,
}

impl PiBackend {
    pub fn new(cfg: PiConfig) -> Self {
        Self {
            cfg,
            system_prompt: String::new(),
            tools_prompt: String::new(),
            history: Vec::new(),
        }
    }

    fn format_tools_instructions(tools: &[Value]) -> String {
        if tools.is_empty() {
            return String::new();
        }
        let schemas = serde_json::to_string_pretty(tools).unwrap_or_else(|_| "[]".to_owned());
        format!(
            "\n\nAvailable Droska tools (emit each tool call wrapped in <tool_call>{{\"name\": \"...\", \"arguments\": {{...}}}}</tool_call>):\n```json\n{schemas}\n```"
        )
    }

    fn build_full_prompt(&self) -> String {
        let mut out = String::new();
        for (role, text) in &self.history {
            out.push_str(&format!("[{role}]\n{text}\n\n"));
        }
        out
    }

    fn invoke_pi(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        invoke_with_retries(
            user_prompt,
            MAX_PI_FORMAT_RETRIES,
            MAX_PI_TRANSIENT_RETRIES,
            thread::sleep,
            |prompt| self.invoke_pi_once(system_prompt, prompt, on_chunk),
        )
    }

    fn invoke_pi_once(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let mut cmd = Command::new(&self.cfg.pi_bin);
        cmd.args([
            "--mode",
            "json",
            "--print",
            "--no-session",
            "--no-tools",
            "--no-mcp",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--system-prompt",
            system_prompt,
        ]);
        if let Some(ref provider) = self.cfg.provider {
            cmd.args(["--provider", provider]);
        }
        if let Some(ref model) = self.cfg.model {
            cmd.args(["--model", model]);
        }
        let full_prompt = format!("{user_prompt}\n\n{PI_PROTOCOL_FOOTER}");
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = KillOnDrop(cmd.spawn().map_err(|err| {
            AgentError::InvalidArgs(format!(
                "failed to spawn pi CLI '{}': {err}",
                self.cfg.pi_bin
            ))
        })?);

        let mut stdin = child.0.stdin.take().ok_or_else(|| {
            AgentError::ContractViolation("failed to capture pi stdin".to_owned())
        })?;
        let stdout = child.0.stdout.take().ok_or_else(|| {
            AgentError::ContractViolation("failed to capture pi stdout".to_owned())
        })?;
        let stderr = child.0.stderr.take().ok_or_else(|| {
            AgentError::ContractViolation("failed to capture pi stderr".to_owned())
        })?;

        let prompt_bytes = full_prompt.into_bytes();
        let stdin_handle = thread::spawn(move || {
            let _ = stdin.write_all(&prompt_bytes);
        });
        let stderr_handle = thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr.take(MAX_PI_STDERR_BYTES).read_to_end(&mut buf);
            buf
        });
        let (tx, rx) = mpsc::channel();
        let stdout_handle = thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line_res in reader.lines() {
                if tx.send(line_res).is_err() {
                    break;
                }
            }
        });

        let mut lines = Vec::new();
        loop {
            match rx.recv_timeout(PI_TURN_TIMEOUT) {
                Ok(Ok(line)) => {
                    if let Some(delta) = extract_stream_delta(&line) {
                        on_chunk(&delta);
                    }
                    lines.push(line);
                }
                Ok(Err(err)) => {
                    let _ = stdin_handle.join();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return Err(AgentError::Io(err));
                }
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {
                    drop(child);
                    let _ = stdin_handle.join();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return Err(AgentError::Http(format!(
                        "pi CLI timed out after {}s",
                        PI_TURN_TIMEOUT.as_secs()
                    )));
                }
            }
        }

        let status = child.0.wait().map_err(AgentError::Io)?;
        let _ = stdin_handle.join();
        let _ = stdout_handle.join();
        let stderr_bytes = stderr_handle.join().unwrap_or_default();
        if !status.success() {
            let stderr = String::from_utf8_lossy(&stderr_bytes);
            return Err(AgentError::Http(format!(
                "pi exited with {status}: {}",
                stderr.trim()
            )));
        }

        parse_pi_json_events_checked(&lines)
    }
}

fn invoke_with_retries(
    base_prompt: &str,
    max_format_retries: usize,
    max_transient_retries: usize,
    mut sleep_fn: impl FnMut(Duration),
    mut attempt_fn: impl FnMut(&str) -> Result<ParsedAssistantResponse, AgentError>,
) -> Result<ParsedAssistantResponse, AgentError> {
    let mut prompt = base_prompt.to_owned();
    let mut format_retries = 0usize;
    let mut transient_retries = 0usize;
    let total_format_attempts = max_format_retries + 1;
    loop {
        match attempt_fn(&prompt) {
            Ok(resp) => {
                if resp.content.is_none()
                    && resp.tool_calls.is_empty()
                    && format_retries < max_format_retries
                {
                    format_retries += 1;
                    eprintln!(
                        "[pi] empty assistant text after thinking (attempt {format_retries}/{total_format_attempts}); retrying..."
                    );
                    prompt = format!(
                        "{base_prompt}\n\nREMINDER: Your previous attempt produced empty text after thinking. Emit your visible response or `<tool_call>{{\"name\": \"...\", \"arguments\": {{...}}}}</tool_call>` block in plain text now."
                    );
                    continue;
                }
                return Ok(resp);
            }
            Err(AgentError::ContractViolation(msg)) if format_retries < max_format_retries => {
                format_retries += 1;
                eprintln!(
                    "[pi] malformed <tool_call> from pi (attempt {format_retries}/{total_format_attempts}): {msg}; retrying..."
                );
                prompt = format!(
                    "{base_prompt}\n\nREMINDER: Your previous `<tool_call>` block could not be parsed ({msg}). Emit strictly valid JSON inside `<tool_call>{{\"name\": \"...\", \"arguments\": {{...}}}}</tool_call>`."
                );
            }
            Err(AgentError::Http(msg))
                if crate::error::is_transient_error_message(&msg)
                    && transient_retries < max_transient_retries =>
            {
                let delay = PI_TRANSIENT_BASE_DELAY.saturating_mul(1u32 << transient_retries);
                transient_retries += 1;
                eprintln!(
                    "[pi] transient error (attempt {transient_retries}/{max_transient_retries}): {msg}; retrying in {delay:?}..."
                );
                sleep_fn(delay);
            }
            Err(err) => return Err(err),
        }
    }
}

fn extract_stream_delta(line: &str) -> Option<String> {
    let val: Value = serde_json::from_str(line).ok()?;
    if val.get("type").and_then(Value::as_str) == Some("message_update")
        && let Some(delta) = val
            .get("assistantMessageEvent")
            .and_then(|e| e.get("delta"))
            .and_then(Value::as_str)
    {
        return Some(delta.to_owned());
    }
    None
}

fn extract_tool_calls_checked(text: &str) -> Result<Vec<ToolCall>, AgentError> {
    let mut calls = Vec::new();
    let mut rest = text;
    let mut idx = 0usize;
    while let Some(start) = rest.find("<tool_call>") {
        let after = rest[start + "<tool_call>".len()..].trim_start();
        let mut de = serde_json::Deserializer::from_str(after).into_iter::<Value>();
        let val = match de.next() {
            Some(Ok(v)) => v,
            Some(Err(err)) => {
                return Err(AgentError::ContractViolation(format!(
                    "malformed JSON inside <tool_call> block from pi: {err}"
                )));
            }
            None => {
                return Err(AgentError::ContractViolation(
                    "empty <tool_call> block from pi".to_owned(),
                ));
            }
        };
        let byte_offset = de.byte_offset();
        let trailing = after[byte_offset..].trim_start();
        let Some(next_rest) = trailing.strip_prefix("</tool_call>") else {
            return Err(AgentError::ContractViolation(
                "unterminated <tool_call> block from pi (expected </tool_call>)".to_owned(),
            ));
        };
        let Some(name) = val.get("name").and_then(Value::as_str) else {
            return Err(AgentError::ContractViolation(
                "<tool_call> JSON missing string field 'name'".to_owned(),
            ));
        };
        let arguments = val
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        idx += 1;
        calls.push(ToolCall {
            id: Some(format!("pi_call_{idx}")),
            name: name.to_owned(),
            arguments,
        });
        rest = next_rest;
    }
    Ok(calls)
}

/// Extract `<tool_call>{...}</tool_call>` blocks from assistant text into [`ToolCall`]s.
pub fn extract_tool_calls_from_text(text: &str) -> Vec<ToolCall> {
    extract_tool_calls_checked(text).unwrap_or_default()
}

/// Parse NDJSON lines emitted by `pi --mode json --print` into a [`ParsedAssistantResponse`].
pub fn parse_pi_json_events(lines: &[String]) -> ParsedAssistantResponse {
    parse_pi_json_events_checked(lines).unwrap_or(ParsedAssistantResponse {
        reasoning_content: None,
        content: None,
        tool_calls: Vec::new(),
    })
}

fn parse_pi_json_events_checked(lines: &[String]) -> Result<ParsedAssistantResponse, AgentError> {
    let mut text_acc = String::new();
    let mut reasoning_acc = String::new();
    let mut saw_text_delta = false;
    let mut saw_thinking_delta = false;

    for line in lines {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        match val.get("type").and_then(Value::as_str) {
            Some("error") => {
                let err_msg = val
                    .get("errorMessage")
                    .or_else(|| val.get("message"))
                    .or_else(|| val.get("error"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown pi error");
                return Err(AgentError::Http(format!("pi error: {err_msg}")));
            }
            Some("message_update") => {
                if let Some(ev) = val.get("assistantMessageEvent") {
                    let ev_type = ev.get("type").and_then(Value::as_str).unwrap_or("");
                    if let Some(delta) = ev.get("delta").and_then(Value::as_str) {
                        if ev_type.contains("thinking") || ev_type.contains("reasoning") {
                            saw_thinking_delta = true;
                            reasoning_acc.push_str(delta);
                        } else if ev_type.contains("text") {
                            saw_text_delta = true;
                            text_acc.push_str(delta);
                        }
                    }
                }
            }
            Some("message_end") => {
                let msg = val.get("message");
                let is_assistant =
                    msg.and_then(|m| m.get("role")).and_then(Value::as_str) == Some("assistant");
                if is_assistant && let Some(m) = msg {
                    if let Some(stop_reason @ ("error" | "aborted")) =
                        m.get("stopReason").and_then(Value::as_str)
                    {
                        let err_msg = m
                            .get("errorMessage")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown pi error");
                        return Err(AgentError::Http(format!("pi {stop_reason}: {err_msg}")));
                    }
                    if let Some(content) = m.get("content").and_then(Value::as_array) {
                        for part in content {
                            match part.get("type").and_then(Value::as_str) {
                                Some("text") if !saw_text_delta => {
                                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                                        text_acc.push_str(t);
                                    }
                                }
                                Some("thinking") if !saw_thinking_delta => {
                                    if let Some(t) = part.get("thinking").and_then(Value::as_str) {
                                        reasoning_acc.push_str(t);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let tool_calls = extract_tool_calls_checked(&text_acc)?;
    let trimmed_content = text_acc.trim();
    let trimmed_reasoning = reasoning_acc.trim();
    Ok(ParsedAssistantResponse {
        reasoning_content: (!trimmed_reasoning.is_empty()).then(|| trimmed_reasoning.to_owned()),
        content: (!trimmed_content.is_empty()).then(|| trimmed_content.to_owned()),
        tool_calls,
    })
}

impl ChatBackend for PiBackend {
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
        self.tools_prompt = Self::format_tools_instructions(tools);
        self.system_prompt = format!("{system_prompt}{}", self.tools_prompt);
        self.history.clear();
        for msg in history {
            match msg.role {
                ChatRole::System => {
                    if let Some(c) = msg.content.as_deref().filter(|s| !s.is_empty()) {
                        self.history.push(("system".to_owned(), c.to_owned()));
                    }
                }
                ChatRole::User => {
                    self.history.push((
                        "user".to_owned(),
                        msg.content.clone().unwrap_or_default(),
                    ));
                }
                ChatRole::Assistant => {
                    let mut body = msg.content.clone().unwrap_or_default();
                    for tc in &msg.tool_calls {
                        if !body.is_empty() {
                            body.push('\n');
                        }
                        let call_json = serde_json::json!({
                            "name": tc.name,
                            "arguments": tc.arguments,
                        });
                        body.push_str(&format!("<tool_call>{call_json}</tool_call>"));
                    }
                    if !body.is_empty() {
                        self.history.push(("assistant".to_owned(), body));
                    }
                }
                ChatRole::Tool => {
                    let content = msg.content.as_deref().unwrap_or("");
                    self.history.push((
                        "tool".to_owned(),
                        format!("Tool result ({:?}):\n{content}\n\n", msg.tool_call_id),
                    ));
                }
            }
        }
        self.history.push(("user".to_owned(), user_prompt.to_owned()));
        let prompt = if history.is_empty() {
            user_prompt.to_owned()
        } else {
            self.build_full_prompt()
        };
        let parsed = self.invoke_pi(&self.system_prompt, &prompt, on_chunk)?;
        if let Some(ref c) = parsed.content {
            self.history.push(("assistant".to_owned(), c.clone()));
        }
        Ok(parsed)
    }

    fn continue_with_tool_results(
        &mut self,
        results: &[ToolResultMessage],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let mut combined = String::new();
        for r in results {
            combined.push_str(&format!("Tool result ({:?}):\n{}\n\n", r.call_id, r.content));
        }
        self.history.push(("tool".to_owned(), combined));
        let prompt = self.build_full_prompt();
        let parsed = self.invoke_pi(&self.system_prompt, &prompt, on_chunk)?;
        if let Some(ref c) = parsed.content {
            self.history.push(("assistant".to_owned(), c.clone()));
        }
        Ok(parsed)
    }

    fn continue_with_user_message(
        &mut self,
        message: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        self.history.push(("user".to_owned(), message.to_owned()));
        let prompt = self.build_full_prompt();
        let parsed = self.invoke_pi(&self.system_prompt, &prompt, on_chunk)?;
        if let Some(ref c) = parsed.content {
            self.history.push(("assistant".to_owned(), c.clone()));
        }
        Ok(parsed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pi_json_events_extracts_reasoning_text_and_tool_calls() {
        let lines = vec![
            r#"{"type":"message_update","assistantMessageEvent":{"type":"thinking_delta","delta":"Checking files."}}"#.to_owned(),
            r#"{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"<tool_call>{\"name\":\"keep\",\"arguments\":{\"observed_outcome\":\"ok\"}}</tool_call>"}}"#.to_owned(),
        ];
        let parsed = parse_pi_json_events(&lines);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Checking files."));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "keep");
        assert_eq!(parsed.tool_calls[0].arguments["observed_outcome"], "ok");
    }

    #[test]
    fn parse_pi_json_events_avoids_duplicate_thinking_and_handles_nested_closing_tag() {
        let lines = vec![
            r#"{"type":"message_update","assistantMessageEvent":{"type":"thinking_delta","delta":"Plan."}}"#.to_owned(),
            r#"{"type":"message_end","message":{"role":"assistant","content":[{"type":"thinking","thinking":"Plan."},{"type":"text","text":"<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"new_text\":\"</tool_call>\"}}</tool_call>"}]}}"#.to_owned(),
        ];
        let parsed = parse_pi_json_events_checked(&lines).unwrap();
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Plan."));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "edit_file");
        assert_eq!(parsed.tool_calls[0].arguments["new_text"], "</tool_call>");

        let malformed = vec![
            r#"{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"<tool_call>{bad json}</tool_call>"}]}}"#.to_owned(),
        ];
        assert!(parse_pi_json_events_checked(&malformed).is_err());
    }

    #[test]
    fn parse_pi_json_events_checked_reports_error_stop_reason_as_http() {
        let lines = vec![
            r#"{"type":"message_end","message":{"role":"assistant","stopReason":"error","errorMessage":"429 overloaded","content":[]}}"#.to_owned(),
        ];
        match parse_pi_json_events_checked(&lines) {
            Err(AgentError::Http(msg)) => {
                assert!(msg.contains("pi error"));
                assert!(msg.contains("429 overloaded"));
            }
            other => panic!("expected AgentError::Http, got {other:?}"),
        }

        let top_level_err = vec![r#"{"type":"error","message":"upstream reset"}"#.to_owned()];
        match parse_pi_json_events_checked(&top_level_err) {
            Err(AgentError::Http(msg)) => assert!(msg.contains("upstream reset")),
            other => panic!("expected AgentError::Http, got {other:?}"),
        }
    }

    #[test]
    fn invoke_with_retries_handles_format_and_transient_http_errors() {
        let mut empty_attempts = 0usize;
        let mut seen_prompts = Vec::new();
        let resp = invoke_with_retries("base prompt", 2, 3, |_| {}, |prompt| {
            seen_prompts.push(prompt.to_owned());
            empty_attempts += 1;
            if empty_attempts == 1 {
                Ok(ParsedAssistantResponse {
                    reasoning_content: Some("thinking only".to_owned()),
                    content: None,
                    tool_calls: Vec::new(),
                })
            } else {
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("done".to_owned()),
                    tool_calls: Vec::new(),
                })
            }
        })
        .unwrap();
        assert_eq!(empty_attempts, 2);
        assert_eq!(seen_prompts[0], "base prompt");
        assert!(seen_prompts[1].contains("empty text after thinking"));
        assert_eq!(resp.content.as_deref(), Some("done"));

        let mut malformed_attempts = 0usize;
        let resp2 = invoke_with_retries("base", 2, 3, |_| {}, |prompt| {
            malformed_attempts += 1;
            if malformed_attempts == 1 {
                Err(AgentError::ContractViolation("bad json".to_owned()))
            } else {
                assert!(prompt.contains("bad json"));
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("fixed".to_owned()),
                    tool_calls: Vec::new(),
                })
            }
        })
        .unwrap();
        assert_eq!(malformed_attempts, 2);
        assert_eq!(resp2.content.as_deref(), Some("fixed"));

        let mut transient_attempts = 0usize;
        let mut delays = Vec::new();
        let resp3 = invoke_with_retries(
            "base",
            2,
            3,
            |d| delays.push(d),
            |_| {
                transient_attempts += 1;
                if transient_attempts <= 2 {
                    Err(AgentError::Http(
                        "pi error: Interaction ended with status failed".to_owned(),
                    ))
                } else {
                    Ok(ParsedAssistantResponse {
                        reasoning_content: None,
                        content: Some("recovered".to_owned()),
                        tool_calls: Vec::new(),
                    })
                }
            },
        )
        .unwrap();
        assert_eq!(transient_attempts, 3);
        assert_eq!(delays, vec![Duration::from_secs(2), Duration::from_secs(4)]);
        assert_eq!(resp3.content.as_deref(), Some("recovered"));

        let mut non_retryable_attempts = 0usize;
        let mut non_retryable_delays = Vec::new();
        let err = invoke_with_retries(
            "base",
            2,
            3,
            |d| non_retryable_delays.push(d),
            |_| {
                non_retryable_attempts += 1;
                Err(AgentError::Http("pi error: invalid api key".to_owned()))
            },
        );
        assert_eq!(non_retryable_attempts, 1);
        assert!(non_retryable_delays.is_empty());
        assert!(matches!(err, Err(AgentError::Http(_))));
    }

    #[test]
    fn pi_backend_starts_in_thinking_is_false() {
        let backend = PiBackend::new(PiConfig::default());
        assert!(!backend.starts_in_thinking());
    }

    #[test]
    #[ignore]
    fn live_pi_backend_gemini_4_neon() {
        let mut backend = PiBackend::new(PiConfig {
            pi_bin: "pi".to_owned(),
            model: Some("gemini-4-neon".to_owned()),
            provider: None,
        });
        let mut streamed = String::new();
        let resp = backend
            .start_turn(
                r#"You are a test assistant. Emit exactly: <tool_call>{"name":"keep","arguments":{"observed_outcome":"ok"}}</tool_call>"#,
                "Respond now.",
                &[],
                &mut |chunk| streamed.push_str(chunk),
            )
            .unwrap();
        assert!(!streamed.is_empty());
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].name, "keep");
        assert_eq!(resp.tool_calls[0].arguments["observed_outcome"], "ok");
    }
}
