//! `pi` CLI LLM backend implementing [`WootBackend`] and [`ReviewBackend`].
//!
//! Invokes `pi --mode json --print --no-session --no-tools --no-mcp` so `pi` acts purely as an
//! LLM engine using whatever provider/auth/model is configured in `pi`, while Droska retains full
//! control over tool execution, role gating, and SIM reverts.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use droska_infer::tokenizer::{ParsedAssistantResponse, ToolCall};
use droska_protocol::{
    MikadoStartExperimentOutput, ToolBackendKind, ToolError, ToolErrorCode,
};
use droska_tools::{ToolRegistry, WizardExecutor, WizardToolRequest, sim};
use serde_json::Value;

use crate::error::AgentError;
use crate::requester::{
    PrerequisiteDiscoveryOutput, SimRequester, run_prerequisite_discovery_with_backend,
    run_requester_with_backend,
};
use crate::review::{
    ReviewBackend, ReviewOutcome, SimReviewer, ToolResultMessage,
    run_review_for_event_loop_with_backend,
};
use crate::woot::{
    WootBackend, execute_multi_shot_wizard_tool_with_backend,
    execute_single_shot_wizard_tool_with_backend,
};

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
        let mut cmd = Command::new(&self.cfg.pi_bin);
        cmd.args([
            "--mode",
            "json",
            "--print",
            "--no-session",
            "--no-tools",
            "--no-mcp",
            "--system-prompt",
            system_prompt,
        ]);
        if let Some(ref provider) = self.cfg.provider {
            cmd.args(["--provider", provider]);
        }
        if let Some(ref model) = self.cfg.model {
            cmd.args(["--model", model]);
        }
        let full_prompt = format!(
            "{user_prompt}\n\nIMPORTANT: Native tool calling is disabled in this mode. You MUST output plain text containing one or more `<tool_call>{{\"name\": \"...\", \"arguments\": {{...}}}}</tool_call>` blocks. Never return empty text."
        );
        cmd.arg(&full_prompt)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|err| {
            AgentError::InvalidArgs(format!(
                "failed to spawn pi CLI '{}': {err}",
                self.cfg.pi_bin
            ))
        })?;

        let stdout = child.stdout.take().ok_or_else(|| {
            AgentError::ContractViolation("failed to capture pi stdout".to_owned())
        })?;
        let reader = BufReader::new(stdout);
        let mut lines = Vec::new();
        for line_res in reader.lines() {
            let line = line_res.map_err(|err| {
                AgentError::ContractViolation(format!("failed reading pi stdout: {err}"))
            })?;
            if let Some(delta) = extract_stream_delta(&line) {
                on_chunk(&delta);
            }
            lines.push(line);
        }

        let output = child.wait_with_output().map_err(|err| {
            AgentError::ContractViolation(format!("failed waiting for pi: {err}"))
        })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(AgentError::ContractViolation(format!(
                "pi exited with {}: {}",
                output.status,
                stderr.trim()
            )));
        }

        Ok(parse_pi_json_events(&lines))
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

/// Extract `<tool_call>{...}</tool_call>` blocks from assistant text into [`ToolCall`]s.
pub fn extract_tool_calls_from_text(text: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut rest = text;
    let mut idx = 0usize;
    while let Some(start) = rest.find("<tool_call>") {
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            break;
        };
        let raw = after[..end].trim();
        if let Ok(val) = serde_json::from_str::<Value>(raw)
            && let Some(name) = val.get("name").and_then(Value::as_str)
        {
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
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    calls
}

/// Parse NDJSON lines emitted by `pi --mode json --print` into a [`ParsedAssistantResponse`].
pub fn parse_pi_json_events(lines: &[String]) -> ParsedAssistantResponse {
    let mut text_acc = String::new();
    let mut reasoning_acc = String::new();

    for line in lines {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        match val.get("type").and_then(Value::as_str) {
            Some("message_update") => {
                if let Some(ev) = val.get("assistantMessageEvent") {
                    let ev_type = ev.get("type").and_then(Value::as_str).unwrap_or("");
                    if let Some(delta) = ev.get("delta").and_then(Value::as_str) {
                        if ev_type.contains("thinking") || ev_type.contains("reasoning") {
                            reasoning_acc.push_str(delta);
                        } else if ev_type.contains("text") {
                            text_acc.push_str(delta);
                        }
                    }
                }
            }
            Some("message_end") => {
                let is_assistant = val
                    .get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(Value::as_str)
                    == Some("assistant");
                if is_assistant
                    && text_acc.is_empty()
                    && let Some(content) = val
                        .get("message")
                        .and_then(|m| m.get("content"))
                        .and_then(Value::as_array)
                {
                    for part in content {
                        match part.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    text_acc.push_str(t);
                                }
                            }
                            Some("thinking") => {
                                if let Some(t) = part.get("thinking").and_then(Value::as_str) {
                                    reasoning_acc.push_str(t);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let tool_calls = extract_tool_calls_from_text(&text_acc);
    ParsedAssistantResponse {
        reasoning_content: if reasoning_acc.is_empty() {
            None
        } else {
            Some(reasoning_acc)
        },
        content: if text_acc.is_empty() {
            None
        } else {
            Some(text_acc)
        },
        tool_calls,
    }
}

impl WootBackend for PiBackend {
    fn generate_bash_call(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let full_sys = format!("{system_prompt}{}", Self::format_tools_instructions(tools));
        self.invoke_pi(&full_sys, user_prompt, on_chunk)
    }
}

impl ReviewBackend for PiBackend {
    fn start_turn(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        self.tools_prompt = Self::format_tools_instructions(tools);
        self.system_prompt = format!("{system_prompt}{}", self.tools_prompt);
        self.history.clear();
        self.history.push(("user".to_owned(), user_prompt.to_owned()));
        let parsed = self.invoke_pi(&self.system_prompt, user_prompt, on_chunk)?;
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
}

/// [`WizardExecutor`] backed by the `pi` CLI.
pub struct PiWizardExecutor {
    root: PathBuf,
    cfg: PiConfig,
}

impl PiWizardExecutor {
    pub fn new(root: PathBuf, cfg: PiConfig) -> Self {
        Self { root, cfg }
    }
}

impl WizardExecutor for PiWizardExecutor {
    fn execute_wizard_tool(&self, req: &WizardToolRequest<'_>) -> Result<Value, ToolError> {
        let cwd = req.cwd.unwrap_or(&self.root);
        let mut backend = PiBackend::new(self.cfg.clone());
        let mut noop = |_: &str| {};
        match req.descriptor.backend {
            ToolBackendKind::SingleShotWizard => {
                execute_single_shot_wizard_tool_with_backend(cwd, req, &mut backend, &mut noop)
            }
            ToolBackendKind::MultiShotWizard => {
                execute_multi_shot_wizard_tool_with_backend(cwd, req, &mut backend, &mut noop)
            }
            ToolBackendKind::Rust => Err(ToolError {
                code: ToolErrorCode::InvalidInput,
                message: "Rust-backed tool must not be dispatched to WizardExecutor".to_owned(),
            }),
        }
    }
}

/// [`SimReviewer`] backed by the `pi` CLI.
pub struct PiReviewRunner {
    cfg: PiConfig,
}

impl PiReviewRunner {
    pub fn new(cfg: PiConfig) -> Self {
        Self { cfg }
    }
}

impl SimReviewer for PiReviewRunner {
    fn review_ticket(&self, root: &Path, ticket_id: &str) -> Result<ReviewOutcome, AgentError> {
        let repo_root = sim::resolve_git_root(root)?;
        let mut backend = PiBackend::new(self.cfg.clone());
        let mut noop = |_: &str| {};
        run_review_for_event_loop_with_backend(&repo_root, Some(ticket_id), &mut backend, &mut noop)
    }
}

/// [`SimRequester`] backed by the `pi` CLI.
pub struct PiRequesterRunner {
    cfg: PiConfig,
    registry: Arc<ToolRegistry>,
}

impl PiRequesterRunner {
    pub fn new(cfg: PiConfig, registry: Arc<ToolRegistry>) -> Self {
        Self { cfg, registry }
    }
}

impl SimRequester for PiRequesterRunner {
    fn create_experiment_ticket(
        &self,
        root: &Path,
        goal_id: &str,
        node_id: &str,
    ) -> Result<MikadoStartExperimentOutput, AgentError> {
        let repo_root = sim::resolve_git_root(root)?;
        let mut backend = PiBackend::new(self.cfg.clone());
        let mut noop = |_: &str| {};
        run_requester_with_backend(
            &self.registry,
            &repo_root,
            goal_id,
            node_id,
            &mut backend,
            &mut noop,
        )
    }

    fn discover_prerequisites(
        &self,
        root: &Path,
        goal_id: &str,
        node_id: &str,
        failed_sim_ticket_id: &str,
    ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
        let repo_root = sim::resolve_git_root(root)?;
        let mut backend = PiBackend::new(self.cfg.clone());
        let mut noop = |_: &str| {};
        run_prerequisite_discovery_with_backend(
            &self.registry,
            &repo_root,
            goal_id,
            node_id,
            failed_sim_ticket_id,
            &mut backend,
            &mut noop,
        )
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
