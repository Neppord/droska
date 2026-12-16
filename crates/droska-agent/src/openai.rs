use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use droska_infer::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
use droska_protocol::{MikadoStartExperimentOutput, ToolError};
use droska_tools::{ToolRegistry, WizardExecutor, WizardToolRequest, sim};
use serde_json::{Map, Value};

use crate::error::AgentError;
use crate::requester::{
    PrerequisiteDiscoveryOutput, SimRequester, run_prerequisite_discovery_with_backend,
    run_requester_with_backend,
};
use crate::review::{ReviewBackend, ReviewOutcome, SimReviewer, ToolResultMessage, run_review_with_backend};
use crate::woot::{WootBackend, agent_err_to_tool_err, execute_wizard_tool_with_backend};

pub const ENV_OPENAI_BASE_URL: &str = "OPENAI_BASE_URL";
pub const ENV_OPENAI_MODEL: &str = "OPENAI_MODEL";
pub const ENV_OPENAI_API_KEY: &str = "OPENAI_API_KEY";

const OPENAI_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_HTTP_ERR_BODY_BYTES: usize = 1024;

/// Configuration for an OpenAI-compatible Chat Completions inference endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiConfig {
    pub api_base: String,
    pub model: String,
    pub api_key: Option<String>,
}

impl OpenAiConfig {
    /// Return the resolved `/chat/completions` POST URL.
    pub fn chat_completions_url(&self) -> String {
        let trimmed = self.api_base.trim().trim_end_matches('/');
        if trimmed.ends_with("/chat/completions") {
            trimmed.to_owned()
        } else {
            format!("{trimmed}/chat/completions")
        }
    }
}

fn non_empty_trimmed(val: Option<String>) -> Option<String> {
    val.and_then(|s| {
        let t = s.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_owned())
        }
    })
}

/// Resolve an optional OpenAI endpoint config from CLI flags with environment variable fallbacks.
pub fn resolve_openai_config(
    cli_api_base: Option<String>,
    cli_model: Option<String>,
    cli_api_key: Option<String>,
) -> Result<Option<OpenAiConfig>, AgentError> {
    resolve_openai_config_with_env(
        cli_api_base,
        cli_model,
        cli_api_key,
        std::env::var(ENV_OPENAI_BASE_URL).ok(),
        std::env::var(ENV_OPENAI_MODEL).ok(),
        std::env::var(ENV_OPENAI_API_KEY).ok(),
    )
}

/// Pure resolver parameterized on environment values so CLI/env precedence can be unit-tested cleanly.
pub fn resolve_openai_config_with_env(
    cli_api_base: Option<String>,
    cli_model: Option<String>,
    cli_api_key: Option<String>,
    env_api_base: Option<String>,
    env_model: Option<String>,
    env_api_key: Option<String>,
) -> Result<Option<OpenAiConfig>, AgentError> {
    let cli_base = non_empty_trimmed(cli_api_base);
    let cli_mod = non_empty_trimmed(cli_model);
    let cli_key = non_empty_trimmed(cli_api_key);
    let api_base = cli_base.or_else(|| non_empty_trimmed(env_api_base));

    let Some(api_base) = api_base else {
        if cli_mod.is_some() || cli_key.is_some() {
            return Err(AgentError::InvalidArgs(format!(
                "--model and --api-key require --api-base or {ENV_OPENAI_BASE_URL}"
            )));
        }
        return Ok(None);
    };

    let model = cli_mod
        .or_else(|| non_empty_trimmed(env_model))
        .ok_or_else(|| {
            AgentError::InvalidArgs(format!(
                "OpenAI endpoint requires --model or {ENV_OPENAI_MODEL}"
            ))
        })?;
    let api_key = cli_key.or_else(|| non_empty_trimmed(env_api_key));

    Ok(Some(OpenAiConfig {
        api_base,
        model,
        api_key,
    }))
}

/// Shared CLI `--api-base` / `--model` / `--api-key` parser helper.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct OpenAiCliFlags {
    pub api_base: Option<String>,
    pub model: Option<String>,
    pub api_key: Option<String>,
}

impl OpenAiCliFlags {
    /// Consume `--api-base`, `--model`, or `--api-key` from `args` if `flag` matches.
    pub fn try_consume(
        &mut self,
        flag: &str,
        args: &mut dyn Iterator<Item = String>,
    ) -> Result<bool, String> {
        let (slot, expected) = match flag {
            "--api-base" => (&mut self.api_base, "a URL"),
            "--model" => (&mut self.model, "a model name"),
            "--api-key" => (&mut self.api_key, "a token"),
            _ => return Ok(false),
        };
        let val = args
            .next()
            .ok_or_else(|| format!("{flag} requires {expected}"))?;
        if slot.is_some() {
            return Err(format!("duplicate {flag} flag"));
        }
        *slot = Some(val);
        Ok(true)
    }

    pub fn resolve(self) -> Result<Option<OpenAiConfig>, AgentError> {
        resolve_openai_config(self.api_base, self.model, self.api_key)
    }
}

/// Synchronous HTTP client targeting an OpenAI-compatible `/chat/completions` endpoint.
pub struct OpenAiClient {
    config: OpenAiConfig,
    agent: ureq::Agent,
}

impl OpenAiClient {
    pub fn new(config: OpenAiConfig) -> Self {
        let agent_cfg = ureq::Agent::config_builder()
            .timeout_global(Some(OPENAI_TIMEOUT))
            .http_status_as_error(false)
            .build();
        Self {
            config,
            agent: agent_cfg.into(),
        }
    }

    pub fn config(&self) -> &OpenAiConfig {
        &self.config
    }

    fn chat_completion(
        &self,
        messages: &[Value],
        tools: &[Value],
        max_tokens: Option<usize>,
        temperature: Option<f32>,
    ) -> Result<Value, AgentError> {
        let mut body = Map::new();
        body.insert("model".to_owned(), Value::String(self.config.model.clone()));
        body.insert("messages".to_owned(), Value::Array(messages.to_vec()));
        if !tools.is_empty() {
            body.insert("tools".to_owned(), Value::Array(tools.to_vec()));
        }
        if let Some(limit) = max_tokens {
            body.insert("max_tokens".to_owned(), Value::from(limit as u64));
        }
        if let Some(temp) = temperature {
            let num = serde_json::Number::from_f64(f64::from(temp)).ok_or_else(|| {
                AgentError::InvalidArgs(format!("invalid OpenAI temperature value: {temp}"))
            })?;
            body.insert("temperature".to_owned(), Value::Number(num));
        }

        let payload = serde_json::to_vec(&Value::Object(body))?;
        let url = self.config.chat_completions_url();
        let mut req = self
            .agent
            .post(&url)
            .header("Content-Type", "application/json");
        if let Some(api_key) = &self.config.api_key {
            req = req.header("Authorization", &format!("Bearer {api_key}"));
        }

        let mut resp = req
            .send(&payload[..])
            .map_err(|err| AgentError::Http(format!("POST {url} failed: {err}")))?;
        let status = resp.status().as_u16();
        let raw_body = resp.body_mut().read_to_string().map_err(|err| {
            AgentError::Http(format!("failed reading response body from {url}: {err}"))
        })?;

        if !(200..300).contains(&status) {
            let snippet = truncate_utf8_prefix(&raw_body, MAX_HTTP_ERR_BODY_BYTES);
            return Err(AgentError::Http(format!(
                "POST {url} returned HTTP {status}: {snippet}"
            )));
        }

        serde_json::from_str::<Value>(&raw_body).map_err(|err| {
            AgentError::Http(format!("invalid JSON response from {url}: {err}"))
        })
    }
}

fn truncate_utf8_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn parse_tool_arguments(raw_args: Option<&Value>, tool_name: &str) -> Result<Value, AgentError> {
    match raw_args {
        None | Some(Value::Null) => Ok(Value::Object(Map::new())),
        Some(Value::Object(obj)) => Ok(Value::Object(obj.clone())),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Value::Object(Map::new()))
            } else {
                serde_json::from_str::<Value>(trimmed).map_err(|err| {
                    AgentError::ContractViolation(format!(
                        "OpenAI tool_call '{tool_name}' has invalid JSON arguments '{trimmed}': {err}"
                    ))
                })
            }
        }
        Some(other) => Err(AgentError::ContractViolation(format!(
            "OpenAI tool_call '{tool_name}' arguments must be JSON string or object, got {other}"
        ))),
    }
}

fn parse_choice_message(
    response_json: &Value,
    turn_idx: usize,
) -> Result<(ParsedAssistantResponse, Value, Vec<String>), AgentError> {
    let msg = response_json
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|m| m.as_object())
        .ok_or_else(|| {
            AgentError::ContractViolation(format!(
                "OpenAI response missing choices[0].message: {response_json}"
            ))
        })?;

    let reasoning_content = msg
        .get("reasoning_content")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let content_raw = msg.get("content").and_then(|v| v.as_str());
    let content = content_raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let mut parsed_calls = Vec::new();
    let mut history_calls = Vec::new();
    let mut call_ids = Vec::new();

    if let Some(raw_calls) = msg.get("tool_calls").and_then(|v| v.as_array()) {
        for (idx, tc_val) in raw_calls.iter().enumerate() {
            let tc_obj = tc_val.as_object().ok_or_else(|| {
                AgentError::ContractViolation(format!(
                    "OpenAI tool_calls[{idx}] must be an object, got {tc_val}"
                ))
            })?;
            let func_obj = tc_obj
                .get("function")
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    AgentError::ContractViolation(format!(
                        "OpenAI tool_calls[{idx}] missing function object"
                    ))
                })?;
            let name = func_obj
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    AgentError::ContractViolation(format!(
                        "OpenAI tool_calls[{idx}].function.name must be a non-empty string"
                    ))
                })?
                .to_owned();
            let arguments = parse_tool_arguments(func_obj.get("arguments"), &name)?;
            let call_id = tc_obj
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("call_{turn_idx}_{idx}"));

            let args_json_str = serde_json::to_string(&arguments)?;
            history_calls.push(serde_json::json!({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args_json_str,
                }
            }));
            call_ids.push(call_id.clone());
            parsed_calls.push(InferToolCall {
                id: Some(call_id),
                name,
                arguments,
            });
        }
    }

    let mut assistant_msg = Map::new();
    assistant_msg.insert("role".to_owned(), Value::String("assistant".to_owned()));
    match content_raw {
        Some(text) => {
            assistant_msg.insert("content".to_owned(), Value::String(text.to_owned()));
        }
        None if history_calls.is_empty() => {
            assistant_msg.insert("content".to_owned(), Value::String(String::new()));
        }
        None => {
            assistant_msg.insert("content".to_owned(), Value::Null);
        }
    }
    if !history_calls.is_empty() {
        assistant_msg.insert("tool_calls".to_owned(), Value::Array(history_calls));
    }

    Ok((
        ParsedAssistantResponse {
            reasoning_content,
            content,
            tool_calls: parsed_calls,
        },
        Value::Object(assistant_msg),
        call_ids,
    ))
}

fn emit_parsed_trace(parsed: &ParsedAssistantResponse, on_chunk: &mut dyn FnMut(&str)) {
    if let Some(reasoning) = &parsed.reasoning_content {
        on_chunk("<think>\n");
        on_chunk(reasoning);
        on_chunk("\n</think>\n");
    }
    if let Some(content) = &parsed.content {
        on_chunk(content);
        if !content.ends_with('\n') {
            on_chunk("\n");
        }
    }
    for call in &parsed.tool_calls {
        let args = serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_owned());
        on_chunk(&format!("[tool_call] {}({args})\n", call.name));
    }
}

/// OpenAI Chat Completions multi-turn / single-turn backend preserving strict `tool_call_id` history.
pub struct OpenAiChatBackend {
    client: Arc<OpenAiClient>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    messages: Vec<Value>,
    tools: Vec<Value>,
    last_tool_call_ids: Vec<String>,
    turn_counter: usize,
}

impl OpenAiChatBackend {
    pub fn new(
        client: Arc<OpenAiClient>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
    ) -> Self {
        Self {
            client,
            max_tokens,
            temperature,
            messages: Vec::new(),
            tools: Vec::new(),
            last_tool_call_ids: Vec::new(),
            turn_counter: 0,
        }
    }

    fn execute_turn(
        &mut self,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let turn_idx = self.turn_counter;
        self.turn_counter += 1;
        let resp_json = self.client.chat_completion(
            &self.messages,
            &self.tools,
            self.max_tokens,
            self.temperature,
        )?;
        let (parsed, assistant_msg, call_ids) = parse_choice_message(&resp_json, turn_idx)?;
        emit_parsed_trace(&parsed, on_chunk);
        self.messages.push(assistant_msg);
        self.last_tool_call_ids = call_ids;
        Ok(parsed)
    }
}

impl WootBackend for OpenAiChatBackend {
    fn generate_bash_call(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        self.messages = vec![
            serde_json::json!({ "role": "system", "content": system_prompt }),
            serde_json::json!({ "role": "user", "content": user_prompt }),
        ];
        self.tools = tools.to_vec();
        self.last_tool_call_ids.clear();
        self.turn_counter = 0;
        self.execute_turn(on_chunk)
    }
}

impl ReviewBackend for OpenAiChatBackend {
    fn start_turn(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        self.messages = vec![
            serde_json::json!({ "role": "system", "content": system_prompt }),
            serde_json::json!({ "role": "user", "content": user_prompt }),
        ];
        self.tools = tools.to_vec();
        self.last_tool_call_ids.clear();
        self.turn_counter = 0;
        self.execute_turn(on_chunk)
    }

    fn continue_with_tool_results(
        &mut self,
        results: &[ToolResultMessage],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        for (idx, result) in results.iter().enumerate() {
            let call_id = result
                .call_id
                .as_deref()
                .or_else(|| self.last_tool_call_ids.get(idx).map(String::as_str))
                .ok_or_else(|| {
                    AgentError::ContractViolation(
                        "OpenAI tool response missing matching tool_call_id".to_owned(),
                    )
                })?;
            self.messages.push(serde_json::json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result.content,
            }));
        }
        self.execute_turn(on_chunk)
    }
}

fn stderr_chunk(chunk: &str) {
    use std::io::Write;
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(chunk.as_bytes());
    let _ = err.flush();
}

/// Wizard tool executor backed by an [`OpenAiClient`].
pub struct OpenAiWizardExecutor {
    root: PathBuf,
    client: Arc<OpenAiClient>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
}

impl OpenAiWizardExecutor {
    pub fn new(
        root: PathBuf,
        client: Arc<OpenAiClient>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
    ) -> Self {
        Self {
            root,
            client,
            max_tokens,
            temperature,
        }
    }
}

impl WizardExecutor for OpenAiWizardExecutor {
    fn execute_wizard_tool(&self, req: &WizardToolRequest<'_>) -> Result<Value, ToolError> {
        let cwd = req.cwd.unwrap_or(&self.root);
        eprintln!(
            "[wizard/openai] executing '{}' ({}) in {}",
            req.descriptor.name,
            self.client.config().model,
            cwd.display()
        );
        let mut backend = OpenAiChatBackend::new(
            Arc::clone(&self.client),
            self.max_tokens,
            self.temperature,
        );
        let res = execute_wizard_tool_with_backend(cwd, req, &mut backend, &mut stderr_chunk);
        eprintln!();
        match res {
            Ok(val) => Ok(val),
            Err(err) => {
                let err_str = err.message.clone();
                Err(agent_err_to_tool_err(AgentError::Tool(ToolError {
                    code: err.code,
                    message: err_str,
                })))
            }
        }
    }
}

/// SIM ticket Verifier runner backed by an [`OpenAiClient`].
pub struct OpenAiReviewRunner {
    client: Arc<OpenAiClient>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
}

impl OpenAiReviewRunner {
    pub fn new(
        client: Arc<OpenAiClient>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
    ) -> Self {
        Self {
            client,
            max_tokens,
            temperature,
        }
    }
}

impl SimReviewer for OpenAiReviewRunner {
    fn review_ticket(&self, root: &Path, ticket_id: &str) -> Result<ReviewOutcome, AgentError> {
        let repo_root = sim::resolve_git_root(root)?;
        eprintln!(
            "[review/openai] verifying ticket {ticket_id} ({}) in {}",
            self.client.config().model,
            repo_root.display()
        );
        let mut backend = OpenAiChatBackend::new(
            Arc::clone(&self.client),
            self.max_tokens,
            self.temperature,
        );
        let outcome = run_review_with_backend(
            &repo_root,
            Some(ticket_id),
            &mut backend,
            &mut stderr_chunk,
        )?;
        eprintln!();
        match &outcome {
            ReviewOutcome::Kept { ticket, turns } => {
                eprintln!("[review/openai] kept {} after {turns} turn(s)", ticket.id)
            }
            ReviewOutcome::Reverted { ticket, turns, .. } => {
                eprintln!("[review/openai] reverted {} after {turns} turn(s)", ticket.id)
            }
            ReviewOutcome::InvalidatedAndReverted { ticket, turns, .. } => eprintln!(
                "[review/openai] invalidated and reverted {} after {turns} turn(s)",
                ticket.id
            ),
        }
        Ok(outcome)
    }
}

/// Mikado Requester runner backed by an [`OpenAiClient`].
pub struct OpenAiRequesterRunner {
    client: Arc<OpenAiClient>,
    registry: Arc<ToolRegistry>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
}

impl OpenAiRequesterRunner {
    pub fn new(
        client: Arc<OpenAiClient>,
        registry: Arc<ToolRegistry>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
    ) -> Self {
        Self {
            client,
            registry,
            max_tokens,
            temperature,
        }
    }

    fn backend(&self) -> OpenAiChatBackend {
        OpenAiChatBackend::new(
            Arc::clone(&self.client),
            self.max_tokens,
            self.temperature,
        )
    }
}

impl SimRequester for OpenAiRequesterRunner {
    fn create_experiment_ticket(
        &self,
        root: &Path,
        goal_id: &str,
        node_id: &str,
    ) -> Result<MikadoStartExperimentOutput, AgentError> {
        let repo_root = sim::resolve_git_root(root)?;
        eprintln!(
            "[requester/openai] creating SIM ticket for Mikado {goal_id}/{node_id} ({}) in {}",
            self.client.config().model,
            repo_root.display()
        );
        let mut backend = self.backend();
        let out = run_requester_with_backend(
            &self.registry,
            &repo_root,
            goal_id,
            node_id,
            &mut backend,
            &mut stderr_chunk,
        )?;
        eprintln!(
            "[requester/openai] opened SIM ticket {} for Mikado {goal_id}/{node_id}",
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
        eprintln!(
            "[requester/openai] discovering prerequisites for Mikado {goal_id}/{node_id} after SIM revert {failed_sim_ticket_id} ({}) in {}",
            self.client.config().model,
            repo_root.display()
        );
        let mut backend = self.backend();
        let out = run_prerequisite_discovery_with_backend(
            &self.registry,
            &repo_root,
            goal_id,
            node_id,
            failed_sim_ticket_id,
            &mut backend,
            &mut stderr_chunk,
        )?;
        eprintln!(
            "[requester/openai] added {} prerequisite(s) for Mikado {goal_id}/{node_id}",
            out.added_count
        );
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::thread;

    use super::*;

    #[test]
    fn resolve_openai_config_handles_cli_env_fallback_and_validation() {
        // No base URL & ambient OPENAI_API_KEY/OPENAI_MODEL -> local Qwen4 fallback (Ok(None)).
        assert_eq!(
            resolve_openai_config_with_env(
                None,
                None,
                None,
                None,
                Some("ignored-without-base".to_owned()),
                Some("sk-ignored".to_owned()),
            )
            .unwrap(),
            None
        );

        // Blank base URL behaves as unset.
        assert_eq!(
            resolve_openai_config_with_env(
                Some("   ".to_owned()),
                None,
                None,
                Some("  ".to_owned()),
                None,
                None,
            )
            .unwrap(),
            None
        );

        // Explicit CLI --model or --api-key without any base URL fails loudly.
        assert!(matches!(
            resolve_openai_config_with_env(
                None,
                Some("gpt-4o".to_owned()),
                None,
                None,
                None,
                None,
            ),
            Err(AgentError::InvalidArgs(_))
        ));
        assert!(matches!(
            resolve_openai_config_with_env(
                None,
                None,
                Some("sk-cli".to_owned()),
                None,
                None,
                None,
            ),
            Err(AgentError::InvalidArgs(_))
        ));

        // Base URL without model fails loudly.
        assert!(matches!(
            resolve_openai_config_with_env(
                Some("http://127.0.0.1:8080/v1".to_owned()),
                None,
                None,
                None,
                None,
                None,
            ),
            Err(AgentError::InvalidArgs(_))
        ));

        // CLI overrides env, api_key optional.
        let cfg = resolve_openai_config_with_env(
            Some("http://127.0.0.1:8080/v1".to_owned()),
            Some("cli-model".to_owned()),
            None,
            Some("http://env-host/v1".to_owned()),
            Some("env-model".to_owned()),
            Some("sk-env".to_owned()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(cfg.api_base, "http://127.0.0.1:8080/v1");
        assert_eq!(cfg.model, "cli-model");
        assert_eq!(cfg.api_key.as_deref(), Some("sk-env"));

        let no_key = resolve_openai_config_with_env(
            None,
            None,
            None,
            Some("http://localhost:11434/v1".to_owned()),
            Some("qwen3".to_owned()),
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(no_key.api_base, "http://localhost:11434/v1");
        assert_eq!(no_key.model, "qwen3");
        assert_eq!(no_key.api_key, None);
    }

    #[test]
    fn chat_completions_url_normalizes_trailing_slash_and_suffix() {
        let a = OpenAiConfig {
            api_base: "http://127.0.0.1:8080/v1/".to_owned(),
            model: "m".to_owned(),
            api_key: None,
        };
        assert_eq!(
            a.chat_completions_url(),
            "http://127.0.0.1:8080/v1/chat/completions"
        );

        let b = OpenAiConfig {
            api_base: "https://api.example.com/v1/chat/completions/".to_owned(),
            model: "m".to_owned(),
            api_key: None,
        };
        assert_eq!(
            b.chat_completions_url(),
            "https://api.example.com/v1/chat/completions"
        );
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> (String, String, Value) {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut chunk).unwrap();
            assert!(n > 0, "unexpected EOF before HTTP headers");
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
        };
        let headers_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let request_line = headers_str.lines().next().unwrap().to_owned();
        let content_len = headers_str
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                if k.eq_ignore_ascii_case("content-length") {
                    v.trim().parse::<usize>().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);
        let body_start = header_end + 4;
        while buf.len() < body_start + content_len {
            let n = stream.read(&mut chunk).unwrap();
            assert!(n > 0, "unexpected EOF reading body");
            buf.extend_from_slice(&chunk[..n]);
        }
        let body: Value = serde_json::from_slice(&buf[body_start..body_start + content_len]).unwrap();
        (request_line, headers_str, body)
    }

    fn write_http_response(stream: &mut std::net::TcpStream, status: &str, body: &Value) {
        let json = serde_json::to_string(body).unwrap();
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
            json.len()
        );
        stream.write_all(resp.as_bytes()).unwrap();
        stream.flush().unwrap();
    }

    #[test]
    fn openai_backend_executes_woot_and_multi_turn_parallel_tool_calls_against_mock_http() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::<(String, String, Value)>::new()));
        let recorded_srv = Arc::clone(&recorded);

        let srv_handle = thread::spawn(move || {
            let scripted = vec![
                (
                    "200 OK",
                    serde_json::json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "call_woot_1",
                                    "type": "function",
                                    "function": {
                                        "name": "bash",
                                        "arguments": "{\"command\":\"touch AGENTS.md\"}"
                                    }
                                }]
                            }
                        }]
                    }),
                ),
                (
                    "200 OK",
                    serde_json::json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Need two reads first",
                                "content": null,
                                "tool_calls": [
                                    {
                                        "id": "call_p1",
                                        "type": "function",
                                        "function": {
                                            "name": "list_dir",
                                            "arguments": "{\"path\":\"/repo\",\"show_hidden\":false}"
                                        }
                                    },
                                    {
                                        "id": "call_p2",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": "{\"path\":\"/repo/README.md\"}"
                                        }
                                    }
                                ]
                            }
                        }]
                    }),
                ),
                (
                    "200 OK",
                    serde_json::json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": "Verified!",
                                "tool_calls": [{
                                    "id": "call_keep",
                                    "type": "function",
                                    "function": {
                                        "name": "keep",
                                        "arguments": "{\"observed_outcome\":\"all checks passed\"}"
                                    }
                                }]
                            }
                        }]
                    }),
                ),
                (
                    "401 Unauthorized",
                    serde_json::json!({
                        "error": { "message": "bad token" }
                    }),
                ),
            ];

            for (status, body) in scripted {
                let (mut stream, _) = listener.accept().unwrap();
                let req = read_http_request(&mut stream);
                recorded_srv.lock().unwrap().push(req);
                write_http_response(&mut stream, status, &body);
            }
        });

        let client = Arc::new(OpenAiClient::new(OpenAiConfig {
            api_base: format!("http://{addr}/v1"),
            model: "test-model".to_owned(),
            api_key: Some("secret-key".to_owned()),
        }));

        // 1. Single-turn WootBackend
        let mut woot_backend = OpenAiChatBackend::new(Arc::clone(&client), Some(256), Some(0.0));
        let mut woot_chunks = String::new();
        let woot_resp = woot_backend
            .generate_bash_call(
                "sys",
                "usr",
                &[crate::woot::woot_bash_tool_schema()],
                &mut |c| woot_chunks.push_str(c),
            )
            .unwrap();
        assert_eq!(woot_resp.tool_calls.len(), 1);
        assert_eq!(woot_resp.tool_calls[0].name, "bash");
        assert_eq!(
            woot_resp.tool_calls[0].arguments,
            serde_json::json!({ "command": "touch AGENTS.md" })
        );

        // 2. Multi-turn ReviewBackend with 2 parallel tool calls -> paired tool_call_id responses
        let mut review_backend = OpenAiChatBackend::new(Arc::clone(&client), None, None);
        let mut chunks = String::new();
        let turn0 = review_backend
            .start_turn("rev_sys", "rev_usr", &[], &mut |c| chunks.push_str(c))
            .unwrap();
        assert_eq!(turn0.tool_calls.len(), 2);
        assert!(chunks.contains("Need two reads first"));

        let turn1 = review_backend
            .continue_with_tool_results(
                &[
                    ToolResultMessage {
                        call_id: turn0.tool_calls[0].id.clone(),
                        content: "{\"entries\":[]}".to_owned(),
                    },
                    ToolResultMessage {
                        call_id: turn0.tool_calls[1].id.clone(),
                        content: "{\"content\":\"hi\"}".to_owned(),
                    },
                ],
                &mut |c| chunks.push_str(c),
            )
            .unwrap();
        assert_eq!(turn1.tool_calls.len(), 1);
        assert_eq!(turn1.tool_calls[0].name, "keep");
        assert!(chunks.contains("Verified!"));

        // 3. HTTP error without Authorization header check (using no api_key client)
        let client_no_auth = Arc::new(OpenAiClient::new(OpenAiConfig {
            api_base: format!("http://{addr}/v1"),
            model: "test-model".to_owned(),
            api_key: None,
        }));
        let mut err_backend = OpenAiChatBackend::new(client_no_auth, None, None);
        let err = err_backend.start_turn("s", "u", &[], &mut |_| {}).unwrap_err();
        assert!(err.to_string().contains("HTTP 401"));
        assert!(err.to_string().contains("bad token"));

        srv_handle.join().unwrap();

        let captured = recorded.lock().unwrap();
        assert_eq!(captured.len(), 4);
        assert!(captured[0].0.starts_with("POST /v1/chat/completions "));
        assert!(captured[0].1.to_lowercase().contains("authorization: bearer secret-key"));
        assert_eq!(captured[0].2["max_tokens"], 256);
        assert!(captured[0].2["temperature"].as_f64().unwrap().abs() < 1e-6);

        // Turn 1 omitted max_tokens & temperature, and sent both tool results paired to call_p1 & call_p2.
        assert!(captured[2].2.get("max_tokens").is_none());
        assert!(captured[2].2.get("temperature").is_none());
        let msgs = captured[2].2["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "call_p1");
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["tool_call_id"], "call_p2");

        // No-key client omitted Authorization header.
        assert!(!captured[3].1.to_lowercase().contains("authorization:"));
    }
}
