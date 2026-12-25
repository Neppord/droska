use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::sync::Arc;
use std::time::Duration;

use droska_infer_proto::tokenizer::{
    ChatMessage, ChatRole, ParsedAssistantResponse, ToolCall as InferToolCall,
};
use serde_json::{Map, Value};

pub const ENV_OPENAI_BASE_URL: &str = "OPENAI_BASE_URL";
pub const ENV_OPENAI_MODEL: &str = "OPENAI_MODEL";
pub const ENV_OPENAI_API_KEY: &str = "OPENAI_API_KEY";

const OPENAI_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_HTTP_ERR_BODY_BYTES: usize = 1024;
const MAX_RATE_LIMIT_RETRIES: usize = 100;
const DEFAULT_RETRY_BASE_DELAY: Duration = Duration::from_secs(2);
const MAX_RETRY_DELAY: Duration = Duration::from_secs(30);

/// Error returned by OpenAI configuration resolution, HTTP/SSE transport, or response parsing.
#[derive(Debug)]
pub enum OpenAiError {
    InvalidArgs(String),
    Http(String),
    Json(serde_json::Error),
    Protocol(String),
}

impl std::fmt::Display for OpenAiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgs(msg) | Self::Http(msg) | Self::Protocol(msg) => f.write_str(msg),
            Self::Json(err) => std::fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for OpenAiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(err) => Some(err),
            Self::InvalidArgs(_) | Self::Http(_) | Self::Protocol(_) => None,
        }
    }
}

impl From<serde_json::Error> for OpenAiError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

/// Configuration for an OpenAI-compatible Chat Completions inference endpoint.
#[derive(Clone, PartialEq, Eq)]
pub struct OpenAiConfig {
    pub api_base: String,
    pub model: String,
    pub api_key: Option<String>,
}

impl std::fmt::Debug for OpenAiConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiConfig")
            .field("api_base", &self.api_base)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_deref().map(|_| "[REDACTED]"))
            .finish()
    }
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

fn truncate_utf8(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}

/// Resolve an optional OpenAI endpoint config from CLI flags with environment variable fallbacks.
pub fn resolve_openai_config(
    cli_api_base: Option<String>,
    cli_model: Option<String>,
    cli_api_key: Option<String>,
) -> Result<Option<OpenAiConfig>, OpenAiError> {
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
) -> Result<Option<OpenAiConfig>, OpenAiError> {
    let cli_base = non_empty_trimmed(cli_api_base);
    let cli_mod = non_empty_trimmed(cli_model);
    let cli_key = non_empty_trimmed(cli_api_key);
    let api_base = cli_base.or_else(|| non_empty_trimmed(env_api_base));

    let Some(api_base) = api_base else {
        if cli_mod.is_some() || cli_key.is_some() {
            return Err(OpenAiError::InvalidArgs(format!(
                "--model and --api-key require --api-base or {ENV_OPENAI_BASE_URL}"
            )));
        }
        return Ok(None);
    };

    let model = cli_mod
        .or_else(|| non_empty_trimmed(env_model))
        .ok_or_else(|| {
            OpenAiError::InvalidArgs(format!(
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
#[derive(Default, Clone, PartialEq, Eq)]
pub struct OpenAiCliFlags {
    pub api_base: Option<String>,
    pub model: Option<String>,
    pub api_key: Option<String>,
}

impl std::fmt::Debug for OpenAiCliFlags {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiCliFlags")
            .field("api_base", &self.api_base)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_deref().map(|_| "[REDACTED]"))
            .finish()
    }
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

    pub fn resolve(self) -> Result<Option<OpenAiConfig>, OpenAiError> {
        resolve_openai_config(self.api_base, self.model, self.api_key)
    }
}

/// One serialized tool execution result paired back to its optional model call ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiToolResult {
    pub call_id: Option<String>,
    pub content: String,
}

/// Raw OpenAI `/chat/completions` turn request.
pub struct OpenAiCompletionRequest<'a> {
    pub messages: &'a [Value],
    pub tools: &'a [Value],
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub turn_idx: usize,
}

/// Parsed response alongside the assistant history entry and emitted tool call IDs.
pub struct OpenAiCompletion {
    pub response: ParsedAssistantResponse,
    pub assistant_message: Value,
    pub tool_call_ids: Vec<String>,
}

/// Synchronous HTTP client targeting an OpenAI-compatible `/chat/completions` endpoint.
pub struct OpenAiClient {
    config: OpenAiConfig,
    agent: ureq::Agent,
    retry_base_delay: Duration,
}

impl OpenAiClient {
    pub fn new(config: OpenAiConfig) -> Self {
        Self::with_retry_base_delay(config, DEFAULT_RETRY_BASE_DELAY)
    }

    fn with_retry_base_delay(config: OpenAiConfig, retry_base_delay: Duration) -> Self {
        let agent_cfg = ureq::Agent::config_builder()
            .timeout_global(Some(OPENAI_TIMEOUT))
            .http_status_as_error(false)
            .build();
        Self {
            config,
            agent: agent_cfg.into(),
            retry_base_delay,
        }
    }

    pub fn config(&self) -> &OpenAiConfig {
        &self.config
    }

    fn retry_delay(&self, attempt: usize, retry_after: Option<Duration>) -> Duration {
        retry_after.unwrap_or_else(|| {
            self.retry_base_delay
                .saturating_mul(1u32 << attempt.min(10))
                .min(MAX_RETRY_DELAY)
        })
    }

    fn wait_for_retry(
        &self,
        attempt: usize,
        context: &str,
        retry_after: Option<Duration>,
        body_hint: &str,
    ) {
        let effective_retry_after = retry_after.or_else(|| parse_retry_after_from_body(body_hint));
        let delay = self.retry_delay(attempt, effective_retry_after);
        eprintln!(
            "[openai] rate-limited ({context}, attempt {}/{}); retrying in {:?}...",
            attempt + 1,
            MAX_RATE_LIMIT_RETRIES,
            delay
        );
        std::thread::sleep(delay);
    }

    pub fn complete(
        &self,
        request: &OpenAiCompletionRequest<'_>,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<OpenAiCompletion, OpenAiError> {
        let mut body = Map::new();
        body.insert("model".to_owned(), Value::String(self.config.model.clone()));
        body.insert("messages".to_owned(), Value::Array(request.messages.to_vec()));
        body.insert("stream".to_owned(), Value::Bool(true));
        if !request.tools.is_empty() {
            body.insert("tools".to_owned(), Value::Array(request.tools.to_vec()));
        }
        if let Some(limit) = request.max_tokens {
            body.insert("max_tokens".to_owned(), Value::from(limit as u64));
        }
        if let Some(temp) = request.temperature {
            let num = serde_json::Number::from_f64(f64::from(temp)).ok_or_else(|| {
                OpenAiError::InvalidArgs(format!("invalid OpenAI temperature value: {temp}"))
            })?;
            body.insert("temperature".to_owned(), Value::Number(num));
        }

        let payload = serde_json::to_vec(&Value::Object(body))?;
        let url = self.config.chat_completions_url();

        for attempt in 0..=MAX_RATE_LIMIT_RETRIES {
            let mut req = self
                .agent
                .post(&url)
                .header("Content-Type", "application/json")
                .header("X-Response-Format", "openai");
            if let Some(api_key) = &self.config.api_key {
                req = req.header("Authorization", &format!("Bearer {api_key}"));
            }

            let mut resp = req
                .send(&payload[..])
                .map_err(|err| OpenAiError::Http(format!("POST {url} failed: {err}")))?;
            let status = resp.status().as_u16();
            let retry_after = parse_retry_after(resp.headers().get("retry-after"));
            let is_sse = resp
                .body()
                .mime_type()
                .is_some_and(|m| m.eq_ignore_ascii_case("text/event-stream"));

            if !(200..300).contains(&status) {
                let raw_body = resp.body_mut().read_to_string().map_err(|err| {
                    OpenAiError::Http(format!("failed reading response body from {url}: {err}"))
                })?;
                if attempt < MAX_RATE_LIMIT_RETRIES && is_retryable_http_status(status, &raw_body) {
                    self.wait_for_retry(attempt, &format!("HTTP {status}"), retry_after, &raw_body);
                    continue;
                }
                let (snippet, _) = truncate_utf8(&raw_body, MAX_HTTP_ERR_BODY_BYTES);
                return Err(OpenAiError::Http(format!(
                    "POST {url} returned HTTP {status}: {snippet}"
                )));
            }

            if is_sse {
                match read_sse_completion(
                    resp.body_mut().as_reader(),
                    &url,
                    request.turn_idx,
                    on_chunk,
                ) {
                    SseOutcome::Done(result) => return Ok(result),
                    SseOutcome::RetryableError(err_text) if attempt < MAX_RATE_LIMIT_RETRIES => {
                        self.wait_for_retry(
                            attempt,
                            &format!("HTTP {status} SSE"),
                            retry_after,
                            &err_text,
                        );
                        continue;
                    }
                    SseOutcome::RetryableError(msg) => return Err(OpenAiError::Http(msg)),
                    SseOutcome::FatalError(err) => return Err(err),
                }
            }

            let raw_body = resp.body_mut().read_to_string().map_err(|err| {
                OpenAiError::Http(format!("failed reading response body from {url}: {err}"))
            })?;
            let resp_json = serde_json::from_str::<Value>(&raw_body).map_err(|err| {
                OpenAiError::Http(format!("invalid JSON response from {url}: {err}"))
            })?;
            if let Some(err_val) = resp_json.get("error").filter(|v| !v.is_null()) {
                let (err_msg, retryable) = extract_error_message(err_val);
                if attempt < MAX_RATE_LIMIT_RETRIES && retryable {
                    self.wait_for_retry(
                        attempt,
                        &format!("HTTP {status} error payload"),
                        retry_after,
                        &err_msg,
                    );
                    continue;
                }
                return Err(OpenAiError::Http(format!(
                    "POST {url} returned error: {err_msg}"
                )));
            }

            let completion = parse_choice_message(&resp_json, request.turn_idx)?;
            emit_parsed_trace(&completion.response, on_chunk);
            return Ok(completion);
        }

        unreachable!("retry loop always returns on final attempt")
    }
}

fn is_rate_limit_message(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "status 429",
        "http 429",
        "error 429",
        "\"code\":429",
        "\"code\": 429",
        "rate-limit",
        "rate limit",
        "rate_limit",
        "too many requests",
        "overloaded",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn is_retryable_http_status(status: u16, body: &str) -> bool {
    status == 429
        || status == 503
        || ((status == 500 || status == 502 || status == 504) && is_rate_limit_message(body))
}

fn parse_retry_after(header_val: Option<&ureq::http::HeaderValue>) -> Option<Duration> {
    header_val
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|secs| Duration::from_secs(secs).clamp(Duration::from_secs(1), MAX_RETRY_DELAY))
}

fn parse_retry_after_from_body(text: &str) -> Option<Duration> {
    let mut search_from = 0;
    while let Some(rel) = text[search_from..].find("retry_after_seconds") {
        let after_key = &text[search_from + rel + "retry_after_seconds".len()..];
        let trimmed = after_key.trim_start_matches(['\\', '"']).trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let val = after_colon.trim_start().trim_start_matches(['\\', '"']);
            let digits_len = val.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits_len > 0
                && let Ok(secs) = val[..digits_len].parse::<u64>()
            {
                return Some(
                    Duration::from_secs(secs).clamp(Duration::from_secs(1), MAX_RETRY_DELAY),
                );
            }
        }
        search_from += rel + "retry_after_seconds".len();
    }
    None
}

fn extract_error_message(err_val: &Value) -> (String, bool) {
    let raw = err_val
        .get("message")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .unwrap_or_else(|| err_val.to_string());
    let retryable = is_rate_limit_message(&raw);
    let (snippet, _) = truncate_utf8(&raw, MAX_HTTP_ERR_BODY_BYTES);
    (snippet.to_owned(), retryable)
}

fn unwrap_response_data(val: &Value) -> &Value {
    if val.get("choices").is_some_and(|v| !v.is_null()) {
        val
    } else {
        val.get("data").unwrap_or(val)
    }
}

fn parse_tool_arguments(raw_args: Option<&Value>, tool_name: &str) -> Result<Value, OpenAiError> {
    match raw_args {
        None | Some(Value::Null) => Ok(Value::Object(Map::new())),
        Some(Value::Object(obj)) => Ok(Value::Object(obj.clone())),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Value::Object(Map::new()))
            } else {
                serde_json::from_str::<Value>(trimmed).map_err(|err| {
                    OpenAiError::Protocol(format!(
                        "OpenAI tool_call '{tool_name}' has invalid JSON arguments '{trimmed}': {err}"
                    ))
                })
            }
        }
        Some(other) => Err(OpenAiError::Protocol(format!(
            "OpenAI tool_call '{tool_name}' arguments must be JSON string or object, got {other}"
        ))),
    }
}

#[derive(Default)]
struct BuiltToolCalls {
    parsed: Vec<InferToolCall>,
    history: Vec<Value>,
    ids: Vec<String>,
}

impl BuiltToolCalls {
    fn push(
        &mut self,
        raw_id: Option<&str>,
        name: &str,
        raw_args: Option<&Value>,
        turn_idx: usize,
        idx: usize,
    ) -> Result<(), OpenAiError> {
        let arguments = parse_tool_arguments(raw_args, name)?;
        let call_id = raw_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("call_{turn_idx}_{idx}"));

        let args_json_str = serde_json::to_string(&arguments)?;
        self.history.push(serde_json::json!({
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": args_json_str,
            }
        }));
        self.ids.push(call_id.clone());
        self.parsed.push(InferToolCall {
            id: Some(call_id),
            name: name.to_owned(),
            arguments,
        });
        Ok(())
    }
}

fn finalize_assistant_turn(
    reasoning_raw: Option<String>,
    content_raw: Option<String>,
    tool_calls: BuiltToolCalls,
) -> OpenAiCompletion {
    let reasoning_content = reasoning_raw
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let content = content_raw
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let mut assistant_msg = Map::new();
    assistant_msg.insert("role".to_owned(), Value::String("assistant".to_owned()));
    if let Some(reasoning) = reasoning_raw.filter(|s| !s.trim().is_empty()) {
        assistant_msg.insert("reasoning_content".to_owned(), Value::String(reasoning));
    }
    match content_raw {
        Some(text) => {
            assistant_msg.insert("content".to_owned(), Value::String(text));
        }
        None if tool_calls.history.is_empty() => {
            assistant_msg.insert("content".to_owned(), Value::String(String::new()));
        }
        None => {
            assistant_msg.insert("content".to_owned(), Value::Null);
        }
    }
    if !tool_calls.history.is_empty() {
        assistant_msg.insert("tool_calls".to_owned(), Value::Array(tool_calls.history));
    }

    OpenAiCompletion {
        response: ParsedAssistantResponse {
            reasoning_content,
            content,
            tool_calls: tool_calls.parsed,
        },
        assistant_message: Value::Object(assistant_msg),
        tool_call_ids: tool_calls.ids,
    }
}

fn parse_choice_message(
    response_json: &Value,
    turn_idx: usize,
) -> Result<OpenAiCompletion, OpenAiError> {
    let root = unwrap_response_data(response_json);
    let choice = root
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .ok_or_else(|| {
            OpenAiError::Protocol(format!(
                "OpenAI response missing choices[0]: {response_json}"
            ))
        })?;
    if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
        return Err(OpenAiError::Protocol(
            "OpenAI response truncated due to max_tokens (finish_reason=length)".to_owned(),
        ));
    }
    let msg = choice
        .get("message")
        .and_then(|m| m.as_object())
        .ok_or_else(|| {
            OpenAiError::Protocol(format!(
                "OpenAI response missing choices[0].message: {response_json}"
            ))
        })?;

    let reasoning_raw = msg
        .get("reasoning_content")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            msg.get("reasoning")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
        })
        .map(str::to_owned);

    let content_raw = msg
        .get("content")
        .and_then(|v| v.as_str())
        .map(str::to_owned);

    let mut tool_calls = BuiltToolCalls::default();
    if let Some(raw_calls) = msg.get("tool_calls").and_then(|v| v.as_array()) {
        for (idx, tc_val) in raw_calls.iter().enumerate() {
            let tc_obj = tc_val.as_object().ok_or_else(|| {
                OpenAiError::Protocol(format!(
                    "OpenAI tool_calls[{idx}] must be an object, got {tc_val}"
                ))
            })?;
            let func_obj = tc_obj
                .get("function")
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    OpenAiError::Protocol(format!(
                        "OpenAI tool_calls[{idx}] missing function object"
                    ))
                })?;
            let name = func_obj
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    OpenAiError::Protocol(format!(
                        "OpenAI tool_calls[{idx}].function.name must be a non-empty string"
                    ))
                })?;
            let raw_id = tc_obj.get("id").and_then(|v| v.as_str());
            tool_calls.push(raw_id, name, func_obj.get("arguments"), turn_idx, idx)?;
        }
    }

    Ok(finalize_assistant_turn(
        reasoning_raw,
        content_raw,
        tool_calls,
    ))
}

#[derive(Default)]
struct StreamingToolCall {
    id: Option<String>,
    name: String,
    arguments: String,
}

enum SseOutcome {
    Done(OpenAiCompletion),
    RetryableError(String),
    FatalError(OpenAiError),
}

enum SseStep {
    Continue,
    Done,
    RetryableError(String),
    FatalError(OpenAiError),
}

struct SseAccumulator {
    reasoning_buf: String,
    content_buf: String,
    in_thinking: bool,
    saw_choice: bool,
    saw_done: bool,
    finish_reason: Option<String>,
    emitted_any_output: bool,
    tool_calls: BTreeMap<usize, StreamingToolCall>,
}

impl SseAccumulator {
    fn new() -> Self {
        Self {
            reasoning_buf: String::new(),
            content_buf: String::new(),
            in_thinking: false,
            saw_choice: false,
            saw_done: false,
            finish_reason: None,
            emitted_any_output: false,
            tool_calls: BTreeMap::new(),
        }
    }

    fn process_event(
        &mut self,
        payload: &str,
        url: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> SseStep {
        let trimmed = payload.trim();
        if trimmed.is_empty() {
            return SseStep::Continue;
        }
        if trimmed == "[DONE]" {
            self.saw_done = true;
            return SseStep::Done;
        }

        let event_json: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                return SseStep::FatalError(OpenAiError::Http(format!(
                    "invalid JSON SSE chunk from {url}: {err}"
                )));
            }
        };

        if let Some(err_val) = event_json.get("error").filter(|v| !v.is_null()) {
            let (err_text, retryable) = extract_error_message(err_val);
            let msg = format!("SSE error from {url}: {err_text}");
            if !self.emitted_any_output && !self.saw_choice && retryable {
                return SseStep::RetryableError(msg);
            }
            return SseStep::FatalError(OpenAiError::Http(msg));
        }

        let root = unwrap_response_data(&event_json);
        let Some(choices) = root.get("choices").and_then(|v| v.as_array()) else {
            return SseStep::Continue;
        };
        if choices.is_empty() {
            return SseStep::Continue;
        }
        if let Some(reason) = choices[0]
            .get("finish_reason")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.finish_reason = Some(reason.to_owned());
            self.saw_choice = true;
        }

        let Some(delta) = choices[0].get("delta").and_then(|v| v.as_object()) else {
            return SseStep::Continue;
        };

        if let Some(piece) = delta
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                delta
                    .get("reasoning")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
            })
        {
            if !self.in_thinking {
                on_chunk("<think>\n");
                self.in_thinking = true;
                self.emitted_any_output = true;
            }
            on_chunk(piece);
            self.reasoning_buf.push_str(piece);
            self.saw_choice = true;
        }

        if let Some(piece) = delta
            .get("content")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            if self.in_thinking {
                on_chunk("\n</think>\n");
                self.in_thinking = false;
            }
            on_chunk(piece);
            self.content_buf.push_str(piece);
            self.emitted_any_output = true;
            self.saw_choice = true;
        }

        if let Some(tc_deltas) = delta.get("tool_calls").and_then(|v| v.as_array()) {
            if !tc_deltas.is_empty() {
                self.saw_choice = true;
                self.emitted_any_output = true;
            }
            for (pos, tc_val) in tc_deltas.iter().enumerate() {
                let Some(tc_obj) = tc_val.as_object() else {
                    return SseStep::FatalError(OpenAiError::Protocol(format!(
                        "OpenAI SSE tool_calls[{pos}] must be an object, got {tc_val}"
                    )));
                };
                let delta_id = tc_obj
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let slot = tc_obj
                    .get("index")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
                    .unwrap_or_else(|| {
                        if let Some(id) = delta_id
                            && let Some((&existing_slot, _)) = self
                                .tool_calls
                                .iter()
                                .find(|(_, tc)| tc.id.as_deref() == Some(id))
                        {
                            return existing_slot;
                        }
                        if delta_id.is_none() && !self.tool_calls.is_empty() && tc_deltas.len() == 1 {
                            *self.tool_calls.keys().last().unwrap()
                        } else {
                            self.tool_calls
                                .keys()
                                .last()
                                .map_or(pos, |last| (last + 1).max(pos))
                        }
                    });

                let entry = self.tool_calls.entry(slot).or_default();
                if let Some(id) = delta_id {
                    entry.id = Some(id.to_owned());
                }
                if let Some(func_obj) = tc_obj.get("function").and_then(|v| v.as_object()) {
                    if let Some(name_chunk) = func_obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        entry.name.push_str(name_chunk);
                    }
                    if let Some(args_val) = func_obj.get("arguments") {
                        if let Some(args_chunk) = args_val.as_str() {
                            entry.arguments.push_str(args_chunk);
                        } else if args_val.is_object()
                            && let Ok(serialized) = serde_json::to_string(args_val)
                        {
                            entry.arguments.push_str(&serialized);
                        }
                    }
                }
            }
        }

        SseStep::Continue
    }

    fn finish(self, turn_idx: usize, on_chunk: &mut dyn FnMut(&str)) -> SseOutcome {
        if !self.saw_done && self.finish_reason.is_none() {
            let msg =
                "OpenAI SSE stream ended prematurely before [DONE] or finish_reason".to_owned();
            if !self.emitted_any_output {
                return SseOutcome::RetryableError(msg);
            }
            return SseOutcome::FatalError(OpenAiError::Http(msg));
        }
        if !self.saw_choice {
            return SseOutcome::FatalError(OpenAiError::Protocol(
                "OpenAI SSE stream ended without any choices".to_owned(),
            ));
        }
        if self.finish_reason.as_deref() == Some("length") {
            return SseOutcome::FatalError(OpenAiError::Protocol(
                "OpenAI response truncated due to max_tokens (finish_reason=length)".to_owned(),
            ));
        }

        if self.in_thinking {
            on_chunk("\n</think>\n");
        }
        if !self.content_buf.is_empty() && !self.content_buf.ends_with('\n') {
            on_chunk("\n");
        }

        let mut built_calls = BuiltToolCalls::default();
        for (seq_idx, (_slot, tc)) in self.tool_calls.into_iter().enumerate() {
            let name = tc.name.trim();
            if name.is_empty() {
                return SseOutcome::FatalError(OpenAiError::Protocol(format!(
                    "OpenAI SSE tool_calls[{seq_idx}].function.name must be a non-empty string"
                )));
            }
            let raw_args = Value::String(tc.arguments);
            if let Err(err) =
                built_calls.push(tc.id.as_deref(), name, Some(&raw_args), turn_idx, seq_idx)
            {
                return SseOutcome::FatalError(err);
            }
        }

        for call in &built_calls.parsed {
            let args = serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_owned());
            on_chunk(&format!("[tool_call] {}({args})\n", call.name));
        }

        let reasoning_raw = (!self.reasoning_buf.is_empty()).then_some(self.reasoning_buf);
        let content_raw = (!self.content_buf.is_empty()).then_some(self.content_buf);
        SseOutcome::Done(finalize_assistant_turn(
            reasoning_raw,
            content_raw,
            built_calls,
        ))
    }
}

fn read_sse_completion(
    reader: impl Read,
    url: &str,
    turn_idx: usize,
    on_chunk: &mut dyn FnMut(&str),
) -> SseOutcome {
    let mut buf_reader = BufReader::new(reader);
    let mut acc = SseAccumulator::new();
    let mut line = String::new();
    let mut event_data = String::new();

    loop {
        line.clear();
        match buf_reader.read_line(&mut line) {
            Ok(0) => {
                if !event_data.is_empty() {
                    match acc.process_event(&event_data, url, on_chunk) {
                        SseStep::Continue | SseStep::Done => {}
                        SseStep::RetryableError(msg) => return SseOutcome::RetryableError(msg),
                        SseStep::FatalError(err) => return SseOutcome::FatalError(err),
                    }
                }
                break;
            }
            Ok(_) => {
                let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                if trimmed.is_empty() {
                    if !event_data.is_empty() {
                        let done = match acc.process_event(&event_data, url, on_chunk) {
                            SseStep::Continue => false,
                            SseStep::Done => true,
                            SseStep::RetryableError(msg) => {
                                return SseOutcome::RetryableError(msg);
                            }
                            SseStep::FatalError(err) => return SseOutcome::FatalError(err),
                        };
                        event_data.clear();
                        if done {
                            break;
                        }
                    }
                    continue;
                }
                if trimmed.starts_with(':') {
                    continue;
                }
                if let Some(rest) = trimmed.strip_prefix("data:") {
                    let piece = rest.strip_prefix(' ').unwrap_or(rest);
                    if !event_data.is_empty() {
                        event_data.push('\n');
                    }
                    event_data.push_str(piece);
                }
            }
            Err(err) => {
                return SseOutcome::FatalError(OpenAiError::Http(format!(
                    "failed reading SSE stream from {url}: {err}"
                )));
            }
        }
    }

    acc.finish(turn_idx, on_chunk)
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

fn chat_history_to_openai_messages(history: &[ChatMessage]) -> Result<Vec<Value>, OpenAiError> {
    let mut out = Vec::with_capacity(history.len());
    let mut pending_call_ids: Vec<String> = Vec::new();
    let mut pending_tool_idx = 0usize;

    for (msg_idx, msg) in history.iter().enumerate() {
        match msg.role {
            ChatRole::System => {
                pending_call_ids.clear();
                pending_tool_idx = 0;
                out.push(serde_json::json!({
                    "role": "system",
                    "content": msg.content.as_deref().unwrap_or(""),
                }));
            }
            ChatRole::User => {
                pending_call_ids.clear();
                pending_tool_idx = 0;
                out.push(serde_json::json!({
                    "role": "user",
                    "content": msg.content.as_deref().unwrap_or(""),
                }));
            }
            ChatRole::Assistant => {
                pending_call_ids.clear();
                pending_tool_idx = 0;

                let mut obj = Map::new();
                obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
                if let Some(reasoning) = msg
                    .reasoning_content
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                {
                    obj.insert(
                        "reasoning_content".to_owned(),
                        Value::String(reasoning.to_owned()),
                    );
                }

                let mut tc_values = Vec::with_capacity(msg.tool_calls.len());
                for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                    let call_id = tc
                        .id
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("hist_call_{msg_idx}_{tc_idx}"));
                    pending_call_ids.push(call_id.clone());
                    let args_str = serde_json::to_string(&tc.arguments)?;
                    tc_values.push(serde_json::json!({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": args_str,
                        }
                    }));
                }

                match &msg.content {
                    Some(text) => {
                        obj.insert("content".to_owned(), Value::String(text.clone()));
                    }
                    None if tc_values.is_empty() => {
                        obj.insert("content".to_owned(), Value::String(String::new()));
                    }
                    None => {
                        obj.insert("content".to_owned(), Value::Null);
                    }
                }
                if !tc_values.is_empty() {
                    obj.insert("tool_calls".to_owned(), Value::Array(tc_values));
                }
                out.push(Value::Object(obj));
            }
            ChatRole::Tool => {
                let call_id = msg
                    .tool_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| pending_call_ids.get(pending_tool_idx).map(String::as_str))
                    .ok_or_else(|| {
                        OpenAiError::Protocol(
                            "OpenAI history tool message missing tool_call_id".to_owned(),
                        )
                    })?;
                pending_tool_idx += 1;
                out.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": msg.content.as_deref().unwrap_or(""),
                }));
            }
        }
    }

    Ok(out)
}

/// Stateful multi-turn / single-turn OpenAI Chat Completions session preserving strict `tool_call_id` history.
pub struct OpenAiSession {
    client: Arc<OpenAiClient>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    messages: Vec<Value>,
    tools: Vec<Value>,
    last_tool_call_ids: Vec<String>,
    turn_counter: usize,
}

impl OpenAiSession {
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
    ) -> Result<ParsedAssistantResponse, OpenAiError> {
        let turn_idx = self.turn_counter;
        self.turn_counter += 1;
        let req = OpenAiCompletionRequest {
            messages: &self.messages,
            tools: &self.tools,
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            turn_idx,
        };
        let completion = self.client.complete(&req, on_chunk)?;
        self.messages.push(completion.assistant_message);
        self.last_tool_call_ids = completion.tool_call_ids;
        Ok(completion.response)
    }

    pub fn start_conversation(
        &mut self,
        system_prompt: &str,
        history: &[ChatMessage],
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, OpenAiError> {
        let mut messages = Vec::with_capacity(history.len() + 2);
        messages.push(serde_json::json!({ "role": "system", "content": system_prompt }));
        messages.extend(chat_history_to_openai_messages(history)?);
        messages.push(serde_json::json!({ "role": "user", "content": user_prompt }));
        self.messages = messages;
        self.tools = tools.to_vec();
        self.last_tool_call_ids.clear();
        self.turn_counter = 0;
        self.execute_turn(on_chunk)
    }

    pub fn start_turn(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, OpenAiError> {
        self.start_conversation(system_prompt, &[], user_prompt, tools, on_chunk)
    }

    pub fn continue_with_tool_results(
        &mut self,
        results: &[OpenAiToolResult],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, OpenAiError> {
        for (idx, result) in results.iter().enumerate() {
            let call_id = result
                .call_id
                .as_deref()
                .or_else(|| self.last_tool_call_ids.get(idx).map(String::as_str))
                .ok_or_else(|| {
                    OpenAiError::Protocol(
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

    pub fn continue_with_user_message(
        &mut self,
        message: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, OpenAiError> {
        self.messages.push(serde_json::json!({
            "role": "user",
            "content": message,
        }));
        self.last_tool_call_ids.clear();
        self.execute_turn(on_chunk)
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
            Err(OpenAiError::InvalidArgs(_))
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
            Err(OpenAiError::InvalidArgs(_))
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
            Err(OpenAiError::InvalidArgs(_))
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

    struct MockHttpResponse {
        status: &'static str,
        content_type: &'static str,
        body: String,
    }

    impl MockHttpResponse {
        fn json(status: &'static str, body: Value) -> Self {
            Self {
                status,
                content_type: "application/json",
                body: serde_json::to_string(&body).unwrap(),
            }
        }

        fn sse(events: &[&str]) -> Self {
            Self {
                status: "200 OK",
                content_type: "text/event-stream; charset=utf-8",
                body: events.concat(),
            }
        }
    }

    fn write_mock_response(stream: &mut std::net::TcpStream, resp: &MockHttpResponse) {
        let header = format!(
            "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            resp.status,
            resp.content_type,
            resp.body.len(),
            resp.body
        );
        stream.write_all(header.as_bytes()).unwrap();
        stream.flush().unwrap();
    }

    type RecordedRequests = Arc<Mutex<Vec<(String, String, Value)>>>;

    fn spawn_mock_server(
        responses: Vec<MockHttpResponse>,
    ) -> (std::net::SocketAddr, RecordedRequests, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::<(String, String, Value)>::new()));
        let recorded_srv = Arc::clone(&recorded);
        let handle = thread::spawn(move || {
            for resp in responses {
                let (mut stream, _) = listener.accept().unwrap();
                let req = read_http_request(&mut stream);
                recorded_srv.lock().unwrap().push(req);
                write_mock_response(&mut stream, &resp);
            }
        });
        (addr, recorded, handle)
    }

    fn bash_tool_schema() -> Value {
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a single bash command in the workspace to perform the requested edit action.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The bash command to execute."
                        }
                    },
                    "required": ["command"]
                }
            }
        })
    }

    #[test]
    fn openai_session_executes_single_and_multi_turn_parallel_tool_calls_against_mock_http() {
        let (addr, recorded, srv_handle) = spawn_mock_server(vec![
            MockHttpResponse::json(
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
            MockHttpResponse::json(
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
            MockHttpResponse::json(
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
            MockHttpResponse::json(
                "401 Unauthorized",
                serde_json::json!({
                    "error": { "message": "bad token" }
                }),
            ),
        ]);

        let client = Arc::new(OpenAiClient::new(OpenAiConfig {
            api_base: format!("http://{addr}/v1"),
            model: "test-model".to_owned(),
            api_key: Some("secret-key".to_owned()),
        }));

        // 1. Single-turn session
        let mut woot_session = OpenAiSession::new(Arc::clone(&client), Some(256), Some(0.0));
        let mut woot_chunks = String::new();
        let woot_resp = woot_session
            .start_turn(
                "sys",
                "usr",
                &[bash_tool_schema()],
                &mut |c| woot_chunks.push_str(c),
            )
            .unwrap();
        assert_eq!(woot_resp.tool_calls.len(), 1);
        assert_eq!(woot_resp.tool_calls[0].name, "bash");
        assert_eq!(
            woot_resp.tool_calls[0].arguments,
            serde_json::json!({ "command": "touch AGENTS.md" })
        );

        // 2. Multi-turn session with 2 parallel tool calls -> paired tool_call_id responses
        let mut review_session = OpenAiSession::new(Arc::clone(&client), None, None);
        let mut chunks = String::new();
        let turn0 = review_session
            .start_turn("rev_sys", "rev_usr", &[], &mut |c| chunks.push_str(c))
            .unwrap();
        assert_eq!(turn0.tool_calls.len(), 2);
        assert!(chunks.contains("Need two reads first"));

        let turn1 = review_session
            .continue_with_tool_results(
                &[
                    OpenAiToolResult {
                        call_id: turn0.tool_calls[0].id.clone(),
                        content: "{\"entries\":[]}".to_owned(),
                    },
                    OpenAiToolResult {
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
        let mut err_session = OpenAiSession::new(client_no_auth, None, None);
        let err = err_session.start_turn("s", "u", &[], &mut |_| {}).unwrap_err();
        assert!(err.to_string().contains("HTTP 401"));
        assert!(err.to_string().contains("bad token"));

        srv_handle.join().unwrap();

        let captured = recorded.lock().unwrap();
        assert_eq!(captured.len(), 4);
        assert!(captured[0].0.starts_with("POST /v1/chat/completions "));
        assert!(captured[0].1.to_lowercase().contains("authorization: bearer secret-key"));
        assert!(captured[0].1.to_lowercase().contains("x-response-format: openai"));
        assert_eq!(captured[0].2["stream"], true);
        assert_eq!(captured[0].2["max_tokens"], 256);
        assert!(captured[0].2["temperature"].as_f64().unwrap().abs() < 1e-6);

        // Turn 1 omitted max_tokens & temperature, and sent both tool results paired to call_p1 & call_p2.
        assert!(captured[2].2.get("max_tokens").is_none());
        assert!(captured[2].2.get("temperature").is_none());
        let msgs = captured[2].2["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["reasoning_content"], "Need two reads first");
        assert_eq!(msgs[2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "call_p1");
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["tool_call_id"], "call_p2");

        // No-key client omitted Authorization header.
        assert!(!captured[3].1.to_lowercase().contains("authorization:"));
    }

    #[test]
    fn openai_session_streams_sse_reasoning_content_and_parallel_tool_calls() {
        let (addr, recorded, srv_handle) = spawn_mock_server(vec![
            MockHttpResponse::sse(&[
                ": OPENROUTER PROCESSING\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning\":\"Think \"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"first.\"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello \"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_r0\",\"type\":\"function\",\"function\":{\"name\":\"list_dir\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_r1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\".\\\",\\\"show_hidden\\\":false}\"}}]}}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"total_tokens\":42}}\n\n",
                "data: [DONE]\n\n",
            ]),
            MockHttpResponse::sse(&[
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"All \"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done!\"}}]}\n\n",
                "data: [DONE]\n\n",
            ]),
        ]);

        let client = Arc::new(OpenAiClient::new(OpenAiConfig {
            api_base: format!("http://{addr}/v1"),
            model: "stream-model".to_owned(),
            api_key: Some("tok".to_owned()),
        }));
        let mut session = OpenAiSession::new(client, None, None);

        let mut streamed_turn0 = Vec::new();
        let turn0 = session
            .start_turn("sys", "usr", &[], &mut |c| {
                streamed_turn0.push(c.to_owned())
            })
            .unwrap();

        assert_eq!(turn0.reasoning_content.as_deref(), Some("Think first."));
        assert_eq!(turn0.content.as_deref(), Some("Hello world"));
        assert_eq!(turn0.tool_calls.len(), 2);
        assert_eq!(turn0.tool_calls[0].id.as_deref(), Some("call_r0"));
        assert_eq!(turn0.tool_calls[0].name, "list_dir");
        assert_eq!(
            turn0.tool_calls[0].arguments,
            serde_json::json!({ "path": ".", "show_hidden": false })
        );
        assert_eq!(turn0.tool_calls[1].id.as_deref(), Some("call_r1"));
        assert_eq!(turn0.tool_calls[1].name, "read_file");
        assert_eq!(
            turn0.tool_calls[1].arguments,
            serde_json::json!({ "path": "Cargo.toml" })
        );
        assert_eq!(
            &streamed_turn0[..7],
            &[
                "<think>\n",
                "Think ",
                "first.",
                "\n</think>\n",
                "Hello ",
                "world",
                "\n",
            ]
        );
        assert!(streamed_turn0[7].starts_with("[tool_call] list_dir("));
        assert!(streamed_turn0[8].starts_with("[tool_call] read_file("));

        let mut streamed_turn1 = Vec::new();
        let turn1 = session
            .continue_with_tool_results(
                &[
                    OpenAiToolResult {
                        call_id: turn0.tool_calls[0].id.clone(),
                        content: "{\"entries\":[\"Cargo.toml\"]}".to_owned(),
                    },
                    OpenAiToolResult {
                        call_id: turn0.tool_calls[1].id.clone(),
                        content: "[workspace]".to_owned(),
                    },
                ],
                &mut |c| streamed_turn1.push(c.to_owned()),
            )
            .unwrap();
        assert_eq!(turn1.content.as_deref(), Some("All done!"));
        assert!(turn1.tool_calls.is_empty());
        assert_eq!(streamed_turn1, vec!["All ", "done!", "\n"]);

        srv_handle.join().unwrap();

        let captured = recorded.lock().unwrap();
        assert_eq!(captured.len(), 2);
        let msgs = captured[1].2["messages"].as_array().unwrap();
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["reasoning_content"], "Think first.");
        assert_eq!(msgs[2]["content"], "Hello world");
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "call_r0");
        assert_eq!(msgs[2]["tool_calls"][1]["id"], "call_r1");
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "call_r0");
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["tool_call_id"], "call_r1");
    }

    #[test]
    fn openai_session_unwraps_cline_data_envelope_and_reasoning_field() {
        let (addr, _recorded, srv_handle) = spawn_mock_server(vec![MockHttpResponse::json(
            "200 OK",
            serde_json::json!({
                "success": true,
                "data": {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "reasoning": "cline thought",
                            "content": "done",
                            "tool_calls": [{
                                "id": "call_cline_1",
                                "type": "function",
                                "function": {
                                    "name": "keep",
                                    "arguments": "{\"observed_outcome\":\"ok\"}"
                                }
                            }]
                        }
                    }]
                }
            }),
        )]);

        let client = Arc::new(OpenAiClient::new(OpenAiConfig {
            api_base: format!("http://{addr}/api/v1"),
            model: "~z-ai/glm-latest:free".to_owned(),
            api_key: Some("sk-cline-test".to_owned()),
        }));
        let mut session = OpenAiSession::new(client, None, None);
        let mut emitted = String::new();
        let parsed = session
            .start_turn("sys", "usr", &[], &mut |c| emitted.push_str(c))
            .unwrap();

        assert_eq!(parsed.reasoning_content.as_deref(), Some("cline thought"));
        assert_eq!(parsed.content.as_deref(), Some("done"));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].id.as_deref(), Some("call_cline_1"));
        assert_eq!(parsed.tool_calls[0].name, "keep");
        assert!(emitted.starts_with("<think>\ncline thought\n</think>\ndone\n"));

        srv_handle.join().unwrap();
    }

    #[test]
    fn openai_session_retries_transient_rate_limits_and_fails_fast_on_non_retryable() {
        // 1. Sequence: HTTP 429 -> Cline wrapped 500(429) -> SSE 200 stream_initialization_failed(429) -> SSE 200 success.
        let (addr, recorded, srv_handle) = spawn_mock_server(vec![
            MockHttpResponse::json(
                "429 Too Many Requests",
                serde_json::json!({ "error": { "message": "rate limit exceeded" } }),
            ),
            MockHttpResponse::json(
                "500 Internal Server Error",
                serde_json::json!({
                    "error": "inference request failed: request failed with status 429: temporarily rate-limited upstream"
                }),
            ),
            MockHttpResponse::sse(&[
                "data: {\"error\":{\"code\":\"stream_initialization_failed\",\"message\":\"request failed with status 429: overloaded\"}}\n\n",
                "data: [DONE]\n\n",
            ]),
            MockHttpResponse::sse(&[
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"recovered\"}}]}\n\n",
                "data: [DONE]\n\n",
            ]),
        ]);

        let retry_client = Arc::new(OpenAiClient::with_retry_base_delay(
            OpenAiConfig {
                api_base: format!("http://{addr}/api/v1"),
                model: "~z-ai/glm-latest:free".to_owned(),
                api_key: None,
            },
            Duration::from_millis(1),
        ));
        let mut session = OpenAiSession::new(retry_client, None, None);
        let mut recovered_chunks = String::new();
        let resp = session
            .start_turn("s", "u", &[], &mut |c| recovered_chunks.push_str(c))
            .unwrap();
        assert_eq!(resp.content.as_deref(), Some("recovered"));
        assert_eq!(recovered_chunks, "recovered\n");
        srv_handle.join().unwrap();
        assert_eq!(recorded.lock().unwrap().len(), 4);

        // 2. Non-retryable HTTP 402 fails fast without retrying.
        let (addr_402, rec_402, srv_402) = spawn_mock_server(vec![MockHttpResponse::json(
            "402 Payment Required",
            serde_json::json!({ "error": { "message": "Add usage credits" } }),
        )]);
        let client_402 = Arc::new(OpenAiClient::with_retry_base_delay(
            OpenAiConfig {
                api_base: format!("http://{addr_402}/v1"),
                model: "m".to_owned(),
                api_key: None,
            },
            Duration::from_millis(1),
        ));
        let mut session_402 = OpenAiSession::new(client_402, None, None);
        let err_402 = session_402.start_turn("s", "u", &[], &mut |_| {}).unwrap_err();
        assert!(err_402.to_string().contains("HTTP 402"));
        srv_402.join().unwrap();
        assert_eq!(rec_402.lock().unwrap().len(), 1);

        // 3. Mid-stream SSE error after content was emitted fails fast without retrying.
        let (addr_mid, rec_mid, srv_mid) = spawn_mock_server(vec![MockHttpResponse::sse(&[
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"partial\"}}]}\n\n",
            "data: {\"error\":{\"message\":\"429 midstream disconnect\"}}\n\n",
            "data: [DONE]\n\n",
        ])]);
        let client_mid = Arc::new(OpenAiClient::with_retry_base_delay(
            OpenAiConfig {
                api_base: format!("http://{addr_mid}/v1"),
                model: "m".to_owned(),
                api_key: None,
            },
            Duration::from_millis(1),
        ));
        let mut session_mid = OpenAiSession::new(client_mid, None, None);
        let mut partial = String::new();
        let err_mid = session_mid
            .start_turn("s", "u", &[], &mut |c| partial.push_str(c))
            .unwrap_err();
        assert!(err_mid.to_string().contains("429 midstream disconnect"));
        assert_eq!(partial, "partial");
        srv_mid.join().unwrap();
        assert_eq!(rec_mid.lock().unwrap().len(), 1);
    }

    #[test]
    fn parse_retry_after_from_body_extracts_and_clamps_embedded_seconds() {
        assert_eq!(
            parse_retry_after_from_body(
                r#"{"metadata":{"retry_after_seconds":5,"retry_after_seconds_raw":5}}"#
            ),
            Some(Duration::from_secs(5))
        );
        assert_eq!(
            parse_retry_after_from_body(r#"\"retry_after_seconds\" : \"12\""#),
            Some(Duration::from_secs(12))
        );
        assert_eq!(
            parse_retry_after_from_body(r#"{"retry_after_seconds": 0}"#),
            Some(Duration::from_secs(1))
        );
        assert_eq!(
            parse_retry_after_from_body(r#"{"retry_after_seconds": 120}"#),
            Some(MAX_RETRY_DELAY)
        );
        assert_eq!(
            parse_retry_after_from_body(r#"{"retry_after_seconds_raw": 5}"#),
            None
        );
        assert_eq!(parse_retry_after_from_body("overloaded"), None);
    }

    #[test]
    fn config_redacts_api_key_and_sse_validates_eof_length_and_tool_deltas() {
        let cfg = OpenAiConfig {
            api_base: "https://example.com/v1".to_owned(),
            model: "m".to_owned(),
            api_key: Some("sk-secret-123".to_owned()),
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("sk-secret-123"));
        assert!(dbg.contains("[REDACTED]"));

        let flags = OpenAiCliFlags {
            api_key: Some("sk-flag-456".to_owned()),
            ..Default::default()
        };
        let fdbg = format!("{flags:?}");
        assert!(!fdbg.contains("sk-flag-456"));
        assert!(fdbg.contains("[REDACTED]"));

        assert_eq!(
            parse_retry_after(ureq::http::HeaderValue::from_str("0").ok().as_ref()),
            Some(Duration::from_secs(1))
        );

        // Premature EOF after partial content fails loudly.
        let truncated_sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
        let mut sink = String::new();
        assert!(matches!(
            read_sse_completion(truncated_sse.as_bytes(), "u", 0, &mut |c| sink.push_str(c)),
            SseOutcome::FatalError(OpenAiError::Http(_))
        ));

        // finish_reason=length fails loudly.
        let length_sse = "data: {\"choices\":[{\"delta\":{\"content\":\"cut\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n";
        assert!(matches!(
            read_sse_completion(length_sse.as_bytes(), "u", 0, &mut |_| {}),
            SseOutcome::FatalError(OpenAiError::Protocol(_))
        ));

        // Object arguments & repeated id without index merge cleanly.
        let obj_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_a\",\"function\":{\"name\":\"grep\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_a\",\"function\":{\"arguments\":{\"pattern\":\"foo\"}}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        match read_sse_completion(obj_sse.as_bytes(), "u", 0, &mut |_| {}) {
            SseOutcome::Done(completion) => {
                assert_eq!(completion.response.tool_calls.len(), 1);
                assert_eq!(completion.response.tool_calls[0].name, "grep");
                assert_eq!(completion.response.tool_calls[0].arguments["pattern"], "foo");
            }
            _ => panic!("expected SseOutcome::Done"),
        }
    }

    #[test]
    fn openai_session_preserves_reasoning_content_and_builds_multi_turn_history() {
        let (addr, recorded, srv_handle) = spawn_mock_server(vec![
            MockHttpResponse::json(
                "200 OK",
                serde_json::json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Inspecting follow-up context.",
                            "content": "It is version 0.2.0."
                        }
                    }]
                }),
            ),
            MockHttpResponse::json(
                "200 OK",
                serde_json::json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "Synthesized IDs worked."
                        }
                    }]
                }),
            ),
        ]);

        let client = Arc::new(OpenAiClient::new(OpenAiConfig {
            api_base: format!("http://{addr}/v1"),
            model: "qwen4-chat".to_owned(),
            api_key: None,
        }));
        let mut session = OpenAiSession::new(client, None, None);

        let history = vec![
            ChatMessage::user("What package is this?"),
            ChatMessage::assistant(
                None,
                Some("Let me read Cargo.toml first.".to_owned()),
                vec![InferToolCall {
                    id: Some("call_read_1".to_owned()),
                    name: "read_file".to_owned(),
                    arguments: serde_json::json!({ "path": "Cargo.toml" }),
                }],
            ),
            ChatMessage::tool("1: [package]\n2: version = \"0.2.0\"", Some("call_read_1".to_owned())),
            ChatMessage::assistant(
                Some("It is droska.".to_owned()),
                Some("Found package name.".to_owned()),
                Vec::new(),
            ),
        ];

        let resp = session
            .start_conversation("sys", &history, "What version is it?", &[], &mut |_| {})
            .unwrap();
        assert_eq!(resp.content.as_deref(), Some("It is version 0.2.0."));
        assert_eq!(
            resp.reasoning_content.as_deref(),
            Some("Inspecting follow-up context.")
        );

        // Also test Qwen4-originated history where tool_call.id and tool_call_id are None.
        let qwen_history = vec![
            ChatMessage::user("List files"),
            ChatMessage::assistant(
                None,
                Some("Calling list_dir".to_owned()),
                vec![InferToolCall {
                    id: None,
                    name: "list_dir".to_owned(),
                    arguments: serde_json::json!({ "path": "." }),
                }],
            ),
            ChatMessage::tool(".:\nCargo.toml", None),
            ChatMessage::assistant(Some("Only Cargo.toml.".to_owned()), None, Vec::new()),
        ];
        let resp2 = session
            .start_conversation("sys2", &qwen_history, "Anything else?", &[], &mut |_| {})
            .unwrap();
        assert_eq!(resp2.content.as_deref(), Some("Synthesized IDs worked."));

        // Orphan Tool message without call_id fails loudly.
        let bad_err = session
            .start_conversation(
                "sys",
                &[ChatMessage::tool("orphan", None)],
                "hi",
                &[],
                &mut |_| {},
            )
            .unwrap_err();
        assert!(matches!(bad_err, OpenAiError::Protocol(_)));

        srv_handle.join().unwrap();

        let captured = recorded.lock().unwrap();
        assert_eq!(captured.len(), 2);

        let msgs0 = captured[0].2["messages"].as_array().unwrap();
        assert_eq!(msgs0.len(), 6);
        assert_eq!(msgs0[0]["role"], "system");
        assert_eq!(msgs0[0]["content"], "sys");
        assert_eq!(msgs0[1]["role"], "user");
        assert_eq!(msgs0[1]["content"], "What package is this?");
        assert_eq!(msgs0[2]["role"], "assistant");
        assert_eq!(msgs0[2]["reasoning_content"], "Let me read Cargo.toml first.");
        assert!(msgs0[2]["content"].is_null());
        assert_eq!(msgs0[2]["tool_calls"][0]["id"], "call_read_1");
        assert_eq!(msgs0[2]["tool_calls"][0]["function"]["name"], "read_file");
        assert_eq!(msgs0[3]["role"], "tool");
        assert_eq!(msgs0[3]["tool_call_id"], "call_read_1");
        assert_eq!(msgs0[4]["role"], "assistant");
        assert_eq!(msgs0[4]["reasoning_content"], "Found package name.");
        assert_eq!(msgs0[4]["content"], "It is droska.");
        assert_eq!(msgs0[5]["role"], "user");
        assert_eq!(msgs0[5]["content"], "What version is it?");

        let msgs1 = captured[1].2["messages"].as_array().unwrap();
        assert_eq!(msgs1.len(), 6);
        let synth_id = msgs1[2]["tool_calls"][0]["id"].as_str().unwrap();
        assert!(!synth_id.is_empty());
        assert_eq!(msgs1[3]["tool_call_id"], synth_id);
        assert!(msgs1[4].get("reasoning_content").is_none());
    }
}
