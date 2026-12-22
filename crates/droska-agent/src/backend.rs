use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use droska_infer::generate::{ChatSession, SamplingConfig};
use droska_infer::model::Qwen4Model;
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
    PrerequisiteDiscoveryOutput, MikadoRequester, run_prerequisite_discovery_with_backend,
    run_requester_with_backend,
};
use crate::verifier::{VerificationOutcome, SimVerifier, run_verifier_for_event_loop_with_backend};
use crate::shared_model::SharedQwen4;
use crate::executor::{
    agent_err_to_tool_err, execute_multi_shot_wizard_tool_with_backend,
    execute_single_shot_wizard_tool_with_backend,
};

const DEFAULT_TOP_K: usize = 20;
const DEFAULT_TOP_P: f32 = 0.95;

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

/// Local Qwen4 backend preserving KV/GDN/PLE state across turns via [`ChatSession`].
pub struct Qwen4ChatBackend<'a> {
    model: &'a Qwen4Model,
    tokenizer: &'a Qwen4Tokenizer,
    session: Option<ChatSession<'a>>,
    effort: ReasoningEffort,
    max_tokens: usize,
    sampling: SamplingConfig,
}

impl<'a> Qwen4ChatBackend<'a> {
    pub fn new(
        model: &'a Qwen4Model,
        tokenizer: &'a Qwen4Tokenizer,
        effort: ReasoningEffort,
        max_tokens: usize,
        temperature: f32,
    ) -> Self {
        let sampling = if temperature <= 0.0 {
            SamplingConfig::greedy()
        } else {
            SamplingConfig {
                temperature,
                top_k: DEFAULT_TOP_K,
                top_p: DEFAULT_TOP_P,
                seed: None,
                compute_logprobs: false,
            }
        };
        Self {
            model,
            tokenizer,
            session: None,
            effort,
            max_tokens,
            sampling,
        }
    }

    fn finish_turn(
        session: &mut ChatSession<'a>,
        tokenizer: &Qwen4Tokenizer,
        effort: ReasoningEffort,
        max_tokens: usize,
        sampling: &SamplingConfig,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let turn = session.generate_turn(max_tokens, sampling, on_chunk)?;
        if turn.stop_token.is_none() {
            return Err(AgentError::ContractViolation(
                "local Qwen4 response hit max_tokens before stop token".to_owned(),
            ));
        }
        Ok(tokenizer.parse_generated_turn(&turn.generated_ids, effort)?)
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
        let mut session = ChatSession::new(self.model, self.tokenizer, None)?;
        let msgs = [
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_prompt),
        ];
        let prompt_ids = self
            .tokenizer
            .encode_chat(&msgs, tools, true, self.effort, true)?;
        let _ = session.append_tokens(&prompt_ids)?;
        let parsed = Self::finish_turn(
            &mut session,
            self.tokenizer,
            self.effort,
            self.max_tokens,
            &self.sampling,
            on_chunk,
        )?;
        self.session = Some(session);
        Ok(parsed)
    }

    fn continue_with_tool_results(
        &mut self,
        results: &[ToolResultMessage],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let session = self.session.as_mut().ok_or_else(|| {
            AgentError::ContractViolation(
                "continue_with_tool_results called before start_turn".to_owned(),
            )
        })?;
        let outputs: Vec<&str> = results.iter().map(|r| r.content.as_str()).collect();
        let suffix_ids = self
            .tokenizer
            .encode_tool_turns_suffix(&outputs, self.effort)?;
        let _ = session.append_tokens(&suffix_ids)?;
        Self::finish_turn(
            session,
            self.tokenizer,
            self.effort,
            self.max_tokens,
            &self.sampling,
            on_chunk,
        )
    }

    fn continue_with_user_message(
        &mut self,
        message: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let session = self.session.as_mut().ok_or_else(|| {
            AgentError::ContractViolation(
                "continue_with_user_message called before start_turn".to_owned(),
            )
        })?;
        let suffix_ids = self
            .tokenizer
            .encode_user_turn_suffix(message, self.effort)?;
        let _ = session.append_tokens(&suffix_ids)?;
        Self::finish_turn(
            session,
            self.tokenizer,
            self.effort,
            self.max_tokens,
            &self.sampling,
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
        temperature: f32,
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
            Self::Qwen4 { .. } => role.to_owned(),
            Self::OpenAi { .. } => format!("{role}/openai"),
            Self::Pi(_) => format!("{role}/pi"),
        }
    }

    pub fn model_hint(&self) -> Option<&str> {
        match self {
            Self::Qwen4 { .. } => None,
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

pub(crate) fn truncate_with_marker(raw: String, max_bytes: usize) -> String {
    if raw.len() <= max_bytes {
        return raw;
    }
    let (head, _) = truncate_utf8(&raw, max_bytes);
    format!("{head}\n...[truncated]")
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
