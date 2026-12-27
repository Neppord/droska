use std::path::{Path, PathBuf};
use std::sync::Arc;

use droska_agent::backend::{
    AgentRequesterRunner, AgentVerifierRunner, AgentWizardExecutor, BackendProvider,
};
use droska_agent::openai::OpenAiClient;
use droska_agent::pi_backend::PiConfig;
use droska_agent::requester::MikadoRequester;
use droska_agent::shared_model::SharedQwen4;
use droska_agent::verifier::TicketVerifier;
use droska_infer_proto::tokenizer::ReasoningEffort;
use droska_openai::OpenAiConfig;
use droska_tools::ToolRegistry;

pub const DEFAULT_QWEN4_REASONING_EFFORT: ReasoningEffort = ReasoningEffort::High;
const DEFAULT_QWEN4_MAX_TOKENS: usize = 16384;

fn parse_max_tokens_value(raw: &str) -> usize {
    let trimmed = raw.trim();
    let val: usize = trimmed
        .parse()
        .unwrap_or_else(|err| panic!("invalid DROSKA_MAX_TOKENS='{raw}': {err}"));
    assert!(val >= 1, "invalid DROSKA_MAX_TOKENS={val}: must be >= 1");
    val
}

fn qwen4_max_tokens_from_env() -> usize {
    match std::env::var_os("DROSKA_MAX_TOKENS") {
        None => DEFAULT_QWEN4_MAX_TOKENS,
        Some(os) => {
            let raw = os
                .to_str()
                .unwrap_or_else(|| panic!("invalid DROSKA_MAX_TOKENS: non-UTF-8 value {os:?}"));
            parse_max_tokens_value(raw)
        }
    }
}

/// Shared tool registry, verifier, requester, and backend provider runtime.
pub struct AgentRuntime {
    pub registry: Arc<ToolRegistry>,
    pub verifier: Arc<dyn TicketVerifier>,
    pub requester: Arc<dyn MikadoRequester>,
    pub provider: BackendProvider,
}

pub fn load_repo_wizards(registry: &ToolRegistry, root: &Path) {
    if let Err(err) = registry.reload_wizards(root) {
        eprintln!(
            "[droska] failed loading .droska/wizards from {}: {}",
            root.display(),
            err.message
        );
    }
    if let Err(err) = registry.reload_repo_config(root) {
        eprintln!(
            "[droska] failed loading .droska.yml from {}: {}",
            root.display(),
            err.message
        );
    }
}

fn build_agent_runtime_with_provider(
    initial_dir: PathBuf,
    provider: BackendProvider,
) -> AgentRuntime {
    let wizard = Arc::new(AgentWizardExecutor::new(
        initial_dir.clone(),
        provider.clone(),
    ));
    let registry = Arc::new(ToolRegistry::with_builtin_tools(Some(wizard)));
    load_repo_wizards(&registry, &initial_dir);
    let verifier: Arc<dyn TicketVerifier> =
        Arc::new(AgentVerifierRunner::new(provider.clone(), Arc::clone(&registry)));
    let requester: Arc<dyn MikadoRequester> =
        Arc::new(AgentRequesterRunner::new(provider.clone(), Arc::clone(&registry)));
    AgentRuntime {
        registry,
        verifier,
        requester,
        provider,
    }
}

/// Build an [`AgentRuntime`] backed by the `pi` CLI (`PiBackend`).
pub fn build_pi_agent_runtime(initial_dir: PathBuf, pi_cfg: PiConfig) -> AgentRuntime {
    build_agent_runtime_with_provider(initial_dir, BackendProvider::Pi(pi_cfg))
}

/// Build an [`AgentRuntime`] backed by a local Qwen4 model directory (or the default HF snapshot).
pub fn build_local_qwen4_runtime(
    initial_dir: PathBuf,
    model_dir: Option<PathBuf>,
) -> AgentRuntime {
    build_agent_runtime_with_provider(
        initial_dir,
        BackendProvider::Qwen4 {
            model: Arc::new(SharedQwen4::new(model_dir)),
            reasoning_effort: DEFAULT_QWEN4_REASONING_EFFORT,
            max_tokens: qwen4_max_tokens_from_env(),
            temperature: None,
        },
    )
}

/// Build the shared runtime backed by a remote `droska-infer serve` TCP instance.
pub fn build_remote_qwen4_runtime(initial_dir: PathBuf, addr: String) -> AgentRuntime {
    build_agent_runtime_with_provider(
        initial_dir,
        BackendProvider::Qwen4Remote {
            addr,
            reasoning_effort: DEFAULT_QWEN4_REASONING_EFFORT,
            max_tokens: qwen4_max_tokens_from_env(),
            temperature: None,
        },
    )
}

/// Build the shared runtime using an OpenAI endpoint when configured, or local Qwen4 otherwise.
pub fn build_agent_runtime(initial_dir: PathBuf, openai: Option<OpenAiConfig>) -> AgentRuntime {
    match openai {
        Some(cfg) => build_agent_runtime_with_provider(
            initial_dir,
            BackendProvider::OpenAi {
                client: Arc::new(OpenAiClient::new(cfg)),
                max_tokens: None,
                temperature: None,
            },
        ),
        None => build_local_qwen4_runtime(initial_dir, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_max_tokens_value_accepts_positive_integers() {
        assert_eq!(parse_max_tokens_value("1"), 1);
        assert_eq!(parse_max_tokens_value(" 4096 "), 4096);
        assert_eq!(parse_max_tokens_value("16384"), DEFAULT_QWEN4_MAX_TOKENS);
    }

    #[test]
    #[should_panic(expected = "must be >= 1")]
    fn parse_max_tokens_value_rejects_zero() {
        let _ = parse_max_tokens_value("0");
    }

    #[test]
    #[should_panic(expected = "invalid DROSKA_MAX_TOKENS")]
    fn parse_max_tokens_value_rejects_non_numeric() {
        let _ = parse_max_tokens_value("abc");
    }

    #[test]
    #[should_panic(expected = "invalid DROSKA_MAX_TOKENS")]
    fn parse_max_tokens_value_rejects_empty() {
        let _ = parse_max_tokens_value("   ");
    }
}
