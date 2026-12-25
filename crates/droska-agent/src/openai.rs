use std::sync::Arc;

use droska_infer_proto::tokenizer::{ChatMessage, ParsedAssistantResponse};
pub use droska_openai::{
    ENV_OPENAI_API_KEY, ENV_OPENAI_BASE_URL, ENV_OPENAI_MODEL, OpenAiCliFlags, OpenAiClient,
    OpenAiConfig, resolve_openai_config, resolve_openai_config_with_env,
};
use droska_openai::{OpenAiSession, OpenAiToolResult};
use serde_json::Value;

use crate::backend::{ChatBackend, ToolResultMessage};
use crate::error::AgentError;

/// OpenAI Chat Completions backend adapter implementing [`ChatBackend`] via `droska_openai`.
pub struct OpenAiChatBackend {
    session: OpenAiSession,
}

impl OpenAiChatBackend {
    pub fn new(
        client: Arc<OpenAiClient>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
    ) -> Self {
        Self {
            session: OpenAiSession::new(client, max_tokens, temperature),
        }
    }
}

impl ChatBackend for OpenAiChatBackend {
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
        self.session
            .start_conversation(system_prompt, history, user_prompt, tools, on_chunk)
            .map_err(AgentError::from)
    }

    fn continue_with_tool_results(
        &mut self,
        results: &[ToolResultMessage],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let mapped: Vec<OpenAiToolResult> = results
            .iter()
            .map(|r| OpenAiToolResult {
                call_id: r.call_id.clone(),
                content: r.content.clone(),
            })
            .collect();
        self.session
            .continue_with_tool_results(&mapped, on_chunk)
            .map_err(AgentError::from)
    }

    fn continue_with_user_message(
        &mut self,
        message: &str,
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        self.session
            .continue_with_user_message(message, on_chunk)
            .map_err(AgentError::from)
    }
}
