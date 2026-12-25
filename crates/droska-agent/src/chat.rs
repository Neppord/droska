use std::path::Path;

use droska_protocol::{ChatMessageRole, ChatToolTrace, ChatTurn, Role};
use droska_tools::ToolRegistry;
use serde_json::Value;

use crate::backend::{
    BackendProvider, ChatBackend, ToolResultMessage, tool_descriptor_to_schema, truncate_with_marker,
};
use crate::error::AgentError;

/// Successful response payload for an ephemeral read-only chat turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatResponse {
    pub reply: String,
    pub tool_calls: Vec<ChatToolTrace>,
}

const MAX_TOOL_TURNS: usize = 12;
const MAX_TOOL_RESULT_BYTES: usize = 24_000;
const MAX_ARGS_PREVIEW_BYTES: usize = 160;

const CHAT_SYSTEM_PROMPT: &str = "\
You are Droska's read-only project assistant (an ephemeral side-question / `btw` chat).
Answer the user's questions about the current project accurately and concisely.
You have access to read-only inspection tools to explore directories, read files, grep, and inspect git/tickets/mikado state.
You cannot modify files, run write operations, or create tickets — this conversation is never saved.
When referencing files or symbols, verify them with your tools instead of guessing.";

/// Incremental progress events emitted while answering an ephemeral read-only chat turn.
pub enum ChatProgressEvent {
    Phase(String),
    Chunk(String),
    ToolCall(ChatToolTrace),
}

fn build_user_prompt(messages: &[ChatTurn], root: &Path) -> String {
    let mut prompt = format!("Workspace root: {}\n", root.display());
    if messages.len() == 1 {
        prompt.push('\n');
        prompt.push_str(&messages[0].content);
        return prompt;
    }

    prompt.push_str("\nConversation so far:\n");
    let history = &messages[..messages.len() - 1];
    for turn in history {
        let label = match turn.role {
            ChatMessageRole::User => "User",
            ChatMessageRole::Assistant => "Assistant",
        };
        prompt.push_str(&format!("\n{label}:\n{}\n", turn.content));
    }
    let latest = &messages[messages.len() - 1];
    prompt.push_str(&format!("\nLatest User question:\n{}\n", latest.content));
    prompt
}

fn format_args_preview(args: &Value) -> String {
    let compact = serde_json::to_string(args).unwrap_or_else(|_| "{}".to_owned());
    truncate_with_marker(compact, MAX_ARGS_PREVIEW_BYTES)
}

fn read_only_tool_schemas(registry: &ToolRegistry) -> Vec<Value> {
    registry
        .descriptors_for_role(Role::Requester)
        .into_iter()
        .map(|desc| tool_descriptor_to_schema(&desc))
        .collect()
}

/// Run one ephemeral read-only chat turn against `backend` using all read-only tools in `registry`.
/// Never records transcripts or mutates repository state.
pub fn run_ephemeral_chat_with_backend(
    backend: &mut dyn ChatBackend,
    registry: &ToolRegistry,
    root: &Path,
    messages: &[ChatTurn],
    is_cancelled: &dyn Fn() -> bool,
    on_event: &mut dyn FnMut(ChatProgressEvent),
) -> Result<ChatResponse, AgentError> {
    let Some(last) = messages.last() else {
        return Err(AgentError::InvalidArgs("messages must not be empty".to_owned()));
    };
    if last.role != ChatMessageRole::User || last.content.trim().is_empty() {
        return Err(AgentError::InvalidArgs(
            "last chat message must be a non-empty user message".to_owned(),
        ));
    }
    if is_cancelled() {
        return Err(AgentError::ContractViolation("chat request cancelled".to_owned()));
    }

    let tools = read_only_tool_schemas(registry);
    let user_prompt = build_user_prompt(messages, root);
    on_event(ChatProgressEvent::Phase("Thinking…".to_owned()));

    let mut parsed = {
        let mut on_chunk = |chunk: &str| {
            on_event(ChatProgressEvent::Chunk(chunk.to_owned()));
        };
        backend.start_turn(CHAT_SYSTEM_PROMPT, &user_prompt, &tools, &mut on_chunk)?
    };
    let mut tool_calls = Vec::new();

    for turn_idx in 0..MAX_TOOL_TURNS {
        if is_cancelled() {
            return Err(AgentError::ContractViolation("chat request cancelled".to_owned()));
        }
        if parsed.tool_calls.is_empty() {
            let reply = parsed.content.unwrap_or_default().trim().to_owned();
            return Ok(ChatResponse { reply, tool_calls });
        }

        let mut results = Vec::with_capacity(parsed.tool_calls.len());
        for call in parsed.tool_calls {
            if is_cancelled() {
                return Err(AgentError::ContractViolation("chat request cancelled".to_owned()));
            }
            on_event(ChatProgressEvent::Phase(format!(
                "Running {} (step {})…",
                call.name,
                turn_idx + 1
            )));
            let args_preview = format_args_preview(&call.arguments);
            let (ok, content) = match registry.invoke_json_in(
                Role::Requester,
                &call.name,
                call.arguments,
                Some(root),
            ) {
                Ok(val) => {
                    let text = serde_json::to_string(&val).unwrap_or_else(|_| val.to_string());
                    (true, truncate_with_marker(text, MAX_TOOL_RESULT_BYTES))
                }
                Err(err) => (false, format!("error ({:?}): {}", err.code, err.message)),
            };
            let trace = ChatToolTrace {
                tool: call.name.clone(),
                args_preview,
                ok,
            };
            on_event(ChatProgressEvent::ToolCall(trace.clone()));
            tool_calls.push(trace);
            results.push(ToolResultMessage {
                call_id: call.id,
                content,
            });
        }

        on_event(ChatProgressEvent::Phase("Thinking…".to_owned()));
        parsed = {
            let mut on_chunk = |chunk: &str| {
                on_event(ChatProgressEvent::Chunk(chunk.to_owned()));
            };
            backend.continue_with_tool_results(&results, &mut on_chunk)?
        };
    }

    let reply = match parsed.content {
        Some(text) if !text.trim().is_empty() => text.trim().to_owned(),
        _ => format!(
            "Reached read-only tool turn limit ({MAX_TOOL_TURNS}). Try asking a narrower question."
        ),
    };
    Ok(ChatResponse { reply, tool_calls })
}

/// Convenience wrapper executing an ephemeral read-only chat turn via [`BackendProvider`].
pub fn run_ephemeral_chat_with_progress(
    provider: &BackendProvider,
    registry: &ToolRegistry,
    root: &Path,
    messages: &[ChatTurn],
    is_cancelled: &dyn Fn() -> bool,
    on_event: &mut dyn FnMut(ChatProgressEvent),
) -> Result<ChatResponse, AgentError> {
    on_event(ChatProgressEvent::Phase("Loading model…".to_owned()));
    provider.with_backend(|backend, _| {
        run_ephemeral_chat_with_backend(backend, registry, root, messages, is_cancelled, on_event)
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ToolCall};
    use serde_json::json;

    use super::*;

    struct FakeBackend {
        turns: VecDeque<ParsedAssistantResponse>,
    }

    impl ChatBackend for FakeBackend {
        fn start_turn(
            &mut self,
            _system_prompt: &str,
            _user_prompt: &str,
            tools: &[Value],
            on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            assert!(
                tools.iter().all(|t| {
                    let name = t["function"]["name"].as_str().unwrap_or("");
                    name != "write_file" && name != "edit_file" && name != "bash"
                }),
                "chat must expose only read-only tools"
            );
            on_chunk("checking files");
            Ok(self.turns.pop_front().expect("unexpected start_turn"))
        }

        fn continue_with_tool_results(
            &mut self,
            results: &[ToolResultMessage],
            on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            assert_eq!(results.len(), 1);
            assert!(results[0].content.contains("Cargo.toml"));
            on_chunk("done");
            Ok(self.turns.pop_front().expect("unexpected continuation"))
        }

        fn continue_with_user_message(
            &mut self,
            _message: &str,
            _on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            unreachable!("not used by ephemeral chat")
        }
    }

    #[test]
    fn ephemeral_chat_uses_read_only_tools_and_emits_progress() {
        let dir = std::env::temp_dir().join(format!("droska-chat-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();

        let registry = ToolRegistry::with_builtin_tools(None);
        let mut backend = FakeBackend {
            turns: VecDeque::from([
                ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![ToolCall {
                        id: Some("call_1".to_owned()),
                        name: "list_dir".to_owned(),
                        arguments: json!({ "path": dir.to_string_lossy() }),
                    }],
                },
                ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("The project contains Cargo.toml.".to_owned()),
                    tool_calls: Vec::new(),
                },
            ]),
        };

        let mut events = Vec::new();
        let resp = run_ephemeral_chat_with_backend(
            &mut backend,
            &registry,
            &dir,
            &[ChatTurn {
                role: ChatMessageRole::User,
                content: "What files are here?".to_owned(),
            }],
            &|| false,
            &mut |ev| events.push(ev),
        )
        .unwrap();

        assert_eq!(resp.reply, "The project contains Cargo.toml.");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].tool, "list_dir");
        assert!(resp.tool_calls[0].ok);
        assert!(events.iter().any(|e| matches!(e, ChatProgressEvent::Chunk(_))));
        assert!(events.iter().any(|e| matches!(e, ChatProgressEvent::ToolCall(_))));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
