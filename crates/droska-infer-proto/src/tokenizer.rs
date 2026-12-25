use serde::{Deserialize, Serialize};

use crate::error::InferError;

/// Reasoning effort controls for Qwen4 chat formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn parse(s: &str) -> Result<Self, InferError> {
        match s {
            "off" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            _ => Err(InferError::InvalidConfig(format!(
                "unsupported reasoning effort '{s}', expected off|low|high|xhigh"
            ))),
        }
    }
}

/// Conversation message role supported by the Qwen4 chat protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// Assistant tool invocation in chat history or parsed model output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// Structured chat turn matching Qwen4's chat protocol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn assistant(
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: ChatRole::Assistant,
            content,
            reasoning_content,
            tool_calls,
            tool_call_id: None,
        }
    }

    pub fn tool(content: impl Into<String>, tool_call_id: Option<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id,
        }
    }
}

/// Parsed fields of a generated Qwen4 assistant turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedAssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_message_constructors_and_serde_roundtrip() {
        let sys = ChatMessage::system("You are helpful.");
        let usr = ChatMessage::user("Read src/lib.rs");
        let asst = ChatMessage::assistant(
            Some("Checking now.".to_owned()),
            Some("Need to inspect lib.rs".to_owned()),
            vec![ToolCall {
                id: Some("call_1".to_owned()),
                name: "read_file".to_owned(),
                arguments: serde_json::json!({ "path": "src/lib.rs" }),
            }],
        );
        let tool = ChatMessage::tool("fn main() {}", Some("call_1".to_owned()));

        // Empty/None fields are omitted and ChatRole uses snake_case
        let usr_val = serde_json::to_value(&usr).unwrap();
        assert_eq!(usr_val, serde_json::json!({ "role": "user", "content": "Read src/lib.rs" }));
        assert_eq!(serde_json::to_value(ChatRole::System).unwrap(), serde_json::json!("system"));
        assert_eq!(serde_json::to_value(ChatRole::Assistant).unwrap(), serde_json::json!("assistant"));
        assert_eq!(serde_json::to_value(ChatRole::Tool).unwrap(), serde_json::json!("tool"));

        // Minimal JSON deserializes with defaults for omitted optional fields
        let minimal: ChatMessage = serde_json::from_str(r#"{"role":"assistant"}"#).unwrap();
        assert_eq!(minimal, ChatMessage::assistant(None, None, Vec::new()));

        let history = vec![sys, usr, asst, tool];
        let json = serde_json::to_string(&history).unwrap();
        let decoded: Vec<ChatMessage> = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, history);
    }
}
