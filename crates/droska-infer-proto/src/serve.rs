use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tokenizer::{ChatMessage, ParsedAssistantResponse};

/// Newline-delimited JSON request sent by a client to `droska-infer serve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientRequest {
    Ping,
    StartTurn {
        system: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        history: Vec<ChatMessage>,
        user: String,
        tools: Vec<Value>,
        effort: String,
        max_tokens: usize,
        temperature: Option<f32>,
    },
    ContinueToolResults {
        outputs: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        call_ids: Vec<Option<String>>,
    },
    ContinueUser {
        message: String,
    },
    Close,
}

/// Classification for turn-level errors that a client may retry or handle directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnErrorKind {
    Malformed,
    AbortedLoop,
    MaxTokens,
}

/// Exact prefill/decode/PLD metrics for one completed or failed generation turn.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TurnStats {
    pub pp_tokens: usize,
    pub pp_ms: f64,
    pub tg_tokens: usize,
    pub tg_ms: f64,
    #[serde(default)]
    pub queue_ms: f64,
    pub draft_steps: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
}

/// Newline-delimited JSON event streamed by `droska-infer serve` back to a client.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    Pong {
        max_slots: usize,
    },
    Chunk {
        text: String,
    },
    Progress {
        pp_tokens: usize,
        pp_ms: f64,
        tg_tokens: usize,
        tg_ms: f64,
        #[serde(default)]
        queue_ms: f64,
        draft_steps: usize,
        draft_proposed: usize,
        draft_accepted: usize,
    },
    Done {
        parsed: ParsedAssistantResponse,
        stats: TurnStats,
    },
    TurnError {
        kind: TurnErrorKind,
        message: String,
        stats: TurnStats,
    },
    Error {
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ToolCall;

    #[test]
    fn start_turn_serde_roundtrip_with_and_without_history() {
        let empty_req = ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: Vec::new(),
            user: "hello".to_owned(),
            tools: Vec::new(),
            effort: "low".to_owned(),
            max_tokens: 256,
            temperature: Some(0.7),
        };
        let empty_val = serde_json::to_value(&empty_req).unwrap();
        assert!(
            empty_val.get("history").is_none(),
            "empty history should be omitted: {empty_val}"
        );

        // Legacy payload without `history` field deserializes cleanly with empty history
        let legacy_json = r#"{"type":"start_turn","system":"sys","user":"hi","tools":[],"effort":"off","max_tokens":64,"temperature":null}"#;
        let legacy: ClientRequest = serde_json::from_str(legacy_json).unwrap();
        match legacy {
            ClientRequest::StartTurn {
                system,
                history,
                user,
                effort,
                max_tokens,
                temperature,
                ..
            } => {
                assert_eq!(system, "sys");
                assert!(history.is_empty());
                assert_eq!(user, "hi");
                assert_eq!(effort, "off");
                assert_eq!(max_tokens, 64);
                assert_eq!(temperature, None);
            }
            other => panic!("expected StartTurn, got {other:?}"),
        }

        let history = vec![
            ChatMessage::user("first question"),
            ChatMessage::assistant(
                Some("calling tool".to_owned()),
                Some("thinking".to_owned()),
                vec![ToolCall {
                    id: Some("c1".to_owned()),
                    name: "list_dir".to_owned(),
                    arguments: serde_json::json!({ "path": "." }),
                }],
            ),
            ChatMessage::tool("Cargo.toml\nsrc/", Some("c1".to_owned())),
            ChatMessage::assistant(Some("Found Cargo.toml.".to_owned()), None, Vec::new()),
        ];
        let req = ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: history.clone(),
            user: "follow up".to_owned(),
            tools: vec![serde_json::json!({ "name": "list_dir" })],
            effort: "high".to_owned(),
            max_tokens: 1024,
            temperature: None,
        };
        let encoded = serde_json::to_string(&req).unwrap();
        let decoded: ClientRequest = serde_json::from_str(&encoded).unwrap();
        match decoded {
            ClientRequest::StartTurn {
                system,
                history: dec_history,
                user,
                tools,
                effort,
                max_tokens,
                temperature,
            } => {
                assert_eq!(system, "sys");
                assert_eq!(dec_history, history);
                assert_eq!(user, "follow up");
                assert_eq!(tools.len(), 1);
                assert_eq!(effort, "high");
                assert_eq!(max_tokens, 1024);
                assert_eq!(temperature, None);
            }
            other => panic!("expected StartTurn, got {other:?}"),
        }
    }
}
