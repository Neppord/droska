use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tokenizer::ParsedAssistantResponse;

/// Newline-delimited JSON request sent by a client to `droska-infer serve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientRequest {
    Ping,
    StartTurn {
        system: String,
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
