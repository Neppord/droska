use std::fmt;

use droska_infer_proto::error::InferError;
use droska_openai::OpenAiError;
use droska_protocol::ToolError;

/// Errors produced by `droska-agent` while driving tools, snapshots, or inference.
#[derive(Debug)]
pub enum AgentError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Http(String),
    Infer(InferError),
    Tool(ToolError),
    ContractViolation(String),
    InvalidArgs(String),
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Json(err) => write!(f, "JSON error: {err}"),
            Self::Http(msg) => write!(f, "HTTP error: {msg}"),
            Self::Infer(err) => write!(f, "inference error: {err}"),
            Self::Tool(err) => write!(f, "tool error ({:?}): {}", err.code, err.message),
            Self::ContractViolation(msg) => write!(f, "agent contract violation: {msg}"),
            Self::InvalidArgs(msg) => write!(f, "invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for AgentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Json(err) => Some(err),
            Self::Infer(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for AgentError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_json::Error> for AgentError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

impl From<InferError> for AgentError {
    fn from(err: InferError) -> Self {
        Self::Infer(err)
    }
}

impl From<OpenAiError> for AgentError {
    fn from(err: OpenAiError) -> Self {
        match err {
            OpenAiError::InvalidArgs(msg) => Self::InvalidArgs(msg),
            OpenAiError::Http(msg) => Self::Http(msg),
            OpenAiError::Json(err) => Self::Json(err),
            OpenAiError::Protocol(msg) => Self::ContractViolation(msg),
        }
    }
}

impl From<ToolError> for AgentError {
    fn from(err: ToolError) -> Self {
        Self::Tool(err)
    }
}

/// Return `true` when an error message represents a transient LLM/network failure worth retrying.
pub fn is_transient_error_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    [
        "interaction ended with status failed",
        "429",
        "rate limit",
        "rate-limit",
        "too many requests",
        "overloaded",
        "500",
        "502",
        "503",
        "504",
        "internal server error",
        "service unavailable",
        "bad gateway",
        "gateway timeout",
        "temporarily unavailable",
        "timed out",
        "timeout",
        "connection reset",
        "connection refused",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}
