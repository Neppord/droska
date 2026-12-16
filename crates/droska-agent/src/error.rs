use std::fmt;

use droska_infer::error::InferError;
use droska_protocol::ToolError;

/// Errors produced by `droska-agent` while driving tools, snapshots, or inference.
#[derive(Debug)]
pub enum AgentError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Http(String),
    Infer(InferError),
    Tool(ToolError),
    Git(String),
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
            Self::Git(msg) => write!(f, "git error: {msg}"),
            Self::ContractViolation(msg) => write!(f, "WoOT contract violation: {msg}"),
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

impl From<ToolError> for AgentError {
    fn from(err: ToolError) -> Self {
        Self::Tool(err)
    }
}
