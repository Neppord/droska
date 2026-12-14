mod list_dir;
mod read_file;

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use droska_protocol::{ToolCall, ToolError, ToolErrorCode, ToolOutput};

pub use read_file::{DEFAULT_MAX_LINES, MAX_OUTPUT_BYTES};

/// Dispatches a canonical tool call to its Rust implementation.
pub fn invoke(call: &ToolCall) -> Result<ToolOutput, ToolError> {
    match call {
        ToolCall::ListDir(args) => list_dir::list_dir(args).map(ToolOutput::ListDir),
        ToolCall::ReadFile(args) => read_file::read_file(args).map(ToolOutput::ReadFile),
    }
}

pub(crate) fn expand_tilde(path: &str) -> PathBuf {
    if path == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = path.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(path)
}

pub(crate) fn resolve_non_empty_path(path: &str) -> Result<PathBuf, ToolError> {
    if path.trim().is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "path must not be empty".to_owned(),
        });
    }
    Ok(expand_tilde(path))
}

pub(crate) fn map_io_error(err: std::io::Error, path: &Path) -> ToolError {
    let code = match err.kind() {
        ErrorKind::NotFound => ToolErrorCode::NotFound,
        ErrorKind::PermissionDenied => ToolErrorCode::PermissionDenied,
        ErrorKind::NotADirectory => ToolErrorCode::NotADirectory,
        ErrorKind::IsADirectory => ToolErrorCode::NotAFile,
        _ => ToolErrorCode::IoError,
    };
    ToolError {
        code,
        message: format!("{}: {err}", path.display()),
    }
}
