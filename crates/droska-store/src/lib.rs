pub mod frontmatter;
pub mod mikado;
pub mod repo_config;
pub mod repo_lock;
pub mod rollout;
pub mod ticket;
pub mod ticket_git;
pub mod transcript;
pub mod wizard_examples;

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use droska_protocol::{ToolError, ToolErrorCode};

pub fn expand_tilde(path: &str) -> PathBuf {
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

pub fn resolve_non_empty_path(path: &str) -> Result<PathBuf, ToolError> {
    if path.trim().is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "path must not be empty".to_owned(),
        });
    }
    Ok(expand_tilde(path))
}

pub fn resolve_repo_root(root: &Path) -> PathBuf {
    ticket_git::resolve_git_root(root).unwrap_or_else(|_| root.to_path_buf())
}

pub fn map_io_error(err: std::io::Error, path: &Path) -> ToolError {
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
