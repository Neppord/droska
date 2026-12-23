use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use droska_protocol::{ToolError, ToolErrorCode};
use serde::Deserialize;

use crate::create_wizard_tool::resolve_wizards_root;
use crate::map_io_error;

/// Optional per-repository configuration file controlling visible tool names and namespaces.
pub const DROSKA_CONFIG_FILE_NAME: &str = ".droska.yml";

/// Built-in namespaces accepted in `.droska.yml` even when a namespace has no tools registered yet.
pub const BUILTIN_NAMESPACES: &[&str] = &["rust", "python", "sim"];

/// Parsed contents of `<repo_root>/.droska.yml`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DroskaRepoConfig {
    pub tools: Option<Vec<String>>,
}

fn is_valid_tool_or_namespace_ident(entry: &str) -> bool {
    !entry.is_empty()
        && entry
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Load and validate `<repo_root>/.droska.yml`, returning `Ok(None)` when absent.
pub fn load_repo_config(root: &Path) -> Result<Option<DroskaRepoConfig>, ToolError> {
    let config_path = resolve_wizards_root(root).join(DROSKA_CONFIG_FILE_NAME);
    let raw = match fs::read_to_string(&config_path) {
        Ok(content) => content,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(map_io_error(err, &config_path)),
    };

    if raw
        .lines()
        .all(|line| line.trim().is_empty() || line.trim_start().starts_with('#'))
    {
        return Ok(Some(DroskaRepoConfig { tools: None }));
    }

    let mut cfg: DroskaRepoConfig = serde_saphyr::from_str(&raw).map_err(|err| ToolError {
        code: ToolErrorCode::InvalidData,
        message: format!("{}: failed to parse YAML: {err}", config_path.display()),
    })?;

    if let Some(tools) = &mut cfg.tools {
        for entry in tools.iter_mut() {
            let trimmed = entry.trim();
            if !is_valid_tool_or_namespace_ident(trimmed) {
                return Err(ToolError {
                    code: ToolErrorCode::InvalidInput,
                    message: format!(
                        "{}: invalid tool or namespace name '{entry}' in `tools`",
                        config_path.display()
                    ),
                });
            }
            if trimmed.len() != entry.len() {
                *entry = trimmed.to_owned();
            }
        }
    }

    Ok(Some(cfg))
}
