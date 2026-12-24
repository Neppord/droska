use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use droska_protocol::{TicketToolCall, ToolError, ToolErrorCode};
use serde::Deserialize;

use crate::create_wizard_tool::resolve_wizards_root;
use crate::map_io_error;

/// Optional per-repository configuration file controlling visible tool names, namespaces, and review gate.
pub const DROSKA_CONFIG_FILE_NAME: &str = ".droska.yml";

/// Built-in namespaces accepted in `.droska.yml` even when a namespace has no tools registered yet.
pub const BUILTIN_NAMESPACES: &[&str] = &["rust", "python", "ticket"];

/// Default number of fast in-place Requester revisions permitted after a review gate failure.
pub const DEFAULT_MAX_GATE_REVISIONS: usize = 2;

fn default_empty_args() -> serde_json::Value {
    serde_json::json!({})
}

/// Deterministic read-only check executed after a write tool before invoking the Verifier.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewGateConfig {
    pub tool: String,
    #[serde(default = "default_empty_args")]
    pub args: serde_json::Value,
    #[serde(default)]
    pub max_revisions: Option<usize>,
}

impl ReviewGateConfig {
    pub fn resolved_max_revisions(&self) -> usize {
        self.max_revisions.unwrap_or(DEFAULT_MAX_GATE_REVISIONS)
    }

    pub fn to_ticket_tool_call(&self) -> TicketToolCall {
        TicketToolCall {
            tool: self.tool.clone(),
            args: self.args.clone(),
        }
    }
}

/// Parsed contents of `<repo_root>/.droska.yml`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DroskaRepoConfig {
    #[serde(default)]
    pub tools: Option<Vec<String>>,
    #[serde(default)]
    pub review_gate: Option<ReviewGateConfig>,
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
        return Ok(Some(DroskaRepoConfig {
            tools: None,
            review_gate: None,
        }));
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

    if let Some(gate) = &mut cfg.review_gate {
        let trimmed = gate.tool.trim();
        if !is_valid_tool_or_namespace_ident(trimmed) {
            return Err(ToolError {
                code: ToolErrorCode::InvalidInput,
                message: format!(
                    "{}: invalid tool name '{}' in `review_gate`",
                    config_path.display(),
                    gate.tool
                ),
            });
        }
        if trimmed.len() != gate.tool.len() {
            gate.tool = trimmed.to_owned();
        }
        if !gate.args.is_object() {
            return Err(ToolError {
                code: ToolErrorCode::InvalidInput,
                message: format!(
                    "{}: `review_gate.args` must be a JSON/YAML object",
                    config_path.display()
                ),
            });
        }
    }

    Ok(Some(cfg))
}
