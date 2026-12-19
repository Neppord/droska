use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use droska_protocol::{
    CreateWizardToolArgs, CreateWizardToolOutput, ToolBackendKind, ToolError, ToolErrorCode,
};
use serde::{Deserialize, Serialize};

use crate::{RustToolContext, ToolRegistry, map_io_error};

/// Repository directory storing Markdown + YAML frontmatter Wizard tool definitions.
pub const WIZARDS_DIR_NAME: &str = ".wizards";

/// Parsed Wizard tool definition loaded from `<repo_root>/.wizards/<name>.md`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LoadedWizardTool {
    pub name: String,
    pub backend: ToolBackendKind,
    pub description: String,
    pub allowed_tools: Vec<String>,
    pub parameters: serde_json::Value,
    pub instructions: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WizardFrontmatter {
    name: String,
    backend: ToolBackendKind,
    description: String,
    allowed_tools: Vec<String>,
    parameters: serde_json::Value,
}

/// Validated, trimmed arguments ready to persist a `.wizards/<name>.md` tool definition.
pub struct ValidatedWizardToolArgs {
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub allowed_tools: Vec<String>,
}

fn invalid_input(message: impl Into<String>) -> ToolError {
    ToolError {
        code: ToolErrorCode::InvalidInput,
        message: message.into(),
    }
}

fn invalid_data(file_path: &Path, message: impl std::fmt::Display) -> ToolError {
    ToolError {
        code: ToolErrorCode::InvalidData,
        message: format!("{}: {message}", file_path.display()),
    }
}

pub(crate) fn resolve_wizards_root(root: &Path) -> PathBuf {
    crate::sim::resolve_git_root(root).unwrap_or_else(|_| root.to_path_buf())
}

fn validate_wizard_name_syntax(raw_name: &str) -> Result<String, ToolError> {
    let name = raw_name.trim();
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || !bytes[0].is_ascii_lowercase()
        || !bytes[1..]
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
    {
        return Err(invalid_input(format!(
            "tool name '{name}' must be a non-empty ASCII snake_case identifier (starting with a-z)"
        )));
    }
    Ok(name.to_owned())
}

fn validate_parameters_schema(parameters: &serde_json::Value) -> Result<(), ToolError> {
    let obj = parameters
        .as_object()
        .ok_or_else(|| invalid_input("parameters must be a JSON object"))?;

    if obj.get("type").and_then(|v| v.as_str()) != Some("object") {
        return Err(invalid_input(
            "parameters schema must have \"type\": \"object\"",
        ));
    }

    let props = match obj.get("properties") {
        None => None,
        Some(val) => {
            let map = val
                .as_object()
                .ok_or_else(|| invalid_input("parameters.properties must be a JSON object"))?;
            for (prop_name, prop_schema) in map {
                if !prop_schema.is_object() {
                    return Err(invalid_input(format!(
                        "parameters.properties['{prop_name}'] must be a JSON object"
                    )));
                }
            }
            Some(map)
        }
    };

    if let Some(req_val) = obj.get("required") {
        let arr = req_val
            .as_array()
            .ok_or_else(|| invalid_input("parameters.required must be a JSON array"))?;
        for item in arr {
            let key = item
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    invalid_input("parameters.required entries must be non-empty strings")
                })?;
            let has_prop = props.is_some_and(|map| map.contains_key(key));
            if !has_prop {
                return Err(invalid_input(format!(
                    "parameters.required entry '{key}' does not exist in parameters.properties"
                )));
            }
        }
    }

    Ok(())
}

fn dedup_allowed_tools(raw_allowed: &[String]) -> Result<Vec<String>, ToolError> {
    let mut unique = Vec::with_capacity(raw_allowed.len());
    for raw in raw_allowed {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(invalid_input("allowed_tools entries must not be empty"));
        }
        if !unique.iter().any(|existing: &String| existing == trimmed) {
            unique.push(trimmed.to_owned());
        }
    }
    if unique.is_empty() {
        return Err(invalid_input(
            "allowed_tools must specify at least one existing tool",
        ));
    }
    Ok(unique)
}

fn validate_allowed_tools(
    raw_allowed: &[String],
    registry: &ToolRegistry,
) -> Result<Vec<String>, ToolError> {
    let unique = dedup_allowed_tools(raw_allowed)?;
    for tool in &unique {
        if registry.descriptor(tool).is_none() {
            return Err(ToolError {
                code: ToolErrorCode::NotFound,
                message: format!("unknown tool in allowed_tools: {tool}"),
            });
        }
    }
    Ok(unique)
}

/// Validate the registry- and schema-level arguments for creating a Wizard-backed tool.
pub fn validate_create_wizard_tool_args(
    registry: &ToolRegistry,
    args: &CreateWizardToolArgs,
) -> Result<ValidatedWizardToolArgs, ToolError> {
    let name = validate_wizard_name_syntax(&args.name)?;
    if registry.descriptor(&name).is_some() {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("tool already registered: {name}"),
        });
    }

    let description = args.description.trim();
    if description.is_empty() {
        return Err(invalid_input("description must not be empty"));
    }

    let instructions = args.instructions.trim();
    if instructions.is_empty() {
        return Err(invalid_input("instructions must not be empty"));
    }

    validate_parameters_schema(&args.parameters)?;
    let allowed_tools = validate_allowed_tools(&args.allowed_tools, registry)?;

    Ok(ValidatedWizardToolArgs {
        name,
        description: description.to_owned(),
        instructions: instructions.to_owned(),
        allowed_tools,
    })
}

fn render_wizard_markdown(wizard: &LoadedWizardTool) -> Result<String, ToolError> {
    let frontmatter = WizardFrontmatter {
        name: wizard.name.clone(),
        backend: wizard.backend,
        description: wizard.description.clone(),
        allowed_tools: wizard.allowed_tools.clone(),
        parameters: wizard.parameters.clone(),
    };
    let raw_yaml = serde_saphyr::to_string(&frontmatter).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to serialize wizard frontmatter: {err}"),
    })?;

    let mut yaml = raw_yaml.trim_end_matches(['\r', '\n']);
    if let Some(rest) = yaml
        .strip_prefix("---\r\n")
        .or_else(|| yaml.strip_prefix("---\n"))
    {
        yaml = rest;
    }
    if let Some(rest) = yaml
        .strip_suffix("\r\n...")
        .or_else(|| yaml.strip_suffix("\n..."))
    {
        yaml = rest;
    }
    let yaml = yaml.trim_end_matches(['\r', '\n']);

    Ok(format!(
        "---\n{yaml}\n---\n\n{}\n",
        wizard.instructions.trim()
    ))
}

fn parse_wizard_markdown(
    expected_name: &str,
    file_path: &Path,
    raw: &str,
) -> Result<LoadedWizardTool, ToolError> {
    let lines: Vec<&str> = raw
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();

    if lines.first().copied() != Some("---") {
        return Err(invalid_data(
            file_path,
            "missing opening YAML frontmatter '---'",
        ));
    }

    let Some(end_rel) = lines[1..].iter().position(|&line| line == "---") else {
        return Err(invalid_data(
            file_path,
            "missing closing YAML frontmatter '---'",
        ));
    };
    let close_idx = 1 + end_rel;
    let yaml_str = lines[1..close_idx].join("\n");

    let frontmatter: WizardFrontmatter =
        serde_saphyr::from_str(&yaml_str).map_err(|err| invalid_data(file_path, err))?;

    if frontmatter.name != expected_name {
        return Err(invalid_data(
            file_path,
            format!(
                "frontmatter name {:?} does not match filename name {:?}",
                frontmatter.name, expected_name
            ),
        ));
    }

    let name = validate_wizard_name_syntax(&frontmatter.name)
        .map_err(|err| invalid_data(file_path, err.message))?;

    if !matches!(
        frontmatter.backend,
        ToolBackendKind::SingleShotWizard | ToolBackendKind::MultiShotWizard
    ) {
        return Err(invalid_data(
            file_path,
            format!("invalid wizard backend {:?}", frontmatter.backend),
        ));
    }

    let description = frontmatter.description.trim();
    if description.is_empty() {
        return Err(invalid_data(file_path, "description must not be empty"));
    }

    validate_parameters_schema(&frontmatter.parameters)
        .map_err(|err| invalid_data(file_path, err.message))?;
    let allowed_tools = dedup_allowed_tools(&frontmatter.allowed_tools)
        .map_err(|err| invalid_data(file_path, err.message))?;

    let body = lines[close_idx + 1..].join("\n");
    let instructions = body.trim();
    if instructions.is_empty() {
        return Err(invalid_data(
            file_path,
            "markdown body instructions must not be empty",
        ));
    }

    Ok(LoadedWizardTool {
        name,
        backend: frontmatter.backend,
        description: description.to_owned(),
        allowed_tools,
        parameters: frontmatter.parameters,
        instructions: instructions.to_owned(),
    })
}

const MAX_WIZARD_MD_BYTES: u64 = 256 * 1024;

pub(crate) fn load_wizard_tools_from_dir(
    wizards_dir: &Path,
) -> Result<Vec<LoadedWizardTool>, ToolError> {
    if !wizards_dir.exists() {
        return Ok(Vec::new());
    }

    let entries = fs::read_dir(wizards_dir).map_err(|err| map_io_error(err, wizards_dir))?;
    let mut wizards = Vec::new();

    for entry in entries {
        let entry = entry.map_err(|err| map_io_error(err, wizards_dir))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let Some(expected_name) = name.strip_suffix(".md") else {
            continue;
        };
        let ft = entry.file_type().map_err(|err| map_io_error(err, &entry.path()))?;
        if ft.is_symlink() || !ft.is_file() {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|err| map_io_error(err, &path))?;
        if !meta.is_file() {
            continue;
        }
        if meta.len() > MAX_WIZARD_MD_BYTES {
            return Err(invalid_data(
                &path,
                format!(
                    "wizard definition exceeds max size ({} bytes > {MAX_WIZARD_MD_BYTES})",
                    meta.len()
                ),
            ));
        }
        let raw = fs::read_to_string(&path).map_err(|err| map_io_error(err, &path))?;
        wizards.push(parse_wizard_markdown(expected_name, &path, &raw)?);
    }

    wizards.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(wizards)
}

fn create_generated_tool(
    backend: ToolBackendKind,
    ctx: RustToolContext<'_>,
    args: &CreateWizardToolArgs,
) -> Result<CreateWizardToolOutput, ToolError> {
    let validated = validate_create_wizard_tool_args(ctx.registry, args)?;

    let base_dir = match ctx.cwd {
        Some(cwd) => cwd.to_path_buf(),
        None => std::env::current_dir().map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to resolve current directory: {err}"),
        })?,
    };
    let repo_root = resolve_wizards_root(&base_dir);
    let wizards_dir = repo_root.join(WIZARDS_DIR_NAME);
    let tool_path = wizards_dir.join(format!("{}.md", validated.name));

    fs::create_dir_all(&wizards_dir).map_err(|err| map_io_error(err, &wizards_dir))?;
    let loaded = LoadedWizardTool {
        name: validated.name.clone(),
        backend,
        description: validated.description,
        allowed_tools: validated.allowed_tools,
        parameters: args.parameters.clone(),
        instructions: validated.instructions,
    };
    let rendered = render_wizard_markdown(&loaded)?;
    let mut file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tool_path)
    {
        Ok(f) => f,
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            return Err(ToolError {
                code: ToolErrorCode::Conflict,
                message: format!(
                    "wizard tool definition file already exists: {}",
                    tool_path.display()
                ),
            });
        }
        Err(err) => return Err(map_io_error(err, &tool_path)),
    };
    if let Err(err) = file
        .write_all(rendered.as_bytes())
        .and_then(|()| file.sync_all())
    {
        drop(file);
        let _ = fs::remove_file(&tool_path);
        return Err(map_io_error(err, &tool_path));
    }
    drop(file);

    if let Err(err) = ctx.registry.reload_wizards(&repo_root) {
        let _ = fs::remove_file(&tool_path);
        return Err(err);
    }

    Ok(CreateWizardToolOutput {
        name: validated.name,
        tool_file: tool_path.to_string_lossy().into_owned(),
    })
}

/// Create a new single-shot Wizard-backed tool definition under `.wizards/<name>.md` and reload the registry.
pub fn create_single_shot_wizard_tool(
    ctx: RustToolContext<'_>,
    args: &CreateWizardToolArgs,
) -> Result<CreateWizardToolOutput, ToolError> {
    create_generated_tool(ToolBackendKind::SingleShotWizard, ctx, args)
}

/// Create a new multi-shot Wizard-backed tool definition under `.wizards/<name>.md` and reload the registry.
pub fn create_multi_shot_wizard_tool(
    ctx: RustToolContext<'_>,
    args: &CreateWizardToolArgs,
) -> Result<CreateWizardToolOutput, ToolError> {
    create_generated_tool(ToolBackendKind::MultiShotWizard, ctx, args)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use droska_protocol::{Role, ToolTag};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_repo(prefix: &str) -> PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-create-wizard-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Wizard Test"],
            vec!["config", "user.email", "wizard-test@droska.local"],
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&dir)
                    .args(git_args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        dir
    }

    fn make_ctx<'a>(registry: &'a ToolRegistry, cwd: Option<&'a Path>) -> RustToolContext<'a> {
        RustToolContext {
            role: Role::Human,
            cwd,
            registry,
        }
    }

    #[test]
    fn creates_single_shot_markdown_wizard_files_and_auto_reloads_registry() {
        let dir = temp_repo("single-md");
        let reg = ToolRegistry::with_builtin_tools(None);

        let rename_out = create_single_shot_wizard_tool(
            make_ctx(&reg, Some(&dir)),
            &CreateWizardToolArgs {
                name: "rename_file".to_owned(),
                description: "Rename or move a file.".to_owned(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "from": { "type": "string" },
                        "to": { "type": "string" }
                    },
                    "required": ["from", "to"]
                }),
                allowed_tools: vec!["bash".to_owned(), "bash".to_owned()],
                instructions: "Move `from` to `to` using mv.".to_owned(),
            },
        )
        .unwrap();

        let rename_path = dir.join(".wizards/rename_file.md");
        assert_eq!(rename_out.name, "rename_file");
        assert_eq!(rename_out.tool_file, rename_path.to_string_lossy());
        assert!(rename_path.is_file());

        let raw = fs::read_to_string(&rename_path).unwrap();
        let parsed = parse_wizard_markdown("rename_file", &rename_path, &raw).unwrap();
        assert_eq!(parsed.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(parsed.allowed_tools, vec!["bash"]);
        assert_eq!(parsed.instructions, "Move `from` to `to` using mv.");

        let desc = reg
            .descriptor("rename_file")
            .expect("create_single_shot_wizard_tool must auto-reload into registry");
        assert_eq!(desc.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(desc.requires_sim_ticket);
        assert_eq!(
            reg.wizard_spec("rename_file").unwrap().instructions,
            "Move `from` to `to` using mv."
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn roundtrips_tricky_strings_horizontal_rules_and_nullable_schema_types() {
        let dir = temp_repo("tricky-md");
        let reg = ToolRegistry::with_builtin_tools(None);

        let instructions = "\
Line 1 with \"quotes\" and \\dir\\file
---
Line 2 with \x07 bell and `backticks`."
            .to_owned();
        let params = serde_json::json!({
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Path with \"q\", \\bs\\,\nnl and \x07 ctrl."
                },
                "max_lines": {
                    "type": ["integer", "null"],
                    "minimum": 1
                },
                "dry_run": {
                    "type": "boolean"
                }
            },
            "required": ["target"]
        });

        create_single_shot_wizard_tool(
            make_ctx(&reg, Some(&dir)),
            &CreateWizardToolArgs {
                name: "tricky_strings".to_owned(),
                description: "Handle \"quotes\", \\backslashes\\,\nnewlines and \x07 bell."
                    .to_owned(),
                parameters: params.clone(),
                allowed_tools: vec!["bash".to_owned()],
                instructions: instructions.clone(),
            },
        )
        .unwrap();

        let md_path = dir.join(".wizards/tricky_strings.md");
        let raw = fs::read_to_string(&md_path).unwrap();
        let parsed = parse_wizard_markdown("tricky_strings", &md_path, &raw).unwrap();
        assert_eq!(parsed.parameters, params);
        assert_eq!(parsed.instructions, instructions);
        assert_eq!(
            parsed.description,
            "Handle \"quotes\", \\backslashes\\,\nnewlines and \x07 bell."
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_rejects_bad_inputs_duplicates_and_corrupt_markdown() {
        let dir = temp_repo("validate");
        let reg = ToolRegistry::with_builtin_tools(None);
        let valid_params = serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        });

        for bad_name in ["", "RenameFile", "1bad", "a-b", "../x"] {
            let err = create_single_shot_wizard_tool(
                make_ctx(&reg, Some(&dir)),
                &CreateWizardToolArgs {
                    name: bad_name.to_owned(),
                    description: "desc".to_owned(),
                    parameters: valid_params.clone(),
                    allowed_tools: vec!["bash".to_owned()],
                    instructions: "inst".to_owned(),
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ToolErrorCode::InvalidInput, "name={bad_name:?}");
        }

        // Names like `mod` or `type` are valid ASCII snake_case now that no Rust modules are generated.
        create_single_shot_wizard_tool(
            make_ctx(&reg, Some(&dir)),
            &CreateWizardToolArgs {
                name: "type".to_owned(),
                description: "Keyword-named tool works in Markdown".to_owned(),
                parameters: valid_params.clone(),
                allowed_tools: vec!["bash".to_owned()],
                instructions: "Run echo ok.".to_owned(),
            },
        )
        .unwrap();
        assert!(reg.descriptor("type").is_some());

        for existing in [
            "bash",
            "touch_file",
            "create_single_shot_wizard_tool",
            "create_multi_shot_wizard_tool",
            "type",
        ] {
            let err = create_single_shot_wizard_tool(
                make_ctx(&reg, Some(&dir)),
                &CreateWizardToolArgs {
                    name: existing.to_owned(),
                    description: "desc".to_owned(),
                    parameters: valid_params.clone(),
                    allowed_tools: vec!["bash".to_owned()],
                    instructions: "inst".to_owned(),
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ToolErrorCode::Conflict, "name={existing:?}");
        }

        // Duplicate on-disk file even if not yet loaded into registry
        let wizards_dir = dir.join(".wizards");
        fs::create_dir_all(&wizards_dir).unwrap();
        fs::write(wizards_dir.join("on_disk_only.md"), "---\nname: on_disk_only\n---\n\nhi\n")
            .unwrap();
        let dup_disk = create_single_shot_wizard_tool(
            make_ctx(&reg, Some(&dir)),
            &CreateWizardToolArgs {
                name: "on_disk_only".to_owned(),
                description: "desc".to_owned(),
                parameters: valid_params.clone(),
                allowed_tools: vec!["bash".to_owned()],
                instructions: "inst".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(dup_disk.code, ToolErrorCode::Conflict);
        let _ = fs::remove_file(wizards_dir.join("on_disk_only.md"));

        // Empty description / instructions
        for (desc, inst) in [("   ", "ok"), ("ok", " \n ")] {
            let err = create_single_shot_wizard_tool(
                make_ctx(&reg, Some(&dir)),
                &CreateWizardToolArgs {
                    name: "valid_tool".to_owned(),
                    description: desc.to_owned(),
                    parameters: valid_params.clone(),
                    allowed_tools: vec!["bash".to_owned()],
                    instructions: inst.to_owned(),
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ToolErrorCode::InvalidInput);
        }

        // Invalid parameters schemas
        for bad_params in [
            serde_json::json!("string"),
            serde_json::json!({ "properties": {} }),
            serde_json::json!({ "type": "object", "properties": [] }),
            serde_json::json!({ "type": "object", "properties": { "a": "string" } }),
            serde_json::json!({ "type": "object", "required": ["missing"] }),
            serde_json::json!({ "type": "object", "properties": { "a": {} }, "required": ["missing"] }),
        ] {
            let err = create_single_shot_wizard_tool(
                make_ctx(&reg, Some(&dir)),
                &CreateWizardToolArgs {
                    name: "valid_tool".to_owned(),
                    description: "desc".to_owned(),
                    parameters: bad_params,
                    allowed_tools: vec!["bash".to_owned()],
                    instructions: "inst".to_owned(),
                },
            )
            .unwrap_err();
            assert_eq!(err.code, ToolErrorCode::InvalidInput);
        }

        // Invalid / unknown allowed_tools
        for (bad_allowed, expected_code) in [
            (vec![], ToolErrorCode::InvalidInput),
            (vec!["  ".to_owned()], ToolErrorCode::InvalidInput),
            (vec!["does_not_exist".to_owned()], ToolErrorCode::NotFound),
        ] {
            let err = create_single_shot_wizard_tool(
                make_ctx(&reg, Some(&dir)),
                &CreateWizardToolArgs {
                    name: "valid_tool".to_owned(),
                    description: "desc".to_owned(),
                    parameters: valid_params.clone(),
                    allowed_tools: bad_allowed,
                    instructions: "inst".to_owned(),
                },
            )
            .unwrap_err();
            assert_eq!(err.code, expected_code);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn create_multi_shot_wizard_writes_markdown_and_reloads_without_touching_other_registries() {
        let dir = temp_repo("multi-md");
        let reg = ToolRegistry::with_builtin_tools(None);
        let unrelated = ToolRegistry::with_builtin_tools(None);

        let out = create_multi_shot_wizard_tool(
            make_ctx(&reg, Some(&dir)),
            &CreateWizardToolArgs {
                name: "example_cli_wizard".to_owned(),
                description: "Inspect droska CLI and add a subcommand or option.".to_owned(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" }
                    },
                    "required": ["command"]
                }),
                allowed_tools: vec![
                    "list_dir".to_owned(),
                    "read_file".to_owned(),
                    "grep".to_owned(),
                    "bash".to_owned(),
                ],
                instructions: "Read crates/droska-server/src/bin/droska.rs first, then update CLI parsing and tests via bash.".to_owned(),
            },
        )
        .unwrap();

        let md_path = dir.join(".wizards/example_cli_wizard.md");
        assert_eq!(out.name, "example_cli_wizard");
        assert_eq!(out.tool_file, md_path.to_string_lossy());
        assert!(md_path.is_file());

        let desc = reg
            .descriptor("example_cli_wizard")
            .expect("create_multi_shot_wizard_tool must auto-reload into calling registry");
        assert_eq!(desc.backend, ToolBackendKind::MultiShotWizard);
        assert_eq!(
            desc.allowed_tools,
            vec!["list_dir", "read_file", "grep", "bash"]
        );
        assert!(desc.requires_sim_ticket);
        assert!(
            unrelated.descriptor("example_cli_wizard").is_none(),
            "built-in registry without repo reload must remain isolated"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
