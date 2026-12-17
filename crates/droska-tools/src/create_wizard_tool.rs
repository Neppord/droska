use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use droska_protocol::{
    CreateWizardToolArgs, CreateWizardToolOutput, ToolBackendKind, ToolError, ToolErrorCode,
};

use crate::{RustToolContext, ToolRegistry};

const RESERVED_KEYWORDS: &[&str] = &[
    "abstract", "as", "async", "await", "become", "box", "break", "const", "continue", "crate",
    "do", "dyn", "else", "enum", "extern", "false", "final", "fn", "for", "gen", "if", "impl",
    "in", "let", "lib", "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub",
    "ref", "return", "self", "static", "struct", "super", "trait", "true", "try", "type",
    "typeof", "unsafe", "unsized", "use", "virtual", "where", "while", "yield",
];

fn invalid_input(message: impl Into<String>) -> ToolError {
    ToolError {
        code: ToolErrorCode::InvalidInput,
        message: message.into(),
    }
}

fn validate_tool_name(raw_name: &str, registry: &ToolRegistry) -> Result<String, ToolError> {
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
    if RESERVED_KEYWORDS.contains(&name) {
        return Err(invalid_input(format!(
            "tool name '{name}' is a reserved Rust keyword or module name"
        )));
    }
    if registry.descriptor(name).is_some() {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("tool already registered: {name}"),
        });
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

fn validate_allowed_tools(
    raw_allowed: &[String],
    registry: &ToolRegistry,
) -> Result<Vec<String>, ToolError> {
    let mut unique = Vec::with_capacity(raw_allowed.len());
    for raw in raw_allowed {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(invalid_input("allowed_tools entries must not be empty"));
        }
        if !unique.iter().any(|existing: &String| existing == trimmed) {
            if registry.descriptor(trimmed).is_none() {
                return Err(ToolError {
                    code: ToolErrorCode::NotFound,
                    message: format!("unknown tool in allowed_tools: {trimmed}"),
                });
            }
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

fn write_json_macro_expr(out: &mut String, value: &serde_json::Value, indent: usize) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            let _ = write!(out, "{n}");
        }
        serde_json::Value::String(s) => {
            let _ = write!(out, "{s:?}");
        }
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            let child_indent = indent + 4;
            for (idx, item) in items.iter().enumerate() {
                for _ in 0..child_indent {
                    out.push(' ');
                }
                write_json_macro_expr(out, item, child_indent);
                if idx + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            let child_indent = indent + 4;
            let len = map.len();
            for (idx, (key, val)) in map.iter().enumerate() {
                for _ in 0..child_indent {
                    out.push(' ');
                }
                let _ = write!(out, "{key:?}: ");
                write_json_macro_expr(out, val, child_indent);
                if idx + 1 < len {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push('}');
        }
    }
}

fn format_json_macro_expr(value: &serde_json::Value, indent: usize) -> String {
    let mut out = String::new();
    write_json_macro_expr(&mut out, value, indent);
    out
}

fn render_wizard_tool_source(
    backend: ToolBackendKind,
    name: &str,
    description: &str,
    parameters: &serde_json::Value,
    allowed_tools: &[String],
    instructions: &str,
) -> String {
    let register_fn = match backend {
        ToolBackendKind::SingleShotWizard => "register_single_shot_wizard",
        ToolBackendKind::MultiShotWizard => "register_multi_shot_wizard",
        ToolBackendKind::Rust => {
            unreachable!(
                "render_wizard_tool_source only renders SingleShotWizard or MultiShotWizard tools"
            )
        }
    };
    let schema_expr = format_json_macro_expr(parameters, 8);
    let allowed_expr: String = allowed_tools
        .iter()
        .map(|tool| format!("{tool:?}.to_owned()"))
        .collect::<Vec<_>>()
        .join(", ");

    format!(
        "use droska_protocol::ToolError;\n\n\
         use crate::ToolRegistry;\n\n\
         pub fn register(registry: &mut ToolRegistry) -> Result<(), ToolError> {{\n\
         \x20   registry.{register_fn}(\n\
         \x20       {name:?},\n\
         \x20       {description:?},\n\
         \x20       serde_json::json!({schema_expr}),\n\
         \x20       vec![{allowed_expr}],\n\
         \x20       {instructions:?},\n\
         \x20   )\n\
         }}\n"
    )
}

fn render_wizards_mod(modules: &[String]) -> String {
    if modules.is_empty() {
        return "use droska_protocol::ToolError;\n\n\
                use crate::ToolRegistry;\n\n\
                /// Register all generated Wizard-backed tools compiled into `droska-tools`.\n\
                pub fn register_all(_registry: &mut ToolRegistry) -> Result<(), ToolError> {\n\
                \x20   Ok(())\n\
                }\n"
            .to_owned();
    }

    let mut out = String::new();
    for module in modules {
        let _ = writeln!(out, "mod {module};");
    }
    out.push('\n');
    out.push_str(
        "use droska_protocol::ToolError;\n\n\
         use crate::ToolRegistry;\n\n\
         /// Register all generated Wizard-backed tools compiled into `droska-tools`.\n\
         pub fn register_all(registry: &mut ToolRegistry) -> Result<(), ToolError> {\n",
    );
    for module in modules {
        let _ = writeln!(out, "    {module}::register(registry)?;");
    }
    out.push_str("    Ok(())\n}\n");
    out
}

fn collect_wizard_modules(wizards_dir: &Path) -> Result<Vec<String>, ToolError> {
    let entries =
        fs::read_dir(wizards_dir).map_err(|err| crate::map_io_error(err, wizards_dir))?;
    let mut modules = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| crate::map_io_error(err, wizards_dir))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|err| crate::map_io_error(err, &path))?;
        if !file_type.is_file() {
            continue;
        }
        if path.extension().and_then(|ext| ext.to_str()) != Some("rs") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if stem == "mod" {
            continue;
        }
        modules.push(stem.to_owned());
    }
    modules.sort();
    Ok(modules)
}

/// Validated, trimmed arguments ready to generate a compiled Wizard-backed tool module.
pub struct ValidatedWizardToolArgs {
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub allowed_tools: Vec<String>,
}

/// Validate the registry- and schema-level arguments for creating a Wizard-backed tool.
pub fn validate_create_wizard_tool_args(
    registry: &ToolRegistry,
    args: &CreateWizardToolArgs,
) -> Result<ValidatedWizardToolArgs, ToolError> {
    let name = validate_tool_name(&args.name, registry)?;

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
    let wizards_dir = base_dir.join("crates/droska-tools/src/wizards");
    let mod_path = wizards_dir.join("mod.rs");
    if !wizards_dir.is_dir() || !mod_path.is_file() {
        return Err(ToolError {
            code: ToolErrorCode::NotFound,
            message: format!(
                "droska source directory not found: expected {}",
                mod_path.display()
            ),
        });
    }

    let tool_path = wizards_dir.join(format!("{}.rs", validated.name));
    if tool_path.exists() {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!(
                "wizard tool source file already exists: {}",
                tool_path.display()
            ),
        });
    }

    let tool_source = render_wizard_tool_source(
        backend,
        &validated.name,
        &validated.description,
        &args.parameters,
        &validated.allowed_tools,
        &validated.instructions,
    );
    fs::write(&tool_path, tool_source).map_err(|err| crate::map_io_error(err, &tool_path))?;

    let mod_update = (|| -> Result<(), ToolError> {
        let modules = collect_wizard_modules(&wizards_dir)?;
        let mod_source = render_wizards_mod(&modules);
        fs::write(&mod_path, mod_source).map_err(|err| crate::map_io_error(err, &mod_path))
    })();

    if let Err(err) = mod_update {
        let _ = fs::remove_file(&tool_path);
        return Err(err);
    }

    Ok(CreateWizardToolOutput {
        name: validated.name,
        tool_file: tool_path.to_string_lossy().into_owned(),
        mod_file: mod_path.to_string_lossy().into_owned(),
    })
}

/// Generate a new compiled single-shot Wizard-backed tool module under `crates/droska-tools/src/wizards/`.
pub fn create_single_shot_wizard_tool(
    ctx: RustToolContext<'_>,
    args: &CreateWizardToolArgs,
) -> Result<CreateWizardToolOutput, ToolError> {
    create_generated_tool(ToolBackendKind::SingleShotWizard, ctx, args)
}

/// Generate a new compiled multi-shot Wizard-backed tool module under `crates/droska-tools/src/wizards/`.
pub fn create_multi_shot_wizard_tool(
    ctx: RustToolContext<'_>,
    args: &CreateWizardToolArgs,
) -> Result<CreateWizardToolOutput, ToolError> {
    create_generated_tool(ToolBackendKind::MultiShotWizard, ctx, args)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use droska_protocol::Role;

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_repo_with_wizards() -> PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-create-wizard-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let wizards_dir = dir.join("crates/droska-tools/src/wizards");
        fs::create_dir_all(&wizards_dir).unwrap();
        fs::write(wizards_dir.join("mod.rs"), render_wizards_mod(&[])).unwrap();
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
    fn creates_wizard_tool_files_and_maintains_sorted_mod_rs() {
        let dir = temp_repo_with_wizards();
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

        let rename_path = dir.join("crates/droska-tools/src/wizards/rename_file.rs");
        let mod_path = dir.join("crates/droska-tools/src/wizards/mod.rs");
        assert_eq!(rename_out.name, "rename_file");
        assert_eq!(rename_out.tool_file, rename_path.to_string_lossy());
        assert_eq!(rename_out.mod_file, mod_path.to_string_lossy());

        let rename_src = fs::read_to_string(&rename_path).unwrap();
        assert_eq!(
            rename_src,
            concat!(
                "use droska_protocol::ToolError;\n\n",
                "use crate::ToolRegistry;\n\n",
                "pub fn register(registry: &mut ToolRegistry) -> Result<(), ToolError> {\n",
                "    registry.register_single_shot_wizard(\n",
                "        \"rename_file\",\n",
                "        \"Rename or move a file.\",\n",
                "        serde_json::json!({\n",
                "            \"properties\": {\n",
                "                \"from\": {\n",
                "                    \"type\": \"string\"\n",
                "                },\n",
                "                \"to\": {\n",
                "                    \"type\": \"string\"\n",
                "                }\n",
                "            },\n",
                "            \"required\": [\n",
                "                \"from\",\n",
                "                \"to\"\n",
                "            ],\n",
                "            \"type\": \"object\"\n",
                "        }),\n",
                "        vec![\"bash\".to_owned()],\n",
                "        \"Move `from` to `to` using mv.\",\n",
                "    )\n",
                "}\n",
            )
        );

        let mod_after_first = fs::read_to_string(&mod_path).unwrap();
        assert_eq!(
            mod_after_first,
            concat!(
                "mod rename_file;\n\n",
                "use droska_protocol::ToolError;\n\n",
                "use crate::ToolRegistry;\n\n",
                "/// Register all generated Wizard-backed tools compiled into `droska-tools`.\n",
                "pub fn register_all(registry: &mut ToolRegistry) -> Result<(), ToolError> {\n",
                "    rename_file::register(registry)?;\n",
                "    Ok(())\n",
                "}\n",
            )
        );

        create_single_shot_wizard_tool(
            make_ctx(&reg, Some(&dir)),
            &CreateWizardToolArgs {
                name: "append_line".to_owned(),
                description: "Append a line to a file.".to_owned(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {},
                    "required": []
                }),
                allowed_tools: vec!["bash".to_owned()],
                instructions: "Append the line using printf.".to_owned(),
            },
        )
        .unwrap();

        let mod_after_second = fs::read_to_string(&mod_path).unwrap();
        assert_eq!(
            mod_after_second,
            concat!(
                "mod append_line;\n",
                "mod rename_file;\n\n",
                "use droska_protocol::ToolError;\n\n",
                "use crate::ToolRegistry;\n\n",
                "/// Register all generated Wizard-backed tools compiled into `droska-tools`.\n",
                "pub fn register_all(registry: &mut ToolRegistry) -> Result<(), ToolError> {\n",
                "    append_line::register(registry)?;\n",
                "    rename_file::register(registry)?;\n",
                "    Ok(())\n",
                "}\n",
            )
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn escapes_quotes_backslashes_newlines_and_control_chars_as_rust_literals() {
        let dir = temp_repo_with_wizards();
        let reg = ToolRegistry::with_builtin_tools(None);

        create_single_shot_wizard_tool(
            make_ctx(&reg, Some(&dir)),
            &CreateWizardToolArgs {
                name: "tricky_strings".to_owned(),
                description: "Handle \"quotes\", \\backslashes\\,\nnewlines and \x07 bell."
                    .to_owned(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "description": "Path with \"q\", \\bs\\,\nnl and \x07 ctrl."
                        }
                    },
                    "required": ["target"]
                }),
                allowed_tools: vec!["bash".to_owned()],
                instructions: "Line 1 with \"quotes\" and \\dir\\file\nLine 2 with \x07 bell."
                    .to_owned(),
            },
        )
        .unwrap();

        let src =
            fs::read_to_string(dir.join("crates/droska-tools/src/wizards/tricky_strings.rs"))
                .unwrap();
        assert!(!src.contains("\\u0007"));
        assert!(src.contains("\\u{7}"));
        assert!(src.contains("\\\"quotes\\\""));
        assert!(src.contains("\\\\backslashes\\\\"));
        assert!(src.contains("\\nnewlines"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_rejects_bad_inputs_duplicates_and_missing_source_tree() {
        let dir = temp_repo_with_wizards();
        let reg = ToolRegistry::with_builtin_tools(None);
        let valid_params = serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        });

        for bad_name in [
            "", "RenameFile", "1bad", "a-b", "../x", "mod", "type", "match", "async",
        ] {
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

        for existing in [
            "bash",
            "touch_file",
            "create_single_shot_wizard_tool",
            "create_multi_shot_wizard_tool",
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

        // Duplicate on-disk file even if not yet compiled into registry
        let existing_file = dir.join("crates/droska-tools/src/wizards/on_disk_only.rs");
        fs::write(&existing_file, "// stub\n").unwrap();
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

        // Missing droska source tree in cwd
        let empty_dir = std::env::temp_dir().join(format!(
            "droska-empty-dir-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&empty_dir);
        fs::create_dir_all(&empty_dir).unwrap();
        let missing_tree = create_single_shot_wizard_tool(
            make_ctx(&reg, Some(&empty_dir)),
            &CreateWizardToolArgs {
                name: "valid_tool".to_owned(),
                description: "desc".to_owned(),
                parameters: valid_params,
                allowed_tools: vec!["bash".to_owned()],
                instructions: "inst".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(missing_tree.code, ToolErrorCode::NotFound);

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&empty_dir);
    }

    #[test]
    fn create_multi_shot_wizard_tool_generates_register_module_and_updates_mod() {
        let dir = temp_repo_with_wizards();
        let reg = ToolRegistry::with_builtin_tools(None);

        let out = create_multi_shot_wizard_tool(
            make_ctx(&reg, Some(&dir)),
            &CreateWizardToolArgs {
                name: "add_cli_command".to_owned(),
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

        assert_eq!(out.name, "add_cli_command");
        let tool_src =
            fs::read_to_string(dir.join("crates/droska-tools/src/wizards/add_cli_command.rs"))
                .unwrap();
        assert!(tool_src.contains("registry.register_multi_shot_wizard("));
        assert!(tool_src.contains("\"list_dir\".to_owned()"));
        assert!(tool_src.contains("\"read_file\".to_owned()"));
        assert!(tool_src.contains("\"bash\".to_owned()"));

        let mod_src =
            fs::read_to_string(dir.join("crates/droska-tools/src/wizards/mod.rs")).unwrap();
        assert!(mod_src.contains("mod add_cli_command;"));
        assert!(mod_src.contains("add_cli_command::register(registry)?;"));

        let _ = fs::remove_dir_all(&dir);
    }
}
