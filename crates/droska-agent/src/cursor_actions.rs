use std::collections::BTreeSet;
use std::path::Path;

use droska_infer_proto::tokenizer::ChatMessage;
use droska_protocol::{Role, ToolDescriptor};
use droska_tools::ToolRegistry;
use droska_ui_proto::{
    CursorActionMissingParam, CursorInterviewJobState, CursorToolSuggestion,
};
use serde_json::{Map, Value, json};

use crate::backend::{BackendProvider, ChatBackend, ToolResultMessage, tool_descriptor_to_schema};
use crate::chat::ChatProgressEvent;
use crate::error::AgentError;

const MAX_INTERVIEW_TOOL_STEPS: usize = 4;
const READY_TOOL_NAME: &str = "ready_to_run_tool";

/// Result of analyzing the user's cursor position for applicable language tools.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CursorActionsOutcome {
    pub language: Option<String>,
    pub symbol: Option<String>,
    pub suggestions: Vec<CursorToolSuggestion>,
}

/// Result of one turn inside a missing-parameter interview session.
#[derive(Debug, Clone, PartialEq)]
pub struct InterviewTurnResult {
    pub state: CursorInterviewJobState,
    pub assistant_message: String,
    pub prepared_args: Option<Value>,
    pub invocation_preview: Option<String>,
    pub remaining_missing_params: Vec<CursorActionMissingParam>,
    pub history_delta: Vec<ChatMessage>,
}

/// Map a file path to its language label and matching registered tool namespace(s).
pub fn detect_language_namespaces(file_path: &str) -> Option<(&'static str, &'static [&'static str])> {
    let filename = file_path.rsplit(['/', '\\']).next().unwrap_or(file_path);
    let lower = filename.to_ascii_lowercase();
    match lower.as_str() {
        "makefile" | "gnumakefile" => return Some(("shell", &["shell", "bash"])),
        "dockerfile" => return Some(("dockerfile", &["dockerfile", "docker"])),
        _ => {}
    }
    if lower.ends_with(".dockerfile") {
        return Some(("dockerfile", &["dockerfile", "docker"]));
    }
    if lower.ends_with(".mk") {
        return Some(("shell", &["shell", "bash"]));
    }
    let (_, ext) = lower.rsplit_once('.')?;
    match ext {
        "rs" => Some(("rust", &["rust"])),
        "py" | "pyi" => Some(("python", &["python"])),
        "ts" | "tsx" | "mts" | "cts" => Some(("typescript", &["typescript", "ts", "js"])),
        "js" | "jsx" | "mjs" | "cjs" => Some(("javascript", &["javascript", "js"])),
        "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "glsl" | "vert" | "frag" | "comp" => {
            Some(("c", &["c", "cpp"]))
        }
        "sh" | "bash" | "zsh" => Some(("shell", &["shell", "bash"])),
        "sql" => Some(("sql", &["sql"])),
        "html" | "htm" => Some(("html", &["html"])),
        "css" => Some(("css", &["css"])),
        "toml" => Some(("toml", &["toml"])),
        "yaml" | "yml" => Some(("yaml", &["yaml"])),
        "json" => Some(("json", &["json"])),
        "md" | "markdown" => Some(("markdown", &["markdown"])),
        _ => None,
    }
}

/// Return all registered human-accessible tools whose namespace matches `file_path`'s language.
pub fn candidate_tools_for_file(
    registry: &ToolRegistry,
    file_path: &str,
) -> (Option<&'static str>, Vec<ToolDescriptor>) {
    let Some((lang, namespaces)) = detect_language_namespaces(file_path) else {
        return (None, Vec::new());
    };
    let tools = registry
        .descriptors_for_role(Role::Human)
        .into_iter()
        .filter(|desc| {
            desc.namespace
                .as_deref()
                .is_some_and(|ns| namespaces.contains(&ns))
        })
        .collect();
    (Some(lang), tools)
}

fn utf16_col_to_byte_index(line_str: &str, col_1based: usize) -> usize {
    let target = col_1based.saturating_sub(1);
    let mut utf16 = 0usize;
    for (byte_idx, ch) in line_str.char_indices() {
        if utf16 >= target {
            return byte_idx;
        }
        utf16 += ch.len_utf16();
    }
    line_str.len()
}

fn is_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

/// Extract the ASCII identifier at 1-based `(line, utf16_col)` (or immediately left of the cursor).
pub fn extract_symbol_at(content: &str, line: usize, col: usize) -> Option<String> {
    if line == 0 {
        return None;
    }
    let line_str = content.split('\n').nth(line - 1)?;
    let byte_pos = utf16_col_to_byte_index(line_str, col);

    let anchor_byte = if let Some(ch) = line_str[byte_pos..].chars().next()
        && is_ident_char(ch)
    {
        byte_pos
    } else if let Some((prev_idx, prev_ch)) = line_str[..byte_pos].char_indices().next_back()
        && is_ident_char(prev_ch)
    {
        prev_idx
    } else {
        return None;
    };

    let mut start = anchor_byte;
    for (idx, ch) in line_str[..anchor_byte].char_indices().rev() {
        if is_ident_char(ch) {
            start = idx;
        } else {
            break;
        }
    }
    let mut end = anchor_byte;
    for (rel, ch) in line_str[anchor_byte..].char_indices() {
        if is_ident_char(ch) {
            end = anchor_byte + rel + ch.len_utf8();
        } else {
            break;
        }
    }
    let ident = &line_str[start..end];
    if ident.is_empty() || !ident.chars().any(|c| c.is_ascii_alphabetic() || c == '_') {
        return None;
    }
    Some(ident.to_owned())
}

/// Build a compact numbered code window around 1-based `(line, col)` with a caret indicator.
pub fn build_cursor_code_window(
    content: &str,
    line: usize,
    col: usize,
    sel_end: Option<(usize, usize)>,
) -> String {
    let lines: Vec<&str> = content.split('\n').collect();
    if lines.is_empty() {
        return String::new();
    }
    let target = line.clamp(1, lines.len());
    let mut out = String::new();

    if target > 35 {
        let head_end = 15.min(lines.len());
        for (idx, l) in lines.iter().enumerate().take(head_end) {
            out.push_str(&format!("    {:>4} | {l}\n", idx + 1));
        }
        out.push_str("    ...  |\n");
    }

    let win_start = if target > 35 {
        target.saturating_sub(20).max(16)
    } else {
        target.saturating_sub(20).max(1)
    };
    let win_end = (target + 20).min(lines.len());

    for line_no in win_start..=win_end {
        let text = lines[line_no - 1];
        if line_no == target {
            out.push_str(&format!(">>> {line_no:>4} | {text}\n"));
            let caret_col = col.saturating_sub(1).min(text.encode_utf16().count());
            let prefix_pad = " ".repeat(11 + caret_col);
            if let Some((end_line, end_col)) = sel_end
                && (end_line != line || end_col != col)
            {
                out.push_str(&format!(
                    "{prefix_pad}^ cursor (selection ends at Ln {end_line}, Col {end_col})\n"
                ));
            } else {
                out.push_str(&format!("{prefix_pad}^ cursor\n"));
            }
        } else {
            out.push_str(&format!("    {line_no:>4} | {text}\n"));
        }
    }
    out
}

/// Walk up from `file_path`'s parent directory to `root` and parse `[package] name = "..."` from `Cargo.toml`.
pub fn find_nearest_cargo_package(root: &Path, file_path: &str) -> Option<String> {
    let abs_file = {
        let p = Path::new(file_path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            root.join(p)
        }
    };
    let canon_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let mut cur = abs_file.parent()?.to_path_buf();
    if let Ok(canon_cur) = std::fs::canonicalize(&cur) {
        cur = canon_cur;
    }

    loop {
        if !cur.starts_with(&canon_root) && !cur.starts_with(root) {
            return None;
        }
        let manifest = cur.join("Cargo.toml");
        if manifest.is_file()
            && let Ok(raw) = std::fs::read_to_string(&manifest)
            && let Some(name) = parse_cargo_package_name(&raw)
        {
            return Some(name);
        }
        if cur == canon_root || cur == root {
            return None;
        }
        cur = cur.parent()?.to_path_buf();
    }
}

fn parse_cargo_package_name(toml_src: &str) -> Option<String> {
    let mut in_package = false;
    for raw_line in toml_src.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_package = line == "[package]";
            continue;
        }
        if in_package
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == "name"
        {
            let val = v.split('#').next().unwrap_or("").trim();
            if let Some(stripped) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                return (!stripped.is_empty()).then(|| stripped.to_owned());
            }
            if let Some(stripped) = val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
                return (!stripped.is_empty()).then(|| stripped.to_owned());
            }
        }
    }
    None
}

/// Return true if `val` is a `<placeholder>` string marker awaiting user input.
pub fn is_placeholder_value(val: &Value) -> bool {
    val.as_str().map(str::trim).is_some_and(|s| {
        s.len() >= 3 && s.starts_with('<') && s.ends_with('>') && !s.contains('\n')
    })
}

fn normalize_placeholder(param_name: &str, raw: Option<&str>) -> String {
    if let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) {
        if s.starts_with('<') && s.ends_with('>') && s.len() >= 3 {
            return s.to_owned();
        }
        return format!("<{s}>");
    }
    format!("<{param_name}>")
}

/// Format a tool invocation preview with required parameters first and `<placeholder>` values unquoted.
pub fn format_invocation_preview(tool: &str, args: &Value, schema: &Value) -> String {
    let Some(obj) = args.as_object() else {
        return format!("{tool}()");
    };
    let mut ordered_keys: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    if let Some(req) = schema.get("required").and_then(Value::as_array) {
        for item in req {
            if let Some(k) = item.as_str()
                && obj.contains_key(k)
                && seen.insert(k.to_owned())
            {
                ordered_keys.push(k.to_owned());
            }
        }
    }
    let mut rest: Vec<String> = obj
        .keys()
        .filter(|k| !seen.contains(*k))
        .cloned()
        .collect();
    rest.sort();
    ordered_keys.extend(rest);

    let parts: Vec<String> = ordered_keys
        .into_iter()
        .map(|k| {
            let v = &obj[&k];
            let rendered = if is_placeholder_value(v) {
                v.as_str().unwrap_or("").trim().to_owned()
            } else {
                serde_json::to_string(v).unwrap_or_else(|_| v.to_string())
            };
            format!("{k}={rendered}")
        })
        .collect();
    format!("{tool}({})", parts.join(", "))
}

/// Extract a JSON object from raw text, fenced code blocks, or balanced braces inside prose.
pub fn extract_json_object(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && val.is_object()
    {
        return Some(val);
    }

    let mut search = trimmed;
    while let Some(fence_start) = search.find("```") {
        let after_fence = &search[fence_start + 3..];
        let body_start = after_fence.find('\n').map(|i| i + 1).unwrap_or(0);
        let body_rest = &after_fence[body_start..];
        let Some(fence_end) = body_rest.find("```") else {
            break;
        };
        let candidate = body_rest[..fence_end].trim();
        if let Ok(val) = serde_json::from_str::<Value>(candidate)
            && val.is_object()
        {
            return Some(val);
        }
        search = &body_rest[fence_end + 3..];
    }

    let bytes = trimmed.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'{' {
            let mut depth = 0usize;
            let mut in_str = false;
            let mut escaped = false;
            for (end_idx, &b) in bytes[idx..].iter().enumerate() {
                if in_str {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else if b == b'"' {
                    in_str = true;
                } else if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        let slice = &trimmed[idx..=idx + end_idx];
                        if let Ok(val) = serde_json::from_str::<Value>(slice)
                            && val.is_object()
                        {
                            return Some(val);
                        }
                        break;
                    }
                }
            }
        }
        idx += 1;
    }
    None
}

fn display_rel_path(raw_path: &str, root: &Path) -> String {
    let p = Path::new(raw_path);
    if let Ok(rel) = p.strip_prefix(root) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    if let Ok(canon_root) = std::fs::canonicalize(root)
        && let Ok(rel) = p.strip_prefix(&canon_root)
    {
        return rel.to_string_lossy().replace('\\', "/");
    }
    raw_path.replace('\\', "/")
}

#[allow(clippy::too_many_arguments)]
fn build_suggestions_prompts(
    root: &Path,
    file_path: &str,
    language: &str,
    line: usize,
    col: usize,
    sel_end: Option<(usize, usize)>,
    symbol: Option<&str>,
    cargo_package: Option<&str>,
    code_window: &str,
    candidates: &[ToolDescriptor],
) -> (String, String) {
    let tool_specs: Vec<Value> = candidates
        .iter()
        .map(|d| {
            json!({
                "name": d.name,
                "mode": if d.is_write() { "write" } else { "read_only" },
                "description": d.description,
                "parameters": d.parameters,
            })
        })
        .collect();
    let specs_json = serde_json::to_string_pretty(&tool_specs).unwrap_or_else(|_| "[]".to_owned());

    let system = "\
You are Droska's cursor-action analyzer. \
Given a file, cursor position, surrounding code window, and candidate tools for that file's language, \
return ONLY valid JSON of the form:\n\
{\"suggestions\":[{\"tool\":\"...\",\"label\":\"...\",\"rationale\":\"...\",\"args\":{...},\"missing_params\":[{\"name\":\"...\",\"placeholder\":\"<...>\",\"description\":\"...\",\"prompt\":\"...\"}]}]}\n\
Rules:\n\
- ONLY suggest tools listed in the candidate tools below.\n\
- ONLY suggest a tool if it is genuinely valid and useful at this exact cursor position. \
For example, do NOT suggest symbol tools like `rust__find_references`, `rust__rename_symbol`, or `python__rename_identifier` on whitespace, keywords, punctuation, comments, or string literals — only on real identifiers/symbols.\n\
- Pre-fill every argument determinable from context (root, file, line, col, path, package, etc.). Use workspace-relative file paths when possible.\n\
- For any required argument the user must supply (e.g. `new_name` in `rust__rename_symbol` or `python__rename_identifier`), set its value in `args` to \"<param_name>\" and list it in `missing_params` with a clear question in `prompt`.\n\
- If no tool makes sense at this cursor position, return {\"suggestions\":[]}.\n\
- Do NOT wrap prose around the JSON.";

    let rel_file = display_rel_path(file_path, root);
    let sel_text = match sel_end {
        Some((el, ec)) if el != line || ec != col => format!(" (selection ends Ln {el}, Col {ec})"),
        _ => String::new(),
    };
    let symbol_line = symbol
        .map(|s| format!("Symbol under cursor: `{s}`\n"))
        .unwrap_or_else(|| "Symbol under cursor: (none)\n".to_owned());
    let pkg_line = cargo_package
        .map(|p| format!("Nearest Cargo package: `{p}`\n"))
        .unwrap_or_default();

    let user = format!(
        "Workspace root: {}\n\
         File: {rel_file}\n\
         Language: {language}\n\
         Cursor: Ln {line}, Col {col}{sel_text}\n\
         {symbol_line}{pkg_line}\n\
         Code context:\n```\n{code_window}```\n\n\
         Candidate tools:\n{specs_json}",
        root.display()
    );
    (system.to_owned(), user)
}

fn canonical_args_key(args: &Value) -> String {
    match args {
        Value::Object(map) => {
            let mut sorted = std::collections::BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.as_str(), v);
            }
            serde_json::to_string(&sorted).unwrap_or_default()
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn normalize_and_validate_suggestions(
    raw: &Value,
    candidates: &[ToolDescriptor],
) -> Vec<CursorToolSuggestion> {
    let Some(items) = raw.get("suggestions").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();

    for item in items {
        let Some(tool_name) = item.get("tool").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        let Some(desc) = candidates.iter().find(|d| d.name == tool_name) else {
            continue;
        };
        let label = item
            .get("label")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(tool_name)
            .to_owned();
        let rationale = item
            .get("rationale")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_owned();

        let mut args_obj: Map<String, Value> = item
            .get("args")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();

        let mut missing_params: Vec<CursorActionMissingParam> = Vec::new();
        if let Some(raw_missing) = item.get("missing_params").and_then(Value::as_array) {
            for mp in raw_missing {
                let Some(name) = mp.get("name").and_then(Value::as_str).map(str::trim) else {
                    continue;
                };
                if name.is_empty() || missing_params.iter().any(|m| m.name == name) {
                    continue;
                }
                let placeholder =
                    normalize_placeholder(name, mp.get("placeholder").and_then(Value::as_str));
                let description = mp
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_owned();
                let prompt = mp
                    .get("prompt")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("Enter value for `{name}`:"));
                if !args_obj.get(name).is_some_and(is_placeholder_value) {
                    args_obj.insert(name.to_owned(), Value::String(placeholder.clone()));
                }
                missing_params.push(CursorActionMissingParam {
                    name: name.to_owned(),
                    placeholder,
                    description,
                    prompt,
                });
            }
        }

        let props = desc
            .parameters
            .get("properties")
            .and_then(Value::as_object);
        let ensure_missing =
            |name: &str, args_map: &mut Map<String, Value>, list: &mut Vec<CursorActionMissingParam>| {
                if list.iter().any(|m| m.name == name) {
                    return;
                }
                let placeholder = match args_map.get(name) {
                    Some(v) if is_placeholder_value(v) => v.as_str().unwrap_or("").trim().to_owned(),
                    _ => format!("<{name}>"),
                };
                args_map.insert(name.to_owned(), Value::String(placeholder.clone()));
                let description = props
                    .and_then(|p| p.get(name))
                    .and_then(|s| s.get("description"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let prompt = if description.is_empty() {
                    format!("Provide value for `{name}`:")
                } else {
                    format!("Provide `{name}` ({description}):")
                };
                list.push(CursorActionMissingParam {
                    name: name.to_owned(),
                    placeholder,
                    description,
                    prompt,
                });
            };

        if let Some(req_arr) = desc.parameters.get("required").and_then(Value::as_array) {
            for req in req_arr {
                let Some(req_name) = req.as_str() else {
                    continue;
                };
                let needs_value = match args_obj.get(req_name) {
                    None | Some(Value::Null) => true,
                    Some(Value::String(s)) => s.trim().is_empty() || is_placeholder_value(&Value::String(s.clone())),
                    Some(_) => false,
                };
                if needs_value {
                    ensure_missing(req_name, &mut args_obj, &mut missing_params);
                }
            }
        }

        let placeholder_keys: Vec<String> = args_obj
            .iter()
            .filter(|(_, v)| is_placeholder_value(v))
            .map(|(k, _)| k.clone())
            .collect();
        for key in placeholder_keys {
            ensure_missing(&key, &mut args_obj, &mut missing_params);
        }

        let args_val = Value::Object(args_obj);
        let dedup_key = (tool_name.to_owned(), canonical_args_key(&args_val));
        if !seen.insert(dedup_key) {
            continue;
        }
        let invocation_preview = format_invocation_preview(tool_name, &args_val, &desc.parameters);
        let id = format!("s{}", out.len() + 1);
        out.push(CursorToolSuggestion {
            id,
            tool: tool_name.to_owned(),
            label,
            rationale,
            invocation_preview,
            is_write: desc.is_write(),
            args: args_val,
            missing_params,
        });
    }

    out
}

/// Analyze a cursor location against candidate language tools using `backend`.
#[allow(clippy::too_many_arguments)]
pub fn suggest_cursor_actions_with_backend(
    backend: &mut dyn ChatBackend,
    registry: &ToolRegistry,
    root: &Path,
    file_path: &str,
    line: usize,
    col: usize,
    sel_end: Option<(usize, usize)>,
    content: &str,
) -> Result<CursorActionsOutcome, AgentError> {
    let (language, candidates) = candidate_tools_for_file(registry, file_path);
    let symbol = extract_symbol_at(content, line, col);
    let Some(lang) = language else {
        return Ok(CursorActionsOutcome {
            language: None,
            symbol,
            suggestions: Vec::new(),
        });
    };
    if candidates.is_empty() {
        return Ok(CursorActionsOutcome {
            language: Some(lang.to_owned()),
            symbol,
            suggestions: Vec::new(),
        });
    }

    let cargo_pkg = if lang == "rust" {
        find_nearest_cargo_package(root, file_path)
    } else {
        None
    };
    let code_window = build_cursor_code_window(content, line, col, sel_end);
    let (system, user) = build_suggestions_prompts(
        root,
        file_path,
        lang,
        line,
        col,
        sel_end,
        symbol.as_deref(),
        cargo_pkg.as_deref(),
        &code_window,
        &candidates,
    );

    let mut noop = |_: &str| {};
    let turn0 = backend.start_turn(&system, &user, &[], &mut noop)?;
    let first_text = turn0.content.as_deref().unwrap_or("");
    let parsed_json = match extract_json_object(first_text) {
        Some(v) if v.get("suggestions").is_some_and(Value::is_array) => Some(v),
        _ => {
            let retry = backend.continue_with_user_message(
                "Reply with valid JSON only: {\"suggestions\": [...]}",
                &mut noop,
            )?;
            let retry_text = retry.content.as_deref().unwrap_or("");
            extract_json_object(retry_text)
                .filter(|v| v.get("suggestions").is_some_and(Value::is_array))
        }
    };

    let suggestions = parsed_json
        .map(|val| normalize_and_validate_suggestions(&val, &candidates))
        .unwrap_or_default();

    Ok(CursorActionsOutcome {
        language: Some(lang.to_owned()),
        symbol,
        suggestions,
    })
}

/// Analyze a cursor location via [`BackendProvider`].
#[allow(clippy::too_many_arguments)]
pub fn suggest_cursor_actions(
    provider: &BackendProvider,
    registry: &ToolRegistry,
    root: &Path,
    file_path: &str,
    line: usize,
    col: usize,
    sel_end: Option<(usize, usize)>,
    content: &str,
) -> Result<CursorActionsOutcome, AgentError> {
    let (language, candidates) = candidate_tools_for_file(registry, file_path);
    let symbol = extract_symbol_at(content, line, col);
    if language.is_none() || candidates.is_empty() {
        return Ok(CursorActionsOutcome {
            language: language.map(str::to_owned),
            symbol,
            suggestions: Vec::new(),
        });
    }
    provider.with_backend(|backend, _| {
        suggest_cursor_actions_with_backend(
            backend,
            registry,
            root,
            file_path,
            line,
            col,
            sel_end,
            content,
        )
    })
}

fn contains_placeholder_recursive(val: &Value) -> bool {
    match val {
        Value::String(_) => is_placeholder_value(val),
        Value::Array(items) => items.iter().any(contains_placeholder_recursive),
        Value::Object(map) => map.values().any(contains_placeholder_recursive),
        _ => false,
    }
}

fn value_matches_schema_type(val: &Value, expected: &str) -> bool {
    match expected {
        "null" => val.is_null(),
        "boolean" => val.is_boolean(),
        "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
        "number" => val.is_number(),
        "string" => val.is_string(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        _ => true,
    }
}

/// Validate completed tool arguments against required fields, schema types, and placeholder markers.
pub fn validate_prepared_args(desc: &ToolDescriptor, args: &Value) -> Result<(), String> {
    let Some(obj) = args.as_object() else {
        return Err("prepared args must be a JSON object".to_owned());
    };
    if contains_placeholder_recursive(args) {
        return Err("prepared args still contain an unfilled <placeholder>".to_owned());
    }
    if let Some(req_arr) = desc.parameters.get("required").and_then(Value::as_array) {
        for req in req_arr {
            let Some(name) = req.as_str() else {
                continue;
            };
            match obj.get(name) {
                None | Some(Value::Null) => {
                    return Err(format!("missing required argument `{name}`"));
                }
                Some(Value::String(s)) if s.trim().is_empty() => {
                    return Err(format!("required argument `{name}` must not be empty"));
                }
                _ => {}
            }
        }
    }
    if let Some(props) = desc.parameters.get("properties").and_then(Value::as_object) {
        for (name, prop_schema) in props {
            let Some(val) = obj.get(name) else {
                continue;
            };
            if let Some(ty) = prop_schema.get("type") {
                let ok = match ty {
                    Value::String(s) => value_matches_schema_type(val, s),
                    Value::Array(arr) => arr
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|s| value_matches_schema_type(val, s)),
                    _ => true,
                };
                if !ok {
                    return Err(format!("argument `{name}` has wrong JSON type for schema {ty}"));
                }
            }
            if let Some(min) = prop_schema.get("minimum").and_then(Value::as_i64)
                && let Some(n) = val.as_i64()
                && n < min
            {
                return Err(format!("argument `{name}` must be >= {min}, got {n}"));
            }
        }
    }
    Ok(())
}

fn ready_to_run_tool_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": READY_TOOL_NAME,
            "description": "Call this ONLY once the user has provided all missing parameter values and there are zero <placeholder> markers left.",
            "parameters": {
                "type": "object",
                "properties": {
                    "args": {
                        "type": "object",
                        "description": "Complete JSON arguments matching the target tool's schema."
                    },
                    "summary": {
                        "type": "string",
                        "description": "Concise 1-line summary of the prepared tool invocation."
                    }
                },
                "required": ["args", "summary"]
            }
        }
    })
}

fn build_interview_system_prompt(
    root: &Path,
    target_desc: &ToolDescriptor,
    suggestion: &CursorToolSuggestion,
    file_path: &str,
    line: usize,
    col: usize,
    code_context: &str,
) -> String {
    let args_json =
        serde_json::to_string_pretty(&suggestion.args).unwrap_or_else(|_| "{}".to_owned());
    let missing_json =
        serde_json::to_string_pretty(&suggestion.missing_params).unwrap_or_else(|_| "[]".to_owned());
    let schema_json =
        serde_json::to_string_pretty(&target_desc.parameters).unwrap_or_else(|_| "{}".to_owned());
    let rel_file = display_rel_path(file_path, root);
    format!(
        "You are interviewing the user to fill in missing parameters for a tool invocation in Droska.\n\
         Workspace root: {}\n\
         File: {rel_file} (Ln {line}, Col {col})\n\
         Target tool: `{}` ({})\n\
         Tool description: {}\n\
         Target tool schema:\n{schema_json}\n\
         Draft arguments with placeholders:\n{args_json}\n\
         Missing parameters:\n{missing_json}\n\
         Code context:\n```\n{code_context}```\n\n\
         Rules:\n\
         - Keep existing pre-filled arguments unchanged unless the user explicitly asks to change them.\n\
         - Ask concise, direct questions for the missing parameter(s) in plain text.\n\
         - You may call `read_file` if you need extra context from the repository.\n\
         - As soon as all missing parameters are filled and valid (no `<placeholder>` values remain), call `ready_to_run_tool` with the complete `args` object and a short `summary`.\n\
         - Do NOT call `ready_to_run_tool` until the user has replied with the missing value(s).",
        root.display(),
        target_desc.name,
        if target_desc.is_write() { "write" } else { "read-only" },
        target_desc.description
    )
}

/// Run one interactive interview turn to collect and validate missing tool parameters.
#[allow(clippy::too_many_arguments)]
pub fn run_interview_turn_with_backend(
    backend: &mut dyn ChatBackend,
    registry: &ToolRegistry,
    root: &Path,
    target_desc: &ToolDescriptor,
    suggestion: &CursorToolSuggestion,
    file_path: &str,
    line: usize,
    col: usize,
    code_context: &str,
    history: &[ChatMessage],
    user_reply: Option<&str>,
    is_cancelled: &dyn Fn() -> bool,
    on_event: &mut dyn FnMut(ChatProgressEvent),
) -> Result<InterviewTurnResult, AgentError> {
    if is_cancelled() {
        return Err(AgentError::ContractViolation(
            "interview cancelled".to_owned(),
        ));
    }

    let mut tools = vec![ready_to_run_tool_schema()];
    if let Some(read_desc) = registry.descriptor("read_file") {
        tools.push(tool_descriptor_to_schema(&read_desc));
    }

    let system_prompt = build_interview_system_prompt(
        root,
        target_desc,
        suggestion,
        file_path,
        line,
        col,
        code_context,
    );

    let is_initial_prompt = user_reply.is_none();
    let effective_user = match user_reply {
        Some(reply) => {
            let trimmed = reply.trim();
            if trimmed.is_empty() {
                return Err(AgentError::InvalidArgs(
                    "interview reply must not be empty".to_owned(),
                ));
            }
            trimmed.to_owned()
        }
        None => {
            let missing_names: Vec<&str> = suggestion
                .missing_params
                .iter()
                .map(|m| m.name.as_str())
                .collect();
            format!(
                "Start the parameter interview for `{}` (missing: {}). Ask the user concisely for the missing parameter value(s).",
                suggestion.tool,
                missing_names.join(", ")
            )
        }
    };

    let mut history_delta = vec![ChatMessage::user(effective_user.clone())];
    on_event(ChatProgressEvent::Phase("Thinking…".to_owned()));
    on_event(ChatProgressEvent::TurnStart {
        starts_in_thinking: backend.starts_in_thinking(),
    });
    let mut parsed = {
        let mut on_chunk = |chunk: &str| {
            on_event(ChatProgressEvent::Chunk(chunk.to_owned()));
        };
        backend.start_turn_with_history(
            &system_prompt,
            history,
            &effective_user,
            &tools,
            &mut on_chunk,
        )?
    };

    for _step in 0..MAX_INTERVIEW_TOOL_STEPS {
        if is_cancelled() {
            return Err(AgentError::ContractViolation(
                "interview cancelled".to_owned(),
            ));
        }

        if parsed.tool_calls.is_empty() {
            let msg = parsed.content.as_deref().unwrap_or("").trim().to_owned();
            let fallback_msg = if msg.is_empty() {
                suggestion
                    .missing_params
                    .first()
                    .map(|m| m.prompt.clone())
                    .unwrap_or_else(|| "Please provide the missing parameter values.".to_owned())
            } else {
                msg
            };
            history_delta.push(ChatMessage::assistant(
                Some(fallback_msg.clone()),
                parsed.reasoning_content,
                Vec::new(),
            ));
            return Ok(InterviewTurnResult {
                state: CursorInterviewJobState::Asking,
                assistant_message: fallback_msg,
                prepared_args: None,
                invocation_preview: None,
                remaining_missing_params: suggestion.missing_params.clone(),
                history_delta,
            });
        }

        let turn_calls = parsed.tool_calls;
        history_delta.push(ChatMessage::assistant(
            parsed.content,
            parsed.reasoning_content,
            turn_calls.clone(),
        ));

        let mut results = Vec::with_capacity(turn_calls.len());
        for call in turn_calls {
            if is_cancelled() {
                return Err(AgentError::ContractViolation(
                    "interview cancelled".to_owned(),
                ));
            }
            if call.name == READY_TOOL_NAME {
                if is_initial_prompt {
                    results.push(ToolResultMessage {
                        call_id: call.id,
                        content: "Do not call ready_to_run_tool yet; ask the user for the missing parameter value(s) in plain text first.".to_owned(),
                    });
                    continue;
                }
                let Some(args) = call.arguments.get("args") else {
                    results.push(ToolResultMessage {
                        call_id: call.id,
                        content: "error: ready_to_run_tool requires an `args` object".to_owned(),
                    });
                    continue;
                };
                match validate_prepared_args(target_desc, args) {
                    Ok(()) => {
                        let summary = call
                            .arguments
                            .get("summary")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                            .unwrap_or_else(|| format!("Ready to run `{}`.", target_desc.name));
                        let preview = format_invocation_preview(
                            &target_desc.name,
                            args,
                            &target_desc.parameters,
                        );
                        history_delta.push(ChatMessage::tool(
                            "ok: arguments validated".to_owned(),
                            call.id,
                        ));
                        return Ok(InterviewTurnResult {
                            state: CursorInterviewJobState::Ready,
                            assistant_message: summary,
                            prepared_args: Some(args.clone()),
                            invocation_preview: Some(preview),
                            remaining_missing_params: Vec::new(),
                            history_delta,
                        });
                    }
                    Err(err_msg) => {
                        results.push(ToolResultMessage {
                            call_id: call.id,
                            content: format!("validation error: {err_msg}"),
                        });
                    }
                }
            } else if call.name == "read_file" {
                let content = match registry.invoke_json_in(
                    Role::Requester,
                    "read_file",
                    call.arguments,
                    Some(root),
                ) {
                    Ok(val) => serde_json::to_string(&val).unwrap_or_else(|_| val.to_string()),
                    Err(err) => format!("error ({:?}): {}", err.code, err.message),
                };
                results.push(ToolResultMessage {
                    call_id: call.id,
                    content,
                });
            } else {
                results.push(ToolResultMessage {
                    call_id: call.id,
                    content: format!(
                        "error: unknown tool `{}`; allowed tools are `ready_to_run_tool` and `read_file`",
                        call.name
                    ),
                });
            }
        }

        for r in &results {
            history_delta.push(ChatMessage::tool(r.content.clone(), r.call_id.clone()));
        }

        on_event(ChatProgressEvent::Phase("Thinking…".to_owned()));
        on_event(ChatProgressEvent::TurnStart {
            starts_in_thinking: backend.starts_in_thinking(),
        });
        parsed = {
            let mut on_chunk = |chunk: &str| {
                on_event(ChatProgressEvent::Chunk(chunk.to_owned()));
            };
            backend.continue_with_tool_results(&results, &mut on_chunk)?
        };
    }

    let fallback = parsed
        .content
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| "Could you clarify the missing parameter value(s)?".to_owned());
    history_delta.push(ChatMessage::assistant(
        Some(fallback.clone()),
        parsed.reasoning_content,
        Vec::new(),
    ));
    Ok(InterviewTurnResult {
        state: CursorInterviewJobState::Asking,
        assistant_message: fallback,
        prepared_args: None,
        invocation_preview: None,
        remaining_missing_params: suggestion.missing_params.clone(),
        history_delta,
    })
}

/// Run one interactive interview turn via [`BackendProvider`].
#[allow(clippy::too_many_arguments)]
pub fn run_interview_turn(
    provider: &BackendProvider,
    registry: &ToolRegistry,
    root: &Path,
    target_desc: &ToolDescriptor,
    suggestion: &CursorToolSuggestion,
    file_path: &str,
    line: usize,
    col: usize,
    code_context: &str,
    history: &[ChatMessage],
    user_reply: Option<&str>,
    is_cancelled: &dyn Fn() -> bool,
    on_event: &mut dyn FnMut(ChatProgressEvent),
) -> Result<InterviewTurnResult, AgentError> {
    on_event(ChatProgressEvent::Phase("Loading model…".to_owned()));
    provider.with_chat_backend(|backend, _| {
        run_interview_turn_with_backend(
            backend,
            registry,
            root,
            target_desc,
            suggestion,
            file_path,
            line,
            col,
            code_context,
            history,
            user_reply,
            is_cancelled,
            on_event,
        )
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};

    use super::*;

    struct MockBackend {
        responses: VecDeque<ParsedAssistantResponse>,
        seen_user: Vec<String>,
        seen_tool_results: Vec<Vec<ToolResultMessage>>,
    }

    impl MockBackend {
        fn new(responses: Vec<ParsedAssistantResponse>) -> Self {
            Self {
                responses: responses.into(),
                seen_user: Vec::new(),
                seen_tool_results: Vec::new(),
            }
        }

        fn next(&mut self) -> ParsedAssistantResponse {
            self.responses
                .pop_front()
                .expect("MockBackend ran out of scripted responses")
        }
    }

    impl ChatBackend for MockBackend {
        fn start_turn(
            &mut self,
            _system: &str,
            user: &str,
            _tools: &[Value],
            _on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_user.push(user.to_owned());
            Ok(self.next())
        }

        fn start_turn_with_history(
            &mut self,
            _system: &str,
            _history: &[ChatMessage],
            user: &str,
            _tools: &[Value],
            _on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_user.push(user.to_owned());
            Ok(self.next())
        }

        fn continue_with_tool_results(
            &mut self,
            results: &[ToolResultMessage],
            _on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_tool_results.push(results.to_vec());
            Ok(self.next())
        }

        fn continue_with_user_message(
            &mut self,
            message: &str,
            _on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_user.push(message.to_owned());
            Ok(self.next())
        }

        fn starts_in_thinking(&self) -> bool {
            false
        }
    }

    #[test]
    fn language_detection_and_candidates_match_registered_tools() {
        let reg = ToolRegistry::with_builtin_tools(None);
        let (rs_lang, rs_tools) = candidate_tools_for_file(&reg, "/repo/src/lib.rs");
        assert_eq!(rs_lang, Some("rust"));
        let rs_names: Vec<&str> = rs_tools.iter().map(|t| t.name.as_str()).collect();
        assert!(rs_names.contains(&"rust__diagnostics"));
        assert!(rs_names.contains(&"rust__find_references"));
        assert!(rs_names.contains(&"rust__rename_symbol"));

        let (py_lang, py_tools) = candidate_tools_for_file(&reg, "solution.py");
        assert_eq!(py_lang, Some("python"));
        let py_names: Vec<&str> = py_tools.iter().map(|t| t.name.as_str()).collect();
        assert!(py_names.contains(&"python__run_doctests"));
        assert!(py_names.contains(&"python__rename_identifier"));

        let (txt_lang, txt_tools) = candidate_tools_for_file(&reg, "notes.txt");
        assert_eq!(txt_lang, None);
        assert!(txt_tools.is_empty());
    }

    #[test]
    fn symbol_window_package_json_and_preview_helpers() {
        let src = "fn main() {\n    let αβ = my_var + 1;\n}\n";
        assert_eq!(extract_symbol_at(src, 2, 14).as_deref(), Some("my_var"));
        assert_eq!(extract_symbol_at(src, 2, 20).as_deref(), Some("my_var"));
        assert_eq!(extract_symbol_at(src, 2, 2), None);

        let win = build_cursor_code_window(src, 2, 14, Some((2, 20)));
        assert!(win.contains(">>>    2 |"));
        assert!(win.contains("^ cursor (selection ends at Ln 2, Col 20)"));

        let tmp = std::env::temp_dir().join(format!("droska-cursor-pkg-{}", std::process::id()));
        let crate_dir = tmp.join("crates/demo");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(crate_dir.join("src")).unwrap();
        std::fs::write(
            crate_dir.join("Cargo.toml"),
            "[package]\nname = \"demo-crate\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        let pkg = find_nearest_cargo_package(&tmp, "crates/demo/src/lib.rs");
        assert_eq!(pkg.as_deref(), Some("demo-crate"));
        let _ = std::fs::remove_dir_all(&tmp);

        let wrapped = "Here you go:\n```json\n{\"suggestions\":[]}\n```\n";
        assert_eq!(extract_json_object(wrapped).unwrap(), json!({"suggestions": []}));

        let preview = format_invocation_preview(
            "rust__rename_symbol",
            &json!({
                "new_name": "<new_name>",
                "root": "/repo",
                "file": "src/lib.rs",
                "line": 2,
                "col": 14
            }),
            &json!({ "required": ["root", "file", "line", "col", "new_name"] }),
        );
        assert_eq!(
            preview,
            "rust__rename_symbol(root=\"/repo\", file=\"src/lib.rs\", line=2, col=14, new_name=<new_name>)"
        );
    }

    #[test]
    fn suggest_actions_filters_hallucinated_tools_retries_json_and_fills_missing_params() {
        let reg = ToolRegistry::with_builtin_tools(None);
        let root = Path::new("/repo");

        // Zero-LLM short-circuit when no tools apply.
        let mut empty_mock = MockBackend::new(Vec::new());
        let no_tools = suggest_cursor_actions_with_backend(
            &mut empty_mock,
            &reg,
            root,
            "README.txt",
            1,
            1,
            None,
            "hello",
        )
        .unwrap();
        assert!(no_tools.suggestions.is_empty());
        assert!(empty_mock.seen_user.is_empty());

        // First response invalid JSON -> retry returns valid suggestions including a hallucinated tool.
        let mut mock = MockBackend::new(vec![
            ParsedAssistantResponse {
                reasoning_content: None,
                content: Some("not valid json".to_owned()),
                tool_calls: Vec::new(),
            },
            ParsedAssistantResponse {
                reasoning_content: None,
                content: Some(
                    r#"{"suggestions":[
                        {"tool":"fake__tool","label":"bad","rationale":"","args":{}},
                        {"tool":"rust__rename_symbol","label":"Rename foo","rationale":"Identifier under cursor","args":{"root":"/repo","file":"src/lib.rs","line":1,"col":4}}
                    ]}"#
                    .to_owned(),
                ),
                tool_calls: Vec::new(),
            },
        ]);
        let res = suggest_cursor_actions_with_backend(
            &mut mock,
            &reg,
            root,
            "/repo/src/lib.rs",
            1,
            4,
            None,
            "fn foo() {}\n",
        )
        .unwrap();
        assert_eq!(res.language.as_deref(), Some("rust"));
        assert_eq!(res.symbol.as_deref(), Some("foo"));
        assert_eq!(res.suggestions.len(), 1);
        let s = &res.suggestions[0];
        assert_eq!(s.tool, "rust__rename_symbol");
        assert!(s.is_write);
        assert_eq!(s.args["new_name"], "<new_name>");
        assert_eq!(s.missing_params.len(), 1);
        assert_eq!(s.missing_params[0].name, "new_name");
        assert!(s.invocation_preview.contains("new_name=<new_name>"));
    }

    #[test]
    fn interview_turn_asks_first_rejects_placeholder_then_accepts_valid_args() {
        let reg = ToolRegistry::with_builtin_tools(None);
        let desc = reg.descriptor("rust__rename_symbol").unwrap();
        let suggestion = CursorToolSuggestion {
            id: "s1".to_owned(),
            tool: "rust__rename_symbol".to_owned(),
            label: "Rename foo".to_owned(),
            rationale: "Symbol under cursor".to_owned(),
            invocation_preview: "rust__rename_symbol(new_name=<new_name>)".to_owned(),
            is_write: true,
            args: json!({
                "root": "/repo",
                "file": "src/lib.rs",
                "line": 1,
                "col": 4,
                "new_name": "<new_name>"
            }),
            missing_params: vec![CursorActionMissingParam {
                name: "new_name".to_owned(),
                placeholder: "<new_name>".to_owned(),
                description: "New identifier name".to_owned(),
                prompt: "What should `foo` be renamed to?".to_owned(),
            }],
        };

        let mut mock = MockBackend::new(vec![
            ParsedAssistantResponse {
                reasoning_content: None,
                content: Some("What new name do you want for `foo`?".to_owned()),
                tool_calls: Vec::new(),
            },
            ParsedAssistantResponse {
                reasoning_content: None,
                content: None,
                tool_calls: vec![InferToolCall {
                    id: Some("r1".to_owned()),
                    name: READY_TOOL_NAME.to_owned(),
                    arguments: json!({
                        "args": {
                            "root": "/repo",
                            "file": "src/lib.rs",
                            "line": 1,
                            "col": 4,
                            "new_name": "<new_name>"
                        },
                        "summary": "bad"
                    }),
                }],
            },
            ParsedAssistantResponse {
                reasoning_content: None,
                content: None,
                tool_calls: vec![InferToolCall {
                    id: Some("r2".to_owned()),
                    name: READY_TOOL_NAME.to_owned(),
                    arguments: json!({
                        "args": {
                            "root": "/repo",
                            "file": "src/lib.rs",
                            "line": 1,
                            "col": 4,
                            "new_name": "bar"
                        },
                        "summary": "Rename `foo` to `bar`."
                    }),
                }],
            },
        ]);

        let t0 = run_interview_turn_with_backend(
            &mut mock,
            &reg,
            Path::new("/repo"),
            &desc,
            &suggestion,
            "src/lib.rs",
            1,
            4,
            "fn foo() {}",
            &[],
            None,
            &|| false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(t0.state, CursorInterviewJobState::Asking);
        assert!(t0.assistant_message.contains("new name"));

        let t1 = run_interview_turn_with_backend(
            &mut mock,
            &reg,
            Path::new("/repo"),
            &desc,
            &suggestion,
            "src/lib.rs",
            1,
            4,
            "fn foo() {}",
            &t0.history_delta,
            Some("bar"),
            &|| false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(t1.state, CursorInterviewJobState::Ready);
        assert_eq!(t1.prepared_args.unwrap()["new_name"], "bar");
        assert!(t1.remaining_missing_params.is_empty());
        assert!(
            mock.seen_tool_results[0][0]
                .content
                .contains("unfilled <placeholder>")
        );
    }
}
