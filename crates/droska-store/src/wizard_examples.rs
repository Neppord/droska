use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use droska_protocol::{
    CommandTemplateStats, ErrorModeStats, ExampleBucket, GetWizardExampleArgs,
    GetWizardExampleOutput, ListWizardExamplesArgs, ListWizardExamplesOutput, ObservedFieldStats,
    Role, SideEffectSummary, SubtoolPatternStats, ToolBackendKind, ToolDescriptor, ToolError,
    ToolErrorCode, WizardChangedFile, WizardExample, WizardExampleOutcome, WizardExamplesIndex,
    WizardFileChangeKind, WizardIndexEntry, WizardSpecSnapshot, WizardSubtoolStep,
    WizardToolCatalog, WizardWorkspaceDiff,
};
use jiff::Timestamp;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::frontmatter::{generate_timestamp_hex_id, validate_slug_id};
use crate::{map_io_error, repo_lock, resolve_non_empty_path, resolve_repo_root};

pub const WIZARD_EXAMPLES_REL_DIR: &str = ".droska/wizard_examples";
pub const WIZARD_EXAMPLES_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_MAX_LIST_EXAMPLES: usize = 10;

const MAX_LIST_EXAMPLES_CAP: usize = 50;
const MAX_OUTPUT_JSON_BYTES: usize = 64 * 1024;
const MAX_DIFF_PATCH_BYTES: usize = 32 * 1024;
const MAX_UNTRACKED_FILE_BYTES: u64 = 64 * 1024;
const MAX_SAMPLE_VALUES: usize = 5;
const MAX_SAMPLE_STRING_CHARS: usize = 256;
const MAX_RECENT_EXAMPLES: usize = 20;
const MAX_CATALOG_PATTERNS: usize = 32;
const MAX_REPRESENTATIVES_PER_BUCKET: usize = 3;
const MAX_PATTERN_SAMPLES: usize = 3;
const MAX_SHAPE_DEPTH: usize = 4;
const MAX_COMMAND_TEMPLATE_CHARS: usize = 200;

/// Return the current UTC timestamp formatted as RFC 3339 (keeps `jiff` contained in `droska-store`).
pub fn now_timestamp() -> String {
    Timestamp::now().to_string()
}

/// Generate a collision-resistant sortable example ID (`YYYYMMDDTHHMMSSZ-<6 hex>`).
pub fn generate_example_id() -> Result<String, ToolError> {
    let ts = Timestamp::now().strftime("%Y%m%dT%H%M%SZ").to_string();
    generate_timestamp_hex_id(&ts, "wizard example id")
}

fn validate_wizard_name(name: &str) -> Result<(), ToolError> {
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || !bytes[0].is_ascii_lowercase()
        || !bytes[1..]
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
    {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("invalid wizard_name: {name:?}"),
        });
    }
    Ok(())
}

fn canonicalize_json(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut sorted: BTreeMap<String, serde_json::Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json(v));
            }
            let out: serde_json::Map<String, serde_json::Value> = sorted.into_iter().collect();
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(canonicalize_json).collect())
        }
        other => other.clone(),
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Compute a deterministic 16-hex-char hash of a wizard tool's behavioral specification.
pub fn compute_spec_hash(
    backend: ToolBackendKind,
    description: &str,
    parameters: &serde_json::Value,
    allowed_tools: &[String],
    instructions: &str,
) -> String {
    let payload = serde_json::json!({
        "allowed_tools": allowed_tools,
        "backend": backend,
        "description": description.trim(),
        "instructions": instructions.trim(),
        "parameters": canonicalize_json(parameters),
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    format!("{:016x}", fnv1a_64(&bytes))
}

fn json_value_type_name(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "bool",
        serde_json::Value::Number(n) if n.is_i64() || n.is_u64() => "int",
        serde_json::Value::Number(_) => "num",
        serde_json::Value::String(_) => "str",
        serde_json::Value::Array(_) => "arr",
        serde_json::Value::Object(_) => "obj",
    }
}

fn json_shape_recursive(value: &serde_json::Value, depth: usize) -> String {
    match value {
        serde_json::Value::Null => "null".to_owned(),
        serde_json::Value::Bool(_) => "bool".to_owned(),
        serde_json::Value::Number(n) if n.is_i64() || n.is_u64() => "int".to_owned(),
        serde_json::Value::Number(_) => "num".to_owned(),
        serde_json::Value::String(_) => "str".to_owned(),
        serde_json::Value::Array(items) => {
            if depth >= MAX_SHAPE_DEPTH {
                return "arr".to_owned();
            }
            if items.is_empty() {
                return "arr<>".to_owned();
            }
            let mut elem_types = BTreeSet::new();
            for item in items {
                elem_types.insert(json_shape_recursive(item, depth + 1));
            }
            let joined = elem_types.into_iter().collect::<Vec<_>>().join("|");
            format!("arr<{joined}>")
        }
        serde_json::Value::Object(map) => {
            if depth >= MAX_SHAPE_DEPTH {
                return "obj".to_owned();
            }
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let fields = keys
                .into_iter()
                .map(|k| format!("{k}:{}", json_shape_recursive(&map[k], depth + 1)))
                .collect::<Vec<_>>()
                .join(",");
            format!("{{{fields}}}")
        }
    }
}

/// Compute a canonical structural shape signature for a JSON value (bounded recursion depth 4).
pub fn json_shape_signature(value: &serde_json::Value) -> String {
    json_shape_recursive(value, 0)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (format!("{}...<truncated>", &text[..end]), true)
}

fn looks_like_file_path(tok: &str) -> bool {
    if tok.starts_with('-') || tok == "<str>" || tok == "<num>" {
        return false;
    }
    if tok.contains('/') {
        return true;
    }
    if let Some((stem, ext)) = tok.rsplit_once('.')
        && !stem.is_empty()
        && !ext.is_empty()
        && ext.len() <= 8
        && ext.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        return true;
    }
    false
}

/// Normalize a bash command into a reusable template by abstracting quoted strings, integers, and paths.
pub fn normalize_command_template(cmd: &str) -> String {
    let mut tokens = Vec::new();
    let bytes = cmd.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            i += 1;
            while i < bytes.len() {
                if quote == b'"' && bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            tokens.push("<str>".to_owned());
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let raw = &cmd[start..i];
        if !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) {
            tokens.push("<num>".to_owned());
        } else if looks_like_file_path(raw) {
            tokens.push("<path>".to_owned());
        } else {
            tokens.push(raw.to_owned());
        }
    }
    truncate_chars(&tokens.join(" "), MAX_COMMAND_TEMPLATE_CHARS)
}

fn shrink_json_strings(value: &serde_json::Value, max_chars: usize) -> serde_json::Value {
    match value {
        serde_json::Value::String(s) => serde_json::Value::String(truncate_chars(s, max_chars)),
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(|v| shrink_json_strings(v, max_chars)).collect())
        }
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), shrink_json_strings(v, max_chars));
            }
            serde_json::Value::Object(out)
        }
        other => other.clone(),
    }
}

fn truncate_json_value(value: &serde_json::Value, max_bytes: usize) -> (serde_json::Value, bool) {
    let serialized_len = serde_json::to_vec(value).map(|b| b.len()).unwrap_or(0);
    if serialized_len <= max_bytes {
        return (value.clone(), false);
    }

    for max_chars in [2048usize, 512, 128, 32] {
        let candidate = shrink_json_strings(value, max_chars);
        let len = serde_json::to_vec(&candidate).map(|b| b.len()).unwrap_or(0);
        if len <= max_bytes {
            return (candidate, true);
        }
    }

    let raw = serde_json::to_string(value).unwrap_or_default();
    let (preview, _) = truncate_utf8_bytes(&raw, max_bytes.saturating_sub(64));
    (
        serde_json::json!({
            "__truncated__": true,
            "preview": preview,
        }),
        true,
    )
}

fn sample_value(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::String(s) => {
            serde_json::Value::String(truncate_chars(s, MAX_SAMPLE_STRING_CHARS))
        }
        other => {
            let (bounded, _) = truncate_json_value(other, MAX_SAMPLE_STRING_CHARS * 2);
            bounded
        }
    }
}

fn extract_execution_trace(
    backend: ToolBackendKind,
    output: Option<&serde_json::Value>,
) -> (Option<i32>, Vec<String>, Vec<WizardSubtoolStep>) {
    let Some(out) = output else {
        return (None, Vec::new(), Vec::new());
    };

    match backend {
        ToolBackendKind::SingleShotWizard => {
            let exit_code = out
                .get("exit_code")
                .and_then(serde_json::Value::as_i64)
                .map(|c| c as i32);
            let command = out
                .get("command")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            let mut commands = Vec::new();
            let mut steps = Vec::new();
            if let Some(cmd) = command {
                commands.push(cmd.clone());
                let status = if exit_code.is_some_and(|c| c != 0) {
                    "err"
                } else {
                    "ok"
                };
                steps.push(WizardSubtoolStep {
                    tool: "bash".to_owned(),
                    args: serde_json::json!({ "command": cmd }),
                    status: status.to_owned(),
                    exit_code,
                    error: None,
                });
            }
            (exit_code, commands, steps)
        }
        ToolBackendKind::MultiShotWizard => {
            let mut commands = Vec::new();
            let mut steps = Vec::new();
            let mut last_bash_exit = None;
            if let Some(raw_steps) = out.get("steps").and_then(serde_json::Value::as_array) {
                for raw in raw_steps {
                    let Some(tool) = raw.get("tool").and_then(serde_json::Value::as_str) else {
                        continue;
                    };
                    let args = raw
                        .get("args")
                        .cloned()
                        .unwrap_or(serde_json::Value::Null);
                    let status = raw
                        .get("status")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("ok")
                        .to_owned();
                    let exit_code = raw
                        .get("exit_code")
                        .and_then(serde_json::Value::as_i64)
                        .map(|c| c as i32);
                    let error = raw
                        .get("error")
                        .and_then(|v| serde_json::from_value::<ToolError>(v.clone()).ok());
                    if tool == "bash" {
                        if let Some(cmd) = args.get("command").and_then(serde_json::Value::as_str) {
                            commands.push(cmd.to_owned());
                        }
                        if exit_code.is_some() {
                            last_bash_exit = exit_code;
                        }
                    }
                    steps.push(WizardSubtoolStep {
                        tool: tool.to_owned(),
                        args,
                        status,
                        exit_code,
                        error,
                    });
                }
            }
            (last_bash_exit, commands, steps)
        }
        ToolBackendKind::Rust => (None, Vec::new(), Vec::new()),
    }
}

fn ensure_wizard_examples_git_excluded(repo_root: &Path) {
    let check = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["check-ignore", "-q", WIZARD_EXAMPLES_REL_DIR])
        .output();
    let Ok(out) = check else {
        return;
    };
    if matches!(out.status.code(), Some(0) | Some(128)) {
        return;
    }

    let exclude_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--git-path", "info/exclude"])
        .output();
    let Ok(exclude_out) = exclude_out else {
        return;
    };
    if !exclude_out.status.success() {
        return;
    }
    let raw_path = String::from_utf8_lossy(&exclude_out.stdout);
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return;
    }
    let exclude_path = {
        let p = Path::new(trimmed);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            repo_root.join(p)
        }
    };

    if let Some(parent) = exclude_path.parent()
        && fs::create_dir_all(parent).is_err()
    {
        return;
    }
    let existing = match fs::read_to_string(&exclude_path) {
        Ok(content) => content,
        Err(err) if err.kind() == ErrorKind::NotFound => String::new(),
        Err(_) => return,
    };
    let already_present = existing.lines().any(|line| {
        let t = line.trim();
        t == WIZARD_EXAMPLES_REL_DIR || t == format!("{WIZARD_EXAMPLES_REL_DIR}/")
    });
    if already_present {
        return;
    }

    let mut updated = existing;
    if !updated.is_empty() && !updated.ends_with('\n') {
        updated.push('\n');
    }
    updated.push_str(WIZARD_EXAMPLES_REL_DIR);
    updated.push_str("/\n");
    let _ = fs::write(&exclude_path, updated);
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PreFileState {
    xy: String,
    size_and_mtime: Option<(u64, i128)>,
}

/// Snapshot of git HEAD and working-tree entries captured immediately before invoking a wizard tool.
#[derive(Debug, Clone)]
pub struct PreInvocationSnapshot {
    pub git_head: Option<String>,
    pre_entries: Option<BTreeMap<String, PreFileState>>,
}

fn file_size_and_mtime(path: &Path) -> Option<(u64, i128)> {
    let meta = fs::symlink_metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(0);
    Some((meta.len(), mtime))
}

fn parse_porcelain_z(bytes: &[u8]) -> BTreeMap<String, String> {
    let mut entries = BTreeMap::new();
    let mut parts = bytes.split(|&b| b == 0);
    while let Some(part) = parts.next() {
        if part.len() < 4 || part[2] != b' ' {
            continue;
        }
        let xy = String::from_utf8_lossy(&part[..2]).into_owned();
        let path = String::from_utf8_lossy(&part[3..]).into_owned();
        let x = part[0];
        let y = part[1];
        if matches!(x, b'R' | b'C') || matches!(y, b'R' | b'C') {
            // Rename and copy records include an extra NUL-delimited original path.
            let _orig = parts.next();
        }
        entries.insert(path, xy);
    }
    entries
}

fn git_status_entries(repo_root: &Path) -> Option<BTreeMap<String, PreFileState>> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args([
            "--no-optional-locks",
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            "--",
            ".",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let raw_map = parse_porcelain_z(&out.stdout);
    let mut result = BTreeMap::new();
    for (rel_path, xy) in raw_map {
        if rel_path == ".droska"
            || (rel_path.starts_with(".droska/") && !rel_path.starts_with(".droska/wizards/"))
        {
            continue;
        }
        let size_and_mtime = file_size_and_mtime(&repo_root.join(&rel_path));
        result.insert(rel_path, PreFileState { xy, size_and_mtime });
    }
    Some(result)
}

fn git_head_sha(repo_root: &Path) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!sha.is_empty()).then_some(sha)
}

/// Capture `git_head` and, when `track_workspace_diff` is true, pre-invocation dirty file metadata.
pub fn capture_pre_invocation(repo_root: &Path, track_workspace_diff: bool) -> PreInvocationSnapshot {
    let git_head = git_head_sha(repo_root);
    let pre_entries = if track_workspace_diff {
        git_status_entries(repo_root)
    } else {
        None
    };
    PreInvocationSnapshot {
        git_head,
        pre_entries,
    }
}

fn classify_change_kind(xy: &str) -> WizardFileChangeKind {
    if xy == "??" || xy.contains('A') {
        WizardFileChangeKind::Created
    } else if xy.contains('D') {
        WizardFileChangeKind::Deleted
    } else if xy.contains('R') || xy.contains('C') {
        WizardFileChangeKind::Renamed
    } else {
        WizardFileChangeKind::Modified
    }
}

fn synthetic_untracked_diff(repo_root: &Path, rel_path: &str) -> Option<String> {
    let full_path = repo_root.join(rel_path);
    let meta = fs::symlink_metadata(&full_path).ok()?;
    if !meta.is_file() || meta.len() > MAX_UNTRACKED_FILE_BYTES {
        return None;
    }
    let bytes = fs::read(&full_path).ok()?;
    if bytes.contains(&0) {
        return None;
    }
    let content = std::str::from_utf8(&bytes).ok()?;
    let lines: Vec<&str> = content.lines().collect();
    let mut patch = format!("--- /dev/null\n+++ b/{rel_path}\n");
    if !lines.is_empty() {
        patch.push_str(&format!("@@ -0,0 +1,{} @@\n", lines.len()));
        for line in lines {
            patch.push('+');
            patch.push_str(line);
            patch.push('\n');
        }
    }
    Some(patch)
}

/// Diff post-invocation git status against `snapshot` to isolate files changed by this invocation.
pub fn compute_workspace_diff(
    repo_root: &Path,
    snapshot: &PreInvocationSnapshot,
) -> Option<WizardWorkspaceDiff> {
    let pre_entries = snapshot.pre_entries.as_ref()?;
    let post_entries = git_status_entries(repo_root)?;

    let mut changed_files = Vec::new();
    let mut tracked_paths = Vec::new();
    let mut untracked_paths = Vec::new();

    for (path, post_state) in &post_entries {
        let changed = match pre_entries.get(path) {
            None => true,
            Some(pre_state) => pre_state != post_state,
        };
        if !changed {
            continue;
        }
        let kind = classify_change_kind(&post_state.xy);
        if post_state.xy == "??" {
            untracked_paths.push(path.clone());
        } else {
            tracked_paths.push(path.clone());
        }
        changed_files.push(WizardChangedFile {
            path: path.clone(),
            kind,
        });
    }

    for path in pre_entries.keys() {
        if !post_entries.contains_key(path) {
            let kind = if repo_root.join(path).exists() {
                WizardFileChangeKind::Modified
            } else {
                WizardFileChangeKind::Deleted
            };
            changed_files.push(WizardChangedFile {
                path: path.clone(),
                kind,
            });
        }
    }

    let mut patch_buf = String::new();
    if !tracked_paths.is_empty() {
        let mut cmd = Command::new("git");
        cmd.arg("-C").arg(repo_root).args(["--no-optional-locks", "diff"]);
        if snapshot.git_head.is_some() {
            cmd.arg("HEAD");
        }
        cmd.args(["--no-ext-diff", "--no-color", "--"]);
        for p in &tracked_paths {
            cmd.arg(p);
        }
        if let Ok(out) = cmd.output()
            && out.status.success()
        {
            patch_buf.push_str(&String::from_utf8_lossy(&out.stdout));
        }
    }

    for rel in &untracked_paths {
        if patch_buf.len() >= MAX_DIFF_PATCH_BYTES {
            break;
        }
        if let Some(synth) = synthetic_untracked_diff(repo_root, rel) {
            if !patch_buf.is_empty() && !patch_buf.ends_with('\n') {
                patch_buf.push('\n');
            }
            patch_buf.push_str(&synth);
        }
    }

    let (diff_patch, diff_truncated) = truncate_utf8_bytes(&patch_buf, MAX_DIFF_PATCH_BYTES);
    Some(WizardWorkspaceDiff {
        changed_files,
        diff_patch,
        diff_truncated,
    })
}

fn change_kind_slug(kind: WizardFileChangeKind) -> &'static str {
    match kind {
        WizardFileChangeKind::Created => "create",
        WizardFileChangeKind::Modified => "modify",
        WizardFileChangeKind::Deleted => "delete",
        WizardFileChangeKind::Renamed => "rename",
    }
}

fn effect_kind_for_diff(diff: Option<&WizardWorkspaceDiff>) -> &'static str {
    let Some(diff) = diff else {
        return "none";
    };
    if diff.changed_files.is_empty() {
        return "none";
    }
    let mut iter = diff.changed_files.iter().map(|f| f.kind);
    let first = iter.next().expect("changed_files checked non-empty");
    if iter.all(|k| k == first) {
        change_kind_slug(first)
    } else {
        "mixed"
    }
}

fn outcome_slug(outcome: WizardExampleOutcome) -> &'static str {
    match outcome {
        WizardExampleOutcome::Succeeded => "succeeded",
        WizardExampleOutcome::NonZeroExit => "non_zero_exit",
        WizardExampleOutcome::Error => "error",
    }
}

fn error_code_slug(code: ToolErrorCode) -> String {
    serde_json::to_value(code)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{code:?}").to_lowercase())
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T, label: &str) -> Result<(), ToolError> {
    let parent = path.parent().ok_or_else(|| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("path has no parent directory: {}", path.display()),
    })?;
    fs::create_dir_all(parent).map_err(|err| map_io_error(err, parent))?;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("data");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let json = serde_json::to_string_pretty(value).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to serialize {label}: {err}"),
    })?;

    let write_res = (|| -> std::io::Result<()> {
        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        tmp_file.write_all(json.as_bytes())?;
        tmp_file.write_all(b"\n")?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(map_io_error(err, path));
    }
    Ok(())
}

fn read_json_optional<T: DeserializeOwned>(path: &Path, label: &str) -> Result<Option<T>, ToolError> {
    let raw = match fs::read_to_string(path) {
        Ok(content) => content,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(map_io_error(err, path)),
    };
    let parsed = serde_json::from_str(&raw).map_err(|err| ToolError {
        code: ToolErrorCode::InvalidData,
        message: format!("failed to parse {label} {}: {err}", path.display()),
    })?;
    Ok(Some(parsed))
}

fn update_observed_fields(
    stats_map: &mut BTreeMap<String, ObservedFieldStats>,
    value: &serde_json::Value,
) {
    let Some(obj) = value.as_object() else {
        return;
    };
    for (key, val) in obj {
        let entry = stats_map
            .entry(key.clone())
            .or_insert_with(|| ObservedFieldStats {
                present_count: 0,
                null_count: 0,
                value_types: Vec::new(),
                sample_values: Vec::new(),
            });
        entry.present_count += 1;
        if val.is_null() {
            entry.null_count += 1;
        }
        let ty = json_value_type_name(val).to_owned();
        if !entry.value_types.iter().any(|t| t == &ty) {
            entry.value_types.push(ty);
            entry.value_types.sort();
        }
        if !val.is_null() && entry.sample_values.len() < MAX_SAMPLE_VALUES {
            let sample = sample_value(val);
            if !entry.sample_values.contains(&sample) {
                entry.sample_values.push(sample);
            }
        }
    }
}

fn push_unique_sample_id(ids: &mut Vec<String>, id: &str, max: usize) {
    if !ids.iter().any(|existing| existing == id) && ids.len() < max {
        ids.push(id.to_owned());
    }
}

fn update_catalog(
    catalog: &mut WizardToolCatalog,
    descriptor: &ToolDescriptor,
    instructions: &str,
    example: &WizardExample,
    effect_kind: &str,
    error_code: Option<String>,
) {
    let succeeded = example.outcome == WizardExampleOutcome::Succeeded;
    catalog.updated_at = example.finished_at.clone();
    catalog.latest_spec_hash = example.spec_hash.clone();
    catalog.total_invocations += 1;
    if succeeded {
        catalog.succeeded_count += 1;
    } else {
        catalog.failed_count += 1;
    }

    let spec_entry = catalog
        .specs
        .entry(example.spec_hash.clone())
        .or_insert_with(|| WizardSpecSnapshot {
            spec_hash: example.spec_hash.clone(),
            backend: descriptor.backend,
            description: descriptor.description.clone(),
            parameters: descriptor.parameters.clone(),
            allowed_tools: descriptor.allowed_tools.clone(),
            tags: descriptor.tags.clone(),
            instructions: instructions.trim().to_owned(),
            first_seen_at: example.started_at.clone(),
            last_seen_at: example.finished_at.clone(),
            invocation_count: 0,
        });
    spec_entry.last_seen_at = example.finished_at.clone();
    spec_entry.invocation_count += 1;

    update_observed_fields(&mut catalog.observed_input_fields, &example.args);
    if let Some(output) = &example.output {
        update_observed_fields(&mut catalog.observed_output_fields, output);
    }

    if !example.subtool_sequence.is_empty() {
        if let Some(pat) = catalog
            .subtool_patterns
            .iter_mut()
            .find(|p| p.sequence == example.subtool_sequence)
        {
            pat.count += 1;
            if succeeded {
                pat.succeeded_count += 1;
            } else {
                pat.failed_count += 1;
            }
            push_unique_sample_id(&mut pat.sample_example_ids, &example.id, MAX_PATTERN_SAMPLES);
        } else {
            catalog.subtool_patterns.push(SubtoolPatternStats {
                sequence: example.subtool_sequence.clone(),
                count: 1,
                succeeded_count: usize::from(succeeded),
                failed_count: usize::from(!succeeded),
                sample_example_ids: vec![example.id.clone()],
            });
        }
        catalog.subtool_patterns.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| a.sequence.cmp(&b.sequence))
        });
        catalog.subtool_patterns.truncate(MAX_CATALOG_PATTERNS);
    }

    for cmd in &example.commands {
        let template = normalize_command_template(cmd);
        if template.is_empty() {
            continue;
        }
        if let Some(entry) = catalog
            .command_templates
            .iter_mut()
            .find(|t| t.template == template)
        {
            entry.count += 1;
            if succeeded {
                entry.succeeded_count += 1;
            } else {
                entry.failed_count += 1;
            }
            push_unique_sample_id(
                &mut entry.sample_example_ids,
                &example.id,
                MAX_PATTERN_SAMPLES,
            );
        } else {
            catalog.command_templates.push(CommandTemplateStats {
                template,
                count: 1,
                succeeded_count: usize::from(succeeded),
                failed_count: usize::from(!succeeded),
                sample_command: truncate_chars(cmd, MAX_SAMPLE_STRING_CHARS),
                sample_example_ids: vec![example.id.clone()],
            });
        }
    }
    catalog.command_templates.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.template.cmp(&b.template))
    });
    catalog.command_templates.truncate(MAX_CATALOG_PATTERNS);

    if !succeeded {
        let (error_key, sample_message) = if let Some(err) = &example.error {
            (
                error_code_slug(err.code),
                truncate_chars(&err.message, MAX_SAMPLE_STRING_CHARS),
            )
        } else if let Some(code) = example.exit_code {
            (
                format!("exit_code:{code}"),
                format!("command exited with code {code}"),
            )
        } else {
            ("unknown_error".to_owned(), "invocation failed".to_owned())
        };
        if let Some(entry) = catalog
            .error_modes
            .iter_mut()
            .find(|e| e.error_key == error_key)
        {
            entry.count += 1;
            push_unique_sample_id(
                &mut entry.sample_example_ids,
                &example.id,
                MAX_PATTERN_SAMPLES,
            );
        } else {
            catalog.error_modes.push(ErrorModeStats {
                error_key,
                count: 1,
                sample_message,
                sample_example_ids: vec![example.id.clone()],
            });
        }
        catalog.error_modes.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| a.error_key.cmp(&b.error_key))
        });
        catalog.error_modes.truncate(MAX_CATALOG_PATTERNS);
    }

    let has_changes = example
        .workspace_diff
        .as_ref()
        .is_some_and(|d| !d.changed_files.is_empty());
    if has_changes {
        catalog.side_effect_summary.invocations_with_file_changes += 1;
        if let Some(diff) = &example.workspace_diff {
            for f in &diff.changed_files {
                *catalog
                    .side_effect_summary
                    .change_kinds
                    .entry(change_kind_slug(f.kind).to_owned())
                    .or_insert(0) += 1;
                let ext = Path::new(&f.path)
                    .extension()
                    .and_then(|e| e.to_str())
                    .filter(|e| !e.is_empty())
                    .map(str::to_lowercase)
                    .unwrap_or_else(|| "(none)".to_owned());
                *catalog
                    .side_effect_summary
                    .touched_extensions
                    .entry(ext)
                    .or_insert(0) += 1;
            }
        }
    } else {
        catalog.side_effect_summary.invocations_without_file_changes += 1;
    }

    let bucket = catalog
        .buckets
        .entry(example.bucket_key.clone())
        .or_insert_with(|| ExampleBucket {
            bucket_key: example.bucket_key.clone(),
            spec_hash: example.spec_hash.clone(),
            outcome: example.outcome,
            arg_shape: example.arg_shape.clone(),
            output_shape: example.output_shape.clone(),
            subtool_sequence: example.subtool_sequence.clone(),
            effect_kind: effect_kind.to_owned(),
            error_code,
            count: 0,
            first_example_id: example.id.clone(),
            latest_example_id: example.id.clone(),
            has_diff_representative: false,
            representative_example_ids: Vec::new(),
        });
    bucket.count += 1;
    bucket.latest_example_id = example.id.clone();

    if bucket.representative_example_ids.is_empty() {
        bucket.representative_example_ids.push(example.id.clone());
        bucket.has_diff_representative = has_changes;
    } else if has_changes && !bucket.has_diff_representative {
        if bucket.representative_example_ids.len() >= MAX_REPRESENTATIVES_PER_BUCKET {
            bucket
                .representative_example_ids
                .insert(1, example.id.clone());
            bucket
                .representative_example_ids
                .truncate(MAX_REPRESENTATIVES_PER_BUCKET);
        } else {
            push_unique_sample_id(
                &mut bucket.representative_example_ids,
                &example.id,
                MAX_REPRESENTATIVES_PER_BUCKET,
            );
        }
        bucket.has_diff_representative = true;
    } else if bucket.representative_example_ids.len() < MAX_REPRESENTATIVES_PER_BUCKET {
        push_unique_sample_id(
            &mut bucket.representative_example_ids,
            &example.id,
            MAX_REPRESENTATIVES_PER_BUCKET,
        );
    }

    catalog.recent_example_ids.insert(0, example.id.clone());
    catalog.recent_example_ids.truncate(MAX_RECENT_EXAMPLES);
}

/// Parameters for persisting a single wizard tool invocation example and updating catalogs.
pub struct RecordWizardExampleInput<'a> {
    pub repo_root: &'a Path,
    pub descriptor: &'a ToolDescriptor,
    pub instructions: &'a str,
    pub role: Role,
    pub cwd: Option<&'a Path>,
    pub git_head: Option<String>,
    pub started_at: String,
    pub finished_at: String,
    pub duration_ms: u64,
    pub args: &'a serde_json::Value,
    pub result: Result<&'a serde_json::Value, &'a ToolError>,
    pub workspace_diff: Option<WizardWorkspaceDiff>,
}

/// Record one wizard invocation under `<repo_root>/.droska/wizard_examples/` and update catalog + index.
pub fn record_wizard_example(input: RecordWizardExampleInput<'_>) -> Result<WizardExample, ToolError> {
    validate_wizard_name(&input.descriptor.name)?;
    let _state_lock = repo_lock::try_lock_state_if_git(input.repo_root);
    ensure_wizard_examples_git_excluded(input.repo_root);

    let id = generate_example_id()?;
    let spec_hash = compute_spec_hash(
        input.descriptor.backend,
        &input.descriptor.description,
        &input.descriptor.parameters,
        &input.descriptor.allowed_tools,
        input.instructions,
    );
    let arg_shape = json_shape_signature(input.args);
    let (bounded_args, _) = truncate_json_value(input.args, MAX_OUTPUT_JSON_BYTES);

    let (raw_output, error) = match input.result {
        Ok(out) => (Some(out), None),
        Err(err) => (None, Some(err.clone())),
    };
    let output_shape = raw_output.map(json_shape_signature);
    let (exit_code, commands, subtool_steps) =
        extract_execution_trace(input.descriptor.backend, raw_output);
    let subtool_sequence: Vec<String> = subtool_steps.iter().map(|s| s.tool.clone()).collect();

    let (output, output_truncated) = match raw_output {
        Some(val) => {
            let (bounded, truncated) = truncate_json_value(val, MAX_OUTPUT_JSON_BYTES);
            (Some(bounded), truncated)
        }
        None => (None, false),
    };

    let outcome = if error.is_some() {
        WizardExampleOutcome::Error
    } else if exit_code.is_some_and(|c| c != 0) {
        WizardExampleOutcome::NonZeroExit
    } else {
        WizardExampleOutcome::Succeeded
    };

    let effect_kind = effect_kind_for_diff(input.workspace_diff.as_ref());
    let error_code = if let Some(err) = &error {
        Some(error_code_slug(err.code))
    } else if outcome == WizardExampleOutcome::NonZeroExit {
        exit_code.map(|c| format!("exit_code:{c}"))
    } else {
        None
    };

    let subtool_seq_key = if subtool_sequence.is_empty() {
        "-".to_owned()
    } else {
        subtool_sequence.join(",")
    };
    let error_tag = error_code.as_deref().unwrap_or("-");
    let bucket_key = format!(
        "{}|{}|{}|{}|{}|{}",
        &spec_hash[..8],
        outcome_slug(outcome),
        arg_shape,
        subtool_seq_key,
        effect_kind,
        error_tag
    );

    let example = WizardExample {
        schema_version: WIZARD_EXAMPLES_SCHEMA_VERSION,
        id: id.clone(),
        wizard_name: input.descriptor.name.clone(),
        backend: input.descriptor.backend,
        spec_hash,
        role: input.role,
        cwd: input.cwd.map(|p| p.to_string_lossy().into_owned()),
        git_head: input.git_head,
        started_at: input.started_at,
        finished_at: input.finished_at,
        duration_ms: input.duration_ms,
        args: bounded_args,
        arg_shape,
        outcome,
        exit_code,
        output,
        output_shape,
        output_truncated,
        error,
        commands,
        subtool_steps,
        subtool_sequence,
        workspace_diff: input.workspace_diff,
        bucket_key,
    };

    let base_dir = input.repo_root.join(WIZARD_EXAMPLES_REL_DIR);
    let wizard_dir = base_dir.join(&input.descriptor.name);
    let example_path = wizard_dir.join("examples").join(format!("{id}.json"));
    write_json_atomic(&example_path, &example, "wizard example")?;

    let catalog_path = wizard_dir.join("catalog.json");
    let mut catalog =
        read_json_optional::<WizardToolCatalog>(&catalog_path, "wizard catalog")?.unwrap_or_else(
            || WizardToolCatalog {
                schema_version: WIZARD_EXAMPLES_SCHEMA_VERSION,
                wizard_name: input.descriptor.name.clone(),
                updated_at: example.finished_at.clone(),
                latest_spec_hash: example.spec_hash.clone(),
                total_invocations: 0,
                succeeded_count: 0,
                failed_count: 0,
                specs: BTreeMap::new(),
                observed_input_fields: BTreeMap::new(),
                observed_output_fields: BTreeMap::new(),
                subtool_patterns: Vec::new(),
                command_templates: Vec::new(),
                error_modes: Vec::new(),
                side_effect_summary: SideEffectSummary::default(),
                buckets: BTreeMap::new(),
                recent_example_ids: Vec::new(),
            },
        );
    update_catalog(
        &mut catalog,
        input.descriptor,
        input.instructions,
        &example,
        effect_kind,
        error_code,
    );
    write_json_atomic(&catalog_path, &catalog, "wizard catalog")?;

    let index_path = base_dir.join("index.json");
    let mut index = read_json_optional::<WizardExamplesIndex>(&index_path, "wizard index")?
        .unwrap_or_else(|| WizardExamplesIndex {
            schema_version: WIZARD_EXAMPLES_SCHEMA_VERSION,
            updated_at: example.finished_at.clone(),
            wizards: BTreeMap::new(),
        });
    index.updated_at = example.finished_at.clone();
    let first_seen_at = index
        .wizards
        .get(&input.descriptor.name)
        .map(|e| e.first_seen_at.clone())
        .unwrap_or_else(|| example.started_at.clone());
    index.wizards.insert(
        input.descriptor.name.clone(),
        WizardIndexEntry {
            wizard_name: input.descriptor.name.clone(),
            backend: input.descriptor.backend,
            latest_spec_hash: catalog.latest_spec_hash.clone(),
            total_invocations: catalog.total_invocations,
            succeeded_count: catalog.succeeded_count,
            failed_count: catalog.failed_count,
            distinct_buckets: catalog.buckets.len(),
            distinct_spec_hashes: catalog.specs.len(),
            first_seen_at,
            last_seen_at: example.finished_at.clone(),
        },
    );
    write_json_atomic(&index_path, &index, "wizard examples index")?;

    Ok(example)
}

fn load_example_file(wizard_dir: &Path, example_id: &str) -> Result<WizardExample, ToolError> {
    validate_slug_id(example_id, "wizard example")?;
    let path = wizard_dir.join("examples").join(format!("{example_id}.json"));
    let raw = fs::read_to_string(&path).map_err(|err| map_io_error(err, &path))?;
    serde_json::from_str(&raw).map_err(|err| ToolError {
        code: ToolErrorCode::InvalidData,
        message: format!("failed to parse wizard example {}: {err}", path.display()),
    })
}

fn select_diverse_examples(
    wizard_dir: &Path,
    catalog: &WizardToolCatalog,
    args: &ListWizardExamplesArgs,
) -> Result<Vec<WizardExample>, ToolError> {
    let limit = args
        .max_examples
        .unwrap_or(DEFAULT_MAX_LIST_EXAMPLES)
        .clamp(1, MAX_LIST_EXAMPLES_CAP);

    let mut matching_buckets: Vec<&ExampleBucket> = catalog
        .buckets
        .values()
        .filter(|b| {
            if let Some(ref hash) = args.spec_hash
                && &b.spec_hash != hash
            {
                return false;
            }
            if args.only_latest_spec && b.spec_hash != catalog.latest_spec_hash {
                return false;
            }
            if let Some(outcome) = args.outcome
                && b.outcome != outcome
            {
                return false;
            }
            true
        })
        .collect();

    matching_buckets.sort_by(|a, b| {
        let a_latest = a.spec_hash == catalog.latest_spec_hash;
        let b_latest = b.spec_hash == catalog.latest_spec_hash;
        b_latest
            .cmp(&a_latest)
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.bucket_key.cmp(&b.bucket_key))
    });

    let mut selected_ids = Vec::new();
    let mut seen = BTreeSet::new();

    // Round-robin across distinct buckets so callers see maximum behavioral diversity first.
    let mut round = 0usize;
    loop {
        if selected_ids.len() >= limit {
            break;
        }
        let mut added_in_round = false;
        for bucket in &matching_buckets {
            if selected_ids.len() >= limit {
                break;
            }
            if let Some(id) = bucket.representative_example_ids.get(round)
                && seen.insert(id.clone())
            {
                selected_ids.push(id.clone());
                added_in_round = true;
            }
        }
        if !added_in_round {
            break;
        }
        round += 1;
    }

    let mut examples = Vec::with_capacity(selected_ids.len());
    for id in selected_ids {
        examples.push(load_example_file(wizard_dir, &id)?);
    }

    if examples.len() < limit {
        for id in &catalog.recent_example_ids {
            if examples.len() >= limit {
                break;
            }
            if !seen.insert(id.clone()) {
                continue;
            }
            let Ok(ex) = load_example_file(wizard_dir, id) else {
                continue;
            };
            if let Some(ref hash) = args.spec_hash
                && &ex.spec_hash != hash
            {
                continue;
            }
            if args.only_latest_spec && ex.spec_hash != catalog.latest_spec_hash {
                continue;
            }
            if let Some(outcome) = args.outcome
                && ex.outcome != outcome
            {
                continue;
            }
            examples.push(ex);
        }
    }

    Ok(examples)
}

/// List recorded wizard tools, optionally returning a tool's promotion catalog and diverse examples.
pub fn list_wizard_examples(
    args: &ListWizardExamplesArgs,
) -> Result<ListWizardExamplesOutput, ToolError> {
    let raw_root = resolve_non_empty_path(&args.root)?;
    let repo_root = resolve_repo_root(&raw_root);
    let _state_lock = repo_lock::try_lock_state_if_git(&repo_root);
    let base_dir = repo_root.join(WIZARD_EXAMPLES_REL_DIR);
    let index_path = base_dir.join("index.json");

    let mut wizards: Vec<WizardIndexEntry> =
        read_json_optional::<WizardExamplesIndex>(&index_path, "wizard examples index")?
            .map(|idx| idx.wizards.into_values().collect())
            .unwrap_or_default();
    wizards.sort_by(|a, b| {
        b.total_invocations
            .cmp(&a.total_invocations)
            .then_with(|| a.wizard_name.cmp(&b.wizard_name))
    });

    let (catalog, examples) = if let Some(ref wizard_name) = args.wizard_name {
        validate_wizard_name(wizard_name)?;
        let wizard_dir = base_dir.join(wizard_name);
        let catalog =
            read_json_optional::<WizardToolCatalog>(&wizard_dir.join("catalog.json"), "wizard catalog")?;
        let examples = match (&catalog, args.include_examples) {
            (Some(cat), true) => select_diverse_examples(&wizard_dir, cat, args)?,
            _ => Vec::new(),
        };
        (catalog, examples)
    } else {
        (None, Vec::new())
    };

    Ok(ListWizardExamplesOutput {
        root: repo_root.to_string_lossy().into_owned(),
        storage_dir: base_dir.to_string_lossy().into_owned(),
        wizards,
        catalog,
        examples,
    })
}

/// Fetch a single recorded wizard example and its matching specification snapshot.
pub fn get_wizard_example(
    args: &GetWizardExampleArgs,
) -> Result<GetWizardExampleOutput, ToolError> {
    validate_wizard_name(&args.wizard_name)?;
    validate_slug_id(&args.example_id, "wizard example")?;

    let raw_root = resolve_non_empty_path(&args.root)?;
    let repo_root = resolve_repo_root(&raw_root);
    let _state_lock = repo_lock::try_lock_state_if_git(&repo_root);
    let wizard_dir = repo_root.join(WIZARD_EXAMPLES_REL_DIR).join(&args.wizard_name);
    let file_path = wizard_dir
        .join("examples")
        .join(format!("{}.json", args.example_id));
    let example = load_example_file(&wizard_dir, &args.example_id)?;
    let spec = read_json_optional::<WizardToolCatalog>(
        &wizard_dir.join("catalog.json"),
        "wizard catalog",
    )?
    .and_then(|mut cat| cat.specs.remove(&example.spec_hash));

    Ok(GetWizardExampleOutput {
        example,
        spec,
        file_path: file_path.to_string_lossy().into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use droska_protocol::ToolTag;

    use super::*;
    use crate::ticket_git;

    fn init_temp_git(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "droska-wiz-ex-{label}-{}-{}",
            std::process::id(),
            generate_example_id().unwrap()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("tracked.txt"), "hello\n").unwrap();
        fs::write(dir.join("dirty.txt"), "initial\n").unwrap();
        for args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Test"],
            vec!["config", "user.email", "test@droska.local"],
            vec!["add", "tracked.txt", "dirty.txt"],
            vec!["commit", "-q", "-m", "init"],
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&dir)
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        dir
    }

    fn single_shot_desc(name: &str) -> ToolDescriptor {
        ToolDescriptor {
            name: name.to_owned(),
            namespace: None,
            backend: ToolBackendKind::SingleShotWizard,
            description: "Touch a file.".to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "mode": { "type": "string" }
                },
                "required": ["path"]
            }),
            tags: vec![ToolTag::Read, ToolTag::Write],
            allowed_tools: vec!["bash".to_owned()],
            requires_ticket: true,
        }
    }

    fn multi_shot_desc(name: &str) -> ToolDescriptor {
        ToolDescriptor {
            name: name.to_owned(),
            namespace: None,
            backend: ToolBackendKind::MultiShotWizard,
            description: "Inspect and update config.".to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
            tags: vec![ToolTag::Read, ToolTag::Write],
            allowed_tools: vec!["read_file".to_owned(), "bash".to_owned()],
            requires_ticket: true,
        }
    }

    #[test]
    fn spec_hash_is_key_order_invariant_and_detects_drift() {
        let p1 = serde_json::json!({
            "type": "object",
            "properties": { "a": { "type": "string" }, "b": { "type": "integer" } }
        });
        let p2 = serde_json::json!({
            "properties": { "b": { "type": "integer" }, "a": { "type": "string" } },
            "type": "object"
        });
        let h1 = compute_spec_hash(
            ToolBackendKind::SingleShotWizard,
            "desc",
            &p1,
            &["bash".to_owned()],
            "inst",
        );
        let h2 = compute_spec_hash(
            ToolBackendKind::SingleShotWizard,
            "desc",
            &p2,
            &["bash".to_owned()],
            "inst",
        );
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 16);

        let h3 = compute_spec_hash(
            ToolBackendKind::SingleShotWizard,
            "desc",
            &p1,
            &["bash".to_owned()],
            "changed inst",
        );
        assert_ne!(h1, h3);
    }

    #[test]
    fn shape_signature_and_command_template_normalize_inputs() {
        let shape = json_shape_signature(&serde_json::json!({
            "z": [1, 2],
            "a": "hi",
            "flag": true,
            "opt": null
        }));
        assert_eq!(shape, "{a:str,flag:bool,opt:null,z:arr<int>}");

        let tpl = normalize_command_template(
            "sed -i '1,5d' -- src/main.rs && echo \"done\" 42",
        );
        assert_eq!(tpl, "sed -i <str> -- <path> && echo <str> <num>");
    }

    #[test]
    fn records_single_and_multi_shot_catalogs_and_selects_diverse_buckets() {
        let dir = init_temp_git("catalog-diversity");
        let ss = single_shot_desc("touch_file");
        let ok_out = serde_json::json!({
            "exit_code": 0,
            "stdout": "",
            "stderr": "",
            "truncated": false,
            "timed_out": false,
            "command": "touch a.txt"
        });

        // 15 identical happy-path invocations
        for _ in 0..15 {
            record_wizard_example(RecordWizardExampleInput {
                repo_root: &dir,
                descriptor: &ss,
                instructions: "Touch path.",
                role: Role::ToolExecutor,
                cwd: Some(&dir),
                git_head: None,
                started_at: "2026-12-25T16:00:00Z".to_owned(),
                finished_at: "2026-12-25T16:00:01Z".to_owned(),
                duration_ms: 100,
                args: &serde_json::json!({ "path": "a.txt" }),
                result: Ok(&ok_out),
                workspace_diff: None,
            })
            .unwrap();
        }

        // 1 invocation with optional field + file diff
        let opt_out = serde_json::json!({
            "exit_code": 0,
            "stdout": "",
            "stderr": "",
            "truncated": false,
            "timed_out": false,
            "command": "touch b.rs"
        });
        let opt_ex = record_wizard_example(RecordWizardExampleInput {
            repo_root: &dir,
            descriptor: &ss,
            instructions: "Touch path.",
            role: Role::ToolExecutor,
            cwd: Some(&dir),
            git_head: None,
            started_at: "2026-12-25T16:00:02Z".to_owned(),
            finished_at: "2026-12-25T16:00:03Z".to_owned(),
            duration_ms: 120,
            args: &serde_json::json!({ "path": "b.rs", "mode": "0644" }),
            result: Ok(&opt_out),
            workspace_diff: Some(WizardWorkspaceDiff {
                changed_files: vec![WizardChangedFile {
                    path: "b.rs".to_owned(),
                    kind: WizardFileChangeKind::Created,
                }],
                diff_patch: "--- /dev/null\n+++ b/b.rs\n".to_owned(),
                diff_truncated: false,
            }),
        })
        .unwrap();

        // 1 non-zero exit invocation
        let err_out = serde_json::json!({
            "exit_code": 1,
            "stdout": "",
            "stderr": "permission denied",
            "truncated": false,
            "timed_out": false,
            "command": "touch /root/nope.txt"
        });
        let nz_ex = record_wizard_example(RecordWizardExampleInput {
            repo_root: &dir,
            descriptor: &ss,
            instructions: "Touch path.",
            role: Role::ToolExecutor,
            cwd: Some(&dir),
            git_head: None,
            started_at: "2026-12-25T16:00:04Z".to_owned(),
            finished_at: "2026-12-25T16:00:05Z".to_owned(),
            duration_ms: 80,
            args: &serde_json::json!({ "path": "/root/nope.txt" }),
            result: Ok(&err_out),
            workspace_diff: None,
        })
        .unwrap();

        // 1 ToolError invocation
        let tool_err = ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "missing path".to_owned(),
        };
        record_wizard_example(RecordWizardExampleInput {
            repo_root: &dir,
            descriptor: &ss,
            instructions: "Touch path.",
            role: Role::ToolExecutor,
            cwd: Some(&dir),
            git_head: None,
            started_at: "2026-12-25T16:00:06Z".to_owned(),
            finished_at: "2026-12-25T16:00:07Z".to_owned(),
            duration_ms: 50,
            args: &serde_json::json!({}),
            result: Err(&tool_err),
            workspace_diff: None,
        })
        .unwrap();

        // Multi-shot wizard record
        let ms = multi_shot_desc("inspect_and_update");
        let ms_out = serde_json::json!({
            "backend": "multi_shot_wizard",
            "turns": 3,
            "steps": [
                {
                    "tool": "read_file",
                    "args": { "path": "tracked.txt" },
                    "status": "ok"
                },
                {
                    "tool": "bash",
                    "args": { "command": "printf 'x\\n' > tracked.txt" },
                    "status": "ok",
                    "exit_code": 0
                }
            ],
            "summary": "Updated tracked.txt"
        });
        record_wizard_example(RecordWizardExampleInput {
            repo_root: &dir,
            descriptor: &ms,
            instructions: "Read then edit.",
            role: Role::ToolExecutor,
            cwd: Some(&dir),
            git_head: None,
            started_at: "2026-12-25T16:00:08Z".to_owned(),
            finished_at: "2026-12-25T16:00:09Z".to_owned(),
            duration_ms: 200,
            args: &serde_json::json!({ "path": "tracked.txt" }),
            result: Ok(&ms_out),
            workspace_diff: None,
        })
        .unwrap();

        let listed = list_wizard_examples(&ListWizardExamplesArgs {
            root: dir.to_string_lossy().into_owned(),
            wizard_name: Some("touch_file".to_owned()),
            spec_hash: None,
            outcome: None,
            only_latest_spec: false,
            include_examples: true,
            max_examples: Some(4),
        })
        .unwrap();
        assert_eq!(listed.wizards.len(), 2);
        assert_eq!(listed.wizards[0].wizard_name, "touch_file");
        assert_eq!(listed.wizards[0].total_invocations, 18);

        let catalog = listed.catalog.unwrap();
        assert_eq!(catalog.total_invocations, 18);
        assert_eq!(catalog.succeeded_count, 16);
        assert_eq!(catalog.failed_count, 2);
        assert_eq!(catalog.buckets.len(), 4);
        assert_eq!(catalog.side_effect_summary.invocations_with_file_changes, 1);
        assert_eq!(
            catalog.side_effect_summary.invocations_without_file_changes,
            17
        );
        assert_eq!(
            catalog.side_effect_summary.touched_extensions.get("rs"),
            Some(&1)
        );
        assert_eq!(catalog.command_templates[0].template, "touch <path>");
        assert_eq!(catalog.observed_input_fields["path"].present_count, 17);
        assert_eq!(catalog.observed_input_fields["mode"].present_count, 1);
        assert_eq!(catalog.error_modes.len(), 2);

        // Diverse selection returns 1 from each of the 4 distinct buckets!
        let bucket_keys: BTreeSet<&str> = listed
            .examples
            .iter()
            .map(|e| e.bucket_key.as_str())
            .collect();
        assert_eq!(bucket_keys.len(), 4);
        assert!(listed.examples.iter().any(|e| e.id == opt_ex.id));
        assert!(listed.examples.iter().any(|e| e.id == nz_ex.id));

        let fetched = get_wizard_example(&GetWizardExampleArgs {
            root: dir.to_string_lossy().into_owned(),
            wizard_name: "touch_file".to_owned(),
            example_id: opt_ex.id.clone(),
        })
        .unwrap();
        assert_eq!(fetched.example.id, opt_ex.id);
        assert_eq!(
            fetched.spec.unwrap().instructions,
            "Touch path."
        );

        let ms_listed = list_wizard_examples(&ListWizardExamplesArgs {
            root: dir.to_string_lossy().into_owned(),
            wizard_name: Some("inspect_and_update".to_owned()),
            spec_hash: None,
            outcome: None,
            only_latest_spec: false,
            include_examples: true,
            max_examples: Some(5),
        })
        .unwrap();
        let ms_cat = ms_listed.catalog.unwrap();
        assert_eq!(
            ms_cat.subtool_patterns[0].sequence,
            vec!["read_file", "bash"]
        );
        assert_eq!(ms_listed.examples[0].commands.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn workspace_diff_isolates_invocation_changes_and_survives_git_reset() {
        let dir = init_temp_git("diff-and-reset");
        // Create pre-existing dirty change that must NOT be attributed to this invocation.
        fs::write(dir.join("dirty.txt"), "pre-existing\n").unwrap();

        let snap = capture_pre_invocation(&dir, true);
        assert!(snap.git_head.is_some());

        // Invocation modifies tracked.txt and creates new_file.txt.
        fs::write(dir.join("tracked.txt"), "updated\n").unwrap();
        fs::write(dir.join("new_file.txt"), "brand new\n").unwrap();

        let diff = compute_workspace_diff(&dir, &snap).unwrap();
        let paths: BTreeSet<&str> = diff
            .changed_files
            .iter()
            .map(|f| f.path.as_str())
            .collect();
        assert!(paths.contains("tracked.txt"));
        assert!(paths.contains("new_file.txt"));
        assert!(!paths.contains("dirty.txt"));
        assert!(diff.diff_patch.contains("-hello"));
        assert!(diff.diff_patch.contains("+updated"));
        assert!(diff.diff_patch.contains("+brand new"));

        // Record wizard example and verify git worktree remains clean.
        let desc = single_shot_desc("touch_file");
        let ok_out = serde_json::json!({
            "exit_code": 0,
            "command": "touch new_file.txt"
        });
        let saved = record_wizard_example(RecordWizardExampleInput {
            repo_root: &dir,
            descriptor: &desc,
            instructions: "Touch path.",
            role: Role::ToolExecutor,
            cwd: Some(&dir),
            git_head: snap.git_head,
            started_at: now_timestamp(),
            finished_at: now_timestamp(),
            duration_ms: 15,
            args: &serde_json::json!({ "path": "new_file.txt" }),
            result: Ok(&ok_out),
            workspace_diff: Some(diff),
        })
        .unwrap();

        // Remove unrelated code edits so only gitignore check matters, then verify status is clean.
        fs::write(dir.join("dirty.txt"), "initial\n").unwrap();
        fs::write(dir.join("tracked.txt"), "hello\n").unwrap();
        fs::remove_file(dir.join("new_file.txt")).unwrap();
        assert_eq!(ticket_git::worktree_status(&dir).unwrap(), "");

        // Simulate ticket open -> action commit -> revert (`git reset --hard` + `git clean -fd`).
        let ticket_id = "20261225T160000Z-abcdef";
        fs::create_dir_all(dir.join(".droska/tickets")).unwrap();
        fs::write(dir.join(format!(".droska/tickets/{ticket_id}.md")), "body").unwrap();
        let open_sha = ticket_git::commit_open(&dir, ticket_id, "Open", "open").unwrap();
        let pre_action = ticket_git::head_sha(&dir).unwrap();
        fs::write(dir.join("action.txt"), "temp\n").unwrap();
        ticket_git::commit_action_since(&dir, ticket_id, &pre_action).unwrap();
        ticket_git::reset_to_open_commit(&dir, &open_sha, ticket_id).unwrap();

        // Recorded example survives revert and worktree stays clean.
        assert_eq!(ticket_git::worktree_status(&dir).unwrap(), "");
        let fetched = get_wizard_example(&GetWizardExampleArgs {
            root: dir.to_string_lossy().into_owned(),
            wizard_name: "touch_file".to_owned(),
            example_id: saved.id,
        })
        .unwrap();
        assert_eq!(fetched.example.wizard_name, "touch_file");

        let _ = fs::remove_dir_all(&dir);
    }
}
