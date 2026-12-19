use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use droska_protocol::{
    Role, RustDiagnostic, RustDiagnosticsArgs, RustDiagnosticsOutput, RustFindReferencesArgs,
    RustFindReferencesOutput, RustLocation, RustRenameSymbolArgs, RustRenameSymbolOutput,
    ToolError, ToolErrorCode,
};
use serde_json::{Value, json};

use crate::{map_io_error, resolve_non_empty_path, validate_write_target, write_bytes_atomic};

const LSP_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

pub const DEFAULT_MAX_DIAGNOSTICS: usize = 50;

/// Run `cargo check --message-format=json` and return structured compiler diagnostics.
pub fn rust_diagnostics(args: &RustDiagnosticsArgs) -> Result<RustDiagnosticsOutput, ToolError> {
    let root = resolve_non_empty_path(&args.root)?;
    let max_diags = args.max_diagnostics.unwrap_or(DEFAULT_MAX_DIAGNOSTICS).max(1);

    let mut cmd = Command::new("cargo");
    cmd.current_dir(&root)
        .args(["check", "--message-format=json", "--color=never"]);
    if let Some(ref pkg) = args.package
        && !pkg.trim().is_empty()
    {
        cmd.args(["-p", pkg]);
    }
    if args.all_targets {
        cmd.arg("--all-targets");
    }

    let out = cmd.output().map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to run cargo check: {err}"),
    })?;

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut diagnostics = Vec::new();
    let mut total_diagnostics = 0usize;

    for line in stdout.lines() {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if val.get("reason").and_then(Value::as_str) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = val.get("message") else {
            continue;
        };
        let level = msg
            .get("level")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        if level != "error" && level != "warning" {
            continue;
        }
        total_diagnostics += 1;
        if diagnostics.len() >= max_diags {
            continue;
        }
        let code = msg
            .get("code")
            .and_then(|c| c.get("code"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let message = msg
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let primary_span = msg
            .get("spans")
            .and_then(Value::as_array)
            .and_then(|spans| {
                spans
                    .iter()
                    .find(|s| s.get("is_primary").and_then(Value::as_bool) == Some(true))
                    .or_else(|| spans.first())
            });
        let file = primary_span
            .and_then(|s| s.get("file_name"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let line_num = primary_span
            .and_then(|s| s.get("line_start"))
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        let col_num = primary_span
            .and_then(|s| s.get("column_start"))
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        let rendered = msg
            .get("rendered")
            .and_then(Value::as_str)
            .map(|s| s.trim_end().to_owned());

        diagnostics.push(RustDiagnostic {
            level,
            code,
            message,
            file,
            line: line_num,
            col: col_num,
            rendered,
        });
    }

    if !out.status.success() && diagnostics.is_empty() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let trimmed = stderr.trim();
        if !trimmed.is_empty() {
            total_diagnostics = 1;
            diagnostics.push(RustDiagnostic {
                level: "error".to_owned(),
                code: None,
                message: trimmed.to_owned(),
                file: None,
                line: None,
                col: None,
                rendered: Some(trimmed.to_owned()),
            });
        }
    }

    Ok(RustDiagnosticsOutput {
        root: root.to_string_lossy().into_owned(),
        success: out.status.success(),
        total_diagnostics,
        truncated: total_diagnostics > diagnostics.len(),
        diagnostics,
    })
}

fn path_to_file_uri(path: &Path) -> Result<String, ToolError> {
    let abs = fs::canonicalize(path).map_err(|err| map_io_error(err, path))?;
    Ok(format!("file://{}", abs.to_string_lossy()))
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn file_uri_to_path(uri: &str) -> PathBuf {
    let stripped = uri.strip_prefix("file://").unwrap_or(uri);
    PathBuf::from(percent_decode(stripped))
}

fn read_lsp_message(stdout: &mut BufReader<std::process::ChildStdout>) -> Result<Value, ToolError> {
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = stdout.read_line(&mut line).map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed reading rust-analyzer header: {err}"),
        })?;
        if n == 0 {
            return Err(ToolError {
                code: ToolErrorCode::IoError,
                message: "rust-analyzer closed stdout unexpectedly (ensure `rustup component add rust-analyzer` is installed)".to_owned(),
            });
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(val) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            content_length = val.trim().parse::<usize>().ok();
        }
    }
    let len = content_length.ok_or_else(|| ToolError {
        code: ToolErrorCode::IoError,
        message: "missing Content-Length header from rust-analyzer".to_owned(),
    })?;
    let mut buf = vec![0u8; len];
    stdout.read_exact(&mut buf).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed reading rust-analyzer body: {err}"),
    })?;
    serde_json::from_slice(&buf).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("invalid JSON from rust-analyzer: {err}"),
    })
}

/// Minimal stdio LSP client for `rust-analyzer`.
pub struct RustAnalyzerClient {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<Result<Value, ToolError>>,
    next_id: i64,
}

impl Drop for RustAnalyzerClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl RustAnalyzerClient {
    pub fn start(root: &Path) -> Result<Self, ToolError> {
        let mut child = Command::new("rust-analyzer")
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| ToolError {
                code: ToolErrorCode::IoError,
                message: format!(
                    "failed to spawn rust-analyzer (install via `rustup component add rust-analyzer`): {err}"
                ),
            })?;
        let stdin = child.stdin.take().ok_or_else(|| ToolError {
            code: ToolErrorCode::IoError,
            message: "failed to capture rust-analyzer stdin".to_owned(),
        })?;
        let stdout = child.stdout.take().ok_or_else(|| ToolError {
            code: ToolErrorCode::IoError,
            message: "failed to capture rust-analyzer stdout".to_owned(),
        })?;
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let msg = read_lsp_message(&mut reader);
                let stop = msg.is_err();
                if tx.send(msg).is_err() || stop {
                    break;
                }
            }
        });

        let mut client = Self {
            child,
            stdin,
            rx,
            next_id: 1,
        };
        let root_uri = path_to_file_uri(root)?;
        let _ = client.request(
            "initialize",
            json!({
                "processId": std::process::id(),
                "rootUri": root_uri,
                "capabilities": {
                    "workspace": { "workspaceEdit": { "documentChanges": true } },
                    "textDocument": {
                        "references": {},
                        "rename": { "prepareSupport": false }
                    }
                }
            }),
        )?;
        client.notify("initialized", json!({}))?;
        Ok(client)
    }

    fn send_message(&mut self, payload: &Value) -> Result<(), ToolError> {
        let body = serde_json::to_string(payload).map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to serialize LSP payload: {err}"),
        })?;
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        self.stdin
            .write_all(header.as_bytes())
            .and_then(|_| self.stdin.write_all(body.as_bytes()))
            .and_then(|_| self.stdin.flush())
            .map_err(|err| ToolError {
                code: ToolErrorCode::IoError,
                message: format!("failed to write to rust-analyzer stdin: {err}"),
            })
    }

    fn read_message(&mut self) -> Result<Value, ToolError> {
        match self.rx.recv_timeout(LSP_REQUEST_TIMEOUT) {
            Ok(res) => res,
            Err(RecvTimeoutError::Timeout) => {
                let _ = self.child.kill();
                let _ = self.child.wait();
                Err(ToolError {
                    code: ToolErrorCode::IoError,
                    message: format!(
                        "rust-analyzer request timed out after {}s",
                        LSP_REQUEST_TIMEOUT.as_secs()
                    ),
                })
            }
            Err(RecvTimeoutError::Disconnected) => Err(ToolError {
                code: ToolErrorCode::IoError,
                message: "rust-analyzer reader disconnected unexpectedly".to_owned(),
            }),
        }
    }

    pub fn notify(&mut self, method: &str, params: Value) -> Result<(), ToolError> {
        self.send_message(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }))
    }

    pub fn request(&mut self, method: &str, params: Value) -> Result<Value, ToolError> {
        let id = self.next_id;
        self.next_id += 1;
        self.send_message(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))?;
        loop {
            let msg = self.read_message()?;
            if let Some(req_id) = msg.get("id")
                && msg.get("method").is_some()
            {
                let _ = self.send_message(&json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": Value::Null,
                }));
                continue;
            }
            if msg.get("id").and_then(Value::as_i64) == Some(id) {
                if let Some(err) = msg.get("error") {
                    return Err(ToolError {
                        code: ToolErrorCode::IoError,
                        message: format!("rust-analyzer {method} error: {err}"),
                    });
                }
                return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
            }
        }
    }

    pub fn open_file(&mut self, file_path: &Path) -> Result<String, ToolError> {
        let uri = path_to_file_uri(file_path)?;
        let text = fs::read_to_string(file_path).map_err(|err| map_io_error(err, file_path))?;
        self.notify(
            "textDocument/didOpen",
            json!({
                "textDocument": {
                    "uri": uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": text,
                }
            }),
        )?;
        Ok(uri)
    }

    pub fn shutdown(mut self) {
        let _ = self.request("shutdown", Value::Null);
        let _ = self.notify("exit", Value::Null);
        let _ = self.child.wait();
    }
}

/// Convert 1-based `(line, col)` to 0-based LSP position.
fn to_lsp_pos(line: usize, col: usize) -> Value {
    json!({
        "line": line.saturating_sub(1),
        "character": col.saturating_sub(1),
    })
}

/// Find semantic references to the symbol at `(file, line, col)` via `rust-analyzer`.
pub fn rust_find_references(
    args: &RustFindReferencesArgs,
) -> Result<RustFindReferencesOutput, ToolError> {
    let root = resolve_non_empty_path(&args.root)?;
    let file_path = resolve_non_empty_path(&args.file)?;
    let mut client = RustAnalyzerClient::start(&root)?;
    let uri = client.open_file(&file_path)?;
    let res = client.request(
        "textDocument/references",
        json!({
            "textDocument": { "uri": uri },
            "position": to_lsp_pos(args.line, args.col),
            "context": { "includeDeclaration": args.include_declaration },
        }),
    )?;
    client.shutdown();

    let mut references = Vec::new();
    if let Some(arr) = res.as_array() {
        for loc in arr {
            let Some(u) = loc.get("uri").and_then(Value::as_str) else {
                continue;
            };
            let range = &loc["range"];
            let start = &range["start"];
            let end = &range["end"];
            references.push(RustLocation {
                file: file_uri_to_path(u).to_string_lossy().into_owned(),
                line: start["line"].as_u64().unwrap_or(0) as usize + 1,
                col: start["character"].as_u64().unwrap_or(0) as usize + 1,
                end_line: end["line"].as_u64().unwrap_or(0) as usize + 1,
                end_col: end["character"].as_u64().unwrap_or(0) as usize + 1,
            });
        }
    }

    Ok(RustFindReferencesOutput {
        root: root.to_string_lossy().into_owned(),
        references,
    })
}

#[derive(Debug, Clone)]
struct TextEdit {
    start_line: usize,
    start_col: usize,
    end_line: usize,
    end_col: usize,
    new_text: String,
}

fn line_col_to_byte_offset(text: &str, line: usize, col: usize) -> usize {
    let mut cur_line = 0usize;
    let mut line_start = 0usize;
    for (idx, ch) in text.char_indices() {
        if cur_line == line {
            break;
        }
        if ch == '\n' {
            cur_line += 1;
            line_start = idx + 1;
        }
    }
    if cur_line < line {
        return text.len();
    }
    let slice = &text[line_start..];
    let mut utf16_col = 0usize;
    for (rel_idx, ch) in slice.char_indices() {
        if utf16_col >= col || ch == '\n' {
            return line_start + rel_idx;
        }
        utf16_col += ch.len_utf16();
    }
    text.len()
}

/// Apply an LSP `WorkspaceEdit` JSON value (`documentChanges` or `changes`) to disk.
pub fn apply_workspace_edit(edit: &Value) -> Result<(Vec<String>, usize), ToolError> {
    apply_workspace_edit_checked(edit, Role::Human, None)
}

/// Apply an LSP `WorkspaceEdit` JSON value after validating targets and non-overlapping spans.
pub fn apply_workspace_edit_checked(
    edit: &Value,
    role: Role,
    cwd: Option<&Path>,
) -> Result<(Vec<String>, usize), ToolError> {
    let mut per_file: BTreeMap<PathBuf, Vec<TextEdit>> = BTreeMap::new();

    let push_edits = |map: &mut BTreeMap<PathBuf, Vec<TextEdit>>, uri: &str, arr: &[Value]| {
        let path = file_uri_to_path(uri);
        let entry = map.entry(path).or_default();
        for te in arr {
            let start = &te["range"]["start"];
            let end = &te["range"]["end"];
            let Some(new_text) = te.get("newText").and_then(Value::as_str) else {
                continue;
            };
            entry.push(TextEdit {
                start_line: start["line"].as_u64().unwrap_or(0) as usize,
                start_col: start["character"].as_u64().unwrap_or(0) as usize,
                end_line: end["line"].as_u64().unwrap_or(0) as usize,
                end_col: end["character"].as_u64().unwrap_or(0) as usize,
                new_text: new_text.to_owned(),
            });
        }
    };

    if let Some(doc_changes) = edit.get("documentChanges").and_then(Value::as_array) {
        for dc in doc_changes {
            if let (Some(uri), Some(arr)) = (
                dc.get("textDocument")
                    .and_then(|td| td.get("uri"))
                    .and_then(Value::as_str),
                dc.get("edits").and_then(Value::as_array),
            ) {
                push_edits(&mut per_file, uri, arr);
            }
        }
    } else if let Some(changes) = edit.get("changes").and_then(Value::as_object) {
        for (uri, edits_val) in changes {
            if let Some(arr) = edits_val.as_array() {
                push_edits(&mut per_file, uri, arr);
            }
        }
    }

    // Validate all targets and compute all updated contents in memory before touching disk.
    let mut staged: Vec<(PathBuf, String)> = Vec::with_capacity(per_file.len());
    let mut edits_applied = 0usize;

    for (raw_path, mut edits) in per_file {
        let path = validate_write_target(&raw_path, role, cwd)?;
        let mut content = fs::read_to_string(&path).map_err(|err| map_io_error(err, &path))?;
        edits.sort_by(|a, b| {
            b.start_line
                .cmp(&a.start_line)
                .then_with(|| b.start_col.cmp(&a.start_col))
        });
        let mut prev_start = usize::MAX;
        for te in &edits {
            let start = line_col_to_byte_offset(&content, te.start_line, te.start_col);
            let end = line_col_to_byte_offset(&content, te.end_line, te.end_col);
            if start > end {
                return Err(ToolError {
                    code: ToolErrorCode::InvalidData,
                    message: format!("invalid LSP edit span (start > end) in {}", path.display()),
                });
            }
            if end > prev_start {
                return Err(ToolError {
                    code: ToolErrorCode::InvalidData,
                    message: format!("overlapping LSP edit spans in {}", path.display()),
                });
            }
            content.replace_range(start..end, &te.new_text);
            prev_start = start;
            edits_applied += 1;
        }
        staged.push((path, content));
    }

    let mut files_modified = Vec::with_capacity(staged.len());
    for (path, content) in staged {
        write_bytes_atomic(&path, content.as_bytes())?;
        files_modified.push(path.to_string_lossy().into_owned());
    }

    Ok((files_modified, edits_applied))
}

/// Semantically rename the Rust symbol at `(file, line, col)` to `new_name` via `rust-analyzer`.
pub fn rust_rename_symbol(args: &RustRenameSymbolArgs) -> Result<RustRenameSymbolOutput, ToolError> {
    rust_rename_symbol_in(args, Role::Human, None)
}

/// Semantically rename the Rust symbol enforcing write boundaries for `role` and `cwd`.
pub fn rust_rename_symbol_in(
    args: &RustRenameSymbolArgs,
    role: Role,
    cwd: Option<&Path>,
) -> Result<RustRenameSymbolOutput, ToolError> {
    if args.new_name.trim().is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "new_name must not be empty".to_owned(),
        });
    }
    let root = resolve_non_empty_path(&args.root)?;
    let file_path = resolve_non_empty_path(&args.file)?;
    let mut client = RustAnalyzerClient::start(&root)?;
    let uri = client.open_file(&file_path)?;
    let edit = client.request(
        "textDocument/rename",
        json!({
            "textDocument": { "uri": uri },
            "position": to_lsp_pos(args.line, args.col),
            "newName": args.new_name,
        }),
    )?;
    client.shutdown();

    let (files_modified, edits_applied) = apply_workspace_edit_checked(&edit, role, cwd)?;
    Ok(RustRenameSymbolOutput {
        root: root.to_string_lossy().into_owned(),
        new_name: args.new_name.clone(),
        files_modified,
        edits_applied,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_workspace_edit_updates_multiple_spans_in_reverse_order() {
        let dir = std::env::temp_dir().join(format!(
            "droska-rust-lsp-edit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("lib.rs");
        fs::write(&file, "fn old_fn() {}\nfn caller() { old_fn(); }\n").unwrap();
        let uri = path_to_file_uri(&file).unwrap();

        let edit = json!({
            "changes": {
                uri: [
                    {
                        "range": { "start": { "line": 0, "character": 3 }, "end": { "line": 0, "character": 9 } },
                        "newText": "new_fn"
                    },
                    {
                        "range": { "start": { "line": 1, "character": 14 }, "end": { "line": 1, "character": 20 } },
                        "newText": "new_fn"
                    }
                ]
            }
        });

        let (files, count) = apply_workspace_edit(&edit).unwrap();
        assert_eq!(count, 2);
        assert_eq!(files.len(), 1);
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "fn new_fn() {}\nfn caller() { new_fn(); }\n"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rust_diagnostics_reports_structured_cargo_check_errors() {
        let dir = std::env::temp_dir().join(format!(
            "droska-rust-diag-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"diag_sample\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(dir.join("src/lib.rs"), "pub fn bad() -> i32 { \"oops\" }\n").unwrap();

        let out = rust_diagnostics(&RustDiagnosticsArgs {
            root: dir.to_string_lossy().into_owned(),
            package: None,
            all_targets: false,
            max_diagnostics: Some(10),
        })
        .unwrap();
        assert!(!out.success);
        assert!(out.total_diagnostics >= 1);
        assert_eq!(out.diagnostics[0].level, "error");
        assert_eq!(out.diagnostics[0].code.as_deref(), Some("E0308"));
        assert_eq!(out.diagnostics[0].line, Some(1));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lsp_uri_decoding_non_duplication_and_overlap_rejection() {
        assert_eq!(
            file_uri_to_path("file:///tmp/my%20dir/caf%C3%A9.rs"),
            PathBuf::from("/tmp/my dir/café.rs")
        );

        let dir = std::env::temp_dir().join(format!(
            "droska-rust-lsp-dups-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("lib.rs");
        fs::write(&file, "fn old_fn() {}\n").unwrap();
        let uri = path_to_file_uri(&file).unwrap();

        let single_edit = json!([{
            "range": { "start": { "line": 0, "character": 3 }, "end": { "line": 0, "character": 9 } },
            "newText": "new_fn"
        }]);
        let both = json!({
            "changes": { uri.clone(): single_edit.clone() },
            "documentChanges": [{ "textDocument": { "uri": uri.clone() }, "edits": single_edit }]
        });
        let (_, count) = apply_workspace_edit(&both).unwrap();
        assert_eq!(count, 1);
        assert_eq!(fs::read_to_string(&file).unwrap(), "fn new_fn() {}\n");

        let overlap = json!({
            "changes": {
                uri: [
                    { "range": { "start": { "line": 0, "character": 3 }, "end": { "line": 0, "character": 9 } }, "newText": "a" },
                    { "range": { "start": { "line": 0, "character": 6 }, "end": { "line": 0, "character": 11 } }, "newText": "b" }
                ]
            }
        });
        let err = apply_workspace_edit(&overlap).unwrap_err();
        assert_eq!(err.code, ToolErrorCode::InvalidData);

        let _ = fs::remove_dir_all(&dir);
    }
}
