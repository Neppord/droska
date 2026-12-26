use droska_protocol::{ReadFileArgs, ReadFileOutput, ToolCall, ToolOutput, WriteFileArgs};
#[cfg(target_arch = "wasm32")]
use droska_ui_proto::CursorActionsRequest;
use droska_ui_proto::{
    CursorActionsJobState, CursorActionsJobStatus, CursorInterviewJobState,
    CursorInterviewRequest, CursorToolSuggestion, ToolJobState,
};
use leptos::html::{Div, Textarea};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::format::{LINE_PAGE_SIZE, format_bytes};
use crate::highlight::{Language, Token, detect_language, highlight_lines};

const MAX_EDITABLE_BYTES: u64 = 2 * 1024 * 1024;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
const EDITOR_LINE_HEIGHT_PX: i32 = 20;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
const CURSOR_DEBOUNCE_MS: u64 = 650;
const CURSOR_POLL_MS: u64 = 300;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
const CURSOR_BUSY_RETRY_MS: u64 = 2500;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
const MAX_BUSY_RETRIES: u8 = 6;
const MAX_TOOL_RESULT_PREVIEW_BYTES: usize = 12 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CursorPosition {
    pub line: usize,
    pub col: usize,
    pub sel_end_line: usize,
    pub sel_end_col: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolJumpLocation {
    pub file: String,
    pub line: usize,
    pub col: Option<usize>,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActionExecState {
    Running {
        tool: String,
        phase: String,
        elapsed_ms: u64,
        thinking_preview: String,
        stream_preview: String,
        logs: Vec<String>,
    },
    Succeeded {
        tool: String,
        is_write: bool,
        elapsed_ms: u64,
        summary: String,
        logs: Vec<String>,
        raw_json: String,
        jumps: Vec<ToolJumpLocation>,
    },
    Failed {
        tool: String,
        elapsed_ms: u64,
        error: String,
        logs: Vec<String>,
    },
}

fn format_elapsed(ms: u64) -> String {
    if ms < 1000 {
        format!("{ms}ms")
    } else {
        format!("{:.1}s", ms as f64 / 1000.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterviewMessage {
    pub is_user: bool,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterviewSessionView {
    pub session_id: Option<String>,
    pub job_id: Option<String>,
    pub tool: String,
    pub is_write: bool,
    pub invocation_preview: String,
    pub file_path: String,
    pub line: usize,
    pub col: usize,
    pub messages: Vec<InterviewMessage>,
    pub running: bool,
    pub phase: String,
    pub thinking_preview: String,
    pub stream_preview: String,
    pub prepared_args: Option<serde_json::Value>,
    pub error: Option<String>,
}

/// Convert a UTF-16 offset inside `text` to 1-based `(line, utf16_col)`.
pub fn utf16_offset_to_line_col(text: &str, utf16_offset: usize) -> (usize, usize) {
    let mut line = 1usize;
    let mut col = 1usize;
    let mut consumed = 0usize;
    for ch in text.chars() {
        if consumed >= utf16_offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += ch.len_utf16();
        }
        consumed += ch.len_utf16();
    }
    (line, col)
}

/// Split an invocation preview into plain text and `<placeholder>` segments for highlighting.
pub fn split_preview_placeholders(preview: &str) -> Vec<(String, bool)> {
    let mut parts = Vec::new();
    let mut cursor = 0usize;
    let bytes = preview.as_bytes();
    while cursor < bytes.len() {
        let Some(rel_open) = preview[cursor..].find('<') else {
            parts.push((preview[cursor..].to_owned(), false));
            break;
        };
        let open_idx = cursor + rel_open;
        let Some(rel_close) = preview[open_idx + 1..].find('>') else {
            parts.push((preview[cursor..].to_owned(), false));
            break;
        };
        let close_idx = open_idx + 1 + rel_close;
        let inner = &preview[open_idx + 1..close_idx];
        let valid_placeholder = !inner.is_empty()
            && !inner.contains('<')
            && !inner.chars().any(char::is_whitespace);
        if valid_placeholder {
            if open_idx > cursor {
                parts.push((preview[cursor..open_idx].to_owned(), false));
            }
            parts.push((preview[open_idx..=close_idx].to_owned(), true));
            cursor = close_idx + 1;
        } else {
            parts.push((preview[cursor..=open_idx].to_owned(), false));
            cursor = open_idx + 1;
        }
    }
    parts
}

/// Extract clickable file/line jump locations from supported tool outputs.
pub fn extract_jump_locations(tool: &str, output: &serde_json::Value) -> Vec<ToolJumpLocation> {
    let mut jumps = Vec::new();
    match tool {
        "rust__find_references" => {
            if let Some(refs) = output.get("references").and_then(serde_json::Value::as_array) {
                for r in refs {
                    let Some(file) = r.get("file").and_then(serde_json::Value::as_str) else {
                        continue;
                    };
                    let Some(line) = r.get("line").and_then(serde_json::Value::as_u64) else {
                        continue;
                    };
                    let col = r.get("col").and_then(serde_json::Value::as_u64).map(|c| c as usize);
                    let snippet = r
                        .get("line_text")
                        .or_else(|| r.get("preview"))
                        .and_then(serde_json::Value::as_str)
                        .map(str::trim)
                        .unwrap_or("");
                    let loc = match col {
                        Some(c) => format!("{file}:{line}:{c}"),
                        None => format!("{file}:{line}"),
                    };
                    let label = if snippet.is_empty() {
                        loc
                    } else {
                        format!("{loc} — {snippet}")
                    };
                    jumps.push(ToolJumpLocation {
                        file: file.to_owned(),
                        line: line as usize,
                        col,
                        label,
                    });
                }
            }
        }
        "rust__diagnostics" => {
            if let Some(diags) = output.get("diagnostics").and_then(serde_json::Value::as_array) {
                for d in diags {
                    let Some(file) = d.get("file").and_then(serde_json::Value::as_str) else {
                        continue;
                    };
                    let Some(line) = d.get("line").and_then(serde_json::Value::as_u64) else {
                        continue;
                    };
                    let col = d.get("col").and_then(serde_json::Value::as_u64).map(|c| c as usize);
                    let level = d
                        .get("level")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("diag");
                    let msg = d
                        .get("message")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    jumps.push(ToolJumpLocation {
                        file: file.to_owned(),
                        line: line as usize,
                        col,
                        label: format!("[{level}] {file}:{line} — {msg}"),
                    });
                }
            }
        }
        _ => {}
    }
    jumps
}

fn summarize_tool_output(tool: &str, output: &serde_json::Value) -> String {
    if let Some(summary) = output
        .get("summary")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return summary.trim().to_owned();
    }
    match tool {
        "rust__find_references" => {
            let count = output
                .get("references")
                .and_then(serde_json::Value::as_array)
                .map_or(0, Vec::len);
            format!("{count} reference(s) found")
        }
        "rust__diagnostics" => {
            let count = output
                .get("total_diagnostics")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or_else(|| {
                    output
                        .get("diagnostics")
                        .and_then(serde_json::Value::as_array)
                        .map_or(0, Vec::len) as u64
                });
            format!("{count} diagnostic(s)")
        }
        "rust__rename_symbol" => {
            let edits = output
                .get("edits_applied")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let files = output
                .get("files_modified")
                .and_then(serde_json::Value::as_array)
                .map_or(0, Vec::len);
            format!("Renamed across {files} file(s) ({edits} edit(s))")
        }
        "python__run_doctests" => {
            let ok = output
                .get("success")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            if ok {
                "Doctests passed".to_owned()
            } else {
                "Doctests failed".to_owned()
            }
        }
        _ => "Completed".to_owned(),
    }
}

fn truncate_json_preview(val: &serde_json::Value) -> String {
    let raw = serde_json::to_string_pretty(val).unwrap_or_else(|_| val.to_string());
    if raw.len() <= MAX_TOOL_RESULT_PREVIEW_BYTES {
        return raw;
    }
    let mut end = MAX_TOOL_RESULT_PREVIEW_BYTES;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…\n[output truncated]", &raw[..end])
}

fn render_preview_with_placeholders(preview: &str) -> AnyView {
    split_preview_placeholders(preview)
        .into_iter()
        .map(|(text, is_placeholder)| {
            if is_placeholder {
                view! { <span class="cursor-placeholder">{text}</span> }.into_any()
            } else {
                view! { <span>{text}</span> }.into_any()
            }
        })
        .collect_view()
        .into_any()
}

fn cancel_cursor_actions_job(
    cursor_actions_seq: RwSignal<u64>,
    cursor_actions_job_id: RwSignal<Option<String>>,
) {
    cursor_actions_seq.set(cursor_actions_seq.get_untracked().wrapping_add(1));
    if let Some(job_id) = cursor_actions_job_id.with_untracked(Option::clone) {
        cursor_actions_job_id.set(None);
        spawn_local(async move {
            let _ = api::cancel_cursor_actions(&job_id).await;
        });
    }
}

fn cancel_interview_session(
    interview_req_seq: RwSignal<u64>,
    interview_session: RwSignal<Option<InterviewSessionView>>,
) {
    interview_req_seq.set(interview_req_seq.get_untracked().wrapping_add(1));
    if let Some(sess) = interview_session.with_untracked(Clone::clone) {
        if let Some(job_id) = sess.job_id {
            spawn_local(async move {
                let _ = api::cancel_cursor_interview(&job_id).await;
            });
        }
        if let Some(session_id) = sess.session_id {
            spawn_local(async move {
                let _ = api::clear_cursor_interview_session(&session_id).await;
            });
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Clone)]
struct CursorPollCtx {
    seq: u64,
    retries_left: u8,
    req: CursorActionsRequest,
}

#[cfg(target_arch = "wasm32")]
fn schedule_cursor_actions_poll(
    job_id: String,
    ctx: CursorPollCtx,
    cursor_actions_seq: RwSignal<u64>,
    cursor_actions_job_id: RwSignal<Option<String>>,
    cursor_actions_status: RwSignal<Option<CursorActionsJobStatus>>,
) {
        fn tick(
            job_id: String,
            seq: u64,
            retries_left: u8,
            req: CursorActionsRequest,
            cursor_actions_seq: RwSignal<u64>,
            cursor_actions_job_id: RwSignal<Option<String>>,
            cursor_actions_status: RwSignal<Option<CursorActionsJobStatus>>,
        ) {
            if cursor_actions_seq.get_untracked() != seq {
                return;
            }
            spawn_local(async move {
                match api::fetch_cursor_actions_status(&job_id).await {
                    Ok(status) => {
                        if cursor_actions_seq.get_untracked() != seq {
                            return;
                        }
                        match status.state {
                            CursorActionsJobState::Running => {
                                cursor_actions_status.set(Some(status));
                                set_timeout(
                                    move || {
                                        tick(
                                            job_id,
                                            seq,
                                            retries_left,
                                            req,
                                            cursor_actions_seq,
                                            cursor_actions_job_id,
                                            cursor_actions_status,
                                        );
                                    },
                                    std::time::Duration::from_millis(CURSOR_POLL_MS),
                                );
                            }
                            CursorActionsJobState::DeferredBusy => {
                                cursor_actions_job_id.set(None);
                                cursor_actions_status.set(Some(status));
                                if retries_left > 0 {
                                    set_timeout(
                                        move || {
                                            fire_cursor_actions_request(
                                                req,
                                                seq,
                                                retries_left - 1,
                                                cursor_actions_seq,
                                                cursor_actions_job_id,
                                                cursor_actions_status,
                                            );
                                        },
                                        std::time::Duration::from_millis(CURSOR_BUSY_RETRY_MS),
                                    );
                                }
                            }
                            CursorActionsJobState::Done
                            | CursorActionsJobState::Error
                            | CursorActionsJobState::Cancelled => {
                                cursor_actions_job_id.set(None);
                                cursor_actions_status.set(Some(status));
                            }
                        }
                    }
                    Err(msg) => {
                        if cursor_actions_seq.get_untracked() != seq {
                            return;
                        }
                        cursor_actions_job_id.set(None);
                        cursor_actions_status.set(Some(CursorActionsJobStatus {
                            id: String::new(),
                            state: CursorActionsJobState::Error,
                            phase: "Error".to_owned(),
                            elapsed_ms: 0,
                            language: None,
                            symbol: None,
                            cpu_busy_pct: None,
                            note: None,
                            suggestions: Vec::new(),
                            error: Some(msg),
                        }));
                    }
                }
            });
        }

        let req_cloned = ctx.req;
        set_timeout(
            move || {
                tick(
                    job_id,
                    ctx.seq,
                    ctx.retries_left,
                    req_cloned,
                    cursor_actions_seq,
                    cursor_actions_job_id,
                    cursor_actions_status,
                );
            },
            std::time::Duration::from_millis(CURSOR_POLL_MS),
        );
}

#[cfg(target_arch = "wasm32")]
fn fire_cursor_actions_request(
    req: CursorActionsRequest,
    seq: u64,
    retries_left: u8,
    cursor_actions_seq: RwSignal<u64>,
    cursor_actions_job_id: RwSignal<Option<String>>,
    cursor_actions_status: RwSignal<Option<CursorActionsJobStatus>>,
) {
    if cursor_actions_seq.get_untracked() != seq {
        return;
    }
    spawn_local(async move {
        let req_copy = req.clone();
        match api::start_cursor_actions(&req).await {
            Ok(status) => {
                if cursor_actions_seq.get_untracked() != seq {
                    if !status.id.is_empty() {
                        let _ = api::cancel_cursor_actions(&status.id).await;
                    }
                    return;
                }
                match status.state {
                    CursorActionsJobState::Running => {
                        let id = status.id.clone();
                        cursor_actions_job_id.set(Some(id.clone()));
                        cursor_actions_status.set(Some(status));
                        schedule_cursor_actions_poll(
                            id,
                            CursorPollCtx {
                                seq,
                                retries_left,
                                req: req_copy,
                            },
                            cursor_actions_seq,
                            cursor_actions_job_id,
                            cursor_actions_status,
                        );
                    }
                    CursorActionsJobState::DeferredBusy => {
                        cursor_actions_job_id.set(None);
                        cursor_actions_status.set(Some(status));
                        if retries_left > 0 {
                            set_timeout(
                                move || {
                                    fire_cursor_actions_request(
                                        req_copy,
                                        seq,
                                        retries_left - 1,
                                        cursor_actions_seq,
                                        cursor_actions_job_id,
                                        cursor_actions_status,
                                    );
                                },
                                std::time::Duration::from_millis(CURSOR_BUSY_RETRY_MS),
                            );
                        }
                    }
                    CursorActionsJobState::Done
                    | CursorActionsJobState::Error
                    | CursorActionsJobState::Cancelled => {
                        cursor_actions_job_id.set(None);
                        cursor_actions_status.set(Some(status));
                    }
                }
            }
            Err(msg) => {
                if cursor_actions_seq.get_untracked() != seq {
                    return;
                }
                cursor_actions_job_id.set(None);
                cursor_actions_status.set(Some(CursorActionsJobStatus {
                    id: String::new(),
                    state: CursorActionsJobState::Error,
                    phase: "Error".to_owned(),
                    elapsed_ms: 0,
                    language: None,
                    symbol: None,
                    cpu_busy_pct: None,
                    note: None,
                    suggestions: Vec::new(),
                    error: Some(msg),
                }));
            }
        }
    });
}

#[derive(Clone)]
struct ToolExecCtx {
    tool_exec_seq: RwSignal<u64>,
    action_exec_state: RwSignal<Option<ActionExecState>>,
    on_file_saved: Callback<String>,
    file_path: String,
    trigger_reload: Callback<()>,
}

fn apply_tool_job_status(
    status: droska_ui_proto::ToolJobStatus,
    is_write: bool,
    seq: u64,
    ctx: ToolExecCtx,
) {
    if ctx.tool_exec_seq.get_untracked() != seq {
        return;
    }
    match status.state {
        ToolJobState::Running => {
            let job_id = status.id;
            ctx.action_exec_state.set(Some(ActionExecState::Running {
                tool: status.tool,
                phase: status.phase,
                elapsed_ms: status.elapsed_ms,
                thinking_preview: status.thinking_preview,
                stream_preview: status.stream_preview,
                logs: status.logs,
            }));
            set_timeout(
                move || {
                    poll_tool_job(job_id, is_write, seq, ctx);
                },
                std::time::Duration::from_millis(CURSOR_POLL_MS),
            );
        }
        ToolJobState::Done => {
            let val = status.result.unwrap_or(serde_json::Value::Null);
            let summary = summarize_tool_output(&status.tool, &val);
            let jumps = extract_jump_locations(&status.tool, &val);
            let raw_json = truncate_json_preview(&val);
            ctx.action_exec_state.set(Some(ActionExecState::Succeeded {
                tool: status.tool,
                is_write,
                elapsed_ms: status.elapsed_ms,
                summary,
                logs: status.logs,
                raw_json,
                jumps,
            }));
            if is_write {
                ctx.on_file_saved.run(ctx.file_path);
                ctx.trigger_reload.run(());
            }
        }
        ToolJobState::Error => {
            let error = status
                .error
                .unwrap_or_else(|| "tool execution failed".to_owned());
            ctx.action_exec_state.set(Some(ActionExecState::Failed {
                tool: status.tool,
                elapsed_ms: status.elapsed_ms,
                error,
                logs: status.logs,
            }));
        }
    }
}

fn poll_tool_job(job_id: String, is_write: bool, seq: u64, ctx: ToolExecCtx) {
    if ctx.tool_exec_seq.get_untracked() != seq {
        return;
    }
    spawn_local(async move {
        let res = api::fetch_tool_job_status(&job_id).await;
        if ctx.tool_exec_seq.get_untracked() != seq {
            return;
        }
        match res {
            Ok(status) => apply_tool_job_status(status, is_write, seq, ctx),
            Err(error) => {
                ctx.action_exec_state.update(|opt| {
                    let (tool, elapsed_ms, logs) = match opt.take() {
                        Some(ActionExecState::Running {
                            tool,
                            elapsed_ms,
                            logs,
                            ..
                        }) => (tool, elapsed_ms, logs),
                        _ => ("tool".to_owned(), 0, Vec::new()),
                    };
                    *opt = Some(ActionExecState::Failed {
                        tool,
                        elapsed_ms,
                        error,
                        logs,
                    });
                });
            }
        }
    });
}

fn spawn_tool_execution(tool: String, args: serde_json::Value, is_write: bool, ctx: ToolExecCtx) {
    let seq = ctx.tool_exec_seq.get_untracked().wrapping_add(1);
    ctx.tool_exec_seq.set(seq);
    let phase = format!("Running `{tool}`…");
    ctx.action_exec_state.set(Some(ActionExecState::Running {
        tool: tool.clone(),
        phase,
        elapsed_ms: 0,
        thinking_preview: String::new(),
        stream_preview: String::new(),
        logs: Vec::new(),
    }));
    spawn_local(async move {
        let res = api::start_tool_job(&tool, args).await;
        if ctx.tool_exec_seq.get_untracked() != seq {
            return;
        }
        match res {
            Ok(status) => apply_tool_job_status(status, is_write, seq, ctx),
            Err(error) => {
                ctx.action_exec_state.set(Some(ActionExecState::Failed {
                    tool,
                    elapsed_ms: 0,
                    error,
                    logs: Vec::new(),
                }));
            }
        }
    });
}

fn start_interview_poll(
    job_id: String,
    seq: u64,
    interview_req_seq: RwSignal<u64>,
    interview_session: RwSignal<Option<InterviewSessionView>>,
    on_ready_exec: Callback<(String, serde_json::Value, bool)>,
) {
    fn tick(
        job_id: String,
        seq: u64,
        interview_req_seq: RwSignal<u64>,
        interview_session: RwSignal<Option<InterviewSessionView>>,
        on_ready_exec: Callback<(String, serde_json::Value, bool)>,
    ) {
        if interview_req_seq.get_untracked() != seq {
            return;
        }
        spawn_local(async move {
            match api::fetch_cursor_interview_status(&job_id).await {
                Ok(status) => {
                    if interview_req_seq.get_untracked() != seq {
                        return;
                    }
                    match status.state {
                        CursorInterviewJobState::Running => {
                            interview_session.update(|opt| {
                                if let Some(s) = opt {
                                    s.session_id = Some(status.session_id.clone());
                                    s.job_id = Some(status.id.clone());
                                    s.running = true;
                                    s.phase = status.phase.clone();
                                    s.thinking_preview = status.thinking_preview.clone();
                                    s.stream_preview = status.stream_preview.clone();
                                }
                            });
                            set_timeout(
                                move || {
                                    tick(
                                        job_id,
                                        seq,
                                        interview_req_seq,
                                        interview_session,
                                        on_ready_exec,
                                    );
                                },
                                std::time::Duration::from_millis(CURSOR_POLL_MS),
                            );
                        }
                        CursorInterviewJobState::Asking => {
                            interview_session.update(|opt| {
                                if let Some(s) = opt {
                                    s.session_id = Some(status.session_id.clone());
                                    s.job_id = None;
                                    s.running = false;
                                    s.phase = status.phase.clone();
                                    s.thinking_preview.clear();
                                    s.stream_preview.clear();
                                    if let Some(msg) = status.assistant_message {
                                        s.messages.push(InterviewMessage {
                                            is_user: false,
                                            text: msg,
                                        });
                                    }
                                    s.error = None;
                                }
                            });
                        }
                        CursorInterviewJobState::Ready => {
                            let exec_args = status.prepared_args.clone();
                            let tool_name = status.tool.clone();
                            let is_write = status.is_write;
                            interview_session.update(|opt| {
                                if let Some(s) = opt {
                                    s.session_id = Some(status.session_id.clone());
                                    s.job_id = None;
                                    s.running = false;
                                    s.phase = "Ready".to_owned();
                                    s.thinking_preview.clear();
                                    s.stream_preview.clear();
                                    if let Some(preview) = status.invocation_preview {
                                        s.invocation_preview = preview;
                                    }
                                    s.prepared_args = status.prepared_args.clone();
                                    if let Some(msg) = status.assistant_message {
                                        s.messages.push(InterviewMessage {
                                            is_user: false,
                                            text: msg,
                                        });
                                    }
                                    s.error = None;
                                }
                            });
                            if let Some(args) = exec_args {
                                on_ready_exec.run((tool_name, args, is_write));
                            }
                        }
                        CursorInterviewJobState::Error => {
                            interview_session.update(|opt| {
                                if let Some(s) = opt {
                                    s.job_id = None;
                                    s.running = false;
                                    s.phase = "Error".to_owned();
                                    s.thinking_preview.clear();
                                    s.stream_preview.clear();
                                    s.error = status
                                        .error
                                        .or_else(|| Some("interview request failed".to_owned()));
                                }
                            });
                        }
                        CursorInterviewJobState::Cancelled => {
                            interview_session.update(|opt| {
                                if let Some(s) = opt {
                                    s.job_id = None;
                                    s.running = false;
                                    s.phase = "Cancelled".to_owned();
                                    s.thinking_preview.clear();
                                    s.stream_preview.clear();
                                }
                            });
                        }
                    }
                }
                Err(err) => {
                    if interview_req_seq.get_untracked() != seq {
                        return;
                    }
                    interview_session.update(|opt| {
                        if let Some(s) = opt {
                            s.job_id = None;
                            s.running = false;
                            s.phase = "Error".to_owned();
                            s.error = Some(err);
                        }
                    });
                }
            }
        });
    }

    set_timeout(
        move || {
            tick(
                job_id,
                seq,
                interview_req_seq,
                interview_session,
                on_ready_exec,
            );
        },
        std::time::Duration::from_millis(CURSOR_POLL_MS),
    );
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenFileRequest {
    pub seq: u64,
    pub path: String,
    pub target_line: Option<usize>,
    pub page: Option<(usize, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskBaseline {
    pub editor_text: String,
    pub disk_text: String,
    pub total_bytes: u64,
    pub trailing_newline: &'static str,
}

impl DiskBaseline {
    pub fn empty() -> Self {
        Self {
            editor_text: String::new(),
            disk_text: String::new(),
            total_bytes: 0,
            trailing_newline: "",
        }
    }

    pub fn from_loaded(content: String, total_bytes: u64, trailing_newline: &'static str) -> Self {
        let disk_text = reconstruct_disk_text(&content, total_bytes, trailing_newline);
        Self {
            editor_text: content,
            disk_text,
            total_bytes,
            trailing_newline,
        }
    }

    pub fn after_save(&self, saved_editor_text: String) -> (String, Self) {
        let disk_text = apply_trailing_newline(&saved_editor_text, self.trailing_newline);
        let total_bytes = disk_text.len() as u64;
        let trailing_newline = if disk_text.is_empty() {
            ""
        } else {
            self.trailing_newline
        };
        let next = Self {
            editor_text: saved_editor_text,
            disk_text: disk_text.clone(),
            total_bytes,
            trailing_newline,
        };
        (disk_text, next)
    }
}

pub fn disk_matches_baseline(current_on_disk: &DiskBaseline, expected: &DiskBaseline) -> bool {
    current_on_disk.disk_text == expected.disk_text
        && current_on_disk.total_bytes == expected.total_bytes
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditableFileMeta {
    pub path: String,
    pub lang: Language,
    pub load_seq: u64,
    pub target_line: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveStatus {
    Idle,
    Saving,
    Saved,
    Conflict(String),
    Error(String),
}

#[derive(Clone)]
pub enum FileViewState {
    Empty,
    Loading(String),
    Error {
        path: String,
        message: String,
    },
    ReadOnly {
        file: ReadFileOutput,
        reason: Option<String>,
    },
    Editable(EditableFileMeta),
}

enum LoadedFileOutcome {
    Editable {
        path: String,
        baseline: DiskBaseline,
    },
    ReadOnly {
        file: ReadFileOutput,
        reason: Option<String>,
    },
}

pub fn detect_trailing_newline(content_len: usize, total_bytes: u64) -> &'static str {
    if total_bytes == 0 {
        return "";
    }
    let len = content_len as u64;
    if total_bytes == len + 2 {
        "\r\n"
    } else if total_bytes == len + 1 {
        "\n"
    } else {
        ""
    }
}

pub fn reconstruct_disk_text(content: &str, total_bytes: u64, suffix: &str) -> String {
    if total_bytes == 0 {
        String::new()
    } else if !suffix.is_empty() {
        format!("{content}{suffix}")
    } else {
        content.to_owned()
    }
}

pub fn apply_trailing_newline(draft: &str, suffix: &str) -> String {
    if draft.is_empty() {
        String::new()
    } else if !suffix.is_empty() {
        format!("{draft}{suffix}")
    } else {
        draft.to_owned()
    }
}

#[cfg_attr(not(any(target_arch = "wasm32", test)), allow(dead_code))]
pub fn utf16_offset_to_byte_index(s: &str, utf16_offset: usize) -> usize {
    let mut utf16 = 0usize;
    for (byte_idx, ch) in s.char_indices() {
        if utf16 >= utf16_offset {
            return byte_idx;
        }
        utf16 += ch.len_utf16();
    }
    s.len()
}

#[cfg_attr(not(any(target_arch = "wasm32", test)), allow(dead_code))]
pub fn byte_index_to_utf16_offset(s: &str, byte_idx: usize) -> usize {
    let clamped = byte_idx.min(s.len());
    s[..clamped].encode_utf16().count()
}

#[cfg_attr(not(any(target_arch = "wasm32", test)), allow(dead_code))]
pub fn apply_tab_edit(
    text: &str,
    sel_start_utf16: usize,
    sel_end_utf16: usize,
    indent: &str,
    shift: bool,
) -> (String, u32, u32) {
    let raw_start = utf16_offset_to_byte_index(text, sel_start_utf16);
    let raw_end = utf16_offset_to_byte_index(text, sel_end_utf16);
    let (start_b, end_b) = if raw_start <= raw_end {
        (raw_start, raw_end)
    } else {
        (raw_end, raw_start)
    };

    let is_multiline = text[start_b..end_b].contains('\n');
    if !shift && !is_multiline {
        let mut out = String::with_capacity(text.len() + indent.len());
        out.push_str(&text[..start_b]);
        out.push_str(indent);
        out.push_str(&text[end_b..]);
        let caret = byte_index_to_utf16_offset(&out, start_b + indent.len()) as u32;
        return (out, caret, caret);
    }

    let line_block_start = text[..start_b].rfind('\n').map_or(0, |idx| idx + 1);
    let line_block_end = if end_b > start_b && text[..end_b].ends_with('\n') {
        end_b
    } else {
        text[end_b..]
            .find('\n')
            .map_or(text.len(), |rel| end_b + rel)
    };

    let mut out = String::with_capacity(text.len() + indent.len() * 4);
    out.push_str(&text[..line_block_start]);

    let block = &text[line_block_start..line_block_end];
    let mut new_start_b = start_b;
    let mut new_end_b = end_b;
    let mut cursor = line_block_start;

    for piece in block.split_inclusive('\n') {
        if shift {
            let remove_len = if piece.starts_with('\t') {
                1
            } else {
                piece
                    .bytes()
                    .take(indent.len())
                    .take_while(|&b| b == b' ')
                    .count()
            };
            out.push_str(&piece[remove_len..]);
            if cursor < start_b {
                let delta = remove_len.min(start_b - cursor);
                new_start_b = new_start_b.saturating_sub(delta);
                new_end_b = new_end_b.saturating_sub(delta);
            } else if cursor < end_b || cursor == start_b {
                let delta = remove_len.min(end_b.saturating_sub(cursor));
                new_end_b = new_end_b.saturating_sub(delta);
            }
        } else {
            out.push_str(indent);
            out.push_str(piece);
            if cursor <= start_b {
                new_start_b += indent.len();
            }
            new_end_b += indent.len();
        }
        cursor += piece.len();
    }

    if block.is_empty() && !shift {
        out.push_str(indent);
        new_start_b += indent.len();
        new_end_b += indent.len();
    }

    out.push_str(&text[line_block_end..]);
    let new_start_u16 = byte_index_to_utf16_offset(&out, new_start_b) as u32;
    let new_end_u16 = byte_index_to_utf16_offset(&out, new_end_b) as u32;
    (out, new_start_u16, new_end_u16)
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn confirm_discard_changes_with_message(msg: &str) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        window().confirm_with_message(msg).unwrap_or(true)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = msg;
        true
    }
}

pub fn line_range_badge(file: &ReadFileOutput) -> String {
    if file.is_binary {
        return "Binary".to_owned();
    }
    if file.end_line == 0 {
        return match file.total_lines {
            Some(0) => "0 lines".to_owned(),
            Some(total) => format!("EOF ({total} lines)"),
            None => "No lines".to_owned(),
        };
    }
    match file.total_lines {
        Some(total) => format!("Lines {}–{} of {total}", file.start_line, file.end_line),
        None => format!("Lines {}–{}", file.start_line, file.end_line),
    }
}

fn render_tokens(tokens: Vec<Token>) -> AnyView {
    if tokens.is_empty() {
        return ().into_any();
    }
    tokens
        .into_iter()
        .map(|tok| match tok.kind.css_class() {
            Some(cls) => view! { <span class=cls>{tok.text}</span> }.into_any(),
            None => view! { <span>{tok.text}</span> }.into_any(),
        })
        .collect_view()
        .into_any()
}

fn readonly_reason_for_page(page: &ReadFileOutput) -> Option<String> {
    if page.is_binary {
        None
    } else if page.total_bytes > MAX_EDITABLE_BYTES {
        Some("Read-only (> 2 MB)".to_owned())
    } else if page.truncated && page.total_lines.is_some_and(|t| page.end_line >= t) {
        Some("Read-only (line > 256 KB)".to_owned())
    } else {
        None
    }
}

async fn read_page(
    path: String,
    start_line: usize,
    end_line: usize,
) -> Result<ReadFileOutput, String> {
    let output = api::invoke_tool(ToolCall::ReadFile(ReadFileArgs {
        path,
        start_line: Some(start_line),
        end_line: Some(end_line),
    }))
    .await?;
    let ToolOutput::ReadFile(page) = output else {
        return Err("unexpected tool response while loading file".to_owned());
    };
    Ok(page)
}

async fn load_file_for_view(
    path: String,
    target_line: Option<usize>,
    page_override: Option<(usize, usize)>,
) -> Result<LoadedFileOutcome, String> {
    if let Some((start, end)) = page_override {
        let page = read_page(path, start, end).await?;
        let reason = readonly_reason_for_page(&page);
        return Ok(LoadedFileOutcome::ReadOnly { file: page, reason });
    }

    let first_page = read_page(path.clone(), 1, LINE_PAGE_SIZE).await?;
    if first_page.is_binary {
        return Ok(LoadedFileOutcome::ReadOnly {
            file: first_page,
            reason: None,
        });
    }
    if first_page.total_bytes > MAX_EDITABLE_BYTES {
        let display_page = match target_line {
            Some(line) if line > LINE_PAGE_SIZE => {
                let start = line.saturating_sub(10).max(1);
                let end = start.saturating_add(LINE_PAGE_SIZE - 1);
                read_page(path, start, end).await?
            }
            _ => first_page,
        };
        return Ok(LoadedFileOutcome::ReadOnly {
            file: display_page,
            reason: Some("Read-only (> 2 MB)".to_owned()),
        });
    }
    if first_page.end_line == 0 {
        return Ok(LoadedFileOutcome::Editable {
            path: first_page.path,
            baseline: DiskBaseline::empty(),
        });
    }
    if !first_page.truncated {
        let suffix = detect_trailing_newline(first_page.content.len(), first_page.total_bytes);
        let loaded = DiskBaseline::from_loaded(first_page.content, first_page.total_bytes, suffix);
        return Ok(LoadedFileOutcome::Editable {
            path: first_page.path,
            baseline: loaded,
        });
    }
    if first_page
        .total_lines
        .is_some_and(|total| first_page.end_line >= total)
    {
        return Ok(LoadedFileOutcome::ReadOnly {
            file: first_page,
            reason: Some("Read-only (line > 256 KB)".to_owned()),
        });
    }

    let canonical_path = first_page.path.clone();
    let join_sep = if first_page.content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let mut full = first_page.content.clone();
    let mut next_start = first_page.end_line + 1;

    loop {
        let end = next_start.saturating_add(LINE_PAGE_SIZE - 1);
        let page = read_page(canonical_path.clone(), next_start, end).await?;
        if page.is_binary {
            return Ok(LoadedFileOutcome::ReadOnly {
                file: page,
                reason: None,
            });
        }
        if page.total_bytes > MAX_EDITABLE_BYTES {
            return Ok(LoadedFileOutcome::ReadOnly {
                file: first_page,
                reason: Some("Read-only (> 2 MB)".to_owned()),
            });
        }
        if page.end_line == 0 {
            let suffix = detect_trailing_newline(full.len(), page.total_bytes);
            let loaded = DiskBaseline::from_loaded(full, page.total_bytes, suffix);
            return Ok(LoadedFileOutcome::Editable {
                path: canonical_path,
                baseline: loaded,
            });
        }
        if page.truncated && page.total_lines.is_some_and(|total| page.end_line >= total) {
            return Ok(LoadedFileOutcome::ReadOnly {
                file: first_page,
                reason: Some("Read-only (line > 256 KB)".to_owned()),
            });
        }
        if page.end_line < next_start {
            return Err("Unexpected page boundary while loading file.".to_owned());
        }

        full.push_str(join_sep);
        full.push_str(&page.content);

        if !page.truncated {
            let suffix = detect_trailing_newline(full.len(), page.total_bytes);
            let loaded = DiskBaseline::from_loaded(full, page.total_bytes, suffix);
            return Ok(LoadedFileOutcome::Editable {
                path: canonical_path,
                baseline: loaded,
            });
        }
        next_start = page.end_line + 1;
    }
}

async fn load_disk_snapshot(path: String) -> Result<DiskBaseline, String> {
    let mut full = String::new();
    let mut join_sep = "\n";
    let mut next_start = 1usize;
    let mut has_prev_page = false;

    loop {
        let end = next_start.saturating_add(LINE_PAGE_SIZE - 1);
        let page = read_page(path.clone(), next_start, end).await?;
        if page.is_binary {
            return Err("file is now binary".to_owned());
        }
        if page.total_bytes > MAX_EDITABLE_BYTES {
            return Err(format!(
                "file exceeds 2 MB limit ({})",
                format_bytes(page.total_bytes)
            ));
        }
        if page.end_line == 0 {
            if !has_prev_page {
                return Ok(DiskBaseline::empty());
            }
            let suffix = detect_trailing_newline(full.len(), page.total_bytes);
            return Ok(DiskBaseline::from_loaded(full, page.total_bytes, suffix));
        }
        if page.truncated && page.total_lines.is_some_and(|total| page.end_line >= total) {
            return Err("file contains a line exceeding 256 KB".to_owned());
        }
        if page.end_line < next_start {
            return Err("unexpected page boundary while verifying file".to_owned());
        }

        if !has_prev_page && page.content.contains("\r\n") {
            join_sep = "\r\n";
        }
        if has_prev_page {
            full.push_str(join_sep);
        }
        full.push_str(&page.content);
        has_prev_page = true;

        if !page.truncated {
            let suffix = detect_trailing_newline(full.len(), page.total_bytes);
            return Ok(DiskBaseline::from_loaded(full, page.total_bytes, suffix));
        }
        next_start = page.end_line + 1;
    }
}

fn scroll_editor_to_line(viewport_ref: NodeRef<Div>, target_line: Option<usize>) {
    #[cfg(target_arch = "wasm32")]
    request_animation_frame(move || {
        if let Some(el) = viewport_ref.get_untracked() {
            let top = target_line
                .map(|line| line.saturating_sub(6) as i32 * EDITOR_LINE_HEIGHT_PX)
                .unwrap_or(0);
            el.set_scroll_top(top.max(0));
        }
    });
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (viewport_ref, target_line);
    }
}

#[component]
pub fn FileView(
    open_request: RwSignal<Option<OpenFileRequest>>,
    selected_file_path: RwSignal<Option<String>>,
    on_file_saved: Callback<String>,
) -> impl IntoView {
    FileViewInner(FileViewInnerProps {
        open_request,
        selected_file_path,
        on_file_saved,
        initial_state: FileViewState::Empty,
        initial_baseline: DiskBaseline::empty(),
        initial_draft: String::new(),
        initial_save_status: SaveStatus::Idle,
        initial_cursor_status: None,
        initial_interview: None,
        initial_exec: None,
    })
}

#[component]
fn FileViewInner(
    open_request: RwSignal<Option<OpenFileRequest>>,
    selected_file_path: RwSignal<Option<String>>,
    on_file_saved: Callback<String>,
    initial_state: FileViewState,
    initial_baseline: DiskBaseline,
    initial_draft: String,
    initial_save_status: SaveStatus,
    initial_cursor_status: Option<CursorActionsJobStatus>,
    initial_interview: Option<InterviewSessionView>,
    initial_exec: Option<ActionExecState>,
) -> impl IntoView {
    // Hard invariant: all signals and NodeRefs are created once at the top level of this
    // permanently mounted component, never inside event handlers or dynamic `{move || ...}` arms.
    let initial_target_line = match &initial_state {
        FileViewState::Editable(meta) => meta.target_line,
        _ => None,
    };
    let view_state = RwSignal::new(initial_state);
    let active_target_line = RwSignal::new(initial_target_line);
    let baseline = RwSignal::new(initial_baseline);
    let draft = RwSignal::new(initial_draft);
    let save_status = RwSignal::new(initial_save_status);
    let save_epoch = RwSignal::new(0u64);
    let open_req_id = RwSignal::new(0u64);
    let load_seq = RwSignal::new(0u64);
    let pending_open = RwSignal::new(None::<OpenFileRequest>);
    let textarea_focused = RwSignal::new(false);
    let textarea_ref = NodeRef::<Textarea>::new();
    let viewport_ref = NodeRef::<Div>::new();
    let last_open_seq = RwSignal::new(0u64);
    let cursor_pos = RwSignal::new(None::<CursorPosition>);
    let cursor_actions_seq = RwSignal::new(0u64);
    let cursor_actions_job_id = RwSignal::new(None::<String>);
    let cursor_actions_status = RwSignal::new(initial_cursor_status);
    let tool_exec_seq = RwSignal::new(0u64);
    let action_exec_state = RwSignal::new(initial_exec);
    let interview_session = RwSignal::new(initial_interview);
    let interview_reply_draft = RwSignal::new(String::new());
    let interview_req_seq = RwSignal::new(0u64);
    let panel_dismissed = RwSignal::new(false);

    let is_dirty = move || {
        view_state.with(|s| matches!(s, FileViewState::Editable(_)))
            && draft.with(|d| baseline.with(|b| d != &b.editor_text))
    };

    let is_dirty_untracked = move || {
        view_state.with_untracked(|s| matches!(s, FileViewState::Editable(_)))
            && draft.with_untracked(|d| baseline.with_untracked(|b| d != &b.editor_text))
    };

    let editable_meta_untracked = move || {
        view_state.with_untracked(|s| match s {
            FileViewState::Editable(meta) => Some(meta.clone()),
            _ => None,
        })
    };

    let start_load_request = move |req: OpenFileRequest| {
        cancel_cursor_actions_job(cursor_actions_seq, cursor_actions_job_id);
        cancel_interview_session(interview_req_seq, interview_session);
        tool_exec_seq.set(tool_exec_seq.get_untracked().wrapping_add(1));
        cursor_pos.set(None);
        cursor_actions_status.set(None);
        action_exec_state.set(None);
        interview_session.set(None);
        interview_reply_draft.set(String::new());
        panel_dismissed.set(false);
        save_epoch.set(save_epoch.get_untracked() + 1);
        let req_id = open_req_id.get_untracked() + 1;
        open_req_id.set(req_id);
        pending_open.set(None);
        textarea_focused.set(false);
        selected_file_path.set(Some(req.path.clone()));
        save_status.set(SaveStatus::Idle);
        view_state.set(FileViewState::Loading(req.path.clone()));

        spawn_local(async move {
            let res = load_file_for_view(req.path.clone(), req.target_line, req.page).await;
            if open_req_id.get_untracked() != req_id {
                return;
            }
            match res {
                Ok(LoadedFileOutcome::Editable {
                    path,
                    baseline: loaded,
                }) => {
                    let lang = detect_language(&path);
                    let next_load_seq = load_seq.get_untracked() + 1;
                    load_seq.set(next_load_seq);
                    selected_file_path.set(Some(path.clone()));
                    draft.set(loaded.editor_text.clone());
                    baseline.set(loaded);
                    save_status.set(SaveStatus::Idle);
                    active_target_line.set(req.target_line);
                    view_state.set(FileViewState::Editable(EditableFileMeta {
                        path,
                        lang,
                        load_seq: next_load_seq,
                        target_line: req.target_line,
                    }));
                    scroll_editor_to_line(viewport_ref, req.target_line);
                }
                Ok(LoadedFileOutcome::ReadOnly { file, reason }) => {
                    selected_file_path.set(Some(file.path.clone()));
                    save_status.set(SaveStatus::Idle);
                    active_target_line.set(None);
                    view_state.set(FileViewState::ReadOnly { file, reason });
                }
                Err(message) => {
                    save_status.set(SaveStatus::Idle);
                    active_target_line.set(None);
                    view_state.set(FileViewState::Error {
                        path: req.path,
                        message,
                    });
                }
            }
        });
    };

    let save_current = move |force_overwrite: bool| {
        let Some(meta) = editable_meta_untracked() else {
            return;
        };
        if matches!(save_status.get_untracked(), SaveStatus::Saving) {
            return;
        }
        if !force_overwrite
            && (matches!(save_status.get_untracked(), SaveStatus::Conflict(_))
                || !is_dirty_untracked())
        {
            return;
        }

        let epoch = save_epoch.get_untracked();
        let path = meta.path;
        let mut expected = baseline.get_untracked();
        let mut draft_to_save = draft.get_untracked();
        let mut force = force_overwrite;
        save_status.set(SaveStatus::Saving);

        spawn_local(async move {
            loop {
                let (disk_content, next_baseline) = expected.after_save(draft_to_save.clone());
                if !force {
                    let verify = load_disk_snapshot(path.clone()).await;
                    if save_epoch.get_untracked() != epoch {
                        return;
                    }
                    match verify {
                        Ok(disk) if disk_matches_baseline(&disk, &expected) => {}
                        Ok(_) => {
                            pending_open.set(None);
                            save_status.set(SaveStatus::Conflict(
                                "File changed on disk by another source — auto-save skipped to avoid overwriting external changes.".to_owned(),
                            ));
                            return;
                        }
                        Err(err) => {
                            pending_open.set(None);
                            save_status.set(SaveStatus::Conflict(format!(
                                "File changed or could not be verified on disk ({err}) — auto-save skipped."
                            )));
                            return;
                        }
                    }
                }

                let write_res = api::invoke_tool(ToolCall::WriteFile(WriteFileArgs {
                    path: path.clone(),
                    content: disk_content,
                }))
                .await;
                if save_epoch.get_untracked() != epoch {
                    return;
                }
                match write_res {
                    Ok(ToolOutput::WriteFile(_)) => {
                        baseline.set(next_baseline.clone());
                        on_file_saved.run(path.clone());
                        let current_draft = draft.get_untracked();
                        if current_draft != draft_to_save {
                            if !textarea_focused.get_untracked() {
                                draft_to_save = current_draft;
                                expected = next_baseline;
                                force = false;
                                continue;
                            }
                            save_status.set(SaveStatus::Idle);
                            return;
                        }
                        save_status.set(SaveStatus::Saved);
                        if let Some(next_req) = pending_open.with_untracked(Clone::clone) {
                            pending_open.set(None);
                            start_load_request(next_req);
                        }
                        return;
                    }
                    Ok(_) => {
                        pending_open.set(None);
                        save_status.set(SaveStatus::Error(
                            "Unexpected tool response while saving file.".to_owned(),
                        ));
                        return;
                    }
                    Err(msg) => {
                        pending_open.set(None);
                        save_status.set(SaveStatus::Error(msg));
                        return;
                    }
                }
            }
        });
    };

    let reload_from_disk = move || {
        let Some(meta) = editable_meta_untracked() else {
            return;
        };
        let epoch = save_epoch.get_untracked() + 1;
        save_epoch.set(epoch);
        pending_open.set(None);
        save_status.set(SaveStatus::Idle);
        let path = meta.path;

        spawn_local(async move {
            let res = load_disk_snapshot(path).await;
            if save_epoch.get_untracked() != epoch {
                return;
            }
            match res {
                Ok(loaded) => {
                    draft.set(loaded.editor_text.clone());
                    baseline.set(loaded);
                    save_status.set(SaveStatus::Idle);
                }
                Err(msg) => {
                    save_status.set(SaveStatus::Error(msg));
                }
            }
        });
    };

    let handle_open_request = move |req: OpenFileRequest| {
        if let Some(meta) = editable_meta_untracked()
            && meta.path == req.path
            && req.page.is_none()
        {
            if req.target_line.is_some() {
                active_target_line.set(req.target_line);
                scroll_editor_to_line(viewport_ref, req.target_line);
            }
            return;
        }
        if matches!(save_status.get_untracked(), SaveStatus::Saving) {
            pending_open.set(Some(req));
            return;
        }
        if is_dirty_untracked() {
            if matches!(
                save_status.get_untracked(),
                SaveStatus::Conflict(_) | SaveStatus::Error(_)
            ) {
                if confirm_discard_changes_with_message(
                    "This file has unsaved changes that were not saved to disk. Discard your changes?",
                ) {
                    start_load_request(req);
                }
            } else {
                pending_open.set(Some(req));
                save_current(false);
            }
        } else {
            start_load_request(req);
        }
    };

    Effect::new(move || {
        if let Some(req) = open_request.get()
            && req.seq != last_open_seq.get_untracked()
        {
            last_open_seq.set(req.seq);
            handle_open_request(req);
        }
    });

    // Keep the textarea DOM value in sync when `draft` changes externally (file load, revert,
    // reload) without resetting caret position or native undo stack during normal typing.
    #[cfg(target_arch = "wasm32")]
    Effect::new(move || {
        let text = draft.get();
        if let Some(ta) = textarea_ref.get()
            && ta.value() != text
        {
            ta.set_value(&text);
        }
    });

    #[cfg(target_arch = "wasm32")]
    {
        let window_blur = window_event_listener(leptos::ev::blur, move |_| {
            textarea_focused.set(false);
            save_current(false);
        });
        on_cleanup(move || window_blur.remove());
    }

    let on_revert = move |_| {
        if matches!(save_status.get_untracked(), SaveStatus::Saving) {
            return;
        }
        let orig = baseline.with_untracked(|b| b.editor_text.clone());
        draft.set(orig);
        save_status.set(SaveStatus::Idle);
    };

    let on_focus = move |_| {
        textarea_focused.set(true);
        let Some(meta) = editable_meta_untracked() else {
            return;
        };
        if is_dirty_untracked()
            || !matches!(
                save_status.get_untracked(),
                SaveStatus::Idle | SaveStatus::Saved
            )
        {
            return;
        }
        let epoch = save_epoch.get_untracked();
        let expected = baseline.get_untracked();
        let path = meta.path;

        spawn_local(async move {
            let Ok(disk) = load_disk_snapshot(path).await else {
                return;
            };
            if save_epoch.get_untracked() != epoch
                || is_dirty_untracked()
                || !matches!(
                    save_status.get_untracked(),
                    SaveStatus::Idle | SaveStatus::Saved
                )
            {
                return;
            }
            if !disk_matches_baseline(&disk, &expected) {
                draft.set(disk.editor_text.clone());
                baseline.set(disk);
                save_status.set(SaveStatus::Idle);
            }
        });
    };

    let on_blur = move |_| {
        textarea_focused.set(false);
        save_current(false);
    };

    let on_keydown = move |ev: leptos::ev::KeyboardEvent| {
        if (ev.ctrl_key() || ev.meta_key()) && ev.key().eq_ignore_ascii_case("s") {
            ev.prevent_default();
            save_current(false);
            return;
        }
        if ev.key() == "Tab" && !ev.ctrl_key() && !ev.meta_key() && !ev.alt_key() {
            ev.prevent_default();
            #[cfg(target_arch = "wasm32")]
            if let Some(meta) = editable_meta_untracked()
                && let Some(ta) = textarea_ref.get()
            {
                let start = ta.selection_start().ok().flatten().unwrap_or(0) as usize;
                let end = ta.selection_end().ok().flatten().unwrap_or(0) as usize;
                let current = ta.value();
                let (next, new_start, new_end) =
                    apply_tab_edit(&current, start, end, meta.lang.indent(), ev.shift_key());
                ta.set_value(&next);
                let _ = ta.set_selection_range(new_start, new_end);
                draft.set(next);
                if matches!(
                    save_status.get_untracked(),
                    SaveStatus::Saved | SaveStatus::Error(_)
                ) {
                    save_status.set(SaveStatus::Idle);
                }
            }
        }
    };

    let line_count = move || draft.with(|d| d.split('\n').count());
    let byte_count = move || {
        draft.with(|d| {
            let suffix = baseline.with(|b| b.trailing_newline);
            let full_len = if d.is_empty() {
                0
            } else if !suffix.is_empty() {
                d.len() + suffix.len()
            } else {
                d.len()
            };
            format_bytes(full_len as u64)
        })
    };

    let reload_if_clean = Callback::new(move |()| {
        if !is_dirty_untracked() {
            reload_from_disk();
        }
    });

    let run_tool_now = Callback::new(move |(tool, args, is_write): (String, serde_json::Value, bool)| {
        let Some(meta) = editable_meta_untracked() else {
            return;
        };
        spawn_tool_execution(
            tool,
            args,
            is_write,
            ToolExecCtx {
                tool_exec_seq,
                action_exec_state,
                on_file_saved,
                file_path: meta.path,
                trigger_reload: reload_if_clean,
            },
        );
    });

    let begin_interview = move |suggestion: CursorToolSuggestion| {
        let Some(meta) = editable_meta_untracked() else {
            return;
        };
        cancel_cursor_actions_job(cursor_actions_seq, cursor_actions_job_id);
        cancel_interview_session(interview_req_seq, interview_session);
        tool_exec_seq.set(tool_exec_seq.get_untracked().wrapping_add(1));
        action_exec_state.set(None);
        interview_reply_draft.set(String::new());
        panel_dismissed.set(false);

        let pos = cursor_pos.get_untracked().unwrap_or(CursorPosition {
            line: 1,
            col: 1,
            sel_end_line: 1,
            sel_end_col: 1,
        });
        let content = draft.get_untracked();
        let req = CursorInterviewRequest {
            session_id: None,
            file_path: Some(meta.path.clone()),
            line: Some(pos.line),
            col: Some(pos.col),
            content: Some(content),
            suggestion: Some(suggestion.clone()),
            user_reply: None,
        };
        interview_session.set(Some(InterviewSessionView {
            session_id: None,
            job_id: None,
            tool: suggestion.tool.clone(),
            is_write: suggestion.is_write,
            invocation_preview: suggestion.invocation_preview.clone(),
            file_path: meta.path,
            line: pos.line,
            col: pos.col,
            messages: Vec::new(),
            running: true,
            phase: "Starting…".to_owned(),
            thinking_preview: String::new(),
            stream_preview: String::new(),
            prepared_args: None,
            error: None,
        }));

        let seq = interview_req_seq.get_untracked().wrapping_add(1);
        interview_req_seq.set(seq);
        spawn_local(async move {
            match api::start_cursor_interview(&req).await {
                Ok(status) => {
                    if interview_req_seq.get_untracked() != seq {
                        let _ = api::cancel_cursor_interview(&status.id).await;
                        let _ = api::clear_cursor_interview_session(&status.session_id).await;
                        return;
                    }
                    let jid = status.id.clone();
                    interview_session.update(|opt| {
                        if let Some(s) = opt {
                            s.session_id = Some(status.session_id.clone());
                            s.job_id = Some(status.id.clone());
                            s.phase = status.phase.clone();
                        }
                    });
                    start_interview_poll(jid, seq, interview_req_seq, interview_session, run_tool_now);
                }
                Err(err) => {
                    if interview_req_seq.get_untracked() != seq {
                        return;
                    }
                    interview_session.update(|opt| {
                        if let Some(s) = opt {
                            s.running = false;
                            s.phase = "Error".to_owned();
                            s.error = Some(err);
                        }
                    });
                }
            }
        });
    };

    let submit_interview_reply = move || {
        let reply = interview_reply_draft.get_untracked().trim().to_owned();
        if reply.is_empty() {
            return;
        }
        let Some(sess) = interview_session.get_untracked() else {
            return;
        };
        if sess.running {
            return;
        }
        let Some(sid) = sess.session_id.clone() else {
            return;
        };
        interview_reply_draft.set(String::new());
        interview_session.update(|opt| {
            if let Some(s) = opt {
                s.messages.push(InterviewMessage {
                    is_user: true,
                    text: reply.clone(),
                });
                s.running = true;
                s.phase = "Thinking…".to_owned();
                s.error = None;
                s.thinking_preview.clear();
                s.stream_preview.clear();
            }
        });

        let seq = interview_req_seq.get_untracked().wrapping_add(1);
        interview_req_seq.set(seq);
        let req = CursorInterviewRequest {
            session_id: Some(sid),
            file_path: None,
            line: None,
            col: None,
            content: None,
            suggestion: None,
            user_reply: Some(reply),
        };
        spawn_local(async move {
            match api::start_cursor_interview(&req).await {
                Ok(status) => {
                    if interview_req_seq.get_untracked() != seq {
                        let _ = api::cancel_cursor_interview(&status.id).await;
                        return;
                    }
                    let jid = status.id.clone();
                    interview_session.update(|opt| {
                        if let Some(s) = opt {
                            s.job_id = Some(status.id.clone());
                            s.phase = status.phase.clone();
                        }
                    });
                    start_interview_poll(jid, seq, interview_req_seq, interview_session, run_tool_now);
                }
                Err(err) => {
                    if interview_req_seq.get_untracked() != seq {
                        return;
                    }
                    interview_session.update(|opt| {
                        if let Some(s) = opt {
                            s.running = false;
                            s.phase = "Error".to_owned();
                            s.error = Some(err);
                        }
                    });
                }
            }
        });
    };

    let sync_cursor_from_textarea = move || {
        #[cfg(target_arch = "wasm32")]
        if let Some(meta) = editable_meta_untracked()
            && let Some(ta) = textarea_ref.get_untracked()
        {
            let text = ta.value();
            let start_u16 = ta.selection_start().ok().flatten().unwrap_or(0) as usize;
            let end_u16 = ta.selection_end().ok().flatten().unwrap_or(start_u16 as u32) as usize;
            let (line, col) = utf16_offset_to_line_col(&text, start_u16);
            let (sel_end_line, sel_end_col) = utf16_offset_to_line_col(&text, end_u16);
            let next_pos = CursorPosition {
                line,
                col,
                sel_end_line,
                sel_end_col,
            };
            if cursor_pos.get_untracked() == Some(next_pos) {
                return;
            }
            cursor_pos.set(Some(next_pos));
            if interview_session.with_untracked(Option::is_some) {
                return;
            }
            panel_dismissed.set(false);
            cancel_cursor_actions_job(cursor_actions_seq, cursor_actions_job_id);
            let seq = cursor_actions_seq.get_untracked();
            let req = CursorActionsRequest {
                file_path: meta.path,
                line,
                col,
                selection_end_line: (sel_end_line != line || sel_end_col != col)
                    .then_some(sel_end_line),
                selection_end_col: (sel_end_line != line || sel_end_col != col)
                    .then_some(sel_end_col),
                content: Some(text),
            };
            set_timeout(
                move || {
                    fire_cursor_actions_request(
                        req,
                        seq,
                        MAX_BUSY_RETRIES,
                        cursor_actions_seq,
                        cursor_actions_job_id,
                        cursor_actions_status,
                    );
                },
                std::time::Duration::from_millis(CURSOR_DEBOUNCE_MS),
            );
        }
    };

    let open_readonly_page = move |path: String, start: usize, end: usize| {
        let next_seq = last_open_seq.get_untracked() + 1;
        last_open_seq.set(next_seq);
        start_load_request(OpenFileRequest {
            seq: next_seq,
            path,
            target_line: None,
            page: Some((start, end)),
        });
    };

    view! {
        <section class="reader-pane slot-main">
            {move || match view_state.get() {
                FileViewState::Empty => view! {
                    <div class="reader-empty">
                        <div class="empty-title">"Select a file to view and edit"</div>
                        <div class="empty-subtitle">
                            "Browse any directory on the left or open a file from Tools, Mikado, Tickets, or Eval."
                        </div>
                    </div>
                }
                .into_any(),

                FileViewState::Loading(path) => {
                    let title = path.clone();
                    view! {
                        <div class="reader-header">
                            <div class="file-path" title=title>{path}</div>
                        </div>
                        <div class="reader-state">"Loading file…"</div>
                    }
                    .into_any()
                }

                FileViewState::Error { path, message } => {
                    let title = path.clone();
                    view! {
                        <div class="reader-header">
                            <div class="file-path" title=title>{path}</div>
                        </div>
                        <div class="reader-error">
                            <div class="error-title">"Cannot read file"</div>
                            <div class="error-msg">{message}</div>
                        </div>
                    }
                    .into_any()
                }

                FileViewState::ReadOnly { file, reason } => {
                    let lang = detect_language(&file.path);
                    let size_str = format_bytes(file.total_bytes);
                    let line_badge = line_range_badge(&file);
                    let has_prev = file.start_line > 1;
                    let at_known_end = file
                        .total_lines
                        .is_some_and(|total| file.end_line >= total);
                    let has_next = file.truncated && !at_known_end;
                    let show_pager = file.start_line > 1 || file.truncated;
                    let capped_single_line = file.truncated && at_known_end;

                    let prev_path = file.path.clone();
                    let prev_start = file.start_line.saturating_sub(LINE_PAGE_SIZE).max(1);
                    let prev_end = prev_start + LINE_PAGE_SIZE - 1;

                    let next_path = file.path.clone();
                    let next_start = file.end_line + 1;
                    let next_end = next_start.saturating_add(LINE_PAGE_SIZE - 1);

                    let is_binary = file.is_binary;
                    let end_line = file.end_line;
                    let start_line = file.start_line;
                    let total_lines = file.total_lines;
                    let content = file.content;
                    let file_title = file.path.clone();

                    view! {
                        <div class="reader-header">
                            <div class="file-path" title=file_title>{file.path}</div>
                            <div class="file-badges">
                                {reason.map(|label| view! {
                                    <span class="badge badge-warn">{label}</span>
                                })}
                                {(lang != Language::Plain).then(|| view! {
                                    <span class="badge badge-lang">{lang.label()}</span>
                                })}
                                <span class="badge">{size_str.clone()}</span>
                                <span class="badge">{line_badge}</span>
                                {capped_single_line.then(|| view! {
                                    <span class="badge badge-warn">"Capped at 256 KB"</span>
                                })}
                                {show_pager.then(|| view! {
                                    <div class="pager">
                                        <button
                                            type="button"
                                            class="nav-btn pager-btn"
                                            disabled=!has_prev
                                            on:click=move |_| {
                                                open_readonly_page(prev_path.clone(), prev_start, prev_end);
                                            }
                                        >
                                            "Prev"
                                        </button>
                                        <button
                                            type="button"
                                            class="nav-btn pager-btn"
                                            disabled=!has_next
                                            on:click=move |_| {
                                                open_readonly_page(next_path.clone(), next_start, next_end);
                                            }
                                        >
                                            "Next"
                                        </button>
                                    </div>
                                })}
                            </div>
                        </div>

                        {if is_binary {
                            view! {
                                <div class="reader-state">
                                    {format!("Binary file ({size_str}) — cannot be displayed as text.")}
                                </div>
                            }
                            .into_any()
                        } else if end_line == 0 {
                            view! {
                                <div class="reader-state">
                                    {if total_lines == Some(0) {
                                        "Empty file".to_owned()
                                    } else {
                                        "No lines in requested range".to_owned()
                                    }}
                                </div>
                            }
                            .into_any()
                        } else {
                            let lines = highlight_lines(lang, &content)
                                .into_iter()
                                .enumerate()
                                .map(|(offset, tokens)| {
                                    let line_no = start_line + offset;
                                    view! {
                                        <div class="code-line">
                                            <span class="line-no">{line_no}</span>
                                            <span class="line-text">{render_tokens(tokens)}</span>
                                        </div>
                                    }
                                })
                                .collect_view();

                            view! {
                                <div class="code-view">
                                    <div class="code-lines">{lines}</div>
                                </div>
                            }
                            .into_any()
                        }}
                    }
                    .into_any()
                }

                FileViewState::Editable(meta) => {
                    let path_display = meta.path;
                    let path_title = path_display.clone();
                    let lang = meta.lang;
                    let initial_draft = draft.get_untracked();
                    let _ = meta.load_seq;
                    let _ = meta.target_line;

                    view! {
                        <div class="reader-header">
                            <div class="file-path" title=path_title>{path_display}</div>
                            <div class="file-badges">
                                {move || match save_status.get() {
                                    SaveStatus::Saving => Some(
                                        view! { <span class="badge badge-saving">"Saving…"</span> }
                                            .into_any(),
                                    ),
                                    SaveStatus::Conflict(_) => Some(
                                        view! { <span class="badge badge-conflict">"Conflict"</span> }
                                            .into_any(),
                                    ),
                                    SaveStatus::Error(_) => Some(
                                        view! { <span class="badge badge-error">"Save failed"</span> }
                                            .into_any(),
                                    ),
                                    SaveStatus::Saved if !is_dirty() => Some(
                                        view! { <span class="badge badge-saved">"Saved"</span> }
                                            .into_any(),
                                    ),
                                    SaveStatus::Idle | SaveStatus::Saved if is_dirty() => Some(
                                        view! { <span class="badge badge-dirty">"Modified"</span> }
                                            .into_any(),
                                    ),
                                    SaveStatus::Idle | SaveStatus::Saved => None,
                                }}
                                {(lang != Language::Plain).then(|| view! {
                                    <span class="badge badge-lang">{lang.label()}</span>
                                })}
                                {move || cursor_pos.get().map(|pos| view! {
                                    <span class="badge">{format!("Ln {}, Col {}", pos.line, pos.col)}</span>
                                })}
                                <span class="badge">{move || format!("{} lines", line_count())}</span>
                                <span class="badge">{byte_count}</span>
                                {move || {
                                    (is_dirty()
                                        && !matches!(save_status.get(), SaveStatus::Saving))
                                    .then(|| view! {
                                        <button
                                            type="button"
                                            class="nav-btn pager-btn"
                                            on:mousedown=|ev| ev.prevent_default()
                                            on:click=on_revert
                                        >
                                            "Revert"
                                        </button>
                                    })
                                }}
                            </div>
                        </div>

                        {move || match save_status.get() {
                            SaveStatus::Conflict(msg) => Some(
                                view! {
                                    <div class="editor-conflict" role="alert">
                                        <span class="editor-conflict-msg">{msg}</span>
                                        <div class="editor-conflict-actions">
                                            <button
                                                type="button"
                                                class="nav-btn pager-btn"
                                                on:mousedown=|ev| ev.prevent_default()
                                                on:click=move |_| reload_from_disk()
                                            >
                                                "Reload from disk"
                                            </button>
                                            <button
                                                type="button"
                                                class="nav-btn pager-btn danger-btn"
                                                on:mousedown=|ev| ev.prevent_default()
                                                on:click=move |_| save_current(true)
                                            >
                                                "Overwrite disk"
                                            </button>
                                        </div>
                                    </div>
                                }
                                .into_any(),
                            ),
                            SaveStatus::Error(err) => Some(
                                view! {
                                    <div class="editor-error" role="alert">
                                        <span class="editor-conflict-msg">{err}</span>
                                        <div class="editor-conflict-actions">
                                            <button
                                                type="button"
                                                class="nav-btn pager-btn"
                                                on:mousedown=|ev| ev.prevent_default()
                                                on:click=move |_| save_current(false)
                                            >
                                                "Retry"
                                            </button>
                                        </div>
                                    </div>
                                }
                                .into_any(),
                            ),
                            SaveStatus::Idle | SaveStatus::Saving | SaveStatus::Saved => None,
                        }}

                        <div class="editor-viewport" node_ref=viewport_ref>
                            <div class="editor-surface">
                                <div class="editor-gutter" aria-hidden="true">
                                    {move || {
                                        let count = line_count();
                                        let target = active_target_line.get();
                                        (1..=count)
                                            .map(|n| {
                                                let cls = if target == Some(n) {
                                                    "editor-gutter-line target-line"
                                                } else {
                                                    "editor-gutter-line"
                                                };
                                                view! { <div class=cls>{n}</div> }
                                            })
                                            .collect_view()
                                    }}
                                </div>
                                <div class="editor-stack">
                                    {move || active_target_line.get().map(|line| {
                                        let top_px = 8 + line.saturating_sub(1) * EDITOR_LINE_HEIGHT_PX as usize;
                                        view! {
                                            <div
                                                class="editor-target-line-band"
                                                style=format!("top: {top_px}px;")
                                                aria-hidden="true"
                                            />
                                        }
                                    })}
                                    <pre class="editor-highlight" aria-hidden="true">
                                        {move || {
                                            let text = draft.get();
                                            let lines = highlight_lines(lang, &text);
                                            let last_idx = lines.len().saturating_sub(1);
                                            lines
                                                .into_iter()
                                                .enumerate()
                                                .map(|(idx, tokens)| {
                                                    let is_last = idx == last_idx;
                                                    let is_empty = tokens.is_empty();
                                                    view! {
                                                        <span class="editor-highlight-line">
                                                            {if is_empty && is_last {
                                                                view! { <span>" "</span> }.into_any()
                                                            } else {
                                                                render_tokens(tokens)
                                                            }}
                                                            {(!is_last).then_some("\n")}
                                                        </span>
                                                    }
                                                })
                                                .collect_view()
                                        }}
                                    </pre>
                                    <textarea
                                        class="editor-textarea"
                                        node_ref=textarea_ref
                                        spellcheck="false"
                                        autocomplete="off"
                                        wrap="off"
                                        on:input=move |ev| {
                                            draft.set(event_target_value(&ev));
                                            if matches!(
                                                save_status.get_untracked(),
                                                SaveStatus::Saved | SaveStatus::Error(_)
                                            ) {
                                                save_status.set(SaveStatus::Idle);
                                            }
                                        }
                                        on:focus=on_focus
                                        on:blur=on_blur
                                        on:keydown=on_keydown
                                        on:click=move |_| sync_cursor_from_textarea()
                                        on:mouseup=move |_| sync_cursor_from_textarea()
                                        on:keyup=move |_| sync_cursor_from_textarea()
                                        on:select=move |_| sync_cursor_from_textarea()
                                    >
                                        {initial_draft}
                                    </textarea>
                                </div>
                            </div>
                        </div>

                        {move || {
                            if panel_dismissed.get() {
                                return None;
                            }
                            let maybe_interview = interview_session.get();
                            let maybe_exec = action_exec_state.get();
                            let maybe_status = cursor_actions_status.get();
                            let has_visible_status = maybe_status.as_ref().is_some_and(|st| {
                                !st.suggestions.is_empty()
                                    || matches!(
                                        st.state,
                                        CursorActionsJobState::Running
                                            | CursorActionsJobState::DeferredBusy
                                            | CursorActionsJobState::Error
                                    )
                            });
                            if maybe_interview.is_none()
                                && maybe_exec.is_none()
                                && !has_visible_status
                            {
                                return None;
                            }

                            if let Some(sess) = maybe_interview {
                                let preview_view =
                                    render_preview_with_placeholders(&sess.invocation_preview);
                                let tool_for_rerun = sess.tool.clone();
                                let is_write_rerun = sess.is_write;
                                let prepared_for_rerun = sess.prepared_args.clone();
                                let is_running = sess.running;
                                let phase_label = sess.phase.clone();
                                let has_thinking = !sess.thinking_preview.trim().is_empty();
                                let has_stream = !sess.stream_preview.trim().is_empty();
                                let is_exec_running = matches!(
                                    maybe_exec,
                                    Some(ActionExecState::Running { .. })
                                );

                                return Some(
                                    view! {
                                        <div class="cursor-actions-panel cursor-interview-panel">
                                            <div class="cursor-actions-header">
                                                <div class="cursor-actions-title-group">
                                                    <span class="cursor-action-badge ask">"Interview"</span>
                                                    <span class="cursor-actions-title">{sess.tool}</span>
                                                    {sess.is_write.then(|| view! {
                                                        <span class="cursor-action-badge write">"write"</span>
                                                    })}
                                                </div>
                                                <div class="cursor-actions-header-actions">
                                                    <button
                                                        type="button"
                                                        class="nav-btn pager-btn"
                                                        on:mousedown=|ev| ev.prevent_default()
                                                        on:click=move |_| {
                                                            cancel_interview_session(interview_req_seq, interview_session);
                                                            tool_exec_seq.set(tool_exec_seq.get_untracked().wrapping_add(1));
                                                            interview_session.set(None);
                                                            action_exec_state.set(None);
                                                        }
                                                    >
                                                        "Back"
                                                    </button>
                                                    <button
                                                        type="button"
                                                        class="nav-btn pager-btn"
                                                        on:mousedown=|ev| ev.prevent_default()
                                                        on:click=move |_| {
                                                            cancel_interview_session(interview_req_seq, interview_session);
                                                            tool_exec_seq.set(tool_exec_seq.get_untracked().wrapping_add(1));
                                                            interview_session.set(None);
                                                            panel_dismissed.set(true);
                                                        }
                                                    >
                                                        "Close"
                                                    </button>
                                                </div>
                                            </div>
                                            <div class="cursor-action-call cursor-interview-preview">{preview_view}</div>
                                            <div class="cursor-interview-messages">
                                                {sess.messages.into_iter().map(|m| {
                                                    let cls = if m.is_user {
                                                        "cursor-interview-msg user"
                                                    } else {
                                                        "cursor-interview-msg agent"
                                                    };
                                                    let role = if m.is_user { "You" } else { "Agent" };
                                                    view! {
                                                        <div class=cls>
                                                            <span class="cursor-interview-role">{role}</span>
                                                            <span class="cursor-interview-text">{m.text}</span>
                                                        </div>
                                                    }
                                                }).collect_view()}
                                                {is_running.then(|| view! {
                                                    <div class="cursor-interview-msg agent">
                                                        <span class="cursor-interview-role">{phase_label}</span>
                                                        {has_thinking.then(|| view! {
                                                            <pre class="chat-thinking-body">{sess.thinking_preview}</pre>
                                                        })}
                                                        {has_stream.then(|| view! {
                                                            <pre class="chat-stream-preview">{sess.stream_preview}</pre>
                                                        })}
                                                    </div>
                                                })}
                                                {sess.error.map(|err| view! {
                                                    <div class="cursor-action-error" role="alert">{err}</div>
                                                })}
                                                {maybe_exec.map(|exec| render_inline_interview_tool_exec(exec, open_request, last_open_seq))}
                                            </div>
                                            {if let Some(args) = prepared_for_rerun {
                                                view! {
                                                    <div class="cursor-interview-ready-row">
                                                        <button
                                                            type="button"
                                                            class="nav-btn go-btn pager-btn"
                                                            disabled=is_exec_running
                                                            on:mousedown=|ev| ev.prevent_default()
                                                            on:click=move |_| {
                                                                run_tool_now.run((
                                                                    tool_for_rerun.clone(),
                                                                    args.clone(),
                                                                    is_write_rerun,
                                                                ));
                                                            }
                                                        >
                                                            {if is_exec_running { "Running…" } else { "Re-run" }}
                                                        </button>
                                                    </div>
                                                }
                                                .into_any()
                                            } else {
                                                view! {
                                                    <form
                                                        class="cursor-interview-composer"
                                                        on:submit=move |ev| {
                                                            ev.prevent_default();
                                                            submit_interview_reply();
                                                        }
                                                    >
                                                        <input
                                                            type="text"
                                                            class="cursor-interview-input"
                                                            placeholder="Answer the agent's question…"
                                                            disabled=move || interview_session.with(|o| o.as_ref().is_some_and(|s| s.running))
                                                            prop:value=move || interview_reply_draft.get()
                                                            on:input=move |ev| interview_reply_draft.set(event_target_value(&ev))
                                                        />
                                                        <button
                                                            type="submit"
                                                            class="nav-btn go-btn pager-btn"
                                                            disabled=move || {
                                                                interview_reply_draft.with(|s| s.trim().is_empty())
                                                                    || interview_session.with(|o| o.as_ref().is_some_and(|s| s.running))
                                                            }
                                                        >
                                                            "Send"
                                                        </button>
                                                    </form>
                                                }
                                                .into_any()
                                            }}
                                        </div>
                                    }
                                    .into_any(),
                                );
                            }

                            let header_meta = maybe_status.as_ref().map(|st| {
                                let mut label = "Actions".to_owned();
                                if let Some(sym) = &st.symbol {
                                    label = format!("Actions for `{sym}`");
                                } else if let Some(lang_name) = &st.language {
                                    label = format!("{lang_name} actions");
                                }
                                let sub = match st.state {
                                    CursorActionsJobState::Running => st.phase.clone(),
                                    CursorActionsJobState::DeferredBusy => st
                                        .note
                                        .clone()
                                        .unwrap_or_else(|| "Busy — waiting…".to_owned()),
                                    CursorActionsJobState::Error => st
                                        .error
                                        .clone()
                                        .unwrap_or_else(|| "Failed to analyze cursor".to_owned()),
                                    _ => st
                                        .cpu_busy_pct
                                        .map(|p| format!("CPU {p}%"))
                                        .unwrap_or_default(),
                                };
                                (label, sub)
                            }).unwrap_or_else(|| ("Actions".to_owned(), String::new()));

                            let suggestions = maybe_status
                                .map(|st| st.suggestions)
                                .unwrap_or_default();

                            Some(
                                view! {
                                    <div class="cursor-actions-panel">
                                        <div class="cursor-actions-header">
                                            <div class="cursor-actions-title-group">
                                                <span class="cursor-actions-title">{header_meta.0}</span>
                                                {(!header_meta.1.is_empty()).then(|| view! {
                                                    <span class="cursor-actions-status">{header_meta.1}</span>
                                                })}
                                            </div>
                                            <button
                                                type="button"
                                                class="nav-btn pager-btn"
                                                on:mousedown=|ev| ev.prevent_default()
                                                on:click=move |_| {
                                                    cancel_cursor_actions_job(cursor_actions_seq, cursor_actions_job_id);
                                                    panel_dismissed.set(true);
                                                }
                                            >
                                                "Close"
                                            </button>
                                        </div>
                                        {(!suggestions.is_empty()).then(|| view! {
                                            <div class="cursor-actions-list">
                                                {suggestions.into_iter().map(|s| {
                                                    let has_missing = !s.missing_params.is_empty();
                                                    let mode_cls = if has_missing {
                                                        "cursor-action-badge ask"
                                                    } else {
                                                        "cursor-action-badge run"
                                                    };
                                                    let mode_text = if has_missing { "ask" } else { "run" };
                                                    let preview = render_preview_with_placeholders(&s.invocation_preview);
                                                    let s_for_click = s.clone();
                                                    view! {
                                                        <button
                                                            type="button"
                                                            class="cursor-action-row"
                                                            on:mousedown=|ev| ev.prevent_default()
                                                            on:click=move |_| {
                                                                if !s_for_click.missing_params.is_empty() {
                                                                    begin_interview(s_for_click.clone());
                                                                } else {
                                                                    run_tool_now.run((
                                                                        s_for_click.tool.clone(),
                                                                        s_for_click.args.clone(),
                                                                        s_for_click.is_write,
                                                                    ));
                                                                }
                                                            }
                                                        >
                                                            <div class="cursor-action-top">
                                                                <span class=mode_cls>{mode_text}</span>
                                                                {s.is_write.then(|| view! {
                                                                    <span class="cursor-action-badge write">"write"</span>
                                                                })}
                                                                <span class="cursor-action-label">{s.label}</span>
                                                                {(!s.rationale.is_empty()).then(|| view! {
                                                                    <span class="cursor-action-rationale">{s.rationale}</span>
                                                                })}
                                                            </div>
                                                            <div class="cursor-action-call">{preview}</div>
                                                        </button>
                                                    }
                                                }).collect_view()}
                                            </div>
                                        })}
                                        {maybe_exec.map(|exec| render_action_exec_result(exec, open_request, last_open_seq))}
                                    </div>
                                }
                                .into_any(),
                            )
                        }}
                    }
                    .into_any()
                }
            }}
        </section>
    }
}

fn render_jump_list(
    jumps: Vec<ToolJumpLocation>,
    open_request: RwSignal<Option<OpenFileRequest>>,
    last_open_seq: RwSignal<u64>,
) -> AnyView {
    view! {
        <div class="cursor-jump-list">
            {jumps.into_iter().map(|j| {
                let file = j.file;
                let line = j.line;
                view! {
                    <button
                        type="button"
                        class="cursor-jump-row"
                        on:mousedown=|ev| ev.prevent_default()
                        on:click=move |_| {
                            let next_seq = last_open_seq.get_untracked().wrapping_add(1);
                            open_request.set(Some(OpenFileRequest {
                                seq: next_seq,
                                path: file.clone(),
                                target_line: Some(line),
                                page: None,
                            }));
                        }
                    >
                        {j.label}
                    </button>
                }
            }).collect_view()}
        </div>
    }
    .into_any()
}

fn render_inline_interview_tool_exec(
    exec: ActionExecState,
    open_request: RwSignal<Option<OpenFileRequest>>,
    last_open_seq: RwSignal<u64>,
) -> AnyView {
    match exec {
        ActionExecState::Running {
            tool,
            phase,
            elapsed_ms,
            thinking_preview,
            stream_preview,
            logs,
        } => {
            let has_logs = !logs.is_empty();
            let has_thinking = !thinking_preview.trim().is_empty();
            let has_stream = !stream_preview.trim().is_empty();
            let log_text = logs.join("\n");
            let header = format!(
                "Tool · {tool} · {phase} · {}",
                format_elapsed(elapsed_ms)
            );
            view! {
                <div class="cursor-interview-msg tool running">
                    <span class="cursor-interview-role live">
                        <span class="chat-spinner" aria-hidden="true" />
                        {header}
                    </span>
                    {has_logs.then(|| view! {
                        <pre class="cursor-tool-log">{log_text}</pre>
                    })}
                    {has_thinking.then(|| view! {
                        <pre class="chat-thinking-body">{thinking_preview}</pre>
                    })}
                    {has_stream.then(|| view! {
                        <pre class="chat-stream-preview">{stream_preview}</pre>
                    })}
                </div>
            }
            .into_any()
        }
        ActionExecState::Succeeded {
            tool,
            is_write: _,
            elapsed_ms,
            summary,
            logs,
            raw_json,
            jumps,
        } => {
            let has_jumps = !jumps.is_empty();
            let has_logs = !logs.is_empty();
            let log_count = logs.len();
            let log_text = logs.join("\n");
            let header = format!("Tool · {tool} · Done ({})", format_elapsed(elapsed_ms));
            view! {
                <div class="cursor-interview-msg tool succeeded">
                    <span class="cursor-interview-role ok">{header}</span>
                    <span class="cursor-interview-text">{summary}</span>
                    {has_jumps.then(|| render_jump_list(jumps, open_request, last_open_seq))}
                    {if has_logs {
                        view! {
                            <details class="cursor-tool-log-details">
                                <summary>{format!("Tool log ({log_count} entries)")}</summary>
                                <pre class="cursor-tool-log">{log_text}</pre>
                            </details>
                        }
                        .into_any()
                    } else if !has_jumps {
                        view! {
                            <details class="cursor-tool-log-details">
                                <summary>"Raw output"</summary>
                                <pre class="cursor-action-raw">{raw_json}</pre>
                            </details>
                        }
                        .into_any()
                    } else {
                        ().into_any()
                    }}
                </div>
            }
            .into_any()
        }
        ActionExecState::Failed {
            tool,
            elapsed_ms,
            error,
            logs,
        } => {
            let has_logs = !logs.is_empty();
            let log_text = logs.join("\n");
            let header = format!("Tool · {tool} · Failed ({})", format_elapsed(elapsed_ms));
            view! {
                <div class="cursor-interview-msg tool failed">
                    <span class="cursor-interview-role err">{header}</span>
                    <div class="cursor-action-error" role="alert">{error}</div>
                    {has_logs.then(|| view! {
                        <pre class="cursor-tool-log">{log_text}</pre>
                    })}
                </div>
            }
            .into_any()
        }
    }
}

fn render_action_exec_result(
    exec: ActionExecState,
    open_request: RwSignal<Option<OpenFileRequest>>,
    last_open_seq: RwSignal<u64>,
) -> AnyView {
    match exec {
        ActionExecState::Running {
            tool,
            phase,
            elapsed_ms,
            thinking_preview,
            stream_preview,
            logs,
        } => {
            let has_logs = !logs.is_empty();
            let has_thinking = !thinking_preview.trim().is_empty();
            let has_stream = !stream_preview.trim().is_empty();
            let log_text = logs.join("\n");
            view! {
                <div class="cursor-action-result running">
                    <div class="cursor-action-result-summary">
                        {format!("Running {tool} · {phase} · {}", format_elapsed(elapsed_ms))}
                    </div>
                    {has_logs.then(|| view! {
                        <pre class="cursor-tool-log">{log_text}</pre>
                    })}
                    {has_thinking.then(|| view! {
                        <pre class="chat-thinking-body">{thinking_preview}</pre>
                    })}
                    {has_stream.then(|| view! {
                        <pre class="chat-stream-preview">{stream_preview}</pre>
                    })}
                </div>
            }
            .into_any()
        }
        ActionExecState::Failed {
            tool,
            elapsed_ms,
            error,
            logs,
        } => {
            let has_logs = !logs.is_empty();
            let log_text = logs.join("\n");
            view! {
                <div class="cursor-action-result failed" role="alert">
                    <div class="cursor-action-result-summary">
                        {format!("{tool} failed ({}): {error}", format_elapsed(elapsed_ms))}
                    </div>
                    {has_logs.then(|| view! {
                        <pre class="cursor-tool-log">{log_text}</pre>
                    })}
                </div>
            }
            .into_any()
        }
        ActionExecState::Succeeded {
            tool,
            is_write: _,
            elapsed_ms,
            summary,
            logs,
            raw_json,
            jumps,
        } => {
            let has_jumps = !jumps.is_empty();
            let has_logs = !logs.is_empty();
            let log_count = logs.len();
            let log_text = logs.join("\n");
            view! {
                <div class="cursor-action-result succeeded">
                    <div class="cursor-action-result-summary">
                        {format!("{tool} ({}): {summary}", format_elapsed(elapsed_ms))}
                    </div>
                    {has_jumps.then(|| render_jump_list(jumps, open_request, last_open_seq))}
                    {if has_logs {
                        view! {
                            <details class="cursor-tool-log-details">
                                <summary>{format!("Tool log ({log_count} entries)")}</summary>
                                <pre class="cursor-tool-log">{log_text}</pre>
                            </details>
                        }
                        .into_any()
                    } else if !has_jumps {
                        view! {
                            <pre class="cursor-action-raw">{raw_json}</pre>
                        }
                        .into_any()
                    } else {
                        ().into_any()
                    }}
                </div>
            }
            .into_any()
        }
    }
}

#[cfg(test)]
mod tests {
    use any_spawner::{CustomExecutor, Executor, PinnedFuture, PinnedLocalFuture};

    use super::*;

    struct NoopExecutor;

    impl CustomExecutor for NoopExecutor {
        fn spawn(&self, _fut: PinnedFuture<()>) {}
        fn spawn_local(&self, _fut: PinnedLocalFuture<()>) {}
        fn poll_local(&self) {}
    }

    fn sample_read(path: &str, content: &str, is_binary: bool) -> ReadFileOutput {
        let total_lines = if is_binary {
            None
        } else if content.is_empty() {
            Some(0)
        } else {
            Some(content.split('\n').count())
        };
        let end_line = total_lines.unwrap_or(0);
        ReadFileOutput {
            path: path.to_owned(),
            total_bytes: content.len() as u64,
            total_lines,
            start_line: if end_line == 0 { 0 } else { 1 },
            end_line,
            truncated: false,
            is_binary,
            content: content.to_owned(),
        }
    }

    fn render_file_view_full(
        initial_state: FileViewState,
        initial_baseline: DiskBaseline,
        initial_draft: &str,
        initial_save_status: SaveStatus,
        initial_cursor_status: Option<CursorActionsJobStatus>,
        initial_interview: Option<InterviewSessionView>,
        initial_exec: Option<ActionExecState>,
    ) -> String {
        let _ = Executor::init_custom_executor(NoopExecutor);
        let owner = Owner::new();
        owner.with(|| {
            untrack(|| {
                view! {
                    <FileViewInner
                        open_request=RwSignal::new(None)
                        selected_file_path=RwSignal::new(None)
                        on_file_saved=Callback::new(|_| {})
                        initial_state=initial_state
                        initial_baseline=initial_baseline
                        initial_draft=initial_draft.to_owned()
                        initial_save_status=initial_save_status
                        initial_cursor_status=initial_cursor_status
                        initial_interview=initial_interview
                        initial_exec=initial_exec
                    />
                }
                .to_html()
            })
        })
    }

    fn render_file_view(
        initial_state: FileViewState,
        initial_baseline: DiskBaseline,
        initial_draft: &str,
        initial_save_status: SaveStatus,
    ) -> String {
        render_file_view_full(
            initial_state,
            initial_baseline,
            initial_draft,
            initial_save_status,
            None,
            None,
            None,
        )
    }

    #[test]
    fn trailing_newline_helpers_preserve_exact_ending() {
        assert_eq!(detect_trailing_newline(0, 0), "");
        assert_eq!(detect_trailing_newline(0, 1), "\n");
        assert_eq!(detect_trailing_newline(5, 5), "");
        assert_eq!(detect_trailing_newline(5, 6), "\n");
        assert_eq!(detect_trailing_newline(5, 7), "\r\n");

        assert_eq!(reconstruct_disk_text("", 0, ""), "");
        assert_eq!(reconstruct_disk_text("", 1, "\n"), "\n");
        assert_eq!(reconstruct_disk_text("a\n", 3, "\n"), "a\n\n");
        assert_eq!(reconstruct_disk_text("hello", 7, "\r\n"), "hello\r\n");
        assert_eq!(reconstruct_disk_text("hello", 5, ""), "hello");

        assert_eq!(apply_trailing_newline("", "\n"), "");
        assert_eq!(apply_trailing_newline("hello", "\n"), "hello\n");
        assert_eq!(apply_trailing_newline("hello", "\r\n"), "hello\r\n");
        assert_eq!(apply_trailing_newline("a\n", "\n"), "a\n\n");
        assert_eq!(apply_trailing_newline("hello\n", ""), "hello\n");
        assert_eq!(apply_trailing_newline("hello", ""), "hello");
    }

    #[test]
    fn disk_baseline_tracks_saves_and_detects_external_changes() {
        // Empty file -> user writes "hello\n" -> re-read strips trailing \n -> matches baseline.
        let empty = DiskBaseline::empty();
        let (written, saved) = empty.after_save("hello\n".to_owned());
        assert_eq!(written, "hello\n");
        assert_eq!(saved.total_bytes, 6);
        let reread = DiskBaseline::from_loaded("hello".to_owned(), 6, "\n");
        assert!(disk_matches_baseline(&reread, &saved));

        // File with trailing LF -> user deletes all content -> empty file matches baseline.
        let with_lf = DiskBaseline::from_loaded("hello".to_owned(), 6, "\n");
        let (cleared_disk, cleared_baseline) = with_lf.after_save(String::new());
        assert_eq!(cleared_disk, "");
        assert_eq!(cleared_baseline.total_bytes, 0);
        assert!(disk_matches_baseline(&DiskBaseline::empty(), &cleared_baseline));

        // Same byte length, different bytes -> conflict.
        let expected = DiskBaseline::from_loaded("abc".to_owned(), 4, "\n");
        let modified_same_len = DiskBaseline::from_loaded("abd".to_owned(), 4, "\n");
        assert!(!disk_matches_baseline(&modified_same_len, &expected));

        // Trailing newline removed externally -> conflict.
        let no_nl = DiskBaseline::from_loaded("abc".to_owned(), 3, "");
        assert!(!disk_matches_baseline(&no_nl, &expected));

        // LF -> CRLF changed externally -> conflict.
        let crlf = DiskBaseline::from_loaded("abc".to_owned(), 5, "\r\n");
        assert!(!disk_matches_baseline(&crlf, &expected));
    }

    #[test]
    fn utf16_offsets_and_tab_editing_handle_unicode_and_multiline() {
        let s = "a→b😀c";
        assert_eq!(utf16_offset_to_byte_index(s, 0), 0);
        assert_eq!(utf16_offset_to_byte_index(s, 1), 1);
        assert_eq!(utf16_offset_to_byte_index(s, 2), 4);
        assert_eq!(utf16_offset_to_byte_index(s, 3), 5);
        assert_eq!(utf16_offset_to_byte_index(s, 5), 9);
        assert_eq!(byte_index_to_utf16_offset(s, 9), 5);

        let (inserted, s1, e1) = apply_tab_edit("let x = 1;", 0, 0, "    ", false);
        assert_eq!(inserted, "    let x = 1;");
        assert_eq!((s1, e1), (4, 4));

        let (indented, s2, e2) = apply_tab_edit("a\nb\nc", 0, 3, "  ", false);
        assert_eq!(indented, "  a\n  b\nc");
        assert_eq!((s2, e2), (2, 7));

        let (unindented, s3, e3) = apply_tab_edit("    a\n  b\n", 4, 9, "    ", true);
        assert_eq!(unindented, "a\nb\n");
        assert_eq!((s3, e3), (0, 3));

        let (tab_removed, s4, e4) = apply_tab_edit("\thello", 1, 1, "    ", true);
        assert_eq!(tab_removed, "hello");
        assert_eq!((s4, e4), (0, 0));
    }

    #[test]
    fn editable_rust_file_opens_directly_without_edit_or_done_buttons() {
        let content = "fn main() {\n    // hi\n    let s = \"ok\";\n}";
        let base = DiskBaseline::from_loaded(content.to_owned(), content.len() as u64 + 1, "\n");
        let meta = EditableFileMeta {
            path: "/repo/main.rs".to_owned(),
            lang: Language::Rust,
            load_seq: 1,
            target_line: None,
        };

        let clean_html = render_file_view(
            FileViewState::Editable(meta.clone()),
            base.clone(),
            content,
            SaveStatus::Idle,
        );
        assert!(clean_html.contains("editor-highlight"));
        assert!(clean_html.contains("editor-textarea"));
        assert!(clean_html.contains("editor-gutter"));
        assert!(clean_html.contains("tok-kw"));
        assert!(clean_html.contains("tok-fn"));
        assert!(clean_html.contains("tok-str"));
        assert!(clean_html.contains("tok-comment"));
        assert!(clean_html.contains(">Rust<"));
        assert!(!clean_html.contains(">Edit<"));
        assert!(!clean_html.contains(">Done<"));
        assert!(!clean_html.contains(">Revert<"));
        assert!(!clean_html.contains(">Modified<"));

        let dirty_html = render_file_view(
            FileViewState::Editable(meta),
            base,
            "fn changed() {}",
            SaveStatus::Idle,
        );
        assert!(dirty_html.contains(">Modified<"));
        assert!(dirty_html.contains(">Revert<"));
        assert!(!dirty_html.contains(">Edit<"));
        assert!(!dirty_html.contains(">Done<"));
    }

    #[test]
    fn target_line_renders_highlight_band_and_gutter_class() {
        let content = "line 1\nline 2\nline 3";
        let base = DiskBaseline::from_loaded(content.to_owned(), content.len() as u64 + 1, "\n");
        let meta = EditableFileMeta {
            path: "/repo/lib.rs".to_owned(),
            lang: Language::Rust,
            load_seq: 1,
            target_line: Some(3),
        };
        let html = render_file_view(FileViewState::Editable(meta), base, content, SaveStatus::Idle);
        assert!(html.contains("editor-target-line-band"));
        assert!(html.contains("top: 48px;"));
        assert!(html.contains("editor-gutter-line target-line"));
    }

    #[test]
    fn conflict_state_renders_banner_and_resolution_buttons() {
        let base = DiskBaseline::from_loaded("fn a() {}".to_owned(), 10, "\n");
        let meta = EditableFileMeta {
            path: "/repo/lib.rs".to_owned(),
            lang: Language::Rust,
            load_seq: 1,
            target_line: None,
        };
        let html = render_file_view(
            FileViewState::Editable(meta),
            base,
            "fn b() {}",
            SaveStatus::Conflict("File changed on disk.".to_owned()),
        );
        assert!(html.contains("editor-conflict"));
        assert!(html.contains(">Conflict<"));
        assert!(html.contains(">Reload from disk<"));
        assert!(html.contains(">Overwrite disk<"));
        assert!(html.contains("File changed on disk."));
    }

    #[test]
    fn readonly_binary_and_large_files_have_no_textarea_or_edit_button() {
        let bin_html = render_file_view(
            FileViewState::ReadOnly {
                file: sample_read("/repo/data.bin", "", true),
                reason: None,
            },
            DiskBaseline::empty(),
            "",
            SaveStatus::Idle,
        );
        assert!(!bin_html.contains("editor-textarea"));
        assert!(!bin_html.contains(">Edit<"));
        assert!(bin_html.contains("Binary file"));

        let mut large = sample_read("/repo/huge.rs", "fn big() {}", false);
        large.total_bytes = MAX_EDITABLE_BYTES + 1;
        let large_html = render_file_view(
            FileViewState::ReadOnly {
                file: large,
                reason: Some("Read-only (> 2 MB)".to_owned()),
            },
            DiskBaseline::empty(),
            "",
            SaveStatus::Idle,
        );
        assert!(!large_html.contains("editor-textarea"));
        assert!(!large_html.contains(">Edit<"));
        assert!(large_html.contains("Read-only (&gt; 2 MB)"));
        assert!(large_html.contains("tok-kw"));
    }

    #[test]
    fn cursor_line_col_placeholders_and_jump_location_helpers() {
        assert_eq!(utf16_offset_to_line_col("abc\ndef", 0), (1, 1));
        assert_eq!(utf16_offset_to_line_col("abc\ndef", 3), (1, 4));
        assert_eq!(utf16_offset_to_line_col("abc\ndef", 4), (2, 1));
        assert_eq!(utf16_offset_to_line_col("a😀b\nc", 3), (1, 4));
        assert_eq!(utf16_offset_to_line_col("a😀b\nc", 5), (2, 1));

        assert_eq!(
            split_preview_placeholders("rust__find_references(line=1)"),
            vec![("rust__find_references(line=1)".to_owned(), false)]
        );
        assert_eq!(
            split_preview_placeholders("rust__rename_symbol(new_name=<new_name>, x=<val>)"),
            vec![
                ("rust__rename_symbol(new_name=".to_owned(), false),
                ("<new_name>".to_owned(), true),
                (", x=".to_owned(), false),
                ("<val>".to_owned(), true),
                (")".to_owned(), false),
            ]
        );

        let refs = extract_jump_locations(
            "rust__find_references",
            &serde_json::json!({
                "references": [
                    { "file": "src/lib.rs", "line": 12, "col": 5, "line_text": "foo();" }
                ]
            }),
        );
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].file, "src/lib.rs");
        assert_eq!(refs[0].line, 12);
        assert!(refs[0].label.contains("foo();"));

        let diags = extract_jump_locations(
            "rust__diagnostics",
            &serde_json::json!({
                "diagnostics": [
                    { "file": "src/main.rs", "line": 3, "col": 1, "level": "warning", "message": "unused" }
                ]
            }),
        );
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].file, "src/main.rs");
        assert!(diags[0].label.contains("[warning]"));
    }

    #[test]
    fn cursor_actions_panel_and_interview_render_expected_controls() {
        let content = "fn foo() {}";
        let base = DiskBaseline::from_loaded(content.to_owned(), content.len() as u64 + 1, "\n");
        let meta = EditableFileMeta {
            path: "/repo/src/lib.rs".to_owned(),
            lang: Language::Rust,
            load_seq: 1,
            target_line: None,
        };

        let status = CursorActionsJobStatus {
            id: "ca-1".to_owned(),
            state: CursorActionsJobState::Done,
            phase: "Done".to_owned(),
            elapsed_ms: 20,
            language: Some("rust".to_owned()),
            symbol: Some("foo".to_owned()),
            cpu_busy_pct: Some(12),
            note: None,
            suggestions: vec![
                CursorToolSuggestion {
                    id: "s1".to_owned(),
                    tool: "rust__find_references".to_owned(),
                    label: "Find references".to_owned(),
                    rationale: "Identifier under cursor".to_owned(),
                    invocation_preview: "rust__find_references(line=1, col=4)".to_owned(),
                    is_write: false,
                    args: serde_json::json!({ "line": 1, "col": 4 }),
                    missing_params: Vec::new(),
                },
                CursorToolSuggestion {
                    id: "s2".to_owned(),
                    tool: "rust__rename_symbol".to_owned(),
                    label: "Rename `foo`".to_owned(),
                    rationale: "Rename symbol".to_owned(),
                    invocation_preview: "rust__rename_symbol(line=1, col=4, new_name=<new_name>)"
                        .to_owned(),
                    is_write: true,
                    args: serde_json::json!({ "line": 1, "col": 4, "new_name": "<new_name>" }),
                    missing_params: vec![droska_ui_proto::CursorActionMissingParam {
                        name: "new_name".to_owned(),
                        placeholder: "<new_name>".to_owned(),
                        description: "New identifier name".to_owned(),
                        prompt: "What new name?".to_owned(),
                    }],
                },
            ],
            error: None,
        };
        let list_html = render_file_view_full(
            FileViewState::Editable(meta.clone()),
            base.clone(),
            content,
            SaveStatus::Idle,
            Some(status),
            None,
            None,
        );
        assert!(list_html.contains("cursor-actions-panel"));
        assert!(list_html.contains(">run<"));
        assert!(list_html.contains(">ask<"));
        assert!(list_html.contains("cursor-placeholder"));
        assert!(list_html.contains("&lt;new_name&gt;"));

        let interview = InterviewSessionView {
            session_id: Some("ci-sess-1".to_owned()),
            job_id: None,
            tool: "rust__rename_symbol".to_owned(),
            is_write: true,
            invocation_preview: "rust__rename_symbol(new_name=<new_name>)".to_owned(),
            file_path: "/repo/src/lib.rs".to_owned(),
            line: 1,
            col: 4,
            messages: vec![InterviewMessage {
                is_user: false,
                text: "What should `foo` be renamed to?".to_owned(),
            }],
            running: false,
            phase: "Waiting for reply".to_owned(),
            thinking_preview: String::new(),
            stream_preview: String::new(),
            prepared_args: None,
            error: None,
        };
        let int_html = render_file_view_full(
            FileViewState::Editable(meta.clone()),
            base.clone(),
            content,
            SaveStatus::Idle,
            None,
            Some(interview.clone()),
            None,
        );
        assert!(int_html.contains("cursor-interview-panel"));
        assert!(int_html.contains("What should `foo` be renamed to?"));
        assert!(int_html.contains("cursor-interview-composer"));
        assert!(int_html.contains(">Send<"));

        let running_exec = ActionExecState::Running {
            tool: "python__rename_identifier".to_owned(),
            phase: "Turn 2/12 — Running `bash`…".to_owned(),
            elapsed_ms: 2300,
            thinking_preview: "Analyzing lexical scopes".to_owned(),
            stream_preview: String::new(),
            logs: vec![
                "-> bash: python3 -B -c ...".to_owned(),
                "<- bash (ok) exit_code=0".to_owned(),
            ],
        };
        let mut ready_interview = interview;
        ready_interview.prepared_args = Some(serde_json::json!({ "new_name": "bar" }));
        let running_html = render_file_view_full(
            FileViewState::Editable(meta.clone()),
            base.clone(),
            content,
            SaveStatus::Idle,
            None,
            Some(ready_interview.clone()),
            Some(running_exec),
        );
        assert!(running_html.contains("cursor-interview-msg tool running"));
        assert!(running_html.contains("cursor-tool-log"));
        assert!(running_html.contains("Analyzing lexical scopes"));
        assert!(running_html.contains("chat-thinking-body"));
        assert!(running_html.contains("Turn 2/12"));
        assert!(running_html.contains("2.3s"));
        assert!(running_html.contains("Running…"));

        let done_exec = ActionExecState::Succeeded {
            tool: "python__rename_identifier".to_owned(),
            is_write: true,
            elapsed_ms: 4100,
            summary: "Renamed fh to file_handle".to_owned(),
            logs: vec!["-> bash: python3 -B ...".to_owned()],
            raw_json: "{}".to_owned(),
            jumps: Vec::new(),
        };
        let done_html = render_file_view_full(
            FileViewState::Editable(meta),
            base,
            content,
            SaveStatus::Idle,
            None,
            Some(ready_interview),
            Some(done_exec),
        );
        assert!(done_html.contains("cursor-interview-msg tool succeeded"));
        assert!(done_html.contains("Renamed fh to file_handle"));
        assert!(done_html.contains("Tool log (1 entries)"));
        assert!(done_html.contains("cursor-tool-log"));
        assert!(done_html.contains("Re-run"));
    }
}
