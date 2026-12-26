use std::collections::HashSet;
use std::path::Path;

pub use droska_infer_proto::tokenizer::ChatMessage;
use droska_protocol::{
    ChatMessageRole, ChatToolTrace, ChatTurn, FindFilesOutput, GitDiffOutput, GitLogOutput,
    GrepOutput, ListDirOutput, ReadFileOutput, Role, ToolError, ToolErrorCode,
};
use droska_tools::ToolRegistry;
use droska_ui_proto::UiAction;
use serde_json::Value;

use crate::backend::{
    BackendProvider, ChatBackend, ToolResultMessage, format_tool_schema_correction_hint,
    schema_tool_names, tool_descriptor_to_schema, truncate_utf8, truncate_with_marker,
    unknown_tool_hint,
};
use crate::error::AgentError;

/// Outcome returned by a host-supplied web-chat UI tool invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatUiToolOutcome {
    pub ok: bool,
    pub content: String,
    pub action: Option<UiAction>,
}

/// Optional UI-control tool provider scoped to interactive web chat sessions.
pub trait ChatUiTools: Sync {
    fn schemas(&self) -> Vec<Value>;
    fn invoke(&self, name: &str, args: &Value) -> Option<ChatUiToolOutcome>;
}

/// Successful response payload for an ephemeral read-only chat turn.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatResponse {
    pub reply: String,
    pub tool_calls: Vec<ChatToolTrace>,
    pub ui_actions: Vec<UiAction>,
    pub history_delta: Vec<ChatMessage>,
}

const MAX_TOOL_TURNS: usize = 12;
const MAX_TOOL_RESULT_BYTES: usize = 24_000;
const MAX_ARGS_PREVIEW_BYTES: usize = 160;

const FINAL_TURN_WARNING: &str = "\n\n[Tool turn limit reached. Do NOT call any more tools; synthesize and present your final answer to the user now based on what you have gathered.]";
const EMPTY_REPLY_RETRY_PROMPT: &str =
    "Your previous reply was empty. Please provide your answer to the user in plain text now.";

/// Incremental progress events emitted while answering an ephemeral read-only chat turn.
pub enum ChatProgressEvent {
    Phase(String),
    TurnStart { starts_in_thinking: bool },
    Chunk(String),
    ToolCall(ChatToolTrace),
    UiAction(UiAction),
}

fn build_chat_system_prompt(root: &Path, model_identity: &str, tool_names: &[String]) -> String {
    let tools_list = if tool_names.is_empty() {
        "(none)".to_owned()
    } else {
        tool_names
            .iter()
            .map(|name| format!("`{name}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let has_ui_tools = tool_names.iter().any(|name| name.starts_with("ui__"));
    let ui_guidance = if has_ui_tools {
        "\n\
         - UI actions (`ui__*`) execute immediately in the user's browser:\n\
           - To open or focus a file/symbol, first find the file and exact 1-based line number using read-only tools (`find_files`, `recursive_grep`, `read_file`), then call `ui__open_file` with `path` and `line`.\n\
           - To open or close a drawer (`files`, `tools`, `mikado`, `tickets`, `eval`, `chat`), call `ui__set_drawer`.\n\
           - To show evaluation results (latest or a specific run/challenge), call `ui__open_eval`."
    } else {
        ""
    };
    format!(
        "You are Droska's read-only project assistant (an ephemeral side-question / `btw` chat).\n\
         You are powered by {model_identity}.\n\
         Workspace root: {}\n\
         \n\
         Answer the user's questions about the current project accurately and concisely.\n\
         You cannot modify files, run write operations, or create tickets — this conversation is ephemeral and never modifies repository state.\n\
         \n\
         Available read-only tools: {tools_list}\n\
         \n\
         Rules:\n\
         - Pass workspace-relative paths (e.g. `.` or `src/lib.rs`) to tools; relative paths resolve against the workspace root.\n\
         - Use `recursive_grep` to search across files and subdirectories, `find_files` to locate files by path, `list_dir` to inspect a directory, and `read_file` (with `start_line`/`end_line` for large files) to verify code.\n\
         - Verify files, symbols, and git history with your tools instead of guessing.{ui_guidance}",
        root.display()
    )
}

fn format_args_preview(args: &Value) -> String {
    let compact = serde_json::to_string(args).unwrap_or_else(|_| "{}".to_owned());
    truncate_with_marker(compact, MAX_ARGS_PREVIEW_BYTES)
}

fn chat_tool_schemas(registry: &ToolRegistry) -> Vec<Value> {
    registry
        .descriptors_for_role(Role::Requester)
        .into_iter()
        .map(|desc| tool_descriptor_to_schema(&desc))
        .collect()
}

fn display_rel_path(raw_path: &str, root: &Path) -> String {
    let p = Path::new(raw_path);
    if let Ok(rel) = p.strip_prefix(root) {
        let s = rel.to_string_lossy().replace('\\', "/");
        return if s.is_empty() { ".".to_owned() } else { s };
    }
    if let Ok(canon_root) = std::fs::canonicalize(root)
        && let Ok(rel) = p.strip_prefix(&canon_root)
    {
        let s = rel.to_string_lossy().replace('\\', "/");
        return if s.is_empty() { ".".to_owned() } else { s };
    }
    raw_path.replace('\\', "/")
}

fn format_read_file_output(out: &ReadFileOutput, root: &Path, max_bytes: usize) -> String {
    let rel_path = display_rel_path(&out.path, root);
    if out.is_binary {
        return format!("[Binary file {rel_path} ({} bytes)]", out.total_bytes);
    }
    if out.content.is_empty() {
        if out.total_lines == Some(0) || out.total_bytes == 0 {
            return format!("[Empty file {rel_path} (0 lines)]");
        }
        return match out.total_lines {
            Some(total) => format!("[No lines in requested range for {rel_path} (total lines: {total}).]"),
            None => format!("[No lines in requested range for {rel_path}.]"),
        };
    }

    let first = out.start_line.max(1);
    let max_line_no = out.end_line.max(first);
    let make_footer = |last: usize, has_more: bool| -> String {
        match (out.total_lines, has_more) {
            (Some(total), true) => format!(
                "[Showing lines {first}-{last} of {total} in {rel_path}. Pass start_line={} to read more.]",
                last + 1
            ),
            (None, true) => format!(
                "[Showing lines {first}-{last} in {rel_path}. Pass start_line={} to read more.]",
                last + 1
            ),
            (Some(total), false) => {
                format!("[Showing lines {first}-{last} of {total} in {rel_path}.]")
            }
            (None, false) => format!("[Showing lines {first}-{last} in {rel_path}.]"),
        }
    };

    let worst_footer_len = make_footer(max_line_no + 1, true).len() + 1;
    let body_budget = max_bytes.saturating_sub(worst_footer_len);

    let mut body = String::new();
    let mut last_shown = first;
    let mut capped = false;

    for (idx, line) in out.content.split('\n').enumerate() {
        let line_no = first + idx;
        let formatted = format!("{line_no}: {line}");
        let sep_len = usize::from(!body.is_empty());
        if body.len() + sep_len + formatted.len() <= body_budget {
            if !body.is_empty() {
                body.push('\n');
            }
            body.push_str(&formatted);
            last_shown = line_no;
        } else {
            if body.is_empty() {
                let marker = "... [line truncated]";
                let (head, _) =
                    truncate_utf8(&formatted, body_budget.saturating_sub(marker.len()));
                body.push_str(head);
                body.push_str(marker);
                last_shown = line_no;
            }
            capped = true;
            break;
        }
    }

    let has_more = capped || out.truncated || out.total_lines.is_some_and(|total| last_shown < total);
    let footer = make_footer(last_shown, has_more);
    if body.is_empty() {
        footer
    } else {
        format!("{body}\n{footer}")
    }
}

fn format_list_dir_output(out: &ListDirOutput, root: &Path, max_bytes: usize) -> String {
    let rel_dir = display_rel_path(&out.path, root);
    let header = format!("{rel_dir}:");
    if out.entries.is_empty() {
        return format!("{header}\n(empty)");
    }

    let total = out.entries.len();
    let worst_footer = format!("[Showing {total} of {total} entries in {rel_dir}.]");
    let body_budget = max_bytes.saturating_sub(worst_footer.len() + 1);

    let mut body = header;
    let mut shown = 0usize;
    for entry in &out.entries {
        let line = if entry.is_dir {
            format!("{}/", entry.name)
        } else {
            entry.name.clone()
        };
        if body.len() + 1 + line.len() > body_budget {
            break;
        }
        body.push('\n');
        body.push_str(&line);
        shown += 1;
    }

    if shown < total {
        format!("{body}\n[Showing {shown} of {total} entries in {rel_dir}.]")
    } else {
        body
    }
}

fn format_find_files_output(out: &FindFilesOutput, root: &Path, max_bytes: usize) -> String {
    let rel_base = display_rel_path(&out.path, root);
    if out.files.is_empty() {
        return format!("[0 files matched under {rel_base}.]");
    }

    let total = out.total_matches.max(out.files.len());
    let make_footer = |shown: usize, truncated: bool| -> String {
        if truncated {
            format!(
                "[Showing {shown} of {total} files under {rel_base} (truncated). Narrow `path` or pass `pattern` to filter.]"
            )
        } else {
            let noun = if shown == 1 { "file" } else { "files" };
            format!("[{shown} {noun} under {rel_base}.]")
        }
    };
    let worst_footer_len = make_footer(total, true).len() + 1;
    let body_budget = max_bytes.saturating_sub(worst_footer_len);

    let mut body = String::new();
    let mut shown = 0usize;
    let mut capped = false;
    for file in &out.files {
        let display_file = if Path::new(file).is_absolute() {
            display_rel_path(file, root)
        } else if rel_base == "." {
            file.clone()
        } else {
            format!("{rel_base}/{file}")
        };
        let sep_len = usize::from(!body.is_empty());
        if body.len() + sep_len + display_file.len() > body_budget {
            capped = true;
            break;
        }
        if !body.is_empty() {
            body.push('\n');
        }
        body.push_str(&display_file);
        shown += 1;
    }

    let footer = make_footer(shown, out.truncated || capped);
    if body.is_empty() {
        footer
    } else {
        format!("{body}\n{footer}")
    }
}

fn format_grep_output(out: &GrepOutput, root: &Path, max_bytes: usize) -> String {
    if out.matches.is_empty() {
        return format!("[0 matches across {} files.]", out.files_searched);
    }

    let max_offset = out.offset + out.matches.len();
    let make_footer = |shown: usize, next_offset: Option<usize>| -> String {
        match next_offset {
            Some(next) => format!(
                "[Showing {shown} matches (offset {}, {} files searched, truncated). Pass offset={next} to see more.]",
                out.offset, out.files_searched
            ),
            None => format!("[{shown} matches across {} files.]", out.files_searched),
        }
    };
    let worst_footer_len = make_footer(out.matches.len(), Some(max_offset)).len() + 1;
    let body_budget = max_bytes.saturating_sub(worst_footer_len);

    let mut body = String::new();
    let mut shown = 0usize;
    let mut capped = false;
    for m in &out.matches {
        let rel = display_rel_path(&m.path, root);
        let entry = format!("{rel}:{}: {}", m.line_number, m.line);
        let sep_len = usize::from(!body.is_empty());
        if body.len() + sep_len + entry.len() <= body_budget {
            if !body.is_empty() {
                body.push('\n');
            }
            body.push_str(&entry);
            shown += 1;
        } else {
            if body.is_empty() {
                let marker = "... [line truncated]";
                let (head, _) =
                    truncate_utf8(&entry, body_budget.saturating_sub(marker.len()));
                body.push_str(head);
                body.push_str(marker);
                shown += 1;
            }
            capped = true;
            break;
        }
    }

    let next_offset = if capped {
        Some(out.offset + shown)
    } else if out.truncated {
        out.next_offset.or(Some(out.offset + shown))
    } else {
        None
    };
    let footer = make_footer(shown, next_offset);
    if body.is_empty() {
        footer
    } else {
        format!("{body}\n{footer}")
    }
}

fn format_git_diff_output(out: &GitDiffOutput, max_bytes: usize) -> String {
    if out.diff.trim().is_empty() {
        return "[No diff.]".to_owned();
    }
    let note = "\n[Diff truncated. Narrow with `path`, `from_ref`, or `to_ref`.]";
    let body_budget = max_bytes.saturating_sub(note.len());
    if out.diff.len() > body_budget {
        let (head, _) = truncate_utf8(&out.diff, body_budget);
        format!("{head}{note}")
    } else if out.truncated {
        format!("{}{note}", out.diff)
    } else {
        out.diff.clone()
    }
}

fn format_git_log_output(out: &GitLogOutput, max_bytes: usize) -> String {
    if out.commits.is_empty() {
        return "[No commits.]".to_owned();
    }

    let total = out.commits.len();
    let worst_footer = format!("[Showing {total} of {total} commits.]");
    let body_budget = max_bytes.saturating_sub(worst_footer.len() + 1);

    let mut body = String::new();
    let mut shown = 0usize;
    for commit in &out.commits {
        let short_sha: String = commit.sha.chars().take(7).collect();
        let line = format!("{short_sha} {} {}: {}", commit.date, commit.author, commit.subject);
        let sep_len = usize::from(!body.is_empty());
        if body.len() + sep_len + line.len() > body_budget {
            break;
        }
        if !body.is_empty() {
            body.push('\n');
        }
        body.push_str(&line);
        shown += 1;
    }

    if shown < total {
        format!("{body}\n[Showing {shown} of {total} commits.]")
    } else {
        body
    }
}

fn format_chat_tool_output(tool_name: &str, val: &Value, root: &Path) -> String {
    format_chat_tool_output_capped(tool_name, val, root, MAX_TOOL_RESULT_BYTES)
}

fn format_chat_tool_output_capped(
    tool_name: &str,
    val: &Value,
    root: &Path,
    max_bytes: usize,
) -> String {
    match tool_name {
        "read_file" => {
            if let Ok(out) = serde_json::from_value::<ReadFileOutput>(val.clone()) {
                return format_read_file_output(&out, root, max_bytes);
            }
        }
        "list_dir" => {
            if let Ok(out) = serde_json::from_value::<ListDirOutput>(val.clone()) {
                return format_list_dir_output(&out, root, max_bytes);
            }
        }
        "find_files" => {
            if let Ok(out) = serde_json::from_value::<FindFilesOutput>(val.clone()) {
                return format_find_files_output(&out, root, max_bytes);
            }
        }
        "recursive_grep" | "grep" => {
            if let Ok(out) = serde_json::from_value::<GrepOutput>(val.clone()) {
                return format_grep_output(&out, root, max_bytes);
            }
        }
        "git__diff" => {
            if let Ok(out) = serde_json::from_value::<GitDiffOutput>(val.clone()) {
                return format_git_diff_output(&out, max_bytes);
            }
        }
        "git__log" => {
            if let Ok(out) = serde_json::from_value::<GitLogOutput>(val.clone()) {
                return format_git_log_output(&out, max_bytes);
            }
        }
        _ => {}
    }

    let text = serde_json::to_string(val).unwrap_or_else(|_| val.to_string());
    truncate_with_marker(text, max_bytes)
}

fn format_chat_tool_error(
    tool_name: &str,
    args: &Value,
    err: &ToolError,
    schemas: &[Value],
) -> String {
    match err.code {
        ToolErrorCode::InvalidInput => {
            let hint = format_tool_schema_correction_hint(tool_name, args, schemas);
            format!("error ({:?}): {}\n\n{hint}", err.code, err.message)
        }
        ToolErrorCode::NotFound => {
            if err.message.starts_with("unknown tool") {
                unknown_tool_hint(tool_name, schemas)
            } else {
                format!(
                    "error ({:?}): {}\nHint: Verify workspace-relative paths with `list_dir` or `find_files`.",
                    err.code, err.message
                )
            }
        }
        _ => format!("error ({:?}): {}", err.code, err.message),
    }
}

fn split_chat_turns(messages: &[ChatTurn]) -> Result<(Vec<ChatMessage>, &str), AgentError> {
    let Some(last) = messages.last() else {
        return Err(AgentError::InvalidArgs(
            "messages must not be empty".to_owned(),
        ));
    };
    if last.role != ChatMessageRole::User || last.content.trim().is_empty() {
        return Err(AgentError::InvalidArgs(
            "last chat message must be a non-empty user message".to_owned(),
        ));
    }
    let history = messages[..messages.len() - 1]
        .iter()
        .map(|turn| match turn.role {
            ChatMessageRole::User => ChatMessage::user(turn.content.clone()),
            ChatMessageRole::Assistant => {
                ChatMessage::assistant(Some(turn.content.clone()), None, Vec::new())
            }
        })
        .collect();
    Ok((history, last.content.as_str()))
}

/// Run one ephemeral read-only chat turn against `backend` using structured prior `history`.
/// Never records transcripts or mutates repository state.
#[allow(clippy::too_many_arguments)]
pub fn run_ephemeral_chat_session_with_backend(
    backend: &mut dyn ChatBackend,
    registry: &ToolRegistry,
    root: &Path,
    model_identity: &str,
    history: &[ChatMessage],
    user_message: &str,
    ui_tools: Option<&dyn ChatUiTools>,
    is_cancelled: &dyn Fn() -> bool,
    on_event: &mut dyn FnMut(ChatProgressEvent),
) -> Result<ChatResponse, AgentError> {
    if user_message.trim().is_empty() {
        return Err(AgentError::InvalidArgs(
            "user message must not be empty".to_owned(),
        ));
    }
    if is_cancelled() {
        return Err(AgentError::ContractViolation(
            "chat request cancelled".to_owned(),
        ));
    }

    let mut tools = chat_tool_schemas(registry);
    if let Some(extra) = ui_tools {
        tools.extend(extra.schemas());
    }
    let tool_names = schema_tool_names(&tools);
    let allowed_tools: HashSet<String> = tool_names.iter().cloned().collect();
    let system_prompt = build_chat_system_prompt(root, model_identity, &tool_names);

    let mut history_delta = vec![ChatMessage::user(user_message)];
    let mut tool_calls = Vec::new();
    let mut ui_actions = Vec::new();
    let mut retried_empty = false;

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
            user_message,
            &tools,
            &mut on_chunk,
        )?
    };

    for turn_idx in 0..MAX_TOOL_TURNS {
        if is_cancelled() {
            return Err(AgentError::ContractViolation(
                "chat request cancelled".to_owned(),
            ));
        }

        if parsed.tool_calls.is_empty() {
            let reply = parsed.content.as_deref().unwrap_or("").trim();
            if reply.is_empty() && !retried_empty {
                retried_empty = true;
                on_event(ChatProgressEvent::Phase("Thinking…".to_owned()));
                on_event(ChatProgressEvent::TurnStart {
                    starts_in_thinking: backend.starts_in_thinking(),
                });
                parsed = {
                    let mut on_chunk = |chunk: &str| {
                        on_event(ChatProgressEvent::Chunk(chunk.to_owned()));
                    };
                    backend.continue_with_user_message(EMPTY_REPLY_RETRY_PROMPT, &mut on_chunk)?
                };
                if parsed.tool_calls.is_empty() {
                    let retry_reply = parsed.content.as_deref().unwrap_or("").trim().to_owned();
                    history_delta.push(ChatMessage::assistant(
                        (!retry_reply.is_empty()).then(|| retry_reply.clone()),
                        parsed.reasoning_content,
                        Vec::new(),
                    ));
                    return Ok(ChatResponse {
                        reply: retry_reply,
                        tool_calls,
                        ui_actions,
                        history_delta,
                    });
                }
            } else {
                let final_reply = reply.to_owned();
                history_delta.push(ChatMessage::assistant(
                    (!final_reply.is_empty()).then(|| final_reply.clone()),
                    parsed.reasoning_content,
                    Vec::new(),
                ));
                return Ok(ChatResponse {
                    reply: final_reply,
                    tool_calls,
                    ui_actions,
                    history_delta,
                });
            }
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
                    "chat request cancelled".to_owned(),
                ));
            }
            on_event(ChatProgressEvent::Phase(format!(
                "Running {} (step {})…",
                call.name,
                turn_idx + 1
            )));
            let args_preview = format_args_preview(&call.arguments);
            let (ok, content) =
                if let Some(outcome) = ui_tools.and_then(|u| u.invoke(&call.name, &call.arguments))
                {
                    if let Some(action) = outcome.action {
                        ui_actions.push(action.clone());
                        on_event(ChatProgressEvent::UiAction(action));
                    }
                    (outcome.ok, outcome.content)
                } else if !allowed_tools.contains(&call.name) {
                    (false, unknown_tool_hint(&call.name, &tools))
                } else {
                    match registry.invoke_json_in(
                        Role::Requester,
                        &call.name,
                        call.arguments.clone(),
                        Some(root),
                    ) {
                        Ok(val) => (true, format_chat_tool_output(&call.name, &val, root)),
                        Err(err) => (
                            false,
                            format_chat_tool_error(&call.name, &call.arguments, &err, &tools),
                        ),
                    }
                };
            let trace = ChatToolTrace {
                tool: call.name,
                args_preview,
                ok,
            };
            on_event(ChatProgressEvent::ToolCall(trace.clone()));
            tool_calls.push(trace);
            results.push(ToolResultMessage {
                call_id: call.id,
                content,
            });
        }

        if turn_idx + 1 == MAX_TOOL_TURNS
            && let Some(last_result) = results.last_mut()
        {
            last_result.content.push_str(FINAL_TURN_WARNING);
        }

        for result in &results {
            history_delta.push(ChatMessage::tool(
                result.content.clone(),
                result.call_id.clone(),
            ));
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

    if parsed.tool_calls.is_empty()
        && parsed.content.as_deref().unwrap_or("").trim().is_empty()
        && !retried_empty
        && !is_cancelled()
    {
        on_event(ChatProgressEvent::Phase("Thinking…".to_owned()));
        on_event(ChatProgressEvent::TurnStart {
            starts_in_thinking: backend.starts_in_thinking(),
        });
        parsed = {
            let mut on_chunk = |chunk: &str| {
                on_event(ChatProgressEvent::Chunk(chunk.to_owned()));
            };
            backend.continue_with_user_message(EMPTY_REPLY_RETRY_PROMPT, &mut on_chunk)?
        };
    }

    let reply = match parsed.content {
        Some(text) if !text.trim().is_empty() => text.trim().to_owned(),
        _ => format!(
            "Reached read-only tool turn limit ({MAX_TOOL_TURNS}). Try asking a narrower question."
        ),
    };
    history_delta.push(ChatMessage::assistant(
        Some(reply.clone()),
        parsed.reasoning_content,
        Vec::new(),
    ));
    Ok(ChatResponse {
        reply,
        tool_calls,
        ui_actions,
        history_delta,
    })
}

/// Run one ephemeral read-only chat turn against `backend` from flat [`ChatTurn`] messages.
pub fn run_ephemeral_chat_with_backend(
    backend: &mut dyn ChatBackend,
    registry: &ToolRegistry,
    root: &Path,
    messages: &[ChatTurn],
    ui_tools: Option<&dyn ChatUiTools>,
    is_cancelled: &dyn Fn() -> bool,
    on_event: &mut dyn FnMut(ChatProgressEvent),
) -> Result<ChatResponse, AgentError> {
    let (history, latest_user) = split_chat_turns(messages)?;
    run_ephemeral_chat_session_with_backend(
        backend,
        registry,
        root,
        "Droska assistant",
        &history,
        latest_user,
        ui_tools,
        is_cancelled,
        on_event,
    )
}

/// Execute an ephemeral read-only chat turn via [`BackendProvider`] with full structured `history`.
#[allow(clippy::too_many_arguments)]
pub fn run_ephemeral_chat_session_with_progress(
    provider: &BackendProvider,
    registry: &ToolRegistry,
    root: &Path,
    history: &[ChatMessage],
    user_message: &str,
    ui_tools: Option<&dyn ChatUiTools>,
    is_cancelled: &dyn Fn() -> bool,
    on_event: &mut dyn FnMut(ChatProgressEvent),
) -> Result<ChatResponse, AgentError> {
    if user_message.trim().is_empty() {
        return Err(AgentError::InvalidArgs(
            "user message must not be empty".to_owned(),
        ));
    }
    if is_cancelled() {
        return Err(AgentError::ContractViolation(
            "chat request cancelled".to_owned(),
        ));
    }
    let model_identity = provider.model_identity();
    on_event(ChatProgressEvent::Phase("Loading model…".to_owned()));
    provider.with_chat_backend(|backend, _| {
        run_ephemeral_chat_session_with_backend(
            backend,
            registry,
            root,
            &model_identity,
            history,
            user_message,
            ui_tools,
            is_cancelled,
            on_event,
        )
    })
}

/// Convenience wrapper executing an ephemeral read-only chat turn via [`BackendProvider`].
pub fn run_ephemeral_chat_with_progress(
    provider: &BackendProvider,
    registry: &ToolRegistry,
    root: &Path,
    messages: &[ChatTurn],
    ui_tools: Option<&dyn ChatUiTools>,
    is_cancelled: &dyn Fn() -> bool,
    on_event: &mut dyn FnMut(ChatProgressEvent),
) -> Result<ChatResponse, AgentError> {
    let (history, latest_user) = split_chat_turns(messages)?;
    run_ephemeral_chat_session_with_progress(
        provider,
        registry,
        root,
        &history,
        latest_user,
        ui_tools,
        is_cancelled,
        on_event,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use droska_infer_proto::tokenizer::{ChatRole, ParsedAssistantResponse, ToolCall};
    use droska_protocol::{DirEntryInfo, EntryKind, GitLogEntry, GrepMatch};
    use serde_json::json;

    use super::*;

    static NEXT_TEST_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "droska-chat-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct RecordingFakeBackend {
        turns: VecDeque<ParsedAssistantResponse>,
        starts_in_thinking: bool,
        seen_system: Vec<String>,
        seen_history: Vec<Vec<ChatMessage>>,
        seen_user: Vec<String>,
        seen_tools: Vec<Vec<String>>,
        seen_tool_results: Vec<Vec<ToolResultMessage>>,
        seen_user_continuations: Vec<String>,
    }

    impl RecordingFakeBackend {
        fn new(turns: impl Into<VecDeque<ParsedAssistantResponse>>) -> Self {
            Self {
                turns: turns.into(),
                starts_in_thinking: false,
                seen_system: Vec::new(),
                seen_history: Vec::new(),
                seen_user: Vec::new(),
                seen_tools: Vec::new(),
                seen_tool_results: Vec::new(),
                seen_user_continuations: Vec::new(),
            }
        }

        fn with_starts_in_thinking(mut self, flag: bool) -> Self {
            self.starts_in_thinking = flag;
            self
        }
    }

    impl ChatBackend for RecordingFakeBackend {
        fn start_turn(
            &mut self,
            system_prompt: &str,
            user_prompt: &str,
            tools: &[Value],
            on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.start_turn_with_history(system_prompt, &[], user_prompt, tools, on_chunk)
        }

        fn start_turn_with_history(
            &mut self,
            system_prompt: &str,
            history: &[ChatMessage],
            user_prompt: &str,
            tools: &[Value],
            on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            assert!(
                tools.iter().all(|t| {
                    let name = t["function"]["name"].as_str().unwrap_or("");
                    name != "write_file" && name != "edit_file" && name != "bash"
                }),
                "chat must expose only read-only tools"
            );
            self.seen_system.push(system_prompt.to_owned());
            self.seen_history.push(history.to_vec());
            self.seen_user.push(user_prompt.to_owned());
            self.seen_tools.push(schema_tool_names(tools));
            on_chunk("start-chunk");
            Ok(self.turns.pop_front().expect("unexpected start_turn"))
        }

        fn continue_with_tool_results(
            &mut self,
            results: &[ToolResultMessage],
            on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_tool_results.push(results.to_vec());
            on_chunk("tool-chunk");
            Ok(self.turns.pop_front().expect("unexpected tool continuation"))
        }

        fn continue_with_user_message(
            &mut self,
            message: &str,
            on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_user_continuations.push(message.to_owned());
            on_chunk("user-retry-chunk");
            Ok(self.turns.pop_front().expect("unexpected user continuation"))
        }

        fn starts_in_thinking(&self) -> bool {
            self.starts_in_thinking
        }
    }

    #[test]
    fn ephemeral_chat_uses_read_only_tools_and_emits_progress() {
        let dir = TempDir::new("basic");
        std::fs::write(dir.path().join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();

        let registry = ToolRegistry::with_builtin_tools(None);
        let mut backend = RecordingFakeBackend::new([
            ParsedAssistantResponse {
                reasoning_content: Some("Need to list directory.".to_owned()),
                content: None,
                tool_calls: vec![ToolCall {
                    id: Some("call_1".to_owned()),
                    name: "list_dir".to_owned(),
                    arguments: json!({ "path": "." }),
                }],
            },
            ParsedAssistantResponse {
                reasoning_content: Some("Saw Cargo.toml.".to_owned()),
                content: Some("The project contains Cargo.toml.".to_owned()),
                tool_calls: Vec::new(),
            },
        ])
        .with_starts_in_thinking(true);

        let mut events = Vec::new();
        let resp = run_ephemeral_chat_with_backend(
            &mut backend,
            &registry,
            dir.path(),
            &[ChatTurn {
                role: ChatMessageRole::User,
                content: "What files are here?".to_owned(),
            }],
            None,
            &|| false,
            &mut |ev| events.push(ev),
        )
        .unwrap();

        assert_eq!(resp.reply, "The project contains Cargo.toml.");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].tool, "list_dir");
        assert!(resp.tool_calls[0].ok);
        assert!(backend.seen_tool_results[0][0].content.contains("Cargo.toml"));
        assert!(events.iter().any(|e| matches!(e, ChatProgressEvent::Chunk(_))));
        assert!(events.iter().any(|e| matches!(e, ChatProgressEvent::ToolCall(_))));
        let turn_starts: Vec<bool> = events
            .iter()
            .filter_map(|e| match e {
                ChatProgressEvent::TurnStart { starts_in_thinking } => Some(*starts_in_thinking),
                _ => None,
            })
            .collect();
        assert_eq!(turn_starts, vec![true, true]);
    }

    #[test]
    fn chat_tool_schemas_includes_all_read_only_tools() {
        let registry = ToolRegistry::with_builtin_tools(None);
        let expected: Vec<String> = registry
            .read_only_descriptors()
            .into_iter()
            .map(|d| d.name)
            .collect();
        let names = schema_tool_names(&chat_tool_schemas(&registry));
        assert_eq!(names, expected);
        assert!(names.contains(&"grep".to_owned()));
        assert!(names.contains(&"recursive_grep".to_owned()));
        assert!(names.contains(&"python__run_doctests".to_owned()));
        assert!(names.contains(&"rust__diagnostics".to_owned()));
        assert!(names.contains(&"rust__find_references".to_owned()));
        assert!(names.contains(&"read_file".to_owned()));
        assert!(names.contains(&"list_dir".to_owned()));
        assert!(names.contains(&"find_files".to_owned()));
    }

    #[test]
    fn chat_system_prompt_is_accurate_and_includes_identity_and_root() {
        let root = Path::new("/tmp/my-repo");
        let tools = vec![
            "find_files".to_owned(),
            "list_dir".to_owned(),
            "read_file".to_owned(),
            "recursive_grep".to_owned(),
        ];
        let prompt = build_chat_system_prompt(root, "Qwen4", &tools);
        assert!(prompt.contains("You are powered by Qwen4."));
        assert!(prompt.contains("Workspace root: /tmp/my-repo"));
        assert!(prompt.contains("`recursive_grep`"));
        assert!(prompt.contains("workspace-relative paths"));
        assert!(
            !prompt.to_ascii_lowercase().contains("mikado"),
            "must not falsely claim mikado inspection: {prompt}"
        );
        assert!(
            !prompt.contains("inspect git/tickets/mikado"),
            "must remove false ticket/mikado claim: {prompt}"
        );
    }

    #[test]
    fn format_chat_tool_output_renders_plain_text_and_preserves_pagination_metadata() {
        let root = Path::new("/repo");

        // 1. read_file: unescaped raw text with line numbers, and tight cap preserves pagination footer.
        let big_lines: String = (1..=50)
            .map(|i| format!("let line_{i} = \"value_{i}\";"))
            .collect::<Vec<_>>()
            .join("\n");
        let read_out = ReadFileOutput {
            path: "/repo/src/lib.rs".to_owned(),
            total_bytes: big_lines.len() as u64,
            total_lines: Some(50),
            start_line: 1,
            end_line: 50,
            truncated: false,
            is_binary: false,
            content: big_lines,
        };
        let read_val = serde_json::to_value(&read_out).unwrap();
        let capped = format_chat_tool_output_capped("read_file", &read_val, root, 260);
        assert!(capped.len() <= 260, "len={}:\n{capped}", capped.len());
        assert!(capped.contains("1: let line_1 = \"value_1\";"), "must be unescaped:\n{capped}");
        assert!(!capped.contains("\\\"value_1\\\""), "must not be JSON-escaped:\n{capped}");
        assert!(
            capped.contains("[Showing lines 1-") && capped.contains(" of 50 in src/lib.rs. Pass start_line="),
            "pagination footer must survive capping:\n{capped}"
        );

        // Empty and binary read_file cases.
        let empty_val = serde_json::to_value(ReadFileOutput {
            path: "/repo/empty.txt".to_owned(),
            total_bytes: 0,
            total_lines: Some(0),
            start_line: 0,
            end_line: 0,
            truncated: false,
            is_binary: false,
            content: String::new(),
        })
        .unwrap();
        assert_eq!(
            format_chat_tool_output("read_file", &empty_val, root),
            "[Empty file empty.txt (0 lines)]"
        );
        let bin_val = serde_json::to_value(ReadFileOutput {
            path: "/repo/a.bin".to_owned(),
            total_bytes: 128,
            total_lines: None,
            start_line: 0,
            end_line: 0,
            truncated: false,
            is_binary: true,
            content: String::new(),
        })
        .unwrap();
        assert_eq!(
            format_chat_tool_output("read_file", &bin_val, root),
            "[Binary file a.bin (128 bytes)]"
        );

        // 2. list_dir
        let list_val = serde_json::to_value(ListDirOutput {
            path: "/repo/crates".to_owned(),
            parent: Some("/repo".to_owned()),
            entries: vec![
                DirEntryInfo {
                    name: "droska-agent".to_owned(),
                    path: "/repo/crates/droska-agent".to_owned(),
                    kind: EntryKind::Directory,
                    is_dir: true,
                    size: None,
                },
                DirEntryInfo {
                    name: "README.md".to_owned(),
                    path: "/repo/crates/README.md".to_owned(),
                    kind: EntryKind::File,
                    is_dir: false,
                    size: Some(42),
                },
            ],
        })
        .unwrap();
        assert_eq!(
            format_chat_tool_output("list_dir", &list_val, root),
            "crates:\ndroska-agent/\nREADME.md"
        );

        // 3. find_files
        let find_val = serde_json::to_value(FindFilesOutput {
            path: "/repo/crates".to_owned(),
            total_matches: 10,
            truncated: true,
            files: vec!["a/lib.rs".to_owned(), "b/main.rs".to_owned()],
        })
        .unwrap();
        let find_fmt = format_chat_tool_output("find_files", &find_val, root);
        assert!(find_fmt.contains("crates/a/lib.rs\ncrates/b/main.rs"));
        assert!(find_fmt.contains("Showing 2 of 10 files"));
        assert!(find_fmt.contains("truncated"));

        // 4. recursive_grep (truncated with next_offset AND byte-capped offset adjustment)
        let grep_val = serde_json::to_value(GrepOutput {
            path: "/repo".to_owned(),
            pattern: "fn ".to_owned(),
            recursive: true,
            files_searched: 12,
            offset: 5,
            next_offset: Some(8),
            matches: vec![
                GrepMatch {
                    path: "/repo/src/a.rs".to_owned(),
                    line_number: 10,
                    column: 1,
                    line: "fn alpha() {}".to_owned(),
                },
                GrepMatch {
                    path: "/repo/src/b.rs".to_owned(),
                    line_number: 20,
                    column: 1,
                    line: "fn beta() {}".to_owned(),
                },
                GrepMatch {
                    path: "/repo/src/c.rs".to_owned(),
                    line_number: 30,
                    column: 1,
                    line: "fn gamma() {}".to_owned(),
                },
            ],
            truncated: true,
        })
        .unwrap();
        let grep_full = format_chat_tool_output("recursive_grep", &grep_val, root);
        assert!(grep_full.contains("src/a.rs:10: fn alpha() {}"));
        assert!(grep_full.contains("src/b.rs:20: fn beta() {}"));
        assert!(grep_full.contains("offset=8"));

        let grep_capped = format_chat_tool_output_capped("recursive_grep", &grep_val, root, 150);
        assert!(grep_capped.len() <= 150, "len={}:\n{grep_capped}", grep_capped.len());
        assert!(grep_capped.contains("src/a.rs:10: fn alpha() {}"));
        assert!(grep_capped.contains("src/b.rs:20: fn beta() {}"));
        assert!(!grep_capped.contains("src/c.rs"));
        assert!(grep_capped.contains("offset=7"), "capped offset must match shown count:\n{grep_capped}");

        // 5. git__diff
        let diff_text = "diff --git a/a.rs b/a.rs\n-old \"x\"\n+new \"y\"\n";
        let diff_val = serde_json::to_value(GitDiffOutput {
            root: "/repo".to_owned(),
            diff: diff_text.to_owned(),
            truncated: false,
        })
        .unwrap();
        assert_eq!(format_chat_tool_output("git__diff", &diff_val, root), diff_text);
        let diff_capped = format_chat_tool_output_capped("git__diff", &diff_val, root, 95);
        assert!(diff_capped.len() <= 95, "len={}:\n{diff_capped}", diff_capped.len());
        assert!(diff_capped.contains("[Diff truncated."));

        // 6. git__log
        let log_val = serde_json::to_value(GitLogOutput {
            root: "/repo".to_owned(),
            commits: vec![GitLogEntry {
                sha: "abcdef1234567890".to_owned(),
                author: "Ada".to_owned(),
                date: "2026-12-25T10:00:00Z".to_owned(),
                subject: "Add feature".to_owned(),
            }],
        })
        .unwrap();
        assert_eq!(
            format_chat_tool_output("git__log", &log_val, root),
            "abcdef1 2026-12-25T10:00:00Z Ada: Add feature"
        );

        // 7. Other tool falls back to JSON with truncate_with_marker.
        let other_val = json!({ "key": "x".repeat(200) });
        let other_fmt = format_chat_tool_output_capped("custom_tool", &other_val, root, 60);
        assert!(other_fmt.contains("...[truncated]"));
    }

    #[test]
    fn ephemeral_chat_returns_schema_and_unknown_tool_hints_on_errors() {
        let dir = TempDir::new("tool-hints");
        std::fs::write(dir.path().join("lib.rs"), "pub fn hi() {}\n").unwrap();

        let registry = ToolRegistry::with_builtin_tools(None);
        let mut backend = RecordingFakeBackend::new([
            ParsedAssistantResponse {
                reasoning_content: None,
                content: None,
                tool_calls: vec![
                    // Excluded non-recursive `grep` -> should steer to `recursive_grep`
                    ToolCall {
                        id: Some("c1".to_owned()),
                        name: "no_such_tool".to_owned(),
                        arguments: json!({ "pattern": "hi", "path": "." }),
                    },
                    // InvalidInput (missing required `path`) -> schema correction hint
                    ToolCall {
                        id: Some("c2".to_owned()),
                        name: "read_file".to_owned(),
                        arguments: json!({}),
                    },
                    // Filesystem NotFound -> helpful path hint
                    ToolCall {
                        id: Some("c3".to_owned()),
                        name: "read_file".to_owned(),
                        arguments: json!({ "path": "does_not_exist.rs" }),
                    },
                ],
            },
            ParsedAssistantResponse {
                reasoning_content: None,
                content: Some("Recovered from errors.".to_owned()),
                tool_calls: Vec::new(),
            },
        ]);

        let resp = run_ephemeral_chat_with_backend(
            &mut backend,
            &registry,
            dir.path(),
            &[ChatTurn {
                role: ChatMessageRole::User,
                content: "Find hi".to_owned(),
            }],
            None,
            &|| false,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(resp.reply, "Recovered from errors.");
        assert_eq!(resp.tool_calls.len(), 3);
        assert!(resp.tool_calls.iter().all(|tc| !tc.ok));

        let sent = &backend.seen_tool_results[0];
        assert_eq!(sent.len(), 3);
        assert!(
            sent[0].content.contains("Unknown tool was not executed"),
            "unknown tool must return unknown tool hint:\n{}",
            sent[0].content
        );
        assert!(
            sent[1].content.contains("REJECTED — `read_file` was not executed")
                && sent[1].content.contains("<parameter=path>...</parameter>"),
            "InvalidInput must include schema correction hint:\n{}",
            sent[1].content
        );
        assert!(
            sent[2].content.contains("NotFound") && sent[2].content.contains("find_files"),
            "missing file should return path hint:\n{}",
            sent[2].content
        );
    }

    #[test]
    fn ephemeral_chat_retries_once_on_empty_reply_and_emits_turn_start() {
        let dir = TempDir::new("empty-retry");
        let registry = ToolRegistry::with_builtin_tools(None);
        let mut backend = RecordingFakeBackend::new([
            ParsedAssistantResponse {
                reasoning_content: Some("thought only".to_owned()),
                content: Some("   \n ".to_owned()),
                tool_calls: Vec::new(),
            },
            ParsedAssistantResponse {
                reasoning_content: Some("answering now".to_owned()),
                content: Some("Actual answer.".to_owned()),
                tool_calls: Vec::new(),
            },
        ])
        .with_starts_in_thinking(true);

        let mut turn_starts = 0usize;
        let resp = run_ephemeral_chat_session_with_backend(
            &mut backend,
            &registry,
            dir.path(),
            "Qwen4",
            &[],
            "Explain this repo",
            None,
            &|| false,
            &mut |ev| {
                if matches!(ev, ChatProgressEvent::TurnStart { starts_in_thinking: true }) {
                    turn_starts += 1;
                }
            },
        )
        .unwrap();

        assert_eq!(resp.reply, "Actual answer.");
        assert_eq!(backend.seen_user_continuations.len(), 1);
        assert_eq!(turn_starts, 2);
        assert_eq!(resp.history_delta.len(), 2);
        assert_eq!(resp.history_delta[0].role, ChatRole::User);
        assert_eq!(resp.history_delta[1].role, ChatRole::Assistant);
        assert_eq!(resp.history_delta[1].content.as_deref(), Some("Actual answer."));
        assert_eq!(
            resp.history_delta[1].reasoning_content.as_deref(),
            Some("answering now")
        );
    }

    #[test]
    fn ephemeral_chat_appends_final_turn_warning_on_max_tool_turns() {
        let dir = TempDir::new("final-warning");
        std::fs::write(dir.path().join("a.txt"), "hello\n").unwrap();
        let registry = ToolRegistry::with_builtin_tools(None);

        let mut turns: Vec<ParsedAssistantResponse> = (0..MAX_TOOL_TURNS)
            .map(|i| ParsedAssistantResponse {
                reasoning_content: None,
                content: None,
                tool_calls: vec![ToolCall {
                    id: Some(format!("c_{i}")),
                    name: "read_file".to_owned(),
                    arguments: json!({ "path": "a.txt" }),
                }],
            })
            .collect();
        turns.push(ParsedAssistantResponse {
            reasoning_content: Some("wrapping up".to_owned()),
            content: Some("Synthesized final answer.".to_owned()),
            tool_calls: Vec::new(),
        });

        let mut backend = RecordingFakeBackend::new(turns);
        let resp = run_ephemeral_chat_session_with_backend(
            &mut backend,
            &registry,
            dir.path(),
            "Qwen4",
            &[],
            "Keep reading",
            None,
            &|| false,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(resp.reply, "Synthesized final answer.");
        assert_eq!(backend.seen_tool_results.len(), MAX_TOOL_TURNS);
        for turn_res in &backend.seen_tool_results[..MAX_TOOL_TURNS - 1] {
            assert!(!turn_res[0].content.contains("Tool turn limit reached"));
        }
        assert!(
            backend.seen_tool_results[MAX_TOOL_TURNS - 1][0]
                .content
                .contains("Tool turn limit reached")
        );
        // history_delta: 1 user + MAX_TOOL_TURNS * (assistant + tool) + 1 final assistant
        assert_eq!(resp.history_delta.len(), 2 + MAX_TOOL_TURNS * 2);
        assert!(resp.history_delta.last().unwrap().tool_calls.is_empty());
    }

    #[test]
    fn ephemeral_chat_preserves_real_multi_turn_history_and_history_delta() {
        let dir = TempDir::new("multi-turn");
        std::fs::write(dir.path().join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
        let registry = ToolRegistry::with_builtin_tools(None);

        // 1. Flat ChatTurns are converted to real ChatMessage history without prompt flattening.
        let mut backend1 = RecordingFakeBackend::new([ParsedAssistantResponse {
            reasoning_content: Some("Recalling prior turn.".to_owned()),
            content: Some("Follow-up reply.".to_owned()),
            tool_calls: Vec::new(),
        }]);
        let resp1 = run_ephemeral_chat_with_backend(
            &mut backend1,
            &registry,
            dir.path(),
            &[
                ChatTurn {
                    role: ChatMessageRole::User,
                    content: "First question".to_owned(),
                },
                ChatTurn {
                    role: ChatMessageRole::Assistant,
                    content: "First answer".to_owned(),
                },
                ChatTurn {
                    role: ChatMessageRole::User,
                    content: "Second question".to_owned(),
                },
            ],
            None,
            &|| false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(resp1.reply, "Follow-up reply.");
        assert_eq!(backend1.seen_user[0], "Second question");
        assert!(!backend1.seen_user[0].contains("Conversation so far:"));
        assert_eq!(
            backend1.seen_history[0],
            vec![
                ChatMessage::user("First question"),
                ChatMessage::assistant(Some("First answer".to_owned()), None, Vec::new()),
            ]
        );

        // 2. Full structured session preserves tool calls, formatted tool outputs, and reasoning across turns.
        let mut backend2 = RecordingFakeBackend::new([
            ParsedAssistantResponse {
                reasoning_content: Some("Read Cargo.toml".to_owned()),
                content: None,
                tool_calls: vec![ToolCall {
                    id: Some("call_r1".to_owned()),
                    name: "read_file".to_owned(),
                    arguments: json!({ "path": "Cargo.toml" }),
                }],
            },
            ParsedAssistantResponse {
                reasoning_content: Some("Found name".to_owned()),
                content: Some("Package is demo.".to_owned()),
                tool_calls: Vec::new(),
            },
        ]);
        let turn1 = run_ephemeral_chat_session_with_backend(
            &mut backend2,
            &registry,
            dir.path(),
            "Qwen4",
            &[],
            "What is the package name?",
            None,
            &|| false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(turn1.history_delta.len(), 4);
        assert_eq!(turn1.history_delta[0], ChatMessage::user("What is the package name?"));
        assert_eq!(turn1.history_delta[1].role, ChatRole::Assistant);
        assert_eq!(
            turn1.history_delta[1].reasoning_content.as_deref(),
            Some("Read Cargo.toml")
        );
        assert_eq!(turn1.history_delta[1].tool_calls.len(), 1);
        assert_eq!(turn1.history_delta[2].role, ChatRole::Tool);
        assert_eq!(turn1.history_delta[2].tool_call_id.as_deref(), Some("call_r1"));
        assert!(
            turn1.history_delta[2]
                .content
                .as_deref()
                .unwrap()
                .contains("1: [package]")
        );
        assert_eq!(turn1.history_delta[3].role, ChatRole::Assistant);
        assert_eq!(turn1.history_delta[3].content.as_deref(), Some("Package is demo."));
        assert_eq!(
            turn1.history_delta[3].reasoning_content.as_deref(),
            Some("Found name")
        );

        let mut backend3 = RecordingFakeBackend::new([ParsedAssistantResponse {
            reasoning_content: None,
            content: Some("Still demo.".to_owned()),
            tool_calls: Vec::new(),
        }]);
        let turn2 = run_ephemeral_chat_session_with_backend(
            &mut backend3,
            &registry,
            dir.path(),
            "Qwen4",
            &turn1.history_delta,
            "Remind me again?",
            None,
            &|| false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(turn2.reply, "Still demo.");
        assert_eq!(backend3.seen_history[0], turn1.history_delta);
        assert_eq!(backend3.seen_user[0], "Remind me again?");
    }

    #[test]
    fn ephemeral_chat_dispatches_ui_tools_live_and_preserves_registry_tools() {
        struct MockUiTools;
        impl ChatUiTools for MockUiTools {
            fn schemas(&self) -> Vec<Value> {
                vec![json!({
                    "type": "function",
                    "function": {
                        "name": "ui__open_file",
                        "description": "Open a file in the UI.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": { "type": "string" }
                            },
                            "required": ["path"]
                        }
                    }
                })]
            }

            fn invoke(&self, name: &str, args: &Value) -> Option<ChatUiToolOutcome> {
                if name != "ui__open_file" {
                    return None;
                }
                let path = args["path"].as_str()?.to_owned();
                Some(ChatUiToolOutcome {
                    ok: true,
                    content: format!("Opened {path}"),
                    action: Some(UiAction::OpenFile {
                        path,
                        line: Some(1),
                        open_drawer: false,
                    }),
                })
            }
        }

        let dir = TempDir::new("ui-tools");
        std::fs::write(dir.path().join("note.txt"), "hello").unwrap();
        let registry = ToolRegistry::with_builtin_tools(None);
        let ui_tools = MockUiTools;

        let mut backend = RecordingFakeBackend::new([
            ParsedAssistantResponse {
                reasoning_content: None,
                content: None,
                tool_calls: vec![
                    ToolCall {
                        id: Some("c1".to_owned()),
                        name: "list_dir".to_owned(),
                        arguments: json!({ "path": "." }),
                    },
                    ToolCall {
                        id: Some("c2".to_owned()),
                        name: "ui__open_file".to_owned(),
                        arguments: json!({ "path": "/repo/note.txt" }),
                    },
                ],
            },
            ParsedAssistantResponse {
                reasoning_content: None,
                content: Some("Opened note.txt.".to_owned()),
                tool_calls: Vec::new(),
            },
        ]);

        let mut live_actions = Vec::new();
        let resp = run_ephemeral_chat_session_with_backend(
            &mut backend,
            &registry,
            dir.path(),
            "Qwen4",
            &[],
            "Open note.txt",
            Some(&ui_tools),
            &|| false,
            &mut |ev| {
                if let ChatProgressEvent::UiAction(action) = ev {
                    live_actions.push(action);
                }
            },
        )
        .unwrap();

        assert!(backend.seen_tools[0].contains(&"ui__open_file".to_owned()));
        assert!(backend.seen_system[0].contains("ui__open_file"));
        assert!(backend.seen_system[0].contains("UI actions (`ui__*`)"));
        assert_eq!(live_actions.len(), 1);
        assert_eq!(resp.ui_actions, live_actions);
        assert!(backend.seen_tool_results[0][0].content.contains("note.txt"));
        assert!(backend.seen_tool_results[0][1].content.contains("Opened /repo/note.txt"));
    }
}
