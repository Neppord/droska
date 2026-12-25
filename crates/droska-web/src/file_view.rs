use droska_protocol::{ReadFileArgs, ReadFileOutput, ToolCall, ToolOutput, WriteFileArgs};
use leptos::html::{Div, Textarea};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::format::{LINE_PAGE_SIZE, format_bytes};
use crate::highlight::{Language, Token, detect_language, highlight_lines};

const MAX_EDITABLE_BYTES: u64 = 2 * 1024 * 1024;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
const EDITOR_LINE_HEIGHT_PX: i32 = 20;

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
) -> impl IntoView {
    // Hard invariant: all signals and NodeRefs are created once at the top level of this
    // permanently mounted component, never inside event handlers or dynamic `{move || ...}` arms.
    let view_state = RwSignal::new(initial_state);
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
                    view_state.set(FileViewState::ReadOnly { file, reason });
                }
                Err(message) => {
                    save_status.set(SaveStatus::Idle);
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
    let _window_blur = window_event_listener(leptos::ev::blur, move |_| {
        textarea_focused.set(false);
        save_current(false);
    });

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
                                        (1..=count)
                                            .map(|n| view! { <div class="editor-gutter-line">{n}</div> })
                                            .collect_view()
                                    }}
                                </div>
                                <div class="editor-stack">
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
                                    >
                                        {initial_draft}
                                    </textarea>
                                </div>
                            </div>
                        </div>
                    }
                    .into_any()
                }
            }}
        </section>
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

    fn render_file_view(
        initial_state: FileViewState,
        initial_baseline: DiskBaseline,
        initial_draft: &str,
        initial_save_status: SaveStatus,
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
                    />
                }
                .to_html()
            })
        })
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
}
