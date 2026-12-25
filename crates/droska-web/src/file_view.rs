use droska_protocol::{ReadFileArgs, ReadFileOutput, ToolCall, ToolOutput, WriteFileArgs};
use leptos::html::Textarea;
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::format::{LINE_PAGE_SIZE, format_bytes};
use crate::highlight::{Language, Token, detect_language, highlight_lines};

const MAX_EDITABLE_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Clone)]
pub enum FileState {
    Empty,
    Loading(String),
    Loaded(ReadFileOutput),
    Error { path: String, message: String },
}

#[derive(Clone, Copy)]
struct EditorSession {
    path: StoredValue<String>,
    lang: Language,
    trailing_newline: StoredValue<&'static str>,
    original: RwSignal<String>,
    draft: RwSignal<String>,
    saving: RwSignal<bool>,
    saved_notice: RwSignal<bool>,
    error: RwSignal<Option<String>>,
}

impl EditorSession {
    fn new(path: String, content: String, trailing_newline: &'static str) -> Self {
        let lang = detect_language(&path);
        Self {
            path: StoredValue::new(path),
            lang,
            trailing_newline: StoredValue::new(trailing_newline),
            original: RwSignal::new(content.clone()),
            draft: RwSignal::new(content),
            saving: RwSignal::new(false),
            saved_notice: RwSignal::new(false),
            error: RwSignal::new(None),
        }
    }

    fn is_dirty(self) -> bool {
        self.draft.with(|d| self.original.with(|o| d != o))
    }

    fn is_dirty_untracked(self) -> bool {
        self.draft
            .with_untracked(|d| self.original.with_untracked(|o| d != o))
    }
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

pub fn apply_trailing_newline(draft: &str, suffix: &str) -> String {
    if draft.is_empty() {
        String::new()
    } else if !suffix.is_empty() && !draft.ends_with('\n') {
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

pub fn confirm_discard_changes() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        window()
            .confirm_with_message("Discard unsaved changes?")
            .unwrap_or(true)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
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

async fn load_full_file_for_edit(path: String) -> Result<(String, &'static str), String> {
    let mut full = String::new();
    let mut next_start = 1usize;

    loop {
        let end = next_start.saturating_add(LINE_PAGE_SIZE - 1);
        let output = api::invoke_tool(ToolCall::ReadFile(ReadFileArgs {
            path: path.clone(),
            start_line: Some(next_start),
            end_line: Some(end),
        }))
        .await?;

        let ToolOutput::ReadFile(page) = output else {
            return Err("unexpected tool response while loading file".to_owned());
        };
        if page.is_binary {
            return Err("Binary files cannot be edited as text.".to_owned());
        }
        if page.total_bytes > MAX_EDITABLE_BYTES {
            return Err(format!(
                "File exceeds 2 MB browser edit limit ({}).",
                format_bytes(page.total_bytes)
            ));
        }
        if page.end_line == 0 {
            return Ok((String::new(), ""));
        }
        if page.truncated && page.total_lines.is_some_and(|total| page.end_line >= total) {
            return Err("File contains a page capped at 256 KB and cannot be edited safely.".to_owned());
        }
        if page.end_line < next_start {
            return Err("Unexpected page boundary while loading file.".to_owned());
        }

        if !full.is_empty() {
            full.push('\n');
        }
        full.push_str(&page.content);

        if !page.truncated {
            let suffix = detect_trailing_newline(full.len(), page.total_bytes);
            return Ok((full, suffix));
        }
        next_start = page.end_line + 1;
    }
}

#[component]
pub fn FileView(
    file_state: RwSignal<FileState>,
    editor_dirty: RwSignal<bool>,
    reset_editor_seq: RwSignal<u64>,
    on_open_page: Callback<(String, Option<usize>, Option<usize>)>,
    on_file_saved: Callback<String>,
) -> impl IntoView {
    let editor_session = RwSignal::new(None::<EditorSession>);
    FileViewInner(FileViewInnerProps {
        file_state,
        editor_dirty,
        reset_editor_seq,
        editor_session,
        on_open_page,
        on_file_saved,
    })
}

#[component]
fn FileViewInner(
    file_state: RwSignal<FileState>,
    editor_dirty: RwSignal<bool>,
    reset_editor_seq: RwSignal<u64>,
    editor_session: RwSignal<Option<EditorSession>>,
    on_open_page: Callback<(String, Option<usize>, Option<usize>)>,
    on_file_saved: Callback<String>,
) -> impl IntoView {
    let edit_loading = RwSignal::new(false);
    let edit_load_error = RwSignal::new(None::<String>);
    let edit_req_id = RwSignal::new(0u64);
    let last_reset_seq = RwSignal::new(reset_editor_seq.get_untracked());

    Effect::new(move || {
        let dirty = editor_session
            .get()
            .is_some_and(EditorSession::is_dirty);
        editor_dirty.set(dirty);
    });

    Effect::new(move || {
        let seq = reset_editor_seq.get();
        if seq != last_reset_seq.get_untracked() {
            last_reset_seq.set(seq);
            edit_req_id.set(edit_req_id.get_untracked() + 1);
            edit_loading.set(false);
            edit_load_error.set(None);
            editor_session.set(None);
        }
    });

    let begin_edit = move |file: ReadFileOutput| {
        if file.is_binary || edit_loading.get_untracked() {
            return;
        }
        edit_load_error.set(None);
        if file.total_bytes > MAX_EDITABLE_BYTES {
            edit_load_error.set(Some(format!(
                "File exceeds 2 MB browser edit limit ({}).",
                format_bytes(file.total_bytes)
            )));
            return;
        }
        if !file.truncated && file.start_line <= 1 {
            let suffix = detect_trailing_newline(file.content.len(), file.total_bytes);
            editor_session.set(Some(EditorSession::new(file.path, file.content, suffix)));
            return;
        }

        let req_id = edit_req_id.get_untracked() + 1;
        edit_req_id.set(req_id);
        edit_loading.set(true);
        let path = file.path;

        spawn_local(async move {
            let res = load_full_file_for_edit(path.clone()).await;
            if edit_req_id.get_untracked() != req_id {
                return;
            }
            edit_loading.set(false);
            match res {
                Ok((content, suffix)) => {
                    editor_session.set(Some(EditorSession::new(path, content, suffix)));
                }
                Err(msg) => {
                    edit_load_error.set(Some(msg));
                }
            }
        });
    };

    view! {
        <section class="reader-pane slot-main">
            {move || {
                if let Some(session) = editor_session.get() {
                    return view! {
                        <EditorPane
                            session=session
                            editor_session=editor_session
                            on_file_saved=on_file_saved
                        />
                    }
                    .into_any();
                }

                match file_state.get() {
                    FileState::Empty => view! {
                        <div class="reader-empty">
                            <div class="empty-title">"Select a file to read"</div>
                            <div class="empty-subtitle">
                                "Browse any directory on the left or open a file from Tools, Mikado, Tickets, or Eval."
                            </div>
                        </div>
                    }
                    .into_any(),

                    FileState::Loading(path) => {
                        let title = path.clone();
                        view! {
                            <div class="reader-header">
                                <div class="file-path" title=title>{path}</div>
                            </div>
                            <div class="reader-state">"Loading file…"</div>
                        }
                        .into_any()
                    }

                    FileState::Error { path, message } => {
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

                    FileState::Loaded(file) => {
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

                        let edit_file = file.clone();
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
                                                    on_open_page.run((prev_path.clone(), Some(prev_start), Some(prev_end)));
                                                }
                                            >
                                                "Prev"
                                            </button>
                                            <button
                                                type="button"
                                                class="nav-btn pager-btn"
                                                disabled=!has_next
                                                on:click=move |_| {
                                                    on_open_page.run((next_path.clone(), Some(next_start), Some(next_end)));
                                                }
                                            >
                                                "Next"
                                            </button>
                                        </div>
                                    })}
                                    {(!is_binary).then(|| view! {
                                        <button
                                            type="button"
                                            class="nav-btn pager-btn"
                                            disabled=move || edit_loading.get()
                                            on:click=move |_| begin_edit(edit_file.clone())
                                        >
                                            {move || if edit_loading.get() { "Loading…" } else { "Edit" }}
                                        </button>
                                    })}
                                </div>
                            </div>

                            {move || edit_load_error.get().map(|err| view! {
                                <div class="editor-error" role="alert">{err}</div>
                            })}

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
                }
            }}
        </section>
    }
}

#[component]
fn EditorPane(
    session: EditorSession,
    editor_session: RwSignal<Option<EditorSession>>,
    on_file_saved: Callback<String>,
) -> impl IntoView {
    let textarea_ref = NodeRef::<Textarea>::new();
    let path_display = session.path.get_value();
    let path_title = path_display.clone();
    let lang = session.lang;

    let trigger_save = move || {
        if session.saving.get_untracked() || !session.is_dirty_untracked() {
            return;
        }
        let path = session.path.get_value();
        let draft = session.draft.get_untracked();
        let suffix = session.trailing_newline.get_value();
        let content = apply_trailing_newline(&draft, suffix);
        session.saving.set(true);
        session.error.set(None);
        session.saved_notice.set(false);

        spawn_local(async move {
            let res = api::invoke_tool(ToolCall::WriteFile(WriteFileArgs {
                path: path.clone(),
                content,
            }))
            .await;
            session.saving.set(false);
            match res {
                Ok(ToolOutput::WriteFile(_)) => {
                    session.original.set(draft);
                    session.saved_notice.set(true);
                    on_file_saved.run(path);
                }
                Ok(_) => {
                    session
                        .error
                        .set(Some("Unexpected tool response while saving file.".to_owned()));
                }
                Err(msg) => {
                    session.error.set(Some(msg));
                }
            }
        });
    };

    let on_done = move |_| {
        if session.saving.get_untracked() {
            return;
        }
        if session.is_dirty_untracked() && !confirm_discard_changes() {
            return;
        }
        editor_session.set(None);
    };

    let on_revert = move |_| {
        if session.saving.get_untracked() {
            return;
        }
        let orig = session.original.get_untracked();
        session.draft.set(orig);
        session.error.set(None);
        session.saved_notice.set(false);
    };

    let on_keydown = move |ev: leptos::ev::KeyboardEvent| {
        if (ev.ctrl_key() || ev.meta_key()) && ev.key().eq_ignore_ascii_case("s") {
            ev.prevent_default();
            trigger_save();
            return;
        }
        if ev.key() == "Escape" && !session.is_dirty_untracked() && !session.saving.get_untracked() {
            editor_session.set(None);
            return;
        }
        if ev.key() == "Tab" && !ev.ctrl_key() && !ev.meta_key() && !ev.alt_key() {
            ev.prevent_default();
            #[cfg(target_arch = "wasm32")]
            if let Some(ta) = textarea_ref.get() {
                let start = ta.selection_start().ok().flatten().unwrap_or(0) as usize;
                let end = ta.selection_end().ok().flatten().unwrap_or(0) as usize;
                let current = ta.value();
                let (next, new_start, new_end) =
                    apply_tab_edit(&current, start, end, lang.indent(), ev.shift_key());
                ta.set_value(&next);
                let _ = ta.set_selection_range(new_start, new_end);
                session.draft.set(next);
                session.saved_notice.set(false);
            }
        }
    };

    let line_count = move || session.draft.with(|d| d.split('\n').count());
    let byte_count = move || {
        session.draft.with(|d| {
            let suffix = session.trailing_newline.get_value();
            let full_len = if d.is_empty() {
                0
            } else if !suffix.is_empty() && !d.ends_with('\n') {
                d.len() + suffix.len()
            } else {
                d.len()
            };
            format_bytes(full_len as u64)
        })
    };

    view! {
        <div class="reader-header">
            <div class="file-path" title=path_title>{path_display}</div>
            <div class="file-badges">
                {move || {
                    if session.is_dirty() {
                        Some(view! { <span class="badge badge-dirty">"Modified"</span> }.into_any())
                    } else if session.saved_notice.get() {
                        Some(view! { <span class="badge badge-saved">"Saved"</span> }.into_any())
                    } else {
                        None
                    }
                }}
                {(lang != Language::Plain).then(|| view! {
                    <span class="badge badge-lang">{lang.label()}</span>
                })}
                <span class="badge">{move || format!("{} lines", line_count())}</span>
                <span class="badge">{byte_count}</span>
                <button
                    type="button"
                    class="nav-btn go-btn pager-btn"
                    title="Save (Ctrl+S)"
                    disabled=move || !session.is_dirty() || session.saving.get()
                    on:click=move |_| trigger_save()
                >
                    {move || if session.saving.get() { "Saving…" } else { "Save" }}
                </button>
                <button
                    type="button"
                    class="nav-btn pager-btn"
                    disabled=move || !session.is_dirty() || session.saving.get()
                    on:click=on_revert
                >
                    "Revert"
                </button>
                <button
                    type="button"
                    class="nav-btn pager-btn"
                    disabled=move || session.saving.get()
                    on:click=on_done
                >
                    "Done"
                </button>
            </div>
        </div>

        {move || session.error.get().map(|err| view! {
            <div class="editor-error" role="alert">{err}</div>
        })}

        <div class="editor-viewport">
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
                            let text = session.draft.get();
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
                        prop:value=move || session.draft.get()
                        on:input=move |ev| {
                            session.draft.set(event_target_value(&ev));
                            session.saved_notice.set(false);
                        }
                        on:keydown=on_keydown
                    />
                </div>
            </div>
        </div>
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

    #[test]
    fn trailing_newline_helpers_preserve_exact_ending() {
        assert_eq!(detect_trailing_newline(0, 0), "");
        assert_eq!(detect_trailing_newline(5, 5), "");
        assert_eq!(detect_trailing_newline(5, 6), "\n");
        assert_eq!(detect_trailing_newline(5, 7), "\r\n");
        assert_eq!(apply_trailing_newline("", "\n"), "");
        assert_eq!(apply_trailing_newline("hello", "\n"), "hello\n");
        assert_eq!(apply_trailing_newline("hello", "\r\n"), "hello\r\n");
        assert_eq!(apply_trailing_newline("hello\n", "\n"), "hello\n");
        assert_eq!(apply_trailing_newline("hello", ""), "hello");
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
    fn read_mode_renders_rust_highlighting_and_edit_button_rules() {
        let _ = Executor::init_custom_executor(NoopExecutor);
        let owner = Owner::new();

        let rust_html = owner.with(|| {
            untrack(|| {
                let file_state = RwSignal::new(FileState::Loaded(sample_read(
                    "/repo/main.rs",
                    "fn main() {\n    // hi\n    let s = \"ok\";\n}",
                    false,
                )));
                let editor_dirty = RwSignal::new(false);
                let reset_editor_seq = RwSignal::new(0u64);
                let on_open_page = Callback::new(|_| {});
                let on_file_saved = Callback::new(|_| {});
                view! {
                    <FileView
                        file_state=file_state
                        editor_dirty=editor_dirty
                        reset_editor_seq=reset_editor_seq
                        on_open_page=on_open_page
                        on_file_saved=on_file_saved
                    />
                }
                .to_html()
            })
        });
        assert!(rust_html.contains("tok-kw"));
        assert!(rust_html.contains("tok-fn"));
        assert!(rust_html.contains("tok-str"));
        assert!(rust_html.contains("tok-comment"));
        assert!(rust_html.contains(">Rust<"));
        assert!(rust_html.contains(">Edit<"));

        let bin_html = owner.with(|| {
            untrack(|| {
                let file_state = RwSignal::new(FileState::Loaded(sample_read(
                    "/repo/data.bin",
                    "",
                    true,
                )));
                let editor_dirty = RwSignal::new(false);
                let reset_editor_seq = RwSignal::new(0u64);
                view! {
                    <FileView
                        file_state=file_state
                        editor_dirty=editor_dirty
                        reset_editor_seq=reset_editor_seq
                        on_open_page=Callback::new(|_| {})
                        on_file_saved=Callback::new(|_| {})
                    />
                }
                .to_html()
            })
        });
        assert!(!bin_html.contains(">Edit<"));

        let empty_html = owner.with(|| {
            untrack(|| {
                let file_state = RwSignal::new(FileState::Loaded(sample_read(
                    "/repo/empty.txt",
                    "",
                    false,
                )));
                let editor_dirty = RwSignal::new(false);
                let reset_editor_seq = RwSignal::new(0u64);
                view! {
                    <FileView
                        file_state=file_state
                        editor_dirty=editor_dirty
                        reset_editor_seq=reset_editor_seq
                        on_open_page=Callback::new(|_| {})
                        on_file_saved=Callback::new(|_| {})
                    />
                }
                .to_html()
            })
        });
        assert!(empty_html.contains(">Edit<"));
        assert!(empty_html.contains("Empty file"));
    }

    #[test]
    fn edit_mode_renders_overlay_controls_and_dirty_badge() {
        let _ = Executor::init_custom_executor(NoopExecutor);
        let owner = Owner::new();
        let html = owner.with(|| {
            untrack(|| {
                let file_state = RwSignal::new(FileState::Loaded(sample_read(
                    "/repo/lib.rs",
                    "fn a() {}",
                    false,
                )));
                let session = EditorSession::new("/repo/lib.rs".to_owned(), "fn a() {}".to_owned(), "\n");
                session.draft.set("fn b() {}".to_owned());
                let editor_session = RwSignal::new(Some(session));
                view! {
                    <FileViewInner
                        file_state=file_state
                        editor_dirty=RwSignal::new(true)
                        reset_editor_seq=RwSignal::new(0u64)
                        editor_session=editor_session
                        on_open_page=Callback::new(|_| {})
                        on_file_saved=Callback::new(|_| {})
                    />
                }
                .to_html()
            })
        });
        assert!(html.contains("editor-textarea"));
        assert!(html.contains("editor-highlight"));
        assert!(html.contains("editor-gutter"));
        assert!(html.contains(">Save<"));
        assert!(html.contains(">Revert<"));
        assert!(html.contains(">Done<"));
        assert!(html.contains(">Modified<"));
        assert!(html.contains("tok-kw"));
        assert!(html.contains("tok-fn"));
    }
}
