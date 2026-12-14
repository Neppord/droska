use droska_protocol::{
    DirEntryInfo, EntryKind, ListDirArgs, ListDirOutput, ReadFileArgs, ReadFileOutput, ToolCall,
    ToolOutput,
};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::format::{LINE_PAGE_SIZE, breadcrumbs, format_bytes};

#[derive(Clone)]
enum DirState {
    Loading,
    Loaded(ListDirOutput),
    Error(String),
}

#[derive(Clone)]
enum FileState {
    Empty,
    Loading(String),
    Loaded(ReadFileOutput),
    Error { path: String, message: String },
}

#[component]
pub fn App() -> impl IntoView {
    let home_dir = RwSignal::new(None::<String>);
    let current_dir = RwSignal::new(String::new());
    let path_input = RwSignal::new(String::new());
    let show_hidden = RwSignal::new(false);
    let filter_query = RwSignal::new(String::new());
    let dir_state = RwSignal::new(DirState::Loading);
    let dir_req_id = RwSignal::new(0u64);

    let selected_file_path = RwSignal::new(None::<String>);
    let file_state = RwSignal::new(FileState::Empty);
    let file_req_id = RwSignal::new(0u64);

    let open_dir = move |target_path: String, hidden: bool| {
        let trimmed = target_path.trim().to_owned();
        if trimmed.is_empty() {
            return;
        }

        let req_id = dir_req_id.get_untracked() + 1;
        dir_req_id.set(req_id);
        path_input.set(trimmed.clone());
        filter_query.set(String::new());
        dir_state.set(DirState::Loading);

        spawn_local(async move {
            let result = api::invoke_tool(ToolCall::ListDir(ListDirArgs {
                path: trimmed,
                show_hidden: hidden,
            }))
            .await;

            if dir_req_id.get_untracked() != req_id {
                return;
            }

            match result {
                Ok(ToolOutput::ListDir(output)) => {
                    current_dir.set(output.path.clone());
                    path_input.set(output.path.clone());
                    dir_state.set(DirState::Loaded(output));
                }
                Ok(_) => dir_state.set(DirState::Error("unexpected tool response".to_owned())),
                Err(message) => dir_state.set(DirState::Error(message)),
            }
        });
    };

    let open_file =
        move |target_path: String, start_line: Option<usize>, end_line: Option<usize>| {
            let req_id = file_req_id.get_untracked() + 1;
            file_req_id.set(req_id);
            selected_file_path.set(Some(target_path.clone()));
            file_state.set(FileState::Loading(target_path.clone()));

            spawn_local(async move {
                let result = api::invoke_tool(ToolCall::ReadFile(ReadFileArgs {
                    path: target_path.clone(),
                    start_line,
                    end_line,
                }))
                .await;

                if file_req_id.get_untracked() != req_id {
                    return;
                }

                match result {
                    Ok(ToolOutput::ReadFile(output)) => {
                        selected_file_path.set(Some(output.path.clone()));
                        file_state.set(FileState::Loaded(output));
                    }
                    Ok(_) => file_state.set(FileState::Error {
                        path: target_path,
                        message: "unexpected tool response".to_owned(),
                    }),
                    Err(message) => file_state.set(FileState::Error {
                        path: target_path,
                        message,
                    }),
                }
            });
        };

    spawn_local(async move {
        match api::fetch_context().await {
            Ok(ctx) => {
                home_dir.set(ctx.home_dir);
                open_dir(ctx.initial_dir, show_hidden.get_untracked());
            }
            Err(message) => {
                dir_state.set(DirState::Error(message));
            }
        }
    });

    let up_target = move || match dir_state.get() {
        DirState::Loaded(output) => output.parent,
        DirState::Error(_) => {
            let fallback = current_dir.get();
            (!fallback.is_empty()).then_some(fallback)
        }
        DirState::Loading => None,
    };

    let on_path_submit = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        open_dir(path_input.get_untracked(), show_hidden.get_untracked());
    };

    let on_toggle_hidden = move |_| {
        let next = !show_hidden.get_untracked();
        show_hidden.set(next);
        let dir = current_dir.get_untracked();
        if !dir.is_empty() {
            open_dir(dir, next);
        }
    };

    view! {
        <div class="app-shell">
            <header class="topbar">
                <div class="brand">
                    <span class="brand-mark">"droska"</span>
                </div>

                <div class="nav-actions">
                    <button
                        type="button"
                        class="nav-btn"
                        title="Parent directory"
                        disabled=move || up_target().is_none()
                        on:click=move |_| {
                            if let Some(target) = up_target() {
                                open_dir(target, show_hidden.get_untracked());
                            }
                        }
                    >
                        "Up"
                    </button>
                    <button
                        type="button"
                        class="nav-btn"
                        title="Home directory"
                        disabled=move || home_dir.get().is_none()
                        on:click=move |_| {
                            if let Some(home) = home_dir.get_untracked() {
                                open_dir(home, show_hidden.get_untracked());
                            }
                        }
                    >
                        "Home"
                    </button>
                    <button
                        type="button"
                        class="nav-btn"
                        title="Filesystem root /"
                        on:click=move |_| {
                            open_dir("/".to_owned(), show_hidden.get_untracked());
                        }
                    >
                        "Root"
                    </button>
                </div>

                <form class="path-form" on:submit=on_path_submit>
                    <input
                        type="text"
                        class="path-input"
                        placeholder="/path/to/directory"
                        spellcheck="false"
                        prop:value=move || path_input.get()
                        on:input=move |ev| path_input.set(event_target_value(&ev))
                    />
                    <button type="submit" class="nav-btn go-btn">"Open"</button>
                </form>

                <button
                    type="button"
                    class=move || if show_hidden.get() { "nav-btn toggle-btn active" } else { "nav-btn toggle-btn" }
                    aria-pressed=move || show_hidden.get().to_string()
                    on:click=on_toggle_hidden
                >
                    "Hidden"
                </button>
            </header>

            <nav class="breadcrumbs" aria-label="Current directory path">
                {move || {
                    let crumbs = breadcrumbs(&current_dir.get());
                    if crumbs.is_empty() {
                        view! { <span class="crumb-placeholder">"…"</span> }.into_any()
                    } else {
                        let last_idx = crumbs.len().saturating_sub(1);
                        let first_is_root = crumbs.first().is_some_and(|c| c.label == "/");
                        crumbs
                            .into_iter()
                            .enumerate()
                            .map(|(idx, crumb)| {
                                let target = crumb.path.clone();
                                let is_last = idx == last_idx;
                                view! {
                                    <>
                                        {(idx > 0 && !(idx == 1 && first_is_root)).then(|| {
                                            view! { <span class="crumb-sep">"/"</span> }
                                        })}
                                        <button
                                            type="button"
                                            class=if is_last { "crumb current" } else { "crumb" }
                                            on:click=move |_| open_dir(target.clone(), show_hidden.get_untracked())
                                        >
                                            {crumb.label}
                                        </button>
                                    </>
                                }
                            })
                            .collect_view()
                            .into_any()
                    }
                }}
            </nav>

            <main class="workspace">
                <aside class="sidebar">
                    <div class="filter-bar">
                        <input
                            type="text"
                            class="filter-input"
                            placeholder="Filter entries…"
                            spellcheck="false"
                            prop:value=move || filter_query.get()
                            on:input=move |ev| filter_query.set(event_target_value(&ev))
                        />
                    </div>

                    <div class="entry-list">
                        {move || match dir_state.get() {
                            DirState::Loading => view! {
                                <div class="sidebar-status">"Loading directory…"</div>
                            }
                            .into_any(),
                            DirState::Error(message) => view! {
                                <div class="sidebar-error">
                                    <div class="error-title">"Cannot open directory"</div>
                                    <div class="error-msg">{message}</div>
                                </div>
                            }
                            .into_any(),
                            DirState::Loaded(output) => {
                                let query = filter_query.get().trim().to_lowercase();
                                let parent = output.parent.clone();
                                let visible_entries: Vec<DirEntryInfo> = output
                                    .entries
                                    .into_iter()
                                    .filter(|entry| {
                                        query.is_empty()
                                            || entry.name.to_lowercase().contains(&query)
                                    })
                                    .collect();

                                let has_parent_row = parent.is_some() && query.is_empty();
                                let is_empty = visible_entries.is_empty() && !has_parent_row;

                                view! {
                                    <>
                                        {parent.filter(|_| query.is_empty()).map(|parent_path| {
                                            view! {
                                                <button
                                                    type="button"
                                                    class="entry-row entry-parent"
                                                    on:click=move |_| {
                                                        open_dir(parent_path.clone(), show_hidden.get_untracked());
                                                    }
                                                >
                                                    <span class="entry-icon">{folder_icon()}</span>
                                                    <span class="entry-name">".."</span>
                                                    <span class="entry-meta"></span>
                                                </button>
                                            }
                                        })}

                                        {if is_empty {
                                            view! {
                                                <div class="sidebar-status">
                                                    {if query.is_empty() {
                                                        "Directory is empty"
                                                    } else {
                                                        "No matching entries"
                                                    }}
                                                </div>
                                            }
                                            .into_any()
                                        } else {
                                            visible_entries
                                                .into_iter()
                                                .map(|entry| {
                                                    let entry_path = entry.path.clone();
                                                    let entry_is_dir = entry.is_dir;
                                                    let is_selected = {
                                                        let path_cmp = entry.path.clone();
                                                        move || {
                                                            !entry_is_dir
                                                                && selected_file_path.get().as_deref()
                                                                    == Some(path_cmp.as_str())
                                                        }
                                                    };
                                                    let size_label = entry
                                                        .size
                                                        .map(format_bytes)
                                                        .unwrap_or_default();
                                                    let is_symlink = entry.kind == EntryKind::Symlink;

                                                    view! {
                                                        <button
                                                            type="button"
                                                            class=move || {
                                                                let mut cls = String::from("entry-row");
                                                                if entry_is_dir {
                                                                    cls.push_str(" is-dir");
                                                                }
                                                                if is_selected() {
                                                                    cls.push_str(" selected");
                                                                }
                                                                cls
                                                            }
                                                            title=entry.path.clone()
                                                            on:click=move |_| {
                                                                if entry_is_dir {
                                                                    open_dir(
                                                                        entry_path.clone(),
                                                                        show_hidden.get_untracked(),
                                                                    );
                                                                } else {
                                                                    open_file(entry_path.clone(), None, None);
                                                                }
                                                            }
                                                        >
                                                            <span class="entry-icon">
                                                                {entry_icon(entry.kind, entry.is_dir)}
                                                            </span>
                                                            <span class="entry-name">
                                                                {entry.name}
                                                                {is_symlink.then(|| view! { <span class="symlink-tag">" →"</span> })}
                                                            </span>
                                                            <span class="entry-meta">{size_label}</span>
                                                        </button>
                                                    }
                                                })
                                                .collect_view()
                                                .into_any()
                                        }}
                                    </>
                                }
                                .into_any()
                            }
                        }}
                    </div>
                </aside>

                <section class="reader-pane">
                    {move || match file_state.get() {
                        FileState::Empty => view! {
                            <div class="reader-empty">
                                <div class="empty-title">"Select a file to read"</div>
                                <div class="empty-subtitle">
                                    "Browse any directory on the left or enter a path above."
                                </div>
                            </div>
                        }
                        .into_any(),

                        FileState::Loading(path) => view! {
                            <div class="reader-header">
                                <div class="file-path" title=path.clone()>{path.clone()}</div>
                            </div>
                            <div class="reader-state">"Loading file…"</div>
                        }
                        .into_any(),

                        FileState::Error { path, message } => view! {
                            <div class="reader-header">
                                <div class="file-path" title=path.clone()>{path.clone()}</div>
                            </div>
                            <div class="reader-error">
                                <div class="error-title">"Cannot read file"</div>
                                <div class="error-msg">{message}</div>
                            </div>
                        }
                        .into_any(),

                        FileState::Loaded(file) => {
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

                            view! {
                                <div class="reader-header">
                                    <div class="file-path" title=file.path.clone()>{file.path.clone()}</div>
                                    <div class="file-badges">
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
                                                        open_file(prev_path.clone(), Some(prev_start), Some(prev_end));
                                                    }
                                                >
                                                    "Prev"
                                                </button>
                                                <button
                                                    type="button"
                                                    class="nav-btn pager-btn"
                                                    disabled=!has_next
                                                    on:click=move |_| {
                                                        open_file(next_path.clone(), Some(next_start), Some(next_end));
                                                    }
                                                >
                                                    "Next"
                                                </button>
                                            </div>
                                        })}
                                    </div>
                                </div>

                                {if file.is_binary {
                                    view! {
                                        <div class="reader-state">
                                            {format!("Binary file ({size_str}) — cannot be displayed as text.")}
                                        </div>
                                    }
                                    .into_any()
                                } else if file.end_line == 0 {
                                    view! {
                                        <div class="reader-state">
                                            {if file.total_lines == Some(0) {
                                                "Empty file".to_owned()
                                            } else {
                                                "No lines in requested range".to_owned()
                                            }}
                                        </div>
                                    }
                                    .into_any()
                                } else {
                                    let lines = file
                                        .content
                                        .split('\n')
                                        .enumerate()
                                        .map(|(offset, line_text)| {
                                            let line_no = file.start_line + offset;
                                            let line_text = line_text.to_owned();
                                            view! {
                                                <div class="code-line">
                                                    <span class="line-no">{line_no}</span>
                                                    <span class="line-text">{line_text}</span>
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
                    }}
                </section>
            </main>
        </div>
    }
}

fn line_range_badge(file: &ReadFileOutput) -> String {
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

fn entry_icon(kind: EntryKind, is_dir: bool) -> AnyView {
    match (kind, is_dir) {
        (EntryKind::Directory, _) | (EntryKind::Symlink, true) => folder_icon(),
        (EntryKind::File, _) | (EntryKind::Symlink, false) => file_icon(),
        (EntryKind::Other, _) => other_icon(),
    }
}

fn folder_icon() -> AnyView {
    view! {
        <svg class="icon icon-folder" viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true">
            <path d="M1.75 2.5A1.25 1.25 0 0 0 .5 3.75v8.5c0 .69.56 1.25 1.25 1.25h12.5c.69 0 1.25-.56 1.25-1.25v-6.5c0-.69-.56-1.25-1.25-1.25H7.6l-1.35-1.56A1.25 1.25 0 0 0 5.3 2.5H1.75Z" />
        </svg>
    }
    .into_any()
}

fn file_icon() -> AnyView {
    view! {
        <svg class="icon icon-file" viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.35" aria-hidden="true">
            <path d="M3.25 1.75h6.1l3.4 3.4v9.1a.75.75 0 0 1-.75.75H3.25a.75.75 0 0 1-.75-.75V2.5a.75.75 0 0 1 .75-.75Z" />
            <path d="M9 1.75v3.75h3.75" />
        </svg>
    }
    .into_any()
}

fn other_icon() -> AnyView {
    view! {
        <svg class="icon icon-other" viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true">
            <circle cx="8" cy="8" r="3" />
        </svg>
    }
    .into_any()
}
