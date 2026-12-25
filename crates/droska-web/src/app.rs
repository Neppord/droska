use droska_protocol::{
    DirEntryInfo, EntryKind, ListDirArgs, ListDirOutput, ReadFileArgs, ReadFileOutput, ToolCall,
    ToolOutput,
};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::chat_view::ChatView;
use crate::eval_view::EvalView;
use crate::format::{LINE_PAGE_SIZE, format_bytes, is_within_root, scoped_breadcrumbs};
use crate::mikado_view::MikadoView;
use crate::sidebar::{ResizableSidebar, SidebarState};
use crate::ticket_view::TicketView;
use crate::tools_view::ToolsView;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveTab {
    Chat,
    Files,
    Tools,
    Mikado,
    Tickets,
    Eval,
}

impl ActiveTab {
    fn as_hash(self) -> &'static str {
        match self {
            Self::Chat => "#chat",
            Self::Files => "#files",
            Self::Tools => "#tools",
            Self::Mikado => "#mikado",
            Self::Tickets => "#tickets",
            Self::Eval => "#eval",
        }
    }

    fn from_hash(hash: &str) -> Self {
        match hash.trim().trim_start_matches('#').to_ascii_lowercase().as_str() {
            "files" => Self::Files,
            "tools" => Self::Tools,
            "mikado" => Self::Mikado,
            "tickets" => Self::Tickets,
            "eval" => Self::Eval,
            _ => Self::Chat,
        }
    }
}

fn initial_tab_from_url() -> ActiveTab {
    #[cfg(target_arch = "wasm32")]
    {
        window()
            .location()
            .hash()
            .map(|h| ActiveTab::from_hash(&h))
            .unwrap_or(ActiveTab::Chat)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        ActiveTab::Chat
    }
}

fn sync_tab_to_url(tab: ActiveTab) {
    #[cfg(target_arch = "wasm32")]
    {
        let target = tab.as_hash();
        let location = window().location();
        if location.hash().ok().as_deref() != Some(target) {
            let _ = location.set_hash(target);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = tab;
    }
}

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
    AppWithInitialTab(AppWithInitialTabProps {
        initial_tab: initial_tab_from_url(),
    })
}

#[component]
fn AppWithInitialTab(initial_tab: ActiveTab) -> impl IntoView {
    let active_tab = RwSignal::new(initial_tab);
    let sidebar_state = SidebarState::new();
    provide_context(sidebar_state);
    Effect::new(move || {
        sync_tab_to_url(active_tab.get());
    });
    let ticket_root = RwSignal::new(String::new());

    let root_dir = RwSignal::new(String::new());
    let current_dir = RwSignal::new(String::new());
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
        let root = root_dir.get_untracked();
        if !root.is_empty() && !is_within_root(&trimmed, &root) {
            return;
        }

        let req_id = dir_req_id.get_untracked() + 1;
        dir_req_id.set(req_id);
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
                    let root = root_dir.get_untracked();
                    if !root.is_empty() && !is_within_root(&output.path, &root) {
                        dir_state.set(DirState::Error(
                            "cannot browse outside the workspace directory".to_owned(),
                        ));
                        return;
                    }
                    current_dir.set(output.path.clone());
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
                ticket_root.set(ctx.initial_dir.clone());
                root_dir.set(ctx.initial_dir.clone());
                open_dir(ctx.initial_dir, show_hidden.get_untracked());
            }
            Err(message) => {
                dir_state.set(DirState::Error(message));
            }
        }
    });

    let on_open_raw_file = Callback::new(move |file_path: String| {
        active_tab.set(ActiveTab::Files);
        open_file(file_path, None, None);
    });

    let on_open_match = Callback::new(move |(file_path, line): (String, usize)| {
        let start = line.saturating_sub(10).max(1);
        let end = start + LINE_PAGE_SIZE - 1;
        active_tab.set(ActiveTab::Files);
        open_file(file_path, Some(start), Some(end));
    });

    let on_open_tickets_tab = Callback::new(move |()| {
        active_tab.set(ActiveTab::Tickets);
    });

    let up_target = move || {
        let root = root_dir.get();
        match dir_state.get() {
            DirState::Loaded(output) => output
                .parent
                .filter(|parent| root.is_empty() || is_within_root(parent, &root)),
            DirState::Error(_) => {
                let fallback = current_dir.get();
                (!fallback.is_empty() && (root.is_empty() || is_within_root(&fallback, &root)))
                    .then_some(fallback)
            }
            DirState::Loading => None,
        }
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

                <div class="mode-tabs" role="tablist" aria-label="Workspace mode">
                    <button
                        type="button"
                        role="tab"
                        class=move || {
                            if active_tab.get() == ActiveTab::Chat {
                                "mode-tab active"
                            } else {
                                "mode-tab"
                            }
                        }
                        on:click=move |_| active_tab.set(ActiveTab::Chat)
                    >
                        "Chat"
                    </button>
                    <button
                        type="button"
                        role="tab"
                        class=move || {
                            if active_tab.get() == ActiveTab::Files {
                                "mode-tab active"
                            } else {
                                "mode-tab"
                            }
                        }
                        on:click=move |_| active_tab.set(ActiveTab::Files)
                    >
                        "Files"
                    </button>
                    <button
                        type="button"
                        role="tab"
                        class=move || {
                            if active_tab.get() == ActiveTab::Tools {
                                "mode-tab active"
                            } else {
                                "mode-tab"
                            }
                        }
                        on:click=move |_| active_tab.set(ActiveTab::Tools)
                    >
                        "Tools"
                    </button>
                    <button
                        type="button"
                        role="tab"
                        class=move || {
                            if active_tab.get() == ActiveTab::Mikado {
                                "mode-tab active"
                            } else {
                                "mode-tab"
                            }
                        }
                        on:click=move |_| active_tab.set(ActiveTab::Mikado)
                    >
                        "Mikado"
                    </button>
                    <button
                        type="button"
                        role="tab"
                        class=move || {
                            if active_tab.get() == ActiveTab::Tickets {
                                "mode-tab active"
                            } else {
                                "mode-tab"
                            }
                        }
                        on:click=move |_| active_tab.set(ActiveTab::Tickets)
                    >
                        "Tickets"
                    </button>
                    <button
                        type="button"
                        role="tab"
                        class=move || {
                            if active_tab.get() == ActiveTab::Eval {
                                "mode-tab active"
                            } else {
                                "mode-tab"
                            }
                        }
                        on:click=move |_| active_tab.set(ActiveTab::Eval)
                    >
                        "Eval"
                    </button>
                </div>

                <Show when=move || active_tab.get() != ActiveTab::Chat>
                    <button
                        type="button"
                        class="nav-btn sidebar-hide-btn"
                        title=move || {
                            if sidebar_state.open.get() {
                                "Hide sidebar"
                            } else {
                                "Show sidebar"
                            }
                        }
                        aria-label=move || {
                            if sidebar_state.open.get() {
                                "Hide sidebar"
                            } else {
                                "Show sidebar"
                            }
                        }
                        on:click=move |_| sidebar_state.toggle()
                    >
                        {move || if sidebar_state.open.get() { "«" } else { "»" }}
                    </button>
                </Show>

                <Show when=move || active_tab.get() == ActiveTab::Files>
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
                    </div>
                </Show>
            </header>

            {move || match active_tab.get() {
                ActiveTab::Chat => view! {
                    <ChatView workspace_dir=current_dir />
                }
                .into_any(),
                ActiveTab::Tools => view! {
                    <ToolsView
                        browsed_dir=current_dir
                        on_open_match=on_open_match
                    />
                }
                .into_any(),
                ActiveTab::Mikado => view! {
                    <MikadoView
                        ticket_root=ticket_root
                        browsed_dir=current_dir
                        on_open_raw_file=on_open_raw_file
                        on_open_tickets_tab=on_open_tickets_tab
                    />
                }
                .into_any(),
                ActiveTab::Tickets => view! {
                    <TicketView
                        ticket_root=ticket_root
                        browsed_dir=current_dir
                        on_open_raw_file=on_open_raw_file
                    />
                }
                .into_any(),
                ActiveTab::Eval => view! {
                    <EvalView on_open_raw_file=on_open_raw_file />
                }
                .into_any(),
                ActiveTab::Files => view! {
                    <>
                        <nav class="breadcrumbs" aria-label="Current directory path">
                {move || {
                    let crumbs = scoped_breadcrumbs(&current_dir.get(), &root_dir.get());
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
                <ResizableSidebar class="sidebar">
                    <div class="filter-bar">
                        <input
                            type="text"
                            class="filter-input"
                            placeholder="Filter entries…"
                            spellcheck="false"
                            prop:value=move || filter_query.get()
                            on:input=move |ev| filter_query.set(event_target_value(&ev))
                        />
                        <button
                            type="button"
                            class=move || {
                                if show_hidden.get() {
                                    "nav-btn icon-toggle-btn active"
                                } else {
                                    "nav-btn icon-toggle-btn"
                                }
                            }
                            title=move || {
                                if show_hidden.get() {
                                    "Hide hidden files"
                                } else {
                                    "Show hidden files"
                                }
                            }
                            aria-label=move || {
                                if show_hidden.get() {
                                    "Hide hidden files"
                                } else {
                                    "Show hidden files"
                                }
                            }
                            aria-pressed=move || show_hidden.get().to_string()
                            on:click=on_toggle_hidden
                        >
                            {move || eye_icon(show_hidden.get())}
                        </button>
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
                                let root = root_dir.get();
                                let parent = output
                                    .parent
                                    .clone()
                                    .filter(|p| root.is_empty() || is_within_root(p, &root));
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
                </ResizableSidebar>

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
                    </>
                }
                .into_any(),
            }}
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

fn eye_icon(visible: bool) -> AnyView {
    view! {
        <svg
            class="icon icon-eye"
            viewBox="0 0 16 16"
            width="16"
            height="16"
            fill="none"
            stroke="currentColor"
            stroke-width="1.35"
            stroke-linecap="round"
            stroke-linejoin="round"
            aria-hidden="true"
        >
            <path d="M1.25 8s2.5-4.25 6.75-4.25S14.75 8 14.75 8s-2.5 4.25-6.75 4.25S1.25 8 1.25 8Z" />
            <circle cx="8" cy="8" r="2" />
            {(!visible).then(|| view! { <path d="M2.25 13.75 13.75 2.25" /> })}
        </svg>
    }
    .into_any()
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

    fn render_app_html() -> String {
        render_app_tab_html(ActiveTab::Chat)
    }

    fn render_app_tab_html(initial_tab: ActiveTab) -> String {
        let _ = Executor::init_custom_executor(NoopExecutor);
        let owner = Owner::new();
        owner.with(|| untrack(|| view! { <AppWithInitialTab initial_tab=initial_tab /> }.to_html()))
    }

    fn extract_element<'a>(
        html: &'a str,
        open_prefix: &str,
        close_tag: &str,
    ) -> Option<&'a str> {
        let start = html.find(open_prefix)?;
        let rest = &html[start..];
        let tag_end = rest.find('>')?;
        let tag_name = open_prefix.split_whitespace().next()?;
        let mut depth = 1usize;
        let mut cursor = tag_end + 1;

        while cursor < rest.len() {
            let next_open = rest[cursor..].find(tag_name);
            let next_close = rest[cursor..].find(close_tag);

            match (next_open, next_close) {
                (Some(open_rel), Some(close_rel)) if open_rel < close_rel => {
                    let after = cursor + open_rel + tag_name.len();
                    let next_ch = rest[after..].chars().next();
                    if matches!(next_ch, Some(' ' | '>' | '\n' | '\t' | '/')) {
                        depth += 1;
                    }
                    cursor = after;
                }
                (_, Some(close_rel)) => {
                    depth -= 1;
                    let end = cursor + close_rel + close_tag.len();
                    if depth == 0 {
                        return Some(&rest[..end]);
                    }
                    cursor = end;
                }
                _ => return None,
            }
        }
        None
    }

    fn strip_tags(html: &str) -> String {
        let mut out = String::new();
        let mut in_tag = false;
        for ch in html.chars() {
            match ch {
                '<' => in_tag = true,
                '>' => in_tag = false,
                _ if !in_tag => out.push(ch),
                _ => {}
            }
        }
        out
    }

    #[test]
    fn hidden_files_toggle_is_eye_button_next_to_filter() {
        let html = render_app_tab_html(ActiveTab::Files);
        let topbar = extract_element(&html, "<header class=\"topbar\"", "</header>")
            .expect("topbar should render");
        let filter_bar = extract_element(&html, "<div class=\"filter-bar\"", "</div>")
            .expect("filter-bar should render");

        let mut failures = Vec::new();

        if topbar.contains("aria-pressed=") || topbar.contains("toggle-btn") {
            failures.push("hidden-files toggle button is still in .topbar next to the file path");
        }

        assert!(
            filter_bar.contains("filter-input"),
            "filter-bar should contain .filter-input"
        );

        match extract_element(filter_bar, "<button", "</button>") {
            None => failures
                .push("missing hidden-files toggle <button> inside .filter-bar next to the file filter"),
            Some(btn) => {
                if !btn.contains("aria-pressed=") {
                    failures.push("button in .filter-bar is missing aria-pressed toggle attribute");
                }
                if strip_tags(btn).contains("Hidden") {
                    failures.push(
                        "button in .filter-bar must use an eye symbol instead of 'Hidden' text",
                    );
                }
                if !(btn.contains("<svg") && btn.contains("icon-eye")) {
                    failures.push(
                        "button in .filter-bar must render an eye SVG icon (class icon-eye)",
                    );
                }
            }
        }

        assert!(
            failures.is_empty(),
            "hidden-files toggle check failed:\n- {}",
            failures.join("\n- ")
        );
    }

    #[test]
    fn topbar_renders_files_tools_and_ticket_tabs() {
        let html = render_app_html();
        let topbar = extract_element(&html, "<header class=\"topbar\"", "</header>")
            .expect("topbar should render");
        let mode_pos = topbar
            .find("mode-tabs")
            .expect("topbar should contain mode-tabs");
        let open_pos = topbar[..mode_pos]
            .rfind("<div")
            .expect("mode-tabs opening div should exist");
        let after_lt = &topbar[open_pos..];
        let tag_end = after_lt.find('>').unwrap();
        let mode_tabs = extract_element(after_lt, &after_lt[..tag_end], "</div>")
            .expect("mode-tabs should render");
        let text = strip_tags(mode_tabs);
        assert!(text.contains("Chat"), "missing Chat tab: {text}");
        assert!(text.contains("Files"), "missing Files tab: {text}");
        assert!(text.contains("Tools"), "missing Tools tab: {text}");
        assert!(text.contains("Mikado"), "missing Mikado tab: {text}");
        assert!(text.contains("Tickets"), "missing Tickets tab: {text}");
        assert!(text.contains("Eval"), "missing Eval tab: {text}");
    }

    #[test]
    fn active_tab_hash_roundtrip() {
        for tab in [
            ActiveTab::Chat,
            ActiveTab::Files,
            ActiveTab::Tools,
            ActiveTab::Mikado,
            ActiveTab::Tickets,
            ActiveTab::Eval,
        ] {
            assert_eq!(ActiveTab::from_hash(tab.as_hash()), tab);
        }
        assert_eq!(ActiveTab::from_hash(""), ActiveTab::Chat);
        assert_eq!(ActiveTab::from_hash("#unknown"), ActiveTab::Chat);
    }
}
