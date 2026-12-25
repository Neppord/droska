use droska_protocol::{
    BashArgs, BashOutput, GrepArgs, GrepOutput, ToolBackendKind, ToolCall, ToolDescriptor,
    ToolOutput, ToolTag,
};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::sidebar::{DrawerSide, MainView, ResizableSidebar, SidebarState};

const WEB_BASH_TIMEOUT_MS: u64 = 30_000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunnerMode {
    Grep,
    RecursiveGrep,
    Bash,
}

#[derive(Clone)]
enum CatalogState {
    Loading,
    Loaded(Vec<ToolDescriptor>),
    Error(String),
}

#[derive(Clone)]
enum GrepState {
    Idle,
    Loading,
    Loaded(GrepOutput),
    Error(String),
}

#[derive(Clone)]
enum BashState {
    Idle,
    Loading,
    Loaded(BashOutput),
    Error(String),
}

#[component]
pub fn ToolsView(
    browsed_dir: RwSignal<String>,
    on_open_match: Callback<(String, usize)>,
) -> impl IntoView {
    let catalog_state = RwSignal::new(CatalogState::Loading);

    let mode = RwSignal::new(RunnerMode::RecursiveGrep);
    let path_input = RwSignal::new(browsed_dir.get_untracked());
    let pattern_input = RwSignal::new(String::new());
    let case_insensitive = RwSignal::new(false);
    let fixed_strings = RwSignal::new(false);
    let show_hidden = RwSignal::new(false);

    let grep_state = RwSignal::new(GrepState::Idle);
    let search_req_id = RwSignal::new(0u64);
    let prev_offsets = RwSignal::new(Vec::<usize>::new());

    let bash_command = RwSignal::new(String::new());
    let bash_state = RwSignal::new(BashState::Idle);
    let bash_req_id = RwSignal::new(0u64);

    Effect::new(move |_| {
        let dir = browsed_dir.get();
        if !dir.trim().is_empty() && path_input.get_untracked().trim().is_empty() {
            path_input.set(dir);
        }
    });

    spawn_local(async move {
        match api::fetch_tools().await {
            Ok(catalog) => {
                let _ = catalog_state.try_set(CatalogState::Loaded(catalog.tools));
            }
            Err(err) => {
                let _ = catalog_state.try_set(CatalogState::Error(err));
            }
        }
    });

    let run_search_at = move |offset: usize, pop_prev_on_ok: bool| {
        let pattern = pattern_input.get_untracked();
        let path = path_input.get_untracked().trim().to_owned();
        if pattern.is_empty() || path.is_empty() {
            grep_state.set(GrepState::Error(
                "Both pattern and path are required.".to_owned(),
            ));
            return;
        }

        let req_id = search_req_id.get_untracked() + 1;
        search_req_id.set(req_id);
        grep_state.set(GrepState::Loading);

        let args = GrepArgs {
            pattern,
            path,
            case_insensitive: case_insensitive.get_untracked(),
            fixed_strings: fixed_strings.get_untracked(),
            show_hidden: show_hidden.get_untracked(),
            max_matches: None,
            offset,
            max_output_bytes: None,
        };
        let call = if mode.get_untracked() == RunnerMode::RecursiveGrep {
            ToolCall::RecursiveGrep(args)
        } else {
            ToolCall::Grep(args)
        };

        spawn_local(async move {
            let res = api::invoke_tool(call).await;
            if search_req_id.try_get_untracked() != Some(req_id) {
                return;
            }
            match res {
                Ok(ToolOutput::Grep(out)) | Ok(ToolOutput::RecursiveGrep(out)) => {
                    if pop_prev_on_ok {
                        let _ = prev_offsets.try_update(|stack| {
                            stack.pop();
                        });
                    }
                    let _ = grep_state.try_set(GrepState::Loaded(out));
                }
                Ok(_) => {
                    let _ = grep_state.try_set(GrepState::Error(
                        "unexpected tool response".to_owned(),
                    ));
                }
                Err(err) => {
                    let _ = grep_state.try_set(GrepState::Error(err));
                }
            }
        });
    };

    let on_submit = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        prev_offsets.set(Vec::new());
        run_search_at(0, false);
    };

    let run_bash = move || {
        let command = bash_command.get_untracked().trim().to_owned();
        let cwd = path_input.get_untracked().trim().to_owned();
        if command.is_empty() || cwd.is_empty() {
            bash_state.set(BashState::Error(
                "Both command and working directory are required.".to_owned(),
            ));
            return;
        }

        let req_id = bash_req_id.get_untracked() + 1;
        bash_req_id.set(req_id);
        bash_state.set(BashState::Loading);

        spawn_local(async move {
            let res = api::invoke_tool(ToolCall::Bash(BashArgs {
                command,
                cwd,
                timeout_ms: WEB_BASH_TIMEOUT_MS,
            }))
            .await;
            if bash_req_id.try_get_untracked() != Some(req_id) {
                return;
            }
            match res {
                Ok(ToolOutput::Bash(out)) => {
                    let _ = bash_state.try_set(BashState::Loaded(out));
                }
                Ok(_) => {
                    let _ = bash_state.try_set(BashState::Error(
                        "unexpected tool response".to_owned(),
                    ));
                }
                Err(err) => {
                    let _ = bash_state.try_set(BashState::Error(err));
                }
            }
        });
    };

    let on_bash_submit = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        run_bash();
    };

    let on_use_browsed = move |_| {
        let dir = browsed_dir.get_untracked();
        if !dir.trim().is_empty() {
            path_input.set(dir);
        }
    };

    let sidebar_state = expect_context::<SidebarState>();
    let group_cls = move || {
        let show_drawer = sidebar_state.left_drawer.get() == Some(crate::sidebar::LeftDrawer::Tools);
        let show_main = sidebar_state.main_view.get() == MainView::Tools;
        match (show_drawer, show_main) {
            (true, true) => "slot-group",
            (true, false) => "slot-group hide-main",
            (false, true) => "slot-group hide-drawer",
            (false, false) => "slot-group hide-drawer hide-main",
        }
    };

    view! {
        <main class=group_cls>
            <ResizableSidebar class="sidebar" side=DrawerSide::Left>
                <div class="ticket-list-meta">"Tool Catalog"</div>
                <div class="entry-list tools-catalog">
                    {move || match catalog_state.get() {
                        CatalogState::Loading => view! {
                            <div class="sidebar-status">"Loading tools…"</div>
                        }
                        .into_any(),
                        CatalogState::Error(msg) => view! {
                            <div class="sidebar-error">
                                <div class="error-title">"Cannot load tool catalog"</div>
                                <div class="error-msg">{msg}</div>
                            </div>
                        }
                        .into_any(),
                        CatalogState::Loaded(tools) => tools
                            .into_iter()
                            .map(|tool| {
                                let name = tool.name.clone();
                                let backend_label = match tool.backend {
                                    ToolBackendKind::Rust => "rust",
                                    ToolBackendKind::SingleShotWizard => "single-shot wizard",
                                    ToolBackendKind::MultiShotWizard => "multi-shot wizard",
                                };
                                let backend_cls = match tool.backend {
                                    ToolBackendKind::Rust => "tool-badge tool-badge-rust",
                                    ToolBackendKind::SingleShotWizard => {
                                        "tool-badge tool-badge-single-shot-wizard"
                                    }
                                    ToolBackendKind::MultiShotWizard => {
                                        "tool-badge tool-badge-multi-shot-wizard"
                                    }
                                };
                                let tags = tool.tags.clone();
                                let allowed_tools = tool.allowed_tools.clone();
                                let req_ticket = tool.requires_ticket;
                                let selectable_mode = match name.as_str() {
                                    "grep" => Some(RunnerMode::Grep),
                                    "recursive_grep" => Some(RunnerMode::RecursiveGrep),
                                    "bash" => Some(RunnerMode::Bash),
                                    _ => None,
                                };

                                view! {
                                    <div
                                        class=move || {
                                            if selectable_mode.is_some_and(|sel| sel == mode.get()) {
                                                "tool-card tool-card-active"
                                            } else {
                                                "tool-card"
                                            }
                                        }
                                        on:click=move |_| {
                                            if let Some(selected) = selectable_mode {
                                                mode.set(selected);
                                            }
                                        }
                                    >
                                        <div class="tool-card-top">
                                            <span class="tool-card-name" title=name.clone()>{name.clone()}</span>
                                            <span class=backend_cls>{backend_label}</span>
                                        </div>
                                        <div class="tool-card-badges">
                                            {tags
                                                .into_iter()
                                                .map(|tag| {
                                                    let (label, cls) = match tag {
                                                        ToolTag::Read => (
                                                            "read",
                                                            "tool-badge tool-badge-ro",
                                                        ),
                                                        ToolTag::Write => (
                                                            if req_ticket { "write (ticket)" } else { "write" },
                                                            "tool-badge tool-badge-write",
                                                        ),
                                                    };
                                                    view! { <span class=cls>{label}</span> }
                                                })
                                                .collect_view()}
                                            {(!allowed_tools.is_empty()).then(|| {
                                                let via = format!("via {}", allowed_tools.join(", "));
                                                view! { <span class="tool-badge tool-badge-via">{via}</span> }
                                            })}
                                        </div>
                                        <div class="tool-card-desc">{tool.description}</div>
                                    </div>
                                }
                            })
                            .collect_view()
                            .into_any(),
                    }}
                </div>
            </ResizableSidebar>

            <section
                class="reader-pane slot-main"
                on:click=move |_| sidebar_state.main_view.set(MainView::Tools)
            >
                <div class="reader-header">
                    <div class="reader-file-info">
                        <span class="reader-title">
                            {move || {
                                if mode.get() == RunnerMode::Bash {
                                    "Bash (Human Direct Execution)"
                                } else {
                                    "Grep Search (Read-Only)"
                                }
                            }}
                        </span>
                        <span class="reader-stats">
                            {move || {
                                if mode.get() == RunnerMode::Bash {
                                    "Read & Write — runs as human role"
                                } else {
                                    "No ticket required"
                                }
                            }}
                        </span>
                    </div>
                    <div class="status-pills">
                        <button
                            type="button"
                            class=move || {
                                if mode.get() == RunnerMode::Grep {
                                    "pill-btn active"
                                } else {
                                    "pill-btn"
                                }
                            }
                            on:click=move |_| mode.set(RunnerMode::Grep)
                        >
                            "grep"
                        </button>
                        <button
                            type="button"
                            class=move || {
                                if mode.get() == RunnerMode::RecursiveGrep {
                                    "pill-btn active"
                                } else {
                                    "pill-btn"
                                }
                            }
                            on:click=move |_| mode.set(RunnerMode::RecursiveGrep)
                        >
                            "recursive_grep"
                        </button>
                        <button
                            type="button"
                            class=move || {
                                if mode.get() == RunnerMode::Bash {
                                    "pill-btn active"
                                } else {
                                    "pill-btn"
                                }
                            }
                            on:click=move |_| mode.set(RunnerMode::Bash)
                        >
                            "bash"
                        </button>
                    </div>
                </div>

                {move || {
                    if mode.get() == RunnerMode::Bash {
                        view! {
                            <>
                                <form class="grep-form" on:submit=on_bash_submit>
                                    <div class="grep-inputs-row">
                                        <input
                                            type="text"
                                            class="path-input grep-pattern-input"
                                            placeholder="Shell command to execute…"
                                            spellcheck="false"
                                            prop:value=move || bash_command.get()
                                            on:input=move |ev| bash_command.set(event_target_value(&ev))
                                        />
                                        <input
                                            type="text"
                                            class="path-input grep-path-input"
                                            placeholder="/working/directory"
                                            spellcheck="false"
                                            prop:value=move || path_input.get()
                                            on:input=move |ev| path_input.set(event_target_value(&ev))
                                        />
                                        <button
                                            type="button"
                                            class="nav-btn"
                                            title="Copy currently browsed path"
                                            on:click=on_use_browsed
                                        >
                                            "Use Browsed Dir"
                                        </button>
                                        <button
                                            type="submit"
                                            class="nav-btn primary-btn"
                                            disabled=move || matches!(bash_state.get(), BashState::Loading)
                                        >
                                            "Run"
                                        </button>
                                    </div>
                                </form>

                                <div class="grep-results">
                                    {move || match bash_state.get() {
                                        BashState::Idle => view! {
                                            <div class="reader-empty">
                                                <div class="empty-title">"Execute a shell command as Human"</div>
                                                <div class="empty-subtitle">
                                                    "Commands run directly in the selected working directory without a ticket."
                                                </div>
                                            </div>
                                        }
                                        .into_any(),
                                        BashState::Loading => view! {
                                            <div class="reader-empty">
                                                <div class="empty-title">"Running command…"</div>
                                            </div>
                                        }
                                        .into_any(),
                                        BashState::Error(msg) => view! {
                                            <div class="reader-error">
                                                <div class="error-title">"Bash failed"</div>
                                                <div class="error-msg">{msg}</div>
                                            </div>
                                        }
                                        .into_any(),
                                        BashState::Loaded(out) => {
                                            let failed = out.exit_code != 0 || out.timed_out;
                                            let status_meta = format!(
                                                "exit_code: {}{}{}",
                                                out.exit_code,
                                                if out.timed_out { " (timed out)" } else { "" },
                                                if out.truncated { " (truncated)" } else { "" }
                                            );
                                            let stdout_empty = out.stdout.is_empty();
                                            let stderr_empty = out.stderr.is_empty();
                                            view! {
                                                <div class="grep-results-meta">
                                                    <span class=if failed { "bash-exit-err" } else { "" }>
                                                        {status_meta}
                                                    </span>
                                                    <span>"bash"</span>
                                                </div>
                                                <div class="bash-output-streams">
                                                    <div class="bash-stream-section">
                                                        <div class="bash-stream-label">"Stdout"</div>
                                                        {if stdout_empty {
                                                            view! { <div class="sidebar-status">"(empty)"</div> }.into_any()
                                                        } else {
                                                            view! { <pre class="bash-stream">{out.stdout}</pre> }.into_any()
                                                        }}
                                                    </div>
                                                    <div class="bash-stream-section">
                                                        <div class="bash-stream-label">"Stderr"</div>
                                                        {if stderr_empty {
                                                            view! { <div class="sidebar-status">"(empty)"</div> }.into_any()
                                                        } else {
                                                            view! { <pre class="bash-stream bash-stream-stderr">{out.stderr}</pre> }.into_any()
                                                        }}
                                                    </div>
                                                </div>
                                            }
                                            .into_any()
                                        }
                                    }}
                                </div>
                            </>
                        }
                        .into_any()
                    } else {
                        view! {
                            <>
                                <form class="grep-form" on:submit=on_submit>
                                    <div class="grep-inputs-row">
                                        <input
                                            type="text"
                                            class="path-input grep-pattern-input"
                                            placeholder="Pattern (regex or fixed text)…"
                                            spellcheck="false"
                                            prop:value=move || pattern_input.get()
                                            on:input=move |ev| pattern_input.set(event_target_value(&ev))
                                        />
                                        <input
                                            type="text"
                                            class="path-input grep-path-input"
                                            placeholder="/path/to/search"
                                            spellcheck="false"
                                            prop:value=move || path_input.get()
                                            on:input=move |ev| path_input.set(event_target_value(&ev))
                                        />
                                        <button
                                            type="button"
                                            class="nav-btn"
                                            title="Copy currently browsed path"
                                            on:click=on_use_browsed
                                        >
                                            "Use Browsed Dir"
                                        </button>
                                        <button
                                            type="submit"
                                            class="nav-btn primary-btn"
                                            disabled=move || matches!(grep_state.get(), GrepState::Loading)
                                        >
                                            "Search"
                                        </button>
                                    </div>

                                    <div class="grep-options">
                                        <label class="grep-checkbox">
                                            <input
                                                type="checkbox"
                                                prop:checked=move || case_insensitive.get()
                                                on:change=move |ev| case_insensitive.set(event_target_checked(&ev))
                                            />
                                            "Case insensitive"
                                        </label>
                                        <label class="grep-checkbox">
                                            <input
                                                type="checkbox"
                                                prop:checked=move || fixed_strings.get()
                                                on:change=move |ev| fixed_strings.set(event_target_checked(&ev))
                                            />
                                            "Fixed string"
                                        </label>
                                        <label class="grep-checkbox">
                                            <input
                                                type="checkbox"
                                                prop:checked=move || show_hidden.get()
                                                on:change=move |ev| show_hidden.set(event_target_checked(&ev))
                                            />
                                            "Show hidden"
                                        </label>
                                    </div>
                                </form>

                                <div class="grep-results">
                                    {move || match grep_state.get() {
                                        GrepState::Idle => view! {
                                            <div class="reader-empty">
                                                <div class="empty-title">"Search files with grep or recursive_grep"</div>
                                                <div class="empty-subtitle">
                                                    "Click any result row to jump straight to that line in the Files tab."
                                                </div>
                                            </div>
                                        }
                                        .into_any(),
                                        GrepState::Loading => view! {
                                            <div class="reader-empty">
                                                <div class="empty-title">"Searching…"</div>
                                            </div>
                                        }
                                        .into_any(),
                                        GrepState::Error(msg) => view! {
                                            <div class="reader-error">
                                                <div class="error-title">"Grep failed"</div>
                                                <div class="error-msg">{msg}</div>
                                            </div>
                                        }
                                        .into_any(),
                                        GrepState::Loaded(out) => {
                                            let cur_offset = out.offset;
                                            let next_offset = out.next_offset;
                                            let summary = if out.matches.is_empty() {
                                                format!(
                                                    "0 match(es) across {} file(s) (offset {})",
                                                    out.files_searched, cur_offset
                                                )
                                            } else {
                                                format!(
                                                    "Matches {}-{} across {} file(s){}",
                                                    cur_offset + 1,
                                                    cur_offset + out.matches.len(),
                                                    out.files_searched,
                                                    if out.truncated { " (more available)" } else { "" }
                                                )
                                            };
                                            let can_prev = !prev_offsets.get_untracked().is_empty();
                                            let matches = out.matches;
                                            view! {
                                                <div class="grep-results-meta">
                                                    <span>{summary}</span>
                                                    <div class="verdict-row">
                                                        <span>
                                                            {if out.recursive { "recursive_grep" } else { "grep" }}
                                                        </span>
                                                        {can_prev.then(|| view! {
                                                            <button
                                                                type="button"
                                                                class="nav-btn"
                                                                on:click=move |_| {
                                                                    if let Some(&prev) = prev_offsets.get_untracked().last() {
                                                                        run_search_at(prev, true);
                                                                    }
                                                                }
                                                            >
                                                                "Prev"
                                                            </button>
                                                        })}
                                                        {next_offset.map(|next| view! {
                                                            <button
                                                                type="button"
                                                                class="nav-btn"
                                                                on:click=move |_| {
                                                                    prev_offsets.update(|stack| stack.push(cur_offset));
                                                                    run_search_at(next, false);
                                                                }
                                                            >
                                                                "Next"
                                                            </button>
                                                        })}
                                                    </div>
                                                </div>
                                                {if matches.is_empty() {
                                                    view! {
                                                        <div class="sidebar-status">"No matches found."</div>
                                                    }
                                                    .into_any()
                                                } else {
                                                    matches
                                                        .into_iter()
                                                        .map(|m| {
                                                            let path_click = m.path.clone();
                                                            let line_num = m.line_number;
                                                            let loc = format!(
                                                                "{}:{}:{}",
                                                                m.path, m.line_number, m.column
                                                            );
                                                            view! {
                                                                <button
                                                                    type="button"
                                                                    class="grep-match-row"
                                                                    on:click=move |_| {
                                                                        on_open_match.run((path_click.clone(), line_num));
                                                                    }
                                                                >
                                                                    <span class="grep-match-loc">{loc}</span>
                                                                    <span class="grep-match-line">{m.line}</span>
                                                                </button>
                                                            }
                                                        })
                                                        .collect_view()
                                                        .into_any()
                                                }}
                                            }
                                            .into_any()
                                        }
                                    }}
                                </div>
                            </>
                        }
                        .into_any()
                    }
                }}
            </section>
        </main>
    }
}
