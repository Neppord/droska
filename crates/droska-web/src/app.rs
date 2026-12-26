use droska_protocol::{
    DirEntryInfo, EntryKind, ListDirArgs, ListDirOutput, ToolCall, ToolOutput,
};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::chat_view::ChatView;
use crate::eval_view::EvalView;
use crate::file_view::{FileView, OpenFileRequest};
use crate::format::{format_bytes, is_within_root, scoped_breadcrumbs};
use crate::mikado_view::MikadoView;
#[cfg(target_arch = "wasm32")]
use crate::sidebar::element_client_rect;
use crate::sidebar::{
    DockZone, DrawerId, DropTarget, MainView, ResizableSidebar, SideSplitResizer, SidebarState,
};
use crate::ticket_view::TicketView;
use crate::tools_view::ToolsView;

fn initial_route_from_url() -> (MainView, bool) {
    #[cfg(target_arch = "wasm32")]
    {
        window()
            .location()
            .hash()
            .map(|h| {
                if h.trim().trim_start_matches('#').eq_ignore_ascii_case("chat") {
                    (MainView::Files, true)
                } else {
                    (MainView::from_hash(&h), false)
                }
            })
            .unwrap_or((MainView::Files, false))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        (MainView::Files, false)
    }
}

fn sync_main_to_url(view: MainView) {
    #[cfg(target_arch = "wasm32")]
    {
        let target = view.as_hash();
        let location = window().location();
        if location.hash().ok().as_deref() != Some(target) {
            let _ = location.set_hash(target);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = view;
    }
}

#[derive(Clone)]
enum DirState {
    Loading,
    Loaded(ListDirOutput),
    Error(String),
}

#[component]
pub fn App() -> impl IntoView {
    let (initial_tab, open_chat) = initial_route_from_url();
    AppWithInitialTab(AppWithInitialTabProps {
        initial_tab,
        open_chat,
    })
}

#[component]
fn AppWithInitialTab(initial_tab: MainView, open_chat: bool) -> impl IntoView {
    let sidebar_state = SidebarState::new(initial_tab);
    if open_chat {
        sidebar_state.open_drawer(DrawerId::Chat);
    }
    provide_context(sidebar_state);
    Effect::new(move || {
        sync_main_to_url(sidebar_state.main_view.get());
    });
    let ticket_root = RwSignal::new(String::new());

    let root_dir = RwSignal::new(String::new());
    let current_dir = RwSignal::new(String::new());
    let show_hidden = RwSignal::new(false);
    let filter_query = RwSignal::new(String::new());
    let dir_state = RwSignal::new(DirState::Loading);
    let dir_req_id = RwSignal::new(0u64);

    let selected_file_path = RwSignal::new(None::<String>);
    let open_request = RwSignal::new(None::<OpenFileRequest>);
    let open_req_seq = RwSignal::new(0u64);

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

    let request_open_file = move |target_path: String, target_line: Option<usize>| {
        let seq = open_req_seq.get_untracked() + 1;
        open_req_seq.set(seq);
        sidebar_state.main_view.set(MainView::Files);
        open_request.set(Some(OpenFileRequest {
            seq,
            path: target_path,
            target_line,
            page: None,
        }));
    };

    let refresh_dir_after_save = move |saved_path: String| {
        let dir = current_dir.get_untracked();
        if !dir.is_empty() && is_within_root(&saved_path, &dir) {
            let hidden = show_hidden.get_untracked();
            let req_id = dir_req_id.get_untracked() + 1;
            dir_req_id.set(req_id);
            spawn_local(async move {
                if let Ok(ToolOutput::ListDir(output)) = api::invoke_tool(ToolCall::ListDir(ListDirArgs {
                    path: dir,
                    show_hidden: hidden,
                }))
                .await
                    && dir_req_id.get_untracked() == req_id
                {
                    dir_state.set(DirState::Loaded(output));
                }
            });
        }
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
        sidebar_state.open_drawer(DrawerId::Files);
        sidebar_state.main_view.set(MainView::Files);
        request_open_file(file_path, None);
    });

    let on_open_match = Callback::new(move |(file_path, line): (String, usize)| {
        sidebar_state.open_drawer(DrawerId::Files);
        sidebar_state.main_view.set(MainView::Files);
        request_open_file(file_path, Some(line));
    });

    let on_file_saved = Callback::new(move |saved_path: String| {
        refresh_dir_after_save(saved_path);
    });

    let on_open_tickets_tab = Callback::new(move |()| {
        sidebar_state.open_drawer(DrawerId::Tickets);
        sidebar_state.main_view.set(MainView::Tickets);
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

    #[cfg(target_arch = "wasm32")]
    {
        let move_handle = window_event_listener(leptos::ev::mousemove, move |ev| {
            let Some(mut drag) = sidebar_state.tab_drag.get_untracked() else {
                return;
            };
            let x = ev.client_x() as f64;
            let y = ev.client_y() as f64;
            drag.client_x = x;
            drag.client_y = y;
            if !drag.active {
                let dx = x - drag.start_x;
                let dy = y - drag.start_y;
                if (dx * dx + dy * dy).sqrt() > 4.0 {
                    drag.active = true;
                }
            }
            sidebar_state.tab_drag.set(Some(drag));
        });
        let up_handle = window_event_listener(leptos::ev::mouseup, move |_| {
            let Some(drag) = sidebar_state.tab_drag.get_untracked() else {
                return;
            };
            sidebar_state.tab_drag.set(None);
            if drag.active {
                sidebar_state.suppress_tab_click.set(true);
                set_timeout(
                    move || {
                        let _ = sidebar_state.suppress_tab_click.try_set(false);
                    },
                    std::time::Duration::from_millis(0),
                );
                if let Some(target) = drag.target {
                    sidebar_state.move_drawer(drag.drawer, target.zone, Some(target.insert_index));
                }
            }
        });
        let key_handle = window_event_listener(leptos::ev::keydown, move |ev| {
            if ev.key() == "Escape" && sidebar_state.tab_drag.get_untracked().is_some() {
                sidebar_state.tab_drag.set(None);
            }
        });
        on_cleanup(move || {
            move_handle.remove();
            up_handle.remove();
            key_handle.remove();
        });
    }

    let workbench_style = move || {
        if sidebar_state.is_side_vertically_split() {
            let split = sidebar_state.mid_split_pct.get();
            format!(
                "grid-template-rows: auto auto auto minmax(80px, {split:.1}fr) 5px minmax(80px, {:.1}fr) auto auto auto;",
                100.0 - split
            )
        } else {
            "grid-template-rows: auto auto auto minmax(0, 1fr) 0px 0px auto auto auto;".to_owned()
        }
    };

    view! {
        <div class="app-shell">
            <div
                class=move || {
                    if sidebar_state.is_dragging_active() {
                        "workbench dock-dragging"
                    } else {
                        "workbench"
                    }
                }
                node_ref=sidebar_state.workbench_ref
                style=workbench_style
                on:mousemove=move |ev| {
                    if sidebar_state.is_dragging_active() {
                        sidebar_state.set_drop_target(
                            None,
                            ev.client_x() as f64,
                            ev.client_y() as f64,
                        );
                    }
                }
            >
                <nav
                    class=move || {
                        let empty = sidebar_state.layout.with(|l| {
                            l.drawers_in(DockZone::LeftTop).is_empty()
                                && l.drawers_in(DockZone::LeftBottom).is_empty()
                        });
                        if empty {
                            "gutter gutter-left gutter-empty"
                        } else {
                            "gutter gutter-left"
                        }
                    }
                    aria-label="Left drawers"
                >
                    {render_dock_zone(DockZone::LeftTop, "dock-zone dock-zone-left-top", sidebar_state)}
                    {render_dock_zone(DockZone::LeftBottom, "dock-zone dock-zone-left-bottom", sidebar_state)}
                </nav>

                <nav
                    class=move || {
                        let empty = sidebar_state
                            .layout
                            .with(|l| l.drawers_in(DockZone::TopCenter).is_empty());
                        if empty {
                            "gutter gutter-horizontal gutter-top gutter-empty"
                        } else {
                            "gutter gutter-horizontal gutter-top"
                        }
                    }
                    aria-label="Top drawers"
                >
                    {render_dock_zone(DockZone::TopCenter, "dock-zone dock-zone-top-center", sidebar_state)}
                </nav>

                <div class=move || {
                    if sidebar_state.is_drawer_open(DrawerId::Chat) {
                        "slot-group"
                    } else {
                        "slot-group hide-drawer"
                    }
                }>
                    <ResizableSidebar class="sidebar chat-drawer" drawer=DrawerId::Chat>
                        <ChatView workspace_dir=current_dir />
                    </ResizableSidebar>
                </div>

                <div class=move || {
                    let show_drawer = sidebar_state.is_drawer_open(DrawerId::Files);
                    let show_main = sidebar_state.main_view.get() == MainView::Files;
                    match (show_drawer, show_main) {
                        (true, true) => "slot-group",
                        (true, false) => "slot-group hide-main",
                        (false, true) => "slot-group hide-drawer",
                        (false, false) => "slot-group hide-drawer hide-main",
                    }
                }>
                <ResizableSidebar class="sidebar" drawer=DrawerId::Files>
                    <div class="files-path-bar">
                        <button
                            type="button"
                            class="nav-btn pager-btn files-up-btn"
                            title="Parent directory"
                            disabled=move || up_target().is_none()
                            on:click=move |_| {
                                if let Some(target) = up_target() {
                                    open_dir(target, show_hidden.get_untracked());
                                }
                            }
                        >
                            "↑ Up"
                        </button>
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
                    </div>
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
                                                                    request_open_file(entry_path.clone(), None);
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

                <FileView
                    open_request=open_request
                    selected_file_path=selected_file_path
                    on_file_saved=on_file_saved
                />
                </div>

                <Show when=move || {
                    sidebar_state.is_drawer_open(DrawerId::Tools)
                        || sidebar_state.main_view.get() == MainView::Tools
                }>
                    <ToolsView
                        browsed_dir=current_dir
                        on_open_match=on_open_match
                    />
                </Show>

                <Show when=move || {
                    sidebar_state.is_drawer_open(DrawerId::Mikado)
                        || sidebar_state.main_view.get() == MainView::Mikado
                }>
                    <MikadoView
                        ticket_root=ticket_root
                        browsed_dir=current_dir
                        on_open_raw_file=on_open_raw_file
                        on_open_tickets_tab=on_open_tickets_tab
                    />
                </Show>

                <Show when=move || {
                    sidebar_state.is_drawer_open(DrawerId::Tickets)
                        || sidebar_state.main_view.get() == MainView::Tickets
                }>
                    <TicketView
                        ticket_root=ticket_root
                        browsed_dir=current_dir
                        on_open_raw_file=on_open_raw_file
                    />
                </Show>

                <Show when=move || {
                    sidebar_state.is_drawer_open(DrawerId::Eval)
                        || sidebar_state.main_view.get() == MainView::Eval
                }>
                    <EvalView on_open_raw_file=on_open_raw_file />
                </Show>

                <Show when=move || {
                    sidebar_state.is_zone_open(DockZone::LeftTop)
                        && sidebar_state.is_zone_open(DockZone::LeftBottom)
                }>
                    <SideSplitResizer col=2 />
                </Show>

                <Show when=move || {
                    sidebar_state.is_zone_open(DockZone::RightTop)
                        && sidebar_state.is_zone_open(DockZone::RightBottom)
                }>
                    <SideSplitResizer col=6 />
                </Show>

                <nav
                    class=move || {
                        let empty = sidebar_state
                            .layout
                            .with(|l| l.drawers_in(DockZone::BottomCenter).is_empty());
                        if empty {
                            "gutter gutter-horizontal gutter-bottom gutter-empty"
                        } else {
                            "gutter gutter-horizontal gutter-bottom"
                        }
                    }
                    aria-label="Bottom drawers"
                >
                    {render_dock_zone(DockZone::BottomCenter, "dock-zone dock-zone-bottom-center", sidebar_state)}
                </nav>

                <nav
                    class=move || {
                        let empty = sidebar_state.layout.with(|l| {
                            l.drawers_in(DockZone::RightTop).is_empty()
                                && l.drawers_in(DockZone::RightBottom).is_empty()
                        });
                        if empty {
                            "gutter gutter-right gutter-empty"
                        } else {
                            "gutter gutter-right"
                        }
                    }
                    aria-label="Right drawers"
                >
                    {render_dock_zone(DockZone::RightTop, "dock-zone dock-zone-right-top", sidebar_state)}
                    {render_dock_zone(DockZone::RightBottom, "dock-zone dock-zone-right-bottom", sidebar_state)}
                </nav>

                {render_drag_overlays(sidebar_state)}
            </div>
        </div>
    }
}

fn render_dock_zone(
    zone: DockZone,
    base_class: &'static str,
    state: SidebarState,
) -> impl IntoView {
    let zone_class = move || {
        let mut cls = String::from(base_class);
        if let Some(drag) = state.tab_drag.get()
            && drag.active
        {
            let empty = state.layout.with(|l| l.drawers_in(zone).is_empty());
            if empty {
                cls.push_str(" drag-hint");
            }
            if drag.target.is_some_and(|t| t.zone == zone) {
                cls.push_str(" drop-hover");
            }
        }
        cls
    };

    view! {
        <div
            class=zone_class
            data-dock-zone=zone.key()
            data-zone-label=zone.label()
            on:mousemove=move |ev| {
                if !state.is_dragging_active() {
                    return;
                }
                ev.stop_propagation();
                let len = state.layout.with_untracked(|l| l.drawers_in(zone).len());
                state.set_drop_target(
                    Some(DropTarget {
                        zone,
                        insert_index: len,
                    }),
                    ev.client_x() as f64,
                    ev.client_y() as f64,
                );
            }
        >
            {move || {
                let drawers = state.layout.with(|l| l.drawers_in(zone).to_vec());
                let len = drawers.len();
                drawers
                    .into_iter()
                    .enumerate()
                    .map(|(idx, drawer)| {
                        let tab_class = move || {
                            let mut cls = String::from("gutter-btn");
                            if state.is_drawer_open(drawer) {
                                cls.push_str(" active");
                            }
                            if let Some(drag) = state.tab_drag.get()
                                && drag.active
                            {
                                if drag.drawer == drawer {
                                    cls.push_str(" dragging-source");
                                }
                                if let Some(target) = drag.target
                                    && target.zone == zone
                                {
                                    if target.insert_index == idx {
                                        cls.push_str(" drop-before");
                                    } else if idx + 1 == len && target.insert_index == len {
                                        cls.push_str(" drop-after");
                                    }
                                }
                            }
                            cls
                        };

                        view! {
                            <button
                                type="button"
                                class=tab_class
                                data-drawer=drawer.key()
                                title=format!("{} drawer (drag to rearrange)", drawer.label())
                                on:mousedown=move |ev| {
                                    if ev.button() != 0 {
                                        return;
                                    }
                                    ev.prevent_default();
                                    ev.stop_propagation();
                                    state.start_tab_drag(
                                        drawer,
                                        ev.client_x() as f64,
                                        ev.client_y() as f64,
                                    );
                                }
                                on:mousemove=move |ev| {
                                    if !state.is_dragging_active() {
                                        return;
                                    }
                                    ev.stop_propagation();
                                    let first_half = {
                                        #[cfg(target_arch = "wasm32")]
                                        {
                                            ev.current_target()
                                                .and_then(|t| {
                                                    let js_val: &leptos::wasm_bindgen::JsValue =
                                                        t.as_ref();
                                                    element_client_rect(js_val)
                                                })
                                                .is_some_and(|(left, top, width, height)| {
                                                    if zone.is_horizontal() {
                                                        (ev.client_x() as f64) < left + width / 2.0
                                                    } else {
                                                        (ev.client_y() as f64) < top + height / 2.0
                                                    }
                                                })
                                        }
                                        #[cfg(not(target_arch = "wasm32"))]
                                        {
                                            let _ = ev;
                                            true
                                        }
                                    };
                                    let insert_index = if first_half { idx } else { idx + 1 };
                                    state.set_drop_target(
                                        Some(DropTarget { zone, insert_index }),
                                        ev.client_x() as f64,
                                        ev.client_y() as f64,
                                    );
                                }
                                on:click=move |_| {
                                    if state.suppress_tab_click.get_untracked() {
                                        state.suppress_tab_click.set(false);
                                        return;
                                    }
                                    state.toggle_drawer(drawer);
                                }
                            >
                                {drawer.label()}
                            </button>
                        }
                    })
                    .collect_view()
            }}
        </div>
    }
}

fn render_overlay_pad(zone: DockZone, cls: &'static str, state: SidebarState) -> impl IntoView {
    view! {
        <div
            class=move || {
                let hovered = state
                    .tab_drag
                    .with(|d| d.and_then(|s| s.target).is_some_and(|t| t.zone == zone));
                if hovered {
                    format!("dock-overlay-zone {cls} drop-hover")
                } else {
                    format!("dock-overlay-zone {cls}")
                }
            }
            data-dock-zone=zone.key()
            on:mousemove=move |ev| {
                ev.stop_propagation();
                state.set_drop_target(
                    Some(DropTarget {
                        zone,
                        insert_index: 0,
                    }),
                    ev.client_x() as f64,
                    ev.client_y() as f64,
                );
            }
        >
            {zone.label()}
        </div>
    }
}

fn render_drag_overlays(state: SidebarState) -> impl IntoView {
    view! {
        <Show when=move || state.is_dragging_active()>
            {move || {
                let (top_empty, bottom_empty, left_empty, right_empty) =
                    state.layout.with(|l| {
                        (
                            l.drawers_in(DockZone::TopCenter).is_empty(),
                            l.drawers_in(DockZone::BottomCenter).is_empty(),
                            l.drawers_in(DockZone::LeftTop).is_empty()
                                && l.drawers_in(DockZone::LeftBottom).is_empty(),
                            l.drawers_in(DockZone::RightTop).is_empty()
                                && l.drawers_in(DockZone::RightBottom).is_empty(),
                        )
                    });
                view! {
                    <>
                        {top_empty.then(|| render_overlay_pad(DockZone::TopCenter, "dock-overlay-top", state))}
                        {bottom_empty.then(|| render_overlay_pad(DockZone::BottomCenter, "dock-overlay-bottom", state))}
                        {left_empty.then(|| view! {
                            <>
                                {render_overlay_pad(DockZone::LeftTop, "dock-overlay-left-top", state)}
                                {render_overlay_pad(DockZone::LeftBottom, "dock-overlay-left-bottom", state)}
                            </>
                        })}
                        {right_empty.then(|| view! {
                            <>
                                {render_overlay_pad(DockZone::RightTop, "dock-overlay-right-top", state)}
                                {render_overlay_pad(DockZone::RightBottom, "dock-overlay-right-bottom", state)}
                            </>
                        })}
                        {move || {
                            let drag = state.tab_drag.get()?;
                            if !drag.active {
                                return None;
                            }
                            let target = drag.target?;
                            let preview_cls = match target.zone {
                                DockZone::LeftTop => "dock-preview-box dock-preview-left-top",
                                DockZone::LeftBottom => "dock-preview-box dock-preview-left-bottom",
                                DockZone::RightTop => "dock-preview-box dock-preview-right-top",
                                DockZone::RightBottom => "dock-preview-box dock-preview-right-bottom",
                                DockZone::TopCenter => "dock-preview-box dock-preview-top",
                                DockZone::BottomCenter => "dock-preview-box dock-preview-bottom",
                            };
                            Some(view! { <div class=preview_cls /> })
                        }}
                        {move || {
                            let drag = state.tab_drag.get()?;
                            if !drag.active {
                                return None;
                            }
                            let text = match drag.target {
                                Some(t) => format!("{} → {}", drag.drawer.label(), t.zone.label()),
                                None => drag.drawer.label().to_owned(),
                            };
                            let (gx, gy) = {
                                #[cfg(target_arch = "wasm32")]
                                {
                                    let vw = window()
                                        .inner_width()
                                        .ok()
                                        .and_then(|v| v.as_f64())
                                        .unwrap_or(1280.0);
                                    let vh = window()
                                        .inner_height()
                                        .ok()
                                        .and_then(|v| v.as_f64())
                                        .unwrap_or(800.0);
                                    let x = if drag.client_x + 170.0 > vw {
                                        (drag.client_x - 12.0).max(8.0)
                                    } else {
                                        drag.client_x + 12.0
                                    };
                                    let y = if drag.client_y + 42.0 > vh {
                                        (drag.client_y - 32.0).max(8.0)
                                    } else {
                                        drag.client_y + 10.0
                                    };
                                    (x, y)
                                }
                                #[cfg(not(target_arch = "wasm32"))]
                                {
                                    (drag.client_x + 12.0, drag.client_y + 10.0)
                                }
                            };
                            let flip_x = {
                                #[cfg(target_arch = "wasm32")]
                                {
                                    let vw = window()
                                        .inner_width()
                                        .ok()
                                        .and_then(|v| v.as_f64())
                                        .unwrap_or(1280.0);
                                    drag.client_x + 170.0 > vw
                                }
                                #[cfg(not(target_arch = "wasm32"))]
                                {
                                    false
                                }
                            };
                            let transform = if flip_x {
                                " transform: translateX(-100%);"
                            } else {
                                ""
                            };
                            let style = format!("left: {gx:.0}px; top: {gy:.0}px;{transform}");
                            Some(view! {
                                <div class="dock-drag-ghost" style=style>{text}</div>
                            })
                        }}
                    </>
                }
            }}
        </Show>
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
        render_app_tab_html(MainView::Files)
    }

    fn render_app_tab_html(initial_tab: MainView) -> String {
        let _ = Executor::init_custom_executor(NoopExecutor);
        let owner = Owner::new();
        owner.with(|| {
            untrack(|| view! { <AppWithInitialTab initial_tab=initial_tab open_chat=false /> }.to_html())
        })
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
        let html = render_app_tab_html(MainView::Files);
        assert!(
            !html.contains("class=\"topbar\"") && !html.contains("<header"),
            "topbar header should be removed"
        );
        let filter_bar = extract_element(&html, "<div class=\"filter-bar\"", "</div>")
            .expect("filter-bar should render");

        let mut failures = Vec::new();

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
    fn gutters_render_all_six_drawer_tabs_without_topbar() {
        let html = render_app_html();
        assert!(!html.contains("class=\"topbar\""), "topbar should not render");
        assert!(!html.contains("brand-mark"), "brand-mark should not render");
        let left_pos = html.find("gutter-left").expect("left gutter should render");
        let top_pos = html.find("gutter-top").expect("top gutter should render");
        let right_pos = html.find("gutter-right").expect("right gutter should render");
        let left_chunk = &html[left_pos..html[left_pos..].find("</nav>").unwrap() + left_pos];
        let top_chunk = &html[top_pos..html[top_pos..].find("</nav>").unwrap() + top_pos];
        let right_chunk = &html[right_pos..html[right_pos..].find("</nav>").unwrap() + right_pos];
        let left_text = strip_tags(left_chunk);
        let top_text = strip_tags(top_chunk);
        let right_text = strip_tags(right_chunk);
        assert!(
            !top_chunk[..top_chunk.find('>').unwrap()].contains("gutter-empty"),
            "top gutter should not be empty when Chat is docked there"
        );
        assert!(left_text.contains("Files"), "missing Files drawer: {left_text}");
        assert!(left_text.contains("Tools"), "missing Tools drawer: {left_text}");
        assert!(top_text.contains("Chat"), "missing Chat drawer in top gutter: {top_text}");
        assert!(right_text.contains("Mikado"), "missing Mikado drawer: {right_text}");
        assert!(right_text.contains("Tickets"), "missing Tickets drawer: {right_text}");
        assert!(right_text.contains("Eval"), "missing Eval drawer: {right_text}");
    }

    #[test]
    fn active_tab_hash_roundtrip() {
        for view in [
            MainView::Files,
            MainView::Tools,
            MainView::Mikado,
            MainView::Tickets,
            MainView::Eval,
        ] {
            assert_eq!(MainView::from_hash(view.as_hash()), view);
        }
        assert_eq!(MainView::from_hash(""), MainView::Files);
        assert_eq!(MainView::from_hash("#chat"), MainView::Files);
        assert_eq!(MainView::from_hash("#unknown"), MainView::Files);
    }
}
