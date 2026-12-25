use droska_protocol::{MikadoNodeStatus, TicketStatus};
use droska_ui_proto::{
    ActivityMikadoNode, ActivityNodeItem, ActivityStepStatus, ActivityTicketEdge,
    ActivityTranscriptStep, MikadoActivityGraph,
};
use leptos::prelude::*;

const MIKADO_W: f64 = 228.0;
const MIKADO_H: f64 = 68.0;
const TICKET_W: f64 = 204.0;
const TICKET_H: f64 = 52.0;
const TR_W: f64 = 186.0;
const TR_H: f64 = 34.0;
const H_GAP: f64 = 24.0;
const V_GAP: f64 = 40.0;
const ROOT_GAP: f64 = 48.0;
const PAD: f64 = 24.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeStyle {
    Kept,
    Reverted,
    Active,
    Neutral,
}

impl EdgeStyle {
    fn from_ticket_status(status: TicketStatus) -> Self {
        match status {
            TicketStatus::Kept => Self::Kept,
            TicketStatus::RevertRequested | TicketStatus::Reverted => Self::Reverted,
            TicketStatus::Open | TicketStatus::GateFailed | TicketStatus::AwaitingVerification => {
                Self::Active
            }
        }
    }

    fn css_class(self) -> &'static str {
        match self {
            Self::Kept => "mgraph-edge mgraph-edge-kept",
            Self::Reverted => "mgraph-edge mgraph-edge-reverted",
            Self::Active => "mgraph-edge mgraph-edge-active",
            Self::Neutral => "mgraph-edge mgraph-edge-neutral",
        }
    }

    fn marker_url(self) -> &'static str {
        match self {
            Self::Kept => "url(#mgraph-arrow-kept)",
            Self::Reverted => "url(#mgraph-arrow-reverted)",
            Self::Active => "url(#mgraph-arrow-active)",
            Self::Neutral => "url(#mgraph-arrow-neutral)",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutNodeKind {
    Mikado {
        is_goal: bool,
        completed: bool,
        status_label: String,
        description: String,
        node_id: String,
    },
    Ticket {
        status: TicketStatus,
        subject: String,
        tool: Option<String>,
        transcripts: Vec<ActivityTranscriptStep>,
        ticket_id: String,
    },
    Transcript {
        step: ActivityTranscriptStep,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayoutNode {
    pub id: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub kind: LayoutNodeKind,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayoutEdge {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub style: EdgeStyle,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GraphLayout {
    pub width: f64,
    pub height: f64,
    pub nodes: Vec<LayoutNode>,
    pub edges: Vec<LayoutEdge>,
    pub node_count: usize,
    pub ticket_count: usize,
    pub goal_count: usize,
}

struct TreeItem {
    id: String,
    w: f64,
    h: f64,
    kind: LayoutNodeKind,
    incoming_edge: EdgeStyle,
    children: Vec<TreeItem>,
    subtree_w: f64,
}

fn mikado_status_label(node: &ActivityMikadoNode) -> String {
    if node.is_goal {
        if node.completed {
            "done".to_owned()
        } else {
            node.loop_state_label
                .clone()
                .unwrap_or_else(|| "idle".to_owned())
        }
    } else {
        match node.status {
            MikadoNodeStatus::Done => "done".to_owned(),
            MikadoNodeStatus::Active => "active".to_owned(),
            MikadoNodeStatus::Experimenting => "experimenting".to_owned(),
            MikadoNodeStatus::NeedsPrerequisites => "blocked".to_owned(),
            MikadoNodeStatus::Pending => "pending".to_owned(),
        }
    }
}

fn build_ticket_tree(edge: &ActivityTicketEdge) -> TreeItem {
    let style = EdgeStyle::from_ticket_status(edge.status);
    let children = edge
        .discovered_nodes
        .iter()
        .map(|n| build_mikado_tree(n, style))
        .collect();
    TreeItem {
        id: format!("ticket:{}", edge.id),
        w: TICKET_W,
        h: TICKET_H,
        kind: LayoutNodeKind::Ticket {
            status: edge.status,
            subject: edge.subject.clone(),
            tool: edge.tool.clone(),
            transcripts: edge.transcripts.clone(),
            ticket_id: edge.id.clone(),
        },
        incoming_edge: style,
        children,
        subtree_w: TICKET_W,
    }
}

fn build_transcript_tree(step: &ActivityTranscriptStep) -> TreeItem {
    TreeItem {
        id: format!("tr:{}", step.id),
        w: TR_W,
        h: TR_H,
        kind: LayoutNodeKind::Transcript { step: step.clone() },
        incoming_edge: EdgeStyle::Neutral,
        children: Vec::new(),
        subtree_w: TR_W,
    }
}

fn build_mikado_tree(node: &ActivityMikadoNode, incoming_edge: EdgeStyle) -> TreeItem {
    let children = node
        .items
        .iter()
        .map(|item| match item {
            ActivityNodeItem::Ticket(ticket) => build_ticket_tree(ticket),
            ActivityNodeItem::Transcript(tr) => build_transcript_tree(tr),
            ActivityNodeItem::ChildNode(child) => build_mikado_tree(child, EdgeStyle::Neutral),
        })
        .collect();
    TreeItem {
        id: format!("node:{}", node.id),
        w: MIKADO_W,
        h: MIKADO_H,
        kind: LayoutNodeKind::Mikado {
            is_goal: node.is_goal,
            completed: node.completed,
            status_label: mikado_status_label(node),
            description: node.description.clone(),
            node_id: node.id.clone(),
        },
        incoming_edge,
        children,
        subtree_w: MIKADO_W,
    }
}

fn compute_widths(item: &mut TreeItem) {
    if item.children.is_empty() {
        item.subtree_w = item.w;
        return;
    }
    let mut sum = 0.0;
    for (idx, child) in item.children.iter_mut().enumerate() {
        compute_widths(child);
        if idx > 0 {
            sum += H_GAP;
        }
        sum += child.subtree_w;
    }
    item.subtree_w = item.w.max(sum);
}

fn assign_positions(
    item: &TreeItem,
    left: f64,
    top: f64,
    nodes: &mut Vec<LayoutNode>,
    edges: &mut Vec<LayoutEdge>,
    max_right: &mut f64,
    max_bottom: &mut f64,
) {
    let x = left + (item.subtree_w - item.w) / 2.0;
    let y = top;
    *max_right = max_right.max(x + item.w);
    *max_bottom = max_bottom.max(y + item.h);
    nodes.push(LayoutNode {
        id: item.id.clone(),
        x,
        y,
        w: item.w,
        h: item.h,
        kind: item.kind.clone(),
    });

    if item.children.is_empty() {
        return;
    }

    let children_total: f64 = item.children.iter().map(|c| c.subtree_w).sum::<f64>()
        + H_GAP * (item.children.len().saturating_sub(1) as f64);
    let mut cursor = left + (item.subtree_w - children_total) / 2.0;
    let child_y = y + item.h + V_GAP;
    let parent_cx = x + item.w / 2.0;
    let parent_bottom = y + item.h;

    for child in &item.children {
        let child_x = cursor + (child.subtree_w - child.w) / 2.0;
        edges.push(LayoutEdge {
            x1: parent_cx,
            y1: parent_bottom,
            x2: child_x + child.w / 2.0,
            y2: child_y,
            style: child.incoming_edge,
        });
        assign_positions(child, cursor, child_y, nodes, edges, max_right, max_bottom);
        cursor += child.subtree_w + H_GAP;
    }
}

/// Pure-Rust top-down tidy tree layout matching `d3-hierarchy` coordinate placement.
pub fn layout_activity_graph(graph: &MikadoActivityGraph) -> GraphLayout {
    let mut roots = Vec::new();
    for g in &graph.goals {
        roots.push(build_mikado_tree(g, EdgeStyle::Neutral));
    }
    for s in &graph.orphan_tickets {
        roots.push(build_ticket_tree(s));
    }
    for t in &graph.orphan_transcripts {
        roots.push(build_transcript_tree(t));
    }

    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut cursor = PAD;
    let mut max_right = PAD;
    let mut max_bottom = PAD;

    for (idx, root) in roots.iter_mut().enumerate() {
        if idx > 0 {
            cursor += ROOT_GAP;
        }
        compute_widths(root);
        assign_positions(
            root,
            cursor,
            PAD,
            &mut nodes,
            &mut edges,
            &mut max_right,
            &mut max_bottom,
        );
        cursor += root.subtree_w;
    }

    let node_count = nodes
        .iter()
        .filter(|n| matches!(n.kind, LayoutNodeKind::Mikado { .. }))
        .count();
    let ticket_count = nodes
        .iter()
        .filter(|n| matches!(n.kind, LayoutNodeKind::Ticket { .. }))
        .count();

    GraphLayout {
        width: (max_right + PAD).max(260.0),
        height: (max_bottom + PAD).max(120.0),
        nodes,
        edges,
        node_count,
        ticket_count,
        goal_count: graph.goals.len(),
    }
}

fn bezier_path(e: &LayoutEdge) -> String {
    let mid_y = (e.y1 + e.y2) / 2.0;
    format!(
        "M {:.1} {:.1} C {:.1} {:.1}, {:.1} {:.1}, {:.1} {:.1}",
        e.x1, e.y1, e.x1, mid_y, e.x2, mid_y, e.x2, e.y2
    )
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let kept: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let mut trimmed: String = kept.chars().take(max_chars.saturating_sub(1)).collect();
        trimmed.push('…');
        trimmed
    } else {
        kept
    }
}

fn wrap_two_lines(text: &str, max_chars: usize) -> (String, Option<String>) {
    let clean = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.chars().count() <= max_chars {
        return (clean, None);
    }
    let mut line1 = String::new();
    let mut rest_words = Vec::new();
    let mut on_second = false;
    for word in clean.split(' ') {
        let wlen = word.chars().count();
        if !on_second {
            let need = if line1.is_empty() { wlen } else { wlen + 1 };
            if line1.chars().count() + need <= max_chars {
                if !line1.is_empty() {
                    line1.push(' ');
                }
                line1.push_str(word);
                continue;
            }
            if line1.is_empty() {
                line1 = truncate_chars(word, max_chars);
                on_second = true;
                continue;
            }
            on_second = true;
        }
        rest_words.push(word);
    }
    if rest_words.is_empty() {
        (line1, None)
    } else {
        (line1, Some(truncate_chars(&rest_words.join(" "), max_chars)))
    }
}

fn ticket_icon(status: TicketStatus) -> &'static str {
    match status {
        TicketStatus::Open => "📝",
        TicketStatus::GateFailed => "🔧",
        TicketStatus::AwaitingVerification => "⏳",
        TicketStatus::Kept => "✅",
        TicketStatus::RevertRequested | TicketStatus::Reverted => "↩️",
    }
}

fn ticket_status_label(status: TicketStatus) -> &'static str {
    match status {
        TicketStatus::Open => "open",
        TicketStatus::GateFailed => "gate failed",
        TicketStatus::AwaitingVerification => "verifying",
        TicketStatus::Kept => "kept",
        TicketStatus::RevertRequested => "reverting",
        TicketStatus::Reverted => "reverted",
    }
}

fn ticket_css_class(status: TicketStatus) -> &'static str {
    match status {
        TicketStatus::Kept => "mgraph-node-ticket mgraph-ticket-kept",
        TicketStatus::RevertRequested | TicketStatus::Reverted => "mgraph-node-ticket mgraph-ticket-reverted",
        TicketStatus::Open | TicketStatus::GateFailed | TicketStatus::AwaitingVerification => {
            "mgraph-node-ticket mgraph-ticket-active"
        }
    }
}

fn step_icon(status: ActivityStepStatus) -> &'static str {
    match status {
        ActivityStepStatus::Succeeded => "✅",
        ActivityStepStatus::Reverted => "↩️",
        ActivityStepStatus::Failed => "❌",
    }
}

fn step_dot_class(status: ActivityStepStatus) -> &'static str {
    match status {
        ActivityStepStatus::Succeeded => "mgraph-dot mgraph-dot-ok",
        ActivityStepStatus::Reverted => "mgraph-dot mgraph-dot-rev",
        ActivityStepStatus::Failed => "mgraph-dot mgraph-dot-fail",
    }
}

#[component]
pub fn MikadoGraphSvg(
    graph: Memo<Option<MikadoActivityGraph>>,
    live_phase: Memo<Option<String>>,
    title: Memo<String>,
) -> impl IntoView {
    let zoom = RwSignal::new(1.0_f64);
    let selected_id = RwSignal::new(None::<String>);
    let fullscreen = RwSignal::new(false);
    let layout_memo = Memo::new(move |_| graph.with(|g| g.as_ref().map(layout_activity_graph)));
    #[cfg(target_arch = "wasm32")]
    {
        let esc_handle = window_event_listener(leptos::ev::keydown, move |ev| {
            if ev.key() == "Escape" && fullscreen.get_untracked() {
                fullscreen.set(false);
            }
        });
        on_cleanup(move || esc_handle.remove());
    }

    view! {
        <div class=move || {
            if fullscreen.get() {
                "mgraph-root mgraph-fullscreen"
            } else {
                "mgraph-root"
            }
        }>
            <div class="mgraph-toolbar">
                <div class="mgraph-toolbar-left">
                    <Show when=move || fullscreen.get()>
                        <span class="mgraph-fs-title eval-mono">{move || title.get()}</span>
                    </Show>
                    {move || live_phase.get().map(|phase| view! {
                        <span class="mgraph-live-pill">{format!("Live: {phase}")}</span>
                    })}
                    <span class="eval-muted">
                        {move || layout_memo.with(|l| match l {
                            Some(x) => format!("{} goal · {} nodes · {} ticket", x.goal_count, x.node_count, x.ticket_count),
                            None => "No graph yet".to_owned(),
                        })}
                    </span>
                </div>
                <div class="mgraph-zoom-controls">
                    <button
                        type="button"
                        class="nav-btn mgraph-zoom-btn"
                        title="Zoom out"
                        on:click=move |_| zoom.set((zoom.get_untracked() - 0.15).clamp(0.3, 2.5))
                    >
                        "-"
                    </button>
                    <button
                        type="button"
                        class="nav-btn mgraph-zoom-btn"
                        title="Reset zoom"
                        on:click=move |_| zoom.set(1.0)
                    >
                        {move || format!("{}%", (zoom.get() * 100.0).round() as u32)}
                    </button>
                    <button
                        type="button"
                        class="nav-btn mgraph-zoom-btn"
                        title="Zoom in"
                        on:click=move |_| zoom.set((zoom.get_untracked() + 0.15).clamp(0.3, 2.5))
                    >
                        "+"
                    </button>
                    <button
                        type="button"
                        class=move || {
                            if fullscreen.get() {
                                "nav-btn mgraph-zoom-btn mgraph-fs-btn active"
                            } else {
                                "nav-btn mgraph-zoom-btn mgraph-fs-btn"
                            }
                        }
                        title=move || {
                            if fullscreen.get() {
                                "Exit fullscreen (Esc)"
                            } else {
                                "Fullscreen graph"
                            }
                        }
                        on:click=move |_| fullscreen.set(!fullscreen.get_untracked())
                    >
                        {move || if fullscreen.get() { "Exit Fullscreen" } else { "Fullscreen" }}
                    </button>
                </div>
            </div>

            <div class="mgraph-canvas">
                {move || match layout_memo.get() {
                    None => {
                        let msg = if live_phase.get().is_some() {
                            "Waiting for Mikado goal…"
                        } else {
                            "No Mikado graph recorded for this challenge."
                        };
                        view! { <div class="eval-empty">{msg}</div> }.into_any()
                    }
                    Some(layout) => {
                        let vb = format!("0 0 {:.1} {:.1}", layout.width, layout.height);
                        let z = zoom.get();
                        let svg_w = format!("{:.1}", layout.width * z);
                        let svg_h = format!("{:.1}", layout.height * z);
                        let edges = layout.edges;
                        let nodes = layout.nodes;
                        view! {
                            <svg
                                class="mgraph-svg"
                                width=svg_w
                                height=svg_h
                                viewBox=vb
                                role="img"
                                aria-label="Mikado dependency and ticket experiment graph"
                            >
                                <defs>
                                    <marker id="mgraph-arrow-neutral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                                        <path d="M 0 1 L 10 5 L 0 9 z" class="mgraph-arrow-fill-neutral" />
                                    </marker>
                                    <marker id="mgraph-arrow-kept" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                                        <path d="M 0 1 L 10 5 L 0 9 z" class="mgraph-arrow-fill-kept" />
                                    </marker>
                                    <marker id="mgraph-arrow-reverted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                                        <path d="M 0 1 L 10 5 L 0 9 z" class="mgraph-arrow-fill-reverted" />
                                    </marker>
                                    <marker id="mgraph-arrow-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                                        <path d="M 0 1 L 10 5 L 0 9 z" class="mgraph-arrow-fill-active" />
                                    </marker>
                                </defs>

                                <g class="mgraph-edges">
                                    {edges.into_iter().map(|e| {
                                        let d = bezier_path(&e);
                                        let cls = e.style.css_class();
                                        let marker = e.style.marker_url();
                                        view! {
                                            <path d=d class=cls marker-end=marker fill="none" />
                                        }
                                    }).collect_view()}
                                </g>

                                <g class="mgraph-nodes">
                                    {nodes.into_iter().map(|n| {
                                        let nid_click = n.id.clone();
                                        let nid_sel = n.id.clone();
                                        let is_selected = move || selected_id.get().as_deref() == Some(nid_sel.as_str());
                                        let transform = format!("translate({:.1}, {:.1})", n.x, n.y);
                                        let on_click = move |_| {
                                            let cur = selected_id.get_untracked();
                                            if cur.as_deref() == Some(nid_click.as_str()) {
                                                selected_id.set(None);
                                            } else {
                                                selected_id.set(Some(nid_click.clone()));
                                            }
                                        };
                                        match n.kind {
                                            LayoutNodeKind::Mikado {
                                                is_goal,
                                                completed,
                                                status_label,
                                                description,
                                                ..
                                            } => {
                                                let base_cls = if is_goal {
                                                    if completed { "mgraph-node-mikado mgraph-goal mgraph-done" } else { "mgraph-node-mikado mgraph-goal" }
                                                } else if completed {
                                                    "mgraph-node-mikado mgraph-done"
                                                } else {
                                                    "mgraph-node-mikado"
                                                };
                                                let icon = if completed { "✅" } else { "●" };
                                                let kind_tag = if is_goal { "mikado" } else { "node" };
                                                let (line1, line2) = wrap_two_lines(&description, 32);
                                                view! {
                                                    <g
                                                        class=move || if is_selected() { "mgraph-group selected" } else { "mgraph-group" }
                                                        transform=transform
                                                        on:click=on_click
                                                    >
                                                        <title>{description.clone()}</title>
                                                        <rect width=n.w height=n.h rx="10" ry="10" class=base_cls />
                                                        {is_goal.then(|| view! {
                                                            <rect x="3" y="3" width=n.w - 6.0 height=n.h - 6.0 rx="7" ry="7" class="mgraph-goal-inner" />
                                                        })}
                                                        <text x="12" y="20" class="mgraph-node-meta">
                                                            {format!("{icon} [{kind_tag}] {status_label}")}
                                                        </text>
                                                        <text x="12" y="39" class="mgraph-node-text">{line1}</text>
                                                        {line2.map(|l2| view! {
                                                            <text x="12" y="55" class="mgraph-node-text">{l2}</text>
                                                        })}
                                                    </g>
                                                }.into_any()
                                            }
                                            LayoutNodeKind::Ticket {
                                                status,
                                                subject,
                                                tool,
                                                transcripts,
                                                ..
                                            } => {
                                                let cls = ticket_css_class(status);
                                                let header = match &tool {
                                                    Some(t) => format!("{} [ticket] {t}", ticket_icon(status)),
                                                    None => format!("{} [ticket] {}", ticket_icon(status), ticket_status_label(status)),
                                                };
                                                let subj = truncate_chars(&subject, 29);
                                                let dots: Vec<_> = transcripts.iter().take(12).enumerate().collect();
                                                let dot_count = dots.len();
                                                view! {
                                                    <g
                                                        class=move || if is_selected() { "mgraph-group selected" } else { "mgraph-group" }
                                                        transform=transform
                                                        on:click=on_click
                                                    >
                                                        <title>{subject.clone()}</title>
                                                        <rect width=n.w height=n.h rx="14" ry="14" class=cls />
                                                        <text x="12" y="19" class="mgraph-node-meta">{header}</text>
                                                        <text x="12" y="36" class="mgraph-node-text">{subj}</text>
                                                        {dots.into_iter().map(|(idx, step)| {
                                                            let cx = n.w - 12.0 - ((dot_count - 1 - idx) as f64) * 9.0;
                                                            view! {
                                                                <circle cx=cx cy="15" r="3" class=step_dot_class(step.status)>
                                                                    <title>{step.label.clone()}</title>
                                                                </circle>
                                                            }
                                                        }).collect_view()}
                                                    </g>
                                                }.into_any()
                                            }
                                            LayoutNodeKind::Transcript { step } => {
                                                let txt = truncate_chars(&format!("{} {}", step_icon(step.status), step.label), 26);
                                                view! {
                                                    <g
                                                        class=move || if is_selected() { "mgraph-group selected" } else { "mgraph-group" }
                                                        transform=transform
                                                        on:click=on_click
                                                    >
                                                        <title>{step.label.clone()}</title>
                                                        <rect width=n.w height=n.h rx="8" ry="8" class="mgraph-node-tr" />
                                                        <text x="10" y="21" class="mgraph-node-meta">{txt}</text>
                                                    </g>
                                                }.into_any()
                                            }
                                        }
                                    }).collect_view()}
                                </g>
                            </svg>
                        }.into_any()
                    }
                }}
            </div>

            {move || {
                let sel = selected_id.get()?;
                let node = layout_memo.with(|l| {
                    l.as_ref()
                        .and_then(|x| x.nodes.iter().find(|n| n.id == sel).cloned())
                })?;
                Some(view! {
                    <div class="mgraph-detail">
                        <div class="mgraph-detail-head">
                            {match &node.kind {
                                LayoutNodeKind::Mikado { is_goal, status_label, node_id, .. } => {
                                    let kind = if *is_goal { "Mikado Goal" } else { "Prerequisite" };
                                    view! {
                                        <span class="eval-mono">{format!("{kind} · {status_label} · {node_id}")}</span>
                                    }.into_any()
                                }
                                LayoutNodeKind::Ticket { status, tool, ticket_id, .. } => {
                                    let t = tool.as_deref().unwrap_or("none");
                                    view! {
                                        <span class="eval-mono">{format!("ticket · {} · tool={t} · {ticket_id}", ticket_status_label(*status))}</span>
                                    }.into_any()
                                }
                                LayoutNodeKind::Transcript { step } => {
                                    view! {
                                        <span class="eval-mono">{format!("Transcript · {}", step.id)}</span>
                                    }.into_any()
                                }
                            }}
                            <button
                                type="button"
                                class="nav-btn mgraph-zoom-btn"
                                on:click=move |_| selected_id.set(None)
                            >
                                "×"
                            </button>
                        </div>
                        {match node.kind {
                            LayoutNodeKind::Mikado { description, .. } => view! {
                                <div class="mgraph-detail-text">{description}</div>
                            }.into_any(),
                            LayoutNodeKind::Ticket { subject, transcripts, .. } => view! {
                                <div class="mgraph-detail-text">{subject}</div>
                                {(!transcripts.is_empty()).then(|| view! {
                                    <div class="mgraph-detail-steps">
                                        {transcripts.into_iter().map(|s| view! {
                                            <div class="mgraph-detail-step eval-mono">
                                                {format!("{} {}", step_icon(s.status), s.label)}
                                            </div>
                                        }).collect_view()}
                                    </div>
                                })}
                            }.into_any(),
                            LayoutNodeKind::Transcript { step } => view! {
                                <div class="mgraph-detail-text eval-mono">
                                    {format!("{} {}", step_icon(step.status), step.label)}
                                </div>
                            }.into_any(),
                        }}
                    </div>
                })
            }}
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use droska_protocol::Role;

    fn sample_graph() -> MikadoActivityGraph {
        MikadoActivityGraph {
            goals: vec![ActivityMikadoNode {
                id: "goal-1".to_owned(),
                is_goal: true,
                status: MikadoNodeStatus::Experimenting,
                loop_state_label: Some("experimenting".to_owned()),
                completed: false,
                description: "Implement parser cleanly".to_owned(),
                items: vec![
                    ActivityNodeItem::Ticket(ActivityTicketEdge {
                        id: "ticket-1".to_owned(),
                        status: TicketStatus::Reverted,
                        subject: "Naive single edit".to_owned(),
                        tool: Some("edit_file".to_owned()),
                        transcripts: vec![ActivityTranscriptStep {
                            id: "tr-1".to_owned(),
                            status: ActivityStepStatus::Reverted,
                            label: "Verifier/verify (6 msgs)".to_owned(),
                            role: Role::Verifier,
                            phase: "verify".to_owned(),
                            message_count: 6,
                        }],
                        discovered_nodes: vec![
                            ActivityMikadoNode {
                                id: "child-a".to_owned(),
                                is_goal: false,
                                status: MikadoNodeStatus::Done,
                                loop_state_label: None,
                                completed: true,
                                description: "Add lexer helper".to_owned(),
                                items: vec![ActivityNodeItem::Ticket(ActivityTicketEdge {
                                    id: "ticket-2".to_owned(),
                                    status: TicketStatus::Kept,
                                    subject: "Write lexer".to_owned(),
                                    tool: Some("edit_file".to_owned()),
                                    transcripts: Vec::new(),
                                    discovered_nodes: Vec::new(),
                                })],
                            },
                            ActivityMikadoNode {
                                id: "child-b".to_owned(),
                                is_goal: false,
                                status: MikadoNodeStatus::Active,
                                loop_state_label: None,
                                completed: false,
                                description: "Add AST node".to_owned(),
                                items: Vec::new(),
                            },
                        ],
                    }),
                    ActivityNodeItem::Ticket(ActivityTicketEdge {
                        id: "ticket-3".to_owned(),
                        status: TicketStatus::Open,
                        subject: "Retry root goal".to_owned(),
                        tool: Some("edit_file".to_owned()),
                        transcripts: Vec::new(),
                        discovered_nodes: Vec::new(),
                    }),
                ],
            }],
            orphan_tickets: Vec::new(),
            orphan_transcripts: Vec::new(),
        }
    }

    #[test]
    fn layout_activity_graph_places_nodes_without_overlap_and_links_ticket_edges() {
        let layout = layout_activity_graph(&sample_graph());
        assert!(layout.width > 0.0 && layout.height > 0.0);
        assert_eq!(layout.goal_count, 1);
        assert_eq!(layout.node_count, 3);
        assert_eq!(layout.ticket_count, 3);
        assert_eq!(layout.edges.len(), 5);

        for (i, a) in layout.nodes.iter().enumerate() {
            for b in &layout.nodes[i + 1..] {
                let overlap_x = a.x < b.x + b.w && a.x + a.w > b.x;
                let overlap_y = a.y < b.y + b.h && a.y + a.h > b.y;
                assert!(
                    !(overlap_x && overlap_y),
                    "nodes overlap: {} and {}",
                    a.id,
                    b.id
                );
            }
        }

        let by_id = |id: &str| layout.nodes.iter().find(|n| n.id == id).unwrap();
        let goal = by_id("node:goal-1");
        let ticket1 = by_id("ticket:ticket-1");
        let child_a = by_id("node:child-a");
        let child_b = by_id("node:child-b");

        assert!(layout.edges.iter().any(|e| {
            e.style == EdgeStyle::Reverted
                && (e.x1 - (goal.x + goal.w / 2.0)).abs() < 0.01
                && (e.y1 - (goal.y + goal.h)).abs() < 0.01
                && (e.x2 - (ticket1.x + ticket1.w / 2.0)).abs() < 0.01
                && (e.y2 - ticket1.y).abs() < 0.01
        }));
        for child in [child_a, child_b] {
            assert!(layout.edges.iter().any(|e| {
                e.style == EdgeStyle::Reverted
                    && (e.x1 - (ticket1.x + ticket1.w / 2.0)).abs() < 0.01
                    && (e.y1 - (ticket1.y + ticket1.h)).abs() < 0.01
                    && (e.x2 - (child.x + child.w / 2.0)).abs() < 0.01
                    && (e.y2 - child.y).abs() < 0.01
            }));
        }
    }
}
