use droska_protocol::{MikadoNodeStatus, Role, TicketStatus};
use droska_ui_proto::{
    ActivityMikadoNode, ActivityNodeItem, ActivityStepStatus, ActivityTicketEdge,
    ActivityTranscriptStep, MikadoActivityGraph,
};
use leptos::html::Div;
use leptos::prelude::*;

const MIKADO_W: f64 = 228.0;
const MIKADO_H: f64 = 68.0;
const TICKET_W: f64 = 204.0;
const TICKET_H: f64 = 60.0;
const TR_W: f64 = 186.0;
const TR_H: f64 = 34.0;
const H_GAP: f64 = 24.0;
const V_GAP: f64 = 40.0;
const LR_SIBLING_GAP: f64 = 18.0;
const LR_DEPTH_GAP: f64 = 48.0;
const ROOT_GAP: f64 = 48.0;
const PAD: f64 = 24.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphDirection {
    TopDown,
    LeftRight,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphSelection {
    MikadoNode {
        node_id: String,
        role: Option<Role>,
    },
    Ticket {
        ticket_id: String,
        role: Option<Role>,
        transcript_id: Option<String>,
    },
    Transcript {
        transcript_id: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedTicketStep {
    pub step: ActivityTranscriptStep,
    pub step_index: usize,
    pub role_rep: usize,
    pub role_total: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedNodeStep {
    pub step: ActivityTranscriptStep,
    pub ticket_id: Option<String>,
    pub ticket_subject: Option<String>,
    pub role_rep: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedSelection {
    MikadoNode {
        node_id: String,
        is_goal: bool,
        status_label: String,
        description: String,
        role: Option<Role>,
        role_counts: Vec<(Role, usize)>,
        direct_tickets: Vec<ActivityTicketEdge>,
        steps: Vec<IndexedNodeStep>,
        transcript_ids: Vec<String>,
    },
    Ticket {
        ticket_id: String,
        status: TicketStatus,
        subject: String,
        tool: Option<String>,
        role: Option<Role>,
        selected_transcript_id: Option<String>,
        role_counts: Vec<(Role, usize)>,
        all_steps: Vec<IndexedTicketStep>,
        visible_steps: Vec<IndexedTicketStep>,
        transcript_ids: Vec<String>,
    },
    Transcript {
        step: ActivityTranscriptStep,
        transcript_ids: Vec<String>,
    },
}

pub fn role_display_name(role: Role) -> &'static str {
    match role {
        Role::Requester => "Requester",
        Role::ToolExecutor => "ToolExecutor",
        Role::Verifier => "Verifier",
        Role::Human => "Human",
    }
}

pub fn role_short_name(role: Role) -> &'static str {
    match role {
        Role::Requester => "Req",
        Role::ToolExecutor => "Tool",
        Role::Verifier => "Ver",
        Role::Human => "Hum",
    }
}

pub fn ticket_role_counts(steps: &[ActivityTranscriptStep]) -> Vec<(Role, usize)> {
    let mut counts: Vec<(Role, usize)> = Vec::new();
    for step in steps {
        if let Some((_, count)) = counts.iter_mut().find(|(r, _)| *r == step.role) {
            *count += 1;
        } else {
            counts.push((step.role, 1));
        }
    }
    counts
}

pub fn index_ticket_steps(steps: &[ActivityTranscriptStep]) -> Vec<IndexedTicketStep> {
    let totals = ticket_role_counts(steps);
    let mut seen: Vec<(Role, usize)> = Vec::new();
    steps
        .iter()
        .enumerate()
        .map(|(idx, step)| {
            let role_rep = if let Some((_, count)) = seen.iter_mut().find(|(r, _)| *r == step.role)
            {
                *count += 1;
                *count
            } else {
                seen.push((step.role, 1));
                1
            };
            let role_total = totals
                .iter()
                .find(|(r, _)| *r == step.role)
                .map(|(_, c)| *c)
                .unwrap_or(1);
            IndexedTicketStep {
                step: step.clone(),
                step_index: idx + 1,
                role_rep,
                role_total,
            }
        })
        .collect()
}

fn find_mikado_node<'a>(
    nodes: &'a [ActivityMikadoNode],
    target_id: &str,
) -> Option<&'a ActivityMikadoNode> {
    for node in nodes {
        if node.id == target_id {
            return Some(node);
        }
        for item in &node.items {
            match item {
                ActivityNodeItem::ChildNode(child) => {
                    if let Some(found) = find_mikado_node(std::slice::from_ref(child), target_id) {
                        return Some(found);
                    }
                }
                ActivityNodeItem::Ticket(ticket) => {
                    if let Some(found) = find_mikado_node(&ticket.discovered_nodes, target_id) {
                        return Some(found);
                    }
                }
                ActivityNodeItem::Transcript(_) => {}
            }
        }
    }
    None
}

fn find_ticket_in_nodes<'a>(
    nodes: &'a [ActivityMikadoNode],
    target_id: &str,
) -> Option<&'a ActivityTicketEdge> {
    for node in nodes {
        for item in &node.items {
            match item {
                ActivityNodeItem::Ticket(ticket) => {
                    if ticket.id == target_id {
                        return Some(ticket);
                    }
                    if let Some(found) = find_ticket_in_nodes(&ticket.discovered_nodes, target_id) {
                        return Some(found);
                    }
                }
                ActivityNodeItem::ChildNode(child) => {
                    if let Some(found) = find_ticket_in_nodes(std::slice::from_ref(child), target_id)
                    {
                        return Some(found);
                    }
                }
                ActivityNodeItem::Transcript(_) => {}
            }
        }
    }
    None
}

fn find_ticket_edge<'a>(
    graph: &'a MikadoActivityGraph,
    target_id: &str,
) -> Option<&'a ActivityTicketEdge> {
    if let Some(found) = find_ticket_in_nodes(&graph.goals, target_id) {
        return Some(found);
    }
    for ticket in &graph.orphan_tickets {
        if ticket.id == target_id {
            return Some(ticket);
        }
        if let Some(found) = find_ticket_in_nodes(&ticket.discovered_nodes, target_id) {
            return Some(found);
        }
    }
    None
}

fn find_transcript_in_nodes<'a>(
    nodes: &'a [ActivityMikadoNode],
    target_id: &str,
) -> Option<&'a ActivityTranscriptStep> {
    for node in nodes {
        for item in &node.items {
            match item {
                ActivityNodeItem::Transcript(tr) if tr.id == target_id => return Some(tr),
                ActivityNodeItem::Ticket(ticket) => {
                    if let Some(tr) = ticket.transcripts.iter().find(|t| t.id == target_id) {
                        return Some(tr);
                    }
                    if let Some(found) =
                        find_transcript_in_nodes(&ticket.discovered_nodes, target_id)
                    {
                        return Some(found);
                    }
                }
                ActivityNodeItem::ChildNode(child) => {
                    if let Some(found) =
                        find_transcript_in_nodes(std::slice::from_ref(child), target_id)
                    {
                        return Some(found);
                    }
                }
                ActivityNodeItem::Transcript(_) => {}
            }
        }
    }
    None
}

fn find_transcript_step<'a>(
    graph: &'a MikadoActivityGraph,
    target_id: &str,
) -> Option<&'a ActivityTranscriptStep> {
    if let Some(found) = find_transcript_in_nodes(&graph.goals, target_id) {
        return Some(found);
    }
    for ticket in &graph.orphan_tickets {
        if let Some(tr) = ticket.transcripts.iter().find(|t| t.id == target_id) {
            return Some(tr);
        }
        if let Some(found) = find_transcript_in_nodes(&ticket.discovered_nodes, target_id) {
            return Some(found);
        }
    }
    graph
        .orphan_transcripts
        .iter()
        .find(|t| t.id == target_id)
}

pub fn resolve_selection(
    graph: &MikadoActivityGraph,
    selection: &GraphSelection,
) -> Option<ResolvedSelection> {
    match selection {
        GraphSelection::MikadoNode { node_id, role } => {
            let node = find_mikado_node(&graph.goals, node_id)?;
            let mut direct_tickets = Vec::new();
            let mut steps = Vec::new();
            let mut direct_role_seen: Vec<(Role, usize)> = Vec::new();
            let mut all_roles: Vec<ActivityTranscriptStep> = Vec::new();

            for item in &node.items {
                match item {
                    ActivityNodeItem::Ticket(ticket) => {
                        direct_tickets.push(ticket.clone());
                        for indexed in index_ticket_steps(&ticket.transcripts) {
                            all_roles.push(indexed.step.clone());
                            steps.push(IndexedNodeStep {
                                step: indexed.step,
                                ticket_id: Some(ticket.id.clone()),
                                ticket_subject: Some(ticket.subject.clone()),
                                role_rep: indexed.role_rep,
                            });
                        }
                    }
                    ActivityNodeItem::Transcript(tr) => {
                        let role_rep = if let Some((_, count)) =
                            direct_role_seen.iter_mut().find(|(r, _)| *r == tr.role)
                        {
                            *count += 1;
                            *count
                        } else {
                            direct_role_seen.push((tr.role, 1));
                            1
                        };
                        all_roles.push(tr.clone());
                        steps.push(IndexedNodeStep {
                            step: tr.clone(),
                            ticket_id: None,
                            ticket_subject: None,
                            role_rep,
                        });
                    }
                    ActivityNodeItem::ChildNode(_) => {}
                }
            }

            let role_counts = ticket_role_counts(&all_roles);
            let transcript_ids = steps
                .iter()
                .filter(|s| role.is_none_or(|r| s.step.role == r))
                .map(|s| s.step.id.clone())
                .collect();

            Some(ResolvedSelection::MikadoNode {
                node_id: node.id.clone(),
                is_goal: node.is_goal,
                status_label: mikado_status_label(node),
                description: node.description.clone(),
                role: *role,
                role_counts,
                direct_tickets,
                steps,
                transcript_ids,
            })
        }
        GraphSelection::Ticket {
            ticket_id,
            role,
            transcript_id,
        } => {
            let edge = find_ticket_edge(graph, ticket_id)?;
            let role_counts = ticket_role_counts(&edge.transcripts);
            let all_steps = index_ticket_steps(&edge.transcripts);
            let visible_steps: Vec<IndexedTicketStep> = all_steps
                .iter()
                .filter(|s| role.is_none_or(|r| s.step.role == r))
                .cloned()
                .collect();
            let transcript_ids = match transcript_id
                .as_deref()
                .filter(|tid| all_steps.iter().any(|s| s.step.id == *tid))
            {
                Some(tid) => vec![tid.to_owned()],
                None => visible_steps.iter().map(|s| s.step.id.clone()).collect(),
            };

            Some(ResolvedSelection::Ticket {
                ticket_id: edge.id.clone(),
                status: edge.status,
                subject: edge.subject.clone(),
                tool: edge.tool.clone(),
                role: *role,
                selected_transcript_id: transcript_id.clone(),
                role_counts,
                all_steps,
                visible_steps,
                transcript_ids,
            })
        }
        GraphSelection::Transcript { transcript_id } => {
            let step = find_transcript_step(graph, transcript_id)?;
            Some(ResolvedSelection::Transcript {
                transcript_ids: vec![step.id.clone()],
                step: step.clone(),
            })
        }
    }
}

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
    pub direction: GraphDirection,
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
    subtree_span: f64,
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
        subtree_span: 0.0,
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
        subtree_span: 0.0,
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
        subtree_span: 0.0,
    }
}

fn compute_spans(item: &mut TreeItem, direction: GraphDirection) {
    let (own_span, sibling_gap) = match direction {
        GraphDirection::TopDown => (item.w, H_GAP),
        GraphDirection::LeftRight => (item.h, LR_SIBLING_GAP),
    };
    if item.children.is_empty() {
        item.subtree_span = own_span;
        return;
    }
    let mut sum = 0.0;
    for (idx, child) in item.children.iter_mut().enumerate() {
        compute_spans(child, direction);
        if idx > 0 {
            sum += sibling_gap;
        }
        sum += child.subtree_span;
    }
    item.subtree_span = own_span.max(sum);
}

#[allow(clippy::too_many_arguments)]
fn assign_positions(
    item: &TreeItem,
    cross_start: f64,
    depth_start: f64,
    direction: GraphDirection,
    nodes: &mut Vec<LayoutNode>,
    edges: &mut Vec<LayoutEdge>,
    max_right: &mut f64,
    max_bottom: &mut f64,
) {
    let (x, y) = match direction {
        GraphDirection::TopDown => (cross_start + (item.subtree_span - item.w) / 2.0, depth_start),
        GraphDirection::LeftRight => (depth_start, cross_start + (item.subtree_span - item.h) / 2.0),
    };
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

    let sibling_gap = match direction {
        GraphDirection::TopDown => H_GAP,
        GraphDirection::LeftRight => LR_SIBLING_GAP,
    };
    let children_total: f64 = item.children.iter().map(|c| c.subtree_span).sum::<f64>()
        + sibling_gap * (item.children.len().saturating_sub(1) as f64);
    let mut cursor = cross_start + (item.subtree_span - children_total) / 2.0;

    for child in &item.children {
        match direction {
            GraphDirection::TopDown => {
                let child_y = y + item.h + V_GAP;
                let child_x = cursor + (child.subtree_span - child.w) / 2.0;
                edges.push(LayoutEdge {
                    x1: x + item.w / 2.0,
                    y1: y + item.h,
                    x2: child_x + child.w / 2.0,
                    y2: child_y,
                    style: child.incoming_edge,
                });
                assign_positions(
                    child, cursor, child_y, direction, nodes, edges, max_right, max_bottom,
                );
            }
            GraphDirection::LeftRight => {
                let child_x = x + item.w + LR_DEPTH_GAP;
                let child_y = cursor + (child.subtree_span - child.h) / 2.0;
                edges.push(LayoutEdge {
                    x1: x + item.w,
                    y1: y + item.h / 2.0,
                    x2: child_x,
                    y2: child_y + child.h / 2.0,
                    style: child.incoming_edge,
                });
                assign_positions(
                    child, cursor, child_x, direction, nodes, edges, max_right, max_bottom,
                );
            }
        }
        cursor += child.subtree_span + sibling_gap;
    }
}

/// Pure-Rust tidy tree layout supporting top-down and left-to-right orientation.
pub fn layout_activity_graph_directed(
    graph: &MikadoActivityGraph,
    direction: GraphDirection,
) -> GraphLayout {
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
        compute_spans(root, direction);
        assign_positions(
            root,
            cursor,
            PAD,
            direction,
            &mut nodes,
            &mut edges,
            &mut max_right,
            &mut max_bottom,
        );
        cursor += root.subtree_span;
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
        direction,
        width: (max_right + PAD).max(260.0),
        height: (max_bottom + PAD).max(120.0),
        nodes,
        edges,
        node_count,
        ticket_count,
        goal_count: graph.goals.len(),
    }
}

/// Pure-Rust top-down tidy tree layout matching `d3-hierarchy` coordinate placement.
#[cfg_attr(not(test), allow(dead_code))]
pub fn layout_activity_graph(graph: &MikadoActivityGraph) -> GraphLayout {
    layout_activity_graph_directed(graph, GraphDirection::TopDown)
}

fn bezier_path(e: &LayoutEdge, direction: GraphDirection) -> String {
    match direction {
        GraphDirection::TopDown => {
            let mid_y = (e.y1 + e.y2) / 2.0;
            format!(
                "M {:.1} {:.1} C {:.1} {:.1}, {:.1} {:.1}, {:.1} {:.1}",
                e.x1, e.y1, e.x1, mid_y, e.x2, mid_y, e.x2, e.y2
            )
        }
        GraphDirection::LeftRight => {
            let mid_x = (e.x1 + e.x2) / 2.0;
            format!(
                "M {:.1} {:.1} C {:.1} {:.1}, {:.1} {:.1}, {:.1} {:.1}",
                e.x1, e.y1, mid_x, e.y1, mid_x, e.y2, e.x2, e.y2
            )
        }
    }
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

pub fn ticket_status_label(status: TicketStatus) -> &'static str {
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
        TicketStatus::RevertRequested | TicketStatus::Reverted => {
            "mgraph-node-ticket mgraph-ticket-reverted"
        }
        TicketStatus::Open | TicketStatus::GateFailed | TicketStatus::AwaitingVerification => {
            "mgraph-node-ticket mgraph-ticket-active"
        }
    }
}

pub fn step_icon(status: ActivityStepStatus) -> &'static str {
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

#[cfg(target_arch = "wasm32")]
pub(crate) fn div_client_rect(el: &leptos::web_sys::HtmlDivElement) -> Option<(f64, f64, f64)> {
    use leptos::wasm_bindgen::{JsCast, JsValue};
    use leptos::web_sys::js_sys::{Function, Reflect};
    let f = Reflect::get(el, &JsValue::from_str("getBoundingClientRect"))
        .ok()?
        .dyn_into::<Function>()
        .ok()?;
    let rect = f.call0(el).ok()?;
    let left = Reflect::get(&rect, &JsValue::from_str("left"))
        .ok()?
        .as_f64()?;
    let top = Reflect::get(&rect, &JsValue::from_str("top"))
        .ok()?
        .as_f64()?;
    let width = Reflect::get(&rect, &JsValue::from_str("width"))
        .ok()?
        .as_f64()?;
    Some((left, top, width))
}

#[derive(Clone, Copy)]
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
struct PanDrag {
    start_x: f64,
    start_y: f64,
    origin_pan_x: f64,
    origin_pan_y: f64,
    moved: bool,
}

#[component]
pub fn MikadoGraphSvg(
    graph: Memo<Option<MikadoActivityGraph>>,
    live_phase: Memo<Option<String>>,
    title: Memo<String>,
    selection: RwSignal<Option<GraphSelection>>,
    is_main: Signal<bool>,
    on_toggle_main: Callback<()>,
    show_detail_card: Signal<bool>,
    on_inspect_logs: Callback<()>,
) -> impl IntoView {
    let direction = RwSignal::new(GraphDirection::TopDown);
    let zoom = RwSignal::new(1.0_f64);
    let pan_x = RwSignal::new(0.0_f64);
    let pan_y = RwSignal::new(0.0_f64);
    let pan_drag = RwSignal::new(None::<PanDrag>);
    let suppress_click = RwSignal::new(false);
    let fullscreen = RwSignal::new(false);
    let canvas_ref = NodeRef::<Div>::new();

    let layout_memo = Memo::new(move |_| {
        let dir = direction.get();
        graph.with(|g| g.as_ref().map(|x| layout_activity_graph_directed(x, dir)))
    });

    Effect::new(move |_| {
        let _ = title.get();
        let _ = direction.get();
        pan_x.set(0.0);
        pan_y.set(0.0);
    });

    #[cfg(target_arch = "wasm32")]
    {
        let esc_handle = window_event_listener(leptos::ev::keydown, move |ev| {
            if ev.key() == "Escape" && fullscreen.get_untracked() {
                fullscreen.set(false);
            }
        });
        let move_handle = window_event_listener(leptos::ev::mousemove, move |ev| {
            let Some(mut drag) = pan_drag.get_untracked() else {
                return;
            };
            let dx = ev.client_x() as f64 - drag.start_x;
            let dy = ev.client_y() as f64 - drag.start_y;
            if !drag.moved && (dx * dx + dy * dy).sqrt() > 4.0 {
                drag.moved = true;
                pan_drag.set(Some(drag));
            }
            if drag.moved {
                pan_x.set(drag.origin_pan_x + dx);
                pan_y.set(drag.origin_pan_y + dy);
            }
        });
        let up_handle = window_event_listener(leptos::ev::mouseup, move |_| {
            if let Some(drag) = pan_drag.get_untracked() {
                pan_drag.set(None);
                if drag.moved {
                    suppress_click.set(true);
                }
            }
        });
        on_cleanup(move || {
            esc_handle.remove();
            move_handle.remove();
            up_handle.remove();
        });
    }

    let on_canvas_mousedown = move |ev: leptos::ev::MouseEvent| {
        if ev.button() != 0 {
            return;
        }
        ev.prevent_default();
        suppress_click.set(false);
        pan_drag.set(Some(PanDrag {
            start_x: ev.client_x() as f64,
            start_y: ev.client_y() as f64,
            origin_pan_x: pan_x.get_untracked(),
            origin_pan_y: pan_y.get_untracked(),
            moved: false,
        }));
    };

    let on_canvas_click = move |_| {
        if suppress_click.get_untracked() {
            suppress_click.set(false);
        }
    };

    let on_canvas_wheel = move |ev: leptos::ev::WheelEvent| {
        #[cfg(target_arch = "wasm32")]
        {
            ev.prevent_default();
            let Some(el) = canvas_ref.try_get_untracked().flatten() else {
                return;
            };
            let Some((left, top, _)) = div_client_rect(&el) else {
                return;
            };
            let cx = ev.client_x() as f64 - left;
            let cy = ev.client_y() as f64 - top;
            let old_z = zoom.get_untracked();
            let factor = if ev.delta_y() < 0.0 { 1.12 } else { 1.0 / 1.12 };
            let new_z = (old_z * factor).clamp(0.25, 3.0);
            if (new_z - old_z).abs() > 1e-6 {
                let px = pan_x.get_untracked();
                let py = pan_y.get_untracked();
                let world_x = (cx - px) / old_z;
                let world_y = (cy - py) / old_z;
                zoom.set(new_z);
                pan_x.set(cx - world_x * new_z);
                pan_y.set(cy - world_y * new_z);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = ev;
    };

    let on_fit = move |_| {
        #[cfg(target_arch = "wasm32")]
        {
            let Some(el) = canvas_ref.try_get_untracked().flatten() else {
                return;
            };
            let Some((lw, lh)) = layout_memo.with_untracked(|l| l.as_ref().map(|x| (x.width, x.height)))
            else {
                return;
            };
            let cw = el.client_width() as f64;
            let ch = el.client_height() as f64;
            if cw <= 0.0 || ch <= 0.0 || lw <= 0.0 || lh <= 0.0 {
                return;
            }
            let z = ((cw - 24.0) / lw).min((ch - 24.0) / lh).clamp(0.25, 1.5);
            zoom.set(z);
            pan_x.set((cw - lw * z) / 2.0);
            pan_y.set((ch - lh * z) / 2.0);
        }
    };

    let on_reset_zoom = move |_| {
        zoom.set(1.0);
        pan_x.set(0.0);
        pan_y.set(0.0);
    };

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
                    <div class="mgraph-dir-tabs" role="group" aria-label="Graph layout direction">
                        <button
                            type="button"
                            class=move || {
                                if direction.get() == GraphDirection::TopDown {
                                    "mgraph-dir-btn active"
                                } else {
                                    "mgraph-dir-btn"
                                }
                            }
                            title="Top-down tree"
                            on:click=move |_| direction.set(GraphDirection::TopDown)
                        >
                            "↓ TD"
                        </button>
                        <button
                            type="button"
                            class=move || {
                                if direction.get() == GraphDirection::LeftRight {
                                    "mgraph-dir-btn active"
                                } else {
                                    "mgraph-dir-btn"
                                }
                            }
                            title="Left-to-right tree"
                            on:click=move |_| direction.set(GraphDirection::LeftRight)
                        >
                            "→ LR"
                        </button>
                    </div>
                    <button
                        type="button"
                        class="nav-btn mgraph-zoom-btn"
                        title="Zoom out"
                        on:click=move |_| zoom.set((zoom.get_untracked() - 0.15).clamp(0.25, 3.0))
                    >
                        "-"
                    </button>
                    <button
                        type="button"
                        class="nav-btn mgraph-zoom-btn"
                        title="Reset zoom and pan"
                        on:click=on_reset_zoom
                    >
                        {move || format!("{}%", (zoom.get() * 100.0).round() as u32)}
                    </button>
                    <button
                        type="button"
                        class="nav-btn mgraph-zoom-btn"
                        title="Zoom in"
                        on:click=move |_| zoom.set((zoom.get_untracked() + 0.15).clamp(0.25, 3.0))
                    >
                        "+"
                    </button>
                    <button
                        type="button"
                        class="nav-btn mgraph-zoom-btn"
                        title="Fit graph to view"
                        on:click=on_fit
                    >
                        "Fit"
                    </button>
                    <button
                        type="button"
                        class=move || {
                            if is_main.get() {
                                "nav-btn mgraph-zoom-btn mgraph-fs-btn active"
                            } else {
                                "nav-btn mgraph-zoom-btn mgraph-fs-btn"
                            }
                        }
                        title=move || {
                            if is_main.get() {
                                "Return to Challenges overview"
                            } else {
                                "Promote graph to main content"
                            }
                        }
                        on:click=move |_| on_toggle_main.run(())
                    >
                        "Main"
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
                        {move || if fullscreen.get() { "Exit FS" } else { "Fullscreen" }}
                    </button>
                </div>
            </div>

            <div
                class=move || {
                    if pan_drag.with(|d| d.is_some_and(|x| x.moved)) {
                        "mgraph-canvas panning"
                    } else {
                        "mgraph-canvas"
                    }
                }
                node_ref=canvas_ref
                style=move || format!("background-position: {:.1}px {:.1}px;", pan_x.get(), pan_y.get())
                on:mousedown=on_canvas_mousedown
                on:click=on_canvas_click
                on:wheel=on_canvas_wheel
            >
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
                        let dir = layout.direction;
                        let vb = format!("0 0 {:.1} {:.1}", layout.width, layout.height);
                        let svg_w = format!("{:.1}", layout.width);
                        let svg_h = format!("{:.1}", layout.height);
                        let edges = layout.edges;
                        let nodes = layout.nodes;
                        view! {
                            <div
                                class="mgraph-stage"
                                style=move || {
                                    format!(
                                        "transform: translate({:.1}px, {:.1}px) scale({:.4}); transform-origin: 0 0;",
                                        pan_x.get(),
                                        pan_y.get(),
                                        zoom.get()
                                    )
                                }
                            >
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
                                            let d = bezier_path(&e, dir);
                                            let cls = e.style.css_class();
                                            let marker = e.style.marker_url();
                                            view! {
                                                <path d=d class=cls marker-end=marker fill="none" />
                                            }
                                        }).collect_view()}
                                    </g>

                                    <g class="mgraph-nodes">
                                        {nodes.into_iter().map(|n| {
                                            let transform = format!("translate({:.1}, {:.1})", n.x, n.y);
                                            match n.kind {
                                                LayoutNodeKind::Mikado {
                                                    is_goal,
                                                    completed,
                                                    status_label,
                                                    description,
                                                    node_id,
                                                } => {
                                                    let nid_sel = node_id.clone();
                                                    let nid_click = node_id;
                                                    let is_selected = move || {
                                                        selection.with(|s| {
                                                            matches!(
                                                                s,
                                                                Some(GraphSelection::MikadoNode { node_id, .. })
                                                                    if node_id == &nid_sel
                                                            )
                                                        })
                                                    };
                                                    let on_click = move |ev: leptos::ev::MouseEvent| {
                                                        ev.stop_propagation();
                                                        if suppress_click.get_untracked() {
                                                            suppress_click.set(false);
                                                            return;
                                                        }
                                                        let deselect = selection.with_untracked(|s| {
                                                            matches!(
                                                                s,
                                                                Some(GraphSelection::MikadoNode { node_id, role: None })
                                                                    if node_id == &nid_click
                                                            )
                                                        });
                                                        if deselect {
                                                            selection.set(None);
                                                        } else {
                                                            selection.set(Some(GraphSelection::MikadoNode {
                                                                node_id: nid_click.clone(),
                                                                role: None,
                                                            }));
                                                        }
                                                    };
                                                    let base_cls = if is_goal {
                                                        if completed {
                                                            "mgraph-node-mikado mgraph-goal mgraph-done"
                                                        } else {
                                                            "mgraph-node-mikado mgraph-goal"
                                                        }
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
                                                    ticket_id,
                                                } => {
                                                    let tid_sel = ticket_id.clone();
                                                    let tid_click = ticket_id.clone();
                                                    let is_selected = move || {
                                                        selection.with(|s| {
                                                            matches!(
                                                                s,
                                                                Some(GraphSelection::Ticket { ticket_id, .. })
                                                                    if ticket_id == &tid_sel
                                                            )
                                                        })
                                                    };
                                                    let on_click = move |ev: leptos::ev::MouseEvent| {
                                                        ev.stop_propagation();
                                                        if suppress_click.get_untracked() {
                                                            suppress_click.set(false);
                                                            return;
                                                        }
                                                        let deselect = selection.with_untracked(|s| {
                                                            matches!(
                                                                s,
                                                                Some(GraphSelection::Ticket {
                                                                    ticket_id,
                                                                    role: None,
                                                                    transcript_id: None,
                                                                }) if ticket_id == &tid_click
                                                            )
                                                        });
                                                        if deselect {
                                                            selection.set(None);
                                                        } else {
                                                            selection.set(Some(GraphSelection::Ticket {
                                                                ticket_id: tid_click.clone(),
                                                                role: None,
                                                                transcript_id: None,
                                                            }));
                                                        }
                                                    };
                                                    let cls = ticket_css_class(status);
                                                    let header = match &tool {
                                                        Some(t) => format!("{} [ticket] {t}", ticket_icon(status)),
                                                        None => format!("{} [ticket] {}", ticket_icon(status), ticket_status_label(status)),
                                                    };
                                                    let subj = truncate_chars(&subject, 29);
                                                    let indexed_steps = index_ticket_steps(&transcripts);
                                                    let dot_views = indexed_steps
                                                        .into_iter()
                                                        .take(15)
                                                        .enumerate()
                                                        .map(|(idx, s)| {
                                                            let cx = 14.0 + (idx as f64) * 12.0;
                                                            let tid_dot_sel = ticket_id.clone();
                                                            let tid_dot_click = ticket_id.clone();
                                                            let step_id_sel = s.step.id.clone();
                                                            let step_id_click = s.step.id.clone();
                                                            let step_role = s.step.role;
                                                            let base_dot_cls = step_dot_class(s.step.status);
                                                            let tip = format!(
                                                                "{} #{} · {} ({} msgs)",
                                                                role_display_name(s.step.role),
                                                                s.role_rep,
                                                                s.step.phase,
                                                                s.step.message_count
                                                            );
                                                            let dot_selected = move || {
                                                                selection.with(|sel| {
                                                                    matches!(
                                                                        sel,
                                                                        Some(GraphSelection::Ticket {
                                                                            ticket_id,
                                                                            transcript_id: Some(tr_id),
                                                                            ..
                                                                        }) if ticket_id == &tid_dot_sel
                                                                            && tr_id == &step_id_sel
                                                                    )
                                                                })
                                                            };
                                                            view! {
                                                                <circle
                                                                    cx=cx
                                                                    cy="49"
                                                                    r="4"
                                                                    class=move || {
                                                                        if dot_selected() {
                                                                            format!("{base_dot_cls} mgraph-dot-selected")
                                                                        } else {
                                                                            base_dot_cls.to_owned()
                                                                        }
                                                                    }
                                                                    on:click=move |ev: leptos::ev::MouseEvent| {
                                                                        ev.stop_propagation();
                                                                        if suppress_click.get_untracked() {
                                                                            suppress_click.set(false);
                                                                            return;
                                                                        }
                                                                        selection.set(Some(GraphSelection::Ticket {
                                                                            ticket_id: tid_dot_click.clone(),
                                                                            role: Some(step_role),
                                                                            transcript_id: Some(step_id_click.clone()),
                                                                        }));
                                                                    }
                                                                >
                                                                    <title>{tip}</title>
                                                                </circle>
                                                            }
                                                        })
                                                        .collect_view();
                                                    view! {
                                                        <g
                                                            class=move || if is_selected() { "mgraph-group selected" } else { "mgraph-group" }
                                                            transform=transform
                                                            on:click=on_click
                                                        >
                                                            <title>{subject.clone()}</title>
                                                            <rect width=n.w height=n.h rx="10" ry="10" class=cls />
                                                            <text x="12" y="18" class="mgraph-node-meta">{header}</text>
                                                            <text x="12" y="34" class="mgraph-node-text">{subj}</text>
                                                            {dot_views}
                                                        </g>
                                                    }.into_any()
                                                }
                                                LayoutNodeKind::Transcript { step } => {
                                                    let tr_sel = step.id.clone();
                                                    let tr_click = step.id.clone();
                                                    let is_selected = move || {
                                                        selection.with(|s| {
                                                            matches!(
                                                                s,
                                                                Some(GraphSelection::Transcript { transcript_id })
                                                                    if transcript_id == &tr_sel
                                                            )
                                                        })
                                                    };
                                                    let on_click = move |ev: leptos::ev::MouseEvent| {
                                                        ev.stop_propagation();
                                                        if suppress_click.get_untracked() {
                                                            suppress_click.set(false);
                                                            return;
                                                        }
                                                        let deselect = selection.with_untracked(|s| {
                                                            matches!(
                                                                s,
                                                                Some(GraphSelection::Transcript { transcript_id })
                                                                    if transcript_id == &tr_click
                                                            )
                                                        });
                                                        if deselect {
                                                            selection.set(None);
                                                        } else {
                                                            selection.set(Some(GraphSelection::Transcript {
                                                                transcript_id: tr_click.clone(),
                                                            }));
                                                        }
                                                    };
                                                    let txt = truncate_chars(&format!("{} {}", step_icon(step.status), step.label), 26);
                                                    view! {
                                                        <g
                                                            class=move || if is_selected() { "mgraph-group selected" } else { "mgraph-group" }
                                                            transform=transform
                                                            on:click=on_click
                                                        >
                                                            <title>{step.label.clone()}</title>
                                                            <rect width=n.w height=n.h rx="6" ry="6" class="mgraph-node-tr" />
                                                            <text x="10" y="21" class="mgraph-node-meta">{txt}</text>
                                                        </g>
                                                    }.into_any()
                                                }
                                            }
                                        }).collect_view()}
                                    </g>
                                </svg>
                            </div>
                        }.into_any()
                    }
                }}
            </div>

            {move || {
                if !show_detail_card.get() && !fullscreen.get() {
                    return None;
                }
                let sel = selection.get()?;
                let resolved = graph.with(|g| g.as_ref().and_then(|x| resolve_selection(x, &sel)))?;
                Some(view! {
                    <div class="mgraph-detail">
                        <div class="mgraph-detail-head">
                            {match &resolved {
                                ResolvedSelection::MikadoNode { is_goal, status_label, node_id, .. } => {
                                    let kind = if *is_goal { "Mikado Goal" } else { "Prerequisite" };
                                    view! {
                                        <span class="eval-mono">{format!("{kind} · {status_label} · {node_id}")}</span>
                                    }.into_any()
                                }
                                ResolvedSelection::Ticket { status, tool, ticket_id, .. } => {
                                    let t = tool.as_deref().unwrap_or("none");
                                    view! {
                                        <span class="eval-mono">{format!("ticket · {} · tool={t} · {ticket_id}", ticket_status_label(*status))}</span>
                                    }.into_any()
                                }
                                ResolvedSelection::Transcript { step, .. } => {
                                    view! {
                                        <span class="eval-mono">{format!("Transcript · {}", step.id)}</span>
                                    }.into_any()
                                }
                            }}
                            <div class="mgraph-detail-actions">
                                <button
                                    type="button"
                                    class="nav-btn mgraph-zoom-btn"
                                    on:click=move |_| {
                                        fullscreen.set(false);
                                        on_inspect_logs.run(());
                                    }
                                >
                                    "Inspect logs"
                                </button>
                                <button
                                    type="button"
                                    class="nav-btn mgraph-zoom-btn"
                                    on:click=move |_| selection.set(None)
                                >
                                    "×"
                                </button>
                            </div>
                        </div>
                        {match resolved {
                            ResolvedSelection::MikadoNode { description, steps, .. } => view! {
                                <div class="mgraph-detail-text">{description}</div>
                                {(!steps.is_empty()).then(|| view! {
                                    <div class="mgraph-detail-steps">
                                        {steps.into_iter().map(|s| {
                                            let tid = s.ticket_id.clone();
                                            let step_id = s.step.id.clone();
                                            let step_role = s.step.role;
                                            let label = format!(
                                                "{} {} #{} · {}",
                                                step_icon(s.step.status),
                                                role_short_name(s.step.role),
                                                s.role_rep,
                                                s.step.phase
                                            );
                                            view! {
                                                <button
                                                    type="button"
                                                    class="eval-scope-pill"
                                                    on:click=move |_| {
                                                        if let Some(ref ticket_id) = tid {
                                                            selection.set(Some(GraphSelection::Ticket {
                                                                ticket_id: ticket_id.clone(),
                                                                role: Some(step_role),
                                                                transcript_id: Some(step_id.clone()),
                                                            }));
                                                        } else {
                                                            selection.set(Some(GraphSelection::Transcript {
                                                                transcript_id: step_id.clone(),
                                                            }));
                                                        }
                                                        fullscreen.set(false);
                                                        on_inspect_logs.run(());
                                                    }
                                                >
                                                    {label}
                                                </button>
                                            }
                                        }).collect_view()}
                                    </div>
                                })}
                            }.into_any(),
                            ResolvedSelection::Ticket { ticket_id, subject, all_steps, selected_transcript_id, .. } => view! {
                                <div class="mgraph-detail-text">{subject}</div>
                                {(!all_steps.is_empty()).then(|| view! {
                                    <div class="mgraph-detail-steps">
                                        {all_steps.into_iter().map(|s| {
                                            let tid = ticket_id.clone();
                                            let sid = s.step.id.clone();
                                            let srole = s.step.role;
                                            let is_active = selected_transcript_id.as_deref() == Some(sid.as_str());
                                            let label = format!(
                                                "{} {} #{} · {}",
                                                step_icon(s.step.status),
                                                role_short_name(s.step.role),
                                                s.role_rep,
                                                s.step.phase
                                            );
                                            view! {
                                                <button
                                                    type="button"
                                                    class=if is_active { "eval-scope-pill active" } else { "eval-scope-pill" }
                                                    on:click=move |_| {
                                                        selection.set(Some(GraphSelection::Ticket {
                                                            ticket_id: tid.clone(),
                                                            role: Some(srole),
                                                            transcript_id: Some(sid.clone()),
                                                        }));
                                                        fullscreen.set(false);
                                                        on_inspect_logs.run(());
                                                    }
                                                >
                                                    {label}
                                                </button>
                                            }
                                        }).collect_view()}
                                    </div>
                                })}
                            }.into_any(),
                            ResolvedSelection::Transcript { step, .. } => view! {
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
                        transcripts: vec![
                            ActivityTranscriptStep {
                                id: "tr-req-1".to_owned(),
                                status: ActivityStepStatus::Succeeded,
                                label: "Requester/plan_experiment (5 msgs)".to_owned(),
                                role: Role::Requester,
                                phase: "plan_experiment".to_owned(),
                                message_count: 5,
                            },
                            ActivityTranscriptStep {
                                id: "tr-tool-1".to_owned(),
                                status: ActivityStepStatus::Failed,
                                label: "Tool/edit_file".to_owned(),
                                role: Role::ToolExecutor,
                                phase: "tool:edit_file".to_owned(),
                                message_count: 2,
                            },
                            ActivityTranscriptStep {
                                id: "tr-req-2".to_owned(),
                                status: ActivityStepStatus::Succeeded,
                                label: "Requester/revise_gate_failure (5 msgs)".to_owned(),
                                role: Role::Requester,
                                phase: "revise_gate_failure".to_owned(),
                                message_count: 5,
                            },
                            ActivityTranscriptStep {
                                id: "tr-tool-2".to_owned(),
                                status: ActivityStepStatus::Succeeded,
                                label: "Tool/edit_file".to_owned(),
                                role: Role::ToolExecutor,
                                phase: "tool:edit_file".to_owned(),
                                message_count: 2,
                            },
                            ActivityTranscriptStep {
                                id: "tr-ver-1".to_owned(),
                                status: ActivityStepStatus::Reverted,
                                label: "Verifier/verify (6 msgs)".to_owned(),
                                role: Role::Verifier,
                                phase: "verify".to_owned(),
                                message_count: 6,
                            },
                        ],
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
                                    transcripts: vec![ActivityTranscriptStep {
                                        id: "tr-child-only".to_owned(),
                                        status: ActivityStepStatus::Succeeded,
                                        label: "Requester/plan_experiment (4 msgs)".to_owned(),
                                        role: Role::Requester,
                                        phase: "plan_experiment".to_owned(),
                                        message_count: 4,
                                    }],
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
        assert_eq!(layout.direction, GraphDirection::TopDown);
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

    #[test]
    fn layout_activity_graph_left_right_places_nodes_without_overlap_and_links_horizontally() {
        let layout = layout_activity_graph_directed(&sample_graph(), GraphDirection::LeftRight);
        assert_eq!(layout.direction, GraphDirection::LeftRight);
        assert_eq!(layout.edges.len(), 5);

        for (i, a) in layout.nodes.iter().enumerate() {
            for b in &layout.nodes[i + 1..] {
                let overlap_x = a.x < b.x + b.w && a.x + a.w > b.x;
                let overlap_y = a.y < b.y + b.h && a.y + a.h > b.y;
                assert!(
                    !(overlap_x && overlap_y),
                    "LR nodes overlap: {} and {}",
                    a.id,
                    b.id
                );
            }
        }

        let by_id = |id: &str| layout.nodes.iter().find(|n| n.id == id).unwrap();
        let goal = by_id("node:goal-1");
        let ticket1 = by_id("ticket:ticket-1");
        let child_a = by_id("node:child-a");
        assert!(ticket1.x > goal.x + goal.w);
        assert!(child_a.x > ticket1.x + ticket1.w);
        assert!(layout.edges.iter().any(|e| {
            e.style == EdgeStyle::Reverted
                && (e.x1 - (goal.x + goal.w)).abs() < 0.01
                && (e.y1 - (goal.y + goal.h / 2.0)).abs() < 0.01
                && (e.x2 - ticket1.x).abs() < 0.01
                && (e.y2 - (ticket1.y + ticket1.h / 2.0)).abs() < 0.01
        }));
    }

    #[test]
    fn resolve_selection_scopes_node_ticket_role_and_repetition() {
        let graph = sample_graph();

        let node_res = resolve_selection(
            &graph,
            &GraphSelection::MikadoNode {
                node_id: "goal-1".to_owned(),
                role: None,
            },
        )
        .unwrap();
        match node_res {
            ResolvedSelection::MikadoNode {
                transcript_ids,
                direct_tickets,
                ..
            } => {
                assert_eq!(direct_tickets.len(), 2);
                assert_eq!(
                    transcript_ids,
                    vec![
                        "tr-req-1",
                        "tr-tool-1",
                        "tr-req-2",
                        "tr-tool-2",
                        "tr-ver-1"
                    ]
                );
                assert!(!transcript_ids.contains(&"tr-child-only".to_owned()));
            }
            _ => panic!("expected MikadoNode"),
        }

        let ticket_all = resolve_selection(
            &graph,
            &GraphSelection::Ticket {
                ticket_id: "ticket-1".to_owned(),
                role: None,
                transcript_id: None,
            },
        )
        .unwrap();
        match ticket_all {
            ResolvedSelection::Ticket {
                role_counts,
                all_steps,
                transcript_ids,
                ..
            } => {
                assert_eq!(
                    role_counts,
                    vec![
                        (Role::Requester, 2),
                        (Role::ToolExecutor, 2),
                        (Role::Verifier, 1),
                    ]
                );
                assert_eq!(all_steps[0].role_rep, 1);
                assert_eq!(all_steps[2].role_rep, 2);
                assert_eq!(all_steps[3].role_rep, 2);
                assert_eq!(all_steps[4].role_rep, 1);
                assert_eq!(transcript_ids.len(), 5);
            }
            _ => panic!("expected Ticket"),
        }

        let ticket_req = resolve_selection(
            &graph,
            &GraphSelection::Ticket {
                ticket_id: "ticket-1".to_owned(),
                role: Some(Role::Requester),
                transcript_id: None,
            },
        )
        .unwrap();
        match ticket_req {
            ResolvedSelection::Ticket {
                visible_steps,
                transcript_ids,
                ..
            } => {
                assert_eq!(visible_steps.len(), 2);
                assert_eq!(transcript_ids, vec!["tr-req-1", "tr-req-2"]);
            }
            _ => panic!("expected Ticket"),
        }

        let ticket_single = resolve_selection(
            &graph,
            &GraphSelection::Ticket {
                ticket_id: "ticket-1".to_owned(),
                role: Some(Role::Requester),
                transcript_id: Some("tr-req-2".to_owned()),
            },
        )
        .unwrap();
        match ticket_single {
            ResolvedSelection::Ticket { transcript_ids, .. } => {
                assert_eq!(transcript_ids, vec!["tr-req-2"]);
            }
            _ => panic!("expected Ticket"),
        }
    }
}
