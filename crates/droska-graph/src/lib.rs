use std::collections::{HashMap, HashSet};
use std::path::Path;

use droska_protocol::{
    ConversationTranscript, MikadoAction, MikadoGetArgs, MikadoListArgs, MikadoLoopState,
    MikadoNode, MikadoNodeStatus, MikadoOutput, Role, Ticket, TicketAction, TicketListArgs,
    TicketOutput, TicketStatus, ToolBackendKind, TranscriptOutcome,
};
use droska_store::{mikado, ticket, transcript};
use droska_tools::ToolRegistry;
use droska_ui_proto::{
    ActivityMikadoNode, ActivityNodeItem, ActivityStepStatus, ActivityTicketEdge,
    ActivityTranscriptStep, MikadoActivityGraph,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivityGraphFilter {
    All,
    Mikado,
    Ticket,
    Transcript,
}

pub fn mikado_state_label(state: &MikadoLoopState) -> &'static str {
    match state {
        MikadoLoopState::Idle => "idle",
        MikadoLoopState::Planning { .. } => "planning",
        MikadoLoopState::Experimenting { .. } => "experimenting",
        MikadoLoopState::DiscoveringPrerequisites { .. } => "discovering",
        MikadoLoopState::Completed { .. } => "completed",
    }
}

fn timestamp_sort_key(ts: &str) -> (&str, &str) {
    let trimmed = ts.strip_suffix('Z').unwrap_or(ts);
    match trimmed.split_once('.') {
        Some((sec, frac)) => (sec, frac),
        None => (trimmed, ""),
    }
}

fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("(no description)")
        .to_owned()
}

fn transcript_status(
    tr: &ConversationTranscript,
    linked_ticket: Option<&Ticket>,
) -> ActivityStepStatus {
    if tr.outcome == TranscriptOutcome::Failed {
        return ActivityStepStatus::Failed;
    }
    if tr.role == Role::Verifier && tr.phase == "verify" {
        let called_revert = tr.messages.iter().rev().find_map(|m| {
            m.tool_calls.iter().rev().find_map(|tc| match tc.name.as_str() {
                "revert" => Some(true),
                "keep" => Some(false),
                _ => None,
            })
        });
        let ticket_reverted = linked_ticket.is_some_and(|t| {
            matches!(
                t.status,
                TicketStatus::RevertRequested | TicketStatus::Reverted
            )
        });
        if called_revert == Some(true) || ticket_reverted {
            return ActivityStepStatus::Reverted;
        }
    }
    ActivityStepStatus::Succeeded
}

pub fn build_transcript_step(
    tr: &ConversationTranscript,
    linked_ticket: Option<&Ticket>,
    tool_registry: Option<&ToolRegistry>,
) -> ActivityTranscriptStep {
    let status = transcript_status(tr, linked_ticket);
    let label = if tr.role == Role::ToolExecutor {
        if let Some(name) = tr.phase.strip_prefix("tool:") {
            format!("Tool/{name}")
        } else if let Some(name) = tr
            .phase
            .strip_prefix("single_shot_wizard:")
            .or_else(|| tr.phase.strip_prefix("multi_shot_wizard:"))
        {
            format!("Wizard/{name}")
        } else if tr.phase == "execute_ticket_tool" {
            let tool_name = linked_ticket
                .and_then(|t| t.tool_call.as_ref())
                .map(|tc| tc.tool.as_str())
                .or_else(|| tr.messages.iter().rev().find_map(|m| m.tool_name.as_deref()));
            if let Some(name) = tool_name {
                let prefix = match tool_registry
                    .and_then(|r| r.descriptor(name))
                    .map(|d| d.backend)
                {
                    Some(
                        ToolBackendKind::SingleShotWizard | ToolBackendKind::MultiShotWizard,
                    ) => "Wizard",
                    _ => "Tool",
                };
                format!("{prefix}/{name}")
            } else {
                format!("Tool/{}", tr.phase)
            }
        } else {
            format!("{:?}/{} ({} msgs)", tr.role, tr.phase, tr.messages.len())
        }
    } else {
        format!("{:?}/{} ({} msgs)", tr.role, tr.phase, tr.messages.len())
    };

    ActivityTranscriptStep {
        id: tr.id.clone(),
        status,
        label,
        role: tr.role,
        phase: tr.phase.clone(),
        message_count: tr.messages.len(),
    }
}

struct GraphBuildCtx<'a> {
    goal_id: &'a str,
    node_by_id: &'a HashMap<&'a str, &'a MikadoNode>,
    ticket_by_id: &'a HashMap<&'a str, &'a Ticket>,
    tool_registry: Option<&'a ToolRegistry>,
    all_transcripts: &'a [ConversationTranscript],
    seen_sims: &'a mut HashSet<String>,
    seen_transcripts: &'a mut HashSet<String>,
}

fn build_child_node(ctx: &mut GraphBuildCtx<'_>, node_id: &str) -> ActivityMikadoNode {
    let node = ctx.node_by_id[node_id];
    ActivityMikadoNode {
        id: node.id.clone(),
        is_goal: false,
        status: node.status,
        loop_state_label: None,
        completed: node.status == MikadoNodeStatus::Done,
        description: first_line(&node.description),
        items: build_node_items(ctx, node_id),
    }
}

fn build_node_items(ctx: &mut GraphBuildCtx<'_>, node_id: &str) -> Vec<ActivityNodeItem> {
    let node = ctx.node_by_id[node_id];
    let mut children_by_sim: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut direct_children: Vec<&str> = Vec::new();
    for child_id in &node.children {
        let child = ctx.node_by_id[child_id.as_str()];
        if let Some(sid) = child.discovered_by_ticket.as_deref()
            && node.tickets.iter().any(|s| s == sid)
        {
            children_by_sim
                .entry(sid)
                .or_default()
                .push(child_id.as_str());
        } else {
            direct_children.push(child_id.as_str());
        }
    }

    enum RawItem<'a> {
        Ticket(&'a str),
        NodeTranscript(&'a ConversationTranscript),
        DirectChild(&'a str),
    }

    type SortKey<'a> = ((&'a str, &'a str), usize, usize);
    let mut raw_items: Vec<(SortKey<'_>, RawItem<'_>)> = Vec::new();
    for (idx, sid) in node.tickets.iter().enumerate() {
        let ts = ctx
            .ticket_by_id
            .get(sid.as_str())
            .map(|t| timestamp_sort_key(&t.created_at))
            .unwrap_or(("", ""));
        raw_items.push(((ts, 0, idx), RawItem::Ticket(sid.as_str())));
    }
    for (idx, tr) in ctx.all_transcripts.iter().enumerate() {
        if tr.ticket_id.is_none()
            && !ctx.seen_transcripts.contains(&tr.id)
            && tr.mikado_goal_id.as_deref() == Some(ctx.goal_id)
            && tr.mikado_node_id.as_deref() == Some(node.id.as_str())
        {
            raw_items.push((
                (timestamp_sort_key(&tr.started_at), 1, idx),
                RawItem::NodeTranscript(tr),
            ));
        }
    }
    for (idx, child_id) in direct_children.into_iter().enumerate() {
        let child = ctx.node_by_id[child_id];
        raw_items.push((
            (timestamp_sort_key(&child.created_at), 2, idx),
            RawItem::DirectChild(child_id),
        ));
    }
    raw_items.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = Vec::with_capacity(raw_items.len());
    for (_, item) in raw_items {
        match item {
            RawItem::Ticket(sid) => {
                ctx.seen_sims.insert(sid.to_owned());
                let linked_ticket = ctx.ticket_by_id.get(sid).copied();
                let mut transcripts = Vec::new();
                for tr in ctx
                    .all_transcripts
                    .iter()
                    .filter(|tr| tr.ticket_id.as_deref() == Some(sid))
                {
                    ctx.seen_transcripts.insert(tr.id.clone());
                    transcripts.push(build_transcript_step(tr, linked_ticket, ctx.tool_registry));
                }
                let discovered_ids: Vec<&str> =
                    children_by_sim.get(sid).cloned().unwrap_or_default();
                let discovered_nodes = discovered_ids
                    .into_iter()
                    .map(|cid| build_child_node(ctx, cid))
                    .collect();
                let Some(t) = linked_ticket else {
                    continue;
                };
                out.push(ActivityNodeItem::Ticket(ActivityTicketEdge {
                    id: t.id.clone(),
                    status: t.status,
                    subject: t.subject.clone(),
                    tool: t.tool_call.as_ref().map(|tc| tc.tool.clone()),
                    transcripts,
                    discovered_nodes,
                }));
            }
            RawItem::NodeTranscript(tr) => {
                ctx.seen_transcripts.insert(tr.id.clone());
                out.push(ActivityNodeItem::Transcript(build_transcript_step(
                    tr,
                    None,
                    ctx.tool_registry,
                )));
            }
            RawItem::DirectChild(child_id) => {
                out.push(ActivityNodeItem::ChildNode(build_child_node(ctx, child_id)));
            }
        }
    }
    out
}

/// Build the structured Mikado + ticket + transcript activity graph for `root_path`.
pub fn build_activity_graph(
    root_path: &Path,
    filter: ActivityGraphFilter,
    goal_filter: Option<&str>,
    limit: Option<usize>,
) -> MikadoActivityGraph {
    let root_str = root_path.to_string_lossy().into_owned();
    let mut graph_out = MikadoActivityGraph::default();
    let mut emitted = 0usize;
    let mut seen_sims = HashSet::new();
    let mut seen_transcripts = HashSet::new();

    let all_tickets = ticket::dispatch(
        Role::Human,
        &TicketAction::List(TicketListArgs {
            root: root_str.clone(),
            status: None,
            actor: None,
            subject: None,
            query: None,
        }),
    )
    .ok()
    .and_then(|o| match o {
        TicketOutput::List(l) => Some(l.tickets),
        _ => None,
    })
    .unwrap_or_default();
    let ticket_by_id: HashMap<&str, &Ticket> =
        all_tickets.iter().map(|t| (t.id.as_str(), t)).collect();
    let tool_registry = ToolRegistry::with_builtin_tools_for_repo(root_path, None).ok();

    let mut all_transcripts = transcript::list_transcripts(root_path).unwrap_or_default();
    all_transcripts.sort_by(|a, b| {
        (timestamp_sort_key(&a.started_at), a.id.as_str())
            .cmp(&(timestamp_sort_key(&b.started_at), b.id.as_str()))
    });

    if matches!(filter, ActivityGraphFilter::All | ActivityGraphFilter::Mikado)
        && let Ok(MikadoOutput::List(list)) = mikado::dispatch(
            Role::Human,
            &MikadoAction::List(MikadoListArgs {
                root: root_str.clone(),
            }),
        )
    {
        for g_sum in list.goals {
            if let Some(gf) = goal_filter
                && g_sum.goal_id != gf
            {
                continue;
            }
            if let Some(max) = limit
                && emitted >= max
            {
                return graph_out;
            }
            let Ok(MikadoOutput::Get(graph)) = mikado::dispatch(
                Role::Human,
                &MikadoAction::Get(MikadoGetArgs {
                    root: root_str.clone(),
                    goal_id: g_sum.goal_id.clone(),
                }),
            ) else {
                continue;
            };
            let node_by_id: HashMap<&str, &MikadoNode> =
                graph.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
            let root_node = node_by_id[graph.goal_id.as_str()];
            let mut ctx = GraphBuildCtx {
                goal_id: &graph.goal_id,
                node_by_id: &node_by_id,
                ticket_by_id: &ticket_by_id,
                tool_registry: tool_registry.as_ref(),
                all_transcripts: &all_transcripts,
                seen_sims: &mut seen_sims,
                seen_transcripts: &mut seen_transcripts,
            };
            let items = build_node_items(&mut ctx, &graph.goal_id);
            graph_out.goals.push(ActivityMikadoNode {
                id: graph.goal_id.clone(),
                is_goal: true,
                status: root_node.status,
                loop_state_label: Some(mikado_state_label(&graph.loop_state).to_owned()),
                completed: matches!(graph.loop_state, MikadoLoopState::Completed { .. }),
                description: first_line(&g_sum.description),
                items,
            });
            emitted += 1;
        }
    }

    if matches!(filter, ActivityGraphFilter::All | ActivityGraphFilter::Ticket)
        && goal_filter.is_none()
    {
        let mut sims_sorted = all_tickets.clone();
        sims_sorted.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        for t in sims_sorted {
            if seen_sims.contains(&t.id) {
                continue;
            }
            if let Some(max) = limit
                && emitted >= max
            {
                return graph_out;
            }
            let matching_trs: Vec<&ConversationTranscript> = all_transcripts
                .iter()
                .filter(|tr| {
                    !seen_transcripts.contains(&tr.id)
                        && tr.ticket_id.as_deref() == Some(t.id.as_str())
                })
                .collect();
            let mut transcripts = Vec::with_capacity(matching_trs.len());
            for tr in matching_trs {
                seen_transcripts.insert(tr.id.clone());
                transcripts.push(build_transcript_step(
                    tr,
                    Some(&t),
                    tool_registry.as_ref(),
                ));
            }
            graph_out.orphan_tickets.push(ActivityTicketEdge {
                id: t.id.clone(),
                status: t.status,
                subject: t.subject.clone(),
                tool: t.tool_call.as_ref().map(|tc| tc.tool.clone()),
                transcripts,
                discovered_nodes: Vec::new(),
            });
            emitted += 1;
        }
    }

    if matches!(
        filter,
        ActivityGraphFilter::All | ActivityGraphFilter::Transcript
    ) {
        for tr in &all_transcripts {
            if seen_transcripts.contains(&tr.id) {
                continue;
            }
            if let Some(gf) = goal_filter
                && tr.mikado_goal_id.as_deref() != Some(gf)
            {
                continue;
            }
            if let Some(max) = limit
                && emitted >= max
            {
                return graph_out;
            }
            let linked_ticket = tr
                .ticket_id
                .as_deref()
                .and_then(|sid| ticket_by_id.get(sid).copied());
            graph_out.orphan_transcripts.push(build_transcript_step(
                tr,
                linked_ticket,
                tool_registry.as_ref(),
            ));
            emitted += 1;
        }
    }

    graph_out
}
