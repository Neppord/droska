use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use droska_protocol::{
    MikadoAction, MikadoAddPrerequisitesArgs, MikadoCreateGoalArgs, MikadoGetArgs,
    MikadoGoalGraph, MikadoGoalSummary, MikadoListArgs, MikadoListOutput, MikadoLoopState,
    MikadoNode, MikadoNodeStatus, MikadoOutput, MikadoSelectNodeArgs, MikadoStartExperimentArgs,
    MikadoStartExperimentOutput, Role, TicketGetArgs, TicketListArgs, TicketOpenArgs, TicketStatus, ToolError,
    ToolErrorCode,
};
use serde::{Deserialize, Serialize};

use crate::frontmatter::{
    generate_timestamp_hex_id, serialize_yaml_frontmatter, split_frontmatter, validate_slug_id,
};
use crate::ticket::{now_utc, require_non_blank, resolve_repo_root, trim_section_lines, write_rendered_atomic};
use crate::{map_io_error, ticket, ticket_git};

const MIKADO_DIR_NAME: &str = ".droska/mikado";
const HEADING_DESCRIPTION: &str = "## Description";
const MAX_ID_ATTEMPTS: usize = 8;

/// Result returned when reconciling an active Mikado experiment against its ticket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MikadoSyncOutcome {
    pub goal_id: String,
    pub node_id: String,
    pub ticket_id: String,
    pub loop_state: MikadoLoopState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MikadoFrontmatter {
    id: String,
    goal_id: String,
    #[serde(default)]
    parent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    discovered_by_ticket: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    order: Option<u32>,
    status: MikadoNodeStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    active_ticket: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_reverted_ticket: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tickets: Vec<String>,
    created_at: String,
    updated_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    completed_at: Option<String>,
}

#[derive(Debug, Clone)]
struct StoredNode {
    file_path: PathBuf,
    frontmatter: MikadoFrontmatter,
    description: String,
}

fn commit_summary(description: &str) -> &str {
    description
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("")
}

impl StoredNode {
    fn to_mikado_node(
        &self,
        children_map: &HashMap<String, Vec<String>>,
        status_map: &HashMap<String, MikadoNodeStatus>,
    ) -> MikadoNode {
        let children = children_map
            .get(&self.frontmatter.id)
            .cloned()
            .unwrap_or_default();
        let is_ready_leaf = self.frontmatter.status != MikadoNodeStatus::Done
            && children
                .iter()
                .all(|cid| status_map.get(cid) == Some(&MikadoNodeStatus::Done));
        MikadoNode {
            id: self.frontmatter.id.clone(),
            goal_id: self.frontmatter.goal_id.clone(),
            parent_id: self.frontmatter.parent_id.clone(),
            discovered_by_ticket: self.frontmatter.discovered_by_ticket.clone(),
            children,
            status: self.frontmatter.status,
            description: self.description.clone(),
            active_ticket: self.frontmatter.active_ticket.clone(),
            last_reverted_ticket: self.frontmatter.last_reverted_ticket.clone(),
            tickets: self.frontmatter.tickets.clone(),
            is_ready_leaf,
            file_path: self.file_path.to_string_lossy().into_owned(),
            created_at: self.frontmatter.created_at.clone(),
            updated_at: self.frontmatter.updated_at.clone(),
            completed_at: self.frontmatter.completed_at.clone(),
        }
    }
}

/// Return whether `role` is authorized to dispatch a Mikado engine action.
pub fn is_allowed(role: Role, action: &MikadoAction) -> bool {
    match role {
        Role::Human => true,
        Role::Requester => matches!(
            action,
            MikadoAction::StartExperiment(_)
                | MikadoAction::AddPrerequisites(_)
                | MikadoAction::SelectNode(_)
                | MikadoAction::Get(_)
                | MikadoAction::List(_)
        ),
        Role::Verifier => matches!(action, MikadoAction::Get(_) | MikadoAction::List(_)),
        Role::ToolExecutor => false,
    }
}

/// Dispatch a canonical Mikado outer-loop action after enforcing role authorization.
pub fn dispatch(role: Role, action: &MikadoAction) -> Result<MikadoOutput, ToolError> {
    if !is_allowed(role, action) {
        return Err(ToolError {
            code: ToolErrorCode::PermissionDenied,
            message: format!(
                "role {:?} is not permitted to perform Mikado action '{}'",
                role,
                action.name()
            ),
        });
    }

    match action {
        MikadoAction::CreateGoal(args) => create_goal(args).map(MikadoOutput::CreateGoal),
        MikadoAction::StartExperiment(args) => {
            start_experiment(role, args).map(MikadoOutput::StartExperiment)
        }
        MikadoAction::AddPrerequisites(args) => {
            add_prerequisites(args).map(MikadoOutput::AddPrerequisites)
        }
        MikadoAction::SelectNode(args) => select_node(args).map(MikadoOutput::SelectNode),
        MikadoAction::Get(args) => get_goal(args).map(MikadoOutput::Get),
        MikadoAction::List(args) => list_goals(args).map(MikadoOutput::List),
    }
}

/// Reconcile an active Mikado `Experimenting` node once its linked ticket reaches `Kept` or `Reverted`.
pub fn sync_active_experiment(repo_root: &Path) -> Result<Option<MikadoSyncOutcome>, ToolError> {
    let mikado_dir = repo_root.join(MIKADO_DIR_NAME);
    if !mikado_dir.exists() {
        return Ok(None);
    }
    let _lock = crate::repo_lock::lock_repo(repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(repo_root)?;

    let mut nodes = load_all_nodes(&mikado_dir)?;
    let Some(exp_idx) = nodes
        .iter()
        .position(|n| n.frontmatter.status == MikadoNodeStatus::Experimenting)
    else {
        return Ok(None);
    };

    let node_id = nodes[exp_idx].frontmatter.id.clone();
    let goal_id = nodes[exp_idx].frontmatter.goal_id.clone();
    let Some(ticket_id) = nodes[exp_idx].frontmatter.active_ticket.clone() else {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("Mikado node {node_id} is experimenting without active_ticket"),
        });
    };

    let root_str = repo_root.to_string_lossy().into_owned();
    let ticket = ticket::ticket_get(&TicketGetArgs {
        root: root_str,
        id: ticket_id.clone(),
    })?;

    match ticket.status {
        TicketStatus::Open | TicketStatus::GateFailed | TicketStatus::AwaitingVerification => Ok(None),
        TicketStatus::Kept => {
            ticket_git::require_clean_worktree(repo_root, "advancing Mikado node after ticket keep")?;
            let now = now_utc();
            nodes[exp_idx].frontmatter.status = MikadoNodeStatus::Done;
            nodes[exp_idx].frontmatter.active_ticket = None;
            nodes[exp_idx].frontmatter.last_reverted_ticket = None;
            nodes[exp_idx].frontmatter.completed_at = Some(now.clone());
            nodes[exp_idx].frontmatter.updated_at = now.clone();

            let mut touched_indices = vec![exp_idx];
            if let Some(next_id) = select_next_ready_leaf(&nodes, &goal_id, &node_id)
                && let Some(next_idx) = nodes.iter().position(|n| n.frontmatter.id == next_id)
                && next_idx != exp_idx
            {
                nodes[next_idx].frontmatter.status = MikadoNodeStatus::Active;
                nodes[next_idx].frontmatter.updated_at = now;
                touched_indices.push(next_idx);
            }

            let rel_paths = write_nodes_and_collect_rel(&mikado_dir, &nodes, &touched_indices)?;
            let rel_refs: Vec<&str> = rel_paths.iter().map(String::as_str).collect();
            let summary = commit_summary(&nodes[exp_idx].description).to_owned();
            ticket_git::commit_mikado(
                repo_root,
                &goal_id,
                &node_id,
                "advance_on_kept",
                &format!("Mikado done: {summary}"),
                &format!("ticket {ticket_id} kept."),
                &rel_refs,
            )?;

            let graph = build_goal_graph(&nodes, &goal_id)?;
            Ok(Some(MikadoSyncOutcome {
                goal_id,
                node_id,
                ticket_id,
                loop_state: graph.loop_state,
            }))
        }
        TicketStatus::RevertRequested | TicketStatus::Reverted => {
            ticket_git::require_clean_worktree(
                repo_root,
                "marking Mikado node as needing prerequisites after ticket revert",
            )?;
            let now = now_utc();
            nodes[exp_idx].frontmatter.status = MikadoNodeStatus::NeedsPrerequisites;
            nodes[exp_idx].frontmatter.active_ticket = None;
            nodes[exp_idx].frontmatter.last_reverted_ticket = Some(ticket_id.clone());
            nodes[exp_idx].frontmatter.updated_at = now;

            let rel_paths = write_nodes_and_collect_rel(&mikado_dir, &nodes, &[exp_idx])?;
            let rel_refs: Vec<&str> = rel_paths.iter().map(String::as_str).collect();
            let summary = commit_summary(&nodes[exp_idx].description).to_owned();
            let commit_body = if ticket.status == TicketStatus::RevertRequested {
                format!("ticket {ticket_id} requested revert.")
            } else {
                format!("ticket {ticket_id} reverted.")
            };
            ticket_git::commit_mikado(
                repo_root,
                &goal_id,
                &node_id,
                "needs_prerequisites",
                &format!("Mikado needs prerequisites: {summary}"),
                &commit_body,
                &rel_refs,
            )?;

            let graph = build_goal_graph(&nodes, &goal_id)?;
            Ok(Some(MikadoSyncOutcome {
                goal_id,
                node_id,
                ticket_id,
                loop_state: graph.loop_state,
            }))
        }
    }
}

fn create_goal(args: &MikadoCreateGoalArgs) -> Result<MikadoGoalGraph, ToolError> {
    let description = require_non_blank("description", &args.description)?;

    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = ticket_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    ticket_git::require_clean_worktree(&repo_root, "creating a Mikado goal")?;

    let mikado_dir = repo_root.join(MIKADO_DIR_NAME);
    let mut existing = load_all_nodes(&mikado_dir)?;

    let mut by_goal: BTreeMap<&str, Vec<&StoredNode>> = BTreeMap::new();
    for node in &existing {
        by_goal
            .entry(node.frontmatter.goal_id.as_str())
            .or_default()
            .push(node);
    }
    for goal_id in ordered_goal_ids(&existing) {
        let refs = by_goal.get(goal_id.as_str()).map(Vec::as_slice).unwrap_or(&[]);
        let graph = build_goal_graph_from_refs(refs, &goal_id)?;
        if !matches!(graph.loop_state, MikadoLoopState::Completed { .. }) {
            return Err(ToolError {
                code: ToolErrorCode::Conflict,
                message: format!(
                    "an active incomplete Mikado goal already exists: {goal_id}"
                ),
            });
        }
    }

    fs::create_dir_all(&mikado_dir).map_err(|err| map_io_error(err, &mikado_dir))?;
    let mut used_ids: HashSet<String> =
        existing.iter().map(|n| n.frontmatter.id.clone()).collect();
    let now = now_utc();
    let goal_id = allocate_unique_id(&mikado_dir, &mut used_ids)?;
    let node = StoredNode {
        file_path: mikado_dir.join(format!("{goal_id}.md")),
        frontmatter: MikadoFrontmatter {
            id: goal_id.clone(),
            goal_id: goal_id.clone(),
            parent_id: None,
            discovered_by_ticket: None,
            order: None,
            status: MikadoNodeStatus::Active,
            active_ticket: None,
            last_reverted_ticket: None,
            tickets: Vec::new(),
            created_at: now.clone(),
            updated_at: now,
            completed_at: None,
        },
        description: description.clone(),
    };

    let rendered = render_node_markdown(&node)?;
    write_rendered_atomic(&mikado_dir, &goal_id, &node.file_path, &rendered)?;

    let rel_path = format!("{MIKADO_DIR_NAME}/{goal_id}.md");
    let summary = commit_summary(&description);
    if let Err(err) = ticket_git::commit_mikado(
        &repo_root,
        &goal_id,
        &goal_id,
        "create_goal",
        &format!("Mikado goal: {summary}"),
        "",
        &[&rel_path],
    ) {
        let _ = ticket_git::unstage_path(&repo_root, &rel_path);
        let _ = fs::remove_file(&node.file_path);
        return Err(err);
    }

    existing.push(node);
    build_goal_graph(&existing, &goal_id)
}

fn start_experiment(
    role: Role,
    args: &MikadoStartExperimentArgs,
) -> Result<MikadoStartExperimentOutput, ToolError> {
    let goal_id = require_non_blank("goal_id", &args.goal_id)?;
    let node_id = require_non_blank("node_id", &args.node_id)?;
    validate_node_id(&goal_id)?;
    validate_node_id(&node_id)?;

    let subject = require_non_blank("subject", &args.subject)?;
    let rationale = require_non_blank("rationale", &args.rationale)?;
    let predicted_outcome = require_non_blank("predicted_outcome", &args.predicted_outcome)?;

    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = ticket_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    ticket_git::require_clean_worktree(&repo_root, "starting a Mikado experiment")?;

    let mikado_dir = repo_root.join(MIKADO_DIR_NAME);
    let mut nodes = load_all_nodes(&mikado_dir)?;
    let graph = build_goal_graph(&nodes, &goal_id)?;

    match &graph.loop_state {
        MikadoLoopState::Planning {
            node_id: active_id, ..
        } => {
            if active_id != &node_id {
                return Err(ToolError {
                    code: ToolErrorCode::Conflict,
                    message: format!(
                        "Mikado node {node_id} is not the active planning node (expected {active_id})"
                    ),
                });
            }
        }
        other => {
            return Err(ToolError {
                code: ToolErrorCode::Conflict,
                message: format!(
                    "cannot start Mikado experiment when goal {goal_id} is in state {other:?}"
                ),
            });
        }
    }

    let node_view = graph
        .nodes
        .iter()
        .find(|n| n.id == node_id)
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("Mikado node {node_id} not found in goal {goal_id}"),
        })?;
    if node_view.status != MikadoNodeStatus::Active || !node_view.is_ready_leaf {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("Mikado node {node_id} must be an Active ready leaf"),
        });
    }

    let pending_reverts = ticket::ticket_list(&TicketListArgs {
        root: repo_root.to_string_lossy().into_owned(),
        status: Some(TicketStatus::RevertRequested),
        actor: None,
        subject: None,
        query: None,
    })?;
    if let Some(ticket) = pending_reverts.tickets.first() {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!(
                "cannot start Mikado experiment while ticket {} is awaiting revert",
                ticket.id
            ),
        });
    }

    let pre_open_head = ticket_git::head_sha(&repo_root)?;
    let root_str = repo_root.to_string_lossy().into_owned();
    let ticket = ticket::ticket_open(
        role.actor(),
        &TicketOpenArgs {
            root: root_str,
            subject,
            rationale,
            tool_call: args.tool_call.clone(),
            predicted_outcome,
            parents: None,
            model: args.model.clone(),
        },
    )?;

    let node_idx = nodes
        .iter()
        .position(|n| n.frontmatter.id == node_id)
        .expect("verified node exists");
    let now = now_utc();
    nodes[node_idx].frontmatter.status = MikadoNodeStatus::Experimenting;
    nodes[node_idx].frontmatter.active_ticket = Some(ticket.id.clone());
    nodes[node_idx].frontmatter.last_reverted_ticket = None;
    nodes[node_idx]
        .frontmatter
        .tickets
        .push(ticket.id.clone());
    nodes[node_idx].frontmatter.updated_at = now;

    let res = (|| -> Result<MikadoGoalGraph, ToolError> {
        let rel_paths = write_nodes_and_collect_rel(&mikado_dir, &nodes, &[node_idx])?;
        let rel_refs: Vec<&str> = rel_paths.iter().map(String::as_str).collect();
        let summary = commit_summary(&nodes[node_idx].description).to_owned();
        ticket_git::commit_mikado(
            &repo_root,
            &goal_id,
            &node_id,
            "start_experiment",
            &format!("Mikado experiment: {summary}"),
            &format!("Opened ticket {}.", ticket.id),
            &rel_refs,
        )?;
        build_goal_graph(&nodes, &goal_id)
    })();
    match res {
        Ok(updated_graph) => Ok(MikadoStartExperimentOutput {
            graph: updated_graph,
            ticket,
        }),
        Err(err) => {
            let _ = ticket_git::reset_to_commit(&repo_root, &pre_open_head);
            Err(err)
        }
    }
}

fn add_prerequisites(args: &MikadoAddPrerequisitesArgs) -> Result<MikadoGoalGraph, ToolError> {
    let goal_id = require_non_blank("goal_id", &args.goal_id)?;
    let parent_node_id = require_non_blank("parent_node_id", &args.parent_node_id)?;
    validate_node_id(&goal_id)?;
    validate_node_id(&parent_node_id)?;

    if args.prerequisites.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "prerequisites must contain at least one item".to_owned(),
        });
    }

    let mut descriptions = Vec::with_capacity(args.prerequisites.len());
    for (idx, spec) in args.prerequisites.iter().enumerate() {
        let description = require_non_blank(
            &format!("prerequisites[{idx}].description"),
            &spec.description,
        )?;
        descriptions.push(description);
    }

    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = ticket_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    ticket_git::require_clean_worktree(&repo_root, "adding Mikado prerequisites")?;

    let mikado_dir = repo_root.join(MIKADO_DIR_NAME);
    let mut nodes = load_all_nodes(&mikado_dir)?;
    let graph = build_goal_graph(&nodes, &goal_id)?;

    let parent_idx = nodes
        .iter()
        .position(|n| n.frontmatter.goal_id == goal_id && n.frontmatter.id == parent_node_id)
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("Mikado node {parent_node_id} not found in goal {goal_id}"),
        })?;

    let discovered_by_ticket = match &graph.loop_state {
        MikadoLoopState::DiscoveringPrerequisites {
            node_id,
            failed_ticket_id,
            ..
        } => {
            if node_id != &parent_node_id
                || nodes[parent_idx].frontmatter.status != MikadoNodeStatus::NeedsPrerequisites
            {
                return Err(ToolError {
                    code: ToolErrorCode::Conflict,
                    message: format!(
                        "prerequisites must be added to blocked node {node_id} while discovering prerequisites"
                    ),
                });
            }
            Some(failed_ticket_id.clone())
        }
        MikadoLoopState::Planning { node_id, .. } => {
            if node_id != &parent_node_id
                || nodes[parent_idx].frontmatter.status != MikadoNodeStatus::Active
            {
                return Err(ToolError {
                    code: ToolErrorCode::Conflict,
                    message: format!(
                        "during planning, prerequisites can only be added to active node {node_id}"
                    ),
                });
            }
            None
        }
        other => {
            return Err(ToolError {
                code: ToolErrorCode::Conflict,
                message: format!(
                    "cannot add prerequisites when goal {goal_id} is in state {other:?}"
                ),
            });
        }
    };

    let now = now_utc();
    let mut used_ids: HashSet<String> = nodes.iter().map(|n| n.frontmatter.id.clone()).collect();
    let mut staged_children = Vec::with_capacity(descriptions.len());

    for (idx, description) in descriptions.into_iter().enumerate() {
        let child_id = allocate_unique_id(&mikado_dir, &mut used_ids)?;
        let child = StoredNode {
            file_path: mikado_dir.join(format!("{child_id}.md")),
            frontmatter: MikadoFrontmatter {
                id: child_id,
                goal_id: goal_id.clone(),
                parent_id: Some(parent_node_id.clone()),
                discovered_by_ticket: discovered_by_ticket.clone(),
                order: Some(idx as u32),
                status: if idx == 0 {
                    MikadoNodeStatus::Active
                } else {
                    MikadoNodeStatus::Pending
                },
                active_ticket: None,
                last_reverted_ticket: None,
                tickets: Vec::new(),
                created_at: now.clone(),
                updated_at: now.clone(),
                completed_at: None,
            },
            description,
        };
        let rendered = render_node_markdown(&child)?;
        staged_children.push((child, rendered));
    }

    let mut touched_indices = Vec::new();
    for (idx, node) in nodes.iter().enumerate() {
        if node.frontmatter.goal_id == goal_id
            && (idx == parent_idx || node.frontmatter.status == MikadoNodeStatus::Active)
        {
            touched_indices.push(idx);
        }
    }
    let mut backups: Vec<(PathBuf, Vec<u8>)> = Vec::with_capacity(touched_indices.len());
    for &idx in &touched_indices {
        let path = &nodes[idx].file_path;
        let orig = fs::read(path).map_err(|err| map_io_error(err, path))?;
        backups.push((path.clone(), orig));
    }

    for &idx in &touched_indices {
        nodes[idx].frontmatter.status = MikadoNodeStatus::Pending;
        if idx == parent_idx {
            nodes[idx].frontmatter.last_reverted_ticket = None;
        }
        nodes[idx].frontmatter.updated_at = now.clone();
    }

    let mut created_child_paths = Vec::with_capacity(staged_children.len());
    let mut rel_paths = Vec::with_capacity(touched_indices.len() + staged_children.len());
    let rollback = |rel_paths: &[String],
                    created_child_paths: &[PathBuf],
                    backups: &[(PathBuf, Vec<u8>)]| {
        for rel in rel_paths {
            let _ = ticket_git::unstage_path(&repo_root, rel);
        }
        for path in created_child_paths {
            let _ = fs::remove_file(path);
        }
        for (path, orig) in backups {
            let _ = fs::write(path, orig);
        }
    };

    let write_res = (|| -> Result<(), ToolError> {
        rel_paths.extend(write_nodes_and_collect_rel(
            &mikado_dir,
            &nodes,
            &touched_indices,
        )?);
        for (child, rendered) in staged_children {
            write_rendered_atomic(&mikado_dir, &child.frontmatter.id, &child.file_path, &rendered)?;
            created_child_paths.push(child.file_path.clone());
            rel_paths.push(format!("{MIKADO_DIR_NAME}/{}.md", child.frontmatter.id));
            nodes.push(child);
        }
        let rel_refs: Vec<&str> = rel_paths.iter().map(String::as_str).collect();
        let parent_summary = commit_summary(&nodes[parent_idx].description).to_owned();
        ticket_git::commit_mikado(
            &repo_root,
            &goal_id,
            &parent_node_id,
            "add_prerequisites",
            &format!("Mikado prerequisites for: {parent_summary}"),
            &format!(
                "Added {} prerequisite(s).",
                rel_paths.len().saturating_sub(touched_indices.len())
            ),
            &rel_refs,
        )?;
        Ok(())
    })();
    if let Err(err) = write_res {
        rollback(&rel_paths, &created_child_paths, &backups);
        return Err(err);
    }

    build_goal_graph(&nodes, &goal_id)
}

fn select_node(args: &MikadoSelectNodeArgs) -> Result<MikadoGoalGraph, ToolError> {
    let goal_id = require_non_blank("goal_id", &args.goal_id)?;
    let node_id = require_non_blank("node_id", &args.node_id)?;
    validate_node_id(&goal_id)?;
    validate_node_id(&node_id)?;

    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = ticket_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    ticket_git::require_clean_worktree(&repo_root, "selecting a Mikado leaf node")?;

    let mikado_dir = repo_root.join(MIKADO_DIR_NAME);
    let mut nodes = load_all_nodes(&mikado_dir)?;
    let graph = build_goal_graph(&nodes, &goal_id)?;

    if !matches!(graph.loop_state, MikadoLoopState::Planning { .. }) {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!(
                "cannot select node while goal {goal_id} is in state {:?}",
                graph.loop_state
            ),
        });
    }

    let target_view = graph
        .nodes
        .iter()
        .find(|n| n.id == node_id)
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("Mikado node {node_id} not found in goal {goal_id}"),
        })?;
    if !target_view.is_ready_leaf {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("Mikado node {node_id} is not a ready unfinished leaf"),
        });
    }
    if target_view.status == MikadoNodeStatus::Active {
        return Ok(graph);
    }

    let now = now_utc();
    let mut touched_indices = Vec::new();
    for (idx, node) in nodes.iter_mut().enumerate() {
        if node.frontmatter.goal_id != goal_id {
            continue;
        }
        if node.frontmatter.id == node_id {
            node.frontmatter.status = MikadoNodeStatus::Active;
            node.frontmatter.updated_at = now.clone();
            touched_indices.push(idx);
        } else if node.frontmatter.status == MikadoNodeStatus::Active {
            node.frontmatter.status = MikadoNodeStatus::Pending;
            node.frontmatter.updated_at = now.clone();
            touched_indices.push(idx);
        }
    }

    let rel_paths = write_nodes_and_collect_rel(&mikado_dir, &nodes, &touched_indices)?;
    let rel_refs: Vec<&str> = rel_paths.iter().map(String::as_str).collect();
    let target_summary = nodes
        .iter()
        .find(|n| n.frontmatter.id == node_id)
        .map(|n| commit_summary(&n.description).to_owned())
        .unwrap_or_else(|| node_id.clone());
    ticket_git::commit_mikado(
        &repo_root,
        &goal_id,
        &node_id,
        "select_node",
        &format!("Mikado focus: {target_summary}"),
        "",
        &rel_refs,
    )?;

    build_goal_graph(&nodes, &goal_id)
}

fn get_goal(args: &MikadoGetArgs) -> Result<MikadoGoalGraph, ToolError> {
    let goal_id = require_non_blank("goal_id", &args.goal_id)?;
    validate_node_id(&goal_id)?;

    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = ticket_git::resolve_git_root(&requested_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    let mikado_dir = repo_root.join(MIKADO_DIR_NAME);
    if !mikado_dir.exists() {
        return Err(ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("Mikado goal not found: {goal_id}"),
        });
    }

    let nodes = load_all_nodes(&mikado_dir)?;
    build_goal_graph(&nodes, &goal_id)
}

fn list_goals(args: &MikadoListArgs) -> Result<MikadoListOutput, ToolError> {
    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = ticket_git::resolve_git_root(&requested_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    let mikado_dir = repo_root.join(MIKADO_DIR_NAME);
    let nodes = load_all_nodes(&mikado_dir)?;

    let mut goals = Vec::new();
    let mut engine_state = MikadoLoopState::Idle;

    let mut by_goal: BTreeMap<&str, Vec<&StoredNode>> = BTreeMap::new();
    for node in &nodes {
        by_goal
            .entry(node.frontmatter.goal_id.as_str())
            .or_default()
            .push(node);
    }

    for goal_id in ordered_goal_ids(&nodes) {
        let refs = by_goal.get(goal_id.as_str()).map(Vec::as_slice).unwrap_or(&[]);
        let graph = build_goal_graph_from_refs(refs, &goal_id)?;
        let root_node = graph
            .nodes
            .iter()
            .find(|n| n.id == goal_id)
            .ok_or_else(|| ToolError {
                code: ToolErrorCode::InvalidData,
                message: format!("missing root node for Mikado goal {goal_id}"),
            })?;
        let total_nodes = graph.nodes.len();
        let done_nodes = graph
            .nodes
            .iter()
            .filter(|n| n.status == MikadoNodeStatus::Done)
            .count();
        let updated_at = graph
            .nodes
            .iter()
            .map(|n| n.updated_at.as_str())
            .max()
            .unwrap_or(&root_node.updated_at)
            .to_owned();

        if engine_state == MikadoLoopState::Idle
            && !matches!(graph.loop_state, MikadoLoopState::Completed { .. })
        {
            engine_state = graph.loop_state.clone();
        }

        goals.push(MikadoGoalSummary {
            goal_id,
            description: root_node.description.clone(),
            loop_state: graph.loop_state,
            total_nodes,
            done_nodes,
            created_at: root_node.created_at.clone(),
            updated_at,
        });
    }

    Ok(MikadoListOutput {
        root: repo_root.to_string_lossy().into_owned(),
        engine_state,
        goals,
    })
}

fn ordered_goal_ids(nodes: &[StoredNode]) -> Vec<String> {
    let mut goal_ids: Vec<String> = nodes
        .iter()
        .filter(|n| n.frontmatter.parent_id.is_none())
        .map(|n| n.frontmatter.goal_id.clone())
        .collect();
    goal_ids.sort_by(|a, b| b.cmp(a));
    goal_ids.dedup();
    goal_ids
}

fn build_children_map(nodes: &[&StoredNode]) -> HashMap<String, Vec<String>> {
    let node_by_id: HashMap<&str, &StoredNode> = nodes
        .iter()
        .map(|n| (n.frontmatter.id.as_str(), *n))
        .collect();
    let mut children_map: HashMap<String, Vec<String>> = HashMap::new();
    for node in nodes {
        if let Some(parent_id) = &node.frontmatter.parent_id {
            children_map
                .entry(parent_id.clone())
                .or_default()
                .push(node.frontmatter.id.clone());
        }
    }
    for children in children_map.values_mut() {
        children.sort_by(|a, b| {
            let ca = node_by_id.get(a.as_str()).map(|n| {
                (
                    n.frontmatter.created_at.as_str(),
                    n.frontmatter.order.unwrap_or(u32::MAX),
                    n.frontmatter.id.as_str(),
                )
            });
            let cb = node_by_id.get(b.as_str()).map(|n| {
                (
                    n.frontmatter.created_at.as_str(),
                    n.frontmatter.order.unwrap_or(u32::MAX),
                    n.frontmatter.id.as_str(),
                )
            });
            ca.cmp(&cb)
        });
    }
    children_map
}

fn build_goal_graph(all_nodes: &[StoredNode], goal_id: &str) -> Result<MikadoGoalGraph, ToolError> {
    let goal_refs: Vec<&StoredNode> = all_nodes
        .iter()
        .filter(|n| n.frontmatter.goal_id == goal_id)
        .collect();
    build_goal_graph_from_refs(&goal_refs, goal_id)
}

fn build_goal_graph_from_refs(
    raw_refs: &[&StoredNode],
    goal_id: &str,
) -> Result<MikadoGoalGraph, ToolError> {
    let mut goal_refs: Vec<&StoredNode> = raw_refs.to_vec();
    if goal_refs.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("Mikado goal not found: {goal_id}"),
        });
    }

    goal_refs.sort_by(|a, b| {
        (
            a.frontmatter.created_at.as_str(),
            a.frontmatter.order.unwrap_or(u32::MAX),
            a.frontmatter.id.as_str(),
        )
            .cmp(&(
                b.frontmatter.created_at.as_str(),
                b.frontmatter.order.unwrap_or(u32::MAX),
                b.frontmatter.id.as_str(),
            ))
    });

    // Validate that every parent_id references a node within the same goal and there are no cycles.
    let node_by_id: HashMap<&str, &StoredNode> = goal_refs
        .iter()
        .map(|n| (n.frontmatter.id.as_str(), *n))
        .collect();
    for node in &goal_refs {
        let mut seen = HashSet::new();
        seen.insert(node.frontmatter.id.as_str());
        let mut cur = node.frontmatter.parent_id.as_deref();
        while let Some(pid) = cur {
            if !seen.insert(pid) {
                return Err(ToolError {
                    code: ToolErrorCode::InvalidData,
                    message: format!(
                        "cyclic parent_id chain detected in Mikado goal {goal_id} at node {pid}"
                    ),
                });
            }
            let parent = node_by_id.get(pid).ok_or_else(|| ToolError {
                code: ToolErrorCode::InvalidData,
                message: format!(
                    "Mikado node {} references missing or cross-goal parent_id {pid}",
                    node.frontmatter.id
                ),
            })?;
            cur = parent.frontmatter.parent_id.as_deref();
        }
    }

    let children_map = build_children_map(&goal_refs);
    let status_map: HashMap<String, MikadoNodeStatus> = goal_refs
        .iter()
        .map(|n| (n.frontmatter.id.clone(), n.frontmatter.status))
        .collect();

    let nodes: Vec<MikadoNode> = goal_refs
        .iter()
        .map(|n| n.to_mikado_node(&children_map, &status_map))
        .collect();
    let loop_state = derive_goal_loop_state(goal_id, &nodes)?;

    Ok(MikadoGoalGraph {
        goal_id: goal_id.to_owned(),
        loop_state,
        nodes,
    })
}

fn derive_goal_loop_state(
    goal_id: &str,
    nodes: &[MikadoNode],
) -> Result<MikadoLoopState, ToolError> {
    let root_node = nodes
        .iter()
        .find(|n| n.id == goal_id)
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("missing root node for Mikado goal {goal_id}"),
        })?;
    if root_node.status == MikadoNodeStatus::Done {
        return Ok(MikadoLoopState::Completed {
            goal_id: goal_id.to_owned(),
        });
    }

    if let Some(exp) = nodes
        .iter()
        .find(|n| n.status == MikadoNodeStatus::Experimenting)
    {
        let ticket_id = exp.active_ticket.clone().ok_or_else(|| ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("node {} is experimenting without active_ticket", exp.id),
        })?;
        return Ok(MikadoLoopState::Experimenting {
            goal_id: goal_id.to_owned(),
            node_id: exp.id.clone(),
            ticket_id,
        });
    }

    if let Some(blocked) = nodes
        .iter()
        .find(|n| n.status == MikadoNodeStatus::NeedsPrerequisites)
    {
        let failed_ticket_id =
            blocked
                .last_reverted_ticket
                .clone()
                .ok_or_else(|| ToolError {
                    code: ToolErrorCode::InvalidData,
                    message: format!(
                        "node {} needs prerequisites without last_reverted_ticket",
                        blocked.id
                    ),
                })?;
        return Ok(MikadoLoopState::DiscoveringPrerequisites {
            goal_id: goal_id.to_owned(),
            node_id: blocked.id.clone(),
            failed_ticket_id,
        });
    }

    if let Some(active) = nodes.iter().find(|n| n.status == MikadoNodeStatus::Active) {
        return Ok(MikadoLoopState::Planning {
            goal_id: goal_id.to_owned(),
            node_id: active.id.clone(),
        });
    }

    if let Some(leaf) = nodes.iter().find(|n| n.is_ready_leaf) {
        return Ok(MikadoLoopState::Planning {
            goal_id: goal_id.to_owned(),
            node_id: leaf.id.clone(),
        });
    }

    Err(ToolError {
        code: ToolErrorCode::InvalidData,
        message: format!("Mikado goal {goal_id} has no ready leaf or completion state"),
    })
}

fn leftmost_ready_leaf<'a>(
    node_id: &'a str,
    node_by_id: &HashMap<&'a str, &'a StoredNode>,
    children_map: &'a HashMap<String, Vec<String>>,
    visited: &mut HashSet<&'a str>,
) -> Option<String> {
    if !visited.insert(node_id) {
        return None;
    }
    let node = node_by_id.get(node_id)?;
    if node.frontmatter.status == MikadoNodeStatus::Done {
        return None;
    }
    if let Some(children) = children_map.get(node_id) {
        for child_id in children {
            if let Some(leaf) =
                leftmost_ready_leaf(child_id.as_str(), node_by_id, children_map, visited)
            {
                return Some(leaf);
            }
        }
    }
    Some(node_id.to_owned())
}

fn select_next_ready_leaf(
    all_nodes: &[StoredNode],
    goal_id: &str,
    completed_node_id: &str,
) -> Option<String> {
    let goal_refs: Vec<&StoredNode> = all_nodes
        .iter()
        .filter(|n| n.frontmatter.goal_id == goal_id)
        .collect();
    let children_map = build_children_map(&goal_refs);
    let node_by_id: HashMap<&str, &StoredNode> = goal_refs
        .iter()
        .map(|n| (n.frontmatter.id.as_str(), *n))
        .collect();

    let mut seen_parents = HashSet::new();
    seen_parents.insert(completed_node_id);
    let mut cursor = completed_node_id;
    while let Some(parent_id) = node_by_id
        .get(cursor)
        .and_then(|n| n.frontmatter.parent_id.as_deref())
    {
        if !seen_parents.insert(parent_id) {
            return None;
        }
        if let Some(children) = children_map.get(parent_id) {
            for child_id in children {
                let mut visited = HashSet::new();
                if let Some(leaf) =
                    leftmost_ready_leaf(child_id.as_str(), &node_by_id, &children_map, &mut visited)
                {
                    return Some(leaf);
                }
            }
        }
        if let Some(parent_node) = node_by_id.get(parent_id)
            && parent_node.frontmatter.status != MikadoNodeStatus::Done
        {
            return Some(parent_id.to_owned());
        }
        cursor = parent_id;
    }

    None
}

fn write_nodes_and_collect_rel(
    mikado_dir: &Path,
    nodes: &[StoredNode],
    indices: &[usize],
) -> Result<Vec<String>, ToolError> {
    let mut seen = HashSet::new();
    let mut rel_paths = Vec::with_capacity(indices.len());
    for &idx in indices {
        if !seen.insert(idx) {
            continue;
        }
        let node = &nodes[idx];
        let rendered = render_node_markdown(node)?;
        write_rendered_atomic(mikado_dir, &node.frontmatter.id, &node.file_path, &rendered)?;
        rel_paths.push(format!("{MIKADO_DIR_NAME}/{}.md", node.frontmatter.id));
    }
    Ok(rel_paths)
}

fn allocate_unique_id(
    mikado_dir: &Path,
    used_ids: &mut HashSet<String>,
) -> Result<String, ToolError> {
    let id_ts = jiff::Timestamp::now()
        .strftime("%Y%m%dT%H%M%SZ")
        .to_string();
    for _ in 0..MAX_ID_ATTEMPTS {
        let id = generate_timestamp_hex_id(&id_ts, "Mikado node")?;
        let path = mikado_dir.join(format!("{id}.md"));
        if used_ids.contains(&id) || path.exists() {
            continue;
        }
        used_ids.insert(id.clone());
        return Ok(id);
    }
    Err(ToolError {
        code: ToolErrorCode::IoError,
        message: "failed to allocate a unique Mikado node id".to_owned(),
    })
}

fn validate_node_id(id: &str) -> Result<(), ToolError> {
    validate_slug_id(id, "Mikado node")
}

fn load_all_nodes(mikado_dir: &Path) -> Result<Vec<StoredNode>, ToolError> {
    if !mikado_dir.exists() {
        return Ok(Vec::new());
    }

    let read_dir = fs::read_dir(mikado_dir).map_err(|err| map_io_error(err, mikado_dir))?;
    let mut nodes = Vec::new();

    for entry_res in read_dir {
        let entry = entry_res.map_err(|err| map_io_error(err, mikado_dir))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let Some(expected_id) = name.strip_suffix(".md") else {
            continue;
        };
        let path = entry.path();
        if !fs::metadata(&path)
            .map_err(|err| map_io_error(err, &path))?
            .is_file()
        {
            continue;
        }
        let raw = fs::read_to_string(&path).map_err(|err| map_io_error(err, &path))?;
        nodes.push(parse_node_markdown(expected_id, &path, &raw)?);
    }

    nodes.sort_by(|a, b| {
        (a.frontmatter.created_at.as_str(), a.frontmatter.id.as_str())
            .cmp(&(b.frontmatter.created_at.as_str(), b.frontmatter.id.as_str()))
    });
    Ok(nodes)
}

fn render_node_markdown(node: &StoredNode) -> Result<String, ToolError> {
    let yaml = serialize_yaml_frontmatter(&node.frontmatter, "Mikado")?;

    let mut out = String::new();
    out.push_str("---\n");
    out.push_str(&yaml);
    out.push_str("\n---\n\n");
    out.push_str(HEADING_DESCRIPTION);
    out.push_str("\n\n");
    out.push_str(node.description.trim());
    out.push('\n');

    Ok(out)
}

fn parse_node_markdown(
    expected_id: &str,
    file_path: &Path,
    raw: &str,
) -> Result<StoredNode, ToolError> {
    let (yaml_str, body_lines) = split_frontmatter(file_path, raw)?;

    let frontmatter: MikadoFrontmatter =
        serde_saphyr::from_str(&yaml_str).map_err(|err| ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("{}: invalid Mikado frontmatter: {err}", file_path.display()),
        })?;

    if frontmatter.id != expected_id {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!(
                "{}: frontmatter id {:?} does not match filename id {:?}",
                file_path.display(),
                frontmatter.id,
                expected_id
            ),
        });
    }
    validate_node_id(&frontmatter.id)?;
    validate_node_id(&frontmatter.goal_id)?;
    if let Some(parent_id) = &frontmatter.parent_id {
        validate_node_id(parent_id)?;
    }
    if let Some(ticket_id) = &frontmatter.discovered_by_ticket {
        validate_slug_id(ticket_id, "ticket")?;
    }

    let mut desc_idx = None;
    for (idx, &line) in body_lines.iter().enumerate() {
        if line == HEADING_DESCRIPTION {
            desc_idx = Some(idx);
            break;
        }
        if !line.trim().is_empty() {
            return Err(ToolError {
                code: ToolErrorCode::InvalidData,
                message: format!(
                    "{}: unexpected content before Mikado headings",
                    file_path.display()
                ),
            });
        }
    }

    let Some(heading_idx) = desc_idx else {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!(
                "{}: Mikado node must contain a Description section",
                file_path.display()
            ),
        });
    };

    let description = trim_section_lines(&body_lines[(heading_idx + 1)..]);
    if description.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!(
                "{}: Mikado node Description must be non-empty",
                file_path.display()
            ),
        });
    }

    Ok(StoredNode {
        file_path: file_path.to_path_buf(),
        frontmatter,
        description,
    })
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use droska_protocol::{
        Actor, MikadoPrerequisiteSpec, TicketAction, TicketKeepArgs, TicketMarkExecutedArgs,
        TicketMarkRevertedArgs, TicketOutput, TicketRequestRevertArgs,
    };

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempRepo {
        path: PathBuf,
    }

    impl TempRepo {
        fn new(prefix: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "droska-mikado-{prefix}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            fs::write(path.join("app.rs"), "pub fn v() -> i32 { 1 }\n").unwrap();
            for git_args in [
                vec!["init", "-q"],
                vec!["config", "user.name", "Droska Mikado Test"],
                vec!["config", "user.email", "mikado-test@droska.local"],
                vec!["add", "app.rs"],
                vec!["commit", "-q", "-m", "initial commit"],
            ] {
                assert!(
                    Command::new("git")
                        .arg("-C")
                        .arg(&path)
                        .args(git_args)
                        .status()
                        .unwrap()
                        .success()
                );
            }
            Self { path }
        }

        fn root(&self) -> String {
            self.path.to_string_lossy().into_owned()
        }
    }

    impl Drop for TempRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn execute_keep_sim(repo: &TempRepo, ticket_id: &str, file: &str, content: &str) {
        fs::write(repo.path.join(file), content).unwrap();
        ticket_git::commit_action(&repo.path, ticket_id).unwrap();
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: repo.root(),
                id: ticket_id.to_owned(),
                execution_summary: format!("Updated {file}"),
            }),
        )
        .unwrap();
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::Keep(TicketKeepArgs {
                root: repo.root(),
                id: ticket_id.to_owned(),
                observed_outcome: format!("{file} updated cleanly"),
            }),
        )
        .unwrap();
    }

    #[test]
    fn strict_mikado_cycle_reverts_discovers_prerequisites_and_completes_goal() {
        let repo = TempRepo::new("full-cycle");

        // Empty repo starts Idle
        let initial_list = match dispatch(
            Role::Human,
            &MikadoAction::List(MikadoListArgs { root: repo.root() }),
        )
        .unwrap()
        {
            MikadoOutput::List(out) => out,
            other => panic!("expected List, got {other:?}"),
        };
        assert_eq!(initial_list.engine_state, MikadoLoopState::Idle);
        assert!(initial_list.goals.is_empty());

        // CreateGoal enters Planning on root goal
        let goal_graph = match dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: repo.root(),
                description: "Refactor API to v2: upgrade handler and callers so app.rs returns 2."
                    .to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };
        let goal_id = goal_graph.goal_id.clone();
        assert_eq!(
            goal_graph.loop_state,
            MikadoLoopState::Planning {
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
            }
        );
        assert_eq!(ticket_git::worktree_status(&repo.path).unwrap(), "");

        // StartExperiment on root goal -> Experimenting
        let exp0 = match dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
                subject: "Try switching app.rs directly to 2".to_owned(),
                rationale: "Test if prerequisites block direct v2 switch.".to_owned(),
                tool_call: None,
                predicted_outcome: "app.rs returns 2 cleanly".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        assert_eq!(
            exp0.graph.loop_state,
            MikadoLoopState::Experimenting {
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
                ticket_id: exp0.ticket.id.clone(),
            }
        );

        // Inner ticket action modifies app.rs, verifier requests revert, wizard marks reverted
        fs::write(repo.path.join("app.rs"), "pub fn v() -> i32 { 99 }\n").unwrap();
        ticket_git::commit_action(&repo.path, &exp0.ticket.id).unwrap();
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: repo.root(),
                id: exp0.ticket.id.clone(),
                execution_summary: "Wrote 99".to_owned(),
            }),
        )
        .unwrap();
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: repo.root(),
                id: exp0.ticket.id.clone(),
                observed_outcome: "Needed prerequisite helpers first".to_owned(),
                failure_hypothesis: "Split helper modules before switching root".to_owned(),
            }),
        )
        .unwrap();
        let diff0 = ticket::action_diff(&repo.path, &exp0.ticket.id).unwrap();
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkReverted(TicketMarkRevertedArgs {
                root: repo.root(),
                id: exp0.ticket.id.clone(),
                revert_summary: diff0.revert_diff_stat,
            }),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(repo.path.join("app.rs")).unwrap(),
            "pub fn v() -> i32 { 1 }\n"
        );
        // `.droska/mikado/<goal_id>.md` survived the ticket revert!
        assert!(repo.path.join(format!(".droska/mikado/{goal_id}.md")).is_file());

        // sync_active_experiment transitions root node to DiscoveringPrerequisites
        let sync_rev = sync_active_experiment(&repo.path).unwrap().unwrap();
        assert_eq!(
            sync_rev.loop_state,
            MikadoLoopState::DiscoveringPrerequisites {
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
                failed_ticket_id: exp0.ticket.id.clone(),
            }
        );

        // AddPrerequisites (2 children) moves to Planning on child 1
        let after_prereqs = match dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                parent_node_id: goal_id.clone(),
                prerequisites: vec![
                    MikadoPrerequisiteSpec {
                        description: "Add helper A: create helper_a.txt".to_owned(),
                    },
                    MikadoPrerequisiteSpec {
                        description: "Add helper B: create helper_b.txt".to_owned(),
                    },
                ],
            }),
        )
        .unwrap()
        {
            MikadoOutput::AddPrerequisites(g) => g,
            other => panic!("expected AddPrerequisites, got {other:?}"),
        };
        let child1_id = match &after_prereqs.loop_state {
            MikadoLoopState::Planning { node_id, .. } => node_id.clone(),
            other => panic!("expected Planning after AddPrerequisites, got {other:?}"),
        };
        let root_after_prereqs = after_prereqs
            .nodes
            .iter()
            .find(|n| n.id == goal_id)
            .unwrap();
        assert_eq!(root_after_prereqs.children.len(), 2);
        assert!(!root_after_prereqs.is_ready_leaf);
        let child2_id = root_after_prereqs
            .children
            .iter()
            .find(|id| *id != &child1_id)
            .unwrap()
            .clone();

        // Child 1 experiment succeeds -> Kept -> child 2 becomes Active
        let exp1 = match dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                node_id: child1_id.clone(),
                subject: "Add helper A".to_owned(),
                rationale: "Write helper_a.txt".to_owned(),
                tool_call: None,
                predicted_outcome: "helper_a.txt exists".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        execute_keep_sim(&repo, &exp1.ticket.id, "helper_a.txt", "A\n");
        let sync1 = sync_active_experiment(&repo.path).unwrap().unwrap();
        assert_eq!(
            sync1.loop_state,
            MikadoLoopState::Planning {
                goal_id: goal_id.clone(),
                node_id: child2_id.clone(),
            }
        );

        // Child 2 experiment succeeds -> Kept -> root Goal becomes Active again
        let exp2 = match dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                node_id: child2_id.clone(),
                subject: "Add helper B".to_owned(),
                rationale: "Write helper_b.txt".to_owned(),
                tool_call: None,
                predicted_outcome: "helper_b.txt exists".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        execute_keep_sim(&repo, &exp2.ticket.id, "helper_b.txt", "B\n");
        let sync2 = sync_active_experiment(&repo.path).unwrap().unwrap();
        assert_eq!(
            sync2.loop_state,
            MikadoLoopState::Planning {
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
            }
        );

        // Root Goal experiment succeeds -> Kept -> Completed
        let exp_root = match dispatch(
            Role::Human,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
                subject: "Switch app.rs to v2".to_owned(),
                rationale: "Prerequisites done; set v() -> 2.".to_owned(),
                tool_call: None,
                predicted_outcome: "app.rs returns 2".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        execute_keep_sim(&repo, &exp_root.ticket.id, "app.rs", "pub fn v() -> i32 { 2 }\n");
        let sync_done = sync_active_experiment(&repo.path).unwrap().unwrap();
        assert_eq!(
            sync_done.loop_state,
            MikadoLoopState::Completed {
                goal_id: goal_id.clone(),
            }
        );
        assert_eq!(ticket_git::worktree_status(&repo.path).unwrap(), "");

        // Engine returns Idle once completed and permits creating a second Goal
        let list_done = match dispatch(
            Role::Human,
            &MikadoAction::List(MikadoListArgs { root: repo.root() }),
        )
        .unwrap()
        {
            MikadoOutput::List(out) => out,
            other => panic!("expected List, got {other:?}"),
        };
        assert_eq!(list_done.engine_state, MikadoLoopState::Idle);
        assert_eq!(list_done.goals.len(), 1);
        assert_eq!(list_done.goals[0].done_nodes, 3);

        let second_goal = dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: repo.root(),
                description: "Second goal: start a fresh goal after completion.".to_owned(),
            }),
        )
        .unwrap();
        assert!(matches!(second_goal, MikadoOutput::CreateGoal(_)));
    }

    #[test]
    fn select_node_single_incomplete_goal_role_gating_and_manual_revert_preservation() {
        let repo = TempRepo::new("rules");

        // Role gating: ToolExecutor denied all; Requester denied CreateGoal; Verifier allowed List/Get only
        let list_action = MikadoAction::List(MikadoListArgs { root: repo.root() });
        assert_eq!(
            dispatch(Role::ToolExecutor, &list_action).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        let create_action = MikadoAction::CreateGoal(MikadoCreateGoalArgs {
            root: repo.root(),
            description: "Goal 1 description".to_owned(),
        });
        assert_eq!(
            dispatch(Role::Requester, &create_action).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        assert_eq!(
            dispatch(Role::Verifier, &create_action).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );

        let goal = match dispatch(Role::Human, &create_action).unwrap() {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };
        let goal_id = goal.goal_id.clone();

        // Creating a second goal while first is incomplete returns Conflict
        assert_eq!(
            dispatch(
                Role::Human,
                &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                    root: repo.root(),
                    description: "Goal 2 should be blocked".to_owned(),
                }),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::Conflict
        );

        // Proactive AddPrerequisites during Planning adds two siblings
        let after_add = match dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                parent_node_id: goal_id.clone(),
                prerequisites: vec![
                    MikadoPrerequisiteSpec {
                        description: "Leaf A: do A".to_owned(),
                    },
                    MikadoPrerequisiteSpec {
                        description: "Leaf B: do B".to_owned(),
                    },
                ],
            }),
        )
        .unwrap()
        {
            MikadoOutput::AddPrerequisites(g) => g,
            other => panic!("expected AddPrerequisites, got {other:?}"),
        };
        let root_node = after_add.nodes.iter().find(|n| n.id == goal_id).unwrap();
        let active_id = match &after_add.loop_state {
            MikadoLoopState::Planning { node_id, .. } => node_id.clone(),
            other => panic!("expected Planning, got {other:?}"),
        };
        let other_leaf_id = root_node
            .children
            .iter()
            .find(|id| *id != &active_id)
            .unwrap()
            .clone();

        // SelectNode rejects selecting non-leaf root goal
        assert_eq!(
            dispatch(
                Role::Requester,
                &MikadoAction::SelectNode(MikadoSelectNodeArgs {
                    root: repo.root(),
                    goal_id: goal_id.clone(),
                    node_id: goal_id.clone(),
                }),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::Conflict
        );

        // SelectNode switches active focus cleanly to the sibling ready leaf
        let selected = match dispatch(
            Role::Requester,
            &MikadoAction::SelectNode(MikadoSelectNodeArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                node_id: other_leaf_id.clone(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::SelectNode(g) => g,
            other => panic!("expected SelectNode, got {other:?}"),
        };
        assert_eq!(
            selected.loop_state,
            MikadoLoopState::Planning {
                goal_id: goal_id.clone(),
                node_id: other_leaf_id.clone(),
            }
        );

        // Verifier can read Get/List, denied SelectNode
        assert!(matches!(
            dispatch(
                Role::Verifier,
                &MikadoAction::Get(MikadoGetArgs {
                    root: repo.root(),
                    goal_id: goal_id.clone(),
                }),
            )
            .unwrap(),
            MikadoOutput::Get(_)
        ));
        assert_eq!(
            dispatch(
                Role::Verifier,
                &MikadoAction::SelectNode(MikadoSelectNodeArgs {
                    root: repo.root(),
                    goal_id: goal_id.clone(),
                    node_id: active_id.clone(),
                }),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::PermissionDenied
        );

        // StartExperiment followed by manual ticket revert (NO commit_action) still preserves .droska/mikado/ commits!
        let exp = match dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                node_id: other_leaf_id.clone(),
                subject: "Manual experiment without action commit".to_owned(),
                rationale: "Ensure manual ticket revert preserves start_experiment .droska/mikado commit."
                    .to_owned(),
                tool_call: None,
                predicted_outcome: "Preserves .droska/mikado".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };

        // SelectNode rejected while Experimenting
        assert_eq!(
            dispatch(
                Role::Human,
                &MikadoAction::SelectNode(MikadoSelectNodeArgs {
                    root: repo.root(),
                    goal_id: goal_id.clone(),
                    node_id: active_id,
                }),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::Conflict
        );

        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: repo.root(),
                id: exp.ticket.id.clone(),
                execution_summary: "Manual execution".to_owned(),
            }),
        )
        .unwrap();
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: repo.root(),
                id: exp.ticket.id.clone(),
                observed_outcome: "Manual revert test".to_owned(),
                failure_hypothesis: "Needs prerequisites".to_owned(),
            }),
        )
        .unwrap();
        let reverted_ticket = match ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkReverted(TicketMarkRevertedArgs {
                root: repo.root(),
                id: exp.ticket.id.clone(),
                revert_summary: "Manual revert without action commit".to_owned(),
            }),
        )
        .unwrap()
        {
            TicketOutput::MarkReverted(t) => t,
            other => panic!("expected MarkReverted, got {other:?}"),
        };
        assert_eq!(reverted_ticket.status, TicketStatus::Reverted);
        assert_eq!(reverted_ticket.reverted_by, Some(Actor::Agent));

        // Both `.droska/mikado/` files and active_ticket record survived the manual ticket revert
        let synced = sync_active_experiment(&repo.path).unwrap().unwrap();
        assert_eq!(
            synced.loop_state,
            MikadoLoopState::DiscoveringPrerequisites {
                goal_id,
                node_id: other_leaf_id,
                failed_ticket_id: exp.ticket.id,
            }
        );
    }

    #[test]
    fn cyclic_parent_id_returns_invalid_data() {
        let nodes = vec![
            StoredNode {
                file_path: PathBuf::from("a.md"),
                frontmatter: MikadoFrontmatter {
                    id: "a".to_owned(),
                    goal_id: "a".to_owned(),
                    parent_id: Some("b".to_owned()),
                    discovered_by_ticket: None,
                    order: None,
                    status: MikadoNodeStatus::Active,
                    active_ticket: None,
                    last_reverted_ticket: None,
                    tickets: Vec::new(),
                    created_at: "2026-12-19T00:00:00Z".to_owned(),
                    updated_at: "2026-12-19T00:00:00Z".to_owned(),
                    completed_at: None,
                },
                description: "A".to_owned(),
            },
            StoredNode {
                file_path: PathBuf::from("b.md"),
                frontmatter: MikadoFrontmatter {
                    id: "b".to_owned(),
                    goal_id: "a".to_owned(),
                    parent_id: Some("a".to_owned()),
                    discovered_by_ticket: None,
                    order: None,
                    status: MikadoNodeStatus::Pending,
                    active_ticket: None,
                    last_reverted_ticket: None,
                    tickets: Vec::new(),
                    created_at: "2026-12-19T00:00:01Z".to_owned(),
                    updated_at: "2026-12-19T00:00:01Z".to_owned(),
                    completed_at: None,
                },
                description: "B".to_owned(),
            },
        ];
        let err = build_goal_graph(&nodes, "a").unwrap_err();
        assert_eq!(err.code, ToolErrorCode::InvalidData);
    }

    #[test]
    fn prerequisite_insertion_order_is_preserved_across_children_and_advancement() {
        let repo = TempRepo::new("prereq-order");
        let goal = match dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: repo.root(),
                description: "Root goal".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };
        let goal_id = goal.goal_id;

        let expected: Vec<String> = (0..6).map(|i| format!("step {i}")).collect();
        let after_add = match dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                parent_node_id: goal_id.clone(),
                prerequisites: expected
                    .iter()
                    .map(|desc| MikadoPrerequisiteSpec {
                        description: desc.clone(),
                    })
                    .collect(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::AddPrerequisites(g) => g,
            other => panic!("expected AddPrerequisites, got {other:?}"),
        };

        let root_node = after_add.nodes.iter().find(|n| n.id == goal_id).unwrap();
        let actual_descs: Vec<String> = root_node
            .children
            .iter()
            .map(|cid| {
                after_add
                    .nodes
                    .iter()
                    .find(|n| &n.id == cid)
                    .unwrap()
                    .description
                    .clone()
            })
            .collect();
        assert_eq!(actual_descs, expected);

        let mut graph = after_add;
        for (idx, exp_desc) in expected.iter().enumerate() {
            let active_id = match &graph.loop_state {
                MikadoLoopState::Planning { node_id, .. } => node_id.clone(),
                other => panic!("expected Planning at step {idx}, got {other:?}"),
            };
            let active_desc = graph
                .nodes
                .iter()
                .find(|n| n.id == active_id)
                .unwrap()
                .description
                .clone();
            assert_eq!(&active_desc, exp_desc);

            let exp = match dispatch(
                Role::Requester,
                &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                    root: repo.root(),
                    goal_id: goal_id.clone(),
                    node_id: active_id.clone(),
                    subject: format!("Do {exp_desc}"),
                    rationale: "Order test.".to_owned(),
                    tool_call: None,
                    predicted_outcome: "Step done.".to_owned(),
                    model: None,
                }),
            )
            .unwrap()
            {
                MikadoOutput::StartExperiment(out) => out,
                other => panic!("expected StartExperiment, got {other:?}"),
            };
            ticket::dispatch(
                Role::ToolExecutor,
                &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                    root: repo.root(),
                    id: exp.ticket.id.clone(),
                    execution_summary: "ok".to_owned(),
                }),
            )
            .unwrap();
            ticket::dispatch(
                Role::Verifier,
                &TicketAction::Keep(TicketKeepArgs {
                    root: repo.root(),
                    id: exp.ticket.id.clone(),
                    observed_outcome: "ok".to_owned(),
                }),
            )
            .unwrap();
            let synced = sync_active_experiment(&repo.path).unwrap().unwrap();
            graph = match dispatch(
                Role::Human,
                &MikadoAction::Get(MikadoGetArgs {
                    root: repo.root(),
                    goal_id: goal_id.clone(),
                }),
            )
            .unwrap()
            {
                MikadoOutput::Get(g) => g,
                other => panic!("expected Get, got {other:?}"),
            };
            assert_eq!(synced.node_id, active_id);
        }
        assert_eq!(
            graph.loop_state,
            MikadoLoopState::Planning {
                goal_id: goal_id.clone(),
                node_id: goal_id,
            }
        );
    }

    #[test]
    fn mikado_discovers_prerequisites_while_revert_requested_then_reverts_cleanly() {
        let repo = TempRepo::new("discover-before-revert");
        let goal = match dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: repo.root(),
                description: "Root goal needing prereq before revert".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };
        let goal_id = goal.goal_id;

        let exp = match dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
                subject: "Try broken change".to_owned(),
                rationale: "Leave broken file for prerequisite discovery.".to_owned(),
                tool_call: None,
                predicted_outcome: "Works cleanly".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };

        fs::write(repo.path.join("broken.txt"), "broken state\n").unwrap();
        ticket::commit_action(&repo.path, &exp.ticket.id).unwrap();
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: repo.root(),
                id: exp.ticket.id.clone(),
                execution_summary: "Wrote broken.txt".to_owned(),
            }),
        )
        .unwrap();
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: repo.root(),
                id: exp.ticket.id.clone(),
                observed_outcome: "broken.txt fails tests".to_owned(),
                failure_hypothesis: "Need helper first".to_owned(),
            }),
        )
        .unwrap();

        let synced = sync_active_experiment(&repo.path).unwrap().unwrap();
        assert_eq!(
            synced.loop_state,
            MikadoLoopState::DiscoveringPrerequisites {
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
                failed_ticket_id: exp.ticket.id.clone(),
            }
        );
        assert!(repo.path.join("broken.txt").exists());

        let after_prereqs = match dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                parent_node_id: goal_id.clone(),
                prerequisites: vec![MikadoPrerequisiteSpec {
                    description: "Create helper first".to_owned(),
                }],
            }),
        )
        .unwrap()
        {
            MikadoOutput::AddPrerequisites(g) => g,
            other => panic!("expected AddPrerequisites, got {other:?}"),
        };
        let child_id = match after_prereqs.loop_state {
            MikadoLoopState::Planning { node_id, .. } => node_id,
            other => panic!("expected Planning, got {other:?}"),
        };
        let child_view = after_prereqs
            .nodes
            .iter()
            .find(|n| n.id == child_id)
            .unwrap();
        assert_eq!(
            child_view.discovered_by_ticket.as_deref(),
            Some(exp.ticket.id.as_str())
        );

        let conflict = dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                node_id: child_id.clone(),
                subject: "Try child too early".to_owned(),
                rationale: "Should be blocked while RevertRequested exists.".to_owned(),
                tool_call: None,
                predicted_outcome: "Blocked".to_owned(),
                model: None,
            }),
        )
        .unwrap_err();
        assert_eq!(conflict.code, ToolErrorCode::Conflict);
        assert!(conflict.message.contains("awaiting revert"));

        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkReverted(TicketMarkRevertedArgs {
                root: repo.root(),
                id: exp.ticket.id.clone(),
                revert_summary: "Reverted broken.txt".to_owned(),
            }),
        )
        .unwrap();
        assert!(!repo.path.join("broken.txt").exists());

        let reloaded = match dispatch(
            Role::Human,
            &MikadoAction::Get(MikadoGetArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::Get(g) => g,
            other => panic!("expected Get, got {other:?}"),
        };
        let reloaded_child = reloaded.nodes.iter().find(|n| n.id == child_id).unwrap();
        assert_eq!(
            reloaded_child.discovered_by_ticket.as_deref(),
            Some(exp.ticket.id.as_str())
        );
        assert_eq!(
            reloaded.loop_state,
            MikadoLoopState::Planning {
                goal_id: goal_id.clone(),
                node_id: child_id.clone(),
            }
        );

        let with_planning_child = match dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: repo.root(),
                goal_id: goal_id.clone(),
                parent_node_id: child_id.clone(),
                prerequisites: vec![MikadoPrerequisiteSpec {
                    description: "Manual planning child".to_owned(),
                }],
            }),
        )
        .unwrap()
        {
            MikadoOutput::AddPrerequisites(g) => g,
            other => panic!("expected AddPrerequisites, got {other:?}"),
        };
        let grandchild_id = match with_planning_child.loop_state {
            MikadoLoopState::Planning { node_id, .. } => node_id,
            other => panic!("expected Planning, got {other:?}"),
        };
        let grandchild = with_planning_child
            .nodes
            .iter()
            .find(|n| n.id == grandchild_id)
            .unwrap();
        assert_eq!(grandchild.discovered_by_ticket, None);

        let started_child = dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: repo.root(),
                goal_id,
                node_id: grandchild_id,
                subject: "Start child after revert".to_owned(),
                rationale: "Revert is complete now.".to_owned(),
                tool_call: None,
                predicted_outcome: "Succeeds cleanly".to_owned(),
                model: None,
            }),
        );
        assert!(started_child.is_ok());
    }
}
