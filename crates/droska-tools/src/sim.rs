use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use droska_protocol::{
    Actor, Role, SimAction, SimEscalateGateFailureArgs, SimGetArgs, SimKeepArgs, SimListArgs,
    SimListOutput, SimMarkExecutedArgs, SimMarkGateFailedArgs, SimMarkRevertedArgs, SimOpenArgs,
    SimOutput, SimRequestRevertArgs, SimReviseArgs, SimStatus, SimSubjectSummary, SimTicket,
    SimToolCall, ToolError, ToolErrorCode,
};
use serde::{Deserialize, Serialize};

use crate::frontmatter::{
    generate_timestamp_hex_id, serialize_yaml_frontmatter, split_frontmatter, validate_slug_id,
};
use crate::{map_io_error, resolve_non_empty_path, sim_git};

pub use crate::sim_git::{
    ActionCommitInfo, ActionDiff, action_diff, commit_action, commit_action_since, head_sha,
    reset_to_commit, reset_worktree, resolve_git_root, uncommitted_diff, worktree_status,
};

const SIM_DIR_NAME: &str = ".sim";
const HEADING_RATIONALE: &str = "## Rationale";
const LEGACY_HEADING_PLANNED: &str = "## Planned Edit & Rationale";
const HEADING_TOOL_CALL: &str = "## Tool Call";
const HEADING_REVIEW_GATE: &str = "## Review Gate";
const HEADING_PREDICTED: &str = "## Predicted Outcome";
const HEADING_GATE_FAILURE: &str = "## Gate Failure";
const HEADING_EXECUTION: &str = "## Execution Summary";
const HEADING_OBSERVED: &str = "## Observed Outcome";
const HEADING_FAILURE_HYPOTHESIS: &str = "## Failure Hypothesis";
const HEADING_REVERT: &str = "## Revert Summary";
const MAX_ID_ATTEMPTS: usize = 8;

fn is_zero(v: &usize) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SimFrontmatter {
    id: String,
    #[serde(default)]
    parents: Vec<String>,
    status: SimStatus,
    #[serde(alias = "root_cause")]
    subject: String,
    actor: Actor,
    #[serde(default)]
    model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executed_by: Option<Actor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    verified_by: Option<Actor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reverted_by: Option<Actor>,
    created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executed_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    revert_requested_at: Option<String>,
    #[serde(default)]
    closed_at: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    gate_revisions: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    max_gate_revisions: usize,
}

#[derive(Debug, Clone)]
struct StoredTicket {
    file_path: PathBuf,
    frontmatter: SimFrontmatter,
    rationale: String,
    tool_call: Option<SimToolCall>,
    review_gate: Option<SimToolCall>,
    predicted_outcome: String,
    last_gate_failure: Option<String>,
    execution_summary: Option<String>,
    observed_outcome: Option<String>,
    failure_hypothesis: Option<String>,
    revert_summary: Option<String>,
}

impl StoredTicket {
    fn to_sim_ticket(&self, children_map: &HashMap<String, Vec<String>>) -> SimTicket {
        let children = children_map
            .get(&self.frontmatter.id)
            .cloned()
            .unwrap_or_default();
        let is_tip = children.is_empty();
        SimTicket {
            id: self.frontmatter.id.clone(),
            file_path: self.file_path.to_string_lossy().into_owned(),
            parents: self.frontmatter.parents.clone(),
            children,
            is_tip,
            status: self.frontmatter.status,
            subject: self.frontmatter.subject.clone(),
            actor: self.frontmatter.actor,
            model: self.frontmatter.model.clone(),
            executed_by: self.frontmatter.executed_by,
            verified_by: self.frontmatter.verified_by,
            reverted_by: self.frontmatter.reverted_by,
            created_at: self.frontmatter.created_at.clone(),
            executed_at: self.frontmatter.executed_at.clone(),
            revert_requested_at: self.frontmatter.revert_requested_at.clone(),
            closed_at: self.frontmatter.closed_at.clone(),
            rationale: self.rationale.clone(),
            tool_call: self.tool_call.clone(),
            review_gate: self.review_gate.clone(),
            gate_revisions: self.frontmatter.gate_revisions,
            max_gate_revisions: self.frontmatter.max_gate_revisions,
            last_gate_failure: self.last_gate_failure.clone(),
            predicted_outcome: self.predicted_outcome.clone(),
            execution_summary: self.execution_summary.clone(),
            observed_outcome: self.observed_outcome.clone(),
            failure_hypothesis: self.failure_hypothesis.clone(),
            revert_summary: self.revert_summary.clone(),
        }
    }
}

/// Return whether `role` is authorized to execute `action`.
pub fn is_allowed(role: Role, action: &SimAction) -> bool {
    match role {
        Role::Human => true,
        Role::Requester => matches!(
            action,
            SimAction::Open(_)
                | SimAction::Revise(_)
                | SimAction::EscalateGateFailure(_)
                | SimAction::Get(_)
                | SimAction::List(_)
        ),
        Role::ToolExecutor => matches!(
            action,
            SimAction::MarkExecuted(_)
                | SimAction::MarkGateFailed(_)
                | SimAction::MarkReverted(_)
                | SimAction::Get(_)
                | SimAction::List(_)
        ),
        Role::Verifier => matches!(
            action,
            SimAction::Keep(_)
                | SimAction::RequestRevert(_)
                | SimAction::Get(_)
                | SimAction::List(_)
        ),
    }
}

/// Dispatch a role-gated SIM runtime action outside the agent tool registry.
pub fn dispatch(role: Role, action: &SimAction) -> Result<SimOutput, ToolError> {
    if !is_allowed(role, action) {
        return Err(ToolError {
            code: ToolErrorCode::PermissionDenied,
            message: format!(
                "role {:?} is not permitted to perform SIM action {}",
                role,
                action.name()
            ),
        });
    }

    let actor = role.actor();
    match action {
        SimAction::Open(args) => sim_open(actor, args).map(SimOutput::Open),
        SimAction::MarkGateFailed(args) => {
            sim_mark_gate_failed(actor, args).map(SimOutput::MarkGateFailed)
        }
        SimAction::Revise(args) => sim_revise(actor, args).map(SimOutput::Revise),
        SimAction::EscalateGateFailure(args) => {
            sim_escalate_gate_failure(actor, args).map(SimOutput::EscalateGateFailure)
        }
        SimAction::MarkExecuted(args) => sim_mark_executed(actor, args).map(SimOutput::MarkExecuted),
        SimAction::Keep(args) => sim_keep(actor, args).map(SimOutput::Keep),
        SimAction::RequestRevert(args) => {
            sim_request_revert(actor, args).map(SimOutput::RequestRevert)
        }
        SimAction::MarkReverted(args) => sim_mark_reverted(actor, args).map(SimOutput::MarkReverted),
        SimAction::Get(args) => sim_get(args).map(SimOutput::Get),
        SimAction::List(args) => sim_list(args).map(SimOutput::List),
    }
}

pub fn sim_open(actor: Actor, args: &SimOpenArgs) -> Result<SimTicket, ToolError> {
    let subject = require_non_blank("subject", &args.subject)?;
    let rationale = require_non_blank("rationale", &args.rationale)?;
    let predicted_outcome = require_non_blank("predicted_outcome", &args.predicted_outcome)?;
    let tool_call = match &args.tool_call {
        Some(tc) => {
            let tool = require_non_blank("tool_call.tool", &tc.tool)?;
            Some(SimToolCall {
                tool,
                args: tc.args.clone(),
            })
        }
        None => None,
    };
    let model = args
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    sim_git::require_clean_worktree(&repo_root, "opening a SIM ticket")?;

    let sim_dir = repo_root.join(SIM_DIR_NAME);
    let existing = load_all_tickets(&sim_dir)?;
    let (_, tips) = build_dag(&existing);
    let (review_gate, max_gate_revisions) = crate::repo_config::load_repo_config(&repo_root)?
        .and_then(|c| c.review_gate)
        .map(|g| {
            let max_rev = g.resolved_max_revisions();
            (Some(g.to_sim_tool_call()), max_rev)
        })
        .unwrap_or((None, 0));

    let parents = match &args.parents {
        None => tips,
        Some(explicit) => {
            let known: HashSet<&str> = existing
                .iter()
                .map(|t| t.frontmatter.id.as_str())
                .collect();
            let mut seen = HashSet::new();
            let mut resolved = Vec::with_capacity(explicit.len());
            for raw_id in explicit {
                let id = raw_id.trim();
                validate_ticket_id(id)?;
                if !seen.insert(id.to_owned()) {
                    return Err(ToolError {
                        code: ToolErrorCode::InvalidInput,
                        message: format!("duplicate parent ticket id: {id}"),
                    });
                }
                if !known.contains(id) {
                    return Err(ToolError {
                        code: ToolErrorCode::NotFound,
                        message: format!("parent SIM ticket not found: {id}"),
                    });
                }
                resolved.push(id.to_owned());
            }
            resolved
        }
    };

    fs::create_dir_all(&sim_dir).map_err(|err| map_io_error(err, &sim_dir))?;

    let now = jiff::Timestamp::now();
    let id_ts = now.strftime("%Y%m%dT%H%M%SZ").to_string();
    let created_at = now.strftime("%Y-%m-%dT%H:%M:%SZ").to_string();

    for _ in 0..MAX_ID_ATTEMPTS {
        let id = generate_timestamp_hex_id(&id_ts, "ticket")?;
        let file_path = sim_dir.join(format!("{id}.md"));

        let stored = StoredTicket {
            file_path: file_path.clone(),
            frontmatter: SimFrontmatter {
                id: id.clone(),
                parents: parents.clone(),
                status: SimStatus::Open,
                subject: subject.clone(),
                actor,
                model: model.clone(),
                executed_by: None,
                verified_by: None,
                reverted_by: None,
                created_at: created_at.clone(),
                executed_at: None,
                revert_requested_at: None,
                closed_at: None,
                gate_revisions: 0,
                max_gate_revisions,
            },
            rationale: rationale.clone(),
            tool_call: tool_call.clone(),
            review_gate: review_gate.clone(),
            predicted_outcome: predicted_outcome.clone(),
            last_gate_failure: None,
            execution_summary: None,
            observed_outcome: None,
            failure_hypothesis: None,
            revert_summary: None,
        };

        let rendered = render_ticket_markdown(&stored)?;
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&file_path)
        {
            Ok(mut file) => {
                file.write_all(rendered.as_bytes())
                    .and_then(|()| file.sync_all())
                    .map_err(|err| map_io_error(err, &file_path))?;
                if let Err(err) = sim_git::commit_open(&repo_root, &id, &subject, &rationale) {
                    let rel_sim_path = format!("{SIM_DIR_NAME}/{id}.md");
                    let _ = sim_git::unstage_path(&repo_root, &rel_sim_path);
                    let _ = fs::remove_file(&file_path);
                    return Err(err);
                }
                return Ok(SimTicket {
                    id,
                    file_path: file_path.to_string_lossy().into_owned(),
                    parents,
                    children: Vec::new(),
                    is_tip: true,
                    status: SimStatus::Open,
                    subject,
                    actor,
                    model,
                    executed_by: None,
                    verified_by: None,
                    reverted_by: None,
                    created_at,
                    executed_at: None,
                    revert_requested_at: None,
                    closed_at: None,
                    rationale,
                    tool_call,
                    review_gate,
                    gate_revisions: 0,
                    max_gate_revisions,
                    last_gate_failure: None,
                    predicted_outcome,
                    execution_summary: None,
                    observed_outcome: None,
                    failure_hypothesis: None,
                    revert_summary: None,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(map_io_error(err, &file_path)),
        }
    }

    Err(ToolError {
        code: ToolErrorCode::IoError,
        message: "failed to allocate a unique SIM ticket id".to_owned(),
    })
}

struct LoadedTicket {
    repo_root: PathBuf,
    sim_dir: PathBuf,
    children_map: HashMap<String, Vec<String>>,
    ticket: StoredTicket,
}

fn load_ticket_for_transition(root: &str, raw_id: &str) -> Result<LoadedTicket, ToolError> {
    let id = raw_id.trim();
    validate_ticket_id(id)?;

    let requested_root = resolve_repo_root(root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root)?;
    let sim_dir = repo_root.join(SIM_DIR_NAME);
    let tickets = load_all_tickets(&sim_dir)?;
    let (children_map, _) = build_dag(&tickets);

    let ticket = tickets
        .into_iter()
        .find(|t| t.frontmatter.id == id)
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("SIM ticket not found: {id}"),
        })?;

    Ok(LoadedTicket {
        repo_root,
        sim_dir,
        children_map,
        ticket,
    })
}

fn expect_status(ticket: &StoredTicket, expected: SimStatus, action: &str) -> Result<(), ToolError> {
    if ticket.frontmatter.status != expected {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!(
                "SIM ticket {} cannot {action} from status {:?} (expected {:?})",
                ticket.frontmatter.id, ticket.frontmatter.status, expected
            ),
        });
    }
    Ok(())
}

pub(crate) fn now_utc() -> String {
    jiff::Timestamp::now()
        .strftime("%Y-%m-%dT%H:%M:%SZ")
        .to_string()
}

pub(crate) fn write_rendered_atomic(
    sim_dir: &Path,
    id: &str,
    file_path: &Path,
    rendered: &str,
) -> Result<(), ToolError> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = sim_dir.join(format!(".{id}.tmp.{}.{seq}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        tmp_file.write_all(rendered.as_bytes())?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, file_path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(map_io_error(err, file_path));
    }
    Ok(())
}

fn write_ticket_atomic(sim_dir: &Path, ticket: &StoredTicket) -> Result<(), ToolError> {
    let rendered = render_ticket_markdown(ticket)?;
    write_rendered_atomic(
        sim_dir,
        &ticket.frontmatter.id,
        &ticket.file_path,
        &rendered,
    )
}

pub fn sim_mark_gate_failed(
    _actor: Actor,
    args: &SimMarkGateFailedArgs,
) -> Result<SimTicket, ToolError> {
    let gate_failure = require_non_blank("gate_failure", &args.gate_failure)?;
    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(&loaded.ticket, SimStatus::Open, "sim_mark_gate_failed")?;
    sim_git::require_clean_worktree(&loaded.repo_root, "marking SIM ticket gate_failed")?;

    let id = loaded.ticket.frontmatter.id.clone();
    let open_commit = sim_git::find_open_commit(&loaded.repo_root, &id)?;

    loaded.ticket.frontmatter.status = SimStatus::GateFailed;
    loaded.ticket.last_gate_failure = Some(gate_failure);

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    let rel_sim_path = format!(".sim/{id}.md");
    sim_git::stage_path(&loaded.repo_root, &rel_sim_path)?;
    sim_git::commit_fixup(&loaded.repo_root, &open_commit, &id, "gate_failed", false, &[])?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_revise(_actor: Actor, args: &SimReviseArgs) -> Result<SimTicket, ToolError> {
    let tool = require_non_blank("tool_call.tool", &args.tool_call.tool)?;
    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(&loaded.ticket, SimStatus::GateFailed, "sim_revise")?;
    sim_git::require_clean_worktree(&loaded.repo_root, "revising a SIM ticket")?;

    let id = loaded.ticket.frontmatter.id.clone();
    let open_commit = sim_git::find_open_commit(&loaded.repo_root, &id)?;

    if let Some(subj) = args.subject.as_deref() {
        loaded.ticket.frontmatter.subject = require_non_blank("subject", subj)?;
    }
    if let Some(rat) = args.rationale.as_deref() {
        loaded.ticket.rationale = require_non_blank("rationale", rat)?;
    }
    if let Some(pred) = args.predicted_outcome.as_deref() {
        loaded.ticket.predicted_outcome = require_non_blank("predicted_outcome", pred)?;
    }
    loaded.ticket.tool_call = Some(SimToolCall {
        tool,
        args: args.tool_call.args.clone(),
    });
    loaded.ticket.frontmatter.status = SimStatus::Open;
    loaded.ticket.frontmatter.gate_revisions += 1;
    loaded.ticket.last_gate_failure = None;

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    let rel_sim_path = format!(".sim/{id}.md");
    sim_git::stage_path(&loaded.repo_root, &rel_sim_path)?;
    sim_git::commit_fixup(&loaded.repo_root, &open_commit, &id, "revised", false, &[])?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_escalate_gate_failure(
    actor: Actor,
    args: &SimEscalateGateFailureArgs,
) -> Result<SimTicket, ToolError> {
    let failure_hypothesis = require_non_blank("failure_hypothesis", &args.failure_hypothesis)?;
    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(
        &loaded.ticket,
        SimStatus::GateFailed,
        "sim_escalate_gate_failure",
    )?;
    sim_git::require_clean_worktree(
        &loaded.repo_root,
        "escalating a gate-failed SIM ticket",
    )?;

    let id = loaded.ticket.frontmatter.id.clone();
    let open_commit = sim_git::find_open_commit(&loaded.repo_root, &id)?;
    let gate_failure = loaded
        .ticket
        .last_gate_failure
        .take()
        .unwrap_or_else(|| "Review gate failed.".to_owned());

    loaded.ticket.frontmatter.status = SimStatus::Reverted;
    loaded.ticket.frontmatter.reverted_by = Some(actor);
    loaded.ticket.frontmatter.closed_at = Some(now_utc());
    loaded.ticket.observed_outcome = Some(gate_failure);
    loaded.ticket.failure_hypothesis = Some(failure_hypothesis);
    loaded.ticket.revert_summary =
        Some("Worktree already clean after review gate failure.".to_owned());

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    let rel_sim_path = format!(".sim/{id}.md");
    sim_git::stage_path(&loaded.repo_root, &rel_sim_path)?;
    sim_git::commit_fixup(&loaded.repo_root, &open_commit, &id, "reverted", false, &[])?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_mark_executed(actor: Actor, args: &SimMarkExecutedArgs) -> Result<SimTicket, ToolError> {
    let summary = require_non_blank("execution_summary", &args.execution_summary)?;
    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(&loaded.ticket, SimStatus::Open, "sim_mark_executed")?;

    let id = loaded.ticket.frontmatter.id.clone();
    let open_commit = sim_git::find_open_commit(&loaded.repo_root, &id)?;
    let commits = sim_git::ticket_commits_since(&loaded.repo_root, &open_commit)?;
    let has_action_commit = commits.iter().any(|c| {
        c.ticket_id.as_deref() == Some(id.as_str()) && c.phase.as_deref() == Some("action")
    });
    if !has_action_commit {
        sim_git::commit_action(&loaded.repo_root, &id)?;
    } else {
        sim_git::require_clean_worktree(&loaded.repo_root, "marking SIM ticket executed")?;
    }

    loaded.ticket.frontmatter.status = SimStatus::AwaitingVerification;
    loaded.ticket.frontmatter.executed_by = Some(actor);
    loaded.ticket.frontmatter.executed_at = Some(now_utc());
    loaded.ticket.execution_summary = Some(summary);

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    let rel_sim_path = format!(".sim/{id}.md");
    sim_git::stage_path(&loaded.repo_root, &rel_sim_path)?;
    sim_git::commit_fixup(&loaded.repo_root, &open_commit, &id, "executed", false, &[])?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_keep(actor: Actor, args: &SimKeepArgs) -> Result<SimTicket, ToolError> {
    let observed_outcome = require_non_blank("observed_outcome", &args.observed_outcome)?;
    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(
        &loaded.ticket,
        SimStatus::AwaitingVerification,
        "sim_keep",
    )?;
    sim_git::require_clean_worktree(&loaded.repo_root, "keeping a SIM ticket")?;

    let id = loaded.ticket.frontmatter.id.clone();
    let open_commit = sim_git::find_open_commit(&loaded.repo_root, &id)?;

    loaded.ticket.frontmatter.status = SimStatus::Kept;
    loaded.ticket.frontmatter.verified_by = Some(actor);
    loaded.ticket.frontmatter.closed_at = Some(now_utc());
    loaded.ticket.observed_outcome = Some(observed_outcome);

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    let rel_sim_path = format!(".sim/{id}.md");
    sim_git::stage_path(&loaded.repo_root, &rel_sim_path)?;
    sim_git::commit_fixup(&loaded.repo_root, &open_commit, &id, "kept", false, &[])?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_request_revert(
    actor: Actor,
    args: &SimRequestRevertArgs,
) -> Result<SimTicket, ToolError> {
    let observed_outcome = require_non_blank("observed_outcome", &args.observed_outcome)?;
    let failure_hypothesis = require_non_blank("failure_hypothesis", &args.failure_hypothesis)?;
    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(
        &loaded.ticket,
        SimStatus::AwaitingVerification,
        "sim_request_revert",
    )?;
    sim_git::require_clean_worktree(&loaded.repo_root, "requesting SIM ticket revert")?;

    let id = loaded.ticket.frontmatter.id.clone();
    let open_commit = sim_git::find_open_commit(&loaded.repo_root, &id)?;

    loaded.ticket.frontmatter.status = SimStatus::RevertRequested;
    loaded.ticket.frontmatter.verified_by = Some(actor);
    loaded.ticket.frontmatter.revert_requested_at = Some(now_utc());
    loaded.ticket.observed_outcome = Some(observed_outcome);
    loaded.ticket.failure_hypothesis = Some(failure_hypothesis);

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    let rel_sim_path = format!(".sim/{id}.md");
    sim_git::stage_path(&loaded.repo_root, &rel_sim_path)?;
    sim_git::commit_fixup(
        &loaded.repo_root,
        &open_commit,
        &id,
        "revert_requested",
        false,
        &[&rel_sim_path],
    )?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_mark_reverted(actor: Actor, args: &SimMarkRevertedArgs) -> Result<SimTicket, ToolError> {
    let revert_summary = require_non_blank("revert_summary", &args.revert_summary)?;
    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(&repo_root)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(
        &loaded.ticket,
        SimStatus::RevertRequested,
        "sim_mark_reverted",
    )?;
    sim_git::require_clean_worktree(&loaded.repo_root, "marking SIM ticket reverted")?;

    let id = loaded.ticket.frontmatter.id.clone();
    let open_commit = sim_git::find_open_commit(&loaded.repo_root, &id)?;

    loaded.ticket.frontmatter.status = SimStatus::Reverted;
    loaded.ticket.frontmatter.reverted_by = Some(actor);
    loaded.ticket.frontmatter.closed_at = Some(now_utc());
    loaded.ticket.revert_summary = Some(revert_summary);

    let rendered = render_ticket_markdown(&loaded.ticket)?;
    sim_git::reset_to_open_commit(&loaded.repo_root, &open_commit, &id)?;
    write_rendered_atomic(&loaded.sim_dir, &id, &loaded.ticket.file_path, &rendered)?;

    let rel_sim_path = format!(".sim/{id}.md");
    sim_git::stage_path(&loaded.repo_root, &rel_sim_path)?;
    sim_git::commit_fixup(&loaded.repo_root, &open_commit, &id, "reverted", false, &[])?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_get(args: &SimGetArgs) -> Result<SimTicket, ToolError> {
    let id = args.id.trim();
    validate_ticket_id(id)?;

    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root).unwrap_or(requested_root);
    let _state_lock = crate::repo_lock::try_lock_state_if_git(&repo_root);
    let sim_dir = repo_root.join(SIM_DIR_NAME);
    let tickets = load_all_tickets(&sim_dir)?;
    let (children_map, _) = build_dag(&tickets);

    tickets
        .iter()
        .find(|t| t.frontmatter.id == id)
        .map(|t| t.to_sim_ticket(&children_map))
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("SIM ticket not found: {id}"),
        })
}

pub fn sim_list(args: &SimListArgs) -> Result<SimListOutput, ToolError> {
    let requested_root = resolve_repo_root(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&requested_root).unwrap_or(requested_root);
    let _state_lock = crate::repo_lock::try_lock_state_if_git(&repo_root);
    let sim_dir = repo_root.join(SIM_DIR_NAME);
    let all_tickets = load_all_tickets(&sim_dir)?;
    let total_tickets = all_tickets.len();
    let (children_map, tips) = build_dag(&all_tickets);

    let mut subject_counts: BTreeMap<String, usize> = BTreeMap::new();
    for ticket in &all_tickets {
        *subject_counts
            .entry(ticket.frontmatter.subject.clone())
            .or_insert(0) += 1;
    }
    let mut subjects: Vec<SimSubjectSummary> = subject_counts
        .into_iter()
        .map(|(subject, count)| SimSubjectSummary { subject, count })
        .collect();
    subjects.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.subject.to_lowercase().cmp(&b.subject.to_lowercase()))
            .then_with(|| a.subject.cmp(&b.subject))
    });

    let subject_filter = args
        .subject
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);
    let query_filter = args
        .query
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    let mut tickets: Vec<SimTicket> = all_tickets
        .iter()
        .filter(|ticket| {
            if let Some(status) = args.status
                && ticket.frontmatter.status != status
            {
                return false;
            }
            if let Some(actor) = args.actor
                && ticket.frontmatter.actor != actor
            {
                return false;
            }
            if let Some(subj) = &subject_filter
                && !ticket.frontmatter.subject.to_lowercase().contains(subj)
            {
                return false;
            }
            if let Some(q) = &query_filter {
                let tool_call_match = ticket.tool_call.as_ref().is_some_and(|tc| {
                    tc.tool.to_lowercase().contains(q)
                        || serde_json::to_string(&tc.args)
                            .is_ok_and(|s| s.to_lowercase().contains(q))
                });
                let matches_any = ticket.frontmatter.id.to_lowercase().contains(q)
                    || ticket.frontmatter.subject.to_lowercase().contains(q)
                    || ticket.rationale.to_lowercase().contains(q)
                    || tool_call_match
                    || ticket.review_gate.as_ref().is_some_and(|g| {
                        g.tool.to_lowercase().contains(q)
                            || serde_json::to_string(&g.args)
                                .is_ok_and(|s| s.to_lowercase().contains(q))
                    })
                    || ticket
                        .last_gate_failure
                        .as_deref()
                        .is_some_and(|gf| gf.to_lowercase().contains(q))
                    || ticket.predicted_outcome.to_lowercase().contains(q)
                    || ticket
                        .execution_summary
                        .as_deref()
                        .is_some_and(|exec| exec.to_lowercase().contains(q))
                    || ticket
                        .observed_outcome
                        .as_deref()
                        .is_some_and(|obs| obs.to_lowercase().contains(q))
                    || ticket
                        .failure_hypothesis
                        .as_deref()
                        .is_some_and(|hyp| hyp.to_lowercase().contains(q))
                    || ticket
                        .revert_summary
                        .as_deref()
                        .is_some_and(|rev| rev.to_lowercase().contains(q))
                    || ticket
                        .frontmatter
                        .model
                        .as_deref()
                        .is_some_and(|m| m.to_lowercase().contains(q));
                if !matches_any {
                    return false;
                }
            }
            true
        })
        .map(|ticket| ticket.to_sim_ticket(&children_map))
        .collect();

    tickets.sort_by(|a, b| b.id.cmp(&a.id));

    Ok(SimListOutput {
        root: repo_root.to_string_lossy().into_owned(),
        sim_dir: sim_dir.to_string_lossy().into_owned(),
        total_tickets,
        tips,
        subjects,
        tickets,
    })
}

pub(crate) fn require_non_blank(field: &str, value: &str) -> Result<String, ToolError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("{field} must not be empty"),
        });
    }
    Ok(trimmed.to_owned())
}

fn validate_ticket_id(id: &str) -> Result<(), ToolError> {
    validate_slug_id(id, "SIM ticket")
}

pub(crate) fn resolve_repo_root(root: &str) -> Result<PathBuf, ToolError> {
    let raw = resolve_non_empty_path(root)?;
    let meta = fs::metadata(&raw).map_err(|err| map_io_error(err, &raw))?;
    if !meta.is_dir() {
        return Err(ToolError {
            code: ToolErrorCode::NotADirectory,
            message: format!("not a directory: {}", raw.display()),
        });
    }
    fs::canonicalize(&raw).map_err(|err| map_io_error(err, &raw))
}

fn load_all_tickets(sim_dir: &Path) -> Result<Vec<StoredTicket>, ToolError> {
    if !sim_dir.exists() {
        return Ok(Vec::new());
    }

    let read_dir = fs::read_dir(sim_dir).map_err(|err| map_io_error(err, sim_dir))?;
    let mut tickets = Vec::new();

    for entry_res in read_dir {
        let entry = entry_res.map_err(|err| map_io_error(err, sim_dir))?;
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
        tickets.push(parse_ticket_markdown(expected_id, &path, &raw)?);
    }

    tickets.sort_by(|a, b| a.frontmatter.id.cmp(&b.frontmatter.id));
    Ok(tickets)
}

fn build_dag(tickets: &[StoredTicket]) -> (HashMap<String, Vec<String>>, Vec<String>) {
    let mut children_map: HashMap<String, Vec<String>> = HashMap::new();
    for ticket in tickets {
        for parent in &ticket.frontmatter.parents {
            children_map
                .entry(parent.clone())
                .or_default()
                .push(ticket.frontmatter.id.clone());
        }
    }
    for children in children_map.values_mut() {
        children.sort();
    }

    let mut tips: Vec<String> = tickets
        .iter()
        .filter(|t| !children_map.contains_key(&t.frontmatter.id))
        .map(|t| t.frontmatter.id.clone())
        .collect();
    tips.sort();

    (children_map, tips)
}

fn render_ticket_markdown(ticket: &StoredTicket) -> Result<String, ToolError> {
    let yaml = serialize_yaml_frontmatter(&ticket.frontmatter, "SIM")?;

    let mut out = String::new();
    out.push_str("---\n");
    out.push_str(&yaml);
    out.push_str("\n---\n\n");
    out.push_str(HEADING_RATIONALE);
    out.push_str("\n\n");
    out.push_str(&sanitize_markdown_section(ticket.rationale.trim()));
    out.push('\n');
    if let Some(tc) = &ticket.tool_call {
        let tc_json = serde_json::to_string_pretty(tc).map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to serialize SIM tool_call: {err}"),
        })?;
        out.push('\n');
        out.push_str(HEADING_TOOL_CALL);
        out.push_str("\n\n```json\n");
        out.push_str(&tc_json);
        out.push_str("\n```\n");
    }
    if let Some(gate) = &ticket.review_gate {
        let gate_json = serde_json::to_string_pretty(gate).map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to serialize SIM review_gate: {err}"),
        })?;
        out.push('\n');
        out.push_str(HEADING_REVIEW_GATE);
        out.push_str("\n\n```json\n");
        out.push_str(&gate_json);
        out.push_str("\n```\n");
    }
    out.push('\n');
    out.push_str(HEADING_PREDICTED);
    out.push_str("\n\n");
    out.push_str(&sanitize_markdown_section(ticket.predicted_outcome.trim()));
    out.push('\n');
    if let Some(gate_failure) = ticket
        .last_gate_failure
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push('\n');
        out.push_str(HEADING_GATE_FAILURE);
        out.push_str("\n\n");
        out.push_str(&sanitize_markdown_section(gate_failure));
        out.push('\n');
    }
    if let Some(execution) = ticket
        .execution_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push('\n');
        out.push_str(HEADING_EXECUTION);
        out.push_str("\n\n");
        out.push_str(&sanitize_markdown_section(execution));
        out.push('\n');
    }
    out.push('\n');
    out.push_str(HEADING_OBSERVED);
    out.push('\n');
    if let Some(observed) = ticket
        .observed_outcome
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push('\n');
        out.push_str(&sanitize_markdown_section(observed));
        out.push('\n');
    }
    if let Some(hypothesis) = ticket
        .failure_hypothesis
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push('\n');
        out.push_str(HEADING_FAILURE_HYPOTHESIS);
        out.push_str("\n\n");
        out.push_str(&sanitize_markdown_section(hypothesis));
        out.push('\n');
    }
    if let Some(revert_summary) = ticket
        .revert_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push('\n');
        out.push_str(HEADING_REVERT);
        out.push_str("\n\n");
        out.push_str(&sanitize_markdown_section(revert_summary));
        out.push('\n');
    }

    parse_ticket_markdown(&ticket.frontmatter.id, &ticket.file_path, &out)?;
    Ok(out)
}

fn parse_ticket_markdown(
    expected_id: &str,
    file_path: &Path,
    raw: &str,
) -> Result<StoredTicket, ToolError> {
    let (yaml_str, body_lines) = split_frontmatter(file_path, raw)?;

    let frontmatter: SimFrontmatter = serde_saphyr::from_str(&yaml_str).map_err(|err| ToolError {
        code: ToolErrorCode::InvalidData,
        message: format!("{}: invalid SIM frontmatter: {err}", file_path.display()),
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

    #[derive(Clone, Copy)]
    enum Section {
        Rationale,
        ToolCall,
        ReviewGate,
        Predicted,
        GateFailure,
        Execution,
        Observed,
        FailureHypothesis,
        Revert,
    }

    let mut current: Option<Section> = None;
    let mut saw_rationale = false;
    let mut saw_tool_call = false;
    let mut saw_review_gate = false;
    let mut saw_predicted = false;
    let mut saw_gate_failure = false;
    let mut saw_execution = false;
    let mut saw_observed = false;
    let mut saw_failure_hypothesis = false;
    let mut saw_revert = false;
    let mut rationale_lines = Vec::new();
    let mut tool_call_lines = Vec::new();
    let mut review_gate_lines = Vec::new();
    let mut predicted_lines = Vec::new();
    let mut gate_failure_lines = Vec::new();
    let mut execution_lines = Vec::new();
    let mut observed_lines = Vec::new();
    let mut hypothesis_lines = Vec::new();
    let mut revert_lines = Vec::new();

    let mut open_fence: Option<(char, usize)> = None;

    for &line in &body_lines {
        if let Some((ch, min_len)) = open_fence {
            if is_fence_close(line, ch, min_len) {
                open_fence = None;
            }
        } else if line == HEADING_RATIONALE || line == LEGACY_HEADING_PLANNED {
            current = Some(Section::Rationale);
            saw_rationale = true;
            continue;
        } else if line == HEADING_TOOL_CALL {
            current = Some(Section::ToolCall);
            saw_tool_call = true;
            continue;
        } else if line == HEADING_REVIEW_GATE {
            current = Some(Section::ReviewGate);
            saw_review_gate = true;
            continue;
        } else if line == HEADING_PREDICTED {
            current = Some(Section::Predicted);
            saw_predicted = true;
            continue;
        } else if line == HEADING_GATE_FAILURE {
            current = Some(Section::GateFailure);
            saw_gate_failure = true;
            continue;
        } else if line == HEADING_EXECUTION {
            current = Some(Section::Execution);
            saw_execution = true;
            continue;
        } else if line == HEADING_OBSERVED {
            current = Some(Section::Observed);
            saw_observed = true;
            continue;
        } else if line == HEADING_FAILURE_HYPOTHESIS {
            current = Some(Section::FailureHypothesis);
            saw_failure_hypothesis = true;
            continue;
        } else if line == HEADING_REVERT {
            current = Some(Section::Revert);
            saw_revert = true;
            continue;
        } else {
            open_fence = detect_fence_open(line);
        }

        match current {
            Some(Section::Rationale) => rationale_lines.push(line),
            Some(Section::ToolCall) => tool_call_lines.push(line),
            Some(Section::ReviewGate) => review_gate_lines.push(line),
            Some(Section::Predicted) => predicted_lines.push(line),
            Some(Section::GateFailure) => gate_failure_lines.push(line),
            Some(Section::Execution) => execution_lines.push(line),
            Some(Section::Observed) => observed_lines.push(line),
            Some(Section::FailureHypothesis) => hypothesis_lines.push(line),
            Some(Section::Revert) => revert_lines.push(line),
            None if !line.trim().is_empty() => {
                return Err(ToolError {
                    code: ToolErrorCode::InvalidData,
                    message: format!(
                        "{}: unexpected content before SIM headings",
                        file_path.display()
                    ),
                });
            }
            None => {}
        }
    }

    if !(saw_rationale && saw_predicted && saw_observed) {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("{}: missing required SIM Markdown sections", file_path.display()),
        });
    }

    let rationale = trim_section_lines(&rationale_lines);
    let predicted_outcome = trim_section_lines(&predicted_lines);
    if rationale.is_empty() || predicted_outcome.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!(
                "{}: rationale and predicted_outcome must not be empty",
                file_path.display()
            ),
        });
    }

    let tool_call_raw = trim_section_lines(&tool_call_lines);
    let tool_call = if tool_call_raw.is_empty() {
        if saw_tool_call {
            return Err(ToolError {
                code: ToolErrorCode::InvalidData,
                message: format!("{}: Tool Call section must not be empty", file_path.display()),
            });
        }
        None
    } else {
        let inner = unwrap_json_code_fence(&tool_call_raw);
        let tc: SimToolCall = serde_json::from_str(inner).map_err(|err| ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("{}: invalid Tool Call JSON: {err}", file_path.display()),
        })?;
        let tool = tc.tool.trim();
        if tool.is_empty() {
            return Err(ToolError {
                code: ToolErrorCode::InvalidData,
                message: format!("{}: tool_call.tool must not be empty", file_path.display()),
            });
        }
        Some(SimToolCall {
            tool: tool.to_owned(),
            args: tc.args,
        })
    };

    let review_gate_raw = trim_section_lines(&review_gate_lines);
    let review_gate = if review_gate_raw.is_empty() {
        if saw_review_gate {
            return Err(ToolError {
                code: ToolErrorCode::InvalidData,
                message: format!("{}: Review Gate section must not be empty", file_path.display()),
            });
        }
        None
    } else {
        let inner = unwrap_json_code_fence(&review_gate_raw);
        let tc: SimToolCall = serde_json::from_str(inner).map_err(|err| ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("{}: invalid Review Gate JSON: {err}", file_path.display()),
        })?;
        let tool = tc.tool.trim();
        if tool.is_empty() {
            return Err(ToolError {
                code: ToolErrorCode::InvalidData,
                message: format!("{}: review_gate.tool must not be empty", file_path.display()),
            });
        }
        Some(SimToolCall {
            tool: tool.to_owned(),
            args: tc.args,
        })
    };

    let gate_failure_str = trim_section_lines(&gate_failure_lines);
    let last_gate_failure = (!gate_failure_str.is_empty()).then_some(gate_failure_str);
    let has_gate_failure = saw_gate_failure || last_gate_failure.is_some();

    let execution_str = trim_section_lines(&execution_lines);
    let execution_summary = (!execution_str.is_empty()).then_some(execution_str);
    let observed_str = trim_section_lines(&observed_lines);
    let observed_outcome = (!observed_str.is_empty()).then_some(observed_str);
    let hypothesis_str = trim_section_lines(&hypothesis_lines);
    let failure_hypothesis = (!hypothesis_str.is_empty()).then_some(hypothesis_str);
    let revert_str = trim_section_lines(&revert_lines);
    let revert_summary = (!revert_str.is_empty()).then_some(revert_str);

    let has_execution = saw_execution || execution_summary.is_some();
    let has_hypothesis = saw_failure_hypothesis || failure_hypothesis.is_some();
    let has_revert = saw_revert || revert_summary.is_some();

    let invalid_reason = match frontmatter.status {
        SimStatus::Open => {
            (has_gate_failure
                || has_execution
                || observed_outcome.is_some()
                || has_hypothesis
                || has_revert)
                .then_some("open SIM ticket cannot contain gate failure, execution, observation, hypothesis, or revert sections")
        }
        SimStatus::GateFailed => {
            if last_gate_failure.is_none() {
                Some("gate_failed SIM ticket must include Gate Failure")
            } else if has_execution
                || observed_outcome.is_some()
                || has_hypothesis
                || has_revert
            {
                Some("gate_failed SIM ticket cannot contain execution, observation, hypothesis, or revert sections")
            } else {
                None
            }
        }
        SimStatus::AwaitingVerification => {
            if execution_summary.is_none() {
                Some("awaiting_verification SIM ticket must include Execution Summary")
            } else if observed_outcome.is_some() || has_hypothesis || has_revert {
                Some("awaiting_verification SIM ticket cannot contain observation, hypothesis, or revert sections")
            } else {
                None
            }
        }
        SimStatus::RevertRequested => {
            if execution_summary.is_none()
                || observed_outcome.is_none()
                || failure_hypothesis.is_none()
            {
                Some("revert_requested SIM ticket must include Execution Summary, Observed Outcome, and Failure Hypothesis")
            } else if has_revert {
                Some("revert_requested SIM ticket cannot contain Revert Summary")
            } else {
                None
            }
        }
        SimStatus::Kept => {
            if observed_outcome.is_none() {
                Some("kept SIM ticket must include Observed Outcome")
            } else if has_hypothesis || has_revert {
                Some("kept SIM ticket cannot include Failure Hypothesis or Revert Summary")
            } else {
                None
            }
        }
        SimStatus::Reverted => {
            if observed_outcome.is_none() || failure_hypothesis.is_none() {
                Some("reverted SIM ticket must include Observed Outcome and Failure Hypothesis")
            } else {
                None
            }
        }
    };

    if let Some(reason) = invalid_reason {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("{}: {reason}", file_path.display()),
        });
    }

    Ok(StoredTicket {
        file_path: file_path.to_path_buf(),
        frontmatter,
        rationale,
        tool_call,
        review_gate,
        predicted_outcome,
        last_gate_failure,
        execution_summary,
        observed_outcome,
        failure_hypothesis,
        revert_summary,
    })
}

fn unwrap_json_code_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    let lines: Vec<&str> = trimmed.lines().collect();
    if lines.len() >= 2
        && lines[0].trim_start().starts_with("```")
        && lines[lines.len() - 1].trim() == "```"
    {
        let first_nl = trimmed.find('\n').expect("multiline fence has newline");
        let last_nl = trimmed.rfind('\n').expect("multiline fence has closing newline");
        return trimmed[first_nl + 1..last_nl].trim();
    }
    trimmed
}

fn is_sim_heading(trimmed: &str) -> bool {
    matches!(
        trimmed,
        HEADING_RATIONALE
            | HEADING_TOOL_CALL
            | HEADING_REVIEW_GATE
            | HEADING_PREDICTED
            | HEADING_GATE_FAILURE
            | HEADING_EXECUTION
            | HEADING_OBSERVED
            | HEADING_FAILURE_HYPOTHESIS
            | HEADING_REVERT
    )
}

fn sanitize_markdown_section(text: &str) -> String {
    let mut out = Vec::new();
    let mut open_fence: Option<(char, usize)> = None;
    for line in text.lines() {
        if let Some((ch, min_len)) = open_fence {
            out.push(line.to_owned());
            if is_fence_close(line, ch, min_len) {
                open_fence = None;
            }
            continue;
        }
        if let Some(fence) = detect_fence_open(line) {
            open_fence = Some(fence);
            out.push(line.to_owned());
            continue;
        }
        if is_sim_heading(line.trim()) {
            out.push(format!("\\{line}"));
        } else {
            out.push(line.to_owned());
        }
    }
    if let Some((ch, len)) = open_fence {
        out.push(std::iter::repeat_n(ch, len).collect());
    }
    out.join("\n")
}

pub(crate) fn detect_fence_open(line: &str) -> Option<(char, usize)> {
    let lead = line.len() - line.trim_start_matches(' ').len();
    if lead > 3 {
        return None;
    }
    let trimmed = &line[lead..];
    if trimmed.starts_with("```") {
        let len = trimmed.bytes().take_while(|&b| b == b'`').count();
        if !trimmed[len..].contains('`') {
            return Some(('`', len));
        }
    } else if trimmed.starts_with("~~~") {
        let len = trimmed.bytes().take_while(|&b| b == b'~').count();
        return Some(('~', len));
    }
    None
}

pub(crate) fn is_fence_close(line: &str, ch: char, min_len: usize) -> bool {
    let lead = line.len() - line.trim_start_matches(' ').len();
    if lead > 3 {
        return false;
    }
    let trimmed = &line[lead..];
    let len = trimmed.bytes().take_while(|&b| b == ch as u8).count();
    len >= min_len && trimmed[len..].trim().is_empty()
}

pub(crate) fn trim_section_lines(lines: &[&str]) -> String {
    let start = lines
        .iter()
        .position(|line| !line.trim().is_empty())
        .unwrap_or(lines.len());
    let end = lines
        .iter()
        .rposition(|line| !line.trim().is_empty())
        .map_or(start, |idx| idx + 1);
    lines[start..end].join("\n")
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "droska-sim-{prefix}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&path)
                    .args(["init", "-q"])
                    .status()
                    .unwrap()
                    .success()
            );
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&path)
                    .args(["config", "user.name", "Droska Test"])
                    .status()
                    .unwrap()
                    .success()
            );
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&path)
                    .args(["config", "user.email", "test@droska.local"])
                    .status()
                    .unwrap()
                    .success()
            );
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&path)
                    .args(["commit", "-q", "--allow-empty", "-m", "init"])
                    .status()
                    .unwrap()
                    .success()
            );
            Self { path }
        }

        fn root(&self) -> String {
            self.path.to_string_lossy().into_owned()
        }

        fn commit_all(&self, msg: &str) {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&self.path)
                    .args(["add", "-A"])
                    .status()
                    .unwrap()
                    .success()
            );
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&self.path)
                    .args(["commit", "-q", "-m", msg])
                    .status()
                    .unwrap()
                    .success()
            );
        }

        fn head_sha(&self) -> String {
            let out = Command::new("git")
                .arg("-C")
                .arg(&self.path)
                .args(["rev-parse", "HEAD"])
                .output()
                .unwrap();
            assert!(out.status.success());
            String::from_utf8_lossy(&out.stdout).trim().to_owned()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn open_writes_valid_markdown_and_auto_links_parents() {
        let dir = TempDir::new("open-dag");
        let t1 = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Add byte cap".to_owned(),
                rationale: "Prevent large files from exhausting memory.".to_owned(),
                tool_call: None,
                predicted_outcome: "Large files stop at 256 KB".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        assert_eq!(t1.parents, Vec::<String>::new());
        assert_eq!(t1.status, SimStatus::Open);
        assert_eq!(t1.actor, Actor::Human);
        assert!(t1.is_tip);
        assert_eq!(t1.id.len(), 23);
        assert_eq!(&t1.id[16..17], "-");
        assert!(t1.id[17..].chars().all(|c| c.is_ascii_hexdigit()));

        let disk = fs::read_to_string(&t1.file_path).unwrap();
        assert!(disk.starts_with("---\n"));
        assert!(disk.contains("subject: Add byte cap"));
        assert!(disk.contains(HEADING_RATIONALE));
        assert!(disk.contains(HEADING_PREDICTED));
        assert!(disk.contains(HEADING_OBSERVED));

        let t2 = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Trim partial UTF-8 tail".to_owned(),
                rationale: "Avoid emitting incomplete multi-byte sequences.".to_owned(),
                tool_call: None,
                predicted_outcome: "No U+FFFD at boundary".to_owned(),
                parents: None,
                model: Some("local-coder".to_owned()),
            },
        )
        .unwrap();
        assert_eq!(t2.parents, vec![t1.id.clone()]);
        assert!(t2.is_tip);

        let t1_reloaded = sim_get(&SimGetArgs {
            root: dir.root(),
            id: t1.id.clone(),
        })
        .unwrap();
        assert_eq!(t1_reloaded.children, vec![t2.id.clone()]);
        assert!(!t1_reloaded.is_tip);
    }

    #[test]
    fn branch_and_merge_dag_links_all_current_tips() {
        let dir = TempDir::new("branch-merge");
        let a = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Base change".to_owned(),
                rationale: "Base rationale".to_owned(),
                tool_call: None,
                predicted_outcome: "Base passes".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let b = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Branch B".to_owned(),
                rationale: "Branch B rationale".to_owned(),
                tool_call: None,
                predicted_outcome: "B passes".to_owned(),
                parents: Some(vec![a.id.clone()]),
                model: None,
            },
        )
        .unwrap();

        let c = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Branch C".to_owned(),
                rationale: "Branch C rationale".to_owned(),
                tool_call: None,
                predicted_outcome: "C passes".to_owned(),
                parents: Some(vec![a.id.clone()]),
                model: None,
            },
        )
        .unwrap();

        let list = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            subject: None,
            actor: None,
            query: None,
        })
        .unwrap();
        let mut expected_tips = vec![b.id.clone(), c.id.clone()];
        expected_tips.sort();
        assert_eq!(list.tips, expected_tips);

        let d = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Merge B and C".to_owned(),
                rationale: "Combine both branches".to_owned(),
                tool_call: None,
                predicted_outcome: "Merged state passes".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();
        assert_eq!(d.parents, expected_tips);
    }

    #[test]
    fn keep_workflow_transitions_and_rejects_invalid_states() {
        let dir = TempDir::new("keep-flow");
        let t = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "yaml: \"special\" #chars".to_owned(),
                rationale: "## Details\n\nEdit parser".to_owned(),
                tool_call: None,
                predicted_outcome: "## Expect\n\nAll green".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let premature_keep = sim_keep(
            Actor::Agent,
            &SimKeepArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Cannot verify yet".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(premature_keep.code, ToolErrorCode::Conflict);

        let executed = sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: t.id.clone(),
                execution_summary: "Updated parser bounds".to_owned(),
            },
        )
        .unwrap();
        assert_eq!(executed.status, SimStatus::AwaitingVerification);
        assert_eq!(executed.executed_by, Some(Actor::Agent));
        assert!(executed.executed_at.is_some());
        assert_eq!(
            executed.execution_summary.as_deref(),
            Some("Updated parser bounds")
        );

        let double_exec = sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: t.id.clone(),
                execution_summary: "Again".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(double_exec.code, ToolErrorCode::Conflict);

        let kept = sim_keep(
            Actor::Human,
            &SimKeepArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "All tests green".to_owned(),
            },
        )
        .unwrap();

        assert_eq!(kept.status, SimStatus::Kept);
        assert_eq!(kept.verified_by, Some(Actor::Human));
        assert!(kept.closed_at.is_some());
        assert_eq!(kept.rationale, "## Details\n\nEdit parser");
        assert_eq!(kept.predicted_outcome, "## Expect\n\nAll green");
        assert_eq!(
            kept.execution_summary.as_deref(),
            Some("Updated parser bounds")
        );
        assert_eq!(kept.observed_outcome.as_deref(), Some("All tests green"));
        assert_eq!(kept.failure_hypothesis, None);
        assert_eq!(kept.revert_summary, None);
        assert_eq!(kept.subject, "yaml: \"special\" #chars");
        let kept_disk = fs::read_to_string(&kept.file_path).unwrap();
        assert!(kept_disk.contains(HEADING_EXECUTION));
        assert!(!kept_disk.contains(HEADING_FAILURE_HYPOTHESIS));
        assert!(!kept_disk.contains(HEADING_REVERT));

        let reloaded = sim_get(&SimGetArgs {
            root: dir.root(),
            id: t.id.clone(),
        })
        .unwrap();
        assert_eq!(reloaded, kept);

        let conflict = sim_keep(
            Actor::Agent,
            &SimKeepArgs {
                root: dir.root(),
                id: t.id,
                observed_outcome: "Try overwriting".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(conflict.code, ToolErrorCode::Conflict);
    }

    #[test]
    fn revert_workflow_transitions_and_query_indexing() {
        let dir = TempDir::new("revert-flow");

        let t = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Add render test".to_owned(),
                rationale: "Cover tachys HTML harness rendering.".to_owned(),
                tool_call: None,
                predicted_outcome: "Fails assertions".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let early_revert_req = sim_request_revert(
            Actor::Agent,
            &SimRequestRevertArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Not executed".to_owned(),
                failure_hypothesis: "Too early".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(early_revert_req.code, ToolErrorCode::Conflict);

        sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: t.id.clone(),
                execution_summary: "Added test in app.rs".to_owned(),
            },
        )
        .unwrap();

        let early_mark_reverted = sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: dir.root(),
                id: t.id.clone(),
                revert_summary: "Not requested yet".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(early_mark_reverted.code, ToolErrorCode::Conflict);

        let blank_hyp = sim_request_revert(
            Actor::Agent,
            &SimRequestRevertArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Panicked".to_owned(),
                failure_hypothesis: "   ".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(blank_hyp.code, ToolErrorCode::InvalidInput);

        let revert_req = sim_request_revert(
            Actor::Agent,
            &SimRequestRevertArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Panicked in tachys".to_owned(),
                failure_hypothesis: "Missing tachys ssr feature on native test target".to_owned(),
            },
        )
        .unwrap();
        assert_eq!(revert_req.status, SimStatus::RevertRequested);
        assert_eq!(revert_req.verified_by, Some(Actor::Agent));
        assert!(revert_req.revert_requested_at.is_some());
        assert!(revert_req.closed_at.is_none());

        let keep_after_req = sim_keep(
            Actor::Human,
            &SimKeepArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Keep anyway".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(keep_after_req.code, ToolErrorCode::Conflict);

        let reverted = sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: dir.root(),
                id: t.id.clone(),
                revert_summary: "Removed test block from app.rs".to_owned(),
            },
        )
        .unwrap();
        assert_eq!(reverted.status, SimStatus::Reverted);
        assert_eq!(reverted.reverted_by, Some(Actor::Agent));
        assert!(reverted.closed_at.is_some());
        assert_eq!(
            reverted.revert_summary.as_deref(),
            Some("Removed test block from app.rs")
        );

        let disk = fs::read_to_string(&reverted.file_path).unwrap();
        assert!(disk.contains(HEADING_EXECUTION));
        assert!(disk.contains(HEADING_FAILURE_HYPOTHESIS));
        assert!(disk.contains(HEADING_REVERT));

        let reloaded = sim_get(&SimGetArgs {
            root: dir.root(),
            id: t.id.clone(),
        })
        .unwrap();
        assert_eq!(reloaded, reverted);

        for term in ["Added test in app.rs", "tachys ssr feature", "Removed test block"] {
            let searched = sim_list(&SimListArgs {
                root: dir.root(),
                status: None,
                subject: None,
                actor: None,
                query: Some(term.to_owned()),
            })
            .unwrap();
            assert_eq!(searched.tickets.len(), 1);
            assert_eq!(searched.tickets[0].id, t.id);
        }
    }

    #[test]
    fn parses_legacy_pre_woot_tickets_and_tool_call_roundtrip() {
        let dir = TempDir::new("legacy");
        let sim_dir = dir.path.join(".sim");
        fs::create_dir_all(&sim_dir).unwrap();

        fs::write(
            sim_dir.join("20261214T205910Z-ef1f6e.md"),
            "---\nid: 20261214T205910Z-ef1f6e\nparents: []\nstatus: kept\nroot_cause: legacy_kept\nactor: agent\nmodel: Orchestrator (Neon)\ncreated_at: \"2026-12-14T20:59:10Z\"\nclosed_at: \"2026-12-14T20:59:20Z\"\n---\n\n## Planned Edit & Rationale\n\nAdd dep\n\n## Predicted Outcome\n\nBuilds\n\n## Observed Outcome\n\nBuilt ok\n",
        )
        .unwrap();

        fs::write(
            sim_dir.join("20261214T205924Z-1ecdfe.md"),
            "---\nid: 20261214T205924Z-1ecdfe\nparents:\n- 20261214T205910Z-ef1f6e\nstatus: reverted\nroot_cause: legacy_rev\nactor: agent\ncreated_at: \"2026-12-14T20:59:24Z\"\nclosed_at: \"2026-12-14T21:00:50Z\"\n---\n\n## Planned Edit & Rationale\n\nAdd test\n\n## Predicted Outcome\n\nFails assertions\n\n## Observed Outcome\n\nPanicked\n\n## Failure Hypothesis\n\nMissing ssr\n",
        )
        .unwrap();

        let listed = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            subject: None,
            actor: None,
            query: None,
        })
        .unwrap();
        assert_eq!(listed.total_tickets, 2);
        let kept = sim_get(&SimGetArgs {
            root: dir.root(),
            id: "20261214T205910Z-ef1f6e".to_owned(),
        })
        .unwrap();
        assert_eq!(kept.status, SimStatus::Kept);
        assert_eq!(kept.subject, "legacy_kept");
        assert_eq!(kept.rationale, "Add dep");
        assert_eq!(kept.execution_summary, None);

        let rev = sim_get(&SimGetArgs {
            root: dir.root(),
            id: "20261214T205924Z-1ecdfe".to_owned(),
        })
        .unwrap();
        assert_eq!(rev.status, SimStatus::Reverted);
        assert_eq!(rev.subject, "legacy_rev");
        assert_eq!(rev.failure_hypothesis.as_deref(), Some("Missing ssr"));
        assert_eq!(rev.revert_summary, None);

        dir.commit_all("commit legacy sim tickets");

        let tc_ticket = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Add an empty AGENTS.md file".to_owned(),
                rationale: "Place to put instructions for agents working in the repository."
                    .to_owned(),
                tool_call: Some(SimToolCall {
                    tool: "touch_file".to_owned(),
                    args: serde_json::json!({ "path": "AGENTS.md" }),
                }),
                predicted_outcome: "Empty AGENTS.md file exists".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();
        let raw_tc = fs::read_to_string(&tc_ticket.file_path).unwrap();
        assert!(raw_tc.contains("subject: Add an empty AGENTS.md file"));
        assert!(raw_tc.contains("## Rationale"));
        assert!(raw_tc.contains("## Tool Call"));
        assert!(raw_tc.contains("```json"));
        let reloaded_tc = sim_get(&SimGetArgs {
            root: dir.root(),
            id: tc_ticket.id.clone(),
        })
        .unwrap();
        assert_eq!(reloaded_tc, tc_ticket);

        let by_tool = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            subject: None,
            actor: None,
            query: Some("touch_file".to_owned()),
        })
        .unwrap();
        assert_eq!(by_tool.tickets.len(), 1);
        assert_eq!(by_tool.tickets[0].id, tc_ticket.id);
    }

    #[test]
    fn list_handles_missing_dir_and_filters_research_queries() {
        let dir = TempDir::new("list-filter");
        let empty = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            subject: None,
            actor: None,
            query: None,
        })
        .unwrap();
        assert_eq!(empty.total_tickets, 0);
        assert!(empty.tickets.is_empty());

        let t1 = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "parser_bug".to_owned(),
                rationale: "Handle CRLF".to_owned(),
                tool_call: None,
                predicted_outcome: "Windows files parse".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();
        sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: t1.id.clone(),
                execution_summary: "Applied CRLF patch".to_owned(),
            },
        )
        .unwrap();
        sim_request_revert(
            Actor::Agent,
            &SimRequestRevertArgs {
                root: dir.root(),
                id: t1.id.clone(),
                observed_outcome: "Broke binary probe".to_owned(),
                failure_hypothesis: "CR stripping ran before UTF-8 probe".to_owned(),
            },
        )
        .unwrap();
        sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: dir.root(),
                id: t1.id.clone(),
                revert_summary: "Reverted CRLF patch".to_owned(),
            },
        )
        .unwrap();

        let t2 = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: dir.root(),
                subject: "parser_bug".to_owned(),
                rationale: "Strip CR at line end".to_owned(),
                tool_call: None,
                predicted_outcome: "Keeps binary probe".to_owned(),
                parents: None,
                model: Some("qwen-3b".to_owned()),
            },
        )
        .unwrap();

        let t3 = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "ui_scroll".to_owned(),
                rationale: "Sticky gutter".to_owned(),
                tool_call: None,
                predicted_outcome: "Line numbers stay pinned".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let all = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            subject: None,
            actor: None,
            query: None,
        })
        .unwrap();
        assert_eq!(all.total_tickets, 3);
        assert_eq!(all.subjects[0].subject, "parser_bug");
        assert_eq!(all.subjects[0].count, 2);
        assert!(all.tickets[0].id > all.tickets[1].id && all.tickets[1].id > all.tickets[2].id);
        let ids: HashSet<&str> = all.tickets.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(
            ids,
            HashSet::from([t1.id.as_str(), t2.id.as_str(), t3.id.as_str()])
        );

        let by_status = sim_list(&SimListArgs {
            root: dir.root(),
            status: Some(SimStatus::Reverted),
            subject: None,
            actor: None,
            query: None,
        })
        .unwrap();
        assert_eq!(by_status.tickets.len(), 1);
        assert_eq!(by_status.tickets[0].id, t1.id);

        let by_query = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            subject: Some("parser".to_owned()),
            actor: Some(Actor::Agent),
            query: Some("qwen-3b".to_owned()),
        })
        .unwrap();
        assert_eq!(by_query.tickets.len(), 1);
        assert_eq!(by_query.tickets[0].id, t2.id);
    }

    #[test]
    fn validation_and_corrupt_file_errors() {
        let dir = TempDir::new("errors");

        let blank = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "  ".to_owned(),
                rationale: "x".to_owned(),
                tool_call: None,
                predicted_outcome: "y".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap_err();
        assert_eq!(blank.code, ToolErrorCode::InvalidInput);

        let missing_parent = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "bug".to_owned(),
                rationale: "x".to_owned(),
                tool_call: None,
                predicted_outcome: "y".to_owned(),
                parents: Some(vec!["20261214T000000Z-abcdef".to_owned()]),
                model: None,
            },
        )
        .unwrap_err();
        assert_eq!(missing_parent.code, ToolErrorCode::NotFound);

        let traversal = sim_get(&SimGetArgs {
            root: dir.root(),
            id: "../secret".to_owned(),
        })
        .unwrap_err();
        assert_eq!(traversal.code, ToolErrorCode::InvalidInput);

        let missing = sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: dir.root(),
                id: "20261214T000000Z-abcdef".to_owned(),
                revert_summary: "none".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(missing.code, ToolErrorCode::NotFound);

        let sim_dir = dir.path.join(".sim");
        fs::create_dir_all(&sim_dir).unwrap();
        fs::write(sim_dir.join("20261214T000000Z-bad000.md"), "not frontmatter").unwrap();
        let corrupt = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            subject: None,
            actor: None,
            query: None,
        })
        .unwrap_err();
        assert_eq!(corrupt.code, ToolErrorCode::InvalidData);
    }

    #[test]
    fn execution_summary_fenced_headings_and_backticks_roundtrip() {
        let dir = TempDir::new("fenced-headings");
        let opened = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Round-trip fenced execution output".to_owned(),
                rationale: "Run script printing markdown headings and backticks".to_owned(),
                tool_call: None,
                predicted_outcome: "Round-trips verbatim".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let execution_summary = "\
### Command

```bash
cat sample.md
```

### Exit Code

`0`

### Git Diff Stat

_(no file changes)_

### Stdout

````text
## Observed Outcome
Inside fenced output with ```triple``` backticks
## Failure Hypothesis
````

### Stderr

_(empty)_"
            .to_owned();

        let executed = sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: opened.id.clone(),
                execution_summary: execution_summary.clone(),
            },
        )
        .unwrap();
        assert_eq!(executed.status, SimStatus::AwaitingVerification);
        assert_eq!(executed.execution_summary.as_deref(), Some(execution_summary.as_str()));
        assert_eq!(executed.observed_outcome, None);

        let reloaded = sim_get(&SimGetArgs {
            root: dir.root(),
            id: opened.id,
        })
        .unwrap();
        assert_eq!(reloaded.status, SimStatus::AwaitingVerification);
        assert_eq!(reloaded.execution_summary.as_deref(), Some(execution_summary.as_str()));
        assert_eq!(reloaded.observed_outcome, None);
    }

    #[test]
    fn workspace_sim_tickets_parse_cleanly() {
        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let listed = sim_list(&SimListArgs {
            root: workspace_root.to_string_lossy().into_owned(),
            status: None,
            subject: None,
            actor: None,
            query: None,
        })
        .unwrap();
        assert!(listed.total_tickets >= 8);
        for ticket in &listed.tickets {
            let raw = fs::read_to_string(&ticket.file_path).unwrap();
            assert!(
                raw.contains("\nsubject:") && raw.contains(HEADING_RATIONALE),
                "{} is not migrated to canonical subject + ## Rationale",
                ticket.file_path
            );
        }
    }

    #[test]
    fn dispatch_enforces_role_gating_across_sim_lifecycle() {
        let dir = TempDir::new("dispatch-roles");
        let open = SimAction::Open(SimOpenArgs {
            root: dir.root(),
            subject: "Verify SIM role matrix".to_owned(),
            rationale: "Ensure runtime SIM dispatch enforces requester/wizard/verifier roles."
                .to_owned(),
            tool_call: None,
            predicted_outcome: "Disallowed transitions fail with PermissionDenied".to_owned(),
            parents: None,
            model: None,
        });

        assert_eq!(
            dispatch(Role::ToolExecutor, &open).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        assert_eq!(
            dispatch(Role::Verifier, &open).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );

        let opened = match dispatch(Role::Requester, &open).unwrap() {
            SimOutput::Open(ticket) => ticket,
            other => panic!("expected Open output, got {other:?}"),
        };

        let mark_exec = SimAction::MarkExecuted(SimMarkExecutedArgs {
            root: dir.root(),
            id: opened.id.clone(),
            execution_summary: "Wizard ran step".to_owned(),
        });
        assert_eq!(
            dispatch(Role::Requester, &mark_exec).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        assert_eq!(
            dispatch(Role::Verifier, &mark_exec).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        assert!(matches!(
            dispatch(Role::ToolExecutor, &mark_exec).unwrap(),
            SimOutput::MarkExecuted(_)
        ));

        let keep = SimAction::Keep(SimKeepArgs {
            root: dir.root(),
            id: opened.id.clone(),
            observed_outcome: "Verified outcome".to_owned(),
        });
        assert_eq!(
            dispatch(Role::Requester, &keep).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        assert_eq!(
            dispatch(Role::ToolExecutor, &keep).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        let kept = match dispatch(Role::Verifier, &keep).unwrap() {
            SimOutput::Keep(ticket) => ticket,
            other => panic!("expected Keep output, got {other:?}"),
        };
        assert_eq!(kept.status, SimStatus::Kept);

        let list = SimAction::List(SimListArgs {
            root: dir.root(),
            status: None,
            subject: None,
            actor: None,
            query: None,
        });
        for role in [Role::Human, Role::Requester, Role::ToolExecutor, Role::Verifier] {
            assert!(is_allowed(role, &list));
            assert!(dispatch(role, &list).is_ok());
        }
    }

    #[test]
    fn sim_open_rejects_dirty_worktree_without_creating_ticket() {
        let dir = TempDir::new("dirty-open");
        let tracked = dir.path.join("tracked.txt");
        fs::write(&tracked, "v1\n").unwrap();
        dir.commit_all("add tracked file");

        let args = SimOpenArgs {
            root: dir.root(),
            subject: "Should fail when dirty".to_owned(),
            rationale: "Ensure dirty worktree blocks opening a ticket.".to_owned(),
            tool_call: None,
            predicted_outcome: "Rejected".to_owned(),
            parents: None,
            model: None,
        };

        // 1. Untracked file
        let untracked = dir.path.join("scratch.txt");
        fs::write(&untracked, "wip\n").unwrap();
        assert_eq!(
            sim_open(Actor::Human, &args).unwrap_err().code,
            ToolErrorCode::Conflict
        );
        assert!(!dir.path.join(".sim").exists());

        // 2. Staged file
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&dir.path)
                .args(["add", "scratch.txt"])
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(
            sim_open(Actor::Human, &args).unwrap_err().code,
            ToolErrorCode::Conflict
        );
        assert!(!dir.path.join(".sim").exists());

        // 3. Stash uncommitted changes -> now clean, sim_open succeeds
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&dir.path)
                .args(["stash", "--include-untracked", "-q"])
                .status()
                .unwrap()
                .success()
        );
        let opened = sim_open(Actor::Human, &args).unwrap();
        assert!(Path::new(&opened.file_path).is_file());

        // 4. Unstaged modification to tracked file
        fs::write(&tracked, "v2\n").unwrap();
        assert_eq!(
            sim_open(Actor::Human, &args).unwrap_err().code,
            ToolErrorCode::Conflict
        );
        assert_eq!(
            fs::read_dir(dir.path.join(".sim")).unwrap().count(),
            1
        );
    }

    #[test]
    fn fixup_commits_autosquash_cleanly_on_keep_and_remove_action_on_revert() {
        // Keep path: C1 -> C2 (action) -> C3 (executed) -> C4 (kept) -> autosquash = 1 commit
        let keep_dir = TempDir::new("autosquash-keep");
        fs::write(keep_dir.path.join("app.txt"), "before\n").unwrap();
        keep_dir.commit_all("base");
        let base_keep = keep_dir.head_sha();

        let opened = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: keep_dir.root(),
                subject: "Update app.txt to after".to_owned(),
                rationale: "Keep flow should preserve all changes in 1 autosquashed commit."
                    .to_owned(),
                tool_call: None,
                predicted_outcome: "app.txt equals after".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        fs::write(keep_dir.path.join("app.txt"), "after\n").unwrap();
        let action_info = commit_action(&keep_dir.path, &opened.id).unwrap();
        assert!(action_info.diff_stat.contains("app.txt"));

        sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: keep_dir.root(),
                id: opened.id.clone(),
                execution_summary: "Updated app.txt".to_owned(),
            },
        )
        .unwrap();
        sim_keep(
            Actor::Agent,
            &SimKeepArgs {
                root: keep_dir.root(),
                id: opened.id.clone(),
                observed_outcome: "app.txt contains after".to_owned(),
            },
        )
        .unwrap();

        let subjects_out = Command::new("git")
            .arg("-C")
            .arg(&keep_dir.path)
            .args(["log", "--reverse", "--format=%s", &format!("{base_keep}..HEAD")])
            .output()
            .unwrap();
        let subjects: Vec<String> = String::from_utf8_lossy(&subjects_out.stdout)
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(
            subjects,
            vec![
                "Update app.txt to after".to_owned(),
                "fixup! Update app.txt to after".to_owned(),
                "fixup! Update app.txt to after".to_owned(),
                "fixup! Update app.txt to after".to_owned(),
            ]
        );

        let rebase_status = Command::new("git")
            .arg("-C")
            .arg(&keep_dir.path)
            .env("GIT_SEQUENCE_EDITOR", ":")
            .args(["rebase", "-i", "--autosquash", &base_keep])
            .status()
            .unwrap();
        assert!(rebase_status.success());

        let squashed_count = Command::new("git")
            .arg("-C")
            .arg(&keep_dir.path)
            .args(["rev-list", "--count", &format!("{base_keep}..HEAD")])
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&squashed_count.stdout).trim(), "1");
        assert_eq!(
            fs::read_to_string(keep_dir.path.join("app.txt")).unwrap(),
            "after\n"
        );
        let reloaded_keep = sim_get(&SimGetArgs {
            root: keep_dir.root(),
            id: opened.id,
        })
        .unwrap();
        assert_eq!(reloaded_keep.status, SimStatus::Kept);

        // Revert path: C1 -> C2 (action) -> C3 (executed) -> request_revert -> mark_reverted removes C2
        let rev_dir = TempDir::new("autosquash-revert");
        fs::write(rev_dir.path.join("app.txt"), "before\n").unwrap();
        rev_dir.commit_all("base");
        let base_rev = rev_dir.head_sha();

        let rev_open = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: rev_dir.root(),
                subject: "Try broken edit to app.txt".to_owned(),
                rationale: "Reverted edit must drop action commit and keep SIM record.".to_owned(),
                tool_call: None,
                predicted_outcome: "Works".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        fs::write(rev_dir.path.join("app.txt"), "broken\n").unwrap();
        fs::write(rev_dir.path.join("extra.txt"), "stray\n").unwrap();
        commit_action(&rev_dir.path, &rev_open.id).unwrap();

        sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: rev_dir.root(),
                id: rev_open.id.clone(),
                execution_summary: "Wrote broken edit".to_owned(),
            },
        )
        .unwrap();
        sim_request_revert(
            Actor::Agent,
            &SimRequestRevertArgs {
                root: rev_dir.root(),
                id: rev_open.id.clone(),
                observed_outcome: "app.txt was broken".to_owned(),
                failure_hypothesis: "Used wrong replacement".to_owned(),
            },
        )
        .unwrap();
        sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: rev_dir.root(),
                id: rev_open.id.clone(),
                revert_summary: "Dropped action commit".to_owned(),
            },
        )
        .unwrap();

        assert_eq!(
            fs::read_to_string(rev_dir.path.join("app.txt")).unwrap(),
            "before\n"
        );
        assert!(!rev_dir.path.join("extra.txt").exists());
        assert_eq!(worktree_status(&rev_dir.path).unwrap(), "");

        let rev_rebase = Command::new("git")
            .arg("-C")
            .arg(&rev_dir.path)
            .env("GIT_SEQUENCE_EDITOR", ":")
            .args(["rebase", "-i", "--autosquash", &base_rev])
            .status()
            .unwrap();
        assert!(rev_rebase.success());

        let rev_count = Command::new("git")
            .arg("-C")
            .arg(&rev_dir.path)
            .args(["rev-list", "--count", &format!("{base_rev}..HEAD")])
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&rev_count.stdout).trim(), "1");
        assert_eq!(
            fs::read_to_string(rev_dir.path.join("app.txt")).unwrap(),
            "before\n"
        );
        let reloaded_rev = sim_get(&SimGetArgs {
            root: rev_dir.root(),
            id: rev_open.id,
        })
        .unwrap();
        assert_eq!(reloaded_rev.status, SimStatus::Reverted);
        assert_eq!(
            reloaded_rev.execution_summary.as_deref(),
            Some("Wrote broken edit")
        );
        assert_eq!(
            reloaded_rev.failure_hypothesis.as_deref(),
            Some("Used wrong replacement")
        );
    }

    #[test]
    fn interleaved_commits_between_open_and_action_diff_and_revert_cleanly() {
        let dir = TempDir::new("interleaved-action");
        fs::write(dir.path.join("tracked.txt"), "before\n").unwrap();
        dir.commit_all("initial tracked");

        let opened = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                subject: "Edit tracked after interleaved commit".to_owned(),
                rationale: "Action diff and revert must preserve commits before action.".to_owned(),
                tool_call: None,
                predicted_outcome: "tracked.txt updated cleanly".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        // Simulate an unrelated commit landing between ticket open and execution.
        fs::write(dir.path.join("unrelated.txt"), "keep me\n").unwrap();
        dir.commit_all("unrelated interleaved work");

        fs::write(dir.path.join("tracked.txt"), "after\n").unwrap();
        commit_action(&dir.path, &opened.id).unwrap();

        sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: opened.id.clone(),
                execution_summary: "Updated tracked.txt".to_owned(),
            },
        )
        .unwrap();

        let diff = action_diff(&dir.path, &opened.id).unwrap();
        assert!(diff.diff_stat.contains("tracked.txt"));
        assert!(!diff.diff_stat.contains("unrelated.txt"));
        assert!(diff.revert_diff_stat.contains("tracked.txt"));
        assert!(!diff.revert_diff_stat.contains("unrelated.txt"));

        sim_request_revert(
            Actor::Human,
            &SimRequestRevertArgs {
                root: dir.root(),
                id: opened.id.clone(),
                observed_outcome: "Reverting test edit".to_owned(),
                failure_hypothesis: "Exercise interleaved revert".to_owned(),
            },
        )
        .unwrap();

        let reverted = sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: dir.root(),
                id: opened.id.clone(),
                revert_summary: diff.revert_diff_stat,
            },
        )
        .unwrap();

        assert_eq!(reverted.status, SimStatus::Reverted);
        assert_eq!(
            fs::read_to_string(dir.path.join("tracked.txt")).unwrap(),
            "before\n"
        );
        assert_eq!(
            fs::read_to_string(dir.path.join("unrelated.txt")).unwrap(),
            "keep me\n"
        );
        assert_eq!(worktree_status(&dir.path).unwrap(), "");

        let reloaded = sim_get(&SimGetArgs {
            root: dir.root(),
            id: opened.id,
        })
        .unwrap();
        assert_eq!(reloaded.status, SimStatus::Reverted);
    }

    #[test]
    fn unclosed_fence_headings_and_subdir_queries_roundtrip() {
        let dir = TempDir::new("fence-subdir");
        let sub = dir.path.join("crates/sub");
        fs::create_dir_all(&sub).unwrap();
        fs::write(sub.join("f.txt"), "hi\n").unwrap();
        dir.commit_all("init");

        let opened = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: sub.to_string_lossy().into_owned(),
                subject: "Edge markdown".to_owned(),
                rationale: "Line before\n## Observed Outcome\nLine after".to_owned(),
                tool_call: None,
                predicted_outcome: "Round-trips cleanly.".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let fetched = sim_get(&SimGetArgs {
            root: sub.to_string_lossy().into_owned(),
            id: opened.id.clone(),
        })
        .unwrap();
        assert_eq!(fetched.id, opened.id);
        let listed = sim_list(&SimListArgs {
            root: sub.to_string_lossy().into_owned(),
            query: None,
            status: None,
            subject: None,
            actor: None,
        })
        .unwrap();
        assert_eq!(listed.tickets.len(), 1);

        let executed = sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: opened.id.clone(),
                execution_summary: "truncated bash output:\n```rust\nfn main() {".to_owned(),
            },
        )
        .unwrap();
        assert!(executed.execution_summary.as_deref().unwrap().contains("```"));

        let kept = sim_keep(
            Actor::Human,
            &SimKeepArgs {
                root: dir.root(),
                id: opened.id,
                observed_outcome: "Still parses cleanly!".to_owned(),
            },
        )
        .unwrap();
        assert_eq!(kept.status, SimStatus::Kept);
    }

    #[test]
    fn review_gate_stamps_revises_and_escalates_with_role_gating() {
        let dir = TempDir::new("review-gate");
        fs::write(
            dir.path.join(".droska.yml"),
            "review_gate:\n  tool: python__run_doctests\n  args:\n    path: solution.py\n  max_revisions: 2\n",
        )
        .unwrap();
        dir.commit_all("Add .droska.yml");

        let opened = match dispatch(
            Role::Requester,
            &SimAction::Open(SimOpenArgs {
                root: dir.root(),
                subject: "Implement solution.py".to_owned(),
                rationale: "Satisfy doctest.".to_owned(),
                tool_call: Some(SimToolCall {
                    tool: "edit_file".to_owned(),
                    args: serde_json::json!({"path": "solution.py", "old_text": "a", "new_text": "b"}),
                }),
                predicted_outcome: "Doctests pass.".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            SimOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };
        assert_eq!(
            opened.review_gate.as_ref().map(|g| g.tool.as_str()),
            Some("python__run_doctests")
        );
        assert_eq!(opened.gate_revisions, 0);
        assert_eq!(opened.max_gate_revisions, 2);

        // Role gating: Requester cannot MarkGateFailed; ToolExecutor cannot Revise or EscalateGateFailure.
        assert_eq!(
            dispatch(
                Role::Requester,
                &SimAction::MarkGateFailed(SimMarkGateFailedArgs {
                    root: dir.root(),
                    id: opened.id.clone(),
                    gate_failure: "fail".to_owned(),
                }),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::PermissionDenied
        );

        let gate_failed = match dispatch(
            Role::ToolExecutor,
            &SimAction::MarkGateFailed(SimMarkGateFailedArgs {
                root: dir.root(),
                id: opened.id.clone(),
                gate_failure: "doctest failed: got 0 expected 1".to_owned(),
            }),
        )
        .unwrap()
        {
            SimOutput::MarkGateFailed(t) => t,
            other => panic!("expected MarkGateFailed, got {other:?}"),
        };
        assert_eq!(gate_failed.status, SimStatus::GateFailed);
        assert_eq!(
            gate_failed.last_gate_failure.as_deref(),
            Some("doctest failed: got 0 expected 1")
        );
        assert_eq!(
            dispatch(
                Role::ToolExecutor,
                &SimAction::Revise(SimReviseArgs {
                    root: dir.root(),
                    id: opened.id.clone(),
                    subject: None,
                    rationale: None,
                    tool_call: SimToolCall {
                        tool: "edit_file".to_owned(),
                        args: serde_json::json!({}),
                    },
                    predicted_outcome: None,
                }),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::PermissionDenied
        );

        let revised = match dispatch(
            Role::Requester,
            &SimAction::Revise(SimReviseArgs {
                root: dir.root(),
                id: opened.id.clone(),
                subject: Some("Implement solution.py (fixed)".to_owned()),
                rationale: None,
                tool_call: SimToolCall {
                    tool: "edit_file".to_owned(),
                    args: serde_json::json!({"path": "solution.py", "old_text": "a", "new_text": "c"}),
                },
                predicted_outcome: None,
            }),
        )
        .unwrap()
        {
            SimOutput::Revise(t) => t,
            other => panic!("expected Revise, got {other:?}"),
        };
        assert_eq!(revised.status, SimStatus::Open);
        assert_eq!(revised.gate_revisions, 1);
        assert_eq!(revised.last_gate_failure, None);
        assert_eq!(revised.subject, "Implement solution.py (fixed)");
        assert_eq!(revised.tool_call.unwrap().args["new_text"], "c");

        // Second gate failure then escalation to Reverted.
        dispatch(
            Role::ToolExecutor,
            &SimAction::MarkGateFailed(SimMarkGateFailedArgs {
                root: dir.root(),
                id: opened.id.clone(),
                gate_failure: "missing helper module".to_owned(),
            }),
        )
        .unwrap();
        let escalated = match dispatch(
            Role::Requester,
            &SimAction::EscalateGateFailure(SimEscalateGateFailureArgs {
                root: dir.root(),
                id: opened.id.clone(),
                failure_hypothesis: "Need helper module first.".to_owned(),
            }),
        )
        .unwrap()
        {
            SimOutput::EscalateGateFailure(t) => t,
            other => panic!("expected EscalateGateFailure, got {other:?}"),
        };
        assert_eq!(escalated.status, SimStatus::Reverted);
        assert_eq!(
            escalated.observed_outcome.as_deref(),
            Some("missing helper module")
        );
        assert_eq!(
            escalated.failure_hypothesis.as_deref(),
            Some("Need helper module first.")
        );
        assert_eq!(escalated.last_gate_failure, None);
        let reloaded = sim_get(&SimGetArgs {
            root: dir.root(),
            id: opened.id,
        })
        .unwrap();
        assert_eq!(reloaded.status, SimStatus::Reverted);
        assert_eq!(reloaded.gate_revisions, 1);
    }
}
