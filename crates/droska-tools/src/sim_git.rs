use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use droska_protocol::{ToolError, ToolErrorCode};

const TRAILER_TICKET: &str = "Droska-Sim-Ticket:";
const TRAILER_PHASE: &str = "Droska-Sim-Phase:";
const TRAILER_MIKADO_GOAL: &str = "Droska-Mikado-Goal:";
const TRAILER_MIKADO_NODE: &str = "Droska-Mikado-Node:";
const TRAILER_MIKADO_PHASE: &str = "Droska-Mikado-Phase:";
const TRAILER_TRANSCRIPT: &str = "Droska-Transcript:";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionCommitInfo {
    pub open_commit: String,
    pub action_commit: String,
    pub diff_stat: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionDiff {
    pub open_commit: String,
    pub action_commit: String,
    pub diff_stat: String,
    pub patch: String,
    pub revert_diff_stat: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TicketCommit {
    pub sha: String,
    pub ticket_id: Option<String>,
    pub phase: Option<String>,
    pub is_mikado: bool,
    pub is_transcript: bool,
}

fn run_git_status(repo_root: &Path, args: &[&str], no_editor: bool) -> Result<Output, ToolError> {
    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(repo_root).args(args);
    if no_editor {
        cmd.env("GIT_EDITOR", "true");
    }
    cmd.output().map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to execute git {}: {err}", args.join(" ")),
    })
}

fn run_git(repo_root: &Path, args: &[&str], no_editor: bool) -> Result<String, ToolError> {
    let output = run_git_status(repo_root, args, no_editor)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if !stderr.trim().is_empty() {
            stderr.trim()
        } else {
            stdout.trim()
        };
        return Err(ToolError {
            code: ToolErrorCode::IoError,
            message: format!("git {} failed ({}): {detail}", args.join(" "), output.status),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn head_sha(repo_root: &Path) -> Result<String, ToolError> {
    let out = run_git(repo_root, &["rev-parse", "HEAD"], false)?;
    Ok(out.trim().to_owned())
}

fn commit_parent(repo_root: &Path, commit: &str) -> Result<String, ToolError> {
    let parent_spec = format!("{commit}^");
    let out = run_git(repo_root, &["rev-parse", &parent_spec], false)?;
    Ok(out.trim().to_owned())
}

fn has_commits(repo_root: &Path) -> Result<bool, ToolError> {
    let out = run_git_status(repo_root, &["rev-parse", "--verify", "HEAD"], false)?;
    Ok(out.status.success())
}

pub fn resolve_git_root(root: &Path) -> Result<PathBuf, ToolError> {
    let output = run_git_status(root, &["rev-parse", "--show-toplevel"], false)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!(
                "{} is not inside a git repository: {}",
                root.display(),
                stderr.trim()
            ),
        });
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    let trimmed = raw.trim();
    std::fs::canonicalize(trimmed).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to canonicalize git root '{trimmed}': {err}"),
    })
}

pub fn worktree_status(repo_root: &Path) -> Result<String, ToolError> {
    let raw = run_git(
        repo_root,
        &["status", "--porcelain=v1", "--untracked-files=all"],
        false,
    )?;
    if raw.trim().is_empty() {
        Ok(String::new())
    } else {
        Ok(raw.trim_end().to_owned())
    }
}

/// Discard all uncommitted tracked changes and untracked non-ignored files in `repo_root`.
pub fn reset_worktree(repo_root: &Path) -> Result<(), ToolError> {
    let _lock = crate::repo_lock::lock_repo(repo_root)?;
    run_git(repo_root, &["reset", "--hard", "HEAD"], false)?;
    run_git(repo_root, &["clean", "-fd"], false)?;
    Ok(())
}

pub fn require_clean_worktree(repo_root: &Path, context: &str) -> Result<(), ToolError> {
    let status = worktree_status(repo_root)?;
    if !status.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!(
                "working tree has uncommitted changes; commit or stash before {context}:\n{status}"
            ),
        });
    }
    Ok(())
}

pub fn stage_path(repo_root: &Path, rel_path: &str) -> Result<(), ToolError> {
    run_git(repo_root, &["add", "--", rel_path], false)?;
    Ok(())
}

pub fn commit_open(
    repo_root: &Path,
    ticket_id: &str,
    subject: &str,
    rationale: &str,
) -> Result<String, ToolError> {
    let rel_sim_path = format!(".sim/{ticket_id}.md");
    stage_path(repo_root, &rel_sim_path)?;

    let first_line_subject = subject
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("SIM ticket");
    let message = format!(
        "{first_line_subject}\n\n{}\n\n{TRAILER_TICKET} {ticket_id}\n{TRAILER_PHASE} open",
        rationale.trim()
    );
    run_git(
        repo_root,
        &["commit", "-m", &message, "--", &rel_sim_path],
        true,
    )?;
    head_sha(repo_root)
}

pub fn find_open_commit(repo_root: &Path, ticket_id: &str) -> Result<String, ToolError> {
    if !has_commits(repo_root)? {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("no opening commit found for SIM ticket {ticket_id}"),
        });
    }
    let rel_sim_path = format!(".sim/{ticket_id}.md");
    let raw = run_git(
        repo_root,
        &[
            "log",
            "--reverse",
            "--diff-filter=A",
            "--format=%H",
            "--",
            &rel_sim_path,
        ],
        false,
    )?;
    raw.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("no opening commit found for SIM ticket {ticket_id}"),
        })
}

pub fn ticket_commits_since(
    repo_root: &Path,
    open_commit: &str,
) -> Result<Vec<TicketCommit>, ToolError> {
    let ancestor = run_git_status(
        repo_root,
        &["merge-base", "--is-ancestor", open_commit, "HEAD"],
        false,
    )?;
    match ancestor.status.code() {
        Some(0) => {}
        Some(1) => {
            return Err(ToolError {
                code: ToolErrorCode::Conflict,
                message: format!("opening commit {open_commit} is not an ancestor of HEAD"),
            });
        }
        _ => {
            let stderr = String::from_utf8_lossy(&ancestor.stderr);
            return Err(ToolError {
                code: ToolErrorCode::IoError,
                message: format!(
                    "git merge-base failed ({}): {}",
                    ancestor.status,
                    stderr.trim()
                ),
            });
        }
    }

    let range = format!("{open_commit}..HEAD");
    let raw = run_git(
        repo_root,
        &["log", "--reverse", "--format=%H%x1f%B%x1e", &range],
        false,
    )?;

    let mut commits = Vec::new();
    for entry in raw.split('\x1e') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((sha, body)) = trimmed.split_once('\x1f') else {
            continue;
        };
        let mut ticket_id = None;
        let mut phase = None;
        let mut has_mikado_trailer = false;
        let mut has_transcript_trailer = false;
        for line in body.lines() {
            let line = line.trim();
            if let Some(val) = line.strip_prefix(TRAILER_TICKET) {
                ticket_id = Some(val.trim().to_owned());
            } else if let Some(val) = line.strip_prefix(TRAILER_PHASE) {
                phase = Some(val.trim().to_owned());
            } else if line.starts_with(TRAILER_MIKADO_GOAL) {
                has_mikado_trailer = true;
            } else if line.starts_with(TRAILER_TRANSCRIPT) {
                has_transcript_trailer = true;
            }
        }
        let is_mikado = has_mikado_trailer && ticket_id.is_none();
        let is_transcript = has_transcript_trailer && ticket_id.is_none();
        commits.push(TicketCommit {
            sha: sha.trim().to_owned(),
            ticket_id,
            phase,
            is_mikado,
            is_transcript,
        });
    }
    Ok(commits)
}

pub fn commit_mikado(
    repo_root: &Path,
    goal_id: &str,
    node_id: &str,
    phase: &str,
    subject: &str,
    body: &str,
    rel_paths: &[&str],
) -> Result<String, ToolError> {
    for rel_path in rel_paths {
        stage_path(repo_root, rel_path)?;
    }

    let first_line_subject = subject
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("Mikado state update");
    let trimmed_body = body.trim();
    let trailers = format!(
        "{TRAILER_MIKADO_GOAL} {goal_id}\n{TRAILER_MIKADO_NODE} {node_id}\n{TRAILER_MIKADO_PHASE} {phase}"
    );
    let message = if trimmed_body.is_empty() {
        format!("{first_line_subject}\n\n{trailers}")
    } else {
        format!("{first_line_subject}\n\n{trimmed_body}\n\n{trailers}")
    };

    let mut args = vec!["commit", "-m", &message];
    if !rel_paths.is_empty() {
        args.push("--");
        args.extend_from_slice(rel_paths);
    }

    run_git(repo_root, &args, true)?;
    head_sha(repo_root)
}

pub fn commit_transcript(
    repo_root: &Path,
    transcript_id: &str,
    role: &str,
    phase: &str,
    rel_path: &str,
) -> Result<String, ToolError> {
    stage_path(repo_root, rel_path)?;
    let message = format!(
        "Record {role} transcript ({phase})\n\n{TRAILER_TRANSCRIPT} {transcript_id}"
    );
    run_git(repo_root, &["commit", "-m", &message, "--", rel_path], true)?;
    head_sha(repo_root)
}

pub fn commit_fixup(
    repo_root: &Path,
    open_commit: &str,
    ticket_id: &str,
    phase: &str,
    allow_empty: bool,
    pathspecs: &[&str],
) -> Result<String, ToolError> {
    let fixup_arg = format!("--fixup={open_commit}");
    let msg = format!("{TRAILER_TICKET} {ticket_id}\n{TRAILER_PHASE} {phase}");

    let mut args = vec!["commit", &fixup_arg, "-m", &msg];
    if allow_empty {
        args.push("--allow-empty");
    }
    if !pathspecs.is_empty() {
        args.push("--");
        args.extend_from_slice(pathspecs);
    }

    run_git(repo_root, &args, true)?;
    head_sha(repo_root)
}

pub fn commit_action(repo_root: &Path, ticket_id: &str) -> Result<ActionCommitInfo, ToolError> {
    let _lock = crate::repo_lock::lock_repo(repo_root)?;
    let open_commit = find_open_commit(repo_root, ticket_id)?;
    let protected_dirty = run_git(
        repo_root,
        &[
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            ".sim",
            ".mikado",
            ".droska",
        ],
        false,
    )?;
    if !protected_dirty.trim().is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!(
                "action modified protected .sim/, .mikado/, or .droska/ directory:\n{}",
                protected_dirty.trim_end()
            ),
        });
    }

    run_git(
        repo_root,
        &[
            "add",
            "-A",
            "--",
            ".",
            ":(exclude).sim",
            ":(exclude).mikado",
            ":(exclude).droska",
        ],
        false,
    )?;
    let action_commit = commit_fixup(repo_root, &open_commit, ticket_id, "action", true, &[])?;
    let base_commit = commit_parent(repo_root, &action_commit)?;
    let diff_stat = run_git(
        repo_root,
        &["diff", "--stat", &base_commit, &action_commit],
        false,
    )?
    .trim_end()
    .to_owned();

    Ok(ActionCommitInfo {
        open_commit,
        action_commit,
        diff_stat,
    })
}

pub fn action_diff(repo_root: &Path, ticket_id: &str) -> Result<ActionDiff, ToolError> {
    let open_commit = find_open_commit(repo_root, ticket_id)?;
    let commits = ticket_commits_since(repo_root, &open_commit)?;
    let action_commit = commits
        .iter()
        .rev()
        .find(|c| {
            c.ticket_id.as_deref() == Some(ticket_id) && c.phase.as_deref() == Some("action")
        })
        .map(|c| c.sha.clone())
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("no action commit found for SIM ticket {ticket_id}"),
        })?;

    let base_commit = commit_parent(repo_root, &action_commit)?;
    let diff_stat = run_git(
        repo_root,
        &["diff", "--stat", &base_commit, &action_commit],
        false,
    )?
    .trim_end()
    .to_owned();
    let patch = run_git(
        repo_root,
        &["diff", "--no-ext-diff", &base_commit, &action_commit],
        false,
    )?
    .trim_end()
    .to_owned();
    let revert_diff_stat = run_git(
        repo_root,
        &["diff", "--stat", &action_commit, &base_commit],
        false,
    )?
    .trim_end()
    .to_owned();

    Ok(ActionDiff {
        open_commit,
        action_commit,
        diff_stat,
        patch,
        revert_diff_stat,
    })
}

pub fn reset_to_open_commit(
    repo_root: &Path,
    open_commit: &str,
    ticket_id: &str,
) -> Result<(), ToolError> {
    let commits = ticket_commits_since(repo_root, open_commit)?;
    let action_idx = commits.iter().rposition(|c| {
        c.ticket_id.as_deref() == Some(ticket_id) && c.phase.as_deref() == Some("action")
    });
    let (commits_to_check, reset_target) = match action_idx {
        Some(idx) => (&commits[idx..], commit_parent(repo_root, &commits[idx].sha)?),
        None => {
            let prefix_len = commits
                .iter()
                .take_while(|c| c.is_mikado || c.is_transcript)
                .count();
            let target = if prefix_len > 0 {
                commits[prefix_len - 1].sha.clone()
            } else {
                open_commit.to_owned()
            };
            (&commits[prefix_len..], target)
        }
    };
    let mut preserved_transcripts = Vec::new();
    for commit in commits_to_check {
        if commit.is_transcript {
            preserved_transcripts.push(commit.sha.clone());
            continue;
        }
        if commit.ticket_id.as_deref() != Some(ticket_id) {
            return Err(ToolError {
                code: ToolErrorCode::Conflict,
                message: format!(
                    "cannot revert SIM ticket {ticket_id}: commit {} since target {reset_target} belongs to {:?}",
                    commit.sha, commit.ticket_id
                ),
            });
        }
    }

    run_git(repo_root, &["reset", "--hard", &reset_target], false)?;
    run_git(repo_root, &["clean", "-fd"], false)?;
    for sha in &preserved_transcripts {
        run_git(repo_root, &["cherry-pick", sha], true)?;
    }
    Ok(())
}
