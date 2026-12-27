use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use droska_protocol::{ToolError, ToolErrorCode};

const TRAILER_TICKET: &str = "Droska-Ticket:";
const TRAILER_PHASE: &str = "Droska-Ticket-Phase:";
const TRAILER_ACTION_BASE: &str = "Droska-Ticket-Action-Base:";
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
    pub action_base: Option<String>,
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

pub fn head_sha(repo_root: &Path) -> Result<String, ToolError> {
    let out = run_git(repo_root, &["rev-parse", "HEAD"], false)?;
    Ok(out.trim().to_owned())
}

pub fn reset_to_commit(repo_root: &Path, commit_sha: &str) -> Result<(), ToolError> {
    let _lock = crate::repo_lock::lock_repo(repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(repo_root)?;
    run_git(repo_root, &["reset", "--hard", commit_sha], false)?;
    run_git(repo_root, &["clean", "-fd"], false)?;
    Ok(())
}

pub fn unstage_path(repo_root: &Path, rel_path: &str) -> Result<(), ToolError> {
    run_git(repo_root, &["reset", "-q", "HEAD", "--", rel_path], false)?;
    Ok(())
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
    let _lock = crate::repo_lock::lock_repo(repo_root)?;
    let raw = run_git(
        repo_root,
        &["--no-optional-locks", "status", "--porcelain=v1", "--untracked-files=all"],
        false,
    )?;
    if raw.trim().is_empty() {
        Ok(String::new())
    } else {
        Ok(raw.trim_end().to_owned())
    }
}

/// Capture uncommitted `git status --porcelain=v1` and `git diff` output before discarding a failed gate attempt.
pub fn uncommitted_diff(repo_root: &Path) -> Result<String, ToolError> {
    let _lock = crate::repo_lock::lock_repo(repo_root)?;
    let status = run_git(
        repo_root,
        &["--no-optional-locks", "status", "--porcelain=v1", "--untracked-files=all"],
        false,
    )?;
    let diff = run_git(
        repo_root,
        &["--no-optional-locks", "diff", "--no-ext-diff", "--no-color"],
        false,
    )?;
    let mut out = String::new();
    if !status.trim().is_empty() {
        out.push_str("status:\n");
        out.push_str(status.trim_end());
    }
    if !diff.trim().is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str("diff:\n");
        out.push_str(diff.trim_end());
    }
    Ok(out)
}

/// Discard all uncommitted tracked changes and untracked non-ignored files in `repo_root`.
pub fn reset_worktree(repo_root: &Path) -> Result<(), ToolError> {
    let _lock = crate::repo_lock::lock_repo(repo_root)?;
    let _state_lock = crate::repo_lock::lock_state(repo_root)?;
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
    let rel_ticket_path = format!(".droska/tickets/{ticket_id}.md");
    stage_path(repo_root, &rel_ticket_path)?;

    let first_line_subject = subject
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("ticket");
    let message = format!(
        "{first_line_subject}\n\n{}\n\n{TRAILER_TICKET} {ticket_id}\n{TRAILER_PHASE} open",
        rationale.trim()
    );
    run_git(
        repo_root,
        &["commit", "-m", &message, "--", &rel_ticket_path],
        true,
    )?;
    head_sha(repo_root)
}

pub fn find_open_commit(repo_root: &Path, ticket_id: &str) -> Result<String, ToolError> {
    if !has_commits(repo_root)? {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("no opening commit found for ticket {ticket_id}"),
        });
    }
    let rel_ticket_path = format!(".droska/tickets/{ticket_id}.md");
    let raw = run_git(
        repo_root,
        &[
            "log",
            "--diff-filter=A",
            "-n",
            "1",
            "--format=%H",
            "--",
            &rel_ticket_path,
        ],
        false,
    )?;
    raw.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("no opening commit found for ticket {ticket_id}"),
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
        &["log", "--reverse", "--format=%H%x1f%(trailers:only,unfold)%x1e", &range],
        false,
    )?;

    let mut commits = Vec::new();
    for entry in raw.split('\x1e') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((sha, trailers)) = trimmed.split_once('\x1f') else {
            continue;
        };
        let mut ticket_id = None;
        let mut phase = None;
        let mut action_base = None;
        let mut has_mikado_trailer = false;
        let mut has_transcript_trailer = false;
        for line in trailers.lines() {
            let line = line.trim();
            if let Some(val) = line.strip_prefix(TRAILER_TICKET) {
                ticket_id = Some(val.trim().to_owned());
            } else if let Some(val) = line.strip_prefix(TRAILER_PHASE) {
                phase = Some(val.trim().to_owned());
            } else if let Some(val) = line.strip_prefix(TRAILER_ACTION_BASE) {
                action_base = Some(val.trim().to_owned());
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
            action_base,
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
    let pre = head_sha(repo_root)?;
    commit_action_since(repo_root, ticket_id, &pre)
}

pub fn commit_action_since(
    repo_root: &Path,
    ticket_id: &str,
    base_head: &str,
) -> Result<ActionCommitInfo, ToolError> {
    let _lock = crate::repo_lock::lock_repo(repo_root)?;
    let open_commit = find_open_commit(repo_root, ticket_id)?;
    let protected_dirty = run_git(
        repo_root,
        &[
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            ".droska",
            ":(exclude).droska/wizards",
        ],
        false,
    )?;
    if !protected_dirty.trim().is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!(
                "action modified protected .droska/ directory:\n{}",
                protected_dirty.trim_end()
            ),
        });
    }

    run_git(repo_root, &["add", "-A", "--", "."], false)?;
    let fixup_arg = format!("--fixup={open_commit}");
    let msg = format!(
        "{TRAILER_TICKET} {ticket_id}\n{TRAILER_PHASE} action\n{TRAILER_ACTION_BASE} {base_head}"
    );
    run_git(
        repo_root,
        &["commit", &fixup_arg, "-m", &msg, "--allow-empty"],
        true,
    )?;
    let action_commit = head_sha(repo_root)?;
    let diff_stat = run_git(
        repo_root,
        &["diff", "--stat", base_head, &action_commit],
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
    let _lock = crate::repo_lock::lock_repo(repo_root)?;
    let open_commit = find_open_commit(repo_root, ticket_id)?;
    let commits = ticket_commits_since(repo_root, &open_commit)?;
    let action_entry = commits
        .iter()
        .rev()
        .find(|c| {
            c.ticket_id.as_deref() == Some(ticket_id) && c.phase.as_deref() == Some("action")
        })
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("no action commit found for ticket {ticket_id}"),
        })?;
    let action_commit = action_entry.sha.clone();

    let base_commit = match &action_entry.action_base {
        Some(base) => base.clone(),
        None => commit_parent(repo_root, &action_commit)?,
    };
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
    let pre_reset_head = head_sha(repo_root)?;
    let commits = ticket_commits_since(repo_root, open_commit)?;
    let action_idx = commits.iter().rposition(|c| {
        c.ticket_id.as_deref() == Some(ticket_id) && c.phase.as_deref() == Some("action")
    });
    let mut preserved_commits = Vec::new();
    let reset_target = match action_idx {
        Some(idx) => {
            let target = match &commits[idx].action_base {
                Some(base) => base.clone(),
                None => commit_parent(repo_root, &commits[idx].sha)?,
            };
            let start_idx = if target == open_commit {
                0
            } else if let Some(pos) = commits[..idx].iter().position(|c| c.sha == target) {
                pos + 1
            } else {
                idx
            };
            for commit in &commits[start_idx..idx] {
                if commit.is_transcript {
                    preserved_commits.push(commit.sha.clone());
                    continue;
                }
                if commit.ticket_id.is_some() || commit.is_mikado {
                    return Err(ToolError {
                        code: ToolErrorCode::Conflict,
                        message: format!(
                            "cannot revert ticket {ticket_id}: commit {} since target {target} belongs to {:?}",
                            commit.sha, commit.ticket_id
                        ),
                    });
                }
            }
            for commit in &commits[idx..] {
                if commit.is_transcript || commit.is_mikado {
                    preserved_commits.push(commit.sha.clone());
                    continue;
                }
                if commit.ticket_id.as_deref() != Some(ticket_id) {
                    return Err(ToolError {
                        code: ToolErrorCode::Conflict,
                        message: format!(
                            "cannot revert ticket {ticket_id}: commit {} since target {target} belongs to {:?}",
                            commit.sha, commit.ticket_id
                        ),
                    });
                }
            }
            target
        }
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
            for commit in &commits[prefix_len..] {
                if commit.is_transcript || commit.is_mikado {
                    preserved_commits.push(commit.sha.clone());
                    continue;
                }
                if commit.ticket_id.as_deref() != Some(ticket_id) {
                    return Err(ToolError {
                        code: ToolErrorCode::Conflict,
                        message: format!(
                            "cannot revert ticket {ticket_id}: commit {} since target {target} belongs to {:?}",
                            commit.sha, commit.ticket_id
                        ),
                    });
                }
            }
            target
        }
    };

    run_git(repo_root, &["reset", "--hard", &reset_target], false)?;
    run_git(repo_root, &["clean", "-fd"], false)?;
    for sha in &preserved_commits {
        if let Err(err) = run_git(repo_root, &["cherry-pick", sha], true) {
            let _ = run_git(repo_root, &["cherry-pick", "--abort"], true);
            let _ = run_git(repo_root, &["reset", "--hard", &pre_reset_head], false);
            return Err(err);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_git_repo(prefix: &str) -> PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-ticket-git-{prefix}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(dir.join(".droska/tickets")).unwrap();
        let run = |args: &[&str]| {
            let st = Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(args)
                .status()
                .unwrap();
            assert!(st.success(), "git {:?} failed", args);
        };
        run(&["init", "-q"]);
        run(&["config", "user.email", "t@example.com"]);
        run(&["config", "user.name", "t"]);
        fs::write(dir.join("base.txt"), "base\n").unwrap();
        run(&["add", "base.txt"]);
        run(&["commit", "-q", "-m", "initial"]);
        dir
    }

    #[test]
    fn trailer_parsing_ignores_spoofed_body_lines() {
        let dir = temp_git_repo("spoof");
        let ticket_id = "20261219T000000Z-aaaaaa";
        fs::write(dir.join(".droska/tickets").join(format!("{ticket_id}.md")), "body").unwrap();
        let open_sha = commit_open(&dir, ticket_id, "Open", "open").unwrap();

        fs::write(dir.join("work.txt"), "x").unwrap();
        run_git(&dir, &["add", "work.txt"], false).unwrap();
        run_git(
            &dir,
            &[
                "commit",
                "-m",
                "Subject\n\nDroska-Transcript: fake\n\nNormal body paragraph",
            ],
            true,
        )
        .unwrap();

        let commits = ticket_commits_since(&dir, &open_sha).unwrap();
        assert_eq!(commits.len(), 1);
        assert!(!commits[0].is_transcript);
        assert!(!commits[0].is_mikado);
        assert!(commits[0].ticket_id.is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn action_base_captures_and_reverts_wizard_commits() {
        let dir = temp_git_repo("wizard-commit");
        let ticket_id = "20261219T000000Z-bbbbbb";
        fs::write(dir.join(".droska/tickets").join(format!("{ticket_id}.md")), "body").unwrap();
        let open_sha = commit_open(&dir, ticket_id, "Open", "open").unwrap();

        // Capture base before wizard action starts.
        let pre_action = head_sha(&dir).unwrap();

        // Simulate wizard creating its own commit via bash during execution.
        fs::write(dir.join("wizard_commit.txt"), "oops\n").unwrap();
        run_git(&dir, &["add", "wizard_commit.txt"], false).unwrap();
        run_git(&dir, &["commit", "-m", "wizard internal commit"], true).unwrap();

        // Plus an uncommitted file captured by commit_action_since.
        fs::write(dir.join("wizard_edit.txt"), "dirty\n").unwrap();
        commit_action_since(&dir, ticket_id, &pre_action).unwrap();

        let diff = action_diff(&dir, ticket_id).unwrap();
        assert!(diff.diff_stat.contains("wizard_commit.txt"));
        assert!(diff.diff_stat.contains("wizard_edit.txt"));

        reset_to_open_commit(&dir, &open_sha, ticket_id).unwrap();
        assert!(!dir.join("wizard_commit.txt").exists());
        assert!(!dir.join("wizard_edit.txt").exists());
        assert_eq!(head_sha(&dir).unwrap(), open_sha);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reset_to_open_commit_preserves_mikado_and_transcript_commits_after_action() {
        let dir = temp_git_repo("preserve-mikado-after-action");
        let ticket_id = "20261219T000000Z-cccccc";
        fs::write(dir.join(".droska/tickets").join(format!("{ticket_id}.md")), "body").unwrap();
        let open_sha = commit_open(&dir, ticket_id, "Open", "open").unwrap();

        let pre_action = head_sha(&dir).unwrap();
        fs::write(dir.join("broken.txt"), "broken\n").unwrap();
        commit_action_since(&dir, ticket_id, &pre_action).unwrap();

        // Simulate a transcript commit recorded after the action commit.
        fs::create_dir_all(dir.join(".droska/transcripts")).unwrap();
        fs::write(dir.join(".droska/transcripts/tr1.json"), "{}\n").unwrap();
        run_git(&dir, &["add", ".droska/transcripts/tr1.json"], false).unwrap();
        run_git(
            &dir,
            &[
                "commit",
                "-m",
                &format!("Transcript tr1\n\n{TRAILER_TRANSCRIPT} tr1"),
            ],
            true,
        )
        .unwrap();

        // Simulate a Mikado prerequisite commit recorded after the action commit (before revert).
        fs::create_dir_all(dir.join(".droska/mikado")).unwrap();
        fs::write(dir.join(".droska/mikado/prereq.md"), "prereq\n").unwrap();
        commit_mikado(
            &dir,
            "goal-1",
            "prereq",
            "add_prerequisites",
            "Mikado prereq",
            "Added prerequisite before revert",
            &[".droska/mikado/prereq.md"],
        )
        .unwrap();

        reset_to_open_commit(&dir, &open_sha, ticket_id).unwrap();
        assert!(!dir.join("broken.txt").exists());
        assert_eq!(
            fs::read_to_string(dir.join(".droska/mikado/prereq.md")).unwrap(),
            "prereq\n"
        );
        assert_eq!(
            fs::read_to_string(dir.join(".droska/transcripts/tr1.json")).unwrap(),
            "{}\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn commit_action_allows_droska_wizards_but_rejects_protected_droska_metadata() {
        let dir = temp_git_repo("wizards-vs-protected");
        let ticket_id = "20261228T000000Z-dddddd";
        fs::write(
            dir.join(".droska/tickets").join(format!("{ticket_id}.md")),
            "body",
        )
        .unwrap();
        let open_sha = commit_open(&dir, ticket_id, "Open", "open").unwrap();

        let pre_action = head_sha(&dir).unwrap();
        fs::create_dir_all(dir.join(".droska/wizards")).unwrap();
        fs::write(dir.join(".droska/wizards/my_tool.md"), "wizard\n").unwrap();
        commit_action_since(&dir, ticket_id, &pre_action).unwrap();

        let diff = action_diff(&dir, ticket_id).unwrap();
        assert!(diff.diff_stat.contains(".droska/wizards/my_tool.md"));

        reset_to_open_commit(&dir, &open_sha, ticket_id).unwrap();
        assert!(!dir.join(".droska/wizards/my_tool.md").exists());

        for (rel_path, parent) in [
            (".droska/tickets/tamper.md", ".droska/tickets"),
            (".droska/mikado/tamper.md", ".droska/mikado"),
            (".droska/evil.txt", ".droska"),
        ] {
            fs::create_dir_all(dir.join(parent)).unwrap();
            fs::write(dir.join(rel_path), "bad\n").unwrap();
            let err = commit_action_since(&dir, ticket_id, &open_sha).unwrap_err();
            assert_eq!(err.code, ToolErrorCode::Conflict, "path={rel_path}");
            fs::remove_file(dir.join(rel_path)).unwrap();
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
