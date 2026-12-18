use std::process::Command;

use droska_protocol::{
    GitDiffArgs, GitDiffOutput, GitLogArgs, GitLogEntry, GitLogOutput, ToolError, ToolErrorCode,
};

use crate::{resolve_non_empty_path, sim_git};

pub const DEFAULT_GIT_LOG_MAX_COUNT: usize = 20;
pub const DEFAULT_GIT_DIFF_MAX_BYTES: usize = 64 * 1024;

/// Read-only `git log` returning recent commits for a repository (optionally scoped to a path).
pub fn git_log(args: &GitLogArgs) -> Result<GitLogOutput, ToolError> {
    let root_path = resolve_non_empty_path(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&root_path)?;
    let max_count = args.max_count.unwrap_or(DEFAULT_GIT_LOG_MAX_COUNT).clamp(1, 200);

    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(&repo_root)
        .arg("log")
        .arg(format!("-n{max_count}"))
        .arg("--format=%H%x1f%an%x1f%aI%x1f%s%x1e");
    if let Some(ref p) = args.path
        && !p.trim().is_empty()
    {
        cmd.arg("--").arg(p);
    }

    let out = cmd.output().map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to run git log: {err}"),
    })?;
    if !out.status.success() {
        return Err(ToolError {
            code: ToolErrorCode::IoError,
            message: format!(
                "git log failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        });
    }

    let raw = String::from_utf8_lossy(&out.stdout);
    let mut commits = Vec::new();
    for rec in raw.split('\x1e') {
        let trimmed = rec.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\x1f').collect();
        if parts.len() >= 4 {
            commits.push(GitLogEntry {
                sha: parts[0].to_owned(),
                author: parts[1].to_owned(),
                date: parts[2].to_owned(),
                subject: parts[3].to_owned(),
            });
        }
    }

    Ok(GitLogOutput {
        root: repo_root.to_string_lossy().into_owned(),
        commits,
    })
}

/// Read-only `git diff` between two refs (or working tree) with byte truncation.
pub fn git_diff(args: &GitDiffArgs) -> Result<GitDiffOutput, ToolError> {
    let root_path = resolve_non_empty_path(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&root_path)?;
    let max_bytes = args.max_bytes.unwrap_or(DEFAULT_GIT_DIFF_MAX_BYTES).max(256);

    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(&repo_root).arg("diff");
    if let Some(ref from) = args.from_ref
        && !from.trim().is_empty()
    {
        cmd.arg(from);
    }
    if let Some(ref to) = args.to_ref
        && !to.trim().is_empty()
    {
        cmd.arg(to);
    }
    if let Some(ref p) = args.path
        && !p.trim().is_empty()
    {
        cmd.arg("--").arg(p);
    }

    let out = cmd.output().map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to run git diff: {err}"),
    })?;
    if !out.status.success() {
        return Err(ToolError {
            code: ToolErrorCode::IoError,
            message: format!(
                "git diff failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        });
    }

    let full = String::from_utf8_lossy(&out.stdout);
    let truncated = full.len() > max_bytes;
    let diff = if truncated {
        let mut end = max_bytes;
        while end > 0 && !full.is_char_boundary(end) {
            end -= 1;
        }
        full[..end].to_owned()
    } else {
        full.into_owned()
    };

    Ok(GitDiffOutput {
        root: repo_root.to_string_lossy().into_owned(),
        diff,
        truncated,
    })
}
