use std::io::Read;
use std::process::{Command, Stdio};

use droska_protocol::{
    GitDiffArgs, GitDiffOutput, GitLogArgs, GitLogEntry, GitLogOutput, ToolError, ToolErrorCode,
};

use droska_store::ticket_git;

use crate::resolve_non_empty_path;

pub const DEFAULT_GIT_LOG_MAX_COUNT: usize = 20;
pub const DEFAULT_GIT_DIFF_MAX_BYTES: usize = 64 * 1024;
pub const MAX_GIT_DIFF_BYTES: usize = 1_048_576;

/// Read-only `git log` returning recent commits for a repository (optionally scoped to a path).
pub fn git_log(args: &GitLogArgs) -> Result<GitLogOutput, ToolError> {
    let root_path = resolve_non_empty_path(&args.root)?;
    let repo_root = ticket_git::resolve_git_root(&root_path)?;
    let max_count = args.max_count.unwrap_or(DEFAULT_GIT_LOG_MAX_COUNT).clamp(1, 200);

    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(&repo_root)
        .arg("--no-optional-locks")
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

fn validate_git_ref(raw: &str, field: &str) -> Result<String, ToolError> {
    let trimmed = raw.trim();
    if trimmed.starts_with('-') {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("{field} must not start with '-'"),
        });
    }
    Ok(trimmed.to_owned())
}

/// Read-only `git diff` between two refs (or working tree) with byte truncation.
pub fn git_diff(args: &GitDiffArgs) -> Result<GitDiffOutput, ToolError> {
    let root_path = resolve_non_empty_path(&args.root)?;
    let repo_root = ticket_git::resolve_git_root(&root_path)?;
    let max_bytes = args
        .max_bytes
        .unwrap_or(DEFAULT_GIT_DIFF_MAX_BYTES)
        .clamp(256, MAX_GIT_DIFF_BYTES);

    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(&repo_root)
        .arg("--no-optional-locks")
        .arg("diff");
    if let Some(ref from) = args.from_ref
        && !from.trim().is_empty()
    {
        cmd.arg(validate_git_ref(from, "from_ref")?);
    }
    if let Some(ref to) = args.to_ref
        && !to.trim().is_empty()
    {
        cmd.arg(validate_git_ref(to, "to_ref")?);
    }
    if let Some(ref p) = args.path
        && !p.trim().is_empty()
    {
        cmd.arg("--").arg(p);
    }

    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to run git diff: {err}"),
        })?;

    let stdout_pipe = child.stdout.take().expect("piped stdout");
    let stderr_pipe = child.stderr.take().expect("piped stderr");
    let stderr_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.take(16 * 1024).read_to_end(&mut buf);
        buf
    });

    let mut out_bytes = Vec::new();
    let read_res = stdout_pipe
        .take((max_bytes + 1) as u64)
        .read_to_end(&mut out_bytes);
    let truncated = out_bytes.len() > max_bytes;
    if truncated {
        out_bytes.truncate(max_bytes);
        let _ = child.kill();
    }
    let status = child.wait().map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed waiting on git diff: {err}"),
    })?;
    let stderr_bytes = stderr_thread.join().unwrap_or_default();
    if let Err(err) = read_res {
        return Err(ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed reading git diff output: {err}"),
        });
    }
    if !truncated && !status.success() {
        return Err(ToolError {
            code: ToolErrorCode::IoError,
            message: format!(
                "git diff failed: {}",
                String::from_utf8_lossy(&stderr_bytes).trim()
            ),
        });
    }

    let mut end = out_bytes.len();
    if truncated {
        while end > 0 {
            match std::str::from_utf8(&out_bytes[..end]) {
                Ok(_) => break,
                Err(err) => {
                    if err.error_len().is_some() {
                        break;
                    }
                    end = err.valid_up_to();
                }
            }
        }
    }
    let diff = String::from_utf8_lossy(&out_bytes[..end]).into_owned();

    Ok(GitDiffOutput {
        root: repo_root.to_string_lossy().into_owned(),
        diff,
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn git_diff_rejects_flag_injection_and_truncates() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-git-read-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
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
        let file = dir.join("big.txt");
        fs::write(&file, "line\n").unwrap();
        run(&["add", "big.txt"]);
        run(&["commit", "-q", "-m", "init"]);

        let target = dir.join("pwned.txt");
        let err = git_diff(&GitDiffArgs {
            root: dir.to_string_lossy().into_owned(),
            from_ref: Some(format!("--output={}", target.display())),
            to_ref: None,
            path: None,
            max_bytes: None,
        })
        .unwrap_err();
        assert_eq!(err.code, ToolErrorCode::InvalidInput);
        assert!(!target.exists());

        let err = git_diff(&GitDiffArgs {
            root: dir.to_string_lossy().into_owned(),
            from_ref: Some("--no-index".to_owned()),
            to_ref: Some("/etc/hosts".to_owned()),
            path: Some("big.txt".to_owned()),
            max_bytes: None,
        })
        .unwrap_err();
        assert_eq!(err.code, ToolErrorCode::InvalidInput);

        fs::write(&file, "a".repeat(2000)).unwrap();
        let out = git_diff(&GitDiffArgs {
            root: dir.to_string_lossy().into_owned(),
            from_ref: Some("HEAD".to_owned()),
            to_ref: None,
            path: None,
            max_bytes: Some(256),
        })
        .unwrap();
        assert!(out.truncated);
        assert!(out.diff.len() <= 256);
        assert!(!out.diff.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
