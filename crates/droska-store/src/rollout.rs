//! Isolated `git worktree` sandboxes for parallel RL rollouts and SFT/GRPO dataset export.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use droska_protocol::{ToolError, ToolErrorCode, TranscriptOutcome};
use serde_json::json;

use crate::{map_io_error, ticket_git, transcript};

/// RAII detached `git worktree` sandbox for running an isolated agent rollout.
///
/// Automatically removes the worktree on drop so 100+ parallel rollouts never leave stale worktrees.
pub struct WorktreeSandbox {
    source_repo: PathBuf,
    worktree_dir: PathBuf,
}

impl WorktreeSandbox {
    /// Create a new detached worktree at `worktree_dir` checked out at `base_ref` (e.g. `"HEAD"`).
    pub fn create(
        source_repo: &Path,
        worktree_dir: PathBuf,
        base_ref: &str,
    ) -> Result<Self, ToolError> {
        let base_ref = base_ref.trim();
        if base_ref.is_empty() || base_ref.starts_with('-') {
            return Err(ToolError {
                code: ToolErrorCode::InvalidInput,
                message: "worktree base_ref must be non-empty and must not start with '-'".to_owned(),
            });
        }
        let repo_root = ticket_git::resolve_git_root(source_repo)?;
        if let Some(parent) = worktree_dir.parent() {
            fs::create_dir_all(parent).map_err(|err| map_io_error(err, parent))?;
        }
        let out = Command::new("git")
            .arg("-C")
            .arg(&repo_root)
            .args(["worktree", "add", "--detach"])
            .arg(&worktree_dir)
            .arg(base_ref)
            .output()
            .map_err(|err| ToolError {
                code: ToolErrorCode::IoError,
                message: format!("failed to spawn git worktree add: {err}"),
            })?;
        if !out.status.success() {
            return Err(ToolError {
                code: ToolErrorCode::IoError,
                message: format!(
                    "git worktree add failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ),
            });
        }
        Ok(Self {
            source_repo: repo_root,
            worktree_dir,
        })
    }

    pub fn path(&self) -> &Path {
        &self.worktree_dir
    }
}

impl Drop for WorktreeSandbox {
    fn drop(&mut self) {
        let remove_ok = Command::new("git")
            .arg("-C")
            .arg(&self.source_repo)
            .args(["worktree", "remove", "--force"])
            .arg(&self.worktree_dir)
            .status()
            .is_ok_and(|st| st.success());
        let _ = fs::remove_dir_all(&self.worktree_dir);
        if !remove_ok {
            let _ = Command::new("git")
                .arg("-C")
                .arg(&self.source_repo)
                .args(["worktree", "prune"])
                .status();
        }
    }
}

/// Export succeeded `.droska/transcripts/*.json` conversations as SFT JSONL (one JSON object per line).
pub fn export_sft_jsonl(repo_root: &Path, out_path: &Path) -> Result<usize, ToolError> {
    let all = transcript::list_transcripts(repo_root)?;
    let mut lines = Vec::new();
    for t in all {
        if t.outcome != TranscriptOutcome::Succeeded {
            continue;
        }
        let row = json!({
            "id": t.id,
            "role": t.role,
            "phase": t.phase,
            "mikado_goal_id": t.mikado_goal_id,
            "mikado_node_id": t.mikado_node_id,
            "ticket_id": t.ticket_id,
            "model": t.model,
            "tools": t.tools,
            "messages": t.messages,
        });
        lines.push(serde_json::to_string(&row).map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to serialize SFT row: {err}"),
        })?);
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| map_io_error(err, parent))?;
    }
    let count = lines.len();
    let payload = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    fs::write(out_path, payload).map_err(|err| map_io_error(err, out_path))?;
    Ok(count)
}

/// Export `.droska/transcripts/*.json` grouped by `mikado_goal_id` as GRPO JSONL (one goal group per line).
pub fn export_grpo_jsonl(repo_root: &Path, out_path: &Path) -> Result<usize, ToolError> {
    let all = transcript::list_transcripts(repo_root)?;
    let mut groups: BTreeMap<String, Vec<serde_json::Value>> = BTreeMap::new();
    for t in all {
        let key = t
            .mikado_goal_id
            .clone()
            .unwrap_or_else(|| "ungrouped".to_owned());
        let reward = match t.outcome {
            TranscriptOutcome::Succeeded => 1.0_f64,
            TranscriptOutcome::Failed => 0.0_f64,
        };
        groups.entry(key).or_default().push(json!({
            "id": t.id,
            "role": t.role,
            "phase": t.phase,
            "mikado_node_id": t.mikado_node_id,
            "ticket_id": t.ticket_id,
            "reward": reward,
            "outcome": t.outcome,
            "error": t.error,
            "messages": t.messages,
        }));
    }

    let mut lines = Vec::with_capacity(groups.len());
    for (goal_id, trajectories) in groups {
        let row = json!({
            "mikado_goal_id": goal_id,
            "trajectories": trajectories,
        });
        lines.push(serde_json::to_string(&row).map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to serialize GRPO group: {err}"),
        })?);
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| map_io_error(err, parent))?;
    }
    let count = lines.len();
    let payload = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    fs::write(out_path, payload).map_err(|err| map_io_error(err, out_path))?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use droska_protocol::{
        ConversationTranscript, Role, TranscriptMessage, TranscriptMessageRole,
    };

    fn init_repo(label: &str) -> PathBuf {
        let id = transcript::generate_transcript_id().unwrap();
        let dir = std::env::temp_dir().join(format!(
            "droska-rollout-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("main.rs"), "fn main() {}\n").unwrap();
        for args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Test"],
            vec!["config", "user.email", "test@droska.local"],
            vec!["add", "main.rs"],
            vec!["commit", "-q", "-m", "init"],
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&dir)
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        dir
    }

    #[test]
    fn worktree_sandbox_isolates_edits_and_cleans_up_on_drop() {
        let repo = init_repo("sandbox");
        let wt_path = repo.parent().unwrap().join(format!(
            "droska-wt-{}",
            transcript::generate_transcript_id().unwrap()
        ));
        {
            let sb = WorktreeSandbox::create(&repo, wt_path.clone(), "HEAD").unwrap();
            assert!(sb.path().join("main.rs").is_file());
            fs::write(sb.path().join("main.rs"), "fn main() { println!(\"hi\"); }\n").unwrap();
            // Main repo remains completely untouched and clean
            assert_eq!(fs::read_to_string(repo.join("main.rs")).unwrap(), "fn main() {}\n");
        }
        // Cleaned up automatically on drop
        assert!(!wt_path.exists());
        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn export_sft_and_grpo_jsonl_from_recorded_transcripts() {
        let repo = init_repo("export");
        for (id, outcome) in [
            ("20261218T220001Z-aaa111", TranscriptOutcome::Succeeded),
            ("20261218T220002Z-bbb222", TranscriptOutcome::Failed),
        ] {
            let t = ConversationTranscript {
                id: id.to_owned(),
                role: Role::Requester,
                phase: "plan_experiment".to_owned(),
                mikado_goal_id: Some("goal-rl-1".to_owned()),
                mikado_node_id: Some("node-1".to_owned()),
                ticket_id: None,
                model: Some("Qwen/Qwen4-35B-A3B".to_owned()),
                temperature: serde_json::Number::from_f64(0.8),
                max_tokens: Some(512),
                seed: Some(7),
                started_at: "2026-12-18T22:00:00Z".to_owned(),
                finished_at: "2026-12-18T22:00:02Z".to_owned(),
                outcome,
                error: if outcome == TranscriptOutcome::Failed {
                    Some("failed".to_owned())
                } else {
                    None
                },
                tools: vec![json!({
                    "type": "function",
                    "function": { "name": "read_file" }
                })],
                token_trace: None,
                messages: vec![TranscriptMessage {
                    role: TranscriptMessageRole::User,
                    content: Some("Solve goal".to_owned()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tool_name: None,
                    exit_code: None,
                    prompt_tokens: None,
                    generated_tokens: None,
                }],
            };
            transcript::record_transcript(&repo, &t).unwrap();
        }

        let sft_path = repo.join(".droska/sft.jsonl");
        let grpo_path = repo.join(".droska/grpo.jsonl");
        assert_eq!(export_sft_jsonl(&repo, &sft_path).unwrap(), 1);
        assert_eq!(export_grpo_jsonl(&repo, &grpo_path).unwrap(), 1);

        let sft_raw = fs::read_to_string(&sft_path).unwrap();
        let sft_row: serde_json::Value = serde_json::from_str(sft_raw.trim()).unwrap();
        assert_eq!(
            sft_row["tools"].as_array().unwrap()[0]["function"]["name"],
            "read_file"
        );

        let grpo_raw = fs::read_to_string(&grpo_path).unwrap();
        let group: serde_json::Value = serde_json::from_str(grpo_raw.trim()).unwrap();
        assert_eq!(group["mikado_goal_id"], "goal-rl-1");
        assert_eq!(group["trajectories"].as_array().unwrap().len(), 2);

        let _ = fs::remove_dir_all(&repo);
    }
}
