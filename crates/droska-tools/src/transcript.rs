use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use droska_protocol::{
    ConversationTranscript, GetTranscriptArgs, GetTranscriptOutput, Role, SearchTranscriptsArgs,
    SearchTranscriptsOutput, ToolError, ToolErrorCode, TranscriptMessage, TranscriptRecordOutput,
    TranscriptSearchHit,
};
use jiff::Timestamp;

use crate::{map_io_error, resolve_non_empty_path, sim_git};

pub const TRANSCRIPTS_REL_DIR: &str = ".droska/transcripts";
pub const DEFAULT_MAX_SEARCH_RESULTS: usize = 20;
const MAX_SNIPPET_CHARS: usize = 240;

/// Generate a collision-resistant sortable transcript ID (`YYYYMMDDTHHMMSSZ-<6 hex>`).
pub fn generate_transcript_id() -> Result<String, ToolError> {
    let ts = Timestamp::now().strftime("%Y%m%dT%H%M%SZ").to_string();
    let mut rnd = [0u8; 3];
    getrandom::fill(&mut rnd).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to generate transcript id randomness: {err}"),
    })?;
    Ok(format!("{ts}-{:02x}{:02x}{:02x}", rnd[0], rnd[1], rnd[2]))
}

fn role_slug(role: Role) -> &'static str {
    match role {
        Role::Human => "human",
        Role::Requester => "requester",
        Role::WootWizard => "wizard",
        Role::Verifier => "verifier",
    }
}

fn validate_transcript_id(id: &str) -> Result<(), ToolError> {
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("invalid transcript id '{id}'"),
        });
    }
    Ok(())
}

/// Atomically persist `transcript` to `<repo_root>/.droska/transcripts/<id>.json` and commit it to git.
pub fn record_transcript(
    root: &Path,
    transcript: &ConversationTranscript,
) -> Result<TranscriptRecordOutput, ToolError> {
    validate_transcript_id(&transcript.id)?;
    let repo_root = sim_git::resolve_git_root(root)?;
    let _lock = crate::repo_lock::lock_repo(&repo_root)?;
    let dir = repo_root.join(TRANSCRIPTS_REL_DIR);
    fs::create_dir_all(&dir).map_err(|err| map_io_error(err, &dir))?;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let rel_path = format!("{TRANSCRIPTS_REL_DIR}/{}.json", transcript.id);
    let file_path = repo_root.join(&rel_path);
    let tmp_path = dir.join(format!(".{}.tmp.{}.{seq}", transcript.id, std::process::id()));

    let json = serde_json::to_string_pretty(transcript).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to serialize transcript {}: {err}", transcript.id),
    })?;
    let write_res = (|| -> std::io::Result<()> {
        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        tmp_file.write_all(json.as_bytes())?;
        tmp_file.write_all(b"\n")?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, &file_path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(map_io_error(err, &file_path));
    }

    let commit_sha = match sim_git::commit_transcript(
        &repo_root,
        &transcript.id,
        role_slug(transcript.role),
        &transcript.phase,
        &rel_path,
    ) {
        Ok(sha) => sha,
        Err(err) => {
            let _ = sim_git::unstage_path(&repo_root, &rel_path);
            let _ = fs::remove_file(&file_path);
            return Err(err);
        }
    };

    Ok(TranscriptRecordOutput {
        id: transcript.id.clone(),
        file_path: file_path.to_string_lossy().into_owned(),
        commit_sha,
    })
}

/// Load a single [`ConversationTranscript`] from a JSON file on disk.
pub fn load_transcript(path: &Path) -> Result<ConversationTranscript, ToolError> {
    let raw = fs::read_to_string(path).map_err(|err| map_io_error(err, path))?;
    serde_json::from_str(&raw).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to parse transcript {}: {err}", path.display()),
    })
}

/// Load all recorded transcripts from `<repo_root>/.droska/transcripts/`, sorted by ID.
pub fn list_transcripts(root: &Path) -> Result<Vec<ConversationTranscript>, ToolError> {
    let repo_root = sim_git::resolve_git_root(root)?;
    let dir = repo_root.join(TRANSCRIPTS_REL_DIR);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(&dir).map_err(|err| map_io_error(err, &dir))? {
        let entry = entry.map_err(|err| map_io_error(err, &dir))?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("json") {
            entries.push(load_transcript(&path)?);
        }
    }
    entries.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(entries)
}

fn truncate_snippet(text: &str) -> String {
    let compact: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = compact.chars();
    let prefix: String = chars.by_ref().take(MAX_SNIPPET_CHARS).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

fn extract_match_snippet(text: &str, needle_lower: &str) -> Option<String> {
    let lower = text.to_lowercase();
    let pos = lower.find(needle_lower)?;
    let start_byte = lower
        .char_indices()
        .map(|(i, _)| i)
        .take_while(|&i| i <= pos.saturating_sub(60))
        .last()
        .unwrap_or(0);
    Some(truncate_snippet(&lower[start_byte..]))
}

fn message_searchable_text(msg: &TranscriptMessage) -> String {
    let mut parts = Vec::new();
    if let Some(c) = &msg.content {
        parts.push(c.as_str());
    }
    if let Some(r) = &msg.reasoning {
        parts.push(r.as_str());
    }
    if let Some(name) = &msg.tool_name {
        parts.push(name.as_str());
    }
    let mut owned = parts.join("\n");
    for tc in &msg.tool_calls {
        if !owned.is_empty() {
            owned.push('\n');
        }
        owned.push_str(&tc.name);
        owned.push(' ');
        owned.push_str(&tc.arguments.to_string());
    }
    owned
}

/// Fetch a single recorded transcript by ID, with optional message pagination.
pub fn get_transcript(args: &GetTranscriptArgs) -> Result<GetTranscriptOutput, ToolError> {
    validate_transcript_id(&args.transcript_id)?;
    let root_path = resolve_non_empty_path(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&root_path)?;
    let file_path = repo_root
        .join(TRANSCRIPTS_REL_DIR)
        .join(format!("{}.json", args.transcript_id));
    let mut transcript = load_transcript(&file_path)?;
    let total_messages = transcript.messages.len();
    let start = args.message_start.unwrap_or(0).min(total_messages);
    let max_messages = args.max_messages.unwrap_or(total_messages);
    let end = start.saturating_add(max_messages).min(total_messages);
    let truncated = end < total_messages;
    transcript.messages = transcript.messages[start..end].to_vec();
    Ok(GetTranscriptOutput {
        transcript,
        total_messages,
        message_start: start,
        truncated,
    })
}

/// Search recorded transcripts in `<root>/.droska/transcripts/` with optional metadata and text filters.
pub fn search_transcripts(
    args: &SearchTranscriptsArgs,
) -> Result<SearchTranscriptsOutput, ToolError> {
    let root_path = resolve_non_empty_path(&args.root)?;
    let repo_root = sim_git::resolve_git_root(&root_path)?;
    let all = list_transcripts(&repo_root)?;
    let total_transcripts = all.len();
    let max_results = args.max_results.unwrap_or(DEFAULT_MAX_SEARCH_RESULTS).max(1);
    let needle_lower = args
        .query
        .as_deref()
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(str::to_lowercase);

    let mut hits = Vec::new();
    let mut total_hits = 0usize;

    for t in &all {
        if let Some(ref gid) = args.mikado_goal_id
            && t.mikado_goal_id.as_deref() != Some(gid.as_str())
        {
            continue;
        }
        if let Some(ref nid) = args.mikado_node_id
            && t.mikado_node_id.as_deref() != Some(nid.as_str())
        {
            continue;
        }
        if let Some(ref tid) = args.sim_ticket_id
            && t.sim_ticket_id.as_deref() != Some(tid.as_str())
        {
            continue;
        }
        if let Some(role) = args.role
            && t.role != role
        {
            continue;
        }
        if let Some(outcome) = args.outcome
            && t.outcome != outcome
        {
            continue;
        }

        let file_path = repo_root
            .join(TRANSCRIPTS_REL_DIR)
            .join(format!("{}.json", t.id))
            .to_string_lossy()
            .into_owned();

        let matched: Option<(Option<usize>, String)> = if let Some(ref needle) = needle_lower {
            let mut found = None;
            for (idx, msg) in t.messages.iter().enumerate() {
                let text = message_searchable_text(msg);
                if let Some(snippet) = extract_match_snippet(&text, needle) {
                    found = Some((Some(idx), snippet));
                    break;
                }
            }
            if found.is_none()
                && let Some(err) = &t.error
                && let Some(snippet) = extract_match_snippet(err, needle)
            {
                found = Some((None, snippet));
            }
            if found.is_none() && t.phase.to_lowercase().contains(needle) {
                found = Some((None, truncate_snippet(&t.phase)));
            }
            found
        } else {
            let summary = t
                .error
                .as_deref()
                .or_else(|| {
                    t.messages
                        .iter()
                        .rev()
                        .find_map(|m| m.content.as_deref().or(m.reasoning.as_deref()))
                })
                .unwrap_or(&t.phase);
            Some((None, truncate_snippet(summary)))
        };

        if let Some((message_index, snippet)) = matched {
            total_hits += 1;
            if hits.len() < max_results {
                hits.push(TranscriptSearchHit {
                    transcript_id: t.id.clone(),
                    file_path,
                    role: t.role,
                    phase: t.phase.clone(),
                    mikado_goal_id: t.mikado_goal_id.clone(),
                    mikado_node_id: t.mikado_node_id.clone(),
                    sim_ticket_id: t.sim_ticket_id.clone(),
                    outcome: t.outcome,
                    started_at: t.started_at.clone(),
                    message_index,
                    snippet,
                });
            }
        }
    }

    Ok(SearchTranscriptsOutput {
        root: repo_root.to_string_lossy().into_owned(),
        total_transcripts,
        total_hits,
        truncated: total_hits > hits.len(),
        hits,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;

    use droska_protocol::{
        SimAction, SimMarkExecutedArgs, SimMarkRevertedArgs, SimOpenArgs, SimOutput,
        SimRequestRevertArgs, TranscriptMessage, TranscriptMessageRole, TranscriptOutcome,
    };

    use super::*;
    use crate::sim;

    fn init_temp_git(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "droska-transcript-{label}-{}-{}",
            std::process::id(),
            generate_transcript_id().unwrap()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("hello.txt"), "initial\n").unwrap();
        for args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Test"],
            vec!["config", "user.email", "test@droska.local"],
            vec!["add", "hello.txt"],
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

    fn sample_transcript(id: &str, ticket_id: Option<&str>) -> ConversationTranscript {
        ConversationTranscript {
            id: id.to_owned(),
            role: Role::WootWizard,
            phase: "execute_wizard".to_owned(),
            mikado_goal_id: Some("goal-1".to_owned()),
            mikado_node_id: Some("node-1".to_owned()),
            sim_ticket_id: ticket_id.map(str::to_owned),
            model: Some("Qwen/Qwen4-35B-A3B".to_owned()),
            temperature: serde_json::Number::from_f64(0.0),
            max_tokens: Some(512),
            seed: Some(42),
            started_at: "2026-12-18T20:00:00Z".to_owned(),
            finished_at: "2026-12-18T20:00:05Z".to_owned(),
            outcome: TranscriptOutcome::Succeeded,
            error: None,
            messages: vec![
                TranscriptMessage {
                    role: TranscriptMessageRole::System,
                    content: Some("You are a wizard.".to_owned()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tool_name: None,
                    exit_code: None,
                    prompt_tokens: None,
                    generated_tokens: None,
                },
                TranscriptMessage {
                    role: TranscriptMessageRole::Assistant,
                    content: Some("Running edit.".to_owned()),
                    reasoning: Some("Need to update hello.txt".to_owned()),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tool_name: None,
                    exit_code: None,
                    prompt_tokens: Some(42),
                    generated_tokens: Some(12),
                },
            ],
        }
    }

    #[test]
    fn record_and_list_transcripts_commits_cleanly() {
        let dir = init_temp_git("basic");
        let t = sample_transcript("20261218T200000Z-abc123", None);
        let out = record_transcript(&dir, &t).unwrap();
        assert!(!out.commit_sha.is_empty());
        assert_eq!(sim::worktree_status(&dir).unwrap(), "");

        let loaded = list_transcripts(&dir).unwrap();
        assert_eq!(loaded, vec![t]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn transcript_survives_sim_revert() {
        let dir = init_temp_git("revert");
        let root = dir.to_string_lossy().into_owned();

        let opened = match sim::dispatch(
            Role::Requester,
            &SimAction::Open(SimOpenArgs {
                root: root.clone(),
                subject: "Try risky change".to_owned(),
                rationale: "Test revert preservation".to_owned(),
                tool_call: None,
                predicted_outcome: "hello.txt updated".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            SimOutput::Open(t) => t,
            other => panic!("unexpected: {other:?}"),
        };

        // Simulate wizard editing a file, marking executed, then verifier recording a transcript
        // before requesting and applying a revert.
        fs::write(dir.join("hello.txt"), "broken\n").unwrap();
        sim::dispatch(
            Role::WootWizard,
            &SimAction::MarkExecuted(SimMarkExecutedArgs {
                root: root.clone(),
                id: opened.id.clone(),
                execution_summary: "Wrote broken content".to_owned(),
            }),
        )
        .unwrap();

        let t = sample_transcript("20261218T200001Z-def456", Some(&opened.id));
        record_transcript(&dir, &t).unwrap();

        sim::dispatch(
            Role::Verifier,
            &SimAction::RequestRevert(SimRequestRevertArgs {
                root: root.clone(),
                id: opened.id.clone(),
                observed_outcome: "Content was broken".to_owned(),
                failure_hypothesis: "Wrong edit".to_owned(),
            }),
        )
        .unwrap();

        sim::dispatch(
            Role::WootWizard,
            &SimAction::MarkReverted(SimMarkRevertedArgs {
                root: root.clone(),
                id: opened.id.clone(),
                revert_summary: "Reverted broken edit".to_owned(),
            }),
        )
        .unwrap();

        // Code edit was reverted, worktree is clean, and the transcript survived!
        assert_eq!(fs::read_to_string(dir.join("hello.txt")).unwrap(), "initial\n");
        assert_eq!(sim::worktree_status(&dir).unwrap(), "");
        let loaded = list_transcripts(&dir).unwrap();
        assert_eq!(loaded, vec![t]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_transcripts_filters_and_runs_via_registry() {
        let dir = init_temp_git("search");
        let root = dir.to_string_lossy().into_owned();

        let t1 = sample_transcript("20261218T200001Z-111111", Some("sim-1"));
        let mut t2 = sample_transcript("20261218T200002Z-222222", Some("sim-2"));
        t2.role = Role::Verifier;
        t2.outcome = TranscriptOutcome::Failed;
        t2.error = Some("compilation failed on borrow checker".to_owned());
        t2.mikado_goal_id = Some("goal-2".to_owned());

        record_transcript(&dir, &t1).unwrap();
        record_transcript(&dir, &t2).unwrap();

        let reg = crate::ToolRegistry::with_builtin_tools(None);
        let out = match reg
            .invoke(
                Role::Requester,
                &droska_protocol::ToolCall::SearchTranscripts(SearchTranscriptsArgs {
                    root: root.clone(),
                    query: Some("borrow checker".to_owned()),
                    mikado_goal_id: None,
                    mikado_node_id: None,
                    sim_ticket_id: None,
                    role: None,
                    outcome: Some(TranscriptOutcome::Failed),
                    max_results: Some(10),
                }),
            )
            .unwrap()
        {
            droska_protocol::ToolOutput::SearchTranscripts(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };

        assert_eq!(out.total_transcripts, 2);
        assert_eq!(out.total_hits, 1);
        assert!(!out.truncated);
        assert_eq!(out.hits[0].transcript_id, t2.id);
        assert!(out.hits[0].snippet.contains("borrow checker"));

        // Truncation check with max_results=1 and no query
        let page = search_transcripts(&SearchTranscriptsArgs {
            root,
            query: None,
            mikado_goal_id: None,
            mikado_node_id: None,
            sim_ticket_id: None,
            role: None,
            outcome: None,
            max_results: Some(1),
        })
        .unwrap();
        assert_eq!(page.total_hits, 2);
        assert_eq!(page.hits.len(), 1);
        assert!(page.truncated);

        // Fetch full transcript via get_transcript with pagination
        let fetched = match reg
            .invoke(
                Role::Requester,
                &droska_protocol::ToolCall::GetTranscript(GetTranscriptArgs {
                    root: dir.to_string_lossy().into_owned(),
                    transcript_id: t2.id.clone(),
                    message_start: Some(1),
                    max_messages: Some(1),
                }),
            )
            .unwrap()
        {
            droska_protocol::ToolOutput::GetTranscript(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert_eq!(fetched.total_messages, 2);
        assert_eq!(fetched.transcript.messages.len(), 1);
        assert!(!fetched.truncated);

        // Write & edit tools: denied for Requester, allowed for WootWizard
        let note_path = dir.join("sub/note.txt").to_string_lossy().into_owned();
        let write_call = droska_protocol::ToolCall::WriteFile(droska_protocol::WriteFileArgs {
            path: note_path.clone(),
            content: "alpha beta\n".to_owned(),
        });
        assert!(reg.invoke(Role::Requester, &write_call).is_err());
        reg.invoke(Role::WootWizard, &write_call).unwrap();

        let edit_call = droska_protocol::ToolCall::EditFile(droska_protocol::EditFileArgs {
            path: note_path.clone(),
            old_text: "beta".to_owned(),
            new_text: "gamma".to_owned(),
            replace_all: false,
        });
        assert!(reg.invoke(Role::Requester, &edit_call).is_err());
        reg.invoke(Role::WootWizard, &edit_call).unwrap();
        assert_eq!(fs::read_to_string(&note_path).unwrap(), "alpha gamma\n");

        // find_files, git_log, git_diff: allowed for Requester
        let found = match reg
            .invoke(
                Role::Requester,
                &droska_protocol::ToolCall::FindFiles(droska_protocol::FindFilesArgs {
                    path: dir.to_string_lossy().into_owned(),
                    pattern: Some("note".to_owned()),
                    max_results: None,
                }),
            )
            .unwrap()
        {
            droska_protocol::ToolOutput::FindFiles(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert_eq!(found.files, vec!["sub/note.txt"]);

        let log_out = match reg
            .invoke(
                Role::Requester,
                &droska_protocol::ToolCall::GitLog(droska_protocol::GitLogArgs {
                    root: dir.to_string_lossy().into_owned(),
                    max_count: Some(5),
                    path: None,
                }),
            )
            .unwrap()
        {
            droska_protocol::ToolOutput::GitLog(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert!(log_out.commits.len() >= 3);

        let diff_out = match reg
            .invoke(
                Role::Requester,
                &droska_protocol::ToolCall::GitDiff(droska_protocol::GitDiffArgs {
                    root: dir.to_string_lossy().into_owned(),
                    from_ref: None,
                    to_ref: None,
                    path: None,
                    max_bytes: None,
                }),
            )
            .unwrap()
        {
            droska_protocol::ToolOutput::GitDiff(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert!(!diff_out.truncated);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_match_snippet_handles_unicode_case_folding() {
        let text = format!("{}İSTANBUL Straße target_word end", "x".repeat(80));
        let snippet = extract_match_snippet(&text, "target_word").unwrap();
        assert!(snippet.contains("target_word"));
    }
}
