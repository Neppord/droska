mod bash;
mod create_wizard_tool;
mod file_edit;
mod find_files;
mod frontmatter;
mod git_read;
mod grep;
mod list_dir;
pub mod mikado;
mod python_doctest;
mod read_file;
mod registry;
mod repo_config;
pub mod repo_lock;
pub mod rollout;
pub mod rust_lsp;
pub mod ticket;
mod ticket_git;
pub mod transcript;

use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use droska_protocol::{Role, ToolCall, ToolError, ToolErrorCode, ToolOutput};

pub use bash::{DEFAULT_BASH_TIMEOUT_MS, MAX_BASH_STREAM_BYTES};
pub use create_wizard_tool::{
    ValidatedWizardToolArgs, WIZARDS_DIR_NAME, validate_create_wizard_tool_args,
};
pub use grep::{
    DEFAULT_MAX_MATCHES, DEFAULT_MAX_OUTPUT_BYTES, MAX_GREP_LINE_BYTES, MAX_GREP_MATCHES,
    MAX_GREP_OUTPUT_BYTES,
};
pub use read_file::{DEFAULT_MAX_LINES, MAX_OUTPUT_BYTES};
pub use registry::{
    RustToolContext, RustToolHandler, ToolImplementation, ToolRegistry, WizardExecutor,
    WizardToolRequest, WizardToolSpec,
};
pub use repo_config::{
    BUILTIN_NAMESPACES, DEFAULT_MAX_GATE_REVISIONS, DROSKA_CONFIG_FILE_NAME, DroskaRepoConfig,
    ReviewGateConfig, load_repo_config,
};

fn builtin_registry() -> &'static ToolRegistry {
    static REGISTRY: OnceLock<ToolRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| ToolRegistry::with_builtin_tools(None))
}

/// Dispatches a canonical tool call to its Rust implementation after enforcing role policy.
pub fn invoke(role: Role, call: &ToolCall) -> Result<ToolOutput, ToolError> {
    invoke_in(role, call, None)
}

/// Dispatches a canonical tool call with an optional working directory override.
pub fn invoke_in(role: Role, call: &ToolCall, cwd: Option<&Path>) -> Result<ToolOutput, ToolError> {
    builtin_registry().invoke_in(role, call, cwd)
}

pub(crate) fn expand_tilde(path: &str) -> PathBuf {
    if path == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = path.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(path)
}

pub(crate) fn resolve_non_empty_path(path: &str) -> Result<PathBuf, ToolError> {
    if path.trim().is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "path must not be empty".to_owned(),
        });
    }
    Ok(expand_tilde(path))
}

pub(crate) fn resolve_path_in_cwd(raw: &str, cwd: Option<&Path>) -> Result<PathBuf, ToolError> {
    let path = resolve_non_empty_path(raw)?;
    if path.is_relative()
        && let Some(base) = cwd
    {
        return Ok(base.join(path));
    }
    Ok(path)
}

fn normalize_target_path(path: &Path) -> Result<PathBuf, ToolError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|err| ToolError {
                code: ToolErrorCode::IoError,
                message: format!("failed to resolve current directory: {err}"),
            })?
            .join(path)
    };

    let mut existing = abs.as_path();
    let mut tail = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent;
    }

    let mut normalized = fs::canonicalize(existing).map_err(|err| map_io_error(err, existing))?;
    let base_depth = normalized.components().count();
    for seg in tail.into_iter().rev() {
        for comp in Path::new(&seg).components() {
            match comp {
                Component::Normal(part) => normalized.push(part),
                Component::CurDir => {}
                Component::ParentDir => {
                    if normalized.components().count() <= base_depth {
                        return Err(ToolError {
                            code: ToolErrorCode::PermissionDenied,
                            message: format!(
                                "target path '{}' escapes its existing ancestor",
                                path.display()
                            ),
                        });
                    }
                    normalized.pop();
                }
                Component::RootDir | Component::Prefix(_) => {}
            }
        }
    }
    Ok(normalized)
}

/// Normalize `path` and enforce write-target boundaries for `.git`, metadata dirs, and `cwd`.
pub(crate) fn validate_write_target(
    path: &Path,
    role: Role,
    cwd: Option<&Path>,
) -> Result<PathBuf, ToolError> {
    let normalized = normalize_target_path(path)?;
    for comp in normalized.components() {
        if let Component::Normal(name) = comp {
            if name == ".git" {
                return Err(ToolError {
                    code: ToolErrorCode::PermissionDenied,
                    message: format!("refusing to modify .git path '{}'", normalized.display()),
                });
            }
            if role != Role::Human && (name == ".tickets" || name == ".mikado" || name == ".droska") {
                return Err(ToolError {
                    code: ToolErrorCode::PermissionDenied,
                    message: format!(
                        "role {role:?} is not permitted to modify protected metadata path '{}'",
                        normalized.display()
                    ),
                });
            }
        }
    }
    if role != Role::Human
        && let Some(root) = cwd
    {
        let canon_root = fs::canonicalize(root).map_err(|err| map_io_error(err, root))?;
        if !normalized.starts_with(&canon_root) {
            return Err(ToolError {
                code: ToolErrorCode::PermissionDenied,
                message: format!(
                    "role {role:?} cannot write '{}' outside workspace root '{}'",
                    normalized.display(),
                    canon_root.display()
                ),
            });
        }
    }
    Ok(normalized)
}

pub(crate) fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), ToolError> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        fs::create_dir_all(dir).map_err(|err| map_io_error(err, dir))?;
    }
    let tmp_dir = parent.unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = tmp_dir.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(map_io_error(err, path));
    }
    Ok(())
}

pub(crate) fn map_io_error(err: std::io::Error, path: &Path) -> ToolError {
    let code = match err.kind() {
        ErrorKind::NotFound => ToolErrorCode::NotFound,
        ErrorKind::PermissionDenied => ToolErrorCode::PermissionDenied,
        ErrorKind::NotADirectory => ToolErrorCode::NotADirectory,
        ErrorKind::IsADirectory => ToolErrorCode::NotAFile,
        _ => ToolErrorCode::IoError,
    };
    ToolError {
        code,
        message: format!("{}: {err}", path.display()),
    }
}

#[cfg(test)]
mod tests {
    use droska_protocol::{
        Actor, BashArgs, GrepArgs, ListDirArgs, ReadFileArgs, TicketAction, TicketGetArgs, TicketKeepArgs,
        TicketListArgs, TicketMarkExecutedArgs, TicketMarkRevertedArgs, TicketOpenArgs, TicketOutput,
        TicketRequestRevertArgs, TicketStatus,
    };

    use super::*;

    #[test]
    fn role_gating_enforces_tool_permissions_and_executes_woot_cycle() {
        let dir = std::env::temp_dir().join(format!("droska-role-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("note.txt");
        std::fs::write(&file, "before\n").unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Test"],
            vec!["config", "user.email", "test@droska.local"],
            vec!["add", "note.txt"],
            vec!["commit", "-q", "-m", "init"],
        ] {
            assert!(
                std::process::Command::new("git")
                    .arg("-C")
                    .arg(&dir)
                    .args(git_args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        let root = dir.to_string_lossy().into_owned();

        // Requester is denied Bash; Verifier is allowed Bash for checks
        let bash_call = ToolCall::Bash(BashArgs {
            command: "echo hi".to_owned(),
            cwd: root.clone(),
            timeout_ms: DEFAULT_BASH_TIMEOUT_MS,
        });
        assert_eq!(
            invoke(Role::Requester, &bash_call).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        let verifier_bash = match invoke(Role::Verifier, &bash_call).unwrap() {
            ToolOutput::Bash(out) => out,
            other => panic!("expected Bash, got {other:?}"),
        };
        assert_eq!(verifier_bash.stdout, "hi\n");
        assert!(builtin_registry().is_allowed(Role::Verifier, "bash"));
        assert!(!builtin_registry().is_allowed(Role::Verifier, "touch_file"));
        assert!(!builtin_registry().is_allowed(Role::Verifier, "create_single_shot_wizard_tool"));
        assert!(!builtin_registry().is_allowed(Role::Requester, "create_single_shot_wizard_tool"));
        assert!(!builtin_registry().is_allowed(Role::Verifier, "create_multi_shot_wizard_tool"));
        assert!(!builtin_registry().is_allowed(Role::Requester, "create_multi_shot_wizard_tool"));

        // ToolExecutor is denied ReadFile, ListDir, Grep, RecursiveGrep, and ticket open/keep/request_revert
        let read_call = ToolCall::ReadFile(ReadFileArgs {
            path: file.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        });
        assert_eq!(
            invoke(Role::ToolExecutor, &read_call).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        let grep_call = ToolCall::Grep(GrepArgs {
            pattern: "before".to_owned(),
            path: root.clone(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: None,
            offset: 0,
            max_output_bytes: None,
        });
        let grep_rec_call = ToolCall::RecursiveGrep(GrepArgs {
            pattern: "before".to_owned(),
            path: root.clone(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: None,
            offset: 0,
            max_output_bytes: None,
        });
        assert_eq!(
            invoke(Role::ToolExecutor, &grep_call).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        assert_eq!(
            invoke(Role::ToolExecutor, &grep_rec_call).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        assert!(matches!(
            invoke(Role::Requester, &grep_call).unwrap(),
            ToolOutput::Grep(out) if out.matches.len() == 1
        ));
        assert!(matches!(
            invoke(Role::Verifier, &grep_rec_call).unwrap(),
            ToolOutput::RecursiveGrep(out) if out.matches.len() == 1
        ));
        let list_call = ToolCall::ListDir(ListDirArgs {
            path: root.clone(),
            show_hidden: false,
        });
        assert_eq!(
            invoke(Role::ToolExecutor, &list_call).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        assert_eq!(
            builtin_registry()
                .invoke_json(Role::Human, "ticket_open", serde_json::json!({}))
                .unwrap_err()
                .code,
            ToolErrorCode::NotFound
        );

        let open_action = TicketAction::Open(TicketOpenArgs {
            root: root.clone(),
            subject: "Write after to note.txt".to_owned(),
            rationale: "Need note.txt to contain after.".to_owned(),
            tool_call: None,
            predicted_outcome: "contains after".to_owned(),
            parents: None,
            model: None,
        });
        assert_eq!(
            ticket::dispatch(Role::ToolExecutor, &open_action).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );

        // Human can run Bash
        let human_bash = match invoke(Role::Human, &bash_call).unwrap() {
            ToolOutput::Bash(out) => out,
            other => panic!("expected Bash, got {other:?}"),
        };
        assert_eq!(human_bash.stdout, "hi\n");

        // Requester opens ticket via ticket runtime dispatch
        let ticket = match ticket::dispatch(Role::Requester, &open_action).unwrap() {
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };
        assert_eq!(ticket.actor, Actor::Agent);

        // ToolExecutor is denied Keep / RequestRevert
        assert_eq!(
            ticket::dispatch(
                Role::ToolExecutor,
                &TicketAction::Keep(TicketKeepArgs {
                    root: root.clone(),
                    id: ticket.id.clone(),
                    observed_outcome: "nope".to_owned(),
                }),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::PermissionDenied
        );
        assert_eq!(
            ticket::dispatch(
                Role::ToolExecutor,
                &TicketAction::RequestRevert(TicketRequestRevertArgs {
                    root: root.clone(),
                    id: ticket.id.clone(),
                    observed_outcome: "nope".to_owned(),
                    failure_hypothesis: "hyp".to_owned(),
                }),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::PermissionDenied
        );

        // ToolExecutor executes bash + mark_executed + reads get / list
        assert!(matches!(
            ticket::dispatch(
                Role::ToolExecutor,
                &TicketAction::Get(TicketGetArgs {
                    root: root.clone(),
                    id: ticket.id.clone(),
                }),
            )
            .unwrap(),
            TicketOutput::Get(_)
        ));
        assert!(matches!(
            ticket::dispatch(
                Role::ToolExecutor,
                &TicketAction::List(TicketListArgs {
                    root: root.clone(),
                    status: Some(TicketStatus::Open),
                    subject: None,
                    actor: None,
                    query: None,
                }),
            )
            .unwrap(),
            TicketOutput::List(_)
        ));
        let wiz_bash = match invoke(
            Role::ToolExecutor,
            &ToolCall::Bash(BashArgs {
                command: "echo after > note.txt".to_owned(),
                cwd: root.clone(),
                timeout_ms: DEFAULT_BASH_TIMEOUT_MS,
            }),
        )
        .unwrap()
        {
            ToolOutput::Bash(out) => out,
            other => panic!("expected Bash, got {other:?}"),
        };
        assert_eq!(wiz_bash.exit_code, 0);

        let exec_ticket = match ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: root.clone(),
                id: ticket.id.clone(),
                execution_summary: "wrote after".to_owned(),
            }),
        )
        .unwrap()
        {
            TicketOutput::MarkExecuted(t) => t,
            other => panic!("expected MarkExecuted, got {other:?}"),
        };
        assert_eq!(exec_ticket.executed_by, Some(Actor::Agent));

        // Verifier checks file via ReadFile and requests revert
        let _ = invoke(Role::Verifier, &read_call).unwrap();
        let req_rev = match ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: root.clone(),
                id: ticket.id.clone(),
                observed_outcome: "wrong text".to_owned(),
                failure_hypothesis: "needed newline".to_owned(),
            }),
        )
        .unwrap()
        {
            TicketOutput::RequestRevert(t) => t,
            other => panic!("expected RequestRevert, got {other:?}"),
        };
        assert_eq!(req_rev.status, TicketStatus::RevertRequested);

        // Requester cannot mark reverted; ToolExecutor can
        let mark_rev_action = TicketAction::MarkReverted(TicketMarkRevertedArgs {
            root: root.clone(),
            id: ticket.id,
            revert_summary: "restored".to_owned(),
        });
        assert_eq!(
            ticket::dispatch(Role::Requester, &mark_rev_action).unwrap_err().code,
            ToolErrorCode::PermissionDenied
        );
        let reverted = match ticket::dispatch(Role::ToolExecutor, &mark_rev_action).unwrap() {
            TicketOutput::MarkReverted(t) => t,
            other => panic!("expected MarkReverted, got {other:?}"),
        };
        assert_eq!(reverted.status, TicketStatus::Reverted);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "before\n");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
