use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use droska_agent::review::SimReviewer;
use droska_agent::woot::{execute_sim_tool_call, finalize_revert};
use droska_protocol::{
    Role, SimAction, SimExecutionStatus, SimListArgs, SimOutput, SimStatus, SimTicket,
    SimWorkPhase, ToolBackendKind,
};
use droska_tools::{ToolRegistry, sim};
use tokio::sync::Notify;

const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Result of a single polling iteration in [`SimEventLoop`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopTick {
    Idle,
    Processed {
        ticket_id: String,
        phase: SimWorkPhase,
    },
    Failed {
        ticket_id: String,
        phase: SimWorkPhase,
    },
    MikadoSynced {
        goal_id: String,
        node_id: String,
    },
}

/// Autonomous SIM background event loop executing attached tools, reviews, and reverts.
pub struct SimEventLoop {
    watched_root: Mutex<PathBuf>,
    registry: Arc<ToolRegistry>,
    reviewer: Option<Arc<dyn SimReviewer>>,
    executions: Mutex<HashMap<String, SimExecutionStatus>>,
    failed_keys: Mutex<HashSet<(String, SimStatus)>>,
    step_lock: Mutex<()>,
    notify: Notify,
}

impl SimEventLoop {
    pub fn new(
        initial_root: PathBuf,
        registry: Arc<ToolRegistry>,
        reviewer: Option<Arc<dyn SimReviewer>>,
    ) -> Self {
        Self {
            watched_root: Mutex::new(initial_root),
            registry,
            reviewer,
            executions: Mutex::new(HashMap::new()),
            failed_keys: Mutex::new(HashSet::new()),
            step_lock: Mutex::new(()),
            notify: Notify::new(),
        }
    }

    pub fn execution_status(&self, id: &str) -> SimExecutionStatus {
        self.executions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .cloned()
            .unwrap_or(SimExecutionStatus::Idle)
    }

    /// Update the watched repository root (if inside git), clear any retry gate for `mutated_ticket_id`, and wake the loop.
    pub fn notify_repo(&self, root: &Path, mutated_ticket_id: Option<&str>) {
        if let Ok(repo_root) = sim::resolve_git_root(root) {
            *self.watched_root.lock().unwrap_or_else(|e| e.into_inner()) = repo_root;
        }
        if let Some(id) = mutated_ticket_id {
            self.failed_keys
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(failed_id, _)| failed_id != id);
        }
        self.notify.notify_one();
    }

    fn select_next_work(
        &self,
        tickets: &[SimTicket],
        failed: &HashSet<(String, SimStatus)>,
    ) -> Option<(SimTicket, SimWorkPhase, String)> {
        if let Some(t) = tickets
            .iter()
            .rev()
            .find(|t| t.status == SimStatus::RevertRequested && !failed.contains(&(t.id.clone(), t.status)))
        {
            return Some((t.clone(), SimWorkPhase::Reverting, "Revert".to_owned()));
        }

        if self.reviewer.is_some()
            && let Some(t) = tickets.iter().rev().find(|t| {
                t.status == SimStatus::AwaitingVerification
                    && !failed.contains(&(t.id.clone(), t.status))
            })
        {
            return Some((t.clone(), SimWorkPhase::Reviewing, "Reviewer".to_owned()));
        }

        if let Some(t) = tickets.iter().rev().find(|t| {
            t.status == SimStatus::Open
                && t.tool_call.is_some()
                && !failed.contains(&(t.id.clone(), t.status))
        }) {
            let tc = t.tool_call.as_ref().expect("Open selection checked tool_call");
            let backend_label = match self.registry.descriptor(&tc.tool).map(|d| d.backend) {
                Some(ToolBackendKind::Wizard) => "wizard",
                _ => "rust",
            };
            return Some((
                t.clone(),
                SimWorkPhase::ExecutingTool,
                format!("{} ({backend_label})", tc.tool),
            ));
        }

        None
    }

    /// Execute at most one actionable SIM transition on the currently watched git repository.
    pub fn step_once(&self) -> LoopTick {
        let _guard = self.step_lock.lock().unwrap_or_else(|e| e.into_inner());
        let root_candidate = self
            .watched_root
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let Ok(repo_root) = sim::resolve_git_root(&root_candidate) else {
            return LoopTick::Idle;
        };
        let root_str = root_candidate_str(&repo_root);

        match droska_tools::mikado::sync_active_experiment(&repo_root) {
            Ok(Some(outcome)) => {
                return LoopTick::MikadoSynced {
                    goal_id: outcome.goal_id,
                    node_id: outcome.node_id,
                };
            }
            Ok(None) => {}
            Err(err) => {
                eprintln!("[mikado-loop] sync failed: {}", err.message);
            }
        }

        let Ok(SimOutput::List(list_out)) = sim::dispatch(
            Role::Human,
            &SimAction::List(SimListArgs {
                root: root_str.clone(),
                status: None,
                subject: None,
                actor: None,
                query: None,
            }),
        ) else {
            return LoopTick::Idle;
        };

        let failed = self
            .failed_keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some((ticket, phase, label)) = self.select_next_work(&list_out.tickets, &failed) else {
            return LoopTick::Idle;
        };

        self.executions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                ticket.id.clone(),
                SimExecutionStatus::Running {
                    phase,
                    label: label.clone(),
                },
            );

        let result: Result<(), String> = match phase {
            SimWorkPhase::Reverting => {
                finalize_revert(&repo_root, &root_str, &ticket.id)
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            }
            SimWorkPhase::Reviewing => {
                let reviewer = self
                    .reviewer
                    .as_ref()
                    .expect("Reviewing phase requires configured SimReviewer");
                reviewer
                    .review_ticket(&repo_root, &ticket.id)
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            }
            SimWorkPhase::ExecutingTool => {
                execute_sim_tool_call(&self.registry, &repo_root, &ticket)
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            }
        };

        match result {
            Ok(()) => {
                self.executions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(ticket.id.clone(), SimExecutionStatus::Completed { phase, label });
                LoopTick::Processed {
                    ticket_id: ticket.id,
                    phase,
                }
            }
            Err(error) => {
                eprintln!(
                    "[sim-loop] {:?} failed for ticket {} ({label}): {error}",
                    phase, ticket.id
                );
                self.executions.lock().unwrap_or_else(|e| e.into_inner()).insert(
                    ticket.id.clone(),
                    SimExecutionStatus::Failed {
                        phase,
                        label,
                        error,
                    },
                );
                self.failed_keys
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert((ticket.id.clone(), ticket.status));
                LoopTick::Failed {
                    ticket_id: ticket.id,
                    phase,
                }
            }
        }
    }

    /// Run the SIM event loop continuously in a background Tokio task until aborted.
    pub fn spawn(self: Arc<Self>) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            loop {
                let this = Arc::clone(&self);
                let tick = tokio::task::spawn_blocking(move || this.step_once())
                    .await
                    .unwrap_or(LoopTick::Idle);
                if matches!(
                    tick,
                    LoopTick::Processed { .. } | LoopTick::MikadoSynced { .. }
                ) {
                    continue;
                }
                tokio::select! {
                    _ = self.notify.notified() => {}
                    _ = tokio::time::sleep(DEFAULT_POLL_INTERVAL) => {}
                }
            }
        })
    }
}

fn root_candidate_str(repo_root: &Path) -> String {
    repo_root.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use droska_protocol::{SimOpenArgs, SimToolCall};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn failed_ticket_is_not_retried_until_mutated() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-event-loop-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Test"],
            vec!["config", "user.email", "test@droska.local"],
            vec!["commit", "-q", "--allow-empty", "-m", "init"],
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&dir)
                    .args(git_args)
                    .status()
                    .unwrap()
                    .success()
            );
        }

        let root = dir.to_string_lossy().into_owned();
        // Open a ticket referencing an unknown tool so execution fails predictably.
        let opened = match sim::dispatch(
            Role::Human,
            &SimAction::Open(SimOpenArgs {
                root,
                subject: "Invoke nonexistent tool".to_owned(),
                rationale: "Test failure latching in SIM event loop.".to_owned(),
                tool_call: Some(SimToolCall {
                    tool: "does_not_exist".to_owned(),
                    args: serde_json::json!({}),
                }),
                predicted_outcome: "Fails once and does not spin".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            SimOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let loop_ctl = SimEventLoop::new(dir.clone(), reg, None);

        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::Failed {
                ticket_id: opened.id.clone(),
                phase: SimWorkPhase::ExecutingTool,
            }
        );
        assert!(matches!(
            loop_ctl.execution_status(&opened.id),
            SimExecutionStatus::Failed {
                phase: SimWorkPhase::ExecutingTool,
                ..
            }
        ));

        // Immediate subsequent tick skips the already-failed ticket state.
        assert_eq!(loop_ctl.step_once(), LoopTick::Idle);

        // Notifying mutation clears the failure latch so an explicit retry could run again.
        loop_ctl.notify_repo(&dir, Some(&opened.id));
        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::Failed {
                ticket_id: opened.id,
                phase: SimWorkPhase::ExecutingTool,
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
