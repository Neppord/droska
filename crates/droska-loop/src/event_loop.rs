use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use droska_agent::error;
use droska_agent::executor::{execute_ticket_tool_call, finalize_revert};
use droska_agent::requester::MikadoRequester;
use droska_agent::verifier::TicketVerifier;
use droska_protocol::{
    MikadoAction, MikadoListArgs, MikadoLoopState, MikadoOutput, Role, Ticket, TicketAction,
    TicketListArgs, TicketOutput, TicketStatus, ToolBackendKind,
};
use droska_store::{mikado, repo_lock, ticket};
use droska_tools::ToolRegistry;
use droska_ui_proto::{
    MikadoExecutionStatus, MikadoWorkPhase, TicketExecutionStatus, TicketWorkPhase,
};
use tokio::sync::Notify;

const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(2);
const MAX_TRANSIENT_RETRIES: u8 = 3;

fn is_transient_error(error: &str) -> bool {
    error::is_transient_error_message(error)
}

/// Result of a single polling iteration in [`DroskaEventLoop`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopTick {
    Idle,
    Processed {
        ticket_id: String,
        phase: TicketWorkPhase,
    },
    Failed {
        ticket_id: String,
        phase: TicketWorkPhase,
    },
    MikadoSynced {
        goal_id: String,
        node_id: String,
    },
    MikadoTicketCreated {
        goal_id: String,
        node_id: String,
        ticket_id: String,
    },
    MikadoPrerequisitesAdded {
        goal_id: String,
        node_id: String,
        prerequisite_count: usize,
    },
    MikadoFailed {
        goal_id: String,
        node_id: String,
        phase: MikadoWorkPhase,
    },
}

/// Autonomous Ticket & Mikado background event loop executing ticket creation, prerequisite discovery, tools, reviews, and reverts.
pub struct DroskaEventLoop {
    watched_root: Mutex<PathBuf>,
    registry: Arc<ToolRegistry>,
    verifier: Option<Arc<dyn TicketVerifier>>,
    requester: Option<Arc<dyn MikadoRequester>>,
    executions: Mutex<HashMap<String, TicketExecutionStatus>>,
    failed_keys: Mutex<HashSet<(String, TicketStatus)>>,
    transient_retries: Mutex<HashMap<String, u8>>,
    mikado_executions: Mutex<HashMap<String, MikadoExecutionStatus>>,
    failed_mikado_keys: Mutex<HashSet<(String, String, MikadoWorkPhase)>>,
    mutation_gen: AtomicU64,
    step_lock: Mutex<()>,
    notify: Notify,
}

impl DroskaEventLoop {
    pub fn new(
        initial_root: PathBuf,
        registry: Arc<ToolRegistry>,
        verifier: Option<Arc<dyn TicketVerifier>>,
        requester: Option<Arc<dyn MikadoRequester>>,
    ) -> Self {
        Self {
            watched_root: Mutex::new(initial_root),
            registry,
            verifier,
            requester,
            executions: Mutex::new(HashMap::new()),
            failed_keys: Mutex::new(HashSet::new()),
            transient_retries: Mutex::new(HashMap::new()),
            mikado_executions: Mutex::new(HashMap::new()),
            failed_mikado_keys: Mutex::new(HashSet::new()),
            mutation_gen: AtomicU64::new(0),
            step_lock: Mutex::new(()),
            notify: Notify::new(),
        }
    }

    pub fn watched_root(&self) -> PathBuf {
        self.watched_root
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn execution_status(&self, id: &str) -> TicketExecutionStatus {
        self.executions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .cloned()
            .unwrap_or(TicketExecutionStatus::Idle)
    }

    pub fn mikado_execution_status(&self, goal_id: &str) -> MikadoExecutionStatus {
        self.mikado_executions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(goal_id)
            .cloned()
            .unwrap_or(MikadoExecutionStatus::Idle)
    }

    /// Return true if the autonomous event loop is currently stepping or running a ticket/Mikado agent task.
    pub fn is_busy(&self) -> bool {
        if matches!(self.step_lock.try_lock(), Err(std::sync::TryLockError::WouldBlock)) {
            return true;
        }
        let has_running_ticket = self
            .executions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .any(|s| matches!(s, TicketExecutionStatus::Running { .. }));
        if has_running_ticket {
            return true;
        }
        self.mikado_executions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .any(|s| {
                matches!(
                    s,
                    MikadoExecutionStatus::CreatingTicket { .. }
                        | MikadoExecutionStatus::DiscoveringPrerequisites { .. }
                )
            })
    }

    /// Update the watched repository root (if inside git), clear any retry gate for `mutated_ticket_id`, and wake the loop.
    pub fn notify_repo(&self, root: &Path, mutated_ticket_id: Option<&str>) {
        self.mutation_gen.fetch_add(1, Ordering::AcqRel);
        if let Ok(repo_root) = ticket::resolve_git_root(root) {
            let switched = {
                let mut watched = self.watched_root.lock().unwrap_or_else(|e| e.into_inner());
                let changed = *watched != repo_root;
                *watched = repo_root.clone();
                changed
            };
            if switched && let Err(err) = self.registry.reload_wizards(&repo_root) {
                eprintln!(
                    "[ticket-loop] failed reloading wizards for {}: {}",
                    repo_root.display(),
                    err.message
                );
            }
        }
        if let Some(id) = mutated_ticket_id {
            self.failed_keys
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(failed_id, _)| failed_id != id);
            self.transient_retries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(id);
            self.executions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(id);
        }
        self.notify.notify_one();
    }

    /// Clear Mikado failure/status gates for `goal_id`, update watched repo, and wake the loop.
    pub fn notify_mikado(
        &self,
        root: &Path,
        goal_id: Option<&str>,
        mutated_ticket_id: Option<&str>,
    ) {
        if let Some(gid) = goal_id {
            self.failed_mikado_keys
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(failed_gid, _, _)| failed_gid != gid);
            self.mikado_executions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(gid);
            self.transient_retries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|k, _| !k.starts_with(&format!("mikado:{gid}:")));
        }
        self.notify_repo(root, mutated_ticket_id);
    }

    fn deferred_revert_ticket_id(&self, root_str: &str) -> Option<String> {
        let Ok(MikadoOutput::List(mikado_list)) = mikado::dispatch(
            Role::Requester,
            &MikadoAction::List(MikadoListArgs {
                root: root_str.to_owned(),
            }),
        ) else {
            return None;
        };
        match mikado_list.engine_state {
            MikadoLoopState::DiscoveringPrerequisites {
                goal_id,
                node_id,
                failed_ticket_id,
            } => {
                let is_latched = self
                    .failed_mikado_keys
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains(&(goal_id, node_id, MikadoWorkPhase::DiscoveringPrerequisites));
                if is_latched {
                    None
                } else {
                    Some(failed_ticket_id)
                }
            }
            _ => None,
        }
    }

    fn select_next_work(
        &self,
        tickets: &[Ticket],
        failed: &HashSet<(String, TicketStatus)>,
        deferred_revert_ticket_id: Option<&str>,
    ) -> Option<(Ticket, TicketWorkPhase, String)> {
        if let Some(t) = tickets.iter().rev().find(|t| {
            t.status == TicketStatus::RevertRequested
                && deferred_revert_ticket_id != Some(t.id.as_str())
                && !failed.contains(&(t.id.clone(), t.status))
        }) {
            return Some((t.clone(), TicketWorkPhase::Reverting, "Revert".to_owned()));
        }

        if self.verifier.is_some()
            && let Some(t) = tickets.iter().rev().find(|t| {
                t.status == TicketStatus::AwaitingVerification
                    && !failed.contains(&(t.id.clone(), t.status))
            })
        {
            return Some((t.clone(), TicketWorkPhase::Verifying, "Verifier".to_owned()));
        }

        if self.requester.is_some()
            && let Some(t) = tickets.iter().rev().find(|t| {
                t.status == TicketStatus::GateFailed && !failed.contains(&(t.id.clone(), t.status))
            })
        {
            return Some((
                t.clone(),
                TicketWorkPhase::RevisingTicket,
                "Requester (gate revision)".to_owned(),
            ));
        }

        if let Some(t) = tickets.iter().rev().find(|t| {
            t.status == TicketStatus::Open
                && t.tool_call.is_some()
                && !failed.contains(&(t.id.clone(), t.status))
        }) {
            let tc = t.tool_call.as_ref().expect("Open selection checked tool_call");
            let backend_label = match self.registry.descriptor(&tc.tool).map(|d| d.backend) {
                Some(ToolBackendKind::SingleShotWizard) => "single-shot wizard",
                Some(ToolBackendKind::MultiShotWizard) => "multi-shot wizard",
                _ => "rust",
            };
            return Some((
                t.clone(),
                TicketWorkPhase::ExecutingTool,
                format!("{} ({backend_label})", tc.tool),
            ));
        }

        None
    }

    fn run_mikado_phase<F>(
        &self,
        goal_id: String,
        node_id: String,
        phase: MikadoWorkPhase,
        running_status: MikadoExecutionStatus,
        gen_before: u64,
        action: F,
    ) -> Option<LoopTick>
    where
        F: FnOnce() -> Result<(MikadoExecutionStatus, LoopTick), String>,
    {
        let is_latched = self
            .failed_mikado_keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&(goal_id.clone(), node_id.clone(), phase));
        if is_latched {
            return None;
        }

        self.mikado_executions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(goal_id.clone(), running_status);

        Some(match action() {
            Ok((done_status, tick)) => {
                self.transient_retries
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&format!("mikado:{goal_id}:{node_id}:{phase:?}"));
                self.mikado_executions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(goal_id, done_status);
                tick
            }
            Err(error) => {
                let retry_key = format!("mikado:{goal_id}:{node_id}:{phase:?}");
                let should_latch = if is_transient_error(&error) {
                    let mut retries = self
                        .transient_retries
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let count = retries.entry(retry_key).or_insert(0);
                    *count += 1;
                    *count >= MAX_TRANSIENT_RETRIES
                } else {
                    true
                };
                eprintln!("[mikado-loop] {phase:?} failed for {goal_id}/{node_id}: {error}");
                if should_latch && self.mutation_gen.load(Ordering::Acquire) == gen_before {
                    self.mikado_executions
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(
                            goal_id.clone(),
                            MikadoExecutionStatus::Failed {
                                phase,
                                node_id: node_id.clone(),
                                error,
                            },
                        );
                    self.failed_mikado_keys
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert((goal_id.clone(), node_id.clone(), phase));
                }
                LoopTick::MikadoFailed {
                    goal_id,
                    node_id,
                    phase,
                }
            }
        })
    }

    /// Execute at most one actionable ticket transition on the currently watched git repository.
    pub fn step_once(&self) -> LoopTick {
        let _guard = self.step_lock.lock().unwrap_or_else(|e| e.into_inner());
        let root_candidate = self
            .watched_root
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let Ok(repo_root) = ticket::resolve_git_root(&root_candidate) else {
            return LoopTick::Idle;
        };
        let root_str = root_candidate_str(&repo_root);
        let gen_before = self.mutation_gen.load(Ordering::Acquire);

        match mikado::sync_active_experiment(&repo_root) {
            Ok(Some(outcome)) => {
                self.failed_mikado_keys
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .retain(|(gid, _, _)| gid != &outcome.goal_id);
                self.transient_retries
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .retain(|k, _| !k.starts_with(&format!("mikado:{}:", outcome.goal_id)));
                self.mikado_executions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&outcome.goal_id);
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

        // Hold only the L2 state lock for the ticket + Mikado metadata snapshot and drop it before executing any phase (never invert L2 -> L1).
        let next_work = {
            let _state_lock = repo_lock::try_lock_state_if_git(&repo_root);
            let list_out = match ticket::dispatch(
                Role::Human,
                &TicketAction::List(TicketListArgs {
                    root: root_str.clone(),
                    status: None,
                    subject: None,
                    actor: None,
                    query: None,
                }),
            ) {
                Ok(TicketOutput::List(out)) => out,
                Ok(other) => {
                    eprintln!("[ticket-loop] unexpected ticket list output: {other:?}");
                    return LoopTick::Idle;
                }
                Err(err) => {
                    eprintln!("[ticket-loop] failed listing tickets: {}", err.message);
                    return LoopTick::Idle;
                }
            };

            let failed = self
                .failed_keys
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let deferred_revert = self.deferred_revert_ticket_id(&root_str);
            self.select_next_work(&list_out.tickets, &failed, deferred_revert.as_deref())
        };
        if let Some((ticket, phase, label)) = next_work {
            self.executions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    ticket.id.clone(),
                    TicketExecutionStatus::Running {
                        phase,
                        label: label.clone(),
                    },
                );

            let result: Result<(), String> = {
                let _lock = repo_lock::try_lock_repo_if_git(&repo_root);
                match phase {
                    TicketWorkPhase::Reverting => finalize_revert(&repo_root, &root_str, &ticket.id)
                        .map(|_| ())
                        .map_err(|e| e.to_string()),
                    TicketWorkPhase::Verifying => {
                        let verifier = self
                            .verifier
                            .as_ref()
                            .expect("Reviewing phase requires configured TicketVerifier");
                        verifier
                            .verify_ticket(&repo_root, &ticket.id)
                            .map(|_| ())
                            .map_err(|e| e.to_string())
                    }
                    TicketWorkPhase::ExecutingTool => {
                        execute_ticket_tool_call(&self.registry, &repo_root, &ticket)
                            .map(|_| ())
                            .map_err(|e| e.to_string())
                    }
                    TicketWorkPhase::RevisingTicket => {
                        let requester = self
                            .requester
                            .as_ref()
                            .expect("RevisingTicket phase requires configured MikadoRequester");
                        requester
                            .revise_gate_failed_ticket(&repo_root, &ticket.id)
                            .map(|_| ())
                            .map_err(|e| e.to_string())
                    }
                }
            };

            return match result {
                Ok(()) => {
                    self.transient_retries
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&ticket.id);
                    if matches!(phase, TicketWorkPhase::Verifying | TicketWorkPhase::Reverting)
                        && let Err(err) = self.registry.reload_wizards(&repo_root)
                    {
                        eprintln!(
                            "[ticket-loop] failed reloading wizards after {phase:?}: {}",
                            err.message
                        );
                    }
                    self.executions
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(ticket.id.clone(), TicketExecutionStatus::Completed { phase, label });
                    LoopTick::Processed {
                        ticket_id: ticket.id,
                        phase,
                    }
                }
                Err(error) => {
                    let should_latch = if is_transient_error(&error) {
                        let mut retries = self
                            .transient_retries
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let count = retries.entry(ticket.id.clone()).or_insert(0);
                        *count += 1;
                        *count >= MAX_TRANSIENT_RETRIES
                    } else {
                        true
                    };
                    eprintln!(
                        "[ticket-loop] {:?} failed for ticket {} ({label}): {error}",
                        phase, ticket.id
                    );
                    if should_latch && self.mutation_gen.load(Ordering::Acquire) == gen_before {
                        self.executions.lock().unwrap_or_else(|e| e.into_inner()).insert(
                            ticket.id.clone(),
                            TicketExecutionStatus::Failed {
                                phase,
                                label,
                                error,
                            },
                        );
                        self.failed_keys
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert((ticket.id.clone(), ticket.status));
                    }
                    LoopTick::Failed {
                        ticket_id: ticket.id,
                        phase,
                    }
                }
            };
        }

        if let Some(requester) = &self.requester {
            let mikado_list = match mikado::dispatch(
                Role::Requester,
                &MikadoAction::List(MikadoListArgs { root: root_str }),
            ) {
                Ok(MikadoOutput::List(list)) => Some(list),
                Ok(other) => {
                    eprintln!("[mikado-loop] unexpected Mikado list output: {other:?}");
                    None
                }
                Err(err) => {
                    eprintln!("[mikado-loop] failed listing Mikado goals: {}", err.message);
                    None
                }
            };
            if let Some(mikado_list) = mikado_list {
            match mikado_list.engine_state {
                MikadoLoopState::Planning { goal_id, node_id } => {
                    if let Some(tick) = self.run_mikado_phase(
                        goal_id.clone(),
                        node_id.clone(),
                        MikadoWorkPhase::CreatingTicket,
                        MikadoExecutionStatus::CreatingTicket {
                            node_id: node_id.clone(),
                        },
                        gen_before,
                        || {
                            let _lock = repo_lock::try_lock_repo_if_git(&repo_root);
                            let out = requester
                                .create_experiment_ticket(&repo_root, &goal_id, &node_id)
                                .map_err(|e| e.to_string())?;
                            let ticket_id = out.ticket.id;
                            Ok((
                                MikadoExecutionStatus::Completed {
                                    node_id: node_id.clone(),
                                    ticket_id: ticket_id.clone(),
                                },
                                LoopTick::MikadoTicketCreated {
                                    goal_id,
                                    node_id,
                                    ticket_id,
                                },
                            ))
                        },
                    ) {
                        return tick;
                    }
                }
                MikadoLoopState::DiscoveringPrerequisites {
                    goal_id,
                    node_id,
                    failed_ticket_id,
                } => {
                    if let Some(tick) = self.run_mikado_phase(
                        goal_id.clone(),
                        node_id.clone(),
                        MikadoWorkPhase::DiscoveringPrerequisites,
                        MikadoExecutionStatus::DiscoveringPrerequisites {
                            node_id: node_id.clone(),
                            failed_ticket_id: failed_ticket_id.clone(),
                        },
                        gen_before,
                        || {
                            let _lock = repo_lock::try_lock_repo_if_git(&repo_root);
                            let out = requester
                                .discover_prerequisites(
                                    &repo_root,
                                    &goal_id,
                                    &node_id,
                                    &failed_ticket_id,
                                )
                                .map_err(|e| e.to_string())?;
                            Ok((
                                MikadoExecutionStatus::PrerequisitesAdded {
                                    node_id: node_id.clone(),
                                    prerequisite_count: out.added_count,
                                },
                                LoopTick::MikadoPrerequisitesAdded {
                                    goal_id,
                                    node_id,
                                    prerequisite_count: out.added_count,
                                },
                            ))
                        },
                    ) {
                        return tick;
                    }
                }
                MikadoLoopState::Idle
                | MikadoLoopState::Experimenting { .. }
                | MikadoLoopState::Completed { .. } => {}
            }
            }
        }

        LoopTick::Idle
    }

    /// Run the Ticket & Mikado event loop continuously until `shutdown` resolves.
    pub async fn run_until_shutdown<F>(self: Arc<Self>, shutdown: F)
    where
        F: std::future::Future<Output = ()>,
    {
        tokio::pin!(shutdown);
        loop {
            let this = Arc::clone(&self);
            let mut handle = tokio::task::spawn_blocking(move || this.step_once());
            let tick = tokio::select! {
                biased;
                _ = &mut shutdown => break,
                res = &mut handle => match res {
                    Ok(t) => t,
                    Err(err) => {
                        eprintln!("[droska-loop] step_once panicked: {err}");
                        LoopTick::Idle
                    }
                },
            };
            log_tick(&tick);

            if matches!(
                tick,
                LoopTick::Processed { .. }
                    | LoopTick::MikadoSynced { .. }
                    | LoopTick::MikadoTicketCreated { .. }
                    | LoopTick::MikadoPrerequisitesAdded { .. }
            ) {
                tokio::select! {
                    biased;
                    _ = &mut shutdown => break,
                    _ = tokio::task::yield_now() => continue,
                }
            }

            tokio::select! {
                _ = &mut shutdown => break,
                _ = self.notify.notified() => {}
                _ = tokio::time::sleep(DEFAULT_POLL_INTERVAL) => {}
            }
        }
    }

    /// Run the Ticket & Mikado event loop until the repository is idle with no incomplete goals or pending tickets.
    pub async fn run_until_done<F>(
        self: Arc<Self>,
        max_ticks: Option<usize>,
        shutdown: F,
    ) -> Result<usize, String>
    where
        F: std::future::Future<Output = ()>,
    {
        tokio::pin!(shutdown);
        let mut ticks = 0usize;
        loop {
            let this = Arc::clone(&self);
            let mut handle = tokio::task::spawn_blocking(move || this.step_once());
            let tick = tokio::select! {
                biased;
                _ = &mut shutdown => return Err("interrupted before completion".to_owned()),
                res = &mut handle => match res {
                    Ok(t) => t,
                    Err(err) => return Err(format!("step_once panicked: {err}")),
                },
            };
            log_tick(&tick);

            if matches!(tick, LoopTick::Idle) {
                let repo_root =
                    ticket::resolve_git_root(&self.watched_root()).map_err(|err| err.message)?;
                return check_repo_done(&repo_root).map(|()| ticks);
            }

            ticks += 1;
            if let Some(limit) = max_ticks
                && ticks >= limit
            {
                let repo_root =
                    ticket::resolve_git_root(&self.watched_root()).map_err(|err| err.message)?;
                return match check_repo_done(&repo_root) {
                    Ok(()) => Ok(ticks),
                    Err(reason) => Err(format!(
                        "reached --max-ticks limit ({limit}) before completion: {reason}"
                    )),
                };
            }

            if matches!(tick, LoopTick::Failed { .. } | LoopTick::MikadoFailed { .. }) {
                tokio::select! {
                    biased;
                    _ = &mut shutdown => return Err("interrupted before completion".to_owned()),
                    _ = tokio::time::sleep(Duration::from_millis(500)) => {}
                }
            } else {
                tokio::select! {
                    biased;
                    _ = &mut shutdown => return Err("interrupted before completion".to_owned()),
                    _ = tokio::task::yield_now() => {}
                }
            }
        }
    }

    /// Run the ticket event loop continuously in a background Tokio task until aborted.
    pub fn spawn(self: Arc<Self>) -> tokio::task::JoinHandle<()> {
        tokio::spawn(self.run_until_shutdown(std::future::pending()))
    }
}

fn check_repo_done(repo_root: &Path) -> Result<(), String> {
    let root_str = root_candidate_str(repo_root);
    let mikado_list = match mikado::dispatch(
        Role::Human,
        &MikadoAction::List(MikadoListArgs {
            root: root_str.clone(),
        }),
    ) {
        Ok(MikadoOutput::List(list)) => list,
        Ok(other) => return Err(format!("unexpected Mikado list output: {other:?}")),
        Err(err) => return Err(err.message),
    };
    if mikado_list.engine_state != MikadoLoopState::Idle {
        return Err(format!(
            "event loop stalled with incomplete Mikado goal in state {:?}",
            mikado_list.engine_state
        ));
    }

    let ticket_list = match ticket::dispatch(
        Role::Human,
        &TicketAction::List(TicketListArgs {
            root: root_str,
            status: None,
            subject: None,
            actor: None,
            query: None,
        }),
    ) {
        Ok(TicketOutput::List(list)) => list,
        Ok(other) => return Err(format!("unexpected ticket list output: {other:?}")),
        Err(err) => return Err(err.message),
    };
    if let Some(pending) = ticket_list.tickets.iter().find(|t| {
        t.status == TicketStatus::RevertRequested
            || t.status == TicketStatus::AwaitingVerification
            || (t.status == TicketStatus::Open && t.tool_call.is_some())
    }) {
        return Err(format!(
            "event loop stalled with pending ticket {} ({:?})",
            pending.id, pending.status
        ));
    }
    Ok(())
}

fn log_tick(tick: &LoopTick) {
    match tick {
        LoopTick::Idle => {}
        LoopTick::Processed { ticket_id, phase } => {
            println!("[droska] processed ticket {ticket_id} ({phase:?})");
        }
        LoopTick::Failed { ticket_id, phase } => {
            eprintln!("[droska] ticket {ticket_id} failed during {phase:?}");
        }
        LoopTick::MikadoSynced { goal_id, node_id } => {
            println!("[droska] synced Mikado goal {goal_id} node {node_id}");
        }
        LoopTick::MikadoTicketCreated {
            goal_id,
            node_id,
            ticket_id,
        } => {
            println!(
                "[droska] created ticket {ticket_id} for Mikado {goal_id}/{node_id}"
            );
        }
        LoopTick::MikadoPrerequisitesAdded {
            goal_id,
            node_id,
            prerequisite_count,
        } => {
            println!(
                "[droska] added {prerequisite_count} prerequisite(s) for Mikado {goal_id}/{node_id}"
            );
        }
        LoopTick::MikadoFailed {
            goal_id,
            node_id,
            phase,
        } => {
            eprintln!("[droska] Mikado {goal_id}/{node_id} failed during {phase:?}");
        }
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

    use droska_protocol::{TicketOpenArgs, TicketToolCall};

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
        let opened = match ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root,
                subject: "Invoke nonexistent tool".to_owned(),
                rationale: "Test failure latching in ticket event loop.".to_owned(),
                tool_call: Some(TicketToolCall {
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
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let loop_ctl = DroskaEventLoop::new(dir.clone(), reg, None, None);

        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::Failed {
                ticket_id: opened.id.clone(),
                phase: TicketWorkPhase::ExecutingTool,
            }
        );
        assert!(matches!(
            loop_ctl.execution_status(&opened.id),
            TicketExecutionStatus::Failed {
                phase: TicketWorkPhase::ExecutingTool,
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
                phase: TicketWorkPhase::ExecutingTool,
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_mikado_ticket_creation_is_latched_until_mutated() {
        use std::sync::atomic::AtomicUsize;

        use droska_agent::error::AgentError;
        use droska_agent::requester::PrerequisiteDiscoveryOutput;
        use droska_protocol::{MikadoCreateGoalArgs, MikadoStartExperimentOutput};

        struct FailingRequester {
            calls: AtomicUsize,
        }

        impl MikadoRequester for FailingRequester {
            fn create_experiment_ticket(
                &self,
                _: &Path,
                _: &str,
                _: &str,
            ) -> Result<MikadoStartExperimentOutput, AgentError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                Err(AgentError::ContractViolation(
                    "no suitable edit tool found".to_owned(),
                ))
            }

            fn discover_prerequisites(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                Err(AgentError::ContractViolation(
                    "prerequisite discovery failed".to_owned(),
                ))
            }
        }

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-mikado-latch-{}-{id}",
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
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Complex goal needing a tool that fails once".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let requester = Arc::new(FailingRequester {
            calls: AtomicUsize::new(0),
        });
        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let loop_ctl = DroskaEventLoop::new(dir.clone(), reg, None, Some(requester.clone()));

        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::MikadoFailed {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                phase: MikadoWorkPhase::CreatingTicket,
            }
        );
        assert_eq!(requester.calls.load(Ordering::Relaxed), 1);
        assert!(matches!(
            loop_ctl.mikado_execution_status(&goal.goal_id),
            MikadoExecutionStatus::Failed {
                phase: MikadoWorkPhase::CreatingTicket,
                ..
            }
        ));

        // Immediate subsequent tick does not spin on the failed node.
        assert_eq!(loop_ctl.step_once(), LoopTick::Idle);
        assert_eq!(requester.calls.load(Ordering::Relaxed), 1);

        // Mutating notification clears latch & status so retry runs once again.
        loop_ctl.notify_mikado(&dir, Some(&goal.goal_id), None);
        assert_eq!(loop_ctl.mikado_execution_status(&goal.goal_id), MikadoExecutionStatus::Idle);
        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::MikadoFailed {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id,
                phase: MikadoWorkPhase::CreatingTicket,
            }
        );
        assert_eq!(requester.calls.load(Ordering::Relaxed), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_mikado_prerequisite_discovery_is_latched_until_mutated() {
        use std::sync::atomic::AtomicUsize;

        use droska_agent::error::AgentError;
        use droska_agent::requester::PrerequisiteDiscoveryOutput;
        use droska_protocol::{
            MikadoCreateGoalArgs, MikadoStartExperimentArgs, MikadoStartExperimentOutput,
            TicketMarkExecutedArgs, TicketMarkRevertedArgs, TicketRequestRevertArgs, TicketToolCall,
        };

        struct FailingDiscoveryRequester {
            discovery_calls: AtomicUsize,
        }

        impl MikadoRequester for FailingDiscoveryRequester {
            fn create_experiment_ticket(
                &self,
                _: &Path,
                _: &str,
                _: &str,
            ) -> Result<MikadoStartExperimentOutput, AgentError> {
                unreachable!("not in Planning state")
            }

            fn discover_prerequisites(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
                self.discovery_calls.fetch_add(1, Ordering::Relaxed);
                Err(AgentError::ContractViolation(
                    "could not decompose prerequisites".to_owned(),
                ))
            }
        }

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-mikado-discovery-latch-{}-{id}",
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
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Blocked goal needing prerequisites after revert".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let exp = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                subject: "Try goal".to_owned(),
                rationale: "Initial attempt".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "touch_file".to_owned(),
                    args: serde_json::json!({ "path": "goal.txt" }),
                }),
                predicted_outcome: "goal.txt exists".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        let ticket_id = exp.ticket.id;
        let _ = ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: root.clone(),
                id: ticket_id.clone(),
                execution_summary: "Attempted touch_file".to_owned(),
            }),
        )
        .unwrap();
        let _ = ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: root.clone(),
                id: ticket_id.clone(),
                observed_outcome: "Missing prereq".to_owned(),
                failure_hypothesis: "Need prereq first".to_owned(),
            }),
        )
        .unwrap();
        let _ = ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkReverted(TicketMarkRevertedArgs {
                root,
                id: ticket_id,
                revert_summary: "Reverted".to_owned(),
            }),
        )
        .unwrap();

        let requester = Arc::new(FailingDiscoveryRequester {
            discovery_calls: AtomicUsize::new(0),
        });
        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let loop_ctl = DroskaEventLoop::new(dir.clone(), reg, None, Some(requester.clone()));

        // First step syncs the reverted ticket into DiscoveringPrerequisites.
        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::MikadoSynced {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
            }
        );

        // Next step runs discovery once and latches on failure.
        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::MikadoFailed {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                phase: MikadoWorkPhase::DiscoveringPrerequisites,
            }
        );
        assert_eq!(requester.discovery_calls.load(Ordering::Relaxed), 1);
        assert!(matches!(
            loop_ctl.mikado_execution_status(&goal.goal_id),
            MikadoExecutionStatus::Failed {
                phase: MikadoWorkPhase::DiscoveringPrerequisites,
                ..
            }
        ));

        // Immediate retry stays idle.
        assert_eq!(loop_ctl.step_once(), LoopTick::Idle);
        assert_eq!(requester.discovery_calls.load(Ordering::Relaxed), 1);

        // Explicit notify clears latch so retry happens once more.
        loop_ctl.notify_mikado(&dir, Some(&goal.goal_id), None);
        assert_eq!(loop_ctl.mikado_execution_status(&goal.goal_id), MikadoExecutionStatus::Idle);
        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::MikadoFailed {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id,
                phase: MikadoWorkPhase::DiscoveringPrerequisites,
            }
        );
        assert_eq!(requester.discovery_calls.load(Ordering::Relaxed), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn headless_loop_runs_mikado_goal_to_completion_and_shuts_down() {
        use std::sync::atomic::AtomicBool;

        use droska_agent::error::AgentError;
        use droska_agent::requester::PrerequisiteDiscoveryOutput;
        use droska_agent::verifier::VerificationOutcome;
        use droska_protocol::{
            MikadoCreateGoalArgs, MikadoGetArgs, MikadoStartExperimentArgs,
            MikadoStartExperimentOutput, TicketKeepArgs,
        };

        struct HeadlessRequester {
            created: AtomicBool,
        }

        impl MikadoRequester for HeadlessRequester {
            fn create_experiment_ticket(
                &self,
                root: &Path,
                goal_id: &str,
                node_id: &str,
            ) -> Result<MikadoStartExperimentOutput, AgentError> {
                self.created.store(true, Ordering::Relaxed);
                let out = match mikado::dispatch(
                    Role::Requester,
                    &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                        root: root.to_string_lossy().into_owned(),
                        goal_id: goal_id.to_owned(),
                        node_id: node_id.to_owned(),
                        subject: "Write marker.txt".to_owned(),
                        rationale: "Headless smoke test ticket.".to_owned(),
                        tool_call: Some(TicketToolCall {
                            tool: "bash".to_owned(),
                            args: serde_json::json!({
                                "command": "printf 'ok\\n' > marker.txt",
                                "cwd": root.to_string_lossy(),
                                "timeout_ms": 5000
                            }),
                        }),
                        predicted_outcome: "marker.txt exists cleanly.".to_owned(),
                        model: None,
                    }),
                )? {
                    MikadoOutput::StartExperiment(o) => o,
                    other => unreachable!("unexpected StartExperiment: {other:?}"),
                };
                Ok(out)
            }

            fn discover_prerequisites(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
                unreachable!("unexpected discover_prerequisites in direct-keep headless test")
            }
        }

        struct KeepVerifier;
        impl TicketVerifier for KeepVerifier {
            fn verify_ticket(
                &self,
                root: &Path,
                ticket_id: &str,
            ) -> Result<VerificationOutcome, AgentError> {
                let ticket = match ticket::dispatch(
                    Role::Verifier,
                    &TicketAction::Keep(TicketKeepArgs {
                        root: root.to_string_lossy().into_owned(),
                        id: ticket_id.to_owned(),
                        observed_outcome: "Verified cleanly".to_owned(),
                    }),
                )? {
                    TicketOutput::Keep(t) => t,
                    other => unreachable!("unexpected Keep: {other:?}"),
                };
                Ok(VerificationOutcome::Kept { ticket, turns: 1 })
            }
        }

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-headless-loop-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Headless Test"],
            vec!["config", "user.email", "headless@droska.local"],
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
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Verify headless loop completes a goal cleanly".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => unreachable!("unexpected CreateGoal: {other:?}"),
        };

        let requester = Arc::new(HeadlessRequester {
            created: AtomicBool::new(false),
        });
        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let loop_ctl = Arc::new(DroskaEventLoop::new(
            dir.clone(),
            reg,
            Some(Arc::new(KeepVerifier)),
            Some(requester.clone()),
        ));

        let shutdown = Arc::new(Notify::new());
        let shutdown_wait = Arc::clone(&shutdown);
        let loop_handle = tokio::spawn(Arc::clone(&loop_ctl).run_until_shutdown(async move {
            shutdown_wait.notified().await;
        }));

        let mut completed = false;
        for _ in 0..200 {
            let graph = match mikado::dispatch(
                Role::Human,
                &MikadoAction::Get(MikadoGetArgs {
                    root: root.clone(),
                    goal_id: goal.goal_id.clone(),
                }),
            )
            .unwrap()
            {
                MikadoOutput::Get(g) => g,
                other => unreachable!("unexpected Get: {other:?}"),
            };
            if matches!(graph.loop_state, MikadoLoopState::Completed { .. }) {
                completed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(completed, "headless loop did not complete Mikado goal");
        assert!(requester.created.load(Ordering::Relaxed));

        shutdown.notify_one();
        tokio::time::timeout(Duration::from_secs(2), loop_handle)
            .await
            .expect("headless loop did not shut down cleanly")
            .unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn deterministic_tool_error_skips_verifier_discovers_before_revert_then_reverts() {
        use droska_agent::error::AgentError;
        use droska_agent::requester::PrerequisiteDiscoveryOutput;
        use droska_agent::verifier::VerificationOutcome;
        use droska_protocol::{
            MikadoAddPrerequisitesArgs, MikadoCreateGoalArgs, MikadoPrerequisiteSpec,
            MikadoStartExperimentArgs, MikadoStartExperimentOutput, ToolError, ToolErrorCode,
            ToolTag,
        };

        struct PanicVerifier;
        impl TicketVerifier for PanicVerifier {
            fn verify_ticket(&self, _: &Path, _: &str) -> Result<VerificationOutcome, AgentError> {
                unreachable!("Verifier must not run on deterministic tool error");
            }
        }

        struct InspectingRequester;
        impl MikadoRequester for InspectingRequester {
            fn create_experiment_ticket(
                &self,
                _: &Path,
                _: &str,
                _: &str,
            ) -> Result<MikadoStartExperimentOutput, AgentError> {
                unreachable!("experiment already started");
            }

            fn discover_prerequisites(
                &self,
                root: &Path,
                goal_id: &str,
                node_id: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
                assert!(
                    root.join("broken.txt").exists(),
                    "broken.txt must still exist during prerequisite discovery"
                );
                let graph = match mikado::dispatch(
                    Role::Requester,
                    &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                        root: root.to_string_lossy().into_owned(),
                        goal_id: goal_id.to_owned(),
                        parent_node_id: node_id.to_owned(),
                        prerequisites: vec![MikadoPrerequisiteSpec {
                            description: "Fix broken precondition".to_owned(),
                        }],
                    }),
                )? {
                    MikadoOutput::AddPrerequisites(g) => g,
                    other => unreachable!("unexpected AddPrerequisites: {other:?}"),
                };
                Ok(PrerequisiteDiscoveryOutput {
                    graph,
                    added_count: 1,
                })
            }
        }

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-det-err-loop-{}-{id}",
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

        let broken_path = dir.join("broken.txt");
        let mut reg = ToolRegistry::with_builtin_tools(None);
        reg.register_rust(
            "failing_write",
            "Writes broken.txt then fails deterministically.",
            serde_json::json!({ "type": "object", "properties": {} }),
            vec![ToolTag::Write],
            Arc::new(move |_, _| {
                fs::write(&broken_path, "broken\n").unwrap();
                Err(ToolError {
                    code: ToolErrorCode::InvalidInput,
                    message: "missing prerequisite symbol".to_owned(),
                })
            }),
        )
        .unwrap();

        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Goal hitting deterministic tool error".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => unreachable!("unexpected CreateGoal: {other:?}"),
        };
        let exp = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                subject: "Try failing_write".to_owned(),
                rationale: "Exercise deterministic error flow.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "failing_write".to_owned(),
                    args: serde_json::json!({}),
                }),
                predicted_outcome: "Completes cleanly.".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => unreachable!("unexpected StartExperiment: {other:?}"),
        };

        let loop_ctl = DroskaEventLoop::new(
            dir.clone(),
            Arc::new(reg),
            Some(Arc::new(PanicVerifier)),
            Some(Arc::new(InspectingRequester)),
        );

        // 1. ExecutingTool commits broken.txt and moves straight to RevertRequested (no Verifier).
        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                ticket_id: exp.ticket.id.clone(),
                phase: TicketWorkPhase::ExecutingTool,
            }
        );
        assert!(dir.join("broken.txt").exists());

        // 2. Mikado syncs RevertRequested -> DiscoveringPrerequisites without reverting yet.
        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::MikadoSynced {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
            }
        );
        assert!(dir.join("broken.txt").exists());

        // 3. Requester discovers prerequisites while broken.txt is still on disk.
        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::MikadoPrerequisitesAdded {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                prerequisite_count: 1,
            }
        );

        // 4. Revert runs afterwards, removing broken.txt while preserving .droska/mikado/ prerequisites.
        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                ticket_id: exp.ticket.id,
                phase: TicketWorkPhase::Reverting,
            }
        );
        assert!(!dir.join("broken.txt").exists());

        let reloaded = match mikado::dispatch(
            Role::Human,
            &MikadoAction::Get(droska_protocol::MikadoGetArgs {
                root,
                goal_id: goal.goal_id,
            }),
        )
        .unwrap()
        {
            MikadoOutput::Get(g) => g,
            other => unreachable!("unexpected Get: {other:?}"),
        };
        assert_eq!(reloaded.nodes.len(), 2);
        assert!(
            reloaded
                .nodes
                .iter()
                .any(|n| n.description == "Fix broken precondition")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_until_done_returns_ok_when_mikado_goal_completes() {
        use std::sync::atomic::AtomicBool;

        use droska_agent::error::AgentError;
        use droska_agent::requester::PrerequisiteDiscoveryOutput;
        use droska_agent::verifier::VerificationOutcome;
        use droska_protocol::{
            MikadoCreateGoalArgs, MikadoGetArgs, MikadoStartExperimentArgs,
            MikadoStartExperimentOutput, TicketKeepArgs, ToolTag,
        };

        struct OneShotRequester {
            created: AtomicBool,
        }
        impl MikadoRequester for OneShotRequester {
            fn create_experiment_ticket(
                &self,
                root: &Path,
                goal_id: &str,
                node_id: &str,
            ) -> Result<MikadoStartExperimentOutput, AgentError> {
                self.created.store(true, Ordering::Relaxed);
                match mikado::dispatch(
                    Role::Requester,
                    &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                        root: root.to_string_lossy().into_owned(),
                        goal_id: goal_id.to_owned(),
                        node_id: node_id.to_owned(),
                        subject: "Write done.txt".to_owned(),
                        rationale: "Satisfy goal directly.".to_owned(),
                        tool_call: Some(TicketToolCall {
                            tool: "write_done".to_owned(),
                            args: serde_json::json!({}),
                        }),
                        predicted_outcome: "done.txt exists".to_owned(),
                        model: None,
                    }),
                )? {
                    MikadoOutput::StartExperiment(out) => Ok(out),
                    other => unreachable!("unexpected StartExperiment: {other:?}"),
                }
            }

            fn discover_prerequisites(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
                unreachable!("unexpected discover_prerequisites")
            }
        }

        struct KeepVerifier;
        impl TicketVerifier for KeepVerifier {
            fn verify_ticket(
                &self,
                root: &Path,
                ticket_id: &str,
            ) -> Result<VerificationOutcome, AgentError> {
                let ticket = match ticket::dispatch(
                    Role::Verifier,
                    &TicketAction::Keep(TicketKeepArgs {
                        root: root.to_string_lossy().into_owned(),
                        id: ticket_id.to_owned(),
                        observed_outcome: "verified".to_owned(),
                    }),
                )? {
                    TicketOutput::Keep(t) => t,
                    other => unreachable!("unexpected Keep: {other:?}"),
                };
                Ok(VerificationOutcome::Kept { ticket, turns: 1 })
            }
        }

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-until-done-ok-{}-{id}",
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

        let done_path = dir.join("done.txt");
        let mut reg = ToolRegistry::with_builtin_tools(None);
        reg.register_rust(
            "write_done",
            "Write done.txt.",
            serde_json::json!({ "type": "object", "properties": {} }),
            vec![ToolTag::Write],
            Arc::new(move |_, _| {
                fs::write(&done_path, "ok\n").unwrap();
                Ok(serde_json::json!({ "ok": true }))
            }),
        )
        .unwrap();

        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Create done.txt".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => unreachable!("unexpected CreateGoal: {other:?}"),
        };

        let loop_ctl = Arc::new(DroskaEventLoop::new(
            dir.clone(),
            Arc::new(reg),
            Some(Arc::new(KeepVerifier)),
            Some(Arc::new(OneShotRequester {
                created: AtomicBool::new(false),
            })),
        ));

        let ticks = loop_ctl
            .run_until_done(Some(10), std::future::pending())
            .await
            .unwrap();
        assert!(ticks > 0);
        let graph = match mikado::dispatch(
            Role::Human,
            &MikadoAction::Get(MikadoGetArgs {
                root,
                goal_id: goal.goal_id,
            }),
        )
        .unwrap()
        {
            MikadoOutput::Get(g) => g,
            other => unreachable!("unexpected Get: {other:?}"),
        };
        assert!(matches!(graph.loop_state, MikadoLoopState::Completed { .. }));

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_until_done_returns_err_when_phase_latches_failed() {
        use droska_agent::error::AgentError;
        use droska_agent::requester::PrerequisiteDiscoveryOutput;
        use droska_protocol::{MikadoCreateGoalArgs, MikadoStartExperimentOutput};

        struct AlwaysFailRequester;
        impl MikadoRequester for AlwaysFailRequester {
            fn create_experiment_ticket(
                &self,
                _: &Path,
                _: &str,
                _: &str,
            ) -> Result<MikadoStartExperimentOutput, AgentError> {
                Err(AgentError::ContractViolation("boom".to_owned()))
            }

            fn discover_prerequisites(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
                unreachable!("unexpected discover_prerequisites")
            }
        }

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-until-done-fail-{}-{id}",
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
        mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Goal that stalls".to_owned(),
            }),
        )
        .unwrap();

        let loop_ctl = Arc::new(DroskaEventLoop::new(
            dir.clone(),
            Arc::new(ToolRegistry::with_builtin_tools(None)),
            None,
            Some(Arc::new(AlwaysFailRequester)),
        ));

        let err = loop_ctl
            .run_until_done(Some(10), std::future::pending())
            .await
            .unwrap_err();
        assert!(err.contains("stalled"), "unexpected error: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_until_done_returns_err_when_max_ticks_exceeded() {
        use droska_agent::error::AgentError;
        use droska_agent::requester::PrerequisiteDiscoveryOutput;
        use droska_protocol::{
            MikadoCreateGoalArgs, MikadoStartExperimentArgs, MikadoStartExperimentOutput,
            ToolTag,
        };

        struct OneShotRequester;
        impl MikadoRequester for OneShotRequester {
            fn create_experiment_ticket(
                &self,
                root: &Path,
                goal_id: &str,
                node_id: &str,
            ) -> Result<MikadoStartExperimentOutput, AgentError> {
                match mikado::dispatch(
                    Role::Requester,
                    &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                        root: root.to_string_lossy().into_owned(),
                        goal_id: goal_id.to_owned(),
                        node_id: node_id.to_owned(),
                        subject: "Write wait.txt".to_owned(),
                        rationale: "Needs more than 1 tick.".to_owned(),
                        tool_call: Some(TicketToolCall {
                            tool: "write_wait".to_owned(),
                            args: serde_json::json!({}),
                        }),
                        predicted_outcome: "wait.txt exists".to_owned(),
                        model: None,
                    }),
                )? {
                    MikadoOutput::StartExperiment(out) => Ok(out),
                    other => unreachable!("unexpected StartExperiment: {other:?}"),
                }
            }

            fn discover_prerequisites(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
                unreachable!("unexpected discover_prerequisites")
            }
        }

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-until-done-max-{}-{id}",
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

        let wait_path = dir.join("wait.txt");
        let mut reg = ToolRegistry::with_builtin_tools(None);
        reg.register_rust(
            "write_wait",
            "Write wait.txt.",
            serde_json::json!({ "type": "object", "properties": {} }),
            vec![ToolTag::Write],
            Arc::new(move |_, _| {
                fs::write(&wait_path, "ok\n").unwrap();
                Ok(serde_json::json!({ "ok": true }))
            }),
        )
        .unwrap();

        let root = dir.to_string_lossy().into_owned();
        mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Goal needing multiple ticks".to_owned(),
            }),
        )
        .unwrap();

        let loop_ctl = Arc::new(DroskaEventLoop::new(
            dir.clone(),
            Arc::new(reg),
            None,
            Some(Arc::new(OneShotRequester)),
        ));

        let err = loop_ctl
            .run_until_done(Some(1), std::future::pending())
            .await
            .unwrap_err();
        assert!(err.contains("--max-ticks"), "unexpected error: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn event_loop_revises_gate_failed_ticket_without_invoking_verifier() {
        use std::sync::atomic::AtomicUsize;

        use droska_agent::requester::PrerequisiteDiscoveryOutput;
        use droska_protocol::{
            MikadoCreateGoalArgs, MikadoGetArgs, MikadoLoopState, MikadoStartExperimentArgs,
            MikadoStartExperimentOutput, TicketKeepArgs,
        };

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-event-loop-gate-{}-{id}",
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
        fs::write(
            dir.join(".droska.yml"),
            "review_gate:\n  tool: python__run_doctests\n  args:\n    path: solution.py\n  max_revisions: 2\n",
        )
        .unwrap();
        fs::write(
            dir.join("solution.py"),
            "def inc(x: int) -> int:\n    \"\"\"\n    >>> inc(1)\n    2\n    \"\"\"\n    pass\n",
        )
        .unwrap();
        for git_args in [
            vec!["add", ".droska.yml", "solution.py"],
            vec!["commit", "-q", "-m", "Add solution stub and gate"],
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

        let reg = Arc::new(ToolRegistry::with_builtin_tools_for_repo(&dir, None).unwrap());
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Implement inc.".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        struct GateRevisingRequester;
        impl MikadoRequester for GateRevisingRequester {
            fn create_experiment_ticket(
                &self,
                root: &Path,
                goal_id: &str,
                node_id: &str,
            ) -> Result<MikadoStartExperimentOutput, droska_agent::error::AgentError> {
                let out = match mikado::dispatch(
                    Role::Requester,
                    &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                        root: root.to_string_lossy().into_owned(),
                        goal_id: goal_id.to_owned(),
                        node_id: node_id.to_owned(),
                        subject: "Implement inc (buggy)".to_owned(),
                        rationale: "Try initial edit.".to_owned(),
                        tool_call: Some(TicketToolCall {
                            tool: "edit_file".to_owned(),
                            args: serde_json::json!({
                                "path": "solution.py",
                                "old_text": "    pass",
                                "new_text": "    return x + 2"
                            }),
                        }),
                        predicted_outcome: "Doctest passes.".to_owned(),
                        model: None,
                    }),
                )? {
                    MikadoOutput::StartExperiment(o) => o,
                    other => panic!("expected StartExperiment, got {other:?}"),
                };
                Ok(out)
            }

            fn discover_prerequisites(
                &self,
                _: &Path,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, droska_agent::error::AgentError> {
                panic!("discover_prerequisites must not be called when review gate fixes typo");
            }

            fn revise_gate_failed_ticket(
                &self,
                root: &Path,
                ticket_id: &str,
            ) -> Result<droska_agent::requester::GateRevisionOutcome, droska_agent::error::AgentError> {
                let revised = match ticket::dispatch(
                    Role::Requester,
                    &TicketAction::Revise(droska_protocol::TicketReviseArgs {
                        root: root.to_string_lossy().into_owned(),
                        id: ticket_id.to_owned(),
                        subject: Some("Implement inc (fixed)".to_owned()),
                        rationale: None,
                        tool_call: TicketToolCall {
                            tool: "edit_file".to_owned(),
                            args: serde_json::json!({
                                "path": "solution.py",
                                "old_text": "    pass",
                                "new_text": "    return x + 1"
                            }),
                        },
                        predicted_outcome: None,
                    }),
                )? {
                    TicketOutput::Revise(t) => t,
                    other => panic!("expected Revise, got {other:?}"),
                };
                Ok(droska_agent::requester::GateRevisionOutcome::Revised {
                    ticket: Box::new(revised),
                })
            }
        }

        let verifier_calls = Arc::new(AtomicUsize::new(0));
        struct CountingVerifier(Arc<AtomicUsize>);
        impl TicketVerifier for CountingVerifier {
            fn verify_ticket(
                &self,
                root: &Path,
                ticket_id: &str,
            ) -> Result<droska_agent::verifier::VerificationOutcome, droska_agent::error::AgentError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                let kept = match ticket::dispatch(
                    Role::Verifier,
                    &TicketAction::Keep(TicketKeepArgs {
                        root: root.to_string_lossy().into_owned(),
                        id: ticket_id.to_owned(),
                        observed_outcome: "Verified cleanly.".to_owned(),
                    }),
                )? {
                    TicketOutput::Keep(t) => t,
                    other => panic!("expected Keep, got {other:?}"),
                };
                Ok(droska_agent::verifier::VerificationOutcome::Kept {
                    ticket: kept,
                    turns: 1,
                })
            }
        }

        let loop_ctl = DroskaEventLoop::new(
            dir.clone(),
            reg,
            Some(Arc::new(CountingVerifier(Arc::clone(&verifier_calls)))),
            Some(Arc::new(GateRevisingRequester)),
        );

        assert!(matches!(loop_ctl.step_once(), LoopTick::MikadoTicketCreated { .. }));
        assert!(matches!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                phase: TicketWorkPhase::ExecutingTool,
                ..
            }
        ));
        assert_eq!(verifier_calls.load(Ordering::Relaxed), 0);
        assert!(matches!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                phase: TicketWorkPhase::RevisingTicket,
                ..
            }
        ));
        assert!(matches!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                phase: TicketWorkPhase::ExecutingTool,
                ..
            }
        ));
        assert!(matches!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                phase: TicketWorkPhase::Verifying,
                ..
            }
        ));
        assert_eq!(verifier_calls.load(Ordering::Relaxed), 1);
        assert!(matches!(loop_ctl.step_once(), LoopTick::MikadoSynced { .. }));
        let graph = match mikado::dispatch(
            Role::Human,
            &MikadoAction::Get(MikadoGetArgs {
                root,
                goal_id: goal.goal_id,
            }),
        )
        .unwrap()
        {
            MikadoOutput::Get(g) => g,
            other => panic!("expected Get, got {other:?}"),
        };
        assert!(
            matches!(graph.loop_state, MikadoLoopState::Completed { .. }),
            "expected completed Mikado goal, got {:?}",
            graph.loop_state
        );
        assert!(fs::read_to_string(dir.join("solution.py")).unwrap().contains("return x + 1"));

        let _ = fs::remove_dir_all(&dir);
    }
}
