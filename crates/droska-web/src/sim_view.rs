use std::collections::BTreeMap;
use std::time::Duration;

use droska_protocol::{
    Actor, Role, SimAction, SimExecutionStatus, SimGetArgs, SimKeepArgs, SimListArgs,
    SimListOutput, SimMarkExecutedArgs, SimMarkRevertedArgs, SimOpenArgs, SimOutput,
    SimRequestRevertArgs, SimStatus, SimTicket, SimToolCall, SimWorkPhase, ToolBackendKind,
    ToolDescriptor,
};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::tool_form::{
    FieldValue, ParamKind, build_args_json, initial_values, parse_tool_params,
};

fn ticket_is_event_loop_active(ticket: &SimTicket) -> bool {
    (ticket.status == SimStatus::Open && ticket.tool_call.is_some())
        || matches!(
            ticket.status,
            SimStatus::AwaitingVerification | SimStatus::RevertRequested
        )
}

#[derive(Clone, Copy)]
struct ExecPollCtx {
    exec_poll_gen: RwSignal<u64>,
    exec_status: RwSignal<SimExecutionStatus>,
    pane_mode: RwSignal<SimPaneMode>,
    ticket_req_id: RwSignal<u64>,
    on_refresh_list: Callback<String>,
}

fn spawn_execution_poll_step(
    poll_gen: u64,
    root: String,
    id: String,
    idle_retries_left: u8,
    ctx: ExecPollCtx,
) {
    spawn_local(async move {
        if ctx.exec_poll_gen.try_get_untracked() != Some(poll_gen) {
            return;
        }
        let status = match api::fetch_sim_execution(&id).await {
            Ok(s) => s,
            Err(_) if idle_retries_left > 0 => {
                set_timeout(
                    move || {
                        if ctx.exec_poll_gen.try_get_untracked() == Some(poll_gen) {
                            spawn_execution_poll_step(
                                poll_gen,
                                root,
                                id,
                                idle_retries_left - 1,
                                ctx,
                            );
                        }
                    },
                    Duration::from_millis(500),
                );
                return;
            }
            Err(_) => return,
        };
        if ctx.exec_poll_gen.try_get_untracked() != Some(poll_gen) {
            return;
        }
        match status {
            SimExecutionStatus::Running { .. } => {
                let _ = ctx.exec_status.try_set(status);
                set_timeout(
                    move || {
                        if ctx.exec_poll_gen.try_get_untracked() == Some(poll_gen) {
                            spawn_execution_poll_step(poll_gen, root, id, 6, ctx);
                        }
                    },
                    Duration::from_millis(1500),
                );
            }
            SimExecutionStatus::Completed { .. } => {
                let _ = ctx.exec_status.try_set(status);
                ctx.on_refresh_list.run(root.clone());

                let Some(prev_req) = ctx.ticket_req_id.try_get_untracked() else {
                    return;
                };
                let req_id = prev_req + 1;
                let _ = ctx.ticket_req_id.try_set(req_id);
                if let Ok(SimOutput::Get(ticket)) = api::invoke_sim(SimAction::Get(SimGetArgs {
                    root: root.clone(),
                    id: id.clone(),
                }))
                .await
                    && ctx.exec_poll_gen.try_get_untracked() == Some(poll_gen)
                    && ctx.ticket_req_id.try_get_untracked() == Some(req_id)
                {
                    let still_active = ticket_is_event_loop_active(&ticket);
                    let _ = ctx.pane_mode.try_set(SimPaneMode::Ticket(Box::new(ticket)));
                    if still_active {
                        set_timeout(
                            move || {
                                if ctx.exec_poll_gen.try_get_untracked() == Some(poll_gen) {
                                    spawn_execution_poll_step(poll_gen, root, id, 6, ctx);
                                }
                            },
                            Duration::from_millis(1500),
                        );
                    }
                }
            }
            SimExecutionStatus::Idle if idle_retries_left > 0 => {
                let _ = ctx.exec_status.try_set(status);
                set_timeout(
                    move || {
                        if ctx.exec_poll_gen.try_get_untracked() == Some(poll_gen) {
                            spawn_execution_poll_step(
                                poll_gen,
                                root,
                                id,
                                idle_retries_left - 1,
                                ctx,
                            );
                        }
                    },
                    Duration::from_millis(500),
                );
            }
            SimExecutionStatus::Failed { .. } | SimExecutionStatus::Idle => {
                let _ = ctx.exec_status.try_set(status);
            }
        }
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VerifyDecision {
    Keep,
    RequestRevert,
}

#[derive(Clone, Copy)]
struct TransitionFields {
    exec_summary: RwSignal<String>,
    verify_decision: RwSignal<VerifyDecision>,
    verify_observed: RwSignal<String>,
    verify_hypothesis: RwSignal<String>,
    revert_summary: RwSignal<String>,
    error: RwSignal<Option<String>>,
    submitting: RwSignal<bool>,
}

impl TransitionFields {
    fn new() -> Self {
        Self {
            exec_summary: RwSignal::new(String::new()),
            verify_decision: RwSignal::new(VerifyDecision::Keep),
            verify_observed: RwSignal::new(String::new()),
            verify_hypothesis: RwSignal::new(String::new()),
            revert_summary: RwSignal::new(String::new()),
            error: RwSignal::new(None),
            submitting: RwSignal::new(false),
        }
    }

    fn reset(&self) {
        let _ = self.exec_summary.try_set(String::new());
        let _ = self.verify_decision.try_set(VerifyDecision::Keep);
        let _ = self.verify_observed.try_set(String::new());
        let _ = self.verify_hypothesis.try_set(String::new());
        let _ = self.revert_summary.try_set(String::new());
        let _ = self.error.try_set(None);
    }
}

#[derive(Clone)]
enum SimListState {
    Loading,
    Loaded(SimListOutput),
    Error(String),
}

#[derive(Clone)]
enum SimPaneMode {
    Empty,
    NewTicket,
    LoadingTicket(String),
    Ticket(Box<SimTicket>),
    TicketError(String),
}

#[component]
pub fn SimView(
    sim_root: RwSignal<String>,
    browsed_dir: RwSignal<String>,
    on_open_raw_file: Callback<String>,
) -> impl IntoView {
    let sim_root_input = RwSignal::new(sim_root.get_untracked());
    let status_filter = RwSignal::new(None::<SimStatus>);
    let subject_filter = RwSignal::new(None::<String>);
    let query_input = RwSignal::new(String::new());

    let list_state = RwSignal::new(SimListState::Loading);
    let list_req_id = RwSignal::new(0u64);

    let pane_mode = RwSignal::new(SimPaneMode::Empty);
    let ticket_req_id = RwSignal::new(0u64);

    let new_subject = RwSignal::new(String::new());
    let new_rationale = RwSignal::new(String::new());
    let new_tool_name = RwSignal::new(String::new());
    let new_tool_values = RwSignal::new(BTreeMap::<String, FieldValue>::new());
    let new_predicted_outcome = RwSignal::new(String::new());
    let new_custom_parents = RwSignal::new(String::new());
    let new_form_error = RwSignal::new(None::<String>);
    let new_submitting = RwSignal::new(false);

    let available_tools = RwSignal::new(Vec::<ToolDescriptor>::new());
    let tools_error = RwSignal::new(None::<String>);
    let exec_status = RwSignal::new(SimExecutionStatus::Idle);
    let exec_poll_gen = RwSignal::new(0u64);

    on_cleanup(move || {
        let _ = exec_poll_gen.try_update(|g| *g += 1);
    });

    spawn_local(async move {
        match api::fetch_tools_for_role(Role::WootWizard).await {
            Ok(catalog) => {
                let _ = available_tools.try_set(catalog.tools);
            }
            Err(err) => {
                let _ = tools_error.try_set(Some(err));
            }
        }
    });

    let fields = TransitionFields::new();

    let load_list = move |root: String| {
        let trimmed = root.trim().to_owned();
        if trimmed.is_empty() {
            return;
        }

        let req_id = list_req_id.get_untracked() + 1;
        list_req_id.set(req_id);
        list_state.set(SimListState::Loading);

        let status = status_filter.get_untracked();
        let subject = subject_filter
            .get_untracked()
            .filter(|s| !s.trim().is_empty());
        let query = {
            let q = query_input.get_untracked();
            let q = q.trim().to_owned();
            (!q.is_empty()).then_some(q)
        };

        spawn_local(async move {
            let result = api::invoke_sim(SimAction::List(SimListArgs {
                root: trimmed,
                status,
                subject,
                actor: None,
                query,
            }))
            .await;

            if list_req_id.try_get_untracked() != Some(req_id) {
                return;
            }

            match result {
                Ok(SimOutput::List(output)) => {
                    let _ = sim_root_input.try_set(output.root.clone());
                    let _ = list_state.try_set(SimListState::Loaded(output));
                }
                Ok(_) => {
                    let _ = list_state.try_set(SimListState::Error(
                        "unexpected SIM response".to_owned(),
                    ));
                }
                Err(message) => {
                    let _ = list_state.try_set(SimListState::Error(message));
                }
            }
        });
    };

    let poll_ctx = ExecPollCtx {
        exec_poll_gen,
        exec_status,
        pane_mode,
        ticket_req_id,
        on_refresh_list: Callback::new(load_list),
    };

    let poll_execution = move |root: String, id: String, idle_retries: u8| {
        let Some(prev) = exec_poll_gen.try_get_untracked() else {
            return;
        };
        let poll_gen = prev + 1;
        let _ = exec_poll_gen.try_set(poll_gen);
        spawn_execution_poll_step(poll_gen, root, id, idle_retries, poll_ctx);
    };

    let open_ticket = move |id: String| {
        let root = sim_root.get_untracked();
        if root.trim().is_empty() {
            return;
        }

        let req_id = ticket_req_id.get_untracked() + 1;
        ticket_req_id.set(req_id);
        exec_poll_gen.update(|g| *g += 1);
        exec_status.set(SimExecutionStatus::Idle);
        fields.reset();
        pane_mode.set(SimPaneMode::LoadingTicket(id.clone()));

        spawn_local(async move {
            let result = api::invoke_sim(SimAction::Get(SimGetArgs {
                root: root.clone(),
                id,
            }))
            .await;

            if ticket_req_id.try_get_untracked() != Some(req_id) {
                return;
            }

            match result {
                Ok(SimOutput::Get(ticket)) => {
                    let should_poll = ticket_is_event_loop_active(&ticket);
                    let ticket_id = ticket.id.clone();
                    let _ = pane_mode.try_set(SimPaneMode::Ticket(Box::new(ticket)));
                    if should_poll {
                        poll_execution(root, ticket_id, 6);
                    }
                }
                Ok(_) => {
                    let _ = pane_mode.try_set(SimPaneMode::TicketError(
                        "unexpected SIM response".to_owned(),
                    ));
                }
                Err(message) => {
                    let _ = pane_mode.try_set(SimPaneMode::TicketError(message));
                }
            }
        });
    };

    Effect::new(move |_| {
        let root = sim_root.get();
        if !root.trim().is_empty() {
            sim_root_input.set(root.clone());
            load_list(root);
        }
    });

    let on_root_submit = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        let target = sim_root_input.get_untracked().trim().to_owned();
        if target.is_empty() {
            return;
        }
        exec_poll_gen.update(|g| *g += 1);
        pane_mode.set(SimPaneMode::Empty);
        if target == sim_root.get_untracked() {
            load_list(target);
        } else {
            sim_root.set(target);
        }
    };

    let on_use_browsed = move |_| {
        let dir = browsed_dir.get_untracked();
        if !dir.is_empty() && dir != sim_root.get_untracked() {
            exec_poll_gen.update(|g| *g += 1);
            pane_mode.set(SimPaneMode::Empty);
            sim_root.set(dir);
        }
    };

    let on_start_new_ticket = move |_| {
        exec_poll_gen.update(|g| *g += 1);
        new_form_error.set(None);
        pane_mode.set(SimPaneMode::NewTicket);
    };

    let on_tool_change = move |ev: leptos::ev::Event| {
        let chosen = event_target_value(&ev);
        new_tool_name.set(chosen.clone());
        let tools = available_tools.get_untracked();
        if let Some(desc) = tools.iter().find(|t| t.name == chosen) {
            let params = parse_tool_params(&desc.parameters);
            new_tool_values.set(initial_values(
                &desc.name,
                &params,
                &sim_root.get_untracked(),
            ));
        } else {
            new_tool_values.set(BTreeMap::new());
        }
    };

    let on_create_ticket = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        if new_submitting.get_untracked() {
            return;
        }

        let root = sim_root.get_untracked();
        let subject = new_subject.get_untracked();
        let rationale = new_rationale.get_untracked();
        let predicted_outcome = new_predicted_outcome.get_untracked();
        let tool_name = new_tool_name.get_untracked().trim().to_owned();
        let tool_call = if tool_name.is_empty() {
            None
        } else {
            let Some(desc) = available_tools
                .get_untracked()
                .into_iter()
                .find(|t| t.name == tool_name)
            else {
                new_form_error.set(Some(format!("Unknown tool selected: {tool_name}")));
                return;
            };
            let params = parse_tool_params(&desc.parameters);
            let args = match build_args_json(&params, &new_tool_values.get_untracked()) {
                Ok(val) => val,
                Err(msg) => {
                    new_form_error.set(Some(msg));
                    return;
                }
            };
            Some(SimToolCall {
                tool: tool_name,
                args,
            })
        };
        let raw_parents = new_custom_parents.get_untracked();
        let parents = if raw_parents.trim().is_empty() {
            None
        } else {
            Some(
                raw_parents
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect(),
            )
        };

        new_form_error.set(None);
        new_submitting.set(true);

        spawn_local(async move {
            let result = api::invoke_sim(SimAction::Open(SimOpenArgs {
                root: root.clone(),
                subject,
                rationale,
                tool_call,
                predicted_outcome,
                parents,
                model: None,
            }))
            .await;

            let _ = new_submitting.try_set(false);

            match result {
                Ok(SimOutput::Open(ticket)) => {
                    let _ = new_subject.try_set(String::new());
                    let _ = new_rationale.try_set(String::new());
                    let _ = new_tool_name.try_set(String::new());
                    let _ = new_tool_values.try_set(BTreeMap::new());
                    let _ = new_predicted_outcome.try_set(String::new());
                    let _ = new_custom_parents.try_set(String::new());
                    let should_poll = ticket_is_event_loop_active(&ticket);
                    let ticket_id = ticket.id.clone();
                    let _ = pane_mode.try_set(SimPaneMode::Ticket(Box::new(ticket)));
                    load_list(root.clone());
                    if should_poll {
                        poll_execution(root, ticket_id, 6);
                    }
                }
                Ok(_) => {
                    let _ = new_form_error.try_set(Some("unexpected SIM response".to_owned()));
                }
                Err(message) => {
                    let _ = new_form_error.try_set(Some(message));
                }
            }
        });
    };

    let selected_ticket_id = move || match pane_mode.get() {
        SimPaneMode::Ticket(ticket) => Some(ticket.id),
        SimPaneMode::LoadingTicket(id) => Some(id),
        _ => None,
    };

    view! {
        <div class="sim-toolbar">
            <form class="path-form" on:submit=on_root_submit>
                <span class="toolbar-label">"Repo"</span>
                <input
                    type="text"
                    class="path-input"
                    placeholder="/path/to/repo"
                    spellcheck="false"
                    prop:value=move || sim_root_input.get()
                    on:input=move |ev| sim_root_input.set(event_target_value(&ev))
                />
                <button type="submit" class="nav-btn">"Load"</button>
            </form>

            <button
                type="button"
                class="nav-btn"
                title="Point SIM at the directory currently open in Files"
                disabled=move || {
                    let dir = browsed_dir.get();
                    dir.is_empty() || dir == sim_root.get()
                }
                on:click=on_use_browsed
            >
                "Use browsed folder"
            </button>

            <button
                type="button"
                class="nav-btn primary-btn"
                on:click=on_start_new_ticket
            >
                "+ New SIM Ticket"
            </button>
        </div>

        <main class="workspace">
            <aside class="sidebar">
                <div class="sim-filters">
                    <input
                        type="text"
                        class="filter-input"
                        placeholder="Search tickets…"
                        spellcheck="false"
                        prop:value=move || query_input.get()
                        on:input=move |ev| {
                            query_input.set(event_target_value(&ev));
                            load_list(sim_root.get_untracked());
                        }
                    />

                    <div class="status-pills">
                        {[
                            (None, "All"),
                            (Some(SimStatus::Open), "Open"),
                            (Some(SimStatus::AwaitingVerification), "Verify"),
                            (Some(SimStatus::RevertRequested), "Revert Req"),
                            (Some(SimStatus::Kept), "Kept"),
                            (Some(SimStatus::Reverted), "Reverted"),
                        ]
                        .into_iter()
                        .map(|(status_opt, label)| {
                            view! {
                                <button
                                    type="button"
                                    class=move || {
                                        if status_filter.get() == status_opt {
                                            "pill-btn active"
                                        } else {
                                            "pill-btn"
                                        }
                                    }
                                    on:click=move |_| {
                                        status_filter.set(status_opt);
                                        load_list(sim_root.get_untracked());
                                    }
                                >
                                    {label}
                                </button>
                            }
                        })
                        .collect_view()}
                    </div>

                    {move || match list_state.get() {
                        SimListState::Loaded(out) if !out.subjects.is_empty() => {
                            let chips = out
                                .subjects
                                .into_iter()
                                .map(|item| {
                                    let subj = item.subject;
                                    let subj_cmp = subj.clone();
                                    let subj_click = subj.clone();
                                    let label = format!("{subj} ({})", item.count);
                                    view! {
                                        <button
                                            type="button"
                                            class=move || {
                                                if subject_filter.get().as_deref() == Some(subj_cmp.as_str()) {
                                                    "cause-chip active"
                                                } else {
                                                    "cause-chip"
                                                }
                                            }
                                            title=subj.clone()
                                            on:click=move |_| {
                                                let next = if subject_filter.get_untracked().as_deref()
                                                    == Some(subj_click.as_str())
                                                {
                                                    None
                                                } else {
                                                    Some(subj_click.clone())
                                                };
                                                subject_filter.set(next);
                                                load_list(sim_root.get_untracked());
                                            }
                                        >
                                            {label}
                                        </button>
                                    }
                                })
                                .collect_view();
                            view! { <div class="cause-chips">{chips}</div> }.into_any()
                        }
                        _ => ().into_any(),
                    }}
                </div>

                <div class="entry-list">
                    {move || match list_state.get() {
                        SimListState::Loading => view! {
                            <div class="sidebar-status">"Loading SIM tickets…"</div>
                        }
                        .into_any(),
                        SimListState::Error(message) => view! {
                            <div class="sidebar-error">
                                <div class="error-title">"Cannot load .sim/"</div>
                                <div class="error-msg">{message}</div>
                            </div>
                        }
                        .into_any(),
                        SimListState::Loaded(output) => {
                            let shown = output.tickets.len();
                            let total = output.total_tickets;
                            let tips_count = output.tips.len();
                            let summary = format!(
                                "{shown} of {total} tickets · {tips_count} {}",
                                if tips_count == 1 { "tip" } else { "tips" }
                            );

                            let rows = if output.tickets.is_empty() {
                                view! {
                                    <div class="sidebar-status">
                                        {if total == 0 {
                                            "No .sim/ tickets yet"
                                        } else {
                                            "No tickets match current filters"
                                        }}
                                    </div>
                                }
                                .into_any()
                            } else {
                                output
                                    .tickets
                                    .into_iter()
                                    .map(|ticket| {
                                        let id_for_select = ticket.id.clone();
                                        let id_for_click = ticket.id.clone();
                                        let status_cls = status_badge_class(ticket.status);
                                        let status_text = status_label(ticket.status);
                                        let actor_text = match ticket.actor {
                                            droska_protocol::Actor::Human => "human",
                                            droska_protocol::Actor::Agent => "agent",
                                        };
                                        let sub_meta = match &ticket.model {
                                            Some(model) => format!("{} · {actor_text} ({model})", ticket.id),
                                            None => format!("{} · {actor_text}", ticket.id),
                                        };
                                        let subject_title = ticket.subject.clone();

                                        view! {
                                            <button
                                                type="button"
                                                class=move || {
                                                    if selected_ticket_id().as_deref() == Some(id_for_select.as_str()) {
                                                        "ticket-row selected"
                                                    } else {
                                                        "ticket-row"
                                                    }
                                                }
                                                on:click=move |_| open_ticket(id_for_click.clone())
                                            >
                                                <div class="ticket-row-top">
                                                    <span class=status_cls>{status_text}</span>
                                                    <span class="ticket-cause" title=subject_title>
                                                        {ticket.subject}
                                                    </span>
                                                    {ticket.is_tip.then(|| view! {
                                                        <span class="tip-badge">"tip"</span>
                                                    })}
                                                </div>
                                                <div class="ticket-row-sub">{sub_meta}</div>
                                            </button>
                                        }
                                    })
                                    .collect_view()
                                    .into_any()
                            };

                            view! {
                                <>
                                    <div class="sim-list-meta">{summary}</div>
                                    {rows}
                                </>
                            }
                            .into_any()
                        }
                    }}
                </div>
            </aside>

            <section class="reader-pane">
                {move || match pane_mode.get() {
                    SimPaneMode::Empty => view! {
                        <div class="reader-empty">
                            <div class="empty-title">"Select a SIM ticket or create one"</div>
                            <div class="empty-subtitle">
                                "Open a ticket before an edit action, then close and archive it with the observed outcome."
                            </div>
                        </div>
                    }
                    .into_any(),

                    SimPaneMode::LoadingTicket(id) => view! {
                        <div class="reader-header">
                            <div class="file-path">{id}</div>
                        </div>
                        <div class="reader-state">"Loading SIM ticket…"</div>
                    }
                    .into_any(),

                    SimPaneMode::TicketError(message) => view! {
                        <div class="reader-error">
                            <div class="error-title">"Cannot load SIM ticket"</div>
                            <div class="error-msg">{message}</div>
                        </div>
                    }
                    .into_any(),

                    SimPaneMode::NewTicket => {
                        let current_tips = match list_state.get() {
                            SimListState::Loaded(out) => out.tips,
                            _ => Vec::new(),
                        };
                        let tips_summary = if current_tips.is_empty() {
                            "Auto-link parents: none (initial root ticket)".to_owned()
                        } else {
                            format!("Auto-link current tips: {}", current_tips.join(", "))
                        };
                        let subject_options = match list_state.get() {
                            SimListState::Loaded(out) => out
                                .subjects
                                .into_iter()
                                .map(|c| view! { <option value=c.subject /> })
                                .collect_view(),
                            _ => Vec::new().collect_view(),
                        };

                        view! {
                            <div class="reader-header">
                                <div class="file-path">"New SIM Ticket"</div>
                                <div class="file-badges">
                                    <button
                                        type="button"
                                        class="nav-btn pager-btn"
                                        on:click=move |_| {
                                            exec_poll_gen.update(|g| *g += 1);
                                            pane_mode.set(SimPaneMode::Empty);
                                        }
                                    >
                                        "Cancel"
                                    </button>
                                </div>
                            </div>

                            <form class="sim-detail sim-form" on:submit=on_create_ticket>
                                <div class="sim-lineage-hint">{tips_summary}</div>

                                <label class="sim-field">
                                    <span class="sim-field-label">"Subject"</span>
                                    <input
                                        type="text"
                                        class="path-input"
                                        list="sim-subjects"
                                        placeholder="e.g. Add an empty AGENTS.md file"
                                        prop:value=move || new_subject.get()
                                        on:input=move |ev| new_subject.set(event_target_value(&ev))
                                    />
                                    <datalist id="sim-subjects">{subject_options}</datalist>
                                </label>

                                <label class="sim-field">
                                    <span class="sim-field-label">"Custom Parent IDs (optional, comma-separated)"</span>
                                    <input
                                        type="text"
                                        class="path-input"
                                        placeholder="Leave blank to link current tips"
                                        spellcheck="false"
                                        prop:value=move || new_custom_parents.get()
                                        on:input=move |ev| new_custom_parents.set(event_target_value(&ev))
                                    />
                                </label>

                                <label class="sim-field">
                                    <span class="sim-field-label">"Rationale"</span>
                                    <textarea
                                        class="sim-textarea"
                                        rows="4"
                                        placeholder="Why is this change needed?"
                                        prop:value=move || new_rationale.get()
                                        on:input=move |ev| new_rationale.set(event_target_value(&ev))
                                    ></textarea>
                                </label>

                                <label class="sim-field">
                                    <span class="sim-field-label">"Tool (optional)"</span>
                                    <select
                                        class="path-input sim-select"
                                        prop:value=move || new_tool_name.get()
                                        on:change=on_tool_change
                                    >
                                        <option value="">"None (free-form action / no structured tool)"</option>
                                        {move || {
                                            available_tools
                                                .get()
                                                .into_iter()
                                                .map(|tool| {
                                                    let backend_label = match tool.backend {
                                                        ToolBackendKind::Rust => "rust",
                                                        ToolBackendKind::SingleShotWizard => {
                                                            "single-shot wizard"
                                                        }
                                                        ToolBackendKind::MultiShotWizard => {
                                                            "multi-shot wizard"
                                                        }
                                                    };
                                                    let label = format!("{} ({backend_label})", tool.name);
                                                    let val = tool.name;
                                                    view! {
                                                        <option value=val>{label}</option>
                                                    }
                                                })
                                                .collect_view()
                                        }}
                                    </select>
                                    {move || tools_error.get().map(|err| view! {
                                        <div class="inline-error">{format!("Failed to load tools: {err}")}</div>
                                    })}
                                </label>

                                {move || {
                                    let selected = new_tool_name.get();
                                    let tools = available_tools.get();
                                    let desc = tools.into_iter().find(|t| t.name == selected)?;
                                    let params = parse_tool_params(&desc.parameters);
                                    let allowed_via = (!desc.allowed_tools.is_empty()).then(|| {
                                        format!("via {}", desc.allowed_tools.join(", "))
                                    });

                                    Some(view! {
                                        <div class="sim-tool-args-box">
                                            <div class="sim-tool-meta">
                                                <div class="sim-tool-meta-desc">{desc.description}</div>
                                                {allowed_via.map(|via| view! {
                                                    <span class="tool-badge tool-badge-via">{via}</span>
                                                })}
                                            </div>
                                            {if params.is_empty() {
                                                view! {
                                                    <div class="sim-arg-help">"This tool takes no parameters."</div>
                                                }
                                                .into_any()
                                            } else {
                                                params
                                                    .into_iter()
                                                    .map(|field| {
                                                        let type_label = match (&field.kind, field.nullable) {
                                                            (ParamKind::String, true) => "string | null",
                                                            (ParamKind::String, false) => "string",
                                                            (ParamKind::Enum(_), true) => "enum | null",
                                                            (ParamKind::Enum(_), false) => "enum",
                                                            (ParamKind::Integer { .. }, true) => "integer | null",
                                                            (ParamKind::Integer { .. }, false) => "integer",
                                                            (ParamKind::Number, true) => "number | null",
                                                            (ParamKind::Number, false) => "number",
                                                            (ParamKind::Boolean, true) => "boolean | null",
                                                            (ParamKind::Boolean, false) => "boolean",
                                                            (ParamKind::Json, true) => "json | null",
                                                            (ParamKind::Json, false) => "json",
                                                        };
                                                        let read_name = field.name.clone();
                                                        let write_name = field.name.clone();
                                                        let help_text = field.description.clone();
                                                        let is_req = field.required;
                                                        let field_title = field.name.clone();

                                                        let control = match field.kind {
                                                            ParamKind::Boolean => view! {
                                                                <label class="grep-checkbox">
                                                                    <input
                                                                        type="checkbox"
                                                                        prop:checked=move || {
                                                                            new_tool_values.with(|map| {
                                                                                matches!(map.get(&read_name), Some(FieldValue::Bool(true)))
                                                                            })
                                                                        }
                                                                        on:change=move |ev| {
                                                                            let checked = event_target_checked(&ev);
                                                                            new_tool_values.update(|map| {
                                                                                map.insert(write_name.clone(), FieldValue::Bool(checked));
                                                                            });
                                                                        }
                                                                    />
                                                                    <span>{field_title.clone()}</span>
                                                                </label>
                                                            }
                                                            .into_any(),
                                                            ParamKind::Enum(opts) => view! {
                                                                <select
                                                                    class="path-input sim-select"
                                                                    prop:value=move || {
                                                                        new_tool_values.with(|map| match map.get(&read_name) {
                                                                            Some(FieldValue::Text(s)) => s.clone(),
                                                                            _ => String::new(),
                                                                        })
                                                                    }
                                                                    on:change=move |ev| {
                                                                        let val = event_target_value(&ev);
                                                                        new_tool_values.update(|map| {
                                                                            map.insert(write_name.clone(), FieldValue::Text(val));
                                                                        });
                                                                    }
                                                                >
                                                                    {(!is_req).then(|| view! { <option value="">"-- optional --"</option> })}
                                                                    {opts
                                                                        .into_iter()
                                                                        .map(|opt| {
                                                                            let label = opt.clone();
                                                                            view! { <option value=opt>{label}</option> }
                                                                        })
                                                                        .collect_view()}
                                                                </select>
                                                            }
                                                            .into_any(),
                                                            ParamKind::Integer { minimum } => view! {
                                                                <input
                                                                    type="number"
                                                                    step="1"
                                                                    min=minimum.map(|m| m.to_string())
                                                                    class="path-input"
                                                                    prop:value=move || {
                                                                        new_tool_values.with(|map| match map.get(&read_name) {
                                                                            Some(FieldValue::Text(s)) => s.clone(),
                                                                            _ => String::new(),
                                                                        })
                                                                    }
                                                                    on:input=move |ev| {
                                                                        let val = event_target_value(&ev);
                                                                        new_tool_values.update(|map| {
                                                                            map.insert(write_name.clone(), FieldValue::Text(val));
                                                                        });
                                                                    }
                                                                />
                                                            }
                                                            .into_any(),
                                                            ParamKind::Number => view! {
                                                                <input
                                                                    type="number"
                                                                    step="any"
                                                                    class="path-input"
                                                                    prop:value=move || {
                                                                        new_tool_values.with(|map| match map.get(&read_name) {
                                                                            Some(FieldValue::Text(s)) => s.clone(),
                                                                            _ => String::new(),
                                                                        })
                                                                    }
                                                                    on:input=move |ev| {
                                                                        let val = event_target_value(&ev);
                                                                        new_tool_values.update(|map| {
                                                                            map.insert(write_name.clone(), FieldValue::Text(val));
                                                                        });
                                                                    }
                                                                />
                                                            }
                                                            .into_any(),
                                                            ParamKind::Json => view! {
                                                                <textarea
                                                                    class="sim-textarea"
                                                                    rows="3"
                                                                    spellcheck="false"
                                                                    placeholder="{}"
                                                                    prop:value=move || {
                                                                        new_tool_values.with(|map| match map.get(&read_name) {
                                                                            Some(FieldValue::Text(s)) => s.clone(),
                                                                            _ => String::new(),
                                                                        })
                                                                    }
                                                                    on:input=move |ev| {
                                                                        let val = event_target_value(&ev);
                                                                        new_tool_values.update(|map| {
                                                                            map.insert(write_name.clone(), FieldValue::Text(val));
                                                                        });
                                                                    }
                                                                ></textarea>
                                                            }
                                                            .into_any(),
                                                            ParamKind::String => view! {
                                                                <input
                                                                    type="text"
                                                                    class="path-input"
                                                                    spellcheck="false"
                                                                    prop:value=move || {
                                                                        new_tool_values.with(|map| match map.get(&read_name) {
                                                                            Some(FieldValue::Text(s)) => s.clone(),
                                                                            _ => String::new(),
                                                                        })
                                                                    }
                                                                    on:input=move |ev| {
                                                                        let val = event_target_value(&ev);
                                                                        new_tool_values.update(|map| {
                                                                            map.insert(write_name.clone(), FieldValue::Text(val));
                                                                        });
                                                                    }
                                                                />
                                                            }
                                                            .into_any(),
                                                        };

                                                        view! {
                                                            <div class="sim-field">
                                                                <div class="sim-arg-header">
                                                                    <span class="sim-field-label">{field.name}</span>
                                                                    <span class="sim-arg-type">{type_label}</span>
                                                                    {is_req.then(|| view! {
                                                                        <span class="sim-arg-required">"required"</span>
                                                                    })}
                                                                </div>
                                                                {control}
                                                                {help_text.map(|desc| view! {
                                                                    <div class="sim-arg-help">{desc}</div>
                                                                })}
                                                            </div>
                                                        }
                                                    })
                                                    .collect_view()
                                                    .into_any()
                                            }}
                                        </div>
                                    })
                                }}

                                <label class="sim-field">
                                    <span class="sim-field-label">"Predicted Outcome"</span>
                                    <textarea
                                        class="sim-textarea"
                                        rows="4"
                                        placeholder="Which checks, files, or failure modes do you expect to change?"
                                        prop:value=move || new_predicted_outcome.get()
                                        on:input=move |ev| new_predicted_outcome.set(event_target_value(&ev))
                                    ></textarea>
                                </label>

                                {move || new_form_error.get().map(|err| view! {
                                    <div class="inline-error">{err}</div>
                                })}

                                <div class="sim-form-actions">
                                    <button
                                        type="submit"
                                        class="nav-btn primary-btn"
                                        disabled=move || new_submitting.get()
                                    >
                                        {move || if new_submitting.get() { "Creating…" } else { "Create Open Ticket" }}
                                    </button>
                                </div>
                            </form>
                        }
                        .into_any()
                    }

                    SimPaneMode::Ticket(ticket) => {
                        let status_cls = status_badge_class(ticket.status);
                        let status_text = status_label(ticket.status);
                        let actor_label = actor_name(ticket.actor);
                        let raw_file_path = ticket.file_path.clone();
                        let ticket_id_exec = ticket.id.clone();
                        let ticket_id_verify = ticket.id.clone();
                        let ticket_id_revert = ticket.id.clone();

                        let parent_chips = ticket
                            .parents
                            .iter()
                            .cloned()
                            .map(|parent_id| {
                                let target = parent_id.clone();
                                view! {
                                    <button
                                        type="button"
                                        class="dag-chip"
                                        on:click=move |_| open_ticket(target.clone())
                                    >
                                        {parent_id}
                                    </button>
                                }
                            })
                            .collect_view();

                        let child_chips = ticket
                            .children
                            .iter()
                            .cloned()
                            .map(|child_id| {
                                let target = child_id.clone();
                                view! {
                                    <button
                                        type="button"
                                        class="dag-chip"
                                        on:click=move |_| open_ticket(target.clone())
                                    >
                                        {child_id}
                                    </button>
                                }
                            })
                            .collect_view();

                        let has_parents = !ticket.parents.is_empty();
                        let has_children = !ticket.children.is_empty();
                        let status = ticket.status;
                        let executed_at = ticket.executed_at.clone();
                        let executed_by = ticket.executed_by.map(actor_name);
                        let revert_requested_at = ticket.revert_requested_at.clone();
                        let verified_by = ticket.verified_by.map(actor_name);
                        let reverted_by = ticket.reverted_by.map(actor_name);
                        let closed_at = ticket.closed_at.clone();
                        let closed_by = match status {
                            SimStatus::Kept => verified_by,
                            SimStatus::Reverted => reverted_by,
                            _ => None,
                        };
                        let model = ticket.model.clone();
                        let tool_call = ticket.tool_call.clone();
                        let execution_summary = ticket.execution_summary.clone();
                        let observed = ticket.observed_outcome.clone();
                        let failure_hypothesis = ticket.failure_hypothesis.clone();
                        let revert_summary = ticket.revert_summary.clone();
                        let woot_prompt = woot_handoff_hint(status);

                        let run_transition = move |action: SimAction| {
                            if fields.submitting.get_untracked() {
                                return;
                            }
                            let root = sim_root.get_untracked();
                            let req_id = ticket_req_id.get_untracked() + 1;
                            ticket_req_id.set(req_id);
                            fields.error.set(None);
                            fields.submitting.set(true);

                            spawn_local(async move {
                                let result = api::invoke_sim(action).await;
                                let _ = fields.submitting.try_set(false);
                                if ticket_req_id.try_get_untracked() != Some(req_id) {
                                    return;
                                }

                                match result {
                                    Ok(
                                        SimOutput::MarkExecuted(updated)
                                        | SimOutput::Keep(updated)
                                        | SimOutput::RequestRevert(updated)
                                        | SimOutput::MarkReverted(updated),
                                    ) => {
                                        fields.reset();
                                        let _ = exec_poll_gen.try_update(|g| *g += 1);
                                        let _ = exec_status.try_set(SimExecutionStatus::Idle);
                                        let should_poll = ticket_is_event_loop_active(&updated);
                                        let updated_id = updated.id.clone();
                                        let _ = pane_mode
                                            .try_set(SimPaneMode::Ticket(Box::new(updated)));
                                        load_list(root.clone());
                                        if should_poll {
                                            poll_execution(root, updated_id, 6);
                                        }
                                    }
                                    Ok(_) => {
                                        let _ = fields
                                            .error
                                            .try_set(Some("unexpected SIM response".to_owned()));
                                    }
                                    Err(message) => {
                                        let _ = fields.error.try_set(Some(message));
                                    }
                                }
                            });
                        };

                        let on_exec_submit = move |ev: leptos::ev::SubmitEvent| {
                            ev.prevent_default();
                            run_transition(SimAction::MarkExecuted(SimMarkExecutedArgs {
                                root: sim_root.get_untracked(),
                                id: ticket_id_exec.clone(),
                                execution_summary: fields.exec_summary.get_untracked(),
                            }));
                        };

                        let on_verify_submit = move |ev: leptos::ev::SubmitEvent| {
                            ev.prevent_default();
                            let root = sim_root.get_untracked();
                            let id = ticket_id_verify.clone();
                            let observed_outcome = fields.verify_observed.get_untracked();
                            match fields.verify_decision.get_untracked() {
                                VerifyDecision::Keep => {
                                    run_transition(SimAction::Keep(SimKeepArgs {
                                        root,
                                        id,
                                        observed_outcome,
                                    }));
                                }
                                VerifyDecision::RequestRevert => {
                                    run_transition(SimAction::RequestRevert(
                                        SimRequestRevertArgs {
                                            root,
                                            id,
                                            observed_outcome,
                                            failure_hypothesis: fields
                                                .verify_hypothesis
                                                .get_untracked(),
                                        },
                                    ));
                                }
                            }
                        };

                        let on_revert_submit = move |ev: leptos::ev::SubmitEvent| {
                            ev.prevent_default();
                            run_transition(SimAction::MarkReverted(SimMarkRevertedArgs {
                                root: sim_root.get_untracked(),
                                id: ticket_id_revert.clone(),
                                revert_summary: fields.revert_summary.get_untracked(),
                            }));
                        };

                        view! {
                            <div class="reader-header">
                                <div class="file-path" title=ticket.file_path.clone()>
                                    {ticket.id}
                                </div>
                                <div class="file-badges">
                                    <span class=status_cls>{status_text}</span>
                                    <span class="badge">{actor_label}</span>
                                    {model.map(|m| view! { <span class="badge">{m}</span> })}
                                    {ticket.is_tip.then(|| view! { <span class="tip-badge">"tip"</span> })}
                                    <button
                                        type="button"
                                        class="nav-btn pager-btn"
                                        on:click=move |_| on_open_raw_file.run(raw_file_path.clone())
                                    >
                                        "Open .md"
                                    </button>
                                </div>
                            </div>

                            <div class="dag-strip">
                                <div class="dag-group">
                                    <span class="dag-label">"Created:"</span>
                                    <span class="dag-value">{format!("{} ({actor_label})", ticket.created_at)}</span>
                                    {executed_at.map(|ts| {
                                        let by = executed_by.unwrap_or("unknown");
                                        view! {
                                            <>
                                                <span class="dag-label">"Executed:"</span>
                                                <span class="dag-value">{format!("{ts} ({by})")}</span>
                                            </>
                                        }
                                    })}
                                    {revert_requested_at.map(|ts| {
                                        let by = verified_by.unwrap_or("unknown");
                                        view! {
                                            <>
                                                <span class="dag-label">"Revert Req:"</span>
                                                <span class="dag-value">{format!("{ts} ({by})")}</span>
                                            </>
                                        }
                                    })}
                                    {closed_at.map(|ts| {
                                        let text = match closed_by {
                                            Some(by) => format!("{ts} ({by})"),
                                            None => ts,
                                        };
                                        view! {
                                            <>
                                                <span class="dag-label">"Closed:"</span>
                                                <span class="dag-value">{text}</span>
                                            </>
                                        }
                                    })}
                                </div>

                                <div class="dag-group">
                                    <span class="dag-label">"Parents:"</span>
                                    {if has_parents {
                                        parent_chips.into_any()
                                    } else {
                                        view! { <span class="dag-empty">"root (none)"</span> }.into_any()
                                    }}
                                </div>

                                <div class="dag-group">
                                    <span class="dag-label">"Children:"</span>
                                    {if has_children {
                                        child_chips.into_any()
                                    } else {
                                        view! { <span class="dag-empty">"tip (none)"</span> }.into_any()
                                    }}
                                </div>
                            </div>

                            <div class="sim-detail">
                                {woot_prompt.map(|hint| view! {
                                    <div class="woot-banner">{hint}</div>
                                })}

                                {move || {
                                    if matches!(status, SimStatus::Kept | SimStatus::Reverted) {
                                        return None;
                                    }
                                    match exec_status.get() {
                                        SimExecutionStatus::Running { phase, label } => {
                                            let msg = match phase {
                                                SimWorkPhase::ExecutingTool => {
                                                    format!("Executing tool: {label}…")
                                                }
                                                SimWorkPhase::Reviewing => {
                                                    format!("Reviewing: {label}…")
                                                }
                                                SimWorkPhase::Reverting => {
                                                    format!("Reverting: {label}…")
                                                }
                                            };
                                            Some(
                                                view! {
                                                    <div class="woot-banner">{msg}</div>
                                                }
                                                .into_any(),
                                            )
                                        }
                                        SimExecutionStatus::Failed {
                                            phase,
                                            label,
                                            error,
                                        } => {
                                            let msg = match phase {
                                                SimWorkPhase::ExecutingTool => {
                                                    format!("Tool execution failed ({label}): {error}")
                                                }
                                                SimWorkPhase::Reviewing => {
                                                    format!("Review failed ({label}): {error}")
                                                }
                                                SimWorkPhase::Reverting => {
                                                    format!("Revert failed ({label}): {error}")
                                                }
                                            };
                                            Some(
                                                view! {
                                                    <div class="inline-error">{msg}</div>
                                                }
                                                .into_any(),
                                            )
                                        }
                                        SimExecutionStatus::Idle
                                        | SimExecutionStatus::Completed { .. } => None,
                                    }
                                }}

                                <section class="sim-section">
                                    <h3 class="sim-section-title">"Subject"</h3>
                                    <div class="sim-cause-value">{ticket.subject}</div>
                                </section>

                                <section class="sim-section">
                                    <h3 class="sim-section-title">"Rationale"</h3>
                                    <pre class="sim-prose">{ticket.rationale}</pre>
                                </section>

                                {tool_call.map(|tc| {
                                    let body = serde_json::to_string_pretty(&tc).unwrap_or(tc.tool);
                                    view! {
                                        <section class="sim-section">
                                            <h3 class="sim-section-title">"Tool Call"</h3>
                                            <pre class="sim-prose">{body}</pre>
                                        </section>
                                    }
                                })}

                                <section class="sim-section">
                                    <h3 class="sim-section-title">"Predicted Outcome"</h3>
                                    <pre class="sim-prose">{ticket.predicted_outcome}</pre>
                                </section>

                                {execution_summary.map(|summary| view! {
                                    <section class="sim-section">
                                        <h3 class="sim-section-title">"Execution Summary"</h3>
                                        <pre class="sim-prose">{summary}</pre>
                                    </section>
                                })}

                                {observed.map(|obs| view! {
                                    <section class="sim-section">
                                        <h3 class="sim-section-title">"Observed Outcome"</h3>
                                        <pre class="sim-prose">{obs}</pre>
                                    </section>
                                })}

                                {failure_hypothesis.map(|hypothesis| view! {
                                    <section class="sim-section">
                                        <h3 class="sim-section-title">"Failure Hypothesis"</h3>
                                        <pre class="sim-prose">{hypothesis}</pre>
                                    </section>
                                })}

                                {revert_summary.map(|summary| view! {
                                    <section class="sim-section">
                                        <h3 class="sim-section-title">"Revert Summary"</h3>
                                        <pre class="sim-prose">{summary}</pre>
                                    </section>
                                })}

                                {match status {
                                    SimStatus::Open => view! {
                                        <section class="sim-section">
                                            <h3 class="sim-section-title">"Tool Wizard · Mark Executed"</h3>
                                            <form class="sim-form" on:submit=on_exec_submit>
                                                <textarea
                                                    class="sim-textarea"
                                                    rows="4"
                                                    placeholder="Summarize what the tool or wizard executed…"
                                                    prop:value=move || fields.exec_summary.get()
                                                    on:input=move |ev| {
                                                        fields.exec_summary.set(event_target_value(&ev));
                                                    }
                                                ></textarea>
                                                {move || fields.error.get().map(|err| view! {
                                                    <div class="inline-error">{err}</div>
                                                })}
                                                <div class="sim-form-actions">
                                                    <button
                                                        type="submit"
                                                        class="nav-btn primary-btn"
                                                        disabled=move || fields.submitting.get()
                                                    >
                                                        {move || {
                                                            if fields.submitting.get() {
                                                                "Submitting…"
                                                            } else {
                                                                "Mark Executed"
                                                            }
                                                        }}
                                                    </button>
                                                </div>
                                            </form>
                                        </section>
                                    }
                                    .into_any(),
                                    SimStatus::AwaitingVerification => view! {
                                        <section class="sim-section">
                                            <h3 class="sim-section-title">"Verifier · Inspect Outcome"</h3>
                                            <form class="sim-form" on:submit=on_verify_submit>
                                                <div class="verdict-row">
                                                    <span class="sim-field-label">"Decision"</span>
                                                    <div class="status-pills">
                                                        {[
                                                            (VerifyDecision::Keep, "Keep"),
                                                            (VerifyDecision::RequestRevert, "Request Revert"),
                                                        ]
                                                        .into_iter()
                                                        .map(|(decision, label)| {
                                                            view! {
                                                                <button
                                                                    type="button"
                                                                    class=move || {
                                                                        if fields.verify_decision.get() == decision {
                                                                            "pill-btn active"
                                                                        } else {
                                                                            "pill-btn"
                                                                        }
                                                                    }
                                                                    on:click=move |_| fields.verify_decision.set(decision)
                                                                >
                                                                    {label}
                                                                </button>
                                                            }
                                                        })
                                                        .collect_view()}
                                                    </div>
                                                </div>

                                                <textarea
                                                    class="sim-textarea"
                                                    rows="4"
                                                    placeholder="Record what actually happened after execution…"
                                                    prop:value=move || fields.verify_observed.get()
                                                    on:input=move |ev| {
                                                        fields.verify_observed.set(event_target_value(&ev));
                                                    }
                                                ></textarea>

                                                {move || (fields.verify_decision.get() == VerifyDecision::RequestRevert).then(|| view! {
                                                    <label class="sim-field">
                                                        <span class="sim-field-label">"Failure Hypothesis"</span>
                                                        <textarea
                                                            class="sim-textarea"
                                                            rows="3"
                                                            placeholder="Why did the execution fail its prediction or require reverting?"
                                                            prop:value=move || fields.verify_hypothesis.get()
                                                            on:input=move |ev| {
                                                                fields.verify_hypothesis.set(event_target_value(&ev));
                                                            }
                                                        ></textarea>
                                                    </label>
                                                })}

                                                {move || fields.error.get().map(|err| view! {
                                                    <div class="inline-error">{err}</div>
                                                })}

                                                <div class="sim-form-actions">
                                                    <button
                                                        type="submit"
                                                        class="nav-btn primary-btn"
                                                        disabled=move || fields.submitting.get()
                                                    >
                                                        {move || {
                                                            if fields.submitting.get() {
                                                                "Submitting…"
                                                            } else if fields.verify_decision.get() == VerifyDecision::Keep {
                                                                "Approve & Keep"
                                                            } else {
                                                                "Request Revert"
                                                            }
                                                        }}
                                                    </button>
                                                </div>
                                            </form>
                                        </section>
                                    }
                                    .into_any(),
                                    SimStatus::RevertRequested => view! {
                                        <section class="sim-section">
                                            <h3 class="sim-section-title">"Tool Wizard · Confirm Revert"</h3>
                                            <form class="sim-form" on:submit=on_revert_submit>
                                                <textarea
                                                    class="sim-textarea"
                                                    rows="3"
                                                    placeholder="Describe how the change was reverted…"
                                                    prop:value=move || fields.revert_summary.get()
                                                    on:input=move |ev| {
                                                        fields.revert_summary.set(event_target_value(&ev));
                                                    }
                                                ></textarea>
                                                {move || fields.error.get().map(|err| view! {
                                                    <div class="inline-error">{err}</div>
                                                })}
                                                <div class="sim-form-actions">
                                                    <button
                                                        type="submit"
                                                        class="nav-btn primary-btn"
                                                        disabled=move || fields.submitting.get()
                                                    >
                                                        {move || {
                                                            if fields.submitting.get() {
                                                                "Submitting…"
                                                            } else {
                                                                "Confirm Reverted"
                                                            }
                                                        }}
                                                    </button>
                                                </div>
                                            </form>
                                        </section>
                                    }
                                    .into_any(),
                                    SimStatus::Kept | SimStatus::Reverted => ().into_any(),
                                }}
                            </div>
                        }
                        .into_any()
                    }
                }}
            </section>
        </main>
    }
}

fn actor_name(actor: Actor) -> &'static str {
    match actor {
        Actor::Human => "human",
        Actor::Agent => "agent",
    }
}

fn woot_handoff_hint(status: SimStatus) -> Option<&'static str> {
    match status {
        SimStatus::Open => {
            Some("Baton: Tool Wizard — execute the planned edit and record an Execution Summary.")
        }
        SimStatus::AwaitingVerification => {
            Some("Baton: Verifier — check observed outcome against Predicted Outcome.")
        }
        SimStatus::RevertRequested => {
            Some("Baton: Tool Wizard — revert the change and confirm revert completion.")
        }
        SimStatus::Kept | SimStatus::Reverted => None,
    }
}

fn status_badge_class(status: SimStatus) -> &'static str {
    match status {
        SimStatus::Open => "status-badge status-open",
        SimStatus::AwaitingVerification => "status-badge status-verify",
        SimStatus::RevertRequested => "status-badge status-revert-req",
        SimStatus::Kept => "status-badge status-kept",
        SimStatus::Reverted => "status-badge status-reverted",
    }
}

fn status_label(status: SimStatus) -> &'static str {
    match status {
        SimStatus::Open => "open",
        SimStatus::AwaitingVerification => "verify",
        SimStatus::RevertRequested => "revert req",
        SimStatus::Kept => "kept",
        SimStatus::Reverted => "reverted",
    }
}
