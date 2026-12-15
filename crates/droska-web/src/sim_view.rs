use droska_protocol::{
    Actor, SimGetArgs, SimKeepArgs, SimListArgs, SimListOutput, SimMarkExecutedArgs,
    SimMarkRevertedArgs, SimOpenArgs, SimRequestRevertArgs, SimStatus, SimTicket, ToolCall,
    ToolOutput,
};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;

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
        self.exec_summary.set(String::new());
        self.verify_decision.set(VerifyDecision::Keep);
        self.verify_observed.set(String::new());
        self.verify_hypothesis.set(String::new());
        self.revert_summary.set(String::new());
        self.error.set(None);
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
    Ticket(SimTicket),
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
    let root_cause_filter = RwSignal::new(None::<String>);
    let query_input = RwSignal::new(String::new());

    let list_state = RwSignal::new(SimListState::Loading);
    let list_req_id = RwSignal::new(0u64);

    let pane_mode = RwSignal::new(SimPaneMode::Empty);
    let ticket_req_id = RwSignal::new(0u64);

    let new_root_cause = RwSignal::new(String::new());
    let new_planned_edit = RwSignal::new(String::new());
    let new_predicted_outcome = RwSignal::new(String::new());
    let new_custom_parents = RwSignal::new(String::new());
    let new_form_error = RwSignal::new(None::<String>);
    let new_submitting = RwSignal::new(false);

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
        let root_cause = root_cause_filter
            .get_untracked()
            .filter(|s| !s.trim().is_empty());
        let query = {
            let q = query_input.get_untracked();
            let q = q.trim().to_owned();
            (!q.is_empty()).then_some(q)
        };

        spawn_local(async move {
            let result = api::invoke_tool(ToolCall::SimList(SimListArgs {
                root: trimmed,
                status,
                root_cause,
                actor: None,
                query,
            }))
            .await;

            if list_req_id.get_untracked() != req_id {
                return;
            }

            match result {
                Ok(ToolOutput::SimList(output)) => {
                    sim_root_input.set(output.root.clone());
                    list_state.set(SimListState::Loaded(output));
                }
                Ok(_) => list_state.set(SimListState::Error("unexpected tool response".to_owned())),
                Err(message) => list_state.set(SimListState::Error(message)),
            }
        });
    };

    let open_ticket = move |id: String| {
        let root = sim_root.get_untracked();
        if root.trim().is_empty() {
            return;
        }

        let req_id = ticket_req_id.get_untracked() + 1;
        ticket_req_id.set(req_id);
        fields.reset();
        pane_mode.set(SimPaneMode::LoadingTicket(id.clone()));

        spawn_local(async move {
            let result = api::invoke_tool(ToolCall::SimGet(SimGetArgs { root, id })).await;

            if ticket_req_id.get_untracked() != req_id {
                return;
            }

            match result {
                Ok(ToolOutput::SimGet(ticket)) => pane_mode.set(SimPaneMode::Ticket(ticket)),
                Ok(_) => {
                    pane_mode.set(SimPaneMode::TicketError(
                        "unexpected tool response".to_owned(),
                    ));
                }
                Err(message) => pane_mode.set(SimPaneMode::TicketError(message)),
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
            pane_mode.set(SimPaneMode::Empty);
            sim_root.set(dir);
        }
    };

    let on_start_new_ticket = move |_| {
        new_form_error.set(None);
        pane_mode.set(SimPaneMode::NewTicket);
    };

    let on_create_ticket = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        if new_submitting.get_untracked() {
            return;
        }

        let root = sim_root.get_untracked();
        let root_cause = new_root_cause.get_untracked();
        let planned_edit = new_planned_edit.get_untracked();
        let predicted_outcome = new_predicted_outcome.get_untracked();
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
            let result = api::invoke_tool(ToolCall::SimOpen(SimOpenArgs {
                root: root.clone(),
                root_cause,
                planned_edit,
                predicted_outcome,
                parents,
                model: None,
            }))
            .await;

            new_submitting.set(false);

            match result {
                Ok(ToolOutput::SimOpen(ticket)) => {
                    new_root_cause.set(String::new());
                    new_planned_edit.set(String::new());
                    new_predicted_outcome.set(String::new());
                    new_custom_parents.set(String::new());
                    pane_mode.set(SimPaneMode::Ticket(ticket));
                    load_list(root);
                }
                Ok(_) => new_form_error.set(Some("unexpected tool response".to_owned())),
                Err(message) => new_form_error.set(Some(message)),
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
                        SimListState::Loaded(out) if !out.root_causes.is_empty() => {
                            let chips = out
                                .root_causes
                                .into_iter()
                                .map(|item| {
                                    let cause = item.root_cause;
                                    let cause_cmp = cause.clone();
                                    let cause_click = cause.clone();
                                    let label = format!("{cause} ({})", item.count);
                                    view! {
                                        <button
                                            type="button"
                                            class=move || {
                                                if root_cause_filter.get().as_deref() == Some(cause_cmp.as_str()) {
                                                    "cause-chip active"
                                                } else {
                                                    "cause-chip"
                                                }
                                            }
                                            title=cause.clone()
                                            on:click=move |_| {
                                                let next = if root_cause_filter.get_untracked().as_deref()
                                                    == Some(cause_click.as_str())
                                                {
                                                    None
                                                } else {
                                                    Some(cause_click.clone())
                                                };
                                                root_cause_filter.set(next);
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
                                        let root_cause_title = ticket.root_cause.clone();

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
                                                    <span class="ticket-cause" title=root_cause_title>
                                                        {ticket.root_cause}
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
                        let cause_options = match list_state.get() {
                            SimListState::Loaded(out) => out
                                .root_causes
                                .into_iter()
                                .map(|c| view! { <option value=c.root_cause /> })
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
                                        on:click=move |_| pane_mode.set(SimPaneMode::Empty)
                                    >
                                        "Cancel"
                                    </button>
                                </div>
                            </div>

                            <form class="sim-detail sim-form" on:submit=on_create_ticket>
                                <div class="sim-lineage-hint">{tips_summary}</div>

                                <label class="sim-field">
                                    <span class="sim-field-label">"Root Cause"</span>
                                    <input
                                        type="text"
                                        class="path-input"
                                        list="sim-root-causes"
                                        placeholder="e.g. truncate_off_by_one"
                                        prop:value=move || new_root_cause.get()
                                        on:input=move |ev| new_root_cause.set(event_target_value(&ev))
                                    />
                                    <datalist id="sim-root-causes">{cause_options}</datalist>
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
                                    <span class="sim-field-label">"Planned Edit & Rationale"</span>
                                    <textarea
                                        class="sim-textarea"
                                        rows="5"
                                        placeholder="What change do you plan to make, and why?"
                                        prop:value=move || new_planned_edit.get()
                                        on:input=move |ev| new_planned_edit.set(event_target_value(&ev))
                                    ></textarea>
                                </label>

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
                        let execution_summary = ticket.execution_summary.clone();
                        let observed = ticket.observed_outcome.clone();
                        let failure_hypothesis = ticket.failure_hypothesis.clone();
                        let revert_summary = ticket.revert_summary.clone();
                        let woot_prompt = woot_handoff_hint(status);

                        let run_transition = move |call: ToolCall| {
                            if fields.submitting.get_untracked() {
                                return;
                            }
                            let root = sim_root.get_untracked();
                            fields.error.set(None);
                            fields.submitting.set(true);

                            spawn_local(async move {
                                let result = api::invoke_tool(call).await;
                                fields.submitting.set(false);

                                match result {
                                    Ok(
                                        ToolOutput::SimMarkExecuted(updated)
                                        | ToolOutput::SimKeep(updated)
                                        | ToolOutput::SimRequestRevert(updated)
                                        | ToolOutput::SimMarkReverted(updated),
                                    ) => {
                                        fields.reset();
                                        pane_mode.set(SimPaneMode::Ticket(updated));
                                        load_list(root);
                                    }
                                    Ok(_) => fields
                                        .error
                                        .set(Some("unexpected tool response".to_owned())),
                                    Err(message) => fields.error.set(Some(message)),
                                }
                            });
                        };

                        let on_exec_submit = move |ev: leptos::ev::SubmitEvent| {
                            ev.prevent_default();
                            run_transition(ToolCall::SimMarkExecuted(SimMarkExecutedArgs {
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
                                    run_transition(ToolCall::SimKeep(SimKeepArgs {
                                        root,
                                        id,
                                        observed_outcome,
                                    }));
                                }
                                VerifyDecision::RequestRevert => {
                                    run_transition(ToolCall::SimRequestRevert(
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
                            run_transition(ToolCall::SimMarkReverted(SimMarkRevertedArgs {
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

                                <section class="sim-section">
                                    <h3 class="sim-section-title">"Root Cause"</h3>
                                    <div class="sim-cause-value">{ticket.root_cause}</div>
                                </section>

                                <section class="sim-section">
                                    <h3 class="sim-section-title">"Planned Edit & Rationale"</h3>
                                    <pre class="sim-prose">{ticket.planned_edit}</pre>
                                </section>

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
