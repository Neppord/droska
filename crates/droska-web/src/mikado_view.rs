use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Duration;

use droska_protocol::{
    MikadoAction, MikadoAddPrerequisitesArgs, MikadoCreateGoalArgs, MikadoExecutionStatus,
    MikadoGetArgs, MikadoGoalGraph, MikadoListArgs, MikadoListOutput, MikadoLoopState, MikadoNode,
    MikadoNodeStatus, MikadoOutput, MikadoPrerequisiteSpec, MikadoSelectNodeArgs,
    MikadoStartExperimentArgs, MikadoWorkPhase, Role, SimAction, SimExecutionStatus, SimGetArgs,
    SimOutput, SimTicket, SimToolCall, SimWorkPhase, ToolBackendKind, ToolDescriptor,
};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;
use crate::tool_form::{
    FieldValue, ParamField, ParamKind, build_args_json, initial_values, parse_tool_params,
};

#[derive(Clone, Copy)]
struct PrereqRow {
    id: u64,
    title: RwSignal<String>,
    description: RwSignal<String>,
    acceptance_criteria: RwSignal<String>,
}

#[derive(Clone)]
enum MikadoListState {
    Loading,
    Loaded(MikadoListOutput),
    Error(String),
}

#[derive(Clone)]
enum MikadoPaneMode {
    Empty,
    NewGoal,
    LoadingGoal(String),
    Goal(Box<MikadoGoalGraph>),
    Error(String),
}

pub fn flatten_goal_tree(nodes: &[MikadoNode]) -> Vec<(usize, &MikadoNode)> {
    let by_id: HashMap<&str, &MikadoNode> = nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let Some(root) = nodes.iter().find(|n| n.parent_id.is_none()) else {
        return Vec::new();
    };

    fn visit<'a>(
        node: &'a MikadoNode,
        depth: usize,
        by_id: &HashMap<&str, &'a MikadoNode>,
        visited: &mut HashSet<&'a str>,
        out: &mut Vec<(usize, &'a MikadoNode)>,
    ) {
        if !visited.insert(node.id.as_str()) {
            return;
        }
        out.push((depth, node));
        for child_id in &node.children {
            if let Some(child) = by_id.get(child_id.as_str()) {
                visit(child, depth + 1, by_id, visited, out);
            }
        }
    }

    let mut out = Vec::with_capacity(nodes.len());
    let mut visited = HashSet::with_capacity(nodes.len());
    visit(root, 0, &by_id, &mut visited, &mut out);
    for node in nodes {
        if !visited.contains(node.id.as_str()) {
            visit(node, 0, &by_id, &mut visited, &mut out);
        }
    }
    out
}

fn node_status_label(status: MikadoNodeStatus) -> &'static str {
    match status {
        MikadoNodeStatus::Pending => "pending",
        MikadoNodeStatus::Active => "active",
        MikadoNodeStatus::Experimenting => "exp",
        MikadoNodeStatus::NeedsPrerequisites => "prereqs",
        MikadoNodeStatus::Done => "done",
    }
}

fn node_status_badge_class(status: MikadoNodeStatus) -> &'static str {
    match status {
        MikadoNodeStatus::Pending => "status-badge mikado-badge-pending",
        MikadoNodeStatus::Active => "status-badge status-open",
        MikadoNodeStatus::Experimenting => "status-badge status-verify",
        MikadoNodeStatus::NeedsPrerequisites => "status-badge status-reverted",
        MikadoNodeStatus::Done => "status-badge status-kept",
    }
}

fn loop_state_badge(state: &MikadoLoopState) -> (&'static str, &'static str) {
    match state {
        MikadoLoopState::Idle => ("idle", "status-badge mikado-badge-pending"),
        MikadoLoopState::Planning { .. } => ("planning", "status-badge status-open"),
        MikadoLoopState::Experimenting { .. } => ("experimenting", "status-badge status-verify"),
        MikadoLoopState::DiscoveringPrerequisites { .. } => {
            ("prereqs", "status-badge status-reverted")
        }
        MikadoLoopState::Completed { .. } => ("completed", "status-badge status-kept"),
    }
}

fn focus_node_for_state(state: &MikadoLoopState, goal_id: &str) -> String {
    match state {
        MikadoLoopState::Planning { node_id, .. }
        | MikadoLoopState::Experimenting { node_id, .. }
        | MikadoLoopState::DiscoveringPrerequisites { node_id, .. } => node_id.clone(),
        MikadoLoopState::Idle | MikadoLoopState::Completed { .. } => goal_id.to_owned(),
    }
}

fn work_phase_label(phase: SimWorkPhase) -> &'static str {
    match phase {
        SimWorkPhase::ExecutingTool => "Executing tool",
        SimWorkPhase::Reviewing => "Reviewing",
        SimWorkPhase::Reverting => "Reverting",
    }
}

#[derive(Clone, Copy)]
struct PollCtx {
    poll_gen: RwSignal<u64>,
    exec_status: RwSignal<SimExecutionStatus>,
    mikado_exec_status: RwSignal<MikadoExecutionStatus>,
    pane_mode: RwSignal<MikadoPaneMode>,
    selected_node_id: RwSignal<Option<String>>,
    exp_subject: RwSignal<String>,
    exp_rationale: RwSignal<String>,
    exp_predicted: RwSignal<String>,
    failed_ticket: RwSignal<Option<SimTicket>>,
    list_state: RwSignal<MikadoListState>,
}

fn prefill_experiment_for_node(node: &MikadoNode, ctx: PollCtx) {
    ctx.exp_subject.set(node.title.clone());
    ctx.exp_rationale.set(node.description.clone());
    ctx.exp_predicted.set(node.acceptance_criteria.clone());
}

fn spawn_failed_ticket_fetch(root: String, ticket_id: String, failed_ticket: RwSignal<Option<SimTicket>>) {
    spawn_local(async move {
        if let Ok(SimOutput::Get(ticket)) = api::invoke_sim(SimAction::Get(SimGetArgs {
            root,
            id: ticket_id,
        }))
        .await
        {
            let _ = failed_ticket.try_set(Some(ticket));
        }
    });
}

fn refresh_goal_list(root: String, list_state: RwSignal<MikadoListState>) {
    spawn_local(async move {
        if let Ok(MikadoOutput::List(out)) =
            api::invoke_mikado(MikadoAction::List(MikadoListArgs { root })).await
        {
            let _ = list_state.try_set(MikadoListState::Loaded(out));
        }
    });
}

fn apply_polled_transition(gen_val: u64, root: String, graph: MikadoGoalGraph, ctx: PollCtx) {
    let _ = ctx.mikado_exec_status.try_set(MikadoExecutionStatus::Idle);
    let _ = ctx.exec_status.try_set(SimExecutionStatus::Idle);
    let _ = ctx.failed_ticket.try_set(None);

    match &graph.loop_state {
        MikadoLoopState::Planning { goal_id, node_id } => {
            let g_id = goal_id.clone();
            let n_id = node_id.clone();
            if let Some(node) = graph.nodes.iter().find(|n| &n.id == node_id) {
                prefill_experiment_for_node(node, ctx);
            }
            let _ = ctx.selected_node_id.try_set(Some(n_id.clone()));
            let _ = ctx.pane_mode.try_set(MikadoPaneMode::Goal(Box::new(graph)));
            refresh_goal_list(root.clone(), ctx.list_state);
            spawn_planning_poll_step(gen_val, root, g_id, n_id, 3, ctx);
        }
        MikadoLoopState::Experimenting {
            goal_id,
            node_id,
            sim_ticket_id,
        } => {
            let g_id = goal_id.clone();
            let s_id = sim_ticket_id.clone();
            let _ = ctx.selected_node_id.try_set(Some(node_id.clone()));
            let _ = ctx.pane_mode.try_set(MikadoPaneMode::Goal(Box::new(graph)));
            refresh_goal_list(root.clone(), ctx.list_state);
            spawn_experiment_poll_step(gen_val, root, g_id, s_id, ctx);
        }
        MikadoLoopState::DiscoveringPrerequisites {
            goal_id,
            node_id,
            failed_sim_ticket_id,
        } => {
            let g_id = goal_id.clone();
            let n_id = node_id.clone();
            let f_id = failed_sim_ticket_id.clone();
            let _ = ctx.selected_node_id.try_set(Some(n_id.clone()));
            spawn_failed_ticket_fetch(root.clone(), f_id.clone(), ctx.failed_ticket);
            let _ = ctx.pane_mode.try_set(MikadoPaneMode::Goal(Box::new(graph)));
            refresh_goal_list(root.clone(), ctx.list_state);
            spawn_discovery_poll_step(gen_val, root, g_id, n_id, f_id, 3, ctx);
        }
        MikadoLoopState::Completed { goal_id } => {
            let _ = ctx.selected_node_id.try_set(Some(goal_id.clone()));
            let _ = ctx.pane_mode.try_set(MikadoPaneMode::Goal(Box::new(graph)));
            refresh_goal_list(root, ctx.list_state);
        }
        MikadoLoopState::Idle => {}
    }
}

fn spawn_experiment_poll_step(
    gen_val: u64,
    root: String,
    goal_id: String,
    sim_ticket_id: String,
    ctx: PollCtx,
) {
    spawn_local(async move {
        if ctx.poll_gen.try_get_untracked() != Some(gen_val) {
            return;
        }
        if let Ok(status) = api::fetch_sim_execution(&sim_ticket_id).await {
            if ctx.poll_gen.try_get_untracked() != Some(gen_val) {
                return;
            }
            let _ = ctx.exec_status.try_set(status);
        }

        if let Ok(MikadoOutput::Get(graph)) = api::invoke_mikado(MikadoAction::Get(MikadoGetArgs {
            root: root.clone(),
            goal_id: goal_id.clone(),
        }))
        .await
        {
            if ctx.poll_gen.try_get_untracked() != Some(gen_val) {
                return;
            }
            match &graph.loop_state {
                MikadoLoopState::Experimenting {
                    sim_ticket_id: next_sim_id,
                    ..
                } => {
                    let next_sim = next_sim_id.clone();
                    let _ = ctx.pane_mode.try_set(MikadoPaneMode::Goal(Box::new(graph)));
                    set_timeout(
                        move || {
                            if ctx.poll_gen.try_get_untracked() == Some(gen_val) {
                                spawn_experiment_poll_step(gen_val, root, goal_id, next_sim, ctx);
                            }
                        },
                        Duration::from_millis(1500),
                    );
                }
                _ => apply_polled_transition(gen_val, root, graph, ctx),
            }
        }
    });
}

fn spawn_planning_poll_step(
    gen_val: u64,
    root: String,
    goal_id: String,
    expected_node_id: String,
    idle_retries_left: u8,
    ctx: PollCtx,
) {
    spawn_local(async move {
        if ctx.poll_gen.try_get_untracked() != Some(gen_val) {
            return;
        }
        let exec = api::fetch_mikado_execution(&goal_id).await.ok();
        if ctx.poll_gen.try_get_untracked() != Some(gen_val) {
            return;
        }

        let Ok(MikadoOutput::Get(graph)) = api::invoke_mikado(MikadoAction::Get(MikadoGetArgs {
            root: root.clone(),
            goal_id: goal_id.clone(),
        }))
        .await
        else {
            return;
        };
        if ctx.poll_gen.try_get_untracked() != Some(gen_val) {
            return;
        }

        match &graph.loop_state {
            MikadoLoopState::Planning { node_id, .. } if node_id == &expected_node_id => {
                if let Some(status) = exec {
                    let _ = ctx.mikado_exec_status.try_set(status.clone());
                    match status {
                        MikadoExecutionStatus::CreatingTicket { .. } => {
                            set_timeout(
                                move || {
                                    if ctx.poll_gen.try_get_untracked() == Some(gen_val) {
                                        spawn_planning_poll_step(
                                            gen_val,
                                            root,
                                            goal_id,
                                            expected_node_id,
                                            0,
                                            ctx,
                                        );
                                    }
                                },
                                Duration::from_millis(1500),
                            );
                        }
                        MikadoExecutionStatus::Idle
                        | MikadoExecutionStatus::PrerequisitesAdded { .. }
                            if idle_retries_left > 0 =>
                        {
                            set_timeout(
                                move || {
                                    if ctx.poll_gen.try_get_untracked() == Some(gen_val) {
                                        spawn_planning_poll_step(
                                            gen_val,
                                            root,
                                            goal_id,
                                            expected_node_id,
                                            idle_retries_left - 1,
                                            ctx,
                                        );
                                    }
                                },
                                Duration::from_millis(400),
                            );
                        }
                        MikadoExecutionStatus::DiscoveringPrerequisites { .. }
                        | MikadoExecutionStatus::Completed { .. }
                        | MikadoExecutionStatus::PrerequisitesAdded { .. }
                        | MikadoExecutionStatus::Failed { .. }
                        | MikadoExecutionStatus::Idle => {}
                    }
                }
            }
            _ => apply_polled_transition(gen_val, root, graph, ctx),
        }
    });
}

fn spawn_discovery_poll_step(
    gen_val: u64,
    root: String,
    goal_id: String,
    expected_node_id: String,
    expected_failed_ticket_id: String,
    idle_retries_left: u8,
    ctx: PollCtx,
) {
    spawn_local(async move {
        if ctx.poll_gen.try_get_untracked() != Some(gen_val) {
            return;
        }
        let exec = api::fetch_mikado_execution(&goal_id).await.ok();
        if ctx.poll_gen.try_get_untracked() != Some(gen_val) {
            return;
        }

        let Ok(MikadoOutput::Get(graph)) = api::invoke_mikado(MikadoAction::Get(MikadoGetArgs {
            root: root.clone(),
            goal_id: goal_id.clone(),
        }))
        .await
        else {
            return;
        };
        if ctx.poll_gen.try_get_untracked() != Some(gen_val) {
            return;
        }

        match &graph.loop_state {
            MikadoLoopState::DiscoveringPrerequisites {
                node_id,
                failed_sim_ticket_id,
                ..
            } if node_id == &expected_node_id
                && failed_sim_ticket_id == &expected_failed_ticket_id =>
            {
                if let Some(status) = exec {
                    let _ = ctx.mikado_exec_status.try_set(status.clone());
                    match status {
                        MikadoExecutionStatus::DiscoveringPrerequisites { .. } => {
                            set_timeout(
                                move || {
                                    if ctx.poll_gen.try_get_untracked() == Some(gen_val) {
                                        spawn_discovery_poll_step(
                                            gen_val,
                                            root,
                                            goal_id,
                                            expected_node_id,
                                            expected_failed_ticket_id,
                                            0,
                                            ctx,
                                        );
                                    }
                                },
                                Duration::from_millis(1500),
                            );
                        }
                        MikadoExecutionStatus::Idle | MikadoExecutionStatus::Completed { .. }
                            if idle_retries_left > 0 =>
                        {
                            set_timeout(
                                move || {
                                    if ctx.poll_gen.try_get_untracked() == Some(gen_val) {
                                        spawn_discovery_poll_step(
                                            gen_val,
                                            root,
                                            goal_id,
                                            expected_node_id,
                                            expected_failed_ticket_id,
                                            idle_retries_left - 1,
                                            ctx,
                                        );
                                    }
                                },
                                Duration::from_millis(400),
                            );
                        }
                        MikadoExecutionStatus::CreatingTicket { .. }
                        | MikadoExecutionStatus::Completed { .. }
                        | MikadoExecutionStatus::PrerequisitesAdded { .. }
                        | MikadoExecutionStatus::Failed { .. }
                        | MikadoExecutionStatus::Idle => {}
                    }
                }
            }
            _ => apply_polled_transition(gen_val, root, graph, ctx),
        }
    });
}

fn render_param_field(
    field: ParamField,
    tool_values: RwSignal<BTreeMap<String, FieldValue>>,
) -> impl IntoView {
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
                        tool_values.with(|map| matches!(map.get(&read_name), Some(FieldValue::Bool(true))))
                    }
                    on:change=move |ev| {
                        let checked = event_target_checked(&ev);
                        tool_values.update(|map| {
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
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:change=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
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
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:input=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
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
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:input=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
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
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:input=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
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
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:input=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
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
                {is_req.then(|| view! { <span class="sim-arg-required">"required"</span> })}
            </div>
            {help_text.map(|help| view! { <div class="sim-arg-help">{help}</div> })}
            {control}
        </div>
    }
}

#[component]
pub fn MikadoView(
    sim_root: RwSignal<String>,
    browsed_dir: RwSignal<String>,
    on_open_raw_file: Callback<String>,
    on_open_sim_tab: Callback<()>,
) -> impl IntoView {
    let root_input = RwSignal::new(sim_root.get_untracked());
    let list_state = RwSignal::new(MikadoListState::Loading);
    let pane_mode = RwSignal::new(MikadoPaneMode::Empty);
    let selected_node_id = RwSignal::new(None::<String>);
    let list_req_id = RwSignal::new(0u64);
    let goal_req_id = RwSignal::new(0u64);
    let poll_gen = RwSignal::new(0u64);
    let exec_status = RwSignal::new(SimExecutionStatus::Idle);
    let mikado_exec_status = RwSignal::new(MikadoExecutionStatus::Idle);
    let failed_ticket = RwSignal::new(None::<SimTicket>);

    // Available write tools for starting experiments
    let available_tools = RwSignal::new(Vec::<ToolDescriptor>::new());
    let tools_error = RwSignal::new(None::<String>);

    // New goal form fields
    let new_goal_title = RwSignal::new(String::new());
    let new_goal_desc = RwSignal::new(String::new());
    let new_goal_criteria = RwSignal::new(String::new());
    let new_goal_error = RwSignal::new(None::<String>);
    let new_goal_submitting = RwSignal::new(false);

    // Start experiment form fields
    let exp_tool_name = RwSignal::new(String::new());
    let exp_tool_values = RwSignal::new(BTreeMap::<String, FieldValue>::new());
    let exp_subject = RwSignal::new(String::new());
    let exp_rationale = RwSignal::new(String::new());
    let exp_predicted = RwSignal::new(String::new());
    let action_error = RwSignal::new(None::<String>);
    let action_submitting = RwSignal::new(false);

    // Prerequisite discovery / proactive decomposition form fields
    let next_prereq_row_id = RwSignal::new(0u64);
    let new_prereq_row = move || {
        let id = next_prereq_row_id.try_get_untracked().unwrap_or(0);
        let _ = next_prereq_row_id.try_set(id + 1);
        PrereqRow {
            id,
            title: RwSignal::new(String::new()),
            description: RwSignal::new(String::new()),
            acceptance_criteria: RwSignal::new(String::new()),
        }
    };
    let prereq_rows = RwSignal::new(vec![new_prereq_row()]);
    let show_proactive_prereqs = RwSignal::new(false);

    let poll_ctx = PollCtx {
        poll_gen,
        exec_status,
        mikado_exec_status,
        pane_mode,
        selected_node_id,
        exp_subject,
        exp_rationale,
        exp_predicted,
        failed_ticket,
        list_state,
    };

    on_cleanup(move || {
        let _ = poll_gen.try_update(|g| *g += 1);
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

    let apply_loaded_graph = move |root: String, graph: MikadoGoalGraph| {
        let next_gen = poll_gen.get_untracked() + 1;
        poll_gen.set(next_gen);
        action_error.set(None);
        show_proactive_prereqs.set(false);

        let focus_id = focus_node_for_state(&graph.loop_state, &graph.goal_id);
        selected_node_id.set(Some(focus_id.clone()));

        match &graph.loop_state {
            MikadoLoopState::Planning { goal_id, node_id } => {
                failed_ticket.set(None);
                exec_status.set(SimExecutionStatus::Idle);
                mikado_exec_status.set(MikadoExecutionStatus::Idle);
                if let Some(node) = graph.nodes.iter().find(|n| &n.id == node_id) {
                    prefill_experiment_for_node(node, poll_ctx);
                }
                spawn_planning_poll_step(
                    next_gen,
                    root,
                    goal_id.clone(),
                    node_id.clone(),
                    3,
                    poll_ctx,
                );
            }
            MikadoLoopState::Experimenting {
                goal_id,
                sim_ticket_id,
                ..
            } => {
                failed_ticket.set(None);
                exec_status.set(SimExecutionStatus::Idle);
                mikado_exec_status.set(MikadoExecutionStatus::Idle);
                spawn_experiment_poll_step(
                    next_gen,
                    root,
                    goal_id.clone(),
                    sim_ticket_id.clone(),
                    poll_ctx,
                );
            }
            MikadoLoopState::DiscoveringPrerequisites {
                goal_id,
                node_id,
                failed_sim_ticket_id,
            } => {
                failed_ticket.set(None);
                exec_status.set(SimExecutionStatus::Idle);
                mikado_exec_status.set(MikadoExecutionStatus::Idle);
                prereq_rows.set(vec![new_prereq_row()]);
                spawn_failed_ticket_fetch(
                    root.clone(),
                    failed_sim_ticket_id.clone(),
                    failed_ticket,
                );
                spawn_discovery_poll_step(
                    next_gen,
                    root,
                    goal_id.clone(),
                    node_id.clone(),
                    failed_sim_ticket_id.clone(),
                    3,
                    poll_ctx,
                );
            }
            MikadoLoopState::Completed { .. } | MikadoLoopState::Idle => {
                failed_ticket.set(None);
                exec_status.set(SimExecutionStatus::Idle);
                mikado_exec_status.set(MikadoExecutionStatus::Idle);
            }
        }
        pane_mode.set(MikadoPaneMode::Goal(Box::new(graph)));
    };

    let open_goal = move |root: String, goal_id: String| {
        let req_id = goal_req_id.get_untracked() + 1;
        goal_req_id.set(req_id);
        pane_mode.set(MikadoPaneMode::LoadingGoal(goal_id.clone()));

        spawn_local(async move {
            let res = api::invoke_mikado(MikadoAction::Get(MikadoGetArgs {
                root: root.clone(),
                goal_id,
            }))
            .await;

            if goal_req_id.try_get_untracked() != Some(req_id) {
                return;
            }
            match res {
                Ok(MikadoOutput::Get(graph)) => apply_loaded_graph(root, graph),
                Ok(_) => {
                    let _ = pane_mode.try_set(MikadoPaneMode::Error(
                        "unexpected Mikado response".to_owned(),
                    ));
                }
                Err(msg) => {
                    let _ = pane_mode.try_set(MikadoPaneMode::Error(msg));
                }
            }
        });
    };

    let load_goals = move |root: String, auto_open_first: bool| {
        let trimmed = root.trim().to_owned();
        if trimmed.is_empty() {
            return;
        }
        let req_id = list_req_id.get_untracked() + 1;
        list_req_id.set(req_id);
        list_state.set(MikadoListState::Loading);

        spawn_local(async move {
            let res = api::invoke_mikado(MikadoAction::List(MikadoListArgs {
                root: trimmed.clone(),
            }))
            .await;

            if list_req_id.try_get_untracked() != Some(req_id) {
                return;
            }
            match res {
                Ok(MikadoOutput::List(out)) => {
                    let resolved_root = out.root.clone();
                    if sim_root.try_get_untracked().as_deref() != Some(resolved_root.as_str()) {
                        let _ = sim_root.try_set(resolved_root.clone());
                    }
                    if root_input.try_get_untracked().as_deref() != Some(resolved_root.as_str()) {
                        let _ = root_input.try_set(resolved_root.clone());
                    }

                    let target_goal_id = match &out.engine_state {
                        MikadoLoopState::Planning { goal_id, .. }
                        | MikadoLoopState::Experimenting { goal_id, .. }
                        | MikadoLoopState::DiscoveringPrerequisites { goal_id, .. }
                        | MikadoLoopState::Completed { goal_id } => Some(goal_id.clone()),
                        MikadoLoopState::Idle => out.goals.first().map(|g| g.goal_id.clone()),
                    };

                    let _ = list_state.try_set(MikadoListState::Loaded(out));
                    if auto_open_first {
                        if let Some(gid) = target_goal_id {
                            open_goal(resolved_root, gid);
                        } else {
                            let _ = poll_gen.try_update(|g| *g += 1);
                            let _ = pane_mode.try_set(MikadoPaneMode::Empty);
                            let _ = selected_node_id.try_set(None);
                        }
                    }
                }
                Ok(_) => {
                    let _ = list_state.try_set(MikadoListState::Error(
                        "unexpected Mikado response".to_owned(),
                    ));
                }
                Err(msg) => {
                    let _ = list_state.try_set(MikadoListState::Error(msg));
                }
            }
        });
    };

    Effect::new(move |_| {
        let root = sim_root.get();
        if !root.trim().is_empty() && root_input.get_untracked().trim().is_empty() {
            root_input.set(root.clone());
        }
        if !root.trim().is_empty() {
            load_goals(root, true);
        }
    });

    let incomplete_goal_exists = move || match list_state.get() {
        MikadoListState::Loaded(out) => out.engine_state != MikadoLoopState::Idle,
        _ => false,
    };

    let selected_goal_id = move || match pane_mode.get() {
        MikadoPaneMode::Goal(g) => Some(g.goal_id),
        MikadoPaneMode::LoadingGoal(id) => Some(id),
        _ => None,
    };

    let on_repo_submit = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        let next = root_input.get_untracked().trim().to_owned();
        if !next.is_empty() {
            let _ = poll_gen.try_update(|g| *g += 1);
            pane_mode.set(MikadoPaneMode::Empty);
            selected_node_id.set(None);
            sim_root.set(next);
        }
    };

    let on_use_browsed = move |_| {
        let dir = browsed_dir.get_untracked().trim().to_owned();
        if !dir.is_empty() {
            let _ = poll_gen.try_update(|g| *g += 1);
            root_input.set(dir.clone());
            pane_mode.set(MikadoPaneMode::Empty);
            selected_node_id.set(None);
            sim_root.set(dir);
        }
    };

    let on_start_new_goal = move |_| {
        let _ = poll_gen.try_update(|g| *g += 1);
        new_goal_error.set(None);
        pane_mode.set(MikadoPaneMode::NewGoal);
    };

    let on_create_goal = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        if new_goal_submitting.get_untracked() {
            return;
        }
        let root = sim_root.get_untracked();
        let title = new_goal_title.get_untracked();
        let description = new_goal_desc.get_untracked();
        let acceptance_criteria = new_goal_criteria.get_untracked();

        new_goal_error.set(None);
        new_goal_submitting.set(true);

        spawn_local(async move {
            let res = api::invoke_mikado(MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                title,
                description,
                acceptance_criteria,
            }))
            .await;

            let _ = new_goal_submitting.try_set(false);
            match res {
                Ok(MikadoOutput::CreateGoal(graph)) => {
                    let _ = new_goal_title.try_set(String::new());
                    let _ = new_goal_desc.try_set(String::new());
                    let _ = new_goal_criteria.try_set(String::new());
                    apply_loaded_graph(root.clone(), graph);
                    refresh_goal_list(root, list_state);
                }
                Ok(_) => {
                    let _ = new_goal_error.try_set(Some("unexpected Mikado response".to_owned()));
                }
                Err(msg) => {
                    let _ = new_goal_error.try_set(Some(msg));
                }
            }
        });
    };

    let on_tool_change = move |ev: leptos::ev::Event| {
        let chosen = event_target_value(&ev);
        exp_tool_name.set(chosen.clone());
        let tools = available_tools.get_untracked();
        if let Some(desc) = tools.iter().find(|t| t.name == chosen) {
            let params = parse_tool_params(&desc.parameters);
            exp_tool_values.set(initial_values(
                &desc.name,
                &params,
                &sim_root.get_untracked(),
            ));
        } else {
            exp_tool_values.set(BTreeMap::new());
        }
    };

    view! {
        <div class="sim-layout">
            <div class="sim-toolbar">
                <span class="toolbar-label">"Repo"</span>
                <form class="path-form" on:submit=on_repo_submit>
                    <input
                        type="text"
                        class="path-input"
                        placeholder="/path/to/git/repo"
                        spellcheck="false"
                        prop:value=move || root_input.get()
                        on:input=move |ev| root_input.set(event_target_value(&ev))
                    />
                    <button type="submit" class="nav-btn go-btn">"Load"</button>
                </form>
                <button
                    type="button"
                    class="nav-btn"
                    title="Load Mikado graph for current Files directory"
                    disabled=move || {
                        let b = browsed_dir.get();
                        b.trim().is_empty() || b == sim_root.get()
                    }
                    on:click=on_use_browsed
                >
                    "Use browsed folder"
                </button>
                <button
                    type="button"
                    class="nav-btn go-btn"
                    disabled=incomplete_goal_exists
                    title=move || {
                        if incomplete_goal_exists() {
                            "Complete the active Mikado goal before creating another"
                        } else {
                            "Create a new top-level Mikado goal"
                        }
                    }
                    on:click=on_start_new_goal
                >
                    "+ New Goal"
                </button>
            </div>

            <main class="workspace">
                <aside class="sidebar sim-sidebar">
                    <div class="mikado-sidebar-section">
                        <div class="sim-list-meta">"Mikado Goals"</div>
                        <div class="mikado-goals-list">
                            {move || match list_state.get() {
                                MikadoListState::Loading => view! {
                                    <div class="sidebar-status">"Loading .mikado/…"</div>
                                }
                                .into_any(),
                                MikadoListState::Error(msg) => view! {
                                    <div class="sidebar-error">
                                        <div class="error-title">"Cannot load .mikado/"</div>
                                        <div class="error-msg">{msg}</div>
                                    </div>
                                }
                                .into_any(),
                                MikadoListState::Loaded(out) => {
                                    if out.goals.is_empty() {
                                        view! {
                                            <div class="sidebar-status">"No Mikado goals yet"</div>
                                        }
                                        .into_any()
                                    } else {
                                        let root = out.root.clone();
                                        out.goals
                                            .into_iter()
                                            .map(|goal| {
                                                let gid_sel = goal.goal_id.clone();
                                                let gid_click = goal.goal_id.clone();
                                                let root_click = root.clone();
                                                let (badge_txt, badge_cls) =
                                                    loop_state_badge(&goal.loop_state);
                                                let progress = format!(
                                                    "{}/{} done · {}",
                                                    goal.done_nodes, goal.total_nodes, goal.goal_id
                                                );
                                                view! {
                                                    <button
                                                        type="button"
                                                        class=move || {
                                                            if selected_goal_id().as_deref()
                                                                == Some(gid_sel.as_str())
                                                            {
                                                                "ticket-row selected"
                                                            } else {
                                                                "ticket-row"
                                                            }
                                                        }
                                                        on:click=move |_| {
                                                            open_goal(root_click.clone(), gid_click.clone());
                                                        }
                                                    >
                                                        <div class="ticket-row-top">
                                                            <span class=badge_cls>{badge_txt}</span>
                                                            <span class="ticket-cause">{goal.title}</span>
                                                        </div>
                                                        <div class="ticket-row-sub">{progress}</div>
                                                    </button>
                                                }
                                            })
                                            .collect_view()
                                            .into_any()
                                    }
                                }
                            }}
                        </div>
                    </div>

                    {move || {
                        if let MikadoPaneMode::Goal(graph) = pane_mode.get() {
                            let rows = flatten_goal_tree(&graph.nodes);
                            let tree_views = rows
                                .into_iter()
                                .map(|(depth, node)| {
                                    let nid_cmp = node.id.clone();
                                    let nid_click = node.id.clone();
                                    let node_for_prefill = node.clone();
                                    let badge_cls = node_status_badge_class(node.status);
                                    let badge_txt = node_status_label(node.status);
                                    let pad = format!("padding-left: {}px;", 10 + depth * 16);
                                    let ready_mark = node.is_ready_leaf
                                        && node.status != MikadoNodeStatus::Active;

                                    view! {
                                        <button
                                            type="button"
                                            class=move || {
                                                if selected_node_id.get().as_deref()
                                                    == Some(nid_cmp.as_str())
                                                {
                                                    "ticket-row mikado-tree-row selected"
                                                } else {
                                                    "ticket-row mikado-tree-row"
                                                }
                                            }
                                            style=pad
                                            on:click=move |_| {
                                                selected_node_id.set(Some(nid_click.clone()));
                                                action_error.set(None);
                                                if node_for_prefill.status == MikadoNodeStatus::Active {
                                                    prefill_experiment_for_node(
                                                        &node_for_prefill,
                                                        poll_ctx,
                                                    );
                                                }
                                            }
                                        >
                                            <div class="ticket-row-top">
                                                <span class=badge_cls>{badge_txt}</span>
                                                <span class="ticket-cause">{node.title.clone()}</span>
                                                {ready_mark.then(|| view! {
                                                    <span class="tip-badge">"leaf"</span>
                                                })}
                                            </div>
                                        </button>
                                    }
                                })
                                .collect_view();

                            view! {
                                <div class="mikado-tree-section">
                                    <div class="sim-list-meta">"Prerequisite Tree"</div>
                                    <div class="entry-list">{tree_views}</div>
                                </div>
                            }
                            .into_any()
                        } else {
                            ().into_any()
                        }
                    }}
                </aside>

                <section class="viewer">
                    {move || match pane_mode.get() {
                        MikadoPaneMode::Empty => view! {
                            <div class="viewer-empty">
                                <p>"Create a Mikado Goal to start the outer loop, or select an existing goal from the sidebar."</p>
                            </div>
                        }
                        .into_any(),
                        MikadoPaneMode::LoadingGoal(gid) => view! {
                            <div class="viewer-empty">
                                <p>{format!("Loading Mikado goal {gid}…")}</p>
                            </div>
                        }
                        .into_any(),
                        MikadoPaneMode::Error(msg) => view! {
                            <div class="viewer-error">
                                <div class="error-title">"Mikado error"</div>
                                <pre class="error-msg">{msg}</pre>
                            </div>
                        }
                        .into_any(),
                        MikadoPaneMode::NewGoal => view! {
                            <div class="sim-detail">
                                <div class="viewer-header">
                                    <div class="viewer-title">
                                        <span class="viewer-path">"Create Mikado Goal"</span>
                                    </div>
                                    <div class="viewer-meta">
                                        <button
                                            type="button"
                                            class="nav-btn"
                                            on:click=move |_| {
                                                let root = sim_root.get_untracked();
                                                load_goals(root, true);
                                            }
                                        >
                                            "Cancel"
                                        </button>
                                    </div>
                                </div>

                                <form class="sim-form" on:submit=on_create_goal>
                                    <label class="sim-field">
                                        <span class="sim-field-label">"Goal Title"</span>
                                        <input
                                            type="text"
                                            class="path-input"
                                            placeholder="Short objective for the change"
                                            prop:value=move || new_goal_title.get()
                                            on:input=move |ev| new_goal_title.set(event_target_value(&ev))
                                        />
                                    </label>
                                    <label class="sim-field">
                                        <span class="sim-field-label">"Description"</span>
                                        <textarea
                                            class="sim-textarea"
                                            rows="4"
                                            placeholder="Context and scope of the Mikado Goal"
                                            prop:value=move || new_goal_desc.get()
                                            on:input=move |ev| new_goal_desc.set(event_target_value(&ev))
                                        ></textarea>
                                    </label>
                                    <label class="sim-field">
                                        <span class="sim-field-label">"Acceptance Criteria"</span>
                                        <textarea
                                            class="sim-textarea"
                                            rows="3"
                                            placeholder="Verifiable condition when this Goal is complete"
                                            prop:value=move || new_goal_criteria.get()
                                            on:input=move |ev| new_goal_criteria.set(event_target_value(&ev))
                                        ></textarea>
                                    </label>
                                    {move || new_goal_error.get().map(|err| view! {
                                        <div class="inline-error">{err}</div>
                                    })}
                                    <div class="verdict-row">
                                        <button
                                            type="submit"
                                            class="nav-btn go-btn"
                                            disabled=move || new_goal_submitting.get()
                                        >
                                            {move || if new_goal_submitting.get() { "Creating…" } else { "Create Goal" }}
                                        </button>
                                    </div>
                                </form>
                            </div>
                        }
                        .into_any(),
                        MikadoPaneMode::Goal(graph) => {
                            let graph_val = *graph;
                            let cur_id = selected_node_id
                                .get()
                                .unwrap_or_else(|| graph_val.goal_id.clone());
                            let node_opt = graph_val
                                .nodes
                                .iter()
                                .find(|n| n.id == cur_id)
                                .or_else(|| graph_val.nodes.iter().find(|n| n.id == graph_val.goal_id))
                                .cloned();

                            let Some(node) = node_opt else {
                                return view! {
                                    <div class="viewer-empty"><p>"Missing Mikado node"</p></div>
                                }
                                .into_any();
                            };

                            let (state_txt, state_cls) = loop_state_badge(&graph_val.loop_state);
                            let banner_msg = match &graph_val.loop_state {
                                MikadoLoopState::Idle => "Outer Loop: Idle".to_owned(),
                                MikadoLoopState::Planning { node_id, .. } => {
                                    format!("Outer Loop: Planning on leaf {node_id}")
                                }
                                MikadoLoopState::Experimenting {
                                    node_id,
                                    sim_ticket_id,
                                    ..
                                } => format!(
                                    "Outer Loop: Experimenting on {node_id} via SIM ticket {sim_ticket_id}"
                                ),
                                MikadoLoopState::DiscoveringPrerequisites {
                                    node_id,
                                    failed_sim_ticket_id,
                                    ..
                                } => format!(
                                    "Outer Loop: Discovering Prerequisites for {node_id} (SIM {failed_sim_ticket_id} reverted)"
                                ),
                                MikadoLoopState::Completed { goal_id } => {
                                    format!("Outer Loop: Goal {goal_id} Completed")
                                }
                            };

                            let node_badge_cls = node_status_badge_class(node.status);
                            let node_badge_txt = node_status_label(node.status);
                            let node_file = node.file_path.clone();
                            let parent_btn = node.parent_id.clone();

                            let sim_ticket_chips = node
                                .sim_tickets
                                .iter()
                                .map(|tid| {
                                    let tid_txt = tid.clone();
                                    view! {
                                        <button
                                            type="button"
                                            class="dag-chip"
                                            on:click=move |_| on_open_sim_tab.run(())
                                        >
                                            {tid_txt}
                                        </button>
                                    }
                                })
                                .collect_view();

                            let goal_id_for_actions = graph_val.goal_id.clone();
                            let node_id_for_actions = node.id.clone();
                            let is_planning_active_node = matches!(
                                &graph_val.loop_state,
                                MikadoLoopState::Planning { node_id, .. } if node_id == &node.id
                            );
                            let is_planning_other_ready_leaf = matches!(
                                &graph_val.loop_state,
                                MikadoLoopState::Planning { node_id, .. } if node_id != &node.id
                            ) && node.is_ready_leaf;
                            let is_experimenting = matches!(
                                &graph_val.loop_state,
                                MikadoLoopState::Experimenting { .. }
                            );
                            let is_discovering_this_node = matches!(
                                &graph_val.loop_state,
                                MikadoLoopState::DiscoveringPrerequisites { node_id, .. }
                                    if node_id == &node.id
                            );
                            let is_completed = matches!(
                                &graph_val.loop_state,
                                MikadoLoopState::Completed { .. }
                            );
                            let active_exp_sim_id = match &graph_val.loop_state {
                                MikadoLoopState::Experimenting { sim_ticket_id, .. } => {
                                    Some(sim_ticket_id.clone())
                                }
                                _ => None,
                            };

                            let render_prereq_form = move |goal_submit: String,
                                                           parent_submit: String,
                                                           submit_label: &'static str| {
                                view! {
                                    <div class="sim-form">
                                        <For
                                            each=move || prereq_rows.get()
                                            key=|row| row.id
                                            children=move |row| {
                                                let row_id = row.id;
                                                view! {
                                                    <div class="mikado-prereq-row">
                                                        <div class="sim-arg-header">
                                                            <span class="sim-field-label">
                                                                {move || {
                                                                    let pos = prereq_rows.with(|list| {
                                                                        list.iter().position(|r| r.id == row_id)
                                                                    }).unwrap_or(0);
                                                                    format!("Prerequisite {}", pos + 1)
                                                                }}
                                                            </span>
                                                            {move || (prereq_rows.with(|list| list.len()) > 1).then(|| view! {
                                                                <button
                                                                    type="button"
                                                                    class="nav-btn"
                                                                    on:click=move |_| {
                                                                        prereq_rows.update(|list| {
                                                                            if list.len() > 1 {
                                                                                list.retain(|r| r.id != row_id);
                                                                            }
                                                                        });
                                                                    }
                                                                >
                                                                    "Remove"
                                                                </button>
                                                            })}
                                                        </div>
                                                        <input
                                                            type="text"
                                                            class="path-input"
                                                            placeholder="Prerequisite title"
                                                            prop:value=move || row.title.get()
                                                            on:input=move |ev| row.title.set(event_target_value(&ev))
                                                        />
                                                        <textarea
                                                            class="sim-textarea"
                                                            rows="2"
                                                            placeholder="Description"
                                                            prop:value=move || row.description.get()
                                                            on:input=move |ev| row.description.set(event_target_value(&ev))
                                                        ></textarea>
                                                        <textarea
                                                            class="sim-textarea"
                                                            rows="2"
                                                            placeholder="Acceptance criteria"
                                                            prop:value=move || row.acceptance_criteria.get()
                                                            on:input=move |ev| row.acceptance_criteria.set(event_target_value(&ev))
                                                        ></textarea>
                                                    </div>
                                                }
                                            }
                                        />
                                        <div class="verdict-row">
                                            <button
                                                type="button"
                                                class="nav-btn"
                                                on:click=move |_| {
                                                    prereq_rows.update(|list| {
                                                        list.push(new_prereq_row());
                                                    });
                                                }
                                            >
                                                "+ Add Prerequisite"
                                            </button>
                                            <button
                                                type="button"
                                                class="nav-btn go-btn"
                                                disabled=move || action_submitting.get()
                                                on:click=move |_| {
                                                    if action_submitting.get_untracked() {
                                                        return;
                                                    }
                                                    let specs: Vec<MikadoPrerequisiteSpec> = prereq_rows
                                                        .get_untracked()
                                                        .into_iter()
                                                        .map(|r| MikadoPrerequisiteSpec {
                                                            title: r.title.get_untracked(),
                                                            description: r.description.get_untracked(),
                                                            acceptance_criteria: r.acceptance_criteria.get_untracked(),
                                                        })
                                                        .collect();
                                                    let root = sim_root.get_untracked();
                                                    let gid = goal_submit.clone();
                                                    let pid = parent_submit.clone();
                                                    action_error.set(None);
                                                    action_submitting.set(true);

                                                    spawn_local(async move {
                                                        let res = api::invoke_mikado(
                                                            MikadoAction::AddPrerequisites(
                                                                MikadoAddPrerequisitesArgs {
                                                                    root: root.clone(),
                                                                    goal_id: gid,
                                                                    parent_node_id: pid,
                                                                    prerequisites: specs,
                                                                },
                                                            ),
                                                        )
                                                        .await;
                                                        let _ = action_submitting.try_set(false);
                                                        match res {
                                                            Ok(MikadoOutput::AddPrerequisites(updated)) => {
                                                                let _ = prereq_rows.try_set(vec![new_prereq_row()]);
                                                                apply_loaded_graph(root.clone(), updated);
                                                                refresh_goal_list(root, list_state);
                                                            }
                                                            Ok(_) => {
                                                                let _ = action_error.try_set(Some(
                                                                    "unexpected Mikado response".to_owned(),
                                                                ));
                                                            }
                                                            Err(msg) => {
                                                                let _ = action_error.try_set(Some(msg));
                                                            }
                                                        }
                                                    });
                                                }
                                            >
                                                {submit_label}
                                            </button>
                                        </div>
                                    </div>
                                }
                            };

                            view! {
                                <div class="sim-detail">
                                    <div class="woot-banner mikado-state-banner">
                                        <span class=state_cls>{state_txt}</span>
                                        <span>{banner_msg}</span>
                                        {is_experimenting.then(|| view! {
                                            <button
                                                type="button"
                                                class="nav-btn"
                                                on:click=move |_| on_open_sim_tab.run(())
                                            >
                                                "Open SIM Tab"
                                            </button>
                                        })}
                                    </div>

                                    <div class="viewer-header">
                                        <div class="viewer-title">
                                            <span class=node_badge_cls>{node_badge_txt}</span>
                                            <span class="viewer-path">{node.title}</span>
                                        </div>
                                        <div class="viewer-meta">
                                            {parent_btn.map(|pid| view! {
                                                <button
                                                    type="button"
                                                    class="nav-btn"
                                                    on:click=move |_| {
                                                        selected_node_id.set(Some(pid.clone()));
                                                    }
                                                >
                                                    "Parent Node"
                                                </button>
                                            })}
                                            <button
                                                type="button"
                                                class="nav-btn"
                                                on:click=move |_| on_open_raw_file.run(node_file.clone())
                                            >
                                                "Open .mikado file"
                                            </button>
                                        </div>
                                    </div>

                                    <div class="sim-section">
                                        <h3 class="sim-section-title">"Description"</h3>
                                        <pre class="sim-prose">{node.description}</pre>
                                    </div>

                                    <div class="sim-section">
                                        <h3 class="sim-section-title">"Acceptance Criteria"</h3>
                                        <pre class="sim-prose">{node.acceptance_criteria}</pre>
                                    </div>

                                    {(!node.sim_tickets.is_empty()).then(|| view! {
                                        <div class="sim-section">
                                            <h3 class="sim-section-title">"Linked SIM Tickets"</h3>
                                            <div class="dag-group">
                                                {sim_ticket_chips}
                                            </div>
                                        </div>
                                    })}

                                    {is_experimenting.then(|| {
                                        let sim_id_label = active_exp_sim_id.unwrap_or_default();
                                        view! {
                                            <div class="sim-section">
                                                <h3 class="sim-section-title">"Experiment Running"</h3>
                                                <div class="woot-banner">
                                                    {move || match exec_status.get() {
                                                        SimExecutionStatus::Running { phase, label } => {
                                                            format!("{} {} (SIM {})…", work_phase_label(phase), label, sim_id_label)
                                                        }
                                                        SimExecutionStatus::Completed { phase, label } => {
                                                            format!("Completed: {} {} (SIM {}); syncing Mikado…", work_phase_label(phase), label, sim_id_label)
                                                        }
                                                        SimExecutionStatus::Failed { phase, label, error } => {
                                                            format!("Failed in {} {} (SIM {}): {error}", work_phase_label(phase), label, sim_id_label)
                                                        }
                                                        SimExecutionStatus::Idle => {
                                                            format!("Waiting on SIM ticket {sim_id_label}…")
                                                        }
                                                    }}
                                                </div>
                                            </div>
                                        }
                                    })}

                                    {is_planning_other_ready_leaf.then(|| {
                                        let g_sel = goal_id_for_actions.clone();
                                        let n_sel = node_id_for_actions.clone();
                                        view! {
                                            <div class="sim-section">
                                                <h3 class="sim-section-title">"Focus Ready Leaf"</h3>
                                                <div class="verdict-row">
                                                    <button
                                                        type="button"
                                                        class="nav-btn go-btn"
                                                        disabled=move || action_submitting.get()
                                                        on:click=move |_| {
                                                            let root = sim_root.get_untracked();
                                                            let gid = g_sel.clone();
                                                            let nid = n_sel.clone();
                                                            action_error.set(None);
                                                            action_submitting.set(true);
                                                            spawn_local(async move {
                                                                let res = api::invoke_mikado(MikadoAction::SelectNode(
                                                                    MikadoSelectNodeArgs {
                                                                        root: root.clone(),
                                                                        goal_id: gid,
                                                                        node_id: nid,
                                                                    },
                                                                ))
                                                                .await;
                                                                let _ = action_submitting.try_set(false);
                                                                match res {
                                                                    Ok(MikadoOutput::SelectNode(updated)) => {
                                                                        apply_loaded_graph(root.clone(), updated);
                                                                        refresh_goal_list(root, list_state);
                                                                    }
                                                                    Ok(_) => {
                                                                        let _ = action_error.try_set(Some(
                                                                            "unexpected Mikado response".to_owned(),
                                                                        ));
                                                                    }
                                                                    Err(msg) => {
                                                                        let _ = action_error.try_set(Some(msg));
                                                                    }
                                                                }
                                                            });
                                                        }
                                                    >
                                                        "Focus This Leaf"
                                                    </button>
                                                </div>
                                            </div>
                                        }
                                    })}

                                    {is_planning_active_node.then(|| {
                                        let g_exp = goal_id_for_actions.clone();
                                        let n_exp = node_id_for_actions.clone();
                                        let on_start_exp = move |ev: leptos::ev::SubmitEvent| {
                                            ev.prevent_default();
                                            if action_submitting.get_untracked() {
                                                return;
                                            }
                                            let tool_name = exp_tool_name.get_untracked().trim().to_owned();
                                            let tool_call = if tool_name.is_empty() {
                                                None
                                            } else {
                                                let Some(desc) = available_tools
                                                    .get_untracked()
                                                    .into_iter()
                                                    .find(|t| t.name == tool_name)
                                                else {
                                                    action_error.set(Some(format!(
                                                        "Unknown tool selected: {tool_name}"
                                                    )));
                                                    return;
                                                };
                                                let params = parse_tool_params(&desc.parameters);
                                                let args = match build_args_json(
                                                    &params,
                                                    &exp_tool_values.get_untracked(),
                                                ) {
                                                    Ok(val) => val,
                                                    Err(msg) => {
                                                        action_error.set(Some(msg));
                                                        return;
                                                    }
                                                };
                                                Some(SimToolCall { tool: tool_name, args })
                                            };

                                            let root = sim_root.get_untracked();
                                            let gid = g_exp.clone();
                                            let nid = n_exp.clone();
                                            let subject = exp_subject.get_untracked();
                                            let rationale = exp_rationale.get_untracked();
                                            let predicted_outcome = exp_predicted.get_untracked();

                                            action_error.set(None);
                                            action_submitting.set(true);
                                            spawn_local(async move {
                                                let res = api::invoke_mikado(
                                                    MikadoAction::StartExperiment(
                                                        MikadoStartExperimentArgs {
                                                            root: root.clone(),
                                                            goal_id: gid,
                                                            node_id: nid,
                                                            subject,
                                                            rationale,
                                                            tool_call,
                                                            predicted_outcome,
                                                            model: None,
                                                        },
                                                    ),
                                                )
                                                .await;
                                                let _ = action_submitting.try_set(false);
                                                match res {
                                                    Ok(MikadoOutput::StartExperiment(out)) => {
                                                        apply_loaded_graph(root.clone(), out.graph);
                                                        refresh_goal_list(root, list_state);
                                                    }
                                                    Ok(_) => {
                                                        let _ = action_error.try_set(Some(
                                                            "unexpected Mikado response".to_owned(),
                                                        ));
                                                    }
                                                    Err(msg) => {
                                                        let _ = action_error.try_set(Some(msg));
                                                    }
                                                }
                                            });
                                        };

                                        let g_proactive = goal_id_for_actions.clone();
                                        let n_proactive = node_id_for_actions.clone();
                                        view! {
                                            <div class="sim-section">
                                                <h3 class="sim-section-title">"Start Experiment (SIM Ticket)"</h3>
                                                {move || match mikado_exec_status.get() {
                                                    MikadoExecutionStatus::CreatingTicket { .. } => view! {
                                                        <div class="woot-banner">"Agent (Requester) is creating a SIM ticket…"</div>
                                                    }
                                                    .into_any(),
                                                    MikadoExecutionStatus::Failed {
                                                        phase: MikadoWorkPhase::CreatingTicket,
                                                        error,
                                                        ..
                                                    } => view! {
                                                        <div class="inline-error">{format!("Automatic SIM ticket creation failed: {error}")}</div>
                                                    }
                                                    .into_any(),
                                                    _ => ().into_any(),
                                                }}
                                                <form class="sim-form" on:submit=on_start_exp>
                                                    <label class="sim-field">
                                                        <span class="sim-field-label">"Subject"</span>
                                                        <input
                                                            type="text"
                                                            class="path-input"
                                                            prop:value=move || exp_subject.get()
                                                            on:input=move |ev| exp_subject.set(event_target_value(&ev))
                                                        />
                                                    </label>
                                                    <label class="sim-field">
                                                        <span class="sim-field-label">"Rationale"</span>
                                                        <textarea
                                                            class="sim-textarea"
                                                            rows="3"
                                                            prop:value=move || exp_rationale.get()
                                                            on:input=move |ev| exp_rationale.set(event_target_value(&ev))
                                                        ></textarea>
                                                    </label>
                                                    <label class="sim-field">
                                                        <span class="sim-field-label">"Tool (optional)"</span>
                                                        <select
                                                            class="path-input sim-select"
                                                            prop:value=move || exp_tool_name.get()
                                                            on:change=on_tool_change
                                                        >
                                                            <option value="">"(None — freeform edit via WoOT)"</option>
                                                            {move || {
                                                                available_tools
                                                                    .get()
                                                                    .into_iter()
                                                                    .map(|tool| {
                                                                        let kind_label = match tool.backend {
                                                                            ToolBackendKind::Rust => "rust",
                                                                            ToolBackendKind::Wizard => "wizard",
                                                                        };
                                                                        let option_label = format!("{} ({kind_label})", tool.name);
                                                                        view! { <option value=tool.name>{option_label}</option> }
                                                                    })
                                                                    .collect_view()
                                                            }}
                                                        </select>
                                                        {move || tools_error.get().map(|err| view! {
                                                            <div class="inline-error">{format!("Failed to load tools: {err}")}</div>
                                                        })}
                                                    </label>
                                                    {move || {
                                                        let selected = exp_tool_name.get();
                                                        let tools = available_tools.get();
                                                        let desc = tools.into_iter().find(|t| t.name == selected)?;
                                                        let params = parse_tool_params(&desc.parameters);
                                                        Some(view! {
                                                            <div class="sim-tool-args-box">
                                                                <div class="sim-tool-meta">
                                                                    <div class="sim-tool-meta-desc">{desc.description}</div>
                                                                </div>
                                                                {if params.is_empty() {
                                                                    view! {
                                                                        <div class="sim-arg-help">"This tool takes no parameters."</div>
                                                                    }
                                                                    .into_any()
                                                                } else {
                                                                    params
                                                                        .into_iter()
                                                                        .map(|field| render_param_field(field, exp_tool_values))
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
                                                            rows="2"
                                                            prop:value=move || exp_predicted.get()
                                                            on:input=move |ev| exp_predicted.set(event_target_value(&ev))
                                                        ></textarea>
                                                    </label>
                                                    <div class="verdict-row">
                                                        <button
                                                            type="submit"
                                                            class="nav-btn go-btn"
                                                            disabled=move || action_submitting.get()
                                                        >
                                                            {move || if action_submitting.get() { "Starting…" } else { "Start Experiment" }}
                                                        </button>
                                                        <button
                                                            type="button"
                                                            class="nav-btn"
                                                            on:click=move |_| {
                                                                let next = !show_proactive_prereqs.get_untracked();
                                                                if next {
                                                                    prereq_rows.set(vec![new_prereq_row()]);
                                                                }
                                                                show_proactive_prereqs.set(next);
                                                            }
                                                        >
                                                            {move || if show_proactive_prereqs.get() { "Hide Prerequisites Form" } else { "Add Prerequisites Now" }}
                                                        </button>
                                                    </div>
                                                </form>
                                                {move || {
                                                    let g_id = g_proactive.clone();
                                                    let n_id = n_proactive.clone();
                                                    show_proactive_prereqs.get().then(move || {
                                                        let prereq_section =
                                                            render_prereq_form(g_id, n_id, "Add Prerequisites");
                                                        view! {
                                                            <div class="mikado-proactive-box">
                                                                <h4 class="sim-section-title">"Proactive Decomposition"</h4>
                                                                {prereq_section}
                                                            </div>
                                                        }
                                                    })
                                                }}
                                            </div>
                                        }
                                    })}

                                    {is_discovering_this_node.then(|| {
                                        let prereq_section = render_prereq_form(
                                            goal_id_for_actions.clone(),
                                            node_id_for_actions.clone(),
                                            "Submit Prerequisites",
                                        );
                                        view! {
                                            <div class="sim-section">
                                                <h3 class="sim-section-title">"Discovering Prerequisites (Reverted Experiment)"</h3>
                                                {move || match mikado_exec_status.get() {
                                                    MikadoExecutionStatus::DiscoveringPrerequisites { .. } => view! {
                                                        <div class="woot-banner">"Agent (Requester) is investigating the reverted experiment and discovering prerequisites…"</div>
                                                    }
                                                    .into_any(),
                                                    MikadoExecutionStatus::Failed {
                                                        phase: MikadoWorkPhase::DiscoveringPrerequisites,
                                                        error,
                                                        ..
                                                    } => view! {
                                                        <div class="inline-error">{format!("Automatic prerequisite discovery failed: {error}")}</div>
                                                    }
                                                    .into_any(),
                                                    _ => ().into_any(),
                                                }}
                                                {move || match failed_ticket.get() {
                                                    Some(t) => view! {
                                                        <div class="mikado-failed-sim">
                                                            <div class="sim-field">
                                                                <span class="sim-field-label">"Observed Outcome"</span>
                                                                <pre class="sim-prose">{t.observed_outcome.unwrap_or_else(|| "—".to_owned())}</pre>
                                                            </div>
                                                            <div class="sim-field">
                                                                <span class="sim-field-label">"Failure Hypothesis"</span>
                                                                <pre class="sim-prose">{t.failure_hypothesis.unwrap_or_else(|| "—".to_owned())}</pre>
                                                            </div>
                                                        </div>
                                                    }
                                                    .into_any(),
                                                    None => view! {
                                                        <div class="sim-arg-help">"Loading reverted SIM ticket details…"</div>
                                                    }
                                                    .into_any(),
                                                }}
                                                {prereq_section}
                                            </div>
                                        }
                                    })}

                                    {is_completed.then(|| view! {
                                        <div class="sim-section">
                                            <h3 class="sim-section-title">"Goal Completed"</h3>
                                            <div class="sim-prose">
                                                {format!("All {} node(s) in this Mikado goal are Done. You can create a new Goal from the toolbar.", graph_val.nodes.len())}
                                            </div>
                                        </div>
                                    })}

                                    {move || action_error.get().map(|err| view! {
                                        <div class="inline-error">{err}</div>
                                    })}
                                </div>
                            }
                            .into_any()
                        }
                    }}
                </section>
            </main>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_node(id: &str, parent_id: Option<&str>, children: &[&str], title: &str) -> MikadoNode {
        MikadoNode {
            id: id.to_owned(),
            goal_id: "goal".to_owned(),
            parent_id: parent_id.map(str::to_owned),
            children: children.iter().map(|s| (*s).to_owned()).collect(),
            status: MikadoNodeStatus::Pending,
            title: title.to_owned(),
            description: "desc".to_owned(),
            acceptance_criteria: "crit".to_owned(),
            active_sim_ticket: None,
            last_reverted_sim_ticket: None,
            sim_tickets: vec![],
            is_ready_leaf: children.is_empty(),
            file_path: format!("/repo/.mikado/{id}.md"),
            created_at: "2026-12-15T18:30:00Z".to_owned(),
            updated_at: "2026-12-15T18:30:00Z".to_owned(),
            completed_at: None,
        }
    }

    #[test]
    fn flattens_mikado_goal_tree_in_preorder_with_depths() {
        let nodes = vec![
            mk_node("goal", None, &["a", "b"], "Goal"),
            mk_node("a", Some("goal"), &["a1", "a2"], "Prereq A"),
            mk_node("a1", Some("a"), &[], "Leaf A1"),
            mk_node("a2", Some("a"), &[], "Leaf A2"),
            mk_node("b", Some("goal"), &[], "Leaf B"),
        ];

        let flat: Vec<(usize, &str)> = flatten_goal_tree(&nodes)
            .into_iter()
            .map(|(d, n)| (d, n.id.as_str()))
            .collect();

        assert_eq!(
            flat,
            vec![
                (0, "goal"),
                (1, "a"),
                (2, "a1"),
                (2, "a2"),
                (1, "b"),
            ]
        );
    }
}
