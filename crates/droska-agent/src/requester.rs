use std::path::Path;

use droska_protocol::{
    Actor, CreateWizardToolArgs, MikadoAction, MikadoAddPrerequisitesArgs, MikadoGetArgs,
    MikadoGoalGraph, MikadoLoopState, MikadoNode, MikadoNodeStatus, MikadoOutput,
    MikadoPrerequisiteSpec, MikadoStartExperimentArgs, MikadoStartExperimentOutput, Role,
    TicketAction, TicketEscalateGateFailureArgs, TicketGetArgs, TicketOutput, TicketReviseArgs, TicketStatus,
    Ticket, TicketToolCall, ToolDescriptor, ToolErrorCode, TranscriptOutcome,
};
use droska_store::{mikado, ticket};
use droska_tools::ToolRegistry;

use crate::backend::{
    ChatBackend, ToolResultMessage, format_missing_param_prefix_lines,
    format_tool_schema_correction_hint, log_tool_result, missing_tool_prefix_diagnostic,
    require_non_blank_str, schema_tool_names, tool_descriptor_to_schema, truncate_with_marker,
    unknown_tool_hint,
};
use crate::error::AgentError;
use crate::verifier::{attach_final_turn_warning, turn_budget_exhausted_result};
use crate::transcript_recorder::TranscriptRecorder;

pub const DEFAULT_REQUESTER_MAX_TURNS: usize = 16;
pub const REQUESTER_MAX_INSPECTION_TURNS: usize = 10;
const MAX_NO_TOOL_NUDGES: usize = 2;
const MAX_TOOL_OUTPUT_BYTES: usize = 24 * 1024;

const TICKET_TOOL_PREFIX: &str = "ticket__";
const TICKET_FIELD_SUBJECT: &str = "ticket_subject";
const TICKET_FIELD_RATIONALE: &str = "ticket_rationale";
const TICKET_FIELD_PREDICTED_OUTCOME: &str = "ticket_predicted_outcome";
const ADD_PREREQUISITE_TOOL_NAME: &str = "add_prerequisite";

fn ticket_tool_name(tool: &str) -> String {
    format!("{TICKET_TOOL_PREFIX}{tool}")
}

fn strip_ticket_tool_prefix(name: &str) -> Option<&str> {
    name.strip_prefix(TICKET_TOOL_PREFIX)
}

pub const REQUESTER_SYSTEM_PROMPT: &str = "\
You are the `Requester` for a droska Mikado leaf node. \
Create a single naive ticket experiment ticket that directly attempts to solve the active Mikado node. \
Do NOT try to break the work into a plan beforehand: inspect what you need using your available read-only workspace tools, then emit strictly ONE `ticket__<tool>` terminal tool call (for example `ticket__edit_file` or `ticket__write_file`), passing `ticket_subject`, `ticket_rationale`, `ticket_predicted_outcome`, and the tool's own parameters directly as top-level arguments. \
Keep inspection brief (you have a strict inspection turn budget; typically 2-5 read turns suffice): do not audit droska's internal engine files when the tool schemas already define the contract — a ticket is a fast, reversible experiment, so emit a `ticket__<tool>` call promptly once you have enough context. \
Write `ticket_predicted_outcome` strictly as the desired successful end state for this Mikado node (for example, that the change compiles and `cargo test` passes) — NEVER hedge with 'either succeeds or surfaces compiler errors', because the Verifier uses `predicted_outcome` to decide whether to `keep` or `revert` the commit. \
Raw `bash` is strictly forbidden — pick a named `ticket__<tool>` matching the edit, or define a missing tool using `ticket__droska__create_single_shot_wizard_tool` (single-command atomic edit; `allowed_tools` must include `bash`) or `ticket__droska__create_multi_shot_wizard_tool` (multi-step tool that inspects workspace state and runs multiple allowed tools) when available. \
Never mix read-only workspace tool calls and a `ticket__<tool>` call in the same turn.";

pub const PREREQUISITE_DISCOVERY_SYSTEM_PROMPT: &str = "\
You are the `Requester` for a droska Mikado node whose direct ticket experiment failed. \
Inspect the failed ticket (especially Observed Outcome, Failure Hypothesis, and Action Diff) and investigate the repository using your available read-only workspace tools. \
When the failed ticket is in revert_requested status, the failed experiment's workspace changes are still on disk so you can inspect them directly before droska reverts them. \
Follow the Mikado Method strictly: emit ONLY the direct, empirically observed blocker(s) revealed by this failed experiment. \
Do NOT decompose the work into a speculative upfront step-by-step recipe or sequential multi-step plan (where step 2 depends on step 1, step 3 depends on step 2, etc.) — if a prerequisite itself turns out to have sub-blockers, those will be discovered when droska attempts that prerequisite. \
Prefer a single `add_prerequisite` call when one cause blocked the experiment; emit multiple parallel `add_prerequisite` calls in the same turn ONLY when the failure directly surfaced multiple independent blockers (for example, distinct compiler/test failures in separate callers). \
Describe each prerequisite as a concise desired end-state outcome (not an implementation recipe). \
Keep inspection brief (you have a strict inspection turn budget) and emit `add_prerequisite` as soon as you identify the direct blocker(s). \
Do not repeat already-completed prerequisites, and never mix workspace tool calls and `add_prerequisite` in the same turn.";

pub const GATE_REVISION_SYSTEM_PROMPT: &str = "\
You are the `Requester` for a droska ticket whose deterministic review gate failed before reaching the Verifier. \
The failed attempt was already discarded so the working tree is clean at the ticket's base commit. \
Inspect the gate failure output and attempted diff carefully: \
- If it is a typo or direct implementation bug, fix it in-place by calling strictly ONE `ticket__<tool>` call (with `ticket_subject`, `ticket_rationale`, `ticket_predicted_outcome`, and the tool's top-level parameters). \
- If the failure reveals a genuine missing prerequisite outside this ticket (when `add_prerequisite` is available), emit one `add_prerequisite` call (or multiple parallel `add_prerequisite` calls ONLY for independent blockers) instead. \
Raw `bash` is strictly forbidden, never mix read-only workspace tool calls with the terminal call in the same turn, and never mix `ticket__<tool>` with `add_prerequisite` in the same turn.";

/// Outcome produced when revising a gate-failed ticket.
#[derive(Debug, Clone)]
pub enum GateRevisionOutcome {
    Revised { ticket: Box<Ticket> },
    Escalated { added_count: usize },
}

/// Result returned when the Requester discovers and adds Mikado prerequisites.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrerequisiteDiscoveryOutput {
    pub graph: MikadoGoalGraph,
    pub added_count: usize,
}

struct TicketProposal {
    subject: String,
    rationale: String,
    tool: String,
    args: serde_json::Value,
    predicted_outcome: String,
}

/// Return all non-`bash` write tools a `Requester` may attach to a ticket experiment ticket.
pub fn allowed_ticket_write_tools(registry: &ToolRegistry) -> Vec<ToolDescriptor> {
    registry
        .descriptors_for_role(Role::ToolExecutor)
        .into_iter()
        .filter(|d| d.name != "bash")
        .collect()
}

fn read_only_requester_tool_schemas(registry: &ToolRegistry) -> Vec<serde_json::Value> {
    registry
        .descriptors_for_role(Role::Requester)
        .into_iter()
        .map(|desc| tool_descriptor_to_schema(&desc))
        .collect()
}

fn build_ticket_tool_schema(desc: &ToolDescriptor) -> serde_json::Value {
    let mut props = desc
        .parameters
        .get("properties")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    props.insert(
        TICKET_FIELD_SUBJECT.to_owned(),
        serde_json::json!({
            "type": "string",
            "description": "Concise imperative summary of the ticket."
        }),
    );
    props.insert(
        TICKET_FIELD_RATIONALE.to_owned(),
        serde_json::json!({
            "type": "string",
            "description": "Why this single edit should solve the active Mikado node."
        }),
    );
    props.insert(
        TICKET_FIELD_PREDICTED_OUTCOME.to_owned(),
        serde_json::json!({
            "type": "string",
            "description": "Concrete verifiable desired successful end state expected after the edit succeeds."
        }),
    );

    let mut required = vec![
        TICKET_FIELD_SUBJECT.to_owned(),
        TICKET_FIELD_RATIONALE.to_owned(),
        TICKET_FIELD_PREDICTED_OUTCOME.to_owned(),
    ];
    if let Some(req_arr) = desc.parameters.get("required").and_then(|v| v.as_array()) {
        for req_name in req_arr.iter().filter_map(|v| v.as_str()) {
            if !required.iter().any(|existing| existing == req_name) {
                required.push(req_name.to_owned());
            }
        }
    }

    serde_json::json!({
        "type": "function",
        "function": {
            "name": ticket_tool_name(&desc.name),
            "description": format!(
                "Terminal ticket experiment action: execute `{}` — {}",
                desc.name, desc.description
            ),
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
            }
        }
    })
}

/// Build the tool schemas exposed to the `Requester` (read-only tools + flat `ticket__<tool>` write tools).
pub fn requester_tool_schemas(registry: &ToolRegistry) -> Vec<serde_json::Value> {
    let mut tools = read_only_requester_tool_schemas(registry);
    for desc in allowed_ticket_write_tools(registry) {
        tools.push(build_ticket_tool_schema(&desc));
    }
    tools
}

fn add_prerequisite_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": ADD_PREREQUISITE_TOOL_NAME,
            "description": "Terminal action: record a direct, empirically observed blocking prerequisite node revealed by the failed experiment. Emit one `add_prerequisite` call for a single blocker, or multiple parallel `add_prerequisite` calls in the same turn ONLY for independent blockers directly evidenced by the failure — never an upfront sequential step-by-step plan.",
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "Concise outcome-oriented description of this direct blocking prerequisite."
                    }
                },
                "required": ["description"]
            }
        }
    })
}

/// Build the tool schemas exposed during Mikado prerequisite discovery (read-only tools + `add_prerequisite`).
pub fn prerequisite_discovery_tool_schemas(registry: &ToolRegistry) -> Vec<serde_json::Value> {
    let mut tools = read_only_requester_tool_schemas(registry);
    tools.push(add_prerequisite_schema());
    tools
}

fn node_summary(description: &str) -> &str {
    description
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or(description)
}

fn format_goal_lineage(graph: &MikadoGoalGraph, node: &MikadoNode) -> String {
    let goal_summary = graph
        .nodes
        .iter()
        .find(|n| n.id == graph.goal_id)
        .map(|n| node_summary(&n.description))
        .unwrap_or_else(|| node_summary(&node.description));

    if let Some(parent_id) = &node.parent_id {
        let parent_summary = graph
            .nodes
            .iter()
            .find(|n| &n.id == parent_id)
            .map(|n| node_summary(&n.description))
            .unwrap_or(parent_id.as_str());
        format!("\nGoal: {goal_summary}\nParent Prerequisite: {parent_summary} ({parent_id})")
    } else {
        format!("\nGoal: {goal_summary} (root node)")
    }
}

fn node_status_word(status: MikadoNodeStatus) -> &'static str {
    match status {
        MikadoNodeStatus::Pending => "pending",
        MikadoNodeStatus::Active => "active",
        MikadoNodeStatus::Experimenting => "experimenting",
        MikadoNodeStatus::NeedsPrerequisites => "needs_prerequisites",
        MikadoNodeStatus::Done => "done",
    }
}

/// Build the user prompt describing the active Mikado node and available non-`bash` write tools.
pub fn build_requester_user_prompt(
    root: &str,
    graph: &MikadoGoalGraph,
    node: &MikadoNode,
    write_tools: &[ToolDescriptor],
    all_registered_tools: &[ToolDescriptor],
) -> String {
    let lineage = format_goal_lineage(graph, node);

    let done_prereqs: Vec<String> = graph
        .nodes
        .iter()
        .filter(|n| n.id != node.id && n.status == MikadoNodeStatus::Done)
        .map(|n| format!("- {} ({})", node_summary(&n.description), n.id))
        .collect();
    let done_block = if done_prereqs.is_empty() {
        String::new()
    } else {
        format!("\n\nCompleted Prerequisites:\n{}", done_prereqs.join("\n"))
    };

    let has_wizard_creator = write_tools.iter().any(|d| {
        matches!(
            d.name.as_str(),
            "droska__create_single_shot_wizard_tool" | "droska__create_multi_shot_wizard_tool"
        )
    });
    let registered_block = if has_wizard_creator {
        let registered_names: Vec<String> = all_registered_tools
            .iter()
            .map(|d| format!("`{}`", d.name))
            .collect();
        format!(
            "\n\nAll Registered Tools (valid entries for wizard `allowed_tools`): {}",
            registered_names.join(", ")
        )
    } else {
        String::new()
    };

    let ticket_tool_names: Vec<String> = write_tools
        .iter()
        .map(|desc| format!("`{}`", ticket_tool_name(&desc.name)))
        .collect();

    format!(
        "Working directory: {root}{lineage}\n\
         Active Node ({}):\n{}{done_block}{registered_block}\n\n\
         Available Ticket Experiment Tools: {}",
        node.id,
        node.description,
        ticket_tool_names.join(", ")
    )
}

/// Build the user prompt for discovering Mikado prerequisites after a ticket experiment fails.
pub fn build_prerequisite_discovery_user_prompt(
    root: &str,
    graph: &MikadoGoalGraph,
    node: &MikadoNode,
    failed_ticket: &Ticket,
    write_tools: &[ToolDescriptor],
    action_diff: Option<&ticket::ActionDiff>,
) -> String {
    let lineage = format_goal_lineage(graph, node);

    let existing_nodes: Vec<String> = graph
        .nodes
        .iter()
        .filter(|n| n.id != node.id)
        .map(|n| {
            let child_tag = if n.parent_id.as_deref() == Some(node.id.as_str()) {
                " [direct child]"
            } else {
                ""
            };
            format!(
                "- [{}] {} ({}){child_tag}",
                node_status_word(n.status),
                node_summary(&n.description),
                n.id
            )
        })
        .collect();
    let existing_block = if existing_nodes.is_empty() {
        String::new()
    } else {
        format!(
            "\n\nExisting Nodes / Prerequisites in Graph (do not duplicate done work):\n{}",
            existing_nodes.join("\n")
        )
    };

    let tool_call_block = match &failed_ticket.tool_call {
        Some(tc) => {
            let pretty_args =
                serde_json::to_string_pretty(&tc.args).unwrap_or_else(|_| tc.args.to_string());
            format!("Tool Call: `{}`\nArgs:\n```json\n{pretty_args}\n```", tc.tool)
        }
        None => "Tool Call: (none)".to_owned(),
    };

    let status_line = if failed_ticket.status == TicketStatus::RevertRequested {
        format!(
            "Status: {:?} (failed experiment changes are still live on disk and will be reverted after prerequisites are added)",
            failed_ticket.status
        )
    } else {
        format!("Status: {:?}", failed_ticket.status)
    };

    let mut ticket_details = vec![
        format!("Ticket ID: {}", failed_ticket.id),
        status_line,
        format!("Subject: {}", failed_ticket.subject),
        format!("Rationale: {}", failed_ticket.rationale),
        tool_call_block,
        format!("Predicted Outcome: {}", failed_ticket.predicted_outcome),
    ];
    if let Some(exec_summary) = &failed_ticket.execution_summary {
        ticket_details.push(format!("Execution Summary: {exec_summary}"));
    }
    if let Some(observed) = &failed_ticket.observed_outcome {
        ticket_details.push(format!("Observed Outcome: {observed}"));
    }
    if let Some(hypothesis) = &failed_ticket.failure_hypothesis {
        ticket_details.push(format!("Failure Hypothesis: {hypothesis}"));
    }
    if let Some(revert_summary) = &failed_ticket.revert_summary {
        ticket_details.push(format!("Revert Summary: {revert_summary}"));
    }
    if let Some(diff) = action_diff {
        if !diff.diff_stat.trim().is_empty() {
            ticket_details.push(format!("Action Diff Stat:\n{}", diff.diff_stat));
        }
        if !diff.patch.trim().is_empty() {
            let truncated = truncate_with_marker(diff.patch.clone(), MAX_TOOL_OUTPUT_BYTES);
            ticket_details.push(format!("Action Diff:\n{truncated}"));
        }
    }

    let write_tools_summary: Vec<String> = write_tools
        .iter()
        .map(|d| format!("- `{}`: {}", d.name, d.description))
        .collect();

    format!(
        "Working directory: {root}{lineage}\n\
         Blocked Node ({}):\n{}{existing_block}\n\n\
         Failed Ticket Experiment Details:\n{}\n\n\
         Available Non-Bash Write Tools for Future Leaf ticket Tickets (note: `droska__create_single_shot_wizard_tool` defines a single-shot wizard tool and `droska__create_multi_shot_wizard_tool` defines a multi-shot wizard tool):\n{}",
        node.id,
        node.description,
        ticket_details.join("\n"),
        write_tools_summary.join("\n")
    )
}

fn require_field(
    obj: &serde_json::Map<String, serde_json::Value>,
    context: &str,
    field: &str,
) -> Result<String, String> {
    require_non_blank_str(obj, context, field).map_err(|err| match err {
        AgentError::ContractViolation(msg) => msg,
        other => other.to_string(),
    })
}

fn parse_and_validate_prerequisite(
    raw_args: &serde_json::Value,
) -> Result<MikadoPrerequisiteSpec, String> {
    let obj = raw_args
        .as_object()
        .ok_or_else(|| "add_prerequisite arguments must be a JSON object".to_owned())?;
    let description = require_field(obj, ADD_PREREQUISITE_TOOL_NAME, "description")?;
    Ok(MikadoPrerequisiteSpec { description })
}

fn parse_and_validate_prerequisite_calls(
    calls: &[&droska_infer_proto::tokenizer::ToolCall],
) -> Result<Vec<MikadoPrerequisiteSpec>, String> {
    let mut specs = Vec::with_capacity(calls.len());
    for (idx, call) in calls.iter().enumerate() {
        let spec = parse_and_validate_prerequisite(&call.arguments).map_err(|msg| {
            if calls.len() > 1 {
                format!("{ADD_PREREQUISITE_TOOL_NAME} #{}: {msg}", idx + 1)
            } else {
                msg
            }
        })?;
        specs.push(spec);
    }
    Ok(specs)
}

fn schema_allows_null(prop: Option<&serde_json::Value>) -> bool {
    match prop.and_then(|p| p.get("type")) {
        Some(serde_json::Value::String(s)) => s == "null",
        Some(serde_json::Value::Array(arr)) => {
            arr.iter().any(|v| v.as_str() == Some("null"))
        }
        _ => false,
    }
}

fn parse_and_validate_ticket_proposal(
    call: &droska_infer_proto::tokenizer::ToolCall,
    write_tools: &[ToolDescriptor],
    registry: &ToolRegistry,
) -> Result<TicketProposal, String> {
    let allowed_ticket_list: Vec<String> = write_tools
        .iter()
        .map(|d| ticket_tool_name(&d.name))
        .collect();
    let tool = strip_ticket_tool_prefix(&call.name).ok_or_else(|| {
        format!(
            "expected a `{TICKET_TOOL_PREFIX}<tool>` call; choose one of: {}",
            allowed_ticket_list.join(", ")
        )
    })?;
    if tool == "bash" {
        return Err(format!(
            "tool 'bash' is not permitted for tickets; choose one of: {}",
            allowed_ticket_list.join(", ")
        ));
    }

    let desc = write_tools
        .iter()
        .find(|d| d.name == tool)
        .ok_or_else(|| {
            format!(
                "unknown or disallowed tool '{tool}'; choose one of: {}",
                allowed_ticket_list.join(", ")
            )
        })?;

    let obj = call
        .arguments
        .as_object()
        .ok_or_else(|| format!("{} arguments must be a JSON object", call.name))?;

    let subject = require_field(obj, &call.name, TICKET_FIELD_SUBJECT)?;
    let rationale = require_field(obj, &call.name, TICKET_FIELD_RATIONALE)?;
    let predicted_outcome = require_field(obj, &call.name, TICKET_FIELD_PREDICTED_OUTCOME)?;

    let mut inner_args = obj.clone();
    inner_args.remove(TICKET_FIELD_SUBJECT);
    inner_args.remove(TICKET_FIELD_RATIONALE);
    inner_args.remove(TICKET_FIELD_PREDICTED_OUTCOME);

    if let Some(required) = desc.parameters.get("required").and_then(|v| v.as_array()) {
        let props = desc.parameters.get("properties").and_then(|v| v.as_object());
        for req_name in required.iter().filter_map(|v| v.as_str()) {
            let Some(val) = inner_args.get(req_name) else {
                return Err(format!(
                    "args for tool '{tool}' missing required field '{req_name}'"
                ));
            };
            if val.is_null() && !schema_allows_null(props.and_then(|p| p.get(req_name))) {
                return Err(format!(
                    "args for tool '{tool}' field '{req_name}' must not be null"
                ));
            }
        }
    }

    let args_val = serde_json::Value::Object(inner_args);
    if matches!(
        tool,
        "droska__create_single_shot_wizard_tool" | "droska__create_multi_shot_wizard_tool"
    ) {
        let create_args: CreateWizardToolArgs = serde_json::from_value(args_val.clone())
            .map_err(|err| format!("invalid args for tool '{tool}': {err}"))?;
        droska_tools::validate_create_wizard_tool_args(registry, &create_args)
            .map_err(|err| err.message)?;
        if tool == "droska__create_single_shot_wizard_tool"
            && !create_args.allowed_tools.iter().any(|t| t == "bash")
        {
            return Err(
                "droska__create_single_shot_wizard_tool requires 'bash' in allowed_tools".to_owned(),
            );
        }
    }

    Ok(TicketProposal {
        subject,
        rationale,
        tool: tool.to_owned(),
        args: args_val,
        predicted_outcome,
    })
}

fn invoke_requester_read_tool(
    registry: &ToolRegistry,
    repo_root: &Path,
    allowed_tools: &[String],
    schemas: &[serde_json::Value],
    call: &droska_infer_proto::tokenizer::ToolCall,
) -> serde_json::Value {
    if !allowed_tools.iter().any(|t| t == &call.name) {
        let message = match missing_tool_prefix_diagnostic(&call.name, schemas) {
            Some((prefix, full_name)) => format!(
                "unknown tool: {} (prefix `{prefix}` missing for tool `{full_name}`)",
                call.name
            ),
            None => format!("unknown tool: {}", call.name),
        };
        return serde_json::json!({
            "tool": call.name,
            "status": "err",
            "error": {
                "code": ToolErrorCode::NotFound,
                "message": message,
            },
            "hint": unknown_tool_hint(&call.name, schemas),
        });
    }
    match registry.invoke_json_in(
        Role::Requester,
        &call.name,
        call.arguments.clone(),
        Some(repo_root),
    ) {
        Ok(output) => serde_json::json!({
            "tool": call.name,
            "status": "ok",
            "output": output,
        }),
        Err(error) => {
            let mut val = serde_json::json!({
                "tool": call.name,
                "status": "err",
                "error": error,
            });
            if error.code == ToolErrorCode::InvalidInput {
                let prefix_notes =
                    format_missing_param_prefix_lines(&call.name, &call.arguments, schemas);
                if !prefix_notes.is_empty()
                    && let Some(m) = val["error"]["message"].as_str().map(str::to_owned)
                {
                    val["error"]["message"] =
                        serde_json::Value::String(format!("{m}; {}", prefix_notes.join("; ")));
                }
                val["hint"] = serde_json::Value::String(format_tool_schema_correction_hint(
                    &call.name,
                    &call.arguments,
                    schemas,
                ));
            }
            val
        }
    }
}

#[derive(Clone, Copy)]
enum TerminalToolMatcher {
    Exact(&'static str),
    Prefix(&'static str),
    PrefixOrExact(&'static str, &'static str),
}

impl TerminalToolMatcher {
    fn matches(self, name: &str) -> bool {
        match self {
            Self::Exact(expected) => name == expected,
            Self::Prefix(prefix) => name.starts_with(prefix),
            Self::PrefixOrExact(prefix, exact) => name.starts_with(prefix) || name == exact,
        }
    }
}

struct RequesterTurnSpec<'a> {
    system_prompt: &'a str,
    user_prompt: &'a str,
    schemas: &'a [serde_json::Value],
    terminal_matcher: TerminalToolMatcher,
    terminal_label: &'a str,
}

enum TerminalValidationError {
    Contract(String),
    InvalidInput(String),
}

fn run_terminal_requester_turns<T>(
    registry: &ToolRegistry,
    repo_root: &Path,
    spec: &RequesterTurnSpec<'_>,
    validate: impl Fn(&[&droska_infer_proto::tokenizer::ToolCall]) -> Result<T, TerminalValidationError>,
    backend: &mut dyn ChatBackend,
    recorder: &mut TranscriptRecorder,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<T, AgentError> {
    let res = run_terminal_requester_turns_inner(
        registry, repo_root, spec, validate, backend, recorder, on_chunk,
    );
    recorder.set_token_trace(backend.take_token_trace());
    res
}

fn run_terminal_requester_turns_inner<T>(
    registry: &ToolRegistry,
    repo_root: &Path,
    spec: &RequesterTurnSpec<'_>,
    validate: impl Fn(&[&droska_infer_proto::tokenizer::ToolCall]) -> Result<T, TerminalValidationError>,
    backend: &mut dyn ChatBackend,
    recorder: &mut TranscriptRecorder,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<T, AgentError> {
    let terminal_label = spec.terminal_label;
    let allowed_tools = schema_tool_names(spec.schemas);
    recorder.push_system(spec.system_prompt);
    recorder.push_user(spec.user_prompt);
    let mut parsed =
        backend.start_turn(spec.system_prompt, spec.user_prompt, spec.schemas, on_chunk)?;
    recorder.push_assistant_parsed(&parsed);

    let mut no_tool_nudges = 0usize;
    for turn in 1..=DEFAULT_REQUESTER_MAX_TURNS {
        if parsed.tool_calls.is_empty() {
            if turn < DEFAULT_REQUESTER_MAX_TURNS && no_tool_nudges < MAX_NO_TOOL_NUDGES {
                no_tool_nudges += 1;
                let nudge = format!(
                    "You did not emit any tool call. Either invoke a read-only workspace tool or finish by calling `{terminal_label}`."
                );
                recorder.push_user(&nudge);
                parsed = backend.continue_with_user_message(&nudge, on_chunk)?;
                recorder.push_assistant_parsed(&parsed);
                continue;
            }
            return Err(AgentError::ContractViolation(format!(
                "Requester stopped without emitting a tool call or {terminal_label}"
            )));
        }
        no_tool_nudges = 0;

        let mut terminal_calls = Vec::new();
        let mut read_calls = Vec::new();
        for call in &parsed.tool_calls {
            if spec.terminal_matcher.matches(&call.name) {
                terminal_calls.push(call);
            } else {
                read_calls.push(call);
            }
        }

        if !terminal_calls.is_empty() {
            if !read_calls.is_empty() {
                return Err(AgentError::ContractViolation(format!(
                    "Requester cannot mix read-only tool calls with {terminal_label} in one turn"
                )));
            }
            match validate(&terminal_calls) {
                Ok(validated) => return Ok(validated),
                Err(TerminalValidationError::Contract(msg)) => {
                    return Err(AgentError::ContractViolation(msg));
                }
                Err(TerminalValidationError::InvalidInput(msg)) => {
                    if turn == DEFAULT_REQUESTER_MAX_TURNS {
                        return Err(AgentError::ContractViolation(msg));
                    }
                    let mut err_results = Vec::with_capacity(terminal_calls.len());
                    for call in &terminal_calls {
                        let prefix_notes = format_missing_param_prefix_lines(
                            &call.name,
                            &call.arguments,
                            spec.schemas,
                        );
                        let error_message = if prefix_notes.is_empty() {
                            msg.clone()
                        } else {
                            format!("{msg}; {}", prefix_notes.join("; "))
                        };
                        let mut err_val = serde_json::json!({
                            "tool": call.name,
                            "status": "err",
                            "error": {
                                "code": "invalid_input",
                                "message": error_message,
                            },
                            "hint": format_tool_schema_correction_hint(&call.name, &call.arguments, spec.schemas),
                        });
                        if turn + 1 == DEFAULT_REQUESTER_MAX_TURNS {
                            attach_final_turn_warning(
                                &mut err_val,
                                format!(
                                    "Final turn next ({DEFAULT_REQUESTER_MAX_TURNS}/{DEFAULT_REQUESTER_MAX_TURNS}): fix the error and call `{terminal_label}` now without calling any other tools."
                                ),
                            );
                        }
                        log_tool_result("requester", &call.name, &err_val);
                        let err_json = serde_json::to_string_pretty(&err_val)?;
                        recorder.push_tool_result(
                            &call.name,
                            call.id.clone(),
                            err_json.clone(),
                            None,
                        );
                        err_results.push(ToolResultMessage {
                            call_id: call.id.clone(),
                            content: err_json,
                        });
                    }
                    parsed = backend.continue_with_tool_results(&err_results, on_chunk)?;
                    recorder.push_assistant_parsed(&parsed);
                    continue;
                }
            }
        }

        if turn == DEFAULT_REQUESTER_MAX_TURNS {
            return Err(AgentError::ContractViolation(format!(
                "Requester exceeded {DEFAULT_REQUESTER_MAX_TURNS} turns without calling {terminal_label}"
            )));
        }

        let tool_names: Vec<&str> = read_calls.iter().map(|c| c.name.as_str()).collect();
        let mut results = Vec::with_capacity(read_calls.len());
        if turn > REQUESTER_MAX_INSPECTION_TURNS {
            eprintln!(
                "[requester] inspection budget exhausted on turn {turn}/{DEFAULT_REQUESTER_MAX_TURNS}; refusing read tool(s): {}",
                tool_names.join(", ")
            );
            for call in read_calls {
                let val = if !allowed_tools.iter().any(|t| t == &call.name) {
                    invoke_requester_read_tool(
                        registry,
                        repo_root,
                        &allowed_tools,
                        spec.schemas,
                        call,
                    )
                } else {
                    turn_budget_exhausted_result(
                        &call.name,
                        format!(
                            "Read-only inspection budget exhausted (turn {turn}/{DEFAULT_REQUESTER_MAX_TURNS}). Do NOT call read tools again; emit `{terminal_label}` immediately."
                        ),
                    )
                };
                log_tool_result("requester", &call.name, &val);
                let content = truncate_with_marker(
                    serde_json::to_string_pretty(&val)?,
                    MAX_TOOL_OUTPUT_BYTES,
                );
                recorder.push_tool_result(&call.name, call.id.clone(), content.clone(), None);
                results.push(ToolResultMessage {
                    call_id: call.id.clone(),
                    content,
                });
            }
        } else {
            eprintln!("[requester] executing read tool(s): {}", tool_names.join(", "));
            for call in read_calls {
                let mut val = invoke_requester_read_tool(
                    registry,
                    repo_root,
                    &allowed_tools,
                    spec.schemas,
                    call,
                );
                if turn == REQUESTER_MAX_INSPECTION_TURNS {
                    attach_final_turn_warning(
                        &mut val,
                        format!(
                            "Inspection budget reached ({REQUESTER_MAX_INSPECTION_TURNS}/{REQUESTER_MAX_INSPECTION_TURNS}): do NOT call read tools again. Emit `{terminal_label}` on the next turn."
                        ),
                    );
                }
                log_tool_result("requester", &call.name, &val);
                let content = truncate_with_marker(
                    serde_json::to_string_pretty(&val)?,
                    MAX_TOOL_OUTPUT_BYTES,
                );
                recorder.push_tool_result(&call.name, call.id.clone(), content.clone(), None);
                results.push(ToolResultMessage {
                    call_id: call.id.clone(),
                    content,
                });
            }
        }
        parsed = backend.continue_with_tool_results(&results, on_chunk)?;
        recorder.push_assistant_parsed(&parsed);
    }

    unreachable!("requester turn loop always returns within 1..=DEFAULT_REQUESTER_MAX_TURNS")
}

fn require_clean_requester_root(repo_root: &Path) -> Result<String, AgentError> {
    let dirty = ticket::worktree_status(repo_root)?;
    if !dirty.is_empty() {
        return Err(AgentError::ContractViolation(format!(
            "working tree is dirty before starting requester:\n{dirty}"
        )));
    }
    Ok(repo_root.to_string_lossy().into_owned())
}

fn load_requester_goal_and_node(root_str: &str, goal_id: &str) -> Result<MikadoGoalGraph, AgentError> {
    match mikado::dispatch(
        Role::Requester,
        &MikadoAction::Get(MikadoGetArgs {
            root: root_str.to_owned(),
            goal_id: goal_id.to_owned(),
        }),
    )? {
        MikadoOutput::Get(g) => Ok(g),
        other => unreachable!("unexpected Get output: {other:?}"),
    }
}

/// Drive a single Mikado ticket creation cycle using an explicit [`ChatBackend`].
pub fn run_requester_with_backend(
    registry: &ToolRegistry,
    root: &Path,
    goal_id: &str,
    node_id: &str,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<MikadoStartExperimentOutput, AgentError> {
    let repo_root = ticket::resolve_git_root(root)?;
    let _lock = droska_store::repo_lock::lock_repo(&repo_root)?;
    let root_str = require_clean_requester_root(&repo_root)?;
    let graph = load_requester_goal_and_node(&root_str, goal_id)?;

    match &graph.loop_state {
        MikadoLoopState::Planning {
            goal_id: active_goal,
            node_id: active_node,
        } if active_goal == goal_id && active_node == node_id => {}
        other => {
            return Err(AgentError::ContractViolation(format!(
                "Mikado goal {goal_id} is in state {other:?}; expected Planning for node {node_id}"
            )));
        }
    }

    let node = graph
        .nodes
        .iter()
        .find(|n| n.id == node_id)
        .ok_or_else(|| {
            AgentError::ContractViolation(format!(
                "Mikado node {node_id} not found in goal {goal_id}"
            ))
        })?;

    let write_tools = allowed_ticket_write_tools(registry);
    if write_tools.is_empty() {
        return Err(AgentError::ContractViolation(
            "no non-bash write tools are available for Requester".to_owned(),
        ));
    }

    let all_tools = registry.all_descriptors();
    let schemas = requester_tool_schemas(registry);
    let user_prompt =
        build_requester_user_prompt(&root_str, &graph, node, &write_tools, &all_tools);
    let mut recorder = TranscriptRecorder::new(Role::Requester, "plan_experiment")
        .with_mikado(Some(goal_id.to_owned()), Some(node_id.to_owned()))
        .with_tools(schemas.clone());
    let proposal = match run_terminal_requester_turns(
        registry,
        &repo_root,
        &RequesterTurnSpec {
            system_prompt: REQUESTER_SYSTEM_PROMPT,
            user_prompt: &user_prompt,
            schemas: &schemas,
            terminal_matcher: TerminalToolMatcher::Prefix(TICKET_TOOL_PREFIX),
            terminal_label: "ticket__<tool>",
        },
        |calls| {
            if calls.len() != 1 {
                return Err(TerminalValidationError::Contract(format!(
                    "Requester emitted {} ticket__<tool> calls in one turn; expected strictly 1",
                    calls.len()
                )));
            }
            parse_and_validate_ticket_proposal(calls[0], &write_tools, registry)
                .map_err(TerminalValidationError::InvalidInput)
        },
        backend,
        &mut recorder,
        on_chunk,
    ) {
        Ok(p) => p,
        Err(err) => {
            recorder.finish_and_record(&repo_root, TranscriptOutcome::Failed, Some(err.to_string()));
            return Err(err);
        }
    };

    let started = match mikado::dispatch(
        Role::Requester,
        &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
            root: root_str,
            goal_id: goal_id.to_owned(),
            node_id: node_id.to_owned(),
            subject: proposal.subject,
            rationale: proposal.rationale,
            tool_call: Some(TicketToolCall {
                tool: proposal.tool,
                args: proposal.args,
            }),
            predicted_outcome: proposal.predicted_outcome,
            model: None,
        }),
    ) {
        Ok(MikadoOutput::StartExperiment(out)) => out,
        Ok(other) => unreachable!("unexpected StartExperiment output: {other:?}"),
        Err(err) => {
            recorder.finish_and_record(&repo_root, TranscriptOutcome::Failed, Some(err.message.clone()));
            return Err(err.into());
        }
    };

    recorder
        .with_ticket(Some(started.ticket.id.clone()))
        .finish_and_record(&repo_root, TranscriptOutcome::Succeeded, None);

    if started.ticket.actor != Actor::Agent {
        return Err(AgentError::ContractViolation(
            "opened ticket did not record agent requester actor".to_owned(),
        ));
    }

    Ok(started)
}

/// Drive a single Mikado prerequisite-discovery cycle after a ticket revert using an explicit [`ReviewBackend`].
pub fn run_prerequisite_discovery_with_backend(
    registry: &ToolRegistry,
    root: &Path,
    goal_id: &str,
    node_id: &str,
    failed_ticket_id: &str,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
    let repo_root = ticket::resolve_git_root(root)?;
    let _lock = droska_store::repo_lock::lock_repo(&repo_root)?;
    let root_str = require_clean_requester_root(&repo_root)?;
    let graph = load_requester_goal_and_node(&root_str, goal_id)?;

    match &graph.loop_state {
        MikadoLoopState::DiscoveringPrerequisites {
            goal_id: active_goal,
            node_id: active_node,
            failed_ticket_id: active_failed_ticket,
        } if active_goal == goal_id
            && active_node == node_id
            && active_failed_ticket == failed_ticket_id => {}
        other => {
            return Err(AgentError::ContractViolation(format!(
                "Mikado goal {goal_id} is in state {other:?}; expected DiscoveringPrerequisites for node {node_id} and ticket {failed_ticket_id}"
            )));
        }
    }

    let node = graph
        .nodes
        .iter()
        .find(|n| n.id == node_id)
        .ok_or_else(|| {
            AgentError::ContractViolation(format!(
                "Mikado node {node_id} not found in goal {goal_id}"
            ))
        })?;

    let failed_ticket = match ticket::dispatch(
        Role::Requester,
        &TicketAction::Get(TicketGetArgs {
            root: root_str.clone(),
            id: failed_ticket_id.to_owned(),
        }),
    )? {
        TicketOutput::Get(t) => t,
        other => unreachable!("unexpected ticket Get output: {other:?}"),
    };
    if !matches!(
        failed_ticket.status,
        TicketStatus::RevertRequested | TicketStatus::Reverted
    ) {
        return Err(AgentError::ContractViolation(format!(
            "ticket {failed_ticket_id} is in status {:?}; expected RevertRequested or Reverted",
            failed_ticket.status
        )));
    }

    let live_diff = (failed_ticket.status == TicketStatus::RevertRequested)
        .then(|| ticket::action_diff(&repo_root, failed_ticket_id).ok())
        .flatten();
    let write_tools = allowed_ticket_write_tools(registry);
    let schemas = prerequisite_discovery_tool_schemas(registry);
    let user_prompt = build_prerequisite_discovery_user_prompt(
        &root_str,
        &graph,
        node,
        &failed_ticket,
        &write_tools,
        live_diff.as_ref(),
    );
    let mut recorder = TranscriptRecorder::new(Role::Requester, "discover_prerequisites")
        .with_mikado(Some(goal_id.to_owned()), Some(node_id.to_owned()))
        .with_ticket(Some(failed_ticket_id.to_owned()))
        .with_tools(schemas.clone());
    let prerequisites = match run_terminal_requester_turns(
        registry,
        &repo_root,
        &RequesterTurnSpec {
            system_prompt: PREREQUISITE_DISCOVERY_SYSTEM_PROMPT,
            user_prompt: &user_prompt,
            schemas: &schemas,
            terminal_matcher: TerminalToolMatcher::Exact(ADD_PREREQUISITE_TOOL_NAME),
            terminal_label: ADD_PREREQUISITE_TOOL_NAME,
        },
        |calls| {
            parse_and_validate_prerequisite_calls(calls)
                .map_err(TerminalValidationError::InvalidInput)
        },
        backend,
        &mut recorder,
        on_chunk,
    ) {
        Ok(p) => p,
        Err(err) => {
            recorder.finish_and_record(&repo_root, TranscriptOutcome::Failed, Some(err.to_string()));
            return Err(err);
        }
    };

    let added_count = prerequisites.len();
    let updated_graph = match mikado::dispatch(
        Role::Requester,
        &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
            root: root_str,
            goal_id: goal_id.to_owned(),
            parent_node_id: node_id.to_owned(),
            prerequisites,
        }),
    ) {
        Ok(MikadoOutput::AddPrerequisites(g)) => g,
        Ok(other) => unreachable!("unexpected AddPrerequisites output: {other:?}"),
        Err(err) => {
            recorder.finish_and_record(&repo_root, TranscriptOutcome::Failed, Some(err.message.clone()));
            return Err(err.into());
        }
    };

    recorder.finish_and_record(&repo_root, TranscriptOutcome::Succeeded, None);

    Ok(PrerequisiteDiscoveryOutput {
        graph: updated_graph,
        added_count,
    })
}

enum GateRevisionProposal {
    Revise(TicketProposal),
    Escalate(Vec<MikadoPrerequisiteSpec>),
}

/// Drive one fast in-place revision turn for a `gate_failed` ticket (allowing Mikado escalation when linked).
pub fn run_gate_revision_with_backend(
    registry: &ToolRegistry,
    root: &Path,
    ticket_id: &str,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<GateRevisionOutcome, AgentError> {
    let repo_root = ticket::resolve_git_root(root)?;
    let _lock = droska_store::repo_lock::lock_repo(&repo_root)?;
    let root_str = require_clean_requester_root(&repo_root)?;

    let ticket = match ticket::dispatch(
        Role::Requester,
        &TicketAction::Get(TicketGetArgs {
            root: root_str.clone(),
            id: ticket_id.to_owned(),
        }),
    )? {
        TicketOutput::Get(t) => t,
        other => unreachable!("unexpected ticket Get output: {other:?}"),
    };
    if ticket.status != TicketStatus::GateFailed {
        return Err(AgentError::ContractViolation(format!(
            "ticket {ticket_id} is in status {:?}; expected GateFailed",
            ticket.status
        )));
    }

    let mikado_ctx = mikado::dispatch(
        Role::Requester,
        &MikadoAction::List(droska_protocol::MikadoListArgs {
            root: root_str.clone(),
        }),
    )
    .ok()
    .and_then(|out| match out {
        MikadoOutput::List(list) => list.goals.into_iter().find_map(|goal| {
            if let MikadoLoopState::Experimenting {
                goal_id,
                node_id,
                ticket_id: goal_ticket_id,
            } = goal.loop_state
                && goal_ticket_id == ticket_id
            {
                Some((goal_id, node_id))
            } else {
                None
            }
        }),
        _ => None,
    });

    let write_tools = allowed_ticket_write_tools(registry);
    let mut schemas = requester_tool_schemas(registry);
    let (matcher, terminal_label, mikado_section) = if let Some((ref gid, ref nid)) = mikado_ctx {
        schemas.push(add_prerequisite_schema());
        let graph = load_requester_goal_and_node(&root_str, gid)?;
        let node_desc = graph
            .nodes
            .iter()
            .find(|n| &n.id == nid)
            .map(|n| n.description.clone())
            .unwrap_or_default();
        (
            TerminalToolMatcher::PrefixOrExact(TICKET_TOOL_PREFIX, ADD_PREREQUISITE_TOOL_NAME),
            "ticket__<tool> or add_prerequisite",
            format!("\n## Active Mikado Node Objective\n\n{node_desc}\n"),
        )
    } else {
        (
            TerminalToolMatcher::Prefix(TICKET_TOOL_PREFIX),
            "ticket__<tool>",
            String::new(),
        )
    };

    let prev_tc = ticket
        .tool_call
        .as_ref()
        .map(|tc| serde_json::to_string_pretty(tc).unwrap_or_else(|_| tc.tool.clone()))
        .unwrap_or_else(|| "(none)".to_owned());
    let gate_failure = ticket
        .last_gate_failure
        .as_deref()
        .unwrap_or("(no gate output recorded)");
    let user_prompt = format!(
        "Repository root: {root_str}\n\
         ticket: {} (subject: {})\n\
         Review gate revision attempt: {}/{}\n\
         {mikado_section}\n\
         ## Previous Tool Call\n\n```json\n{prev_tc}\n```\n\n\
         ## Predicted Outcome\n\n{}\n\n\
         ## Review Gate Failure\n\n{gate_failure}\n\n\
         Fix the tool call in-place via `{terminal_label}`.",
        ticket.id,
        ticket.subject,
        ticket.gate_revisions + 1,
        ticket.max_gate_revisions,
        ticket.predicted_outcome,
    );

    let mut recorder = TranscriptRecorder::new(Role::Requester, "revise_gate_failure")
        .with_mikado(
            mikado_ctx.as_ref().map(|(g, _)| g.clone()),
            mikado_ctx.as_ref().map(|(_, n)| n.clone()),
        )
        .with_ticket(Some(ticket.id.clone()))
        .with_tools(schemas.clone());

    let allow_escalate = mikado_ctx.is_some();
    let decision = match run_terminal_requester_turns(
        registry,
        &repo_root,
        &RequesterTurnSpec {
            system_prompt: GATE_REVISION_SYSTEM_PROMPT,
            user_prompt: &user_prompt,
            schemas: &schemas,
            terminal_matcher: matcher,
            terminal_label,
        },
        |calls| {
            let prereq_count = calls
                .iter()
                .filter(|c| allow_escalate && c.name == ADD_PREREQUISITE_TOOL_NAME)
                .count();
            if prereq_count == calls.len() {
                parse_and_validate_prerequisite_calls(calls)
                    .map(GateRevisionProposal::Escalate)
                    .map_err(TerminalValidationError::InvalidInput)
            } else if prereq_count > 0 {
                Err(TerminalValidationError::Contract(
                    "Requester cannot mix ticket__<tool> and add_prerequisite in one turn".to_owned(),
                ))
            } else if calls.len() != 1 {
                Err(TerminalValidationError::Contract(format!(
                    "Requester emitted {} ticket__<tool> calls in one turn; expected strictly 1",
                    calls.len()
                )))
            } else {
                parse_and_validate_ticket_proposal(calls[0], &write_tools, registry)
                    .map(GateRevisionProposal::Revise)
                    .map_err(TerminalValidationError::InvalidInput)
            }
        },
        backend,
        &mut recorder,
        on_chunk,
    ) {
        Ok(d) => d,
        Err(err) => {
            recorder.finish_and_record(&repo_root, TranscriptOutcome::Failed, Some(err.to_string()));
            return Err(err);
        }
    };

    match decision {
        GateRevisionProposal::Revise(proposal) => {
            let revised = match ticket::dispatch(
                Role::Requester,
                &TicketAction::Revise(TicketReviseArgs {
                    root: root_str,
                    id: ticket_id.to_owned(),
                    subject: Some(proposal.subject),
                    rationale: Some(proposal.rationale),
                    tool_call: TicketToolCall {
                        tool: proposal.tool,
                        args: proposal.args,
                    },
                    predicted_outcome: Some(proposal.predicted_outcome),
                }),
            ) {
                Ok(TicketOutput::Revise(t)) => t,
                Ok(other) => unreachable!("unexpected Revise output: {other:?}"),
                Err(err) => {
                    recorder.finish_and_record(
                        &repo_root,
                        TranscriptOutcome::Failed,
                        Some(err.message.clone()),
                    );
                    return Err(err.into());
                }
            };
            recorder.finish_and_record(&repo_root, TranscriptOutcome::Succeeded, None);
            Ok(GateRevisionOutcome::Revised {
                ticket: Box::new(revised),
            })
        }
        GateRevisionProposal::Escalate(prerequisites) => {
            let (goal_id, node_id) =
                mikado_ctx.expect("Escalate only permitted when Mikado context exists");
            let failure_hypothesis = prerequisites
                .iter()
                .map(|p| p.description.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            if let Err(err) = ticket::dispatch(
                Role::Requester,
                &TicketAction::EscalateGateFailure(TicketEscalateGateFailureArgs {
                    root: root_str.clone(),
                    id: ticket_id.to_owned(),
                    failure_hypothesis,
                }),
            ) {
                recorder.finish_and_record(
                    &repo_root,
                    TranscriptOutcome::Failed,
                    Some(err.message.clone()),
                );
                return Err(err.into());
            }
            if let Err(err) = mikado::sync_active_experiment(&repo_root) {
                recorder.finish_and_record(
                    &repo_root,
                    TranscriptOutcome::Failed,
                    Some(err.message.clone()),
                );
                return Err(err.into());
            }
            let added_count = prerequisites.len();
            if let Err(err) = mikado::dispatch(
                Role::Requester,
                &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                    root: root_str,
                    goal_id,
                    parent_node_id: node_id,
                    prerequisites,
                }),
            ) {
                recorder.finish_and_record(
                    &repo_root,
                    TranscriptOutcome::Failed,
                    Some(err.message.clone()),
                );
                return Err(err.into());
            }
            recorder.finish_and_record(&repo_root, TranscriptOutcome::Succeeded, None);
            Ok(GateRevisionOutcome::Escalated { added_count })
        }
    }
}

/// Runtime requester interface invoked by the server event loop during Mikado `Planning`, `DiscoveringPrerequisites`, and ticket gate revisions.
pub trait MikadoRequester: Send + Sync {
    fn create_experiment_ticket(
        &self,
        root: &Path,
        goal_id: &str,
        node_id: &str,
    ) -> Result<MikadoStartExperimentOutput, AgentError>;

    fn discover_prerequisites(
        &self,
        root: &Path,
        goal_id: &str,
        node_id: &str,
        failed_ticket_id: &str,
    ) -> Result<PrerequisiteDiscoveryOutput, AgentError>;

    fn revise_gate_failed_ticket(
        &self,
        _root: &Path,
        ticket_id: &str,
    ) -> Result<GateRevisionOutcome, AgentError> {
        Err(AgentError::ContractViolation(format!(
            "Requester does not support revising gate-failed ticket {ticket_id}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
    use droska_protocol::{
        MikadoCreateGoalArgs, TicketMarkExecutedArgs, TicketMarkRevertedArgs, TicketRequestRevertArgs,
        TicketStatus,
    };

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct ScriptedRequesterBackend {
        turns: VecDeque<ParsedAssistantResponse>,
        seen_tool_names: Vec<String>,
        seen_user_prompts: Vec<String>,
        seen_tool_outputs: Vec<String>,
    }

    impl ScriptedRequesterBackend {
        fn new(turns: Vec<ParsedAssistantResponse>) -> Self {
            Self {
                turns: turns.into_iter().collect(),
                seen_tool_names: Vec::new(),
                seen_user_prompts: Vec::new(),
                seen_tool_outputs: Vec::new(),
            }
        }
    }

    impl ChatBackend for ScriptedRequesterBackend {
        fn start_turn(
            &mut self,
            _: &str,
            user_prompt: &str,
            tools: &[serde_json::Value],
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_user_prompts.push(user_prompt.to_owned());
            self.seen_tool_names = tools
                .iter()
                .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
                .collect();
            Ok(self
                .turns
                .pop_front()
                .expect("missing scripted turn for start_turn"))
        }

        fn continue_with_tool_results(
            &mut self,
            results: &[ToolResultMessage],
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            let joined = results
                .iter()
                .map(|r| r.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            self.seen_tool_outputs.push(joined);
            Ok(self
                .turns
                .pop_front()
                .expect("missing scripted turn for continue_with_tool_results"))
        }

        fn continue_with_user_message(
            &mut self,
            message: &str,
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_user_prompts.push(message.to_owned());
            Ok(self
                .turns
                .pop_front()
                .expect("missing scripted turn for continue_with_user_message"))
        }
    }

    fn resp_call(name: &str, arguments: serde_json::Value) -> ParsedAssistantResponse {
        ParsedAssistantResponse {
            reasoning_content: None,
            content: None,
            tool_calls: vec![InferToolCall {
                id: None,
                name: name.to_owned(),
                arguments,
            }],
        }
    }

    fn temp_git_repo(prefix: &str) -> PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-requester-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("notes.txt"), "line1\nline2\nline3\n").unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Requester Test"],
            vec!["config", "user.email", "requester-test@droska.local"],
            vec!["add", "notes.txt"],
            vec!["commit", "-q", "-m", "initial commit"],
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
        dir
    }

    #[test]
    fn requester_schemas_expose_read_only_tools_and_only_non_bash_write_tools() {
        let reg = ToolRegistry::with_builtin_tools(None);
        let schemas = requester_tool_schemas(&reg);
        let names: Vec<&str> = schemas
            .iter()
            .filter_map(|s| s["function"]["name"].as_str())
            .collect();

        for ro in ["grep", "list_dir", "read_file", "recursive_grep"] {
            assert!(names.contains(&ro), "missing read-only tool {ro}");
        }
        assert!(names.contains(&"ticket__droska__create_single_shot_wizard_tool"));
        assert!(names.contains(&"ticket__droska__create_multi_shot_wizard_tool"));
        assert!(names.contains(&"ticket__delete_lines"));
        assert!(names.contains(&"ticket__touch_file"));
        assert!(names.contains(&"ticket__edit_file"));
        assert!(names.contains(&"ticket__python__rename_identifier"));
        assert!(!names.contains(&"bash"));
        assert!(!names.contains(&"ticket__bash"));
        assert!(!names.contains(&"edit_file"));

        let touch_schema = schemas
            .iter()
            .find(|s| s["function"]["name"] == "ticket__touch_file")
            .unwrap();
        let props = touch_schema["function"]["parameters"]["properties"]
            .as_object()
            .unwrap();
        assert!(props.contains_key("ticket_subject"));
        assert!(props.contains_key("ticket_rationale"));
        assert!(props.contains_key("ticket_predicted_outcome"));
        assert!(props.contains_key("path"));
        assert_eq!(
            touch_schema["function"]["parameters"]["required"],
            serde_json::json!(["ticket_subject", "ticket_rationale", "ticket_predicted_outcome", "path"])
        );
    }

    #[test]
    fn requester_inspects_read_only_and_opens_ticket_for_mikado_goal() {
        let dir = temp_git_repo("open-ticket");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Create an empty AGENTS.md file in repo root.".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call(
                "read_file",
                serde_json::json!({
                    "path": dir.join("notes.txt").to_string_lossy()
                }),
            ),
            resp_call(
                "ticket__touch_file",
                serde_json::json!({
                    "ticket_subject": "Create empty AGENTS.md",
                    "ticket_rationale": "Attempt solving Mikado goal directly via touch_file.",
                    "ticket_predicted_outcome": "AGENTS.md exists as an empty file.",
                    "path": "AGENTS.md"
                }),
            ),
        ]);

        let out = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(out.ticket.status, TicketStatus::Open);
        assert_eq!(out.ticket.actor, Actor::Agent);
        let tc = out.ticket.tool_call.as_ref().unwrap();
        assert_eq!(tc.tool, "touch_file");
        assert_eq!(tc.args, serde_json::json!({ "path": "AGENTS.md" }));
        assert_eq!(
            out.graph.loop_state,
            MikadoLoopState::Experimenting {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id,
                ticket_id: out.ticket.id,
            }
        );
        assert!(backend.seen_tool_outputs[0].contains("line1"));
        assert!(
            backend.seen_user_prompts[0]
                .contains("All Registered Tools (valid entries for wizard `allowed_tools`):")
        );
        assert!(backend.seen_user_prompts[0].contains("`bash`"));
        assert!(backend.seen_user_prompts[0].contains("`read_file`"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_enforces_inspection_budget_and_recovers_with_ticket() {
        let dir = temp_git_repo("inspection-budget");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Create empty AGENTS.md after inspecting the repo.".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let mut turns: Vec<ParsedAssistantResponse> = (0..REQUESTER_MAX_INSPECTION_TURNS + 1)
            .map(|_| {
                resp_call(
                    "read_file",
                    serde_json::json!({
                        "path": dir.join("notes.txt").to_string_lossy()
                    }),
                )
            })
            .collect();
        turns.push(resp_call(
            "ticket__touch_file",
            serde_json::json!({
                "ticket_subject": "Create empty AGENTS.md",
                "ticket_rationale": "Finish cleanly after inspection budget refusal.",
                "ticket_predicted_outcome": "AGENTS.md exists as an empty file.",
                "path": "AGENTS.md"
            }),
        ));

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(turns);
        let out = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(out.ticket.status, TicketStatus::Open);
        assert_eq!(
            backend.seen_tool_outputs.len(),
            REQUESTER_MAX_INSPECTION_TURNS + 1
        );
        for output in &backend.seen_tool_outputs[..REQUESTER_MAX_INSPECTION_TURNS - 1] {
            assert!(
                !output.contains("final_turn_warning"),
                "unexpected warning before inspection budget limit: {output}"
            );
        }
        assert!(
            backend.seen_tool_outputs[REQUESTER_MAX_INSPECTION_TURNS - 1]
                .contains("final_turn_warning")
        );
        let refused = &backend.seen_tool_outputs[REQUESTER_MAX_INSPECTION_TURNS];
        assert!(refused.contains("turn_budget_exhausted"));
        assert!(!refused.contains("line1"), "read_file must not execute when refused");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_validates_create_wizard_tool_args_and_self_corrects() {
        let dir = temp_git_repo("wizard-validate");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Create a wizard tool that can update CLI options.".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call(
                "ticket__droska__create_multi_shot_wizard_tool",
                serde_json::json!({
                    "ticket_subject": "Create CLI option wizard with bad allowed_tools",
                    "ticket_rationale": "Test validation before opening ticket.",
                    "ticket_predicted_outcome": "Wizard module created.",
                    "name": "add_cli_flag",
                    "description": "Add a flag to droska CLI.",
                    "parameters": {
                        "type": "object",
                        "properties": { "flag": { "type": "string" } },
                        "required": ["flag"]
                    },
                    "allowed_tools": ["nonexistent_tool"],
                    "instructions": "Inspect CLI and add the flag."
                }),
            ),
            resp_call(
                "ticket__droska__create_multi_shot_wizard_tool",
                serde_json::json!({
                    "ticket_subject": "Create CLI option wizard",
                    "ticket_rationale": "Use valid allowed_tools.",
                    "ticket_predicted_outcome": "Wizard module add_cli_flag.rs is created.",
                    "name": "add_cli_flag",
                    "description": "Add a flag to droska CLI.",
                    "parameters": {
                        "type": "object",
                        "properties": { "flag": { "type": "string" } },
                        "required": ["flag"]
                    },
                    "allowed_tools": ["read_file", "bash"],
                    "instructions": "Inspect CLI and add the flag."
                }),
            ),
        ]);

        let out = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(backend.seen_tool_outputs.len(), 1);
        assert!(
            backend.seen_tool_outputs[0].contains("unknown tool in allowed_tools"),
            "unexpected validation output: {}",
            backend.seen_tool_outputs[0]
        );
        assert_eq!(
            out.ticket.tool_call.unwrap().tool,
            "droska__create_multi_shot_wizard_tool"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_rejects_bash_and_self_corrects_on_next_turn() {
        let dir = temp_git_repo("reject-bash");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Remove line 2 cleanly from notes.txt so line1 and line3 remain."
                    .to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call(
                "ticket__bash",
                serde_json::json!({
                    "ticket_subject": "Delete line via bash",
                    "ticket_rationale": "Try raw bash.",
                    "ticket_predicted_outcome": "Line 2 removed",
                    "command": "sed -i '2d' notes.txt",
                    "cwd": ".",
                    "timeout_ms": 5000
                }),
            ),
            resp_call(
                "ticket__delete_lines",
                serde_json::json!({
                    "ticket_subject": "Delete line 2 in notes.txt",
                    "ticket_rationale": "Use delete_lines Wizard tool instead of bash.",
                    "ticket_predicted_outcome": "Line 2 is removed from notes.txt",
                    "path": "notes.txt",
                    "start_line": 2,
                    "end_line": 2
                }),
            ),
        ]);

        let out = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(backend.seen_tool_outputs.len(), 1);
        assert!(backend.seen_tool_outputs[0].contains("'bash' is not permitted"));
        assert_eq!(out.ticket.tool_call.unwrap().tool, "delete_lines");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_rejects_missing_required_tool_args_and_fails_at_max_turns() {
        let dir = temp_git_repo("bad-args");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Delete first line of notes.txt.".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let bad_turns = (0..DEFAULT_REQUESTER_MAX_TURNS)
            .map(|_| {
                resp_call(
                    "ticket__delete_lines",
                    serde_json::json!({
                        "ticket_subject": "Incomplete args",
                        "ticket_rationale": "Missing end_line.",
                        "ticket_predicted_outcome": "Fails validation",
                        "path": "notes.txt",
                        "start_line": 1
                    }),
                )
            })
            .collect();

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(bad_turns);
        let err = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("missing required field 'end_line'"));

        let reloaded = match mikado::dispatch(
            Role::Human,
            &MikadoAction::Get(MikadoGetArgs {
                root,
                goal_id: goal.goal_id.clone(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::Get(g) => g,
            other => panic!("expected Get, got {other:?}"),
        };
        assert_eq!(
            reloaded.loop_state,
            MikadoLoopState::Planning {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id,
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn setup_discovering_goal(dir: &Path) -> (MikadoGoalGraph, String) {
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Build goal.txt after creating required prerequisite files."
                    .to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let started = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                subject: "Directly create goal.txt".to_owned(),
                rationale: "Attempt goal directly via touch_file.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "touch_file".to_owned(),
                    args: serde_json::json!({ "path": "goal.txt" }),
                }),
                predicted_outcome: "goal.txt works cleanly.".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        let ticket_id = started.ticket.id;

        let _ = ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: root.clone(),
                id: ticket_id.clone(),
                execution_summary: "Ran touch_file goal.txt".to_owned(),
            }),
        )
        .unwrap();
        let _ = ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: root.clone(),
                id: ticket_id.clone(),
                observed_outcome: "Verification failed because prereq_a.txt and prereq_b.txt do not exist.".to_owned(),
                failure_hypothesis: "Create prereq_a.txt and prereq_b.txt as prerequisites first.".to_owned(),
            }),
        )
        .unwrap();
        let _ = ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkReverted(TicketMarkRevertedArgs {
                root,
                id: ticket_id.clone(),
                revert_summary: "Reverted direct goal.txt attempt.".to_owned(),
            }),
        )
        .unwrap();

        let sync = mikado::sync_active_experiment(dir).unwrap().unwrap();
        assert_eq!(
            sync.loop_state,
            MikadoLoopState::DiscoveringPrerequisites {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                failed_ticket_id: ticket_id.clone(),
            }
        );

        let refreshed = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::Get(MikadoGetArgs {
                root: dir.to_string_lossy().into_owned(),
                goal_id: goal.goal_id.clone(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::Get(g) => g,
            other => panic!("expected Get, got {other:?}"),
        };
        (refreshed, ticket_id)
    }

    #[test]
    fn prerequisite_discovery_schemas_expose_read_only_tools_and_add_prerequisite() {
        let reg = ToolRegistry::with_builtin_tools(None);
        let schemas = prerequisite_discovery_tool_schemas(&reg);
        let names: Vec<&str> = schemas
            .iter()
            .filter_map(|s| s["function"]["name"].as_str())
            .collect();

        for ro in ["grep", "list_dir", "read_file", "recursive_grep"] {
            assert!(names.contains(&ro), "missing read-only tool {ro}");
        }
        assert!(names.contains(&"add_prerequisite"));
        assert!(!names.contains(&"add_prerequisites"));
        assert!(!names.contains(&"bash"));
        assert!(!names.iter().any(|n| n.starts_with("ticket__")));

        let add_schema = schemas
            .iter()
            .find(|s| s["function"]["name"] == "add_prerequisite")
            .unwrap();
        assert_eq!(
            add_schema["function"]["parameters"]["required"],
            serde_json::json!(["description"])
        );
        assert_eq!(
            add_schema["function"]["parameters"]["properties"]["description"]["type"],
            serde_json::json!("string")
        );
        assert!(PREREQUISITE_DISCOVERY_SYSTEM_PROMPT.contains("empirically observed"));
    }

    #[test]
    fn prerequisite_discovery_reads_reverted_ticket_and_adds_mikado_nodes() {
        let dir = temp_git_repo("discover-prereqs");
        let (goal, ticket_id) = setup_discovering_goal(&dir);
        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call(
                "read_file",
                serde_json::json!({
                    "path": dir.join("notes.txt").to_string_lossy()
                }),
            ),
            ParsedAssistantResponse {
                reasoning_content: None,
                content: None,
                tool_calls: vec![
                    InferToolCall {
                        id: None,
                        name: "add_prerequisite".to_owned(),
                        arguments: serde_json::json!({ "description": "Create prereq_a.txt" }),
                    },
                    InferToolCall {
                        id: None,
                        name: "add_prerequisite".to_owned(),
                        arguments: serde_json::json!({ "description": "Create prereq_b.txt" }),
                    },
                ],
            },
        ]);

        let out = run_prerequisite_discovery_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &ticket_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(out.added_count, 2);
        assert!(backend.seen_tool_outputs[0].contains("line1"));
        assert!(
            backend.seen_user_prompts[0]
                .contains("Verification failed because prereq_a.txt and prereq_b.txt do not exist.")
        );
        assert!(
            backend.seen_user_prompts[0]
                .contains("Create prereq_a.txt and prereq_b.txt as prerequisites first.")
        );

        let root_node = out
            .graph
            .nodes
            .iter()
            .find(|n| n.id == goal.goal_id)
            .unwrap();
        assert_eq!(root_node.status, MikadoNodeStatus::Pending);
        assert_eq!(root_node.children.len(), 2);

        let child_a = out
            .graph
            .nodes
            .iter()
            .find(|n| n.description == "Create prereq_a.txt")
            .unwrap();
        let child_b = out
            .graph
            .nodes
            .iter()
            .find(|n| n.description == "Create prereq_b.txt")
            .unwrap();
        assert!(root_node.children.contains(&child_a.id));
        assert!(root_node.children.contains(&child_b.id));
        assert_eq!(child_a.status, MikadoNodeStatus::Active);
        assert_eq!(child_b.status, MikadoNodeStatus::Pending);
        assert_eq!(
            out.graph.loop_state,
            MikadoLoopState::Planning {
                goal_id: goal.goal_id.clone(),
                node_id: child_a.id.clone(),
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prerequisite_discovery_rejects_blank_description_and_self_corrects() {
        let dir = temp_git_repo("discover-self-correct");
        let (goal, ticket_id) = setup_discovering_goal(&dir);
        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call(
                "add_prerequisite",
                serde_json::json!({
                    "description": "   "
                }),
            ),
            resp_call(
                "add_prerequisite",
                serde_json::json!({
                    "description": "Create prereq_a.txt"
                }),
            ),
        ]);

        let out = run_prerequisite_discovery_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &ticket_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(out.added_count, 1);
        assert_eq!(backend.seen_tool_outputs.len(), 1);
        assert!(backend.seen_tool_outputs[0].contains("description"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prerequisite_discovery_rejects_non_discovering_state() {
        let dir = temp_git_repo("discover-wrong-state");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Goal is still Planning, not DiscoveringPrerequisites.".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![]);
        let err = run_prerequisite_discovery_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            "20261215T000000Z-fake00",
            &mut backend,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("expected DiscoveringPrerequisites"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_recovers_after_empty_tool_call_nudge() {
        let dir = temp_git_repo("nudge-open");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Create AGENTS.md".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            ParsedAssistantResponse {
                reasoning_content: Some("thinking".to_owned()),
                content: Some("Let me open a ticket.".to_owned()),
                tool_calls: Vec::new(),
            },
            resp_call(
                "ticket__touch_file",
                serde_json::json!({
                    "ticket_subject": "Create AGENTS.md",
                    "ticket_rationale": "Direct attempt via touch_file.",
                    "ticket_predicted_outcome": "AGENTS.md exists cleanly.",
                    "path": "AGENTS.md"
                }),
            ),
        ]);

        let out = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(out.ticket.subject, "Create AGENTS.md");
        assert_eq!(backend.seen_user_prompts.len(), 2);
        assert!(backend.seen_user_prompts[1].contains("ticket__<tool>"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prerequisite_discovery_inspects_live_broken_state_while_revert_requested() {
        let dir = temp_git_repo("discover-live-broken");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Build feature after discovering prerequisite.".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };
        let started = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                subject: "Try feature".to_owned(),
                rationale: "Leave broken file for inspection.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "touch_file".to_owned(),
                    args: serde_json::json!({ "path": "broken_draft.txt" }),
                }),
                predicted_outcome: "Feature works.".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        let ticket_id = started.ticket.id;

        fs::write(dir.join("broken_draft.txt"), "compile error marker\n").unwrap();
        ticket::commit_action(&dir, &ticket_id).unwrap();
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: root.clone(),
                id: ticket_id.clone(),
                execution_summary: "Wrote broken_draft.txt".to_owned(),
            }),
        )
        .unwrap();
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root,
                id: ticket_id.clone(),
                observed_outcome: "Failed with compile error".to_owned(),
                failure_hypothesis: "Missing prerequisite".to_owned(),
            }),
        )
        .unwrap();
        mikado::sync_active_experiment(&dir).unwrap().unwrap();

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call(
                "read_file",
                serde_json::json!({
                    "path": dir.join("broken_draft.txt").to_string_lossy()
                }),
            ),
            resp_call(
                "add_prerequisite",
                serde_json::json!({
                    "description": "Fix prerequisite before retry"
                }),
            ),
        ]);

        let out = run_prerequisite_discovery_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &ticket_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(out.added_count, 1);
        assert!(backend.seen_user_prompts[0].contains("Action Diff Stat:"));
        assert!(backend.seen_user_prompts[0].contains("broken_draft.txt"));
        assert!(backend.seen_user_prompts[0].contains("compile error marker"));
        assert!(backend.seen_tool_outputs[0].contains("compile error marker"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_recovers_from_misspelled_tool_name_with_hint() {
        let dir = temp_git_repo("misspelled-tool-hint");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Create AGENTS.md".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call("open_ticket_ticet", serde_json::json!({})),
            resp_call(
                "ticket__touch_file",
                serde_json::json!({
                    "ticket_subject": "Create empty AGENTS.md",
                    "ticket_rationale": "Retry with exact tool name from hint.",
                    "ticket_predicted_outcome": "AGENTS.md exists.",
                    "path": "AGENTS.md"
                }),
            ),
        ]);

        let out = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(out.ticket.status, TicketStatus::Open);
        assert!(backend.seen_tool_outputs[0].contains("ticket__touch_file"));
        assert!(backend.seen_tool_outputs[0].contains("<function=ticket__edit_file>"));
        assert!(backend.seen_tool_outputs[0].contains("<parameter=ticket_subject>"));
        assert!(backend.seen_tool_outputs[0].contains("<parameter=old_text>"));
        assert!(backend.seen_tool_outputs[0].contains("</parameter>"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_respects_droska_yml_allowlist_and_blocks_hidden_tools() {
        let dir = temp_git_repo("droska-yml-req");
        fs::write(
            dir.join(".droska.yml"),
            "tools:\n  - list_dir\n  - read_file\n  - edit_file\n  - write_file\n  - ticket\n  - python\n",
        )
        .unwrap();
        for git_args in [
            vec!["add", ".droska.yml"],
            vec!["commit", "-q", "-m", "Add .droska.yml"],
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
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Update solution.py.".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools_for_repo(&dir, None).unwrap();
        let schema_names: Vec<String> = requester_tool_schemas(&reg)
            .into_iter()
            .filter_map(|s| s["function"]["name"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(
            schema_names,
            vec![
                "list_dir",
                "python__run_doctests",
                "read_file",
                "ticket__edit_file",
                "ticket__python__rename_identifier",
                "ticket__write_file"
            ]
        );
        let write_names: Vec<String> = allowed_ticket_write_tools(&reg)
            .into_iter()
            .map(|d| d.name)
            .collect();
        assert_eq!(
            write_names,
            vec!["edit_file", "python__rename_identifier", "write_file"]
        );

        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call("rust__diagnostics", serde_json::json!({ "root": dir.to_string_lossy() })),
            resp_call(
                "ticket__edit_file",
                serde_json::json!({
                    "ticket_subject": "Edit solution.py",
                    "ticket_rationale": "Direct edit.",
                    "ticket_predicted_outcome": "README updated.",
                    "path": "README.md",
                    "old_text": "hello",
                    "new_text": "world"
                }),
            ),
        ]);
        let out = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(out.ticket.status, TicketStatus::Open);
        assert!(!backend.seen_user_prompts[0].contains("rust__diagnostics"));
        assert!(!backend.seen_user_prompts[0].contains("All Registered Tools"));
        assert!(backend.seen_tool_outputs[0].contains("ticket__edit_file"));
        assert!(backend.seen_tool_outputs[0].contains("not_found") || backend.seen_tool_outputs[0].contains("unknown tool"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_rejects_multiple_ticket_calls_in_one_turn() {
        let dir = temp_git_repo("multi-ticket-calls");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Create AGENTS.md".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![ParsedAssistantResponse {
            reasoning_content: None,
            content: None,
            tool_calls: vec![
                InferToolCall {
                    id: None,
                    name: "ticket__touch_file".to_owned(),
                    arguments: serde_json::json!({
                        "ticket_subject": "First",
                        "ticket_rationale": "First call.",
                        "ticket_predicted_outcome": "a created.",
                        "path": "a.txt"
                    }),
                },
                InferToolCall {
                    id: None,
                    name: "ticket__write_file".to_owned(),
                    arguments: serde_json::json!({
                        "ticket_subject": "Second",
                        "ticket_rationale": "Second call.",
                        "ticket_predicted_outcome": "b created.",
                        "path": "b.txt",
                        "content": "hi"
                    }),
                },
            ],
        }]);

        let err = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("emitted 2 ticket__<tool> calls"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_rejects_mixing_read_and_ticket_call_in_one_turn() {
        let dir = temp_git_repo("mixed-read-ticket");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Create AGENTS.md".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![ParsedAssistantResponse {
            reasoning_content: None,
            content: None,
            tool_calls: vec![
                InferToolCall {
                    id: None,
                    name: "read_file".to_owned(),
                    arguments: serde_json::json!({
                        "path": dir.join("notes.txt").to_string_lossy()
                    }),
                },
                InferToolCall {
                    id: None,
                    name: "ticket__touch_file".to_owned(),
                    arguments: serde_json::json!({
                        "ticket_subject": "Create AGENTS.md",
                        "ticket_rationale": "Mixed call.",
                        "ticket_predicted_outcome": "AGENTS.md created.",
                        "path": "AGENTS.md"
                    }),
                },
            ],
        }]);

        let err = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("cannot mix read-only tool calls with ticket__<tool>"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_hints_and_recovers_when_legacy_meta_tool_called() {
        let dir = temp_git_repo("legacy-meta-hint");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root,
                description: "Create AGENTS.md".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call(
                concat!("open_ticket_", "ticket"),
                serde_json::json!({ "subject": "Legacy call" }),
            ),
            resp_call(
                "ticket__touch_file",
                serde_json::json!({
                    "ticket_subject": "Create empty AGENTS.md",
                    "ticket_rationale": "Retry using flat ticket__touch_file.",
                    "ticket_predicted_outcome": "AGENTS.md exists.",
                    "path": "AGENTS.md"
                }),
            ),
        ]);

        let out = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(out.ticket.status, TicketStatus::Open);
        assert!(backend.seen_tool_outputs[0].contains("ticket__edit_file"));
        assert!(backend.seen_tool_outputs[0].contains("ticket__touch_file"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gate_revision_amends_in_place_and_can_escalate_to_prerequisites() {
        let dir = temp_git_repo("gate-revise-req");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Implement solution.py.".to_owned(),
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
                subject: "Edit solution.py".to_owned(),
                rationale: "Initial attempt.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "edit_file".to_owned(),
                    args: serde_json::json!({"path": "solution.py", "old_text": "a", "new_text": "b"}),
                }),
                predicted_outcome: "Doctests pass.".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out,
            other => panic!("expected StartExperiment, got {other:?}"),
        };

        // Case 1: in-place revision via ticket__edit_file.
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkGateFailed(droska_protocol::TicketMarkGateFailedArgs {
                root: root.clone(),
                id: exp.ticket.id.clone(),
                gate_failure: "expected 2 got 3".to_owned(),
            }),
        )
        .unwrap();
        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![resp_call(
            "ticket__edit_file",
            serde_json::json!({
                "ticket_subject": "Fix off-by-one",
                "ticket_rationale": "Change +2 to +1.",
                "ticket_predicted_outcome": "Doctests pass.",
                "path": "solution.py",
                "old_text": "a",
                "new_text": "c"
            }),
        )]);
        let out = run_gate_revision_with_backend(
            &reg,
            &dir,
            &exp.ticket.id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();
        match out {
            GateRevisionOutcome::Revised { ticket } => {
                assert_eq!(ticket.status, TicketStatus::Open);
                assert_eq!(ticket.gate_revisions, 1);
                assert_eq!(ticket.tool_call.unwrap().args["new_text"], "c");
            }
            other => panic!("expected Revised, got {other:?}"),
        }

        // Case 2: mixing ticket__edit_file and add_prerequisite is a contract violation.
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkGateFailed(droska_protocol::TicketMarkGateFailedArgs {
                root: root.clone(),
                id: exp.ticket.id.clone(),
                gate_failure: "missing helper module".to_owned(),
            }),
        )
        .unwrap();
        let mut mixed_backend = ScriptedRequesterBackend::new(vec![ParsedAssistantResponse {
            reasoning_content: None,
            content: None,
            tool_calls: vec![
                InferToolCall {
                    id: None,
                    name: "ticket__edit_file".to_owned(),
                    arguments: serde_json::json!({
                        "ticket_subject": "x",
                        "ticket_rationale": "y",
                        "ticket_predicted_outcome": "z",
                        "path": "a.txt",
                        "old_text": "a",
                        "new_text": "b"
                    }),
                },
                InferToolCall {
                    id: None,
                    name: "add_prerequisite".to_owned(),
                    arguments: serde_json::json!({ "description": "Add helper module." }),
                },
            ],
        }]);
        let mixed_err = run_gate_revision_with_backend(
            &reg,
            &dir,
            &exp.ticket.id,
            &mut mixed_backend,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(
            matches!(mixed_err, AgentError::ContractViolation(ref m) if m.contains("mix")),
            "expected mixed terminal contract violation, got {mixed_err:?}"
        );

        // Case 3: escalation via add_prerequisite.
        let mut esc_backend = ScriptedRequesterBackend::new(vec![resp_call(
            "add_prerequisite",
            serde_json::json!({
                "description": "Add helper module."
            }),
        )]);
        let esc_out = run_gate_revision_with_backend(
            &reg,
            &dir,
            &exp.ticket.id,
            &mut esc_backend,
            &mut |_| {},
        )
        .unwrap();
        match esc_out {
            GateRevisionOutcome::Escalated { added_count } => assert_eq!(added_count, 1),
            other => panic!("expected Escalated, got {other:?}"),
        }
        let reloaded_ticket = match ticket::dispatch(
            Role::Human,
            &TicketAction::Get(TicketGetArgs {
                root: root.clone(),
                id: exp.ticket.id,
            }),
        )
        .unwrap()
        {
            TicketOutput::Get(t) => t,
            other => panic!("expected Get, got {other:?}"),
        };
        assert_eq!(reloaded_ticket.status, TicketStatus::Reverted);
        let graph = load_requester_goal_and_node(&root, &goal.goal_id).unwrap();
        assert_eq!(graph.nodes.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_filesystem_not_found_omits_unknown_tool_hint_and_post_budget_unknown_tool_gets_hint() {
        let dir = temp_git_repo("requester-not-found");
        let root = dir.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: "Create AGENTS.md".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let reg = ToolRegistry::with_builtin_tools(None);
        let schemas = requester_tool_schemas(&reg);
        let allowed = schema_tool_names(&schemas);
        let missing_dir = dir.join("does_not_exist");
        let fs_val = invoke_requester_read_tool(
            &reg,
            &dir,
            &allowed,
            &schemas,
            &InferToolCall {
                id: None,
                name: "list_dir".to_owned(),
                arguments: serde_json::json!({ "path": missing_dir.to_string_lossy() }),
            },
        );
        assert_eq!(fs_val["status"], "err");
        assert_eq!(fs_val["error"]["code"], "not_found");
        assert!(
            fs_val.get("hint").is_none(),
            "filesystem NotFound must not carry unknown-tool hint: {fs_val}"
        );

        let mut turns = vec![
            resp_call(
                "list_dir",
                serde_json::json!({ "path": root.clone() }),
            );
            REQUESTER_MAX_INSPECTION_TURNS
        ];
        turns.push(resp_call("write_tool_call", serde_json::json!({})));
        turns.push(resp_call(
            "ticket__touch_file",
            serde_json::json!({
                "ticket_subject": "Create AGENTS.md",
                "ticket_rationale": "Finish after unknown-tool hint.",
                "ticket_predicted_outcome": "AGENTS.md exists.",
                "path": "AGENTS.md"
            }),
        ));
        let mut backend = ScriptedRequesterBackend::new(turns);
        let _ = run_requester_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();
        let post_budget_result = &backend.seen_tool_outputs[REQUESTER_MAX_INSPECTION_TURNS];
        let parsed_val: serde_json::Value =
            serde_json::from_str(post_budget_result).unwrap();
        assert_eq!(parsed_val["error"]["code"], "not_found");
        assert!(parsed_val["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown tool: write_tool_call"));
        assert!(parsed_val["hint"]
            .as_str()
            .unwrap()
            .contains("Unknown tool was not executed"));

        let _ = fs::remove_dir_all(&dir);
    }
}
