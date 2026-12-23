use std::path::Path;

use droska_protocol::{
    Actor, CreateWizardToolArgs, MikadoAction, MikadoAddPrerequisitesArgs, MikadoGetArgs,
    MikadoGoalGraph, MikadoLoopState, MikadoNode, MikadoNodeStatus, MikadoOutput,
    MikadoPrerequisiteSpec, MikadoStartExperimentArgs, MikadoStartExperimentOutput, Role,
    SimAction, SimGetArgs, SimOutput, SimStatus, SimTicket, SimToolCall, ToolDescriptor,
    ToolErrorCode, TranscriptOutcome,
};
use droska_tools::{ToolRegistry, mikado, sim};

use crate::backend::{
    ChatBackend, ToolResultMessage, require_non_blank_str, schema_tool_names,
    tool_descriptor_to_schema, truncate_with_marker, unknown_tool_hint,
};
use crate::error::AgentError;
use crate::verifier::{attach_final_turn_warning, turn_budget_exhausted_result};
use crate::transcript_recorder::TranscriptRecorder;

pub const DEFAULT_REQUESTER_MAX_TURNS: usize = 16;
pub const REQUESTER_MAX_INSPECTION_TURNS: usize = 10;
const MAX_NO_TOOL_NUDGES: usize = 2;
const MAX_TOOL_OUTPUT_BYTES: usize = 24 * 1024;

pub const REQUESTER_SYSTEM_PROMPT: &str = "\
You are the `Requester` for a droska Mikado leaf node. \
Create a single naive SIM experiment ticket that directly attempts to solve the active Mikado node. \
Do NOT try to break the work into a plan beforehand: inspect what you need using your available read-only workspace tools, then emit strictly ONE `open_sim_ticket` tool call attaching one of the allowed non-`bash` write tools. \
Keep inspection brief (you have a strict inspection turn budget; typically 2-5 read turns suffice): do not audit droska's internal engine files when the tool schemas in the prompt already define the contract — a SIM ticket is a fast, reversible experiment, so emit `open_sim_ticket` promptly once you have enough context. \
Write `predicted_outcome` strictly as the desired successful end state for this Mikado node (for example, that the change compiles and `cargo test` passes) — NEVER hedge with 'either succeeds or surfaces compiler errors', because the Verifier uses `predicted_outcome` to decide whether to `keep` or `revert` the commit. \
Raw `bash` is strictly forbidden — pick a named write tool matching the edit, or define a missing tool using `create_single_shot_wizard_tool` (single-command atomic edit; `allowed_tools` must include `bash`) or `create_multi_shot_wizard_tool` (multi-step tool that inspects workspace state and runs multiple allowed tools). \
Never mix workspace tool calls and `open_sim_ticket` in the same turn.";

pub const PREREQUISITE_DISCOVERY_SYSTEM_PROMPT: &str = "\
You are the `Requester` for a droska Mikado node whose direct SIM experiment failed. \
Inspect the failed SIM ticket (especially Observed Outcome, Failure Hypothesis, and Action Diff) and investigate the repository using your available read-only workspace tools. \
When the failed SIM ticket is in revert_requested status, the failed experiment's workspace changes are still on disk so you can inspect them directly before droska reverts them. \
Follow the Mikado Method strictly: emit ONLY the direct, empirically observed blocker(s) revealed by this failed experiment. \
Do NOT decompose the work into a speculative upfront step-by-step recipe or sequential multi-step plan (where step 2 depends on step 1, step 3 depends on step 2, etc.) — if a prerequisite itself turns out to have sub-blockers, those will be discovered when droska attempts that prerequisite. \
Prefer a single direct blocker when one cause blocked the experiment; emit multiple sibling prerequisites ONLY when the failure directly surfaced multiple independent blockers (for example, distinct compiler/test failures in separate callers). \
Describe each prerequisite as a concise desired end-state outcome (not an implementation recipe). \
Keep inspection brief (you have a strict inspection turn budget) and emit strictly ONE `add_prerequisites` tool call as soon as you identify the direct blocker(s). \
Do not repeat already-completed prerequisites, and never mix workspace tool calls and `add_prerequisites` in the same turn.";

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

/// Return all non-`bash` write tools a `Requester` may attach to a SIM experiment ticket.
pub fn allowed_sim_write_tools(registry: &ToolRegistry) -> Vec<ToolDescriptor> {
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

/// Build the tool schemas exposed to the `Requester` (read-only tools + `open_sim_ticket`).
pub fn requester_tool_schemas(registry: &ToolRegistry) -> Vec<serde_json::Value> {
    let mut tools = read_only_requester_tool_schemas(registry);

    let allowed_names: Vec<String> = allowed_sim_write_tools(registry)
        .into_iter()
        .map(|d| d.name)
        .collect();

    tools.push(serde_json::json!({
        "type": "function",
        "function": {
            "name": "open_sim_ticket",
            "description": "Terminal action: open a single SIM experiment ticket attaching one allowed non-bash write tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "description": "Concise imperative summary of the SIM ticket."
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Why this single edit should solve the active Mikado node."
                    },
                    "tool": {
                        "type": "string",
                        "enum": allowed_names,
                        "description": "Name of the allowed non-bash write tool to execute."
                    },
                    "args": {
                        "type": "object",
                        "description": "JSON arguments object matching the chosen tool's parameter schema."
                    },
                    "predicted_outcome": {
                        "type": "string",
                        "description": "Concrete verifiable outcome expected after the edit succeeds."
                    }
                },
                "required": ["subject", "rationale", "tool", "args", "predicted_outcome"]
            }
        }
    }));

    tools
}

/// Build the tool schemas exposed during Mikado prerequisite discovery (read-only tools + `add_prerequisites`).
pub fn prerequisite_discovery_tool_schemas(registry: &ToolRegistry) -> Vec<serde_json::Value> {
    let mut tools = read_only_requester_tool_schemas(registry);
    tools.push(serde_json::json!({
        "type": "function",
        "function": {
            "name": "add_prerequisites",
            "description": "Terminal action: record the direct, empirically observed blocking prerequisite node(s) revealed by the failed experiment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prerequisites": {
                        "type": "array",
                        "minItems": 1,
                        "description": "Direct blocking prerequisite(s) observed from this failure (prefer 1; emit multiple only for independent blockers directly evidenced by the failure — never an upfront sequential step-by-step plan).",
                        "items": {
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
                },
                "required": ["prerequisites"]
            }
        }
    }));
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
            "create_single_shot_wizard_tool" | "create_multi_shot_wizard_tool"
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

    let tools_block: Vec<String> = write_tools
        .iter()
        .map(|desc| {
            let schema = serde_json::to_string_pretty(&desc.parameters)
                .unwrap_or_else(|_| desc.parameters.to_string());
            format!(
                "### `{}`\n{}\nParameters:\n```json\n{schema}\n```",
                desc.name, desc.description
            )
        })
        .collect();

    format!(
        "Working directory: {root}{lineage}\n\
         Active Node ({}):\n{}{done_block}{registered_block}\n\n\
         Allowed Non-Bash Write Tools for `open_sim_ticket`:\n\n{}",
        node.id,
        node.description,
        tools_block.join("\n\n")
    )
}

/// Build the user prompt for discovering Mikado prerequisites after a SIM experiment fails.
pub fn build_prerequisite_discovery_user_prompt(
    root: &str,
    graph: &MikadoGoalGraph,
    node: &MikadoNode,
    failed_ticket: &SimTicket,
    write_tools: &[ToolDescriptor],
    action_diff: Option<&sim::ActionDiff>,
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

    let status_line = if failed_ticket.status == SimStatus::RevertRequested {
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
         Failed SIM Experiment Details:\n{}\n\n\
         Available Non-Bash Write Tools for Future Leaf SIM Tickets (note: `create_single_shot_wizard_tool` defines a single-shot wizard tool and `create_multi_shot_wizard_tool` defines a multi-shot wizard tool):\n{}",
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

fn parse_and_validate_prerequisites(
    raw_args: &serde_json::Value,
) -> Result<Vec<MikadoPrerequisiteSpec>, String> {
    let obj = raw_args
        .as_object()
        .ok_or_else(|| "add_prerequisites arguments must be a JSON object".to_owned())?;
    let items = obj
        .get("prerequisites")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "add_prerequisites missing required array 'prerequisites'".to_owned())?;
    if items.is_empty() {
        return Err("add_prerequisites 'prerequisites' must be a non-empty array".to_owned());
    }

    let mut specs = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let context = format!("prerequisites[{idx}]");
        let item_obj = item
            .as_object()
            .ok_or_else(|| format!("{context} must be a JSON object"))?;
        let description = require_field(item_obj, &context, "description")?;
        specs.push(MikadoPrerequisiteSpec { description });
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
    raw_args: &serde_json::Value,
    write_tools: &[ToolDescriptor],
    registry: &ToolRegistry,
) -> Result<TicketProposal, String> {
    let obj = raw_args
        .as_object()
        .ok_or_else(|| "open_sim_ticket arguments must be a JSON object".to_owned())?;

    let subject = require_field(obj, "open_sim_ticket", "subject")?;
    let rationale = require_field(obj, "open_sim_ticket", "rationale")?;
    let predicted_outcome = require_field(obj, "open_sim_ticket", "predicted_outcome")?;
    let tool = require_field(obj, "open_sim_ticket", "tool")?;

    let allowed_list: Vec<&str> = write_tools.iter().map(|d| d.name.as_str()).collect();
    if tool == "bash" {
        return Err(format!(
            "tool 'bash' is not permitted for SIM tickets; choose one of: {}",
            allowed_list.join(", ")
        ));
    }

    let desc = write_tools
        .iter()
        .find(|d| d.name == tool)
        .ok_or_else(|| {
            format!(
                "unknown or disallowed tool '{tool}'; choose one of: {}",
                allowed_list.join(", ")
            )
        })?;

    let args_val = obj
        .get("args")
        .ok_or_else(|| "open_sim_ticket missing required object 'args'".to_owned())?;
    let args_obj = args_val
        .as_object()
        .ok_or_else(|| "open_sim_ticket 'args' must be a JSON object".to_owned())?;

    if let Some(required) = desc.parameters.get("required").and_then(|v| v.as_array()) {
        let props = desc.parameters.get("properties").and_then(|v| v.as_object());
        for req_name in required.iter().filter_map(|v| v.as_str()) {
            let Some(val) = args_obj.get(req_name) else {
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

    if matches!(
        tool.as_str(),
        "create_single_shot_wizard_tool" | "create_multi_shot_wizard_tool"
    ) {
        let create_args: CreateWizardToolArgs = serde_json::from_value(args_val.clone())
            .map_err(|err| format!("invalid args for tool '{tool}': {err}"))?;
        droska_tools::validate_create_wizard_tool_args(registry, &create_args)
            .map_err(|err| err.message)?;
        if tool == "create_single_shot_wizard_tool"
            && !create_args.allowed_tools.iter().any(|t| t == "bash")
        {
            return Err(
                "create_single_shot_wizard_tool requires 'bash' in allowed_tools".to_owned(),
            );
        }
    }

    Ok(TicketProposal {
        subject,
        rationale,
        tool,
        args: args_val.clone(),
        predicted_outcome,
    })
}

fn invoke_requester_read_tool(
    registry: &ToolRegistry,
    repo_root: &Path,
    allowed_tools: &[String],
    call: &droska_infer::tokenizer::ToolCall,
) -> serde_json::Value {
    if !allowed_tools.iter().any(|t| t == &call.name) {
        return serde_json::json!({
            "tool": call.name,
            "status": "err",
            "error": {
                "code": ToolErrorCode::NotFound,
                "message": format!("unknown tool: {}", call.name),
            },
            "hint": unknown_tool_hint(&call.name, allowed_tools),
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
            if error.code == ToolErrorCode::NotFound {
                val["hint"] = serde_json::Value::String(unknown_tool_hint(&call.name, allowed_tools));
            }
            val
        }
    }
}

struct RequesterTurnSpec<'a> {
    system_prompt: &'a str,
    user_prompt: &'a str,
    schemas: &'a [serde_json::Value],
    terminal_tool_name: &'a str,
}

fn run_terminal_requester_turns<T>(
    registry: &ToolRegistry,
    repo_root: &Path,
    spec: &RequesterTurnSpec<'_>,
    validate: impl Fn(&serde_json::Value) -> Result<T, String>,
    backend: &mut dyn ChatBackend,
    recorder: &mut TranscriptRecorder,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<T, AgentError> {
    let terminal_tool_name = spec.terminal_tool_name;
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
                    "You did not emit any tool call. Either invoke a read-only workspace tool or finish by calling strictly one `{terminal_tool_name}` tool call."
                );
                recorder.push_user(&nudge);
                parsed = backend.continue_with_user_message(&nudge, on_chunk)?;
                recorder.push_assistant_parsed(&parsed);
                continue;
            }
            return Err(AgentError::ContractViolation(format!(
                "Requester stopped without emitting a tool call or {terminal_tool_name}"
            )));
        }
        no_tool_nudges = 0;

        let mut terminal_calls = Vec::new();
        let mut read_calls = Vec::new();
        for call in &parsed.tool_calls {
            if call.name == terminal_tool_name {
                terminal_calls.push(call);
            } else {
                read_calls.push(call);
            }
        }

        if terminal_calls.len() > 1 {
            return Err(AgentError::ContractViolation(format!(
                "Requester emitted {} {terminal_tool_name} calls in one turn; expected strictly 1",
                terminal_calls.len()
            )));
        }

        if let Some(terminal_call) = terminal_calls.pop() {
            if !read_calls.is_empty() {
                return Err(AgentError::ContractViolation(format!(
                    "Requester cannot mix read-only tool calls with {terminal_tool_name} in one turn"
                )));
            }
            match validate(&terminal_call.arguments) {
                Ok(validated) => return Ok(validated),
                Err(msg) => {
                    if turn == DEFAULT_REQUESTER_MAX_TURNS {
                        return Err(AgentError::ContractViolation(msg));
                    }
                    let mut err_val = serde_json::json!({
                        "tool": terminal_tool_name,
                        "status": "err",
                        "error": {
                            "code": "invalid_input",
                            "message": msg,
                        }
                    });
                    if turn + 1 == DEFAULT_REQUESTER_MAX_TURNS {
                        attach_final_turn_warning(
                            &mut err_val,
                            format!(
                                "Final turn next ({DEFAULT_REQUESTER_MAX_TURNS}/{DEFAULT_REQUESTER_MAX_TURNS}): fix the error and call `{terminal_tool_name}` now without calling any other tools."
                            ),
                        );
                    }
                    let err_json = serde_json::to_string_pretty(&err_val)?;
                    recorder.push_tool_result(
                        terminal_tool_name,
                        terminal_call.id.clone(),
                        err_json.clone(),
                        None,
                    );
                    parsed = backend.continue_with_tool_results(
                        &[ToolResultMessage {
                            call_id: terminal_call.id.clone(),
                            content: err_json,
                        }],
                        on_chunk,
                    )?;
                    recorder.push_assistant_parsed(&parsed);
                    continue;
                }
            }
        }

        if turn == DEFAULT_REQUESTER_MAX_TURNS {
            return Err(AgentError::ContractViolation(format!(
                "Requester exceeded {DEFAULT_REQUESTER_MAX_TURNS} turns without calling {terminal_tool_name}"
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
                let val = turn_budget_exhausted_result(
                    &call.name,
                    format!(
                        "Read-only inspection budget exhausted (turn {turn}/{DEFAULT_REQUESTER_MAX_TURNS}). Do NOT call read tools again; emit `{terminal_tool_name}` immediately."
                    ),
                );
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
                let mut val = invoke_requester_read_tool(registry, repo_root, &allowed_tools, call);
                if turn == REQUESTER_MAX_INSPECTION_TURNS {
                    attach_final_turn_warning(
                        &mut val,
                        format!(
                            "Inspection budget reached ({REQUESTER_MAX_INSPECTION_TURNS}/{REQUESTER_MAX_INSPECTION_TURNS}): do NOT call read tools again. Emit `{terminal_tool_name}` on the next turn."
                        ),
                    );
                }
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
    let dirty = sim::worktree_status(repo_root)?;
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

/// Drive a single Mikado SIM-ticket creation cycle using an explicit [`ChatBackend`].
pub fn run_requester_with_backend(
    registry: &ToolRegistry,
    root: &Path,
    goal_id: &str,
    node_id: &str,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<MikadoStartExperimentOutput, AgentError> {
    let repo_root = sim::resolve_git_root(root)?;
    let _lock = droska_tools::repo_lock::lock_repo(&repo_root)?;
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

    let write_tools = allowed_sim_write_tools(registry);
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
            terminal_tool_name: "open_sim_ticket",
        },
        |raw| parse_and_validate_ticket_proposal(raw, &write_tools, registry),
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
            tool_call: Some(SimToolCall {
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
        .with_sim_ticket(Some(started.ticket.id.clone()))
        .finish_and_record(&repo_root, TranscriptOutcome::Succeeded, None);

    if started.ticket.actor != Actor::Agent {
        return Err(AgentError::ContractViolation(
            "opened SIM ticket did not record agent requester actor".to_owned(),
        ));
    }

    Ok(started)
}

/// Drive a single Mikado prerequisite-discovery cycle after a SIM revert using an explicit [`ReviewBackend`].
pub fn run_prerequisite_discovery_with_backend(
    registry: &ToolRegistry,
    root: &Path,
    goal_id: &str,
    node_id: &str,
    failed_sim_ticket_id: &str,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
    let repo_root = sim::resolve_git_root(root)?;
    let _lock = droska_tools::repo_lock::lock_repo(&repo_root)?;
    let root_str = require_clean_requester_root(&repo_root)?;
    let graph = load_requester_goal_and_node(&root_str, goal_id)?;

    match &graph.loop_state {
        MikadoLoopState::DiscoveringPrerequisites {
            goal_id: active_goal,
            node_id: active_node,
            failed_sim_ticket_id: active_failed_ticket,
        } if active_goal == goal_id
            && active_node == node_id
            && active_failed_ticket == failed_sim_ticket_id => {}
        other => {
            return Err(AgentError::ContractViolation(format!(
                "Mikado goal {goal_id} is in state {other:?}; expected DiscoveringPrerequisites for node {node_id} and SIM ticket {failed_sim_ticket_id}"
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

    let failed_ticket = match sim::dispatch(
        Role::Requester,
        &SimAction::Get(SimGetArgs {
            root: root_str.clone(),
            id: failed_sim_ticket_id.to_owned(),
        }),
    )? {
        SimOutput::Get(t) => t,
        other => unreachable!("unexpected SIM Get output: {other:?}"),
    };
    if !matches!(
        failed_ticket.status,
        SimStatus::RevertRequested | SimStatus::Reverted
    ) {
        return Err(AgentError::ContractViolation(format!(
            "SIM ticket {failed_sim_ticket_id} is in status {:?}; expected RevertRequested or Reverted",
            failed_ticket.status
        )));
    }

    let live_diff = (failed_ticket.status == SimStatus::RevertRequested)
        .then(|| sim::action_diff(&repo_root, failed_sim_ticket_id).ok())
        .flatten();
    let write_tools = allowed_sim_write_tools(registry);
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
        .with_sim_ticket(Some(failed_sim_ticket_id.to_owned()))
        .with_tools(schemas.clone());
    let prerequisites = match run_terminal_requester_turns(
        registry,
        &repo_root,
        &RequesterTurnSpec {
            system_prompt: PREREQUISITE_DISCOVERY_SYSTEM_PROMPT,
            user_prompt: &user_prompt,
            schemas: &schemas,
            terminal_tool_name: "add_prerequisites",
        },
        parse_and_validate_prerequisites,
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

/// Runtime requester interface invoked by the server event loop during Mikado `Planning` and `DiscoveringPrerequisites`.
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
        failed_sim_ticket_id: &str,
    ) -> Result<PrerequisiteDiscoveryOutput, AgentError>;
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use droska_infer::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
    use droska_protocol::{
        MikadoCreateGoalArgs, SimMarkExecutedArgs, SimMarkRevertedArgs, SimRequestRevertArgs,
        SimStatus,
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
        assert!(names.contains(&"open_sim_ticket"));
        assert!(!names.contains(&"bash"));

        let open_schema = schemas
            .iter()
            .find(|s| s["function"]["name"] == "open_sim_ticket")
            .unwrap();
        let enum_vals: Vec<&str> = open_schema["function"]["parameters"]["properties"]["tool"]
            ["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(enum_vals.contains(&"create_single_shot_wizard_tool"));
        assert!(enum_vals.contains(&"create_multi_shot_wizard_tool"));
        assert!(enum_vals.contains(&"delete_lines"));
        assert!(enum_vals.contains(&"touch_file"));
        assert!(!enum_vals.contains(&"bash"));
    }

    #[test]
    fn requester_inspects_read_only_and_opens_sim_ticket_for_mikado_goal() {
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
                "open_sim_ticket",
                serde_json::json!({
                    "subject": "Create empty AGENTS.md",
                    "rationale": "Attempt solving Mikado goal directly via touch_file.",
                    "tool": "touch_file",
                    "args": { "path": "AGENTS.md" },
                    "predicted_outcome": "AGENTS.md exists as an empty file."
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

        assert_eq!(out.ticket.status, SimStatus::Open);
        assert_eq!(out.ticket.actor, Actor::Agent);
        let tc = out.ticket.tool_call.as_ref().unwrap();
        assert_eq!(tc.tool, "touch_file");
        assert_eq!(tc.args, serde_json::json!({ "path": "AGENTS.md" }));
        assert_eq!(
            out.graph.loop_state,
            MikadoLoopState::Experimenting {
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id,
                sim_ticket_id: out.ticket.id,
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
            "open_sim_ticket",
            serde_json::json!({
                "subject": "Create empty AGENTS.md",
                "rationale": "Finish cleanly after inspection budget refusal.",
                "tool": "touch_file",
                "args": { "path": "AGENTS.md" },
                "predicted_outcome": "AGENTS.md exists as an empty file."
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

        assert_eq!(out.ticket.status, SimStatus::Open);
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
                "open_sim_ticket",
                serde_json::json!({
                    "subject": "Create CLI option wizard with bad allowed_tools",
                    "rationale": "Test validation before opening ticket.",
                    "tool": "create_multi_shot_wizard_tool",
                    "args": {
                        "name": "add_cli_flag",
                        "description": "Add a flag to droska CLI.",
                        "parameters": {
                            "type": "object",
                            "properties": { "flag": { "type": "string" } },
                            "required": ["flag"]
                        },
                        "allowed_tools": ["nonexistent_tool"],
                        "instructions": "Inspect CLI and add the flag."
                    },
                    "predicted_outcome": "Wizard module created."
                }),
            ),
            resp_call(
                "open_sim_ticket",
                serde_json::json!({
                    "subject": "Create CLI option wizard",
                    "rationale": "Use valid allowed_tools.",
                    "tool": "create_multi_shot_wizard_tool",
                    "args": {
                        "name": "add_cli_flag",
                        "description": "Add a flag to droska CLI.",
                        "parameters": {
                            "type": "object",
                            "properties": { "flag": { "type": "string" } },
                            "required": ["flag"]
                        },
                        "allowed_tools": ["read_file", "bash"],
                        "instructions": "Inspect CLI and add the flag."
                    },
                    "predicted_outcome": "Wizard module add_cli_flag.rs is created."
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
            "create_multi_shot_wizard_tool"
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
                "open_sim_ticket",
                serde_json::json!({
                    "subject": "Delete line via bash",
                    "rationale": "Try raw bash.",
                    "tool": "bash",
                    "args": { "command": "sed -i '2d' notes.txt", "cwd": ".", "timeout_ms": 5000 },
                    "predicted_outcome": "Line 2 removed"
                }),
            ),
            resp_call(
                "open_sim_ticket",
                serde_json::json!({
                    "subject": "Delete line 2 in notes.txt",
                    "rationale": "Use delete_lines Wizard tool instead of bash.",
                    "tool": "delete_lines",
                    "args": { "path": "notes.txt", "start_line": 2, "end_line": 2 },
                    "predicted_outcome": "Line 2 is removed from notes.txt"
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
                    "open_sim_ticket",
                    serde_json::json!({
                        "subject": "Incomplete args",
                        "rationale": "Missing end_line.",
                        "tool": "delete_lines",
                        "args": { "path": "notes.txt", "start_line": 1 },
                        "predicted_outcome": "Fails validation"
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
                tool_call: Some(SimToolCall {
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
        let sim_id = started.ticket.id;

        let _ = sim::dispatch(
            Role::ToolExecutor,
            &SimAction::MarkExecuted(SimMarkExecutedArgs {
                root: root.clone(),
                id: sim_id.clone(),
                execution_summary: "Ran touch_file goal.txt".to_owned(),
            }),
        )
        .unwrap();
        let _ = sim::dispatch(
            Role::Verifier,
            &SimAction::RequestRevert(SimRequestRevertArgs {
                root: root.clone(),
                id: sim_id.clone(),
                observed_outcome: "Verification failed because prereq_a.txt and prereq_b.txt do not exist.".to_owned(),
                failure_hypothesis: "Create prereq_a.txt and prereq_b.txt as prerequisites first.".to_owned(),
            }),
        )
        .unwrap();
        let _ = sim::dispatch(
            Role::ToolExecutor,
            &SimAction::MarkReverted(SimMarkRevertedArgs {
                root,
                id: sim_id.clone(),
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
                failed_sim_ticket_id: sim_id.clone(),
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
        (refreshed, sim_id)
    }

    #[test]
    fn prerequisite_discovery_schemas_expose_read_only_tools_and_add_prerequisites() {
        let reg = ToolRegistry::with_builtin_tools(None);
        let schemas = prerequisite_discovery_tool_schemas(&reg);
        let names: Vec<&str> = schemas
            .iter()
            .filter_map(|s| s["function"]["name"].as_str())
            .collect();

        for ro in ["grep", "list_dir", "read_file", "recursive_grep"] {
            assert!(names.contains(&ro), "missing read-only tool {ro}");
        }
        assert!(names.contains(&"add_prerequisites"));
        assert!(!names.contains(&"bash"));
        assert!(!names.contains(&"open_sim_ticket"));

        let add_schema = schemas
            .iter()
            .find(|s| s["function"]["name"] == "add_prerequisites")
            .unwrap();
        assert_eq!(
            add_schema["function"]["parameters"]["required"],
            serde_json::json!(["prerequisites"])
        );
        assert!(PREREQUISITE_DISCOVERY_SYSTEM_PROMPT.contains("empirically observed"));
        let prereqs_desc = add_schema["function"]["parameters"]["properties"]["prerequisites"]
            ["description"]
            .as_str()
            .unwrap();
        assert!(!prereqs_desc.contains("Ordered list of smaller prerequisite steps"));
    }

    #[test]
    fn prerequisite_discovery_reads_reverted_ticket_and_adds_mikado_nodes() {
        let dir = temp_git_repo("discover-prereqs");
        let (goal, sim_id) = setup_discovering_goal(&dir);
        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call(
                "read_file",
                serde_json::json!({
                    "path": dir.join("notes.txt").to_string_lossy()
                }),
            ),
            resp_call(
                "add_prerequisites",
                serde_json::json!({
                    "prerequisites": [
                        { "description": "Create prereq_a.txt" },
                        { "description": "Create prereq_b.txt" }
                    ]
                }),
            ),
        ]);

        let out = run_prerequisite_discovery_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &sim_id,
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
    fn prerequisite_discovery_rejects_empty_prerequisites_and_self_corrects() {
        let dir = temp_git_repo("discover-self-correct");
        let (goal, sim_id) = setup_discovering_goal(&dir);
        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call(
                "add_prerequisites",
                serde_json::json!({
                    "prerequisites": []
                }),
            ),
            resp_call(
                "add_prerequisites",
                serde_json::json!({
                    "prerequisites": [
                        { "description": "Create prereq_a.txt" }
                    ]
                }),
            ),
        ]);

        let out = run_prerequisite_discovery_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &sim_id,
            &mut backend,
            &mut |_| {},
        )
        .unwrap();

        assert_eq!(out.added_count, 1);
        assert_eq!(backend.seen_tool_outputs.len(), 1);
        assert!(backend.seen_tool_outputs[0].contains("must be a non-empty array"));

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
                "open_sim_ticket",
                serde_json::json!({
                    "subject": "Create AGENTS.md",
                    "rationale": "Direct attempt via touch_file.",
                    "tool": "touch_file",
                    "args": { "path": "AGENTS.md" },
                    "predicted_outcome": "AGENTS.md exists cleanly."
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
        assert!(backend.seen_user_prompts[1].contains("open_sim_ticket"));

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
                tool_call: Some(SimToolCall {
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
        let sim_id = started.ticket.id;

        fs::write(dir.join("broken_draft.txt"), "compile error marker\n").unwrap();
        sim::commit_action(&dir, &sim_id).unwrap();
        sim::dispatch(
            Role::ToolExecutor,
            &SimAction::MarkExecuted(SimMarkExecutedArgs {
                root: root.clone(),
                id: sim_id.clone(),
                execution_summary: "Wrote broken_draft.txt".to_owned(),
            }),
        )
        .unwrap();
        sim::dispatch(
            Role::Verifier,
            &SimAction::RequestRevert(SimRequestRevertArgs {
                root,
                id: sim_id.clone(),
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
                "add_prerequisites",
                serde_json::json!({
                    "prerequisites": [
                        { "description": "Fix prerequisite before retry" }
                    ]
                }),
            ),
        ]);

        let out = run_prerequisite_discovery_with_backend(
            &reg,
            &dir,
            &goal.goal_id,
            &goal.goal_id,
            &sim_id,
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
            resp_call("open_sim_ticet", serde_json::json!({})),
            resp_call(
                "open_sim_ticket",
                serde_json::json!({
                    "subject": "Create empty AGENTS.md",
                    "rationale": "Retry with exact tool name from hint.",
                    "tool": "touch_file",
                    "args": { "path": "AGENTS.md" },
                    "predicted_outcome": "AGENTS.md exists."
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

        assert_eq!(out.ticket.status, SimStatus::Open);
        assert!(backend.seen_tool_outputs[0].contains("open_sim_ticket"));
        assert!(backend.seen_tool_outputs[0].contains("<parameter=KEY>"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requester_respects_droska_yml_allowlist_and_blocks_hidden_tools() {
        let dir = temp_git_repo("droska-yml-req");
        fs::write(
            dir.join(".droska.yml"),
            "tools:\n  - list_dir\n  - read_file\n  - edit_file\n  - write_file\n  - sim\n  - python\n",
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
            vec!["list_dir", "read_file", "open_sim_ticket"]
        );
        let write_names: Vec<String> = allowed_sim_write_tools(&reg)
            .into_iter()
            .map(|d| d.name)
            .collect();
        assert_eq!(write_names, vec!["edit_file", "write_file"]);

        let mut backend = ScriptedRequesterBackend::new(vec![
            resp_call("rust__diagnostics", serde_json::json!({ "root": dir.to_string_lossy() })),
            resp_call(
                "open_sim_ticket",
                serde_json::json!({
                    "subject": "Edit solution.py",
                    "rationale": "Direct edit.",
                    "tool": "edit_file",
                    "args": { "path": "README.md", "old_text": "hello", "new_text": "world" },
                    "predicted_outcome": "README updated."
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
        assert_eq!(out.ticket.status, SimStatus::Open);
        assert!(!backend.seen_user_prompts[0].contains("rust__diagnostics"));
        assert!(!backend.seen_user_prompts[0].contains("All Registered Tools"));
        assert!(backend.seen_tool_outputs[0].contains("open_sim_ticket"));
        assert!(backend.seen_tool_outputs[0].contains("not_found") || backend.seen_tool_outputs[0].contains("unknown tool"));

        let _ = fs::remove_dir_all(&dir);
    }
}
