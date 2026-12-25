use std::path::{Path, PathBuf};
use std::sync::Arc;

use droska_infer_proto::tokenizer::ReasoningEffort;
use droska_protocol::{
    Actor, MikadoAction, MikadoGetArgs, MikadoListArgs, MikadoLoopState, MikadoOutput, Role,
    TicketAction, TicketGetArgs, TicketKeepArgs, TicketListArgs, TicketOutput, TicketRequestRevertArgs, TicketStatus,
    Ticket, ToolErrorCode, TranscriptOutcome,
};
use droska_store::mikado;
use droska_store::ticket::{self, ActionDiff};
use droska_tools::{DEFAULT_BASH_TIMEOUT_MS, ToolRegistry};

use crate::backend::{
    AgentWizardExecutor, BackendProvider, ChatBackend, RemoteQwen4ChatBackend, ToolResultMessage,
    format_missing_param_prefix_lines, format_tool_schema_correction_hint, log_tool_result,
    missing_tool_prefix_diagnostic, require_non_blank_str, schema_tool_names,
    tool_descriptor_to_schema, truncate_utf8, truncate_with_marker, unknown_tool_hint,
};
use crate::error::AgentError;
use crate::openai::{OpenAiChatBackend, OpenAiClient, OpenAiConfig};
use crate::shared_model::SharedQwen4;
use crate::transcript_recorder::TranscriptRecorder;
use crate::executor::finalize_revert;

pub const DEFAULT_VERIFIER_MAX_TURNS: usize = 16;
pub const VERIFIER_MAX_TOOL_TURNS: usize = 12;
const MAX_NO_TOOL_NUDGES: usize = 2;
const MAX_DIFF_BYTES: usize = 16 * 1024;
const MAX_TOOL_OUTPUT_BYTES: usize = 24 * 1024;

pub const VERIFIER_SYSTEM_PROMPT: &str = "\
You are the Verifier for a droska ticket. \
Inspect the ticket, execution summary, and git action diff, then verify whether the Predicted Outcome actually holds cleanly with no unintended side effects. \
You have read-only workspace tools as well as `bash` to run tests or the application under development. Prefer dedicated read-only test/diagnostic tools in your tool list when available instead of spelling out long `bash` commands. \
CRITICAL: Keep the source directory clean — do NOT create, edit, delete, or commit tracked or non-gitignored files. If any source or non-ignored file is left dirty or git HEAD changes when review finishes, the review and ticket are invalidated and reverted automatically. \
When an **Active Mikado Node Objective** is provided, emitting `keep` marks that Mikado node **Done**. Emit `keep` ONLY if BOTH the ticket's `Predicted Outcome` holds cleanly AND the **Active Mikado Node Objective** itself is completely satisfied — do NOT `keep` a narrowed/partial change that leaves required parts of that node undone (for example, removing a module declaration while leaving a file that the node requires removed on disk). If the Active Mikado Node Objective is only partially satisfied, emit `revert` with a concrete `failure_hypothesis` explaining what remains unsatisfied so the Requester can discover the missing prerequisite. When the active node is a prerequisite child of a larger Goal, judge completion against the **Active Mikado Node Objective**, not the overarching Goal. \
Keep verification focused (you have a strict tool turn budget) and emit `keep` or `revert` as soon as you have verified the Predicted Outcome. \
When you finish verifying, emit strictly one verdict tool call: `keep` (if the predicted outcome holds cleanly) or `revert` (if it failed or had side effects).";

/// Active Mikado node context attached to a ticket being verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MikadoVerificationContext {
    pub goal_id: String,
    pub goal_description: String,
    pub node_id: String,
    pub node_description: String,
    pub parent_description: Option<String>,
}

/// Configuration for running one Verifier cycle.
#[derive(Debug, Clone)]
pub struct VerifierConfig {
    pub root: PathBuf,
    pub ticket_id: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub openai: Option<OpenAiConfig>,
    pub reasoning_effort: ReasoningEffort,
    pub max_tokens: usize,
    pub temperature: Option<f32>,
}

/// Outcome produced after verifying one `awaiting_verification` ticket.
#[derive(Debug, Clone)]
pub enum VerificationOutcome {
    Kept {
        ticket: Ticket,
        turns: usize,
    },
    RevertRequested {
        ticket: Ticket,
        turns: usize,
    },
    InvalidatedAndRevertRequested {
        ticket: Ticket,
        dirty_status: String,
        turns: usize,
    },
    Reverted {
        ticket: Ticket,
        revert_summary: String,
        turns: usize,
    },
    InvalidatedAndReverted {
        ticket: Ticket,
        dirty_status: String,
        revert_summary: String,
        turns: usize,
    },
}

/// Build the tool schemas exposed to the Reviewer (`Verifier` tools from `registry` + `keep` / `revert`).
pub fn verifier_tool_schemas(registry: &ToolRegistry) -> Vec<serde_json::Value> {
    let mut tools = Vec::new();

    for desc in registry.descriptors_for_role(Role::Verifier) {
        if desc.name == "bash" {
            continue;
        }
        tools.push(tool_descriptor_to_schema(&desc));
    }

    tools.push(serde_json::json!({
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command to verify tests or run the application. Do NOT modify, create, or delete tracked or non-gitignored workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute."
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Optional working directory (defaults to the ticket root)."
                    }
                },
                "required": ["command"]
            }
        }
    }));

    tools.push(serde_json::json!({
        "type": "function",
        "function": {
            "name": "keep",
            "description": "Terminal verdict: accept the executed ticket because its Predicted Outcome was verified cleanly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "observed_outcome": {
                        "type": "string",
                        "description": "Objective summary of what checks ran and what was observed."
                    }
                },
                "required": ["observed_outcome"]
            }
        }
    }));

    tools.push(serde_json::json!({
        "type": "function",
        "function": {
            "name": "revert",
            "description": "Terminal verdict: reject the executed ticket and revert its action commit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "observed_outcome": {
                        "type": "string",
                        "description": "Objective summary of what actually happened or failed."
                    },
                    "failure_hypothesis": {
                        "type": "string",
                        "description": "Hypothesis explaining why the action failed and what to change on retry."
                    }
                },
                "required": ["observed_outcome", "failure_hypothesis"]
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

fn resolve_active_mikado_context(
    root_str: &str,
    ticket_id: &str,
) -> Result<Option<MikadoVerificationContext>, AgentError> {
    let list = match mikado::dispatch(
        Role::Verifier,
        &MikadoAction::List(MikadoListArgs {
            root: root_str.to_owned(),
        }),
    )? {
        MikadoOutput::List(list) => list,
        other => unreachable!("unexpected Mikado List output: {other:?}"),
    };

    let Some((goal_id, node_id)) = list.goals.into_iter().find_map(|goal| {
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
    }) else {
        return Ok(None);
    };

    let graph = match mikado::dispatch(
        Role::Verifier,
        &MikadoAction::Get(MikadoGetArgs {
            root: root_str.to_owned(),
            goal_id: goal_id.clone(),
        }),
    )? {
        MikadoOutput::Get(g) => g,
        other => unreachable!("unexpected Mikado Get output: {other:?}"),
    };

    let goal_node = graph
        .nodes
        .iter()
        .find(|n| n.id == goal_id)
        .ok_or_else(|| {
            AgentError::ContractViolation(format!("Mikado goal node {goal_id} not found"))
        })?;
    let active_node = graph
        .nodes
        .iter()
        .find(|n| n.id == node_id)
        .ok_or_else(|| {
            AgentError::ContractViolation(format!(
                "Mikado node {node_id} not found in goal {goal_id}"
            ))
        })?;
    let parent_description = active_node.parent_id.as_deref().and_then(|pid| {
        if pid == goal_id {
            None
        } else {
            graph
                .nodes
                .iter()
                .find(|n| n.id == pid)
                .map(|n| n.description.clone())
        }
    });

    Ok(Some(MikadoVerificationContext {
        goal_id,
        goal_description: goal_node.description.clone(),
        node_id,
        node_description: active_node.description.clone(),
        parent_description,
    }))
}

/// Build the user prompt delivering the ticket, execution summary, and git action diff.
pub fn build_verifier_user_prompt(
    root: &str,
    ticket: &Ticket,
    diff: &ActionDiff,
    mikado: Option<&MikadoVerificationContext>,
) -> String {
    let mikado_block = match mikado {
        Some(ctx) if ctx.node_id == ctx.goal_id => {
            format!(
                "Mikado Context (root goal — emitting `keep` marks the entire goal Done):\n\
                 Active Mikado Node Objective ({}):\n\
                 {}\n\n",
                ctx.node_id, ctx.node_description
            )
        }
        Some(ctx) => {
            let parent_line = match &ctx.parent_description {
                Some(desc) => format!("Parent Node: {}\n", node_summary(desc)),
                None => String::new(),
            };
            format!(
                "Mikado Context (prerequisite node — emitting `keep` marks this prerequisite Done; judge completion against this node's objective, not the overarching goal):\n\
                 Overarching Goal ({}): {}\n\
                 {parent_line}\
                 Active Mikado Node Objective ({}):\n\
                 {}\n\n",
                ctx.goal_id,
                node_summary(&ctx.goal_description),
                ctx.node_id,
                ctx.node_description
            )
        }
        None => String::new(),
    };

    let tool_call_block = match &ticket.tool_call {
        Some(tc) => {
            let args_json =
                serde_json::to_string_pretty(&tc.args).unwrap_or_else(|_| tc.args.to_string());
            format!("\n\nTool Call ({}):\n{args_json}", tc.tool)
        }
        None => String::new(),
    };

    let execution_summary = ticket
        .execution_summary
        .as_deref()
        .unwrap_or("_(missing execution summary)_");

    let diff_stat = if diff.diff_stat.trim().is_empty() {
        "_(no file changes)_"
    } else {
        diff.diff_stat.as_str()
    };

    let diff_body = if diff.patch.trim().is_empty() {
        "_(empty diff)_".to_owned()
    } else {
        let (slice, truncated) = truncate_utf8(&diff.patch, MAX_DIFF_BYTES);
        if truncated {
            format!("{slice}\n... (diff truncated at {MAX_DIFF_BYTES} bytes)")
        } else {
            slice.to_owned()
        }
    };

    format!(
        "Working directory: {root}\n\n\
         {mikado_block}\
         Ticket ID: {}\n\
         Subject: {}\n\n\
         Rationale:\n{}{tool_call_block}\n\n\
         Predicted Outcome:\n{}\n\n\
         Execution Summary:\n{execution_summary}\n\n\
         Action Diff Stat ({}..{}):\n{diff_stat}\n\n\
         Action Diff:\n{diff_body}",
        ticket.id,
        ticket.subject,
        ticket.rationale,
        ticket.predicted_outcome,
        diff.open_commit,
        diff.action_commit,
    )
}

enum Verdict {
    Keep {
        observed_outcome: String,
    },
    Revert {
        observed_outcome: String,
        failure_hypothesis: String,
    },
}

fn parse_verdict_call(call: &droska_infer_proto::tokenizer::ToolCall) -> Result<Option<Verdict>, AgentError> {
    match call.name.as_str() {
        "keep" => {
            let obj = call.arguments.as_object().ok_or_else(|| {
                AgentError::ContractViolation("keep call arguments must be a JSON object".to_owned())
            })?;
            Ok(Some(Verdict::Keep {
                observed_outcome: require_non_blank_str(obj, "keep call", "observed_outcome")?,
            }))
        }
        "revert" => {
            let obj = call.arguments.as_object().ok_or_else(|| {
                AgentError::ContractViolation(
                    "revert call arguments must be a JSON object".to_owned(),
                )
            })?;
            Ok(Some(Verdict::Revert {
                observed_outcome: require_non_blank_str(obj, "revert call", "observed_outcome")?,
                failure_hypothesis: require_non_blank_str(
                    obj,
                    "revert call",
                    "failure_hypothesis",
                )?,
            }))
        }
        _ => Ok(None),
    }
}

fn select_verify_ticket(root: &str, ticket_id: Option<&str>) -> Result<Ticket, AgentError> {
    if let Some(id) = ticket_id {
        let ticket = match ticket::dispatch(
            Role::Verifier,
            &TicketAction::Get(TicketGetArgs {
                root: root.to_owned(),
                id: id.to_owned(),
            }),
        )? {
            TicketOutput::Get(t) => t,
            other => unreachable!("unexpected Get output: {other:?}"),
        };
        if ticket.status != TicketStatus::AwaitingVerification {
            return Err(AgentError::ContractViolation(format!(
                "ticket {} has status {:?}; Verifier handles only awaiting_verification",
                ticket.id, ticket.status
            )));
        }
        return Ok(ticket);
    }

    match ticket::dispatch(
        Role::Verifier,
        &TicketAction::List(TicketListArgs {
            root: root.to_owned(),
            status: Some(TicketStatus::AwaitingVerification),
            subject: None,
            actor: None,
            query: None,
        }),
    )? {
        TicketOutput::List(out) => out.tickets.into_iter().next().ok_or_else(|| {
            AgentError::InvalidArgs("no awaiting_verification tickets found".to_owned())
        }),
        other => unreachable!("unexpected List output: {other:?}"),
    }
}

struct PreparedReview {
    repo_root: PathBuf,
    root_str: String,
    ticket: Ticket,
    diff: ActionDiff,
    mikado: Option<MikadoVerificationContext>,
}

fn prepare_review_inputs(root: &Path, ticket_id: Option<&str>) -> Result<PreparedReview, AgentError> {
    let root_str = root.to_string_lossy().into_owned();
    let repo_root = ticket::resolve_git_root(root)?;
    let ticket = select_verify_ticket(&root_str, ticket_id)?;
    let dirty = ticket::worktree_status(&repo_root)?;
    if !dirty.is_empty() {
        return Err(AgentError::ContractViolation(format!(
            "working tree is dirty before starting review:\n{dirty}"
        )));
    }
    let diff = ticket::action_diff(&repo_root, &ticket.id)?;
    let mikado = resolve_active_mikado_context(&root_str, &ticket.id)?;
    Ok(PreparedReview {
        repo_root,
        root_str,
        ticket,
        diff,
        mikado,
    })
}

/// Attach an urgent final-turn warning onto a JSON object tool result payload.
pub(crate) fn attach_final_turn_warning(payload: &mut serde_json::Value, warning: String) {
    payload
        .as_object_mut()
        .expect("tool result payload must be a JSON object")
        .insert("final_turn_warning".to_owned(), serde_json::Value::String(warning));
}

/// Build a compact JSON error payload refusing further tool execution once inspection budget is spent.
pub(crate) fn turn_budget_exhausted_result(tool_name: &str, message: String) -> serde_json::Value {
    serde_json::json!({
        "tool": tool_name,
        "status": "err",
        "error": {
            "code": "turn_budget_exhausted",
            "message": message,
        }
    })
}

fn invoke_review_tool(
    registry: &ToolRegistry,
    root_str: &str,
    allowed_tools: &[String],
    schemas: &[serde_json::Value],
    call: &droska_infer_proto::tokenizer::ToolCall,
) -> serde_json::Value {
    let mut args = call.arguments.clone();
    if call.name == "bash"
        && let Some(obj) = args.as_object_mut()
    {
        let resolved_cwd = match obj.get("cwd").and_then(|v| v.as_str()).map(str::trim) {
            None | Some("") => root_str.to_owned(),
            Some(c) if Path::new(c).is_relative() => {
                Path::new(root_str).join(c).to_string_lossy().into_owned()
            }
            Some(c) => c.to_owned(),
        };
        obj.insert("cwd".to_owned(), serde_json::Value::String(resolved_cwd));
        if obj.get("timeout_ms").is_none_or(|v| v.is_null()) {
            obj.insert(
                "timeout_ms".to_owned(),
                serde_json::json!(DEFAULT_BASH_TIMEOUT_MS),
            );
        }
    }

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
    match registry.invoke_json_in(Role::Verifier, &call.name, args, Some(Path::new(root_str))) {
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

fn run_verifier_turns(
    registry: &ToolRegistry,
    prepared: &PreparedReview,
    backend: &mut dyn ChatBackend,
    recorder: &mut TranscriptRecorder,
    on_chunk: &mut dyn FnMut(&str),
) -> (Result<Verdict, AgentError>, usize) {
    let res = run_verifier_turns_inner(registry, prepared, backend, recorder, on_chunk);
    recorder.set_token_trace(backend.take_token_trace());
    res
}

fn run_verifier_turns_inner(
    registry: &ToolRegistry,
    prepared: &PreparedReview,
    backend: &mut dyn ChatBackend,
    recorder: &mut TranscriptRecorder,
    on_chunk: &mut dyn FnMut(&str),
) -> (Result<Verdict, AgentError>, usize) {
    let root_str = prepared.root_str.as_str();
    let tools = verifier_tool_schemas(registry);
    recorder.set_tools(tools.clone());
    let allowed_tools = schema_tool_names(&tools);
    let user_prompt = build_verifier_user_prompt(
        root_str,
        &prepared.ticket,
        &prepared.diff,
        prepared.mikado.as_ref(),
    );

    recorder.push_system(VERIFIER_SYSTEM_PROMPT);
    recorder.push_user(&user_prompt);
    let mut parsed = match backend.start_turn(VERIFIER_SYSTEM_PROMPT, &user_prompt, &tools, on_chunk) {
        Ok(resp) => {
            recorder.push_assistant_parsed(&resp);
            resp
        }
        Err(err) => return (Err(err), 1),
    };

    let mut no_tool_nudges = 0usize;
    for turn in 1..=DEFAULT_VERIFIER_MAX_TURNS {
        if parsed.tool_calls.is_empty() {
            if turn < DEFAULT_VERIFIER_MAX_TURNS && no_tool_nudges < MAX_NO_TOOL_NUDGES {
                no_tool_nudges += 1;
                let nudge = "You did not emit any tool call. Either invoke a verification tool (such as `bash`, `read_file`, or `git__diff`) or finish by calling strictly one verdict tool: `keep` or `revert`.";
                recorder.push_user(nudge);
                parsed = match backend.continue_with_user_message(nudge, on_chunk) {
                    Ok(resp) => {
                        recorder.push_assistant_parsed(&resp);
                        resp
                    }
                    Err(err) => return (Err(err), turn + 1),
                };
                continue;
            }
            return (
                Err(AgentError::ContractViolation(
                    "Verifier stopped without emitting a tool call or keep/revert verdict"
                        .to_owned(),
                )),
                turn,
            );
        }
        no_tool_nudges = 0;

        let mut verdicts = Vec::new();
        let mut tool_calls = Vec::new();
        let mut verdict_errors: Vec<ToolResultMessage> = Vec::new();
        for call in &parsed.tool_calls {
            match parse_verdict_call(call) {
                Ok(Some(v)) => verdicts.push(v),
                Ok(None) => tool_calls.push(call),
                Err(err) => {
                    if turn == DEFAULT_VERIFIER_MAX_TURNS {
                        return (Err(err), turn);
                    }
                    let prefix_notes =
                        format_missing_param_prefix_lines(&call.name, &call.arguments, &tools);
                    let mut err_msg = err.to_string();
                    if !prefix_notes.is_empty() {
                        err_msg.push_str(&format!("; {}", prefix_notes.join("; ")));
                    }
                    let err_val = serde_json::json!({
                        "tool": call.name,
                        "status": "err",
                        "error": err_msg,
                        "hint": format_tool_schema_correction_hint(&call.name, &call.arguments, &tools),
                    });
                    log_tool_result("review", &call.name, &err_val);
                    let content = err_val.to_string();
                    recorder.push_tool_result(&call.name, call.id.clone(), content.clone(), None);
                    verdict_errors.push(ToolResultMessage {
                        call_id: call.id.clone(),
                        content,
                    });
                }
            }
        }

        if !verdict_errors.is_empty() && verdicts.is_empty() && tool_calls.is_empty() {
            parsed = match backend.continue_with_tool_results(&verdict_errors, on_chunk) {
                Ok(resp) => {
                    recorder.push_assistant_parsed(&resp);
                    resp
                }
                Err(err) => return (Err(err), turn + 1),
            };
            continue;
        }

        if verdicts.len() > 1 {
            return (
                Err(AgentError::ContractViolation(format!(
                    "Verifier emitted {} verdict calls in one turn; expected strictly 1",
                    verdicts.len()
                ))),
                turn,
            );
        }

        if let Some(verdict) = verdicts.pop() {
            if !tool_calls.is_empty() {
                return (
                    Err(AgentError::ContractViolation(
                        "Verifier cannot mix workspace tool calls with terminal keep/revert verdict in one turn"
                            .to_owned(),
                    )),
                    turn,
                );
            }
            return (Ok(verdict), turn);
        }

        if turn == DEFAULT_VERIFIER_MAX_TURNS {
            return (
                Err(AgentError::ContractViolation(format!(
                    "Verifier exceeded {DEFAULT_VERIFIER_MAX_TURNS} turns without calling keep or revert"
                ))),
                turn,
            );
        }

        let tool_names: Vec<&str> = tool_calls.iter().map(|c| c.name.as_str()).collect();
        let mut results = Vec::with_capacity(tool_calls.len());
        if turn > VERIFIER_MAX_TOOL_TURNS {
            eprintln!(
                "[review] tool budget exhausted on turn {turn}/{DEFAULT_VERIFIER_MAX_TURNS}; refusing tool(s): {}",
                tool_names.join(", ")
            );
            for call in tool_calls {
                let val = turn_budget_exhausted_result(
                    &call.name,
                    format!(
                        "Verification tool budget exhausted (turn {turn}/{DEFAULT_VERIFIER_MAX_TURNS}). Do NOT call workspace tools again; emit `keep` or `revert` immediately."
                    ),
                );
                log_tool_result("review", &call.name, &val);
                let raw_content = match serde_json::to_string_pretty(&val) {
                    Ok(s) => s,
                    Err(err) => return (Err(err.into()), turn),
                };
                let content = truncate_with_marker(raw_content, MAX_TOOL_OUTPUT_BYTES);
                recorder.push_tool_result(&call.name, call.id.clone(), content.clone(), None);
                results.push(ToolResultMessage {
                    call_id: call.id.clone(),
                    content,
                });
            }
        } else {
            eprintln!("[review] executing tool(s): {}", tool_names.join(", "));
            for call in tool_calls {
                let mut val =
                    invoke_review_tool(registry, root_str, &allowed_tools, &tools, call);
                if turn == VERIFIER_MAX_TOOL_TURNS {
                    attach_final_turn_warning(
                        &mut val,
                        format!(
                            "Verification tool budget reached ({VERIFIER_MAX_TOOL_TURNS}/{VERIFIER_MAX_TOOL_TURNS}): do NOT call more workspace tools. Emit `keep` or `revert` on the next turn."
                        ),
                    );
                }
                log_tool_result("review", &call.name, &val);
                let raw_content = match serde_json::to_string_pretty(&val) {
                    Ok(s) => s,
                    Err(err) => return (Err(err.into()), turn),
                };
                let content = truncate_with_marker(raw_content, MAX_TOOL_OUTPUT_BYTES);
                recorder.push_tool_result(&call.name, call.id.clone(), content.clone(), None);
                results.push(ToolResultMessage {
                    call_id: call.id.clone(),
                    content,
                });
            }
        }

        parsed = match backend.continue_with_tool_results(&results, on_chunk) {
            Ok(resp) => {
                recorder.push_assistant_parsed(&resp);
                resp
            }
            Err(err) => return (Err(err), turn + 1),
        };
    }

    unreachable!("review turn loop always returns within 1..=DEFAULT_VERIFIER_MAX_TURNS")
}

fn invalidate_and_revert(
    repo_root: &Path,
    root_str: &str,
    ticket_id: &str,
    dirty_status: String,
    turns: usize,
    auto_finalize_revert: bool,
) -> Result<VerificationOutcome, AgentError> {
    // Restore clean worktree before recording revert request so subsequent git/ticket operations succeed.
    ticket::reset_worktree(repo_root)?;

    let observed_outcome = format!(
        "Review invalidated: source directory was modified during review:\n{dirty_status}"
    );
    let failure_hypothesis =
        "Review execution mutated tracked or untracked workspace files outside .gitignore, invalidating the review and ticket."
            .to_owned();

    let requested = match ticket::dispatch(
        Role::Verifier,
        &TicketAction::RequestRevert(TicketRequestRevertArgs {
            root: root_str.to_owned(),
            id: ticket_id.to_owned(),
            observed_outcome,
            failure_hypothesis,
        }),
    )? {
        TicketOutput::RequestRevert(t) => t,
        other => unreachable!("unexpected RequestRevert output: {other:?}"),
    };

    if auto_finalize_revert {
        let (reverted, revert_summary) = finalize_revert(repo_root, root_str, ticket_id)?;
        Ok(VerificationOutcome::InvalidatedAndReverted {
            ticket: reverted,
            dirty_status,
            revert_summary,
            turns,
        })
    } else {
        Ok(VerificationOutcome::InvalidatedAndRevertRequested {
            ticket: requested,
            dirty_status,
            turns,
        })
    }
}

fn drive_review_with_prepared(
    registry: &ToolRegistry,
    prepared: &PreparedReview,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
    auto_finalize_revert: bool,
) -> Result<VerificationOutcome, AgentError> {
    let repo_root = prepared.repo_root.as_path();
    let root_str = prepared.root_str.as_str();
    let ticket = &prepared.ticket;
    let mut recorder = TranscriptRecorder::new(Role::Verifier, "verify")
        .with_mikado(
            prepared.mikado.as_ref().map(|m| m.goal_id.clone()),
            prepared.mikado.as_ref().map(|m| m.node_id.clone()),
        )
        .with_ticket(Some(ticket.id.clone()));
    let head_before = ticket::head_sha(repo_root)?;
    let (verdict_res, turns) = run_verifier_turns(
        registry,
        prepared,
        backend,
        &mut recorder,
        on_chunk,
    );

    // Always inspect git status and HEAD after review execution before accepting any verdict.
    let head_after = ticket::head_sha(repo_root)?;
    let dirty_after = ticket::worktree_status(repo_root)?;
    if head_after != head_before || !dirty_after.is_empty() {
        let reason = if head_after != head_before {
            let _ = ticket::reset_to_commit(repo_root, &head_before);
            format!(
                "git HEAD moved during review ({head_before} -> {head_after}){}",
                if dirty_after.is_empty() {
                    String::new()
                } else {
                    format!("\n{dirty_after}")
                }
            )
        } else {
            dirty_after
        };
        let out = invalidate_and_revert(
            repo_root,
            root_str,
            &ticket.id,
            reason,
            turns,
            auto_finalize_revert,
        );
        recorder.finish_and_record(
            repo_root,
            TranscriptOutcome::Failed,
            Some("review invalidated: repository state modified".to_owned()),
        );
        return out;
    }

    let verdict = match verdict_res {
        Ok(v) => v,
        Err(err) => {
            recorder.finish_and_record(repo_root, TranscriptOutcome::Failed, Some(err.to_string()));
            return Err(err);
        }
    };
    let res: Result<VerificationOutcome, AgentError> = (|| match verdict {
        Verdict::Keep { observed_outcome } => {
            let kept = match ticket::dispatch(
                Role::Verifier,
                &TicketAction::Keep(TicketKeepArgs {
                    root: root_str.to_owned(),
                    id: ticket.id.clone(),
                    observed_outcome,
                }),
            )? {
                TicketOutput::Keep(t) => t,
                other => unreachable!("unexpected Keep output: {other:?}"),
            };
            Ok(VerificationOutcome::Kept {
                ticket: kept,
                turns,
            })
        }
        Verdict::Revert {
            observed_outcome,
            failure_hypothesis,
        } => {
            let requested = match ticket::dispatch(
                Role::Verifier,
                &TicketAction::RequestRevert(TicketRequestRevertArgs {
                    root: root_str.to_owned(),
                    id: ticket.id.clone(),
                    observed_outcome,
                    failure_hypothesis,
                }),
            )? {
                TicketOutput::RequestRevert(t) => t,
                other => unreachable!("unexpected RequestRevert output: {other:?}"),
            };
            if auto_finalize_revert {
                let (reverted, revert_summary) = finalize_revert(repo_root, root_str, &ticket.id)?;
                Ok(VerificationOutcome::Reverted {
                    ticket: reverted,
                    revert_summary,
                    turns,
                })
            } else {
                Ok(VerificationOutcome::RevertRequested {
                    ticket: requested,
                    turns,
                })
            }
        }
    })();
    match &res {
        Ok(_) => recorder.finish_and_record(repo_root, TranscriptOutcome::Succeeded, None),
        Err(err) => {
            recorder.finish_and_record(repo_root, TranscriptOutcome::Failed, Some(err.to_string()))
        }
    }
    res
}

/// Drive a single Verifier cycle using an explicit [`ChatBackend`] (auto-finalizes reverts for CLI use).
pub fn run_verifier_with_backend(
    registry: &ToolRegistry,
    root: &Path,
    ticket_id: Option<&str>,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<VerificationOutcome, AgentError> {
    run_verifier_with_backend_opts(registry, root, ticket_id, backend, on_chunk, true)
}

/// Drive a single Verifier cycle for the event loop, leaving `RevertRequested -> Reverted` to the Tool Wizard phase.
pub fn run_verifier_for_event_loop_with_backend(
    registry: &ToolRegistry,
    root: &Path,
    ticket_id: Option<&str>,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<VerificationOutcome, AgentError> {
    run_verifier_with_backend_opts(registry, root, ticket_id, backend, on_chunk, false)
}

fn run_verifier_with_backend_opts(
    registry: &ToolRegistry,
    root: &Path,
    ticket_id: Option<&str>,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
    auto_finalize_revert: bool,
) -> Result<VerificationOutcome, AgentError> {
    let repo_root = ticket::resolve_git_root(root)?;
    let _lock = droska_store::repo_lock::lock_repo(&repo_root)?;
    let prepared = prepare_review_inputs(&repo_root, ticket_id)?;
    let outcome = drive_review_with_prepared(
        registry,
        &prepared,
        backend,
        on_chunk,
        auto_finalize_revert,
    )?;
    if matches!(&outcome, VerificationOutcome::Kept { ticket, .. } if ticket.verified_by != Some(Actor::Agent))
    {
        return Err(AgentError::ContractViolation(
            "kept ticket did not record agent verifier actor".to_owned(),
        ));
    }
    Ok(outcome)
}

/// Runtime reviewer interface invoked by the server event loop for `awaiting_verification` tickets.
pub trait TicketVerifier: Send + Sync {
    fn verify_ticket(&self, root: &Path, ticket_id: &str) -> Result<VerificationOutcome, AgentError>;
}

/// Drive a single Verifier cycle, validating ticket and clean tree before running local Qwen4 or OpenAI.
pub fn run_verifier(
    cfg: &VerifierConfig,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<VerificationOutcome, AgentError> {
    let repo_root = ticket::resolve_git_root(&cfg.root)?;
    let _lock = droska_store::repo_lock::lock_repo(&repo_root)?;
    let prepared = prepare_review_inputs(&repo_root, cfg.ticket_id.as_deref())?;
    let provider = match &cfg.openai {
        Some(oa_cfg) => BackendProvider::OpenAi {
            client: Arc::new(OpenAiClient::new(oa_cfg.clone())),
            max_tokens: Some(cfg.max_tokens),
            temperature: cfg.temperature,
        },
        None => BackendProvider::Qwen4 {
            model: Arc::new(SharedQwen4::new(cfg.model_dir.clone())),
            reasoning_effort: cfg.reasoning_effort,
            max_tokens: cfg.max_tokens,
            temperature: cfg.temperature,
        },
    };
    let registry = ToolRegistry::with_builtin_tools_for_repo(
        &prepared.repo_root,
        Some(Arc::new(AgentWizardExecutor::new(
            prepared.repo_root.clone(),
            provider.clone(),
        ))),
    )?;

    match &provider {
        BackendProvider::OpenAi {
            client,
            max_tokens,
            temperature,
        } => {
            let mut backend =
                OpenAiChatBackend::new(Arc::clone(client), *max_tokens, *temperature);
            drive_review_with_prepared(&registry, &prepared, &mut backend, on_chunk, true)
        }
        BackendProvider::Qwen4 {
            model,
            reasoning_effort,
            max_tokens,
            temperature,
        } => {
            let addr = model.get_or_start()?;
            let mut backend = RemoteQwen4ChatBackend::new(
                addr.to_owned(),
                *reasoning_effort,
                *max_tokens,
                *temperature,
            );
            drive_review_with_prepared(&registry, &prepared, &mut backend, on_chunk, true)
        }
        BackendProvider::Pi(_) => unreachable!("VerifierConfig never constructs BackendProvider::Pi"),
        BackendProvider::Qwen4Remote { .. } => {
            unreachable!("VerifierConfig never constructs BackendProvider::Qwen4Remote")
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
    use droska_protocol::{TicketOpenArgs, TicketToolCall};

    use super::*;
    use crate::executor::run_executor_with_backend;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct ScriptedExecutorBackend {
        command: String,
    }

    impl ChatBackend for ScriptedExecutorBackend {
        fn start_turn(
            &mut self,
            _: &str,
            _: &str,
            _: &[serde_json::Value],
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            Ok(ParsedAssistantResponse {
                reasoning_content: None,
                content: None,
                tool_calls: vec![InferToolCall {
                    id: None,
                    name: "bash".to_owned(),
                    arguments: serde_json::json!({ "command": self.command }),
                }],
            })
        }

        fn continue_with_tool_results(
            &mut self,
            _: &[ToolResultMessage],
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            unreachable!("ScriptedExecutorBackend is single-turn only")
        }

        fn continue_with_user_message(
            &mut self,
            _: &str,
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            unreachable!("ScriptedExecutorBackend is single-turn only")
        }
    }

    struct ScriptedReviewBackend {
        responses: VecDeque<ParsedAssistantResponse>,
        seen_system: String,
        seen_user: String,
        seen_tool_names: Vec<String>,
        seen_tool_outputs: Vec<String>,
    }

    impl ScriptedReviewBackend {
        fn new(responses: Vec<ParsedAssistantResponse>) -> Self {
            Self {
                responses: responses.into(),
                seen_system: String::new(),
                seen_user: String::new(),
                seen_tool_names: Vec::new(),
                seen_tool_outputs: Vec::new(),
            }
        }
    }

    impl ChatBackend for ScriptedReviewBackend {
        fn start_turn(
            &mut self,
            system_prompt: &str,
            user_prompt: &str,
            tools: &[serde_json::Value],
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_system = system_prompt.to_owned();
            self.seen_user = user_prompt.to_owned();
            self.seen_tool_names = tools
                .iter()
                .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
                .collect();
            self.responses
                .pop_front()
                .ok_or_else(|| AgentError::ContractViolation("no more scripted responses".into()))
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
            self.responses
                .pop_front()
                .ok_or_else(|| AgentError::ContractViolation("no more scripted responses".into()))
        }

        fn continue_with_user_message(
            &mut self,
            message: &str,
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_tool_outputs.push(message.to_owned());
            self.responses
                .pop_front()
                .ok_or_else(|| AgentError::ContractViolation("no more scripted responses".into()))
        }
    }

    fn resp_call(name: &str, arguments: serde_json::Value) -> ParsedAssistantResponse {
        ParsedAssistantResponse {
            reasoning_content: Some("checking".to_owned()),
            content: None,
            tool_calls: vec![InferToolCall {
                id: None,
                name: name.to_owned(),
                arguments,
            }],
        }
    }

    fn init_executed_repo(label: &str, bash_command: &str) -> (PathBuf, String, String, Ticket) {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-review-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let root = dir.to_string_lossy().into_owned();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Review Test"],
            vec!["config", "user.email", "review-test@droska.local"],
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

        fs::write(dir.join(".gitignore"), "target/\n").unwrap();
        fs::write(dir.join("hello.txt"), "hello world\n").unwrap();
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(["add", ".gitignore", "hello.txt"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(["commit", "-q", "-m", "base"])
                .status()
                .unwrap()
                .success()
        );
        let base_out = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["rev-parse", "HEAD"])
            .output()
            .unwrap();
        let base_sha = String::from_utf8_lossy(&base_out.stdout).trim().to_owned();

        let opened = match ticket::dispatch(
            Role::Requester,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Replace world with droska in hello.txt".to_owned(),
                rationale: "Greeting should say hello droska.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "bash".to_owned(),
                    args: serde_json::json!({
                        "command": bash_command,
                        "cwd": root,
                        "timeout_ms": 5000
                    }),
                }),
                predicted_outcome: "hello.txt equals 'hello droska\\n'".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        let mut woot_backend = ScriptedExecutorBackend {
            command: bash_command.to_owned(),
        };
        let woot_out =
            run_executor_with_backend(&dir, Some(&opened.id), &mut woot_backend, &mut |_| {}).unwrap();
        let executed_ticket = match woot_out {
            crate::executor::ExecutionOutcome::Executed { ticket, .. } => ticket,
            other => panic!("expected Executed, got {other:?}"),
        };

        (dir, root, base_sha, executed_ticket)
    }

    #[test]
    fn review_inspects_with_tools_and_keeps_clean_ticket() {
        let (dir, root, base_sha, ticket) =
            init_executed_repo("keep", "printf 'hello droska\\n' > hello.txt");

        let mut backend = ScriptedReviewBackend::new(vec![
            resp_call(
                "read_file",
                serde_json::json!({ "path": dir.join("hello.txt").to_string_lossy() }),
            ),
            resp_call(
                "bash",
                serde_json::json!({ "command": "grep -qx 'hello droska' hello.txt" }),
            ),
            resp_call(
                "keep",
                serde_json::json!({ "observed_outcome": "hello.txt matches 'hello droska' cleanly." }),
            ),
        ]);

        let reg = ToolRegistry::with_builtin_tools(None);
        let outcome =
            run_verifier_with_backend(&reg, &dir, Some(&ticket.id), &mut backend, &mut |_| {})
                .unwrap();
        match outcome {
            VerificationOutcome::Kept { ticket: kept, turns } => {
                assert_eq!(turns, 3);
                assert_eq!(kept.status, TicketStatus::Kept);
                assert_eq!(kept.verified_by, Some(Actor::Agent));
            }
            other => panic!("expected Kept, got {other:?}"),
        }

        assert!(backend.seen_tool_names.contains(&"read_file".to_owned()));
        assert!(backend.seen_tool_names.contains(&"bash".to_owned()));
        assert!(backend.seen_tool_names.contains(&"keep".to_owned()));
        assert!(backend.seen_tool_names.contains(&"revert".to_owned()));
        assert!(!backend.seen_tool_names.contains(&"touch_file".to_owned()));
        assert!(backend.seen_user.contains("Predicted Outcome:"));
        assert!(backend.seen_user.contains("+hello droska"));
        assert_eq!(backend.seen_tool_outputs.len(), 2);
        assert!(backend.seen_tool_outputs[0].contains("hello droska"));
        assert!(backend.seen_tool_outputs[1].contains("\"exit_code\": 0"));
        assert_eq!(
            fs::read_to_string(dir.join("hello.txt")).unwrap(),
            "hello droska\n"
        );
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");

        // Verify C1 + 3 fixups autosquash into 1 commit
        let log_out = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["log", "--reverse", "--format=%s", &format!("{base_sha}..HEAD")])
            .output()
            .unwrap();
        let subjects: Vec<String> = String::from_utf8_lossy(&log_out.stdout)
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(
            subjects,
            vec![
                "Replace world with droska in hello.txt",
                "fixup! Replace world with droska in hello.txt",
                "fixup! Replace world with droska in hello.txt",
                "fixup! Replace world with droska in hello.txt",
                "Record verifier transcript (verify)",
            ]
        );
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&dir)
                .env("GIT_SEQUENCE_EDITOR", ":")
                .args(["rebase", "-i", "--autosquash", &base_sha])
                .status()
                .unwrap()
                .success()
        );
        let count_out = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["rev-list", "--count", &format!("{base_sha}..HEAD")])
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&count_out.stdout).trim(), "2");

        let _ = root;
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_reverts_and_removes_action_commit_when_outcome_fails() {
        let (dir, root, base_sha, ticket) =
            init_executed_repo("revert", "printf 'hello wrong\\n' > hello.txt");

        let mut backend = ScriptedReviewBackend::new(vec![
            resp_call(
                "bash",
                serde_json::json!({ "command": "grep -qx 'hello droska' hello.txt" }),
            ),
            resp_call(
                "revert",
                serde_json::json!({
                    "observed_outcome": "hello.txt contained 'hello wrong' and grep exited 1.",
                    "failure_hypothesis": "Command wrote 'hello wrong' instead of 'hello droska'."
                }),
            ),
        ]);

        let reg = ToolRegistry::with_builtin_tools(None);
        let outcome =
            run_verifier_with_backend(&reg, &dir, Some(&ticket.id), &mut backend, &mut |_| {})
                .unwrap();
        match outcome {
            VerificationOutcome::Reverted {
                ticket: reverted,
                revert_summary,
                turns,
            } => {
                assert_eq!(turns, 2);
                assert_eq!(reverted.status, TicketStatus::Reverted);
                assert!(revert_summary.contains("hello.txt"));
                assert_eq!(
                    reverted.failure_hypothesis.as_deref(),
                    Some("Command wrote 'hello wrong' instead of 'hello droska'.")
                );
            }
            other => panic!("expected Reverted, got {other:?}"),
        }

        assert_eq!(
            fs::read_to_string(dir.join("hello.txt")).unwrap(),
            "hello world\n"
        );
        let reloaded = match ticket::dispatch(
            Role::Verifier,
            &TicketAction::Get(TicketGetArgs {
                root,
                id: ticket.id,
            }),
        )
        .unwrap()
        {
            TicketOutput::Get(t) => t,
            other => panic!("expected Get, got {other:?}"),
        };
        assert!(reloaded.execution_summary.is_some());
        assert!(reloaded.observed_outcome.is_some());
        assert!(reloaded.failure_hypothesis.is_some());
        assert!(reloaded.revert_summary.is_some());

        let log_out = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["log", "--format=%B", &format!("{base_sha}..HEAD")])
            .output()
            .unwrap();
        let log_str = String::from_utf8_lossy(&log_out.stdout);
        assert!(!log_str.contains("Droska-Ticket-Phase: action"));
        assert!(log_str.contains("Droska-Ticket-Phase: reverted"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_invalidates_and_reverts_if_source_directory_becomes_dirty() {
        let (dir, _, _, ticket) =
            init_executed_repo("dirty-review", "printf 'hello droska\\n' > hello.txt");

        let mut backend = ScriptedReviewBackend::new(vec![
            resp_call(
                "bash",
                serde_json::json!({ "command": "echo stray > stray.txt && echo mod >> hello.txt" }),
            ),
            resp_call(
                "keep",
                serde_json::json!({ "observed_outcome": "Tried to claim clean pass." }),
            ),
        ]);

        let reg = ToolRegistry::with_builtin_tools(None);
        let outcome =
            run_verifier_with_backend(&reg, &dir, Some(&ticket.id), &mut backend, &mut |_| {})
                .unwrap();
        match outcome {
            VerificationOutcome::InvalidatedAndReverted {
                ticket: reverted,
                dirty_status,
                turns,
                ..
            } => {
                assert_eq!(turns, 2);
                assert_eq!(reverted.status, TicketStatus::Reverted);
                assert!(dirty_status.contains("stray.txt"));
                assert!(dirty_status.contains("hello.txt"));
                assert!(
                    reverted
                        .observed_outcome
                        .as_deref()
                        .unwrap()
                        .contains("Review invalidated")
                );
            }
            other => panic!("expected InvalidatedAndReverted, got {other:?}"),
        }

        assert_eq!(
            fs::read_to_string(dir.join("hello.txt")).unwrap(),
            "hello world\n"
        );
        assert!(!dir.join("stray.txt").exists());
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_allows_gitignored_artifacts_during_bash_checks() {
        let (dir, _, _, ticket) =
            init_executed_repo("ignored-write", "printf 'hello droska\\n' > hello.txt");

        let mut backend = ScriptedReviewBackend::new(vec![
            resp_call(
                "bash",
                serde_json::json!({ "command": "mkdir -p target/check && echo ok > target/check/out.log" }),
            ),
            resp_call(
                "keep",
                serde_json::json!({ "observed_outcome": "App wrote gitignored build artifacts only." }),
            ),
        ]);

        let reg = ToolRegistry::with_builtin_tools(None);
        let outcome =
            run_verifier_with_backend(&reg, &dir, Some(&ticket.id), &mut backend, &mut |_| {})
                .unwrap();
        assert!(matches!(
            outcome,
            VerificationOutcome::Kept { ticket: kept, turns: 2 } if kept.status == TicketStatus::Kept
        ));
        assert!(dir.join("target/check/out.log").is_file());
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_enforces_tool_budget_and_recovers_with_verdict() {
        let (dir, _, _, ticket) =
            init_executed_repo("tool-budget", "printf 'hello droska\\n' > hello.txt");

        let mut turns: Vec<ParsedAssistantResponse> = (0..VERIFIER_MAX_TOOL_TURNS)
            .map(|_| {
                resp_call(
                    "read_file",
                    serde_json::json!({ "path": dir.join("hello.txt").to_string_lossy() }),
                )
            })
            .collect();
        turns.push(resp_call(
            "bash",
            serde_json::json!({ "command": "touch stray_should_not_run.txt" }),
        ));
        turns.push(resp_call(
            "keep",
            serde_json::json!({ "observed_outcome": "hello.txt verified after budget refusal." }),
        ));

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedReviewBackend::new(turns);
        let outcome =
            run_verifier_with_backend(&reg, &dir, Some(&ticket.id), &mut backend, &mut |_| {})
                .unwrap();
        match outcome {
            VerificationOutcome::Kept { ticket: kept, turns } => {
                assert_eq!(kept.status, TicketStatus::Kept);
                assert_eq!(turns, VERIFIER_MAX_TOOL_TURNS + 2);
            }
            other => panic!("expected Kept, got {other:?}"),
        }

        assert!(!dir.join("stray_should_not_run.txt").exists());
        assert_eq!(backend.seen_tool_outputs.len(), VERIFIER_MAX_TOOL_TURNS + 1);
        for output in &backend.seen_tool_outputs[..VERIFIER_MAX_TOOL_TURNS - 1] {
            assert!(
                !output.contains("final_turn_warning"),
                "unexpected warning before tool budget limit: {output}"
            );
        }
        assert!(backend.seen_tool_outputs[VERIFIER_MAX_TOOL_TURNS - 1].contains("final_turn_warning"));
        assert!(backend.seen_tool_outputs[VERIFIER_MAX_TOOL_TURNS].contains("turn_budget_exhausted"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_self_corrects_invalid_verdict_and_invalidates_if_head_moves() {
        let (dir, _, _, ticket) =
            init_executed_repo("self-correct", "printf 'world\\n' > hello.txt");

        // Turn 1 emits blank observed_outcome; turn 2 corrects and keeps.
        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedReviewBackend::new(vec![
            resp_call("keep", serde_json::json!({ "observed_outcome": "   " })),
            resp_call("keep", serde_json::json!({ "observed_outcome": "hello.txt verified" })),
        ]);
        let outcome =
            run_verifier_with_backend(&reg, &dir, Some(&ticket.id), &mut backend, &mut |_| {})
                .unwrap();
        assert!(matches!(outcome, VerificationOutcome::Kept { turns: 2, .. }));
        assert!(backend.seen_tool_outputs[0].contains("missing non-empty 'observed_outcome'"));

        // Second ticket: reviewer commits during review (HEAD moves with clean worktree).
        let (dir2, _, _, ticket2) =
            init_executed_repo("head-moved", "printf 'ok\\n' > second.txt");
        let mut commit_backend = ScriptedReviewBackend::new(vec![
            resp_call(
                "bash",
                serde_json::json!({
                    "command": "echo stray > stray.txt && git add stray.txt && git commit -q -m stray"
                }),
            ),
            resp_call("keep", serde_json::json!({ "observed_outcome": "looks fine" })),
        ]);
        let outcome2 = run_verifier_with_backend(
            &reg,
            &dir2,
            Some(&ticket2.id),
            &mut commit_backend,
            &mut |_| {},
        )
        .unwrap();
        match outcome2 {
            VerificationOutcome::InvalidatedAndReverted { dirty_status, .. } => {
                assert!(dirty_status.contains("git HEAD moved"));
            }
            other => panic!("expected InvalidatedAndReverted, got {other:?}"),
        }
        assert!(!dir2.join("stray.txt").exists());
        assert!(!dir2.join("second.txt").exists());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }

    #[test]
    fn verifier_tool_schemas_reads_custom_verifier_tools_from_shared_registry() {
        use droska_protocol::ToolTag;

        let mut registry = ToolRegistry::with_builtin_tools(None);
        registry
            .register_rust(
                "custom_ro_probe",
                "Custom read-only probe for verifier.",
                serde_json::json!({ "type": "object", "properties": {} }),
                vec![ToolTag::Read],
                Arc::new(|_, _| Ok(serde_json::json!({ "ok": true }))),
            )
            .unwrap();

        let schemas = verifier_tool_schemas(&registry);
        let names: Vec<&str> = schemas
            .iter()
            .filter_map(|s| s["function"]["name"].as_str())
            .collect();
        assert!(names.contains(&"custom_ro_probe"));
        assert!(names.contains(&"bash"));
        assert!(names.contains(&"keep"));
        assert!(names.contains(&"revert"));
    }

    #[test]
    fn reviewer_nudges_empty_tool_calls_and_fails_after_budget() {
        let (dir, _, _, ticket) = init_executed_repo("nudge-ok", "echo ok > out.txt");
        let reg = ToolRegistry::with_builtin_tools(None);
        let empty_resp = || ParsedAssistantResponse {
            reasoning_content: Some("thinking".to_owned()),
            content: Some("Let me check.".to_owned()),
            tool_calls: Vec::new(),
        };
        let mut recover_backend = ScriptedReviewBackend::new(vec![
            empty_resp(),
            resp_call("keep", serde_json::json!({ "observed_outcome": "verified after nudge" })),
        ]);
        let outcome = run_verifier_with_backend(
            &reg,
            &dir,
            Some(&ticket.id),
            &mut recover_backend,
            &mut |_| {},
        )
        .unwrap();
        assert!(matches!(outcome, VerificationOutcome::Kept { .. }));
        assert_eq!(recover_backend.seen_tool_outputs.len(), 1);
        assert!(recover_backend.seen_tool_outputs[0].contains("did not emit any tool call"));

        let (dir2, _, _, ticket2) = init_executed_repo("nudge-exhaust", "echo ok > out2.txt");
        let mut fail_backend = ScriptedReviewBackend::new(vec![
            empty_resp(),
            empty_resp(),
            empty_resp(),
        ]);
        let err = run_verifier_with_backend(
            &reg,
            &dir2,
            Some(&ticket2.id),
            &mut fail_backend,
            &mut |_| {},
        )
        .unwrap_err();
        assert!(matches!(err, AgentError::ContractViolation(_)));
        assert_eq!(fail_backend.seen_tool_outputs.len(), MAX_NO_TOOL_NUDGES);

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }

    #[test]
    fn standalone_verifier_prompt_omits_mikado_section() {
        let (dir, _, _, ticket) = init_executed_repo("standalone-prompt", "printf 'hi\\n' > hi.txt");
        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedReviewBackend::new(vec![resp_call(
            "keep",
            serde_json::json!({ "observed_outcome": "hi.txt created" }),
        )]);
        let outcome =
            run_verifier_with_backend(&reg, &dir, Some(&ticket.id), &mut backend, &mut |_| {})
                .unwrap();
        assert!(matches!(outcome, VerificationOutcome::Kept { .. }));
        assert!(!backend.seen_user.contains("Active Mikado Node Objective"));
        assert!(!backend.seen_user.contains("Mikado Context"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verifier_includes_root_mikado_objective_and_records_transcript_links() {
        use droska_protocol::{MikadoCreateGoalArgs, MikadoStartExperimentArgs};

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-review-mikado-root-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Review Test"],
            vec!["config", "user.email", "review-test@droska.local"],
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
        fs::write(dir.join("legacy.txt"), "legacy\n").unwrap();
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(["add", "legacy.txt"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(["commit", "-q", "-m", "base"])
                .status()
                .unwrap()
                .success()
        );

        let root = dir.to_string_lossy().into_owned();
        let goal_desc = "Remove obsolete legacy.txt from the repository.";
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: goal_desc.to_owned(),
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
                subject: "Write note.txt instead of deleting legacy.txt".to_owned(),
                rationale: "Narrowed ticket leaving legacy.txt on disk.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "bash".to_owned(),
                    args: serde_json::json!({
                        "command": "printf 'note\\n' > note.txt",
                        "cwd": root,
                        "timeout_ms": 5000
                    }),
                }),
                predicted_outcome: "note.txt exists".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(e) => e,
            other => panic!("expected StartExperiment, got {other:?}"),
        };

        let mut exec_backend = ScriptedExecutorBackend {
            command: "printf 'note\\n' > note.txt".to_owned(),
        };
        let exec_out =
            run_executor_with_backend(&dir, Some(&exp.ticket.id), &mut exec_backend, &mut |_| {})
                .unwrap();
        assert!(matches!(exec_out, crate::executor::ExecutionOutcome::Executed { .. }));

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedReviewBackend::new(vec![resp_call(
            "revert",
            serde_json::json!({
                "observed_outcome": "note.txt was created, but legacy.txt is still on disk.",
                "failure_hypothesis": "Ticket did not remove legacy.txt as required by the root goal."
            }),
        )]);
        let outcome =
            run_verifier_with_backend(&reg, &dir, Some(&exp.ticket.id), &mut backend, &mut |_| {})
                .unwrap();
        assert!(matches!(outcome, VerificationOutcome::Reverted { .. }));
        assert!(backend.seen_system.contains("Active Mikado Node Objective"));
        assert!(
            backend
                .seen_user
                .contains("root goal — emitting `keep` marks the entire goal Done")
        );
        assert!(backend.seen_user.contains(goal_desc));
        assert!(dir.join("legacy.txt").exists());

        let transcripts = droska_store::transcript::list_transcripts(&dir).unwrap();
        let verifier_tr = transcripts
            .iter()
            .find(|t| t.role == Role::Verifier && t.phase == "verify")
            .unwrap();
        assert_eq!(verifier_tr.mikado_goal_id.as_deref(), Some(goal.goal_id.as_str()));
        assert_eq!(verifier_tr.mikado_node_id.as_deref(), Some(goal.goal_id.as_str()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verifier_includes_prerequisite_node_context_and_overarching_goal() {
        use droska_protocol::{
            MikadoAddPrerequisitesArgs, MikadoCreateGoalArgs, MikadoPrerequisiteSpec,
            MikadoStartExperimentArgs,
        };

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-review-mikado-child-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Review Test"],
            vec!["config", "user.email", "review-test@droska.local"],
            vec!["commit", "-q", "--allow-empty", "-m", "base"],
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
        let goal_desc = "Ship feature X cleanly.";
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root.clone(),
                description: goal_desc.to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };

        let prereq_desc = "Create prereq.txt with baseline config.";
        let graph = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                parent_node_id: goal.goal_id.clone(),
                prerequisites: vec![MikadoPrerequisiteSpec {
                    description: prereq_desc.to_owned(),
                }],
            }),
        )
        .unwrap()
        {
            MikadoOutput::AddPrerequisites(g) => g,
            other => panic!("expected AddPrerequisites, got {other:?}"),
        };
        let child_id = match &graph.loop_state {
            MikadoLoopState::Planning { node_id, .. } => node_id.clone(),
            other => panic!("expected Planning, got {other:?}"),
        };

        let exp = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                node_id: child_id.clone(),
                subject: "Create prereq.txt".to_owned(),
                rationale: "Satisfy prerequisite node.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "bash".to_owned(),
                    args: serde_json::json!({
                        "command": "printf 'cfg\\n' > prereq.txt",
                        "cwd": root,
                        "timeout_ms": 5000
                    }),
                }),
                predicted_outcome: "prereq.txt exists".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(e) => e,
            other => panic!("expected StartExperiment, got {other:?}"),
        };

        let mut exec_backend = ScriptedExecutorBackend {
            command: "printf 'cfg\\n' > prereq.txt".to_owned(),
        };
        let exec_out =
            run_executor_with_backend(&dir, Some(&exp.ticket.id), &mut exec_backend, &mut |_| {})
                .unwrap();
        assert!(matches!(exec_out, crate::executor::ExecutionOutcome::Executed { .. }));

        let reg = ToolRegistry::with_builtin_tools(None);
        let mut backend = ScriptedReviewBackend::new(vec![resp_call(
            "keep",
            serde_json::json!({ "observed_outcome": "prereq.txt created cleanly." }),
        )]);
        let outcome =
            run_verifier_with_backend(&reg, &dir, Some(&exp.ticket.id), &mut backend, &mut |_| {})
                .unwrap();
        assert!(matches!(outcome, VerificationOutcome::Kept { .. }));
        assert!(backend.seen_user.contains("prerequisite node"));
        assert!(backend.seen_user.contains(&format!("Overarching Goal ({}): {goal_desc}", goal.goal_id)));
        assert!(backend.seen_user.contains(&format!("Active Mikado Node Objective ({child_id}):")));
        assert!(backend.seen_user.contains(prereq_desc));

        let transcripts = droska_store::transcript::list_transcripts(&dir).unwrap();
        let verifier_tr = transcripts
            .iter()
            .find(|t| t.role == Role::Verifier && t.phase == "verify")
            .unwrap();
        assert_eq!(verifier_tr.mikado_goal_id.as_deref(), Some(goal.goal_id.as_str()));
        assert_eq!(verifier_tr.mikado_node_id.as_deref(), Some(child_id.as_str()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verifier_respects_droska_yml_allowlist_and_blocks_hidden_tools() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-yml-ver-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(
            Command::new("git")
                .args(["-C", dir.to_str().unwrap(), "init", "-q"])
                .status()
                .unwrap()
                .success()
        );
        fs::write(
            dir.join(".droska.yml"),
            "tools:\n  - list_dir\n  - read_file\n  - edit_file\n  - write_file\n  - ticket\n  - python\n",
        )
        .unwrap();
        let reg = ToolRegistry::with_builtin_tools_for_repo(&dir, None).unwrap();
        let names: Vec<String> = verifier_tool_schemas(&reg)
            .into_iter()
            .filter_map(|s| s["function"]["name"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(
            names,
            vec![
                "list_dir",
                "python__run_doctests",
                "read_file",
                "bash",
                "keep",
                "revert"
            ]
        );

        let schemas = verifier_tool_schemas(&reg);
        let allowed = schema_tool_names(&schemas);
        let hidden_call = droska_infer_proto::tokenizer::ToolCall {
            id: None,
            name: "rust__diagnostics".to_owned(),
            arguments: serde_json::json!({ "root": dir.to_string_lossy() }),
        };
        let blocked =
            invoke_review_tool(&reg, &dir.to_string_lossy(), &allowed, &schemas, &hidden_call);
        assert_eq!(blocked["status"], "err");
        assert_eq!(blocked["error"]["code"], "not_found");
        assert!(blocked["hint"].as_str().unwrap().contains("bash"));

        let missing_dir = dir.join("does_not_exist");
        let missing_call = droska_infer_proto::tokenizer::ToolCall {
            id: None,
            name: "list_dir".to_owned(),
            arguments: serde_json::json!({ "path": missing_dir.to_string_lossy() }),
        };
        let fs_err =
            invoke_review_tool(&reg, &dir.to_string_lossy(), &allowed, &schemas, &missing_call);
        assert_eq!(fs_err["status"], "err");
        assert_eq!(fs_err["error"]["code"], "not_found");
        assert!(
            fs_err.get("hint").is_none(),
            "filesystem NotFound must not carry unknown-tool hint: {fs_err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
