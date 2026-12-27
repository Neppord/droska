use std::path::{Path, PathBuf};
use std::sync::Arc;

use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ReasoningEffort};
use droska_protocol::{
    BashArgs, BashOutput, Role, TicketAction, TicketGetArgs, TicketListArgs, TicketMarkExecutedArgs,
    TicketMarkGateFailedArgs, TicketMarkRevertedArgs, TicketOutput, TicketRequestRevertArgs, TicketStatus,
    Ticket, ToolBackendKind, ToolCall, ToolError, ToolErrorCode, ToolOutput,
};
use droska_store::ticket;
use droska_tools::{DEFAULT_BASH_TIMEOUT_MS, ToolRegistry, WizardProgressEvent, WizardToolRequest};

use crate::backend::{
    AgentWizardExecutor, BackendProvider, ChatBackend, RemoteQwen4ChatBackend, ToolResultMessage,
    format_tool_result_for_log, log_tool_result, log_tool_text_result, tool_descriptor_to_schema,
    truncate_with_marker,
};
use crate::error::AgentError;
use crate::openai::{OpenAiChatBackend, OpenAiClient, OpenAiConfig};
use crate::verifier::{attach_final_turn_warning, turn_budget_exhausted_result};
use crate::shared_model::SharedQwen4;
use crate::transcript_recorder::TranscriptRecorder;

pub const DEFAULT_MULTI_SHOT_WIZARD_MAX_TURNS: usize = 12;
pub const MULTI_SHOT_WIZARD_MAX_TOOL_TURNS: usize = 10;
const MAX_MULTI_SHOT_WIZARD_TOOL_RESULT_BYTES: usize = 24 * 1024;

pub const SINGLE_SHOT_WIZARD_SYSTEM_PROMPT: &str = "\
You are executing a single edit action as an atomic tool. \
You have access to ONLY one tool: `bash`. \
You may make strictly ONE `bash` call total — do not inspect files first and edit later; \
perform the entire requested action in that single `bash` call.";

pub const MULTI_SHOT_WIZARD_SYSTEM_PROMPT: &str = "\
You are a multi-shot wizard executing a named multi-step tool in droska. \
You may ONLY invoke tools provided in your tool schema list. \
Inspect workspace state as needed, perform the requested task according to the tool's instructions and JSON arguments, and then finish by replying with a concise objective summary without calling any tools.";

/// Configuration for running one WoOT ticket cycle.
#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub root: PathBuf,
    pub ticket_id: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub openai: Option<OpenAiConfig>,
    pub reasoning_effort: ReasoningEffort,
    pub max_tokens: usize,
    pub temperature: Option<f32>,
}

/// Result produced after handling one `open` or `revert_requested` ticket.
#[derive(Debug, Clone)]
pub enum ExecutionOutcome {
    Executed {
        ticket: Ticket,
        bash_command: String,
        bash_exit_code: i32,
        diff_stat: String,
    },
    Reverted {
        ticket: Ticket,
        revert_summary: String,
    },
}

/// Build the sole `bash` JSON schema exposed to the WoOT model.
pub fn single_shot_wizard_bash_tool_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a single bash command in the workspace to perform the requested edit action.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute."
                    }
                },
                "required": ["command"]
            }
        }
    })
}

/// Build the action-only user prompt, keeping WoOT blind to ticket metadata/history.
pub fn build_raw_ticket_wizard_prompt(root: &str, planned_edit: &str) -> String {
    format!("Working directory: {root}\n\nAction:\n{planned_edit}")
}

/// Build the prompt sent to a Wizard-backed tool executor (hiding ticket subject/rationale/outcome).
pub fn build_wizard_tool_user_prompt(root: &str, req: &WizardToolRequest<'_>) -> String {
    let args_json = serde_json::to_string_pretty(req.args).unwrap_or_else(|_| req.args.to_string());
    let mode_note = if req.descriptor.is_read_only() {
        "Mode: read-only (do NOT modify, create, or delete files)\n\n"
    } else {
        ""
    };
    format!(
        "Working directory: {root}\n\
         Tool: {}\n\
         Description: {}\n\
         {mode_note}Instructions:\n{}\n\n\
         Arguments (JSON):\n{args_json}",
        req.descriptor.name, req.descriptor.description, req.instructions
    )
}

pub(crate) fn agent_err_to_tool_err(err: AgentError) -> ToolError {
    match err {
        AgentError::Tool(tool_err) => tool_err,
        AgentError::InvalidArgs(message) | AgentError::ContractViolation(message) => ToolError {
            code: ToolErrorCode::InvalidInput,
            message,
        },
        other => ToolError {
            code: ToolErrorCode::IoError,
            message: other.to_string(),
        },
    }
}

fn generate_single_bash_command(
    system_prompt: &str,
    user_prompt: &str,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<String, AgentError> {
    let tools = [single_shot_wizard_bash_tool_schema()];
    let turn0 = backend.start_turn(system_prompt, user_prompt, &tools, on_chunk)?;

    if turn0.tool_calls.len() != 1 {
        return Err(AgentError::ContractViolation(format!(
            "WoOT must emit strictly 1 bash call on Turn 0, got {}",
            turn0.tool_calls.len()
        )));
    }
    let call = &turn0.tool_calls[0];
    if call.name != "bash" {
        return Err(AgentError::ContractViolation(format!(
            "WoOT called unsupported tool '{}'; only 'bash' is permitted",
            call.name
        )));
    }
    let command = call
        .arguments
        .get("command")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            AgentError::ContractViolation("bash tool call missing non-empty 'command'".to_owned())
        })?
        .to_owned();
    Ok(command)
}

fn format_wizard_subtool_call_log(tool_name: &str, args: &serde_json::Value) -> String {
    if tool_name == "bash"
        && let Some(cmd) = args.get("command").and_then(serde_json::Value::as_str)
    {
        return format!("-> bash: {}", truncate_with_marker(cmd.trim().to_owned(), 400));
    }
    let compact = serde_json::to_string(args).unwrap_or_else(|_| "{}".to_owned());
    format!("-> {tool_name} {}", truncate_with_marker(compact, 240))
}

/// Execute a registered single-shot Wizard tool via a single `bash` call, enforcing allowed_tools.
pub fn execute_single_shot_wizard_tool_with_backend(
    root: &Path,
    req: &WizardToolRequest<'_>,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<serde_json::Value, ToolError> {
    execute_single_shot_wizard_tool_with_progress(root, req, backend, on_chunk, &mut |_| {})
}

/// Execute a single-shot Wizard tool while reporting live progress and log events to `on_event`.
pub fn execute_single_shot_wizard_tool_with_progress(
    root: &Path,
    req: &WizardToolRequest<'_>,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
    on_event: &mut dyn FnMut(WizardProgressEvent),
) -> Result<serde_json::Value, ToolError> {
    if !req.descriptor.allowed_tools.iter().any(|t| t == "bash") {
        return Err(ToolError {
            code: ToolErrorCode::PermissionDenied,
            message: format!(
                "wizard tool '{}' is not permitted to invoke 'bash'",
                req.descriptor.name
            ),
        });
    }

    let root_str = root.to_string_lossy().into_owned();
    let user_prompt = build_wizard_tool_user_prompt(&root_str, req);
    on_event(WizardProgressEvent::TurnStart {
        starts_in_thinking: backend.starts_in_thinking(),
    });
    on_event(WizardProgressEvent::Phase(
        "Generating command…".to_owned(),
    ));
    let mut forward_chunk = |chunk: &str| {
        on_chunk(chunk);
        on_event(WizardProgressEvent::Chunk(chunk.to_owned()));
    };
    let command = generate_single_bash_command(
        SINGLE_SHOT_WIZARD_SYSTEM_PROMPT,
        &user_prompt,
        backend,
        &mut forward_chunk,
    )
    .map_err(agent_err_to_tool_err)?;
    drop(forward_chunk);

    on_event(WizardProgressEvent::Phase("Running `bash`…".to_owned()));
    on_event(WizardProgressEvent::Log(format!(
        "-> bash: {}",
        truncate_with_marker(command.clone(), 400)
    )));
    let bash_out = match droska_tools::invoke(
        Role::ToolExecutor,
        &ToolCall::Bash(BashArgs {
            command: command.clone(),
            cwd: root_str,
            timeout_ms: DEFAULT_BASH_TIMEOUT_MS,
        }),
    )? {
        ToolOutput::Bash(out) => out,
        other => unreachable!("unexpected Bash output: {other:?}"),
    };

    let mut value = serde_json::to_value(&bash_out).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to serialize wizard bash output: {err}"),
    })?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert("command".to_owned(), serde_json::Value::String(command));
    }
    let formatted = format_tool_result_for_log(
        "single-shot-wizard",
        "bash",
        &serde_json::json!({ "status": "ok", "output": &value }),
    );
    on_event(WizardProgressEvent::Log(
        formatted
            .strip_prefix("[single-shot-wizard] ")
            .unwrap_or(&formatted)
            .to_owned(),
    ));
    Ok(value)
}

/// Build the OpenAI-style schemas exposed to a MultiShotWizard tool (strictly restricted to `allowed_tools`).
pub fn multi_shot_wizard_tool_schemas(
    req: &WizardToolRequest<'_>,
) -> Result<Vec<serde_json::Value>, ToolError> {
    let mut tools = Vec::with_capacity(req.descriptor.allowed_tools.len());
    for tool_name in &req.descriptor.allowed_tools {
        if tool_name == "bash" {
            tools.push(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a shell command in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The bash command to execute."
                            },
                            "cwd": {
                                "type": "string",
                                "description": "Optional working directory (defaults to the workspace root)."
                            }
                        },
                        "required": ["command"]
                    }
                }
            }));
            continue;
        }
        let desc = req.registry.descriptor(tool_name).ok_or_else(|| ToolError {
            code: ToolErrorCode::NotFound,
            message: format!(
                "unknown tool '{}' in allowed_tools for MultiShotWizard '{}'",
                tool_name, req.descriptor.name
            ),
        })?;
        tools.push(tool_descriptor_to_schema(&desc));
    }
    Ok(tools)
}

fn normalize_multi_shot_wizard_subtool_args(
    tool_name: &str,
    args: &serde_json::Value,
    root_str: &str,
) -> serde_json::Value {
    let mut out = args.clone();
    if tool_name == "bash"
        && let Some(obj) = out.as_object_mut()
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
    out
}

/// Execute a multi-shot Wizard tool using `backend`, strictly enforcing `req.descriptor.allowed_tools`.
pub fn execute_multi_shot_wizard_tool_with_backend(
    root: &Path,
    req: &WizardToolRequest<'_>,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<serde_json::Value, ToolError> {
    execute_multi_shot_wizard_tool_with_progress(root, req, backend, on_chunk, &mut |_| {})
}

/// Execute a multi-shot Wizard tool while streaming live progress and tool logs to `on_event`.
pub fn execute_multi_shot_wizard_tool_with_progress(
    root: &Path,
    req: &WizardToolRequest<'_>,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
    on_event: &mut dyn FnMut(WizardProgressEvent),
) -> Result<serde_json::Value, ToolError> {
    let tools = multi_shot_wizard_tool_schemas(req)?;
    let root_str = root.to_string_lossy().into_owned();
    let user_prompt = build_wizard_tool_user_prompt(&root_str, req);

    on_event(WizardProgressEvent::TurnStart {
        starts_in_thinking: backend.starts_in_thinking(),
    });
    on_event(WizardProgressEvent::Phase(format!(
        "Turn 1/{DEFAULT_MULTI_SHOT_WIZARD_MAX_TURNS} — Thinking…"
    )));
    let mut forward_chunk = |c: &str| {
        on_chunk(c);
        on_event(WizardProgressEvent::Chunk(c.to_owned()));
    };
    let mut parsed = backend
        .start_turn(
            MULTI_SHOT_WIZARD_SYSTEM_PROMPT,
            &user_prompt,
            &tools,
            &mut forward_chunk,
        )
        .map_err(agent_err_to_tool_err)?;
    drop(forward_chunk);
    let mut steps = Vec::new();

    for turn in 1..=DEFAULT_MULTI_SHOT_WIZARD_MAX_TURNS {
        if parsed.tool_calls.is_empty() {
            let summary = parsed.content.unwrap_or_default();
            if steps.is_empty() {
                return Err(agent_err_to_tool_err(AgentError::ContractViolation(
                    format!(
                        "MultiShotWizard tool '{}' stopped without executing any tool",
                        req.descriptor.name
                    ),
                )));
            }
            return Ok(serde_json::json!({
                "backend": "multi_shot_wizard",
                "turns": turn,
                "steps": steps,
                "summary": summary,
            }));
        }

        if turn == DEFAULT_MULTI_SHOT_WIZARD_MAX_TURNS {
            return Err(agent_err_to_tool_err(AgentError::ContractViolation(
                format!(
                    "MultiShotWizard tool '{}' exceeded {} turns without finishing",
                    req.descriptor.name, DEFAULT_MULTI_SHOT_WIZARD_MAX_TURNS
                ),
            )));
        }

        let mut results = Vec::with_capacity(parsed.tool_calls.len());
        if turn > MULTI_SHOT_WIZARD_MAX_TOOL_TURNS {
            for call in &parsed.tool_calls {
                let payload = turn_budget_exhausted_result(
                    &call.name,
                    format!(
                        "Tool budget exhausted (turn {turn}/{DEFAULT_MULTI_SHOT_WIZARD_MAX_TURNS}). Do NOT call any more tools; reply now with a concise objective summary."
                    ),
                );
                let formatted =
                    format_tool_result_for_log("multi-shot-wizard", &call.name, &payload);
                eprintln!("{formatted}");
                on_event(WizardProgressEvent::Log(
                    formatted
                        .strip_prefix("[multi-shot-wizard] ")
                        .unwrap_or(&formatted)
                        .to_owned(),
                ));
                let content = serde_json::to_string_pretty(&payload).map_err(|err| ToolError {
                    code: ToolErrorCode::IoError,
                    message: format!("failed to serialize multi-shot wizard tool result: {err}"),
                })?;
                results.push(ToolResultMessage {
                    call_id: call.id.clone(),
                    content,
                });
            }
        } else {
            for call in &parsed.tool_calls {
                let norm_args =
                    normalize_multi_shot_wizard_subtool_args(&call.name, &call.arguments, &root_str);
                on_event(WizardProgressEvent::Phase(format!(
                    "Turn {turn}/{DEFAULT_MULTI_SHOT_WIZARD_MAX_TURNS} — Running `{}`…",
                    call.name
                )));
                on_event(WizardProgressEvent::Log(format_wizard_subtool_call_log(
                    &call.name,
                    &norm_args,
                )));
                let mut step = serde_json::Map::new();
                step.insert("tool".to_owned(), serde_json::Value::String(call.name.clone()));
                step.insert("args".to_owned(), norm_args.clone());

                let mut payload = match req.registry.invoke_allowed_subtool(
                    &req.descriptor.name,
                    &call.name,
                    norm_args,
                    Some(root),
                ) {
                    Ok(output) => {
                        step.insert("status".to_owned(), serde_json::Value::String("ok".to_owned()));
                        if let Some(code) = output.get("exit_code").and_then(|v| v.as_i64()) {
                            step.insert("exit_code".to_owned(), serde_json::Value::from(code));
                        }
                        serde_json::json!({
                            "tool": call.name,
                            "status": "ok",
                            "output": output,
                        })
                    }
                    Err(error) => {
                        step.insert("status".to_owned(), serde_json::Value::String("err".to_owned()));
                        step.insert(
                            "error".to_owned(),
                            serde_json::to_value(&error).unwrap_or(serde_json::Value::Null),
                        );
                        serde_json::json!({
                            "tool": call.name,
                            "status": "err",
                            "error": error,
                        })
                    }
                };
                steps.push(serde_json::Value::Object(step));

                if turn == MULTI_SHOT_WIZARD_MAX_TOOL_TURNS {
                    attach_final_turn_warning(
                        &mut payload,
                        format!(
                            "Tool budget reached ({MULTI_SHOT_WIZARD_MAX_TOOL_TURNS}/{MULTI_SHOT_WIZARD_MAX_TOOL_TURNS}): finish on the next turn by replying with a concise objective summary without calling any tools."
                        ),
                    );
                }

                let formatted =
                    format_tool_result_for_log("multi-shot-wizard", &call.name, &payload);
                eprintln!("{formatted}");
                on_event(WizardProgressEvent::Log(
                    formatted
                        .strip_prefix("[multi-shot-wizard] ")
                        .unwrap_or(&formatted)
                        .to_owned(),
                ));
                let raw_json = serde_json::to_string_pretty(&payload).map_err(|err| ToolError {
                    code: ToolErrorCode::IoError,
                    message: format!("failed to serialize multi-shot wizard tool result: {err}"),
                })?;
                let content = truncate_with_marker(raw_json, MAX_MULTI_SHOT_WIZARD_TOOL_RESULT_BYTES);
                results.push(ToolResultMessage {
                    call_id: call.id.clone(),
                    content,
                });
            }
        }

        on_event(WizardProgressEvent::TurnStart {
            starts_in_thinking: backend.starts_in_thinking(),
        });
        on_event(WizardProgressEvent::Phase(format!(
            "Turn {}/{DEFAULT_MULTI_SHOT_WIZARD_MAX_TURNS} — Thinking…",
            turn + 1
        )));
        let mut forward_chunk = |c: &str| {
            on_chunk(c);
            on_event(WizardProgressEvent::Chunk(c.to_owned()));
        };
        parsed = backend
            .continue_with_tool_results(&results, &mut forward_chunk)
            .map_err(agent_err_to_tool_err)?;
    }

    unreachable!(
        "MultiShotWizard turn loop always returns within 1..=DEFAULT_MULTI_SHOT_WIZARD_MAX_TURNS"
    )
}

fn max_backtick_run(text: &str) -> usize {
    let mut max_run = 0usize;
    let mut run = 0usize;
    for b in text.bytes() {
        if b == b'`' {
            run += 1;
            if run > max_run {
                max_run = run;
            }
        } else {
            run = 0;
        }
    }
    max_run
}

fn fenced_block(lang: &str, content: &str) -> String {
    let fence_len = max_backtick_run(content).max(2) + 1;
    let fence = "`".repeat(fence_len);
    let trailing_nl = if content.ends_with('\n') { "" } else { "\n" };
    format!("{fence}{lang}\n{content}{trailing_nl}{fence}")
}

/// Format raw bash execution output and git diff stat as markdown for the Verifier.
pub fn format_execution_summary(command: &str, bash_out: &BashOutput, diff_stat: &str) -> String {
    let flags = match (bash_out.timed_out, bash_out.truncated) {
        (false, false) => "",
        (true, false) => " (timed out)",
        (false, true) => " (output truncated)",
        (true, true) => " (timed out, output truncated)",
    };

    let command_sec = format!("### Command\n\n{}", fenced_block("bash", command));
    let exit_sec = format!("### Exit Code\n\n`{}`{flags}", bash_out.exit_code);
    let diff_sec = if diff_stat.trim().is_empty() {
        "### Git Diff Stat\n\n_(no file changes)_".to_owned()
    } else {
        format!("### Git Diff Stat\n\n{}", fenced_block("text", diff_stat))
    };
    let stdout_sec = if bash_out.stdout.is_empty() {
        "### Stdout\n\n_(empty)_".to_owned()
    } else {
        format!("### Stdout\n\n{}", fenced_block("text", &bash_out.stdout))
    };
    let stderr_sec = if bash_out.stderr.is_empty() {
        "### Stderr\n\n_(empty)_".to_owned()
    } else {
        format!("### Stderr\n\n{}", fenced_block("text", &bash_out.stderr))
    };

    [command_sec, exit_sec, diff_sec, stdout_sec, stderr_sec].join("\n\n")
}

/// Format a native Rust ticket tool invocation and git diff stat as markdown for the Verifier.
pub fn format_rust_tool_execution_summary(
    tool_name: &str,
    args: &serde_json::Value,
    output: &serde_json::Value,
    diff_stat: &str,
) -> String {
    let args_json = serde_json::to_string_pretty(args).unwrap_or_else(|_| args.to_string());
    let out_json = serde_json::to_string_pretty(output).unwrap_or_else(|_| output.to_string());
    let diff_sec = if diff_stat.trim().is_empty() {
        "### Git Diff Stat\n\n_(no file changes)_".to_owned()
    } else {
        format!("### Git Diff Stat\n\n{}", fenced_block("text", diff_stat))
    };

    [
        format!("### Tool\n\n`{tool_name}`"),
        format!("### Arguments\n\n{}", fenced_block("json", &args_json)),
        diff_sec,
        format!("### Output\n\n{}", fenced_block("json", &out_json)),
    ]
    .join("\n\n")
}

/// Format either a Wizard shell execution or native Rust tool output for the Verifier.
pub fn format_ticket_tool_execution_summary(
    tool_name: &str,
    args: &serde_json::Value,
    output: &serde_json::Value,
    diff_stat: &str,
) -> String {
    if let Some(command) = output.get("command").and_then(|v| v.as_str())
        && let Ok(bash_out) = serde_json::from_value::<BashOutput>(output.clone())
    {
        let args_json = serde_json::to_string_pretty(args).unwrap_or_else(|_| args.to_string());
        return [
            format!("### Tool\n\n`{tool_name}`"),
            format!("### Arguments\n\n{}", fenced_block("json", &args_json)),
            format_execution_summary(command, &bash_out, diff_stat),
        ]
        .join("\n\n");
    }
    format_rust_tool_execution_summary(tool_name, args, output, diff_stat)
}

/// Format a deterministic runtime error from a registered ticket tool along with any partial git diff stat.
pub fn format_ticket_tool_error_summary(
    tool_name: &str,
    args: &serde_json::Value,
    err: &ToolError,
    diff_stat: &str,
) -> String {
    let args_json = serde_json::to_string_pretty(args).unwrap_or_else(|_| args.to_string());
    let diff_sec = if diff_stat.trim().is_empty() {
        "### Git Diff Stat\n\n_(no file changes)_".to_owned()
    } else {
        format!("### Git Diff Stat\n\n{}", fenced_block("text", diff_stat))
    };
    [
        format!("### Tool\n\n`{tool_name}`"),
        format!("### Arguments\n\n{}", fenced_block("json", &args_json)),
        format!(
            "### Tool Error\n\nCode: `{:?}`\n\n{}",
            err.code, err.message
        ),
        diff_sec,
    ]
    .join("\n\n")
}

/// Execute an open ticket's `tool_call` directly through `registry` and commit `action` + `executed` fixups.
pub fn execute_ticket_tool_call(
    registry: &ToolRegistry,
    root: &Path,
    ticket: &Ticket,
) -> Result<Ticket, AgentError> {
    let (updated, _) = execute_ticket_tool_call_with_stat(registry, root, ticket)?;
    Ok(updated)
}

fn execute_ticket_tool_call_with_stat(
    registry: &ToolRegistry,
    root: &Path,
    ticket: &Ticket,
) -> Result<(Ticket, String), AgentError> {
    if ticket.status != TicketStatus::Open {
        return Err(AgentError::ContractViolation(format!(
            "ticket {} has status {:?}; expected open for tool execution",
            ticket.id, ticket.status
        )));
    }
    let ticket_tc = ticket.tool_call.as_ref().ok_or_else(|| {
        AgentError::ContractViolation(format!("ticket {} has no attached tool_call", ticket.id))
    })?;

    let repo_root = ticket::resolve_git_root(root)?;
    let _lock = droska_store::repo_lock::lock_repo(&repo_root)?;
    require_clean_before_action(&repo_root)?;
    let pre_action_head = ticket::head_sha(&repo_root)?;
    let tool_backend = registry.descriptor(&ticket_tc.tool).map(|d| d.backend);
    let tool_registered = tool_backend.is_some();
    let exec_phase = match tool_backend {
        Some(ToolBackendKind::SingleShotWizard) => format!("single_shot_wizard:{}", ticket_tc.tool),
        Some(ToolBackendKind::MultiShotWizard) => format!("multi_shot_wizard:{}", ticket_tc.tool),
        Some(ToolBackendKind::Rust) | None => format!("tool:{}", ticket_tc.tool),
    };
    let mut recorder = TranscriptRecorder::new(Role::ToolExecutor, exec_phase)
        .with_ticket(Some(ticket.id.clone()));
    let args_json = serde_json::to_string_pretty(&ticket_tc.args).unwrap_or_else(|_| ticket_tc.args.to_string());
    recorder.push_user(format!("Execute ticket tool `{}` with args:\n{args_json}", ticket_tc.tool));
    let root_str = repo_root.to_string_lossy().into_owned();
    let output = match registry.invoke_json_in(
        Role::ToolExecutor,
        &ticket_tc.tool,
        ticket_tc.args.clone(),
        Some(&repo_root),
    ) {
        Ok(out) => out,
        Err(err) => {
            let err_msg = format!("tool error ({:?}): {}", err.code, err.message);
            if !tool_registered || crate::error::is_transient_error_message(&err.message) {
                if let Err(reset_err) = ticket::reset_to_commit(&repo_root, &pre_action_head) {
                    eprintln!(
                        "[executor] failed to clean worktree after tool error in {}: {}",
                        repo_root.display(),
                        reset_err.message
                    );
                }
                log_tool_text_result("executor", &ticket_tc.tool, "err", &err_msg);
                recorder.push_tool_result(&ticket_tc.tool, None, err_msg.clone(), None);
                recorder.finish_and_record(
                    &repo_root,
                    droska_protocol::TranscriptOutcome::Failed,
                    Some(err_msg),
                );
                return Err(err.into());
            }
            let (updated, stat) =
                match commit_and_mark_executed(&repo_root, &root_str, ticket, &pre_action_head, |diff_stat| {
                    format_ticket_tool_error_summary(&ticket_tc.tool, &ticket_tc.args, &err, diff_stat)
                }) {
                    Ok(res) => res,
                    Err(mark_err) => {
                        let _ = ticket::reset_to_commit(&repo_root, &pre_action_head);
                        recorder.push_tool_result(&ticket_tc.tool, None, mark_err.to_string(), None);
                        recorder.finish_and_record(
                            &repo_root,
                            droska_protocol::TranscriptOutcome::Failed,
                            Some(mark_err.to_string()),
                        );
                        return Err(mark_err);
                    }
                };
            let diff_note = if stat.trim().is_empty() {
                "no file changes".to_owned()
            } else {
                format!("partial workspace changes committed for inspection:\n{stat}")
            };
            let observed_outcome = format!(
                "Tool `{}` returned deterministic error ({:?}): {}. Worktree status: {diff_note}.",
                ticket_tc.tool, err.code, err.message
            );
            let failure_hypothesis = format!(
                "Deterministic tool error during `{}` execution; inspect the error and workspace state to identify blocking prerequisites.",
                ticket_tc.tool
            );
            let revert_requested = match ticket::dispatch(
                Role::Verifier,
                &TicketAction::RequestRevert(TicketRequestRevertArgs {
                    root: root_str.clone(),
                    id: updated.id.clone(),
                    observed_outcome,
                    failure_hypothesis,
                }),
            ) {
                Ok(TicketOutput::RequestRevert(t)) => t,
                Ok(other) => unreachable!("unexpected RequestRevert output: {other:?}"),
                Err(req_err) => {
                    let _ = ticket::reset_to_commit(&repo_root, &pre_action_head);
                    recorder.push_tool_result(&ticket_tc.tool, None, req_err.message.clone(), None);
                    recorder.finish_and_record(
                        &repo_root,
                        droska_protocol::TranscriptOutcome::Failed,
                        Some(req_err.message.clone()),
                    );
                    return Err(req_err.into());
                }
            };
            log_tool_text_result("executor", &ticket_tc.tool, "err", &err_msg);
            recorder.push_tool_result(&ticket_tc.tool, None, err_msg.clone(), None);
            recorder.finish_and_record(
                &repo_root,
                droska_protocol::TranscriptOutcome::Failed,
                Some(err_msg),
            );
            return Ok((revert_requested, stat));
        }
    };

    let (updated, stat) = if let Some(gate) = &ticket.review_gate {
        let gate_desc = registry.descriptor(&gate.tool).ok_or_else(|| {
            let _ = ticket::reset_to_commit(&repo_root, &pre_action_head);
            ToolError {
                code: ToolErrorCode::NotFound,
                message: format!("unknown review_gate tool: {}", gate.tool),
            }
        })?;
        if gate_desc.name == "bash"
            || gate_desc.backend != ToolBackendKind::Rust
            || !gate_desc.is_read_only()
        {
            let _ = ticket::reset_to_commit(&repo_root, &pre_action_head);
            return Err(ToolError {
                code: ToolErrorCode::InvalidInput,
                message: format!(
                    "review_gate tool '{}' must be a read-only native Rust tool",
                    gate.tool
                ),
            }
            .into());
        }
        let gate_outcome =
            registry.invoke_json_in(Role::Requester, &gate.tool, gate.args.clone(), Some(&repo_root));
        let gate_failed_val = match gate_outcome {
            Ok(val) if val.get("success").and_then(serde_json::Value::as_bool) != Some(false) => {
                let ok_payload = serde_json::json!({
                    "tool": gate.tool,
                    "status": "ok",
                    "output": val,
                });
                log_tool_result("gate", &gate.tool, &ok_payload);
                None
            }
            Ok(val) => Some(serde_json::json!({
                "tool": gate.tool,
                "status": "ok",
                "output": val,
            })),
            Err(err) => Some(serde_json::json!({
                "tool": gate.tool,
                "status": "err",
                "error": err,
            })),
        };
        if let Some(gate_payload) = gate_failed_val {
            log_tool_result("gate", &gate.tool, &gate_payload);
            let gate_text =
                crate::backend::format_tool_result_for_log("gate", &gate.tool, &gate_payload);
            let diff_raw = ticket::uncommitted_diff(&repo_root).unwrap_or_default();
            let diff_section = if diff_raw.trim().is_empty() {
                String::new()
            } else {
                format!(
                    "\n\nAttempted diff (discarded before revision):\n{}",
                    truncate_with_marker(diff_raw, 8 * 1024)
                )
            };
            let gate_failure_report = format!("{gate_text}{diff_section}");
            if ticket.gate_revisions < ticket.max_gate_revisions {
                ticket::reset_to_commit(&repo_root, &pre_action_head)?;
                let marked = match ticket::dispatch(
                    Role::ToolExecutor,
                    &TicketAction::MarkGateFailed(TicketMarkGateFailedArgs {
                        root: root_str.clone(),
                        id: ticket.id.clone(),
                        gate_failure: gate_failure_report.clone(),
                    }),
                ) {
                    Ok(TicketOutput::MarkGateFailed(t)) => t,
                    Ok(other) => unreachable!("unexpected MarkGateFailed output: {other:?}"),
                    Err(err) => {
                        recorder.push_tool_result(&gate.tool, None, err.message.clone(), None);
                        recorder.finish_and_record(
                            &repo_root,
                            droska_protocol::TranscriptOutcome::Failed,
                            Some(err.message.clone()),
                        );
                        return Err(err.into());
                    }
                };
                recorder.push_tool_result(&gate.tool, None, gate_failure_report, None);
                recorder.finish_and_record(
                    &repo_root,
                    droska_protocol::TranscriptOutcome::Failed,
                    Some(format!("review_gate '{}' failed", gate.tool)),
                );
                return Ok((marked, String::new()));
            }
            let (exec_ticket, stat) = match commit_and_mark_executed(
                &repo_root,
                &root_str,
                ticket,
                &pre_action_head,
                |diff_stat| {
                    let base = format_ticket_tool_execution_summary(
                        &ticket_tc.tool,
                        &ticket_tc.args,
                        &output,
                        diff_stat,
                    );
                    format!("{base}\n\n### Review Gate Failed\n\n{gate_failure_report}")
                },
            ) {
                Ok(res) => res,
                Err(err) => {
                    let _ = ticket::reset_to_commit(&repo_root, &pre_action_head);
                    recorder.push_tool_result(&gate.tool, None, err.to_string(), None);
                    recorder.finish_and_record(
                        &repo_root,
                        droska_protocol::TranscriptOutcome::Failed,
                        Some(err.to_string()),
                    );
                    return Err(err);
                }
            };
            let revert_requested = match ticket::dispatch(
                Role::Verifier,
                &TicketAction::RequestRevert(TicketRequestRevertArgs {
                    root: root_str.clone(),
                    id: exec_ticket.id.clone(),
                    observed_outcome: gate_failure_report.clone(),
                    failure_hypothesis: "Deterministic review gate failed after exhausting in-place revision budget; inspect failure and identify blocking prerequisites.".to_owned(),
                }),
            ) {
                Ok(TicketOutput::RequestRevert(t)) => t,
                Ok(other) => unreachable!("unexpected RequestRevert output: {other:?}"),
                Err(err) => {
                    let _ = ticket::reset_to_commit(&repo_root, &pre_action_head);
                    recorder.push_tool_result(&gate.tool, None, err.message.clone(), None);
                    recorder.finish_and_record(
                        &repo_root,
                        droska_protocol::TranscriptOutcome::Failed,
                        Some(err.message.clone()),
                    );
                    return Err(err.into());
                }
            };
            recorder.push_tool_result(&gate.tool, None, gate_failure_report, None);
            recorder.finish_and_record(
                &repo_root,
                droska_protocol::TranscriptOutcome::Failed,
                Some(format!(
                    "review_gate '{}' failed (revision budget exhausted)",
                    gate.tool
                )),
            );
            return Ok((revert_requested, stat));
        }
        match commit_and_mark_executed(&repo_root, &root_str, ticket, &pre_action_head, |diff_stat| {
            format_ticket_tool_execution_summary(&ticket_tc.tool, &ticket_tc.args, &output, diff_stat)
        }) {
            Ok(res) => res,
            Err(err) => {
                let _ = ticket::reset_to_commit(&repo_root, &pre_action_head);
                recorder.push_tool_result(&ticket_tc.tool, None, err.to_string(), None);
                recorder.finish_and_record(
                    &repo_root,
                    droska_protocol::TranscriptOutcome::Failed,
                    Some(err.to_string()),
                );
                return Err(err);
            }
        }
    } else {
        match commit_and_mark_executed(&repo_root, &root_str, ticket, &pre_action_head, |diff_stat| {
            format_ticket_tool_execution_summary(&ticket_tc.tool, &ticket_tc.args, &output, diff_stat)
        }) {
            Ok(res) => res,
            Err(err) => {
                let _ = ticket::reset_to_commit(&repo_root, &pre_action_head);
                recorder.push_tool_result(&ticket_tc.tool, None, err.to_string(), None);
                recorder.finish_and_record(
                    &repo_root,
                    droska_protocol::TranscriptOutcome::Failed,
                    Some(err.to_string()),
                );
                return Err(err);
            }
        }
    };
    let summary = format_ticket_tool_execution_summary(&ticket_tc.tool, &ticket_tc.args, &output, &stat);
    log_tool_text_result("executor", &ticket_tc.tool, "ok", &summary);
    recorder.push_tool_result(&ticket_tc.tool, None, summary, None);
    recorder.finish_and_record(
        &repo_root,
        droska_protocol::TranscriptOutcome::Succeeded,
        None,
    );
    Ok((updated, stat))
}

fn select_ticket(root: &str, ticket_id: Option<&str>) -> Result<Ticket, AgentError> {
    if let Some(id) = ticket_id {
        match ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::Get(TicketGetArgs {
                root: root.to_owned(),
                id: id.to_owned(),
            }),
        )? {
            TicketOutput::Get(t) => return Ok(t),
            other => unreachable!("unexpected Get output: {other:?}"),
        }
    }

    for status in [TicketStatus::RevertRequested, TicketStatus::Open] {
        match ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::List(TicketListArgs {
                root: root.to_owned(),
                status: Some(status),
                subject: None,
                actor: None,
                query: None,
            }),
        )? {
            TicketOutput::List(out) => {
                if let Some(ticket) = out.tickets.into_iter().next() {
                    return Ok(ticket);
                }
            }
            other => unreachable!("unexpected List output: {other:?}"),
        }
    }

    Err(AgentError::InvalidArgs(
        "no open or revert_requested tickets found".to_owned(),
    ))
}

fn require_clean_before_action(repo_root: &Path) -> Result<(), AgentError> {
    let dirty = ticket::worktree_status(repo_root)?;
    if !dirty.is_empty() {
        return Err(AgentError::ContractViolation(format!(
            "working tree is dirty before executing ticket action:\n{dirty}"
        )));
    }
    Ok(())
}

fn commit_and_mark_executed(
    repo_root: &Path,
    root_str: &str,
    ticket: &Ticket,
    pre_action_head: &str,
    summary_builder: impl FnOnce(&str) -> String,
) -> Result<(Ticket, String), AgentError> {
    let action = ticket::commit_action_since(repo_root, &ticket.id, pre_action_head)?;
    let execution_summary = summary_builder(&action.diff_stat);
    let updated = match ticket::dispatch(
        Role::ToolExecutor,
        &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
            root: root_str.to_owned(),
            id: ticket.id.clone(),
            execution_summary,
        }),
    )? {
        TicketOutput::MarkExecuted(t) => t,
        other => unreachable!("unexpected MarkExecuted output: {other:?}"),
    };
    Ok((updated, action.diff_stat))
}

pub(crate) fn compute_revert_summary(repo_root: &Path, ticket_id: &str) -> Result<String, AgentError> {
    let diff = ticket::action_diff(repo_root, ticket_id)?;
    if diff.revert_diff_stat.trim().is_empty() {
        Ok(format!(
            "Removed action commit {} (no file changes)",
            diff.action_commit
        ))
    } else {
        Ok(diff.revert_diff_stat)
    }
}

pub fn finalize_revert(
    repo_root: &Path,
    root_str: &str,
    ticket_id: &str,
) -> Result<(Ticket, String), AgentError> {
    let _lock = droska_store::repo_lock::lock_repo(repo_root)?;
    let revert_summary = compute_revert_summary(repo_root, ticket_id)?;
    let updated = match ticket::dispatch(
        Role::ToolExecutor,
        &TicketAction::MarkReverted(TicketMarkRevertedArgs {
            root: root_str.to_owned(),
            id: ticket_id.to_owned(),
            revert_summary: revert_summary.clone(),
        }),
    )? {
        TicketOutput::MarkReverted(t) => t,
        other => unreachable!("unexpected MarkReverted output: {other:?}"),
    };
    Ok((updated, revert_summary))
}

fn handle_revert(
    repo_root: &Path,
    root_str: &str,
    ticket: &Ticket,
) -> Result<ExecutionOutcome, AgentError> {
    let (updated, revert_summary) = finalize_revert(repo_root, root_str, &ticket.id)?;
    Ok(ExecutionOutcome::Reverted {
        ticket: updated,
        revert_summary,
    })
}

fn execute_bash_prompt_and_mark_executed(
    repo_root: &Path,
    root_str: &str,
    ticket: &Ticket,
    user_prompt: &str,
    wizard_capture: Option<(&droska_protocol::ToolDescriptor, &str, &serde_json::Value)>,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<ExecutionOutcome, AgentError> {
    let _lock = droska_store::repo_lock::lock_repo(repo_root)?;
    require_clean_before_action(repo_root)?;
    let capture = wizard_capture.map(|(desc, instructions, args)| {
        (
            desc,
            instructions,
            args,
            droska_store::wizard_examples::now_timestamp(),
            std::time::Instant::now(),
            droska_store::wizard_examples::capture_pre_invocation(repo_root, desc.is_write()),
        )
    });
    let mut recorder = TranscriptRecorder::new(Role::ToolExecutor, "execute_wizard")
        .with_ticket(Some(ticket.id.clone()))
        .with_tools(vec![single_shot_wizard_bash_tool_schema()]);
    recorder.push_system(SINGLE_SHOT_WIZARD_SYSTEM_PROMPT);
    recorder.push_user(user_prompt);
    let command = {
        let cmd_res = generate_single_bash_command(
            SINGLE_SHOT_WIZARD_SYSTEM_PROMPT,
            user_prompt,
            backend,
            on_chunk,
        );
        recorder.set_token_trace(backend.take_token_trace());
        match cmd_res {
            Ok(cmd) => {
                recorder.push_assistant_parsed(&ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![droska_infer_proto::tokenizer::ToolCall {
                        id: None,
                        name: "bash".to_owned(),
                        arguments: serde_json::json!({ "command": cmd }),
                    }],
                });
                cmd
            }
            Err(err) => {
                if let Some((desc, instructions, args, started_at, started_instant, pre_snapshot)) =
                    capture
                {
                    let tool_err = ToolError {
                        code: match &err {
                            AgentError::Tool(e) => e.code,
                            AgentError::InvalidArgs(_) | AgentError::ContractViolation(_) => {
                                ToolErrorCode::InvalidInput
                            }
                            _ => ToolErrorCode::IoError,
                        },
                        message: match &err {
                            AgentError::Tool(e) => e.message.clone(),
                            other => other.to_string(),
                        },
                    };
                    if let Err(rec_err) = droska_store::wizard_examples::record_wizard_example(
                        droska_store::wizard_examples::RecordWizardExampleInput {
                            repo_root,
                            descriptor: desc,
                            instructions,
                            role: Role::ToolExecutor,
                            cwd: Some(repo_root),
                            git_head: pre_snapshot.git_head,
                            started_at,
                            finished_at: droska_store::wizard_examples::now_timestamp(),
                            duration_ms: started_instant.elapsed().as_millis() as u64,
                            args,
                            result: Err(&tool_err),
                            workspace_diff: None,
                        },
                    ) {
                        eprintln!(
                            "[wizard_examples] failed to record '{}' in {}: {}",
                            desc.name,
                            repo_root.display(),
                            rec_err.message
                        );
                    }
                }
                recorder.finish_and_record(
                    repo_root,
                    droska_protocol::TranscriptOutcome::Failed,
                    Some(err.to_string()),
                );
                return Err(err);
            }
        }
    };

    let pre_action_head = ticket::head_sha(repo_root)?;
    let bash_out = match droska_tools::invoke(
        Role::ToolExecutor,
        &ToolCall::Bash(BashArgs {
            command: command.clone(),
            cwd: root_str.to_owned(),
            timeout_ms: DEFAULT_BASH_TIMEOUT_MS,
        }),
    ) {
        Ok(ToolOutput::Bash(out)) => out,
        Ok(other) => unreachable!("unexpected Bash output: {other:?}"),
        Err(err) => {
            if let Some((desc, instructions, args, started_at, started_instant, pre_snapshot)) =
                capture
            {
                let workspace_diff =
                    droska_store::wizard_examples::compute_workspace_diff(repo_root, &pre_snapshot);
                if let Err(rec_err) = droska_store::wizard_examples::record_wizard_example(
                    droska_store::wizard_examples::RecordWizardExampleInput {
                        repo_root,
                        descriptor: desc,
                        instructions,
                        role: Role::ToolExecutor,
                        cwd: Some(repo_root),
                        git_head: pre_snapshot.git_head,
                        started_at,
                        finished_at: droska_store::wizard_examples::now_timestamp(),
                        duration_ms: started_instant.elapsed().as_millis() as u64,
                        args,
                        result: Err(&err),
                        workspace_diff,
                    },
                ) {
                    eprintln!(
                        "[wizard_examples] failed to record '{}' in {}: {}",
                        desc.name,
                        repo_root.display(),
                        rec_err.message
                    );
                }
            }
            let _ = ticket::reset_to_commit(repo_root, &pre_action_head);
            let err_msg = format!("tool error ({:?}): {}", err.code, err.message);
            recorder.finish_and_record(
                repo_root,
                droska_protocol::TranscriptOutcome::Failed,
                Some(err_msg),
            );
            return Err(err.into());
        }
    };
    if let Some((desc, instructions, args, started_at, started_instant, pre_snapshot)) = capture {
        let mut value = serde_json::to_value(&bash_out).unwrap_or(serde_json::Value::Null);
        if let Some(obj) = value.as_object_mut() {
            obj.insert(
                "command".to_owned(),
                serde_json::Value::String(command.clone()),
            );
        }
        let workspace_diff =
            droska_store::wizard_examples::compute_workspace_diff(repo_root, &pre_snapshot);
        if let Err(rec_err) = droska_store::wizard_examples::record_wizard_example(
            droska_store::wizard_examples::RecordWizardExampleInput {
                repo_root,
                descriptor: desc,
                instructions,
                role: Role::ToolExecutor,
                cwd: Some(repo_root),
                git_head: pre_snapshot.git_head,
                started_at,
                finished_at: droska_store::wizard_examples::now_timestamp(),
                duration_ms: started_instant.elapsed().as_millis() as u64,
                args,
                result: Ok(&value),
                workspace_diff,
            },
        ) {
            eprintln!(
                "[wizard_examples] failed to record '{}' in {}: {}",
                desc.name,
                repo_root.display(),
                rec_err.message
            );
        }
    }
    recorder.push_tool_result(
        "bash",
        None,
        format!("command: {command}\nstdout:\n{}\nstderr:\n{}", bash_out.stdout, bash_out.stderr),
        Some(bash_out.exit_code),
    );

    let (updated, stat) =
        match commit_and_mark_executed(repo_root, root_str, ticket, &pre_action_head, |diff_stat| {
            format_execution_summary(&command, &bash_out, diff_stat)
        }) {
            Ok(res) => res,
            Err(err) => {
                let _ = ticket::reset_to_commit(repo_root, &pre_action_head);
                recorder.finish_and_record(
                    repo_root,
                    droska_protocol::TranscriptOutcome::Failed,
                    Some(err.to_string()),
                );
                return Err(err);
            }
        };
    recorder.finish_and_record(repo_root, droska_protocol::TranscriptOutcome::Succeeded, None);

    Ok(ExecutionOutcome::Executed {
        ticket: updated,
        bash_command: command,
        bash_exit_code: bash_out.exit_code,
        diff_stat: stat,
    })
}

fn handle_open(
    repo_root: &Path,
    root_str: &str,
    ticket: &Ticket,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<ExecutionOutcome, AgentError> {
    let Some(ticket_tc) = &ticket.tool_call else {
        let user_prompt = build_raw_ticket_wizard_prompt(root_str, &ticket.rationale);
        return execute_bash_prompt_and_mark_executed(
            repo_root,
            root_str,
            ticket,
            &user_prompt,
            None,
            backend,
            on_chunk,
        );
    };

    let registry = ToolRegistry::with_builtin_tools_for_repo(repo_root, None)?;
    let desc = registry.descriptor(&ticket_tc.tool).ok_or_else(|| {
        AgentError::Tool(ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("unknown ticket tool_call tool: {}", ticket_tc.tool),
        })
    })?;
    if !registry.is_allowed(Role::ToolExecutor, &ticket_tc.tool) {
        return Err(AgentError::Tool(ToolError {
            code: ToolErrorCode::PermissionDenied,
            message: format!(
                "role ToolExecutor is not permitted to invoke '{}'",
                ticket_tc.tool
            ),
        }));
    }

    match desc.backend {
        ToolBackendKind::SingleShotWizard => {
            let spec = registry
                .wizard_spec(&ticket_tc.tool)
                .expect("wizard tool must have spec");
            if !desc.allowed_tools.iter().any(|t| t == "bash") {
                return Err(AgentError::Tool(ToolError {
                    code: ToolErrorCode::PermissionDenied,
                    message: format!(
                        "wizard tool '{}' is not permitted to invoke 'bash'",
                        desc.name
                    ),
                }));
            }
            let req = WizardToolRequest {
                descriptor: &desc,
                instructions: &spec.instructions,
                args: &ticket_tc.args,
                role: Role::ToolExecutor,
                cwd: Some(repo_root),
                registry: &registry,
            };
            let user_prompt = build_wizard_tool_user_prompt(root_str, &req);
            execute_bash_prompt_and_mark_executed(
                repo_root,
                root_str,
                ticket,
                &user_prompt,
                Some((&desc, &spec.instructions, &ticket_tc.args)),
                backend,
                on_chunk,
            )
        }
        ToolBackendKind::MultiShotWizard => Err(AgentError::ContractViolation(format!(
            "multi-shot wizard tool '{}' requires multi-turn execution via WizardExecutor / run_executor",
            desc.name
        ))),
        ToolBackendKind::Rust => {
            require_clean_before_action(repo_root)?;
            let pre_action_head = ticket::head_sha(repo_root)?;
            let output = match registry.invoke_json_in(
                Role::ToolExecutor,
                &ticket_tc.tool,
                ticket_tc.args.clone(),
                Some(repo_root),
            ) {
                Ok(out) => out,
                Err(err) => {
                    let _ = ticket::reset_to_commit(repo_root, &pre_action_head);
                    return Err(err.into());
                }
            };

            let exit_code = output
                .get("exit_code")
                .and_then(|v| v.as_i64())
                .unwrap_or(0) as i32;
            let bash_command = ticket_tc
                .args
                .get("command")
                .and_then(|v| v.as_str())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("tool:{}", ticket_tc.tool));

            let (updated, stat) = match commit_and_mark_executed(
                repo_root,
                root_str,
                ticket,
                &pre_action_head,
                |diff_stat| {
                    format_rust_tool_execution_summary(
                        &ticket_tc.tool,
                        &ticket_tc.args,
                        &output,
                        diff_stat,
                    )
                },
            ) {
                Ok(res) => res,
                Err(err) => {
                    let _ = ticket::reset_to_commit(repo_root, &pre_action_head);
                    return Err(err);
                }
            };

            Ok(ExecutionOutcome::Executed {
                ticket: updated,
                bash_command,
                bash_exit_code: exit_code,
                diff_stat: stat,
            })
        }
    }
}

/// Drive a single WoOT ticket cycle using an explicit [`ChatBackend`].
pub fn run_executor_with_backend(
    root: &Path,
    ticket_id: Option<&str>,
    backend: &mut dyn ChatBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<ExecutionOutcome, AgentError> {
    let root_str = root.to_string_lossy().into_owned();
    let repo_root = ticket::resolve_git_root(root)?;
    let ticket = select_ticket(&root_str, ticket_id)?;

    match ticket.status {
        TicketStatus::RevertRequested => handle_revert(&repo_root, &root_str, &ticket),
        TicketStatus::Open => handle_open(&repo_root, &root_str, &ticket, backend, on_chunk),
        other => Err(AgentError::ContractViolation(format!(
            "ticket {} has status {other:?}; executor handles only open or revert_requested",
            ticket.id
        ))),
    }
}

struct UnusedRustBackend;

impl ChatBackend for UnusedRustBackend {
    fn start_turn(
        &mut self,
        _: &str,
        _: &str,
        _: &[serde_json::Value],
        _: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        unreachable!("Rust-backed ticket tool_call must not invoke LLM backend")
    }

    fn continue_with_tool_results(
        &mut self,
        _: &[ToolResultMessage],
        _: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        unreachable!("Rust-backed ticket tool_call must not invoke LLM backend")
    }

    fn continue_with_user_message(
        &mut self,
        _: &str,
        _: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        unreachable!("Rust-backed ticket tool_call must not invoke LLM backend")
    }
}

/// Drive a single WoOT ticket cycle, lazy-loading local Qwen4 only for LLM-backed `open` tickets.
pub fn run_executor(
    cfg: &ExecutorConfig,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<ExecutionOutcome, AgentError> {
    let root_str = cfg.root.to_string_lossy().into_owned();
    let repo_root = ticket::resolve_git_root(&cfg.root)?;
    let ticket = select_ticket(&root_str, cfg.ticket_id.as_deref())?;

    match ticket.status {
        TicketStatus::RevertRequested => handle_revert(&repo_root, &root_str, &ticket),
        TicketStatus::Open => {
            let tool_backend = match &ticket.tool_call {
                Some(tc) => ToolRegistry::with_builtin_tools_for_repo(&repo_root, None)?
                    .descriptor(&tc.tool)
                    .map(|d| d.backend),
                None => None,
            };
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
            if tool_backend == Some(ToolBackendKind::MultiShotWizard) {
                let exec = Arc::new(AgentWizardExecutor::new(repo_root.clone(), provider));
                let reg = ToolRegistry::with_builtin_tools_for_repo(&repo_root, Some(exec))?;
                let (updated, diff_stat) =
                    execute_ticket_tool_call_with_stat(&reg, &repo_root, &ticket)?;
                let tc = ticket
                    .tool_call
                    .as_ref()
                    .expect("multi-shot wizard tool_call verified");
                return Ok(ExecutionOutcome::Executed {
                    ticket: updated,
                    bash_command: format!("multi_shot_wizard:{}", tc.tool),
                    bash_exit_code: 0,
                    diff_stat,
                });
            }

            let needs_llm = ticket.tool_call.is_none()
                || tool_backend == Some(ToolBackendKind::SingleShotWizard);
            if !needs_llm {
                let mut unused = UnusedRustBackend;
                return handle_open(&repo_root, &root_str, &ticket, &mut unused, on_chunk);
            }

            match &provider {
                BackendProvider::OpenAi {
                    client,
                    max_tokens,
                    temperature,
                } => {
                    let mut backend =
                        OpenAiChatBackend::new(Arc::clone(client), *max_tokens, *temperature);
                    handle_open(&repo_root, &root_str, &ticket, &mut backend, on_chunk)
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
                    handle_open(&repo_root, &root_str, &ticket, &mut backend, on_chunk)
                }
                BackendProvider::Pi(_) => {
                    unreachable!("ExecutorConfig never constructs BackendProvider::Pi")
                }
                BackendProvider::Qwen4Remote { .. } => {
                    unreachable!("ExecutorConfig never constructs BackendProvider::Qwen4Remote")
                }
            }
        }
        other => Err(AgentError::ContractViolation(format!(
            "ticket {} has status {other:?}; executor handles only open or revert_requested",
            ticket.id
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::process::Command;
    use std::sync::Mutex;

    use droska_protocol::{TicketOpenArgs, TicketRequestRevertArgs, TicketToolCall};
    use droska_tools::WizardExecutor;

    use super::*;

    struct ScriptedBackend {
        turn0: Option<ParsedAssistantResponse>,
        seen_system: String,
        seen_user: String,
        seen_tools_len: usize,
        seen_tool_name: String,
    }

    impl ScriptedBackend {
        fn new(turn0: ParsedAssistantResponse) -> Self {
            Self {
                turn0: Some(turn0),
                seen_system: String::new(),
                seen_user: String::new(),
                seen_tools_len: 0,
                seen_tool_name: String::new(),
            }
        }
    }

    impl ChatBackend for ScriptedBackend {
        fn start_turn(
            &mut self,
            system_prompt: &str,
            user_prompt: &str,
            tools: &[serde_json::Value],
            _on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_system = system_prompt.to_owned();
            self.seen_user = user_prompt.to_owned();
            self.seen_tools_len = tools.len();
            self.seen_tool_name = tools[0]["function"]["name"]
                .as_str()
                .unwrap_or("")
                .to_owned();
            Ok(self.turn0.take().unwrap())
        }

        fn continue_with_tool_results(
            &mut self,
            _: &[ToolResultMessage],
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            unreachable!("ScriptedBackend is single-turn only")
        }

        fn continue_with_user_message(
            &mut self,
            _: &str,
            _: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            unreachable!("ScriptedBackend is single-turn only")
        }
    }

    fn init_repo(label: &str) -> (PathBuf, String, Ticket) {
        let dir = std::env::temp_dir().join(format!("droska-woot-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        assert!(
            Command::new("git")
                .args(["-C", &dir.to_string_lossy(), "init", "-q"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .args(["-C", &dir.to_string_lossy(), "config", "user.email", "t@t"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .args(["-C", &dir.to_string_lossy(), "config", "user.name", "T"])
                .status()
                .unwrap()
                .success()
        );

        fs::write(dir.join("hello.txt"), "hello world\n").unwrap();
        assert!(
            Command::new("git")
                .args(["-C", &dir.to_string_lossy(), "add", "hello.txt"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .args(["-C", &dir.to_string_lossy(), "commit", "-q", "-m", "init"])
                .status()
                .unwrap()
                .success()
        );

        let root = dir.to_string_lossy().into_owned();
        let ticket = match ticket::dispatch(
            Role::Requester,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "SECRET_SUBJECT".to_owned(),
                rationale: "Replace world with droska in hello.txt".to_owned(),
                tool_call: None,
                predicted_outcome: "SECRET_PREDICTED_OUTCOME".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        (dir, root, ticket)
    }

    fn bash_call_resp(cmd: &str) -> ParsedAssistantResponse {
        ParsedAssistantResponse {
            reasoning_content: Some("edit directly".to_owned()),
            content: None,
            tool_calls: vec![droska_infer_proto::tokenizer::ToolCall {
                id: None,
                name: "bash".to_owned(),
                arguments: serde_json::json!({ "command": cmd }),
            }],
        }
    }

    #[test]
    fn full_execute_and_deterministic_revert_preserves_ticket_blindness() {
        let (dir, root, ticket) = init_repo("full");
        let cmd = "sed -i 's/world/droska/' hello.txt && touch added.txt && echo 'out-ok' && echo 'err-note' >&2";
        let mut backend = ScriptedBackend::new(bash_call_resp(cmd));

        let outcome = run_executor_with_backend(&dir, None, &mut backend, &mut |_| {}).unwrap();
        let summary_in_outcome = match outcome {
            ExecutionOutcome::Executed {
                ticket: updated,
                bash_exit_code,
                ..
            } => {
                assert_eq!(updated.status, TicketStatus::AwaitingVerification);
                assert_eq!(bash_exit_code, 0);
                updated.execution_summary.clone().unwrap()
            }
            other => panic!("expected Executed, got {other:?}"),
        };

        // Verify blind 1-turn context and single bash tool schema
        assert_eq!(backend.seen_tools_len, 1);
        assert_eq!(backend.seen_tool_name, "bash");
        assert!(backend.seen_user.contains(&ticket.rationale));
        assert!(!backend.seen_user.contains(&ticket.id));
        assert!(!backend.seen_user.contains("SECRET_SUBJECT"));
        assert!(!backend.seen_user.contains("SECRET_PREDICTED_OUTCOME"));
        assert!(!backend.seen_system.contains("After you receive"));
        assert!(!backend.seen_system.contains("reply with"));
        assert!(!backend.seen_system.contains("ticket_"));

        // Verify harness-formatted markdown execution_summary and .droska/tickets/<id>.md round-trip
        assert!(summary_in_outcome.contains("### Command"));
        assert!(summary_in_outcome.contains(cmd));
        assert!(summary_in_outcome.contains("### Exit Code"));
        assert!(summary_in_outcome.contains("`0`"));
        assert!(summary_in_outcome.contains("### Git Diff Stat"));
        assert!(summary_in_outcome.contains("hello.txt"));
        assert!(summary_in_outcome.contains("### Stdout"));
        assert!(summary_in_outcome.contains("out-ok"));
        assert!(summary_in_outcome.contains("### Stderr"));
        assert!(summary_in_outcome.contains("err-note"));

        let reloaded = select_ticket(&root, Some(&ticket.id)).unwrap();
        assert_eq!(
            reloaded.execution_summary.as_deref(),
            Some(summary_in_outcome.as_str())
        );

        assert_eq!(
            fs::read_to_string(dir.join("hello.txt")).unwrap(),
            "hello droska\n"
        );
        assert!(dir.join("added.txt").is_file());
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");

        // Git log contains C1 (open) -> C2 (action fixup) -> C3 (executed fixup)
        let action_diff = ticket::action_diff(&dir, &ticket.id).unwrap();
        assert!(action_diff.diff_stat.contains("hello.txt"));
        assert!(action_diff.diff_stat.contains("added.txt"));
        let log_before = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["log", "--format=%s%n%b"])
            .output()
            .unwrap();
        let log_before_str = String::from_utf8_lossy(&log_before.stdout);
        assert!(log_before_str.contains("Droska-Ticket-Phase: action"));
        assert!(log_before_str.contains("Droska-Ticket-Phase: executed"));

        // Verifier requests revert
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: root.clone(),
                id: ticket.id.clone(),
                observed_outcome: "added unexpected file".to_owned(),
                failure_hypothesis: "extra touch command".to_owned(),
            }),
        )
        .unwrap();

        // Dummy backend that panics if called (revert must NOT invoke LLM)
        struct NeverCalledBackend;
        impl ChatBackend for NeverCalledBackend {
            fn start_turn(
                &mut self,
                _: &str,
                _: &str,
                _: &[serde_json::Value],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                panic!("revert should not invoke LLM");
            }

            fn continue_with_tool_results(
                &mut self,
                _: &[ToolResultMessage],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                panic!("revert should not invoke LLM");
            }

            fn continue_with_user_message(
                &mut self,
                _: &str,
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                panic!("revert should not invoke LLM");
            }
        }

        let mut never = NeverCalledBackend;
        let rev_outcome = run_executor_with_backend(&dir, None, &mut never, &mut |_| {}).unwrap();
        match rev_outcome {
            ExecutionOutcome::Reverted {
                ticket: reverted,
                revert_summary,
            } => {
                assert_eq!(reverted.status, TicketStatus::Reverted);
                assert!(revert_summary.contains("hello.txt"));
                assert!(revert_summary.contains("added.txt"));
            }
            other => panic!("expected Reverted, got {other:?}"),
        }

        let log_after = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["log", "--format=%s%n%b"])
            .output()
            .unwrap();
        let log_after_str = String::from_utf8_lossy(&log_after.stdout);
        assert!(!log_after_str.contains("Droska-Ticket-Phase: action"));
        assert!(log_after_str.contains("Droska-Ticket-Phase: reverted"));

        assert_eq!(
            fs::read_to_string(dir.join("hello.txt")).unwrap(),
            "hello world\n"
        );
        assert!(!dir.join("added.txt").exists());
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");
        assert!(dir.join(".droska/tickets").join(format!("{}.md", ticket.id)).is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_zero_two_or_non_bash_calls() {
        // 1. Zero tool calls on Turn 0
        let (dir, root, ticket) = init_repo("zero");
        let mut b_zero = ScriptedBackend::new(ParsedAssistantResponse {
            reasoning_content: None,
            content: Some("I cannot do that".to_owned()),
            tool_calls: Vec::new(),
        });
        assert!(matches!(
            run_executor_with_backend(&dir, Some(&ticket.id), &mut b_zero, &mut |_| {}),
            Err(AgentError::ContractViolation(_))
        ));
        assert_eq!(
            select_ticket(&root, Some(&ticket.id)).unwrap().status,
            TicketStatus::Open
        );
        let _ = fs::remove_dir_all(&dir);

        // 2. Two tool calls on Turn 0 -> neither runs
        let (dir, root, ticket) = init_repo("two");
        let mut b_two = ScriptedBackend::new(ParsedAssistantResponse {
            reasoning_content: None,
            content: None,
            tool_calls: vec![
                droska_infer_proto::tokenizer::ToolCall {
                    id: None,
                    name: "bash".to_owned(),
                    arguments: serde_json::json!({ "command": "touch never1" }),
                },
                droska_infer_proto::tokenizer::ToolCall {
                    id: None,
                    name: "bash".to_owned(),
                    arguments: serde_json::json!({ "command": "touch never2" }),
                },
            ],
        });
        assert!(matches!(
            run_executor_with_backend(&dir, Some(&ticket.id), &mut b_two, &mut |_| {}),
            Err(AgentError::ContractViolation(_))
        ));
        assert!(!dir.join("never1").exists());
        assert_eq!(
            select_ticket(&root, Some(&ticket.id)).unwrap().status,
            TicketStatus::Open
        );
        let _ = fs::remove_dir_all(&dir);

        // 3. Wrong tool name on Turn 0
        let (dir, root, ticket) = init_repo("nonbash");
        let mut b_wrong = ScriptedBackend::new(ParsedAssistantResponse {
            reasoning_content: None,
            content: None,
            tool_calls: vec![droska_infer_proto::tokenizer::ToolCall {
                id: None,
                name: "read_file".to_owned(),
                arguments: serde_json::json!({ "path": "hello.txt" }),
            }],
        });
        assert!(matches!(
            run_executor_with_backend(&dir, Some(&ticket.id), &mut b_wrong, &mut |_| {}),
            Err(AgentError::ContractViolation(_))
        ));
        assert_eq!(
            select_ticket(&root, Some(&ticket.id)).unwrap().status,
            TicketStatus::Open
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_execution_summary_formats_flags_empty_fields_and_backticks() {
        let empty_out = BashOutput {
            exit_code: -1,
            stdout: String::new(),
            stderr: String::new(),
            truncated: true,
            timed_out: true,
        };
        let empty_md = format_execution_summary("sleep 60", &empty_out, "");
        assert!(empty_md.contains("`-1` (timed out, output truncated)"));
        assert!(empty_md.contains("### Git Diff Stat\n\n_(no file changes)_"));
        assert!(empty_md.contains("### Stdout\n\n_(empty)_"));
        assert!(empty_md.contains("### Stderr\n\n_(empty)_"));

        let (dir, root, ticket) = init_repo("fenced-summary");
        let tricky_out = BashOutput {
            exit_code: 0,
            stdout: "line1\n```rust\nfn main() {}\n```\n## Observed Outcome\nline2\n".to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        };
        let md = format_execution_summary("cat demo.rs", &tricky_out, "");
        assert!(md.contains("````text\nline1\n```rust\nfn main() {}\n```\n## Observed Outcome\nline2\n````"));

        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: root.clone(),
                id: ticket.id.clone(),
                execution_summary: md.clone(),
            }),
        )
        .unwrap();

        let reloaded = select_ticket(&root, Some(&ticket.id)).unwrap();
        assert_eq!(reloaded.status, TicketStatus::AwaitingVerification);
        assert_eq!(reloaded.execution_summary.as_deref(), Some(md.as_str()));
        assert_eq!(reloaded.observed_outcome, None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wizard_executor_enforces_allowed_tools_and_blocks_write_when_not_in_write_mode() {
        use std::sync::Arc;
        use droska_tools::ToolRegistry;

        struct MockWizardExecutor {
            root: PathBuf,
            backend: Mutex<ScriptedBackend>,
        }

        impl WizardExecutor for MockWizardExecutor {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, ToolError> {
                let mut guard = self.backend.lock().unwrap();
                execute_single_shot_wizard_tool_with_backend(
                    &self.root,
                    req,
                    &mut *guard,
                    &mut |_| {},
                )
            }
        }

        // 1. A read-only Wizard tool allowed only `grep` is rejected if routed through bash executor
        let (dir, _, _) = init_repo("wiz-ro-nobash");
        let exec_ro = Arc::new(MockWizardExecutor {
            root: dir.clone(),
            backend: Mutex::new(ScriptedBackend::new(bash_call_resp("cat hello.txt"))),
        });
        let mut reg_ro = ToolRegistry::with_builtin_tools(Some(exec_ro));
        reg_ro
            .register_single_shot_wizard(
                "wiz_grep_only",
                "Read-only wizard helper backed by grep",
                serde_json::json!({"type": "object"}),
                vec!["grep".to_owned()],
                "Inspect status without writing.",
            )
            .unwrap();
        let ro_err = reg_ro
            .invoke_json(Role::Requester, "wiz_grep_only", serde_json::json!({}))
            .unwrap_err();
        assert_eq!(ro_err.code, ToolErrorCode::PermissionDenied);
        let _ = fs::remove_dir_all(&dir);

        // 2. Built-in `touch_file` (`allowed_tools: ["bash"]`) rejects Requester and Verifier
        struct PanickingWizardExecutor;
        impl WizardExecutor for PanickingWizardExecutor {
            fn execute_wizard_tool(
                &self,
                _: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, ToolError> {
                panic!("write tool should not execute outside write mode");
            }
        }
        let reg_write =
            ToolRegistry::with_builtin_tools(Some(Arc::new(PanickingWizardExecutor)));
        for role in [Role::Requester, Role::Verifier] {
            let err = reg_write
                .invoke_json(
                    role,
                    "touch_file",
                    serde_json::json!({"path": "AGENTS.md"}),
                )
                .unwrap_err();
            assert_eq!(err.code, ToolErrorCode::PermissionDenied);
        }

        // 3. Human or ToolExecutor CAN invoke `touch_file` via WizardExecutor
        let (dir, _, _) = init_repo("wiz-touch");
        let exec_touch = Arc::new(MockWizardExecutor {
            root: dir.clone(),
            backend: Mutex::new(ScriptedBackend::new(bash_call_resp("touch -- AGENTS.md"))),
        });
        let reg_touch = ToolRegistry::with_builtin_tools(Some(exec_touch));
        let out = reg_touch
            .invoke_json(
                Role::ToolExecutor,
                "touch_file",
                serde_json::json!({"path": "AGENTS.md"}),
            )
            .unwrap();
        assert_eq!(out["exit_code"], 0);
        assert_eq!(fs::read_to_string(dir.join("AGENTS.md")).unwrap(), "");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn touch_file_ticket_hides_subject_and_rationale_and_reverts_cleanly() {
        let (dir, root, _) = init_repo("touch-agents");
        let opened = match ticket::dispatch(
            Role::Requester,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Add an empty AGENTS.md file".to_owned(),
                rationale:
                    "This is so that we have a place to put instructions for agents working in the repository."
                        .to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "touch_file".to_owned(),
                    args: serde_json::json!({ "path": "AGENTS.md" }),
                }),
                predicted_outcome:
                    "An empty AGENTS.md file should be created with no other changes to the repository or environment."
                        .to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let mut backend = ScriptedBackend::new(bash_call_resp("touch -- AGENTS.md"));
        let outcome =
            run_executor_with_backend(&dir, Some(&opened.id), &mut backend, &mut |_| {}).unwrap();
        match outcome {
            ExecutionOutcome::Executed {
                ticket,
                bash_exit_code,
                ..
            } => {
                assert_eq!(ticket.status, TicketStatus::AwaitingVerification);
                assert_eq!(bash_exit_code, 0);
            }
            other => panic!("expected Executed, got {other:?}"),
        }

        // Wizard prompt sees ONLY tool descriptor + instructions + args, NOT subject/rationale/predicted_outcome/id
        assert!(backend.seen_user.contains("touch_file"));
        assert!(backend.seen_user.contains("AGENTS.md"));
        assert!(!backend.seen_user.contains(&opened.id));
        assert!(!backend.seen_user.contains("Add an empty AGENTS.md file"));
        assert!(
            !backend
                .seen_user
                .contains("place to put instructions for agents")
        );
        assert!(
            !backend
                .seen_user
                .contains("with no other changes to the repository")
        );

        assert_eq!(fs::read_to_string(dir.join("AGENTS.md")).unwrap(), "");
        let touch_diff = ticket::action_diff(&dir, &opened.id).unwrap();
        assert!(touch_diff.diff_stat.contains("AGENTS.md"));

        // Reviewer requests revert -> deterministic revert removes AGENTS.md cleanly
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: root.clone(),
                id: opened.id.clone(),
                observed_outcome: "Testing deterministic revert".to_owned(),
                failure_hypothesis: "Exercise touch_file revert".to_owned(),
            }),
        )
        .unwrap();

        let cfg = ExecutorConfig {
            root: dir.clone(),
            ticket_id: Some(opened.id),
            model_dir: None,
            openai: None,
            reasoning_effort: ReasoningEffort::Low,
            max_tokens: 128,
            temperature: None,
        };
        let rev = run_executor(&cfg, &mut |_| {}).unwrap();
        assert!(matches!(
            rev,
            ExecutionOutcome::Reverted { ticket, .. } if ticket.status == TicketStatus::Reverted
        ));
        assert!(!dir.join("AGENTS.md").exists());
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");
        let log_after = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["log", "--format=%s%n%b"])
            .output()
            .unwrap();
        let log_after_str = String::from_utf8_lossy(&log_after.stdout);
        assert!(!log_after_str.contains("Droska-Ticket-Phase: action"));
        assert!(log_after_str.contains("Droska-Ticket-Phase: reverted"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rust_tool_call_runs_without_invoking_llm() {
        let (dir, root, _) = init_repo("rust-tc");
        let opened = match ticket::dispatch(
            Role::Requester,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Create rust_marker.txt via bash tool_call".to_owned(),
                rationale: "Verify Rust-backed ticket tool_call bypasses LLM load.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "bash".to_owned(),
                    args: serde_json::json!({
                        "command": "echo rust-ok > rust_marker.txt",
                        "cwd": root,
                        "timeout_ms": 5000
                    }),
                }),
                predicted_outcome: "rust_marker.txt exists with rust-ok".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let cfg = ExecutorConfig {
            root: dir.clone(),
            ticket_id: Some(opened.id),
            model_dir: Some(PathBuf::from("/nonexistent-never-loaded")),
            openai: None,
            reasoning_effort: ReasoningEffort::Low,
            max_tokens: 128,
            temperature: None,
        };
        let outcome = run_executor(&cfg, &mut |_| {}).unwrap();
        match outcome {
            ExecutionOutcome::Executed {
                ticket,
                bash_exit_code,
                ..
            } => {
                assert_eq!(ticket.status, TicketStatus::AwaitingVerification);
                assert_eq!(bash_exit_code, 0);
                let summary = ticket.execution_summary.as_deref().unwrap();
                assert!(summary.contains("### Tool\n\n`bash`"));
                assert!(summary.contains("rust_marker.txt"));
            }
            other => panic!("expected Executed, got {other:?}"),
        }
        assert_eq!(
            fs::read_to_string(dir.join("rust_marker.txt")).unwrap(),
            "rust-ok\n"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_lines_ticket_executes_via_wizard_and_reverts_cleanly() {
        let (dir, root, _) = init_repo("delete-lines");
        let target = dir.join("notes.txt");
        fs::write(&target, "line1\nline2\nline3\nline4\nline5\n").unwrap();
        for git_args in [
            vec!["add", "notes.txt"],
            vec!["commit", "-q", "-m", "add notes.txt"],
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

        let opened = match ticket::dispatch(
            Role::Requester,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Delete obsolete middle lines from notes.txt".to_owned(),
                rationale: "Lines 2 through 3 are no longer needed.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "delete_lines".to_owned(),
                    args: serde_json::json!({
                        "path": "notes.txt",
                        "start_line": 2,
                        "end_line": 3
                    }),
                }),
                predicted_outcome: "notes.txt contains only line1, line4, and line5.".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let mut backend =
            ScriptedBackend::new(bash_call_resp("test -f notes.txt && sed -i '2,3d' -- notes.txt"));
        let outcome =
            run_executor_with_backend(&dir, Some(&opened.id), &mut backend, &mut |_| {}).unwrap();
        assert!(matches!(
            outcome,
            ExecutionOutcome::Executed {
                bash_exit_code: 0,
                ..
            }
        ));

        assert!(backend.seen_user.contains("delete_lines"));
        assert!(backend.seen_user.contains("notes.txt"));
        assert!(backend.seen_user.contains("\"start_line\": 2"));
        assert!(backend.seen_user.contains("\"end_line\": 3"));
        assert!(!backend.seen_user.contains(&opened.id));
        assert!(
            !backend
                .seen_user
                .contains("Delete obsolete middle lines from notes.txt")
        );
        assert!(
            !backend
                .seen_user
                .contains("Lines 2 through 3 are no longer needed.")
        );
        assert!(
            !backend
                .seen_user
                .contains("notes.txt contains only line1, line4, and line5.")
        );

        assert_eq!(fs::read_to_string(&target).unwrap(), "line1\nline4\nline5\n");

        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root,
                id: opened.id.clone(),
                observed_outcome: "Testing deterministic revert for delete_lines".to_owned(),
                failure_hypothesis: "Exercise delete_lines revert".to_owned(),
            }),
        )
        .unwrap();

        let cfg = ExecutorConfig {
            root: dir.clone(),
            ticket_id: Some(opened.id),
            model_dir: None,
            openai: None,
            reasoning_effort: ReasoningEffort::Low,
            max_tokens: 128,
            temperature: None,
        };
        let rev = run_executor(&cfg, &mut |_| {}).unwrap();
        assert!(matches!(
            rev,
            ExecutionOutcome::Reverted { ticket, .. } if ticket.status == TicketStatus::Reverted
        ));
        assert_eq!(
            fs::read_to_string(&target).unwrap(),
            "line1\nline2\nline3\nline4\nline5\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn execute_ticket_tool_call_runs_wizard_tool_through_registry_with_ticket_cwd() {
        use std::sync::Arc;

        struct CwdTrackingWizardExecutor {
            seen_cwd: Mutex<Option<PathBuf>>,
            backend: Mutex<ScriptedBackend>,
        }

        impl WizardExecutor for CwdTrackingWizardExecutor {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, ToolError> {
                let cwd = req.cwd.expect("wizard request must receive repo cwd");
                *self.seen_cwd.lock().unwrap() = Some(cwd.to_path_buf());
                let mut guard = self.backend.lock().unwrap();
                execute_single_shot_wizard_tool_with_backend(cwd, req, &mut *guard, &mut |_| {})
            }
        }

        let (dir, root, _) = init_repo("exec-ticket-tc");
        let target = dir.join("notes.txt");
        fs::write(&target, "a\nb\nc\nd\n").unwrap();
        for git_args in [
            vec!["add", "notes.txt"],
            vec!["commit", "-q", "-m", "add notes.txt"],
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

        let opened = match ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root,
                subject: "Delete middle lines via registry".to_owned(),
                rationale: "Run wizard tool directly via execute_ticket_tool_call.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "delete_lines".to_owned(),
                    args: serde_json::json!({
                        "path": "notes.txt",
                        "start_line": 2,
                        "end_line": 3
                    }),
                }),
                predicted_outcome: "notes.txt keeps only a and d".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let mock = Arc::new(CwdTrackingWizardExecutor {
            seen_cwd: Mutex::new(None),
            backend: Mutex::new(ScriptedBackend::new(bash_call_resp(
                "test -f notes.txt && sed -i '2,3d' -- notes.txt",
            ))),
        });
        let registry = ToolRegistry::with_builtin_tools(Some(mock.clone()));

        let executed = execute_ticket_tool_call(&registry, &dir, &opened).unwrap();
        assert_eq!(executed.status, TicketStatus::AwaitingVerification);
        assert_eq!(
            *mock.seen_cwd.lock().unwrap(),
            Some(fs::canonicalize(&dir).unwrap())
        );
        assert_eq!(fs::read_to_string(&target).unwrap(), "a\nd\n");

        let summary = executed.execution_summary.as_deref().unwrap();
        assert!(summary.contains("### Tool\n\n`delete_lines`"));
        assert!(summary.contains("### Command"));
        assert!(summary.contains("notes.txt"));

        let log_out = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["log", "--format=%s%n%b"])
            .output()
            .unwrap();
        let log_str = String::from_utf8_lossy(&log_out.stdout);
        assert!(log_str.contains("Droska-Ticket-Phase: action"));
        assert!(log_str.contains("Droska-Ticket-Phase: executed"));

        let _ = fs::remove_dir_all(&dir);
    }

    struct ScriptedReviewBackend {
        turns: std::collections::VecDeque<ParsedAssistantResponse>,
        seen_system: String,
        seen_user: String,
        seen_tools: Vec<serde_json::Value>,
        seen_tool_results: Vec<Vec<ToolResultMessage>>,
    }

    impl ScriptedReviewBackend {
        fn new(turns: Vec<ParsedAssistantResponse>) -> Self {
            Self {
                turns: std::collections::VecDeque::from(turns),
                seen_system: String::new(),
                seen_user: String::new(),
                seen_tools: Vec::new(),
                seen_tool_results: Vec::new(),
            }
        }
    }

    impl ChatBackend for ScriptedReviewBackend {
        fn start_turn(
            &mut self,
            system_prompt: &str,
            user_prompt: &str,
            tools: &[serde_json::Value],
            _on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_system = system_prompt.to_owned();
            self.seen_user = user_prompt.to_owned();
            self.seen_tools = tools.to_vec();
            Ok(self.turns.pop_front().expect("unexpected start_turn"))
        }

        fn continue_with_tool_results(
            &mut self,
            results: &[ToolResultMessage],
            _on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            self.seen_tool_results.push(results.to_vec());
            Ok(self
                .turns
                .pop_front()
                .expect("unexpected continue_with_tool_results"))
        }

        fn continue_with_user_message(
            &mut self,
            _: &str,
            _on_chunk: &mut dyn FnMut(&str),
        ) -> Result<ParsedAssistantResponse, AgentError> {
            Ok(self
                .turns
                .pop_front()
                .expect("unexpected continue_with_user_message"))
        }
    }

    #[test]
    fn multi_shot_wizard_executes_multi_turn_allowed_tools_and_keeps_ticket_blind() {
        use std::sync::Arc;
        use droska_infer_proto::tokenizer::ToolCall as InferToolCall;

        struct ScriptedMultiShotExecutor {
            backend: Mutex<ScriptedReviewBackend>,
        }

        impl WizardExecutor for ScriptedMultiShotExecutor {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, ToolError> {
                let cwd = req.cwd.expect("multi-shot wizard must receive cwd");
                let mut guard = self.backend.lock().unwrap();
                execute_multi_shot_wizard_tool_with_backend(cwd, req, &mut *guard, &mut |_| {})
            }
        }

        let (dir, root, _) = init_repo("multishot-multi");
        let target = dir.join("config.txt");
        fs::write(&target, "before=1\n").unwrap();
        for git_args in [
            vec!["add", "config.txt"],
            vec!["commit", "-q", "-m", "add config.txt"],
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

        let exec = Arc::new(ScriptedMultiShotExecutor {
            backend: Mutex::new(ScriptedReviewBackend::new(vec![
                ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: Some("c1".to_owned()),
                        name: "read_file".to_owned(),
                        arguments: serde_json::json!({
                            "path": target.to_string_lossy()
                        }),
                    }],
                },
                ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: Some("c2".to_owned()),
                        name: "bash".to_owned(),
                        arguments: serde_json::json!({
                            "command": "printf 'after=2\\n' > config.txt"
                        }),
                    }],
                },
                ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("Updated config.txt from before=1 to after=2.".to_owned()),
                    tool_calls: Vec::new(),
                },
            ])),
        });

        let mut reg = ToolRegistry::with_builtin_tools(Some(exec.clone()));
        reg.register_multi_shot_wizard(
            "inspect_and_update",
            "Read a file then update it via bash.",
            serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
            vec!["read_file".to_owned(), "bash".to_owned()],
            "Inspect the target file with read_file before updating it.",
        )
        .unwrap();

        let opened = match ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "SECRET SUBJECT SHOULD BE HIDDEN".to_owned(),
                rationale: "SECRET RATIONALE SHOULD BE HIDDEN".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "inspect_and_update".to_owned(),
                    args: serde_json::json!({ "path": "config.txt" }),
                }),
                predicted_outcome: "SECRET PREDICTED OUTCOME".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let executed = execute_ticket_tool_call(&reg, &dir, &opened).unwrap();
        assert_eq!(executed.status, TicketStatus::AwaitingVerification);
        assert_eq!(fs::read_to_string(&target).unwrap(), "after=2\n");

        let guard = exec.backend.lock().unwrap();
        let schema_names: Vec<&str> = guard
            .seen_tools
            .iter()
            .filter_map(|s| s["function"]["name"].as_str())
            .collect();
        assert_eq!(schema_names, vec!["read_file", "bash"]);
        assert!(guard.seen_user.contains("inspect_and_update"));
        assert!(!guard.seen_user.contains("SECRET SUBJECT"));
        assert!(!guard.seen_user.contains("SECRET RATIONALE"));
        assert!(!guard.seen_user.contains("SECRET PREDICTED"));
        assert_eq!(guard.seen_tool_results.len(), 2);
        assert!(guard.seen_tool_results[0][0].content.contains("before=1"));
        assert!(guard.seen_tool_results[1][0].content.contains("\"exit_code\": 0"));

        let summary = executed.execution_summary.as_deref().unwrap();
        assert!(summary.contains("\"backend\": \"multi_shot_wizard\""));
        assert!(summary.contains("Updated config.txt"));

        // Verify deterministic revert removes the MultiShotWizard's action commit cleanly.
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root,
                id: opened.id.clone(),
                observed_outcome: "Test multi-shot wizard revert".to_owned(),
                failure_hypothesis: "Exercise multi-shot wizard revert".to_owned(),
            }),
        )
        .unwrap();
        finalize_revert(&dir, &dir.to_string_lossy(), &opened.id).unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "before=1\n");
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");
        let recorded = droska_store::wizard_examples::list_wizard_examples(
            &droska_protocol::ListWizardExamplesArgs {
                root: dir.to_string_lossy().into_owned(),
                wizard_name: Some("inspect_and_update".to_owned()),
                spec_hash: None,
                outcome: None,
                only_latest_spec: false,
                include_examples: true,
                max_examples: Some(5),
            },
        )
        .unwrap();
        assert_eq!(recorded.examples.len(), 1);
        assert_eq!(
            recorded.examples[0].subtool_sequence,
            vec!["read_file", "bash"]
        );
        assert!(
            recorded.examples[0]
                .workspace_diff
                .as_ref()
                .is_some_and(|d| d.changed_files.iter().any(|f| f.path == "config.txt"))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn single_shot_wizard_via_run_executor_records_example_and_survives_revert() {
        use droska_infer_proto::tokenizer::ToolCall as InferToolCall;

        let (dir, root, _) = init_repo("ss-wizard-example");
        let opened = match ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Create AGENTS.md".to_owned(),
                rationale: "Need AGENTS.md".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "touch_file".to_owned(),
                    args: serde_json::json!({ "path": "AGENTS.md" }),
                }),
                predicted_outcome: "AGENTS.md created".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let mut backend = ScriptedReviewBackend::new(vec![ParsedAssistantResponse {
            reasoning_content: None,
            content: None,
            tool_calls: vec![InferToolCall {
                id: Some("b1".to_owned()),
                name: "bash".to_owned(),
                arguments: serde_json::json!({ "command": "touch AGENTS.md" }),
            }],
        }]);
        run_executor_with_backend(&dir, Some(&opened.id), &mut backend, &mut |_| {}).unwrap();
        assert!(dir.join("AGENTS.md").is_file());

        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: root.clone(),
                id: opened.id.clone(),
                observed_outcome: "Revert test".to_owned(),
                failure_hypothesis: "Exercise wizard_examples survival".to_owned(),
            }),
        )
        .unwrap();
        finalize_revert(&dir, &root, &opened.id).unwrap();
        assert!(!dir.join("AGENTS.md").exists());
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");

        let listed = droska_store::wizard_examples::list_wizard_examples(
            &droska_protocol::ListWizardExamplesArgs {
                root,
                wizard_name: Some("touch_file".to_owned()),
                spec_hash: None,
                outcome: None,
                only_latest_spec: false,
                include_examples: true,
                max_examples: Some(5),
            },
        )
        .unwrap();
        assert_eq!(listed.examples.len(), 1);
        assert_eq!(listed.examples[0].commands, vec!["touch AGENTS.md"]);
        assert!(
            listed.examples[0]
                .workspace_diff
                .as_ref()
                .is_some_and(|d| d.changed_files.iter().any(|f| f.path == "AGENTS.md"))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_shot_wizard_enforces_strict_allowlist_and_lets_model_self_correct() {
        use std::sync::Arc;
        use droska_infer_proto::tokenizer::ToolCall as InferToolCall;

        struct ScriptedStrictExecutor {
            backend: Mutex<ScriptedReviewBackend>,
        }

        impl WizardExecutor for ScriptedStrictExecutor {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, ToolError> {
                let cwd = req.cwd.expect("multi-shot wizard must receive cwd");
                let mut guard = self.backend.lock().unwrap();
                execute_multi_shot_wizard_tool_with_backend(cwd, req, &mut *guard, &mut |_| {})
            }
        }

        let (dir, _, _) = init_repo("multishot-allowlist");
        let file = dir.join("note.txt");
        let forbidden = dir.join("should_not_exist.txt");
        fs::write(&file, "hello multi-shot\n").unwrap();

        let exec = Arc::new(ScriptedStrictExecutor {
            backend: Mutex::new(ScriptedReviewBackend::new(vec![
                ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: Some("bad1".to_owned()),
                        name: "bash".to_owned(),
                        arguments: serde_json::json!({
                            "command": format!("touch {}", forbidden.display())
                        }),
                    }],
                },
                ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: Some("ok1".to_owned()),
                        name: "read_file".to_owned(),
                        arguments: serde_json::json!({
                            "path": file.to_string_lossy()
                        }),
                    }],
                },
                ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("Inspected note.txt cleanly.".to_owned()),
                    tool_calls: Vec::new(),
                },
            ])),
        });

        let mut reg = ToolRegistry::with_builtin_tools(Some(exec.clone()));
        reg.register_multi_shot_wizard(
            "read_only_multi_shot",
            "Read-only multi-shot wizard limited to read_file.",
            serde_json::json!({ "type": "object" }),
            vec!["read_file".to_owned()],
            "Only call read_file.",
        )
        .unwrap();

        let out = reg
            .invoke_json_in(Role::Requester, "read_only_multi_shot", serde_json::json!({}), Some(&dir))
            .unwrap();
        assert!(!forbidden.exists(), "disallowed bash must never execute");
        assert_eq!(out["backend"], "multi_shot_wizard");
        assert_eq!(out["turns"], 3);
        assert_eq!(out["steps"][0]["status"], "err");
        assert_eq!(out["steps"][1]["status"], "ok");
        assert_eq!(out["summary"], "Inspected note.txt cleanly.");

        let guard = exec.backend.lock().unwrap();
        assert!(guard.seen_tool_results[0][0].content.contains("permission_denied"));
        assert!(guard.seen_tool_results[0][0].content.contains("not in allowed_tools"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_shot_wizard_enforces_tool_budget_and_finishes_with_summary() {
        use std::sync::Arc;
        use droska_infer_proto::tokenizer::ToolCall as InferToolCall;

        struct ScriptedWarnExecutor {
            backend: Mutex<ScriptedReviewBackend>,
        }

        impl WizardExecutor for ScriptedWarnExecutor {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, ToolError> {
                let cwd = req.cwd.expect("multi-shot wizard must receive cwd");
                let mut guard = self.backend.lock().unwrap();
                execute_multi_shot_wizard_tool_with_backend(cwd, req, &mut *guard, &mut |_| {})
            }
        }

        let (dir, _, _) = init_repo("multishot-budget");
        let file = dir.join("note.txt");
        fs::write(&file, "hello warning\n").unwrap();

        let mut turns: Vec<ParsedAssistantResponse> = (0..MULTI_SHOT_WIZARD_MAX_TOOL_TURNS + 1)
            .map(|idx| ParsedAssistantResponse {
                reasoning_content: None,
                content: None,
                tool_calls: vec![InferToolCall {
                    id: Some(format!("c{idx}")),
                    name: "read_file".to_owned(),
                    arguments: serde_json::json!({
                        "path": file.to_string_lossy()
                    }),
                }],
            })
            .collect();
        turns.push(ParsedAssistantResponse {
            reasoning_content: None,
            content: Some("Finished reading note.txt after budget refusal.".to_owned()),
            tool_calls: Vec::new(),
        });

        let exec = Arc::new(ScriptedWarnExecutor {
            backend: Mutex::new(ScriptedReviewBackend::new(turns)),
        });
        let mut reg = ToolRegistry::with_builtin_tools(Some(exec.clone()));
        reg.register_multi_shot_wizard(
            "read_only_warn_wizard",
            "Read-only multi-shot wizard testing tool budget refusal.",
            serde_json::json!({ "type": "object" }),
            vec!["read_file".to_owned()],
            "Read note.txt then summarize.",
        )
        .unwrap();

        let out = reg
            .invoke_json_in(
                Role::Requester,
                "read_only_warn_wizard",
                serde_json::json!({}),
                Some(&dir),
            )
            .unwrap();
        assert_eq!(out["turns"], MULTI_SHOT_WIZARD_MAX_TOOL_TURNS + 2);
        assert_eq!(
            out["steps"].as_array().unwrap().len(),
            MULTI_SHOT_WIZARD_MAX_TOOL_TURNS
        );
        assert_eq!(
            out["summary"],
            "Finished reading note.txt after budget refusal."
        );

        let guard = exec.backend.lock().unwrap();
        assert_eq!(
            guard.seen_tool_results.len(),
            MULTI_SHOT_WIZARD_MAX_TOOL_TURNS + 1
        );
        for res in &guard.seen_tool_results[..MULTI_SHOT_WIZARD_MAX_TOOL_TURNS - 1] {
            assert!(
                !res[0].content.contains("final_turn_warning"),
                "unexpected warning before tool budget limit: {}",
                res[0].content
            );
        }
        assert!(guard.seen_tool_results[MULTI_SHOT_WIZARD_MAX_TOOL_TURNS - 1][0]
            .content
            .contains("final_turn_warning"));
        assert!(guard.seen_tool_results[MULTI_SHOT_WIZARD_MAX_TOOL_TURNS][0]
            .content
            .contains("turn_budget_exhausted"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_shot_wizard_emits_progress_and_tool_logs() {
        use std::sync::Arc;
        use droska_infer_proto::tokenizer::ToolCall as InferToolCall;

        struct ChunkingBackend {
            step: usize,
            file_path: String,
        }

        impl ChatBackend for ChunkingBackend {
            fn start_turn(
                &mut self,
                _system_prompt: &str,
                _user_prompt: &str,
                _tools: &[serde_json::Value],
                on_chunk: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                self.step = 1;
                on_chunk("<think>inspecting</think>");
                Ok(ParsedAssistantResponse {
                    reasoning_content: Some("inspecting".to_owned()),
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: Some("c1".to_owned()),
                        name: "read_file".to_owned(),
                        arguments: serde_json::json!({ "path": self.file_path }),
                    }],
                })
            }

            fn continue_with_tool_results(
                &mut self,
                _results: &[ToolResultMessage],
                on_chunk: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                self.step += 1;
                on_chunk("All done.");
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("All done.".to_owned()),
                    tool_calls: Vec::new(),
                })
            }

            fn continue_with_user_message(
                &mut self,
                _message: &str,
                _on_chunk: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                unreachable!()
            }

            fn starts_in_thinking(&self) -> bool {
                false
            }
        }

        struct ProgressExec {
            file_path: String,
        }

        impl WizardExecutor for ProgressExec {
            fn execute_wizard_tool(
                &self,
                _req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, ToolError> {
                unreachable!("progress path should be invoked")
            }

            fn execute_wizard_tool_with_progress(
                &self,
                req: &WizardToolRequest<'_>,
                on_event: &mut dyn FnMut(WizardProgressEvent),
            ) -> Result<serde_json::Value, ToolError> {
                let cwd = req.cwd.expect("multi-shot wizard must receive cwd");
                let mut backend = ChunkingBackend {
                    step: 0,
                    file_path: self.file_path.clone(),
                };
                execute_multi_shot_wizard_tool_with_progress(
                    cwd,
                    req,
                    &mut backend,
                    &mut |_| {},
                    on_event,
                )
            }
        }

        let (dir, _, _) = init_repo("multishot-progress");
        let file = dir.join("note.txt");
        fs::write(&file, "hello progress\n").unwrap();

        let exec = Arc::new(ProgressExec {
            file_path: file.to_string_lossy().into_owned(),
        });
        let mut reg = ToolRegistry::with_builtin_tools(Some(exec));
        reg.register_multi_shot_wizard(
            "progress_wiz",
            "Test progress events.",
            serde_json::json!({ "type": "object" }),
            vec!["read_file".to_owned()],
            "Read note.txt then summarize.",
        )
        .unwrap();

        let mut events = Vec::new();
        let out = reg
            .invoke_json_in_with_progress(
                Role::Requester,
                "progress_wiz",
                serde_json::json!({}),
                Some(&dir),
                &mut |ev| events.push(ev),
            )
            .unwrap();
        assert_eq!(out["summary"], "All done.");
        assert!(events.iter().any(|e| matches!(e, WizardProgressEvent::TurnStart { .. })));
        assert!(events.iter().any(|e| matches!(e, WizardProgressEvent::Phase(p) if p.contains("read_file"))));
        assert!(events.iter().any(|e| matches!(e, WizardProgressEvent::Chunk(c) if c.contains("inspecting"))));
        assert!(events.iter().any(|e| matches!(e, WizardProgressEvent::Chunk(c) if c.contains("All done."))));
        assert!(events.iter().any(|e| matches!(e, WizardProgressEvent::Log(l) if l.starts_with("-> read_file"))));
        assert!(events.iter().any(|e| matches!(e, WizardProgressEvent::Log(l) if l.starts_with("<- read_file (ok)"))));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_shot_wizard_rejects_turn_one_prose_without_tool_calls() {
        use std::sync::Arc;
        struct Exec(Mutex<ScriptedReviewBackend>);
        impl WizardExecutor for Exec {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, ToolError> {
                let cwd = req.cwd.expect("multi-shot wizard must receive cwd");
                let mut guard = self.0.lock().unwrap();
                execute_multi_shot_wizard_tool_with_backend(cwd, req, &mut *guard, &mut |_| {})
            }
        }
        let (dir, _, _) = init_repo("msw-prose-only");
        let exec = Arc::new(Exec(Mutex::new(ScriptedReviewBackend::new(vec![
            ParsedAssistantResponse {
                reasoning_content: None,
                content: Some("Let me inspect the repository.".to_owned()),
                tool_calls: Vec::new(),
            },
        ]))));
        let mut reg = ToolRegistry::with_builtin_tools(Some(exec));
        reg.register_multi_shot_wizard(
            "demo_multi",
            "demo",
            serde_json::json!({ "type": "object" }),
            vec!["read_file".to_owned()],
            "Read a file first.",
        )
        .unwrap();
        let err = reg
            .invoke_json_in(Role::Requester, "demo_multi", serde_json::json!({}), Some(&dir))
            .unwrap_err();
        assert_eq!(err.code, ToolErrorCode::InvalidInput);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn execute_ticket_tool_call_preserves_partial_changes_and_requests_revert_on_deterministic_tool_error() {
        use droska_protocol::ToolTag;

        let (dir, root, _) = init_repo("det-tool-err");
        let target_file = dir.join("half_written.txt");
        let mut reg = ToolRegistry::with_builtin_tools(None);
        reg.register_rust(
            "failing_mutator",
            "Mutates a file then fails deterministically.",
            serde_json::json!({ "type": "object", "properties": {} }),
            vec![ToolTag::Write],
            Arc::new(move |_, _| {
                fs::write(&target_file, "partial").unwrap();
                Err(ToolError {
                    code: ToolErrorCode::InvalidInput,
                    message: "old_text not found".to_owned(),
                })
            }),
        )
        .unwrap();

        let opened = match ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Try failing mutator".to_owned(),
                rationale: "Ensure deterministic tool errors preserve partial changes and request revert.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "failing_mutator".to_owned(),
                    args: serde_json::json!({}),
                }),
                predicted_outcome: "Completes cleanly.".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        let updated = execute_ticket_tool_call(&reg, &dir, &opened).unwrap();
        assert_eq!(updated.status, TicketStatus::RevertRequested);
        assert!(dir.join("half_written.txt").exists());
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");
        let summary = updated.execution_summary.as_deref().unwrap();
        assert!(summary.contains("### Tool Error"));
        assert!(summary.contains("old_text not found"));
        assert!(summary.contains("half_written.txt"));
        assert!(
            updated
                .observed_outcome
                .as_deref()
                .unwrap()
                .contains("old_text not found")
        );

        let (reverted, _) = finalize_revert(&dir, &root, &updated.id).unwrap();
        assert_eq!(reverted.status, TicketStatus::Reverted);
        assert!(!dir.join("half_written.txt").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn execute_ticket_tool_call_keeps_ticket_open_on_transient_tool_error() {
        use droska_protocol::ToolTag;

        let (dir, root, _) = init_repo("transient-tool-err");
        let mut reg = ToolRegistry::with_builtin_tools(None);
        reg.register_rust(
            "flaky_tool",
            "Fails with transient rate-limit error.",
            serde_json::json!({ "type": "object", "properties": {} }),
            vec![ToolTag::Write],
            Arc::new(|_, _| {
                Err(ToolError {
                    code: ToolErrorCode::IoError,
                    message: "429 rate-limited".to_owned(),
                })
            }),
        )
        .unwrap();

        let opened = match ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Try flaky tool".to_owned(),
                rationale: "Ensure transient tool errors leave ticket open for retry.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "flaky_tool".to_owned(),
                    args: serde_json::json!({}),
                }),
                predicted_outcome: "Completes cleanly.".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        assert!(execute_ticket_tool_call(&reg, &dir, &opened).is_err());
        assert_eq!(
            select_ticket(&root, Some(&opened.id)).unwrap().status,
            TicketStatus::Open
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_gate_passes_marks_gate_failed_with_clean_reset_and_escalates() {
        let (dir, root, _) = init_repo("review-gate-exec");
        fs::write(
            dir.join(".droska.yml"),
            "review_gate:\n  tool: python__run_doctests\n  args:\n    path: solution.py\n  max_revisions: 1\n",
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

        let reg = ToolRegistry::with_builtin_tools_for_repo(&dir, None).unwrap();
        let opened = match ticket::dispatch(
            Role::Requester,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Implement inc".to_owned(),
                rationale: "Make doctest pass.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "edit_file".to_owned(),
                    args: serde_json::json!({
                        "path": "solution.py",
                        "old_text": "    pass",
                        "new_text": "    return x + 2"
                    }),
                }),
                predicted_outcome: "Doctest passes.".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        // 1) Failing gate with budget remaining resets worktree and marks GateFailed.
        let gf = execute_ticket_tool_call(&reg, &dir, &opened).unwrap();
        assert_eq!(gf.status, TicketStatus::GateFailed);
        assert!(gf.last_gate_failure.as_deref().unwrap().contains("Failed example"));
        assert!(fs::read_to_string(dir.join("solution.py")).unwrap().contains("pass"));
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");

        // 2) Revise with passing edit -> AwaitingVerification.
        let revised_ok = match ticket::dispatch(
            Role::Requester,
            &TicketAction::Revise(droska_protocol::TicketReviseArgs {
                root: root.clone(),
                id: opened.id.clone(),
                subject: None,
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
        )
        .unwrap()
        {
            TicketOutput::Revise(t) => t,
            other => panic!("expected Revise, got {other:?}"),
        };
        let passed = execute_ticket_tool_call(&reg, &dir, &revised_ok).unwrap();
        assert_eq!(passed.status, TicketStatus::AwaitingVerification);

        // 3) Failing gate when gate_revisions == max_gate_revisions escalates to RevertRequested.
        let _ = ticket::reset_to_commit(&dir, &ticket::head_sha(&dir).unwrap());
        let (dir2, root2, _) = init_repo("review-gate-exhausted");
        fs::write(
            dir2.join(".droska.yml"),
            "review_gate:\n  tool: python__run_doctests\n  args:\n    path: solution.py\n  max_revisions: 0\n",
        )
        .unwrap();
        fs::write(
            dir2.join("solution.py"),
            "def inc(x: int) -> int:\n    \"\"\"\n    >>> inc(1)\n    2\n    \"\"\"\n    pass\n",
        )
        .unwrap();
        for git_args in [
            vec!["add", ".droska.yml", "solution.py"],
            vec!["commit", "-q", "-m", "Add solution stub and 0-rev gate"],
        ] {
            assert!(
                std::process::Command::new("git")
                    .arg("-C")
                    .arg(&dir2)
                    .args(git_args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        let reg2 = ToolRegistry::with_builtin_tools_for_repo(&dir2, None).unwrap();
        let t2 = match ticket::dispatch(
            Role::Requester,
            &TicketAction::Open(TicketOpenArgs {
                root: root2,
                subject: "Implement inc wrong".to_owned(),
                rationale: "Exhaust budget.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "edit_file".to_owned(),
                    args: serde_json::json!({
                        "path": "solution.py",
                        "old_text": "    pass",
                        "new_text": "    return x + 99"
                    }),
                }),
                predicted_outcome: "Doctest passes.".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };
        let rev_req = execute_ticket_tool_call(&reg2, &dir2, &t2).unwrap();
        assert_eq!(rev_req.status, TicketStatus::RevertRequested);
        assert!(rev_req.observed_outcome.as_deref().unwrap().contains("Failed example"));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }
}
