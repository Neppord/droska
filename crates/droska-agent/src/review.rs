use std::path::{Path, PathBuf};
use std::sync::Arc;

use droska_infer::generate::{ChatSession, SamplingConfig};
use droska_infer::model::Qwen4Model;
use droska_infer::tokenizer::{
    ChatMessage, ParsedAssistantResponse, Qwen4Tokenizer, ReasoningEffort,
};
use droska_protocol::{
    Actor, Role, SimAction, SimGetArgs, SimKeepArgs, SimListArgs, SimOutput,
    SimRequestRevertArgs, SimStatus, SimTicket, TranscriptOutcome,
};
use droska_tools::sim::{self, ActionDiff};
use droska_tools::{DEFAULT_BASH_TIMEOUT_MS, ToolRegistry};

use crate::error::AgentError;
use crate::openai::{OpenAiChatBackend, OpenAiClient, OpenAiConfig};
use crate::shared_model::SharedQwen4;
use crate::transcript_recorder::TranscriptRecorder;
use crate::woot::finalize_revert;

pub const DEFAULT_REVIEW_MAX_TURNS: usize = 16;
pub const REVIEW_MAX_TOOL_TURNS: usize = 12;
const MAX_DIFF_BYTES: usize = 16 * 1024;
const MAX_TOOL_OUTPUT_BYTES: usize = 24 * 1024;
const DEFAULT_TOP_K: usize = 20;
const DEFAULT_TOP_P: f32 = 0.95;

pub const REVIEW_SYSTEM_PROMPT: &str = "\
You are the Reviewer (Verifier) for a droska SIM ticket. \
Inspect the SIM ticket, execution summary, and git action diff, then verify whether the Predicted Outcome actually holds cleanly with no unintended side effects. \
You have read-only workspace tools (`list_dir`, `read_file`, `grep`, `recursive_grep`, `find_files`, `git_log`, `git_diff`, `search_transcripts`, `get_transcript`, `rust__diagnostics`, `rust__find_references`) as well as `bash` to run tests or the application under development. \
CRITICAL: Keep the source directory clean — do NOT create, edit, delete, or commit tracked or non-gitignored files. If any source or non-ignored file is left dirty or git HEAD changes when review finishes, the review and ticket are invalidated and reverted automatically. \
Keep verification focused (you have a strict tool turn budget) and emit `keep` or `revert` as soon as you have verified the Predicted Outcome. \
When you finish verifying, emit strictly one verdict tool call: `keep` (if the predicted outcome holds cleanly) or `revert` (if it failed or had side effects).";

/// Configuration for running one Reviewer cycle.
#[derive(Debug, Clone)]
pub struct ReviewConfig {
    pub root: PathBuf,
    pub ticket_id: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub openai: Option<OpenAiConfig>,
    pub reasoning_effort: ReasoningEffort,
    pub max_tokens: usize,
    pub temperature: f32,
}

/// One serialized tool execution result paired back to its optional model call ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResultMessage {
    pub call_id: Option<String>,
    pub content: String,
}

/// Outcome produced after verifying one `awaiting_verification` SIM ticket.
#[derive(Debug, Clone)]
pub enum ReviewOutcome {
    Kept {
        ticket: SimTicket,
        turns: usize,
    },
    RevertRequested {
        ticket: SimTicket,
        turns: usize,
    },
    InvalidatedAndRevertRequested {
        ticket: SimTicket,
        dirty_status: String,
        turns: usize,
    },
    Reverted {
        ticket: SimTicket,
        revert_summary: String,
        turns: usize,
    },
    InvalidatedAndReverted {
        ticket: SimTicket,
        dirty_status: String,
        revert_summary: String,
        turns: usize,
    },
}

/// Multi-turn model backend for driving the Reviewer verification loop.
pub trait ReviewBackend {
    fn start_turn(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[serde_json::Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError>;

    fn continue_with_tool_results(
        &mut self,
        results: &[ToolResultMessage],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError>;
}

/// Local Qwen4 multi-turn backend preserving KV/GDN/PLE state via [`ChatSession`].
pub struct Qwen4ReviewBackend<'a> {
    tokenizer: &'a Qwen4Tokenizer,
    session: ChatSession<'a>,
    effort: ReasoningEffort,
    max_tokens: usize,
    sampling: SamplingConfig,
}

impl<'a> Qwen4ReviewBackend<'a> {
    pub fn new(
        model: &'a Qwen4Model,
        tokenizer: &'a Qwen4Tokenizer,
        effort: ReasoningEffort,
        max_tokens: usize,
        temperature: f32,
    ) -> Result<Self, AgentError> {
        let sampling = if temperature <= 0.0 {
            SamplingConfig::greedy()
        } else {
            SamplingConfig {
                temperature,
                top_k: DEFAULT_TOP_K,
                top_p: DEFAULT_TOP_P,
                seed: None,
            }
        };
        Ok(Self {
            tokenizer,
            session: ChatSession::new(model, tokenizer, None)?,
            effort,
            max_tokens,
            sampling,
        })
    }
}

impl ReviewBackend for Qwen4ReviewBackend<'_> {
    fn start_turn(
        &mut self,
        system_prompt: &str,
        user_prompt: &str,
        tools: &[serde_json::Value],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let msgs = [
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_prompt),
        ];
        let prompt_ids = self
            .tokenizer
            .encode_chat(&msgs, tools, true, self.effort, true)?;
        let _ = self.session.append_tokens(&prompt_ids)?;
        let turn = self
            .session
            .generate_turn(self.max_tokens, &self.sampling, on_chunk)?;
        if turn.stop_token.is_none() {
            return Err(AgentError::ContractViolation(
                "local Qwen4 response hit max_tokens before stop token".to_owned(),
            ));
        }
        Ok(self
            .tokenizer
            .parse_generated_turn(&turn.generated_ids, self.effort)?)
    }

    fn continue_with_tool_results(
        &mut self,
        results: &[ToolResultMessage],
        on_chunk: &mut dyn FnMut(&str),
    ) -> Result<ParsedAssistantResponse, AgentError> {
        let combined;
        let tool_output = if results.len() == 1 {
            &results[0].content
        } else {
            let values: Vec<serde_json::Value> = results
                .iter()
                .map(|r| {
                    serde_json::from_str::<serde_json::Value>(&r.content)
                        .unwrap_or_else(|_| serde_json::Value::String(r.content.clone()))
                })
                .collect();
            combined = serde_json::to_string_pretty(&values)?;
            &combined
        };
        let suffix_ids = self
            .tokenizer
            .encode_tool_turn_suffix(tool_output, self.effort)?;
        let _ = self.session.append_tokens(&suffix_ids)?;
        let turn = self
            .session
            .generate_turn(self.max_tokens, &self.sampling, on_chunk)?;
        if turn.stop_token.is_none() {
            return Err(AgentError::ContractViolation(
                "local Qwen4 response hit max_tokens before stop token".to_owned(),
            ));
        }
        Ok(self
            .tokenizer
            .parse_generated_turn(&turn.generated_ids, self.effort)?)
    }
}

/// Build the Qwen4 tool schemas exposed to the Reviewer (`Verifier` tools + `keep` / `revert`).
pub fn review_tool_schemas() -> Vec<serde_json::Value> {
    let registry = ToolRegistry::with_builtin_tools(None);
    let mut tools = Vec::new();

    for desc in registry.descriptors_for_role(Role::Verifier) {
        if desc.name == "bash" {
            continue;
        }
        tools.push(serde_json::json!({
            "type": "function",
            "function": {
                "name": desc.name,
                "description": desc.description,
                "parameters": desc.parameters,
            }
        }));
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
                        "description": "Optional working directory (defaults to the SIM root)."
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
            "description": "Terminal verdict: accept the executed SIM ticket because its Predicted Outcome was verified cleanly.",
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
            "description": "Terminal verdict: reject the executed SIM ticket and revert its action commit.",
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

fn truncate_utf8(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}

/// Build the user prompt delivering the SIM ticket, execution summary, and git action diff.
pub fn build_review_user_prompt(root: &str, ticket: &SimTicket, diff: &ActionDiff) -> String {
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
        "Working directory: {root}\n\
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

fn require_non_blank_field(
    args: &serde_json::Value,
    tool_name: &str,
    field: &str,
) -> Result<String, AgentError> {
    args.get(field)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| {
            AgentError::ContractViolation(format!(
                "{tool_name} call missing non-empty '{field}'"
            ))
        })
}

fn parse_verdict_call(call: &droska_infer::tokenizer::ToolCall) -> Result<Option<Verdict>, AgentError> {
    match call.name.as_str() {
        "keep" => Ok(Some(Verdict::Keep {
            observed_outcome: require_non_blank_field(&call.arguments, "keep", "observed_outcome")?,
        })),
        "revert" => Ok(Some(Verdict::Revert {
            observed_outcome: require_non_blank_field(
                &call.arguments,
                "revert",
                "observed_outcome",
            )?,
            failure_hypothesis: require_non_blank_field(
                &call.arguments,
                "revert",
                "failure_hypothesis",
            )?,
        })),
        _ => Ok(None),
    }
}

fn select_review_ticket(root: &str, ticket_id: Option<&str>) -> Result<SimTicket, AgentError> {
    if let Some(id) = ticket_id {
        let ticket = match sim::dispatch(
            Role::Verifier,
            &SimAction::Get(SimGetArgs {
                root: root.to_owned(),
                id: id.to_owned(),
            }),
        )? {
            SimOutput::Get(t) => t,
            other => unreachable!("unexpected Get output: {other:?}"),
        };
        if ticket.status != SimStatus::AwaitingVerification {
            return Err(AgentError::ContractViolation(format!(
                "ticket {} has status {:?}; Reviewer handles only awaiting_verification",
                ticket.id, ticket.status
            )));
        }
        return Ok(ticket);
    }

    match sim::dispatch(
        Role::Verifier,
        &SimAction::List(SimListArgs {
            root: root.to_owned(),
            status: Some(SimStatus::AwaitingVerification),
            subject: None,
            actor: None,
            query: None,
        }),
    )? {
        SimOutput::List(out) => out.tickets.into_iter().next().ok_or_else(|| {
            AgentError::InvalidArgs("no awaiting_verification SIM tickets found".to_owned())
        }),
        other => unreachable!("unexpected List output: {other:?}"),
    }
}

fn prepare_review_inputs(
    root: &Path,
    ticket_id: Option<&str>,
) -> Result<(PathBuf, String, SimTicket, ActionDiff), AgentError> {
    let root_str = root.to_string_lossy().into_owned();
    let repo_root = sim::resolve_git_root(root)?;
    let ticket = select_review_ticket(&root_str, ticket_id)?;
    let dirty = sim::worktree_status(&repo_root)?;
    if !dirty.is_empty() {
        return Err(AgentError::ContractViolation(format!(
            "working tree is dirty before starting review:\n{dirty}"
        )));
    }
    let diff = sim::action_diff(&repo_root, &ticket.id)?;
    Ok((repo_root, root_str, ticket, diff))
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
    call: &droska_infer::tokenizer::ToolCall,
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

    match registry.invoke_json_in(Role::Verifier, &call.name, args, Some(Path::new(root_str))) {
        Ok(output) => serde_json::json!({
            "tool": call.name,
            "status": "ok",
            "output": output,
        }),
        Err(error) => serde_json::json!({
            "tool": call.name,
            "status": "err",
            "error": error,
        }),
    }
}

fn run_review_turns(
    root_str: &str,
    ticket: &SimTicket,
    diff: &ActionDiff,
    backend: &mut dyn ReviewBackend,
    recorder: &mut TranscriptRecorder,
    on_chunk: &mut dyn FnMut(&str),
) -> (Result<Verdict, AgentError>, usize) {
    let tools = review_tool_schemas();
    let user_prompt = build_review_user_prompt(root_str, ticket, diff);
    let registry = ToolRegistry::with_builtin_tools(None);

    recorder.push_system(REVIEW_SYSTEM_PROMPT);
    recorder.push_user(&user_prompt);
    let mut parsed = match backend.start_turn(REVIEW_SYSTEM_PROMPT, &user_prompt, &tools, on_chunk) {
        Ok(resp) => {
            recorder.push_assistant_parsed(&resp);
            resp
        }
        Err(err) => return (Err(err), 1),
    };

    for turn in 1..=DEFAULT_REVIEW_MAX_TURNS {
        if parsed.tool_calls.is_empty() {
            return (
                Err(AgentError::ContractViolation(
                    "Reviewer stopped without emitting a tool call or keep/revert verdict"
                        .to_owned(),
                )),
                turn,
            );
        }

        let mut verdicts = Vec::new();
        let mut tool_calls = Vec::new();
        let mut verdict_errors: Vec<ToolResultMessage> = Vec::new();
        for call in &parsed.tool_calls {
            match parse_verdict_call(call) {
                Ok(Some(v)) => verdicts.push(v),
                Ok(None) => tool_calls.push(call),
                Err(err) => {
                    if turn == DEFAULT_REVIEW_MAX_TURNS {
                        return (Err(err), turn);
                    }
                    let content = serde_json::json!({
                        "tool": call.name,
                        "status": "err",
                        "error": err.to_string(),
                        "hint": "Fix the verdict tool arguments and emit strictly one valid `keep` or `revert` call."
                    })
                    .to_string();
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
                    "Reviewer emitted {} verdict calls in one turn; expected strictly 1",
                    verdicts.len()
                ))),
                turn,
            );
        }

        if let Some(verdict) = verdicts.pop() {
            if !tool_calls.is_empty() {
                return (
                    Err(AgentError::ContractViolation(
                        "Reviewer cannot mix workspace tool calls with terminal keep/revert verdict in one turn"
                            .to_owned(),
                    )),
                    turn,
                );
            }
            return (Ok(verdict), turn);
        }

        if turn == DEFAULT_REVIEW_MAX_TURNS {
            return (
                Err(AgentError::ContractViolation(format!(
                    "Reviewer exceeded {DEFAULT_REVIEW_MAX_TURNS} turns without calling keep or revert"
                ))),
                turn,
            );
        }

        let tool_names: Vec<&str> = tool_calls.iter().map(|c| c.name.as_str()).collect();
        let mut results = Vec::with_capacity(tool_calls.len());
        if turn > REVIEW_MAX_TOOL_TURNS {
            eprintln!(
                "[review] tool budget exhausted on turn {turn}/{DEFAULT_REVIEW_MAX_TURNS}; refusing tool(s): {}",
                tool_names.join(", ")
            );
            for call in tool_calls {
                let val = turn_budget_exhausted_result(
                    &call.name,
                    format!(
                        "Verification tool budget exhausted (turn {turn}/{DEFAULT_REVIEW_MAX_TURNS}). Do NOT call workspace tools again; emit `keep` or `revert` immediately."
                    ),
                );
                let raw_content = match serde_json::to_string_pretty(&val) {
                    Ok(s) => s,
                    Err(err) => return (Err(err.into()), turn),
                };
                let (head, was_trunc) = truncate_utf8(&raw_content, MAX_TOOL_OUTPUT_BYTES);
                let content = if was_trunc {
                    format!("{head}\n...[truncated]")
                } else {
                    raw_content
                };
                recorder.push_tool_result(&call.name, call.id.clone(), content.clone(), None);
                results.push(ToolResultMessage {
                    call_id: call.id.clone(),
                    content,
                });
            }
        } else {
            eprintln!("[review] executing tool(s): {}", tool_names.join(", "));
            for call in tool_calls {
                let mut val = invoke_review_tool(&registry, root_str, call);
                if turn == REVIEW_MAX_TOOL_TURNS {
                    attach_final_turn_warning(
                        &mut val,
                        format!(
                            "Verification tool budget reached ({REVIEW_MAX_TOOL_TURNS}/{REVIEW_MAX_TOOL_TURNS}): do NOT call more workspace tools. Emit `keep` or `revert` on the next turn."
                        ),
                    );
                }
                let raw_content = match serde_json::to_string_pretty(&val) {
                    Ok(s) => s,
                    Err(err) => return (Err(err.into()), turn),
                };
                let (head, was_trunc) = truncate_utf8(&raw_content, MAX_TOOL_OUTPUT_BYTES);
                let content = if was_trunc {
                    format!("{head}\n...[truncated]")
                } else {
                    raw_content
                };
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

    unreachable!("review turn loop always returns within 1..=DEFAULT_REVIEW_MAX_TURNS")
}

fn invalidate_and_revert(
    repo_root: &Path,
    root_str: &str,
    ticket_id: &str,
    dirty_status: String,
    turns: usize,
    auto_finalize_revert: bool,
) -> Result<ReviewOutcome, AgentError> {
    // Restore clean worktree before recording revert request so subsequent git/SIM operations succeed.
    sim::reset_worktree(repo_root)?;

    let observed_outcome = format!(
        "Review invalidated: source directory was modified during review:\n{dirty_status}"
    );
    let failure_hypothesis =
        "Review execution mutated tracked or untracked workspace files outside .gitignore, invalidating the review and SIM ticket."
            .to_owned();

    let requested = match sim::dispatch(
        Role::Verifier,
        &SimAction::RequestRevert(SimRequestRevertArgs {
            root: root_str.to_owned(),
            id: ticket_id.to_owned(),
            observed_outcome,
            failure_hypothesis,
        }),
    )? {
        SimOutput::RequestRevert(t) => t,
        other => unreachable!("unexpected RequestRevert output: {other:?}"),
    };

    if auto_finalize_revert {
        let (reverted, revert_summary) = finalize_revert(repo_root, root_str, ticket_id)?;
        Ok(ReviewOutcome::InvalidatedAndReverted {
            ticket: reverted,
            dirty_status,
            revert_summary,
            turns,
        })
    } else {
        Ok(ReviewOutcome::InvalidatedAndRevertRequested {
            ticket: requested,
            dirty_status,
            turns,
        })
    }
}

fn drive_review_with_prepared(
    repo_root: &Path,
    root_str: &str,
    ticket: &SimTicket,
    diff: &ActionDiff,
    backend: &mut dyn ReviewBackend,
    on_chunk: &mut dyn FnMut(&str),
    auto_finalize_revert: bool,
) -> Result<ReviewOutcome, AgentError> {
    let mut recorder = TranscriptRecorder::new(Role::Verifier, "verify")
        .with_sim_ticket(Some(ticket.id.clone()));
    let head_before = sim::head_sha(repo_root)?;
    let (verdict_res, turns) =
        run_review_turns(root_str, ticket, diff, backend, &mut recorder, on_chunk);

    // Always inspect git status and HEAD after review execution before accepting any verdict.
    let head_after = sim::head_sha(repo_root)?;
    let dirty_after = sim::worktree_status(repo_root)?;
    if head_after != head_before || !dirty_after.is_empty() {
        let reason = if head_after != head_before {
            let _ = sim::reset_to_commit(repo_root, &head_before);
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
    let res: Result<ReviewOutcome, AgentError> = (|| match verdict {
        Verdict::Keep { observed_outcome } => {
            let kept = match sim::dispatch(
                Role::Verifier,
                &SimAction::Keep(SimKeepArgs {
                    root: root_str.to_owned(),
                    id: ticket.id.clone(),
                    observed_outcome,
                }),
            )? {
                SimOutput::Keep(t) => t,
                other => unreachable!("unexpected Keep output: {other:?}"),
            };
            Ok(ReviewOutcome::Kept {
                ticket: kept,
                turns,
            })
        }
        Verdict::Revert {
            observed_outcome,
            failure_hypothesis,
        } => {
            let requested = match sim::dispatch(
                Role::Verifier,
                &SimAction::RequestRevert(SimRequestRevertArgs {
                    root: root_str.to_owned(),
                    id: ticket.id.clone(),
                    observed_outcome,
                    failure_hypothesis,
                }),
            )? {
                SimOutput::RequestRevert(t) => t,
                other => unreachable!("unexpected RequestRevert output: {other:?}"),
            };
            if auto_finalize_revert {
                let (reverted, revert_summary) = finalize_revert(repo_root, root_str, &ticket.id)?;
                Ok(ReviewOutcome::Reverted {
                    ticket: reverted,
                    revert_summary,
                    turns,
                })
            } else {
                Ok(ReviewOutcome::RevertRequested {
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

/// Drive a single Reviewer cycle using an explicit [`ReviewBackend`] (auto-finalizes reverts for CLI use).
pub fn run_review_with_backend(
    root: &Path,
    ticket_id: Option<&str>,
    backend: &mut dyn ReviewBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<ReviewOutcome, AgentError> {
    run_review_with_backend_opts(root, ticket_id, backend, on_chunk, true)
}

/// Drive a single Reviewer cycle for the event loop, leaving `RevertRequested -> Reverted` to the Tool Wizard phase.
pub fn run_review_for_event_loop_with_backend(
    root: &Path,
    ticket_id: Option<&str>,
    backend: &mut dyn ReviewBackend,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<ReviewOutcome, AgentError> {
    run_review_with_backend_opts(root, ticket_id, backend, on_chunk, false)
}

fn run_review_with_backend_opts(
    root: &Path,
    ticket_id: Option<&str>,
    backend: &mut dyn ReviewBackend,
    on_chunk: &mut dyn FnMut(&str),
    auto_finalize_revert: bool,
) -> Result<ReviewOutcome, AgentError> {
    let (repo_root, root_str, ticket, diff) = prepare_review_inputs(root, ticket_id)?;
    let outcome = drive_review_with_prepared(
        &repo_root,
        &root_str,
        &ticket,
        &diff,
        backend,
        on_chunk,
        auto_finalize_revert,
    )?;
    if matches!(&outcome, ReviewOutcome::Kept { ticket, .. } if ticket.verified_by != Some(Actor::Agent))
    {
        return Err(AgentError::ContractViolation(
            "kept ticket did not record agent verifier actor".to_owned(),
        ));
    }
    Ok(outcome)
}

/// Runtime reviewer interface invoked by the server event loop for `awaiting_verification` tickets.
pub trait SimReviewer: Send + Sync {
    fn review_ticket(&self, root: &Path, ticket_id: &str) -> Result<ReviewOutcome, AgentError>;
}

/// Reviewer runner sharing a lazy-loaded [`SharedQwen4`] instance.
pub struct Qwen4ReviewRunner {
    model: Arc<SharedQwen4>,
    reasoning_effort: ReasoningEffort,
    max_tokens: usize,
    temperature: f32,
}

impl Qwen4ReviewRunner {
    pub fn new(
        model: Arc<SharedQwen4>,
        reasoning_effort: ReasoningEffort,
        max_tokens: usize,
        temperature: f32,
    ) -> Self {
        Self {
            model,
            reasoning_effort,
            max_tokens,
            temperature,
        }
    }
}

impl SimReviewer for Qwen4ReviewRunner {
    fn review_ticket(&self, root: &Path, ticket_id: &str) -> Result<ReviewOutcome, AgentError> {
        let (repo_root, root_str, ticket, diff) = prepare_review_inputs(root, Some(ticket_id))?;
        eprintln!("[review] reviewing ticket {} in {}", ticket.id, root_str);

        let (tokenizer, model) = self.model.get_or_load()?;
        let mut backend = Qwen4ReviewBackend::new(
            model,
            tokenizer,
            self.reasoning_effort,
            self.max_tokens,
            self.temperature,
        )?;

        let outcome = drive_review_with_prepared(
            &repo_root,
            &root_str,
            &ticket,
            &diff,
            &mut backend,
            &mut |chunk| {
                use std::io::Write;
                let mut err = std::io::stderr().lock();
                let _ = err.write_all(chunk.as_bytes());
                let _ = err.flush();
            },
            false,
        )?;
        eprintln!();
        match &outcome {
            ReviewOutcome::Kept { turns, .. } => {
                eprintln!("[review] kept {} after {turns} turn(s)", ticket.id)
            }
            ReviewOutcome::RevertRequested { turns, .. } => {
                eprintln!("[review] requested revert for {} after {turns} turn(s)", ticket.id)
            }
            ReviewOutcome::InvalidatedAndRevertRequested { turns, .. } => {
                eprintln!(
                    "[review] invalidated and requested revert for {} after {turns} turn(s)",
                    ticket.id
                )
            }
            ReviewOutcome::Reverted { turns, .. } => {
                eprintln!("[review] reverted {} after {turns} turn(s)", ticket.id)
            }
            ReviewOutcome::InvalidatedAndReverted { turns, .. } => {
                eprintln!(
                    "[review] invalidated and reverted {} after {turns} turn(s)",
                    ticket.id
                )
            }
        }
        Ok(outcome)
    }
}

/// Drive a single Reviewer cycle, validating ticket and clean tree before running local Qwen4 or OpenAI.
pub fn run_review(
    cfg: &ReviewConfig,
    on_chunk: &mut dyn FnMut(&str),
) -> Result<ReviewOutcome, AgentError> {
    let (repo_root, root_str, ticket, diff) =
        prepare_review_inputs(&cfg.root, cfg.ticket_id.as_deref())?;

    if let Some(oa_cfg) = &cfg.openai {
        let client = Arc::new(OpenAiClient::new(oa_cfg.clone()));
        let mut backend =
            OpenAiChatBackend::new(client, Some(cfg.max_tokens), Some(cfg.temperature));
        return drive_review_with_prepared(
            &repo_root,
            &root_str,
            &ticket,
            &diff,
            &mut backend,
            on_chunk,
            true,
        );
    }

    let shared = SharedQwen4::new(cfg.model_dir.clone());
    let (tokenizer, model) = shared.get_or_load()?;
    let mut backend = Qwen4ReviewBackend::new(
        model,
        tokenizer,
        cfg.reasoning_effort,
        cfg.max_tokens,
        cfg.temperature,
    )?;

    drive_review_with_prepared(
        &repo_root,
        &root_str,
        &ticket,
        &diff,
        &mut backend,
        on_chunk,
        true,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use droska_infer::tokenizer::ToolCall as InferToolCall;
    use droska_protocol::{SimOpenArgs, SimToolCall};

    use super::*;
    use crate::woot::{WootBackend, run_woot_with_backend};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct ScriptedWootBackend {
        command: String,
    }

    impl WootBackend for ScriptedWootBackend {
        fn generate_bash_call(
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

    impl ReviewBackend for ScriptedReviewBackend {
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

    fn init_executed_repo(label: &str, bash_command: &str) -> (PathBuf, String, String, SimTicket) {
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

        let opened = match sim::dispatch(
            Role::Requester,
            &SimAction::Open(SimOpenArgs {
                root: root.clone(),
                subject: "Replace world with droska in hello.txt".to_owned(),
                rationale: "Greeting should say hello droska.".to_owned(),
                tool_call: Some(SimToolCall {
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
            SimOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        let mut woot_backend = ScriptedWootBackend {
            command: bash_command.to_owned(),
        };
        let woot_out =
            run_woot_with_backend(&dir, Some(&opened.id), &mut woot_backend, &mut |_| {}).unwrap();
        let executed_ticket = match woot_out {
            crate::woot::WootOutcome::Executed { ticket, .. } => ticket,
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

        let outcome =
            run_review_with_backend(&dir, Some(&ticket.id), &mut backend, &mut |_| {}).unwrap();
        match outcome {
            ReviewOutcome::Kept { ticket: kept, turns } => {
                assert_eq!(turns, 3);
                assert_eq!(kept.status, SimStatus::Kept);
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
        assert_eq!(sim::worktree_status(&dir).unwrap(), "");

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

        let outcome =
            run_review_with_backend(&dir, Some(&ticket.id), &mut backend, &mut |_| {}).unwrap();
        match outcome {
            ReviewOutcome::Reverted {
                ticket: reverted,
                revert_summary,
                turns,
            } => {
                assert_eq!(turns, 2);
                assert_eq!(reverted.status, SimStatus::Reverted);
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
        let reloaded = match sim::dispatch(
            Role::Verifier,
            &SimAction::Get(SimGetArgs {
                root,
                id: ticket.id,
            }),
        )
        .unwrap()
        {
            SimOutput::Get(t) => t,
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
        assert!(!log_str.contains("Droska-Sim-Phase: action"));
        assert!(log_str.contains("Droska-Sim-Phase: reverted"));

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

        let outcome =
            run_review_with_backend(&dir, Some(&ticket.id), &mut backend, &mut |_| {}).unwrap();
        match outcome {
            ReviewOutcome::InvalidatedAndReverted {
                ticket: reverted,
                dirty_status,
                turns,
                ..
            } => {
                assert_eq!(turns, 2);
                assert_eq!(reverted.status, SimStatus::Reverted);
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
        assert_eq!(sim::worktree_status(&dir).unwrap(), "");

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

        let outcome =
            run_review_with_backend(&dir, Some(&ticket.id), &mut backend, &mut |_| {}).unwrap();
        assert!(matches!(
            outcome,
            ReviewOutcome::Kept { ticket: kept, turns: 2 } if kept.status == SimStatus::Kept
        ));
        assert!(dir.join("target/check/out.log").is_file());
        assert_eq!(sim::worktree_status(&dir).unwrap(), "");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_enforces_tool_budget_and_recovers_with_verdict() {
        let (dir, _, _, ticket) =
            init_executed_repo("tool-budget", "printf 'hello droska\\n' > hello.txt");

        let mut turns: Vec<ParsedAssistantResponse> = (0..REVIEW_MAX_TOOL_TURNS)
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

        let mut backend = ScriptedReviewBackend::new(turns);
        let outcome =
            run_review_with_backend(&dir, Some(&ticket.id), &mut backend, &mut |_| {}).unwrap();
        match outcome {
            ReviewOutcome::Kept { ticket: kept, turns } => {
                assert_eq!(kept.status, SimStatus::Kept);
                assert_eq!(turns, REVIEW_MAX_TOOL_TURNS + 2);
            }
            other => panic!("expected Kept, got {other:?}"),
        }

        assert!(!dir.join("stray_should_not_run.txt").exists());
        assert_eq!(backend.seen_tool_outputs.len(), REVIEW_MAX_TOOL_TURNS + 1);
        for output in &backend.seen_tool_outputs[..REVIEW_MAX_TOOL_TURNS - 1] {
            assert!(
                !output.contains("final_turn_warning"),
                "unexpected warning before tool budget limit: {output}"
            );
        }
        assert!(backend.seen_tool_outputs[REVIEW_MAX_TOOL_TURNS - 1].contains("final_turn_warning"));
        assert!(backend.seen_tool_outputs[REVIEW_MAX_TOOL_TURNS].contains("turn_budget_exhausted"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_self_corrects_invalid_verdict_and_invalidates_if_head_moves() {
        let (dir, _, _, ticket) =
            init_executed_repo("self-correct", "printf 'world\\n' > hello.txt");

        // Turn 1 emits blank observed_outcome; turn 2 corrects and keeps.
        let mut backend = ScriptedReviewBackend::new(vec![
            resp_call("keep", serde_json::json!({ "observed_outcome": "   " })),
            resp_call("keep", serde_json::json!({ "observed_outcome": "hello.txt verified" })),
        ]);
        let outcome =
            run_review_with_backend(&dir, Some(&ticket.id), &mut backend, &mut |_| {}).unwrap();
        assert!(matches!(outcome, ReviewOutcome::Kept { turns: 2, .. }));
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
        let outcome2 =
            run_review_with_backend(&dir2, Some(&ticket2.id), &mut commit_backend, &mut |_| {})
                .unwrap();
        match outcome2 {
            ReviewOutcome::InvalidatedAndReverted { dirty_status, .. } => {
                assert!(dirty_status.contains("git HEAD moved"));
            }
            other => panic!("expected InvalidatedAndReverted, got {other:?}"),
        }
        assert!(!dir2.join("stray.txt").exists());
        assert!(!dir2.join("second.txt").exists());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }
}
