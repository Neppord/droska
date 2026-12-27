use droska_protocol::{
    ChatToolTrace, ChatTurn, MikadoAction, MikadoNodeStatus, MikadoOutput, Role, TicketAction,
    TicketOutput, TicketStatus, ToolError, TranscriptMessage, TranscriptOutcome,
};
use serde::{Deserialize, Serialize};

/// Initial filesystem context returned by `GET /api/context`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppContext {
    pub initial_dir: String,
    pub home_dir: Option<String>,
}

/// HTTP request envelope for `POST /api/ticket`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketRequest {
    pub role: Role,
    pub action: TicketAction,
}

/// Tagged outcome of a ticket action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum TicketResult {
    Ok { output: TicketOutput },
    Err { error: ToolError },
}

/// HTTP response envelope returned by `POST /api/ticket`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketResponse {
    pub role: Role,
    pub result: TicketResult,
}

/// Phase of work currently active or completed in the ticket event loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TicketWorkPhase {
    ExecutingTool,
    RevisingTicket,
    Verifying,
    Reverting,
}

/// Execution status for a ticket processed by the runtime event loop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum TicketExecutionStatus {
    Idle,
    Running {
        phase: TicketWorkPhase,
        label: String,
    },
    Completed {
        phase: TicketWorkPhase,
        label: String,
    },
    Failed {
        phase: TicketWorkPhase,
        label: String,
        error: String,
    },
}

/// HTTP request envelope for `POST /api/mikado`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoRequest {
    pub role: Role,
    pub action: MikadoAction,
}

/// Tagged outcome of a Mikado engine operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum MikadoResult {
    Ok { output: MikadoOutput },
    Err { error: ToolError },
}

/// HTTP response envelope returned by `POST /api/mikado`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoResponse {
    pub role: Role,
    pub result: MikadoResult,
}

/// Automated Mikado outer-loop phase driven by the runtime event loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MikadoWorkPhase {
    CreatingTicket,
    DiscoveringPrerequisites,
}

/// Execution status for automatic Mikado outer-loop agent work in the runtime event loop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum MikadoExecutionStatus {
    Idle,
    CreatingTicket {
        node_id: String,
    },
    DiscoveringPrerequisites {
        node_id: String,
        failed_ticket_id: String,
    },
    Completed {
        node_id: String,
        ticket_id: String,
    },
    PrerequisitesAdded {
        node_id: String,
        prerequisite_count: usize,
    },
    Failed {
        phase: MikadoWorkPhase,
        node_id: String,
        error: String,
    },
}

/// Execution state of a single evaluation challenge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalTaskStatus {
    Pending,
    Running,
    Passed,
    Failed,
}

/// How a completed evaluation challenge terminated, independent of grading outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalFinishReason {
    Completed,
    Timeout,
    TurnsExhausted,
    ContextExhausted,
    Error,
}

/// Live progress and timing metrics for one challenge inside an eval run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalChallengeProgress {
    pub task_id: String,
    pub slug: String,
    pub entry_point: String,
    pub status: EvalTaskStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<EvalFinishReason>,
    pub phase: Option<String>,
    pub duration_sec: Option<f64>,
    pub elapsed_sec: Option<f64>,
    pub eta_sec: Option<f64>,
    pub progress_pct: f64,
    pub tickets: usize,
    pub transcripts: usize,
    #[serde(default)]
    pub pp_tok_per_sec: Option<f64>,
    #[serde(default)]
    pub tg_tok_per_sec: Option<f64>,
    #[serde(default)]
    pub queue_sec: f64,
    #[serde(default)]
    pub prompt_tokens: usize,
    #[serde(default)]
    pub generated_tokens: usize,
    #[serde(default)]
    pub draft_accepted: usize,
    #[serde(default)]
    pub draft_proposed: usize,
    #[serde(default)]
    pub draft_steps: usize,
    #[serde(default)]
    pub mean_draft_accept_len: Option<f64>,
    pub clean_worktree: Option<bool>,
    pub droska_exit_code: Option<i32>,
    pub error: Option<String>,
    pub log_path: Option<String>,
}

/// Aggregate progress and ETA summary for one evaluation run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalRunSummary {
    pub run_name: String,
    pub benchmark: String,
    pub target: String,
    pub total_tasks: usize,
    pub completed_tasks: usize,
    pub passed_tasks: usize,
    pub failed_tasks: usize,
    pub running_tasks: usize,
    pub pending_tasks: usize,
    #[serde(default)]
    pub finished_clean_tasks: usize,
    #[serde(default)]
    pub timeout_tasks: usize,
    #[serde(default)]
    pub turns_exhausted_tasks: usize,
    #[serde(default)]
    pub context_exhausted_tasks: usize,
    #[serde(default)]
    pub error_tasks: usize,
    pub progress_pct: f64,
    pub pass_rate_pct: Option<f64>,
    pub avg_duration_sec: Option<f64>,
    pub eta_sec: Option<f64>,
    pub elapsed_sec: Option<f64>,
    pub total_tickets: usize,
    pub total_transcripts: usize,
    #[serde(default)]
    pub avg_pp_tok_per_sec: Option<f64>,
    #[serde(default)]
    pub avg_tg_tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_tg_tok_per_sec: Option<f64>,
    #[serde(default)]
    pub active_tg_slots: usize,
    #[serde(default)]
    pub avg_draft_accept_len: Option<f64>,
    #[serde(default)]
    pub draft_accept_rate_pct: Option<f64>,
    #[serde(default)]
    pub total_queue_sec: f64,
    #[serde(default)]
    pub queue_pct: Option<f64>,
    pub jobs: usize,
    pub updated_at_unix: f64,
}

/// Full summary plus per-challenge rows for one evaluation run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalRunDetail {
    pub summary: EvalRunSummary,
    pub challenges: Vec<EvalChallengeProgress>,
}

/// List of discovered evaluation runs under `<repo>/benchmarks/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalRunsList {
    pub runs_dir: String,
    pub runs: Vec<EvalRunSummary>,
}

/// Outcome icon category for one recorded agent/tool transcript step in a graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivityStepStatus {
    Succeeded,
    Reverted,
    Failed,
}

/// One chronological transcript step attached to a ticket edge, Mikado node, or orphan list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityTranscriptStep {
    pub id: String,
    pub status: ActivityStepStatus,
    pub label: String,
    pub role: Role,
    pub phase: String,
    pub message_count: usize,
}

/// One ticket edge nested under its Mikado node (with discovered prerequisites attached).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityTicketEdge {
    pub id: String,
    pub status: TicketStatus,
    pub subject: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    pub transcripts: Vec<ActivityTranscriptStep>,
    pub discovered_nodes: Vec<ActivityMikadoNode>,
}

/// One chronologically ordered child entry inside a [`ActivityMikadoNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActivityNodeItem {
    Ticket(ActivityTicketEdge),
    Transcript(ActivityTranscriptStep),
    ChildNode(ActivityMikadoNode),
}

/// One Mikado goal or prerequisite node in a shared CLI/UI activity graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityMikadoNode {
    pub id: String,
    pub is_goal: bool,
    pub status: MikadoNodeStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_state_label: Option<String>,
    pub completed: bool,
    pub description: String,
    pub items: Vec<ActivityNodeItem>,
}

/// Shared structured Mikado + ticket + transcript activity graph rendered by CLI and Web UI.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoActivityGraph {
    pub goals: Vec<ActivityMikadoNode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub orphan_tickets: Vec<ActivityTicketEdge>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub orphan_transcripts: Vec<ActivityTranscriptStep>,
}

/// Tail of one challenge's `droska.log` file, optionally paired with its live Mikado graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalChallengeLog {
    pub task_id: String,
    pub log_path: String,
    pub log_tail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<MikadoActivityGraph>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_phase: Option<String>,
}

/// One recorded transcript returned for Eval graph node/ticket drill-down (omits tool schemas & token_trace).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalChallengeTranscript {
    pub id: String,
    pub role: Role,
    pub phase: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mikado_goal_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mikado_node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub started_at: String,
    pub finished_at: String,
    pub outcome: TranscriptOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub messages: Vec<TranscriptMessage>,
}

/// Batch response for `GET /api/eval/runs/{benchmark}/{run_name}/logs/{slug}/transcripts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalChallengeTranscripts {
    pub transcripts: Vec<EvalChallengeTranscript>,
}

/// Request payload for `POST /api/chat` (ephemeral; never persisted to disk).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub messages: Vec<ChatTurn>,
}

/// Lifecycle state of an in-memory ephemeral chat job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatJobState {
    Running,
    Done,
    Error,
    Cancelled,
}

/// Perimeter drawer addressable by chat-driven UI actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiDrawer {
    Files,
    Tools,
    Mikado,
    Tickets,
    Eval,
    Chat,
}

/// Declarative UI action emitted by web-chat `ui__*` tools and executed live by `droska-web`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UiAction {
    OpenFile {
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        line: Option<usize>,
        #[serde(default)]
        open_drawer: bool,
    },
    SetDrawer {
        drawer: UiDrawer,
        open: bool,
        #[serde(default)]
        focus_main: bool,
    },
    OpenEval {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        benchmark: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        run_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        task_slug: Option<String>,
        #[serde(default)]
        open_drawer: bool,
    },
}

/// Live snapshot returned by `POST /api/chat` and `GET /api/chat/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatJobStatus {
    pub id: String,
    pub state: ChatJobState,
    pub phase: String,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub thinking_preview: String,
    #[serde(default)]
    pub stream_preview: String,
    #[serde(default)]
    pub tool_calls: Vec<ChatToolTrace>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ui_actions: Vec<UiAction>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One required or user-supplied parameter placeholder in a cursor tool suggestion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorActionMissingParam {
    pub name: String,
    pub placeholder: String,
    pub description: String,
    pub prompt: String,
}

/// Pre-prepared language-tool invocation suggested for the current cursor position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorToolSuggestion {
    pub id: String,
    pub tool: String,
    pub label: String,
    pub rationale: String,
    pub invocation_preview: String,
    pub is_write: bool,
    pub args: serde_json::Value,
    #[serde(default)]
    pub missing_params: Vec<CursorActionMissingParam>,
}

/// Request payload for `POST /api/cursor-actions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorActionsRequest {
    pub file_path: String,
    pub line: usize,
    pub col: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_end_line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_end_col: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

/// Lifecycle state of an asynchronous cursor-actions analysis job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CursorActionsJobState {
    Running,
    Done,
    DeferredBusy,
    Error,
    Cancelled,
}

/// Live snapshot returned by `POST /api/cursor-actions` and `GET /api/cursor-actions/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorActionsJobStatus {
    pub id: String,
    pub state: CursorActionsJobState,
    pub phase: String,
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_busy_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default)]
    pub suggestions: Vec<CursorToolSuggestion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Request payload for `POST /api/cursor-actions/interview`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorInterviewRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub col: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<CursorToolSuggestion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_reply: Option<String>,
}

/// Lifecycle state of a missing-parameter interview job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CursorInterviewJobState {
    Running,
    Asking,
    Ready,
    Error,
    Cancelled,
}

/// Live snapshot returned by `POST /api/cursor-actions/interview` and `GET /api/cursor-actions/interview/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorInterviewJobStatus {
    pub id: String,
    pub session_id: String,
    pub state: CursorInterviewJobState,
    pub phase: String,
    pub elapsed_ms: u64,
    pub tool: String,
    pub is_write: bool,
    #[serde(default)]
    pub thinking_preview: String,
    #[serde(default)]
    pub stream_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared_args: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invocation_preview: Option<String>,
    #[serde(default)]
    pub remaining_missing_params: Vec<CursorActionMissingParam>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Request payload for `POST /api/tools/jobs` to start an asynchronous tool invocation with live progress.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolJobRequest {
    pub role: Role,
    pub tool: String,
    #[serde(default)]
    pub args: serde_json::Value,
}

/// Lifecycle state of an asynchronous tool invocation job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolJobState {
    Running,
    Done,
    Error,
}

/// Live snapshot returned by `POST /api/tools/jobs` and `GET /api/tools/jobs/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolJobStatus {
    pub id: String,
    pub tool: String,
    pub state: ToolJobState,
    pub phase: String,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub thinking_preview: String,
    #[serde(default)]
    pub stream_preview: String,
    #[serde(default)]
    pub logs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use droska_protocol::{
        Actor, ChatMessageRole, MikadoAddPrerequisitesArgs, MikadoCreateGoalArgs, MikadoGetArgs,
        MikadoGoalGraph, MikadoGoalSummary, MikadoListArgs, MikadoListOutput, MikadoLoopState,
        MikadoNode, MikadoPrerequisiteSpec, MikadoSelectNodeArgs, MikadoStartExperimentArgs,
        Ticket, TicketGetArgs, TicketKeepArgs, TicketListArgs, TicketMarkExecutedArgs,
        TicketMarkRevertedArgs, TicketOpenArgs, TicketRequestRevertArgs, TicketToolCall,
        ToolErrorCode,
    };

    #[test]
    fn app_context_roundtrip() {
        let ctx = AppContext {
            initial_dir: "/home/neppord/droska".to_owned(),
            home_dir: Some("/home/neppord".to_owned()),
        };
        let json = serde_json::to_string(&ctx).unwrap();
        let decoded: AppContext = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, ctx);
    }

    #[test]
    fn ticket_requests_and_responses_roundtrip() {
        let open_req = TicketRequest {
            role: Role::Human,
            action: TicketAction::Open(TicketOpenArgs {
                root: "/tmp/repo".to_owned(),
                subject: "Fix slice bounds in read_file".to_owned(),
                rationale: "Truncate check was off by one at end_line boundary.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "touch_file".to_owned(),
                    args: serde_json::json!({ "path": "AGENTS.md" }),
                }),
                predicted_outcome: "Line count matches split lines".to_owned(),
                parents: Some(vec!["20261214T214500Z-a1b2c3".to_owned()]),
                model: None,
            }),
        };
        assert_eq!(open_req.action.name(), "open");
        let open_json = serde_json::to_value(&open_req).unwrap();
        assert_eq!(open_json["action"]["action"], "open");
        assert_eq!(serde_json::from_value::<TicketRequest>(open_json).unwrap(), open_req);

        let exec_req = TicketRequest {
            role: Role::ToolExecutor,
            action: TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                execution_summary: "Edited read_file slice bounds".to_owned(),
            }),
        };
        assert_eq!(exec_req.action.name(), "mark_executed");
        let exec_json = serde_json::to_value(&exec_req).unwrap();
        assert_eq!(exec_json["action"]["action"], "mark_executed");
        assert_eq!(serde_json::from_value::<TicketRequest>(exec_json).unwrap(), exec_req);

        let keep_req = TicketRequest {
            role: Role::Verifier,
            action: TicketAction::Keep(TicketKeepArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                observed_outcome: "All 8 tests passed".to_owned(),
            }),
        };
        assert_eq!(keep_req.action.name(), "keep");
        let keep_json = serde_json::to_value(&keep_req).unwrap();
        assert_eq!(keep_json["action"]["action"], "keep");
        assert_eq!(serde_json::from_value::<TicketRequest>(keep_json).unwrap(), keep_req);

        let req_revert = TicketRequest {
            role: Role::Verifier,
            action: TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                observed_outcome: "Panicked in tachys".to_owned(),
                failure_hypothesis: "Missing tachys ssr feature".to_owned(),
            }),
        };
        assert_eq!(req_revert.action.name(), "request_revert");
        let req_revert_json = serde_json::to_value(&req_revert).unwrap();
        assert_eq!(req_revert_json["action"]["action"], "request_revert");
        assert_eq!(
            req_revert_json["action"]["args"]["failure_hypothesis"],
            "Missing tachys ssr feature"
        );
        assert_eq!(
            serde_json::from_value::<TicketRequest>(req_revert_json).unwrap(),
            req_revert
        );

        let mark_reverted = TicketRequest {
            role: Role::ToolExecutor,
            action: TicketAction::MarkReverted(TicketMarkRevertedArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                revert_summary: "Restored app.rs to clean state".to_owned(),
            }),
        };
        assert_eq!(mark_reverted.action.name(), "mark_reverted");
        let mark_reverted_json = serde_json::to_value(&mark_reverted).unwrap();
        assert_eq!(mark_reverted_json["action"]["action"], "mark_reverted");
        assert_eq!(
            serde_json::from_value::<TicketRequest>(mark_reverted_json).unwrap(),
            mark_reverted
        );

        let get_req = TicketRequest {
            role: Role::Human,
            action: TicketAction::Get(TicketGetArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
            }),
        };
        assert_eq!(get_req.action.name(), "get");
        let get_json = serde_json::to_value(&get_req).unwrap();
        assert_eq!(get_json["action"]["action"], "get");
        assert_eq!(serde_json::from_value::<TicketRequest>(get_json).unwrap(), get_req);

        let list_req = TicketRequest {
            role: Role::Human,
            action: TicketAction::List(TicketListArgs {
                root: "/tmp/repo".to_owned(),
                status: Some(TicketStatus::Open),
                subject: Some("slice".to_owned()),
                actor: Some(Actor::Human),
                query: Some("slice".to_owned()),
            }),
        };
        assert_eq!(list_req.action.name(), "list");
        let list_json = serde_json::to_value(&list_req).unwrap();
        assert_eq!(list_json["action"]["action"], "list");
        assert_eq!(serde_json::from_value::<TicketRequest>(list_json).unwrap(), list_req);

        let ticket = Ticket {
            id: "20261214T214500Z-a1b2c3".to_owned(),
            file_path: "/tmp/repo/.tickets/20261214T214500Z-a1b2c3.md".to_owned(),
            parents: vec![],
            children: vec![],
            is_tip: true,
            status: TicketStatus::Kept,
            subject: "Fix bounds in read_file".to_owned(),
            actor: Actor::Human,
            model: Some("local-7b".to_owned()),
            executed_by: Some(Actor::Agent),
            verified_by: Some(Actor::Agent),
            reverted_by: None,
            created_at: "2026-12-14T21:45:00Z".to_owned(),
            executed_at: Some("2026-12-14T21:45:30Z".to_owned()),
            revert_requested_at: None,
            closed_at: Some("2026-12-14T21:46:00Z".to_owned()),
            rationale: "Ensure end_line includes final requested line.".to_owned(),
            tool_call: None,
            review_gate: None,
            gate_revisions: 0,
            max_gate_revisions: 0,
            last_gate_failure: None,
            predicted_outcome: "Passes tests".to_owned(),
            execution_summary: Some("Updated slice indices".to_owned()),
            observed_outcome: Some("Passed".to_owned()),
            failure_hypothesis: None,
            revert_summary: None,
        };

        let resp = TicketResponse {
            role: Role::Human,
            result: TicketResult::Ok {
                output: TicketOutput::Get(ticket.clone()),
            },
        };
        let resp_json = serde_json::to_value(&resp).unwrap();
        assert_eq!(resp_json["result"]["output"]["action"], "get");
        assert_eq!(serde_json::from_value::<TicketResponse>(resp_json).unwrap(), resp);

        let err_resp = TicketResponse {
            role: Role::Requester,
            result: TicketResult::Err {
                error: ToolError {
                    code: ToolErrorCode::PermissionDenied,
                    message: "role requester is not permitted to perform ticket action keep"
                        .to_owned(),
                },
            },
        };
        let err_json = serde_json::to_value(&err_resp).unwrap();
        assert_eq!(serde_json::from_value::<TicketResponse>(err_json).unwrap(), err_resp);
    }

    #[test]
    fn ticket_execution_status_roundtrip() {
        for status in [
            TicketExecutionStatus::Idle,
            TicketExecutionStatus::Running {
                phase: TicketWorkPhase::ExecutingTool,
                label: "delete_lines (wizard)".to_owned(),
            },
            TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::Verifying,
                label: "Verifier".to_owned(),
            },
            TicketExecutionStatus::Failed {
                phase: TicketWorkPhase::Reverting,
                label: "Revert".to_owned(),
                error: "command failed".to_owned(),
            },
        ] {
            let val = serde_json::to_value(&status).unwrap();
            assert_eq!(serde_json::from_value::<TicketExecutionStatus>(val).unwrap(), status);
        }
    }

    #[test]
    fn mikado_requests_and_responses_roundtrip() {
        let create_req = MikadoRequest {
            role: Role::Human,
            action: MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: "/tmp/repo".to_owned(),
                description: "Add user profiles endpoint and UI so GET /api/profile returns 200."
                    .to_owned(),
            }),
        };
        assert_eq!(create_req.action.name(), "create_goal");
        let create_val = serde_json::to_value(&create_req).unwrap();
        assert_eq!(create_val["action"]["action"], "create_goal");
        assert_eq!(
            serde_json::from_value::<MikadoRequest>(create_val).unwrap(),
            create_req
        );

        let start_req = MikadoRequest {
            role: Role::Requester,
            action: MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: "/tmp/repo".to_owned(),
                goal_id: "20261215T183000Z-abcdef".to_owned(),
                node_id: "20261215T183000Z-abcdef".to_owned(),
                subject: "Try adding profile handler".to_owned(),
                rationale: "Check if auth middleware blocks or permits it.".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "touch_file".to_owned(),
                    args: serde_json::json!({ "path": "profile.rs" }),
                }),
                predicted_outcome: "Cargo tests pass".to_owned(),
                model: None,
            }),
        };
        assert_eq!(start_req.action.name(), "start_experiment");
        let start_val = serde_json::to_value(&start_req).unwrap();
        assert_eq!(start_val["action"]["action"], "start_experiment");
        assert_eq!(
            serde_json::from_value::<MikadoRequest>(start_val).unwrap(),
            start_req
        );

        let add_prereqs_req = MikadoRequest {
            role: Role::Human,
            action: MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: "/tmp/repo".to_owned(),
                goal_id: "20261215T183000Z-abcdef".to_owned(),
                parent_node_id: "20261215T183000Z-abcdef".to_owned(),
                prerequisites: vec![MikadoPrerequisiteSpec {
                    description: "Separate AuthUser extractor from handler so existing routes compile."
                        .to_owned(),
                }],
            }),
        };
        assert_eq!(add_prereqs_req.action.name(), "add_prerequisites");
        let add_val = serde_json::to_value(&add_prereqs_req).unwrap();
        assert_eq!(
            serde_json::from_value::<MikadoRequest>(add_val).unwrap(),
            add_prereqs_req
        );

        let select_req = MikadoRequest {
            role: Role::Human,
            action: MikadoAction::SelectNode(MikadoSelectNodeArgs {
                root: "/tmp/repo".to_owned(),
                goal_id: "20261215T183000Z-abcdef".to_owned(),
                node_id: "20261215T183100Z-123456".to_owned(),
            }),
        };
        assert_eq!(select_req.action.name(), "select_node");
        assert_eq!(
            serde_json::from_value::<MikadoRequest>(serde_json::to_value(&select_req).unwrap())
                .unwrap(),
            select_req
        );

        let get_req = MikadoRequest {
            role: Role::Verifier,
            action: MikadoAction::Get(MikadoGetArgs {
                root: "/tmp/repo".to_owned(),
                goal_id: "20261215T183000Z-abcdef".to_owned(),
            }),
        };
        assert_eq!(get_req.action.name(), "get");
        assert_eq!(
            serde_json::from_value::<MikadoRequest>(serde_json::to_value(&get_req).unwrap())
                .unwrap(),
            get_req
        );

        let list_req = MikadoRequest {
            role: Role::Human,
            action: MikadoAction::List(MikadoListArgs {
                root: "/tmp/repo".to_owned(),
            }),
        };
        assert_eq!(list_req.action.name(), "list");
        assert_eq!(
            serde_json::from_value::<MikadoRequest>(serde_json::to_value(&list_req).unwrap())
                .unwrap(),
            list_req
        );

        let node = MikadoNode {
            id: "20261215T183000Z-abcdef".to_owned(),
            goal_id: "20261215T183000Z-abcdef".to_owned(),
            parent_id: None,
            discovered_by_ticket: None,
            children: vec!["20261215T183100Z-123456".to_owned()],
            status: MikadoNodeStatus::NeedsPrerequisites,
            description: "Expose user profile endpoint and UI so GET /api/profile returns 200."
                .to_owned(),
            active_ticket: None,
            last_reverted_ticket: Some("20261215T183030Z-fedcba".to_owned()),
            tickets: vec!["20261215T183030Z-fedcba".to_owned()],
            is_ready_leaf: false,
            file_path: "/tmp/repo/.mikado/20261215T183000Z-abcdef.md".to_owned(),
            created_at: "2026-12-15T18:30:00Z".to_owned(),
            updated_at: "2026-12-15T18:31:00Z".to_owned(),
            completed_at: None,
        };
        let graph = MikadoGoalGraph {
            goal_id: node.goal_id.clone(),
            loop_state: MikadoLoopState::DiscoveringPrerequisites {
                goal_id: node.goal_id.clone(),
                node_id: node.id.clone(),
                failed_ticket_id: "20261215T183030Z-fedcba".to_owned(),
            },
            nodes: vec![node],
        };
        let child = MikadoNode {
            id: "20261215T183100Z-123456".to_owned(),
            goal_id: "20261215T183000Z-abcdef".to_owned(),
            parent_id: Some("20261215T183000Z-abcdef".to_owned()),
            discovered_by_ticket: Some("20261215T183030Z-fedcba".to_owned()),
            children: Vec::new(),
            status: MikadoNodeStatus::Active,
            description: "Prerequisite".to_owned(),
            active_ticket: None,
            last_reverted_ticket: None,
            tickets: Vec::new(),
            is_ready_leaf: true,
            file_path: "/tmp/repo/.mikado/20261215T183100Z-123456.md".to_owned(),
            created_at: "2026-12-15T18:31:00Z".to_owned(),
            updated_at: "2026-12-15T18:31:00Z".to_owned(),
            completed_at: None,
        };
        assert_eq!(
            serde_json::from_value::<MikadoNode>(serde_json::to_value(&child).unwrap()).unwrap(),
            child
        );
        let graph_resp = MikadoResponse {
            role: Role::Human,
            result: MikadoResult::Ok {
                output: MikadoOutput::Get(graph),
            },
        };
        let graph_val = serde_json::to_value(&graph_resp).unwrap();
        assert_eq!(graph_val["result"]["output"]["action"], "get");
        assert_eq!(
            graph_val["result"]["output"]["result"]["loop_state"]["state"],
            "discovering_prerequisites"
        );
        assert_eq!(
            serde_json::from_value::<MikadoResponse>(graph_val).unwrap(),
            graph_resp
        );

        let list_resp = MikadoResponse {
            role: Role::Human,
            result: MikadoResult::Ok {
                output: MikadoOutput::List(MikadoListOutput {
                    root: "/tmp/repo".to_owned(),
                    engine_state: MikadoLoopState::Idle,
                    goals: vec![MikadoGoalSummary {
                        goal_id: "20261215T183000Z-abcdef".to_owned(),
                        description: "Add user profiles".to_owned(),
                        loop_state: MikadoLoopState::Completed {
                            goal_id: "20261215T183000Z-abcdef".to_owned(),
                        },
                        total_nodes: 2,
                        done_nodes: 2,
                        created_at: "2026-12-15T18:30:00Z".to_owned(),
                        updated_at: "2026-12-15T18:35:00Z".to_owned(),
                    }],
                }),
            },
        };
        let list_val = serde_json::to_value(&list_resp).unwrap();
        assert_eq!(
            serde_json::from_value::<MikadoResponse>(list_val).unwrap(),
            list_resp
        );

        for status in [
            MikadoExecutionStatus::Idle,
            MikadoExecutionStatus::CreatingTicket {
                node_id: "20261215T183000Z-abcdef".to_owned(),
            },
            MikadoExecutionStatus::DiscoveringPrerequisites {
                node_id: "20261215T183000Z-abcdef".to_owned(),
                failed_ticket_id: "20261215T183030Z-fedcba".to_owned(),
            },
            MikadoExecutionStatus::Completed {
                node_id: "20261215T183000Z-abcdef".to_owned(),
                ticket_id: "20261215T183030Z-fedcba".to_owned(),
            },
            MikadoExecutionStatus::PrerequisitesAdded {
                node_id: "20261215T183000Z-abcdef".to_owned(),
                prerequisite_count: 2,
            },
            MikadoExecutionStatus::Failed {
                phase: MikadoWorkPhase::CreatingTicket,
                node_id: "20261215T183000Z-abcdef".to_owned(),
                error: "no matching edit tool".to_owned(),
            },
            MikadoExecutionStatus::Failed {
                phase: MikadoWorkPhase::DiscoveringPrerequisites,
                node_id: "20261215T183000Z-abcdef".to_owned(),
                error: "failed to parse prerequisites".to_owned(),
            },
        ] {
            let val = serde_json::to_value(&status).unwrap();
            assert_eq!(
                serde_json::from_value::<MikadoExecutionStatus>(val).unwrap(),
                status
            );
        }
    }

    #[test]
    fn chat_request_and_job_status_roundtrip() {
        let req_with_session = ChatRequest {
            session_id: Some("web-1234-abcd-1".to_owned()),
            messages: vec![ChatTurn {
                role: ChatMessageRole::User,
                content: "Where is the router defined?".to_owned(),
            }],
        };
        let req_with_val = serde_json::to_value(&req_with_session).unwrap();
        assert_eq!(req_with_val["session_id"], "web-1234-abcd-1");
        assert_eq!(
            serde_json::from_value::<ChatRequest>(req_with_val).unwrap(),
            req_with_session
        );

        let req_without_session = ChatRequest {
            session_id: None,
            messages: vec![ChatTurn {
                role: ChatMessageRole::User,
                content: "Hello".to_owned(),
            }],
        };
        let req_without_val = serde_json::to_value(&req_without_session).unwrap();
        assert!(req_without_val.get("session_id").is_none());
        assert_eq!(
            serde_json::from_value::<ChatRequest>(req_without_val).unwrap(),
            req_without_session
        );

        let ui_actions = vec![
            UiAction::OpenFile {
                path: "/repo/crates/droska-tools/src/registry.rs".to_owned(),
                line: Some(1200),
                open_drawer: false,
            },
            UiAction::SetDrawer {
                drawer: UiDrawer::Tools,
                open: true,
                focus_main: true,
            },
            UiAction::OpenEval {
                benchmark: Some("humaneval".to_owned()),
                run_name: Some("run-1".to_owned()),
                task_slug: Some("humaneval-0".to_owned()),
                open_drawer: true,
            },
        ];
        let status = ChatJobStatus {
            id: "chat-7".to_owned(),
            state: ChatJobState::Running,
            phase: "Thinking…".to_owned(),
            elapsed_ms: 420,
            thinking_preview: "Inspecting crates/droska-server/src/lib.rs".to_owned(),
            stream_preview: "The router is in `crates/droska-server/src/lib.rs`.".to_owned(),
            tool_calls: vec![ChatToolTrace {
                tool: "read_file".to_owned(),
                args_preview: r#"{"path":"crates/droska-server/src/lib.rs"}"#.to_owned(),
                ok: true,
            }],
            ui_actions,
            reply: None,
            error: None,
        };
        let status_val = serde_json::to_value(&status).unwrap();
        assert_eq!(
            status_val["thinking_preview"],
            "Inspecting crates/droska-server/src/lib.rs"
        );
        assert_eq!(status_val["ui_actions"][0]["kind"], "open_file");
        assert_eq!(status_val["ui_actions"][1]["kind"], "set_drawer");
        assert_eq!(status_val["ui_actions"][1]["drawer"], "tools");
        assert_eq!(status_val["ui_actions"][2]["kind"], "open_eval");
        assert_eq!(
            serde_json::from_value::<ChatJobStatus>(status_val).unwrap(),
            status
        );

        let legacy_status_json = serde_json::json!({
            "id": "chat-8",
            "state": "done",
            "phase": "Done",
            "elapsed_ms": 100,
            "reply": "Done."
        });
        let legacy_status: ChatJobStatus = serde_json::from_value(legacy_status_json).unwrap();
        assert_eq!(legacy_status.thinking_preview, "");
        assert_eq!(legacy_status.stream_preview, "");
        assert!(legacy_status.ui_actions.is_empty());
        assert_eq!(legacy_status.reply.as_deref(), Some("Done."));
    }

    #[test]
    fn cursor_actions_and_interview_types_roundtrip() {
        let suggestion = CursorToolSuggestion {
            id: "s1".to_owned(),
            tool: "rust__rename_symbol".to_owned(),
            label: "Rename `foo`".to_owned(),
            rationale: "Cursor is on identifier `foo`.".to_owned(),
            invocation_preview: "rust__rename_symbol(root=\"/repo\", file=\"src/lib.rs\", line=10, col=5, new_name=<new_name>)".to_owned(),
            is_write: true,
            args: serde_json::json!({
                "root": "/repo",
                "file": "src/lib.rs",
                "line": 10,
                "col": 5,
                "new_name": "<new_name>"
            }),
            missing_params: vec![CursorActionMissingParam {
                name: "new_name".to_owned(),
                placeholder: "<new_name>".to_owned(),
                description: "New identifier name".to_owned(),
                prompt: "What should `foo` be renamed to?".to_owned(),
            }],
        };

        let req = CursorActionsRequest {
            file_path: "/repo/src/lib.rs".to_owned(),
            line: 10,
            col: 5,
            selection_end_line: None,
            selection_end_col: None,
            content: Some("fn foo() {}\n".to_owned()),
        };
        let req_val = serde_json::to_value(&req).unwrap();
        assert_eq!(
            serde_json::from_value::<CursorActionsRequest>(req_val).unwrap(),
            req
        );

        let status = CursorActionsJobStatus {
            id: "ca-1".to_owned(),
            state: CursorActionsJobState::DeferredBusy,
            phase: "Deferred".to_owned(),
            elapsed_ms: 150,
            language: Some("rust".to_owned()),
            symbol: Some("foo".to_owned()),
            cpu_busy_pct: Some(78),
            note: Some("CPU busy".to_owned()),
            suggestions: vec![suggestion.clone()],
            error: None,
        };
        let status_val = serde_json::to_value(&status).unwrap();
        assert_eq!(status_val["state"], "deferred_busy");
        assert_eq!(
            serde_json::from_value::<CursorActionsJobStatus>(status_val).unwrap(),
            status
        );

        let interview_req = CursorInterviewRequest {
            session_id: None,
            file_path: Some("/repo/src/lib.rs".to_owned()),
            line: Some(10),
            col: Some(5),
            content: Some("fn foo() {}\n".to_owned()),
            suggestion: Some(suggestion),
            user_reply: None,
        };
        let int_val = serde_json::to_value(&interview_req).unwrap();
        assert_eq!(
            serde_json::from_value::<CursorInterviewRequest>(int_val).unwrap(),
            interview_req
        );

        let int_status = CursorInterviewJobStatus {
            id: "ci-1".to_owned(),
            session_id: "sess-1".to_owned(),
            state: CursorInterviewJobState::Ready,
            phase: "Ready".to_owned(),
            elapsed_ms: 500,
            tool: "rust__rename_symbol".to_owned(),
            is_write: true,
            thinking_preview: String::new(),
            stream_preview: String::new(),
            assistant_message: Some("Renaming `foo` to `bar`.".to_owned()),
            prepared_args: Some(serde_json::json!({
                "root": "/repo",
                "file": "src/lib.rs",
                "line": 10,
                "col": 5,
                "new_name": "bar"
            })),
            invocation_preview: Some("rust__rename_symbol(new_name=\"bar\")".to_owned()),
            remaining_missing_params: Vec::new(),
            error: None,
        };
        let int_status_val = serde_json::to_value(&int_status).unwrap();
        assert_eq!(int_status_val["state"], "ready");
        assert_eq!(
            serde_json::from_value::<CursorInterviewJobStatus>(int_status_val).unwrap(),
            int_status
        );
    }

    #[test]
    fn tool_job_request_and_status_roundtrip() {
        let req = ToolJobRequest {
            role: Role::Human,
            tool: "python__rename_identifier".to_owned(),
            args: serde_json::json!({
                "root": "/repo",
                "file": "app.py",
                "line": 10,
                "col": 5,
                "new_name": "file_handle"
            }),
        };
        let req_val = serde_json::to_value(&req).unwrap();
        assert_eq!(
            serde_json::from_value::<ToolJobRequest>(req_val).unwrap(),
            req
        );

        let running = ToolJobStatus {
            id: "tool-1".to_owned(),
            tool: "python__rename_identifier".to_owned(),
            state: ToolJobState::Running,
            phase: "Turn 1/12 — Running `bash`…".to_owned(),
            elapsed_ms: 420,
            thinking_preview: "Checking scope".to_owned(),
            stream_preview: String::new(),
            logs: vec!["-> bash: python3 -B ...".to_owned()],
            result: None,
            error: None,
        };
        let running_val = serde_json::to_value(&running).unwrap();
        assert_eq!(running_val["state"], "running");
        assert_eq!(
            serde_json::from_value::<ToolJobStatus>(running_val).unwrap(),
            running
        );

        let done = ToolJobStatus {
            id: "tool-2".to_owned(),
            tool: "python__rename_identifier".to_owned(),
            state: ToolJobState::Done,
            phase: "Done".to_owned(),
            elapsed_ms: 1500,
            thinking_preview: String::new(),
            stream_preview: String::new(),
            logs: vec!["<- bash (ok) exit_code=0".to_owned()],
            result: Some(serde_json::json!({ "summary": "Renamed fh to file_handle" })),
            error: None,
        };
        let done_val = serde_json::to_value(&done).unwrap();
        assert_eq!(done_val["state"], "done");
        assert_eq!(
            serde_json::from_value::<ToolJobStatus>(done_val).unwrap(),
            done
        );

        let err = ToolJobStatus {
            id: "tool-3".to_owned(),
            tool: "python__rename_identifier".to_owned(),
            state: ToolJobState::Error,
            phase: "Error".to_owned(),
            elapsed_ms: 200,
            thinking_preview: String::new(),
            stream_preview: String::new(),
            logs: vec!["failed: collision".to_owned()],
            result: None,
            error: Some("collision".to_owned()),
        };
        let err_val = serde_json::to_value(&err).unwrap();
        assert_eq!(err_val["state"], "error");
        assert_eq!(
            serde_json::from_value::<ToolJobStatus>(err_val).unwrap(),
            err
        );
    }

    #[test]
    fn eval_finish_reason_and_summary_roundtrip() {
        for (reason, expected) in [
            (EvalFinishReason::Completed, "completed"),
            (EvalFinishReason::Timeout, "timeout"),
            (EvalFinishReason::TurnsExhausted, "turns_exhausted"),
            (EvalFinishReason::ContextExhausted, "context_exhausted"),
            (EvalFinishReason::Error, "error"),
        ] {
            let val = serde_json::to_value(reason).unwrap();
            assert_eq!(val, expected);
            assert_eq!(
                serde_json::from_value::<EvalFinishReason>(val).unwrap(),
                reason
            );
        }

        let challenge = EvalChallengeProgress {
            task_id: "HumanEval/0".to_owned(),
            slug: "HumanEval_0".to_owned(),
            entry_point: "has_close_elements".to_owned(),
            status: EvalTaskStatus::Failed,
            finish_reason: Some(EvalFinishReason::TurnsExhausted),
            phase: None,
            duration_sec: Some(42.5),
            elapsed_sec: None,
            eta_sec: Some(0.0),
            progress_pct: 100.0,
            tickets: 1,
            transcripts: 3,
            pp_tok_per_sec: Some(150.0),
            tg_tok_per_sec: Some(4.2),
            queue_sec: 1.2,
            prompt_tokens: 1000,
            generated_tokens: 200,
            draft_accepted: 0,
            draft_proposed: 0,
            draft_steps: 0,
            mean_draft_accept_len: None,
            clean_worktree: Some(true),
            droska_exit_code: Some(1),
            error: Some("exceeded 25 ticks".to_owned()),
            log_path: Some("/tmp/HumanEval_0.droska.log".to_owned()),
        };
        let c_val = serde_json::to_value(&challenge).unwrap();
        assert_eq!(c_val["finish_reason"], "turns_exhausted");
        assert_eq!(
            serde_json::from_value::<EvalChallengeProgress>(c_val).unwrap(),
            challenge
        );

        let summary = EvalRunSummary {
            run_name: "demo".to_owned(),
            benchmark: "humaneval".to_owned(),
            target: "model_dir=/x".to_owned(),
            total_tasks: 10,
            completed_tasks: 6,
            passed_tasks: 2,
            failed_tasks: 4,
            running_tasks: 2,
            pending_tasks: 2,
            finished_clean_tasks: 3,
            timeout_tasks: 1,
            turns_exhausted_tasks: 1,
            context_exhausted_tasks: 1,
            error_tasks: 0,
            progress_pct: 65.0,
            pass_rate_pct: Some(33.3),
            avg_duration_sec: Some(120.0),
            eta_sec: Some(240.0),
            elapsed_sec: Some(360.0),
            total_tickets: 12,
            total_transcripts: 30,
            avg_pp_tok_per_sec: Some(180.0),
            avg_tg_tok_per_sec: Some(4.0),
            total_tg_tok_per_sec: Some(8.0),
            active_tg_slots: 2,
            avg_draft_accept_len: None,
            draft_accept_rate_pct: None,
            total_queue_sec: 5.0,
            queue_pct: Some(2.0),
            jobs: 2,
            updated_at_unix: 1000.0,
        };
        let s_val = serde_json::to_value(&summary).unwrap();
        assert_eq!(s_val["finished_clean_tasks"], 3);
        assert_eq!(s_val["timeout_tasks"], 1);
        assert_eq!(s_val["turns_exhausted_tasks"], 1);
        assert_eq!(s_val["context_exhausted_tasks"], 1);
        assert_eq!(s_val["error_tasks"], 0);
        assert_eq!(s_val["total_tg_tok_per_sec"], 8.0);
        assert_eq!(s_val["active_tg_slots"], 2);
        assert_eq!(
            serde_json::from_value::<EvalRunSummary>(s_val).unwrap(),
            summary
        );
    }

    #[test]
    fn eval_legacy_json_defaults_finish_reason_and_total_tg() {
        let legacy_challenge = serde_json::json!({
            "task_id": "HumanEval/1",
            "slug": "HumanEval_1",
            "entry_point": "fn1",
            "status": "passed",
            "phase": null,
            "duration_sec": 12.0,
            "elapsed_sec": null,
            "eta_sec": 0.0,
            "progress_pct": 100.0,
            "tickets": 1,
            "transcripts": 2,
            "clean_worktree": true,
            "droska_exit_code": 0,
            "error": null,
            "log_path": null
        });
        let challenge: EvalChallengeProgress = serde_json::from_value(legacy_challenge).unwrap();
        assert_eq!(challenge.finish_reason, None);

        let legacy_summary = serde_json::json!({
            "run_name": "legacy",
            "benchmark": "humaneval",
            "target": "legacy run",
            "total_tasks": 1,
            "completed_tasks": 1,
            "passed_tasks": 1,
            "failed_tasks": 0,
            "running_tasks": 0,
            "pending_tasks": 0,
            "progress_pct": 100.0,
            "pass_rate_pct": 100.0,
            "avg_duration_sec": 12.0,
            "eta_sec": 0.0,
            "elapsed_sec": 12.0,
            "total_tickets": 1,
            "total_transcripts": 2,
            "jobs": 1,
            "updated_at_unix": 500.0
        });
        let summary: EvalRunSummary = serde_json::from_value(legacy_summary).unwrap();
        assert_eq!(summary.finished_clean_tasks, 0);
        assert_eq!(summary.timeout_tasks, 0);
        assert_eq!(summary.turns_exhausted_tasks, 0);
        assert_eq!(summary.context_exhausted_tasks, 0);
        assert_eq!(summary.error_tasks, 0);
        assert_eq!(summary.total_tg_tok_per_sec, None);
        assert_eq!(summary.active_tg_slots, 0);
    }
}
