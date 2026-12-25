use serde::{Deserialize, Serialize};

/// Who initiated a tool invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Actor {
    Human,
    Agent,
}

/// Authorized caller role governing which tools may be invoked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Human,
    Requester,
    #[serde(alias = "woot_wizard")]
    ToolExecutor,
    Verifier,
}

impl Role {
    /// Map the fine-grained authorization role to the actor recorded on tickets.
    pub fn actor(self) -> Actor {
        match self {
            Self::Human => Actor::Human,
            Self::Requester | Self::ToolExecutor | Self::Verifier => Actor::Agent,
        }
    }
}

/// Capability and policy tags describing how a tool can be invoked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolTag {
    Read,
    Write,
}

/// Implementation backend powering a registered tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolBackendKind {
    Rust,
    SingleShotWizard,
    MultiShotWizard,
}

/// Public schema and capability descriptor for a registered tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDescriptor {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    pub description: String,
    pub parameters: serde_json::Value,
    pub tags: Vec<ToolTag>,
    pub backend: ToolBackendKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    pub requires_ticket: bool,
}

impl ToolDescriptor {
    pub fn is_read_only(&self) -> bool {
        self.tags.contains(&ToolTag::Read) && !self.tags.contains(&ToolTag::Write)
    }

    pub fn is_write(&self) -> bool {
        self.tags.contains(&ToolTag::Write)
    }
}

/// Catalog of registered tools returned by `GET /api/tools`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCatalog {
    pub tools: Vec<ToolDescriptor>,
}

/// Canonical tool invocation dispatched through the shared tool boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", content = "args", rename_all = "snake_case")]
pub enum ToolCall {
    Bash(BashArgs),
    ListDir(ListDirArgs),
    ReadFile(ReadFileArgs),
    Grep(GrepArgs),
    RecursiveGrep(GrepArgs),
    FindFiles(FindFilesArgs),
    SearchTranscripts(SearchTranscriptsArgs),
    GetTranscript(GetTranscriptArgs),
    GitLog(GitLogArgs),
    GitDiff(GitDiffArgs),
    EditFile(EditFileArgs),
    WriteFile(WriteFileArgs),
    #[serde(rename = "rust__diagnostics")]
    RustDiagnostics(RustDiagnosticsArgs),
    #[serde(rename = "rust__find_references")]
    RustFindReferences(RustFindReferencesArgs),
    #[serde(rename = "rust__rename_symbol")]
    RustRenameSymbol(RustRenameSymbolArgs),
    #[serde(rename = "python__run_doctests")]
    PythonRunDoctests(PythonRunDoctestsArgs),
    CreateSingleShotWizardTool(CreateWizardToolArgs),
    CreateMultiShotWizardTool(CreateWizardToolArgs),
}

impl ToolCall {
    /// Canonical snake_case tool name matching serde tag serialization.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Bash(_) => "bash",
            Self::ListDir(_) => "list_dir",
            Self::ReadFile(_) => "read_file",
            Self::Grep(_) => "grep",
            Self::RecursiveGrep(_) => "recursive_grep",
            Self::FindFiles(_) => "find_files",
            Self::SearchTranscripts(_) => "search_transcripts",
            Self::GetTranscript(_) => "get_transcript",
            Self::GitLog(_) => "git_log",
            Self::GitDiff(_) => "git_diff",
            Self::EditFile(_) => "edit_file",
            Self::WriteFile(_) => "write_file",
            Self::RustDiagnostics(_) => "rust__diagnostics",
            Self::RustFindReferences(_) => "rust__find_references",
            Self::RustRenameSymbol(_) => "rust__rename_symbol",
            Self::PythonRunDoctests(_) => "python__run_doctests",
            Self::CreateSingleShotWizardTool(_) => "create_single_shot_wizard_tool",
            Self::CreateMultiShotWizardTool(_) => "create_multi_shot_wizard_tool",
        }
    }
}

/// HTTP request envelope for invoking a tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRequest {
    pub role: Role,
    pub call: ToolCall,
}

/// Successful output returned by a tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", content = "result", rename_all = "snake_case")]
pub enum ToolOutput {
    Bash(BashOutput),
    ListDir(ListDirOutput),
    ReadFile(ReadFileOutput),
    Grep(GrepOutput),
    RecursiveGrep(GrepOutput),
    FindFiles(FindFilesOutput),
    SearchTranscripts(SearchTranscriptsOutput),
    GetTranscript(Box<GetTranscriptOutput>),
    GitLog(GitLogOutput),
    GitDiff(GitDiffOutput),
    EditFile(EditFileOutput),
    WriteFile(WriteFileOutput),
    #[serde(rename = "rust__diagnostics")]
    RustDiagnostics(RustDiagnosticsOutput),
    #[serde(rename = "rust__find_references")]
    RustFindReferences(RustFindReferencesOutput),
    #[serde(rename = "rust__rename_symbol")]
    RustRenameSymbol(RustRenameSymbolOutput),
    #[serde(rename = "python__run_doctests")]
    PythonRunDoctests(PythonRunDoctestsOutput),
    CreateSingleShotWizardTool(CreateWizardToolOutput),
    CreateMultiShotWizardTool(CreateWizardToolOutput),
}

/// Structured error categories returned by tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolErrorCode {
    NotFound,
    PermissionDenied,
    InvalidInput,
    NotADirectory,
    NotAFile,
    Conflict,
    InvalidData,
    IoError,
}

/// Error returned when a tool invocation fails.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolError {
    pub code: ToolErrorCode,
    pub message: String,
}

/// Tagged outcome of a tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum ToolResult {
    Ok { output: ToolOutput },
    Err { error: ToolError },
}

/// HTTP response envelope returned by `POST /api/tools/invoke`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolResponse {
    pub role: Role,
    pub result: ToolResult,
}

/// Arguments for the role-gated `bash` execution tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BashArgs {
    pub command: String,
    pub cwd: String,
    pub timeout_ms: u64,
}

/// Output captured from a `bash` invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BashOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub timed_out: bool,
}

/// Arguments for the `list_dir` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListDirArgs {
    pub path: String,
    #[serde(default)]
    pub show_hidden: bool,
}

/// Filesystem entry classification for `list_dir` results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    Directory,
    File,
    Symlink,
    Other,
}

/// Single directory entry returned by `list_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirEntryInfo {
    pub name: String,
    pub path: String,
    pub kind: EntryKind,
    pub is_dir: bool,
    pub size: Option<u64>,
}

/// Output produced by `list_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListDirOutput {
    pub path: String,
    pub parent: Option<String>,
    pub entries: Vec<DirEntryInfo>,
}

/// Arguments for the `read_file` tool (1-based inclusive line bounds).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadFileArgs {
    pub path: String,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
}

/// Output produced by `read_file`.
///
/// For non-empty text slices (`end_line >= start_line > 0`), `content` omits the
/// single trailing newline terminator of `end_line` so splitting on `'\n'` yields
/// exact lines `start_line..=end_line` without a phantom trailing blank line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadFileOutput {
    pub path: String,
    pub total_bytes: u64,
    pub total_lines: Option<usize>,
    pub start_line: usize,
    pub end_line: usize,
    pub truncated: bool,
    pub is_binary: bool,
    pub content: String,
}

/// Arguments for the read-only `grep` and `recursive_grep` tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrepArgs {
    pub pattern: String,
    pub path: String,
    #[serde(default)]
    pub case_insensitive: bool,
    #[serde(default)]
    pub fixed_strings: bool,
    #[serde(default)]
    pub show_hidden: bool,
    #[serde(default)]
    pub max_matches: Option<usize>,
    #[serde(default)]
    pub offset: usize,
    #[serde(default)]
    pub max_output_bytes: Option<usize>,
}

/// Single line match returned by `grep` or `recursive_grep`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrepMatch {
    pub path: String,
    pub line_number: usize,
    pub column: usize,
    pub line: String,
}

/// Output produced by `grep` and `recursive_grep`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrepOutput {
    pub path: String,
    pub pattern: String,
    pub recursive: bool,
    pub files_searched: usize,
    #[serde(default)]
    pub offset: usize,
    #[serde(default)]
    pub next_offset: Option<usize>,
    pub matches: Vec<GrepMatch>,
    pub truncated: bool,
}

/// Arguments for `create_single_shot_wizard_tool` and `create_multi_shot_wizard_tool`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateWizardToolArgs {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
    pub allowed_tools: Vec<String>,
    pub instructions: String,
}

/// Output produced by `create_single_shot_wizard_tool` and `create_multi_shot_wizard_tool`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateWizardToolOutput {
    pub name: String,
    pub tool_file: String,
}

/// Initial filesystem context returned by `GET /api/context`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppContext {
    pub initial_dir: String,
    pub home_dir: Option<String>,
}

/// Lifecycle state of a ticket (implementing the Self-Improvement Memory (SIM) protocol).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TicketStatus {
    Open,
    GateFailed,
    AwaitingVerification,
    RevertRequested,
    Kept,
    Reverted,
}

/// Structured tool invocation attached to a ticket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketToolCall {
    pub tool: String,
    pub args: serde_json::Value,
}

/// Arguments for opening a new `.tickets/<id>.md` ticket before an edit action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketOpenArgs {
    pub root: String,
    pub subject: String,
    pub rationale: String,
    #[serde(default)]
    pub tool_call: Option<TicketToolCall>,
    pub predicted_outcome: String,
    pub parents: Option<Vec<String>>,
    pub model: Option<String>,
}

/// Arguments for marking an open ticket as failed by its deterministic review gate (`open -> gate_failed`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketMarkGateFailedArgs {
    pub root: String,
    pub id: String,
    pub gate_failure: String,
}

/// Arguments for revising a gate-failed ticket in-place (`gate_failed -> open`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketReviseArgs {
    pub root: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
    pub tool_call: TicketToolCall,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_outcome: Option<String>,
}

/// Arguments for escalating a gate-failed ticket to reverted/prerequisites (`gate_failed -> reverted`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketEscalateGateFailureArgs {
    pub root: String,
    pub id: String,
    pub failure_hypothesis: String,
}

/// Arguments for marking an open ticket as executed (`open -> awaiting_verification`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketMarkExecutedArgs {
    pub root: String,
    pub id: String,
    pub execution_summary: String,
}

/// Arguments for verifying and keeping a ticket (`awaiting_verification -> kept`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketKeepArgs {
    pub root: String,
    pub id: String,
    pub observed_outcome: String,
}

/// Arguments for rejecting an executed ticket and requesting revert (`awaiting_verification -> revert_requested`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketRequestRevertArgs {
    pub root: String,
    pub id: String,
    pub observed_outcome: String,
    pub failure_hypothesis: String,
}

/// Arguments for confirming revert completion (`revert_requested -> reverted`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketMarkRevertedArgs {
    pub root: String,
    pub id: String,
    pub revert_summary: String,
}

/// Arguments for retrieving a single ticket by ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketGetArgs {
    pub root: String,
    pub id: String,
}

/// Arguments for listing and searching tickets under `<root>/.tickets/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketListArgs {
    pub root: String,
    pub status: Option<TicketStatus>,
    pub subject: Option<String>,
    pub actor: Option<Actor>,
    pub query: Option<String>,
}

/// Full ticket record (Self-Improvement Memory / SIM protocol) including derived DAG links (`children`, `is_tip`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ticket {
    pub id: String,
    pub file_path: String,
    pub parents: Vec<String>,
    pub children: Vec<String>,
    pub is_tip: bool,
    pub status: TicketStatus,
    pub subject: String,
    pub actor: Actor,
    pub model: Option<String>,
    pub executed_by: Option<Actor>,
    pub verified_by: Option<Actor>,
    pub reverted_by: Option<Actor>,
    pub created_at: String,
    pub executed_at: Option<String>,
    pub revert_requested_at: Option<String>,
    pub closed_at: Option<String>,
    pub rationale: String,
    pub tool_call: Option<TicketToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_gate: Option<TicketToolCall>,
    #[serde(default)]
    pub gate_revisions: usize,
    #[serde(default)]
    pub max_gate_revisions: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_gate_failure: Option<String>,
    pub predicted_outcome: String,
    pub execution_summary: Option<String>,
    pub observed_outcome: Option<String>,
    pub failure_hypothesis: Option<String>,
    pub revert_summary: Option<String>,
}

/// Count of tickets sharing a subject within `<root>/.tickets/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketSubjectSummary {
    pub subject: String,
    pub count: usize,
}

/// Output produced by [`TicketAction::List`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketListOutput {
    pub root: String,
    pub tickets_dir: String,
    pub total_tickets: usize,
    pub tips: Vec<String>,
    pub subjects: Vec<TicketSubjectSummary>,
    pub tickets: Vec<Ticket>,
}

/// Canonical ticket lifecycle or query operation dispatched outside the agent tool registry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", content = "args", rename_all = "snake_case")]
pub enum TicketAction {
    Open(TicketOpenArgs),
    MarkGateFailed(TicketMarkGateFailedArgs),
    Revise(TicketReviseArgs),
    EscalateGateFailure(TicketEscalateGateFailureArgs),
    MarkExecuted(TicketMarkExecutedArgs),
    Keep(TicketKeepArgs),
    RequestRevert(TicketRequestRevertArgs),
    MarkReverted(TicketMarkRevertedArgs),
    Get(TicketGetArgs),
    List(TicketListArgs),
}

impl TicketAction {
    /// Canonical snake_case action name matching serde tag serialization.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Open(_) => "open",
            Self::MarkGateFailed(_) => "mark_gate_failed",
            Self::Revise(_) => "revise",
            Self::EscalateGateFailure(_) => "escalate_gate_failure",
            Self::MarkExecuted(_) => "mark_executed",
            Self::Keep(_) => "keep",
            Self::RequestRevert(_) => "request_revert",
            Self::MarkReverted(_) => "mark_reverted",
            Self::Get(_) => "get",
            Self::List(_) => "list",
        }
    }
}

/// HTTP request envelope for `POST /api/ticket`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketRequest {
    pub role: Role,
    pub action: TicketAction,
}

/// Successful output returned by a ticket action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", content = "result", rename_all = "snake_case")]
pub enum TicketOutput {
    Open(Ticket),
    MarkGateFailed(Ticket),
    Revise(Ticket),
    EscalateGateFailure(Ticket),
    MarkExecuted(Ticket),
    Keep(Ticket),
    RequestRevert(Ticket),
    MarkReverted(Ticket),
    Get(Ticket),
    List(TicketListOutput),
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

/// Lifecycle state of an individual node in the Mikado prerequisite graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MikadoNodeStatus {
    Pending,
    Active,
    Experimenting,
    NeedsPrerequisites,
    Done,
}

/// Outer-loop Mikado engine state driving or waiting on inner ticket experiments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum MikadoLoopState {
    Idle,
    Planning {
        goal_id: String,
        node_id: String,
    },
    Experimenting {
        goal_id: String,
        node_id: String,
        ticket_id: String,
    },
    DiscoveringPrerequisites {
        goal_id: String,
        node_id: String,
        failed_ticket_id: String,
    },
    Completed {
        goal_id: String,
    },
}

/// Full Mikado node metadata and description loaded from `.mikado/<id>.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoNode {
    pub id: String,
    pub goal_id: String,
    pub parent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovered_by_ticket: Option<String>,
    pub children: Vec<String>,
    pub status: MikadoNodeStatus,
    pub description: String,
    pub active_ticket: Option<String>,
    pub last_reverted_ticket: Option<String>,
    pub tickets: Vec<String>,
    pub is_ready_leaf: bool,
    pub file_path: String,
    pub created_at: String,
    pub updated_at: String,
    pub completed_at: Option<String>,
}

/// Complete Mikado goal tree and current outer-loop state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoGoalGraph {
    pub goal_id: String,
    pub loop_state: MikadoLoopState,
    pub nodes: Vec<MikadoNode>,
}

/// Summary row for one Mikado goal returned by `list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoGoalSummary {
    pub goal_id: String,
    pub description: String,
    pub loop_state: MikadoLoopState,
    pub total_nodes: usize,
    pub done_nodes: usize,
    pub created_at: String,
    pub updated_at: String,
}

/// Catalog of Mikado goals plus overall engine state for a repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoListOutput {
    pub root: String,
    pub engine_state: MikadoLoopState,
    pub goals: Vec<MikadoGoalSummary>,
}

/// Specification for one prerequisite child node under a parent Mikado node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoPrerequisiteSpec {
    pub description: String,
}

/// Arguments for creating a new top-level Mikado Goal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoCreateGoalArgs {
    pub root: String,
    pub description: String,
}

/// Arguments for launching an inner ticket experiment for the active Mikado leaf.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoStartExperimentArgs {
    pub root: String,
    pub goal_id: String,
    pub node_id: String,
    pub subject: String,
    pub rationale: String,
    #[serde(default)]
    pub tool_call: Option<TicketToolCall>,
    pub predicted_outcome: String,
    #[serde(default)]
    pub model: Option<String>,
}

/// Arguments for adding child prerequisites under a Mikado node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoAddPrerequisitesArgs {
    pub root: String,
    pub goal_id: String,
    pub parent_node_id: String,
    pub prerequisites: Vec<MikadoPrerequisiteSpec>,
}

/// Arguments for focusing a different ready leaf node during `Planning`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoSelectNodeArgs {
    pub root: String,
    pub goal_id: String,
    pub node_id: String,
}

/// Arguments for retrieving a full Mikado goal graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoGetArgs {
    pub root: String,
    pub goal_id: String,
}

/// Arguments for listing Mikado goals and outer-loop engine state in a repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoListArgs {
    pub root: String,
}

/// Result returned when starting an inner ticket experiment from a Mikado leaf.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoStartExperimentOutput {
    pub graph: MikadoGoalGraph,
    pub ticket: Ticket,
}

/// Canonical Mikado outer-loop operation dispatched through `POST /api/mikado` (never a tool).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", content = "args", rename_all = "snake_case")]
pub enum MikadoAction {
    CreateGoal(MikadoCreateGoalArgs),
    StartExperiment(MikadoStartExperimentArgs),
    AddPrerequisites(MikadoAddPrerequisitesArgs),
    SelectNode(MikadoSelectNodeArgs),
    Get(MikadoGetArgs),
    List(MikadoListArgs),
}

impl MikadoAction {
    /// Canonical snake_case action name matching serde tag serialization.
    pub fn name(&self) -> &'static str {
        match self {
            Self::CreateGoal(_) => "create_goal",
            Self::StartExperiment(_) => "start_experiment",
            Self::AddPrerequisites(_) => "add_prerequisites",
            Self::SelectNode(_) => "select_node",
            Self::Get(_) => "get",
            Self::List(_) => "list",
        }
    }
}

/// HTTP request envelope for `POST /api/mikado`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikadoRequest {
    pub role: Role,
    pub action: MikadoAction,
}

/// Successful output returned by a Mikado engine transition or query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", content = "result", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum MikadoOutput {
    CreateGoal(MikadoGoalGraph),
    StartExperiment(MikadoStartExperimentOutput),
    AddPrerequisites(MikadoGoalGraph),
    SelectNode(MikadoGoalGraph),
    Get(MikadoGoalGraph),
    List(MikadoListOutput),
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

/// Role of a single message inside a recorded LLM conversation transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptMessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// One tool call emitted by the assistant inside a transcript turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// One message/turn in an LLM conversation transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptMessage {
    pub role: TranscriptMessageRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<TranscriptToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_tokens: Option<usize>,
}

/// Outcome of the agent invocation recorded by a transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptOutcome {
    Succeeded,
    Failed,
}

/// Full conversation transcript persisted to `.droska/transcripts/<id>.json` and committed to git.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationTranscript {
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<serde_json::Number>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub started_at: String,
    pub finished_at: String,
    pub outcome: TranscriptOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<serde_json::Value>,
    pub messages: Vec<TranscriptMessage>,
}

/// Output returned after persisting and committing a [`ConversationTranscript`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptRecordOutput {
    pub id: String,
    pub file_path: String,
    pub commit_sha: String,
}

/// Arguments for the `search_transcripts` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchTranscriptsArgs {
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mikado_goal_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mikado_node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<TranscriptOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_results: Option<usize>,
}

/// One matching transcript hit returned by `search_transcripts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptSearchHit {
    pub transcript_id: String,
    pub file_path: String,
    pub role: Role,
    pub phase: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mikado_goal_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mikado_node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    pub outcome: TranscriptOutcome,
    pub started_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_index: Option<usize>,
    pub snippet: String,
}

/// Output produced by the `search_transcripts` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchTranscriptsOutput {
    pub root: String,
    pub total_transcripts: usize,
    pub total_hits: usize,
    pub truncated: bool,
    pub hits: Vec<TranscriptSearchHit>,
}

/// Arguments for the `get_transcript` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GetTranscriptArgs {
    pub root: String,
    pub transcript_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_start: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_messages: Option<usize>,
}

/// Output produced by the `get_transcript` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GetTranscriptOutput {
    pub transcript: ConversationTranscript,
    pub total_messages: usize,
    pub message_start: usize,
    pub truncated: bool,
}

/// Arguments for the `find_files` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FindFilesArgs {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pattern: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_results: Option<usize>,
}

/// Output produced by the `find_files` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FindFilesOutput {
    pub path: String,
    pub total_matches: usize,
    pub truncated: bool,
    pub files: Vec<String>,
}

/// Arguments for the `git_log` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitLogArgs {
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// One commit summary returned by `git_log`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitLogEntry {
    pub sha: String,
    pub author: String,
    pub date: String,
    pub subject: String,
}

/// Output produced by the `git_log` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitLogOutput {
    pub root: String,
    pub commits: Vec<GitLogEntry>,
}

/// Arguments for the `git_diff` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDiffArgs {
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<usize>,
}

/// Output produced by the `git_diff` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDiffOutput {
    pub root: String,
    pub diff: String,
    pub truncated: bool,
}

/// Arguments for the `edit_file` write tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditFileArgs {
    pub path: String,
    pub old_text: String,
    pub new_text: String,
    #[serde(default)]
    pub replace_all: bool,
}

/// Output produced by the `edit_file` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditFileOutput {
    pub path: String,
    pub replacements: usize,
    pub bytes_written: usize,
}

/// Arguments for the `write_file` write tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteFileArgs {
    pub path: String,
    pub content: String,
}

/// Output produced by the `write_file` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteFileOutput {
    pub path: String,
    pub bytes_written: usize,
}

/// Arguments for the `rust__diagnostics` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustDiagnosticsArgs {
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package: Option<String>,
    #[serde(default)]
    pub all_targets: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_diagnostics: Option<usize>,
}

/// One structured compiler diagnostic returned by `rust__diagnostics`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustDiagnostic {
    pub level: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub col: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered: Option<String>,
}

/// Output produced by the `rust__diagnostics` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustDiagnosticsOutput {
    pub root: String,
    pub success: bool,
    pub total_diagnostics: usize,
    pub truncated: bool,
    pub diagnostics: Vec<RustDiagnostic>,
}

/// Arguments for the `python__run_doctests` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PythonRunDoctestsArgs {
    pub path: String,
    #[serde(default)]
    pub verbose: bool,
}

/// Output produced by the `python__run_doctests` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PythonRunDoctestsOutput {
    pub path: String,
    pub success: bool,
    pub attempted: usize,
    pub failed: usize,
    pub output: String,
    pub truncated: bool,
    pub timed_out: bool,
}

/// Arguments for the `rust__find_references` read-only tool (via `rust-analyzer`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustFindReferencesArgs {
    pub root: String,
    pub file: String,
    pub line: usize,
    pub col: usize,
    #[serde(default = "default_true")]
    pub include_declaration: bool,
}

fn default_true() -> bool {
    true
}

/// One semantic symbol reference location returned by `rust__find_references`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustLocation {
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub end_line: usize,
    pub end_col: usize,
}

/// Output produced by the `rust__find_references` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustFindReferencesOutput {
    pub root: String,
    pub references: Vec<RustLocation>,
}

/// Arguments for the `rust__rename_symbol` write-mode tool (via `rust-analyzer`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustRenameSymbolArgs {
    pub root: String,
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub new_name: String,
}

/// Output produced by the `rust__rename_symbol` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustRenameSymbolOutput {
    pub root: String,
    pub new_name: String,
    pub files_modified: Vec<String>,
    pub edits_applied: usize,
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

/// Live progress and timing metrics for one challenge inside an eval run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalChallengeProgress {
    pub task_id: String,
    pub slug: String,
    pub entry_point: String,
    pub status: EvalTaskStatus,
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

/// Speaker role for ephemeral read-only project chat messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatMessageRole {
    User,
    Assistant,
}

/// Single message turn sent in an ephemeral `/api/chat` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatTurn {
    pub role: ChatMessageRole,
    pub content: String,
}

/// Summary of one read-only tool invocation performed while answering a chat turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatToolTrace {
    pub tool: String,
    pub args_preview: String,
    pub ok: bool,
}

/// Request payload for `POST /api/chat` (stateless; nothing is persisted).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatRequest {
    pub messages: Vec<ChatTurn>,
}

/// Successful response payload from `POST /api/chat`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatResponse {
    pub reply: String,
    #[serde(default)]
    pub tool_calls: Vec<ChatToolTrace>,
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

/// Live snapshot returned by `POST /api/chat` and `GET /api/chat/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatJobStatus {
    pub id: String,
    pub state: ChatJobState,
    pub phase: String,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub stream_preview: String,
    #[serde(default)]
    pub tool_calls: Vec<ChatToolTrace>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_maps_to_ticket_actor() {
        assert_eq!(Role::Human.actor(), Actor::Human);
        assert_eq!(Role::Requester.actor(), Actor::Agent);
        assert_eq!(Role::ToolExecutor.actor(), Actor::Agent);
        assert_eq!(Role::Verifier.actor(), Actor::Agent);
    }

    #[test]
    fn tool_request_json_shape_and_roundtrip() {
        let req = ToolRequest {
            role: Role::Human,
            call: ToolCall::ListDir(ListDirArgs {
                path: "/home/neppord/droska".to_owned(),
                show_hidden: false,
            }),
        };

        let value = serde_json::to_value(&req).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "role": "human",
                "call": {
                    "tool": "list_dir",
                    "args": {
                        "path": "/home/neppord/droska",
                        "show_hidden": false,
                    }
                }
            })
        );

        let decoded: ToolRequest = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, req);

        let bash_req = ToolRequest {
            role: Role::ToolExecutor,
            call: ToolCall::Bash(BashArgs {
                command: "echo hi".to_owned(),
                cwd: "/tmp/repo".to_owned(),
                timeout_ms: 5000,
            }),
        };
        let bash_val = serde_json::to_value(&bash_req).unwrap();
        assert_eq!(bash_val["role"], "tool_executor");
        assert_eq!(
            serde_json::from_value::<Role>(serde_json::json!("woot_wizard")).unwrap(),
            Role::ToolExecutor
        );
        assert_eq!(bash_val["call"]["tool"], "bash");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(bash_val).unwrap(),
            bash_req
        );
    }

    #[test]
    fn tool_response_ok_and_err_json_shape_and_roundtrip() {
        let ok_resp = ToolResponse {
            role: Role::Requester,
            result: ToolResult::Ok {
                output: ToolOutput::ReadFile(ReadFileOutput {
                    path: "/tmp/example.rs".to_owned(),
                    total_bytes: 12,
                    total_lines: Some(1),
                    start_line: 1,
                    end_line: 1,
                    truncated: false,
                    is_binary: false,
                    content: "fn main() {}".to_owned(),
                }),
            },
        };

        let ok_value = serde_json::to_value(&ok_resp).unwrap();
        assert_eq!(
            ok_value,
            serde_json::json!({
                "role": "requester",
                "result": {
                    "status": "ok",
                    "output": {
                        "tool": "read_file",
                        "result": {
                            "path": "/tmp/example.rs",
                            "total_bytes": 12,
                            "total_lines": 1,
                            "start_line": 1,
                            "end_line": 1,
                            "truncated": false,
                            "is_binary": false,
                            "content": "fn main() {}"
                        }
                    }
                }
            })
        );
        assert_eq!(serde_json::from_value::<ToolResponse>(ok_value).unwrap(), ok_resp);

        let bash_resp = ToolResponse {
            role: Role::ToolExecutor,
            result: ToolResult::Ok {
                output: ToolOutput::Bash(BashOutput {
                    exit_code: 0,
                    stdout: "ok\n".to_owned(),
                    stderr: String::new(),
                    truncated: false,
                    timed_out: false,
                }),
            },
        };
        let bash_json = serde_json::to_value(&bash_resp).unwrap();
        assert_eq!(bash_json["result"]["output"]["tool"], "bash");
        assert_eq!(
            serde_json::from_value::<ToolResponse>(bash_json).unwrap(),
            bash_resp
        );

        let err_resp = ToolResponse {
            role: Role::Human,
            result: ToolResult::Err {
                error: ToolError {
                    code: ToolErrorCode::NotFound,
                    message: "not found".to_owned(),
                },
            },
        };

        let err_value = serde_json::to_value(&err_resp).unwrap();
        assert_eq!(
            err_value,
            serde_json::json!({
                "role": "human",
                "result": {
                    "status": "err",
                    "error": {
                        "code": "not_found",
                        "message": "not found"
                    }
                }
            })
        );
        assert_eq!(serde_json::from_value::<ToolResponse>(err_value).unwrap(), err_resp);
    }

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
    fn grep_and_tool_catalog_roundtrip() {
        let minimal_grep_req: ToolRequest = serde_json::from_value(serde_json::json!({
            "role": "requester",
            "call": {
                "tool": "grep",
                "args": {
                    "pattern": "fn main",
                    "path": "/tmp/repo"
                }
            }
        }))
        .unwrap();
        assert_eq!(minimal_grep_req.call.name(), "grep");
        match &minimal_grep_req.call {
            ToolCall::Grep(args) => {
                assert_eq!(args.pattern, "fn main");
                assert!(!args.case_insensitive);
                assert!(!args.fixed_strings);
                assert!(!args.show_hidden);
                assert_eq!(args.max_matches, None);
            }
            other => panic!("expected Grep, got {other:?}"),
        }

        let rec_req = ToolRequest {
            role: Role::Verifier,
            call: ToolCall::RecursiveGrep(GrepArgs {
                pattern: "TODO".to_owned(),
                path: "/tmp/repo".to_owned(),
                case_insensitive: true,
                fixed_strings: true,
                show_hidden: false,
                max_matches: Some(25),
                offset: 5,
                max_output_bytes: Some(8192),
            }),
        };
        assert_eq!(rec_req.call.name(), "recursive_grep");
        let rec_val = serde_json::to_value(&rec_req).unwrap();
        assert_eq!(rec_val["call"]["tool"], "recursive_grep");
        assert_eq!(rec_val["call"]["args"]["offset"], 5);
        assert_eq!(rec_val["call"]["args"]["max_output_bytes"], 8192);
        assert_eq!(
            serde_json::from_value::<ToolRequest>(rec_val).unwrap(),
            rec_req
        );

        let grep_resp = ToolResponse {
            role: Role::Requester,
            result: ToolResult::Ok {
                output: ToolOutput::RecursiveGrep(GrepOutput {
                    path: "/tmp/repo".to_owned(),
                    pattern: "TODO".to_owned(),
                    recursive: true,
                    files_searched: 3,
                    offset: 5,
                    next_offset: Some(6),
                    matches: vec![GrepMatch {
                        path: "/tmp/repo/src/lib.rs".to_owned(),
                        line_number: 12,
                        column: 4,
                        line: "// TODO: wire registry".to_owned(),
                    }],
                    truncated: true,
                }),
            },
        };
        let grep_resp_val = serde_json::to_value(&grep_resp).unwrap();
        assert_eq!(grep_resp_val["result"]["output"]["tool"], "recursive_grep");
        assert_eq!(
            serde_json::from_value::<ToolResponse>(grep_resp_val).unwrap(),
            grep_resp
        );

        let ro_desc = ToolDescriptor {
            name: "grep".to_owned(),
            namespace: None,
            description: "Search lines".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
            tags: vec![ToolTag::Read],
            backend: ToolBackendKind::Rust,
            allowed_tools: vec![],
            requires_ticket: false,
        };
        assert!(ro_desc.is_read_only());
        assert!(!ro_desc.is_write());

        let write_desc = ToolDescriptor {
            name: "touch_file".to_owned(),
            namespace: None,
            description: "Create empty file".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
            tags: vec![ToolTag::Read, ToolTag::Write],
            backend: ToolBackendKind::SingleShotWizard,
            allowed_tools: vec!["bash".to_owned()],
            requires_ticket: true,
        };
        assert!(!write_desc.is_read_only());
        assert!(write_desc.is_write());

        let catalog = ToolCatalog {
            tools: vec![ro_desc, write_desc],
        };
        let cat_val = serde_json::to_value(&catalog).unwrap();
        assert_eq!(cat_val["tools"][0]["tags"][0], "read");
        assert_eq!(cat_val["tools"][0]["backend"], "rust");
        assert_eq!(cat_val["tools"][1]["backend"], "single_shot_wizard");
        assert_eq!(cat_val["tools"][1]["allowed_tools"][0], "bash");
        assert_eq!(
            serde_json::from_value::<ToolCatalog>(cat_val).unwrap(),
            catalog
        );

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
    fn create_single_shot_wizard_tool_request_and_response_roundtrip() {
        let req = ToolRequest {
            role: Role::Human,
            call: ToolCall::CreateSingleShotWizardTool(CreateWizardToolArgs {
                name: "rename_file".to_owned(),
                description: "Rename or move a file.".to_owned(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "from": { "type": "string" },
                        "to": { "type": "string" }
                    },
                    "required": ["from", "to"]
                }),
                allowed_tools: vec!["bash".to_owned()],
                instructions: "Move `from` to `to` using mv.".to_owned(),
            }),
        };
        assert_eq!(req.call.name(), "create_single_shot_wizard_tool");
        let req_val = serde_json::to_value(&req).unwrap();
        assert_eq!(req_val["call"]["tool"], "create_single_shot_wizard_tool");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(req_val).unwrap(),
            req
        );

        let resp = ToolResponse {
            role: Role::ToolExecutor,
            result: ToolResult::Ok {
                output: ToolOutput::CreateSingleShotWizardTool(CreateWizardToolOutput {
                    name: "rename_file".to_owned(),
                    tool_file: "/repo/.wizards/rename_file.md".to_owned(),
                }),
            },
        };
        let resp_val = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            resp_val["result"]["output"]["tool"],
            "create_single_shot_wizard_tool"
        );
        assert_eq!(
            serde_json::from_value::<ToolResponse>(resp_val).unwrap(),
            resp
        );
    }

    #[test]
    fn multi_shot_wizard_backend_kind_and_create_multi_shot_wizard_tool_roundtrip() {
        assert_eq!(
            serde_json::to_value(ToolBackendKind::MultiShotWizard).unwrap(),
            serde_json::json!("multi_shot_wizard")
        );
        assert_eq!(
            serde_json::from_value::<ToolBackendKind>(serde_json::json!("multi_shot_wizard"))
                .unwrap(),
            ToolBackendKind::MultiShotWizard
        );

        let req = ToolRequest {
            role: Role::Human,
            call: ToolCall::CreateMultiShotWizardTool(CreateWizardToolArgs {
                name: "add_cli_option".to_owned(),
                description: "Add a CLI option or command to droska.".to_owned(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" }
                    },
                    "required": ["command"]
                }),
                allowed_tools: vec![
                    "list_dir".to_owned(),
                    "read_file".to_owned(),
                    "bash".to_owned(),
                ],
                instructions: "Inspect existing CLI parsing, then update it cleanly.".to_owned(),
            }),
        };
        assert_eq!(req.call.name(), "create_multi_shot_wizard_tool");
        let req_val = serde_json::to_value(&req).unwrap();
        assert_eq!(req_val["call"]["tool"], "create_multi_shot_wizard_tool");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(req_val).unwrap(),
            req
        );

        let resp = ToolResponse {
            role: Role::ToolExecutor,
            result: ToolResult::Ok {
                output: ToolOutput::CreateMultiShotWizardTool(CreateWizardToolOutput {
                    name: "add_cli_option".to_owned(),
                    tool_file: "/repo/.wizards/add_cli_option.md".to_owned(),
                }),
            },
        };
        let resp_val = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            resp_val["result"]["output"]["tool"],
            "create_multi_shot_wizard_tool"
        );
        assert_eq!(
            serde_json::from_value::<ToolResponse>(resp_val).unwrap(),
            resp
        );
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
    fn list_dir_args_defaults_show_hidden_to_false() {
        let parsed: ListDirArgs = serde_json::from_str(r#"{"path":"/tmp"}"#).unwrap();
        assert_eq!(parsed.path, "/tmp");
        assert!(!parsed.show_hidden);
    }
}
