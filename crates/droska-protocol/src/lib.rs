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
    #[serde(rename = "droska__search_transcripts")]
    SearchTranscripts(SearchTranscriptsArgs),
    #[serde(rename = "droska__get_transcript")]
    GetTranscript(GetTranscriptArgs),
    #[serde(rename = "droska__list_wizard_examples")]
    ListWizardExamples(ListWizardExamplesArgs),
    #[serde(rename = "droska__get_wizard_example")]
    GetWizardExample(GetWizardExampleArgs),
    #[serde(rename = "git__log")]
    GitLog(GitLogArgs),
    #[serde(rename = "git__diff")]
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
    #[serde(rename = "droska__create_single_shot_wizard_tool")]
    CreateSingleShotWizardTool(CreateWizardToolArgs),
    #[serde(rename = "droska__create_multi_shot_wizard_tool")]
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
            Self::SearchTranscripts(_) => "droska__search_transcripts",
            Self::GetTranscript(_) => "droska__get_transcript",
            Self::ListWizardExamples(_) => "droska__list_wizard_examples",
            Self::GetWizardExample(_) => "droska__get_wizard_example",
            Self::GitLog(_) => "git__log",
            Self::GitDiff(_) => "git__diff",
            Self::EditFile(_) => "edit_file",
            Self::WriteFile(_) => "write_file",
            Self::RustDiagnostics(_) => "rust__diagnostics",
            Self::RustFindReferences(_) => "rust__find_references",
            Self::RustRenameSymbol(_) => "rust__rename_symbol",
            Self::PythonRunDoctests(_) => "python__run_doctests",
            Self::CreateSingleShotWizardTool(_) => "droska__create_single_shot_wizard_tool",
            Self::CreateMultiShotWizardTool(_) => "droska__create_multi_shot_wizard_tool",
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
    #[serde(rename = "droska__search_transcripts")]
    SearchTranscripts(SearchTranscriptsOutput),
    #[serde(rename = "droska__get_transcript")]
    GetTranscript(Box<GetTranscriptOutput>),
    #[serde(rename = "droska__list_wizard_examples")]
    ListWizardExamples(Box<ListWizardExamplesOutput>),
    #[serde(rename = "droska__get_wizard_example")]
    GetWizardExample(Box<GetWizardExampleOutput>),
    #[serde(rename = "git__log")]
    GitLog(GitLogOutput),
    #[serde(rename = "git__diff")]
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
    #[serde(rename = "droska__create_single_shot_wizard_tool")]
    CreateSingleShotWizardTool(CreateWizardToolOutput),
    #[serde(rename = "droska__create_multi_shot_wizard_tool")]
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

/// Arguments for `droska__create_single_shot_wizard_tool` and `droska__create_multi_shot_wizard_tool`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateWizardToolArgs {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
    pub allowed_tools: Vec<String>,
    pub instructions: String,
}

/// Output produced by `droska__create_single_shot_wizard_tool` and `droska__create_multi_shot_wizard_tool`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateWizardToolOutput {
    pub name: String,
    pub tool_file: String,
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

/// Arguments for opening a new `.droska/tickets/<id>.md` ticket before an edit action.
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

/// Arguments for listing and searching tickets under `<root>/.droska/tickets/`.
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

/// Count of tickets sharing a subject within `<root>/.droska/tickets/`.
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

/// Full Mikado node metadata and description loaded from `.droska/mikado/<id>.md`.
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

/// Exact token IDs, assistant loss mask, and optional student logprobs for an OPD rollout.
///
/// Invariant: `assistant_mask.len() == token_ids.len()`;
/// `score_positions = [i - 1 for i in 1..token_ids.len() if assistant_mask[i]]`;
/// `student_logprobs` is empty or has length equal to `score_positions.len()`
/// (ordered identically, predicting `token_ids[pos + 1]` at `pos`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RolloutTokenTrace {
    pub token_ids: Vec<u32>,
    pub assistant_mask: Vec<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub student_logprobs: Vec<f32>,
}

impl PartialEq for RolloutTokenTrace {
    fn eq(&self, other: &Self) -> bool {
        self.token_ids == other.token_ids
            && self.assistant_mask == other.assistant_mask
            && self.student_logprobs.len() == other.student_logprobs.len()
            && self
                .student_logprobs
                .iter()
                .zip(&other.student_logprobs)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

impl Eq for RolloutTokenTrace {}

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_trace: Option<RolloutTokenTrace>,
}

/// Output returned after persisting and committing a [`ConversationTranscript`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptRecordOutput {
    pub id: String,
    pub file_path: String,
    pub commit_sha: String,
}

/// Arguments for the `droska__search_transcripts` read-only tool.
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

/// One matching transcript hit returned by `droska__search_transcripts`.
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

/// Output produced by the `droska__search_transcripts` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchTranscriptsOutput {
    pub root: String,
    pub total_transcripts: usize,
    pub total_hits: usize,
    pub truncated: bool,
    pub hits: Vec<TranscriptSearchHit>,
}

/// Arguments for the `droska__get_transcript` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GetTranscriptArgs {
    pub root: String,
    pub transcript_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_start: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_messages: Option<usize>,
}

/// Output produced by the `droska__get_transcript` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GetTranscriptOutput {
    pub transcript: ConversationTranscript,
    pub total_messages: usize,
    pub message_start: usize,
    pub truncated: bool,
}

/// High-level outcome classification for a recorded wizard invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WizardExampleOutcome {
    Succeeded,
    NonZeroExit,
    Error,
}

/// Kind of filesystem change caused by a wizard invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WizardFileChangeKind {
    Created,
    Modified,
    Deleted,
    Renamed,
}

/// Single file entry touched during a wizard invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WizardChangedFile {
    pub path: String,
    pub kind: WizardFileChangeKind,
}

/// Workspace diff attributable strictly to one wizard invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WizardWorkspaceDiff {
    pub changed_files: Vec<WizardChangedFile>,
    pub diff_patch: String,
    pub diff_truncated: bool,
}

/// Recorded subtool execution step inside a wizard invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WizardSubtoolStep {
    pub tool: String,
    pub args: serde_json::Value,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ToolError>,
}

/// Versioned snapshot of a wizard tool's specification at invocation time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WizardSpecSnapshot {
    pub spec_hash: String,
    pub backend: ToolBackendKind,
    pub description: String,
    pub parameters: serde_json::Value,
    pub allowed_tools: Vec<String>,
    pub tags: Vec<ToolTag>,
    pub instructions: String,
    pub first_seen_at: String,
    pub last_seen_at: String,
    pub invocation_count: usize,
}

/// Immutable record of a single wizard tool invocation stored under `.droska/wizard_examples/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WizardExample {
    pub schema_version: u32,
    pub id: String,
    pub wizard_name: String,
    pub backend: ToolBackendKind,
    pub spec_hash: String,
    pub role: Role,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_head: Option<String>,
    pub started_at: String,
    pub finished_at: String,
    pub duration_ms: u64,
    pub args: serde_json::Value,
    pub arg_shape: String,
    pub outcome: WizardExampleOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_shape: Option<String>,
    pub output_truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ToolError>,
    pub commands: Vec<String>,
    pub subtool_steps: Vec<WizardSubtoolStep>,
    pub subtool_sequence: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_diff: Option<WizardWorkspaceDiff>,
    pub bucket_key: String,
}

/// Observed schema statistics for a single input or output JSON field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedFieldStats {
    pub present_count: usize,
    pub null_count: usize,
    pub value_types: Vec<String>,
    pub sample_values: Vec<serde_json::Value>,
}

/// Frequency and outcome statistics for a subtool call sequence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtoolPatternStats {
    pub sequence: Vec<String>,
    pub count: usize,
    pub succeeded_count: usize,
    pub failed_count: usize,
    pub sample_example_ids: Vec<String>,
}

/// Frequency and outcome statistics for a normalized bash command template.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandTemplateStats {
    pub template: String,
    pub count: usize,
    pub succeeded_count: usize,
    pub failed_count: usize,
    pub sample_command: String,
    pub sample_example_ids: Vec<String>,
}

/// Frequency and representative sample for a recurring error mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorModeStats {
    pub error_key: String,
    pub count: usize,
    pub sample_message: String,
    pub sample_example_ids: Vec<String>,
}

/// Aggregate summary of filesystem side effects observed across invocations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideEffectSummary {
    pub invocations_with_file_changes: usize,
    pub invocations_without_file_changes: usize,
    pub change_kinds: std::collections::BTreeMap<String, usize>,
    pub touched_extensions: std::collections::BTreeMap<String, usize>,
}

/// Equivalence bucket grouping structurally similar wizard invocations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExampleBucket {
    pub bucket_key: String,
    pub spec_hash: String,
    pub outcome: WizardExampleOutcome,
    pub arg_shape: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_shape: Option<String>,
    pub subtool_sequence: Vec<String>,
    pub effect_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    pub count: usize,
    pub first_example_id: String,
    pub latest_example_id: String,
    pub has_diff_representative: bool,
    pub representative_example_ids: Vec<String>,
}

/// Per-wizard promotion catalog stored at `.droska/wizard_examples/<wizard_name>/catalog.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WizardToolCatalog {
    pub schema_version: u32,
    pub wizard_name: String,
    pub updated_at: String,
    pub latest_spec_hash: String,
    pub total_invocations: usize,
    pub succeeded_count: usize,
    pub failed_count: usize,
    pub specs: std::collections::BTreeMap<String, WizardSpecSnapshot>,
    pub observed_input_fields: std::collections::BTreeMap<String, ObservedFieldStats>,
    pub observed_output_fields: std::collections::BTreeMap<String, ObservedFieldStats>,
    pub subtool_patterns: Vec<SubtoolPatternStats>,
    pub command_templates: Vec<CommandTemplateStats>,
    pub error_modes: Vec<ErrorModeStats>,
    pub side_effect_summary: SideEffectSummary,
    pub buckets: std::collections::BTreeMap<String, ExampleBucket>,
    pub recent_example_ids: Vec<String>,
}

/// Summary row for a single wizard tool in `.droska/wizard_examples/index.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WizardIndexEntry {
    pub wizard_name: String,
    pub backend: ToolBackendKind,
    pub latest_spec_hash: String,
    pub total_invocations: usize,
    pub succeeded_count: usize,
    pub failed_count: usize,
    pub distinct_buckets: usize,
    pub distinct_spec_hashes: usize,
    pub first_seen_at: String,
    pub last_seen_at: String,
}

/// Global index of recorded wizard examples stored at `.droska/wizard_examples/index.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WizardExamplesIndex {
    pub schema_version: u32,
    pub updated_at: String,
    pub wizards: std::collections::BTreeMap<String, WizardIndexEntry>,
}

/// Arguments for the `droska__list_wizard_examples` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListWizardExamplesArgs {
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wizard_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<WizardExampleOutcome>,
    #[serde(default)]
    pub only_latest_spec: bool,
    #[serde(default)]
    pub include_examples: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_examples: Option<usize>,
}

/// Output produced by the `droska__list_wizard_examples` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListWizardExamplesOutput {
    pub root: String,
    pub storage_dir: String,
    pub wizards: Vec<WizardIndexEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog: Option<WizardToolCatalog>,
    pub examples: Vec<WizardExample>,
}

/// Arguments for the `droska__get_wizard_example` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GetWizardExampleArgs {
    pub root: String,
    pub wizard_name: String,
    pub example_id: String,
}

/// Output produced by the `droska__get_wizard_example` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GetWizardExampleOutput {
    pub example: WizardExample,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<WizardSpecSnapshot>,
    pub file_path: String,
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

/// Arguments for the `git__log` read-only tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitLogArgs {
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// One commit summary returned by `git__log`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitLogEntry {
    pub sha: String,
    pub author: String,
    pub date: String,
    pub subject: String,
}

/// Output produced by the `git__log` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitLogOutput {
    pub root: String,
    pub commits: Vec<GitLogEntry>,
}

/// Arguments for the `git__diff` read-only tool.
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

/// Output produced by the `git__diff` tool.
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
        assert_eq!(req.call.name(), "droska__create_single_shot_wizard_tool");
        let req_val = serde_json::to_value(&req).unwrap();
        assert_eq!(req_val["call"]["tool"], "droska__create_single_shot_wizard_tool");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(req_val).unwrap(),
            req
        );

        let resp = ToolResponse {
            role: Role::ToolExecutor,
            result: ToolResult::Ok {
                output: ToolOutput::CreateSingleShotWizardTool(CreateWizardToolOutput {
                    name: "rename_file".to_owned(),
                    tool_file: "/repo/.droska/wizards/rename_file.md".to_owned(),
                }),
            },
        };
        let resp_val = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            resp_val["result"]["output"]["tool"],
            "droska__create_single_shot_wizard_tool"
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
        assert_eq!(req.call.name(), "droska__create_multi_shot_wizard_tool");
        let req_val = serde_json::to_value(&req).unwrap();
        assert_eq!(req_val["call"]["tool"], "droska__create_multi_shot_wizard_tool");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(req_val).unwrap(),
            req
        );

        let resp = ToolResponse {
            role: Role::ToolExecutor,
            result: ToolResult::Ok {
                output: ToolOutput::CreateMultiShotWizardTool(CreateWizardToolOutput {
                    name: "add_cli_option".to_owned(),
                    tool_file: "/repo/.droska/wizards/add_cli_option.md".to_owned(),
                }),
            },
        };
        let resp_val = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            resp_val["result"]["output"]["tool"],
            "droska__create_multi_shot_wizard_tool"
        );
        assert_eq!(
            serde_json::from_value::<ToolResponse>(resp_val).unwrap(),
            resp
        );
    }

    #[test]
    fn list_dir_args_defaults_show_hidden_to_false() {
        let parsed: ListDirArgs = serde_json::from_str(r#"{"path":"/tmp"}"#).unwrap();
        assert_eq!(parsed.path, "/tmp");
        assert!(!parsed.show_hidden);
    }

    #[test]
    fn conversation_transcript_token_trace_serde_and_legacy_compat() {
        let legacy_json = serde_json::json!({
            "id": "tr-1",
            "role": "requester",
            "phase": "plan_experiment",
            "started_at": "2026-12-25T00:00:00Z",
            "finished_at": "2026-12-25T00:00:01Z",
            "outcome": "succeeded",
            "messages": []
        });
        let legacy: ConversationTranscript = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(legacy.token_trace, None);
        assert!(serde_json::to_value(&legacy).unwrap().get("token_trace").is_none());

        let mut with_trace = legacy;
        with_trace.token_trace = Some(RolloutTokenTrace {
            token_ids: vec![10, 20, 30, 40],
            assistant_mask: vec![false, false, true, true],
            student_logprobs: vec![-0.5, -1.25],
        });
        let val = serde_json::to_value(&with_trace).unwrap();
        let decoded: ConversationTranscript = serde_json::from_value(val).unwrap();
        assert_eq!(decoded, with_trace);

        let no_lp = RolloutTokenTrace {
            token_ids: vec![1, 2],
            assistant_mask: vec![false, true],
            student_logprobs: Vec::new(),
        };
        let no_lp_val = serde_json::to_value(&no_lp).unwrap();
        assert!(no_lp_val.get("student_logprobs").is_none());
        assert_eq!(
            serde_json::from_value::<RolloutTokenTrace>(no_lp_val).unwrap(),
            no_lp
        );
    }

    #[test]
    fn wizard_examples_tools_roundtrip() {
        let list_req = ToolRequest {
            role: Role::Requester,
            call: ToolCall::ListWizardExamples(ListWizardExamplesArgs {
                root: "/repo".to_owned(),
                wizard_name: Some("touch_file".to_owned()),
                spec_hash: None,
                outcome: Some(WizardExampleOutcome::Succeeded),
                only_latest_spec: true,
                include_examples: true,
                max_examples: Some(5),
            }),
        };
        assert_eq!(list_req.call.name(), "droska__list_wizard_examples");
        let list_val = serde_json::to_value(&list_req).unwrap();
        assert_eq!(list_val["call"]["tool"], "droska__list_wizard_examples");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(list_val).unwrap(),
            list_req
        );

        let get_req = ToolRequest {
            role: Role::Human,
            call: ToolCall::GetWizardExample(GetWizardExampleArgs {
                root: "/repo".to_owned(),
                wizard_name: "touch_file".to_owned(),
                example_id: "20261225T160000Z-abcdef".to_owned(),
            }),
        };
        assert_eq!(get_req.call.name(), "droska__get_wizard_example");
        let get_val = serde_json::to_value(&get_req).unwrap();
        assert_eq!(get_val["call"]["tool"], "droska__get_wizard_example");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(get_val).unwrap(),
            get_req
        );

        let example = WizardExample {
            schema_version: 1,
            id: "20261225T160000Z-abcdef".to_owned(),
            wizard_name: "touch_file".to_owned(),
            backend: ToolBackendKind::SingleShotWizard,
            spec_hash: "0123456789abcdef".to_owned(),
            role: Role::ToolExecutor,
            cwd: Some("/repo".to_owned()),
            git_head: Some("deadbeef".to_owned()),
            started_at: "2026-12-25T16:00:00Z".to_owned(),
            finished_at: "2026-12-25T16:00:01Z".to_owned(),
            duration_ms: 1000,
            args: serde_json::json!({ "path": "AGENTS.md" }),
            arg_shape: "{path:str}".to_owned(),
            outcome: WizardExampleOutcome::Succeeded,
            exit_code: Some(0),
            output: Some(serde_json::json!({ "exit_code": 0, "command": "touch AGENTS.md" })),
            output_shape: Some("{command:str,exit_code:int}".to_owned()),
            output_truncated: false,
            error: None,
            commands: vec!["touch AGENTS.md".to_owned()],
            subtool_steps: vec![WizardSubtoolStep {
                tool: "bash".to_owned(),
                args: serde_json::json!({ "command": "touch AGENTS.md" }),
                status: "ok".to_owned(),
                exit_code: Some(0),
                error: None,
            }],
            subtool_sequence: vec!["bash".to_owned()],
            workspace_diff: Some(WizardWorkspaceDiff {
                changed_files: vec![WizardChangedFile {
                    path: "AGENTS.md".to_owned(),
                    kind: WizardFileChangeKind::Created,
                }],
                diff_patch: "--- /dev/null\n+++ b/AGENTS.md\n".to_owned(),
                diff_truncated: false,
            }),
            bucket_key: "01234567|succeeded|{path:str}|bash|create|-".to_owned(),
        };

        let get_resp = ToolResponse {
            role: Role::Human,
            result: ToolResult::Ok {
                output: ToolOutput::GetWizardExample(Box::new(GetWizardExampleOutput {
                    example,
                    spec: None,
                    file_path: "/repo/.droska/wizard_examples/touch_file/examples/20261225T160000Z-abcdef.json".to_owned(),
                })),
            },
        };
        let get_resp_val = serde_json::to_value(&get_resp).unwrap();
        assert_eq!(
            get_resp_val["result"]["output"]["tool"],
            "droska__get_wizard_example"
        );
        assert_eq!(
            serde_json::from_value::<ToolResponse>(get_resp_val).unwrap(),
            get_resp
        );

        let list_resp = ToolResponse {
            role: Role::Requester,
            result: ToolResult::Ok {
                output: ToolOutput::ListWizardExamples(Box::new(ListWizardExamplesOutput {
                    root: "/repo".to_owned(),
                    storage_dir: "/repo/.droska/wizard_examples".to_owned(),
                    wizards: Vec::new(),
                    catalog: None,
                    examples: Vec::new(),
                })),
            },
        };
        let list_resp_val = serde_json::to_value(&list_resp).unwrap();
        assert_eq!(
            list_resp_val["result"]["output"]["tool"],
            "droska__list_wizard_examples"
        );
        assert_eq!(
            serde_json::from_value::<ToolResponse>(list_resp_val).unwrap(),
            list_resp
        );
    }
}
