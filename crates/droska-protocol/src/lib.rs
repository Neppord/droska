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
    WootWizard,
    Verifier,
}

impl Role {
    /// Map the fine-grained authorization role to the SIM actor recorded on tickets.
    pub fn actor(self) -> Actor {
        match self {
            Self::Human => Actor::Human,
            Self::Requester | Self::WootWizard | Self::Verifier => Actor::Agent,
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
    Wizard,
}

/// Public schema and capability descriptor for a registered tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDescriptor {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
    pub tags: Vec<ToolTag>,
    pub backend: ToolBackendKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    pub requires_sim_ticket: bool,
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
    CreateWizardTool(CreateWizardToolArgs),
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
            Self::CreateWizardTool(_) => "create_wizard_tool",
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
    CreateWizardTool(CreateWizardToolOutput),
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
    pub matches: Vec<GrepMatch>,
    pub truncated: bool,
}

/// Arguments for the `create_wizard_tool` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateWizardToolArgs {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
    pub allowed_tools: Vec<String>,
    pub instructions: String,
}

/// Output produced by `create_wizard_tool`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateWizardToolOutput {
    pub name: String,
    pub tool_file: String,
    pub mod_file: String,
}

/// Initial filesystem context returned by `GET /api/context`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppContext {
    pub initial_dir: String,
    pub home_dir: Option<String>,
}

/// Lifecycle state of a SIM ticket in the 3-role WoOT workflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimStatus {
    Open,
    AwaitingVerification,
    RevertRequested,
    Kept,
    Reverted,
}

/// Structured tool invocation attached to a SIM ticket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimToolCall {
    pub tool: String,
    pub args: serde_json::Value,
}

/// Arguments for opening a new `.sim/<id>.md` ticket before an edit action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimOpenArgs {
    pub root: String,
    pub subject: String,
    pub rationale: String,
    #[serde(default)]
    pub tool_call: Option<SimToolCall>,
    pub predicted_outcome: String,
    pub parents: Option<Vec<String>>,
    pub model: Option<String>,
}

/// Arguments for marking an open SIM ticket as executed (`open -> awaiting_verification`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimMarkExecutedArgs {
    pub root: String,
    pub id: String,
    pub execution_summary: String,
}

/// Arguments for verifying and keeping a SIM ticket (`awaiting_verification -> kept`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimKeepArgs {
    pub root: String,
    pub id: String,
    pub observed_outcome: String,
}

/// Arguments for rejecting an executed SIM ticket and requesting revert (`awaiting_verification -> revert_requested`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimRequestRevertArgs {
    pub root: String,
    pub id: String,
    pub observed_outcome: String,
    pub failure_hypothesis: String,
}

/// Arguments for confirming revert completion (`revert_requested -> reverted`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimMarkRevertedArgs {
    pub root: String,
    pub id: String,
    pub revert_summary: String,
}

/// Arguments for retrieving a single SIM ticket by ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimGetArgs {
    pub root: String,
    pub id: String,
}

/// Arguments for listing and searching SIM tickets under `<root>/.sim/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimListArgs {
    pub root: String,
    pub status: Option<SimStatus>,
    pub subject: Option<String>,
    pub actor: Option<Actor>,
    pub query: Option<String>,
}

/// Full SIM ticket record including derived DAG links (`children`, `is_tip`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimTicket {
    pub id: String,
    pub file_path: String,
    pub parents: Vec<String>,
    pub children: Vec<String>,
    pub is_tip: bool,
    pub status: SimStatus,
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
    pub tool_call: Option<SimToolCall>,
    pub predicted_outcome: String,
    pub execution_summary: Option<String>,
    pub observed_outcome: Option<String>,
    pub failure_hypothesis: Option<String>,
    pub revert_summary: Option<String>,
}

/// Count of tickets sharing a subject within `<root>/.sim/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimSubjectSummary {
    pub subject: String,
    pub count: usize,
}

/// Output produced by [`SimAction::List`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimListOutput {
    pub root: String,
    pub sim_dir: String,
    pub total_tickets: usize,
    pub tips: Vec<String>,
    pub subjects: Vec<SimSubjectSummary>,
    pub tickets: Vec<SimTicket>,
}

/// Canonical SIM lifecycle or query operation dispatched outside the agent tool registry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", content = "args", rename_all = "snake_case")]
pub enum SimAction {
    Open(SimOpenArgs),
    MarkExecuted(SimMarkExecutedArgs),
    Keep(SimKeepArgs),
    RequestRevert(SimRequestRevertArgs),
    MarkReverted(SimMarkRevertedArgs),
    Get(SimGetArgs),
    List(SimListArgs),
}

impl SimAction {
    /// Canonical snake_case action name matching serde tag serialization.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Open(_) => "open",
            Self::MarkExecuted(_) => "mark_executed",
            Self::Keep(_) => "keep",
            Self::RequestRevert(_) => "request_revert",
            Self::MarkReverted(_) => "mark_reverted",
            Self::Get(_) => "get",
            Self::List(_) => "list",
        }
    }
}

/// HTTP request envelope for `POST /api/sim`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimRequest {
    pub role: Role,
    pub action: SimAction,
}

/// Successful output returned by a SIM action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", content = "result", rename_all = "snake_case")]
pub enum SimOutput {
    Open(SimTicket),
    MarkExecuted(SimTicket),
    Keep(SimTicket),
    RequestRevert(SimTicket),
    MarkReverted(SimTicket),
    Get(SimTicket),
    List(SimListOutput),
}

/// Tagged outcome of a SIM action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum SimResult {
    Ok { output: SimOutput },
    Err { error: ToolError },
}

/// HTTP response envelope returned by `POST /api/sim`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimResponse {
    pub role: Role,
    pub result: SimResult,
}

/// Phase of work currently active or completed in the SIM event loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimWorkPhase {
    ExecutingTool,
    Reviewing,
    Reverting,
}

/// Execution status for a SIM ticket processed by the runtime event loop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SimExecutionStatus {
    Idle,
    Running {
        phase: SimWorkPhase,
        label: String,
    },
    Completed {
        phase: SimWorkPhase,
        label: String,
    },
    Failed {
        phase: SimWorkPhase,
        label: String,
        error: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_maps_to_sim_actor() {
        assert_eq!(Role::Human.actor(), Actor::Human);
        assert_eq!(Role::Requester.actor(), Actor::Agent);
        assert_eq!(Role::WootWizard.actor(), Actor::Agent);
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
            role: Role::WootWizard,
            call: ToolCall::Bash(BashArgs {
                command: "echo hi".to_owned(),
                cwd: "/tmp/repo".to_owned(),
                timeout_ms: 5000,
            }),
        };
        let bash_val = serde_json::to_value(&bash_req).unwrap();
        assert_eq!(bash_val["role"], "woot_wizard");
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
            role: Role::WootWizard,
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
    fn sim_requests_and_responses_roundtrip() {
        let open_req = SimRequest {
            role: Role::Human,
            action: SimAction::Open(SimOpenArgs {
                root: "/tmp/repo".to_owned(),
                subject: "Fix slice bounds in read_file".to_owned(),
                rationale: "Truncate check was off by one at end_line boundary.".to_owned(),
                tool_call: Some(SimToolCall {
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
        assert_eq!(serde_json::from_value::<SimRequest>(open_json).unwrap(), open_req);

        let exec_req = SimRequest {
            role: Role::WootWizard,
            action: SimAction::MarkExecuted(SimMarkExecutedArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                execution_summary: "Edited read_file slice bounds".to_owned(),
            }),
        };
        assert_eq!(exec_req.action.name(), "mark_executed");
        let exec_json = serde_json::to_value(&exec_req).unwrap();
        assert_eq!(exec_json["action"]["action"], "mark_executed");
        assert_eq!(serde_json::from_value::<SimRequest>(exec_json).unwrap(), exec_req);

        let keep_req = SimRequest {
            role: Role::Verifier,
            action: SimAction::Keep(SimKeepArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                observed_outcome: "All 8 tests passed".to_owned(),
            }),
        };
        assert_eq!(keep_req.action.name(), "keep");
        let keep_json = serde_json::to_value(&keep_req).unwrap();
        assert_eq!(keep_json["action"]["action"], "keep");
        assert_eq!(serde_json::from_value::<SimRequest>(keep_json).unwrap(), keep_req);

        let req_revert = SimRequest {
            role: Role::Verifier,
            action: SimAction::RequestRevert(SimRequestRevertArgs {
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
            serde_json::from_value::<SimRequest>(req_revert_json).unwrap(),
            req_revert
        );

        let mark_reverted = SimRequest {
            role: Role::WootWizard,
            action: SimAction::MarkReverted(SimMarkRevertedArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                revert_summary: "Restored app.rs to clean state".to_owned(),
            }),
        };
        assert_eq!(mark_reverted.action.name(), "mark_reverted");
        let mark_reverted_json = serde_json::to_value(&mark_reverted).unwrap();
        assert_eq!(mark_reverted_json["action"]["action"], "mark_reverted");
        assert_eq!(
            serde_json::from_value::<SimRequest>(mark_reverted_json).unwrap(),
            mark_reverted
        );

        let get_req = SimRequest {
            role: Role::Human,
            action: SimAction::Get(SimGetArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
            }),
        };
        assert_eq!(get_req.action.name(), "get");
        let get_json = serde_json::to_value(&get_req).unwrap();
        assert_eq!(get_json["action"]["action"], "get");
        assert_eq!(serde_json::from_value::<SimRequest>(get_json).unwrap(), get_req);

        let list_req = SimRequest {
            role: Role::Human,
            action: SimAction::List(SimListArgs {
                root: "/tmp/repo".to_owned(),
                status: Some(SimStatus::Open),
                subject: Some("slice".to_owned()),
                actor: Some(Actor::Human),
                query: Some("slice".to_owned()),
            }),
        };
        assert_eq!(list_req.action.name(), "list");
        let list_json = serde_json::to_value(&list_req).unwrap();
        assert_eq!(list_json["action"]["action"], "list");
        assert_eq!(serde_json::from_value::<SimRequest>(list_json).unwrap(), list_req);

        let ticket = SimTicket {
            id: "20261214T214500Z-a1b2c3".to_owned(),
            file_path: "/tmp/repo/.sim/20261214T214500Z-a1b2c3.md".to_owned(),
            parents: vec![],
            children: vec![],
            is_tip: true,
            status: SimStatus::Kept,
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
            predicted_outcome: "Passes tests".to_owned(),
            execution_summary: Some("Updated slice indices".to_owned()),
            observed_outcome: Some("Passed".to_owned()),
            failure_hypothesis: None,
            revert_summary: None,
        };

        let resp = SimResponse {
            role: Role::Human,
            result: SimResult::Ok {
                output: SimOutput::Get(ticket.clone()),
            },
        };
        let resp_json = serde_json::to_value(&resp).unwrap();
        assert_eq!(resp_json["result"]["output"]["action"], "get");
        assert_eq!(serde_json::from_value::<SimResponse>(resp_json).unwrap(), resp);

        let err_resp = SimResponse {
            role: Role::Requester,
            result: SimResult::Err {
                error: ToolError {
                    code: ToolErrorCode::PermissionDenied,
                    message: "role requester is not permitted to perform SIM action keep"
                        .to_owned(),
                },
            },
        };
        let err_json = serde_json::to_value(&err_resp).unwrap();
        assert_eq!(serde_json::from_value::<SimResponse>(err_json).unwrap(), err_resp);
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
            }),
        };
        assert_eq!(rec_req.call.name(), "recursive_grep");
        let rec_val = serde_json::to_value(&rec_req).unwrap();
        assert_eq!(rec_val["call"]["tool"], "recursive_grep");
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
                    matches: vec![GrepMatch {
                        path: "/tmp/repo/src/lib.rs".to_owned(),
                        line_number: 12,
                        column: 4,
                        line: "// TODO: wire registry".to_owned(),
                    }],
                    truncated: false,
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
            description: "Search lines".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
            tags: vec![ToolTag::Read],
            backend: ToolBackendKind::Rust,
            allowed_tools: vec![],
            requires_sim_ticket: false,
        };
        assert!(ro_desc.is_read_only());
        assert!(!ro_desc.is_write());

        let write_desc = ToolDescriptor {
            name: "touch_file".to_owned(),
            description: "Create empty file".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
            tags: vec![ToolTag::Read, ToolTag::Write],
            backend: ToolBackendKind::Wizard,
            allowed_tools: vec!["bash".to_owned()],
            requires_sim_ticket: true,
        };
        assert!(!write_desc.is_read_only());
        assert!(write_desc.is_write());

        let catalog = ToolCatalog {
            tools: vec![ro_desc, write_desc],
        };
        let cat_val = serde_json::to_value(&catalog).unwrap();
        assert_eq!(cat_val["tools"][0]["tags"][0], "read");
        assert_eq!(cat_val["tools"][0]["backend"], "rust");
        assert_eq!(cat_val["tools"][1]["backend"], "wizard");
        assert_eq!(cat_val["tools"][1]["allowed_tools"][0], "bash");
        assert_eq!(
            serde_json::from_value::<ToolCatalog>(cat_val).unwrap(),
            catalog
        );

        for status in [
            SimExecutionStatus::Idle,
            SimExecutionStatus::Running {
                phase: SimWorkPhase::ExecutingTool,
                label: "delete_lines (wizard)".to_owned(),
            },
            SimExecutionStatus::Completed {
                phase: SimWorkPhase::Reviewing,
                label: "Reviewer".to_owned(),
            },
            SimExecutionStatus::Failed {
                phase: SimWorkPhase::Reverting,
                label: "Revert".to_owned(),
                error: "command failed".to_owned(),
            },
        ] {
            let val = serde_json::to_value(&status).unwrap();
            assert_eq!(serde_json::from_value::<SimExecutionStatus>(val).unwrap(), status);
        }
    }

    #[test]
    fn create_wizard_tool_request_and_response_roundtrip() {
        let req = ToolRequest {
            role: Role::Human,
            call: ToolCall::CreateWizardTool(CreateWizardToolArgs {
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
        assert_eq!(req.call.name(), "create_wizard_tool");
        let req_val = serde_json::to_value(&req).unwrap();
        assert_eq!(req_val["call"]["tool"], "create_wizard_tool");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(req_val).unwrap(),
            req
        );

        let resp = ToolResponse {
            role: Role::WootWizard,
            result: ToolResult::Ok {
                output: ToolOutput::CreateWizardTool(CreateWizardToolOutput {
                    name: "rename_file".to_owned(),
                    tool_file: "/repo/crates/droska-tools/src/wizards/rename_file.rs".to_owned(),
                    mod_file: "/repo/crates/droska-tools/src/wizards/mod.rs".to_owned(),
                }),
            },
        };
        let resp_val = serde_json::to_value(&resp).unwrap();
        assert_eq!(resp_val["result"]["output"]["tool"], "create_wizard_tool");
        assert_eq!(
            serde_json::from_value::<ToolResponse>(resp_val).unwrap(),
            resp
        );
    }
}
