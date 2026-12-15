use serde::{Deserialize, Serialize};

/// Who initiated a tool invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Actor {
    Human,
    Agent,
}

/// Canonical tool invocation dispatched through the shared tool boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", content = "args", rename_all = "snake_case")]
pub enum ToolCall {
    ListDir(ListDirArgs),
    ReadFile(ReadFileArgs),
    SimOpen(SimOpenArgs),
    SimMarkExecuted(SimMarkExecutedArgs),
    SimKeep(SimKeepArgs),
    SimRequestRevert(SimRequestRevertArgs),
    SimMarkReverted(SimMarkRevertedArgs),
    SimGet(SimGetArgs),
    SimList(SimListArgs),
}

/// HTTP request envelope for invoking a tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRequest {
    pub actor: Actor,
    pub call: ToolCall,
}

/// Successful output returned by a tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", content = "result", rename_all = "snake_case")]
pub enum ToolOutput {
    ListDir(ListDirOutput),
    ReadFile(ReadFileOutput),
    SimOpen(SimTicket),
    SimMarkExecuted(SimTicket),
    SimKeep(SimTicket),
    SimRequestRevert(SimTicket),
    SimMarkReverted(SimTicket),
    SimGet(SimTicket),
    SimList(SimListOutput),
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
    pub actor: Actor,
    pub result: ToolResult,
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

/// Initial filesystem context returned by `GET /api/context`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppContext {
    pub initial_dir: String,
    pub home_dir: Option<String>,
}

/// Lifecycle state of a SIM ticket in the 3-role WoOT workflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimStatus {
    Open,
    AwaitingVerification,
    RevertRequested,
    Kept,
    Reverted,
}

/// Arguments for opening a new `.sim/<id>.md` ticket before an edit action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimOpenArgs {
    pub root: String,
    pub root_cause: String,
    pub planned_edit: String,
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
    pub root_cause: Option<String>,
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
    pub root_cause: String,
    pub actor: Actor,
    pub model: Option<String>,
    pub executed_by: Option<Actor>,
    pub verified_by: Option<Actor>,
    pub reverted_by: Option<Actor>,
    pub created_at: String,
    pub executed_at: Option<String>,
    pub revert_requested_at: Option<String>,
    pub closed_at: Option<String>,
    pub planned_edit: String,
    pub predicted_outcome: String,
    pub execution_summary: Option<String>,
    pub observed_outcome: Option<String>,
    pub failure_hypothesis: Option<String>,
    pub revert_summary: Option<String>,
}

/// Count of tickets sharing a root cause within `<root>/.sim/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimRootCauseSummary {
    pub root_cause: String,
    pub count: usize,
}

/// Output produced by `sim_list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimListOutput {
    pub root: String,
    pub sim_dir: String,
    pub total_tickets: usize,
    pub tips: Vec<String>,
    pub root_causes: Vec<SimRootCauseSummary>,
    pub tickets: Vec<SimTicket>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_request_json_shape_and_roundtrip() {
        let req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::ListDir(ListDirArgs {
                path: "/home/neppord/droska".to_owned(),
                show_hidden: false,
            }),
        };

        let value = serde_json::to_value(&req).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "actor": "human",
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
    }

    #[test]
    fn tool_response_ok_and_err_json_shape_and_roundtrip() {
        let ok_resp = ToolResponse {
            actor: Actor::Agent,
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
                "actor": "agent",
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

        let err_resp = ToolResponse {
            actor: Actor::Human,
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
                "actor": "human",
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
        let open_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimOpen(SimOpenArgs {
                root: "/tmp/repo".to_owned(),
                root_cause: "truncate_off_by_one".to_owned(),
                planned_edit: "Fix slice bounds in read_file".to_owned(),
                predicted_outcome: "Line count matches split lines".to_owned(),
                parents: Some(vec!["20261214T214500Z-a1b2c3".to_owned()]),
                model: None,
            }),
        };
        let open_json = serde_json::to_value(&open_req).unwrap();
        assert_eq!(open_json["call"]["tool"], "sim_open");
        assert_eq!(serde_json::from_value::<ToolRequest>(open_json).unwrap(), open_req);

        let exec_req = ToolRequest {
            actor: Actor::Agent,
            call: ToolCall::SimMarkExecuted(SimMarkExecutedArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                execution_summary: "Edited read_file slice bounds".to_owned(),
            }),
        };
        let exec_json = serde_json::to_value(&exec_req).unwrap();
        assert_eq!(exec_json["call"]["tool"], "sim_mark_executed");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(exec_json).unwrap(),
            exec_req
        );

        let keep_req = ToolRequest {
            actor: Actor::Agent,
            call: ToolCall::SimKeep(SimKeepArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                observed_outcome: "All 8 tests passed".to_owned(),
            }),
        };
        let keep_json = serde_json::to_value(&keep_req).unwrap();
        assert_eq!(keep_json["call"]["tool"], "sim_keep");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(keep_json).unwrap(),
            keep_req
        );

        let req_revert = ToolRequest {
            actor: Actor::Agent,
            call: ToolCall::SimRequestRevert(SimRequestRevertArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                observed_outcome: "Panicked in tachys".to_owned(),
                failure_hypothesis: "Missing tachys ssr feature".to_owned(),
            }),
        };
        let req_revert_json = serde_json::to_value(&req_revert).unwrap();
        assert_eq!(req_revert_json["call"]["tool"], "sim_request_revert");
        assert_eq!(
            req_revert_json["call"]["args"]["failure_hypothesis"],
            "Missing tachys ssr feature"
        );
        assert_eq!(
            serde_json::from_value::<ToolRequest>(req_revert_json).unwrap(),
            req_revert
        );

        let mark_reverted = ToolRequest {
            actor: Actor::Agent,
            call: ToolCall::SimMarkReverted(SimMarkRevertedArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
                revert_summary: "Restored app.rs to clean state".to_owned(),
            }),
        };
        let mark_reverted_json = serde_json::to_value(&mark_reverted).unwrap();
        assert_eq!(mark_reverted_json["call"]["tool"], "sim_mark_reverted");
        assert_eq!(
            serde_json::from_value::<ToolRequest>(mark_reverted_json).unwrap(),
            mark_reverted
        );

        let get_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimGet(SimGetArgs {
                root: "/tmp/repo".to_owned(),
                id: "20261214T214500Z-a1b2c3".to_owned(),
            }),
        };
        let get_json = serde_json::to_value(&get_req).unwrap();
        assert_eq!(get_json["call"]["tool"], "sim_get");
        assert_eq!(serde_json::from_value::<ToolRequest>(get_json).unwrap(), get_req);

        let list_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimList(SimListArgs {
                root: "/tmp/repo".to_owned(),
                status: Some(SimStatus::Open),
                root_cause: Some("truncate".to_owned()),
                actor: Some(Actor::Human),
                query: Some("slice".to_owned()),
            }),
        };
        let list_json = serde_json::to_value(&list_req).unwrap();
        assert_eq!(list_json["call"]["tool"], "sim_list");
        assert_eq!(serde_json::from_value::<ToolRequest>(list_json).unwrap(), list_req);

        let ticket = SimTicket {
            id: "20261214T214500Z-a1b2c3".to_owned(),
            file_path: "/tmp/repo/.sim/20261214T214500Z-a1b2c3.md".to_owned(),
            parents: vec![],
            children: vec![],
            is_tip: true,
            status: SimStatus::Kept,
            root_cause: "truncate_off_by_one".to_owned(),
            actor: Actor::Human,
            model: Some("local-7b".to_owned()),
            executed_by: Some(Actor::Agent),
            verified_by: Some(Actor::Agent),
            reverted_by: None,
            created_at: "2026-12-14T21:45:00Z".to_owned(),
            executed_at: Some("2026-12-14T21:45:30Z".to_owned()),
            revert_requested_at: None,
            closed_at: Some("2026-12-14T21:46:00Z".to_owned()),
            planned_edit: "Fix bounds".to_owned(),
            predicted_outcome: "Passes tests".to_owned(),
            execution_summary: Some("Updated slice indices".to_owned()),
            observed_outcome: Some("Passed".to_owned()),
            failure_hypothesis: None,
            revert_summary: None,
        };

        let resp = ToolResponse {
            actor: Actor::Human,
            result: ToolResult::Ok {
                output: ToolOutput::SimGet(ticket.clone()),
            },
        };
        let resp_json = serde_json::to_value(&resp).unwrap();
        assert_eq!(resp_json["result"]["output"]["tool"], "sim_get");
        assert_eq!(serde_json::from_value::<ToolResponse>(resp_json).unwrap(), resp);
    }
}
