//! Stdio Model Context Protocol (MCP) JSON-RPC 2.0 server exposing Droska's tools, tickets, and Mikado.
//!
//! Usage: `droska-mcp [--root PATH] [--role human|requester|verifier]`

use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process;

use droska_protocol::{
    MikadoAction, MikadoCreateGoalArgs, MikadoListArgs, Role, TicketAction, TicketListArgs,
    TicketOpenArgs,
};
use droska_store::{mikado, ticket};
use droska_tools::ToolRegistry;
use serde_json::{Value, json};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

struct McpConfig {
    root: PathBuf,
    role: Role,
}

fn parse_args() -> Result<McpConfig, String> {
    let mut args = env::args().skip(1);
    let mut root = env::current_dir().map_err(|e| format!("failed to get cwd: {e}"))?;
    let mut role = Role::Human;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--root" => {
                let val = args.next().ok_or("--root requires a path")?;
                root = PathBuf::from(val);
            }
            "--role" => {
                let val = args
                    .next()
                    .ok_or("--role requires human|requester|verifier|tool_executor")?;
                role = match val.as_str() {
                    "human" => Role::Human,
                    "requester" => Role::Requester,
                    "verifier" => Role::Verifier,
                    "tool_executor" => Role::ToolExecutor,
                    other => return Err(format!("unknown role '{other}'")),
                };
            }
            "--help" | "-h" => {
                eprintln!(
                    "usage: droska-mcp [--root PATH] [--role human|requester|verifier|tool_executor]"
                );
                process::exit(0);
            }
            other => return Err(format!("unexpected argument '{other}'")),
        }
    }

    Ok(McpConfig { root, role })
}

fn mcp_tool_list(registry: &ToolRegistry, role: Role) -> Vec<Value> {
    let mut tools: Vec<Value> = registry
        .descriptors_for_role(role)
        .into_iter()
        .filter(|desc| desc.backend == droska_protocol::ToolBackendKind::Rust)
        .map(|desc| {
            json!({
                "name": desc.name,
                "description": desc.description,
                "inputSchema": desc.parameters,
            })
        })
        .collect();

    tools.push(json!({
        "name": "droska__mikado_list",
        "description": "List Mikado goals and current autonomous engine state for the repository.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": { "type": "string", "description": "Optional repository root override." }
            }
        }
    }));

    if role == Role::Human {
        tools.push(json!({
            "name": "droska__mikado_create_goal",
            "description": "Create a new top-level Mikado goal in the repository.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "description": { "type": "string", "description": "Goal description." },
                    "root": { "type": "string", "description": "Optional repository root override." }
                },
                "required": ["description"]
            }
        }));
    }

    tools.push(json!({
        "name": "droska__ticket_list",
        "description": "List tickets in the repository.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": { "type": ["string", "null"], "description": "Optional substring filter." },
                "root": { "type": "string", "description": "Optional repository root override." }
            }
        }
    }));

    if matches!(role, Role::Human | Role::Requester) {
        tools.push(json!({
            "name": "droska__ticket_open",
            "description": "Open a new ticket in the repository.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "subject": { "type": "string" },
                    "rationale": { "type": "string" },
                    "predicted_outcome": { "type": "string" },
                    "root": { "type": "string", "description": "Optional repository root override." }
                },
                "required": ["subject", "rationale", "predicted_outcome"]
            }
        }));
    }

    tools
}

fn resolve_confined_mcp_root(default_root: &Path, raw: Option<&str>) -> Result<String, String> {
    let Some(requested) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(default_root.to_string_lossy().into_owned());
    };
    let canon_default =
        std::fs::canonicalize(default_root).unwrap_or_else(|_| default_root.to_path_buf());
    let canon_req = std::fs::canonicalize(requested)
        .map_err(|err| format!("invalid root '{requested}': {err}"))?;
    if !canon_req.starts_with(&canon_default) {
        return Err(format!(
            "root '{}' escapes configured MCP root '{}'",
            canon_req.display(),
            canon_default.display()
        ));
    }
    Ok(canon_req.to_string_lossy().into_owned())
}

fn call_mcp_tool(
    registry: &ToolRegistry,
    default_root: &Path,
    role: Role,
    name: &str,
    arguments: &Value,
) -> (String, bool) {
    let root_str = match resolve_confined_mcp_root(
        default_root,
        arguments.get("root").and_then(Value::as_str),
    ) {
        Ok(r) => r,
        Err(msg) => return (format!("error (PermissionDenied): {msg}"), true),
    };

    match name {
        "droska__mikado_list" => match mikado::dispatch(role, &MikadoAction::List(MikadoListArgs { root: root_str })) {
            Ok(out) => (serde_json::to_string_pretty(&out).unwrap_or_default(), false),
            Err(err) => (format!("error ({:?}): {}", err.code, err.message), true),
        },
        "droska__mikado_create_goal" => {
            let Some(description) = arguments.get("description").and_then(Value::as_str) else {
                return ("missing required argument 'description'".to_owned(), true);
            };
            match mikado::dispatch(
                role,
                &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                    root: root_str,
                    description: description.to_owned(),
                }),
            ) {
                Ok(out) => (serde_json::to_string_pretty(&out).unwrap_or_default(), false),
                Err(err) => (format!("error ({:?}): {}", err.code, err.message), true),
            }
        }
        "droska__ticket_list" => {
            let query = arguments
                .get("query")
                .and_then(Value::as_str)
                .map(str::to_owned);
            match ticket::dispatch(
                role,
                &TicketAction::List(TicketListArgs {
                    root: root_str,
                    status: None,
                    actor: None,
                    subject: None,
                    query,
                }),
            ) {
                Ok(out) => (serde_json::to_string_pretty(&out).unwrap_or_default(), false),
                Err(err) => (format!("error ({:?}): {}", err.code, err.message), true),
            }
        }
        "droska__ticket_open" => {
            let (Some(subject), Some(rationale), Some(predicted_outcome)) = (
                arguments.get("subject").and_then(Value::as_str),
                arguments.get("rationale").and_then(Value::as_str),
                arguments.get("predicted_outcome").and_then(Value::as_str),
            ) else {
                return (
                    "missing required arguments 'subject', 'rationale', or 'predicted_outcome'"
                        .to_owned(),
                    true,
                );
            };
            match ticket::dispatch(
                role,
                &TicketAction::Open(TicketOpenArgs {
                    root: root_str,
                    subject: subject.to_owned(),
                    rationale: rationale.to_owned(),
                    tool_call: None,
                    predicted_outcome: predicted_outcome.to_owned(),
                    parents: None,
                    model: None,
                }),
            ) {
                Ok(out) => (serde_json::to_string_pretty(&out).unwrap_or_default(), false),
                Err(err) => (format!("error ({:?}): {}", err.code, err.message), true),
            }
        }
        other => match registry.invoke_json_in(role, other, arguments.clone(), Some(default_root)) {
            Ok(val) => (serde_json::to_string_pretty(&val).unwrap_or_default(), false),
            Err(err) => (format!("error ({:?}): {}", err.code, err.message), true),
        },
    }
}

/// Handle a single MCP JSON-RPC 2.0 request line; returns `None` for notifications.
fn handle_jsonrpc(
    registry: &ToolRegistry,
    default_root: &Path,
    role: Role,
    req: &Value,
) -> Option<Value> {
    if !req.is_object() {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": { "code": -32600, "message": "Invalid Request: expected JSON object" }
        }));
    }
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications (no `id`) must not receive a response.
    let id = id?;

    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {
                "tools": {}
            },
            "serverInfo": {
                "name": "droska-mcp",
                "version": env!("CARGO_PKG_VERSION"),
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({
            "tools": mcp_tool_list(registry, role)
        })),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": "missing params.name" }
                }));
            };
            let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let (text, is_error) = call_mcp_tool(registry, default_root, role, name, &arguments);
            Ok(json!({
                "content": [{ "type": "text", "text": text }],
                "isError": is_error,
            }))
        }
        other => Err((-32601, format!("method not found: {other}"))),
    };

    Some(match result {
        Ok(res) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": res,
        }),
        Err((code, message)) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message },
        }),
    })
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("droska-mcp: {err}");
            process::exit(2);
        }
    };

    let registry = match ToolRegistry::with_builtin_tools_for_repo(&cfg.root, None) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("droska-mcp: failed to load registry: {}", err.message);
            process::exit(1);
        }
    };

    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {err}") }
                });
                if writeln!(stdout, "{resp}").is_err() || stdout.flush().is_err() {
                    break;
                }
                continue;
            }
        };
        if let Some(resp) = handle_jsonrpc(&registry, &cfg.root, cfg.role, &req)
            && (writeln!(stdout, "{resp}").is_err() || stdout.flush().is_err())
        {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_initialize_list_and_call_work() {
        let cwd = env::current_dir().unwrap();
        let registry = ToolRegistry::with_builtin_tools(None);

        let init = handle_jsonrpc(
            &registry,
            &cwd,
            Role::Human,
            &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
        )
        .unwrap();
        assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(init["result"]["serverInfo"]["name"], "droska-mcp");

        // Notification has no response
        assert!(
            handle_jsonrpc(
                &registry,
                &cwd,
                Role::Human,
                &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            )
            .is_none()
        );

        let list = handle_jsonrpc(
            &registry,
            &cwd,
            Role::Human,
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        )
        .unwrap();
        let names: Vec<&str> = list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert!(names.contains(&"read_file"));
        assert!(names.contains(&"rust__diagnostics"));
        assert!(names.contains(&"droska__search_transcripts"));
        assert!(names.contains(&"droska__list_wizard_examples"));
        assert!(names.contains(&"droska__get_wizard_example"));
        assert!(names.contains(&"git__log"));
        assert!(names.contains(&"git__diff"));
        assert!(names.contains(&"droska__mikado_list"));
        assert!(!names.contains(&"touch_file"), "uncallable wizard tools must not be advertised");

        let req_list = handle_jsonrpc(
            &registry,
            &cwd,
            Role::Requester,
            &json!({ "jsonrpc": "2.0", "id": 20, "method": "tools/list" }),
        )
        .unwrap();
        let req_names: Vec<&str> = req_list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert!(!req_names.contains(&"droska__mikado_create_goal"));
        assert!(req_names.contains(&"droska__ticket_open"));
        assert!(!req_names.contains(&"bash"));

        let ver_list = handle_jsonrpc(
            &registry,
            &cwd,
            Role::Verifier,
            &json!({ "jsonrpc": "2.0", "id": 21, "method": "tools/list" }),
        )
        .unwrap();
        let ver_names: Vec<&str> = ver_list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert!(!ver_names.contains(&"droska__ticket_open"));

        let bad_req = handle_jsonrpc(&registry, &cwd, Role::Human, &json!([1, 2, 3])).unwrap();
        assert_eq!(bad_req["error"]["code"], -32600);

        let call = handle_jsonrpc(
            &registry,
            &cwd,
            Role::Human,
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "list_dir",
                    "arguments": { "path": cwd.to_string_lossy(), "show_hidden": false }
                }
            }),
        )
        .unwrap();
        assert_eq!(call["result"]["isError"], false);
        assert!(!call["result"]["content"][0]["text"].as_str().unwrap().is_empty());
    }
}
