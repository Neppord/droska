use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use droska_protocol::{AppContext, Role, SimRequest, SimResponse, SimResult, ToolCatalog};
use droska_tools::ToolRegistry;
use serde::Deserialize;
use tower_http::services::{ServeDir, ServeFile};

#[derive(Clone)]
struct AppState {
    initial_dir: PathBuf,
    home_dir: Option<PathBuf>,
    registry: Arc<ToolRegistry>,
}

/// Builds the Axum router with built-in Rust tools serving the API and compiled WASM frontend.
pub fn router(dist_dir: PathBuf, initial_dir: PathBuf, home_dir: Option<PathBuf>) -> Router {
    router_with_registry(
        dist_dir,
        initial_dir,
        home_dir,
        Arc::new(ToolRegistry::with_builtin_tools(None)),
    )
}

/// Builds the Axum router using a custom Rust-or-Wizard [`ToolRegistry`].
pub fn router_with_registry(
    dist_dir: PathBuf,
    initial_dir: PathBuf,
    home_dir: Option<PathBuf>,
    registry: Arc<ToolRegistry>,
) -> Router {
    let state = AppState {
        initial_dir,
        home_dir,
        registry,
    };
    let static_files =
        ServeDir::new(&dist_dir).not_found_service(ServeFile::new(dist_dir.join("index.html")));

    Router::new()
        .route("/api/context", get(get_context))
        .route("/api/tools", get(list_tools))
        .route("/api/tools/invoke", post(invoke_tool))
        .route("/api/sim", post(handle_sim))
        .fallback_service(static_files)
        .with_state(state)
}

#[derive(Deserialize)]
struct ToolsQuery {
    role: Option<Role>,
}

async fn list_tools(
    State(state): State<AppState>,
    Query(query): Query<ToolsQuery>,
) -> Json<ToolCatalog> {
    let tools = match query.role {
        Some(role) => state.registry.descriptors_for_role(role),
        None => state.registry.descriptors(),
    };
    Json(ToolCatalog { tools })
}

async fn get_context(State(state): State<AppState>) -> Json<AppContext> {
    Json(AppContext {
        initial_dir: state.initial_dir.to_string_lossy().into_owned(),
        home_dir: state
            .home_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
    })
}

#[derive(Deserialize)]
struct RawToolCall {
    tool: String,
    #[serde(default)]
    args: serde_json::Value,
}

#[derive(Deserialize)]
struct RawToolRequest {
    role: Role,
    call: RawToolCall,
}

async fn invoke_tool(
    State(state): State<AppState>,
    Json(req): Json<RawToolRequest>,
) -> Json<serde_json::Value> {
    let role = req.role;
    let tool = req.call.tool;
    let args = req.call.args;
    let tool_name = tool.clone();
    let registry = Arc::clone(&state.registry);
    let outcome = tokio::task::spawn_blocking(move || registry.invoke_json(role, &tool, args))
        .await
        .expect("tool invocation task panicked");

    let result = match outcome {
        Ok(value) => serde_json::json!({
            "status": "ok",
            "output": {
                "tool": tool_name,
                "result": value,
            }
        }),
        Err(error) => serde_json::json!({
            "status": "err",
            "error": error,
        }),
    };

    Json(serde_json::json!({
        "role": role,
        "result": result,
    }))
}

async fn handle_sim(Json(req): Json<SimRequest>) -> Json<SimResponse> {
    let role = req.role;
    let action = req.action;
    let outcome =
        tokio::task::spawn_blocking(move || droska_tools::sim::dispatch(role, &action))
            .await
            .expect("SIM task panicked");

    let result = match outcome {
        Ok(output) => SimResult::Ok { output },
        Err(error) => SimResult::Err { error },
    };

    Json(SimResponse { role, result })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use droska_protocol::{
        Actor, BashArgs, GrepArgs, ListDirArgs, ReadFileArgs, Role, SimAction, SimGetArgs,
        SimKeepArgs, SimListArgs, SimMarkExecutedArgs, SimMarkRevertedArgs, SimOpenArgs,
        SimOutput, SimRequestRevertArgs, SimStatus, ToolBackendKind, ToolCall, ToolErrorCode,
        ToolOutput, ToolRequest, ToolResponse, ToolResult, ToolTag,
    };
    use droska_tools::{WizardExecutor, WizardToolRequest};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "droska-server-{prefix}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn new_git(prefix: &str) -> Self {
            let dir = Self::new(prefix);
            for git_args in [
                vec!["init", "-q"],
                vec!["config", "user.name", "Droska Server Test"],
                vec!["config", "user.email", "server-test@droska.local"],
                vec!["commit", "-q", "--allow-empty", "-m", "init"],
            ] {
                assert!(
                    std::process::Command::new("git")
                        .arg("-C")
                        .arg(&dir.path)
                        .args(git_args)
                        .status()
                        .unwrap()
                        .success()
                );
            }
            dir
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[tokio::test]
    async fn context_endpoint_returns_initial_and_home_dirs() {
        let dir = TempDir::new("ctx");
        let app = router(
            dir.path.join("dist"),
            dir.path.clone(),
            Some(PathBuf::from("/home/tester")),
        );

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/context")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let ctx: AppContext = serde_json::from_slice(&body).unwrap();
        assert_eq!(ctx.initial_dir, dir.path.to_string_lossy());
        assert_eq!(ctx.home_dir.as_deref(), Some("/home/tester"));
    }

    #[tokio::test]
    async fn invoke_endpoint_executes_list_dir_and_read_file() {
        let dir = TempDir::new("invoke");
        let file_path = dir.path.join("hello.rs");
        fs::write(&file_path, "fn hello() {}\n").unwrap();

        let app = router(dir.path.join("dist"), dir.path.clone(), None);

        let list_req = ToolRequest {
            role: Role::Human,
            call: ToolCall::ListDir(ListDirArgs {
                path: dir.path.to_string_lossy().into_owned(),
                show_hidden: false,
            }),
        };
        let list_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&list_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let list_bytes = list_resp.into_body().collect().await.unwrap().to_bytes();
        let list_parsed: ToolResponse = serde_json::from_slice(&list_bytes).unwrap();
        assert_eq!(list_parsed.role, Role::Human);
        match list_parsed.result {
            ToolResult::Ok {
                output: ToolOutput::ListDir(out),
            } => {
                assert_eq!(out.entries.len(), 1);
                assert_eq!(out.entries[0].name, "hello.rs");
            }
            other => panic!("unexpected list_dir response: {other:?}"),
        }

        let read_req = ToolRequest {
            role: Role::Human,
            call: ToolCall::ReadFile(ReadFileArgs {
                path: file_path.to_string_lossy().into_owned(),
                start_line: None,
                end_line: None,
            }),
        };
        let read_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&read_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(read_resp.status(), StatusCode::OK);
        let read_bytes = read_resp.into_body().collect().await.unwrap().to_bytes();
        let read_parsed: ToolResponse = serde_json::from_slice(&read_bytes).unwrap();
        match read_parsed.result {
            ToolResult::Ok {
                output: ToolOutput::ReadFile(out),
            } => {
                assert_eq!(out.content, "fn hello() {}");
                assert_eq!(out.start_line, 1);
                assert_eq!(out.end_line, 1);
            }
            other => panic!("unexpected read_file response: {other:?}"),
        }

        let missing_req = ToolRequest {
            role: Role::Human,
            call: ToolCall::ReadFile(ReadFileArgs {
                path: dir.path.join("missing.rs").to_string_lossy().into_owned(),
                start_line: None,
                end_line: None,
            }),
        };
        let missing_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&missing_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_resp.status(), StatusCode::OK);
        let missing_bytes = missing_resp.into_body().collect().await.unwrap().to_bytes();
        let missing_parsed: ToolResponse = serde_json::from_slice(&missing_bytes).unwrap();
        match missing_parsed.result {
            ToolResult::Err { error } => assert_eq!(error.code, ToolErrorCode::NotFound),
            other => panic!("unexpected missing response: {other:?}"),
        }

        let denied_bash = post_invoke(
            &app,
            &ToolRequest {
                role: Role::Requester,
                call: ToolCall::Bash(BashArgs {
                    command: "echo forbidden".to_owned(),
                    cwd: dir.path.to_string_lossy().into_owned(),
                    timeout_ms: 5000,
                }),
            },
        )
        .await;
        match denied_bash.result {
            ToolResult::Err { error } => assert_eq!(error.code, ToolErrorCode::PermissionDenied),
            other => panic!("expected PermissionDenied for requester bash: {other:?}"),
        }
    }

    async fn post_invoke(app: &Router, req: &ToolRequest) -> ToolResponse {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn post_sim(app: &Router, req: &SimRequest) -> SimResponse {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sim")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn sim_endpoint_supports_lifecycle_and_role_gating() {
        let dir = TempDir::new_git("sim");
        let root = dir.path.to_string_lossy().into_owned();
        let app = router(dir.path.join("dist"), dir.path.clone(), None);

        // Dirty worktree blocks opening a SIM ticket with Conflict and leaves .sim/ uncreated
        let stray = dir.path.join("uncommitted.txt");
        fs::write(&stray, "dirty\n").unwrap();
        let dirty_open = post_sim(
            &app,
            &SimRequest {
                role: Role::Human,
                action: SimAction::Open(SimOpenArgs {
                    root: root.clone(),
                    subject: "Dirty open rejected".to_owned(),
                    rationale: "Should refuse when worktree is dirty.".to_owned(),
                    tool_call: None,
                    predicted_outcome: "Conflict".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        match dirty_open.result {
            SimResult::Err { error } => assert_eq!(error.code, ToolErrorCode::Conflict),
            other => panic!("expected Conflict for dirty sim open: {other:?}"),
        }
        assert!(!dir.path.join(".sim").exists());
        fs::remove_file(&stray).unwrap();

        // WootWizard cannot open a SIM ticket
        let denied_open = post_sim(
            &app,
            &SimRequest {
                role: Role::WootWizard,
                action: SimAction::Open(SimOpenArgs {
                    root: root.clone(),
                    subject: "Denied open".to_owned(),
                    rationale: "WootWizard must not open tickets.".to_owned(),
                    tool_call: None,
                    predicted_outcome: "Denied".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        match denied_open.result {
            SimResult::Err { error } => assert_eq!(error.code, ToolErrorCode::PermissionDenied),
            other => panic!("expected PermissionDenied for WootWizard open: {other:?}"),
        }

        // Path A: open -> conflict on premature keep -> mark_executed -> keep -> conflict on duplicate keep
        let open_parsed = post_sim(
            &app,
            &SimRequest {
                role: Role::Human,
                action: SimAction::Open(SimOpenArgs {
                    root: root.clone(),
                    subject: "Add validation check".to_owned(),
                    rationale: "Ensure invalid paths are rejected before opening files.".to_owned(),
                    tool_call: None,
                    predicted_outcome: "Invalid paths rejected".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        let ticket_id = match open_parsed.result {
            SimResult::Ok {
                output: SimOutput::Open(ticket),
            } => {
                assert_eq!(ticket.status, SimStatus::Open);
                assert_eq!(ticket.actor, Actor::Human);
                ticket.id
            }
            other => panic!("unexpected sim open response: {other:?}"),
        };

        let list_parsed = post_sim(
            &app,
            &SimRequest {
                role: Role::Human,
                action: SimAction::List(SimListArgs {
                    root: root.clone(),
                    status: None,
                    subject: None,
                    actor: None,
                    query: None,
                }),
            },
        )
        .await;
        match list_parsed.result {
            SimResult::Ok {
                output: SimOutput::List(out),
            } => {
                assert_eq!(out.total_tickets, 1);
                assert_eq!(out.tickets[0].id, ticket_id);
            }
            other => panic!("unexpected sim list response: {other:?}"),
        }

        let get_parsed = post_sim(
            &app,
            &SimRequest {
                role: Role::Human,
                action: SimAction::Get(SimGetArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                }),
            },
        )
        .await;
        match get_parsed.result {
            SimResult::Ok {
                output: SimOutput::Get(ticket),
            } => assert_eq!(ticket.id, ticket_id),
            other => panic!("unexpected sim get response: {other:?}"),
        }

        let premature_keep = post_sim(
            &app,
            &SimRequest {
                role: Role::Verifier,
                action: SimAction::Keep(SimKeepArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                    observed_outcome: "Cannot keep before executed".to_owned(),
                }),
            },
        )
        .await;
        match premature_keep.result {
            SimResult::Err { error } => assert_eq!(error.code, ToolErrorCode::Conflict),
            other => panic!("expected Conflict on premature keep: {other:?}"),
        }

        // Verifier cannot mark_executed
        let denied_exec = post_sim(
            &app,
            &SimRequest {
                role: Role::Verifier,
                action: SimAction::MarkExecuted(SimMarkExecutedArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                    execution_summary: "Disallowed".to_owned(),
                }),
            },
        )
        .await;
        match denied_exec.result {
            SimResult::Err { error } => assert_eq!(error.code, ToolErrorCode::PermissionDenied),
            other => panic!("expected PermissionDenied for Verifier mark_executed: {other:?}"),
        }

        let exec_parsed = post_sim(
            &app,
            &SimRequest {
                role: Role::WootWizard,
                action: SimAction::MarkExecuted(SimMarkExecutedArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                    execution_summary: "Implemented guard".to_owned(),
                }),
            },
        )
        .await;
        match exec_parsed.result {
            SimResult::Ok {
                output: SimOutput::MarkExecuted(ticket),
            } => {
                assert_eq!(ticket.status, SimStatus::AwaitingVerification);
                assert_eq!(ticket.executed_by, Some(Actor::Agent));
            }
            other => panic!("unexpected sim mark_executed response: {other:?}"),
        }

        // Requester cannot verify/keep
        let denied_keep = post_sim(
            &app,
            &SimRequest {
                role: Role::Requester,
                action: SimAction::Keep(SimKeepArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                    observed_outcome: "Disallowed".to_owned(),
                }),
            },
        )
        .await;
        match denied_keep.result {
            SimResult::Err { error } => assert_eq!(error.code, ToolErrorCode::PermissionDenied),
            other => panic!("expected PermissionDenied for Requester keep: {other:?}"),
        }

        let keep_req = SimRequest {
            role: Role::Verifier,
            action: SimAction::Keep(SimKeepArgs {
                root: root.clone(),
                id: ticket_id,
                observed_outcome: "Tests pass".to_owned(),
            }),
        };
        let keep_parsed = post_sim(&app, &keep_req).await;
        match keep_parsed.result {
            SimResult::Ok {
                output: SimOutput::Keep(ticket),
            } => {
                assert_eq!(ticket.status, SimStatus::Kept);
                assert_eq!(ticket.verified_by, Some(Actor::Agent));
            }
            other => panic!("unexpected sim keep response: {other:?}"),
        }

        let conflict_parsed = post_sim(&app, &keep_req).await;
        match conflict_parsed.result {
            SimResult::Err { error } => assert_eq!(error.code, ToolErrorCode::Conflict),
            other => panic!("expected Conflict on second keep: {other:?}"),
        }

        // Path B: open -> mark_executed -> request_revert -> mark_reverted
        let open2_parsed = post_sim(
            &app,
            &SimRequest {
                role: Role::Requester,
                action: SimAction::Open(SimOpenArgs {
                    root: root.clone(),
                    subject: "Try risky change".to_owned(),
                    rationale: "Probe revert path behavior.".to_owned(),
                    tool_call: None,
                    predicted_outcome: "Passes".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        let ticket2_id = match open2_parsed.result {
            SimResult::Ok {
                output: SimOutput::Open(ticket),
            } => ticket.id,
            other => panic!("unexpected second sim open response: {other:?}"),
        };

        post_sim(
            &app,
            &SimRequest {
                role: Role::WootWizard,
                action: SimAction::MarkExecuted(SimMarkExecutedArgs {
                    root: root.clone(),
                    id: ticket2_id.clone(),
                    execution_summary: "Applied risky change".to_owned(),
                }),
            },
        )
        .await;

        let blank_hyp_parsed = post_sim(
            &app,
            &SimRequest {
                role: Role::Verifier,
                action: SimAction::RequestRevert(SimRequestRevertArgs {
                    root: root.clone(),
                    id: ticket2_id.clone(),
                    observed_outcome: "Broke test".to_owned(),
                    failure_hypothesis: "   ".to_owned(),
                }),
            },
        )
        .await;
        match blank_hyp_parsed.result {
            SimResult::Err { error } => assert_eq!(error.code, ToolErrorCode::InvalidInput),
            other => panic!("expected InvalidInput for blank failure_hypothesis: {other:?}"),
        }

        let req_revert_parsed = post_sim(
            &app,
            &SimRequest {
                role: Role::Verifier,
                action: SimAction::RequestRevert(SimRequestRevertArgs {
                    root: root.clone(),
                    id: ticket2_id.clone(),
                    observed_outcome: "Broke test".to_owned(),
                    failure_hypothesis: "Assumed invariant did not hold".to_owned(),
                }),
            },
        )
        .await;
        match req_revert_parsed.result {
            SimResult::Ok {
                output: SimOutput::RequestRevert(ticket),
            } => {
                assert_eq!(ticket.status, SimStatus::RevertRequested);
                assert_eq!(
                    ticket.failure_hypothesis.as_deref(),
                    Some("Assumed invariant did not hold")
                );
            }
            other => panic!("unexpected sim request_revert response: {other:?}"),
        }

        let reverted_parsed = post_sim(
            &app,
            &SimRequest {
                role: Role::WootWizard,
                action: SimAction::MarkReverted(SimMarkRevertedArgs {
                    root,
                    id: ticket2_id,
                    revert_summary: "Restored previous code".to_owned(),
                }),
            },
        )
        .await;
        match reverted_parsed.result {
            SimResult::Ok {
                output: SimOutput::MarkReverted(ticket),
            } => {
                assert_eq!(ticket.status, SimStatus::Reverted);
                assert_eq!(
                    ticket.revert_summary.as_deref(),
                    Some("Restored previous code")
                );
            }
            other => panic!("unexpected sim mark_reverted response: {other:?}"),
        }
    }

    #[tokio::test]
    async fn serves_static_fallback_and_sim_over_tcp() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::{TcpListener, TcpStream};

        let dir = TempDir::new_git("tcp");
        let dist_dir = TempDir::new("tcp-dist");
        fs::write(
            dist_dir.path.join("index.html"),
            "<!doctype html><title>droska</title>",
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router(dist_dir.path.clone(), dir.path.clone(), None);
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut raw_html = String::new();
        stream.read_to_string(&mut raw_html).await.unwrap();
        assert!(raw_html.starts_with("HTTP/1.1 200 OK"));
        assert!(raw_html.contains("<title>droska</title>"));

        let open_body = serde_json::to_string(&SimRequest {
            role: Role::Human,
            action: SimAction::Open(SimOpenArgs {
                root: dir.path.to_string_lossy().into_owned(),
                subject: "Verify TCP route".to_owned(),
                rationale: "Check end-to-end TCP SIM ticket creation.".to_owned(),
                tool_call: None,
                predicted_outcome: "Creates .sim file".to_owned(),
                parents: None,
                model: None,
            }),
        })
        .unwrap();
        let http_req = format!(
            "POST /api/sim HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            open_body.len(),
            open_body
        );
        let mut api_stream = TcpStream::connect(addr).await.unwrap();
        api_stream.write_all(http_req.as_bytes()).await.unwrap();
        let mut raw_api = String::new();
        api_stream.read_to_string(&mut raw_api).await.unwrap();
        assert!(raw_api.starts_with("HTTP/1.1 200 OK"));
        let (_, json_body) = raw_api.split_once("\r\n\r\n").unwrap();
        let resp: SimResponse = serde_json::from_str(json_body).unwrap();
        match resp.result {
            SimResult::Ok {
                output: SimOutput::Open(ticket),
            } => {
                assert!(PathBuf::from(&ticket.file_path).is_file());
            }
            other => panic!("unexpected TCP sim open response: {other:?}"),
        }

        server.abort();
    }

    #[tokio::test]
    async fn tools_catalog_and_grep_over_http() {
        let dir = TempDir::new("grep-http");
        let sub = dir.path.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(dir.path.join("top.rs"), "fn needle_top() {}\n").unwrap();
        fs::write(sub.join("deep.rs"), "fn needle_deep() {}\n").unwrap();

        let app = router(dir.path.join("dist"), dir.path.clone(), None);

        let all_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/tools")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(all_resp.status(), StatusCode::OK);
        let all_bytes = all_resp.into_body().collect().await.unwrap().to_bytes();
        let all_catalog: ToolCatalog = serde_json::from_slice(&all_bytes).unwrap();
        let all_names: Vec<String> = all_catalog.tools.iter().map(|t| t.name.clone()).collect();
        assert_eq!(
            all_names,
            vec![
                "bash".to_owned(),
                "delete_lines".to_owned(),
                "grep".to_owned(),
                "list_dir".to_owned(),
                "read_file".to_owned(),
                "recursive_grep".to_owned(),
                "touch_file".to_owned(),
            ]
        );
        assert!(!all_names.iter().any(|name| name.starts_with("sim_")));

        let grep_desc = all_catalog.tools.iter().find(|t| t.name == "grep").unwrap();
        assert_eq!(grep_desc.backend, ToolBackendKind::Rust);
        assert_eq!(grep_desc.tags, vec![ToolTag::Read]);
        assert!(grep_desc.is_read_only());
        assert!(!grep_desc.requires_sim_ticket);
        let rec_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "recursive_grep")
            .unwrap();
        assert_eq!(rec_desc.backend, ToolBackendKind::Rust);
        assert_eq!(rec_desc.tags, vec![ToolTag::Read]);
        assert!(!rec_desc.requires_sim_ticket);

        let touch_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "touch_file")
            .unwrap();
        assert_eq!(touch_desc.backend, ToolBackendKind::Wizard);
        assert_eq!(touch_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert_eq!(touch_desc.allowed_tools, vec!["bash"]);
        assert!(touch_desc.requires_sim_ticket);

        let del_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "delete_lines")
            .unwrap();
        assert_eq!(del_desc.backend, ToolBackendKind::Wizard);
        assert_eq!(del_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert_eq!(del_desc.allowed_tools, vec!["bash"]);
        assert!(del_desc.requires_sim_ticket);

        assert!(all_catalog.tools.iter().any(|t| t.name == "bash"));

        let req_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/tools?role=requester")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(req_resp.status(), StatusCode::OK);
        let req_bytes = req_resp.into_body().collect().await.unwrap().to_bytes();
        let req_catalog: ToolCatalog = serde_json::from_slice(&req_bytes).unwrap();
        let req_names: Vec<String> = req_catalog.tools.iter().map(|t| t.name.clone()).collect();
        assert_eq!(
            req_names,
            vec![
                "grep".to_owned(),
                "list_dir".to_owned(),
                "read_file".to_owned(),
                "recursive_grep".to_owned(),
            ]
        );

        let ver_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/tools?role=verifier")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ver_resp.status(), StatusCode::OK);
        let ver_bytes = ver_resp.into_body().collect().await.unwrap().to_bytes();
        let ver_catalog: ToolCatalog = serde_json::from_slice(&ver_bytes).unwrap();
        let ver_names: Vec<String> = ver_catalog.tools.iter().map(|t| t.name.clone()).collect();
        assert_eq!(
            ver_names,
            vec![
                "bash".to_owned(),
                "grep".to_owned(),
                "list_dir".to_owned(),
                "read_file".to_owned(),
                "recursive_grep".to_owned(),
            ]
        );

        let woot_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/tools?role=woot_wizard")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(woot_resp.status(), StatusCode::OK);
        let woot_bytes = woot_resp.into_body().collect().await.unwrap().to_bytes();
        let woot_catalog: ToolCatalog = serde_json::from_slice(&woot_bytes).unwrap();
        let woot_names: Vec<String> = woot_catalog.tools.iter().map(|t| t.name.clone()).collect();
        assert_eq!(
            woot_names,
            vec![
                "bash".to_owned(),
                "delete_lines".to_owned(),
                "touch_file".to_owned(),
            ]
        );

        let sim_tool_req = serde_json::json!({
            "role": "human",
            "call": { "tool": "sim_open", "args": {} }
        });
        let sim_tool_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&sim_tool_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sim_tool_resp.status(), StatusCode::OK);
        let sim_tool_val: serde_json::Value = serde_json::from_slice(
            &sim_tool_resp
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes(),
        )
        .unwrap();
        assert_eq!(sim_tool_val["result"]["status"], "err");
        assert_eq!(sim_tool_val["result"]["error"]["code"], "not_found");

        let dir_str = dir.path.to_string_lossy().into_owned();
        let flat = post_invoke(
            &app,
            &ToolRequest {
                role: Role::Requester,
                call: ToolCall::Grep(GrepArgs {
                    pattern: "needle_".to_owned(),
                    path: dir_str.clone(),
                    case_insensitive: false,
                    fixed_strings: true,
                    show_hidden: false,
                    max_matches: None,
                }),
            },
        )
        .await;
        match flat.result {
            ToolResult::Ok {
                output: ToolOutput::Grep(out),
            } => assert_eq!(out.matches.len(), 1),
            other => panic!("expected Grep output, got {other:?}"),
        }

        let rec = post_invoke(
            &app,
            &ToolRequest {
                role: Role::Requester,
                call: ToolCall::RecursiveGrep(GrepArgs {
                    pattern: "needle_".to_owned(),
                    path: dir_str.clone(),
                    case_insensitive: false,
                    fixed_strings: true,
                    show_hidden: false,
                    max_matches: None,
                }),
            },
        )
        .await;
        match rec.result {
            ToolResult::Ok {
                output: ToolOutput::RecursiveGrep(out),
            } => assert_eq!(out.matches.len(), 2),
            other => panic!("expected RecursiveGrep output, got {other:?}"),
        }

        let denied = post_invoke(
            &app,
            &ToolRequest {
                role: Role::WootWizard,
                call: ToolCall::Grep(GrepArgs {
                    pattern: "needle_".to_owned(),
                    path: dir_str,
                    case_insensitive: false,
                    fixed_strings: true,
                    show_hidden: false,
                    max_matches: None,
                }),
            },
        )
        .await;
        match denied.result {
            ToolResult::Err { error } => assert_eq!(error.code, ToolErrorCode::PermissionDenied),
            other => panic!("expected PermissionDenied for WootWizard grep, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn custom_wizard_tools_in_registry_are_listed_and_write_gated_over_http() {
        struct EchoWizard;
        impl WizardExecutor for EchoWizard {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, droska_protocol::ToolError> {
                Ok(serde_json::json!({
                    "wizard_tool": req.descriptor.name,
                    "role": req.role,
                    "args": req.args,
                }))
            }
        }

        let dir = TempDir::new("wiz-http");
        let mut reg = ToolRegistry::with_builtin_tools(Some(Arc::new(EchoWizard)));
        reg.register_wizard(
            "wiz_read",
            "Read-only wizard inspection",
            serde_json::json!({"type": "object"}),
            vec!["grep".to_owned()],
            "Inspect only",
        )
        .unwrap();
        reg.register_wizard(
            "wiz_edit",
            "Write-mode wizard edit",
            serde_json::json!({"type": "object"}),
            vec!["bash".to_owned()],
            "Edit workspace",
        )
        .unwrap();

        let app = router_with_registry(dir.path.join("dist"), dir.path.clone(), None, Arc::new(reg));

        let cat_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/tools")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let cat_bytes = cat_resp.into_body().collect().await.unwrap().to_bytes();
        let catalog: ToolCatalog = serde_json::from_slice(&cat_bytes).unwrap();
        let wiz_read = catalog.tools.iter().find(|t| t.name == "wiz_read").unwrap();
        assert_eq!(wiz_read.backend, ToolBackendKind::Wizard);
        assert_eq!(wiz_read.tags, vec![ToolTag::Read]);
        assert!(!wiz_read.requires_sim_ticket);
        let wiz_edit = catalog.tools.iter().find(|t| t.name == "wiz_edit").unwrap();
        assert_eq!(wiz_edit.backend, ToolBackendKind::Wizard);
        assert_eq!(wiz_edit.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(wiz_edit.requires_sim_ticket);

        // Role::Requester can invoke custom read-only wizard tool
        let ok_body = serde_json::json!({
            "role": "requester",
            "call": { "tool": "wiz_read", "args": { "target": "README.md" } }
        });
        let ok_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&ok_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let ok_val: serde_json::Value = serde_json::from_slice(
            &ok_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        assert_eq!(ok_val["result"]["status"], "ok");
        assert_eq!(ok_val["result"]["output"]["tool"], "wiz_read");
        assert_eq!(ok_val["result"]["output"]["result"]["wizard_tool"], "wiz_read");

        // Role::Requester is blocked from invoking custom write wizard tool
        let deny_body = serde_json::json!({
            "role": "requester",
            "call": { "tool": "wiz_edit", "args": {} }
        });
        let deny_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&deny_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let deny_val: serde_json::Value = serde_json::from_slice(
            &deny_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        assert_eq!(deny_val["result"]["status"], "err");
        assert_eq!(deny_val["result"]["error"]["code"], "permission_denied");
    }
}
