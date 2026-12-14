use std::path::PathBuf;

use axum::extract::State;
use axum::routing::{get, post};
use axum::{Json, Router};
use droska_protocol::{AppContext, ToolRequest, ToolResponse, ToolResult};
use tower_http::services::{ServeDir, ServeFile};

#[derive(Clone)]
struct AppState {
    initial_dir: PathBuf,
    home_dir: Option<PathBuf>,
}

/// Builds the Axum router serving the tool API and compiled WASM frontend.
pub fn router(dist_dir: PathBuf, initial_dir: PathBuf, home_dir: Option<PathBuf>) -> Router {
    let state = AppState {
        initial_dir,
        home_dir,
    };
    let static_files =
        ServeDir::new(&dist_dir).not_found_service(ServeFile::new(dist_dir.join("index.html")));

    Router::new()
        .route("/api/context", get(get_context))
        .route("/api/tools/invoke", post(invoke_tool))
        .fallback_service(static_files)
        .with_state(state)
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

async fn invoke_tool(Json(req): Json<ToolRequest>) -> Json<ToolResponse> {
    let actor = req.actor;
    let call = req.call;
    let outcome = tokio::task::spawn_blocking(move || droska_tools::invoke(actor, &call))
        .await
        .expect("tool invocation task panicked");

    let result = match outcome {
        Ok(output) => ToolResult::Ok { output },
        Err(error) => ToolResult::Err { error },
    };

    Json(ToolResponse { actor, result })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use droska_protocol::{
        Actor, ListDirArgs, ReadFileArgs, SimCloseArgs, SimGetArgs, SimListArgs, SimOpenArgs,
        SimStatus, SimVerdict, ToolCall, ToolErrorCode, ToolOutput,
    };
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
            actor: Actor::Human,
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
        assert_eq!(list_parsed.actor, Actor::Human);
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
            actor: Actor::Human,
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
            actor: Actor::Human,
            call: ToolCall::ReadFile(ReadFileArgs {
                path: dir.path.join("missing.rs").to_string_lossy().into_owned(),
                start_line: None,
                end_line: None,
            }),
        };
        let missing_resp = app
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
    }

    #[tokio::test]
    async fn invoke_endpoint_supports_sim_lifecycle() {
        let dir = TempDir::new("sim");
        let root = dir.path.to_string_lossy().into_owned();
        let app = router(dir.path.join("dist"), dir.path.clone(), None);

        let open_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimOpen(SimOpenArgs {
                root: root.clone(),
                root_cause: "missing_guard".to_owned(),
                planned_edit: "Add validation check".to_owned(),
                predicted_outcome: "Invalid paths rejected".to_owned(),
                parents: None,
                model: None,
            }),
        };
        let open_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&open_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(open_resp.status(), StatusCode::OK);
        let open_bytes = open_resp.into_body().collect().await.unwrap().to_bytes();
        let open_parsed: ToolResponse = serde_json::from_slice(&open_bytes).unwrap();
        let ticket_id = match open_parsed.result {
            ToolResult::Ok {
                output: ToolOutput::SimOpen(ticket),
            } => {
                assert_eq!(ticket.status, SimStatus::Open);
                assert_eq!(ticket.actor, Actor::Human);
                ticket.id
            }
            other => panic!("unexpected sim_open response: {other:?}"),
        };

        let list_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimList(SimListArgs {
                root: root.clone(),
                status: None,
                root_cause: None,
                actor: None,
                query: None,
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
        let list_bytes = list_resp.into_body().collect().await.unwrap().to_bytes();
        let list_parsed: ToolResponse = serde_json::from_slice(&list_bytes).unwrap();
        match list_parsed.result {
            ToolResult::Ok {
                output: ToolOutput::SimList(out),
            } => {
                assert_eq!(out.total_tickets, 1);
                assert_eq!(out.tickets[0].id, ticket_id);
            }
            other => panic!("unexpected sim_list response: {other:?}"),
        }

        let get_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimGet(SimGetArgs {
                root: root.clone(),
                id: ticket_id.clone(),
            }),
        };
        let get_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&get_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let get_bytes = get_resp.into_body().collect().await.unwrap().to_bytes();
        let get_parsed: ToolResponse = serde_json::from_slice(&get_bytes).unwrap();
        match get_parsed.result {
            ToolResult::Ok {
                output: ToolOutput::SimGet(ticket),
            } => assert_eq!(ticket.id, ticket_id),
            other => panic!("unexpected sim_get response: {other:?}"),
        }

        let close_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimClose(SimCloseArgs {
                root: root.clone(),
                id: ticket_id,
                verdict: SimVerdict::Kept,
                observed_outcome: "Tests pass".to_owned(),
                failure_hypothesis: None,
            }),
        };
        let close_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&close_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let close_bytes = close_resp.into_body().collect().await.unwrap().to_bytes();
        let close_parsed: ToolResponse = serde_json::from_slice(&close_bytes).unwrap();
        match close_parsed.result {
            ToolResult::Ok {
                output: ToolOutput::SimClose(ticket),
            } => assert_eq!(ticket.status, SimStatus::Kept),
            other => panic!("unexpected sim_close response: {other:?}"),
        }

        let conflict_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&close_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let conflict_bytes = conflict_resp.into_body().collect().await.unwrap().to_bytes();
        let conflict_parsed: ToolResponse = serde_json::from_slice(&conflict_bytes).unwrap();
        match conflict_parsed.result {
            ToolResult::Err { error } => assert_eq!(error.code, ToolErrorCode::Conflict),
            other => panic!("unexpected second sim_close response: {other:?}"),
        }

        let open2_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimOpen(SimOpenArgs {
                root: root.clone(),
                root_cause: "reverted_probe".to_owned(),
                planned_edit: "Try risky change".to_owned(),
                predicted_outcome: "Passes".to_owned(),
                parents: None,
                model: None,
            }),
        };
        let open2_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&open2_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let open2_bytes = open2_resp.into_body().collect().await.unwrap().to_bytes();
        let open2_parsed: ToolResponse = serde_json::from_slice(&open2_bytes).unwrap();
        let ticket2_id = match open2_parsed.result {
            ToolResult::Ok {
                output: ToolOutput::SimOpen(ticket),
            } => ticket.id,
            other => panic!("unexpected second sim_open response: {other:?}"),
        };

        let missing_hyp_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimClose(SimCloseArgs {
                root: root.clone(),
                id: ticket2_id.clone(),
                verdict: SimVerdict::Reverted,
                observed_outcome: "Broke test".to_owned(),
                failure_hypothesis: None,
            }),
        };
        let missing_hyp_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&missing_hyp_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let missing_hyp_bytes = missing_hyp_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let missing_hyp_parsed: ToolResponse = serde_json::from_slice(&missing_hyp_bytes).unwrap();
        match missing_hyp_parsed.result {
            ToolResult::Err { error } => assert_eq!(error.code, ToolErrorCode::InvalidInput),
            other => panic!("expected InvalidInput for missing failure_hypothesis: {other:?}"),
        }

        let revert_req = ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimClose(SimCloseArgs {
                root,
                id: ticket2_id,
                verdict: SimVerdict::Reverted,
                observed_outcome: "Broke test".to_owned(),
                failure_hypothesis: Some("Assumed invariant did not hold".to_owned()),
            }),
        };
        let revert_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&revert_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let revert_bytes = revert_resp.into_body().collect().await.unwrap().to_bytes();
        let revert_parsed: ToolResponse = serde_json::from_slice(&revert_bytes).unwrap();
        match revert_parsed.result {
            ToolResult::Ok {
                output: ToolOutput::SimClose(ticket),
            } => {
                assert_eq!(ticket.status, SimStatus::Reverted);
                assert_eq!(
                    ticket.failure_hypothesis.as_deref(),
                    Some("Assumed invariant did not hold")
                );
            }
            other => panic!("unexpected reverted sim_close response: {other:?}"),
        }
    }

    #[tokio::test]
    async fn serves_static_fallback_and_sim_over_tcp() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::{TcpListener, TcpStream};

        let dir = TempDir::new("tcp");
        let dist = dir.path.join("dist");
        fs::create_dir_all(&dist).unwrap();
        fs::write(dist.join("index.html"), "<!doctype html><title>droska</title>").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router(dist, dir.path.clone(), None);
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

        let open_body = serde_json::to_string(&ToolRequest {
            actor: Actor::Human,
            call: ToolCall::SimOpen(SimOpenArgs {
                root: dir.path.to_string_lossy().into_owned(),
                root_cause: "tcp_check".to_owned(),
                planned_edit: "Verify TCP route".to_owned(),
                predicted_outcome: "Creates .sim file".to_owned(),
                parents: None,
                model: None,
            }),
        })
        .unwrap();
        let http_req = format!(
            "POST /api/tools/invoke HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            open_body.len(),
            open_body
        );
        let mut api_stream = TcpStream::connect(addr).await.unwrap();
        api_stream.write_all(http_req.as_bytes()).await.unwrap();
        let mut raw_api = String::new();
        api_stream.read_to_string(&mut raw_api).await.unwrap();
        assert!(raw_api.starts_with("HTTP/1.1 200 OK"));
        let (_, json_body) = raw_api.split_once("\r\n\r\n").unwrap();
        let resp: ToolResponse = serde_json::from_str(json_body).unwrap();
        match resp.result {
            ToolResult::Ok {
                output: ToolOutput::SimOpen(ticket),
            } => {
                assert!(PathBuf::from(&ticket.file_path).is_file());
            }
            other => panic!("unexpected TCP sim_open response: {other:?}"),
        }

        server.abort();
    }
}
