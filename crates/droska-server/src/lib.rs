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
    let outcome = tokio::task::spawn_blocking(move || droska_tools::invoke(&call))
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
    use droska_protocol::{Actor, ListDirArgs, ReadFileArgs, ToolCall, ToolErrorCode, ToolOutput};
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
}
