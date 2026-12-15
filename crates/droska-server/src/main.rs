use std::path::PathBuf;
use std::sync::Arc;

use droska_agent::requester::Qwen4RequesterRunner;
use droska_agent::review::Qwen4ReviewRunner;
use droska_agent::shared_model::SharedQwen4;
use droska_agent::woot::Qwen4WizardExecutor;
use droska_infer::tokenizer::ReasoningEffort;
use droska_tools::ToolRegistry;
use tokio::net::TcpListener;

const BIND_ADDR: &str = "127.0.0.1:3000";

#[tokio::main]
async fn main() {
    let dist_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../droska-web/dist");
    let initial_dir = std::env::current_dir().expect("failed to get current directory");
    let home_dir = std::env::var("HOME").ok().map(PathBuf::from);

    let shared_model = Arc::new(SharedQwen4::new(None));
    let wizard = Arc::new(Qwen4WizardExecutor::with_shared_model(
        initial_dir.clone(),
        Arc::clone(&shared_model),
        ReasoningEffort::Low,
        512,
        0.0,
    ));
    let reviewer = Arc::new(Qwen4ReviewRunner::new(
        Arc::clone(&shared_model),
        ReasoningEffort::Low,
        512,
        0.0,
    ));
    let registry = Arc::new(ToolRegistry::with_builtin_tools(Some(wizard)));
    let requester = Arc::new(Qwen4RequesterRunner::new(
        shared_model,
        Arc::clone(&registry),
        ReasoningEffort::Low,
        512,
        0.0,
    ));
    let (app, loop_handle) = droska_server::router_with_event_loop(
        dist_dir,
        initial_dir,
        home_dir,
        registry,
        Some(reviewer),
        Some(requester),
    );
    let listener = TcpListener::bind(BIND_ADDR)
        .await
        .expect("failed to bind TCP listener");

    println!("droska listening on http://{BIND_ADDR}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("HTTP server error");
    loop_handle.abort();
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
