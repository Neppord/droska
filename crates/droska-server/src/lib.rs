pub mod eval;
pub mod event_loop;
pub mod graph;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use droska_agent::backend::{
    AgentRequesterRunner, AgentVerifierRunner, AgentWizardExecutor, BackendProvider,
};
use droska_agent::openai::{OpenAiClient, OpenAiConfig};
use droska_agent::requester::MikadoRequester;
use droska_agent::verifier::TicketVerifier;
use droska_agent::shared_model::SharedQwen4;
use droska_infer::tokenizer::ReasoningEffort;
use droska_protocol::{
    AppContext, ChatJobState, ChatJobStatus, ChatRequest, ChatToolTrace, MikadoAction,
    MikadoExecutionStatus, MikadoOutput, MikadoRequest, MikadoResponse, MikadoResult, Role,
    TicketAction, TicketExecutionStatus, TicketOutput, TicketRequest, TicketResponse, TicketResult,
    ToolCatalog,
};
use droska_tools::ToolRegistry;
use serde::Deserialize;
use tower_http::services::{ServeDir, ServeFile};

use crate::event_loop::DroskaEventLoop;

const CHAT_PREVIEW_MAX_BYTES: usize = 6000;
static NEXT_CHAT_JOB_ID: AtomicU64 = AtomicU64::new(1);

struct ChatJob {
    started_at: Instant,
    cancelled: AtomicBool,
    status: Mutex<ChatJobStatus>,
}

impl ChatJob {
    fn snapshot(&self) -> ChatJobStatus {
        let mut status = self.status.lock().expect("chat job lock poisoned").clone();
        status.elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        status
    }
}

type ChatJobStore = Arc<Mutex<HashMap<String, Arc<ChatJob>>>>;

#[derive(Clone)]
struct AppState {
    initial_dir: PathBuf,
    home_dir: Option<PathBuf>,
    registry: Arc<ToolRegistry>,
    event_loop: Arc<DroskaEventLoop>,
    chat_provider: Option<BackendProvider>,
    chat_jobs: ChatJobStore,
}

/// Shared tool registry, verifier, requester, and backend provider runtime.
pub struct AgentRuntime {
    pub registry: Arc<ToolRegistry>,
    pub verifier: Arc<dyn TicketVerifier>,
    pub requester: Arc<dyn MikadoRequester>,
    pub provider: BackendProvider,
}

fn load_repo_wizards(registry: &ToolRegistry, root: &std::path::Path) {
    if let Err(err) = registry.reload_wizards(root) {
        eprintln!(
            "[droska] failed loading .wizards from {}: {}",
            root.display(),
            err.message
        );
    }
    if let Err(err) = registry.reload_repo_config(root) {
        eprintln!(
            "[droska] failed loading .droska.yml from {}: {}",
            root.display(),
            err.message
        );
    }
}

fn build_agent_runtime_with_provider(
    initial_dir: PathBuf,
    provider: BackendProvider,
) -> AgentRuntime {
    let wizard = Arc::new(AgentWizardExecutor::new(
        initial_dir.clone(),
        provider.clone(),
    ));
    let registry = Arc::new(ToolRegistry::with_builtin_tools(Some(wizard)));
    load_repo_wizards(&registry, &initial_dir);
    let verifier: Arc<dyn TicketVerifier> =
        Arc::new(AgentVerifierRunner::new(provider.clone(), Arc::clone(&registry)));
    let requester: Arc<dyn MikadoRequester> =
        Arc::new(AgentRequesterRunner::new(provider.clone(), Arc::clone(&registry)));
    AgentRuntime {
        registry,
        verifier,
        requester,
        provider,
    }
}

/// Build an [`AgentRuntime`] backed by the `pi` CLI (`PiBackend`).
pub fn build_pi_agent_runtime(
    initial_dir: PathBuf,
    pi_cfg: droska_agent::pi_backend::PiConfig,
) -> AgentRuntime {
    build_agent_runtime_with_provider(initial_dir, BackendProvider::Pi(pi_cfg))
}

/// Build an [`AgentRuntime`] backed by a local Qwen4 model directory (or the default HF snapshot).
const DEFAULT_QWEN4_REASONING_EFFORT: ReasoningEffort = ReasoningEffort::High;
const DEFAULT_QWEN4_MAX_TOKENS: usize = 4096;

pub fn build_local_qwen4_runtime(
    initial_dir: PathBuf,
    model_dir: Option<PathBuf>,
) -> AgentRuntime {
    build_agent_runtime_with_provider(
        initial_dir,
        BackendProvider::Qwen4 {
            model: Arc::new(SharedQwen4::new(model_dir)),
            reasoning_effort: DEFAULT_QWEN4_REASONING_EFFORT,
            max_tokens: DEFAULT_QWEN4_MAX_TOKENS,
            temperature: None,
        },
    )
}

/// Build the shared runtime backed by a remote `droska-infer serve` TCP instance.
pub fn build_remote_qwen4_runtime(initial_dir: PathBuf, addr: String) -> AgentRuntime {
    build_agent_runtime_with_provider(
        initial_dir,
        BackendProvider::Qwen4Remote {
            addr,
            reasoning_effort: DEFAULT_QWEN4_REASONING_EFFORT,
            max_tokens: DEFAULT_QWEN4_MAX_TOKENS,
            temperature: None,
        },
    )
}

/// Build the shared runtime using an OpenAI endpoint when configured, or local Qwen4 otherwise.
pub fn build_agent_runtime(initial_dir: PathBuf, openai: Option<OpenAiConfig>) -> AgentRuntime {
    match openai {
        Some(cfg) => build_agent_runtime_with_provider(
            initial_dir,
            BackendProvider::OpenAi {
                client: Arc::new(OpenAiClient::new(cfg)),
                max_tokens: None,
                temperature: None,
            },
        ),
        None => build_local_qwen4_runtime(initial_dir, None),
    }
}

/// Bind `127.0.0.1` starting at `start_port`, advancing past ports already in use.
pub async fn bind_loopback_from(
    start_port: u16,
) -> std::io::Result<(tokio::net::TcpListener, std::net::SocketAddr)> {
    let mut port = start_port;
    loop {
        match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
            Ok(listener) => {
                let addr = listener.local_addr()?;
                return Ok((listener, addr));
            }
            Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
                if let Some(next) = port.checked_add(1) {
                    port = next;
                } else {
                    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
                    let addr = listener.local_addr()?;
                    return Ok((listener, addr));
                }
            }
            Err(err) => return Err(err),
        }
    }
}

/// Builds the Axum router with built-in Rust tools serving the API and compiled WASM frontend.
pub fn router(dist_dir: PathBuf, initial_dir: PathBuf, home_dir: Option<PathBuf>) -> Router {
    let registry = Arc::new(ToolRegistry::with_builtin_tools(None));
    load_repo_wizards(&registry, &initial_dir);
    router_with_registry(dist_dir, initial_dir, home_dir, registry)
}

/// Builds the Axum router using a custom Rust-or-Wizard [`ToolRegistry`].
pub fn router_with_registry(
    dist_dir: PathBuf,
    initial_dir: PathBuf,
    home_dir: Option<PathBuf>,
    registry: Arc<ToolRegistry>,
) -> Router {
    let event_loop = Arc::new(DroskaEventLoop::new(
        initial_dir.clone(),
        Arc::clone(&registry),
        None,
        None,
    ));
    let state = AppState {
        initial_dir,
        home_dir,
        registry,
        event_loop,
        chat_provider: None,
        chat_jobs: Arc::new(Mutex::new(HashMap::new())),
    };
    build_router(dist_dir, state)
}

/// Builds the Axum router and starts the autonomous [`DroskaEventLoop`] background task.
pub fn router_with_event_loop(
    dist_dir: PathBuf,
    initial_dir: PathBuf,
    home_dir: Option<PathBuf>,
    registry: Arc<ToolRegistry>,
    verifier: Option<Arc<dyn TicketVerifier>>,
    requester: Option<Arc<dyn MikadoRequester>>,
) -> (Router, tokio::task::JoinHandle<()>) {
    router_with_event_loop_and_chat(
        dist_dir,
        initial_dir,
        home_dir,
        registry,
        verifier,
        requester,
        None,
    )
}

/// Builds the Axum router with the background event loop and an optional ephemeral read-only chat provider.
pub fn router_with_event_loop_and_chat(
    dist_dir: PathBuf,
    initial_dir: PathBuf,
    home_dir: Option<PathBuf>,
    registry: Arc<ToolRegistry>,
    verifier: Option<Arc<dyn TicketVerifier>>,
    requester: Option<Arc<dyn MikadoRequester>>,
    chat_provider: Option<BackendProvider>,
) -> (Router, tokio::task::JoinHandle<()>) {
    let event_loop = Arc::new(DroskaEventLoop::new(
        initial_dir.clone(),
        Arc::clone(&registry),
        verifier,
        requester,
    ));
    let handle = Arc::clone(&event_loop).spawn();
    let state = AppState {
        initial_dir,
        home_dir,
        registry,
        event_loop,
        chat_provider,
        chat_jobs: Arc::new(Mutex::new(HashMap::new())),
    };
    (build_router(dist_dir, state), handle)
}

fn is_valid_port(port: &str) -> bool {
    !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok()
}

fn is_loopback_host_port(authority: &str) -> bool {
    if authority.is_empty()
        || authority
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || b == b'@' || b == b'/')
    {
        return false;
    }
    if let Some(rest) = authority.strip_prefix("[::1]") {
        return rest.is_empty() || rest.strip_prefix(':').is_some_and(is_valid_port);
    }
    if authority.starts_with('[') {
        return false;
    }
    let host = match authority.split_once(':') {
        Some((host, port)) => {
            if !is_valid_port(port) {
                return false;
            }
            host
        }
        None => authority,
    };
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::Ipv4Addr>()
            .is_ok_and(|ip| ip.is_loopback())
}

fn is_loopback_origin(origin: &str) -> bool {
    let Some((scheme, authority)) = origin.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    if authority
        .bytes()
        .any(|b| matches!(b, b'/' | b'?' | b'#' | b'@'))
    {
        return false;
    }
    is_loopback_host_port(authority)
}

fn is_safe_top_level_navigation(req: &Request) -> bool {
    if req.method() != Method::GET && req.method() != Method::HEAD {
        return false;
    }
    let path = req.uri().path();
    if path == "/api" || path.starts_with("/api/") {
        return false;
    }
    let headers = req.headers();
    headers
        .get("sec-fetch-mode")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("navigate"))
        && headers
            .get("sec-fetch-dest")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.eq_ignore_ascii_case("document"))
}

async fn localhost_guard(req: Request, next: Next) -> Response {
    let headers = req.headers();
    if let Some(host) = headers.get(header::HOST)
        && !host.to_str().ok().is_some_and(is_loopback_host_port)
    {
        return (
            StatusCode::FORBIDDEN,
            "forbidden: only localhost requests are permitted",
        )
            .into_response();
    }
    if let Some(origin) = headers.get(header::ORIGIN)
        && !origin.to_str().ok().is_some_and(is_loopback_origin)
    {
        return (
            StatusCode::FORBIDDEN,
            "forbidden: only localhost requests are permitted",
        )
            .into_response();
    }
    if let Some(sec_fetch_site) = headers.get("sec-fetch-site") {
        let allowed_site = sec_fetch_site.to_str().ok().is_some_and(|v| {
            v.eq_ignore_ascii_case("same-origin")
                || v.eq_ignore_ascii_case("same-site")
                || v.eq_ignore_ascii_case("none")
                || (v.eq_ignore_ascii_case("cross-site") && is_safe_top_level_navigation(&req))
        });
        if !allowed_site {
            return (
                StatusCode::FORBIDDEN,
                "forbidden: only localhost requests are permitted",
            )
                .into_response();
        }
    }
    next.run(req).await
}

fn build_router(dist_dir: PathBuf, state: AppState) -> Router {
    let static_files =
        ServeDir::new(&dist_dir).not_found_service(ServeFile::new(dist_dir.join("index.html")));

    Router::new()
        .route("/api/context", get(get_context))
        .route("/api/chat", post(handle_chat))
        .route("/api/chat/{id}", get(get_chat_status).delete(cancel_chat))
        .route("/api/tools", get(list_tools))
        .route("/api/tools/invoke", post(invoke_tool))
        .route("/api/ticket", post(handle_ticket))
        .route("/api/ticket/executions/{id}", get(get_ticket_execution))
        .route("/api/mikado", post(handle_mikado))
        .route("/api/mikado/executions/{goal_id}", get(get_mikado_execution))
        .route("/api/eval/runs", get(list_eval_runs_handler))
        .route("/api/eval/runs/{benchmark}/{run_name}", get(get_eval_run_handler))
        .route(
            "/api/eval/runs/{benchmark}/{run_name}/logs/{slug}",
            get(get_eval_log_handler),
        )
        .fallback_service(static_files)
        .layer(middleware::from_fn(localhost_guard))
        .with_state(state)
}

#[derive(Deserialize)]
struct ToolsQuery {
    role: Option<Role>,
}

fn append_preview_tail(preview: &mut String, chunk: &str) {
    preview.push_str(chunk);
    if preview.len() > CHAT_PREVIEW_MAX_BYTES {
        let mut cut = preview.len() - CHAT_PREVIEW_MAX_BYTES;
        while cut < preview.len() && !preview.is_char_boundary(cut) {
            cut += 1;
        }
        preview.drain(..cut);
    }
}

async fn handle_chat(
    State(state): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Result<Json<ChatJobStatus>, (StatusCode, String)> {
    let Some(provider) = state.chat_provider.clone() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "chat backend is not available in dashboard-only mode".to_owned(),
        ));
    };

    let job_id = format!("chat-{}", NEXT_CHAT_JOB_ID.fetch_add(1, Ordering::Relaxed));
    let initial_status = ChatJobStatus {
        id: job_id.clone(),
        state: ChatJobState::Running,
        phase: "Starting…".to_owned(),
        elapsed_ms: 0,
        stream_preview: String::new(),
        tool_calls: Vec::<ChatToolTrace>::new(),
        reply: None,
        error: None,
    };
    let job = Arc::new(ChatJob {
        started_at: Instant::now(),
        cancelled: AtomicBool::new(false),
        status: Mutex::new(initial_status.clone()),
    });
    state
        .chat_jobs
        .lock()
        .expect("chat jobs lock poisoned")
        .insert(job_id.clone(), Arc::clone(&job));

    let registry = Arc::clone(&state.registry);
    let root = state.initial_dir.clone();
    let messages = req.messages;
    let job_for_task = Arc::clone(&job);

    tokio::task::spawn_blocking(move || {
        use droska_agent::chat::{ChatProgressEvent, run_ephemeral_chat_with_progress};

        let is_cancelled = || job_for_task.cancelled.load(Ordering::Relaxed);
        let mut on_event = |event: ChatProgressEvent| {
            let mut status = job_for_task.status.lock().expect("chat job lock poisoned");
            if status.state != ChatJobState::Running {
                return;
            }
            match event {
                ChatProgressEvent::Phase(phase) => status.phase = phase,
                ChatProgressEvent::Chunk(chunk) => append_preview_tail(&mut status.stream_preview, &chunk),
                ChatProgressEvent::ToolCall(trace) => status.tool_calls.push(trace),
            }
        };

        let result = run_ephemeral_chat_with_progress(
            &provider,
            &registry,
            &root,
            &messages,
            &is_cancelled,
            &mut on_event,
        );
        let mut status = job_for_task.status.lock().expect("chat job lock poisoned");
        if job_for_task.cancelled.load(Ordering::Relaxed) {
            status.state = ChatJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
            return;
        }
        match result {
            Ok(resp) => {
                status.state = ChatJobState::Done;
                status.phase = "Done".to_owned();
                status.tool_calls = resp.tool_calls;
                status.reply = Some(resp.reply);
            }
            Err(err) => {
                status.state = ChatJobState::Error;
                status.phase = "Error".to_owned();
                status.error = Some(err.to_string());
            }
        }
    });

    Ok(Json(initial_status))
}

async fn get_chat_status(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<ChatJobStatus>, StatusCode> {
    let job = state
        .chat_jobs
        .lock()
        .expect("chat jobs lock poisoned")
        .get(&id)
        .cloned()
        .ok_or(StatusCode::NOT_FOUND)?;
    let snapshot = job.snapshot();
    if snapshot.state != ChatJobState::Running {
        state
            .chat_jobs
            .lock()
            .expect("chat jobs lock poisoned")
            .remove(&id);
    }
    Ok(Json(snapshot))
}

async fn cancel_chat(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<ChatJobStatus>, StatusCode> {
    let job = state
        .chat_jobs
        .lock()
        .expect("chat jobs lock poisoned")
        .remove(&id)
        .ok_or(StatusCode::NOT_FOUND)?;
    job.cancelled.store(true, Ordering::Relaxed);
    {
        let mut status = job.status.lock().expect("chat job lock poisoned");
        if status.state == ChatJobState::Running {
            status.state = ChatJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
        }
    }
    Ok(Json(job.snapshot()))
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

async fn list_eval_runs_handler(
    State(state): State<AppState>,
) -> Json<droska_protocol::EvalRunsList> {
    let root = state.event_loop.watched_root();
    Json(eval::list_eval_runs(&root))
}

async fn get_eval_run_handler(
    State(state): State<AppState>,
    AxumPath((benchmark, run_name)): AxumPath<(String, String)>,
) -> Result<Json<droska_protocol::EvalRunDetail>, (StatusCode, String)> {
    let root = state.event_loop.watched_root();
    eval::load_eval_run_detail(&root, &benchmark, &run_name).map(Json)
}

async fn get_eval_log_handler(
    State(state): State<AppState>,
    AxumPath((benchmark, run_name, slug)): AxumPath<(String, String, String)>,
) -> Result<Json<droska_protocol::EvalChallengeLog>, (StatusCode, String)> {
    let root = state.event_loop.watched_root();
    eval::load_eval_challenge_log(&root, &benchmark, &run_name, &slug).map(Json)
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
    let cwd = state.event_loop.watched_root();
    let outcome = tokio::task::spawn_blocking(move || {
        let is_write = registry
            .descriptors()
            .into_iter()
            .find(|d| d.name == tool)
            .is_some_and(|d| d.is_write());
        let _lock = if is_write {
            droska_tools::repo_lock::try_lock_repo_if_git(&cwd)
        } else {
            None
        };
        registry.invoke_json_in(role, &tool, args, Some(&cwd))
    })
    .await
    .unwrap_or_else(|err| {
        Err(droska_protocol::ToolError {
            code: droska_protocol::ToolErrorCode::IoError,
            message: format!("tool invocation task panicked: {err}"),
        })
    });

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

async fn get_ticket_execution(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Json<TicketExecutionStatus> {
    Json(state.event_loop.execution_status(&id))
}

fn ticket_action_root(action: &TicketAction) -> &str {
    match action {
        TicketAction::Open(args) => &args.root,
        TicketAction::MarkGateFailed(args) => &args.root,
        TicketAction::Revise(args) => &args.root,
        TicketAction::EscalateGateFailure(args) => &args.root,
        TicketAction::MarkExecuted(args) => &args.root,
        TicketAction::Keep(args) => &args.root,
        TicketAction::RequestRevert(args) => &args.root,
        TicketAction::MarkReverted(args) => &args.root,
        TicketAction::Get(args) => &args.root,
        TicketAction::List(args) => &args.root,
    }
}

async fn handle_ticket(State(state): State<AppState>, Json(req): Json<TicketRequest>) -> Json<TicketResponse> {
    let role = req.role;
    let action_root = PathBuf::from(ticket_action_root(&req.action));
    let action = req.action;
    let event_loop = Arc::clone(&state.event_loop);
    let outcome = tokio::task::spawn_blocking(move || {
        let out = droska_tools::ticket::dispatch(role, &action);
        if let Ok(ref ok_out) = out {
            let mutated_id = match ok_out {
                TicketOutput::Open(t)
                | TicketOutput::MarkGateFailed(t)
                | TicketOutput::Revise(t)
                | TicketOutput::EscalateGateFailure(t)
                | TicketOutput::MarkExecuted(t)
                | TicketOutput::Keep(t)
                | TicketOutput::RequestRevert(t)
                | TicketOutput::MarkReverted(t) => Some(t.id.as_str()),
                TicketOutput::Get(_) | TicketOutput::List(_) => None,
            };
            if mutated_id.is_some() {
                event_loop.notify_repo(&action_root, mutated_id);
            }
        }
        out
    })
    .await
    .unwrap_or_else(|err| {
        Err(droska_protocol::ToolError {
            code: droska_protocol::ToolErrorCode::IoError,
            message: format!("ticket task panicked: {err}"),
        })
    });

    let result = match outcome {
        Ok(output) => TicketResult::Ok { output },
        Err(error) => TicketResult::Err { error },
    };

    Json(TicketResponse { role, result })
}

fn mikado_action_root(action: &MikadoAction) -> &str {
    match action {
        MikadoAction::CreateGoal(args) => &args.root,
        MikadoAction::StartExperiment(args) => &args.root,
        MikadoAction::AddPrerequisites(args) => &args.root,
        MikadoAction::SelectNode(args) => &args.root,
        MikadoAction::Get(args) => &args.root,
        MikadoAction::List(args) => &args.root,
    }
}

async fn get_mikado_execution(
    State(state): State<AppState>,
    AxumPath(goal_id): AxumPath<String>,
) -> Json<MikadoExecutionStatus> {
    Json(state.event_loop.mikado_execution_status(&goal_id))
}

async fn handle_mikado(
    State(state): State<AppState>,
    Json(req): Json<MikadoRequest>,
) -> Json<MikadoResponse> {
    let role = req.role;
    let action_root = PathBuf::from(mikado_action_root(&req.action));
    let action = req.action;
    let event_loop = Arc::clone(&state.event_loop);
    let outcome = tokio::task::spawn_blocking(move || {
        let out = droska_tools::mikado::dispatch(role, &action);
        if let Ok(ref ok_out) = out {
            let (mutated_goal_id, mutated_ticket_id) = match ok_out {
                MikadoOutput::CreateGoal(g)
                | MikadoOutput::AddPrerequisites(g)
                | MikadoOutput::SelectNode(g) => (Some(g.goal_id.as_str()), None),
                MikadoOutput::StartExperiment(exp) => (
                    Some(exp.graph.goal_id.as_str()),
                    Some(exp.ticket.id.as_str()),
                ),
                MikadoOutput::Get(_) | MikadoOutput::List(_) => (None, None),
            };
            if mutated_goal_id.is_some() || mutated_ticket_id.is_some() {
                event_loop.notify_mikado(&action_root, mutated_goal_id, mutated_ticket_id);
            }
        }
        out
    })
    .await
    .unwrap_or_else(|err| {
        Err(droska_protocol::ToolError {
            code: droska_protocol::ToolErrorCode::IoError,
            message: format!("Mikado task panicked: {err}"),
        })
    });

    let result = match outcome {
        Ok(output) => MikadoResult::Ok { output },
        Err(error) => MikadoResult::Err { error },
    };

    Json(MikadoResponse { role, result })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use droska_protocol::{
        Actor, BashArgs, GrepArgs, ListDirArgs, ReadFileArgs, Role, TicketAction, TicketGetArgs,
        TicketKeepArgs, TicketListArgs, TicketMarkExecutedArgs, TicketMarkRevertedArgs, TicketOpenArgs,
        TicketOutput, TicketRequestRevertArgs, TicketStatus, TicketWorkPhase, ToolBackendKind, ToolCall,
        ToolErrorCode, ToolOutput, ToolRequest, ToolResponse, ToolResult, ToolTag,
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

    async fn post_ticket(app: &Router, req: &TicketRequest) -> TicketResponse {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/ticket")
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
    async fn ticket_endpoint_supports_lifecycle_and_role_gating() {
        let dir = TempDir::new_git("ticket");
        let root = dir.path.to_string_lossy().into_owned();
        let app = router(dir.path.join("dist"), dir.path.clone(), None);

        // Dirty worktree blocks opening a ticket with Conflict and leaves .tickets/ uncreated
        let stray = dir.path.join("uncommitted.txt");
        fs::write(&stray, "dirty\n").unwrap();
        let dirty_open = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::Open(TicketOpenArgs {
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
            TicketResult::Err { error } => assert_eq!(error.code, ToolErrorCode::Conflict),
            other => panic!("expected Conflict for dirty ticket open: {other:?}"),
        }
        assert!(!dir.path.join(".droska/tickets").exists());
        fs::remove_file(&stray).unwrap();

        // ToolExecutor cannot open a ticket
        let denied_open = post_ticket(
            &app,
            &TicketRequest {
                role: Role::ToolExecutor,
                action: TicketAction::Open(TicketOpenArgs {
                    root: root.clone(),
                    subject: "Denied open".to_owned(),
                    rationale: "ToolExecutor must not open tickets.".to_owned(),
                    tool_call: None,
                    predicted_outcome: "Denied".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        match denied_open.result {
            TicketResult::Err { error } => assert_eq!(error.code, ToolErrorCode::PermissionDenied),
            other => panic!("expected PermissionDenied for ToolExecutor open: {other:?}"),
        }

        // Path A: open -> conflict on premature keep -> mark_executed -> keep -> conflict on duplicate keep
        let open_parsed = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::Open(TicketOpenArgs {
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
            TicketResult::Ok {
                output: TicketOutput::Open(ticket),
            } => {
                assert_eq!(ticket.status, TicketStatus::Open);
                assert_eq!(ticket.actor, Actor::Human);
                ticket.id
            }
            other => panic!("unexpected ticket open response: {other:?}"),
        };

        let list_parsed = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::List(TicketListArgs {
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
            TicketResult::Ok {
                output: TicketOutput::List(out),
            } => {
                assert_eq!(out.total_tickets, 1);
                assert_eq!(out.tickets[0].id, ticket_id);
            }
            other => panic!("unexpected ticket list response: {other:?}"),
        }

        let get_parsed = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::Get(TicketGetArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                }),
            },
        )
        .await;
        match get_parsed.result {
            TicketResult::Ok {
                output: TicketOutput::Get(ticket),
            } => assert_eq!(ticket.id, ticket_id),
            other => panic!("unexpected ticket get response: {other:?}"),
        }

        let premature_keep = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Verifier,
                action: TicketAction::Keep(TicketKeepArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                    observed_outcome: "Cannot keep before executed".to_owned(),
                }),
            },
        )
        .await;
        match premature_keep.result {
            TicketResult::Err { error } => assert_eq!(error.code, ToolErrorCode::Conflict),
            other => panic!("expected Conflict on premature keep: {other:?}"),
        }

        // Verifier cannot mark_executed
        let denied_exec = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Verifier,
                action: TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                    execution_summary: "Disallowed".to_owned(),
                }),
            },
        )
        .await;
        match denied_exec.result {
            TicketResult::Err { error } => assert_eq!(error.code, ToolErrorCode::PermissionDenied),
            other => panic!("expected PermissionDenied for Verifier mark_executed: {other:?}"),
        }

        let exec_parsed = post_ticket(
            &app,
            &TicketRequest {
                role: Role::ToolExecutor,
                action: TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                    execution_summary: "Implemented guard".to_owned(),
                }),
            },
        )
        .await;
        match exec_parsed.result {
            TicketResult::Ok {
                output: TicketOutput::MarkExecuted(ticket),
            } => {
                assert_eq!(ticket.status, TicketStatus::AwaitingVerification);
                assert_eq!(ticket.executed_by, Some(Actor::Agent));
            }
            other => panic!("unexpected ticket mark_executed response: {other:?}"),
        }

        // Requester cannot verify/keep
        let denied_keep = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Requester,
                action: TicketAction::Keep(TicketKeepArgs {
                    root: root.clone(),
                    id: ticket_id.clone(),
                    observed_outcome: "Disallowed".to_owned(),
                }),
            },
        )
        .await;
        match denied_keep.result {
            TicketResult::Err { error } => assert_eq!(error.code, ToolErrorCode::PermissionDenied),
            other => panic!("expected PermissionDenied for Requester keep: {other:?}"),
        }

        let keep_req = TicketRequest {
            role: Role::Verifier,
            action: TicketAction::Keep(TicketKeepArgs {
                root: root.clone(),
                id: ticket_id,
                observed_outcome: "Tests pass".to_owned(),
            }),
        };
        let keep_parsed = post_ticket(&app, &keep_req).await;
        match keep_parsed.result {
            TicketResult::Ok {
                output: TicketOutput::Keep(ticket),
            } => {
                assert_eq!(ticket.status, TicketStatus::Kept);
                assert_eq!(ticket.verified_by, Some(Actor::Agent));
            }
            other => panic!("unexpected ticket keep response: {other:?}"),
        }

        let conflict_parsed = post_ticket(&app, &keep_req).await;
        match conflict_parsed.result {
            TicketResult::Err { error } => assert_eq!(error.code, ToolErrorCode::Conflict),
            other => panic!("expected Conflict on second keep: {other:?}"),
        }

        // Path B: open -> mark_executed -> request_revert -> mark_reverted
        let open2_parsed = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Requester,
                action: TicketAction::Open(TicketOpenArgs {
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
            TicketResult::Ok {
                output: TicketOutput::Open(ticket),
            } => ticket.id,
            other => panic!("unexpected second ticket open response: {other:?}"),
        };

        post_ticket(
            &app,
            &TicketRequest {
                role: Role::ToolExecutor,
                action: TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                    root: root.clone(),
                    id: ticket2_id.clone(),
                    execution_summary: "Applied risky change".to_owned(),
                }),
            },
        )
        .await;

        let blank_hyp_parsed = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Verifier,
                action: TicketAction::RequestRevert(TicketRequestRevertArgs {
                    root: root.clone(),
                    id: ticket2_id.clone(),
                    observed_outcome: "Broke test".to_owned(),
                    failure_hypothesis: "   ".to_owned(),
                }),
            },
        )
        .await;
        match blank_hyp_parsed.result {
            TicketResult::Err { error } => assert_eq!(error.code, ToolErrorCode::InvalidInput),
            other => panic!("expected InvalidInput for blank failure_hypothesis: {other:?}"),
        }

        let req_revert_parsed = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Verifier,
                action: TicketAction::RequestRevert(TicketRequestRevertArgs {
                    root: root.clone(),
                    id: ticket2_id.clone(),
                    observed_outcome: "Broke test".to_owned(),
                    failure_hypothesis: "Assumed invariant did not hold".to_owned(),
                }),
            },
        )
        .await;
        match req_revert_parsed.result {
            TicketResult::Ok {
                output: TicketOutput::RequestRevert(ticket),
            } => {
                assert_eq!(ticket.status, TicketStatus::RevertRequested);
                assert_eq!(
                    ticket.failure_hypothesis.as_deref(),
                    Some("Assumed invariant did not hold")
                );
            }
            other => panic!("unexpected ticket request_revert response: {other:?}"),
        }

        let reverted_parsed = post_ticket(
            &app,
            &TicketRequest {
                role: Role::ToolExecutor,
                action: TicketAction::MarkReverted(TicketMarkRevertedArgs {
                    root,
                    id: ticket2_id,
                    revert_summary: "Restored previous code".to_owned(),
                }),
            },
        )
        .await;
        match reverted_parsed.result {
            TicketResult::Ok {
                output: TicketOutput::MarkReverted(ticket),
            } => {
                assert_eq!(ticket.status, TicketStatus::Reverted);
                assert_eq!(
                    ticket.revert_summary.as_deref(),
                    Some("Restored previous code")
                );
            }
            other => panic!("unexpected ticket mark_reverted response: {other:?}"),
        }
    }

    #[tokio::test]
    async fn serves_static_fallback_and_ticket_over_tcp() {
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

        let open_body = serde_json::to_string(&TicketRequest {
            role: Role::Human,
            action: TicketAction::Open(TicketOpenArgs {
                root: dir.path.to_string_lossy().into_owned(),
                subject: "Verify TCP route".to_owned(),
                rationale: "Check end-to-end TCP ticket creation.".to_owned(),
                tool_call: None,
                predicted_outcome: "Creates .tickets file".to_owned(),
                parents: None,
                model: None,
            }),
        })
        .unwrap();
        let http_req = format!(
            "POST /api/ticket HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            open_body.len(),
            open_body
        );
        let mut api_stream = TcpStream::connect(addr).await.unwrap();
        api_stream.write_all(http_req.as_bytes()).await.unwrap();
        let mut raw_api = String::new();
        api_stream.read_to_string(&mut raw_api).await.unwrap();
        assert!(raw_api.starts_with("HTTP/1.1 200 OK"));
        let (_, json_body) = raw_api.split_once("\r\n\r\n").unwrap();
        let resp: TicketResponse = serde_json::from_str(json_body).unwrap();
        match resp.result {
            TicketResult::Ok {
                output: TicketOutput::Open(ticket),
            } => {
                assert!(PathBuf::from(&ticket.file_path).is_file());
            }
            other => panic!("unexpected TCP ticket open response: {other:?}"),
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
        let mut sorted_all = all_names.clone();
        sorted_all.sort();
        assert_eq!(all_names, sorted_all);
        for core_builtin in [
            "bash",
            "create_multi_shot_wizard_tool",
            "create_single_shot_wizard_tool",
            "delete_lines",
            "grep",
            "list_dir",
            "read_file",
            "recursive_grep",
            "touch_file",
        ] {
            assert!(
                all_names.iter().any(|name| name == core_builtin),
                "missing core built-in tool: {core_builtin}"
            );
        }
        assert!(!all_names.iter().any(|name| name.starts_with("ticket_")));
        assert!(!all_names.iter().any(|name| name.starts_with("mikado_")));

        let grep_desc = all_catalog.tools.iter().find(|t| t.name == "grep").unwrap();
        assert_eq!(grep_desc.backend, ToolBackendKind::Rust);
        assert_eq!(grep_desc.tags, vec![ToolTag::Read]);
        assert!(grep_desc.is_read_only());
        assert!(!grep_desc.requires_ticket);
        let rec_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "recursive_grep")
            .unwrap();
        assert_eq!(rec_desc.backend, ToolBackendKind::Rust);
        assert_eq!(rec_desc.tags, vec![ToolTag::Read]);
        assert!(!rec_desc.requires_ticket);

        let create_single_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "create_single_shot_wizard_tool")
            .unwrap();
        assert_eq!(create_single_desc.backend, ToolBackendKind::Rust);
        assert_eq!(create_single_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(create_single_desc.requires_ticket);

        let create_multi_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "create_multi_shot_wizard_tool")
            .unwrap();
        assert_eq!(create_multi_desc.backend, ToolBackendKind::Rust);
        assert_eq!(create_multi_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(create_multi_desc.requires_ticket);

        let touch_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "touch_file")
            .unwrap();
        assert_eq!(touch_desc.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(touch_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert_eq!(touch_desc.allowed_tools, vec!["bash"]);
        assert!(touch_desc.requires_ticket);

        let del_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "delete_lines")
            .unwrap();
        assert_eq!(del_desc.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(del_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert_eq!(del_desc.allowed_tools, vec!["bash"]);
        assert!(del_desc.requires_ticket);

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
        assert!(req_catalog.tools.iter().all(|t| t.is_read_only()));
        let req_names: Vec<String> = req_catalog.tools.iter().map(|t| t.name.clone()).collect();
        for core_ro in ["grep", "list_dir", "read_file", "recursive_grep"] {
            assert!(
                req_names.iter().any(|name| name == core_ro),
                "missing requester tool: {core_ro}"
            );
        }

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
        assert!(
            ver_catalog
                .tools
                .iter()
                .all(|t| t.is_read_only() || t.name == "bash")
        );
        let ver_names: Vec<String> = ver_catalog.tools.iter().map(|t| t.name.clone()).collect();
        for expected in ["bash", "grep", "list_dir", "read_file", "recursive_grep"] {
            assert!(
                ver_names.iter().any(|name| name == expected),
                "missing verifier tool: {expected}"
            );
        }
        for denied in [
            "create_multi_shot_wizard_tool",
            "create_single_shot_wizard_tool",
            "touch_file",
            "delete_lines",
        ] {
            assert!(
                !ver_names.iter().any(|name| name == denied),
                "unexpected write tool for verifier: {denied}"
            );
        }

        let woot_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/tools?role=tool_executor")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(woot_resp.status(), StatusCode::OK);
        let woot_bytes = woot_resp.into_body().collect().await.unwrap().to_bytes();
        let woot_catalog: ToolCatalog = serde_json::from_slice(&woot_bytes).unwrap();
        assert!(woot_catalog.tools.iter().all(|t| t.is_write()));
        let woot_names: Vec<String> = woot_catalog.tools.iter().map(|t| t.name.clone()).collect();
        for expected_write in [
            "bash",
            "create_multi_shot_wizard_tool",
            "create_single_shot_wizard_tool",
            "delete_lines",
            "touch_file",
        ] {
            assert!(
                woot_names.iter().any(|name| name == expected_write),
                "missing tool_executor write tool: {expected_write}"
            );
        }

        let ticket_tool_req = serde_json::json!({
            "role": "human",
            "call": { "tool": "ticket_open", "args": {} }
        });
        let ticket_tool_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/invoke")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&ticket_tool_req).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ticket_tool_resp.status(), StatusCode::OK);
        let ticket_tool_val: serde_json::Value = serde_json::from_slice(
            &ticket_tool_resp
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes(),
        )
        .unwrap();
        assert_eq!(ticket_tool_val["result"]["status"], "err");
        assert_eq!(ticket_tool_val["result"]["error"]["code"], "not_found");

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
                    offset: 0,
                    max_output_bytes: None,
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
                    offset: 0,
                    max_output_bytes: None,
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
                role: Role::ToolExecutor,
                call: ToolCall::Grep(GrepArgs {
                    pattern: "needle_".to_owned(),
                    path: dir_str,
                    case_insensitive: false,
                    fixed_strings: true,
                    show_hidden: false,
                    max_matches: None,
                    offset: 0,
                    max_output_bytes: None,
                }),
            },
        )
        .await;
        match denied.result {
            ToolResult::Err { error } => assert_eq!(error.code, ToolErrorCode::PermissionDenied),
            other => panic!("expected PermissionDenied for ToolExecutor grep, got {other:?}"),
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
        reg.register_single_shot_wizard(
            "wiz_read",
            "Read-only wizard inspection",
            serde_json::json!({"type": "object"}),
            vec!["grep".to_owned()],
            "Inspect only",
        )
        .unwrap();
        reg.register_single_shot_wizard(
            "wiz_edit",
            "Write-mode wizard edit",
            serde_json::json!({"type": "object"}),
            vec!["bash".to_owned()],
            "Edit workspace",
        )
        .unwrap();
        reg.register_multi_shot_wizard(
            "multi_inspect_edit",
            "Multi-shot wizard edit",
            serde_json::json!({"type": "object"}),
            vec!["read_file".to_owned(), "bash".to_owned()],
            "Inspect first, then edit workspace",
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
        assert_eq!(wiz_read.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(wiz_read.tags, vec![ToolTag::Read]);
        assert!(!wiz_read.requires_ticket);
        let wiz_edit = catalog.tools.iter().find(|t| t.name == "wiz_edit").unwrap();
        assert_eq!(wiz_edit.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(wiz_edit.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(wiz_edit.requires_ticket);
        let multi_edit = catalog
            .tools
            .iter()
            .find(|t| t.name == "multi_inspect_edit")
            .unwrap();
        assert_eq!(multi_edit.backend, ToolBackendKind::MultiShotWizard);
        assert_eq!(multi_edit.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(multi_edit.requires_ticket);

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

    async fn get_execution_status(app: &Router, id: &str) -> TicketExecutionStatus {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/ticket/executions/{id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn wait_for_status(
        app: &Router,
        root: &str,
        id: &str,
        expected: TicketStatus,
    ) -> droska_protocol::Ticket {
        for _ in 0..300 {
            let get_resp = post_ticket(
                app,
                &TicketRequest {
                    role: Role::Human,
                    action: TicketAction::Get(TicketGetArgs {
                        root: root.to_owned(),
                        id: id.to_owned(),
                    }),
                },
            )
            .await;
            if let TicketResult::Ok {
                output: TicketOutput::Get(ticket),
            } = get_resp.result
                && ticket.status == expected
            {
                return ticket;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("timed out waiting for ticket {id} to reach {expected:?}");
    }

    async fn wait_for_execution_status(
        app: &Router,
        id: &str,
        expected: &TicketExecutionStatus,
    ) -> TicketExecutionStatus {
        let mut last = TicketExecutionStatus::Idle;
        for _ in 0..300 {
            last = get_execution_status(app, id).await;
            if &last == expected {
                return last;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("timed out waiting for execution status {expected:?} for {id}; last={last:?}");
    }

    #[tokio::test]
    async fn ticket_open_with_rust_tool_auto_executes_and_marks_executed() {
        let dir = TempDir::new_git("auto-rust");
        let root = dir.path.to_string_lossy().into_owned();
        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let (app, handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            reg,
            None,
            None,
        );

        let open_resp = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::Open(TicketOpenArgs {
                    root: root.clone(),
                    subject: "Write greeting via bash".to_owned(),
                    rationale: "Auto-run Rust bash tool after ticket open.".to_owned(),
                    tool_call: Some(droska_protocol::TicketToolCall {
                        tool: "bash".to_owned(),
                        args: serde_json::json!({
                            "command": "printf 'auto-rust\\n' > auto.txt",
                            "cwd": root,
                            "timeout_ms": 5000
                        }),
                    }),
                    predicted_outcome: "auto.txt contains auto-rust".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        let ticket = match open_resp.result {
            TicketResult::Ok {
                output: TicketOutput::Open(t),
            } => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let exec_status = wait_for_execution_status(
            &app,
            &ticket.id,
            &TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::ExecutingTool,
                label: "bash (rust)".to_owned(),
            },
        )
        .await;
        let reloaded = wait_for_status(&app, &root, &ticket.id, TicketStatus::AwaitingVerification).await;
        handle.abort();

        assert_eq!(
            exec_status,
            TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::ExecutingTool,
                label: "bash (rust)".to_owned(),
            }
        );
        assert_eq!(
            fs::read_to_string(dir.path.join("auto.txt")).unwrap(),
            "auto-rust\n"
        );
        assert!(reloaded.execution_summary.is_some());
    }

    #[tokio::test]
    async fn ticket_open_with_wizard_tool_auto_executes_via_registry_executor() {
        use droska_agent::backend::{ChatBackend, ToolResultMessage};
        use droska_agent::executor::execute_single_shot_wizard_tool_with_backend;
        use droska_infer::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};

        struct ScriptedBash(String);
        impl ChatBackend for ScriptedBash {
            fn start_turn(
                &mut self,
                _: &str,
                _: &str,
                _: &[serde_json::Value],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: None,
                        name: "bash".to_owned(),
                        arguments: serde_json::json!({ "command": self.0 }),
                    }],
                })
            }

            fn continue_with_tool_results(
                &mut self,
                _: &[ToolResultMessage],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }

            fn continue_with_user_message(
                &mut self,
                _: &str,
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }
        }

        struct DeleteLinesMockWizard;
        impl WizardExecutor for DeleteLinesMockWizard {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, droska_protocol::ToolError> {
                let cwd = req.cwd.expect("wizard request must receive repo cwd");
                let mut backend =
                    ScriptedBash("test -f notes.txt && sed -i '2,3d' -- notes.txt".to_owned());
                execute_single_shot_wizard_tool_with_backend(cwd, req, &mut backend, &mut |_| {})
            }
        }

        let dir = TempDir::new_git("auto-wiz");
        let target = dir.path.join("notes.txt");
        fs::write(&target, "l1\nl2\nl3\nl4\n").unwrap();
        for git_args in [
            vec!["add", "notes.txt"],
            vec!["commit", "-q", "-m", "add notes"],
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

        let reg = Arc::new(ToolRegistry::with_builtin_tools(Some(Arc::new(
            DeleteLinesMockWizard,
        ))));
        let (app, handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            reg,
            None,
            None,
        );
        let root = dir.path.to_string_lossy().into_owned();

        let open_resp = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::Open(TicketOpenArgs {
                    root: root.clone(),
                    subject: "Delete lines 2..3 via wizard".to_owned(),
                    rationale: "Auto-run wizard-backed delete_lines on ticket open.".to_owned(),
                    tool_call: Some(droska_protocol::TicketToolCall {
                        tool: "delete_lines".to_owned(),
                        args: serde_json::json!({
                            "path": "notes.txt",
                            "start_line": 2,
                            "end_line": 3
                        }),
                    }),
                    predicted_outcome: "notes.txt contains l1 and l4".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        let ticket = match open_resp.result {
            TicketResult::Ok {
                output: TicketOutput::Open(t),
            } => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let exec_status = wait_for_execution_status(
            &app,
            &ticket.id,
            &TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::ExecutingTool,
                label: "delete_lines (single-shot wizard)".to_owned(),
            },
        )
        .await;
        let reloaded = wait_for_status(&app, &root, &ticket.id, TicketStatus::AwaitingVerification).await;
        handle.abort();

        assert_eq!(
            exec_status,
            TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::ExecutingTool,
                label: "delete_lines (single-shot wizard)".to_owned(),
            }
        );
        assert_eq!(fs::read_to_string(&target).unwrap(), "l1\nl4\n");
        let summary = reloaded.execution_summary.as_deref().unwrap();
        assert!(summary.contains("delete_lines"));
        assert!(summary.contains("### Command"));
    }

    #[tokio::test]
    async fn ticket_open_without_tool_call_stays_open_and_idle() {
        let dir = TempDir::new_git("auto-none");
        let root = dir.path.to_string_lossy().into_owned();
        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let (app, handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            reg,
            None,
            None,
        );

        let open_resp = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::Open(TicketOpenArgs {
                    root: root.clone(),
                    subject: "Free-form ticket".to_owned(),
                    rationale: "No attached tool_call means manual/WoOT execution later.".to_owned(),
                    tool_call: None,
                    predicted_outcome: "Remains Open and Idle".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        let ticket = match open_resp.result {
            TicketResult::Ok {
                output: TicketOutput::Open(t),
            } => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        handle.abort();

        assert_eq!(
            get_execution_status(&app, &ticket.id).await,
            TicketExecutionStatus::Idle
        );

        let get_resp = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::Get(TicketGetArgs {
                    root,
                    id: ticket.id,
                }),
            },
        )
        .await;
        match get_resp.result {
            TicketResult::Ok {
                output: TicketOutput::Get(reloaded),
            } => assert_eq!(reloaded.status, TicketStatus::Open),
            other => panic!("unexpected Get output: {other:?}"),
        }
    }

    #[tokio::test]
    async fn event_loop_runs_full_wizard_and_reviewer_cycle() {
        use droska_agent::verifier::VerificationOutcome;
        use droska_agent::backend::{ChatBackend, ToolResultMessage};
        use droska_agent::executor::execute_single_shot_wizard_tool_with_backend;
        use droska_infer::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};

        struct ScriptedBash(String);
        impl ChatBackend for ScriptedBash {
            fn start_turn(
                &mut self,
                _: &str,
                _: &str,
                _: &[serde_json::Value],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: None,
                        name: "bash".to_owned(),
                        arguments: serde_json::json!({ "command": self.0 }),
                    }],
                })
            }

            fn continue_with_tool_results(
                &mut self,
                _: &[ToolResultMessage],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }

            fn continue_with_user_message(
                &mut self,
                _: &str,
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }
        }

        struct DeleteLinesWizard;
        impl WizardExecutor for DeleteLinesWizard {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, droska_protocol::ToolError> {
                let mut backend =
                    ScriptedBash("test -f lines.txt && sed -i '2,3d' -- lines.txt".to_owned());
                execute_single_shot_wizard_tool_with_backend(
                    req.cwd.unwrap(),
                    req,
                    &mut backend,
                    &mut |_| {},
                )
            }
        }

        struct KeepVerifier;
        impl TicketVerifier for KeepVerifier {
            fn verify_ticket(
                &self,
                root: &std::path::Path,
                ticket_id: &str,
            ) -> Result<VerificationOutcome, droska_agent::error::AgentError> {
                let ticket = match droska_tools::ticket::dispatch(
                    Role::Verifier,
                    &TicketAction::Keep(TicketKeepArgs {
                        root: root.to_string_lossy().into_owned(),
                        id: ticket_id.to_owned(),
                        observed_outcome: "Verified lines 2..3 deleted cleanly".to_owned(),
                    }),
                )? {
                    TicketOutput::Keep(t) => t,
                    other => unreachable!("unexpected Keep output: {other:?}"),
                };
                Ok(VerificationOutcome::Kept { ticket, turns: 1 })
            }
        }

        let dir = TempDir::new_git("loop-full");
        let target = dir.path.join("lines.txt");
        fs::write(&target, "a\nb\nc\nd\n").unwrap();
        for git_args in [
            vec!["add", "lines.txt"],
            vec!["commit", "-q", "-m", "add lines"],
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

        let reg = Arc::new(ToolRegistry::with_builtin_tools(Some(Arc::new(
            DeleteLinesWizard,
        ))));
        let (app, handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            reg,
            Some(Arc::new(KeepVerifier)),
            None,
        );
        let root = dir.path.to_string_lossy().into_owned();

        let open_resp = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::Open(TicketOpenArgs {
                    root: root.clone(),
                    subject: "Delete lines b and c".to_owned(),
                    rationale: "Full autonomous event loop test.".to_owned(),
                    tool_call: Some(droska_protocol::TicketToolCall {
                        tool: "delete_lines".to_owned(),
                        args: serde_json::json!({
                            "path": "lines.txt",
                            "start_line": 2,
                            "end_line": 3
                        }),
                    }),
                    predicted_outcome: "Only a and d remain".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        let ticket = match open_resp.result {
            TicketResult::Ok {
                output: TicketOutput::Open(t),
            } => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let exec_status = wait_for_execution_status(
            &app,
            &ticket.id,
            &TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::Verifying,
                label: "Verifier".to_owned(),
            },
        )
        .await;
        let kept = wait_for_status(&app, &root, &ticket.id, TicketStatus::Kept).await;
        handle.abort();

        assert_eq!(fs::read_to_string(&target).unwrap(), "a\nd\n");
        assert_eq!(
            kept.observed_outcome.as_deref(),
            Some("Verified lines 2..3 deleted cleanly")
        );
        assert_eq!(
            exec_status,
            TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::Verifying,
                label: "Verifier".to_owned(),
            }
        );
    }

    #[tokio::test]
    async fn event_loop_picks_up_preexisting_open_ticket_without_http_call() {
        use droska_agent::verifier::VerificationOutcome;

        struct KeepVerifier;
        impl TicketVerifier for KeepVerifier {
            fn verify_ticket(
                &self,
                root: &std::path::Path,
                ticket_id: &str,
            ) -> Result<VerificationOutcome, droska_agent::error::AgentError> {
                let ticket = match droska_tools::ticket::dispatch(
                    Role::Verifier,
                    &TicketAction::Keep(TicketKeepArgs {
                        root: root.to_string_lossy().into_owned(),
                        id: ticket_id.to_owned(),
                        observed_outcome: "Verified pre-existing ticket".to_owned(),
                    }),
                )? {
                    TicketOutput::Keep(t) => t,
                    other => unreachable!("unexpected Keep output: {other:?}"),
                };
                Ok(VerificationOutcome::Kept { ticket, turns: 1 })
            }
        }

        let dir = TempDir::new_git("loop-preexisting");
        let root = dir.path.to_string_lossy().into_owned();
        let opened = match droska_tools::ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Preexisting open ticket".to_owned(),
                rationale: "Event loop must find tickets already committed before startup."
                    .to_owned(),
                tool_call: Some(droska_protocol::TicketToolCall {
                    tool: "bash".to_owned(),
                    args: serde_json::json!({
                        "command": "printf 'bootstrapped\\n' > boot.txt",
                        "cwd": root,
                        "timeout_ms": 5000
                    }),
                }),
                predicted_outcome: "boot.txt exists".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let (app, handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            reg,
            Some(Arc::new(KeepVerifier)),
            None,
        );

        wait_for_execution_status(
            &app,
            &opened.id,
            &TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::Verifying,
                label: "Verifier".to_owned(),
            },
        )
        .await;
        let kept = wait_for_status(&app, &root, &opened.id, TicketStatus::Kept).await;
        handle.abort();

        assert_eq!(kept.status, TicketStatus::Kept);
        assert_eq!(
            fs::read_to_string(dir.path.join("boot.txt")).unwrap(),
            "bootstrapped\n"
        );
    }

    #[tokio::test]
    async fn event_loop_processes_revert_requested_tickets_automatically() {
        let dir = TempDir::new_git("loop-revert");
        let tracked = dir.path.join("app.txt");
        fs::write(&tracked, "before\n").unwrap();
        for git_args in [
            vec!["add", "app.txt"],
            vec!["commit", "-q", "-m", "add app.txt"],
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
        let root = dir.path.to_string_lossy().into_owned();
        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let (app, handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            reg,
            None,
            None,
        );

        let open_resp = post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::Open(TicketOpenArgs {
                    root: root.clone(),
                    subject: "Overwrite app.txt then revert".to_owned(),
                    rationale: "Event loop must revert automatically on RevertRequested.".to_owned(),
                    tool_call: Some(droska_protocol::TicketToolCall {
                        tool: "bash".to_owned(),
                        args: serde_json::json!({
                            "command": "printf 'broken\\n' > app.txt",
                            "cwd": root,
                            "timeout_ms": 5000
                        }),
                    }),
                    predicted_outcome: "Works".to_owned(),
                    parents: None,
                    model: None,
                }),
            },
        )
        .await;
        let ticket = match open_resp.result {
            TicketResult::Ok {
                output: TicketOutput::Open(t),
            } => t,
            other => panic!("unexpected Open output: {other:?}"),
        };

        wait_for_execution_status(
            &app,
            &ticket.id,
            &TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::ExecutingTool,
                label: "bash (rust)".to_owned(),
            },
        )
        .await;
        let _ = wait_for_status(&app, &root, &ticket.id, TicketStatus::AwaitingVerification).await;
        assert_eq!(fs::read_to_string(&tracked).unwrap(), "broken\n");

        post_ticket(
            &app,
            &TicketRequest {
                role: Role::Human,
                action: TicketAction::RequestRevert(TicketRequestRevertArgs {
                    root: root.clone(),
                    id: ticket.id.clone(),
                    observed_outcome: "File became broken".to_owned(),
                    failure_hypothesis: "Used wrong content".to_owned(),
                }),
            },
        )
        .await;

        let exec_status = wait_for_execution_status(
            &app,
            &ticket.id,
            &TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::Reverting,
                label: "Revert".to_owned(),
            },
        )
        .await;
        let reverted = wait_for_status(&app, &root, &ticket.id, TicketStatus::Reverted).await;
        handle.abort();

        assert_eq!(fs::read_to_string(&tracked).unwrap(), "before\n");
        assert!(reverted.revert_summary.as_deref().unwrap().contains("app.txt"));
        assert_eq!(
            exec_status,
            TicketExecutionStatus::Completed {
                phase: TicketWorkPhase::Reverting,
                label: "Revert".to_owned(),
            }
        );
    }

    #[test]
    fn ticket_event_loop_executes_and_reverts_create_wizard_tool() {
        use crate::event_loop::LoopTick;

        let dir = TempDir::new_git("wizard-create-revert");
        let root = dir.path.to_string_lossy().into_owned();
        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let loop_ctl = DroskaEventLoop::new(dir.path.clone(), Arc::clone(&reg), None, None);

        let opened = match droska_tools::ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Create rename_file wizard tool".to_owned(),
                rationale: "Generate rename_file wizard markdown via create_single_shot_wizard_tool."
                    .to_owned(),
                tool_call: Some(droska_protocol::TicketToolCall {
                    tool: "create_single_shot_wizard_tool".to_owned(),
                    args: serde_json::json!({
                        "name": "rename_file",
                        "description": "Rename or move an existing file.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "from": { "type": "string" },
                                "to": { "type": "string" }
                            },
                            "required": ["from", "to"]
                        },
                        "allowed_tools": ["bash"],
                        "instructions": "Move `from` to `to` using mv."
                    }),
                }),
                predicted_outcome: ".wizards/rename_file.md is created and hot-reloaded".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                ticket_id: opened.id.clone(),
                phase: TicketWorkPhase::ExecutingTool,
            }
        );

        let rename_path = dir.path.join(".wizards/rename_file.md");
        assert!(rename_path.is_file());
        let rename_src = fs::read_to_string(&rename_path).unwrap();
        assert!(rename_src.contains("name: rename_file"));
        assert!(rename_src.contains("backend: single_shot_wizard"));
        assert!(rename_src.contains("Move `from` to `to` using mv."));
        assert!(
            reg.descriptor("rename_file").is_some(),
            "wizard tool must be auto-reloaded after creation"
        );

        let awaiting = match droska_tools::ticket::dispatch(
            Role::Human,
            &TicketAction::Get(TicketGetArgs {
                root: root.clone(),
                id: opened.id.clone(),
            }),
        )
        .unwrap()
        {
            TicketOutput::Get(t) => t,
            other => panic!("expected Get, got {other:?}"),
        };
        assert_eq!(awaiting.status, TicketStatus::AwaitingVerification);
        assert_eq!(droska_tools::ticket::worktree_status(&dir.path).unwrap(), "");

        droska_tools::ticket::dispatch(
            Role::Human,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: root.clone(),
                id: opened.id.clone(),
                observed_outcome: "Reverting generated wizard tool test".to_owned(),
                failure_hypothesis: "Testing clean ticket revert of create_wizard_tool".to_owned(),
            }),
        )
        .unwrap();

        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                ticket_id: opened.id.clone(),
                phase: TicketWorkPhase::Reverting,
            }
        );

        assert!(!rename_path.exists());
        assert!(
            reg.descriptor("rename_file").is_none(),
            "reverted wizard tool must be unloaded from registry"
        );

        let reverted = match droska_tools::ticket::dispatch(
            Role::Human,
            &TicketAction::Get(TicketGetArgs {
                root,
                id: opened.id,
            }),
        )
        .unwrap()
        {
            TicketOutput::Get(t) => t,
            other => panic!("expected Get, got {other:?}"),
        };
        assert_eq!(reverted.status, TicketStatus::Reverted);
    }

    #[test]
    fn ticket_event_loop_creates_reloads_and_executes_markdown_wizard_tool() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use crate::event_loop::LoopTick;

        struct MarkerWizardExecutor {
            invocations: AtomicUsize,
        }

        impl droska_tools::WizardExecutor for MarkerWizardExecutor {
            fn execute_wizard_tool(
                &self,
                req: &droska_tools::WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, droska_protocol::ToolError> {
                self.invocations.fetch_add(1, Ordering::Relaxed);
                assert_eq!(req.descriptor.name, "add_marker");
                let text = req.args["text"].as_str().unwrap();
                req.registry.invoke_allowed_subtool(
                    &req.descriptor.name,
                    "bash",
                    serde_json::json!({
                        "command": format!("printf '%s\\n' '{text}' > marker.txt"),
                        "cwd": req.cwd.unwrap().to_string_lossy(),
                        "timeout_ms": 5000,
                    }),
                    req.cwd,
                )
            }
        }

        let dir = TempDir::new_git("wizard-create-and-exec");
        let root = dir.path.to_string_lossy().into_owned();
        let exec = Arc::new(MarkerWizardExecutor {
            invocations: AtomicUsize::new(0),
        });
        let reg = Arc::new(ToolRegistry::with_builtin_tools(Some(exec.clone())));
        let loop_ctl = DroskaEventLoop::new(dir.path.clone(), Arc::clone(&reg), None, None);

        // Ticket 1 creates .wizards/add_marker.md in pure Rust without calling WizardExecutor.
        let t1 = match droska_tools::ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Create add_marker multi-shot wizard".to_owned(),
                rationale: "Define add_marker in .wizards/.".to_owned(),
                tool_call: Some(droska_protocol::TicketToolCall {
                    tool: "create_multi_shot_wizard_tool".to_owned(),
                    args: serde_json::json!({
                        "name": "add_marker",
                        "description": "Write marker.txt using bash.",
                        "parameters": {
                            "type": "object",
                            "properties": { "text": { "type": "string" } },
                            "required": ["text"]
                        },
                        "allowed_tools": ["read_file", "bash"],
                        "instructions": "Write args.text to marker.txt."
                    }),
                }),
                predicted_outcome: "add_marker becomes callable without restart.".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                ticket_id: t1.id.clone(),
                phase: TicketWorkPhase::ExecutingTool,
            }
        );
        assert_eq!(exec.invocations.load(Ordering::Relaxed), 0);
        assert!(dir.path.join(".wizards/add_marker.md").is_file());
        let desc = reg.descriptor("add_marker").unwrap();
        assert_eq!(desc.backend, droska_protocol::ToolBackendKind::MultiShotWizard);

        droska_tools::ticket::dispatch(
            Role::Human,
            &TicketAction::Keep(TicketKeepArgs {
                root: root.clone(),
                id: t1.id,
                observed_outcome: "Wizard markdown created and reloaded cleanly.".to_owned(),
            }),
        )
        .unwrap();

        // Ticket 2 invokes `add_marker` immediately on the same running DroskaEventLoop & ToolRegistry.
        let t2 = match droska_tools::ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root,
                subject: "Write marker via newly created add_marker wizard".to_owned(),
                rationale: "Exercise hot-reloaded markdown wizard tool.".to_owned(),
                tool_call: Some(droska_protocol::TicketToolCall {
                    tool: "add_marker".to_owned(),
                    args: serde_json::json!({ "text": "hot-reload-ok" }),
                }),
                predicted_outcome: "marker.txt contains hot-reload-ok.".to_owned(),
                parents: None,
                model: None,
            }),
        )
        .unwrap()
        {
            TicketOutput::Open(t) => t,
            other => panic!("expected Open, got {other:?}"),
        };

        assert_eq!(
            loop_ctl.step_once(),
            LoopTick::Processed {
                ticket_id: t2.id,
                phase: TicketWorkPhase::ExecutingTool,
            }
        );
        assert_eq!(exec.invocations.load(Ordering::Relaxed), 1);
        assert_eq!(
            fs::read_to_string(dir.path.join("marker.txt")).unwrap(),
            "hot-reload-ok\n"
        );
    }

    async fn post_mikado(app: &Router, req: &MikadoRequest) -> MikadoResponse {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/mikado")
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

    async fn wait_for_mikado_state<F>(
        app: &Router,
        root: &str,
        goal_id: &str,
        pred: F,
    ) -> droska_protocol::MikadoGoalGraph
    where
        F: Fn(&droska_protocol::MikadoLoopState) -> bool,
    {
        for _ in 0..300 {
            let resp = post_mikado(
                app,
                &MikadoRequest {
                    role: Role::Human,
                    action: MikadoAction::Get(droska_protocol::MikadoGetArgs {
                        root: root.to_owned(),
                        goal_id: goal_id.to_owned(),
                    }),
                },
            )
            .await;
            if let MikadoResult::Ok {
                output: MikadoOutput::Get(graph),
            } = resp.result
                && pred(&graph.loop_state)
                && droska_tools::ticket::worktree_status(std::path::Path::new(root))
                    .is_ok_and(|s| s.is_empty())
            {
                return graph;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("timed out waiting for Mikado goal {goal_id} state");
    }

    #[tokio::test]
    async fn mikado_outer_loop_drives_ticket_experiment_keep_and_revert_via_http() {
        use std::sync::atomic::AtomicUsize;

        use droska_agent::verifier::VerificationOutcome;
        use droska_protocol::{
            MikadoAddPrerequisitesArgs, MikadoCreateGoalArgs, MikadoLoopState,
            MikadoNodeStatus, MikadoPrerequisiteSpec, MikadoStartExperimentArgs,
        };

        struct RevertFirstThenKeepVerifier {
            calls: AtomicUsize,
        }

        impl TicketVerifier for RevertFirstThenKeepVerifier {
            fn verify_ticket(
                &self,
                root: &std::path::Path,
                ticket_id: &str,
            ) -> Result<VerificationOutcome, droska_agent::error::AgentError> {
                let n = self.calls.fetch_add(1, Ordering::Relaxed);
                let root_str = root.to_string_lossy().into_owned();
                if n == 0 {
                    let ticket = match droska_tools::ticket::dispatch(
                        Role::Verifier,
                        &TicketAction::RequestRevert(TicketRequestRevertArgs {
                            root: root_str,
                            id: ticket_id.to_owned(),
                            observed_outcome: "Prerequisite file missing".to_owned(),
                            failure_hypothesis: "Must create prereq.txt first".to_owned(),
                        }),
                    )? {
                        TicketOutput::RequestRevert(t) => t,
                        other => unreachable!("unexpected RequestRevert output: {other:?}"),
                    };
                    Ok(VerificationOutcome::Reverted {
                        ticket,
                        revert_summary: "Requested revert for missing prerequisite".to_owned(),
                        turns: 1,
                    })
                } else {
                    let ticket = match droska_tools::ticket::dispatch(
                        Role::Verifier,
                        &TicketAction::Keep(TicketKeepArgs {
                            root: root_str,
                            id: ticket_id.to_owned(),
                            observed_outcome: "Verified change succeeded".to_owned(),
                        }),
                    )? {
                        TicketOutput::Keep(t) => t,
                        other => unreachable!("unexpected Keep output: {other:?}"),
                    };
                    Ok(VerificationOutcome::Kept { ticket, turns: 1 })
                }
            }
        }

        let dir = TempDir::new_git("mikado-loop-http");
        let root = dir.path.to_string_lossy().into_owned();
        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let (app, handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            reg,
            Some(Arc::new(RevertFirstThenKeepVerifier {
                calls: AtomicUsize::new(0),
            })),
            None,
        );

        let create_resp = post_mikado(
            &app,
            &MikadoRequest {
                role: Role::Human,
                action: MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                    root: root.clone(),
                    description: "Create goal.txt once prerequisites exist.".to_owned(),
                }),
            },
        )
        .await;
        let created_graph = match create_resp.result {
            MikadoResult::Ok {
                output: MikadoOutput::CreateGoal(g),
            } => g,
            other => panic!("unexpected CreateGoal: {other:?}"),
        };
        let goal_id = created_graph.goal_id.clone();
        assert_eq!(
            created_graph.loop_state,
            MikadoLoopState::Planning {
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
            }
        );

        // First experiment is reverted by Reviewer -> DroskaEventLoop reverts & reconciles to DiscoveringPrerequisites
        let exp0 = post_mikado(
            &app,
            &MikadoRequest {
                role: Role::Human,
                action: MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                    root: root.clone(),
                    goal_id: goal_id.clone(),
                    node_id: goal_id.clone(),
                    subject: "Attempt direct goal.txt creation".to_owned(),
                    rationale: "Try creating goal.txt before prerequisites.".to_owned(),
                    tool_call: Some(droska_protocol::TicketToolCall {
                        tool: "bash".to_owned(),
                        args: serde_json::json!({
                            "command": "printf 'early\\n' > goal.txt",
                            "cwd": root,
                            "timeout_ms": 5000
                        }),
                    }),
                    predicted_outcome: "goal.txt exists cleanly".to_owned(),
                    model: None,
                }),
            },
        )
        .await;
        let exp0_ticket_id = match exp0.result {
            MikadoResult::Ok {
                output: MikadoOutput::StartExperiment(out),
            } => out.ticket.id,
            other => panic!("unexpected StartExperiment: {other:?}"),
        };

        let discovering = wait_for_mikado_state(&app, &root, &goal_id, |state| {
            matches!(state, MikadoLoopState::DiscoveringPrerequisites { .. })
        })
        .await;
        assert_eq!(
            discovering.loop_state,
            MikadoLoopState::DiscoveringPrerequisites {
                goal_id: goal_id.clone(),
                node_id: goal_id.clone(),
                failed_ticket_id: exp0_ticket_id.clone(),
            }
        );
        assert!(dir.path.join("goal.txt").exists());

        // Add 1 prerequisite -> Planning focuses prerequisite node
        let added = post_mikado(
            &app,
            &MikadoRequest {
                role: Role::Human,
                action: MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                    root: root.clone(),
                    goal_id: goal_id.clone(),
                    parent_node_id: goal_id.clone(),
                    prerequisites: vec![MikadoPrerequisiteSpec {
                        description: "Write prereq.txt first.".to_owned(),
                    }],
                }),
            },
        )
        .await;
        let prereq_graph = match added.result {
            MikadoResult::Ok {
                output: MikadoOutput::AddPrerequisites(g),
            } => g,
            other => panic!("unexpected AddPrerequisites: {other:?}"),
        };
        let prereq_id = match &prereq_graph.loop_state {
            MikadoLoopState::Planning { node_id, .. } => node_id.clone(),
            other => panic!("expected Planning on prerequisite, got {other:?}"),
        };
        assert_ne!(prereq_id, goal_id);

        let mut reverted = false;
        for _ in 0..300 {
            let resp = post_ticket(
                &app,
                &TicketRequest {
                    role: Role::Human,
                    action: TicketAction::Get(droska_protocol::TicketGetArgs {
                        root: root.clone(),
                        id: exp0_ticket_id.clone(),
                    }),
                },
            )
            .await;
            if let TicketResult::Ok {
                output: TicketOutput::Get(t),
            } = resp.result
                && t.status == TicketStatus::Reverted
            {
                reverted = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(reverted, "timed out waiting for exp0 to revert");
        assert!(!dir.path.join("goal.txt").exists());

        // Execute prerequisite experiment -> Kept -> Mikado activates root goal again
        let exp1 = post_mikado(
            &app,
            &MikadoRequest {
                role: Role::Human,
                action: MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                    root: root.clone(),
                    goal_id: goal_id.clone(),
                    node_id: prereq_id.clone(),
                    subject: "Write prereq.txt".to_owned(),
                    rationale: "Create prerequisite file.".to_owned(),
                    tool_call: Some(droska_protocol::TicketToolCall {
                        tool: "bash".to_owned(),
                        args: serde_json::json!({
                            "command": "printf 'prereq\\n' > prereq.txt",
                            "cwd": root,
                            "timeout_ms": 5000
                        }),
                    }),
                    predicted_outcome: "prereq.txt exists".to_owned(),
                    model: None,
                }),
            },
        )
        .await;
        assert!(matches!(
            exp1.result,
            MikadoResult::Ok {
                output: MikadoOutput::StartExperiment(_)
            }
        ));

        let root_ready = wait_for_mikado_state(&app, &root, &goal_id, |state| {
            matches!(state, MikadoLoopState::Planning { node_id, .. } if node_id == &goal_id)
        })
        .await;
        let prereq_node = root_ready
            .nodes
            .iter()
            .find(|n| n.id == prereq_id)
            .unwrap();
        assert_eq!(prereq_node.status, MikadoNodeStatus::Done);
        assert_eq!(
            fs::read_to_string(dir.path.join("prereq.txt")).unwrap(),
            "prereq\n"
        );

        // Execute root Goal experiment -> Kept -> Completed
        let exp2 = post_mikado(
            &app,
            &MikadoRequest {
                role: Role::Human,
                action: MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                    root: root.clone(),
                    goal_id: goal_id.clone(),
                    node_id: goal_id.clone(),
                    subject: "Write goal.txt".to_owned(),
                    rationale: "Finish goal now that prereq.txt exists.".to_owned(),
                    tool_call: Some(droska_protocol::TicketToolCall {
                        tool: "bash".to_owned(),
                        args: serde_json::json!({
                            "command": "printf 'done\\n' > goal.txt",
                            "cwd": root,
                            "timeout_ms": 5000
                        }),
                    }),
                    predicted_outcome: "goal.txt exists".to_owned(),
                    model: None,
                }),
            },
        )
        .await;
        assert!(matches!(
            exp2.result,
            MikadoResult::Ok {
                output: MikadoOutput::StartExperiment(_)
            }
        ));

        let completed = wait_for_mikado_state(&app, &root, &goal_id, |state| {
            matches!(state, MikadoLoopState::Completed { .. })
        })
        .await;
        handle.abort();

        assert_eq!(
            completed.loop_state,
            MikadoLoopState::Completed { goal_id }
        );
        assert_eq!(
            fs::read_to_string(dir.path.join("goal.txt")).unwrap(),
            "done\n"
        );
    }

    #[tokio::test]
    async fn mikado_goal_auto_creates_ticket_and_runs_full_loop() {
        use std::sync::atomic::AtomicUsize;

        use droska_agent::requester::{
            PrerequisiteDiscoveryOutput, MikadoRequester, run_requester_with_backend,
        };
        use droska_agent::backend::{ChatBackend, ToolResultMessage};
        use droska_agent::verifier::VerificationOutcome;
        use droska_agent::executor::execute_single_shot_wizard_tool_with_backend;
        use droska_infer::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
        use droska_protocol::{
            MikadoCreateGoalArgs, MikadoLoopState, MikadoNodeStatus, MikadoStartExperimentOutput,
        };

        struct OneShotRequesterBackend {
            calls: AtomicUsize,
        }

        impl ChatBackend for OneShotRequesterBackend {
            fn start_turn(
                &mut self,
                _: &str,
                _: &str,
                _: &[serde_json::Value],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: None,
                        name: "ticket__touch_file".to_owned(),
                        arguments: serde_json::json!({
                            "ticket_subject": "Create AGENTS.md",
                            "ticket_rationale": "Solve Mikado goal directly via touch_file.",
                            "ticket_predicted_outcome": "AGENTS.md exists and is empty.",
                            "path": "AGENTS.md"
                        }),
                    }],
                })
            }

            fn continue_with_tool_results(
                &mut self,
                _: &[ToolResultMessage],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                unreachable!("unexpected follow-up requester turn")
            }

            fn continue_with_user_message(
                &mut self,
                _: &str,
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                unreachable!("unexpected follow-up requester turn")
            }
        }

        struct TestRequester {
            registry: Arc<ToolRegistry>,
        }

        impl MikadoRequester for TestRequester {
            fn create_experiment_ticket(
                &self,
                root: &std::path::Path,
                goal_id: &str,
                node_id: &str,
            ) -> Result<MikadoStartExperimentOutput, droska_agent::error::AgentError> {
                let mut backend = OneShotRequesterBackend {
                    calls: AtomicUsize::new(0),
                };
                run_requester_with_backend(
                    &self.registry,
                    root,
                    goal_id,
                    node_id,
                    &mut backend,
                    &mut |_| {},
                )
            }

            fn discover_prerequisites(
                &self,
                _: &std::path::Path,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, droska_agent::error::AgentError> {
                unreachable!("unexpected discover_prerequisites in direct-keep test")
            }
        }

        struct ScriptedBash(String);
        impl ChatBackend for ScriptedBash {
            fn start_turn(
                &mut self,
                _: &str,
                _: &str,
                _: &[serde_json::Value],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: None,
                        name: "bash".to_owned(),
                        arguments: serde_json::json!({ "command": self.0 }),
                    }],
                })
            }

            fn continue_with_tool_results(
                &mut self,
                _: &[ToolResultMessage],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }

            fn continue_with_user_message(
                &mut self,
                _: &str,
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, droska_agent::error::AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }
        }

        struct TouchFileWizard;
        impl WizardExecutor for TouchFileWizard {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, droska_protocol::ToolError> {
                let mut backend = ScriptedBash("touch -- AGENTS.md".to_owned());
                execute_single_shot_wizard_tool_with_backend(
                    req.cwd.unwrap(),
                    req,
                    &mut backend,
                    &mut |_| {},
                )
            }
        }

        struct KeepVerifier;
        impl TicketVerifier for KeepVerifier {
            fn verify_ticket(
                &self,
                root: &std::path::Path,
                ticket_id: &str,
            ) -> Result<VerificationOutcome, droska_agent::error::AgentError> {
                let ticket = match droska_tools::ticket::dispatch(
                    Role::Verifier,
                    &TicketAction::Keep(TicketKeepArgs {
                        root: root.to_string_lossy().into_owned(),
                        id: ticket_id.to_owned(),
                        observed_outcome: "AGENTS.md created cleanly".to_owned(),
                    }),
                )? {
                    TicketOutput::Keep(t) => t,
                    other => unreachable!("unexpected Keep output: {other:?}"),
                };
                Ok(VerificationOutcome::Kept { ticket, turns: 1 })
            }
        }

        let dir = TempDir::new_git("mikado-auto-ticket");
        let root = dir.path.to_string_lossy().into_owned();
        let reg = Arc::new(ToolRegistry::with_builtin_tools(Some(Arc::new(
            TouchFileWizard,
        ))));
        let requester = Arc::new(TestRequester {
            registry: Arc::clone(&reg),
        });
        let (app, handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            reg,
            Some(Arc::new(KeepVerifier)),
            Some(requester),
        );

        let create_resp = post_mikado(
            &app,
            &MikadoRequest {
                role: Role::Human,
                action: MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                    root: root.clone(),
                    description: "Create empty AGENTS.md in repository root.".to_owned(),
                }),
            },
        )
        .await;
        let goal_id = match create_resp.result {
            MikadoResult::Ok {
                output: MikadoOutput::CreateGoal(g),
            } => g.goal_id,
            other => panic!("unexpected CreateGoal: {other:?}"),
        };

        let completed = wait_for_mikado_state(&app, &root, &goal_id, |state| {
            matches!(state, MikadoLoopState::Completed { .. })
        })
        .await;
        handle.abort();

        assert_eq!(
            completed.loop_state,
            MikadoLoopState::Completed {
                goal_id: goal_id.clone(),
            }
        );
        assert_eq!(completed.nodes[0].status, MikadoNodeStatus::Done);
        assert_eq!(completed.nodes[0].tickets.len(), 1);
        assert_eq!(fs::read_to_string(dir.path.join("AGENTS.md")).unwrap(), "");
    }

    #[tokio::test]
    async fn mikado_full_autonomous_loop_reverts_discovers_prerequisites_and_completes() {
        use std::collections::VecDeque;

        use droska_agent::error::AgentError;
        use droska_agent::requester::{
            PrerequisiteDiscoveryOutput, MikadoRequester, run_prerequisite_discovery_with_backend,
            run_requester_with_backend,
        };
        use droska_agent::backend::{ChatBackend, ToolResultMessage};
        use droska_agent::verifier::VerificationOutcome;
        use droska_agent::executor::execute_single_shot_wizard_tool_with_backend;
        use droska_infer::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
        use droska_protocol::{
            MikadoCreateGoalArgs, MikadoGetArgs, MikadoLoopState, MikadoNodeStatus,
            MikadoStartExperimentOutput, TicketGetArgs,
        };

        struct QueuedBackend(VecDeque<ParsedAssistantResponse>);
        impl ChatBackend for QueuedBackend {
            fn start_turn(
                &mut self,
                _: &str,
                user_prompt: &str,
                _: &[serde_json::Value],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                if user_prompt.contains("Failed ticket Experiment Details") {
                    assert!(user_prompt.contains("goal.txt created without prerequisites"));
                    assert!(
                        user_prompt.contains("prereq1.txt and prereq2.txt must be created before goal.txt")
                    );
                }
                Ok(self.0.pop_front().expect("missing start_turn response"))
            }

            fn continue_with_tool_results(
                &mut self,
                _: &[ToolResultMessage],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                Ok(self
                    .0
                    .pop_front()
                    .expect("missing continue_with_tool_results response"))
            }

            fn continue_with_user_message(
                &mut self,
                _: &str,
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                Ok(self
                    .0
                    .pop_front()
                    .expect("missing continue_with_user_message response"))
            }
        }

        fn call_resp(name: &str, arguments: serde_json::Value) -> ParsedAssistantResponse {
            ParsedAssistantResponse {
                reasoning_content: None,
                content: None,
                tool_calls: vec![InferToolCall {
                    id: None,
                    name: name.to_owned(),
                    arguments,
                }],
            }
        }

        struct AutonomousRequester {
            registry: Arc<ToolRegistry>,
        }

        impl MikadoRequester for AutonomousRequester {
            fn create_experiment_ticket(
                &self,
                root: &std::path::Path,
                goal_id: &str,
                node_id: &str,
            ) -> Result<MikadoStartExperimentOutput, AgentError> {
                let graph = match droska_tools::mikado::dispatch(
                    Role::Requester,
                    &MikadoAction::Get(MikadoGetArgs {
                        root: root.to_string_lossy().into_owned(),
                        goal_id: goal_id.to_owned(),
                    }),
                )? {
                    MikadoOutput::Get(g) => g,
                    other => unreachable!("unexpected Get: {other:?}"),
                };
                let node = graph.nodes.iter().find(|n| n.id == node_id).unwrap();
                let target_file = match node.description.as_str() {
                    "Create prereq1.txt" => "prereq1.txt",
                    "Create prereq2.txt" => "prereq2.txt",
                    _ => "goal.txt",
                };
                if target_file == "prereq1.txt" {
                    assert!(
                        !root.join("goal.txt").exists(),
                        "failed goal.txt must be reverted before starting prereq1.txt"
                    );
                }
                let mut backend = QueuedBackend(VecDeque::from([call_resp(
                    "ticket__touch_file",
                    serde_json::json!({
                        "ticket_subject": format!("Create {target_file}"),
                        "ticket_rationale": format!("Execute touch_file for {target_file}."),
                        "ticket_predicted_outcome": format!("{target_file} exists cleanly."),
                        "path": target_file
                    }),
                )]));
                run_requester_with_backend(
                    &self.registry,
                    root,
                    goal_id,
                    node_id,
                    &mut backend,
                    &mut |_| {},
                )
            }

            fn discover_prerequisites(
                &self,
                root: &std::path::Path,
                goal_id: &str,
                node_id: &str,
                failed_ticket_id: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
                assert!(
                    root.join("goal.txt").exists(),
                    "failed goal.txt must still be live during prerequisite discovery"
                );
                let mut backend = QueuedBackend(VecDeque::from([
                    call_resp(
                        "list_dir",
                        serde_json::json!({
                            "path": root.to_string_lossy(),
                            "show_hidden": false
                        }),
                    ),
                    ParsedAssistantResponse {
                        reasoning_content: None,
                        content: None,
                        tool_calls: vec![
                            InferToolCall {
                                id: None,
                                name: "add_prerequisite".to_owned(),
                                arguments: serde_json::json!({
                                    "description": "Create prereq1.txt"
                                }),
                            },
                            InferToolCall {
                                id: None,
                                name: "add_prerequisite".to_owned(),
                                arguments: serde_json::json!({
                                    "description": "Create prereq2.txt"
                                }),
                            },
                        ],
                    },
                ]));
                run_prerequisite_discovery_with_backend(
                    &self.registry,
                    root,
                    goal_id,
                    node_id,
                    failed_ticket_id,
                    &mut backend,
                    &mut |_| {},
                )
            }
        }

        struct ScriptedBash(String);
        impl ChatBackend for ScriptedBash {
            fn start_turn(
                &mut self,
                _: &str,
                _: &str,
                _: &[serde_json::Value],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: None,
                        name: "bash".to_owned(),
                        arguments: serde_json::json!({ "command": self.0 }),
                    }],
                })
            }

            fn continue_with_tool_results(
                &mut self,
                _: &[ToolResultMessage],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }

            fn continue_with_user_message(
                &mut self,
                _: &str,
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }
        }

        struct DynamicTouchFileWizard;
        impl WizardExecutor for DynamicTouchFileWizard {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, droska_protocol::ToolError> {
                let path = req.args["path"].as_str().unwrap();
                let mut backend = ScriptedBash(format!("touch -- {path}"));
                execute_single_shot_wizard_tool_with_backend(
                    req.cwd.unwrap(),
                    req,
                    &mut backend,
                    &mut |_| {},
                )
            }
        }

        struct PrereqCheckingVerifier;
        impl TicketVerifier for PrereqCheckingVerifier {
            fn verify_ticket(
                &self,
                root: &std::path::Path,
                ticket_id: &str,
            ) -> Result<VerificationOutcome, AgentError> {
                let root_str = root.to_string_lossy().into_owned();
                let ticket = match droska_tools::ticket::dispatch(
                    Role::Verifier,
                    &TicketAction::Get(TicketGetArgs {
                        root: root_str.clone(),
                        id: ticket_id.to_owned(),
                    }),
                )? {
                    TicketOutput::Get(t) => t,
                    other => unreachable!("unexpected Get: {other:?}"),
                };
                let target_path = ticket
                    .tool_call
                    .as_ref()
                    .and_then(|tc| tc.args["path"].as_str())
                    .unwrap_or("");
                let prereqs_ready =
                    root.join("prereq1.txt").exists() && root.join("prereq2.txt").exists();

                if target_path == "goal.txt" && !prereqs_ready {
                    let ticket = match droska_tools::ticket::dispatch(
                        Role::Verifier,
                        &TicketAction::RequestRevert(TicketRequestRevertArgs {
                            root: root_str,
                            id: ticket_id.to_owned(),
                            observed_outcome: "goal.txt created without prerequisites".to_owned(),
                            failure_hypothesis:
                                "prereq1.txt and prereq2.txt must be created before goal.txt"
                                    .to_owned(),
                        }),
                    )? {
                        TicketOutput::RequestRevert(t) => t,
                        other => unreachable!("unexpected RequestRevert: {other:?}"),
                    };
                    return Ok(VerificationOutcome::Reverted {
                        ticket,
                        revert_summary: "Missing prerequisites".to_owned(),
                        turns: 1,
                    });
                }

                assert!(root.join(target_path).exists());
                let ticket = match droska_tools::ticket::dispatch(
                    Role::Verifier,
                    &TicketAction::Keep(TicketKeepArgs {
                        root: root_str,
                        id: ticket_id.to_owned(),
                        observed_outcome: format!("{target_path} verified cleanly."),
                    }),
                )? {
                    TicketOutput::Keep(t) => t,
                    other => unreachable!("unexpected Keep: {other:?}"),
                };
                Ok(VerificationOutcome::Kept { ticket, turns: 1 })
            }
        }

        let dir = TempDir::new_git("mikado-full-autonomous");
        let root = dir.path.to_string_lossy().into_owned();
        let reg = Arc::new(ToolRegistry::with_builtin_tools(Some(Arc::new(
            DynamicTouchFileWizard,
        ))));
        let requester = Arc::new(AutonomousRequester {
            registry: Arc::clone(&reg),
        });
        let (app, handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            reg,
            Some(Arc::new(PrereqCheckingVerifier)),
            Some(requester),
        );

        let create_resp = post_mikado(
            &app,
            &MikadoRequest {
                role: Role::Human,
                action: MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                    root: root.clone(),
                    description: "Create goal.txt only after required prerequisite files exist."
                        .to_owned(),
                }),
            },
        )
        .await;
        let goal_id = match create_resp.result {
            MikadoResult::Ok {
                output: MikadoOutput::CreateGoal(g),
            } => g.goal_id,
            other => panic!("unexpected CreateGoal: {other:?}"),
        };

        let completed = wait_for_mikado_state(&app, &root, &goal_id, |state| {
            matches!(state, MikadoLoopState::Completed { .. })
        })
        .await;
        handle.abort();

        assert_eq!(
            completed.loop_state,
            MikadoLoopState::Completed {
                goal_id: goal_id.clone(),
            }
        );
        assert_eq!(completed.nodes.len(), 3);
        assert!(
            completed
                .nodes
                .iter()
                .all(|n| n.status == MikadoNodeStatus::Done)
        );
        let root_node = completed.nodes.iter().find(|n| n.id == goal_id).unwrap();
        assert_eq!(root_node.tickets.len(), 2);
        for child_id in &root_node.children {
            let child = completed.nodes.iter().find(|n| n.id == *child_id).unwrap();
            assert_eq!(child.tickets.len(), 1);
        }
        assert!(dir.path.join("prereq1.txt").exists());
        assert!(dir.path.join("prereq2.txt").exists());
        assert!(dir.path.join("goal.txt").exists());
        assert_eq!(droska_tools::ticket::worktree_status(&dir.path).unwrap(), "");
    }

    #[tokio::test]
    async fn mikado_goal_completes_end_to_end_via_mock_openai_endpoint() {
        use droska_protocol::{MikadoCreateGoalArgs, MikadoLoopState, MikadoNodeStatus};

        let dir = TempDir::new_git("mikado-mock-openai");
        let root = dir.path.to_string_lossy().into_owned();
        let repo_for_mock = dir.path.clone();

        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(payload): Json<serde_json::Value>| {
                let repo_path = repo_for_mock.clone();
                async move {
                    let tool_names: Vec<&str> = payload["tools"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|t| t["function"]["name"].as_str())
                        .collect();

                    let (call_id, name, arguments) = if tool_names.contains(&"ticket__touch_file") {
                        (
                            "call_req_1",
                            "ticket__touch_file",
                            serde_json::json!({
                                "ticket_subject": "Create AGENTS.md",
                                "ticket_rationale": "Attempt solving Mikado goal via touch_file.",
                                "ticket_predicted_outcome": "AGENTS.md exists and is empty.",
                                "path": "AGENTS.md"
                            })
                            .to_string(),
                        )
                    } else if tool_names.contains(&"keep") {
                        assert!(repo_path.join("AGENTS.md").exists());
                        (
                            "call_rev_1",
                            "keep",
                            serde_json::json!({
                                "observed_outcome": "AGENTS.md exists cleanly."
                            })
                            .to_string(),
                        )
                    } else {
                        (
                            "call_wiz_1",
                            "bash",
                            serde_json::json!({
                                "command": "touch -- AGENTS.md"
                            })
                            .to_string(),
                        )
                    };

                    Json(serde_json::json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": arguments,
                                    }
                                }]
                            }
                        }]
                    }))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mock_srv = tokio::spawn(async move {
            axum::serve(listener, mock_app).await.unwrap();
        });

        let runtime = build_agent_runtime(
            dir.path.clone(),
            Some(OpenAiConfig {
                api_base: format!("http://{addr}/v1"),
                model: "mock-openai".to_owned(),
                api_key: None,
            }),
        );
        let (app, loop_handle) = router_with_event_loop(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            runtime.registry,
            Some(runtime.verifier),
            Some(runtime.requester),
        );

        let create_resp = post_mikado(
            &app,
            &MikadoRequest {
                role: Role::Human,
                action: MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                    root: root.clone(),
                    description: "Create empty AGENTS.md in repository root.".to_owned(),
                }),
            },
        )
        .await;
        let goal_id = match create_resp.result {
            MikadoResult::Ok {
                output: MikadoOutput::CreateGoal(g),
            } => g.goal_id,
            other => panic!("unexpected CreateGoal: {other:?}"),
        };

        let completed = wait_for_mikado_state(&app, &root, &goal_id, |state| {
            matches!(state, MikadoLoopState::Completed { .. })
        })
        .await;
        loop_handle.abort();
        mock_srv.abort();

        assert_eq!(
            completed.loop_state,
            MikadoLoopState::Completed {
                goal_id: goal_id.clone(),
            }
        );
        assert_eq!(completed.nodes[0].status, MikadoNodeStatus::Done);
        assert_eq!(completed.nodes[0].tickets.len(), 1);
        assert_eq!(fs::read_to_string(dir.path.join("AGENTS.md")).unwrap(), "");
        assert_eq!(droska_tools::ticket::worktree_status(&dir.path).unwrap(), "");
    }

    #[tokio::test]
    async fn concurrent_create_goal_and_event_loop_polling_never_observes_dirty_worktree() {
        use std::sync::atomic::AtomicBool;

        use droska_agent::backend::{ChatBackend, ToolResultMessage};
        use droska_agent::error::AgentError;
        use droska_agent::executor::execute_single_shot_wizard_tool_with_backend;
        use droska_agent::requester::{
            MikadoRequester, PrerequisiteDiscoveryOutput, run_requester_with_backend,
        };
        use droska_agent::verifier::VerificationOutcome;
        use droska_infer::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
        use droska_protocol::{
            MikadoCreateGoalArgs, MikadoLoopState, MikadoNodeStatus, MikadoStartExperimentOutput,
        };

        struct OneShotRequesterBackend;
        impl ChatBackend for OneShotRequesterBackend {
            fn start_turn(
                &mut self,
                _: &str,
                _: &str,
                _: &[serde_json::Value],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: None,
                        name: "ticket__touch_file".to_owned(),
                        arguments: serde_json::json!({
                            "ticket_subject": "Create target.txt",
                            "ticket_rationale": "Solve goal under concurrent polling.",
                            "ticket_predicted_outcome": "target.txt exists cleanly.",
                            "path": "target.txt"
                        }),
                    }],
                })
            }

            fn continue_with_tool_results(
                &mut self,
                _: &[ToolResultMessage],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                unreachable!("unexpected follow-up requester turn")
            }

            fn continue_with_user_message(
                &mut self,
                _: &str,
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                unreachable!("unexpected follow-up requester turn")
            }
        }

        struct ScriptedBash;
        impl ChatBackend for ScriptedBash {
            fn start_turn(
                &mut self,
                _: &str,
                _: &str,
                _: &[serde_json::Value],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: None,
                    tool_calls: vec![InferToolCall {
                        id: None,
                        name: "bash".to_owned(),
                        arguments: serde_json::json!({ "command": "touch -- target.txt" }),
                    }],
                })
            }

            fn continue_with_tool_results(
                &mut self,
                _: &[ToolResultMessage],
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }

            fn continue_with_user_message(
                &mut self,
                _: &str,
                _: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                unreachable!("ScriptedBash is single-turn only")
            }
        }

        struct TouchWizard;
        impl WizardExecutor for TouchWizard {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, droska_protocol::ToolError> {
                execute_single_shot_wizard_tool_with_backend(
                    req.cwd.unwrap(),
                    req,
                    &mut ScriptedBash,
                    &mut |_| {},
                )
            }
        }

        struct DirectRequester {
            registry: Arc<ToolRegistry>,
        }
        impl MikadoRequester for DirectRequester {
            fn create_experiment_ticket(
                &self,
                root: &std::path::Path,
                goal_id: &str,
                node_id: &str,
            ) -> Result<MikadoStartExperimentOutput, AgentError> {
                run_requester_with_backend(
                    &self.registry,
                    root,
                    goal_id,
                    node_id,
                    &mut OneShotRequesterBackend,
                    &mut |_| {},
                )
            }

            fn discover_prerequisites(
                &self,
                _: &std::path::Path,
                _: &str,
                _: &str,
                _: &str,
            ) -> Result<PrerequisiteDiscoveryOutput, AgentError> {
                unreachable!("unexpected prerequisite discovery")
            }
        }

        struct KeepVerifier;
        impl TicketVerifier for KeepVerifier {
            fn verify_ticket(
                &self,
                root: &std::path::Path,
                ticket_id: &str,
            ) -> Result<VerificationOutcome, AgentError> {
                let ticket = match droska_tools::ticket::dispatch(
                    Role::Verifier,
                    &TicketAction::Keep(TicketKeepArgs {
                        root: root.to_string_lossy().into_owned(),
                        id: ticket_id.to_owned(),
                        observed_outcome: "target.txt created cleanly".to_owned(),
                    }),
                )? {
                    TicketOutput::Keep(t) => t,
                    other => unreachable!("unexpected Keep output: {other:?}"),
                };
                Ok(VerificationOutcome::Kept { ticket, turns: 1 })
            }
        }

        for iter in 0..8 {
            let dir = TempDir::new_git(&format!("concurrent-create-{iter}"));
            let root = dir.path.to_string_lossy().into_owned();
            let reg = Arc::new(ToolRegistry::with_builtin_tools(Some(Arc::new(
                TouchWizard,
            ))));
            let requester = Arc::new(DirectRequester {
                registry: Arc::clone(&reg),
            });
            let (app, loop_handle) = router_with_event_loop(
                dir.path.join("dist"),
                dir.path.clone(),
                None,
                reg,
                Some(Arc::new(KeepVerifier)),
                Some(requester),
            );

            let stop = Arc::new(AtomicBool::new(false));
            let mut pollers = Vec::new();
            for _ in 0..2 {
                let app_c = app.clone();
                let root_c = root.clone();
                let stop_c = Arc::clone(&stop);
                pollers.push(tokio::spawn(async move {
                    while !stop_c.load(Ordering::Relaxed) {
                        let mikado_resp = post_mikado(
                            &app_c,
                            &MikadoRequest {
                                role: Role::Human,
                                action: MikadoAction::List(droska_protocol::MikadoListArgs {
                                    root: root_c.clone(),
                                }),
                            },
                        )
                        .await;
                        assert!(matches!(mikado_resp.result, MikadoResult::Ok { .. }));
                        let ticket_resp = post_ticket(
                            &app_c,
                            &TicketRequest {
                                role: Role::Human,
                                action: TicketAction::List(TicketListArgs {
                                    root: root_c.clone(),
                                    status: None,
                                    subject: None,
                                    actor: None,
                                    query: None,
                                }),
                            },
                        )
                        .await;
                        assert!(matches!(ticket_resp.result, TicketResult::Ok { .. }));
                        tokio::task::yield_now().await;
                    }
                }));
            }

            let create_resp = post_mikado(
                &app,
                &MikadoRequest {
                    role: Role::Human,
                    action: MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                        root: root.clone(),
                        description: "Create target.txt cleanly.".to_owned(),
                    }),
                },
            )
            .await;
            let goal_id = match create_resp.result {
                MikadoResult::Ok {
                    output: MikadoOutput::CreateGoal(g),
                } => g.goal_id,
                other => panic!("iteration {iter} CreateGoal failed: {other:?}"),
            };

            let completed = wait_for_mikado_state(&app, &root, &goal_id, |state| {
                matches!(state, MikadoLoopState::Completed { .. })
            })
            .await;
            stop.store(true, Ordering::Relaxed);
            for p in pollers {
                p.await.unwrap();
            }
            loop_handle.abort();

            assert_eq!(completed.nodes[0].status, MikadoNodeStatus::Done);
            assert!(dir.path.join("target.txt").exists());
            assert_eq!(droska_tools::ticket::worktree_status(&dir.path).unwrap(), "");
        }
    }

    #[tokio::test]
    async fn localhost_guard_allows_loopback_and_rejects_foreign_headers() {
        type GuardCase = (
            &'static [(&'static str, &'static str)],
            &'static str,
            &'static str,
        );
        let dir = TempDir::new_git("localhost-guard");
        let dist_dir = dir.path.join("dist");
        std::fs::create_dir_all(&dist_dir).unwrap();
        std::fs::write(dist_dir.join("index.html"), "<!doctype html>").unwrap();
        let app = router(dist_dir, dir.path.clone(), None);

        let allowed_cases: &[GuardCase] = &[
            (&[], "GET", "/api/context"),
            (&[("host", "localhost:3000")], "GET", "/api/context"),
            (&[("host", "127.0.0.1:3000")], "GET", "/api/context"),
            (&[("host", "127.0.0.2:3000")], "GET", "/api/context"),
            (&[("host", "[::1]:3000")], "GET", "/api/context"),
            (&[("host", "LOCALHOST")], "GET", "/api/context"),
            (
                &[("origin", "http://localhost:3000")],
                "GET",
                "/api/context",
            ),
            (
                &[("origin", "http://127.0.0.1:8080")],
                "GET",
                "/api/context",
            ),
            (
                &[("origin", "https://[::1]:3000")],
                "GET",
                "/api/context",
            ),
            (&[("sec-fetch-site", "same-origin")], "GET", "/api/context"),
            (&[("sec-fetch-site", "same-site")], "GET", "/api/context"),
            (&[("sec-fetch-site", "none")], "GET", "/api/context"),
            (
                &[
                    ("host", "127.0.0.1:3000"),
                    ("sec-fetch-site", "cross-site"),
                    ("sec-fetch-mode", "navigate"),
                    ("sec-fetch-dest", "document"),
                ],
                "GET",
                "/",
            ),
            (
                &[
                    ("host", "127.0.0.1:3000"),
                    ("sec-fetch-site", "cross-site"),
                    ("sec-fetch-mode", "navigate"),
                    ("sec-fetch-dest", "document"),
                ],
                "HEAD",
                "/",
            ),
        ];

        for (headers, method, uri) in allowed_cases {
            let mut builder = axum::http::Request::builder().method(*method).uri(*uri);
            for (k, v) in *headers {
                builder = builder.header(*k, *v);
            }
            let resp = app
                .clone()
                .oneshot(builder.body(axum::body::Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "expected 200 for {method} {uri} with {headers:?}"
            );
        }

        let denied_cases: &[GuardCase] = &[
            (&[("host", "evil.com")], "GET", "/api/context"),
            (&[("host", "localhost.evil.com")], "GET", "/api/context"),
            (&[("host", "127.0.0.1.evil.com:3000")], "GET", "/api/context"),
            (&[("host", "[::1]evil")], "GET", "/api/context"),
            (&[("origin", "https://evil.com")], "GET", "/api/context"),
            (&[("origin", "null")], "GET", "/api/context"),
            (
                &[("origin", "http://localhost@evil.com")],
                "GET",
                "/api/context",
            ),
            (
                &[("origin", "http://localhost:3000/path")],
                "GET",
                "/api/context",
            ),
            (&[("sec-fetch-site", "cross-site")], "GET", "/api/context"),
            (
                &[
                    ("sec-fetch-site", "cross-site"),
                    ("sec-fetch-mode", "navigate"),
                    ("sec-fetch-dest", "document"),
                ],
                "GET",
                "/api/context",
            ),
            (
                &[
                    ("sec-fetch-site", "cross-site"),
                    ("sec-fetch-mode", "navigate"),
                    ("sec-fetch-dest", "iframe"),
                ],
                "GET",
                "/",
            ),
            (
                &[
                    ("sec-fetch-site", "cross-site"),
                    ("sec-fetch-mode", "cors"),
                    ("sec-fetch-dest", "empty"),
                ],
                "GET",
                "/",
            ),
            (&[("host", "evil.com")], "POST", "/api/tools/invoke"),
            (&[("origin", "https://evil.com")], "POST", "/api/tools/invoke"),
            (
                &[("sec-fetch-site", "cross-site")],
                "POST",
                "/api/tools/invoke",
            ),
            (
                &[
                    ("sec-fetch-site", "cross-site"),
                    ("sec-fetch-mode", "navigate"),
                    ("sec-fetch-dest", "document"),
                ],
                "POST",
                "/api/tools/invoke",
            ),
        ];

        for (headers, method, uri) in denied_cases {
            let mut builder = axum::http::Request::builder().method(*method).uri(*uri);
            for (k, v) in *headers {
                builder = builder.header(*k, *v);
            }
            if *method == "POST" {
                builder = builder.header(header::CONTENT_TYPE, "application/json");
            }
            let body = if *method == "POST" {
                axum::body::Body::from(r#"{"role":"human","call":{"tool":"list_dir","args":{}}}"#)
            } else {
                axum::body::Body::empty()
            };
            let resp = app
                .clone()
                .oneshot(builder.body(body).unwrap())
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "expected 403 for {method} {uri} with {headers:?}"
            );
        }
    }

    #[tokio::test]
    async fn eval_api_routes_list_and_return_run_detail() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "droska_eval_api_{}_{}",
            std::process::id(),
            nanos
        ));
        let run_dir = dir
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("smoke");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::write(
            run_dir.join("manifest.json"),
            serde_json::json!({
                "run_name": "smoke",
                "benchmark": "humaneval",
                "target": "model=test",
                "jobs": 1,
                "tasks": [{ "task_id": "HumanEval/0", "entry_point": "fn0" }]
            })
            .to_string(),
        )
        .unwrap();

        let app = router(dir.clone(), dir.clone(), None);
        let list_resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/eval/runs")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let list_bytes = http_body_util::BodyExt::collect(list_resp.into_body())
            .await
            .unwrap()
            .to_bytes();
        let list_json: droska_protocol::EvalRunsList =
            serde_json::from_slice(&list_bytes).unwrap();
        assert_eq!(list_json.runs.len(), 1);
        assert_eq!(list_json.runs[0].run_name, "smoke");

        let detail_resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/eval/runs/humaneval/smoke")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(detail_resp.status(), StatusCode::OK);
        let detail_bytes = http_body_util::BodyExt::collect(detail_resp.into_body())
            .await
            .unwrap()
            .to_bytes();
        let detail_json: droska_protocol::EvalRunDetail =
            serde_json::from_slice(&detail_bytes).unwrap();
        assert_eq!(detail_json.challenges.len(), 1);
        assert_eq!(detail_json.challenges[0].task_id, "HumanEval/0");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn bind_loopback_from_skips_occupied_port() {
        let busy = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let busy_port = busy.local_addr().unwrap().port();
        let (_listener, addr) = bind_loopback_from(busy_port).await.unwrap();
        assert_ne!(addr.port(), busy_port);
    }
}
