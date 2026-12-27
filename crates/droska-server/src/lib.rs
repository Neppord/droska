mod chat_ui_tools;

pub use droska_loop::{
    AgentRuntime, DroskaEventLoop, LoopTick, build_agent_runtime, build_local_qwen4_runtime,
    build_pi_agent_runtime, build_remote_qwen4_runtime,
};

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use droska_agent::backend::BackendProvider;
use droska_agent::chat::ChatMessage;
use droska_agent::requester::MikadoRequester;
use droska_agent::verifier::TicketVerifier;
use droska_protocol::{
    ChatMessageRole, ChatToolTrace, ChatTurn, MikadoAction, MikadoOutput, Role, TicketAction,
    TicketOutput, ToolCatalog,
};
use droska_tools::{ToolRegistry, WizardProgressEvent};
use droska_ui_proto::{
    AppContext, ChatJobState, ChatJobStatus, ChatRequest, CursorActionsJobState,
    CursorActionsJobStatus, CursorActionsRequest, CursorInterviewJobState,
    CursorInterviewJobStatus, CursorInterviewRequest, CursorToolSuggestion, MikadoExecutionStatus,
    MikadoRequest, MikadoResponse, MikadoResult, TicketExecutionStatus, TicketRequest,
    TicketResponse, TicketResult, ToolJobRequest, ToolJobState, ToolJobStatus,
};
use serde::Deserialize;
use tower_http::services::{ServeDir, ServeFile};

const MAX_CHAT_SESSIONS: usize = 16;
const MAX_INTERVIEW_SESSIONS: usize = 16;
const MAX_CPU_BUSY_PCT_FOR_CURSOR_ACTIONS: f32 = 55.0;
const CPU_SAMPLE_INTERVAL: Duration = Duration::from_millis(150);
const MAX_CURSOR_FILE_READ_BYTES: usize = 512 * 1024;
const MAX_TOOL_JOB_LOG_ENTRIES: usize = 200;
static NEXT_CHAT_JOB_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_CURSOR_ACTIONS_JOB_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_CURSOR_INTERVIEW_JOB_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_CURSOR_INTERVIEW_SESSION_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_TOOL_JOB_ID: AtomicU64 = AtomicU64::new(1);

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

#[derive(Default)]
struct ChatSessionStore {
    sessions: HashMap<String, Vec<ChatMessage>>,
    lru_order: VecDeque<String>,
}

impl ChatSessionStore {
    fn get_cloned(&mut self, session_id: &str) -> Option<Vec<ChatMessage>> {
        let history = self.sessions.get(session_id)?.clone();
        self.touch(session_id);
        Some(history)
    }

    fn commit_turn(
        &mut self,
        session_id: &str,
        fallback_prior: &[ChatTurn],
        history_delta: Vec<ChatMessage>,
    ) {
        if let Some(existing) = self.sessions.get_mut(session_id) {
            existing.extend(history_delta);
        } else {
            let mut history = chat_turns_to_messages(fallback_prior);
            history.extend(history_delta);
            self.sessions.insert(session_id.to_owned(), history);
        }
        self.touch(session_id);
        self.evict_overflow();
    }

    fn remove(&mut self, session_id: &str) -> bool {
        if let Some(pos) = self.lru_order.iter().position(|id| id == session_id) {
            self.lru_order.remove(pos);
        }
        self.sessions.remove(session_id).is_some()
    }

    fn touch(&mut self, session_id: &str) {
        if let Some(pos) = self.lru_order.iter().position(|id| id == session_id) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(session_id.to_owned());
    }

    fn evict_overflow(&mut self) {
        while self.sessions.len() > MAX_CHAT_SESSIONS {
            let Some(oldest) = self.lru_order.pop_front() else {
                break;
            };
            self.sessions.remove(&oldest);
        }
    }
}

fn chat_turns_to_messages(turns: &[ChatTurn]) -> Vec<ChatMessage> {
    turns
        .iter()
        .map(|turn| match turn.role {
            ChatMessageRole::User => ChatMessage::user(turn.content.clone()),
            ChatMessageRole::Assistant => {
                ChatMessage::assistant(Some(turn.content.clone()), None, Vec::new())
            }
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewMode {
    Answer,
    Thinking,
    XmlToolCall,
    OpenAiToolCallLine,
}

#[derive(Debug)]
struct ChatPreviewAccumulator {
    mode: PreviewMode,
    pending: String,
    at_line_start: bool,
}

impl Default for ChatPreviewAccumulator {
    fn default() -> Self {
        Self {
            mode: PreviewMode::Answer,
            pending: String::new(),
            at_line_start: true,
        }
    }
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const OPENAI_TOOL_CALL_PREFIX: &str = "[tool_call]";

fn push_trimmed_start(dst: &mut String, chunk: &str) {
    if dst.is_empty() {
        dst.push_str(chunk.trim_start_matches(['\r', '\n']));
    } else {
        dst.push_str(chunk);
    }
}

fn find_line_start_marker(haystack: &str, needle: &str, at_line_start: bool) -> Option<usize> {
    if at_line_start && haystack.starts_with(needle) {
        return Some(0);
    }
    let mut offset = 0;
    while let Some(nl) = haystack[offset..].find('\n') {
        let line_start = offset + nl + 1;
        if haystack[line_start..].starts_with(needle) {
            return Some(line_start);
        }
        offset = line_start;
    }
    None
}

fn partial_tag_suffix_len(
    haystack: &str,
    tag: &str,
    require_line_start: bool,
    at_line_start: bool,
) -> usize {
    let max_len = haystack.len().min(tag.len().saturating_sub(1));
    let bytes = haystack.as_bytes();
    let tag_bytes = tag.as_bytes();
    for len in (1..=max_len).rev() {
        let start = bytes.len() - len;
        if require_line_start
            && !(start == 0 && at_line_start)
            && !(start > 0 && bytes[start - 1] == b'\n')
        {
            continue;
        }
        if bytes[start..] == tag_bytes[..len] {
            return len;
        }
    }
    0
}

impl ChatPreviewAccumulator {
    fn reset(&mut self, starts_in_thinking: bool) {
        self.mode = if starts_in_thinking {
            PreviewMode::Thinking
        } else {
            PreviewMode::Answer
        };
        self.pending.clear();
        self.at_line_start = true;
    }

    fn push_chunk(
        &mut self,
        chunk: &str,
        thinking_preview: &mut String,
        stream_preview: &mut String,
    ) {
        if chunk.is_empty() {
            return;
        }
        self.pending.push_str(chunk);

        loop {
            match self.mode {
                PreviewMode::Thinking => {
                    if let Some(pos) = self.pending.find(THINK_CLOSE) {
                        push_trimmed_start(thinking_preview, &self.pending[..pos]);
                        while thinking_preview.ends_with(['\r', '\n']) {
                            thinking_preview.pop();
                        }
                        self.pending.drain(..pos + THINK_CLOSE.len());
                        self.mode = PreviewMode::Answer;
                        self.at_line_start = true;
                        continue;
                    }
                    let keep = partial_tag_suffix_len(&self.pending, THINK_CLOSE, false, false);
                    let safe_end = self.pending.len() - keep;
                    if safe_end > 0 {
                        push_trimmed_start(thinking_preview, &self.pending[..safe_end]);
                        self.pending.drain(..safe_end);
                    }
                    break;
                }
                PreviewMode::XmlToolCall => {
                    if let Some(pos) = self.pending.find(TOOL_CALL_CLOSE) {
                        self.pending.drain(..pos + TOOL_CALL_CLOSE.len());
                        self.mode = PreviewMode::Answer;
                        self.at_line_start = true;
                        continue;
                    }
                    let keep =
                        partial_tag_suffix_len(&self.pending, TOOL_CALL_CLOSE, false, false);
                    let discard_end = self.pending.len() - keep;
                    if discard_end > 0 {
                        self.pending.drain(..discard_end);
                    }
                    break;
                }
                PreviewMode::OpenAiToolCallLine => {
                    if let Some(pos) = self.pending.find('\n') {
                        self.pending.drain(..pos + 1);
                        self.mode = PreviewMode::Answer;
                        self.at_line_start = true;
                        continue;
                    }
                    self.pending.clear();
                    break;
                }
                PreviewMode::Answer => {
                    let next_think = self
                        .pending
                        .find(THINK_OPEN)
                        .map(|pos| (pos, PreviewMode::Thinking, THINK_OPEN.len()));
                    let next_xml_tool = self
                        .pending
                        .find(TOOL_CALL_OPEN)
                        .map(|pos| (pos, PreviewMode::XmlToolCall, TOOL_CALL_OPEN.len()));
                    let next_openai_tool = find_line_start_marker(
                        &self.pending,
                        OPENAI_TOOL_CALL_PREFIX,
                        self.at_line_start,
                    )
                    .map(|pos| {
                        (
                            pos,
                            PreviewMode::OpenAiToolCallLine,
                            OPENAI_TOOL_CALL_PREFIX.len(),
                        )
                    });

                    let earliest = [next_think, next_xml_tool, next_openai_tool]
                        .into_iter()
                        .flatten()
                        .min_by_key(|(pos, _, _)| *pos);

                    if let Some((pos, next_mode, marker_len)) = earliest {
                        if pos > 0 {
                            let visible = &self.pending[..pos];
                            self.at_line_start = visible.ends_with('\n');
                            push_trimmed_start(stream_preview, visible);
                        }
                        self.pending.drain(..pos + marker_len);
                        self.mode = next_mode;
                        continue;
                    }

                    let keep = partial_tag_suffix_len(&self.pending, THINK_OPEN, false, false)
                        .max(partial_tag_suffix_len(
                            &self.pending,
                            TOOL_CALL_OPEN,
                            false,
                            false,
                        ))
                        .max(partial_tag_suffix_len(
                            &self.pending,
                            OPENAI_TOOL_CALL_PREFIX,
                            true,
                            self.at_line_start,
                        ));
                    let safe_end = self.pending.len() - keep;
                    if safe_end > 0 {
                        let visible = &self.pending[..safe_end];
                        self.at_line_start = visible.ends_with('\n');
                        push_trimmed_start(stream_preview, visible);
                        self.pending.drain(..safe_end);
                    }
                    break;
                }
            }
        }
    }
}

struct CursorActionsJob {
    started_at: Instant,
    cancelled: AtomicBool,
    status: Mutex<CursorActionsJobStatus>,
}

impl CursorActionsJob {
    fn snapshot(&self) -> CursorActionsJobStatus {
        let mut status = self
            .status
            .lock()
            .expect("cursor actions job lock poisoned")
            .clone();
        status.elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        status
    }
}

type CursorActionsJobStore = Arc<Mutex<HashMap<String, Arc<CursorActionsJob>>>>;

struct CursorInterviewJob {
    started_at: Instant,
    cancelled: AtomicBool,
    status: Mutex<CursorInterviewJobStatus>,
}

impl CursorInterviewJob {
    fn snapshot(&self) -> CursorInterviewJobStatus {
        let mut status = self
            .status
            .lock()
            .expect("cursor interview job lock poisoned")
            .clone();
        status.elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        status
    }
}

type CursorInterviewJobStore = Arc<Mutex<HashMap<String, Arc<CursorInterviewJob>>>>;

struct ToolJob {
    started_at: Instant,
    status: Mutex<ToolJobStatus>,
}

impl ToolJob {
    fn snapshot(&self) -> ToolJobStatus {
        let mut status = self.status.lock().expect("tool job lock poisoned").clone();
        status.elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        status
    }
}

type ToolJobStore = Arc<Mutex<HashMap<String, Arc<ToolJob>>>>;

#[derive(Clone)]
struct CursorInterviewSession {
    suggestion: CursorToolSuggestion,
    target_tool: String,
    is_write: bool,
    file_path: String,
    line: usize,
    col: usize,
    code_context: String,
    history: Vec<ChatMessage>,
}

#[derive(Default)]
struct CursorInterviewSessionStore {
    sessions: HashMap<String, CursorInterviewSession>,
    lru_order: VecDeque<String>,
}

impl CursorInterviewSessionStore {
    fn get_cloned(&mut self, session_id: &str) -> Option<CursorInterviewSession> {
        let sess = self.sessions.get(session_id)?.clone();
        self.touch(session_id);
        Some(sess)
    }

    fn insert(&mut self, session_id: String, session: CursorInterviewSession) {
        self.sessions.insert(session_id.clone(), session);
        self.touch(&session_id);
        while self.sessions.len() > MAX_INTERVIEW_SESSIONS {
            let Some(oldest) = self.lru_order.pop_front() else {
                break;
            };
            self.sessions.remove(&oldest);
        }
    }

    fn append_history(&mut self, session_id: &str, delta: Vec<ChatMessage>) {
        if let Some(sess) = self.sessions.get_mut(session_id) {
            sess.history.extend(delta);
            self.touch(session_id);
        }
    }

    fn remove(&mut self, session_id: &str) -> bool {
        if let Some(pos) = self.lru_order.iter().position(|id| id == session_id) {
            self.lru_order.remove(pos);
        }
        self.sessions.remove(session_id).is_some()
    }

    fn touch(&mut self, session_id: &str) {
        if let Some(pos) = self.lru_order.iter().position(|id| id == session_id) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(session_id.to_owned());
    }
}

fn parse_proc_stat_cpu_totals(raw: &str) -> Option<(u64, u64)> {
    let first = raw.lines().find(|l| l.starts_with("cpu "))?;
    let nums: Vec<u64> = first
        .split_whitespace()
        .skip(1)
        .filter_map(|s| s.parse::<u64>().ok())
        .collect();
    if nums.len() < 4 {
        return None;
    }
    let idle = nums[3].saturating_add(*nums.get(4).unwrap_or(&0));
    let total: u64 = nums.iter().copied().sum();
    Some((idle, total))
}

fn cpu_busy_pct_from_samples(a: (u64, u64), b: (u64, u64)) -> Option<f32> {
    let total_delta = b.1.checked_sub(a.1)?;
    if total_delta == 0 {
        return None;
    }
    let idle_delta = b.0.saturating_sub(a.0).min(total_delta);
    let busy = (total_delta - idle_delta) as f32;
    Some((busy / total_delta as f32) * 100.0)
}

fn sample_host_cpu_busy_pct(interval: Duration) -> Option<f32> {
    let first_raw = std::fs::read_to_string("/proc/stat").ok()?;
    let first = parse_proc_stat_cpu_totals(&first_raw)?;
    std::thread::sleep(interval);
    let second_raw = std::fs::read_to_string("/proc/stat").ok()?;
    let second = parse_proc_stat_cpu_totals(&second_raw)?;
    cpu_busy_pct_from_samples(first, second)
}

#[derive(Clone)]
struct AppState {
    initial_dir: PathBuf,
    home_dir: Option<PathBuf>,
    registry: Arc<ToolRegistry>,
    event_loop: Arc<DroskaEventLoop>,
    chat_provider: Option<BackendProvider>,
    chat_jobs: ChatJobStore,
    chat_sessions: Arc<Mutex<ChatSessionStore>>,
    cursor_actions_jobs: CursorActionsJobStore,
    cursor_interview_jobs: CursorInterviewJobStore,
    cursor_interview_sessions: Arc<Mutex<CursorInterviewSessionStore>>,
    tool_jobs: ToolJobStore,
}

fn is_droska_busy(state: &AppState) -> bool {
    if state.event_loop.is_busy() {
        return true;
    }
    let chat_running = state
        .chat_jobs
        .lock()
        .expect("chat jobs lock poisoned")
        .values()
        .any(|job| {
            job.status
                .lock()
                .expect("chat job lock poisoned")
                .state
                == ChatJobState::Running
        });
    if chat_running {
        return true;
    }
    let interview_running = state
        .cursor_interview_jobs
        .lock()
        .expect("cursor interview jobs lock poisoned")
        .values()
        .any(|job| {
            job.status
                .lock()
                .expect("cursor interview job lock poisoned")
                .state
                == CursorInterviewJobState::Running
        });
    if interview_running {
        return true;
    }
    state
        .tool_jobs
        .lock()
        .expect("tool jobs lock poisoned")
        .values()
        .any(|job| {
            job.status
                .lock()
                .expect("tool job lock poisoned")
                .state
                == ToolJobState::Running
        })
}

fn cancel_running_cursor_actions_jobs(state: &AppState) {
    let jobs = state
        .cursor_actions_jobs
        .lock()
        .expect("cursor actions jobs lock poisoned");
    for job in jobs.values() {
        let mut status = job
            .status
            .lock()
            .expect("cursor actions job lock poisoned");
        if status.state == CursorActionsJobState::Running {
            job.cancelled.store(true, Ordering::Release);
            status.state = CursorActionsJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
        }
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
    droska_loop::load_repo_wizards(&registry, &initial_dir);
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
        chat_sessions: Arc::new(Mutex::new(ChatSessionStore::default())),
        cursor_actions_jobs: Arc::new(Mutex::new(HashMap::new())),
        cursor_interview_jobs: Arc::new(Mutex::new(HashMap::new())),
        cursor_interview_sessions: Arc::new(Mutex::new(CursorInterviewSessionStore::default())),
        tool_jobs: Arc::new(Mutex::new(HashMap::new())),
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
        chat_sessions: Arc::new(Mutex::new(ChatSessionStore::default())),
        cursor_actions_jobs: Arc::new(Mutex::new(HashMap::new())),
        cursor_interview_jobs: Arc::new(Mutex::new(HashMap::new())),
        cursor_interview_sessions: Arc::new(Mutex::new(CursorInterviewSessionStore::default())),
        tool_jobs: Arc::new(Mutex::new(HashMap::new())),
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
        .route("/api/chat/session/{id}", delete(delete_chat_session))
        .route("/api/chat/{id}", get(get_chat_status).delete(cancel_chat))
        .route("/api/cursor-actions", post(handle_cursor_actions))
        .route(
            "/api/cursor-actions/interview",
            post(handle_cursor_interview),
        )
        .route(
            "/api/cursor-actions/interview/session/{id}",
            delete(delete_cursor_interview_session),
        )
        .route(
            "/api/cursor-actions/interview/{id}",
            get(get_cursor_interview_status).delete(cancel_cursor_interview),
        )
        .route(
            "/api/cursor-actions/{id}",
            get(get_cursor_actions_status).delete(cancel_cursor_actions),
        )
        .route("/api/tools", get(list_tools))
        .route("/api/tools/invoke", post(invoke_tool))
        .route("/api/tools/jobs", post(start_tool_job))
        .route("/api/tools/jobs/{id}", get(get_tool_job_status))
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
        .route(
            "/api/eval/runs/{benchmark}/{run_name}/logs/{slug}/transcripts",
            get(get_eval_transcripts_handler),
        )
        .fallback_service(static_files)
        .layer(middleware::from_fn(localhost_guard))
        .with_state(state)
}

#[derive(Deserialize)]
struct ToolsQuery {
    role: Option<Role>,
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

    let session_id = req.session_id.filter(|s| !s.trim().is_empty());

    let job_id = format!("chat-{}", NEXT_CHAT_JOB_ID.fetch_add(1, Ordering::Relaxed));
    let initial_status = ChatJobStatus {
        id: job_id.clone(),
        state: ChatJobState::Running,
        phase: "Starting…".to_owned(),
        elapsed_ms: 0,
        thinking_preview: String::new(),
        stream_preview: String::new(),
        tool_calls: Vec::<ChatToolTrace>::new(),
        ui_actions: Vec::new(),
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
    let chat_sessions = Arc::clone(&state.chat_sessions);
    let messages = req.messages;
    let job_for_task = Arc::clone(&job);

    tokio::task::spawn_blocking(move || {
        use droska_agent::chat::{
            ChatProgressEvent, run_ephemeral_chat_session_with_progress,
            run_ephemeral_chat_with_progress,
        };

        let is_cancelled = || job_for_task.cancelled.load(Ordering::Acquire);
        let mut preview = ChatPreviewAccumulator::default();
        let mut on_event = |event: ChatProgressEvent| {
            let mut status = job_for_task.status.lock().expect("chat job lock poisoned");
            if status.state != ChatJobState::Running {
                return;
            }
            match event {
                ChatProgressEvent::Phase(phase) => status.phase = phase,
                ChatProgressEvent::TurnStart { starts_in_thinking } => {
                    preview.reset(starts_in_thinking);
                    status.thinking_preview.clear();
                    status.stream_preview.clear();
                }
                ChatProgressEvent::Chunk(chunk) => {
                    let status = &mut *status;
                    preview.push_chunk(
                        &chunk,
                        &mut status.thinking_preview,
                        &mut status.stream_preview,
                    );
                }
                ChatProgressEvent::ToolCall(trace) => status.tool_calls.push(trace),
                ChatProgressEvent::UiAction(action) => status.ui_actions.push(action),
            }
        };

        let ui_tools = chat_ui_tools::WebChatUiTools::new(root.clone());

        let stored_history = session_id.as_deref().and_then(|sid| {
            chat_sessions
                .lock()
                .expect("chat sessions lock poisoned")
                .get_cloned(sid)
        });
        let latest_user = messages
            .last()
            .filter(|m| m.role == ChatMessageRole::User && !m.content.trim().is_empty());

        let result = match (&stored_history, latest_user) {
            (Some(history), Some(latest)) => run_ephemeral_chat_session_with_progress(
                &provider,
                &registry,
                &root,
                history,
                &latest.content,
                Some(&ui_tools),
                &is_cancelled,
                &mut on_event,
            ),
            _ => run_ephemeral_chat_with_progress(
                &provider,
                &registry,
                &root,
                &messages,
                Some(&ui_tools),
                &is_cancelled,
                &mut on_event,
            ),
        };

        let mut status = job_for_task.status.lock().expect("chat job lock poisoned");
        if job_for_task.cancelled.load(Ordering::Acquire) {
            status.state = ChatJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
            return;
        }
        match result {
            Ok(resp) => {
                if let Some(sid) = session_id.as_deref() {
                    let prior_turns = &messages[..messages.len().saturating_sub(1)];
                    chat_sessions
                        .lock()
                        .expect("chat sessions lock poisoned")
                        .commit_turn(sid, prior_turns, resp.history_delta);
                }
                status.state = ChatJobState::Done;
                status.phase = "Done".to_owned();
                status.tool_calls = resp.tool_calls;
                status.ui_actions = resp.ui_actions;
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

async fn delete_chat_session(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> StatusCode {
    state
        .chat_sessions
        .lock()
        .expect("chat sessions lock poisoned")
        .remove(&id);
    StatusCode::NO_CONTENT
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
    job.cancelled.store(true, Ordering::Release);
    {
        let mut status = job.status.lock().expect("chat job lock poisoned");
        if status.state == ChatJobState::Running {
            status.state = ChatJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
        }
    }
    Ok(Json(job.snapshot()))
}

fn load_cursor_file_content(
    root: &std::path::Path,
    file_path: &str,
    supplied: Option<String>,
) -> String {
    if let Some(content) = supplied {
        return content;
    }
    let resolved = {
        let p = std::path::Path::new(file_path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            root.join(p)
        }
    };
    let Ok(bytes) = std::fs::read(&resolved) else {
        return String::new();
    };
    let slice = if bytes.len() > MAX_CURSOR_FILE_READ_BYTES {
        let mut end = MAX_CURSOR_FILE_READ_BYTES;
        while end > 0 && (bytes[end] & 0xC0) == 0x80 {
            end -= 1;
        }
        &bytes[..end]
    } else {
        &bytes[..]
    };
    String::from_utf8_lossy(slice).into_owned()
}

async fn handle_cursor_actions(
    State(state): State<AppState>,
    Json(req): Json<CursorActionsRequest>,
) -> Json<CursorActionsJobStatus> {
    let Some(provider) = state.chat_provider.clone() else {
        let (lang, _) = droska_agent::cursor_actions::candidate_tools_for_file(
            &state.registry,
            &req.file_path,
        );
        return Json(CursorActionsJobStatus {
            id: String::new(),
            state: CursorActionsJobState::Done,
            phase: "Done".to_owned(),
            elapsed_ms: 0,
            language: lang.map(str::to_owned),
            symbol: None,
            cpu_busy_pct: None,
            note: Some("LLM backend unavailable in dashboard-only mode".to_owned()),
            suggestions: Vec::new(),
            error: None,
        });
    };

    let (language, candidates) =
        droska_agent::cursor_actions::candidate_tools_for_file(&state.registry, &req.file_path);
    if candidates.is_empty() {
        return Json(CursorActionsJobStatus {
            id: String::new(),
            state: CursorActionsJobState::Done,
            phase: "Done".to_owned(),
            elapsed_ms: 0,
            language: language.map(str::to_owned),
            symbol: None,
            cpu_busy_pct: None,
            note: None,
            suggestions: Vec::new(),
            error: None,
        });
    }

    if is_droska_busy(&state) {
        return Json(CursorActionsJobStatus {
            id: String::new(),
            state: CursorActionsJobState::DeferredBusy,
            phase: "Deferred".to_owned(),
            elapsed_ms: 0,
            language: language.map(str::to_owned),
            symbol: None,
            cpu_busy_pct: None,
            note: Some("Agent busy — waiting for CPU to be free…".to_owned()),
            suggestions: Vec::new(),
            error: None,
        });
    }

    cancel_running_cursor_actions_jobs(&state);

    let job_id = format!(
        "ca-{}",
        NEXT_CURSOR_ACTIONS_JOB_ID.fetch_add(1, Ordering::Relaxed)
    );
    let initial_status = CursorActionsJobStatus {
        id: job_id.clone(),
        state: CursorActionsJobState::Running,
        phase: "Checking CPU…".to_owned(),
        elapsed_ms: 0,
        language: language.map(str::to_owned),
        symbol: None,
        cpu_busy_pct: None,
        note: None,
        suggestions: Vec::new(),
        error: None,
    };
    let job = Arc::new(CursorActionsJob {
        started_at: Instant::now(),
        cancelled: AtomicBool::new(false),
        status: Mutex::new(initial_status.clone()),
    });
    state
        .cursor_actions_jobs
        .lock()
        .expect("cursor actions jobs lock poisoned")
        .insert(job_id.clone(), Arc::clone(&job));

    let state_for_task = state.clone();
    let job_for_task = Arc::clone(&job);
    tokio::task::spawn_blocking(move || {
        let cpu_pct = sample_host_cpu_busy_pct(CPU_SAMPLE_INTERVAL);
        if job_for_task.cancelled.load(Ordering::Acquire) {
            let mut status = job_for_task
                .status
                .lock()
                .expect("cursor actions job lock poisoned");
            status.state = CursorActionsJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
            return;
        }
        if let Some(pct) = cpu_pct
            && pct > MAX_CPU_BUSY_PCT_FOR_CURSOR_ACTIONS
        {
            let rounded = pct.round().clamp(0.0, 100.0) as u8;
            let mut status = job_for_task
                .status
                .lock()
                .expect("cursor actions job lock poisoned");
            status.state = CursorActionsJobState::DeferredBusy;
            status.phase = "Deferred".to_owned();
            status.cpu_busy_pct = Some(rounded);
            status.note = Some(format!(
                "CPU busy ({rounded}%) — waiting before analyzing cursor…"
            ));
            return;
        }
        if is_droska_busy(&state_for_task) {
            let mut status = job_for_task
                .status
                .lock()
                .expect("cursor actions job lock poisoned");
            status.state = CursorActionsJobState::DeferredBusy;
            status.phase = "Deferred".to_owned();
            status.cpu_busy_pct = cpu_pct.map(|p| p.round().clamp(0.0, 100.0) as u8);
            status.note = Some("Agent busy — waiting for CPU to be free…".to_owned());
            return;
        }

        {
            let mut status = job_for_task
                .status
                .lock()
                .expect("cursor actions job lock poisoned");
            status.cpu_busy_pct = cpu_pct.map(|p| p.round().clamp(0.0, 100.0) as u8);
            status.phase = "Analyzing cursor…".to_owned();
        }

        let root = state_for_task.initial_dir.clone();
        let content = load_cursor_file_content(&root, &req.file_path, req.content);
        let sel_end = match (req.selection_end_line, req.selection_end_col) {
            (Some(l), Some(c)) => Some((l, c)),
            _ => None,
        };
        let res = droska_agent::cursor_actions::suggest_cursor_actions(
            &provider,
            &state_for_task.registry,
            &root,
            &req.file_path,
            req.line,
            req.col,
            sel_end,
            &content,
        );

        let mut status = job_for_task
            .status
            .lock()
            .expect("cursor actions job lock poisoned");
        if job_for_task.cancelled.load(Ordering::Acquire) {
            status.state = CursorActionsJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
            return;
        }
        match res {
            Ok(outcome) => {
                status.state = CursorActionsJobState::Done;
                status.phase = "Done".to_owned();
                status.language = outcome.language;
                status.symbol = outcome.symbol;
                status.suggestions = outcome.suggestions;
            }
            Err(err) => {
                status.state = CursorActionsJobState::Error;
                status.phase = "Error".to_owned();
                status.error = Some(err.to_string());
            }
        }
    });

    Json(initial_status)
}

async fn get_cursor_actions_status(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<CursorActionsJobStatus>, StatusCode> {
    let job = state
        .cursor_actions_jobs
        .lock()
        .expect("cursor actions jobs lock poisoned")
        .get(&id)
        .cloned()
        .ok_or(StatusCode::NOT_FOUND)?;
    let snapshot = job.snapshot();
    if snapshot.state != CursorActionsJobState::Running {
        state
            .cursor_actions_jobs
            .lock()
            .expect("cursor actions jobs lock poisoned")
            .remove(&id);
    }
    Ok(Json(snapshot))
}

async fn cancel_cursor_actions(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<CursorActionsJobStatus>, StatusCode> {
    let job = state
        .cursor_actions_jobs
        .lock()
        .expect("cursor actions jobs lock poisoned")
        .remove(&id)
        .ok_or(StatusCode::NOT_FOUND)?;
    job.cancelled.store(true, Ordering::Release);
    {
        let mut status = job
            .status
            .lock()
            .expect("cursor actions job lock poisoned");
        if status.state == CursorActionsJobState::Running {
            status.state = CursorActionsJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
        }
    }
    Ok(Json(job.snapshot()))
}

async fn handle_cursor_interview(
    State(state): State<AppState>,
    Json(req): Json<CursorInterviewRequest>,
) -> Result<Json<CursorInterviewJobStatus>, (StatusCode, String)> {
    let Some(provider) = state.chat_provider.clone() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "chat backend is not available in dashboard-only mode".to_owned(),
        ));
    };

    cancel_running_cursor_actions_jobs(&state);

    let (session_id, session, user_reply) = if let Some(sid) =
        req.session_id.filter(|s| !s.trim().is_empty())
    {
        let reply = req
            .user_reply
            .filter(|r| !r.trim().is_empty())
            .ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    "user_reply is required when continuing an interview session".to_owned(),
                )
            })?;
        let sess = state
            .cursor_interview_sessions
            .lock()
            .expect("cursor interview sessions lock poisoned")
            .get_cloned(&sid)
            .ok_or_else(|| {
                (
                    StatusCode::NOT_FOUND,
                    format!("unknown interview session: {sid}"),
                )
            })?;
        (sid, sess, Some(reply))
    } else {
        let suggestion = req.suggestion.ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "suggestion is required to start an interview session".to_owned(),
            )
        })?;
        let file_path = req.file_path.ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "file_path is required to start an interview session".to_owned(),
            )
        })?;
        let line = req.line.unwrap_or(1);
        let col = req.col.unwrap_or(1);
        let content = load_cursor_file_content(&state.initial_dir, &file_path, req.content);
        let code_context =
            droska_agent::cursor_actions::build_cursor_code_window(&content, line, col, None);
        let sid = format!(
            "ci-sess-{}",
            NEXT_CURSOR_INTERVIEW_SESSION_ID.fetch_add(1, Ordering::Relaxed)
        );
        let sess = CursorInterviewSession {
            target_tool: suggestion.tool.clone(),
            is_write: suggestion.is_write,
            suggestion,
            file_path,
            line,
            col,
            code_context,
            history: Vec::new(),
        };
        state
            .cursor_interview_sessions
            .lock()
            .expect("cursor interview sessions lock poisoned")
            .insert(sid.clone(), sess.clone());
        (sid, sess, None)
    };

    let target_desc = state
        .registry
        .descriptor(&session.target_tool)
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                format!("unknown tool: {}", session.target_tool),
            )
        })?;

    let job_id = format!(
        "ci-{}",
        NEXT_CURSOR_INTERVIEW_JOB_ID.fetch_add(1, Ordering::Relaxed)
    );
    let initial_status = CursorInterviewJobStatus {
        id: job_id.clone(),
        session_id: session_id.clone(),
        state: CursorInterviewJobState::Running,
        phase: "Starting…".to_owned(),
        elapsed_ms: 0,
        tool: session.target_tool.clone(),
        is_write: session.is_write,
        thinking_preview: String::new(),
        stream_preview: String::new(),
        assistant_message: None,
        prepared_args: None,
        invocation_preview: None,
        remaining_missing_params: session.suggestion.missing_params.clone(),
        error: None,
    };
    let job = Arc::new(CursorInterviewJob {
        started_at: Instant::now(),
        cancelled: AtomicBool::new(false),
        status: Mutex::new(initial_status.clone()),
    });
    state
        .cursor_interview_jobs
        .lock()
        .expect("cursor interview jobs lock poisoned")
        .insert(job_id.clone(), Arc::clone(&job));

    let registry = Arc::clone(&state.registry);
    let root = state.initial_dir.clone();
    let sessions = Arc::clone(&state.cursor_interview_sessions);
    let job_for_task = Arc::clone(&job);

    tokio::task::spawn_blocking(move || {
        use droska_agent::chat::ChatProgressEvent;

        let is_cancelled = || job_for_task.cancelled.load(Ordering::Acquire);
        let mut preview = ChatPreviewAccumulator::default();
        let mut on_event = |event: ChatProgressEvent| {
            let mut status = job_for_task
                .status
                .lock()
                .expect("cursor interview job lock poisoned");
            if status.state != CursorInterviewJobState::Running {
                return;
            }
            match event {
                ChatProgressEvent::Phase(phase) => status.phase = phase,
                ChatProgressEvent::TurnStart { starts_in_thinking } => {
                    preview.reset(starts_in_thinking);
                    status.thinking_preview.clear();
                    status.stream_preview.clear();
                }
                ChatProgressEvent::Chunk(chunk) => {
                    let status = &mut *status;
                    preview.push_chunk(
                        &chunk,
                        &mut status.thinking_preview,
                        &mut status.stream_preview,
                    );
                }
                ChatProgressEvent::ToolCall(_) | ChatProgressEvent::UiAction(_) => {}
            }
        };

        let result = droska_agent::cursor_actions::run_interview_turn(
            &provider,
            &registry,
            &root,
            &target_desc,
            &session.suggestion,
            &session.file_path,
            session.line,
            session.col,
            &session.code_context,
            &session.history,
            user_reply.as_deref(),
            &is_cancelled,
            &mut on_event,
        );

        let mut status = job_for_task
            .status
            .lock()
            .expect("cursor interview job lock poisoned");
        if job_for_task.cancelled.load(Ordering::Acquire) {
            status.state = CursorInterviewJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
            return;
        }
        match result {
            Ok(turn) => {
                sessions
                    .lock()
                    .expect("cursor interview sessions lock poisoned")
                    .append_history(&session_id, turn.history_delta);
                status.state = turn.state;
                status.phase = match turn.state {
                    CursorInterviewJobState::Ready => "Ready".to_owned(),
                    _ => "Waiting for reply".to_owned(),
                };
                status.assistant_message = Some(turn.assistant_message);
                status.prepared_args = turn.prepared_args;
                status.invocation_preview = turn.invocation_preview;
                status.remaining_missing_params = turn.remaining_missing_params;
            }
            Err(err) => {
                status.state = CursorInterviewJobState::Error;
                status.phase = "Error".to_owned();
                status.error = Some(err.to_string());
            }
        }
    });

    Ok(Json(initial_status))
}

async fn get_cursor_interview_status(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<CursorInterviewJobStatus>, StatusCode> {
    let job = state
        .cursor_interview_jobs
        .lock()
        .expect("cursor interview jobs lock poisoned")
        .get(&id)
        .cloned()
        .ok_or(StatusCode::NOT_FOUND)?;
    let snapshot = job.snapshot();
    if snapshot.state != CursorInterviewJobState::Running {
        state
            .cursor_interview_jobs
            .lock()
            .expect("cursor interview jobs lock poisoned")
            .remove(&id);
    }
    Ok(Json(snapshot))
}

async fn cancel_cursor_interview(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<CursorInterviewJobStatus>, StatusCode> {
    let job = state
        .cursor_interview_jobs
        .lock()
        .expect("cursor interview jobs lock poisoned")
        .remove(&id)
        .ok_or(StatusCode::NOT_FOUND)?;
    job.cancelled.store(true, Ordering::Release);
    {
        let mut status = job
            .status
            .lock()
            .expect("cursor interview job lock poisoned");
        if status.state == CursorInterviewJobState::Running {
            status.state = CursorInterviewJobState::Cancelled;
            status.phase = "Cancelled".to_owned();
        }
    }
    Ok(Json(job.snapshot()))
}

async fn delete_cursor_interview_session(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> StatusCode {
    state
        .cursor_interview_sessions
        .lock()
        .expect("cursor interview sessions lock poisoned")
        .remove(&id);
    StatusCode::NO_CONTENT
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

fn eval_error_to_http(err: droska_eval::EvalError) -> (StatusCode, String) {
    let status = match &err {
        droska_eval::EvalError::BadRequest(_) => StatusCode::BAD_REQUEST,
        droska_eval::EvalError::NotFound(_) => StatusCode::NOT_FOUND,
        droska_eval::EvalError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, err.to_string())
}

async fn list_eval_runs_handler(
    State(state): State<AppState>,
) -> Json<droska_ui_proto::EvalRunsList> {
    let root = state.event_loop.watched_root();
    Json(droska_eval::list_eval_runs(&root))
}

async fn get_eval_run_handler(
    State(state): State<AppState>,
    AxumPath((benchmark, run_name)): AxumPath<(String, String)>,
) -> Result<Json<droska_ui_proto::EvalRunDetail>, (StatusCode, String)> {
    let root = state.event_loop.watched_root();
    droska_eval::load_eval_run_detail(&root, &benchmark, &run_name)
        .map(Json)
        .map_err(eval_error_to_http)
}

async fn get_eval_log_handler(
    State(state): State<AppState>,
    AxumPath((benchmark, run_name, slug)): AxumPath<(String, String, String)>,
) -> Result<Json<droska_ui_proto::EvalChallengeLog>, (StatusCode, String)> {
    let root = state.event_loop.watched_root();
    droska_eval::load_eval_challenge_log(&root, &benchmark, &run_name, &slug)
        .map(Json)
        .map_err(eval_error_to_http)
}

#[derive(Deserialize)]
struct EvalTranscriptsQuery {
    ids: String,
}

async fn get_eval_transcripts_handler(
    State(state): State<AppState>,
    AxumPath((benchmark, run_name, slug)): AxumPath<(String, String, String)>,
    Query(query): Query<EvalTranscriptsQuery>,
) -> Result<Json<droska_ui_proto::EvalChallengeTranscripts>, (StatusCode, String)> {
    let root = state.event_loop.watched_root();
    let ids: Vec<String> = query
        .ids
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    droska_eval::load_eval_challenge_transcripts(&root, &benchmark, &run_name, &slug, &ids)
        .map(Json)
        .map_err(eval_error_to_http)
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
            droska_store::repo_lock::try_lock_repo_if_git(&cwd)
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

async fn start_tool_job(
    State(state): State<AppState>,
    Json(req): Json<ToolJobRequest>,
) -> Json<ToolJobStatus> {
    let job_id = format!("tool-{}", NEXT_TOOL_JOB_ID.fetch_add(1, Ordering::Relaxed));
    let initial_status = ToolJobStatus {
        id: job_id.clone(),
        tool: req.tool.clone(),
        state: ToolJobState::Running,
        phase: format!("Running `{}`…", req.tool),
        elapsed_ms: 0,
        thinking_preview: String::new(),
        stream_preview: String::new(),
        logs: Vec::new(),
        result: None,
        error: None,
    };
    let job = Arc::new(ToolJob {
        started_at: Instant::now(),
        status: Mutex::new(initial_status.clone()),
    });
    state
        .tool_jobs
        .lock()
        .expect("tool jobs lock poisoned")
        .insert(job_id, Arc::clone(&job));

    let role = req.role;
    let tool = req.tool;
    let args = req.args;
    let registry = Arc::clone(&state.registry);
    let cwd = state.event_loop.watched_root();
    let job_for_task = Arc::clone(&job);

    tokio::task::spawn_blocking(move || {
        let is_write = registry
            .descriptors()
            .into_iter()
            .find(|d| d.name == tool)
            .is_some_and(|d| d.is_write());
        let _lock = if is_write {
            droska_store::repo_lock::try_lock_repo_if_git(&cwd)
        } else {
            None
        };

        let mut preview = ChatPreviewAccumulator::default();
        let mut on_event = |event: WizardProgressEvent| {
            let mut status = job_for_task.status.lock().expect("tool job lock poisoned");
            if status.state != ToolJobState::Running {
                return;
            }
            match event {
                WizardProgressEvent::Phase(phase) => status.phase = phase,
                WizardProgressEvent::TurnStart { starts_in_thinking } => {
                    preview.reset(starts_in_thinking);
                    status.thinking_preview.clear();
                    status.stream_preview.clear();
                }
                WizardProgressEvent::Chunk(chunk) => {
                    let status = &mut *status;
                    preview.push_chunk(
                        &chunk,
                        &mut status.thinking_preview,
                        &mut status.stream_preview,
                    );
                }
                WizardProgressEvent::Log(line) => {
                    if status.logs.len() >= MAX_TOOL_JOB_LOG_ENTRIES {
                        status.logs.remove(0);
                    }
                    status.logs.push(line);
                }
            }
        };

        let outcome =
            registry.invoke_json_in_with_progress(role, &tool, args, Some(&cwd), &mut on_event);

        let mut status = job_for_task.status.lock().expect("tool job lock poisoned");
        status.thinking_preview.clear();
        status.stream_preview.clear();
        match outcome {
            Ok(value) => {
                status.state = ToolJobState::Done;
                status.phase = "Done".to_owned();
                status.result = Some(value);
            }
            Err(err) => {
                status.state = ToolJobState::Error;
                status.phase = "Error".to_owned();
                status.error = Some(err.message);
            }
        }
    });

    Json(initial_status)
}

async fn get_tool_job_status(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<ToolJobStatus>, StatusCode> {
    let job = state
        .tool_jobs
        .lock()
        .expect("tool jobs lock poisoned")
        .get(&id)
        .cloned()
        .ok_or(StatusCode::NOT_FOUND)?;
    let snapshot = job.snapshot();
    if snapshot.state != ToolJobState::Running {
        state
            .tool_jobs
            .lock()
            .expect("tool jobs lock poisoned")
            .remove(&id);
    }
    Ok(Json(snapshot))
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
        let out = droska_store::ticket::dispatch(role, &action);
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
        let out = droska_store::mikado::dispatch(role, &action);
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
        TicketOutput, TicketRequestRevertArgs, TicketStatus, ToolBackendKind, ToolCall,
        ToolErrorCode, ToolOutput, ToolRequest, ToolResponse, ToolResult, ToolTag,
    };
    use droska_tools::{WizardExecutor, WizardToolRequest};
    use droska_ui_proto::TicketWorkPhase;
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

        // Dirty worktree blocks opening a ticket with Conflict and leaves .droska/tickets/ uncreated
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
                predicted_outcome: "Creates .droska/tickets file".to_owned(),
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
            "delete_lines",
            "droska__create_multi_shot_wizard_tool",
            "droska__create_single_shot_wizard_tool",
            "droska__get_transcript",
            "droska__get_wizard_example",
            "droska__list_wizard_examples",
            "droska__promote_wizard_to_native",
            "droska__search_transcripts",
            "git__diff",
            "git__log",
            "grep",
            "list_dir",
            "python__rename_identifier",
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
            .find(|t| t.name == "droska__create_single_shot_wizard_tool")
            .unwrap();
        assert_eq!(create_single_desc.backend, ToolBackendKind::Rust);
        assert_eq!(create_single_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(create_single_desc.requires_ticket);

        let create_multi_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "droska__create_multi_shot_wizard_tool")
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

        let py_rename_desc = all_catalog
            .tools
            .iter()
            .find(|t| t.name == "python__rename_identifier")
            .unwrap();
        assert_eq!(py_rename_desc.backend, ToolBackendKind::MultiShotWizard);
        assert_eq!(py_rename_desc.namespace.as_deref(), Some("python"));
        assert_eq!(py_rename_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert_eq!(
            py_rename_desc.allowed_tools,
            vec![
                "read_file",
                "edit_file",
                "grep",
                "recursive_grep",
                "find_files",
                "bash"
            ]
        );
        assert!(py_rename_desc.requires_ticket);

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
            "droska__create_multi_shot_wizard_tool",
            "droska__create_single_shot_wizard_tool",
            "python__rename_identifier",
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
            "delete_lines",
            "droska__create_multi_shot_wizard_tool",
            "droska__create_single_shot_wizard_tool",
            "python__rename_identifier",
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
        use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};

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
        use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};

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
                let ticket = match droska_store::ticket::dispatch(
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
                let ticket = match droska_store::ticket::dispatch(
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
        let opened = match droska_store::ticket::dispatch(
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
        use droska_loop::LoopTick;

        let dir = TempDir::new_git("wizard-create-revert");
        let root = dir.path.to_string_lossy().into_owned();
        let reg = Arc::new(ToolRegistry::with_builtin_tools(None));
        let loop_ctl = DroskaEventLoop::new(dir.path.clone(), Arc::clone(&reg), None, None);

        let opened = match droska_store::ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Create rename_file wizard tool".to_owned(),
                rationale: "Generate rename_file wizard markdown via droska__create_single_shot_wizard_tool."
                    .to_owned(),
                tool_call: Some(droska_protocol::TicketToolCall {
                    tool: "droska__create_single_shot_wizard_tool".to_owned(),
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
                predicted_outcome: ".droska/wizards/rename_file.md is created and hot-reloaded".to_owned(),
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

        let rename_path = dir.path.join(".droska/wizards/rename_file.md");
        assert!(rename_path.is_file());
        let rename_src = fs::read_to_string(&rename_path).unwrap();
        assert!(rename_src.contains("name: rename_file"));
        assert!(rename_src.contains("backend: single_shot_wizard"));
        assert!(rename_src.contains("Move `from` to `to` using mv."));
        assert!(
            reg.descriptor("rename_file").is_some(),
            "wizard tool must be auto-reloaded after creation"
        );

        let awaiting = match droska_store::ticket::dispatch(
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
        assert_eq!(droska_store::ticket::worktree_status(&dir.path).unwrap(), "");

        droska_store::ticket::dispatch(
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

        let reverted = match droska_store::ticket::dispatch(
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
        use droska_loop::LoopTick;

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

        // Ticket 1 creates .droska/wizards/add_marker.md in pure Rust without calling WizardExecutor.
        let t1 = match droska_store::ticket::dispatch(
            Role::Human,
            &TicketAction::Open(TicketOpenArgs {
                root: root.clone(),
                subject: "Create add_marker multi-shot wizard".to_owned(),
                rationale: "Define add_marker in .droska/wizards/.".to_owned(),
                tool_call: Some(droska_protocol::TicketToolCall {
                    tool: "droska__create_multi_shot_wizard_tool".to_owned(),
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
        assert!(dir.path.join(".droska/wizards/add_marker.md").is_file());
        let desc = reg.descriptor("add_marker").unwrap();
        assert_eq!(desc.backend, droska_protocol::ToolBackendKind::MultiShotWizard);

        droska_store::ticket::dispatch(
            Role::Human,
            &TicketAction::Keep(TicketKeepArgs {
                root: root.clone(),
                id: t1.id,
                observed_outcome: "Wizard markdown created and reloaded cleanly.".to_owned(),
            }),
        )
        .unwrap();

        // Ticket 2 invokes `add_marker` immediately on the same running DroskaEventLoop & ToolRegistry.
        let t2 = match droska_store::ticket::dispatch(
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
                && droska_store::ticket::worktree_status(std::path::Path::new(root))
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
                    let ticket = match droska_store::ticket::dispatch(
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
                    let ticket = match droska_store::ticket::dispatch(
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
        use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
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
                let ticket = match droska_store::ticket::dispatch(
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
        use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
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
                let graph = match droska_store::mikado::dispatch(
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
                let ticket = match droska_store::ticket::dispatch(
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
                    let ticket = match droska_store::ticket::dispatch(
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
                let ticket = match droska_store::ticket::dispatch(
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
        assert_eq!(droska_store::ticket::worktree_status(&dir.path).unwrap(), "");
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
            Some(droska_openai::OpenAiConfig {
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
        assert_eq!(droska_store::ticket::worktree_status(&dir.path).unwrap(), "");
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
        use droska_infer_proto::tokenizer::{ParsedAssistantResponse, ToolCall as InferToolCall};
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
                let ticket = match droska_store::ticket::dispatch(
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
            assert_eq!(droska_store::ticket::worktree_status(&dir.path).unwrap(), "");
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
        let list_json: droska_ui_proto::EvalRunsList =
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
        let detail_json: droska_ui_proto::EvalRunDetail =
            serde_json::from_slice(&detail_bytes).unwrap();
        assert_eq!(detail_json.challenges.len(), 1);
        assert_eq!(detail_json.challenges[0].task_id, "HumanEval/0");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn eval_transcripts_endpoint_loads_and_validates() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "droska_eval_transcripts_{}_{}",
            std::process::id(),
            nanos
        ));
        let tr_dir = dir
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("smoke")
            .join("repos")
            .join("HumanEval_0")
            .join(".droska")
            .join("transcripts");
        std::fs::create_dir_all(&tr_dir).unwrap();
        std::fs::write(
            tr_dir.join("tr-a.json"),
            serde_json::json!({
                "id": "tr-a",
                "role": "requester",
                "phase": "plan_experiment",
                "started_at": "2026-12-25T00:00:00Z",
                "finished_at": "2026-12-25T00:00:02Z",
                "outcome": "succeeded",
                "messages": [{ "role": "assistant", "content": "ok" }]
            })
            .to_string(),
        )
        .unwrap();

        let app = router(dir.clone(), dir.clone(), None);

        let ok_resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/eval/runs/humaneval/smoke/logs/HumanEval_0/transcripts?ids=tr-a")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let ok_bytes = http_body_util::BodyExt::collect(ok_resp.into_body())
            .await
            .unwrap()
            .to_bytes();
        let ok_json: droska_ui_proto::EvalChallengeTranscripts =
            serde_json::from_slice(&ok_bytes).unwrap();
        assert_eq!(ok_json.transcripts.len(), 1);
        assert_eq!(ok_json.transcripts[0].id, "tr-a");

        let bad_resp = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/eval/runs/humaneval/smoke/logs/HumanEval_0/transcripts?ids=../x")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

        let missing_resp = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/api/eval/runs/humaneval/smoke/logs/HumanEval_0/transcripts?ids=nope")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);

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

    #[test]
    fn chat_preview_accumulator_qwen4_prefilled_thinking_and_split_tool_call() {
        let mut acc = ChatPreviewAccumulator::default();
        let mut thinking = String::new();
        let mut stream = String::new();

        acc.reset(true);
        for chunk in [
            "Inspecting ",
            "Cargo.toml ö</thi",
            "nk>\n\n<tool_",
            "call>\n<function=read_file>\n<parameter=path>Cargo.toml</parameter>\n</function>\n</tool",
            "_call>\nVisible 🎉 after tool",
        ] {
            acc.push_chunk(chunk, &mut thinking, &mut stream);
        }
        assert_eq!(thinking, "Inspecting Cargo.toml ö");
        assert_eq!(stream, "Visible 🎉 after tool");

        // Multi-turn TurnStart resets previews and parser state cleanly.
        acc.reset(true);
        thinking.clear();
        stream.clear();
        for chunk in ["Second turn reasoning\n</think>\n\n", "Final answer."] {
            acc.push_chunk(chunk, &mut thinking, &mut stream);
        }
        assert_eq!(thinking, "Second turn reasoning");
        assert_eq!(stream, "Final answer.");
    }

    #[test]
    fn chat_preview_accumulator_openai_think_answer_and_tool_call_lines() {
        let mut acc = ChatPreviewAccumulator::default();
        let mut thinking = String::new();
        let mut stream = String::new();

        acc.reset(false);
        for chunk in [
            "<thi",
            "nk>\n",
            "Check directory layout.",
            "\n</thi",
            "nk>\n",
            "Checking files (inline [tool_call] stays visible).",
            "\n[tool_",
            "call] list_dir({\"path\":\".\"})\n",
            "[tool_call] read_file({\"path\":\"Cargo.toml\"})\n",
        ] {
            acc.push_chunk(chunk, &mut thinking, &mut stream);
        }
        assert_eq!(thinking, "Check directory layout.");
        assert_eq!(
            stream,
            "Checking files (inline [tool_call] stays visible).\n"
        );

        // Next turn starts cleanly with reset(false).
        acc.reset(false);
        thinking.clear();
        stream.clear();
        acc.push_chunk("Direct reply.", &mut thinking, &mut stream);
        assert_eq!(thinking, "");
        assert_eq!(stream, "Direct reply.");
    }

    #[test]
    fn chat_session_store_enforces_lru_cap_and_removal() {
        let mut store = ChatSessionStore::default();
        for i in 0..MAX_CHAT_SESSIONS {
            store.commit_turn(
                &format!("s-{i}"),
                &[],
                vec![ChatMessage::user(format!("msg-{i}"))],
            );
        }
        // Touch s-0 so s-1 becomes the least recently used session.
        assert!(store.get_cloned("s-0").is_some());

        store.commit_turn(
            "s-new",
            &[],
            vec![ChatMessage::user("msg-new")],
        );
        assert!(store.get_cloned("s-0").is_some());
        assert!(store.get_cloned("s-1").is_none());
        assert!(store.get_cloned("s-new").is_some());

        assert!(store.remove("s-0"));
        assert!(!store.remove("s-0"));
        assert!(store.get_cloned("s-0").is_none());
    }

    #[tokio::test]
    async fn chat_session_persists_history_delta_skips_error_and_cancel_and_deletes() {
        use droska_openai::{OpenAiClient, OpenAiConfig};
        use tokio::sync::Notify;

        #[derive(Clone)]
        enum MockStep {
            ToolCall {
                reasoning: String,
                call_id: String,
                tool_name: String,
                args: serde_json::Value,
            },
            Reply {
                reasoning: String,
                content: String,
            },
            HttpError(StatusCode, String),
            BlockUntilNotified {
                started: Arc<Notify>,
                release: Arc<Notify>,
                reply: String,
            },
        }

        #[derive(Clone)]
        struct MockOpenAiState {
            steps: Arc<Mutex<VecDeque<MockStep>>>,
            recorded_requests: Arc<Mutex<Vec<serde_json::Value>>>,
        }

        async fn mock_completions(
            State(state): State<MockOpenAiState>,
            Json(body): Json<serde_json::Value>,
        ) -> Response {
            state
                .recorded_requests
                .lock()
                .expect("recorded lock")
                .push(body);
            let step = state
                .steps
                .lock()
                .expect("steps lock")
                .pop_front()
                .expect("unexpected OpenAI request");
            match step {
                MockStep::ToolCall {
                    reasoning,
                    call_id,
                    tool_name,
                    args,
                } => Json(serde_json::json!({
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": reasoning,
                            "content": null,
                            "tool_calls": [{
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": serde_json::to_string(&args).unwrap()
                                }
                            }]
                        }
                    }]
                }))
                .into_response(),
                MockStep::Reply { reasoning, content } => Json(serde_json::json!({
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": reasoning,
                            "content": content
                        }
                    }]
                }))
                .into_response(),
                MockStep::HttpError(code, msg) => (code, msg).into_response(),
                MockStep::BlockUntilNotified {
                    started,
                    release,
                    reply,
                } => {
                    started.notify_one();
                    release.notified().await;
                    Json(serde_json::json!({
                        "choices": [{
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": reply
                            }
                        }]
                    }))
                    .into_response()
                }
            }
        }

        let cancel_started = Arc::new(Notify::new());
        let cancel_release = Arc::new(Notify::new());
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let mock_state = MockOpenAiState {
            steps: Arc::new(Mutex::new(VecDeque::from([
                // Turn 1, step 1: tool call with reasoning
                MockStep::ToolCall {
                    reasoning: "Need to list files first.".to_owned(),
                    call_id: "call_list_1".to_owned(),
                    tool_name: "list_dir".to_owned(),
                    args: serde_json::json!({ "path": "." }),
                },
                // Turn 1, step 2: final reply
                MockStep::Reply {
                    reasoning: "Saw demo.txt in directory.".to_owned(),
                    content: "Found demo.txt.".to_owned(),
                },
                // Turn 2: follow-up on same session (should receive prior tool call + tool output + reasoning)
                MockStep::Reply {
                    reasoning: "Answering follow-up from history.".to_owned(),
                    content: "Yes, demo.txt is at the root.".to_owned(),
                },
                // Turn 3: backend error (must NOT commit to session)
                MockStep::HttpError(StatusCode::BAD_REQUEST, "bad request".to_owned()),
                // Turn 4: cancelled in flight (must NOT commit to session)
                MockStep::BlockUntilNotified {
                    started: Arc::clone(&cancel_started),
                    release: Arc::clone(&cancel_release),
                    reply: "Should be discarded".to_owned(),
                },
                // Turn 5: follow-up after error + cancel (history must still only contain Turns 1 & 2)
                MockStep::Reply {
                    reasoning: "Still clean.".to_owned(),
                    content: "History remained clean.".to_owned(),
                },
                // Turn 6: after DELETE /api/chat/session/{id} (must start fresh)
                MockStep::Reply {
                    reasoning: "Fresh session.".to_owned(),
                    content: "Started fresh.".to_owned(),
                },
            ]))),
            recorded_requests: Arc::clone(&recorded),
        };

        let mock_router = Router::new()
            .route("/chat/completions", post(mock_completions))
            .with_state(mock_state);
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let mock_addr = listener.local_addr().unwrap();
        let mock_handle = tokio::spawn(async move {
            axum::serve(listener, mock_router).await.unwrap();
        });

        let dir = TempDir::new("chat-session");
        fs::write(dir.path.join("demo.txt"), "hello\n").unwrap();
        let registry = Arc::new(ToolRegistry::with_builtin_tools(None));
        let provider = BackendProvider::OpenAi {
            client: Arc::new(OpenAiClient::new(OpenAiConfig {
                api_base: format!("http://{mock_addr}"),
                model: "mock-chat".to_owned(),
                api_key: None,
            })),
            max_tokens: None,
            temperature: None,
        };
        let (app, loop_handle) = router_with_event_loop_and_chat(
            dir.path.join("dist"),
            dir.path.clone(),
            None,
            registry,
            None,
            None,
            Some(provider),
        );

        async fn post_chat_req(app: &Router, req: &ChatRequest) -> ChatJobStatus {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/chat")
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

        async fn wait_chat_done(app: &Router, job_id: &str) -> ChatJobStatus {
            for _ in 0..200 {
                let resp = app
                    .clone()
                    .oneshot(
                        Request::builder()
                            .uri(format!("/api/chat/{job_id}"))
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(resp.status(), StatusCode::OK);
                let bytes = resp.into_body().collect().await.unwrap().to_bytes();
                let status: ChatJobStatus = serde_json::from_slice(&bytes).unwrap();
                if status.state != ChatJobState::Running {
                    return status;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            panic!("chat job {job_id} did not finish in time");
        }

        // Turn 1: runs tool call and commits history_delta to session "sess-1".
        let job1 = post_chat_req(
            &app,
            &ChatRequest {
                session_id: Some("sess-1".to_owned()),
                messages: vec![ChatTurn {
                    role: ChatMessageRole::User,
                    content: "What files are here?".to_owned(),
                }],
            },
        )
        .await;
        let done1 = wait_chat_done(&app, &job1.id).await;
        assert_eq!(done1.state, ChatJobState::Done);
        assert_eq!(done1.reply.as_deref(), Some("Found demo.txt."));
        assert_eq!(done1.tool_calls.len(), 1);
        assert_eq!(done1.tool_calls[0].tool, "list_dir");

        // Turn 2: follow-up on "sess-1" must send prior tool call, tool result, and reasoning_content.
        let job2 = post_chat_req(
            &app,
            &ChatRequest {
                session_id: Some("sess-1".to_owned()),
                messages: vec![
                    ChatTurn {
                        role: ChatMessageRole::User,
                        content: "What files are here?".to_owned(),
                    },
                    ChatTurn {
                        role: ChatMessageRole::Assistant,
                        content: "Found demo.txt.".to_owned(),
                    },
                    ChatTurn {
                        role: ChatMessageRole::User,
                        content: "Where is demo.txt?".to_owned(),
                    },
                ],
            },
        )
        .await;
        let done2 = wait_chat_done(&app, &job2.id).await;
        assert_eq!(done2.state, ChatJobState::Done);
        assert_eq!(done2.reply.as_deref(), Some("Yes, demo.txt is at the root."));

        {
            let reqs = recorded.lock().unwrap();
            // req[0] = Turn 1 step 1, req[1] = Turn 1 step 2, req[2] = Turn 2
            let turn2_msgs = reqs[2]["messages"].as_array().unwrap();
            assert!(
                turn2_msgs.iter().any(|m| {
                    m["role"] == "assistant"
                        && m["reasoning_content"] == "Need to list files first."
                        && m["tool_calls"].as_array().is_some_and(|tcs| {
                            tcs.len() == 1 && tcs[0]["id"] == "call_list_1"
                        })
                }),
                "Turn 2 must preserve prior tool_call and reasoning_content: {turn2_msgs:?}"
            );
            assert!(
                turn2_msgs.iter().any(|m| {
                    m["role"] == "tool"
                        && m["tool_call_id"] == "call_list_1"
                        && m["content"]
                            .as_str()
                            .is_some_and(|c| c.contains("demo.txt"))
                }),
                "Turn 2 must preserve prior tool output: {turn2_msgs:?}"
            );
        }

        // Turn 3: backend error must not commit "Errored question" to session.
        let job3 = post_chat_req(
            &app,
            &ChatRequest {
                session_id: Some("sess-1".to_owned()),
                messages: vec![ChatTurn {
                    role: ChatMessageRole::User,
                    content: "Errored question".to_owned(),
                }],
            },
        )
        .await;
        let done3 = wait_chat_done(&app, &job3.id).await;
        assert_eq!(done3.state, ChatJobState::Error);

        // Turn 4: cancelled in flight must not commit "Cancelled question" to session.
        let job4 = post_chat_req(
            &app,
            &ChatRequest {
                session_id: Some("sess-1".to_owned()),
                messages: vec![ChatTurn {
                    role: ChatMessageRole::User,
                    content: "Cancelled question".to_owned(),
                }],
            },
        )
        .await;
        cancel_started.notified().await;
        let cancel_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/chat/{}", job4.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cancel_resp.status(), StatusCode::OK);
        cancel_release.notify_one();
        // Give the blocking task a moment to observe cancellation and exit.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        // Turn 5: verify neither Turn 3 nor Turn 4 polluted "sess-1" history.
        let job5 = post_chat_req(
            &app,
            &ChatRequest {
                session_id: Some("sess-1".to_owned()),
                messages: vec![ChatTurn {
                    role: ChatMessageRole::User,
                    content: "Check history cleanliness".to_owned(),
                }],
            },
        )
        .await;
        let done5 = wait_chat_done(&app, &job5.id).await;
        assert_eq!(done5.state, ChatJobState::Done);
        {
            let reqs = recorded.lock().unwrap();
            let turn5_msgs = reqs.last().unwrap()["messages"].as_array().unwrap();
            let serialized = serde_json::to_string(turn5_msgs).unwrap();
            assert!(!serialized.contains("Errored question"));
            assert!(!serialized.contains("Cancelled question"));
            assert!(!serialized.contains("Should be discarded"));
            assert!(serialized.contains("call_list_1"));
        }

        // DELETE /api/chat/session/sess-1 drops stored history.
        let del_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/api/chat/session/sess-1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::NO_CONTENT);

        // Turn 6: starts fresh without prior tool history.
        let job6 = post_chat_req(
            &app,
            &ChatRequest {
                session_id: Some("sess-1".to_owned()),
                messages: vec![ChatTurn {
                    role: ChatMessageRole::User,
                    content: "Brand new question".to_owned(),
                }],
            },
        )
        .await;
        let done6 = wait_chat_done(&app, &job6.id).await;
        assert_eq!(done6.state, ChatJobState::Done);
        {
            let reqs = recorded.lock().unwrap();
            let turn6_msgs = reqs.last().unwrap()["messages"].as_array().unwrap();
            let serialized = serde_json::to_string(turn6_msgs).unwrap();
            assert!(!serialized.contains("call_list_1"));
            assert!(!serialized.contains("Where is demo.txt?"));
            assert!(serialized.contains("Brand new question"));
        }

        loop_handle.abort();
        mock_handle.abort();
    }

    #[test]
    fn proc_stat_parser_computes_idle_and_busy_cpu_percentages() {
        let s1 = "cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 50 0 50 400 0 0 0 0 0 0\n";
        let s2 = "cpu  120 0 105 875 0 0 0 0 0 0\n";
        let p1 = parse_proc_stat_cpu_totals(s1).unwrap();
        let p2 = parse_proc_stat_cpu_totals(s2).unwrap();
        let busy = cpu_busy_pct_from_samples(p1, p2).unwrap();
        assert!((busy - 25.0).abs() < 0.01, "expected ~25% busy, got {busy}");

        let s3 = "cpu  200 0 125 875 0 0 0 0 0 0\n";
        let p3 = parse_proc_stat_cpu_totals(s3).unwrap();
        let busy2 = cpu_busy_pct_from_samples(p2, p3).unwrap();
        assert!((busy2 - 100.0).abs() < 0.01, "expected 100% busy, got {busy2}");
    }

    #[tokio::test]
    async fn cursor_actions_short_circuits_unsupported_dashboard_and_busy_chat() {
        let dir = TempDir::new("cursor-actions");
        let dist_dir = dir.path.join("dist");
        std::fs::create_dir_all(&dist_dir).unwrap();
        std::fs::write(dist_dir.join("index.html"), "<!doctype html>").unwrap();

        // Dashboard-only mode (no chat_provider) returns Done with empty suggestions.
        let dash_app = router(dist_dir.clone(), dir.path.clone(), None);
        let dash_body = serde_json::to_vec(&CursorActionsRequest {
            file_path: "src/lib.rs".to_owned(),
            line: 1,
            col: 1,
            selection_end_line: None,
            selection_end_col: None,
            content: Some("fn a() {}\n".to_owned()),
        })
        .unwrap();
        let dash_resp = dash_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/cursor-actions")
                    .header("content-type", "application/json")
                    .body(Body::from(dash_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dash_resp.status(), StatusCode::OK);
        let dash_status: CursorActionsJobStatus =
            serde_json::from_slice(&dash_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(dash_status.state, CursorActionsJobState::Done);
        assert!(dash_status.suggestions.is_empty());

        // With provider configured: `.txt` returns immediate empty Done, and active chat job yields DeferredBusy.
        let client = Arc::new(droska_openai::OpenAiClient::new(
            droska_openai::OpenAiConfig {
                api_base: "http://127.0.0.1:9/v1".to_owned(),
                model: "mock".to_owned(),
                api_key: None,
            },
        ));
        let provider = BackendProvider::OpenAi {
            client,
            max_tokens: Some(128),
            temperature: Some(0.0),
        };
        let registry = Arc::new(ToolRegistry::with_builtin_tools(None));
        let event_loop = Arc::new(DroskaEventLoop::new(
            dir.path.clone(),
            Arc::clone(&registry),
            None,
            None,
        ));
        let chat_jobs: ChatJobStore = Arc::new(Mutex::new(HashMap::new()));
        let state = AppState {
            initial_dir: dir.path.clone(),
            home_dir: None,
            registry,
            event_loop,
            chat_provider: Some(provider),
            chat_jobs: Arc::clone(&chat_jobs),
            chat_sessions: Arc::new(Mutex::new(ChatSessionStore::default())),
            cursor_actions_jobs: Arc::new(Mutex::new(HashMap::new())),
            cursor_interview_jobs: Arc::new(Mutex::new(HashMap::new())),
            cursor_interview_sessions: Arc::new(Mutex::new(CursorInterviewSessionStore::default())),
            tool_jobs: Arc::new(Mutex::new(HashMap::new())),
        };
        let app = build_router(dist_dir, state);

        let txt_body = serde_json::to_vec(&CursorActionsRequest {
            file_path: "notes.txt".to_owned(),
            line: 1,
            col: 1,
            selection_end_line: None,
            selection_end_col: None,
            content: Some("hello\n".to_owned()),
        })
        .unwrap();
        let txt_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/cursor-actions")
                    .header("content-type", "application/json")
                    .body(Body::from(txt_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let txt_status: CursorActionsJobStatus =
            serde_json::from_slice(&txt_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(txt_status.state, CursorActionsJobState::Done);
        assert!(txt_status.suggestions.is_empty());

        // Insert a Running chat job -> Rust cursor request should be DeferredBusy.
        chat_jobs.lock().unwrap().insert(
            "chat-busy".to_owned(),
            Arc::new(ChatJob {
                started_at: Instant::now(),
                cancelled: AtomicBool::new(false),
                status: Mutex::new(ChatJobStatus {
                    id: "chat-busy".to_owned(),
                    state: ChatJobState::Running,
                    phase: "Thinking…".to_owned(),
                    elapsed_ms: 0,
                    thinking_preview: String::new(),
                    stream_preview: String::new(),
                    tool_calls: Vec::new(),
                    ui_actions: Vec::new(),
                    reply: None,
                    error: None,
                }),
            }),
        );
        let rs_body = serde_json::to_vec(&CursorActionsRequest {
            file_path: "src/lib.rs".to_owned(),
            line: 1,
            col: 4,
            selection_end_line: None,
            selection_end_col: None,
            content: Some("fn foo() {}\n".to_owned()),
        })
        .unwrap();
        let busy_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/cursor-actions")
                    .header("content-type", "application/json")
                    .body(Body::from(rs_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let busy_status: CursorActionsJobStatus =
            serde_json::from_slice(&busy_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(busy_status.state, CursorActionsJobState::DeferredBusy);
    }

    #[tokio::test]
    async fn tool_jobs_endpoint_streams_wizard_progress_and_logs() {
        struct ProgressWizard;
        impl WizardExecutor for ProgressWizard {
            fn execute_wizard_tool(
                &self,
                _req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, droska_protocol::ToolError> {
                unreachable!("progress path should be used")
            }

            fn execute_wizard_tool_with_progress(
                &self,
                _req: &WizardToolRequest<'_>,
                on_event: &mut dyn FnMut(WizardProgressEvent),
            ) -> Result<serde_json::Value, droska_protocol::ToolError> {
                on_event(WizardProgressEvent::TurnStart {
                    starts_in_thinking: false,
                });
                on_event(WizardProgressEvent::Phase(
                    "Turn 1/12 — Running `bash`…".to_owned(),
                ));
                on_event(WizardProgressEvent::Chunk(
                    "<think>checking scope</think>done".to_owned(),
                ));
                on_event(WizardProgressEvent::Log(
                    "-> bash: python3 -B check.py".to_owned(),
                ));
                on_event(WizardProgressEvent::Log(
                    "<- bash (ok) exit_code=0".to_owned(),
                ));
                Ok(serde_json::json!({
                    "summary": "Renamed fh to file_handle"
                }))
            }
        }

        let dir = TempDir::new("tool-jobs-progress");
        let dist_dir = dir.path.join("dist");
        fs::create_dir_all(&dist_dir).unwrap();
        fs::write(dist_dir.join("index.html"), "<html></html>").unwrap();

        let registry = Arc::new(ToolRegistry::with_builtin_tools(Some(Arc::new(
            ProgressWizard,
        ))));
        let app = router_with_registry(dist_dir, dir.path.clone(), None, registry);

        let body = serde_json::to_vec(&ToolJobRequest {
            role: Role::Human,
            tool: "python__rename_identifier".to_owned(),
            args: serde_json::json!({
                "root": dir.path.to_string_lossy(),
                "file": "app.py",
                "line": 1,
                "col": 1,
                "new_name": "file_handle"
            }),
        })
        .unwrap();
        let start_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tools/jobs")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(start_resp.status(), StatusCode::OK);
        let initial: ToolJobStatus = serde_json::from_slice(
            &start_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        assert!(initial.id.starts_with("tool-"));

        let mut final_status = initial.clone();
        for _ in 0..50 {
            let poll_resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("GET")
                        .uri(format!("/api/tools/jobs/{}", initial.id))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(poll_resp.status(), StatusCode::OK);
            final_status = serde_json::from_slice(
                &poll_resp.into_body().collect().await.unwrap().to_bytes(),
            )
            .unwrap();
            if final_status.state != ToolJobState::Running {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(final_status.state, ToolJobState::Done);
        assert_eq!(
            final_status.logs,
            vec![
                "-> bash: python3 -B check.py".to_owned(),
                "<- bash (ok) exit_code=0".to_owned(),
            ]
        );
        assert_eq!(
            final_status.result,
            Some(serde_json::json!({ "summary": "Renamed fh to file_handle" }))
        );
    }
}
