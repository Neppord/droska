use droska_protocol::{
    ChatTurn, MikadoAction, MikadoOutput, Role, TicketAction, TicketOutput, ToolCall, ToolCatalog,
    ToolOutput, ToolRequest, ToolResponse, ToolResult,
};
use droska_ui_proto::{
    AppContext, ChatJobStatus, ChatRequest, CursorActionsJobStatus, CursorActionsRequest,
    CursorInterviewJobStatus, CursorInterviewRequest, EvalChallengeLog, EvalRunDetail,
    EvalRunsList, MikadoExecutionStatus, MikadoRequest, MikadoResponse, MikadoResult,
    TicketExecutionStatus, TicketRequest, TicketResponse, TicketResult,
};
use gloo_net::http::Request;

async fn send_post_json(
    built: Result<gloo_net::http::Request, gloo_net::Error>,
    label: &str,
) -> Result<gloo_net::http::Response, String> {
    let req = built.map_err(|err| format!("failed to encode {label} request: {err}"))?;
    let resp = req
        .send()
        .await
        .map_err(|err| format!("request failed: {err}"))?;

    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }

    Ok(resp)
}

pub async fn fetch_context() -> Result<AppContext, String> {
    let resp = Request::get("/api/context")
        .send()
        .await
        .map_err(|err| format!("failed to fetch context: {err}"))?;

    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }

    resp.json::<AppContext>()
        .await
        .map_err(|err| format!("invalid context payload: {err}"))
}

async fn fetch_tools_from_url(url: &str) -> Result<ToolCatalog, String> {
    let resp = Request::get(url)
        .send()
        .await
        .map_err(|err| format!("failed to fetch tool catalog: {err}"))?;

    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }

    resp.json::<ToolCatalog>()
        .await
        .map_err(|err| format!("invalid tool catalog payload: {err}"))
}

pub async fn fetch_tools() -> Result<ToolCatalog, String> {
    fetch_tools_from_url("/api/tools").await
}

pub async fn fetch_tools_for_role(role: Role) -> Result<ToolCatalog, String> {
    let role_param = match role {
        Role::Human => "human",
        Role::Requester => "requester",
        Role::ToolExecutor => "tool_executor",
        Role::Verifier => "verifier",
    };
    fetch_tools_from_url(&format!("/api/tools?role={role_param}")).await
}

pub async fn invoke_tool(call: ToolCall) -> Result<ToolOutput, String> {
    let req = ToolRequest {
        role: Role::Human,
        call,
    };
    let resp = send_post_json(Request::post("/api/tools/invoke").json(&req), "tool").await?;
    let parsed = resp
        .json::<ToolResponse>()
        .await
        .map_err(|err| format!("invalid tool response: {err}"))?;

    match parsed.result {
        ToolResult::Ok { output } => Ok(output),
        ToolResult::Err { error } => Err(error.message),
    }
}

pub async fn invoke_ticket(action: TicketAction) -> Result<TicketOutput, String> {
    let req = TicketRequest {
        role: Role::Human,
        action,
    };
    let resp = send_post_json(Request::post("/api/ticket").json(&req), "ticket").await?;
    let parsed = resp
        .json::<TicketResponse>()
        .await
        .map_err(|err| format!("invalid ticket response: {err}"))?;

    match parsed.result {
        TicketResult::Ok { output } => Ok(output),
        TicketResult::Err { error } => Err(error.message),
    }
}

pub async fn invoke_mikado(action: MikadoAction) -> Result<MikadoOutput, String> {
    let req = MikadoRequest {
        role: Role::Human,
        action,
    };
    let resp = send_post_json(Request::post("/api/mikado").json(&req), "Mikado").await?;
    let parsed = resp
        .json::<MikadoResponse>()
        .await
        .map_err(|err| format!("invalid Mikado response: {err}"))?;

    match parsed.result {
        MikadoResult::Ok { output } => Ok(output),
        MikadoResult::Err { error } => Err(error.message),
    }
}

fn encode_path_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub async fn fetch_ticket_execution(id: &str) -> Result<TicketExecutionStatus, String> {
    let url = format!("/api/ticket/executions/{}", encode_path_segment(id));
    let resp = Request::get(&url)
        .send()
        .await
        .map_err(|err| format!("failed to fetch execution status: {err}"))?;

    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }

    resp.json::<TicketExecutionStatus>()
        .await
        .map_err(|err| format!("invalid execution status payload: {err}"))
}

pub async fn fetch_mikado_execution(goal_id: &str) -> Result<MikadoExecutionStatus, String> {
    let url = format!("/api/mikado/executions/{}", encode_path_segment(goal_id));
    let resp = Request::get(&url)
        .send()
        .await
        .map_err(|err| format!("failed to fetch Mikado execution status: {err}"))?;

    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }

    resp.json::<MikadoExecutionStatus>()
        .await
        .map_err(|err| format!("invalid Mikado execution status payload: {err}"))
}

pub async fn fetch_eval_runs() -> Result<EvalRunsList, String> {
    let resp = Request::get("/api/eval/runs")
        .send()
        .await
        .map_err(|err| format!("failed to fetch eval runs: {err}"))?;
    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }
    resp.json::<EvalRunsList>()
        .await
        .map_err(|err| format!("invalid eval runs payload: {err}"))
}

pub async fn fetch_eval_run_detail(benchmark: &str, run_name: &str) -> Result<EvalRunDetail, String> {
    let url = format!(
        "/api/eval/runs/{}/{}",
        encode_path_segment(benchmark),
        encode_path_segment(run_name)
    );
    let resp = Request::get(&url)
        .send()
        .await
        .map_err(|err| format!("failed to fetch eval run detail: {err}"))?;
    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }
    resp.json::<EvalRunDetail>()
        .await
        .map_err(|err| format!("invalid eval run detail payload: {err}"))
}

pub async fn fetch_eval_challenge_log(
    benchmark: &str,
    run_name: &str,
    slug: &str,
) -> Result<EvalChallengeLog, String> {
    let url = format!(
        "/api/eval/runs/{}/{}/logs/{}",
        encode_path_segment(benchmark),
        encode_path_segment(run_name),
        encode_path_segment(slug)
    );
    let resp = Request::get(&url)
        .send()
        .await
        .map_err(|err| format!("failed to fetch eval challenge log: {err}"))?;
    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }
    resp.json::<EvalChallengeLog>()
        .await
        .map_err(|err| format!("invalid eval log payload: {err}"))
}

pub async fn start_chat(
    session_id: Option<String>,
    messages: Vec<ChatTurn>,
) -> Result<ChatJobStatus, String> {
    let req = ChatRequest {
        session_id,
        messages,
    };
    let resp = send_post_json(Request::post("/api/chat").json(&req), "chat").await?;
    resp.json::<ChatJobStatus>()
        .await
        .map_err(|err| format!("invalid chat job payload: {err}"))
}

pub async fn fetch_chat_status(id: &str) -> Result<ChatJobStatus, String> {
    let url = format!("/api/chat/{}", encode_path_segment(id));
    let resp = Request::get(&url)
        .send()
        .await
        .map_err(|err| format!("failed to fetch chat status: {err}"))?;
    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }
    resp.json::<ChatJobStatus>()
        .await
        .map_err(|err| format!("invalid chat status payload: {err}"))
}

pub async fn cancel_chat(id: &str) -> Result<(), String> {
    let url = format!("/api/chat/{}", encode_path_segment(id));
    let _ = Request::delete(&url)
        .send()
        .await
        .map_err(|err| format!("failed to cancel chat: {err}"))?;
    Ok(())
}

pub async fn clear_chat_session(session_id: &str) -> Result<(), String> {
    let url = format!("/api/chat/session/{}", encode_path_segment(session_id));
    let _ = Request::delete(&url)
        .send()
        .await
        .map_err(|err| format!("failed to clear chat session: {err}"))?;
    Ok(())
}

pub async fn invoke_tool_raw(tool: &str, args: serde_json::Value) -> Result<serde_json::Value, String> {
    let payload = serde_json::json!({
        "role": Role::Human,
        "call": {
            "tool": tool,
            "args": args,
        }
    });
    let resp = send_post_json(Request::post("/api/tools/invoke").json(&payload), "tool").await?;
    let parsed = resp
        .json::<serde_json::Value>()
        .await
        .map_err(|err| format!("invalid tool response: {err}"))?;
    let result = parsed
        .get("result")
        .ok_or_else(|| "missing result field in tool response".to_owned())?;
    match result.get("status").and_then(serde_json::Value::as_str) {
        Some("ok") => Ok(result
            .get("output")
            .and_then(|o| o.get("result"))
            .cloned()
            .unwrap_or(serde_json::Value::Null)),
        Some("err") => Err(result
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("tool invocation failed")
            .to_owned()),
        _ => Err("unexpected tool response status".to_owned()),
    }
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub async fn start_cursor_actions(
    req: &CursorActionsRequest,
) -> Result<CursorActionsJobStatus, String> {
    let resp = send_post_json(
        Request::post("/api/cursor-actions").json(req),
        "cursor actions",
    )
    .await?;
    resp.json::<CursorActionsJobStatus>()
        .await
        .map_err(|err| format!("invalid cursor actions payload: {err}"))
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub async fn fetch_cursor_actions_status(id: &str) -> Result<CursorActionsJobStatus, String> {
    let url = format!("/api/cursor-actions/{}", encode_path_segment(id));
    let resp = Request::get(&url)
        .send()
        .await
        .map_err(|err| format!("failed to fetch cursor actions status: {err}"))?;
    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }
    resp.json::<CursorActionsJobStatus>()
        .await
        .map_err(|err| format!("invalid cursor actions status payload: {err}"))
}

pub async fn cancel_cursor_actions(id: &str) -> Result<(), String> {
    let url = format!("/api/cursor-actions/{}", encode_path_segment(id));
    let _ = Request::delete(&url)
        .send()
        .await
        .map_err(|err| format!("failed to cancel cursor actions: {err}"))?;
    Ok(())
}

pub async fn start_cursor_interview(
    req: &CursorInterviewRequest,
) -> Result<CursorInterviewJobStatus, String> {
    let resp = send_post_json(
        Request::post("/api/cursor-actions/interview").json(req),
        "cursor interview",
    )
    .await?;
    resp.json::<CursorInterviewJobStatus>()
        .await
        .map_err(|err| format!("invalid cursor interview payload: {err}"))
}

pub async fn fetch_cursor_interview_status(id: &str) -> Result<CursorInterviewJobStatus, String> {
    let url = format!("/api/cursor-actions/interview/{}", encode_path_segment(id));
    let resp = Request::get(&url)
        .send()
        .await
        .map_err(|err| format!("failed to fetch cursor interview status: {err}"))?;
    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }
    resp.json::<CursorInterviewJobStatus>()
        .await
        .map_err(|err| format!("invalid cursor interview status payload: {err}"))
}

pub async fn cancel_cursor_interview(id: &str) -> Result<(), String> {
    let url = format!("/api/cursor-actions/interview/{}", encode_path_segment(id));
    let _ = Request::delete(&url)
        .send()
        .await
        .map_err(|err| format!("failed to cancel cursor interview: {err}"))?;
    Ok(())
}

pub async fn clear_cursor_interview_session(session_id: &str) -> Result<(), String> {
    let url = format!(
        "/api/cursor-actions/interview/session/{}",
        encode_path_segment(session_id)
    );
    let _ = Request::delete(&url)
        .send()
        .await
        .map_err(|err| format!("failed to clear cursor interview session: {err}"))?;
    Ok(())
}
