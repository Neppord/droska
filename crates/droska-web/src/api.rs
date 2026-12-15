use droska_protocol::{
    AppContext, Role, SimAction, SimOutput, SimRequest, SimResponse, SimResult, ToolCall,
    ToolCatalog, ToolOutput, ToolRequest, ToolResponse, ToolResult,
};
use gloo_net::http::Request;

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

pub async fn fetch_tools() -> Result<ToolCatalog, String> {
    let resp = Request::get("/api/tools")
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

pub async fn invoke_tool(call: ToolCall) -> Result<ToolOutput, String> {
    let req = ToolRequest {
        role: Role::Human,
        call,
    };

    let resp = Request::post("/api/tools/invoke")
        .json(&req)
        .map_err(|err| format!("failed to encode tool request: {err}"))?
        .send()
        .await
        .map_err(|err| format!("request failed: {err}"))?;

    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }

    let parsed = resp
        .json::<ToolResponse>()
        .await
        .map_err(|err| format!("invalid tool response: {err}"))?;

    match parsed.result {
        ToolResult::Ok { output } => Ok(output),
        ToolResult::Err { error } => Err(error.message),
    }
}

pub async fn invoke_sim(action: SimAction) -> Result<SimOutput, String> {
    let req = SimRequest {
        role: Role::Human,
        action,
    };

    let resp = Request::post("/api/sim")
        .json(&req)
        .map_err(|err| format!("failed to encode SIM request: {err}"))?
        .send()
        .await
        .map_err(|err| format!("request failed: {err}"))?;

    if !resp.ok() {
        return Err(format!("HTTP {} {}", resp.status(), resp.status_text()));
    }

    let parsed = resp
        .json::<SimResponse>()
        .await
        .map_err(|err| format!("invalid SIM response: {err}"))?;

    match parsed.result {
        SimResult::Ok { output } => Ok(output),
        SimResult::Err { error } => Err(error.message),
    }
}
