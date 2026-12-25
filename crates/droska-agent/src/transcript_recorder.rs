use std::path::Path;

use droska_infer_proto::tokenizer::ParsedAssistantResponse;
use droska_protocol::{
    ConversationTranscript, Role, RolloutTokenTrace, TranscriptMessage, TranscriptMessageRole,
    TranscriptOutcome, TranscriptToolCall,
};
use jiff::Timestamp;

/// Incremental recorder that captures an agent's LLM conversation and commits it to `.droska/transcripts/`.
pub struct TranscriptRecorder {
    role: Role,
    phase: String,
    mikado_goal_id: Option<String>,
    mikado_node_id: Option<String>,
    ticket_id: Option<String>,
    model: Option<String>,
    temperature: Option<f32>,
    max_tokens: Option<usize>,
    started_at: String,
    tools: Vec<serde_json::Value>,
    messages: Vec<TranscriptMessage>,
    token_trace: Option<RolloutTokenTrace>,
}

impl TranscriptRecorder {
    pub fn new(role: Role, phase: impl Into<String>) -> Self {
        Self {
            role,
            phase: phase.into(),
            mikado_goal_id: None,
            mikado_node_id: None,
            ticket_id: None,
            model: None,
            temperature: None,
            max_tokens: None,
            started_at: Timestamp::now().to_string(),
            tools: Vec::new(),
            messages: Vec::new(),
            token_trace: None,
        }
    }

    pub fn with_mikado(mut self, goal_id: Option<String>, node_id: Option<String>) -> Self {
        self.mikado_goal_id = goal_id;
        self.mikado_node_id = node_id;
        self
    }

    pub fn with_ticket(mut self, ticket_id: Option<String>) -> Self {
        self.ticket_id = ticket_id;
        self
    }

    pub fn with_model(mut self, model: Option<String>) -> Self {
        self.model = model;
        self
    }

    pub fn with_tools(mut self, tools: Vec<serde_json::Value>) -> Self {
        self.tools = tools;
        self
    }

    pub fn set_tools(&mut self, tools: Vec<serde_json::Value>) {
        self.tools = tools;
    }

    pub fn set_token_trace(&mut self, token_trace: Option<RolloutTokenTrace>) {
        self.token_trace = token_trace;
    }

    pub fn push_system(&mut self, content: impl Into<String>) {
        self.messages.push(TranscriptMessage {
            role: TranscriptMessageRole::System,
            content: Some(content.into()),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            exit_code: None,
            prompt_tokens: None,
            generated_tokens: None,
        });
    }

    pub fn push_user(&mut self, content: impl Into<String>) {
        self.messages.push(TranscriptMessage {
            role: TranscriptMessageRole::User,
            content: Some(content.into()),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            exit_code: None,
            prompt_tokens: None,
            generated_tokens: None,
        });
    }

    pub fn push_assistant_parsed(&mut self, resp: &ParsedAssistantResponse) {
        let tool_calls = resp
            .tool_calls
            .iter()
            .map(|tc| TranscriptToolCall {
                call_id: tc.id.clone(),
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            })
            .collect();
        self.messages.push(TranscriptMessage {
            role: TranscriptMessageRole::Assistant,
            content: resp.content.clone(),
            reasoning: resp.reasoning_content.clone(),
            tool_calls,
            tool_call_id: None,
            tool_name: None,
            exit_code: None,
            prompt_tokens: None,
            generated_tokens: None,
        });
    }

    pub fn push_tool_result(
        &mut self,
        tool_name: impl Into<String>,
        tool_call_id: Option<String>,
        output: impl Into<String>,
        exit_code: Option<i32>,
    ) {
        self.messages.push(TranscriptMessage {
            role: TranscriptMessageRole::Tool,
            content: Some(output.into()),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id,
            tool_name: Some(tool_name.into()),
            exit_code,
            prompt_tokens: None,
            generated_tokens: None,
        });
    }

    /// Persist and commit the transcript to `<repo_root>/.droska/transcripts/<id>.json`.
    /// Logs a warning on failure rather than failing the caller's primary operation.
    pub fn finish_and_record(
        self,
        repo_root: &Path,
        outcome: TranscriptOutcome,
        error: Option<String>,
    ) {
        let id = match droska_store::transcript::generate_transcript_id() {
            Ok(id) => id,
            Err(err) => {
                eprintln!("[transcript] failed to generate transcript id: {}", err.message);
                return;
            }
        };
        let transcript = ConversationTranscript {
            id,
            role: self.role,
            phase: self.phase,
            mikado_goal_id: self.mikado_goal_id,
            mikado_node_id: self.mikado_node_id,
            ticket_id: self.ticket_id,
            model: self.model,
            temperature: self
                .temperature
                .and_then(|t| serde_json::Number::from_f64(f64::from(t))),
            max_tokens: self.max_tokens,
            seed: None,
            started_at: self.started_at,
            finished_at: Timestamp::now().to_string(),
            outcome,
            error,
            tools: self.tools,
            messages: self.messages,
            token_trace: self.token_trace,
        };
        if let Err(err) = droska_store::transcript::record_transcript(repo_root, &transcript) {
            eprintln!(
                "[transcript] failed to commit transcript in {}: {}",
                repo_root.display(),
                err.message
            );
        }
    }
}
