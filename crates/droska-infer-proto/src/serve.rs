use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tokenizer::{ChatMessage, ParsedAssistantResponse};

/// Newline-delimited JSON request sent by a client to `droska-infer serve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientRequest {
    Ping,
    StartTurn {
        system: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        history: Vec<ChatMessage>,
        user: String,
        tools: Vec<Value>,
        effort: String,
        max_tokens: usize,
        temperature: Option<f32>,
        #[serde(default)]
        return_token_trace: bool,
        #[serde(default)]
        include_logprobs: bool,
    },
    ContinueToolResults {
        outputs: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        call_ids: Vec<Option<String>>,
    },
    ContinueUser {
        message: String,
    },
    ScoreSequence {
        token_ids: Vec<u32>,
        score_positions: Vec<usize>,
        top_k: usize,
    },
    ReloadAdapter {
        path: Option<String>,
    },
    Close,
}

/// Exact token IDs and optional pre-sampling logprobs emitted for one completed turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnTokenTrace {
    pub prompt_ids: Vec<u32>,
    pub generated_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generated_logprobs: Vec<f32>,
}

/// Teacher logprob, log partition function, optional tail log partition function, and optional top-k logits at one sequence position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenTeacherScore {
    pub position: usize,
    pub target_token: u32,
    pub target_logprob: f32,
    pub log_z: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_tail_z: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_k_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_k_logits: Vec<f32>,
}

/// Classification for turn-level errors that a client may retry or handle directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnErrorKind {
    Malformed,
    AbortedLoop,
    MaxTokens,
}

/// Exact prefill/decode/PLD metrics for one completed or failed generation turn.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TurnStats {
    pub pp_tokens: usize,
    pub pp_ms: f64,
    pub tg_tokens: usize,
    pub tg_ms: f64,
    #[serde(default)]
    pub queue_ms: f64,
    pub draft_steps: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
}

/// Newline-delimited JSON event streamed by `droska-infer serve` back to a client.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    Pong {
        max_slots: usize,
    },
    Chunk {
        text: String,
    },
    Progress {
        pp_tokens: usize,
        pp_ms: f64,
        tg_tokens: usize,
        tg_ms: f64,
        #[serde(default)]
        queue_ms: f64,
        draft_steps: usize,
        draft_proposed: usize,
        draft_accepted: usize,
    },
    Done {
        parsed: ParsedAssistantResponse,
        stats: TurnStats,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_trace: Option<TurnTokenTrace>,
    },
    SequenceScores {
        scores: Vec<TokenTeacherScore>,
        pp_tokens: usize,
        pp_ms: f64,
    },
    AdapterReloaded {
        path: Option<String>,
        format: Option<String>,
    },
    TurnError {
        kind: TurnErrorKind,
        message: String,
        stats: TurnStats,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_trace: Option<TurnTokenTrace>,
    },
    Error {
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ToolCall;

    #[test]
    fn start_turn_serde_roundtrip_with_and_without_history() {
        let empty_req = ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: Vec::new(),
            user: "hello".to_owned(),
            tools: Vec::new(),
            effort: "low".to_owned(),
            max_tokens: 256,
            temperature: Some(0.7),
            return_token_trace: false,
            include_logprobs: false,
        };
        let empty_val = serde_json::to_value(&empty_req).unwrap();
        assert!(
            empty_val.get("history").is_none(),
            "empty history should be omitted: {empty_val}"
        );

        // Legacy payload without `history` or OPD trace fields deserializes cleanly with defaults.
        let legacy_json = r#"{"type":"start_turn","system":"sys","user":"hi","tools":[],"effort":"off","max_tokens":64,"temperature":null}"#;
        let legacy: ClientRequest = serde_json::from_str(legacy_json).unwrap();
        match legacy {
            ClientRequest::StartTurn {
                system,
                history,
                user,
                effort,
                max_tokens,
                temperature,
                return_token_trace,
                include_logprobs,
                ..
            } => {
                assert_eq!(system, "sys");
                assert!(history.is_empty());
                assert_eq!(user, "hi");
                assert_eq!(effort, "off");
                assert_eq!(max_tokens, 64);
                assert_eq!(temperature, None);
                assert!(!return_token_trace);
                assert!(!include_logprobs);
            }
            other => panic!("expected StartTurn, got {other:?}"),
        }

        let history = vec![
            ChatMessage::user("first question"),
            ChatMessage::assistant(
                Some("calling tool".to_owned()),
                Some("thinking".to_owned()),
                vec![ToolCall {
                    id: Some("c1".to_owned()),
                    name: "list_dir".to_owned(),
                    arguments: serde_json::json!({ "path": "." }),
                }],
            ),
            ChatMessage::tool("Cargo.toml\nsrc/", Some("c1".to_owned())),
            ChatMessage::assistant(Some("Found Cargo.toml.".to_owned()), None, Vec::new()),
        ];
        let req = ClientRequest::StartTurn {
            system: "sys".to_owned(),
            history: history.clone(),
            user: "follow up".to_owned(),
            tools: vec![serde_json::json!({ "name": "list_dir" })],
            effort: "high".to_owned(),
            max_tokens: 1024,
            temperature: None,
            return_token_trace: true,
            include_logprobs: true,
        };
        let encoded = serde_json::to_string(&req).unwrap();
        let decoded: ClientRequest = serde_json::from_str(&encoded).unwrap();
        match decoded {
            ClientRequest::StartTurn {
                system,
                history: dec_history,
                user,
                tools,
                effort,
                max_tokens,
                temperature,
                return_token_trace,
                include_logprobs,
            } => {
                assert_eq!(system, "sys");
                assert_eq!(dec_history, history);
                assert_eq!(user, "follow up");
                assert_eq!(tools.len(), 1);
                assert_eq!(effort, "high");
                assert_eq!(max_tokens, 1024);
                assert_eq!(temperature, None);
                assert!(return_token_trace);
                assert!(include_logprobs);
            }
            other => panic!("expected StartTurn, got {other:?}"),
        }
    }

    #[test]
    fn opd_wire_events_serde_roundtrip_and_legacy_done_compat() {
        // Legacy Done payload without `token_trace`.
        let legacy_done = r#"{"type":"done","parsed":{"reasoning_content":null,"content":"ok","tool_calls":[]},"stats":{"pp_tokens":4,"pp_ms":1.0,"tg_tokens":2,"tg_ms":0.5,"draft_steps":0,"draft_proposed":0,"draft_accepted":0}}"#;
        match serde_json::from_str::<ServerEvent>(legacy_done).unwrap() {
            ServerEvent::Done {
                parsed,
                token_trace,
                ..
            } => {
                assert_eq!(parsed.content.as_deref(), Some("ok"));
                assert_eq!(token_trace, None);
            }
            other => panic!("expected Done, got {other:?}"),
        }

        // Done with token_trace: None omits the field.
        let done_none = ServerEvent::Done {
            parsed: ParsedAssistantResponse {
                reasoning_content: None,
                content: Some("hi".to_owned()),
                tool_calls: Vec::new(),
            },
            stats: TurnStats::default(),
            token_trace: None,
        };
        let done_none_val = serde_json::to_value(&done_none).unwrap();
        assert!(done_none_val.get("token_trace").is_none());

        // Done with TurnTokenTrace (no logprobs omits generated_logprobs).
        let done_no_lp = ServerEvent::Done {
            parsed: ParsedAssistantResponse {
                reasoning_content: None,
                content: Some("hi".to_owned()),
                tool_calls: Vec::new(),
            },
            stats: TurnStats::default(),
            token_trace: Some(TurnTokenTrace {
                prompt_ids: vec![1, 2],
                generated_ids: vec![3, 4],
                generated_logprobs: Vec::new(),
            }),
        };
        let done_no_lp_val = serde_json::to_value(&done_no_lp).unwrap();
        assert!(
            done_no_lp_val["token_trace"]
                .get("generated_logprobs")
                .is_none()
        );
        match serde_json::from_value::<ServerEvent>(done_no_lp_val).unwrap() {
            ServerEvent::Done { token_trace, .. } => {
                let trace = token_trace.unwrap();
                assert_eq!(trace.prompt_ids, vec![1, 2]);
                assert_eq!(trace.generated_ids, vec![3, 4]);
                assert!(trace.generated_logprobs.is_empty());
            }
            other => panic!("expected Done, got {other:?}"),
        }

        // Done with TurnTokenTrace including logprobs.
        let done_lp = ServerEvent::Done {
            parsed: ParsedAssistantResponse {
                reasoning_content: None,
                content: Some("hi".to_owned()),
                tool_calls: Vec::new(),
            },
            stats: TurnStats::default(),
            token_trace: Some(TurnTokenTrace {
                prompt_ids: vec![1, 2],
                generated_ids: vec![3, 4],
                generated_logprobs: vec![-0.25, -1.5],
            }),
        };
        let done_lp_json = serde_json::to_string(&done_lp).unwrap();
        match serde_json::from_str::<ServerEvent>(&done_lp_json).unwrap() {
            ServerEvent::Done { token_trace, .. } => {
                let trace = token_trace.unwrap();
                assert_eq!(trace.generated_logprobs, vec![-0.25, -1.5]);
            }
            other => panic!("expected Done, got {other:?}"),
        }

        // ScoreSequence request & SequenceScores event (top_k == 0 omits empty top-k arrays).
        let score_req = ClientRequest::ScoreSequence {
            token_ids: vec![10, 20, 30],
            score_positions: vec![0, 1],
            top_k: 0,
        };
        let score_req_json = serde_json::to_string(&score_req).unwrap();
        match serde_json::from_str::<ClientRequest>(&score_req_json).unwrap() {
            ClientRequest::ScoreSequence {
                token_ids,
                score_positions,
                top_k,
            } => {
                assert_eq!(token_ids, vec![10, 20, 30]);
                assert_eq!(score_positions, vec![0, 1]);
                assert_eq!(top_k, 0);
            }
            other => panic!("expected ScoreSequence, got {other:?}"),
        }

        let scores_ev = ServerEvent::SequenceScores {
            scores: vec![
                TokenTeacherScore {
                    position: 0,
                    target_token: 20,
                    target_logprob: -0.5,
                    log_z: 2.5,
                    log_tail_z: None,
                    top_k_ids: Vec::new(),
                    top_k_logits: Vec::new(),
                },
                TokenTeacherScore {
                    position: 1,
                    target_token: 30,
                    target_logprob: -1.25,
                    log_z: 3.0,
                    log_tail_z: Some(1.125),
                    top_k_ids: vec![30, 15],
                    top_k_logits: vec![1.75, 0.5],
                },
            ],
            pp_tokens: 2,
            pp_ms: 4.5,
        };
        let scores_val = serde_json::to_value(&scores_ev).unwrap();
        assert!(scores_val["scores"][0].get("log_tail_z").is_none());
        assert!(scores_val["scores"][0].get("top_k_ids").is_none());
        assert!(scores_val["scores"][0].get("top_k_logits").is_none());
        assert_eq!(scores_val["scores"][1]["log_tail_z"], 1.125);
        match serde_json::from_value::<ServerEvent>(scores_val).unwrap() {
            ServerEvent::SequenceScores {
                scores,
                pp_tokens,
                pp_ms,
            } => {
                assert_eq!(scores.len(), 2);
                assert_eq!(scores[0].log_tail_z, None);
                assert!(scores[0].top_k_ids.is_empty());
                assert_eq!(scores[1].log_tail_z, Some(1.125));
                assert_eq!(scores[1].top_k_ids, vec![30, 15]);
                assert_eq!(scores[1].top_k_logits, vec![1.75, 0.5]);
                assert_eq!(pp_tokens, 2);
                assert_eq!(pp_ms, 4.5);
            }
            other => panic!("expected SequenceScores, got {other:?}"),
        }

        // Legacy TurnError without token_trace deserializes cleanly; Some(trace) roundtrips.
        let legacy_err = r#"{"type":"turn_error","kind":"max_tokens","message":"cap","stats":{"pp_tokens":1,"pp_ms":0.2,"tg_tokens":3,"tg_ms":0.4,"draft_steps":0,"draft_proposed":0,"draft_accepted":0}}"#;
        match serde_json::from_str::<ServerEvent>(legacy_err).unwrap() {
            ServerEvent::TurnError {
                kind,
                message,
                token_trace,
                ..
            } => {
                assert_eq!(kind, TurnErrorKind::MaxTokens);
                assert_eq!(message, "cap");
                assert_eq!(token_trace, None);
            }
            other => panic!("expected TurnError, got {other:?}"),
        }
        let err_with_trace = ServerEvent::TurnError {
            kind: TurnErrorKind::Malformed,
            message: "bad".to_owned(),
            stats: TurnStats::default(),
            token_trace: Some(TurnTokenTrace {
                prompt_ids: vec![1],
                generated_ids: vec![2],
                generated_logprobs: vec![-0.4],
            }),
        };
        let err_val = serde_json::to_value(&err_with_trace).unwrap();
        assert_eq!(err_val["token_trace"]["generated_ids"], serde_json::json!([2]));
        match serde_json::from_value::<ServerEvent>(err_val).unwrap() {
            ServerEvent::TurnError { token_trace, .. } => {
                assert_eq!(
                    token_trace,
                    Some(TurnTokenTrace {
                        prompt_ids: vec![1],
                        generated_ids: vec![2],
                        generated_logprobs: vec![-0.4],
                    })
                );
            }
            other => panic!("expected TurnError, got {other:?}"),
        }

        // ReloadAdapter request & AdapterReloaded event.
        for (path, format) in [
            (None, None),
            (Some("/tmp/a.lora".to_owned()), Some("DRSKLR01".to_owned())),
        ] {
            let reload_req = ClientRequest::ReloadAdapter { path: path.clone() };
            let dec_req: ClientRequest =
                serde_json::from_str(&serde_json::to_string(&reload_req).unwrap()).unwrap();
            match dec_req {
                ClientRequest::ReloadAdapter { path: p } => assert_eq!(p, path),
                other => panic!("expected ReloadAdapter, got {other:?}"),
            }
            let reload_ev = ServerEvent::AdapterReloaded {
                path: path.clone(),
                format: format.clone(),
            };
            let dec_ev: ServerEvent =
                serde_json::from_str(&serde_json::to_string(&reload_ev).unwrap()).unwrap();
            match dec_ev {
                ServerEvent::AdapterReloaded {
                    path: p,
                    format: f,
                } => {
                    assert_eq!(p, path);
                    assert_eq!(f, format);
                }
                other => panic!("expected AdapterReloaded, got {other:?}"),
            }
        }
    }
}
