use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::InferError;
use crate::tokenizer::{ChatMessage, ParsedAssistantResponse};

/// Runtime test-time MoE active-expert reduction policy (token alpha, arXiv:2612.13386).
///
/// All `None` (default) leaves routing unchanged (`r = cfg.num_experts_per_tok`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MoeRoutingConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_experts: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_mass_threshold: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_active_experts: Option<usize>,
}

impl MoeRoutingConfig {
    pub fn is_default(self) -> bool {
        self.active_experts.is_none()
            && self.expert_mass_threshold.is_none()
            && self.min_active_experts.is_none()
    }

    pub fn validate(self, num_experts_per_tok: usize) -> Result<(), InferError> {
        if num_experts_per_tok == 0 {
            return Err(InferError::InvalidConfig(
                "num_experts_per_tok must be >= 1".into(),
            ));
        }
        if let Some(r) = self.active_experts
            && !(1..=num_experts_per_tok).contains(&r)
        {
            return Err(InferError::InvalidConfig(format!(
                "active_experts ({r}) must be in 1..={num_experts_per_tok}"
            )));
        }
        let max_r = self.active_experts.unwrap_or(num_experts_per_tok);
        if let Some(tau) = self.expert_mass_threshold
            && (!tau.is_finite() || tau <= 0.0 || tau > 1.0)
        {
            return Err(InferError::InvalidConfig(format!(
                "expert_mass_threshold ({tau}) must be finite and in (0.0, 1.0]"
            )));
        }
        if let Some(min_r) = self.min_active_experts {
            if self.expert_mass_threshold.is_none() {
                return Err(InferError::InvalidConfig(
                    "min_active_experts requires expert_mass_threshold".into(),
                ));
            }
            if !(1..=max_r).contains(&min_r) {
                return Err(InferError::InvalidConfig(format!(
                    "min_active_experts ({min_r}) must be in 1..={max_r}"
                )));
            }
        }
        Ok(())
    }

    /// Resolve a per-request routing override against a server default.
    ///
    /// An all-`None` override inherits `self`; any non-default override replaces `self`
    /// completely so a request can override a server-level threshold back to a fixed count.
    pub fn resolve_override(self, request_override: Self) -> Self {
        if request_override.is_default() {
            self
        } else {
            request_override
        }
    }

    /// Canonical cache key `(max_r, min_r, threshold_bits)` identifying behaviorally equivalent
    /// routing policies for prefix-cache isolation.
    pub fn canonical_key(self, num_experts_per_tok: usize) -> (usize, usize, Option<u32>) {
        let max_r = self
            .active_experts
            .unwrap_or(num_experts_per_tok)
            .min(num_experts_per_tok);
        match self.expert_mass_threshold {
            Some(tau) => {
                let min_r = self.min_active_experts.unwrap_or(1).min(max_r);
                if min_r == max_r {
                    (max_r, max_r, None)
                } else {
                    (max_r, min_r, Some(tau.to_bits()))
                }
            }
            None => (max_r, max_r, None),
        }
    }
}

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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_experts: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expert_mass_threshold: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_active_experts: Option<usize>,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_experts: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expert_mass_threshold: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_active_experts: Option<usize>,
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
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        };
        let empty_val = serde_json::to_value(&empty_req).unwrap();
        assert!(
            empty_val.get("history").is_none(),
            "empty history should be omitted: {empty_val}"
        );
        assert!(empty_val.get("active_experts").is_none());
        assert!(empty_val.get("expert_mass_threshold").is_none());
        assert!(empty_val.get("min_active_experts").is_none());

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
                active_experts,
                expert_mass_threshold,
                min_active_experts,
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
                assert_eq!(active_experts, None);
                assert_eq!(expert_mass_threshold, None);
                assert_eq!(min_active_experts, None);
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
            active_experts: Some(4),
            expert_mass_threshold: Some(0.85),
            min_active_experts: Some(2),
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
                active_experts,
                expert_mass_threshold,
                min_active_experts,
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
                assert_eq!(active_experts, Some(4));
                assert_eq!(expert_mass_threshold, Some(0.85));
                assert_eq!(min_active_experts, Some(2));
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
            active_experts: None,
            expert_mass_threshold: None,
            min_active_experts: None,
        };
        let score_val = serde_json::to_value(&score_req).unwrap();
        assert!(score_val.get("active_experts").is_none());
        assert!(score_val.get("expert_mass_threshold").is_none());
        assert!(score_val.get("min_active_experts").is_none());
        let score_req_json = serde_json::to_string(&score_req).unwrap();
        match serde_json::from_str::<ClientRequest>(&score_req_json).unwrap() {
            ClientRequest::ScoreSequence {
                token_ids,
                score_positions,
                top_k,
                active_experts,
                expert_mass_threshold,
                min_active_experts,
            } => {
                assert_eq!(token_ids, vec![10, 20, 30]);
                assert_eq!(score_positions, vec![0, 1]);
                assert_eq!(top_k, 0);
                assert_eq!(active_experts, None);
                assert_eq!(expert_mass_threshold, None);
                assert_eq!(min_active_experts, None);
            }
            other => panic!("expected ScoreSequence, got {other:?}"),
        }
        let legacy_score = r#"{"type":"score_sequence","token_ids":[1,2],"score_positions":[0],"top_k":4}"#;
        match serde_json::from_str::<ClientRequest>(legacy_score).unwrap() {
            ClientRequest::ScoreSequence {
                active_experts,
                expert_mass_threshold,
                min_active_experts,
                ..
            } => {
                assert_eq!(active_experts, None);
                assert_eq!(expert_mass_threshold, None);
                assert_eq!(min_active_experts, None);
            }
            other => panic!("expected ScoreSequence, got {other:?}"),
        }
        let score_with_routing = ClientRequest::ScoreSequence {
            token_ids: vec![10, 20, 30],
            score_positions: vec![0, 1],
            top_k: 4,
            active_experts: Some(3),
            expert_mass_threshold: Some(0.9),
            min_active_experts: Some(1),
        };
        let score_with_routing_json = serde_json::to_string(&score_with_routing).unwrap();
        match serde_json::from_str::<ClientRequest>(&score_with_routing_json).unwrap() {
            ClientRequest::ScoreSequence {
                active_experts,
                expert_mass_threshold,
                min_active_experts,
                ..
            } => {
                assert_eq!(active_experts, Some(3));
                assert_eq!(expert_mass_threshold, Some(0.9));
                assert_eq!(min_active_experts, Some(1));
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

    #[test]
    fn moe_routing_config_validate_override_and_canonical_key() {
        let def = MoeRoutingConfig::default();
        assert!(def.is_default());
        def.validate(8).unwrap();
        assert_eq!(def.canonical_key(8), (8, 8, None));

        let full_k = MoeRoutingConfig {
            active_experts: Some(8),
            expert_mass_threshold: None,
            min_active_experts: None,
        };
        assert!(!full_k.is_default());
        full_k.validate(8).unwrap();
        assert_eq!(full_k.canonical_key(8), def.canonical_key(8));

        let dyn_cfg = MoeRoutingConfig {
            active_experts: Some(6),
            expert_mass_threshold: Some(0.8),
            min_active_experts: Some(2),
        };
        dyn_cfg.validate(8).unwrap();
        assert_eq!(dyn_cfg.canonical_key(8), (6, 2, Some(0.8_f32.to_bits())));

        // min_r == max_r collapses threshold in canonical_key.
        let collapsed = MoeRoutingConfig {
            active_experts: Some(4),
            expert_mass_threshold: Some(0.7),
            min_active_experts: Some(4),
        };
        collapsed.validate(8).unwrap();
        assert_eq!(collapsed.canonical_key(8), (4, 4, None));

        // Full override semantics: default request inherits server default; non-default replaces it.
        assert_eq!(dyn_cfg.resolve_override(def), dyn_cfg);
        assert_eq!(dyn_cfg.resolve_override(full_k), full_k);

        // Validation errors.
        assert!(def.validate(0).is_err());
        assert!(
            MoeRoutingConfig {
                active_experts: Some(0),
                ..def
            }
            .validate(8)
            .is_err()
        );
        assert!(
            MoeRoutingConfig {
                active_experts: Some(9),
                ..def
            }
            .validate(8)
            .is_err()
        );
        for bad_tau in [0.0, -0.5, 1.01, f32::NAN, f32::INFINITY] {
            assert!(
                MoeRoutingConfig {
                    expert_mass_threshold: Some(bad_tau),
                    ..def
                }
                .validate(8)
                .is_err(),
                "expected invalid tau {bad_tau}"
            );
        }
        assert!(
            MoeRoutingConfig {
                min_active_experts: Some(1),
                ..def
            }
            .validate(8)
            .is_err()
        );
        assert!(
            MoeRoutingConfig {
                active_experts: Some(4),
                expert_mass_threshold: Some(0.8),
                min_active_experts: Some(0),
            }
            .validate(8)
            .is_err()
        );
        assert!(
            MoeRoutingConfig {
                active_experts: Some(4),
                expert_mass_threshold: Some(0.8),
                min_active_experts: Some(5),
            }
            .validate(8)
            .is_err()
        );
    }
}
