use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::InferError;
use crate::generate::{
    PromptLookupIndex, SamplingConfig, emit_token_utf8, init_rng, sample_next_token_inner,
    should_abort_loop, verify_draft_token,
};
use crate::model::{DecodeCache, DecodeCacheCheckpoint, MultiSlotScratch, Qwen4Model, SlotForwardItem};
use crate::tokenizer::{ChatMessage, ParsedAssistantResponse, Qwen4Tokenizer, ReasoningEffort};

const DEFAULT_MAX_BATCH_TOKENS: usize = 256;
const PREFILL_CHUNK: usize = 256;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(1000);

/// Newline-delimited JSON request sent by a client to `droska-infer serve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientRequest {
    Ping,
    StartTurn {
        system: String,
        user: String,
        tools: Vec<Value>,
        effort: String,
        max_tokens: usize,
        temperature: Option<f32>,
    },
    ContinueToolResults {
        outputs: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        call_ids: Vec<Option<String>>,
    },
    ContinueUser {
        message: String,
    },
    Close,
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
    },
    TurnError {
        kind: TurnErrorKind,
        message: String,
        stats: TurnStats,
    },
    Error {
        message: String,
    },
}

struct SlotPool {
    free: Mutex<Vec<usize>>,
    cv: Condvar,
}

impl SlotPool {
    fn new(max_slots: usize) -> Self {
        Self {
            free: Mutex::new((0..max_slots).rev().collect()),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self) -> usize {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(id) = free.pop() {
                return id;
            }
            free = self.cv.wait(free).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn release(&self, slot_id: usize) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        free.push(slot_id);
        self.cv.notify_one();
    }
}

enum SchedCmd {
    StartTurn {
        slot_id: usize,
        system: String,
        user: String,
        tools: Vec<Value>,
        effort: String,
        max_tokens: usize,
        temperature: Option<f32>,
        enqueued_at: Instant,
        reply: Sender<ServerEvent>,
    },
    ContinueToolResults {
        slot_id: usize,
        outputs: Vec<String>,
        enqueued_at: Instant,
        reply: Sender<ServerEvent>,
    },
    ContinueUser {
        slot_id: usize,
        message: String,
        enqueued_at: Instant,
        reply: Sender<ServerEvent>,
    },
    DropSlot {
        slot_id: usize,
    },
    Shutdown,
}

struct ActiveTurn {
    reply: Sender<ServerEvent>,
    max_new_tokens: usize,
    generated_ids: Vec<u32>,
    seen_local: Vec<bool>,
    pending_bytes: Vec<u8>,
    full_text: String,
    pp_tokens: usize,
    pp_ms: f64,
    tg_ms: f64,
    queue_ms: f64,
    last_progress: Instant,
    draft_steps: usize,
    draft_proposed: usize,
    draft_accepted: usize,
}

enum SlotPhase {
    Idle,
    Prefill {
        tokens: Vec<u32>,
        offset: usize,
        turn: ActiveTurn,
    },
    ReadyToSample {
        turn: ActiveTurn,
    },
    ReplayCommit {
        tokens: Vec<u32>,
        turn: ActiveTurn,
    },
    StopForward {
        tokens: Vec<u32>,
        stop_token: Option<u32>,
        aborted_loop: bool,
        turn: ActiveTurn,
    },
}

impl SlotPhase {
    fn is_runnable(&self) -> bool {
        !matches!(self, Self::Idle)
    }
}

struct Slot {
    cache: DecodeCache,
    lookup: PromptLookupIndex,
    effort: ReasoningEffort,
    sampling: SamplingConfig,
    tools: Vec<Value>,
    rng_state: u64,
    checkpoint: DecodeCacheCheckpoint,
    cands: Vec<(u32, f32)>,
    draft_buf: Vec<u32>,
    logits_buf: Vec<f32>,
    phase: SlotPhase,
}

enum PreparedStep {
    Prefill {
        tokens: Vec<u32>,
        logits_start: usize,
        is_final: bool,
        offset: usize,
        full_tokens: Vec<u32>,
        turn: ActiveTurn,
    },
    DecodeSingle {
        token: u32,
        turn: ActiveTurn,
    },
    DecodeDraft {
        tokens: Vec<u32>,
        draft_len: usize,
        turn: ActiveTurn,
    },
    ReplayCommit {
        tokens: Vec<u32>,
        turn: ActiveTurn,
    },
    StopForward {
        tokens: Vec<u32>,
        stop_token: Option<u32>,
        aborted_loop: bool,
        turn: ActiveTurn,
    },
}

impl PreparedStep {
    fn tokens(&self) -> &[u32] {
        match self {
            Self::Prefill { tokens, .. }
            | Self::DecodeDraft { tokens, .. }
            | Self::ReplayCommit { tokens, .. }
            | Self::StopForward { tokens, .. } => tokens,
            Self::DecodeSingle { token, .. } => std::slice::from_ref(token),
        }
    }

    fn logits_start(&self) -> usize {
        match self {
            Self::Prefill { logits_start, .. } => *logits_start,
            Self::DecodeSingle { .. } | Self::DecodeDraft { .. } => 0,
            Self::ReplayCommit { tokens, .. } => tokens.len() - 1,
            Self::StopForward { tokens, .. } => tokens.len(),
        }
    }

    fn out_rows(&self) -> usize {
        self.tokens().len() - self.logits_start()
    }
}

fn finish_turn(
    tokenizer: &Qwen4Tokenizer,
    tools: &[Value],
    effort: ReasoningEffort,
    stop_token: Option<u32>,
    aborted_loop: bool,
    turn: ActiveTurn,
) {
    let tg_tokens = turn.generated_ids.len() + usize::from(stop_token.is_some());
    let stats = TurnStats {
        pp_tokens: turn.pp_tokens,
        pp_ms: turn.pp_ms,
        tg_tokens,
        tg_ms: turn.tg_ms,
        queue_ms: turn.queue_ms,
        draft_steps: turn.draft_steps,
        draft_proposed: turn.draft_proposed,
        draft_accepted: turn.draft_accepted,
    };
    let event = if aborted_loop {
        ServerEvent::TurnError {
            kind: TurnErrorKind::AbortedLoop,
            message: "local Qwen4 entered a repetition loop".to_owned(),
            stats,
        }
    } else if stop_token.is_none() {
        ServerEvent::TurnError {
            kind: TurnErrorKind::MaxTokens,
            message: "local Qwen4 response hit max_tokens before stop token".to_owned(),
            stats,
        }
    } else {
        match tokenizer.parse_generated_turn_with_tools(&turn.generated_ids, effort, tools) {
            Ok(parsed) => ServerEvent::Done { parsed, stats },
            Err(InferError::Tokenizer(message)) => ServerEvent::TurnError {
                kind: TurnErrorKind::Malformed,
                message,
                stats,
            },
            Err(err) => ServerEvent::Error {
                message: err.to_string(),
            },
        }
    };
    let _ = turn.reply.send(event);
}

fn emit_chunk(
    tokenizer: &Qwen4Tokenizer,
    token_id: u32,
    turn: &mut ActiveTurn,
) -> Result<(), InferError> {
    let mut err_msg = None;
    emit_token_utf8(
        tokenizer,
        token_id,
        &mut turn.pending_bytes,
        &mut turn.full_text,
        |chunk| {
            if !chunk.is_empty() && turn.reply.send(ServerEvent::Chunk { text: chunk.to_owned() }).is_err() {
                err_msg = Some("client disconnected".to_owned());
            }
        },
    )?;
    if let Some(msg) = err_msg {
        return Err(InferError::InvalidConfig(msg));
    }
    Ok(())
}

fn send_progress(turn: &mut ActiveTurn, is_prefill: bool, prefill_done: usize) {
    let pp_tokens = if is_prefill {
        prefill_done
    } else {
        turn.pp_tokens
    };
    let _ = turn.reply.send(ServerEvent::Progress {
        pp_tokens,
        pp_ms: turn.pp_ms,
        tg_tokens: turn.generated_ids.len(),
        tg_ms: turn.tg_ms,
        queue_ms: turn.queue_ms,
        draft_steps: turn.draft_steps,
        draft_proposed: turn.draft_proposed,
        draft_accepted: turn.draft_accepted,
    });
    turn.last_progress = Instant::now();
}

fn maybe_send_progress(turn: &mut ActiveTurn, is_prefill: bool, prefill_done: usize) {
    if turn.last_progress.elapsed() < PROGRESS_INTERVAL {
        return;
    }
    send_progress(turn, is_prefill, prefill_done);
}

fn enqueue_pp(pp_queue: &mut VecDeque<usize>, slot_id: usize) {
    if !pp_queue.contains(&slot_id) {
        pp_queue.push_back(slot_id);
    }
}

fn handle_cmd(
    cmd: SchedCmd,
    model: &Qwen4Model,
    tokenizer: &Qwen4Tokenizer,
    slots: &mut [Option<Slot>],
    pp_queue: &mut VecDeque<usize>,
    pool: &SlotPool,
) -> bool {
    let vocab = model.config.lm_head_vocab_size;
    match cmd {
        SchedCmd::Shutdown => return false,
        SchedCmd::DropSlot { slot_id } => {
            pp_queue.retain(|&id| id != slot_id);
            if slots[slot_id].take().is_some() {
                pool.release(slot_id);
            }
        }
        SchedCmd::StartTurn {
            slot_id,
            system,
            user,
            tools,
            effort,
            max_tokens,
            temperature,
            enqueued_at,
            reply,
        } => {
            let init = (|| -> Result<Slot, InferError> {
                let parsed_effort = ReasoningEffort::parse(&effort)?;
                let sampling = SamplingConfig::qwen4_with_temperature(parsed_effort, temperature);
                let msgs = [ChatMessage::system(system), ChatMessage::user(user)];
                let prompt_ids = tokenizer.encode_chat(&msgs, &tools, true, parsed_effort, true)?;
                if prompt_ids.is_empty() {
                    return Err(InferError::InvalidConfig("empty encoded prompt".into()));
                }
                let rng_state = init_rng(sampling.seed)?;
                let use_presence =
                    sampling.presence_penalty.is_finite() && sampling.presence_penalty != 0.0;
                let now = Instant::now();
                let queue_ms = enqueued_at.elapsed().as_secs_f64() * 1000.0;
                let pp_tokens = prompt_ids.len();
                let lookup = PromptLookupIndex::from_tokens(&prompt_ids);
                Ok(Slot {
                    cache: model.new_cache(),
                    lookup,
                    effort: parsed_effort,
                    sampling,
                    tools,
                    rng_state,
                    checkpoint: DecodeCacheCheckpoint::default(),
                    cands: Vec::new(),
                    draft_buf: Vec::new(),
                    logits_buf: Vec::new(),
                    phase: SlotPhase::Prefill {
                        tokens: prompt_ids,
                        offset: 0,
                        turn: ActiveTurn {
                            reply: reply.clone(),
                            max_new_tokens: max_tokens,
                            generated_ids: Vec::new(),
                            seen_local: if use_presence { vec![false; vocab] } else { Vec::new() },
                            pending_bytes: Vec::new(),
                            full_text: String::new(),
                            pp_tokens,
                            pp_ms: 0.0,
                            tg_ms: 0.0,
                            queue_ms,
                            last_progress: now,
                            draft_steps: 0,
                            draft_proposed: 0,
                            draft_accepted: 0,
                        },
                    },
                })
            })();
            match init {
                Ok(slot) => {
                    slots[slot_id] = Some(slot);
                    enqueue_pp(pp_queue, slot_id);
                }
                Err(err) => {
                    let _ = reply.send(ServerEvent::Error {
                        message: err.to_string(),
                    });
                }
            }
        }
        SchedCmd::ContinueToolResults {
            slot_id,
            outputs,
            enqueued_at,
            reply,
        } => {
            let Some(slot) = slots[slot_id].as_mut() else {
                let _ = reply.send(ServerEvent::Error {
                    message: "session slot not initialized".into(),
                });
                return true;
            };
            let refs: Vec<&str> = outputs.iter().map(String::as_str).collect();
            match tokenizer.encode_tool_turns_suffix(&refs, slot.effort) {
                Ok(suffix) => {
                    if start_continuation_turn(slot, suffix, vocab, enqueued_at, reply) {
                        enqueue_pp(pp_queue, slot_id);
                    }
                }
                Err(err) => {
                    let _ = reply.send(ServerEvent::Error {
                        message: err.to_string(),
                    });
                }
            }
        }
        SchedCmd::ContinueUser {
            slot_id,
            message,
            enqueued_at,
            reply,
        } => {
            let Some(slot) = slots[slot_id].as_mut() else {
                let _ = reply.send(ServerEvent::Error {
                    message: "session slot not initialized".into(),
                });
                return true;
            };
            match tokenizer.encode_user_turn_suffix(&message, slot.effort) {
                Ok(suffix) => {
                    if start_continuation_turn(slot, suffix, vocab, enqueued_at, reply) {
                        enqueue_pp(pp_queue, slot_id);
                    }
                }
                Err(err) => {
                    let _ = reply.send(ServerEvent::Error {
                        message: err.to_string(),
                    });
                }
            }
        }
    }
    true
}

fn start_continuation_turn(
    slot: &mut Slot,
    suffix: Vec<u32>,
    vocab: usize,
    enqueued_at: Instant,
    reply: Sender<ServerEvent>,
) -> bool {
    if suffix.is_empty() {
        let _ = reply.send(ServerEvent::Error {
            message: "empty continuation suffix".into(),
        });
        return false;
    }
    slot.lookup.push_slice(&suffix);
    let use_presence =
        slot.sampling.presence_penalty.is_finite() && slot.sampling.presence_penalty != 0.0;
    let now = Instant::now();
    let queue_ms = enqueued_at.elapsed().as_secs_f64() * 1000.0;
    let pp_tokens = suffix.len();
    slot.phase = SlotPhase::Prefill {
        tokens: suffix,
        offset: 0,
        turn: ActiveTurn {
            reply,
            max_new_tokens: match &slot.phase {
                SlotPhase::Idle => 0,
                SlotPhase::Prefill { turn, .. }
                | SlotPhase::ReadyToSample { turn, .. }
                | SlotPhase::ReplayCommit { turn, .. }
                | SlotPhase::StopForward { turn, .. } => turn.max_new_tokens,
            },
            generated_ids: Vec::new(),
            seen_local: if use_presence { vec![false; vocab] } else { Vec::new() },
            pending_bytes: Vec::new(),
            full_text: String::new(),
            pp_tokens,
            pp_ms: 0.0,
            tg_ms: 0.0,
            queue_ms,
            last_progress: now,
            draft_steps: 0,
            draft_proposed: 0,
            draft_accepted: 0,
        },
    };
    true
}

fn scheduler_loop(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    max_slots: usize,
    pool: Arc<SlotPool>,
    cmd_rx: Receiver<SchedCmd>,
) {
    let vocab = model.config.lm_head_vocab_size;
    crate::pool::pin_current_to_core0();
    let mut slots: Vec<Option<Slot>> = (0..max_slots).map(|_| None).collect();
    let mut pp_queue: VecDeque<usize> = VecDeque::new();
    let mut slot_max_tokens: Vec<usize> = vec![0; max_slots];
    let mut scratch: MultiSlotScratch = model.new_multi_slot_scratch(DEFAULT_MAX_BATCH_TOKENS);
    let mut out_logits: Vec<f32> = Vec::new();

    loop {
        // Drain all queued commands without blocking when work is active; block when idle.
        let any_runnable = slots
            .iter()
            .any(|s| s.as_ref().is_some_and(|sl| sl.phase.is_runnable()));
        if !any_runnable {
            match cmd_rx.recv() {
                Ok(cmd) => {
                    let slot_meta = match &cmd {
                        SchedCmd::StartTurn { slot_id, max_tokens, .. } => Some((*slot_id, *max_tokens)),
                        _ => None,
                    };
                    if !handle_cmd(cmd, &model, &tokenizer, &mut slots, &mut pp_queue, &pool) {
                        break;
                    }
                    if let Some((sid, mt)) = slot_meta {
                        slot_max_tokens[sid] = mt;
                        if let Some(slot) = slots[sid].as_mut()
                            && let SlotPhase::Prefill { turn, .. } = &mut slot.phase
                        {
                            turn.max_new_tokens = mt;
                        }
                    }
                }
                Err(_) => break,
            }
        }
        loop {
            match cmd_rx.try_recv() {
                Ok(cmd) => {
                    let slot_meta = match &cmd {
                        SchedCmd::StartTurn { slot_id, max_tokens, .. } => Some((*slot_id, *max_tokens)),
                        _ => None,
                    };
                    let restore_max = match &cmd {
                        SchedCmd::ContinueToolResults { slot_id, .. }
                        | SchedCmd::ContinueUser { slot_id, .. } => Some(*slot_id),
                        _ => None,
                    };
                    if !handle_cmd(cmd, &model, &tokenizer, &mut slots, &mut pp_queue, &pool) {
                        return;
                    }
                    if let Some((sid, mt)) = slot_meta {
                        slot_max_tokens[sid] = mt;
                    }
                    if let Some(sid) = restore_max
                        && let Some(slot) = slots[sid].as_mut()
                        && let SlotPhase::Prefill { turn, .. } = &mut slot.phase
                    {
                        turn.max_new_tokens = slot_max_tokens[sid];
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            }
        }

        while let Some(&front) = pp_queue.front() {
            let is_pp = slots[front]
                .as_ref()
                .is_some_and(|sl| matches!(sl.phase, SlotPhase::Prefill { .. }));
            if is_pp {
                break;
            }
            pp_queue.pop_front();
        }

        let runnable_count = slots
            .iter()
            .filter(|s| s.as_ref().is_some_and(|sl| sl.phase.is_runnable()))
            .count();
        if runnable_count == 0 {
            continue;
        }

        // Strict PP-first policy: if any prefill is queued, run ONLY the head PP slot;
        // otherwise batch all runnable TG slots together.
        let step_t0 = Instant::now();
        let mut prepared: Vec<(usize, PreparedStep)> = Vec::with_capacity(runnable_count);
        let mut drop_ids: Vec<usize> = Vec::new();
        let mut used_tokens = 0usize;

        if let Some(&pp_sid) = pp_queue.front() {
            let slot = slots[pp_sid].as_mut().expect("front pp_queue slot exists");
            let phase = std::mem::replace(&mut slot.phase, SlotPhase::Idle);
            let SlotPhase::Prefill {
                tokens,
                offset,
                turn,
            } = phase
            else {
                unreachable!("front pp_queue slot validated as Prefill");
            };
            let rem = tokens.len() - offset;
            let chunk_len = rem.min(PREFILL_CHUNK);
            let is_final = offset + chunk_len == tokens.len();
            let sub = tokens[offset..offset + chunk_len].to_vec();
            let logits_start = if is_final { chunk_len - 1 } else { chunk_len };
            prepared.push((
                pp_sid,
                PreparedStep::Prefill {
                    tokens: sub,
                    logits_start,
                    is_final,
                    offset: offset + chunk_len,
                    full_tokens: tokens,
                    turn,
                },
            ));
        } else {
            for (slot_id, slot_opt) in slots.iter_mut().enumerate() {
                let Some(slot) = slot_opt.as_mut() else {
                    continue;
                };
                let phase = std::mem::replace(&mut slot.phase, SlotPhase::Idle);
                match phase {
                    SlotPhase::Idle => {}
                    SlotPhase::Prefill { .. } => unreachable!("pp_queue empty when scheduling TG"),
                    SlotPhase::ReplayCommit { tokens, turn } => {
                        if used_tokens + tokens.len() > DEFAULT_MAX_BATCH_TOKENS {
                            slot.phase = SlotPhase::ReplayCommit { tokens, turn };
                            continue;
                        }
                        used_tokens += tokens.len();
                        prepared.push((slot_id, PreparedStep::ReplayCommit { tokens, turn }));
                    }
                    SlotPhase::StopForward {
                        tokens,
                        stop_token,
                        aborted_loop,
                        turn,
                    } => {
                        if used_tokens + tokens.len() > DEFAULT_MAX_BATCH_TOKENS {
                            slot.phase = SlotPhase::StopForward {
                                tokens,
                                stop_token,
                                aborted_loop,
                                turn,
                            };
                            continue;
                        }
                        used_tokens += tokens.len();
                        prepared.push((
                            slot_id,
                            PreparedStep::StopForward {
                                tokens,
                                stop_token,
                                aborted_loop,
                                turn,
                            },
                        ));
                    }
                    SlotPhase::ReadyToSample { mut turn } => {
                        if turn.generated_ids.len() >= turn.max_new_tokens {
                            finish_turn(
                                &tokenizer,
                                &slot.tools,
                                slot.effort,
                                None,
                                false,
                                turn,
                            );
                            continue;
                        }
                        let use_presence = !turn.seen_local.is_empty();
                        let local_id = sample_next_token_inner(
                            &slot.logits_buf,
                            &slot.sampling,
                            &turn.seen_local,
                            &mut slot.rng_state,
                            &mut slot.cands,
                        );
                        let next_id = model.map_local_to_global(local_id);
                        if model.gen_config.eos_token_ids.contains(&next_id) {
                            slot.lookup.push(next_id);
                            if used_tokens + 1 > DEFAULT_MAX_BATCH_TOKENS {
                                slot.phase = SlotPhase::StopForward {
                                    tokens: vec![next_id],
                                    stop_token: Some(next_id),
                                    aborted_loop: false,
                                    turn,
                                };
                            } else {
                                used_tokens += 1;
                                prepared.push((
                                    slot_id,
                                    PreparedStep::StopForward {
                                        tokens: vec![next_id],
                                        stop_token: Some(next_id),
                                        aborted_loop: false,
                                        turn,
                                    },
                                ));
                            }
                            continue;
                        }
                        if use_presence {
                            turn.seen_local[local_id as usize] = true;
                        }
                        turn.generated_ids.push(next_id);
                        if emit_chunk(&tokenizer, next_id, &mut turn).is_err() {
                            drop_ids.push(slot_id);
                            continue;
                        }
                        if slot.sampling.abort_on_loop
                            && turn.generated_ids.len() >= 128
                            && turn.generated_ids.len().is_multiple_of(64)
                            && should_abort_loop(&turn.generated_ids)
                        {
                            let im_end = model.gen_config.eos_token_ids[0];
                            slot.lookup.push(next_id);
                            slot.lookup.push(im_end);
                            let toks = vec![next_id, im_end];
                            if used_tokens + toks.len() > DEFAULT_MAX_BATCH_TOKENS {
                                slot.phase = SlotPhase::StopForward {
                                    tokens: toks,
                                    stop_token: None,
                                    aborted_loop: true,
                                    turn,
                                };
                            } else {
                                used_tokens += toks.len();
                                prepared.push((
                                    slot_id,
                                    PreparedStep::StopForward {
                                        tokens: toks,
                                        stop_token: None,
                                        aborted_loop: true,
                                        turn,
                                    },
                                ));
                            }
                            continue;
                        }
                        let remaining = turn.max_new_tokens - turn.generated_ids.len();
                        let max_draft = if remaining >= 2 {
                            slot.sampling.prompt_lookup_draft.min(remaining - 1)
                        } else {
                            0
                        };
                        slot.lookup
                            .push_and_draft(next_id, max_draft, &model, &mut slot.draft_buf);
                        if remaining == 0 {
                            if used_tokens + 1 > DEFAULT_MAX_BATCH_TOKENS {
                                slot.phase = SlotPhase::StopForward {
                                    tokens: vec![next_id],
                                    stop_token: None,
                                    aborted_loop: false,
                                    turn,
                                };
                            } else {
                                used_tokens += 1;
                                prepared.push((
                                    slot_id,
                                    PreparedStep::StopForward {
                                        tokens: vec![next_id],
                                        stop_token: None,
                                        aborted_loop: false,
                                        turn,
                                    },
                                ));
                            }
                            continue;
                        }
                        if slot.draft_buf.is_empty() {
                            if used_tokens + 1 > DEFAULT_MAX_BATCH_TOKENS {
                                // Requeue ready state on the rare overflow tick.
                                slot.phase = SlotPhase::ReplayCommit {
                                    tokens: vec![next_id],
                                    turn,
                                };
                                continue;
                            }
                            used_tokens += 1;
                            prepared.push((
                                slot_id,
                                PreparedStep::DecodeSingle {
                                    token: next_id,
                                    turn,
                                },
                            ));
                        } else {
                            let draft_len = slot.draft_buf.len();
                            let need = 1 + draft_len;
                            if used_tokens + need > DEFAULT_MAX_BATCH_TOKENS {
                                slot.phase = SlotPhase::ReplayCommit {
                                    tokens: vec![next_id],
                                    turn,
                                };
                                continue;
                            }
                            turn.draft_steps += 1;
                            turn.draft_proposed += draft_len;
                            slot.cache.save_checkpoint(&mut slot.checkpoint);
                            let mut toks = Vec::with_capacity(need);
                            toks.push(next_id);
                            toks.extend_from_slice(&slot.draft_buf);
                            used_tokens += need;
                            prepared.push((
                                slot_id,
                                PreparedStep::DecodeDraft {
                                    tokens: toks,
                                    draft_len,
                                    turn,
                                },
                            ));
                        }
                    }
                }
            }
        }

        for sid in drop_ids {
            pp_queue.retain(|&id| id != sid);
            if slots[sid].take().is_some() {
                pool.release(sid);
            }
        }
        if prepared.is_empty() {
            continue;
        }

        // Stage 2: run ONE batched multi-slot forward pass across prepared step(s).
        let total_out_rows: usize = prepared.iter().map(|(_, p)| p.out_rows()).sum();
        out_logits.resize(total_out_rows * vocab, 0.0);
        {
            // Extract disjoint mutable references to each slot's DecodeCache.
            let mut slot_refs: Vec<(usize, *mut DecodeCache)> = Vec::with_capacity(prepared.len());
            for &(sid, _) in &prepared {
                let cache_ptr: *mut DecodeCache = &mut slots[sid].as_mut().unwrap().cache;
                slot_refs.push((sid, cache_ptr));
            }
            let mut items: Vec<SlotForwardItem<'_>> = prepared
                .iter()
                .zip(slot_refs.iter())
                .map(|((_, step), &(_, cache_ptr))| SlotForwardItem {
                    // SAFETY: Every `sid` in `prepared` appears at most once, so `cache_ptr`s are strictly disjoint.
                    cache: unsafe { &mut *cache_ptr },
                    tokens: step.tokens(),
                    logits_start: step.logits_start(),
                })
                .collect();
            model.forward_multi_slot_into(&mut items, &mut scratch, &mut out_logits);
        }
        let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;

        // Attribute wait time to every runnable slot paused/queued during this step.
        for slot in slots.iter_mut().flatten() {
            match &mut slot.phase {
                SlotPhase::Idle => {}
                SlotPhase::Prefill { offset, turn, .. } => {
                    turn.queue_ms += step_ms;
                    maybe_send_progress(turn, true, *offset);
                }
                SlotPhase::ReadyToSample { turn }
                | SlotPhase::ReplayCommit { turn, .. }
                | SlotPhase::StopForward { turn, .. } => {
                    turn.queue_ms += step_ms;
                    maybe_send_progress(turn, false, 0);
                }
            }
        }

        // Stage 3: consume each slot's output logits and update slot states.
        let mut logit_row_off = 0usize;
        let mut post_drop_ids: Vec<usize> = Vec::new();
        for (slot_id, step) in prepared {
            let n_rows = step.out_rows();
            let slot_logits = &out_logits[logit_row_off * vocab..(logit_row_off + n_rows) * vocab];
            logit_row_off += n_rows;
            let Some(slot) = slots[slot_id].as_mut() else {
                continue;
            };
            match step {
                PreparedStep::Prefill {
                    is_final,
                    offset,
                    full_tokens,
                    mut turn,
                    ..
                } => {
                    turn.pp_ms += step_ms;
                    if is_final {
                        if pp_queue.front() == Some(&slot_id) {
                            pp_queue.pop_front();
                        }
                        send_progress(&mut turn, true, offset);
                        slot.logits_buf.resize(slot_logits.len(), 0.0);
                        slot.logits_buf.copy_from_slice(slot_logits);
                        slot.phase = SlotPhase::ReadyToSample { turn };
                    } else {
                        maybe_send_progress(&mut turn, true, offset);
                        slot.phase = SlotPhase::Prefill {
                            tokens: full_tokens,
                            offset,
                            turn,
                        };
                    }
                }
                PreparedStep::DecodeSingle { mut turn, .. } => {
                    turn.tg_ms += step_ms;
                    maybe_send_progress(&mut turn, false, 0);
                    slot.logits_buf.resize(slot_logits.len(), 0.0);
                    slot.logits_buf.copy_from_slice(slot_logits);
                    slot.phase = SlotPhase::ReadyToSample { turn };
                }
                PreparedStep::ReplayCommit { mut turn, .. } => {
                    turn.tg_ms += step_ms;
                    maybe_send_progress(&mut turn, false, 0);
                    slot.logits_buf.resize(slot_logits.len(), 0.0);
                    slot.logits_buf.copy_from_slice(slot_logits);
                    slot.phase = SlotPhase::ReadyToSample { turn };
                }
                PreparedStep::StopForward {
                    stop_token,
                    aborted_loop,
                    mut turn,
                    ..
                } => {
                    turn.tg_ms += step_ms;
                    finish_turn(
                        &tokenizer,
                        &slot.tools,
                        slot.effort,
                        stop_token,
                        aborted_loop,
                        turn,
                    );
                    slot.phase = SlotPhase::Idle;
                }
                PreparedStep::DecodeDraft {
                    tokens,
                    draft_len,
                    mut turn,
                } => {
                    turn.tg_ms += step_ms;
                    let next_id = tokens[0];
                    let drafts = &tokens[1..];
                    let mut turn_opt = Some(turn);
                    let use_presence = !turn_opt.as_ref().unwrap().seen_local.is_empty();
                    let mut all_accepted = true;
                    let mut disconnected = false;
                    for j in 0..draft_len {
                        let d_global = drafts[j];
                        let d_local = model
                            .map_global_to_local(d_global)
                            .expect("draft token filtered to lm_head vocab");
                        let row = &slot_logits[j * vocab..(j + 1) * vocab];
                        let (chosen_local, accepted) = verify_draft_token(
                            row,
                            d_local,
                            &slot.sampling,
                            &turn_opt.as_ref().unwrap().seen_local,
                            &mut slot.rng_state,
                            &mut slot.cands,
                        );
                        let chosen_global = model.map_local_to_global(chosen_local);
                        if accepted {
                            let t = turn_opt.as_mut().unwrap();
                            t.draft_accepted += 1;
                            if use_presence {
                                t.seen_local[chosen_local as usize] = true;
                            }
                            t.generated_ids.push(chosen_global);
                            if emit_chunk(&tokenizer, chosen_global, t).is_err() {
                                disconnected = true;
                                break;
                            }
                            slot.lookup.push(chosen_global);
                            if slot.sampling.abort_on_loop
                                && t.generated_ids.len() >= 128
                                && t.generated_ids.len().is_multiple_of(64)
                                && should_abort_loop(&t.generated_ids)
                            {
                                let im_end = model.gen_config.eos_token_ids[0];
                                slot.cache.restore_checkpoint_swap(&mut slot.checkpoint);
                                let mut commit = Vec::with_capacity(j + 3);
                                commit.push(next_id);
                                commit.extend_from_slice(&drafts[..=j]);
                                commit.push(im_end);
                                slot.lookup.push(im_end);
                                slot.phase = SlotPhase::StopForward {
                                    tokens: commit,
                                    stop_token: None,
                                    aborted_loop: true,
                                    turn: turn_opt.take().unwrap(),
                                };
                                break;
                            }
                            continue;
                        }

                        all_accepted = false;
                        slot.cache.restore_checkpoint_swap(&mut slot.checkpoint);
                        let mut commit = Vec::with_capacity(j + 3);
                        commit.push(next_id);
                        commit.extend_from_slice(&drafts[..j]);
                        commit.push(chosen_global);
                        if model.gen_config.eos_token_ids.contains(&chosen_global) {
                            slot.lookup.push(chosen_global);
                            slot.phase = SlotPhase::StopForward {
                                tokens: commit,
                                stop_token: Some(chosen_global),
                                aborted_loop: false,
                                turn: turn_opt.take().unwrap(),
                            };
                            break;
                        }
                        let t = turn_opt.as_mut().unwrap();
                        if use_presence {
                            t.seen_local[chosen_local as usize] = true;
                        }
                        t.generated_ids.push(chosen_global);
                        if emit_chunk(&tokenizer, chosen_global, t).is_err() {
                            disconnected = true;
                            break;
                        }
                        slot.lookup.push(chosen_global);
                        if slot.sampling.abort_on_loop
                            && t.generated_ids.len() >= 128
                            && t.generated_ids.len().is_multiple_of(64)
                            && should_abort_loop(&t.generated_ids)
                        {
                            let im_end = model.gen_config.eos_token_ids[0];
                            commit.push(im_end);
                            slot.lookup.push(im_end);
                            slot.phase = SlotPhase::StopForward {
                                tokens: commit,
                                stop_token: None,
                                aborted_loop: true,
                                turn: turn_opt.take().unwrap(),
                            };
                        } else if t.generated_ids.len() == t.max_new_tokens {
                            slot.phase = SlotPhase::StopForward {
                                tokens: commit,
                                stop_token: None,
                                aborted_loop: false,
                                turn: turn_opt.take().unwrap(),
                            };
                        } else {
                            slot.phase = SlotPhase::ReplayCommit {
                                tokens: commit,
                                turn: turn_opt.take().unwrap(),
                            };
                        }
                        break;
                    }
                    if disconnected {
                        post_drop_ids.push(slot_id);
                    } else if all_accepted
                        && let Some(mut turn) = turn_opt
                    {
                        maybe_send_progress(&mut turn, false, 0);
                        let bonus = &slot_logits[draft_len * vocab..(draft_len + 1) * vocab];
                        slot.logits_buf.resize(bonus.len(), 0.0);
                        slot.logits_buf.copy_from_slice(bonus);
                        slot.phase = SlotPhase::ReadyToSample { turn };
                    }
                }
            }
        }
        for sid in post_drop_ids {
            pp_queue.retain(|&id| id != sid);
            if slots[sid].take().is_some() {
                pool.release(sid);
            }
        }
    }
}

fn write_event(writer: &mut impl Write, event: &ServerEvent) -> Result<(), std::io::Error> {
    let line = serde_json::to_string(event)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    writer.write_all(line.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()
}

fn handle_client<R: Read, W: Write>(
    mut reader: BufReader<R>,
    mut writer: W,
    max_slots: usize,
    pool: Arc<SlotPool>,
    cmd_tx: Sender<SchedCmd>,
) {
    let mut acquired_slot: Option<usize> = None;
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: ClientRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let _ = write_event(
                    &mut writer,
                    &ServerEvent::Error {
                        message: format!("invalid request JSON: {err}"),
                    },
                );
                break;
            }
        };
        match req {
            ClientRequest::Ping => {
                if write_event(&mut writer, &ServerEvent::Pong { max_slots }).is_err() {
                    break;
                }
            }
            ClientRequest::Close => break,
            ClientRequest::StartTurn {
                system,
                user,
                tools,
                effort,
                max_tokens,
                temperature,
            } => {
                let enqueued_at = Instant::now();
                let slot_id = *acquired_slot.get_or_insert_with(|| pool.acquire());
                let (ev_tx, ev_rx) = mpsc::channel();
                if cmd_tx
                    .send(SchedCmd::StartTurn {
                        slot_id,
                        system,
                        user,
                        tools,
                        effort,
                        max_tokens,
                        temperature,
                        enqueued_at,
                        reply: ev_tx,
                    })
                    .is_err()
                {
                    break;
                }
                if !forward_turn_events(&mut writer, ev_rx) {
                    break;
                }
            }
            ClientRequest::ContinueToolResults { outputs, .. } => {
                let Some(slot_id) = acquired_slot else {
                    let _ = write_event(
                        &mut writer,
                        &ServerEvent::Error {
                            message: "continue_tool_results sent before start_turn".into(),
                        },
                    );
                    break;
                };
                let (ev_tx, ev_rx) = mpsc::channel();
                let enqueued_at = Instant::now();
                if cmd_tx
                    .send(SchedCmd::ContinueToolResults {
                        slot_id,
                        outputs,
                        enqueued_at,
                        reply: ev_tx,
                    })
                    .is_err()
                {
                    break;
                }
                if !forward_turn_events(&mut writer, ev_rx) {
                    break;
                }
            }
            ClientRequest::ContinueUser { message } => {
                let Some(slot_id) = acquired_slot else {
                    let _ = write_event(
                        &mut writer,
                        &ServerEvent::Error {
                            message: "continue_user sent before start_turn".into(),
                        },
                    );
                    break;
                };
                let (ev_tx, ev_rx) = mpsc::channel();
                let enqueued_at = Instant::now();
                if cmd_tx
                    .send(SchedCmd::ContinueUser {
                        slot_id,
                        message,
                        enqueued_at,
                        reply: ev_tx,
                    })
                    .is_err()
                {
                    break;
                }
                if !forward_turn_events(&mut writer, ev_rx) {
                    break;
                }
            }
        }
    }

    if let Some(slot_id) = acquired_slot {
        let _ = cmd_tx.send(SchedCmd::DropSlot { slot_id });
    }
}

fn forward_turn_events(writer: &mut impl Write, ev_rx: Receiver<ServerEvent>) -> bool {
    for ev in ev_rx {
        let terminal = matches!(
            ev,
            ServerEvent::Done { .. } | ServerEvent::TurnError { .. } | ServerEvent::Error { .. }
        );
        if write_event(writer, &ev).is_err() {
            return false;
        }
        if terminal {
            return true;
        }
    }
    false
}

/// Start a continuous-batching inference server using an already-loaded model and tokenizer.
/// Returns the bound socket address and a shutdown sender + scheduler handle.
pub fn start_server_with_model(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    listen_addr: &str,
    max_slots: usize,
) -> Result<(SocketAddr, JoinHandle<()>, JoinHandle<()>), InferError> {
    if max_slots == 0 {
        return Err(InferError::InvalidConfig("max_slots must be >= 1".into()));
    }
    let listener = TcpListener::bind(listen_addr).map_err(|err| {
        InferError::InvalidConfig(format!("failed to bind {listen_addr}: {err}"))
    })?;
    let bound_addr = listener.local_addr()?;
    let pool = Arc::new(SlotPool::new(max_slots));
    let (cmd_tx, cmd_rx) = mpsc::channel();

    let sched_pool = Arc::clone(&pool);
    let sched_handle = thread::spawn(move || {
        scheduler_loop(model, tokenizer, max_slots, sched_pool, cmd_rx);
    });

    let accept_handle = thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else {
                continue;
            };
            let pool_c = Arc::clone(&pool);
            let tx_c = cmd_tx.clone();
            thread::spawn(move || {
                let _ = stream.set_nodelay(true);
                let Ok(read_stream) = stream.try_clone() else {
                    return;
                };
                handle_client(BufReader::new(read_stream), stream, max_slots, pool_c, tx_c);
            });
        }
        let _ = cmd_tx.send(SchedCmd::Shutdown);
    });

    Ok((bound_addr, accept_handle, sched_handle))
}

/// Start a continuous-batching inference server bound to a Unix domain socket.
#[cfg(unix)]
pub fn start_server_with_model_on_unix(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    socket_path: &Path,
    max_slots: usize,
) -> Result<(PathBuf, JoinHandle<()>, JoinHandle<()>), InferError> {
    use std::os::unix::net::UnixListener;

    if max_slots == 0 {
        return Err(InferError::InvalidConfig("max_slots must be >= 1".into()));
    }
    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    if socket_path.symlink_metadata().is_ok() {
        std::fs::remove_file(socket_path)?;
    }
    let listener = UnixListener::bind(socket_path).map_err(|err| {
        InferError::InvalidConfig(format!("failed to bind unix:{}: {err}", socket_path.display()))
    })?;
    let bound_path = socket_path.to_path_buf();
    let pool = Arc::new(SlotPool::new(max_slots));
    let (cmd_tx, cmd_rx) = mpsc::channel();

    let sched_pool = Arc::clone(&pool);
    let sched_handle = thread::spawn(move || {
        scheduler_loop(model, tokenizer, max_slots, sched_pool, cmd_rx);
    });

    let accept_handle = thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else {
                continue;
            };
            let pool_c = Arc::clone(&pool);
            let tx_c = cmd_tx.clone();
            thread::spawn(move || {
                let Ok(read_stream) = stream.try_clone() else {
                    return;
                };
                handle_client(BufReader::new(read_stream), stream, max_slots, pool_c, tx_c);
            });
        }
        let _ = cmd_tx.send(SchedCmd::Shutdown);
    });

    Ok((bound_path, accept_handle, sched_handle))
}

/// Load Qwen4 from `model_dir`, bind `listen_addr` (`HOST:PORT` or `unix:PATH`), print `READY listen=<addr> max_slots=<n>` on stdout, and serve forever.
pub fn run_server(model_dir: &Path, listen_addr: &str, max_slots: usize) -> Result<(), InferError> {
    let load_start = Instant::now();
    let tokenizer = Arc::new(Qwen4Tokenizer::load(model_dir)?);
    let model = Arc::new(Qwen4Model::load(model_dir)?);
    let load_s = load_start.elapsed().as_secs_f64();
    eprintln!(
        "[droska-infer] loaded model from {} in {load_s:.2}s (max_slots={max_slots})",
        model_dir.display()
    );

    let (ready_listen, accept_handle, sched_handle) = if let Some(sock_str) =
        listen_addr.strip_prefix("unix:")
    {
        #[cfg(unix)]
        {
            let (bound_path, accept_handle, sched_handle) =
                start_server_with_model_on_unix(model, tokenizer, Path::new(sock_str), max_slots)?;
            (
                format!("unix:{}", bound_path.display()),
                accept_handle,
                sched_handle,
            )
        }
        #[cfg(not(unix))]
        {
            let _ = sock_str;
            return Err(InferError::InvalidConfig(
                "unix: listen addresses are only supported on Unix".into(),
            ));
        }
    } else {
        let (bound_addr, accept_handle, sched_handle) =
            start_server_with_model(model, tokenizer, listen_addr, max_slots)?;
        (bound_addr.to_string(), accept_handle, sched_handle)
    };
    println!("READY listen={ready_listen} max_slots={max_slots}");
    let _ = std::io::stdout().flush();

    let _ = accept_handle.join();
    let _ = sched_handle.join();
    Ok(())
}
