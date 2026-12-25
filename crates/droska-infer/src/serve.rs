use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::autograd::{
    Qwen4BackboneLora, forward_hidden_at_positions_with_backbone_lora_into,
    forward_multi_slot_with_backbone_lora_into,
};
use crate::error::InferError;
use crate::generate::{
    PromptLookupIndex, SamplingConfig, emit_token_utf8, init_rng, mark_seen_local,
    sample_next_token_inner, should_abort_loop, verify_draft_token,
};
use crate::lora::Qwen4LoraAdapter;
use crate::model::{DecodeCache, DecodeCacheCheckpoint, MultiSlotScratch, Qwen4Model, SlotForwardItem};
use crate::tokenizer::{ChatMessage, Qwen4Tokenizer, ReasoningEffort};
use crate::train::log_softmax_at;

const DEFAULT_MAX_BATCH_TOKENS: usize = 256;
const PREFILL_CHUNK: usize = 256;
const SCORE_LOGITS_BATCH: usize = 64;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(1000);
const MAX_POOLED_CHECKPOINTS: usize = 8;

pub use droska_infer_proto::serve::{
    ClientRequest, ServerEvent, TokenTeacherScore, TurnErrorKind, TurnStats, TurnTokenTrace,
};

enum LoadedAdapter {
    /// `DRSKLR01`: `lm_head`-only LoRA (`Qwen4LoraAdapter`).
    LoraV1(Qwen4LoraAdapter),
    /// `DRSKLR02`: full-backbone LoRA (`Qwen4BackboneLora`).
    LoraV2(Box<Qwen4BackboneLora>),
}

impl LoadedAdapter {
    fn format_name(&self) -> &'static str {
        match self {
            Self::LoraV1(_) => "DRSKLR01",
            Self::LoraV2(_) => "DRSKLR02",
        }
    }

    fn load(path: &Path, model: &Qwen4Model) -> Result<Self, InferError> {
        let mut magic = [0u8; 8];
        std::fs::File::open(path)?.read_exact(&mut magic)?;
        match &magic {
            b"DRSKLR01" => {
                let adapter = Qwen4LoraAdapter::load_from_file(path)?;
                if adapter.lm_head.in_dim != model.config.hidden_size
                    || adapter.lm_head.out_dim != model.config.lm_head_vocab_size
                {
                    return Err(InferError::ShapeMismatch(format!(
                        "LoRA adapter dims ({} -> {}) do not match model ({} -> {})",
                        adapter.lm_head.in_dim,
                        adapter.lm_head.out_dim,
                        model.config.hidden_size,
                        model.config.lm_head_vocab_size,
                    )));
                }
                Ok(Self::LoraV1(adapter))
            }
            b"DRSKLR02" => Ok(Self::LoraV2(Box::new(Qwen4BackboneLora::load_from_file(
                path, model,
            )?))),
            _ => Err(InferError::InvalidConfig(format!(
                "unsupported adapter magic in {}",
                path.display()
            ))),
        }
    }

    fn apply_logits(&self, hidden: &[f32], logits: &mut [f32]) {
        match self {
            Self::LoraV1(adapter) => {
                let _ = adapter.lm_head.forward_add(hidden, logits);
            }
            Self::LoraV2(adapter) => {
                let _ = adapter.lm_head.forward_add(hidden, logits);
            }
        }
    }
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
        prompt_ids: Vec<u32>,
        tools: Vec<Value>,
        effort: ReasoningEffort,
        max_tokens: usize,
        temperature: Option<f32>,
        return_token_trace: bool,
        include_logprobs: bool,
        enqueued_at: Instant,
        reply: Sender<ServerEvent>,
    },
    ContinueTurn {
        slot_id: usize,
        suffix: Vec<u32>,
        enqueued_at: Instant,
        reply: Sender<ServerEvent>,
    },
    ScoreSequence {
        token_ids: Vec<u32>,
        score_positions: Vec<usize>,
        top_k: usize,
        reply: Sender<ServerEvent>,
    },
    ReloadAdapter {
        path: Option<String>,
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
    return_token_trace: bool,
    include_logprobs: bool,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    generated_logprobs: Vec<f32>,
    seen_local_ids: Vec<u32>,
    pending_bytes: Vec<u8>,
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
        hidden_prefix_len: usize,
        turn: ActiveTurn,
    },
    ReadyToDecode {
        token: u32,
        turn: ActiveTurn,
    },
    ReplayCommit {
        tokens: Vec<u32>,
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
    max_tokens: usize,
    rng_state: u64,
    checkpoint: Option<DecodeCacheCheckpoint>,
    turn_checkpoint: Option<DecodeCacheCheckpoint>,
    turn_lookup_len: usize,
    pending_prefix_tokens: Vec<u32>,
    pending_prefix_count_in_pp: usize,
    pending_already_generated: usize,
    return_token_trace: bool,
    include_logprobs: bool,
    unemitted_prompt_ids: Vec<u32>,
    cands: Vec<(u32, f32)>,
    draft_buf: Vec<u32>,
    phase: SlotPhase,
}

#[derive(Default)]
struct CachePools {
    free_caches: Vec<DecodeCache>,
    free_checkpoints: Vec<DecodeCacheCheckpoint>,
}

impl CachePools {
    fn acquire_cache(&mut self, model: &Qwen4Model) -> DecodeCache {
        if let Some(mut cache) = self.free_caches.pop() {
            cache.reset(model.config.eos_token_id);
            cache
        } else {
            model.new_cache()
        }
    }

    fn acquire_checkpoint(&mut self) -> DecodeCacheCheckpoint {
        self.free_checkpoints.pop().unwrap_or_default()
    }

    fn release_checkpoint(&mut self, ckpt: DecodeCacheCheckpoint) {
        if self.free_checkpoints.len() < MAX_POOLED_CHECKPOINTS {
            self.free_checkpoints.push(ckpt);
        }
    }

    fn release_slot_checkpoints(&mut self, slot: &mut Slot) {
        if let Some(ckpt) = slot.turn_checkpoint.take() {
            self.release_checkpoint(ckpt);
        }
        if let Some(ckpt) = slot.checkpoint.take() {
            self.release_checkpoint(ckpt);
        }
    }

    fn recycle_slot(&mut self, mut slot: Slot, occupied_slots: usize) {
        self.free_caches.push(slot.cache);
        if occupied_slots == 0 {
            self.free_checkpoints.clear();
        } else {
            let cap = MAX_POOLED_CHECKPOINTS.min(occupied_slots);
            if let Some(ckpt) = slot.turn_checkpoint.take()
                && self.free_checkpoints.len() < cap
            {
                self.free_checkpoints.push(ckpt);
            }
            if let Some(ckpt) = slot.checkpoint.take()
                && self.free_checkpoints.len() < cap
            {
                self.free_checkpoints.push(ckpt);
            }
            self.free_checkpoints.truncate(cap);
        }
    }
}

enum PreparedStep {
    Prefill {
        tokens: Vec<u32>,
        logits_start: usize,
        is_final: bool,
        offset: usize,
        hidden_prefix_len: usize,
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
}

impl PreparedStep {
    fn tokens(&self) -> &[u32] {
        match self {
            Self::Prefill { tokens, .. }
            | Self::DecodeDraft { tokens, .. }
            | Self::ReplayCommit { tokens, .. } => tokens,
            Self::DecodeSingle { token, .. } => std::slice::from_ref(token),
        }
    }

    fn logits_start(&self) -> usize {
        match self {
            Self::Prefill { logits_start, .. } => *logits_start,
            Self::DecodeSingle { .. } | Self::DecodeDraft { .. } => 0,
            Self::ReplayCommit { tokens, .. } => tokens.len() - 1,
        }
    }

    fn out_rows(&self) -> usize {
        self.tokens().len() - self.logits_start()
    }
}

fn build_start_turn_messages(
    system: String,
    history: Vec<ChatMessage>,
    user: String,
) -> Vec<ChatMessage> {
    let mut msgs = Vec::with_capacity(history.len() + 2);
    msgs.push(ChatMessage::system(system));
    msgs.extend(history);
    msgs.push(ChatMessage::user(user));
    msgs
}

/// Normalize any EOS token (including `<|endoftext|>`) to `im_end` (`eos_token_ids[0]`) when
/// feeding into `DecodeCache` / `PromptLookupIndex`, so PLE state is preserved across turns.
fn eos_cache_token(token_id: u32, eos_token_ids: &[u32]) -> Option<u32> {
    eos_token_ids.contains(&token_id).then_some(eos_token_ids[0])
}

fn rollback_close_tokens(
    tokenizer: &Qwen4Tokenizer,
    effort: ReasoningEffort,
    im_end: u32,
) -> Vec<u32> {
    if effort == ReasoningEffort::Off {
        vec![im_end]
    } else {
        let think_c = tokenizer
            .special_token_id("</think>")
            .expect("Qwen4 tokenizer defines </think>");
        vec![think_c, im_end]
    }
}

fn rollback_slot_turn(
    slot: &mut Slot,
    tokenizer: &Qwen4Tokenizer,
    im_end: u32,
    caches: &mut CachePools,
    rolled_back_prompt: Vec<u32>,
) {
    if let Some(mut ckpt) = slot.turn_checkpoint.take() {
        slot.cache.restore_checkpoint_swap(&mut ckpt);
        caches.release_checkpoint(ckpt);
    }
    if let Some(ckpt) = slot.checkpoint.take() {
        caches.release_checkpoint(ckpt);
    }
    slot.lookup.truncate(slot.turn_lookup_len);
    slot.pending_prefix_tokens = rollback_close_tokens(tokenizer, slot.effort, im_end);
    slot.pending_prefix_count_in_pp = slot.pending_prefix_tokens.len();
    slot.pending_already_generated = 0;
    if slot.return_token_trace {
        slot.unemitted_prompt_ids = rolled_back_prompt;
    }
}

fn prepend_pending_prefix(
    pending_prefix_tokens: &mut Vec<u32>,
    pending_prefix_count_in_pp: &mut usize,
    suffix: Vec<u32>,
) -> (Vec<u32>, usize) {
    if pending_prefix_tokens.is_empty() {
        *pending_prefix_count_in_pp = 0;
        return (suffix, 0);
    }
    let count_in_pp = std::mem::take(pending_prefix_count_in_pp);
    let hidden_prefix_len = pending_prefix_tokens.len() - count_in_pp;
    let mut combined = std::mem::take(pending_prefix_tokens);
    combined.extend(suffix);
    (combined, hidden_prefix_len)
}

fn finish_turn(
    tokenizer: &Qwen4Tokenizer,
    tools: &[Value],
    effort: ReasoningEffort,
    stop_token: Option<u32>,
    aborted_loop: bool,
    mut turn: ActiveTurn,
) -> (Option<TurnErrorKind>, Vec<u32>) {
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
    let (event, error_kind, rolled_back_prompt) = if aborted_loop {
        (
            ServerEvent::TurnError {
                kind: TurnErrorKind::AbortedLoop,
                message: "local Qwen4 entered a repetition loop".to_owned(),
                stats,
            },
            Some(TurnErrorKind::AbortedLoop),
            std::mem::take(&mut turn.prompt_ids),
        )
    } else if stop_token.is_none() {
        (
            ServerEvent::TurnError {
                kind: TurnErrorKind::MaxTokens,
                message: "local Qwen4 response hit max_tokens before stop token".to_owned(),
                stats,
            },
            Some(TurnErrorKind::MaxTokens),
            Vec::new(),
        )
    } else {
        match tokenizer.parse_generated_turn_with_tools(&turn.generated_ids, effort, tools) {
            Ok(parsed) => {
                let token_trace = turn.return_token_trace.then(|| TurnTokenTrace {
                    prompt_ids: std::mem::take(&mut turn.prompt_ids),
                    generated_ids: turn.generated_ids,
                    generated_logprobs: turn.generated_logprobs,
                });
                (
                    ServerEvent::Done {
                        parsed,
                        stats,
                        token_trace,
                    },
                    None,
                    Vec::new(),
                )
            }
            Err(InferError::Tokenizer(message)) => (
                ServerEvent::TurnError {
                    kind: TurnErrorKind::Malformed,
                    message,
                    stats,
                },
                Some(TurnErrorKind::Malformed),
                std::mem::take(&mut turn.prompt_ids),
            ),
            Err(err) => (
                ServerEvent::Error {
                    message: err.to_string(),
                },
                None,
                Vec::new(),
            ),
        }
    };
    let _ = turn.reply.send(event);
    (error_kind, rolled_back_prompt)
}

fn emit_chunk(
    tokenizer: &Qwen4Tokenizer,
    token_id: u32,
    turn: &mut ActiveTurn,
) -> Result<(), InferError> {
    let mut err_msg = None;
    emit_token_utf8(tokenizer, token_id, &mut turn.pending_bytes, |chunk| {
        if !chunk.is_empty()
            && turn
                .reply
                .send(ServerEvent::Chunk {
                    text: chunk.to_owned(),
                })
                .is_err()
        {
            err_msg = Some("client disconnected".to_owned());
        }
    })?;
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

fn drop_slot(
    slot_id: usize,
    slots: &mut [Option<Slot>],
    pp_queue: &mut VecDeque<usize>,
    pool: &SlotPool,
    caches: &mut CachePools,
) {
    pp_queue.retain(|&id| id != slot_id);
    if let Some(slot) = slots[slot_id].take() {
        let occupied = slots.iter().filter(|s| s.is_some()).count();
        caches.recycle_slot(slot, occupied);
        pool.release(slot_id);
    }
}

fn score_logits_row(
    logits: &[f32],
    target_local: usize,
    top_k: usize,
    model: &Qwen4Model,
    cands: &mut Vec<(u32, f32)>,
) -> (f32, f32, Vec<u32>, Vec<f32>) {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits.iter().map(|&v| ((v - max_v) as f64).exp()).sum();
    let ln_sum_exp = sum_exp.ln();
    let log_z = (max_v as f64 + ln_sum_exp) as f32;
    let target_logprob = ((logits[target_local] as f64 - max_v as f64) - ln_sum_exp) as f32;
    if top_k == 0 {
        return (target_logprob, log_z, Vec::new(), Vec::new());
    }
    cands.clear();
    cands.reserve(logits.len().saturating_sub(cands.capacity()));
    for (local_i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            cands.push((local_i as u32, v));
        }
    }
    let k = top_k.min(cands.len());
    if k == 0 {
        return (target_logprob, log_z, Vec::new(), Vec::new());
    }
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if k < cands.len() {
        cands.select_nth_unstable_by(k - 1, cmp);
        cands.truncate(k);
    }
    cands.sort_unstable_by(cmp);
    let top_k_ids = cands
        .iter()
        .map(|&(local_id, _)| model.map_local_to_global(local_id))
        .collect();
    let top_k_logits = cands.iter().map(|&(_, v)| v).collect();
    (target_logprob, log_z, top_k_ids, top_k_logits)
}

fn handle_score_sequence(
    model: &Qwen4Model,
    active_adapter: Option<&LoadedAdapter>,
    caches: &mut CachePools,
    token_ids: Vec<u32>,
    score_positions: Vec<usize>,
    top_k: usize,
) -> ServerEvent {
    if token_ids.is_empty() {
        return ServerEvent::Error {
            message: "score_sequence requires non-empty token_ids".into(),
        };
    }
    for (idx, &tok) in token_ids.iter().enumerate() {
        if (tok as usize) >= model.config.vocab_size {
            return ServerEvent::Error {
                message: format!(
                    "token_ids[{idx}]={tok} out of vocab_size {}",
                    model.config.vocab_size
                ),
            };
        }
    }
    if score_positions.is_empty() {
        return ServerEvent::SequenceScores {
            scores: Vec::new(),
            pp_tokens: 0,
            pp_ms: 0.0,
        };
    }
    for &pos in &score_positions {
        let Some(next_pos) = pos.checked_add(1) else {
            return ServerEvent::Error {
                message: format!("score position {pos} overflows usize"),
            };
        };
        if next_pos >= token_ids.len() {
            return ServerEvent::Error {
                message: format!(
                    "score position {pos} requires pos + 1 < token_ids.len() ({})",
                    token_ids.len()
                ),
            };
        }
        let target = token_ids[next_pos];
        if model.map_global_to_local(target).is_none() {
            return ServerEvent::Error {
                message: format!(
                    "target token {target} at index {next_pos} is absent from trimmed lm_head vocab"
                ),
            };
        }
    }

    let t0 = Instant::now();
    let mut ordered: Vec<(usize, usize)> = score_positions
        .iter()
        .copied()
        .enumerate()
        .map(|(orig_idx, pos)| (pos, orig_idx))
        .collect();
    ordered.sort_unstable_by_key(|&(pos, orig_idx)| (pos, orig_idx));
    let sorted_positions: Vec<usize> = ordered.iter().map(|&(pos, _)| pos).collect();
    let pp_tokens = sorted_positions[sorted_positions.len() - 1] + 1;

    let hidden = model.config.hidden_size;
    let vocab = model.config.lm_head_vocab_size;
    let n_scores = sorted_positions.len();
    let mut hidden_all = vec![0.0_f32; n_scores * hidden];
    let mut cache = caches.acquire_cache(model);
    if let Some(LoadedAdapter::LoraV2(adapter)) = active_adapter {
        forward_hidden_at_positions_with_backbone_lora_into(
            model,
            adapter,
            &mut cache,
            &token_ids[..pp_tokens],
            &sorted_positions,
            &mut hidden_all,
        );
    } else {
        model.forward_hidden_at_positions_into(
            &mut cache,
            &token_ids[..pp_tokens],
            &sorted_positions,
            &mut hidden_all,
        );
    }
    caches.free_caches.push(cache);

    let mut scores: Vec<Option<TokenTeacherScore>> = vec![None; n_scores];
    let mut batch_logits = Vec::new();
    let mut cands = Vec::new();
    for start in (0..n_scores).step_by(SCORE_LOGITS_BATCH) {
        let end = (start + SCORE_LOGITS_BATCH).min(n_scores);
        let b_rows = end - start;
        batch_logits.resize(b_rows * vocab, 0.0);
        let h_slice = &hidden_all[start * hidden..end * hidden];
        model.logits_batch_into(h_slice, b_rows, &mut batch_logits);
        if let Some(adapter) = active_adapter {
            for r in 0..b_rows {
                adapter.apply_logits(
                    &h_slice[r * hidden..(r + 1) * hidden],
                    &mut batch_logits[r * vocab..(r + 1) * vocab],
                );
            }
        }
        for r in 0..b_rows {
            let (pos, orig_idx) = ordered[start + r];
            let target_token = token_ids[pos + 1];
            let target_local = model
                .map_global_to_local(target_token)
                .expect("validated target_token in lm_head vocab");
            let row = &batch_logits[r * vocab..(r + 1) * vocab];
            let (target_logprob, log_z, top_k_ids, top_k_logits) =
                score_logits_row(row, target_local as usize, top_k, model, &mut cands);
            scores[orig_idx] = Some(TokenTeacherScore {
                position: pos,
                target_token,
                target_logprob,
                log_z,
                top_k_ids,
                top_k_logits,
            });
        }
    }

    ServerEvent::SequenceScores {
        scores: scores
            .into_iter()
            .map(|s| s.expect("every score position populated"))
            .collect(),
        pp_tokens,
        pp_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn handle_reload_adapter(
    path: Option<String>,
    model: &Qwen4Model,
    active_adapter: &mut Option<LoadedAdapter>,
    caches: &mut CachePools,
    reply: Sender<ServerEvent>,
) {
    let ev = match path {
        None => {
            *active_adapter = None;
            caches.free_caches.clear();
            caches.free_checkpoints.clear();
            ServerEvent::AdapterReloaded {
                path: None,
                format: None,
            }
        }
        Some(p) => match LoadedAdapter::load(Path::new(&p), model) {
            Ok(adapter) => {
                let format = adapter.format_name().to_owned();
                *active_adapter = Some(adapter);
                caches.free_caches.clear();
                caches.free_checkpoints.clear();
                ServerEvent::AdapterReloaded {
                    path: Some(p),
                    format: Some(format),
                }
            }
            Err(err) => ServerEvent::Error {
                message: err.to_string(),
            },
        },
    };
    let _ = reply.send(ev);
}

fn handle_cmd(
    cmd: SchedCmd,
    model: &Qwen4Model,
    active_adapter: Option<&LoadedAdapter>,
    slots: &mut [Option<Slot>],
    pp_queue: &mut VecDeque<usize>,
    pool: &SlotPool,
    caches: &mut CachePools,
) -> bool {
    match cmd {
        SchedCmd::Shutdown => return false,
        SchedCmd::DropSlot { slot_id } => {
            drop_slot(slot_id, slots, pp_queue, pool, caches);
        }
        SchedCmd::ScoreSequence {
            token_ids,
            score_positions,
            top_k,
            reply,
        } => {
            let ev = handle_score_sequence(
                model,
                active_adapter,
                caches,
                token_ids,
                score_positions,
                top_k,
            );
            let _ = reply.send(ev);
        }
        SchedCmd::ReloadAdapter { .. } => {
            unreachable!("ReloadAdapter is handled by scheduler_loop drain queue");
        }
        SchedCmd::StartTurn {
            slot_id,
            prompt_ids,
            tools,
            effort,
            max_tokens,
            temperature,
            return_token_trace,
            include_logprobs,
            enqueued_at,
            reply,
        } => {
            if let Some(old_slot) = slots[slot_id].take() {
                let occupied = slots.iter().filter(|s| s.is_some()).count() + 1;
                caches.recycle_slot(old_slot, occupied);
            }
            let sampling = SamplingConfig::qwen4_with_temperature(effort, temperature);
            match init_rng(sampling.seed) {
                Ok(rng_state) => {
                    let now = Instant::now();
                    let queue_ms = enqueued_at.elapsed().as_secs_f64() * 1000.0;
                    let pp_tokens = prompt_ids.len();
                    let lookup = PromptLookupIndex::from_tokens(&prompt_ids);
                    let cache = caches.acquire_cache(model);
                    let trace_prompt_ids = if return_token_trace {
                        prompt_ids.clone()
                    } else {
                        Vec::new()
                    };
                    slots[slot_id] = Some(Slot {
                        cache,
                        lookup,
                        effort,
                        sampling,
                        tools,
                        max_tokens,
                        rng_state,
                        checkpoint: None,
                        turn_checkpoint: None,
                        turn_lookup_len: 0,
                        pending_prefix_tokens: Vec::new(),
                        pending_prefix_count_in_pp: 0,
                        pending_already_generated: 0,
                        return_token_trace,
                        include_logprobs: return_token_trace && include_logprobs,
                        unemitted_prompt_ids: Vec::new(),
                        cands: Vec::new(),
                        draft_buf: Vec::new(),
                        phase: SlotPhase::Prefill {
                            tokens: prompt_ids,
                            offset: 0,
                            hidden_prefix_len: 0,
                            turn: ActiveTurn {
                                reply,
                                max_new_tokens: max_tokens,
                                return_token_trace,
                                include_logprobs: return_token_trace && include_logprobs,
                                prompt_ids: trace_prompt_ids,
                                generated_ids: Vec::new(),
                                generated_logprobs: Vec::new(),
                                seen_local_ids: Vec::new(),
                                pending_bytes: Vec::new(),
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
                    });
                    enqueue_pp(pp_queue, slot_id);
                }
                Err(err) => {
                    let _ = reply.send(ServerEvent::Error {
                        message: err.to_string(),
                    });
                }
            }
        }
        SchedCmd::ContinueTurn {
            slot_id,
            suffix,
            enqueued_at,
            reply,
        } => {
            let Some(slot) = slots[slot_id].as_mut() else {
                let _ = reply.send(ServerEvent::Error {
                    message: "session slot not initialized".into(),
                });
                return true;
            };
            if start_continuation_turn(slot, suffix, enqueued_at, reply) {
                enqueue_pp(pp_queue, slot_id);
            }
        }
    }
    true
}

fn start_continuation_turn(
    slot: &mut Slot,
    suffix: Vec<u32>,
    enqueued_at: Instant,
    reply: Sender<ServerEvent>,
) -> bool {
    if suffix.is_empty() {
        let _ = reply.send(ServerEvent::Error {
            message: "empty continuation suffix".into(),
        });
        return false;
    }
    let (combined, hidden_prefix_len) = prepend_pending_prefix(
        &mut slot.pending_prefix_tokens,
        &mut slot.pending_prefix_count_in_pp,
        suffix,
    );
    let already_gen = std::mem::take(&mut slot.pending_already_generated).min(combined.len());
    let prompt_ids = if slot.return_token_trace {
        let mut p = std::mem::take(&mut slot.unemitted_prompt_ids);
        p.extend_from_slice(&combined[already_gen..]);
        p
    } else {
        Vec::new()
    };
    slot.lookup.push_slice(&combined);
    let now = Instant::now();
    let queue_ms = enqueued_at.elapsed().as_secs_f64() * 1000.0;
    let pp_tokens = combined.len() - hidden_prefix_len;
    slot.phase = SlotPhase::Prefill {
        tokens: combined,
        offset: 0,
        hidden_prefix_len,
        turn: ActiveTurn {
            reply,
            max_new_tokens: slot.max_tokens,
            return_token_trace: slot.return_token_trace,
            include_logprobs: slot.include_logprobs,
            prompt_ids,
            generated_ids: Vec::new(),
            generated_logprobs: Vec::new(),
            seen_local_ids: Vec::new(),
            pending_bytes: Vec::new(),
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

enum DraftOutcome {
    AcceptedLoopAbort {
        accepted_globals: Vec<u32>,
    },
    Rejected {
        accepted_globals: Vec<u32>,
        rejected_local: u32,
        rejected_global: u32,
        rejected_logprob: Option<f32>,
    },
    AllAccepted {
        accepted_globals: Vec<u32>,
        bonus_local: Option<u32>,
        bonus_logprob: Option<f32>,
    },
}

enum SampleResult {
    None,
    MaxTokensReached,
    Single { local_id: u32, logprob: Option<f32> },
    Draft(DraftOutcome),
}

struct SampleJob {
    slot_id: usize,
    step: PreparedStep,
    row_start: usize,
    n_rows: usize,
    sampling: SamplingConfig,
    rng_state: u64,
    cands: Vec<(u32, f32)>,
    result: SampleResult,
}

impl SampleJob {
    fn needs_sampling(&self) -> bool {
        self.n_rows > 0
    }
}

fn run_sample_job(job: &mut SampleJob, out_logits: &[f32], vocab: usize, model: &Qwen4Model) {
    if job.n_rows == 0 {
        return;
    }
    let slot_logits = &out_logits[job.row_start * vocab..(job.row_start + job.n_rows) * vocab];
    match &mut job.step {
        PreparedStep::Prefill {
            is_final: true,
            turn,
            ..
        }
        | PreparedStep::DecodeSingle { turn, .. }
        | PreparedStep::ReplayCommit { turn, .. } => {
            if turn.generated_ids.len() >= turn.max_new_tokens {
                job.result = SampleResult::MaxTokensReached;
            } else {
                let local_id = sample_next_token_inner(
                    slot_logits,
                    &job.sampling,
                    &turn.seen_local_ids,
                    &mut job.rng_state,
                    &mut job.cands,
                );
                let logprob = turn
                    .include_logprobs
                    .then(|| log_softmax_at(slot_logits, local_id as usize));
                job.result = SampleResult::Single { local_id, logprob };
            }
        }
        PreparedStep::DecodeDraft {
            tokens,
            draft_len,
            turn,
        } => {
            let drafts = &tokens[1..];
            let use_presence =
                job.sampling.presence_penalty.is_finite() && job.sampling.presence_penalty != 0.0;
            let mut accepted_globals = Vec::with_capacity(*draft_len);
            for (j, &d_global) in drafts.iter().enumerate().take(*draft_len) {
                let d_local = model
                    .map_global_to_local(d_global)
                    .expect("draft token filtered to lm_head vocab");
                let row = &slot_logits[j * vocab..(j + 1) * vocab];
                let (chosen_local, accepted) = verify_draft_token(
                    row,
                    d_local,
                    &job.sampling,
                    &turn.seen_local_ids,
                    &mut job.rng_state,
                    &mut job.cands,
                );
                let chosen_global = model.map_local_to_global(chosen_local);
                if accepted {
                    turn.draft_accepted += 1;
                    if turn.include_logprobs {
                        turn.generated_logprobs
                            .push(log_softmax_at(row, chosen_local as usize));
                    }
                    if use_presence {
                        mark_seen_local(&mut turn.seen_local_ids, chosen_local);
                    }
                    turn.generated_ids.push(chosen_global);
                    accepted_globals.push(chosen_global);
                    if job.sampling.abort_on_loop
                        && turn.generated_ids.len() >= 128
                        && turn.generated_ids.len().is_multiple_of(64)
                        && should_abort_loop(&turn.generated_ids)
                    {
                        job.result =
                            SampleResult::Draft(DraftOutcome::AcceptedLoopAbort {
                                accepted_globals,
                            });
                        return;
                    }
                    continue;
                }
                let rejected_logprob = turn
                    .include_logprobs
                    .then(|| log_softmax_at(row, chosen_local as usize));
                job.result = SampleResult::Draft(DraftOutcome::Rejected {
                    accepted_globals,
                    rejected_local: chosen_local,
                    rejected_global: chosen_global,
                    rejected_logprob,
                });
                return;
            }
            let bonus_row = &slot_logits[*draft_len * vocab..(*draft_len + 1) * vocab];
            let (bonus_local, bonus_logprob) = if turn.generated_ids.len() < turn.max_new_tokens {
                let id = sample_next_token_inner(
                    bonus_row,
                    &job.sampling,
                    &turn.seen_local_ids,
                    &mut job.rng_state,
                    &mut job.cands,
                );
                let lp = turn
                    .include_logprobs
                    .then(|| log_softmax_at(bonus_row, id as usize));
                (Some(id), lp)
            } else {
                (None, None)
            };
            job.result = SampleResult::Draft(DraftOutcome::AllAccepted {
                accepted_globals,
                bonus_local,
                bonus_logprob,
            });
        }
        PreparedStep::Prefill {
            is_final: false, ..
        } => {}
    }
}

fn apply_sampled_token(
    slot: &mut Slot,
    model: &Qwen4Model,
    tokenizer: &Qwen4Tokenizer,
    sampled_local: Option<u32>,
    sampled_logprob: Option<f32>,
    mut turn: ActiveTurn,
    caches: &mut CachePools,
) -> bool {
    let im_end = model.gen_config.eos_token_ids[0];
    let Some(local_id) = sampled_local else {
        let _ = finish_turn(tokenizer, &slot.tools, slot.effort, None, false, turn);
        slot.pending_prefix_tokens.clear();
        slot.pending_prefix_count_in_pp = 0;
        slot.pending_already_generated = 0;
        caches.release_slot_checkpoints(slot);
        slot.phase = SlotPhase::Idle;
        return true;
    };
    let next_id = model.map_local_to_global(local_id);
    if let Some(feed_eos) = eos_cache_token(next_id, &model.gen_config.eos_token_ids) {
        let (error_kind, rolled_back_prompt) = finish_turn(
            tokenizer,
            &slot.tools,
            slot.effort,
            Some(next_id),
            false,
            turn,
        );
        if matches!(
            error_kind,
            Some(TurnErrorKind::AbortedLoop | TurnErrorKind::Malformed)
        ) {
            rollback_slot_turn(slot, tokenizer, im_end, caches, rolled_back_prompt);
        } else {
            slot.pending_prefix_tokens = vec![feed_eos];
            slot.pending_prefix_count_in_pp = 0;
            slot.pending_already_generated = 0;
            caches.release_slot_checkpoints(slot);
        }
        slot.phase = SlotPhase::Idle;
        return true;
    }
    if let Some(lp) = sampled_logprob {
        turn.generated_logprobs.push(lp);
    }
    let use_presence =
        slot.sampling.presence_penalty.is_finite() && slot.sampling.presence_penalty != 0.0;
    if use_presence {
        mark_seen_local(&mut turn.seen_local_ids, local_id);
    }
    turn.generated_ids.push(next_id);
    if emit_chunk(tokenizer, next_id, &mut turn).is_err() {
        return false;
    }
    if slot.sampling.abort_on_loop
        && turn.generated_ids.len() >= 128
        && turn.generated_ids.len().is_multiple_of(64)
        && should_abort_loop(&turn.generated_ids)
    {
        let (_, rolled_back_prompt) =
            finish_turn(tokenizer, &slot.tools, slot.effort, None, true, turn);
        rollback_slot_turn(slot, tokenizer, im_end, caches, rolled_back_prompt);
        slot.phase = SlotPhase::Idle;
        return true;
    }
    if turn.generated_ids.len() >= turn.max_new_tokens {
        let _ = finish_turn(tokenizer, &slot.tools, slot.effort, None, false, turn);
        slot.pending_prefix_tokens = vec![next_id];
        slot.pending_prefix_count_in_pp = 0;
        slot.pending_already_generated = 1;
        caches.release_slot_checkpoints(slot);
        slot.phase = SlotPhase::Idle;
        return true;
    }
    if slot.turn_checkpoint.is_none() {
        let mut ckpt = caches.acquire_checkpoint();
        slot.cache.save_checkpoint(&mut ckpt);
        slot.turn_checkpoint = Some(ckpt);
    }
    slot.phase = SlotPhase::ReadyToDecode {
        token: next_id,
        turn,
    };
    true
}

fn scheduler_loop(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    max_slots: usize,
    pool: Arc<SlotPool>,
    cmd_rx: Receiver<SchedCmd>,
    initial_adapter: Option<LoadedAdapter>,
) {
    let vocab = model.config.lm_head_vocab_size;
    let hidden = model.config.hidden_size;
    crate::pool::pin_current_to_core0();
    let mut slots: Vec<Option<Slot>> = (0..max_slots).map(|_| None).collect();
    let mut pp_queue: VecDeque<usize> = VecDeque::new();
    let mut caches = CachePools::default();
    let mut scratch: MultiSlotScratch = model.new_multi_slot_scratch(DEFAULT_MAX_BATCH_TOKENS);
    let mut out_logits: Vec<f32> = Vec::new();
    let mut out_hidden: Vec<f32> = Vec::new();
    let mut active_adapter: Option<LoadedAdapter> = initial_adapter;
    let mut pending_reloads: VecDeque<(Option<String>, Sender<ServerEvent>)> = VecDeque::new();
    let mut deferred_cmds: VecDeque<SchedCmd> = VecDeque::new();

    loop {
        // Drain all queued commands without blocking when work is active; block when idle.
        let any_runnable = slots
            .iter()
            .any(|s| s.as_ref().is_some_and(|sl| sl.phase.is_runnable()));
        if !any_runnable && pending_reloads.is_empty() && deferred_cmds.is_empty() {
            match cmd_rx.recv() {
                Ok(SchedCmd::Shutdown) | Err(_) => break,
                Ok(SchedCmd::ReloadAdapter { path, reply }) => {
                    pending_reloads.push_back((path, reply));
                }
                Ok(cmd) => {
                    if !handle_cmd(
                        cmd,
                        &model,
                        active_adapter.as_ref(),
                        &mut slots,
                        &mut pp_queue,
                        &pool,
                        &mut caches,
                    ) {
                        break;
                    }
                }
            }
        }
        loop {
            match cmd_rx.try_recv() {
                Ok(SchedCmd::Shutdown) | Err(TryRecvError::Disconnected) => return,
                Ok(SchedCmd::ReloadAdapter { path, reply }) => {
                    pending_reloads.push_back((path, reply));
                }
                Ok(SchedCmd::DropSlot { slot_id }) => {
                    drop_slot(slot_id, &mut slots, &mut pp_queue, &pool, &mut caches);
                }
                Ok(cmd) => {
                    if !pending_reloads.is_empty() {
                        deferred_cmds.push_back(cmd);
                    } else if !handle_cmd(
                        cmd,
                        &model,
                        active_adapter.as_ref(),
                        &mut slots,
                        &mut pp_queue,
                        &pool,
                        &mut caches,
                    ) {
                        return;
                    }
                }
                Err(TryRecvError::Empty) => break,
            }
        }

        // Wait until all runnable turns drain before swapping the adapter and clearing idle caches.
        let any_runnable_now = slots
            .iter()
            .any(|s| s.as_ref().is_some_and(|sl| sl.phase.is_runnable()));
        if !pending_reloads.is_empty() && !any_runnable_now {
            while let Some((path, reply)) = pending_reloads.pop_front() {
                handle_reload_adapter(path, &model, &mut active_adapter, &mut caches, reply);
            }
            while let Some(cmd) = deferred_cmds.pop_front() {
                if !handle_cmd(
                    cmd,
                    &model,
                    active_adapter.as_ref(),
                    &mut slots,
                    &mut pp_queue,
                    &pool,
                    &mut caches,
                ) {
                    return;
                }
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
        let mut used_tokens = 0usize;

        if let Some(&pp_sid) = pp_queue.front() {
            let slot = slots[pp_sid].as_mut().expect("front pp_queue slot exists");
            let phase = std::mem::replace(&mut slot.phase, SlotPhase::Idle);
            let SlotPhase::Prefill {
                tokens,
                offset,
                hidden_prefix_len,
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
                    hidden_prefix_len,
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
                    SlotPhase::ReadyToDecode {
                        token: next_id,
                        mut turn,
                    } => {
                        if used_tokens + 1 > DEFAULT_MAX_BATCH_TOKENS {
                            slot.phase = SlotPhase::ReadyToDecode {
                                token: next_id,
                                turn,
                            };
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
                        if !slot.draft_buf.is_empty()
                            && used_tokens + 1 + slot.draft_buf.len() <= DEFAULT_MAX_BATCH_TOKENS
                        {
                            let draft_len = slot.draft_buf.len();
                            let need = 1 + draft_len;
                            turn.draft_steps += 1;
                            turn.draft_proposed += draft_len;
                            let mut ckpt = slot
                                .checkpoint
                                .take()
                                .unwrap_or_else(|| caches.acquire_checkpoint());
                            slot.cache.save_checkpoint(&mut ckpt);
                            slot.checkpoint = Some(ckpt);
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
                        } else {
                            used_tokens += 1;
                            prepared.push((
                                slot_id,
                                PreparedStep::DecodeSingle {
                                    token: next_id,
                                    turn,
                                },
                            ));
                        }
                    }
                }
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
            match &active_adapter {
                Some(LoadedAdapter::LoraV2(adapter)) => {
                    forward_multi_slot_with_backbone_lora_into(
                        &model,
                        adapter,
                        &mut items,
                        &mut out_logits,
                    );
                }
                Some(adapter @ LoadedAdapter::LoraV1(_)) => {
                    out_hidden.resize(total_out_rows * hidden, 0.0);
                    model.forward_multi_slot_with_hidden_into(
                        &mut items,
                        &mut scratch,
                        &mut out_hidden,
                        &mut out_logits,
                    );
                    for r in 0..total_out_rows {
                        adapter.apply_logits(
                            &out_hidden[r * hidden..(r + 1) * hidden],
                            &mut out_logits[r * vocab..(r + 1) * vocab],
                        );
                    }
                }
                None => {
                    model.forward_multi_slot_into(&mut items, &mut scratch, &mut out_logits);
                }
            }
        }
        let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;

        // Attribute wait time to every runnable slot paused/queued during this step.
        for slot in slots.iter_mut().flatten() {
            match &mut slot.phase {
                SlotPhase::Idle => {}
                SlotPhase::Prefill {
                    offset,
                    hidden_prefix_len,
                    turn,
                    ..
                } => {
                    turn.queue_ms += step_ms;
                    maybe_send_progress(turn, true, offset.saturating_sub(*hidden_prefix_len));
                }
                SlotPhase::ReadyToDecode { turn, .. } | SlotPhase::ReplayCommit { turn, .. } => {
                    turn.queue_ms += step_ms;
                    maybe_send_progress(turn, false, 0);
                }
            }
        }

        // Stage 3A: sample directly from `out_logits` in parallel across ready slots (zero copy).
        let sample_t0 = Instant::now();
        let mut jobs: Vec<SampleJob> = Vec::with_capacity(prepared.len());
        let mut logit_row_off = 0usize;
        for (slot_id, step) in prepared {
            let n_rows = step.out_rows();
            let row_start = logit_row_off;
            logit_row_off += n_rows;
            let slot = slots[slot_id].as_mut().expect("prepared slot exists");
            jobs.push(SampleJob {
                slot_id,
                step,
                row_start,
                n_rows,
                sampling: slot.sampling,
                rng_state: slot.rng_state,
                cands: std::mem::take(&mut slot.cands),
                result: SampleResult::None,
            });
        }
        let sample_count = jobs.iter().filter(|j| j.needs_sampling()).count();
        if sample_count > 1 {
            crate::pool::par_chunks_mut(&mut jobs, 1, |_, chunk| {
                run_sample_job(&mut chunk[0], &out_logits, vocab, &model);
            });
        } else {
            for job in &mut jobs {
                run_sample_job(job, &out_logits, vocab, &model);
            }
        }
        let sample_ms = sample_t0.elapsed().as_secs_f64() * 1000.0;

        // Stage 3B: commit sampled tokens, emit chunks, and advance slot state machines.
        let im_end = model.gen_config.eos_token_ids[0];
        let mut post_drop_ids: Vec<usize> = Vec::new();
        for job in jobs {
            let slot_id = job.slot_id;
            let slot = slots[slot_id].as_mut().expect("sampled slot exists");
            slot.rng_state = job.rng_state;
            slot.cands = job.cands;
            match job.step {
                PreparedStep::Prefill {
                    is_final,
                    offset,
                    hidden_prefix_len,
                    full_tokens,
                    mut turn,
                    ..
                } => {
                    turn.pp_ms += step_ms;
                    let visible_done = offset.saturating_sub(hidden_prefix_len);
                    if is_final {
                        turn.tg_ms += sample_ms;
                        if pp_queue.front() == Some(&slot_id) {
                            pp_queue.pop_front();
                        }
                        slot.turn_lookup_len = slot.lookup.len();
                        send_progress(&mut turn, true, visible_done);
                        let (sampled, sampled_lp) = match job.result {
                            SampleResult::Single { local_id, logprob } => (Some(local_id), logprob),
                            SampleResult::MaxTokensReached => (None, None),
                            _ => unreachable!("final prefill always yields Single or MaxTokensReached"),
                        };
                        if !apply_sampled_token(
                            slot,
                            &model,
                            &tokenizer,
                            sampled,
                            sampled_lp,
                            turn,
                            &mut caches,
                        ) {
                            post_drop_ids.push(slot_id);
                        }
                    } else {
                        maybe_send_progress(&mut turn, true, visible_done);
                        slot.phase = SlotPhase::Prefill {
                            tokens: full_tokens,
                            offset,
                            hidden_prefix_len,
                            turn,
                        };
                    }
                }
                PreparedStep::DecodeSingle { mut turn, .. }
                | PreparedStep::ReplayCommit { mut turn, .. } => {
                    turn.tg_ms += step_ms + sample_ms;
                    maybe_send_progress(&mut turn, false, 0);
                    let (sampled, sampled_lp) = match job.result {
                        SampleResult::Single { local_id, logprob } => (Some(local_id), logprob),
                        SampleResult::MaxTokensReached => (None, None),
                        _ => unreachable!("decode step always yields Single or MaxTokensReached"),
                    };
                    if !apply_sampled_token(
                        slot,
                        &model,
                        &tokenizer,
                        sampled,
                        sampled_lp,
                        turn,
                        &mut caches,
                    ) {
                        post_drop_ids.push(slot_id);
                    }
                }
                PreparedStep::DecodeDraft {
                    tokens, mut turn, ..
                } => {
                    turn.tg_ms += step_ms + sample_ms;
                    let next_id = tokens[0];
                    let use_presence = slot.sampling.presence_penalty.is_finite()
                        && slot.sampling.presence_penalty != 0.0;
                    let SampleResult::Draft(outcome) = job.result else {
                        unreachable!("DecodeDraft always yields Draft outcome");
                    };
                    let emit_accepted = |accepted_globals: &[u32],
                                         turn: &mut ActiveTurn,
                                         lookup: &mut PromptLookupIndex|
                     -> bool {
                        for &g in accepted_globals {
                            if emit_chunk(&tokenizer, g, turn).is_err() {
                                return false;
                            }
                            lookup.push(g);
                        }
                        true
                    };
                    match outcome {
                        DraftOutcome::AcceptedLoopAbort { accepted_globals } => {
                            if !emit_accepted(&accepted_globals, &mut turn, &mut slot.lookup) {
                                post_drop_ids.push(slot_id);
                                continue;
                            }
                            let (_, rolled_back_prompt) = finish_turn(
                                &tokenizer,
                                &slot.tools,
                                slot.effort,
                                None,
                                true,
                                turn,
                            );
                            rollback_slot_turn(
                                slot,
                                &tokenizer,
                                im_end,
                                &mut caches,
                                rolled_back_prompt,
                            );
                            slot.phase = SlotPhase::Idle;
                        }
                        DraftOutcome::Rejected {
                            accepted_globals,
                            rejected_local,
                            rejected_global,
                            rejected_logprob,
                        } => {
                            if !emit_accepted(&accepted_globals, &mut turn, &mut slot.lookup) {
                                post_drop_ids.push(slot_id);
                                continue;
                            }
                            let mut commit = Vec::with_capacity(accepted_globals.len() + 3);
                            commit.push(next_id);
                            commit.extend_from_slice(&accepted_globals);
                            if let Some(feed_eos) =
                                eos_cache_token(rejected_global, &model.gen_config.eos_token_ids)
                            {
                                let (error_kind, rolled_back_prompt) = finish_turn(
                                    &tokenizer,
                                    &slot.tools,
                                    slot.effort,
                                    Some(rejected_global),
                                    false,
                                    turn,
                                );
                                if matches!(
                                    error_kind,
                                    Some(TurnErrorKind::AbortedLoop | TurnErrorKind::Malformed)
                                ) {
                                    rollback_slot_turn(
                                        slot,
                                        &tokenizer,
                                        im_end,
                                        &mut caches,
                                        rolled_back_prompt,
                                    );
                                } else {
                                    let mut ckpt = slot
                                        .checkpoint
                                        .take()
                                        .expect("DecodeDraft saved checkpoint");
                                    slot.cache.restore_checkpoint_swap(&mut ckpt);
                                    caches.release_checkpoint(ckpt);
                                    slot.lookup.truncate(slot.cache.seq_len());
                                    slot.pending_already_generated = commit.len();
                                    commit.push(feed_eos);
                                    slot.pending_prefix_tokens = commit;
                                    slot.pending_prefix_count_in_pp = 0;
                                    caches.release_slot_checkpoints(slot);
                                }
                                slot.phase = SlotPhase::Idle;
                                continue;
                            }
                            commit.push(rejected_global);
                            if let Some(lp) = rejected_logprob {
                                turn.generated_logprobs.push(lp);
                            }
                            if use_presence {
                                mark_seen_local(&mut turn.seen_local_ids, rejected_local);
                            }
                            turn.generated_ids.push(rejected_global);
                            if emit_chunk(&tokenizer, rejected_global, &mut turn).is_err() {
                                post_drop_ids.push(slot_id);
                                continue;
                            }
                            if slot.sampling.abort_on_loop
                                && turn.generated_ids.len() >= 128
                                && turn.generated_ids.len().is_multiple_of(64)
                                && should_abort_loop(&turn.generated_ids)
                            {
                                let (_, rolled_back_prompt) = finish_turn(
                                    &tokenizer,
                                    &slot.tools,
                                    slot.effort,
                                    None,
                                    true,
                                    turn,
                                );
                                rollback_slot_turn(
                                    slot,
                                    &tokenizer,
                                    im_end,
                                    &mut caches,
                                    rolled_back_prompt,
                                );
                                slot.phase = SlotPhase::Idle;
                            } else if turn.generated_ids.len() == turn.max_new_tokens {
                                let _ = finish_turn(
                                    &tokenizer,
                                    &slot.tools,
                                    slot.effort,
                                    None,
                                    false,
                                    turn,
                                );
                                let mut ckpt = slot
                                    .checkpoint
                                    .take()
                                    .expect("DecodeDraft saved checkpoint");
                                slot.cache.restore_checkpoint_swap(&mut ckpt);
                                caches.release_checkpoint(ckpt);
                                slot.lookup.truncate(slot.cache.seq_len());
                                slot.pending_already_generated = commit.len();
                                slot.pending_prefix_tokens = commit;
                                slot.pending_prefix_count_in_pp = 0;
                                caches.release_slot_checkpoints(slot);
                                slot.phase = SlotPhase::Idle;
                            } else {
                                let mut ckpt = slot
                                    .checkpoint
                                    .take()
                                    .expect("DecodeDraft saved checkpoint");
                                slot.cache.restore_checkpoint_swap(&mut ckpt);
                                caches.release_checkpoint(ckpt);
                                slot.lookup.push(rejected_global);
                                slot.phase = SlotPhase::ReplayCommit {
                                    tokens: commit,
                                    turn,
                                };
                            }
                        }
                        DraftOutcome::AllAccepted {
                            accepted_globals,
                            bonus_local,
                            bonus_logprob,
                        } => {
                            if !emit_accepted(&accepted_globals, &mut turn, &mut slot.lookup) {
                                post_drop_ids.push(slot_id);
                                continue;
                            }
                            if let Some(ckpt) = slot.checkpoint.take() {
                                caches.release_checkpoint(ckpt);
                            }
                            maybe_send_progress(&mut turn, false, 0);
                            if !apply_sampled_token(
                                slot,
                                &model,
                                &tokenizer,
                                bonus_local,
                                bonus_logprob,
                                turn,
                                &mut caches,
                            ) {
                                post_drop_ids.push(slot_id);
                            }
                        }
                    }
                }
            }
        }
        for sid in post_drop_ids {
            drop_slot(sid, &mut slots, &mut pp_queue, &pool, &mut caches);
        }
    }
}

fn is_terminal_event(ev: &ServerEvent) -> bool {
    matches!(
        ev,
        ServerEvent::Done { .. }
            | ServerEvent::SequenceScores { .. }
            | ServerEvent::AdapterReloaded { .. }
            | ServerEvent::TurnError { .. }
            | ServerEvent::Error { .. }
    )
}

fn write_event(
    writer: &mut impl Write,
    buf: &mut Vec<u8>,
    event: &ServerEvent,
) -> Result<(), std::io::Error> {
    buf.clear();
    serde_json::to_writer(&mut *buf, event)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    buf.push(b'\n');
    writer.write_all(buf)?;
    writer.flush()
}

fn handle_client<R: Read, W: Write>(
    mut reader: BufReader<R>,
    mut writer: W,
    tokenizer: Arc<Qwen4Tokenizer>,
    max_slots: usize,
    pool: Arc<SlotPool>,
    cmd_tx: Sender<SchedCmd>,
) {
    let mut acquired_slot: Option<usize> = None;
    let mut session_effort: Option<ReasoningEffort> = None;
    let mut line = String::new();
    let mut write_buf: Vec<u8> = Vec::with_capacity(512);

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
                    &mut write_buf,
                    &ServerEvent::Error {
                        message: format!("invalid request JSON: {err}"),
                    },
                );
                break;
            }
        };
        match req {
            ClientRequest::Ping => {
                if write_event(
                    &mut writer,
                    &mut write_buf,
                    &ServerEvent::Pong { max_slots },
                )
                .is_err()
                {
                    break;
                }
            }
            ClientRequest::Close => break,
            ClientRequest::StartTurn {
                system,
                history,
                user,
                tools,
                effort,
                max_tokens,
                temperature,
                return_token_trace,
                include_logprobs,
            } => {
                let encoded = (|| -> Result<(ReasoningEffort, Vec<u32>), InferError> {
                    let parsed_effort = ReasoningEffort::parse(&effort)?;
                    let msgs = build_start_turn_messages(system, history, user);
                    let prompt_ids =
                        tokenizer.encode_chat(&msgs, &tools, true, parsed_effort, true)?;
                    if prompt_ids.is_empty() {
                        return Err(InferError::InvalidConfig("empty encoded prompt".into()));
                    }
                    Ok((parsed_effort, prompt_ids))
                })();
                let (parsed_effort, prompt_ids) = match encoded {
                    Ok(v) => v,
                    Err(err) => {
                        if write_event(
                            &mut writer,
                            &mut write_buf,
                            &ServerEvent::Error {
                                message: err.to_string(),
                            },
                        )
                        .is_err()
                        {
                            break;
                        }
                        continue;
                    }
                };
                session_effort = Some(parsed_effort);
                let enqueued_at = Instant::now();
                let slot_id = *acquired_slot.get_or_insert_with(|| pool.acquire());
                let (ev_tx, ev_rx) = mpsc::channel();
                if cmd_tx
                    .send(SchedCmd::StartTurn {
                        slot_id,
                        prompt_ids,
                        tools,
                        effort: parsed_effort,
                        max_tokens,
                        temperature,
                        return_token_trace,
                        include_logprobs,
                        enqueued_at,
                        reply: ev_tx,
                    })
                    .is_err()
                {
                    break;
                }
                if !forward_turn_events(&mut writer, &mut write_buf, ev_rx) {
                    break;
                }
            }
            ClientRequest::ScoreSequence {
                token_ids,
                score_positions,
                top_k,
            } => {
                let (ev_tx, ev_rx) = mpsc::channel();
                if cmd_tx
                    .send(SchedCmd::ScoreSequence {
                        token_ids,
                        score_positions,
                        top_k,
                        reply: ev_tx,
                    })
                    .is_err()
                {
                    break;
                }
                if !forward_turn_events(&mut writer, &mut write_buf, ev_rx) {
                    break;
                }
            }
            ClientRequest::ReloadAdapter { path } => {
                let (ev_tx, ev_rx) = mpsc::channel();
                if cmd_tx
                    .send(SchedCmd::ReloadAdapter {
                        path,
                        reply: ev_tx,
                    })
                    .is_err()
                {
                    break;
                }
                if !forward_turn_events(&mut writer, &mut write_buf, ev_rx) {
                    break;
                }
            }
            ClientRequest::ContinueToolResults { outputs, .. } => {
                let (Some(slot_id), Some(effort)) = (acquired_slot, session_effort) else {
                    let _ = write_event(
                        &mut writer,
                        &mut write_buf,
                        &ServerEvent::Error {
                            message: "continue_tool_results sent before start_turn".into(),
                        },
                    );
                    break;
                };
                let refs: Vec<&str> = outputs.iter().map(String::as_str).collect();
                let suffix = match tokenizer.encode_tool_turns_suffix(&refs, effort) {
                    Ok(s) => s,
                    Err(err) => {
                        if write_event(
                            &mut writer,
                            &mut write_buf,
                            &ServerEvent::Error {
                                message: err.to_string(),
                            },
                        )
                        .is_err()
                        {
                            break;
                        }
                        continue;
                    }
                };
                let (ev_tx, ev_rx) = mpsc::channel();
                let enqueued_at = Instant::now();
                if cmd_tx
                    .send(SchedCmd::ContinueTurn {
                        slot_id,
                        suffix,
                        enqueued_at,
                        reply: ev_tx,
                    })
                    .is_err()
                {
                    break;
                }
                if !forward_turn_events(&mut writer, &mut write_buf, ev_rx) {
                    break;
                }
            }
            ClientRequest::ContinueUser { message } => {
                let (Some(slot_id), Some(effort)) = (acquired_slot, session_effort) else {
                    let _ = write_event(
                        &mut writer,
                        &mut write_buf,
                        &ServerEvent::Error {
                            message: "continue_user sent before start_turn".into(),
                        },
                    );
                    break;
                };
                let suffix = match tokenizer.encode_user_turn_suffix(&message, effort) {
                    Ok(s) => s,
                    Err(err) => {
                        if write_event(
                            &mut writer,
                            &mut write_buf,
                            &ServerEvent::Error {
                                message: err.to_string(),
                            },
                        )
                        .is_err()
                        {
                            break;
                        }
                        continue;
                    }
                };
                let (ev_tx, ev_rx) = mpsc::channel();
                let enqueued_at = Instant::now();
                if cmd_tx
                    .send(SchedCmd::ContinueTurn {
                        slot_id,
                        suffix,
                        enqueued_at,
                        reply: ev_tx,
                    })
                    .is_err()
                {
                    break;
                }
                if !forward_turn_events(&mut writer, &mut write_buf, ev_rx) {
                    break;
                }
            }
        }
    }

    if let Some(slot_id) = acquired_slot {
        let _ = cmd_tx.send(SchedCmd::DropSlot { slot_id });
    }
}

fn forward_turn_events(
    writer: &mut impl Write,
    buf: &mut Vec<u8>,
    ev_rx: Receiver<ServerEvent>,
) -> bool {
    while let Ok(ev) = ev_rx.recv() {
        buf.clear();
        let mut terminal = is_terminal_event(&ev);
        if serde_json::to_writer(&mut *buf, &ev).is_err() {
            return false;
        }
        buf.push(b'\n');
        while !terminal {
            match ev_rx.try_recv() {
                Ok(next_ev) => {
                    terminal = is_terminal_event(&next_ev);
                    if serde_json::to_writer(&mut *buf, &next_ev).is_err() {
                        return false;
                    }
                    buf.push(b'\n');
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        if writer.write_all(buf).is_err() || writer.flush().is_err() {
            return false;
        }
        if terminal {
            return true;
        }
    }
    false
}

/// Start a continuous-batching inference server using an already-loaded model and tokenizer.
/// Returns the bound socket address and accept + scheduler thread handles.
pub fn start_server_with_model(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    listen_addr: &str,
    max_slots: usize,
) -> Result<(SocketAddr, JoinHandle<()>, JoinHandle<()>), InferError> {
    start_server_with_model_and_adapter(model, tokenizer, listen_addr, max_slots, None)
}

fn start_server_with_model_and_adapter(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    listen_addr: &str,
    max_slots: usize,
    initial_adapter: Option<LoadedAdapter>,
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
    let sched_tok = Arc::clone(&tokenizer);
    let sched_handle = thread::spawn(move || {
        scheduler_loop(model, sched_tok, max_slots, sched_pool, cmd_rx, initial_adapter);
    });

    let accept_handle = thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else {
                continue;
            };
            let pool_c = Arc::clone(&pool);
            let tok_c = Arc::clone(&tokenizer);
            let tx_c = cmd_tx.clone();
            thread::spawn(move || {
                let _ = stream.set_nodelay(true);
                let Ok(read_stream) = stream.try_clone() else {
                    return;
                };
                handle_client(
                    BufReader::new(read_stream),
                    stream,
                    tok_c,
                    max_slots,
                    pool_c,
                    tx_c,
                );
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
    start_server_with_model_on_unix_and_adapter(model, tokenizer, socket_path, max_slots, None)
}

#[cfg(unix)]
fn start_server_with_model_on_unix_and_adapter(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    socket_path: &Path,
    max_slots: usize,
    initial_adapter: Option<LoadedAdapter>,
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
    let sched_tok = Arc::clone(&tokenizer);
    let sched_handle = thread::spawn(move || {
        scheduler_loop(model, sched_tok, max_slots, sched_pool, cmd_rx, initial_adapter);
    });

    let accept_handle = thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else {
                continue;
            };
            let pool_c = Arc::clone(&pool);
            let tok_c = Arc::clone(&tokenizer);
            let tx_c = cmd_tx.clone();
            thread::spawn(move || {
                let Ok(read_stream) = stream.try_clone() else {
                    return;
                };
                handle_client(
                    BufReader::new(read_stream),
                    stream,
                    tok_c,
                    max_slots,
                    pool_c,
                    tx_c,
                );
            });
        }
        let _ = cmd_tx.send(SchedCmd::Shutdown);
    });

    Ok((bound_path, accept_handle, sched_handle))
}

/// Load Qwen4 from `model_dir`, bind `listen_addr` (`HOST:PORT` or `unix:PATH`), print `READY listen=<addr> max_slots=<n>` on stdout, and serve forever.
pub fn run_server(model_dir: &Path, listen_addr: &str, max_slots: usize) -> Result<(), InferError> {
    run_server_with_adapter(model_dir, listen_addr, max_slots, None)
}

/// Load Qwen4 from `model_dir`, optionally validate and preload `initial_adapter` (`DRSKLR01` or
/// `DRSKLR02`) before printing `READY`, bind `listen_addr`, and serve forever.
pub fn run_server_with_adapter(
    model_dir: &Path,
    listen_addr: &str,
    max_slots: usize,
    initial_adapter: Option<&Path>,
) -> Result<(), InferError> {
    let load_start = Instant::now();
    let tokenizer = Arc::new(Qwen4Tokenizer::load(model_dir)?);
    let model = Arc::new(Qwen4Model::load(model_dir)?);
    let loaded_adapter = match initial_adapter {
        Some(path) => {
            let adapter = LoadedAdapter::load(path, &model)?;
            eprintln!(
                "[droska-infer] loaded {} adapter from {}",
                adapter.format_name(),
                path.display()
            );
            Some(adapter)
        }
        None => None,
    };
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
                start_server_with_model_on_unix_and_adapter(
                    model,
                    tokenizer,
                    Path::new(sock_str),
                    max_slots,
                    loaded_adapter,
                )?;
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
        let (bound_addr, accept_handle, sched_handle) = start_server_with_model_and_adapter(
            model,
            tokenizer,
            listen_addr,
            max_slots,
            loaded_adapter,
        )?;
        (bound_addr.to_string(), accept_handle, sched_handle)
    };
    println!("READY listen={ready_listen} max_slots={max_slots}");
    let _ = std::io::stdout().flush();

    let _ = accept_handle.join();
    let _ = sched_handle.join();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ToolCall;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use std::fs;

    fn load_serve_test_tokenizer(label: &str) -> (PathBuf, Qwen4Tokenizer) {
        let mut rnd = [0u8; 4];
        getrandom::fill(&mut rnd).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "droska_serve_test_{label}_{}",
            u32::from_le_bytes(rnd)
        ));
        fs::create_dir_all(&dir).unwrap();
        let mut lines = Vec::new();
        for b in 0u8..=255 {
            lines.push(format!("{} {b}", BASE64.encode([b])));
        }
        fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({
                "added_tokens_decoder": {
                    "256": { "content": "<|endoftext|>" },
                    "257": { "content": "<|im_start|>" },
                    "258": { "content": "<|im_end|>" },
                    "259": { "content": "<tool_call>" },
                    "260": { "content": "</tool_call>" },
                    "261": { "content": "<think>" },
                    "262": { "content": "</think>" }
                }
            })
            .to_string(),
        )
        .unwrap();
        let tok = Qwen4Tokenizer::load(&dir).unwrap();
        (dir, tok)
    }

    #[test]
    fn start_turn_messages_include_full_history_between_system_and_user() {
        let (dir, tok) = load_serve_test_tokenizer("multiturn");
        let history = vec![
            ChatMessage::user("first"),
            ChatMessage::assistant(
                Some("calling".to_owned()),
                Some("plan".to_owned()),
                vec![ToolCall {
                    id: Some("c1".to_owned()),
                    name: "read".to_owned(),
                    arguments: serde_json::json!({ "path": "a.rs" }),
                }],
            ),
            ChatMessage::tool("fn a() {}", Some("c1".to_owned())),
            ChatMessage::assistant(Some("answer 1".to_owned()), Some("done".to_owned()), Vec::new()),
        ];
        let msgs = build_start_turn_messages("sys".to_owned(), history.clone(), "second".to_owned());
        assert_eq!(msgs.len(), 6);
        assert_eq!(msgs[0], ChatMessage::system("sys"));
        assert_eq!(&msgs[1..5], history.as_slice());
        assert_eq!(msgs[5], ChatMessage::user("second"));

        let ids = tok
            .encode_chat(&msgs, &[], true, ReasoningEffort::High, true)
            .unwrap();
        let decoded = tok.decode(&ids).unwrap();
        assert!(decoded.contains("<|im_start|>user\nfirst<|im_end|>"));
        assert!(decoded.contains("<think>plan</think>calling<tool_call>"));
        assert!(decoded.contains("<|im_start|>tool\nfn a() {}\n<|im_end|>"));
        assert!(decoded.contains("<think>done</think>answer 1<|im_end|>"));
        assert!(decoded.ends_with("<|im_start|>user\nsecond<|im_end|>\n<|im_start|>assistant\n<think>"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rollback_close_and_continue_user_matches_clean_empty_assistant_turn() {
        let (dir, tok) = load_serve_test_tokenizer("rollback");
        let im_end = tok.special_token_id("<|im_end|>").unwrap();
        let think_c = tok.special_token_id("</think>").unwrap();

        for effort in [
            ReasoningEffort::Off,
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::XHigh,
        ] {
            let mut close = rollback_close_tokens(&tok, effort, im_end);
            let mut close_count_in_pp = close.len();
            if effort == ReasoningEffort::Off {
                assert_eq!(close, vec![im_end]);
            } else {
                assert_eq!(close, vec![think_c, im_end]);
            }

            let sys = ChatMessage::system("sys");
            let usr1 = ChatMessage::user("question");
            let retry_msg = "Please close </think> and answer.";

            let prefix = tok
                .encode_chat(&[sys.clone(), usr1.clone()], &[], true, effort, true)
                .unwrap();
            let suffix = tok.encode_user_turn_suffix(retry_msg, effort).unwrap();
            let (combined_suffix, hidden_len) =
                prepend_pending_prefix(&mut close, &mut close_count_in_pp, suffix);
            assert!(close.is_empty(), "pending_prefix_tokens must be drained");
            assert_eq!(close_count_in_pp, 0);
            assert_eq!(hidden_len, 0);

            let mut incremental = prefix;
            incremental.extend_from_slice(&combined_suffix);

            let empty_asst = ChatMessage::assistant(None, None, Vec::new());
            let expected = tok
                .encode_chat(
                    &[sys, usr1, empty_asst, ChatMessage::user(retry_msg)],
                    &[],
                    true,
                    effort,
                    true,
                )
                .unwrap();
            assert_eq!(incremental, expected, "rollback sequence mismatch for {effort:?}");
        }

        // Deferred EOS token is prepended with hidden_prefix_len == 1 (excluded from pp_tokens).
        let mut deferred_eos = vec![im_end];
        let mut count_in_pp = 0usize;
        let (with_eos, hidden) =
            prepend_pending_prefix(&mut deferred_eos, &mut count_in_pp, vec![10, 20]);
        assert_eq!(with_eos, vec![im_end, 10, 20]);
        assert_eq!(hidden, 1);
        assert!(deferred_eos.is_empty());

        // Calling prepend_pending_prefix when pending is empty leaves suffix untouched.
        let mut empty = Vec::new();
        let mut empty_cnt = 0usize;
        assert_eq!(
            prepend_pending_prefix(&mut empty, &mut empty_cnt, vec![10, 20]),
            (vec![10, 20], 0)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn eos_cache_token_normalizes_endoftext_to_im_end() {
        let im_end = 248_046u32;
        let endoftext = 248_044u32;
        let eos_ids = [im_end, endoftext];

        assert_eq!(eos_cache_token(im_end, &eos_ids), Some(im_end));
        assert_eq!(eos_cache_token(endoftext, &eos_ids), Some(im_end));
        assert_eq!(eos_cache_token(42, &eos_ids), None);
    }

    #[test]
    fn finish_turn_returns_expected_error_kinds_for_rollback_decisions() {
        let (dir, tok) = load_serve_test_tokenizer("finish_turn");
        let think_c = tok.special_token_id("</think>").unwrap();
        let endoftext = tok.special_token_id("<|endoftext|>").unwrap();

        let make_turn = |gen_ids: Vec<u32>| -> (ActiveTurn, Receiver<ServerEvent>) {
            let (tx, rx) = mpsc::channel();
            (
                ActiveTurn {
                    reply: tx,
                    max_new_tokens: 16,
                    return_token_trace: false,
                    include_logprobs: false,
                    prompt_ids: Vec::new(),
                    generated_ids: gen_ids,
                    generated_logprobs: Vec::new(),
                    seen_local_ids: Vec::new(),
                    pending_bytes: Vec::new(),
                    pp_tokens: 8,
                    pp_ms: 1.0,
                    tg_ms: 2.0,
                    queue_ms: 0.5,
                    last_progress: Instant::now(),
                    draft_steps: 0,
                    draft_proposed: 0,
                    draft_accepted: 0,
                },
                rx,
            )
        };

        // 1. AbortedLoop -> Some(AbortedLoop)
        let (t1, rx1) = make_turn(vec![b'a' as u32]);
        assert_eq!(
            finish_turn(&tok, &[], ReasoningEffort::High, None, true, t1).0,
            Some(TurnErrorKind::AbortedLoop)
        );
        assert!(matches!(
            rx1.recv().unwrap(),
            ServerEvent::TurnError {
                kind: TurnErrorKind::AbortedLoop,
                ..
            }
        ));

        // 2. Malformed (missing </think>) -> Some(Malformed)
        let (t2, rx2) = make_turn(vec![b'x' as u32]);
        assert_eq!(
            finish_turn(&tok, &[], ReasoningEffort::High, Some(endoftext), false, t2).0,
            Some(TurnErrorKind::Malformed)
        );
        assert!(matches!(
            rx2.recv().unwrap(),
            ServerEvent::TurnError {
                kind: TurnErrorKind::Malformed,
                ..
            }
        ));

        // 3. MaxTokens -> Some(MaxTokens) (must NOT trigger rollback)
        let (t3, rx3) = make_turn(vec![b'x' as u32]);
        assert_eq!(
            finish_turn(&tok, &[], ReasoningEffort::High, None, false, t3).0,
            Some(TurnErrorKind::MaxTokens)
        );
        assert!(matches!(
            rx3.recv().unwrap(),
            ServerEvent::TurnError {
                kind: TurnErrorKind::MaxTokens,
                ..
            }
        ));

        // 4. Clean Done with <|endoftext|> stop token -> None and tg_tokens includes stop token
        let mut ok_ids = tok.tokenize_segment("thought", false).unwrap();
        ok_ids.push(think_c);
        ok_ids.extend(tok.tokenize_segment("answer", false).unwrap());
        let expected_tg = ok_ids.len() + 1;
        let (t4, rx4) = make_turn(ok_ids);
        assert_eq!(
            finish_turn(&tok, &[], ReasoningEffort::High, Some(endoftext), false, t4).0,
            None
        );
        match rx4.recv().unwrap() {
            ServerEvent::Done {
                parsed,
                stats,
                token_trace,
            } => {
                assert_eq!(parsed.reasoning_content.as_deref(), Some("thought"));
                assert_eq!(parsed.content.as_deref(), Some("answer"));
                assert_eq!(stats.tg_tokens, expected_tg);
                assert_eq!(token_trace, None);
            }
            other => panic!("expected Done, got {other:?}"),
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_event_and_forward_coalesce_into_single_writes() {
        struct CountingWriter {
            buf: Vec<u8>,
            writes: usize,
            flushes: usize,
        }
        impl Write for CountingWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.writes += 1;
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.flushes += 1;
                Ok(())
            }
        }

        let mut w = CountingWriter {
            buf: Vec::new(),
            writes: 0,
            flushes: 0,
        };
        let mut scratch = Vec::new();
        write_event(&mut w, &mut scratch, &ServerEvent::Pong { max_slots: 8 }).unwrap();
        assert_eq!(w.writes, 1);
        assert_eq!(w.flushes, 1);
        assert!(w.buf.ends_with(b"\n"));
        let parsed: ServerEvent = serde_json::from_slice(&w.buf[..w.buf.len() - 1]).unwrap();
        assert!(matches!(parsed, ServerEvent::Pong { max_slots: 8 }));

        // Coalescing burst of queued events into one write call.
        w.buf.clear();
        w.writes = 0;
        w.flushes = 0;
        let (tx, rx) = mpsc::channel();
        tx.send(ServerEvent::Chunk {
            text: "hi".to_owned(),
        })
        .unwrap();
        tx.send(ServerEvent::Error {
            message: "stop".to_owned(),
        })
        .unwrap();
        assert!(forward_turn_events(&mut w, &mut scratch, rx));
        assert_eq!(w.writes, 1);
        assert_eq!(w.flushes, 1);
        let text = std::str::from_utf8(&w.buf).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn cache_pools_cap_and_release_checkpoints() {
        let mut pools = CachePools::default();
        for _ in 0..(MAX_POOLED_CHECKPOINTS + 4) {
            pools.release_checkpoint(DecodeCacheCheckpoint::default());
        }
        assert_eq!(pools.free_checkpoints.len(), MAX_POOLED_CHECKPOINTS);
        let _ = pools.acquire_checkpoint();
        assert_eq!(pools.free_checkpoints.len(), MAX_POOLED_CHECKPOINTS - 1);
    }
}
