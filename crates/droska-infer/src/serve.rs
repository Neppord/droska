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
    PromptLookupIndex, SERVE_ADAPTIVE_PLD_MAX_DRAFT, SERVE_ADAPTIVE_PLD_MAX_TG_SLOTS,
    SamplingConfig, emit_token_utf8, init_rng, mark_seen_local, sample_next_token_from_topk,
    sample_next_token_inner, sampling_supports_exact_topk, should_abort_loop,
    verify_draft_token_from_topk_with_q, verify_draft_token_with_q,
};
use crate::lmhead_topk::{LmHeadTopkReq, LmHeadTopkScratch};
use crate::lora::Qwen4LoraAdapter;
use crate::model::{
    DecodeCache, DecodeCacheCheckpoint, InferenceBackend, MultiSlotScratch, PrefixSnapshot,
    Qwen4Model, SlotForwardItem, SpecSlotForwardItem, SpecVerifyStash,
};
use crate::mtp::{MTP_MAX_DRAFT_TOKENS, MtpDraftPlan, draft_mtp_tokens};
use crate::tokenizer::{ChatMessage, Qwen4Tokenizer, ReasoningEffort};
use crate::train::log_softmax_at;

const DEFAULT_MAX_BATCH_TOKENS: usize = 256;
const MIN_PP_RESERVE: usize = 64;
const SRPF_MAX_SKIPS: u32 = 4;
const SCORE_LOGITS_BATCH: usize = 64;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(1000);
const MAX_POOLED_CHECKPOINTS: usize = 8;
const MAX_POOLED_SPEC_STASHES: usize = SERVE_ADAPTIVE_PLD_MAX_TG_SLOTS;
const PREFIX_CACHE_CAPACITY: usize = 16;

pub use droska_infer_proto::serve::{
    ClientRequest, MoeRoutingConfig, ServerEvent, TokenTeacherScore, TurnErrorKind, TurnStats,
    TurnTokenTrace,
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

type RoutingKey = (usize, usize, Option<u32>);
type PrefixCacheKey = (u64, RoutingKey, usize);

fn split_worker_slots(max_slots: usize, num_workers: usize) -> Result<Vec<usize>, InferError> {
    if num_workers == 0 {
        return Err(InferError::InvalidConfig("at least one worker is required".into()));
    }
    if max_slots < num_workers {
        return Err(InferError::InvalidConfig(format!(
            "max_slots ({max_slots}) must be >= worker count ({num_workers})"
        )));
    }
    let base = max_slots / num_workers;
    let rem = max_slots % num_workers;
    Ok((0..num_workers)
        .map(|w| base + usize::from(w < rem))
        .collect())
}

struct WorkerSlotState {
    capacity: usize,
    free: Vec<usize>,
    in_flight_scores: usize,
    prefix_keys: Vec<PrefixCacheKey>,
}

struct WorkerPoolState {
    workers: Vec<WorkerSlotState>,
    rr_cursor: usize,
}

struct WorkerPool {
    state: Mutex<WorkerPoolState>,
    cv: Condvar,
}

struct ScoreWorkerGuard<'a> {
    pool: &'a WorkerPool,
    worker_idx: usize,
}

impl Drop for ScoreWorkerGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        st.workers[self.worker_idx].in_flight_scores -= 1;
    }
}

struct WorkerRouter {
    pool: Arc<WorkerPool>,
    worker_txs: Vec<Sender<SchedCmd>>,
    reload_lock: Mutex<()>,
}

impl WorkerPool {
    fn new(worker_caps: &[usize]) -> Self {
        assert!(!worker_caps.is_empty(), "WorkerPool requires >= 1 worker");
        let workers = worker_caps
            .iter()
            .map(|&cap| {
                assert!(cap > 0, "worker capacity must be >= 1");
                WorkerSlotState {
                    capacity: cap,
                    free: (0..cap).rev().collect(),
                    in_flight_scores: 0,
                    prefix_keys: Vec::new(),
                }
            })
            .collect();
        Self {
            state: Mutex::new(WorkerPoolState {
                workers,
                rr_cursor: 0,
            }),
            cv: Condvar::new(),
        }
    }

    #[cfg(test)]
    fn single(max_slots: usize) -> Self {
        Self::new(&[max_slots])
    }

    fn matched_prefix_len(
        keys: &[PrefixCacheKey],
        lookup_boundaries: &[(usize, u64)],
        prompt_len: usize,
        routing_key: RoutingKey,
    ) -> usize {
        for &(end, hash) in lookup_boundaries.iter().rev() {
            if end == 0 || end >= prompt_len {
                continue;
            }
            if keys.contains(&(hash, routing_key, end)) {
                return end;
            }
        }
        0
    }

    fn acquire(
        &self,
        lookup_boundaries: &[(usize, u64)],
        prompt_len: usize,
        routing_key: RoutingKey,
    ) -> (usize, usize) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let n = st.workers.len();
        loop {
            let rr = st.rr_cursor;
            let mut best: Option<(usize, usize, usize, usize)> = None;
            for (w_idx, w) in st.workers.iter().enumerate() {
                if w.free.is_empty() {
                    continue;
                }
                let occupied = w.capacity - w.free.len();
                let prefix_len =
                    Self::matched_prefix_len(&w.prefix_keys, lookup_boundaries, prompt_len, routing_key);
                let dist = (w_idx + n - rr) % n;
                let better = match best {
                    None => true,
                    Some((b_occ, b_pref, b_dist, _)) => {
                        (occupied, std::cmp::Reverse(prefix_len), dist)
                            < (b_occ, std::cmp::Reverse(b_pref), b_dist)
                    }
                };
                if better {
                    best = Some((occupied, prefix_len, dist, w_idx));
                }
            }
            if let Some((_, _, _, w_idx)) = best {
                st.rr_cursor = (w_idx + 1) % n;
                let slot_id = st.workers[w_idx].free.pop().expect("non-empty free list");
                return (w_idx, slot_id);
            }
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn release(&self, worker_idx: usize, slot_id: usize) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.workers[worker_idx].free.push(slot_id);
        self.cv.notify_one();
    }

    fn sync_prefix_keys(&self, worker_idx: usize, keys: Vec<PrefixCacheKey>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.workers[worker_idx].prefix_keys = keys;
    }

    fn acquire_score_worker(&self) -> ScoreWorkerGuard<'_> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let n = st.workers.len();
        let rr = st.rr_cursor;
        let mut best_w = 0usize;
        let mut best_key = (usize::MAX, usize::MAX);
        for (w_idx, w) in st.workers.iter().enumerate() {
            let load = (w.capacity - w.free.len()) + w.in_flight_scores;
            let dist = (w_idx + n - rr) % n;
            let key = (load, dist);
            if key < best_key {
                best_key = key;
                best_w = w_idx;
            }
        }
        st.rr_cursor = (best_w + 1) % n;
        st.workers[best_w].in_flight_scores += 1;
        ScoreWorkerGuard {
            pool: self,
            worker_idx: best_w,
        }
    }
}

enum SchedCmd {
    StartTurn {
        slot_id: usize,
        prompt_ids: Vec<u32>,
        lookup_boundaries: Vec<(usize, u64)>,
        save_boundaries: Vec<usize>,
        tools: Vec<Value>,
        effort: ReasoningEffort,
        max_tokens: usize,
        sampling: SamplingConfig,
        rng_state: u64,
        return_token_trace: bool,
        include_logprobs: bool,
        moe_routing: MoeRoutingConfig,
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
        moe_routing: MoeRoutingConfig,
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
        lookup_boundaries: Vec<(usize, u64)>,
        save_boundaries: Vec<usize>,
        turn: ActiveTurn,
    },
    ReadyToDecode {
        token: u32,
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
    spec_stash: Option<SpecVerifyStash>,
    turn_checkpoint: Option<DecodeCacheCheckpoint>,
    turn_lookup_len: usize,
    pending_prefix_tokens: Vec<u32>,
    pending_prefix_count_in_pp: usize,
    pending_already_generated: usize,
    return_token_trace: bool,
    include_logprobs: bool,
    adapter_epoch: u64,
    unemitted_prompt_ids: Vec<u32>,
    cands: Vec<(u32, f32)>,
    draft_buf: Vec<u32>,
    mtp_plan: MtpDraftPlan,
    phase: SlotPhase,
}

#[derive(Default)]
struct CachePools {
    free_caches: Vec<DecodeCache>,
    free_checkpoints: Vec<DecodeCacheCheckpoint>,
    free_spec_stashes: Vec<SpecVerifyStash>,
}

impl CachePools {
    fn acquire_cache(&mut self, model: &Qwen4Model, moe_routing: MoeRoutingConfig) -> DecodeCache {
        let mut cache = if let Some(mut cache) = self.free_caches.pop() {
            cache.reset(model.config.eos_token_id);
            cache
        } else {
            model.new_cache()
        };
        cache.moe_routing = moe_routing;
        cache
    }

    fn acquire_cache_for_snapshot(
        &mut self,
        model: &Qwen4Model,
        snapshot: &PrefixSnapshot,
        moe_routing: MoeRoutingConfig,
    ) -> DecodeCache {
        let mut cache = self.free_caches.pop().unwrap_or_else(|| model.new_cache());
        cache.restore_full_snapshot(snapshot);
        cache.moe_routing = moe_routing;
        cache
    }

    fn acquire_checkpoint(&mut self) -> DecodeCacheCheckpoint {
        self.free_checkpoints.pop().unwrap_or_default()
    }

    fn release_checkpoint(&mut self, ckpt: DecodeCacheCheckpoint) {
        if self.free_checkpoints.len() < MAX_POOLED_CHECKPOINTS {
            self.free_checkpoints.push(ckpt);
        }
    }

    fn acquire_spec_stash(&mut self) -> SpecVerifyStash {
        self.free_spec_stashes.pop().unwrap_or_default()
    }

    fn release_spec_stash(&mut self, stash: SpecVerifyStash) {
        if self.free_spec_stashes.len() < MAX_POOLED_SPEC_STASHES {
            self.free_spec_stashes.push(stash);
        }
    }

    fn release_slot_checkpoints(&mut self, slot: &mut Slot) {
        if let Some(ckpt) = slot.turn_checkpoint.take() {
            self.release_checkpoint(ckpt);
        }
        if let Some(stash) = slot.spec_stash.take() {
            self.release_spec_stash(stash);
        }
    }

    fn recycle_slot(&mut self, mut slot: Slot, occupied_slots: usize) {
        self.free_caches.push(slot.cache);
        if occupied_slots == 0 {
            self.free_checkpoints.clear();
            self.free_spec_stashes.clear();
        } else {
            let cap = MAX_POOLED_CHECKPOINTS.min(occupied_slots);
            if let Some(ckpt) = slot.turn_checkpoint.take()
                && self.free_checkpoints.len() < cap
            {
                self.free_checkpoints.push(ckpt);
            }
            self.free_checkpoints.truncate(cap);
            if let Some(stash) = slot.spec_stash.take() {
                self.release_spec_stash(stash);
            }
        }
    }
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &tok in tokens {
        h ^= tok as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct PrefixCacheEntry {
    hash: u64,
    routing_key: (usize, usize, Option<u32>),
    last_used: u64,
    snapshot: PrefixSnapshot,
}

/// Bounded LRU cache of full cross-slot [`PrefixSnapshot`]s keyed by `(hash, routing_key, len)`
/// with exact token-slice equality verification (zero hash-collision risk).
struct PrefixCache {
    capacity: usize,
    clock: u64,
    entries: Vec<PrefixCacheEntry>,
}

impl PrefixCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            clock: 0,
            entries: Vec::with_capacity(capacity),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn keys_snapshot(&self) -> Vec<PrefixCacheKey> {
        self.entries
            .iter()
            .map(|e| (e.hash, e.routing_key, e.snapshot.fed_tokens().len()))
            .collect()
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn find_exact(
        &self,
        tokens: &[u32],
        hash: u64,
        routing_key: (usize, usize, Option<u32>),
    ) -> Option<usize> {
        self.entries.iter().position(|e| {
            e.hash == hash && e.routing_key == routing_key && e.snapshot.fed_tokens() == tokens
        })
    }

    fn peek_matched_len(
        &self,
        prompt_ids: &[u32],
        lookup_boundaries: &[(usize, u64)],
        routing_key: (usize, usize, Option<u32>),
    ) -> usize {
        for &(end, hash) in lookup_boundaries.iter().rev() {
            if end == 0 || end >= prompt_ids.len() {
                continue;
            }
            if self.find_exact(&prompt_ids[..end], hash, routing_key).is_some() {
                return end;
            }
        }
        0
    }

    fn lookup_longest(
        &mut self,
        prompt_ids: &[u32],
        lookup_boundaries: &[(usize, u64)],
        routing_key: (usize, usize, Option<u32>),
    ) -> Option<&PrefixSnapshot> {
        for &(end, hash) in lookup_boundaries.iter().rev() {
            if end == 0 || end >= prompt_ids.len() {
                continue;
            }
            if let Some(idx) = self.find_exact(&prompt_ids[..end], hash, routing_key) {
                let tick = self.next_tick();
                self.entries[idx].last_used = tick;
                return Some(&self.entries[idx].snapshot);
            }
        }
        None
    }

    fn insert_from_cache(&mut self, cache: &DecodeCache, routing_key: (usize, usize, Option<u32>)) {
        let tokens = cache.fed_tokens();
        if tokens.is_empty() || self.capacity == 0 {
            return;
        }
        let hash = hash_tokens(tokens);
        if let Some(idx) = self.find_exact(tokens, hash, routing_key) {
            self.entries[idx].last_used = self.next_tick();
            return;
        }
        let tick = self.next_tick();
        if self.entries.len() < self.capacity {
            let mut snapshot = PrefixSnapshot::default();
            cache.save_full_snapshot(&mut snapshot);
            self.entries.push(PrefixCacheEntry {
                hash,
                routing_key,
                last_used: tick,
                snapshot,
            });
        } else {
            let lru_idx = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
                .expect("non-empty prefix cache at capacity");
            let entry = &mut self.entries[lru_idx];
            cache.save_full_snapshot(&mut entry.snapshot);
            entry.hash = hash;
            entry.routing_key = routing_key;
            entry.last_used = tick;
        }
    }
}

fn compute_start_turn_boundaries(
    prompt_ids: &[u32],
    message_ends: &[usize],
    history_len: usize,
) -> (Vec<(usize, u64)>, Vec<usize>) {
    let prompt_len = prompt_ids.len();
    let mut lookup_boundaries = Vec::with_capacity(history_len + 1);
    for &end in &message_ends[..=history_len] {
        if end > 0 && end < prompt_len && lookup_boundaries.last().is_none_or(|&(prev, _)| prev < end)
        {
            lookup_boundaries.push((end, hash_tokens(&prompt_ids[..end])));
        }
    }
    let mut save_boundaries = Vec::with_capacity(2);
    let sys_tools_end = message_ends[0];
    if sys_tools_end > 0 && sys_tools_end < prompt_len {
        save_boundaries.push(sys_tools_end);
    }
    if history_len > 0 {
        let history_end = message_ends[history_len];
        if history_end > sys_tools_end && history_end < prompt_len {
            save_boundaries.push(history_end);
        }
    }
    (lookup_boundaries, save_boundaries)
}

fn shift_save_boundaries(save_boundaries: &[usize], matched_len: usize, remaining_len: usize) -> Vec<usize> {
    save_boundaries
        .iter()
        .filter_map(|&b| {
            let rel = b.checked_sub(matched_len)?;
            (rel > 0 && rel < remaining_len).then_some(rel)
        })
        .collect()
}

enum PreparedStep {
    Prefill {
        tokens: Vec<u32>,
        logits_start: usize,
        is_final: bool,
        offset: usize,
        hidden_prefix_len: usize,
        full_tokens: Vec<u32>,
        save_snapshot_after: bool,
        save_boundaries: Vec<usize>,
        turn: ActiveTurn,
    },
    DecodeSingle {
        token: u32,
        turn: ActiveTurn,
    },
    DecodeDraft {
        tokens: Vec<u32>,
        draft_len: usize,
        draft_q_dists: Vec<Option<Vec<(u32, f32)>>>,
        turn: ActiveTurn,
    },
}

impl PreparedStep {
    fn tokens(&self) -> &[u32] {
        match self {
            Self::Prefill { tokens, .. } | Self::DecodeDraft { tokens, .. } => tokens,
            Self::DecodeSingle { token, .. } => std::slice::from_ref(token),
        }
    }

    fn logits_start(&self) -> usize {
        match self {
            Self::Prefill { logits_start, .. } => *logits_start,
            Self::DecodeSingle { .. } | Self::DecodeDraft { .. } => 0,
        }
    }

    fn out_rows(&self) -> usize {
        self.tokens().len() - self.logits_start()
    }

    fn turn(&self) -> &ActiveTurn {
        match self {
            Self::Prefill { turn, .. }
            | Self::DecodeSingle { turn, .. }
            | Self::DecodeDraft { turn, .. } => turn,
        }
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
    if let Some(stash) = slot.spec_stash.take() {
        caches.release_spec_stash(stash);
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
    stop_eos: Option<(u32, Option<f32>)>,
    aborted_loop: bool,
    mut turn: ActiveTurn,
) -> (Option<TurnErrorKind>, Vec<u32>) {
    let tg_tokens = turn.generated_ids.len() + usize::from(stop_eos.is_some());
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
        let rolled_back_prompt = if turn.return_token_trace {
            turn.prompt_ids.clone()
        } else {
            Vec::new()
        };
        let token_trace = turn.return_token_trace.then_some(TurnTokenTrace {
            prompt_ids: turn.prompt_ids,
            generated_ids: turn.generated_ids,
            generated_logprobs: turn.generated_logprobs,
        });
        (
            ServerEvent::TurnError {
                kind: TurnErrorKind::AbortedLoop,
                message: "local Qwen4 entered a repetition loop".to_owned(),
                stats,
                token_trace,
            },
            Some(TurnErrorKind::AbortedLoop),
            rolled_back_prompt,
        )
    } else if let Some((feed_eos, stop_logprob)) = stop_eos {
        match tokenizer.parse_generated_turn_with_tools(&turn.generated_ids, effort, tools) {
            Ok(parsed) => {
                let token_trace = turn.return_token_trace.then(|| {
                    turn.generated_ids.push(feed_eos);
                    if turn.include_logprobs {
                        turn.generated_logprobs
                            .push(stop_logprob.expect("include_logprobs requires EOS logprob"));
                    }
                    TurnTokenTrace {
                        prompt_ids: turn.prompt_ids,
                        generated_ids: turn.generated_ids,
                        generated_logprobs: turn.generated_logprobs,
                    }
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
            Err(InferError::Tokenizer(message)) => {
                let rolled_back_prompt = if turn.return_token_trace {
                    turn.prompt_ids.clone()
                } else {
                    Vec::new()
                };
                let token_trace = turn.return_token_trace.then_some(TurnTokenTrace {
                    prompt_ids: turn.prompt_ids,
                    generated_ids: turn.generated_ids,
                    generated_logprobs: turn.generated_logprobs,
                });
                (
                    ServerEvent::TurnError {
                        kind: TurnErrorKind::Malformed,
                        message,
                        stats,
                        token_trace,
                    },
                    Some(TurnErrorKind::Malformed),
                    rolled_back_prompt,
                )
            }
            Err(err) => (
                ServerEvent::Error {
                    message: err.to_string(),
                },
                None,
                Vec::new(),
            ),
        }
    } else {
        let token_trace = turn.return_token_trace.then_some(TurnTokenTrace {
            prompt_ids: turn.prompt_ids,
            generated_ids: turn.generated_ids,
            generated_logprobs: turn.generated_logprobs,
        });
        (
            ServerEvent::TurnError {
                kind: TurnErrorKind::MaxTokens,
                message: "local Qwen4 response hit max_tokens before stop token".to_owned(),
                stats,
                token_trace,
            },
            Some(TurnErrorKind::MaxTokens),
            Vec::new(),
        )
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

struct PrefillEntry {
    slot_id: usize,
    skips: u32,
}

/// Shortest-Remaining-Prefill-First (SRPF) queue with per-entry aging so short continuations
/// jump ahead of long cold prefills while guaranteeing long prefills never starve.
#[derive(Default)]
struct PrefillQueue {
    entries: Vec<PrefillEntry>,
}

impl PrefillQueue {
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn enqueue(&mut self, slot_id: usize) {
        if !self.entries.iter().any(|e| e.slot_id == slot_id) {
            self.entries.push(PrefillEntry { slot_id, skips: 0 });
        }
    }

    fn remove(&mut self, slot_id: usize) {
        self.entries.retain(|e| e.slot_id != slot_id);
    }

    fn prune_non_prefill(&mut self, slots: &[Option<Slot>]) {
        self.entries.retain(|e| {
            slots[e.slot_id]
                .as_ref()
                .is_some_and(|sl| matches!(sl.phase, SlotPhase::Prefill { .. }))
        });
    }

    fn select_next_by(
        &self,
        exclude: &[usize],
        rem_of: impl Fn(usize) -> Option<usize>,
    ) -> Option<usize> {
        let mut best: Option<(usize, bool, u32, usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            if exclude.contains(&entry.slot_id) {
                continue;
            }
            let Some(rem) = rem_of(entry.slot_id) else {
                continue;
            };
            let aged = entry.skips >= SRPF_MAX_SKIPS;
            let better = match best {
                None => true,
                Some((_, best_aged, best_skips, best_rem, best_idx)) => match (aged, best_aged) {
                    (true, false) => true,
                    (false, true) => false,
                    (true, true) => {
                        (std::cmp::Reverse(entry.skips), rem, idx)
                            < (std::cmp::Reverse(best_skips), best_rem, best_idx)
                    }
                    (false, false) => {
                        (rem, std::cmp::Reverse(entry.skips), idx)
                            < (best_rem, std::cmp::Reverse(best_skips), best_idx)
                    }
                },
            };
            if better {
                best = Some((entry.slot_id, aged, entry.skips, rem, idx));
            }
        }
        best.map(|(sid, _, _, _, _)| sid)
    }

    fn select_next(
        &self,
        slots: &[Option<Slot>],
        prefix_cache: &PrefixCache,
        k_exp: usize,
        exclude: &[usize],
    ) -> Option<usize> {
        self.select_next_by(exclude, |sid| {
            let slot = slots[sid].as_ref()?;
            effective_remaining_pp(slot, prefix_cache, k_exp)
        })
    }

    fn finish_step(&mut self, scheduled_ids: &[usize], finished_ids: &[usize]) {
        if scheduled_ids.is_empty() {
            return;
        }
        // An entry was skipped iff a later-arrived entry (higher queue index) ran ahead of it.
        // Earlier-arrived entries running in FIFO order do not increment `skips`, so a cold wave
        // of identical StartTurns lets slot 0 finish populating `PrefixCache` before followers run.
        let max_scheduled_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| scheduled_ids.contains(&e.slot_id))
            .map(|(i, _)| i)
            .max();
        if let Some(max_idx) = max_scheduled_idx {
            for (idx, entry) in self.entries.iter_mut().enumerate() {
                if scheduled_ids.contains(&entry.slot_id) {
                    entry.skips = 0;
                } else if idx < max_idx {
                    entry.skips = entry.skips.saturating_add(1);
                }
            }
        }
        self.entries.retain(|e| !finished_ids.contains(&e.slot_id));
    }
}

fn effective_remaining_pp(slot: &Slot, prefix_cache: &PrefixCache, k_exp: usize) -> Option<usize> {
    let SlotPhase::Prefill {
        tokens,
        offset,
        lookup_boundaries,
        ..
    } = &slot.phase
    else {
        return None;
    };
    let rem = tokens.len() - *offset;
    if *offset == 0 && !lookup_boundaries.is_empty() {
        let routing_key = slot.cache.moe_routing().canonical_key(k_exp);
        let matched = prefix_cache.peek_matched_len(tokens, lookup_boundaries, routing_key);
        Some(rem.saturating_sub(matched))
    } else {
        Some(rem)
    }
}

/// Halt compute and recycle the slot's cache state without releasing the `SlotPool` lease.
/// Used when a mid-turn disconnect is noticed before the client handler sends `DropSlot`.
fn abort_slot_compute(
    slot_id: usize,
    slots: &mut [Option<Slot>],
    pp_queue: &mut PrefillQueue,
    caches: &mut CachePools,
) {
    pp_queue.remove(slot_id);
    if let Some(slot) = slots[slot_id].take() {
        let occupied = slots.iter().filter(|s| s.is_some()).count();
        caches.recycle_slot(slot, occupied);
    }
}

/// Tear down any remaining slot state and unconditionally return `slot_id` to `WorkerPool`
/// (including when an earlier `StartTurn` failed before initializing `slots[slot_id]`).
fn drop_slot(
    worker_idx: usize,
    slot_id: usize,
    slots: &mut [Option<Slot>],
    pp_queue: &mut PrefillQueue,
    pool: &WorkerPool,
    caches: &mut CachePools,
) {
    abort_slot_compute(slot_id, slots, pp_queue, caches);
    pool.release(worker_idx, slot_id);
}

fn validate_serve_eos_vocab(model: &Qwen4Model) -> Result<(), InferError> {
    let Some(&primary_eos) = model.gen_config.eos_token_ids.first() else {
        return Err(InferError::InvalidConfig(
            "generation_config.json eos_token_ids must be non-empty".into(),
        ));
    };
    if model.map_global_to_local(primary_eos).is_none() {
        return Err(InferError::InvalidConfig(format!(
            "primary EOS token {primary_eos} (eos_token_ids[0]) is missing from compacted lm_head kept_ids"
        )));
    }
    Ok(())
}

type ScoredLogitsRow = (f32, f64, Option<f64>, Vec<u32>, Vec<f32>);

fn score_logits_row(
    logits: &[f32],
    target_local: usize,
    top_k: usize,
    model: &Qwen4Model,
    cands: &mut Vec<(u32, f32)>,
) -> Result<ScoredLogitsRow, String> {
    let mut max_v = f64::NEG_INFINITY;
    for (local_i, &v) in logits.iter().enumerate() {
        if v.is_nan() || v == f32::INFINITY {
            return Err(format!("non-finite logit {v} at local index {local_i}"));
        }
        max_v = max_v.max(v as f64);
    }
    let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
    let ln_sum_exp = sum_exp.ln();
    let log_z = max_v + ln_sum_exp;
    let target_logprob = ((logits[target_local] as f64 - max_v) - ln_sum_exp) as f32;
    if !log_z.is_finite() || !target_logprob.is_finite() {
        return Err(format!(
            "non-finite score values (log_z={log_z}, target_logprob={target_logprob})"
        ));
    }
    if top_k == 0 {
        return Ok((target_logprob, log_z, None, Vec::new(), Vec::new()));
    }
    cands.clear();
    cands.reserve(logits.len());
    for (local_i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            cands.push((model.map_local_to_global(local_i as u32), v));
        }
    }
    let k = top_k.min(cands.len());
    if k == 0 {
        return Ok((target_logprob, log_z, None, Vec::new(), Vec::new()));
    }
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let log_tail_z = if k < cands.len() {
        cands.select_nth_unstable_by(k - 1, cmp);
        let tail = &cands[k..];
        let tail_max = tail
            .iter()
            .fold(f64::NEG_INFINITY, |m, &(_, v)| m.max(v as f64));
        let tail_sum: f64 = tail.iter().map(|&(_, v)| ((v as f64) - tail_max).exp()).sum();
        let ltz = tail_max + tail_sum.ln();
        if !ltz.is_finite() {
            return Err(format!("non-finite log_tail_z={ltz}"));
        }
        cands.truncate(k);
        Some(ltz)
    } else {
        None
    };
    cands.sort_unstable_by(cmp);
    let top_k_ids = cands.iter().map(|&(global_id, _)| global_id).collect();
    let top_k_logits = cands.iter().map(|&(_, v)| v).collect();
    Ok((target_logprob, log_z, log_tail_z, top_k_ids, top_k_logits))
}

fn handle_score_sequence(
    model: &Qwen4Model,
    active_adapter: Option<&LoadedAdapter>,
    caches: &mut CachePools,
    token_ids: Vec<u32>,
    score_positions: Vec<usize>,
    top_k: usize,
    moe_routing: MoeRoutingConfig,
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
    let mut cache = caches.acquire_cache(model, moe_routing);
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
            let (target_logprob, log_z, log_tail_z, top_k_ids, top_k_logits) =
                match score_logits_row(row, target_local as usize, top_k, model, &mut cands) {
                    Ok(vals) => vals,
                    Err(message) => {
                        return ServerEvent::Error {
                            message: format!("score_sequence failed at position {pos}: {message}"),
                        };
                    }
                };
            scores[orig_idx] = Some(TokenTeacherScore {
                position: pos,
                target_token,
                target_logprob,
                log_z,
                log_tail_z,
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

#[allow(clippy::too_many_arguments)]
fn handle_reload_adapter(
    worker_idx: usize,
    path: Option<String>,
    model: &Qwen4Model,
    active_adapter: &mut Option<LoadedAdapter>,
    adapter_epoch: &mut u64,
    caches: &mut CachePools,
    prefix_cache: &mut PrefixCache,
    pool: &WorkerPool,
    reply: Sender<ServerEvent>,
) {
    let ev = match path {
        None => {
            *active_adapter = None;
            *adapter_epoch += 1;
            caches.free_caches.clear();
            caches.free_checkpoints.clear();
            prefix_cache.clear();
            pool.sync_prefix_keys(worker_idx, Vec::new());
            ServerEvent::AdapterReloaded {
                path: None,
                format: None,
            }
        }
        Some(p) => match LoadedAdapter::load(Path::new(&p), model) {
            Ok(adapter) if model.is_vulkan() && matches!(adapter, LoadedAdapter::LoraV2(_)) => {
                ServerEvent::Error {
                    message: "backbone LoRA (DRSKLR02) is not supported on the Vulkan backend"
                        .to_owned(),
                }
            }
            Ok(adapter) => {
                let format = adapter.format_name().to_owned();
                *active_adapter = Some(adapter);
                *adapter_epoch += 1;
                caches.free_caches.clear();
                caches.free_checkpoints.clear();
                prefix_cache.clear();
                pool.sync_prefix_keys(worker_idx, Vec::new());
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

#[allow(clippy::too_many_arguments)]
fn handle_cmd(
    worker_idx: usize,
    cmd: SchedCmd,
    model: &Qwen4Model,
    active_adapter: Option<&LoadedAdapter>,
    adapter_epoch: u64,
    slots: &mut [Option<Slot>],
    pp_queue: &mut PrefillQueue,
    pool: &WorkerPool,
    caches: &mut CachePools,
    prefix_cache: &mut PrefixCache,
) -> bool {
    match cmd {
        SchedCmd::Shutdown => return false,
        SchedCmd::DropSlot { slot_id } => {
            drop_slot(worker_idx, slot_id, slots, pp_queue, pool, caches);
        }
        SchedCmd::ScoreSequence {
            token_ids,
            score_positions,
            top_k,
            moe_routing,
            reply,
        } => {
            let ev = handle_score_sequence(
                model,
                active_adapter,
                caches,
                token_ids,
                score_positions,
                top_k,
                moe_routing,
            );
            let _ = reply.send(ev);
        }
        SchedCmd::ReloadAdapter { .. } => {
            unreachable!("ReloadAdapter is handled by scheduler_loop FIFO queue");
        }
        SchedCmd::StartTurn {
            slot_id,
            prompt_ids,
            lookup_boundaries,
            save_boundaries,
            tools,
            effort,
            max_tokens,
            sampling,
            rng_state,
            return_token_trace,
            include_logprobs,
            moe_routing,
            enqueued_at,
            reply,
        } => {
            if let Some(old_slot) = slots[slot_id].take() {
                let occupied = slots.iter().filter(|s| s.is_some()).count() + 1;
                caches.recycle_slot(old_slot, occupied);
            }
            let now = Instant::now();
            let queue_ms = enqueued_at.elapsed().as_secs_f64() * 1000.0;
            let lookup = PromptLookupIndex::from_tokens(&prompt_ids);
            let trace_prompt_ids = if return_token_trace {
                prompt_ids.clone()
            } else {
                Vec::new()
            };
            let routing_key = moe_routing.canonical_key(model.config.num_experts_per_tok);
            let (cache, tokens, pending_lookup, pending_saves) =
                if let Some(snap) =
                    prefix_cache.lookup_longest(&prompt_ids, &lookup_boundaries, routing_key)
                {
                    let matched_len = snap.seq_len();
                    let cache = caches.acquire_cache_for_snapshot(model, snap, moe_routing);
                    let suffix = prompt_ids[matched_len..].to_vec();
                    let saves =
                        shift_save_boundaries(&save_boundaries, matched_len, suffix.len());
                    (cache, suffix, Vec::new(), saves)
                } else {
                    (
                        caches.acquire_cache(model, moe_routing),
                        prompt_ids,
                        lookup_boundaries,
                        save_boundaries,
                    )
                };
            let pp_tokens = tokens.len();
            slots[slot_id] = Some(Slot {
                cache,
                lookup,
                effort,
                sampling,
                tools,
                max_tokens,
                rng_state,
                spec_stash: None,
                turn_checkpoint: None,
                turn_lookup_len: 0,
                pending_prefix_tokens: Vec::new(),
                pending_prefix_count_in_pp: 0,
                pending_already_generated: 0,
                return_token_trace,
                include_logprobs: return_token_trace && include_logprobs,
                adapter_epoch,
                unemitted_prompt_ids: Vec::new(),
                cands: Vec::new(),
                draft_buf: Vec::new(),
                mtp_plan: MtpDraftPlan::default(),
                phase: SlotPhase::Prefill {
                    tokens,
                    offset: 0,
                    hidden_prefix_len: 0,
                    lookup_boundaries: pending_lookup,
                    save_boundaries: pending_saves,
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
            pp_queue.enqueue(slot_id);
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
            if slot.adapter_epoch != adapter_epoch {
                let _ = reply.send(ServerEvent::Error {
                    message: format!(
                        "adapter reloaded (slot epoch {} != active epoch {adapter_epoch}); start a new turn",
                        slot.adapter_epoch
                    ),
                });
                return true;
            }
            if start_continuation_turn(slot, suffix, enqueued_at, reply) {
                pp_queue.enqueue(slot_id);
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
        lookup_boundaries: Vec::new(),
        save_boundaries: Vec::new(),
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

fn token_logprob_for_trace(
    row: &[f32],
    local_id: u32,
    global_id: u32,
    model: &Qwen4Model,
) -> f32 {
    let target_local = match eos_cache_token(global_id, &model.gen_config.eos_token_ids) {
        Some(feed_eos) if feed_eos != global_id => model
            .map_global_to_local(feed_eos)
            .expect("im_end EOS token must exist in lm_head vocab"),
        _ => local_id,
    };
    log_softmax_at(row, target_local as usize)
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
        | PreparedStep::DecodeSingle { turn, .. } => {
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
                let logprob = turn.include_logprobs.then(|| {
                    token_logprob_for_trace(
                        slot_logits,
                        local_id,
                        model.map_local_to_global(local_id),
                        model,
                    )
                });
                job.result = SampleResult::Single { local_id, logprob };
            }
        }
        PreparedStep::DecodeDraft {
            tokens,
            draft_len,
            draft_q_dists,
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
                let q_probs = draft_q_dists.get(j).and_then(|o| o.as_deref());
                let (chosen_local, accepted) = verify_draft_token_with_q(
                    row,
                    d_local,
                    q_probs,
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
                let rejected_logprob = turn.include_logprobs.then(|| {
                    token_logprob_for_trace(row, chosen_local, chosen_global, model)
                });
                job.result = SampleResult::Draft(DraftOutcome::Rejected {
                    accepted_globals,
                    rejected_local: chosen_local,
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
                let lp = turn.include_logprobs.then(|| {
                    token_logprob_for_trace(bonus_row, id, model.map_local_to_global(id), model)
                });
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

fn run_sample_job_from_topk(job: &mut SampleJob, topk_rows: &[Vec<(u32, f32)>], model: &Qwen4Model) {
    if job.n_rows == 0 {
        return;
    }
    let slot_topk = &topk_rows[job.row_start..job.row_start + job.n_rows];
    match &mut job.step {
        PreparedStep::Prefill {
            is_final: true,
            turn,
            ..
        }
        | PreparedStep::DecodeSingle { turn, .. } => {
            if turn.generated_ids.len() >= turn.max_new_tokens {
                job.result = SampleResult::MaxTokensReached;
            } else {
                let local_id = sample_next_token_from_topk(
                    &slot_topk[0],
                    &job.sampling,
                    &mut job.rng_state,
                    &mut job.cands,
                );
                job.result = SampleResult::Single {
                    local_id,
                    logprob: None,
                };
            }
        }
        PreparedStep::DecodeDraft {
            tokens,
            draft_len,
            draft_q_dists,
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
                let q_probs = draft_q_dists.get(j).and_then(|o| o.as_deref());
                let (chosen_local, accepted) = verify_draft_token_from_topk_with_q(
                    &slot_topk[j],
                    d_local,
                    q_probs,
                    &job.sampling,
                    &mut job.rng_state,
                    &mut job.cands,
                );
                let chosen_global = model.map_local_to_global(chosen_local);
                if accepted {
                    turn.draft_accepted += 1;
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
                job.result = SampleResult::Draft(DraftOutcome::Rejected {
                    accepted_globals,
                    rejected_local: chosen_local,
                    rejected_logprob: None,
                });
                return;
            }
            let bonus_local = if turn.generated_ids.len() < turn.max_new_tokens {
                Some(sample_next_token_from_topk(
                    &slot_topk[*draft_len],
                    &job.sampling,
                    &mut job.rng_state,
                    &mut job.cands,
                ))
            } else {
                None
            };
            job.result = SampleResult::Draft(DraftOutcome::AllAccepted {
                accepted_globals,
                bonus_local,
                bonus_logprob: None,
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
            Some((feed_eos, sampled_logprob)),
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
            slot.pending_already_generated = usize::from(slot.return_token_trace);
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

#[allow(clippy::too_many_arguments)]
fn scheduler_loop(
    worker_idx: usize,
    worker_count: usize,
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    max_slots: usize,
    pool: Arc<WorkerPool>,
    cmd_rx: Receiver<SchedCmd>,
    initial_adapter: Option<LoadedAdapter>,
) {
    let vocab = model.config.lm_head_vocab_size;
    let hidden = model.config.hidden_size;
    let k_exp = model.config.num_experts_per_tok;
    if worker_count == 1 && !model.is_vulkan() {
        crate::pool::pin_current_to_core0();
    }
    let mut slots: Vec<Option<Slot>> = (0..max_slots).map(|_| None).collect();
    let mut pp_queue = PrefillQueue::default();
    let mut tg_cursor: usize = 0;
    let mut caches = CachePools::default();
    let mut prefix_cache = PrefixCache::new(PREFIX_CACHE_CAPACITY);
    let mut scratch: MultiSlotScratch = model.new_multi_slot_scratch(DEFAULT_MAX_BATCH_TOKENS);
    let mut out_logits: Vec<f32> = Vec::new();
    let mut out_hidden: Vec<f32> = Vec::new();
    let mut topk_scratch = LmHeadTopkScratch::default();
    let mut topk_rows: Vec<Vec<(u32, f32)>> = Vec::new();
    let mut draft_seen_vecs: Vec<Vec<u32>> = Vec::new();
    let mut active_adapter: Option<LoadedAdapter> = initial_adapter;
    let mut adapter_epoch: u64 = 0;
    let mut pending_cmds: VecDeque<SchedCmd> = VecDeque::new();

    loop {
        // Drain all queued commands without blocking when work is active; block when idle.
        let any_runnable = slots
            .iter()
            .any(|s| s.as_ref().is_some_and(|sl| sl.phase.is_runnable()));
        if !any_runnable && pending_cmds.is_empty() {
            match cmd_rx.recv() {
                Ok(SchedCmd::Shutdown) | Err(_) => break,
                Ok(cmd) => pending_cmds.push_back(cmd),
            }
        }
        loop {
            match cmd_rx.try_recv() {
                Ok(SchedCmd::Shutdown) | Err(TryRecvError::Disconnected) => return,
                Ok(SchedCmd::DropSlot { slot_id }) => {
                    drop_slot(worker_idx, slot_id, &mut slots, &mut pp_queue, &pool, &mut caches);
                }
                Ok(cmd) => pending_cmds.push_back(cmd),
                Err(TryRecvError::Empty) => break,
            }
        }

        // Execute queued commands in strict FIFO order; `ReloadAdapter` waits until all
        // runnable turns drain and acts as a barrier so later commands never overtake it.
        while let Some(front) = pending_cmds.front() {
            if matches!(front, SchedCmd::ReloadAdapter { .. }) {
                let any_runnable_now = slots
                    .iter()
                    .any(|s| s.as_ref().is_some_and(|sl| sl.phase.is_runnable()));
                if any_runnable_now {
                    break;
                }
            }
            let cmd = pending_cmds.pop_front().unwrap();
            match cmd {
                SchedCmd::Shutdown => return,
                SchedCmd::ReloadAdapter { path, reply } => {
                    handle_reload_adapter(
                        worker_idx,
                        path,
                        &model,
                        &mut active_adapter,
                        &mut adapter_epoch,
                        &mut caches,
                        &mut prefix_cache,
                        &pool,
                        reply,
                    );
                }
                other => {
                    if !handle_cmd(
                        worker_idx,
                        other,
                        &model,
                        active_adapter.as_ref(),
                        adapter_epoch,
                        &mut slots,
                        &mut pp_queue,
                        &pool,
                        &mut caches,
                        &mut prefix_cache,
                    ) {
                        return;
                    }
                }
            }
        }

        pp_queue.prune_non_prefill(&slots);

        let runnable_count = slots
            .iter()
            .filter(|s| s.as_ref().is_some_and(|sl| sl.phase.is_runnable()))
            .count();
        if runnable_count == 0 {
            continue;
        }

        // Sarathi-style mixed chunked-prefill + TG batching within DEFAULT_MAX_BATCH_TOKENS:
        // 1) Admit waiting TG slots first using a rotating cursor across 0..max_slots (reserving
        //    MIN_PP_RESERVE tokens when `pp_queue` is non-empty so prefills never starve).
        // 2) Fill remaining token budget from SRPF `pp_queue` (coalescing short PP slots).
        // 3) Place PP items FIRST (longest chunk first) ahead of TG items for `step_gdn_multi` LPT.
        let step_t0 = Instant::now();
        let mut prepared_tg: Vec<(usize, PreparedStep)> = Vec::with_capacity(runnable_count);
        let mut used_tokens = 0usize;

        let tg_budget = if pp_queue.is_empty() {
            DEFAULT_MAX_BATCH_TOKENS
        } else {
            DEFAULT_MAX_BATCH_TOKENS - MIN_PP_RESERVE
        };
        let runnable_tg = slots
            .iter()
            .filter(|s| {
                s.as_ref()
                    .is_some_and(|sl| matches!(sl.phase, SlotPhase::ReadyToDecode { .. }))
            })
            .count();
        // Dynamic-S adaptive multi-order PLD: auto-enable ONLY at interactive concurrency
        // (`runnable_tg <= 2`) with no concurrent PP chunk or backbone-LoRA adapter.
        let allow_adaptive_pld = runnable_tg <= SERVE_ADAPTIVE_PLD_MAX_TG_SLOTS
            && pp_queue.is_empty()
            && !model.is_vulkan()
            && !matches!(active_adapter, Some(LoadedAdapter::LoraV2(_)));
        let mut first_skipped_tg: Option<usize> = None;
        let mut next_tg_cursor = tg_cursor;
        for off in 0..max_slots {
            let slot_id = (tg_cursor + off) % max_slots;
            let Some(slot) = slots[slot_id].as_mut() else {
                continue;
            };
            if !matches!(slot.phase, SlotPhase::ReadyToDecode { .. }) {
                continue;
            }
            let phase = std::mem::replace(&mut slot.phase, SlotPhase::Idle);
            match phase {
                SlotPhase::ReadyToDecode {
                    token: next_id,
                    mut turn,
                } => {
                    if used_tokens + 1 > tg_budget {
                        slot.phase = SlotPhase::ReadyToDecode {
                            token: next_id,
                            turn,
                        };
                        first_skipped_tg.get_or_insert(slot_id);
                        continue;
                    }
                    let remaining = turn.max_new_tokens - turn.generated_ids.len();
                    let max_draft = if allow_adaptive_pld && remaining >= 2 {
                        let cap = if slot.sampling.prompt_lookup_draft > 0 {
                            slot.sampling.prompt_lookup_draft
                        } else {
                            SERVE_ADAPTIVE_PLD_MAX_DRAFT
                        };
                        cap.min(remaining - 1)
                    } else {
                        0
                    };
                    slot.lookup
                        .push_and_draft(next_id, max_draft, &model, &mut slot.draft_buf);
                    let mut draft_q_dists: Vec<Option<Vec<(u32, f32)>>> = Vec::new();
                    if !slot.draft_buf.is_empty()
                        && used_tokens + 1 + slot.draft_buf.len() <= tg_budget
                    {
                        if let Some(mtp_cache) = slot.cache.mtp.as_mut() {
                            mtp_cache.note_deferred_token(slot.cache.pos, next_id);
                        }
                    } else {
                        slot.draft_buf.clear();
                        if allow_adaptive_pld
                            && model.has_mtp()
                            && remaining >= 2
                            && used_tokens + 2 <= tg_budget
                        {
                            let mtp_cap = (remaining - 1)
                                .min(tg_budget - used_tokens - 1)
                                .min(MTP_MAX_DRAFT_TOKENS);
                            draft_mtp_tokens(
                                &model,
                                &mut slot.cache,
                                Some(scratch.inner_mut()),
                                next_id,
                                mtp_cap,
                                &slot.sampling,
                                &turn.seen_local_ids,
                                &mut slot.rng_state,
                                &mut slot.mtp_plan,
                            );
                            if !slot.mtp_plan.is_empty() {
                                slot.draft_buf.extend_from_slice(&slot.mtp_plan.tokens);
                                draft_q_dists = std::mem::take(&mut slot.mtp_plan.q_dists);
                            }
                        }
                    }
                    if !slot.draft_buf.is_empty()
                        && used_tokens + 1 + slot.draft_buf.len() <= tg_budget
                    {
                        let draft_len = slot.draft_buf.len();
                        let need = 1 + draft_len;
                        turn.draft_steps += 1;
                        turn.draft_proposed += draft_len;
                        if slot.spec_stash.is_none() {
                            slot.spec_stash = Some(caches.acquire_spec_stash());
                        }
                        let mut toks = Vec::with_capacity(need);
                        toks.push(next_id);
                        toks.extend_from_slice(&slot.draft_buf);
                        used_tokens += need;
                        prepared_tg.push((
                            slot_id,
                            PreparedStep::DecodeDraft {
                                tokens: toks,
                                draft_len,
                                draft_q_dists,
                                turn,
                            },
                        ));
                    } else {
                        used_tokens += 1;
                        prepared_tg.push((
                            slot_id,
                            PreparedStep::DecodeSingle {
                                token: next_id,
                                turn,
                            },
                        ));
                    }
                    next_tg_cursor = (slot_id + 1) % max_slots;
                }
                SlotPhase::Idle | SlotPhase::Prefill { .. } => {
                    unreachable!("non-TG slot filtered before match")
                }
            }
        }
        tg_cursor = first_skipped_tg.unwrap_or(next_tg_cursor);

        let mut rem_budget = DEFAULT_MAX_BATCH_TOKENS - used_tokens;
        let mut prepared_pp: Vec<(usize, PreparedStep)> = Vec::new();
        let mut scheduled_pp_ids: Vec<usize> = Vec::new();
        let mut finished_pp_ids: Vec<usize> = Vec::new();
        while rem_budget > 0 {
            let Some(pp_sid) = pp_queue.select_next(&slots, &prefix_cache, k_exp, &scheduled_pp_ids)
            else {
                break;
            };
            let slot = slots[pp_sid].as_mut().expect("selected pp_queue slot exists");
            let phase = std::mem::replace(&mut slot.phase, SlotPhase::Idle);
            let SlotPhase::Prefill {
                mut tokens,
                offset,
                hidden_prefix_len,
                lookup_boundaries,
                mut save_boundaries,
                mut turn,
            } = phase
            else {
                unreachable!("selected pp_queue slot validated as Prefill");
            };
            // Re-check PrefixCache lazily before chunk 0 so concurrent cold bursts hit snapshots
            // populated while this request was waiting in `pp_queue`.
            let routing_key = slot.cache.moe_routing().canonical_key(k_exp);
            if offset == 0
                && !lookup_boundaries.is_empty()
                && let Some(snap) =
                    prefix_cache.lookup_longest(&tokens, &lookup_boundaries, routing_key)
            {
                let matched_len = snap.seq_len();
                slot.cache.restore_full_snapshot(snap);
                tokens = tokens[matched_len..].to_vec();
                save_boundaries =
                    shift_save_boundaries(&save_boundaries, matched_len, tokens.len());
                turn.pp_tokens = tokens.len();
            }
            let rem = tokens.len() - offset;
            let (chunk_len, save_snapshot_after) = match save_boundaries.first().copied() {
                Some(b) if b > offset && b < tokens.len() => {
                    let to_b = b - offset;
                    if to_b <= rem_budget {
                        (to_b, true)
                    } else {
                        (rem_budget, false)
                    }
                }
                _ => (rem.min(rem_budget), false),
            };
            let is_final = offset + chunk_len == tokens.len();
            let sub = tokens[offset..offset + chunk_len].to_vec();
            let logits_start = if is_final { chunk_len - 1 } else { chunk_len };
            rem_budget -= chunk_len;
            prepared_pp.push((
                pp_sid,
                PreparedStep::Prefill {
                    tokens: sub,
                    logits_start,
                    is_final,
                    offset: offset + chunk_len,
                    hidden_prefix_len,
                    full_tokens: tokens,
                    save_snapshot_after,
                    save_boundaries,
                    turn,
                },
            ));
            scheduled_pp_ids.push(pp_sid);
            if is_final {
                finished_pp_ids.push(pp_sid);
            } else {
                // Either `rem_budget == 0` or we paused at a `save_boundary` to populate `PrefixCache`.
                break;
            }
        }
        pp_queue.finish_step(&scheduled_pp_ids, &finished_pp_ids);

        prepared_pp.sort_unstable_by_key(|(_, step)| std::cmp::Reverse(step.tokens().len()));
        let mut prepared = prepared_pp;
        prepared.extend(prepared_tg);

        if prepared.is_empty() {
            continue;
        }

        // Stage 2: run ONE batched multi-slot forward pass across prepared step(s).
        // When no adapter is active, no slot needs logprobs, and every output-producing slot uses
        // greedy or `top_k <= 20`, fuse `lm_head` + Stage-3 top-K directly (skipping the `[B, V]`
        // FP32 logits write/read completely!).
        let total_out_rows: usize = prepared.iter().map(|(_, p)| p.out_rows()).sum();
        let use_exact_topk = active_adapter.is_none()
            && total_out_rows > 0
            && model.has_lm_head_topk_index()
            && prepared.iter().all(|(sid, step)| {
                if step.out_rows() == 0 {
                    return true;
                }
                let sl = slots[*sid].as_ref().unwrap();
                !step.turn().include_logprobs && sampling_supports_exact_topk(&sl.sampling).is_some()
            });

        if use_exact_topk {
            out_hidden.resize(total_out_rows * hidden, 0.0);
            let mut slot_refs: Vec<(*mut DecodeCache, Option<*mut SpecVerifyStash>)> =
                Vec::with_capacity(prepared.len());
            for (sid, step) in &prepared {
                let sl = slots[*sid].as_mut().unwrap();
                let cache_ptr: *mut DecodeCache = &mut sl.cache;
                let stash_ptr = matches!(step, PreparedStep::DecodeDraft { .. }).then(|| {
                    sl.spec_stash
                        .as_mut()
                        .expect("DecodeDraft acquired spec_stash")
                        as *mut SpecVerifyStash
                });
                slot_refs.push((cache_ptr, stash_ptr));
            }
            let mut items: Vec<SpecSlotForwardItem<'_>> = prepared
                .iter()
                .zip(slot_refs.iter())
                .map(|((_, step), &(cache_ptr, stash_ptr))| SpecSlotForwardItem {
                    // SAFETY: Every `sid` in `prepared` appears at most once; `cache` and `spec_stash` are distinct fields.
                    cache: unsafe { &mut *cache_ptr },
                    tokens: step.tokens(),
                    logits_start: step.logits_start(),
                    spec_stash: stash_ptr.map(|p| unsafe { &mut *p }),
                })
                .collect();
            model.forward_multi_slot_with_spec_hidden_only_into(
                &mut items,
                &mut scratch,
                &mut out_hidden[..total_out_rows * hidden],
            );

            // Build per-row exact top-K requests (handling incremental `seen_local_ids` across DecodeDraft rows).
            enum SeenSrc {
                Empty,
                PreparedTurn(usize),
                DraftOwned(usize),
            }
            draft_seen_vecs.clear();
            let mut row_specs: Vec<(usize, f32, SeenSrc)> = Vec::with_capacity(total_out_rows);
            for (prep_idx, (sid, step)) in prepared.iter().enumerate() {
                let n_rows = step.out_rows();
                if n_rows == 0 {
                    continue;
                }
                let sl = slots[*sid].as_ref().unwrap();
                let k = sampling_supports_exact_topk(&sl.sampling)
                    .expect("validated exact top-k support");
                let pen = sl.sampling.presence_penalty;
                let use_pen = pen.is_finite() && pen != 0.0;
                match step {
                    PreparedStep::Prefill { .. } | PreparedStep::DecodeSingle { .. } => {
                        let src = if use_pen && !step.turn().seen_local_ids.is_empty() {
                            SeenSrc::PreparedTurn(prep_idx)
                        } else {
                            SeenSrc::Empty
                        };
                        row_specs.push((k, if use_pen { pen } else { 0.0 }, src));
                    }
                    PreparedStep::DecodeDraft {
                        tokens,
                        draft_len,
                        turn,
                        ..
                    } => {
                        if use_pen {
                            let mut running_seen = turn.seen_local_ids.clone();
                            let idx0 = draft_seen_vecs.len();
                            draft_seen_vecs.push(running_seen.clone());
                            row_specs.push((k, pen, SeenSrc::DraftOwned(idx0)));
                            for &d_global in tokens[1..].iter().take(*draft_len) {
                                let d_local = model
                                    .map_global_to_local(d_global)
                                    .expect("draft token filtered to lm_head vocab");
                                mark_seen_local(&mut running_seen, d_local);
                                let idx = draft_seen_vecs.len();
                                draft_seen_vecs.push(running_seen.clone());
                                row_specs.push((k, pen, SeenSrc::DraftOwned(idx)));
                            }
                        } else {
                            for _ in 0..n_rows {
                                row_specs.push((k, 0.0, SeenSrc::Empty));
                            }
                        }
                    }
                }
            }
            let reqs: Vec<LmHeadTopkReq<'_>> = row_specs
                .iter()
                .map(|&(k, pen, ref src)| {
                    let seen_local_ids: &[u32] = match src {
                        SeenSrc::Empty => &[],
                        SeenSrc::PreparedTurn(pi) => prepared[*pi].1.turn().seen_local_ids.as_slice(),
                        SeenSrc::DraftOwned(di) => draft_seen_vecs[*di].as_slice(),
                    };
                    LmHeadTopkReq {
                        k,
                        presence_penalty: pen,
                        seen_local_ids,
                    }
                })
                .collect();
            topk_rows.resize_with(total_out_rows, Vec::new);
            model.lm_head_exact_topk_batch_into(
                &out_hidden[..total_out_rows * hidden],
                &reqs,
                &mut topk_scratch,
                &mut topk_rows[..total_out_rows],
            );
        } else {
            out_logits.resize(total_out_rows * vocab, 0.0);
            match &active_adapter {
                Some(LoadedAdapter::LoraV2(adapter)) => {
                    let mut slot_refs: Vec<*mut DecodeCache> = Vec::with_capacity(prepared.len());
                    for &(sid, _) in &prepared {
                        slot_refs.push(&mut slots[sid].as_mut().unwrap().cache);
                    }
                    let mut items: Vec<SlotForwardItem<'_>> = prepared
                        .iter()
                        .zip(slot_refs.iter())
                        .map(|((_, step), &cache_ptr)| SlotForwardItem {
                            // SAFETY: Every `sid` in `prepared` appears at most once, so `cache_ptr`s are strictly disjoint.
                            cache: unsafe { &mut *cache_ptr },
                            tokens: step.tokens(),
                            logits_start: step.logits_start(),
                        })
                        .collect();
                    forward_multi_slot_with_backbone_lora_into(
                        &model,
                        adapter,
                        &mut items,
                        &mut out_logits,
                    );
                }
                Some(adapter @ LoadedAdapter::LoraV1(_)) => {
                    let mut slot_refs: Vec<(*mut DecodeCache, Option<*mut SpecVerifyStash>)> =
                        Vec::with_capacity(prepared.len());
                    for (sid, step) in &prepared {
                        let sl = slots[*sid].as_mut().unwrap();
                        let cache_ptr: *mut DecodeCache = &mut sl.cache;
                        let stash_ptr = matches!(step, PreparedStep::DecodeDraft { .. }).then(|| {
                            sl.spec_stash
                                .as_mut()
                                .expect("DecodeDraft acquired spec_stash")
                                as *mut SpecVerifyStash
                        });
                        slot_refs.push((cache_ptr, stash_ptr));
                    }
                    let mut items: Vec<SpecSlotForwardItem<'_>> = prepared
                        .iter()
                        .zip(slot_refs.iter())
                        .map(|((_, step), &(cache_ptr, stash_ptr))| SpecSlotForwardItem {
                            // SAFETY: Every `sid` in `prepared` appears at most once; `cache` and `spec_stash` are distinct fields.
                            cache: unsafe { &mut *cache_ptr },
                            tokens: step.tokens(),
                            logits_start: step.logits_start(),
                            spec_stash: stash_ptr.map(|p| unsafe { &mut *p }),
                        })
                        .collect();
                    out_hidden.resize(total_out_rows * hidden, 0.0);
                    model.forward_multi_slot_with_spec_and_hidden_into(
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
                    let mut slot_refs: Vec<(*mut DecodeCache, Option<*mut SpecVerifyStash>)> =
                        Vec::with_capacity(prepared.len());
                    for (sid, step) in &prepared {
                        let sl = slots[*sid].as_mut().unwrap();
                        let cache_ptr: *mut DecodeCache = &mut sl.cache;
                        let stash_ptr = matches!(step, PreparedStep::DecodeDraft { .. }).then(|| {
                            sl.spec_stash
                                .as_mut()
                                .expect("DecodeDraft acquired spec_stash")
                                as *mut SpecVerifyStash
                        });
                        slot_refs.push((cache_ptr, stash_ptr));
                    }
                    let mut items: Vec<SpecSlotForwardItem<'_>> = prepared
                        .iter()
                        .zip(slot_refs.iter())
                        .map(|((_, step), &(cache_ptr, stash_ptr))| SpecSlotForwardItem {
                            // SAFETY: Every `sid` in `prepared` appears at most once; `cache` and `spec_stash` are distinct fields.
                            cache: unsafe { &mut *cache_ptr },
                            tokens: step.tokens(),
                            logits_start: step.logits_start(),
                            spec_stash: stash_ptr.map(|p| unsafe { &mut *p }),
                        })
                        .collect();
                    model.forward_multi_slot_with_spec_into(&mut items, &mut scratch, &mut out_logits);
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
                SlotPhase::ReadyToDecode { turn, .. } => {
                    turn.queue_ms += step_ms;
                    maybe_send_progress(turn, false, 0);
                }
            }
        }

        // Stage 3A: sample from fused exact top-K candidates or full `out_logits`.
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
        if use_exact_topk {
            for job in &mut jobs {
                run_sample_job_from_topk(job, &topk_rows, &model);
            }
        } else {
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
                    save_snapshot_after,
                    mut save_boundaries,
                    mut turn,
                    ..
                } => {
                    turn.pp_ms += step_ms;
                    if save_snapshot_after {
                        let routing_key = slot.cache.moe_routing().canonical_key(k_exp);
                        prefix_cache.insert_from_cache(&slot.cache, routing_key);
                        pool.sync_prefix_keys(worker_idx, prefix_cache.keys_snapshot());
                        if !save_boundaries.is_empty() {
                            save_boundaries.remove(0);
                        }
                    }
                    let visible_done = offset.saturating_sub(hidden_prefix_len);
                    if is_final {
                        turn.tg_ms += sample_ms;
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
                            lookup_boundaries: Vec::new(),
                            save_boundaries,
                            turn,
                        };
                    }
                }
                PreparedStep::DecodeSingle { mut turn, .. } => {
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
                    let SampleResult::Draft(outcome) = job.result else {
                        unreachable!("DecodeDraft always yields Draft outcome");
                    };
                    let stash = slot
                        .spec_stash
                        .take()
                        .expect("DecodeDraft populated spec_stash");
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
                                model.commit_spec_verify(&mut slot.cache, &stash, 0);
                                slot.spec_stash = Some(stash);
                                post_drop_ids.push(slot_id);
                                continue;
                            }
                            slot.spec_stash = Some(stash);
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
                            rejected_logprob,
                        } => {
                            if !emit_accepted(&accepted_globals, &mut turn, &mut slot.lookup) {
                                model.commit_spec_verify(&mut slot.cache, &stash, 0);
                                slot.spec_stash = Some(stash);
                                post_drop_ids.push(slot_id);
                                continue;
                            }
                            // Deferred GDN/PLE/QSA commit: commit ONLY `[next_id, accepted_globals]`
                            // directly in < 1-2 ms without any checkpoint copy or 40-layer replay!
                            let commit_t0 = Instant::now();
                            model.commit_spec_verify(
                                &mut slot.cache,
                                &stash,
                                1 + accepted_globals.len(),
                            );
                            turn.tg_ms += commit_t0.elapsed().as_secs_f64() * 1000.0;
                            slot.spec_stash = Some(stash);
                            maybe_send_progress(&mut turn, false, 0);
                            if !apply_sampled_token(
                                slot,
                                &model,
                                &tokenizer,
                                Some(rejected_local),
                                rejected_logprob,
                                turn,
                                &mut caches,
                            ) {
                                post_drop_ids.push(slot_id);
                            }
                        }
                        DraftOutcome::AllAccepted {
                            accepted_globals,
                            bonus_local,
                            bonus_logprob,
                        } => {
                            if !emit_accepted(&accepted_globals, &mut turn, &mut slot.lookup) {
                                model.commit_spec_verify(&mut slot.cache, &stash, 0);
                                slot.spec_stash = Some(stash);
                                post_drop_ids.push(slot_id);
                                continue;
                            }
                            let commit_t0 = Instant::now();
                            model.commit_spec_verify(&mut slot.cache, &stash, tokens.len());
                            turn.tg_ms += commit_t0.elapsed().as_secs_f64() * 1000.0;
                            slot.spec_stash = Some(stash);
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
            abort_slot_compute(sid, &mut slots, &mut pp_queue, &mut caches);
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

struct EncodedStartTurn {
    effort: ReasoningEffort,
    prompt_ids: Vec<u32>,
    lookup_boundaries: Vec<(usize, u64)>,
    save_boundaries: Vec<usize>,
    sampling: SamplingConfig,
    rng_state: u64,
}

fn encode_start_turn(
    tokenizer: &Qwen4Tokenizer,
    system: String,
    history: Vec<ChatMessage>,
    user: String,
    tools: &[Value],
    effort: &str,
    temperature: Option<f32>,
) -> Result<EncodedStartTurn, InferError> {
    let parsed_effort = ReasoningEffort::parse(effort)?;
    let history_len = history.len();
    let msgs = build_start_turn_messages(system, history, user);
    let encoded =
        tokenizer.encode_chat_with_boundaries(&msgs, tools, true, parsed_effort, true)?;
    if encoded.token_ids.is_empty() {
        return Err(InferError::InvalidConfig("empty encoded prompt".into()));
    }
    let (lookup_boundaries, save_boundaries) = compute_start_turn_boundaries(
        &encoded.token_ids,
        &encoded.message_ends,
        history_len,
    );
    let sampling = SamplingConfig::qwen4_with_temperature(parsed_effort, temperature);
    let rng_state = init_rng(sampling.seed)?;
    Ok(EncodedStartTurn {
        effort: parsed_effort,
        prompt_ids: encoded.token_ids,
        lookup_boundaries,
        save_boundaries,
        sampling,
        rng_state,
    })
}

#[allow(clippy::too_many_arguments)]
fn handle_client<R: Read, W: Write>(
    mut reader: BufReader<R>,
    mut writer: W,
    tokenizer: Arc<Qwen4Tokenizer>,
    max_slots: usize,
    num_experts_per_tok: usize,
    default_moe_routing: MoeRoutingConfig,
    router: Arc<WorkerRouter>,
) {
    let mut acquired_slot: Option<(usize, usize)> = None;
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
                active_experts,
                expert_mass_threshold,
                min_active_experts,
            } => {
                let req_routing = MoeRoutingConfig {
                    active_experts,
                    expert_mass_threshold,
                    min_active_experts,
                };
                let moe_routing = default_moe_routing.resolve_override(req_routing);
                if let Err(err) = moe_routing.validate(num_experts_per_tok) {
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
                let EncodedStartTurn {
                    effort: parsed_effort,
                    prompt_ids,
                    lookup_boundaries,
                    save_boundaries,
                    sampling,
                    rng_state,
                } = match encode_start_turn(
                    &tokenizer,
                    system,
                    history,
                    user,
                    &tools,
                    &effort,
                    temperature,
                ) {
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
                let (worker_idx, slot_id) = *acquired_slot.get_or_insert_with(|| {
                    router.pool.acquire(
                        &lookup_boundaries,
                        prompt_ids.len(),
                        moe_routing.canonical_key(num_experts_per_tok),
                    )
                });
                let (ev_tx, ev_rx) = mpsc::channel();
                if router.worker_txs[worker_idx]
                    .send(SchedCmd::StartTurn {
                        slot_id,
                        prompt_ids,
                        lookup_boundaries,
                        save_boundaries,
                        tools,
                        effort: parsed_effort,
                        max_tokens,
                        sampling,
                        rng_state,
                        return_token_trace,
                        include_logprobs,
                        moe_routing,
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
                active_experts,
                expert_mass_threshold,
                min_active_experts,
            } => {
                let req_routing = MoeRoutingConfig {
                    active_experts,
                    expert_mass_threshold,
                    min_active_experts,
                };
                let moe_routing = default_moe_routing.resolve_override(req_routing);
                if let Err(err) = moe_routing.validate(num_experts_per_tok) {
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
                let score_guard = router.pool.acquire_score_worker();
                let (ev_tx, ev_rx) = mpsc::channel();
                if router.worker_txs[score_guard.worker_idx]
                    .send(SchedCmd::ScoreSequence {
                        token_ids,
                        score_positions,
                        top_k,
                        moe_routing,
                        reply: ev_tx,
                    })
                    .is_err()
                {
                    break;
                }
                if !forward_turn_events(&mut writer, &mut write_buf, ev_rx) {
                    break;
                }
                drop(score_guard);
            }
            ClientRequest::ReloadAdapter { path } => {
                let _reload_guard = router.reload_lock.lock().unwrap_or_else(|e| e.into_inner());
                let mut rxs = Vec::with_capacity(router.worker_txs.len());
                let mut send_failed = false;
                for tx in &router.worker_txs {
                    let (ev_tx, ev_rx) = mpsc::channel();
                    if tx
                        .send(SchedCmd::ReloadAdapter {
                            path: path.clone(),
                            reply: ev_tx,
                        })
                        .is_err()
                    {
                        send_failed = true;
                        break;
                    }
                    rxs.push(ev_rx);
                }
                if send_failed {
                    break;
                }
                let mut first_err: Option<ServerEvent> = None;
                let mut ok_ev: Option<ServerEvent> = None;
                for rx in rxs {
                    let Ok(ev) = rx.recv() else {
                        send_failed = true;
                        continue;
                    };
                    match ev {
                        ServerEvent::Error { .. } if first_err.is_none() => first_err = Some(ev),
                        other => ok_ev = Some(other),
                    }
                }
                if send_failed {
                    break;
                }
                let final_ev = first_err.or(ok_ev).expect("at least one worker reply");
                if write_event(&mut writer, &mut write_buf, &final_ev).is_err() {
                    break;
                }
            }
            ClientRequest::ContinueToolResults { outputs, .. } => {
                let (Some((worker_idx, slot_id)), Some(effort)) = (acquired_slot, session_effort)
                else {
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
                if router.worker_txs[worker_idx]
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
                let (Some((worker_idx, slot_id)), Some(effort)) = (acquired_slot, session_effort)
                else {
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
                if router.worker_txs[worker_idx]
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

    if let Some((worker_idx, slot_id)) = acquired_slot {
        let _ = router.worker_txs[worker_idx].send(SchedCmd::DropSlot { slot_id });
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
    start_server_with_model_and_routing(
        model,
        tokenizer,
        listen_addr,
        max_slots,
        MoeRoutingConfig::default(),
    )
}

/// Start a continuous-batching inference server with a validated default [`MoeRoutingConfig`].
pub fn start_server_with_model_and_routing(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    listen_addr: &str,
    max_slots: usize,
    default_moe_routing: MoeRoutingConfig,
) -> Result<(SocketAddr, JoinHandle<()>, JoinHandle<()>), InferError> {
    start_server_with_model_and_adapter(
        model,
        tokenizer,
        listen_addr,
        max_slots,
        None,
        default_moe_routing,
    )
}

fn validate_and_spawn_workers(
    models: Vec<Arc<Qwen4Model>>,
    tokenizer: &Arc<Qwen4Tokenizer>,
    max_slots: usize,
    initial_adapters: Vec<Option<LoadedAdapter>>,
    default_moe_routing: MoeRoutingConfig,
) -> Result<(Arc<WorkerRouter>, Vec<JoinHandle<()>>), InferError> {
    if models.is_empty() {
        return Err(InferError::InvalidConfig(
            "server requires at least one model replica".into(),
        ));
    }
    if initial_adapters.len() != models.len() {
        return Err(InferError::InvalidConfig(format!(
            "initial_adapters len {} != model replica count {}",
            initial_adapters.len(),
            models.len()
        )));
    }
    let first_cfg = &models[0].config;
    for (idx, m) in models.iter().enumerate() {
        validate_serve_eos_vocab(m)?;
        if idx > 0 {
            let c = &m.config;
            if c.vocab_size != first_cfg.vocab_size
                || c.lm_head_vocab_size != first_cfg.lm_head_vocab_size
                || c.hidden_size != first_cfg.hidden_size
                || c.num_experts_per_tok != first_cfg.num_experts_per_tok
            {
                return Err(InferError::InvalidConfig(format!(
                    "worker {idx} model config does not match worker 0"
                )));
            }
        }
    }
    default_moe_routing.validate(first_cfg.num_experts_per_tok)?;
    let worker_caps = split_worker_slots(max_slots, models.len())?;
    let worker_count = models.len();
    let pool = Arc::new(WorkerPool::new(&worker_caps));
    let mut worker_txs = Vec::with_capacity(worker_count);
    let mut sched_handles = Vec::with_capacity(worker_count);

    for (worker_idx, (model, initial_adapter)) in
        models.into_iter().zip(initial_adapters).enumerate()
    {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let sched_pool = Arc::clone(&pool);
        let sched_tok = Arc::clone(tokenizer);
        let cap = worker_caps[worker_idx];
        let handle = thread::spawn(move || {
            scheduler_loop(
                worker_idx,
                worker_count,
                model,
                sched_tok,
                cap,
                sched_pool,
                cmd_rx,
                initial_adapter,
            );
        });
        worker_txs.push(cmd_tx);
        sched_handles.push(handle);
    }

    let router = Arc::new(WorkerRouter {
        pool,
        worker_txs,
        reload_lock: Mutex::new(()),
    });
    Ok((router, sched_handles))
}

/// Bound address, listener thread, and per-worker scheduler threads for a multi-worker server.
pub type MultiWorkerServerHandles<A> = (A, JoinHandle<()>, Vec<JoinHandle<()>>);

/// Start a multi-worker continuous-batching inference server using one replica per worker.
pub fn start_server_with_models_and_routing(
    models: Vec<Arc<Qwen4Model>>,
    tokenizer: Arc<Qwen4Tokenizer>,
    listen_addr: &str,
    max_slots: usize,
    default_moe_routing: MoeRoutingConfig,
) -> Result<MultiWorkerServerHandles<SocketAddr>, InferError> {
    let adapters = (0..models.len()).map(|_| None).collect();
    start_server_with_models_and_adapters(
        models,
        tokenizer,
        listen_addr,
        max_slots,
        adapters,
        default_moe_routing,
    )
}

fn start_server_with_model_and_adapter(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    listen_addr: &str,
    max_slots: usize,
    initial_adapter: Option<LoadedAdapter>,
    default_moe_routing: MoeRoutingConfig,
) -> Result<(SocketAddr, JoinHandle<()>, JoinHandle<()>), InferError> {
    let (addr, accept, mut scheds) = start_server_with_models_and_adapters(
        vec![model],
        tokenizer,
        listen_addr,
        max_slots,
        vec![initial_adapter],
        default_moe_routing,
    )?;
    Ok((addr, accept, scheds.remove(0)))
}

fn start_server_with_models_and_adapters(
    models: Vec<Arc<Qwen4Model>>,
    tokenizer: Arc<Qwen4Tokenizer>,
    listen_addr: &str,
    max_slots: usize,
    initial_adapters: Vec<Option<LoadedAdapter>>,
    default_moe_routing: MoeRoutingConfig,
) -> Result<MultiWorkerServerHandles<SocketAddr>, InferError> {
    let num_experts_per_tok = models
        .first()
        .ok_or_else(|| InferError::InvalidConfig("server requires at least one model replica".into()))?
        .config
        .num_experts_per_tok;
    let listener = TcpListener::bind(listen_addr).map_err(|err| {
        InferError::InvalidConfig(format!("failed to bind {listen_addr}: {err}"))
    })?;
    let bound_addr = listener.local_addr()?;
    let (router, sched_handles) = validate_and_spawn_workers(
        models,
        &tokenizer,
        max_slots,
        initial_adapters,
        default_moe_routing,
    )?;

    let accept_handle = thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else {
                continue;
            };
            let router_c = Arc::clone(&router);
            let tok_c = Arc::clone(&tokenizer);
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
                    num_experts_per_tok,
                    default_moe_routing,
                    router_c,
                );
            });
        }
        for tx in &router.worker_txs {
            let _ = tx.send(SchedCmd::Shutdown);
        }
    });

    Ok((bound_addr, accept_handle, sched_handles))
}

/// Start a continuous-batching inference server bound to a Unix domain socket.
#[cfg(unix)]
pub fn start_server_with_model_on_unix(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    socket_path: &Path,
    max_slots: usize,
) -> Result<(PathBuf, JoinHandle<()>, JoinHandle<()>), InferError> {
    start_server_with_model_on_unix_and_routing(
        model,
        tokenizer,
        socket_path,
        max_slots,
        MoeRoutingConfig::default(),
    )
}

/// Start a Unix-socket continuous-batching inference server with a validated default
/// [`MoeRoutingConfig`].
#[cfg(unix)]
pub fn start_server_with_model_on_unix_and_routing(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    socket_path: &Path,
    max_slots: usize,
    default_moe_routing: MoeRoutingConfig,
) -> Result<(PathBuf, JoinHandle<()>, JoinHandle<()>), InferError> {
    start_server_with_model_on_unix_and_adapter(
        model,
        tokenizer,
        socket_path,
        max_slots,
        None,
        default_moe_routing,
    )
}

#[cfg(unix)]
fn start_server_with_models_on_unix_and_adapters(
    models: Vec<Arc<Qwen4Model>>,
    tokenizer: Arc<Qwen4Tokenizer>,
    socket_path: &Path,
    max_slots: usize,
    initial_adapters: Vec<Option<LoadedAdapter>>,
    default_moe_routing: MoeRoutingConfig,
) -> Result<MultiWorkerServerHandles<PathBuf>, InferError> {
    use std::os::unix::net::UnixListener;

    let num_experts_per_tok = models
        .first()
        .ok_or_else(|| InferError::InvalidConfig("server requires at least one model replica".into()))?
        .config
        .num_experts_per_tok;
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
    let (router, sched_handles) = validate_and_spawn_workers(
        models,
        &tokenizer,
        max_slots,
        initial_adapters,
        default_moe_routing,
    )?;

    let accept_handle = thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else {
                continue;
            };
            let router_c = Arc::clone(&router);
            let tok_c = Arc::clone(&tokenizer);
            thread::spawn(move || {
                let Ok(read_stream) = stream.try_clone() else {
                    return;
                };
                handle_client(
                    BufReader::new(read_stream),
                    stream,
                    tok_c,
                    max_slots,
                    num_experts_per_tok,
                    default_moe_routing,
                    router_c,
                );
            });
        }
        for tx in &router.worker_txs {
            let _ = tx.send(SchedCmd::Shutdown);
        }
    });

    Ok((bound_path, accept_handle, sched_handles))
}

#[cfg(unix)]
#[allow(dead_code)]
fn start_server_with_model_on_unix_and_adapter(
    model: Arc<Qwen4Model>,
    tokenizer: Arc<Qwen4Tokenizer>,
    socket_path: &Path,
    max_slots: usize,
    initial_adapter: Option<LoadedAdapter>,
    default_moe_routing: MoeRoutingConfig,
) -> Result<(PathBuf, JoinHandle<()>, JoinHandle<()>), InferError> {
    let (path, accept, mut scheds) = start_server_with_models_on_unix_and_adapters(
        vec![model],
        tokenizer,
        socket_path,
        max_slots,
        vec![initial_adapter],
        default_moe_routing,
    )?;
    Ok((path, accept, scheds.remove(0)))
}

/// Load Qwen4 from `model_dir`, bind `listen_addr` (`HOST:PORT` or `unix:PATH`), print `READY listen=<addr> max_slots=<n>` on stdout, and serve forever.
pub fn run_server(model_dir: &Path, listen_addr: &str, max_slots: usize) -> Result<(), InferError> {
    run_server_with_options(
        model_dir,
        listen_addr,
        max_slots,
        None,
        MoeRoutingConfig::default(),
    )
}

/// Load Qwen4 from `model_dir`, optionally validate and preload `initial_adapter` (`DRSKLR01` or
/// `DRSKLR02`) before printing `READY`, bind `listen_addr`, and serve forever.
pub fn run_server_with_adapter(
    model_dir: &Path,
    listen_addr: &str,
    max_slots: usize,
    initial_adapter: Option<&Path>,
) -> Result<(), InferError> {
    run_server_with_options(
        model_dir,
        listen_addr,
        max_slots,
        initial_adapter,
        MoeRoutingConfig::default(),
    )
}

/// Load Qwen4 from `model_dir`, validate `initial_adapter` and `default_moe_routing` before
/// binding or printing `READY`, and serve forever.
pub fn run_server_with_options(
    model_dir: &Path,
    listen_addr: &str,
    max_slots: usize,
    initial_adapter: Option<&Path>,
    default_moe_routing: MoeRoutingConfig,
) -> Result<(), InferError> {
    run_server_with_backend(
        model_dir,
        listen_addr,
        max_slots,
        initial_adapter,
        default_moe_routing,
        &InferenceBackend::Cpu,
    )
}

/// Load Qwen4 from `model_dir` on `backend`, validate `initial_adapter` and `default_moe_routing`
/// before binding or printing `READY`, and serve forever.
pub fn run_server_with_backend(
    model_dir: &Path,
    listen_addr: &str,
    max_slots: usize,
    initial_adapter: Option<&Path>,
    default_moe_routing: MoeRoutingConfig,
    backend: &InferenceBackend,
) -> Result<(), InferError> {
    let load_start = Instant::now();
    let tokenizer = Arc::new(Qwen4Tokenizer::load(model_dir)?);
    let models = Qwen4Model::load_replicas_with_backend(model_dir, backend)?;
    let num_workers = models.len();
    let first_model = &models[0];
    default_moe_routing.validate(first_model.config.num_experts_per_tok)?;
    let mut loaded_adapters = Vec::with_capacity(num_workers);
    for (idx, m) in models.iter().enumerate() {
        let ad = match initial_adapter {
            Some(path) => {
                let adapter = LoadedAdapter::load(path, m)?;
                if m.is_vulkan() && matches!(adapter, LoadedAdapter::LoraV2(_)) {
                    return Err(InferError::InvalidConfig(
                        "backbone LoRA (DRSKLR02) is not supported on the Vulkan backend".into(),
                    ));
                }
                if idx == 0 {
                    eprintln!(
                        "[droska-infer] loaded {} adapter from {}",
                        adapter.format_name(),
                        path.display()
                    );
                }
                Some(adapter)
            }
            None => None,
        };
        loaded_adapters.push(ad);
    }
    let load_s = load_start.elapsed().as_secs_f64();
    let p = first_model.dispatch_profile();
    let gdn_mib = p.gdn_state_bytes_per_slot as f64 / (1024.0 * 1024.0);
    let routing_note = if default_moe_routing.is_default() {
        String::new()
    } else {
        format!(
            ", moe_routing={{active={:?}, mass={:?}, min={:?}}}",
            default_moe_routing.active_experts,
            default_moe_routing.expert_mass_threshold,
            default_moe_routing.min_active_experts
        )
    };
    eprintln!(
        "[droska-infer] loaded model from {} in {load_s:.2}s (workers={num_workers}, max_slots={max_slots}, gdn={} [{gdn_mib:.1} MiB/slot], qsa={}, experts={}..{} avg {:.1}, vcache_s={}/{}, mtp={}, sat_s~{}{routing_note})",
        model_dir.display(),
        p.active_gdn_layers,
        p.active_qsa_layers,
        p.min_num_experts,
        p.max_num_experts,
        p.avg_num_experts,
        p.vcache_ccd0_max_slots,
        p.vcache_split_max_slots,
        first_model.has_mtp(),
        p.recommended_batch_slots
    );

    let (ready_listen, accept_handle, sched_handles) = if let Some(sock_str) =
        listen_addr.strip_prefix("unix:")
    {
        #[cfg(unix)]
        {
            let (bound_path, accept_handle, sched_handles) =
                start_server_with_models_on_unix_and_adapters(
                    models,
                    tokenizer,
                    Path::new(sock_str),
                    max_slots,
                    loaded_adapters,
                    default_moe_routing,
                )?;
            (
                format!("unix:{}", bound_path.display()),
                accept_handle,
                sched_handles,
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
        let (bound_addr, accept_handle, sched_handles) = start_server_with_models_and_adapters(
            models,
            tokenizer,
            listen_addr,
            max_slots,
            loaded_adapters,
            default_moe_routing,
        )?;
        (bound_addr.to_string(), accept_handle, sched_handles)
    };
    println!("READY listen={ready_listen} max_slots={max_slots}");
    let _ = std::io::stdout().flush();

    let _ = accept_handle.join();
    for h in sched_handles {
        let _ = h.join();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ToolCall;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use std::fs;

    fn load_serve_test_tokenizer(label: &str) -> (crate::test_tmp::TestTempDir, Qwen4Tokenizer) {
        let dir = crate::test_tmp::TestTempDir::new(&format!("droska_serve_test_{label}"));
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
        let (_dir, tok) = load_serve_test_tokenizer("multiturn");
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
    }

    #[test]
    fn rollback_close_and_continue_user_matches_clean_empty_assistant_turn() {
        let (_dir, tok) = load_serve_test_tokenizer("rollback");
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
        let (_dir, tok) = load_serve_test_tokenizer("finish_turn");
        let think_c = tok.special_token_id("</think>").unwrap();
        let endoftext = tok.special_token_id("<|endoftext|>").unwrap();

        let im_end = tok.special_token_id("<|im_end|>").unwrap();
        let make_turn = |gen_ids: Vec<u32>, trace: bool, lps: bool| -> (ActiveTurn, Receiver<ServerEvent>) {
            let (tx, rx) = mpsc::channel();
            let gen_lps = if lps {
                vec![-0.25_f32; gen_ids.len()]
            } else {
                Vec::new()
            };
            (
                ActiveTurn {
                    reply: tx,
                    max_new_tokens: 16,
                    return_token_trace: trace,
                    include_logprobs: lps,
                    prompt_ids: if trace { vec![1, 2, 3] } else { Vec::new() },
                    generated_ids: gen_ids,
                    generated_logprobs: gen_lps,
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

        // 1. AbortedLoop -> Some(AbortedLoop), preserves prompt for rollback and emits token_trace.
        let (t1, rx1) = make_turn(vec![b'a' as u32], true, true);
        let (k1, rb1) = finish_turn(&tok, &[], ReasoningEffort::High, None, true, t1);
        assert_eq!(k1, Some(TurnErrorKind::AbortedLoop));
        assert_eq!(rb1, vec![1, 2, 3]);
        match rx1.recv().unwrap() {
            ServerEvent::TurnError {
                kind: TurnErrorKind::AbortedLoop,
                token_trace,
                ..
            } => assert_eq!(
                token_trace,
                Some(TurnTokenTrace {
                    prompt_ids: vec![1, 2, 3],
                    generated_ids: vec![b'a' as u32],
                    generated_logprobs: vec![-0.25],
                })
            ),
            other => panic!("expected AbortedLoop TurnError, got {other:?}"),
        }

        // 2. Malformed (missing </think>) -> Some(Malformed), preserves prompt for rollback and emits token_trace.
        let (t2, rx2) = make_turn(vec![b'x' as u32], true, true);
        let (k2, rb2) = finish_turn(
            &tok,
            &[],
            ReasoningEffort::High,
            Some((im_end, Some(-0.75))),
            false,
            t2,
        );
        assert_eq!(k2, Some(TurnErrorKind::Malformed));
        assert_eq!(rb2, vec![1, 2, 3]);
        match rx2.recv().unwrap() {
            ServerEvent::TurnError {
                kind: TurnErrorKind::Malformed,
                token_trace,
                ..
            } => assert_eq!(
                token_trace,
                Some(TurnTokenTrace {
                    prompt_ids: vec![1, 2, 3],
                    generated_ids: vec![b'x' as u32],
                    generated_logprobs: vec![-0.25],
                })
            ),
            other => panic!("expected Malformed TurnError, got {other:?}"),
        }

        // 3. MaxTokens -> Some(MaxTokens) (must NOT trigger rollback), emits token_trace.
        let (t3, rx3) = make_turn(vec![b'x' as u32], true, true);
        let (k3, rb3) = finish_turn(&tok, &[], ReasoningEffort::High, None, false, t3);
        assert_eq!(k3, Some(TurnErrorKind::MaxTokens));
        assert!(rb3.is_empty());
        match rx3.recv().unwrap() {
            ServerEvent::TurnError {
                kind: TurnErrorKind::MaxTokens,
                token_trace,
                ..
            } => assert_eq!(
                token_trace,
                Some(TurnTokenTrace {
                    prompt_ids: vec![1, 2, 3],
                    generated_ids: vec![b'x' as u32],
                    generated_logprobs: vec![-0.25],
                })
            ),
            other => panic!("expected MaxTokens TurnError, got {other:?}"),
        }

        // 4. Clean Done with <|endoftext|> stop token -> None and tg_tokens includes stop token (no trace).
        let mut ok_ids = tok.tokenize_segment("thought", false).unwrap();
        ok_ids.push(think_c);
        ok_ids.extend(tok.tokenize_segment("answer", false).unwrap());
        let expected_tg = ok_ids.len() + 1;
        let (t4, rx4) = make_turn(ok_ids.clone(), false, false);
        assert_eq!(
            finish_turn(
                &tok,
                &[],
                ReasoningEffort::High,
                Some((im_end, None)),
                false,
                t4,
            )
            .0,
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

        // 5. Clean Done with return_token_trace + include_logprobs appends feed_eos (im_end) + EOS logprob
        //    while parsing XML on the pre-EOS slice.
        let (t5, rx5) = make_turn(ok_ids.clone(), true, true);
        assert_eq!(
            finish_turn(
                &tok,
                &[],
                ReasoningEffort::High,
                Some((im_end, Some(-0.125))),
                false,
                t5,
            )
            .0,
            None
        );
        match rx5.recv().unwrap() {
            ServerEvent::Done {
                parsed,
                stats,
                token_trace,
            } => {
                assert_eq!(parsed.reasoning_content.as_deref(), Some("thought"));
                assert_eq!(parsed.content.as_deref(), Some("answer"));
                assert_eq!(stats.tg_tokens, expected_tg);
                let tr = token_trace.expect("trace present");
                assert_eq!(tr.generated_ids.len(), ok_ids.len() + 1);
                assert_eq!(*tr.generated_ids.last().unwrap(), im_end);
                assert_eq!(tr.generated_logprobs.len(), ok_ids.len() + 1);
                assert_eq!(*tr.generated_logprobs.last().unwrap(), -0.125);
            }
            other => panic!("expected Done, got {other:?}"),
        }

        let _ = endoftext;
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

        for _ in 0..(MAX_POOLED_SPEC_STASHES + 3) {
            pools.release_spec_stash(SpecVerifyStash::default());
        }
        assert_eq!(pools.free_spec_stashes.len(), MAX_POOLED_SPEC_STASHES);
        let _ = pools.acquire_spec_stash();
        assert_eq!(pools.free_spec_stashes.len(), MAX_POOLED_SPEC_STASHES - 1);
    }

    #[test]
    fn scheduler_fifo_preserves_reload_score_reload_order_and_rejects_stale_epoch() {
        use crate::lora::LoraConfig;
        use crate::ops::f32_to_bf16;
        use std::collections::BTreeMap;

        let (dir, tok) = load_serve_test_tokenizer("fifo_epoch");
        let vocab = 264usize;
        let hidden = 8usize;
        let hc_count = 2usize;
        let hc_hidden = hc_count * hidden;
        let hc_lowrank = 4usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let hd = 8usize;
        let i_nq = 2usize;
        let i_kv = 1usize;
        let i_hd = 4usize;
        let n_exp = 2usize;
        let i_moe = 4usize;
        let i_sh = 4usize;
        let kept_ids: [i64; 4] = [257, 260, 261, 10]; // unsorted kept_ids also tests global-ID tie break
        let cfg = serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "vocab_size": vocab,
                "lm_head_vocab_size": kept_ids.len(),
                "hidden_size": hidden,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "rms_norm_eps": 1e-6,
                "hc_count": hc_count,
                "hc_lowrank": hc_lowrank,
                "ple_layer_ids": [],
                "ple_embed_dim": 8,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "split_ngram_parts": 1,
                "eos_token_id": 258,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "output_gate_type": "sigmoid",
                "num_attention_heads": n_q,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "partial_rotary_factor": 0.5,
                "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
                "indexer_n_heads": i_nq,
                "indexer_kv_heads": i_kv,
                "indexer_head_dim": i_hd,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": n_exp,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": i_moe,
                "shared_expert_intermediate_size": i_sh,
            }
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        fs::write(
            dir.join("generation_config.json"),
            serde_json::json!({ "eos_token_id": [258, 256] }).to_string(),
        )
        .unwrap();

        let mut tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut kept_bytes = Vec::new();
        for id in kept_ids {
            kept_bytes.extend_from_slice(&id.to_le_bytes());
        }
        tensors.insert("lm_head.kept_ids".to_owned(), ("I64", vec![kept_ids.len()], kept_bytes));
        let mut seed = 100u64;
        let mut add_bf16 = |name: String, shape: Vec<usize>| {
            let numel: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(numel * 2);
            for _ in 0..numel {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let f = (((seed >> 48) as f32) / 65535.0 - 0.5) * 0.2;
                bytes.extend_from_slice(&f32_to_bf16(f).to_le_bytes());
            }
            tensors.insert(name, ("BF16", shape, bytes));
        };
        add_bf16("model.language_model.embed_tokens.weight".to_owned(), vec![vocab, hidden]);
        add_bf16("lm_head.weight".to_owned(), vec![kept_ids.len(), hidden]);
        add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight".to_owned(), vec![hc_hidden]);
        add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".to_owned(), vec![hc_lowrank, hc_hidden]);
        add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".to_owned(), vec![hc_hidden, hc_lowrank]);
        let lp = "model.language_model.layers.0";
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            add_bf16(format!("{lp}.{hc}.hc_norm.weight"), vec![hc_hidden]);
            add_bf16(format!("{lp}.{hc}.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden]);
            add_bf16(format!("{lp}.{hc}.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank]);
            add_bf16(format!("{lp}.{hc}.block_inject_weight.weight"), vec![hc_count, hc_hidden]);
        }
        add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![n_q * hd * 2, hidden]);
        add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![n_kv * hd, hidden]);
        add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![n_kv * hd, hidden]);
        add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![hidden, n_q * hd]);
        add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![hd]);
        add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![hd]);
        add_bf16(format!("{lp}.self_attn.indexer.index_qk_proj.weight"), vec![(i_nq + i_kv) * i_hd, hidden]);
        add_bf16(format!("{lp}.self_attn.indexer.q_layernorm.weight"), vec![i_hd]);
        add_bf16(format!("{lp}.self_attn.indexer.k_layernorm.weight"), vec![i_hd]);
        add_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden]);
        add_bf16(format!("{lp}.mlp.experts.gate_up_proj"), vec![n_exp, 2 * i_moe, hidden]);
        add_bf16(format!("{lp}.mlp.experts.down_proj"), vec![n_exp, hidden, i_moe]);
        add_bf16(format!("{lp}.mlp.shared_expert.gate_proj.weight"), vec![i_sh, hidden]);
        add_bf16(format!("{lp}.mlp.shared_expert.up_proj.weight"), vec![i_sh, hidden]);
        add_bf16(format!("{lp}.mlp.shared_expert.down_proj.weight"), vec![hidden, i_sh]);
        add_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden]);

        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut blobs = Vec::new();
        for (name, (dtype, shape, data)) in tensors {
            let end = offset + data.len();
            header.insert(
                name,
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
            );
            offset = end;
            blobs.extend_from_slice(&data);
        }
        let mut hdr = serde_json::to_vec(&header).unwrap();
        while !hdr.len().is_multiple_of(8) {
            hdr.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr.len() + blobs.len());
        file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr);
        file_bytes.extend_from_slice(&blobs);
        fs::write(dir.join("model.safetensors"), file_bytes).unwrap();

        let model = Arc::new(Qwen4Model::load(&dir).unwrap());
        let mut cands = Vec::new();
        // Verify deterministic tie-breaking by ascending global ID and exact log_tail_z in f64.
        let tied_logits = [1.0_f32, 1.0, 0.0, 1.0];
        let (_lp, log_z, log_tail_z, top_ids, top_vals) =
            score_logits_row(&tied_logits, 0, 2, &model, &mut cands).unwrap();
        // Local indices 0,1,3 tie at 1.0 -> global IDs are 257, 260, 10 -> ascending global: 10, 257!
        assert_eq!(top_ids, vec![10, 257]);
        assert_eq!(top_vals, vec![1.0, 1.0]);
        let expected_z = (3.0 * 1.0_f64.exp() + 1.0_f64).ln();
        let expected_tail_z = (1.0_f64.exp() + 1.0_f64).ln();
        assert!((log_z - expected_z).abs() < 1e-12);
        assert!((log_tail_z.unwrap() - expected_tail_z).abs() < 1e-12);
        assert_eq!(score_logits_row(&tied_logits, 0, 4, &model, &mut cands).unwrap().2, None);
        assert_eq!(score_logits_row(&tied_logits, 0, 0, &model, &mut cands).unwrap().2, None);

        // Save two distinct DRSKLR01 adapters (A and B).
        let mut a = Qwen4LoraAdapter::new(&model, LoraConfig { rank: 2, alpha: 4.0, seed: 1 });
        for (i, b) in a.lm_head.b.iter_mut().enumerate() {
            *b = (i as f32 + 1.0) * 0.5;
        }
        let a_path = dir.join("a.lora");
        a.save_to_file(&a_path).unwrap();

        let mut b = Qwen4LoraAdapter::new(&model, LoraConfig { rank: 2, alpha: 4.0, seed: 2 });
        for (i, bv) in b.lm_head.b.iter_mut().enumerate() {
            *bv = -((i as f32 + 1.0) * 0.8);
        }
        let b_path = dir.join("b.lora");
        b.save_to_file(&b_path).unwrap();

        let seq = vec![10u32, 257, 260];
        let mut ref_cache = model.new_cache();
        let mut ref_h = vec![0.0_f32; hidden];
        model.forward_hidden_at_positions_into(&mut ref_cache, &seq[..1], &[0], &mut ref_h);
        let mut ref_logits_a = vec![0.0_f32; kept_ids.len()];
        model.logits_into(&ref_h, &mut ref_logits_a);
        let _ = a.lm_head.forward_add(&ref_h, &mut ref_logits_a);
        let target_local = model.map_global_to_local(257).unwrap() as usize;
        let expected_a = score_logits_row(&ref_logits_a, target_local, 2, &model, &mut cands).unwrap();

        // Enqueue [StartTurn(slot 0), Reload(A), ScoreSequence, Reload(B)] into cmd_tx BEFORE
        // starting scheduler_loop so all 4 commands land in the FIFO queue together.
        let pool = Arc::new(WorkerPool::single(1));
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (_, sid) = pool.acquire(&[], 2, (0, 0, None));
        let (st_tx, st_rx) = mpsc::channel();
        cmd_tx
            .send(SchedCmd::StartTurn {
                slot_id: sid,
                prompt_ids: vec![10, 257],
                lookup_boundaries: Vec::new(),
                save_boundaries: Vec::new(),
                tools: Vec::new(),
                effort: ReasoningEffort::Off,
                max_tokens: 1,
                sampling: SamplingConfig::qwen4_with_temperature(ReasoningEffort::Off, Some(0.0)),
                rng_state: 1,
                return_token_trace: false,
                include_logprobs: false,
                moe_routing: MoeRoutingConfig::default(),
                enqueued_at: Instant::now(),
                reply: st_tx,
            })
            .unwrap();
        let (r1_tx, r1_rx) = mpsc::channel();
        cmd_tx
            .send(SchedCmd::ReloadAdapter {
                path: Some(a_path.to_str().unwrap().to_owned()),
                reply: r1_tx,
            })
            .unwrap();
        let (sc_tx, sc_rx) = mpsc::channel();
        cmd_tx
            .send(SchedCmd::ScoreSequence {
                token_ids: seq.clone(),
                score_positions: vec![0],
                top_k: 2,
                moe_routing: MoeRoutingConfig::default(),
                reply: sc_tx,
            })
            .unwrap();
        let (r2_tx, r2_rx) = mpsc::channel();
        cmd_tx
            .send(SchedCmd::ReloadAdapter {
                path: Some(b_path.to_str().unwrap().to_owned()),
                reply: r2_tx,
            })
            .unwrap();

        let sched = thread::spawn({
            let m = Arc::clone(&model);
            let t = Arc::new(tok);
            let p = Arc::clone(&pool);
            move || scheduler_loop(0, 1, m, t, 1, p, cmd_rx, None)
        });

        // Drain StartTurn events until terminal.
        loop {
            if is_terminal_event(&st_rx.recv().unwrap()) {
                break;
            }
        }
        assert!(matches!(r1_rx.recv().unwrap(), ServerEvent::AdapterReloaded { .. }));
        match sc_rx.recv().unwrap() {
            ServerEvent::SequenceScores { scores, .. } => {
                assert_eq!(scores.len(), 1);
                assert!((scores[0].log_z - expected_a.1).abs() < 1e-12);
                assert!((scores[0].log_tail_z.unwrap() - expected_a.2.unwrap()).abs() < 1e-12);
                assert_eq!(scores[0].top_k_ids, expected_a.3);
            }
            other => panic!("expected SequenceScores under adapter A, got {other:?}"),
        }
        assert!(matches!(r2_rx.recv().unwrap(), ServerEvent::AdapterReloaded { .. }));

        // ContinueTurn on slot 0 (epoch 0) after reloads (epoch 2) must be rejected.
        let (ct_tx, ct_rx) = mpsc::channel();
        cmd_tx
            .send(SchedCmd::ContinueTurn {
                slot_id: sid,
                suffix: vec![10],
                enqueued_at: Instant::now(),
                reply: ct_tx,
            })
            .unwrap();
        match ct_rx.recv().unwrap() {
            ServerEvent::Error { message } => {
                assert!(message.contains("adapter reloaded"), "unexpected error: {message}");
            }
            other => panic!("expected stale-epoch Error, got {other:?}"),
        }
        cmd_tx.send(SchedCmd::Shutdown).unwrap();
        sched.join().unwrap();
    }

    #[test]
    fn prefix_cache_lru_longest_match_and_hash_collision_safety() {
        let mut cache = PrefixCache::new(2);
        let default_key = MoeRoutingConfig::default().canonical_key(4);
        let full_k_key = MoeRoutingConfig {
            active_experts: Some(4),
            ..MoeRoutingConfig::default()
        }
        .canonical_key(4);
        let reduced_key = MoeRoutingConfig {
            active_experts: Some(2),
            ..MoeRoutingConfig::default()
        }
        .canonical_key(4);
        assert_eq!(default_key, full_k_key);
        assert_ne!(default_key, reduced_key);

        let make_entry = |tokens: Vec<u32>, hash: u64, tick: u64, routing_key: (usize, usize, Option<u32>)| {
            PrefixCacheEntry {
                hash,
                routing_key,
                last_used: tick,
                snapshot: PrefixSnapshot::from_fed_tokens_for_test(tokens),
            }
        };

        // Insert two prefixes sharing a root: [1, 2, 3] and [1, 2, 3, 4, 5].
        let p_short = vec![1u32, 2, 3];
        let p_long = vec![1u32, 2, 3, 4, 5];
        let h_short = hash_tokens(&p_short);
        let h_long = hash_tokens(&p_long);
        cache.entries.push(make_entry(p_short.clone(), h_short, 1, default_key));
        cache.entries.push(make_entry(p_long.clone(), h_long, 2, default_key));
        cache.clock = 2;

        // Longest boundary match wins over shorter boundary.
        let full = vec![1u32, 2, 3, 4, 5, 6, 7];
        let bounds = vec![(3, h_short), (5, h_long)];
        let hit = cache
            .lookup_longest(&full, &bounds, full_k_key)
            .expect("must hit longest with equivalent canonical routing key");
        assert_eq!(hit.seq_len(), 5);
        assert_eq!(hit.fed_tokens(), p_long.as_slice());

        // Distinct MoE active-expert routing config must NEVER reuse another policy's snapshot.
        assert!(
            cache.lookup_longest(&full, &bounds, reduced_key).is_none(),
            "reduced active_experts must not hit default routing prefix snapshot"
        );
        assert_eq!(cache.peek_matched_len(&full, &bounds, reduced_key), 0);

        // Forced hash collision: same hash & length as p_short, different token IDs -> MUST MISS!
        let colliding = vec![9u32, 8, 7, 6];
        let forged_bounds = vec![(3, h_short)];
        assert!(
            cache.lookup_longest(&colliding, &forged_bounds, default_key).is_none(),
            "hash collision with distinct tokens must never return a false hit"
        );

        // Touch p_short so p_long becomes LRU, then verify min last_used identifies p_long.
        let hit_short = cache
            .lookup_longest(&[1, 2, 3, 99], &[(3, h_short)], default_key)
            .expect("must hit short");
        assert_eq!(hit_short.seq_len(), 3);
        let lru_idx = cache
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(cache.entries[lru_idx].snapshot.seq_len(), 5);

        // Verify start-turn boundary computation and boundary shifting.
        let (_dir, tok) = load_serve_test_tokenizer("prefix_bounds");
        let msgs = build_start_turn_messages(
            "system prompt".to_owned(),
            vec![
                ChatMessage::user("u1"),
                ChatMessage::assistant(Some("a1".to_owned()), None, Vec::new()),
            ],
            "u2".to_owned(),
        );
        let encoded = tok
            .encode_chat_with_boundaries(&msgs, &[], true, ReasoningEffort::Off, true)
            .unwrap();
        let (lookup_b, save_b) =
            compute_start_turn_boundaries(&encoded.token_ids, &encoded.message_ends, 2);
        assert_eq!(lookup_b.len(), 3);
        assert_eq!(lookup_b[0].0, encoded.message_ends[0]);
        assert_eq!(lookup_b[2].0, encoded.message_ends[2]);
        assert_eq!(save_b, vec![encoded.message_ends[0], encoded.message_ends[2]]);

        let rem_len = encoded.token_ids.len() - encoded.message_ends[0];
        let shifted = shift_save_boundaries(&save_b, encoded.message_ends[0], rem_len);
        assert_eq!(shifted, vec![encoded.message_ends[2] - encoded.message_ends[0]]);
        assert!(shift_save_boundaries(&save_b, encoded.message_ends[2], encoded.token_ids.len() - encoded.message_ends[2]).is_empty());
    }

    #[test]
    fn prefill_queue_srpf_ordering_and_aging_prevent_starvation() {
        let mut q = PrefillQueue::default();
        // Enqueue long prefill (slot 0: 2000 tok) before short prefills (slot 1: 120, slot 2: 80).
        q.enqueue(0);
        q.enqueue(1);
        q.enqueue(2);
        let mut rem = [2000usize, 120, 80, 90, 70, 60];

        // Step 1: shortest (slot 2, 80 tok) jumps ahead of slot 0 (2000 tok) and slot 1 (120 tok).
        let pick1 = q.select_next_by(&[], |sid| Some(rem[sid])).unwrap();
        assert_eq!(pick1, 2);
        q.finish_step(&[2], &[2]);

        // Step 2: slot 1 (120 tok) runs next; slot 0 has skips == 2.
        let pick2 = q.select_next_by(&[], |sid| Some(rem[sid])).unwrap();
        assert_eq!(pick2, 1);
        q.finish_step(&[1], &[1]);

        // Steps 3..4: two more short continuations arrive and skip ahead of slot 0.
        q.enqueue(3);
        let pick3 = q.select_next_by(&[], |sid| Some(rem[sid])).unwrap();
        assert_eq!(pick3, 3);
        q.finish_step(&[3], &[3]);

        q.enqueue(4);
        let pick4 = q.select_next_by(&[], |sid| Some(rem[sid])).unwrap();
        assert_eq!(pick4, 4);
        q.finish_step(&[4], &[4]);

        // Now slot 0 has been skipped SRPF_MAX_SKIPS (4) times: even when an even shorter
        // continuation (slot 5, 60 tok) arrives, aging MUST schedule slot 0 first!
        q.enqueue(5);
        let pick5 = q.select_next_by(&[], |sid| Some(rem[sid])).unwrap();
        assert_eq!(pick5, 0, "aged long prefill must not starve after SRPF_MAX_SKIPS skips");
        rem[0] -= 256;
        q.finish_step(&[0], &[]);

        // After slot 0 runs a chunk, its skip counter resets and short slot 5 wins next.
        let pick6 = q.select_next_by(&[], |sid| Some(rem[sid])).unwrap();
        assert_eq!(pick6, 5);
        q.finish_step(&[5], &[5]);
        assert_eq!(q.select_next_by(&[], |sid| Some(rem[sid])), Some(0));

        // Equal-length cold burst: slot 0 running in FIFO order must NOT age later followers so
        // slot 0 completes a >4-chunk shared prefix and populates PrefixCache for every follower.
        let mut burst = PrefillQueue::default();
        burst.enqueue(0);
        burst.enqueue(1);
        let mut burst_rem = [1600usize, 1600];
        for _ in 0..6 {
            let pick = burst.select_next_by(&[], |sid| Some(burst_rem[sid])).unwrap();
            assert_eq!(pick, 0, "FIFO leader must keep running until prefix finishes");
            burst_rem[0] = burst_rem[0].saturating_sub(256);
            burst.finish_step(&[0], &[]);
        }
        assert_eq!(burst.entries[1].skips, 0);
    }

    #[test]
    fn drop_slot_releases_pool_on_uninitialized_slot_and_abort_avoids_double_release() {
        let pool = WorkerPool::single(1);
        let mut slots: Vec<Option<Slot>> = vec![None];
        let mut pp_queue = PrefillQueue::default();
        let mut caches = CachePools::default();

        // Failed StartTurn init leaves `slots[0] == None`; DropSlot must still release the lease.
        let (w, sid) = pool.acquire(&[], 1, (0, 0, None));
        assert_eq!((w, sid), (0, 0));
        assert!(pool.state.lock().unwrap().workers[0].free.is_empty());
        drop_slot(0, sid, &mut slots, &mut pp_queue, &pool, &mut caches);
        assert_eq!(pool.state.lock().unwrap().workers[0].free, vec![0]);

        // Mid-turn abort followed by client DropSlot must release `slot_id` exactly once.
        let (w2, sid2) = pool.acquire(&[], 1, (0, 0, None));
        assert_eq!((w2, sid2), (0, 0));
        abort_slot_compute(sid2, &mut slots, &mut pp_queue, &mut caches);
        assert!(
            pool.state.lock().unwrap().workers[0].free.is_empty(),
            "abort_slot_compute must not release WorkerPool before DropSlot"
        );
        drop_slot(0, sid2, &mut slots, &mut pp_queue, &pool, &mut caches);
        assert_eq!(
            pool.state.lock().unwrap().workers[0].free,
            vec![0],
            "DropSlot must release slot_id exactly once"
        );
    }

    #[test]
    fn worker_pool_slot_splitting_load_balancing_prefix_affinity_and_wakeups() {
        assert_eq!(split_worker_slots(41, 2).unwrap(), vec![21, 20]);
        assert_eq!(split_worker_slots(5, 2).unwrap(), vec![3, 2]);
        assert_eq!(split_worker_slots(4, 1).unwrap(), vec![4]);
        assert!(split_worker_slots(1, 2).is_err());
        assert!(split_worker_slots(2, 0).is_err());

        let pool = Arc::new(WorkerPool::new(&[2, 2]));
        let rk = (0, 0, None);
        pool.sync_prefix_keys(1, vec![(111, rk, 10), (222, rk, 25)]);
        pool.sync_prefix_keys(0, vec![(111, rk, 10)]);

        // Tie on occupied=0: worker 1 wins because it holds the longer cached prefix (len=25 vs 10).
        let (w0, s0) = pool.acquire(&[(10, 111), (25, 222)], 40, rk);
        assert_eq!(w0, 1);

        // Now occupied is [0, 1]: least-loaded picks worker 0 even if worker 1 has a longer prefix.
        let (w1, s1) = pool.acquire(&[(10, 111), (25, 222)], 40, rk);
        assert_eq!(w1, 0);

        // Tie on occupied=[1, 1] with no prefix hit: round-robin picks worker 1 (since rr_cursor wrapped past 0).
        let (w2, s2) = pool.acquire(&[], 10, rk);
        assert_eq!(w2, 1);
        let (w3, s3) = pool.acquire(&[], 10, rk);
        assert_eq!(w3, 0);

        // ScoreSequence balancing respects in_flight_scores.
        pool.release(w0, s0);
        pool.release(w2, s2);
        // occupied is now [2, 0]; score worker picks 1 twice before considering 0.
        let g1 = pool.acquire_score_worker();
        assert_eq!(g1.worker_idx, 1);
        let g2 = pool.acquire_score_worker();
        assert_eq!(g2.worker_idx, 1);
        let g3 = pool.acquire_score_worker();
        assert_eq!(g3.worker_idx, 0);
        drop((g1, g2, g3));

        // Cross-worker Condvar wakeup when all slots are full and worker 1 frees first.
        let (wa, _sa) = pool.acquire(&[], 5, rk);
        let (wb, _sb) = pool.acquire(&[], 5, rk);
        assert_eq!((wa, wb), (1, 1));
        let p_wait = Arc::clone(&pool);
        let waiter = thread::spawn(move || p_wait.acquire(&[], 5, rk));
        thread::sleep(Duration::from_millis(20));
        pool.release(1, 0);
        let (w_wake, _s_wake) = waiter.join().unwrap();
        assert_eq!(w_wake, 1);
        pool.release(w1, s1);
        pool.release(w3, s3);
    }

    fn build_compacted_serve_test_model(dir: &Path, kept_ids: &[i64], eos_ids: &[usize]) -> Qwen4Model {
        use std::collections::BTreeMap;
        use crate::ops::f32_to_bf16;

        let vocab = 264usize;
        let hidden = 8usize;
        let hc_count = 2usize;
        let hc_hidden = hc_count * hidden;
        let hc_lowrank = 4usize;
        let n_q = 2usize;
        let n_kv = 1usize;
        let hd = 4usize;
        let i_nq = 1usize;
        let i_kv = 1usize;
        let i_hd = 4usize;
        let n_exp = 2usize;
        let i_moe = 4usize;
        let i_sh = 4usize;
        let cfg = serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "vocab_size": vocab,
                "lm_head_vocab_size": kept_ids.len(),
                "hidden_size": hidden,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "rms_norm_eps": 1e-6,
                "hc_count": hc_count,
                "hc_lowrank": hc_lowrank,
                "ple_layer_ids": [],
                "ple_embed_dim": 8,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "split_ngram_parts": 1,
                "eos_token_id": 258,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "output_gate_type": "sigmoid",
                "num_attention_heads": n_q,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "partial_rotary_factor": 0.5,
                "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
                "indexer_n_heads": i_nq,
                "indexer_kv_heads": i_kv,
                "indexer_head_dim": i_hd,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": n_exp,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": i_moe,
                "shared_expert_intermediate_size": i_sh,
            }
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        fs::write(
            dir.join("generation_config.json"),
            serde_json::json!({ "eos_token_id": eos_ids }).to_string(),
        )
        .unwrap();

        let mut tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut kept_bytes = Vec::new();
        for &id in kept_ids {
            kept_bytes.extend_from_slice(&id.to_le_bytes());
        }
        tensors.insert("lm_head.kept_ids".to_owned(), ("I64", vec![kept_ids.len()], kept_bytes));
        let mut seed = 100u64;
        let mut add_bf16 = |name: String, shape: Vec<usize>| {
            let numel: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(numel * 2);
            for _ in 0..numel {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let f = (((seed >> 48) as f32) / 65535.0 - 0.5) * 0.2;
                bytes.extend_from_slice(&f32_to_bf16(f).to_le_bytes());
            }
            tensors.insert(name, ("BF16", shape, bytes));
        };
        add_bf16("model.language_model.embed_tokens.weight".to_owned(), vec![vocab, hidden]);
        add_bf16("lm_head.weight".to_owned(), vec![kept_ids.len(), hidden]);
        add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight".to_owned(), vec![hc_hidden]);
        add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".to_owned(), vec![hc_lowrank, hc_hidden]);
        add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".to_owned(), vec![hc_hidden, hc_lowrank]);
        let lp = "model.language_model.layers.0";
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            add_bf16(format!("{lp}.{hc}.hc_norm.weight"), vec![hc_hidden]);
            add_bf16(format!("{lp}.{hc}.input_mix_weight_down.weight"), vec![hc_lowrank, hc_hidden]);
            add_bf16(format!("{lp}.{hc}.input_mix_weight_up.weight"), vec![hc_hidden, hc_lowrank]);
            add_bf16(format!("{lp}.{hc}.block_inject_weight.weight"), vec![hc_count, hc_hidden]);
        }
        add_bf16(format!("{lp}.self_attn.q_proj.weight"), vec![n_q * hd * 2, hidden]);
        add_bf16(format!("{lp}.self_attn.k_proj.weight"), vec![n_kv * hd, hidden]);
        add_bf16(format!("{lp}.self_attn.v_proj.weight"), vec![n_kv * hd, hidden]);
        add_bf16(format!("{lp}.self_attn.o_proj.weight"), vec![hidden, n_q * hd]);
        add_bf16(format!("{lp}.self_attn.q_norm.weight"), vec![hd]);
        add_bf16(format!("{lp}.self_attn.k_norm.weight"), vec![hd]);
        add_bf16(format!("{lp}.self_attn.indexer.index_qk_proj.weight"), vec![(i_nq + i_kv) * i_hd, hidden]);
        add_bf16(format!("{lp}.self_attn.indexer.q_layernorm.weight"), vec![i_hd]);
        add_bf16(format!("{lp}.self_attn.indexer.k_layernorm.weight"), vec![i_hd]);
        add_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, hidden]);
        add_bf16(format!("{lp}.mlp.experts.gate_up_proj"), vec![n_exp, 2 * i_moe, hidden]);
        add_bf16(format!("{lp}.mlp.experts.down_proj"), vec![n_exp, hidden, i_moe]);
        add_bf16(format!("{lp}.mlp.shared_expert.gate_proj.weight"), vec![i_sh, hidden]);
        add_bf16(format!("{lp}.mlp.shared_expert.up_proj.weight"), vec![i_sh, hidden]);
        add_bf16(format!("{lp}.mlp.shared_expert.down_proj.weight"), vec![hidden, i_sh]);
        add_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, hidden]);

        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut blobs = Vec::new();
        for (name, (dtype, shape, data)) in tensors {
            let end = offset + data.len();
            header.insert(
                name,
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
            );
            offset = end;
            blobs.extend_from_slice(&data);
        }
        let mut hdr = serde_json::to_vec(&header).unwrap();
        while !hdr.len().is_multiple_of(8) {
            hdr.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr.len() + blobs.len());
        file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr);
        file_bytes.extend_from_slice(&blobs);
        fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
        Qwen4Model::load(dir).unwrap()
    }

    #[test]
    fn handle_score_sequence_rejects_non_finite_logits_without_null_json() {
        use crate::lora::{LoraConfig, Qwen4LoraAdapter};

        let dir = crate::test_tmp::TestTempDir::new("droska_serve_nonfinite");
        let model = build_compacted_serve_test_model(&dir, &[257, 260, 261, 10], &[257, 260]);
        let mut cands = Vec::new();
        assert!(score_logits_row(&[f32::NAN, 0.0, 0.0, 0.0], 0, 2, &model, &mut cands).is_err());
        assert!(score_logits_row(&[f32::INFINITY, 0.0, 0.0, 0.0], 0, 2, &model, &mut cands).is_err());
        assert!(score_logits_row(&[f32::NEG_INFINITY, 0.0, 0.0, 0.0], 0, 2, &model, &mut cands).is_err());

        // Compute hidden state at pos 0 so `a · h > 0` strictly when injecting non-finite logits via V1 adapter.
        let seq = vec![10u32, 257];
        let mut ref_cache = model.new_cache();
        let mut ref_h = vec![0.0_f32; model.config.hidden_size];
        model.forward_hidden_at_positions_into(&mut ref_cache, &seq[..1], &[0], &mut ref_h);
        let h_norm_sq: f32 = ref_h.iter().map(|&v| v * v).sum();
        assert!(h_norm_sq > 0.0);

        let mut caches = CachePools::default();
        for (label, local_idx, bad_val) in [
            ("nan", 1usize, f32::NAN),
            ("pos_inf", 1usize, f32::INFINITY),
            ("neg_inf_target", 0usize, f32::NEG_INFINITY),
        ] {
            let mut adapter = Qwen4LoraAdapter::new(
                &model,
                LoraConfig {
                    rank: 1,
                    alpha: 1.0,
                    seed: 1,
                },
            );
            adapter.lm_head.a.copy_from_slice(&ref_h);
            adapter.lm_head.b.fill(0.0);
            adapter.lm_head.b[local_idx] = bad_val;
            let loaded = LoadedAdapter::LoraV1(adapter);
            let ev = handle_score_sequence(
                &model,
                Some(&loaded),
                &mut caches,
                seq.clone(),
                vec![0],
                2,
                MoeRoutingConfig::default(),
            );
            match &ev {
                ServerEvent::Error { message } => {
                    assert!(
                        message.contains("non-finite"),
                        "[{label}] unexpected error message: {message}"
                    );
                }
                other => panic!("[{label}] expected ServerEvent::Error, got {other:?}"),
            }
            let wire = serde_json::to_string(&ev).unwrap();
            assert!(!wire.contains("null"), "[{label}] wire JSON contained null: {wire}");
        }
    }

    #[test]
    fn validate_serve_eos_vocab_rejects_missing_primary_eos_and_accepts_present() {
        let dir_bad = crate::test_tmp::TestTempDir::new("droska_serve_eos_bad");
        let dir_ok = crate::test_tmp::TestTempDir::new("droska_serve_eos_ok");

        let bad_model = build_compacted_serve_test_model(&dir_bad, &[257, 260, 261, 10], &[258, 257]);
        assert!(matches!(
            validate_serve_eos_vocab(&bad_model),
            Err(InferError::InvalidConfig(msg)) if msg.contains("258") && msg.contains("kept_ids")
        ));

        let ok_model = build_compacted_serve_test_model(&dir_ok, &[257, 260, 261, 10], &[257, 260]);
        validate_serve_eos_vocab(&ok_model).unwrap();
    }
}
