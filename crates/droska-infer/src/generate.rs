use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::error::InferError;
use crate::hebbian::HebbianDownAdapter;
use crate::lmhead_topk::{LM_HEAD_TOPK_MAX_K, LmHeadTopkReq, LmHeadTopkScratch};
use crate::model::{DecodeCache, Qwen4Model, SpecVerifyStash};
use crate::mtp::{MTP_MAX_DRAFT_TOKENS, MtpDraftPlan, draft_mtp_tokens};
use crate::tokenizer::{Qwen4Tokenizer, ReasoningEffort};

pub(crate) const PLD_MIN_NGRAM: usize = 3;
pub(crate) const PLD_MAX_NGRAM: usize = 8;
pub(crate) const DEFAULT_PLD_DRAFT_TOKENS: usize = 0;
pub(crate) const SERVE_ADAPTIVE_PLD_MAX_TG_SLOTS: usize = 2;
pub(crate) const SERVE_ADAPTIVE_PLD_MAX_DRAFT: usize = 6;

/// Sampling parameters controlling token selection.
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub abort_on_loop: bool,
    pub seed: Option<u64>,
    pub compute_logprobs: bool,
    pub prompt_lookup_draft: usize,
}

impl SamplingConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 0.0,
            abort_on_loop: false,
            seed: None,
            compute_logprobs: false,
            prompt_lookup_draft: DEFAULT_PLD_DRAFT_TOKENS,
        }
    }

    /// Official Qwen4-35B-A3B recommended sampling settings for thinking vs non-thinking mode.
    pub fn qwen4_recommended(effort: ReasoningEffort) -> Self {
        match effort {
            ReasoningEffort::Off => Self {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.80,
                presence_penalty: 1.5,
                abort_on_loop: true,
                seed: None,
                compute_logprobs: false,
                prompt_lookup_draft: DEFAULT_PLD_DRAFT_TOKENS,
            },
            ReasoningEffort::Low | ReasoningEffort::High | ReasoningEffort::XHigh => Self {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                presence_penalty: 0.0,
                abort_on_loop: true,
                seed: None,
                compute_logprobs: false,
                prompt_lookup_draft: DEFAULT_PLD_DRAFT_TOKENS,
            },
        }
    }

    /// Resolve Qwen4 recommended sampling settings with an optional explicit temperature override.
    pub fn qwen4_with_temperature(effort: ReasoningEffort, temperature: Option<f32>) -> Self {
        match temperature {
            None => Self::qwen4_recommended(effort),
            Some(t) if !t.is_finite() || t <= 0.0 => Self::greedy(),
            Some(t) => Self {
                temperature: t,
                ..Self::qwen4_recommended(effort)
            },
        }
    }
}

/// Summary and output of a generation run.
#[derive(Debug, Clone)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub draft_steps: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub generated_ids: Vec<u32>,
    pub generated_logprobs: Vec<f32>,
    pub aborted_loop: bool,
    pub text: String,
}

/// Periodic telemetry emitted during prefill and token generation.
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveProgress {
    pub pp_tokens: usize,
    pub pp_ms: f64,
    pub tg_tokens: usize,
    pub tg_ms: f64,
    pub draft_steps: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
}

#[derive(Clone, Copy, Default)]
struct RecentPositions {
    /// Fixed 4-slot ring of recent 3-gram end offsets (1-based index right after the 3-gram).
    pos: [u32; 4],
    head: u8,
    len: u8,
    multi: bool,
}

impl RecentPositions {
    #[inline]
    fn push(&mut self, end_pos: u32) {
        if self.len >= 1 {
            self.multi = true;
        }
        self.pos[self.head as usize] = end_pos;
        self.head = (self.head + 1) & 3;
        if self.len < 4 {
            self.len += 1;
        }
    }

    #[inline]
    fn is_unique(&self) -> bool {
        self.len == 1 && !self.multi
    }

    #[inline]
    fn get_recent(&self, k: usize) -> usize {
        let idx = ((self.head as usize) + 3 - k) & 3;
        self.pos[idx] as usize
    }
}

/// Multi-order (`8→6→4→3`-gram) prompt lookup index backed by a compact 3-gram ring index
/// (`[u32; 4]` per key, zero heap churn) with lazy indexing (zero hashing when `max_draft == 0`).
pub(crate) struct PromptLookupIndex {
    tokens: Vec<u32>,
    indexed_len: usize,
    table: HashMap<[u32; PLD_MIN_NGRAM], RecentPositions>,
}

impl PromptLookupIndex {
    pub(crate) fn from_tokens(initial: &[u32]) -> Self {
        Self {
            tokens: initial.to_vec(),
            indexed_len: 0,
            table: HashMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.tokens.len()
    }

    #[cfg(test)]
    pub(crate) fn indexed_len(&self) -> usize {
        self.indexed_len
    }

    #[cfg(test)]
    pub(crate) fn table_len(&self) -> usize {
        self.table.len()
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        if len >= self.tokens.len() {
            return;
        }
        self.tokens.truncate(len);
        if self.indexed_len > len {
            self.table.clear();
            self.indexed_len = 0;
        }
    }

    pub(crate) fn push_slice(&mut self, slice: &[u32]) {
        self.tokens.extend_from_slice(slice);
    }

    pub(crate) fn push(&mut self, tok: u32) {
        self.tokens.push(tok);
    }

    #[inline]
    fn adaptive_draft_horizon(best_match_len: usize, unique_3gram: bool) -> usize {
        if best_match_len >= 6 {
            6
        } else if best_match_len >= 4 {
            4
        } else if best_match_len == 3 && unique_3gram {
            2
        } else {
            0
        }
    }

    fn push_and_draft_with(
        &mut self,
        tok: u32,
        max_draft: usize,
        allow_draft: impl Fn(u32) -> bool,
        out_draft: &mut Vec<u32>,
    ) {
        out_draft.clear();
        self.tokens.push(tok);
        if max_draft == 0 {
            return;
        }
        let len = self.tokens.len();
        if len < PLD_MIN_NGRAM {
            return;
        }
        // Lazily catch up indexing strictly BEFORE the newly pushed token (`end < len`),
        // avoiding any hashing work while PLD is disabled and preventing self-matches.
        let start_end = (self.indexed_len + 1).max(PLD_MIN_NGRAM);
        for end in start_end..len {
            if let Ok(end_u32) = u32::try_from(end) {
                let k = [self.tokens[end - 3], self.tokens[end - 2], self.tokens[end - 1]];
                self.table.entry(k).or_default().push(end_u32);
            }
        }
        let key = [self.tokens[len - 3], self.tokens[len - 2], self.tokens[len - 1]];
        if let Some(recent) = self.table.get(&key) {
            let mut best_match_len = 0usize;
            let mut best_cand_end = 0usize;
            for k in 0..(recent.len as usize) {
                let cand_end = recent.get_recent(k);
                if cand_end < PLD_MIN_NGRAM || cand_end >= len {
                    continue;
                }
                let max_m = PLD_MAX_NGRAM.min(cand_end).min(len);
                let mut m = PLD_MIN_NGRAM;
                while m < max_m && self.tokens[cand_end - 1 - m] == self.tokens[len - 1 - m] {
                    m += 1;
                }
                if m > best_match_len {
                    best_match_len = m;
                    best_cand_end = cand_end;
                    if best_match_len == PLD_MAX_NGRAM {
                        break;
                    }
                }
            }
            let limit =
                Self::adaptive_draft_horizon(best_match_len, recent.is_unique()).min(max_draft);
            if limit > 0 {
                let end = (best_cand_end + limit).min(len);
                for &d in &self.tokens[best_cand_end..end] {
                    if !allow_draft(d) {
                        break;
                    }
                    out_draft.push(d);
                }
            }
        }
        if let Ok(len_u32) = u32::try_from(len) {
            self.table.entry(key).or_default().push(len_u32);
        }
        self.indexed_len = len;
    }

    pub(crate) fn push_and_draft(
        &mut self,
        tok: u32,
        max_draft: usize,
        model: &Qwen4Model,
        out_draft: &mut Vec<u32>,
    ) {
        self.push_and_draft_with(
            tok,
            max_draft,
            |d| !model.gen_config.eos_token_ids.contains(&d) && model.map_global_to_local(d).is_some(),
            out_draft,
        );
    }
}

fn ngram8_repeat_ratio(win: &[u32]) -> f64 {
    let total_ngrams = win.len() - 7;
    let unique = (0..total_ngrams)
        .map(|i| &win[i..i + 8])
        .collect::<HashSet<_>>()
        .len();
    1.0 - (unique as f64) / (total_ngrams as f64)
}

/// Detect degenerate autoregressive repetition (fast 192-token tail matching virvel + wide 768-token block check).
pub fn should_abort_loop(gen_ids: &[u32]) -> bool {
    if gen_ids.len() < 128 {
        return false;
    }
    let win = &gen_ids[gen_ids.len().saturating_sub(192)..];
    if ngram8_repeat_ratio(win) > 0.65 {
        return true;
    }
    let n = win.len();
    for p in 1..=24 {
        if n < 2 * p {
            continue;
        }
        let mut i = 0usize;
        while i + 2 * p <= n {
            if win[i..i + p] == win[i + p..i + 2 * p] {
                let mut reps = 2usize;
                while i + (reps + 1) * p <= n
                    && win[i..i + p] == win[i + reps * p..i + (reps + 1) * p]
                {
                    reps += 1;
                }
                if reps * p >= 24 && (p == 1 || reps >= 6) {
                    return true;
                }
                i += reps * p;
            } else {
                i += 1;
            }
        }
    }
    if gen_ids.len() >= 512 {
        let win_wide = &gen_ids[gen_ids.len().saturating_sub(768)..];
        if ngram8_repeat_ratio(win_wide) > 0.70 {
            return true;
        }
    }
    false
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

pub(crate) fn init_rng(seed: Option<u64>) -> Result<u64, InferError> {
    let raw = match seed {
        Some(s) => s,
        None => {
            let mut buf = [0u8; 8];
            getrandom::fill(&mut buf)
                .map_err(|err| InferError::Io(std::io::Error::other(err.to_string())))?;
            u64::from_le_bytes(buf)
        }
    };
    Ok(if raw == 0 { 0x9E37_79B9_7F4A_7C15 } else { raw })
}

/// Two-pass 16-lane vector max + first-index scan (ignores NaNs and avoids branch/reload in greedy argmax).
#[inline]
pub fn argmax_first(x: &[f32]) -> u32 {
    let n = x.len();
    if n <= 1 {
        return 0;
    }
    let mut m = [f32::NEG_INFINITY; 16];
    let mut i = 0usize;
    while i + 16 <= n {
        let chunk = &x[i..i + 16];
        for k in 0..16 {
            if chunk[k] > m[k] {
                m[k] = chunk[k];
            }
        }
        i += 16;
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in &m {
        if v > mx {
            mx = v;
        }
    }
    for &v in &x[i..] {
        if v > mx {
            mx = v;
        }
    }
    if mx == f32::NEG_INFINITY {
        return x
            .iter()
            .position(|&v| v == f32::NEG_INFINITY)
            .unwrap_or(0) as u32;
    }
    i = 0;
    while i + 16 <= n {
        let chunk = &x[i..i + 16];
        let mut any = false;
        for &v in chunk {
            any |= v == mx;
        }
        if any {
            break;
        }
        i += 16;
    }
    for (off, &v) in x[i..].iter().enumerate() {
        if v == mx {
            return (i + off) as u32;
        }
    }
    0
}

#[inline]
pub(crate) fn uniform_f32(rng_state: &mut u64) -> f32 {
    (((next_u64(rng_state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) as f32
}

const TOPK_HEAP_LIMIT: usize = 256;

#[inline]
pub(crate) fn mark_seen_local(seen_local_ids: &mut Vec<u32>, local_id: u32) {
    if let Err(pos) = seen_local_ids.binary_search(&local_id) {
        seen_local_ids.insert(pos, local_id);
    }
}

#[derive(Clone, Copy)]
struct TopkScanCtx<'a> {
    k: usize,
    seen_local_ids: &'a [u32],
    presence_penalty: f32,
    apply_presence: bool,
    neg_penalty: bool,
}

#[inline(always)]
fn cand_is_better(a: (u32, f32), b: (u32, f32)) -> bool {
    match a.1.total_cmp(&b.1) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => a.0 < b.0,
    }
}

#[inline]
fn topk_push(heap: &mut Vec<(u32, f32)>, k: usize, item: (u32, f32)) {
    if heap.len() < k {
        let mut i = heap.len();
        heap.push(item);
        while i > 0 {
            let parent = (i - 1) >> 1;
            if cand_is_better(heap[parent], heap[i]) {
                heap.swap(i, parent);
                i = parent;
            } else {
                break;
            }
        }
    } else if cand_is_better(item, heap[0]) {
        heap[0] = item;
        let mut i = 0usize;
        let len = heap.len();
        loop {
            let left = (i << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let worst_child = if right < len && cand_is_better(heap[left], heap[right]) {
                right
            } else {
                left
            };
            if cand_is_better(heap[i], heap[worst_child]) {
                heap.swap(i, worst_child);
                i = worst_child;
            } else {
                break;
            }
        }
    }
}

#[inline(always)]
fn simd_thresh_from_heap(heap: &[(u32, f32)], k: usize, strict_gt: bool) -> f32 {
    if heap.len() < k {
        f32::NEG_INFINITY
    } else {
        let t = heap[0].1;
        if strict_gt && t.to_bits() != (-0.0_f32).to_bits() {
            t
        } else {
            t.next_down()
        }
    }
}

#[inline(always)]
fn push_topk_candidate(
    idx: usize,
    v: f32,
    ctx: TopkScanCtx<'_>,
    cands: &mut Vec<(u32, f32)>,
    thresh: f32,
) -> f32 {
    let eff = if ctx.apply_presence {
        let is_seen = ctx.seen_local_ids.binary_search(&(idx as u32)).is_ok();
        if ctx.neg_penalty {
            if is_seen {
                return thresh;
            }
            v
        } else if is_seen {
            v - ctx.presence_penalty
        } else {
            v
        }
    } else {
        v
    };
    if eff.is_finite() {
        topk_push(cands, ctx.k, (idx as u32, eff));
        simd_thresh_from_heap(cands, ctx.k, !ctx.neg_penalty)
    } else {
        thresh
    }
}

fn seed_neg_penalty_candidates(logits: &[f32], ctx: TopkScanCtx<'_>, cands: &mut Vec<(u32, f32)>) {
    if !ctx.neg_penalty {
        return;
    }
    for &id in ctx.seen_local_ids {
        if let Some(&v) = logits.get(id as usize) {
            let eff = v - ctx.presence_penalty;
            if eff.is_finite() {
                topk_push(cands, ctx.k, (id, eff));
            }
        }
    }
}

fn topk_scan_scalar(logits: &[f32], ctx: TopkScanCtx<'_>, cands: &mut Vec<(u32, f32)>) {
    cands.clear();
    cands.reserve(ctx.k.min(logits.len()));
    seed_neg_penalty_candidates(logits, ctx, cands);
    let mut thresh = simd_thresh_from_heap(cands, ctx.k, !ctx.neg_penalty);
    for (idx, &v) in logits.iter().enumerate() {
        if v > thresh {
            thresh = push_topk_candidate(idx, v, ctx, cands, thresh);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn process_topk_mask(
    logits: &[f32],
    mut m: u16,
    base: usize,
    ctx: TopkScanCtx<'_>,
    cands: &mut Vec<(u32, f32)>,
) -> f32 {
    let mut thresh = simd_thresh_from_heap(cands, ctx.k, !ctx.neg_penalty);
    while m != 0 {
        let bit = m.trailing_zeros() as usize;
        m &= m - 1;
        let idx = base + bit;
        let v = logits[idx];
        if v > thresh {
            thresh = push_topk_candidate(idx, v, ctx, cands, thresh);
        }
    }
    thresh
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn topk_scan_avx512(logits: &[f32], ctx: TopkScanCtx<'_>, cands: &mut Vec<(u32, f32)>) {
    use std::arch::x86_64::*;

    cands.clear();
    cands.reserve(ctx.k.min(logits.len()));
    seed_neg_penalty_candidates(logits, ctx, cands);

    let mut thresh = simd_thresh_from_heap(cands, ctx.k, !ctx.neg_penalty);
    let mut thresh_v = _mm512_set1_ps(thresh);

    let len = logits.len();
    let ptr = logits.as_ptr();
    let mut i = 0usize;

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len`.
        let (m0, m1, m2, m3) = unsafe {
            let v0 = _mm512_loadu_ps(ptr.add(i));
            let v1 = _mm512_loadu_ps(ptr.add(i + 16));
            let v2 = _mm512_loadu_ps(ptr.add(i + 32));
            let v3 = _mm512_loadu_ps(ptr.add(i + 48));
            (
                _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v0, thresh_v),
                _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v1, thresh_v),
                _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v2, thresh_v),
                _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v3, thresh_v),
            )
        };
        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 {
                thresh = process_topk_mask(logits, m0, i, ctx, cands);
            }
            if m1 != 0 {
                thresh = process_topk_mask(logits, m1, i + 16, ctx, cands);
            }
            if m2 != 0 {
                thresh = process_topk_mask(logits, m2, i + 32, ctx, cands);
            }
            if m3 != 0 {
                thresh = process_topk_mask(logits, m3, i + 48, ctx, cands);
            }
            thresh_v = _mm512_set1_ps(thresh);
        }
        i += 64;
    }

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`.
        let m = unsafe {
            let v = _mm512_loadu_ps(ptr.add(i));
            _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, thresh_v)
        };
        if m != 0 {
            thresh = process_topk_mask(logits, m, i, ctx, cands);
            thresh_v = _mm512_set1_ps(thresh);
        }
        i += 16;
    }

    for (off, &v) in logits[i..].iter().enumerate() {
        if v > thresh {
            thresh = push_topk_candidate(i + off, v, ctx, cands, thresh);
        }
    }
}

#[inline]
fn topk_scan(logits: &[f32], ctx: TopkScanCtx<'_>, cands: &mut Vec<(u32, f32)>) {
    #[cfg(target_arch = "x86_64")]
    {
        if logits.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: Runtime check above guarantees AVX-512F.
            unsafe { topk_scan_avx512(logits, ctx, cands) };
            return;
        }
    }
    topk_scan_scalar(logits, ctx, cands);
}

pub(crate) enum TargetDist {
    Single(u32),
    Probs(usize),
}

pub(crate) fn compute_target_dist(
    logits: &[f32],
    cfg: &SamplingConfig,
    seen_local_ids: &[u32],
    cands: &mut Vec<(u32, f32)>,
) -> TargetDist {
    if logits.is_empty() {
        return TargetDist::Single(0);
    }
    let apply_presence = !seen_local_ids.is_empty()
        && cfg.presence_penalty.is_finite()
        && cfg.presence_penalty != 0.0;
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        if !apply_presence {
            return TargetDist::Single(argmax_first(logits));
        }
        let ctx = TopkScanCtx {
            k: 1,
            seen_local_ids,
            presence_penalty: cfg.presence_penalty,
            apply_presence: true,
            neg_penalty: cfg.presence_penalty < 0.0,
        };
        topk_scan(logits, ctx, cands);
        return TargetDist::Single(cands.first().map_or(0, |&(id, _)| id));
    }

    if cfg.top_k > 0 && cfg.top_k <= TOPK_HEAP_LIMIT {
        let ctx = TopkScanCtx {
            k: cfg.top_k,
            seen_local_ids,
            presence_penalty: cfg.presence_penalty,
            apply_presence,
            neg_penalty: apply_presence && cfg.presence_penalty < 0.0,
        };
        topk_scan(logits, ctx, cands);
        if cands.is_empty() {
            return TargetDist::Single(0);
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    } else {
        cands.clear();
        cands.reserve(logits.len().saturating_sub(cands.capacity()));
        if apply_presence {
            let mut si = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                let is_seen = if si < seen_local_ids.len() && seen_local_ids[si] as usize == i {
                    si += 1;
                    true
                } else {
                    false
                };
                let eff = if is_seen {
                    v - cfg.presence_penalty
                } else {
                    v
                };
                if eff.is_finite() {
                    cands.push((i as u32, eff));
                }
            }
        } else {
            for (i, &v) in logits.iter().enumerate() {
                if v.is_finite() {
                    cands.push((i as u32, v));
                }
            }
        }
        if cands.is_empty() {
            return TargetDist::Single(0);
        }
        if cfg.top_k > 0 && cfg.top_k < cands.len() {
            let kth = cfg.top_k - 1;
            cands.select_nth_unstable_by(kth, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            cands.truncate(cfg.top_k);
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
    compute_target_dist_from_sorted_cands(cfg, cands)
}

/// Return `Some(k)` when `cfg` can be sampled losslessly from exact top-`k` penalized logits.
#[inline]
pub(crate) fn sampling_supports_exact_topk(cfg: &SamplingConfig) -> Option<usize> {
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        Some(1)
    } else if cfg.top_k > 0 && cfg.top_k <= LM_HEAD_TOPK_MAX_K {
        Some(cfg.top_k)
    } else {
        None
    }
}

fn compute_target_dist_from_sorted_cands(
    cfg: &SamplingConfig,
    cands: &mut [(u32, f32)],
) -> TargetDist {
    if cands.is_empty() {
        return TargetDist::Single(0);
    }
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        return TargetDist::Single(cands[0].0);
    }

    let max_raw = cands[0].1;
    let mut sum = 0.0_f32;
    for (_, val) in cands.iter_mut() {
        *val = ((*val - max_raw) / cfg.temperature).exp();
        sum += *val;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return TargetDist::Single(cands[0].0);
    }
    let inv_sum = sum.recip();
    for (_, val) in cands.iter_mut() {
        *val *= inv_sum;
    }

    let kept_len = if cfg.top_p < 1.0 {
        let mut cum = 0.0_f32;
        let mut n = 0usize;
        for &(_, p) in cands.iter() {
            cum += p;
            n += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        n.max(1)
    } else {
        cands.len()
    };

    let kept_sum: f32 = cands[..kept_len].iter().map(|&(_, p)| p).sum();
    if !kept_sum.is_finite() || kept_sum <= 0.0 {
        return TargetDist::Single(cands[0].0);
    }
    let inv_kept_sum = kept_sum.recip();
    for (_, p) in &mut cands[..kept_len] {
        *p *= inv_kept_sum;
    }
    TargetDist::Probs(kept_len)
}

#[inline]
fn sample_from_target_dist(dist: TargetDist, cands: &[(u32, f32)], rng_state: &mut u64) -> u32 {
    match dist {
        TargetDist::Single(tok) => tok,
        TargetDist::Probs(kept_len) => {
            let kept = &cands[..kept_len];
            let target = uniform_f32(rng_state);
            let mut acc = 0.0_f32;
            for &(tok, p) in kept {
                acc += p;
                if acc >= target {
                    return tok;
                }
            }
            kept[kept.len() - 1].0
        }
    }
}

#[inline]
fn verify_from_target_dist(
    dist: TargetDist,
    cands: &[(u32, f32)],
    draft_local: u32,
    rng_state: &mut u64,
) -> (u32, bool) {
    match dist {
        TargetDist::Single(tok) => (tok, tok == draft_local),
        TargetDist::Probs(kept_len) => {
            let kept = &cands[..kept_len];
            let p_d = kept
                .iter()
                .find(|&&(t, _)| t == draft_local)
                .map_or(0.0, |&(_, p)| p);
            if p_d >= 1.0 - 1e-7 {
                return (draft_local, true);
            }
            let u = uniform_f32(rng_state);
            if u < p_d {
                return (draft_local, true);
            }
            let rem = u - p_d;
            let mut acc = 0.0_f32;
            let mut fallback = None;
            for &(tok, p) in kept {
                if tok == draft_local {
                    continue;
                }
                fallback = Some(tok);
                acc += p;
                if acc >= rem {
                    return (tok, false);
                }
            }
            match fallback {
                Some(tok) => (tok, false),
                None => (draft_local, true),
            }
        }
    }
}

/// Losslessly verify a single speculative draft token against a precomputed exact target
/// distribution, supporting both deterministic point-mass drafts (`q_probs == None`) and sparse
/// draft distributions (`q_probs == Some(&[(target_local_id, q_prob)])`) via exact Leviathan
/// rejection sampling (`0.000000` KL divergence). Returns `(chosen_local_id, accepted)`.
fn verify_from_target_dist_with_q(
    dist: TargetDist,
    cands: &[(u32, f32)],
    draft_local: u32,
    q_probs: Option<&[(u32, f32)]>,
    rng_state: &mut u64,
) -> (u32, bool) {
    let Some(q_dist) = q_probs else {
        return verify_from_target_dist(dist, cands, draft_local, rng_state);
    };
    match dist {
        TargetDist::Single(tok) => (tok, tok == draft_local),
        TargetDist::Probs(kept_len) => {
            let kept = &cands[..kept_len];
            let p_d = kept
                .iter()
                .find(|&&(t, _)| t == draft_local)
                .map_or(0.0, |&(_, p)| p);
            let q_d = q_dist
                .iter()
                .find(|&&(t, _)| t == draft_local)
                .map_or(0.0, |&(_, q)| q);
            if q_d > 0.0 {
                if p_d >= q_d {
                    return (draft_local, true);
                }
                let u = uniform_f32(rng_state);
                if u * q_d < p_d {
                    return (draft_local, true);
                }
            }
            // Residual distribution `p_res(x) = max(0, p(x) - q(x)) / sum_y max(0, p(y) - q(y))`.
            let mut res_sum = 0.0_f64;
            for &(tok, p) in kept {
                let q_tok = q_dist
                    .iter()
                    .find(|&&(qt, _)| qt == tok)
                    .map_or(0.0, |&(_, q)| q);
                let diff = ((p as f64) - (q_tok as f64)).max(0.0);
                res_sum += diff;
            }
            if res_sum > 0.0 {
                let target = (uniform_f32(rng_state) as f64) * res_sum;
                let mut acc = 0.0_f64;
                let mut fallback = kept[0].0;
                for &(tok, p) in kept {
                    let q_tok = q_dist
                        .iter()
                        .find(|&&(qt, _)| qt == tok)
                        .map_or(0.0, |&(_, q)| q);
                    let diff = ((p as f64) - (q_tok as f64)).max(0.0);
                    if diff > 0.0 {
                        fallback = tok;
                        acc += diff;
                        if acc >= target {
                            return (tok, false);
                        }
                    }
                }
                return (fallback, false);
            }
            let target = uniform_f32(rng_state);
            let mut acc = 0.0_f32;
            for &(tok, p) in kept {
                acc += p;
                if acc >= target {
                    return (tok, tok == draft_local);
                }
            }
            let last = kept[kept.len() - 1].0;
            (last, last == draft_local)
        }
    }
}

pub(crate) fn sample_next_token_from_topk(
    topk: &[(u32, f32)],
    cfg: &SamplingConfig,
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> u32 {
    cands.clear();
    cands.extend_from_slice(topk);
    let dist = compute_target_dist_from_sorted_cands(cfg, cands);
    sample_from_target_dist(dist, cands, rng_state)
}

pub(crate) fn verify_draft_token_from_topk_with_q(
    topk: &[(u32, f32)],
    draft_local: u32,
    q_probs: Option<&[(u32, f32)]>,
    cfg: &SamplingConfig,
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> (u32, bool) {
    cands.clear();
    cands.extend_from_slice(topk);
    let dist = compute_target_dist_from_sorted_cands(cfg, cands);
    verify_from_target_dist_with_q(dist, cands, draft_local, q_probs, rng_state)
}

pub(crate) fn sample_next_token_inner(
    logits: &[f32],
    cfg: &SamplingConfig,
    seen_local_ids: &[u32],
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> u32 {
    let dist = compute_target_dist(logits, cfg, seen_local_ids, cands);
    sample_from_target_dist(dist, cands, rng_state)
}

/// Losslessly verify a single speculative draft token against the exact target distribution,
/// supporting both deterministic point-mass drafts (`q_probs == None`) and sparse draft
/// distributions (`q_probs == Some(&[(target_local_id, q_prob)])`) via exact Leviathan rejection
/// sampling (`0.000000` KL divergence). Returns `(chosen_local_id, accepted)`.
pub(crate) fn verify_draft_token_with_q(
    logits: &[f32],
    draft_local: u32,
    q_probs: Option<&[(u32, f32)]>,
    cfg: &SamplingConfig,
    seen_local_ids: &[u32],
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> (u32, bool) {
    let dist = compute_target_dist(logits, cfg, seen_local_ids, cands);
    verify_from_target_dist_with_q(dist, cands, draft_local, q_probs, rng_state)
}

#[cfg(test)]
fn verify_draft_token(
    logits: &[f32],
    draft_local: u32,
    cfg: &SamplingConfig,
    seen_local_ids: &[u32],
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> (u32, bool) {
    verify_draft_token_with_q(logits, draft_local, None, cfg, seen_local_ids, rng_state, cands)
}

/// Select the next token ID from `logits` using greedy argmax or top-k/top-p sampling, reusing `cands`.
pub fn sample_next_token_with_buf(
    logits: &[f32],
    cfg: &SamplingConfig,
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> u32 {
    sample_next_token_inner(logits, cfg, &[], rng_state, cands)
}

/// Select the next token ID from `logits` using greedy argmax or top-k/top-p sampling.
pub fn sample_next_token(logits: &[f32], cfg: &SamplingConfig, rng_state: &mut u64) -> u32 {
    let mut cands = Vec::new();
    sample_next_token_with_buf(logits, cfg, rng_state, &mut cands)
}

fn drain_valid_utf8(pending: &mut Vec<u8>, mut on_chunk: impl FnMut(&str)) {
    loop {
        match std::str::from_utf8(pending) {
            Ok(valid) => {
                if !valid.is_empty() {
                    on_chunk(valid);
                }
                pending.clear();
                break;
            }
            Err(err) => {
                let up_to = err.valid_up_to();
                if up_to > 0 {
                    // SAFETY: `from_utf8` guaranteed `pending[..up_to]` is valid UTF-8.
                    let valid = unsafe { std::str::from_utf8_unchecked(&pending[..up_to]) };
                    on_chunk(valid);
                    pending.drain(..up_to);
                }
                if let Some(err_len) = err.error_len() {
                    on_chunk("\u{FFFD}");
                    pending.drain(..err_len);
                } else {
                    break;
                }
            }
        }
    }
}

/// Output produced by one turn of incremental generation inside [`ChatSession`].
#[derive(Debug, Clone)]
pub struct TurnOutput {
    pub generated_ids: Vec<u32>,
    pub generated_logprobs: Vec<f32>,
    pub stop_token: Option<u32>,
    pub aborted_loop: bool,
    pub text: String,
    pub decode_ms: f64,
    pub draft_steps: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
}

/// Persistent multi-turn decode session preserving KV, GDN, and PLE states across turns.
pub struct ChatSession<'a> {
    model: &'a Qwen4Model,
    tokenizer: &'a Qwen4Tokenizer,
    cache: DecodeCache,
    lookup: PromptLookupIndex,
    last_logits: Option<Vec<f32>>,
    rng_state: u64,
    total_tokens: usize,
}

impl<'a> ChatSession<'a> {
    /// Initialize a session with an empty decode cache.
    pub fn new(
        model: &'a Qwen4Model,
        tokenizer: &'a Qwen4Tokenizer,
        seed: Option<u64>,
    ) -> Result<Self, InferError> {
        Self::from_cache(model, tokenizer, model.new_cache(), seed)
    }

    /// Restore a session from a previously saved or prefilled [`DecodeCache`].
    pub fn from_cache(
        model: &'a Qwen4Model,
        tokenizer: &'a Qwen4Tokenizer,
        cache: DecodeCache,
        seed: Option<u64>,
    ) -> Result<Self, InferError> {
        let total_tokens = cache.seq_len();
        let lookup = PromptLookupIndex::from_tokens(cache.fed_tokens());
        Ok(Self {
            model,
            tokenizer,
            cache,
            lookup,
            last_logits: None,
            rng_state: init_rng(seed)?,
            total_tokens,
        })
    }

    pub fn cache(&self) -> &DecodeCache {
        &self.cache
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn last_logits(&self) -> Option<&[f32]> {
        self.last_logits.as_deref()
    }

    /// Prefill `token_ids` into the persistent cache and return prefill duration in milliseconds.
    pub fn append_tokens(&mut self, token_ids: &[u32]) -> Result<f64, InferError> {
        self.append_tokens_with_progress(token_ids, |_| {})
    }

    /// Prefill `token_ids` into the persistent cache, reporting progress after each chunk.
    pub fn append_tokens_with_progress(
        &mut self,
        token_ids: &[u32],
        on_progress: impl FnMut(LiveProgress),
    ) -> Result<f64, InferError> {
        self.append_tokens_inner(token_ids, None, on_progress)
    }

    /// Prefill `token_ids` with an optional [`HebbianDownAdapter`] and return prefill duration in milliseconds.
    pub fn append_tokens_with_hebbian(
        &mut self,
        token_ids: &[u32],
        hebbian: Option<&mut HebbianDownAdapter>,
    ) -> Result<f64, InferError> {
        self.append_tokens_inner(token_ids, hebbian, |_| {})
    }

    fn append_tokens_inner(
        &mut self,
        token_ids: &[u32],
        hebbian: Option<&mut HebbianDownAdapter>,
        mut on_progress: impl FnMut(LiveProgress),
    ) -> Result<f64, InferError> {
        if token_ids.is_empty() {
            return Err(InferError::InvalidConfig(
                "cannot append zero tokens to session".into(),
            ));
        }
        let start = Instant::now();
        let mut scratch_hidden = vec![0.0_f32; self.model.config.hidden_size];
        let mut logits = self
            .last_logits
            .take()
            .unwrap_or_else(|| vec![0.0_f32; self.model.config.lm_head_vocab_size]);
        match hebbian {
            Some(h) => {
                for &tok in &token_ids[..token_ids.len() - 1] {
                    self.model.forward_hidden_with_hebbian_into(
                        &mut self.cache,
                        tok,
                        h,
                        &mut scratch_hidden,
                    );
                }
                let last_tok = token_ids[token_ids.len() - 1];
                self.model.forward_logits_with_hebbian_into(
                    &mut self.cache,
                    last_tok,
                    h,
                    &mut logits,
                );
                on_progress(LiveProgress {
                    pp_tokens: token_ids.len(),
                    pp_ms: start.elapsed().as_secs_f64() * 1000.0,
                    ..Default::default()
                });
            }
            None => {
                if token_ids.len() > 1 {
                    self.model.prefill_tokens_with_progress_into(
                        &mut self.cache,
                        token_ids,
                        &mut scratch_hidden,
                        |done| {
                            on_progress(LiveProgress {
                                pp_tokens: done,
                                pp_ms: start.elapsed().as_secs_f64() * 1000.0,
                                ..Default::default()
                            });
                        },
                    );
                    self.model.logits_into(&scratch_hidden, &mut logits);
                } else {
                    self.model
                        .forward_logits_into(&mut self.cache, token_ids[0], &mut logits);
                    on_progress(LiveProgress {
                        pp_tokens: 1,
                        pp_ms: start.elapsed().as_secs_f64() * 1000.0,
                        ..Default::default()
                    });
                }
            }
        }
        self.last_logits = Some(logits);
        self.lookup.push_slice(token_ids);
        self.total_tokens += token_ids.len();
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }

    /// Generate up to `max_new_tokens` from the current appended state, streaming UTF-8 chunks.
    ///
    /// When an EOS token stops generation, that token is also fed into `DecodeCache` so the cache
    /// stays aligned for an immediate `append_tokens` call on the next turn.
    pub fn generate_turn(
        &mut self,
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        on_chunk: impl FnMut(&str),
    ) -> Result<TurnOutput, InferError> {
        self.generate_turn_with_hebbian_and_progress(max_new_tokens, sampling, None, on_chunk, |_| {})
    }

    /// Generate up to `max_new_tokens`, streaming UTF-8 chunks and reporting periodic telemetry.
    pub fn generate_turn_with_progress(
        &mut self,
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        on_chunk: impl FnMut(&str),
        on_progress: impl FnMut(LiveProgress),
    ) -> Result<TurnOutput, InferError> {
        self.generate_turn_with_hebbian_and_progress(
            max_new_tokens,
            sampling,
            None,
            on_chunk,
            on_progress,
        )
    }

    /// Generate up to `max_new_tokens` applying an optional [`HebbianDownAdapter`].
    pub fn generate_turn_with_hebbian(
        &mut self,
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        hebbian: Option<&mut HebbianDownAdapter>,
        on_chunk: impl FnMut(&str),
    ) -> Result<TurnOutput, InferError> {
        self.generate_turn_with_hebbian_and_progress(
            max_new_tokens,
            sampling,
            hebbian,
            on_chunk,
            |_| {},
        )
    }

    fn generate_turn_with_hebbian_and_progress(
        &mut self,
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        mut hebbian: Option<&mut HebbianDownAdapter>,
        mut on_chunk: impl FnMut(&str),
        mut on_progress: impl FnMut(LiveProgress),
    ) -> Result<TurnOutput, InferError> {
        if self.last_logits.is_none() {
            return Err(InferError::InvalidConfig(
                "no prompt tokens appended before generate_turn".into(),
            ));
        }
        if let Some(seed) = sampling.seed {
            self.rng_state = init_rng(Some(seed))?;
        }
        if max_new_tokens == 0 {
            return Ok(TurnOutput {
                generated_ids: Vec::new(),
                generated_logprobs: Vec::new(),
                stop_token: None,
                aborted_loop: false,
                text: String::new(),
                decode_ms: 0.0,
                draft_steps: 0,
                draft_proposed: 0,
                draft_accepted: 0,
            });
        }

        let mut logits = self.last_logits.take().expect("checked last_logits is Some");
        let vocab = logits.len();

        let mut generated_ids = Vec::with_capacity(max_new_tokens);
        let mut generated_logprobs = if sampling.compute_logprobs {
            Vec::with_capacity(max_new_tokens)
        } else {
            Vec::new()
        };
        let use_presence =
            sampling.presence_penalty.is_finite() && sampling.presence_penalty != 0.0;
        let mut seen_local_ids = Vec::new();
        let mut cands = Vec::new();
        let mut pending_bytes = Vec::new();
        let mut full_text = String::new();
        let mut stop_token = None;
        let mut aborted_loop = false;
        let mut draft_steps = 0usize;
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;

        let decode_start = Instant::now();
        let mut last_progress = decode_start;
        let hidden = self.model.config.hidden_size;
        let mut scratch_hidden = vec![0.0_f32; hidden];
        let mut spec_stash = SpecVerifyStash::default();
        let mut draft_buf = Vec::new();
        let mut mtp_plan = MtpDraftPlan::default();
        let mut verify_tokens = Vec::new();
        let mut batch_logits = Vec::new();
        let mut batch_hidden = Vec::new();
        let exact_topk_k = if hebbian.is_none()
            && !sampling.compute_logprobs
            && self.model.has_lm_head_topk_index()
        {
            sampling_supports_exact_topk(sampling)
        } else {
            None
        };
        let mut topk_scratch = LmHeadTopkScratch::default();
        let mut cur_topk: Option<Vec<(u32, f32)>> = None;
        let mut batch_topk: Vec<Vec<(u32, f32)>> = Vec::new();
        let mut draft_seen_vecs: Vec<Vec<u32>> = Vec::new();
        let mut pending_next: Option<u32> = None;
        while pending_next.is_some() || generated_ids.len() < max_new_tokens {
            let next_id = if let Some(tok) = pending_next.take() {
                tok
            } else {
                let local_id = if let Some(topk) = cur_topk.take() {
                    sample_next_token_from_topk(&topk, sampling, &mut self.rng_state, &mut cands)
                } else {
                    sample_next_token_inner(
                        &logits,
                        sampling,
                        &seen_local_ids,
                        &mut self.rng_state,
                        &mut cands,
                    )
                };
                let next_id = self.model.map_local_to_global(local_id);
                if self.model.gen_config.eos_token_ids.contains(&next_id) {
                    match hebbian.as_deref_mut() {
                        Some(h) => self.model.forward_hidden_with_hebbian_into(
                            &mut self.cache,
                            next_id,
                            h,
                            &mut scratch_hidden,
                        ),
                        None => self.model.forward_hidden_into(
                            &mut self.cache,
                            next_id,
                            &mut scratch_hidden,
                        ),
                    }
                    self.lookup.push(next_id);
                    self.total_tokens += 1;
                    stop_token = Some(next_id);
                    break;
                }
                if sampling.compute_logprobs {
                    generated_logprobs.push(crate::train::log_softmax_at(&logits, local_id as usize));
                }
                if use_presence {
                    mark_seen_local(&mut seen_local_ids, local_id);
                }
                generated_ids.push(next_id);
                emit_token_utf8(self.tokenizer, next_id, &mut pending_bytes, |chunk| {
                    full_text.push_str(chunk);
                    on_chunk(chunk);
                })?;

                self.total_tokens += 1;
                if sampling.abort_on_loop
                    && generated_ids.len() >= 128
                    && generated_ids.len().is_multiple_of(64)
                    && should_abort_loop(&generated_ids)
                {
                    let im_end = self.model.gen_config.eos_token_ids[0];
                    match hebbian.as_deref_mut() {
                        Some(h) => {
                            self.model.forward_hidden_with_hebbian_into(
                                &mut self.cache,
                                next_id,
                                h,
                                &mut scratch_hidden,
                            );
                            self.model.forward_hidden_with_hebbian_into(
                                &mut self.cache,
                                im_end,
                                h,
                                &mut scratch_hidden,
                            );
                        }
                        None => {
                            self.model
                                .forward_hidden_into(&mut self.cache, next_id, &mut scratch_hidden);
                            self.model
                                .forward_hidden_into(&mut self.cache, im_end, &mut scratch_hidden);
                        }
                    }
                    self.lookup.push(next_id);
                    self.lookup.push(im_end);
                    self.total_tokens += 1;
                    aborted_loop = true;
                    break;
                }
                next_id
            };
            let remaining = max_new_tokens - generated_ids.len();
            let max_draft = if hebbian.is_none() && remaining >= 2 {
                sampling.prompt_lookup_draft.min(remaining - 1)
            } else {
                0
            };
            self.lookup
                .push_and_draft(next_id, max_draft, self.model, &mut draft_buf);
            mtp_plan.clear();
            let used_mtp_draft = if draft_buf.is_empty()
                && hebbian.is_none()
                && self.model.has_mtp()
                && remaining >= 2
            {
                draft_mtp_tokens(
                    self.model,
                    &mut self.cache,
                    None,
                    next_id,
                    (remaining - 1).min(MTP_MAX_DRAFT_TOKENS),
                    sampling,
                    &seen_local_ids,
                    &mut self.rng_state,
                    &mut mtp_plan,
                );
                if !mtp_plan.is_empty() {
                    draft_buf.extend_from_slice(&mtp_plan.tokens);
                    true
                } else {
                    false
                }
            } else {
                if !draft_buf.is_empty()
                    && let Some(mtp_cache) = self.cache.mtp.as_mut()
                {
                    mtp_cache.note_deferred_token(self.cache.pos, next_id);
                }
                false
            };
            if remaining == 0 {
                match hebbian.as_deref_mut() {
                    Some(h) => self.model.forward_hidden_with_hebbian_into(
                        &mut self.cache,
                        next_id,
                        h,
                        &mut scratch_hidden,
                    ),
                    None => self.model.forward_hidden_into(
                        &mut self.cache,
                        next_id,
                        &mut scratch_hidden,
                    ),
                }
                break;
            }
            if draft_buf.is_empty() {
                if let Some(topk_k) = exact_topk_k {
                    self.model
                        .forward_hidden_into(&mut self.cache, next_id, &mut scratch_hidden);
                    let req = [LmHeadTopkReq {
                        k: topk_k,
                        presence_penalty: sampling.presence_penalty,
                        seen_local_ids: if use_presence { &seen_local_ids } else { &[] },
                    }];
                    let mut single_topk = [Vec::new()];
                    self.model.lm_head_exact_topk_batch_into(
                        &scratch_hidden,
                        &req,
                        &mut topk_scratch,
                        &mut single_topk,
                    );
                    cur_topk = Some(std::mem::take(&mut single_topk[0]));
                } else {
                    match hebbian.as_deref_mut() {
                        Some(h) => self.model.forward_logits_with_hebbian_into(
                            &mut self.cache,
                            next_id,
                            h,
                            &mut logits,
                        ),
                        None => self
                            .model
                            .forward_logits_into(&mut self.cache, next_id, &mut logits),
                    }
                }
                if last_progress.elapsed() >= Duration::from_millis(1000) {
                    on_progress(LiveProgress {
                        pp_tokens: 0,
                        pp_ms: 0.0,
                        tg_tokens: generated_ids.len(),
                        tg_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
                        draft_steps,
                        draft_proposed,
                        draft_accepted,
                    });
                    last_progress = Instant::now();
                }
                continue;
            }

            draft_steps += 1;
            draft_proposed += draft_buf.len();
            verify_tokens.clear();
            verify_tokens.push(next_id);
            verify_tokens.extend_from_slice(&draft_buf);
            if let Some(topk_k) = exact_topk_k {
                let n_ver = verify_tokens.len();
                batch_hidden.resize(n_ver * hidden, 0.0);
                self.model.forward_spec_verify_hidden_into(
                    &mut self.cache,
                    &verify_tokens,
                    &mut spec_stash,
                    &mut batch_hidden[..n_ver * hidden],
                );
                let mut reqs = Vec::with_capacity(n_ver);
                if use_presence {
                    draft_seen_vecs.clear();
                    let mut running_seen = seen_local_ids.clone();
                    draft_seen_vecs.push(running_seen.clone());
                    for &d_global in &draft_buf {
                        let d_local = self
                            .model
                            .map_global_to_local(d_global)
                            .expect("draft token filtered to lm_head vocab");
                        mark_seen_local(&mut running_seen, d_local);
                        draft_seen_vecs.push(running_seen.clone());
                    }
                    for sv in &draft_seen_vecs {
                        reqs.push(LmHeadTopkReq {
                            k: topk_k,
                            presence_penalty: sampling.presence_penalty,
                            seen_local_ids: sv.as_slice(),
                        });
                    }
                } else {
                    for _ in 0..n_ver {
                        reqs.push(LmHeadTopkReq {
                            k: topk_k,
                            presence_penalty: 0.0,
                            seen_local_ids: &[],
                        });
                    }
                }
                batch_topk.resize_with(n_ver, Vec::new);
                self.model.lm_head_exact_topk_batch_into(
                    &batch_hidden[..n_ver * hidden],
                    &reqs,
                    &mut topk_scratch,
                    &mut batch_topk[..n_ver],
                );
            } else {
                batch_logits.resize(verify_tokens.len() * vocab, 0.0);
                self.model.forward_spec_verify_into(
                    &mut self.cache,
                    &verify_tokens,
                    &mut spec_stash,
                    &mut batch_logits,
                );
            }

            let mut all_accepted = true;
            let mut stopped = false;
            for j in 0..draft_buf.len() {
                let d_global = draft_buf[j];
                let d_local = self
                    .model
                    .map_global_to_local(d_global)
                    .expect("draft token filtered to lm_head vocab");
                let q_probs = if used_mtp_draft {
                    mtp_plan.q_dists.get(j).and_then(|o| o.as_deref())
                } else {
                    None
                };
                let (chosen_local, accepted) = if exact_topk_k.is_some() {
                    verify_draft_token_from_topk_with_q(
                        &batch_topk[j],
                        d_local,
                        q_probs,
                        sampling,
                        &mut self.rng_state,
                        &mut cands,
                    )
                } else {
                    let row = &batch_logits[j * vocab..(j + 1) * vocab];
                    verify_draft_token_with_q(
                        row,
                        d_local,
                        q_probs,
                        sampling,
                        &seen_local_ids,
                        &mut self.rng_state,
                        &mut cands,
                    )
                };
                let chosen_global = self.model.map_local_to_global(chosen_local);
                if accepted {
                    draft_accepted += 1;
                    if sampling.compute_logprobs {
                        let row = &batch_logits[j * vocab..(j + 1) * vocab];
                        generated_logprobs
                            .push(crate::train::log_softmax_at(row, chosen_local as usize));
                    }
                    if use_presence {
                        mark_seen_local(&mut seen_local_ids, chosen_local);
                    }
                    generated_ids.push(chosen_global);
                    emit_token_utf8(self.tokenizer, chosen_global, &mut pending_bytes, |chunk| {
                        full_text.push_str(chunk);
                        on_chunk(chunk);
                    })?;
                    self.lookup.push(chosen_global);
                    self.total_tokens += 1;
                    if sampling.abort_on_loop
                        && generated_ids.len() >= 128
                        && generated_ids.len().is_multiple_of(64)
                        && should_abort_loop(&generated_ids)
                    {
                        let im_end = self.model.gen_config.eos_token_ids[0];
                        self.model
                            .commit_spec_verify(&mut self.cache, &spec_stash, j + 2);
                        self.model
                            .forward_hidden_into(&mut self.cache, im_end, &mut scratch_hidden);
                        self.lookup.push(im_end);
                        self.total_tokens += 1;
                        aborted_loop = true;
                        stopped = true;
                        break;
                    }
                    continue;
                }

                all_accepted = false;
                // Deferred commit: commit ONLY `[next_id, draft_buf[..j]]` directly into GDN/PLE/QSA!
                self.model
                    .commit_spec_verify(&mut self.cache, &spec_stash, j + 1);
                if self.model.gen_config.eos_token_ids.contains(&chosen_global) {
                    self.model.forward_hidden_into(
                        &mut self.cache,
                        chosen_global,
                        &mut scratch_hidden,
                    );
                    self.lookup.push(chosen_global);
                    self.total_tokens += 1;
                    stop_token = Some(chosen_global);
                    stopped = true;
                    break;
                }
                if sampling.compute_logprobs {
                    let row = &batch_logits[j * vocab..(j + 1) * vocab];
                    generated_logprobs
                        .push(crate::train::log_softmax_at(row, chosen_local as usize));
                }
                if use_presence {
                    mark_seen_local(&mut seen_local_ids, chosen_local);
                }
                generated_ids.push(chosen_global);
                emit_token_utf8(self.tokenizer, chosen_global, &mut pending_bytes, |chunk| {
                    full_text.push_str(chunk);
                    on_chunk(chunk);
                })?;
                self.total_tokens += 1;

                if sampling.abort_on_loop
                    && generated_ids.len() >= 128
                    && generated_ids.len().is_multiple_of(64)
                    && should_abort_loop(&generated_ids)
                {
                    let im_end = self.model.gen_config.eos_token_ids[0];
                    self.model
                        .forward_hidden_into(&mut self.cache, chosen_global, &mut scratch_hidden);
                    self.model
                        .forward_hidden_into(&mut self.cache, im_end, &mut scratch_hidden);
                    self.lookup.push(chosen_global);
                    self.lookup.push(im_end);
                    self.total_tokens += 1;
                    aborted_loop = true;
                    stopped = true;
                } else if generated_ids.len() == max_new_tokens {
                    self.model
                        .forward_hidden_into(&mut self.cache, chosen_global, &mut scratch_hidden);
                    self.lookup.push(chosen_global);
                    stopped = true;
                } else {
                    pending_next = Some(chosen_global);
                }
                break;
            }
            if stopped {
                break;
            }
            if all_accepted {
                self.model
                    .commit_spec_verify(&mut self.cache, &spec_stash, verify_tokens.len());
                if exact_topk_k.is_some() {
                    cur_topk = Some(std::mem::take(&mut batch_topk[draft_buf.len()]));
                } else {
                    let bonus_off = draft_buf.len() * vocab;
                    logits.copy_from_slice(&batch_logits[bonus_off..bonus_off + vocab]);
                }
            }
            if last_progress.elapsed() >= Duration::from_millis(1000) {
                on_progress(LiveProgress {
                    pp_tokens: 0,
                    pp_ms: 0.0,
                    tg_tokens: generated_ids.len(),
                    tg_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
                    draft_steps,
                    draft_proposed,
                    draft_accepted,
                });
                last_progress = Instant::now();
            }
        }
        flush_utf8_tail(&pending_bytes, &mut full_text, &mut on_chunk);
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

        Ok(TurnOutput {
            generated_ids,
            generated_logprobs,
            stop_token,
            aborted_loop,
            text: full_text,
            decode_ms,
            draft_steps,
            draft_proposed,
            draft_accepted,
        })
    }
}

pub(crate) fn emit_token_utf8(
    tokenizer: &Qwen4Tokenizer,
    tok_id: u32,
    pending_bytes: &mut Vec<u8>,
    mut on_chunk: impl FnMut(&str),
) -> Result<(), InferError> {
    let tok_bytes = tokenizer.decode_bytes(&[tok_id])?;
    pending_bytes.extend_from_slice(&tok_bytes);
    drain_valid_utf8(pending_bytes, &mut on_chunk);
    Ok(())
}

fn flush_utf8_tail(pending_bytes: &[u8], full_text: &mut String, mut on_chunk: impl FnMut(&str)) {
    if !pending_bytes.is_empty() {
        let tail = String::from_utf8_lossy(pending_bytes);
        full_text.push_str(&tail);
        on_chunk(&tail);
    }
}

/// Prefill `prompt_tokens` and decode up to `max_new_tokens`, streaming UTF-8 chunks via `on_chunk`.
pub fn generate(
    model: &Qwen4Model,
    tokenizer: &Qwen4Tokenizer,
    cache: &mut DecodeCache,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    sampling: &SamplingConfig,
    mut on_chunk: impl FnMut(&str),
) -> Result<GenerateStats, InferError> {
    if prompt_tokens.is_empty() {
        return Err(InferError::InvalidConfig(
            "prompt produced zero tokens".into(),
        ));
    }

    let mut rng_state = init_rng(sampling.seed)?;
    let prefill_start = Instant::now();
    let hidden = model.config.hidden_size;
    let vocab = model.config.lm_head_vocab_size;
    let exact_topk_k = if !sampling.compute_logprobs && model.has_lm_head_topk_index() {
        sampling_supports_exact_topk(sampling)
    } else {
        None
    };
    let mut scratch_hidden = vec![0.0_f32; hidden];
    let mut logits = if exact_topk_k.is_some() {
        Vec::new()
    } else {
        vec![0.0_f32; vocab]
    };
    let mut topk_scratch = LmHeadTopkScratch::default();
    let mut cur_topk: Vec<(u32, f32)> = Vec::new();
    let mut batch_topk: Vec<Vec<(u32, f32)>> = Vec::new();
    let mut batch_hidden = Vec::new();
    let mut draft_seen_vecs: Vec<Vec<u32>> = Vec::new();
    if let Some(topk_k) = exact_topk_k {
        if prompt_tokens.len() > 1 {
            model.prefill_tokens_into(cache, prompt_tokens, &mut scratch_hidden);
        } else {
            model.forward_hidden_into(cache, prompt_tokens[0], &mut scratch_hidden);
        }
        let req = [LmHeadTopkReq {
            k: topk_k,
            presence_penalty: 0.0,
            seen_local_ids: &[],
        }];
        let mut single_topk = [Vec::new()];
        model.lm_head_exact_topk_batch_into(
            &scratch_hidden,
            &req,
            &mut topk_scratch,
            &mut single_topk,
        );
        cur_topk = std::mem::take(&mut single_topk[0]);
    } else if prompt_tokens.len() > 1 {
        model.prefill_tokens_into(cache, prompt_tokens, &mut scratch_hidden);
        model.logits_into(&scratch_hidden, &mut logits);
    } else {
        model.forward_logits_into(cache, prompt_tokens[0], &mut logits);
    }
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

    let mut lookup = PromptLookupIndex::from_tokens(cache.fed_tokens());
    let mut generated_ids = Vec::with_capacity(max_new_tokens);
    let mut generated_logprobs = if sampling.compute_logprobs {
        Vec::with_capacity(max_new_tokens)
    } else {
        Vec::new()
    };
    let use_presence = sampling.presence_penalty.is_finite() && sampling.presence_penalty != 0.0;
    let mut seen_local_ids = Vec::new();
    let mut cands = Vec::new();
    let mut pending_bytes = Vec::new();
    let mut full_text = String::new();
    let mut aborted_loop = false;
    let mut draft_steps = 0usize;
    let mut draft_proposed = 0usize;
    let mut draft_accepted = 0usize;

    let decode_start = Instant::now();
    let mut spec_stash = SpecVerifyStash::default();
    let mut draft_buf = Vec::new();
    let mut mtp_plan = MtpDraftPlan::default();
    let mut verify_tokens = Vec::new();
    let mut batch_logits = Vec::new();
    let mut pending_next: Option<u32> = None;
    while pending_next.is_some() || generated_ids.len() < max_new_tokens {
        let next_id = if let Some(tok) = pending_next.take() {
            tok
        } else {
            let local_id = if exact_topk_k.is_some() {
                sample_next_token_from_topk(&cur_topk, sampling, &mut rng_state, &mut cands)
            } else {
                sample_next_token_inner(
                    &logits,
                    sampling,
                    &seen_local_ids,
                    &mut rng_state,
                    &mut cands,
                )
            };
            let next_id = model.map_local_to_global(local_id);
            if model.gen_config.eos_token_ids.contains(&next_id) {
                break;
            }
            if sampling.compute_logprobs {
                generated_logprobs.push(crate::train::log_softmax_at(&logits, local_id as usize));
            }
            if use_presence {
                mark_seen_local(&mut seen_local_ids, local_id);
            }
            generated_ids.push(next_id);
            emit_token_utf8(tokenizer, next_id, &mut pending_bytes, |chunk| {
                full_text.push_str(chunk);
                on_chunk(chunk);
            })?;
            if sampling.abort_on_loop
                && generated_ids.len() >= 128
                && generated_ids.len().is_multiple_of(64)
                && should_abort_loop(&generated_ids)
            {
                aborted_loop = true;
                break;
            }
            next_id
        };

        let remaining = max_new_tokens - generated_ids.len();
        if remaining == 0 {
            break;
        }
        let max_draft = if remaining >= 2 {
            sampling.prompt_lookup_draft.min(remaining - 1)
        } else {
            0
        };
        lookup.push_and_draft(next_id, max_draft, model, &mut draft_buf);
        mtp_plan.clear();
        let used_mtp_draft = if draft_buf.is_empty() && model.has_mtp() && remaining >= 2 {
            draft_mtp_tokens(
                model,
                cache,
                None,
                next_id,
                (remaining - 1).min(MTP_MAX_DRAFT_TOKENS),
                sampling,
                &seen_local_ids,
                &mut rng_state,
                &mut mtp_plan,
            );
            if !mtp_plan.is_empty() {
                draft_buf.extend_from_slice(&mtp_plan.tokens);
                true
            } else {
                false
            }
        } else {
            if !draft_buf.is_empty()
                && let Some(mtp_cache) = cache.mtp.as_mut()
            {
                mtp_cache.note_deferred_token(cache.pos, next_id);
            }
            false
        };
        if draft_buf.is_empty() {
            if let Some(topk_k) = exact_topk_k {
                model.forward_hidden_into(cache, next_id, &mut scratch_hidden);
                let req = [LmHeadTopkReq {
                    k: topk_k,
                    presence_penalty: sampling.presence_penalty,
                    seen_local_ids: if use_presence { &seen_local_ids } else { &[] },
                }];
                let mut single_topk = [Vec::new()];
                model.lm_head_exact_topk_batch_into(
                    &scratch_hidden,
                    &req,
                    &mut topk_scratch,
                    &mut single_topk,
                );
                cur_topk = std::mem::take(&mut single_topk[0]);
            } else {
                model.forward_logits_into(cache, next_id, &mut logits);
            }
            continue;
        }

        draft_steps += 1;
        draft_proposed += draft_buf.len();
        verify_tokens.clear();
        verify_tokens.push(next_id);
        verify_tokens.extend_from_slice(&draft_buf);
        if let Some(topk_k) = exact_topk_k {
            let n_ver = verify_tokens.len();
            batch_hidden.resize(n_ver * hidden, 0.0);
            model.forward_spec_verify_hidden_into(
                cache,
                &verify_tokens,
                &mut spec_stash,
                &mut batch_hidden[..n_ver * hidden],
            );
            let mut reqs = Vec::with_capacity(n_ver);
            if use_presence {
                draft_seen_vecs.clear();
                let mut running_seen = seen_local_ids.clone();
                draft_seen_vecs.push(running_seen.clone());
                for &d_global in &draft_buf {
                    let d_local = model
                        .map_global_to_local(d_global)
                        .expect("draft token filtered to lm_head vocab");
                    mark_seen_local(&mut running_seen, d_local);
                    draft_seen_vecs.push(running_seen.clone());
                }
                for sv in &draft_seen_vecs {
                    reqs.push(LmHeadTopkReq {
                        k: topk_k,
                        presence_penalty: sampling.presence_penalty,
                        seen_local_ids: sv.as_slice(),
                    });
                }
            } else {
                for _ in 0..n_ver {
                    reqs.push(LmHeadTopkReq {
                        k: topk_k,
                        presence_penalty: 0.0,
                        seen_local_ids: &[],
                    });
                }
            }
            batch_topk.resize_with(n_ver, Vec::new);
            model.lm_head_exact_topk_batch_into(
                &batch_hidden[..n_ver * hidden],
                &reqs,
                &mut topk_scratch,
                &mut batch_topk[..n_ver],
            );
        } else {
            batch_logits.resize(verify_tokens.len() * vocab, 0.0);
            model.forward_spec_verify_into(cache, &verify_tokens, &mut spec_stash, &mut batch_logits);
        }

        let mut all_accepted = true;
        let mut stopped = false;
        for j in 0..draft_buf.len() {
            let d_global = draft_buf[j];
            let d_local = model
                .map_global_to_local(d_global)
                .expect("draft token filtered to lm_head vocab");
            let q_probs = if used_mtp_draft {
                mtp_plan.q_dists.get(j).and_then(|o| o.as_deref())
            } else {
                None
            };
            let (chosen_local, accepted) = if exact_topk_k.is_some() {
                verify_draft_token_from_topk_with_q(
                    &batch_topk[j],
                    d_local,
                    q_probs,
                    sampling,
                    &mut rng_state,
                    &mut cands,
                )
            } else {
                let row = &batch_logits[j * vocab..(j + 1) * vocab];
                verify_draft_token_with_q(
                    row,
                    d_local,
                    q_probs,
                    sampling,
                    &seen_local_ids,
                    &mut rng_state,
                    &mut cands,
                )
            };
            let chosen_global = model.map_local_to_global(chosen_local);
            if accepted {
                draft_accepted += 1;
                if sampling.compute_logprobs {
                    let row = &batch_logits[j * vocab..(j + 1) * vocab];
                    generated_logprobs
                        .push(crate::train::log_softmax_at(row, chosen_local as usize));
                }
                if use_presence {
                    mark_seen_local(&mut seen_local_ids, chosen_local);
                }
                generated_ids.push(chosen_global);
                emit_token_utf8(tokenizer, chosen_global, &mut pending_bytes, |chunk| {
                    full_text.push_str(chunk);
                    on_chunk(chunk);
                })?;
                lookup.push(chosen_global);
                if sampling.abort_on_loop
                    && generated_ids.len() >= 128
                    && generated_ids.len().is_multiple_of(64)
                    && should_abort_loop(&generated_ids)
                {
                    model.commit_spec_verify(cache, &spec_stash, j + 1);
                    aborted_loop = true;
                    stopped = true;
                    break;
                }
                continue;
            }

            all_accepted = false;
            model.commit_spec_verify(cache, &spec_stash, j + 1);
            if model.gen_config.eos_token_ids.contains(&chosen_global) {
                stopped = true;
                break;
            }
            if sampling.compute_logprobs {
                let row = &batch_logits[j * vocab..(j + 1) * vocab];
                generated_logprobs
                    .push(crate::train::log_softmax_at(row, chosen_local as usize));
            }
            if use_presence {
                mark_seen_local(&mut seen_local_ids, chosen_local);
            }
            generated_ids.push(chosen_global);
            emit_token_utf8(tokenizer, chosen_global, &mut pending_bytes, |chunk| {
                full_text.push_str(chunk);
                on_chunk(chunk);
            })?;

            if sampling.abort_on_loop
                && generated_ids.len() >= 128
                && generated_ids.len().is_multiple_of(64)
                && should_abort_loop(&generated_ids)
            {
                aborted_loop = true;
                stopped = true;
            } else if generated_ids.len() == max_new_tokens {
                stopped = true;
            } else {
                pending_next = Some(chosen_global);
            }
            break;
        }
        if stopped {
            break;
        }
        if all_accepted {
            model.commit_spec_verify(cache, &spec_stash, verify_tokens.len());
            if exact_topk_k.is_some() {
                cur_topk = std::mem::take(&mut batch_topk[draft_buf.len()]);
            } else {
                let bonus_off = draft_buf.len() * vocab;
                logits.copy_from_slice(&batch_logits[bonus_off..bonus_off + vocab]);
            }
        }
    }
    flush_utf8_tail(&pending_bytes, &mut full_text, &mut on_chunk);
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

    Ok(GenerateStats {
        prompt_tokens: prompt_tokens.len(),
        generated_tokens: generated_ids.len(),
        prefill_ms,
        decode_ms,
        draft_steps,
        draft_proposed,
        draft_accepted,
        generated_ids,
        generated_logprobs,
        aborted_loop,
        text: full_text,
    })
}

/// Prefill `prompt_tokens` with automatic prefix KV/GDN/PLE reuse against `cache.fed_tokens()`.
///
/// If `cache.fed_tokens()` is a strict prefix of `prompt_tokens`, only the uncached tail is
/// prefilled. Otherwise `cache` is reset and the full prompt is prefilled.
pub fn generate_with_prefix_reuse(
    model: &Qwen4Model,
    tokenizer: &Qwen4Tokenizer,
    cache: &mut DecodeCache,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    sampling: &SamplingConfig,
    on_chunk: impl FnMut(&str),
) -> Result<GenerateStats, InferError> {
    if prompt_tokens.is_empty() {
        return Err(InferError::InvalidConfig(
            "prompt produced zero tokens".into(),
        ));
    }
    let fed = cache.fed_tokens();
    let can_reuse = !fed.is_empty()
        && fed.len() < prompt_tokens.len()
        && prompt_tokens[..fed.len()] == *fed;
    if can_reuse {
        let tail = &prompt_tokens[fed.len()..];
        let mut stats =
            generate(model, tokenizer, cache, tail, max_new_tokens, sampling, on_chunk)?;
        stats.prompt_tokens = prompt_tokens.len();
        Ok(stats)
    } else {
        if !fed.is_empty() {
            cache.reset(model.config.eos_token_id);
        }
        generate(
            model,
            tokenizer,
            cache,
            prompt_tokens,
            max_new_tokens,
            sampling,
            on_chunk,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_first_handles_empty_and_nans() {
        assert_eq!(argmax_first(&[]), 0);
        assert_eq!(argmax_first(&[f32::NAN, -5.0, 2.0, 2.0, f32::NAN]), 2);
        assert_eq!(argmax_first(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(argmax_first(&[f32::NAN, f32::NEG_INFINITY]), 1);
    }

    #[test]
    fn sample_next_token_handles_nans_tiny_temp_and_deterministic_ties() {
        let cfg = SamplingConfig {
            temperature: 1e-7,
            top_k: 2,
            top_p: 1.0,
            presence_penalty: 0.0,
            abort_on_loop: false,
            seed: Some(7),
            compute_logprobs: false,
            prompt_lookup_draft: 4,
        };
        let mut rng = init_rng(cfg.seed).unwrap();
        let logits = [f32::NAN, 1.0, 1.0, -5.0, f32::NAN];
        let tok = sample_next_token(&logits, &cfg, &mut rng);
        assert!(tok == 1 || tok == 2, "unexpected sampled tok {tok}");

        // Equal top logits with top_k=1 must deterministically pick lowest index
        let cfg_k1 = SamplingConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            presence_penalty: 0.0,
            abort_on_loop: false,
            seed: Some(7),
            compute_logprobs: false,
            prompt_lookup_draft: 4,
        };
        let mut rng2 = init_rng(cfg_k1.seed).unwrap();
        assert_eq!(sample_next_token(&logits, &cfg_k1, &mut rng2), 1);
    }

    #[test]
    fn qwen4_recommended_matches_thinking_and_non_thinking_presets() {
        for effort in [
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::XHigh,
        ] {
            let cfg = SamplingConfig::qwen4_recommended(effort);
            assert_eq!(cfg.temperature, 1.0);
            assert_eq!(cfg.top_k, 20);
            assert_eq!(cfg.top_p, 0.95);
            assert_eq!(cfg.presence_penalty, 0.0);
            assert!(cfg.abort_on_loop);
        }
        let off = SamplingConfig::qwen4_recommended(ReasoningEffort::Off);
        assert_eq!(off.temperature, 0.7);
        assert_eq!(off.top_k, 20);
        assert_eq!(off.top_p, 0.80);
        assert_eq!(off.presence_penalty, 1.5);
        assert!(off.abort_on_loop);

        let def_high = SamplingConfig::qwen4_with_temperature(ReasoningEffort::High, None);
        assert_eq!(def_high.temperature, 1.0);
        assert_eq!(def_high.top_p, 0.95);
        assert_eq!(def_high.top_k, 20);
        assert_eq!(def_high.presence_penalty, 0.0);
        assert!(def_high.abort_on_loop);

        let greedy = SamplingConfig::qwen4_with_temperature(ReasoningEffort::High, Some(0.0));
        assert_eq!(greedy.temperature, 0.0);
        assert_eq!(greedy.top_k, 0);
        assert_eq!(greedy.top_p, 1.0);
        assert_eq!(greedy.presence_penalty, 0.0);
        assert!(!greedy.abort_on_loop);

        let custom = SamplingConfig::qwen4_with_temperature(ReasoningEffort::Off, Some(0.5));
        assert_eq!(custom.temperature, 0.5);
        assert_eq!(custom.top_k, 20);
        assert_eq!(custom.top_p, 0.80);
        assert_eq!(custom.presence_penalty, 1.5);
        assert!(custom.abort_on_loop);
    }

    #[test]
    fn presence_penalty_penalizes_seen_tokens() {
        let logits = [5.0_f32, 4.0];
        let seen = [0u32];
        let mut cands = Vec::new();

        let no_pen = SamplingConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            presence_penalty: 0.0,
            abort_on_loop: false,
            seed: Some(1),
            compute_logprobs: false,
            prompt_lookup_draft: 4,
        };
        let mut rng1 = init_rng(no_pen.seed).unwrap();
        assert_eq!(
            sample_next_token_inner(&logits, &no_pen, &seen, &mut rng1, &mut cands),
            0
        );

        let with_pen = SamplingConfig {
            presence_penalty: 2.0,
            ..no_pen
        };
        let mut rng2 = init_rng(with_pen.seed).unwrap();
        assert_eq!(
            sample_next_token_inner(&logits, &with_pen, &seen, &mut rng2, &mut cands),
            1
        );
    }

    #[test]
    fn should_abort_loop_detects_single_multi_and_long_ngram_cycles() {
        assert!(!should_abort_loop(&vec![7u32; 127]));
        let unique: Vec<u32> = (0..200).collect();
        assert!(!should_abort_loop(&unique));

        let mut single_rep: Vec<u32> = (0..120).collect();
        single_rep.extend(std::iter::repeat_n(999, 24));
        assert!(should_abort_loop(&single_rep));

        let mut float_zeros: Vec<u32> = (0..116).collect();
        float_zeros.extend(std::iter::repeat_n(0, 14));
        assert_eq!(float_zeros.len(), 130);
        assert!(!should_abort_loop(&float_zeros));

        let mut pair_rep_22: Vec<u32> = (0..110).collect();
        for _ in 0..11 {
            pair_rep_22.extend([800, 801]);
        }
        assert!(!should_abort_loop(&pair_rep_22));

        let mut pair_rep_24: Vec<u32> = (0..110).collect();
        for _ in 0..12 {
            pair_rep_24.extend([800, 801]);
        }
        assert!(should_abort_loop(&pair_rep_24));

        let mut period10: Vec<u32> = (0..100).collect();
        for _ in 0..6 {
            period10.extend(1000..1010);
        }
        assert!(should_abort_loop(&period10));

        let phrase: Vec<u32> = (2000..2035).collect();
        let long_ngram: Vec<u32> = phrase.iter().copied().cycle().take(192).collect();
        assert!(should_abort_loop(&long_ngram));

        let mut wide_loop = Vec::new();
        for rep in 0..5u32 {
            wide_loop.extend((0..8).map(|j| 9000 + rep * 100 + j));
            wide_loop.extend(3000..3142);
        }
        assert_eq!(wide_loop.len(), 750);
        assert!(should_abort_loop(&wide_loop));

        let mut legit_edit = Vec::new();
        let code_block: Vec<u32> = (4000..4200).collect();
        legit_edit.extend(&code_block);
        legit_edit.extend(5000..5056);
        legit_edit.extend(&code_block);
        legit_edit.extend(5100..5156);
        legit_edit.extend(&code_block);
        legit_edit.extend(5200..5256);
        assert_eq!(legit_edit.len(), 768);
        assert!(!should_abort_loop(&legit_edit));
    }

    #[test]
    fn prompt_lookup_index_uses_latest_match_no_self_match_and_stops_at_eos() {
        let mut idx =
            PromptLookupIndex::from_tokens(&[1, 2, 3, 4, 10, 11, 12, 1, 2, 3, 4, 20, 21, 99, 22]);
        let mut draft = Vec::new();
        idx.push_and_draft_with(1, 4, |d| d != 99 && d != 200, &mut draft);
        assert!(draft.is_empty());
        idx.push_and_draft_with(2, 4, |d| d != 99 && d != 200, &mut draft);
        assert!(draft.is_empty());
        idx.push_and_draft_with(3, 4, |d| d != 99 && d != 200, &mut draft);
        assert!(draft.is_empty());
        // Matches the latest occurrence of [1,2,3,4] -> [20, 21, 99, 22], stops before EOS 99.
        idx.push_and_draft_with(4, 4, |d| d != 99 && d != 200, &mut draft);
        assert_eq!(draft, vec![20, 21]);

        // Stops before OOV token 200 as well.
        let mut oov_idx = PromptLookupIndex::from_tokens(&[7, 8, 9, 10, 11, 200, 12, 7, 8, 9]);
        oov_idx.push_and_draft_with(10, 4, |d| d != 200, &mut draft);
        assert_eq!(draft, vec![11]);

        // A 4-gram appearing for the first time never self-matches.
        let mut fresh = PromptLookupIndex::from_tokens(&[50, 51, 52]);
        fresh.push_and_draft_with(53, 4, |_| true, &mut draft);
        assert!(draft.is_empty());
    }

    #[test]
    fn prompt_lookup_index_truncate_rebuilds_latest_pos_cleanly() {
        let prefix = [1, 2, 3, 4, 10, 11, 12];
        let mut idx = PromptLookupIndex::from_tokens(&prefix);
        assert_eq!(idx.len(), prefix.len());

        // Push a failed turn that overwrites [1,2,3,4] and adds a new 4-gram [90,91,92,93]
        idx.push_slice(&[1, 2, 3, 4, 99, 98, 90, 91, 92, 93, 77, 78]);
        assert_eq!(idx.len(), prefix.len() + 12);

        // Truncate beyond current length is a no-op
        idx.truncate(idx.len() + 5);
        assert_eq!(idx.len(), prefix.len() + 12);

        // Truncate back to prefix length: earlier [1,2,3,4] -> [10,11,12] is restored,
        // and [90,91,92,93] from the discarded tail is gone.
        idx.truncate(prefix.len());
        assert_eq!(idx.len(), prefix.len());

        let mut draft = Vec::new();
        for &t in &[90, 91, 92, 93] {
            idx.push_and_draft_with(t, 4, |_| true, &mut draft);
        }
        assert!(draft.is_empty(), "discarded 4-gram must not draft: {draft:?}");

        idx.truncate(prefix.len());
        let mut fresh = PromptLookupIndex::from_tokens(&prefix);
        let mut fresh_draft = Vec::new();
        for &t in &[1, 2, 3, 4] {
            idx.push_and_draft_with(t, 4, |_| true, &mut draft);
            fresh.push_and_draft_with(t, 4, |_| true, &mut fresh_draft);
            assert_eq!(draft, fresh_draft);
        }
        assert_eq!(draft, vec![10, 11, 12, 1]);

        // Truncating below PLD_MIN_NGRAM clears indexed entries completely
        idx.truncate(3);
        assert_eq!(idx.len(), 3);
        idx.push_and_draft_with(4, 4, |_| true, &mut draft);
        assert!(draft.is_empty());
    }

    #[test]
    fn prompt_lookup_multi_order_adaptive_horizon_and_lazy_hashing() {
        // 1. Lazy indexing: max_draft == 0 does ZERO hashing / table inserts.
        let mut lazy = PromptLookupIndex::from_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(lazy.indexed_len(), 0);
        assert_eq!(lazy.table_len(), 0);
        let mut draft = Vec::new();
        for tok in [1, 2, 3, 4] {
            lazy.push_and_draft_with(tok, 0, |_| true, &mut draft);
            assert!(draft.is_empty());
            assert_eq!(lazy.indexed_len(), 0);
            assert_eq!(lazy.table_len(), 0);
        }

        // 2. Unique 3-gram hit -> adaptive D = 2; ambiguous 3-gram -> D = 0.
        let mut idx3 = PromptLookupIndex::from_tokens(&[
            100, 101, 102, 201, 202, 203, 204, // unique [100,101,102]
            300, 301, 302, 401, 402, 403, // 1st [300,301,302]
            999, 300, 301, 302, 501, 502, // 2nd [300,301,302] -> ambiguous
        ]);
        for tok in [100, 101] {
            idx3.push_and_draft_with(tok, 6, |_| true, &mut draft);
            assert!(draft.is_empty());
        }
        idx3.push_and_draft_with(102, 6, |_| true, &mut draft);
        assert_eq!(draft, vec![201, 202], "unique 3-gram must draft D=2");

        // Ambiguous 3-gram [300, 301, 302] preceded by novel token 888 must NOT draft at order 3.
        for tok in [888, 300, 301, 302] {
            idx3.push_and_draft_with(tok, 6, |_| true, &mut draft);
        }
        assert!(draft.is_empty(), "ambiguous 3-gram must not draft: {draft:?}");

        // 3. Longest-context 8->6->4 match beats a more recent shorter match & adapts horizon D=6 vs D=4.
        let mut multi = PromptLookupIndex::from_tokens(&[
            // Earlier 8-gram: [10, 11, 12, 13, 14, 15, 16, 17] -> [70, 71, 72, 73, 74, 75, 76, 77]
            10, 11, 12, 13, 14, 15, 16, 17, 70, 71, 72, 73, 74, 75, 76, 77,
            // Later shorter 4-gram sharing the same trailing 3-gram [15, 16, 17] -> [80, 81, 82, 83, 84, 85]
            99, 14, 15, 16, 17, 80, 81, 82, 83, 84, 85,
        ]);
        for tok in [10, 11, 12, 13, 14, 15, 16] {
            multi.push_and_draft_with(tok, 6, |_| true, &mut draft);
        }
        // Completing [10..=17] matches the earlier 8-gram (len=8 >= 6 -> D=6!), NOT the later 4-gram!
        multi.push_and_draft_with(17, 6, |_| true, &mut draft);
        assert_eq!(
            draft,
            vec![70, 71, 72, 73, 74, 75],
            "8-gram hit must beat later 4-gram and draft D=6"
        );

        // Now match ONLY 4-gram [99, 14, 15, 16, 17] -> wait: 5-gram [99, 14, 15, 16, 17] -> D=4!
        for tok in [555, 99, 14, 15, 16] {
            multi.push_and_draft_with(tok, 6, |_| true, &mut draft);
        }
        multi.push_and_draft_with(17, 6, |_| true, &mut draft);
        assert_eq!(
            draft,
            vec![80, 81, 82, 83],
            "4-5 gram hit must draft D=4"
        );
    }

    #[test]
    fn verify_draft_token_matches_target_distribution_losslessly() {
        let logits = [0.2_f32, 1.5, -0.3, 0.8];
        let mut cands = Vec::new();
        let greedy = SamplingConfig {
            prompt_lookup_draft: 4,
            ..SamplingConfig::greedy()
        };
        let mut rng = init_rng(Some(42)).unwrap();
        assert_eq!(
            verify_draft_token(&logits, 1, &greedy, &[], &mut rng, &mut cands),
            (1, true)
        );
        assert_eq!(
            verify_draft_token(&logits, 0, &greedy, &[], &mut rng, &mut cands),
            (1, false)
        );

        let stoch = SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 0.0,
            abort_on_loop: false,
            seed: Some(77),
            compute_logprobs: false,
            prompt_lookup_draft: 4,
        };
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = logits.iter().map(|&v| ((v - max_l) as f64).exp()).collect();
        let sum_exp: f64 = exps.iter().sum();
        let expected: Vec<f64> = exps.iter().map(|&e| e / sum_exp).collect();

        let trials = 80_000usize;
        for (draft_tok, label) in [(0u32, "low"), (1u32, "high"), (3u32, "mid")] {
            let mut rng_s = init_rng(Some(1000 + draft_tok as u64)).unwrap();
            let mut counts = [0usize; 4];
            let mut accepted = 0usize;
            for _ in 0..trials {
                let (tok, acc) =
                    verify_draft_token(&logits, draft_tok, &stoch, &[], &mut rng_s, &mut cands);
                counts[tok as usize] += 1;
                if acc {
                    accepted += 1;
                }
            }
            for i in 0..4 {
                let emp = counts[i] as f64 / trials as f64;
                assert!(
                    (emp - expected[i]).abs() < 0.01,
                    "draft={label} tok={i} emp={emp:.4} expected={:.4}",
                    expected[i]
                );
            }
            let emp_acc = accepted as f64 / trials as f64;
            assert!(
                (emp_acc - expected[draft_tok as usize]).abs() < 0.01,
                "draft={label} emp_acc={emp_acc:.4} expected={:.4}",
                expected[draft_tok as usize]
            );
        }

        // Exact edge cases: p_d = 0 and p_d = 1
        let zero_logits = [10.0_f32, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let mut rng_e = init_rng(Some(9)).unwrap();
        assert_eq!(
            verify_draft_token(&zero_logits, 1, &stoch, &[], &mut rng_e, &mut cands),
            (0, false)
        );
        assert_eq!(
            verify_draft_token(&zero_logits, 0, &stoch, &[], &mut rng_e, &mut cands),
            (0, true)
        );
    }

    fn reference_target_dist(
        logits: &[f32],
        cfg: &SamplingConfig,
        seen_ids: &[u32],
    ) -> (Option<u32>, Vec<(u32, f32)>) {
        if logits.is_empty() {
            return (Some(0), Vec::new());
        }
        let apply_presence = !seen_ids.is_empty()
            && cfg.presence_penalty.is_finite()
            && cfg.presence_penalty != 0.0;
        let is_seen = |i: usize| seen_ids.binary_search(&(i as u32)).is_ok();
        if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
            if !apply_presence {
                return (Some(argmax_first(logits)), Vec::new());
            }
            let mut best: Option<(u32, f32)> = None;
            for (i, &v) in logits.iter().enumerate() {
                let eff = if is_seen(i) {
                    v - cfg.presence_penalty
                } else {
                    v
                };
                if eff.is_finite()
                    && best.is_none_or(|b| cand_is_better((i as u32, eff), b))
                {
                    best = Some((i as u32, eff));
                }
            }
            return (Some(best.map_or(0, |(id, _)| id)), Vec::new());
        }

        let mut cands = Vec::new();
        for (i, &v) in logits.iter().enumerate() {
            let eff = if apply_presence && is_seen(i) {
                v - cfg.presence_penalty
            } else {
                v
            };
            if eff.is_finite() {
                cands.push((i as u32, eff));
            }
        }
        if cands.is_empty() {
            return (Some(0), Vec::new());
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if cfg.top_k > 0 && cfg.top_k < cands.len() {
            cands.truncate(cfg.top_k);
        }
        let max_raw = cands[0].1;
        let mut sum = 0.0_f32;
        for (_, val) in cands.iter_mut() {
            *val = ((*val - max_raw) / cfg.temperature).exp();
            sum += *val;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return (Some(cands[0].0), Vec::new());
        }
        let inv_sum = sum.recip();
        for (_, val) in cands.iter_mut() {
            *val *= inv_sum;
        }
        let kept_len = if cfg.top_p < 1.0 {
            let mut cum = 0.0_f32;
            let mut n = 0usize;
            for &(_, p) in cands.iter() {
                cum += p;
                n += 1;
                if cum >= cfg.top_p {
                    break;
                }
            }
            n.max(1)
        } else {
            cands.len()
        };
        cands.truncate(kept_len);
        let kept_sum: f32 = cands.iter().map(|&(_, p)| p).sum();
        if !kept_sum.is_finite() || kept_sum <= 0.0 {
            return (Some(cands[0].0), Vec::new());
        }
        let inv_kept_sum = kept_sum.recip();
        for (_, p) in cands.iter_mut() {
            *p *= inv_kept_sum;
        }
        (None, cands)
    }

    fn reference_sample(
        logits: &[f32],
        cfg: &SamplingConfig,
        seen_ids: &[u32],
        rng_state: &mut u64,
    ) -> u32 {
        match reference_target_dist(logits, cfg, seen_ids) {
            (Some(tok), _) => tok,
            (None, kept) => {
                let target = uniform_f32(rng_state);
                let mut acc = 0.0_f32;
                for &(tok, p) in &kept {
                    acc += p;
                    if acc >= target {
                        return tok;
                    }
                }
                kept[kept.len() - 1].0
            }
        }
    }

    #[test]
    fn fast_topk_avx512_and_scalar_match_reference_across_edge_cases() {
        let mut s = 0xDEAD_BEEF_1234_5678u64;
        let mut rand_f32 = || -> f32 {
            let u = uniform_f32(&mut s);
            (u - 0.5) * 20.0
        };

        let vocab_sizes = [1usize, 7, 15, 16, 17, 63, 64, 65, 131, 517, 4099];
        let configs = [
            SamplingConfig::greedy(),
            SamplingConfig::qwen4_recommended(ReasoningEffort::High),
            SamplingConfig::qwen4_recommended(ReasoningEffort::Off),
            SamplingConfig {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.80,
                presence_penalty: -1.5,
                abort_on_loop: false,
                seed: Some(7),
                compute_logprobs: false,
                prompt_lookup_draft: 0,
            },
            SamplingConfig {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                presence_penalty: 1.5,
                abort_on_loop: false,
                seed: Some(7),
                compute_logprobs: false,
                prompt_lookup_draft: 0,
            },
            SamplingConfig {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                presence_penalty: -2.0,
                abort_on_loop: false,
                seed: Some(7),
                compute_logprobs: false,
                prompt_lookup_draft: 0,
            },
            SamplingConfig {
                temperature: 0.8,
                top_k: 0,
                top_p: 0.9,
                presence_penalty: 1.5,
                abort_on_loop: false,
                seed: Some(7),
                compute_logprobs: false,
                prompt_lookup_draft: 0,
            },
            SamplingConfig {
                temperature: 0.8,
                top_k: 1,
                top_p: 1.0,
                presence_penalty: 1.5,
                abort_on_loop: false,
                seed: Some(7),
                compute_logprobs: false,
                prompt_lookup_draft: 0,
            },
            SamplingConfig {
                temperature: 0.8,
                top_k: 300,
                top_p: 0.95,
                presence_penalty: 1.5,
                abort_on_loop: false,
                seed: Some(7),
                compute_logprobs: false,
                prompt_lookup_draft: 0,
            },
        ];

        let mut cands = Vec::new();
        for &n in &vocab_sizes {
            let mut logits: Vec<f32> = (0..n).map(|_| rand_f32()).collect();
            // Inject ties, negative/infinite/NaN values, and -0.0 / +0.0 across chunk boundaries.
            if n >= 7 {
                logits[0] = f32::NAN;
                logits[1] = f32::INFINITY;
                logits[2] = f32::NEG_INFINITY;
                logits[3] = -0.0;
                logits[4] = 0.0;
                logits[5] = 9.5;
                logits[6] = 9.5;
            }
            if n >= 70 {
                logits[63] = 9.5;
                logits[64] = f32::NAN;
                logits[65] = f32::NEG_INFINITY;
                logits[66] = 12.25;
                logits[n - 1] = 12.25;
            }

            let mut seen_ids = Vec::new();
            for &cand in &[0u32, 3, 5, 6, 15, 16, 63, 66, (n - 1) as u32] {
                if (cand as usize) < n {
                    mark_seen_local(&mut seen_ids, cand);
                }
            }
            // Duplicate insert must remain deduplicated and sorted.
            if !seen_ids.is_empty() {
                let dup = seen_ids[0];
                let prev_len = seen_ids.len();
                mark_seen_local(&mut seen_ids, dup);
                assert_eq!(seen_ids.len(), prev_len);
            }

            for cfg in &configs {
                let (ref_single, ref_probs) = reference_target_dist(&logits, cfg, &seen_ids);
                match compute_target_dist(&logits, cfg, &seen_ids, &mut cands) {
                    TargetDist::Single(tok) => {
                        assert_eq!(
                            ref_single,
                            Some(tok),
                            "single mismatch n={n} cfg={cfg:?}"
                        );
                    }
                    TargetDist::Probs(kept_len) => {
                        assert!(ref_single.is_none(), "expected Probs for n={n} cfg={cfg:?}");
                        let got = &cands[..kept_len];
                        assert_eq!(got.len(), ref_probs.len(), "len mismatch n={n} cfg={cfg:?}");
                        for (&(gt, gp), &(rt, rp)) in got.iter().zip(ref_probs.iter()) {
                            assert_eq!(gt, rt, "id mismatch n={n} cfg={cfg:?}");
                            assert!(
                                (gp - rp).abs() < 1e-6,
                                "prob diff n={n} cfg={cfg:?} tok={gt}: got={gp} ref={rp}"
                            );
                        }
                    }
                }

                // Seeded sampling must match reference bit-for-bit (same token and RNG state).
                let mut rng_fast = init_rng(Some(1000 + n as u64)).unwrap();
                let mut rng_ref = init_rng(Some(1000 + n as u64)).unwrap();
                for _ in 0..8 {
                    let t_fast = sample_next_token_inner(
                        &logits,
                        cfg,
                        &seen_ids,
                        &mut rng_fast,
                        &mut cands,
                    );
                    let t_ref = reference_sample(&logits, cfg, &seen_ids, &mut rng_ref);
                    assert_eq!(t_fast, t_ref, "seeded token mismatch n={n} cfg={cfg:?}");
                    assert_eq!(rng_fast, rng_ref, "rng state diverged n={n} cfg={cfg:?}");
                }

                // Directly cross-check AVX-512 top-K scan vs scalar top-K scan.
                #[cfg(target_arch = "x86_64")]
                if cfg.top_k > 0
                    && cfg.top_k <= TOPK_HEAP_LIMIT
                    && std::arch::is_x86_feature_detected!("avx512f")
                {
                    let apply_presence = !seen_ids.is_empty()
                        && cfg.presence_penalty.is_finite()
                        && cfg.presence_penalty != 0.0;
                    let ctx = TopkScanCtx {
                        k: cfg.top_k,
                        seen_local_ids: &seen_ids,
                        presence_penalty: cfg.presence_penalty,
                        apply_presence,
                        neg_penalty: apply_presence && cfg.presence_penalty < 0.0,
                    };
                    let mut sc = Vec::new();
                    let mut avx = Vec::new();
                    topk_scan_scalar(&logits, ctx, &mut sc);
                    unsafe { topk_scan_avx512(&logits, ctx, &mut avx) };
                    sc.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    avx.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    assert_eq!(avx.len(), sc.len(), "avx512 vs scalar len n={n} cfg={cfg:?}");
                    for (a, b) in avx.iter().zip(sc.iter()) {
                        assert_eq!(a.0, b.0);
                        assert_eq!(a.1.to_bits(), b.1.to_bits());
                    }
                }
            }
        }

        // All-negative, all-non-finite, and -0.0/+0.0 tie edge cases.
        let cfg_k20 = SamplingConfig::qwen4_recommended(ReasoningEffort::Off);
        let all_neg = vec![-1000.0_f32; 73];
        let mut rng_a = init_rng(Some(42)).unwrap();
        let mut rng_b = init_rng(Some(42)).unwrap();
        assert_eq!(
            sample_next_token_inner(&all_neg, &cfg_k20, &[0, 1, 2], &mut rng_a, &mut cands),
            reference_sample(&all_neg, &cfg_k20, &[0, 1, 2], &mut rng_b)
        );

        let all_bad = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let mut rng_c = init_rng(Some(42)).unwrap();
        assert_eq!(
            sample_next_token_inner(&all_bad, &cfg_k20, &[], &mut rng_c, &mut cands),
            0
        );

        let mut neg_zeros = vec![-0.0_f32; 70];
        neg_zeros[67] = 0.0_f32;
        let cfg_k2 = SamplingConfig {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            presence_penalty: 0.0,
            abort_on_loop: false,
            seed: Some(9),
            compute_logprobs: false,
            prompt_lookup_draft: 0,
        };
        let (_, ref_p) = reference_target_dist(&neg_zeros, &cfg_k2, &[]);
        let TargetDist::Probs(klen) = compute_target_dist(&neg_zeros, &cfg_k2, &[], &mut cands)
        else {
            panic!("expected Probs");
        };
        assert_eq!(klen, 2);
        assert_eq!(cands[0].0, 67);
        assert_eq!(cands[1].0, 0);
        assert_eq!(ref_p[0].0, 67);
        assert_eq!(ref_p[1].0, 0);
    }

    #[test]
    fn verify_draft_token_with_q_exact_distribution_zero_kl() {
        // Target distribution over 8 tokens, including tokens outside the truncated draft support
        // (`q == 0` for tokens 5, 6, 7, simulating Hot-32K truncation + EOS masking!).
        let logits = [2.4_f32, 1.8, 1.1, 0.5, 0.2, 1.5, -0.3, 0.9];
        let cfg = SamplingConfig {
            temperature: 0.9,
            top_k: 8,
            top_p: 0.95,
            presence_penalty: 0.4,
            abort_on_loop: false,
            seed: Some(12345),
            compute_logprobs: false,
            prompt_lookup_draft: 0,
        };
        let seen = [0u32, 5];
        let mut cands = Vec::new();
        let TargetDist::Probs(klen) = compute_target_dist(&logits, &cfg, &seen, &mut cands) else {
            panic!("expected Probs");
        };
        let mut p_exact = vec![0.0_f64; logits.len()];
        for &(tok, p) in &cands[..klen] {
            p_exact[tok as usize] = p as f64;
        }

        // Deliberately skewed sparse draft distribution `q` over subset `{0, 1, 2, 3, 4}`:
        // over-weights token 0 and 4 (`q > p`), under-weights token 1 (`q < p`), omits 5, 6, 7 (`q = 0`).
        let q_dist: Vec<(u32, f32)> = vec![(0, 0.45), (1, 0.10), (2, 0.15), (3, 0.10), (4, 0.20)];

        // 1. Exact analytic check: `P(emit x) = sum_d q(d) * P(emit x | d)` must equal `p(x)` identically.
        let mut analytic_emit = vec![0.0_f64; logits.len()];
        let mut res_weights = vec![0.0_f64; logits.len()];
        let mut res_sum = 0.0_f64;
        for tok in 0..logits.len() {
            let q_t = q_dist
                .iter()
                .find(|&&(id, _)| id as usize == tok)
                .map_or(0.0_f64, |&(_, q)| q as f64);
            let r = (p_exact[tok] - q_t).max(0.0);
            res_weights[tok] = r;
            res_sum += r;
        }
        for &(d, q_d_f32) in &q_dist {
            let q_d = q_d_f32 as f64;
            let p_d = p_exact[d as usize];
            let acc = (p_d / q_d).min(1.0);
            analytic_emit[d as usize] += q_d * acc;
            let rej = 1.0 - acc;
            for tok in 0..logits.len() {
                analytic_emit[tok] += q_d * rej * (res_weights[tok] / res_sum);
            }
        }
        for tok in 0..logits.len() {
            assert!(
                (analytic_emit[tok] - p_exact[tok]).abs() < 1e-6,
                "analytic emit prob mismatch at tok={tok}: got {} vs exact {}",
                analytic_emit[tok],
                p_exact[tok]
            );
        }

        // 2. Monte Carlo check exercising `verify_draft_token_with_q` directly (200k draws).
        let n_trials = 200_000usize;
        let mut counts = vec![0usize; logits.len()];
        let mut rng = init_rng(Some(0xC0FF_EE42)).unwrap();
        let mut accepted_cnt = 0usize;
        for _ in 0..n_trials {
            let u_d = uniform_f32(&mut rng);
            let mut acc = 0.0_f32;
            let mut d_local = q_dist[q_dist.len() - 1].0;
            for &(id, q) in &q_dist {
                acc += q;
                if acc >= u_d {
                    d_local = id;
                    break;
                }
            }
            let (chosen, acc_flag) = verify_draft_token_with_q(
                &logits,
                d_local,
                Some(&q_dist),
                &cfg,
                &seen,
                &mut rng,
                &mut cands,
            );
            counts[chosen as usize] += 1;
            if acc_flag {
                accepted_cnt += 1;
            }
        }
        let mut kl = 0.0_f64;
        for tok in 0..logits.len() {
            let emp = (counts[tok] as f64) / (n_trials as f64);
            let diff = (emp - p_exact[tok]).abs();
            assert!(
                diff < 0.005,
                "Monte Carlo mismatch at tok={tok}: emp={emp:.5} exact={:.5} diff={diff:.5}",
                p_exact[tok]
            );
            if p_exact[tok] > 1e-9 && emp > 1e-9 {
                kl += p_exact[tok] * (p_exact[tok] / emp).ln();
            }
        }
        assert!(kl < 5e-4, "empirical KL divergence too high: {kl:.6}");
        assert!(accepted_cnt > 0 && accepted_cnt < n_trials);

        // 3. Greedy mode with `q_probs: Some(..)` stays 100% exact argmax match.
        let greedy = SamplingConfig::greedy();
        let expect_argmax = argmax_first(&logits);
        let (tok_match, acc_match) = verify_draft_token_with_q(
            &logits,
            expect_argmax,
            Some(&q_dist),
            &greedy,
            &[],
            &mut rng,
            &mut cands,
        );
        assert_eq!(tok_match, expect_argmax);
        assert!(acc_match);
        let wrong = (expect_argmax + 1) % (logits.len() as u32);
        let (tok_miss, acc_miss) = verify_draft_token_with_q(
            &logits,
            wrong,
            Some(&q_dist),
            &greedy,
            &[],
            &mut rng,
            &mut cands,
        );
        assert_eq!(tok_miss, expect_argmax);
        assert!(!acc_miss);

        // 4. Fused M5A exact top-K verifier matches full-logits verifier identically for every RNG draw.
        let mut sorted_topk: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let p = if seen.contains(&(i as u32)) {
                    v - cfg.presence_penalty
                } else {
                    v
                };
                (i as u32, p)
            })
            .collect();
        sorted_topk.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        sorted_topk.truncate(cfg.top_k);
        let mut rng_full = init_rng(Some(9999)).unwrap();
        let mut rng_topk = init_rng(Some(9999)).unwrap();
        for trial in 0..256u32 {
            let d = trial % (logits.len() as u32);
            let a = verify_draft_token_with_q(
                &logits,
                d,
                Some(&q_dist),
                &cfg,
                &seen,
                &mut rng_full,
                &mut cands,
            );
            let b = verify_draft_token_from_topk_with_q(
                &sorted_topk,
                d,
                Some(&q_dist),
                &cfg,
                &mut rng_topk,
                &mut cands,
            );
            assert_eq!(a, b, "M5A top-K Leviathan verify must match full-logits bit-for-bit");
            assert_eq!(rng_full, rng_topk);
        }
    }
}
