use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::error::InferError;
use crate::hebbian::HebbianDownAdapter;
use crate::model::{DecodeCache, DecodeCacheCheckpoint, Qwen4Model};
use crate::tokenizer::{Qwen4Tokenizer, ReasoningEffort};

pub(crate) const PLD_NGRAM: usize = 4;
pub(crate) const DEFAULT_PLD_DRAFT_TOKENS: usize = 0;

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

pub(crate) struct PromptLookupIndex {
    tokens: Vec<u32>,
    latest_pos: HashMap<[u32; PLD_NGRAM], usize>,
}

impl PromptLookupIndex {
    pub(crate) fn from_tokens(initial: &[u32]) -> Self {
        let mut idx = Self {
            tokens: Vec::with_capacity(initial.len()),
            latest_pos: HashMap::new(),
        };
        idx.push_slice(initial);
        idx
    }

    pub(crate) fn len(&self) -> usize {
        self.tokens.len()
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        if len >= self.tokens.len() {
            return;
        }
        self.tokens.truncate(len);
        self.latest_pos.clear();
        for end in PLD_NGRAM..=self.tokens.len() {
            let key = [
                self.tokens[end - 4],
                self.tokens[end - 3],
                self.tokens[end - 2],
                self.tokens[end - 1],
            ];
            self.latest_pos.insert(key, end);
        }
    }

    pub(crate) fn push_slice(&mut self, slice: &[u32]) {
        for &tok in slice {
            self.push(tok);
        }
    }

    pub(crate) fn push(&mut self, tok: u32) {
        self.tokens.push(tok);
        let len = self.tokens.len();
        if len >= PLD_NGRAM {
            let key = [
                self.tokens[len - 4],
                self.tokens[len - 3],
                self.tokens[len - 2],
                self.tokens[len - 1],
            ];
            self.latest_pos.insert(key, len);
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
        let len = self.tokens.len();
        if len < PLD_NGRAM {
            return;
        }
        let key = [
            self.tokens[len - 4],
            self.tokens[len - 3],
            self.tokens[len - 2],
            self.tokens[len - 1],
        ];
        if max_draft > 0
            && let Some(cont_start) = self.latest_pos.get(&key).copied()
            && cont_start < len
        {
            let end = (cont_start + max_draft).min(len);
            for &d in &self.tokens[cont_start..end] {
                if !allow_draft(d) {
                    break;
                }
                out_draft.push(d);
            }
        }
        self.latest_pos.insert(key, len);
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
fn uniform_f32(rng_state: &mut u64) -> f32 {
    (((next_u64(rng_state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) as f32
}

enum TargetDist {
    Single(u32),
    Probs(usize),
}

fn compute_target_dist(
    logits: &[f32],
    cfg: &SamplingConfig,
    seen_local: &[bool],
    cands: &mut Vec<(u32, f32)>,
) -> TargetDist {
    if logits.is_empty() {
        return TargetDist::Single(0);
    }
    let apply_presence = !seen_local.is_empty()
        && cfg.presence_penalty.is_finite()
        && cfg.presence_penalty != 0.0;
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        if !apply_presence {
            return TargetDist::Single(argmax_first(logits));
        }
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut found = false;
        for (i, &v) in logits.iter().enumerate() {
            let eff = if seen_local[i] {
                v - cfg.presence_penalty
            } else {
                v
            };
            if eff.is_finite() && (!found || eff > best_val) {
                best_val = eff;
                best_idx = i;
                found = true;
            }
        }
        return TargetDist::Single(if found { best_idx as u32 } else { 0 });
    }

    cands.clear();
    cands.reserve(logits.len().saturating_sub(cands.capacity()));
    if apply_presence {
        let mut max_raw = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            let eff = if seen_local[i] {
                v - cfg.presence_penalty
            } else {
                v
            };
            if eff.is_finite() {
                if eff > max_raw {
                    max_raw = eff;
                }
                cands.push((i as u32, eff));
            }
        }
        if !max_raw.is_finite() || cands.is_empty() {
            return TargetDist::Single(0);
        }
        let inv_temp = cfg.temperature.recip();
        for (_, val) in cands.iter_mut() {
            *val = (*val - max_raw) * inv_temp;
        }
    } else {
        let max_raw = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_raw.is_finite() {
            return TargetDist::Single(0);
        }
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() {
                cands.push((i as u32, (v - max_raw) / cfg.temperature));
            }
        }
        if cands.is_empty() {
            return TargetDist::Single(0);
        }
    }

    if cfg.top_k > 0 && cfg.top_k < cands.len() {
        let kth = cfg.top_k - 1;
        cands.select_nth_unstable_by(kth, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cands.truncate(cfg.top_k);
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_logit = cands[0].1;
    let mut sum = 0.0_f32;
    for (_, val) in cands.iter_mut() {
        *val = (*val - max_logit).exp();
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

pub(crate) fn sample_next_token_inner(
    logits: &[f32],
    cfg: &SamplingConfig,
    seen_local: &[bool],
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> u32 {
    match compute_target_dist(logits, cfg, seen_local, cands) {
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

/// Losslessly verify a single speculative draft token against the exact target distribution.
/// Returns `(chosen_local_id, accepted)`.
pub(crate) fn verify_draft_token(
    logits: &[f32],
    draft_local: u32,
    cfg: &SamplingConfig,
    seen_local: &[bool],
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> (u32, bool) {
    match compute_target_dist(logits, cfg, seen_local, cands) {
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

fn drain_valid_utf8(pending: &mut Vec<u8>, out_text: &mut String, mut on_chunk: impl FnMut(&str)) {
    loop {
        match std::str::from_utf8(pending) {
            Ok(valid) => {
                if !valid.is_empty() {
                    out_text.push_str(valid);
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
                    out_text.push_str(valid);
                    on_chunk(valid);
                    pending.drain(..up_to);
                }
                if let Some(err_len) = err.error_len() {
                    out_text.push('\u{FFFD}');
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
        let mut seen_local = if use_presence {
            vec![false; vocab]
        } else {
            Vec::new()
        };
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
        let mut scratch_hidden = vec![0.0_f32; self.model.config.hidden_size];
        let mut checkpoint = DecodeCacheCheckpoint::default();
        let mut draft_buf = Vec::new();
        let mut verify_tokens = Vec::new();
        let mut batch_logits = Vec::new();
        let mut commit_tokens = Vec::new();
        while generated_ids.len() < max_new_tokens {
            let local_id = sample_next_token_inner(
                &logits,
                sampling,
                &seen_local,
                &mut self.rng_state,
                &mut cands,
            );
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
                seen_local[local_id as usize] = true;
            }
            generated_ids.push(next_id);
            emit_token_utf8(
                self.tokenizer,
                next_id,
                &mut pending_bytes,
                &mut full_text,
                &mut on_chunk,
            )?;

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
            let remaining = max_new_tokens - generated_ids.len();
            let max_draft = if hebbian.is_none() && remaining >= 2 {
                sampling.prompt_lookup_draft.min(remaining - 1)
            } else {
                0
            };
            self.lookup
                .push_and_draft(next_id, max_draft, self.model, &mut draft_buf);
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
            self.cache.save_checkpoint(&mut checkpoint);
            verify_tokens.clear();
            verify_tokens.push(next_id);
            verify_tokens.extend_from_slice(&draft_buf);
            batch_logits.resize(verify_tokens.len() * vocab, 0.0);
            self.model
                .forward_logits_batch_into(&mut self.cache, &verify_tokens, &mut batch_logits);

            let mut all_accepted = true;
            let mut stopped = false;
            for j in 0..draft_buf.len() {
                let d_global = draft_buf[j];
                let d_local = self
                    .model
                    .map_global_to_local(d_global)
                    .expect("draft token filtered to lm_head vocab");
                let row = &batch_logits[j * vocab..(j + 1) * vocab];
                let (chosen_local, accepted) = verify_draft_token(
                    row,
                    d_local,
                    sampling,
                    &seen_local,
                    &mut self.rng_state,
                    &mut cands,
                );
                let chosen_global = self.model.map_local_to_global(chosen_local);
                if accepted {
                    draft_accepted += 1;
                    if sampling.compute_logprobs {
                        generated_logprobs
                            .push(crate::train::log_softmax_at(row, chosen_local as usize));
                    }
                    if use_presence {
                        seen_local[chosen_local as usize] = true;
                    }
                    generated_ids.push(chosen_global);
                    emit_token_utf8(
                        self.tokenizer,
                        chosen_global,
                        &mut pending_bytes,
                        &mut full_text,
                        &mut on_chunk,
                    )?;
                    self.lookup.push(chosen_global);
                    self.total_tokens += 1;
                    if sampling.abort_on_loop
                        && generated_ids.len() >= 128
                        && generated_ids.len().is_multiple_of(64)
                        && should_abort_loop(&generated_ids)
                    {
                        let im_end = self.model.gen_config.eos_token_ids[0];
                        self.cache.restore_checkpoint_swap(&mut checkpoint);
                        commit_tokens.clear();
                        commit_tokens.push(next_id);
                        commit_tokens.extend_from_slice(&draft_buf[..=j]);
                        commit_tokens.push(im_end);
                        self.model.prefill_tokens_into(
                            &mut self.cache,
                            &commit_tokens,
                            &mut scratch_hidden,
                        );
                        self.lookup.push(im_end);
                        self.total_tokens += 1;
                        aborted_loop = true;
                        stopped = true;
                        break;
                    }
                    continue;
                }

                all_accepted = false;
                if self.model.gen_config.eos_token_ids.contains(&chosen_global) {
                    self.cache.restore_checkpoint_swap(&mut checkpoint);
                    commit_tokens.clear();
                    commit_tokens.push(next_id);
                    commit_tokens.extend_from_slice(&draft_buf[..j]);
                    commit_tokens.push(chosen_global);
                    self.model.prefill_tokens_into(
                        &mut self.cache,
                        &commit_tokens,
                        &mut scratch_hidden,
                    );
                    self.lookup.push(chosen_global);
                    self.total_tokens += 1;
                    stop_token = Some(chosen_global);
                    stopped = true;
                    break;
                }
                if sampling.compute_logprobs {
                    generated_logprobs
                        .push(crate::train::log_softmax_at(row, chosen_local as usize));
                }
                if use_presence {
                    seen_local[chosen_local as usize] = true;
                }
                generated_ids.push(chosen_global);
                emit_token_utf8(
                    self.tokenizer,
                    chosen_global,
                    &mut pending_bytes,
                    &mut full_text,
                    &mut on_chunk,
                )?;
                self.lookup.push(chosen_global);
                self.total_tokens += 1;

                self.cache.restore_checkpoint_swap(&mut checkpoint);
                commit_tokens.clear();
                commit_tokens.push(next_id);
                commit_tokens.extend_from_slice(&draft_buf[..j]);
                commit_tokens.push(chosen_global);
                if sampling.abort_on_loop
                    && generated_ids.len() >= 128
                    && generated_ids.len().is_multiple_of(64)
                    && should_abort_loop(&generated_ids)
                {
                    let im_end = self.model.gen_config.eos_token_ids[0];
                    commit_tokens.push(im_end);
                    self.model.prefill_tokens_into(
                        &mut self.cache,
                        &commit_tokens,
                        &mut scratch_hidden,
                    );
                    self.lookup.push(im_end);
                    self.total_tokens += 1;
                    aborted_loop = true;
                    stopped = true;
                } else if generated_ids.len() == max_new_tokens {
                    self.model.prefill_tokens_into(
                        &mut self.cache,
                        &commit_tokens,
                        &mut scratch_hidden,
                    );
                    stopped = true;
                } else {
                    self.model.prefill_tokens_into(
                        &mut self.cache,
                        &commit_tokens,
                        &mut scratch_hidden,
                    );
                    self.model.logits_into(&scratch_hidden, &mut logits);
                }
                break;
            }
            if stopped {
                break;
            }
            if all_accepted {
                let bonus_off = draft_buf.len() * vocab;
                logits.copy_from_slice(&batch_logits[bonus_off..bonus_off + vocab]);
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
    full_text: &mut String,
    mut on_chunk: impl FnMut(&str),
) -> Result<(), InferError> {
    let tok_bytes = tokenizer.decode_bytes(&[tok_id])?;
    pending_bytes.extend_from_slice(&tok_bytes);
    drain_valid_utf8(pending_bytes, full_text, &mut on_chunk);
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
    let mut scratch_hidden = vec![0.0_f32; model.config.hidden_size];
    let mut logits = vec![0.0_f32; model.config.lm_head_vocab_size];
    if prompt_tokens.len() > 1 {
        model.prefill_tokens_into(cache, prompt_tokens, &mut scratch_hidden);
        model.logits_into(&scratch_hidden, &mut logits);
    } else {
        model.forward_logits_into(cache, prompt_tokens[0], &mut logits);
    }
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

    let vocab = logits.len();
    let mut lookup = PromptLookupIndex::from_tokens(cache.fed_tokens());
    let mut generated_ids = Vec::with_capacity(max_new_tokens);
    let mut generated_logprobs = if sampling.compute_logprobs {
        Vec::with_capacity(max_new_tokens)
    } else {
        Vec::new()
    };
    let use_presence = sampling.presence_penalty.is_finite() && sampling.presence_penalty != 0.0;
    let mut seen_local = if use_presence {
        vec![false; vocab]
    } else {
        Vec::new()
    };
    let mut cands = Vec::new();
    let mut pending_bytes = Vec::new();
    let mut full_text = String::new();
    let mut aborted_loop = false;
    let mut draft_steps = 0usize;
    let mut draft_proposed = 0usize;
    let mut draft_accepted = 0usize;

    let decode_start = Instant::now();
    let mut checkpoint = DecodeCacheCheckpoint::default();
    let mut draft_buf = Vec::new();
    let mut verify_tokens = Vec::new();
    let mut batch_logits = Vec::new();
    let mut commit_tokens = Vec::new();
    while generated_ids.len() < max_new_tokens {
        let local_id =
            sample_next_token_inner(&logits, sampling, &seen_local, &mut rng_state, &mut cands);
        let next_id = model.map_local_to_global(local_id);
        if model.gen_config.eos_token_ids.contains(&next_id) {
            break;
        }
        if sampling.compute_logprobs {
            generated_logprobs.push(crate::train::log_softmax_at(&logits, local_id as usize));
        }
        if use_presence {
            seen_local[local_id as usize] = true;
        }
        generated_ids.push(next_id);
        emit_token_utf8(
            tokenizer,
            next_id,
            &mut pending_bytes,
            &mut full_text,
            &mut on_chunk,
        )?;
        if sampling.abort_on_loop
            && generated_ids.len() >= 128
            && generated_ids.len().is_multiple_of(64)
            && should_abort_loop(&generated_ids)
        {
            aborted_loop = true;
            break;
        }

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
        if draft_buf.is_empty() {
            model.forward_logits_into(cache, next_id, &mut logits);
            continue;
        }

        draft_steps += 1;
        draft_proposed += draft_buf.len();
        cache.save_checkpoint(&mut checkpoint);
        verify_tokens.clear();
        verify_tokens.push(next_id);
        verify_tokens.extend_from_slice(&draft_buf);
        batch_logits.resize(verify_tokens.len() * vocab, 0.0);
        model.forward_logits_batch_into(cache, &verify_tokens, &mut batch_logits);

        let mut all_accepted = true;
        let mut stopped = false;
        for j in 0..draft_buf.len() {
            let d_global = draft_buf[j];
            let d_local = model
                .map_global_to_local(d_global)
                .expect("draft token filtered to lm_head vocab");
            let row = &batch_logits[j * vocab..(j + 1) * vocab];
            let (chosen_local, accepted) = verify_draft_token(
                row,
                d_local,
                sampling,
                &seen_local,
                &mut rng_state,
                &mut cands,
            );
            let chosen_global = model.map_local_to_global(chosen_local);
            if accepted {
                draft_accepted += 1;
                if sampling.compute_logprobs {
                    generated_logprobs
                        .push(crate::train::log_softmax_at(row, chosen_local as usize));
                }
                if use_presence {
                    seen_local[chosen_local as usize] = true;
                }
                generated_ids.push(chosen_global);
                emit_token_utf8(
                    tokenizer,
                    chosen_global,
                    &mut pending_bytes,
                    &mut full_text,
                    &mut on_chunk,
                )?;
                lookup.push(chosen_global);
                if sampling.abort_on_loop
                    && generated_ids.len() >= 128
                    && generated_ids.len().is_multiple_of(64)
                    && should_abort_loop(&generated_ids)
                {
                    aborted_loop = true;
                    stopped = true;
                    break;
                }
                continue;
            }

            all_accepted = false;
            if model.gen_config.eos_token_ids.contains(&chosen_global) {
                cache.restore_checkpoint_swap(&mut checkpoint);
                stopped = true;
                break;
            }
            if sampling.compute_logprobs {
                generated_logprobs
                    .push(crate::train::log_softmax_at(row, chosen_local as usize));
            }
            if use_presence {
                seen_local[chosen_local as usize] = true;
            }
            generated_ids.push(chosen_global);
            emit_token_utf8(
                tokenizer,
                chosen_global,
                &mut pending_bytes,
                &mut full_text,
                &mut on_chunk,
            )?;
            lookup.push(chosen_global);

            cache.restore_checkpoint_swap(&mut checkpoint);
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
                commit_tokens.clear();
                commit_tokens.push(next_id);
                commit_tokens.extend_from_slice(&draft_buf[..j]);
                commit_tokens.push(chosen_global);
                model.prefill_tokens_into(cache, &commit_tokens, &mut scratch_hidden);
                model.logits_into(&scratch_hidden, &mut logits);
            }
            break;
        }
        if stopped {
            break;
        }
        if all_accepted {
            let bonus_off = draft_buf.len() * vocab;
            logits.copy_from_slice(&batch_logits[bonus_off..bonus_off + vocab]);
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
        let seen = [true, false];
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

        // Truncating below PLD_NGRAM clears latest_pos completely
        idx.truncate(3);
        assert_eq!(idx.len(), 3);
        idx.push_and_draft_with(4, 4, |_| true, &mut draft);
        assert!(draft.is_empty());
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
}
