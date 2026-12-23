use std::collections::HashSet;
use std::time::Instant;

use crate::error::InferError;
use crate::hebbian::HebbianDownAdapter;
use crate::model::{DecodeCache, Qwen4Model};
use crate::tokenizer::{Qwen4Tokenizer, ReasoningEffort};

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
            },
            ReasoningEffort::Low | ReasoningEffort::High | ReasoningEffort::XHigh => Self {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                presence_penalty: 0.0,
                abort_on_loop: true,
                seed: None,
                compute_logprobs: false,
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
    pub generated_ids: Vec<u32>,
    pub generated_logprobs: Vec<f32>,
    pub aborted_loop: bool,
    pub text: String,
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

fn init_rng(seed: Option<u64>) -> Result<u64, InferError> {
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

fn sample_next_token_inner(
    logits: &[f32],
    cfg: &SamplingConfig,
    seen_local: &[bool],
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let apply_presence = !seen_local.is_empty()
        && cfg.presence_penalty.is_finite()
        && cfg.presence_penalty != 0.0;
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        if !apply_presence {
            return argmax_first(logits);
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
        return if found { best_idx as u32 } else { 0 };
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
            return 0;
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
            return 0;
        }
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() {
                cands.push((i as u32, (v - max_raw) / cfg.temperature));
            }
        }
        if cands.is_empty() {
            return 0;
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
        return cands[0].0;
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

    let kept = &cands[..kept_len];
    let kept_sum: f32 = kept.iter().map(|&(_, p)| p).sum();
    let unit = ((next_u64(rng_state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let target = (unit as f32) * kept_sum;

    let mut acc = 0.0_f32;
    for &(tok, p) in kept {
        acc += p;
        if acc >= target {
            return tok;
        }
    }
    kept[kept.len() - 1].0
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
}

/// Persistent multi-turn decode session preserving KV, GDN, and PLE states across turns.
pub struct ChatSession<'a> {
    model: &'a Qwen4Model,
    tokenizer: &'a Qwen4Tokenizer,
    cache: DecodeCache,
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
        Ok(Self {
            model,
            tokenizer,
            cache,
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
        self.append_tokens_with_hebbian(token_ids, None)
    }

    /// Prefill `token_ids` with an optional [`HebbianDownAdapter`] and return prefill duration in milliseconds.
    pub fn append_tokens_with_hebbian(
        &mut self,
        token_ids: &[u32],
        hebbian: Option<&mut HebbianDownAdapter>,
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
            }
            None => {
                if token_ids.len() > 1 {
                    self.model
                        .prefill_tokens_into(&mut self.cache, token_ids, &mut scratch_hidden);
                    self.model.logits_into(&scratch_hidden, &mut logits);
                } else {
                    self.model
                        .forward_logits_into(&mut self.cache, token_ids[0], &mut logits);
                }
            }
        }
        self.last_logits = Some(logits);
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
        self.generate_turn_with_hebbian(max_new_tokens, sampling, None, on_chunk)
    }

    /// Generate up to `max_new_tokens` applying an optional [`HebbianDownAdapter`].
    pub fn generate_turn_with_hebbian(
        &mut self,
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        mut hebbian: Option<&mut HebbianDownAdapter>,
        mut on_chunk: impl FnMut(&str),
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
            });
        }

        let mut logits = self.last_logits.take().expect("checked last_logits is Some");

        let mut generated_ids = Vec::with_capacity(max_new_tokens);
        let mut generated_logprobs = if sampling.compute_logprobs {
            Vec::with_capacity(max_new_tokens)
        } else {
            Vec::new()
        };
        let use_presence =
            sampling.presence_penalty.is_finite() && sampling.presence_penalty != 0.0;
        let mut seen_local = if use_presence {
            vec![false; logits.len()]
        } else {
            Vec::new()
        };
        let mut cands = Vec::new();
        let mut pending_bytes = Vec::new();
        let mut full_text = String::new();
        let mut stop_token = None;
        let mut aborted_loop = false;

        let decode_start = Instant::now();
        let mut scratch_hidden = vec![0.0_f32; self.model.config.hidden_size];
        for step in 0..max_new_tokens {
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
                self.total_tokens += 1;
                aborted_loop = true;
                break;
            }
            if step + 1 < max_new_tokens {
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
            } else {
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
        })
    }
}

fn emit_token_utf8(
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

    let mut generated_ids = Vec::with_capacity(max_new_tokens);
    let mut generated_logprobs = if sampling.compute_logprobs {
        Vec::with_capacity(max_new_tokens)
    } else {
        Vec::new()
    };
    let use_presence = sampling.presence_penalty.is_finite() && sampling.presence_penalty != 0.0;
    let mut seen_local = if use_presence {
        vec![false; logits.len()]
    } else {
        Vec::new()
    };
    let mut cands = Vec::new();
    let mut pending_bytes = Vec::new();
    let mut full_text = String::new();
    let mut aborted_loop = false;

    let decode_start = Instant::now();
    for step in 0..max_new_tokens {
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

        if step + 1 < max_new_tokens {
            model.forward_logits_into(cache, next_id, &mut logits);
        }
    }
    flush_utf8_tail(&pending_bytes, &mut full_text, &mut on_chunk);
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

    Ok(GenerateStats {
        prompt_tokens: prompt_tokens.len(),
        generated_tokens: generated_ids.len(),
        prefill_ms,
        decode_ms,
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
}
