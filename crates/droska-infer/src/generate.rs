use std::time::Instant;

use crate::error::InferError;
use crate::hebbian::HebbianDownAdapter;
use crate::model::{DecodeCache, Qwen4Model};
use crate::tokenizer::Qwen4Tokenizer;

/// Sampling parameters controlling token selection.
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub compute_logprobs: bool,
}

impl SamplingConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: None,
            compute_logprobs: false,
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
    pub text: String,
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

/// Select the next token ID from `logits` using greedy argmax or top-k/top-p sampling, reusing `cands`.
pub fn sample_next_token_with_buf(
    logits: &[f32],
    cfg: &SamplingConfig,
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        return argmax_first(logits);
    }

    let max_raw = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_raw.is_finite() {
        return 0;
    }

    cands.clear();
    cands.reserve(logits.len().saturating_sub(cands.capacity()));
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            cands.push((i as u32, (v - max_raw) / cfg.temperature));
        }
    }
    if cands.is_empty() {
        return 0;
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
        let mut cands = Vec::new();
        let mut pending_bytes = Vec::new();
        let mut full_text = String::new();
        let mut stop_token = None;

        let decode_start = Instant::now();
        let mut scratch_hidden = vec![0.0_f32; self.model.config.hidden_size];
        for step in 0..max_new_tokens {
            let local_id =
                sample_next_token_with_buf(&logits, sampling, &mut self.rng_state, &mut cands);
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
            generated_ids.push(next_id);
            emit_token_utf8(
                self.tokenizer,
                next_id,
                &mut pending_bytes,
                &mut full_text,
                &mut on_chunk,
            )?;

            self.total_tokens += 1;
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
    let mut cands = Vec::new();
    let mut pending_bytes = Vec::new();
    let mut full_text = String::new();

    let decode_start = Instant::now();
    for step in 0..max_new_tokens {
        let local_id = sample_next_token_with_buf(&logits, sampling, &mut rng_state, &mut cands);
        let next_id = model.map_local_to_global(local_id);
        if model.gen_config.eos_token_ids.contains(&next_id) {
            break;
        }
        if sampling.compute_logprobs {
            generated_logprobs.push(crate::train::log_softmax_at(&logits, local_id as usize));
        }
        generated_ids.push(next_id);
        emit_token_utf8(
            tokenizer,
            next_id,
            &mut pending_bytes,
            &mut full_text,
            &mut on_chunk,
        )?;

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
            seed: Some(7),
            compute_logprobs: false,
        };
        let mut rng2 = init_rng(cfg_k1.seed).unwrap();
        assert_eq!(sample_next_token(&logits, &cfg_k1, &mut rng2), 1);
    }
}
