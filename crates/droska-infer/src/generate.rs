use std::time::Instant;

use crate::error::InferError;
use crate::model::{DecodeCache, Qwen4Model};
use crate::tokenizer::Qwen4Tokenizer;

/// Sampling parameters controlling token selection.
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: Option<u64>,
}

impl SamplingConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: None,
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

/// Two-pass 16-lane vector max + first-index scan (avoids branch/reload in greedy argmax).
#[inline]
pub fn argmax_first(x: &[f32]) -> u32 {
    let n = x.len();
    if n <= 1 || x[0].is_nan() {
        return 0;
    }
    let mut m = [x[0]; 16];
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
    let mut mx = m[0];
    for &v in &m[1..] {
        if v > mx {
            mx = v;
        }
    }
    for &v in &x[i..] {
        if v > mx {
            mx = v;
        }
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

/// Select the next token ID from `logits` using greedy argmax or top-k/top-p sampling.
pub fn sample_next_token(logits: &[f32], cfg: &SamplingConfig, rng_state: &mut u64) -> u32 {
    if cfg.temperature <= 0.0 {
        return argmax_first(logits);
    }

    let inv_t = 1.0 / cfg.temperature;
    let mut cands: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v * inv_t))
        .collect();

    if cfg.top_k > 0 && cfg.top_k < cands.len() {
        let kth = cfg.top_k - 1;
        cands.select_nth_unstable_by(kth, |a, b| b.1.total_cmp(&a.1));
        cands.truncate(cfg.top_k);
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_logit = cands[0].1;
    let mut sum = 0.0_f32;
    for (_, val) in &mut cands {
        *val = (*val - max_logit).exp();
        sum += *val;
    }
    let inv_sum = sum.recip();
    for (_, val) in &mut cands {
        *val *= inv_sum;
    }

    let kept_len = if cfg.top_p < 1.0 {
        let mut cum = 0.0_f32;
        let mut n = 0usize;
        for &(_, p) in &cands {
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
        Ok(Self {
            model,
            tokenizer,
            cache: model.new_cache(),
            last_logits: None,
            rng_state: init_rng(seed)?,
            total_tokens: 0,
        })
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn last_logits(&self) -> Option<&[f32]> {
        self.last_logits.as_deref()
    }

    /// Prefill `token_ids` into the persistent cache and return prefill duration in milliseconds.
    pub fn append_tokens(&mut self, token_ids: &[u32]) -> Result<f64, InferError> {
        if token_ids.is_empty() {
            return Err(InferError::InvalidConfig(
                "cannot append zero tokens to session".into(),
            ));
        }
        let start = Instant::now();
        let mut scratch_hidden = vec![0.0_f32; self.model.config.hidden_size];
        for &tok in &token_ids[..token_ids.len() - 1] {
            self.model
                .forward_hidden_into(&mut self.cache, tok, &mut scratch_hidden);
        }
        let mut logits = self
            .last_logits
            .take()
            .unwrap_or_else(|| vec![0.0_f32; self.model.config.vocab_size]);
        self.model
            .forward_logits_into(&mut self.cache, token_ids[token_ids.len() - 1], &mut logits);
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
        mut on_chunk: impl FnMut(&str),
    ) -> Result<TurnOutput, InferError> {
        let mut logits = self.last_logits.take().ok_or_else(|| {
            InferError::InvalidConfig("no prompt tokens appended before generate_turn".into())
        })?;

        let mut generated_ids = Vec::with_capacity(max_new_tokens);
        let mut generated_logprobs = Vec::with_capacity(max_new_tokens);
        let mut pending_bytes = Vec::new();
        let mut full_text = String::new();
        let mut stop_token = None;

        let decode_start = Instant::now();
        let mut scratch_hidden = vec![0.0_f32; self.model.config.hidden_size];
        for step in 0..max_new_tokens {
            let next_id = sample_next_token(&logits, sampling, &mut self.rng_state);
            let logp = crate::train::log_softmax_at(&logits, next_id as usize);
            if self.model.gen_config.eos_token_ids.contains(&next_id) {
                self.model
                    .forward_hidden_into(&mut self.cache, next_id, &mut scratch_hidden);
                self.total_tokens += 1;
                stop_token = Some(next_id);
                break;
            }
            generated_ids.push(next_id);
            generated_logprobs.push(logp);
            emit_token_utf8(
                self.tokenizer,
                next_id,
                &mut pending_bytes,
                &mut full_text,
                &mut on_chunk,
            )?;

            self.total_tokens += 1;
            if step + 1 < max_new_tokens {
                self.model
                    .forward_logits_into(&mut self.cache, next_id, &mut logits);
            } else {
                self.model
                    .forward_hidden_into(&mut self.cache, next_id, &mut scratch_hidden);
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
    for &tok in &prompt_tokens[..prompt_tokens.len() - 1] {
        model.forward_hidden_into(cache, tok, &mut scratch_hidden);
    }
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    model.forward_logits_into(cache, prompt_tokens[prompt_tokens.len() - 1], &mut logits);
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

    let mut generated_ids = Vec::with_capacity(max_new_tokens);
    let mut generated_logprobs = Vec::with_capacity(max_new_tokens);
    let mut pending_bytes = Vec::new();
    let mut full_text = String::new();

    let decode_start = Instant::now();
    for step in 0..max_new_tokens {
        let next_id = sample_next_token(&logits, sampling, &mut rng_state);
        let logp = crate::train::log_softmax_at(&logits, next_id as usize);
        if model.gen_config.eos_token_ids.contains(&next_id) {
            break;
        }
        generated_ids.push(next_id);
        generated_logprobs.push(logp);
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
        generate(model, tokenizer, cache, tail, max_new_tokens, sampling, on_chunk)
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
