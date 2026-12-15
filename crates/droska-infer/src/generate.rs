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

/// Select the next token ID from `logits` using greedy argmax or top-k/top-p sampling.
pub fn sample_next_token(logits: &[f32], cfg: &SamplingConfig, rng_state: &mut u64) -> u32 {
    if cfg.temperature <= 0.0 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_id = idx as u32;
            }
        }
        return best_id;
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
        for &tok in &token_ids[..token_ids.len() - 1] {
            let _ = self.model.forward_hidden(&mut self.cache, tok);
        }
        let logits = self
            .model
            .forward_logits(&mut self.cache, token_ids[token_ids.len() - 1]);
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
        let mut pending_bytes = Vec::new();
        let mut full_text = String::new();
        let mut stop_token = None;

        let decode_start = Instant::now();
        for step in 0..max_new_tokens {
            let next_id = sample_next_token(&logits, sampling, &mut self.rng_state);
            if self.model.gen_config.eos_token_ids.contains(&next_id) {
                let _ = self.model.forward_hidden(&mut self.cache, next_id);
                self.total_tokens += 1;
                stop_token = Some(next_id);
                break;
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
                logits = self.model.forward_logits(&mut self.cache, next_id);
            } else {
                let _ = self.model.forward_hidden(&mut self.cache, next_id);
            }
        }
        flush_utf8_tail(&pending_bytes, &mut full_text, &mut on_chunk);
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

        Ok(TurnOutput {
            generated_ids,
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
    for &tok in &prompt_tokens[..prompt_tokens.len() - 1] {
        let _ = model.forward_hidden(cache, tok);
    }
    let mut logits = model.forward_logits(cache, prompt_tokens[prompt_tokens.len() - 1]);
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

    let mut generated_ids = Vec::with_capacity(max_new_tokens);
    let mut pending_bytes = Vec::new();
    let mut full_text = String::new();

    let decode_start = Instant::now();
    for step in 0..max_new_tokens {
        let next_id = sample_next_token(&logits, sampling, &mut rng_state);
        if model.gen_config.eos_token_ids.contains(&next_id) {
            break;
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
            logits = model.forward_logits(cache, next_id);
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
        text: full_text,
    })
}
