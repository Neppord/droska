//! LoRA adapter management, binary checkpoint save/load (`DRSKLR01`), and streaming SFT / GRPO
//! training steps on [`Qwen4Model`].

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::InferError;
use crate::model::Qwen4Model;
use crate::train::{
    AdamWState, LoraLinear, MuonState, clip_grad_norm, cross_entropy_step_into,
    grpo_token_loss_and_grad,
};

const LORA_MAGIC: &[u8; 8] = b"DRSKLR01";
const LORA_VERSION: u32 = 1;
const LORA_HEADER_BYTES: u64 = 8 + 4 + 24 + 4;

/// Configuration for a [`Qwen4LoraAdapter`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f32,
    pub seed: u64,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 8,
            alpha: 16.0,
            seed: 42,
        }
    }
}

/// Trainable LoRA adapter attached to a frozen [`Qwen4Model`].
#[derive(Debug, Clone)]
pub struct Qwen4LoraAdapter {
    pub lm_head: LoraLinear,
}

impl Qwen4LoraAdapter {
    /// Initialize a zero-delta LoRA adapter matching `model`'s `lm_head` dimensions.
    pub fn new(model: &Qwen4Model, cfg: LoraConfig) -> Self {
        Self {
            lm_head: LoraLinear::new(
                model.config.hidden_size,
                model.config.lm_head_vocab_size,
                cfg.rank,
                cfg.alpha,
                cfg.seed,
            ),
        }
    }

    pub fn zero_grad(&mut self) {
        self.lm_head.zero_grad();
    }

    /// Persist adapter weights to a binary `DRSKLR01` checkpoint file on disk.
    pub fn save_to_file(&self, path: &Path) -> Result<(), InferError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(LORA_MAGIC)?;
        w.write_all(&LORA_VERSION.to_le_bytes())?;
        w.write_all(&(self.lm_head.in_dim as u64).to_le_bytes())?;
        w.write_all(&(self.lm_head.out_dim as u64).to_le_bytes())?;
        w.write_all(&(self.lm_head.rank as u64).to_le_bytes())?;
        w.write_all(&self.lm_head.scale.to_le_bytes())?;
        for &v in &self.lm_head.a {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.lm_head.b {
            w.write_all(&v.to_le_bytes())?;
        }
        w.flush()?;
        Ok(())
    }

    /// Load adapter weights from a binary `DRSKLR01` checkpoint file on disk.
    pub fn load_from_file(path: &Path) -> Result<Self, InferError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < LORA_HEADER_BYTES {
            return Err(InferError::InvalidConfig(format!(
                "LoRA checkpoint {} too small ({file_len} bytes)",
                path.display()
            )));
        }
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != LORA_MAGIC {
            return Err(InferError::InvalidConfig(format!(
                "invalid LoRA checkpoint magic in {}",
                path.display()
            )));
        }
        let mut u32_buf = [0u8; 4];
        r.read_exact(&mut u32_buf)?;
        let version = u32::from_le_bytes(u32_buf);
        if version != LORA_VERSION {
            return Err(InferError::InvalidConfig(format!(
                "unsupported LoRA checkpoint version {version}"
            )));
        }
        let mut u64_buf = [0u8; 8];
        r.read_exact(&mut u64_buf)?;
        let in_dim_u64 = u64::from_le_bytes(u64_buf);
        r.read_exact(&mut u64_buf)?;
        let out_dim_u64 = u64::from_le_bytes(u64_buf);
        r.read_exact(&mut u64_buf)?;
        let rank_u64 = u64::from_le_bytes(u64_buf);
        r.read_exact(&mut u32_buf)?;
        let scale = f32::from_le_bytes(u32_buf);

        if in_dim_u64 == 0 || out_dim_u64 == 0 || rank_u64 == 0 {
            return Err(InferError::ShapeMismatch(
                "LoRA checkpoint dimensions must all be > 0".into(),
            ));
        }
        if !scale.is_finite() {
            return Err(InferError::InvalidConfig(format!(
                "LoRA checkpoint scale must be finite, got {scale}"
            )));
        }

        let in_dim = usize::try_from(in_dim_u64)
            .map_err(|_| InferError::ShapeMismatch("LoRA in_dim exceeds usize".into()))?;
        let out_dim = usize::try_from(out_dim_u64)
            .map_err(|_| InferError::ShapeMismatch("LoRA out_dim exceeds usize".into()))?;
        let rank = usize::try_from(rank_u64)
            .map_err(|_| InferError::ShapeMismatch("LoRA rank exceeds usize".into()))?;

        let a_len = rank
            .checked_mul(in_dim)
            .ok_or_else(|| InferError::ShapeMismatch("LoRA A size overflow".into()))?;
        let b_len = out_dim
            .checked_mul(rank)
            .ok_or_else(|| InferError::ShapeMismatch("LoRA B size overflow".into()))?;
        let payload_elems = (a_len as u64)
            .checked_add(b_len as u64)
            .ok_or_else(|| InferError::ShapeMismatch("LoRA payload size overflow".into()))?;
        let expected_file_len = payload_elems
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(LORA_HEADER_BYTES))
            .ok_or_else(|| InferError::ShapeMismatch("LoRA file length overflow".into()))?;
        if file_len != expected_file_len {
            return Err(InferError::ShapeMismatch(format!(
                "LoRA checkpoint size {file_len} != expected {expected_file_len}"
            )));
        }

        let mut read_f32s = |count: usize| -> Result<Vec<f32>, InferError> {
            let mut raw = vec![0u8; count * 4];
            r.read_exact(&mut raw)?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        };
        let a = read_f32s(a_len)?;
        let b = read_f32s(b_len)?;

        Ok(Self {
            lm_head: LoraLinear {
                in_dim,
                out_dim,
                rank,
                scale,
                a,
                b,
                grad_a: vec![0.0; a_len],
                grad_b: vec![0.0; b_len],
            },
        })
    }
}

/// Optimizer bundle for [`Qwen4LoraAdapter`] (`Muon` for `A`, `AdamW` for `B`).
pub struct LoraOptimizer {
    pub opt_a: MuonState,
    pub opt_b: AdamWState,
}

impl LoraOptimizer {
    pub fn new(adapter: &Qwen4LoraAdapter) -> Self {
        Self {
            opt_a: MuonState::new(adapter.lm_head.rank, adapter.lm_head.in_dim),
            opt_b: AdamWState::new(adapter.lm_head.out_dim * adapter.lm_head.rank),
        }
    }

    pub fn step(&mut self, adapter: &mut Qwen4LoraAdapter, lr: f32, max_grad_norm: f32) -> f32 {
        let grad_norm = clip_grad_norm(
            &mut [&mut adapter.lm_head.grad_a, &mut adapter.lm_head.grad_b],
            max_grad_norm,
        );
        self.opt_a
            .step_update(&mut adapter.lm_head.a, &adapter.lm_head.grad_a, lr, 0.9, 0.0, 3);
        self.opt_b.step_update(
            &mut adapter.lm_head.b,
            &adapter.lm_head.grad_b,
            lr,
            0.9,
            0.999,
            1e-8,
            0.0,
        );
        grad_norm
    }
}

/// Run one streaming SFT forward + backward + optimizer step on `tokens` with masked `targets`.
///
/// Reuses single-token `[vocab_size]` buffers and skips `lm_head` + LoRA on `ignore_index` positions.
/// Returns `(loss, grad_norm)`.
#[allow(clippy::too_many_arguments)]
pub fn sft_step_lora(
    model: &Qwen4Model,
    adapter: &mut Qwen4LoraAdapter,
    opt: &mut LoraOptimizer,
    input_tokens: &[u32],
    targets: &[u32],
    ignore_index: u32,
    lr: f32,
    max_grad_norm: f32,
) -> (f32, f32) {
    assert_eq!(input_tokens.len(), targets.len());
    let active_count = targets.iter().filter(|&&t| t != ignore_index).count();
    if active_count == 0 {
        adapter.zero_grad();
        return (0.0, 0.0);
    }

    let vocab = model.config.lm_head_vocab_size;
    let inv_n = 1.0 / (active_count as f32);
    let mut cache = model.new_cache();
    let mut hidden = vec![0.0_f32; model.config.hidden_size];
    let mut logits = vec![0.0_f32; vocab];
    let mut d_logits = vec![0.0_f32; vocab];

    adapter.zero_grad();
    let mut total_loss = 0.0_f32;
    for (t, &tok) in input_tokens.iter().enumerate() {
        model.forward_hidden_into(&mut cache, tok, &mut hidden);
        let target = targets[t];
        if target == ignore_index {
            continue;
        }
        model.logits_into(&hidden, &mut logits);
        let h = adapter.lm_head.forward_add(&hidden, &mut logits);
        total_loss += cross_entropy_step_into(&logits, target as usize, inv_n, &mut d_logits);
        let _ = adapter.lm_head.backward(&hidden, &h, &d_logits);
    }

    let grad_norm = opt.step(adapter, lr, max_grad_norm);
    (total_loss * inv_n, grad_norm)
}

/// Run one streaming GRPO RL policy-gradient step on a single generated completion given its advantage.
///
/// Returns `(loss, grad_norm, mean_new_logprob)`.
#[allow(clippy::too_many_arguments)]
pub fn grpo_step_lora(
    model: &Qwen4Model,
    adapter: &mut Qwen4LoraAdapter,
    opt: &mut LoraOptimizer,
    prompt_tokens: &[u32],
    generated_tokens: &[u32],
    old_logprobs: &[f32],
    ref_logprobs: &[f32],
    advantage: f32,
    clip_eps: f32,
    kl_beta: f32,
    lr: f32,
    max_grad_norm: f32,
) -> (f32, f32, f32) {
    assert!(!prompt_tokens.is_empty());
    assert_eq!(generated_tokens.len(), old_logprobs.len());
    assert_eq!(generated_tokens.len(), ref_logprobs.len());
    let n = generated_tokens.len();
    if n == 0 {
        adapter.zero_grad();
        return (0.0, 0.0, 0.0);
    }

    let vocab = model.config.lm_head_vocab_size;
    let inv_n = 1.0 / (n as f32);
    let mut cache = model.new_cache();
    let mut hidden = vec![0.0_f32; model.config.hidden_size];
    for &tok in &prompt_tokens[..prompt_tokens.len() - 1] {
        model.forward_hidden_into(&mut cache, tok, &mut hidden);
    }

    let mut logits = vec![0.0_f32; vocab];
    let mut d_logits = vec![0.0_f32; vocab];
    adapter.zero_grad();

    let mut total_loss = 0.0_f32;
    let mut sum_lp = 0.0_f32;
    let mut cur_tok = prompt_tokens[prompt_tokens.len() - 1];
    for (t, &target_tok) in generated_tokens.iter().enumerate() {
        let target_idx = target_tok as usize;
        assert!(target_idx < vocab, "target {target_idx} >= vocab_size {vocab}");
        model.forward_hidden_into(&mut cache, cur_tok, &mut hidden);
        model.logits_into(&hidden, &mut logits);
        let h = adapter.lm_head.forward_add(&hidden, &mut logits);

        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0_f32;
        for (dst, &v) in d_logits.iter_mut().zip(logits.iter()) {
            let e = (v - max_v).exp();
            *dst = e;
            sum_e += e;
        }
        let lp = (logits[target_idx] - max_v) - sum_e.ln();
        let (tok_loss, tok_dlp) = grpo_token_loss_and_grad(
            lp,
            old_logprobs[t],
            ref_logprobs[t],
            advantage,
            clip_eps,
            kl_beta,
        );
        let dlp = tok_dlp * inv_n;
        let inv_s = sum_e.recip();
        for dst in d_logits.iter_mut() {
            *dst = -dlp * (*dst * inv_s);
        }
        d_logits[target_idx] += dlp;
        let _ = adapter.lm_head.backward(&hidden, &h, &d_logits);

        total_loss += tok_loss;
        sum_lp += lp;
        cur_tok = target_tok;
    }

    let grad_norm = opt.step(adapter, lr, max_grad_norm);
    (total_loss * inv_n, grad_norm, sum_lp * inv_n)
}
