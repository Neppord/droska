//! LoRA adapter management, checkpoint save/load, and SFT / GRPO training steps on [`Qwen4Model`].

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::InferError;
use crate::model::Qwen4Model;
use crate::train::{
    AdamWState, LoraLinear, MuonState, clip_grad_norm, cross_entropy_loss_and_grad,
    grpo_policy_loss_and_grad, log_softmax_at,
};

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

/// Serializable LoRA checkpoint payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct LoraCheckpoint {
    version: u32,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    scale: f32,
    a: Vec<f32>,
    b: Vec<f32>,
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
                model.config.vocab_size,
                cfg.rank,
                cfg.alpha,
                cfg.seed,
            ),
        }
    }

    pub fn zero_grad(&mut self) {
        self.lm_head.zero_grad();
    }

    /// Persist adapter weights to a JSON checkpoint file on disk.
    pub fn save_to_file(&self, path: &Path) -> Result<(), InferError> {
        let ckpt = LoraCheckpoint {
            version: 1,
            in_dim: self.lm_head.in_dim,
            out_dim: self.lm_head.out_dim,
            rank: self.lm_head.rank,
            scale: self.lm_head.scale,
            a: self.lm_head.a.clone(),
            b: self.lm_head.b.clone(),
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let raw = serde_json::to_string(&ckpt)
            .map_err(|err| InferError::InvalidConfig(format!("failed to serialize LoRA: {err}")))?;
        fs::write(path, raw)?;
        Ok(())
    }

    /// Load adapter weights from a JSON checkpoint file on disk.
    pub fn load_from_file(path: &Path) -> Result<Self, InferError> {
        let raw = fs::read_to_string(path)?;
        let ckpt: LoraCheckpoint = serde_json::from_str(&raw)
            .map_err(|err| InferError::InvalidConfig(format!("failed to parse LoRA: {err}")))?;
        if ckpt.version != 1 {
            return Err(InferError::InvalidConfig(format!(
                "unsupported LoRA checkpoint version {}",
                ckpt.version
            )));
        }
        if ckpt.a.len() != ckpt.rank * ckpt.in_dim || ckpt.b.len() != ckpt.out_dim * ckpt.rank {
            return Err(InferError::ShapeMismatch(
                "LoRA checkpoint tensor lengths do not match dimensions".into(),
            ));
        }
        Ok(Self {
            lm_head: LoraLinear {
                in_dim: ckpt.in_dim,
                out_dim: ckpt.out_dim,
                rank: ckpt.rank,
                scale: ckpt.scale,
                a: ckpt.a,
                b: ckpt.b,
                grad_a: vec![0.0; ckpt.rank * ckpt.in_dim],
                grad_b: vec![0.0; ckpt.out_dim * ckpt.rank],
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

/// Run one SFT forward + backward + optimizer step on `tokens` with masked `targets`.
///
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
    let vocab = model.config.vocab_size;
    let seq_len = input_tokens.len();

    let mut cache = model.new_cache();
    let mut all_logits = vec![0.0_f32; seq_len * vocab];
    let mut saved_hidden = Vec::with_capacity(seq_len);
    let mut saved_h = Vec::with_capacity(seq_len);

    for (t, &tok) in input_tokens.iter().enumerate() {
        let hidden = model.forward_hidden(&mut cache, tok);
        let logit_slice = &mut all_logits[t * vocab..(t + 1) * vocab];
        model.logits_into(&hidden, logit_slice);
        let h = adapter.lm_head.forward_add(&hidden, logit_slice);
        saved_hidden.push(hidden);
        saved_h.push(h);
    }

    let (loss, d_logits) = cross_entropy_loss_and_grad(&all_logits, targets, vocab, ignore_index);

    adapter.zero_grad();
    for t in 0..seq_len {
        if targets[t] == ignore_index {
            continue;
        }
        let d_row = &d_logits[t * vocab..(t + 1) * vocab];
        let _ = adapter.lm_head.backward(&saved_hidden[t], &saved_h[t], d_row);
    }

    let grad_norm = opt.step(adapter, lr, max_grad_norm);
    (loss, grad_norm)
}

/// Run one GRPO RL policy-gradient step on a single generated completion given its advantage.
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
        return (0.0, 0.0, 0.0);
    }

    let vocab = model.config.vocab_size;
    let mut cache = model.new_cache();
    let mut scratch_hidden = vec![0.0_f32; model.config.hidden_size];
    for &tok in &prompt_tokens[..prompt_tokens.len() - 1] {
        model.forward_hidden_into(&mut cache, tok, &mut scratch_hidden);
    }

    let mut new_logprobs = Vec::with_capacity(n);
    let mut saved_logits = Vec::with_capacity(n);
    let mut saved_hidden = Vec::with_capacity(n);
    let mut saved_h = Vec::with_capacity(n);

    let mut cur_tok = prompt_tokens[prompt_tokens.len() - 1];
    for &target_tok in generated_tokens {
        let hidden = model.forward_hidden(&mut cache, cur_tok);
        let mut logits = vec![0.0_f32; vocab];
        model.logits_into(&hidden, &mut logits);
        let h = adapter.lm_head.forward_add(&hidden, &mut logits);
        let lp = log_softmax_at(&logits, target_tok as usize);
        new_logprobs.push(lp);
        saved_logits.push(logits);
        saved_hidden.push(hidden);
        saved_h.push(h);
        cur_tok = target_tok;
    }

    let advantages = vec![advantage; n];
    let (loss, d_logp) = grpo_policy_loss_and_grad(
        &new_logprobs,
        old_logprobs,
        ref_logprobs,
        &advantages,
        clip_eps,
        kl_beta,
    );

    // Backprop dL/d(logp_t) -> dL/d(logits_t) = dL/d(logp_t) * (one_hot(target) - softmax(logits))
    adapter.zero_grad();
    let mut d_logits = vec![0.0_f32; vocab];
    for t in 0..n {
        let logits = &saved_logits[t];
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0_f32;
        for (dst, &v) in d_logits.iter_mut().zip(logits.iter()) {
            let e = (v - max_v).exp();
            *dst = e;
            sum_e += e;
        }
        let inv_s = sum_e.recip();
        let dlp = d_logp[t];
        for dst in d_logits.iter_mut() {
            *dst = -dlp * (*dst * inv_s);
        }
        d_logits[generated_tokens[t] as usize] += dlp;
        let _ = adapter
            .lm_head
            .backward(&saved_hidden[t], &saved_h[t], &d_logits);
    }

    let grad_norm = opt.step(adapter, lr, max_grad_norm);
    let mean_lp = new_logprobs.iter().sum::<f32>() / (n as f32);
    (loss, grad_norm, mean_lp)
}
