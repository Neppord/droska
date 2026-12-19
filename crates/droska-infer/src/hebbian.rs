//! Online Hebbian delta-rule adaptation for the last layers' MLP `shared_down` projections.
//!
//! Updates are stored separately from the frozen base [`Qwen4Model`] weights so they can be
//! persisted per session/domain, routed as disjoint experts, or consolidated later via
//! self-distillation.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::InferError;
use crate::model::Qwen4Model;

/// Configuration for [`HebbianDownAdapter`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HebbianConfig {
    /// Number of final transformer layers whose `shared_down` projection is adapted.
    pub last_n_layers: usize,
    /// Hebbian delta-rule learning rate (`eta`).
    pub lr: f32,
    /// Multiplicative weight decay per update (`lambda`, in `(0, 1]`).
    pub decay: f32,
    /// Inference scaling factor (`alpha`) applied to `delta * h`.
    pub scale: f32,
    /// Minimum cross-entropy loss required to trigger an update (surprise gating).
    pub min_loss_threshold: f32,
    /// Numerical stability term added to `||h||^2`.
    pub eps: f32,
}

impl Default for HebbianConfig {
    fn default() -> Self {
        Self {
            last_n_layers: 2,
            lr: 0.05,
            decay: 0.999,
            scale: 1.0,
            min_loss_threshold: 0.0,
            eps: 1e-5,
        }
    }
}

/// Per-layer additive delta matrix for `shared_down` (`[hidden_size, shared_intermediate_size]`).
#[derive(Debug, Clone)]
pub struct HebbianLayerDelta {
    pub layer_idx: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    /// Row-major `[hidden_size, intermediate_size]` additive delta weights.
    pub delta: Vec<f32>,
    /// Running mean of `h` activations seen during updates (signature for disjoint expert routing).
    pub mean_h: Vec<f32>,
    /// Number of Hebbian updates applied to this layer.
    pub update_count: u64,
    /// Most recent `h` activation from the forward pass (transient, not persisted).
    last_h: Vec<f32>,
    has_last_h: bool,
}

impl HebbianLayerDelta {
    fn new(layer_idx: usize, hidden_size: usize, intermediate_size: usize) -> Self {
        Self {
            layer_idx,
            hidden_size,
            intermediate_size,
            delta: vec![0.0; hidden_size * intermediate_size],
            mean_h: vec![0.0; intermediate_size],
            update_count: 0,
            last_h: vec![0.0; intermediate_size],
            has_last_h: false,
        }
    }

    /// Add `scale * (delta * h_act)` into `out` and record `h_act` for a subsequent Hebbian update.
    pub fn apply_and_record(&mut self, h_act: &[f32], out: &mut [f32], scale: f32) {
        debug_assert_eq!(h_act.len(), self.intermediate_size);
        debug_assert_eq!(out.len(), self.hidden_size);

        if scale != 0.0 && self.update_count > 0 {
            for (r, out_val) in out.iter_mut().enumerate() {
                let row = &self.delta[r * self.intermediate_size..(r + 1) * self.intermediate_size];
                let mut acc = 0.0_f32;
                for (&w, &x) in row.iter().zip(h_act.iter()) {
                    acc += w * x;
                }
                *out_val += scale * acc;
            }
        }

        self.last_h.copy_from_slice(h_act);
        self.has_last_h = true;
    }

    /// Apply the normalized Hebbian delta rule:
    /// `DeltaW <- decay * DeltaW + lr * ((v_target - DeltaW * h) * h^T) / (||h||^2 + eps)`.
    fn apply_delta_update(&mut self, v_target: &[f32], cfg: &HebbianConfig) {
        if !self.has_last_h {
            return;
        }
        debug_assert_eq!(v_target.len(), self.hidden_size);

        let norm_sq: f32 = self.last_h.iter().map(|&x| x * x).sum::<f32>() + cfg.eps;
        let inv_norm = cfg.lr / norm_sq;

        for r in 0..self.hidden_size {
            let row = &mut self.delta[r * self.intermediate_size..(r + 1) * self.intermediate_size];
            let mut pred = 0.0_f32;
            for (&w, &x) in row.iter().zip(self.last_h.iter()) {
                pred += w * x;
            }
            let err = (v_target[r] - pred) * inv_norm;
            for (w, &x) in row.iter_mut().zip(self.last_h.iter()) {
                *w = cfg.decay * *w + err * x;
            }
        }

        self.update_count += 1;
        let inv_n = 1.0 / (self.update_count as f32);
        for (m, &x) in self.mean_h.iter_mut().zip(self.last_h.iter()) {
            *m += (x - *m) * inv_n;
        }
        self.has_last_h = false;
    }

    /// Cosine similarity between an activation vector `h_act` and this layer's running signature.
    pub fn cosine_similarity(&self, h_act: &[f32]) -> f32 {
        if self.update_count == 0 || h_act.len() != self.intermediate_size {
            return 0.0;
        }
        let mut dot = 0.0_f32;
        let mut norm_a = 0.0_f32;
        let mut norm_b = 0.0_f32;
        for (&a, &b) in self.mean_h.iter().zip(h_act.iter()) {
            dot += a * b;
            norm_a += a * a;
            norm_b += b * b;
        }
        let denom = (norm_a * norm_b).sqrt();
        if denom > 0.0 { dot / denom } else { 0.0 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HebbianLayerCheckpoint {
    layer_idx: usize,
    hidden_size: usize,
    intermediate_size: usize,
    delta: Vec<f32>,
    mean_h: Vec<f32>,
    update_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HebbianCheckpoint {
    version: u32,
    config: HebbianConfig,
    layers: Vec<HebbianLayerCheckpoint>,
}

/// Separate online-trainable Hebbian adapter attached to the last layers' `shared_down` matrices.
#[derive(Debug, Clone)]
pub struct HebbianDownAdapter {
    pub config: HebbianConfig,
    pub layers: Vec<HebbianLayerDelta>,
}

impl HebbianDownAdapter {
    /// Create a zero-initialized Hebbian adapter targeting the final `cfg.last_n_layers` layers.
    pub fn new(model: &Qwen4Model, cfg: HebbianConfig) -> Self {
        let total_layers = model.config.num_hidden_layers;
        let n = cfg.last_n_layers.min(total_layers);
        let start = total_layers - n;
        let hidden = model.config.hidden_size;
        let inter = model.config.shared_expert_intermediate_size;

        let layers = (start..total_layers)
            .map(|l_idx| HebbianLayerDelta::new(l_idx, hidden, inter))
            .collect();

        Self {
            config: cfg,
            layers,
        }
    }

    /// Apply this adapter at `layer_idx` if targeted, and record `h_act` for the next update.
    pub fn apply_and_record(&mut self, layer_idx: usize, h_act: &[f32], out: &mut [f32]) {
        let scale = self.config.scale;
        if let Some(layer) = self.layers.iter_mut().find(|l| l.layer_idx == layer_idx) {
            layer.apply_and_record(h_act, out, scale);
        }
    }

    /// Update all targeted layers using the local next-token prediction error projected directly
    /// through `lm_head^T` (no backpropagation through the network).
    ///
    /// Returns the cross-entropy loss of `target_token` under `logits`.
    pub fn update_from_target_token(
        &mut self,
        model: &Qwen4Model,
        logits: &[f32],
        target_token: u32,
    ) -> f32 {
        let vocab = logits.len();
        let target = target_token as usize;
        assert!(target < vocab, "target_token {target_token} out of vocab {vocab}");

        let max_logit = logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0_f32; vocab];
        let mut sum_exp = 0.0_f32;
        for (p, &l) in probs.iter_mut().zip(logits.iter()) {
            let e = (l - max_logit).exp();
            *p = e;
            sum_exp += e;
        }
        let inv_sum = sum_exp.recip();
        for p in &mut probs {
            *p *= inv_sum;
        }

        let target_prob = probs[target].max(1e-12);
        let loss = -target_prob.ln();
        if loss < self.config.min_loss_threshold {
            return loss;
        }

        // e = one_hot(target) - softmax(logits)
        for p in &mut probs {
            *p = -*p;
        }
        probs[target] += 1.0;

        let mut v_target = vec![0.0_f32; model.config.hidden_size];
        model.lm_head_transpose_into(&probs, &mut v_target);

        let cfg = self.config;
        for layer in &mut self.layers {
            layer.apply_delta_update(&v_target, &cfg);
        }

        loss
    }

    /// Merge multiple disjoint Hebbian adapters with the given weights into a single adapter.
    pub fn merge_disjoint(
        adapters: &[&HebbianDownAdapter],
        weights: &[f32],
    ) -> Result<Self, InferError> {
        if adapters.is_empty() || adapters.len() != weights.len() {
            return Err(InferError::InvalidConfig(
                "merge_disjoint requires non-empty adapters and matching weights".into(),
            ));
        }

        let base = adapters[0];
        let mut merged_layers: Vec<HebbianLayerDelta> = base
            .layers
            .iter()
            .map(|l| HebbianLayerDelta::new(l.layer_idx, l.hidden_size, l.intermediate_size))
            .collect();

        let weight_sum: f32 = weights.iter().copied().sum();
        for (&adapter, &w) in adapters.iter().zip(weights.iter()) {
            if adapter.layers.len() != merged_layers.len() {
                return Err(InferError::ShapeMismatch(
                    "cannot merge Hebbian adapters with different layer sets".into(),
                ));
            }
            for (dst, src) in merged_layers.iter_mut().zip(adapter.layers.iter()) {
                if dst.layer_idx != src.layer_idx
                    || dst.hidden_size != src.hidden_size
                    || dst.intermediate_size != src.intermediate_size
                {
                    return Err(InferError::ShapeMismatch(
                        "Hebbian adapter layer dimensions do not match".into(),
                    ));
                }
                for (d, &s) in dst.delta.iter_mut().zip(src.delta.iter()) {
                    *d += w * s;
                }
                if weight_sum != 0.0 {
                    for (m, &s) in dst.mean_h.iter_mut().zip(src.mean_h.iter()) {
                        *m += (w / weight_sum) * s;
                    }
                }
                dst.update_count = dst.update_count.saturating_add(src.update_count);
            }
        }

        Ok(Self {
            config: base.config,
            layers: merged_layers,
        })
    }

    /// Persist Hebbian adapter weights separately from the base model.
    pub fn save_to_file(&self, path: &Path) -> Result<(), InferError> {
        let ckpt = HebbianCheckpoint {
            version: 1,
            config: self.config,
            layers: self
                .layers
                .iter()
                .map(|l| HebbianLayerCheckpoint {
                    layer_idx: l.layer_idx,
                    hidden_size: l.hidden_size,
                    intermediate_size: l.intermediate_size,
                    delta: l.delta.clone(),
                    mean_h: l.mean_h.clone(),
                    update_count: l.update_count,
                })
                .collect(),
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let raw = serde_json::to_string(&ckpt).map_err(|err| {
            InferError::InvalidConfig(format!("failed to serialize Hebbian adapter: {err}"))
        })?;
        fs::write(path, raw)?;
        Ok(())
    }

    /// Load a previously saved Hebbian adapter from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, InferError> {
        let raw = fs::read_to_string(path)?;
        let ckpt: HebbianCheckpoint = serde_json::from_str(&raw).map_err(|err| {
            InferError::InvalidConfig(format!("failed to parse Hebbian adapter: {err}"))
        })?;
        if ckpt.version != 1 {
            return Err(InferError::InvalidConfig(format!(
                "unsupported Hebbian checkpoint version {}",
                ckpt.version
            )));
        }

        let mut layers = Vec::with_capacity(ckpt.layers.len());
        for l in ckpt.layers {
            if l.delta.len() != l.hidden_size * l.intermediate_size
                || l.mean_h.len() != l.intermediate_size
            {
                return Err(InferError::ShapeMismatch(
                    "Hebbian checkpoint tensor lengths do not match dimensions".into(),
                ));
            }
            layers.push(HebbianLayerDelta {
                layer_idx: l.layer_idx,
                hidden_size: l.hidden_size,
                intermediate_size: l.intermediate_size,
                delta: l.delta,
                mean_h: l.mean_h,
                update_count: l.update_count,
                last_h: vec![0.0; l.intermediate_size],
                has_last_h: false,
            });
        }

        Ok(Self {
            config: ckpt.config,
            layers,
        })
    }
}
