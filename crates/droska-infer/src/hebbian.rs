//! Online normalized Hebbian error-driven adaptation for the last layers' MLP `shared_down`
//! projections.
//!
//! Updates are stored separately from the frozen base [`Qwen4Model`] weights so they can be
//! persisted per session/domain in a compact binary format (`DRSKHB01`), routed as disjoint experts,
//! or consolidated later via self-distillation.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::InferError;
use crate::model::Qwen4Model;

const HEBBIAN_MAGIC: &[u8; 8] = b"DRSKHB01";
const HEBBIAN_VERSION: u32 = 1;
const PAR_DELTA_THRESHOLD: usize = 16_384;

/// Configuration for [`HebbianDownAdapter`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HebbianConfig {
    /// Number of final transformer layers whose `shared_down` projection is adapted.
    pub last_n_layers: usize,
    /// Normalized Hebbian error-driven learning rate (`eta`).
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

impl HebbianConfig {
    /// Validate that all configuration fields are finite and in their required domains.
    pub fn validate(&self) -> Result<(), InferError> {
        if self.last_n_layers == 0 {
            return Err(InferError::InvalidConfig(
                "HebbianConfig.last_n_layers must be > 0".into(),
            ));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(InferError::InvalidConfig(format!(
                "HebbianConfig.lr must be finite and > 0, got {}",
                self.lr
            )));
        }
        if !self.decay.is_finite() || self.decay <= 0.0 || self.decay > 1.0 {
            return Err(InferError::InvalidConfig(format!(
                "HebbianConfig.decay must be finite and in (0, 1], got {}",
                self.decay
            )));
        }
        if !self.scale.is_finite() {
            return Err(InferError::InvalidConfig(format!(
                "HebbianConfig.scale must be finite, got {}",
                self.scale
            )));
        }
        if !self.min_loss_threshold.is_finite() || self.min_loss_threshold < 0.0 {
            return Err(InferError::InvalidConfig(format!(
                "HebbianConfig.min_loss_threshold must be finite and >= 0, got {}",
                self.min_loss_threshold
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(InferError::InvalidConfig(format!(
                "HebbianConfig.eps must be finite and > 0, got {}",
                self.eps
            )));
        }
        Ok(())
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
    /// Most recent `sigmoid(shared_expert_gate · x)` scalar (transient, not persisted).
    last_sh_scale: f32,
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
            last_sh_scale: 1.0,
            has_last_h: false,
        }
    }

    /// Add `scale * (delta * h_act)` into `out` and record `h_act` and `sh_scale` for the next
    /// update.
    pub fn apply_and_record(&mut self, h_act: &[f32], sh_scale: f32, out: &mut [f32], scale: f32) {
        assert_eq!(h_act.len(), self.intermediate_size);
        assert_eq!(out.len(), self.hidden_size);

        let inter = self.intermediate_size;
        if scale != 0.0 {
            if self.delta.len() >= PAR_DELTA_THRESHOLD {
                out.par_iter_mut()
                    .zip(self.delta.par_chunks_exact(inter))
                    .for_each(|(out_val, row)| {
                        let mut acc = 0.0_f32;
                        for (&w, &x) in row.iter().zip(h_act.iter()) {
                            acc += w * x;
                        }
                        *out_val += scale * acc;
                    });
            } else {
                for (out_val, row) in out.iter_mut().zip(self.delta.chunks_exact(inter)) {
                    let mut acc = 0.0_f32;
                    for (&w, &x) in row.iter().zip(h_act.iter()) {
                        acc += w * x;
                    }
                    *out_val += scale * acc;
                }
            }
        }

        self.last_h.copy_from_slice(h_act);
        self.last_sh_scale = sh_scale;
        self.has_last_h = true;
    }

    /// Apply the normalized error-driven Hebbian update:
    /// `DeltaW <- decay * DeltaW + ((lr * scale * sh_scale / num_layers) / (||h||^2 + eps)) * v_err * h^T`.
    fn apply_error_update(&mut self, v_err: &[f32], cfg: &HebbianConfig, inv_layers: f32) {
        assert!(
            self.has_last_h,
            "apply_error_update called without recorded activation on layer {}",
            self.layer_idx
        );
        assert_eq!(v_err.len(), self.hidden_size);

        let inter = self.intermediate_size;
        let last_h = &self.last_h;
        let norm_sq: f32 = last_h.iter().map(|&x| x * x).sum::<f32>() + cfg.eps;
        let coeff = (cfg.lr * cfg.scale * self.last_sh_scale * inv_layers) / norm_sq;
        let decay = cfg.decay;

        if self.delta.len() >= PAR_DELTA_THRESHOLD {
            self.delta
                .par_chunks_exact_mut(inter)
                .zip(v_err.par_iter())
                .for_each(|(row, &v)| {
                    let err = v * coeff;
                    for (w, &x) in row.iter_mut().zip(last_h.iter()) {
                        *w = decay * *w + err * x;
                    }
                });
        } else {
            for (row, &v) in self.delta.chunks_exact_mut(inter).zip(v_err.iter()) {
                let err = v * coeff;
                for (w, &x) in row.iter_mut().zip(last_h.iter()) {
                    *w = decay * *w + err * x;
                }
            }
        }

        self.update_count += 1;
        let inv_n = 1.0 / (self.update_count as f32);
        for (m, &x) in self.mean_h.iter_mut().zip(last_h.iter()) {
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

fn write_u32(w: &mut impl Write, v: u32) -> Result<(), InferError> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_u64(w: &mut impl Write, v: u64) -> Result<(), InferError> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_f32(w: &mut impl Write, v: f32) -> Result<(), InferError> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_f32_slice(w: &mut impl Write, s: &[f32]) -> Result<(), InferError> {
    write_u64(w, s.len() as u64)?;
    for &v in s {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_u32(r: &mut impl Read) -> Result<u32, InferError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> Result<u64, InferError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_f32(r: &mut impl Read) -> Result<f32, InferError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn read_checked_f32_vec(
    r: &mut impl Read,
    expected_len: usize,
    file_len: u64,
    label: &str,
) -> Result<Vec<f32>, InferError> {
    let len_u64 = read_u64(r)?;
    let len = usize::try_from(len_u64).map_err(|_| {
        InferError::ShapeMismatch(format!("Hebbian checkpoint {label} length overflows usize"))
    })?;
    if len != expected_len {
        return Err(InferError::ShapeMismatch(format!(
            "Hebbian checkpoint {label} length {len} does not match expected {expected_len}"
        )));
    }
    let byte_len = len.checked_mul(4).ok_or_else(|| {
        InferError::ShapeMismatch(format!("Hebbian checkpoint {label} byte length overflows"))
    })?;
    if (byte_len as u64) > file_len {
        return Err(InferError::ShapeMismatch(format!(
            "Hebbian checkpoint {label} byte length {byte_len} exceeds file size {file_len}"
        )));
    }
    let mut raw = vec![0u8; byte_len];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        if !v.is_finite() {
            return Err(InferError::InvalidConfig(format!(
                "Hebbian checkpoint {label} contains non-finite value {v}"
            )));
        }
        out.push(v);
    }
    Ok(out)
}

/// Separate online-trainable Hebbian adapter attached to the last layers' `shared_down` matrices.
#[derive(Debug, Clone)]
pub struct HebbianDownAdapter {
    pub config: HebbianConfig,
    pub layers: Vec<HebbianLayerDelta>,
    probs_buf: Vec<f32>,
    v_err_buf: Vec<f32>,
}

impl HebbianDownAdapter {
    /// Create a zero-initialized Hebbian adapter targeting the final `cfg.last_n_layers` layers.
    pub fn new(model: &Qwen4Model, mut cfg: HebbianConfig) -> Self {
        cfg.validate().expect("invalid HebbianConfig");
        let total_layers = model.config.num_hidden_layers;
        assert!(total_layers > 0, "model must have at least one layer");
        let n = cfg.last_n_layers.min(total_layers);
        cfg.last_n_layers = n;
        let start = total_layers - n;
        let hidden = model.config.hidden_size;
        let inter = model.config.shared_expert_intermediate_size;

        let layers = (start..total_layers)
            .map(|l_idx| HebbianLayerDelta::new(l_idx, hidden, inter))
            .collect();

        Self {
            config: cfg,
            layers,
            probs_buf: Vec::new(),
            v_err_buf: vec![0.0_f32; hidden],
        }
    }

    /// Apply this adapter at `layer_idx` if targeted, and record `h_act` and `sh_scale` for the
    /// next update.
    pub fn apply_and_record(
        &mut self,
        layer_idx: usize,
        h_act: &[f32],
        sh_scale: f32,
        out: &mut [f32],
    ) {
        let scale = self.config.scale;
        if let Some(layer) = self.layers.iter_mut().find(|l| l.layer_idx == layer_idx) {
            layer.apply_and_record(h_act, sh_scale, out, scale);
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
        assert!(
            self.layers.iter().all(|l| l.has_last_h),
            "update_from_target_token called without recorded forward activations (call forward_*_with_hebbian first)"
        );
        let vocab = logits.len();
        assert_eq!(
            vocab, model.config.lm_head_vocab_size,
            "logits len {vocab} does not match model lm_head_vocab_size {}",
            model.config.lm_head_vocab_size
        );
        let target = target_token as usize;
        assert!(
            target < vocab,
            "target_token {target_token} out of vocab {vocab}"
        );

        if self.probs_buf.len() != vocab {
            self.probs_buf.resize(vocab, 0.0);
        }
        if self.v_err_buf.len() != model.config.hidden_size {
            self.v_err_buf.resize(model.config.hidden_size, 0.0);
        }

        let max_logit = logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0_f32;
        for (p, &l) in self.probs_buf.iter_mut().zip(logits.iter()) {
            let e = (l - max_logit).exp();
            *p = e;
            sum_exp += e;
        }
        let inv_sum = sum_exp.recip();
        for p in &mut self.probs_buf {
            *p *= inv_sum;
        }

        let target_prob = self.probs_buf[target].max(1e-12);
        let loss = -target_prob.ln();
        if loss < self.config.min_loss_threshold {
            for layer in &mut self.layers {
                layer.has_last_h = false;
            }
            return loss;
        }

        // e = one_hot(target) - softmax(logits)
        for p in &mut self.probs_buf {
            *p = -*p;
        }
        self.probs_buf[target] += 1.0;

        model.lm_head_transpose_into(&self.probs_buf, &mut self.v_err_buf);

        let cfg = self.config;
        let inv_layers = 1.0 / (self.layers.len() as f32);
        for layer in &mut self.layers {
            layer.apply_error_update(&self.v_err_buf, &cfg, inv_layers);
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
        if let Some(&bad) = weights.iter().find(|w| !w.is_finite()) {
            return Err(InferError::InvalidConfig(format!(
                "merge_disjoint weight must be finite, got {bad}"
            )));
        }

        let base = adapters[0];
        let base_scale_bits = base.config.scale.to_bits();
        let mut merged_layers: Vec<HebbianLayerDelta> = base
            .layers
            .iter()
            .map(|l| HebbianLayerDelta::new(l.layer_idx, l.hidden_size, l.intermediate_size))
            .collect();

        for &adapter in adapters {
            if adapter.config.scale.to_bits() != base_scale_bits {
                return Err(InferError::InvalidConfig(format!(
                    "cannot merge Hebbian adapters with mismatched config.scale ({} vs {})",
                    base.config.scale, adapter.config.scale
                )));
            }
            if adapter.layers.len() != merged_layers.len() {
                return Err(InferError::ShapeMismatch(
                    "cannot merge Hebbian adapters with different layer sets".into(),
                ));
            }
            for (dst, src) in merged_layers.iter().zip(adapter.layers.iter()) {
                if dst.layer_idx != src.layer_idx
                    || dst.hidden_size != src.hidden_size
                    || dst.intermediate_size != src.intermediate_size
                {
                    return Err(InferError::ShapeMismatch(
                        "Hebbian adapter layer dimensions do not match".into(),
                    ));
                }
            }
        }

        for (&adapter, &w) in adapters.iter().zip(weights.iter()) {
            for (dst, src) in merged_layers.iter_mut().zip(adapter.layers.iter()) {
                for (d, &s) in dst.delta.iter_mut().zip(src.delta.iter()) {
                    *d += w * s;
                }
            }
        }

        for (l_i, dst) in merged_layers.iter_mut().enumerate() {
            let sig_w_sum: f64 = adapters
                .iter()
                .zip(weights.iter())
                .filter(|(a, _)| a.layers[l_i].update_count > 0)
                .map(|(_, &w)| f64::from(w.abs()))
                .sum();
            if sig_w_sum > 0.0 {
                let mut weighted_count = 0.0_f64;
                for (&adapter, &w) in adapters.iter().zip(weights.iter()) {
                    let src = &adapter.layers[l_i];
                    if src.update_count == 0 {
                        continue;
                    }
                    let frac = f64::from(w.abs()) / sig_w_sum;
                    let frac_f32 = frac as f32;
                    for (m, &s) in dst.mean_h.iter_mut().zip(src.mean_h.iter()) {
                        *m += frac_f32 * s;
                    }
                    weighted_count += frac * (src.update_count as f64);
                }
                dst.update_count = (weighted_count.round() as u64).max(1);
            }
        }

        let hidden = base.layers.first().map_or(0, |l| l.hidden_size);
        Ok(Self {
            config: base.config,
            layers: merged_layers,
            probs_buf: Vec::new(),
            v_err_buf: vec![0.0_f32; hidden],
        })
    }

    /// Persist Hebbian adapter weights separately from the base model in binary format (`DRSKHB01`).
    pub fn save_to_file(&self, path: &Path) -> Result<(), InferError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(HEBBIAN_MAGIC)?;
        write_u32(&mut w, HEBBIAN_VERSION)?;
        write_u64(&mut w, self.config.last_n_layers as u64)?;
        write_f32(&mut w, self.config.lr)?;
        write_f32(&mut w, self.config.decay)?;
        write_f32(&mut w, self.config.scale)?;
        write_f32(&mut w, self.config.min_loss_threshold)?;
        write_f32(&mut w, self.config.eps)?;
        write_u64(&mut w, self.layers.len() as u64)?;
        for layer in &self.layers {
            write_u64(&mut w, layer.layer_idx as u64)?;
            write_u64(&mut w, layer.hidden_size as u64)?;
            write_u64(&mut w, layer.intermediate_size as u64)?;
            write_u64(&mut w, layer.update_count)?;
            write_f32_slice(&mut w, &layer.delta)?;
            write_f32_slice(&mut w, &layer.mean_h)?;
        }
        w.flush()?;
        Ok(())
    }

    /// Load a previously saved binary Hebbian adapter (`DRSKHB01`) from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, InferError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != HEBBIAN_MAGIC {
            return Err(InferError::InvalidConfig(
                "invalid Hebbian checkpoint magic header".into(),
            ));
        }
        let version = read_u32(&mut r)?;
        if version != HEBBIAN_VERSION {
            return Err(InferError::InvalidConfig(format!(
                "unsupported Hebbian checkpoint version {version}"
            )));
        }

        let last_n_layers = usize::try_from(read_u64(&mut r)?).map_err(|_| {
            InferError::InvalidConfig("Hebbian checkpoint last_n_layers overflows usize".into())
        })?;
        let config = HebbianConfig {
            last_n_layers,
            lr: read_f32(&mut r)?,
            decay: read_f32(&mut r)?,
            scale: read_f32(&mut r)?,
            min_loss_threshold: read_f32(&mut r)?,
            eps: read_f32(&mut r)?,
        };
        config.validate()?;

        let num_layers = usize::try_from(read_u64(&mut r)?).map_err(|_| {
            InferError::ShapeMismatch("Hebbian checkpoint layer count overflows usize".into())
        })?;
        if num_layers != config.last_n_layers {
            return Err(InferError::ShapeMismatch(format!(
                "Hebbian checkpoint layer count {num_layers} does not match config.last_n_layers {}",
                config.last_n_layers
            )));
        }

        let mut seen_layers = HashSet::with_capacity(num_layers);
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let layer_idx = usize::try_from(read_u64(&mut r)?).map_err(|_| {
                InferError::InvalidConfig("Hebbian checkpoint layer_idx overflows usize".into())
            })?;
            if !seen_layers.insert(layer_idx) {
                return Err(InferError::InvalidConfig(format!(
                    "duplicate layer_idx {layer_idx} in Hebbian checkpoint"
                )));
            }
            let hidden_size = usize::try_from(read_u64(&mut r)?).map_err(|_| {
                InferError::ShapeMismatch("Hebbian checkpoint hidden_size overflows usize".into())
            })?;
            let intermediate_size = usize::try_from(read_u64(&mut r)?).map_err(|_| {
                InferError::ShapeMismatch(
                    "Hebbian checkpoint intermediate_size overflows usize".into(),
                )
            })?;
            if hidden_size == 0 || intermediate_size == 0 {
                return Err(InferError::ShapeMismatch(format!(
                    "Hebbian checkpoint layer {layer_idx} has zero dimension ({hidden_size}x{intermediate_size})"
                )));
            }
            let expected_delta_len = hidden_size.checked_mul(intermediate_size).ok_or_else(|| {
                InferError::ShapeMismatch(format!(
                    "Hebbian checkpoint layer {layer_idx} dimensions overflow ({hidden_size}x{intermediate_size})"
                ))
            })?;
            let update_count = read_u64(&mut r)?;
            let delta = read_checked_f32_vec(&mut r, expected_delta_len, file_len, "delta")?;
            let mean_h = read_checked_f32_vec(&mut r, intermediate_size, file_len, "mean_h")?;

            layers.push(HebbianLayerDelta {
                layer_idx,
                hidden_size,
                intermediate_size,
                delta,
                mean_h,
                update_count,
                last_h: vec![0.0; intermediate_size],
                last_sh_scale: 1.0,
                has_last_h: false,
            });
        }

        let hidden = layers[0].hidden_size;
        Ok(Self {
            config,
            layers,
            probs_buf: Vec::new(),
            v_err_buf: vec![0.0_f32; hidden],
        })
    }
}
