//! Core training, LoRA finetuning, optimizer (`AdamW`, `MuonAll`), and RL (`GRPO`) primitives.

use rayon::prelude::*;

const PAR_LORA_THRESHOLD: usize = 4096;

/// Numerically stable `log_softmax(logits)[target]` for a single token step.
#[inline]
pub fn log_softmax_at(logits: &[f32], target: usize) -> f32 {
    debug_assert!(target < logits.len());
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&v| (v - max_val).exp()).sum();
    (logits[target] - max_val) - sum_exp.ln()
}

/// Compute single-token cross-entropy loss (unscaled) and write scaled gradient `scale * (softmax - one_hot(target))` into `d_logits`.
#[inline]
pub fn cross_entropy_step_into(
    logits: &[f32],
    target: usize,
    scale: f32,
    d_logits: &mut [f32],
) -> f32 {
    assert_eq!(logits.len(), d_logits.len());
    assert!(target < logits.len(), "target {target} >= vocab_size {}", logits.len());
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0_f32;
    for (dst, &v) in d_logits.iter_mut().zip(logits.iter()) {
        let e = (v - max_val).exp();
        *dst = e;
        sum_exp += e;
    }
    let inv_sum = sum_exp.recip();
    for g in d_logits.iter_mut() {
        *g = (*g * inv_sum) * scale;
    }
    d_logits[target] -= scale;
    -((logits[target] - max_val) - sum_exp.ln())
}

/// Fused cross-entropy loss and gradient w.r.t. `logits` (`[seq_len * vocab_size]`).
///
/// Any position with `targets[t] == ignore_index` (e.g., prompt or tool-output tokens) is masked
/// out of both the loss average and the gradient.
pub fn cross_entropy_loss_and_grad(
    logits: &[f32],
    targets: &[u32],
    vocab_size: usize,
    ignore_index: u32,
) -> (f32, Vec<f32>) {
    let seq_len = targets.len();
    assert_eq!(logits.len(), seq_len * vocab_size);

    let active_count = targets.iter().filter(|&&t| t != ignore_index).count();
    let mut grad = vec![0.0_f32; logits.len()];
    if active_count == 0 {
        return (0.0, grad);
    }

    let inv_n = 1.0 / (active_count as f32);
    let mut total_loss = 0.0_f32;

    for (t, &target) in targets.iter().enumerate() {
        if target == ignore_index {
            continue;
        }
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        let g_row = &mut grad[t * vocab_size..(t + 1) * vocab_size];
        total_loss += cross_entropy_step_into(row, target as usize, inv_n, g_row);
    }

    (total_loss * inv_n, grad)
}

/// Global L2 gradient norm clipping in place; returns the pre-clip norm.
pub fn clip_grad_norm(grads: &mut [&mut [f32]], max_norm: f32) -> f32 {
    assert!(
        max_norm.is_finite() && max_norm >= 0.0,
        "max_norm must be finite and >= 0.0"
    );
    let mut sum_sq = 0.0_f64;
    for g in grads.iter() {
        for &v in g.iter() {
            sum_sq += (v as f64) * (v as f64);
        }
    }
    let norm = sum_sq.sqrt() as f32;
    if max_norm == 0.0 || !norm.is_finite() {
        for g in grads.iter_mut() {
            g.fill(0.0);
        }
        return norm;
    }
    if norm > max_norm && norm > 0.0 {
        let scale = max_norm / norm;
        for g in grads.iter_mut() {
            for v in g.iter_mut() {
                *v *= scale;
            }
        }
    }
    norm
}

/// Linear warmup followed by cosine decay learning-rate schedule.
#[derive(Debug, Clone, Copy)]
pub struct CosineWarmupSchedule {
    pub base_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineWarmupSchedule {
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f32 / self.warmup_steps as f32);
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let progress = (step.saturating_sub(self.warmup_steps) as f32) / (decay_steps as f32);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        self.min_lr + (self.base_lr - self.min_lr) * cosine
    }
}

/// Trainable low-rank adapter (`y += scale * B @ (A @ x)`) for parameter-efficient finetuning & RL.
#[derive(Debug, Clone)]
pub struct LoraLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub scale: f32,
    /// `A[rank, in_dim]`
    pub a: Vec<f32>,
    /// `B[out_dim, rank]` (zero-initialized so initial adapter output is 0)
    pub b: Vec<f32>,
    pub grad_a: Vec<f32>,
    pub grad_b: Vec<f32>,
}

impl LoraLinear {
    pub fn new(in_dim: usize, out_dim: usize, rank: usize, alpha: f32, seed: u64) -> Self {
        assert!(rank > 0 && in_dim > 0 && out_dim > 0);
        let mut state = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        let bound = (1.0 / (in_dim as f32)).sqrt();
        let mut a = Vec::with_capacity(rank * in_dim);
        for _ in 0..(rank * in_dim) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let u = ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
                * (1.0 / ((1u64 << 53) as f64));
            a.push(((u as f32) * 2.0 - 1.0) * bound);
        }
        Self {
            in_dim,
            out_dim,
            rank,
            scale: alpha / (rank as f32),
            a,
            b: vec![0.0_f32; out_dim * rank],
            grad_a: vec![0.0_f32; rank * in_dim],
            grad_b: vec![0.0_f32; out_dim * rank],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_a.fill(0.0);
        self.grad_b.fill(0.0);
    }

    /// Add `scale * B @ (A @ x)` into `out` and return intermediate `h = A @ x` (`[rank]`) for backward.
    pub fn forward_add(&self, x: &[f32], out: &mut [f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.in_dim);
        assert_eq!(out.len(), self.out_dim);
        let rank = self.rank;
        let scale = self.scale;
        let mut h = vec![0.0_f32; rank];
        for r in 0..rank {
            let a_row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            h[r] = a_row.iter().zip(x.iter()).map(|(&av, &xv)| av * xv).sum();
        }
        if self.out_dim >= PAR_LORA_THRESHOLD {
            let chunk_rows = (self.out_dim / rayon::current_num_threads().max(1)).max(1024);
            out.par_chunks_mut(chunk_rows)
                .zip(self.b.par_chunks(chunk_rows * rank))
                .for_each(|(out_chunk, b_chunk)| {
                    for (local_o, dst) in out_chunk.iter_mut().enumerate() {
                        let b_row = &b_chunk[local_o * rank..(local_o + 1) * rank];
                        let dot: f32 = b_row.iter().zip(h.iter()).map(|(&bv, &hv)| bv * hv).sum();
                        *dst += scale * dot;
                    }
                });
        } else {
            for (o, dst) in out.iter_mut().enumerate() {
                let b_row = &self.b[o * rank..(o + 1) * rank];
                let dot: f32 = b_row.iter().zip(h.iter()).map(|(&bv, &hv)| bv * hv).sum();
                *dst += scale * dot;
            }
        }
        h
    }

    /// Accumulate `grad_a` and `grad_b` from `(x, h, d_out)` and return `d_x` (`[in_dim]`).
    pub fn backward(&mut self, x: &[f32], h: &[f32], d_out: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.in_dim);
        assert_eq!(h.len(), self.rank);
        assert_eq!(d_out.len(), self.out_dim);

        let rank = self.rank;
        let scale = self.scale;
        // grad_b[o, r] += scale * d_out[o] * h[r]
        // d_h[r] = scale * sum_o d_out[o] * b[o, r]
        let mut d_h = vec![0.0_f32; rank];
        if self.out_dim >= PAR_LORA_THRESHOLD {
            let chunk_rows = (self.out_dim / rayon::current_num_threads().max(1)).max(1024);
            let partials: Vec<Vec<f32>> = self
                .grad_b
                .par_chunks_mut(chunk_rows * rank)
                .zip(self.b.par_chunks(chunk_rows * rank))
                .zip(d_out.par_chunks(chunk_rows))
                .map(|((gb_chunk, b_chunk), do_chunk)| {
                    let mut local_dh = vec![0.0_f32; rank];
                    for (local_o, &d_o) in do_chunk.iter().enumerate() {
                        let s_do = scale * d_o;
                        let b_row = &b_chunk[local_o * rank..(local_o + 1) * rank];
                        let gb_row = &mut gb_chunk[local_o * rank..(local_o + 1) * rank];
                        for r in 0..rank {
                            gb_row[r] += s_do * h[r];
                            local_dh[r] += s_do * b_row[r];
                        }
                    }
                    local_dh
                })
                .collect();
            for partial in partials {
                for (dst, &val) in d_h.iter_mut().zip(partial.iter()) {
                    *dst += val;
                }
            }
        } else {
            for (o, &d_o) in d_out.iter().enumerate() {
                let s_do = scale * d_o;
                let b_row = &self.b[o * rank..(o + 1) * rank];
                let gb_row = &mut self.grad_b[o * rank..(o + 1) * rank];
                for r in 0..rank {
                    gb_row[r] += s_do * h[r];
                    d_h[r] += s_do * b_row[r];
                }
            }
        }

        // grad_a[r, i] += d_h[r] * x[i]
        // d_x[i] = sum_r d_h[r] * a[r, i]
        let mut d_x = vec![0.0_f32; self.in_dim];
        for (r, &dh) in d_h.iter().enumerate() {
            let a_row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let ga_row = &mut self.grad_a[r * self.in_dim..(r + 1) * self.in_dim];
            for i in 0..self.in_dim {
                ga_row[i] += dh * x[i];
                d_x[i] += dh * a_row[i];
            }
        }
        d_x
    }
}

/// Decoupled AdamW optimizer state for a single parameter tensor.
#[derive(Debug, Clone)]
pub struct AdamWState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
}

impl AdamWState {
    pub fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            step: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_update(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) {
        assert_eq!(params.len(), grads.len());
        assert_eq!(params.len(), self.m.len());
        self.step += 1;
        let bc1 = 1.0 - beta1.powi(self.step as i32);
        let bc2 = 1.0 - beta2.powi(self.step as i32);
        let step_size = lr / bc1;

        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            let denom = (self.v[i] / bc2).sqrt() + eps;
            params[i] -= lr * weight_decay * params[i] + step_size * (self.m[i] / denom);
        }
    }
}

/// MuonAll optimizer state (`arXiv:2511.06086`) supporting both 2D/ND matrices and 1D vectors.
///
/// For 1D parameters, MuonAll embeds the gradient as a diagonal matrix `diag(g)` and runs
/// quintic Newton-Schulz orthogonalization before extracting the diagonal back. Because
/// `diag(x)` stays diagonal under `a X + b (X X^T) X + c (X X^T)^2 X`, the 1D path evaluates
/// the exact same iteration in `O(n)` time (`x_i <- a x_i + b x_i^3 + c x_i^5`).
#[derive(Debug, Clone)]
pub enum MuonAllState {
    Matrix2D {
        rows: usize,
        cols: usize,
        momentum_buf: Vec<f32>,
    },
    Diagonal1D {
        momentum_buf: Vec<f32>,
    },
}

impl MuonAllState {
    pub fn new_matrix(rows: usize, cols: usize) -> Self {
        Self::Matrix2D {
            rows,
            cols,
            momentum_buf: vec![0.0; rows * cols],
        }
    }

    pub fn new_vector(len: usize) -> Self {
        Self::Diagonal1D {
            momentum_buf: vec![0.0; len],
        }
    }

    /// Perform one MuonAll update (default paper hyperparameters: `momentum=0.95`, `nesterov=true`, `ns_steps=6`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_update(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        lr: f32,
        momentum: f32,
        nesterov: bool,
        weight_decay: f32,
        ns_steps: usize,
    ) {
        assert_eq!(params.len(), grads.len());
        match self {
            Self::Matrix2D {
                rows,
                cols,
                momentum_buf,
            } => {
                assert_eq!(params.len(), *rows * *cols);
                let mut u = vec![0.0_f32; params.len()];
                for i in 0..params.len() {
                    momentum_buf[i] = momentum * momentum_buf[i] + grads[i];
                    u[i] = if nesterov {
                        grads[i] + momentum * momentum_buf[i]
                    } else {
                        momentum_buf[i]
                    };
                }
                let ortho = newton_schulz_orthogonalize(&u, *rows, *cols, ns_steps);
                let aspect_scale = ((*rows as f32) / (*cols as f32)).max(1.0).sqrt();
                let eff_lr = lr * aspect_scale;
                for i in 0..params.len() {
                    params[i] -= lr * weight_decay * params[i] + eff_lr * ortho[i];
                }
            }
            Self::Diagonal1D { momentum_buf } => {
                assert_eq!(params.len(), momentum_buf.len());
                let mut x = vec![0.0_f32; params.len()];
                for i in 0..params.len() {
                    momentum_buf[i] = momentum * momentum_buf[i] + grads[i];
                    x[i] = if nesterov {
                        grads[i] + momentum * momentum_buf[i]
                    } else {
                        momentum_buf[i]
                    };
                }
                let norm = x.iter().map(|&v| v * v).sum::<f32>().sqrt();
                if norm > 1e-7 {
                    let inv_norm = (norm + 1e-7).recip();
                    for v in &mut x {
                        *v *= inv_norm;
                    }
                    const A: f32 = 3.4445;
                    const B: f32 = -4.7750;
                    const C: f32 = 2.0315;
                    for _ in 0..ns_steps.max(1) {
                        for v in &mut x {
                            let v2 = *v * *v;
                            *v *= A + B * v2 + C * v2 * v2;
                        }
                    }
                    for i in 0..params.len() {
                        params[i] -= lr * weight_decay * params[i] + lr * x[i];
                    }
                } else if weight_decay != 0.0 {
                    for p in params.iter_mut() {
                        *p -= lr * weight_decay * *p;
                    }
                }
            }
        }
    }
}

/// Muon optimizer state for a 2D matrix `[rows, cols]` using Newton-Schulz orthogonalization.
#[derive(Debug, Clone)]
pub struct MuonState {
    pub rows: usize,
    pub cols: usize,
    pub momentum_buf: Vec<f32>,
}

impl MuonState {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            momentum_buf: vec![0.0; rows * cols],
        }
    }

    /// Perform one Muon update with Nesterov momentum + `ns_steps` Newton-Schulz iterations.
    pub fn step_update(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        lr: f32,
        momentum: f32,
        weight_decay: f32,
        ns_steps: usize,
    ) {
        assert_eq!(params.len(), self.rows * self.cols);
        assert_eq!(grads.len(), self.rows * self.cols);

        let mut u = vec![0.0_f32; self.rows * self.cols];
        for i in 0..params.len() {
            self.momentum_buf[i] = momentum * self.momentum_buf[i] + grads[i];
            u[i] = grads[i] + momentum * self.momentum_buf[i];
        }

        let ortho = newton_schulz_orthogonalize(&u, self.rows, self.cols, ns_steps);
        let aspect_scale = ((self.rows as f32) / (self.cols as f32)).max(1.0).sqrt();
        let eff_lr = lr * aspect_scale;

        for i in 0..params.len() {
            params[i] -= lr * weight_decay * params[i] + eff_lr * ortho[i];
        }
    }
}

/// Quintic Newton-Schulz iteration (`X <- a X + b (X X^T) X + c (X X^T)^2 X`) for Muon.
fn newton_schulz_orthogonalize(g: &[f32], rows: usize, cols: usize, steps: usize) -> Vec<f32> {
    let norm: f32 = g.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if norm <= 1e-12 {
        return vec![0.0; rows * cols];
    }
    let inv_norm = norm.recip();
    let transpose = rows > cols;
    let (m, n) = if transpose { (cols, rows) } else { (rows, cols) };

    let mut x = vec![0.0_f32; m * n];
    if transpose {
        for r in 0..rows {
            for c in 0..cols {
                x[c * rows + r] = g[r * cols + c] * inv_norm;
            }
        }
    } else {
        for i in 0..(rows * cols) {
            x[i] = g[i] * inv_norm;
        }
    }

    const A: f32 = 3.4445;
    const B: f32 = -4.7750;
    const C: f32 = 2.0315;

    let mut gram = vec![0.0_f32; m * m];
    let mut gram2 = vec![0.0_f32; m * m];
    let mut next_x = vec![0.0_f32; m * n];

    for _ in 0..steps.max(1) {
        // gram = X @ X^T  [m, m]
        for i in 0..m {
            for j in 0..m {
                let mut s = 0.0_f32;
                for k in 0..n {
                    s += x[i * n + k] * x[j * n + k];
                }
                gram[i * m + j] = s;
            }
        }
        // gram2 = gram @ gram  [m, m]
        for i in 0..m {
            for j in 0..m {
                let mut s = 0.0_f32;
                for k in 0..m {
                    s += gram[i * m + k] * gram[k * m + j];
                }
                gram2[i * m + j] = s;
            }
        }
        // next_x = (a*I + b*gram + c*gram2) @ X
        for i in 0..m {
            for k in 0..n {
                let mut s = A * x[i * n + k];
                for j in 0..m {
                    let coeff = B * gram[i * m + j] + C * gram2[i * m + j];
                    s += coeff * x[j * n + k];
                }
                next_x[i * n + k] = s;
            }
        }
        std::mem::swap(&mut x, &mut next_x);
    }

    if transpose {
        let mut out = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = x[c * rows + r];
            }
        }
        out
    } else {
        x
    }
}

/// Compute GRPO group-relative normalized advantages `(r_i - mean) / (std + eps)`.
pub fn compute_grpo_advantages(rewards: &[f32]) -> Vec<f32> {
    if rewards.is_empty() {
        return Vec::new();
    }
    let n = rewards.len() as f32;
    let mean = rewards.iter().sum::<f32>() / n;
    let var = rewards.iter().map(|&r| (r - mean) * (r - mean)).sum::<f32>() / n;
    let inv_std = (var.sqrt() + 1e-6).recip();
    rewards.iter().map(|&r| (r - mean) * inv_std).collect()
}

/// Compute single-token GRPO clipped policy-gradient loss and derivative w.r.t. `new_logp` (unscaled by `1/n`).
#[inline]
pub fn grpo_token_loss_and_grad(
    new_logp: f32,
    old_logp: f32,
    ref_logp: f32,
    advantage: f32,
    clip_eps: f32,
    kl_beta: f32,
) -> (f32, f32) {
    let log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0);
    let ratio = log_ratio.exp();
    let unclipped = ratio * advantage;
    let clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps);
    let clipped = clipped_ratio * advantage;

    let (pg_obj, d_pg_d_logp) = if unclipped <= clipped {
        (unclipped, ratio * advantage)
    } else {
        (clipped, 0.0)
    };

    // Schulman k3 unbiased KL estimator: exp(ref - new) - (ref - new) - 1
    let diff = (ref_logp - new_logp).clamp(-20.0, 20.0);
    let exp_diff = diff.exp();
    let kl = exp_diff - diff - 1.0;
    let d_kl_d_logp = 1.0 - exp_diff;

    (-pg_obj + kl_beta * kl, -d_pg_d_logp + kl_beta * d_kl_d_logp)
}

/// GRPO clipped policy-gradient loss + KL penalty and gradient w.r.t. `new_logprobs`.
///
/// Minimizing this loss maximizes `min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) - kl_beta * KL`.
pub fn grpo_policy_loss_and_grad(
    new_logprobs: &[f32],
    old_logprobs: &[f32],
    ref_logprobs: &[f32],
    advantages: &[f32],
    clip_eps: f32,
    kl_beta: f32,
) -> (f32, Vec<f32>) {
    let n = new_logprobs.len();
    assert_eq!(old_logprobs.len(), n);
    assert_eq!(ref_logprobs.len(), n);
    assert_eq!(advantages.len(), n);
    if n == 0 {
        return (0.0, Vec::new());
    }

    let inv_n = 1.0 / (n as f32);
    let mut total_loss = 0.0_f32;
    let mut grad = vec![0.0_f32; n];

    for i in 0..n {
        let (tok_loss, tok_grad) = grpo_token_loss_and_grad(
            new_logprobs[i],
            old_logprobs[i],
            ref_logprobs[i],
            advantages[i],
            clip_eps,
            kl_beta,
        );
        total_loss += tok_loss;
        grad[i] = tok_grad * inv_n;
    }

    (total_loss * inv_n, grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_entropy_loss_and_grad_matches_finite_differences_with_masking() {
        let logits = vec![1.2_f32, -0.5, 0.3, 0.7, -1.1, 2.0, 0.1, 0.2];
        let targets = vec![0u32, u32::MAX]; // mask second token
        let vocab = 4;
        let (loss, grad) = cross_entropy_loss_and_grad(&logits, &targets, vocab, u32::MAX);
        assert!(loss > 0.0);
        // Masked token must have zero gradient
        assert_eq!(&grad[4..8], &[0.0, 0.0, 0.0, 0.0]);

        let eps = 1e-4_f32;
        for i in 0..4 {
            let mut lp = logits.clone();
            let mut lm = logits.clone();
            lp[i] += eps;
            lm[i] -= eps;
            let (fp, _) = cross_entropy_loss_and_grad(&lp, &targets, vocab, u32::MAX);
            let (fm, _) = cross_entropy_loss_and_grad(&lm, &targets, vocab, u32::MAX);
            let num = (fp - fm) / (2.0 * eps);
            assert!(
                (grad[i] - num).abs() < 1e-3,
                "idx {i}: analytic={} numeric={num}",
                grad[i]
            );
        }
    }

    #[test]
    fn lora_linear_backward_and_adamw_muon_reduce_loss() {
        let x = vec![0.5_f32, -0.25, 1.0, 0.75];
        let target = [1.0_f32, -0.5, 0.25];
        let mut lora = LoraLinear::new(4, 3, 2, 4.0, 123);
        let mut opt_a = MuonState::new(2, 4);
        let mut opt_b = AdamWState::new(3 * 2);

        let mut initial_loss = 0.0_f32;
        let mut final_loss = 0.0_f32;
        for step in 0..40 {
            lora.zero_grad();
            let mut out = vec![0.0_f32; 3];
            let h = lora.forward_add(&x, &mut out);
            let mut loss = 0.0_f32;
            let mut d_out = vec![0.0_f32; 3];
            for i in 0..3 {
                let err = out[i] - target[i];
                loss += 0.5 * err * err;
                d_out[i] = err;
            }
            if step == 0 {
                initial_loss = loss;
            }
            final_loss = loss;
            let _ = lora.backward(&x, &h, &d_out);
            opt_a.step_update(&mut lora.a, &lora.grad_a, 0.05, 0.9, 0.0, 3);
            opt_b.step_update(&mut lora.b, &lora.grad_b, 0.05, 0.9, 0.999, 1e-8, 0.0);
        }
        assert!(
            final_loss < initial_loss * 0.05,
            "expected loss to drop sharply: initial={initial_loss} final={final_loss}"
        );
    }

    #[test]
    fn grpo_advantages_and_clipped_policy_loss_work() {
        let adv = compute_grpo_advantages(&[0.0, 1.0, 0.0, 1.0]);
        assert!(adv[0] < 0.0 && adv[1] > 0.0);
        assert!((adv.iter().sum::<f32>()).abs() < 1e-5);

        let (loss, grad) = grpo_policy_loss_and_grad(
            &[-1.0, -0.5],
            &[-1.0, -0.5],
            &[-1.0, -0.5],
            &[-1.0, 1.0],
            0.2,
            0.01,
        );
        assert!(loss.is_finite());
        // Positive advantage pushes logprob up (negative grad), negative pushes down (positive grad)
        assert!(grad[0] > 0.0);
        assert!(grad[1] < 0.0);
    }

    #[test]
    fn muon_all_1d_diagonal_matches_dense_newton_schulz_exactly() {
        let g = [0.4_f32, -1.2, 0.8, 0.05];
        let n = g.len();
        let mut dense_g = vec![0.0_f32; n * n];
        for i in 0..n {
            dense_g[i * n + i] = g[i];
        }
        let mut p_1d = vec![1.0_f32; n];
        let mut p_2d = vec![1.0_f32; n * n];

        let mut opt_1d = MuonAllState::new_vector(n);
        let mut opt_2d = MuonAllState::new_matrix(n, n);
        opt_1d.step_update(&mut p_1d, &g, 0.02, 0.95, true, 0.0, 6);
        opt_2d.step_update(&mut p_2d, &dense_g, 0.02, 0.95, true, 0.0, 6);

        for i in 0..n {
            let diff = (p_1d[i] - p_2d[i * n + i]).abs();
            assert!(
                diff < 1e-5,
                "dim {i}: 1d={} dense_diag={} diff={diff}",
                p_1d[i],
                p_2d[i * n + i]
            );
        }
    }

    #[test]
    fn clip_grad_norm_zeros_infinite_grads_and_zero_max_norm() {
        let mut g1 = [1.0_f32, f32::INFINITY];
        let mut g2 = [2.0_f32, -3.0];
        let norm = clip_grad_norm(&mut [&mut g1, &mut g2], 1.0);
        assert!(!norm.is_finite());
        assert_eq!(g1, [0.0, 0.0]);
        assert_eq!(g2, [0.0, 0.0]);

        let mut g3 = [3.0_f32, 4.0];
        let norm3 = clip_grad_norm(&mut [&mut g3], 0.0);
        assert!((norm3 - 5.0).abs() < 1e-5);
        assert_eq!(g3, [0.0, 0.0]);
    }

    #[test]
    fn lora_linear_parallel_matches_scalar_math() {
        let in_dim = 8;
        let out_dim = PAR_LORA_THRESHOLD;
        let rank = 4;
        let mut lora = LoraLinear::new(in_dim, out_dim, rank, 8.0, 77);
        for (i, b) in lora.b.iter_mut().enumerate() {
            *b = ((i % 13) as f32 - 6.0) * 0.01;
        }
        let x: Vec<f32> = (0..in_dim).map(|i| (i as f32 - 3.5) * 0.2).collect();
        let mut out = vec![0.25_f32; out_dim];
        let h = lora.forward_add(&x, &mut out);
        let d_out: Vec<f32> = (0..out_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let d_x = lora.backward(&x, &h, &d_out);

        for o in [0usize, 1023, out_dim - 1] {
            let b_row = &lora.b[o * rank..(o + 1) * rank];
            let expected_out =
                0.25 + lora.scale * b_row.iter().zip(h.iter()).map(|(&b, &hv)| b * hv).sum::<f32>();
            assert!((out[o] - expected_out).abs() < 1e-5);
            for r in 0..rank {
                assert!((lora.grad_b[o * rank + r] - lora.scale * d_out[o] * h[r]).abs() < 1e-5);
            }
        }
        assert!(d_x.iter().all(|v| v.is_finite()));
    }
}
