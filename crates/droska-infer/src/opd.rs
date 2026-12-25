//! On-policy distillation (OPD) teacher target structures, top-K extraction, and KL loss kernels.

use serde::{Deserialize, Serialize};

use crate::error::InferError;

/// Per-position teacher score entry stored in scored OPD rollout JSONL files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenTeacherScore {
    pub position: usize,
    pub target_token: u32,
    pub target_logprob: f32,
    pub log_z: f32,
    #[serde(default)]
    pub top_k_ids: Vec<u32>,
    #[serde(default)]
    pub top_k_logits: Vec<f32>,
}

/// One line of the shared `scored_opd_rollouts.jsonl` contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredOpdRollout {
    pub task_id: String,
    pub passed: bool,
    pub token_ids: Vec<u32>,
    pub assistant_mask: Vec<bool>,
    pub student_logprobs: Vec<f32>,
    pub teacher_scores: Vec<TokenTeacherScore>,
}

impl ScoredOpdRollout {
    /// Validate sequence mask and teacher score alignment against the shared JSONL contract.
    pub fn validate(&self) -> Result<(), InferError> {
        if self.assistant_mask.len() != self.token_ids.len() {
            return Err(InferError::ShapeMismatch(format!(
                "rollout {}: assistant_mask len {} != token_ids len {}",
                self.task_id,
                self.assistant_mask.len(),
                self.token_ids.len()
            )));
        }
        let score_positions: Vec<usize> = (1..self.token_ids.len())
            .filter(|&i| self.assistant_mask[i])
            .map(|i| i - 1)
            .collect();
        if self.student_logprobs.len() != score_positions.len() {
            return Err(InferError::ShapeMismatch(format!(
                "rollout {}: student_logprobs len {} != score_positions len {}",
                self.task_id,
                self.student_logprobs.len(),
                score_positions.len()
            )));
        }
        for ts in &self.teacher_scores {
            if ts.position + 1 >= self.token_ids.len() || !self.assistant_mask[ts.position + 1] {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: teacher_score position {} is not a masked assistant prediction slot",
                    self.task_id, ts.position
                )));
            }
            if ts.target_token != self.token_ids[ts.position + 1] {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: teacher_score target_token {} at pos {} != token_ids[{}] ({})",
                    self.task_id,
                    ts.target_token,
                    ts.position,
                    ts.position + 1,
                    self.token_ids[ts.position + 1]
                )));
            }
            if ts.top_k_ids.len() != ts.top_k_logits.len() {
                return Err(InferError::ShapeMismatch(format!(
                    "rollout {}: top_k_ids len {} != top_k_logits len {} at pos {}",
                    self.task_id,
                    ts.top_k_ids.len(),
                    ts.top_k_logits.len(),
                    ts.position
                )));
            }
        }
        Ok(())
    }
}

/// Resolved single-position OPD teacher target indexed into the student's `lm_head` vocabulary.
#[derive(Debug, Clone)]
pub struct OpdTarget {
    pub position: usize,
    pub target_token: usize,
    pub target_logprob: f32,
    pub log_z: f32,
    pub top_k_ids: Vec<usize>,
    pub top_k_logits: Vec<f32>,
}

/// OPD distillation divergence mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpdLossMode {
    /// Single-sample Schulman k3 unbiased reverse KL estimator at `target_token`.
    ScalarReverseKl,
    /// Temperature-scaled exact top-K + residual tail hybrid KL:
    /// `T^2 * (fkl_weight * KL(p_t || p_s) + (1 - fkl_weight) * KL(p_s || p_t))`.
    TopKHybridKl { fkl_weight: f32, temperature: f32 },
}

/// Compute exact `logsumexp(logits)` (accumulated in FP64) and extract the top-`k` `(token_id, logit)` pairs.
///
/// Ties are broken by ascending token ID. When `k == 0`, returns empty ID and logit vectors.
pub fn extract_topk_teacher_targets(logits: &[f32], k: usize) -> (f32, Vec<u32>, Vec<f32>) {
    assert!(!logits.is_empty(), "logits must be non-empty");
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_val).exp()).sum();
    let log_z = (max_val + sum_exp.ln()) as f32;

    if k == 0 {
        return (log_z, Vec::new(), Vec::new());
    }

    let keep = k.min(logits.len());
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(keep);

    let top_k_ids = pairs.iter().map(|&(id, _)| id as u32).collect();
    let top_k_logits = pairs.iter().map(|&(_, val)| val).collect();
    (log_z, top_k_ids, top_k_logits)
}

/// Compute the Schulman k3 scalar reverse KL estimator at `target_token` and write its scaled
/// gradient w.r.t. `logits` into `d_logits`.
///
/// Returns the unscaled loss `exp(diff) - diff - 1`, where `diff = (teacher_logprob - student_logprob).clamp(-20, 20)`.
pub fn opd_scalar_rkl_step_into(
    logits: &[f32],
    target_token: usize,
    teacher_logprob: f32,
    scale: f32,
    d_logits: &mut [f32],
) -> f32 {
    assert_eq!(logits.len(), d_logits.len());
    assert!(
        target_token < logits.len(),
        "target_token {target_token} >= vocab_size {}",
        logits.len()
    );

    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut sum_exp = 0.0_f64;
    for (dst, &v) in d_logits.iter_mut().zip(logits.iter()) {
        let e = ((v as f64) - max_val).exp();
        *dst = e as f32;
        sum_exp += e;
    }
    let inv_sum = sum_exp.recip();
    let student_lp = ((logits[target_token] as f64) - max_val) - sum_exp.ln();
    let diff = ((teacher_logprob as f64) - student_lp).clamp(-20.0, 20.0);
    let exp_diff = diff.exp();
    let loss = (exp_diff - diff - 1.0) as f32;
    let d_lp = (1.0 - exp_diff) * (scale as f64);

    for (dst, &v) in d_logits.iter_mut().zip(logits.iter()) {
        let p = ((v as f64) - max_val).exp() * inv_sum;
        *dst = (-d_lp * p) as f32;
    }
    d_logits[target_token] += d_lp as f32;
    loss
}

#[inline]
fn logaddexp_f64(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Compute exact FP32 (with FP64 reductions) hybrid forward + reverse KL over top-K tokens plus
/// residual tail mass using the teacher's exact full-vocab `log_z`, writing scaled gradient
/// w.r.t. student `logits` into `d_logits`.
///
/// Loss: `T^2 * (fkl_weight * KL(p_t || p_s) + (1 - fkl_weight) * KL(p_s || p_t))`.
/// At `T == 1.0`, the teacher partition probabilities `(p_t(i) for i in K, p_t(R))` are exact.
/// For `T != 1.0` with non-empty tail `R`, tail mass is temperature-scaled under the uniform-tail
/// log-sum-exp identity `log_z_R(T) = log_z_R / T + (1 - 1/T) * ln(|R|)`.
#[allow(clippy::too_many_arguments)]
pub fn opd_topk_hybrid_kl_step_into(
    logits: &[f32],
    top_k_ids: &[usize],
    top_k_logits: &[f32],
    teacher_log_z: f32,
    fkl_weight: f32,
    temperature: f32,
    scale: f32,
    d_logits: &mut [f32],
) -> f32 {
    let vocab = logits.len();
    assert_eq!(vocab, d_logits.len());
    assert_eq!(top_k_ids.len(), top_k_logits.len());
    assert!(
        temperature.is_finite() && temperature > 0.0,
        "temperature must be finite and > 0, got {temperature}"
    );
    assert!(
        fkl_weight.is_finite() && (0.0..=1.0).contains(&fkl_weight),
        "fkl_weight must be in [0, 1], got {fkl_weight}"
    );

    let t = temperature as f64;
    let inv_t = t.recip();
    let alpha = fkl_weight as f64;
    let beta = 1.0 - alpha;

    let mut is_topk = vec![false; vocab];
    for &id in top_k_ids {
        assert!(id < vocab, "top_k_id {id} >= vocab_size {vocab}");
        debug_assert!(!is_topk[id], "duplicate top_k_id {id}");
        is_topk[id] = true;
    }

    // Teacher partition distribution over (top-K, residual tail R) in FP64.
    let log_z_t1 = teacher_log_z as f64;
    let mut sum_p_t1_k = 0.0_f64;
    for &tl in top_k_logits {
        sum_p_t1_k += ((tl as f64) - log_z_t1).exp();
    }
    let tail_count = vocab - top_k_ids.len();
    let p_t1_r = if tail_count > 0 {
        (1.0 - sum_p_t1_k).max(0.0)
    } else {
        0.0
    };

    let mut log_z_tk = f64::NEG_INFINITY;
    for &tl in top_k_logits {
        log_z_tk = logaddexp_f64(log_z_tk, (tl as f64) * inv_t);
    }
    let has_t_tail = tail_count > 0 && p_t1_r > 1e-12;
    let log_z_t_r = if has_t_tail {
        let log_z_r1 = log_z_t1 + p_t1_r.ln();
        log_z_r1 * inv_t + (1.0 - inv_t) * (tail_count as f64).ln()
    } else {
        f64::NEG_INFINITY
    };
    let log_z_t = logaddexp_f64(log_z_tk, log_z_t_r);

    let mut p_t_k = Vec::with_capacity(top_k_ids.len());
    let mut log_p_t_k = Vec::with_capacity(top_k_ids.len());
    for &tl in top_k_logits {
        let lp = (tl as f64) * inv_t - log_z_t;
        log_p_t_k.push(lp);
        p_t_k.push(lp.exp());
    }
    let (p_t_r, log_p_t_r) = if has_t_tail {
        let lp = log_z_t_r - log_z_t;
        (lp.exp(), lp)
    } else {
        const TAIL_FLOOR_LOG: f64 = -27.631_021_115_928_547; // ln(1e-12)
        (0.0, TAIL_FLOOR_LOG)
    };

    // Student distribution over full vocab in FP64 without catastrophic tail cancellation.
    let max_z_s = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 * inv_t;
    let mut sum_k_exp = 0.0_f64;
    let mut sum_r_exp = 0.0_f64;
    for (j, &l) in logits.iter().enumerate() {
        let e = ((l as f64) * inv_t - max_z_s).exp();
        if is_topk[j] {
            sum_k_exp += e;
        } else {
            sum_r_exp += e;
        }
    }
    let sum_all_exp = sum_k_exp + sum_r_exp;
    let log_z_s = max_z_s + sum_all_exp.ln();
    let inv_sum_all = sum_all_exp.recip();

    let (p_s_r, log_p_s_r) = if tail_count > 0 && sum_r_exp > 0.0 {
        (sum_r_exp * inv_sum_all, sum_r_exp.ln() - sum_all_exp.ln())
    } else {
        (0.0, f64::NEG_INFINITY)
    };

    // Forward KL and Reverse KL over the exact (K, R) partition.
    let mut fkl = 0.0_f64;
    let mut rkl = 0.0_f64;
    let mut d_logits_t_k = Vec::with_capacity(top_k_ids.len());
    for (idx, &id) in top_k_ids.iter().enumerate() {
        let z_s = (logits[id] as f64) * inv_t;
        let lp_s = z_s - log_z_s;
        let p_s = lp_s.exp();
        let pt = p_t_k[idx];
        let lp_t = log_p_t_k[idx];
        if pt > 0.0 {
            fkl += pt * (lp_t - lp_s);
        }
        let delta = lp_s - lp_t;
        if p_s > 0.0 {
            rkl += p_s * delta;
        }
        d_logits_t_k.push((p_s, pt, delta));
    }

    let delta_r = if tail_count > 0 && p_s_r > 0.0 {
        if p_t_r > 0.0 {
            fkl += p_t_r * (log_p_t_r - log_p_s_r);
        }
        let dr = log_p_s_r - log_p_t_r;
        rkl += p_s_r * dr;
        dr
    } else {
        0.0
    };

    // dL / d(logits[j]) = scale * T * (alpha * dFKL/dz_s[j] + beta * dRKL/dz_s[j]).
    let grad_scale = (scale as f64) * t;
    let fkl_tail_factor = if p_s_r > 0.0 {
        1.0 - p_t_r / p_s_r
    } else {
        1.0
    };
    let tail_coeff = alpha * fkl_tail_factor + beta * (delta_r - rkl);
    for (j, (&l, dst)) in logits.iter().zip(d_logits.iter_mut()).enumerate() {
        if !is_topk[j] {
            let p_s = ((l as f64) * inv_t - max_z_s).exp() * inv_sum_all;
            *dst = (grad_scale * p_s * tail_coeff) as f32;
        }
    }
    for (idx, &id) in top_k_ids.iter().enumerate() {
        let (p_s, pt, delta) = d_logits_t_k[idx];
        let dfkl = p_s - pt;
        let drkl = p_s * (delta - rkl);
        d_logits[id] = (grad_scale * (alpha * dfkl + beta * drkl)) as f32;
    }

    (t * t * (alpha * fkl + beta * rkl)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_topk_teacher_targets_matches_exact_logsumexp_and_tie_breaks() {
        let logits = vec![1.0_f32, 3.0, -0.5, 3.0, 2.0];
        let (log_z, ids, vals) = extract_topk_teacher_targets(&logits, 3);
        let expected_z = logits
            .iter()
            .map(|&v| (v as f64).exp())
            .sum::<f64>()
            .ln() as f32;
        assert!((log_z - expected_z).abs() < 1e-6);
        assert_eq!(ids, vec![1, 3, 4]);
        assert_eq!(vals, vec![3.0, 3.0, 2.0]);

        let (log_z0, ids0, vals0) = extract_topk_teacher_targets(&logits, 0);
        assert!((log_z0 - expected_z).abs() < 1e-6);
        assert!(ids0.is_empty() && vals0.is_empty());
    }

    #[test]
    fn scalar_rkl_matches_finite_differences_and_vanishes_at_teacher() {
        let teacher_logits = vec![1.1_f32, -0.4, 2.0, 0.3, -1.2];
        let (t_log_z, _, _) = extract_topk_teacher_targets(&teacher_logits, 0);
        let target = 2usize;
        let teacher_lp = teacher_logits[target] - t_log_z;

        // Zero loss and zero grad when student matches teacher.
        let mut d_zero = vec![0.0_f32; teacher_logits.len()];
        let zero_loss = opd_scalar_rkl_step_into(&teacher_logits, target, teacher_lp, 1.0, &mut d_zero);
        assert!(zero_loss.abs() < 1e-6, "zero_loss={zero_loss}");
        for &g in &d_zero {
            assert!(g.abs() < 1e-6, "grad={g}");
        }

        let student_logits = vec![-0.3_f32, 0.8, 0.1, 1.4, -0.7];
        let scale = 0.37_f32;
        let mut grad = vec![0.0_f32; student_logits.len()];
        let loss = opd_scalar_rkl_step_into(&student_logits, target, teacher_lp, scale, &mut grad);
        assert!(loss > 0.0);

        let eps = 1e-3_f32;
        for i in 0..student_logits.len() {
            let mut lp = student_logits.clone();
            let mut lm = student_logits.clone();
            lp[i] += eps;
            lm[i] -= eps;
            let mut dummy = vec![0.0_f32; student_logits.len()];
            let fp = opd_scalar_rkl_step_into(&lp, target, teacher_lp, scale, &mut dummy);
            let fm = opd_scalar_rkl_step_into(&lm, target, teacher_lp, scale, &mut dummy);
            let num = scale * (fp - fm) / (2.0 * eps);
            assert!(
                (grad[i] - num).abs() < 1e-4,
                "idx {i}: analytic={} numeric={num}",
                grad[i]
            );
        }
    }

    #[test]
    fn topk_hybrid_kl_matches_finite_differences_across_weights_and_temperatures() {
        let teacher_logits = vec![2.2_f32, 1.5, -0.3, 0.4, -1.1, 0.8, -0.9, 1.0];
        let student_logits = vec![0.1_f32, 1.9, 0.7, -0.5, 0.3, -0.2, 0.5, -1.0];
        let (t_log_z, top_k_ids_u32, top_k_logits) =
            extract_topk_teacher_targets(&teacher_logits, 3);
        let top_k_ids: Vec<usize> = top_k_ids_u32.into_iter().map(|v| v as usize).collect();

        for &fkl_weight in &[0.0_f32, 0.5, 1.0] {
            for &temperature in &[0.7_f32, 1.0, 1.8] {
                let scale = 0.65_f32;
                let mut grad = vec![0.0_f32; student_logits.len()];
                let loss = opd_topk_hybrid_kl_step_into(
                    &student_logits,
                    &top_k_ids,
                    &top_k_logits,
                    t_log_z,
                    fkl_weight,
                    temperature,
                    scale,
                    &mut grad,
                );
                assert!(loss >= 0.0 && loss.is_finite());

                // At T=1.0, loss and grad must vanish when student equals teacher.
                if (temperature - 1.0).abs() < 1e-6 {
                    let mut d_zero = vec![0.0_f32; teacher_logits.len()];
                    let zloss = opd_topk_hybrid_kl_step_into(
                        &teacher_logits,
                        &top_k_ids,
                        &top_k_logits,
                        t_log_z,
                        fkl_weight,
                        temperature,
                        scale,
                        &mut d_zero,
                    );
                    assert!(zloss.abs() < 1e-6, "zloss={zloss}");
                    for &g in &d_zero {
                        assert!(g.abs() < 1e-6, "g={g}");
                    }
                }

                let eps = 1e-3_f32;
                for i in 0..student_logits.len() {
                    let mut lp = student_logits.clone();
                    let mut lm = student_logits.clone();
                    lp[i] += eps;
                    lm[i] -= eps;
                    let mut dummy = vec![0.0_f32; student_logits.len()];
                    let fp = opd_topk_hybrid_kl_step_into(
                        &lp,
                        &top_k_ids,
                        &top_k_logits,
                        t_log_z,
                        fkl_weight,
                        temperature,
                        scale,
                        &mut dummy,
                    );
                    let fm = opd_topk_hybrid_kl_step_into(
                        &lm,
                        &top_k_ids,
                        &top_k_logits,
                        t_log_z,
                        fkl_weight,
                        temperature,
                        scale,
                        &mut dummy,
                    );
                    let num = scale * (fp - fm) / (2.0 * eps);
                    assert!(
                        (grad[i] - num).abs() < 5e-4,
                        "fkl={fkl_weight} T={temperature} idx={i}: analytic={} numeric={num}",
                        grad[i]
                    );
                }
            }
        }
    }

    #[test]
    fn topk_hybrid_kl_handles_full_vocab_coverage_without_tail() {
        let teacher_logits = vec![1.5_f32, -0.2, 0.7, -1.0];
        let student_logits = vec![0.0_f32, 0.8, -0.3, 1.2];
        let (t_log_z, ids_u32, top_k_logits) =
            extract_topk_teacher_targets(&teacher_logits, teacher_logits.len());
        let ids: Vec<usize> = ids_u32.into_iter().map(|v| v as usize).collect();

        let mut grad = vec![0.0_f32; 4];
        let loss = opd_topk_hybrid_kl_step_into(
            &student_logits,
            &ids,
            &top_k_logits,
            t_log_z,
            0.4,
            1.3,
            1.0,
            &mut grad,
        );
        assert!(loss > 0.0 && loss.is_finite());

        let eps = 1e-3_f32;
        for i in 0..4 {
            let mut lp = student_logits.clone();
            let mut lm = student_logits.clone();
            lp[i] += eps;
            lm[i] -= eps;
            let mut dummy = vec![0.0_f32; 4];
            let fp = opd_topk_hybrid_kl_step_into(&lp, &ids, &top_k_logits, t_log_z, 0.4, 1.3, 1.0, &mut dummy);
            let fm = opd_topk_hybrid_kl_step_into(&lm, &ids, &top_k_logits, t_log_z, 0.4, 1.3, 1.0, &mut dummy);
            let num = (fp - fm) / (2.0 * eps);
            assert!((grad[i] - num).abs() < 5e-4, "idx={i}: analytic={} numeric={num}", grad[i]);
        }
    }

    #[test]
    fn scored_opd_rollout_validates_mask_and_omitted_topk() {
        let line = r#"{"task_id":"t1","passed":true,"token_ids":[1,2,3,4],"assistant_mask":[false,false,true,true],"student_logprobs":[-0.5,-0.2],"teacher_scores":[{"position":1,"target_token":3,"target_logprob":-0.3,"log_z":2.1}]}"#;
        let rollout: ScoredOpdRollout = serde_json::from_str(line).unwrap();
        rollout.validate().unwrap();
        assert!(rollout.teacher_scores[0].top_k_ids.is_empty());
        assert!(rollout.teacher_scores[0].top_k_logits.is_empty());
    }
}
