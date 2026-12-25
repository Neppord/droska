//! On-policy distillation (OPD) teacher target structures, top-K extraction, and KL loss kernels.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::InferError;

const HUBER_DELTA: f64 = 20.0;
const TAIL_FLOOR_LOG: f64 = -27.631_021_115_928_547; // ln(1e-12)
const SUBNORMAL_TAIL_SUM_THRESHOLD: f64 = 1e-30;

/// Per-position teacher score entry stored in scored OPD rollout JSONL files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenTeacherScore {
    pub position: usize,
    pub target_token: u32,
    pub target_logprob: f32,
    pub log_z: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_tail_z: Option<f64>,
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
    /// Validate sequence mask, finite floats, uniqueness, and teacher score alignment against the shared JSONL contract.
    pub fn validate(&self) -> Result<(), InferError> {
        if self.assistant_mask.len() != self.token_ids.len() {
            return Err(InferError::ShapeMismatch(format!(
                "rollout {}: assistant_mask len {} != token_ids len {}",
                self.task_id,
                self.assistant_mask.len(),
                self.token_ids.len()
            )));
        }
        let score_positions_len = (1..self.token_ids.len())
            .filter(|&i| self.assistant_mask[i])
            .count();
        if self.student_logprobs.len() != score_positions_len {
            return Err(InferError::ShapeMismatch(format!(
                "rollout {}: student_logprobs len {} != score_positions len {}",
                self.task_id,
                self.student_logprobs.len(),
                score_positions_len
            )));
        }
        for (i, &lp) in self.student_logprobs.iter().enumerate() {
            if !lp.is_finite() {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: student_logprobs[{i}] must be finite, got {lp}",
                    self.task_id
                )));
            }
        }
        let mut seen_positions = HashSet::with_capacity(self.teacher_scores.len());
        let mut seen_topk = HashSet::new();
        for ts in &self.teacher_scores {
            let Some(next_pos) = ts.position.checked_add(1) else {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: teacher_score position {} overflows",
                    self.task_id, ts.position
                )));
            };
            if next_pos >= self.token_ids.len() || !self.assistant_mask[next_pos] {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: teacher_score position {} is not a masked assistant prediction slot",
                    self.task_id, ts.position
                )));
            }
            if !seen_positions.insert(ts.position) {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: duplicate teacher_score position {}",
                    self.task_id, ts.position
                )));
            }
            if ts.target_token != self.token_ids[next_pos] {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: teacher_score target_token {} at pos {} != token_ids[{next_pos}] ({})",
                    self.task_id,
                    ts.target_token,
                    ts.position,
                    self.token_ids[next_pos]
                )));
            }
            if !ts.target_logprob.is_finite() {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: target_logprob must be finite at pos {}, got {}",
                    self.task_id, ts.position, ts.target_logprob
                )));
            }
            if !ts.log_z.is_finite() {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: log_z must be finite at pos {}, got {}",
                    self.task_id, ts.position, ts.log_z
                )));
            }
            if let Some(ltz) = ts.log_tail_z
                && !ltz.is_finite()
            {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: log_tail_z must be finite at pos {}, got {ltz}",
                    self.task_id, ts.position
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
            seen_topk.clear();
            for (&id, &logit) in ts.top_k_ids.iter().zip(&ts.top_k_logits) {
                if !logit.is_finite() {
                    return Err(InferError::InvalidConfig(format!(
                        "rollout {}: top_k_logit must be finite at pos {} for token {id}, got {logit}",
                        self.task_id, ts.position
                    )));
                }
                if !seen_topk.insert(id) {
                    return Err(InferError::InvalidConfig(format!(
                        "rollout {}: duplicate top_k_id {id} at pos {}",
                        self.task_id, ts.position
                    )));
                }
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
    pub log_z: f64,
    pub log_tail_z: Option<f64>,
    pub top_k_ids: Vec<usize>,
    pub top_k_logits: Vec<f32>,
}

/// OPD distillation divergence mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpdLossMode {
    /// Bounded Huberized squared-log-ratio reverse-KL loss at `target_token`.
    ScalarReverseKl,
    /// Temperature-scaled exact top-K + residual tail hybrid KL:
    /// `T^2 * (fkl_weight * KL(p_t || p_s) + (1 - fkl_weight) * KL(p_s || p_t))`.
    TopKHybridKl { fkl_weight: f32, temperature: f32 },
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

/// Map a validated [`TokenTeacherScore`] into the student's local `lm_head` vocabulary,
/// renormalizing `log_z`, `log_tail_z`, and `target_logprob` when `map_global_to_local` drops
/// any top-K token so dropped top-K mass never leaks into the residual tail `R`.
pub fn resolve_opd_target(
    task_id: &str,
    ts: &TokenTeacherScore,
    require_topk: bool,
    map_global_to_local: impl Fn(u32) -> Option<u32>,
) -> Result<OpdTarget, InferError> {
    let target_token = map_global_to_local(ts.target_token).ok_or_else(|| {
        InferError::InvalidConfig(format!(
            "rollout {task_id}: target_token {} absent from lm_head vocab",
            ts.target_token
        ))
    })? as usize;

    let mut top_k_ids = Vec::with_capacity(ts.top_k_ids.len());
    let mut top_k_logits = Vec::with_capacity(ts.top_k_logits.len());
    let mut dropped_any = false;
    let mut kept_k_log_z = f64::NEG_INFINITY;
    for (&gid, &logit) in ts.top_k_ids.iter().zip(&ts.top_k_logits) {
        if let Some(lid) = map_global_to_local(gid) {
            top_k_ids.push(lid as usize);
            top_k_logits.push(logit);
            kept_k_log_z = logaddexp_f64(kept_k_log_z, logit as f64);
        } else {
            dropped_any = true;
        }
    }
    if require_topk && top_k_ids.is_empty() {
        return Err(InferError::InvalidConfig(format!(
            "rollout {task_id}: topk-hybrid requires non-empty top_k_ids at pos {}",
            ts.position
        )));
    }

    let (log_z, log_tail_z, target_logprob) = if dropped_any {
        let orig_tail_log_z = if let Some(ltz) = ts.log_tail_z {
            ltz
        } else {
            let mut sum_p_t1_k = 0.0_f64;
            for &tl in &ts.top_k_logits {
                sum_p_t1_k += ((tl as f64) - ts.log_z).exp();
            }
            let p_t1_r = (1.0 - sum_p_t1_k).max(0.0);
            if p_t1_r > 1e-12 {
                ts.log_z + p_t1_r.ln()
            } else {
                f64::NEG_INFINITY
            }
        };
        let new_log_z = logaddexp_f64(kept_k_log_z, orig_tail_log_z);
        let new_target_lp = if new_log_z.is_finite() {
            ((ts.target_logprob as f64) + ts.log_z - new_log_z) as f32
        } else {
            ts.target_logprob
        };
        (new_log_z, Some(orig_tail_log_z), new_target_lp)
    } else {
        (ts.log_z, ts.log_tail_z, ts.target_logprob)
    };

    Ok(OpdTarget {
        position: ts.position,
        target_token,
        target_logprob,
        log_z,
        log_tail_z,
        top_k_ids,
        top_k_logits,
    })
}

/// Compute exact FP64 `log_z = logsumexp(logits)`, optional exact FP64 residual-tail
/// `log_tail_z` (`None` when `k == 0 || k >= logits.len()`), and extract the top-`k`
/// `(token_id, logit)` pairs using `select_nth_unstable_by`.
///
/// Ties are broken by ascending token ID.
pub fn extract_topk_teacher_targets(
    logits: &[f32],
    k: usize,
) -> (f64, Option<f64>, Vec<u32>, Vec<f32>) {
    assert!(!logits.is_empty(), "logits must be non-empty");
    if k == 0 {
        let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let log_z = if max_val.is_finite() {
            let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_val).exp()).sum();
            max_val + sum_exp.ln()
        } else {
            max_val
        };
        return (log_z, None, Vec::new(), Vec::new());
    }

    let keep = k.min(logits.len());
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    if keep < logits.len() {
        pairs.select_nth_unstable_by(keep, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
    pairs[..keep].sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k_max = pairs[0].1 as f64;
    let log_k_z = if k_max.is_finite() {
        let sum_k: f64 = pairs[..keep]
            .iter()
            .map(|&(_, v)| ((v as f64) - k_max).exp())
            .sum();
        k_max + sum_k.ln()
    } else {
        k_max
    };

    let (log_z, log_tail_z) = if keep < logits.len() {
        let tail_slice = &pairs[keep..];
        let tail_max = tail_slice
            .iter()
            .map(|&(_, v)| v)
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let ltz = if tail_max.is_finite() {
            let tail_sum: f64 = tail_slice
                .iter()
                .map(|&(_, v)| ((v as f64) - tail_max).exp())
                .sum();
            tail_max + tail_sum.ln()
        } else {
            tail_max
        };
        (logaddexp_f64(log_k_z, ltz), Some(ltz))
    } else {
        (log_k_z, None)
    };

    let top_k_ids = pairs[..keep].iter().map(|&(id, _)| id as u32).collect();
    let top_k_logits = pairs[..keep].iter().map(|&(_, val)| val).collect();
    (log_z, log_tail_z, top_k_ids, top_k_logits)
}

/// Compute the bounded Huberized squared-log-ratio reverse-KL loss at `target_token` and write
/// its scaled gradient w.r.t. `logits` into `d_logits` in a single `exp()` pass.
///
/// With `d = lp_s - lp_t` in FP64:
/// - `|d| <= 20.0`: `L = 0.5 * d * d`, `dL/dlp_s = d`
/// - `|d| > 20.0`: `L = 20.0 * |d| - 200.0`, `dL/dlp_s = 20.0 * d.signum()`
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
    let mut sum_other = 0.0_f64;
    let mut e_target = 0.0_f64;
    for (j, (dst, &v)) in d_logits.iter_mut().zip(logits.iter()).enumerate() {
        let e = ((v as f64) - max_val).exp();
        *dst = e as f32;
        if j == target_token {
            e_target = e;
        } else {
            sum_other += e;
        }
    }
    let sum_exp = sum_other + e_target;
    let inv_sum = sum_exp.recip();
    let student_lp = ((logits[target_token] as f64) - max_val) - sum_exp.ln();
    let d = student_lp - (teacher_logprob as f64);
    let abs_d = d.abs();
    let (loss, d_l_dlp) = if abs_d <= HUBER_DELTA {
        (0.5 * d * d, d)
    } else {
        (
            HUBER_DELTA * abs_d - 0.5 * HUBER_DELTA * HUBER_DELTA,
            HUBER_DELTA * d.signum(),
        )
    };
    let d_lp = d_l_dlp * (scale as f64);
    let neg_d_lp_inv = -d_lp * inv_sum;

    for dst in d_logits.iter_mut() {
        *dst = (neg_d_lp_inv * (*dst as f64)) as f32;
    }
    let p_target = e_target * inv_sum;
    let one_minus_p_target = if p_target > 0.5 {
        sum_other * inv_sum
    } else {
        1.0 - p_target
    };
    d_logits[target_token] = (d_lp * one_minus_p_target) as f32;
    loss as f32
}

/// Compute exact FP32 (with FP64 reductions) hybrid forward + reverse KL over top-K tokens plus
/// residual tail mass using the teacher's exact full-vocab `log_z` (and optional exact
/// `teacher_log_tail_z`), writing scaled gradient w.r.t. student `logits` into `d_logits`.
///
/// `is_topk` must have length `logits.len()` and contain all `false` on entry; it is cleared
/// back to all `false` in `O(K)` before returning.
#[allow(clippy::too_many_arguments)]
pub fn opd_topk_hybrid_kl_step_into(
    logits: &[f32],
    top_k_ids: &[usize],
    top_k_logits: &[f32],
    teacher_log_z: f64,
    teacher_log_tail_z: Option<f64>,
    fkl_weight: f32,
    temperature: f32,
    scale: f32,
    is_topk: &mut [bool],
    d_logits: &mut [f32],
) -> f32 {
    let vocab = logits.len();
    assert_eq!(vocab, d_logits.len());
    assert_eq!(vocab, is_topk.len());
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

    for &id in top_k_ids {
        assert!(id < vocab, "top_k_id {id} >= vocab_size {vocab}");
        assert!(!is_topk[id], "duplicate top_k_id {id} or dirty is_topk buffer");
        is_topk[id] = true;
    }

    // Teacher partition distribution over (top-K, residual tail R) in FP64.
    let tail_count = vocab - top_k_ids.len();
    let mut log_z_tk = f64::NEG_INFINITY;
    for &tl in top_k_logits {
        log_z_tk = logaddexp_f64(log_z_tk, (tl as f64) * inv_t);
    }
    let log_z_r1 = if tail_count == 0 {
        f64::NEG_INFINITY
    } else if let Some(ltz) = teacher_log_tail_z {
        ltz
    } else {
        let mut sum_p_t1_k = 0.0_f64;
        for &tl in top_k_logits {
            sum_p_t1_k += ((tl as f64) - teacher_log_z).exp();
        }
        let p_t1_r = (1.0 - sum_p_t1_k).max(0.0);
        if p_t1_r > 1e-12 {
            teacher_log_z + p_t1_r.ln()
        } else {
            f64::NEG_INFINITY
        }
    };
    let has_t_tail = tail_count > 0 && log_z_r1.is_finite();
    let log_z_t_r = if has_t_tail {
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
        (0.0, TAIL_FLOOR_LOG)
    };

    // Student distribution over full vocab in FP64 with a single `exp()` pass.
    let max_z_s = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 * inv_t;
    let mut sum_k_exp = 0.0_f64;
    let mut sum_r_exp = 0.0_f64;
    for (j, (&l, dst)) in logits.iter().zip(d_logits.iter_mut()).enumerate() {
        let e = ((l as f64) * inv_t - max_z_s).exp();
        *dst = e as f32;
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

    let delta_r = if tail_count > 0 {
        if p_s_r > 0.0 {
            if p_t_r > 0.0 {
                fkl += p_t_r * (log_p_t_r - log_p_s_r);
            }
            let dr = log_p_s_r - log_p_t_r;
            rkl += p_s_r * dr;
            dr
        } else {
            if p_t_r > 0.0 {
                fkl += p_t_r * (log_p_t_r - TAIL_FLOOR_LOG);
            }
            0.0
        }
    } else {
        0.0
    };

    // dL / d(logits[j]) = scale * T * (alpha * dFKL/dz_s[j] + beta * dRKL/dz_s[j]).
    let grad_scale = (scale as f64) * t;
    let common_tail_coeff = alpha + beta * (delta_r - rkl);
    let alpha_pt_r = alpha * p_t_r;
    if tail_count > 0 && sum_r_exp > 0.0 {
        if sum_r_exp >= SUBNORMAL_TAIL_SUM_THRESHOLD {
            for (j, dst) in d_logits.iter_mut().enumerate() {
                if !is_topk[j] {
                    let e_j = *dst as f64;
                    let p_s = e_j * inv_sum_all;
                    let r_share = e_j / sum_r_exp;
                    *dst = (grad_scale * (p_s * common_tail_coeff - alpha_pt_r * r_share)) as f32;
                }
            }
        } else {
            // Tail underflowed FP32 (and possibly approached FP64 subnormal range):
            // re-shift tail logits by their own maximum to avoid 0/0 or FP32 flush loss.
            let mut max_r_z = f64::NEG_INFINITY;
            for (j, &l) in logits.iter().enumerate() {
                if !is_topk[j] {
                    let z = (l as f64) * inv_t;
                    if z > max_r_z {
                        max_r_z = z;
                    }
                }
            }
            let mut sum_r_shifted = 0.0_f64;
            for (j, &l) in logits.iter().enumerate() {
                if !is_topk[j] {
                    sum_r_shifted += ((l as f64) * inv_t - max_r_z).exp();
                }
            }
            for (j, (&l, dst)) in logits.iter().zip(d_logits.iter_mut()).enumerate() {
                if !is_topk[j] {
                    let e_j = *dst as f64;
                    let p_s = e_j * inv_sum_all;
                    let r_share = ((l as f64) * inv_t - max_r_z).exp() / sum_r_shifted;
                    *dst = (grad_scale * (p_s * common_tail_coeff - alpha_pt_r * r_share)) as f32;
                }
            }
        }
    } else if tail_count > 0 {
        for (j, dst) in d_logits.iter_mut().enumerate() {
            if !is_topk[j] {
                *dst = 0.0;
            }
        }
    }

    for (idx, &id) in top_k_ids.iter().enumerate() {
        let (p_s, pt, delta) = d_logits_t_k[idx];
        let dfkl = p_s - pt;
        let drkl = p_s * (delta - rkl);
        d_logits[id] = (grad_scale * (alpha * dfkl + beta * drkl)) as f32;
        is_topk[id] = false;
    }

    (t * t * (alpha * fkl + beta * rkl)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_topk_teacher_targets_matches_exact_logsumexp_and_tie_breaks() {
        let logits = vec![1.0_f32, 3.0, -0.5, 3.0, 2.0];
        let (log_z, log_tail_z, ids, vals) = extract_topk_teacher_targets(&logits, 3);
        let expected_z = logits
            .iter()
            .map(|&v| (v as f64).exp())
            .sum::<f64>()
            .ln();
        let expected_tail_z = ((1.0_f64).exp() + (-0.5_f64).exp()).ln();
        assert!((log_z - expected_z).abs() < 1e-12);
        assert!((log_tail_z.unwrap() - expected_tail_z).abs() < 1e-12);
        assert_eq!(ids, vec![1, 3, 4]);
        assert_eq!(vals, vec![3.0, 3.0, 2.0]);

        let (log_z0, ltz0, ids0, vals0) = extract_topk_teacher_targets(&logits, 0);
        assert!((log_z0 - expected_z).abs() < 1e-12);
        assert!(ltz0.is_none());
        assert!(ids0.is_empty() && vals0.is_empty());

        let (log_zf, ltzf, idsf, _) = extract_topk_teacher_targets(&logits, logits.len());
        assert!((log_zf - expected_z).abs() < 1e-12);
        assert!(ltzf.is_none());
        assert_eq!(idsf.len(), logits.len());
    }

    #[test]
    fn scalar_rkl_matches_finite_differences_vanishes_at_teacher_and_huberizes() {
        let teacher_logits = vec![1.1_f32, -0.4, 2.0, 0.3, -1.2];
        let (t_log_z, _, _, _) = extract_topk_teacher_targets(&teacher_logits, 0);
        let target = 2usize;
        let teacher_lp = (teacher_logits[target] as f64 - t_log_z) as f32;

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

        // Huberized linear regime for |d| > 20.0 (both positive and negative).
        let mut g_far = vec![0.0_f32; student_logits.len()];
        let s_lp = {
            let (lz, _, _, _) = extract_topk_teacher_targets(&student_logits, 0);
            student_logits[target] as f64 - lz
        };
        let far_teacher_lp = (s_lp - 25.0) as f32;
        let far_loss = opd_scalar_rkl_step_into(&student_logits, target, far_teacher_lp, 1.0, &mut g_far);
        let d_pos = s_lp - far_teacher_lp as f64;
        assert!((far_loss - (20.0 * d_pos - 200.0) as f32).abs() < 1e-3);
        let neg_teacher_lp = (s_lp + 25.0) as f32;
        let neg_loss = opd_scalar_rkl_step_into(&student_logits, target, neg_teacher_lp, 1.0, &mut g_far);
        let d_neg = s_lp - neg_teacher_lp as f64;
        assert!((neg_loss - (20.0 * d_neg.abs() - 200.0) as f32).abs() < 1e-3);

        // Verify linear derivative magnitude 20.0 * (1 - p_target) against exact FD in |d| > 20.
        let mut g_lin = vec![0.0_f32; student_logits.len()];
        let _ = opd_scalar_rkl_step_into(&student_logits, target, neg_teacher_lp, 1.0, &mut g_lin);
        let eps_lin = 1e-2_f32;
        for i in 0..student_logits.len() {
            let mut lp = student_logits.clone();
            let mut lm = student_logits.clone();
            lp[i] += eps_lin;
            lm[i] -= eps_lin;
            let mut dummy = vec![0.0_f32; student_logits.len()];
            let fp = opd_scalar_rkl_step_into(&lp, target, neg_teacher_lp, 1.0, &mut dummy);
            let fm = opd_scalar_rkl_step_into(&lm, target, neg_teacher_lp, 1.0, &mut dummy);
            let num = (fp - fm) / (2.0 * eps_lin);
            assert!(
                (g_lin[i] - num).abs() < 5e-3,
                "huber idx {i}: analytic={} numeric={num}",
                g_lin[i]
            );
        }
    }

    #[test]
    fn topk_hybrid_kl_matches_finite_differences_across_weights_and_temperatures() {
        let teacher_logits = vec![2.2_f32, 1.5, -0.3, 0.4, -1.1, 0.8, -0.9, 1.0];
        let student_logits = vec![0.1_f32, 1.9, 0.7, -0.5, 0.3, -0.2, 0.5, -1.0];
        let (t_log_z, t_log_tail_z, top_k_ids_u32, top_k_logits) =
            extract_topk_teacher_targets(&teacher_logits, 3);
        let top_k_ids: Vec<usize> = top_k_ids_u32.into_iter().map(|v| v as usize).collect();
        let mut is_topk = vec![false; student_logits.len()];

        for &fkl_weight in &[0.0_f32, 0.5, 1.0] {
            for &temperature in &[0.7_f32, 1.0, 1.8] {
                let scale = 0.65_f32;
                let mut grad = vec![0.0_f32; student_logits.len()];
                let loss = opd_topk_hybrid_kl_step_into(
                    &student_logits,
                    &top_k_ids,
                    &top_k_logits,
                    t_log_z,
                    t_log_tail_z,
                    fkl_weight,
                    temperature,
                    scale,
                    &mut is_topk,
                    &mut grad,
                );
                assert!(is_topk.iter().all(|&b| !b));
                assert!(loss >= 0.0 && loss.is_finite());

                if (temperature - 1.0).abs() < 1e-6 {
                    let mut d_zero = vec![0.0_f32; teacher_logits.len()];
                    let zloss = opd_topk_hybrid_kl_step_into(
                        &teacher_logits,
                        &top_k_ids,
                        &top_k_logits,
                        t_log_z,
                        t_log_tail_z,
                        fkl_weight,
                        temperature,
                        scale,
                        &mut is_topk,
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
                        t_log_tail_z,
                        fkl_weight,
                        temperature,
                        scale,
                        &mut is_topk,
                        &mut dummy,
                    );
                    let fm = opd_topk_hybrid_kl_step_into(
                        &lm,
                        &top_k_ids,
                        &top_k_logits,
                        t_log_z,
                        t_log_tail_z,
                        fkl_weight,
                        temperature,
                        scale,
                        &mut is_topk,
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
        let (t_log_z, t_log_tail_z, ids_u32, top_k_logits) =
            extract_topk_teacher_targets(&teacher_logits, teacher_logits.len());
        assert!(t_log_tail_z.is_none());
        let ids: Vec<usize> = ids_u32.into_iter().map(|v| v as usize).collect();
        let mut is_topk = vec![false; 4];

        let mut grad = vec![0.0_f32; 4];
        let loss = opd_topk_hybrid_kl_step_into(
            &student_logits,
            &ids,
            &top_k_logits,
            t_log_z,
            t_log_tail_z,
            0.4,
            1.3,
            1.0,
            &mut is_topk,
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
            let fp = opd_topk_hybrid_kl_step_into(
                &lp,
                &ids,
                &top_k_logits,
                t_log_z,
                t_log_tail_z,
                0.4,
                1.3,
                1.0,
                &mut is_topk,
                &mut dummy,
            );
            let fm = opd_topk_hybrid_kl_step_into(
                &lm,
                &ids,
                &top_k_logits,
                t_log_z,
                t_log_tail_z,
                0.4,
                1.3,
                1.0,
                &mut is_topk,
                &mut dummy,
            );
            let num = (fp - fm) / (2.0 * eps);
            assert!((grad[i] - num).abs() < 5e-4, "idx={i}: analytic={} numeric={num}", grad[i]);
        }
    }

    #[test]
    fn topk_hybrid_kl_subnormal_and_zero_tail_never_nan() {
        let mut is_topk = vec![false; 4];
        let mut grad = vec![0.0_f32; 4];
        let loss_sub = opd_topk_hybrid_kl_step_into(
            &[720.0, 0.0, 0.0, 0.0],
            &[0],
            &[1.0],
            1.0 + (3.0_f64).exp().ln(), // arbitrary finite tail
            Some(0.0),
            1.0,
            1.0,
            1.0,
            &mut is_topk,
            &mut grad,
        );
        assert!(loss_sub.is_finite());
        assert!(grad.iter().all(|g| g.is_finite()));

        let loss_zero = opd_topk_hybrid_kl_step_into(
            &[1000.0, 0.0, 0.0, 0.0],
            &[0],
            &[1.0],
            logaddexp_f64(1.0, 0.0),
            Some(0.0),
            1.0,
            1.0,
            1.0,
            &mut is_topk,
            &mut grad,
        );
        assert!(loss_zero.is_finite());
        assert!(grad.iter().all(|g| g.is_finite()));
    }

    #[test]
    fn scored_opd_rollout_validates_mask_omitted_topk_duplicates_and_finiteness() {
        let line = r#"{"task_id":"t1","passed":true,"token_ids":[1,2,3,4],"assistant_mask":[false,false,true,true],"student_logprobs":[-0.5,-0.2],"teacher_scores":[{"position":1,"target_token":3,"target_logprob":-0.3,"log_z":2.1}]}"#;
        let rollout: ScoredOpdRollout = serde_json::from_str(line).unwrap();
        rollout.validate().unwrap();
        assert!(rollout.teacher_scores[0].log_tail_z.is_none());
        assert!(rollout.teacher_scores[0].top_k_ids.is_empty());
        assert!(rollout.teacher_scores[0].top_k_logits.is_empty());

        // Duplicate top_k_ids rejected.
        let mut dup_k = rollout.clone();
        dup_k.teacher_scores[0].top_k_ids = vec![3, 3];
        dup_k.teacher_scores[0].top_k_logits = vec![1.0, 0.5];
        assert!(dup_k.validate().is_err());

        // Duplicate position rejected.
        let mut dup_pos = rollout.clone();
        dup_pos.teacher_scores.push(dup_pos.teacher_scores[0].clone());
        assert!(dup_pos.validate().is_err());

        // usize::MAX position rejected without overflow panic.
        let mut ovf = rollout.clone();
        ovf.teacher_scores[0].position = usize::MAX;
        assert!(ovf.validate().is_err());

        // Non-finite floats rejected.
        let mut nan_lz = rollout.clone();
        nan_lz.teacher_scores[0].log_z = f64::NAN;
        assert!(nan_lz.validate().is_err());

        let mut inf_ltz = rollout.clone();
        inf_ltz.teacher_scores[0].log_tail_z = Some(f64::INFINITY);
        assert!(inf_ltz.validate().is_err());

        let mut inf_slp = rollout.clone();
        inf_slp.student_logprobs[0] = f32::NEG_INFINITY;
        assert!(inf_slp.validate().is_err());
    }
}
