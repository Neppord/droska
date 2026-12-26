//! Exact two-level bit-plane (`MSB-4` + `BIT-3`) branch-and-bound top-K projection for `lm_head`.
//!
//! Guarantees mathematically exact top-K token IDs and bit-identical logits compared to full
//! `LinearWeight::W8R16` / `LinearWeight::Bf16` matrix-vector/matrix-matrix products:
//! - Stage 1 scans a half-bandwidth `MSB-4` (`32×64` VNNI-packed 4-bit nibbles + BF16 scales)
//!   representation and seeds the exact top-K heap from the top `MSB-4` candidates plus all
//!   `seen_local_ids` when `presence_penalty != 0.0`.
//! - Stage 2 filters rows using a rigorous Cauchy-Schwarz + IEEE-754 FP32 rounding upper bound
//!   `ub4(r) >= tau_cmp` and refines only surviving rows with a contiguous 1-bit `BIT-3` plane
//!   (`+1` bit of weight precision, halving the residual L2 norm).
//! - Stage 3 evaluates only rows with `ub5(r) >= tau_cmp` using the exact `W8R16` 16-row half
//!   kernel or exact `BF16` single-row dot product, producing 0-ULP bit-identical logits.

use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};
#[cfg(target_os = "linux")]
use memmap2::Advice;

use crate::ops::{bf16_to_f32, dot_bf16_f32};
use crate::pool;
use crate::quant::{LinearWeight, QuantAct16, W8R16Buf, W8R16_BLOCK_BYTES, W8_GROUP};
use crate::safetensors::Bf16Tensor;

/// Maximum `top_k` handled by the exact branch-and-bound `lm_head` path.
pub const LM_HEAD_TOPK_MAX_K: usize = 20;

/// Packed bytes per `32×64` MSB-4 block: `16 * 64 = 1024` B nibble-interleaved weights
/// (low nibble = rows `0..15`, high nibble = rows `16..31`) + `64` B BF16 scales (`32` × `u16`).
const MSB4_BLOCK_BYTES: usize = 1088;

/// Maximum tokens per activation panel in batched Stage-1 MSB-4 GEMM.
const MSB4_PANEL_MAX_P: usize = 4;

/// Packed activation bytes per 64-col group per token in an MSB-4 panel:
/// `4` sub-groups × `16` B `i8` + `4` × `4` B `d_eff` (`f32`) + `4` B `bias_g` (`f32`) = `84` B.
const MSB4_PANEL_GROUP_BYTES: usize = 84;

/// Software prefetch distance for single-use streaming MSB-4 blocks (`2` blocks = `2176` B ahead).
#[cfg(target_arch = "x86_64")]
const MSB4_PF_DIST: usize = 2 * MSB4_BLOCK_BYTES;

/// Minimum `rows * cols` before parallelizing Stage-1 MSB-4 scans across worker threads.
const PAR_MSB4_WORK_THRESHOLD: usize = 131_072;

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

#[derive(Clone, Copy)]
struct SendU8MutPtr(*mut u8);
unsafe impl Send for SendU8MutPtr {}
unsafe impl Sync for SendU8MutPtr {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndexKind {
    W8R16,
    Bf16,
}

/// Per-token exact top-K request for [`LmHeadTopkIndex::exact_topk_batch`].
#[derive(Clone, Copy)]
pub struct LmHeadTopkReq<'a> {
    pub k: usize,
    pub presence_penalty: f32,
    /// Strictly sorted deduplicated local `lm_head` token IDs seen so far in this turn.
    pub seen_local_ids: &'a [u32],
}

/// Diagnostic pruning counters from an exact branch-and-bound `lm_head` top-K evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct LmHeadTopkStats {
    pub total_rows: usize,
    pub stage1_survivors: usize,
    pub stage2_survivors: usize,
    pub exact_units_eval: usize,
    pub total_exact_units: usize,
}

#[derive(Clone, Copy)]
struct Msb4PanelDesc {
    byte_off: usize,
    width: usize,
}

/// Reusable zero-allocation-per-step workspace for exact branch-and-bound `lm_head` top-K.
#[derive(Default)]
pub struct LmHeadTopkScratch {
    approx_all: Vec<f32>,
    act: QuantAct16,
    d_eff_all: Vec<f32>,
    bias_g_all: Vec<f32>,
    x_norm_all: Vec<f32>,
    x_qerr_all: Vec<f32>,
    finite_all: Vec<bool>,
    panel_bytes: Vec<u8>,
    panel_descs: Vec<Msb4PanelDesc>,
    bit3_x_all: Vec<f32>,
    bit3_half_sum_all: Vec<f32>,
    eval_mask: Vec<u64>,
    surv_units: Vec<usize>,
    stage3_buf: Vec<f32>,
}

/// Compact load-time `MSB-4` + `BIT-3` exact branch-and-bound index for `lm_head`.
#[derive(Clone)]
pub struct LmHeadTopkIndex {
    kind: IndexKind,
    rows: usize,
    cols: usize,
    ng: usize,
    /// `[n_rg, ng, 1088]` anonymous hugepage-backed `MSB-4` weight + BF16 scale blocks.
    msb4_mmap: Arc<Mmap>,
    msb4_byte_len: usize,
    /// `[rows, ng * 10]` contiguous per-row `[ng * 2 B BF16 scales | ng * 8 B bit3 u64 masks]`.
    bit3_mmap: Arc<Mmap>,
    bit3_row_bytes: usize,
    /// Exact upper-bound L2 residual + FP32 rounding slack coefficient per row after `MSB-4`.
    r4_bound: Vec<f32>,
    /// Exact upper-bound L2 residual + FP32 rounding slack coefficient per row after `BIT-3`.
    r5_bound: Vec<f32>,
    /// Exact `||W4[r]||_2 + fp_slack` coefficient for `BF16` activation-quantization error; empty for `W8R16`.
    w4_bound: Vec<f32>,
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx512_vnni() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vnni")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx512f() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx512_bw() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
}

/// Round positive finite `f32` upward to the nearest BF16 `>= v`.
#[inline(always)]
fn f32_to_bf16_ceil(v: f32) -> u16 {
    debug_assert!(v.is_finite() && v > 0.0);
    let bits = v.to_bits();
    if (bits & 0xFFFF) == 0 {
        (bits >> 16) as u16
    } else {
        ((bits >> 16) + 1) as u16
    }
}

/// Convert a non-negative `f64` exact bound upward to `f32` with 2-ULP safety margin.
#[inline(always)]
fn bound_f64_to_f32_up(v: f64) -> f32 {
    if !v.is_finite() {
        return f32::INFINITY;
    }
    if v <= 0.0 {
        return 0.0;
    }
    let f = (v * (1.0 + 16.0 * (f32::EPSILON as f64))) as f32;
    if f.is_finite() {
        f.next_up().next_up()
    } else {
        f32::INFINITY
    }
}

/// Compute rigorous `f32` upper-bound coefficient for a `W8R16` row from exact `f64` norms.
#[inline]
fn finalize_w8_bound(r_norm_f64: f64, scale_l2_f64: f64, ng: usize) -> f32 {
    let u = 0.5 * (f32::EPSILON as f64);
    let k_ops = (ng + 16) as f64;
    let gamma = (k_ops * u) / (1.0 - k_ops * u);
    // Covers FP32 rounding in `y_exact` (`|w| <= 128`), `y4_approx` (`|16*u_hi - 120.5| <= 120.5`),
    // and `delta_bit3` (`12 * sqrt(64) = 96`), each summed across `ng` groups.
    let fp_slack = 4.0 * gamma * 1024.0 * scale_l2_f64;
    bound_f64_to_f32_up(r_norm_f64 + fp_slack)
}

/// Compute rigorous `f32` upper-bound coefficients `(r_bound, w4_bound)` for a `BF16` row.
#[inline]
fn finalize_bf16_bounds(
    r4_norm_f64: f64,
    r5_norm_f64: f64,
    w_norm_f64: f64,
    w4_norm_f64: f64,
    scale_l2_f64: f64,
    cols: usize,
    ng: usize,
) -> (f32, f32, f32) {
    let u = 0.5 * (f32::EPSILON as f64);
    let k_ops = ((cols / 16) + ng + 24) as f64;
    let gamma = (k_ops * u) / (1.0 - k_ops * u);
    // Exact `dot_bf16` error <= gamma * ||W||_2 * ||x||_2;
    // `y4_approx` bias/dot cancellation <= gamma * 180 * ||scale||_2 * ||x_deq||_2;
    // `delta_bit3` cancellation <= gamma * 6 * ||scale||_2 * ||x||_2;
    // since `||x_deq||_2 <= ||x||_2 + ||x - x_deq||_2`, split the `||x_deq||_2` slack across
    // `r_bound` (multiplies `||x||_2`) and `w4_bound` (multiplies `||x - x_deq||_2`).
    let fp_x_slack = 4.0 * gamma * (w_norm_f64 + 186.0 * scale_l2_f64);
    let fp_qerr_slack = 4.0 * gamma * 180.0 * scale_l2_f64;
    (
        bound_f64_to_f32_up(r4_norm_f64 + fp_x_slack),
        bound_f64_to_f32_up(r5_norm_f64 + fp_x_slack),
        bound_f64_to_f32_up(w4_norm_f64 + fp_qerr_slack),
    )
}

#[inline(always)]
fn cand_is_better(a: (u32, f32), b: (u32, f32)) -> bool {
    match a.1.total_cmp(&b.1) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => a.0 < b.0,
    }
}

#[inline]
fn topk_push(heap: &mut Vec<(u32, f32)>, k: usize, item: (u32, f32)) {
    if heap.len() < k {
        let mut i = heap.len();
        heap.push(item);
        while i > 0 {
            let parent = (i - 1) >> 1;
            if cand_is_better(heap[parent], heap[i]) {
                heap.swap(i, parent);
                i = parent;
            } else {
                break;
            }
        }
    } else if cand_is_better(item, heap[0]) {
        heap[0] = item;
        let mut i = 0usize;
        let len = heap.len();
        loop {
            let left = (i << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let worst_child = if right < len && cand_is_better(heap[left], heap[right]) {
                right
            } else {
                left
            };
            if cand_is_better(heap[i], heap[worst_child]) {
                heap.swap(i, worst_child);
                i = worst_child;
            } else {
                break;
            }
        }
    }
}

#[inline(always)]
fn relaxed_tau_cmp(heap: &[(u32, f32)], k: usize) -> f32 {
    if heap.len() < k {
        f32::NEG_INFINITY
    } else {
        let tau = heap[0].1;
        if !tau.is_finite() {
            f32::NEG_INFINITY
        } else {
            // Relax downward so exact FMA rounding (`ub = approx + r_bound * x_norm`) and exact
            // ties (`y_exact == tau` with lower ID) can never be falsely pruned.
            tau - 8.0 * f32::EPSILON * tau.abs() - 1e-6
        }
    }
}

#[inline(always)]
fn map_anon_huge(byte_len: usize) -> memmap2::MmapMut {
    let anon = MmapOptions::new()
        .len(byte_len.max(1))
        .map_anon()
        .expect("failed to mmap anonymous lm_head topk index buffer");
    #[cfg(target_os = "linux")]
    let _ = anon.advise(Advice::HugePage);
    anon
}

impl LmHeadTopkIndex {
    /// Build an exact `MSB-4` + `BIT-3` branch-and-bound index for `lm_head` when supported
    /// (`W8R16` or `Bf16` with `cols > 0 && cols % 64 == 0 && rows > 0`).
    pub fn build(lm_head: &LinearWeight) -> Option<Self> {
        match lm_head {
            LinearWeight::W8R16 { r16, rows, cols } => {
                if *rows == 0 || *cols == 0 || !cols.is_multiple_of(W8_GROUP) {
                    return None;
                }
                Some(Self::from_w8_r16(r16, *rows, *cols))
            }
            LinearWeight::Bf16(t) => {
                let rows = t.shape[0];
                let cols = t.shape[1];
                if rows == 0 || cols == 0 || !cols.is_multiple_of(W8_GROUP) {
                    return None;
                }
                Some(Self::from_bf16(t))
            }
            _ => None,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Total resident byte size of the `MSB-4` + `BIT-3` + bound arrays.
    pub fn index_bytes(&self) -> usize {
        self.msb4_byte_len
            + self.rows * self.bit3_row_bytes
            + (self.r4_bound.len() + self.r5_bound.len() + self.w4_bound.len()) * 4
    }

    fn from_w8_r16(r16: &W8R16Buf, rows: usize, cols: usize) -> Self {
        assert!(rows > 0 && cols > 0 && cols.is_multiple_of(W8_GROUP));
        let ng = cols / W8_GROUP;
        let n_rg = rows.div_ceil(32);
        assert_eq!(r16.n_row_groups, n_rg);
        assert_eq!(r16.n_col_groups, ng);

        let msb4_group_bytes = ng * MSB4_BLOCK_BYTES;
        let msb4_byte_len = n_rg * msb4_group_bytes;
        let bit3_row_bytes = ng * 10; // ng * 2 B BF16 scales + ng * 8 B bit3 masks
        let bit3_byte_len = rows * bit3_row_bytes;

        let mut msb4_anon = map_anon_huge(msb4_byte_len);
        let mut bit3_anon = map_anon_huge(bit3_byte_len);
        let mut r4_bound = vec![0.0_f32; rows];
        let mut r5_bound = vec![0.0_f32; rows];

        let src_base = r16.as_ptr() as usize;
        let msb4_dst = SendU8MutPtr(msb4_anon.as_mut_ptr());
        let bit3_dst = SendU8MutPtr(bit3_anon.as_mut_ptr());
        let r4_ptr = SendMutPtr(r4_bound.as_mut_ptr());
        let r5_ptr = SendMutPtr(r5_bound.as_mut_ptr());
        let src_group_bytes = ng * W8R16_BLOCK_BYTES;

        let build_rg = |rg: usize| {
            let r_base = rg * 32;
            let valid_rows = (rows - r_base).min(32);
            let mut r4_sq = [0.0_f64; 32];
            let mut r5_sq = [0.0_f64; 32];
            let mut scale_sq = [0.0_f64; 32];
            let mut bad_row = [false; 32];

            // SAFETY: Each `rg` writes strictly disjoint `[rg * msb4_group_bytes..]` and
            // `[r_base..r_base + valid_rows]` ranges.
            unsafe {
                let src_grp = (src_base as *const u8).add(rg * src_group_bytes);
                let dst_grp = { msb4_dst }.0.add(rg * msb4_group_bytes);
                let bit3_base = { bit3_dst }.0;

                for g in 0..ng {
                    let sblk = src_grp.add(g * W8R16_BLOCK_BYTES);
                    let dblk = dst_grp.add(g * MSB4_BLOCK_BYTES);

                    // Pack `u_hi` nibbles: low nibble = half 0 (rows 0..15), high nibble = half 1 (rows 16..31).
                    for q in 0..16 {
                        let s0 = sblk.add(q * 128);
                        let s1 = s0.add(64);
                        let dq = dblk.add(q * 64);
                        for b in 0..64 {
                            let w0 = *s0.add(b);
                            let w1 = *s1.add(b);
                            *dq.add(b) = (w0 >> 4) | (w1 & 0xF0);
                        }
                    }
                    // Copy the 32 BF16 group scales verbatim.
                    std::ptr::copy_nonoverlapping(sblk.add(2048), dblk.add(1024), 64);

                    // Populate per-row contiguous `[scales | bit3_masks]` and exact residual norms.
                    for lr in 0..valid_rows {
                        let r = r_base + lr;
                        let half = lr >> 4;
                        let lane = lr & 15;
                        let sc_bytes = [
                            *sblk.add(2048 + lr * 2),
                            *sblk.add(2048 + lr * 2 + 1),
                        ];
                        let sc_u16 = u16::from_le_bytes(sc_bytes);
                        let sc = bf16_to_f32(sc_u16) as f64;
                        let row_bit3 = bit3_base.add(r * bit3_row_bytes);
                        *row_bit3.add(g * 2) = sc_bytes[0];
                        *row_bit3.add(g * 2 + 1) = sc_bytes[1];

                        if !sc.is_finite() {
                            bad_row[lr] = true;
                        }
                        let mut b3_mask = 0u64;
                        let mut g_r4_sq = 0.0_f64;
                        let mut g_r5_sq = 0.0_f64;
                        for q in 0..16 {
                            let p4 = sblk.add(q * 128 + half * 64 + lane * 4);
                            for c in 0..4 {
                                let w = *p4.add(c);
                                let bit_idx = q * 4 + c;
                                if ((w >> 3) & 1) != 0 {
                                    b3_mask |= 1u64 << bit_idx;
                                }
                                let e4 = ((w & 0x0F) as f64) - 7.5;
                                let e5 = ((w & 0x07) as f64) - 3.5;
                                g_r4_sq += e4 * e4;
                                g_r5_sq += e5 * e5;
                            }
                        }
                        let sc2 = sc * sc;
                        r4_sq[lr] += sc2 * g_r4_sq;
                        r5_sq[lr] += sc2 * g_r5_sq;
                        scale_sq[lr] += sc2;
                        let m_bytes = b3_mask.to_le_bytes();
                        std::ptr::copy_nonoverlapping(
                            m_bytes.as_ptr(),
                            row_bit3.add(ng * 2 + g * 8),
                            8,
                        );
                    }
                }

                for lr in 0..valid_rows {
                    let r = r_base + lr;
                    if bad_row[lr] {
                        *{ r4_ptr }.0.add(r) = f32::INFINITY;
                        *{ r5_ptr }.0.add(r) = f32::INFINITY;
                    } else {
                        let sl2 = scale_sq[lr].sqrt();
                        *{ r4_ptr }.0.add(r) = finalize_w8_bound(r4_sq[lr].sqrt(), sl2, ng);
                        *{ r5_ptr }.0.add(r) = finalize_w8_bound(r5_sq[lr].sqrt(), sl2, ng);
                    }
                }
            }
        };

        if n_rg >= 8 && rows * cols >= PAR_MSB4_WORK_THRESHOLD {
            pool::parallel_for_dynamic(n_rg, build_rg);
        } else {
            for rg in 0..n_rg {
                build_rg(rg);
            }
        }

        let msb4_mmap = Arc::new(
            msb4_anon
                .make_read_only()
                .expect("failed to protect msb4 mmap"),
        );
        let bit3_mmap = Arc::new(
            bit3_anon
                .make_read_only()
                .expect("failed to protect bit3 mmap"),
        );

        Self {
            kind: IndexKind::W8R16,
            rows,
            cols,
            ng,
            msb4_mmap,
            msb4_byte_len,
            bit3_mmap,
            bit3_row_bytes,
            r4_bound,
            r5_bound,
            w4_bound: Vec::new(),
        }
    }

    fn from_bf16(t: &Bf16Tensor) -> Self {
        let rows = t.shape[0];
        let cols = t.shape[1];
        assert!(rows > 0 && cols > 0 && cols.is_multiple_of(W8_GROUP));
        let ng = cols / W8_GROUP;
        let n_rg = rows.div_ceil(32);

        let msb4_group_bytes = ng * MSB4_BLOCK_BYTES;
        let msb4_byte_len = n_rg * msb4_group_bytes;
        let bit3_row_bytes = ng * 10;
        let bit3_byte_len = rows * bit3_row_bytes;

        let mut msb4_anon = map_anon_huge(msb4_byte_len);
        let mut bit3_anon = map_anon_huge(bit3_byte_len);
        let mut r4_bound = vec![0.0_f32; rows];
        let mut r5_bound = vec![0.0_f32; rows];
        let mut w4_bound = vec![0.0_f32; rows];

        let src_bytes = t.bytes();
        let src_base = src_bytes.as_ptr() as usize;
        let row_bytes = cols * 2;
        let msb4_dst = SendU8MutPtr(msb4_anon.as_mut_ptr());
        let bit3_dst = SendU8MutPtr(bit3_anon.as_mut_ptr());
        let r4_ptr = SendMutPtr(r4_bound.as_mut_ptr());
        let r5_ptr = SendMutPtr(r5_bound.as_mut_ptr());
        let w4_ptr = SendMutPtr(w4_bound.as_mut_ptr());

        let build_rg = |rg: usize| {
            let r_base = rg * 32;
            let valid_rows = (rows - r_base).min(32);
            let mut r4_sq = [0.0_f64; 32];
            let mut r5_sq = [0.0_f64; 32];
            let mut w_sq = [0.0_f64; 32];
            let mut w4_sq = [0.0_f64; 32];
            let mut scale_sq = [0.0_f64; 32];
            let mut bad_row = [false; 32];
            let mut w_tmp = [0.0_f32; W8_GROUP];

            // SAFETY: Each `rg` writes strictly disjoint `[rg * msb4_group_bytes..]` and
            // `[r_base..r_base + valid_rows]` ranges.
            unsafe {
                let dst_grp = { msb4_dst }.0.add(rg * msb4_group_bytes);
                let bit3_base = { bit3_dst }.0;

                for g in 0..ng {
                    let dblk = dst_grp.add(g * MSB4_BLOCK_BYTES);
                    // Zero the 1088-byte block so padded rows `valid_rows..32` have 0 nibbles and 0 scales.
                    std::ptr::write_bytes(dblk, 0, MSB4_BLOCK_BYTES);

                    for lr in 0..valid_rows {
                        let r = r_base + lr;
                        let half = lr >> 4;
                        let lane = lr & 15;
                        let src_g = (src_base as *const u8).add(r * row_bytes + g * W8_GROUP * 2);

                        let mut amax = 0.0_f32;
                        let mut any_bad = false;
                        for (j, slot) in w_tmp.iter_mut().enumerate() {
                            let bits = u16::from_le_bytes([*src_g.add(j * 2), *src_g.add(j * 2 + 1)]);
                            let w = bf16_to_f32(bits);
                            *slot = w;
                            if !w.is_finite() {
                                any_bad = true;
                            } else {
                                amax = amax.max(w.abs());
                            }
                        }
                        if any_bad {
                            bad_row[lr] = true;
                            continue;
                        }

                        let (sc_u16, sc_f32, inv_sc) = if amax > 0.0 {
                            let s_u16 = f32_to_bf16_ceil(amax * 0.125);
                            let s_f32 = bf16_to_f32(s_u16);
                            (s_u16, s_f32, s_f32.recip())
                        } else {
                            (0u16, 0.0_f32, 0.0_f32)
                        };
                        let sc_bytes = sc_u16.to_le_bytes();
                        *dblk.add(1024 + lr * 2) = sc_bytes[0];
                        *dblk.add(1024 + lr * 2 + 1) = sc_bytes[1];

                        let row_bit3 = bit3_base.add(r * bit3_row_bytes);
                        *row_bit3.add(g * 2) = sc_bytes[0];
                        *row_bit3.add(g * 2 + 1) = sc_bytes[1];

                        let sc_f64 = sc_f32 as f64;
                        scale_sq[lr] += sc_f64 * sc_f64;

                        let mut b3_mask = 0u64;
                        let mut g_r4_sq = 0.0_f64;
                        let mut g_r5_sq = 0.0_f64;
                        let mut g_w_sq = 0.0_f64;
                        let mut g_w4_sq = 0.0_f64;
                        for (j, &w) in w_tmp.iter().enumerate() {
                            let wf = w as f64;
                            g_w_sq += wf * wf;
                            let u4 = if sc_f32 > 0.0 {
                                ((w * inv_sc + 8.0).floor() as i32).clamp(0, 15) as u8
                            } else {
                                0u8
                            };
                            let q = j >> 2;
                            let c = j & 3;
                            let cell = dblk.add(q * 64 + lane * 4 + c);
                            if half == 0 {
                                *cell = (*cell & 0xF0) | u4;
                            } else {
                                *cell = (*cell & 0x0F) | (u4 << 4);
                            }

                            let w4 = sc_f64 * ((u4 as f64) - 7.5);
                            let b3 = u8::from(wf >= w4);
                            if b3 != 0 {
                                b3_mask |= 1u64 << j;
                            }
                            let w5 = w4 + sc_f64 * if b3 != 0 { 0.25 } else { -0.25 };
                            let e4 = wf - w4;
                            let e5 = wf - w5;
                            g_r4_sq += e4 * e4;
                            g_r5_sq += e5 * e5;
                            g_w4_sq += w4 * w4;
                        }
                        r4_sq[lr] += g_r4_sq;
                        r5_sq[lr] += g_r5_sq;
                        w_sq[lr] += g_w_sq;
                        w4_sq[lr] += g_w4_sq;

                        let m_bytes = b3_mask.to_le_bytes();
                        std::ptr::copy_nonoverlapping(
                            m_bytes.as_ptr(),
                            row_bit3.add(ng * 2 + g * 8),
                            8,
                        );
                    }
                }

                for lr in 0..valid_rows {
                    let r = r_base + lr;
                    if bad_row[lr] {
                        *{ r4_ptr }.0.add(r) = f32::INFINITY;
                        *{ r5_ptr }.0.add(r) = f32::INFINITY;
                        *{ w4_ptr }.0.add(r) = f32::INFINITY;
                    } else {
                        let (b4, b5, bw4) = finalize_bf16_bounds(
                            r4_sq[lr].sqrt(),
                            r5_sq[lr].sqrt(),
                            w_sq[lr].sqrt(),
                            w4_sq[lr].sqrt(),
                            scale_sq[lr].sqrt(),
                            cols,
                            ng,
                        );
                        *{ r4_ptr }.0.add(r) = b4;
                        *{ r5_ptr }.0.add(r) = b5;
                        *{ w4_ptr }.0.add(r) = bw4;
                    }
                }
            }
        };

        if n_rg >= 8 && rows * cols >= PAR_MSB4_WORK_THRESHOLD {
            pool::parallel_for_dynamic(n_rg, build_rg);
        } else {
            for rg in 0..n_rg {
                build_rg(rg);
            }
        }

        let msb4_mmap = Arc::new(
            msb4_anon
                .make_read_only()
                .expect("failed to protect msb4 mmap"),
        );
        let bit3_mmap = Arc::new(
            bit3_anon
                .make_read_only()
                .expect("failed to protect bit3 mmap"),
        );

        Self {
            kind: IndexKind::Bf16,
            rows,
            cols,
            ng,
            msb4_mmap,
            msb4_byte_len,
            bit3_mmap,
            bit3_row_bytes,
            r4_bound,
            r5_bound,
            w4_bound,
        }
    }

    /// Compute exact sorted top-K `(local_id, penalized_logit)` pairs for each of `batch` hidden
    /// states (`x_batch: [batch, cols]`), bit-identical to full `lm_head` + `topk_scan`.
    pub fn exact_topk_batch(
        &self,
        lm_head: &LinearWeight,
        x_batch: &[f32],
        reqs: &[LmHeadTopkReq<'_>],
        scratch: &mut LmHeadTopkScratch,
        out_topk: &mut [Vec<(u32, f32)>],
    ) {
        let _ = self.exact_topk_batch_with_stats(lm_head, x_batch, reqs, scratch, out_topk);
    }

    /// Same as [`Self::exact_topk_batch`], additionally returning exact pruning diagnostics.
    pub fn exact_topk_batch_with_stats(
        &self,
        lm_head: &LinearWeight,
        x_batch: &[f32],
        reqs: &[LmHeadTopkReq<'_>],
        scratch: &mut LmHeadTopkScratch,
        out_topk: &mut [Vec<(u32, f32)>],
    ) -> LmHeadTopkStats {
        let batch = reqs.len();
        assert_eq!(out_topk.len(), batch);
        assert_eq!(Some(x_batch.len()), batch.checked_mul(self.cols));
        assert_eq!(lm_head.rows(), self.rows);
        assert_eq!(lm_head.cols(), self.cols);
        match (self.kind, lm_head) {
            (IndexKind::W8R16, LinearWeight::W8R16 { .. })
            | (IndexKind::Bf16, LinearWeight::Bf16(_)) => {}
            _ => panic!("LmHeadTopkIndex weight kind mismatch"),
        }
        for req in reqs {
            assert!(
                req.k >= 1 && req.k <= LM_HEAD_TOPK_MAX_K,
                "LmHeadTopkReq::k {} must be in 1..={LM_HEAD_TOPK_MAX_K}",
                req.k
            );
        }
        if batch == 0 {
            return LmHeadTopkStats::default();
        }

        // Prepare quantized activations, Stage-1 d_eff/bias_g, Stage-2 bit3 scaled vectors, and exact norms.
        self.prepare_activations(x_batch, batch, scratch);

        // Stage 1: Stream `MSB-4` once across all `batch` tokens -> `scratch.approx_all[batch, rows]`.
        scratch.approx_all.resize(batch * self.rows, 0.0);
        if scratch.finite_all.iter().any(|&ok| ok) {
            self.run_stage1_msb4(batch, scratch);
        }

        // Stage 2 + Stage 3: Per-token exact seed -> `ub4` filter -> `BIT-3` -> `ub5` filter -> exact eval.
        let mut total_stats = LmHeadTopkStats::default();
        let n_threads = pool::num_threads();
        if batch >= 2 && batch >= n_threads / 2 {
            // Enough tokens to saturate cores across tokens: run each token independently in parallel.
            let approx_ro = &scratch.approx_all[..batch * self.rows];
            let act_ro = &scratch.act;
            let bit3_x_ro = &scratch.bit3_x_all[..batch * self.cols];
            let bit3_hs_ro = &scratch.bit3_half_sum_all[..batch * self.ng];
            let x_norms_ro = &scratch.x_norm_all[..batch];
            let x_qerrs_ro = &scratch.x_qerr_all[..batch];
            let finite_ro = &scratch.finite_all[..batch];
            type TokenTopkJob<'a> = (&'a mut Vec<(u32, f32)>, &'a mut LmHeadTopkStats);
            let mut per_stats = vec![LmHeadTopkStats::default(); batch];
            let mut jobs: Vec<Option<TokenTopkJob<'_>>> = out_topk
                .iter_mut()
                .zip(per_stats.iter_mut())
                .map(Some)
                .collect();
            pool::par_chunks_mut(&mut jobs, 1, |t, item| {
                let (dst_vec, dst_st) = item[0].take().unwrap();
                *dst_st = self.finish_single_token(
                    lm_head,
                    &x_batch[t * self.cols..(t + 1) * self.cols],
                    act_ro,
                    t,
                    &approx_ro[t * self.rows..(t + 1) * self.rows],
                    &bit3_x_ro[t * self.cols..(t + 1) * self.cols],
                    &bit3_hs_ro[t * self.ng..(t + 1) * self.ng],
                    x_norms_ro[t],
                    x_qerrs_ro[t],
                    finite_ro[t],
                    reqs[t],
                    false,
                    None,
                    dst_vec,
                );
            });
            for st in per_stats {
                total_stats.total_rows += st.total_rows;
                total_stats.stage1_survivors += st.stage1_survivors;
                total_stats.stage2_survivors += st.stage2_survivors;
                total_stats.exact_units_eval += st.exact_units_eval;
                total_stats.total_exact_units += st.total_exact_units;
            }
        } else {
            // Small batch (`B = 1..7`): parallelize Stage 2 + Stage 3 internally per token!
            let rows = self.rows;
            let cols = self.cols;
            let ng = self.ng;
            let mut token_scratch_eval = std::mem::take(&mut scratch.eval_mask);
            let mut token_scratch_surv = std::mem::take(&mut scratch.surv_units);
            let mut token_scratch_s3 = std::mem::take(&mut scratch.stage3_buf);
            for t in 0..batch {
                let st = self.finish_single_token(
                    lm_head,
                    &x_batch[t * cols..(t + 1) * cols],
                    &scratch.act,
                    t,
                    &scratch.approx_all[t * rows..(t + 1) * rows],
                    &scratch.bit3_x_all[t * cols..(t + 1) * cols],
                    &scratch.bit3_half_sum_all[t * ng..(t + 1) * ng],
                    scratch.x_norm_all[t],
                    scratch.x_qerr_all[t],
                    scratch.finite_all[t],
                    reqs[t],
                    true,
                    Some((
                        &mut token_scratch_eval,
                        &mut token_scratch_surv,
                        &mut token_scratch_s3,
                    )),
                    &mut out_topk[t],
                );
                total_stats.total_rows += st.total_rows;
                total_stats.stage1_survivors += st.stage1_survivors;
                total_stats.stage2_survivors += st.stage2_survivors;
                total_stats.exact_units_eval += st.exact_units_eval;
                total_stats.total_exact_units += st.total_exact_units;
            }
            scratch.eval_mask = token_scratch_eval;
            scratch.surv_units = token_scratch_surv;
            scratch.stage3_buf = token_scratch_s3;
        }
        total_stats
    }

    fn prepare_activations(
        &self,
        x_batch: &[f32],
        batch: usize,
        scratch: &mut LmHeadTopkScratch,
    ) {
        let cols = self.cols;
        let ng = self.ng;
        let n16 = cols / 16;

        scratch.act.quantize(x_batch, batch, cols);
        scratch.d_eff_all.resize(batch * n16, 0.0);
        scratch.bias_g_all.resize(batch * ng, 0.0);
        scratch.x_norm_all.resize(batch, 0.0);
        scratch.x_qerr_all.resize(batch, 0.0);
        scratch.finite_all.resize(batch, true);
        scratch.bit3_x_all.resize(batch * cols, 0.0);
        scratch.bit3_half_sum_all.resize(batch * ng, 0.0);

        let is_w8 = self.kind == IndexKind::W8R16;
        let d_mul = if is_w8 { 16.0_f32 } else { 1.0_f32 };
        let bias_mul = if is_w8 { -120.5_f64 } else { -7.5_f64 };
        let bit3_scale = if is_w8 { 8.0_f32 } else { 0.5_f32 };
        let bit3_half_scale = if is_w8 { 4.0_f64 } else { 0.25_f64 };

        for t in 0..batch {
            let x_row = &x_batch[t * cols..(t + 1) * cols];
            let q_row = &scratch.act.q[t * cols..(t + 1) * cols];
            let d_row = &scratch.act.d[t * n16..(t + 1) * n16];
            let s128_row = &scratch.act.sum128[t * n16..(t + 1) * n16];
            let d_eff_row = &mut scratch.d_eff_all[t * n16..(t + 1) * n16];
            let bias_row = &mut scratch.bias_g_all[t * ng..(t + 1) * ng];
            let b3_x_row = &mut scratch.bit3_x_all[t * cols..(t + 1) * cols];
            let b3_hs_row = &mut scratch.bit3_half_sum_all[t * ng..(t + 1) * ng];

            let mut all_finite = x_row.iter().all(|v| v.is_finite());
            let mut x_sq = 0.0_f64;
            let mut qerr_sq = 0.0_f64;

            for g in 0..ng {
                let mut g_bias = 0.0_f64;
                let mut g_x_sum = 0.0_f64;
                for sub in 0..4 {
                    let s_idx = g * 4 + sub;
                    let d = d_row[s_idx];
                    if !d.is_finite() {
                        all_finite = false;
                    }
                    let d_eff = d * d_mul;
                    if !d_eff.is_finite() {
                        all_finite = false;
                    }
                    d_eff_row[s_idx] = d_eff;
                    let sum_q = (s128_row[s_idx] >> 7) as f64;
                    g_bias += bias_mul * sum_q * (d as f64);

                    let base = s_idx * 16;
                    for j in 0..16 {
                        let idx = base + j;
                        let x_deq = (q_row[idx] as f32) * d;
                        if is_w8 {
                            let xd = x_deq as f64;
                            x_sq += xd * xd;
                            g_x_sum += xd;
                            b3_x_row[idx] = x_deq * bit3_scale;
                        } else {
                            let xf = x_row[idx];
                            let xf64 = xf as f64;
                            let diff = xf64 - (x_deq as f64);
                            x_sq += xf64 * xf64;
                            qerr_sq += diff * diff;
                            g_x_sum += xf64;
                            b3_x_row[idx] = xf * bit3_scale;
                        }
                    }
                }
                let bg = g_bias as f32;
                let hs = (bit3_half_scale * g_x_sum) as f32;
                if !bg.is_finite() || !hs.is_finite() {
                    all_finite = false;
                }
                bias_row[g] = bg;
                b3_hs_row[g] = hs;
            }

            let xn = bound_f64_to_f32_up(x_sq.sqrt());
            let xqe = if is_w8 {
                0.0
            } else {
                bound_f64_to_f32_up(qerr_sq.sqrt())
            };
            if !xn.is_finite() || !xqe.is_finite() {
                all_finite = false;
            }
            scratch.x_norm_all[t] = xn;
            scratch.x_qerr_all[t] = xqe;
            scratch.finite_all[t] = all_finite;
        }
    }

    fn run_stage1_msb4(&self, batch: usize, scratch: &mut LmHeadTopkScratch) {
        let rows = self.rows;
        let cols = self.cols;
        let ng = self.ng;

        if batch == 1 {
            let out_ptr = SendMutPtr(scratch.approx_all.as_mut_ptr());
            let q_ro = &scratch.act.q[..cols];
            let d_ro = &scratch.d_eff_all[..cols / 16];
            let b_ro = &scratch.bias_g_all[..ng];
            if rows * cols < PAR_MSB4_WORK_THRESHOLD || rows < 32 {
                self.msb4_1tok_row_range(0, rows, q_ro, d_ro, b_ro, out_ptr);
            } else {
                let chunk_rows = par_chunk_rows_msb4(rows, true);
                let n_chunks = rows.div_ceil(chunk_rows);
                pool::parallel_for_dynamic(n_chunks, |ci| {
                    let r_start = ci * chunk_rows;
                    let n_r = (rows - r_start).min(chunk_rows);
                    self.msb4_1tok_row_range(r_start, n_r, q_ro, d_ro, b_ro, out_ptr);
                });
            }
            return;
        }

        // Batched Stage 1 (`B >= 2`): pack activation panels (`P <= 4`) so `MSB-4` streams once.
        pack_msb4_panels(
            &scratch.act.q,
            &scratch.d_eff_all,
            &scratch.bias_g_all,
            batch,
            cols,
            &mut scratch.panel_bytes,
            &mut scratch.panel_descs,
        );
        let out_ptr = SendMutPtr(scratch.approx_all.as_mut_ptr());
        let p_bytes = scratch.panel_bytes.as_slice();
        let p_descs = scratch.panel_descs.as_slice();
        if rows * cols * batch < PAR_MSB4_WORK_THRESHOLD || rows < 32 {
            self.msb4_panels_row_range(0, rows, p_bytes, p_descs, out_ptr);
        } else {
            let chunk_rows = par_chunk_rows_msb4(rows, false);
            let n_chunks = rows.div_ceil(chunk_rows);
            pool::parallel_for_dynamic(n_chunks, |ci| {
                let r_start = ci * chunk_rows;
                let n_r = (rows - r_start).min(chunk_rows);
                self.msb4_panels_row_range(r_start, n_r, p_bytes, p_descs, out_ptr);
            });
        }
    }

    fn msb4_1tok_row_range(
        &self,
        row_start: usize,
        n_rows: usize,
        q: &[i8],
        d_eff: &[f32],
        bias_g: &[f32],
        out_ptr: SendMutPtr,
    ) {
        debug_assert!(row_start.is_multiple_of(32));
        #[cfg(target_arch = "x86_64")]
        if has_avx512_vnni() {
            let ng = self.ng;
            let group_bytes = ng * MSB4_BLOCK_BYTES;
            let base_ptr = self.msb4_mmap.as_ptr();
            let q_ptr = q.as_ptr();
            let d_ptr = d_eff.as_ptr();
            let b_ptr = bias_g.as_ptr();
            let out_raw = out_ptr.0;
            let r_end = row_start + n_rows;

            let mut r = row_start;
            while r + 64 <= r_end {
                let rg = r / 32;
                // SAFETY: AVX-512 VNNI verified; `r + 64 <= r_end <= self.rows` and `rg + 1 < self.n_rg`.
                unsafe {
                    let ga = base_ptr.add(rg * group_bytes);
                    let gb = ga.add(group_bytes);
                    msb4_4groups_1tok_avx512(ga, gb, ng, q_ptr, d_ptr, b_ptr, out_raw, r);
                }
                r += 64;
            }
            while r < r_end {
                let valid = (r_end - r).min(32);
                let rg = r / 32;
                // SAFETY: AVX-512 VNNI verified; `rg < self.n_rg` and `r + valid <= self.rows`.
                unsafe {
                    let g0 = base_ptr.add(rg * group_bytes);
                    msb4_2groups_1tok_avx512(g0, ng, q_ptr, d_ptr, b_ptr, out_raw, r, valid);
                }
                r += valid;
            }
            return;
        }
        self.msb4_1tok_row_range_scalar(row_start, n_rows, q, d_eff, bias_g, out_ptr);
    }

    fn msb4_1tok_row_range_scalar(
        &self,
        row_start: usize,
        n_rows: usize,
        q: &[i8],
        d_eff: &[f32],
        bias_g: &[f32],
        out_ptr: SendMutPtr,
    ) {
        let ng = self.ng;
        let group_bytes = ng * MSB4_BLOCK_BYTES;
        let base_ptr = self.msb4_mmap.as_ptr();
        let r_end = row_start + n_rows;
        let mut r = row_start;
        while r < r_end {
            let valid = (r_end - r).min(32);
            let rg = r / 32;
            let mut acc = [0.0_f32; 32];
            // SAFETY: `rg < self.n_rg`, `g < ng`, offsets within `MSB4_BLOCK_BYTES`.
            unsafe {
                let grp_ptr = base_ptr.add(rg * group_bytes);
                for g in 0..ng {
                    let blk = grp_ptr.add(g * MSB4_BLOCK_BYTES);
                    let bg = bias_g[g];
                    let mut t = [bg; 32];
                    for sub in 0..4 {
                        let mut p = [0i32; 32];
                        let q_base = (g * 4 + sub) * 16;
                        for qq in 0..4 {
                            let w_off = (sub * 4 + qq) * 64;
                            let x0 = q[q_base + qq * 4] as i32;
                            let x1 = q[q_base + qq * 4 + 1] as i32;
                            let x2 = q[q_base + qq * 4 + 2] as i32;
                            let x3 = q[q_base + qq * 4 + 3] as i32;
                            for lane in 0..16 {
                                let pb = blk.add(w_off + lane * 4);
                                let b0 = *pb;
                                let b1 = *pb.add(1);
                                let b2 = *pb.add(2);
                                let b3 = *pb.add(3);
                                p[lane] += (b0 & 0x0F) as i32 * x0
                                    + (b1 & 0x0F) as i32 * x1
                                    + (b2 & 0x0F) as i32 * x2
                                    + (b3 & 0x0F) as i32 * x3;
                                p[16 + lane] += (b0 >> 4) as i32 * x0
                                    + (b1 >> 4) as i32 * x1
                                    + (b2 >> 4) as i32 * x2
                                    + (b3 >> 4) as i32 * x3;
                            }
                        }
                        let d_sub = d_eff[g * 4 + sub];
                        for lr in 0..valid {
                            t[lr] = (p[lr] as f32).mul_add(d_sub, t[lr]);
                        }
                    }
                    for lr in 0..valid {
                        let sc = bf16_to_f32(u16::from_le_bytes([
                            *blk.add(1024 + lr * 2),
                            *blk.add(1024 + lr * 2 + 1),
                        ]));
                        acc[lr] = t[lr].mul_add(sc, acc[lr]);
                    }
                }
                for (lr, &v) in acc.iter().enumerate().take(valid) {
                    *{ out_ptr }.0.add(r + lr) = v;
                }
            }
            r += valid;
        }
    }

    fn msb4_panels_row_range(
        &self,
        row_start: usize,
        n_rows: usize,
        panel_bytes: &[u8],
        descs: &[Msb4PanelDesc],
        out_ptr: SendMutPtr,
    ) {
        debug_assert!(row_start.is_multiple_of(32));
        #[cfg(target_arch = "x86_64")]
        if has_avx512_vnni() {
            let ng = self.ng;
            let group_bytes = ng * MSB4_BLOCK_BYTES;
            let base_ptr = self.msb4_mmap.as_ptr();
            let r_end = row_start + n_rows;
            let mut r = row_start;
            while r < r_end {
                let valid = (r_end - r).min(32);
                let rg = r / 32;
                // SAFETY: AVX-512 VNNI verified; `rg < self.n_rg`, `r + valid <= self.rows`.
                unsafe {
                    msb4_2groups_exec_panels_avx512(
                        base_ptr.add(rg * group_bytes),
                        ng,
                        panel_bytes,
                        descs,
                        out_ptr.0,
                        r,
                        self.rows,
                        valid,
                    );
                }
                r += valid;
            }
            return;
        }
        // Scalar fallback: unpack each panel token directly.
        let ng = self.ng;
        let group_bytes = ng * MSB4_BLOCK_BYTES;
        let base_ptr = self.msb4_mmap.as_ptr();
        let r_end = row_start + n_rows;
        let mut r = row_start;
        while r < r_end {
            let valid = (r_end - r).min(32);
            let rg = r / 32;
            let mut b0 = 0usize;
            for pd in descs {
                let p = pd.width;
                let mut acc = [[0.0_f32; 32]; MSB4_PANEL_MAX_P];
                // SAFETY: `rg < self.n_rg`, panel offsets validated by `pack_msb4_panels`.
                unsafe {
                    let grp_ptr = base_ptr.add(rg * group_bytes);
                    let mut pp = panel_bytes.as_ptr().add(pd.byte_off);
                    for g in 0..ng {
                        let blk = grp_ptr.add(g * MSB4_BLOCK_BYTES);
                        let mut t = [[0.0_f32; 32]; MSB4_PANEL_MAX_P];
                        for (s, t_s) in t.iter_mut().enumerate().take(p) {
                            let bg = f32::from_bits(std::ptr::read_unaligned(
                                pp.add(s * 4) as *const u32,
                            ));
                            t_s.fill(bg);
                        }
                        pp = pp.add(4 * p);
                        for sub in 0..4 {
                            let mut p_acc = [[0i32; 32]; MSB4_PANEL_MAX_P];
                            for qq in 0..4 {
                                let w_off = (sub * 4 + qq) * 64;
                                for (s, p_s) in p_acc.iter_mut().enumerate().take(p) {
                                    let xp = pp.add(s * 4) as *const i8;
                                    let x0 = *xp as i32;
                                    let x1 = *xp.add(1) as i32;
                                    let x2 = *xp.add(2) as i32;
                                    let x3 = *xp.add(3) as i32;
                                    for lane in 0..16 {
                                        let pb = blk.add(w_off + lane * 4);
                                        let b0w = *pb;
                                        let b1w = *pb.add(1);
                                        let b2w = *pb.add(2);
                                        let b3w = *pb.add(3);
                                        p_s[lane] += (b0w & 0x0F) as i32 * x0
                                            + (b1w & 0x0F) as i32 * x1
                                            + (b2w & 0x0F) as i32 * x2
                                            + (b3w & 0x0F) as i32 * x3;
                                        p_s[16 + lane] += (b0w >> 4) as i32 * x0
                                            + (b1w >> 4) as i32 * x1
                                            + (b2w >> 4) as i32 * x2
                                            + (b3w >> 4) as i32 * x3;
                                    }
                                }
                                pp = pp.add(4 * p);
                            }
                            for s in 0..p {
                                let d_sub = f32::from_bits(std::ptr::read_unaligned(
                                    pp.add(s * 4) as *const u32,
                                ));
                                for lr in 0..valid {
                                    t[s][lr] = (p_acc[s][lr] as f32).mul_add(d_sub, t[s][lr]);
                                }
                            }
                            pp = pp.add(4 * p);
                        }
                        for lr in 0..valid {
                            let sc = bf16_to_f32(u16::from_le_bytes([
                                *blk.add(1024 + lr * 2),
                                *blk.add(1024 + lr * 2 + 1),
                            ]));
                            for s in 0..p {
                                acc[s][lr] = t[s][lr].mul_add(sc, acc[s][lr]);
                            }
                        }
                    }
                    for (s, acc_s) in acc.iter().enumerate().take(p) {
                        let dst = out_ptr.0.add((b0 + s) * self.rows + r);
                        for (lr, &v) in acc_s.iter().enumerate().take(valid) {
                            *dst.add(lr) = v;
                        }
                    }
                }
                b0 += p;
            }
            r += valid;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_single_token(
        &self,
        lm_head: &LinearWeight,
        x_row: &[f32],
        act: &QuantAct16,
        tok_idx: usize,
        approx: &[f32],
        bit3_x: &[f32],
        bit3_half_sum: &[f32],
        x_norm: f32,
        x_qerr: f32,
        is_finite: bool,
        req: LmHeadTopkReq<'_>,
        allow_parallel: bool,
        reusable: Option<(&mut Vec<u64>, &mut Vec<usize>, &mut Vec<f32>)>,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> LmHeadTopkStats {
        let rows = self.rows;
        let k = req.k.min(rows);
        let apply_presence = !req.seen_local_ids.is_empty()
            && req.presence_penalty.is_finite()
            && req.presence_penalty != 0.0;
        let seen = req.seen_local_ids;
        let pen = req.presence_penalty;

        out_cands.clear();
        out_cands.reserve(k);

        let is_w8 = self.kind == IndexKind::W8R16;
        let total_units = if is_w8 { rows.div_ceil(16) } else { rows };

        // Non-finite input fallback: evaluate every row/half exactly without pruning.
        if !is_finite {
            let mut full = vec![0.0_f32; rows];
            lm_head.matvec(x_row, &mut full);
            for (idx, &v) in full.iter().enumerate() {
                let eff = if apply_presence && seen.binary_search(&(idx as u32)).is_ok() {
                    v - pen
                } else {
                    v
                };
                if eff.is_finite() {
                    topk_push(out_cands, k, (idx as u32, eff));
                }
            }
            out_cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            return LmHeadTopkStats {
                total_rows: rows,
                stage1_survivors: rows,
                stage2_survivors: rows,
                exact_units_eval: total_units,
                total_exact_units: total_units,
            };
        }

        // Own or borrow scratch vectors for deduplication bitset + surviving exact units.
        let mut local_eval_mask = Vec::new();
        let mut local_surv = Vec::new();
        let mut local_s3 = Vec::new();
        let (eval_mask, surv_units, stage3_buf) = match reusable {
            Some((em, su, s3)) => (em, su, s3),
            None => (&mut local_eval_mask, &mut local_surv, &mut local_s3),
        };
        let mask_words = total_units.div_ceil(64);
        eval_mask.clear();
        eval_mask.resize(mask_words, 0u64);
        surv_units.clear();

        // 1. Collect seed candidates: top `seed_n` rows by Stage-1 `approx` (parallel on large vocab).
        let seed_n = (k * 2).max(32).min(rows);
        let seed_rows = find_top_approx_rows(approx, seed_n, allow_parallel);

        // 2. Build initial exact evaluation list: ALL `seen_local_ids` (when `apply_presence`) + seed rows.
        //    Evaluating ALL seen tokens up front guarantees zero false prunes under any positive OR negative
        //    `presence_penalty`, and lets Stage 2/3 treat every remaining unevaluated row as unseen (`eff == y_exact`).
        if apply_presence {
            for &id in seen {
                let r = id as usize;
                if r < rows {
                    let u = if is_w8 { r >> 4 } else { r };
                    let w = &mut eval_mask[u >> 6];
                    let bit = 1u64 << (u & 63);
                    if (*w & bit) == 0 {
                        *w |= bit;
                        surv_units.push(u);
                    }
                }
            }
        }
        for &(id, _) in &seed_rows {
            let r = id as usize;
            let u = if is_w8 { r >> 4 } else { r };
            let w = &mut eval_mask[u >> 6];
            let bit = 1u64 << (u & 63);
            if (*w & bit) == 0 {
                *w |= bit;
                surv_units.push(u);
            }
        }

        // Evaluate initial exact units -> tight initial `tau_k`!
        let seed_units_eval = surv_units.len();
        self.eval_exact_units_into_heap(
            lm_head,
            x_row,
            act,
            tok_idx,
            surv_units,
            apply_presence,
            seen,
            pen,
            k,
            allow_parallel,
            stage3_buf,
            out_cands,
        );
        let tau_cmp = relaxed_tau_cmp(out_cands, k);

        // 3. Stage 2: Scan `ub4(r) >= tau_cmp` (AVX-512F), skip already-evaluated units, refine
        //    only surviving rows with `BIT-3`, and collect surviving units with `ub5(r) >= tau_cmp`.
        surv_units.clear();
        let (stage1_surv, stage2_surv) = self.stage2_filter_and_bit3(
            approx,
            bit3_x,
            bit3_half_sum,
            x_norm,
            x_qerr,
            tau_cmp,
            eval_mask,
            allow_parallel,
            surv_units,
        );

        // 4. Stage 3: Deduplicate surviving units (against `eval_mask`) and evaluate exact `W8R16`/`BF16`.
        //    Note: for `W8R16`, multiple surviving rows in the same 16-row half map to the same `u`,
        //    so deduplicate in-place using `eval_mask`!
        let mut unique_len = 0usize;
        for i in 0..surv_units.len() {
            let u = surv_units[i];
            let w = &mut eval_mask[u >> 6];
            let bit = 1u64 << (u & 63);
            if (*w & bit) == 0 {
                *w |= bit;
                surv_units[unique_len] = u;
                unique_len += 1;
            }
        }
        surv_units.truncate(unique_len);
        let stage3_units_eval = surv_units.len();

        if !surv_units.is_empty() {
            self.eval_exact_units_into_heap(
                lm_head,
                x_row,
                act,
                tok_idx,
                surv_units,
                apply_presence,
                seen,
                pen,
                k,
                allow_parallel,
                stage3_buf,
                out_cands,
            );
        }

        out_cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        LmHeadTopkStats {
            total_rows: rows,
            stage1_survivors: stage1_surv,
            stage2_survivors: stage2_surv,
            exact_units_eval: seed_units_eval + stage3_units_eval,
            total_exact_units: total_units,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stage2_filter_and_bit3(
        &self,
        approx: &[f32],
        bit3_x: &[f32],
        bit3_half_sum: &[f32],
        x_norm: f32,
        x_qerr: f32,
        tau_cmp: f32,
        eval_mask: &[u64],
        allow_parallel: bool,
        out_units: &mut Vec<usize>,
    ) -> (usize, usize) {
        let rows = self.rows;
        let is_w8 = self.kind == IndexKind::W8R16;
        let use_w4 = !self.w4_bound.is_empty() && x_qerr != 0.0;

        if allow_parallel && rows >= 32_768 {
            let n_threads = pool::num_threads();
            let n_chunks = (n_threads * 2).min(rows.div_ceil(4096)).max(1);
            let chunk_rows = rows.div_ceil(n_chunks).div_ceil(16) * 16;
            let actual_chunks = rows.div_ceil(chunk_rows);
            let mut per_chunk: Vec<(usize, usize, Vec<usize>)> = (0..actual_chunks)
                .map(|_| (0, 0, Vec::new()))
                .collect();
            pool::par_chunks_mut(&mut per_chunk, 1, |ci, slot| {
                let r0 = ci * chunk_rows;
                let r1 = (r0 + chunk_rows).min(rows);
                let (s1, s2) = self.stage2_chunk(
                    r0,
                    r1,
                    approx,
                    bit3_x,
                    bit3_half_sum,
                    x_norm,
                    x_qerr,
                    use_w4,
                    tau_cmp,
                    eval_mask,
                    is_w8,
                    &mut slot[0].2,
                );
                slot[0].0 = s1;
                slot[0].1 = s2;
            });
            let mut tot_s1 = 0usize;
            let mut tot_s2 = 0usize;
            for (s1, s2, mut units) in per_chunk {
                tot_s1 += s1;
                tot_s2 += s2;
                out_units.append(&mut units);
            }
            (tot_s1, tot_s2)
        } else {
            self.stage2_chunk(
                0,
                rows,
                approx,
                bit3_x,
                bit3_half_sum,
                x_norm,
                x_qerr,
                use_w4,
                tau_cmp,
                eval_mask,
                is_w8,
                out_units,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stage2_chunk(
        &self,
        r0: usize,
        r1: usize,
        approx: &[f32],
        bit3_x: &[f32],
        bit3_half_sum: &[f32],
        x_norm: f32,
        x_qerr: f32,
        use_w4: bool,
        tau_cmp: f32,
        eval_mask: &[u64],
        is_w8: bool,
        out_units: &mut Vec<usize>,
    ) -> (usize, usize) {
        let mut s1_cnt = 0usize;
        let mut s2_cnt = 0usize;
        let mut r = r0;
        debug_assert!(r0.is_multiple_of(16));

        #[cfg(target_arch = "x86_64")]
        let use_avx512 = has_avx512f();
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx512 = false;

        let r4_ro = &self.r4_bound;
        let r5_ro = &self.r5_bound;
        let w4_ro = &self.w4_bound;

        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            while r + 16 <= r1 {
                // SAFETY: AVX-512F verified; `r + 16 <= r1 <= self.rows`.
                let m = unsafe {
                    if use_w4 {
                        ub4_mask_16_bf16_avx512(
                            approx.as_ptr().add(r),
                            r4_ro.as_ptr().add(r),
                            w4_ro.as_ptr().add(r),
                            x_norm,
                            x_qerr,
                            tau_cmp,
                        )
                    } else {
                        ub4_mask_16_w8_avx512(
                            approx.as_ptr().add(r),
                            r4_ro.as_ptr().add(r),
                            x_norm,
                            tau_cmp,
                        )
                    }
                };
                if m != 0 {
                    let mut bits = m;
                    while bits != 0 {
                        let lane = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let row = r + lane;
                        s1_cnt += 1;
                        let u = if is_w8 { row >> 4 } else { row };
                        if (eval_mask[u >> 6] & (1u64 << (u & 63))) != 0 {
                            continue;
                        }
                        // SAFETY: AVX-512F verified; `row < self.rows`, slices sized `cols` and `ng`.
                        let delta = unsafe {
                            bit3_delta_row_avx512(
                                self.bit3_mmap.as_ptr().add(row * self.bit3_row_bytes),
                                self.ng,
                                bit3_x.as_ptr(),
                                bit3_half_sum.as_ptr(),
                            )
                        };
                        let mut ub5 = r5_ro[row].mul_add(x_norm, approx[row] + delta);
                        if use_w4 {
                            ub5 = w4_ro[row].mul_add(x_qerr, ub5);
                        }
                        if ub5 >= tau_cmp || ub5.is_nan() {
                            s2_cnt += 1;
                            out_units.push(u);
                            if is_w8 {
                                // All 16 lanes belong to the same 16-row half (since `r` is 16-aligned!).
                                break;
                            }
                        }
                    }
                }
                r += 16;
            }
        }

        while r < r1 {
            let mut ub4 = r4_ro[r].mul_add(x_norm, approx[r]);
            if use_w4 {
                ub4 = w4_ro[r].mul_add(x_qerr, ub4);
            }
            if ub4 >= tau_cmp || ub4.is_nan() {
                s1_cnt += 1;
                let u = if is_w8 { r >> 4 } else { r };
                if (eval_mask[u >> 6] & (1u64 << (u & 63))) == 0 {
                    let delta = self.bit3_delta_row_dispatch(r, bit3_x, bit3_half_sum, use_avx512);
                    let mut ub5 = r5_ro[r].mul_add(x_norm, approx[r] + delta);
                    if use_w4 {
                        ub5 = w4_ro[r].mul_add(x_qerr, ub5);
                    }
                    if ub5 >= tau_cmp || ub5.is_nan() {
                        s2_cnt += 1;
                        out_units.push(u);
                    }
                }
            }
            r += 1;
        }
        (s1_cnt, s2_cnt)
    }

    #[inline]
    fn bit3_delta_row_dispatch(
        &self,
        row: usize,
        bit3_x: &[f32],
        bit3_half_sum: &[f32],
        use_avx512: bool,
    ) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            // SAFETY: AVX-512F verified; `row < self.rows`, `bit3_x.len() == self.cols`, `bit3_half_sum.len() == self.ng`.
            return unsafe {
                bit3_delta_row_avx512(
                    self.bit3_mmap.as_ptr().add(row * self.bit3_row_bytes),
                    self.ng,
                    bit3_x.as_ptr(),
                    bit3_half_sum.as_ptr(),
                )
            };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = use_avx512;
        // SAFETY: `row < self.rows` and `bit3_row_bytes == ng * 10`.
        unsafe {
            bit3_delta_row_scalar(
                self.bit3_mmap.as_ptr().add(row * self.bit3_row_bytes),
                self.ng,
                bit3_x,
                bit3_half_sum,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_exact_units_into_heap(
        &self,
        lm_head: &LinearWeight,
        x_row: &[f32],
        act: &QuantAct16,
        tok_idx: usize,
        units: &[usize],
        apply_presence: bool,
        seen: &[u32],
        pen: f32,
        k: usize,
        allow_parallel: bool,
        stage3_buf: &mut Vec<f32>,
        heap: &mut Vec<(u32, f32)>,
    ) {
        if units.is_empty() {
            return;
        }
        match lm_head {
            LinearWeight::W8R16 { r16, rows, cols } => {
                let n_u = units.len();
                stage3_buf.resize(n_u * 16, 0.0);
                let ng = r16.n_col_groups;
                let n16 = *cols / 16;
                let q_row = &act.q[tok_idx * *cols..(tok_idx + 1) * *cols];
                let d_row = &act.d[tok_idx * n16..(tok_idx + 1) * n16];
                let s_row = &act.sum128[tok_idx * n16..(tok_idx + 1) * n16];

                if allow_parallel && n_u >= 16 {
                    let chunk_u = n_u.div_ceil(pool::num_threads() * 2).clamp(2, 16);
                    pool::par_chunks_mut(stage3_buf, chunk_u * 16, |ci, out_chunk| {
                        let u0 = ci * chunk_u;
                        let cnt = out_chunk.len() / 16;
                        for j in 0..cnt {
                            let half_idx = units[u0 + j];
                            eval_w8r16_half_exact(
                                r16,
                                ng,
                                half_idx,
                                q_row,
                                d_row,
                                s_row,
                                &mut out_chunk[j * 16..(j + 1) * 16],
                            );
                        }
                    });
                } else {
                    for (j, &half_idx) in units.iter().enumerate() {
                        eval_w8r16_half_exact(
                            r16,
                            ng,
                            half_idx,
                            q_row,
                            d_row,
                            s_row,
                            &mut stage3_buf[j * 16..(j + 1) * 16],
                        );
                    }
                }

                for (j, &half_idx) in units.iter().enumerate() {
                    let r_base = half_idx * 16;
                    let valid = (*rows - r_base).min(16);
                    let vals = &stage3_buf[j * 16..j * 16 + valid];
                    for (lane, &v) in vals.iter().enumerate() {
                        let r = (r_base + lane) as u32;
                        let eff = if apply_presence && seen.binary_search(&r).is_ok() {
                            v - pen
                        } else {
                            v
                        };
                        if eff.is_finite() {
                            topk_push(heap, k, (r, eff));
                        }
                    }
                }
            }
            LinearWeight::Bf16(t) => {
                let n_u = units.len();
                let w_bytes = t.bytes();
                let row_bytes = self.cols * 2;
                let quad_limit = if self.rows * self.cols >= 65_536 && self.rows >= 32 {
                    (self.rows / 4) * 4
                } else {
                    0
                };
                stage3_buf.resize(n_u, 0.0);

                if allow_parallel && n_u >= 32 {
                    let chunk_u = n_u.div_ceil(pool::num_threads() * 2).clamp(8, 64);
                    pool::par_chunks_mut(stage3_buf, chunk_u, |ci, out_chunk| {
                        let u0 = ci * chunk_u;
                        for (j, dst) in out_chunk.iter_mut().enumerate() {
                            let r = units[u0 + j];
                            *dst = eval_bf16_row_exact(
                                &w_bytes[r * row_bytes..(r + 1) * row_bytes],
                                x_row,
                                r < quad_limit,
                            );
                        }
                    });
                } else {
                    for (j, &r) in units.iter().enumerate() {
                        stage3_buf[j] = eval_bf16_row_exact(
                            &w_bytes[r * row_bytes..(r + 1) * row_bytes],
                            x_row,
                            r < quad_limit,
                        );
                    }
                }

                for (&r, &v) in units.iter().zip(stage3_buf.iter()) {
                    let rid = r as u32;
                    let eff = if apply_presence && seen.binary_search(&rid).is_ok() {
                        v - pen
                    } else {
                        v
                    };
                    if eff.is_finite() {
                        topk_push(heap, k, (rid, eff));
                    }
                }
            }
            _ => unreachable!("LmHeadTopkIndex validated weight kind"),
        }
    }
}

#[inline]
fn par_chunk_rows_msb4(rows: usize, for_1tok: bool) -> usize {
    let n_threads = pool::num_threads();
    if for_1tok && rows >= n_threads * 128 {
        let target = n_threads * 4;
        let raw = rows.div_ceil(target);
        (raw.div_ceil(64) * 64).clamp(64, 512)
    } else {
        let target = n_threads * 4;
        let raw = rows.div_ceil(target);
        (raw.div_ceil(32) * 32).clamp(32, 256)
    }
}

fn find_top_approx_rows(approx: &[f32], seed_n: usize, allow_parallel: bool) -> Vec<(u32, f32)> {
    let rows = approx.len();
    if seed_n == 0 || rows == 0 {
        return Vec::new();
    }
    if allow_parallel && rows >= 32_768 {
        let n_threads = pool::num_threads();
        let chunk = rows.div_ceil(n_threads).div_ceil(16) * 16;
        let n_chunks = rows.div_ceil(chunk);
        let mut locals: Vec<Vec<(u32, f32)>> = (0..n_chunks)
            .map(|_| Vec::with_capacity(seed_n))
            .collect();
        pool::par_chunks_mut(&mut locals, 1, |ci, slot| {
            let r0 = ci * chunk;
            let r1 = (r0 + chunk).min(rows);
            scan_top_approx_slice(&approx[r0..r1], r0, seed_n, &mut slot[0]);
        });
        let mut merged = Vec::with_capacity(seed_n);
        for loc in locals {
            for item in loc {
                topk_push(&mut merged, seed_n, item);
            }
        }
        merged
    } else {
        let mut out = Vec::with_capacity(seed_n);
        scan_top_approx_slice(approx, 0, seed_n, &mut out);
        out
    }
}

#[inline]
fn scan_top_approx_slice(slice: &[f32], base_idx: usize, k: usize, heap: &mut Vec<(u32, f32)>) {
    let mut thresh = f32::NEG_INFINITY;
    #[cfg(target_arch = "x86_64")]
    if slice.len() >= 16 && has_avx512f() {
        // SAFETY: AVX-512F verified; `slice` bounds checked inside loop.
        unsafe {
            scan_top_approx_avx512(slice, base_idx, k, heap);
        }
        return;
    }
    for (off, &v) in slice.iter().enumerate() {
        if v.is_finite() && (heap.len() < k || v >= thresh) {
            topk_push(heap, k, ((base_idx + off) as u32, v));
            if heap.len() == k {
                thresh = heap[0].1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_top_approx_avx512(
    slice: &[f32],
    base_idx: usize,
    k: usize,
    heap: &mut Vec<(u32, f32)>,
) {
    use std::arch::x86_64::*;

    let len = slice.len();
    let ptr = slice.as_ptr();
    let mut i = 0usize;
    let mut thresh = if heap.len() < k {
        f32::NEG_INFINITY
    } else {
        heap[0].1
    };
    let mut thresh_v = _mm512_set1_ps(thresh);

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`.
        let m = unsafe {
            let v = _mm512_loadu_ps(ptr.add(i));
            _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v, thresh_v)
        };
        if m != 0 {
            let mut bits = m;
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let v = slice[i + lane];
                if v.is_finite() {
                    topk_push(heap, k, ((base_idx + i + lane) as u32, v));
                    if heap.len() == k {
                        thresh = heap[0].1;
                        thresh_v = _mm512_set1_ps(thresh);
                    }
                }
            }
        }
        i += 16;
    }

    for (off, &v) in slice[i..].iter().enumerate() {
        if v.is_finite() && (heap.len() < k || v >= thresh) {
            topk_push(heap, k, ((base_idx + i + off) as u32, v));
            if heap.len() == k {
                thresh = heap[0].1;
            }
        }
    }
}

/// Pack `batch` quantized activations into contiguous `P <= 4` panels for Stage-1 `MSB-4` GEMM.
/// Per col-group `g`, panel layout is:
/// - `4 * P` bytes: `bias_g[0..P]` (`f32`)
/// - For each `sub in 0..4`:
///   - `4` quads × `4 * P` bytes: `q` (`i8`) interleaved by `4`-element quad per token
///   - `4 * P` bytes: `d_eff[0..P]` (`f32`)
fn pack_msb4_panels(
    q_all: &[i8],
    d_eff_all: &[f32],
    bias_g_all: &[f32],
    batch: usize,
    cols: usize,
    out_bytes: &mut Vec<u8>,
    out_descs: &mut Vec<Msb4PanelDesc>,
) {
    let ng = cols / W8_GROUP;
    let n16 = cols / 16;
    out_descs.clear();
    let total_bytes = batch * ng * MSB4_PANEL_GROUP_BYTES;
    out_bytes.resize(total_bytes, 0);

    let mut tok0 = 0usize;
    let mut byte_off = 0usize;
    while tok0 < batch {
        let p = (batch - tok0).min(MSB4_PANEL_MAX_P);
        out_descs.push(Msb4PanelDesc { byte_off, width: p });
        let mut cursor = byte_off;
        for g in 0..ng {
            for s in 0..p {
                let bg = bias_g_all[(tok0 + s) * ng + g].to_le_bytes();
                out_bytes[cursor..cursor + 4].copy_from_slice(&bg);
                cursor += 4;
            }
            for sub in 0..4 {
                let s_idx = g * 4 + sub;
                for qq in 0..4 {
                    let col_base = s_idx * 16 + qq * 4;
                    for s in 0..p {
                        let q_base = (tok0 + s) * cols + col_base;
                        for c in 0..4 {
                            out_bytes[cursor + c] = q_all[q_base + c] as u8;
                        }
                        cursor += 4;
                    }
                }
                for s in 0..p {
                    let de = d_eff_all[(tok0 + s) * n16 + s_idx].to_le_bytes();
                    out_bytes[cursor..cursor + 4].copy_from_slice(&de);
                    cursor += 4;
                }
            }
        }
        debug_assert_eq!(cursor, byte_off + ng * MSB4_PANEL_GROUP_BYTES * p);
        byte_off = cursor;
        tok0 += p;
    }
}

/// Evaluate one 16-row half of `W8R16Buf` bit-identically (0 ULPs) to `w8r16_4groups_1tok_avx512`.
#[inline]
fn eval_w8r16_half_exact(
    r16: &W8R16Buf,
    ng: usize,
    half_idx: usize,
    q: &[i8],
    d: &[f32],
    sum128: &[i32],
    out16: &mut [f32],
) {
    debug_assert_eq!(out16.len(), 16);
    let rg = half_idx >> 1;
    let half = half_idx & 1;
    let grp_ptr = unsafe { r16.as_ptr().add(rg * ng * W8R16_BLOCK_BYTES) };
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        // SAFETY: AVX-512 VNNI verified; `rg < r16.n_row_groups`, `out16.len() == 16`.
        unsafe {
            w8r16_1half_1tok_avx512(
                grp_ptr,
                ng,
                half,
                q.as_ptr(),
                d.as_ptr(),
                sum128.as_ptr(),
                out16.as_mut_ptr(),
            );
        }
        return;
    }
    // Scalar exact mirror of `w8r16_1half_1tok_avx512`.
    let half_byte_off = half * 64;
    let scale_off = 2048 + half * 32;
    let mut acc = [0.0_f32; 16];
    for g in 0..ng {
        // SAFETY: `g < ng`, offsets within `W8R16_BLOCK_BYTES`.
        unsafe {
            let blk = grp_ptr.add(g * W8R16_BLOCK_BYTES);
            let mut t = [0.0_f32; 16];
            for sub in 0..4 {
                let s_idx = g * 4 + sub;
                let mut p = [-sum128[s_idx]; 16];
                let q_base = s_idx * 16;
                for qq in 0..4 {
                    let w_off = (sub * 4 + qq) * 128 + half_byte_off;
                    let x0 = q[q_base + qq * 4] as i32;
                    let x1 = q[q_base + qq * 4 + 1] as i32;
                    let x2 = q[q_base + qq * 4 + 2] as i32;
                    let x3 = q[q_base + qq * 4 + 3] as i32;
                    for (lane, p_lane) in p.iter_mut().enumerate() {
                        let wp = blk.add(w_off + lane * 4);
                        *p_lane += (*wp as i32) * x0
                            + (*wp.add(1) as i32) * x1
                            + (*wp.add(2) as i32) * x2
                            + (*wp.add(3) as i32) * x3;
                    }
                }
                let d_sub = d[s_idx];
                for lane in 0..16 {
                    t[lane] = if sub == 0 {
                        (p[lane] as f32) * d_sub
                    } else {
                        (p[lane] as f32).mul_add(d_sub, t[lane])
                    };
                }
            }
            for lane in 0..16 {
                let sc = bf16_to_f32(u16::from_le_bytes([
                    *blk.add(scale_off + lane * 2),
                    *blk.add(scale_off + lane * 2 + 1),
                ]));
                acc[lane] = t[lane].mul_add(sc, acc[lane]);
            }
        }
    }
    out16.copy_from_slice(&acc);
}

/// Evaluate one BF16 row bit-identically to `ops::matvec_bf16_bytes_seq`.
#[inline]
fn eval_bf16_row_exact(row_bytes: &[u8], x: &[f32], in_quad_group: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if in_quad_group && has_avx512_bw() {
        // SAFETY: AVX-512F + AVX-512BW verified; `row_bytes.len() == x.len() * 2`.
        return unsafe { dot_bf16_f32_1acc_avx512(row_bytes, x) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = in_quad_group;
    dot_bf16_f32(row_bytes, x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_bf16_f32_1acc_avx512(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = x.len();
    let w_ptr = row_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len` ensures 32 bytes in `w_ptr` and 16 f32s in `x_ptr`.
        unsafe {
            let w_raw = _mm256_loadu_si256(w_ptr.add(i * 2) as *const __m256i);
            let w_f32 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(w_raw)));
            let x_f32 = _mm512_loadu_ps(x_ptr.add(i));
            acc = _mm512_fmadd_ps(w_f32, x_f32, acc);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < len {
        // SAFETY: `i < len`.
        unsafe {
            let w = bf16_to_f32(u16::from_le_bytes([
                *w_ptr.add(i * 2),
                *w_ptr.add(i * 2 + 1),
            ]));
            sum = w.mul_add(*x_ptr.add(i), sum);
        }
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn w8r16_1half_1tok_avx512(
    grp_ptr: *const u8,
    g_count: usize,
    half: usize,
    q_ptr: *const i8,
    d_ptr: *const f32,
    s_ptr: *const i32,
    out16: *mut f32,
) {
    use std::arch::x86_64::*;

    let half_byte_off = half * 64;
    let scale_off = 2048 + half * 32;
    let mut blk = grp_ptr;
    let mut qp = q_ptr;
    let mut dp = d_ptr;
    let mut sp = s_ptr;
    let mut acc = _mm512_setzero_ps();
    for _ in 0..g_count {
        let mut t = _mm512_setzero_ps();
        for sub in 0..4 {
            let mut p = unsafe { _mm512_set1_epi32(-*sp) };
            for qq in 0..4 {
                let w_off = (sub * 4 + qq) * 128 + half_byte_off;
                _mm_prefetch::<_MM_HINT_NTA>(
                    blk.wrapping_add(2 * W8R16_BLOCK_BYTES + w_off) as *const i8,
                );
                let x4 = _mm512_set1_epi32(unsafe {
                    std::ptr::read_unaligned(qp.add(qq * 4) as *const i32)
                });
                let wv = unsafe { _mm512_loadu_si512(blk.add(w_off) as *const __m512i) };
                p = _mm512_dpbusd_epi32(p, wv, x4);
            }
            let d_sub = unsafe { _mm512_set1_ps(*dp) };
            let diff = _mm512_cvtepi32_ps(p);
            t = if sub == 0 {
                _mm512_mul_ps(diff, d_sub)
            } else {
                _mm512_fmadd_ps(diff, d_sub, t)
            };
            qp = unsafe { qp.add(16) };
            dp = unsafe { dp.add(1) };
            sp = unsafe { sp.add(1) };
        }
        let sv = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blk.add(scale_off) as *const __m256i),
            )))
        };
        _mm_prefetch::<_MM_HINT_NTA>(
            blk.wrapping_add(2 * W8R16_BLOCK_BYTES + scale_off) as *const i8,
        );
        acc = _mm512_fmadd_ps(t, sv, acc);
        blk = unsafe { blk.add(W8R16_BLOCK_BYTES) };
    }
    unsafe { _mm512_storeu_ps(out16, acc) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_32_rows_avx512(
    dst: *mut f32,
    acc0: std::arch::x86_64::__m512,
    acc1: std::arch::x86_64::__m512,
    valid_rows: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        if valid_rows == 32 {
            _mm512_storeu_ps(dst, acc0);
            _mm512_storeu_ps(dst.add(16), acc1);
        } else if valid_rows >= 16 {
            _mm512_storeu_ps(dst, acc0);
            let rem = valid_rows - 16;
            if rem > 0 {
                let mut tmp = [0.0_f32; 16];
                _mm512_storeu_ps(tmp.as_mut_ptr(), acc1);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst.add(16), rem);
            }
        } else {
            let mut tmp = [0.0_f32; 16];
            _mm512_storeu_ps(tmp.as_mut_ptr(), acc0);
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid_rows);
        }
    }
}

/// Stage-1 `MSB-4` single-token kernel for 64 rows (two adjacent `32×64` nibble-packed blocks).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn msb4_4groups_1tok_avx512(
    grp_a_ptr: *const u8,
    grp_b_ptr: *const u8,
    g_count: usize,
    q_ptr: *const i8,
    d_ptr: *const f32,
    bias_ptr: *const f32,
    out_raw: *mut f32,
    row_start: usize,
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut blka = grp_a_ptr;
    let mut blkb = grp_b_ptr;
    let mut qp = q_ptr;
    let mut dp = d_ptr;
    let mut bp = bias_ptr;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    for _ in 0..g_count {
        let bg = unsafe { _mm512_set1_ps(*bp) };
        bp = unsafe { bp.add(1) };
        let mut t0 = bg;
        let mut t1 = bg;
        let mut t2 = bg;
        let mut t3 = bg;
        for sub in 0..4 {
            let mut p0 = _mm512_setzero_si512();
            let mut p1 = _mm512_setzero_si512();
            let mut p2 = _mm512_setzero_si512();
            let mut p3 = _mm512_setzero_si512();
            for qq in 0..4 {
                let w_off = (sub * 4 + qq) * 64;
                _mm_prefetch::<_MM_HINT_NTA>(
                    blka.wrapping_add(MSB4_PF_DIST + w_off) as *const i8,
                );
                _mm_prefetch::<_MM_HINT_NTA>(
                    blkb.wrapping_add(MSB4_PF_DIST + w_off) as *const i8,
                );
                let x4 = _mm512_set1_epi32(unsafe {
                    std::ptr::read_unaligned(qp.add(qq * 4) as *const i32)
                });
                let pa = unsafe { _mm512_loadu_si512(blka.add(w_off) as *const __m512i) };
                let pb = unsafe { _mm512_loadu_si512(blkb.add(w_off) as *const __m512i) };
                let wv0 = _mm512_and_si512(pa, mask_0f);
                let wv1 = _mm512_and_si512(_mm512_srli_epi16::<4>(pa), mask_0f);
                let wv2 = _mm512_and_si512(pb, mask_0f);
                let wv3 = _mm512_and_si512(_mm512_srli_epi16::<4>(pb), mask_0f);
                p0 = _mm512_dpbusd_epi32(p0, wv0, x4);
                p1 = _mm512_dpbusd_epi32(p1, wv1, x4);
                p2 = _mm512_dpbusd_epi32(p2, wv2, x4);
                p3 = _mm512_dpbusd_epi32(p3, wv3, x4);
            }
            let d_sub = unsafe { _mm512_set1_ps(*dp) };
            t0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), d_sub, t0);
            t1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), d_sub, t1);
            t2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p2), d_sub, t2);
            t3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p3), d_sub, t3);
            qp = unsafe { qp.add(16) };
            dp = unsafe { dp.add(1) };
        }
        let sv0 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blka.add(1024) as *const __m256i),
            )))
        };
        let sv1 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blka.add(1056) as *const __m256i),
            )))
        };
        let sv2 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blkb.add(1024) as *const __m256i),
            )))
        };
        let sv3 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blkb.add(1056) as *const __m256i),
            )))
        };
        _mm_prefetch::<_MM_HINT_NTA>(blka.wrapping_add(MSB4_PF_DIST + 1024) as *const i8);
        _mm_prefetch::<_MM_HINT_NTA>(blkb.wrapping_add(MSB4_PF_DIST + 1024) as *const i8);
        acc0 = _mm512_fmadd_ps(t0, sv0, acc0);
        acc1 = _mm512_fmadd_ps(t1, sv1, acc1);
        acc2 = _mm512_fmadd_ps(t2, sv2, acc2);
        acc3 = _mm512_fmadd_ps(t3, sv3, acc3);
        blka = unsafe { blka.add(MSB4_BLOCK_BYTES) };
        blkb = unsafe { blkb.add(MSB4_BLOCK_BYTES) };
    }
    unsafe {
        let dst = out_raw.add(row_start);
        _mm512_storeu_ps(dst, acc0);
        _mm512_storeu_ps(dst.add(16), acc1);
        _mm512_storeu_ps(dst.add(32), acc2);
        _mm512_storeu_ps(dst.add(48), acc3);
    }
}

/// Stage-1 `MSB-4` single-token kernel for up to 32 rows (one `32×64` nibble-packed block).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn msb4_2groups_1tok_avx512(
    grp_ptr: *const u8,
    g_count: usize,
    q_ptr: *const i8,
    d_ptr: *const f32,
    bias_ptr: *const f32,
    out_raw: *mut f32,
    row_start: usize,
    valid_rows: usize,
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut blk = grp_ptr;
    let mut qp = q_ptr;
    let mut dp = d_ptr;
    let mut bp = bias_ptr;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    for _ in 0..g_count {
        let bg = unsafe { _mm512_set1_ps(*bp) };
        bp = unsafe { bp.add(1) };
        let mut t0 = bg;
        let mut t1 = bg;
        for sub in 0..4 {
            let mut p0 = _mm512_setzero_si512();
            let mut p1 = _mm512_setzero_si512();
            for qq in 0..4 {
                let w_off = (sub * 4 + qq) * 64;
                _mm_prefetch::<_MM_HINT_NTA>(
                    blk.wrapping_add(MSB4_PF_DIST + w_off) as *const i8,
                );
                let x4 = _mm512_set1_epi32(unsafe {
                    std::ptr::read_unaligned(qp.add(qq * 4) as *const i32)
                });
                let pa = unsafe { _mm512_loadu_si512(blk.add(w_off) as *const __m512i) };
                let wv0 = _mm512_and_si512(pa, mask_0f);
                let wv1 = _mm512_and_si512(_mm512_srli_epi16::<4>(pa), mask_0f);
                p0 = _mm512_dpbusd_epi32(p0, wv0, x4);
                p1 = _mm512_dpbusd_epi32(p1, wv1, x4);
            }
            let d_sub = unsafe { _mm512_set1_ps(*dp) };
            t0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), d_sub, t0);
            t1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), d_sub, t1);
            qp = unsafe { qp.add(16) };
            dp = unsafe { dp.add(1) };
        }
        let sv0 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blk.add(1024) as *const __m256i),
            )))
        };
        let sv1 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blk.add(1056) as *const __m256i),
            )))
        };
        _mm_prefetch::<_MM_HINT_NTA>(blk.wrapping_add(MSB4_PF_DIST + 1024) as *const i8);
        acc0 = _mm512_fmadd_ps(t0, sv0, acc0);
        acc1 = _mm512_fmadd_ps(t1, sv1, acc1);
        blk = unsafe { blk.add(MSB4_BLOCK_BYTES) };
    }
    unsafe { store_32_rows_avx512(out_raw.add(row_start), acc0, acc1, valid_rows) };
}

/// Batched `P`-wide (`P <= 4`) Stage-1 `MSB-4` kernel for 32 output rows over `g_count` col-groups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn msb4_2groups_panel_gslice_avx512<const P: usize>(
    grp_ptr: *const u8,
    panel_ptr: *const u8,
    g_count: usize,
    acc0_inout: &mut [std::arch::x86_64::__m512; P],
    acc1_inout: &mut [std::arch::x86_64::__m512; P],
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm512_set1_epi8(0x0F);
    let mut blk = grp_ptr;
    let mut pp = panel_ptr;
    for _ in 0..g_count {
        let mut t0 = [_mm512_setzero_ps(); P];
        let mut t1 = [_mm512_setzero_ps(); P];
        for s in 0..P {
            let bg = unsafe {
                _mm512_set1_ps(f32::from_bits(std::ptr::read_unaligned(
                    pp.add(s * 4) as *const u32,
                )))
            };
            t0[s] = bg;
            t1[s] = bg;
        }
        pp = unsafe { pp.add(4 * P) };
        for sub in 0..4 {
            let mut p0 = [_mm512_setzero_si512(); P];
            let mut p1 = [_mm512_setzero_si512(); P];
            for qq in 0..4 {
                let w_off = (sub * 4 + qq) * 64;
                let pa = unsafe { _mm512_loadu_si512(blk.add(w_off) as *const __m512i) };
                let wv0 = _mm512_and_si512(pa, mask_0f);
                let wv1 = _mm512_and_si512(_mm512_srli_epi16::<4>(pa), mask_0f);
                for s in 0..P {
                    let x4 = unsafe {
                        _mm512_set1_epi32(std::ptr::read_unaligned(pp.add(s * 4) as *const i32))
                    };
                    p0[s] = _mm512_dpbusd_epi32(p0[s], wv0, x4);
                    p1[s] = _mm512_dpbusd_epi32(p1[s], wv1, x4);
                }
                pp = unsafe { pp.add(4 * P) };
            }
            for s in 0..P {
                let d_sub = unsafe {
                    _mm512_set1_ps(f32::from_bits(std::ptr::read_unaligned(
                        pp.add(s * 4) as *const u32,
                    )))
                };
                t0[s] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0[s]), d_sub, t0[s]);
                t1[s] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1[s]), d_sub, t1[s]);
            }
            pp = unsafe { pp.add(4 * P) };
        }
        let sv0 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blk.add(1024) as *const __m256i),
            )))
        };
        let sv1 = unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256(blk.add(1056) as *const __m256i),
            )))
        };
        for s in 0..P {
            acc0_inout[s] = _mm512_fmadd_ps(t0[s], sv0, acc0_inout[s]);
            acc1_inout[s] = _mm512_fmadd_ps(t1[s], sv1, acc1_inout[s]);
        }
        blk = unsafe { blk.add(MSB4_BLOCK_BYTES) };
    }
}

/// L1d/L2 cache-blocked panel executor for batched Stage-1 `MSB-4` GEMM (`G_TILE = 8` = 8.7 KiB in L1d).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn msb4_2groups_exec_panels_avx512(
    grp_ptr: *const u8,
    ng: usize,
    panels_bytes: &[u8],
    descs: &[Msb4PanelDesc],
    out_raw: *mut f32,
    row_start: usize,
    total_rows: usize,
    valid_rows: usize,
) {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    const B_L2: usize = 256;
    const G_TILE: usize = 8;

    let base_pp = panels_bytes.as_ptr();
    macro_rules! run_msb4_panel {
        ($p:expr, $blk:expr, $pp:expr, $g_count:expr, $acc0_buf:expr, $acc1_buf:expr, $first:expr, $last:expr, $out_base:expr) => {{
            let mut acc0 = [_mm512_setzero_ps(); $p];
            let mut acc1 = [_mm512_setzero_ps(); $p];
            if !$first {
                for s in 0..$p {
                    acc0[s] = unsafe { _mm512_loadu_ps($acc0_buf[s].as_ptr() as *const f32) };
                    acc1[s] = unsafe { _mm512_loadu_ps($acc1_buf[s].as_ptr() as *const f32) };
                }
            }
            unsafe {
                msb4_2groups_panel_gslice_avx512::<$p>($blk, $pp, $g_count, &mut acc0, &mut acc1)
            };
            if $last {
                for s in 0..$p {
                    unsafe {
                        store_32_rows_avx512(
                            $out_base.add(s * total_rows),
                            acc0[s],
                            acc1[s],
                            valid_rows,
                        );
                    }
                }
            } else {
                for s in 0..$p {
                    unsafe {
                        _mm512_storeu_ps($acc0_buf[s].as_mut_ptr() as *mut f32, acc0[s]);
                        _mm512_storeu_ps($acc1_buf[s].as_mut_ptr() as *mut f32, acc1[s]);
                    }
                }
            }
        }};
    }

    if descs.len() == 1 {
        let pd = descs[0];
        let pp = unsafe { base_pp.add(pd.byte_off) };
        let out_base = unsafe { out_raw.add(row_start) };
        let dummy: &mut [MaybeUninit<[f32; 16]>] = &mut [];
        match pd.width {
            1 => run_msb4_panel!(1, grp_ptr, pp, ng, dummy, dummy, true, true, out_base),
            2 => run_msb4_panel!(2, grp_ptr, pp, ng, dummy, dummy, true, true, out_base),
            3 => run_msb4_panel!(3, grp_ptr, pp, ng, dummy, dummy, true, true, out_base),
            4 => run_msb4_panel!(4, grp_ptr, pp, ng, dummy, dummy, true, true, out_base),
            _ => unreachable!(),
        }
        return;
    }

    let mut acc0_buf = [MaybeUninit::<[f32; 16]>::uninit(); B_L2];
    let mut acc1_buf = [MaybeUninit::<[f32; 16]>::uninit(); B_L2];
    let mut b0 = 0usize;
    let mut d0 = 0usize;
    while d0 < descs.len() {
        let mut d_end = d0;
        let mut nb = 0usize;
        while d_end < descs.len() && nb + descs[d_end].width <= B_L2 {
            nb += descs[d_end].width;
            d_end += 1;
        }
        let mut g0 = 0usize;
        while g0 < ng {
            let g_count = (ng - g0).min(G_TILE);
            let first = g0 == 0;
            let last = g0 + g_count == ng;
            let blk = unsafe { grp_ptr.add(g0 * MSB4_BLOCK_BYTES) };
            let mut s0 = 0usize;
            for pd in &descs[d0..d_end] {
                let p = pd.width;
                let pp = unsafe { base_pp.add(pd.byte_off + g0 * MSB4_PANEL_GROUP_BYTES * p) };
                let out_base = unsafe { out_raw.add((b0 + s0) * total_rows + row_start) };
                match p {
                    1 => run_msb4_panel!(1, blk, pp, g_count, &mut acc0_buf[s0..s0 + 1], &mut acc1_buf[s0..s0 + 1], first, last, out_base),
                    2 => run_msb4_panel!(2, blk, pp, g_count, &mut acc0_buf[s0..s0 + 2], &mut acc1_buf[s0..s0 + 2], first, last, out_base),
                    3 => run_msb4_panel!(3, blk, pp, g_count, &mut acc0_buf[s0..s0 + 3], &mut acc1_buf[s0..s0 + 3], first, last, out_base),
                    4 => run_msb4_panel!(4, blk, pp, g_count, &mut acc0_buf[s0..s0 + 4], &mut acc1_buf[s0..s0 + 4], first, last, out_base),
                    _ => unreachable!(),
                }
                s0 += p;
            }
            g0 += g_count;
        }
        b0 += nb;
        d0 = d_end;
    }
}

/// Pure AVX-512F 16-row `ub4 >= tau_cmp` (or `NaN`, via `_CMP_NLT_UQ`) mask for `W8R16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn ub4_mask_16_w8_avx512(
    approx_ptr: *const f32,
    r4_ptr: *const f32,
    x_norm: f32,
    tau_cmp: f32,
) -> u16 {
    use std::arch::x86_64::*;
    unsafe {
        let a = _mm512_loadu_ps(approx_ptr);
        let r4 = _mm512_loadu_ps(r4_ptr);
        let ub = _mm512_fmadd_ps(r4, _mm512_set1_ps(x_norm), a);
        _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(ub, _mm512_set1_ps(tau_cmp))
    }
}

/// Pure AVX-512F 16-row `ub4 >= tau_cmp` (or `NaN`, via `_CMP_NLT_UQ`) mask for `BF16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn ub4_mask_16_bf16_avx512(
    approx_ptr: *const f32,
    r4_ptr: *const f32,
    w4_ptr: *const f32,
    x_norm: f32,
    x_qerr: f32,
    tau_cmp: f32,
) -> u16 {
    use std::arch::x86_64::*;
    unsafe {
        let a = _mm512_loadu_ps(approx_ptr);
        let r4 = _mm512_loadu_ps(r4_ptr);
        let w4 = _mm512_loadu_ps(w4_ptr);
        let ub = _mm512_fmadd_ps(
            w4,
            _mm512_set1_ps(x_qerr),
            _mm512_fmadd_ps(r4, _mm512_set1_ps(x_norm), a),
        );
        _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(ub, _mm512_set1_ps(tau_cmp))
    }
}

/// Pure AVX-512F `BIT-3` refinement delta for one surviving row (reads contiguous `ng * 10` bytes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn bit3_delta_row_avx512(
    row_bit3: *const u8,
    ng: usize,
    bit3_x: *const f32,
    bit3_half_sum: *const f32,
) -> f32 {
    use std::arch::x86_64::*;

    let scales_ptr = row_bit3;
    let masks_ptr = unsafe { row_bit3.add(ng * 2) };
    let mut delta = 0.0_f32;
    for g in 0..ng {
        // SAFETY: `g < ng`, `bit3_x` has `ng * 64` floats, `bit3_half_sum` has `ng` floats.
        unsafe {
            let sc = bf16_to_f32(u16::from_le_bytes([
                *scales_ptr.add(g * 2),
                *scales_ptr.add(g * 2 + 1),
            ]));
            let mask64 = std::ptr::read_unaligned(masks_ptr.add(g * 8) as *const u64);
            let m0 = (mask64 & 0xFFFF) as u16;
            let m1 = ((mask64 >> 16) & 0xFFFF) as u16;
            let m2 = ((mask64 >> 32) & 0xFFFF) as u16;
            let m3 = (mask64 >> 48) as u16;
            let xp = bit3_x.add(g * W8_GROUP);
            let mut acc = _mm512_maskz_loadu_ps(m0, xp);
            acc = _mm512_mask_add_ps(acc, m1, acc, _mm512_loadu_ps(xp.add(16)));
            acc = _mm512_mask_add_ps(acc, m2, acc, _mm512_loadu_ps(xp.add(32)));
            acc = _mm512_mask_add_ps(acc, m3, acc, _mm512_loadu_ps(xp.add(48)));
            let g_sum = _mm512_reduce_add_ps(acc) - *bit3_half_sum.add(g);
            delta = sc.mul_add(g_sum, delta);
        }
    }
    delta
}

unsafe fn bit3_delta_row_scalar(
    row_bit3: *const u8,
    ng: usize,
    bit3_x: &[f32],
    bit3_half_sum: &[f32],
) -> f32 {
    let scales_ptr = row_bit3;
    let masks_ptr = unsafe { row_bit3.add(ng * 2) };
    let mut delta = 0.0_f32;
    for (g, &hs) in bit3_half_sum.iter().enumerate().take(ng) {
        // SAFETY: `g < ng`, `bit3_x.len() == ng * 64`, `bit3_half_sum.len() == ng`.
        unsafe {
            let sc = bf16_to_f32(u16::from_le_bytes([
                *scales_ptr.add(g * 2),
                *scales_ptr.add(g * 2 + 1),
            ]));
            let mut mask64 = std::ptr::read_unaligned(masks_ptr.add(g * 8) as *const u64);
            let base = g * W8_GROUP;
            let mut sum = 0.0_f32;
            while mask64 != 0 {
                let bit = mask64.trailing_zeros() as usize;
                mask64 &= mask64 - 1;
                sum += bit3_x[base + bit];
            }
            delta = sc.mul_add(sum - hs, delta);
        }
    }
    delta
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::f32_to_bf16;
    use crate::quant::{W8R16Buf, W8_BLOCK_BYTES};

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as i32) - (1 << 23);
        (bits as f32) / ((1 << 23) as f32)
    }

    fn ref_topk_from_full(
        full_logits: &[f32],
        req: LmHeadTopkReq<'_>,
    ) -> Vec<(u32, f32)> {
        let apply_pen = !req.seen_local_ids.is_empty()
            && req.presence_penalty.is_finite()
            && req.presence_penalty != 0.0;
        let mut all: Vec<(u32, f32)> = full_logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                let eff = if apply_pen && req.seen_local_ids.binary_search(&(i as u32)).is_ok() {
                    v - req.presence_penalty
                } else {
                    v
                };
                eff.is_finite().then_some((i as u32, eff))
            })
            .collect();
        all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(req.k);
        all
    }

    fn make_synthetic_w8_weight(rows: usize, cols: usize, seed: &mut u64) -> Option<LinearWeight> {
        let ng = cols / W8_GROUP;
        let mut raw = vec![0u8; rows * ng * W8_BLOCK_BYTES];
        for r in 0..rows {
            for g in 0..ng {
                let off = (r * ng + g) * W8_BLOCK_BYTES;
                let sc = f32_to_bf16((lcg(seed).abs() * 0.03 + 0.002).max(1e-4));
                raw[off..off + 2].copy_from_slice(&sc.to_le_bytes());
                for j in 0..W8_GROUP {
                    // Plant some exact-multiple-of-16 rows & extreme [-127, 127] values.
                    let q = if r == 7 {
                        ((lcg(seed) * 7.0).round() as i8).saturating_mul(16)
                    } else if r == 19 && j == 0 {
                        127i8
                    } else if r == 20 && j == 0 {
                        -127i8
                    } else {
                        (lcg(seed) * 127.0).round().clamp(-127.0, 127.0) as i8
                    };
                    raw[off + 2 + j] = q as u8;
                }
            }
        }
        let r16 = W8R16Buf::from_w8_g64(&raw, 1, rows, cols);
        Some(LinearWeight::W8R16 { r16, rows, cols })
    }

    fn make_synthetic_bf16_weight(rows: usize, cols: usize, seed: &mut u64) -> LinearWeight {
        let mut raw = vec![0u8; rows * cols * 2];
        for r in 0..rows {
            for c in 0..cols {
                let v = if r == 11 {
                    0.0_f32
                } else {
                    lcg(seed) * 0.15
                };
                let b = f32_to_bf16(v).to_le_bytes();
                let off = (r * cols + c) * 2;
                raw[off] = b[0];
                raw[off + 1] = b[1];
            }
        }
        LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(raw, vec![rows, cols]))
    }

    fn verify_weight_exact_parity(w: &LinearWeight, seed: &mut u64) {
        let rows = w.rows();
        let cols = w.cols();
        let Some(index) = LmHeadTopkIndex::build(w) else {
            return;
        };
        let mut scratch = LmHeadTopkScratch::default();

        for &batch in &[1usize, 2, 4, 9] {
            let mut x_batch = vec![0.0_f32; batch * cols];
            for b in 0..batch {
                for c in 0..cols {
                    // Mix sharp peaked signal + normal noise + zero vector edge case.
                    x_batch[b * cols + c] = if b == batch - 1 && batch == 4 {
                        0.0
                    } else {
                        lcg(seed) * 3.5
                    };
                }
            }
            // Also inject a strong match to row 37 on token 0 so top-1 / top-20 stand out cleanly.
            let mut row37 = vec![0.0_f32; cols];
            match w {
                LinearWeight::W8R16 { r16, .. } => r16.decode_row(0, 37.min(rows - 1), cols, &mut row37),
                LinearWeight::Bf16(t) => {
                    let rb = cols * 2;
                    let rr = 37.min(rows - 1);
                    let sl = &t.bytes()[rr * rb..(rr + 1) * rb];
                    for c in 0..cols {
                        row37[c] = bf16_to_f32(u16::from_le_bytes([sl[c * 2], sl[c * 2 + 1]]));
                    }
                }
                _ => unreachable!(),
            }
            for c in 0..cols {
                x_batch[c] += 25.0 * row37[c];
            }

            let seen_a: Vec<u32> = (0..rows as u32).step_by(17).take(25).collect();
            let seen_b: Vec<u32> = vec![0, 1, 7, 37.min(rows as u32 - 1), (rows - 1) as u32];
            let mut reqs = Vec::with_capacity(batch);
            for b in 0..batch {
                let (k, pen, seen): (usize, f32, &[u32]) = match b % 4 {
                    0 => (20, 0.0, &[]),
                    1 => (1, 0.0, &[]),
                    2 => (20, 1.5, &seen_a),
                    _ => (12, -2.5, &seen_b),
                };
                reqs.push(LmHeadTopkReq {
                    k,
                    presence_penalty: pen,
                    seen_local_ids: seen,
                });
            }

            let mut out_topk = vec![Vec::new(); batch];
            index.exact_topk_batch(w, &x_batch, &reqs, &mut scratch, &mut out_topk);

            for b in 0..batch {
                // Compare against canonical single-token `matvec` (bit-exact target!).
                let mut full = vec![0.0_f32; rows];
                w.matvec(&x_batch[b * cols..(b + 1) * cols], &mut full);
                let expected = ref_topk_from_full(&full, reqs[b]);
                assert_eq!(
                    out_topk[b].len(),
                    expected.len(),
                    "batch={batch} b={b} len mismatch"
                );
                for (rank, (&got, &exp)) in out_topk[b].iter().zip(expected.iter()).enumerate() {
                    assert_eq!(
                        got.0, exp.0,
                        "batch={batch} b={b} rank={rank} token id mismatch: got={got:?} exp={exp:?}"
                    );
                    assert_eq!(
                        got.1.to_bits(),
                        exp.1.to_bits(),
                        "batch={batch} b={b} rank={rank} logit bit mismatch: got={} ({:#x}) exp={} ({:#x})",
                        got.1,
                        got.1.to_bits(),
                        exp.1,
                        exp.1.to_bits()
                    );
                }
            }
        }

        // Edge case: NaN / Inf activation must still match full exact evaluation without panicking.
        let mut x_nan = vec![1.0_f32; cols];
        x_nan[5] = f32::NAN;
        let req = [LmHeadTopkReq {
            k: 5,
            presence_penalty: 1.5,
            seen_local_ids: &[0, 3],
        }];
        let mut out_nan = vec![Vec::new(); 1];
        index.exact_topk_batch(w, &x_nan, &req, &mut scratch, &mut out_nan);
        let mut full_nan = vec![0.0_f32; rows];
        w.matvec(&x_nan, &mut full_nan);
        assert_eq!(out_nan[0], ref_topk_from_full(&full_nan, req[0]));
    }

    #[test]
    fn exact_topk_w8r16_bit_exact_parity_all_modes() {
        let mut seed = 0x1122_3344_5566_7788_u64;
        for &(rows, cols) in &[(64usize, 64usize), (259, 128), (1024, 256)] {
            if let Some(w) = make_synthetic_w8_weight(rows, cols, &mut seed) {
                verify_weight_exact_parity(&w, &mut seed);
            }
        }
    }

    #[test]
    fn exact_topk_bf16_bit_exact_parity_all_modes() {
        let mut seed = 0x9988_7766_5544_3322_u64;
        for &(rows, cols) in &[(64usize, 64usize), (259, 128), (1024, 256)] {
            let w = make_synthetic_bf16_weight(rows, cols, &mut seed);
            verify_weight_exact_parity(&w, &mut seed);
        }
    }

    #[test]
    fn exact_topk_prunes_heavily_on_peaked_logits() {
        let mut seed = 0xabcd_ef01_2345_6789_u64;
        let rows = 4096usize;
        let cols = 512usize;
        let Some(w) = make_synthetic_w8_weight(rows, cols, &mut seed) else {
            return;
        };
        let index = LmHeadTopkIndex::build(&w).expect("w8r16 builds index");
        let mut row0 = vec![0.0_f32; cols];
        if let LinearWeight::W8R16 { r16, .. } = &w {
            r16.decode_row(0, 123, cols, &mut row0);
        }
        let x: Vec<f32> = row0.iter().map(|&v| v * 80.0).collect();
        let req = [LmHeadTopkReq {
            k: 1,
            presence_penalty: 0.0,
            seen_local_ids: &[],
        }];
        let mut scratch = LmHeadTopkScratch::default();
        let mut out = vec![Vec::new(); 1];
        let stats = index.exact_topk_batch_with_stats(&w, &x, &req, &mut scratch, &mut out);
        assert_eq!(out[0][0].0, 123);
        assert!(
            stats.stage2_survivors < rows / 10,
            "expected >90% pruning on peaked logits, got stats={stats:?}"
        );
    }

    #[test]
    #[ignore = "loads full 35B W8 model on /data to measure real prune % and 0-ULP parity"]
    fn real_w8_lm_head_exact_topk_prune_rate_and_bit_exact_parity() {
        use std::path::Path;
        use crate::model::Qwen4Model;
        use crate::tokenizer::{ChatMessage, Qwen4Tokenizer, ReasoningEffort};

        let model_dir = Path::new("/data/virvel_miniswe_lmhead/qwen4_35b_a3b_full_w8");
        let model = Qwen4Model::load(model_dir).expect("load full_w8");
        let tok = Qwen4Tokenizer::load(model_dir).expect("load tokenizer");
        let prompt_text = concat!(
            "You are solving a Python coding task in a repository.\n",
            "Inspect solution.py, implement the requested function cleanly, ",
            "verify edge cases with doctests and boundary inputs, and summarize the change.\n",
            "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n",
            "    if len(numbers) < 2:\n",
            "        return False\n",
            "    sorted_nums = sorted(numbers)\n",
            "    for i in range(len(sorted_nums) - 1):\n",
            "        if sorted_nums[i + 1] - sorted_nums[i] < threshold:\n",
            "            return True\n",
            "    return False\n",
        );
        let prompt = tok
            .encode_chat(
                &[ChatMessage::user(prompt_text.to_owned())],
                &[],
                false,
                ReasoningEffort::Off,
                true,
            )
            .expect("encode");

        let hidden = model.config.hidden_size;
        let vocab = model.config.lm_head_vocab_size;
        let mut cache = model.new_cache();
        let mut h = vec![0.0_f32; hidden];
        model.prefill_tokens_into(&mut cache, &prompt, &mut h);

        let mut hiddens: Vec<Vec<f32>> = Vec::new();
        let mut full_logits = vec![0.0_f32; vocab];
        let mut seen: Vec<u32> = Vec::new();
        for step in 0..16 {
            hiddens.push(h.clone());
            model.logits_into(&h, &mut full_logits);
            let local = full_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0 as u32;
            if let Err(p) = seen.binary_search(&local) {
                seen.insert(p, local);
            }
            if step + 1 < 16 {
                let g = model.map_local_to_global(local);
                model.forward_hidden_into(&mut cache, g, &mut h);
            }
        }

        let mut scratch = LmHeadTopkScratch::default();
        for &(label, k, pen, use_seen) in &[
            ("greedy k=1 (no pen)", 1usize, 0.0_f32, false),
            ("top_k=20 (no pen)", 20usize, 0.0_f32, false),
            ("top_k=20 (pen=1.5)", 20usize, 1.5_f32, true),
        ] {
            let mut tot_rows = 0usize;
            let mut tot_s1 = 0usize;
            let mut tot_s2 = 0usize;
            let mut tot_u = 0usize;
            let mut tot_u_all = 0usize;
            for hv in &hiddens {
                model.logits_into(hv, &mut full_logits);
                let req = LmHeadTopkReq {
                    k,
                    presence_penalty: pen,
                    seen_local_ids: if use_seen { &seen } else { &[] },
                };
                let mut out = [Vec::new()];
                let st = model.lm_head_exact_topk_batch_with_stats(
                    hv,
                    &[req],
                    &mut scratch,
                    &mut out,
                );
                let expected = ref_topk_from_full(&full_logits, req);
                assert_eq!(out[0].len(), expected.len());
                for (&g, &e) in out[0].iter().zip(expected.iter()) {
                    assert_eq!(g.0, e.0, "{label}: token id mismatch");
                    assert_eq!(g.1.to_bits(), e.1.to_bits(), "{label}: logit bit mismatch");
                }
                tot_rows += st.total_rows;
                tot_s1 += st.stage1_survivors;
                tot_s2 += st.stage2_survivors;
                tot_u += st.exact_units_eval;
                tot_u_all += st.total_exact_units;
            }
            let s1_prune = 100.0 * (1.0 - (tot_s1 as f64) / (tot_rows as f64));
            let s2_prune = 100.0 * (1.0 - (tot_s2 as f64) / (tot_rows as f64));
            let u_pct = 100.0 * (tot_u as f64) / (tot_u_all as f64);
            eprintln!(
                "REAL W8 {label:20}: Stage1_pruned={s1_prune:.3}% Stage2_pruned={s2_prune:.3}% exact_16row_halves={u_pct:.3}% (0-ULP bit-exact across 16 steps!)"
            );
        }
    }
}
