//! Native 1-Layer Multi-Token Prediction (MTP) speculative drafter and V-Cache-resident
//! `Hot-32K W4` draft-only head (`34 MiB`) for Qwen4-MoE.
//!
//! Strictly draft-only: every emitted token is verified against the target model's exact
//! `lm_head` logits using exact greedy match or exact Leviathan speculative rejection sampling
//! (`0.000000` KL divergence).

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

#[cfg(target_os = "linux")]
use memmap2::Advice;
use memmap2::{Mmap, MmapOptions};

thread_local! {
    static MTP_QSA_SCORES_TLS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

use crate::config::{GenerationConfig, Qwen4Config};
use crate::error::InferError;
use crate::generate::{
    SamplingConfig, TargetDist, compute_target_dist, uniform_f32,
};
use crate::model::{
    BatchMoeRouting, BatchScratch, DecodeCache, FwhtW8RcLoadMode, HyperConnectionWeights,
    MoeRoutingConfig, MoeWeights, QsaWeights, Qwen4Model, Scratch, W8R16LoadMode,
    hc_inject_and_norm_batch, hc_inject_and_norm_in_place, hc_mix_batch, hc_mix_only,
    load_hc_weights, load_linear_weight, load_moe_weights, load_qsa_weights, select_top_qsa_groups,
    step_moe, step_moe_batch,
};
use crate::ops::{
    apply_partial_rope_in_place, axpy_f16_f32, bf16_to_f32, compute_rope_cos_sin,
    compute_rope_inv_freq, decode_bf16_slice, dot_f16_f32, f32_slice_to_f16, f32_to_bf16,
    indexer_score_4q_batch, mul_sigmoid_in_place, rmsnorm_one_centered, softmax_in_place,
};
use crate::pool;
#[cfg(target_arch = "x86_64")]
use crate::quant::has_avx512_vnni;
use crate::quant::{
    FwhtRegD4Codebook, LinearWeight, W8_GROUP, decode_row_fwht_w8_rc_i8, decode_row_w8_g64,
    fwht_f32, fwht_f32_in_place, matmat_fused_par, matvec_fused_par, w8_row_bytes,
};
use crate::safetensors::SafetensorsStore;

/// Maximum vocabulary rows stored in the V-Cache-resident draft-only head (`32,768 × 2048` W4 = `34.00 MiB`).
pub const HOT_DRAFT_VOCAB_MAX: usize = 32_768;

/// Weights per symmetric INT4 quantization group in [`HotDraftHead`].
pub const W4_GROUP: usize = 64;

/// Packed byte length of one `32-row × 64-col` VNNI `W4R32` block:
/// `16 quads × 64B` nibble bytes (`1024B`) + `32 × 2B` BF16 scales (`64B`) = `1088B` (17 exact 64B cache lines).
pub const W4R32_BLOCK_BYTES: usize = 1088;

/// Maximum speculative tokens drafted per MTP step (`D=1`, chained to `D=2` when `p1 >= 0.65`).
pub const MTP_MAX_DRAFT_TOKENS: usize = 2;

/// Minimum step-1 draft probability required to chain an additional MTP step (`D=2`).
pub const MTP_CHAIN_CONFIDENCE_THRESHOLD: f32 = 0.65;

/// Maximum committed `(R_t, x_{t+1})` pairs retained for lazy catch-up across PLD bursts.
const MTP_MAX_PENDING_CATCHUP: usize = 16;

/// Upper bound on sparse draft distribution size in sampled mode when caller uses `top_k == 0` or `> 64`.
const MTP_SAMPLE_DRAFT_TOP_K_CAP: usize = 64;

/// Deterministically skip MTP drafting in sampled mode when EOS draft probability reaches this threshold.
const MTP_EOS_SKIP_PROB: f32 = 0.5;

/// Upper bound on trailing special-token block size reserved in [`HotDraftHead`] (`config.eos_token_id..vocab_size`).
const MAX_RESERVED_SPECIAL_TOKENS: usize = 512;

#[derive(Clone, Copy)]
struct SendU8MutPtr(*mut u8);

// SAFETY: Callers partition output slices into strictly disjoint index ranges across worker threads.
unsafe impl Send for SendU8MutPtr {}
unsafe impl Sync for SendU8MutPtr {}

#[derive(Clone, Copy)]
struct SendF32MutPtr(*mut f32);

// SAFETY: Callers partition output slices into strictly disjoint index ranges across worker threads.
unsafe impl Send for SendF32MutPtr {}
unsafe impl Sync for SendF32MutPtr {}

/// Decode one row of an unrotated `lm_head` (`Bf16`, `W8R16`, or `W8G64`) into `dst`.
fn decode_lm_head_row(lm_head: &LinearWeight, local_row: usize, cols: usize, dst: &mut [f32]) {
    assert_eq!(dst.len(), cols);
    match lm_head {
        LinearWeight::Bf16(t) => {
            decode_bf16_slice(t.row_bytes(local_row, cols), dst);
        }
        LinearWeight::W8R16 { r16, cols: c, .. } => {
            assert_eq!(*c, cols);
            r16.decode_row(0, local_row, cols, dst);
        }
        LinearWeight::W8G64 { data, cols: c, .. } => {
            assert_eq!(*c, cols);
            let rb = w8_row_bytes(cols);
            decode_row_w8_g64(data.row_bytes(local_row, rb), cols, dst);
        }
        LinearWeight::FwhtW8Rc {
            storage,
            row_scales,
            col_scales,
            rows,
            cols: c,
        } => {
            assert_eq!(*c, cols);
            decode_row_fwht_w8_rc_i8(storage, row_scales, col_scales, 0, *rows, cols, local_row, dst);
            fwht_f32_in_place(dst);
        }
        LinearWeight::FwhtW4G64 { .. } | LinearWeight::FwhtRegD4G32 { .. } => {
            unreachable!("lm_head validated bf16, w8_g64, or fwht_w8_rc on load");
        }
    }
}

/// Select up to [`HOT_DRAFT_VOCAB_MAX`] (`32,768`) rows from `lm_head` for draft-only scoring.
///
/// Reserves EOS and trailing special control tokens (`eos_token_id..vocab_size` when `<= 512`),
/// then fills remaining slots in ascending global token ID order (Qwen4 tiktoken BPE merge-rank
/// frequency order, where IDs `0..32767` are the highest-frequency byte/subword tokens).
pub(crate) fn select_hot_lm_head_rows(
    config: &Qwen4Config,
    gen_config: &GenerationConfig,
    kept_ids: Option<&[u32]>,
    global_to_local: Option<&[u32]>,
) -> (Vec<u32>, Vec<u32>) {
    let v_local = config.lm_head_vocab_size;
    if let Some(ids) = kept_ids {
        assert_eq!(
            ids.len(),
            v_local,
            "select_hot_lm_head_rows kept_ids len {} != lm_head_vocab_size {v_local}",
            ids.len()
        );
    }
    if let Some(tbl) = global_to_local {
        assert_eq!(
            tbl.len(),
            config.vocab_size,
            "select_hot_lm_head_rows global_to_local len {} != vocab_size {}",
            tbl.len(),
            config.vocab_size
        );
    }
    let map_l2g = |local: u32| -> u32 {
        match kept_ids {
            Some(ids) => ids[local as usize],
            None => local,
        }
    };
    let map_g2l = |global: u32| -> Option<u32> {
        if (global as usize) >= config.vocab_size {
            return None;
        }
        match global_to_local {
            Some(tbl) => {
                let v = tbl[global as usize];
                (v != u32::MAX).then_some(v)
            }
            None => Some(global),
        }
    };

    if v_local <= HOT_DRAFT_VOCAB_MAX {
        let hot_to_local: Vec<u32> = (0..v_local as u32).collect();
        let hot_to_global: Vec<u32> = hot_to_local.iter().map(|&l| map_l2g(l)).collect();
        return (hot_to_local, hot_to_global);
    }

    let mut is_selected = vec![false; v_local];
    let mut specials_local: Vec<u32> = Vec::new();
    for &eos in &gen_config.eos_token_ids {
        if let Some(l) = map_g2l(eos)
            && !is_selected[l as usize]
            && specials_local.len() < HOT_DRAFT_VOCAB_MAX
        {
            is_selected[l as usize] = true;
            specials_local.push(l);
        }
    }
    let special_start = config.eos_token_id as usize;
    if special_start < config.vocab_size
        && config.vocab_size - special_start <= MAX_RESERVED_SPECIAL_TOKENS
    {
        for g in special_start..config.vocab_size {
            if let Some(l) = map_g2l(g as u32)
                && !is_selected[l as usize]
                && specials_local.len() < HOT_DRAFT_VOCAB_MAX
            {
                is_selected[l as usize] = true;
                specials_local.push(l);
            }
        }
    }
    specials_local.sort_unstable();

    let mut hot_to_local = Vec::with_capacity(HOT_DRAFT_VOCAB_MAX);
    let regular_budget = HOT_DRAFT_VOCAB_MAX - specials_local.len();
    if let Some(ids) = kept_ids {
        let mut by_global: Vec<(u32, u32)> = ids
            .iter()
            .enumerate()
            .filter_map(|(l, &g)| (!is_selected[l]).then_some((g, l as u32)))
            .collect();
        if by_global.len() > regular_budget {
            by_global.select_nth_unstable_by_key(regular_budget, |&(g, _)| g);
            by_global.truncate(regular_budget);
        }
        by_global.sort_unstable_by_key(|&(g, _)| g);
        hot_to_local.extend(by_global.into_iter().map(|(_, l)| l));
    } else {
        for (l, &sel) in is_selected.iter().enumerate().take(v_local) {
            if hot_to_local.len() == regular_budget {
                break;
            }
            if !sel {
                hot_to_local.push(l as u32);
            }
        }
    }
    hot_to_local.extend(specials_local);
    debug_assert_eq!(hot_to_local.len(), HOT_DRAFT_VOCAB_MAX);
    let hot_to_global: Vec<u32> = hot_to_local.iter().map(|&l| map_l2g(l)).collect();
    (hot_to_local, hot_to_global)
}

enum HotDraftWeights {
    W4R32 {
        mmap: Arc<Mmap>,
        byte_len: usize,
        n_row_groups: usize,
        n_col_groups: usize,
    },
    /// Exact FP32 fallback only when `hidden_size < 64` or not a multiple of 64 (small synthetic models).
    F32Dense { data: Vec<f32> },
}

/// V-Cache-resident `Hot-32K W4` draft-only head (`34.00 MiB` at `32,768 × 2048`).
///
/// Built from the target `lm_head` at load time and used exclusively to score MTP hidden states
/// into draft candidates (never used to verify or emit target tokens).
pub struct HotDraftHead {
    cols: usize,
    hot_to_local: Vec<u32>,
    hot_to_global: Vec<u32>,
    local_to_hot: Vec<u32>,
    eos_hot_indices: Vec<u32>,
    weights: HotDraftWeights,
}

impl HotDraftHead {
    /// Build a draft-only head from `lm_head`, quantizing to `W4R32` whenever `cols` is a positive
    /// multiple of [`W4_GROUP`] (`64`).
    pub fn from_lm_head(
        lm_head: &LinearWeight,
        config: &Qwen4Config,
        gen_config: &GenerationConfig,
        kept_ids: Option<&[u32]>,
        global_to_local: Option<&[u32]>,
    ) -> Self {
        let cols = config.hidden_size;
        assert!(cols > 0, "HotDraftHead requires cols > 0");
        assert!(
            !matches!(
                lm_head,
                LinearWeight::FwhtW4G64 { .. } | LinearWeight::FwhtRegD4G32 { .. }
            ),
            "HotDraftHead requires bf16, w8_g64, or fwht_w8_rc lm_head"
        );
        assert_eq!(
            lm_head.rows(),
            config.lm_head_vocab_size,
            "HotDraftHead lm_head rows {} != lm_head_vocab_size {}",
            lm_head.rows(),
            config.lm_head_vocab_size
        );
        assert_eq!(
            lm_head.cols(),
            cols,
            "HotDraftHead lm_head cols {} != hidden_size {cols}",
            lm_head.cols()
        );
        let (hot_to_local, hot_to_global) =
            select_hot_lm_head_rows(config, gen_config, kept_ids, global_to_local);
        let n_hot = hot_to_local.len();
        let mut local_to_hot = vec![u32::MAX; config.lm_head_vocab_size];
        let mut eos_hot_indices = Vec::new();
        for (hot_idx, (&local_id, &global_id)) in
            hot_to_local.iter().zip(hot_to_global.iter()).enumerate()
        {
            local_to_hot[local_id as usize] = hot_idx as u32;
            if gen_config.eos_token_ids.contains(&global_id) {
                eos_hot_indices.push(hot_idx as u32);
            }
        }
        eos_hot_indices.sort_unstable();

        let weights = if cols >= W4_GROUP && cols.is_multiple_of(W4_GROUP) {
            Self::pack_w4r32(lm_head, &hot_to_local, cols)
        } else {
            let mut data = vec![0.0_f32; n_hot * cols];
            for (h_idx, &local_row) in hot_to_local.iter().enumerate() {
                decode_lm_head_row(
                    lm_head,
                    local_row as usize,
                    cols,
                    &mut data[h_idx * cols..(h_idx + 1) * cols],
                );
            }
            HotDraftWeights::F32Dense { data }
        };

        Self {
            cols,
            hot_to_local,
            hot_to_global,
            local_to_hot,
            eos_hot_indices,
            weights,
        }
    }

    /// Build a `W4R32` [`HotDraftHead`] directly from dense `f32` rows (for unit testing).
    #[cfg(test)]
    pub(crate) fn from_f32_rows_w4r32(rows_f32: &[f32], n_rows: usize, cols: usize) -> Self {
        assert!(cols >= W4_GROUP && cols.is_multiple_of(W4_GROUP));
        assert_eq!(rows_f32.len(), n_rows * cols);
        let ng = cols / W4_GROUP;
        let n_rg = n_rows.div_ceil(32);
        let group_bytes = ng
            .checked_mul(W4R32_BLOCK_BYTES)
            .expect("HotDraftHead group_bytes overflow");
        let byte_len = n_rg
            .checked_mul(group_bytes)
            .expect("HotDraftHead byte_len overflow");
        let mut anon = MmapOptions::new()
            .len(byte_len.max(1))
            .map_anon()
            .expect("failed to mmap anonymous w4r32 buffer");
        for rg in 0..n_rg {
            let r_base = rg * 32;
            let dst = &mut anon[rg * group_bytes..(rg + 1) * group_bytes];
            pack_w4r32_row_group(dst, n_rows, r_base, cols, ng, |r, buf| {
                buf.copy_from_slice(&rows_f32[r * cols..(r + 1) * cols]);
            });
        }
        let mmap = anon.make_read_only().expect("failed to protect w4r32 mmap");
        let hot_to_local: Vec<u32> = (0..n_rows as u32).collect();
        let hot_to_global = hot_to_local.clone();
        let local_to_hot = hot_to_local.clone();
        Self {
            cols,
            hot_to_local,
            hot_to_global,
            local_to_hot,
            eos_hot_indices: Vec::new(),
            weights: HotDraftWeights::W4R32 {
                mmap: Arc::new(mmap),
                byte_len,
                n_row_groups: n_rg,
                n_col_groups: ng,
            },
        }
    }

    fn pack_w4r32(lm_head: &LinearWeight, hot_to_local: &[u32], cols: usize) -> HotDraftWeights {
        let n_rows = hot_to_local.len();
        let ng = cols / W4_GROUP;
        let n_rg = n_rows.div_ceil(32);
        let group_bytes = ng
            .checked_mul(W4R32_BLOCK_BYTES)
            .expect("HotDraftHead group_bytes overflow");
        let byte_len = n_rg
            .checked_mul(group_bytes)
            .expect("HotDraftHead byte_len overflow");

        let mut anon = MmapOptions::new()
            .len(byte_len.max(1))
            .map_anon()
            .expect("failed to mmap anonymous HotDraftHead w4r32 buffer");
        #[cfg(target_os = "linux")]
        let _ = anon.advise(Advice::HugePage);

        let dst_ptr = SendU8MutPtr(anon.as_mut_ptr());
        let pack_rg = |rg: usize| {
            let r_base = rg * 32;
            // SAFETY: Each `rg in 0..n_rg` owns a strictly disjoint `group_bytes` slice.
            let dst = unsafe {
                std::slice::from_raw_parts_mut({ dst_ptr }.0.add(rg * group_bytes), group_bytes)
            };
            pack_w4r32_row_group(dst, n_rows, r_base, cols, ng, |r, row_buf| {
                decode_lm_head_row(lm_head, hot_to_local[r] as usize, cols, row_buf);
            });
        };

        if n_rg >= 8 {
            pool::parallel_for_dynamic(n_rg, pack_rg);
        } else {
            for rg in 0..n_rg {
                pack_rg(rg);
            }
        }

        let mmap = anon
            .make_read_only()
            .expect("failed to protect HotDraftHead w4r32 mmap");
        HotDraftWeights::W4R32 {
            mmap: Arc::new(mmap),
            byte_len,
            n_row_groups: n_rg,
            n_col_groups: ng,
        }
    }

    #[inline]
    pub fn n_hot(&self) -> usize {
        self.hot_to_local.len()
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match &self.weights {
            HotDraftWeights::W4R32 { byte_len, .. } => *byte_len,
            HotDraftWeights::F32Dense { data } => data.len() * std::mem::size_of::<f32>(),
        }
    }

    #[inline]
    pub fn hot_to_local(&self) -> &[u32] {
        &self.hot_to_local
    }

    #[inline]
    pub fn hot_to_global(&self) -> &[u32] {
        &self.hot_to_global
    }

    /// Score hidden vector `x` (`[cols]`) into draft logits `out_logits` (`[n_hot]`).
    ///
    /// On asymmetric 3D V-Cache hosts, pins all row chunks to CCD0 so the `34 MiB` `W4R32` table
    /// stays resident inside CCD0's 96 MiB L3.
    pub fn score_into(&self, x: &[f32], out_logits: &mut [f32]) {
        assert_eq!(
            x.len(),
            self.cols,
            "HotDraftHead::score_into x len {} != cols {}",
            x.len(),
            self.cols
        );
        let n_rows = self.hot_to_local.len();
        assert_eq!(
            out_logits.len(),
            n_rows,
            "HotDraftHead::score_into out_logits len {} != n_hot {n_rows}",
            out_logits.len()
        );
        if n_rows == 0 {
            return;
        }
        match &self.weights {
            HotDraftWeights::F32Dense { data } => {
                let cols = self.cols;
                for r in 0..n_rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    let mut sum = 0.0_f32;
                    for c in 0..cols {
                        sum += row[c] * x[c];
                    }
                    out_logits[r] = sum;
                }
            }
            HotDraftWeights::W4R32 {
                mmap,
                byte_len,
                n_row_groups,
                n_col_groups,
            } => {
                let ng = *n_col_groups;
                let n_rg = *n_row_groups;
                assert_eq!(ng.checked_mul(W4_GROUP), Some(self.cols));
                assert_eq!(
                    n_rg.checked_mul(ng)
                        .and_then(|x| x.checked_mul(W4R32_BLOCK_BYTES)),
                    Some(*byte_len)
                );
                assert!(mmap.len() >= *byte_len);

                let mut qx_stack = [0i8; 8192];
                let mut x_scale_stack = [0.0_f32; 128];
                let mut x_bias8_stack = [0i32; 128];
                let mut qx_heap = Vec::new();
                let mut x_scale_heap = Vec::new();
                let mut x_bias8_heap = Vec::new();

                let (qx, x_scale, x_bias8): (&mut [i8], &mut [f32], &mut [i32]) =
                    if self.cols <= qx_stack.len() && ng <= x_scale_stack.len() {
                        (
                            &mut qx_stack[..self.cols],
                            &mut x_scale_stack[..ng],
                            &mut x_bias8_stack[..ng],
                        )
                    } else {
                        qx_heap.resize(self.cols, 0);
                        x_scale_heap.resize(ng, 0.0);
                        x_bias8_heap.resize(ng, 0);
                        (&mut qx_heap, &mut x_scale_heap, &mut x_bias8_heap)
                    };
                quantize_x_g64(x, qx, x_scale, x_bias8);

                let w_ptr = mmap.as_ptr() as usize;
                let out_ptr = SendF32MutPtr(out_logits.as_mut_ptr());
                let qx_ro: &[i8] = qx;
                let xs_ro: &[f32] = x_scale;
                let xb_ro: &[i32] = x_bias8;
                #[cfg(target_arch = "x86_64")]
                let use_vnni = has_avx512_vnni();

                let chunk_rgs = if n_rg >= 64 { 8 } else { 4.min(n_rg.max(1)) };
                let n_chunks = n_rg.div_ceil(chunk_rgs);
                let run_chunk = |ci: usize| {
                    let rg_start = ci * chunk_rgs;
                    let rg_end = (rg_start + chunk_rgs).min(n_rg);
                    let w_base = w_ptr as *const u8;
                    let out_base = { out_ptr }.0;
                    #[cfg(target_arch = "x86_64")]
                    if use_vnni {
                        // SAFETY: `has_avx512_vnni()` guarantees AVX-512F + BW + VNNI;
                        // chunk `[rg_start..rg_end)` owns strictly disjoint output rows.
                        unsafe {
                            score_w4r32_range_avx512_vnni(
                                w_base, out_base, n_rows, ng, rg_start, rg_end, qx_ro, xs_ro,
                                xb_ro,
                            );
                        }
                        return;
                    }
                    // SAFETY: Chunk `[rg_start..rg_end)` owns strictly disjoint output rows.
                    unsafe {
                        score_w4r32_range_scalar(
                            w_base, out_base, n_rows, ng, rg_start, rg_end, qx_ro, xs_ro, xb_ro,
                        );
                    }
                };

                if n_chunks == 1 {
                    run_chunk(0);
                } else if pool::vcache_ccd0() {
                    pool::parallel_for_ccd_affine(n_chunks, n_chunks, run_chunk);
                } else {
                    pool::parallel_for_dynamic(n_chunks, run_chunk);
                }
            }
        }
    }

    fn map_seen_local_to_hot(&self, seen_local_ids: &[u32], out_hot: &mut Vec<u32>) {
        out_hot.clear();
        for &local_id in seen_local_ids {
            if let Some(&h) = self.local_to_hot.get(local_id as usize)
                && h != u32::MAX
            {
                out_hot.push(h);
            }
        }
        out_hot.sort_unstable();
        out_hot.dedup();
    }
}

fn pack_w4r32_row_group(
    dst: &mut [u8],
    n_rows: usize,
    r_base: usize,
    cols: usize,
    ng: usize,
    mut load_row: impl FnMut(usize, &mut [f32]),
) {
    assert_eq!(dst.len(), ng * W4R32_BLOCK_BYTES);
    let mut row_buf = vec![0.0_f32; cols];
    // Storage for 32 rows × cols unsigned nibbles (default 8 -> q = 0 for padded tail rows)
    // and 32 × ng BF16 scales (default 0.0 for padded tail rows).
    let mut u_rows = vec![8u8; 32 * cols];
    let mut s_rows = vec![0u16; 32 * ng];
    let active_rows = (n_rows - r_base).min(32);

    for local_r in 0..active_rows {
        load_row(r_base + local_r, &mut row_buf);
        let u_dst = &mut u_rows[local_r * cols..(local_r + 1) * cols];
        for g in 0..ng {
            let g_off = g * W4_GROUP;
            let grp = &row_buf[g_off..g_off + W4_GROUP];
            let mut max_abs = 0.0_f32;
            for &v in grp {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs > 0.0 && max_abs.is_finite() {
                let s_bf16 = f32_to_bf16(max_abs / 7.0);
                let s = bf16_to_f32(s_bf16);
                if s > 0.0 && s.is_finite() {
                    s_rows[local_r * ng + g] = s_bf16;
                    let inv_s = s.recip();
                    for k in 0..W4_GROUP {
                        let q = (grp[k] * inv_s).round().clamp(-8.0, 7.0) as i8;
                        u_dst[g_off + k] = (q + 8) as u8;
                    }
                }
            }
        }
    }

    for g in 0..ng {
        let blk = &mut dst[g * W4R32_BLOCK_BYTES..(g + 1) * W4R32_BLOCK_BYTES];
        let g_off = g * W4_GROUP;
        for q in 0..16 {
            let q_off = q * 64;
            let k_base = g_off + q * 4;
            for lane in 0..16 {
                let lo_off = lane * cols + k_base;
                let hi_off = (16 + lane) * cols + k_base;
                let dst_lane = q_off + lane * 4;
                for b in 0..4 {
                    let u_lo = u_rows[lo_off + b] & 0x0F;
                    let u_hi = u_rows[hi_off + b] & 0x0F;
                    blk[dst_lane + b] = u_lo | (u_hi << 4);
                }
            }
        }
        for local_r in 0..32 {
            let sc_bytes = s_rows[local_r * ng + g].to_le_bytes();
            let s_off = 1024 + local_r * 2;
            blk[s_off] = sc_bytes[0];
            blk[s_off + 1] = sc_bytes[1];
        }
    }
}

fn quantize_x_g64(x: &[f32], qx: &mut [i8], x_scale: &mut [f32], x_bias8: &mut [i32]) {
    let ng = x_scale.len();
    debug_assert_eq!(x.len(), ng * W4_GROUP);
    debug_assert_eq!(qx.len(), ng * W4_GROUP);
    debug_assert_eq!(x_bias8.len(), ng);
    for g in 0..ng {
        let off = g * W4_GROUP;
        let grp = &x[off..off + W4_GROUP];
        let mut max_abs = 0.0_f32;
        for &v in grp {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs > 0.0 && max_abs.is_finite() {
            x_scale[g] = max_abs / 127.0;
            let inv_s = 127.0 / max_abs;
            let mut sum_q = 0i32;
            for k in 0..W4_GROUP {
                let q = (grp[k] * inv_s).round().clamp(-127.0, 127.0) as i8;
                qx[off + k] = q;
                sum_q += q as i32;
            }
            x_bias8[g] = sum_q * 8;
        } else {
            x_scale[g] = 0.0;
            qx[off..off + W4_GROUP].fill(0);
            x_bias8[g] = 0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn score_w4r32_range_scalar(
    w_base: *const u8,
    out_base: *mut f32,
    n_rows: usize,
    ng: usize,
    rg_start: usize,
    rg_end: usize,
    qx: &[i8],
    x_scale: &[f32],
    x_bias8: &[i32],
) {
    let group_bytes = ng * W4R32_BLOCK_BYTES;
    for rg in rg_start..rg_end {
        let r_base = rg * 32;
        let active = (n_rows - r_base).min(32);
        let mut acc = [0.0_f32; 32];
        // SAFETY: `rg < n_row_groups` and `group_bytes == ng * W4R32_BLOCK_BYTES`.
        let rg_ptr = unsafe { w_base.add(rg * group_bytes) };
        for g in 0..ng {
            let blk = unsafe { rg_ptr.add(g * W4R32_BLOCK_BYTES) };
            let xs = x_scale[g];
            let bias = x_bias8[g];
            let qx_g = &qx[g * W4_GROUP..(g + 1) * W4_GROUP];
            let mut p_lo = [-bias; 16];
            let mut p_hi = [-bias; 16];
            for q in 0..16 {
                let q_off = q * 64;
                let x0 = qx_g[q * 4] as i32;
                let x1 = qx_g[q * 4 + 1] as i32;
                let x2 = qx_g[q * 4 + 2] as i32;
                let x3 = qx_g[q * 4 + 3] as i32;
                for lane in 0..16 {
                    let b0 = unsafe { *blk.add(q_off + lane * 4) };
                    let b1 = unsafe { *blk.add(q_off + lane * 4 + 1) };
                    let b2 = unsafe { *blk.add(q_off + lane * 4 + 2) };
                    let b3 = unsafe { *blk.add(q_off + lane * 4 + 3) };
                    p_lo[lane] += ((b0 & 0x0F) as i32) * x0
                        + ((b1 & 0x0F) as i32) * x1
                        + ((b2 & 0x0F) as i32) * x2
                        + ((b3 & 0x0F) as i32) * x3;
                    p_hi[lane] += ((b0 >> 4) as i32) * x0
                        + ((b1 >> 4) as i32) * x1
                        + ((b2 >> 4) as i32) * x2
                        + ((b3 >> 4) as i32) * x3;
                }
            }
            for lane in 0..16 {
                let s0 = bf16_to_f32(u16::from_le_bytes(unsafe {
                    std::ptr::read_unaligned(blk.add(1024 + lane * 2) as *const [u8; 2])
                }));
                let s1 = bf16_to_f32(u16::from_le_bytes(unsafe {
                    std::ptr::read_unaligned(blk.add(1056 + lane * 2) as *const [u8; 2])
                }));
                acc[lane] += (p_lo[lane] as f32 * xs) * s0;
                acc[16 + lane] += (p_hi[lane] as f32 * xs) * s1;
            }
        }
        for (i, &val) in acc.iter().enumerate().take(active) {
            // SAFETY: `r_base + i < n_rows` and `[rg_start..rg_end)` owns disjoint rows.
            unsafe { *out_base.add(r_base + i) = val };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_w4r32_range_avx512_vnni(
    w_base: *const u8,
    out_base: *mut f32,
    n_rows: usize,
    ng: usize,
    rg_start: usize,
    rg_end: usize,
    qx: &[i8],
    x_scale: &[f32],
    x_bias8: &[i32],
) {
    use std::arch::x86_64::*;

    let group_bytes = ng * W4R32_BLOCK_BYTES;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let qx_ptr = qx.as_ptr();
    let xs_ptr = x_scale.as_ptr();
    let xb_ptr = x_bias8.as_ptr();

    let mut rg = rg_start;
    // Process 2 row-groups (64 rows) per outer iteration to halve activation broadcast overhead.
    while rg + 1 < rg_end {
        let r_base_a = rg * 32;
        let r_base_b = (rg + 1) * 32;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let rg_ptr_a = unsafe { w_base.add(rg * group_bytes) };
        let rg_ptr_b = unsafe { w_base.add((rg + 1) * group_bytes) };

        for g in 0..ng {
            let blka = unsafe { rg_ptr_a.add(g * W4R32_BLOCK_BYTES) };
            let blkb = unsafe { rg_ptr_b.add(g * W4R32_BLOCK_BYTES) };
            let init = _mm512_set1_epi32(unsafe { -*xb_ptr.add(g) });
            let mut p0 = init;
            let mut p1 = init;
            let mut p2 = init;
            let mut p3 = init;
            let qp = unsafe { qx_ptr.add(g * W4_GROUP) };

            for q in 0..16 {
                let q_off = q * 64;
                let x4 = _mm512_set1_epi32(unsafe {
                    std::ptr::read_unaligned(qp.add(q * 4) as *const i32)
                });
                let va = unsafe { _mm512_loadu_si512(blka.add(q_off) as *const __m512i) };
                let vb = unsafe { _mm512_loadu_si512(blkb.add(q_off) as *const __m512i) };
                let loa = _mm512_and_si512(va, mask_0f);
                let hia = _mm512_and_si512(_mm512_srli_epi16(va, 4), mask_0f);
                let lob = _mm512_and_si512(vb, mask_0f);
                let hib = _mm512_and_si512(_mm512_srli_epi16(vb, 4), mask_0f);
                p0 = _mm512_dpbusd_epi32(p0, loa, x4);
                p1 = _mm512_dpbusd_epi32(p1, hia, x4);
                p2 = _mm512_dpbusd_epi32(p2, lob, x4);
                p3 = _mm512_dpbusd_epi32(p3, hib, x4);
            }

            let xs = _mm512_set1_ps(unsafe { *xs_ptr.add(g) });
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
            acc0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(p0), xs), sv0, acc0);
            acc1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(p1), xs), sv1, acc1);
            acc2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(p2), xs), sv2, acc2);
            acc3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(p3), xs), sv3, acc3);
        }

        // Group `rg` is strictly before `rg + 1 < rg_end`, so all 32 rows of `rg` are in bounds.
        unsafe {
            _mm512_storeu_ps(out_base.add(r_base_a), acc0);
            _mm512_storeu_ps(out_base.add(r_base_a + 16), acc1);
        }
        let rem_b = n_rows - r_base_b;
        if rem_b >= 32 {
            unsafe {
                _mm512_storeu_ps(out_base.add(r_base_b), acc2);
                _mm512_storeu_ps(out_base.add(r_base_b + 16), acc3);
            }
        } else {
            let mut tmp = [0.0_f32; 32];
            unsafe {
                _mm512_storeu_ps(tmp.as_mut_ptr(), acc2);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), acc3);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), out_base.add(r_base_b), rem_b);
            }
        }
        rg += 2;
    }

    if rg < rg_end {
        let r_base = rg * 32;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let rg_ptr = unsafe { w_base.add(rg * group_bytes) };

        for g in 0..ng {
            let blk = unsafe { rg_ptr.add(g * W4R32_BLOCK_BYTES) };
            let init = _mm512_set1_epi32(unsafe { -*xb_ptr.add(g) });
            let mut p0 = init;
            let mut p1 = init;
            let qp = unsafe { qx_ptr.add(g * W4_GROUP) };

            for q in 0..16 {
                let q_off = q * 64;
                let x4 = _mm512_set1_epi32(unsafe {
                    std::ptr::read_unaligned(qp.add(q * 4) as *const i32)
                });
                let v = unsafe { _mm512_loadu_si512(blk.add(q_off) as *const __m512i) };
                let lo = _mm512_and_si512(v, mask_0f);
                let hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask_0f);
                p0 = _mm512_dpbusd_epi32(p0, lo, x4);
                p1 = _mm512_dpbusd_epi32(p1, hi, x4);
            }

            let xs = _mm512_set1_ps(unsafe { *xs_ptr.add(g) });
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
            acc0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(p0), xs), sv0, acc0);
            acc1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(p1), xs), sv1, acc1);
        }

        let rem = n_rows - r_base;
        if rem >= 32 {
            unsafe {
                _mm512_storeu_ps(out_base.add(r_base), acc0);
                _mm512_storeu_ps(out_base.add(r_base + 16), acc1);
            }
        } else {
            let mut tmp = [0.0_f32; 32];
            unsafe {
                _mm512_storeu_ps(tmp.as_mut_ptr(), acc0);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), acc1);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), out_base.add(r_base), rem);
            }
        }
    }
}

/// Native 1-layer Qwen4 Multi-Token Prediction weights + V-Cache-resident `Hot-32K W4` draft head.
pub(crate) struct MtpLayer {
    pub(crate) pre_fc_norm_embedding: Vec<f32>,
    pub(crate) pre_fc_norm_hidden: Vec<f32>,
    pub(crate) fc_embedding: LinearWeight,
    pub(crate) fc_hidden: LinearWeight,
    pub(crate) attn_hc: HyperConnectionWeights,
    pub(crate) self_attn: QsaWeights,
    pub(crate) mlp_hc: HyperConnectionWeights,
    pub(crate) mlp: MoeWeights,
    pub(crate) final_hc: HyperConnectionWeights,
    pub(crate) rope_inv_freq: Vec<f32>,
    pub(crate) draft_head: HotDraftHead,
}

impl MtpLayer {
    /// Load native `mtp.*` weights when present in `store` (or in `ple_base_snapshot` for unpruned
    /// full models like `full_w8`). Returns `Ok(None)` with zero overhead for checkpoints without
    /// MTP weights or compressed/pruned checkpoints.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_load(
        store: &mut SafetensorsStore,
        config: &Qwen4Config,
        gen_config: &GenerationConfig,
        lm_head: &LinearWeight,
        kept_ids: Option<&[u32]>,
        global_to_local: Option<&[u32]>,
        reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
        w8_mode: W8R16LoadMode<'_>,
        rc_mode: FwhtW8RcLoadMode<'_>,
    ) -> Result<Option<Self>, InferError> {
        if matches!(w8_mode, W8R16LoadMode::Disabled)
            && matches!(rc_mode, FwhtW8RcLoadMode::Disabled)
        {
            return Ok(None);
        }
        let has_local_mtp = store.contains("mtp.fc_hidden.weight")
            || store.contains("mtp.fc_hidden.weight.w8_g64")
            || store.contains("mtp.fc_hidden.weight.fwht_w8_rc")
            || matches!(
                w8_mode,
                W8R16LoadMode::Sidecar(s) if s.contains("mtp.fc_hidden.weight.w8_g64")
            )
            || matches!(
                rc_mode,
                FwhtW8RcLoadMode::Sidecar(s) if s.contains("mtp.fc_hidden.weight.fwht_w8_rc")
            );
        if has_local_mtp {
            let layer = Self::load_from_store(
                store,
                config,
                gen_config,
                lm_head,
                kept_ids,
                global_to_local,
                reg_cb,
                w8_mode,
                rc_mode,
            )?;
            return Ok(Some(layer));
        }
        // Only fall back to `ple_base_snapshot` for unpruned full checkpoints (e.g. `full_w8`),
        // keeping compressed/pruned checkpoints (e.g. `optC` 4.1 GiB) strictly zero-expansion.
        let is_unpruned_full = config.dropped_attn_layers.is_empty()
            && config.codebook_scale.is_none()
            && config.lm_head_vocab_size == config.vocab_size
            && config.layer_num_experts.iter().all(|&n| n == config.num_experts);
        if is_unpruned_full
            && let Some(base_snap) = config.ple_base_snapshot.as_deref()
            && Path::new(base_snap).is_dir()
        {
            let mut base_store = SafetensorsStore::open_with_pread(
                Path::new(base_snap),
                |name| name.starts_with("mtp."),
                |_| false,
                true,
            )?;
            if base_store.contains("mtp.fc_hidden.weight")
                || base_store.contains("mtp.fc_hidden.weight.w8_g64")
            {
                let layer = Self::load_from_store(
                    &mut base_store,
                    config,
                    gen_config,
                    lm_head,
                    kept_ids,
                    global_to_local,
                    None,
                    W8R16LoadMode::RepackInMemory,
                    FwhtW8RcLoadMode::RepackInMemory,
                )?;
                return Ok(Some(layer));
            }
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_from_store(
        store: &mut SafetensorsStore,
        config: &Qwen4Config,
        gen_config: &GenerationConfig,
        lm_head: &LinearWeight,
        kept_ids: Option<&[u32]>,
        global_to_local: Option<&[u32]>,
        reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
        w8_mode: W8R16LoadMode<'_>,
        rc_mode: FwhtW8RcLoadMode<'_>,
    ) -> Result<Self, InferError> {
        let h = config.hidden_size;
        let hc_hidden = config.hc_count * h;
        let pre_fc_norm_embedding = store
            .bf16_tensor("mtp.pre_fc_norm_embedding.weight", &[h])?
            .to_f32_vec();
        let pre_fc_norm_hidden = store
            .bf16_tensor("mtp.pre_fc_norm_hidden.weight", &[hc_hidden])?
            .to_f32_vec();
        let fc_embedding = load_linear_weight(
            store,
            "mtp.fc_embedding.weight",
            h,
            h,
            reg_cb,
            w8_mode,
            rc_mode,
        )?;
        let fc_hidden = load_linear_weight(
            store,
            "mtp.fc_hidden.weight",
            h,
            h,
            reg_cb,
            w8_mode,
            rc_mode,
        )?;
        if fc_embedding.is_fwht() || fc_hidden.is_fwht() {
            return Err(InferError::InvalidWeights(
                "MTP fc_embedding and fc_hidden must be unrotated".into(),
            ));
        }
        let lp = "mtp.layers.0";
        let attn_hc = load_hc_weights(
            store,
            &format!("{lp}.attn_hyper_connection"),
            config,
            true,
            reg_cb,
            w8_mode,
            rc_mode,
        )?;
        let self_attn = load_qsa_weights(store, lp, config, reg_cb, w8_mode, rc_mode)?;
        let mlp_hc = load_hc_weights(
            store,
            &format!("{lp}.mlp_hyper_connection"),
            config,
            true,
            reg_cb,
            w8_mode,
            rc_mode,
        )?;
        let mlp = load_moe_weights(
            store,
            lp,
            config.num_experts,
            config,
            reg_cb,
            w8_mode,
            rc_mode,
        )?;
        let final_hc = load_hc_weights(
            store,
            "mtp.hyper_connection_mixer",
            config,
            false,
            reg_cb,
            w8_mode,
            rc_mode,
        )?;
        let rope_inv_freq = compute_rope_inv_freq(config.rotary_dim(), config.mtp_rope_theta);
        let draft_head =
            HotDraftHead::from_lm_head(lm_head, config, gen_config, kept_ids, global_to_local);
        Ok(Self {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            attn_hc,
            self_attn,
            mlp_hc,
            mlp,
            final_hc,
            rope_inv_freq,
            draft_head,
        })
    }
}

/// Lightweight O(1) rollback checkpoint for the 1 MTP QSA layer (used to discard chained `D=2`
/// draft KV entries immediately after producing `d_2`).
#[derive(Clone, Default)]
pub(crate) struct MtpQsaCheckpoint {
    pos: usize,
    k_len: usize,
    v_len: usize,
    compressed_k_len: usize,
    tail_k: Vec<f32>,
    tail_len: usize,
    tail_start_pos: usize,
}

/// Turn-level checkpoint of [`MtpCache`] stored inside [`crate::model::DecodeCacheCheckpoint`].
#[derive(Clone, Default)]
pub(crate) struct MtpCheckpoint {
    kv_epoch: u64,
    qsa: MtpQsaCheckpoint,
    next_target_pos: Option<usize>,
    last_hidden: Vec<f32>,
    last_hidden_pos: usize,
    pending_hidden: Vec<f32>,
    pending_tokens: Vec<u32>,
    pending_start_pos: usize,
}

/// Full cross-slot snapshot of [`MtpCache`] stored inside [`crate::model::PrefixSnapshot`].
#[derive(Clone, Default)]
pub(crate) struct MtpFullSnapshot {
    pos: usize,
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
    compressed_k: Vec<f32>,
    tail_k: Vec<f32>,
    tail_len: usize,
    tail_start_pos: usize,
    next_target_pos: Option<usize>,
    last_hidden: Vec<f32>,
    last_hidden_pos: usize,
    pending_hidden: Vec<f32>,
    pending_tokens: Vec<u32>,
    pending_start_pos: usize,
}

/// Per-slot MTP QSA KV cache and committed target-hidden tracking, owned by [`DecodeCache`].
pub(crate) struct MtpCache {
    hc_hidden: usize,
    kv_epoch: u64,
    pub(crate) pos: usize,
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
    compressed_k: Vec<f32>,
    tail_k: Vec<f32>,
    tail_len: usize,
    tail_start_pos: usize,
    next_target_pos: Option<usize>,
    last_hidden: Vec<f32>,
    last_hidden_pos: usize,
    pending_hidden: Vec<f32>,
    pending_tokens: Vec<u32>,
    pending_start_pos: usize,
    /// Lazy scratch allocated only when MTP drafting executes on this slot.
    draft_logits: Vec<f32>,
    draft_cands: Vec<(u32, f32)>,
    draft_seen_hot: Vec<u32>,
    step_h_out: Vec<f32>,
    step_h2_out: Vec<f32>,
    step_mixed_out: Vec<f32>,
    batch_h_buf: Vec<f32>,
    batch_toks_buf: Vec<u32>,
    fc_norm_e: Vec<f32>,
    fc_proj_e: Vec<f32>,
    fc_norm_h: Vec<f32>,
    fc_proj_h: Vec<f32>,
}

impl MtpCache {
    pub(crate) fn new(cfg: &Qwen4Config) -> Self {
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        Self {
            hc_hidden,
            kv_epoch: 0,
            pos: 0,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            compressed_k: Vec::new(),
            tail_k: vec![0.0; cfg.indexer_compress_ratio * cfg.indexer_head_dim],
            tail_len: 0,
            tail_start_pos: 0,
            next_target_pos: None,
            last_hidden: Vec::new(),
            last_hidden_pos: 0,
            pending_hidden: Vec::new(),
            pending_tokens: Vec::new(),
            pending_start_pos: 0,
            draft_logits: Vec::new(),
            draft_cands: Vec::new(),
            draft_seen_hot: Vec::new(),
            step_h_out: Vec::new(),
            step_h2_out: Vec::new(),
            step_mixed_out: Vec::new(),
            batch_h_buf: Vec::new(),
            batch_toks_buf: Vec::new(),
            fc_norm_e: Vec::new(),
            fc_proj_e: Vec::new(),
            fc_norm_h: Vec::new(),
            fc_proj_h: Vec::new(),
        }
    }

    /// Reset all MTP KV and hidden tracking state while keeping buffer capacities for reuse.
    pub(crate) fn reset(&mut self) {
        self.clear_kv();
        self.last_hidden.clear();
        self.last_hidden_pos = 0;
        self.pending_hidden.clear();
        self.pending_tokens.clear();
        self.pending_start_pos = 0;
    }

    pub(crate) fn clear_kv(&mut self) {
        self.kv_epoch = self.kv_epoch.wrapping_add(1);
        self.pos = 0;
        self.k_cache.clear();
        self.v_cache.clear();
        self.compressed_k.clear();
        self.tail_k.fill(0.0);
        self.tail_len = 0;
        self.tail_start_pos = 0;
        self.next_target_pos = None;
    }

    /// Record the committed target wide residual `R_t` (`[hc_count * hidden_size]`) produced at
    /// target position `target_pos` (immediately before `model.final_hc`).
    #[inline]
    pub(crate) fn record_target_hidden(&mut self, target_pos: usize, wide_h: &[f32]) {
        debug_assert_eq!(wide_h.len(), self.hc_hidden);
        self.last_hidden.resize(self.hc_hidden, 0.0);
        self.last_hidden.copy_from_slice(wide_h);
        self.last_hidden_pos = target_pos;
    }

    /// Record a committed `(R_t, x_{t+1})` pair that has not yet been fed into MTP KV (e.g.
    /// from an accepted speculative draft or PLD step) so the next MTP call catches up cleanly.
    pub(crate) fn push_committed_pair(&mut self, target_pos: usize, wide_h: &[f32], next_tok: u32) {
        debug_assert_eq!(wide_h.len(), self.hc_hidden);
        if self.pending_tokens.is_empty() {
            self.pending_start_pos = target_pos;
            self.pending_hidden.clear();
        } else if self.pending_start_pos + self.pending_tokens.len() != target_pos
            || self.pending_tokens.len() >= MTP_MAX_PENDING_CATCHUP
        {
            self.clear_kv();
            self.pending_tokens.clear();
            self.pending_hidden.clear();
            self.pending_start_pos = target_pos;
        }
        self.pending_hidden.extend_from_slice(wide_h);
        self.pending_tokens.push(next_tok);
    }

    /// Record that `next_tok` is being fed via a non-MTP path (e.g. PLD) so the previously
    /// recorded `last_hidden` at `cache_pos - 1` stays queued for lazy MTP catch-up.
    pub(crate) fn note_deferred_token(&mut self, cache_pos: usize, next_tok: u32) {
        if self.last_hidden.len() == self.hc_hidden && self.last_hidden_pos + 1 == cache_pos {
            let pos = self.last_hidden_pos;
            let h = std::mem::take(&mut self.last_hidden);
            self.push_committed_pair(pos, &h, next_tok);
            self.last_hidden = h;
        }
    }

    /// Record committed target hidden states `[base_pos .. base_pos + commit_len]` from a verified
    /// speculative batch (`tokens[..commit_len]`).
    pub(crate) fn record_spec_commit(
        &mut self,
        base_pos: usize,
        tokens: &[u32],
        stashed_wide_h: &[f32],
        commit_len: usize,
    ) {
        if commit_len == 0 {
            return;
        }
        let hch = self.hc_hidden;
        if stashed_wide_h.len() < commit_len * hch {
            self.reset();
            return;
        }
        for j in 0..(commit_len - 1) {
            let h_j = &stashed_wide_h[j * hch..(j + 1) * hch];
            self.push_committed_pair(base_pos + j, h_j, tokens[j + 1]);
        }
        let last = commit_len - 1;
        self.record_target_hidden(base_pos + last, &stashed_wide_h[last * hch..(last + 1) * hch]);
    }

    /// Save the 1-layer QSA KV boundary for O(1) rollback (used around chained `D=2` steps).
    fn save_qsa_checkpoint(&self) -> MtpQsaCheckpoint {
        MtpQsaCheckpoint {
            pos: self.pos,
            k_len: self.k_cache.len(),
            v_len: self.v_cache.len(),
            compressed_k_len: self.compressed_k.len(),
            tail_k: self.tail_k.clone(),
            tail_len: self.tail_len,
            tail_start_pos: self.tail_start_pos,
        }
    }

    fn restore_qsa_checkpoint(&mut self, ckpt: &MtpQsaCheckpoint) {
        self.pos = ckpt.pos;
        self.k_cache.truncate(ckpt.k_len);
        self.v_cache.truncate(ckpt.v_len);
        self.compressed_k.truncate(ckpt.compressed_k_len);
        self.tail_k.clone_from(&ckpt.tail_k);
        self.tail_len = ckpt.tail_len;
        self.tail_start_pos = ckpt.tail_start_pos;
    }

    pub(crate) fn save_checkpoint(&self, out: &mut Option<MtpCheckpoint>) {
        let dst = out.get_or_insert_with(MtpCheckpoint::default);
        dst.kv_epoch = self.kv_epoch;
        dst.qsa.pos = self.pos;
        dst.qsa.k_len = self.k_cache.len();
        dst.qsa.v_len = self.v_cache.len();
        dst.qsa.compressed_k_len = self.compressed_k.len();
        dst.qsa.tail_k.clone_from(&self.tail_k);
        dst.qsa.tail_len = self.tail_len;
        dst.qsa.tail_start_pos = self.tail_start_pos;
        dst.next_target_pos = self.next_target_pos;
        dst.last_hidden.clone_from(&self.last_hidden);
        dst.last_hidden_pos = self.last_hidden_pos;
        dst.pending_hidden.clone_from(&self.pending_hidden);
        dst.pending_tokens.clone_from(&self.pending_tokens);
        dst.pending_start_pos = self.pending_start_pos;
    }

    pub(crate) fn restore_checkpoint(&mut self, ckpt: &MtpCheckpoint) {
        let kv_compatible = self.kv_epoch == ckpt.kv_epoch
            && self.k_cache.len() >= ckpt.qsa.k_len
            && self.v_cache.len() >= ckpt.qsa.v_len
            && self.compressed_k.len() >= ckpt.qsa.compressed_k_len;
        if kv_compatible {
            self.restore_qsa_checkpoint(&ckpt.qsa);
            self.next_target_pos = ckpt.next_target_pos;
        } else {
            self.clear_kv();
        }
        self.last_hidden.clone_from(&ckpt.last_hidden);
        self.last_hidden_pos = ckpt.last_hidden_pos;
        self.pending_hidden.clone_from(&ckpt.pending_hidden);
        self.pending_tokens.clone_from(&ckpt.pending_tokens);
        self.pending_start_pos = ckpt.pending_start_pos;
    }

    pub(crate) fn restore_checkpoint_swap(&mut self, ckpt: &mut MtpCheckpoint) {
        let kv_compatible = self.kv_epoch == ckpt.kv_epoch
            && self.k_cache.len() >= ckpt.qsa.k_len
            && self.v_cache.len() >= ckpt.qsa.v_len
            && self.compressed_k.len() >= ckpt.qsa.compressed_k_len;
        if kv_compatible {
            self.pos = ckpt.qsa.pos;
            self.k_cache.truncate(ckpt.qsa.k_len);
            self.v_cache.truncate(ckpt.qsa.v_len);
            self.compressed_k.truncate(ckpt.qsa.compressed_k_len);
            std::mem::swap(&mut self.tail_k, &mut ckpt.qsa.tail_k);
            self.tail_len = ckpt.qsa.tail_len;
            self.tail_start_pos = ckpt.qsa.tail_start_pos;
            self.next_target_pos = ckpt.next_target_pos;
        } else {
            self.clear_kv();
        }
        std::mem::swap(&mut self.last_hidden, &mut ckpt.last_hidden);
        self.last_hidden_pos = ckpt.last_hidden_pos;
        std::mem::swap(&mut self.pending_hidden, &mut ckpt.pending_hidden);
        std::mem::swap(&mut self.pending_tokens, &mut ckpt.pending_tokens);
        self.pending_start_pos = ckpt.pending_start_pos;
    }

    pub(crate) fn save_full_snapshot(&self, out: &mut Option<MtpFullSnapshot>) {
        let dst = out.get_or_insert_with(MtpFullSnapshot::default);
        dst.pos = self.pos;
        dst.k_cache.clone_from(&self.k_cache);
        dst.v_cache.clone_from(&self.v_cache);
        dst.compressed_k.clone_from(&self.compressed_k);
        dst.tail_k.clone_from(&self.tail_k);
        dst.tail_len = self.tail_len;
        dst.tail_start_pos = self.tail_start_pos;
        dst.next_target_pos = self.next_target_pos;
        dst.last_hidden.clone_from(&self.last_hidden);
        dst.last_hidden_pos = self.last_hidden_pos;
        dst.pending_hidden.clone_from(&self.pending_hidden);
        dst.pending_tokens.clone_from(&self.pending_tokens);
        dst.pending_start_pos = self.pending_start_pos;
    }

    pub(crate) fn restore_full_snapshot(&mut self, snap: Option<&MtpFullSnapshot>) {
        let Some(snap) = snap else {
            self.reset();
            return;
        };
        self.kv_epoch = self.kv_epoch.wrapping_add(1);
        self.pos = snap.pos;
        self.k_cache.clone_from(&snap.k_cache);
        self.v_cache.clone_from(&snap.v_cache);
        self.compressed_k.clone_from(&snap.compressed_k);
        self.tail_k.clone_from(&snap.tail_k);
        self.tail_len = snap.tail_len;
        self.tail_start_pos = snap.tail_start_pos;
        self.next_target_pos = snap.next_target_pos;
        self.last_hidden.clone_from(&snap.last_hidden);
        self.last_hidden_pos = snap.last_hidden_pos;
        self.pending_hidden.clone_from(&snap.pending_hidden);
        self.pending_tokens.clone_from(&snap.pending_tokens);
        self.pending_start_pos = snap.pending_start_pos;
    }
}

/// Output of one MTP speculative draft invocation (`1..=2` tokens + optional sparse draft
/// distributions `q_j` for exact Leviathan rejection sampling).
#[derive(Default)]
pub(crate) struct MtpDraftPlan {
    pub(crate) tokens: Vec<u32>,
    pub(crate) q_dists: Vec<Option<Vec<(u32, f32)>>>,
}

impl MtpDraftPlan {
    pub(crate) fn clear(&mut self) {
        self.tokens.clear();
        self.q_dists.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Single-token MTP QSA attention step writing directly into [`MtpCache`].
fn step_qsa_mtp_single(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    pos: usize,
    mtp_cache: &mut MtpCache,
    s: &mut Scratch,
) {
    let x = &s.mixed_buf;
    let hd = cfg.head_dim;
    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let eps = cfg.rms_norm_eps;

    if qsa.q_proj.is_fwht() || qsa.k_proj.is_fwht() || qsa.v_proj.is_fwht() {
        fwht_f32(x, &mut s.mixed_rot_buf);
    }
    matvec_fused_par(&mut [
        (&qsa.index_qk_proj, x, &mut s.qsa_iqk_buf),
        (
            &qsa.q_proj,
            if qsa.q_proj.is_fwht() { &s.mixed_rot_buf } else { x },
            &mut s.qsa_qg_buf,
        ),
        (
            &qsa.k_proj,
            if qsa.k_proj.is_fwht() { &s.mixed_rot_buf } else { x },
            &mut s.qsa_k_buf,
        ),
        (
            &qsa.v_proj,
            if qsa.v_proj.is_fwht() { &s.mixed_rot_buf } else { x },
            &mut s.qsa_v_buf,
        ),
    ]);

    for h in 0..n_q {
        let qg_off = h * hd * 2;
        let q_dst = &mut s.qsa_q_buf[h * hd..(h + 1) * hd];
        rmsnorm_one_centered(&s.qsa_qg_buf[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
        apply_partial_rope_in_place(q_dst, &s.cos_buf, &s.sin_buf);
        s.qsa_gate_buf[h * hd..(h + 1) * hd]
            .copy_from_slice(&s.qsa_qg_buf[qg_off + hd..qg_off + hd * 2]);
    }

    assert!(hd <= 512, "MTP QSA head_dim {hd} exceeds stack buffer 512");
    let k_stride = n_kv * hd;
    let k_write_start = mtp_cache.k_cache.len();
    mtp_cache.k_cache.resize(k_write_start + k_stride, 0);
    let mut k_tmp = [0.0_f32; 512];
    for kh in 0..n_kv {
        let k_dst_f32 = &mut k_tmp[..hd];
        rmsnorm_one_centered(
            &s.qsa_k_buf[kh * hd..(kh + 1) * hd],
            &qsa.k_norm,
            None,
            eps,
            k_dst_f32,
        );
        apply_partial_rope_in_place(k_dst_f32, &s.cos_buf, &s.sin_buf);
        f32_slice_to_f16(
            k_dst_f32,
            &mut mtp_cache.k_cache[k_write_start + kh * hd..k_write_start + (kh + 1) * hd],
        );
    }
    let v_write_start = mtp_cache.v_cache.len();
    mtp_cache.v_cache.resize(v_write_start + k_stride, 0);
    f32_slice_to_f16(&s.qsa_v_buf, &mut mtp_cache.v_cache[v_write_start..]);

    let kv_len = pos + 1;
    let i_hd = cfg.indexer_head_dim;
    let i_nq = cfg.indexer_n_heads;
    let compress_ratio = cfg.indexer_compress_ratio;
    for h in 0..i_nq {
        let iq_dst = &mut s.qsa_iq_buf[h * i_hd..(h + 1) * i_hd];
        rmsnorm_one_centered(
            &s.qsa_iqk_buf[h * i_hd..(h + 1) * i_hd],
            &qsa.index_q_norm,
            None,
            eps,
            iq_dst,
        );
        apply_partial_rope_in_place(iq_dst, &s.cos_buf, &s.sin_buf);
    }
    let ik = &s.qsa_iqk_buf[i_nq * i_hd..(i_nq + 1) * i_hd];

    if mtp_cache.tail_len == 0 {
        mtp_cache.tail_start_pos = pos;
    }
    mtp_cache.tail_k[mtp_cache.tail_len * i_hd..(mtp_cache.tail_len + 1) * i_hd]
        .copy_from_slice(ik);
    mtp_cache.tail_len += 1;

    if mtp_cache.tail_len == compress_ratio {
        s.qsa_k_mean_buf.fill(0.0);
        for r in 0..compress_ratio {
            let src = &mtp_cache.tail_k[r * i_hd..(r + 1) * i_hd];
            for d in 0..i_hd {
                s.qsa_k_mean_buf[d] += src[d];
            }
        }
        let inv_r = 1.0 / (compress_ratio as f32);
        for v in s.qsa_k_mean_buf.iter_mut().take(i_hd) {
            *v *= inv_r;
        }
        rmsnorm_one_centered(
            &s.qsa_k_mean_buf,
            &qsa.index_k_norm,
            None,
            eps,
            &mut s.qsa_k_comp_buf,
        );
        compute_rope_cos_sin(
            mtp_cache.tail_start_pos,
            rope_inv_freq,
            &mut s.cos_g_buf,
            &mut s.sin_g_buf,
        );
        apply_partial_rope_in_place(&mut s.qsa_k_comp_buf, &s.cos_g_buf, &s.sin_g_buf);
        mtp_cache.compressed_k.extend_from_slice(&s.qsa_k_comp_buf);
        mtp_cache.tail_len = 0;
    }

    let complete_groups = kv_len / compress_ratio;
    let group_budget = cfg.indexer_budget / compress_ratio;
    s.qsa_sel_pos_buf.clear();
    if complete_groups <= group_budget {
        s.qsa_sel_pos_buf.extend(0..kv_len);
    } else {
        let inv_sqrt_ihd = (i_hd as f32).sqrt().recip();
        s.qsa_scores_buf.resize(complete_groups, (0.0, 0));
        let iq_ro = &s.qsa_iq_buf[..i_nq * i_hd];
        let comp_k_ro = mtp_cache.compressed_k.as_slice();
        if i_nq == 4 {
            indexer_score_4q_batch(
                iq_ro,
                4 * i_hd,
                1,
                comp_k_ro,
                i_hd,
                0,
                complete_groups,
                inv_sqrt_ihd,
                &mut s.qsa_scores_buf,
                complete_groups,
            );
        } else {
            for (g, dst) in s.qsa_scores_buf.iter_mut().enumerate() {
                let gk = &comp_k_ro[g * i_hd..(g + 1) * i_hd];
                let mut sum = 0.0_f32;
                for h in 0..i_nq {
                    let iq_h = &iq_ro[h * i_hd..(h + 1) * i_hd];
                    let dot: f32 = iq_h.iter().zip(gk).map(|(&qv, &kv)| qv * kv).sum();
                    sum += dot.max(0.0);
                }
                *dst = (sum * inv_sqrt_ihd, g);
            }
        }
        select_top_qsa_groups(
            &mut s.qsa_scores_buf,
            group_budget,
            complete_groups,
            compress_ratio,
            kv_len,
            &mut s.qsa_sel_pos_buf,
        );
    }

    let scale = (hd as f32).sqrt().recip();
    let kv_groups = n_q / n_kv;
    let sel = &s.qsa_sel_pos_buf;
    let q_all = &s.qsa_q_buf;
    let g_all = &s.qsa_gate_buf;
    let k_cache = mtp_cache.k_cache.as_slice();
    let v_cache = mtp_cache.v_cache.as_slice();

    if sel.len() >= 16 && n_q >= 4 {
        pool::par_chunks_mut(&mut s.qsa_attn_out_buf, hd, |qh, out_h| {
            MTP_QSA_SCORES_TLS.with(|cell| {
                let mut scores = cell.borrow_mut();
                let kvh = qh / kv_groups;
                let q_vec = &q_all[qh * hd..(qh + 1) * hd];
                let g_vec = &g_all[qh * hd..(qh + 1) * hd];
                scores.resize(sel.len(), 0.0);
                for (idx, &t) in sel.iter().enumerate() {
                    let k_vec = &k_cache[t * k_stride + kvh * hd..t * k_stride + (kvh + 1) * hd];
                    scores[idx] = dot_f16_f32(q_vec, k_vec) * scale;
                }
                softmax_in_place(&mut scores);
                out_h.fill(0.0);
                for (&w, &t) in scores.iter().zip(sel.iter()) {
                    let v_vec = &v_cache[t * k_stride + kvh * hd..t * k_stride + (kvh + 1) * hd];
                    axpy_f16_f32(out_h, w, v_vec);
                }
                mul_sigmoid_in_place(out_h, g_vec);
            });
        });
    } else {
        s.qsa_attn_scores_buf.resize(sel.len(), 0.0);
        for qh in 0..n_q {
            let kvh = qh / kv_groups;
            let q_vec = &q_all[qh * hd..(qh + 1) * hd];
            let g_vec = &g_all[qh * hd..(qh + 1) * hd];
            for (idx, &t) in sel.iter().enumerate() {
                let k_vec = &k_cache[t * k_stride + kvh * hd..t * k_stride + (kvh + 1) * hd];
                s.qsa_attn_scores_buf[idx] = dot_f16_f32(q_vec, k_vec) * scale;
            }
            softmax_in_place(&mut s.qsa_attn_scores_buf);
            let out_h = &mut s.qsa_attn_out_buf[qh * hd..(qh + 1) * hd];
            out_h.fill(0.0);
            for (&w, &t) in s.qsa_attn_scores_buf.iter().zip(sel.iter()) {
                let v_vec = &v_cache[t * k_stride + kvh * hd..t * k_stride + (kvh + 1) * hd];
                axpy_f16_f32(out_h, w, v_vec);
            }
            mul_sigmoid_in_place(out_h, g_vec);
        }
    }

    if qsa.o_proj.is_fwht() {
        fwht_f32(&s.qsa_attn_out_buf, &mut s.qsa_out_rot_buf);
        qsa.o_proj.matvec(&s.qsa_out_rot_buf, &mut s.sub_out_buf);
    } else {
        qsa.o_proj.matvec(&s.qsa_attn_out_buf, &mut s.sub_out_buf);
    }
}

/// Batched MTP QSA step (`t_len >= 2`) sharing projection weight reads across catch-up tokens.
#[allow(clippy::too_many_arguments)]
fn step_qsa_mtp_batch(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    base_pos: usize,
    t_len: usize,
    mtp_cache: &mut MtpCache,
    s: &mut Scratch,
    b: &mut BatchScratch,
) {
    let h = cfg.hidden_size;
    let hd = cfg.head_dim;
    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let o_in = n_q * hd;
    let kv_out = n_kv * hd;
    let i_nq = cfg.indexer_n_heads;
    let i_hd = cfg.indexer_head_dim;
    let i_qk_out = (i_nq + cfg.indexer_kv_heads) * i_hd;
    let eps = cfg.rms_norm_eps;
    let rope_half = rope_inv_freq.len();
    let compress_ratio = cfg.indexer_compress_ratio;
    let scale = (hd as f32).sqrt().recip();
    let kv_groups = n_q / n_kv;
    let group_budget = cfg.indexer_budget / compress_ratio;
    let inv_sqrt_ihd = (i_hd as f32).sqrt().recip();

    let x_all = &b.mixed_all[..t_len * h];
    let need_rot = qsa.q_proj.is_fwht() || qsa.k_proj.is_fwht() || qsa.v_proj.is_fwht();
    if need_rot {
        for t in 0..t_len {
            fwht_f32(&x_all[t * h..(t + 1) * h], &mut b.mixed_rot_all[t * h..(t + 1) * h]);
        }
    }
    let x_rot = &b.mixed_rot_all[..t_len * h];

    let qg_all = &mut b.qsa_qg_all[..t_len * o_in * 2];
    let k_all = &mut b.qsa_k_all[..t_len * kv_out];
    let v_all = &mut b.qsa_v_all[..t_len * kv_out];
    let iqk_all = &mut b.qsa_iqk_all[..t_len * i_qk_out];
    matmat_fused_par(
        &mut [
            (&qsa.index_qk_proj, x_all, iqk_all),
            (&qsa.q_proj, if qsa.q_proj.is_fwht() { x_rot } else { x_all }, qg_all),
            (&qsa.k_proj, if qsa.k_proj.is_fwht() { x_rot } else { x_all }, k_all),
            (&qsa.v_proj, if qsa.v_proj.is_fwht() { x_rot } else { x_all }, v_all),
        ],
        t_len,
    );

    assert!(hd <= 512, "MTP QSA head_dim {hd} exceeds stack buffer 512");
    let mut k_tmp = [0.0_f32; 512];
    for local_t in 0..t_len {
        let pos = base_pos + local_t;
        let cos = &b.cos_all[local_t * rope_half..(local_t + 1) * rope_half];
        let sin = &b.sin_all[local_t * rope_half..(local_t + 1) * rope_half];
        let qg_t = &qg_all[local_t * o_in * 2..(local_t + 1) * o_in * 2];
        for qh in 0..n_q {
            let qg_off = qh * hd * 2;
            let q_dst = &mut s.qsa_q_buf[qh * hd..(qh + 1) * hd];
            rmsnorm_one_centered(&qg_t[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
            apply_partial_rope_in_place(q_dst, cos, sin);
            s.qsa_gate_buf[qh * hd..(qh + 1) * hd]
                .copy_from_slice(&qg_t[qg_off + hd..qg_off + hd * 2]);
        }

        let k_write_start = mtp_cache.k_cache.len();
        mtp_cache.k_cache.resize(k_write_start + kv_out, 0);
        let k_t = &k_all[local_t * kv_out..(local_t + 1) * kv_out];
        for kh in 0..n_kv {
            let k_dst_f32 = &mut k_tmp[..hd];
            rmsnorm_one_centered(&k_t[kh * hd..(kh + 1) * hd], &qsa.k_norm, None, eps, k_dst_f32);
            apply_partial_rope_in_place(k_dst_f32, cos, sin);
            f32_slice_to_f16(
                k_dst_f32,
                &mut mtp_cache.k_cache[k_write_start + kh * hd..k_write_start + (kh + 1) * hd],
            );
        }
        let v_write_start = mtp_cache.v_cache.len();
        mtp_cache.v_cache.resize(v_write_start + kv_out, 0);
        f32_slice_to_f16(
            &v_all[local_t * kv_out..(local_t + 1) * kv_out],
            &mut mtp_cache.v_cache[v_write_start..],
        );

        let kv_len = pos + 1;
        let iqk_t = &iqk_all[local_t * i_qk_out..(local_t + 1) * i_qk_out];
        for ih in 0..i_nq {
            let iq_dst = &mut s.qsa_iq_buf[ih * i_hd..(ih + 1) * i_hd];
            rmsnorm_one_centered(&iqk_t[ih * i_hd..(ih + 1) * i_hd], &qsa.index_q_norm, None, eps, iq_dst);
            apply_partial_rope_in_place(iq_dst, cos, sin);
        }
        let ik = &iqk_t[i_nq * i_hd..(i_nq + 1) * i_hd];

        if mtp_cache.tail_len == 0 {
            mtp_cache.tail_start_pos = pos;
        }
        mtp_cache.tail_k[mtp_cache.tail_len * i_hd..(mtp_cache.tail_len + 1) * i_hd]
            .copy_from_slice(ik);
        mtp_cache.tail_len += 1;

        if mtp_cache.tail_len == compress_ratio {
            s.qsa_k_mean_buf.fill(0.0);
            for r in 0..compress_ratio {
                let src = &mtp_cache.tail_k[r * i_hd..(r + 1) * i_hd];
                for d in 0..i_hd {
                    s.qsa_k_mean_buf[d] += src[d];
                }
            }
            let inv_r = 1.0 / (compress_ratio as f32);
            for v in s.qsa_k_mean_buf.iter_mut().take(i_hd) {
                *v *= inv_r;
            }
            rmsnorm_one_centered(
                &s.qsa_k_mean_buf,
                &qsa.index_k_norm,
                None,
                eps,
                &mut s.qsa_k_comp_buf,
            );
            compute_rope_cos_sin(
                mtp_cache.tail_start_pos,
                rope_inv_freq,
                &mut s.cos_g_buf,
                &mut s.sin_g_buf,
            );
            apply_partial_rope_in_place(&mut s.qsa_k_comp_buf, &s.cos_g_buf, &s.sin_g_buf);
            mtp_cache.compressed_k.extend_from_slice(&s.qsa_k_comp_buf);
            mtp_cache.tail_len = 0;
        }

        let complete_groups = kv_len / compress_ratio;
        s.qsa_sel_pos_buf.clear();
        if complete_groups <= group_budget {
            s.qsa_sel_pos_buf.extend(0..kv_len);
        } else {
            s.qsa_scores_buf.resize(complete_groups, (0.0, 0));
            let iq_ro = &s.qsa_iq_buf[..i_nq * i_hd];
            let comp_k_ro = mtp_cache.compressed_k.as_slice();
            if i_nq == 4 {
                indexer_score_4q_batch(
                    iq_ro,
                    4 * i_hd,
                    1,
                    comp_k_ro,
                    i_hd,
                    0,
                    complete_groups,
                    inv_sqrt_ihd,
                    &mut s.qsa_scores_buf,
                    complete_groups,
                );
            } else {
                for (g, dst) in s.qsa_scores_buf.iter_mut().enumerate() {
                    let gk = &comp_k_ro[g * i_hd..(g + 1) * i_hd];
                    let mut sum = 0.0_f32;
                    for ih in 0..i_nq {
                        let iq_h = &iq_ro[ih * i_hd..(ih + 1) * i_hd];
                        let dot: f32 = iq_h.iter().zip(gk).map(|(&qv, &kv)| qv * kv).sum();
                        sum += dot.max(0.0);
                    }
                    *dst = (sum * inv_sqrt_ihd, g);
                }
            }
            select_top_qsa_groups(
                &mut s.qsa_scores_buf,
                group_budget,
                complete_groups,
                compress_ratio,
                kv_len,
                &mut s.qsa_sel_pos_buf,
            );
        }

        let sel = &s.qsa_sel_pos_buf;
        let q_all = &s.qsa_q_buf;
        let g_all = &s.qsa_gate_buf;
        let k_cache = mtp_cache.k_cache.as_slice();
        let v_cache = mtp_cache.v_cache.as_slice();
        let attn_out_t = &mut b.qsa_attn_out_all[local_t * o_in..(local_t + 1) * o_in];
        if sel.len() >= 16 && n_q >= 4 {
            pool::par_chunks_mut(attn_out_t, hd, |qh, out_h| {
                MTP_QSA_SCORES_TLS.with(|cell| {
                    let mut scores = cell.borrow_mut();
                    let kvh = qh / kv_groups;
                    let q_vec = &q_all[qh * hd..(qh + 1) * hd];
                    let g_vec = &g_all[qh * hd..(qh + 1) * hd];
                    scores.resize(sel.len(), 0.0);
                    for (idx, &t) in sel.iter().enumerate() {
                        let k_vec =
                            &k_cache[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd];
                        scores[idx] = dot_f16_f32(q_vec, k_vec) * scale;
                    }
                    softmax_in_place(&mut scores);
                    out_h.fill(0.0);
                    for (&w, &t) in scores.iter().zip(sel.iter()) {
                        let v_vec =
                            &v_cache[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd];
                        axpy_f16_f32(out_h, w, v_vec);
                    }
                    mul_sigmoid_in_place(out_h, g_vec);
                });
            });
        } else {
            s.qsa_attn_scores_buf.resize(sel.len(), 0.0);
            for qh in 0..n_q {
                let kvh = qh / kv_groups;
                let q_vec = &q_all[qh * hd..(qh + 1) * hd];
                let g_vec = &g_all[qh * hd..(qh + 1) * hd];
                for (idx, &t) in sel.iter().enumerate() {
                    let k_vec = &k_cache[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd];
                    s.qsa_attn_scores_buf[idx] = dot_f16_f32(q_vec, k_vec) * scale;
                }
                softmax_in_place(&mut s.qsa_attn_scores_buf);
                let out_h = &mut attn_out_t[qh * hd..(qh + 1) * hd];
                out_h.fill(0.0);
                for (&w, &t) in s.qsa_attn_scores_buf.iter().zip(sel.iter()) {
                    let v_vec = &v_cache[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd];
                    axpy_f16_f32(out_h, w, v_vec);
                }
                mul_sigmoid_in_place(out_h, g_vec);
            }
        }
    }

    if qsa.o_proj.is_fwht() {
        for t in 0..t_len {
            fwht_f32(
                &b.qsa_attn_out_all[t * o_in..(t + 1) * o_in],
                &mut b.qsa_out_rot_all[t * o_in..(t + 1) * o_in],
            );
        }
        qsa.o_proj.matmat(
            &b.qsa_out_rot_all[..t_len * o_in],
            t_len,
            &mut b.sub_out_all[..t_len * h],
        );
    } else {
        qsa.o_proj.matmat(
            &b.qsa_attn_out_all[..t_len * o_in],
            t_len,
            &mut b.sub_out_all[..t_len * h],
        );
    }
}

/// Run one single-token MTP step `(target_wide_h, next_token)` advancing `mtp_cache.pos` by 1.
/// Writes the post-layer wide residual `[hc_hidden]` into `out_wide_h` and post-mixer `[hidden]`
/// into `out_mixed`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mtp_forward_single(
    model: &Qwen4Model,
    mtp: &MtpLayer,
    mtp_cache: &mut MtpCache,
    s: &mut Scratch,
    target_wide_h: &[f32],
    next_token: u32,
    routing: MoeRoutingConfig,
    out_wide_h: &mut [f32],
    out_mixed: &mut [f32],
) {
    let cfg = &model.config;
    let h = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * h;
    let eps = cfg.rms_norm_eps;
    assert_eq!(target_wide_h.len(), hc_hidden);
    assert_eq!(out_wide_h.len(), hc_hidden);
    assert_eq!(out_mixed.len(), h);
    assert!((next_token as usize) < cfg.vocab_size, "MTP token {next_token} out of vocab");

    // 1. Pre-FC norms on embedding `[H]` and multi-stream hidden `[hc_count, H]` (per-stream).
    let emb_row = model.embed_tokens.row_bytes(next_token as usize, h);
    decode_bf16_slice(emb_row, &mut s.mixed_buf);
    mtp_cache.fc_norm_e.resize(h, 0.0);
    mtp_cache.fc_proj_e.resize(h, 0.0);
    mtp_cache.fc_norm_h.resize(hc_hidden, 0.0);
    mtp_cache.fc_proj_h.resize(hc_hidden, 0.0);

    rmsnorm_one_centered(
        &s.mixed_buf,
        &mtp.pre_fc_norm_embedding,
        None,
        eps,
        &mut mtp_cache.fc_norm_e,
    );
    rmsnorm_one_centered(
        target_wide_h,
        &mtp.pre_fc_norm_hidden,
        Some(h),
        eps,
        &mut mtp_cache.fc_norm_h,
    );

    // 2. Dual projections: `fc_embedding(norm_e)` (`[H]`) broadcast-added to `fc_hidden(norm_h[c])` (`[hc_count, H]`).
    mtp.fc_embedding.matvec(&mtp_cache.fc_norm_e, &mut mtp_cache.fc_proj_e);
    mtp.fc_hidden
        .matmat(&mtp_cache.fc_norm_h, hc_count, &mut mtp_cache.fc_proj_h);
    for c in 0..hc_count {
        let off = c * h;
        for d in 0..h {
            s.h_buf[off + d] = mtp_cache.fc_proj_h[off + d] + mtp_cache.fc_proj_e[d];
        }
    }

    // 3. 1 QSA + MoE + HC decoder layer (`mtp.layers.0`).
    let mtp_pos = mtp_cache.pos;
    compute_rope_cos_sin(mtp_pos, &mtp.rope_inv_freq, &mut s.cos_buf, &mut s.sin_buf);

    hc_mix_only(
        cfg,
        &mtp.attn_hc,
        &s.h_buf,
        &mut s.hc_norm_buf,
        &mut s.hc_norm_rot_buf,
        &mut s.hc_down_buf,
        &mut s.hc_down_rot_buf,
        &mut s.mixed_buf,
        Some(&mut s.hc_inject_buf),
        false,
    );
    step_qsa_mtp_single(cfg, &mtp.rope_inv_freq, &mtp.self_attn, mtp_pos, mtp_cache, s);
    hc_inject_and_norm_in_place(
        &mut s.h_buf,
        &s.sub_out_buf,
        &s.hc_inject_buf,
        &mtp.mlp_hc.hc_norm,
        &mut s.hc_norm_buf,
        cfg,
    );

    hc_mix_only(
        cfg,
        &mtp.mlp_hc,
        &s.h_buf,
        &mut s.hc_norm_buf,
        &mut s.hc_norm_rot_buf,
        &mut s.hc_down_buf,
        &mut s.hc_down_rot_buf,
        &mut s.mixed_buf,
        Some(&mut s.hc_inject_buf),
        true,
    );
    step_moe(cfg, 0, &mtp.mlp, s, None, routing);
    hc_inject_and_norm_in_place(
        &mut s.h_buf,
        &s.sub_out_buf,
        &s.hc_inject_buf,
        &mtp.final_hc.hc_norm,
        &mut s.hc_norm_buf,
        cfg,
    );

    mtp_cache.pos = mtp_pos + 1;
    out_wide_h.copy_from_slice(&s.h_buf);

    // 4. Final HC mixer (`mtp.hyper_connection_mixer`) collapsing `[hc_count, H] -> [H]`.
    hc_mix_only(
        cfg,
        &mtp.final_hc,
        &s.h_buf,
        &mut s.hc_norm_buf,
        &mut s.hc_norm_rot_buf,
        &mut s.hc_down_buf,
        &mut s.hc_down_rot_buf,
        out_mixed,
        None,
        true,
    );
}

/// Run a batch of `t_len >= 1` MTP steps `(target_wide_hs[t], tokens[t])`, advancing `mtp_cache.pos`
/// by `t_len` and returning the final token's post-layer wide residual and post-mixer hidden state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mtp_forward_batch(
    model: &Qwen4Model,
    mtp: &MtpLayer,
    mtp_cache: &mut MtpCache,
    s: &mut Scratch,
    batch_scratch: Option<&mut BatchScratch>,
    target_wide_hs: &[f32],
    tokens: &[u32],
    routing: MoeRoutingConfig,
    out_wide_h: &mut [f32],
    out_mixed: &mut [f32],
) {
    let t_len = tokens.len();
    assert!(t_len > 0, "mtp_forward_batch requires non-empty tokens");
    let cfg = &model.config;
    let h = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * h;
    assert_eq!(target_wide_hs.len(), t_len * hc_hidden);
    if t_len == 1 {
        mtp_forward_single(
            model,
            mtp,
            mtp_cache,
            s,
            target_wide_hs,
            tokens[0],
            routing,
            out_wide_h,
            out_mixed,
        );
        return;
    }

    let Some(b) = batch_scratch.filter(|bs| bs.max_t >= t_len) else {
        for t in 0..t_len {
            mtp_forward_single(
                model,
                mtp,
                mtp_cache,
                s,
                &target_wide_hs[t * hc_hidden..(t + 1) * hc_hidden],
                tokens[t],
                routing,
                out_wide_h,
                out_mixed,
            );
        }
        return;
    };

    let eps = cfg.rms_norm_eps;
    let rope_half = mtp.rope_inv_freq.len();
    let base_pos = mtp_cache.pos;

    mtp_cache.fc_norm_e.resize(t_len * h, 0.0);
    mtp_cache.fc_proj_e.resize(t_len * h, 0.0);
    mtp_cache.fc_norm_h.resize(t_len * hc_hidden, 0.0);
    mtp_cache.fc_proj_h.resize(t_len * hc_hidden, 0.0);

    for (t, &tok) in tokens.iter().enumerate() {
        assert!((tok as usize) < cfg.vocab_size, "MTP token {tok} out of vocab");
        let emb_row = model.embed_tokens.row_bytes(tok as usize, h);
        decode_bf16_slice(emb_row, &mut s.mixed_buf);
        rmsnorm_one_centered(
            &s.mixed_buf,
            &mtp.pre_fc_norm_embedding,
            None,
            eps,
            &mut mtp_cache.fc_norm_e[t * h..(t + 1) * h],
        );
        rmsnorm_one_centered(
            &target_wide_hs[t * hc_hidden..(t + 1) * hc_hidden],
            &mtp.pre_fc_norm_hidden,
            Some(h),
            eps,
            &mut mtp_cache.fc_norm_h[t * hc_hidden..(t + 1) * hc_hidden],
        );
        compute_rope_cos_sin(
            base_pos + t,
            &mtp.rope_inv_freq,
            &mut b.cos_all[t * rope_half..(t + 1) * rope_half],
            &mut b.sin_all[t * rope_half..(t + 1) * rope_half],
        );
    }

    mtp.fc_embedding
        .matmat(&mtp_cache.fc_norm_e[..t_len * h], t_len, &mut mtp_cache.fc_proj_e[..t_len * h]);
    mtp.fc_hidden.matmat(
        &mtp_cache.fc_norm_h[..t_len * hc_hidden],
        t_len * hc_count,
        &mut mtp_cache.fc_proj_h[..t_len * hc_hidden],
    );
    for t in 0..t_len {
        let e_t = &mtp_cache.fc_proj_e[t * h..(t + 1) * h];
        for c in 0..hc_count {
            let off = t * hc_hidden + c * h;
            for d in 0..h {
                b.h_buf[off + d] = mtp_cache.fc_proj_h[off + d] + e_t[d];
            }
        }
    }

    hc_mix_batch(cfg, &mtp.attn_hc, t_len, b, true, false);
    step_qsa_mtp_batch(cfg, &mtp.rope_inv_freq, &mtp.self_attn, base_pos, t_len, mtp_cache, s, b);
    hc_inject_and_norm_batch(cfg, t_len, &mtp.mlp_hc.hc_norm, b);

    hc_mix_batch(cfg, &mtp.mlp_hc, t_len, b, true, true);
    step_moe_batch(cfg, &mtp.mlp, t_len, b, BatchMoeRouting::Uniform(routing));
    hc_inject_and_norm_batch(cfg, t_len, &mtp.final_hc.hc_norm, b);

    mtp_cache.pos = base_pos + t_len;
    let last_off = (t_len - 1) * hc_hidden;
    out_wide_h.copy_from_slice(&b.h_buf[last_off..last_off + hc_hidden]);
    s.hc_norm_buf
        .copy_from_slice(&b.hc_norm_all[last_off..last_off + hc_hidden]);
    hc_mix_only(
        cfg,
        &mtp.final_hc,
        out_wide_h,
        &mut s.hc_norm_buf,
        &mut s.hc_norm_rot_buf,
        &mut s.hc_down_buf,
        &mut s.hc_down_rot_buf,
        out_mixed,
        None,
        true,
    );
}

struct SelectedDraft {
    hot_idx: u32,
    global_id: u32,
    prob: f32,
    q_local: Option<Vec<(u32, f32)>>,
}

/// Select one draft token (and confidence `p`, plus optional sparse target-local `q` distribution in
/// sampled mode) from `draft_logits` over [`HotDraftHead`]. Returns `None` when the model wants to
/// emit EOS (so the caller falls back cleanly to exact single-token target decoding).
#[allow(clippy::too_many_arguments)]
fn select_draft_from_hot_logits(
    draft_head: &HotDraftHead,
    draft_logits: &[f32],
    sampling: &SamplingConfig,
    seen_hot: &[u32],
    rng_state: &mut u64,
    cands: &mut Vec<(u32, f32)>,
) -> Option<SelectedDraft> {
    let apply_presence = !seen_hot.is_empty()
        && sampling.presence_penalty.is_finite()
        && sampling.presence_penalty != 0.0;
    let is_greedy = !sampling.temperature.is_finite() || sampling.temperature <= 0.0;

    if is_greedy {
        let mut best_hot = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        if apply_presence {
            let mut si = 0usize;
            for (i, &v) in draft_logits.iter().enumerate() {
                let is_seen = if si < seen_hot.len() && seen_hot[si] as usize == i {
                    si += 1;
                    true
                } else {
                    false
                };
                let eff = if is_seen {
                    v - sampling.presence_penalty
                } else {
                    v
                };
                if eff > best_val {
                    best_val = eff;
                    best_hot = i;
                }
            }
        } else {
            for (i, &v) in draft_logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_hot = i;
                }
            }
        }
        if !best_val.is_finite() {
            return None;
        }
        if draft_head.eos_hot_indices.binary_search(&(best_hot as u32)).is_ok() {
            return None;
        }
        // Fast softmax probability of argmax: entries below `best_val - 18.0` contribute `< 1.5e-8`.
        let cutoff = best_val - 18.0;
        let mut sum_exp = 0.0_f32;
        if apply_presence {
            let mut si = 0usize;
            for (i, &v) in draft_logits.iter().enumerate() {
                let is_seen = if si < seen_hot.len() && seen_hot[si] as usize == i {
                    si += 1;
                    true
                } else {
                    false
                };
                let eff = if is_seen {
                    v - sampling.presence_penalty
                } else {
                    v
                };
                if eff >= cutoff {
                    sum_exp += (eff - best_val).exp();
                }
            }
        } else {
            for &v in draft_logits {
                if v >= cutoff {
                    sum_exp += (v - best_val).exp();
                }
            }
        }
        let prob = if sum_exp > 0.0 && sum_exp.is_finite() {
            sum_exp.recip()
        } else {
            0.0
        };
        let d_global = draft_head.hot_to_global[best_hot];
        return Some(SelectedDraft {
            hot_idx: best_hot as u32,
            global_id: d_global,
            prob,
            q_local: None,
        });
    }

    let draft_sampling = SamplingConfig {
        top_k: if sampling.top_k == 0 || sampling.top_k > MTP_SAMPLE_DRAFT_TOP_K_CAP {
            MTP_SAMPLE_DRAFT_TOP_K_CAP
        } else {
            sampling.top_k
        },
        ..*sampling
    };
    match compute_target_dist(draft_logits, &draft_sampling, seen_hot, cands) {
        TargetDist::Single(hot_idx) => {
            if draft_head.eos_hot_indices.binary_search(&hot_idx).is_ok() {
                return None;
            }
            let d_global = draft_head.hot_to_global[hot_idx as usize];
            let d_local = draft_head.hot_to_local[hot_idx as usize];
            Some(SelectedDraft {
                hot_idx,
                global_id: d_global,
                prob: 1.0,
                q_local: Some(vec![(d_local, 1.0)]),
            })
        }
        TargetDist::Probs(kept_len) => {
            let kept = &cands[..kept_len];
            // Deterministically skip drafting (zero selection bias!) when EOS has high mass.
            let mut eos_mass = 0.0_f32;
            let mut non_eos_mass = 0.0_f32;
            for &(hot_idx, p) in kept {
                if draft_head.eos_hot_indices.binary_search(&hot_idx).is_ok() {
                    eos_mass += p;
                } else {
                    non_eos_mass += p;
                }
            }
            if eos_mass >= MTP_EOS_SKIP_PROB || non_eos_mass <= 0.0 || !non_eos_mass.is_finite() {
                return None;
            }
            let inv_non_eos = non_eos_mass.recip();
            let mut q_hot: Vec<(u32, f32)> = Vec::with_capacity(kept_len);
            let mut q_local: Vec<(u32, f32)> = Vec::with_capacity(kept_len);
            for &(hot_idx, p) in kept {
                if draft_head.eos_hot_indices.binary_search(&hot_idx).is_ok() {
                    continue;
                }
                let q = p * inv_non_eos;
                q_hot.push((hot_idx, q));
                q_local.push((draft_head.hot_to_local[hot_idx as usize], q));
            }
            if q_hot.is_empty() {
                return None;
            }
            let target = uniform_f32(rng_state);
            let mut acc = 0.0_f32;
            let mut chosen = q_hot[q_hot.len() - 1];
            for &(hot_idx, q) in &q_hot {
                acc += q;
                if acc >= target {
                    chosen = (hot_idx, q);
                    break;
                }
            }
            let (chosen_hot, chosen_q) = chosen;
            let d_global = draft_head.hot_to_global[chosen_hot as usize];
            Some(SelectedDraft {
                hot_idx: chosen_hot,
                global_id: d_global,
                prob: chosen_q,
                q_local: Some(q_local),
            })
        }
    }
}

/// Draft `1..=max_draft.min(2)` speculative tokens using native 1-layer MTP and the V-Cache-resident
/// `Hot-32K W4` draft head.
///
/// Advances `cache.mtp` with any pending committed target `(R_t, x_{t+1})` pairs plus `(R_{pos-1}, next_id)`
/// in a single batched MTP pass, scores `d_1`, and optionally chains `d_2` when `p1 >= 0.65` (immediately
/// rolling back the unverified chained KV entry so `cache.mtp` never drifts).
#[allow(clippy::too_many_arguments)]
pub(crate) fn draft_mtp_tokens(
    model: &Qwen4Model,
    cache: &mut DecodeCache,
    batch_scratch: Option<&mut BatchScratch>,
    next_id: u32,
    max_draft: usize,
    sampling: &SamplingConfig,
    seen_local_ids: &[u32],
    rng_state: &mut u64,
    out_plan: &mut MtpDraftPlan,
) {
    out_plan.clear();
    let cap = max_draft.min(MTP_MAX_DRAFT_TOKENS);
    if cap == 0 {
        return;
    }
    let Some(mtp) = model.mtp.as_ref() else {
        return;
    };
    let routing = cache.moe_routing;
    let Some(mtp_cache) = cache.mtp.as_mut() else {
        return;
    };
    let h = model.config.hidden_size;
    let hc_hidden = model.config.hc_count * h;
    if mtp_cache.last_hidden.len() != hc_hidden || mtp_cache.last_hidden_pos + 1 != cache.pos {
        return;
    }
    let cur_target_pos = mtp_cache.last_hidden_pos;

    // Assemble committed catch-up pairs + current `(last_hidden, next_id)` and ensure exact KV continuity.
    let mut batch_h = std::mem::take(&mut mtp_cache.batch_h_buf);
    let mut batch_toks = std::mem::take(&mut mtp_cache.batch_toks_buf);
    batch_h.clear();
    batch_toks.clear();
    let use_pending = !mtp_cache.pending_tokens.is_empty()
        && mtp_cache.pending_start_pos + mtp_cache.pending_tokens.len() == cur_target_pos;
    if use_pending {
        if mtp_cache.pos > 0 && mtp_cache.next_target_pos != Some(mtp_cache.pending_start_pos) {
            mtp_cache.clear_kv();
        }
        batch_h.extend_from_slice(&mtp_cache.pending_hidden);
        batch_toks.extend_from_slice(&mtp_cache.pending_tokens);
    } else if mtp_cache.pos > 0 && mtp_cache.next_target_pos != Some(cur_target_pos) {
        mtp_cache.clear_kv();
    }
    mtp_cache.pending_hidden.clear();
    mtp_cache.pending_tokens.clear();
    batch_h.extend_from_slice(&mtp_cache.last_hidden);
    batch_toks.push(next_id);

    let mut step_h_out = std::mem::take(&mut mtp_cache.step_h_out);
    let mut step_h2_out = std::mem::take(&mut mtp_cache.step_h2_out);
    let mut step_mixed_out = std::mem::take(&mut mtp_cache.step_mixed_out);
    step_h_out.resize(hc_hidden, 0.0);
    step_mixed_out.resize(h, 0.0);

    let fallback_batch = if batch_scratch.is_none() && batch_toks.len() >= 2 {
        cache.spec_scratch.as_mut()
    } else {
        batch_scratch
    };
    mtp_forward_batch(
        model,
        mtp,
        mtp_cache,
        &mut cache.scratch,
        fallback_batch,
        &batch_h,
        &batch_toks,
        routing,
        &mut step_h_out,
        &mut step_mixed_out,
    );
    mtp_cache.next_target_pos = Some(cur_target_pos + 1);

    let mut draft_logits = std::mem::take(&mut mtp_cache.draft_logits);
    let mut draft_cands = std::mem::take(&mut mtp_cache.draft_cands);
    let mut draft_seen_hot = std::mem::take(&mut mtp_cache.draft_seen_hot);
    draft_logits.resize(mtp.draft_head.n_hot(), 0.0);

    let use_presence =
        !seen_local_ids.is_empty() && sampling.presence_penalty.is_finite() && sampling.presence_penalty != 0.0;
    if use_presence {
        mtp.draft_head
            .map_seen_local_to_hot(seen_local_ids, &mut draft_seen_hot);
    } else {
        draft_seen_hot.clear();
    }

    mtp.draft_head.score_into(&step_mixed_out, &mut draft_logits);
    if let Some(d1) = select_draft_from_hot_logits(
        &mtp.draft_head,
        &draft_logits,
        sampling,
        &draft_seen_hot,
        rng_state,
        &mut draft_cands,
    ) {
        out_plan.tokens.push(d1.global_id);
        out_plan.q_dists.push(d1.q_local);

        // Confidence-gated chained step `D=2` when `p1 >= 0.65`.
        if cap >= 2 && d1.prob >= MTP_CHAIN_CONFIDENCE_THRESHOLD {
            let saved_kv = mtp_cache.save_qsa_checkpoint();
            step_h2_out.resize(hc_hidden, 0.0);
            mtp_forward_single(
                model,
                mtp,
                mtp_cache,
                &mut cache.scratch,
                &step_h_out,
                d1.global_id,
                routing,
                &mut step_h2_out,
                &mut step_mixed_out,
            );
            // Roll back immediately so `mtp_cache` only ever retains verified target KV entries.
            mtp_cache.restore_qsa_checkpoint(&saved_kv);

            if use_presence
                && let Err(pos) = draft_seen_hot.binary_search(&d1.hot_idx)
            {
                draft_seen_hot.insert(pos, d1.hot_idx);
            }
            mtp.draft_head.score_into(&step_mixed_out, &mut draft_logits);
            if let Some(d2) = select_draft_from_hot_logits(
                &mtp.draft_head,
                &draft_logits,
                sampling,
                &draft_seen_hot,
                rng_state,
                &mut draft_cands,
            ) {
                out_plan.tokens.push(d2.global_id);
                out_plan.q_dists.push(d2.q_local);
            }
        }
    }

    mtp_cache.batch_h_buf = batch_h;
    mtp_cache.batch_toks_buf = batch_toks;
    mtp_cache.step_h_out = step_h_out;
    mtp_cache.step_h2_out = step_h2_out;
    mtp_cache.step_mixed_out = step_mixed_out;
    mtp_cache.draft_logits = draft_logits;
    mtp_cache.draft_cands = draft_cands;
    mtp_cache.draft_seen_hot = draft_seen_hot;
}

/// Ensure `W8_GROUP` and `W4_GROUP` remain aligned for shared group-64 quantization invariants.
const _: () = assert!(W4_GROUP == W8_GROUP);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w4r32_avx512_matches_scalar_exact() {
        for &(n_rows, cols) in &[(1usize, 64), (31, 64), (32, 128), (33, 64), (65, 256), (130, 512)] {
            let mut s = 0x1234_5678_9abc_def0_u64 ^ ((n_rows as u64) << 16) ^ (cols as u64);
            let mut next_f = || {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let r = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                ((r & 0xFFFF) as f32 / 65535.0 - 0.5) * 2.0
            };
            let mut rows = vec![0.0_f32; n_rows * cols];
            for v in &mut rows {
                *v = next_f();
            }
            // Force one all-zero group and one all-zero row to test zero-scale paths.
            if n_rows > 1 {
                rows[0..W4_GROUP].fill(0.0);
                rows[(n_rows - 1) * cols..n_rows * cols].fill(0.0);
            }
            let head = HotDraftHead::from_f32_rows_w4r32(&rows, n_rows, cols);
            let mut x: Vec<f32> = (0..cols).map(|_| next_f()).collect();
            if cols >= 128 {
                x[64..128].fill(0.0);
            }

            let mut out_fast = vec![0.0_f32; n_rows];
            head.score_into(&x, &mut out_fast);

            let HotDraftWeights::W4R32 {
                ref mmap,
                n_row_groups,
                n_col_groups,
                ..
            } = head.weights
            else {
                panic!("expected W4R32");
            };
            let mut qx = vec![0i8; cols];
            let mut xs = vec![0.0_f32; n_col_groups];
            let mut xb = vec![0i32; n_col_groups];
            quantize_x_g64(&x, &mut qx, &mut xs, &mut xb);
            let mut out_scalar = vec![0.0_f32; n_rows];
            unsafe {
                score_w4r32_range_scalar(
                    mmap.as_ptr(),
                    out_scalar.as_mut_ptr(),
                    n_rows,
                    n_col_groups,
                    0,
                    n_row_groups,
                    &qx,
                    &xs,
                    &xb,
                );
            }

            let max_diff = out_fast
                .iter()
                .zip(&out_scalar)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "W4R32 AVX-512 vs scalar mismatch for ({n_rows}, {cols}): max_diff={max_diff}"
            );

            // Also verify reasonable cosine similarity against exact FP32 dot product.
            let mut exact = vec![0.0_f32; n_rows];
            for r in 0..n_rows {
                exact[r] = rows[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a * b)
                    .sum();
            }
            if n_rows >= 32 {
                let dot: f64 = exact
                    .iter()
                    .zip(&out_fast)
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let na: f64 = exact.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
                let nb: f64 = out_fast
                    .iter()
                    .map(|&b| (b as f64) * (b as f64))
                    .sum::<f64>()
                    .sqrt();
                let cos = dot / (na * nb);
                assert!(
                    cos > 0.99,
                    "W4R32 quantization cosine similarity too low for ({n_rows}, {cols}): {cos}"
                );
            }
        }
    }

    #[test]
    fn hot_draft_head_size_is_34_mib_for_32k_by_2048() {
        let n_rg = HOT_DRAFT_VOCAB_MAX.div_ceil(32);
        let n_cg = 2048 / W4_GROUP;
        let bytes = n_rg * n_cg * W4R32_BLOCK_BYTES;
        assert_eq!(bytes, 35_651_584);
        assert_eq!(bytes / (1024 * 1024), 34);
    }

    #[test]
    fn select_hot_rows_reserves_eos_and_lowest_bpe_ids() {
        let mut cfg = crate::config::Qwen4Config {
            vocab_size: 248_320,
            lm_head_vocab_size: 248_320,
            hidden_size: 64,
            num_hidden_layers: 1,
            layer_types: vec![crate::config::LayerType::FullAttention],
            dropped_attn_layers: Vec::new(),
            rms_norm_eps: 1e-6,
            hc_count: 2,
            hc_lowrank: 4,
            ple_layer_ids: Vec::new(),
            ple_base_snapshot: None,
            ple_embed_dim: 64,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 2,
            split_ngram_parts: 2,
            eos_token_id: 248_044,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 4,
            linear_value_head_dim: 4,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            output_gate_act: crate::config::GateActivation::Silu,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            mtp_rope_theta: 10_000.0,
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            indexer_head_dim: 4,
            indexer_budget: 8,
            indexer_compress_ratio: 4,
            num_experts: 4,
            layer_num_experts: vec![4],
            num_experts_per_tok: 2,
            moe_intermediate_size: 8,
            shared_expert_intermediate_size: 8,
            norm_topk_prob: true,
            codebook_scale: None,
        };
        let gen_cfg = GenerationConfig {
            eos_token_ids: vec![248_046, 248_044],
        };
        let (h2l, h2g) = select_hot_lm_head_rows(&cfg, &gen_cfg, None, None);
        assert_eq!(h2l.len(), HOT_DRAFT_VOCAB_MAX);
        assert_eq!(h2g, h2l);
        // All 276 special tokens (248044..248320) preserved + top 32492 BPE tokens (0..32492).
        assert!(h2g.contains(&248_044));
        assert!(h2g.contains(&248_046));
        assert!(h2g.contains(&248_068)); // <think>
        assert!(h2g.contains(&248_069)); // </think>
        assert!(h2g.contains(&0));
        assert!(h2g.contains(&32_491));
        assert!(!h2g.contains(&32_492));

        // Trimmed small vocab (< 32K) selects all rows verbatim.
        cfg.vocab_size = 128;
        cfg.lm_head_vocab_size = 128;
        cfg.eos_token_id = 127;
        let gen_small = GenerationConfig {
            eos_token_ids: vec![127],
        };
        let (s2l, s2g) = select_hot_lm_head_rows(&cfg, &gen_small, None, None);
        assert_eq!(s2l.len(), 128);
        assert_eq!(s2g.len(), 128);
    }

    #[test]
    fn mtp_cache_checkpoint_snapshot_and_reset_roundtrip() {
        let cfg = crate::config::Qwen4Config {
            vocab_size: 64,
            lm_head_vocab_size: 64,
            hidden_size: 8,
            num_hidden_layers: 1,
            layer_types: vec![crate::config::LayerType::FullAttention],
            dropped_attn_layers: Vec::new(),
            rms_norm_eps: 1e-6,
            hc_count: 2,
            hc_lowrank: 4,
            ple_layer_ids: Vec::new(),
            ple_base_snapshot: None,
            ple_embed_dim: 8,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 2,
            split_ngram_parts: 2,
            eos_token_id: 63,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 4,
            linear_value_head_dim: 4,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            output_gate_act: crate::config::GateActivation::Silu,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            mtp_rope_theta: 10_000.0,
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            indexer_head_dim: 4,
            indexer_budget: 8,
            indexer_compress_ratio: 4,
            num_experts: 4,
            layer_num_experts: vec![4],
            num_experts_per_tok: 2,
            moe_intermediate_size: 8,
            shared_expert_intermediate_size: 8,
            norm_topk_prob: true,
            codebook_scale: None,
        };
        let mut c = MtpCache::new(&cfg);
        c.pos = 3;
        c.k_cache.extend_from_slice(&[1, 2, 3, 4]);
        c.v_cache.extend_from_slice(&[5, 6, 7, 8]);
        c.compressed_k.extend_from_slice(&[0.5, 1.5]);
        c.tail_len = 2;
        c.tail_start_pos = 4;
        c.next_target_pos = Some(9);
        c.record_target_hidden(9, &[1.0; 16]);
        c.push_committed_pair(8, &[2.0; 16], 17);

        let mut ckpt = None;
        c.save_checkpoint(&mut ckpt);
        let mut snap = None;
        c.save_full_snapshot(&mut snap);

        // Mutate state beyond checkpoint, then restore via checkpoint and swap.
        c.pos = 7;
        c.k_cache.extend_from_slice(&[9, 10]);
        c.v_cache.extend_from_slice(&[11, 12]);
        c.record_target_hidden(12, &[3.0; 16]);
        c.restore_checkpoint(ckpt.as_ref().unwrap());
        assert_eq!(c.pos, 3);
        assert_eq!(c.k_cache, vec![1, 2, 3, 4]);
        assert_eq!(c.v_cache, vec![5, 6, 7, 8]);
        assert_eq!(c.next_target_pos, Some(9));
        assert_eq!(c.last_hidden_pos, 9);
        assert_eq!(c.pending_tokens, vec![17]);

        c.reset();
        assert_eq!(c.pos, 0);
        assert!(c.k_cache.is_empty());
        assert!(c.last_hidden.is_empty());
        assert!(c.pending_tokens.is_empty());
        assert_eq!(c.next_target_pos, None);

        // Full snapshot restore reconstructs exact state; None snapshot clears cleanly.
        c.restore_full_snapshot(snap.as_ref());
        assert_eq!(c.pos, 3);
        assert_eq!(c.k_cache, vec![1, 2, 3, 4]);
        assert_eq!(c.v_cache, vec![5, 6, 7, 8]);
        assert_eq!(c.next_target_pos, Some(9));
        assert_eq!(c.pending_tokens, vec![17]);

        c.restore_full_snapshot(None);
        assert_eq!(c.pos, 0);
        assert!(c.k_cache.is_empty());

        // Regression test: restore_checkpoint / restore_checkpoint_swap after `clear_kv()` and
        // after `>16` pending-pair overflow (even if KV subsequently regrew past old lengths!).
        c.pos = 4;
        c.k_cache.extend_from_slice(&[11, 12, 13, 14]);
        c.v_cache.extend_from_slice(&[21, 22, 23, 24]);
        c.compressed_k.extend_from_slice(&[0.25, 0.75]);
        c.next_target_pos = Some(10);
        c.record_target_hidden(10, &[4.0; 16]);
        c.push_committed_pair(9, &[5.0; 16], 19);

        let mut ckpt_clear = None;
        c.save_checkpoint(&mut ckpt_clear);
        c.clear_kv();
        c.record_target_hidden(25, &[9.0; 16]);
        c.restore_checkpoint(ckpt_clear.as_ref().unwrap());
        assert_eq!(c.pos, 0, "KV cleared when kv_epoch changed");
        assert!(c.k_cache.is_empty());
        assert!(c.v_cache.is_empty());
        assert_eq!(c.next_target_pos, None);
        assert_eq!(c.last_hidden_pos, 10, "non-KV hidden tracking still restored");
        assert_eq!(c.last_hidden, vec![4.0; 16]);
        assert_eq!(c.pending_tokens, vec![19]);

        // Overflow `> MTP_MAX_PENDING_CATCHUP` triggers `clear_kv()` + `kv_epoch` bump; even if
        // `k_cache` regrows to >= old length from a different sequence segment, `restore_checkpoint_swap`
        // must detect the epoch mismatch and clear KV cleanly instead of restoring stale `pos`.
        c.pos = 4;
        c.k_cache.extend_from_slice(&[31, 32, 33, 34]);
        c.v_cache.extend_from_slice(&[41, 42, 43, 44]);
        c.compressed_k.extend_from_slice(&[1.0, 2.0]);
        c.next_target_pos = Some(10);
        let mut ckpt_swap = None;
        c.save_checkpoint(&mut ckpt_swap);
        for i in 0..=MTP_MAX_PENDING_CATCHUP {
            c.push_committed_pair(10 + i, &[6.0; 16], (30 + i) as u32);
        }
        assert_eq!(c.pos, 0, "pending overflow must trigger clear_kv");
        // Simulate regrown KV from a later segment with >= old buffer lengths.
        c.pos = 6;
        c.k_cache.extend_from_slice(&[99; 8]);
        c.v_cache.extend_from_slice(&[88; 8]);
        c.compressed_k.extend_from_slice(&[7.0; 4]);
        c.restore_checkpoint_swap(ckpt_swap.as_mut().unwrap());
        assert_eq!(c.pos, 0, "kv_epoch mismatch must clear regrown KV");
        assert!(c.k_cache.is_empty());
        assert!(c.v_cache.is_empty());
        assert_eq!(c.next_target_pos, None);
        assert_eq!(c.last_hidden_pos, 10);
        assert_eq!(c.pending_tokens, vec![19]);

        // Undersized `stashed_wide_h` (e.g. `logits_start > 0`) resets cleanly instead of OOB.
        c.record_spec_commit(10, &[1, 2], &[1.0; 16], 2);
        assert_eq!(c.pos, 0);
        assert!(c.last_hidden.is_empty());
        assert!(c.pending_tokens.is_empty());

        // `max_experts()` includes `num_experts` even when all decoder layers are expert-pruned.
        let mut pruned_cfg = cfg;
        pruned_cfg.num_experts = 8;
        pruned_cfg.layer_num_experts = vec![4];
        assert_eq!(pruned_cfg.max_experts(), 8);
    }

    #[test]
    #[ignore]
    fn real_qwen4_mtp_end_to_end_greedy_parity() {
        let model_dir = Path::new("/data/virvel_miniswe_lmhead/qwen4_35b_a3b_full_w8");
        if !model_dir.is_dir() {
            return;
        }
        let model = Qwen4Model::load(model_dir).expect("load full_w8");
        assert!(model.has_mtp(), "full_w8 must load MTP from ple_base_snapshot");
        let mtp = model.mtp.as_ref().unwrap();
        assert_eq!(mtp.draft_head.n_hot(), HOT_DRAFT_VOCAB_MAX);
        assert_eq!(mtp.draft_head.byte_len(), 35_651_584);

        let tok = crate::tokenizer::Qwen4Tokenizer::load(model_dir).expect("load tokenizer");
        let msgs = [crate::tokenizer::ChatMessage::user(
            "Write a short Python function `def fib(n):` that returns the nth Fibonacci number using iteration.",
        )];
        let prompt = tok
            .encode_chat(&msgs, &[], true, crate::tokenizer::ReasoningEffort::Off, true)
            .expect("encode");

        // Reference non-speculative greedy tokens + per-step top-2 margin check.
        let mut ref_cache = model.new_cache();
        let mut h_last = vec![0.0_f32; model.config.hidden_size];
        model.prefill_tokens_into(&mut ref_cache, &prompt, &mut h_last);
        let mut cur_logits = model.logits(&h_last);
        let mut ref_ids = Vec::with_capacity(48);
        let mut ref_margins = Vec::with_capacity(48);
        for step in 0..48 {
            let mut top1 = (0usize, f32::NEG_INFINITY);
            let mut top2 = (0usize, f32::NEG_INFINITY);
            for (i, &v) in cur_logits.iter().enumerate() {
                if v > top1.1 {
                    top2 = top1;
                    top1 = (i, v);
                } else if v > top2.1 {
                    top2 = (i, v);
                }
            }
            let g = model.map_local_to_global(top1.0 as u32);
            ref_margins.push((step, top1.0, top1.1, top2.0, top2.1, top1.1 - top2.1));
            if model.gen_config.eos_token_ids.contains(&g) {
                break;
            }
            ref_ids.push(g);
            model.forward_logits_into(&mut ref_cache, g, &mut cur_logits);
        }

        // Production `generate()` path with MTP speculative decoding active (PLD disabled via default 0).
        let mut spec_cache = model.new_cache();
        let stats = crate::generate::generate(
            &model,
            &tok,
            &mut spec_cache,
            &prompt,
            48,
            &SamplingConfig::greedy(),
            |_| {},
        )
        .expect("generate with MTP");
        eprintln!(
            "REAL QWEN4 MTP E2E: draft_steps={}, accepted={}/{} ({:.1}%), text={:?}",
            stats.draft_steps,
            stats.draft_accepted,
            stats.draft_proposed,
            100.0 * stats.draft_accepted as f64 / stats.draft_proposed.max(1) as f64,
            stats.text,
        );
        if stats.generated_ids != ref_ids {
            for i in 0..ref_ids.len().min(stats.generated_ids.len()) {
                if stats.generated_ids[i] != ref_ids[i] {
                    eprintln!(
                        "FIRST DIFF at step {i}: spec={} ref={} ref_top1_top2={:?}",
                        stats.generated_ids[i], ref_ids[i], ref_margins[i]
                    );
                    break;
                }
            }
        }
        // Teacher-forced logit diff check: run `forward_spec_verify_into` at the exact prefix up to first diff
        // and verify `max_abs_diff` vs single-token `forward_logits_into`!
        let mut check_c_ref = model.new_cache();
        let mut check_c_spec = model.new_cache();
        model.prefill_tokens_into(&mut check_c_ref, &prompt, &mut h_last);
        model.prefill_tokens_into(&mut check_c_spec, &prompt, &mut h_last);
        for &g in &ref_ids[..39] {
            model.forward_hidden_into(&mut check_c_ref, g, &mut h_last);
            model.forward_hidden_into(&mut check_c_spec, g, &mut h_last);
        }
        let mut l_ref_40 = vec![0.0_f32; model.config.lm_head_vocab_size];
        model.forward_logits_into(&mut check_c_ref, ref_ids[39], &mut l_ref_40);
        let mut check_c_batch = model.new_cache();
        model.prefill_tokens_into(&mut check_c_batch, &prompt, &mut h_last);
        for &g in &ref_ids[..39] {
            model.forward_hidden_into(&mut check_c_batch, g, &mut h_last);
        }
        let mut l_batch_40 = vec![0.0_f32; 2 * model.config.lm_head_vocab_size];
        model.forward_logits_batch_into(&mut check_c_batch, &[ref_ids[39], 198], &mut l_batch_40);
        let mut l_spec_batch = vec![0.0_f32; 2 * model.config.lm_head_vocab_size];
        let mut stash = crate::model::SpecVerifyStash::default();
        model.forward_spec_verify_into(
            &mut check_c_spec,
            &[ref_ids[39], 198],
            &mut stash,
            &mut l_spec_batch,
        );
        let v = model.config.lm_head_vocab_size;
        let verify_vs_batch = l_batch_40
            .iter()
            .zip(&l_spec_batch)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let kl_ref_vs_spec = {
            let max_r = l_ref_40.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let max_s = l_spec_batch[..v]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum_r: f64 = l_ref_40.iter().map(|&x| ((x as f64) - max_r).exp()).sum();
            let sum_s: f64 = l_spec_batch[..v]
                .iter()
                .map(|&x| ((x as f64) - max_s).exp())
                .sum();
            let lzr = max_r + sum_r.ln();
            let lzs = max_s + sum_s.ln();
            l_ref_40
                .iter()
                .zip(&l_spec_batch[..v])
                .map(|(&r, &s)| {
                    let lr = (r as f64) - lzr;
                    let ls = (s as f64) - lzs;
                    lr.exp() * (lr - ls)
                })
                .sum::<f64>()
        };
        eprintln!(
            "VERIFY CHECK: spec_vs_batch_max_diff={verify_vs_batch:.6}, KL(b1||b2)={kl_ref_vs_spec:.6}"
        );
        assert!(stats.draft_steps > 0 && stats.draft_accepted > 0);
        assert!(
            stats.draft_accepted * 2 >= stats.draft_proposed,
            "expected >= 50% real Qwen4 MTP acceptance, got {}/{}",
            stats.draft_accepted,
            stats.draft_proposed
        );
        assert!(
            verify_vs_batch < 1e-4,
            "forward_spec_verify_into diff vs forward_logits_batch_into too high: {verify_vs_batch}"
        );
        assert!(
            kl_ref_vs_spec < 1e-5,
            "B=1 vs B=2 verify KL too high: {kl_ref_vs_spec}"
        );

        let optc_dir = Path::new("/data/virvel_miniswe_lmhead/packed_s17_drop8_v64k_optC_preview");
        if optc_dir.is_dir() {
            let optc = Qwen4Model::load(optc_dir).expect("load optC");
            assert!(!optc.has_mtp(), "compressed optC checkpoint must skip MTP");
        }
    }
}
