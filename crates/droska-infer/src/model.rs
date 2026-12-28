use std::cell::RefCell;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::pool;

#[derive(Default)]
struct PlePostScratch {
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
}

thread_local! {
    static QSA_SCORES_TLS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static QSA_IDX_SCORES_TLS: RefCell<Vec<(f32, usize)>> = const { RefCell::new(Vec::new()) };
    #[cfg(target_arch = "x86_64")]
    static GDN_QK_PACK_TLS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static PLE_POST_TLS: RefCell<PlePostScratch> = RefCell::new(PlePostScratch::default());
}

const GDN_V_TILE: usize = 32;

/// Whether GDN `recurrent_state` uses the permanent L1d-tiled `[4][128][32]` layout per head.
#[inline]
pub(crate) fn gdn_uses_tiled_state(k_head_dim: usize, v_head_dim: usize) -> bool {
    k_head_dim == 128 && v_head_dim == 128
}

/// Dispatch `f(slot, value_head)` over all GDN heads. On asymmetric V-Cache hosts during pure decode
/// During pure decode (`decode_only`), pin GDN heads statically to CCDs using the load-time
/// [`ModelDispatchProfile`] so recurrent state fits inside CCD0/CCD1 L3 caches. Otherwise use
/// dynamic load balancing.
fn gdn_for_each_head<F: Fn(usize, usize) + Sync>(
    dispatch: &ModelDispatchProfile,
    n_slots: usize,
    nv: usize,
    decode_only: bool,
    f: F,
) {
    if decode_only
        && n_slots > 0
        && dispatch.vcache_split_max_slots > 0
        && pool::vcache_ccd0()
    {
        if n_slots <= dispatch.vcache_ccd0_max_slots {
            let n0 = n_slots * nv;
            pool::parallel_for_ccd_affine(n0, n0, |i| f(i / nv, i % nv));
            return;
        }
        if n_slots <= dispatch.vcache_split_max_slots && nv > 1 {
            let total_l3 = dispatch.vcache_ccd0_l3_bytes + dispatch.vcache_ccd1_l3_bytes;
            let h0 = (nv * dispatch.vcache_ccd0_l3_bytes)
                .checked_div(total_l3)
                .unwrap_or(nv * 3 / 4)
                .clamp(1, nv - 1);
            let h1 = nv - h0;
            let n0 = n_slots * h0;
            pool::parallel_for_ccd_affine(n_slots * nv, n0, |i| {
                if i < n0 {
                    f(i / h0, i % h0);
                } else {
                    let j = i - n0;
                    f(j / h1, h0 + j % h1);
                }
            });
            return;
        }
    }
    pool::parallel_for_dynamic(n_slots * nv, |i| f(i / nv, i % nv));
}

fn gdn_conv_aos_to_soa(aos: &[f32], conv_dim: usize, state_len: usize) -> Vec<f32> {
    let mut soa = vec![0.0_f32; conv_dim * state_len];
    for ch in 0..conv_dim {
        for j in 0..state_len {
            soa[j * conv_dim + ch] = aos[ch * state_len + j];
        }
    }
    soa
}

fn gdn_conv_soa_to_aos(soa: &[f32], conv_dim: usize, state_len: usize) -> Vec<f32> {
    let mut aos = vec![0.0_f32; conv_dim * state_len];
    for ch in 0..conv_dim {
        for j in 0..state_len {
            aos[ch * state_len + j] = soa[j * conv_dim + ch];
        }
    }
    aos
}

fn gdn_state_row_major_to_tiled_128(row_major: &[f32], n_vh: usize) -> Vec<f32> {
    let head_stride = 128 * 128;
    debug_assert_eq!(row_major.len(), n_vh * head_stride);
    let mut tiled = vec![0.0_f32; row_major.len()];
    for vh in 0..n_vh {
        let src = &row_major[vh * head_stride..(vh + 1) * head_stride];
        let dst = &mut tiled[vh * head_stride..(vh + 1) * head_stride];
        for tile_idx in 0..4 {
            let vc = tile_idx * GDN_V_TILE;
            let dst_tile = &mut dst[tile_idx * 4096..(tile_idx + 1) * 4096];
            for k_i in 0..128 {
                dst_tile[k_i * GDN_V_TILE..(k_i + 1) * GDN_V_TILE]
                    .copy_from_slice(&src[k_i * 128 + vc..k_i * 128 + vc + GDN_V_TILE]);
            }
        }
    }
    tiled
}

fn gdn_state_tiled_to_row_major_128(tiled: &[f32], n_vh: usize) -> Vec<f32> {
    let head_stride = 128 * 128;
    debug_assert_eq!(tiled.len(), n_vh * head_stride);
    let mut row_major = vec![0.0_f32; tiled.len()];
    for vh in 0..n_vh {
        let src = &tiled[vh * head_stride..(vh + 1) * head_stride];
        let dst = &mut row_major[vh * head_stride..(vh + 1) * head_stride];
        for tile_idx in 0..4 {
            let vc = tile_idx * GDN_V_TILE;
            let src_tile = &src[tile_idx * 4096..(tile_idx + 1) * 4096];
            for k_i in 0..128 {
                dst[k_i * 128 + vc..k_i * 128 + vc + GDN_V_TILE]
                    .copy_from_slice(&src_tile[k_i * GDN_V_TILE..(k_i + 1) * GDN_V_TILE]);
            }
        }
    }
    row_major
}

use crate::config::{GenerationConfig, LayerType, Qwen4Config};
use crate::error::InferError;
use crate::hebbian::HebbianDownAdapter;
#[cfg(target_arch = "x86_64")]
use crate::ops::silu_f32x16_avx512;
use crate::lmhead_topk::{LmHeadTopkIndex, LmHeadTopkReq, LmHeadTopkScratch, LmHeadTopkStats};
use crate::ops::{
    QSA_KV_PAGE_TOKENS, apply_partial_rope_in_place, axpy_and_rmsnorm_one_centered_in_place,
    axpy_bf16_f32,
    axpy_f16_f32, axpy_f16_f32_8q, axpy_f32, compute_rope_cos_sin, compute_rope_inv_freq,
    decode_bf16_slice, dot_bf16_f32, dot_f16_f32, dot_f16_f32_8q, f32_slice_to_f16,
    indexer_score_4q, indexer_score_4q_batch, indexer_score_4q_batch_ptr, l2norm_in_place,
    matvec_bf16, mul_sigmoid_in_place, ple_conv1d_silu_add_f32, qsa_dot_8q_block,
    qsa_dot_8q_block_masked, qsa_merge_split_kv_head, qsa_v_accum_8q_block_ptr,
    rmsnorm_gated_in_place, rmsnorm_one_centered, sigmoid, silu_slice_in_place, softmax_in_place,
    softmax_masked_in_place, softmax_unnorm_in_place, softmax_unnorm_masked_in_place, softplus,
    swiglu_in_place, swiglu_slice,
};
use crate::quant::{
    ExpertWeight, FUSED_MOE_MAX_TOK_PER_TASK, FWHT_REG_D4_SUPER_BLOCK, FWHT_W4_GROUP,
    FWHT_W8_RC_K_STEP, FwhtRegD4Codebook, LinearWeight, QuantAct16, W8_GROUP,
    decode_fwht_w8_rc_col_scales, decode_row_fwht_w8_rc_i8, decode_row_w8_g64, fwht_f32,
    fwht_f32_in_place, fwht_reg_d4_row_bytes, fwht_w4_row_bytes,
    hc_down_and_inject_par, hc_up_fused_mix_par, matmat_bf16, matmat_experts_down_with_shared_par,
    matmat_experts_indexed_par, matmat_experts_indexed_prequant_par, matmat_fused_par,
    matmat_fused_par_prequant, matmat_router_and_quantize_x_par,
    matvec_experts_down_with_shared_par, matvec_experts_topk_par, matvec_fused_par,
    matvec_fused_par_prequant, pad_fwht_w8_rc_row_scales, step_moe_fused_experts_and_shared_par,
    w8_row_bytes,
};
use crate::safetensors::{
    Bf16Tensor, FileBf16Tensor, SafetensorsStore, inspect_fwht_w8_rc_sources, inspect_w8_sources,
};
use crate::w8_cache::{FwhtW8RcSidecar, W8R16Sidecar};

pub use droska_infer_proto::serve::MoeRoutingConfig;

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

// SAFETY: Callers partition output buffers into strictly disjoint index ranges across worker tasks.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

#[derive(Clone, Copy)]
struct SendU16MutPtr(*mut u16);

// SAFETY: Callers partition F16 KV cache buffers into strictly disjoint per-token slices.
unsafe impl Send for SendU16MutPtr {}
unsafe impl Sync for SendU16MutPtr {}

#[derive(Clone, Copy)]
struct SendScorePairMutPtr(*mut (f32, usize));

// SAFETY: Callers partition indexer score buffers into strictly disjoint `(token, group)` ranges.
unsafe impl Send for SendScorePairMutPtr {}
unsafe impl Sync for SendScorePairMutPtr {}

pub(crate) struct HyperConnectionWeights {
    pub(crate) hc_norm: Vec<f32>,
    pub(crate) down: LinearWeight,
    pub(crate) up: LinearWeight,
    pub(crate) inject: Option<Vec<f32>>,
}

pub(crate) struct PleWeights {
    pub(crate) key_proj: Bf16Tensor,
    pub(crate) value_proj: Bf16Tensor,
    pub(crate) norm_key: Vec<f32>,
    pub(crate) norm_query: Vec<f32>,
    pub(crate) norm_conv: Vec<f32>,
    pub(crate) conv1d: Vec<f32>,
    /// Transposed `[k_size, hc_hidden]` layout for contiguous SIMD depthwise conv1d.
    pub(crate) conv1d_t: Vec<f32>,
    pub(crate) layer_multipliers: Vec<i64>,
    pub(crate) ngram_heads_offsets: Vec<i64>,
    pub(crate) ngram_heads_vocab_sizes: Vec<i64>,
    pub(crate) ngram_shards: Vec<FileBf16Tensor>,
    pub(crate) rows_per_shard: usize,
    pub(crate) head_dim: usize,
    pub(crate) row_cache: SharedPleRowCache,
}

pub(crate) struct GatedDeltaNetWeights {
    pub(crate) in_proj_qkv: LinearWeight,
    pub(crate) in_proj_z: LinearWeight,
    pub(crate) in_proj_b: LinearWeight,
    pub(crate) in_proj_a: LinearWeight,
    pub(crate) conv1d: Vec<f32>,
    pub(crate) conv1d_soa: Vec<f32>,
    pub(crate) a_log: Vec<f32>,
    pub(crate) neg_exp_a: Vec<f32>,
    pub(crate) dt_bias: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    pub(crate) out_proj: LinearWeight,
}

pub(crate) struct QsaWeights {
    pub(crate) q_proj: LinearWeight,
    pub(crate) k_proj: LinearWeight,
    pub(crate) v_proj: LinearWeight,
    pub(crate) o_proj: LinearWeight,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) index_qk_proj: LinearWeight,
    pub(crate) index_q_norm: Vec<f32>,
    pub(crate) index_k_norm: Vec<f32>,
}

/// Expected number of unique active experts for `t_len` tokens with top-`k_exp` routing.
fn expected_active_experts(num_experts: usize, k_exp: usize, t_len: usize) -> f64 {
    if num_experts == 0 || k_exp == 0 || t_len == 0 {
        return 0.0;
    }
    let e = num_experts as f64;
    let k = k_exp.min(num_experts) as f64;
    e * (1.0 - (1.0 - k / e).powi(t_len as i32))
}

/// Whether `fused_tasks` is well balanced enough for single-dispatch fused MoE on `num_threads`.
pub(crate) fn is_fused_moe_balanced(fused_tasks: usize, num_threads: usize) -> bool {
    if num_threads <= 1 {
        return fused_tasks >= 1;
    }
    if fused_tasks >= 3 * num_threads {
        return true;
    }
    if fused_tasks >= 2 * num_threads {
        // Allow at most 25% wave-rounding slack.
        return fused_tasks.div_ceil(num_threads) * num_threads * 4 <= fused_tasks * 5;
    }
    false
}

/// Per-layer MoE fusion policy derived from the layer's expert count and host pool size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeLayerPolicy {
    pub(crate) min_t_len_for_fused: usize,
    pub(crate) num_threads: usize,
}

impl MoeLayerPolicy {
    pub(crate) fn for_layer(num_experts: usize, k_exp: usize, num_threads: usize) -> Self {
        let nt = num_threads.max(1);
        let min_t_len_for_fused = (1..=256usize)
            .find(|&t| {
                let e_exp = expected_active_experts(num_experts, k_exp, t);
                let mean_tok = (t * k_exp) as f64 / num_experts.max(1) as f64;
                let exp_chunks_per_active = if mean_tok <= 12.0 {
                    1.0
                } else {
                    (mean_tok / FUSED_MOE_MAX_TOK_PER_TASK as f64 + 0.5).max(1.0)
                };
                let expected_tasks = t.div_ceil(FUSED_MOE_MAX_TOK_PER_TASK)
                    + (e_exp * exp_chunks_per_active).round() as usize;
                is_fused_moe_balanced(expected_tasks, nt)
            })
            .unwrap_or(usize::MAX);
        Self {
            min_t_len_for_fused,
            num_threads: nt,
        }
    }
}

/// Checkpoint- and topology-driven dispatch profile computed once at model load time.
#[derive(Debug, Clone, Copy)]
pub struct ModelDispatchProfile {
    pub active_gdn_layers: usize,
    pub active_qsa_layers: usize,
    pub gdn_state_bytes_per_slot: usize,
    pub vcache_ccd0_max_slots: usize,
    pub vcache_split_max_slots: usize,
    pub vcache_ccd0_l3_bytes: usize,
    pub vcache_ccd1_l3_bytes: usize,
    pub min_num_experts: usize,
    pub max_num_experts: usize,
    pub avg_num_experts: f32,
    pub num_threads: usize,
    pub recommended_batch_slots: usize,
}

impl ModelDispatchProfile {
    #[allow(clippy::too_many_arguments)]
    fn compute(
        cfg: &Qwen4Config,
        layer_num_experts: &[usize],
        active_gdn_layers: usize,
        active_qsa_layers: usize,
        num_threads: usize,
        vcache_ccd0: bool,
        ccd0_l3_bytes: usize,
        ccd1_l3_bytes: usize,
    ) -> Self {
        let gdn_state_bytes_per_slot = active_gdn_layers
            * cfg.linear_num_value_heads
            * cfg.linear_key_head_dim
            * cfg.linear_value_head_dim
            * 4;
        let (vcache_ccd0_max_slots, vcache_split_max_slots) =
            if vcache_ccd0 && gdn_state_bytes_per_slot > 0 {
                if ccd0_l3_bytes > 0 {
                    let ccd0_slots =
                        ((ccd0_l3_bytes * 9 / 10) / gdn_state_bytes_per_slot).max(1);
                    let split_slots = ((ccd0_l3_bytes + ccd1_l3_bytes)
                        / gdn_state_bytes_per_slot)
                        .max(ccd0_slots);
                    (ccd0_slots, split_slots)
                } else {
                    (1, 2)
                }
            } else {
                (0, 0)
            };

        let (min_num_experts, max_num_experts, avg_num_experts, recommended_batch_slots) =
            if layer_num_experts.is_empty() {
                (0, 0, 0.0, 1)
            } else {
                let min_e = layer_num_experts.iter().copied().min().unwrap_or(0);
                let max_e = layer_num_experts.iter().copied().max().unwrap_or(0);
                let sum_e: usize = layer_num_experts.iter().sum();
                let avg_e = sum_e as f32 / layer_num_experts.len() as f32;
                let k_exp = cfg.num_experts_per_tok;
                let sat = (1..=128usize)
                    .find(|&s| {
                        let avg_frac = layer_num_experts
                            .iter()
                            .map(|&e| {
                                if e == 0 {
                                    0.0
                                } else {
                                    expected_active_experts(e, k_exp, s) / e as f64
                                }
                            })
                            .sum::<f64>()
                            / layer_num_experts.len() as f64;
                        avg_frac >= 0.90
                    })
                    .unwrap_or(128);
                (min_e, max_e, avg_e, sat)
            };

        Self {
            active_gdn_layers,
            active_qsa_layers,
            gdn_state_bytes_per_slot,
            vcache_ccd0_max_slots,
            vcache_split_max_slots,
            vcache_ccd0_l3_bytes: ccd0_l3_bytes,
            vcache_ccd1_l3_bytes: ccd1_l3_bytes,
            min_num_experts,
            max_num_experts,
            avg_num_experts,
            num_threads: num_threads.max(1),
            recommended_batch_slots,
        }
    }
}

pub(crate) struct MoeWeights {
    pub(crate) num_experts: usize,
    pub(crate) policy: MoeLayerPolicy,
    pub(crate) gate: LinearWeight,
    pub(crate) experts_gate_up: ExpertWeight,
    pub(crate) experts_down: ExpertWeight,
    pub(crate) shared_gate: LinearWeight,
    pub(crate) shared_up: LinearWeight,
    pub(crate) shared_down: LinearWeight,
    pub(crate) shared_expert_gate: Bf16Tensor,
}

pub(crate) enum LayerAttn {
    Linear(GatedDeltaNetWeights),
    Full(QsaWeights),
    None,
}

pub(crate) struct DecoderLayerWeights {
    pub(crate) ple: Option<PleWeights>,
    pub(crate) attn_hc: Option<HyperConnectionWeights>,
    pub(crate) attn: LayerAttn,
    pub(crate) mlp_hc: HyperConnectionWeights,
    pub(crate) mlp: MoeWeights,
}

/// Parse a `--vulkan-device` argument (`"0"`, `"auto"`, `"RADV"`, `"1,2"`, or `"all"`).
pub fn parse_vulkan_device_specs(raw: &str) -> Result<Vec<String>, InferError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(InferError::InvalidConfig(
            "--vulkan-device must not be empty".into(),
        ));
    }
    let mut specs = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if p.is_empty() {
            return Err(InferError::InvalidConfig(format!(
                "invalid --vulkan-device list '{raw}': empty entry"
            )));
        }
        specs.push(p.to_owned());
    }
    if specs.len() > 1 && specs.iter().any(|s| s.eq_ignore_ascii_case("all")) {
        return Err(InferError::InvalidConfig(
            "--vulkan-device 'all' cannot be combined with other devices".into(),
        ));
    }
    Ok(specs)
}

/// Execution backend selector for `Qwen4Model`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum InferenceBackend {
    #[default]
    Cpu,
    Vulkan {
        devices: Vec<String>,
    },
}

/// Inference model for Qwen4-MoE with zero-copy mmap CPU weights or GPU-resident Vulkan VRAM weights.
pub struct Qwen4Model {
    pub config: Qwen4Config,
    pub gen_config: GenerationConfig,
    pub(crate) embed_tokens: Bf16Tensor,
    pub(crate) layers: Vec<DecoderLayerWeights>,
    pub(crate) final_hc: HyperConnectionWeights,
    pub(crate) lm_head: LinearWeight,
    lm_head_index: Option<LmHeadTopkIndex>,
    pub(crate) kept_ids: Option<Vec<u32>>,
    pub(crate) global_to_local: Option<Vec<u32>>,
    pub(crate) rope_inv_freq: Vec<f32>,
    pub(crate) mtp: Option<crate::mtp::MtpLayer>,
    dispatch: ModelDispatchProfile,
    #[cfg(feature = "vulkan")]
    pub(crate) vulkan: Option<Arc<Mutex<crate::vulkan::VulkanEngine>>>,
}

const PLE_SHARED_CACHE_MAX_SLOTS: usize = 65_536;
const PLE_CACHE_SHARDS: usize = 64;

#[repr(C, align(64))]
struct CacheAlignedMutex(Mutex<()>);

struct PleCacheSlotMeta {
    seq: AtomicU64,
    tag: AtomicUsize,
}

/// Model-wide shared BF16 row cache for PLE n-gram embeddings.
///
/// Uses a lock-free atomic seqlock on reads (zero atomic writes or cache-line bouncing on hits
/// across worker threads) and sharded per-bucket write locks acquired only *after* `pread`
/// completes on a miss.
pub(crate) struct SharedPleRowCache {
    meta: Box<[PleCacheSlotMeta]>,
    data: Box<[AtomicU64]>,
    write_locks: Box<[CacheAlignedMutex]>,
    slot_mask: usize,
    direct_map: bool,
    head_dim: usize,
    row_bytes: usize,
    row_u64s: usize,
}

impl SharedPleRowCache {
    pub(crate) fn new(head_dim: usize, total_rows: usize) -> Self {
        let n_slots = total_rows
            .max(1)
            .next_power_of_two()
            .clamp(PLE_CACHE_SHARDS, PLE_SHARED_CACHE_MAX_SLOTS);
        Self::with_capacity(head_dim, n_slots, total_rows <= n_slots)
    }

    fn with_capacity(head_dim: usize, n_slots: usize, direct_map: bool) -> Self {
        debug_assert!(n_slots.is_power_of_two());
        let row_bytes = head_dim * 2;
        let row_u64s = row_bytes.div_ceil(8).max(1);
        let meta = (0..n_slots)
            .map(|_| PleCacheSlotMeta {
                seq: AtomicU64::new(0),
                tag: AtomicUsize::new(usize::MAX),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let data = (0..n_slots * row_u64s)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let write_locks = (0..PLE_CACHE_SHARDS)
            .map(|_| CacheAlignedMutex(Mutex::new(())))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            meta,
            data,
            write_locks,
            slot_mask: n_slots - 1,
            direct_map,
            head_dim,
            row_bytes,
            row_u64s,
        }
    }

    #[inline]
    fn slot_of(&self, global_row: usize) -> usize {
        if self.direct_map {
            global_row
        } else {
            (global_row ^ (global_row >> 17)) & self.slot_mask
        }
    }

    /// Lock-free advisory membership check used to skip OS prefetch hints for warm rows.
    #[inline]
    pub(crate) fn contains(&self, global_row: usize) -> bool {
        let meta = &self.meta[self.slot_of(global_row)];
        (meta.seq.load(Ordering::Relaxed) & 1) == 0 && meta.tag.load(Ordering::Relaxed) == global_row
    }

    /// Lock-free seqlock lookup decoding compact BF16 bytes into `dst` on hit.
    #[inline]
    pub(crate) fn try_get(&self, global_row: usize, dst: &mut [f32]) -> bool {
        let slot = self.slot_of(global_row);
        let meta = &self.meta[slot];
        let data_base = slot * self.row_u64s;
        if self.row_bytes <= 512 {
            let mut raw = [0u8; 512];
            for _ in 0..2 {
                let s1 = meta.seq.load(Ordering::Acquire);
                if (s1 & 1) != 0 {
                    continue;
                }
                if meta.tag.load(Ordering::Relaxed) != global_row {
                    return false;
                }
                for w in 0..self.row_u64s {
                    let b = self.data[data_base + w].load(Ordering::Relaxed).to_ne_bytes();
                    let start = w * 8;
                    let end = (start + 8).min(self.row_bytes);
                    raw[start..end].copy_from_slice(&b[..end - start]);
                }
                fence(Ordering::Acquire);
                if meta.seq.load(Ordering::Relaxed) == s1 {
                    decode_bf16_slice(&raw[..self.row_bytes], dst);
                    return true;
                }
            }
            return false;
        }
        let mut raw = vec![0u8; self.row_bytes];
        for _ in 0..2 {
            let s1 = meta.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                continue;
            }
            if meta.tag.load(Ordering::Relaxed) != global_row {
                return false;
            }
            for w in 0..self.row_u64s {
                let b = self.data[data_base + w].load(Ordering::Relaxed).to_ne_bytes();
                let start = w * 8;
                let end = (start + 8).min(self.row_bytes);
                raw[start..end].copy_from_slice(&b[..end - start]);
            }
            fence(Ordering::Acquire);
            if meta.seq.load(Ordering::Relaxed) == s1 {
                decode_bf16_slice(&raw, dst);
                return true;
            }
        }
        false
    }

    fn publish_raw(&self, global_row: usize, raw: &[u8]) {
        let slot = self.slot_of(global_row);
        let data_base = slot * self.row_u64s;
        let _guard = self.write_locks[slot & (PLE_CACHE_SHARDS - 1)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let meta = &self.meta[slot];
        let s = meta.seq.load(Ordering::Relaxed);
        meta.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        meta.tag.store(global_row, Ordering::Relaxed);
        for w in 0..self.row_u64s {
            let start = w * 8;
            let end = (start + 8).min(self.row_bytes);
            let mut b = [0u8; 8];
            b[..end - start].copy_from_slice(&raw[start..end]);
            self.data[data_base + w].store(u64::from_ne_bytes(b), Ordering::Relaxed);
        }
        meta.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Perform positional `pread` outside any lock, decode to `dst`, and publish BF16 bytes into cache.
    #[inline]
    pub(crate) fn load_and_cache(
        &self,
        global_row: usize,
        shard: &FileBf16Tensor,
        local_row: usize,
        dst: &mut [f32],
    ) {
        if self.row_bytes <= 512 {
            let mut raw = [0u8; 512];
            let raw_slice = &mut raw[..self.row_bytes];
            shard
                .read_row_bytes(local_row, self.head_dim, raw_slice)
                .expect("failed to pread PLE ngram shard row");
            decode_bf16_slice(raw_slice, dst);
            self.publish_raw(global_row, raw_slice);
        } else {
            let mut raw = vec![0u8; self.row_bytes];
            shard
                .read_row_bytes(local_row, self.head_dim, &mut raw)
                .expect("failed to pread PLE ngram shard row");
            decode_bf16_slice(&raw, dst);
            self.publish_raw(global_row, &raw);
        }
    }

    #[inline]
    pub(crate) fn get_or_load(
        &self,
        global_row: usize,
        shard: &FileBf16Tensor,
        local_row: usize,
        dst: &mut [f32],
    ) {
        if !self.try_get(global_row, dst) {
            self.load_and_cache(global_row, shard, local_row, dst);
        }
    }
}

pub(crate) struct PleState {
    pub(crate) hist: Vec<u32>,
    pub(crate) hist_len: usize,
    /// SoA ring buffer `[conv_state_len, hc_hidden]` with oldest slot at `conv_ring_head`.
    pub(crate) conv_state: Vec<f32>,
    pub(crate) conv_state_len: usize,
    pub(crate) conv_ring_head: usize,
}

const QSA_KV_PAGE_SHIFT: usize = 6;
const QSA_KV_PAGE_MASK: usize = QSA_KV_PAGE_TOKENS - 1;
const _: () = assert!(QSA_KV_PAGE_TOKENS == (1 << QSA_KV_PAGE_SHIFT));

/// Head-major paged FP16 KV cache storing fixed `[n_kv][QSA_KV_PAGE_TOKENS][head_dim]` pages.
/// Eliminates flat-vector reallocations on context growth, packs consecutive tokens per KV head
/// contiguously for L1d/L2 locality, and enables O(pages) copy-on-write sharing in `PrefixSnapshot`.
#[derive(Clone, Default)]
pub(crate) struct PagedKvCache {
    n_kv: usize,
    head_dim: usize,
    len: usize,
    pages: Vec<Arc<[u16]>>,
}

impl PagedKvCache {
    pub(crate) fn new(n_kv: usize, head_dim: usize) -> Self {
        Self {
            n_kv,
            head_dim,
            len: 0,
            pages: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn len_tokens(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn pages(&self) -> &[Arc<[u16]>] {
        &self.pages
    }

    #[inline]
    fn page_elems(&self) -> usize {
        self.n_kv * QSA_KV_PAGE_TOKENS * self.head_dim
    }

    #[inline]
    pub(crate) fn row_slice(&self, pos: usize, kvh: usize) -> &[u16] {
        debug_assert!(pos < self.len);
        debug_assert!(kvh < self.n_kv);
        let p = pos >> QSA_KV_PAGE_SHIFT;
        let in_p = pos & QSA_KV_PAGE_MASK;
        let off = (kvh * QSA_KV_PAGE_TOKENS + in_p) * self.head_dim;
        &self.pages[p][off..off + self.head_dim]
    }

    #[inline]
    fn make_page_mut(page: &mut Arc<[u16]>) -> &mut [u16] {
        if Arc::get_mut(page).is_none() {
            *page = Arc::from(&**page);
        }
        Arc::get_mut(page).expect("freshly cloned page is uniquely owned")
    }

    /// Ensure pages for `self.len .. self.len + n_new` exist and are uniquely owned (CoW only on
    /// touched pages), advance `self.len` by `n_new`, and return the starting token position.
    pub(crate) fn reserve_append(&mut self, n_new: usize) -> usize {
        let base = self.len;
        if n_new == 0 {
            return base;
        }
        let end = base + n_new;
        let first_p = base >> QSA_KV_PAGE_SHIFT;
        let last_p = (end - 1) >> QSA_KV_PAGE_SHIFT;
        let need_pages = last_p + 1;
        let pe = self.page_elems();
        while self.pages.len() < need_pages {
            self.pages.push(Arc::from(vec![0u16; pe]));
        }
        for page in &mut self.pages[first_p..=last_p] {
            let _ = Self::make_page_mut(page);
        }
        self.len = end;
        base
    }

    /// Reserve `n_new` token slots for concurrent per-token writes and return
    /// `(base_pos, first_page_idx, page_ptrs)` where `page_ptrs[p - first_page_idx]` is uniquely
    /// owned and writable for every page touched by `base_pos .. base_pos + n_new`.
    fn prepare_parallel_append(&mut self, n_new: usize) -> (usize, usize, Vec<SendU16MutPtr>) {
        let base = self.reserve_append(n_new);
        if n_new == 0 {
            return (base, 0, Vec::new());
        }
        let first_p = base >> QSA_KV_PAGE_SHIFT;
        let last_p = (base + n_new - 1) >> QSA_KV_PAGE_SHIFT;
        let mut ptrs = Vec::with_capacity(last_p - first_p + 1);
        for page in &mut self.pages[first_p..=last_p] {
            let slice = Arc::get_mut(page).expect("reserve_append ensured unique ownership");
            ptrs.push(SendU16MutPtr(slice.as_mut_ptr()));
        }
        (base, first_p, ptrs)
    }

    /// Write one KV head `kvh` at already-reserved `pos` from FP32 `src`.
    #[inline]
    pub(crate) fn write_head_f32(&mut self, pos: usize, kvh: usize, src: &[f32]) {
        debug_assert!(pos < self.len);
        debug_assert!(kvh < self.n_kv);
        debug_assert_eq!(src.len(), self.head_dim);
        let p = pos >> QSA_KV_PAGE_SHIFT;
        let in_p = pos & QSA_KV_PAGE_MASK;
        let off = (kvh * QSA_KV_PAGE_TOKENS + in_p) * self.head_dim;
        let page = Self::make_page_mut(&mut self.pages[p]);
        f32_slice_to_f16(src, &mut page[off..off + self.head_dim]);
    }

    /// Write all `n_kv` heads at already-reserved `pos` from interleaved `[n_kv * head_dim]` FP32 `src`.
    #[inline]
    pub(crate) fn write_all_heads_f32(&mut self, pos: usize, src: &[f32]) {
        debug_assert!(pos < self.len);
        debug_assert_eq!(src.len(), self.n_kv * self.head_dim);
        let p = pos >> QSA_KV_PAGE_SHIFT;
        let in_p = pos & QSA_KV_PAGE_MASK;
        let hd = self.head_dim;
        let n_kv = self.n_kv;
        let page = Self::make_page_mut(&mut self.pages[p]);
        for kvh in 0..n_kv {
            let off = (kvh * QSA_KV_PAGE_TOKENS + in_p) * hd;
            f32_slice_to_f16(&src[kvh * hd..(kvh + 1) * hd], &mut page[off..off + hd]);
        }
    }

    /// Reset length to `0`, retaining uniquely-owned pages for zero-alloc reuse and releasing shared pages.
    pub(crate) fn clear(&mut self) {
        self.len = 0;
        self.pages.retain(|p| Arc::strong_count(p) == 1);
    }

    /// Truncate logical token count in O(1), keeping uniquely-owned tail pages allocated for reuse.
    #[inline]
    pub(crate) fn truncate_tokens(&mut self, new_len: usize) {
        assert!(
            new_len <= self.len,
            "PagedKvCache::truncate_tokens({new_len}) > len {}",
            self.len
        );
        self.len = new_len;
    }

    /// O(pages) copy-on-write clone of only the active pages (`len.div_ceil(64)`).
    pub(crate) fn clone_active(&self) -> Self {
        let active_pages = self.len.div_ceil(QSA_KV_PAGE_TOKENS);
        Self {
            n_kv: self.n_kv,
            head_dim: self.head_dim,
            len: self.len,
            pages: self.pages[..active_pages].to_vec(),
        }
    }

    /// O(pages) copy-on-write clone into `dst`, reusing `dst.pages` vector capacity.
    pub(crate) fn clone_active_into(&self, dst: &mut Self) {
        let active_pages = self.len.div_ceil(QSA_KV_PAGE_TOKENS);
        dst.n_kv = self.n_kv;
        dst.head_dim = self.head_dim;
        dst.len = self.len;
        dst.pages.clear();
        dst.pages.extend(self.pages[..active_pages].iter().cloned());
    }

    /// Serialize to canonical token-major `[len, n_kv, head_dim]` layout for `DRSKKV01` files.
    pub(crate) fn to_token_major_vec(&self) -> Vec<u16> {
        let kv_out = self.n_kv * self.head_dim;
        let hd = self.head_dim;
        let mut flat = vec![0u16; self.len * kv_out];
        for t in 0..self.len {
            let p = t >> QSA_KV_PAGE_SHIFT;
            let in_p = t & QSA_KV_PAGE_MASK;
            let page = &self.pages[p];
            for kvh in 0..self.n_kv {
                let src_off = (kvh * QSA_KV_PAGE_TOKENS + in_p) * hd;
                let dst_off = t * kv_out + kvh * hd;
                flat[dst_off..dst_off + hd].copy_from_slice(&page[src_off..src_off + hd]);
            }
        }
        flat
    }

    /// Build head-major pages from canonical token-major `[n_tokens, n_kv, head_dim]` `DRSKKV01` data.
    pub(crate) fn from_token_major_slice(n_kv: usize, head_dim: usize, flat: &[u16]) -> Self {
        let kv_out = n_kv * head_dim;
        assert!(kv_out > 0 && flat.len().is_multiple_of(kv_out));
        let len = flat.len() / kv_out;
        let n_pages = len.div_ceil(QSA_KV_PAGE_TOKENS);
        let page_elems = n_kv * QSA_KV_PAGE_TOKENS * head_dim;
        let mut pages = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let mut buf = vec![0u16; page_elems];
            let t0 = p * QSA_KV_PAGE_TOKENS;
            let t1 = (t0 + QSA_KV_PAGE_TOKENS).min(len);
            for t in t0..t1 {
                let in_p = t - t0;
                for kvh in 0..n_kv {
                    let src_off = t * kv_out + kvh * head_dim;
                    let dst_off = (kvh * QSA_KV_PAGE_TOKENS + in_p) * head_dim;
                    buf[dst_off..dst_off + head_dim]
                        .copy_from_slice(&flat[src_off..src_off + head_dim]);
                }
            }
            pages.push(Arc::from(buf));
        }
        Self {
            n_kv,
            head_dim,
            len,
            pages,
        }
    }
}

pub(crate) enum AttnState {
    Linear {
        conv_state: Vec<f32>,
        recurrent_state: Vec<f32>,
    },
    Full {
        k_cache: PagedKvCache,
        v_cache: PagedKvCache,
        compressed_k: Vec<f32>,
        tail_k: Vec<f32>,
        tail_len: usize,
        tail_start_pos: usize,
    },
    None,
}

pub(crate) struct Scratch {
    pub(crate) h_buf: Vec<f32>,
    pub(crate) hc_norm_buf: Vec<f32>,
    pub(crate) hc_norm_rot_buf: Vec<f32>,
    pub(crate) hc_down_buf: Vec<f32>,
    pub(crate) hc_down_rot_buf: Vec<f32>,
    pub(crate) hc_inject_buf: Vec<f32>,
    pub(crate) mixed_buf: Vec<f32>,
    pub(crate) mixed_rot_buf: Vec<f32>,
    pub(crate) sub_out_buf: Vec<f32>,
    pub(crate) cos_buf: Vec<f32>,
    pub(crate) sin_buf: Vec<f32>,
    pub(crate) cos_g_buf: Vec<f32>,
    pub(crate) sin_g_buf: Vec<f32>,
    ple_emb_buf: Vec<f32>,
    ple_row_buf: Vec<usize>,
    ple_prefetched_layer: Option<usize>,
    ple_key_raw_buf: Vec<f32>,
    ple_key_norm_buf: Vec<f32>,
    ple_query_norm_buf: Vec<f32>,
    ple_val_buf: Vec<f32>,
    ple_gated_buf: Vec<f32>,
    ple_conv_in_buf: Vec<f32>,
    gdn_qkv_buf: Vec<f32>,
    gdn_z_buf: Vec<f32>,
    gdn_b_buf: Vec<f32>,
    gdn_a_buf: Vec<f32>,
    gdn_heads_out_buf: Vec<f32>,
    gdn_out_rot_buf: Vec<f32>,
    pub(crate) qsa_qg_buf: Vec<f32>,
    pub(crate) qsa_q_buf: Vec<f32>,
    pub(crate) qsa_gate_buf: Vec<f32>,
    pub(crate) qsa_k_buf: Vec<f32>,
    pub(crate) qsa_v_buf: Vec<f32>,
    pub(crate) qsa_iqk_buf: Vec<f32>,
    pub(crate) qsa_iq_buf: Vec<f32>,
    pub(crate) qsa_k_mean_buf: Vec<f32>,
    pub(crate) qsa_k_comp_buf: Vec<f32>,
    pub(crate) qsa_scores_buf: Vec<(f32, usize)>,
    pub(crate) qsa_sel_pos_buf: Vec<usize>,
    pub(crate) qsa_attn_scores_buf: Vec<f32>,
    pub(crate) qsa_attn_out_buf: Vec<f32>,
    pub(crate) qsa_out_rot_buf: Vec<f32>,
    qsa_split_m: Vec<f32>,
    qsa_split_l: Vec<f32>,
    qsa_split_acc: Vec<f32>,
    moe_router_buf: Vec<f32>,
    moe_topk_buf: Vec<(usize, f32)>,
    moe_sh_gate_buf: Vec<f32>,
    moe_sh_gate_rot_buf: Vec<f32>,
    moe_sh_up_buf: Vec<f32>,
    moe_sh_out_buf: Vec<f32>,
    moe_exp_gu_buf: Vec<f32>,
    moe_exp_out_buf: Vec<f32>,
    moe_x_act: QuantAct16,
}

struct PleCheckpoint {
    hist: Vec<u32>,
    hist_len: usize,
    conv_state: Vec<f32>,
    conv_ring_head: usize,
}

enum AttnCheckpoint {
    Linear {
        conv_state: Vec<f32>,
        recurrent_state: Vec<f32>,
    },
    Full {
        k_len: usize,
        v_len: usize,
        compressed_k_len: usize,
        tail_k: Vec<f32>,
        tail_len: usize,
        tail_start_pos: usize,
    },
    None,
}

/// Reusable snapshot of sequence state in [`DecodeCache`] for lossless speculative rollback.
#[derive(Default)]
pub struct DecodeCacheCheckpoint {
    pos: usize,
    fed_len: usize,
    ple_states: Vec<Option<PleCheckpoint>>,
    attn_states: Vec<AttnCheckpoint>,
    mtp: Option<crate::mtp::MtpCheckpoint>,
    #[cfg(feature = "vulkan")]
    gpu_ckpt: Option<crate::vulkan::GpuCheckpoint>,
}

enum AttnFullSnapshot {
    Linear {
        conv_state: Vec<f32>,
        recurrent_state: Vec<f32>,
    },
    Full {
        k_cache: PagedKvCache,
        v_cache: PagedKvCache,
        compressed_k: Vec<f32>,
        tail_k: Vec<f32>,
        tail_len: usize,
        tail_start_pos: usize,
    },
    None,
}

/// Full cross-slot snapshot of sequence state in [`DecodeCache`] (GDN, PLE, QSA KV/indexer, and
/// `fed_tokens`), used by cross-request prefix caching.
#[derive(Default)]
pub struct PrefixSnapshot {
    pos: usize,
    fed_tokens: Vec<u32>,
    ple_states: Vec<Option<PleCheckpoint>>,
    attn_states: Vec<AttnFullSnapshot>,
    mtp: Option<crate::mtp::MtpFullSnapshot>,
    #[cfg(feature = "vulkan")]
    gpu_snap: Option<crate::vulkan::GpuPrefixSnapshot>,
}

impl PrefixSnapshot {
    pub fn seq_len(&self) -> usize {
        self.pos
    }

    pub fn fed_tokens(&self) -> &[u32] {
        &self.fed_tokens
    }

    #[cfg(test)]
    pub(crate) fn from_fed_tokens_for_test(tokens: Vec<u32>) -> Self {
        let pos = tokens.len();
        Self {
            pos,
            fed_tokens: tokens,
            ple_states: Vec::new(),
            attn_states: Vec::new(),
            mtp: None,
            #[cfg(feature = "vulkan")]
            gpu_snap: None,
        }
    }
}

/// Incremental decode cache and reusable per-step scratch buffers.
pub struct DecodeCache {
    pub(crate) pos: usize,
    pub(crate) fed_tokens: Vec<u32>,
    pub(crate) ple_states: Vec<Option<PleState>>,
    pub(crate) attn_states: Vec<AttnState>,
    pub(crate) mtp: Option<crate::mtp::MtpCache>,
    pub(crate) moe_routing: MoeRoutingConfig,
    gdn_num_vh: usize,
    gdn_k_head_dim: usize,
    gdn_v_head_dim: usize,
    gdn_conv_dim: usize,
    gdn_conv_state_len: usize,
    pub(crate) scratch: Scratch,
    pub(crate) spec_scratch: Option<BatchScratch>,
    #[cfg(feature = "vulkan")]
    pub(crate) gpu_state: Option<crate::vulkan::GpuDecodeState>,
}

const KV_CACHE_MAGIC: &[u8; 8] = b"DRSKKV01";
const KV_CACHE_VERSION: u32 = 1;

fn write_u32(w: &mut impl Write, v: u32) -> Result<(), InferError> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_u64(w: &mut impl Write, v: u64) -> Result<(), InferError> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_u16_slice(w: &mut impl Write, s: &[u16]) -> Result<(), InferError> {
    write_u64(w, s.len() as u64)?;
    for &v in s {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn write_u32_slice(w: &mut impl Write, s: &[u32]) -> Result<(), InferError> {
    write_u64(w, s.len() as u64)?;
    for &v in s {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn write_f32_slice(w: &mut impl Write, s: &[f32]) -> Result<(), InferError> {
    write_u64(w, s.len() as u64)?;
    for &v in s {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

struct BoundedReader<R> {
    reader: R,
    remaining: u64,
}

impl<R: Read> BoundedReader<R> {
    fn new(reader: R, remaining: u64) -> Self {
        Self { reader, remaining }
    }

    fn read_exact_bounded(&mut self, buf: &mut [u8]) -> Result<(), InferError> {
        let len = buf.len() as u64;
        if len > self.remaining {
            return Err(InferError::InvalidConfig(
                "unexpected EOF in KV cache file".into(),
            ));
        }
        self.reader.read_exact(buf)?;
        self.remaining -= len;
        Ok(())
    }

    fn read_vec_bytes(&mut self, elem_size: u64, label: &str) -> Result<Vec<u8>, InferError> {
        let count = read_u64(self)?;
        let byte_len_u64 = count.checked_mul(elem_size).ok_or_else(|| {
            InferError::InvalidConfig(format!("KV cache {label} length overflow: {count}"))
        })?;
        if byte_len_u64 > self.remaining {
            return Err(InferError::InvalidConfig(format!(
                "KV cache {label} claims {byte_len_u64} bytes but only {} remain",
                self.remaining
            )));
        }
        let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
            InferError::InvalidConfig(format!("KV cache {label} length exceeds usize: {count}"))
        })?;
        let mut raw = vec![0u8; byte_len];
        self.read_exact_bounded(&mut raw)?;
        Ok(raw)
    }

    fn expect_eof(&mut self) -> Result<(), InferError> {
        if self.remaining != 0 {
            return Err(InferError::InvalidConfig(format!(
                "trailing bytes in KV cache file ({} bytes)",
                self.remaining
            )));
        }
        let mut probe = [0u8; 1];
        if self.reader.read(&mut probe)? != 0 {
            return Err(InferError::InvalidConfig(
                "trailing bytes in KV cache file".into(),
            ));
        }
        Ok(())
    }
}

fn read_u32(r: &mut BoundedReader<impl Read>) -> Result<u32, InferError> {
    let mut buf = [0u8; 4];
    r.read_exact_bounded(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut BoundedReader<impl Read>) -> Result<u64, InferError> {
    let mut buf = [0u8; 8];
    r.read_exact_bounded(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_u16_vec(r: &mut BoundedReader<impl Read>) -> Result<Vec<u16>, InferError> {
    let raw = r.read_vec_bytes(2, "u16 vec")?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect())
}

fn read_u32_vec(r: &mut BoundedReader<impl Read>) -> Result<Vec<u32>, InferError> {
    let raw = r.read_vec_bytes(4, "u32 vec")?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

fn read_f32_vec(r: &mut BoundedReader<impl Read>) -> Result<Vec<f32>, InferError> {
    let raw = r.read_vec_bytes(4, "f32 vec")?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

impl DecodeCache {
    pub fn seq_len(&self) -> usize {
        self.pos
    }

    pub fn fed_tokens(&self) -> &[u32] {
        &self.fed_tokens
    }

    pub fn moe_routing(&self) -> MoeRoutingConfig {
        self.moe_routing
    }

    /// Persist full KV, GDN recurrent/conv, PLE, and `fed_tokens` state to a binary file on disk.
    pub fn save_to_file(&self, path: &Path) -> Result<(), InferError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(KV_CACHE_MAGIC)?;
        write_u32(&mut w, KV_CACHE_VERSION)?;
        write_u64(&mut w, self.pos as u64)?;
        write_u32_slice(&mut w, &self.fed_tokens)?;

        write_u64(&mut w, self.ple_states.len() as u64)?;
        for ple_opt in &self.ple_states {
            match ple_opt {
                None => w.write_all(&[0u8])?,
                Some(ple) => {
                    w.write_all(&[1u8])?;
                    write_u64(&mut w, ple.hist_len as u64)?;
                    write_u32_slice(&mut w, &ple.hist)?;
                    // Serialize in canonical AoS `[hc_hidden, state_len]` order (oldest -> newest)
                    // so `DRSKKV01` files stay bit-for-bit backward compatible.
                    if ple.conv_state_len == 0 {
                        write_f32_slice(&mut w, &[])?;
                    } else {
                        let sl = ple.conv_state_len;
                        let hc_hidden = ple.conv_state.len() / sl;
                        let mut aos = vec![0.0_f32; ple.conv_state.len()];
                        for s in 0..sl {
                            let ring_slot = (ple.conv_ring_head + s) % sl;
                            let src = &ple.conv_state[ring_slot * hc_hidden..(ring_slot + 1) * hc_hidden];
                            for ch in 0..hc_hidden {
                                aos[ch * sl + s] = src[ch];
                            }
                        }
                        write_f32_slice(&mut w, &aos)?;
                    }
                }
            }
        }

        write_u64(&mut w, self.attn_states.len() as u64)?;
        let gdn_tiled = gdn_uses_tiled_state(self.gdn_k_head_dim, self.gdn_v_head_dim);
        for attn in &self.attn_states {
            match attn {
                AttnState::Linear {
                    conv_state,
                    recurrent_state,
                } => {
                    w.write_all(&[0u8])?;
                    let conv_aos =
                        gdn_conv_soa_to_aos(conv_state, self.gdn_conv_dim, self.gdn_conv_state_len);
                    write_f32_slice(&mut w, &conv_aos)?;
                    if gdn_tiled {
                        let rec_rm =
                            gdn_state_tiled_to_row_major_128(recurrent_state, self.gdn_num_vh);
                        write_f32_slice(&mut w, &rec_rm)?;
                    } else {
                        write_f32_slice(&mut w, recurrent_state)?;
                    }
                }
                AttnState::Full {
                    k_cache,
                    v_cache,
                    compressed_k,
                    tail_k,
                    tail_len,
                    tail_start_pos,
                } => {
                    w.write_all(&[1u8])?;
                    // Serialize in canonical token-major `[pos, n_kv, head_dim]` order so
                    // `DRSKKV01` files stay bit-for-bit backward compatible.
                    let k_flat = k_cache.to_token_major_vec();
                    let v_flat = v_cache.to_token_major_vec();
                    write_u16_slice(&mut w, &k_flat)?;
                    write_u16_slice(&mut w, &v_flat)?;
                    write_f32_slice(&mut w, compressed_k)?;
                    write_f32_slice(&mut w, tail_k)?;
                    write_u64(&mut w, *tail_len as u64)?;
                    write_u64(&mut w, *tail_start_pos as u64)?;
                }
                AttnState::None => {
                    w.write_all(&[2u8])?;
                }
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Reset all sequence state while keeping allocated buffers for reuse.
    pub fn reset(&mut self, eos_token_id: u32) {
        self.pos = 0;
        self.fed_tokens.clear();
        for ple in self.ple_states.iter_mut().flatten() {
            ple.hist.fill(eos_token_id);
            ple.hist_len = 0;
            ple.conv_state.fill(0.0);
            ple.conv_ring_head = 0;
        }
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = self.gpu_state.as_mut() {
            gpu.reset();
            return;
        }
        for attn in &mut self.attn_states {
            match attn {
                AttnState::Linear {
                    conv_state,
                    recurrent_state,
                } => {
                    conv_state.fill(0.0);
                    recurrent_state.fill(0.0);
                }
                AttnState::Full {
                    k_cache,
                    v_cache,
                    compressed_k,
                    tail_k,
                    tail_len,
                    tail_start_pos,
                } => {
                    k_cache.clear();
                    v_cache.clear();
                    compressed_k.clear();
                    tail_k.fill(0.0);
                    *tail_len = 0;
                    *tail_start_pos = 0;
                }
                AttnState::None => {}
            }
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.reset();
        }
    }

    /// Save the current sequence state into `out`, reusing existing vector capacities.
    pub fn save_checkpoint(&self, out: &mut DecodeCacheCheckpoint) {
        out.pos = self.pos;
        out.fed_len = self.fed_tokens.len();

        out.ple_states.resize_with(self.ple_states.len(), || None);
        for (dst, src) in out.ple_states.iter_mut().zip(self.ple_states.iter()) {
            match src {
                None => *dst = None,
                Some(ple) => {
                    if let Some(cp) = dst {
                        cp.hist.clone_from(&ple.hist);
                        cp.hist_len = ple.hist_len;
                        cp.conv_state.clone_from(&ple.conv_state);
                        cp.conv_ring_head = ple.conv_ring_head;
                    } else {
                        *dst = Some(PleCheckpoint {
                            hist: ple.hist.clone(),
                            hist_len: ple.hist_len,
                            conv_state: ple.conv_state.clone(),
                            conv_ring_head: ple.conv_ring_head,
                        });
                    }
                }
            }
        }

        #[cfg(feature = "vulkan")]
        if let Some(gpu) = self.gpu_state.as_ref() {
            let gckpt = out.gpu_ckpt.get_or_insert_with(Default::default);
            gpu.save_checkpoint(gckpt);
            return;
        }

        out.attn_states
            .resize_with(self.attn_states.len(), || AttnCheckpoint::None);
        let src_states = &self.attn_states;
        pool::par_chunks_mut(&mut out.attn_states, 1, |i, dst_slice| {
            let dst = &mut dst_slice[0];
            let src = &src_states[i];
            match src {
                AttnState::Linear {
                    conv_state,
                    recurrent_state,
                } => {
                    if let AttnCheckpoint::Linear {
                        conv_state: dst_conv,
                        recurrent_state: dst_rec,
                    } = dst
                    {
                        dst_conv.clone_from(conv_state);
                        dst_rec.clone_from(recurrent_state);
                    } else {
                        *dst = AttnCheckpoint::Linear {
                            conv_state: conv_state.clone(),
                            recurrent_state: recurrent_state.clone(),
                        };
                    }
                }
                AttnState::Full {
                    k_cache,
                    v_cache,
                    compressed_k,
                    tail_k,
                    tail_len,
                    tail_start_pos,
                } => {
                    if let AttnCheckpoint::Full {
                        k_len,
                        v_len,
                        compressed_k_len,
                        tail_k: dst_tail,
                        tail_len: dst_tail_len,
                        tail_start_pos: dst_tail_start,
                    } = dst
                    {
                        *k_len = k_cache.len_tokens();
                        *v_len = v_cache.len_tokens();
                        *compressed_k_len = compressed_k.len();
                        dst_tail.clone_from(tail_k);
                        *dst_tail_len = *tail_len;
                        *dst_tail_start = *tail_start_pos;
                    } else {
                        *dst = AttnCheckpoint::Full {
                            k_len: k_cache.len_tokens(),
                            v_len: v_cache.len_tokens(),
                            compressed_k_len: compressed_k.len(),
                            tail_k: tail_k.clone(),
                            tail_len: *tail_len,
                            tail_start_pos: *tail_start_pos,
                        };
                    }
                }
                AttnState::None => *dst = AttnCheckpoint::None,
            }
        });
        match self.mtp.as_ref() {
            Some(mtp) => mtp.save_checkpoint(&mut out.mtp),
            None => out.mtp = None,
        }
    }

    /// Restore sequence state from a [`DecodeCacheCheckpoint`] previously captured from this cache.
    pub fn restore_checkpoint(&mut self, ckpt: &DecodeCacheCheckpoint) {
        self.pos = ckpt.pos;
        self.fed_tokens.truncate(ckpt.fed_len);
        assert_eq!(self.ple_states.len(), ckpt.ple_states.len());
        for (dst, src) in self.ple_states.iter_mut().zip(ckpt.ple_states.iter()) {
            if let (Some(ple), Some(cp)) = (dst.as_mut(), src.as_ref()) {
                ple.hist.clone_from(&cp.hist);
                ple.hist_len = cp.hist_len;
                ple.conv_state.clone_from(&cp.conv_state);
                ple.conv_ring_head = cp.conv_ring_head;
            }
        }
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = self.gpu_state.as_mut() {
            gpu.restore_checkpoint(ckpt.gpu_ckpt.as_ref().expect("gpu_ckpt missing"));
            return;
        }
        assert_eq!(self.attn_states.len(), ckpt.attn_states.len());
        let src_states = &ckpt.attn_states;
        pool::par_chunks_mut(&mut self.attn_states, 1, |i, dst_slice| {
            let dst = &mut dst_slice[0];
            let src = &src_states[i];
            match (dst, src) {
                (
                    AttnState::Linear {
                        conv_state,
                        recurrent_state,
                    },
                    AttnCheckpoint::Linear {
                        conv_state: src_conv,
                        recurrent_state: src_rec,
                    },
                ) => {
                    conv_state.clone_from(src_conv);
                    recurrent_state.clone_from(src_rec);
                }
                (
                    AttnState::Full {
                        k_cache,
                        v_cache,
                        compressed_k,
                        tail_k,
                        tail_len,
                        tail_start_pos,
                    },
                    AttnCheckpoint::Full {
                        k_len,
                        v_len,
                        compressed_k_len,
                        tail_k: src_tail,
                        tail_len: src_tail_len,
                        tail_start_pos: src_tail_start,
                    },
                ) => {
                    k_cache.truncate_tokens(*k_len);
                    v_cache.truncate_tokens(*v_len);
                    compressed_k.truncate(*compressed_k_len);
                    tail_k.clone_from(src_tail);
                    *tail_len = *src_tail_len;
                    *tail_start_pos = *src_tail_start;
                }
                (AttnState::None, AttnCheckpoint::None) => {}
                _ => unreachable!("checkpoint layer type mismatch"),
            }
        });
        if let Some(mtp) = self.mtp.as_mut() {
            match ckpt.mtp.as_ref() {
                Some(cp) => mtp.restore_checkpoint(cp),
                None => mtp.reset(),
            }
        }
    }

    /// Restore sequence state in O(1) by swapping state buffers with `ckpt` (consuming the checkpoint snapshot).
    pub fn restore_checkpoint_swap(&mut self, ckpt: &mut DecodeCacheCheckpoint) {
        self.pos = ckpt.pos;
        self.fed_tokens.truncate(ckpt.fed_len);
        assert_eq!(self.ple_states.len(), ckpt.ple_states.len());
        for (dst, src) in self.ple_states.iter_mut().zip(ckpt.ple_states.iter_mut()) {
            if let (Some(ple), Some(cp)) = (dst.as_mut(), src.as_mut()) {
                std::mem::swap(&mut ple.hist, &mut cp.hist);
                ple.hist_len = cp.hist_len;
                std::mem::swap(&mut ple.conv_state, &mut cp.conv_state);
                ple.conv_ring_head = cp.conv_ring_head;
            }
        }
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = self.gpu_state.as_mut() {
            gpu.restore_checkpoint(ckpt.gpu_ckpt.as_ref().expect("gpu_ckpt missing"));
            return;
        }
        assert_eq!(self.attn_states.len(), ckpt.attn_states.len());
        for (dst, src) in self.attn_states.iter_mut().zip(ckpt.attn_states.iter_mut()) {
            match (dst, src) {
                (
                    AttnState::Linear {
                        conv_state,
                        recurrent_state,
                    },
                    AttnCheckpoint::Linear {
                        conv_state: src_conv,
                        recurrent_state: src_rec,
                    },
                ) => {
                    std::mem::swap(conv_state, src_conv);
                    std::mem::swap(recurrent_state, src_rec);
                }
                (
                    AttnState::Full {
                        k_cache,
                        v_cache,
                        compressed_k,
                        tail_k,
                        tail_len,
                        tail_start_pos,
                    },
                    AttnCheckpoint::Full {
                        k_len,
                        v_len,
                        compressed_k_len,
                        tail_k: src_tail,
                        tail_len: src_tail_len,
                        tail_start_pos: src_tail_start,
                    },
                ) => {
                    k_cache.truncate_tokens(*k_len);
                    v_cache.truncate_tokens(*v_len);
                    compressed_k.truncate(*compressed_k_len);
                    std::mem::swap(tail_k, src_tail);
                    *tail_len = *src_tail_len;
                    *tail_start_pos = *src_tail_start;
                }
                (AttnState::None, AttnCheckpoint::None) => {}
                _ => unreachable!("checkpoint layer type mismatch"),
            }
        }
        if let Some(mtp) = self.mtp.as_mut() {
            match ckpt.mtp.as_mut() {
                Some(cp) => mtp.restore_checkpoint_swap(cp),
                None => mtp.reset(),
            }
        }
    }

    /// Capture a complete cross-slot snapshot (GDN, PLE, QSA KV/indexer, and `fed_tokens`) into
    /// `out`, reusing existing allocations and parallelizing per-layer copies across threads.
    pub fn save_full_snapshot(&self, out: &mut PrefixSnapshot) {
        out.pos = self.pos;
        out.fed_tokens.clone_from(&self.fed_tokens);

        out.ple_states.resize_with(self.ple_states.len(), || None);
        for (dst, src) in out.ple_states.iter_mut().zip(self.ple_states.iter()) {
            match src {
                None => *dst = None,
                Some(ple) => {
                    if let Some(cp) = dst {
                        cp.hist.clone_from(&ple.hist);
                        cp.hist_len = ple.hist_len;
                        cp.conv_state.clone_from(&ple.conv_state);
                        cp.conv_ring_head = ple.conv_ring_head;
                    } else {
                        *dst = Some(PleCheckpoint {
                            hist: ple.hist.clone(),
                            hist_len: ple.hist_len,
                            conv_state: ple.conv_state.clone(),
                            conv_ring_head: ple.conv_ring_head,
                        });
                    }
                }
            }
        }

        #[cfg(feature = "vulkan")]
        if let Some(gpu) = self.gpu_state.as_ref() {
            let gsnap = out.gpu_snap.get_or_insert_with(Default::default);
            gpu.save_full_snapshot(gsnap);
            return;
        }

        out.attn_states
            .resize_with(self.attn_states.len(), || AttnFullSnapshot::None);
        let src_states = &self.attn_states;
        pool::par_chunks_mut(&mut out.attn_states, 1, |i, dst_slice| {
            let dst = &mut dst_slice[0];
            match &src_states[i] {
                AttnState::Linear {
                    conv_state,
                    recurrent_state,
                } => {
                    if let AttnFullSnapshot::Linear {
                        conv_state: dst_conv,
                        recurrent_state: dst_rec,
                    } = dst
                    {
                        dst_conv.clone_from(conv_state);
                        dst_rec.clone_from(recurrent_state);
                    } else {
                        *dst = AttnFullSnapshot::Linear {
                            conv_state: conv_state.clone(),
                            recurrent_state: recurrent_state.clone(),
                        };
                    }
                }
                AttnState::Full {
                    k_cache,
                    v_cache,
                    compressed_k,
                    tail_k,
                    tail_len,
                    tail_start_pos,
                } => {
                    if let AttnFullSnapshot::Full {
                        k_cache: dst_k,
                        v_cache: dst_v,
                        compressed_k: dst_comp,
                        tail_k: dst_tail,
                        tail_len: dst_tail_len,
                        tail_start_pos: dst_tail_start,
                    } = dst
                    {
                        k_cache.clone_active_into(dst_k);
                        v_cache.clone_active_into(dst_v);
                        dst_comp.clone_from(compressed_k);
                        dst_tail.clone_from(tail_k);
                        *dst_tail_len = *tail_len;
                        *dst_tail_start = *tail_start_pos;
                    } else {
                        *dst = AttnFullSnapshot::Full {
                            k_cache: k_cache.clone_active(),
                            v_cache: v_cache.clone_active(),
                            compressed_k: compressed_k.clone(),
                            tail_k: tail_k.clone(),
                            tail_len: *tail_len,
                            tail_start_pos: *tail_start_pos,
                        };
                    }
                }
                AttnState::None => *dst = AttnFullSnapshot::None,
            }
        });
        match self.mtp.as_ref() {
            Some(mtp) => mtp.save_full_snapshot(&mut out.mtp),
            None => out.mtp = None,
        }
    }

    /// Restore a complete cross-slot [`PrefixSnapshot`] into this cache, recycling existing
    /// vector allocations and parallelizing per-layer copies across threads.
    pub fn restore_full_snapshot(&mut self, snap: &PrefixSnapshot) {
        self.pos = snap.pos;
        self.fed_tokens.clone_from(&snap.fed_tokens);
        assert_eq!(self.ple_states.len(), snap.ple_states.len());
        for (dst, src) in self.ple_states.iter_mut().zip(snap.ple_states.iter()) {
            match (dst.as_mut(), src.as_ref()) {
                (Some(ple), Some(cp)) => {
                    ple.hist.clone_from(&cp.hist);
                    ple.hist_len = cp.hist_len;
                    ple.conv_state.clone_from(&cp.conv_state);
                    ple.conv_ring_head = cp.conv_ring_head;
                }
                (None, None) => {}
                _ => unreachable!("prefix snapshot PLE layer mismatch"),
            }
        }
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = self.gpu_state.as_mut() {
            gpu.restore_full_snapshot(snap.gpu_snap.as_ref().expect("gpu_snap missing"));
            return;
        }
        assert_eq!(self.attn_states.len(), snap.attn_states.len());
        let src_states = &snap.attn_states;
        pool::par_chunks_mut(&mut self.attn_states, 1, |i, dst_slice| {
            let dst = &mut dst_slice[0];
            match (dst, &src_states[i]) {
                (
                    AttnState::Linear {
                        conv_state,
                        recurrent_state,
                    },
                    AttnFullSnapshot::Linear {
                        conv_state: src_conv,
                        recurrent_state: src_rec,
                    },
                ) => {
                    conv_state.clone_from(src_conv);
                    recurrent_state.clone_from(src_rec);
                }
                (
                    AttnState::Full {
                        k_cache,
                        v_cache,
                        compressed_k,
                        tail_k,
                        tail_len,
                        tail_start_pos,
                    },
                    AttnFullSnapshot::Full {
                        k_cache: src_k,
                        v_cache: src_v,
                        compressed_k: src_comp,
                        tail_k: src_tail,
                        tail_len: src_tail_len,
                        tail_start_pos: src_tail_start,
                    },
                ) => {
                    src_k.clone_active_into(k_cache);
                    src_v.clone_active_into(v_cache);
                    compressed_k.clone_from(src_comp);
                    tail_k.clone_from(src_tail);
                    *tail_len = *src_tail_len;
                    *tail_start_pos = *src_tail_start;
                }
                (AttnState::None, AttnFullSnapshot::None) => {}
                _ => unreachable!("prefix snapshot layer type mismatch"),
            }
        });
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.restore_full_snapshot(snap.mtp.as_ref());
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum W8R16LoadMode<'a> {
    Disabled,
    RepackInMemory,
    Sidecar(&'a W8R16Sidecar),
}

#[derive(Clone, Copy)]
pub(crate) enum FwhtW8RcLoadMode<'a> {
    Disabled,
    RepackInMemory,
    Sidecar(&'a FwhtW8RcSidecar),
}

fn is_model_tensor(name: &str) -> bool {
    name == "lm_head.weight"
        || name == "lm_head.weight.w8_g64"
        || name == "lm_head.weight.fwht_w8_rc"
        || name == "lm_head.weight.fwht_w8_rc.row_scale"
        || name == "lm_head.weight.fwht_w8_rc.col_scale"
        || name == "lm_head.kept_ids"
        || name.starts_with("model.language_model.")
        || name.starts_with("quant.")
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_linear_weight(
    store: &mut SafetensorsStore,
    name: &str,
    rows: usize,
    cols: usize,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
    w8_mode: W8R16LoadMode<'_>,
    rc_mode: FwhtW8RcLoadMode<'_>,
) -> Result<LinearWeight, InferError> {
    let rc_name = format!("{name}.fwht_w8_rc");
    let has_rc_sidecar = matches!(rc_mode, FwhtW8RcLoadMode::Sidecar(sc) if sc.contains(&rc_name));
    if has_rc_sidecar || store.contains(&rc_name) {
        if cols == 0 || !cols.is_power_of_two() || !cols.is_multiple_of(FWHT_W8_RC_K_STEP) {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {rc_name}: cols={cols} must be power of 2 and multiple of {FWHT_W8_RC_K_STEP}"
            )));
        }
        let rs_raw = store.bf16_tensor(&format!("{rc_name}.row_scale"), &[rows])?;
        let cs_raw = store.bf16_tensor(&format!("{rc_name}.col_scale"), &[cols])?;
        let row_scales = pad_fwht_w8_rc_row_scales(rs_raw.bytes(), 1, rows);
        let col_scales = decode_fwht_w8_rc_col_scales(cs_raw.bytes(), 1, cols);
        return match rc_mode {
            FwhtW8RcLoadMode::Sidecar(sidecar) if sidecar.contains(&rc_name) => {
                let buf = sidecar.vnni_buf(&rc_name, 1, rows, cols)?;
                Ok(LinearWeight::from_fwht_w8_rc_vnni(
                    buf, row_scales, col_scales, rows, cols,
                ))
            }
            FwhtW8RcLoadMode::RepackInMemory => {
                let data = store.take_i8_tensor(&rc_name, &[rows, cols])?;
                Ok(LinearWeight::from_fwht_w8_rc_i8(
                    data, row_scales, col_scales, rows, cols,
                ))
            }
            _ => {
                let data = store.i8_tensor(&rc_name, &[rows, cols])?;
                Ok(LinearWeight::from_fwht_w8_rc_raw_i8(
                    data, row_scales, col_scales, rows, cols,
                ))
            }
        };
    }
    let reg_name = format!("{name}.fwht_reg_d4_g32");
    if store.contains(&reg_name) {
        if !cols.is_power_of_two() || !cols.is_multiple_of(FWHT_REG_D4_SUPER_BLOCK) {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {reg_name}: cols={cols} must be power of 2 and multiple of {FWHT_REG_D4_SUPER_BLOCK}"
            )));
        }
        let codebook = reg_cb.cloned().ok_or_else(|| {
            InferError::InvalidWeights(format!(
                "tensor {reg_name} requires quant.fwht_reg_d4_k256.c_i8 codebook"
            ))
        })?;
        let data = store.u8_tensor(&reg_name, &[rows, fwht_reg_d4_row_bytes(cols)])?;
        return Ok(LinearWeight::FwhtRegD4G32 {
            data,
            rows,
            cols,
            codebook,
        });
    }
    let w8_name = format!("{name}.w8_g64");
    match w8_mode {
        W8R16LoadMode::Sidecar(sidecar) if sidecar.contains(&w8_name) => {
            if !cols.is_multiple_of(W8_GROUP) {
                return Err(InferError::ShapeMismatch(format!(
                    "tensor {w8_name}: cols={cols} must be a multiple of {W8_GROUP}"
                )));
            }
            let r16 = sidecar.w8r16_buf(&w8_name, 1, rows, cols)?;
            return Ok(LinearWeight::from_w8_r16(r16, rows, cols));
        }
        _ if store.contains(&w8_name) => {
            if !cols.is_multiple_of(W8_GROUP) {
                return Err(InferError::ShapeMismatch(format!(
                    "tensor {w8_name}: cols={cols} must be a multiple of {W8_GROUP}"
                )));
            }
            if matches!(w8_mode, W8R16LoadMode::RepackInMemory) {
                let data = store.take_u8_tensor(&w8_name, &[rows, w8_row_bytes(cols)])?;
                return Ok(LinearWeight::from_w8_g64(data, rows, cols));
            }
            let data = store.u8_tensor(&w8_name, &[rows, w8_row_bytes(cols)])?;
            return Ok(LinearWeight::W8G64 { data, rows, cols });
        }
        _ => {}
    }
    let w4_name = format!("{name}.fwht_w4_g64");
    if store.contains(&w4_name) {
        if !cols.is_power_of_two() || !cols.is_multiple_of(FWHT_W4_GROUP) {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {w4_name}: cols={cols} must be power of 2 and multiple of {FWHT_W4_GROUP}"
            )));
        }
        let data = store.u8_tensor(&w4_name, &[rows, fwht_w4_row_bytes(cols)])?;
        return Ok(LinearWeight::FwhtW4G64 { data, rows, cols });
    }
    Ok(LinearWeight::Bf16(store.bf16_tensor(name, &[rows, cols])?))
}

#[allow(clippy::too_many_arguments)]
fn load_expert_weight(
    store: &mut SafetensorsStore,
    name: &str,
    num_experts: usize,
    rows: usize,
    cols: usize,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
    w8_mode: W8R16LoadMode<'_>,
    rc_mode: FwhtW8RcLoadMode<'_>,
) -> Result<ExpertWeight, InferError> {
    let rc_name = format!("{name}.fwht_w8_rc");
    let has_rc_sidecar = matches!(rc_mode, FwhtW8RcLoadMode::Sidecar(sc) if sc.contains(&rc_name));
    if has_rc_sidecar || store.contains(&rc_name) {
        if cols == 0 || !cols.is_power_of_two() || !cols.is_multiple_of(FWHT_W8_RC_K_STEP) {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {rc_name}: cols={cols} must be power of 2 and multiple of {FWHT_W8_RC_K_STEP}"
            )));
        }
        let rs_raw = store.bf16_tensor(&format!("{rc_name}.row_scale"), &[num_experts, rows])?;
        let cs_raw = store.bf16_tensor(&format!("{rc_name}.col_scale"), &[num_experts, cols])?;
        let row_scales = pad_fwht_w8_rc_row_scales(rs_raw.bytes(), num_experts, rows);
        let col_scales = decode_fwht_w8_rc_col_scales(cs_raw.bytes(), num_experts, cols);
        return match rc_mode {
            FwhtW8RcLoadMode::Sidecar(sidecar) if sidecar.contains(&rc_name) => {
                let buf = sidecar.vnni_buf(&rc_name, num_experts, rows, cols)?;
                Ok(ExpertWeight::from_fwht_w8_rc_vnni(
                    buf,
                    row_scales,
                    col_scales,
                    num_experts,
                    rows,
                    cols,
                ))
            }
            FwhtW8RcLoadMode::RepackInMemory => {
                let data = store.take_i8_tensor(&rc_name, &[num_experts, rows, cols])?;
                Ok(ExpertWeight::from_fwht_w8_rc_i8(
                    data,
                    row_scales,
                    col_scales,
                    num_experts,
                    rows,
                    cols,
                ))
            }
            _ => {
                let data = store.i8_tensor(&rc_name, &[num_experts, rows, cols])?;
                Ok(ExpertWeight::from_fwht_w8_rc_raw_i8(
                    data,
                    row_scales,
                    col_scales,
                    num_experts,
                    rows,
                    cols,
                ))
            }
        };
    }
    let reg_name = format!("{name}.fwht_reg_d4_g32");
    if store.contains(&reg_name) {
        if !cols.is_power_of_two() || !cols.is_multiple_of(FWHT_REG_D4_SUPER_BLOCK) {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {reg_name}: cols={cols} must be power of 2 and multiple of {FWHT_REG_D4_SUPER_BLOCK}"
            )));
        }
        let codebook = reg_cb.cloned().ok_or_else(|| {
            InferError::InvalidWeights(format!(
                "tensor {reg_name} requires quant.fwht_reg_d4_k256.c_i8 codebook"
            ))
        })?;
        let data =
            store.u8_tensor(&reg_name, &[num_experts, rows, fwht_reg_d4_row_bytes(cols)])?;
        return Ok(ExpertWeight::FwhtRegD4G32 {
            data,
            num_experts,
            rows,
            cols,
            codebook,
        });
    }
    let w8_name = format!("{name}.w8_g64");
    match w8_mode {
        W8R16LoadMode::Sidecar(sidecar) if sidecar.contains(&w8_name) => {
            if !cols.is_multiple_of(W8_GROUP) {
                return Err(InferError::ShapeMismatch(format!(
                    "tensor {w8_name}: cols={cols} must be a multiple of {W8_GROUP}"
                )));
            }
            let r16 = sidecar.w8r16_buf(&w8_name, num_experts, rows, cols)?;
            return Ok(ExpertWeight::from_w8_r16(r16, num_experts, rows, cols));
        }
        _ if store.contains(&w8_name) => {
            if !cols.is_multiple_of(W8_GROUP) {
                return Err(InferError::ShapeMismatch(format!(
                    "tensor {w8_name}: cols={cols} must be a multiple of {W8_GROUP}"
                )));
            }
            if matches!(w8_mode, W8R16LoadMode::RepackInMemory) {
                let data =
                    store.take_u8_tensor(&w8_name, &[num_experts, rows, w8_row_bytes(cols)])?;
                return Ok(ExpertWeight::from_w8_g64(data, num_experts, rows, cols));
            }
            let data = store.u8_tensor(&w8_name, &[num_experts, rows, w8_row_bytes(cols)])?;
            return Ok(ExpertWeight::W8G64 {
                data,
                num_experts,
                rows,
                cols,
            });
        }
        _ => {}
    }
    let w4_name = format!("{name}.fwht_w4_g64");
    if store.contains(&w4_name) {
        if !cols.is_power_of_two() || !cols.is_multiple_of(FWHT_W4_GROUP) {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {w4_name}: cols={cols} must be power of 2 and multiple of {FWHT_W4_GROUP}"
            )));
        }
        let data = store.u8_tensor(&w4_name, &[num_experts, rows, fwht_w4_row_bytes(cols)])?;
        return Ok(ExpertWeight::FwhtW4G64 {
            data,
            num_experts,
            rows,
            cols,
        });
    }
    Ok(ExpertWeight::Bf16(
        store.bf16_tensor(name, &[num_experts, rows, cols])?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_hc_weights(
    store: &mut SafetensorsStore,
    prefix: &str,
    cfg: &Qwen4Config,
    use_combine: bool,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
    w8_mode: W8R16LoadMode<'_>,
    rc_mode: FwhtW8RcLoadMode<'_>,
) -> Result<HyperConnectionWeights, InferError> {
    let hc_hidden = cfg.hc_count * cfg.hidden_size;
    let hc_norm = store
        .bf16_tensor(&format!("{prefix}.hc_norm.weight"), &[hc_hidden])?
        .to_f32_vec();
    let down = load_linear_weight(
        store,
        &format!("{prefix}.input_mix_weight_down.weight"),
        cfg.hc_lowrank,
        hc_hidden,
        reg_cb,
        w8_mode,
        rc_mode,
    )?;
    let up = load_linear_weight(
        store,
        &format!("{prefix}.input_mix_weight_up.weight"),
        hc_hidden,
        cfg.hc_lowrank,
        reg_cb,
        w8_mode,
        rc_mode,
    )?;
    let inject = if use_combine {
        Some(
            store
                .bf16_tensor(
                    &format!("{prefix}.block_inject_weight.weight"),
                    &[cfg.hc_count, hc_hidden],
                )?
                .to_f32_vec(),
        )
    } else {
        None
    };
    Ok(HyperConnectionWeights {
        hc_norm,
        down,
        up,
        inject,
    })
}

fn load_ple_weights(
    store: &SafetensorsStore,
    shard_store: &SafetensorsStore,
    layer_prefix: &str,
    cfg: &Qwen4Config,
) -> Result<PleWeights, InferError> {
    let hc_hidden = cfg.hc_count * cfg.hidden_size;
    let ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    if ngram_heads == 0 || !cfg.ple_embed_dim.is_multiple_of(ngram_heads) {
        return Err(InferError::InvalidConfig(format!(
            "ple_embed_dim {} must be divisible by ngram_heads {ngram_heads}",
            cfg.ple_embed_dim
        )));
    }
    let head_dim = cfg.ple_embed_dim / ngram_heads;
    let p = format!("{layer_prefix}.ple");
    let key_proj = store.bf16_tensor(&format!("{p}.key_proj.weight"), &[hc_hidden, cfg.ple_embed_dim])?;
    let value_proj = store.bf16_tensor(&format!("{p}.value_proj.weight"), &[cfg.hidden_size, cfg.ple_embed_dim])?;
    let norm_key = store.bf16_tensor(&format!("{p}.norm_key.weight"), &[hc_hidden])?.to_f32_vec();
    let norm_query = store.bf16_tensor(&format!("{p}.norm_query.weight"), &[hc_hidden])?.to_f32_vec();
    let norm_conv = store.bf16_tensor(&format!("{p}.norm_conv.weight"), &[hc_hidden])?.to_f32_vec();
    let conv1d = store
        .bf16_tensor(&format!("{p}.conv1d.weight"), &[hc_hidden, 1, cfg.ple_conv_kernel_size])?
        .to_f32_vec();
    let k_size = cfg.ple_conv_kernel_size;
    let mut conv1d_t = vec![0.0_f32; k_size * hc_hidden];
    for ch in 0..hc_hidden {
        for j in 0..k_size {
            conv1d_t[j * hc_hidden + ch] = conv1d[ch * k_size + j];
        }
    }

    let ep = format!("{p}.ple_embedding");
    let layer_multipliers = store.i64_vec(&format!("{ep}.layer_multipliers"), cfg.ngram_size)?;
    let ngram_heads_offsets = store.i64_vec(&format!("{ep}.ngram_heads_offsets"), ngram_heads)?;
    let ngram_heads_vocab_sizes = store.i64_vec(&format!("{ep}.ngram_heads_vocab_sizes"), ngram_heads)?;

    let mut ngram_shards = Vec::with_capacity(cfg.split_ngram_parts);
    let mut rows_per_shard = 0usize;
    for s_idx in 0..cfg.split_ngram_parts {
        let name = format!("{ep}.ngram_embedding.shard_{s_idx}.weight");
        let (shard, rows) = shard_store.file_bf16_matrix_cols(&name, head_dim)?;
        if s_idx == 0 {
            rows_per_shard = rows;
        } else if rows != rows_per_shard {
            return Err(InferError::ShapeMismatch(format!(
                "shard {s_idx} rows {rows} != expected {rows_per_shard}"
            )));
        }
        ngram_shards.push(shard);
    }

    let total_rows = rows_per_shard * cfg.split_ngram_parts;
    for (h_idx, (&off, &vocab)) in ngram_heads_offsets
        .iter()
        .zip(&ngram_heads_vocab_sizes)
        .enumerate()
    {
        if off < 0 || vocab <= 0 || (off as usize) + (vocab as usize) > total_rows {
            return Err(InferError::ShapeMismatch(format!(
                "PLE head {h_idx} range [{off}, +{}) exceeds total shard rows {total_rows}",
                vocab
            )));
        }
    }

    let row_cache = SharedPleRowCache::new(head_dim, total_rows);

    Ok(PleWeights {
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv1d,
        conv1d_t,
        layer_multipliers,
        ngram_heads_offsets,
        ngram_heads_vocab_sizes,
        ngram_shards,
        rows_per_shard,
        head_dim,
        row_cache,
    })
}

fn load_gdn_weights(
    store: &mut SafetensorsStore,
    layer_prefix: &str,
    cfg: &Qwen4Config,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
    w8_mode: W8R16LoadMode<'_>,
    rc_mode: FwhtW8RcLoadMode<'_>,
) -> Result<GatedDeltaNetWeights, InferError> {
    let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let conv_dim = key_dim * 2 + val_dim;
    let p = format!("{layer_prefix}.linear_attn");

    let conv1d = store
        .bf16_tensor(&format!("{p}.conv1d.weight"), &[conv_dim, 1, cfg.linear_conv_kernel_dim])?
        .to_f32_vec();
    let conv1d_soa = gdn_conv_aos_to_soa(&conv1d, conv_dim, cfg.linear_conv_kernel_dim);
    let a_log = store
        .bf16_tensor(&format!("{p}.A_log"), &[cfg.linear_num_value_heads])?
        .to_f32_vec();
    let neg_exp_a = a_log.iter().map(|&a| -a.exp()).collect();

    Ok(GatedDeltaNetWeights {
        in_proj_qkv: load_linear_weight(
            store,
            &format!("{p}.in_proj_qkv.weight"),
            conv_dim,
            cfg.hidden_size,
            reg_cb,
            w8_mode,
            rc_mode,
        )?,
        in_proj_z: load_linear_weight(
            store,
            &format!("{p}.in_proj_z.weight"),
            val_dim,
            cfg.hidden_size,
            reg_cb,
            w8_mode,
            rc_mode,
        )?,
        in_proj_b: LinearWeight::Bf16(store.bf16_tensor(&format!("{p}.in_proj_b.weight"), &[cfg.linear_num_value_heads, cfg.hidden_size])?),
        in_proj_a: LinearWeight::Bf16(store.bf16_tensor(&format!("{p}.in_proj_a.weight"), &[cfg.linear_num_value_heads, cfg.hidden_size])?),
        conv1d,
        conv1d_soa,
        a_log,
        neg_exp_a,
        dt_bias: store.bf16_tensor(&format!("{p}.dt_bias"), &[cfg.linear_num_value_heads])?.to_f32_vec(),
        norm: store.bf16_tensor(&format!("{p}.norm.weight"), &[cfg.linear_value_head_dim])?.to_f32_vec(),
        out_proj: load_linear_weight(
            store,
            &format!("{p}.out_proj.weight"),
            cfg.hidden_size,
            val_dim,
            reg_cb,
            w8_mode,
            rc_mode,
        )?,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_qsa_weights(
    store: &mut SafetensorsStore,
    layer_prefix: &str,
    cfg: &Qwen4Config,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
    w8_mode: W8R16LoadMode<'_>,
    rc_mode: FwhtW8RcLoadMode<'_>,
) -> Result<QsaWeights, InferError> {
    let p = format!("{layer_prefix}.self_attn");
    let q_out = cfg.num_attention_heads * cfg.head_dim * 2;
    let kv_out = cfg.num_key_value_heads * cfg.head_dim;
    let o_in = cfg.num_attention_heads * cfg.head_dim;
    let i_qk_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;

    Ok(QsaWeights {
        q_proj: load_linear_weight(store, &format!("{p}.q_proj.weight"), q_out, cfg.hidden_size, reg_cb, w8_mode, rc_mode)?,
        k_proj: load_linear_weight(store, &format!("{p}.k_proj.weight"), kv_out, cfg.hidden_size, reg_cb, w8_mode, rc_mode)?,
        v_proj: load_linear_weight(store, &format!("{p}.v_proj.weight"), kv_out, cfg.hidden_size, reg_cb, w8_mode, rc_mode)?,
        o_proj: load_linear_weight(store, &format!("{p}.o_proj.weight"), cfg.hidden_size, o_in, reg_cb, w8_mode, rc_mode)?,
        q_norm: store.bf16_tensor(&format!("{p}.q_norm.weight"), &[cfg.head_dim])?.to_f32_vec(),
        k_norm: store.bf16_tensor(&format!("{p}.k_norm.weight"), &[cfg.head_dim])?.to_f32_vec(),
        index_qk_proj: LinearWeight::Bf16(store.bf16_tensor(
            &format!("{p}.indexer.index_qk_proj.weight"),
            &[i_qk_out, cfg.hidden_size],
        )?),
        index_q_norm: store
            .bf16_tensor(&format!("{p}.indexer.q_layernorm.weight"), &[cfg.indexer_head_dim])?
            .to_f32_vec(),
        index_k_norm: store
            .bf16_tensor(&format!("{p}.indexer.k_layernorm.weight"), &[cfg.indexer_head_dim])?
            .to_f32_vec(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_moe_weights(
    store: &mut SafetensorsStore,
    layer_prefix: &str,
    num_experts: usize,
    cfg: &Qwen4Config,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
    w8_mode: W8R16LoadMode<'_>,
    rc_mode: FwhtW8RcLoadMode<'_>,
) -> Result<MoeWeights, InferError> {
    let p = format!("{layer_prefix}.mlp");
    let h = cfg.hidden_size;
    let i_moe = cfg.moe_intermediate_size;
    let i_sh = cfg.shared_expert_intermediate_size;

    Ok(MoeWeights {
        num_experts,
        policy: MoeLayerPolicy::for_layer(
            num_experts,
            cfg.num_experts_per_tok,
            pool::num_threads(),
        ),
        gate: LinearWeight::Bf16(store.bf16_tensor(&format!("{p}.gate.weight"), &[num_experts, h])?),
        experts_gate_up: load_expert_weight(
            store,
            &format!("{p}.experts.gate_up_proj"),
            num_experts,
            2 * i_moe,
            h,
            reg_cb,
            w8_mode,
            rc_mode,
        )?,
        experts_down: load_expert_weight(
            store,
            &format!("{p}.experts.down_proj"),
            num_experts,
            h,
            i_moe,
            reg_cb,
            w8_mode,
            rc_mode,
        )?,
        shared_gate: load_linear_weight(
            store,
            &format!("{p}.shared_expert.gate_proj.weight"),
            i_sh,
            h,
            reg_cb,
            w8_mode,
            rc_mode,
        )?,
        shared_up: load_linear_weight(
            store,
            &format!("{p}.shared_expert.up_proj.weight"),
            i_sh,
            h,
            reg_cb,
            w8_mode,
            rc_mode,
        )?,
        shared_down: load_linear_weight(
            store,
            &format!("{p}.shared_expert.down_proj.weight"),
            h,
            i_sh,
            reg_cb,
            w8_mode,
            rc_mode,
        )?,
        shared_expert_gate: store.bf16_tensor(&format!("{p}.shared_expert_gate.weight"), &[1, h])?,
    })
}

impl Qwen4Model {
    /// Load Qwen4-MoE configuration and memory-mapped BF16 or FWHT-quantized weights from a snapshot directory.
    pub fn load(snapshot_dir: &Path) -> Result<Self, InferError> {
        Self::load_with_options(snapshot_dir, true)
    }

    /// Load Qwen4-MoE weights targeting the specified [`InferenceBackend`].
    pub fn load_with_backend(
        snapshot_dir: &Path,
        backend: &InferenceBackend,
    ) -> Result<Self, InferError> {
        match backend {
            InferenceBackend::Cpu => Self::load(snapshot_dir),
            InferenceBackend::Vulkan { devices } => {
                if devices.len() != 1 || devices[0].eq_ignore_ascii_case("all") {
                    return Err(InferError::InvalidConfig(
                        "multiple --vulkan-device entries or 'all' are only supported with `droska-infer serve`"
                            .into(),
                    ));
                }
                #[cfg(feature = "vulkan")]
                {
                    Self::load_vulkan(snapshot_dir, &devices[0])
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    let _ = devices;
                    Err(InferError::InvalidConfig(
                        "Vulkan backend requested but droska-infer was built without `--features vulkan`"
                            .into(),
                    ))
                }
            }
        }
    }

    /// Load one Qwen4-MoE replica per target device for data-parallel serving.
    pub fn load_replicas_with_backend(
        snapshot_dir: &Path,
        backend: &InferenceBackend,
    ) -> Result<Vec<Arc<Self>>, InferError> {
        match backend {
            InferenceBackend::Cpu => Ok(vec![Arc::new(Self::load(snapshot_dir)?)]),
            InferenceBackend::Vulkan { devices } => {
                #[cfg(feature = "vulkan")]
                {
                    Self::load_vulkan_replicas_with_validation(snapshot_dir, devices, false)
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    let _ = devices;
                    Err(InferError::InvalidConfig(
                        "Vulkan backend requested but droska-infer was built without `--features vulkan`"
                            .into(),
                    ))
                }
            }
        }
    }

    /// Load Qwen4-MoE weights into device-local Vulkan VRAM on `device`.
    #[cfg(feature = "vulkan")]
    pub fn load_vulkan(snapshot_dir: &Path, device: &str) -> Result<Self, InferError> {
        Self::load_vulkan_with_validation(snapshot_dir, device, false)
    }

    /// Load Qwen4-MoE weights into device-local Vulkan VRAM on `device`, optionally enabling validation layers.
    #[cfg(feature = "vulkan")]
    pub fn load_vulkan_with_validation(
        snapshot_dir: &Path,
        device: &str,
        enable_validation: bool,
    ) -> Result<Self, InferError> {
        let selector = crate::vulkan::VulkanDeviceSelector::parse(device)?;
        Self::load_vulkan_selector_with_validation(snapshot_dir, &selector, enable_validation)
    }

    /// Load one full Qwen4-MoE replica per entry in `devices` (or all discrete GPUs for `["all"]`).
    #[cfg(feature = "vulkan")]
    pub fn load_vulkan_replicas_with_validation(
        snapshot_dir: &Path,
        devices: &[String],
        enable_validation: bool,
    ) -> Result<Vec<Arc<Self>>, InferError> {
        let selectors = crate::vulkan::resolve_device_selectors(devices)?;
        let mut replicas = Vec::with_capacity(selectors.len());
        for selector in &selectors {
            replicas.push(Arc::new(Self::load_vulkan_selector_with_validation(
                snapshot_dir,
                selector,
                enable_validation,
            )?));
        }
        Ok(replicas)
    }

    #[cfg(feature = "vulkan")]
    fn load_vulkan_selector_with_validation(
        snapshot_dir: &Path,
        selector: &crate::vulkan::VulkanDeviceSelector,
        enable_validation: bool,
    ) -> Result<Self, InferError> {
        let mut model = Self::load_with_options(snapshot_dir, false)?;
        model.mtp = None;
        let engine = crate::vulkan::VulkanEngine::new(selector, enable_validation, &model)?;
        let caps = &engine.ctx.capabilities;
        let w_mib = engine.weights_vram_bytes() as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[droska-infer] vulkan ready on dev {} '{}' (weights={w_mib:.1} MiB, subgroup={}, coop_int8={:?})",
            caps.index, caps.name, caps.subgroup_size, caps.coop_int8
        );
        model.vulkan = Some(Arc::new(Mutex::new(engine)));
        Ok(model)
    }

    /// Return `true` when this model executes on the GPU-resident Vulkan backend.
    #[inline]
    pub fn is_vulkan(&self) -> bool {
        #[cfg(feature = "vulkan")]
        {
            self.vulkan.is_some()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            false
        }
    }

    /// Return the number of Vulkan validation errors seen since load (`0` on CPU or when disabled).
    #[cfg(feature = "vulkan")]
    pub fn vulkan_validation_error_count(&self) -> usize {
        self.vulkan
            .as_ref()
            .map_or(0, |e| e.lock().unwrap_or_else(|x| x.into_inner()).ctx.validation_error_count())
    }

    /// Return detected Vulkan device capabilities when loaded on Vulkan.
    #[cfg(feature = "vulkan")]
    pub fn vulkan_capabilities(&self) -> Option<crate::vulkan::VulkanCapabilities> {
        self.vulkan
            .as_ref()
            .map(|e| e.lock().unwrap_or_else(|x| x.into_inner()).ctx.capabilities.clone())
    }

    /// Load Qwen4-MoE weights for OPD training without building `w8_r16` inference repack buffers.
    pub fn load_for_training(snapshot_dir: &Path) -> Result<Self, InferError> {
        Self::load_with_options(snapshot_dir, false)
    }

    fn load_with_options(snapshot_dir: &Path, build_w8_r16: bool) -> Result<Self, InferError> {
        let config = Qwen4Config::from_dir(snapshot_dir)?;
        let gen_config = GenerationConfig::from_dir(snapshot_dir, &config)?;
        let want_tensor =
            |name: &str| is_model_tensor(name) || (build_w8_r16 && name.starts_with("mtp."));
        let use_w8_sidecar = build_w8_r16 && crate::quant::has_avx512_vnni();
        let w8_manifest = if use_w8_sidecar {
            inspect_w8_sources(snapshot_dir, want_tensor)?
        } else {
            None
        };
        let rc_manifest = if use_w8_sidecar {
            inspect_fwht_w8_rc_sources(snapshot_dir, want_tensor)?
        } else {
            None
        };
        let warm_w8 = match w8_manifest.as_ref() {
            Some(m) => W8R16Sidecar::open_verified(snapshot_dir, m)?,
            None => None,
        };
        let warm_rc = match rc_manifest.as_ref() {
            Some(m) => FwhtW8RcSidecar::open_verified(snapshot_dir, m)?,
            None => None,
        };
        let skip_w8 = warm_w8.is_some();
        let skip_rc = warm_rc.is_some();
        let need_repack = build_w8_r16
            && ((w8_manifest.is_some() && !skip_w8) || (rc_manifest.is_some() && !skip_rc));
        let mut store = SafetensorsStore::open_with_pread(
            snapshot_dir,
            |name| {
                want_tensor(name)
                    && !(skip_w8 && name.ends_with(".w8_g64"))
                    && !(skip_rc && name.ends_with(".fwht_w8_rc"))
            },
            |name| name.contains(".ple.ple_embedding.ngram_embedding."),
            need_repack || (build_w8_r16 && w8_manifest.is_none() && rc_manifest.is_none()),
        )?;
        let w8_sidecar = match (warm_w8, w8_manifest.as_ref()) {
            (Some(s), _) => Some(s),
            (None, Some(m)) => W8R16Sidecar::try_build_from_store(snapshot_dir, m, &mut store)?,
            (None, None) => None,
        };
        let rc_sidecar = match (warm_rc, rc_manifest.as_ref()) {
            (Some(s), _) => Some(s),
            (None, Some(m)) => FwhtW8RcSidecar::try_build_from_store(snapshot_dir, m, &mut store)?,
            (None, None) => None,
        };
        let w8_mode = match w8_sidecar.as_ref() {
            Some(sidecar) => W8R16LoadMode::Sidecar(sidecar),
            None if build_w8_r16 => W8R16LoadMode::RepackInMemory,
            None => W8R16LoadMode::Disabled,
        };
        let rc_mode = match rc_sidecar.as_ref() {
            Some(sidecar) => FwhtW8RcLoadMode::Sidecar(sidecar),
            None if build_w8_r16 => FwhtW8RcLoadMode::RepackInMemory,
            None => FwhtW8RcLoadMode::Disabled,
        };

        let reg_cb = if store.contains("quant.fwht_reg_d4_k256.c_i8") {
            let scale = config.codebook_scale.ok_or_else(|| {
                InferError::InvalidConfig(
                    "quant.fwht_reg_d4_k256.c_i8 present but quantization.codebook_scale missing in config.json".into(),
                )
            })?;
            let c_i8 = store.i8_vec("quant.fwht_reg_d4_k256.c_i8", &[128, 4])?;
            Some(Arc::new(FwhtRegD4Codebook::from_i8(&c_i8, scale)?))
        } else {
            None
        };

        let embed_tokens = store.bf16_tensor(
            "model.language_model.embed_tokens.weight",
            &[config.vocab_size, config.hidden_size],
        )?;
        embed_tokens.advise_random();
        let lm_head = load_linear_weight(
            &mut store,
            "lm_head.weight",
            config.lm_head_vocab_size,
            config.hidden_size,
            reg_cb.as_ref(),
            w8_mode,
            rc_mode,
        )?;
        if matches!(
            lm_head,
            LinearWeight::FwhtW4G64 { .. } | LinearWeight::FwhtRegD4G32 { .. }
        ) {
            return Err(InferError::InvalidWeights(
                "lm_head.weight must be bf16, w8_g64, or fwht_w8_rc".into(),
            ));
        }
        let lm_head_index = if build_w8_r16 {
            LmHeadTopkIndex::build(&lm_head)
        } else {
            None
        };
        let kept_ids = if config.lm_head_vocab_size != config.vocab_size {
            let raw = store.i64_vec("lm_head.kept_ids", config.lm_head_vocab_size)?;
            let mut ids = Vec::with_capacity(raw.len());
            for (idx, id) in raw.into_iter().enumerate() {
                if id < 0 || (id as usize) >= config.vocab_size {
                    return Err(InferError::InvalidWeights(format!(
                        "lm_head.kept_ids[{idx}]={id} out of range for vocab_size {}",
                        config.vocab_size
                    )));
                }
                ids.push(id as u32);
            }
            Some(ids)
        } else {
            None
        };
        let global_to_local = kept_ids.as_ref().map(|ids| {
            let mut table = vec![u32::MAX; config.vocab_size];
            for (local, &global) in ids.iter().enumerate() {
                table[global as usize] = local as u32;
            }
            table
        });

        let final_hc = load_hc_weights(
            &mut store,
            "model.language_model.hyper_connection_mixer",
            &config,
            false,
            reg_cb.as_ref(),
            w8_mode,
            rc_mode,
        )?;

        let mut ple_shard_store: Option<SafetensorsStore> = None;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l_idx in 0..config.num_hidden_layers {
            let prefix = format!("model.language_model.layers.{l_idx}");
            let ple = if config.has_ple(l_idx) {
                let first_shard = format!(
                    "{prefix}.ple.ple_embedding.ngram_embedding.shard_0.weight"
                );
                let shard_store = if store.contains(&first_shard) {
                    &store
                } else {
                    if ple_shard_store.is_none() {
                        let base_snap = config.ple_base_snapshot.as_deref().ok_or_else(|| {
                            InferError::InvalidConfig(format!(
                                "PLE shard {first_shard} missing and ple_base_snapshot not set in config.json"
                            ))
                        })?;
                        ple_shard_store = Some(SafetensorsStore::open_with_pread(
                            Path::new(base_snap),
                            |name| name.contains(".ple.ple_embedding.ngram_embedding."),
                            |_| true,
                            false,
                        )?);
                    }
                    ple_shard_store.as_ref().unwrap()
                };
                Some(load_ple_weights(&store, shard_store, &prefix, &config)?)
            } else {
                None
            };
            let (attn_hc, attn) = match config.layer_types[l_idx] {
                LayerType::LinearAttention => (
                    Some(load_hc_weights(
                        &mut store,
                        &format!("{prefix}.attn_hyper_connection"),
                        &config,
                        true,
                        reg_cb.as_ref(),
                        w8_mode,
                        rc_mode,
                    )?),
                    LayerAttn::Linear(load_gdn_weights(
                        &mut store,
                        &prefix,
                        &config,
                        reg_cb.as_ref(),
                        w8_mode,
                        rc_mode,
                    )?),
                ),
                LayerType::FullAttention => (
                    Some(load_hc_weights(
                        &mut store,
                        &format!("{prefix}.attn_hyper_connection"),
                        &config,
                        true,
                        reg_cb.as_ref(),
                        w8_mode,
                        rc_mode,
                    )?),
                    LayerAttn::Full(load_qsa_weights(
                        &mut store,
                        &prefix,
                        &config,
                        reg_cb.as_ref(),
                        w8_mode,
                        rc_mode,
                    )?),
                ),
                LayerType::MlpOnly => (None, LayerAttn::None),
            };
            let mlp_hc = load_hc_weights(
                &mut store,
                &format!("{prefix}.mlp_hyper_connection"),
                &config,
                true,
                reg_cb.as_ref(),
                w8_mode,
                rc_mode,
            )?;
            let mlp = load_moe_weights(
                &mut store,
                &prefix,
                config.layer_num_experts[l_idx],
                &config,
                reg_cb.as_ref(),
                w8_mode,
                rc_mode,
            )?;
            layers.push(DecoderLayerWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                mlp,
            });
        }

        let mtp = crate::mtp::MtpLayer::try_load(
            &mut store,
            &config,
            &gen_config,
            &lm_head,
            kept_ids.as_deref(),
            global_to_local.as_deref(),
            reg_cb.as_ref(),
            w8_mode,
            rc_mode,
        )?;

        // Release store-held shard handles and sidecar indexes so unreferenced shards unmap now.
        drop(rc_sidecar);
        drop(w8_sidecar);
        drop(ple_shard_store);
        drop(store);

        let rope_inv_freq = compute_rope_inv_freq(config.rotary_dim(), config.rope_theta);
        let active_gdn_layers = layers
            .iter()
            .filter(|l| matches!(l.attn, LayerAttn::Linear(_)))
            .count();
        let active_qsa_layers = layers
            .iter()
            .filter(|l| matches!(l.attn, LayerAttn::Full(_)))
            .count();
        let dispatch = ModelDispatchProfile::compute(
            &config,
            &config.layer_num_experts,
            active_gdn_layers,
            active_qsa_layers,
            pool::num_threads(),
            pool::vcache_ccd0(),
            pool::ccd0_l3_bytes(),
            pool::ccd1_l3_bytes(),
        );

        Ok(Self {
            config,
            gen_config,
            embed_tokens,
            layers,
            final_hc,
            lm_head,
            lm_head_index,
            kept_ids,
            global_to_local,
            rope_inv_freq,
            mtp,
            dispatch,
            #[cfg(feature = "vulkan")]
            vulkan: None,
        })
    }

    /// Return the checkpoint- and topology-driven dispatch profile computed at load time.
    #[inline]
    pub fn dispatch_profile(&self) -> ModelDispatchProfile {
        self.dispatch
    }

    /// Return `true` if native 1-layer MTP speculative drafting weights are loaded.
    #[inline]
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Return `true` if any `w8_g64` weight holds a repacked `w8_r16` inference buffer.
    pub fn has_w8_r16(&self) -> bool {
        let lin = |w: &LinearWeight| matches!(w, LinearWeight::W8R16 { .. });
        let hc = |h: &HyperConnectionWeights| lin(&h.down) || lin(&h.up);
        if lin(&self.lm_head) || hc(&self.final_hc) {
            return true;
        }
        self.layers.iter().any(|l| {
            l.attn_hc.as_ref().is_some_and(hc)
                || match &l.attn {
                    LayerAttn::Linear(g) => {
                        lin(&g.in_proj_qkv)
                            || lin(&g.in_proj_z)
                            || lin(&g.in_proj_b)
                            || lin(&g.in_proj_a)
                            || lin(&g.out_proj)
                    }
                    LayerAttn::Full(q) => {
                        lin(&q.q_proj)
                            || lin(&q.k_proj)
                            || lin(&q.v_proj)
                            || lin(&q.o_proj)
                            || lin(&q.index_qk_proj)
                    }
                    LayerAttn::None => false,
                }
                || hc(&l.mlp_hc)
                || lin(&l.mlp.gate)
                || l.mlp.experts_gate_up.is_w8_r16()
                || l.mlp.experts_down.is_w8_r16()
                || lin(&l.mlp.shared_gate)
                || lin(&l.mlp.shared_up)
                || lin(&l.mlp.shared_down)
        })
    }

    /// Map a local `lm_head` logit index to a global tokenizer ID.
    #[inline]
    pub fn map_local_to_global(&self, local_id: u32) -> u32 {
        match &self.kept_ids {
            Some(ids) => ids[local_id as usize],
            None => local_id,
        }
    }

    /// Map a global tokenizer ID to a local `lm_head` logit index, or `None` if absent from the trimmed head.
    #[inline]
    pub fn map_global_to_local(&self, global_id: u32) -> Option<u32> {
        match &self.global_to_local {
            Some(tbl) => tbl.get(global_id as usize).copied().filter(|&v| v != u32::MAX),
            None => ((global_id as usize) < self.config.lm_head_vocab_size).then_some(global_id),
        }
    }

    /// Return the `lm_head` -> global vocab ID mapping when the output head is trimmed.
    pub fn kept_ids(&self) -> Option<&[u32]> {
        self.kept_ids.as_deref()
    }

    /// Allocate a fresh incremental decode cache and scratch buffers for this model.
    pub fn new_cache(&self) -> DecodeCache {
        let cfg = &self.config;
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let gdn_key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let gdn_val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let gdn_conv_dim = gdn_key_dim * 2 + gdn_val_dim;
        let rope_half = self.rope_inv_freq.len();

        let ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        let ple_ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let ple_states = self
            .layers
            .iter()
            .map(|layer| {
                layer.ple.as_ref().map(|_| PleState {
                    hist: vec![cfg.eos_token_id; cfg.ngram_size - 1],
                    hist_len: 0,
                    conv_state: if self.is_vulkan() {
                        Vec::new()
                    } else {
                        vec![0.0; hc_hidden * ple_conv_state_len]
                    },
                    conv_state_len: ple_conv_state_len,
                    conv_ring_head: 0,
                })
            })
            .collect();

        let gdn_state_len = cfg.linear_conv_kernel_dim - 1;
        let gdn_rec_len = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        let attn_states = if self.is_vulkan() {
            Vec::new()
        } else {
            cfg.layer_types
                .iter()
                .map(|&lt| match lt {
                    LayerType::LinearAttention => AttnState::Linear {
                        conv_state: vec![0.0; gdn_conv_dim * gdn_state_len],
                        recurrent_state: vec![0.0; gdn_rec_len],
                    },
                    LayerType::FullAttention => AttnState::Full {
                        k_cache: PagedKvCache::new(cfg.num_key_value_heads, cfg.head_dim),
                        v_cache: PagedKvCache::new(cfg.num_key_value_heads, cfg.head_dim),
                        compressed_k: Vec::new(),
                        tail_k: vec![0.0; cfg.indexer_compress_ratio * cfg.indexer_head_dim],
                        tail_len: 0,
                        tail_start_pos: 0,
                    },
                    LayerType::MlpOnly => AttnState::None,
                })
                .collect()
        };

        #[cfg(feature = "vulkan")]
        let gpu_state = self.vulkan.as_ref().map(|eng| {
            crate::vulkan::GpuDecodeState::new(eng.clone())
                .expect("failed to allocate Vulkan per-slot state buffers")
        });

        DecodeCache {
            pos: 0,
            fed_tokens: Vec::new(),
            ple_states,
            attn_states,
            mtp: self.mtp.as_ref().map(|_| crate::mtp::MtpCache::new(cfg)),
            moe_routing: MoeRoutingConfig::default(),
            gdn_num_vh: cfg.linear_num_value_heads,
            gdn_k_head_dim: cfg.linear_key_head_dim,
            gdn_v_head_dim: cfg.linear_value_head_dim,
            gdn_conv_dim,
            gdn_conv_state_len: gdn_state_len,
            scratch: Scratch {
                h_buf: vec![0.0; hc_hidden],
                hc_norm_buf: vec![0.0; hc_hidden],
                hc_norm_rot_buf: vec![0.0; hc_hidden],
                hc_down_buf: vec![0.0; cfg.hc_lowrank],
                hc_down_rot_buf: vec![0.0; cfg.hc_lowrank],
                hc_inject_buf: vec![0.0; cfg.hc_count],
                mixed_buf: vec![0.0; cfg.hidden_size],
                mixed_rot_buf: vec![0.0; cfg.hidden_size],
                sub_out_buf: vec![0.0; cfg.hidden_size],
                cos_buf: vec![0.0; rope_half],
                sin_buf: vec![0.0; rope_half],
                cos_g_buf: vec![0.0; rope_half],
                sin_g_buf: vec![0.0; rope_half],
                ple_emb_buf: vec![0.0; cfg.ple_embed_dim],
                ple_row_buf: vec![0; ple_ngram_heads],
                ple_prefetched_layer: None,
                ple_key_raw_buf: vec![0.0; hc_hidden],
                ple_key_norm_buf: vec![0.0; hc_hidden],
                ple_query_norm_buf: vec![0.0; hc_hidden],
                ple_val_buf: vec![0.0; cfg.hidden_size],
                ple_gated_buf: vec![0.0; hc_hidden],
                ple_conv_in_buf: vec![0.0; hc_hidden],
                gdn_qkv_buf: vec![0.0; gdn_conv_dim],
                gdn_z_buf: vec![0.0; gdn_val_dim],
                gdn_b_buf: vec![0.0; cfg.linear_num_value_heads],
                gdn_a_buf: vec![0.0; cfg.linear_num_value_heads],
                gdn_heads_out_buf: vec![0.0; gdn_val_dim],
                gdn_out_rot_buf: vec![0.0; gdn_val_dim],
                qsa_qg_buf: vec![0.0; cfg.num_attention_heads * cfg.head_dim * 2],
                qsa_q_buf: vec![0.0; cfg.num_attention_heads * cfg.head_dim],
                qsa_gate_buf: vec![0.0; cfg.num_attention_heads * cfg.head_dim],
                qsa_k_buf: vec![0.0; cfg.num_key_value_heads * cfg.head_dim],
                qsa_v_buf: vec![0.0; cfg.num_key_value_heads * cfg.head_dim],
                qsa_iqk_buf: vec![0.0; (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim],
                qsa_iq_buf: vec![0.0; cfg.indexer_n_heads * cfg.indexer_head_dim],
                qsa_k_mean_buf: vec![0.0; cfg.indexer_head_dim],
                qsa_k_comp_buf: vec![0.0; cfg.indexer_head_dim],
                qsa_scores_buf: Vec::new(),
                qsa_sel_pos_buf: Vec::new(),
                qsa_attn_scores_buf: Vec::new(),
                qsa_attn_out_buf: vec![0.0; cfg.num_attention_heads * cfg.head_dim],
                qsa_out_rot_buf: vec![0.0; cfg.num_attention_heads * cfg.head_dim],
                qsa_split_m: Vec::new(),
                qsa_split_l: Vec::new(),
                qsa_split_acc: Vec::new(),
                moe_router_buf: vec![0.0; cfg.max_experts()],
                moe_topk_buf: Vec::with_capacity(cfg.num_experts_per_tok),
                moe_sh_gate_buf: vec![0.0; cfg.shared_expert_intermediate_size],
                moe_sh_gate_rot_buf: vec![0.0; cfg.shared_expert_intermediate_size],
                moe_sh_up_buf: vec![0.0; cfg.shared_expert_intermediate_size],
                moe_sh_out_buf: vec![0.0; cfg.hidden_size],
                moe_exp_gu_buf: vec![0.0; cfg.num_experts_per_tok * 2 * cfg.moe_intermediate_size],
                moe_exp_out_buf: vec![0.0; cfg.num_experts_per_tok * cfg.hidden_size],
                moe_x_act: QuantAct16::new(),
            },
            spec_scratch: None,
            #[cfg(feature = "vulkan")]
            gpu_state,
        }
    }

    /// Allocate a fresh [`DecodeCache`] configured with a validated [`MoeRoutingConfig`].
    pub fn new_cache_with_routing(&self, routing: MoeRoutingConfig) -> Result<DecodeCache, InferError> {
        routing.validate(self.config.num_experts_per_tok)?;
        let mut cache = self.new_cache();
        cache.moe_routing = routing;
        Ok(cache)
    }

    /// Validate and apply a runtime [`MoeRoutingConfig`] to an existing [`DecodeCache`].
    pub fn set_cache_moe_routing(
        &self,
        cache: &mut DecodeCache,
        routing: MoeRoutingConfig,
    ) -> Result<(), InferError> {
        routing.validate(self.config.num_experts_per_tok)?;
        cache.moe_routing = routing;
        Ok(())
    }

    /// Load a previously saved [`DecodeCache`] from disk and validate it against this model's layout.
    pub fn load_cache_from_file(&self, path: &Path) -> Result<DecodeCache, InferError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut r = BoundedReader::new(BufReader::new(file), file_len);

        let mut magic = [0u8; 8];
        r.read_exact_bounded(&mut magic)?;
        if &magic != KV_CACHE_MAGIC {
            return Err(InferError::InvalidConfig(format!(
                "invalid KV cache magic in {}",
                path.display()
            )));
        }
        let version = read_u32(&mut r)?;
        if version != KV_CACHE_VERSION {
            return Err(InferError::InvalidConfig(format!(
                "unsupported KV cache version {version}"
            )));
        }

        let cfg = &self.config;
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let ple_conv_expected = hc_hidden * (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        let ple_hist_expected = cfg.ngram_size - 1;
        let gdn_key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let gdn_val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let gdn_conv_expected = (gdn_key_dim * 2 + gdn_val_dim) * (cfg.linear_conv_kernel_dim - 1);
        let gdn_rec_expected =
            cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        let k_stride = cfg.num_key_value_heads * cfg.head_dim;
        let tail_k_expected = cfg.indexer_compress_ratio * cfg.indexer_head_dim;

        let mut cache = self.new_cache();
        cache.pos = usize::try_from(read_u64(&mut r)?)
            .map_err(|_| InferError::InvalidConfig("KV cache pos exceeds usize".into()))?;
        cache.fed_tokens = read_u32_vec(&mut r)?;
        if cache.fed_tokens.len() != cache.pos {
            return Err(InferError::ShapeMismatch(format!(
                "KV cache fed_tokens len {} != pos {}",
                cache.fed_tokens.len(),
                cache.pos
            )));
        }
        if let Some(&bad) = cache
            .fed_tokens
            .iter()
            .find(|&&t| (t as usize) >= cfg.vocab_size)
        {
            return Err(InferError::InvalidConfig(format!(
                "KV cache fed_tokens contains token {bad} >= vocab_size {}",
                cfg.vocab_size
            )));
        }

        let ple_count = usize::try_from(read_u64(&mut r)?)
            .map_err(|_| InferError::InvalidConfig("KV cache PLE count exceeds usize".into()))?;
        if ple_count != cache.ple_states.len() {
            return Err(InferError::ShapeMismatch(format!(
                "KV cache PLE layer count {ple_count} != model {}",
                cache.ple_states.len()
            )));
        }
        for ple_slot in &mut cache.ple_states {
            let mut tag = [0u8; 1];
            r.read_exact_bounded(&mut tag)?;
            match (tag[0], ple_slot) {
                (0, None) => {}
                (1, Some(ple)) => {
                    ple.hist_len = usize::try_from(read_u64(&mut r)?).map_err(|_| {
                        InferError::InvalidConfig("KV cache PLE hist_len exceeds usize".into())
                    })?;
                    ple.hist = read_u32_vec(&mut r)?;
                    let conv_aos = read_f32_vec(&mut r)?;
                    if ple.hist.len() != ple_hist_expected {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache PLE hist len {} != expected {ple_hist_expected}",
                            ple.hist.len()
                        )));
                    }
                    if ple.hist_len > ple_hist_expected {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache PLE hist_len {} > expected {ple_hist_expected}",
                            ple.hist_len
                        )));
                    }
                    if let Some(&bad) = ple.hist.iter().find(|&&t| (t as usize) >= cfg.vocab_size) {
                        return Err(InferError::InvalidConfig(format!(
                            "KV cache PLE hist contains token {bad} >= vocab_size {}",
                            cfg.vocab_size
                        )));
                    }
                    if conv_aos.len() != ple_conv_expected {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache PLE conv_state len {} != expected {ple_conv_expected}",
                            conv_aos.len()
                        )));
                    }
                    let sl = ple.conv_state_len;
                    ple.conv_ring_head = 0;
                    if sl > 0 {
                        for ch in 0..hc_hidden {
                            for s in 0..sl {
                                ple.conv_state[s * hc_hidden + ch] = conv_aos[ch * sl + s];
                            }
                        }
                    }
                }
                _ => {
                    return Err(InferError::ShapeMismatch(
                        "KV cache PLE presence mismatch with model".into(),
                    ));
                }
            }
        }

        let attn_count = usize::try_from(read_u64(&mut r)?).map_err(|_| {
            InferError::InvalidConfig("KV cache attention count exceeds usize".into())
        })?;
        if attn_count != cache.attn_states.len() {
            return Err(InferError::ShapeMismatch(format!(
                "KV cache attention layer count {attn_count} != model {}",
                cache.attn_states.len()
            )));
        }
        let expected_kv = cache.pos.checked_mul(k_stride).ok_or_else(|| {
            InferError::ShapeMismatch("KV cache pos * k_stride overflow".into())
        })?;
        let expected_complete_groups = cache.pos / cfg.indexer_compress_ratio;
        let expected_comp_k = expected_complete_groups
            .checked_mul(cfg.indexer_head_dim)
            .ok_or_else(|| {
                InferError::ShapeMismatch("KV cache compressed_k size overflow".into())
            })?;
        let expected_tail_len = cache.pos % cfg.indexer_compress_ratio;
        let expected_tail_start_pos = expected_complete_groups * cfg.indexer_compress_ratio;

        let gdn_conv_dim = gdn_key_dim * 2 + gdn_val_dim;
        let gdn_state_len = cfg.linear_conv_kernel_dim - 1;
        let gdn_tiled = gdn_uses_tiled_state(cfg.linear_key_head_dim, cfg.linear_value_head_dim);
        for attn_slot in &mut cache.attn_states {
            let mut tag = [0u8; 1];
            r.read_exact_bounded(&mut tag)?;
            match (tag[0], attn_slot) {
                (
                    0,
                    AttnState::Linear {
                        conv_state,
                        recurrent_state,
                    },
                ) => {
                    let conv_aos = read_f32_vec(&mut r)?;
                    let rec_rm = read_f32_vec(&mut r)?;
                    if conv_aos.len() != gdn_conv_expected {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache GDN conv_state len {} != expected {gdn_conv_expected}",
                            conv_aos.len()
                        )));
                    }
                    if rec_rm.len() != gdn_rec_expected {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache GDN recurrent_state len {} != expected {gdn_rec_expected}",
                            rec_rm.len()
                        )));
                    }
                    *conv_state = gdn_conv_aos_to_soa(&conv_aos, gdn_conv_dim, gdn_state_len);
                    *recurrent_state = if gdn_tiled {
                        gdn_state_row_major_to_tiled_128(&rec_rm, cfg.linear_num_value_heads)
                    } else {
                        rec_rm
                    };
                }
                (
                    1,
                    AttnState::Full {
                        k_cache,
                        v_cache,
                        compressed_k,
                        tail_k,
                        tail_len,
                        tail_start_pos,
                    },
                ) => {
                    let k_raw = read_u16_vec(&mut r)?;
                    let v_raw = read_u16_vec(&mut r)?;
                    *compressed_k = read_f32_vec(&mut r)?;
                    *tail_k = read_f32_vec(&mut r)?;
                    *tail_len = usize::try_from(read_u64(&mut r)?).map_err(|_| {
                        InferError::InvalidConfig("KV cache tail_len exceeds usize".into())
                    })?;
                    *tail_start_pos = usize::try_from(read_u64(&mut r)?).map_err(|_| {
                        InferError::InvalidConfig("KV cache tail_start_pos exceeds usize".into())
                    })?;
                    if k_raw.len() != expected_kv || v_raw.len() != expected_kv {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache K/V len ({}, {}) != expected {expected_kv}",
                            k_raw.len(),
                            v_raw.len()
                        )));
                    }
                    *k_cache = PagedKvCache::from_token_major_slice(
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        &k_raw,
                    );
                    *v_cache = PagedKvCache::from_token_major_slice(
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        &v_raw,
                    );
                    if compressed_k.len() != expected_comp_k {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache compressed_k len {} != expected {expected_comp_k}",
                            compressed_k.len()
                        )));
                    }
                    if tail_k.len() != tail_k_expected {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache tail_k len {} != expected {tail_k_expected}",
                            tail_k.len()
                        )));
                    }
                    if *tail_len != expected_tail_len
                        || *tail_start_pos != expected_tail_start_pos
                    {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache tail metadata ({tail_len}, {tail_start_pos}) != expected ({expected_tail_len}, {expected_tail_start_pos})"
                        )));
                    }
                }
                (2, AttnState::None) => {}
                _ => {
                    return Err(InferError::ShapeMismatch(
                        "KV cache attention layer type mismatch with model".into(),
                    ));
                }
            }
        }

        r.expect_eof()?;
        Ok(cache)
    }

    /// Run a single-token decode step returning the final unprojected hidden state `[hidden_size]`.
    pub fn forward_hidden(&self, cache: &mut DecodeCache, token_id: u32) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.config.hidden_size];
        self.forward_hidden_into(cache, token_id, &mut out);
        out
    }

    /// Run a single-token decode step, writing the final hidden state into `out_hidden` (`[hidden_size]`).
    pub fn forward_hidden_into(&self, cache: &mut DecodeCache, token_id: u32, out_hidden: &mut [f32]) {
        #[cfg(feature = "vulkan")]
        if let Some(vk) = &self.vulkan {
            let toks = [token_id];
            let mut items = [SpecSlotForwardItem {
                cache,
                tokens: &toks,
                logits_start: 0,
                spec_stash: None,
            }];
            vk.lock()
                .unwrap_or_else(|e| e.into_inner())
                .forward_multi_slot_core(self, &mut items, Some(out_hidden), None)
                .expect("Vulkan forward_hidden_into failed");
            return;
        }
        self.forward_hidden_traced_into(cache, token_id, out_hidden, None, |_, _| {});
    }

    /// Run a single-token decode step applying and recording a [`HebbianDownAdapter`], writing into `out_hidden`.
    pub fn forward_hidden_with_hebbian_into(
        &self,
        cache: &mut DecodeCache,
        token_id: u32,
        hebbian: &mut HebbianDownAdapter,
        out_hidden: &mut [f32],
    ) {
        self.forward_hidden_traced_into(cache, token_id, out_hidden, Some(hebbian), |_, _| {});
    }

    /// Run a single-token decode step applying and recording a [`HebbianDownAdapter`].
    pub fn forward_hidden_with_hebbian(
        &self,
        cache: &mut DecodeCache,
        token_id: u32,
        hebbian: &mut HebbianDownAdapter,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.config.hidden_size];
        self.forward_hidden_with_hebbian_into(cache, token_id, hebbian, &mut out);
        out
    }

    /// Run a single-token decode step invoking `on_layer(layer_idx, h_hyper)` after each layer.
    pub fn forward_hidden_traced(
        &self,
        cache: &mut DecodeCache,
        token_id: u32,
        on_layer: impl FnMut(usize, &[f32]),
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.config.hidden_size];
        self.forward_hidden_traced_into(cache, token_id, &mut out, None, on_layer);
        out
    }

    fn forward_hidden_traced_into(
        &self,
        cache: &mut DecodeCache,
        token_id: u32,
        out_hidden: &mut [f32],
        mut hebbian: Option<&mut HebbianDownAdapter>,
        mut on_layer: impl FnMut(usize, &[f32]),
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        assert!((token_id as usize) < cfg.vocab_size, "token_id {token_id} out of vocab");

        let routing = cache.moe_routing;
        let s = &mut cache.scratch;
        let emb_row = self.embed_tokens.row_bytes(token_id as usize, hidden);
        decode_bf16_slice(emb_row, &mut s.mixed_buf);
        for c in 0..cfg.hc_count {
            s.h_buf[c * hidden..(c + 1) * hidden].copy_from_slice(&s.mixed_buf);
        }

        compute_rope_cos_sin(cache.pos, &self.rope_inv_freq, &mut s.cos_buf, &mut s.sin_buf);
        prefetch_ple_before_layer0_single(cfg, &self.layers, &cache.ple_states, token_id, s);

        let mut norm_ready = false;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let ple_state = cache.ple_states[l_idx].as_mut().unwrap();
                step_ple(cfg, ple, l_idx, ple_state, token_id, s);
                norm_ready = false;
            }

            if let Some(attn_hc) = &layer.attn_hc {
                hc_mix_only(
                    cfg,
                    attn_hc,
                    &s.h_buf,
                    &mut s.hc_norm_buf,
                    &mut s.hc_norm_rot_buf,
                    &mut s.hc_down_buf,
                    &mut s.hc_down_rot_buf,
                    &mut s.mixed_buf,
                    Some(&mut s.hc_inject_buf),
                    norm_ready,
                );

                match (&layer.attn, &mut cache.attn_states[l_idx]) {
                    (
                        LayerAttn::Linear(gdn),
                        AttnState::Linear {
                            conv_state,
                            recurrent_state,
                        },
                    ) => {
                        step_gdn(cfg, &self.dispatch, gdn, conv_state, recurrent_state, s);
                    }
                    (LayerAttn::Full(qsa), state @ AttnState::Full { .. }) => {
                        step_qsa(cfg, &self.rope_inv_freq, qsa, cache.pos, state, s);
                    }
                    _ => unreachable!("layer type mismatch between model and cache"),
                }

                hc_inject_and_norm_in_place(
                    &mut s.h_buf,
                    &s.sub_out_buf,
                    &s.hc_inject_buf,
                    &layer.mlp_hc.hc_norm,
                    &mut s.hc_norm_buf,
                    cfg,
                );
                norm_ready = true;
            } else {
                debug_assert!(matches!(layer.attn, LayerAttn::None));
                debug_assert!(matches!(cache.attn_states[l_idx], AttnState::None));
            }

            hc_mix_only(
                cfg,
                &layer.mlp_hc,
                &s.h_buf,
                &mut s.hc_norm_buf,
                &mut s.hc_norm_rot_buf,
                &mut s.hc_down_buf,
                &mut s.hc_down_rot_buf,
                &mut s.mixed_buf,
                Some(&mut s.hc_inject_buf),
                norm_ready,
            );

            step_moe(cfg, l_idx, &layer.mlp, s, hebbian.as_deref_mut(), routing);

            let next_norm = if l_idx + 1 < self.layers.len() {
                let next = &self.layers[l_idx + 1];
                if next.ple.is_some() {
                    None
                } else {
                    Some(
                        next.attn_hc
                            .as_ref()
                            .map_or(&next.mlp_hc.hc_norm, |hc| &hc.hc_norm),
                    )
                }
            } else {
                Some(&self.final_hc.hc_norm)
            };
            if let Some(nw) = next_norm {
                hc_inject_and_norm_in_place(
                    &mut s.h_buf,
                    &s.sub_out_buf,
                    &s.hc_inject_buf,
                    nw,
                    &mut s.hc_norm_buf,
                    cfg,
                );
                norm_ready = true;
            } else {
                hc_inject_in_place(&mut s.h_buf, &s.sub_out_buf, &s.hc_inject_buf, cfg);
                norm_ready = false;
            }

            on_layer(l_idx, &s.h_buf);
        }

        cache.pos += 1;
        cache.fed_tokens.push(token_id);

        if let Some(mtp) = cache.mtp.as_mut() {
            mtp.record_target_hidden(cache.pos - 1, &s.h_buf);
        }

        hc_mix_only(
            cfg,
            &self.final_hc,
            &s.h_buf,
            &mut s.hc_norm_buf,
            &mut s.hc_norm_rot_buf,
            &mut s.hc_down_buf,
            &mut s.hc_down_rot_buf,
            &mut s.mixed_buf,
            None,
            norm_ready,
        );
        out_hidden.copy_from_slice(&s.mixed_buf);
    }

    /// Project a hidden state `[hidden_size]` through `lm_head` into `out_logits` (`[lm_head_vocab_size]`).
    pub fn logits_into(&self, hidden: &[f32], out_logits: &mut [f32]) {
        #[cfg(feature = "vulkan")]
        if let Some(vk) = &self.vulkan {
            vk.lock()
                .unwrap_or_else(|e| e.into_inner())
                .logits_batch_into(hidden, 1, out_logits)
                .expect("Vulkan logits_into failed");
            return;
        }
        if self.lm_head.is_fwht() {
            let mut x_rot = vec![0.0_f32; hidden.len()];
            fwht_f32(hidden, &mut x_rot);
            self.lm_head.matvec(&x_rot, out_logits);
        } else {
            self.lm_head.matvec(hidden, out_logits);
        }
    }

    /// Project a batch of hidden states `[n_rows, hidden_size]` through `lm_head` into `out_logits` (`[n_rows, lm_head_vocab_size]`).
    pub fn logits_batch_into(&self, hidden: &[f32], n_rows: usize, out_logits: &mut [f32]) {
        let h = self.config.hidden_size;
        assert_eq!(hidden.len(), n_rows * h);
        assert_eq!(out_logits.len(), n_rows * self.config.lm_head_vocab_size);
        #[cfg(feature = "vulkan")]
        if let Some(vk) = &self.vulkan {
            vk.lock()
                .unwrap_or_else(|e| e.into_inner())
                .logits_batch_into(hidden, n_rows, out_logits)
                .expect("Vulkan logits_batch_into failed");
            return;
        }
        if self.lm_head.is_fwht() {
            let mut x_rot = vec![0.0_f32; hidden.len()];
            fwht_f32_batch(hidden, h, n_rows, &mut x_rot);
            self.lm_head.matmat(&x_rot, n_rows, out_logits);
        } else {
            self.lm_head.matmat(hidden, n_rows, out_logits);
        }
    }

    /// Return `true` if this model built an exact branch-and-bound `lm_head` top-K index.
    #[inline]
    pub fn has_lm_head_topk_index(&self) -> bool {
        self.lm_head_index.is_some()
    }

    /// Compute exact sorted top-K `(local_id, penalized_logit)` pairs for `reqs.len()` hidden
    /// states (`[batch, hidden_size]`), bit-identical to full `lm_head` projection + top-K scan.
    pub fn lm_head_exact_topk_batch_into(
        &self,
        hidden: &[f32],
        reqs: &[LmHeadTopkReq<'_>],
        scratch: &mut LmHeadTopkScratch,
        out_topk: &mut [Vec<(u32, f32)>],
    ) {
        let index = self
            .lm_head_index
            .as_ref()
            .expect("lm_head_exact_topk_batch_into requires an lm_head top-K index");
        index.exact_topk_batch(&self.lm_head, hidden, reqs, scratch, out_topk);
    }

    /// Same as [`Self::lm_head_exact_topk_batch_into`], returning exact pruning diagnostics.
    pub fn lm_head_exact_topk_batch_with_stats(
        &self,
        hidden: &[f32],
        reqs: &[LmHeadTopkReq<'_>],
        scratch: &mut LmHeadTopkScratch,
        out_topk: &mut [Vec<(u32, f32)>],
    ) -> LmHeadTopkStats {
        let index = self
            .lm_head_index
            .as_ref()
            .expect("lm_head_exact_topk_batch_with_stats requires an lm_head top-K index");
        index.exact_topk_batch_with_stats(&self.lm_head, hidden, reqs, scratch, out_topk)
    }

    /// Project a vocabulary-space signal `[lm_head_vocab_size]` through `lm_head^T` into `out_hidden` (`[hidden_size]`).
    pub fn lm_head_transpose_into(&self, vocab_vec: &[f32], out_hidden: &mut [f32]) {
        let h = self.config.hidden_size;
        assert_eq!(vocab_vec.len(), self.config.lm_head_vocab_size);
        assert_eq!(out_hidden.len(), h);

        out_hidden.fill(0.0);
        match &self.lm_head {
            LinearWeight::Bf16(t) => {
                if vocab_vec.len() >= 1024 {
                    let chunk_size =
                        (vocab_vec.len() / rayon::current_num_threads().max(1)).max(1024);
                    let partials: Vec<Vec<f32>> = vocab_vec
                        .par_chunks(chunk_size)
                        .enumerate()
                        .map(|(chunk_idx, chunk)| {
                            let base = chunk_idx * chunk_size;
                            let mut local = vec![0.0_f32; h];
                            for (offset, &coeff) in chunk.iter().enumerate() {
                                if coeff.abs() < 1e-8 {
                                    continue;
                                }
                                axpy_bf16_f32(&mut local, coeff, t.row_bytes(base + offset, h));
                            }
                            local
                        })
                        .collect();
                    for partial in partials {
                        for (dst, &val) in out_hidden.iter_mut().zip(partial.iter()) {
                            *dst += val;
                        }
                    }
                } else {
                    for (v, &coeff) in vocab_vec.iter().enumerate() {
                        if coeff.abs() < 1e-8 {
                            continue;
                        }
                        axpy_bf16_f32(out_hidden, coeff, t.row_bytes(v, h));
                    }
                }
            }
            LinearWeight::W8R16 { r16, cols, .. } => {
                if vocab_vec.len() >= 1024 {
                    let chunk_size =
                        (vocab_vec.len() / rayon::current_num_threads().max(1)).max(1024);
                    let partials: Vec<Vec<f32>> = vocab_vec
                        .par_chunks(chunk_size)
                        .enumerate()
                        .map(|(chunk_idx, chunk)| {
                            let base = chunk_idx * chunk_size;
                            let mut local = vec![0.0_f32; h];
                            let mut row_f32 = vec![0.0_f32; h];
                            for (offset, &coeff) in chunk.iter().enumerate() {
                                if coeff.abs() < 1e-8 {
                                    continue;
                                }
                                r16.decode_row(0, base + offset, *cols, &mut row_f32);
                                for (dst, &val) in local.iter_mut().zip(row_f32.iter()) {
                                    *dst += coeff * val;
                                }
                            }
                            local
                        })
                        .collect();
                    for partial in partials {
                        for (dst, &val) in out_hidden.iter_mut().zip(partial.iter()) {
                            *dst += val;
                        }
                    }
                } else {
                    let mut row_f32 = vec![0.0_f32; h];
                    for (v, &coeff) in vocab_vec.iter().enumerate() {
                        if coeff.abs() < 1e-8 {
                            continue;
                        }
                        r16.decode_row(0, v, *cols, &mut row_f32);
                        for (dst, &val) in out_hidden.iter_mut().zip(row_f32.iter()) {
                            *dst += coeff * val;
                        }
                    }
                }
            }
            LinearWeight::W8G64 { data, cols, .. } => {
                let rb = w8_row_bytes(*cols);
                if vocab_vec.len() >= 1024 {
                    let chunk_size =
                        (vocab_vec.len() / rayon::current_num_threads().max(1)).max(1024);
                    let partials: Vec<Vec<f32>> = vocab_vec
                        .par_chunks(chunk_size)
                        .enumerate()
                        .map(|(chunk_idx, chunk)| {
                            let base = chunk_idx * chunk_size;
                            let mut local = vec![0.0_f32; h];
                            let mut row_f32 = vec![0.0_f32; h];
                            for (offset, &coeff) in chunk.iter().enumerate() {
                                if coeff.abs() < 1e-8 {
                                    continue;
                                }
                                decode_row_w8_g64(
                                    data.row_bytes(base + offset, rb),
                                    *cols,
                                    &mut row_f32,
                                );
                                for (dst, &val) in local.iter_mut().zip(row_f32.iter()) {
                                    *dst += coeff * val;
                                }
                            }
                            local
                        })
                        .collect();
                    for partial in partials {
                        for (dst, &val) in out_hidden.iter_mut().zip(partial.iter()) {
                            *dst += val;
                        }
                    }
                } else {
                    let mut row_f32 = vec![0.0_f32; h];
                    for (v, &coeff) in vocab_vec.iter().enumerate() {
                        if coeff.abs() < 1e-8 {
                            continue;
                        }
                        decode_row_w8_g64(data.row_bytes(v, rb), *cols, &mut row_f32);
                        for (dst, &val) in out_hidden.iter_mut().zip(row_f32.iter()) {
                            *dst += coeff * val;
                        }
                    }
                }
            }
            LinearWeight::FwhtW8Rc {
                storage,
                row_scales,
                col_scales,
                rows,
                cols,
            } => {
                if vocab_vec.len() >= 1024 {
                    let chunk_size =
                        (vocab_vec.len() / rayon::current_num_threads().max(1)).max(1024);
                    let partials: Vec<Vec<f32>> = vocab_vec
                        .par_chunks(chunk_size)
                        .enumerate()
                        .map(|(chunk_idx, chunk)| {
                            let base = chunk_idx * chunk_size;
                            let mut local = vec![0.0_f32; h];
                            let mut row_f32 = vec![0.0_f32; h];
                            for (offset, &coeff) in chunk.iter().enumerate() {
                                if coeff.abs() < 1e-8 {
                                    continue;
                                }
                                decode_row_fwht_w8_rc_i8(
                                    storage,
                                    row_scales,
                                    col_scales,
                                    0,
                                    *rows,
                                    *cols,
                                    base + offset,
                                    &mut row_f32,
                                );
                                for (dst, &val) in local.iter_mut().zip(row_f32.iter()) {
                                    *dst += coeff * val;
                                }
                            }
                            local
                        })
                        .collect();
                    for partial in partials {
                        for (dst, &val) in out_hidden.iter_mut().zip(partial.iter()) {
                            *dst += val;
                        }
                    }
                } else {
                    let mut row_f32 = vec![0.0_f32; h];
                    for (v, &coeff) in vocab_vec.iter().enumerate() {
                        if coeff.abs() < 1e-8 {
                            continue;
                        }
                        decode_row_fwht_w8_rc_i8(
                            storage,
                            row_scales,
                            col_scales,
                            0,
                            *rows,
                            *cols,
                            v,
                            &mut row_f32,
                        );
                        for (dst, &val) in out_hidden.iter_mut().zip(row_f32.iter()) {
                            *dst += coeff * val;
                        }
                    }
                }
                fwht_f32_in_place(out_hidden);
            }
            LinearWeight::FwhtW4G64 { .. } | LinearWeight::FwhtRegD4G32 { .. } => {
                unreachable!("lm_head validated bf16, w8_g64, or fwht_w8_rc on load");
            }
        }
    }

    /// Project a hidden state `[hidden_size]` through `lm_head` to vocabulary logits `[lm_head_vocab_size]`.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0_f32; self.config.lm_head_vocab_size];
        self.logits_into(hidden, &mut logits);
        logits
    }

    /// Run a single-token forward pass and write vocabulary logits `[lm_head_vocab_size]` into `out_logits`.
    pub fn forward_logits_into(&self, cache: &mut DecodeCache, token_id: u32, out_logits: &mut [f32]) {
        #[cfg(feature = "vulkan")]
        if let Some(vk) = &self.vulkan {
            let toks = [token_id];
            let mut items = [SpecSlotForwardItem {
                cache,
                tokens: &toks,
                logits_start: 0,
                spec_stash: None,
            }];
            vk.lock()
                .unwrap_or_else(|e| e.into_inner())
                .forward_multi_slot_core(self, &mut items, None, Some(out_logits))
                .expect("Vulkan forward_logits_into failed");
            return;
        }
        let mut hidden = [0.0_f32; 8192];
        let h = self.config.hidden_size;
        if h <= hidden.len() {
            self.forward_hidden_into(cache, token_id, &mut hidden[..h]);
            self.logits_into(&hidden[..h], out_logits);
        } else {
            let hid = self.forward_hidden(cache, token_id);
            self.logits_into(&hid, out_logits);
        }
    }

    /// Run a single-token forward pass and return vocabulary logits `[lm_head_vocab_size]`.
    pub fn forward_logits(&self, cache: &mut DecodeCache, token_id: u32) -> Vec<f32> {
        let mut logits = vec![0.0_f32; self.config.lm_head_vocab_size];
        self.forward_logits_into(cache, token_id, &mut logits);
        logits
    }

    /// Run a single-token forward pass with a [`HebbianDownAdapter`] and write logits into `out_logits`.
    pub fn forward_logits_with_hebbian_into(
        &self,
        cache: &mut DecodeCache,
        token_id: u32,
        hebbian: &mut HebbianDownAdapter,
        out_logits: &mut [f32],
    ) {
        let mut hidden = [0.0_f32; 8192];
        let h = self.config.hidden_size;
        if h <= hidden.len() {
            self.forward_hidden_with_hebbian_into(cache, token_id, hebbian, &mut hidden[..h]);
            self.logits_into(&hidden[..h], out_logits);
        } else {
            let hid = self.forward_hidden_with_hebbian(cache, token_id, hebbian);
            self.logits_into(&hid, out_logits);
        }
    }

    /// Run a single-token forward pass with a [`HebbianDownAdapter`] and return vocabulary logits.
    pub fn forward_logits_with_hebbian(
        &self,
        cache: &mut DecodeCache,
        token_id: u32,
        hebbian: &mut HebbianDownAdapter,
    ) -> Vec<f32> {
        let mut logits = vec![0.0_f32; self.config.lm_head_vocab_size];
        self.forward_logits_with_hebbian_into(cache, token_id, hebbian, &mut logits);
        logits
    }

    pub(crate) fn last_stateful_layer(&self) -> Option<usize> {
        self.layers
            .iter()
            .enumerate()
            .rev()
            .find(|(_, layer)| !matches!(layer.attn, LayerAttn::None) || layer.ple.is_some())
            .map(|(idx, _)| idx)
    }

    fn forward_chunk_layers(
        &self,
        cache: &mut DecodeCache,
        chunk: &[u32],
        b: &mut BatchScratch,
    ) {
        self.forward_chunk_prefix(cache, chunk, None, b);
    }

    fn forward_chunk_prefix(
        &self,
        cache: &mut DecodeCache,
        chunk: &[u32],
        last_stateful: Option<usize>,
        b: &mut BatchScratch,
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let hc_hidden = cfg.hc_count * hidden;
        let rope_half = self.rope_inv_freq.len();
        let t_len = chunk.len();
        let base_pos = cache.pos;
        for (t, &tok) in chunk.iter().enumerate() {
            assert!((tok as usize) < cfg.vocab_size, "token_id {tok} out of vocab");
            let emb_row = self.embed_tokens.row_bytes(tok as usize, hidden);
            decode_bf16_slice(emb_row, &mut b.mixed_all[..hidden]);
            for c in 0..cfg.hc_count {
                b.h_buf[t * hc_hidden + c * hidden..t * hc_hidden + (c + 1) * hidden]
                    .copy_from_slice(&b.mixed_all[..hidden]);
            }
            compute_rope_cos_sin(
                base_pos + t,
                &self.rope_inv_freq,
                &mut b.cos_all[t * rope_half..(t + 1) * rope_half],
                &mut b.sin_all[t * rope_half..(t + 1) * rope_half],
            );
        }

        let routing = cache.moe_routing;
        let limit = last_stateful.map_or(self.layers.len(), |idx| idx + 1);
        let ranges = [(0usize, t_len)];
        let mut one_slot = [SpecSlotForwardItem {
            cache,
            tokens: chunk,
            logits_start: t_len,
            spec_stash: None,
        }];
        prefetch_ple_before_layer0_multi(cfg, &self.layers[..limit], &one_slot, &ranges, t_len, b);
        let mut norm_ready = false;
        for (l_idx, layer) in self.layers[..limit].iter().enumerate() {
            if let Some(ple) = &layer.ple {
                step_ple_multi(cfg, ple, l_idx, &mut one_slot, &ranges, t_len, b);
                norm_ready = false;
            }

            let run_mlp = last_stateful.is_none_or(|idx| l_idx < idx);
            if let Some(attn_hc) = &layer.attn_hc {
                hc_mix_batch(cfg, attn_hc, t_len, b, true, norm_ready);
                match &layer.attn {
                    LayerAttn::Linear(gdn) => {
                        step_gdn_multi(cfg, &self.dispatch, gdn, l_idx, &mut one_slot, &ranges, t_len, b);
                    }
                    LayerAttn::Full(qsa) => {
                        step_qsa_multi(
                            cfg,
                            &self.rope_inv_freq,
                            qsa,
                            l_idx,
                            &mut one_slot,
                            &ranges,
                            t_len,
                            b,
                        );
                    }
                    LayerAttn::None => unreachable!("layer type mismatch between model and cache"),
                }
                if run_mlp {
                    hc_inject_and_norm_batch(cfg, t_len, &layer.mlp_hc.hc_norm, b);
                    norm_ready = true;
                } else {
                    hc_inject_batch(cfg, t_len, b);
                    norm_ready = false;
                }
            } else {
                debug_assert!(matches!(layer.attn, LayerAttn::None));
                debug_assert!(matches!(one_slot[0].cache.attn_states[l_idx], AttnState::None));
            }

            if run_mlp {
                hc_mix_batch(cfg, &layer.mlp_hc, t_len, b, true, norm_ready);
                step_moe_batch(cfg, &layer.mlp, t_len, b, BatchMoeRouting::Uniform(routing));
                if l_idx + 1 < limit && self.layers[l_idx + 1].ple.is_none() {
                    let next = &self.layers[l_idx + 1];
                    let nw = next
                        .attn_hc
                        .as_ref()
                        .map_or(&next.mlp_hc.hc_norm, |hc| &hc.hc_norm);
                    hc_inject_and_norm_batch(cfg, t_len, nw, b);
                    norm_ready = true;
                } else {
                    hc_inject_batch(cfg, t_len, b);
                    norm_ready = false;
                }
            }
        }

        one_slot[0].cache.pos += t_len;
        one_slot[0].cache.fed_tokens.extend_from_slice(chunk);
    }

    /// Prefill `token_ids` in batched chunks and write the final token's hidden state into `out_last_hidden`.
    pub fn prefill_tokens_into(
        &self,
        cache: &mut DecodeCache,
        token_ids: &[u32],
        out_last_hidden: &mut [f32],
    ) {
        self.prefill_tokens_with_progress_into(cache, token_ids, out_last_hidden, |_| {});
    }

    /// Prefill `token_ids` in batched chunks, skipping the post-attention MLP tail for non-final tokens,
    /// and report cumulative processed prompt tokens after each chunk.
    pub fn prefill_tokens_with_progress_into(
        &self,
        cache: &mut DecodeCache,
        token_ids: &[u32],
        out_last_hidden: &mut [f32],
        mut on_chunk_done: impl FnMut(usize),
    ) {
        const PREFILL_CHUNK: usize = 256;
        assert!(
            !token_ids.is_empty(),
            "prefill_tokens_into requires at least one token"
        );
        if token_ids.len() == 1 {
            self.forward_hidden_into(cache, token_ids[0], out_last_hidden);
            on_chunk_done(1);
            return;
        }
        #[cfg(feature = "vulkan")]
        if let Some(vk) = &self.vulkan {
            let mut eng = vk.lock().unwrap_or_else(|e| e.into_inner());
            let mut processed = 0usize;
            for chunk in token_ids.chunks(PREFILL_CHUNK) {
                let is_last = processed + chunk.len() == token_ids.len();
                let logits_start = if is_last { chunk.len() - 1 } else { chunk.len() };
                let mut items = [SpecSlotForwardItem {
                    cache,
                    tokens: chunk,
                    logits_start,
                    spec_stash: None,
                }];
                let oh = if is_last {
                    Some(&mut *out_last_hidden)
                } else {
                    None
                };
                eng.forward_multi_slot_core(self, &mut items, oh, None)
                    .expect("Vulkan prefill_tokens_with_progress_into failed");
                processed += chunk.len();
                on_chunk_done(processed);
            }
            return;
        }
        let Some(last_stateful) = self.last_stateful_layer() else {
            let prefix_len = token_ids.len() - 1;
            cache.pos += prefix_len;
            cache.fed_tokens.extend_from_slice(&token_ids[..prefix_len]);
            self.forward_hidden_into(cache, token_ids[prefix_len], out_last_hidden);
            on_chunk_done(token_ids.len());
            return;
        };

        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let hc_hidden = cfg.hc_count * hidden;
        let rope_half = self.rope_inv_freq.len();
        let max_t = token_ids.len().min(PREFILL_CHUNK);
        let mut b = BatchScratch::new(cfg, max_t, rope_half);
        let mut last_t_len = 0usize;
        let mut processed = 0usize;

        for chunk in token_ids.chunks(PREFILL_CHUNK) {
            last_t_len = chunk.len();
            self.forward_chunk_prefix(cache, chunk, Some(last_stateful), &mut b);
            processed += last_t_len;
            on_chunk_done(processed);
        }

        let routing = cache.moe_routing;
        let s = &mut cache.scratch;
        s.h_buf
            .copy_from_slice(&b.h_buf[(last_t_len - 1) * hc_hidden..last_t_len * hc_hidden]);
        let mut norm_ready = false;
        for (l_idx, layer) in self.layers.iter().enumerate().skip(last_stateful) {
            if l_idx > last_stateful {
                debug_assert!(layer.ple.is_none());
                debug_assert!(layer.attn_hc.is_none());
                debug_assert!(matches!(layer.attn, LayerAttn::None));
            }
            hc_mix_only(
                cfg,
                &layer.mlp_hc,
                &s.h_buf,
                &mut s.hc_norm_buf,
                &mut s.hc_norm_rot_buf,
                &mut s.hc_down_buf,
                &mut s.hc_down_rot_buf,
                &mut s.mixed_buf,
                Some(&mut s.hc_inject_buf),
                norm_ready,
            );
            step_moe(cfg, l_idx, &layer.mlp, s, None, routing);
            let next_nw = if l_idx + 1 < self.layers.len() {
                &self.layers[l_idx + 1].mlp_hc.hc_norm
            } else {
                &self.final_hc.hc_norm
            };
            hc_inject_and_norm_in_place(
                &mut s.h_buf,
                &s.sub_out_buf,
                &s.hc_inject_buf,
                next_nw,
                &mut s.hc_norm_buf,
                cfg,
            );
            norm_ready = true;
        }

        if let Some(mtp) = cache.mtp.as_mut() {
            mtp.reset();
            mtp.record_target_hidden(cache.pos - 1, &s.h_buf);
        }

        hc_mix_only(
            cfg,
            &self.final_hc,
            &s.h_buf,
            &mut s.hc_norm_buf,
            &mut s.hc_norm_rot_buf,
            &mut s.hc_down_buf,
            &mut s.hc_down_rot_buf,
            &mut s.mixed_buf,
            None,
            norm_ready,
        );
        out_last_hidden.copy_from_slice(&s.mixed_buf);
    }

    /// Run `token_ids` in batched chunks and write per-token logits `[token_ids.len(), lm_head_vocab_size]`.
    pub fn forward_logits_batch_into(
        &self,
        cache: &mut DecodeCache,
        token_ids: &[u32],
        out_logits_batch: &mut [f32],
    ) {
        const PREFILL_CHUNK: usize = 256;
        assert!(
            !token_ids.is_empty(),
            "forward_logits_batch_into requires at least one token"
        );
        let vocab = self.config.lm_head_vocab_size;
        assert_eq!(out_logits_batch.len(), token_ids.len() * vocab);
        if token_ids.len() == 1 {
            self.forward_logits_into(cache, token_ids[0], out_logits_batch);
            return;
        }
        #[cfg(feature = "vulkan")]
        if let Some(vk) = &self.vulkan {
            let mut eng = vk.lock().unwrap_or_else(|e| e.into_inner());
            let mut row_off = 0usize;
            for chunk in token_ids.chunks(PREFILL_CHUNK) {
                let t_len = chunk.len();
                let mut items = [SpecSlotForwardItem {
                    cache,
                    tokens: chunk,
                    logits_start: 0,
                    spec_stash: None,
                }];
                eng.forward_multi_slot_core(
                    self,
                    &mut items,
                    None,
                    Some(&mut out_logits_batch[row_off..row_off + t_len * vocab]),
                )
                .expect("Vulkan forward_logits_batch_into failed");
                row_off += t_len * vocab;
            }
            return;
        }
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let hc_hidden = cfg.hc_count * hidden;
        let rope_half = self.rope_inv_freq.len();
        let max_t = token_ids.len().clamp(8, PREFILL_CHUNK);
        let mut b = cache
            .spec_scratch
            .take()
            .filter(|s| s.max_t >= max_t)
            .unwrap_or_else(|| BatchScratch::new(cfg, max_t, rope_half));

        let mut row_off = 0usize;
        let mut last_chunk_len = 0usize;
        for chunk in token_ids.chunks(PREFILL_CHUNK) {
            let t_len = chunk.len();
            last_chunk_len = t_len;
            self.forward_chunk_layers(cache, chunk, &mut b);
            let s = &mut cache.scratch;
            for t in 0..t_len {
                let h_t = &b.h_buf[t * hc_hidden..(t + 1) * hc_hidden];
                hc_mix_only(
                    cfg,
                    &self.final_hc,
                    h_t,
                    &mut s.hc_norm_buf,
                    &mut s.hc_norm_rot_buf,
                    &mut s.hc_down_buf,
                    &mut s.hc_down_rot_buf,
                    &mut b.mixed_all[t * hidden..(t + 1) * hidden],
                    None,
                    false,
                );
            }
            if self.lm_head.is_fwht() {
                fwht_f32_batch(
                    &b.mixed_all[..t_len * hidden],
                    hidden,
                    t_len,
                    &mut b.mixed_rot_all[..t_len * hidden],
                );
                self.lm_head.matmat(
                    &b.mixed_rot_all[..t_len * hidden],
                    t_len,
                    &mut out_logits_batch[row_off..row_off + t_len * vocab],
                );
            } else {
                self.lm_head.matmat(
                    &b.mixed_all[..t_len * hidden],
                    t_len,
                    &mut out_logits_batch[row_off..row_off + t_len * vocab],
                );
            }
            row_off += t_len * vocab;
        }
        if let Some(mtp) = cache.mtp.as_mut() {
            mtp.reset();
            let last_t = last_chunk_len - 1;
            mtp.record_target_hidden(
                cache.pos - 1,
                &b.h_buf[last_t * hc_hidden..(last_t + 1) * hc_hidden],
            );
        }
        cache.spec_scratch = Some(b);
    }

    /// Prefill `token_ids` in batched chunks and write post-`final_hc` hidden states into
    /// `out_hidden` (`[positions.len(), hidden_size]`) only at the sorted `positions`.
    pub fn forward_hidden_at_positions_into(
        &self,
        cache: &mut DecodeCache,
        token_ids: &[u32],
        sorted_positions: &[usize],
        out_hidden: &mut [f32],
    ) {
        const PREFILL_CHUNK: usize = 256;
        assert!(
            !token_ids.is_empty(),
            "forward_hidden_at_positions_into requires at least one token"
        );
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let hc_hidden = cfg.hc_count * hidden;
        assert_eq!(out_hidden.len(), sorted_positions.len() * hidden);
        if sorted_positions.is_empty() {
            return;
        }
        let max_pos = *sorted_positions.last().unwrap();
        assert!(
            max_pos < token_ids.len(),
            "score position {max_pos} >= token len {}",
            token_ids.len()
        );
        let prefill = &token_ids[..=max_pos];
        if prefill.len() == 1 {
            self.forward_hidden_into(cache, prefill[0], &mut out_hidden[..hidden]);
            for row in 1..sorted_positions.len() {
                out_hidden.copy_within(0..hidden, row * hidden);
            }
            return;
        }
        #[cfg(feature = "vulkan")]
        if let Some(vk) = &self.vulkan {
            let mut eng = vk.lock().unwrap_or_else(|e| e.into_inner());
            let mut chunk_start = 0usize;
            let mut pos_idx = 0usize;
            let mut chunk_hidden = Vec::new();
            for chunk in prefill.chunks(PREFILL_CHUNK) {
                let t_len = chunk.len();
                let chunk_end = chunk_start + t_len;
                let has_pos =
                    pos_idx < sorted_positions.len() && sorted_positions[pos_idx] < chunk_end;
                let logits_start = if has_pos { 0 } else { t_len };
                if has_pos {
                    chunk_hidden.resize(t_len * hidden, 0.0);
                }
                let mut items = [SpecSlotForwardItem {
                    cache,
                    tokens: chunk,
                    logits_start,
                    spec_stash: None,
                }];
                eng.forward_multi_slot_core(
                    self,
                    &mut items,
                    has_pos.then_some(chunk_hidden.as_mut_slice()),
                    None,
                )
                .expect("Vulkan forward_hidden_at_positions_into failed");
                while pos_idx < sorted_positions.len() && sorted_positions[pos_idx] < chunk_end {
                    let p = sorted_positions[pos_idx];
                    assert!(
                        p >= chunk_start,
                        "sorted_positions must be non-decreasing (saw {p} after {chunk_start})"
                    );
                    let local_t = p - chunk_start;
                    out_hidden[pos_idx * hidden..(pos_idx + 1) * hidden]
                        .copy_from_slice(&chunk_hidden[local_t * hidden..(local_t + 1) * hidden]);
                    pos_idx += 1;
                }
                chunk_start = chunk_end;
            }
            return;
        }

        let rope_half = self.rope_inv_freq.len();
        let max_t = prefill.len().clamp(8, PREFILL_CHUNK);
        let mut b = cache
            .spec_scratch
            .take()
            .filter(|s| s.max_t >= max_t)
            .unwrap_or_else(|| BatchScratch::new(cfg, max_t, rope_half));

        let mut chunk_start = 0usize;
        let mut pos_idx = 0usize;
        let mut last_chunk_len = 0usize;
        for chunk in prefill.chunks(PREFILL_CHUNK) {
            let t_len = chunk.len();
            last_chunk_len = t_len;
            let chunk_end = chunk_start + t_len;
            self.forward_chunk_layers(cache, chunk, &mut b);
            let s = &mut cache.scratch;
            while pos_idx < sorted_positions.len() && sorted_positions[pos_idx] < chunk_end {
                let p = sorted_positions[pos_idx];
                assert!(
                    p >= chunk_start,
                    "sorted_positions must be non-decreasing (saw {p} after {chunk_start})"
                );
                let local_t = p - chunk_start;
                let h_t = &b.h_buf[local_t * hc_hidden..(local_t + 1) * hc_hidden];
                hc_mix_only(
                    cfg,
                    &self.final_hc,
                    h_t,
                    &mut s.hc_norm_buf,
                    &mut s.hc_norm_rot_buf,
                    &mut s.hc_down_buf,
                    &mut s.hc_down_rot_buf,
                    &mut out_hidden[pos_idx * hidden..(pos_idx + 1) * hidden],
                    None,
                    false,
                );
                pos_idx += 1;
            }
            chunk_start = chunk_end;
        }
        if let Some(mtp) = cache.mtp.as_mut() {
            mtp.reset();
            let last_t = last_chunk_len - 1;
            mtp.record_target_hidden(
                cache.pos - 1,
                &b.h_buf[last_t * hc_hidden..(last_t + 1) * hc_hidden],
            );
        }
        cache.spec_scratch = Some(b);
    }

    /// Allocate reusable batch buffers for [`Self::forward_multi_slot_into`].
    pub fn new_multi_slot_scratch(&self, max_tokens: usize) -> MultiSlotScratch {
        assert!(max_tokens > 0, "max_tokens must be positive");
        MultiSlotScratch(BatchScratch::new(
            &self.config,
            max_tokens,
            self.rope_inv_freq.len(),
        ))
    }

    /// Execute one batched forward step across multiple independent sequence slots,
    /// sharing all dense, MoE, and `lm_head` weight reads across slots while keeping
    /// each slot's PLE, GDN, and KV states strictly isolated.
    pub fn forward_multi_slot_into(
        &self,
        slots: &mut [SlotForwardItem<'_>],
        scratch: &mut MultiSlotScratch,
        out_logits: &mut [f32],
    ) {
        let mut spec_slots: Vec<SpecSlotForwardItem<'_>> = slots
            .iter_mut()
            .map(|s| SpecSlotForwardItem {
                cache: &mut *s.cache,
                tokens: s.tokens,
                logits_start: s.logits_start,
                spec_stash: None,
            })
            .collect();
        self.forward_multi_slot_core(&mut spec_slots, &mut scratch.0, None, Some(out_logits));
    }

    /// Same as [`Self::forward_multi_slot_into`], also copying the post-`final_hc` hidden states
    /// (`[n_out, hidden_size]`) into `out_hidden` so callers can apply output-head adapters.
    pub fn forward_multi_slot_with_hidden_into(
        &self,
        slots: &mut [SlotForwardItem<'_>],
        scratch: &mut MultiSlotScratch,
        out_hidden: &mut [f32],
        out_logits: &mut [f32],
    ) {
        let mut spec_slots: Vec<SpecSlotForwardItem<'_>> = slots
            .iter_mut()
            .map(|s| SpecSlotForwardItem {
                cache: &mut *s.cache,
                tokens: s.tokens,
                logits_start: s.logits_start,
                spec_stash: None,
            })
            .collect();
        self.forward_multi_slot_core(
            &mut spec_slots,
            &mut scratch.0,
            Some(out_hidden),
            Some(out_logits),
        );
    }

    /// Execute one batched multi-slot forward step where any slot with `spec_stash: Some(..)`
    /// defers PLE/GDN/QSA state commit into its stash until [`Self::commit_spec_verify`] is called.
    pub fn forward_multi_slot_with_spec_into(
        &self,
        slots: &mut [SpecSlotForwardItem<'_>],
        scratch: &mut MultiSlotScratch,
        out_logits: &mut [f32],
    ) {
        self.forward_multi_slot_core(slots, &mut scratch.0, None, Some(out_logits));
    }

    /// Same as [`Self::forward_multi_slot_with_spec_into`], also copying post-`final_hc` hidden
    /// states (`[n_out, hidden_size]`) into `out_hidden`.
    pub fn forward_multi_slot_with_spec_and_hidden_into(
        &self,
        slots: &mut [SpecSlotForwardItem<'_>],
        scratch: &mut MultiSlotScratch,
        out_hidden: &mut [f32],
        out_logits: &mut [f32],
    ) {
        self.forward_multi_slot_core(slots, &mut scratch.0, Some(out_hidden), Some(out_logits));
    }

    /// Same as [`Self::forward_multi_slot_with_spec_into`], writing only post-`final_hc` hidden
    /// states (`[n_out, hidden_size]`) into `out_hidden` and skipping full-vocab `lm_head`.
    pub fn forward_multi_slot_with_spec_hidden_only_into(
        &self,
        slots: &mut [SpecSlotForwardItem<'_>],
        scratch: &mut MultiSlotScratch,
        out_hidden: &mut [f32],
    ) {
        self.forward_multi_slot_core(slots, &mut scratch.0, Some(out_hidden), None);
    }

    /// Run a single-slot speculative verification pass over `token_ids` without permanently
    /// mutating PLE/GDN recurrent state, populating `stash` for subsequent [`Self::commit_spec_verify`].
    pub fn forward_spec_verify_into(
        &self,
        cache: &mut DecodeCache,
        token_ids: &[u32],
        stash: &mut SpecVerifyStash,
        out_logits_batch: &mut [f32],
    ) {
        assert!(
            !token_ids.is_empty(),
            "forward_spec_verify_into requires at least one token"
        );
        let vocab = self.config.lm_head_vocab_size;
        assert_eq!(out_logits_batch.len(), token_ids.len() * vocab);
        let max_t = token_ids.len().max(8);
        let rope_half = self.rope_inv_freq.len();
        let mut b = cache
            .spec_scratch
            .take()
            .filter(|s| s.max_t >= max_t)
            .unwrap_or_else(|| BatchScratch::new(&self.config, max_t, rope_half));
        {
            let mut items = [SpecSlotForwardItem {
                cache,
                tokens: token_ids,
                logits_start: 0,
                spec_stash: Some(stash),
            }];
            self.forward_multi_slot_core(&mut items, &mut b, None, Some(out_logits_batch));
        }
        cache.spec_scratch = Some(b);
    }

    /// Same as [`Self::forward_spec_verify_into`], writing post-`final_hc` hidden states
    /// (`[token_ids.len(), hidden_size]`) into `out_hidden_batch` and skipping full `lm_head`.
    pub fn forward_spec_verify_hidden_into(
        &self,
        cache: &mut DecodeCache,
        token_ids: &[u32],
        stash: &mut SpecVerifyStash,
        out_hidden_batch: &mut [f32],
    ) {
        assert!(
            !token_ids.is_empty(),
            "forward_spec_verify_hidden_into requires at least one token"
        );
        assert_eq!(
            Some(out_hidden_batch.len()),
            token_ids.len().checked_mul(self.config.hidden_size)
        );
        let max_t = token_ids.len().max(8);
        let rope_half = self.rope_inv_freq.len();
        let mut b = cache
            .spec_scratch
            .take()
            .filter(|s| s.max_t >= max_t)
            .unwrap_or_else(|| BatchScratch::new(&self.config, max_t, rope_half));
        {
            let mut items = [SpecSlotForwardItem {
                cache,
                tokens: token_ids,
                logits_start: 0,
                spec_stash: Some(stash),
            }];
            self.forward_multi_slot_core(&mut items, &mut b, Some(out_hidden_batch), None);
        }
        cache.spec_scratch = Some(b);
    }

    /// Commit the first `commit_len` (`0..=stash.len()`) verified tokens from `stash` directly
    /// into `cache` (PLE, GDN, QSA, `pos`, `fed_tokens`) without re-running the 40-layer forward pass.
    pub fn commit_spec_verify(
        &self,
        cache: &mut DecodeCache,
        stash: &SpecVerifyStash,
        commit_len: usize,
    ) {
        let total_len = stash.tokens.len();
        assert!(
            commit_len <= total_len,
            "commit_len {commit_len} exceeds stashed token len {total_len}"
        );
        assert_eq!(
            cache.pos, stash.base_pos,
            "commit_spec_verify cache.pos {} != stash base_pos {}",
            cache.pos, stash.base_pos
        );
        #[cfg(feature = "vulkan")]
        if let Some(vk) = &self.vulkan {
            let ckpt = stash.gpu_ckpt.as_ref().expect("gpu_ckpt missing on spec stash");
            let ple_meta = stash.ple_meta.as_ref().expect("ple_meta missing on spec stash");
            if commit_len == total_len {
                cache.pos += commit_len;
                cache.fed_tokens.extend_from_slice(&stash.tokens[..commit_len]);
                return;
            }
            for (ple_opt, meta_opt) in cache.ple_states.iter_mut().zip(ple_meta.iter()) {
                if let (Some(ple), Some((hist, hist_len, head))) = (ple_opt.as_mut(), meta_opt.as_ref()) {
                    ple.hist.clone_from(hist);
                    ple.hist_len = *hist_len;
                    ple.conv_ring_head = *head;
                }
            }
            let gpu = cache.gpu_state.as_mut().expect("gpu_state missing");
            gpu.restore_checkpoint(ckpt);
            if commit_len > 0 {
                let mut items = [SpecSlotForwardItem {
                    cache,
                    tokens: &stash.tokens[..commit_len],
                    logits_start: commit_len,
                    spec_stash: None,
                }];
                vk.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .forward_multi_slot_core(self, &mut items, None, None)
                    .expect("Vulkan commit_spec_verify replay failed");
            }
            return;
        }
        let cfg = &self.config;
        let hc_hidden = cfg.hc_count * cfg.hidden_size;

        // 1) PLE layers: advance n-gram history and ring buffer for `0..commit_len`.
        if commit_len > 0 {
            let eos = cfg.eos_token_id;
            let ctx_len = cfg.ngram_size - 1;
            for (l_idx, ple_opt) in cache.ple_states.iter_mut().enumerate() {
                if let (Some(state), Some(ps)) = (
                    ple_opt.as_mut(),
                    stash.ple_layers.get(l_idx).and_then(|o| o.as_ref()),
                ) {
                    for &tok in &stash.tokens[..commit_len] {
                        ple_advance_hist(&mut state.hist, &mut state.hist_len, tok, eos, ctx_len);
                    }
                    let sl = state.conv_state_len;
                    if sl > 0 {
                        let head0 = state.conv_ring_head;
                        let start_lt = commit_len.saturating_sub(sl);
                        for lt in start_lt..commit_len {
                            let dst_slot = (head0 + lt) % sl;
                            state.conv_state
                                [dst_slot * hc_hidden..(dst_slot + 1) * hc_hidden]
                                .copy_from_slice(&ps.conv_in[lt * hc_hidden..(lt + 1) * hc_hidden]);
                        }
                        state.conv_ring_head = (head0 + commit_len) % sl;
                    }
                }
            }
        }

        // 2) GDN layers: commit `conv_state` and `recurrent_state` across ALL GDN layers/heads in ONE dispatch.
        if commit_len > 0 {
            let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
            let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
            let conv_dim = key_dim * 2 + val_dim;
            let k_head_dim = cfg.linear_key_head_dim;
            let v_head_dim = cfg.linear_value_head_dim;
            let nv = cfg.linear_num_value_heads;
            let n_kh = cfg.linear_num_key_heads;
            let v_per_k = nv / n_kh;
            let state_len = cfg.linear_conv_kernel_dim - 1;
            let head_stride = k_head_dim * v_head_dim;

            let mut gdn_jobs: Vec<(SendMutPtr, SendMutPtr, &GdnSpecStash)> = Vec::new();
            for (l_idx, attn_state) in cache.attn_states.iter_mut().enumerate() {
                if let (
                    AttnState::Linear {
                        conv_state,
                        recurrent_state,
                    },
                    Some(gs),
                ) = (
                    attn_state,
                    stash.gdn_layers.get(l_idx).and_then(|o| o.as_ref()),
                ) {
                    gdn_jobs.push((
                        SendMutPtr(conv_state.as_mut_ptr()),
                        SendMutPtr(recurrent_state.as_mut_ptr()),
                        gs,
                    ));
                }
            }
            if !gdn_jobs.is_empty() {
                #[cfg(target_arch = "x86_64")]
                let use_128_avx512 = k_head_dim == 128
                    && v_head_dim == 128
                    && std::arch::is_x86_feature_detected!("avx512f");
                #[cfg(not(target_arch = "x86_64"))]
                let use_128_avx512 = false;

                let jobs_ref = gdn_jobs.as_slice();
                pool::parallel_for_dynamic(jobs_ref.len() * nv, |task_idx| {
                    let gi = task_idx / nv;
                    let vh = task_idx % nv;
                    let kh = vh / v_per_k;
                    let (conv_ptr, rec_ptr, gs) = jobs_ref[gi];

                    if vh == 0 && state_len > 0 {
                        // SAFETY: Only `vh == 0` accesses layer `gi`'s SoA `[state_len][conv_dim]` `conv_state`.
                        let conv_state = unsafe {
                            std::slice::from_raw_parts_mut({ conv_ptr }.0, conv_dim * state_len)
                        };
                        if commit_len >= state_len {
                            let base_lt = commit_len - state_len;
                            for j in 0..state_len {
                                conv_state[j * conv_dim..(j + 1) * conv_dim].copy_from_slice(
                                    &gs.conv_in
                                        [(base_lt + j) * conv_dim..(base_lt + j + 1) * conv_dim],
                                );
                            }
                        } else {
                            conv_state.copy_within(commit_len * conv_dim..state_len * conv_dim, 0);
                            for j in 0..commit_len {
                                let dst_tap = state_len - commit_len + j;
                                conv_state[dst_tap * conv_dim..(dst_tap + 1) * conv_dim]
                                    .copy_from_slice(&gs.conv_in[j * conv_dim..(j + 1) * conv_dim]);
                            }
                        }
                    }

                    // SAFETY: Each `(gi, vh)` owns a strictly disjoint `head_stride` slice of `recurrent_state`.
                    let s_mat = unsafe {
                        std::slice::from_raw_parts_mut(
                            { rec_ptr }.0.add(vh * head_stride),
                            head_stride,
                        )
                    };
                    if use_128_avx512 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            gdn_commit_head_128_tiled_avx512(
                                s_mat,
                                gs.k.as_ptr(),
                                key_dim,
                                gs.v.as_ptr(),
                                val_dim,
                                kh,
                                vh,
                                &gs.betas,
                                &gs.decays,
                                nv,
                                commit_len,
                            );
                        }
                    } else {
                        for local_t in 0..commit_len {
                            let k_vec = &gs.k[local_t * key_dim + kh * k_head_dim
                                ..local_t * key_dim + (kh + 1) * k_head_dim];
                            let v_vec = &gs.v[local_t * val_dim + vh * v_head_dim
                                ..local_t * val_dim + (vh + 1) * v_head_dim];
                            let beta = gs.betas[local_t * nv + vh];
                            let decay = gs.decays[local_t * nv + vh];
                            gdn_commit_head_scalar(
                                s_mat, k_head_dim, v_head_dim, k_vec, v_vec, beta, decay,
                            );
                        }
                    }
                });
            }
        }

        // 3) QSA layers: O(1) truncate `k_cache`/`v_cache` and restore/replay indexer tail on partial commit.
        let i_hd = cfg.indexer_head_dim;
        let compress_ratio = cfg.indexer_compress_ratio;
        let eps = cfg.rms_norm_eps;
        let s = &mut cache.scratch;
        for (l_idx, attn_state) in cache.attn_states.iter_mut().enumerate() {
            if let (
                AttnState::Full {
                    k_cache,
                    v_cache,
                    compressed_k,
                    tail_k,
                    tail_len,
                    tail_start_pos,
                },
                Some(qs),
            ) = (
                attn_state,
                stash.qsa_layers.get(l_idx).and_then(|o| o.as_ref()),
            ) {
                k_cache.truncate_tokens(qs.orig_k_len + commit_len);
                v_cache.truncate_tokens(qs.orig_v_len + commit_len);
                if commit_len < total_len {
                    compressed_k.truncate(qs.orig_compressed_k_len);
                    tail_k.clone_from(&qs.orig_tail_k);
                    *tail_len = qs.orig_tail_len;
                    *tail_start_pos = qs.orig_tail_start_pos;
                    if commit_len > 0 {
                        let LayerAttn::Full(qsa) = &self.layers[l_idx].attn else {
                            unreachable!("layer type mismatch between model and cache");
                        };
                        for local_t in 0..commit_len {
                            let pos = stash.base_pos + local_t;
                            let ik = &qs.ik[local_t * i_hd..(local_t + 1) * i_hd];
                            if *tail_len == 0 {
                                *tail_start_pos = pos;
                            }
                            tail_k[*tail_len * i_hd..(*tail_len + 1) * i_hd].copy_from_slice(ik);
                            *tail_len += 1;
                            if *tail_len == compress_ratio {
                                s.qsa_k_mean_buf.fill(0.0);
                                for r in 0..compress_ratio {
                                    let src = &tail_k[r * i_hd..(r + 1) * i_hd];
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
                                    *tail_start_pos,
                                    &self.rope_inv_freq,
                                    &mut s.cos_g_buf,
                                    &mut s.sin_g_buf,
                                );
                                apply_partial_rope_in_place(
                                    &mut s.qsa_k_comp_buf,
                                    &s.cos_g_buf,
                                    &s.sin_g_buf,
                                );
                                compressed_k.extend_from_slice(&s.qsa_k_comp_buf);
                                *tail_len = 0;
                            }
                        }
                    }
                }
            }
        }

        // 4) Advance sequence position, token history, and committed MTP hidden states.
        cache.pos = stash.base_pos + commit_len;
        cache.fed_tokens.extend_from_slice(&stash.tokens[..commit_len]);
        if let Some(mtp) = cache.mtp.as_mut() {
            mtp.record_spec_commit(stash.base_pos, &stash.tokens, &stash.mtp_hidden, commit_len);
        }
    }

    fn forward_multi_slot_core(
        &self,
        slots: &mut [SpecSlotForwardItem<'_>],
        b: &mut BatchScratch,
        out_hidden: Option<&mut [f32]>,
        out_logits: Option<&mut [f32]>,
    ) {
        if slots.is_empty() {
            if let Some(ol) = out_logits {
                assert!(ol.is_empty());
            }
            if let Some(oh) = out_hidden {
                assert!(oh.is_empty());
            }
            return;
        }
        #[cfg(feature = "vulkan")]
        if let Some(vk) = &self.vulkan {
            for slot in slots.iter_mut() {
                if let Some(stash) = slot.spec_stash.as_deref_mut() {
                    stash.ple_meta = Some(
                        slot.cache
                            .ple_states
                            .iter()
                            .map(|o| {
                                o.as_ref()
                                    .map(|p| (p.hist.clone(), p.hist_len, p.conv_ring_head))
                            })
                            .collect(),
                    );
                }
            }
            vk.lock()
                .unwrap_or_else(|e| e.into_inner())
                .forward_multi_slot_core(self, slots, out_hidden, out_logits)
                .expect("Vulkan forward_multi_slot_core failed");
            return;
        }
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let hc_hidden = cfg.hc_count * hidden;
        let vocab = cfg.lm_head_vocab_size;
        let rope_half = self.rope_inv_freq.len();

        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(slots.len());
        let mut t_total = 0usize;
        let mut n_out = 0usize;
        for slot in slots.iter_mut() {
            assert!(
                !slot.tokens.is_empty(),
                "forward_multi_slot_into slot must contain at least one token"
            );
            assert!(
                slot.logits_start <= slot.tokens.len(),
                "slot logits_start {} exceeds token len {}",
                slot.logits_start,
                slot.tokens.len()
            );
            if let Some(stash) = slot.spec_stash.as_deref_mut() {
                stash.base_pos = slot.cache.pos;
                stash.tokens.clear();
                stash.tokens.extend_from_slice(slot.tokens);
                stash.ple_layers.resize_with(self.layers.len(), || None);
                stash.gdn_layers.resize_with(self.layers.len(), || None);
                stash.qsa_layers.resize_with(self.layers.len(), || None);
                stash.mtp_hidden.clear();
            }
            let start = t_total;
            t_total += slot.tokens.len();
            n_out += slot.tokens.len() - slot.logits_start;
            ranges.push((start, t_total));
        }
        assert!(
            t_total <= b.max_t,
            "multi-slot batch tokens {t_total} exceed scratch capacity {}",
            b.max_t
        );
        if let Some(ol) = out_logits.as_deref() {
            assert_eq!(ol.len(), n_out * vocab);
        }
        if let Some(oh) = out_hidden.as_deref() {
            assert_eq!(oh.len(), n_out * hidden);
        }

        if slots.len() == 1
            && slots[0].tokens.len() == 1
            && slots[0].logits_start == 0
            && slots[0].spec_stash.is_none()
        {
            match (out_hidden, out_logits) {
                (Some(oh), Some(ol)) => {
                    self.forward_hidden_into(slots[0].cache, slots[0].tokens[0], oh);
                    self.logits_into(oh, ol);
                }
                (Some(oh), None) => {
                    self.forward_hidden_into(slots[0].cache, slots[0].tokens[0], oh);
                }
                (None, Some(ol)) => {
                    self.forward_logits_into(slots[0].cache, slots[0].tokens[0], ol);
                }
                (None, None) => {
                    self.forward_hidden_into(
                        slots[0].cache,
                        slots[0].tokens[0],
                        &mut b.mixed_all[..hidden],
                    );
                }
            }
            return;
        }

        // Embed all tokens and compute per-slot RoPE cos/sin tables.
        let first_routing = slots[0].cache.moe_routing;
        let batch_routing = if slots.iter().all(|s| s.cache.moe_routing == first_routing) {
            BatchMoeRouting::Uniform(first_routing)
        } else {
            for (slot, &(start, end)) in slots.iter().zip(ranges.iter()) {
                b.moe_tok_routing[start..end].fill(slot.cache.moe_routing);
            }
            BatchMoeRouting::ScratchPerToken
        };
        for (slot, &(start, _)) in slots.iter().zip(ranges.iter()) {
            let base_pos = slot.cache.pos;
            for (local_t, &tok) in slot.tokens.iter().enumerate() {
                assert!((tok as usize) < cfg.vocab_size, "token_id {tok} out of vocab");
                let t = start + local_t;
                let emb_row = self.embed_tokens.row_bytes(tok as usize, hidden);
                decode_bf16_slice(emb_row, &mut b.mixed_all[..hidden]);
                for c in 0..cfg.hc_count {
                    b.h_buf[t * hc_hidden + c * hidden..t * hc_hidden + (c + 1) * hidden]
                        .copy_from_slice(&b.mixed_all[..hidden]);
                }
                compute_rope_cos_sin(
                    base_pos + local_t,
                    &self.rope_inv_freq,
                    &mut b.cos_all[t * rope_half..(t + 1) * rope_half],
                    &mut b.sin_all[t * rope_half..(t + 1) * rope_half],
                );
            }
        }

        let last_stateful = self.last_stateful_layer();
        let limit = last_stateful.map_or(self.layers.len(), |idx| idx + 1);
        prefetch_ple_before_layer0_multi(cfg, &self.layers[..limit], slots, &ranges, t_total, b);
        let mut norm_ready = false;
        for (l_idx, layer) in self.layers[..limit].iter().enumerate() {
            if let Some(ple) = &layer.ple {
                step_ple_multi(cfg, ple, l_idx, slots, &ranges, t_total, b);
                norm_ready = false;
            }
            let run_mlp = last_stateful.is_none_or(|idx| l_idx < idx);
            if let Some(attn_hc) = &layer.attn_hc {
                hc_mix_batch(cfg, attn_hc, t_total, b, true, norm_ready);
                match &layer.attn {
                    LayerAttn::Linear(gdn) => {
                        step_gdn_multi(cfg, &self.dispatch, gdn, l_idx, slots, &ranges, t_total, b);
                    }
                    LayerAttn::Full(qsa) => {
                        step_qsa_multi(
                            cfg,
                            &self.rope_inv_freq,
                            qsa,
                            l_idx,
                            slots,
                            &ranges,
                            t_total,
                            b,
                        );
                    }
                    LayerAttn::None => unreachable!("attn_hc present with LayerAttn::None"),
                }
                if run_mlp {
                    hc_inject_and_norm_batch(cfg, t_total, &layer.mlp_hc.hc_norm, b);
                    norm_ready = true;
                } else {
                    hc_inject_batch(cfg, t_total, b);
                    norm_ready = false;
                }
            } else {
                debug_assert!(matches!(layer.attn, LayerAttn::None));
            }
            if run_mlp {
                hc_mix_batch(cfg, &layer.mlp_hc, t_total, b, true, norm_ready);
                step_moe_batch(cfg, &layer.mlp, t_total, b, batch_routing);
                if l_idx + 1 < limit && self.layers[l_idx + 1].ple.is_none() {
                    let next = &self.layers[l_idx + 1];
                    let nw = next
                        .attn_hc
                        .as_ref()
                        .map_or(&next.mlp_hc.hc_norm, |hc| &hc.hc_norm);
                    hc_inject_and_norm_batch(cfg, t_total, nw, b);
                    norm_ready = true;
                } else {
                    hc_inject_batch(cfg, t_total, b);
                    norm_ready = false;
                }
            }
        }

        // Advance cache positions and fed token history only for non-deferred slots.
        for slot in slots.iter_mut() {
            if slot.spec_stash.is_none() {
                slot.cache.pos += slot.tokens.len();
                slot.cache.fed_tokens.extend_from_slice(slot.tokens);
                if (slot.tokens.len() > 1 || slot.logits_start == slot.tokens.len())
                    && let Some(mtp) = slot.cache.mtp.as_mut()
                {
                    mtp.reset();
                }
            }
        }

        if n_out == 0 {
            return;
        }

        // Compact only tokens requesting logits before running tail MLP layers + final_hc + lm_head.
        if n_out < t_total {
            let compact_routing = matches!(batch_routing, BatchMoeRouting::ScratchPerToken);
            let mut dst_t = 0usize;
            for (slot, &(start, _)) in slots.iter().zip(ranges.iter()) {
                for local_t in slot.logits_start..slot.tokens.len() {
                    let src_t = start + local_t;
                    if dst_t != src_t {
                        let (head, tail) = b.h_buf.split_at_mut(src_t * hc_hidden);
                        head[dst_t * hc_hidden..(dst_t + 1) * hc_hidden]
                            .copy_from_slice(&tail[..hc_hidden]);
                        if compact_routing {
                            b.moe_tok_routing[dst_t] = b.moe_tok_routing[src_t];
                        }
                    }
                    dst_t += 1;
                }
            }
            debug_assert_eq!(dst_t, n_out);
        }

        let mut tail_norm_ready = false;
        if let Some(ls) = last_stateful {
            let tail_layers = &self.layers[ls..];
            for (ti, layer) in tail_layers.iter().enumerate() {
                hc_mix_batch(cfg, &layer.mlp_hc, n_out, b, true, tail_norm_ready);
                step_moe_batch(cfg, &layer.mlp, n_out, b, batch_routing);
                let next_nw = if ti + 1 < tail_layers.len() {
                    &tail_layers[ti + 1].mlp_hc.hc_norm
                } else {
                    &self.final_hc.hc_norm
                };
                hc_inject_and_norm_batch(cfg, n_out, next_nw, b);
                tail_norm_ready = true;
            }
        }

        {
            let mut out_row = 0usize;
            for slot in slots.iter_mut() {
                let slot_out = slot.tokens.len() - slot.logits_start;
                if slot_out > 0 {
                    if let Some(stash) = slot.spec_stash.as_deref_mut() {
                        if slot.cache.mtp.is_some() && slot.logits_start == 0 {
                            let need = slot_out * hc_hidden;
                            stash.mtp_hidden.resize(need, 0.0);
                            stash.mtp_hidden.copy_from_slice(
                                &b.h_buf[out_row * hc_hidden..(out_row + slot_out) * hc_hidden],
                            );
                        } else {
                            stash.mtp_hidden.clear();
                        }
                    } else if let Some(mtp) = slot.cache.mtp.as_mut() {
                        let last_row = out_row + slot_out - 1;
                        mtp.record_target_hidden(
                            slot.cache.pos - 1,
                            &b.h_buf[last_row * hc_hidden..(last_row + 1) * hc_hidden],
                        );
                    }
                    out_row += slot_out;
                }
            }
            debug_assert_eq!(out_row, n_out);
        }

        hc_mix_batch(cfg, &self.final_hc, n_out, b, false, tail_norm_ready);
        if let Some(oh) = out_hidden {
            oh.copy_from_slice(&b.mixed_all[..n_out * hidden]);
        }
        if let Some(ol) = out_logits {
            if self.lm_head.is_fwht() {
                fwht_f32_batch(
                    &b.mixed_all[..n_out * hidden],
                    hidden,
                    n_out,
                    &mut b.mixed_rot_all[..n_out * hidden],
                );
                self.lm_head
                    .matmat(&b.mixed_rot_all[..n_out * hidden], n_out, ol);
            } else {
                self.lm_head
                    .matmat(&b.mixed_all[..n_out * hidden], n_out, ol);
            }
        }
    }
}

/// Reusable scratch buffers for multi-slot batched forward passes.
pub struct MultiSlotScratch(BatchScratch);

impl MultiSlotScratch {
    #[inline]
    pub(crate) fn inner_mut(&mut self) -> &mut BatchScratch {
        &mut self.0
    }
}

struct PleSpecStash {
    conv_in: Vec<f32>,
}

struct GdnSpecStash {
    conv_in: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    betas: Vec<f32>,
    decays: Vec<f32>,
}

struct QsaSpecStash {
    orig_k_len: usize,
    orig_v_len: usize,
    orig_compressed_k_len: usize,
    orig_tail_k: Vec<f32>,
    orig_tail_len: usize,
    orig_tail_start_pos: usize,
    ik: Vec<f32>,
}

/// Reusable per-slot deferred-commit stash populated during speculative verification so only
/// accepted tokens are committed into PLE/GDN/QSA state (eliminating 63 MiB checkpoints and
/// full 40-layer replay passes).
#[derive(Default)]
pub struct SpecVerifyStash {
    pub(crate) base_pos: usize,
    pub(crate) tokens: Vec<u32>,
    ple_layers: Vec<Option<PleSpecStash>>,
    gdn_layers: Vec<Option<GdnSpecStash>>,
    qsa_layers: Vec<Option<QsaSpecStash>>,
    mtp_hidden: Vec<f32>,
    #[cfg(feature = "vulkan")]
    pub(crate) gpu_ckpt: Option<crate::vulkan::GpuCheckpoint>,
    #[cfg(feature = "vulkan")]
    pub(crate) ple_meta: Option<Vec<Option<PleSpecMeta>>>,
}

#[cfg(feature = "vulkan")]
type PleSpecMeta = (Vec<u32>, usize, usize);

impl SpecVerifyStash {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// One sequence slot's tokens and KV/state cache participating in [`Qwen4Model::forward_multi_slot_into`].
pub struct SlotForwardItem<'a> {
    pub cache: &'a mut DecodeCache,
    pub tokens: &'a [u32],
    /// Local token index `[logits_start..tokens.len()]` for which tail MLP and `lm_head` logits are computed.
    /// Set to `tokens.len()` to skip tail MLP and logits on non-final prefill chunks.
    pub logits_start: usize,
}

/// One sequence slot participating in [`Qwen4Model::forward_multi_slot_with_spec_into`],
/// optionally deferring state commit into `spec_stash`.
pub struct SpecSlotForwardItem<'a> {
    pub cache: &'a mut DecodeCache,
    pub tokens: &'a [u32],
    pub logits_start: usize,
    pub spec_stash: Option<&'a mut SpecVerifyStash>,
}

#[inline]
fn ple_advance_hist(
    hist: &mut [u32],
    hist_len: &mut usize,
    token_id: u32,
    eos: u32,
    ctx_len: usize,
) {
    if token_id == eos {
        *hist_len = 0;
    } else if *hist_len < ctx_len {
        hist[*hist_len] = token_id;
        *hist_len += 1;
    } else {
        hist.copy_within(1..ctx_len, 0);
        hist[ctx_len - 1] = token_id;
    }
}

#[inline]
pub(crate) fn ple_compute_token_rows(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    hist: &mut [u32],
    hist_len: &mut usize,
    token_id: u32,
    out_rows: &mut [usize],
) {
    let eos = cfg.eos_token_id;
    let ctx_len = cfg.ngram_size - 1;
    let mut shifted = [0_i64; 8];
    assert!(cfg.ngram_size <= shifted.len());
    shifted[0] = token_id as i64;
    for (k, slot) in shifted.iter_mut().enumerate().take(cfg.ngram_size).skip(1) {
        *slot = if k <= *hist_len {
            hist[*hist_len - k] as i64
        } else {
            eos as i64
        };
    }
    ple_advance_hist(hist, hist_len, token_id, eos, ctx_len);
    for ngram in 2..=cfg.ngram_size {
        let mut mixed = shifted[0].wrapping_mul(ple.layer_multipliers[0]);
        for (pos, &sval) in shifted.iter().enumerate().take(ngram).skip(1) {
            mixed ^= sval.wrapping_mul(ple.layer_multipliers[pos]);
        }
        let start_h = (ngram - 2) * cfg.heads_per_ngram;
        let end_h = start_h + cfg.heads_per_ngram;
        for h_idx in start_h..end_h {
            let vocab = ple.ngram_heads_vocab_sizes[h_idx];
            let offset = ple.ngram_heads_offsets[h_idx];
            out_rows[h_idx] = (offset + mixed.rem_euclid(vocab)) as usize;
        }
    }
}

/// Precompute Layer-1+ PLE n-gram row indices BEFORE Layer 0 and issue non-blocking
/// OS page-cache prefetch hints (`POSIX_FADV_WILLNEED`) for cache misses so NVMe reads
/// overlap with Layer 0 compute (`M11`). Does NOT mutate `ple_states`.
fn prefetch_ple_before_layer0_single(
    cfg: &Qwen4Config,
    layers: &[DecoderLayerWeights],
    ple_states: &[Option<PleState>],
    token_id: u32,
    s: &mut Scratch,
) {
    s.ple_prefetched_layer = None;
    let Some((l_idx, ple)) = layers
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(idx, l)| l.ple.as_ref().map(|p| (idx, p)))
    else {
        return;
    };
    let state = ple_states[l_idx].as_ref().unwrap();
    let ctx_len = cfg.ngram_size - 1;
    let ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    let mut tmp_hist = [0u32; 8];
    tmp_hist[..ctx_len].copy_from_slice(&state.hist);
    let mut tmp_len = state.hist_len;
    ple_compute_token_rows(
        cfg,
        ple,
        &mut tmp_hist[..ctx_len],
        &mut tmp_len,
        token_id,
        &mut s.ple_row_buf[..ngram_heads],
    );
    for &row in &s.ple_row_buf[..ngram_heads] {
        if !ple.row_cache.contains(row) {
            let shard_idx = row / ple.rows_per_shard;
            let local_row = row % ple.rows_per_shard;
            ple.ngram_shards[shard_idx].advise_row_willneed(local_row, ple.head_dim);
        }
    }
    s.ple_prefetched_layer = Some(l_idx);
}

/// Batch version of [`prefetch_ple_before_layer0_single`]: precomputes all Layer-1+ PLE
/// row indices before Layer 0 without mutating slot states, and issues parallel `WILLNEED`
/// prefetch hints for misses so cold NVMe reads overlap with Layer 0.
fn prefetch_ple_before_layer0_multi(
    cfg: &Qwen4Config,
    layers: &[DecoderLayerWeights],
    slots: &[SpecSlotForwardItem<'_>],
    ranges: &[(usize, usize)],
    t_total: usize,
    b: &mut BatchScratch,
) {
    b.ple_prefetched_layer = None;
    let Some((l_idx, ple)) = layers
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(idx, l)| l.ple.as_ref().map(|p| (idx, p)))
    else {
        return;
    };
    let ctx_len = cfg.ngram_size - 1;
    let ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    for (slot, &(start, _)) in slots.iter().zip(ranges.iter()) {
        let state = slot.cache.ple_states[l_idx].as_ref().unwrap();
        let mut tmp_hist = [0u32; 8];
        tmp_hist[..ctx_len].copy_from_slice(&state.hist);
        let mut tmp_len = state.hist_len;
        for (local_t, &token_id) in slot.tokens.iter().enumerate() {
            let t = start + local_t;
            let row_slice = &mut b.ple_rows_all[t * ngram_heads..(t + 1) * ngram_heads];
            ple_compute_token_rows(
                cfg,
                ple,
                &mut tmp_hist[..ctx_len],
                &mut tmp_len,
                token_id,
                row_slice,
            );
        }
    }
    let rows_all = &b.ple_rows_all[..t_total * ngram_heads];
    b.ple_miss_buf.clear();
    for &row in rows_all {
        if !ple.row_cache.contains(row) {
            b.ple_miss_buf.push(row);
        }
    }
    if b.ple_miss_buf.len() >= 64 {
        let misses = b.ple_miss_buf.as_slice();
        let chunk = misses.len().div_ceil(pool::num_threads() * 2).max(16);
        let n_chunks = misses.len().div_ceil(chunk);
        pool::parallel_for_dynamic(n_chunks, |ci| {
            let s0 = ci * chunk;
            let s1 = (s0 + chunk).min(misses.len());
            for &row in &misses[s0..s1] {
                let shard_idx = row / ple.rows_per_shard;
                let local_row = row % ple.rows_per_shard;
                ple.ngram_shards[shard_idx].advise_row_willneed(local_row, ple.head_dim);
            }
        });
    } else {
        for &row in &b.ple_miss_buf {
            let shard_idx = row / ple.rows_per_shard;
            let local_row = row % ple.rows_per_shard;
            ple.ngram_shards[shard_idx].advise_row_willneed(local_row, ple.head_dim);
        }
    }
    b.ple_prefetched_layer = Some(l_idx);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn ple_conv1d_step_slice(
    x_cur: &[f32],
    ring_base: &[f32],
    ring_stride: usize,
    ch_offset: usize,
    head: usize,
    state_len: usize,
    k_size: usize,
    dilation: usize,
    conv1d_t: &[f32],
    hc_hidden: usize,
    gated: &[f32],
    h_out: &mut [f32],
) {
    let n_ch = x_cur.len();
    let w_cur = &conv1d_t[(k_size - 1) * hc_hidden + ch_offset..(k_size - 1) * hc_hidden + ch_offset + n_ch];
    if state_len == 0 {
        ple_conv1d_silu_add_f32(x_cur, &[], w_cur, &[], gated, h_out);
        return;
    }
    let n_taps = k_size - 1;
    if n_taps <= 8 {
        let mut taps: [&[f32]; 8] = [&[]; 8];
        let mut w_taps: [&[f32]; 8] = [&[]; 8];
        for j in 0..n_taps {
            let slot = (head + j * dilation) % state_len;
            taps[j] = &ring_base[slot * ring_stride..slot * ring_stride + n_ch];
            w_taps[j] = &conv1d_t[j * hc_hidden + ch_offset..j * hc_hidden + ch_offset + n_ch];
        }
        ple_conv1d_silu_add_f32(x_cur, &taps[..n_taps], w_cur, &w_taps[..n_taps], gated, h_out);
    } else {
        let mut taps = Vec::with_capacity(n_taps);
        let mut w_taps = Vec::with_capacity(n_taps);
        for j in 0..n_taps {
            let slot = (head + j * dilation) % state_len;
            taps.push(&ring_base[slot * ring_stride..slot * ring_stride + n_ch]);
            w_taps.push(&conv1d_t[j * hc_hidden + ch_offset..j * hc_hidden + ch_offset + n_ch]);
        }
        ple_conv1d_silu_add_f32(x_cur, &taps, w_cur, &w_taps, gated, h_out);
    }
}

fn step_ple_multi(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    layer_idx: usize,
    slots: &mut [SpecSlotForwardItem<'_>],
    ranges: &[(usize, usize)],
    t_total: usize,
    b: &mut BatchScratch,
) {
    let eos = cfg.eos_token_id;
    let ctx_len = cfg.ngram_size - 1;
    let ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    let ple_dim = cfg.ple_embed_dim;
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let inv_sqrt_hidden = (hidden as f32).sqrt().recip();

    // `take()` clears the flag on every PLE layer so a stale prefetch for a
    // later layer can never consume rows overwritten by this layer.
    if b.ple_prefetched_layer.take() == Some(layer_idx) {
        for slot in slots.iter_mut() {
            if slot.spec_stash.is_none() {
                let state = slot.cache.ple_states[layer_idx].as_mut().unwrap();
                for &token_id in slot.tokens {
                    ple_advance_hist(&mut state.hist, &mut state.hist_len, token_id, eos, ctx_len);
                }
            }
        }
    } else {
        for (slot, &(start, _)) in slots.iter_mut().zip(ranges.iter()) {
            let state = slot.cache.ple_states[layer_idx].as_mut().unwrap();
            if slot.spec_stash.is_none() {
                for (local_t, &token_id) in slot.tokens.iter().enumerate() {
                    let t = start + local_t;
                    let row_slice = &mut b.ple_rows_all[t * ngram_heads..(t + 1) * ngram_heads];
                    ple_compute_token_rows(
                        cfg,
                        ple,
                        &mut state.hist,
                        &mut state.hist_len,
                        token_id,
                        row_slice,
                    );
                }
            } else {
                let mut tmp_hist = [0u32; 8];
                tmp_hist[..ctx_len].copy_from_slice(&state.hist);
                let mut tmp_len = state.hist_len;
                for (local_t, &token_id) in slot.tokens.iter().enumerate() {
                    let t = start + local_t;
                    let row_slice = &mut b.ple_rows_all[t * ngram_heads..(t + 1) * ngram_heads];
                    ple_compute_token_rows(
                        cfg,
                        ple,
                        &mut tmp_hist[..ctx_len],
                        &mut tmp_len,
                        token_id,
                        row_slice,
                    );
                }
            }
        }
    }

    let rows_all = &b.ple_rows_all[..t_total * ngram_heads];
    let head_dim = ple.head_dim;
    let rows_per_shard = ple.rows_per_shard;
    if t_total >= 8 {
        let chunk_t = t_total.div_ceil(pool::num_threads() * 2).max(1);
        pool::par_chunks_mut(
            &mut b.ple_emb_all[..t_total * ple_dim],
            chunk_t * ple_dim,
            |ci, emb_chunk| {
                let t0 = ci * chunk_t;
                let n_tok = emb_chunk.len() / ple_dim;
                for lt in 0..n_tok {
                    let t = t0 + lt;
                    let emb_t = &mut emb_chunk[lt * ple_dim..(lt + 1) * ple_dim];
                    let row_t = &rows_all[t * ngram_heads..(t + 1) * ngram_heads];
                    for (h_idx, &row) in row_t.iter().enumerate() {
                        let shard_idx = row / rows_per_shard;
                        let local_row = row % rows_per_shard;
                        let dst = &mut emb_t[h_idx * head_dim..(h_idx + 1) * head_dim];
                        ple.row_cache
                            .get_or_load(row, &ple.ngram_shards[shard_idx], local_row, dst);
                    }
                }
            },
        );
    } else {
        b.ple_miss_buf.clear();
        for t in 0..t_total {
            let emb_t = &mut b.ple_emb_all[t * ple_dim..(t + 1) * ple_dim];
            let row_t = &rows_all[t * ngram_heads..(t + 1) * ngram_heads];
            for (h_idx, &row) in row_t.iter().enumerate() {
                let dst = &mut emb_t[h_idx * head_dim..(h_idx + 1) * head_dim];
                if !ple.row_cache.try_get(row, dst) {
                    b.ple_miss_buf.push(t * ngram_heads + h_idx);
                }
            }
        }
        if b.ple_miss_buf.len() == 1 {
            let flat = b.ple_miss_buf[0];
            let t = flat / ngram_heads;
            let h_idx = flat % ngram_heads;
            let row = rows_all[flat];
            let shard_idx = row / rows_per_shard;
            let local_row = row % rows_per_shard;
            let dst = &mut b.ple_emb_all[t * ple_dim + h_idx * head_dim..t * ple_dim + (h_idx + 1) * head_dim];
            ple.row_cache
                .load_and_cache(row, &ple.ngram_shards[shard_idx], local_row, dst);
        } else if b.ple_miss_buf.len() >= 2 {
            let misses = b.ple_miss_buf.as_slice();
            let emb_ptr = SendMutPtr(b.ple_emb_all.as_mut_ptr());
            pool::parallel_for_dynamic(misses.len(), |mi| {
                let flat = misses[mi];
                let t = flat / ngram_heads;
                let h_idx = flat % ngram_heads;
                let row = rows_all[flat];
                let shard_idx = row / rows_per_shard;
                let local_row = row % rows_per_shard;
                // SAFETY: Every `flat = t * ngram_heads + h_idx` is distinct, owning disjoint `head_dim` slices.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        { emb_ptr }.0.add(t * ple_dim + h_idx * head_dim),
                        head_dim,
                    )
                };
                ple.row_cache
                    .load_and_cache(row, &ple.ngram_shards[shard_idx], local_row, dst);
            });
        }
    }

    let emb_all = &b.ple_emb_all[..t_total * ple_dim];
    let key_all = &mut b.ple_key_raw_all[..t_total * hc_hidden];
    let val_all = &mut b.ple_val_all[..t_total * hidden];
    matmat_bf16(&ple.key_proj, emb_all, t_total, key_all);
    matmat_bf16(&ple.value_proj, emb_all, t_total, val_all);

    // Phase 3A: per-token RMSNorm + gate + gated residual add + conv_in RMSNorm (in-place into `key_all`).
    let h_ptr = SendMutPtr(b.h_buf.as_mut_ptr());
    let key_ptr = SendMutPtr(key_all.as_mut_ptr());
    let gated_all = &mut b.ple_gated_all[..t_total * hc_hidden];
    let gated_ptr = SendMutPtr(gated_all.as_mut_ptr());
    let val_ro = &*val_all;
    let prep_token = |t: usize| {
        PLE_POST_TLS.with(|cell| {
            let mut tls = cell.borrow_mut();
            tls.key_norm.resize(hc_hidden, 0.0);
            tls.query_norm.resize(hc_hidden, 0.0);
            let PlePostScratch {
                key_norm,
                query_norm,
            } = &mut *tls;
            // SAFETY: Each `t` owns disjoint `[t * hc_hidden..(t + 1) * hc_hidden)` in `h_buf`, `key_all`, and `gated_all`.
            let h_t = unsafe {
                std::slice::from_raw_parts({ h_ptr }.0.add(t * hc_hidden), hc_hidden)
            };
            let key_t = unsafe {
                std::slice::from_raw_parts_mut({ key_ptr }.0.add(t * hc_hidden), hc_hidden)
            };
            let gated_t = unsafe {
                std::slice::from_raw_parts_mut({ gated_ptr }.0.add(t * hc_hidden), hc_hidden)
            };
            let val_t = &val_ro[t * hidden..(t + 1) * hidden];
            rmsnorm_one_centered(
                key_t,
                &ple.norm_key,
                Some(hidden),
                cfg.rms_norm_eps,
                &mut key_norm[..hc_hidden],
            );
            rmsnorm_one_centered(
                h_t,
                &ple.norm_query,
                Some(hidden),
                cfg.rms_norm_eps,
                &mut query_norm[..hc_hidden],
            );
            for c in 0..hc_count {
                let off = c * hidden;
                let k_c = &key_norm[off..off + hidden];
                let q_c = &query_norm[off..off + hidden];
                let raw_gate = k_c.iter().zip(q_c).map(|(&kv, &qv)| kv * qv).sum::<f32>()
                    * inv_sqrt_hidden;
                let sign = if raw_gate > 0.0 {
                    1.0_f32
                } else if raw_gate < 0.0 {
                    -1.0_f32
                } else {
                    0.0_f32
                };
                let shaped_gate = sigmoid(raw_gate.abs().max(1e-6).sqrt() * sign);
                let g_c = &mut gated_t[off..off + hidden];
                for d in 0..hidden {
                    g_c[d] = shaped_gate * val_t[d];
                }
            }
            rmsnorm_one_centered(
                gated_t,
                &ple.norm_conv,
                Some(hidden),
                cfg.rms_norm_eps,
                key_t,
            );
        });
    };
    if t_total >= 4 {
        pool::parallel_for_dynamic(t_total, prep_token);
    } else {
        for t in 0..t_total {
            prep_token(t);
        }
    }

    // Phase 3B: vectorized & channel-blocked parallel depthwise conv1d + SiLU + gated residual add.
    let k_size = cfg.ple_conv_kernel_size;
    let dilation = cfg.ngram_size;
    let state_len = (k_size - 1) * dilation;
    let conv_in_all = &*key_all;
    let gated_ro = &*gated_all;
    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
        if let Some(stash) = slot.spec_stash.as_deref_mut() {
            let ps = stash.ple_layers[layer_idx].get_or_insert_with(|| PleSpecStash {
                conv_in: Vec::new(),
            });
            if state_len > 0 {
                let src = &conv_in_all[start * hc_hidden..end * hc_hidden];
                ps.conv_in.clear();
                ps.conv_in.extend_from_slice(src);
            } else {
                ps.conv_in.clear();
            }
        }
    }
    if state_len == 0 {
        let run_k1 = |t: usize| {
            // SAFETY: Each `t` owns disjoint `[t * hc_hidden..(t + 1) * hc_hidden)` in `h_buf`.
            let h_t = unsafe {
                std::slice::from_raw_parts_mut({ h_ptr }.0.add(t * hc_hidden), hc_hidden)
            };
            ple_conv1d_silu_add_f32(
                &conv_in_all[t * hc_hidden..(t + 1) * hc_hidden],
                &[],
                &ple.conv1d_t[..hc_hidden],
                &[],
                &gated_ro[t * hc_hidden..(t + 1) * hc_hidden],
                h_t,
            );
        };
        if t_total >= 4 {
            pool::parallel_for_dynamic(t_total, run_k1);
        } else {
            for t in 0..t_total {
                run_k1(t);
            }
        }
        return;
    }

    const CH_BLOCK: usize = 256;
    let slot_meta: Vec<(usize, usize, SendMutPtr, usize, bool)> = slots
        .iter_mut()
        .zip(ranges.iter())
        .map(|(slot, &(start, end))| {
            let commit_state = slot.spec_stash.is_none();
            let st = slot.cache.ple_states[layer_idx].as_mut().unwrap();
            (
                start,
                end,
                SendMutPtr(st.conv_state.as_mut_ptr()),
                st.conv_ring_head,
                commit_state,
            )
        })
        .collect();
    let n_ch_blocks = hc_hidden.div_ceil(CH_BLOCK);
    let total_units = slot_meta.len() * n_ch_blocks;
    let slot_meta_ref = slot_meta.as_slice();

    let run_unit = |unit: usize| {
        let si = unit / n_ch_blocks;
        let ci = unit % n_ch_blocks;
        let ch0 = ci * CH_BLOCK;
        let n_ch = (hc_hidden - ch0).min(CH_BLOCK);
        let (start, end, st_ptr, mut head, commit_state) = slot_meta_ref[si];
        let len = end - start;
        if len == 1 {
            let x_cur = &conv_in_all[start * hc_hidden + ch0..start * hc_hidden + ch0 + n_ch];
            let g_slice = &gated_ro[start * hc_hidden + ch0..start * hc_hidden + ch0 + n_ch];
            // SAFETY: `(si, ci)` owns disjoint `[ch0..ch0 + n_ch)` in `h_buf[start]` and every row of `conv_state`.
            let h_slice = unsafe {
                std::slice::from_raw_parts_mut({ h_ptr }.0.add(start * hc_hidden + ch0), n_ch)
            };
            let n_taps = k_size - 1;
            let w_cur = &ple.conv1d_t[(k_size - 1) * hc_hidden + ch0..(k_size - 1) * hc_hidden + ch0 + n_ch];
            if n_taps <= 8 {
                let mut taps: [&[f32]; 8] = [&[]; 8];
                let mut w_taps: [&[f32]; 8] = [&[]; 8];
                for j in 0..n_taps {
                    let slot = (head + j * dilation) % state_len;
                    taps[j] = unsafe {
                        std::slice::from_raw_parts({ st_ptr }.0.add(slot * hc_hidden + ch0), n_ch)
                    };
                    w_taps[j] = &ple.conv1d_t[j * hc_hidden + ch0..j * hc_hidden + ch0 + n_ch];
                }
                ple_conv1d_silu_add_f32(x_cur, &taps[..n_taps], w_cur, &w_taps[..n_taps], g_slice, h_slice);
            } else {
                let mut taps = Vec::with_capacity(n_taps);
                let mut w_taps = Vec::with_capacity(n_taps);
                for j in 0..n_taps {
                    let slot = (head + j * dilation) % state_len;
                    taps.push(unsafe {
                        std::slice::from_raw_parts({ st_ptr }.0.add(slot * hc_hidden + ch0), n_ch)
                    });
                    w_taps.push(&ple.conv1d_t[j * hc_hidden + ch0..j * hc_hidden + ch0 + n_ch]);
                }
                ple_conv1d_silu_add_f32(x_cur, &taps, w_cur, &w_taps, g_slice, h_slice);
            }
            if commit_state {
                unsafe {
                    std::slice::from_raw_parts_mut({ st_ptr }.0.add(head * hc_hidden + ch0), n_ch)
                        .copy_from_slice(x_cur);
                }
            }
            return;
        }
        // Keep `[state_len, n_ch]` hot in L1d across all `len` tokens and write back once (if committed).
        if state_len <= 16 {
            let mut local_ring = [0.0_f32; 16 * CH_BLOCK];
            for s in 0..state_len {
                // SAFETY: `(si, ci)` owns disjoint `[ch0..ch0 + n_ch)` in row `s` of `conv_state`.
                let src = unsafe {
                    std::slice::from_raw_parts({ st_ptr }.0.add(s * hc_hidden + ch0), n_ch)
                };
                local_ring[s * CH_BLOCK..s * CH_BLOCK + n_ch].copy_from_slice(src);
            }
            for lt in 0..len {
                let t = start + lt;
                let x_cur = &conv_in_all[t * hc_hidden + ch0..t * hc_hidden + ch0 + n_ch];
                let g_slice = &gated_ro[t * hc_hidden + ch0..t * hc_hidden + ch0 + n_ch];
                // SAFETY: `(si, ci)` owns disjoint `[ch0..ch0 + n_ch)` in `h_buf[t]`.
                let h_slice = unsafe {
                    std::slice::from_raw_parts_mut({ h_ptr }.0.add(t * hc_hidden + ch0), n_ch)
                };
                ple_conv1d_step_slice(
                    x_cur,
                    &local_ring,
                    CH_BLOCK,
                    ch0,
                    head,
                    state_len,
                    k_size,
                    dilation,
                    &ple.conv1d_t,
                    hc_hidden,
                    g_slice,
                    h_slice,
                );
                local_ring[head * CH_BLOCK..head * CH_BLOCK + n_ch].copy_from_slice(x_cur);
                head = (head + 1) % state_len;
            }
            if commit_state {
                for s in 0..state_len {
                    // SAFETY: `(si, ci)` owns disjoint `[ch0..ch0 + n_ch)` in row `s` of `conv_state`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut({ st_ptr }.0.add(s * hc_hidden + ch0), n_ch)
                    };
                    dst.copy_from_slice(&local_ring[s * CH_BLOCK..s * CH_BLOCK + n_ch]);
                }
            }
        } else {
            let mut local_ring = vec![0.0_f32; state_len * n_ch];
            for s in 0..state_len {
                let src = unsafe {
                    std::slice::from_raw_parts({ st_ptr }.0.add(s * hc_hidden + ch0), n_ch)
                };
                local_ring[s * n_ch..(s + 1) * n_ch].copy_from_slice(src);
            }
            for lt in 0..len {
                let t = start + lt;
                let x_cur = &conv_in_all[t * hc_hidden + ch0..t * hc_hidden + ch0 + n_ch];
                let g_slice = &gated_ro[t * hc_hidden + ch0..t * hc_hidden + ch0 + n_ch];
                let h_slice = unsafe {
                    std::slice::from_raw_parts_mut({ h_ptr }.0.add(t * hc_hidden + ch0), n_ch)
                };
                ple_conv1d_step_slice(
                    x_cur,
                    &local_ring,
                    n_ch,
                    ch0,
                    head,
                    state_len,
                    k_size,
                    dilation,
                    &ple.conv1d_t,
                    hc_hidden,
                    g_slice,
                    h_slice,
                );
                local_ring[head * n_ch..(head + 1) * n_ch].copy_from_slice(x_cur);
                head = (head + 1) % state_len;
            }
            if commit_state {
                for s in 0..state_len {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut({ st_ptr }.0.add(s * hc_hidden + ch0), n_ch)
                    };
                    dst.copy_from_slice(&local_ring[s * n_ch..(s + 1) * n_ch]);
                }
            }
        }
    };
    if t_total >= 2 || slots.len() >= 2 {
        pool::parallel_for_dynamic(total_units, run_unit);
    } else {
        for unit in 0..total_units {
            run_unit(unit);
        }
    }
    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
        if slot.spec_stash.is_none() {
            let state = slot.cache.ple_states[layer_idx].as_mut().unwrap();
            state.conv_ring_head = (state.conv_ring_head + (end - start)) % state_len;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum GdnBlockKind {
    Q,
    K,
    V,
}

/// Fused SoA `conv1d (k=4) + silu + (l2norm [* q_scale])` for one 128-channel head block
/// across `len` sequential tokens of a slot. Keeps `y0..y7` in ZMM registers for Q/K so `qkv`
/// is read once and written once with zero intermediate reload passes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_conv1d_silu_l2norm_block_128_avx512<const X_FIRST: bool, const WRITE_BACK: bool>(
    qkv_slot: *mut f32,
    conv_state: *mut f32,
    conv1d_soa: *const f32,
    conv_dim: usize,
    len: usize,
    ch0: usize,
    kind: GdnBlockKind,
    q_scale: f32,
) {
    use std::arch::x86_64::*;

    let w0p = unsafe { conv1d_soa.add(ch0) };
    let w1p = unsafe { conv1d_soa.add(conv_dim + ch0) };
    let w2p = unsafe { conv1d_soa.add(conv_dim * 2 + ch0) };
    let w3p = unsafe { conv1d_soa.add(conv_dim * 3 + ch0) };
    let st0 = unsafe { conv_state.add(ch0) };
    let st1 = unsafe { conv_state.add(conv_dim + ch0) };
    let st2 = unsafe { conv_state.add(conv_dim * 2 + ch0) };

    if len == 1 {
        let row = unsafe { qkv_slot.add(ch0) };
        let mut ys = [_mm512_setzero_ps(); 8];
        let mut sq0 = _mm512_setzero_ps();
        let mut sq1 = _mm512_setzero_ps();
        for p in 0..4 {
            let off0 = p * 32;
            let off1 = off0 + 16;
            unsafe {
                let s0_0 = _mm512_loadu_ps(st0.add(off0));
                let s1_0 = _mm512_loadu_ps(st1.add(off0));
                let s2_0 = _mm512_loadu_ps(st2.add(off0));
                let x0 = _mm512_loadu_ps(row.add(off0));
                if WRITE_BACK {
                    _mm512_storeu_ps(st0.add(off0), s1_0);
                    _mm512_storeu_ps(st1.add(off0), s2_0);
                    _mm512_storeu_ps(st2.add(off0), x0);
                }

                let s0_1 = _mm512_loadu_ps(st0.add(off1));
                let s1_1 = _mm512_loadu_ps(st1.add(off1));
                let s2_1 = _mm512_loadu_ps(st2.add(off1));
                let x1 = _mm512_loadu_ps(row.add(off1));
                if WRITE_BACK {
                    _mm512_storeu_ps(st0.add(off1), s1_1);
                    _mm512_storeu_ps(st1.add(off1), s2_1);
                    _mm512_storeu_ps(st2.add(off1), x1);
                }

                let p0_0 = _mm512_mul_ps(_mm512_loadu_ps(w0p.add(off0)), s0_0);
                let p1_0 = _mm512_mul_ps(_mm512_loadu_ps(w1p.add(off0)), s1_0);
                let p2_0 = _mm512_mul_ps(_mm512_loadu_ps(w2p.add(off0)), s2_0);
                let p3_0 = _mm512_mul_ps(_mm512_loadu_ps(w3p.add(off0)), x0);
                let acc0 = if X_FIRST {
                    _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(p3_0, p0_0), p1_0), p2_0)
                } else {
                    _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(p0_0, p1_0), p2_0), p3_0)
                };

                let p0_1 = _mm512_mul_ps(_mm512_loadu_ps(w0p.add(off1)), s0_1);
                let p1_1 = _mm512_mul_ps(_mm512_loadu_ps(w1p.add(off1)), s1_1);
                let p2_1 = _mm512_mul_ps(_mm512_loadu_ps(w2p.add(off1)), s2_1);
                let p3_1 = _mm512_mul_ps(_mm512_loadu_ps(w3p.add(off1)), x1);
                let acc1 = if X_FIRST {
                    _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(p3_1, p0_1), p1_1), p2_1)
                } else {
                    _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(p0_1, p1_1), p2_1), p3_1)
                };
                let y0 = silu_f32x16_avx512(acc0);
                let y1 = silu_f32x16_avx512(acc1);
                if kind == GdnBlockKind::V {
                    _mm512_storeu_ps(row.add(off0), y0);
                    _mm512_storeu_ps(row.add(off1), y1);
                } else {
                    sq0 = _mm512_fmadd_ps(y0, y0, sq0);
                    sq1 = _mm512_fmadd_ps(y1, y1, sq1);
                    ys[p * 2] = y0;
                    ys[p * 2 + 1] = y1;
                }
            }
        }
        if kind != GdnBlockKind::V {
            let sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(sq0, sq1));
            let inv_v = _mm512_set1_ps((sum_sq + 1e-6).sqrt().recip());
            if kind == GdnBlockKind::Q {
                let qs_v = _mm512_set1_ps(q_scale);
                for (j, &yv) in ys.iter().enumerate() {
                    unsafe {
                        _mm512_storeu_ps(
                            row.add(j * 16),
                            _mm512_mul_ps(_mm512_mul_ps(yv, inv_v), qs_v),
                        );
                    }
                }
            } else {
                for (j, &yv) in ys.iter().enumerate() {
                    unsafe {
                        _mm512_storeu_ps(row.add(j * 16), _mm512_mul_ps(yv, inv_v));
                    }
                }
            }
        }
        return;
    }

    // Multi-token path (`len >= 2`): 3-tap L1d ring buffer (`1.5 KiB`) avoids 2/3 state shifts per token.
    let mut s_ring = [[0.0_f32; 128]; 3];
    unsafe {
        std::ptr::copy_nonoverlapping(st0, s_ring[0].as_mut_ptr(), 128);
        std::ptr::copy_nonoverlapping(st1, s_ring[1].as_mut_ptr(), 128);
        std::ptr::copy_nonoverlapping(st2, s_ring[2].as_mut_ptr(), 128);
    }
    let mut r0 = 0usize;
    let mut r1 = 1usize;
    let mut r2 = 2usize;

    for lt in 0..len {
        let row = unsafe { qkv_slot.add(lt * conv_dim + ch0) };
        let s0p = s_ring[r0].as_mut_ptr();
        let s1p = s_ring[r1].as_ptr();
        let s2p = s_ring[r2].as_ptr();
        let mut ys = [_mm512_setzero_ps(); 8];
        let mut sq0 = _mm512_setzero_ps();
        let mut sq1 = _mm512_setzero_ps();
        for p in 0..4 {
            let off0 = p * 32;
            let off1 = off0 + 16;
            unsafe {
                let s0_0 = _mm512_loadu_ps(s0p.add(off0));
                let s1_0 = _mm512_loadu_ps(s1p.add(off0));
                let s2_0 = _mm512_loadu_ps(s2p.add(off0));
                let x0 = _mm512_loadu_ps(row.add(off0));
                _mm512_storeu_ps(s0p.add(off0), x0);

                let s0_1 = _mm512_loadu_ps(s0p.add(off1));
                let s1_1 = _mm512_loadu_ps(s1p.add(off1));
                let s2_1 = _mm512_loadu_ps(s2p.add(off1));
                let x1 = _mm512_loadu_ps(row.add(off1));
                _mm512_storeu_ps(s0p.add(off1), x1);

                let acc0 = _mm512_add_ps(
                    _mm512_add_ps(
                        _mm512_add_ps(
                            _mm512_mul_ps(_mm512_loadu_ps(w0p.add(off0)), s0_0),
                            _mm512_mul_ps(_mm512_loadu_ps(w1p.add(off0)), s1_0),
                        ),
                        _mm512_mul_ps(_mm512_loadu_ps(w2p.add(off0)), s2_0),
                    ),
                    _mm512_mul_ps(_mm512_loadu_ps(w3p.add(off0)), x0),
                );
                let acc1 = _mm512_add_ps(
                    _mm512_add_ps(
                        _mm512_add_ps(
                            _mm512_mul_ps(_mm512_loadu_ps(w0p.add(off1)), s0_1),
                            _mm512_mul_ps(_mm512_loadu_ps(w1p.add(off1)), s1_1),
                        ),
                        _mm512_mul_ps(_mm512_loadu_ps(w2p.add(off1)), s2_1),
                    ),
                    _mm512_mul_ps(_mm512_loadu_ps(w3p.add(off1)), x1),
                );
                let y0 = silu_f32x16_avx512(acc0);
                let y1 = silu_f32x16_avx512(acc1);
                if kind == GdnBlockKind::V {
                    _mm512_storeu_ps(row.add(off0), y0);
                    _mm512_storeu_ps(row.add(off1), y1);
                } else {
                    sq0 = _mm512_fmadd_ps(y0, y0, sq0);
                    sq1 = _mm512_fmadd_ps(y1, y1, sq1);
                    ys[p * 2] = y0;
                    ys[p * 2 + 1] = y1;
                }
            }
        }
        if kind != GdnBlockKind::V {
            let sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(sq0, sq1));
            let inv_v = _mm512_set1_ps((sum_sq + 1e-6).sqrt().recip());
            if kind == GdnBlockKind::Q {
                let qs_v = _mm512_set1_ps(q_scale);
                for (j, &yv) in ys.iter().enumerate() {
                    unsafe {
                        _mm512_storeu_ps(
                            row.add(j * 16),
                            _mm512_mul_ps(_mm512_mul_ps(yv, inv_v), qs_v),
                        );
                    }
                }
            } else {
                for (j, &yv) in ys.iter().enumerate() {
                    unsafe {
                        _mm512_storeu_ps(row.add(j * 16), _mm512_mul_ps(yv, inv_v));
                    }
                }
            }
        }
        let prev_r0 = r0;
        r0 = r1;
        r1 = r2;
        r2 = prev_r0;
    }

    if WRITE_BACK {
        unsafe {
            std::ptr::copy_nonoverlapping(s_ring[r0].as_ptr(), st0, 128);
            std::ptr::copy_nonoverlapping(s_ring[r1].as_ptr(), st1, 128);
            std::ptr::copy_nonoverlapping(s_ring[r2].as_ptr(), st2, 128);
        }
    }
}

/// General SoA `conv1d + silu + l2norm` for arbitrary `k_size >= 2` and head dims (`!use_conv_128_avx512`).
#[allow(clippy::too_many_arguments)]
fn gdn_conv1d_silu_l2norm_slot_scalar(
    qkv_slot: &mut [f32],
    conv_state: &mut [f32],
    conv1d_soa: &[f32],
    conv_dim: usize,
    k_size: usize,
    n_kh: usize,
    k_head_dim: usize,
    q_scale: f32,
) {
    let state_len = k_size - 1;
    let key_dim = n_kh * k_head_dim;
    let len = qkv_slot.len() / conv_dim;
    for lt in 0..len {
        let qkv_t = &mut qkv_slot[lt * conv_dim..(lt + 1) * conv_dim];
        for (ch, val) in qkv_t.iter_mut().enumerate() {
            let x_cur = *val;
            let mut acc = conv1d_soa[state_len * conv_dim + ch] * x_cur;
            for j in 0..state_len {
                acc += conv1d_soa[j * conv_dim + ch] * conv_state[j * conv_dim + ch];
            }
            for j in 0..(state_len - 1) {
                conv_state[j * conv_dim + ch] = conv_state[(j + 1) * conv_dim + ch];
            }
            conv_state[(state_len - 1) * conv_dim + ch] = x_cur;
            *val = acc;
        }
        silu_slice_in_place(qkv_t);
        let (q_all, rest) = qkv_t.split_at_mut(key_dim);
        let (k_all, _) = rest.split_at_mut(key_dim);
        for kh in 0..n_kh {
            let qh = &mut q_all[kh * k_head_dim..(kh + 1) * k_head_dim];
            l2norm_in_place(qh, 1e-6);
            for v in qh.iter_mut() {
                *v *= q_scale;
            }
            l2norm_in_place(&mut k_all[kh * k_head_dim..(kh + 1) * k_head_dim], 1e-6);
        }
    }
}

/// Permanently L1d-tiled `[4][128][32]` 1-token GDN recurrence with exact decay.
/// Each `128 × 32` tile (`16 KiB`) fits inside half of Zen 4's `32 KiB` L1d, keeping Pass 1 -> Pass 2
/// 100% L1d-resident while prefetching the next tile into L2 during Pass 2 (bit-exact with row-major).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gdn_recurrence_head_128_avx512(
    s_mat: &mut [f32],
    q_vec: &[f32],
    k_vec: &[f32],
    v_vec: &[f32],
    out_head: &mut [f32],
    beta: f32,
    decay: f32,
) {
    use std::arch::x86_64::*;

    let sp = s_mat.as_mut_ptr();
    let qp = q_vec.as_ptr();
    let kp = k_vec.as_ptr();
    let vp = v_vec.as_ptr();
    let op = out_head.as_mut_ptr();
    let dec_v = _mm512_set1_ps(decay);
    let beta_v = _mm512_set1_ps(beta);

    for tile_idx in 0..4 {
        let vc = tile_idx * GDN_V_TILE;
        let tp = unsafe { sp.add(tile_idx * 4096) };

        let mut kv0 = _mm512_setzero_ps();
        let mut kv1 = _mm512_setzero_ps();
        for k_i in 0..128 {
            let kv = _mm512_set1_ps(unsafe { *kp.add(k_i) });
            let rp = unsafe { tp.add(k_i * GDN_V_TILE) };
            unsafe {
                kv0 = _mm512_fmadd_ps(_mm512_loadu_ps(rp), kv, kv0);
                kv1 = _mm512_fmadd_ps(_mm512_loadu_ps(rp.add(16)), kv, kv1);
            }
        }

        let (d0, d1) = unsafe {
            (
                _mm512_mul_ps(
                    _mm512_sub_ps(_mm512_loadu_ps(vp.add(vc)), _mm512_mul_ps(kv0, dec_v)),
                    beta_v,
                ),
                _mm512_mul_ps(
                    _mm512_sub_ps(_mm512_loadu_ps(vp.add(vc + 16)), _mm512_mul_ps(kv1, dec_v)),
                    beta_v,
                ),
            )
        };

        let mut o0 = _mm512_setzero_ps();
        let mut o1 = _mm512_setzero_ps();
        for k_i in 0..128 {
            let kv = _mm512_set1_ps(unsafe { *kp.add(k_i) });
            let qv = _mm512_set1_ps(unsafe { *qp.add(k_i) });
            let rp = unsafe { tp.add(k_i * GDN_V_TILE) };
            unsafe {
                if tile_idx < 3 {
                    let np = rp.add(4096);
                    _mm_prefetch::<_MM_HINT_T1>(np as *const i8);
                    _mm_prefetch::<_MM_HINT_T1>(np.add(16) as *const i8);
                }
                let r0 = _mm512_fmadd_ps(kv, d0, _mm512_mul_ps(_mm512_loadu_ps(rp), dec_v));
                let r1 = _mm512_fmadd_ps(kv, d1, _mm512_mul_ps(_mm512_loadu_ps(rp.add(16)), dec_v));
                _mm512_storeu_ps(rp, r0);
                _mm512_storeu_ps(rp.add(16), r1);
                o0 = _mm512_fmadd_ps(r0, qv, o0);
                o1 = _mm512_fmadd_ps(r1, qv, o1);
            }
        }
        unsafe {
            _mm512_storeu_ps(op.add(vc), o0);
            _mm512_storeu_ps(op.add(vc + 16), o1);
        }
    }
}

/// Inner AVX-512F tile loop for [`gdn_recurrence_head_128_tiled_avx512`].
/// Standalone function (not a closure) so `#[target_feature(enable = "avx512f")]` is always
/// preserved even on generic `x86_64` builds without `-C target-cpu=native`.
/// When `WRITE_BACK == true`, mutates permanently tiled `[4][128][32]` `sp` directly in-place;
/// when `WRITE_BACK == false`, copies each `16 KiB` tile into a stack L1d buffer and leaves `sp` untouched.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_recurrence_head_128_tiled_inner<const WRITE_BACK: bool>(
    sp: *mut f32,
    qkv_base: *const f32,
    conv_dim: usize,
    kh: usize,
    vh: usize,
    key_dim: usize,
    out_base: *mut f32,
    val_dim: usize,
    betas: &[f32],
    decays: &[f32],
    len: usize,
    q_packed: Option<(*const f32, *const f32)>,
) {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    let mut tile_uninit = MaybeUninit::<[[f32; GDN_V_TILE]; 128]>::uninit();
    for tile_idx in 0..4 {
        let vc = tile_idx * GDN_V_TILE;
        let tp = if WRITE_BACK {
            unsafe { sp.add(tile_idx * 4096) }
        } else {
            let dst = tile_uninit.as_mut_ptr() as *mut f32;
            unsafe {
                std::ptr::copy_nonoverlapping(sp.add(tile_idx * 4096), dst, 4096);
            }
            dst
        };
        for local_t in 0..len {
            let row_t = unsafe { qkv_base.add(local_t * conv_dim) };
            let (q_ptr, k_ptr) = match q_packed {
                Some((qp, kp)) => unsafe { (qp.add(local_t * 128), kp.add(local_t * 128)) },
                None => unsafe { (row_t.add(kh * 128), row_t.add(key_dim + kh * 128)) },
            };
            let v_ptr = unsafe { row_t.add(key_dim * 2 + vh * 128 + vc) };
            let dec_v = _mm512_set1_ps(decays[local_t]);
            let beta_v = _mm512_set1_ps(betas[local_t]);

            let mut kv0 = _mm512_setzero_ps();
            let mut kv1 = _mm512_setzero_ps();
            for k_i in 0..128 {
                let kv = _mm512_set1_ps(unsafe { *k_ptr.add(k_i) });
                let rp = unsafe { tp.add(k_i * GDN_V_TILE) };
                unsafe {
                    kv0 = _mm512_fmadd_ps(_mm512_loadu_ps(rp), kv, kv0);
                    kv1 = _mm512_fmadd_ps(_mm512_loadu_ps(rp.add(16)), kv, kv1);
                }
            }
            let (d0, d1) = unsafe {
                (
                    _mm512_mul_ps(
                        _mm512_sub_ps(_mm512_loadu_ps(v_ptr), _mm512_mul_ps(kv0, dec_v)),
                        beta_v,
                    ),
                    _mm512_mul_ps(
                        _mm512_sub_ps(_mm512_loadu_ps(v_ptr.add(16)), _mm512_mul_ps(kv1, dec_v)),
                        beta_v,
                    ),
                )
            };

            let mut o0 = _mm512_setzero_ps();
            let mut o1 = _mm512_setzero_ps();
            for k_i in 0..128 {
                let kv = _mm512_set1_ps(unsafe { *k_ptr.add(k_i) });
                let qv = _mm512_set1_ps(unsafe { *q_ptr.add(k_i) });
                let rp = unsafe { tp.add(k_i * GDN_V_TILE) };
                unsafe {
                    let r0 = _mm512_fmadd_ps(kv, d0, _mm512_mul_ps(_mm512_loadu_ps(rp), dec_v));
                    let r1 =
                        _mm512_fmadd_ps(kv, d1, _mm512_mul_ps(_mm512_loadu_ps(rp.add(16)), dec_v));
                    _mm512_storeu_ps(rp, r0);
                    _mm512_storeu_ps(rp.add(16), r1);
                    o0 = _mm512_fmadd_ps(r0, qv, o0);
                    o1 = _mm512_fmadd_ps(r1, qv, o1);
                }
            }
            unsafe {
                let op = out_base.add(local_t * val_dim + vh * 128 + vc);
                _mm512_storeu_ps(op, o0);
                _mm512_storeu_ps(op.add(16), o1);
            }
        }
    }
}

/// Permanently L1d-tiled `[4][128][32]` multi-token GDN recurrence (`k_head_dim == v_head_dim == 128`).
/// When `WRITE_BACK == true`, operates directly in-place on `s_mat`'s four `16 KiB` tiles with zero
/// stack copy/gather/scatter; when `WRITE_BACK == false`, computes exact outputs without mutating `s_mat`.
/// Packs `q`/`k` into a contiguous TLS buffer for `len >= 8` to eliminate 32 KiB L2 set-aliasing
/// across the 4 tiles (100% bit-exact with exact decay).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_recurrence_head_128_tiled_avx512<const WRITE_BACK: bool>(
    s_mat: &mut [f32],
    qkv_base: *const f32,
    conv_dim: usize,
    kh: usize,
    vh: usize,
    key_dim: usize,
    out_base: *mut f32,
    val_dim: usize,
    betas: &[f32],
    decays: &[f32],
    len: usize,
) {
    let sp = s_mat.as_mut_ptr();
    if len >= 8 {
        GDN_QK_PACK_TLS.with(|cell| {
            let mut pack = cell.borrow_mut();
            let half = len * 128;
            if pack.len() < half * 2 {
                pack.resize(half * 2, 0.0);
            }
            let qp = pack.as_mut_ptr();
            let kp = unsafe { qp.add(half) };
            for local_t in 0..len {
                unsafe {
                    let row_t = qkv_base.add(local_t * conv_dim);
                    std::ptr::copy_nonoverlapping(row_t.add(kh * 128), qp.add(local_t * 128), 128);
                    std::ptr::copy_nonoverlapping(
                        row_t.add(key_dim + kh * 128),
                        kp.add(local_t * 128),
                        128,
                    );
                }
            }
            // SAFETY: Caller verified AVX-512F and disjoint `s_mat`/`out_base`; `pack` stays borrowed
            // and live across the call.
            unsafe {
                gdn_recurrence_head_128_tiled_inner::<WRITE_BACK>(
                    sp,
                    qkv_base,
                    conv_dim,
                    kh,
                    vh,
                    key_dim,
                    out_base,
                    val_dim,
                    betas,
                    decays,
                    len,
                    Some((qp as *const f32, kp as *const f32)),
                );
            }
        });
    } else {
        // SAFETY: Caller verified AVX-512F and disjoint `s_mat`/`out_base`.
        unsafe {
            gdn_recurrence_head_128_tiled_inner::<WRITE_BACK>(
                sp, qkv_base, conv_dim, kh, vh, key_dim, out_base, val_dim, betas, decays, len,
                None,
            );
        }
    }
}

/// State-only permanently-tiled `[4][128][32]` GDN commit kernel (`k_head_dim == v_head_dim == 128`)
/// for deferred speculative commit: updates `s_mat` directly in-place for `len` accepted tokens
/// without stack gather/scatter or computing `q @ S`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_commit_head_128_tiled_avx512(
    s_mat: &mut [f32],
    k_base: *const f32,
    key_dim: usize,
    v_base: *const f32,
    val_dim: usize,
    kh: usize,
    vh: usize,
    betas: &[f32],
    decays: &[f32],
    nv: usize,
    len: usize,
) {
    use std::arch::x86_64::*;

    let sp = s_mat.as_mut_ptr();
    for tile_idx in 0..4 {
        let vc = tile_idx * GDN_V_TILE;
        let tp = unsafe { sp.add(tile_idx * 4096) };
        for local_t in 0..len {
            let k_ptr = unsafe { k_base.add(local_t * key_dim + kh * 128) };
            let v_ptr = unsafe { v_base.add(local_t * val_dim + vh * 128 + vc) };
            let dec_v = _mm512_set1_ps(decays[local_t * nv + vh]);
            let beta_v = _mm512_set1_ps(betas[local_t * nv + vh]);

            let mut kv0 = _mm512_setzero_ps();
            let mut kv1 = _mm512_setzero_ps();
            for k_i in 0..128 {
                let kv = _mm512_set1_ps(unsafe { *k_ptr.add(k_i) });
                let rp = unsafe { tp.add(k_i * GDN_V_TILE) };
                unsafe {
                    kv0 = _mm512_fmadd_ps(_mm512_loadu_ps(rp), kv, kv0);
                    kv1 = _mm512_fmadd_ps(_mm512_loadu_ps(rp.add(16)), kv, kv1);
                }
            }
            let (d0, d1) = unsafe {
                (
                    _mm512_mul_ps(
                        _mm512_sub_ps(_mm512_loadu_ps(v_ptr), _mm512_mul_ps(kv0, dec_v)),
                        beta_v,
                    ),
                    _mm512_mul_ps(
                        _mm512_sub_ps(_mm512_loadu_ps(v_ptr.add(16)), _mm512_mul_ps(kv1, dec_v)),
                        beta_v,
                    ),
                )
            };

            for k_i in 0..128 {
                let kv = _mm512_set1_ps(unsafe { *k_ptr.add(k_i) });
                let rp = unsafe { tp.add(k_i * GDN_V_TILE) };
                unsafe {
                    let r0 = _mm512_fmadd_ps(kv, d0, _mm512_mul_ps(_mm512_loadu_ps(rp), dec_v));
                    let r1 =
                        _mm512_fmadd_ps(kv, d1, _mm512_mul_ps(_mm512_loadu_ps(rp.add(16)), dec_v));
                    _mm512_storeu_ps(rp, r0);
                    _mm512_storeu_ps(rp.add(16), r1);
                }
            }
        }
    }
}

/// Scalar state-only GDN commit step supporting both permanently tiled `[4][128][32]` and general
/// row-major `[k_head_dim][v_head_dim]` state layouts with exact decay.
#[allow(clippy::too_many_arguments)]
fn gdn_commit_head_scalar(
    s_mat: &mut [f32],
    k_head_dim: usize,
    v_head_dim: usize,
    k_vec: &[f32],
    v_vec: &[f32],
    beta: f32,
    decay: f32,
) {
    if gdn_uses_tiled_state(k_head_dim, v_head_dim) {
        let mut kv_tile = [0.0_f32; GDN_V_TILE];
        let mut d_tile = [0.0_f32; GDN_V_TILE];
        for tile_idx in 0..4 {
            let vc = tile_idx * GDN_V_TILE;
            let tile = &mut s_mat[tile_idx * 4096..(tile_idx + 1) * 4096];
            kv_tile.fill(0.0);
            for k_i in 0..128 {
                let row = &mut tile[k_i * GDN_V_TILE..(k_i + 1) * GDN_V_TILE];
                let k_val = k_vec[k_i];
                for j in 0..GDN_V_TILE {
                    let decayed = row[j] * decay;
                    row[j] = decayed;
                    kv_tile[j] += decayed * k_val;
                }
            }
            for j in 0..GDN_V_TILE {
                d_tile[j] = (v_vec[vc + j] - kv_tile[j]) * beta;
            }
            for k_i in 0..128 {
                let row = &mut tile[k_i * GDN_V_TILE..(k_i + 1) * GDN_V_TILE];
                let k_val = k_vec[k_i];
                for j in 0..GDN_V_TILE {
                    row[j] += k_val * d_tile[j];
                }
            }
        }
        return;
    }

    let mut kv_mem = [0.0_f32; 256];
    let mut delta = [0.0_f32; 256];
    let kv_s = &mut kv_mem[..v_head_dim];
    for k_i in 0..k_head_dim {
        let row = &mut s_mat[k_i * v_head_dim..(k_i + 1) * v_head_dim];
        let k_val = k_vec[k_i];
        for v_j in 0..v_head_dim {
            let decayed = row[v_j] * decay;
            row[v_j] = decayed;
            kv_s[v_j] += decayed * k_val;
        }
    }
    let d_s = &mut delta[..v_head_dim];
    for v_j in 0..v_head_dim {
        d_s[v_j] = (v_vec[v_j] - kv_s[v_j]) * beta;
    }
    for k_i in 0..k_head_dim {
        let row = &mut s_mat[k_i * v_head_dim..(k_i + 1) * v_head_dim];
        let k_val = k_vec[k_i];
        for v_j in 0..v_head_dim {
            row[v_j] += k_val * d_s[v_j];
        }
    }
}

/// Scalar GDN recurrence step supporting both permanently tiled `[4][128][32]` and general
/// row-major `[k_head_dim][v_head_dim]` state layouts with exact decay.
#[allow(clippy::too_many_arguments)]
fn gdn_recurrence_head_scalar(
    s_mat: &mut [f32],
    k_head_dim: usize,
    v_head_dim: usize,
    q_vec: &[f32],
    k_vec: &[f32],
    v_vec: &[f32],
    out_head: &mut [f32],
    beta: f32,
    decay: f32,
) {
    if gdn_uses_tiled_state(k_head_dim, v_head_dim) {
        let mut kv_tile = [0.0_f32; GDN_V_TILE];
        let mut d_tile = [0.0_f32; GDN_V_TILE];
        for tile_idx in 0..4 {
            let vc = tile_idx * GDN_V_TILE;
            let tile = &mut s_mat[tile_idx * 4096..(tile_idx + 1) * 4096];
            kv_tile.fill(0.0);
            for k_i in 0..128 {
                let row = &mut tile[k_i * GDN_V_TILE..(k_i + 1) * GDN_V_TILE];
                let k_val = k_vec[k_i];
                for j in 0..GDN_V_TILE {
                    let decayed = row[j] * decay;
                    row[j] = decayed;
                    kv_tile[j] += decayed * k_val;
                }
            }
            for j in 0..GDN_V_TILE {
                d_tile[j] = (v_vec[vc + j] - kv_tile[j]) * beta;
            }
            let out_t = &mut out_head[vc..vc + GDN_V_TILE];
            out_t.fill(0.0);
            for k_i in 0..128 {
                let row = &mut tile[k_i * GDN_V_TILE..(k_i + 1) * GDN_V_TILE];
                let k_val = k_vec[k_i];
                let q_val = q_vec[k_i];
                for j in 0..GDN_V_TILE {
                    let upd = row[j] + k_val * d_tile[j];
                    row[j] = upd;
                    out_t[j] += upd * q_val;
                }
            }
        }
        return;
    }

    let mut kv_mem = [0.0_f32; 256];
    let mut delta = [0.0_f32; 256];
    let kv_s = &mut kv_mem[..v_head_dim];
    for k_i in 0..k_head_dim {
        let row = &mut s_mat[k_i * v_head_dim..(k_i + 1) * v_head_dim];
        let k_val = k_vec[k_i];
        for v_j in 0..v_head_dim {
            let decayed = row[v_j] * decay;
            row[v_j] = decayed;
            kv_s[v_j] += decayed * k_val;
        }
    }
    let d_s = &mut delta[..v_head_dim];
    for v_j in 0..v_head_dim {
        d_s[v_j] = (v_vec[v_j] - kv_s[v_j]) * beta;
    }
    out_head.fill(0.0);
    for k_i in 0..k_head_dim {
        let row = &mut s_mat[k_i * v_head_dim..(k_i + 1) * v_head_dim];
        let k_val = k_vec[k_i];
        let q_val = q_vec[k_i];
        for v_j in 0..v_head_dim {
            let updated = row[v_j] + k_val * d_s[v_j];
            row[v_j] = updated;
            out_head[v_j] += updated * q_val;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_gdn_multi(
    cfg: &Qwen4Config,
    dispatch: &ModelDispatchProfile,
    gdn: &GatedDeltaNetWeights,
    layer_idx: usize,
    slots: &mut [SpecSlotForwardItem<'_>],
    ranges: &[(usize, usize)],
    t_total: usize,
    b: &mut BatchScratch,
) {
    let h = cfg.hidden_size;
    let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let conv_dim = key_dim * 2 + val_dim;
    let nv = cfg.linear_num_value_heads;

    let x_all = &b.mixed_all[..t_total * h];
    let need_rot = gdn.in_proj_qkv.is_fwht() || gdn.in_proj_z.is_fwht();
    let x_rot = &mut b.mixed_rot_all[..t_total * h];
    if need_rot {
        fwht_f32_batch(x_all, h, t_total, x_rot);
    }

    let qkv_all = &mut b.gdn_qkv_all[..t_total * conv_dim];
    let z_all = &mut b.gdn_z_all[..t_total * val_dim];
    let b_all = &mut b.gdn_b_all[..t_total * nv];
    let a_all = &mut b.gdn_a_all[..t_total * nv];

    matmat_fused_par(
        &mut [
            (&gdn.in_proj_b, x_all, b_all),
            (&gdn.in_proj_a, x_all, a_all),
            (
                &gdn.in_proj_qkv,
                if gdn.in_proj_qkv.is_fwht() { x_rot } else { x_all },
                qkv_all,
            ),
            (
                &gdn.in_proj_z,
                if gdn.in_proj_z.is_fwht() { x_rot } else { x_all },
                z_all,
            ),
        ],
        t_total,
    );

    let k_size = cfg.linear_conv_kernel_dim;
    let k_head_dim = cfg.linear_key_head_dim;
    let v_head_dim = cfg.linear_value_head_dim;
    let n_kh = cfg.linear_num_key_heads;
    let q_scale = (k_head_dim as f32).sqrt().recip();

    // Stash raw pre-conv1d `conv_in` for any deferred speculative slot before `conv1d` runs in-place.
    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
        if let Some(stash) = slot.spec_stash.as_deref_mut() {
            let gs = stash.gdn_layers[layer_idx].get_or_insert_with(|| GdnSpecStash {
                conv_in: Vec::new(),
                k: Vec::new(),
                v: Vec::new(),
                betas: Vec::new(),
                decays: Vec::new(),
            });
            gs.conv_in.clear();
            gs.conv_in
                .extend_from_slice(&qkv_all[start * conv_dim..end * conv_dim]);
        }
    }

    // Extract disjoint per-slot pointers and fuse SoA `conv1d + silu + l2norm` per head block
    // in ONE coalesced dispatch (eliminating the second barrier and the full `qkv_all` reload).
    let mut qkv_rest = qkv_all;
    let mut conv_meta: Vec<(usize, SendMutPtr, SendMutPtr, bool)> = Vec::with_capacity(slots.len());
    let mut slot_meta: Vec<(usize, usize, SendMutPtr, bool)> = Vec::with_capacity(slots.len());
    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
        let len = end - start;
        let (qkv_slot, rest) = qkv_rest.split_at_mut(len * conv_dim);
        qkv_rest = rest;
        let commit_state = slot.spec_stash.is_none();
        let AttnState::Linear {
            conv_state,
            recurrent_state,
        } = &mut slot.cache.attn_states[layer_idx]
        else {
            unreachable!("layer type mismatch between model and cache");
        };
        conv_meta.push((
            len,
            SendMutPtr(qkv_slot.as_mut_ptr()),
            SendMutPtr(conv_state.as_mut_ptr()),
            commit_state,
        ));
        slot_meta.push((
            start,
            end,
            SendMutPtr(recurrent_state.as_mut_ptr()),
            commit_state,
        ));
    }

    let n_slots_w = conv_meta.len();
    let n_blocks = n_kh * 2 + nv;
    #[cfg(target_arch = "x86_64")]
    let use_128_avx512 = k_head_dim == 128
        && v_head_dim == 128
        && std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let use_128_avx512 = false;
    let use_conv_128_avx512 = use_128_avx512 && k_size == 4;

    #[cfg(target_arch = "x86_64")]
    if use_conv_128_avx512 {
        let run_conv_block = |si: usize, bi: usize| {
            let (len, qkv_p, st_p, commit_state) = conv_meta[si];
            let (ch0, kind) = if bi < n_kh {
                (bi * 128, GdnBlockKind::Q)
            } else if bi < n_kh * 2 {
                (key_dim + (bi - n_kh) * 128, GdnBlockKind::K)
            } else {
                (key_dim * 2 + (bi - n_kh * 2) * 128, GdnBlockKind::V)
            };
            // SAFETY: `use_conv_128_avx512` guarantees AVX-512F, `k_size == 4`, `block_len == 128`;
            // each `(si, bi)` owns disjoint head-block channels `[ch0..ch0 + 128]` across `qkv_p` & `st_p`.
            unsafe {
                if commit_state {
                    gdn_conv1d_silu_l2norm_block_128_avx512::<false, true>(
                        qkv_p.0,
                        st_p.0,
                        gdn.conv1d_soa.as_ptr(),
                        conv_dim,
                        len,
                        ch0,
                        kind,
                        q_scale,
                    );
                } else {
                    gdn_conv1d_silu_l2norm_block_128_avx512::<false, false>(
                        qkv_p.0,
                        st_p.0,
                        gdn.conv1d_soa.as_ptr(),
                        conv_dim,
                        len,
                        ch0,
                        kind,
                        q_scale,
                    );
                }
            }
        };
        if n_slots_w == 1 && t_total == 1 {
            for bi in 0..n_blocks {
                run_conv_block(0, bi);
            }
        } else {
            let total_units = n_slots_w * n_blocks;
            let target_tasks = (pool::num_threads() * 2).min(64).min(total_units);
            let units_per_task = total_units.div_ceil(target_tasks).max(1);
            let n_tasks = total_units.div_ceil(units_per_task);
            pool::parallel_for_dynamic(n_tasks, |task| {
                let unit_start = task * units_per_task;
                let unit_end = (unit_start + units_per_task).min(total_units);
                for unit in unit_start..unit_end {
                    run_conv_block(unit / n_blocks, unit % n_blocks);
                }
            });
        }
    } else {
        let state_len = k_size - 1;
        let run_slot = |si: usize| {
            let (len, qkv_p, st_p, commit_state) = conv_meta[si];
            // SAFETY: Each `si` owns disjoint `qkv_slot` and `conv_state`.
            let qkv_slot = unsafe { std::slice::from_raw_parts_mut(qkv_p.0, len * conv_dim) };
            let st_slot = unsafe { std::slice::from_raw_parts_mut(st_p.0, conv_dim * state_len) };
            if commit_state {
                gdn_conv1d_silu_l2norm_slot_scalar(
                    qkv_slot,
                    st_slot,
                    &gdn.conv1d_soa,
                    conv_dim,
                    k_size,
                    n_kh,
                    k_head_dim,
                    q_scale,
                );
            } else {
                let mut local_st = st_slot.to_vec();
                gdn_conv1d_silu_l2norm_slot_scalar(
                    qkv_slot,
                    &mut local_st,
                    &gdn.conv1d_soa,
                    conv_dim,
                    k_size,
                    n_kh,
                    k_head_dim,
                    q_scale,
                );
            }
        };
        if n_slots_w >= 2 {
            pool::parallel_for_dynamic(n_slots_w, run_slot);
        } else {
            for si in 0..n_slots_w {
                run_slot(si);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (n_blocks, use_conv_128_avx512);
        let state_len = k_size - 1;
        let run_slot = |si: usize| {
            let (len, qkv_p, st_p, commit_state) = conv_meta[si];
            let qkv_slot = unsafe { std::slice::from_raw_parts_mut(qkv_p.0, len * conv_dim) };
            let st_slot = unsafe { std::slice::from_raw_parts_mut(st_p.0, conv_dim * state_len) };
            if commit_state {
                gdn_conv1d_silu_l2norm_slot_scalar(
                    qkv_slot,
                    st_slot,
                    &gdn.conv1d_soa,
                    conv_dim,
                    k_size,
                    n_kh,
                    k_head_dim,
                    q_scale,
                );
            } else {
                let mut local_st = st_slot.to_vec();
                gdn_conv1d_silu_l2norm_slot_scalar(
                    qkv_slot,
                    &mut local_st,
                    &gdn.conv1d_soa,
                    conv_dim,
                    k_size,
                    n_kh,
                    k_head_dim,
                    q_scale,
                );
            }
        };
        if n_slots_w >= 2 {
            pool::parallel_for_dynamic(n_slots_w, run_slot);
        } else {
            for si in 0..n_slots_w {
                run_slot(si);
            }
        }
    }

    let head_stride = k_head_dim * v_head_dim;
    let qkv_ro = &*b.gdn_qkv_all;
    let z_ro = &*z_all;
    let b_ro = &*b_all;
    let a_ro = &*a_all;
    // Stash post-conv1d+silu+l2norm `(k, v, betas, decays)` for deferred speculative slots.
    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
        if let Some(stash) = slot.spec_stash.as_deref_mut() {
            let len = end - start;
            let gs = stash.gdn_layers[layer_idx]
                .as_mut()
                .expect("GDN spec stash initialized before conv1d");
            gs.k.resize(len * key_dim, 0.0);
            gs.v.resize(len * val_dim, 0.0);
            gs.betas.resize(len * nv, 0.0);
            gs.decays.resize(len * nv, 0.0);
            for local_t in 0..len {
                let t = start + local_t;
                let qkv_t = &qkv_ro[t * conv_dim..(t + 1) * conv_dim];
                gs.k[local_t * key_dim..(local_t + 1) * key_dim]
                    .copy_from_slice(&qkv_t[key_dim..key_dim * 2]);
                gs.v[local_t * val_dim..(local_t + 1) * val_dim]
                    .copy_from_slice(&qkv_t[key_dim * 2..key_dim * 2 + val_dim]);
                for vh in 0..nv {
                    let neg_exp_a = gdn.neg_exp_a[vh];
                    let dt_b = gdn.dt_bias[vh];
                    gs.betas[local_t * nv + vh] = sigmoid(b_ro[t * nv + vh]);
                    gs.decays[local_t * nv + vh] =
                        (neg_exp_a * softplus(a_ro[t * nv + vh] + dt_b)).exp();
                }
            }
        }
    }

    let v_per_k = nv / n_kh;
    let eps = cfg.rms_norm_eps;
    let gate_act = cfg.output_gate_act;
    let heads_out_ptr = SendMutPtr(b.gdn_heads_out_all.as_mut_ptr());

    gdn_for_each_head(dispatch, n_slots_w, nv, t_total == n_slots_w, |si, vh| {
        let (start, end, rec_ptr, commit_state) = slot_meta[si];
        // SAFETY: Each `(si, vh)` owns a disjoint `k_head_dim * v_head_dim` head slice.
        let s_mat = unsafe {
            std::slice::from_raw_parts_mut({ rec_ptr }.0.add(vh * head_stride), head_stride)
        };
        let kh = vh / v_per_k;
        let len = end - start;
        let out_p = heads_out_ptr;
        let neg_exp_a = gdn.neg_exp_a[vh];
        let dt_b = gdn.dt_bias[vh];

        #[cfg(target_arch = "x86_64")]
        if use_128_avx512 && (len >= 2 || !commit_state) {
            let mut betas = [0.0_f32; 256];
            let mut decays = [0.0_f32; 256];
            if commit_state {
                let mut off = 0usize;
                while off < len {
                    let ch = (len - off).min(256);
                    for j in 0..ch {
                        let t = start + off + j;
                        betas[j] = sigmoid(b_ro[t * nv + vh]);
                        decays[j] = (neg_exp_a * softplus(a_ro[t * nv + vh] + dt_b)).exp();
                    }
                    // SAFETY: `use_128_avx512` guarantees AVX-512F and `k_head_dim == v_head_dim == 128`;
                    // each `(si, vh)` owns disjoint `s_mat` and `out_base` rows.
                    unsafe {
                        gdn_recurrence_head_128_tiled_avx512::<true>(
                            s_mat,
                            qkv_ro.as_ptr().add((start + off) * conv_dim),
                            conv_dim,
                            kh,
                            vh,
                            key_dim,
                            { out_p }.0.add((start + off) * val_dim),
                            val_dim,
                            &betas[..ch],
                            &decays[..ch],
                            ch,
                        );
                    }
                    off += ch;
                }
            } else {
                assert!(
                    len <= 256,
                    "deferred speculative GDN verify len {len} exceeds 256"
                );
                for j in 0..len {
                    let t = start + j;
                    betas[j] = sigmoid(b_ro[t * nv + vh]);
                    decays[j] = (neg_exp_a * softplus(a_ro[t * nv + vh] + dt_b)).exp();
                }
                // SAFETY: `WRITE_BACK = false` reads `s_mat` into stack L1d tiles without mutating `s_mat`.
                unsafe {
                    gdn_recurrence_head_128_tiled_avx512::<false>(
                        s_mat,
                        qkv_ro.as_ptr().add(start * conv_dim),
                        conv_dim,
                        kh,
                        vh,
                        key_dim,
                        { out_p }.0.add(start * val_dim),
                        val_dim,
                        &betas[..len],
                        &decays[..len],
                        len,
                    );
                }
            }
            for local_t in 0..len {
                let t = start + local_t;
                // SAFETY: Each `(si, vh)` owns strictly disjoint output slices.
                let out_head = unsafe {
                    std::slice::from_raw_parts_mut(
                        { out_p }.0.add(t * val_dim + vh * v_head_dim),
                        v_head_dim,
                    )
                };
                rmsnorm_gated_in_place(
                    out_head,
                    &z_ro[t * val_dim + vh * v_head_dim..t * val_dim + (vh + 1) * v_head_dim],
                    &gdn.norm,
                    eps,
                    gate_act,
                );
            }
            return;
        }

        let mut s_local = if commit_state {
            Vec::new()
        } else {
            s_mat.to_vec()
        };
        let s_work: &mut [f32] = if commit_state { s_mat } else { &mut s_local };
        for local_t in 0..len {
            let t = start + local_t;
            let qkv_t = &qkv_ro[t * conv_dim..(t + 1) * conv_dim];
            let q_vec = &qkv_t[kh * k_head_dim..(kh + 1) * k_head_dim];
            let k_vec = &qkv_t[key_dim + kh * k_head_dim..key_dim + (kh + 1) * k_head_dim];
            let v_vec =
                &qkv_t[key_dim * 2 + vh * v_head_dim..key_dim * 2 + (vh + 1) * v_head_dim];

            let beta = sigmoid(b_ro[t * nv + vh]);
            let decay = (neg_exp_a * softplus(a_ro[t * nv + vh] + dt_b)).exp();

            // SAFETY: Each `(start..end, vh)` task owns strictly disjoint output slices.
            let out_head = unsafe {
                std::slice::from_raw_parts_mut(
                    { out_p }.0.add(t * val_dim + vh * v_head_dim),
                    v_head_dim,
                )
            };
            if use_128_avx512 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    gdn_recurrence_head_128_avx512(
                        s_work, q_vec, k_vec, v_vec, out_head, beta, decay,
                    );
                }
            } else {
                gdn_recurrence_head_scalar(
                    s_work, k_head_dim, v_head_dim, q_vec, k_vec, v_vec, out_head, beta, decay,
                );
            }
            rmsnorm_gated_in_place(
                out_head,
                &z_ro[t * val_dim + vh * v_head_dim..t * val_dim + (vh + 1) * v_head_dim],
                &gdn.norm,
                eps,
                gate_act,
            );
        }
    });

    let heads_out_all = &b.gdn_heads_out_all[..t_total * val_dim];
    let out_in = if gdn.out_proj.is_fwht() {
        let rot = &mut b.gdn_out_rot_all[..t_total * val_dim];
        fwht_f32_batch(heads_out_all, val_dim, t_total, rot);
        &*rot
    } else {
        heads_out_all
    };
    gdn.out_proj
        .matmat(out_in, t_total, &mut b.sub_out_all[..t_total * h]);
}

#[allow(clippy::too_many_arguments)]
/// Select the exact top-`group_budget` indexer blocks via `O(G)` `select_nth_unstable_by`
/// (with identical tie-breaking `score desc, group_id asc`), sort the selected block IDs
/// ascending for sequential KV cache access, and expand to KV token positions + causal tail.
#[inline]
pub(crate) fn select_top_qsa_groups(
    scores_buf: &mut [(f32, usize)],
    group_budget: usize,
    complete_groups: usize,
    compress_ratio: usize,
    kv_len: usize,
    sel: &mut Vec<usize>,
) {
    sel.clear();
    if group_budget > 0 {
        let cmp =
            |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
        scores_buf.select_nth_unstable_by(group_budget - 1, cmp);
        let top = &mut scores_buf[..group_budget];
        top.sort_unstable_by_key(|&(_, g)| g);
        for &(_, g) in top.iter() {
            let base = g * compress_ratio;
            sel.extend(base..base + compress_ratio);
        }
    }
    sel.extend(complete_groups * compress_ratio..kv_len);
}

/// Merge `m_q <= 8` strictly sorted KV position lists into sorted `union_pos` with an 8-bit
/// query presence bitmask `union_masks[i]` (bit `m` is 1 iff `union_pos[i]` is in `sels[m]`).
fn build_sorted_union_kv(
    sels: &[Vec<usize>],
    union_pos: &mut Vec<usize>,
    union_masks: &mut Vec<u8>,
) {
    let m_q = sels.len();
    debug_assert!((2..=8).contains(&m_q));
    let mut cur_idx = [0usize; 8];
    let mut cur_val = [usize::MAX; 8];
    for m in 0..m_q {
        if let Some(&v) = sels[m].first() {
            cur_val[m] = v;
        }
    }
    union_pos.clear();
    union_masks.clear();
    loop {
        let mut mv = usize::MAX;
        for &v in &cur_val[..m_q] {
            if v < mv {
                mv = v;
            }
        }
        if mv == usize::MAX {
            break;
        }
        let mut mask = 0u8;
        for m in 0..m_q {
            if cur_val[m] == mv {
                mask |= 1u8 << m;
                cur_idx[m] += 1;
                cur_val[m] = sels[m].get(cur_idx[m]).copied().unwrap_or(usize::MAX);
            }
        }
        union_pos.push(mv);
        union_masks.push(mask);
    }
}

/// Score `m_q` consecutive 8-head GQA queries (`kv_groups == 8`) against `sel` F16 key rows
/// (optionally masked via `masks` for Sparse Union-KV Batching), using the register-tiled
/// AVX-512 block kernel when `hd == 256` and `dot_f16_f32_8q` for general `hd`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn qsa_dot_8q_part(
    q_base: &[f32],
    q_stride: usize,
    m_q: usize,
    hd: usize,
    k_cache: &PagedKvCache,
    kvh: usize,
    sel: &[usize],
    masks: Option<&[u8]>,
    scale: f32,
    scores: &mut [f32],
    score_stride: usize,
) {
    if hd == 256 {
        if let Some(ms) = masks {
            qsa_dot_8q_block_masked(
                q_base,
                q_stride,
                m_q,
                k_cache.pages(),
                kvh,
                sel,
                ms,
                scale,
                scores,
                score_stride,
            );
        } else {
            qsa_dot_8q_block(
                q_base,
                q_stride,
                m_q,
                k_cache.pages(),
                kvh,
                sel,
                scale,
                scores,
                score_stride,
            );
        }
        return;
    }
    let mut dots = [0.0_f32; 8];
    for (idx, &kt) in sel.iter().enumerate() {
        let msk = masks.map_or(u8::MAX, |ms| ms[idx]);
        if msk == 0 {
            continue;
        }
        let k_vec = k_cache.row_slice(kt, kvh);
        for m in 0..m_q {
            if (msk & (1u8 << m)) == 0 {
                continue;
            }
            let q_grp = &q_base[m * q_stride..m * q_stride + 8 * hd];
            dot_f16_f32_8q(q_grp, hd, k_vec, &mut dots);
            for (g, &d) in dots.iter().enumerate() {
                scores[(m * 8 + g) * score_stride + idx] = d * scale;
            }
        }
    }
}

/// Raw-pointer 8-head GQA value accumulation (`kv_groups == 8`) over `m_q` query tokens and `sel`
/// F16 V rows without constructing strided `&mut [f32]` slices across concurrent KV heads.
///
/// # Safety
/// For every `m in 0..m_q`, `out_base.add(m * out_stride .. m * out_stride + 8 * hd)` must be
/// valid, exclusively owned for writes, and non-overlapping with any other thread's writes.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn qsa_v_accum_8q_part_ptr(
    out_base: *mut f32,
    out_stride: usize,
    m_q: usize,
    hd: usize,
    scores: &[f32],
    score_stride: usize,
    v_cache: &PagedKvCache,
    kvh: usize,
    sel: &[usize],
) {
    if hd == 256 {
        // SAFETY: Caller guarantees each `m`'s `8 * 256` output slice is exclusively owned.
        unsafe {
            qsa_v_accum_8q_block_ptr(
                out_base,
                out_stride,
                m_q,
                scores,
                score_stride,
                v_cache.pages(),
                kvh,
                sel,
            );
        }
        return;
    }
    for m in 0..m_q {
        // SAFETY: Caller guarantees each `m`'s `8 * hd` range is valid and exclusively owned.
        unsafe { std::ptr::write_bytes(out_base.add(m * out_stride), 0, 8 * hd) };
    }
    let mut ws = [0.0_f32; 8];
    for (idx, &kt) in sel.iter().enumerate() {
        let v_vec = v_cache.row_slice(kt, kvh);
        for m in 0..m_q {
            let mut any_nz = false;
            for (g, slot) in ws.iter_mut().enumerate() {
                let w = scores[(m * 8 + g) * score_stride + idx];
                *slot = w;
                any_nz |= w.to_bits() != 0;
            }
            if any_nz {
                // SAFETY: Each `m`'s `8 * hd` range is strictly disjoint across concurrent `kvh` workers.
                let out_m =
                    unsafe { std::slice::from_raw_parts_mut(out_base.add(m * out_stride), 8 * hd) };
                axpy_f16_f32_8q(out_m, hd, &ws, v_vec);
            }
        }
    }
}

/// Accumulate `m_q` consecutive 8-head GQA outputs (`kv_groups == 8`) over `sel` F16 V rows.
#[allow(clippy::too_many_arguments)]
#[inline]
fn qsa_v_accum_8q_part(
    out_base: &mut [f32],
    out_stride: usize,
    m_q: usize,
    hd: usize,
    scores: &[f32],
    score_stride: usize,
    v_cache: &PagedKvCache,
    kvh: usize,
    sel: &[usize],
) {
    debug_assert!(m_q == 0 || out_base.len() >= (m_q - 1) * out_stride + 8 * hd);
    // SAFETY: `out_base` is an exclusively borrowed mutable slice covering all `m in 0..m_q`.
    unsafe {
        qsa_v_accum_8q_part_ptr(
            out_base.as_mut_ptr(),
            out_stride,
            m_q,
            hd,
            scores,
            score_stride,
            v_cache,
            kvh,
            sel,
        );
    }
}

/// Minimum selected KV length before engaging Split-KV FlashDecoding.
/// Below this threshold, KV fits in L2 cache and keeping the original per-Q-head path preserves
/// bit-exact short-context parity (`0.00000` on `check_ref`) with zero split/merge overhead.
const QSA_SPLIT_KV_MIN_LEN: usize = 1024;
/// Target KV positions per Split-KV partition.
const QSA_SPLIT_KV_CHUNK: usize = 512;
/// Maximum Split-KV partitions per KV head (`2 KV heads × 4 splits = 8 tasks` fits inside CCD0's
/// 96 MiB 3D V-Cache on 16-core dual-CCD CPUs, avoiding cross-CCD KV traffic at `S=1`).
const QSA_SPLIT_KV_MAX_SPLITS: usize = 4;

/// Split-KV FlashDecoding GQA-8 for a single token (`B == 1`): splits `sel` across worker threads
/// per KV head so all 8 GQA query heads share ONE K/V pass per split, then merges partial
/// `(m, l, acc)` via exact online softmax reduction and applies the sigmoid output gate.
#[allow(clippy::too_many_arguments)]
fn qsa_split_kv_single_8q(
    q_all: &[f32],
    gate_all: &[f32],
    k_cache: &PagedKvCache,
    v_cache: &PagedKvCache,
    n_kv: usize,
    hd: usize,
    sel: &[usize],
    scale: f32,
    split_m: &mut Vec<f32>,
    split_l: &mut Vec<f32>,
    split_acc: &mut Vec<f32>,
    attn_out: &mut [f32],
) {
    let sl = sel.len();
    let n_threads = pool::num_threads();
    let n_splits = if sl >= QSA_SPLIT_KV_MIN_LEN && n_kv < n_threads {
        (n_threads / n_kv)
            .min(sl / QSA_SPLIT_KV_CHUNK)
            .clamp(1, QSA_SPLIT_KV_MAX_SPLITS)
    } else {
        1
    };

    if n_splits == 1 {
        pool::par_chunks_mut(attn_out, 8 * hd, |kvh, out_group| {
            QSA_SCORES_TLS.with(|cell| {
                let mut scores_buf = cell.borrow_mut();
                scores_buf.resize(8 * sl, 0.0);
                let q_base = kvh * 8 * hd;
                qsa_dot_8q_part(
                    &q_all[q_base..q_base + 8 * hd],
                    8 * hd,
                    1,
                    hd,
                    k_cache,
                    kvh,
                    sel,
                    None,
                    scale,
                    &mut scores_buf,
                    sl,
                );
                for g in 0..8 {
                    softmax_in_place(&mut scores_buf[g * sl..(g + 1) * sl]);
                }
                qsa_v_accum_8q_part(
                    out_group,
                    8 * hd,
                    1,
                    hd,
                    &scores_buf,
                    sl,
                    v_cache,
                    kvh,
                    sel,
                );
                for g in 0..8 {
                    mul_sigmoid_in_place(
                        &mut out_group[g * hd..(g + 1) * hd],
                        &gate_all[q_base + g * hd..q_base + (g + 1) * hd],
                    );
                }
            });
        });
        return;
    }

    split_m.resize(n_kv * 8 * n_splits, f32::NEG_INFINITY);
    split_l.resize(n_kv * 8 * n_splits, 0.0);
    split_acc.resize(n_kv * n_splits * 8 * hd, 0.0);
    let m_ptr = SendMutPtr(split_m.as_mut_ptr());
    let l_ptr = SendMutPtr(split_l.as_mut_ptr());
    let acc_ptr = SendMutPtr(split_acc.as_mut_ptr());
    let total_tasks = n_kv * n_splits;
    pool::parallel_for_dynamic(total_tasks, |ti| {
        let kvh = ti / n_splits;
        let sp = ti % n_splits;
        let c0 = sp * sl / n_splits;
        let c1 = (sp + 1) * sl / n_splits;
        let sel_chunk = &sel[c0..c1];
        let cl = sel_chunk.len();
        let q_base = kvh * 8 * hd;
        QSA_SCORES_TLS.with(|cell| {
            let mut scores_buf = cell.borrow_mut();
            scores_buf.resize(8 * cl, 0.0);
            qsa_dot_8q_part(
                &q_all[q_base..q_base + 8 * hd],
                8 * hd,
                1,
                hd,
                k_cache,
                kvh,
                sel_chunk,
                None,
                scale,
                &mut scores_buf,
                cl,
            );
            for g in 0..8 {
                let (mv, lv) = softmax_unnorm_in_place(&mut scores_buf[g * cl..(g + 1) * cl]);
                let ml_idx = (kvh * 8 + g) * n_splits + sp;
                // SAFETY: `(kvh, sp)` is unique across `0..total_tasks`.
                unsafe {
                    *{ m_ptr }.0.add(ml_idx) = mv;
                    *{ l_ptr }.0.add(ml_idx) = lv;
                }
            }
            // SAFETY: `(kvh, sp)` owns a strictly disjoint `8 * hd` partial accumulator slice.
            let acc_slice = unsafe {
                std::slice::from_raw_parts_mut({ acc_ptr }.0.add(ti * 8 * hd), 8 * hd)
            };
            qsa_v_accum_8q_part(
                acc_slice,
                8 * hd,
                1,
                hd,
                &scores_buf,
                cl,
                v_cache,
                kvh,
                sel_chunk,
            );
        });
    });

    for kvh in 0..n_kv {
        let acc_kvh_base = kvh * n_splits * 8 * hd;
        for g in 0..8 {
            let qh = kvh * 8 + g;
            let ml_off = qh * n_splits;
            let out_h = &mut attn_out[qh * hd..(qh + 1) * hd];
            qsa_merge_split_kv_head(
                &split_m[ml_off..ml_off + n_splits],
                &split_l[ml_off..ml_off + n_splits],
                &split_acc[acc_kvh_base + g * hd..],
                8 * hd,
                out_h,
            );
            mul_sigmoid_in_place(out_h, &gate_all[qh * hd..(qh + 1) * hd]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_qsa_multi(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    layer_idx: usize,
    slots: &mut [SpecSlotForwardItem<'_>],
    ranges: &[(usize, usize)],
    t_total: usize,
    b: &mut BatchScratch,
) {
    let h = cfg.hidden_size;
    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let o_in = n_q * hd;
    let kv_out = n_kv * hd;
    let i_nq = cfg.indexer_n_heads;
    let i_hd = cfg.indexer_head_dim;
    let iq_dim = i_nq * i_hd;
    let i_qk_out = (i_nq + cfg.indexer_kv_heads) * i_hd;
    let eps = cfg.rms_norm_eps;
    let rope_half = rope_inv_freq.len();
    let compress_ratio = cfg.indexer_compress_ratio;
    let scale = (hd as f32).sqrt().recip();
    let kv_groups = n_q / n_kv;
    let group_budget = cfg.indexer_budget / compress_ratio;
    let inv_sqrt_ihd = (i_hd as f32).sqrt().recip();
    let n_threads = pool::num_threads();

    let x_all = &b.mixed_all[..t_total * h];
    let need_rot = qsa.q_proj.is_fwht() || qsa.k_proj.is_fwht() || qsa.v_proj.is_fwht();
    let x_rot = &mut b.mixed_rot_all[..t_total * h];
    if need_rot {
        fwht_f32_batch(x_all, h, t_total, x_rot);
    }

    let qg_all = &mut b.qsa_qg_all[..t_total * o_in * 2];
    let k_all = &mut b.qsa_k_all[..t_total * kv_out];
    let v_all = &mut b.qsa_v_all[..t_total * kv_out];
    let iqk_all = &mut b.qsa_iqk_all[..t_total * i_qk_out];

    matmat_fused_par(
        &mut [
            (&qsa.index_qk_proj, x_all, iqk_all),
            (
                &qsa.q_proj,
                if qsa.q_proj.is_fwht() { x_rot } else { x_all },
                qg_all,
            ),
            (
                &qsa.k_proj,
                if qsa.k_proj.is_fwht() { x_rot } else { x_all },
                k_all,
            ),
            (
                &qsa.v_proj,
                if qsa.v_proj.is_fwht() { x_rot } else { x_all },
                v_all,
            ),
        ],
        t_total,
    );

    // Phase A: Q/K/V/index_q norm + RoPE + F16 KV cache append + `compressed_k` + top-K selection.
    // When `slots.len() >= n_threads` (e.g. `S=16..48` multi-slot TG), slots already saturate all
    // cores so run a single-barrier per-slot pass (zero extra barriers or metadata allocs).
    // Otherwise (e.g. `S=1` PP / PLD verify / small-batch TG), parallelize across tokens and batch
    // up to `M_IDX=8` queries per FP32 `compressed_k` load.
    let qg_ro = &*qg_all;
    let k_ro = &*k_all;
    let v_ro = &*v_all;
    let iqk_ro = &*iqk_all;
    let cos_ro = &b.cos_all[..t_total * rope_half];
    let sin_ro = &b.sin_all[..t_total * rope_half];

    // Snapshot pre-step QSA cache state and pre-size `ik` buffer for any deferred speculative slots
    // before either Phase-A branch appends KV or updates compressed indexer keys.
    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
        if let Some(stash) = slot.spec_stash.as_deref_mut() {
            let len = end - start;
            let AttnState::Full {
                k_cache,
                v_cache,
                compressed_k,
                tail_k,
                tail_len,
                tail_start_pos,
            } = &slot.cache.attn_states[layer_idx]
            else {
                unreachable!("layer type mismatch between model and cache");
            };
            let qs = stash.qsa_layers[layer_idx].get_or_insert_with(|| QsaSpecStash {
                orig_k_len: 0,
                orig_v_len: 0,
                orig_compressed_k_len: 0,
                orig_tail_k: Vec::new(),
                orig_tail_len: 0,
                orig_tail_start_pos: 0,
                ik: Vec::new(),
            });
            qs.orig_k_len = k_cache.len_tokens();
            qs.orig_v_len = v_cache.len_tokens();
            qs.orig_compressed_k_len = compressed_k.len();
            qs.orig_tail_k.clone_from(tail_k);
            qs.orig_tail_len = *tail_len;
            qs.orig_tail_start_pos = *tail_start_pos;
            qs.ik.resize(len * i_hd, 0.0);
        }
    }

    if slots.len() >= n_threads {
        type QsaSlotJob<'a> = (
            usize,
            usize,
            usize,
            &'a mut AttnState,
            &'a mut Scratch,
            &'a mut [f32],
            &'a mut [f32],
            &'a mut [Vec<usize>],
            &'a mut [bool],
            Option<&'a mut [f32]>,
        );
        let mut q_rest = &mut b.qsa_q_all[..t_total * o_in];
        let mut gate_rest = &mut b.qsa_gate_all[..t_total * o_in];
        let mut sel_rest = &mut b.qsa_sel_all[..t_total];
        let mut sel_dense_rest = &mut b.qsa_sel_dense[..t_total];
        let mut slot_jobs: Vec<Option<QsaSlotJob<'_>>> = Vec::with_capacity(slots.len());
        for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
            let len = end - start;
            let (q_slot, qr) = q_rest.split_at_mut(len * o_in);
            q_rest = qr;
            let (gate_slot, gr) = gate_rest.split_at_mut(len * o_in);
            gate_rest = gr;
            let (sel_slot, sr) = sel_rest.split_at_mut(len);
            sel_rest = sr;
            let (sel_dense_slot, sdr) = sel_dense_rest.split_at_mut(len);
            sel_dense_rest = sdr;
            let base_pos = slot.cache.pos;
            let attn_state = &mut slot.cache.attn_states[layer_idx];
            let qs_ik_slot: Option<&mut [f32]> = slot
                .spec_stash
                .as_deref_mut()
                .map(|st| st.qsa_layers[layer_idx].as_mut().unwrap().ik.as_mut_slice());
            let s = &mut slot.cache.scratch;
            slot_jobs.push(Some((
                start,
                end,
                base_pos,
                attn_state,
                s,
                q_slot,
                gate_slot,
                sel_slot,
                sel_dense_slot,
                qs_ik_slot,
            )));
        }
        pool::par_chunks_mut(&mut slot_jobs, 1, |_, item| {
            let (
                start,
                end,
                base_pos,
                attn_state,
                s,
                q_slot,
                gate_slot,
                sel_slot,
                sel_dense_slot,
                mut qs_ik_slot,
            ) = item[0].take().unwrap();
            let AttnState::Full {
                k_cache,
                v_cache,
                compressed_k,
                tail_k,
                tail_len,
                tail_start_pos,
            } = attn_state
            else {
                unreachable!("layer type mismatch between model and cache");
            };
            let len = end - start;
            let k_base = k_cache.reserve_append(len);
            let v_base = v_cache.reserve_append(len);
            let mut k_tmp = [0.0_f32; 512];
            let inv_r = 1.0 / (compress_ratio as f32);
            for (local_t, t) in (start..end).enumerate() {
                let pos = base_pos + local_t;
                let cos = &cos_ro[t * rope_half..(t + 1) * rope_half];
                let sin = &sin_ro[t * rope_half..(t + 1) * rope_half];
                let qg_t = &qg_ro[t * o_in * 2..(t + 1) * o_in * 2];
                for qh in 0..n_q {
                    let qg_off = qh * hd * 2;
                    let q_dst = &mut q_slot[local_t * o_in + qh * hd..local_t * o_in + (qh + 1) * hd];
                    rmsnorm_one_centered(&qg_t[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
                    apply_partial_rope_in_place(q_dst, cos, sin);
                    gate_slot[local_t * o_in + qh * hd..local_t * o_in + (qh + 1) * hd]
                        .copy_from_slice(&qg_t[qg_off + hd..qg_off + hd * 2]);
                }

                let k_t = &k_ro[t * kv_out..(t + 1) * kv_out];
                let k_pos = k_base + local_t;
                for kh in 0..n_kv {
                    let k_dst_f32 = &mut k_tmp[..hd];
                    rmsnorm_one_centered(&k_t[kh * hd..(kh + 1) * hd], &qsa.k_norm, None, eps, k_dst_f32);
                    apply_partial_rope_in_place(k_dst_f32, cos, sin);
                    k_cache.write_head_f32(k_pos, kh, k_dst_f32);
                }
                v_cache.write_all_heads_f32(
                    v_base + local_t,
                    &v_ro[t * kv_out..(t + 1) * kv_out],
                );

                let iqk_t = &iqk_ro[t * i_qk_out..(t + 1) * i_qk_out];
                for iq_h in 0..i_nq {
                    let iq_dst = &mut s.qsa_iq_buf[iq_h * i_hd..(iq_h + 1) * i_hd];
                    rmsnorm_one_centered(
                        &iqk_t[iq_h * i_hd..(iq_h + 1) * i_hd],
                        &qsa.index_q_norm,
                        None,
                        eps,
                        iq_dst,
                    );
                    apply_partial_rope_in_place(iq_dst, cos, sin);
                }
                let ik = &iqk_t[iq_dim..iq_dim + i_hd];
                if let Some(ik_dst) = qs_ik_slot.as_deref_mut() {
                    ik_dst[local_t * i_hd..(local_t + 1) * i_hd].copy_from_slice(ik);
                }
                if *tail_len == 0 {
                    *tail_start_pos = pos;
                }
                tail_k[*tail_len * i_hd..(*tail_len + 1) * i_hd].copy_from_slice(ik);
                *tail_len += 1;
                if *tail_len == compress_ratio {
                    s.qsa_k_mean_buf.fill(0.0);
                    for r in 0..compress_ratio {
                        let src = &tail_k[r * i_hd..(r + 1) * i_hd];
                        for d in 0..i_hd {
                            s.qsa_k_mean_buf[d] += src[d];
                        }
                    }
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
                        *tail_start_pos,
                        rope_inv_freq,
                        &mut s.cos_g_buf,
                        &mut s.sin_g_buf,
                    );
                    apply_partial_rope_in_place(&mut s.qsa_k_comp_buf, &s.cos_g_buf, &s.sin_g_buf);
                    compressed_k.extend_from_slice(&s.qsa_k_comp_buf);
                    *tail_len = 0;
                }

                let kv_len = pos + 1;
                let complete_groups = kv_len / compress_ratio;
                let sel = &mut sel_slot[local_t];
                let is_dense = complete_groups <= group_budget;
                sel_dense_slot[local_t] = is_dense;
                if is_dense {
                    sel.clear();
                    sel.extend(0..kv_len);
                } else {
                    s.qsa_scores_buf.resize(complete_groups, (0.0, 0));
                    if i_nq == 4 {
                        indexer_score_4q_batch(
                            &s.qsa_iq_buf[..4 * i_hd],
                            4 * i_hd,
                            1,
                            compressed_k,
                            i_hd,
                            0,
                            complete_groups,
                            inv_sqrt_ihd,
                            &mut s.qsa_scores_buf,
                            complete_groups,
                        );
                    } else {
                        for (g, dst) in s.qsa_scores_buf.iter_mut().enumerate() {
                            let gk = &compressed_k[g * i_hd..(g + 1) * i_hd];
                            let mut acc = 0.0_f32;
                            for iq_h in 0..i_nq {
                                let iq_vec = &s.qsa_iq_buf[iq_h * i_hd..(iq_h + 1) * i_hd];
                                let dot: f32 =
                                    iq_vec.iter().zip(gk).map(|(&qv, &kv)| qv * kv).sum();
                                acc += dot.max(0.0);
                            }
                            *dst = (acc * inv_sqrt_ihd, g);
                        }
                    }
                    select_top_qsa_groups(
                        &mut s.qsa_scores_buf,
                        group_budget,
                        complete_groups,
                        compress_ratio,
                        kv_len,
                        sel,
                    );
                }
            }
        });
    } else {
    b.qsa_tok_meta.clear();
    type SlotKvWriteTarget = ((usize, usize, Vec<SendU16MutPtr>), (usize, usize, Vec<SendU16MutPtr>));
    let mut slot_kv_ptrs: Vec<SlotKvWriteTarget> = Vec::with_capacity(slots.len());
    let mut slot_base_pos: Vec<usize> = Vec::with_capacity(slots.len());
    for (si, (slot, &(start, end))) in slots.iter_mut().zip(ranges.iter()).enumerate() {
        let len = end - start;
        slot_base_pos.push(slot.cache.pos);
        let AttnState::Full {
            k_cache, v_cache, ..
        } = &mut slot.cache.attn_states[layer_idx]
        else {
            unreachable!("layer type mismatch between model and cache");
        };
        let k_target = k_cache.prepare_parallel_append(len);
        let v_target = v_cache.prepare_parallel_append(len);
        slot_kv_ptrs.push((k_target, v_target));
        for local_t in 0..len {
            b.qsa_tok_meta.push((si, local_t));
        }
    }

    {
        let tok_meta_ro = b.qsa_tok_meta.as_slice();
        let slot_kv_ro = slot_kv_ptrs.as_slice();
        let q_ptr = SendMutPtr(b.qsa_q_all.as_mut_ptr());
        let gate_ptr = SendMutPtr(b.qsa_gate_all.as_mut_ptr());
        let iq_ptr = SendMutPtr(b.qsa_iq_all.as_mut_ptr());
        let prep_tok = |t: usize| {
            let (si, local_t) = tok_meta_ro[t];
            let ((k_base, k_first_p, k_ptrs), (v_base, v_first_p, v_ptrs)) = &slot_kv_ro[si];
            let cos = &cos_ro[t * rope_half..(t + 1) * rope_half];
            let sin = &sin_ro[t * rope_half..(t + 1) * rope_half];
            let qg_t = &qg_ro[t * o_in * 2..(t + 1) * o_in * 2];
            // SAFETY: Each `t in 0..t_total` owns disjoint slices of `q_all`, `gate_all`, `iq_all`,
            // and unique `(si, local_t)` head-major slots inside uniquely-owned pages of `k_cache` / `v_cache`.
            let q_t = unsafe { std::slice::from_raw_parts_mut({ q_ptr }.0.add(t * o_in), o_in) };
            let gate_t =
                unsafe { std::slice::from_raw_parts_mut({ gate_ptr }.0.add(t * o_in), o_in) };
            for qh in 0..n_q {
                let qg_off = qh * hd * 2;
                let q_dst = &mut q_t[qh * hd..(qh + 1) * hd];
                rmsnorm_one_centered(&qg_t[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
                apply_partial_rope_in_place(q_dst, cos, sin);
                gate_t[qh * hd..(qh + 1) * hd]
                    .copy_from_slice(&qg_t[qg_off + hd..qg_off + hd * 2]);
            }

            let mut k_tmp = [0.0_f32; 512];
            let k_t = &k_ro[t * kv_out..(t + 1) * kv_out];
            let k_pos = k_base + local_t;
            let k_page_ptr = k_ptrs[(k_pos >> QSA_KV_PAGE_SHIFT) - k_first_p].0;
            let k_in_p = k_pos & QSA_KV_PAGE_MASK;
            for kh in 0..n_kv {
                let k_dst_f32 = &mut k_tmp[..hd];
                rmsnorm_one_centered(
                    &k_t[kh * hd..(kh + 1) * hd],
                    &qsa.k_norm,
                    None,
                    eps,
                    k_dst_f32,
                );
                apply_partial_rope_in_place(k_dst_f32, cos, sin);
                let k_off = (kh * QSA_KV_PAGE_TOKENS + k_in_p) * hd;
                // SAFETY: `(k_pos, kh)` is strictly disjoint across all `t` and all slots.
                let k_dst = unsafe { std::slice::from_raw_parts_mut(k_page_ptr.add(k_off), hd) };
                f32_slice_to_f16(k_dst_f32, k_dst);
            }
            let v_t = &v_ro[t * kv_out..(t + 1) * kv_out];
            let v_pos = v_base + local_t;
            let v_page_ptr = v_ptrs[(v_pos >> QSA_KV_PAGE_SHIFT) - v_first_p].0;
            let v_in_p = v_pos & QSA_KV_PAGE_MASK;
            for kh in 0..n_kv {
                let v_off = (kh * QSA_KV_PAGE_TOKENS + v_in_p) * hd;
                // SAFETY: `(v_pos, kh)` is strictly disjoint across all `t` and all slots.
                let v_dst = unsafe { std::slice::from_raw_parts_mut(v_page_ptr.add(v_off), hd) };
                f32_slice_to_f16(&v_t[kh * hd..(kh + 1) * hd], v_dst);
            }

            let iqk_t = &iqk_ro[t * i_qk_out..(t + 1) * i_qk_out];
            let iq_t =
                unsafe { std::slice::from_raw_parts_mut({ iq_ptr }.0.add(t * iq_dim), iq_dim) };
            for iq_h in 0..i_nq {
                let iq_dst = &mut iq_t[iq_h * i_hd..(iq_h + 1) * i_hd];
                rmsnorm_one_centered(
                    &iqk_t[iq_h * i_hd..(iq_h + 1) * i_hd],
                    &qsa.index_q_norm,
                    None,
                    eps,
                    iq_dst,
                );
                apply_partial_rope_in_place(iq_dst, cos, sin);
            }
        };
        if t_total >= 4 {
            pool::parallel_for_dynamic(t_total, prep_tok);
        } else {
            for t in 0..t_total {
                prep_tok(t);
            }
        }
    }

    // Phase A.2: Fold per-slot `tail_k -> compressed_k` (1 mean+norm+RoPE per `compress_ratio` tokens).
    {
        let update_comp = |(slot, &(start, end)): (&mut SpecSlotForwardItem<'_>, &(usize, usize))| {
            let base_pos = slot.cache.pos;
            let mut qs_ik_slot: Option<&mut [f32]> = slot
                .spec_stash
                .as_deref_mut()
                .map(|st| st.qsa_layers[layer_idx].as_mut().unwrap().ik.as_mut_slice());
            let s = &mut slot.cache.scratch;
            let AttnState::Full {
                compressed_k,
                tail_k,
                tail_len,
                tail_start_pos,
                ..
            } = &mut slot.cache.attn_states[layer_idx]
            else {
                unreachable!("layer type mismatch between model and cache");
            };
            let inv_r = 1.0 / (compress_ratio as f32);
            for (local_t, t) in (start..end).enumerate() {
                let pos = base_pos + local_t;
                let ik = &iqk_ro[t * i_qk_out + iq_dim..t * i_qk_out + iq_dim + i_hd];
                if let Some(ik_dst) = qs_ik_slot.as_deref_mut() {
                    ik_dst[local_t * i_hd..(local_t + 1) * i_hd].copy_from_slice(ik);
                }
                if *tail_len == 0 {
                    *tail_start_pos = pos;
                }
                tail_k[*tail_len * i_hd..(*tail_len + 1) * i_hd].copy_from_slice(ik);
                *tail_len += 1;
                if *tail_len == compress_ratio {
                    s.qsa_k_mean_buf.fill(0.0);
                    for r in 0..compress_ratio {
                        let src = &tail_k[r * i_hd..(r + 1) * i_hd];
                        for d in 0..i_hd {
                            s.qsa_k_mean_buf[d] += src[d];
                        }
                    }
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
                        *tail_start_pos,
                        rope_inv_freq,
                        &mut s.cos_g_buf,
                        &mut s.sin_g_buf,
                    );
                    apply_partial_rope_in_place(&mut s.qsa_k_comp_buf, &s.cos_g_buf, &s.sin_g_buf);
                    compressed_k.extend_from_slice(&s.qsa_k_comp_buf);
                    *tail_len = 0;
                }
            }
        };
        if slots.len() >= 4 && t_total >= 256 {
            let mut pairs: Vec<Option<(&mut SpecSlotForwardItem<'_>, &(usize, usize))>> =
                slots.iter_mut().zip(ranges.iter()).map(Some).collect();
            pool::par_chunks_mut(&mut pairs, 1, |_, item| {
                update_comp(item[0].take().unwrap());
            });
        } else {
            for pair in slots.iter_mut().zip(ranges.iter()) {
                update_comp(pair);
            }
        }
    }

    // Phase A.3: Parallel batched indexer scoring (`m_q <= 8` queries sharing one FP32 `compressed_k`
    // pass) + `select_nth_unstable_by` + ascending block sort.
    let comp_k_refs: Vec<&[f32]> = slots
        .iter()
        .map(|slot| match &slot.cache.attn_states[layer_idx] {
            AttnState::Full { compressed_k, .. } => compressed_k.as_slice(),
            _ => unreachable!("layer type mismatch between model and cache"),
        })
        .collect();
    {
        const M_IDX: usize = 8;
        let iq_ro = &b.qsa_iq_all[..t_total * iq_dim];
        let mut dense_total_elems = 0usize;
        // (si, t0, t1, base_pos_t0)
        let mut sparse_chunks: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (si, &(start, end)) in ranges.iter().enumerate() {
            let base_pos = slot_base_pos[si];
            let mut t = start;
            while t < end {
                let pos = base_pos + (t - start);
                let kv_len = pos + 1;
                let cg = kv_len / compress_ratio;
                if cg <= group_budget {
                    b.qsa_sel_dense[t] = true;
                    dense_total_elems += kv_len;
                    t += 1;
                } else {
                    let t0 = t;
                    let mut t1 = t0;
                    while t1 < end && (t1 - t0) < M_IDX {
                        let p = base_pos + (t1 - start);
                        if (p + 1) / compress_ratio <= group_budget {
                            break;
                        }
                        b.qsa_sel_dense[t1] = false;
                        t1 += 1;
                    }
                    sparse_chunks.push((si, t0, t1, base_pos + (t0 - start)));
                    t = t1;
                }
            }
        }

        if dense_total_elems > 0 {
            let tok_meta_ro = b.qsa_tok_meta.as_slice();
            let base_pos_ro = slot_base_pos.as_slice();
            let sel_dense_ro = &b.qsa_sel_dense[..t_total];
            if dense_total_elems >= 32_768 {
                pool::par_chunks_mut(&mut b.qsa_sel_all[..t_total], 1, |t, sel_one| {
                    if sel_dense_ro[t] {
                        let (si, local_t) = tok_meta_ro[t];
                        let kv_len = base_pos_ro[si] + local_t + 1;
                        sel_one[0].clear();
                        sel_one[0].extend(0..kv_len);
                    }
                });
            } else {
                for (t, sel) in b.qsa_sel_all[..t_total].iter_mut().enumerate() {
                    if sel_dense_ro[t] {
                        let (si, local_t) = tok_meta_ro[t];
                        let kv_len = base_pos_ro[si] + local_t + 1;
                        sel.clear();
                        sel.extend(0..kv_len);
                    }
                }
            }
        }

        if !sparse_chunks.is_empty() {
            let max_cg = sparse_chunks
                .iter()
                .map(|&(_, t0, t1, bp0)| (bp0 + (t1 - t0)) / compress_ratio)
                .max()
                .unwrap_or(0);
            let use_split_g = sparse_chunks.len() * 2 < n_threads && max_cg >= 2048;

            if !use_split_g {
                // Split `b.qsa_sel_all` into strictly disjoint `&mut [Vec<usize>]` per sparse chunk.
                type SparseChunkJob<'a> = (usize, usize, usize, usize, &'a mut [Vec<usize>]);
                let mut sel_rest = &mut b.qsa_sel_all[..t_total];
                let mut cursor = 0usize;
                let mut jobs: Vec<Option<SparseChunkJob<'_>>> =
                    Vec::with_capacity(sparse_chunks.len());
                for &(si, t0, t1, bp0) in &sparse_chunks {
                    let (_, after_skip) = sel_rest.split_at_mut(t0 - cursor);
                    let (chunk_sel, rem) = after_skip.split_at_mut(t1 - t0);
                    sel_rest = rem;
                    cursor = t1;
                    jobs.push(Some((si, t0, t1, bp0, chunk_sel)));
                }
                let run_chunk = |(si, t0, t1, bp0, sel_slice): (
                    usize,
                    usize,
                    usize,
                    usize,
                    &mut [Vec<usize>],
                )| {
                    let m_q = t1 - t0;
                    let comp_k = comp_k_refs[si];
                    let cg_min = (bp0 + 1) / compress_ratio;
                    let cg_max = (bp0 + m_q) / compress_ratio;
                    QSA_IDX_SCORES_TLS.with(|cell| {
                        let mut scores = cell.borrow_mut();
                        scores.resize(m_q * cg_max, (0.0, 0));
                        if i_nq == 4 {
                            indexer_score_4q_batch(
                                &iq_ro[t0 * iq_dim..],
                                iq_dim,
                                m_q,
                                comp_k,
                                i_hd,
                                0,
                                cg_min,
                                inv_sqrt_ihd,
                                &mut scores,
                                cg_max,
                            );
                            for g in cg_min..cg_max {
                                let gk = &comp_k[g * i_hd..(g + 1) * i_hd];
                                for m in 0..m_q {
                                    let cg_m = (bp0 + m + 1) / compress_ratio;
                                    if g < cg_m {
                                        let q_m = &iq_ro[(t0 + m) * iq_dim..(t0 + m + 1) * iq_dim];
                                        scores[m * cg_max + g] =
                                            (indexer_score_4q(q_m, i_hd, gk) * inv_sqrt_ihd, g);
                                    }
                                }
                            }
                        } else {
                            for m in 0..m_q {
                                let cg_m = (bp0 + m + 1) / compress_ratio;
                                let q_m = &iq_ro[(t0 + m) * iq_dim..(t0 + m + 1) * iq_dim];
                                for g in 0..cg_m {
                                    let gk = &comp_k[g * i_hd..(g + 1) * i_hd];
                                    let mut acc = 0.0_f32;
                                    for iq_h in 0..i_nq {
                                        let iq_vec = &q_m[iq_h * i_hd..(iq_h + 1) * i_hd];
                                        let dot: f32 =
                                            iq_vec.iter().zip(gk).map(|(&qv, &kv)| qv * kv).sum();
                                        acc += dot.max(0.0);
                                    }
                                    scores[m * cg_max + g] = (acc * inv_sqrt_ihd, g);
                                }
                            }
                        }
                        for (m, sel) in sel_slice.iter_mut().enumerate() {
                            let kv_len_m = bp0 + m + 1;
                            let cg_m = kv_len_m / compress_ratio;
                            select_top_qsa_groups(
                                &mut scores[m * cg_max..m * cg_max + cg_m],
                                group_budget,
                                cg_m,
                                compress_ratio,
                                kv_len_m,
                                sel,
                            );
                        }
                    });
                };
                if jobs.len() >= 2 {
                    pool::par_chunks_mut(&mut jobs, 1, |_, item| {
                        run_chunk(item[0].take().unwrap());
                    });
                } else {
                    for job in jobs {
                        run_chunk(job.unwrap());
                    }
                }
            } else {
                // Few sparse chunks with large `complete_groups`: split `0..cg_min` across threads
                // while still batching `m_q` queries per `compressed_k` load via raw pointers (no
                // overlapping `&mut` slices across `g_splits`).
                let mut chunk_offs: Vec<(usize, usize, usize)> =
                    Vec::with_capacity(sparse_chunks.len());
                let mut total_score_elems = 0usize;
                for &(_, t0, t1, bp0) in &sparse_chunks {
                    let m_q = t1 - t0;
                    let cg_min = (bp0 + 1) / compress_ratio;
                    let cg_max = (bp0 + m_q) / compress_ratio;
                    chunk_offs.push((total_score_elems, cg_min, cg_max));
                    total_score_elems += m_q * cg_max;
                }
                b.qsa_idx_scores_shared.resize(total_score_elems, (0.0, 0));

                let n_sc = sparse_chunks.len();
                let mut g_tasks: Vec<(usize, usize, usize, bool)> = Vec::new();
                for (ci, &(_, _, _, _)) in sparse_chunks.iter().enumerate() {
                    let (_, cg_min, _) = chunk_offs[ci];
                    let g_splits = (n_threads / n_sc).clamp(1, (cg_min / 256).max(1));
                    for sp in 0..g_splits {
                        let g0 = sp * cg_min / g_splits;
                        let g1 = (sp + 1) * cg_min / g_splits;
                        g_tasks.push((ci, g0, g1, sp + 1 == g_splits));
                    }
                }
                let sc_ptr = SendScorePairMutPtr(b.qsa_idx_scores_shared.as_mut_ptr());
                let chunks_ro = sparse_chunks.as_slice();
                let offs_ro = chunk_offs.as_slice();
                let tasks_ro = g_tasks.as_slice();
                pool::parallel_for_dynamic(tasks_ro.len(), |ti| {
                    let (ci, g0, g1, is_last) = tasks_ro[ti];
                    let (si, t0, t1, bp0) = chunks_ro[ci];
                    let (off, cg_min, cg_max) = offs_ro[ci];
                    let m_q = t1 - t0;
                    let comp_k = comp_k_refs[si];
                    let n_g = g1 - g0;
                    if n_g > 0 {
                        if i_nq == 4 {
                            // SAFETY: `(ci, g0..g1)` writes strictly disjoint columns `[g0..g1)` of
                            // each row `m in 0..m_q` within `off..off + m_q * cg_max`.
                            unsafe {
                                indexer_score_4q_batch_ptr(
                                    &iq_ro[t0 * iq_dim..],
                                    iq_dim,
                                    m_q,
                                    comp_k,
                                    i_hd,
                                    g0,
                                    n_g,
                                    inv_sqrt_ihd,
                                    { sc_ptr }.0.add(off + g0),
                                    cg_max,
                                );
                            }
                        } else {
                            for m in 0..m_q {
                                let q_m = &iq_ro[(t0 + m) * iq_dim..(t0 + m + 1) * iq_dim];
                                for g_rel in 0..n_g {
                                    let g = g0 + g_rel;
                                    let gk = &comp_k[g * i_hd..(g + 1) * i_hd];
                                    let mut acc = 0.0_f32;
                                    for iq_h in 0..i_nq {
                                        let iq_vec = &q_m[iq_h * i_hd..(iq_h + 1) * i_hd];
                                        let dot: f32 =
                                            iq_vec.iter().zip(gk).map(|(&qv, &kv)| qv * kv).sum();
                                        acc += dot.max(0.0);
                                    }
                                    // SAFETY: `(ci, m, g)` is exclusively owned by this `(ci, g0..g1)` task.
                                    unsafe {
                                        *{ sc_ptr }.0.add(off + m * cg_max + g) =
                                            (acc * inv_sqrt_ihd, g);
                                    }
                                }
                            }
                        }
                    }
                    if is_last && cg_min < cg_max {
                        for g in cg_min..cg_max {
                            let gk = &comp_k[g * i_hd..(g + 1) * i_hd];
                            for m in 0..m_q {
                                let cg_m = (bp0 + m + 1) / compress_ratio;
                                if g < cg_m {
                                    let q_m = &iq_ro[(t0 + m) * iq_dim..(t0 + m + 1) * iq_dim];
                                    let s_val = if i_nq == 4 {
                                        indexer_score_4q(q_m, i_hd, gk) * inv_sqrt_ihd
                                    } else {
                                        let mut acc = 0.0_f32;
                                        for iq_h in 0..i_nq {
                                            let iq_vec = &q_m[iq_h * i_hd..(iq_h + 1) * i_hd];
                                            let dot: f32 = iq_vec
                                                .iter()
                                                .zip(gk)
                                                .map(|(&qv, &kv)| qv * kv)
                                                .sum();
                                            acc += dot.max(0.0);
                                        }
                                        acc * inv_sqrt_ihd
                                    };
                                    // SAFETY: `g in cg_min..cg_max` is exclusively written by `is_last`.
                                    unsafe { *{ sc_ptr }.0.add(off + m * cg_max + g) = (s_val, g) };
                                }
                            }
                        }
                    }
                });

                // Select top-`group_budget` per sparse token.
                type SelTopJob<'a> = (usize, usize, &'a mut [(f32, usize)], &'a mut Vec<usize>);
                let mut sel_rest = &mut b.qsa_sel_all[..t_total];
                let mut cursor = 0usize;
                let mut scores_rest = &mut b.qsa_idx_scores_shared[..total_score_elems];
                let mut sel_jobs: Vec<Option<SelTopJob<'_>>> = Vec::new();
                for (ci, &(_, t0, t1, bp0)) in sparse_chunks.iter().enumerate() {
                    let m_q = t1 - t0;
                    let (_, _, cg_max) = chunk_offs[ci];
                    let (_, after_skip) = sel_rest.split_at_mut(t0 - cursor);
                    let (chunk_sel, rem_sel) = after_skip.split_at_mut(m_q);
                    sel_rest = rem_sel;
                    cursor = t1;
                    let (chunk_scores, rem_scores) = scores_rest.split_at_mut(m_q * cg_max);
                    scores_rest = rem_scores;
                    let mut row_scores_rest = chunk_scores;
                    for (m, sel_m) in chunk_sel.iter_mut().enumerate() {
                        let (row_s, next_s) = row_scores_rest.split_at_mut(cg_max);
                        row_scores_rest = next_s;
                        let kv_len_m = bp0 + m + 1;
                        let cg_m = kv_len_m / compress_ratio;
                        sel_jobs.push(Some((kv_len_m, cg_m, &mut row_s[..cg_m], sel_m)));
                    }
                }
                if sel_jobs.len() >= 4 {
                    pool::par_chunks_mut(&mut sel_jobs, 1, |_, item| {
                        let (kv_len_m, cg_m, row_s, sel_m) = item[0].take().unwrap();
                        select_top_qsa_groups(
                            row_s,
                            group_budget,
                            cg_m,
                            compress_ratio,
                            kv_len_m,
                            sel_m,
                        );
                    });
                } else {
                    for job in sel_jobs {
                        let (kv_len_m, cg_m, row_s, sel_m) = job.unwrap();
                        select_top_qsa_groups(
                            row_s,
                            group_budget,
                            cg_m,
                            compress_ratio,
                            kv_len_m,
                            sel_m,
                        );
                    }
                }
            }
        }
    }
    }

    // Phase B: Unified GQA-8 Split-KV FlashDecoding + Dense/Sparse Union-KV Multi-Query Batching.
    let kv_refs: Vec<(&PagedKvCache, &PagedKvCache)> = slots
        .iter()
        .map(|slot| match &slot.cache.attn_states[layer_idx] {
            AttnState::Full {
                k_cache, v_cache, ..
            } => (k_cache, v_cache),
            _ => unreachable!("layer type mismatch between model and cache"),
        })
        .collect();
    let q_ro = &b.qsa_q_all[..t_total * o_in];
    let gate_ro = &b.qsa_gate_all[..t_total * o_in];
    let sel_ro = &b.qsa_sel_all[..t_total];
    let sel_dense_ro = &b.qsa_sel_dense[..t_total];
    let attn_out_all = &mut b.qsa_attn_out_all[..t_total * o_in];

    let max_sel_len = sel_ro.iter().map(Vec::len).max().unwrap_or(0);
    if kv_groups == 8 && (t_total * n_kv >= n_threads || max_sel_len >= QSA_SPLIT_KV_MIN_LEN) {
        const M_MAX: usize = 8;

        // 1. Group tokens per slot into chunks of at most `M_MAX = 8`.
        // (si, t0, t1, all_dense, union_idx_opt)
        let mut qchunks: Vec<(usize, usize, usize, bool, Option<usize>)> = Vec::new();
        let mut union_specs: Vec<(usize, usize)> = Vec::new();
        for (si, &(s, e)) in ranges.iter().enumerate() {
            let mut t0 = s;
            while t0 < e {
                let t1 = (t0 + M_MAX).min(e);
                let all_dense = sel_dense_ro[t0..t1].iter().all(|&d| d);
                let union_idx = if !all_dense && (t1 - t0) >= 2 {
                    let ui = union_specs.len();
                    union_specs.push((t0, t1));
                    Some(ui)
                } else {
                    None
                };
                qchunks.push((si, t0, t1, all_dense, union_idx));
                t0 = t1;
            }
        }

        // 2. Build sorted Union-KV `(union_pos, union_masks)` once per sparse multi-query chunk.
        let n_unions = union_specs.len();
        if n_unions > 0 {
            if b.qsa_union_pos.len() < n_unions {
                b.qsa_union_pos.resize_with(n_unions, Vec::new);
                b.qsa_union_masks.resize_with(n_unions, Vec::new);
            }
            if n_unions >= 4 {
                let mut pairs: Vec<Option<(&mut Vec<usize>, &mut Vec<u8>)>> = b.qsa_union_pos
                    [..n_unions]
                    .iter_mut()
                    .zip(b.qsa_union_masks[..n_unions].iter_mut())
                    .map(Some)
                    .collect();
                let specs_ro = union_specs.as_slice();
                pool::par_chunks_mut(&mut pairs, 1, |ui, item| {
                    let (upos, umasks) = item[0].take().unwrap();
                    let (t0, t1) = specs_ro[ui];
                    build_sorted_union_kv(&sel_ro[t0..t1], upos, umasks);
                });
            } else {
                for (ui, &(t0, t1)) in union_specs.iter().enumerate() {
                    build_sorted_union_kv(
                        &sel_ro[t0..t1],
                        &mut b.qsa_union_pos[ui],
                        &mut b.qsa_union_masks[ui],
                    );
                }
            }
        }

        // 3. Plan `(chunk, kvh)` head-jobs and Split-KV partitions when `n_head_jobs < n_threads`.
        let n_head_jobs = qchunks.len() * n_kv;
        // HeadJob: (ci, kvh, n_splits, part_ml_base, part_acc_base)
        let mut head_jobs: Vec<(usize, usize, usize, usize, usize)> =
            Vec::with_capacity(n_head_jobs);
        // Task: (hj_idx, sp, work)
        let mut tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(n_head_jobs);
        let mut total_split_ml = 0usize;
        let mut total_split_acc = 0usize;
        let mut total_merge_heads = 0usize;

        for (ci, &(_, t0, t1, all_dense, union_idx)) in qchunks.iter().enumerate() {
            let m_q = t1 - t0;
            let kv_len_job = if all_dense {
                sel_ro[t1 - 1].len()
            } else if let Some(ui) = union_idx {
                b.qsa_union_pos[ui].len()
            } else {
                sel_ro[t0].len()
            };
            let n_splits = if n_head_jobs < n_threads && kv_len_job >= QSA_SPLIT_KV_MIN_LEN {
                n_threads
                    .div_ceil(n_head_jobs)
                    .min(kv_len_job / QSA_SPLIT_KV_CHUNK)
                    .clamp(1, QSA_SPLIT_KV_MAX_SPLITS)
            } else {
                1
            };
            for kvh in 0..n_kv {
                let hj_idx = head_jobs.len();
                let (ml_base, acc_base) = if n_splits > 1 {
                    let mb = total_split_ml;
                    let ab = total_split_acc;
                    total_split_ml += m_q * 8 * n_splits;
                    total_split_acc += n_splits * m_q * 8 * hd;
                    total_merge_heads += m_q * 8;
                    (mb, ab)
                } else {
                    (0, 0)
                };
                head_jobs.push((ci, kvh, n_splits, ml_base, acc_base));
                let per_sp_work = kv_len_job.div_ceil(n_splits) * m_q;
                for sp in 0..n_splits {
                    tasks.push((hj_idx, sp, per_sp_work));
                }
            }
        }
        tasks.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));

        if total_split_ml > 0 {
            b.qsa_split_m.resize(total_split_ml, f32::NEG_INFINITY);
            b.qsa_split_l.resize(total_split_ml, 0.0);
            b.qsa_split_acc.resize(total_split_acc, 0.0);
        }

        let out_ptr = SendMutPtr(attn_out_all.as_mut_ptr());
        let split_m_ptr = SendMutPtr(b.qsa_split_m.as_mut_ptr());
        let split_l_ptr = SendMutPtr(b.qsa_split_l.as_mut_ptr());
        let split_acc_ptr = SendMutPtr(b.qsa_split_acc.as_mut_ptr());
        let qchunks_ro = qchunks.as_slice();
        let head_jobs_ro = head_jobs.as_slice();
        let tasks_ro = tasks.as_slice();
        let union_pos_ro = &b.qsa_union_pos[..n_unions];
        let union_masks_ro = &b.qsa_union_masks[..n_unions];

        // 4. Execute all attention (and Split-KV partial) tasks in ONE parallel dispatch.
        pool::parallel_for_dynamic(tasks_ro.len(), |ti| {
            let (hj_idx, sp, _) = tasks_ro[ti];
            let (ci, kvh, n_splits, ml_base, acc_base) = head_jobs_ro[hj_idx];
            let (si, t0, t1, all_dense, union_idx) = qchunks_ro[ci];
            let (k_cache, v_cache) = kv_refs[si];
            let m_q = t1 - t0;
            let q_start = t0 * o_in + kvh * 8 * hd;
            let q_slice = &q_ro[q_start..];

            let (full_sel, full_masks): (&[usize], Option<&[u8]>) = if all_dense {
                (&sel_ro[t1 - 1], None)
            } else if let Some(ui) = union_idx {
                (&union_pos_ro[ui], Some(&union_masks_ro[ui]))
            } else {
                (&sel_ro[t0], None)
            };
            let full_len = full_sel.len();
            let c0 = sp * full_len / n_splits;
            let c1 = (sp + 1) * full_len / n_splits;
            let sel_chunk = &full_sel[c0..c1];
            let masks_chunk = full_masks.map(|ms| &ms[c0..c1]);
            let cl = sel_chunk.len();

            QSA_SCORES_TLS.with(|cell| {
                let mut scores_buf = cell.borrow_mut();
                scores_buf.resize(m_q * 8 * cl, 0.0);
                qsa_dot_8q_part(
                    q_slice,
                    o_in,
                    m_q,
                    hd,
                    k_cache,
                    kvh,
                    sel_chunk,
                    masks_chunk,
                    scale,
                    &mut scores_buf,
                    cl,
                );

                if n_splits == 1 {
                    if let Some(ms) = masks_chunk {
                        for m in 0..m_q {
                            let bit = 1u8 << m;
                            for g in 0..8 {
                                softmax_masked_in_place(
                                    &mut scores_buf[(m * 8 + g) * cl..(m * 8 + g + 1) * cl],
                                    ms,
                                    bit,
                                );
                            }
                        }
                    } else if all_dense {
                        for m in 0..m_q {
                            let valid = sel_ro[t0 + m].len();
                            for g in 0..8 {
                                let row = &mut scores_buf[(m * 8 + g) * cl..(m * 8 + g + 1) * cl];
                                softmax_in_place(&mut row[..valid]);
                                row[valid..].fill(0.0);
                            }
                        }
                    } else {
                        for g in 0..8 {
                            softmax_in_place(&mut scores_buf[g * cl..(g + 1) * cl]);
                        }
                    }

                    // SAFETY: Every unsplit head-job owns strictly disjoint `(t0 + m, kvh)`
                    // `8 * hd` ranges; pass raw `*mut f32` (never a strided `&mut [f32]` spanning
                    // other `kvh` heads) and form disjoint per-head slices for `mul_sigmoid_in_place`.
                    unsafe {
                        qsa_v_accum_8q_part_ptr(
                            { out_ptr }.0.add(q_start),
                            o_in,
                            m_q,
                            hd,
                            &scores_buf,
                            cl,
                            v_cache,
                            kvh,
                            sel_chunk,
                        );
                    }
                    for m in 0..m_q {
                        let t = t0 + m;
                        let g_base = t * o_in + kvh * 8 * hd;
                        for g in 0..8 {
                            // SAFETY: Disjoint `(t, kvh, g)` head slice of length `hd`.
                            let out_h = unsafe {
                                std::slice::from_raw_parts_mut({ out_ptr }.0.add(g_base + g * hd), hd)
                            };
                            mul_sigmoid_in_place(
                                out_h,
                                &gate_ro[g_base + g * hd..g_base + (g + 1) * hd],
                            );
                        }
                    }
                } else {
                    for m in 0..m_q {
                        for g in 0..8 {
                            let row = &mut scores_buf[(m * 8 + g) * cl..(m * 8 + g + 1) * cl];
                            let (mv, lv) = if let Some(ms) = masks_chunk {
                                softmax_unnorm_masked_in_place(row, ms, 1u8 << m)
                            } else if all_dense {
                                let valid = sel_ro[t0 + m].len().saturating_sub(c0).min(cl);
                                if valid == 0 {
                                    row.fill(0.0);
                                    (f32::NEG_INFINITY, 0.0)
                                } else {
                                    let res = softmax_unnorm_in_place(&mut row[..valid]);
                                    row[valid..].fill(0.0);
                                    res
                                }
                            } else {
                                softmax_unnorm_in_place(row)
                            };
                            let ml_idx = ml_base + (m * 8 + g) * n_splits + sp;
                            // SAFETY: `(hj_idx, sp)` owns a strictly disjoint partial slot.
                            unsafe {
                                *{ split_m_ptr }.0.add(ml_idx) = mv;
                                *{ split_l_ptr }.0.add(ml_idx) = lv;
                            }
                        }
                    }
                    // SAFETY: `(hj_idx, sp)` owns strictly disjoint `m_q * 8 * hd` accumulator floats.
                    let acc_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            { split_acc_ptr }.0.add(acc_base + sp * m_q * 8 * hd),
                            m_q * 8 * hd,
                        )
                    };
                    qsa_v_accum_8q_part(
                        acc_slice,
                        8 * hd,
                        m_q,
                        hd,
                        &scores_buf,
                        cl,
                        v_cache,
                        kvh,
                        sel_chunk,
                    );
                }
            });
        });

        // 5. Merge Split-KV partials via online softmax reduction + sigmoid output gate.
        if total_merge_heads > 0 {
            let split_m_ro = &b.qsa_split_m[..total_split_ml];
            let split_l_ro = &b.qsa_split_l[..total_split_ml];
            let split_acc_ro = &b.qsa_split_acc[..total_split_acc];
            let merge_hj = |hj_idx: usize| {
                let (ci, kvh, n_splits, ml_base, acc_base) = head_jobs_ro[hj_idx];
                if n_splits <= 1 {
                    return;
                }
                let (_, t0, t1, _, _) = qchunks_ro[ci];
                let m_q = t1 - t0;
                let part_acc_stride = m_q * 8 * hd;
                for m in 0..m_q {
                    let t = t0 + m;
                    let base = t * o_in + kvh * 8 * hd;
                    for g in 0..8 {
                        let hg = m * 8 + g;
                        let ml_off = ml_base + hg * n_splits;
                        // SAFETY: Each `(t, kvh, g)` is owned by strictly one head-job `hj_idx`.
                        let out_h = unsafe {
                            std::slice::from_raw_parts_mut({ out_ptr }.0.add(base + g * hd), hd)
                        };
                        qsa_merge_split_kv_head(
                            &split_m_ro[ml_off..ml_off + n_splits],
                            &split_l_ro[ml_off..ml_off + n_splits],
                            &split_acc_ro[acc_base + hg * hd..],
                            part_acc_stride,
                            out_h,
                        );
                        mul_sigmoid_in_place(out_h, &gate_ro[base + g * hd..base + (g + 1) * hd]);
                    }
                }
            };
            if total_merge_heads >= 32 && head_jobs_ro.len() >= 2 {
                pool::parallel_for_dynamic(head_jobs_ro.len(), merge_hj);
            } else {
                for hj_idx in 0..head_jobs_ro.len() {
                    merge_hj(hj_idx);
                }
            }
        }
    } else if t_total * n_kv >= n_threads {
        pool::par_chunks_mut(attn_out_all, kv_groups * hd, |tk, out_group| {
            QSA_SCORES_TLS.with(|cell| {
                let mut scores_buf = cell.borrow_mut();
                let t = tk / n_kv;
                let kvh = tk % n_kv;
                let slot_idx = ranges.iter().position(|&(s, e)| t >= s && t < e).unwrap();
                let (k_cache, v_cache) = kv_refs[slot_idx];
                let sel = &sel_ro[t];
                let sl = sel.len();
                scores_buf.resize(kv_groups * sl, 0.0);
                let q_base = t * o_in + kvh * kv_groups * hd;
                if kv_groups == 8 {
                    let q_grp = &q_ro[q_base..q_base + 8 * hd];
                    let mut dots = [0.0_f32; 8];
                    for (idx, &kt) in sel.iter().enumerate() {
                        let k_vec = k_cache.row_slice(kt, kvh);
                        dot_f16_f32_8q(q_grp, hd, k_vec, &mut dots);
                        for g in 0..8 {
                            scores_buf[g * sl + idx] = dots[g] * scale;
                        }
                    }
                    for g in 0..8 {
                        softmax_in_place(&mut scores_buf[g * sl..(g + 1) * sl]);
                    }
                    out_group.fill(0.0);
                    let mut ws = [0.0_f32; 8];
                    for (idx, &kt) in sel.iter().enumerate() {
                        let v_vec = v_cache.row_slice(kt, kvh);
                        for g in 0..8 {
                            ws[g] = scores_buf[g * sl + idx];
                        }
                        axpy_f16_f32_8q(out_group, hd, &ws, v_vec);
                    }
                } else {
                    for (idx, &kt) in sel.iter().enumerate() {
                        let k_vec = k_cache.row_slice(kt, kvh);
                        for g in 0..kv_groups {
                            let q_vec = &q_ro[q_base + g * hd..q_base + (g + 1) * hd];
                            scores_buf[g * sl + idx] = dot_f16_f32(q_vec, k_vec) * scale;
                        }
                    }
                    for g in 0..kv_groups {
                        softmax_in_place(&mut scores_buf[g * sl..(g + 1) * sl]);
                    }
                    out_group.fill(0.0);
                    for (idx, &kt) in sel.iter().enumerate() {
                        let v_vec = v_cache.row_slice(kt, kvh);
                        for g in 0..kv_groups {
                            axpy_f16_f32(
                                &mut out_group[g * hd..(g + 1) * hd],
                                scores_buf[g * sl + idx],
                                v_vec,
                            );
                        }
                    }
                }
                for g in 0..kv_groups {
                    let g_vec = &gate_ro[q_base + g * hd..q_base + (g + 1) * hd];
                    let out_h = &mut out_group[g * hd..(g + 1) * hd];
                    mul_sigmoid_in_place(out_h, g_vec);
                }
            });
        });
    } else {
        pool::par_chunks_mut(attn_out_all, hd, |tq, out_h| {
            QSA_SCORES_TLS.with(|cell| {
                let mut scores_buf = cell.borrow_mut();
                let t = tq / n_q;
                let qh = tq % n_q;
                let kvh = qh / kv_groups;
                let slot_idx = ranges.iter().position(|&(s, e)| t >= s && t < e).unwrap();
                let (k_cache, v_cache) = kv_refs[slot_idx];
                let sel = &sel_ro[t];
                let q_vec = &q_ro[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
                let g_vec = &gate_ro[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
                scores_buf.resize(sel.len(), 0.0);
                for (idx, &kt) in sel.iter().enumerate() {
                    let k_vec = k_cache.row_slice(kt, kvh);
                    scores_buf[idx] = dot_f16_f32(q_vec, k_vec) * scale;
                }
                softmax_in_place(&mut scores_buf);
                out_h.fill(0.0);
                for (&w, &kt) in scores_buf.iter().zip(sel.iter()) {
                    let v_vec = v_cache.row_slice(kt, kvh);
                    axpy_f16_f32(out_h, w, v_vec);
                }
                mul_sigmoid_in_place(out_h, g_vec);
            });
        });
    }

    let out_in = if qsa.o_proj.is_fwht() {
        let rot = &mut b.qsa_out_rot_all[..t_total * o_in];
        fwht_f32_batch(attn_out_all, o_in, t_total, rot);
        &*rot
    } else {
        &*attn_out_all
    };
    qsa.o_proj
        .matmat(out_in, t_total, &mut b.sub_out_all[..t_total * h]);
}

pub(crate) struct BatchScratch {
    pub(crate) max_t: usize,
    pub(crate) h_buf: Vec<f32>,
    pub(crate) hc_norm_all: Vec<f32>,
    hc_norm_rot_all: Vec<f32>,
    hc_down_all: Vec<f32>,
    hc_down_rot_all: Vec<f32>,
    hc_inject_all: Vec<f32>,
    pub(crate) mixed_all: Vec<f32>,
    pub(crate) mixed_rot_all: Vec<f32>,
    pub(crate) sub_out_all: Vec<f32>,
    pub(crate) cos_all: Vec<f32>,
    pub(crate) sin_all: Vec<f32>,
    ple_emb_all: Vec<f32>,
    ple_rows_all: Vec<usize>,
    ple_miss_buf: Vec<usize>,
    ple_prefetched_layer: Option<usize>,
    ple_key_raw_all: Vec<f32>,
    ple_gated_all: Vec<f32>,
    ple_val_all: Vec<f32>,
    gdn_qkv_all: Vec<f32>,
    gdn_z_all: Vec<f32>,
    gdn_b_all: Vec<f32>,
    gdn_a_all: Vec<f32>,
    gdn_heads_out_all: Vec<f32>,
    gdn_out_rot_all: Vec<f32>,
    pub(crate) qsa_qg_all: Vec<f32>,
    qsa_q_all: Vec<f32>,
    qsa_gate_all: Vec<f32>,
    qsa_sel_all: Vec<Vec<usize>>,
    qsa_sel_dense: Vec<bool>,
    pub(crate) qsa_k_all: Vec<f32>,
    pub(crate) qsa_v_all: Vec<f32>,
    pub(crate) qsa_iqk_all: Vec<f32>,
    qsa_iq_all: Vec<f32>,
    qsa_tok_meta: Vec<(usize, usize)>,
    qsa_idx_scores_shared: Vec<(f32, usize)>,
    qsa_union_pos: Vec<Vec<usize>>,
    qsa_union_masks: Vec<Vec<u8>>,
    qsa_split_m: Vec<f32>,
    qsa_split_l: Vec<f32>,
    qsa_split_acc: Vec<f32>,
    pub(crate) qsa_attn_out_all: Vec<f32>,
    pub(crate) qsa_out_rot_all: Vec<f32>,
    moe_router_all: Vec<f32>,
    moe_sh_gate_all: Vec<f32>,
    moe_sh_gate_rot_all: Vec<f32>,
    moe_sh_up_all: Vec<f32>,
    moe_sh_out_all: Vec<f32>,
    moe_buckets: Vec<Vec<(usize, f32)>>,
    moe_topk_buf: Vec<(usize, f32)>,
    moe_active_specs: Vec<(usize, usize, usize)>,
    moe_tok_pairs: Vec<(usize, f32)>,
    moe_tok_counts: Vec<usize>,
    moe_tok_indices: Vec<usize>,
    moe_tok_routing: Vec<MoeRoutingConfig>,
    moe_exp_gu_all: Vec<f32>,
    moe_exp_dn_in_all: Vec<f32>,
    moe_exp_out_all: Vec<f32>,
    moe_x_act: QuantAct16,
}

impl BatchScratch {
    fn new(cfg: &Qwen4Config, max_t: usize, rope_half: usize) -> Self {
        let h = cfg.hidden_size;
        let hc_hidden = cfg.hc_count * h;
        let gdn_key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let gdn_val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let gdn_conv_dim = gdn_key_dim * 2 + gdn_val_dim;
        let o_in = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let i_qk_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let max_pairs = max_t * cfg.num_experts_per_tok;
        let max_exp = cfg.max_experts();
        let ple_ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        Self {
            max_t,
            h_buf: vec![0.0; max_t * hc_hidden],
            hc_norm_all: vec![0.0; max_t * hc_hidden],
            hc_norm_rot_all: vec![0.0; max_t * hc_hidden],
            hc_down_all: vec![0.0; max_t * cfg.hc_lowrank],
            hc_down_rot_all: vec![0.0; max_t * cfg.hc_lowrank],
            hc_inject_all: vec![0.0; max_t * cfg.hc_count],
            mixed_all: vec![0.0; max_t * h],
            mixed_rot_all: vec![0.0; max_t * h],
            sub_out_all: vec![0.0; max_t * h],
            cos_all: vec![0.0; max_t * rope_half],
            sin_all: vec![0.0; max_t * rope_half],
            ple_emb_all: vec![0.0; max_t * cfg.ple_embed_dim],
            ple_rows_all: vec![0; max_t * ple_ngram_heads],
            ple_miss_buf: Vec::with_capacity(max_t * ple_ngram_heads),
            ple_prefetched_layer: None,
            ple_key_raw_all: vec![0.0; max_t * hc_hidden],
            ple_gated_all: vec![0.0; max_t * hc_hidden],
            ple_val_all: vec![0.0; max_t * h],
            gdn_qkv_all: vec![0.0; max_t * gdn_conv_dim],
            gdn_z_all: vec![0.0; max_t * gdn_val_dim],
            gdn_b_all: vec![0.0; max_t * cfg.linear_num_value_heads],
            gdn_a_all: vec![0.0; max_t * cfg.linear_num_value_heads],
            gdn_heads_out_all: vec![0.0; max_t * gdn_val_dim],
            gdn_out_rot_all: vec![0.0; max_t * gdn_val_dim],
            qsa_qg_all: vec![0.0; max_t * o_in * 2],
            qsa_q_all: vec![0.0; max_t * o_in],
            qsa_gate_all: vec![0.0; max_t * o_in],
            qsa_sel_all: (0..max_t).map(|_| Vec::new()).collect(),
            qsa_sel_dense: vec![false; max_t],
            qsa_k_all: vec![0.0; max_t * kv_out],
            qsa_v_all: vec![0.0; max_t * kv_out],
            qsa_iqk_all: vec![0.0; max_t * i_qk_out],
            qsa_iq_all: vec![0.0; max_t * cfg.indexer_n_heads * cfg.indexer_head_dim],
            qsa_tok_meta: Vec::with_capacity(max_t),
            qsa_idx_scores_shared: Vec::new(),
            qsa_union_pos: Vec::new(),
            qsa_union_masks: Vec::new(),
            qsa_split_m: Vec::new(),
            qsa_split_l: Vec::new(),
            qsa_split_acc: Vec::new(),
            qsa_attn_out_all: vec![0.0; max_t * o_in],
            qsa_out_rot_all: vec![0.0; max_t * o_in],
            moe_router_all: vec![0.0; max_t * max_exp],
            moe_sh_gate_all: vec![0.0; max_t * cfg.shared_expert_intermediate_size],
            moe_sh_gate_rot_all: vec![0.0; max_t * cfg.shared_expert_intermediate_size],
            moe_sh_up_all: vec![0.0; max_t * cfg.shared_expert_intermediate_size],
            moe_sh_out_all: vec![0.0; max_t * h],
            moe_buckets: (0..max_exp).map(|_| Vec::new()).collect(),
            moe_topk_buf: Vec::with_capacity(cfg.num_experts_per_tok),
            moe_active_specs: Vec::with_capacity(max_exp),
            moe_tok_pairs: vec![(0, 0.0); max_pairs],
            moe_tok_counts: vec![0; max_t],
            moe_tok_indices: vec![0; max_pairs],
            moe_tok_routing: vec![MoeRoutingConfig::default(); max_t],
            moe_exp_gu_all: vec![0.0; max_pairs * 2 * cfg.moe_intermediate_size],
            moe_exp_dn_in_all: vec![0.0; max_pairs * cfg.moe_intermediate_size],
            moe_exp_out_all: vec![0.0; max_pairs * h],
            moe_x_act: QuantAct16::new(),
        }
    }
}

#[inline]
fn fwht_f32_batch(src: &[f32], cols: usize, batch: usize, dst: &mut [f32]) {
    for t in 0..batch {
        fwht_f32(
            &src[t * cols..(t + 1) * cols],
            &mut dst[t * cols..(t + 1) * cols],
        );
    }
}

pub(crate) fn hc_mix_batch(
    cfg: &Qwen4Config,
    hc: &HyperConnectionWeights,
    t_len: usize,
    b: &mut BatchScratch,
    compute_inject: bool,
    norm_ready: bool,
) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let hc_hidden = hc_count * hidden;
    let lowrank = cfg.hc_lowrank;
    let inv_hc = 1.0 / (hc_count as f32);

    let norm_all = &mut b.hc_norm_all[..t_len * hc_hidden];
    if !norm_ready {
        let h_ro = &b.h_buf[..t_len * hc_hidden];
        if t_len >= 2 {
            // Parallelize across `t_len * hc_count` streams so S=2..15 saturates all cores.
            pool::par_chunks_mut(norm_all, hidden, |sc, out_s| {
                let c = sc % hc_count;
                let h_off = sc * hidden;
                let w_off = c * hidden;
                rmsnorm_one_centered(
                    &h_ro[h_off..h_off + hidden],
                    &hc.hc_norm[w_off..w_off + hidden],
                    None,
                    cfg.rms_norm_eps,
                    out_s,
                );
            });
        } else {
            rmsnorm_one_centered(h_ro, &hc.hc_norm, Some(hidden), cfg.rms_norm_eps, norm_all);
        }
    }
    let down_in = if hc.down.is_fwht() {
        let rot = &mut b.hc_norm_rot_all[..t_len * hc_hidden];
        fwht_f32_batch(norm_all, hc_hidden, t_len, rot);
        &*rot
    } else {
        &*norm_all
    };
    let down_all = &mut b.hc_down_all[..t_len * lowrank];
    let inject_opt = if compute_inject && let Some(inj_w) = &hc.inject {
        Some((
            inj_w.as_slice(),
            &*norm_all,
            hc_count,
            &mut b.hc_inject_all[..t_len * hc_count],
        ))
    } else {
        None
    };
    hc_down_and_inject_par(&hc.down, down_in, t_len, inv_hc, down_all, inject_opt);

    let up_in = if hc.up.is_fwht() {
        let rot = &mut b.hc_down_rot_all[..t_len * lowrank];
        fwht_f32_batch(down_all, lowrank, t_len, rot);
        &*rot
    } else {
        &*down_all
    };
    let mixed_all = &mut b.mixed_all[..t_len * hidden];
    hc_up_fused_mix_par(&hc.up, up_in, norm_all, t_len, hc_count, hidden, mixed_all);
}

fn hc_inject_batch(cfg: &Qwen4Config, t_len: usize, b: &mut BatchScratch) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let hc_hidden = hc_count * hidden;
    let sub_ro = &b.sub_out_all[..t_len * hidden];
    let inj_ro = &b.hc_inject_all[..t_len * hc_count];
    if t_len >= 2 {
        // Parallelize across `t_len * hc_count` streams so S=2..15 saturates all cores.
        pool::par_chunks_mut(&mut b.h_buf[..t_len * hc_hidden], hidden, |sc, h_s| {
            let t = sc / hc_count;
            let c = sc % hc_count;
            let w = inj_ro[t * hc_count + c];
            let sub_t = &sub_ro[t * hidden..(t + 1) * hidden];
            axpy_f32(h_s, w, sub_t);
        });
    } else {
        let h_t = &mut b.h_buf[..hc_hidden];
        for (c, &w) in inj_ro.iter().enumerate().take(hc_count) {
            let off = c * hidden;
            axpy_f32(&mut h_t[off..off + hidden], w, sub_ro);
        }
    }
}

pub(crate) fn hc_inject_and_norm_batch(
    cfg: &Qwen4Config,
    t_len: usize,
    next_hc_norm: &[f32],
    b: &mut BatchScratch,
) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let hc_hidden = hc_count * hidden;
    let sub_ro = &b.sub_out_all[..t_len * hidden];
    let inj_ro = &b.hc_inject_all[..t_len * hc_count];
    let eps = cfg.rms_norm_eps;
    if t_len >= 2 {
        let norm_ptr = SendMutPtr(b.hc_norm_all.as_mut_ptr());
        pool::par_chunks_mut(&mut b.h_buf[..t_len * hc_hidden], hidden, |sc, h_s| {
            let t = sc / hc_count;
            let c = sc % hc_count;
            let w = inj_ro[t * hc_count + c];
            let sub_t = &sub_ro[t * hidden..(t + 1) * hidden];
            let nw = &next_hc_norm[c * hidden..(c + 1) * hidden];
            // SAFETY: Each stream index `sc` owns strictly disjoint `[sc * hidden..(sc + 1) * hidden)`.
            let norm_s = unsafe {
                std::slice::from_raw_parts_mut({ norm_ptr }.0.add(sc * hidden), hidden)
            };
            axpy_and_rmsnorm_one_centered_in_place(h_s, w, sub_t, nw, eps, norm_s);
        });
    } else {
        let h_t = &mut b.h_buf[..hc_hidden];
        let norm_t = &mut b.hc_norm_all[..hc_hidden];
        for (c, &w) in inj_ro.iter().enumerate().take(hc_count) {
            let off = c * hidden;
            axpy_and_rmsnorm_one_centered_in_place(
                &mut h_t[off..off + hidden],
                w,
                sub_ro,
                &next_hc_norm[off..off + hidden],
                eps,
                &mut norm_t[off..off + hidden],
            );
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum BatchMoeRouting {
    Uniform(MoeRoutingConfig),
    ScratchPerToken,
}

/// Token-alpha top-`k` routing (arXiv:2612.13386): selects the top `k_exp` experts descending
/// (breaking ties by lower expert index), computes `denom = sum(top_k_probs[0..k_exp])` over all
/// `k_exp` experts before truncation, selects `r` experts according to `routing`, and when
/// `norm_topk_prob` is true scales only the kept `0..r` weights by `denom.recip()`.
pub(crate) fn route_topk_token_alpha(
    router: &[f32],
    k_exp: usize,
    norm_topk_prob: bool,
    routing: MoeRoutingConfig,
    out: &mut Vec<(usize, f32)>,
) {
    out.clear();
    for (idx, &prob) in router.iter().enumerate() {
        if out.len() < k_exp {
            out.push((idx, prob));
            if out.len() == k_exp {
                out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            }
        } else if let Some(&last) = out.last()
            && (prob > last.1 || (prob == last.1 && idx < last.0))
        {
            out[k_exp - 1] = (idx, prob);
            out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
    }

    let need_denom = norm_topk_prob || routing.expert_mass_threshold.is_some();
    let denom = if need_denom {
        out.iter().map(|&(_, w)| w).sum::<f32>()
    } else {
        0.0
    };

    if !routing.is_default() {
        let max_r = routing.active_experts.unwrap_or(k_exp).min(out.len());
        let r = if let Some(tau) = routing.expert_mass_threshold {
            let min_r = routing.min_active_experts.unwrap_or(1).min(max_r);
            let target = tau * denom;
            let mut cum = 0.0_f32;
            let mut chosen = max_r;
            for (i, &(_, w)) in out[..max_r].iter().enumerate() {
                cum += w;
                let count = i + 1;
                if count >= min_r && cum >= target {
                    chosen = count;
                    break;
                }
            }
            chosen
        } else {
            max_r
        };
        out.truncate(r);
    }

    if norm_topk_prob {
        let inv = denom.recip();
        for &mut (_, ref mut w) in out.iter_mut() {
            *w *= inv;
        }
    }
}

pub(crate) fn step_moe_batch(
    cfg: &Qwen4Config,
    moe: &MoeWeights,
    t_len: usize,
    b: &mut BatchScratch,
    routing: BatchMoeRouting,
) {
    let h = cfg.hidden_size;
    let i_sh = cfg.shared_expert_intermediate_size;
    let i_moe = cfg.moe_intermediate_size;
    let n_exp = moe.num_experts;
    let k_exp = cfg.num_experts_per_tok;

    let x_all = &b.mixed_all[..t_len * h];
    let need_rot =
        moe.shared_gate.is_fwht() || moe.shared_up.is_fwht() || moe.experts_gate_up.is_fwht();
    let x_rot = &mut b.mixed_rot_all[..t_len * h];
    if need_rot {
        fwht_f32_batch(x_all, h, t_len, x_rot);
    }

    let router_all = &mut b.moe_router_all[..t_len * n_exp];
    let sh_gate_all = &mut b.moe_sh_gate_all[..t_len * i_sh];
    let sh_up_all = &mut b.moe_sh_up_all[..t_len * i_sh];
    let sh_out_all = &mut b.moe_sh_out_all[..t_len * h];
    let need_x_act = !need_rot
        && (moe.shared_gate.is_w8_r16()
            || moe.shared_up.is_w8_r16()
            || moe.experts_gate_up.is_w8_r16());
    let may_fuse_experts = t_len >= moe.policy.min_t_len_for_fused;

    if may_fuse_experts {
        if need_x_act {
            matmat_router_and_quantize_x_par(&moe.gate, x_all, t_len, router_all, &mut b.moe_x_act);
        } else {
            moe.gate.matmat(x_all, t_len, router_all);
        }
    } else if need_x_act {
        b.moe_x_act.quantize(x_all, t_len, h);
        matmat_fused_par_prequant(
            &mut [
                (&moe.gate, x_all, router_all),
                (&moe.shared_gate, x_all, sh_gate_all),
                (&moe.shared_up, x_all, sh_up_all),
            ],
            t_len,
            x_all,
            &b.moe_x_act,
        );
    } else {
        matmat_fused_par(
            &mut [
                (&moe.gate, x_all, router_all),
                (
                    &moe.shared_gate,
                    if moe.shared_gate.is_fwht() { x_rot } else { x_all },
                    sh_gate_all,
                ),
                (
                    &moe.shared_up,
                    if moe.shared_up.is_fwht() { x_rot } else { x_all },
                    sh_up_all,
                ),
            ],
            t_len,
        );
    }

    for bucket in b.moe_buckets.iter_mut().take(n_exp) {
        bucket.clear();
    }
    b.moe_tok_counts[..t_len].fill(0);
    let tok_routing = &b.moe_tok_routing;
    let topk = &mut b.moe_topk_buf;
    for t in 0..t_len {
        let router = &mut router_all[t * n_exp..(t + 1) * n_exp];
        softmax_in_place(router);
        let routing_t = match routing {
            BatchMoeRouting::Uniform(r) => r,
            BatchMoeRouting::ScratchPerToken => tok_routing[t],
        };
        route_topk_token_alpha(router, k_exp, cfg.norm_topk_prob, routing_t, topk);
        for &(exp_idx, weight) in topk.iter() {
            b.moe_buckets[exp_idx].push((t, weight));
        }
    }

    let specs = &mut b.moe_active_specs;
    specs.clear();
    let mut total_pairs = 0usize;
    for (exp_idx, entries) in b.moe_buckets.iter().take(n_exp).enumerate() {
        if entries.is_empty() {
            continue;
        }
        let n_tok = entries.len();
        specs.push((exp_idx, total_pairs, n_tok));
        for (k, &(t, weight)) in entries.iter().enumerate() {
            let p = total_pairs + k;
            b.moe_tok_indices[p] = t;
            let slot_idx = b.moe_tok_counts[t];
            b.moe_tok_pairs[t * k_exp + slot_idx] = (p, weight);
            b.moe_tok_counts[t] = slot_idx + 1;
        }
        total_pairs += n_tok;
    }

    let fused_tasks = t_len.div_ceil(FUSED_MOE_MAX_TOK_PER_TASK)
        + specs
            .iter()
            .map(|&(_, _, n)| n.div_ceil(FUSED_MOE_MAX_TOK_PER_TASK))
            .sum::<usize>();
    if may_fuse_experts && is_fused_moe_balanced(fused_tasks, moe.policy.num_threads) {
        step_moe_fused_experts_and_shared_par(
            &moe.experts_gate_up,
            &moe.experts_down,
            specs,
            &b.moe_tok_indices[..total_pairs],
            x_all,
            need_rot.then_some(&*x_rot),
            need_x_act.then_some(&b.moe_x_act),
            t_len,
            &mut b.moe_exp_out_all[..total_pairs * h],
            &moe.shared_gate,
            &moe.shared_up,
            &moe.shared_down,
            &moe.shared_expert_gate,
            &mut b.sub_out_all[..t_len * h],
        );

        let exp_out_ro = &b.moe_exp_out_all[..total_pairs * h];
        let tok_pairs_ro = &b.moe_tok_pairs[..t_len * k_exp];
        let tok_counts_ro = &b.moe_tok_counts[..t_len];
        if t_len >= 2 {
            pool::par_chunks_mut(&mut b.sub_out_all[..t_len * h], h, |t, dst| {
                let cnt = tok_counts_ro[t];
                for &(p, weight) in &tok_pairs_ro[t * k_exp..t * k_exp + cnt] {
                    let src = &exp_out_ro[p * h..(p + 1) * h];
                    axpy_f32(dst, weight, src);
                }
            });
        } else {
            let dst = &mut b.sub_out_all[..h];
            let cnt = tok_counts_ro[0];
            for &(p, weight) in &tok_pairs_ro[..cnt] {
                let src = &exp_out_ro[p * h..(p + 1) * h];
                axpy_f32(dst, weight, src);
            }
        }
        return;
    }

    // Degenerate fallback when expected active experts cleared `min_t_len_for_fused` but actual
    // routed task count fell outside `is_fused_moe_balanced`: compute deferred shared_gate/shared_up
    // now and fall through to fine-grained row splitting.
    if may_fuse_experts {
        if need_x_act {
            matmat_fused_par_prequant(
                &mut [
                    (&moe.shared_gate, x_all, sh_gate_all),
                    (&moe.shared_up, x_all, sh_up_all),
                ],
                t_len,
                x_all,
                &b.moe_x_act,
            );
        } else {
            matmat_fused_par(
                &mut [
                    (
                        &moe.shared_gate,
                        if moe.shared_gate.is_fwht() { x_rot } else { x_all },
                        sh_gate_all,
                    ),
                    (
                        &moe.shared_up,
                        if moe.shared_up.is_fwht() { x_rot } else { x_all },
                        sh_up_all,
                    ),
                ],
                t_len,
            );
        }
    }

    let x_exp_gu = if moe.experts_gate_up.is_fwht() {
        &*x_rot
    } else {
        x_all
    };
    if need_x_act && moe.experts_gate_up.is_w8_r16() {
        matmat_experts_indexed_prequant_par(
            &moe.experts_gate_up,
            specs,
            &b.moe_x_act,
            &b.moe_tok_indices[..total_pairs],
            &mut b.moe_exp_gu_all[..total_pairs * 2 * i_moe],
        );
    } else {
        matmat_experts_indexed_par(
            &moe.experts_gate_up,
            specs,
            x_exp_gu,
            t_len,
            &b.moe_tok_indices[..total_pairs],
            &mut b.moe_exp_gu_all[..total_pairs * 2 * i_moe],
        );
    }

    let sh_mid = &mut b.moe_sh_gate_rot_all[..t_len * i_sh];
    swiglu_slice(sh_gate_all, sh_up_all, sh_mid);
    let sh_dn_in = if moe.shared_down.is_fwht() {
        fwht_f32_batch(sh_mid, i_sh, t_len, sh_gate_all);
        &*sh_gate_all
    } else {
        &*sh_mid
    };

    let dn_fwht = moe.experts_down.is_fwht();
    let gu_ro = &b.moe_exp_gu_all[..total_pairs * 2 * i_moe];
    if total_pairs >= 4 {
        pool::par_chunks_mut(&mut b.moe_exp_dn_in_all[..total_pairs * i_moe], i_moe, |p, d_p| {
            let gu_p = &gu_ro[p * 2 * i_moe..(p + 1) * 2 * i_moe];
            swiglu_slice(&gu_p[..i_moe], &gu_p[i_moe..], d_p);
            if dn_fwht {
                fwht_f32_in_place(d_p);
            }
        });
    } else {
        for p in 0..total_pairs {
            let gu_p = &gu_ro[p * 2 * i_moe..(p + 1) * 2 * i_moe];
            let d_p = &mut b.moe_exp_dn_in_all[p * i_moe..(p + 1) * i_moe];
            swiglu_slice(&gu_p[..i_moe], &gu_p[i_moe..], d_p);
            if dn_fwht {
                fwht_f32_in_place(d_p);
            }
        }
    }

    matmat_experts_down_with_shared_par(
        &moe.experts_down,
        specs,
        &b.moe_exp_dn_in_all[..total_pairs * i_moe],
        &mut b.moe_exp_out_all[..total_pairs * h],
        &moe.shared_down,
        sh_dn_in,
        t_len,
        sh_out_all,
    );

    let sh_gate_bytes = moe.shared_expert_gate.bytes();
    let sh_out_ro = &b.moe_sh_out_all[..t_len * h];
    let exp_out_ro = &b.moe_exp_out_all[..total_pairs * h];
    let tok_pairs_ro = &b.moe_tok_pairs[..t_len * k_exp];
    let tok_counts_ro = &b.moe_tok_counts[..t_len];
    if t_len >= 2 {
        pool::par_chunks_mut(&mut b.sub_out_all[..t_len * h], h, |t, dst| {
            let sh_scale = sigmoid(dot_bf16_f32(sh_gate_bytes, &x_all[t * h..(t + 1) * h]));
            let sh_src = &sh_out_ro[t * h..(t + 1) * h];
            for d in 0..h {
                dst[d] = sh_src[d] * sh_scale;
            }
            let cnt = tok_counts_ro[t];
            for &(p, weight) in &tok_pairs_ro[t * k_exp..t * k_exp + cnt] {
                let src = &exp_out_ro[p * h..(p + 1) * h];
                axpy_f32(dst, weight, src);
            }
        });
    } else {
        let dst = &mut b.sub_out_all[..h];
        let sh_scale = sigmoid(dot_bf16_f32(sh_gate_bytes, &x_all[..h]));
        let sh_src = &sh_out_ro[..h];
        for d in 0..h {
            dst[d] = sh_src[d] * sh_scale;
        }
        let cnt = tok_counts_ro[0];
        for &(p, weight) in &tok_pairs_ro[..cnt] {
            let src = &exp_out_ro[p * h..(p + 1) * h];
            axpy_f32(dst, weight, src);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_mix_only(
    cfg: &Qwen4Config,
    hc: &HyperConnectionWeights,
    hyper_input: &[f32],
    norm_buf: &mut [f32],
    norm_rot_buf: &mut [f32],
    down_buf: &mut [f32],
    down_rot_buf: &mut [f32],
    mixed_out: &mut [f32],
    inject_out: Option<&mut Vec<f32>>,
    norm_ready: bool,
) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let inv_hc = 1.0 / (hc_count as f32);

    if !norm_ready {
        rmsnorm_one_centered(hyper_input, &hc.hc_norm, Some(hidden), cfg.rms_norm_eps, norm_buf);
    }
    let down_in = if hc.down.is_fwht() {
        fwht_f32(norm_buf, norm_rot_buf);
        &*norm_rot_buf
    } else {
        &*norm_buf
    };
    let inject_opt = match (&hc.inject, inject_out) {
        (Some(inj_w), Some(inj_out)) => Some((inj_w.as_slice(), &*norm_buf, hc_count, inj_out.as_mut_slice())),
        _ => None,
    };
    hc_down_and_inject_par(&hc.down, down_in, 1, inv_hc, down_buf, inject_opt);

    let up_in = if hc.up.is_fwht() {
        fwht_f32(down_buf, down_rot_buf);
        &*down_rot_buf
    } else {
        &*down_buf
    };
    hc_up_fused_mix_par(&hc.up, up_in, norm_buf, 1, hc_count, hidden, mixed_out);
}

fn hc_inject_in_place(
    h_buf: &mut [f32],
    sub_out: &[f32],
    inject_w: &[f32],
    cfg: &Qwen4Config,
) {
    let hidden = cfg.hidden_size;
    for (c, &w) in inject_w.iter().enumerate().take(cfg.hc_count) {
        let off = c * hidden;
        axpy_f32(&mut h_buf[off..off + hidden], w, sub_out);
    }
}

pub(crate) fn hc_inject_and_norm_in_place(
    h_buf: &mut [f32],
    sub_out: &[f32],
    inject_w: &[f32],
    next_hc_norm: &[f32],
    norm_out: &mut [f32],
    cfg: &Qwen4Config,
) {
    let hidden = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    for (c, &w) in inject_w.iter().enumerate().take(cfg.hc_count) {
        let off = c * hidden;
        axpy_and_rmsnorm_one_centered_in_place(
            &mut h_buf[off..off + hidden],
            w,
            sub_out,
            &next_hc_norm[off..off + hidden],
            eps,
            &mut norm_out[off..off + hidden],
        );
    }
}

fn step_ple(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    layer_idx: usize,
    state: &mut PleState,
    token_id: u32,
    s: &mut Scratch,
) {
    let eos = cfg.eos_token_id;
    let ctx_len = cfg.ngram_size - 1;
    let ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;

    // `take()` clears the flag on every PLE layer so a stale prefetch for a
    // later layer can never consume rows overwritten by this layer.
    if s.ple_prefetched_layer.take() == Some(layer_idx) {
        ple_advance_hist(&mut state.hist, &mut state.hist_len, token_id, eos, ctx_len);
    } else {
        ple_compute_token_rows(
            cfg,
            ple,
            &mut state.hist,
            &mut state.hist_len,
            token_id,
            &mut s.ple_row_buf[..ngram_heads],
        );
    }

    let head_dim = ple.head_dim;
    let rows_per_shard = ple.rows_per_shard;
    let mut misses_stack = [0usize; 32];
    let mut misses_heap: Vec<usize> = Vec::new();
    let mut n_misses = 0usize;
    for h_idx in 0..ngram_heads {
        let row = s.ple_row_buf[h_idx];
        let dst = &mut s.ple_emb_buf[h_idx * head_dim..(h_idx + 1) * head_dim];
        if !ple.row_cache.try_get(row, dst) {
            if ngram_heads <= misses_stack.len() {
                misses_stack[n_misses] = h_idx;
            } else {
                misses_heap.push(h_idx);
            }
            n_misses += 1;
        }
    }
    let misses: &[usize] = if ngram_heads <= misses_stack.len() {
        &misses_stack[..n_misses]
    } else {
        &misses_heap
    };
    if misses.len() == 1 {
        let h_idx = misses[0];
        let row = s.ple_row_buf[h_idx];
        let shard_idx = row / rows_per_shard;
        let local_row = row % rows_per_shard;
        let dst = &mut s.ple_emb_buf[h_idx * head_dim..(h_idx + 1) * head_dim];
        ple.row_cache
            .load_and_cache(row, &ple.ngram_shards[shard_idx], local_row, dst);
    } else if misses.len() >= 2 {
        let rows = &s.ple_row_buf[..ngram_heads];
        let emb_ptr = SendMutPtr(s.ple_emb_buf.as_mut_ptr());
        pool::parallel_for_dynamic(misses.len(), |mi| {
            let h_idx = misses[mi];
            let row = rows[h_idx];
            let shard_idx = row / rows_per_shard;
            let local_row = row % rows_per_shard;
            // SAFETY: Each `h_idx` in `misses` is distinct, owning disjoint `head_dim` slices.
            let dst = unsafe {
                std::slice::from_raw_parts_mut({ emb_ptr }.0.add(h_idx * head_dim), head_dim)
            };
            ple.row_cache
                .load_and_cache(row, &ple.ngram_shards[shard_idx], local_row, dst);
        });
    }

    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let inv_sqrt_hidden = (hidden as f32).sqrt().recip();

    matvec_bf16(&ple.key_proj, &s.ple_emb_buf, &mut s.ple_key_raw_buf);
    rmsnorm_one_centered(
        &s.ple_key_raw_buf,
        &ple.norm_key,
        Some(hidden),
        cfg.rms_norm_eps,
        &mut s.ple_key_norm_buf,
    );
    matvec_bf16(&ple.value_proj, &s.ple_emb_buf, &mut s.ple_val_buf);
    rmsnorm_one_centered(
        &s.h_buf,
        &ple.norm_query,
        Some(hidden),
        cfg.rms_norm_eps,
        &mut s.ple_query_norm_buf,
    );

    for c in 0..hc_count {
        let off = c * hidden;
        let k_c = &s.ple_key_norm_buf[off..off + hidden];
        let q_c = &s.ple_query_norm_buf[off..off + hidden];
        let raw_gate: f32 = k_c.iter().zip(q_c).map(|(&kv, &qv)| kv * qv).sum::<f32>()
            * inv_sqrt_hidden;
        let sign = if raw_gate > 0.0 {
            1.0_f32
        } else if raw_gate < 0.0 {
            -1.0_f32
        } else {
            0.0_f32
        };
        let shaped_gate = sigmoid(raw_gate.abs().max(1e-6).sqrt() * sign);
        for d in 0..hidden {
            s.ple_gated_buf[off + d] = shaped_gate * s.ple_val_buf[d];
        }
    }

    rmsnorm_one_centered(
        &s.ple_gated_buf,
        &ple.norm_conv,
        Some(hidden),
        cfg.rms_norm_eps,
        &mut s.ple_conv_in_buf,
    );

    let k_size = cfg.ple_conv_kernel_size;
    let dilation = cfg.ngram_size;
    let state_len = state.conv_state_len;
    ple_conv1d_step_slice(
        &s.ple_conv_in_buf,
        &state.conv_state,
        hc_hidden,
        0,
        state.conv_ring_head,
        state_len,
        k_size,
        dilation,
        &ple.conv1d_t,
        hc_hidden,
        &s.ple_gated_buf,
        &mut s.h_buf,
    );
    if state_len > 0 {
        let head = state.conv_ring_head;
        state.conv_state[head * hc_hidden..(head + 1) * hc_hidden]
            .copy_from_slice(&s.ple_conv_in_buf);
        state.conv_ring_head = (head + 1) % state_len;
    }
}

fn step_gdn(
    cfg: &Qwen4Config,
    dispatch: &ModelDispatchProfile,
    gdn: &GatedDeltaNetWeights,
    conv_state: &mut [f32],
    recurrent_state: &mut [f32],
    s: &mut Scratch,
) {
    let x = &s.mixed_buf;
    if gdn.in_proj_qkv.is_fwht() || gdn.in_proj_z.is_fwht() {
        fwht_f32(x, &mut s.mixed_rot_buf);
    }
    matvec_fused_par(&mut [
        (&gdn.in_proj_b, x, &mut s.gdn_b_buf),
        (&gdn.in_proj_a, x, &mut s.gdn_a_buf),
        (
            &gdn.in_proj_qkv,
            if gdn.in_proj_qkv.is_fwht() { &s.mixed_rot_buf } else { x },
            &mut s.gdn_qkv_buf,
        ),
        (
            &gdn.in_proj_z,
            if gdn.in_proj_z.is_fwht() { &s.mixed_rot_buf } else { x },
            &mut s.gdn_z_buf,
        ),
    ]);

    let n_kh = cfg.linear_num_key_heads;
    let nv = cfg.linear_num_value_heads;
    let k_head_dim = cfg.linear_key_head_dim;
    let v_head_dim = cfg.linear_value_head_dim;
    let key_dim = n_kh * k_head_dim;
    let val_dim = nv * v_head_dim;
    let conv_dim = key_dim * 2 + val_dim;
    let k_size = cfg.linear_conv_kernel_dim;
    let q_scale = (k_head_dim as f32).sqrt().recip();

    #[cfg(target_arch = "x86_64")]
    let use_128_avx512 = k_head_dim == 128
        && v_head_dim == 128
        && std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let use_128_avx512 = false;
    let use_conv_128_avx512 = use_128_avx512 && k_size == 4;

    #[cfg(target_arch = "x86_64")]
    if use_conv_128_avx512 {
        let qkv_ptr = s.gdn_qkv_buf.as_mut_ptr();
        let st_ptr = conv_state.as_mut_ptr();
        let n_blocks = n_kh * 2 + nv;
        for bi in 0..n_blocks {
            let (ch0, kind) = if bi < n_kh {
                (bi * 128, GdnBlockKind::Q)
            } else if bi < n_kh * 2 {
                (key_dim + (bi - n_kh) * 128, GdnBlockKind::K)
            } else {
                (key_dim * 2 + (bi - n_kh * 2) * 128, GdnBlockKind::V)
            };
            // SAFETY: `use_conv_128_avx512` guarantees AVX-512F, `k_size == 4`, `block_len == 128`.
            unsafe {
                gdn_conv1d_silu_l2norm_block_128_avx512::<true, true>(
                    qkv_ptr,
                    st_ptr,
                    gdn.conv1d_soa.as_ptr(),
                    conv_dim,
                    1,
                    ch0,
                    kind,
                    q_scale,
                );
            }
        }
    } else {
        gdn_conv1d_silu_l2norm_slot_scalar(
            &mut s.gdn_qkv_buf[..conv_dim],
            conv_state,
            &gdn.conv1d_soa,
            conv_dim,
            k_size,
            n_kh,
            k_head_dim,
            q_scale,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = use_conv_128_avx512;
        gdn_conv1d_silu_l2norm_slot_scalar(
            &mut s.gdn_qkv_buf[..conv_dim],
            conv_state,
            &gdn.conv1d_soa,
            conv_dim,
            k_size,
            n_kh,
            k_head_dim,
            q_scale,
        );
    }

    let (q_all, rest) = s.gdn_qkv_buf.split_at(key_dim);
    let (k_all, v_all) = rest.split_at(key_dim);
    let v_per_k = nv / n_kh;
    let gdn_b = &s.gdn_b_buf;
    let gdn_a = &s.gdn_a_buf;
    let gdn_z = &s.gdn_z_buf;
    let eps = cfg.rms_norm_eps;
    let gate_act = cfg.output_gate_act;

    let heads_out_ptr = SendMutPtr(s.gdn_heads_out_buf.as_mut_ptr());
    let head_stride = k_head_dim * v_head_dim;
    let rec_ptr = SendMutPtr(recurrent_state.as_mut_ptr());
    gdn_for_each_head(dispatch, 1, nv, true, |_, vh| {
        // SAFETY: Each `vh` owns disjoint `recurrent_state[vh * head_stride..]` and
        // `[vh * v_head_dim..(vh + 1) * v_head_dim)` output.
        let s_mat = unsafe {
            std::slice::from_raw_parts_mut({ rec_ptr }.0.add(vh * head_stride), head_stride)
        };
        let out_head = unsafe {
            std::slice::from_raw_parts_mut({ heads_out_ptr }.0.add(vh * v_head_dim), v_head_dim)
        };
        let kh = vh / v_per_k;
        let q_vec = &q_all[kh * k_head_dim..(kh + 1) * k_head_dim];
        let k_vec = &k_all[kh * k_head_dim..(kh + 1) * k_head_dim];
        let v_vec = &v_all[vh * v_head_dim..(vh + 1) * v_head_dim];

        let beta = sigmoid(gdn_b[vh]);
        let decay = (gdn.neg_exp_a[vh] * softplus(gdn_a[vh] + gdn.dt_bias[vh])).exp();

        if use_128_avx512 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                gdn_recurrence_head_128_avx512(s_mat, q_vec, k_vec, v_vec, out_head, beta, decay);
            }
        } else {
            gdn_recurrence_head_scalar(
                s_mat, k_head_dim, v_head_dim, q_vec, k_vec, v_vec, out_head, beta, decay,
            );
        }

        rmsnorm_gated_in_place(
            out_head,
            &gdn_z[vh * v_head_dim..(vh + 1) * v_head_dim],
            &gdn.norm,
            eps,
            gate_act,
        );
    });

    if gdn.out_proj.is_fwht() {
        fwht_f32(&s.gdn_heads_out_buf, &mut s.gdn_out_rot_buf);
        gdn.out_proj.matvec(&s.gdn_out_rot_buf, &mut s.sub_out_buf);
    } else {
        gdn.out_proj.matvec(&s.gdn_heads_out_buf, &mut s.sub_out_buf);
    }
}

fn step_qsa(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    pos: usize,
    state: &mut AttnState,
    s: &mut Scratch,
) {
    let AttnState::Full {
        k_cache,
        v_cache,
        compressed_k,
        tail_k,
        tail_len,
        tail_start_pos,
    } = state
    else {
        unreachable!();
    };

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

    let k_pos = k_cache.reserve_append(1);
    let mut k_tmp = [0.0_f32; 512];
    for kh in 0..n_kv {
        let k_dst_f32 = &mut k_tmp[..hd];
        rmsnorm_one_centered(&s.qsa_k_buf[kh * hd..(kh + 1) * hd], &qsa.k_norm, None, eps, k_dst_f32);
        apply_partial_rope_in_place(k_dst_f32, &s.cos_buf, &s.sin_buf);
        k_cache.write_head_f32(k_pos, kh, k_dst_f32);
    }
    let v_pos = v_cache.reserve_append(1);
    v_cache.write_all_heads_f32(v_pos, &s.qsa_v_buf);

    let kv_len = pos + 1;
    let i_hd = cfg.indexer_head_dim;
    let i_nq = cfg.indexer_n_heads;
    let compress_ratio = cfg.indexer_compress_ratio;
    for h in 0..i_nq {
        let iq_dst = &mut s.qsa_iq_buf[h * i_hd..(h + 1) * i_hd];
        rmsnorm_one_centered(&s.qsa_iqk_buf[h * i_hd..(h + 1) * i_hd], &qsa.index_q_norm, None, eps, iq_dst);
        apply_partial_rope_in_place(iq_dst, &s.cos_buf, &s.sin_buf);
    }
    let ik = &s.qsa_iqk_buf[i_nq * i_hd..(i_nq + 1) * i_hd];

    if *tail_len == 0 {
        *tail_start_pos = pos;
    }
    tail_k[*tail_len * i_hd..(*tail_len + 1) * i_hd].copy_from_slice(ik);
    *tail_len += 1;

    if *tail_len == compress_ratio {
        s.qsa_k_mean_buf.fill(0.0);
        for r in 0..compress_ratio {
            let src = &tail_k[r * i_hd..(r + 1) * i_hd];
            for d in 0..i_hd {
                s.qsa_k_mean_buf[d] += src[d];
            }
        }
        let inv_r = 1.0 / (compress_ratio as f32);
        for v in s.qsa_k_mean_buf.iter_mut().take(i_hd) {
            *v *= inv_r;
        }
        rmsnorm_one_centered(&s.qsa_k_mean_buf, &qsa.index_k_norm, None, eps, &mut s.qsa_k_comp_buf);
        compute_rope_cos_sin(*tail_start_pos, rope_inv_freq, &mut s.cos_g_buf, &mut s.sin_g_buf);
        apply_partial_rope_in_place(&mut s.qsa_k_comp_buf, &s.cos_g_buf, &s.sin_g_buf);
        compressed_k.extend_from_slice(&s.qsa_k_comp_buf);
        *tail_len = 0;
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
        let comp_k_ro = compressed_k.as_slice();
        if complete_groups >= 4096 {
            let chunk_g = complete_groups.div_ceil(pool::num_threads() * 2).clamp(64, 512);
            pool::par_chunks_mut(&mut s.qsa_scores_buf, chunk_g, |ci, out_chunk| {
                let g0 = ci * chunk_g;
                if i_nq == 4 {
                    indexer_score_4q_batch(
                        iq_ro,
                        4 * i_hd,
                        1,
                        comp_k_ro,
                        i_hd,
                        g0,
                        out_chunk.len(),
                        inv_sqrt_ihd,
                        out_chunk,
                        out_chunk.len(),
                    );
                } else {
                    for (rel, dst) in out_chunk.iter_mut().enumerate() {
                        let g = g0 + rel;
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
            });
        } else if i_nq == 4 {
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

    if kv_groups == 8 && sel.len() >= QSA_SPLIT_KV_MIN_LEN {
        qsa_split_kv_single_8q(
            q_all,
            g_all,
            k_cache,
            v_cache,
            n_kv,
            hd,
            sel,
            scale,
            &mut s.qsa_split_m,
            &mut s.qsa_split_l,
            &mut s.qsa_split_acc,
            &mut s.qsa_attn_out_buf,
        );
    } else if sel.len() >= 16 && n_q >= 4 {
        pool::par_chunks_mut(&mut s.qsa_attn_out_buf, hd, |qh, out_h| {
            QSA_SCORES_TLS.with(|cell| {
                let mut scores = cell.borrow_mut();
                let kvh = qh / kv_groups;
                let q_vec = &q_all[qh * hd..(qh + 1) * hd];
                let g_vec = &g_all[qh * hd..(qh + 1) * hd];
                scores.resize(sel.len(), 0.0);
                for (idx, &t) in sel.iter().enumerate() {
                    let k_vec = k_cache.row_slice(t, kvh);
                    scores[idx] = dot_f16_f32(q_vec, k_vec) * scale;
                }
                softmax_in_place(&mut scores);

                out_h.fill(0.0);
                for (&w, &t) in scores.iter().zip(sel.iter()) {
                    let v_vec = v_cache.row_slice(t, kvh);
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
                let k_vec = k_cache.row_slice(t, kvh);
                s.qsa_attn_scores_buf[idx] = dot_f16_f32(q_vec, k_vec) * scale;
            }
            softmax_in_place(&mut s.qsa_attn_scores_buf);

            let out_h = &mut s.qsa_attn_out_buf[qh * hd..(qh + 1) * hd];
            out_h.fill(0.0);
            for (&w, &t) in s.qsa_attn_scores_buf.iter().zip(sel.iter()) {
                let v_vec = v_cache.row_slice(t, kvh);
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

pub(crate) fn step_moe(
    cfg: &Qwen4Config,
    layer_idx: usize,
    moe: &MoeWeights,
    s: &mut Scratch,
    hebbian: Option<&mut HebbianDownAdapter>,
    routing: MoeRoutingConfig,
) {
    let x = &s.mixed_buf;
    let h = cfg.hidden_size;
    let i_sh = cfg.shared_expert_intermediate_size;
    let i_moe = cfg.moe_intermediate_size;

    let need_rot =
        moe.shared_gate.is_fwht() || moe.shared_up.is_fwht() || moe.experts_gate_up.is_fwht();
    if need_rot {
        fwht_f32(x, &mut s.mixed_rot_buf);
    }
    let need_x_act = !need_rot
        && (moe.shared_gate.is_w8_r16()
            || moe.shared_up.is_w8_r16()
            || moe.experts_gate_up.is_w8_r16());
    let x_sh_gate = if moe.shared_gate.is_fwht() {
        &s.mixed_rot_buf
    } else {
        x
    };
    let x_sh_up = if moe.shared_up.is_fwht() {
        &s.mixed_rot_buf
    } else {
        x
    };
    let x_exp_gu = if moe.experts_gate_up.is_fwht() {
        &s.mixed_rot_buf
    } else {
        x
    };
    let router = &mut s.moe_router_buf[..moe.num_experts];
    if need_x_act {
        s.moe_x_act.quantize(x, 1, h);
        matvec_fused_par_prequant(
            &mut [
                (&moe.gate, x, router),
                (&moe.shared_gate, x_sh_gate, &mut s.moe_sh_gate_buf),
                (&moe.shared_up, x_sh_up, &mut s.moe_sh_up_buf),
            ],
            x,
            &s.moe_x_act,
        );
    } else {
        matvec_fused_par(&mut [
            (&moe.gate, x, router),
            (&moe.shared_gate, x_sh_gate, &mut s.moe_sh_gate_buf),
            (&moe.shared_up, x_sh_up, &mut s.moe_sh_up_buf),
        ]);
    }
    softmax_in_place(router);

    route_topk_token_alpha(
        router,
        cfg.num_experts_per_tok,
        cfg.norm_topk_prob,
        routing,
        &mut s.moe_topk_buf,
    );

    let k_active = s.moe_topk_buf.len();
    matvec_experts_topk_par(
        &moe.experts_gate_up,
        &s.moe_topk_buf,
        x_exp_gu,
        (need_x_act && moe.experts_gate_up.is_w8_r16()).then_some(&s.moe_x_act),
        &mut s.moe_exp_gu_buf[..k_active * 2 * i_moe],
    );

    swiglu_in_place(&mut s.moe_sh_gate_buf[..i_sh], &s.moe_sh_up_buf[..i_sh]);
    let sh_dn_in = if moe.shared_down.is_fwht() {
        fwht_f32(&s.moe_sh_gate_buf[..i_sh], &mut s.moe_sh_gate_rot_buf[..i_sh]);
        &s.moe_sh_gate_rot_buf[..i_sh]
    } else {
        &s.moe_sh_gate_buf[..i_sh]
    };

    let dn_fwht = moe.experts_down.is_fwht();
    for gu_buf in s.moe_exp_gu_buf.chunks_mut(2 * i_moe).take(k_active) {
        let (gate, up) = gu_buf.split_at_mut(i_moe);
        swiglu_in_place(gate, up);
        if dn_fwht {
            fwht_f32_in_place(&mut gu_buf[..i_moe]);
        }
    }

    matvec_experts_down_with_shared_par(
        &moe.experts_down,
        &s.moe_topk_buf,
        &s.moe_exp_gu_buf[..k_active * 2 * i_moe],
        2 * i_moe,
        &mut s.moe_exp_out_buf[..k_active * h],
        &moe.shared_down,
        sh_dn_in,
        &mut s.moe_sh_out_buf[..h],
    );

    let sh_scale = sigmoid(dot_bf16_f32(moe.shared_expert_gate.bytes(), x));
    if let Some(adapter) = hebbian {
        adapter.apply_and_record(
            layer_idx,
            &s.moe_sh_gate_buf,
            sh_scale,
            &mut s.moe_sh_out_buf,
        );
    }
    for d in 0..h {
        s.sub_out_buf[d] = s.moe_sh_out_buf[d] * sh_scale;
    }

    for (slot, &(_exp_idx, weight)) in s.moe_topk_buf.iter().enumerate() {
        let out_buf = &s.moe_exp_out_buf[slot * h..(slot + 1) * h];
        for d in 0..h {
            s.sub_out_buf[d] += weight * out_buf[d];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::silu;

    fn gdn_scalar_step(
        s_mat: &mut [f32],
        q_vec: &[f32],
        k_vec: &[f32],
        v_vec: &[f32],
        out_head: &mut [f32],
        beta: f32,
        decay: f32,
    ) {
        let mut kv_mem = [0.0_f32; 128];
        for k_i in 0..128 {
            let row = &mut s_mat[k_i * 128..(k_i + 1) * 128];
            let k_val = k_vec[k_i];
            for v_j in 0..128 {
                let decayed = row[v_j] * decay;
                row[v_j] = decayed;
                kv_mem[v_j] += decayed * k_val;
            }
        }
        let mut delta = [0.0_f32; 128];
        for v_j in 0..128 {
            delta[v_j] = (v_vec[v_j] - kv_mem[v_j]) * beta;
        }
        out_head.fill(0.0);
        for k_i in 0..128 {
            let row = &mut s_mat[k_i * 128..(k_i + 1) * 128];
            let k_val = k_vec[k_i];
            let q_val = q_vec[k_i];
            for v_j in 0..128 {
                let updated = row[v_j] + k_val * delta[v_j];
                row[v_j] = updated;
                out_head[v_j] += updated * q_val;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gdn_recurrence_128_avx512_and_tiled_match_scalar() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        let s_init: Vec<f32> = (0..128 * 128)
            .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.005)
            .collect();
        let make_vec = |seed: usize, scale: f32| -> Vec<f32> {
            (0..128)
                .map(|i| (((i * 19 + seed * 53 + 7) % 83) as f32 - 41.0) * scale)
                .collect()
        };

        // 1-token permanently tiled [4][128][32] kernel (exact decay, normal/small/zero decay)
        for &decay in &[0.91_f32, 0.04_f32, 0.0_f32] {
            let mut s_ref = s_init.clone();
            let mut s_got = gdn_state_row_major_to_tiled_128(&s_init, 1);
            let mut s_sca = gdn_state_row_major_to_tiled_128(&s_init, 1);
            let q = make_vec(1, 0.01);
            let k = make_vec(2, 0.01);
            let v = make_vec(3, 0.02);
            let mut o_ref = [0.0_f32; 128];
            let mut o_got = [0.0_f32; 128];
            let mut o_sca = [0.0_f32; 128];
            gdn_scalar_step(&mut s_ref, &q, &k, &v, &mut o_ref, 0.37, decay);
            unsafe {
                gdn_recurrence_head_128_avx512(&mut s_got, &q, &k, &v, &mut o_got, 0.37, decay);
            }
            gdn_recurrence_head_scalar(&mut s_sca, 128, 128, &q, &k, &v, &mut o_sca, 0.37, decay);
            let s_got_rm = gdn_state_tiled_to_row_major_128(&s_got, 1);
            let s_sca_rm = gdn_state_tiled_to_row_major_128(&s_sca, 1);
            let max_o = o_ref
                .iter()
                .zip(&o_got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_s = s_ref
                .iter()
                .zip(&s_got_rm)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_sca_o = o_ref
                .iter()
                .zip(&o_sca)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_sca_s = s_ref
                .iter()
                .zip(&s_sca_rm)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_o < 1e-5 && max_s < 1e-5 && max_sca_o < 1e-5 && max_sca_s < 1e-5,
                "1-tok tiled GDN decay={decay} diff: out={max_o} state={max_s} sca_out={max_sca_o} sca_state={max_sca_s}"
            );
        }

        // Multi-token permanently tiled kernel across len = 1, 5, 7, 64, 256, 2048
        const KEY_DIM: usize = 256;
        const VAL_DIM: usize = 256;
        const CONV_DIM: usize = KEY_DIM * 2 + VAL_DIM;
        let kh = 1usize;
        let vh = 1usize;
        for &len in &[1usize, 5, 7, 64, 256, 2048] {
            let mut qkv = vec![0.0_f32; len * CONV_DIM];
            let mut betas = vec![0.0_f32; len];
            let mut decays = vec![0.0_f32; len];
            let mut s_ref = s_init.clone();
            let s_init_tiled = gdn_state_row_major_to_tiled_128(&s_init, 1);
            let mut s_got = s_init_tiled.clone();
            let mut out_ref = vec![0.0_f32; len * VAL_DIM];
            let mut out_got = vec![0.0_f32; len * VAL_DIM];
            for t in 0..len {
                let qt = make_vec(t * 3 + 10, 0.01);
                let kt = make_vec(t * 3 + 11, 0.01);
                let vt = make_vec(t * 3 + 12, 0.02);
                qkv[t * CONV_DIM + kh * 128..t * CONV_DIM + (kh + 1) * 128].copy_from_slice(&qt);
                qkv[t * CONV_DIM + KEY_DIM + kh * 128..t * CONV_DIM + KEY_DIM + (kh + 1) * 128]
                    .copy_from_slice(&kt);
                qkv[t * CONV_DIM + KEY_DIM * 2 + vh * 128
                    ..t * CONV_DIM + KEY_DIM * 2 + (vh + 1) * 128]
                    .copy_from_slice(&vt);
                betas[t] = 0.2 + 0.01 * ((t % 17) as f32);
                decays[t] = 0.85 + 0.005 * ((t % 13) as f32);
                gdn_scalar_step(
                    &mut s_ref,
                    &qt,
                    &kt,
                    &vt,
                    &mut out_ref[t * VAL_DIM + vh * 128..t * VAL_DIM + (vh + 1) * 128],
                    betas[t],
                    decays[t],
                );
            }
            let mut off = 0usize;
            while off < len {
                let ch = (len - off).min(256);
                if ch == 1 {
                    let row = &qkv[off * CONV_DIM..(off + 1) * CONV_DIM];
                    unsafe {
                        gdn_recurrence_head_128_avx512(
                            &mut s_got,
                            &row[kh * 128..(kh + 1) * 128],
                            &row[KEY_DIM + kh * 128..KEY_DIM + (kh + 1) * 128],
                            &row[KEY_DIM * 2 + vh * 128..KEY_DIM * 2 + (vh + 1) * 128],
                            &mut out_got[off * VAL_DIM + vh * 128..off * VAL_DIM + (vh + 1) * 128],
                            betas[off],
                            decays[off],
                        );
                    }
                } else {
                    unsafe {
                        gdn_recurrence_head_128_tiled_avx512::<true>(
                            &mut s_got,
                            qkv.as_ptr().add(off * CONV_DIM),
                            CONV_DIM,
                            kh,
                            vh,
                            KEY_DIM,
                            out_got.as_mut_ptr().add(off * VAL_DIM),
                            VAL_DIM,
                            &betas[off..off + ch],
                            &decays[off..off + ch],
                            ch,
                        );
                    }
                }
                off += ch;
            }
            let s_got_rm = gdn_state_tiled_to_row_major_128(&s_got, 1);
            let max_o = out_ref
                .iter()
                .zip(&out_got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_s = s_ref
                .iter()
                .zip(&s_got_rm)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_o < 1e-5 && max_s < 1e-5,
                "tiled GDN len={len} diff: out={max_o} state={max_s}"
            );

            // Deferred (`WRITE_BACK = false`) must leave tiled `s_mat` untouched, produce bit-exact
            // outputs, and `gdn_commit_head_128_tiled_avx512` / `gdn_commit_head_scalar` must commit
            // any prefix accurately.
            if len <= 256 {
                let mut s_deferred = s_init_tiled.clone();
                let mut out_deferred = vec![0.0_f32; len * VAL_DIM];
                unsafe {
                    gdn_recurrence_head_128_tiled_avx512::<false>(
                        &mut s_deferred,
                        qkv.as_ptr(),
                        CONV_DIM,
                        kh,
                        vh,
                        KEY_DIM,
                        out_deferred.as_mut_ptr(),
                        VAL_DIM,
                        &betas,
                        &decays,
                        len,
                    );
                }
                assert_eq!(s_deferred, s_init_tiled, "deferred tiled GDN must not mutate s_mat");
                assert_eq!(out_deferred, out_got, "deferred tiled GDN output must be bit-exact");

                let nv = 2usize;
                let mut k_stash = vec![0.0_f32; len * KEY_DIM];
                let mut v_stash = vec![0.0_f32; len * VAL_DIM];
                let mut b_stash = vec![0.0_f32; len * nv];
                let mut d_stash = vec![0.0_f32; len * nv];
                for t in 0..len {
                    k_stash[t * KEY_DIM..(t + 1) * KEY_DIM]
                        .copy_from_slice(&qkv[t * CONV_DIM + KEY_DIM..t * CONV_DIM + KEY_DIM * 2]);
                    v_stash[t * VAL_DIM..(t + 1) * VAL_DIM]
                        .copy_from_slice(&qkv[t * CONV_DIM + KEY_DIM * 2..t * CONV_DIM + CONV_DIM]);
                    b_stash[t * nv + vh] = betas[t];
                    d_stash[t * nv + vh] = decays[t];
                }
                for &commit_len in &[1usize, 2.min(len), len] {
                    let mut s_commit = s_init_tiled.clone();
                    unsafe {
                        gdn_commit_head_128_tiled_avx512(
                            &mut s_commit,
                            k_stash.as_ptr(),
                            KEY_DIM,
                            v_stash.as_ptr(),
                            VAL_DIM,
                            kh,
                            vh,
                            &b_stash,
                            &d_stash,
                            nv,
                            commit_len,
                        );
                    }
                    let mut s_commit_sca = s_init_tiled.clone();
                    for t in 0..commit_len {
                        gdn_commit_head_scalar(
                            &mut s_commit_sca,
                            128,
                            128,
                            &k_stash[t * KEY_DIM + kh * 128..t * KEY_DIM + (kh + 1) * 128],
                            &v_stash[t * VAL_DIM + vh * 128..t * VAL_DIM + (vh + 1) * 128],
                            b_stash[t * nv + vh],
                            d_stash[t * nv + vh],
                        );
                    }
                    let mut s_expect = s_init_tiled.clone();
                    let mut dummy_out = vec![0.0_f32; commit_len * VAL_DIM];
                    unsafe {
                        gdn_recurrence_head_128_tiled_avx512::<true>(
                            &mut s_expect,
                            qkv.as_ptr(),
                            CONV_DIM,
                            kh,
                            vh,
                            KEY_DIM,
                            dummy_out.as_mut_ptr(),
                            VAL_DIM,
                            &betas[..commit_len],
                            &decays[..commit_len],
                            commit_len,
                        );
                    }
                    assert_eq!(
                        s_commit, s_expect,
                        "gdn_commit_head_128_tiled_avx512 mismatch len={len} commit_len={commit_len}"
                    );
                    let max_sca = s_commit_sca
                        .iter()
                        .zip(&s_expect)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_sca < 1e-5,
                        "gdn_commit_head_scalar tiled mismatch len={len} commit_len={commit_len}: {max_sca}"
                    );
                }
            }
        }
    }

    fn test_lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as i32) - (1 << 23);
        (bits as f32) / ((1 << 23) as f32)
    }

    fn make_bf16_linear(rows: usize, cols: usize, seed: &mut u64, scale: f32) -> LinearWeight {
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for _ in 0..(rows * cols) {
            let bits = crate::ops::f32_to_bf16(test_lcg(seed) * scale);
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(bytes, vec![rows, cols]))
    }

    fn make_bf16_experts(
        n_exp: usize,
        rows: usize,
        cols: usize,
        seed: &mut u64,
        scale: f32,
    ) -> ExpertWeight {
        let mut bytes = Vec::with_capacity(n_exp * rows * cols * 2);
        for _ in 0..(n_exp * rows * cols) {
            let bits = crate::ops::f32_to_bf16(test_lcg(seed) * scale);
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        ExpertWeight::Bf16(Bf16Tensor::from_bytes_for_test(
            bytes,
            vec![n_exp, rows, cols],
        ))
    }

    fn make_w8_raw(total_rows: usize, cols: usize, seed: &mut u64, scale: f32) -> Vec<u8> {
        let rb = w8_row_bytes(cols);
        let ng = cols / W8_GROUP;
        let mut packed = vec![0u8; total_rows * rb];
        for r in 0..total_rows {
            for g in 0..ng {
                let off = r * rb + g * 66;
                let s_bits = crate::ops::f32_to_bf16(
                    (test_lcg(seed).abs() * scale + 0.002).max(1e-4),
                );
                packed[off..off + 2].copy_from_slice(&s_bits.to_le_bytes());
                for i in 0..W8_GROUP {
                    let q = ((test_lcg(seed) * 127.0).round() as i32).clamp(-127, 127) as i8;
                    packed[off + 2 + i] = q as u8;
                }
            }
        }
        packed
    }

    fn make_w8_linear(rows: usize, cols: usize, seed: &mut u64, scale: f32) -> LinearWeight {
        let rb = w8_row_bytes(cols);
        let raw = crate::safetensors::RawBytesTensor::from_bytes_for_test(
            make_w8_raw(rows, cols, seed, scale),
            vec![rows, rb],
        );
        LinearWeight::from_w8_g64(raw, rows, cols)
    }

    fn make_w8_experts(
        n_exp: usize,
        rows: usize,
        cols: usize,
        seed: &mut u64,
        scale: f32,
    ) -> ExpertWeight {
        let rb = w8_row_bytes(cols);
        let raw = crate::safetensors::RawBytesTensor::from_bytes_for_test(
            make_w8_raw(n_exp * rows, cols, seed, scale),
            vec![n_exp, rows, rb],
        );
        ExpertWeight::from_w8_g64(raw, n_exp, rows, cols)
    }

    fn make_test_moe_config(n_exp: usize, k_exp: usize, h: usize, i_moe: usize, i_sh: usize) -> Qwen4Config {
        Qwen4Config {
            vocab_size: 64,
            lm_head_vocab_size: 64,
            hidden_size: h,
            num_hidden_layers: 1,
            layer_types: vec![LayerType::MlpOnly],
            dropped_attn_layers: vec![],
            rms_norm_eps: 1e-6,
            hc_count: 4,
            hc_lowrank: 64,
            ple_layer_ids: vec![],
            ple_base_snapshot: None,
            ple_embed_dim: 64,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 1,
            split_ngram_parts: 1,
            eos_token_id: 0,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            output_gate_act: crate::config::GateActivation::Silu,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            mtp_rope_theta: 10_000.0,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 64,
            indexer_budget: 2048,
            indexer_compress_ratio: 16,
            num_experts: n_exp,
            layer_num_experts: vec![n_exp],
            num_experts_per_tok: k_exp,
            moe_intermediate_size: i_moe,
            shared_expert_intermediate_size: i_sh,
            norm_topk_prob: true,
            codebook_scale: None,
        }
    }

    /// Naive unfused per-token reference MoE implementation using direct `matvec` calls.
    fn step_moe_reference_per_token(
        cfg: &Qwen4Config,
        moe: &MoeWeights,
        x_all: &[f32],
        t_len: usize,
    ) -> Vec<f32> {
        let h = cfg.hidden_size;
        let i_sh = cfg.shared_expert_intermediate_size;
        let i_moe = cfg.moe_intermediate_size;
        let n_exp = moe.num_experts;
        let k_exp = cfg.num_experts_per_tok;
        let mut out_all = vec![0.0_f32; t_len * h];
        let mut router = vec![0.0_f32; n_exp];
        let mut sh_gate = vec![0.0_f32; i_sh];
        let mut sh_up = vec![0.0_f32; i_sh];
        let mut sh_mid = vec![0.0_f32; i_sh];
        let mut sh_out = vec![0.0_f32; h];
        let mut exp_gu = vec![0.0_f32; 2 * i_moe];
        let mut exp_mid = vec![0.0_f32; i_moe];
        let mut exp_out = vec![0.0_f32; h];
        let mut topk: Vec<(usize, f32)> = Vec::with_capacity(k_exp);

        for t in 0..t_len {
            let x = &x_all[t * h..(t + 1) * h];
            moe.gate.matvec(x, &mut router);
            softmax_in_place(&mut router);
            topk.clear();
            for (idx, &prob) in router.iter().enumerate() {
                if topk.len() < k_exp {
                    topk.push((idx, prob));
                    if topk.len() == k_exp {
                        topk.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    }
                } else if let Some(&last) = topk.last()
                    && (prob > last.1 || (prob == last.1 && idx < last.0))
                {
                    topk[k_exp - 1] = (idx, prob);
                    topk.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                }
            }
            if cfg.norm_topk_prob {
                let sum: f32 = topk.iter().map(|&(_, w)| w).sum();
                let inv = sum.recip();
                for &mut (_, ref mut w) in &mut topk {
                    *w *= inv;
                }
            }

            moe.shared_gate.matvec(x, &mut sh_gate);
            moe.shared_up.matvec(x, &mut sh_up);
            swiglu_slice(&sh_gate, &sh_up, &mut sh_mid);
            moe.shared_down.matvec(&sh_mid, &mut sh_out);
            let sh_scale = sigmoid(dot_bf16_f32(moe.shared_expert_gate.bytes(), x));

            let dst = &mut out_all[t * h..(t + 1) * h];
            for d in 0..h {
                dst[d] = sh_out[d] * sh_scale;
            }
            for &(exp_idx, weight) in &topk {
                moe.experts_gate_up.matvec_expert_seq(exp_idx, x, &mut exp_gu);
                swiglu_slice(&exp_gu[..i_moe], &exp_gu[i_moe..], &mut exp_mid);
                moe.experts_down.matvec_expert_seq(exp_idx, &exp_mid, &mut exp_out);
                for d in 0..h {
                    dst[d] += weight * exp_out[d];
                }
            }
        }
        out_all
    }

    fn make_test_scratch(cfg: &Qwen4Config) -> Scratch {
        let h = cfg.hidden_size;
        let hc_hidden = cfg.hc_count * h;
        Scratch {
            h_buf: vec![0.0; hc_hidden],
            hc_norm_buf: vec![0.0; hc_hidden],
            hc_norm_rot_buf: vec![0.0; hc_hidden],
            hc_down_buf: vec![0.0; cfg.hc_lowrank],
            hc_down_rot_buf: vec![0.0; cfg.hc_lowrank],
            hc_inject_buf: vec![0.0; cfg.hc_count],
            mixed_buf: vec![0.0; h],
            mixed_rot_buf: vec![0.0; h],
            sub_out_buf: vec![0.0; h],
            cos_buf: vec![0.0; 16],
            sin_buf: vec![0.0; 16],
            cos_g_buf: vec![0.0; 16],
            sin_g_buf: vec![0.0; 16],
            ple_emb_buf: vec![0.0; cfg.ple_embed_dim],
            ple_row_buf: vec![0; (cfg.ngram_size - 1) * cfg.heads_per_ngram],
            ple_prefetched_layer: None,
            ple_key_raw_buf: vec![0.0; hc_hidden],
            ple_key_norm_buf: vec![0.0; hc_hidden],
            ple_query_norm_buf: vec![0.0; hc_hidden],
            ple_val_buf: vec![0.0; h],
            ple_gated_buf: vec![0.0; hc_hidden],
            ple_conv_in_buf: vec![0.0; hc_hidden],
            gdn_qkv_buf: vec![0.0; 16],
            gdn_z_buf: vec![0.0; 16],
            gdn_b_buf: vec![0.0; 4],
            gdn_a_buf: vec![0.0; 4],
            gdn_heads_out_buf: vec![0.0; 16],
            gdn_out_rot_buf: vec![0.0; 16],
            qsa_qg_buf: vec![0.0; 16],
            qsa_q_buf: vec![0.0; 16],
            qsa_gate_buf: vec![0.0; 16],
            qsa_k_buf: vec![0.0; 16],
            qsa_v_buf: vec![0.0; 16],
            qsa_iqk_buf: vec![0.0; 16],
            qsa_iq_buf: vec![0.0; 16],
            qsa_k_mean_buf: vec![0.0; 16],
            qsa_k_comp_buf: vec![0.0; 16],
            qsa_scores_buf: Vec::new(),
            qsa_sel_pos_buf: Vec::new(),
            qsa_attn_scores_buf: Vec::new(),
            qsa_attn_out_buf: vec![0.0; 16],
            qsa_out_rot_buf: vec![0.0; 16],
            qsa_split_m: Vec::new(),
            qsa_split_l: Vec::new(),
            qsa_split_acc: Vec::new(),
            moe_router_buf: vec![0.0; cfg.max_experts()],
            moe_topk_buf: Vec::with_capacity(cfg.num_experts_per_tok),
            moe_sh_gate_buf: vec![0.0; cfg.shared_expert_intermediate_size],
            moe_sh_gate_rot_buf: vec![0.0; cfg.shared_expert_intermediate_size],
            moe_sh_up_buf: vec![0.0; cfg.shared_expert_intermediate_size],
            moe_sh_out_buf: vec![0.0; h],
            moe_exp_gu_buf: vec![0.0; cfg.num_experts_per_tok * 2 * cfg.moe_intermediate_size],
            moe_exp_out_buf: vec![0.0; cfg.num_experts_per_tok * h],
            moe_x_act: QuantAct16::new(),
        }
    }

    #[test]
    fn moe_fused_and_shared_match_reference_bf16_and_w8r16() {
        let mut seed = 0x10_cafe_babe_0001_u64;
        // 64 experts, top-8: B=1,4 exercise low-E_active (<48) row-split; B=32,64 exercise
        // expert-fused + shared-fused (>=48) including outlier experts with n_tok > 16!
        let n_exp = 64usize;
        let k_exp = 8usize;
        let h = 128usize;
        let i_moe = 64usize;
        let i_sh = 64usize;
        let cfg = make_test_moe_config(n_exp, k_exp, h, i_moe, i_sh);

        // Bias router row 0 positively on col 0 so expert 0 becomes a hot outlier (n_tok > 16) at B=32,64
        // while keeping diverse activation across >= 52 experts.
        let mut gate_bytes = Vec::with_capacity(n_exp * h * 2);
        for e in 0..n_exp {
            for c in 0..h {
                let mut v = test_lcg(&mut seed) * 0.35;
                if e == 0 && c == 0 {
                    v = 4.0;
                }
                let bits = crate::ops::f32_to_bf16(v);
                gate_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let mut sh_gate_vec_bytes = Vec::with_capacity(h * 2);
        for _ in 0..h {
            let bits = crate::ops::f32_to_bf16(test_lcg(&mut seed) * 0.25);
            sh_gate_vec_bytes.extend_from_slice(&bits.to_le_bytes());
        }

        let moe_bf16 = MoeWeights {
            num_experts: n_exp,
            policy: MoeLayerPolicy::for_layer(n_exp, k_exp, 16),
            gate: LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
                gate_bytes.clone(),
                vec![n_exp, h],
            )),
            experts_gate_up: make_bf16_experts(n_exp, 2 * i_moe, h, &mut seed, 0.15),
            experts_down: make_bf16_experts(n_exp, h, i_moe, &mut seed, 0.15),
            shared_gate: make_bf16_linear(i_sh, h, &mut seed, 0.15),
            shared_up: make_bf16_linear(i_sh, h, &mut seed, 0.15),
            shared_down: make_bf16_linear(h, i_sh, &mut seed, 0.15),
            shared_expert_gate: Bf16Tensor::from_bytes_for_test(
                sh_gate_vec_bytes.clone(),
                vec![1, h],
            ),
        };

        let moe_w8 = MoeWeights {
            num_experts: n_exp,
            policy: MoeLayerPolicy::for_layer(n_exp, k_exp, 16),
            gate: LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
                gate_bytes,
                vec![n_exp, h],
            )),
            experts_gate_up: make_w8_experts(n_exp, 2 * i_moe, h, &mut seed, 0.0012),
            experts_down: make_w8_experts(n_exp, h, i_moe, &mut seed, 0.0012),
            shared_gate: make_w8_linear(i_sh, h, &mut seed, 0.0012),
            shared_up: make_w8_linear(i_sh, h, &mut seed, 0.0012),
            shared_down: make_w8_linear(h, i_sh, &mut seed, 0.0012),
            shared_expert_gate: Bf16Tensor::from_bytes_for_test(sh_gate_vec_bytes, vec![1, h]),
        };

        let mut scratch = make_test_scratch(&cfg);
        let mut batch_scratch = BatchScratch::new(&cfg, 64, 16);

        for (label, moe) in [("BF16", &moe_bf16), ("W8R16", &moe_w8)] {
            for &b_sz in &[1usize, 4, 32, 64] {
                let mut x_all: Vec<f32> = (0..b_sz * h).map(|_| test_lcg(&mut seed)).collect();
                for t in 0..b_sz {
                    // Ensure col 0 is positive for half the tokens -> hot outlier expert > 16 at B=64.
                    x_all[t * h] = if t % 2 == 0 { 1.5 } else { -0.5 };
                }
                let expected = step_moe_reference_per_token(&cfg, moe, &x_all, b_sz);

                let got = if b_sz == 1 {
                    scratch.mixed_buf.copy_from_slice(&x_all);
                    step_moe(&cfg, 0, moe, &mut scratch, None, MoeRoutingConfig::default());
                    scratch.sub_out_buf.clone()
                } else {
                    batch_scratch.mixed_all[..b_sz * h].copy_from_slice(&x_all);
                    step_moe_batch(
                        &cfg,
                        moe,
                        b_sz,
                        &mut batch_scratch,
                        BatchMoeRouting::Uniform(MoeRoutingConfig::default()),
                    );
                    if b_sz >= 32 {
                        let fused_tasks = b_sz.div_ceil(FUSED_MOE_MAX_TOK_PER_TASK)
                            + batch_scratch
                                .moe_active_specs
                                .iter()
                                .map(|&(_, _, n)| n.div_ceil(FUSED_MOE_MAX_TOK_PER_TASK))
                                .sum::<usize>();
                        assert!(
                            is_fused_moe_balanced(fused_tasks, moe.policy.num_threads),
                            "{label} B={b_sz} expected balanced fused MoE tasks, got {fused_tasks} (nt={})",
                            moe.policy.num_threads
                        );
                        if b_sz == 64 {
                            let max_n = batch_scratch
                                .moe_active_specs
                                .iter()
                                .map(|&(_, _, n)| n)
                                .max()
                                .unwrap_or(0);
                            assert!(
                                max_n > 16,
                                "{label} B=64 expected outlier expert with n_tok > 16, got {max_n}"
                            );
                        }
                    }
                    batch_scratch.sub_out_all[..b_sz * h].to_vec()
                };

                let max_diff = expected
                    .iter()
                    .zip(&got)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-5,
                    "{label} B={b_sz} MoE max_diff={max_diff} (expected < 1e-5)"
                );
            }
        }
    }

    /// Reference unfused HC mix + residual inject + next HC mix over `t_len` tokens.
    fn hc_two_step_reference(
        cfg: &Qwen4Config,
        hc0: &HyperConnectionWeights,
        hc1: &HyperConnectionWeights,
        h_init: &[f32],
        sub_out: &[f32],
        t_len: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        use crate::ops::{mul_add_vec_f32, sigmoid_slice_in_place};
        use crate::quant::matmat_f32;

        let hc_count = cfg.hc_count;
        let hidden = cfg.hidden_size;
        let hc_hidden = hc_count * hidden;
        let lowrank = cfg.hc_lowrank;
        let inv_hc = 1.0 / (hc_count as f32);

        let run_mix = |hc: &HyperConnectionWeights, h_in: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let mut norm_all = vec![0.0_f32; t_len * hc_hidden];
            for t in 0..t_len {
                rmsnorm_one_centered(
                    &h_in[t * hc_hidden..(t + 1) * hc_hidden],
                    &hc.hc_norm,
                    Some(hidden),
                    cfg.rms_norm_eps,
                    &mut norm_all[t * hc_hidden..(t + 1) * hc_hidden],
                );
            }
            let mut down_all = vec![0.0_f32; t_len * lowrank];
            hc.down.matmat(&norm_all, t_len, &mut down_all);
            for v in &mut down_all {
                *v *= inv_hc;
            }
            silu_slice_in_place(&mut down_all);
            let mut up_all = vec![0.0_f32; t_len * hc_hidden];
            hc.up.matmat(&down_all, t_len, &mut up_all);
            let mut mixed_all = vec![0.0_f32; t_len * hidden];
            for t in 0..t_len {
                let u_t = &mut up_all[t * hc_hidden..(t + 1) * hc_hidden];
                sigmoid_slice_in_place(u_t);
                let x_t = &norm_all[t * hc_hidden..(t + 1) * hc_hidden];
                let m = &mut mixed_all[t * hidden..(t + 1) * hidden];
                for c in 0..hc_count {
                    let off = c * hidden;
                    if t_len == 1 {
                        for d in 0..hidden {
                            m[d] += u_t[off + d] * x_t[off + d];
                        }
                    } else {
                        mul_add_vec_f32(m, &u_t[off..off + hidden], &x_t[off..off + hidden]);
                    }
                }
                for v in m.iter_mut() {
                    *v *= inv_hc;
                }
            }
            let mut inj_all = vec![0.0_f32; t_len * hc_count];
            if let Some(inj_w) = &hc.inject {
                matmat_f32(inj_w, hc_count, hc_hidden, &norm_all, t_len, &mut inj_all);
                for v in &mut inj_all {
                    *v *= inv_hc;
                }
                sigmoid_slice_in_place(&mut inj_all);
                for v in &mut inj_all {
                    *v *= 2.0;
                }
            }
            (mixed_all, inj_all)
        };

        let (m0, inj0) = run_mix(hc0, h_init);
        let mut h_mid = h_init.to_vec();
        for t in 0..t_len {
            let sub_t = &sub_out[t * hidden..(t + 1) * hidden];
            for c in 0..hc_count {
                let off = t * hc_hidden + c * hidden;
                axpy_f32(&mut h_mid[off..off + hidden], inj0[t * hc_count + c], sub_t);
            }
        }
        let (m1, _) = run_mix(hc1, &h_mid);
        (m0, h_mid, m1)
    }

    #[test]
    fn hc_fused_mix_inject_and_rmsnorm_match_unfused_bf16_and_w8r16() {
        let mut seed = 0x11_dead_beef_0042_u64;
        let hc_count = 4usize;
        let hidden = 128usize;
        let hc_hidden = hc_count * hidden;
        let lowrank = 64usize;
        let mut cfg = make_test_moe_config(8, 2, hidden, 64, 64);
        cfg.hc_count = hc_count;
        cfg.hc_lowrank = lowrank;

        let make_hc_bf16 = |seed: &mut u64| HyperConnectionWeights {
            hc_norm: (0..hc_hidden).map(|_| test_lcg(seed) * 0.2).collect(),
            down: make_bf16_linear(lowrank, hc_hidden, seed, 0.12),
            up: make_bf16_linear(hc_hidden, lowrank, seed, 0.12),
            inject: Some((0..hc_count * hc_hidden).map(|_| test_lcg(seed) * 0.12).collect()),
        };
        let make_hc_w8 = |seed: &mut u64| HyperConnectionWeights {
            hc_norm: (0..hc_hidden).map(|_| test_lcg(seed) * 0.2).collect(),
            down: make_w8_linear(lowrank, hc_hidden, seed, 0.0012),
            up: make_w8_linear(hc_hidden, lowrank, seed, 0.0012),
            inject: Some((0..hc_count * hc_hidden).map(|_| test_lcg(seed) * 0.12).collect()),
        };

        let hc0_bf16 = make_hc_bf16(&mut seed);
        let hc1_bf16 = make_hc_bf16(&mut seed);
        let hc0_w8 = make_hc_w8(&mut seed);
        let hc1_w8 = make_hc_w8(&mut seed);

        let mut scratch = make_test_scratch(&cfg);
        let mut batch_scratch = BatchScratch::new(&cfg, 64, 16);

        for (label, hc0, hc1) in [
            ("BF16", &hc0_bf16, &hc1_bf16),
            ("W8R16", &hc0_w8, &hc1_w8),
        ] {
            for &b_sz in &[1usize, 4, 16, 64] {
                let h_init: Vec<f32> = (0..b_sz * hc_hidden).map(|_| test_lcg(&mut seed)).collect();
                let sub_out: Vec<f32> = (0..b_sz * hidden).map(|_| test_lcg(&mut seed)).collect();
                let (exp_m0, exp_h, exp_m1) =
                    hc_two_step_reference(&cfg, hc0, hc1, &h_init, &sub_out, b_sz);

                let (got_m0, got_h, got_m1) = if b_sz == 1 {
                    scratch.h_buf.copy_from_slice(&h_init);
                    scratch.sub_out_buf.copy_from_slice(&sub_out);
                    hc_mix_only(
                        &cfg,
                        hc0,
                        &scratch.h_buf,
                        &mut scratch.hc_norm_buf,
                        &mut scratch.hc_norm_rot_buf,
                        &mut scratch.hc_down_buf,
                        &mut scratch.hc_down_rot_buf,
                        &mut scratch.mixed_buf,
                        Some(&mut scratch.hc_inject_buf),
                        false,
                    );
                    let m0 = scratch.mixed_buf.clone();
                    hc_inject_and_norm_in_place(
                        &mut scratch.h_buf,
                        &scratch.sub_out_buf,
                        &scratch.hc_inject_buf,
                        &hc1.hc_norm,
                        &mut scratch.hc_norm_buf,
                        &cfg,
                    );
                    let h_mid = scratch.h_buf.clone();
                    hc_mix_only(
                        &cfg,
                        hc1,
                        &scratch.h_buf,
                        &mut scratch.hc_norm_buf,
                        &mut scratch.hc_norm_rot_buf,
                        &mut scratch.hc_down_buf,
                        &mut scratch.hc_down_rot_buf,
                        &mut scratch.mixed_buf,
                        None,
                        true,
                    );
                    (m0, h_mid, scratch.mixed_buf.clone())
                } else {
                    batch_scratch.h_buf[..b_sz * hc_hidden].copy_from_slice(&h_init);
                    batch_scratch.sub_out_all[..b_sz * hidden].copy_from_slice(&sub_out);
                    hc_mix_batch(&cfg, hc0, b_sz, &mut batch_scratch, true, false);
                    let m0 = batch_scratch.mixed_all[..b_sz * hidden].to_vec();
                    hc_inject_and_norm_batch(&cfg, b_sz, &hc1.hc_norm, &mut batch_scratch);
                    let h_mid = batch_scratch.h_buf[..b_sz * hc_hidden].to_vec();
                    hc_mix_batch(&cfg, hc1, b_sz, &mut batch_scratch, false, true);
                    (m0, h_mid, batch_scratch.mixed_all[..b_sz * hidden].to_vec())
                };

                let d_m0 = exp_m0
                    .iter()
                    .zip(&got_m0)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let d_h = exp_h
                    .iter()
                    .zip(&got_h)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let d_m1 = exp_m1
                    .iter()
                    .zip(&got_m1)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    d_m0 < 1e-5 && d_h < 1e-5 && d_m1 < 1e-5,
                    "{label} B={b_sz} HC fused diff: m0={d_m0} h={d_h} m1={d_m1}"
                );
            }
        }
    }

    #[test]
    fn gdn_conv1d_silu_l2norm_soa_fused_matches_reference() {
        const N_KH: usize = 2;
        const N_VH: usize = 4;
        const K_HD: usize = 128;
        const V_HD: usize = 128;
        const KEY_DIM: usize = N_KH * K_HD;
        const VAL_DIM: usize = N_VH * V_HD;
        const CONV_DIM: usize = KEY_DIM * 2 + VAL_DIM;
        const K_SIZE: usize = 4;
        const STATE_LEN: usize = K_SIZE - 1;
        let q_scale = (K_HD as f32).sqrt().recip();

        let conv1d_aos: Vec<f32> = (0..CONV_DIM * K_SIZE)
            .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.015)
            .collect();
        let conv1d_soa = gdn_conv_aos_to_soa(&conv1d_aos, CONV_DIM, K_SIZE);
        let st_init_aos: Vec<f32> = (0..CONV_DIM * STATE_LEN)
            .map(|i| (((i * 41 + 11) % 73) as f32 - 36.0) * 0.02)
            .collect();

        for &len in &[1usize, 5, 64, 256] {
            let qkv_init: Vec<f32> = (0..len * CONV_DIM)
                .map(|i| (((i * 17 + len * 31 + 3) % 97) as f32 - 48.0) * 0.03)
                .collect();

            // Naive AoS reference
            let mut qkv_ref = qkv_init.clone();
            let mut st_ref = st_init_aos.clone();
            for t in 0..len {
                let row = &mut qkv_ref[t * CONV_DIM..(t + 1) * CONV_DIM];
                for ch in 0..CONV_DIM {
                    let w = &conv1d_aos[ch * K_SIZE..(ch + 1) * K_SIZE];
                    let st = &mut st_ref[ch * STATE_LEN..(ch + 1) * STATE_LEN];
                    let x_cur = row[ch];
                    let acc = w[0] * st[0] + w[1] * st[1] + w[2] * st[2] + w[3] * x_cur;
                    st[0] = st[1];
                    st[1] = st[2];
                    st[2] = x_cur;
                    row[ch] = silu(acc);
                }
                let (q_all, rest) = row.split_at_mut(KEY_DIM);
                let (k_all, _) = rest.split_at_mut(KEY_DIM);
                for kh in 0..N_KH {
                    let qh = &mut q_all[kh * K_HD..(kh + 1) * K_HD];
                    l2norm_in_place(qh, 1e-6);
                    for v in qh.iter_mut() {
                        *v *= q_scale;
                    }
                    l2norm_in_place(&mut k_all[kh * K_HD..(kh + 1) * K_HD], 1e-6);
                }
            }

            // Scalar SoA path
            let mut qkv_sca = qkv_init.clone();
            let mut st_sca = gdn_conv_aos_to_soa(&st_init_aos, CONV_DIM, STATE_LEN);
            gdn_conv1d_silu_l2norm_slot_scalar(
                &mut qkv_sca,
                &mut st_sca,
                &conv1d_soa,
                CONV_DIM,
                K_SIZE,
                N_KH,
                K_HD,
                q_scale,
            );
            let n_blocks = N_KH * 2 + N_VH;
            let st_sca_aos = gdn_conv_soa_to_aos(&st_sca, CONV_DIM, STATE_LEN);
            let max_qkv_sca = qkv_ref
                .iter()
                .zip(&qkv_sca)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_st_sca = st_ref
                .iter()
                .zip(&st_sca_aos)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_qkv_sca < 1e-5 && max_st_sca == 0.0,
                "scalar SoA conv+silu+l2norm len={len}: qkv={max_qkv_sca} st={max_st_sca}"
            );

            // AVX-512 SoA fused path
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut qkv_avx = qkv_init.clone();
                let mut qkv_avx_def = qkv_init.clone();
                let st_avx_init = gdn_conv_aos_to_soa(&st_init_aos, CONV_DIM, STATE_LEN);
                let mut st_avx = st_avx_init.clone();
                let mut st_avx_def = st_avx_init.clone();
                for bi in 0..n_blocks {
                    let (ch0, kind) = if bi < N_KH {
                        (bi * K_HD, GdnBlockKind::Q)
                    } else if bi < N_KH * 2 {
                        (KEY_DIM + (bi - N_KH) * K_HD, GdnBlockKind::K)
                    } else {
                        (KEY_DIM * 2 + (bi - N_KH * 2) * V_HD, GdnBlockKind::V)
                    };
                    unsafe {
                        gdn_conv1d_silu_l2norm_block_128_avx512::<false, true>(
                            qkv_avx.as_mut_ptr(),
                            st_avx.as_mut_ptr(),
                            conv1d_soa.as_ptr(),
                            CONV_DIM,
                            len,
                            ch0,
                            kind,
                            q_scale,
                        );
                        gdn_conv1d_silu_l2norm_block_128_avx512::<false, false>(
                            qkv_avx_def.as_mut_ptr(),
                            st_avx_def.as_mut_ptr(),
                            conv1d_soa.as_ptr(),
                            CONV_DIM,
                            len,
                            ch0,
                            kind,
                            q_scale,
                        );
                    }
                }
                assert_eq!(
                    st_avx_def, st_avx_init,
                    "deferred AVX-512 SoA conv must not mutate conv_state len={len}"
                );
                assert_eq!(
                    qkv_avx_def, qkv_avx,
                    "deferred AVX-512 SoA conv output must be bit-exact len={len}"
                );
                let st_avx_aos = gdn_conv_soa_to_aos(&st_avx, CONV_DIM, STATE_LEN);
                let max_qkv_avx = qkv_ref
                    .iter()
                    .zip(&qkv_avx)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let max_st_avx = st_ref
                    .iter()
                    .zip(&st_avx_aos)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_qkv_avx < 1e-5 && max_st_avx == 0.0,
                    "AVX-512 SoA conv+silu+l2norm len={len}: qkv={max_qkv_avx} st={max_st_avx}"
                );
            }
        }
    }

    #[test]
    fn qsa_select_nth_union_kv_and_split_kv_single_match_scalar() {
        use crate::ops::{f16_to_f32, f32_to_f16};

        // 1. Verify `select_top_qsa_groups` selects the exact same group set as full sort
        //    (including exact ties on score!) and emits strictly sorted ascending positions.
        let complete_groups = 650usize;
        let compress_ratio = 4usize;
        let kv_len = complete_groups * compress_ratio + 3;
        let group_budget = 512usize;
        let mut raw_scores: Vec<(f32, usize)> = (0..complete_groups)
            .map(|g| {
                // Deliberately include ties every 17 groups to verify tie-breaking `g asc`.
                let s = (((g * 37 + 11) % 53) as f32) * 0.25;
                (s, g)
            })
            .collect();
        let mut full_sorted = raw_scores.clone();
        full_sorted.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut exp_sel: Vec<usize> = Vec::new();
        let mut exp_groups: Vec<usize> = full_sorted[..group_budget].iter().map(|&(_, g)| g).collect();
        exp_groups.sort_unstable();
        for g in exp_groups {
            exp_sel.extend(g * compress_ratio..(g + 1) * compress_ratio);
        }
        exp_sel.extend(complete_groups * compress_ratio..kv_len);

        let mut got_sel = Vec::new();
        select_top_qsa_groups(
            &mut raw_scores,
            group_budget,
            complete_groups,
            compress_ratio,
            kv_len,
            &mut got_sel,
        );
        assert_eq!(got_sel, exp_sel);
        assert!(got_sel.windows(2).all(|w| w[0] < w[1]));

        // 2. Verify `build_sorted_union_kv` merges 8 sparse + boundary lists cleanly.
        let mut sels = Vec::new();
        for m in 0..8usize {
            let mut v = Vec::new();
            for x in 0..64usize {
                if (x + m * 3) % (m + 2) == 0 {
                    v.push(x * 4);
                    v.push(x * 4 + 1);
                }
            }
            sels.push(v);
        }
        let mut upos = Vec::new();
        let mut umasks = Vec::new();
        build_sorted_union_kv(&sels, &mut upos, &mut umasks);
        assert_eq!(upos.len(), umasks.len());
        assert!(upos.windows(2).all(|w| w[0] < w[1]));
        for (m, sel_m) in sels.iter().enumerate() {
            let reconstructed: Vec<usize> = upos
                .iter()
                .zip(&umasks)
                .filter_map(|(&p, &msk)| ((msk & (1u8 << m)) != 0).then_some(p))
                .collect();
            assert_eq!(&reconstructed, sel_m);
        }

        // 3. Verify `qsa_split_kv_single_8q` matches naive scalar GQA-8 attention across `pos > 2048`.
        const N_KV: usize = 2;
        const N_Q: usize = N_KV * 8;
        const HD: usize = 256;
        const KV_OUT: usize = N_KV * HD;
        const KV_LEN: usize = 2500;
        let mut seed = 0xfeed_face_cafe_babe_u64;
        let mut next = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        let q_all: Vec<f32> = (0..N_Q * HD).map(|_| next() * 0.4).collect();
        let gate_all: Vec<f32> = (0..N_Q * HD).map(|_| next() * 1.5).collect();
        let k_cache_flat: Vec<u16> = (0..KV_LEN * KV_OUT).map(|_| f32_to_f16(next() * 0.4)).collect();
        let v_cache_flat: Vec<u16> = (0..KV_LEN * KV_OUT).map(|_| f32_to_f16(next() * 0.4)).collect();
        let k_cache = PagedKvCache::from_token_major_slice(N_KV, HD, &k_cache_flat);
        let v_cache = PagedKvCache::from_token_major_slice(N_KV, HD, &v_cache_flat);
        let scale = (HD as f32).sqrt().recip();

        let mut split_m = Vec::new();
        let mut split_l = Vec::new();
        let mut split_acc = Vec::new();
        for &sel_len in &[16usize, 257, 1025, 2051] {
            let sel: Vec<usize> = (0..sel_len).map(|i| (i * 2500) / sel_len).collect();
            let mut got = vec![0.0_f32; N_Q * HD];
            qsa_split_kv_single_8q(
                &q_all,
                &gate_all,
                &k_cache,
                &v_cache,
                N_KV,
                HD,
                &sel,
                scale,
                &mut split_m,
                &mut split_l,
                &mut split_acc,
                &mut got,
            );
            let mut expected = vec![0.0_f32; N_Q * HD];
            for qh in 0..N_Q {
                let kvh = qh / 8;
                let qv = &q_all[qh * HD..(qh + 1) * HD];
                let gv = &gate_all[qh * HD..(qh + 1) * HD];
                let mut sc = vec![0.0_f32; sel.len()];
                for (i, &kt) in sel.iter().enumerate() {
                    let kv = &k_cache_flat[kt * KV_OUT + kvh * HD..][..HD];
                    sc[i] = qv.iter().zip(kv).map(|(&a, &b)| a * f16_to_f32(b)).sum::<f32>() * scale;
                }
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sm = 0.0_f32;
                for v in &mut sc {
                    *v = (*v - mx).exp();
                    sm += *v;
                }
                let out_h = &mut expected[qh * HD..(qh + 1) * HD];
                for (&w, &kt) in sc.iter().zip(&sel) {
                    let wn = w / sm;
                    let vv = &v_cache_flat[kt * KV_OUT + kvh * HD..][..HD];
                    for (o, &vb) in out_h.iter_mut().zip(vv) {
                        *o += wn * f16_to_f32(vb);
                    }
                }
                for (o, &g) in out_h.iter_mut().zip(gv) {
                    *o *= sigmoid(g);
                }
            }
            let max_d = expected
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_d < 1e-5, "qsa_split_kv_single_8q sel_len={sel_len}: max_diff={max_d}");
        }
    }

    #[test]
    fn step_qsa_multi_and_step_qsa_match_across_budget_2048() {
        use crate::config::GateActivation;
        use crate::ops::{f16_to_f32, f32_to_bf16, f32_to_f16};
        use crate::safetensors::Bf16Tensor;

        // Realistic Qwen4 GQA-8 QSA geometry (`n_q=16, n_kv=2, hd=256, i_nq=4, i_hd=128,
        // budget=2048, compress_ratio=4`) with small `hidden_size=64` so prefilling past 2500
        // tokens exercises EVERY Commit 2 path in < 0.2s:
        // - Parallel Phase A (`slots.len() == 1`)
        // - Batched FP32 indexer (`hd=128`, `m_q=8` & split-g `m_q=5`)
        // - `select_nth_unstable_by` + ascending block sort
        // - Sparse Multi-Query Union-KV Batching (`pos > 2048`, `m_q=8`)
        // - Split-KV FlashDecoding GQA-8 (`B=1` in `step_qsa`, `B=1` & `B=5` in `step_qsa_multi`)!
        let cfg = Qwen4Config {
            vocab_size: 64,
            lm_head_vocab_size: 64,
            hidden_size: 64,
            num_hidden_layers: 1,
            layer_types: vec![LayerType::FullAttention],
            dropped_attn_layers: vec![],
            rms_norm_eps: 1e-6,
            hc_count: 1,
            hc_lowrank: 16,
            ple_layer_ids: vec![],
            ple_base_snapshot: None,
            ple_embed_dim: 16,
            ple_conv_kernel_size: 4,
            ngram_size: 2,
            heads_per_ngram: 1,
            split_ngram_parts: 1,
            eos_token_id: 0,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_num_key_heads: 2,
            linear_num_value_heads: 2,
            output_gate_act: GateActivation::Silu,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            mtp_rope_theta: 10_000.0,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            num_experts: 2,
            layer_num_experts: vec![2],
            num_experts_per_tok: 1,
            moe_intermediate_size: 32,
            shared_expert_intermediate_size: 32,
            norm_topk_prob: true,
            codebook_scale: None,
        };

        let mut seed = 0x55aa_1122_3344_7788_u64;
        let mut next = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        let make_lin = |rows: usize, cols: usize, next: &mut dyn FnMut() -> f32| -> LinearWeight {
            let mut bytes = Vec::with_capacity(rows * cols * 2);
            for _ in 0..rows * cols {
                bytes.extend_from_slice(&f32_to_bf16(next() * 0.08).to_le_bytes());
            }
            LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(bytes, vec![rows, cols]))
        };

        let h = cfg.hidden_size;
        let n_q = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let o_in = n_q * hd;
        let kv_out = n_kv * hd;
        let i_nq = cfg.indexer_n_heads;
        let i_hd = cfg.indexer_head_dim;
        let i_qk_out = (i_nq + cfg.indexer_kv_heads) * i_hd;

        let qsa = QsaWeights {
            q_proj: make_lin(o_in * 2, h, &mut next),
            k_proj: make_lin(kv_out, h, &mut next),
            v_proj: make_lin(kv_out, h, &mut next),
            o_proj: make_lin(h, o_in, &mut next),
            q_norm: (0..hd).map(|_| next() * 0.1).collect(),
            k_norm: (0..hd).map(|_| next() * 0.1).collect(),
            index_qk_proj: make_lin(i_qk_out, h, &mut next),
            index_q_norm: (0..i_hd).map(|_| next() * 0.1).collect(),
            index_k_norm: (0..i_hd).map(|_| next() * 0.1).collect(),
        };

        let rotary_dim = ((hd as f32) * cfg.partial_rotary_factor) as usize;
        let rope_inv_freq = compute_rope_inv_freq(rotary_dim, cfg.rope_theta);
        let rope_half = rope_inv_freq.len();

        // Pre-populate KV cache & compressed_k to `base_pos = 2496` (> 2048 budget, 624 groups!)
        // so both single-token `step_qsa` and multi-token `step_qsa_multi` immediately cross
        // budget=2048 with real sparse Union-KV + Split-KV + Batched Indexer!
        const BASE_POS: usize = 2496;
        const COMP_GROUPS: usize = BASE_POS / 4;
        let init_k_flat: Vec<u16> = (0..BASE_POS * kv_out).map(|_| f32_to_f16(next() * 0.3)).collect();
        let init_v_flat: Vec<u16> = (0..BASE_POS * kv_out).map(|_| f32_to_f16(next() * 0.3)).collect();
        let init_k = PagedKvCache::from_token_major_slice(n_kv, hd, &init_k_flat);
        let init_v = PagedKvCache::from_token_major_slice(n_kv, hd, &init_v_flat);
        let init_ck: Vec<f32> = (0..COMP_GROUPS * i_hd).map(|_| next() * 0.3).collect();

        let make_cache = || -> DecodeCache {
            DecodeCache {
                pos: BASE_POS,
                fed_tokens: vec![1; BASE_POS],
                ple_states: vec![None],
                attn_states: vec![AttnState::Full {
                    k_cache: init_k.clone_active(),
                    v_cache: init_v.clone_active(),
                    compressed_k: init_ck.clone(),
                    tail_k: vec![0.0; 4 * i_hd],
                    tail_len: 0,
                    tail_start_pos: 0,
                }],
                mtp: None,
                #[cfg(feature = "vulkan")]
                gpu_state: None,
                moe_routing: MoeRoutingConfig::default(),
                gdn_num_vh: cfg.linear_num_value_heads,
                gdn_k_head_dim: cfg.linear_key_head_dim,
                gdn_v_head_dim: cfg.linear_value_head_dim,
                gdn_conv_dim: cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                    + cfg.linear_num_value_heads * cfg.linear_value_head_dim,
                gdn_conv_state_len: cfg.linear_conv_kernel_dim.saturating_sub(1),
                scratch: Scratch {
                    h_buf: vec![0.0; h],
                    hc_norm_buf: vec![0.0; h],
                    hc_norm_rot_buf: vec![0.0; h],
                    hc_down_buf: vec![0.0; 16],
                    hc_down_rot_buf: vec![0.0; 16],
                    hc_inject_buf: vec![0.0; 1],
                    mixed_buf: vec![0.0; h],
                    mixed_rot_buf: vec![0.0; h],
                    sub_out_buf: vec![0.0; h],
                    cos_buf: vec![0.0; rope_half],
                    sin_buf: vec![0.0; rope_half],
                    cos_g_buf: vec![0.0; rope_half],
                    sin_g_buf: vec![0.0; rope_half],
                    ple_emb_buf: vec![0.0; 16],
                    ple_row_buf: vec![0; (cfg.ngram_size - 1) * cfg.heads_per_ngram],
                    ple_prefetched_layer: None,
                    ple_key_raw_buf: vec![0.0; h],
                    ple_key_norm_buf: vec![0.0; h],
                    ple_query_norm_buf: vec![0.0; h],
                    ple_val_buf: vec![0.0; h],
                    ple_gated_buf: vec![0.0; h],
                    ple_conv_in_buf: vec![0.0; h],
                    gdn_qkv_buf: vec![0.0; 96],
                    gdn_z_buf: vec![0.0; 32],
                    gdn_b_buf: vec![0.0; 2],
                    gdn_a_buf: vec![0.0; 2],
                    gdn_heads_out_buf: vec![0.0; 32],
                    gdn_out_rot_buf: vec![0.0; 32],
                    qsa_qg_buf: vec![0.0; o_in * 2],
                    qsa_q_buf: vec![0.0; o_in],
                    qsa_gate_buf: vec![0.0; o_in],
                    qsa_k_buf: vec![0.0; kv_out],
                    qsa_v_buf: vec![0.0; kv_out],
                    qsa_iqk_buf: vec![0.0; i_qk_out],
                    qsa_iq_buf: vec![0.0; i_nq * i_hd],
                    qsa_k_mean_buf: vec![0.0; i_hd],
                    qsa_k_comp_buf: vec![0.0; i_hd],
                    qsa_scores_buf: Vec::new(),
                    qsa_sel_pos_buf: Vec::new(),
                    qsa_attn_scores_buf: Vec::new(),
                    qsa_attn_out_buf: vec![0.0; o_in],
                    qsa_out_rot_buf: vec![0.0; o_in],
                    qsa_split_m: Vec::new(),
                    qsa_split_l: Vec::new(),
                    qsa_split_acc: Vec::new(),
                    moe_router_buf: vec![0.0; 2],
                    moe_topk_buf: Vec::new(),
                    moe_sh_gate_buf: vec![0.0; 32],
                    moe_sh_gate_rot_buf: vec![0.0; 32],
                    moe_sh_up_buf: vec![0.0; 32],
                    moe_sh_out_buf: vec![0.0; h],
                    moe_exp_gu_buf: vec![0.0; 64],
                    moe_exp_out_buf: vec![0.0; h],
                    moe_x_act: QuantAct16::new(),
                },
                spec_scratch: None,
            }
        };

        // Test 3 batch sizes past pos=2496:
        // - B=1  (single-token `step_qsa_multi` Split-KV)
        // - B=5  (PLD verify: Split-KV + Union-KV + split-g batched indexer)
        // - B=19 (chunked prefill: 3 Union-KV chunks [8, 8, 3] + parallel Phase A + batched indexer)
        for &n_tok in &[1usize, 5usize, 19usize] {
            let xs: Vec<f32> = (0..n_tok * h).map(|_| next() * 0.4).collect();

            // Reference: step token-by-token through SIMD `step_qsa` AND verify the first token
            // against pure scalar attention too!
            let mut cache_seq = make_cache();
            let mut out_seq = Vec::with_capacity(n_tok * h);
            for t in 0..n_tok {
                let pos = BASE_POS + t;
                cache_seq.scratch.mixed_buf.copy_from_slice(&xs[t * h..(t + 1) * h]);
                compute_rope_cos_sin(
                    pos,
                    &rope_inv_freq,
                    &mut cache_seq.scratch.cos_buf,
                    &mut cache_seq.scratch.sin_buf,
                );
                step_qsa(
                    &cfg,
                    &rope_inv_freq,
                    &qsa,
                    pos,
                    &mut cache_seq.attn_states[0],
                    &mut cache_seq.scratch,
                );
                if t == 0 {
                    let attn_seq_0 = &cache_seq.scratch.qsa_attn_out_buf;
                    // Verify `step_qsa` token 0 against naive scalar attention!
                    let AttnState::Full {
                        k_cache, v_cache, ..
                    } = &cache_seq.attn_states[0]
                    else {
                        unreachable!();
                    };
                    let sel = &cache_seq.scratch.qsa_sel_pos_buf;
                    assert!(sel.len() <= cfg.indexer_budget + cfg.indexer_compress_ratio);
                    assert!(sel.windows(2).all(|w| w[0] < w[1]));
                    let scale = (hd as f32).sqrt().recip();
                    let mut max_scalar_d = 0.0_f32;
                    for qh in 0..n_q {
                        let kvh = qh / 8;
                        let qv = &cache_seq.scratch.qsa_q_buf[qh * hd..(qh + 1) * hd];
                        let gv = &cache_seq.scratch.qsa_gate_buf[qh * hd..(qh + 1) * hd];
                        let mut sc = vec![0.0_f32; sel.len()];
                        for (i, &kt) in sel.iter().enumerate() {
                            let kv = k_cache.row_slice(kt, kvh);
                            sc[i] = qv
                                .iter()
                                .zip(kv)
                                .map(|(&a, &b)| a * f16_to_f32(b))
                                .sum::<f32>()
                                * scale;
                        }
                        let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sm = 0.0_f32;
                        for v in &mut sc {
                            *v = (*v - mx).exp();
                            sm += *v;
                        }
                        let mut out_ref = vec![0.0_f32; hd];
                        for (&w, &kt) in sc.iter().zip(sel) {
                            let wn = w / sm;
                            let vv = v_cache.row_slice(kt, kvh);
                            for (o, &vb) in out_ref.iter_mut().zip(vv) {
                                *o += wn * f16_to_f32(vb);
                            }
                        }
                        for (d, (o, &g)) in out_ref.iter_mut().zip(gv).enumerate() {
                            *o *= sigmoid(g);
                            max_scalar_d = max_scalar_d.max((*o - attn_seq_0[qh * hd + d]).abs());
                        }
                    }
                    assert!(
                        max_scalar_d < 1e-5,
                        "step_qsa vs scalar pos={pos} n_tok={n_tok}: diff={max_scalar_d}"
                    );
                }
                out_seq.extend_from_slice(&cache_seq.scratch.sub_out_buf);
                cache_seq.pos += 1;
            }

            // Batched `step_qsa_multi`
            let mut cache_bat = make_cache();
            let mut batch_scratch = BatchScratch::new(&cfg, n_tok, rope_half);
            batch_scratch.mixed_all[..n_tok * h].copy_from_slice(&xs);
            for t in 0..n_tok {
                compute_rope_cos_sin(
                    BASE_POS + t,
                    &rope_inv_freq,
                    &mut batch_scratch.cos_all[t * rope_half..(t + 1) * rope_half],
                    &mut batch_scratch.sin_all[t * rope_half..(t + 1) * rope_half],
                );
            }
            let dummy_toks = vec![1u32; n_tok];
            let mut slots = [SpecSlotForwardItem {
                cache: &mut cache_bat,
                tokens: &dummy_toks,
                logits_start: 0,
                spec_stash: None,
            }];
            step_qsa_multi(
                &cfg,
                &rope_inv_freq,
                &qsa,
                0,
                &mut slots,
                &[(0, n_tok)],
                n_tok,
                &mut batch_scratch,
            );

            let max_d = out_seq
                .iter()
                .zip(&batch_scratch.sub_out_all[..n_tok * h])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_d < 1e-5,
                "step_qsa_multi vs step_qsa past 2048 (n_tok={n_tok}): max_diff={max_d}"
            );
        }

        // Also test `slots.len() >= n_threads` single-barrier Phase A path (S=16 TG past pos=2496).
        let n_slots = pool::num_threads().max(2);
        let xs_ms: Vec<f32> = (0..n_slots * h).map(|_| next() * 0.4).collect();
        let mut ref_ms = Vec::with_capacity(n_slots * h);
        for si in 0..n_slots {
            let mut c = make_cache();
            c.scratch.mixed_buf.copy_from_slice(&xs_ms[si * h..(si + 1) * h]);
            compute_rope_cos_sin(
                BASE_POS,
                &rope_inv_freq,
                &mut c.scratch.cos_buf,
                &mut c.scratch.sin_buf,
            );
            step_qsa(&cfg, &rope_inv_freq, &qsa, BASE_POS, &mut c.attn_states[0], &mut c.scratch);
            ref_ms.extend_from_slice(&c.scratch.sub_out_buf);
        }
        let mut caches: Vec<DecodeCache> = (0..n_slots).map(|_| make_cache()).collect();
        let mut bs = BatchScratch::new(&cfg, n_slots, rope_half);
        bs.mixed_all[..n_slots * h].copy_from_slice(&xs_ms);
        for si in 0..n_slots {
            compute_rope_cos_sin(
                BASE_POS,
                &rope_inv_freq,
                &mut bs.cos_all[si * rope_half..(si + 1) * rope_half],
                &mut bs.sin_all[si * rope_half..(si + 1) * rope_half],
            );
        }
        let one_tok = [1u32];
        let mut slot_items: Vec<SpecSlotForwardItem<'_>> = caches
            .iter_mut()
            .map(|cache| SpecSlotForwardItem {
                cache,
                tokens: &one_tok,
                logits_start: 0,
                spec_stash: None,
            })
            .collect();
        let ranges: Vec<(usize, usize)> = (0..n_slots).map(|i| (i, i + 1)).collect();
        step_qsa_multi(&cfg, &rope_inv_freq, &qsa, 0, &mut slot_items, &ranges, n_slots, &mut bs);
        let max_ms = ref_ms
            .iter()
            .zip(&bs.sub_out_all[..n_slots * h])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_ms < 1e-5,
            "step_qsa_multi S={n_slots} past 2048 vs step_qsa: max_diff={max_ms}"
        );
    }

    #[test]
    fn shared_bf16_ple_row_cache_matches_file_reads_concurrently() {
        use crate::ops::{bf16_to_f32, f32_to_bf16};

        const ROWS: usize = 256;
        const HEAD_DIM: usize = 128;
        let mut raw = Vec::with_capacity(ROWS * HEAD_DIM * 2);
        let mut expected = vec![0.0_f32; ROWS * HEAD_DIM];
        for r in 0..ROWS {
            for d in 0..HEAD_DIM {
                let v = (((r * 131 + d * 17) % 1009) as f32 - 504.0) * 0.01;
                let bits = f32_to_bf16(v);
                raw.extend_from_slice(&bits.to_le_bytes());
                expected[r * HEAD_DIM + d] = bf16_to_f32(bits);
            }
        }
        let dir = crate::test_tmp::TestTempDir::new("droska_ple_cache_test");
        let path = dir.join("ple_cache.bin");
        fs::write(&path, &raw).unwrap();
        let file = File::open(&path).unwrap();
        let tensor = FileBf16Tensor::from_temp_file_for_test(
            file,
            0,
            raw.len(),
            vec![ROWS, HEAD_DIM],
        );

        // Force heavy hash collisions & concurrent evictions with a 64-slot hash-mapped cache.
        let cache = SharedPleRowCache::with_capacity(HEAD_DIM, 64, false);
        assert!(!cache.contains(0));

        // Hammer the cache concurrently across pool workers with overlapping rows & evictions.
        let n_tasks = 1024usize;
        let mut results = vec![0.0_f32; n_tasks * HEAD_DIM];
        pool::par_chunks_mut(&mut results, HEAD_DIM, |ti, dst| {
            let row = (ti * 37 + 11) % ROWS;
            cache.get_or_load(row, &tensor, row, dst);
        });
        for ti in 0..n_tasks {
            let row = (ti * 37 + 11) % ROWS;
            let got = &results[ti * HEAD_DIM..(ti + 1) * HEAD_DIM];
            let exp = &expected[row * HEAD_DIM..(row + 1) * HEAD_DIM];
            for d in 0..HEAD_DIM {
                assert_eq!(
                    got[d].to_bits(),
                    exp[d].to_bits(),
                    "concurrent cache mismatch task={ti} row={row} d={d}"
                );
            }
        }

        // Verify direct-mapped cache keeps all 256 rows hot and hits via lock-free `try_get`.
        let direct = SharedPleRowCache::new(HEAD_DIM, ROWS);
        let mut row_out = vec![0.0_f32; HEAD_DIM];
        for r in 0..ROWS {
            assert!(!direct.try_get(r, &mut row_out));
            direct.get_or_load(r, &tensor, r, &mut row_out);
            assert!(direct.contains(r));
            let mut hit_out = vec![0.0_f32; HEAD_DIM];
            assert!(direct.try_get(r, &mut hit_out));
            for d in 0..HEAD_DIM {
                assert_eq!(hit_out[d].to_bits(), expected[r * HEAD_DIM + d].to_bits());
            }
        }
    }

    #[test]
    fn ple_soa_ring_and_vectorized_conv1d_match_scalar_reference() {
        const HC_HIDDEN: usize = 300;
        const K_SIZE: usize = 4;
        const DILATION: usize = 3;
        const STATE_LEN: usize = (K_SIZE - 1) * DILATION;
        const STEPS: usize = 37;

        let conv1d_aos: Vec<f32> = (0..HC_HIDDEN * K_SIZE)
            .map(|i| (((i * 29 + 7) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let mut conv1d_t = vec![0.0_f32; K_SIZE * HC_HIDDEN];
        for ch in 0..HC_HIDDEN {
            for j in 0..K_SIZE {
                conv1d_t[j * HC_HIDDEN + ch] = conv1d_aos[ch * K_SIZE + j];
            }
        }
        let inputs: Vec<f32> = (0..STEPS * HC_HIDDEN)
            .map(|i| (((i * 19 + 3) % 71) as f32 - 35.0) * 0.05)
            .collect();
        let gated: Vec<f32> = (0..STEPS * HC_HIDDEN)
            .map(|i| (((i * 23 + 7) % 59) as f32 - 29.0) * 0.04)
            .collect();
        let h_init: Vec<f32> = (0..STEPS * HC_HIDDEN)
            .map(|i| (((i * 13 + 5) % 47) as f32 - 23.0) * 0.03)
            .collect();

        // Scalar AoS reference
        let mut st_ref = vec![0.0_f32; HC_HIDDEN * STATE_LEN];
        let mut h_ref = h_init.clone();
        for t in 0..STEPS {
            for ch in 0..HC_HIDDEN {
                let w = &conv1d_aos[ch * K_SIZE..(ch + 1) * K_SIZE];
                let st = &mut st_ref[ch * STATE_LEN..(ch + 1) * STATE_LEN];
                let x_cur = inputs[t * HC_HIDDEN + ch];
                let mut acc = w[K_SIZE - 1] * x_cur;
                for j in 0..(K_SIZE - 1) {
                    acc += w[j] * st[j * DILATION];
                }
                h_ref[t * HC_HIDDEN + ch] += gated[t * HC_HIDDEN + ch] + silu(acc);
                st.copy_within(1..STATE_LEN, 0);
                st[STATE_LEN - 1] = x_cur;
            }
        }

        // Vectorized SoA ring path
        let mut st_soa = vec![0.0_f32; STATE_LEN * HC_HIDDEN];
        let mut head = 0usize;
        let mut h_got = h_init;
        for t in 0..STEPS {
            let x_cur = &inputs[t * HC_HIDDEN..(t + 1) * HC_HIDDEN];
            let g_t = &gated[t * HC_HIDDEN..(t + 1) * HC_HIDDEN];
            let h_t = &mut h_got[t * HC_HIDDEN..(t + 1) * HC_HIDDEN];
            ple_conv1d_step_slice(
                x_cur,
                &st_soa,
                HC_HIDDEN,
                0,
                head,
                STATE_LEN,
                K_SIZE,
                DILATION,
                &conv1d_t,
                HC_HIDDEN,
                g_t,
                h_t,
            );
            st_soa[head * HC_HIDDEN..(head + 1) * HC_HIDDEN].copy_from_slice(x_cur);
            head = (head + 1) % STATE_LEN;
        }

        for (idx, (a, b)) in h_ref.iter().zip(&h_got).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "PLE SoA vectorized conv1d mismatch at {idx}: {b} vs {a}");
        }

        // Verify final ring state converted back to AoS matches bit-exact.
        for ch in 0..HC_HIDDEN {
            for s in 0..STATE_LEN {
                let ring_slot = (head + s) % STATE_LEN;
                let got_v = st_soa[ring_slot * HC_HIDDEN + ch];
                let ref_v = st_ref[ch * STATE_LEN + s];
                assert_eq!(got_v.to_bits(), ref_v.to_bits(), "state mismatch ch={ch} s={s}");
            }
        }
    }

    #[test]
    fn paged_qsa_kv_cache_long_context_8192_and_cow_isolation() {
        use crate::config::GateActivation;
        use crate::ops::{f16_to_f32, f32_to_bf16, f32_to_f16};
        use crate::safetensors::Bf16Tensor;

        const N_KV: usize = 2;
        const N_Q: usize = N_KV * 8;
        const HD: usize = 256;
        const KV_OUT: usize = N_KV * HD;
        const MAX_LEN: usize = 8192;

        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };

        // 1. Incremental growth 0..=8192 across 128 pages: zero relocation of earlier page pointers,
        //    exact token-major serialization/deserialization at page boundaries & non-multiples.
        let mut k_paged = PagedKvCache::new(N_KV, HD);
        let mut v_paged = PagedKvCache::new(N_KV, HD);
        let mut k_flat_ref = Vec::with_capacity(MAX_LEN * KV_OUT);
        let mut v_flat_ref = Vec::with_capacity(MAX_LEN * KV_OUT);
        let mut page0_k_ptr: Option<*const u16> = None;
        let mut page0_v_ptr: Option<*const u16> = None;
        let mut row_f32 = vec![0.0_f32; KV_OUT];

        for t in 0..MAX_LEN {
            let kp = k_paged.reserve_append(1);
            let vp = v_paged.reserve_append(1);
            assert_eq!(kp, t);
            assert_eq!(vp, t);
            for v in &mut row_f32 {
                *v = next() * 0.35;
            }
            for kh in 0..N_KV {
                k_paged.write_head_f32(kp, kh, &row_f32[kh * HD..(kh + 1) * HD]);
            }
            for &x in &row_f32 {
                k_flat_ref.push(f32_to_f16(x));
            }
            for v in &mut row_f32 {
                *v = next() * 0.35;
            }
            v_paged.write_all_heads_f32(vp, &row_f32);
            for &x in &row_f32 {
                v_flat_ref.push(f32_to_f16(x));
            }
            if t == 0 {
                page0_k_ptr = Some(k_paged.pages()[0].as_ptr());
                page0_v_ptr = Some(v_paged.pages()[0].as_ptr());
            } else {
                // Growing past 64, 128, ..., 8192 MUST NEVER reallocate/relocate page 0!
                assert_eq!(k_paged.pages()[0].as_ptr(), page0_k_ptr.unwrap());
                assert_eq!(v_paged.pages()[0].as_ptr(), page0_v_ptr.unwrap());
            }
            if matches!(t + 1, 1 | 63 | 64 | 65 | 128 | 195 | 1025 | 2049 | 4096 | 8192) {
                assert_eq!(k_paged.len_tokens(), t + 1);
                assert_eq!(k_paged.pages().len(), (t + 1).div_ceil(QSA_KV_PAGE_TOKENS));
                for kh in 0..N_KV {
                    assert_eq!(
                        k_paged.row_slice(t, kh),
                        &k_flat_ref[t * KV_OUT + kh * HD..t * KV_OUT + (kh + 1) * HD]
                    );
                    assert_eq!(
                        v_paged.row_slice(t, kh),
                        &v_flat_ref[t * KV_OUT + kh * HD..t * KV_OUT + (kh + 1) * HD]
                    );
                }
            }
        }
        assert_eq!(k_paged.to_token_major_vec(), k_flat_ref);
        assert_eq!(v_paged.to_token_major_vec(), v_flat_ref);
        let k_rebuilt = PagedKvCache::from_token_major_slice(N_KV, HD, &k_flat_ref);
        assert_eq!(k_rebuilt.to_token_major_vec(), k_flat_ref);

        // 2. Copy-on-Write isolation (`clone_active` / `clone_active_into`) across partial pages.
        {
            let mut base = PagedKvCache::from_token_major_slice(N_KV, HD, &k_flat_ref[..100 * KV_OUT]);
            let snap = base.clone_active();
            assert_eq!(snap.pages().len(), 2);
            assert!(Arc::ptr_eq(&base.pages()[0], &snap.pages()[0]));
            assert!(Arc::ptr_eq(&base.pages()[1], &snap.pages()[1]));

            let mut slot_a = PagedKvCache::new(N_KV, HD);
            let mut slot_b = PagedKvCache::new(N_KV, HD);
            snap.clone_active_into(&mut slot_a);
            snap.clone_active_into(&mut slot_b);
            assert!(Arc::ptr_eq(&slot_a.pages()[0], &snap.pages()[0]));
            assert!(Arc::ptr_eq(&slot_b.pages()[1], &snap.pages()[1]));

            // Mutate partial page 1 and grow into page 2 independently in slot_a vs slot_b.
            let p_a = slot_a.reserve_append(30);
            let p_b = slot_b.reserve_append(30);
            assert_eq!(p_a, 100);
            assert_eq!(p_b, 100);
            // Full page 0 MUST remain zero-copy shared across base, snap, slot_a, slot_b!
            assert!(Arc::ptr_eq(&slot_a.pages()[0], &snap.pages()[0]));
            assert!(Arc::ptr_eq(&slot_b.pages()[0], &snap.pages()[0]));
            // Partial page 1 MUST have been copied on write and be distinct across snap/slot_a/slot_b!
            assert!(!Arc::ptr_eq(&slot_a.pages()[1], &snap.pages()[1]));
            assert!(!Arc::ptr_eq(&slot_b.pages()[1], &snap.pages()[1]));
            assert!(!Arc::ptr_eq(&slot_a.pages()[1], &slot_b.pages()[1]));

            let fill_a = vec![1.25_f32; KV_OUT];
            let fill_b = vec![-2.5_f32; KV_OUT];
            for dt in 0..30 {
                slot_a.write_all_heads_f32(100 + dt, &fill_a);
                slot_b.write_all_heads_f32(100 + dt, &fill_b);
            }
            // Prefix tokens 0..100 must be identical across snap, slot_a, slot_b.
            assert_eq!(snap.to_token_major_vec(), k_flat_ref[..100 * KV_OUT]);
            for t in [0usize, 63, 64, 99] {
                for kh in 0..N_KV {
                    assert_eq!(slot_a.row_slice(t, kh), snap.row_slice(t, kh));
                    assert_eq!(slot_b.row_slice(t, kh), snap.row_slice(t, kh));
                }
            }
            // Divergent tokens 100..130 must be isolated.
            assert_eq!(slot_a.row_slice(129, 1)[0], f32_to_f16(1.25));
            assert_eq!(slot_b.row_slice(129, 1)[0], f32_to_f16(-2.5));
            // Truncate across page boundary (130 -> 62) and re-append cleanly reuses pages.
            base.truncate_tokens(62);
            let next_pos = base.reserve_append(5);
            assert_eq!(next_pos, 62);
            assert_eq!(base.len_tokens(), 67);
            assert!(!Arc::ptr_eq(&base.pages()[0], &snap.pages()[0]));
            assert_eq!(snap.to_token_major_vec(), k_flat_ref[..100 * KV_OUT]);
        }

        // 3. Split-KV FlashDecoding GQA-8 exact match across kv_len = 1024..=8192 (128 pages).
        let q_all: Vec<f32> = (0..N_Q * HD).map(|_| next() * 0.4).collect();
        let gate_all: Vec<f32> = (0..N_Q * HD).map(|_| next() * 1.2).collect();
        let scale = (HD as f32).sqrt().recip();
        let mut split_m = Vec::new();
        let mut split_l = Vec::new();
        let mut split_acc = Vec::new();
        for &(ctx_len, sel_len) in &[(1024usize, 1024usize), (2048, 2048), (4096, 2051), (8192, 2063)] {
            let sel: Vec<usize> = (0..sel_len).map(|i| (i * ctx_len) / sel_len).collect();
            let mut got = vec![0.0_f32; N_Q * HD];
            qsa_split_kv_single_8q(
                &q_all,
                &gate_all,
                &k_paged,
                &v_paged,
                N_KV,
                HD,
                &sel,
                scale,
                &mut split_m,
                &mut split_l,
                &mut split_acc,
                &mut got,
            );
            let mut expected = vec![0.0_f32; N_Q * HD];
            for qh in 0..N_Q {
                let kvh = qh / 8;
                let qv = &q_all[qh * HD..(qh + 1) * HD];
                let gv = &gate_all[qh * HD..(qh + 1) * HD];
                let mut sc = vec![0.0_f32; sel.len()];
                for (i, &kt) in sel.iter().enumerate() {
                    let kv = &k_flat_ref[kt * KV_OUT + kvh * HD..][..HD];
                    sc[i] = qv.iter().zip(kv).map(|(&a, &b)| a * f16_to_f32(b)).sum::<f32>() * scale;
                }
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sm = 0.0_f32;
                for v in &mut sc {
                    *v = (*v - mx).exp();
                    sm += *v;
                }
                let out_h = &mut expected[qh * HD..(qh + 1) * HD];
                for (&w, &kt) in sc.iter().zip(&sel) {
                    let wn = w / sm;
                    let vv = &v_flat_ref[kt * KV_OUT + kvh * HD..][..HD];
                    for (o, &vb) in out_h.iter_mut().zip(vv) {
                        *o += wn * f16_to_f32(vb);
                    }
                }
                for (o, &g) in out_h.iter_mut().zip(gv) {
                    *o *= sigmoid(g);
                }
            }
            let max_d = expected
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_d < 1e-5,
                "paged qsa_split_kv_single_8q ctx={ctx_len} sel={sel_len}: max_diff={max_d}"
            );
        }

        // 4. `step_qsa_multi` vs `step_qsa` crossing `pos = 8190 -> 8201` (page boundary 127 -> 128,
        //    Union-KV + Split-KV + Batched Indexer + parallel paged append).
        let cfg = Qwen4Config {
            vocab_size: 64,
            lm_head_vocab_size: 64,
            hidden_size: 64,
            num_hidden_layers: 1,
            layer_types: vec![LayerType::FullAttention],
            dropped_attn_layers: vec![],
            rms_norm_eps: 1e-6,
            hc_count: 1,
            hc_lowrank: 16,
            ple_layer_ids: vec![],
            ple_base_snapshot: None,
            ple_embed_dim: 16,
            ple_conv_kernel_size: 4,
            ngram_size: 2,
            heads_per_ngram: 1,
            split_ngram_parts: 1,
            eos_token_id: 0,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_num_key_heads: 2,
            linear_num_value_heads: 2,
            output_gate_act: GateActivation::Silu,
            num_attention_heads: N_Q,
            num_key_value_heads: N_KV,
            head_dim: HD,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            mtp_rope_theta: 10_000.0,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 16,
            num_experts: 2,
            layer_num_experts: vec![2],
            num_experts_per_tok: 1,
            moe_intermediate_size: 32,
            shared_expert_intermediate_size: 32,
            norm_topk_prob: true,
            codebook_scale: None,
        };
        let make_lin = |rows: usize, cols: usize, next: &mut dyn FnMut() -> f32| -> LinearWeight {
            let mut bytes = Vec::with_capacity(rows * cols * 2);
            for _ in 0..rows * cols {
                bytes.extend_from_slice(&f32_to_bf16(next() * 0.08).to_le_bytes());
            }
            LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(bytes, vec![rows, cols]))
        };
        let h = cfg.hidden_size;
        let o_in = N_Q * HD;
        let i_hd = cfg.indexer_head_dim;
        let i_qk_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * i_hd;
        let qsa = QsaWeights {
            q_proj: make_lin(o_in * 2, h, &mut next),
            k_proj: make_lin(KV_OUT, h, &mut next),
            v_proj: make_lin(KV_OUT, h, &mut next),
            o_proj: make_lin(h, o_in, &mut next),
            q_norm: (0..HD).map(|_| next() * 0.1).collect(),
            k_norm: (0..HD).map(|_| next() * 0.1).collect(),
            index_qk_proj: make_lin(i_qk_out, h, &mut next),
            index_q_norm: (0..i_hd).map(|_| next() * 0.1).collect(),
            index_k_norm: (0..i_hd).map(|_| next() * 0.1).collect(),
        };
        let rotary_dim = ((HD as f32) * cfg.partial_rotary_factor) as usize;
        let rope_inv_freq = compute_rope_inv_freq(rotary_dim, cfg.rope_theta);
        let rope_half = rope_inv_freq.len();

        // Base at `pos = 8190` (`511` complete groups of 16 + `14` tail tokens) crossing `8192`.
        const BASE_8K: usize = 8190;
        const COMP_G: usize = BASE_8K / 16;
        const TAIL_L: usize = BASE_8K % 16;
        let init_ck: Vec<f32> = (0..COMP_G * i_hd).map(|_| next() * 0.3).collect();
        let mut init_tail = vec![0.0_f32; 16 * i_hd];
        for v in &mut init_tail[..TAIL_L * i_hd] {
            *v = next() * 0.3;
        }
        let mut base_k = k_paged.clone_active();
        let mut base_v = v_paged.clone_active();
        base_k.truncate_tokens(BASE_8K);
        base_v.truncate_tokens(BASE_8K);

        let make_8k_cache = || -> DecodeCache {
            DecodeCache {
                pos: BASE_8K,
                fed_tokens: vec![1; BASE_8K],
                ple_states: vec![None],
                attn_states: vec![AttnState::Full {
                    k_cache: base_k.clone_active(),
                    v_cache: base_v.clone_active(),
                    compressed_k: init_ck.clone(),
                    tail_k: init_tail.clone(),
                    tail_len: TAIL_L,
                    tail_start_pos: COMP_G * 16,
                }],
                mtp: None,
                #[cfg(feature = "vulkan")]
                gpu_state: None,
                moe_routing: MoeRoutingConfig::default(),
                gdn_num_vh: cfg.linear_num_value_heads,
                gdn_k_head_dim: cfg.linear_key_head_dim,
                gdn_v_head_dim: cfg.linear_value_head_dim,
                gdn_conv_dim: cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                    + cfg.linear_num_value_heads * cfg.linear_value_head_dim,
                gdn_conv_state_len: cfg.linear_conv_kernel_dim.saturating_sub(1),
                scratch: Scratch {
                    h_buf: vec![0.0; h],
                    hc_norm_buf: vec![0.0; h],
                    hc_norm_rot_buf: vec![0.0; h],
                    hc_down_buf: vec![0.0; 16],
                    hc_down_rot_buf: vec![0.0; 16],
                    hc_inject_buf: vec![0.0; 1],
                    mixed_buf: vec![0.0; h],
                    mixed_rot_buf: vec![0.0; h],
                    sub_out_buf: vec![0.0; h],
                    cos_buf: vec![0.0; rope_half],
                    sin_buf: vec![0.0; rope_half],
                    cos_g_buf: vec![0.0; rope_half],
                    sin_g_buf: vec![0.0; rope_half],
                    ple_emb_buf: vec![0.0; 16],
                    ple_row_buf: vec![0; (cfg.ngram_size - 1) * cfg.heads_per_ngram],
                    ple_prefetched_layer: None,
                    ple_key_raw_buf: vec![0.0; h],
                    ple_key_norm_buf: vec![0.0; h],
                    ple_query_norm_buf: vec![0.0; h],
                    ple_val_buf: vec![0.0; h],
                    ple_gated_buf: vec![0.0; h],
                    ple_conv_in_buf: vec![0.0; h],
                    gdn_qkv_buf: vec![0.0; 96],
                    gdn_z_buf: vec![0.0; 32],
                    gdn_b_buf: vec![0.0; 2],
                    gdn_a_buf: vec![0.0; 2],
                    gdn_heads_out_buf: vec![0.0; 32],
                    gdn_out_rot_buf: vec![0.0; 32],
                    qsa_qg_buf: vec![0.0; o_in * 2],
                    qsa_q_buf: vec![0.0; o_in],
                    qsa_gate_buf: vec![0.0; o_in],
                    qsa_k_buf: vec![0.0; KV_OUT],
                    qsa_v_buf: vec![0.0; KV_OUT],
                    qsa_iqk_buf: vec![0.0; i_qk_out],
                    qsa_iq_buf: vec![0.0; cfg.indexer_n_heads * i_hd],
                    qsa_k_mean_buf: vec![0.0; i_hd],
                    qsa_k_comp_buf: vec![0.0; i_hd],
                    qsa_scores_buf: Vec::new(),
                    qsa_sel_pos_buf: Vec::new(),
                    qsa_attn_scores_buf: Vec::new(),
                    qsa_attn_out_buf: vec![0.0; o_in],
                    qsa_out_rot_buf: vec![0.0; o_in],
                    qsa_split_m: Vec::new(),
                    qsa_split_l: Vec::new(),
                    qsa_split_acc: Vec::new(),
                    moe_router_buf: vec![0.0; 2],
                    moe_topk_buf: Vec::new(),
                    moe_sh_gate_buf: vec![0.0; 32],
                    moe_sh_gate_rot_buf: vec![0.0; 32],
                    moe_sh_up_buf: vec![0.0; 32],
                    moe_sh_out_buf: vec![0.0; h],
                    moe_exp_gu_buf: vec![0.0; 64],
                    moe_exp_out_buf: vec![0.0; h],
                    moe_x_act: QuantAct16::new(),
                },
                spec_scratch: None,
            }
        };

        let n_tok = 11usize; // crosses 8192 (page 127 -> 128) and compress_ratio=16 boundary!
        let xs: Vec<f32> = (0..n_tok * h).map(|_| next() * 0.4).collect();
        let mut c_seq = make_8k_cache();
        let mut out_seq = Vec::with_capacity(n_tok * h);
        for t in 0..n_tok {
            let pos = BASE_8K + t;
            c_seq.scratch.mixed_buf.copy_from_slice(&xs[t * h..(t + 1) * h]);
            compute_rope_cos_sin(
                pos,
                &rope_inv_freq,
                &mut c_seq.scratch.cos_buf,
                &mut c_seq.scratch.sin_buf,
            );
            step_qsa(
                &cfg,
                &rope_inv_freq,
                &qsa,
                pos,
                &mut c_seq.attn_states[0],
                &mut c_seq.scratch,
            );
            out_seq.extend_from_slice(&c_seq.scratch.sub_out_buf);
            c_seq.pos += 1;
        }

        let mut c_bat = make_8k_cache();
        let mut bs = BatchScratch::new(&cfg, n_tok, rope_half);
        bs.mixed_all[..n_tok * h].copy_from_slice(&xs);
        for t in 0..n_tok {
            compute_rope_cos_sin(
                BASE_8K + t,
                &rope_inv_freq,
                &mut bs.cos_all[t * rope_half..(t + 1) * rope_half],
                &mut bs.sin_all[t * rope_half..(t + 1) * rope_half],
            );
        }
        let dummy_toks = vec![1u32; n_tok];
        let mut slots = [SpecSlotForwardItem {
            cache: &mut c_bat,
            tokens: &dummy_toks,
            logits_start: 0,
            spec_stash: None,
        }];
        step_qsa_multi(&cfg, &rope_inv_freq, &qsa, 0, &mut slots, &[(0, n_tok)], n_tok, &mut bs);
        let max_d = out_seq
            .iter()
            .zip(&bs.sub_out_all[..n_tok * h])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_d < 1e-5, "step_qsa_multi vs step_qsa at 8190..8201: max_diff={max_d}");
    }

    #[test]
    fn dispatch_profile_scales_with_checkpoint_and_topology() {
        let mut cfg = make_test_moe_config(256, 8, 2048, 512, 512);
        cfg.linear_num_value_heads = 32;
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        let l3_96m = 96 * 1024 * 1024;
        let l3_32m = 32 * 1024 * 1024;

        // Full 40L Qwen4-35B-A3B: 30 GDN (60 MiB/slot), 10 QSA, E=256.
        let full_exp = vec![256usize; 40];
        let full = ModelDispatchProfile::compute(&cfg, &full_exp, 30, 10, 16, true, l3_96m, l3_32m);
        assert_eq!(full.gdn_state_bytes_per_slot, 60 * 1024 * 1024);
        assert_eq!(full.vcache_ccd0_max_slots, 1);
        assert_eq!(full.vcache_split_max_slots, 2);
        assert_eq!(full.min_num_experts, 256);
        assert_eq!(full.max_num_experts, 256);
        assert!((full.avg_num_experts - 256.0).abs() < 1e-6);
        assert!(full.recommended_batch_slots >= 60);

        // Pruned drop12_pareto64: 21 GDN (42 MiB/slot), 7 QSA, E=32..128 (avg 64).
        let pareto64_exp = [
            80, 64, 48, 32, 32, 32, 32, 48, 64, 32, 32, 48, 32, 64, 128, 48, 48, 32, 128, 48, 80,
            80, 96, 80, 64, 64, 96, 48, 80, 64, 64, 48, 64, 80, 80, 80, 64, 64, 96, 96,
        ];
        let pruned =
            ModelDispatchProfile::compute(&cfg, &pareto64_exp, 21, 7, 16, true, l3_96m, l3_32m);
        assert_eq!(pruned.gdn_state_bytes_per_slot, 42 * 1024 * 1024);
        assert_eq!(pruned.vcache_ccd0_max_slots, 2);
        assert_eq!(pruned.vcache_split_max_slots, 3);
        assert_eq!(pruned.min_num_experts, 32);
        assert_eq!(pruned.max_num_experts, 128);
        assert!((pruned.avg_num_experts - 64.0).abs() < 1e-6);
        assert!(pruned.recommended_batch_slots < full.recommended_batch_slots);
        assert!(pruned.recommended_batch_slots <= 32);

        // Non-V-Cache topology disables CCD pinning completely.
        let no_vc = ModelDispatchProfile::compute(&cfg, &pareto64_exp, 21, 7, 16, false, l3_32m, l3_32m);
        assert_eq!(no_vc.vcache_ccd0_max_slots, 0);
        assert_eq!(no_vc.vcache_split_max_slots, 0);
    }

    #[test]
    fn moe_layer_policy_scales_with_experts_and_threads() {
        // Wave-balance checks at 16 threads.
        assert!(!is_fused_moe_balanced(31, 16));
        assert!(is_fused_moe_balanced(32, 16));
        assert!(!is_fused_moe_balanced(33, 16));
        assert!(is_fused_moe_balanced(39, 16));
        assert!(is_fused_moe_balanced(48, 16));
        assert!(is_fused_moe_balanced(1, 1));

        for &nt in &[8usize, 16] {
            for &e in &[256usize, 128, 80, 64, 48, 32] {
                let pol = MoeLayerPolicy::for_layer(e, 8, nt);
                assert!(
                    pol.min_t_len_for_fused >= 1 && pol.min_t_len_for_fused <= 256,
                    "nt={nt} E={e}: unexpected min_t_len_for_fused={}",
                    pol.min_t_len_for_fused
                );
                let expected_tasks = |t: usize| {
                    let e_exp = expected_active_experts(e, 8, t);
                    let mean_tok = (t * 8) as f64 / e as f64;
                    let exp_chunks_per_active = if mean_tok <= 12.0 {
                        1.0
                    } else {
                        (mean_tok / FUSED_MOE_MAX_TOK_PER_TASK as f64 + 0.5).max(1.0)
                    };
                    t.div_ceil(FUSED_MOE_MAX_TOK_PER_TASK)
                        + (e_exp * exp_chunks_per_active).round() as usize
                };
                assert!(is_fused_moe_balanced(
                    expected_tasks(pol.min_t_len_for_fused),
                    nt
                ));
                if pol.min_t_len_for_fused > 1 {
                    assert!(!is_fused_moe_balanced(
                        expected_tasks(pol.min_t_len_for_fused - 1),
                        nt
                    ));
                }
            }
            if nt >= 16 {
                assert!(
                    MoeLayerPolicy::for_layer(32, 8, nt).min_t_len_for_fused
                        > MoeLayerPolicy::for_layer(256, 8, nt).min_t_len_for_fused
                );
            } else {
                assert!(
                    MoeLayerPolicy::for_layer(32, 8, nt).min_t_len_for_fused
                        >= MoeLayerPolicy::for_layer(256, 8, nt).min_t_len_for_fused
                );
            }
        }
        // Smaller thread pool unlocks fused MoE earlier than 16 threads.
        let p8 = MoeLayerPolicy::for_layer(64, 8, 8);
        let p16 = MoeLayerPolicy::for_layer(64, 8, 16);
        assert!(p8.min_t_len_for_fused < p16.min_t_len_for_fused);
    }

    #[test]
    fn moe_batch_matches_reference_on_pruned_e32_and_e48_at_b9_and_b64() {
        let mut seed = 0x51_dead_beef_0042_u64;
        let k_exp = 8usize;
        let h = 128usize;
        let i_moe = 64usize;
        let i_sh = 64usize;

        for &(n_exp, batches) in &[(32usize, &[9usize, 64][..]), (48usize, &[9usize][..])] {
            let cfg = make_test_moe_config(n_exp, k_exp, h, i_moe, i_sh);
            let mut gate_bytes = Vec::with_capacity(n_exp * h * 2);
            for _ in 0..n_exp * h {
                let bits = crate::ops::f32_to_bf16(test_lcg(&mut seed) * 0.35);
                gate_bytes.extend_from_slice(&bits.to_le_bytes());
            }
            let mut sh_gate_vec_bytes = Vec::with_capacity(h * 2);
            for _ in 0..h {
                let bits = crate::ops::f32_to_bf16(test_lcg(&mut seed) * 0.25);
                sh_gate_vec_bytes.extend_from_slice(&bits.to_le_bytes());
            }
            let moe_w8 = MoeWeights {
                num_experts: n_exp,
                policy: MoeLayerPolicy::for_layer(n_exp, k_exp, 16),
                gate: LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
                    gate_bytes,
                    vec![n_exp, h],
                )),
                experts_gate_up: make_w8_experts(n_exp, 2 * i_moe, h, &mut seed, 0.0012),
                experts_down: make_w8_experts(n_exp, h, i_moe, &mut seed, 0.0012),
                shared_gate: make_w8_linear(i_sh, h, &mut seed, 0.0012),
                shared_up: make_w8_linear(i_sh, h, &mut seed, 0.0012),
                shared_down: make_w8_linear(h, i_sh, &mut seed, 0.0012),
                shared_expert_gate: Bf16Tensor::from_bytes_for_test(sh_gate_vec_bytes, vec![1, h]),
            };
            let mut bs = BatchScratch::new(&cfg, 64, 16);
            for &b_sz in batches {
                let x_all: Vec<f32> = (0..b_sz * h).map(|_| test_lcg(&mut seed)).collect();
                let expected = step_moe_reference_per_token(&cfg, &moe_w8, &x_all, b_sz);
                bs.mixed_all[..b_sz * h].copy_from_slice(&x_all);
                step_moe_batch(
                    &cfg,
                    &moe_w8,
                    b_sz,
                    &mut bs,
                    BatchMoeRouting::Uniform(MoeRoutingConfig::default()),
                );
                let max_diff = expected
                    .iter()
                    .zip(&bs.sub_out_all[..b_sz * h])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-5,
                    "pruned E={n_exp} B={b_sz} max_diff={max_diff} (expected < 1e-5)"
                );
            }
        }
    }

    fn step_moe_reference_token_alpha(
        cfg: &Qwen4Config,
        moe: &MoeWeights,
        x_all: &[f32],
        t_len: usize,
        tok_routing: &[MoeRoutingConfig],
        renorm_over_r: bool,
    ) -> Vec<f32> {
        let h = cfg.hidden_size;
        let i_sh = cfg.shared_expert_intermediate_size;
        let i_moe = cfg.moe_intermediate_size;
        let n_exp = moe.num_experts;
        let k_exp = cfg.num_experts_per_tok;
        let mut out_all = vec![0.0_f32; t_len * h];
        let mut router = vec![0.0_f32; n_exp];
        let mut sh_gate = vec![0.0_f32; i_sh];
        let mut sh_up = vec![0.0_f32; i_sh];
        let mut sh_mid = vec![0.0_f32; i_sh];
        let mut sh_out = vec![0.0_f32; h];
        let mut exp_gu = vec![0.0_f32; 2 * i_moe];
        let mut exp_mid = vec![0.0_f32; i_moe];
        let mut exp_out = vec![0.0_f32; h];
        let mut topk: Vec<(usize, f32)> = Vec::with_capacity(k_exp);

        for t in 0..t_len {
            let x = &x_all[t * h..(t + 1) * h];
            moe.gate.matvec(x, &mut router);
            softmax_in_place(&mut router);

            // Sort all experts descending (tie-break lower index first) and take top k_exp.
            let mut all_exp: Vec<(usize, f32)> = router.iter().copied().enumerate().collect();
            all_exp.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            topk.clear();
            topk.extend_from_slice(&all_exp[..k_exp]);

            let full_k_denom: f32 = topk.iter().map(|&(_, w)| w).sum();
            let routing = tok_routing[t];
            let max_r = routing.active_experts.unwrap_or(k_exp).min(k_exp);
            let r = if let Some(tau) = routing.expert_mass_threshold {
                let min_r = routing.min_active_experts.unwrap_or(1).min(max_r);
                let mut cum = 0.0_f32;
                let mut chosen = max_r;
                for (i, &(_, w)) in topk[..max_r].iter().enumerate() {
                    cum += w;
                    if i + 1 >= min_r && cum >= tau * full_k_denom {
                        chosen = i + 1;
                        break;
                    }
                }
                chosen
            } else {
                max_r
            };
            topk.truncate(r);
            if cfg.norm_topk_prob {
                let denom = if renorm_over_r {
                    topk.iter().map(|&(_, w)| w).sum::<f32>()
                } else {
                    full_k_denom
                };
                let inv = denom.recip();
                for &mut (_, ref mut w) in &mut topk {
                    *w *= inv;
                }
            }

            moe.shared_gate.matvec(x, &mut sh_gate);
            moe.shared_up.matvec(x, &mut sh_up);
            swiglu_slice(&sh_gate, &sh_up, &mut sh_mid);
            moe.shared_down.matvec(&sh_mid, &mut sh_out);
            let sh_scale = sigmoid(dot_bf16_f32(moe.shared_expert_gate.bytes(), x));

            let dst = &mut out_all[t * h..(t + 1) * h];
            for d in 0..h {
                dst[d] = sh_out[d] * sh_scale;
            }
            for &(exp_idx, weight) in &topk {
                moe.experts_gate_up.matvec_expert_seq(exp_idx, x, &mut exp_gu);
                swiglu_slice(&exp_gu[..i_moe], &exp_gu[i_moe..], &mut exp_mid);
                moe.experts_down.matvec_expert_seq(exp_idx, &exp_mid, &mut exp_out);
                for d in 0..h {
                    dst[d] += weight * exp_out[d];
                }
            }
        }
        out_all
    }

    #[test]
    fn route_topk_token_alpha_math_and_dynamic_threshold() {
        let mut out = Vec::new();
        // Top-8 probs: [0.20, 0.16, 0.12, 0.10, 0.08, 0.06, 0.04, 0.04] -> sum = 0.80.
        let probs = [0.02, 0.20, 0.04, 0.16, 0.01, 0.12, 0.06, 0.10, 0.04, 0.08];
        let k_exp = 8usize;
        let full_denom = 0.20 + 0.16 + 0.12 + 0.10 + 0.08 + 0.06 + 0.04 + 0.04;

        // Default and explicit r == k match identically and sum to 1.0.
        let def = MoeRoutingConfig::default();
        route_topk_token_alpha(&probs, k_exp, true, def, &mut out);
        let sum_def: f32 = out.iter().map(|&(_, w)| w).sum();
        assert_eq!(out.len(), k_exp);
        assert!((sum_def - 1.0).abs() < 1e-6);

        let mut out_k = Vec::new();
        route_topk_token_alpha(
            &probs,
            k_exp,
            true,
            MoeRoutingConfig {
                active_experts: Some(k_exp),
                ..def
            },
            &mut out_k,
        );
        assert_eq!(out_k, out);

        // r < k divides by full-k denom, so weights sum strictly to < 1.0.
        for r in [1usize, 2, 4] {
            route_topk_token_alpha(
                &probs,
                k_exp,
                true,
                MoeRoutingConfig {
                    active_experts: Some(r),
                    ..def
                },
                &mut out,
            );
            assert_eq!(out.len(), r);
            let exp_sum = out_k[..r].iter().map(|&(_, w)| w).sum::<f32>();
            let got_sum = out.iter().map(|&(_, w)| w).sum::<f32>();
            assert!((got_sum - exp_sum).abs() < 1e-6);
            assert!(got_sum < 1.0, "token-alpha weights for r={r} must sum to < 1.0, got {got_sum}");
            for i in 0..r {
                assert_eq!(out[i].0, out_k[i].0);
                assert!((out[i].1 - out_k[i].1).abs() < 1e-6);
                assert!((out[i].1 - probs[out[i].0] / full_denom).abs() < 1e-6);
            }
        }

        // norm_topk_prob = false preserves raw probabilities while threshold still uses full-k denom.
        route_topk_token_alpha(
            &probs,
            k_exp,
            false,
            MoeRoutingConfig {
                active_experts: None,
                expert_mass_threshold: Some(0.55), // 0.55 * 0.80 = 0.44 -> 0.20 + 0.16 + 0.12 = 0.48 (r=3)
                min_active_experts: None,
            },
            &mut out,
        );
        assert_eq!(out.len(), 3);
        assert!((out[0].1 - 0.20).abs() < 1e-6);
        assert!((out[1].1 - 0.16).abs() < 1e-6);
        assert!((out[2].1 - 0.12).abs() < 1e-6);

        // Dynamic threshold chooses smaller r on peaked distribution and larger r on flat distribution.
        let peaked = [0.70, 0.05, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01, 0.0, 0.0];
        let flat = [0.10; 10];
        let dyn_cfg = MoeRoutingConfig {
            active_experts: Some(6),
            expert_mass_threshold: Some(0.70),
            min_active_experts: Some(2),
        };
        route_topk_token_alpha(&peaked, k_exp, true, dyn_cfg, &mut out);
        assert_eq!(out.len(), 2, "min_active_experts floor must hold on peaked distribution");
        let peaked_sum: f32 = out.iter().map(|&(_, w)| w).sum();
        assert!(peaked_sum < 1.0);

        route_topk_token_alpha(&flat, k_exp, true, dyn_cfg, &mut out);
        assert_eq!(out.len(), 6, "active_experts cap must hold on flat distribution");
        // Tie-break selects lower indices first.
        let flat_ids: Vec<usize> = out.iter().map(|&(idx, _)| idx).collect();
        assert_eq!(flat_ids, vec![0, 1, 2, 3, 4, 5]);
        let flat_sum: f32 = out.iter().map(|&(_, w)| w).sum();
        assert!((flat_sum - 0.75).abs() < 1e-6);
    }

    #[test]
    fn moe_token_alpha_reduction_matches_full_k_denom_reference_bf16_and_w8r16() {
        let mut seed = 0x77_abcd_1234_9999_u64;
        let n_exp = 64usize;
        let k_exp = 8usize;
        let h = 128usize;
        let i_moe = 64usize;
        let i_sh = 64usize;

        let mut gate_bytes = Vec::with_capacity(n_exp * h * 2);
        for e in 0..n_exp {
            for c in 0..h {
                let mut v = test_lcg(&mut seed) * 0.35;
                if e == 0 && c == 0 {
                    v = 3.5;
                }
                gate_bytes.extend_from_slice(&crate::ops::f32_to_bf16(v).to_le_bytes());
            }
        }
        let mut sh_gate_vec_bytes = Vec::with_capacity(h * 2);
        for _ in 0..h {
            sh_gate_vec_bytes
                .extend_from_slice(&crate::ops::f32_to_bf16(test_lcg(&mut seed) * 0.25).to_le_bytes());
        }
        let moe_bf16 = MoeWeights {
            num_experts: n_exp,
            policy: MoeLayerPolicy::for_layer(n_exp, k_exp, 16),
            gate: LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
                gate_bytes.clone(),
                vec![n_exp, h],
            )),
            experts_gate_up: make_bf16_experts(n_exp, 2 * i_moe, h, &mut seed, 0.15),
            experts_down: make_bf16_experts(n_exp, h, i_moe, &mut seed, 0.15),
            shared_gate: make_bf16_linear(i_sh, h, &mut seed, 0.15),
            shared_up: make_bf16_linear(i_sh, h, &mut seed, 0.15),
            shared_down: make_bf16_linear(h, i_sh, &mut seed, 0.15),
            shared_expert_gate: Bf16Tensor::from_bytes_for_test(
                sh_gate_vec_bytes.clone(),
                vec![1, h],
            ),
        };
        let moe_w8 = MoeWeights {
            num_experts: n_exp,
            policy: MoeLayerPolicy::for_layer(n_exp, k_exp, 16),
            gate: LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(
                gate_bytes,
                vec![n_exp, h],
            )),
            experts_gate_up: make_w8_experts(n_exp, 2 * i_moe, h, &mut seed, 0.0012),
            experts_down: make_w8_experts(n_exp, h, i_moe, &mut seed, 0.0012),
            shared_gate: make_w8_linear(i_sh, h, &mut seed, 0.0012),
            shared_up: make_w8_linear(i_sh, h, &mut seed, 0.0012),
            shared_down: make_w8_linear(h, i_sh, &mut seed, 0.0012),
            shared_expert_gate: Bf16Tensor::from_bytes_for_test(sh_gate_vec_bytes, vec![1, h]),
        };

        let def = MoeRoutingConfig::default();
        let full_k = MoeRoutingConfig {
            active_experts: Some(k_exp),
            ..def
        };
        let policies = [
            full_k,
            MoeRoutingConfig {
                active_experts: Some(1),
                ..def
            },
            MoeRoutingConfig {
                active_experts: Some(3),
                ..def
            },
            MoeRoutingConfig {
                active_experts: Some(5),
                ..def
            },
            MoeRoutingConfig {
                active_experts: None,
                expert_mass_threshold: Some(0.55),
                min_active_experts: None,
            },
            MoeRoutingConfig {
                active_experts: Some(6),
                expert_mass_threshold: Some(0.60),
                min_active_experts: Some(2),
            },
        ];

        for norm_topk_prob in [true, false] {
            let mut cfg = make_test_moe_config(n_exp, k_exp, h, i_moe, i_sh);
            cfg.norm_topk_prob = norm_topk_prob;
            let mut scratch = make_test_scratch(&cfg);
            let mut bs = BatchScratch::new(&cfg, 64, 16);

            for (label, moe) in [("BF16", &moe_bf16), ("W8R16", &moe_w8)] {
                for &b_sz in &[1usize, 4, 32, 64] {
                    let mut x_all: Vec<f32> = (0..b_sz * h).map(|_| test_lcg(&mut seed)).collect();
                    for t in 0..b_sz {
                        x_all[t * h] = if t % 2 == 0 { 1.5 } else { -0.5 };
                    }

                    // Baseline (all None) vs active_experts == Some(k) must be bit-for-bit identical.
                    let baseline = if b_sz == 1 {
                        scratch.mixed_buf.copy_from_slice(&x_all);
                        step_moe(&cfg, 0, moe, &mut scratch, None, def);
                        scratch.sub_out_buf.clone()
                    } else {
                        bs.mixed_all[..b_sz * h].copy_from_slice(&x_all);
                        step_moe_batch(&cfg, moe, b_sz, &mut bs, BatchMoeRouting::Uniform(def));
                        bs.sub_out_all[..b_sz * h].to_vec()
                    };

                    for &policy in &policies {
                        let got = if b_sz == 1 {
                            scratch.mixed_buf.copy_from_slice(&x_all);
                            step_moe(&cfg, 0, moe, &mut scratch, None, policy);
                            scratch.sub_out_buf.clone()
                        } else {
                            bs.mixed_all[..b_sz * h].copy_from_slice(&x_all);
                            step_moe_batch(
                                &cfg,
                                moe,
                                b_sz,
                                &mut bs,
                                BatchMoeRouting::Uniform(policy),
                            );
                            bs.sub_out_all[..b_sz * h].to_vec()
                        };
                        if policy == full_k {
                            assert_eq!(got, baseline, "{label} norm={norm_topk_prob} B={b_sz} r==k must be bit-exact");
                        }
                        let tok_r = vec![policy; b_sz];
                        let ref_out = step_moe_reference_token_alpha(
                            &cfg, moe, &x_all, b_sz, &tok_r, false,
                        );
                        let max_diff = ref_out
                            .iter()
                            .zip(&got)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f32, f32::max);
                        assert!(
                            max_diff < 1e-5,
                            "{label} norm={norm_topk_prob} B={b_sz} policy={policy:?} max_diff={max_diff}"
                        );
                        if norm_topk_prob
                            && policy.expert_mass_threshold.is_none()
                            && policy.active_experts.is_some_and(|r| r < k_exp)
                        {
                            let wrong_ref = step_moe_reference_token_alpha(
                                &cfg, moe, &x_all, b_sz, &tok_r, true,
                            );
                            let wrong_diff = wrong_ref
                                .iter()
                                .zip(&got)
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f32, f32::max);
                            assert!(
                                wrong_diff > 1e-3,
                                "{label} B={b_sz} policy={policy:?} unexpectedly matched renormalized-over-r reference (diff={wrong_diff})"
                            );
                        }
                    }

                    // Heterogeneous per-token routing via ScratchPerToken.
                    if b_sz >= 4 {
                        let het_routing: Vec<MoeRoutingConfig> = (0..b_sz)
                            .map(|t| policies[t % policies.len()])
                            .collect();
                        bs.mixed_all[..b_sz * h].copy_from_slice(&x_all);
                        bs.moe_tok_routing[..b_sz].copy_from_slice(&het_routing);
                        step_moe_batch(
                            &cfg,
                            moe,
                            b_sz,
                            &mut bs,
                            BatchMoeRouting::ScratchPerToken,
                        );
                        let ref_het = step_moe_reference_token_alpha(
                            &cfg,
                            moe,
                            &x_all,
                            b_sz,
                            &het_routing,
                            false,
                        );
                        let max_diff = ref_het
                            .iter()
                            .zip(&bs.sub_out_all[..b_sz * h])
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f32, f32::max);
                        assert!(
                            max_diff < 1e-5,
                            "{label} norm={norm_topk_prob} B={b_sz} heterogeneous max_diff={max_diff}"
                        );
                    }
                }
            }
        }
    }
}
