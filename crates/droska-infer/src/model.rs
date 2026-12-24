use std::cell::RefCell;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;

use crate::pool;

thread_local! {
    static QSA_SCORES_TLS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

use crate::config::{GenerationConfig, LayerType, Qwen4Config};
use crate::error::InferError;
use crate::hebbian::HebbianDownAdapter;
use crate::ops::{
    apply_partial_rope_in_place, axpy_bf16_f32, axpy_f16_f32, compute_rope_cos_sin,
    compute_rope_inv_freq, decode_bf16_slice, dot_bf16_f32, dot_f16_f32, f32_slice_to_f16,
    f32_to_f16, l2norm_in_place, matvec_bf16, rmsnorm_gated_in_place, rmsnorm_one_centered,
    sigmoid, sigmoid_slice_in_place, silu, silu_slice_in_place, softmax_in_place, softplus,
    swiglu_in_place, swiglu_slice,
};
use crate::quant::{
    ExpertWeight, FWHT_REG_D4_SUPER_BLOCK, FWHT_W4_GROUP, FwhtRegD4Codebook, LinearWeight,
    W8_GROUP, decode_row_w8_g64, fwht_f32, fwht_f32_in_place, fwht_reg_d4_row_bytes,
    fwht_w4_row_bytes, matmat_bf16, matmat_experts_indexed_par, matmat_experts_par,
    matmat_fused_par, matvec_experts_par, matvec_fused_par, w8_row_bytes,
};
use crate::safetensors::{Bf16Tensor, SafetensorsStore};

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

// SAFETY: Callers partition output buffers into strictly disjoint index ranges across worker tasks.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

struct HyperConnectionWeights {
    hc_norm: Vec<f32>,
    down: LinearWeight,
    up: LinearWeight,
    inject: Option<Bf16Tensor>,
}

struct PleWeights {
    key_proj: Bf16Tensor,
    value_proj: Bf16Tensor,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
    layer_multipliers: Vec<i64>,
    ngram_heads_offsets: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    ngram_shards: Vec<Bf16Tensor>,
    rows_per_shard: usize,
    head_dim: usize,
}

struct GatedDeltaNetWeights {
    in_proj_qkv: LinearWeight,
    in_proj_z: LinearWeight,
    in_proj_b: LinearWeight,
    in_proj_a: LinearWeight,
    conv1d: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out_proj: LinearWeight,
}

struct QsaWeights {
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    o_proj: LinearWeight,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    index_qk_proj: LinearWeight,
    index_q_norm: Vec<f32>,
    index_k_norm: Vec<f32>,
}

struct MoeWeights {
    num_experts: usize,
    gate: LinearWeight,
    experts_gate_up: ExpertWeight,
    experts_down: ExpertWeight,
    shared_gate: LinearWeight,
    shared_up: LinearWeight,
    shared_down: LinearWeight,
    shared_expert_gate: Bf16Tensor,
}

enum LayerAttn {
    Linear(GatedDeltaNetWeights),
    Full(QsaWeights),
    None,
}

struct DecoderLayerWeights {
    ple: Option<PleWeights>,
    attn_hc: Option<HyperConnectionWeights>,
    attn: LayerAttn,
    mlp_hc: HyperConnectionWeights,
    mlp: MoeWeights,
}

/// CPU inference model for Qwen4-MoE with zero-copy mmap weights.
pub struct Qwen4Model {
    pub config: Qwen4Config,
    pub gen_config: GenerationConfig,
    embed_tokens: Bf16Tensor,
    layers: Vec<DecoderLayerWeights>,
    final_hc: HyperConnectionWeights,
    lm_head: LinearWeight,
    kept_ids: Option<Vec<u32>>,
    global_to_local: Option<Vec<u32>>,
    rope_inv_freq: Vec<f32>,
}

const PLE_CACHE_SLOTS: usize = 4096;

struct PleRowCache {
    tags: Vec<usize>,
    data: Vec<f32>,
    head_dim: usize,
}

impl PleRowCache {
    fn new(head_dim: usize) -> Self {
        Self {
            tags: vec![usize::MAX; PLE_CACHE_SLOTS],
            data: vec![0.0; PLE_CACHE_SLOTS * head_dim],
            head_dim,
        }
    }

    fn reset(&mut self) {
        self.tags.fill(usize::MAX);
    }

    #[inline]
    fn get_or_decode(&mut self, global_row: usize, row_bytes: &[u8], dst: &mut [f32]) {
        let slot = global_row & (PLE_CACHE_SLOTS - 1);
        let base = slot * self.head_dim;
        if self.tags[slot] == global_row {
            dst.copy_from_slice(&self.data[base..base + self.head_dim]);
        } else {
            decode_bf16_slice(row_bytes, dst);
            self.data[base..base + self.head_dim].copy_from_slice(dst);
            self.tags[slot] = global_row;
        }
    }
}

struct PleState {
    hist: Vec<u32>,
    hist_len: usize,
    conv_state: Vec<f32>,
    row_cache: PleRowCache,
}

enum AttnState {
    Linear {
        conv_state: Vec<f32>,
        recurrent_state: Vec<f32>,
    },
    Full {
        k_cache: Vec<u16>,
        v_cache: Vec<u16>,
        compressed_k: Vec<f32>,
        tail_k: Vec<f32>,
        tail_len: usize,
        tail_start_pos: usize,
    },
    None,
}

struct Scratch {
    h_buf: Vec<f32>,
    h_next_buf: Vec<f32>,
    hc_norm_buf: Vec<f32>,
    hc_norm_rot_buf: Vec<f32>,
    hc_down_buf: Vec<f32>,
    hc_down_rot_buf: Vec<f32>,
    hc_up_buf: Vec<f32>,
    hc_inject_buf: Vec<f32>,
    mixed_buf: Vec<f32>,
    mixed_rot_buf: Vec<f32>,
    sub_out_buf: Vec<f32>,
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    cos_g_buf: Vec<f32>,
    sin_g_buf: Vec<f32>,
    ple_emb_buf: Vec<f32>,
    ple_key_raw_buf: Vec<f32>,
    ple_key_norm_buf: Vec<f32>,
    ple_query_norm_buf: Vec<f32>,
    ple_val_buf: Vec<f32>,
    ple_gated_buf: Vec<f32>,
    ple_conv_in_buf: Vec<f32>,
    ple_conv_out_buf: Vec<f32>,
    gdn_qkv_buf: Vec<f32>,
    gdn_z_buf: Vec<f32>,
    gdn_b_buf: Vec<f32>,
    gdn_a_buf: Vec<f32>,
    gdn_heads_out_buf: Vec<f32>,
    gdn_out_rot_buf: Vec<f32>,
    qsa_qg_buf: Vec<f32>,
    qsa_q_buf: Vec<f32>,
    qsa_gate_buf: Vec<f32>,
    qsa_k_buf: Vec<f32>,
    qsa_v_buf: Vec<f32>,
    qsa_iqk_buf: Vec<f32>,
    qsa_iq_buf: Vec<f32>,
    qsa_k_mean_buf: Vec<f32>,
    qsa_k_comp_buf: Vec<f32>,
    qsa_scores_buf: Vec<(f32, usize)>,
    qsa_sel_pos_buf: Vec<usize>,
    qsa_attn_scores_buf: Vec<f32>,
    qsa_attn_out_buf: Vec<f32>,
    qsa_out_rot_buf: Vec<f32>,
    moe_router_buf: Vec<f32>,
    moe_topk_buf: Vec<(usize, f32)>,
    moe_sh_gate_buf: Vec<f32>,
    moe_sh_gate_rot_buf: Vec<f32>,
    moe_sh_up_buf: Vec<f32>,
    moe_sh_out_buf: Vec<f32>,
    moe_exp_gu_buf: Vec<f32>,
    moe_exp_out_buf: Vec<f32>,
}

struct PleCheckpoint {
    hist: Vec<u32>,
    hist_len: usize,
    conv_state: Vec<f32>,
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
}

/// Incremental decode cache and reusable per-step scratch buffers.
pub struct DecodeCache {
    pos: usize,
    fed_tokens: Vec<u32>,
    ple_states: Vec<Option<PleState>>,
    attn_states: Vec<AttnState>,
    scratch: Scratch,
    spec_scratch: Option<BatchScratch>,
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
                    write_f32_slice(&mut w, &ple.conv_state)?;
                }
            }
        }

        write_u64(&mut w, self.attn_states.len() as u64)?;
        for attn in &self.attn_states {
            match attn {
                AttnState::Linear {
                    conv_state,
                    recurrent_state,
                } => {
                    w.write_all(&[0u8])?;
                    write_f32_slice(&mut w, conv_state)?;
                    write_f32_slice(&mut w, recurrent_state)?;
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
                    write_u16_slice(&mut w, k_cache)?;
                    write_u16_slice(&mut w, v_cache)?;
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
            ple.row_cache.reset();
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
                    } else {
                        *dst = Some(PleCheckpoint {
                            hist: ple.hist.clone(),
                            hist_len: ple.hist_len,
                            conv_state: ple.conv_state.clone(),
                        });
                    }
                }
            }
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
                        *k_len = k_cache.len();
                        *v_len = v_cache.len();
                        *compressed_k_len = compressed_k.len();
                        dst_tail.clone_from(tail_k);
                        *dst_tail_len = *tail_len;
                        *dst_tail_start = *tail_start_pos;
                    } else {
                        *dst = AttnCheckpoint::Full {
                            k_len: k_cache.len(),
                            v_len: v_cache.len(),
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
            }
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
                    k_cache.truncate(*k_len);
                    v_cache.truncate(*v_len);
                    compressed_k.truncate(*compressed_k_len);
                    tail_k.clone_from(src_tail);
                    *tail_len = *src_tail_len;
                    *tail_start_pos = *src_tail_start;
                }
                (AttnState::None, AttnCheckpoint::None) => {}
                _ => unreachable!("checkpoint layer type mismatch"),
            }
        });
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
            }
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
                    k_cache.truncate(*k_len);
                    v_cache.truncate(*v_len);
                    compressed_k.truncate(*compressed_k_len);
                    std::mem::swap(tail_k, src_tail);
                    *tail_len = *src_tail_len;
                    *tail_start_pos = *src_tail_start;
                }
                (AttnState::None, AttnCheckpoint::None) => {}
                _ => unreachable!("checkpoint layer type mismatch"),
            }
        }
    }
}

fn load_linear_weight(
    store: &SafetensorsStore,
    name: &str,
    rows: usize,
    cols: usize,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
) -> Result<LinearWeight, InferError> {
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
    if store.contains(&w8_name) {
        if !cols.is_multiple_of(W8_GROUP) {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {w8_name}: cols={cols} must be a multiple of {W8_GROUP}"
            )));
        }
        let data = store.u8_tensor(&w8_name, &[rows, w8_row_bytes(cols)])?;
        return Ok(LinearWeight::from_w8_g64(data, rows, cols));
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

fn load_expert_weight(
    store: &SafetensorsStore,
    name: &str,
    num_experts: usize,
    rows: usize,
    cols: usize,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
) -> Result<ExpertWeight, InferError> {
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
    if store.contains(&w8_name) {
        if !cols.is_multiple_of(W8_GROUP) {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {w8_name}: cols={cols} must be a multiple of {W8_GROUP}"
            )));
        }
        let data = store.u8_tensor(&w8_name, &[num_experts, rows, w8_row_bytes(cols)])?;
        return Ok(ExpertWeight::from_w8_g64(data, num_experts, rows, cols));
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

fn load_hc_weights(
    store: &SafetensorsStore,
    prefix: &str,
    cfg: &Qwen4Config,
    use_combine: bool,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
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
    )?;
    let up = load_linear_weight(
        store,
        &format!("{prefix}.input_mix_weight_up.weight"),
        hc_hidden,
        cfg.hc_lowrank,
        reg_cb,
    )?;
    let inject = if use_combine {
        Some(store.bf16_tensor(
            &format!("{prefix}.block_inject_weight.weight"),
            &[cfg.hc_count, hc_hidden],
        )?)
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

    let ep = format!("{p}.ple_embedding");
    let layer_multipliers = store.i64_vec(&format!("{ep}.layer_multipliers"), cfg.ngram_size)?;
    let ngram_heads_offsets = store.i64_vec(&format!("{ep}.ngram_heads_offsets"), ngram_heads)?;
    let ngram_heads_vocab_sizes = store.i64_vec(&format!("{ep}.ngram_heads_vocab_sizes"), ngram_heads)?;

    let mut ngram_shards = Vec::with_capacity(cfg.split_ngram_parts);
    let mut rows_per_shard = 0usize;
    for s_idx in 0..cfg.split_ngram_parts {
        let name = format!("{ep}.ngram_embedding.shard_{s_idx}.weight");
        let (shard, rows) = shard_store.bf16_matrix_cols(&name, head_dim)?;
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

    Ok(PleWeights {
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv1d,
        layer_multipliers,
        ngram_heads_offsets,
        ngram_heads_vocab_sizes,
        ngram_shards,
        rows_per_shard,
        head_dim,
    })
}

fn load_gdn_weights(
    store: &SafetensorsStore,
    layer_prefix: &str,
    cfg: &Qwen4Config,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
) -> Result<GatedDeltaNetWeights, InferError> {
    let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let conv_dim = key_dim * 2 + val_dim;
    let p = format!("{layer_prefix}.linear_attn");

    Ok(GatedDeltaNetWeights {
        in_proj_qkv: load_linear_weight(
            store,
            &format!("{p}.in_proj_qkv.weight"),
            conv_dim,
            cfg.hidden_size,
            reg_cb,
        )?,
        in_proj_z: load_linear_weight(
            store,
            &format!("{p}.in_proj_z.weight"),
            val_dim,
            cfg.hidden_size,
            reg_cb,
        )?,
        in_proj_b: LinearWeight::Bf16(store.bf16_tensor(&format!("{p}.in_proj_b.weight"), &[cfg.linear_num_value_heads, cfg.hidden_size])?),
        in_proj_a: LinearWeight::Bf16(store.bf16_tensor(&format!("{p}.in_proj_a.weight"), &[cfg.linear_num_value_heads, cfg.hidden_size])?),
        conv1d: store
            .bf16_tensor(&format!("{p}.conv1d.weight"), &[conv_dim, 1, cfg.linear_conv_kernel_dim])?
            .to_f32_vec(),
        a_log: store.bf16_tensor(&format!("{p}.A_log"), &[cfg.linear_num_value_heads])?.to_f32_vec(),
        dt_bias: store.bf16_tensor(&format!("{p}.dt_bias"), &[cfg.linear_num_value_heads])?.to_f32_vec(),
        norm: store.bf16_tensor(&format!("{p}.norm.weight"), &[cfg.linear_value_head_dim])?.to_f32_vec(),
        out_proj: load_linear_weight(
            store,
            &format!("{p}.out_proj.weight"),
            cfg.hidden_size,
            val_dim,
            reg_cb,
        )?,
    })
}

fn load_qsa_weights(
    store: &SafetensorsStore,
    layer_prefix: &str,
    cfg: &Qwen4Config,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
) -> Result<QsaWeights, InferError> {
    let p = format!("{layer_prefix}.self_attn");
    let q_out = cfg.num_attention_heads * cfg.head_dim * 2;
    let kv_out = cfg.num_key_value_heads * cfg.head_dim;
    let o_in = cfg.num_attention_heads * cfg.head_dim;
    let i_qk_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;

    Ok(QsaWeights {
        q_proj: load_linear_weight(store, &format!("{p}.q_proj.weight"), q_out, cfg.hidden_size, reg_cb)?,
        k_proj: load_linear_weight(store, &format!("{p}.k_proj.weight"), kv_out, cfg.hidden_size, reg_cb)?,
        v_proj: load_linear_weight(store, &format!("{p}.v_proj.weight"), kv_out, cfg.hidden_size, reg_cb)?,
        o_proj: load_linear_weight(store, &format!("{p}.o_proj.weight"), cfg.hidden_size, o_in, reg_cb)?,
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

fn load_moe_weights(
    store: &SafetensorsStore,
    layer_prefix: &str,
    num_experts: usize,
    cfg: &Qwen4Config,
    reg_cb: Option<&Arc<FwhtRegD4Codebook>>,
) -> Result<MoeWeights, InferError> {
    let p = format!("{layer_prefix}.mlp");
    let h = cfg.hidden_size;
    let i_moe = cfg.moe_intermediate_size;
    let i_sh = cfg.shared_expert_intermediate_size;

    Ok(MoeWeights {
        num_experts,
        gate: LinearWeight::Bf16(store.bf16_tensor(&format!("{p}.gate.weight"), &[num_experts, h])?),
        experts_gate_up: load_expert_weight(
            store,
            &format!("{p}.experts.gate_up_proj"),
            num_experts,
            2 * i_moe,
            h,
            reg_cb,
        )?,
        experts_down: load_expert_weight(
            store,
            &format!("{p}.experts.down_proj"),
            num_experts,
            h,
            i_moe,
            reg_cb,
        )?,
        shared_gate: load_linear_weight(
            store,
            &format!("{p}.shared_expert.gate_proj.weight"),
            i_sh,
            h,
            reg_cb,
        )?,
        shared_up: load_linear_weight(
            store,
            &format!("{p}.shared_expert.up_proj.weight"),
            i_sh,
            h,
            reg_cb,
        )?,
        shared_down: load_linear_weight(
            store,
            &format!("{p}.shared_expert.down_proj.weight"),
            h,
            i_sh,
            reg_cb,
        )?,
        shared_expert_gate: store.bf16_tensor(&format!("{p}.shared_expert_gate.weight"), &[1, h])?,
    })
}

impl Qwen4Model {
    /// Load Qwen4-MoE configuration and memory-mapped BF16 or FWHT-quantized weights from a snapshot directory.
    pub fn load(snapshot_dir: &Path) -> Result<Self, InferError> {
        let config = Qwen4Config::from_dir(snapshot_dir)?;
        let gen_config = GenerationConfig::from_dir(snapshot_dir, &config)?;
        let store = SafetensorsStore::open(snapshot_dir, |name| {
            name == "lm_head.weight"
                || name == "lm_head.weight.w8_g64"
                || name == "lm_head.kept_ids"
                || name.starts_with("model.language_model.")
                || name.starts_with("quant.")
        })?;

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
        let lm_head = load_linear_weight(
            &store,
            "lm_head.weight",
            config.lm_head_vocab_size,
            config.hidden_size,
            reg_cb.as_ref(),
        )?;
        if lm_head.is_fwht() {
            return Err(InferError::InvalidWeights(
                "lm_head.weight must be unrotated (bf16 or w8_g64)".into(),
            ));
        }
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
            &store,
            "model.language_model.hyper_connection_mixer",
            &config,
            false,
            reg_cb.as_ref(),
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
                        ple_shard_store = Some(SafetensorsStore::open(
                            Path::new(base_snap),
                            |name| name.contains(".ple.ple_embedding.ngram_embedding."),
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
                        &store,
                        &format!("{prefix}.attn_hyper_connection"),
                        &config,
                        true,
                        reg_cb.as_ref(),
                    )?),
                    LayerAttn::Linear(load_gdn_weights(&store, &prefix, &config, reg_cb.as_ref())?),
                ),
                LayerType::FullAttention => (
                    Some(load_hc_weights(
                        &store,
                        &format!("{prefix}.attn_hyper_connection"),
                        &config,
                        true,
                        reg_cb.as_ref(),
                    )?),
                    LayerAttn::Full(load_qsa_weights(&store, &prefix, &config, reg_cb.as_ref())?),
                ),
                LayerType::MlpOnly => (None, LayerAttn::None),
            };
            let mlp_hc = load_hc_weights(
                &store,
                &format!("{prefix}.mlp_hyper_connection"),
                &config,
                true,
                reg_cb.as_ref(),
            )?;
            let mlp = load_moe_weights(
                &store,
                &prefix,
                config.layer_num_experts[l_idx],
                &config,
                reg_cb.as_ref(),
            )?;
            layers.push(DecoderLayerWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                mlp,
            });
        }

        let rope_inv_freq = compute_rope_inv_freq(config.rotary_dim(), config.rope_theta);

        Ok(Self {
            config,
            gen_config,
            embed_tokens,
            layers,
            final_hc,
            lm_head,
            kept_ids,
            global_to_local,
            rope_inv_freq,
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
        let ple_states = self
            .layers
            .iter()
            .map(|layer| {
                layer.ple.as_ref().map(|ple| PleState {
                    hist: vec![cfg.eos_token_id; cfg.ngram_size - 1],
                    hist_len: 0,
                    conv_state: vec![0.0; hc_hidden * ple_conv_state_len],
                    row_cache: PleRowCache::new(ple.head_dim),
                })
            })
            .collect();

        let gdn_state_len = cfg.linear_conv_kernel_dim - 1;
        let gdn_rec_len = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        let attn_states = cfg
            .layer_types
            .iter()
            .map(|&lt| match lt {
                LayerType::LinearAttention => AttnState::Linear {
                    conv_state: vec![0.0; gdn_conv_dim * gdn_state_len],
                    recurrent_state: vec![0.0; gdn_rec_len],
                },
                LayerType::FullAttention => AttnState::Full {
                    k_cache: Vec::new(),
                    v_cache: Vec::new(),
                    compressed_k: Vec::new(),
                    tail_k: vec![0.0; cfg.indexer_compress_ratio * cfg.indexer_head_dim],
                    tail_len: 0,
                    tail_start_pos: 0,
                },
                LayerType::MlpOnly => AttnState::None,
            })
            .collect();

        DecodeCache {
            pos: 0,
            fed_tokens: Vec::new(),
            ple_states,
            attn_states,
            scratch: Scratch {
                h_buf: vec![0.0; hc_hidden],
                h_next_buf: vec![0.0; hc_hidden],
                hc_norm_buf: vec![0.0; hc_hidden],
                hc_norm_rot_buf: vec![0.0; hc_hidden],
                hc_down_buf: vec![0.0; cfg.hc_lowrank],
                hc_down_rot_buf: vec![0.0; cfg.hc_lowrank],
                hc_up_buf: vec![0.0; hc_hidden],
                hc_inject_buf: vec![0.0; cfg.hc_count],
                mixed_buf: vec![0.0; cfg.hidden_size],
                mixed_rot_buf: vec![0.0; cfg.hidden_size],
                sub_out_buf: vec![0.0; cfg.hidden_size],
                cos_buf: vec![0.0; rope_half],
                sin_buf: vec![0.0; rope_half],
                cos_g_buf: vec![0.0; rope_half],
                sin_g_buf: vec![0.0; rope_half],
                ple_emb_buf: vec![0.0; cfg.ple_embed_dim],
                ple_key_raw_buf: vec![0.0; hc_hidden],
                ple_key_norm_buf: vec![0.0; hc_hidden],
                ple_query_norm_buf: vec![0.0; hc_hidden],
                ple_val_buf: vec![0.0; cfg.hidden_size],
                ple_gated_buf: vec![0.0; hc_hidden],
                ple_conv_in_buf: vec![0.0; hc_hidden],
                ple_conv_out_buf: vec![0.0; hc_hidden],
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
                moe_router_buf: vec![0.0; cfg.max_experts()],
                moe_topk_buf: Vec::with_capacity(cfg.num_experts_per_tok),
                moe_sh_gate_buf: vec![0.0; cfg.shared_expert_intermediate_size],
                moe_sh_gate_rot_buf: vec![0.0; cfg.shared_expert_intermediate_size],
                moe_sh_up_buf: vec![0.0; cfg.shared_expert_intermediate_size],
                moe_sh_out_buf: vec![0.0; cfg.hidden_size],
                moe_exp_gu_buf: vec![0.0; cfg.num_experts_per_tok * 2 * cfg.moe_intermediate_size],
                moe_exp_out_buf: vec![0.0; cfg.num_experts_per_tok * cfg.hidden_size],
            },
            spec_scratch: None,
        }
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
                    ple.conv_state = read_f32_vec(&mut r)?;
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
                    if ple.conv_state.len() != ple_conv_expected {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache PLE conv_state len {} != expected {ple_conv_expected}",
                            ple.conv_state.len()
                        )));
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
                    *conv_state = read_f32_vec(&mut r)?;
                    *recurrent_state = read_f32_vec(&mut r)?;
                    if conv_state.len() != gdn_conv_expected {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache GDN conv_state len {} != expected {gdn_conv_expected}",
                            conv_state.len()
                        )));
                    }
                    if recurrent_state.len() != gdn_rec_expected {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache GDN recurrent_state len {} != expected {gdn_rec_expected}",
                            recurrent_state.len()
                        )));
                    }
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
                    *k_cache = read_u16_vec(&mut r)?;
                    *v_cache = read_u16_vec(&mut r)?;
                    *compressed_k = read_f32_vec(&mut r)?;
                    *tail_k = read_f32_vec(&mut r)?;
                    *tail_len = usize::try_from(read_u64(&mut r)?).map_err(|_| {
                        InferError::InvalidConfig("KV cache tail_len exceeds usize".into())
                    })?;
                    *tail_start_pos = usize::try_from(read_u64(&mut r)?).map_err(|_| {
                        InferError::InvalidConfig("KV cache tail_start_pos exceeds usize".into())
                    })?;
                    if k_cache.len() != expected_kv || v_cache.len() != expected_kv {
                        return Err(InferError::ShapeMismatch(format!(
                            "KV cache K/V len ({}, {}) != expected {expected_kv}",
                            k_cache.len(),
                            v_cache.len()
                        )));
                    }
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

        let s = &mut cache.scratch;
        let emb_row = self.embed_tokens.row_bytes(token_id as usize, hidden);
        decode_bf16_slice(emb_row, &mut s.mixed_buf);
        for c in 0..cfg.hc_count {
            s.h_buf[c * hidden..(c + 1) * hidden].copy_from_slice(&s.mixed_buf);
        }

        compute_rope_cos_sin(cache.pos, &self.rope_inv_freq, &mut s.cos_buf, &mut s.sin_buf);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let ple_state = cache.ple_states[l_idx].as_mut().unwrap();
                step_ple(cfg, ple, ple_state, token_id, s);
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
                    &mut s.hc_up_buf,
                    &mut s.mixed_buf,
                    Some(&mut s.hc_inject_buf),
                );

                match (&layer.attn, &mut cache.attn_states[l_idx]) {
                    (LayerAttn::Linear(gdn), AttnState::Linear { conv_state, recurrent_state }) => {
                        step_gdn(cfg, gdn, conv_state, recurrent_state, s);
                    }
                    (LayerAttn::Full(qsa), state @ AttnState::Full { .. }) => {
                        step_qsa(cfg, &self.rope_inv_freq, qsa, cache.pos, state, s);
                    }
                    _ => unreachable!("layer type mismatch between model and cache"),
                }

                hc_inject(&s.h_buf, &s.sub_out_buf, &s.hc_inject_buf, &mut s.h_next_buf, cfg);
                std::mem::swap(&mut s.h_buf, &mut s.h_next_buf);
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
                &mut s.hc_up_buf,
                &mut s.mixed_buf,
                Some(&mut s.hc_inject_buf),
            );

            step_moe(cfg, l_idx, &layer.mlp, s, hebbian.as_deref_mut());

            hc_inject(&s.h_buf, &s.sub_out_buf, &s.hc_inject_buf, &mut s.h_next_buf, cfg);
            std::mem::swap(&mut s.h_buf, &mut s.h_next_buf);

            on_layer(l_idx, &s.h_buf);
        }

        cache.pos += 1;
        cache.fed_tokens.push(token_id);

        hc_mix_only(
            cfg,
            &self.final_hc,
            &s.h_buf,
            &mut s.hc_norm_buf,
            &mut s.hc_norm_rot_buf,
            &mut s.hc_down_buf,
            &mut s.hc_down_rot_buf,
            &mut s.hc_up_buf,
            &mut s.mixed_buf,
            None,
        );
        out_hidden.copy_from_slice(&s.mixed_buf);
    }

    /// Project a hidden state `[hidden_size]` through `lm_head` into `out_logits` (`[lm_head_vocab_size]`).
    pub fn logits_into(&self, hidden: &[f32], out_logits: &mut [f32]) {
        self.lm_head.matvec(hidden, out_logits);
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
            LinearWeight::FwhtW4G64 { .. } | LinearWeight::FwhtRegD4G32 { .. } => {
                unreachable!("lm_head validated unrotated on load");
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

    fn last_stateful_layer(&self) -> Option<usize> {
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

        let limit = last_stateful.map_or(self.layers.len(), |idx| idx + 1);
        for (l_idx, layer) in self.layers[..limit].iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let ple_state = cache.ple_states[l_idx].as_mut().unwrap();
                step_ple_batch(cfg, ple, ple_state, chunk, b, &mut cache.scratch);
            }

            if let Some(attn_hc) = &layer.attn_hc {
                hc_mix_batch(cfg, attn_hc, t_len, b, true);
                match (&layer.attn, &mut cache.attn_states[l_idx]) {
                    (
                        LayerAttn::Linear(gdn),
                        AttnState::Linear {
                            conv_state,
                            recurrent_state,
                        },
                    ) => {
                        step_gdn_batch(cfg, gdn, conv_state, recurrent_state, t_len, b);
                    }
                    (LayerAttn::Full(qsa), state @ AttnState::Full { .. }) => {
                        step_qsa_batch(
                            cfg,
                            &self.rope_inv_freq,
                            qsa,
                            base_pos,
                            t_len,
                            state,
                            b,
                            &mut cache.scratch,
                        );
                    }
                    _ => unreachable!("layer type mismatch between model and cache"),
                }
                hc_inject_batch(cfg, t_len, b);
            } else {
                debug_assert!(matches!(layer.attn, LayerAttn::None));
                debug_assert!(matches!(cache.attn_states[l_idx], AttnState::None));
            }

            if last_stateful.is_none_or(|idx| l_idx < idx) {
                hc_mix_batch(cfg, &layer.mlp_hc, t_len, b, true);
                step_moe_batch(cfg, &layer.mlp, t_len, b);
                hc_inject_batch(cfg, t_len, b);
            }
        }

        cache.pos += t_len;
        cache.fed_tokens.extend_from_slice(chunk);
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
        const PREFILL_CHUNK: usize = 64;
        assert!(
            !token_ids.is_empty(),
            "prefill_tokens_into requires at least one token"
        );
        if token_ids.len() == 1 {
            self.forward_hidden_into(cache, token_ids[0], out_last_hidden);
            on_chunk_done(1);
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

        let s = &mut cache.scratch;
        s.h_buf
            .copy_from_slice(&b.h_buf[(last_t_len - 1) * hc_hidden..last_t_len * hc_hidden]);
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
                &mut s.hc_up_buf,
                &mut s.mixed_buf,
                Some(&mut s.hc_inject_buf),
            );
            step_moe(cfg, l_idx, &layer.mlp, s, None);
            hc_inject(&s.h_buf, &s.sub_out_buf, &s.hc_inject_buf, &mut s.h_next_buf, cfg);
            std::mem::swap(&mut s.h_buf, &mut s.h_next_buf);
        }

        hc_mix_only(
            cfg,
            &self.final_hc,
            &s.h_buf,
            &mut s.hc_norm_buf,
            &mut s.hc_norm_rot_buf,
            &mut s.hc_down_buf,
            &mut s.hc_down_rot_buf,
            &mut s.hc_up_buf,
            &mut s.mixed_buf,
            None,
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
        const PREFILL_CHUNK: usize = 64;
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
        for chunk in token_ids.chunks(PREFILL_CHUNK) {
            let t_len = chunk.len();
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
                    &mut s.hc_up_buf,
                    &mut b.mixed_all[t * hidden..(t + 1) * hidden],
                    None,
                );
            }
            self.lm_head.matmat(
                &b.mixed_all[..t_len * hidden],
                t_len,
                &mut out_logits_batch[row_off..row_off + t_len * vocab],
            );
            row_off += t_len * vocab;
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
        if slots.is_empty() {
            assert!(out_logits.is_empty());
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
        for slot in slots.iter() {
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
            let start = t_total;
            t_total += slot.tokens.len();
            n_out += slot.tokens.len() - slot.logits_start;
            ranges.push((start, t_total));
        }
        let b = &mut scratch.0;
        assert!(
            t_total <= b.max_t,
            "multi-slot batch tokens {t_total} exceed scratch capacity {}",
            b.max_t
        );
        assert_eq!(out_logits.len(), n_out * vocab);

        if slots.len() == 1 && slots[0].tokens.len() == 1 && slots[0].logits_start == 0 {
            self.forward_logits_into(slots[0].cache, slots[0].tokens[0], out_logits);
            return;
        }

        // Embed all tokens and compute per-slot RoPE cos/sin tables.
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
        for (l_idx, layer) in self.layers[..limit].iter().enumerate() {
            if let Some(ple) = &layer.ple {
                step_ple_multi(cfg, ple, l_idx, slots, &ranges, t_total, b);
            }
            if let Some(attn_hc) = &layer.attn_hc {
                hc_mix_batch(cfg, attn_hc, t_total, b, true);
                match &layer.attn {
                    LayerAttn::Linear(gdn) => {
                        step_gdn_multi(cfg, gdn, l_idx, slots, &ranges, t_total, b);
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
                hc_inject_batch(cfg, t_total, b);
            } else {
                debug_assert!(matches!(layer.attn, LayerAttn::None));
            }
            if last_stateful.is_none_or(|idx| l_idx < idx) {
                hc_mix_batch(cfg, &layer.mlp_hc, t_total, b, true);
                step_moe_batch(cfg, &layer.mlp, t_total, b);
                hc_inject_batch(cfg, t_total, b);
            }
        }

        // Advance cache positions and fed token history for every slot.
        for slot in slots.iter_mut() {
            slot.cache.pos += slot.tokens.len();
            slot.cache.fed_tokens.extend_from_slice(slot.tokens);
        }

        if n_out == 0 {
            return;
        }

        // Compact only tokens requesting logits before running tail MLP layers + final_hc + lm_head.
        if n_out < t_total {
            let mut dst_t = 0usize;
            for (slot, &(start, _)) in slots.iter().zip(ranges.iter()) {
                for local_t in slot.logits_start..slot.tokens.len() {
                    let src_t = start + local_t;
                    if dst_t != src_t {
                        let (head, tail) = b.h_buf.split_at_mut(src_t * hc_hidden);
                        head[dst_t * hc_hidden..(dst_t + 1) * hc_hidden]
                            .copy_from_slice(&tail[..hc_hidden]);
                    }
                    dst_t += 1;
                }
            }
            debug_assert_eq!(dst_t, n_out);
        }

        if let Some(ls) = last_stateful {
            for layer in &self.layers[ls..] {
                hc_mix_batch(cfg, &layer.mlp_hc, n_out, b, true);
                step_moe_batch(cfg, &layer.mlp, n_out, b);
                hc_inject_batch(cfg, n_out, b);
            }
        }

        hc_mix_batch(cfg, &self.final_hc, n_out, b, false);
        self.lm_head
            .matmat(&b.mixed_all[..n_out * hidden], n_out, out_logits);
    }
}

/// Reusable scratch buffers for multi-slot batched forward passes.
pub struct MultiSlotScratch(BatchScratch);

/// One sequence slot's tokens and KV/state cache participating in [`Qwen4Model::forward_multi_slot_into`].
pub struct SlotForwardItem<'a> {
    pub cache: &'a mut DecodeCache,
    pub tokens: &'a [u32],
    /// Local token index `[logits_start..tokens.len()]` for which tail MLP and `lm_head` logits are computed.
    /// Set to `tokens.len()` to skip tail MLP and logits on non-final prefill chunks.
    pub logits_start: usize,
}

fn step_ple_multi(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    layer_idx: usize,
    slots: &mut [SlotForwardItem<'_>],
    ranges: &[(usize, usize)],
    t_total: usize,
    b: &mut BatchScratch,
) {
    let eos = cfg.eos_token_id;
    let ctx_len = cfg.ngram_size - 1;
    let ple_dim = cfg.ple_embed_dim;
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let inv_sqrt_hidden = (hidden as f32).sqrt().recip();

    for (slot, &(start, _)) in slots.iter_mut().zip(ranges.iter()) {
        let state = slot.cache.ple_states[layer_idx].as_mut().unwrap();
        for (local_t, &token_id) in slot.tokens.iter().enumerate() {
            let t = start + local_t;
            let mut shifted = [0_i64; 8];
            shifted[0] = token_id as i64;
            for k in 1..cfg.ngram_size {
                shifted[k] = if k <= state.hist_len {
                    state.hist[state.hist_len - k] as i64
                } else {
                    eos as i64
                };
            }
            if token_id == eos {
                state.hist_len = 0;
            } else if state.hist_len < ctx_len {
                state.hist[state.hist_len] = token_id;
                state.hist_len += 1;
            } else {
                state.hist.copy_within(1..ctx_len, 0);
                state.hist[ctx_len - 1] = token_id;
            }
            let emb_t = &mut b.ple_emb_all[t * ple_dim..(t + 1) * ple_dim];
            for ngram in 2..=cfg.ngram_size {
                let mut mixed = shifted[0].wrapping_mul(ple.layer_multipliers[0]);
                for pos in 1..ngram {
                    mixed ^= shifted[pos].wrapping_mul(ple.layer_multipliers[pos]);
                }
                let start_h = (ngram - 2) * cfg.heads_per_ngram;
                let end_h = start_h + cfg.heads_per_ngram;
                for h_idx in start_h..end_h {
                    let vocab = ple.ngram_heads_vocab_sizes[h_idx];
                    let offset = ple.ngram_heads_offsets[h_idx];
                    let row = (offset + mixed.rem_euclid(vocab)) as usize;
                    let shard_idx = row / ple.rows_per_shard;
                    let local_row = row % ple.rows_per_shard;
                    let row_bytes = ple.ngram_shards[shard_idx].row_bytes(local_row, ple.head_dim);
                    let dst = &mut emb_t[h_idx * ple.head_dim..(h_idx + 1) * ple.head_dim];
                    state.row_cache.get_or_decode(row, row_bytes, dst);
                }
            }
        }
    }

    let emb_all = &b.ple_emb_all[..t_total * ple_dim];
    let key_all = &mut b.ple_key_raw_all[..t_total * hc_hidden];
    let val_all = &mut b.ple_val_all[..t_total * hidden];
    matmat_bf16(&ple.key_proj, emb_all, t_total, key_all);
    matmat_bf16(&ple.value_proj, emb_all, t_total, val_all);

    let k_size = cfg.ple_conv_kernel_size;
    let dilation = cfg.ngram_size;
    let state_len = (k_size - 1) * dilation;
    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
        let state = slot.cache.ple_states[layer_idx].as_mut().unwrap();
        let s = &mut slot.cache.scratch;
        for t in start..end {
            let h_t = &mut b.h_buf[t * hc_hidden..(t + 1) * hc_hidden];
            let key_t = &key_all[t * hc_hidden..(t + 1) * hc_hidden];
            let val_t = &val_all[t * hidden..(t + 1) * hidden];
            rmsnorm_one_centered(
                key_t,
                &ple.norm_key,
                Some(hidden),
                cfg.rms_norm_eps,
                &mut s.ple_key_norm_buf,
            );
            rmsnorm_one_centered(
                h_t,
                &ple.norm_query,
                Some(hidden),
                cfg.rms_norm_eps,
                &mut s.ple_query_norm_buf,
            );
            for c in 0..hc_count {
                let off = c * hidden;
                let k_c = &s.ple_key_norm_buf[off..off + hidden];
                let q_c = &s.ple_query_norm_buf[off..off + hidden];
                let raw_gate: f32 =
                    k_c.iter().zip(q_c).map(|(&kv, &qv)| kv * qv).sum::<f32>() * inv_sqrt_hidden;
                let sign = if raw_gate > 0.0 {
                    1.0_f32
                } else if raw_gate < 0.0 {
                    -1.0_f32
                } else {
                    0.0_f32
                };
                let shaped_gate = sigmoid(raw_gate.abs().max(1e-6).sqrt() * sign);
                for d in 0..hidden {
                    s.ple_gated_buf[off + d] = shaped_gate * val_t[d];
                }
            }
            rmsnorm_one_centered(
                &s.ple_gated_buf,
                &ple.norm_conv,
                Some(hidden),
                cfg.rms_norm_eps,
                &mut s.ple_conv_in_buf,
            );
            for ch in 0..hc_hidden {
                let w = &ple.conv1d[ch * k_size..(ch + 1) * k_size];
                let st = &mut state.conv_state[ch * state_len..(ch + 1) * state_len];
                let x_cur = s.ple_conv_in_buf[ch];
                let mut acc = w[k_size - 1] * x_cur;
                for j in 0..(k_size - 1) {
                    acc += w[j] * st[j * dilation];
                }
                s.ple_conv_out_buf[ch] = silu(acc);
                st.copy_within(1..state_len, 0);
                st[state_len - 1] = x_cur;
            }
            for i in 0..hc_hidden {
                h_t[i] += s.ple_gated_buf[i] + s.ple_conv_out_buf[i];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_gdn_multi(
    cfg: &Qwen4Config,
    gdn: &GatedDeltaNetWeights,
    layer_idx: usize,
    slots: &mut [SlotForwardItem<'_>],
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
            (&gdn.in_proj_b, x_all, b_all),
            (&gdn.in_proj_a, x_all, a_all),
        ],
        t_total,
    );

    let k_size = cfg.linear_conv_kernel_dim;
    let state_len = k_size - 1;
    let k_head_dim = cfg.linear_key_head_dim;
    let v_head_dim = cfg.linear_value_head_dim;
    let n_kh = cfg.linear_num_key_heads;
    let q_scale = (k_head_dim as f32).sqrt().recip();

    // Extract disjoint per-slot slices, run conv1d + silu + l2norm in parallel across slots.
    let mut qkv_rest = qkv_all;
    type GdnSlotWork<'q, 'c, 'r> = (usize, usize, &'q mut [f32], &'c mut [f32], &'r mut [f32]);
    let mut slot_work: Vec<GdnSlotWork<'_, '_, '_>> = Vec::with_capacity(slots.len());
    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
        let len = end - start;
        let (qkv_slot, rest) = qkv_rest.split_at_mut(len * conv_dim);
        qkv_rest = rest;
        let AttnState::Linear {
            conv_state,
            recurrent_state,
        } = &mut slot.cache.attn_states[layer_idx]
        else {
            unreachable!("layer type mismatch between model and cache");
        };
        slot_work.push((start, end, qkv_slot, conv_state, recurrent_state));
    }
    let conv_and_norm = |(_, _, qkv_slot, conv_state, _): &mut GdnSlotWork<'_, '_, '_>| {
        let len = qkv_slot.len() / conv_dim;
        for lt in 0..len {
            let qkv_t = &mut qkv_slot[lt * conv_dim..(lt + 1) * conv_dim];
            for (ch, qkv_val) in qkv_t.iter_mut().enumerate() {
                let w = &gdn.conv1d[ch * k_size..(ch + 1) * k_size];
                let st = &mut conv_state[ch * state_len..(ch + 1) * state_len];
                let x_cur = *qkv_val;
                let mut acc = w[k_size - 1] * x_cur;
                for j in 0..state_len {
                    acc += w[j] * st[j];
                }
                st.copy_within(1..state_len, 0);
                st[state_len - 1] = x_cur;
                *qkv_val = acc;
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
                let kh_vec = &mut k_all[kh * k_head_dim..(kh + 1) * k_head_dim];
                l2norm_in_place(kh_vec, 1e-6);
            }
        }
    };
    if slot_work.len() >= 2 {
        pool::par_chunks_mut(&mut slot_work, 1, |_, s| conv_and_norm(&mut s[0]));
    } else {
        for item in &mut slot_work {
            conv_and_norm(item);
        }
    }

    let n_slots_w = slot_work.len();
    let head_stride = k_head_dim * v_head_dim;
    let slot_meta: Vec<(usize, usize, SendMutPtr)> = slot_work
        .into_iter()
        .map(|(start, end, _, _, rec)| (start, end, SendMutPtr(rec.as_mut_ptr())))
        .collect();

    let v_per_k = nv / n_kh;
    let eps = cfg.rms_norm_eps;
    let gate_act = cfg.output_gate_act;
    let qkv_ro = &*b.gdn_qkv_all;
    let z_ro = &*z_all;
    let b_ro = &*b_all;
    let a_ro = &*a_all;
    let heads_out_ptr = SendMutPtr(b.gdn_heads_out_all.as_mut_ptr());

    pool::parallel_for_dynamic(n_slots_w * nv, |task_idx| {
        let si = task_idx / nv;
        let vh = task_idx % nv;
        let (start, end, rec_ptr) = slot_meta[si];
        // SAFETY: Each `(si, vh)` owns a disjoint `k_head_dim * v_head_dim` head slice.
        let s_mat = unsafe {
            std::slice::from_raw_parts_mut({ rec_ptr }.0.add(vh * head_stride), head_stride)
        };
        {
            let kh = vh / v_per_k;
            let len = end - start;
            let mut kv_mem = [0.0_f32; 256];
            let mut delta = [0.0_f32; 256];
            let out_p = heads_out_ptr;
            for local_t in 0..len {
                let t = start + local_t;
                let qkv_t = &qkv_ro[t * conv_dim..(t + 1) * conv_dim];
                let q_vec = &qkv_t[kh * k_head_dim..(kh + 1) * k_head_dim];
                let k_vec = &qkv_t[key_dim + kh * k_head_dim..key_dim + (kh + 1) * k_head_dim];
                let v_vec =
                    &qkv_t[key_dim * 2 + vh * v_head_dim..key_dim * 2 + (vh + 1) * v_head_dim];

                let beta = sigmoid(b_ro[t * nv + vh]);
                let decay =
                    (-gdn.a_log[vh].exp() * softplus(a_ro[t * nv + vh] + gdn.dt_bias[vh])).exp();

                let kv_s = &mut kv_mem[..v_head_dim];
                kv_s.fill(0.0);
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
                // SAFETY: Each `(start..end, vh)` task owns strictly disjoint output slices `[t * val_dim + vh * v_head_dim .. + v_head_dim]`.
                let out_head = unsafe {
                    std::slice::from_raw_parts_mut(
                        { out_p }.0.add(t * val_dim + vh * v_head_dim),
                        v_head_dim,
                    )
                };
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
                rmsnorm_gated_in_place(
                    out_head,
                    &z_ro[t * val_dim + vh * v_head_dim..t * val_dim + (vh + 1) * v_head_dim],
                    &gdn.norm,
                    eps,
                    gate_act,
                );
            }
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
fn step_qsa_multi(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    layer_idx: usize,
    slots: &mut [SlotForwardItem<'_>],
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
    let i_qk_out = (i_nq + cfg.indexer_kv_heads) * i_hd;
    let eps = cfg.rms_norm_eps;
    let rope_half = rope_inv_freq.len();
    let compress_ratio = cfg.indexer_compress_ratio;
    let scale = (hd as f32).sqrt().recip();
    let kv_groups = n_q / n_kv;
    let group_budget = cfg.indexer_budget / compress_ratio;
    let inv_sqrt_ihd = (i_hd as f32).sqrt().recip();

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
            (&qsa.index_qk_proj, x_all, iqk_all),
        ],
        t_total,
    );

    // Phase A: per-slot Q/K/V/indexer norm + RoPE + KV cache append + selection (parallel across slots).
    let qg_ro = &*qg_all;
    let k_ro = &*k_all;
    let v_ro = &*v_all;
    let iqk_ro = &*iqk_all;
    let cos_ro = &b.cos_all[..t_total * rope_half];
    let sin_ro = &b.sin_all[..t_total * rope_half];
    {
        let mut q_rest = &mut b.qsa_q_all[..t_total * o_in];
        let mut gate_rest = &mut b.qsa_gate_all[..t_total * o_in];
        let mut sel_rest = &mut b.qsa_sel_all[..t_total];
        let mut slot_jobs = Vec::with_capacity(slots.len());
        for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
            let len = end - start;
            let (q_slot, qr) = q_rest.split_at_mut(len * o_in);
            q_rest = qr;
            let (gate_slot, gr) = gate_rest.split_at_mut(len * o_in);
            gate_rest = gr;
            let (sel_slot, sr) = sel_rest.split_at_mut(len);
            sel_rest = sr;
            let base_pos = slot.cache.pos;
            let attn_state = &mut slot.cache.attn_states[layer_idx];
            let s = &mut slot.cache.scratch;
            slot_jobs.push((start, end, base_pos, attn_state, s, q_slot, gate_slot, sel_slot));
        }

        type QsaSlotJob<'a> = (
            usize,
            usize,
            usize,
            &'a mut AttnState,
            &'a mut Scratch,
            &'a mut [f32],
            &'a mut [f32],
            &'a mut [Vec<usize>],
        );
        let prep_slot =
            |(start, end, base_pos, attn_state, s, q_slot, gate_slot, sel_slot): QsaSlotJob<'_>| {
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
            let mut k_tmp = [0.0_f32; 512];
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

                let k_write_start = k_cache.len();
                k_cache.resize(k_write_start + kv_out, 0);
                let k_t = &k_ro[t * kv_out..(t + 1) * kv_out];
                for kh in 0..n_kv {
                    let k_dst_f32 = &mut k_tmp[..hd];
                    rmsnorm_one_centered(&k_t[kh * hd..(kh + 1) * hd], &qsa.k_norm, None, eps, k_dst_f32);
                    apply_partial_rope_in_place(k_dst_f32, cos, sin);
                    f32_slice_to_f16(
                        k_dst_f32,
                        &mut k_cache[k_write_start + kh * hd..k_write_start + (kh + 1) * hd],
                    );
                }
                let v_write_start = v_cache.len();
                v_cache.resize(v_write_start + kv_out, 0);
                f32_slice_to_f16(&v_ro[t * kv_out..(t + 1) * kv_out], &mut v_cache[v_write_start..]);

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
                let ik = &iqk_t[i_nq * i_hd..(i_nq + 1) * i_hd];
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
                sel.clear();
                if complete_groups <= group_budget {
                    sel.extend(0..kv_len);
                } else {
                    s.qsa_scores_buf.clear();
                    for g in 0..complete_groups {
                        let gk = &compressed_k[g * i_hd..(g + 1) * i_hd];
                        let mut sum = 0.0_f32;
                        for iq_h in 0..i_nq {
                            let iq_vec = &s.qsa_iq_buf[iq_h * i_hd..(iq_h + 1) * i_hd];
                            let dot: f32 = iq_vec.iter().zip(gk).map(|(&qv, &kv)| qv * kv).sum();
                            sum += dot.max(0.0);
                        }
                        s.qsa_scores_buf.push((sum * inv_sqrt_ihd, g));
                    }
                    s.qsa_scores_buf
                        .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(_, g) in s.qsa_scores_buf.iter().take(group_budget) {
                        let base = g * compress_ratio;
                        sel.extend(base..base + compress_ratio);
                    }
                    sel.extend(complete_groups * compress_ratio..kv_len);
                }
            }
        };

        if slot_jobs.len() >= 2 {
            let mut slot_jobs_opt: Vec<Option<_>> = slot_jobs.into_iter().map(Some).collect();
            pool::par_chunks_mut(&mut slot_jobs_opt, 1, |_, item| {
                prep_slot(item[0].take().unwrap());
            });
        } else {
            for job in slot_jobs {
                prep_slot(job);
            }
        }
    }

    // Phase B: ONE Rayon dispatch across all slots/tokens/heads with GQA KV reuse when saturated.
    let kv_refs: Vec<(&[u16], &[u16])> = slots
        .iter()
        .map(|slot| match &slot.cache.attn_states[layer_idx] {
            AttnState::Full {
                k_cache, v_cache, ..
            } => (k_cache.as_slice(), v_cache.as_slice()),
            _ => unreachable!("layer type mismatch between model and cache"),
        })
        .collect();
    let q_ro = &b.qsa_q_all[..t_total * o_in];
    let gate_ro = &b.qsa_gate_all[..t_total * o_in];
    let sel_ro = &b.qsa_sel_all[..t_total];
    let attn_out_all = &mut b.qsa_attn_out_all[..t_total * o_in];
    let n_threads = pool::num_threads();

    if t_total * n_kv >= n_threads {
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
                for (idx, &kt) in sel.iter().enumerate() {
                    let k_vec = &k_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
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
                    let v_vec = &v_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    for g in 0..kv_groups {
                        axpy_f16_f32(
                            &mut out_group[g * hd..(g + 1) * hd],
                            scores_buf[g * sl + idx],
                            v_vec,
                        );
                    }
                }
                let mut gate_tmp = [0.0_f32; 512];
                for g in 0..kv_groups {
                    let g_vec = &gate_ro[q_base + g * hd..q_base + (g + 1) * hd];
                    let out_h = &mut out_group[g * hd..(g + 1) * hd];
                    if hd <= gate_tmp.len() {
                        gate_tmp[..hd].copy_from_slice(g_vec);
                        sigmoid_slice_in_place(&mut gate_tmp[..hd]);
                        for d in 0..hd {
                            out_h[d] *= gate_tmp[d];
                        }
                    } else {
                        for d in 0..hd {
                            out_h[d] *= sigmoid(g_vec[d]);
                        }
                    }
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
                    let k_vec = &k_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    scores_buf[idx] = dot_f16_f32(q_vec, k_vec) * scale;
                }
                softmax_in_place(&mut scores_buf);
                out_h.fill(0.0);
                for (&w, &kt) in scores_buf.iter().zip(sel.iter()) {
                    let v_vec = &v_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    axpy_f16_f32(out_h, w, v_vec);
                }
                let mut gate_tmp = [0.0_f32; 512];
                if hd <= gate_tmp.len() {
                    gate_tmp[..hd].copy_from_slice(g_vec);
                    sigmoid_slice_in_place(&mut gate_tmp[..hd]);
                    for d in 0..hd {
                        out_h[d] *= gate_tmp[d];
                    }
                } else {
                    for d in 0..hd {
                        out_h[d] *= sigmoid(g_vec[d]);
                    }
                }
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

struct BatchScratch {
    max_t: usize,
    h_buf: Vec<f32>,
    h_next_buf: Vec<f32>,
    hc_norm_all: Vec<f32>,
    hc_norm_rot_all: Vec<f32>,
    hc_down_all: Vec<f32>,
    hc_down_rot_all: Vec<f32>,
    hc_up_all: Vec<f32>,
    hc_inject_all: Vec<f32>,
    mixed_all: Vec<f32>,
    mixed_rot_all: Vec<f32>,
    sub_out_all: Vec<f32>,
    cos_all: Vec<f32>,
    sin_all: Vec<f32>,
    ple_emb_all: Vec<f32>,
    ple_key_raw_all: Vec<f32>,
    ple_val_all: Vec<f32>,
    gdn_qkv_all: Vec<f32>,
    gdn_z_all: Vec<f32>,
    gdn_b_all: Vec<f32>,
    gdn_a_all: Vec<f32>,
    gdn_heads_out_all: Vec<f32>,
    gdn_out_rot_all: Vec<f32>,
    qsa_qg_all: Vec<f32>,
    qsa_q_all: Vec<f32>,
    qsa_gate_all: Vec<f32>,
    qsa_sel_all: Vec<Vec<usize>>,
    qsa_k_all: Vec<f32>,
    qsa_v_all: Vec<f32>,
    qsa_iqk_all: Vec<f32>,
    qsa_attn_out_all: Vec<f32>,
    qsa_out_rot_all: Vec<f32>,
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
    moe_exp_x_all: Vec<f32>,
    moe_exp_gu_all: Vec<f32>,
    moe_exp_dn_in_all: Vec<f32>,
    moe_exp_out_all: Vec<f32>,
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
        Self {
            max_t,
            h_buf: vec![0.0; max_t * hc_hidden],
            h_next_buf: vec![0.0; max_t * hc_hidden],
            hc_norm_all: vec![0.0; max_t * hc_hidden],
            hc_norm_rot_all: vec![0.0; max_t * hc_hidden],
            hc_down_all: vec![0.0; max_t * cfg.hc_lowrank],
            hc_down_rot_all: vec![0.0; max_t * cfg.hc_lowrank],
            hc_up_all: vec![0.0; max_t * hc_hidden],
            hc_inject_all: vec![0.0; max_t * cfg.hc_count],
            mixed_all: vec![0.0; max_t * h],
            mixed_rot_all: vec![0.0; max_t * h],
            sub_out_all: vec![0.0; max_t * h],
            cos_all: vec![0.0; max_t * rope_half],
            sin_all: vec![0.0; max_t * rope_half],
            ple_emb_all: vec![0.0; max_t * cfg.ple_embed_dim],
            ple_key_raw_all: vec![0.0; max_t * hc_hidden],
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
            qsa_k_all: vec![0.0; max_t * kv_out],
            qsa_v_all: vec![0.0; max_t * kv_out],
            qsa_iqk_all: vec![0.0; max_t * i_qk_out],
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
            moe_exp_x_all: vec![0.0; max_pairs * h],
            moe_exp_gu_all: vec![0.0; max_pairs * 2 * cfg.moe_intermediate_size],
            moe_exp_dn_in_all: vec![0.0; max_pairs * cfg.moe_intermediate_size],
            moe_exp_out_all: vec![0.0; max_pairs * h],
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

fn hc_mix_batch(
    cfg: &Qwen4Config,
    hc: &HyperConnectionWeights,
    t_len: usize,
    b: &mut BatchScratch,
    compute_inject: bool,
) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let hc_hidden = hc_count * hidden;
    let lowrank = cfg.hc_lowrank;
    let inv_hc = 1.0 / (hc_count as f32);

    let norm_all = &mut b.hc_norm_all[..t_len * hc_hidden];
    let h_ro = &b.h_buf[..t_len * hc_hidden];
    if t_len >= 2 {
        pool::par_chunks_mut(norm_all, hc_hidden, |t, out_t| {
            rmsnorm_one_centered(
                &h_ro[t * hc_hidden..(t + 1) * hc_hidden],
                &hc.hc_norm,
                Some(hidden),
                cfg.rms_norm_eps,
                out_t,
            );
        });
    } else {
        rmsnorm_one_centered(h_ro, &hc.hc_norm, Some(hidden), cfg.rms_norm_eps, norm_all);
    }
    let down_in = if hc.down.is_fwht() {
        let rot = &mut b.hc_norm_rot_all[..t_len * hc_hidden];
        fwht_f32_batch(norm_all, hc_hidden, t_len, rot);
        &*rot
    } else {
        &*norm_all
    };
    let down_all = &mut b.hc_down_all[..t_len * lowrank];
    hc.down.matmat(down_in, t_len, down_all);
    for v in down_all.iter_mut() {
        *v *= inv_hc;
    }
    silu_slice_in_place(down_all);
    let up_in = if hc.up.is_fwht() {
        let rot = &mut b.hc_down_rot_all[..t_len * lowrank];
        fwht_f32_batch(down_all, lowrank, t_len, rot);
        &*rot
    } else {
        &*down_all
    };
    let up_all = &mut b.hc_up_all[..t_len * hc_hidden];
    hc.up.matmat(up_in, t_len, up_all);

    let mixed_all = &mut b.mixed_all[..t_len * hidden];
    if t_len >= 2 {
        let up_ptr = SendMutPtr(up_all.as_mut_ptr());
        pool::par_chunks_mut(mixed_all, hidden, |t, m| {
            // SAFETY: Each `t` owns disjoint `up_all[t * hc_hidden..(t + 1) * hc_hidden]`.
            let u_t = unsafe {
                std::slice::from_raw_parts_mut({ up_ptr }.0.add(t * hc_hidden), hc_hidden)
            };
            sigmoid_slice_in_place(u_t);
            m.fill(0.0);
            let x_t = &norm_all[t * hc_hidden..(t + 1) * hc_hidden];
            for c in 0..hc_count {
                let off = c * hidden;
                for d in 0..hidden {
                    m[d] += u_t[off + d] * x_t[off + d];
                }
            }
            for v in m.iter_mut() {
                *v *= inv_hc;
            }
        });
    } else {
        sigmoid_slice_in_place(up_all);
        mixed_all.fill(0.0);
        for c in 0..hc_count {
            let off = c * hidden;
            for d in 0..hidden {
                mixed_all[d] += up_all[off + d] * norm_all[off + d];
            }
        }
        for v in mixed_all.iter_mut() {
            *v *= inv_hc;
        }
    }

    if compute_inject && let Some(inj_w) = &hc.inject {
        let inj_all = &mut b.hc_inject_all[..t_len * hc_count];
        matmat_bf16(inj_w, norm_all, t_len, inj_all);
        for v in inj_all.iter_mut() {
            *v *= inv_hc;
        }
        sigmoid_slice_in_place(inj_all);
        for v in inj_all.iter_mut() {
            *v *= 2.0;
        }
    }
}

fn hc_inject_batch(cfg: &Qwen4Config, t_len: usize, b: &mut BatchScratch) {
    let hc_hidden = cfg.hc_count * cfg.hidden_size;
    let hidden = cfg.hidden_size;
    if t_len >= 2 {
        let h_ro = &b.h_buf[..t_len * hc_hidden];
        let sub_ro = &b.sub_out_all[..t_len * hidden];
        let inj_ro = &b.hc_inject_all[..t_len * cfg.hc_count];
        pool::par_chunks_mut(&mut b.h_next_buf[..t_len * hc_hidden], hc_hidden, |t, out_t| {
            hc_inject(
                &h_ro[t * hc_hidden..(t + 1) * hc_hidden],
                &sub_ro[t * hidden..(t + 1) * hidden],
                &inj_ro[t * cfg.hc_count..(t + 1) * cfg.hc_count],
                out_t,
                cfg,
            );
        });
    } else {
        hc_inject(
            &b.h_buf[..hc_hidden],
            &b.sub_out_all[..hidden],
            &b.hc_inject_all[..cfg.hc_count],
            &mut b.h_next_buf[..hc_hidden],
            cfg,
        );
    }
    std::mem::swap(&mut b.h_buf, &mut b.h_next_buf);
}

fn step_ple_batch(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    state: &mut PleState,
    tokens: &[u32],
    b: &mut BatchScratch,
    s: &mut Scratch,
) {
    let t_len = tokens.len();
    let eos = cfg.eos_token_id;
    let ctx_len = cfg.ngram_size - 1;
    let ple_dim = cfg.ple_embed_dim;
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let inv_sqrt_hidden = (hidden as f32).sqrt().recip();

    for (t, &token_id) in tokens.iter().enumerate() {
        let mut shifted = [0_i64; 8];
        shifted[0] = token_id as i64;
        for k in 1..cfg.ngram_size {
            shifted[k] = if k <= state.hist_len {
                state.hist[state.hist_len - k] as i64
            } else {
                eos as i64
            };
        }
        if token_id == eos {
            state.hist_len = 0;
        } else if state.hist_len < ctx_len {
            state.hist[state.hist_len] = token_id;
            state.hist_len += 1;
        } else {
            state.hist.copy_within(1..ctx_len, 0);
            state.hist[ctx_len - 1] = token_id;
        }
        let emb_t = &mut b.ple_emb_all[t * ple_dim..(t + 1) * ple_dim];
        for ngram in 2..=cfg.ngram_size {
            let mut mixed = shifted[0].wrapping_mul(ple.layer_multipliers[0]);
            for pos in 1..ngram {
                mixed ^= shifted[pos].wrapping_mul(ple.layer_multipliers[pos]);
            }
            let start_h = (ngram - 2) * cfg.heads_per_ngram;
            let end_h = start_h + cfg.heads_per_ngram;
            for h_idx in start_h..end_h {
                let vocab = ple.ngram_heads_vocab_sizes[h_idx];
                let offset = ple.ngram_heads_offsets[h_idx];
                let row = (offset + mixed.rem_euclid(vocab)) as usize;
                let shard_idx = row / ple.rows_per_shard;
                let local_row = row % ple.rows_per_shard;
                let row_bytes = ple.ngram_shards[shard_idx].row_bytes(local_row, ple.head_dim);
                let dst = &mut emb_t[h_idx * ple.head_dim..(h_idx + 1) * ple.head_dim];
                state.row_cache.get_or_decode(row, row_bytes, dst);
            }
        }
    }

    let emb_all = &b.ple_emb_all[..t_len * ple_dim];
    let key_all = &mut b.ple_key_raw_all[..t_len * hc_hidden];
    let val_all = &mut b.ple_val_all[..t_len * hidden];
    matmat_bf16(&ple.key_proj, emb_all, t_len, key_all);
    matmat_bf16(&ple.value_proj, emb_all, t_len, val_all);

    let k_size = cfg.ple_conv_kernel_size;
    let dilation = cfg.ngram_size;
    let state_len = (k_size - 1) * dilation;
    for t in 0..t_len {
        let h_t = &mut b.h_buf[t * hc_hidden..(t + 1) * hc_hidden];
        let key_t = &key_all[t * hc_hidden..(t + 1) * hc_hidden];
        let val_t = &val_all[t * hidden..(t + 1) * hidden];
        rmsnorm_one_centered(key_t, &ple.norm_key, Some(hidden), cfg.rms_norm_eps, &mut s.ple_key_norm_buf);
        rmsnorm_one_centered(h_t, &ple.norm_query, Some(hidden), cfg.rms_norm_eps, &mut s.ple_query_norm_buf);
        for c in 0..hc_count {
            let off = c * hidden;
            let k_c = &s.ple_key_norm_buf[off..off + hidden];
            let q_c = &s.ple_query_norm_buf[off..off + hidden];
            let raw_gate: f32 =
                k_c.iter().zip(q_c).map(|(&kv, &qv)| kv * qv).sum::<f32>() * inv_sqrt_hidden;
            let sign = if raw_gate > 0.0 {
                1.0_f32
            } else if raw_gate < 0.0 {
                -1.0_f32
            } else {
                0.0_f32
            };
            let shaped_gate = sigmoid(raw_gate.abs().max(1e-6).sqrt() * sign);
            for d in 0..hidden {
                s.ple_gated_buf[off + d] = shaped_gate * val_t[d];
            }
        }
        rmsnorm_one_centered(
            &s.ple_gated_buf,
            &ple.norm_conv,
            Some(hidden),
            cfg.rms_norm_eps,
            &mut s.ple_conv_in_buf,
        );
        for ch in 0..hc_hidden {
            let w = &ple.conv1d[ch * k_size..(ch + 1) * k_size];
            let st = &mut state.conv_state[ch * state_len..(ch + 1) * state_len];
            let x_cur = s.ple_conv_in_buf[ch];
            let mut acc = w[k_size - 1] * x_cur;
            for j in 0..(k_size - 1) {
                acc += w[j] * st[j * dilation];
            }
            s.ple_conv_out_buf[ch] = silu(acc);
            st.copy_within(1..state_len, 0);
            st[state_len - 1] = x_cur;
        }
        for i in 0..hc_hidden {
            h_t[i] += s.ple_gated_buf[i] + s.ple_conv_out_buf[i];
        }
    }
}

fn step_gdn_batch(
    cfg: &Qwen4Config,
    gdn: &GatedDeltaNetWeights,
    conv_state: &mut [f32],
    recurrent_state: &mut [f32],
    t_len: usize,
    b: &mut BatchScratch,
) {
    let h = cfg.hidden_size;
    let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let conv_dim = key_dim * 2 + val_dim;
    let nv = cfg.linear_num_value_heads;

    let x_all = &b.mixed_all[..t_len * h];
    let need_rot = gdn.in_proj_qkv.is_fwht() || gdn.in_proj_z.is_fwht();
    let x_rot = &mut b.mixed_rot_all[..t_len * h];
    if need_rot {
        fwht_f32_batch(x_all, h, t_len, x_rot);
    }

    let qkv_all = &mut b.gdn_qkv_all[..t_len * conv_dim];
    let z_all = &mut b.gdn_z_all[..t_len * val_dim];
    let b_all = &mut b.gdn_b_all[..t_len * nv];
    let a_all = &mut b.gdn_a_all[..t_len * nv];

    matmat_fused_par(
        &mut [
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
            (&gdn.in_proj_b, x_all, b_all),
            (&gdn.in_proj_a, x_all, a_all),
        ],
        t_len,
    );

    let k_size = cfg.linear_conv_kernel_dim;
    let state_len = k_size - 1;
    let k_head_dim = cfg.linear_key_head_dim;
    let v_head_dim = cfg.linear_value_head_dim;
    let q_scale = (k_head_dim as f32).sqrt().recip();

    for t in 0..t_len {
        let qkv_t = &mut qkv_all[t * conv_dim..(t + 1) * conv_dim];
        for (ch, qkv_val) in qkv_t.iter_mut().enumerate() {
            let w = &gdn.conv1d[ch * k_size..(ch + 1) * k_size];
            let st = &mut conv_state[ch * state_len..(ch + 1) * state_len];
            let x_cur = *qkv_val;
            let mut acc = w[k_size - 1] * x_cur;
            for j in 0..state_len {
                acc += w[j] * st[j];
            }
            st.copy_within(1..state_len, 0);
            st[state_len - 1] = x_cur;
            *qkv_val = acc;
        }
        silu_slice_in_place(qkv_t);
        let (q_all, rest) = qkv_t.split_at_mut(key_dim);
        let (k_all, _) = rest.split_at_mut(key_dim);
        for kh in 0..cfg.linear_num_key_heads {
            let qh = &mut q_all[kh * k_head_dim..(kh + 1) * k_head_dim];
            l2norm_in_place(qh, 1e-6);
            for v in qh.iter_mut() {
                *v *= q_scale;
            }
            let kh_vec = &mut k_all[kh * k_head_dim..(kh + 1) * k_head_dim];
            l2norm_in_place(kh_vec, 1e-6);
        }
    }

    let v_per_k = nv / cfg.linear_num_key_heads;
    let eps = cfg.rms_norm_eps;
    let gate_act = cfg.output_gate_act;
    let qkv_ro = &*qkv_all;
    let z_ro = &*z_all;
    let b_ro = &*b_all;
    let a_ro = &*a_all;

    let heads_out_ptr = SendMutPtr(b.gdn_heads_out_all.as_mut_ptr());
    pool::par_chunks_mut(recurrent_state, k_head_dim * v_head_dim, |vh, s_mat| {
        let kh = vh / v_per_k;
        let mut kv_mem = [0.0_f32; 256];
        let mut delta = [0.0_f32; 256];
        let out_p = heads_out_ptr;
        for t in 0..t_len {
            let qkv_t = &qkv_ro[t * conv_dim..(t + 1) * conv_dim];
            let q_vec = &qkv_t[kh * k_head_dim..(kh + 1) * k_head_dim];
            let k_vec = &qkv_t[key_dim + kh * k_head_dim..key_dim + (kh + 1) * k_head_dim];
            let v_vec =
                &qkv_t[key_dim * 2 + vh * v_head_dim..key_dim * 2 + (vh + 1) * v_head_dim];

            let beta = sigmoid(b_ro[t * nv + vh]);
            let decay =
                (-gdn.a_log[vh].exp() * softplus(a_ro[t * nv + vh] + gdn.dt_bias[vh])).exp();

            let kv_s = &mut kv_mem[..v_head_dim];
            kv_s.fill(0.0);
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
            // SAFETY: Each `vh` owns disjoint `[t * val_dim + vh * v_head_dim .. + v_head_dim]`.
            let out_head = unsafe {
                std::slice::from_raw_parts_mut(
                    { out_p }.0.add(t * val_dim + vh * v_head_dim),
                    v_head_dim,
                )
            };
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
            rmsnorm_gated_in_place(
                out_head,
                &z_ro[t * val_dim + vh * v_head_dim..t * val_dim + (vh + 1) * v_head_dim],
                &gdn.norm,
                eps,
                gate_act,
            );
        }
    });

    let heads_out_all = &b.gdn_heads_out_all[..t_len * val_dim];

    let out_in = if gdn.out_proj.is_fwht() {
        let rot = &mut b.gdn_out_rot_all[..t_len * val_dim];
        fwht_f32_batch(heads_out_all, val_dim, t_len, rot);
        &*rot
    } else {
        heads_out_all
    };
    gdn.out_proj
        .matmat(out_in, t_len, &mut b.sub_out_all[..t_len * h]);
}

#[allow(clippy::too_many_arguments)]
fn step_qsa_batch(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    base_pos: usize,
    t_len: usize,
    state: &mut AttnState,
    b: &mut BatchScratch,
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

    let h = cfg.hidden_size;
    let hd = cfg.head_dim;
    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let o_in = n_q * hd;
    let kv_out = n_kv * hd;
    let i_hd = cfg.indexer_head_dim;
    let i_nq = cfg.indexer_n_heads;
    let i_qk_out = (i_nq + cfg.indexer_kv_heads) * i_hd;
    let rope_half = rope_inv_freq.len();
    let eps = cfg.rms_norm_eps;
    let compress_ratio = cfg.indexer_compress_ratio;
    let scale = (hd as f32).sqrt().recip();
    let kv_groups = n_q / n_kv;
    let group_budget = cfg.indexer_budget / compress_ratio;
    let inv_sqrt_ihd = (i_hd as f32).sqrt().recip();

    let x_all = &b.mixed_all[..t_len * h];
    let need_rot = qsa.q_proj.is_fwht() || qsa.k_proj.is_fwht() || qsa.v_proj.is_fwht();
    let x_rot = &mut b.mixed_rot_all[..t_len * h];
    if need_rot {
        fwht_f32_batch(x_all, h, t_len, x_rot);
    }

    let qg_all = &mut b.qsa_qg_all[..t_len * o_in * 2];
    let k_all = &mut b.qsa_k_all[..t_len * kv_out];
    let v_all = &mut b.qsa_v_all[..t_len * kv_out];
    let iqk_all = &mut b.qsa_iqk_all[..t_len * i_qk_out];

    matmat_fused_par(
        &mut [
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
            (&qsa.index_qk_proj, x_all, iqk_all),
        ],
        t_len,
    );

    let attn_out_all = &mut b.qsa_attn_out_all[..t_len * o_in];
    let mut k_tmp = [0.0_f32; 512];

    for t in 0..t_len {
        let pos = base_pos + t;
        let cos = &b.cos_all[t * rope_half..(t + 1) * rope_half];
        let sin = &b.sin_all[t * rope_half..(t + 1) * rope_half];
        let qg_t = &qg_all[t * o_in * 2..(t + 1) * o_in * 2];
        for qh in 0..n_q {
            let qg_off = qh * hd * 2;
            let q_dst = &mut s.qsa_q_buf[qh * hd..(qh + 1) * hd];
            rmsnorm_one_centered(&qg_t[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
            apply_partial_rope_in_place(q_dst, cos, sin);
            s.qsa_gate_buf[qh * hd..(qh + 1) * hd]
                .copy_from_slice(&qg_t[qg_off + hd..qg_off + hd * 2]);
        }

        let k_write_start = k_cache.len();
        k_cache.resize(k_write_start + kv_out, 0);
        let k_t = &k_all[t * kv_out..(t + 1) * kv_out];
        for kh in 0..n_kv {
            let k_dst_f32 = &mut k_tmp[..hd];
            rmsnorm_one_centered(&k_t[kh * hd..(kh + 1) * hd], &qsa.k_norm, None, eps, k_dst_f32);
            apply_partial_rope_in_place(k_dst_f32, cos, sin);
            let k_dst = &mut k_cache[k_write_start + kh * hd..k_write_start + (kh + 1) * hd];
            for (dst, &src) in k_dst.iter_mut().zip(k_dst_f32.iter()) {
                *dst = f32_to_f16(src);
            }
        }
        let v_write_start = v_cache.len();
        v_cache.resize(v_write_start + kv_out, 0);
        let v_t = &v_all[t * kv_out..(t + 1) * kv_out];
        for (dst, &src) in v_cache[v_write_start..].iter_mut().zip(v_t.iter()) {
            *dst = f32_to_f16(src);
        }

        let iqk_t = &iqk_all[t * i_qk_out..(t + 1) * i_qk_out];
        for iq_h in 0..i_nq {
            let iq_dst = &mut s.qsa_iq_buf[iq_h * i_hd..(iq_h + 1) * i_hd];
            rmsnorm_one_centered(&iqk_t[iq_h * i_hd..(iq_h + 1) * i_hd], &qsa.index_q_norm, None, eps, iq_dst);
            apply_partial_rope_in_place(iq_dst, cos, sin);
        }
        let ik = &iqk_t[i_nq * i_hd..(i_nq + 1) * i_hd];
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

        let kv_len = pos + 1;
        let complete_groups = kv_len / compress_ratio;
        s.qsa_sel_pos_buf.clear();
        if complete_groups <= group_budget {
            s.qsa_sel_pos_buf.extend(0..kv_len);
        } else {
            s.qsa_scores_buf.clear();
            for g in 0..complete_groups {
                let gk = &compressed_k[g * i_hd..(g + 1) * i_hd];
                let mut sum = 0.0_f32;
                for iq_h in 0..i_nq {
                    let iq_vec = &s.qsa_iq_buf[iq_h * i_hd..(iq_h + 1) * i_hd];
                    let dot: f32 = iq_vec.iter().zip(gk).map(|(&qv, &kv)| qv * kv).sum();
                    sum += dot.max(0.0);
                }
                s.qsa_scores_buf.push((sum * inv_sqrt_ihd, g));
            }
            s.qsa_scores_buf
                .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, g) in s.qsa_scores_buf.iter().take(group_budget) {
                let base = g * compress_ratio;
                s.qsa_sel_pos_buf.extend(base..base + compress_ratio);
            }
            s.qsa_sel_pos_buf.extend(complete_groups * compress_ratio..kv_len);
        }

        let sel = &s.qsa_sel_pos_buf;
        let out_t = &mut attn_out_all[t * o_in..(t + 1) * o_in];
        if sel.len() >= 16 && n_q >= 4 {
            let q_all_ref = &s.qsa_q_buf;
            let g_all_ref = &s.qsa_gate_buf;
            pool::par_chunks_mut(out_t, hd, |qh, out_h| {
                QSA_SCORES_TLS.with(|cell| {
                    let mut scores = cell.borrow_mut();
                    let kvh = qh / kv_groups;
                    let q_vec = &q_all_ref[qh * hd..(qh + 1) * hd];
                    let g_vec = &g_all_ref[qh * hd..(qh + 1) * hd];
                    scores.resize(sel.len(), 0.0);
                    for (idx, &kt) in sel.iter().enumerate() {
                        let k_vec = &k_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                        scores[idx] = dot_f16_f32(q_vec, k_vec) * scale;
                    }
                    softmax_in_place(&mut scores);
                    out_h.fill(0.0);
                    for (&w, &kt) in scores.iter().zip(sel.iter()) {
                        let v_vec = &v_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                        axpy_f16_f32(out_h, w, v_vec);
                    }
                    for d in 0..hd {
                        out_h[d] *= sigmoid(g_vec[d]);
                    }
                });
            });
        } else {
            s.qsa_attn_scores_buf.resize(sel.len(), 0.0);
            for qh in 0..n_q {
                let kvh = qh / kv_groups;
                let q_vec = &s.qsa_q_buf[qh * hd..(qh + 1) * hd];
                let g_vec = &s.qsa_gate_buf[qh * hd..(qh + 1) * hd];
                for (idx, &kt) in sel.iter().enumerate() {
                    let k_vec = &k_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    s.qsa_attn_scores_buf[idx] = dot_f16_f32(q_vec, k_vec) * scale;
                }
                softmax_in_place(&mut s.qsa_attn_scores_buf);
                let out_h = &mut out_t[qh * hd..(qh + 1) * hd];
                out_h.fill(0.0);
                for (&w, &kt) in s.qsa_attn_scores_buf.iter().zip(sel.iter()) {
                    let v_vec = &v_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    axpy_f16_f32(out_h, w, v_vec);
                }
                for d in 0..hd {
                    out_h[d] *= sigmoid(g_vec[d]);
                }
            }
        }
    }

    let out_in = if qsa.o_proj.is_fwht() {
        let rot = &mut b.qsa_out_rot_all[..t_len * o_in];
        fwht_f32_batch(attn_out_all, o_in, t_len, rot);
        &*rot
    } else {
        &*attn_out_all
    };
    qsa.o_proj
        .matmat(out_in, t_len, &mut b.sub_out_all[..t_len * h]);
}

fn step_moe_batch(
    cfg: &Qwen4Config,
    moe: &MoeWeights,
    t_len: usize,
    b: &mut BatchScratch,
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

    for bucket in b.moe_buckets.iter_mut().take(n_exp) {
        bucket.clear();
    }
    b.moe_tok_counts[..t_len].fill(0);
    let topk = &mut b.moe_topk_buf;
    for t in 0..t_len {
        let router = &mut router_all[t * n_exp..(t + 1) * n_exp];
        softmax_in_place(router);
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
            for &mut (_, ref mut w) in topk.iter_mut() {
                *w *= inv;
            }
        }
        for &(exp_idx, weight) in topk.iter() {
            b.moe_buckets[exp_idx].push((t, weight));
        }
    }

    let sh_mid = &mut b.moe_sh_gate_rot_all[..t_len * i_sh];
    swiglu_slice(sh_gate_all, sh_up_all, sh_mid);
    let sh_dn_in = if moe.shared_down.is_fwht() {
        fwht_f32_batch(sh_mid, i_sh, t_len, sh_gate_all);
        &*sh_gate_all
    } else {
        &*sh_mid
    };
    moe.shared_down.matmat(sh_dn_in, t_len, sh_out_all);

    for t in 0..t_len {
        let sh_scale = sigmoid(dot_bf16_f32(
            moe.shared_expert_gate.bytes(),
            &x_all[t * h..(t + 1) * h],
        ));
        let src = &sh_out_all[t * h..(t + 1) * h];
        let dst = &mut b.sub_out_all[t * h..(t + 1) * h];
        for d in 0..h {
            dst[d] = src[d] * sh_scale;
        }
    }

    let x_exp_gu = if moe.experts_gate_up.is_fwht() {
        &*x_rot
    } else {
        x_all
    };
    let use_indexed = moe.experts_gate_up.is_w8_r16();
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
            if use_indexed {
                b.moe_tok_indices[p] = t;
            } else {
                b.moe_exp_x_all[p * h..(p + 1) * h]
                    .copy_from_slice(&x_exp_gu[t * h..(t + 1) * h]);
            }
            let slot_idx = b.moe_tok_counts[t];
            b.moe_tok_pairs[t * k_exp + slot_idx] = (p, weight);
            b.moe_tok_counts[t] = slot_idx + 1;
        }
        total_pairs += n_tok;
    }

    let dn_fwht = moe.experts_down.is_fwht();
    if use_indexed {
        matmat_experts_indexed_par(
            &moe.experts_gate_up,
            specs,
            x_exp_gu,
            t_len,
            &b.moe_tok_indices[..total_pairs],
            &mut b.moe_exp_gu_all[..total_pairs * 2 * i_moe],
        );
    } else {
        matmat_experts_par(
            &moe.experts_gate_up,
            specs,
            &b.moe_exp_x_all[..total_pairs * h],
            &mut b.moe_exp_gu_all[..total_pairs * 2 * i_moe],
        );
    }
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
    matmat_experts_par(
        &moe.experts_down,
        specs,
        &b.moe_exp_dn_in_all[..total_pairs * i_moe],
        &mut b.moe_exp_out_all[..total_pairs * h],
    );

    let exp_out_ro = &b.moe_exp_out_all[..total_pairs * h];
    let tok_pairs_ro = &b.moe_tok_pairs[..t_len * k_exp];
    let tok_counts_ro = &b.moe_tok_counts[..t_len];
    if t_len >= 2 {
        pool::par_chunks_mut(&mut b.sub_out_all[..t_len * h], h, |t, dst| {
            let cnt = tok_counts_ro[t];
            for &(p, weight) in &tok_pairs_ro[t * k_exp..t * k_exp + cnt] {
                let src = &exp_out_ro[p * h..(p + 1) * h];
                for d in 0..h {
                    dst[d] += weight * src[d];
                }
            }
        });
    } else {
        let dst = &mut b.sub_out_all[..h];
        let cnt = tok_counts_ro[0];
        for &(p, weight) in &tok_pairs_ro[..cnt] {
            let src = &exp_out_ro[p * h..(p + 1) * h];
            for d in 0..h {
                dst[d] += weight * src[d];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn hc_mix_only(
    cfg: &Qwen4Config,
    hc: &HyperConnectionWeights,
    hyper_input: &[f32],
    norm_buf: &mut [f32],
    norm_rot_buf: &mut [f32],
    down_buf: &mut [f32],
    down_rot_buf: &mut [f32],
    up_buf: &mut [f32],
    mixed_out: &mut [f32],
    inject_out: Option<&mut Vec<f32>>,
) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let inv_hc = 1.0 / (hc_count as f32);

    rmsnorm_one_centered(hyper_input, &hc.hc_norm, Some(hidden), cfg.rms_norm_eps, norm_buf);
    if hc.down.is_fwht() {
        fwht_f32(norm_buf, norm_rot_buf);
        hc.down.matvec(norm_rot_buf, down_buf);
    } else {
        hc.down.matvec(norm_buf, down_buf);
    }
    for v in down_buf.iter_mut() {
        *v *= inv_hc;
    }
    silu_slice_in_place(down_buf);
    if hc.up.is_fwht() {
        fwht_f32(down_buf, down_rot_buf);
        hc.up.matvec(down_rot_buf, up_buf);
    } else {
        hc.up.matvec(down_buf, up_buf);
    }
    sigmoid_slice_in_place(up_buf);

    mixed_out.fill(0.0);
    for c in 0..hc_count {
        let off = c * hidden;
        let u = &up_buf[off..off + hidden];
        let x = &norm_buf[off..off + hidden];
        for d in 0..hidden {
            mixed_out[d] += u[d] * x[d];
        }
    }
    for v in mixed_out.iter_mut() {
        *v *= inv_hc;
    }

    if let (Some(inj_w), Some(inj_out)) = (&hc.inject, inject_out) {
        matvec_bf16(inj_w, norm_buf, inj_out);
        for v in inj_out.iter_mut() {
            *v *= inv_hc;
        }
        sigmoid_slice_in_place(inj_out);
        for v in inj_out.iter_mut() {
            *v *= 2.0;
        }
    }
}

fn hc_inject(
    hyper_input: &[f32],
    sub_out: &[f32],
    inject_w: &[f32],
    out: &mut [f32],
    cfg: &Qwen4Config,
) {
    let hidden = cfg.hidden_size;
    for (c, &w) in inject_w.iter().enumerate().take(cfg.hc_count) {
        let off = c * hidden;
        for d in 0..hidden {
            out[off + d] = hyper_input[off + d] + sub_out[d] * w;
        }
    }
}

fn step_ple(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    state: &mut PleState,
    token_id: u32,
    s: &mut Scratch,
) {
    let eos = cfg.eos_token_id;
    let ctx_len = cfg.ngram_size - 1;
    let mut shifted = [0_i64; 8];
    assert!(cfg.ngram_size <= shifted.len());
    shifted[0] = token_id as i64;
    for k in 1..cfg.ngram_size {
        shifted[k] = if k <= state.hist_len {
            state.hist[state.hist_len - k] as i64
        } else {
            eos as i64
        };
    }

    if token_id == eos {
        state.hist_len = 0;
    } else if state.hist_len < ctx_len {
        state.hist[state.hist_len] = token_id;
        state.hist_len += 1;
    } else {
        state.hist.copy_within(1..ctx_len, 0);
        state.hist[ctx_len - 1] = token_id;
    }

    for ngram in 2..=cfg.ngram_size {
        let mut mixed = shifted[0].wrapping_mul(ple.layer_multipliers[0]);
        for pos in 1..ngram {
            mixed ^= shifted[pos].wrapping_mul(ple.layer_multipliers[pos]);
        }
        let start_h = (ngram - 2) * cfg.heads_per_ngram;
        let end_h = start_h + cfg.heads_per_ngram;
        for h_idx in start_h..end_h {
            let vocab = ple.ngram_heads_vocab_sizes[h_idx];
            let offset = ple.ngram_heads_offsets[h_idx];
            let row = (offset + mixed.rem_euclid(vocab)) as usize;
            let shard_idx = row / ple.rows_per_shard;
            let local_row = row % ple.rows_per_shard;
            let row_bytes = ple.ngram_shards[shard_idx].row_bytes(local_row, ple.head_dim);
            let dst = &mut s.ple_emb_buf[h_idx * ple.head_dim..(h_idx + 1) * ple.head_dim];
            state.row_cache.get_or_decode(row, row_bytes, dst);
        }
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
        let raw_gate: f32 = k_c.iter().zip(q_c).map(|(&kv, &qv)| kv * qv).sum::<f32>() * inv_sqrt_hidden;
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
    let state_len = (k_size - 1) * dilation;
    for ch in 0..hc_hidden {
        let w = &ple.conv1d[ch * k_size..(ch + 1) * k_size];
        let st = &mut state.conv_state[ch * state_len..(ch + 1) * state_len];
        let x_cur = s.ple_conv_in_buf[ch];
        let mut acc = w[k_size - 1] * x_cur;
        for j in 0..(k_size - 1) {
            acc += w[j] * st[j * dilation];
        }
        s.ple_conv_out_buf[ch] = silu(acc);
        st.copy_within(1..state_len, 0);
        st[state_len - 1] = x_cur;
    }

    for i in 0..hc_hidden {
        s.h_buf[i] += s.ple_gated_buf[i] + s.ple_conv_out_buf[i];
    }
}

fn step_gdn(
    cfg: &Qwen4Config,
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
        (&gdn.in_proj_b, x, &mut s.gdn_b_buf),
        (&gdn.in_proj_a, x, &mut s.gdn_a_buf),
    ]);

    let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let conv_dim = key_dim * 2 + val_dim;
    let k_size = cfg.linear_conv_kernel_dim;
    let state_len = k_size - 1;

    for ch in 0..conv_dim {
        let w = &gdn.conv1d[ch * k_size..(ch + 1) * k_size];
        let st = &mut conv_state[ch * state_len..(ch + 1) * state_len];
        let x_cur = s.gdn_qkv_buf[ch];
        let mut acc = w[k_size - 1] * x_cur;
        for j in 0..state_len {
            acc += w[j] * st[j];
        }
        st.copy_within(1..state_len, 0);
        st[state_len - 1] = x_cur;
        s.gdn_qkv_buf[ch] = acc;
    }
    silu_slice_in_place(&mut s.gdn_qkv_buf[..conv_dim]);

    let (q_all, rest) = s.gdn_qkv_buf.split_at_mut(key_dim);
    let (k_all, v_all) = rest.split_at_mut(key_dim);
    let k_head_dim = cfg.linear_key_head_dim;
    let v_head_dim = cfg.linear_value_head_dim;
    let q_scale = (k_head_dim as f32).sqrt().recip();

    for kh in 0..cfg.linear_num_key_heads {
        let qh = &mut q_all[kh * k_head_dim..(kh + 1) * k_head_dim];
        l2norm_in_place(qh, 1e-6);
        for v in qh.iter_mut() {
            *v *= q_scale;
        }
        let kh_vec = &mut k_all[kh * k_head_dim..(kh + 1) * k_head_dim];
        l2norm_in_place(kh_vec, 1e-6);
    }

    let v_per_k = cfg.linear_num_value_heads / cfg.linear_num_key_heads;
    let gdn_b = &s.gdn_b_buf;
    let gdn_a = &s.gdn_a_buf;
    let gdn_z = &s.gdn_z_buf;
    let eps = cfg.rms_norm_eps;
    let gate_act = cfg.output_gate_act;

    let heads_out_ptr = SendMutPtr(s.gdn_heads_out_buf.as_mut_ptr());
    pool::par_chunks_mut(recurrent_state, k_head_dim * v_head_dim, |vh, s_mat| {
        // SAFETY: Each `vh` owns disjoint `[vh * v_head_dim..(vh + 1) * v_head_dim)`.
        let out_head = unsafe {
            std::slice::from_raw_parts_mut({ heads_out_ptr }.0.add(vh * v_head_dim), v_head_dim)
        };
        let kh = vh / v_per_k;
            let q_vec = &q_all[kh * k_head_dim..(kh + 1) * k_head_dim];
            let k_vec = &k_all[kh * k_head_dim..(kh + 1) * k_head_dim];
            let v_vec = &v_all[vh * v_head_dim..(vh + 1) * v_head_dim];

            let beta = sigmoid(gdn_b[vh]);
            let decay = (-gdn.a_log[vh].exp() * softplus(gdn_a[vh] + gdn.dt_bias[vh])).exp();

            let mut kv_mem = [0.0_f32; 256];
            let kv_mem = &mut kv_mem[..v_head_dim];

            for k_i in 0..k_head_dim {
                let row = &mut s_mat[k_i * v_head_dim..(k_i + 1) * v_head_dim];
                let k_val = k_vec[k_i];
                for v_j in 0..v_head_dim {
                    let decayed = row[v_j] * decay;
                    row[v_j] = decayed;
                    kv_mem[v_j] += decayed * k_val;
                }
            }

            let mut delta = [0.0_f32; 256];
            let delta = &mut delta[..v_head_dim];
            for v_j in 0..v_head_dim {
                delta[v_j] = (v_vec[v_j] - kv_mem[v_j]) * beta;
            }

            out_head.fill(0.0);
            for k_i in 0..k_head_dim {
                let row = &mut s_mat[k_i * v_head_dim..(k_i + 1) * v_head_dim];
                let k_val = k_vec[k_i];
                let q_val = q_vec[k_i];
                for v_j in 0..v_head_dim {
                    let updated = row[v_j] + k_val * delta[v_j];
                    row[v_j] = updated;
                    out_head[v_j] += updated * q_val;
                }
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
        (&qsa.index_qk_proj, x, &mut s.qsa_iqk_buf),
    ]);

    for h in 0..n_q {
        let qg_off = h * hd * 2;
        let q_dst = &mut s.qsa_q_buf[h * hd..(h + 1) * hd];
        rmsnorm_one_centered(&s.qsa_qg_buf[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
        apply_partial_rope_in_place(q_dst, &s.cos_buf, &s.sin_buf);
        s.qsa_gate_buf[h * hd..(h + 1) * hd]
            .copy_from_slice(&s.qsa_qg_buf[qg_off + hd..qg_off + hd * 2]);
    }

    let k_stride = n_kv * hd;
    let k_write_start = k_cache.len();
    k_cache.resize(k_write_start + k_stride, 0);
    let mut k_tmp = [0.0_f32; 512];
    for kh in 0..n_kv {
        let k_dst_f32 = &mut k_tmp[..hd];
        rmsnorm_one_centered(&s.qsa_k_buf[kh * hd..(kh + 1) * hd], &qsa.k_norm, None, eps, k_dst_f32);
        apply_partial_rope_in_place(k_dst_f32, &s.cos_buf, &s.sin_buf);
        let k_dst = &mut k_cache[k_write_start + kh * hd..k_write_start + (kh + 1) * hd];
        for (dst, &src) in k_dst.iter_mut().zip(k_dst_f32.iter()) {
            *dst = f32_to_f16(src);
        }
    }
    let v_write_start = v_cache.len();
    v_cache.resize(v_write_start + k_stride, 0);
    for (dst, &src) in v_cache[v_write_start..].iter_mut().zip(s.qsa_v_buf.iter()) {
        *dst = f32_to_f16(src);
    }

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
        s.qsa_scores_buf.clear();
        for g in 0..complete_groups {
            let gk = &compressed_k[g * i_hd..(g + 1) * i_hd];
            let mut sum = 0.0_f32;
            for h in 0..i_nq {
                let iq_h = &s.qsa_iq_buf[h * i_hd..(h + 1) * i_hd];
                let dot: f32 = iq_h.iter().zip(gk).map(|(&qv, &kv)| qv * kv).sum();
                sum += dot.max(0.0);
            }
            s.qsa_scores_buf.push((sum * inv_sqrt_ihd, g));
        }
        s.qsa_scores_buf
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, g) in s.qsa_scores_buf.iter().take(group_budget) {
            let base = g * compress_ratio;
            s.qsa_sel_pos_buf.extend(base..base + compress_ratio);
        }
        s.qsa_sel_pos_buf.extend(complete_groups * compress_ratio..kv_len);
    }

    let scale = (hd as f32).sqrt().recip();
    let kv_groups = n_q / n_kv;
    let sel = &s.qsa_sel_pos_buf;
    let q_all = &s.qsa_q_buf;
    let g_all = &s.qsa_gate_buf;

    if sel.len() >= 16 && n_q >= 4 {
        pool::par_chunks_mut(&mut s.qsa_attn_out_buf, hd, |qh, out_h| {
            QSA_SCORES_TLS.with(|cell| {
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
                for d in 0..hd {
                    out_h[d] *= sigmoid(g_vec[d]);
                }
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
            for d in 0..hd {
                out_h[d] *= sigmoid(g_vec[d]);
            }
        }
    }

    if qsa.o_proj.is_fwht() {
        fwht_f32(&s.qsa_attn_out_buf, &mut s.qsa_out_rot_buf);
        qsa.o_proj.matvec(&s.qsa_out_rot_buf, &mut s.sub_out_buf);
    } else {
        qsa.o_proj.matvec(&s.qsa_attn_out_buf, &mut s.sub_out_buf);
    }
}

fn step_moe(
    cfg: &Qwen4Config,
    layer_idx: usize,
    moe: &MoeWeights,
    s: &mut Scratch,
    hebbian: Option<&mut HebbianDownAdapter>,
) {
    let x = &s.mixed_buf;
    let h = cfg.hidden_size;
    let i_sh = cfg.shared_expert_intermediate_size;
    let i_moe = cfg.moe_intermediate_size;

    if moe.shared_gate.is_fwht() || moe.shared_up.is_fwht() || moe.experts_gate_up.is_fwht() {
        fwht_f32(x, &mut s.mixed_rot_buf);
    }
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
    matvec_fused_par(&mut [
        (&moe.gate, x, router),
        (&moe.shared_gate, x_sh_gate, &mut s.moe_sh_gate_buf),
        (&moe.shared_up, x_sh_up, &mut s.moe_sh_up_buf),
    ]);
    softmax_in_place(router);

    s.moe_topk_buf.clear();
    for (idx, &prob) in router.iter().enumerate() {
        if s.moe_topk_buf.len() < cfg.num_experts_per_tok {
            s.moe_topk_buf.push((idx, prob));
            if s.moe_topk_buf.len() == cfg.num_experts_per_tok {
                s.moe_topk_buf
                    .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            }
        } else if let Some(&last) = s.moe_topk_buf.last()
            && (prob > last.1 || (prob == last.1 && idx < last.0))
        {
            s.moe_topk_buf[cfg.num_experts_per_tok - 1] = (idx, prob);
            s.moe_topk_buf
                .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
    }

    if cfg.norm_topk_prob {
        let sum: f32 = s.moe_topk_buf.iter().map(|&(_, w)| w).sum();
        let inv = sum.recip();
        for &mut (_, ref mut w) in &mut s.moe_topk_buf {
            *w *= inv;
        }
    }

    swiglu_in_place(&mut s.moe_sh_gate_buf[..i_sh], &s.moe_sh_up_buf[..i_sh]);
    if moe.shared_down.is_fwht() {
        fwht_f32(&s.moe_sh_gate_buf[..i_sh], &mut s.moe_sh_gate_rot_buf[..i_sh]);
        moe.shared_down
            .matvec(&s.moe_sh_gate_rot_buf[..i_sh], &mut s.moe_sh_out_buf);
    } else {
        moe.shared_down
            .matvec(&s.moe_sh_gate_buf[..i_sh], &mut s.moe_sh_out_buf);
    }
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

    let topk = &s.moe_topk_buf;
    let mut gu_jobs: Vec<(usize, &[f32], &mut [f32])> = s
        .moe_exp_gu_buf
        .chunks_mut(2 * i_moe)
        .zip(topk.iter())
        .map(|(gu_buf, &(exp_idx, _))| (exp_idx, x_exp_gu.as_slice(), gu_buf))
        .collect();
    matvec_experts_par(&moe.experts_gate_up, &mut gu_jobs);
    drop(gu_jobs);

    let dn_fwht = moe.experts_down.is_fwht();
    for gu_buf in s.moe_exp_gu_buf.chunks_mut(2 * i_moe).take(topk.len()) {
        let (gate, up) = gu_buf.split_at_mut(i_moe);
        swiglu_in_place(gate, up);
        if dn_fwht {
            fwht_f32_in_place(&mut gu_buf[..i_moe]);
        }
    }

    let mut dn_jobs: Vec<(usize, &[f32], &mut [f32])> = s
        .moe_exp_gu_buf
        .chunks(2 * i_moe)
        .zip(s.moe_exp_out_buf.chunks_mut(h))
        .zip(topk.iter())
        .map(|((gu_buf, out_buf), &(exp_idx, _))| (exp_idx, &gu_buf[..i_moe], out_buf))
        .collect();
    matvec_experts_par(&moe.experts_down, &mut dn_jobs);
    drop(dn_jobs);

    for (slot, &(_exp_idx, weight)) in topk.iter().enumerate() {
        let out_buf = &s.moe_exp_out_buf[slot * h..(slot + 1) * h];
        for d in 0..h {
            s.sub_out_buf[d] += weight * out_buf[d];
        }
    }
}
