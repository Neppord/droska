//! GPU-resident model weights uploaded once into `DEVICE_LOCAL` Vulkan VRAM slabs.

use crate::error::InferError;
use crate::model::{
    DecoderLayerWeights, GatedDeltaNetWeights, HyperConnectionWeights, LayerAttn, MoeWeights,
    PleWeights, QsaWeights, Qwen4Model,
};
use crate::quant::{
    ExpertWeight, FwhtW8RcStorage, LinearWeight, W8R16Buf, W8R16_BLOCK_BYTES, W8_GROUP,
};
use crate::safetensors::Bf16Tensor;

use super::cmd::CmdRecorder;
use super::memory::{
    GpuBuffer, StagingBuffer, VramAllocator, split_fwht_w4_g64_for_gpu, split_w8_g64_for_gpu,
};

#[inline]
pub(crate) fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[inline]
pub(crate) fn u16_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[inline]
pub(crate) fn u32_as_bytes(s: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[inline]
pub(crate) fn u64_as_bytes(s: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[inline]
pub(crate) fn f32_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

pub enum GpuLinearWeight {
    Bf16 {
        w: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    FwhtW8Rc {
        w: GpuBuffer,
        row_scales: GpuBuffer,
        col_scales: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    FwhtW4G64 {
        scales: GpuBuffer,
        nibbles: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    W8G64 {
        scales: GpuBuffer,
        weights: GpuBuffer,
        rows: usize,
        cols: usize,
    },
}

impl GpuLinearWeight {
    #[inline]
    pub fn is_fwht(&self) -> bool {
        matches!(self, Self::FwhtW8Rc { .. } | Self::FwhtW4G64 { .. })
    }

    #[inline]
    pub fn is_fwht_w8_rc(&self) -> bool {
        matches!(self, Self::FwhtW8Rc { .. })
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::Bf16 { rows, .. }
            | Self::FwhtW8Rc { rows, .. }
            | Self::FwhtW4G64 { rows, .. }
            | Self::W8G64 { rows, .. } => *rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::Bf16 { cols, .. }
            | Self::FwhtW8Rc { cols, .. }
            | Self::FwhtW4G64 { cols, .. }
            | Self::W8G64 { cols, .. } => *cols,
        }
    }
}

pub enum GpuExpertWeight {
    Bf16 {
        w: GpuBuffer,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    FwhtW8Rc {
        w: GpuBuffer,
        row_scales: GpuBuffer,
        col_scales: GpuBuffer,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    FwhtW4G64 {
        scales: GpuBuffer,
        nibbles: GpuBuffer,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
    W8G64 {
        scales: GpuBuffer,
        weights: GpuBuffer,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
}

impl GpuExpertWeight {
    #[inline]
    pub fn is_fwht(&self) -> bool {
        matches!(self, Self::FwhtW8Rc { .. } | Self::FwhtW4G64 { .. })
    }

    #[inline]
    pub fn is_fwht_w8_rc(&self) -> bool {
        matches!(self, Self::FwhtW8Rc { .. })
    }
}

pub struct GpuHcWeights {
    pub hc_norm: GpuBuffer,
    pub down: GpuLinearWeight,
    pub up: GpuLinearWeight,
    pub inject: Option<GpuBuffer>,
}

pub struct GpuPleWeights {
    pub key_proj: GpuLinearWeight,
    pub value_proj: GpuLinearWeight,
    pub norm_key: GpuBuffer,
    pub norm_query: GpuBuffer,
    pub norm_conv: GpuBuffer,
    pub conv1d_t: GpuBuffer,
}

pub struct GpuGdnWeights {
    pub in_proj_qkv: GpuLinearWeight,
    pub in_proj_z: GpuLinearWeight,
    pub in_proj_b: GpuLinearWeight,
    pub in_proj_a: GpuLinearWeight,
    pub conv1d_soa: GpuBuffer,
    pub neg_exp_a: GpuBuffer,
    pub dt_bias: GpuBuffer,
    pub norm: GpuBuffer,
    pub out_proj: GpuLinearWeight,
}

pub struct GpuQsaWeights {
    pub q_proj: GpuLinearWeight,
    pub k_proj: GpuLinearWeight,
    pub v_proj: GpuLinearWeight,
    pub o_proj: GpuLinearWeight,
    pub q_norm: GpuBuffer,
    pub k_norm: GpuBuffer,
    pub index_qk_proj: GpuLinearWeight,
    pub index_q_norm: GpuBuffer,
    pub index_k_norm: GpuBuffer,
}

pub struct GpuMoeWeights {
    pub num_experts: usize,
    pub gate: GpuLinearWeight,
    pub experts_gate_up: GpuExpertWeight,
    pub experts_down: GpuExpertWeight,
    pub shared_gate: GpuLinearWeight,
    pub shared_up: GpuLinearWeight,
    pub shared_down: GpuLinearWeight,
    pub shared_expert_gate: GpuBuffer,
}

pub enum GpuLayerAttn {
    Linear(GpuGdnWeights),
    Full(GpuQsaWeights),
    None,
}

pub struct GpuLayerWeights {
    pub ple: Option<GpuPleWeights>,
    pub attn_hc: Option<GpuHcWeights>,
    pub attn: GpuLayerAttn,
    pub mlp_hc: GpuHcWeights,
    pub mlp: GpuMoeWeights,
}

pub struct GpuModelWeights {
    alloc: VramAllocator,
    pub embed_tokens: GpuBuffer,
    pub rope_inv_freq: GpuBuffer,
    pub layers: Vec<GpuLayerWeights>,
    pub final_hc: GpuHcWeights,
    pub lm_head: GpuLinearWeight,
}

impl GpuModelWeights {
    pub fn allocated_bytes(&self) -> u64 {
        self.alloc.allocated_bytes()
    }

    pub fn upload_from_model(
        mut alloc: VramAllocator,
        staging: &mut StagingBuffer,
        cmd: &mut CmdRecorder,
        model: &Qwen4Model,
    ) -> Result<Self, InferError> {
        let embed_tokens = upload_bytes(&mut alloc, staging, cmd, model.embed_tokens.bytes())?;
        let rope_inv_freq = upload_f32(&mut alloc, staging, cmd, &model.rope_inv_freq)?;
        let lm_head = upload_linear(&mut alloc, staging, cmd, &model.lm_head)?;
        let final_hc = upload_hc(&mut alloc, staging, cmd, &model.final_hc)?;

        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            layers.push(upload_layer(&mut alloc, staging, cmd, layer)?);
        }

        Ok(Self {
            alloc,
            embed_tokens,
            rope_inv_freq,
            layers,
            final_hc,
            lm_head,
        })
    }
}

fn upload_bytes(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    bytes: &[u8],
) -> Result<GpuBuffer, InferError> {
    let buf = alloc.alloc(bytes.len() as u64)?;
    alloc.upload_bytes(staging, cmd, &buf, bytes)?;
    Ok(buf)
}

fn upload_f32(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    data: &[f32],
) -> Result<GpuBuffer, InferError> {
    upload_bytes(alloc, staging, cmd, f32_as_bytes(data))
}

fn upload_bf16_tensor(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    t: &Bf16Tensor,
) -> Result<GpuLinearWeight, InferError> {
    let rows = t.shape[0];
    let cols = t.shape[1];
    let w = upload_bytes(alloc, staging, cmd, t.bytes())?;
    Ok(GpuLinearWeight::Bf16 { w, rows, cols })
}

fn unpack_fwht_w8_rc_raw_i8(
    storage: &FwhtW8RcStorage,
    num_experts: usize,
    rows: usize,
    cols: usize,
) -> Vec<u8> {
    match storage {
        FwhtW8RcStorage::RawI8(raw) => raw.bytes().to_vec(),
        FwhtW8RcStorage::Vnni(buf) => {
            let mut out = vec![0u8; num_experts * rows * cols];
            let mut row_tmp = vec![0i8; cols];
            for e in 0..num_experts {
                for r in 0..rows {
                    buf.decode_row_raw(e, r, cols, &mut row_tmp);
                    let dst_off = (e * rows + r) * cols;
                    let dst = &mut out[dst_off..dst_off + cols];
                    for (d, &s) in dst.iter_mut().zip(row_tmp.iter()) {
                        *d = s as u8;
                    }
                }
            }
            out
        }
    }
}

fn unpad_rc_row_scales(row_scales: &[f32], num_experts: usize, rows: usize) -> Vec<f32> {
    let padded_rows = rows.div_ceil(32) * 32;
    assert_eq!(row_scales.len(), num_experts * padded_rows);
    let mut out = Vec::with_capacity(num_experts * rows);
    for e in 0..num_experts {
        let start = e * padded_rows;
        out.extend_from_slice(&row_scales[start..start + rows]);
    }
    out
}

fn unpack_w8_r16_for_gpu(
    r16: &W8R16Buf,
    num_experts: usize,
    rows: usize,
    cols: usize,
) -> (Vec<u16>, Vec<u8>) {
    assert!(cols.is_multiple_of(W8_GROUP));
    let ng = cols / W8_GROUP;
    let n_rg = rows.div_ceil(32);
    let total_groups = num_experts * rows * ng;
    let mut scales = vec![0u16; total_groups];
    let mut weights = vec![0u8; total_groups * W8_GROUP];
    let src = r16.bytes();
    let src_exp_stride = n_rg * ng * W8R16_BLOCK_BYTES;
    for e in 0..num_experts {
        let e_src = &src[e * src_exp_stride..(e + 1) * src_exp_stride];
        for r in 0..rows {
            let rg = r / 32;
            let lr = r & 31;
            let half = lr >> 4;
            let lane = lr & 15;
            for g in 0..ng {
                let blk = &e_src[(rg * ng + g) * W8R16_BLOCK_BYTES..];
                let sc_off = 2048 + lr * 2;
                let sc = u16::from_le_bytes([blk[sc_off], blk[sc_off + 1]]);
                let g_idx = (e * rows + r) * ng + g;
                scales[g_idx] = sc;
                let dst = &mut weights[g_idx * W8_GROUP..(g_idx + 1) * W8_GROUP];
                for q in 0..16 {
                    let s_off = q * 128 + half * 64 + lane * 4;
                    for c in 0..4 {
                        dst[q * 4 + c] = blk[s_off + c] ^ 0x80;
                    }
                }
            }
        }
    }
    (scales, weights)
}

fn upload_linear(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    w: &LinearWeight,
) -> Result<GpuLinearWeight, InferError> {
    match w {
        LinearWeight::Bf16(t) => upload_bf16_tensor(alloc, staging, cmd, t),
        LinearWeight::FwhtW8Rc {
            storage,
            row_scales,
            col_scales,
            rows,
            cols,
        } => {
            let raw_bytes = match storage {
                FwhtW8RcStorage::RawI8(raw) => upload_bytes(alloc, staging, cmd, raw.bytes())?,
                FwhtW8RcStorage::Vnni(_) => {
                    let unpacked = unpack_fwht_w8_rc_raw_i8(storage, 1, *rows, *cols);
                    upload_bytes(alloc, staging, cmd, &unpacked)?
                }
            };
            let rs_unpadded = unpad_rc_row_scales(row_scales, 1, *rows);
            let rs_buf = upload_f32(alloc, staging, cmd, &rs_unpadded)?;
            let cs_buf = upload_f32(alloc, staging, cmd, col_scales)?;
            Ok(GpuLinearWeight::FwhtW8Rc {
                w: raw_bytes,
                row_scales: rs_buf,
                col_scales: cs_buf,
                rows: *rows,
                cols: *cols,
            })
        }
        LinearWeight::FwhtW4G64 { data, rows, cols } => {
            let (scales_u16, nibbles) = split_fwht_w4_g64_for_gpu(data.bytes(), 1, *rows, *cols);
            let sc_buf = upload_bytes(alloc, staging, cmd, u16_as_bytes(&scales_u16))?;
            let nb_buf = upload_bytes(alloc, staging, cmd, &nibbles)?;
            Ok(GpuLinearWeight::FwhtW4G64 {
                scales: sc_buf,
                nibbles: nb_buf,
                rows: *rows,
                cols: *cols,
            })
        }
        LinearWeight::W8G64 { data, rows, cols } => {
            let (scales_u16, weights_i8) = split_w8_g64_for_gpu(data.bytes(), 1, *rows, *cols);
            let sc_buf = upload_bytes(alloc, staging, cmd, u16_as_bytes(&scales_u16))?;
            let w_buf = upload_bytes(alloc, staging, cmd, &weights_i8)?;
            Ok(GpuLinearWeight::W8G64 {
                scales: sc_buf,
                weights: w_buf,
                rows: *rows,
                cols: *cols,
            })
        }
        LinearWeight::W8R16 { r16, rows, cols } => {
            let (scales_u16, weights_i8) = unpack_w8_r16_for_gpu(r16, 1, *rows, *cols);
            let sc_buf = upload_bytes(alloc, staging, cmd, u16_as_bytes(&scales_u16))?;
            let w_buf = upload_bytes(alloc, staging, cmd, &weights_i8)?;
            Ok(GpuLinearWeight::W8G64 {
                scales: sc_buf,
                weights: w_buf,
                rows: *rows,
                cols: *cols,
            })
        }
        LinearWeight::FwhtRegD4G32 { .. } => Err(InferError::InvalidWeights(
            "FwhtRegD4G32 is not supported on the Vulkan backend".into(),
        )),
    }
}

fn upload_expert(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    w: &ExpertWeight,
) -> Result<GpuExpertWeight, InferError> {
    match w {
        ExpertWeight::Bf16(t) => {
            let num_experts = t.shape[0];
            let rows = t.shape[1];
            let cols = t.shape[2];
            let buf = upload_bytes(alloc, staging, cmd, t.bytes())?;
            Ok(GpuExpertWeight::Bf16 {
                w: buf,
                num_experts,
                rows,
                cols,
            })
        }
        ExpertWeight::FwhtW8Rc {
            storage,
            row_scales,
            col_scales,
            num_experts,
            rows,
            cols,
        } => {
            let raw_bytes = match storage {
                FwhtW8RcStorage::RawI8(raw) => upload_bytes(alloc, staging, cmd, raw.bytes())?,
                FwhtW8RcStorage::Vnni(_) => {
                    let unpacked = unpack_fwht_w8_rc_raw_i8(storage, *num_experts, *rows, *cols);
                    upload_bytes(alloc, staging, cmd, &unpacked)?
                }
            };
            let rs_unpadded = unpad_rc_row_scales(row_scales, *num_experts, *rows);
            let rs_buf = upload_f32(alloc, staging, cmd, &rs_unpadded)?;
            let cs_buf = upload_f32(alloc, staging, cmd, col_scales)?;
            Ok(GpuExpertWeight::FwhtW8Rc {
                w: raw_bytes,
                row_scales: rs_buf,
                col_scales: cs_buf,
                num_experts: *num_experts,
                rows: *rows,
                cols: *cols,
            })
        }
        ExpertWeight::FwhtW4G64 {
            data,
            num_experts,
            rows,
            cols,
        } => {
            let (scales_u16, nibbles) =
                split_fwht_w4_g64_for_gpu(data.bytes(), *num_experts, *rows, *cols);
            let sc_buf = upload_bytes(alloc, staging, cmd, u16_as_bytes(&scales_u16))?;
            let nb_buf = upload_bytes(alloc, staging, cmd, &nibbles)?;
            Ok(GpuExpertWeight::FwhtW4G64 {
                scales: sc_buf,
                nibbles: nb_buf,
                num_experts: *num_experts,
                rows: *rows,
                cols: *cols,
            })
        }
        ExpertWeight::W8G64 {
            data,
            num_experts,
            rows,
            cols,
        } => {
            let (scales_u16, weights_i8) =
                split_w8_g64_for_gpu(data.bytes(), *num_experts, *rows, *cols);
            let sc_buf = upload_bytes(alloc, staging, cmd, u16_as_bytes(&scales_u16))?;
            let w_buf = upload_bytes(alloc, staging, cmd, &weights_i8)?;
            Ok(GpuExpertWeight::W8G64 {
                scales: sc_buf,
                weights: w_buf,
                num_experts: *num_experts,
                rows: *rows,
                cols: *cols,
            })
        }
        ExpertWeight::W8R16 {
            r16,
            num_experts,
            rows,
            cols,
        } => {
            let (scales_u16, weights_i8) = unpack_w8_r16_for_gpu(r16, *num_experts, *rows, *cols);
            let sc_buf = upload_bytes(alloc, staging, cmd, u16_as_bytes(&scales_u16))?;
            let w_buf = upload_bytes(alloc, staging, cmd, &weights_i8)?;
            Ok(GpuExpertWeight::W8G64 {
                scales: sc_buf,
                weights: w_buf,
                num_experts: *num_experts,
                rows: *rows,
                cols: *cols,
            })
        }
        ExpertWeight::FwhtRegD4G32 { .. } => Err(InferError::InvalidWeights(
            "FwhtRegD4G32 expert weights are not supported on the Vulkan backend".into(),
        )),
    }
}

fn upload_hc(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    hc: &HyperConnectionWeights,
) -> Result<GpuHcWeights, InferError> {
    Ok(GpuHcWeights {
        hc_norm: upload_f32(alloc, staging, cmd, &hc.hc_norm)?,
        down: upload_linear(alloc, staging, cmd, &hc.down)?,
        up: upload_linear(alloc, staging, cmd, &hc.up)?,
        inject: match &hc.inject {
            Some(inj) => Some(upload_f32(alloc, staging, cmd, inj)?),
            None => None,
        },
    })
}

fn upload_ple(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    ple: &PleWeights,
) -> Result<GpuPleWeights, InferError> {
    Ok(GpuPleWeights {
        key_proj: upload_bf16_tensor(alloc, staging, cmd, &ple.key_proj)?,
        value_proj: upload_bf16_tensor(alloc, staging, cmd, &ple.value_proj)?,
        norm_key: upload_f32(alloc, staging, cmd, &ple.norm_key)?,
        norm_query: upload_f32(alloc, staging, cmd, &ple.norm_query)?,
        norm_conv: upload_f32(alloc, staging, cmd, &ple.norm_conv)?,
        conv1d_t: upload_f32(alloc, staging, cmd, &ple.conv1d_t)?,
    })
}

fn upload_gdn(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    gdn: &GatedDeltaNetWeights,
) -> Result<GpuGdnWeights, InferError> {
    Ok(GpuGdnWeights {
        in_proj_qkv: upload_linear(alloc, staging, cmd, &gdn.in_proj_qkv)?,
        in_proj_z: upload_linear(alloc, staging, cmd, &gdn.in_proj_z)?,
        in_proj_b: upload_linear(alloc, staging, cmd, &gdn.in_proj_b)?,
        in_proj_a: upload_linear(alloc, staging, cmd, &gdn.in_proj_a)?,
        conv1d_soa: upload_f32(alloc, staging, cmd, &gdn.conv1d_soa)?,
        neg_exp_a: upload_f32(alloc, staging, cmd, &gdn.neg_exp_a)?,
        dt_bias: upload_f32(alloc, staging, cmd, &gdn.dt_bias)?,
        norm: upload_f32(alloc, staging, cmd, &gdn.norm)?,
        out_proj: upload_linear(alloc, staging, cmd, &gdn.out_proj)?,
    })
}

fn upload_qsa(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    qsa: &QsaWeights,
) -> Result<GpuQsaWeights, InferError> {
    Ok(GpuQsaWeights {
        q_proj: upload_linear(alloc, staging, cmd, &qsa.q_proj)?,
        k_proj: upload_linear(alloc, staging, cmd, &qsa.k_proj)?,
        v_proj: upload_linear(alloc, staging, cmd, &qsa.v_proj)?,
        o_proj: upload_linear(alloc, staging, cmd, &qsa.o_proj)?,
        q_norm: upload_f32(alloc, staging, cmd, &qsa.q_norm)?,
        k_norm: upload_f32(alloc, staging, cmd, &qsa.k_norm)?,
        index_qk_proj: upload_linear(alloc, staging, cmd, &qsa.index_qk_proj)?,
        index_q_norm: upload_f32(alloc, staging, cmd, &qsa.index_q_norm)?,
        index_k_norm: upload_f32(alloc, staging, cmd, &qsa.index_k_norm)?,
    })
}

fn upload_moe(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    moe: &MoeWeights,
) -> Result<GpuMoeWeights, InferError> {
    Ok(GpuMoeWeights {
        num_experts: moe.num_experts,
        gate: upload_linear(alloc, staging, cmd, &moe.gate)?,
        experts_gate_up: upload_expert(alloc, staging, cmd, &moe.experts_gate_up)?,
        experts_down: upload_expert(alloc, staging, cmd, &moe.experts_down)?,
        shared_gate: upload_linear(alloc, staging, cmd, &moe.shared_gate)?,
        shared_up: upload_linear(alloc, staging, cmd, &moe.shared_up)?,
        shared_down: upload_linear(alloc, staging, cmd, &moe.shared_down)?,
        shared_expert_gate: upload_bytes(alloc, staging, cmd, moe.shared_expert_gate.bytes())?,
    })
}

fn upload_layer(
    alloc: &mut VramAllocator,
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    layer: &DecoderLayerWeights,
) -> Result<GpuLayerWeights, InferError> {
    let ple = match &layer.ple {
        Some(p) => Some(upload_ple(alloc, staging, cmd, p)?),
        None => None,
    };
    let attn_hc = match &layer.attn_hc {
        Some(hc) => Some(upload_hc(alloc, staging, cmd, hc)?),
        None => None,
    };
    let attn = match &layer.attn {
        LayerAttn::Linear(gdn) => GpuLayerAttn::Linear(upload_gdn(alloc, staging, cmd, gdn)?),
        LayerAttn::Full(qsa) => GpuLayerAttn::Full(upload_qsa(alloc, staging, cmd, qsa)?),
        LayerAttn::None => GpuLayerAttn::None,
    };
    let mlp_hc = upload_hc(alloc, staging, cmd, &layer.mlp_hc)?;
    let mlp = upload_moe(alloc, staging, cmd, &layer.mlp)?;
    Ok(GpuLayerWeights {
        ple,
        attn_hc,
        attn,
        mlp_hc,
        mlp,
    })
}
