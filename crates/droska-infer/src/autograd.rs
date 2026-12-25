//! Full-backbone LoRA adapter (`DRSKLR02`), transposed quantized weight matmuls,
//! layer-boundary activation-checkpointed Qwen4 reverse-mode autograd, batched/parallelized
//! sequence kernels, incremental `DecodeCache` forward, and MuonAll+AdamW OPD optimizer.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::config::{GateActivation, LayerType, Qwen4Config};
use crate::error::InferError;
use crate::model::{
    AttnState, DecodeCache, GatedDeltaNetWeights, HyperConnectionWeights, LayerAttn, MoeWeights,
    PleState, PleWeights, Qwen4Model, QsaWeights, SlotForwardItem,
};
use crate::opd::{OpdLossMode, OpdTarget, opd_scalar_rkl_step_into, opd_topk_hybrid_kl_step_into};
use crate::ops::{
    apply_partial_rope_in_place, axpy_bf16_f32, axpy_f16_f32, axpy_f32, compute_rope_cos_sin,
    decode_bf16_slice, dot_bf16_f32, dot_f16_f32, f32_to_f16, l2norm_in_place,
    rmsnorm_gated_in_place, rmsnorm_one_centered, sigmoid, silu, softmax_in_place, softplus,
    swiglu_slice,
};
use crate::pool;
use crate::quant::{
    ExpertWeight, LinearWeight, decode_row_fwht_reg_d4_g32, decode_row_fwht_w4_g64,
    decode_row_w8_g64, fwht_f32_in_place, fwht_reg_d4_row_bytes, fwht_w4_row_bytes,
    w8_row_bytes,
};
use crate::safetensors::Bf16Tensor;
use crate::train::{AdamWState, LoraLinear, MuonAllState, clip_grad_norm};

const BACKBONE_LORA_MAGIC: &[u8; 8] = b"DRSKLR02";
const BACKBONE_LORA_VERSION: u32 = 2;
const BACKBONE_LORA_MIN_HEADER: u64 = 8 + 4 + 8 * 4;
const SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;
const PAR_MATMUL_WORK_THRESHOLD: usize = 16_384;
const ROW_TILE: usize = 16;
const PREFILL_CHUNK: usize = 256;

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

// SAFETY: Callers partition output buffers into strictly disjoint index ranges across worker tasks.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

/// Initialization configuration for [`Qwen4BackboneLora`].
#[derive(Debug, Clone, Copy)]
pub struct BackboneLoraConfig {
    pub rank: usize,
    pub alpha: f32,
    pub seed: u64,
    pub include_routed_experts: bool,
}

#[derive(Debug, Clone)]
pub struct HcLora {
    pub down: LoraLinear,
    pub up: LoraLinear,
}

#[derive(Debug, Clone)]
pub struct PleLora {
    pub key_proj: LoraLinear,
    pub value_proj: LoraLinear,
}

#[derive(Debug, Clone)]
pub struct GdnLora {
    pub in_proj_qkv: LoraLinear,
    pub in_proj_z: LoraLinear,
    pub out_proj: LoraLinear,
}

#[derive(Debug, Clone)]
pub struct QsaLora {
    pub q_proj: LoraLinear,
    pub k_proj: LoraLinear,
    pub v_proj: LoraLinear,
    pub o_proj: LoraLinear,
}

#[derive(Debug, Clone)]
pub enum LayerAttnLora {
    Linear(GdnLora),
    Full(QsaLora),
    None,
}

#[derive(Debug, Clone)]
pub struct MoeLora {
    pub gate: LoraLinear,
    pub shared_gate: LoraLinear,
    pub shared_up: LoraLinear,
    pub shared_down: LoraLinear,
    pub experts_gate_up: Option<Vec<LoraLinear>>,
    pub experts_down: Option<Vec<LoraLinear>>,
}

#[derive(Debug, Clone)]
pub struct LayerLora {
    pub ple: Option<PleLora>,
    pub attn_hc: Option<HcLora>,
    pub attn: LayerAttnLora,
    pub mlp_hc: HcLora,
    pub moe: MoeLora,
}

/// Full-backbone LoRA adapter attached to every transformer block, `final_hc`, and `lm_head`.
#[derive(Debug, Clone)]
pub struct Qwen4BackboneLora {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub lm_head_vocab_size: usize,
    pub dropped_attn_layers: Vec<usize>,
    pub layers: Vec<LayerLora>,
    pub final_hc: HcLora,
    pub lm_head: LoraLinear,
}

impl Qwen4BackboneLora {
    /// Allocate a zero-delta full-backbone LoRA adapter matching `model`'s exact layout.
    pub fn new(model: &Qwen4Model, cfg: BackboneLoraConfig) -> Self {
        let mc = &model.config;
        let hidden = mc.hidden_size;
        let hc_hidden = mc.hc_count * hidden;
        let hc_lowrank = mc.hc_lowrank;
        let key_dim = mc.linear_num_key_heads * mc.linear_key_head_dim;
        let val_dim = mc.linear_num_value_heads * mc.linear_value_head_dim;
        let conv_dim = key_dim * 2 + val_dim;
        let q_out = mc.num_attention_heads * mc.head_dim * 2;
        let kv_out = mc.num_key_value_heads * mc.head_dim;
        let o_in = mc.num_attention_heads * mc.head_dim;
        let i_sh = mc.shared_expert_intermediate_size;
        let i_moe = mc.moe_intermediate_size;

        let mut next_idx = 0u64;
        let mut make = |in_dim: usize, out_dim: usize| {
            let s = cfg.seed.wrapping_add(next_idx.wrapping_mul(SEED_STRIDE));
            next_idx += 1;
            LoraLinear::new(in_dim, out_dim, cfg.rank, cfg.alpha, s)
        };

        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let ple = layer.ple.as_ref().map(|_| PleLora {
                key_proj: make(mc.ple_embed_dim, hc_hidden),
                value_proj: make(mc.ple_embed_dim, hidden),
            });
            let attn_hc = layer.attn_hc.as_ref().map(|_| HcLora {
                down: make(hc_hidden, hc_lowrank),
                up: make(hc_lowrank, hc_hidden),
            });
            let attn = match &layer.attn {
                LayerAttn::Linear(_) => LayerAttnLora::Linear(GdnLora {
                    in_proj_qkv: make(hidden, conv_dim),
                    in_proj_z: make(hidden, val_dim),
                    out_proj: make(val_dim, hidden),
                }),
                LayerAttn::Full(_) => LayerAttnLora::Full(QsaLora {
                    q_proj: make(hidden, q_out),
                    k_proj: make(hidden, kv_out),
                    v_proj: make(hidden, kv_out),
                    o_proj: make(o_in, hidden),
                }),
                LayerAttn::None => LayerAttnLora::None,
            };
            let mlp_hc = HcLora {
                down: make(hc_hidden, hc_lowrank),
                up: make(hc_lowrank, hc_hidden),
            };
            let n_exp = layer.mlp.num_experts;
            let (experts_gate_up, experts_down) = if cfg.include_routed_experts {
                let gu = (0..n_exp).map(|_| make(hidden, 2 * i_moe)).collect();
                let dn = (0..n_exp).map(|_| make(i_moe, hidden)).collect();
                (Some(gu), Some(dn))
            } else {
                (None, None)
            };
            let moe = MoeLora {
                gate: make(hidden, n_exp),
                shared_gate: make(hidden, i_sh),
                shared_up: make(hidden, i_sh),
                shared_down: make(i_sh, hidden),
                experts_gate_up,
                experts_down,
            };
            layers.push(LayerLora {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                moe,
            });
        }

        let final_hc = HcLora {
            down: make(hc_hidden, hc_lowrank),
            up: make(hc_lowrank, hc_hidden),
        };
        let lm_head = make(hidden, mc.lm_head_vocab_size);

        Self {
            num_layers: mc.num_hidden_layers,
            hidden_size: mc.hidden_size,
            lm_head_vocab_size: mc.lm_head_vocab_size,
            dropped_attn_layers: mc.dropped_attn_layers.clone(),
            layers,
            final_hc,
            lm_head,
        }
    }

    /// Visit every LoRA matrix in canonical order as `(name, &LoraLinear)`.
    pub fn visit_named<'a>(&'a self, mut f: impl FnMut(String, &'a LoraLinear)) {
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                f(format!("layers.{l}.ple.key_proj"), &ple.key_proj);
                f(format!("layers.{l}.ple.value_proj"), &ple.value_proj);
            }
            if let Some(hc) = &layer.attn_hc {
                f(format!("layers.{l}.attn_hc.down"), &hc.down);
                f(format!("layers.{l}.attn_hc.up"), &hc.up);
            }
            match &layer.attn {
                LayerAttnLora::Linear(gdn) => {
                    f(format!("layers.{l}.gdn.in_proj_qkv"), &gdn.in_proj_qkv);
                    f(format!("layers.{l}.gdn.in_proj_z"), &gdn.in_proj_z);
                    f(format!("layers.{l}.gdn.out_proj"), &gdn.out_proj);
                }
                LayerAttnLora::Full(qsa) => {
                    f(format!("layers.{l}.qsa.q_proj"), &qsa.q_proj);
                    f(format!("layers.{l}.qsa.k_proj"), &qsa.k_proj);
                    f(format!("layers.{l}.qsa.v_proj"), &qsa.v_proj);
                    f(format!("layers.{l}.qsa.o_proj"), &qsa.o_proj);
                }
                LayerAttnLora::None => {}
            }
            f(format!("layers.{l}.mlp_hc.down"), &layer.mlp_hc.down);
            f(format!("layers.{l}.mlp_hc.up"), &layer.mlp_hc.up);
            f(format!("layers.{l}.moe.gate"), &layer.moe.gate);
            f(format!("layers.{l}.moe.shared_gate"), &layer.moe.shared_gate);
            f(format!("layers.{l}.moe.shared_up"), &layer.moe.shared_up);
            f(format!("layers.{l}.moe.shared_down"), &layer.moe.shared_down);
            if let Some(gu) = &layer.moe.experts_gate_up {
                for (e, m) in gu.iter().enumerate() {
                    f(format!("layers.{l}.moe.experts_gate_up.{e}"), m);
                }
            }
            if let Some(dn) = &layer.moe.experts_down {
                for (e, m) in dn.iter().enumerate() {
                    f(format!("layers.{l}.moe.experts_down.{e}"), m);
                }
            }
        }
        f("final_hc.down".to_owned(), &self.final_hc.down);
        f("final_hc.up".to_owned(), &self.final_hc.up);
        f("lm_head".to_owned(), &self.lm_head);
    }

    /// Collect mutable references to all LoRA matrices in canonical order matching [`Self::visit_named`].
    pub fn collect_mut(&mut self) -> Vec<&mut LoraLinear> {
        let mut out = Vec::new();
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                out.push(&mut ple.key_proj);
                out.push(&mut ple.value_proj);
            }
            if let Some(hc) = &mut layer.attn_hc {
                out.push(&mut hc.down);
                out.push(&mut hc.up);
            }
            match &mut layer.attn {
                LayerAttnLora::Linear(gdn) => {
                    out.push(&mut gdn.in_proj_qkv);
                    out.push(&mut gdn.in_proj_z);
                    out.push(&mut gdn.out_proj);
                }
                LayerAttnLora::Full(qsa) => {
                    out.push(&mut qsa.q_proj);
                    out.push(&mut qsa.k_proj);
                    out.push(&mut qsa.v_proj);
                    out.push(&mut qsa.o_proj);
                }
                LayerAttnLora::None => {}
            }
            out.push(&mut layer.mlp_hc.down);
            out.push(&mut layer.mlp_hc.up);
            out.push(&mut layer.moe.gate);
            out.push(&mut layer.moe.shared_gate);
            out.push(&mut layer.moe.shared_up);
            out.push(&mut layer.moe.shared_down);
            if let Some(gu) = &mut layer.moe.experts_gate_up {
                for m in gu {
                    out.push(m);
                }
            }
            if let Some(dn) = &mut layer.moe.experts_down {
                for m in dn {
                    out.push(m);
                }
            }
        }
        out.push(&mut self.final_hc.down);
        out.push(&mut self.final_hc.up);
        out.push(&mut self.lm_head);
        out
    }

    pub fn zero_grad(&mut self) {
        for m in self.collect_mut() {
            m.zero_grad();
        }
    }

    /// Persist all named LoRA matrices and model compatibility header to a `DRSKLR02` file.
    pub fn save_to_file(&self, path: &Path) -> Result<(), InferError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut entries: Vec<(String, &LoraLinear)> = Vec::new();
        self.visit_named(|name, m| entries.push((name, m)));

        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(BACKBONE_LORA_MAGIC)?;
        w.write_all(&BACKBONE_LORA_VERSION.to_le_bytes())?;
        w.write_all(&(self.num_layers as u64).to_le_bytes())?;
        w.write_all(&(self.hidden_size as u64).to_le_bytes())?;
        w.write_all(&(self.lm_head_vocab_size as u64).to_le_bytes())?;
        w.write_all(&(self.dropped_attn_layers.len() as u64).to_le_bytes())?;
        for &idx in &self.dropped_attn_layers {
            w.write_all(&(idx as u64).to_le_bytes())?;
        }
        w.write_all(&(entries.len() as u64).to_le_bytes())?;
        for (name, m) in entries {
            let name_bytes = name.as_bytes();
            w.write_all(&(name_bytes.len() as u64).to_le_bytes())?;
            w.write_all(name_bytes)?;
            w.write_all(&(m.in_dim as u64).to_le_bytes())?;
            w.write_all(&(m.out_dim as u64).to_le_bytes())?;
            w.write_all(&(m.rank as u64).to_le_bytes())?;
            w.write_all(&m.scale.to_le_bytes())?;
            for &v in &m.a {
                w.write_all(&v.to_le_bytes())?;
            }
            for &v in &m.b {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Load and strictly validate a `DRSKLR02` checkpoint against `model`.
    pub fn load_from_file(path: &Path, model: &Qwen4Model) -> Result<Self, InferError> {
        Self::load_from_file_for_config(path, &model.config)
    }

    /// Load and strictly validate a `DRSKLR02` checkpoint against `mc` without loading model weights.
    pub(crate) fn load_from_file_for_config(
        path: &Path,
        mc: &Qwen4Config,
    ) -> Result<Self, InferError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < BACKBONE_LORA_MIN_HEADER {
            return Err(InferError::InvalidConfig(format!(
                "DRSKLR02 checkpoint {} too small ({file_len} bytes)",
                path.display()
            )));
        }
        let mut r = BoundedReader {
            reader: BufReader::new(file),
            remaining: file_len,
        };
        let mut magic = [0u8; 8];
        r.read_exact_bounded(&mut magic)?;
        if &magic != BACKBONE_LORA_MAGIC {
            return Err(InferError::InvalidConfig(format!(
                "invalid DRSKLR02 magic in {}",
                path.display()
            )));
        }
        let version = r.read_u32()?;
        if version != BACKBONE_LORA_VERSION {
            return Err(InferError::InvalidConfig(format!(
                "unsupported DRSKLR02 version {version}"
            )));
        }
        let num_layers = r.read_usize("num_layers")?;
        let hidden_size = r.read_usize("hidden_size")?;
        let lm_head_vocab_size = r.read_usize("lm_head_vocab_size")?;
        let dropped_len = r.read_usize("dropped_attn_layers_len")?;
        let mut dropped_attn_layers = Vec::with_capacity(dropped_len.min(num_layers));
        for _ in 0..dropped_len {
            dropped_attn_layers.push(r.read_usize("dropped_attn_layer")?);
        }

        if num_layers != mc.num_hidden_layers {
            return Err(InferError::ShapeMismatch(format!(
                "DRSKLR02 num_layers {num_layers} != model {}",
                mc.num_hidden_layers
            )));
        }
        if hidden_size != mc.hidden_size {
            return Err(InferError::ShapeMismatch(format!(
                "DRSKLR02 hidden_size {hidden_size} != model {}",
                mc.hidden_size
            )));
        }
        if lm_head_vocab_size != mc.lm_head_vocab_size {
            return Err(InferError::ShapeMismatch(format!(
                "DRSKLR02 lm_head_vocab_size {lm_head_vocab_size} != model {}",
                mc.lm_head_vocab_size
            )));
        }
        if dropped_attn_layers != mc.dropped_attn_layers {
            return Err(InferError::ShapeMismatch(format!(
                "DRSKLR02 dropped_attn_layers {dropped_attn_layers:?} != model {:?}",
                mc.dropped_attn_layers
            )));
        }

        let num_matrices = r.read_usize("num_matrices")?;
        let mut loaded: BTreeMap<String, LoraLinear> = BTreeMap::new();
        for _ in 0..num_matrices {
            let name_len = r.read_usize("name_len")?;
            let name_bytes = r.read_bytes(name_len as u64, "matrix name")?;
            let name = String::from_utf8(name_bytes).map_err(|err| {
                InferError::InvalidConfig(format!("invalid UTF-8 matrix name in DRSKLR02: {err}"))
            })?;
            let in_dim = r.read_usize("in_dim")?;
            let out_dim = r.read_usize("out_dim")?;
            let rank = r.read_usize("rank")?;
            let scale = f32::from_le_bytes(r.read_u32()?.to_le_bytes());
            if in_dim == 0 || out_dim == 0 || rank == 0 {
                return Err(InferError::ShapeMismatch(format!(
                    "DRSKLR02 matrix {name} has zero dimension ({in_dim}, {out_dim}, {rank})"
                )));
            }
            if !scale.is_finite() {
                return Err(InferError::InvalidConfig(format!(
                    "DRSKLR02 matrix {name} scale must be finite, got {scale}"
                )));
            }
            let a_len = rank
                .checked_mul(in_dim)
                .ok_or_else(|| InferError::ShapeMismatch(format!("{name} A size overflow")))?;
            let b_len = out_dim
                .checked_mul(rank)
                .ok_or_else(|| InferError::ShapeMismatch(format!("{name} B size overflow")))?;
            let a = r.read_f32_vec(a_len, "LoRA A")?;
            let b = r.read_f32_vec(b_len, "LoRA B")?;
            if loaded
                .insert(
                    name.clone(),
                    LoraLinear {
                        in_dim,
                        out_dim,
                        rank,
                        scale,
                        a,
                        b,
                        grad_a: vec![0.0; a_len],
                        grad_b: vec![0.0; b_len],
                    },
                )
                .is_some()
            {
                return Err(InferError::InvalidConfig(format!(
                    "duplicate matrix {name} in DRSKLR02"
                )));
            }
        }
        r.expect_eof()?;

        let hidden = mc.hidden_size;
        let hc_hidden = mc.hc_count * hidden;
        let hc_lowrank = mc.hc_lowrank;
        let key_dim = mc.linear_num_key_heads * mc.linear_key_head_dim;
        let val_dim = mc.linear_num_value_heads * mc.linear_value_head_dim;
        let conv_dim = key_dim * 2 + val_dim;
        let q_out = mc.num_attention_heads * mc.head_dim * 2;
        let kv_out = mc.num_key_value_heads * mc.head_dim;
        let o_in = mc.num_attention_heads * mc.head_dim;
        let i_sh = mc.shared_expert_intermediate_size;
        let i_moe = mc.moe_intermediate_size;

        let mut layers = Vec::with_capacity(mc.num_hidden_layers);
        for l in 0..mc.num_hidden_layers {
            let ple = if mc.has_ple(l) {
                Some(PleLora {
                    key_proj: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.ple.key_proj"),
                        mc.ple_embed_dim,
                        hc_hidden,
                    )?,
                    value_proj: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.ple.value_proj"),
                        mc.ple_embed_dim,
                        hidden,
                    )?,
                })
            } else {
                None
            };
            let attn_hc = if mc.layer_types[l] != LayerType::MlpOnly {
                Some(HcLora {
                    down: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.attn_hc.down"),
                        hc_hidden,
                        hc_lowrank,
                    )?,
                    up: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.attn_hc.up"),
                        hc_lowrank,
                        hc_hidden,
                    )?,
                })
            } else {
                None
            };
            let attn = match mc.layer_types[l] {
                LayerType::LinearAttention => LayerAttnLora::Linear(GdnLora {
                    in_proj_qkv: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.gdn.in_proj_qkv"),
                        hidden,
                        conv_dim,
                    )?,
                    in_proj_z: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.gdn.in_proj_z"),
                        hidden,
                        val_dim,
                    )?,
                    out_proj: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.gdn.out_proj"),
                        val_dim,
                        hidden,
                    )?,
                }),
                LayerType::FullAttention => LayerAttnLora::Full(QsaLora {
                    q_proj: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.qsa.q_proj"),
                        hidden,
                        q_out,
                    )?,
                    k_proj: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.qsa.k_proj"),
                        hidden,
                        kv_out,
                    )?,
                    v_proj: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.qsa.v_proj"),
                        hidden,
                        kv_out,
                    )?,
                    o_proj: take_lora(
                        &mut loaded,
                        &format!("layers.{l}.qsa.o_proj"),
                        o_in,
                        hidden,
                    )?,
                }),
                LayerType::MlpOnly => LayerAttnLora::None,
            };
            let mlp_hc = HcLora {
                down: take_lora(
                    &mut loaded,
                    &format!("layers.{l}.mlp_hc.down"),
                    hc_hidden,
                    hc_lowrank,
                )?,
                up: take_lora(
                    &mut loaded,
                    &format!("layers.{l}.mlp_hc.up"),
                    hc_lowrank,
                    hc_hidden,
                )?,
            };
            let n_exp = mc.layer_num_experts[l];
            let gu_prefix = format!("layers.{l}.moe.experts_gate_up.");
            let experts_gate_up = if loaded.keys().any(|k| k.starts_with(&gu_prefix)) {
                let mut vec = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    vec.push(take_lora(
                        &mut loaded,
                        &format!("{gu_prefix}{e}"),
                        hidden,
                        2 * i_moe,
                    )?);
                }
                Some(vec)
            } else {
                None
            };
            let dn_prefix = format!("layers.{l}.moe.experts_down.");
            let experts_down = if loaded.keys().any(|k| k.starts_with(&dn_prefix)) {
                let mut vec = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    vec.push(take_lora(
                        &mut loaded,
                        &format!("{dn_prefix}{e}"),
                        i_moe,
                        hidden,
                    )?);
                }
                Some(vec)
            } else {
                None
            };
            let moe = MoeLora {
                gate: take_lora(&mut loaded, &format!("layers.{l}.moe.gate"), hidden, n_exp)?,
                shared_gate: take_lora(
                    &mut loaded,
                    &format!("layers.{l}.moe.shared_gate"),
                    hidden,
                    i_sh,
                )?,
                shared_up: take_lora(
                    &mut loaded,
                    &format!("layers.{l}.moe.shared_up"),
                    hidden,
                    i_sh,
                )?,
                shared_down: take_lora(
                    &mut loaded,
                    &format!("layers.{l}.moe.shared_down"),
                    i_sh,
                    hidden,
                )?,
                experts_gate_up,
                experts_down,
            };
            layers.push(LayerLora {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                moe,
            });
        }
        let final_hc = HcLora {
            down: take_lora(&mut loaded, "final_hc.down", hc_hidden, hc_lowrank)?,
            up: take_lora(&mut loaded, "final_hc.up", hc_lowrank, hc_hidden)?,
        };
        let lm_head = take_lora(&mut loaded, "lm_head", hidden, mc.lm_head_vocab_size)?;

        if !loaded.is_empty() {
            let unknown: Vec<&str> = loaded.keys().map(String::as_str).collect();
            return Err(InferError::InvalidConfig(format!(
                "unexpected matrix names in DRSKLR02: {unknown:?}"
            )));
        }

        Ok(Self {
            num_layers,
            hidden_size,
            lm_head_vocab_size,
            dropped_attn_layers,
            layers,
            final_hc,
            lm_head,
        })
    }
}

fn take_lora(
    loaded: &mut BTreeMap<String, LoraLinear>,
    name: &str,
    exp_in: usize,
    exp_out: usize,
) -> Result<LoraLinear, InferError> {
    let m = loaded
        .remove(name)
        .ok_or_else(|| InferError::InvalidConfig(format!("missing matrix {name} in DRSKLR02")))?;
    if m.in_dim != exp_in || m.out_dim != exp_out {
        return Err(InferError::ShapeMismatch(format!(
            "DRSKLR02 matrix {name} shape ({}, {}) != expected ({exp_in}, {exp_out})",
            m.in_dim, m.out_dim
        )));
    }
    Ok(m)
}

struct BoundedReader<R> {
    reader: R,
    remaining: u64,
}

impl<R: Read> BoundedReader<R> {
    fn read_exact_bounded(&mut self, buf: &mut [u8]) -> Result<(), InferError> {
        let len = buf.len() as u64;
        if len > self.remaining {
            return Err(InferError::InvalidConfig(
                "unexpected EOF in DRSKLR02 checkpoint".into(),
            ));
        }
        self.reader.read_exact(buf)?;
        self.remaining -= len;
        Ok(())
    }

    fn read_u32(&mut self) -> Result<u32, InferError> {
        let mut buf = [0u8; 4];
        self.read_exact_bounded(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_usize(&mut self, label: &str) -> Result<usize, InferError> {
        let mut buf = [0u8; 8];
        self.read_exact_bounded(&mut buf)?;
        usize::try_from(u64::from_le_bytes(buf))
            .map_err(|_| InferError::InvalidConfig(format!("DRSKLR02 {label} exceeds usize")))
    }

    fn read_bytes(&mut self, byte_len: u64, label: &str) -> Result<Vec<u8>, InferError> {
        if byte_len > self.remaining {
            return Err(InferError::InvalidConfig(format!(
                "DRSKLR02 {label} claims {byte_len} bytes but only {} remain",
                self.remaining
            )));
        }
        let len = usize::try_from(byte_len)
            .map_err(|_| InferError::InvalidConfig(format!("DRSKLR02 {label} exceeds usize")))?;
        let mut raw = vec![0u8; len];
        self.read_exact_bounded(&mut raw)?;
        Ok(raw)
    }

    fn read_f32_vec(&mut self, count: usize, label: &str) -> Result<Vec<f32>, InferError> {
        let byte_len = (count as u64)
            .checked_mul(4)
            .ok_or_else(|| InferError::ShapeMismatch(format!("DRSKLR02 {label} overflow")))?;
        let raw = self.read_bytes(byte_len, label)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    fn expect_eof(&mut self) -> Result<(), InferError> {
        if self.remaining != 0 {
            return Err(InferError::InvalidConfig(format!(
                "trailing bytes in DRSKLR02 checkpoint ({} bytes)",
                self.remaining
            )));
        }
        let mut probe = [0u8; 1];
        if self.reader.read(&mut probe)? != 0 {
            return Err(InferError::InvalidConfig(
                "trailing bytes in DRSKLR02 checkpoint".into(),
            ));
        }
        Ok(())
    }
}

/// Optimizer bundle for [`Qwen4BackboneLora`] (`MuonAllState` for `A`, `AdamWState` for `B`)
/// with global L2 gradient clipping and multi-sequence gradient accumulation.
pub struct BackboneLoraOptimizer {
    pub opt_a: Vec<MuonAllState>,
    pub opt_b: Vec<AdamWState>,
    pub accum_tokens: usize,
}

impl BackboneLoraOptimizer {
    pub fn new(adapter: &Qwen4BackboneLora) -> Self {
        let mut opt_a = Vec::new();
        let mut opt_b = Vec::new();
        adapter.visit_named(|_, m| {
            opt_a.push(MuonAllState::new_matrix(m.rank, m.in_dim));
            opt_b.push(AdamWState::new(m.out_dim * m.rank));
        });
        Self {
            opt_a,
            opt_b,
            accum_tokens: 0,
        }
    }

    pub fn zero_grad(&mut self, adapter: &mut Qwen4BackboneLora) {
        adapter.zero_grad();
        self.accum_tokens = 0;
    }

    /// Accumulate OPD gradients for one sequence (sum over `targets`) and return its mean loss.
    pub fn accumulate_opd_sequence(
        &mut self,
        model: &Qwen4Model,
        adapter: &mut Qwen4BackboneLora,
        token_ids: &[u32],
        targets: &[OpdTarget],
        mode: OpdLossMode,
    ) -> f32 {
        if targets.is_empty() {
            return 0.0;
        }
        let loss_sum = opd_accumulate_backbone_lora(model, adapter, token_ids, targets, mode, 1.0);
        self.accum_tokens += targets.len();
        loss_sum / (targets.len() as f32)
    }

    /// Average accumulated gradients, apply global L2 clipping, step `MuonAll` + `AdamW`,
    /// reset `accum_tokens`, and return the pre-clip global gradient norm.
    pub fn step(
        &mut self,
        adapter: &mut Qwen4BackboneLora,
        lr: f32,
        max_grad_norm: f32,
    ) -> f32 {
        let mut mats = adapter.collect_mut();
        assert_eq!(mats.len(), self.opt_a.len());
        assert_eq!(mats.len(), self.opt_b.len());

        if self.accum_tokens > 0 {
            let inv = (self.accum_tokens as f32).recip();
            for m in mats.iter_mut() {
                for g in &mut m.grad_a {
                    *g *= inv;
                }
                for g in &mut m.grad_b {
                    *g *= inv;
                }
            }
            self.accum_tokens = 0;
        }

        let mut grad_refs: Vec<&mut [f32]> = Vec::with_capacity(mats.len() * 2);
        for m in mats.iter_mut() {
            grad_refs.push(&mut m.grad_a);
            grad_refs.push(&mut m.grad_b);
        }
        let grad_norm = clip_grad_norm(&mut grad_refs, max_grad_norm);
        drop(grad_refs);

        for ((m, opt_a), opt_b) in mats
            .iter_mut()
            .zip(self.opt_a.iter_mut())
            .zip(self.opt_b.iter_mut())
        {
            opt_a.step_update(&mut m.a, &m.grad_a, lr, 0.95, true, 0.0, 6);
            opt_b.step_update(&mut m.b, &m.grad_b, lr, 0.9, 0.999, 1e-8, 0.0);
        }
        grad_norm
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for (&xa, &xb) in ra.iter().zip(rb.iter()) {
        acc += xa * xb;
    }
    acc
}

#[inline]
fn decode_linear_row(w: &LinearWeight, r: usize, cols: usize, row_buf: &mut [f32]) {
    match w {
        LinearWeight::Bf16(t) => decode_bf16_slice(t.row_bytes(r, cols), row_buf),
        LinearWeight::W8G64 { data, .. } => {
            let rb = w8_row_bytes(cols);
            decode_row_w8_g64(data.row_bytes(r, rb), cols, row_buf);
        }
        LinearWeight::FwhtW4G64 { data, .. } => {
            let rb = fwht_w4_row_bytes(cols);
            decode_row_fwht_w4_g64(data.row_bytes(r, rb), cols, row_buf);
        }
        LinearWeight::FwhtRegD4G32 { data, codebook, .. } => {
            let rb = fwht_reg_d4_row_bytes(cols);
            decode_row_fwht_reg_d4_g32(data.row_bytes(r, rb), cols, codebook, row_buf);
        }
    }
}

#[inline]
fn decode_expert_row(
    w: &ExpertWeight,
    expert_base_bytes: &[u8],
    r: usize,
    cols: usize,
    rb: usize,
    row_buf: &mut [f32],
) {
    let row = &expert_base_bytes[r * rb..(r + 1) * rb];
    match w {
        ExpertWeight::Bf16(_) => decode_bf16_slice(row, row_buf),
        ExpertWeight::W8G64 { .. } => decode_row_w8_g64(row, cols, row_buf),
        ExpertWeight::FwhtW4G64 { .. } => decode_row_fwht_w4_g64(row, cols, row_buf),
        ExpertWeight::FwhtRegD4G32 { codebook, .. } => {
            decode_row_fwht_reg_d4_g32(row, cols, codebook, row_buf)
        }
    }
}

#[inline]
fn expert_slice_and_rb(w: &ExpertWeight, expert: usize) -> (&[u8], usize, usize, usize) {
    match w {
        ExpertWeight::Bf16(t) => {
            let rows = t.shape[1];
            let cols = t.shape[2];
            let rb = cols * 2;
            (t.slice_bytes(expert * rows * cols, rows * cols), rows, cols, rb)
        }
        ExpertWeight::W8G64 {
            data,
            num_experts,
            rows,
            cols,
            ..
        } => {
            assert!(expert < *num_experts);
            let rb = w8_row_bytes(*cols);
            (data.slice_bytes(expert * rows * rb, rows * rb), *rows, *cols, rb)
        }
        ExpertWeight::FwhtW4G64 {
            data,
            num_experts,
            rows,
            cols,
        } => {
            assert!(expert < *num_experts);
            let rb = fwht_w4_row_bytes(*cols);
            (data.slice_bytes(expert * rows * rb, rows * rb), *rows, *cols, rb)
        }
        ExpertWeight::FwhtRegD4G32 {
            data,
            num_experts,
            rows,
            cols,
            ..
        } => {
            assert!(expert < *num_experts);
            let rb = fwht_reg_d4_row_bytes(*cols);
            (data.slice_bytes(expert * rows * rb, rows * rb), *rows, *cols, rb)
        }
    }
}

fn rotate_batch_rows(x_batch: &[f32], t_len: usize, cols: usize) -> Vec<f32> {
    let mut x_rot = x_batch.to_vec();
    if t_len > 1 && t_len * cols >= PAR_MATMUL_WORK_THRESHOLD {
        pool::par_chunks_mut(&mut x_rot, cols, |_, row| {
            fwht_f32_in_place(row);
        });
    } else {
        for t in 0..t_len {
            fwht_f32_in_place(&mut x_rot[t * cols..(t + 1) * cols]);
        }
    }
    x_rot
}

#[inline]
fn row_partition(rows: usize, tid: usize, active: usize) -> (usize, usize) {
    let base = rows / active;
    let rem = rows % active;
    let start = tid * base + tid.min(rem);
    let len = base + usize::from(tid < rem);
    (start, start + len)
}

/// Batched row-tiled forward `out_batch = x_batch @ W^T`, parallelized over output rows via
/// `crate::pool` and decoding each weight row once across all `t_len` tokens.
///
/// When `!smooth_w8` and `W` is `W8G64` with a repacked `W8R16Buf`, delegates to `W.matmat`
/// so zero-LoRA inference matches `Qwen4Model` exactly.
fn linear_forward_batch_f32(
    w: &LinearWeight,
    x_batch: &[f32],
    t_len: usize,
    out_batch: &mut [f32],
    smooth_w8: bool,
) {
    let rows = w.rows();
    let cols = w.cols();
    assert_eq!(x_batch.len(), t_len * cols);
    assert_eq!(out_batch.len(), t_len * rows);
    if t_len == 0 {
        return;
    }
    if !smooth_w8 && matches!(w, LinearWeight::W8G64 { r16: Some(_), .. }) {
        w.matmat(x_batch, t_len, out_batch);
        return;
    }

    let x_rot_buf;
    let x_work: &[f32] = if w.is_fwht() {
        x_rot_buf = rotate_batch_rows(x_batch, t_len, cols);
        &x_rot_buf
    } else {
        x_batch
    };

    let work = t_len * rows * cols;
    let n_workers = rows.div_ceil(ROW_TILE).min(pool::num_threads());
    if work < PAR_MATMUL_WORK_THRESHOLD || n_workers <= 1 {
        let mut row_buf = vec![0.0_f32; cols];
        for r in 0..rows {
            decode_linear_row(w, r, cols, &mut row_buf);
            for t in 0..t_len {
                out_batch[t * rows + r] = dot_f32(&row_buf, &x_work[t * cols..(t + 1) * cols]);
            }
        }
        return;
    }

    let out_ptr = SendMutPtr(out_batch.as_mut_ptr());
    pool::parallel_for_static(n_workers, |tid, active| {
        let (r_start, r_end) = row_partition(rows, tid, active);
        let mut row_buf = vec![0.0_f32; cols];
        for r in r_start..r_end {
            decode_linear_row(w, r, cols, &mut row_buf);
            for t in 0..t_len {
                let val = dot_f32(&row_buf, &x_work[t * cols..(t + 1) * cols]);
                // SAFETY: `r` ranges are strictly disjoint across threads.
                unsafe {
                    *{ out_ptr }.0.add(t * rows + r) = val;
                }
            }
        }
    });
}

fn bf16_forward_batch_f32(w: &Bf16Tensor, x_batch: &[f32], t_len: usize, out_batch: &mut [f32]) {
    let rows = w.shape[0];
    let cols = w.shape[1];
    assert_eq!(x_batch.len(), t_len * cols);
    assert_eq!(out_batch.len(), t_len * rows);
    if t_len == 0 {
        return;
    }
    let work = t_len * rows * cols;
    let n_workers = rows.div_ceil(ROW_TILE).min(pool::num_threads());
    if work < PAR_MATMUL_WORK_THRESHOLD || n_workers <= 1 {
        let mut row_buf = vec![0.0_f32; cols];
        for r in 0..rows {
            decode_bf16_slice(w.row_bytes(r, cols), &mut row_buf);
            for t in 0..t_len {
                out_batch[t * rows + r] = dot_f32(&row_buf, &x_batch[t * cols..(t + 1) * cols]);
            }
        }
        return;
    }

    let out_ptr = SendMutPtr(out_batch.as_mut_ptr());
    pool::parallel_for_static(n_workers, |tid, active| {
        let (r_start, r_end) = row_partition(rows, tid, active);
        let mut row_buf = vec![0.0_f32; cols];
        for r in r_start..r_end {
            decode_bf16_slice(w.row_bytes(r, cols), &mut row_buf);
            for t in 0..t_len {
                let val = dot_f32(&row_buf, &x_batch[t * cols..(t + 1) * cols]);
                // SAFETY: `r` ranges are strictly disjoint across threads.
                unsafe {
                    *{ out_ptr }.0.add(t * rows + r) = val;
                }
            }
        }
    });
}

/// Batched row-tiled transpose `d_x_batch += d_out_batch @ W` across all 4 `LinearWeight`
/// encodings, parallelized via `crate::pool` and decoding each active weight row once across
/// all `t_len` tokens.
fn linear_transpose_batch_add(
    w: &LinearWeight,
    d_out_batch: &[f32],
    t_len: usize,
    d_x_batch: &mut [f32],
) {
    let rows = w.rows();
    let cols = w.cols();
    assert_eq!(d_out_batch.len(), t_len * rows);
    assert_eq!(d_x_batch.len(), t_len * cols);
    if t_len == 0 {
        return;
    }
    let is_fwht = w.is_fwht();
    let work = t_len * rows * cols;
    let n_workers = rows.div_ceil(ROW_TILE).min(pool::num_threads());

    if work < PAR_MATMUL_WORK_THRESHOLD || n_workers <= 1 {
        let mut row_buf = vec![0.0_f32; cols];
        if is_fwht {
            let mut acc = vec![0.0_f32; t_len * cols];
            for r in 0..rows {
                let mut decoded = false;
                for t in 0..t_len {
                    let coeff = d_out_batch[t * rows + r];
                    if coeff != 0.0 {
                        if !decoded {
                            decode_linear_row(w, r, cols, &mut row_buf);
                            decoded = true;
                        }
                        axpy_f32(&mut acc[t * cols..(t + 1) * cols], coeff, &row_buf);
                    }
                }
            }
            for t in 0..t_len {
                fwht_f32_in_place(&mut acc[t * cols..(t + 1) * cols]);
            }
            axpy_f32(d_x_batch, 1.0, &acc);
        } else {
            for r in 0..rows {
                let mut decoded = false;
                for t in 0..t_len {
                    let coeff = d_out_batch[t * rows + r];
                    if coeff != 0.0 {
                        if !decoded {
                            decode_linear_row(w, r, cols, &mut row_buf);
                            decoded = true;
                        }
                        axpy_f32(&mut d_x_batch[t * cols..(t + 1) * cols], coeff, &row_buf);
                    }
                }
            }
        }
        return;
    }

    let mut partials: Vec<Vec<f32>> = (0..n_workers).map(|_| vec![0.0_f32; t_len * cols]).collect();
    pool::par_chunks_mut(&mut partials, 1, |tid, slot| {
        let (r_start, r_end) = row_partition(rows, tid, n_workers);
        let acc = &mut slot[0];
        let mut row_buf = vec![0.0_f32; cols];
        for r in r_start..r_end {
            let mut decoded = false;
            for t in 0..t_len {
                let coeff = d_out_batch[t * rows + r];
                if coeff != 0.0 {
                    if !decoded {
                        decode_linear_row(w, r, cols, &mut row_buf);
                        decoded = true;
                    }
                    axpy_f32(&mut acc[t * cols..(t + 1) * cols], coeff, &row_buf);
                }
            }
        }
    });

    if is_fwht {
        let mut rot_sum = partials.pop().unwrap();
        for p in &partials {
            axpy_f32(&mut rot_sum, 1.0, p);
        }
        if t_len > 1 && t_len * cols >= PAR_MATMUL_WORK_THRESHOLD {
            pool::par_chunks_mut(&mut rot_sum, cols, |_, row| {
                fwht_f32_in_place(row);
            });
        } else {
            for t in 0..t_len {
                fwht_f32_in_place(&mut rot_sum[t * cols..(t + 1) * cols]);
            }
        }
        axpy_f32(d_x_batch, 1.0, &rot_sum);
    } else {
        for p in &partials {
            axpy_f32(d_x_batch, 1.0, p);
        }
    }
}

fn bf16_transpose_batch_add(
    w: &Bf16Tensor,
    d_out_batch: &[f32],
    t_len: usize,
    d_x_batch: &mut [f32],
) {
    let rows = w.shape[0];
    let cols = w.shape[1];
    assert_eq!(d_out_batch.len(), t_len * rows);
    assert_eq!(d_x_batch.len(), t_len * cols);
    if t_len == 0 {
        return;
    }
    let work = t_len * rows * cols;
    let n_workers = rows.div_ceil(ROW_TILE).min(pool::num_threads());
    if work < PAR_MATMUL_WORK_THRESHOLD || n_workers <= 1 {
        for r in 0..rows {
            let row_bytes = w.row_bytes(r, cols);
            for t in 0..t_len {
                let coeff = d_out_batch[t * rows + r];
                if coeff != 0.0 {
                    axpy_bf16_f32(&mut d_x_batch[t * cols..(t + 1) * cols], coeff, row_bytes);
                }
            }
        }
        return;
    }
    let mut partials: Vec<Vec<f32>> = (0..n_workers).map(|_| vec![0.0_f32; t_len * cols]).collect();
    pool::par_chunks_mut(&mut partials, 1, |tid, slot| {
        let (r_start, r_end) = row_partition(rows, tid, n_workers);
        let acc = &mut slot[0];
        let mut row_buf = vec![0.0_f32; cols];
        for r in r_start..r_end {
            let mut decoded = false;
            for t in 0..t_len {
                let coeff = d_out_batch[t * rows + r];
                if coeff != 0.0 {
                    if !decoded {
                        decode_bf16_slice(w.row_bytes(r, cols), &mut row_buf);
                        decoded = true;
                    }
                    axpy_f32(&mut acc[t * cols..(t + 1) * cols], coeff, &row_buf);
                }
            }
        }
    });
    for p in &partials {
        axpy_f32(d_x_batch, 1.0, p);
    }
}

/// Grouped MoE expert forward: `groups` holds `(expert_id, Vec<(x_row_idx, out_row_idx)>)` with
/// strictly unique `out_row_idx` values. Parallelizes across active experts via `crate::pool` and
/// decodes each active expert's weight rows once across all tokens routed to it.
fn expert_forward_batch_grouped(
    w: &ExpertWeight,
    groups: &[(usize, Vec<(usize, usize)>)],
    x_rows: &[f32],
    x_row_count: usize,
    out_rows: &mut [f32],
    smooth_w8: bool,
) {
    if groups.is_empty() {
        return;
    }
    let (_, rows, cols, _) = expert_slice_and_rb(w, groups[0].0);
    assert_eq!(x_rows.len(), x_row_count * cols);

    let use_r16 = !smooth_w8 && matches!(w, ExpertWeight::W8G64 { r16: Some(_), .. });
    let x_rot_buf;
    let x_work: &[f32] = if !use_r16 && w.is_fwht() {
        x_rot_buf = rotate_batch_rows(x_rows, x_row_count, cols);
        &x_rot_buf
    } else {
        x_rows
    };

    let out_ptr = SendMutPtr(out_rows.as_mut_ptr());
    let run_group = |grp: &(usize, Vec<(usize, usize)>)| {
        let (exp_id, items) = grp;
        if use_r16 {
            let n_g = items.len();
            let mut x_grp = vec![0.0_f32; n_g * cols];
            let mut out_grp = vec![0.0_f32; n_g * rows];
            for (gi, &(xi, _)) in items.iter().enumerate() {
                x_grp[gi * cols..(gi + 1) * cols].copy_from_slice(&x_work[xi * cols..(xi + 1) * cols]);
            }
            w.matmat_expert_seq(*exp_id, &x_grp, n_g, &mut out_grp);
            for (gi, &(_, oi)) in items.iter().enumerate() {
                // SAFETY: Every `oi` is strictly unique across all groups.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        out_grp.as_ptr().add(gi * rows),
                        { out_ptr }.0.add(oi * rows),
                        rows,
                    );
                }
            }
            return;
        }
        let (e_bytes, e_rows, e_cols, rb) = expert_slice_and_rb(w, *exp_id);
        let mut row_buf = vec![0.0_f32; e_cols];
        for r in 0..e_rows {
            decode_expert_row(w, e_bytes, r, e_cols, rb, &mut row_buf);
            for &(xi, oi) in items {
                let val = dot_f32(&row_buf, &x_work[xi * e_cols..(xi + 1) * e_cols]);
                // SAFETY: Every `oi` is strictly unique across all groups.
                unsafe {
                    *{ out_ptr }.0.add(oi * e_rows + r) = val;
                }
            }
        }
    };

    if groups.len() > 1 {
        let mut indices: Vec<usize> = (0..groups.len()).collect();
        pool::par_chunks_mut(&mut indices, 1, |_, slot| {
            run_group(&groups[slot[0]]);
        });
    } else {
        run_group(&groups[0]);
    }
}

/// Grouped MoE expert transpose: `groups` holds `(expert_id, Vec<(d_out_row_idx, d_x_row_idx)>)`
/// with strictly unique `d_x_row_idx` values. Parallelizes across active experts via `crate::pool`
/// and decodes each active expert's weight rows once across all routed tokens.
fn expert_transpose_batch_grouped(
    w: &ExpertWeight,
    groups: &[(usize, Vec<(usize, usize)>)],
    d_out_rows: &[f32],
    d_x_rows: &mut [f32],
) {
    if groups.is_empty() {
        return;
    }
    let is_fwht = w.is_fwht();
    let dx_ptr = SendMutPtr(d_x_rows.as_mut_ptr());

    let run_group = |grp: &(usize, Vec<(usize, usize)>)| {
        let (exp_id, items) = grp;
        let (e_bytes, rows, cols, rb) = expert_slice_and_rb(w, *exp_id);
        let mut row_buf = vec![0.0_f32; cols];
        if is_fwht {
            let mut acc_grp = vec![0.0_f32; items.len() * cols];
            for r in 0..rows {
                let mut decoded = false;
                for (gi, &(doi, _)) in items.iter().enumerate() {
                    let coeff = d_out_rows[doi * rows + r];
                    if coeff != 0.0 {
                        if !decoded {
                            decode_expert_row(w, e_bytes, r, cols, rb, &mut row_buf);
                            decoded = true;
                        }
                        axpy_f32(&mut acc_grp[gi * cols..(gi + 1) * cols], coeff, &row_buf);
                    }
                }
            }
            for (gi, &(_, dxi)) in items.iter().enumerate() {
                let acc = &mut acc_grp[gi * cols..(gi + 1) * cols];
                fwht_f32_in_place(acc);
                // SAFETY: Every `dxi` is strictly unique across all groups.
                let dst = unsafe { std::slice::from_raw_parts_mut({ dx_ptr }.0.add(dxi * cols), cols) };
                axpy_f32(dst, 1.0, acc);
            }
        } else {
            for r in 0..rows {
                let mut decoded = false;
                for &(doi, dxi) in items {
                    let coeff = d_out_rows[doi * rows + r];
                    if coeff != 0.0 {
                        if !decoded {
                            decode_expert_row(w, e_bytes, r, cols, rb, &mut row_buf);
                            decoded = true;
                        }
                        // SAFETY: Every `dxi` is strictly unique across all groups.
                        let dst =
                            unsafe { std::slice::from_raw_parts_mut({ dx_ptr }.0.add(dxi * cols), cols) };
                        axpy_f32(dst, coeff, &row_buf);
                    }
                }
            }
        }
    };

    if groups.len() > 1 {
        let mut indices: Vec<usize> = (0..groups.len()).collect();
        pool::par_chunks_mut(&mut indices, 1, |_, slot| {
            run_group(&groups[slot[0]]);
        });
    } else {
        run_group(&groups[0]);
    }
}

/// Accumulate `d_x += W^T @ d_out` across all 4 `LinearWeight` encodings using row decoding.
///
/// For FWHT-rotated encodings, applies the orthonormal self-inverse `FWHT` to the accumulated
/// rotated-domain gradient before adding to `d_x`.
pub fn linear_transpose_add(w: &LinearWeight, d_out: &[f32], d_x: &mut [f32]) {
    let rows = w.rows();
    let cols = w.cols();
    assert_eq!(d_out.len(), rows);
    assert_eq!(d_x.len(), cols);
    match w {
        LinearWeight::Bf16(t) => {
            for (r, &coeff) in d_out.iter().enumerate() {
                if coeff != 0.0 {
                    axpy_bf16_f32(d_x, coeff, t.row_bytes(r, cols));
                }
            }
        }
        LinearWeight::W8G64 { data, .. } => {
            let rb = w8_row_bytes(cols);
            let mut row_buf = vec![0.0_f32; cols];
            for (r, &coeff) in d_out.iter().enumerate() {
                if coeff != 0.0 {
                    decode_row_w8_g64(data.row_bytes(r, rb), cols, &mut row_buf);
                    axpy_f32(d_x, coeff, &row_buf);
                }
            }
        }
        LinearWeight::FwhtW4G64 { data, .. } => {
            let rb = fwht_w4_row_bytes(cols);
            let mut row_buf = vec![0.0_f32; cols];
            let mut acc = vec![0.0_f32; cols];
            for (r, &coeff) in d_out.iter().enumerate() {
                if coeff != 0.0 {
                    decode_row_fwht_w4_g64(data.row_bytes(r, rb), cols, &mut row_buf);
                    axpy_f32(&mut acc, coeff, &row_buf);
                }
            }
            fwht_f32_in_place(&mut acc);
            axpy_f32(d_x, 1.0, &acc);
        }
        LinearWeight::FwhtRegD4G32 { data, codebook, .. } => {
            let rb = fwht_reg_d4_row_bytes(cols);
            let mut row_buf = vec![0.0_f32; cols];
            let mut acc = vec![0.0_f32; cols];
            for (r, &coeff) in d_out.iter().enumerate() {
                if coeff != 0.0 {
                    decode_row_fwht_reg_d4_g32(data.row_bytes(r, rb), cols, codebook, &mut row_buf);
                    axpy_f32(&mut acc, coeff, &row_buf);
                }
            }
            fwht_f32_in_place(&mut acc);
            axpy_f32(d_x, 1.0, &acc);
        }
    }
}

/// Accumulate `d_x += W_expert^T @ d_out` across all 4 `ExpertWeight` encodings using row decoding.
pub fn expert_transpose_add(w: &ExpertWeight, expert: usize, d_out: &[f32], d_x: &mut [f32]) {
    let (e_bytes, rows, cols, rb) = expert_slice_and_rb(w, expert);
    assert_eq!(d_out.len(), rows);
    assert_eq!(d_x.len(), cols);
    if w.is_fwht() {
        let mut row_buf = vec![0.0_f32; cols];
        let mut acc = vec![0.0_f32; cols];
        for (r, &coeff) in d_out.iter().enumerate() {
            if coeff != 0.0 {
                decode_expert_row(w, e_bytes, r, cols, rb, &mut row_buf);
                axpy_f32(&mut acc, coeff, &row_buf);
            }
        }
        fwht_f32_in_place(&mut acc);
        axpy_f32(d_x, 1.0, &acc);
    } else if let ExpertWeight::Bf16(_) = w {
        for (r, &coeff) in d_out.iter().enumerate() {
            if coeff != 0.0 {
                axpy_bf16_f32(d_x, coeff, &e_bytes[r * rb..(r + 1) * rb]);
            }
        }
    } else {
        let mut row_buf = vec![0.0_f32; cols];
        for (r, &coeff) in d_out.iter().enumerate() {
            if coeff != 0.0 {
                decode_expert_row(w, e_bytes, r, cols, rb, &mut row_buf);
                axpy_f32(d_x, coeff, &row_buf);
            }
        }
    }
}

#[inline]
fn lora_forward_add_batch(
    lora: &LoraLinear,
    x_batch: &[f32],
    t_len: usize,
    out_batch: &mut [f32],
) -> Vec<f32> {
    let in_dim = lora.in_dim;
    let out_dim = lora.out_dim;
    let rank = lora.rank;
    let mut h_all = vec![0.0_f32; t_len * rank];
    for t in 0..t_len {
        let h = lora.forward_add(
            &x_batch[t * in_dim..(t + 1) * in_dim],
            &mut out_batch[t * out_dim..(t + 1) * out_dim],
        );
        h_all[t * rank..(t + 1) * rank].copy_from_slice(&h);
    }
    h_all
}

#[inline]
fn lora_forward_add_batch_no_save(
    lora: &LoraLinear,
    x_batch: &[f32],
    t_len: usize,
    out_batch: &mut [f32],
) {
    let in_dim = lora.in_dim;
    let out_dim = lora.out_dim;
    for t in 0..t_len {
        let _ = lora.forward_add(
            &x_batch[t * in_dim..(t + 1) * in_dim],
            &mut out_batch[t * out_dim..(t + 1) * out_dim],
        );
    }
}

#[inline]
fn lora_backward_batch_add(
    lora: &mut LoraLinear,
    x_batch: &[f32],
    h_all: &[f32],
    d_out_batch: &[f32],
    t_len: usize,
    d_x_batch: &mut [f32],
) {
    let in_dim = lora.in_dim;
    let out_dim = lora.out_dim;
    let rank = lora.rank;
    for t in 0..t_len {
        let dx = lora.backward(
            &x_batch[t * in_dim..(t + 1) * in_dim],
            &h_all[t * rank..(t + 1) * rank],
            &d_out_batch[t * out_dim..(t + 1) * out_dim],
        );
        axpy_f32(&mut d_x_batch[t * in_dim..(t + 1) * in_dim], 1.0, &dx);
    }
}

#[inline]
fn silu_deriv(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn rmsnorm_one_centered_backward_add(
    x: &[f32],
    weight: &[f32],
    group_size: Option<usize>,
    eps: f32,
    d_out: &[f32],
    d_x: &mut [f32],
) {
    let g = group_size.unwrap_or(x.len());
    let inv_g = (g as f32).recip();
    for (((xc, wc), doc), dxc) in x
        .chunks_exact(g)
        .zip(weight.chunks_exact(g))
        .zip(d_out.chunks_exact(g))
        .zip(d_x.chunks_exact_mut(g))
    {
        let mean_sq = xc.iter().map(|&v| v * v).sum::<f32>() * inv_g;
        let inv_rms = (mean_sq + eps).sqrt().recip();
        let inv_rms3_over_g = inv_rms * inv_rms * inv_rms * inv_g;
        let mut dot = 0.0_f32;
        for i in 0..g {
            dot += doc[i] * (1.0 + wc[i]) * xc[i];
        }
        let coeff = inv_rms3_over_g * dot;
        for i in 0..g {
            let u = doc[i] * (1.0 + wc[i]);
            dxc[i] += inv_rms * u - coeff * xc[i];
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn rmsnorm_gated_backward(
    x: &[f32],
    gate: &[f32],
    weight: &[f32],
    eps: f32,
    act: GateActivation,
    d_out: &[f32],
    d_x: &mut [f32],
    d_gate: &mut [f32],
) {
    let d = x.len();
    let inv_d = (d as f32).recip();
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() * inv_d;
    let inv_rms = (mean_sq + eps).sqrt().recip();
    let inv_rms3_over_d = inv_rms * inv_rms * inv_rms * inv_d;
    let mut dot = 0.0_f32;
    for i in 0..d {
        let g = gate[i];
        let s = sigmoid(g);
        let (g_act, d_act) = match act {
            GateActivation::Sigmoid => (s, s * (1.0 - s)),
            GateActivation::Silu => (g * s, s * (1.0 + g * (1.0 - s))),
        };
        d_gate[i] += d_out[i] * (x[i] * inv_rms) * weight[i] * d_act;
        dot += (d_out[i] * weight[i] * g_act) * x[i];
    }
    let coeff = inv_rms3_over_d * dot;
    for i in 0..d {
        let s = sigmoid(gate[i]);
        let g_act = match act {
            GateActivation::Sigmoid => s,
            GateActivation::Silu => gate[i] * s,
        };
        let u = d_out[i] * weight[i] * g_act;
        d_x[i] += inv_rms * u - coeff * x[i];
    }
}

#[inline]
fn l2norm_backward_add(x: &[f32], eps: f32, d_out: &[f32], d_x: &mut [f32]) {
    let sum_sq = x.iter().map(|&v| v * v).sum::<f32>();
    let inv = (sum_sq + eps).sqrt().recip();
    let inv3 = inv * inv * inv;
    let dot: f32 = d_out.iter().zip(x.iter()).map(|(&g, &xv)| g * xv).sum();
    let coeff = inv3 * dot;
    for i in 0..x.len() {
        d_x[i] += inv * d_out[i] - coeff * x[i];
    }
}

#[inline]
fn apply_partial_rope_backward_in_place(d_vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let dy1 = d_vec[i];
        let dy2 = d_vec[half + i];
        d_vec[i] = dy1 * cos[i] + dy2 * sin[i];
        d_vec[half + i] = -dy1 * sin[i] + dy2 * cos[i];
    }
}

#[inline]
fn softmax_backward(probs: &[f32], d_probs: &[f32], d_scores: &mut [f32]) {
    let dot: f32 = probs.iter().zip(d_probs.iter()).map(|(&p, &dp)| p * dp).sum();
    for i in 0..probs.len() {
        d_scores[i] = probs[i] * (d_probs[i] - dot);
    }
}

struct HcBatchSaved {
    norm: Vec<f32>,
    down_pre: Vec<f32>,
    down_act: Vec<f32>,
    down_lora_h: Vec<f32>,
    up_lora_h: Vec<f32>,
    up: Vec<f32>,
    inj: Vec<f32>,
}

fn hc_mix_forward_batch(
    cfg: &Qwen4Config,
    hc: &HyperConnectionWeights,
    lora: &HcLora,
    h_in: &[f32],
    t_len: usize,
    compute_inject: bool,
    smooth_w8: bool,
) -> (Vec<f32>, HcBatchSaved) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = cfg.hc_lowrank;
    let inv_hc = (hc_count as f32).recip();

    let mut norm = vec![0.0_f32; t_len * hc_hidden];
    for t in 0..t_len {
        rmsnorm_one_centered(
            &h_in[t * hc_hidden..(t + 1) * hc_hidden],
            &hc.hc_norm,
            Some(hidden),
            cfg.rms_norm_eps,
            &mut norm[t * hc_hidden..(t + 1) * hc_hidden],
        );
    }

    let mut down_pre = vec![0.0_f32; t_len * hc_lowrank];
    linear_forward_batch_f32(&hc.down, &norm, t_len, &mut down_pre, smooth_w8);
    let down_lora_h = lora_forward_add_batch(&lora.down, &norm, t_len, &mut down_pre);
    for v in &mut down_pre {
        *v *= inv_hc;
    }
    let down_act: Vec<f32> = down_pre.iter().map(|&v| silu(v)).collect();

    let mut up = vec![0.0_f32; t_len * hc_hidden];
    linear_forward_batch_f32(&hc.up, &down_act, t_len, &mut up, smooth_w8);
    let up_lora_h = lora_forward_add_batch(&lora.up, &down_act, t_len, &mut up);
    for v in &mut up {
        *v = sigmoid(*v);
    }

    let mut mixed = vec![0.0_f32; t_len * hidden];
    for t in 0..t_len {
        let m_t = &mut mixed[t * hidden..(t + 1) * hidden];
        for c in 0..hc_count {
            let off = t * hc_hidden + c * hidden;
            for d in 0..hidden {
                m_t[d] += up[off + d] * norm[off + d];
            }
        }
        for v in m_t {
            *v *= inv_hc;
        }
    }

    let inj = if compute_inject && let Some(inj_w) = &hc.inject {
        let mut buf = vec![0.0_f32; t_len * hc_count];
        bf16_forward_batch_f32(inj_w, &norm, t_len, &mut buf);
        for v in &mut buf {
            *v = 2.0 * sigmoid(*v * inv_hc);
        }
        buf
    } else {
        Vec::new()
    };

    (
        mixed,
        HcBatchSaved {
            norm,
            down_pre,
            down_act,
            down_lora_h,
            up_lora_h,
            up,
            inj,
        },
    )
}

fn hc_mix_forward_batch_no_save(
    cfg: &Qwen4Config,
    hc: &HyperConnectionWeights,
    lora: &HcLora,
    h_in: &[f32],
    t_len: usize,
    compute_inject: bool,
    mixed_out: &mut [f32],
) -> Vec<f32> {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = cfg.hc_lowrank;
    let inv_hc = (hc_count as f32).recip();

    let mut norm = vec![0.0_f32; t_len * hc_hidden];
    for t in 0..t_len {
        rmsnorm_one_centered(
            &h_in[t * hc_hidden..(t + 1) * hc_hidden],
            &hc.hc_norm,
            Some(hidden),
            cfg.rms_norm_eps,
            &mut norm[t * hc_hidden..(t + 1) * hc_hidden],
        );
    }

    let mut down = vec![0.0_f32; t_len * hc_lowrank];
    linear_forward_batch_f32(&hc.down, &norm, t_len, &mut down, false);
    lora_forward_add_batch_no_save(&lora.down, &norm, t_len, &mut down);
    for v in &mut down {
        *v = silu(*v * inv_hc);
    }

    let mut up = vec![0.0_f32; t_len * hc_hidden];
    linear_forward_batch_f32(&hc.up, &down, t_len, &mut up, false);
    lora_forward_add_batch_no_save(&lora.up, &down, t_len, &mut up);
    for v in &mut up {
        *v = sigmoid(*v);
    }

    mixed_out.fill(0.0);
    for t in 0..t_len {
        let m_t = &mut mixed_out[t * hidden..(t + 1) * hidden];
        for c in 0..hc_count {
            let off = t * hc_hidden + c * hidden;
            for d in 0..hidden {
                m_t[d] += up[off + d] * norm[off + d];
            }
        }
        for v in m_t {
            *v *= inv_hc;
        }
    }

    if compute_inject && let Some(inj_w) = &hc.inject {
        let mut buf = vec![0.0_f32; t_len * hc_count];
        bf16_forward_batch_f32(inj_w, &norm, t_len, &mut buf);
        for v in &mut buf {
            *v = 2.0 * sigmoid(*v * inv_hc);
        }
        buf
    } else {
        Vec::new()
    }
}

#[allow(clippy::too_many_arguments)]
fn hc_mix_backward_batch_add(
    cfg: &Qwen4Config,
    hc: &HyperConnectionWeights,
    lora: &mut HcLora,
    h_in: &[f32],
    saved: &HcBatchSaved,
    d_mixed: &[f32],
    d_inj: Option<&[f32]>,
    t_len: usize,
    d_h_in: &mut [f32],
) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let hc_hidden = hc_count * hidden;
    let hc_lowrank = cfg.hc_lowrank;
    let inv_hc = (hc_count as f32).recip();

    let mut d_norm = vec![0.0_f32; t_len * hc_hidden];
    if let (Some(inj_w), Some(d_inj)) = (&hc.inject, d_inj) {
        let mut d_inj_pre = vec![0.0_f32; t_len * hc_count];
        for i in 0..(t_len * hc_count) {
            let s = saved.inj[i] * 0.5;
            d_inj_pre[i] = d_inj[i] * 2.0 * s * (1.0 - s) * inv_hc;
        }
        bf16_transpose_batch_add(inj_w, &d_inj_pre, t_len, &mut d_norm);
    }

    let mut d_up_pre = vec![0.0_f32; t_len * hc_hidden];
    for t in 0..t_len {
        for c in 0..hc_count {
            let off = t * hc_hidden + c * hidden;
            for d in 0..hidden {
                let dm = d_mixed[t * hidden + d] * inv_hc;
                let u = saved.up[off + d];
                d_up_pre[off + d] = (dm * saved.norm[off + d]) * u * (1.0 - u);
                d_norm[off + d] += dm * u;
            }
        }
    }

    let mut d_down_act = vec![0.0_f32; t_len * hc_lowrank];
    lora_backward_batch_add(
        &mut lora.up,
        &saved.down_act,
        &saved.up_lora_h,
        &d_up_pre,
        t_len,
        &mut d_down_act,
    );
    linear_transpose_batch_add(&hc.up, &d_up_pre, t_len, &mut d_down_act);

    let mut d_down_pre = vec![0.0_f32; t_len * hc_lowrank];
    for i in 0..(t_len * hc_lowrank) {
        d_down_pre[i] = d_down_act[i] * silu_deriv(saved.down_pre[i]) * inv_hc;
    }

    lora_backward_batch_add(
        &mut lora.down,
        &saved.norm,
        &saved.down_lora_h,
        &d_down_pre,
        t_len,
        &mut d_norm,
    );
    linear_transpose_batch_add(&hc.down, &d_down_pre, t_len, &mut d_norm);

    for t in 0..t_len {
        rmsnorm_one_centered_backward_add(
            &h_in[t * hc_hidden..(t + 1) * hc_hidden],
            &hc.hc_norm,
            Some(hidden),
            cfg.rms_norm_eps,
            &d_norm[t * hc_hidden..(t + 1) * hc_hidden],
            &mut d_h_in[t * hc_hidden..(t + 1) * hc_hidden],
        );
    }
}

fn hc_inject_batch_in_place(h_buf: &mut [f32], sub_outs: &[f32], injs: &[f32], t_len: usize, cfg: &Qwen4Config) {
    let hidden = cfg.hidden_size;
    let hc_hidden = cfg.hc_count * hidden;
    for t in 0..t_len {
        let h_t = &mut h_buf[t * hc_hidden..(t + 1) * hc_hidden];
        let sub_t = &sub_outs[t * hidden..(t + 1) * hidden];
        let inj_t = &injs[t * cfg.hc_count..(t + 1) * cfg.hc_count];
        for (c, &w) in inj_t.iter().enumerate() {
            let off = c * hidden;
            for d in 0..hidden {
                h_t[off + d] += w * sub_t[d];
            }
        }
    }
}

fn hc_inject_backward_batch(
    sub_outs: &[f32],
    injs: &[f32],
    d_h_out: &[f32],
    t_len: usize,
    cfg: &Qwen4Config,
) -> (Vec<f32>, Vec<f32>) {
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let mut d_sub = vec![0.0_f32; t_len * hidden];
    let mut d_inj = vec![0.0_f32; t_len * hc_count];
    for t in 0..t_len {
        let sub_t = &sub_outs[t * hidden..(t + 1) * hidden];
        let dh_t = &d_h_out[t * hc_hidden..(t + 1) * hc_hidden];
        let ds_t = &mut d_sub[t * hidden..(t + 1) * hidden];
        for c in 0..hc_count {
            let w = injs[t * hc_count + c];
            let off = c * hidden;
            let mut s = 0.0_f32;
            for d in 0..hidden {
                let g = dh_t[off + d];
                ds_t[d] += w * g;
                s += sub_t[d] * g;
            }
            d_inj[t * hc_count + c] = s;
        }
    }
    (d_sub, d_inj)
}

fn ple_lookup_emb_into(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    hist: &mut [u32],
    hist_len: &mut usize,
    token_id: u32,
    mut row_cache: Option<&mut crate::model::PleRowCache>,
    dst_emb: &mut [f32],
) {
    let eos = cfg.eos_token_id;
    let ctx_len = cfg.ngram_size - 1;
    let mut shifted = [0_i64; 8];
    shifted[0] = token_id as i64;
    for (k, slot) in shifted.iter_mut().enumerate().take(cfg.ngram_size).skip(1) {
        *slot = if k <= *hist_len {
            hist[*hist_len - k] as i64
        } else {
            eos as i64
        };
    }
    if token_id == eos {
        *hist_len = 0;
    } else if *hist_len < ctx_len {
        hist[*hist_len] = token_id;
        *hist_len += 1;
    } else {
        hist.copy_within(1..ctx_len, 0);
        hist[ctx_len - 1] = token_id;
    }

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
            let row = (offset + mixed.rem_euclid(vocab)) as usize;
            let shard_idx = row / ple.rows_per_shard;
            let local_row = row % ple.rows_per_shard;
            let row_bytes = ple.ngram_shards[shard_idx].row_bytes(local_row, ple.head_dim);
            let dst = &mut dst_emb[h_idx * ple.head_dim..(h_idx + 1) * ple.head_dim];
            if let Some(rc) = row_cache.as_deref_mut() {
                rc.get_or_decode(row, row_bytes, dst);
            } else {
                decode_bf16_slice(row_bytes, dst);
            }
        }
    }
}

struct PleSeqSaved {
    h_in: Vec<f32>,
    emb: Vec<f32>,
    key_raw: Vec<f32>,
    key_lora_h: Vec<f32>,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
    val: Vec<f32>,
    val_lora_h: Vec<f32>,
    raw_gates: Vec<f32>,
    shaped_gates: Vec<f32>,
    gated: Vec<f32>,
    conv_acc: Vec<f32>,
}

fn ple_forward_seq(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    lora: &PleLora,
    tokens: &[u32],
    h_buf: &mut [f32],
) -> PleSeqSaved {
    let t_len = tokens.len();
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let emb_dim = cfg.ple_embed_dim;
    let inv_sqrt_hidden = (hidden as f32).sqrt().recip();
    let k_size = cfg.ple_conv_kernel_size;
    let dilation = cfg.ngram_size;

    let h_in = h_buf.to_vec();
    let mut emb = vec![0.0_f32; t_len * emb_dim];
    let mut hist = vec![cfg.eos_token_id; cfg.ngram_size - 1];
    let mut hist_len = 0usize;
    for (t, &tok) in tokens.iter().enumerate() {
        ple_lookup_emb_into(
            cfg,
            ple,
            &mut hist,
            &mut hist_len,
            tok,
            None,
            &mut emb[t * emb_dim..(t + 1) * emb_dim],
        );
    }

    let mut key_raw = vec![0.0_f32; t_len * hc_hidden];
    bf16_forward_batch_f32(&ple.key_proj, &emb, t_len, &mut key_raw);
    let key_lora_h = lora_forward_add_batch(&lora.key_proj, &emb, t_len, &mut key_raw);

    let mut val = vec![0.0_f32; t_len * hidden];
    bf16_forward_batch_f32(&ple.value_proj, &emb, t_len, &mut val);
    let val_lora_h = lora_forward_add_batch(&lora.value_proj, &emb, t_len, &mut val);

    let mut key_norm = vec![0.0_f32; t_len * hc_hidden];
    let mut query_norm = vec![0.0_f32; t_len * hc_hidden];
    let mut raw_gates = vec![0.0_f32; t_len * hc_count];
    let mut shaped_gates = vec![0.0_f32; t_len * hc_count];
    let mut gated = vec![0.0_f32; t_len * hc_hidden];
    let mut conv_ins = vec![0.0_f32; t_len * hc_hidden];
    let mut conv_acc = vec![0.0_f32; t_len * hc_hidden];

    for t in 0..t_len {
        let off_t = t * hc_hidden;
        rmsnorm_one_centered(
            &key_raw[off_t..off_t + hc_hidden],
            &ple.norm_key,
            Some(hidden),
            cfg.rms_norm_eps,
            &mut key_norm[off_t..off_t + hc_hidden],
        );
        rmsnorm_one_centered(
            &h_in[off_t..off_t + hc_hidden],
            &ple.norm_query,
            Some(hidden),
            cfg.rms_norm_eps,
            &mut query_norm[off_t..off_t + hc_hidden],
        );
        let val_t = &val[t * hidden..(t + 1) * hidden];
        for c in 0..hc_count {
            let off = off_t + c * hidden;
            let rg: f32 = key_norm[off..off + hidden]
                .iter()
                .zip(&query_norm[off..off + hidden])
                .map(|(&kv, &qv)| kv * qv)
                .sum::<f32>()
                * inv_sqrt_hidden;
            let sign = if rg > 0.0 {
                1.0_f32
            } else if rg < 0.0 {
                -1.0_f32
            } else {
                0.0_f32
            };
            let sg = sigmoid(rg.abs().max(1e-6).sqrt() * sign);
            raw_gates[t * hc_count + c] = rg;
            shaped_gates[t * hc_count + c] = sg;
            for d in 0..hidden {
                gated[off + d] = sg * val_t[d];
            }
        }
        rmsnorm_one_centered(
            &gated[off_t..off_t + hc_hidden],
            &ple.norm_conv,
            Some(hidden),
            cfg.rms_norm_eps,
            &mut conv_ins[off_t..off_t + hc_hidden],
        );
        for ch in 0..hc_hidden {
            let w = &ple.conv1d[ch * k_size..(ch + 1) * k_size];
            let mut acc = 0.0_f32;
            for (j, &wj) in w.iter().enumerate() {
                let lag = (k_size - 1 - j) * dilation;
                if t >= lag {
                    acc += wj * conv_ins[(t - lag) * hc_hidden + ch];
                }
            }
            conv_acc[off_t + ch] = acc;
            h_buf[off_t + ch] = h_in[off_t + ch] + gated[off_t + ch] + silu(acc);
        }
    }

    PleSeqSaved {
        h_in,
        emb,
        key_raw,
        key_lora_h,
        key_norm,
        query_norm,
        val,
        val_lora_h,
        raw_gates,
        shaped_gates,
        gated,
        conv_acc,
    }
}

fn ple_forward_slot_incremental(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    lora: &PleLora,
    tokens: &[u32],
    state: &mut PleState,
    h_slot: &mut [f32],
) {
    let t_len = tokens.len();
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let emb_dim = cfg.ple_embed_dim;
    let inv_sqrt_hidden = (hidden as f32).sqrt().recip();
    let k_size = cfg.ple_conv_kernel_size;
    let dilation = cfg.ngram_size;
    let state_len = (k_size - 1) * dilation;

    let mut emb = vec![0.0_f32; t_len * emb_dim];
    for (t, &tok) in tokens.iter().enumerate() {
        ple_lookup_emb_into(
            cfg,
            ple,
            &mut state.hist,
            &mut state.hist_len,
            tok,
            Some(&mut state.row_cache),
            &mut emb[t * emb_dim..(t + 1) * emb_dim],
        );
    }

    let mut key_raw = vec![0.0_f32; t_len * hc_hidden];
    bf16_forward_batch_f32(&ple.key_proj, &emb, t_len, &mut key_raw);
    lora_forward_add_batch_no_save(&lora.key_proj, &emb, t_len, &mut key_raw);

    let mut val = vec![0.0_f32; t_len * hidden];
    bf16_forward_batch_f32(&ple.value_proj, &emb, t_len, &mut val);
    lora_forward_add_batch_no_save(&lora.value_proj, &emb, t_len, &mut val);

    let mut key_norm = vec![0.0_f32; hc_hidden];
    let mut query_norm = vec![0.0_f32; hc_hidden];
    let mut gated = vec![0.0_f32; hc_hidden];
    let mut conv_in = vec![0.0_f32; hc_hidden];

    for t in 0..t_len {
        let off_t = t * hc_hidden;
        let h_t = &mut h_slot[off_t..off_t + hc_hidden];
        rmsnorm_one_centered(
            &key_raw[off_t..off_t + hc_hidden],
            &ple.norm_key,
            Some(hidden),
            cfg.rms_norm_eps,
            &mut key_norm,
        );
        rmsnorm_one_centered(h_t, &ple.norm_query, Some(hidden), cfg.rms_norm_eps, &mut query_norm);
        let val_t = &val[t * hidden..(t + 1) * hidden];
        for c in 0..hc_count {
            let off = c * hidden;
            let rg: f32 = key_norm[off..off + hidden]
                .iter()
                .zip(&query_norm[off..off + hidden])
                .map(|(&kv, &qv)| kv * qv)
                .sum::<f32>()
                * inv_sqrt_hidden;
            let sign = if rg > 0.0 {
                1.0_f32
            } else if rg < 0.0 {
                -1.0_f32
            } else {
                0.0_f32
            };
            let sg = sigmoid(rg.abs().max(1e-6).sqrt() * sign);
            for d in 0..hidden {
                gated[off + d] = sg * val_t[d];
            }
        }
        rmsnorm_one_centered(&gated, &ple.norm_conv, Some(hidden), cfg.rms_norm_eps, &mut conv_in);
        for ch in 0..hc_hidden {
            let w = &ple.conv1d[ch * k_size..(ch + 1) * k_size];
            let st = &mut state.conv_state[ch * state_len..(ch + 1) * state_len];
            let x_cur = conv_in[ch];
            let mut acc = w[k_size - 1] * x_cur;
            for (j, &wj) in w.iter().enumerate().take(k_size - 1) {
                acc += wj * st[j * dilation];
            }
            st.copy_within(1..state_len, 0);
            st[state_len - 1] = x_cur;
            h_t[ch] += gated[ch] + silu(acc);
        }
    }
}

fn ple_backward_seq(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    lora: &mut PleLora,
    saved: &PleSeqSaved,
    d_h: &mut [f32],
) {
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let t_len = saved.h_in.len() / hc_hidden;
    let inv_sqrt_hidden = (hidden as f32).sqrt().recip();
    let k_size = cfg.ple_conv_kernel_size;
    let dilation = cfg.ngram_size;

    let mut d_conv_in = vec![0.0_f32; t_len * hc_hidden];
    let mut d_key_raw = vec![0.0_f32; t_len * hc_hidden];
    let mut d_val = vec![0.0_f32; t_len * hidden];

    for t in (0..t_len).rev() {
        let off_t = t * hc_hidden;
        let d_h_out = d_h[off_t..off_t + hc_hidden].to_vec();
        let mut d_h_in = d_h_out.clone();
        let mut d_gated = d_h_out.clone();

        for ch in 0..hc_hidden {
            let d_acc = d_h_out[ch] * silu_deriv(saved.conv_acc[off_t + ch]);
            let w = &ple.conv1d[ch * k_size..(ch + 1) * k_size];
            for (j, &wj) in w.iter().enumerate() {
                let lag = (k_size - 1 - j) * dilation;
                if t >= lag {
                    d_conv_in[(t - lag) * hc_hidden + ch] += wj * d_acc;
                }
            }
        }

        rmsnorm_one_centered_backward_add(
            &saved.gated[off_t..off_t + hc_hidden],
            &ple.norm_conv,
            Some(hidden),
            cfg.rms_norm_eps,
            &d_conv_in[off_t..off_t + hc_hidden],
            &mut d_gated,
        );

        let d_val_t = &mut d_val[t * hidden..(t + 1) * hidden];
        let val_t = &saved.val[t * hidden..(t + 1) * hidden];
        let mut d_key_norm = vec![0.0_f32; hc_hidden];
        let mut d_query_norm = vec![0.0_f32; hc_hidden];
        for c in 0..hc_count {
            let off = c * hidden;
            let sg = saved.shaped_gates[t * hc_count + c];
            let mut d_sg = 0.0_f32;
            for d in 0..hidden {
                let dg = d_gated[off + d];
                d_val_t[d] += sg * dg;
                d_sg += val_t[d] * dg;
            }
            let rg = saved.raw_gates[t * hc_count + c];
            let d_arg_d_raw = if rg.abs() > 1e-6 {
                0.5 / rg.abs().sqrt()
            } else {
                0.0
            };
            let d_rg = d_sg * sg * (1.0 - sg) * d_arg_d_raw * inv_sqrt_hidden;
            for d in 0..hidden {
                d_key_norm[off + d] = d_rg * saved.query_norm[off_t + off + d];
                d_query_norm[off + d] = d_rg * saved.key_norm[off_t + off + d];
            }
        }

        rmsnorm_one_centered_backward_add(
            &saved.h_in[off_t..off_t + hc_hidden],
            &ple.norm_query,
            Some(hidden),
            cfg.rms_norm_eps,
            &d_query_norm,
            &mut d_h_in,
        );
        rmsnorm_one_centered_backward_add(
            &saved.key_raw[off_t..off_t + hc_hidden],
            &ple.norm_key,
            Some(hidden),
            cfg.rms_norm_eps,
            &d_key_norm,
            &mut d_key_raw[off_t..off_t + hc_hidden],
        );
        d_h[off_t..off_t + hc_hidden].copy_from_slice(&d_h_in);
    }

    let emb_dim = cfg.ple_embed_dim;
    for t in (0..t_len).rev() {
        let _ = lora.key_proj.backward(
            &saved.emb[t * emb_dim..(t + 1) * emb_dim],
            &saved.key_lora_h[t * lora.key_proj.rank..(t + 1) * lora.key_proj.rank],
            &d_key_raw[t * hc_hidden..(t + 1) * hc_hidden],
        );
        let _ = lora.value_proj.backward(
            &saved.emb[t * emb_dim..(t + 1) * emb_dim],
            &saved.val_lora_h[t * lora.value_proj.rank..(t + 1) * lora.value_proj.rank],
            &d_val[t * hidden..(t + 1) * hidden],
        );
    }
}

const GDN_CKPT_STRIDE: usize = 64;

struct GdnVhSaved {
    betas: Vec<f32>,
    decays: Vec<f32>,
    s_ckpts: Vec<f32>,
    kv_mem: Vec<f32>,
    delta: Vec<f32>,
    o_raw: Vec<f32>,
}

struct GdnSeqSaved {
    x_seq: Vec<f32>,
    qkv_lora_h: Vec<f32>,
    z_seq: Vec<f32>,
    z_lora_h: Vec<f32>,
    conv_pre: Vec<f32>,
    q_pre: Vec<f32>,
    k_pre: Vec<f32>,
    q_seq: Vec<f32>,
    k_seq: Vec<f32>,
    v_seq: Vec<f32>,
    a_seq: Vec<f32>,
    heads_out: Vec<f32>,
    out_lora_h: Vec<f32>,
    by_vh: Vec<GdnVhSaved>,
}

fn gdn_forward_seq(
    cfg: &Qwen4Config,
    gdn: &GatedDeltaNetWeights,
    lora: &GdnLora,
    x_seq: &[f32],
    t_len: usize,
    smooth_w8: bool,
) -> (Vec<f32>, GdnSeqSaved) {
    let h = cfg.hidden_size;
    let n_kh = cfg.linear_num_key_heads;
    let n_vh = cfg.linear_num_value_heads;
    let k_hd = cfg.linear_key_head_dim;
    let v_hd = cfg.linear_value_head_dim;
    let key_dim = n_kh * k_hd;
    let val_dim = n_vh * v_hd;
    let conv_dim = key_dim * 2 + val_dim;
    let k_size = cfg.linear_conv_kernel_dim;
    let v_per_k = n_vh / n_kh;
    let q_scale = (k_hd as f32).sqrt().recip();
    let head_stride = k_hd * v_hd;

    let mut qkv_raws = vec![0.0_f32; t_len * conv_dim];
    linear_forward_batch_f32(&gdn.in_proj_qkv, x_seq, t_len, &mut qkv_raws, smooth_w8);
    let qkv_lora_h = lora_forward_add_batch(&lora.in_proj_qkv, x_seq, t_len, &mut qkv_raws);

    let mut z_seq = vec![0.0_f32; t_len * val_dim];
    linear_forward_batch_f32(&gdn.in_proj_z, x_seq, t_len, &mut z_seq, smooth_w8);
    let z_lora_h = lora_forward_add_batch(&lora.in_proj_z, x_seq, t_len, &mut z_seq);

    let mut b_seq = vec![0.0_f32; t_len * n_vh];
    linear_forward_batch_f32(&gdn.in_proj_b, x_seq, t_len, &mut b_seq, smooth_w8);

    let mut a_seq = vec![0.0_f32; t_len * n_vh];
    linear_forward_batch_f32(&gdn.in_proj_a, x_seq, t_len, &mut a_seq, smooth_w8);

    let mut conv_pre = vec![0.0_f32; t_len * conv_dim];
    let mut q_pre = vec![0.0_f32; t_len * key_dim];
    let mut k_pre = vec![0.0_f32; t_len * key_dim];
    let mut v_seq = vec![0.0_f32; t_len * val_dim];
    let mut q_seq = vec![0.0_f32; t_len * key_dim];
    let mut k_seq = vec![0.0_f32; t_len * key_dim];

    for t in 0..t_len {
        let off_c = t * conv_dim;
        for ch in 0..conv_dim {
            let w = &gdn.conv1d[ch * k_size..(ch + 1) * k_size];
            let mut acc = 0.0_f32;
            for (j, &wj) in w.iter().enumerate() {
                let lag = k_size - 1 - j;
                if t >= lag {
                    acc += wj * qkv_raws[(t - lag) * conv_dim + ch];
                }
            }
            conv_pre[off_c + ch] = acc;
            let act = silu(acc);
            if ch < key_dim {
                q_pre[t * key_dim + ch] = act;
            } else if ch < key_dim * 2 {
                k_pre[t * key_dim + (ch - key_dim)] = act;
            } else {
                v_seq[t * val_dim + (ch - key_dim * 2)] = act;
            }
        }
        q_seq[t * key_dim..(t + 1) * key_dim].copy_from_slice(&q_pre[t * key_dim..(t + 1) * key_dim]);
        k_seq[t * key_dim..(t + 1) * key_dim].copy_from_slice(&k_pre[t * key_dim..(t + 1) * key_dim]);
        for kh in 0..n_kh {
            let qh = &mut q_seq[t * key_dim + kh * k_hd..t * key_dim + (kh + 1) * k_hd];
            l2norm_in_place(qh, 1e-6);
            for qv in qh.iter_mut() {
                *qv *= q_scale;
            }
            l2norm_in_place(
                &mut k_seq[t * key_dim + kh * k_hd..t * key_dim + (kh + 1) * k_hd],
                1e-6,
            );
        }
    }

    let n_ckpts = t_len.div_ceil(GDN_CKPT_STRIDE);
    let mut heads_out = vec![0.0_f32; t_len * val_dim];
    let mut by_vh: Vec<GdnVhSaved> = (0..n_vh)
        .map(|_| GdnVhSaved {
            betas: vec![0.0_f32; t_len],
            decays: vec![0.0_f32; t_len],
            s_ckpts: vec![0.0_f32; n_ckpts * head_stride],
            kv_mem: vec![0.0_f32; t_len * v_hd],
            delta: vec![0.0_f32; t_len * v_hd],
            o_raw: vec![0.0_f32; t_len * v_hd],
        })
        .collect();

    let heads_out_ptr = SendMutPtr(heads_out.as_mut_ptr());
    pool::par_chunks_mut(&mut by_vh, 1, |vh, slot| {
        let vh_s = &mut slot[0];
        let kh = vh / v_per_k;
        let mut s_mat = vec![0.0_f32; head_stride];
        for t in 0..t_len {
            let q_vec = &q_seq[t * key_dim + kh * k_hd..t * key_dim + (kh + 1) * k_hd];
            let k_vec = &k_seq[t * key_dim + kh * k_hd..t * key_dim + (kh + 1) * k_hd];
            let v_vec = &v_seq[t * val_dim + vh * v_hd..t * val_dim + (vh + 1) * v_hd];
            let beta = sigmoid(b_seq[t * n_vh + vh]);
            let decay = (-gdn.a_log[vh].exp() * softplus(a_seq[t * n_vh + vh] + gdn.dt_bias[vh])).exp();
            vh_s.betas[t] = beta;
            vh_s.decays[t] = decay;
            if t.is_multiple_of(GDN_CKPT_STRIDE) {
                let ckpt_idx = t / GDN_CKPT_STRIDE;
                vh_s.s_ckpts[ckpt_idx * head_stride..(ckpt_idx + 1) * head_stride]
                    .copy_from_slice(&s_mat);
            }

            let kv_s = &mut vh_s.kv_mem[t * v_hd..(t + 1) * v_hd];
            for k_i in 0..k_hd {
                let row = &mut s_mat[k_i * v_hd..(k_i + 1) * v_hd];
                let k_val = k_vec[k_i];
                for v_j in 0..v_hd {
                    let dec = row[v_j] * decay;
                    row[v_j] = dec;
                    kv_s[v_j] += dec * k_val;
                }
            }
            let d_s = &mut vh_s.delta[t * v_hd..(t + 1) * v_hd];
            for v_j in 0..v_hd {
                d_s[v_j] = (v_vec[v_j] - kv_s[v_j]) * beta;
            }
            let o_s = &mut vh_s.o_raw[t * v_hd..(t + 1) * v_hd];
            for k_i in 0..k_hd {
                let row = &mut s_mat[k_i * v_hd..(k_i + 1) * v_hd];
                let k_val = k_vec[k_i];
                let q_val = q_vec[k_i];
                for v_j in 0..v_hd {
                    let upd = row[v_j] + k_val * d_s[v_j];
                    row[v_j] = upd;
                    o_s[v_j] += upd * q_val;
                }
            }
            // SAFETY: Each `vh` writes strictly disjoint `[vh * v_hd..(vh + 1) * v_hd]` per token `t`.
            let out_h = unsafe {
                std::slice::from_raw_parts_mut({ heads_out_ptr }.0.add(t * val_dim + vh * v_hd), v_hd)
            };
            out_h.copy_from_slice(o_s);
            rmsnorm_gated_in_place(
                out_h,
                &z_seq[t * val_dim + vh * v_hd..t * val_dim + (vh + 1) * v_hd],
                &gdn.norm,
                cfg.rms_norm_eps,
                cfg.output_gate_act,
            );
        }
    });

    let mut sub_outs = vec![0.0_f32; t_len * h];
    linear_forward_batch_f32(&gdn.out_proj, &heads_out, t_len, &mut sub_outs, smooth_w8);
    let out_lora_h = lora_forward_add_batch(&lora.out_proj, &heads_out, t_len, &mut sub_outs);

    (
        sub_outs,
        GdnSeqSaved {
            x_seq: x_seq.to_vec(),
            qkv_lora_h,
            z_seq,
            z_lora_h,
            conv_pre,
            q_pre,
            k_pre,
            q_seq,
            k_seq,
            v_seq,
            a_seq,
            heads_out,
            out_lora_h,
            by_vh,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn gdn_recurrence_slot_incremental(
    cfg: &Qwen4Config,
    gdn: &GatedDeltaNetWeights,
    qkv_raws: &mut [f32],
    z_seq: &[f32],
    b_seq: &[f32],
    a_seq: &[f32],
    t_len: usize,
    conv_state: &mut [f32],
    recurrent_state: &mut [f32],
    heads_out: &mut [f32],
) {
    let n_kh = cfg.linear_num_key_heads;
    let n_vh = cfg.linear_num_value_heads;
    let k_hd = cfg.linear_key_head_dim;
    let v_hd = cfg.linear_value_head_dim;
    let key_dim = n_kh * k_hd;
    let val_dim = n_vh * v_hd;
    let conv_dim = key_dim * 2 + val_dim;
    let k_size = cfg.linear_conv_kernel_dim;
    let conv_state_len = k_size - 1;
    let v_per_k = n_vh / n_kh;
    let q_scale = (k_hd as f32).sqrt().recip();
    let head_stride = k_hd * v_hd;

    for t in 0..t_len {
        let qkv_t = &mut qkv_raws[t * conv_dim..(t + 1) * conv_dim];
        for ch in 0..conv_dim {
            let w = &gdn.conv1d[ch * k_size..(ch + 1) * k_size];
            let st = &mut conv_state[ch * conv_state_len..(ch + 1) * conv_state_len];
            let x_cur = qkv_t[ch];
            let mut acc = w[k_size - 1] * x_cur;
            for (j, &wj) in w.iter().enumerate().take(conv_state_len) {
                acc += wj * st[j];
            }
            st.copy_within(1..conv_state_len, 0);
            st[conv_state_len - 1] = x_cur;
            qkv_t[ch] = silu(acc);
        }
        for kh in 0..n_kh {
            let qh = &mut qkv_t[kh * k_hd..(kh + 1) * k_hd];
            l2norm_in_place(qh, 1e-6);
            for qv in qh.iter_mut() {
                *qv *= q_scale;
            }
            l2norm_in_place(&mut qkv_t[key_dim + kh * k_hd..key_dim + (kh + 1) * k_hd], 1e-6);
        }
    }

    let heads_out_ptr = SendMutPtr(heads_out.as_mut_ptr());
    pool::par_chunks_mut(recurrent_state, head_stride, |vh, s_mat| {
        let kh = vh / v_per_k;
        let mut kv_mem = vec![0.0_f32; v_hd];
        let mut delta = vec![0.0_f32; v_hd];
        for t in 0..t_len {
            let qkv_t = &qkv_raws[t * conv_dim..(t + 1) * conv_dim];
            let q_vec = &qkv_t[kh * k_hd..(kh + 1) * k_hd];
            let k_vec = &qkv_t[key_dim + kh * k_hd..key_dim + (kh + 1) * k_hd];
            let v_vec = &qkv_t[key_dim * 2 + vh * v_hd..key_dim * 2 + (vh + 1) * v_hd];
            let beta = sigmoid(b_seq[t * n_vh + vh]);
            let decay = (-gdn.a_log[vh].exp() * softplus(a_seq[t * n_vh + vh] + gdn.dt_bias[vh])).exp();

            kv_mem.fill(0.0);
            for k_i in 0..k_hd {
                let row = &mut s_mat[k_i * v_hd..(k_i + 1) * v_hd];
                let k_val = k_vec[k_i];
                for v_j in 0..v_hd {
                    let dec = row[v_j] * decay;
                    row[v_j] = dec;
                    kv_mem[v_j] += dec * k_val;
                }
            }
            for v_j in 0..v_hd {
                delta[v_j] = (v_vec[v_j] - kv_mem[v_j]) * beta;
            }
            // SAFETY: Each `vh` writes strictly disjoint `[vh * v_hd..(vh + 1) * v_hd]` per token `t`.
            let out_h = unsafe {
                std::slice::from_raw_parts_mut({ heads_out_ptr }.0.add(t * val_dim + vh * v_hd), v_hd)
            };
            out_h.fill(0.0);
            for k_i in 0..k_hd {
                let row = &mut s_mat[k_i * v_hd..(k_i + 1) * v_hd];
                let k_val = k_vec[k_i];
                let q_val = q_vec[k_i];
                for v_j in 0..v_hd {
                    let upd = row[v_j] + k_val * delta[v_j];
                    row[v_j] = upd;
                    out_h[v_j] += upd * q_val;
                }
            }
            rmsnorm_gated_in_place(
                out_h,
                &z_seq[t * val_dim + vh * v_hd..t * val_dim + (vh + 1) * v_hd],
                &gdn.norm,
                cfg.rms_norm_eps,
                cfg.output_gate_act,
            );
        }
    });
}

fn gdn_backward_seq(
    cfg: &Qwen4Config,
    gdn: &GatedDeltaNetWeights,
    lora: &mut GdnLora,
    saved: &GdnSeqSaved,
    d_sub_out: &[f32],
    d_x_out: &mut [f32],
) {
    let h = cfg.hidden_size;
    let n_kh = cfg.linear_num_key_heads;
    let n_vh = cfg.linear_num_value_heads;
    let k_hd = cfg.linear_key_head_dim;
    let v_hd = cfg.linear_value_head_dim;
    let key_dim = n_kh * k_hd;
    let val_dim = n_vh * v_hd;
    let conv_dim = key_dim * 2 + val_dim;
    let k_size = cfg.linear_conv_kernel_dim;
    let v_per_k = n_vh / n_kh;
    let q_scale = (k_hd as f32).sqrt().recip();
    let head_stride = k_hd * v_hd;
    let t_len = saved.x_seq.len() / h;

    let mut d_heads_all = vec![0.0_f32; t_len * val_dim];
    lora_backward_batch_add(
        &mut lora.out_proj,
        &saved.heads_out,
        &saved.out_lora_h,
        d_sub_out,
        t_len,
        &mut d_heads_all,
    );
    linear_transpose_batch_add(&gdn.out_proj, d_sub_out, t_len, &mut d_heads_all);

    struct VhGrad {
        d_q: Vec<f32>,
        d_k: Vec<f32>,
        d_v: Vec<f32>,
        d_z: Vec<f32>,
        d_b: Vec<f32>,
        d_a: Vec<f32>,
    }
    let mut vh_grads: Vec<VhGrad> = (0..n_vh)
        .map(|_| VhGrad {
            d_q: vec![0.0_f32; t_len * k_hd],
            d_k: vec![0.0_f32; t_len * k_hd],
            d_v: vec![0.0_f32; t_len * v_hd],
            d_z: vec![0.0_f32; t_len * v_hd],
            d_b: vec![0.0_f32; t_len],
            d_a: vec![0.0_f32; t_len],
        })
        .collect();

    pool::par_chunks_mut(&mut vh_grads, 1, |vh, slot| {
        let vg = &mut slot[0];
        let vh_s = &saved.by_vh[vh];
        let kh = vh / v_per_k;
        let mut d_s = vec![0.0_f32; head_stride];
        let mut d_o_raw = vec![0.0_f32; v_hd];
        let mut d_delta = vec![0.0_f32; v_hd];
        let mut d_kv_mem = vec![0.0_f32; v_hd];

        let n_ckpts = t_len.div_ceil(GDN_CKPT_STRIDE);
        let mut s_mat = vec![0.0_f32; head_stride];
        let mut chunk_s_prev = vec![0.0_f32; GDN_CKPT_STRIDE.min(t_len) * head_stride];
        for chunk_idx in (0..n_ckpts).rev() {
            let c0 = chunk_idx * GDN_CKPT_STRIDE;
            let c1 = (c0 + GDN_CKPT_STRIDE).min(t_len);
            s_mat.copy_from_slice(
                &vh_s.s_ckpts[chunk_idx * head_stride..(chunk_idx + 1) * head_stride],
            );
            for t in c0..c1 {
                let local_t = t - c0;
                chunk_s_prev[local_t * head_stride..(local_t + 1) * head_stride]
                    .copy_from_slice(&s_mat);
                if t + 1 < c1 {
                    let k_vec = &saved.k_seq[t * key_dim + kh * k_hd..t * key_dim + (kh + 1) * k_hd];
                    let decay = vh_s.decays[t];
                    let d_s_vec = &vh_s.delta[t * v_hd..(t + 1) * v_hd];
                    for k_i in 0..k_hd {
                        let row = &mut s_mat[k_i * v_hd..(k_i + 1) * v_hd];
                        let k_val = k_vec[k_i];
                        for v_j in 0..v_hd {
                            let dec = row[v_j] * decay;
                            row[v_j] = dec + k_val * d_s_vec[v_j];
                        }
                    }
                }
            }
            for t in (c0..c1).rev() {
                let local_t = t - c0;
                d_o_raw.fill(0.0);
                rmsnorm_gated_backward(
                    &vh_s.o_raw[t * v_hd..(t + 1) * v_hd],
                    &saved.z_seq[t * val_dim + vh * v_hd..t * val_dim + (vh + 1) * v_hd],
                    &gdn.norm,
                    cfg.rms_norm_eps,
                    cfg.output_gate_act,
                    &d_heads_all[t * val_dim + vh * v_hd..t * val_dim + (vh + 1) * v_hd],
                    &mut d_o_raw,
                    &mut vg.d_z[t * v_hd..(t + 1) * v_hd],
                );

                let q_vec = &saved.q_seq[t * key_dim + kh * k_hd..t * key_dim + (kh + 1) * k_hd];
                let k_vec = &saved.k_seq[t * key_dim + kh * k_hd..t * key_dim + (kh + 1) * k_hd];
                let v_vec = &saved.v_seq[t * val_dim + vh * v_hd..t * val_dim + (vh + 1) * v_hd];
                let kv_s = &vh_s.kv_mem[t * v_hd..(t + 1) * v_hd];
                let d_s_vec = &vh_s.delta[t * v_hd..(t + 1) * v_hd];
                let s_prev = &chunk_s_prev[local_t * head_stride..(local_t + 1) * head_stride];
                let beta = vh_s.betas[t];
                let decay = vh_s.decays[t];

                for k_i in 0..k_hd {
                    let row_prev = &s_prev[k_i * v_hd..(k_i + 1) * v_hd];
                    let d_row = &mut d_s[k_i * v_hd..(k_i + 1) * v_hd];
                    let q_val = q_vec[k_i];
                    let k_val = k_vec[k_i];
                    let mut dq_acc = 0.0_f32;
                    for v_j in 0..v_hd {
                        let s_t = row_prev[v_j] * decay + k_val * d_s_vec[v_j];
                        dq_acc += s_t * d_o_raw[v_j];
                        d_row[v_j] += q_val * d_o_raw[v_j];
                    }
                    vg.d_q[t * k_hd + k_i] += dq_acc;
                }

                d_delta.fill(0.0);
                for k_i in 0..k_hd {
                    let d_row = &d_s[k_i * v_hd..(k_i + 1) * v_hd];
                    let k_val = k_vec[k_i];
                    let mut dk_acc = 0.0_f32;
                    for v_j in 0..v_hd {
                        d_delta[v_j] += k_val * d_row[v_j];
                        dk_acc += d_row[v_j] * d_s_vec[v_j];
                    }
                    vg.d_k[t * k_hd + k_i] += dk_acc;
                }

                let mut d_beta = 0.0_f32;
                for v_j in 0..v_hd {
                    d_beta += d_delta[v_j] * (v_vec[v_j] - kv_s[v_j]);
                    vg.d_v[t * v_hd + v_j] += d_delta[v_j] * beta;
                    d_kv_mem[v_j] = -d_delta[v_j] * beta;
                }

                let mut d_decay = 0.0_f32;
                for k_i in 0..k_hd {
                    let row_prev = &s_prev[k_i * v_hd..(k_i + 1) * v_hd];
                    let d_row = &mut d_s[k_i * v_hd..(k_i + 1) * v_hd];
                    let k_val = k_vec[k_i];
                    let mut dk_acc = 0.0_f32;
                    for v_j in 0..v_hd {
                        let s_dec = row_prev[v_j] * decay;
                        dk_acc += s_dec * d_kv_mem[v_j];
                        let d_s_dec = d_row[v_j] + k_val * d_kv_mem[v_j];
                        d_decay += d_s_dec * row_prev[v_j];
                        d_row[v_j] = d_s_dec * decay;
                    }
                    vg.d_k[t * k_hd + k_i] += dk_acc;
                }

                vg.d_b[t] = d_beta * beta * (1.0 - beta);
                let sp_in = saved.a_seq[t * n_vh + vh] + gdn.dt_bias[vh];
                let sp_deriv = if sp_in > 20.0 { 1.0 } else { sigmoid(sp_in) };
                vg.d_a[t] = d_decay * decay * (-gdn.a_log[vh].exp()) * sp_deriv;
            }
        }
    });

    let mut d_zs = vec![0.0_f32; t_len * val_dim];
    let mut d_bs = vec![0.0_f32; t_len * n_vh];
    let mut d_as = vec![0.0_f32; t_len * n_vh];
    let mut d_qkv_raws = vec![0.0_f32; t_len * conv_dim];

    for t in (0..t_len).rev() {
        let mut d_q = vec![0.0_f32; key_dim];
        let mut d_k = vec![0.0_f32; key_dim];
        let mut d_conv_act = vec![0.0_f32; conv_dim];
        for (vh, vg) in vh_grads.iter().enumerate() {
            let kh = vh / v_per_k;
            axpy_f32(
                &mut d_q[kh * k_hd..(kh + 1) * k_hd],
                1.0,
                &vg.d_q[t * k_hd..(t + 1) * k_hd],
            );
            axpy_f32(
                &mut d_k[kh * k_hd..(kh + 1) * k_hd],
                1.0,
                &vg.d_k[t * k_hd..(t + 1) * k_hd],
            );
            d_conv_act[key_dim * 2 + vh * v_hd..key_dim * 2 + (vh + 1) * v_hd]
                .copy_from_slice(&vg.d_v[t * v_hd..(t + 1) * v_hd]);
            d_zs[t * val_dim + vh * v_hd..t * val_dim + (vh + 1) * v_hd]
                .copy_from_slice(&vg.d_z[t * v_hd..(t + 1) * v_hd]);
            d_bs[t * n_vh + vh] = vg.d_b[t];
            d_as[t * n_vh + vh] = vg.d_a[t];
        }
        for kh in 0..n_kh {
            let dq_scaled: Vec<f32> = d_q[kh * k_hd..(kh + 1) * k_hd]
                .iter()
                .map(|&v| v * q_scale)
                .collect();
            l2norm_backward_add(
                &saved.q_pre[t * key_dim + kh * k_hd..t * key_dim + (kh + 1) * k_hd],
                1e-6,
                &dq_scaled,
                &mut d_conv_act[kh * k_hd..(kh + 1) * k_hd],
            );
            l2norm_backward_add(
                &saved.k_pre[t * key_dim + kh * k_hd..t * key_dim + (kh + 1) * k_hd],
                1e-6,
                &d_k[kh * k_hd..(kh + 1) * k_hd],
                &mut d_conv_act[key_dim + kh * k_hd..key_dim + (kh + 1) * k_hd],
            );
        }
        for ch in 0..conv_dim {
            let d_acc = d_conv_act[ch] * silu_deriv(saved.conv_pre[t * conv_dim + ch]);
            let w = &gdn.conv1d[ch * k_size..(ch + 1) * k_size];
            for (j, &wj) in w.iter().enumerate() {
                let lag = k_size - 1 - j;
                if t >= lag {
                    d_qkv_raws[(t - lag) * conv_dim + ch] += wj * d_acc;
                }
            }
        }
    }

    lora_backward_batch_add(
        &mut lora.in_proj_qkv,
        &saved.x_seq,
        &saved.qkv_lora_h,
        &d_qkv_raws,
        t_len,
        d_x_out,
    );
    linear_transpose_batch_add(&gdn.in_proj_qkv, &d_qkv_raws, t_len, d_x_out);

    lora_backward_batch_add(
        &mut lora.in_proj_z,
        &saved.x_seq,
        &saved.z_lora_h,
        &d_zs,
        t_len,
        d_x_out,
    );
    linear_transpose_batch_add(&gdn.in_proj_z, &d_zs, t_len, d_x_out);

    linear_transpose_batch_add(&gdn.in_proj_b, &d_bs, t_len, d_x_out);
    linear_transpose_batch_add(&gdn.in_proj_a, &d_as, t_len, d_x_out);
}

struct QsaKvhSaved {
    probs: Vec<Vec<Vec<f32>>>,
    ctx: Vec<f32>,
}

struct QsaSeqSaved {
    x_seq: Vec<f32>,
    q_lora_h: Vec<f32>,
    k_lora_h: Vec<f32>,
    v_lora_h: Vec<f32>,
    qg_raws: Vec<f32>,
    k_raws: Vec<f32>,
    gates: Vec<f32>,
    cos_all: Vec<f32>,
    sin_all: Vec<f32>,
    sels: Vec<Vec<usize>>,
    attn_out: Vec<f32>,
    o_lora_h: Vec<f32>,
    q_all: Vec<f32>,
    k_all: Vec<f32>,
    v_all: Vec<f32>,
    by_kvh: Vec<QsaKvhSaved>,
}

#[allow(clippy::too_many_arguments)]
fn qsa_select_positions(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    iqk: &[f32],
    pos: usize,
    cos: &[f32],
    sin: &[f32],
    compressed_k: &mut Vec<f32>,
    tail_k: &mut [f32],
    tail_len: &mut usize,
    tail_start_pos: &mut usize,
    cos_g: &mut [f32],
    sin_g: &mut [f32],
) -> Vec<usize> {
    let i_nq = cfg.indexer_n_heads;
    let i_hd = cfg.indexer_head_dim;
    let eps = cfg.rms_norm_eps;
    let compress_ratio = cfg.indexer_compress_ratio;
    let group_budget = cfg.indexer_budget / compress_ratio;
    let inv_sqrt_ihd = (i_hd as f32).sqrt().recip();

    let mut iq_buf = vec![0.0_f32; i_nq * i_hd];
    for ih in 0..i_nq {
        let iq_dst = &mut iq_buf[ih * i_hd..(ih + 1) * i_hd];
        rmsnorm_one_centered(
            &iqk[ih * i_hd..(ih + 1) * i_hd],
            &qsa.index_q_norm,
            None,
            eps,
            iq_dst,
        );
        apply_partial_rope_in_place(iq_dst, cos, sin);
    }
    let ik = &iqk[i_nq * i_hd..(i_nq + 1) * i_hd];
    if *tail_len == 0 {
        *tail_start_pos = pos;
    }
    tail_k[*tail_len * i_hd..(*tail_len + 1) * i_hd].copy_from_slice(ik);
    *tail_len += 1;
    if *tail_len == compress_ratio {
        let mut k_mean = vec![0.0_f32; i_hd];
        for r in 0..compress_ratio {
            for d in 0..i_hd {
                k_mean[d] += tail_k[r * i_hd + d];
            }
        }
        let inv_r = (compress_ratio as f32).recip();
        for v in &mut k_mean {
            *v *= inv_r;
        }
        let mut k_comp = vec![0.0_f32; i_hd];
        rmsnorm_one_centered(&k_mean, &qsa.index_k_norm, None, eps, &mut k_comp);
        compute_rope_cos_sin(*tail_start_pos, rope_inv_freq, cos_g, sin_g);
        apply_partial_rope_in_place(&mut k_comp, cos_g, sin_g);
        compressed_k.extend_from_slice(&k_comp);
        *tail_len = 0;
    }

    let kv_len = pos + 1;
    let complete_groups = kv_len / compress_ratio;
    let mut sel = Vec::new();
    if complete_groups <= group_budget {
        sel.extend(0..kv_len);
    } else {
        let mut scores = Vec::with_capacity(complete_groups);
        for g in 0..complete_groups {
            let gk = &compressed_k[g * i_hd..(g + 1) * i_hd];
            let mut sum = 0.0_f32;
            for ih in 0..i_nq {
                let iq_h = &iq_buf[ih * i_hd..(ih + 1) * i_hd];
                let dot: f32 = iq_h.iter().zip(gk).map(|(&qv, &kv)| qv * kv).sum();
                sum += dot.max(0.0);
            }
            scores.push((sum * inv_sqrt_ihd, g));
        }
        scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, g) in scores.iter().take(group_budget) {
            let base = g * compress_ratio;
            sel.extend(base..base + compress_ratio);
        }
        sel.extend(complete_groups * compress_ratio..kv_len);
    }
    sel
}

fn qsa_forward_seq(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    lora: &QsaLora,
    x_seq: &[f32],
    t_len: usize,
    smooth_w8: bool,
) -> (Vec<f32>, QsaSeqSaved) {
    let h = cfg.hidden_size;
    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let o_in = n_q * hd;
    let kv_out = n_kv * hd;
    let kv_groups = n_q / n_kv;
    let scale = (hd as f32).sqrt().recip();
    let eps = cfg.rms_norm_eps;
    let rope_half = rope_inv_freq.len();
    let i_qk_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    let compress_ratio = cfg.indexer_compress_ratio;

    let mut qg_raws = vec![0.0_f32; t_len * o_in * 2];
    linear_forward_batch_f32(&qsa.q_proj, x_seq, t_len, &mut qg_raws, smooth_w8);
    let q_lora_h = lora_forward_add_batch(&lora.q_proj, x_seq, t_len, &mut qg_raws);

    let mut k_raws = vec![0.0_f32; t_len * kv_out];
    linear_forward_batch_f32(&qsa.k_proj, x_seq, t_len, &mut k_raws, smooth_w8);
    let k_lora_h = lora_forward_add_batch(&lora.k_proj, x_seq, t_len, &mut k_raws);

    let mut v_all = vec![0.0_f32; t_len * kv_out];
    linear_forward_batch_f32(&qsa.v_proj, x_seq, t_len, &mut v_all, smooth_w8);
    let v_lora_h = lora_forward_add_batch(&lora.v_proj, x_seq, t_len, &mut v_all);

    let mut iqk_all = vec![0.0_f32; t_len * i_qk_out];
    linear_forward_batch_f32(&qsa.index_qk_proj, x_seq, t_len, &mut iqk_all, smooth_w8);

    let mut q_all = vec![0.0_f32; t_len * o_in];
    let mut k_all = vec![0.0_f32; t_len * kv_out];
    let mut gates = vec![0.0_f32; t_len * o_in];
    let mut cos_all = vec![0.0_f32; t_len * rope_half];
    let mut sin_all = vec![0.0_f32; t_len * rope_half];
    let mut sels = Vec::with_capacity(t_len);

    let mut compressed_k = Vec::new();
    let mut tail_k = vec![0.0_f32; compress_ratio * cfg.indexer_head_dim];
    let mut tail_len = 0usize;
    let mut tail_start_pos = 0usize;
    let mut cos_g = vec![0.0_f32; rope_half];
    let mut sin_g = vec![0.0_f32; rope_half];

    for t in 0..t_len {
        let cos = &mut cos_all[t * rope_half..(t + 1) * rope_half];
        let sin = &mut sin_all[t * rope_half..(t + 1) * rope_half];
        compute_rope_cos_sin(t, rope_inv_freq, cos, sin);

        let qg_t = &qg_raws[t * o_in * 2..(t + 1) * o_in * 2];
        for qh in 0..n_q {
            let qg_off = qh * hd * 2;
            let q_dst = &mut q_all[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
            rmsnorm_one_centered(&qg_t[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
            apply_partial_rope_in_place(q_dst, cos, sin);
            gates[t * o_in + qh * hd..t * o_in + (qh + 1) * hd]
                .copy_from_slice(&qg_t[qg_off + hd..qg_off + hd * 2]);
        }
        for kvh in 0..n_kv {
            let k_dst = &mut k_all[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd];
            rmsnorm_one_centered(
                &k_raws[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd],
                &qsa.k_norm,
                None,
                eps,
                k_dst,
            );
            apply_partial_rope_in_place(k_dst, cos, sin);
        }
        sels.push(qsa_select_positions(
            cfg,
            rope_inv_freq,
            qsa,
            &iqk_all[t * i_qk_out..(t + 1) * i_qk_out],
            t,
            cos,
            sin,
            &mut compressed_k,
            &mut tail_k,
            &mut tail_len,
            &mut tail_start_pos,
            &mut cos_g,
            &mut sin_g,
        ));
    }

    let mut attn_out = vec![0.0_f32; t_len * o_in];
    let mut by_kvh: Vec<QsaKvhSaved> = (0..n_kv)
        .map(|_| QsaKvhSaved {
            probs: Vec::with_capacity(t_len),
            ctx: vec![0.0_f32; t_len * kv_groups * hd],
        })
        .collect();

    let attn_out_ptr = SendMutPtr(attn_out.as_mut_ptr());
    pool::par_chunks_mut(&mut by_kvh, 1, |kvh, slot| {
        let ks = &mut slot[0];
        for (t, sel) in sels.iter().enumerate() {
            let mut t_probs = Vec::with_capacity(kv_groups);
            for g in 0..kv_groups {
                let qh = kvh * kv_groups + g;
                let q_vec = &q_all[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
                let mut s_vec = vec![0.0_f32; sel.len()];
                for (idx, &kt) in sel.iter().enumerate() {
                    let k_vec = &k_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    s_vec[idx] = dot_f32(q_vec, k_vec) * scale;
                }
                softmax_in_place(&mut s_vec);
                let ctx_h = &mut ks.ctx[(t * kv_groups + g) * hd..(t * kv_groups + g + 1) * hd];
                for (&w, &kt) in s_vec.iter().zip(sel.iter()) {
                    let v_vec = &v_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    axpy_f32(ctx_h, w, v_vec);
                }
                // SAFETY: Each `kvh` owns strictly disjoint query heads `kvh*kv_groups..(kvh+1)*kv_groups`.
                let out_h = unsafe {
                    std::slice::from_raw_parts_mut({ attn_out_ptr }.0.add(t * o_in + qh * hd), hd)
                };
                let g_h = &gates[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
                for d in 0..hd {
                    out_h[d] = ctx_h[d] * sigmoid(g_h[d]);
                }
                t_probs.push(s_vec);
            }
            ks.probs.push(t_probs);
        }
    });

    let mut sub_outs = vec![0.0_f32; t_len * h];
    linear_forward_batch_f32(&qsa.o_proj, &attn_out, t_len, &mut sub_outs, smooth_w8);
    let o_lora_h = lora_forward_add_batch(&lora.o_proj, &attn_out, t_len, &mut sub_outs);

    (
        sub_outs,
        QsaSeqSaved {
            x_seq: x_seq.to_vec(),
            q_lora_h,
            k_lora_h,
            v_lora_h,
            qg_raws,
            k_raws,
            gates,
            cos_all,
            sin_all,
            sels,
            attn_out,
            o_lora_h,
            q_all,
            k_all,
            v_all,
            by_kvh,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn qsa_attention_slot_incremental(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    base_pos: usize,
    qg_raws: &[f32],
    k_raws: &[f32],
    v_seq: &[f32],
    iqk_all: &[f32],
    t_len: usize,
    state: &mut AttnState,
    attn_out: &mut [f32],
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
        unreachable!("QSA layer paired with non-Full AttnState");
    };

    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let o_in = n_q * hd;
    let kv_out = n_kv * hd;
    let kv_groups = n_q / n_kv;
    let scale = (hd as f32).sqrt().recip();
    let eps = cfg.rms_norm_eps;
    let rope_half = rope_inv_freq.len();
    let i_qk_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;

    let mut q_all = vec![0.0_f32; t_len * o_in];
    let mut gates = vec![0.0_f32; t_len * o_in];
    let mut sels = Vec::with_capacity(t_len);
    let mut cos = vec![0.0_f32; rope_half];
    let mut sin = vec![0.0_f32; rope_half];
    let mut cos_g = vec![0.0_f32; rope_half];
    let mut sin_g = vec![0.0_f32; rope_half];
    let mut k_tmp = vec![0.0_f32; hd];

    for t in 0..t_len {
        let pos = base_pos + t;
        compute_rope_cos_sin(pos, rope_inv_freq, &mut cos, &mut sin);
        let qg_t = &qg_raws[t * o_in * 2..(t + 1) * o_in * 2];
        for qh in 0..n_q {
            let qg_off = qh * hd * 2;
            let q_dst = &mut q_all[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
            rmsnorm_one_centered(&qg_t[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
            apply_partial_rope_in_place(q_dst, &cos, &sin);
            gates[t * o_in + qh * hd..t * o_in + (qh + 1) * hd]
                .copy_from_slice(&qg_t[qg_off + hd..qg_off + hd * 2]);
        }
        for kvh in 0..n_kv {
            rmsnorm_one_centered(
                &k_raws[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd],
                &qsa.k_norm,
                None,
                eps,
                &mut k_tmp,
            );
            apply_partial_rope_in_place(&mut k_tmp, &cos, &sin);
            k_cache.extend(k_tmp.iter().map(|&v| f32_to_f16(v)));
        }
        v_cache.extend(v_seq[t * kv_out..(t + 1) * kv_out].iter().map(|&v| f32_to_f16(v)));
        sels.push(qsa_select_positions(
            cfg,
            rope_inv_freq,
            qsa,
            &iqk_all[t * i_qk_out..(t + 1) * i_qk_out],
            pos,
            &cos,
            &sin,
            compressed_k,
            tail_k,
            tail_len,
            tail_start_pos,
            &mut cos_g,
            &mut sin_g,
        ));
    }

    let attn_out_ptr = SendMutPtr(attn_out.as_mut_ptr());
    let mut kvh_indices: Vec<usize> = (0..n_kv).collect();
    pool::par_chunks_mut(&mut kvh_indices, 1, |_, slot| {
        let kvh = slot[0];
        let mut scores = Vec::new();
        for (t, sel) in sels.iter().enumerate() {
            scores.resize(sel.len(), 0.0);
            for g in 0..kv_groups {
                let qh = kvh * kv_groups + g;
                let q_vec = &q_all[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
                for (idx, &kt) in sel.iter().enumerate() {
                    let k_vec = &k_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    scores[idx] = dot_f16_f32(q_vec, k_vec) * scale;
                }
                softmax_in_place(&mut scores);
                // SAFETY: Each `kvh` owns strictly disjoint query heads `kvh*kv_groups..(kvh+1)*kv_groups`.
                let out_h = unsafe {
                    std::slice::from_raw_parts_mut({ attn_out_ptr }.0.add(t * o_in + qh * hd), hd)
                };
                out_h.fill(0.0);
                for (&w, &kt) in scores.iter().zip(sel.iter()) {
                    let v_vec = &v_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    axpy_f16_f32(out_h, w, v_vec);
                }
                let g_h = &gates[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
                for d in 0..hd {
                    out_h[d] *= sigmoid(g_h[d]);
                }
            }
        }
    });
}

fn qsa_backward_seq(
    cfg: &Qwen4Config,
    qsa: &QsaWeights,
    lora: &mut QsaLora,
    saved: &QsaSeqSaved,
    d_sub_out: &[f32],
    d_x_out: &mut [f32],
) {
    let h = cfg.hidden_size;
    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let o_in = n_q * hd;
    let kv_out = n_kv * hd;
    let kv_groups = n_q / n_kv;
    let scale = (hd as f32).sqrt().recip();
    let eps = cfg.rms_norm_eps;
    let rope_half = saved.cos_all.len() / saved.sels.len();
    let t_len = saved.sels.len();

    let mut d_attn_all = vec![0.0_f32; t_len * o_in];
    lora_backward_batch_add(
        &mut lora.o_proj,
        &saved.attn_out,
        &saved.o_lora_h,
        d_sub_out,
        t_len,
        &mut d_attn_all,
    );
    linear_transpose_batch_add(&qsa.o_proj, d_sub_out, t_len, &mut d_attn_all);

    struct KvhGrad {
        d_qg: Vec<f32>,
        d_k: Vec<f32>,
        d_v: Vec<f32>,
    }
    let mut kvh_grads: Vec<KvhGrad> = (0..n_kv)
        .map(|_| KvhGrad {
            d_qg: vec![0.0_f32; t_len * kv_groups * hd * 2],
            d_k: vec![0.0_f32; t_len * hd],
            d_v: vec![0.0_f32; t_len * hd],
        })
        .collect();

    pool::par_chunks_mut(&mut kvh_grads, 1, |kvh, slot| {
        let kg = &mut slot[0];
        let ks = &saved.by_kvh[kvh];
        let mut d_ctx = vec![0.0_f32; hd];
        let mut d_q = vec![0.0_f32; hd];
        for t in (0..t_len).rev() {
            let sel = &saved.sels[t];
            let cos = &saved.cos_all[t * rope_half..(t + 1) * rope_half];
            let sin = &saved.sin_all[t * rope_half..(t + 1) * rope_half];
            for g in 0..kv_groups {
                let qh = kvh * kv_groups + g;
                let dqg_off = (t * kv_groups + g) * hd * 2;
                let ctx_h = &ks.ctx[(t * kv_groups + g) * hd..(t * kv_groups + g + 1) * hd];
                for d in 0..hd {
                    let da = d_attn_all[t * o_in + qh * hd + d];
                    let gs = sigmoid(saved.gates[t * o_in + qh * hd + d]);
                    d_ctx[d] = da * gs;
                    kg.d_qg[dqg_off + hd + d] = da * ctx_h[d] * gs * (1.0 - gs);
                }

                let probs = &ks.probs[t][g];
                let mut d_probs = vec![0.0_f32; sel.len()];
                for (idx, &kt) in sel.iter().enumerate() {
                    let v_vec = &saved.v_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    d_probs[idx] = d_ctx.iter().zip(v_vec).map(|(&a, &b)| a * b).sum();
                    axpy_f32(&mut kg.d_v[kt * hd..(kt + 1) * hd], probs[idx], &d_ctx);
                }

                let mut d_scores = vec![0.0_f32; sel.len()];
                softmax_backward(probs, &d_probs, &mut d_scores);

                let q_vec = &saved.q_all[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
                d_q.fill(0.0);
                for (idx, &kt) in sel.iter().enumerate() {
                    let ds = d_scores[idx] * scale;
                    let k_vec = &saved.k_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                    axpy_f32(&mut d_q, ds, k_vec);
                    axpy_f32(&mut kg.d_k[kt * hd..(kt + 1) * hd], ds, q_vec);
                }
                apply_partial_rope_backward_in_place(&mut d_q, cos, sin);
                rmsnorm_one_centered_backward_add(
                    &saved.qg_raws[t * o_in * 2 + qh * hd * 2..t * o_in * 2 + qh * hd * 2 + hd],
                    &qsa.q_norm,
                    None,
                    eps,
                    &d_q,
                    &mut kg.d_qg[dqg_off..dqg_off + hd],
                );
            }
        }
    });

    let mut d_qg_all = vec![0.0_f32; t_len * o_in * 2];
    let mut d_k_raw_all = vec![0.0_f32; t_len * kv_out];
    let mut d_v_all = vec![0.0_f32; t_len * kv_out];

    for t in 0..t_len {
        let cos = &saved.cos_all[t * rope_half..(t + 1) * rope_half];
        let sin = &saved.sin_all[t * rope_half..(t + 1) * rope_half];
        for (kvh, kg) in kvh_grads.iter().enumerate() {
            for g in 0..kv_groups {
                let qh = kvh * kv_groups + g;
                let src = &kg.d_qg[(t * kv_groups + g) * hd * 2..(t * kv_groups + g + 1) * hd * 2];
                d_qg_all[t * o_in * 2 + qh * hd * 2..t * o_in * 2 + (qh + 1) * hd * 2]
                    .copy_from_slice(src);
            }
            let mut d_k = kg.d_k[t * hd..(t + 1) * hd].to_vec();
            apply_partial_rope_backward_in_place(&mut d_k, cos, sin);
            rmsnorm_one_centered_backward_add(
                &saved.k_raws[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd],
                &qsa.k_norm,
                None,
                eps,
                &d_k,
                &mut d_k_raw_all[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd],
            );
            d_v_all[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd]
                .copy_from_slice(&kg.d_v[t * hd..(t + 1) * hd]);
        }
    }

    assert_eq!(d_x_out.len(), t_len * h);
    lora_backward_batch_add(
        &mut lora.q_proj,
        &saved.x_seq,
        &saved.q_lora_h,
        &d_qg_all,
        t_len,
        d_x_out,
    );
    linear_transpose_batch_add(&qsa.q_proj, &d_qg_all, t_len, d_x_out);

    lora_backward_batch_add(
        &mut lora.k_proj,
        &saved.x_seq,
        &saved.k_lora_h,
        &d_k_raw_all,
        t_len,
        d_x_out,
    );
    linear_transpose_batch_add(&qsa.k_proj, &d_k_raw_all, t_len, d_x_out);

    lora_backward_batch_add(
        &mut lora.v_proj,
        &saved.x_seq,
        &saved.v_lora_h,
        &d_v_all,
        t_len,
        d_x_out,
    );
    linear_transpose_batch_add(&qsa.v_proj, &d_v_all, t_len, d_x_out);
}

#[derive(Clone, Copy)]
struct RoutedAssign {
    tok: usize,
    exp_idx: usize,
    weight: f32,
}

struct MoeSeqSaved {
    router_probs: Vec<f32>,
    router_lora_h: Vec<f32>,
    sh_gate: Vec<f32>,
    sh_gate_lora_h: Vec<f32>,
    sh_up: Vec<f32>,
    sh_up_lora_h: Vec<f32>,
    sh_mid: Vec<f32>,
    sh_dn_lora_h: Vec<f32>,
    sh_out: Vec<f32>,
    sh_scale: Vec<f32>,
    assigns: Vec<RoutedAssign>,
    gu_all: Vec<f32>,
    gu_lora_h: Option<Vec<f32>>,
    mid_all: Vec<f32>,
    dn_lora_h: Option<Vec<f32>>,
    exp_out_all: Vec<f32>,
}

fn route_topk_probs(router: &[f32], k_exp: usize, norm_topk_prob: bool) -> Vec<(usize, f32)> {
    let mut topk: Vec<(usize, f32)> = Vec::with_capacity(k_exp);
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
    if norm_topk_prob {
        let sum: f32 = topk.iter().map(|&(_, w)| w).sum();
        let inv = sum.recip();
        for &mut (_, ref mut w) in &mut topk {
            *w *= inv;
        }
    }
    topk
}

fn group_assigns_by_expert(
    assigns: &[RoutedAssign],
    num_experts: usize,
    use_tok_as_x: bool,
) -> Vec<(usize, Vec<(usize, usize)>)> {
    let mut buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_experts];
    for (ai, a) in assigns.iter().enumerate() {
        let xi = if use_tok_as_x { a.tok } else { ai };
        buckets[a.exp_idx].push((xi, ai));
    }
    buckets
        .into_iter()
        .enumerate()
        .filter(|(_, v)| !v.is_empty())
        .collect()
}

fn moe_forward_seq(
    cfg: &Qwen4Config,
    moe: &MoeWeights,
    lora: &MoeLora,
    x_seq: &[f32],
    t_len: usize,
    smooth_w8: bool,
) -> (Vec<f32>, MoeSeqSaved) {
    let h = cfg.hidden_size;
    let i_sh = cfg.shared_expert_intermediate_size;
    let i_moe = cfg.moe_intermediate_size;
    let n_exp = moe.num_experts;
    let k_exp = cfg.num_experts_per_tok;

    let mut router_probs = vec![0.0_f32; t_len * n_exp];
    linear_forward_batch_f32(&moe.gate, x_seq, t_len, &mut router_probs, smooth_w8);
    let router_lora_h = lora_forward_add_batch(&lora.gate, x_seq, t_len, &mut router_probs);

    let mut assigns = Vec::with_capacity(t_len * k_exp);
    for t in 0..t_len {
        let rp = &mut router_probs[t * n_exp..(t + 1) * n_exp];
        softmax_in_place(rp);
        for (exp_idx, weight) in route_topk_probs(rp, k_exp, cfg.norm_topk_prob) {
            assigns.push(RoutedAssign {
                tok: t,
                exp_idx,
                weight,
            });
        }
    }

    let mut sh_gate = vec![0.0_f32; t_len * i_sh];
    linear_forward_batch_f32(&moe.shared_gate, x_seq, t_len, &mut sh_gate, smooth_w8);
    let sh_gate_lora_h = lora_forward_add_batch(&lora.shared_gate, x_seq, t_len, &mut sh_gate);

    let mut sh_up = vec![0.0_f32; t_len * i_sh];
    linear_forward_batch_f32(&moe.shared_up, x_seq, t_len, &mut sh_up, smooth_w8);
    let sh_up_lora_h = lora_forward_add_batch(&lora.shared_up, x_seq, t_len, &mut sh_up);

    let mut sh_mid = vec![0.0_f32; t_len * i_sh];
    for t in 0..t_len {
        swiglu_slice(
            &sh_gate[t * i_sh..(t + 1) * i_sh],
            &sh_up[t * i_sh..(t + 1) * i_sh],
            &mut sh_mid[t * i_sh..(t + 1) * i_sh],
        );
    }

    let mut sh_out = vec![0.0_f32; t_len * h];
    linear_forward_batch_f32(&moe.shared_down, &sh_mid, t_len, &mut sh_out, smooth_w8);
    let sh_dn_lora_h = lora_forward_add_batch(&lora.shared_down, &sh_mid, t_len, &mut sh_out);

    let mut sh_scale = vec![0.0_f32; t_len];
    let mut sub_out = vec![0.0_f32; t_len * h];
    for t in 0..t_len {
        let sc = sigmoid(dot_bf16_f32(
            moe.shared_expert_gate.bytes(),
            &x_seq[t * h..(t + 1) * h],
        ));
        sh_scale[t] = sc;
        for d in 0..h {
            sub_out[t * h + d] = sh_out[t * h + d] * sc;
        }
    }

    let n_assign = assigns.len();
    let mut gu_all = vec![0.0_f32; n_assign * 2 * i_moe];
    let gu_groups = group_assigns_by_expert(&assigns, n_exp, true);
    expert_forward_batch_grouped(
        &moe.experts_gate_up,
        &gu_groups,
        x_seq,
        t_len,
        &mut gu_all,
        smooth_w8,
    );
    let gu_lora_h = lora.experts_gate_up.as_ref().map(|ls| {
        let rank = ls[0].rank;
        let mut h_all = vec![0.0_f32; n_assign * rank];
        for (ai, a) in assigns.iter().enumerate() {
            let lh = ls[a.exp_idx].forward_add(
                &x_seq[a.tok * h..(a.tok + 1) * h],
                &mut gu_all[ai * 2 * i_moe..(ai + 1) * 2 * i_moe],
            );
            h_all[ai * rank..(ai + 1) * rank].copy_from_slice(&lh);
        }
        h_all
    });

    let mut mid_all = vec![0.0_f32; n_assign * i_moe];
    for ai in 0..n_assign {
        let gu = &gu_all[ai * 2 * i_moe..(ai + 1) * 2 * i_moe];
        swiglu_slice(&gu[..i_moe], &gu[i_moe..], &mut mid_all[ai * i_moe..(ai + 1) * i_moe]);
    }

    let mut exp_out_all = vec![0.0_f32; n_assign * h];
    let dn_groups = group_assigns_by_expert(&assigns, n_exp, false);
    expert_forward_batch_grouped(
        &moe.experts_down,
        &dn_groups,
        &mid_all,
        n_assign,
        &mut exp_out_all,
        smooth_w8,
    );
    let dn_lora_h = lora.experts_down.as_ref().map(|ls| {
        let rank = ls[0].rank;
        let mut h_all = vec![0.0_f32; n_assign * rank];
        for (ai, a) in assigns.iter().enumerate() {
            let lh = ls[a.exp_idx].forward_add(
                &mid_all[ai * i_moe..(ai + 1) * i_moe],
                &mut exp_out_all[ai * h..(ai + 1) * h],
            );
            h_all[ai * rank..(ai + 1) * rank].copy_from_slice(&lh);
        }
        h_all
    });

    for (ai, a) in assigns.iter().enumerate() {
        axpy_f32(
            &mut sub_out[a.tok * h..(a.tok + 1) * h],
            a.weight,
            &exp_out_all[ai * h..(ai + 1) * h],
        );
    }

    (
        sub_out,
        MoeSeqSaved {
            router_probs,
            router_lora_h,
            sh_gate,
            sh_gate_lora_h,
            sh_up,
            sh_up_lora_h,
            sh_mid,
            sh_dn_lora_h,
            sh_out,
            sh_scale,
            assigns,
            gu_all,
            gu_lora_h,
            mid_all,
            dn_lora_h,
            exp_out_all,
        },
    )
}

fn moe_forward_seq_no_save(
    cfg: &Qwen4Config,
    moe: &MoeWeights,
    lora: &MoeLora,
    x_seq: &[f32],
    t_len: usize,
    sub_out: &mut [f32],
) {
    let h = cfg.hidden_size;
    let i_sh = cfg.shared_expert_intermediate_size;
    let i_moe = cfg.moe_intermediate_size;
    let n_exp = moe.num_experts;
    let k_exp = cfg.num_experts_per_tok;

    let mut router_probs = vec![0.0_f32; t_len * n_exp];
    linear_forward_batch_f32(&moe.gate, x_seq, t_len, &mut router_probs, false);
    lora_forward_add_batch_no_save(&lora.gate, x_seq, t_len, &mut router_probs);

    let mut assigns = Vec::with_capacity(t_len * k_exp);
    for t in 0..t_len {
        let rp = &mut router_probs[t * n_exp..(t + 1) * n_exp];
        softmax_in_place(rp);
        for (exp_idx, weight) in route_topk_probs(rp, k_exp, cfg.norm_topk_prob) {
            assigns.push(RoutedAssign {
                tok: t,
                exp_idx,
                weight,
            });
        }
    }

    let mut sh_gate = vec![0.0_f32; t_len * i_sh];
    linear_forward_batch_f32(&moe.shared_gate, x_seq, t_len, &mut sh_gate, false);
    lora_forward_add_batch_no_save(&lora.shared_gate, x_seq, t_len, &mut sh_gate);

    let mut sh_up = vec![0.0_f32; t_len * i_sh];
    linear_forward_batch_f32(&moe.shared_up, x_seq, t_len, &mut sh_up, false);
    lora_forward_add_batch_no_save(&lora.shared_up, x_seq, t_len, &mut sh_up);

    let mut sh_mid = vec![0.0_f32; t_len * i_sh];
    for t in 0..t_len {
        swiglu_slice(
            &sh_gate[t * i_sh..(t + 1) * i_sh],
            &sh_up[t * i_sh..(t + 1) * i_sh],
            &mut sh_mid[t * i_sh..(t + 1) * i_sh],
        );
    }

    let mut sh_out = vec![0.0_f32; t_len * h];
    linear_forward_batch_f32(&moe.shared_down, &sh_mid, t_len, &mut sh_out, false);
    lora_forward_add_batch_no_save(&lora.shared_down, &sh_mid, t_len, &mut sh_out);

    for t in 0..t_len {
        let sc = sigmoid(dot_bf16_f32(
            moe.shared_expert_gate.bytes(),
            &x_seq[t * h..(t + 1) * h],
        ));
        for d in 0..h {
            sub_out[t * h + d] = sh_out[t * h + d] * sc;
        }
    }

    let n_assign = assigns.len();
    let mut gu_all = vec![0.0_f32; n_assign * 2 * i_moe];
    let gu_groups = group_assigns_by_expert(&assigns, n_exp, true);
    expert_forward_batch_grouped(
        &moe.experts_gate_up,
        &gu_groups,
        x_seq,
        t_len,
        &mut gu_all,
        false,
    );
    if let Some(ls) = &lora.experts_gate_up {
        for (ai, a) in assigns.iter().enumerate() {
            let _ = ls[a.exp_idx].forward_add(
                &x_seq[a.tok * h..(a.tok + 1) * h],
                &mut gu_all[ai * 2 * i_moe..(ai + 1) * 2 * i_moe],
            );
        }
    }

    let mut mid_all = vec![0.0_f32; n_assign * i_moe];
    for ai in 0..n_assign {
        let gu = &gu_all[ai * 2 * i_moe..(ai + 1) * 2 * i_moe];
        swiglu_slice(&gu[..i_moe], &gu[i_moe..], &mut mid_all[ai * i_moe..(ai + 1) * i_moe]);
    }

    let mut exp_out_all = vec![0.0_f32; n_assign * h];
    let dn_groups = group_assigns_by_expert(&assigns, n_exp, false);
    expert_forward_batch_grouped(
        &moe.experts_down,
        &dn_groups,
        &mid_all,
        n_assign,
        &mut exp_out_all,
        false,
    );
    if let Some(ls) = &lora.experts_down {
        for (ai, a) in assigns.iter().enumerate() {
            let _ = ls[a.exp_idx].forward_add(
                &mid_all[ai * i_moe..(ai + 1) * i_moe],
                &mut exp_out_all[ai * h..(ai + 1) * h],
            );
        }
    }

    for (ai, a) in assigns.iter().enumerate() {
        axpy_f32(
            &mut sub_out[a.tok * h..(a.tok + 1) * h],
            a.weight,
            &exp_out_all[ai * h..(ai + 1) * h],
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn moe_backward_seq_add(
    cfg: &Qwen4Config,
    moe: &MoeWeights,
    lora: &mut MoeLora,
    x_seq: &[f32],
    saved: &MoeSeqSaved,
    d_sub_out: &[f32],
    t_len: usize,
    d_x_seq: &mut [f32],
) {
    let h = cfg.hidden_size;
    let i_sh = cfg.shared_expert_intermediate_size;
    let i_moe = cfg.moe_intermediate_size;
    let n_exp = moe.num_experts;
    let n_assign = saved.assigns.len();

    let mut d_w = vec![0.0_f32; n_assign];
    let mut d_exp_out_all = vec![0.0_f32; n_assign * h];
    let mut d_mid_all = vec![0.0_f32; n_assign * i_moe];

    for (ai, a) in saved.assigns.iter().enumerate() {
        let ds = &d_sub_out[a.tok * h..(a.tok + 1) * h];
        let eo = &saved.exp_out_all[ai * h..(ai + 1) * h];
        d_w[ai] = dot_f32(ds, eo);
        for d in 0..h {
            d_exp_out_all[ai * h + d] = ds[d] * a.weight;
        }
        if let (Some(ls), Some(lh_all)) = (&mut lora.experts_down, &saved.dn_lora_h) {
            let rank = ls[0].rank;
            let dm = ls[a.exp_idx].backward(
                &saved.mid_all[ai * i_moe..(ai + 1) * i_moe],
                &lh_all[ai * rank..(ai + 1) * rank],
                &d_exp_out_all[ai * h..(ai + 1) * h],
            );
            d_mid_all[ai * i_moe..(ai + 1) * i_moe].copy_from_slice(&dm);
        }
    }

    let dn_groups = group_assigns_by_expert(&saved.assigns, n_exp, false);
    expert_transpose_batch_grouped(&moe.experts_down, &dn_groups, &d_exp_out_all, &mut d_mid_all);

    let mut d_gu_all = vec![0.0_f32; n_assign * 2 * i_moe];
    for ai in 0..n_assign {
        let gu = &saved.gu_all[ai * 2 * i_moe..(ai + 1) * 2 * i_moe];
        let dm = &d_mid_all[ai * i_moe..(ai + 1) * i_moe];
        let dg = &mut d_gu_all[ai * 2 * i_moe..(ai + 1) * 2 * i_moe];
        for i in 0..i_moe {
            let g = gu[i];
            let u = gu[i_moe + i];
            dg[i] = dm[i] * u * silu_deriv(g);
            dg[i_moe + i] = dm[i] * silu(g);
        }
    }

    let mut d_x_assign = vec![0.0_f32; n_assign * h];
    if let (Some(ls), Some(lh_all)) = (&mut lora.experts_gate_up, &saved.gu_lora_h) {
        let rank = ls[0].rank;
        for (ai, a) in saved.assigns.iter().enumerate() {
            let dx_e = ls[a.exp_idx].backward(
                &x_seq[a.tok * h..(a.tok + 1) * h],
                &lh_all[ai * rank..(ai + 1) * rank],
                &d_gu_all[ai * 2 * i_moe..(ai + 1) * 2 * i_moe],
            );
            d_x_assign[ai * h..(ai + 1) * h].copy_from_slice(&dx_e);
        }
    }
    let gu_groups = group_assigns_by_expert(&saved.assigns, n_exp, false);
    expert_transpose_batch_grouped(&moe.experts_gate_up, &gu_groups, &d_gu_all, &mut d_x_assign);
    for (ai, a) in saved.assigns.iter().enumerate() {
        axpy_f32(
            &mut d_x_seq[a.tok * h..(a.tok + 1) * h],
            1.0,
            &d_x_assign[ai * h..(ai + 1) * h],
        );
    }

    let mut d_router_all = vec![0.0_f32; t_len * n_exp];
    let mut assign_ranges = vec![(0usize, 0usize); t_len];
    let mut cur = 0usize;
    while cur < n_assign {
        let tok = saved.assigns[cur].tok;
        let start = cur;
        while cur < n_assign && saved.assigns[cur].tok == tok {
            cur += 1;
        }
        assign_ranges[tok] = (start, cur);
    }
    for (t, &(start, end)) in assign_ranges.iter().enumerate() {
        let rp = &saved.router_probs[t * n_exp..(t + 1) * n_exp];
        let mut d_probs = vec![0.0_f32; n_exp];
        if cfg.norm_topk_prob {
            let sum_p: f32 = saved.assigns[start..end]
                .iter()
                .map(|a| rp[a.exp_idx])
                .sum();
            let inv_sum = sum_p.recip();
            let dot_dw_w: f32 = d_w[start..end]
                .iter()
                .zip(&saved.assigns[start..end])
                .map(|(&dw, a)| dw * a.weight)
                .sum();
            for (&dw, a) in d_w[start..end].iter().zip(&saved.assigns[start..end]) {
                d_probs[a.exp_idx] = inv_sum * (dw - dot_dw_w);
            }
        } else {
            for (&dw, a) in d_w[start..end].iter().zip(&saved.assigns[start..end]) {
                d_probs[a.exp_idx] = dw;
            }
        }
        softmax_backward(rp, &d_probs, &mut d_router_all[t * n_exp..(t + 1) * n_exp]);
    }
    lora_backward_batch_add(
        &mut lora.gate,
        x_seq,
        &saved.router_lora_h,
        &d_router_all,
        t_len,
        d_x_seq,
    );
    linear_transpose_batch_add(&moe.gate, &d_router_all, t_len, d_x_seq);

    let mut d_sh_out_all = vec![0.0_f32; t_len * h];
    for t in 0..t_len {
        let ds = &d_sub_out[t * h..(t + 1) * h];
        let so = &saved.sh_out[t * h..(t + 1) * h];
        let sc = saved.sh_scale[t];
        let d_sh_scale = dot_f32(ds, so);
        let d_sh_gate_dot = d_sh_scale * sc * (1.0 - sc);
        axpy_bf16_f32(
            &mut d_x_seq[t * h..(t + 1) * h],
            d_sh_gate_dot,
            moe.shared_expert_gate.bytes(),
        );
        for d in 0..h {
            d_sh_out_all[t * h + d] = ds[d] * sc;
        }
    }

    let mut d_sh_mid_all = vec![0.0_f32; t_len * i_sh];
    lora_backward_batch_add(
        &mut lora.shared_down,
        &saved.sh_mid,
        &saved.sh_dn_lora_h,
        &d_sh_out_all,
        t_len,
        &mut d_sh_mid_all,
    );
    linear_transpose_batch_add(&moe.shared_down, &d_sh_out_all, t_len, &mut d_sh_mid_all);

    let mut d_sh_gate_all = vec![0.0_f32; t_len * i_sh];
    let mut d_sh_up_all = vec![0.0_f32; t_len * i_sh];
    for i in 0..(t_len * i_sh) {
        d_sh_gate_all[i] = d_sh_mid_all[i] * saved.sh_up[i] * silu_deriv(saved.sh_gate[i]);
        d_sh_up_all[i] = d_sh_mid_all[i] * silu(saved.sh_gate[i]);
    }
    lora_backward_batch_add(
        &mut lora.shared_up,
        x_seq,
        &saved.sh_up_lora_h,
        &d_sh_up_all,
        t_len,
        d_x_seq,
    );
    linear_transpose_batch_add(&moe.shared_up, &d_sh_up_all, t_len, d_x_seq);

    lora_backward_batch_add(
        &mut lora.shared_gate,
        x_seq,
        &saved.sh_gate_lora_h,
        &d_sh_gate_all,
        t_len,
        d_x_seq,
    );
    linear_transpose_batch_add(&moe.shared_gate, &d_sh_gate_all, t_len, d_x_seq);
}

fn embed_sequence(model: &Qwen4Model, token_ids: &[u32]) -> Vec<f32> {
    let cfg = &model.config;
    let hidden = cfg.hidden_size;
    let hc_hidden = cfg.hc_count * hidden;
    let mut h_buf = vec![0.0_f32; token_ids.len() * hc_hidden];
    let mut emb_row = vec![0.0_f32; hidden];
    for (t, &tok) in token_ids.iter().enumerate() {
        assert!((tok as usize) < cfg.vocab_size, "token_id {tok} out of vocab");
        decode_bf16_slice(model.embed_tokens.row_bytes(tok as usize, hidden), &mut emb_row);
        for c in 0..cfg.hc_count {
            let off = t * hc_hidden + c * hidden;
            h_buf[off..off + hidden].copy_from_slice(&emb_row);
        }
    }
    h_buf
}

fn forward_layers_multi_incremental(
    model: &Qwen4Model,
    adapter: &Qwen4BackboneLora,
    slots: &mut [SlotForwardItem<'_>],
    ranges: &[(usize, usize)],
    t_total: usize,
    h_buf: &mut [f32],
    defer_mlps_from: Option<usize>,
) {
    let limit_layers = defer_mlps_from.map_or(model.layers.len(), |ls| ls + 1);
    let cfg = &model.config;
    let hidden = cfg.hidden_size;
    let hc_hidden = cfg.hc_count * hidden;
    let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let conv_dim = key_dim * 2 + val_dim;
    let o_in = cfg.num_attention_heads * cfg.head_dim;
    let kv_out = cfg.num_key_value_heads * cfg.head_dim;
    let i_qk_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;

    let mut mixed_seq = vec![0.0_f32; t_total * hidden];
    let mut sub_outs = vec![0.0_f32; t_total * hidden];

    for l_idx in 0..limit_layers {
        let layer = &model.layers[l_idx];
        let layer_lora = &adapter.layers[l_idx];

        if let (Some(ple), Some(ple_lora)) = (&layer.ple, &layer_lora.ple) {
            for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
                let ple_state = slot.cache.ple_states[l_idx]
                    .as_mut()
                    .expect("PLE layer state initialized");
                ple_forward_slot_incremental(
                    cfg,
                    ple,
                    ple_lora,
                    slot.tokens,
                    ple_state,
                    &mut h_buf[start * hc_hidden..end * hc_hidden],
                );
            }
        }

        if let (Some(attn_hc), Some(attn_hc_lora)) = (&layer.attn_hc, &layer_lora.attn_hc) {
            let injs = hc_mix_forward_batch_no_save(
                cfg,
                attn_hc,
                attn_hc_lora,
                h_buf,
                t_total,
                true,
                &mut mixed_seq,
            );
            match (&layer.attn, &layer_lora.attn) {
                (LayerAttn::Linear(gdn), LayerAttnLora::Linear(gdn_lora)) => {
                    let mut qkv_raws = vec![0.0_f32; t_total * conv_dim];
                    linear_forward_batch_f32(&gdn.in_proj_qkv, &mixed_seq, t_total, &mut qkv_raws, false);
                    lora_forward_add_batch_no_save(&gdn_lora.in_proj_qkv, &mixed_seq, t_total, &mut qkv_raws);

                    let mut z_seq = vec![0.0_f32; t_total * val_dim];
                    linear_forward_batch_f32(&gdn.in_proj_z, &mixed_seq, t_total, &mut z_seq, false);
                    lora_forward_add_batch_no_save(&gdn_lora.in_proj_z, &mixed_seq, t_total, &mut z_seq);

                    let mut b_seq = vec![0.0_f32; t_total * cfg.linear_num_value_heads];
                    linear_forward_batch_f32(&gdn.in_proj_b, &mixed_seq, t_total, &mut b_seq, false);

                    let mut a_seq = vec![0.0_f32; t_total * cfg.linear_num_value_heads];
                    linear_forward_batch_f32(&gdn.in_proj_a, &mixed_seq, t_total, &mut a_seq, false);

                    let mut heads_out = vec![0.0_f32; t_total * val_dim];
                    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
                        let AttnState::Linear {
                            conv_state,
                            recurrent_state,
                        } = &mut slot.cache.attn_states[l_idx]
                        else {
                            unreachable!("GDN layer paired with non-Linear AttnState");
                        };
                        gdn_recurrence_slot_incremental(
                            cfg,
                            gdn,
                            &mut qkv_raws[start * conv_dim..end * conv_dim],
                            &z_seq[start * val_dim..end * val_dim],
                            &b_seq[start * cfg.linear_num_value_heads..end * cfg.linear_num_value_heads],
                            &a_seq[start * cfg.linear_num_value_heads..end * cfg.linear_num_value_heads],
                            end - start,
                            conv_state,
                            recurrent_state,
                            &mut heads_out[start * val_dim..end * val_dim],
                        );
                    }
                    linear_forward_batch_f32(&gdn.out_proj, &heads_out, t_total, &mut sub_outs, false);
                    lora_forward_add_batch_no_save(&gdn_lora.out_proj, &heads_out, t_total, &mut sub_outs);
                }
                (LayerAttn::Full(qsa), LayerAttnLora::Full(qsa_lora)) => {
                    let mut qg_raws = vec![0.0_f32; t_total * o_in * 2];
                    linear_forward_batch_f32(&qsa.q_proj, &mixed_seq, t_total, &mut qg_raws, false);
                    lora_forward_add_batch_no_save(&qsa_lora.q_proj, &mixed_seq, t_total, &mut qg_raws);

                    let mut k_raws = vec![0.0_f32; t_total * kv_out];
                    linear_forward_batch_f32(&qsa.k_proj, &mixed_seq, t_total, &mut k_raws, false);
                    lora_forward_add_batch_no_save(&qsa_lora.k_proj, &mixed_seq, t_total, &mut k_raws);

                    let mut v_seq = vec![0.0_f32; t_total * kv_out];
                    linear_forward_batch_f32(&qsa.v_proj, &mixed_seq, t_total, &mut v_seq, false);
                    lora_forward_add_batch_no_save(&qsa_lora.v_proj, &mixed_seq, t_total, &mut v_seq);

                    let mut iqk_all = vec![0.0_f32; t_total * i_qk_out];
                    linear_forward_batch_f32(&qsa.index_qk_proj, &mixed_seq, t_total, &mut iqk_all, false);

                    let mut attn_out = vec![0.0_f32; t_total * o_in];
                    for (slot, &(start, end)) in slots.iter_mut().zip(ranges.iter()) {
                        qsa_attention_slot_incremental(
                            cfg,
                            &model.rope_inv_freq,
                            qsa,
                            slot.cache.pos,
                            &qg_raws[start * o_in * 2..end * o_in * 2],
                            &k_raws[start * kv_out..end * kv_out],
                            &v_seq[start * kv_out..end * kv_out],
                            &iqk_all[start * i_qk_out..end * i_qk_out],
                            end - start,
                            &mut slot.cache.attn_states[l_idx],
                            &mut attn_out[start * o_in..end * o_in],
                        );
                    }
                    linear_forward_batch_f32(&qsa.o_proj, &attn_out, t_total, &mut sub_outs, false);
                    lora_forward_add_batch_no_save(&qsa_lora.o_proj, &attn_out, t_total, &mut sub_outs);
                }
                _ => unreachable!("layer attention mismatch between model and adapter"),
            }
            hc_inject_batch_in_place(h_buf, &sub_outs, &injs, t_total, cfg);
        }

        if defer_mlps_from.is_none_or(|ls| l_idx < ls) {
            let injs = hc_mix_forward_batch_no_save(
                cfg,
                &layer.mlp_hc,
                &layer_lora.mlp_hc,
                h_buf,
                t_total,
                true,
                &mut mixed_seq,
            );
            moe_forward_seq_no_save(cfg, &layer.mlp, &layer_lora.moe, &mixed_seq, t_total, &mut sub_outs);
            hc_inject_batch_in_place(h_buf, &sub_outs, &injs, t_total, cfg);
        }
    }

    for slot in slots.iter_mut() {
        slot.cache.pos += slot.tokens.len();
        slot.cache.fed_tokens.extend_from_slice(slot.tokens);
    }
}

/// Incremental multi-slot forward pass applying a `DRSKLR02` [`Qwen4BackboneLora`] adapter
/// across all active layers while updating each slot's [`DecodeCache`] identically to
/// `Qwen4Model::forward_multi_slot_into`.
pub fn forward_multi_slot_with_backbone_lora_into(
    model: &Qwen4Model,
    adapter: &Qwen4BackboneLora,
    items: &mut [SlotForwardItem<'_>],
    out_logits: &mut [f32],
) {
    if items.is_empty() {
        assert!(out_logits.is_empty());
        return;
    }
    let cfg = &model.config;
    let hidden = cfg.hidden_size;
    let hc_hidden = cfg.hc_count * hidden;
    let vocab = cfg.lm_head_vocab_size;
    assert_eq!(adapter.layers.len(), model.layers.len());

    let mut ranges = Vec::with_capacity(items.len());
    let mut t_total = 0usize;
    let mut n_out = 0usize;
    for slot in items.iter() {
        assert!(
            !slot.tokens.is_empty(),
            "forward_multi_slot_with_backbone_lora_into slot must contain at least one token"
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
    assert_eq!(out_logits.len(), n_out * vocab);

    let mut h_buf = vec![0.0_f32; t_total * hc_hidden];
    let mut emb_row = vec![0.0_f32; hidden];
    for (slot, &(start, _)) in items.iter().zip(ranges.iter()) {
        for (local_t, &tok) in slot.tokens.iter().enumerate() {
            assert!((tok as usize) < cfg.vocab_size, "token_id {tok} out of vocab");
            let t = start + local_t;
            decode_bf16_slice(model.embed_tokens.row_bytes(tok as usize, hidden), &mut emb_row);
            for c in 0..cfg.hc_count {
                let off = t * hc_hidden + c * hidden;
                h_buf[off..off + hidden].copy_from_slice(&emb_row);
            }
        }
    }

    let last_stateful = model
        .layers
        .iter()
        .rposition(|l| l.ple.is_some() || !matches!(l.attn, LayerAttn::None));
    forward_layers_multi_incremental(
        model,
        adapter,
        items,
        &ranges,
        t_total,
        &mut h_buf,
        last_stateful,
    );

    if n_out == 0 {
        return;
    }

    if n_out < t_total {
        let mut dst_t = 0usize;
        for (slot, &(start, _)) in items.iter().zip(ranges.iter()) {
            for local_t in slot.logits_start..slot.tokens.len() {
                let src_t = start + local_t;
                if dst_t != src_t {
                    let (head, tail) = h_buf.split_at_mut(src_t * hc_hidden);
                    head[dst_t * hc_hidden..(dst_t + 1) * hc_hidden]
                        .copy_from_slice(&tail[..hc_hidden]);
                }
                dst_t += 1;
            }
        }
        debug_assert_eq!(dst_t, n_out);
    }

    if let Some(ls) = last_stateful {
        let mut mixed_seq = vec![0.0_f32; n_out * hidden];
        let mut sub_outs = vec![0.0_f32; n_out * hidden];
        for l_idx in ls..model.layers.len() {
            let layer = &model.layers[l_idx];
            let layer_lora = &adapter.layers[l_idx];
            let injs = hc_mix_forward_batch_no_save(
                cfg,
                &layer.mlp_hc,
                &layer_lora.mlp_hc,
                &h_buf[..n_out * hc_hidden],
                n_out,
                true,
                &mut mixed_seq,
            );
            moe_forward_seq_no_save(cfg, &layer.mlp, &layer_lora.moe, &mixed_seq, n_out, &mut sub_outs);
            hc_inject_batch_in_place(&mut h_buf[..n_out * hc_hidden], &sub_outs, &injs, n_out, cfg);
        }
    }

    let mut final_mixed = vec![0.0_f32; n_out * hidden];
    let _ = hc_mix_forward_batch_no_save(
        cfg,
        &model.final_hc,
        &adapter.final_hc,
        &h_buf[..n_out * hc_hidden],
        n_out,
        false,
        &mut final_mixed,
    );
    linear_forward_batch_f32(&model.lm_head, &final_mixed, n_out, out_logits, false);
    lora_forward_add_batch_no_save(&adapter.lm_head, &final_mixed, n_out, out_logits);
}

/// Incremental prefill applying a `DRSKLR02` [`Qwen4BackboneLora`] adapter and writing
/// post-`final_hc` hidden states (`[positions.len(), hidden_size]`) at sorted `positions`
/// while updating `cache` identically to `Qwen4Model::forward_hidden_at_positions_into`.
pub fn forward_hidden_at_positions_with_backbone_lora_into(
    model: &Qwen4Model,
    adapter: &Qwen4BackboneLora,
    cache: &mut DecodeCache,
    tokens: &[u32],
    positions: &[usize],
    out_hidden: &mut [f32],
) {
    assert!(
        !tokens.is_empty(),
        "forward_hidden_at_positions_with_backbone_lora_into requires at least one token"
    );
    assert_eq!(adapter.layers.len(), model.layers.len());
    let cfg = &model.config;
    let hidden = cfg.hidden_size;
    let hc_hidden = cfg.hc_count * hidden;
    assert_eq!(out_hidden.len(), positions.len() * hidden);
    if positions.is_empty() {
        return;
    }
    let max_pos = *positions.last().unwrap();
    assert!(
        max_pos < tokens.len(),
        "score position {max_pos} >= token len {}",
        tokens.len()
    );

    let prefill = &tokens[..=max_pos];
    let mut chunk_start = 0usize;
    let mut pos_idx = 0usize;
    for chunk in prefill.chunks(PREFILL_CHUNK) {
        let t_len = chunk.len();
        let chunk_end = chunk_start + t_len;
        let mut h_buf = embed_sequence(model, chunk);
        let mut slot_items = [SlotForwardItem {
            cache,
            tokens: chunk,
            logits_start: t_len,
        }];
        forward_layers_multi_incremental(
            model,
            adapter,
            &mut slot_items,
            &[(0, t_len)],
            t_len,
            &mut h_buf,
            None,
        );

        let batch_start_idx = pos_idx;
        let mut h_sel = Vec::new();
        while pos_idx < positions.len() && positions[pos_idx] < chunk_end {
            let p = positions[pos_idx];
            assert!(
                p >= chunk_start,
                "positions must be non-decreasing (saw {p} after {chunk_start})"
            );
            let local_t = p - chunk_start;
            h_sel.extend_from_slice(&h_buf[local_t * hc_hidden..(local_t + 1) * hc_hidden]);
            pos_idx += 1;
        }
        let n_sel = pos_idx - batch_start_idx;
        if n_sel > 0 {
            let _ = hc_mix_forward_batch_no_save(
                cfg,
                &model.final_hc,
                &adapter.final_hc,
                &h_sel,
                n_sel,
                false,
                &mut out_hidden[batch_start_idx * hidden..pos_idx * hidden],
            );
        }
        chunk_start = chunk_end;
    }
}

/// Standalone inference forward helper applying a `DRSKLR02` [`Qwen4BackboneLora`] adapter
/// without modifying `model.rs` hot inference loops.
///
/// Uses the exact base weight matvecs (including `W8R16Buf` when enabled) and F16 QSA KV cache
/// so zero-LoRA output matches `Qwen4Model::forward_logits_batch_into`.
pub fn forward_logits_batch_with_backbone_lora(
    model: &Qwen4Model,
    adapter: &Qwen4BackboneLora,
    token_ids: &[u32],
    out_logits_batch: &mut [f32],
) {
    assert!(!token_ids.is_empty(), "token_ids must be non-empty");
    let mut cache = model.new_cache();
    let mut items = [SlotForwardItem {
        cache: &mut cache,
        tokens: token_ids,
        logits_start: 0,
    }];
    forward_multi_slot_with_backbone_lora_into(model, adapter, &mut items, out_logits_batch);
}

fn forward_layer_no_ckpt(
    model: &Qwen4Model,
    layer_idx: usize,
    layer_lora: &LayerLora,
    tokens: &[u32],
    h_buf: &mut [f32],
    smooth_w8: bool,
) {
    let cfg = &model.config;
    let layer = &model.layers[layer_idx];
    let t_len = tokens.len();

    if let (Some(ple), Some(ple_lora)) = (&layer.ple, &layer_lora.ple) {
        let _ = ple_forward_seq(cfg, ple, ple_lora, tokens, h_buf);
    }

    if let (Some(attn_hc), Some(attn_hc_lora)) = (&layer.attn_hc, &layer_lora.attn_hc) {
        let (mixed_seq, hc_s) =
            hc_mix_forward_batch(cfg, attn_hc, attn_hc_lora, h_buf, t_len, true, smooth_w8);
        let sub_outs = match (&layer.attn, &layer_lora.attn) {
            (LayerAttn::Linear(gdn), LayerAttnLora::Linear(gdn_lora)) => {
                gdn_forward_seq(cfg, gdn, gdn_lora, &mixed_seq, t_len, smooth_w8).0
            }
            (LayerAttn::Full(qsa), LayerAttnLora::Full(qsa_lora)) => {
                qsa_forward_seq(cfg, &model.rope_inv_freq, qsa, qsa_lora, &mixed_seq, t_len, smooth_w8).0
            }
            _ => unreachable!("layer attention mismatch between model and adapter"),
        };
        hc_inject_batch_in_place(h_buf, &sub_outs, &hc_s.inj, t_len, cfg);
    }

    let (mixed_seq, hc_s) =
        hc_mix_forward_batch(cfg, &layer.mlp_hc, &layer_lora.mlp_hc, h_buf, t_len, true, smooth_w8);
    let (sub_outs, _) = moe_forward_seq(cfg, &layer.mlp, &layer_lora.moe, &mixed_seq, t_len, smooth_w8);
    hc_inject_batch_in_place(h_buf, &sub_outs, &hc_s.inj, t_len, cfg);
}

/// Run layer-boundary activation-checkpointed forward + exact reverse-mode backward for one
/// sequence, accumulating OPD gradients scaled by `grad_scale` into `adapter` over `targets` only.
///
/// Returns the unscaled **sum** of per-target losses.
pub fn opd_accumulate_backbone_lora(
    model: &Qwen4Model,
    adapter: &mut Qwen4BackboneLora,
    token_ids: &[u32],
    targets: &[OpdTarget],
    mode: OpdLossMode,
    grad_scale: f32,
) -> f32 {
    if targets.is_empty() {
        return 0.0;
    }
    assert!(!token_ids.is_empty(), "token_ids must be non-empty");
    let cfg = &model.config;
    let hidden = cfg.hidden_size;
    let hc_hidden = cfg.hc_count * hidden;
    let vocab = cfg.lm_head_vocab_size;
    let t_len = token_ids.len();
    assert_eq!(adapter.layers.len(), model.layers.len());

    // Map each position to its OPD target; reject duplicate positions loudly.
    let mut seen = HashSet::with_capacity(targets.len());
    let mut target_at: Vec<Option<&OpdTarget>> = vec![None; t_len];
    for tgt in targets {
        assert!(
            tgt.position < t_len,
            "target position {} >= seq_len {t_len}",
            tgt.position
        );
        assert!(seen.insert(tgt.position), "duplicate target position {}", tgt.position);
        target_at[tgt.position] = Some(tgt);
    }

    // Checkpointed forward: keep only layer-boundary hyper-hidden inputs.
    let mut layer_h_in: Vec<Vec<f32>> = Vec::with_capacity(model.layers.len());
    let mut h_cur = embed_sequence(model, token_ids);
    for (l_idx, layer_lora) in adapter.layers.iter().enumerate() {
        layer_h_in.push(h_cur.clone());
        forward_layer_no_ckpt(model, l_idx, layer_lora, token_ids, &mut h_cur, true);
    }

    // Batched head forward + backward over masked OPD target positions only.
    let mut d_h = vec![0.0_f32; t_len * hc_hidden];
    let mut tgt_positions = Vec::with_capacity(targets.len());
    let mut tgt_refs = Vec::with_capacity(targets.len());
    for (t, tgt_opt) in target_at.iter().enumerate() {
        if let Some(tgt) = tgt_opt {
            tgt_positions.push(t);
            tgt_refs.push(*tgt);
        }
    }
    let n_tgt = tgt_positions.len();
    let mut h_tgt = vec![0.0_f32; n_tgt * hc_hidden];
    for (i, &t) in tgt_positions.iter().enumerate() {
        h_tgt[i * hc_hidden..(i + 1) * hc_hidden]
            .copy_from_slice(&h_cur[t * hc_hidden..(t + 1) * hc_hidden]);
    }
    let (mixed_tgt, saved_final_hc) =
        hc_mix_forward_batch(cfg, &model.final_hc, &adapter.final_hc, &h_tgt, n_tgt, false, true);

    let mut logits_tgt = vec![0.0_f32; n_tgt * vocab];
    linear_forward_batch_f32(&model.lm_head, &mixed_tgt, n_tgt, &mut logits_tgt, true);
    let lm_lora_h = lora_forward_add_batch(&adapter.lm_head, &mixed_tgt, n_tgt, &mut logits_tgt);

    let mut d_logits_tgt = vec![0.0_f32; n_tgt * vocab];
    let mut total_loss = 0.0_f32;
    for (i, tgt) in tgt_refs.iter().enumerate() {
        let logits_row = &logits_tgt[i * vocab..(i + 1) * vocab];
        let d_logits_row = &mut d_logits_tgt[i * vocab..(i + 1) * vocab];
        total_loss += match mode {
            OpdLossMode::ScalarReverseKl => opd_scalar_rkl_step_into(
                logits_row,
                tgt.target_token,
                tgt.target_logprob,
                grad_scale,
                d_logits_row,
            ),
            OpdLossMode::TopKHybridKl {
                fkl_weight,
                temperature,
            } => opd_topk_hybrid_kl_step_into(
                logits_row,
                &tgt.top_k_ids,
                &tgt.top_k_logits,
                tgt.log_z,
                fkl_weight,
                temperature,
                grad_scale,
                d_logits_row,
            ),
        };
    }

    let mut d_mixed_tgt = vec![0.0_f32; n_tgt * hidden];
    lora_backward_batch_add(
        &mut adapter.lm_head,
        &mixed_tgt,
        &lm_lora_h,
        &d_logits_tgt,
        n_tgt,
        &mut d_mixed_tgt,
    );
    linear_transpose_batch_add(&model.lm_head, &d_logits_tgt, n_tgt, &mut d_mixed_tgt);

    let mut d_h_tgt = vec![0.0_f32; n_tgt * hc_hidden];
    hc_mix_backward_batch_add(
        cfg,
        &model.final_hc,
        &mut adapter.final_hc,
        &h_tgt,
        &saved_final_hc,
        &d_mixed_tgt,
        None,
        n_tgt,
        &mut d_h_tgt,
    );
    for (i, &t) in tgt_positions.iter().enumerate() {
        d_h[t * hc_hidden..(t + 1) * hc_hidden]
            .copy_from_slice(&d_h_tgt[i * hc_hidden..(i + 1) * hc_hidden]);
    }

    // Reverse-mode layer-by-layer recompute + batched parallel backward.
    for l_idx in (0..model.layers.len()).rev() {
        let layer = &model.layers[l_idx];
        let layer_lora = &mut adapter.layers[l_idx];

        let mut h_after_ple = layer_h_in[l_idx].clone();
        let ple_saved = if let (Some(ple), Some(ple_lora)) = (&layer.ple, &layer_lora.ple) {
            Some(ple_forward_seq(cfg, ple, ple_lora, token_ids, &mut h_after_ple))
        } else {
            None
        };

        let mut h_after_attn = h_after_ple.clone();
        let attn_saved = if let (Some(attn_hc), Some(attn_hc_lora)) =
            (&layer.attn_hc, &layer_lora.attn_hc)
        {
            let (mixed_seq, hc_saved) =
                hc_mix_forward_batch(cfg, attn_hc, attn_hc_lora, &h_after_ple, t_len, true, true);
            let (sub_outs, inner_saved) = match (&layer.attn, &layer_lora.attn) {
                (LayerAttn::Linear(gdn), LayerAttnLora::Linear(gdn_lora)) => {
                    let (o, s) = gdn_forward_seq(cfg, gdn, gdn_lora, &mixed_seq, t_len, true);
                    (o, AttnSeqSaved::Linear(s))
                }
                (LayerAttn::Full(qsa), LayerAttnLora::Full(qsa_lora)) => {
                    let (o, s) = qsa_forward_seq(
                        cfg,
                        &model.rope_inv_freq,
                        qsa,
                        qsa_lora,
                        &mixed_seq,
                        t_len,
                        true,
                    );
                    (o, AttnSeqSaved::Full(s))
                }
                _ => unreachable!("layer attention mismatch between model and adapter"),
            };
            hc_inject_batch_in_place(&mut h_after_attn, &sub_outs, &hc_saved.inj, t_len, cfg);
            Some((hc_saved, sub_outs, inner_saved))
        } else {
            None
        };

        // Recompute batched MLP HC + grouped MoE and backprop into `d_h_after_attn`.
        let mut d_h_after_attn = d_h.clone();
        let (mlp_mixed, mlp_hc_saved) = hc_mix_forward_batch(
            cfg,
            &layer.mlp_hc,
            &layer_lora.mlp_hc,
            &h_after_attn,
            t_len,
            true,
            true,
        );
        let (moe_sub_outs, moe_saved) =
            moe_forward_seq(cfg, &layer.mlp, &layer_lora.moe, &mlp_mixed, t_len, true);
        let (d_moe_sub, d_mlp_inj) =
            hc_inject_backward_batch(&moe_sub_outs, &mlp_hc_saved.inj, &d_h, t_len, cfg);
        let mut d_mlp_mixed = vec![0.0_f32; t_len * hidden];
        moe_backward_seq_add(
            cfg,
            &layer.mlp,
            &mut layer_lora.moe,
            &mlp_mixed,
            &moe_saved,
            &d_moe_sub,
            t_len,
            &mut d_mlp_mixed,
        );
        hc_mix_backward_batch_add(
            cfg,
            &layer.mlp_hc,
            &mut layer_lora.mlp_hc,
            &h_after_attn,
            &mlp_hc_saved,
            &d_mlp_mixed,
            Some(&d_mlp_inj),
            t_len,
            &mut d_h_after_attn,
        );

        // Backprop attention HC + GDN/QSA.
        let mut d_h_after_ple = d_h_after_attn.clone();
        if let (Some(attn_hc), Some(attn_hc_lora), Some((hc_saved, sub_outs, inner_saved))) =
            (&layer.attn_hc, &mut layer_lora.attn_hc, attn_saved)
        {
            let (d_sub_all, d_injs) =
                hc_inject_backward_batch(&sub_outs, &hc_saved.inj, &d_h_after_attn, t_len, cfg);
            let mut d_mixed_all = vec![0.0_f32; t_len * hidden];
            match (&layer.attn, &mut layer_lora.attn, inner_saved) {
                (
                    LayerAttn::Linear(gdn),
                    LayerAttnLora::Linear(gdn_lora),
                    AttnSeqSaved::Linear(s),
                ) => {
                    gdn_backward_seq(cfg, gdn, gdn_lora, &s, &d_sub_all, &mut d_mixed_all);
                }
                (
                    LayerAttn::Full(qsa),
                    LayerAttnLora::Full(qsa_lora),
                    AttnSeqSaved::Full(s),
                ) => {
                    qsa_backward_seq(cfg, qsa, qsa_lora, &s, &d_sub_all, &mut d_mixed_all);
                }
                _ => unreachable!("layer attention mismatch between model and adapter"),
            }
            hc_mix_backward_batch_add(
                cfg,
                attn_hc,
                attn_hc_lora,
                &h_after_ple,
                &hc_saved,
                &d_mixed_all,
                Some(&d_injs),
                t_len,
                &mut d_h_after_ple,
            );
        }

        // Backprop PLE.
        if let (Some(ple), Some(ple_lora), Some(ple_s)) =
            (&layer.ple, &mut layer_lora.ple, ple_saved)
        {
            ple_backward_seq(cfg, ple, ple_lora, &ple_s, &mut d_h_after_ple);
        }

        d_h = d_h_after_ple;
    }

    total_loss
}

enum AttnSeqSaved {
    Linear(GdnSeqSaved),
    Full(QsaSeqSaved),
}
