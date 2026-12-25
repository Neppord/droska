//! Full-backbone LoRA adapter (`DRSKLR02`), transposed quantized weight matmuls,
//! layer-boundary activation-checkpointed Qwen4 reverse-mode autograd, and MuonAll+AdamW OPD optimizer.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::config::{GateActivation, Qwen4Config};
use crate::error::InferError;
use crate::model::{
    GatedDeltaNetWeights, HyperConnectionWeights, LayerAttn, MoeWeights, PleWeights,
    Qwen4Model, QsaWeights,
};
use crate::opd::{OpdLossMode, OpdTarget, opd_scalar_rkl_step_into, opd_topk_hybrid_kl_step_into};
use crate::ops::{
    apply_partial_rope_in_place, axpy_bf16_f32, axpy_f16_f32, axpy_f32, compute_rope_cos_sin,
    decode_bf16_slice, dot_bf16_f32, dot_f16_f32, f32_to_f16, l2norm_in_place, matvec_bf16,
    rmsnorm_gated_in_place, rmsnorm_one_centered, sigmoid, silu, softmax_in_place, softplus,
    swiglu_slice,
};
use crate::quant::{
    ExpertWeight, LinearWeight, decode_row_fwht_reg_d4_g32, decode_row_fwht_w4_g64,
    decode_row_w8_g64, fwht_f32, fwht_f32_in_place, fwht_reg_d4_row_bytes, fwht_w4_row_bytes,
    matvec_w8_g64, matvec_w8_g64_seq, w8_row_bytes,
};
use crate::safetensors::Bf16Tensor;
use crate::train::{AdamWState, LoraLinear, MuonAllState, clip_grad_norm};

const BACKBONE_LORA_MAGIC: &[u8; 8] = b"DRSKLR02";
const BACKBONE_LORA_VERSION: u32 = 2;
const BACKBONE_LORA_MIN_HEADER: u64 = 8 + 4 + 8 * 4;
const SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;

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

        let mc = &model.config;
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

        let mut layers = Vec::with_capacity(model.layers.len());
        for (l, layer) in model.layers.iter().enumerate() {
            let ple = match &layer.ple {
                Some(_) => Some(PleLora {
                    key_proj: take_lora(&mut loaded, &format!("layers.{l}.ple.key_proj"), mc.ple_embed_dim, hc_hidden)?,
                    value_proj: take_lora(&mut loaded, &format!("layers.{l}.ple.value_proj"), mc.ple_embed_dim, hidden)?,
                }),
                None => None,
            };
            let attn_hc = match &layer.attn_hc {
                Some(_) => Some(HcLora {
                    down: take_lora(&mut loaded, &format!("layers.{l}.attn_hc.down"), hc_hidden, hc_lowrank)?,
                    up: take_lora(&mut loaded, &format!("layers.{l}.attn_hc.up"), hc_lowrank, hc_hidden)?,
                }),
                None => None,
            };
            let attn = match &layer.attn {
                LayerAttn::Linear(_) => LayerAttnLora::Linear(GdnLora {
                    in_proj_qkv: take_lora(&mut loaded, &format!("layers.{l}.gdn.in_proj_qkv"), hidden, conv_dim)?,
                    in_proj_z: take_lora(&mut loaded, &format!("layers.{l}.gdn.in_proj_z"), hidden, val_dim)?,
                    out_proj: take_lora(&mut loaded, &format!("layers.{l}.gdn.out_proj"), val_dim, hidden)?,
                }),
                LayerAttn::Full(_) => LayerAttnLora::Full(QsaLora {
                    q_proj: take_lora(&mut loaded, &format!("layers.{l}.qsa.q_proj"), hidden, q_out)?,
                    k_proj: take_lora(&mut loaded, &format!("layers.{l}.qsa.k_proj"), hidden, kv_out)?,
                    v_proj: take_lora(&mut loaded, &format!("layers.{l}.qsa.v_proj"), hidden, kv_out)?,
                    o_proj: take_lora(&mut loaded, &format!("layers.{l}.qsa.o_proj"), o_in, hidden)?,
                }),
                LayerAttn::None => LayerAttnLora::None,
            };
            let mlp_hc = HcLora {
                down: take_lora(&mut loaded, &format!("layers.{l}.mlp_hc.down"), hc_hidden, hc_lowrank)?,
                up: take_lora(&mut loaded, &format!("layers.{l}.mlp_hc.up"), hc_lowrank, hc_hidden)?,
            };
            let n_exp = layer.mlp.num_experts;
            let gu_prefix = format!("layers.{l}.moe.experts_gate_up.");
            let experts_gate_up = if loaded.keys().any(|k| k.starts_with(&gu_prefix)) {
                let mut vec = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    vec.push(take_lora(&mut loaded, &format!("{gu_prefix}{e}"), hidden, 2 * i_moe)?);
                }
                Some(vec)
            } else {
                None
            };
            let dn_prefix = format!("layers.{l}.moe.experts_down.");
            let experts_down = if loaded.keys().any(|k| k.starts_with(&dn_prefix)) {
                let mut vec = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    vec.push(take_lora(&mut loaded, &format!("{dn_prefix}{e}"), i_moe, hidden)?);
                }
                Some(vec)
            } else {
                None
            };
            let moe = MoeLora {
                gate: take_lora(&mut loaded, &format!("layers.{l}.moe.gate"), hidden, n_exp)?,
                shared_gate: take_lora(&mut loaded, &format!("layers.{l}.moe.shared_gate"), hidden, i_sh)?,
                shared_up: take_lora(&mut loaded, &format!("layers.{l}.moe.shared_up"), hidden, i_sh)?,
                shared_down: take_lora(&mut loaded, &format!("layers.{l}.moe.shared_down"), i_sh, hidden)?,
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
    match w {
        ExpertWeight::Bf16(t) => {
            let rows = t.shape[1];
            let cols = t.shape[2];
            assert_eq!(d_out.len(), rows);
            assert_eq!(d_x.len(), cols);
            let e_bytes = t.slice_bytes(expert * rows * cols, rows * cols);
            let row_bytes = cols * 2;
            for (r, &coeff) in d_out.iter().enumerate() {
                if coeff != 0.0 {
                    axpy_bf16_f32(d_x, coeff, &e_bytes[r * row_bytes..(r + 1) * row_bytes]);
                }
            }
        }
        ExpertWeight::W8G64 {
            data,
            num_experts,
            rows,
            cols,
            ..
        } => {
            assert!(expert < *num_experts);
            assert_eq!(d_out.len(), *rows);
            assert_eq!(d_x.len(), *cols);
            let rb = w8_row_bytes(*cols);
            let e_bytes = data.slice_bytes(expert * rows * rb, rows * rb);
            let mut row_buf = vec![0.0_f32; *cols];
            for (r, &coeff) in d_out.iter().enumerate() {
                if coeff != 0.0 {
                    decode_row_w8_g64(&e_bytes[r * rb..(r + 1) * rb], *cols, &mut row_buf);
                    axpy_f32(d_x, coeff, &row_buf);
                }
            }
        }
        ExpertWeight::FwhtW4G64 {
            data,
            num_experts,
            rows,
            cols,
        } => {
            assert!(expert < *num_experts);
            assert_eq!(d_out.len(), *rows);
            assert_eq!(d_x.len(), *cols);
            let rb = fwht_w4_row_bytes(*cols);
            let e_bytes = data.slice_bytes(expert * rows * rb, rows * rb);
            let mut row_buf = vec![0.0_f32; *cols];
            let mut acc = vec![0.0_f32; *cols];
            for (r, &coeff) in d_out.iter().enumerate() {
                if coeff != 0.0 {
                    decode_row_fwht_w4_g64(&e_bytes[r * rb..(r + 1) * rb], *cols, &mut row_buf);
                    axpy_f32(&mut acc, coeff, &row_buf);
                }
            }
            fwht_f32_in_place(&mut acc);
            axpy_f32(d_x, 1.0, &acc);
        }
        ExpertWeight::FwhtRegD4G32 {
            data,
            num_experts,
            rows,
            cols,
            codebook,
        } => {
            assert!(expert < *num_experts);
            assert_eq!(d_out.len(), *rows);
            assert_eq!(d_x.len(), *cols);
            let rb = fwht_reg_d4_row_bytes(*cols);
            let e_bytes = data.slice_bytes(expert * rows * rb, rows * rb);
            let mut row_buf = vec![0.0_f32; *cols];
            let mut acc = vec![0.0_f32; *cols];
            for (r, &coeff) in d_out.iter().enumerate() {
                if coeff != 0.0 {
                    decode_row_fwht_reg_d4_g32(
                        &e_bytes[r * rb..(r + 1) * rb],
                        *cols,
                        codebook,
                        &mut row_buf,
                    );
                    axpy_f32(&mut acc, coeff, &row_buf);
                }
            }
            fwht_f32_in_place(&mut acc);
            axpy_f32(d_x, 1.0, &acc);
        }
    }
}

#[inline]
fn bf16_transpose_add(w: &Bf16Tensor, d_out: &[f32], d_x: &mut [f32]) {
    let rows = w.shape[0];
    let cols = w.shape[1];
    assert_eq!(d_out.len(), rows);
    assert_eq!(d_x.len(), cols);
    for (r, &coeff) in d_out.iter().enumerate() {
        if coeff != 0.0 {
            axpy_bf16_f32(d_x, coeff, w.row_bytes(r, cols));
        }
    }
}

#[inline]
fn linear_forward_maybe_smooth(w: &LinearWeight, x: &[f32], out: &mut [f32], smooth_w8: bool) {
    if smooth_w8
        && let LinearWeight::W8G64 {
            data, rows, cols, ..
        } = w
    {
        matvec_w8_g64(data.bytes(), *rows, *cols, x, out);
        return;
    }
    if w.is_fwht() {
        let mut x_rot = vec![0.0_f32; x.len()];
        fwht_f32(x, &mut x_rot);
        w.matvec(&x_rot, out);
    } else {
        w.matvec(x, out);
    }
}

#[inline]
fn expert_forward_maybe_smooth(
    w: &ExpertWeight,
    expert: usize,
    x: &[f32],
    out: &mut [f32],
    smooth_w8: bool,
) {
    if smooth_w8
        && let ExpertWeight::W8G64 {
            data,
            num_experts,
            rows,
            cols,
            ..
        } = w
    {
        assert!(expert < *num_experts);
        let rb = w8_row_bytes(*cols);
        let slice = data.slice_bytes(expert * rows * rb, rows * rb);
        matvec_w8_g64_seq(slice, *rows, *cols, x, out);
        return;
    }
    if w.is_fwht() {
        let mut x_rot = vec![0.0_f32; x.len()];
        fwht_f32(x, &mut x_rot);
        w.matvec_expert_seq(expert, &x_rot, out);
    } else {
        w.matvec_expert_seq(expert, x, out);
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

struct HcSaved {
    norm: Vec<f32>,
    down_pre: Vec<f32>,
    down_act: Vec<f32>,
    down_lora_h: Vec<f32>,
    up_lora_h: Vec<f32>,
    up: Vec<f32>,
    inj: Vec<f32>,
}

fn hc_mix_forward(
    cfg: &Qwen4Config,
    hc: &HyperConnectionWeights,
    lora: &HcLora,
    h_in: &[f32],
    compute_inject: bool,
    smooth_w8: bool,
) -> (Vec<f32>, HcSaved) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let hc_hidden = hc_count * hidden;
    let inv_hc = (hc_count as f32).recip();

    let mut norm = vec![0.0_f32; hc_hidden];
    rmsnorm_one_centered(h_in, &hc.hc_norm, Some(hidden), cfg.rms_norm_eps, &mut norm);

    let mut down_pre = vec![0.0_f32; cfg.hc_lowrank];
    linear_forward_maybe_smooth(&hc.down, &norm, &mut down_pre, smooth_w8);
    let down_lora_h = lora.down.forward_add(&norm, &mut down_pre);
    for v in &mut down_pre {
        *v *= inv_hc;
    }

    let down_act: Vec<f32> = down_pre.iter().map(|&v| silu(v)).collect();

    let mut up = vec![0.0_f32; hc_hidden];
    linear_forward_maybe_smooth(&hc.up, &down_act, &mut up, smooth_w8);
    let up_lora_h = lora.up.forward_add(&down_act, &mut up);
    for v in &mut up {
        *v = sigmoid(*v);
    }

    let mut mixed = vec![0.0_f32; hidden];
    for c in 0..hc_count {
        let off = c * hidden;
        for d in 0..hidden {
            mixed[d] += up[off + d] * norm[off + d];
        }
    }
    for v in &mut mixed {
        *v *= inv_hc;
    }

    let inj = if compute_inject && let Some(inj_w) = &hc.inject {
        let mut buf = vec![0.0_f32; hc_count];
        matvec_bf16(inj_w, &norm, &mut buf);
        for v in &mut buf {
            *v = 2.0 * sigmoid(*v * inv_hc);
        }
        buf
    } else {
        Vec::new()
    };

    (
        mixed,
        HcSaved {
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

#[allow(clippy::too_many_arguments)]
fn hc_mix_backward_add(
    cfg: &Qwen4Config,
    hc: &HyperConnectionWeights,
    lora: &mut HcLora,
    h_in: &[f32],
    saved: &HcSaved,
    d_mixed: &[f32],
    d_inj: Option<&[f32]>,
    d_h_in: &mut [f32],
) {
    let hc_count = cfg.hc_count;
    let hidden = cfg.hidden_size;
    let hc_hidden = hc_count * hidden;
    let inv_hc = (hc_count as f32).recip();

    let mut d_norm = vec![0.0_f32; hc_hidden];
    if let (Some(inj_w), Some(d_inj)) = (&hc.inject, d_inj) {
        let mut d_inj_pre = vec![0.0_f32; hc_count];
        for c in 0..hc_count {
            let s = saved.inj[c] * 0.5;
            d_inj_pre[c] = d_inj[c] * 2.0 * s * (1.0 - s) * inv_hc;
        }
        bf16_transpose_add(inj_w, &d_inj_pre, &mut d_norm);
    }

    let mut d_up = vec![0.0_f32; hc_hidden];
    for c in 0..hc_count {
        let off = c * hidden;
        for d in 0..hidden {
            let dm = d_mixed[d] * inv_hc;
            d_up[off + d] = dm * saved.norm[off + d];
            d_norm[off + d] += dm * saved.up[off + d];
        }
    }

    let mut d_up_pre = vec![0.0_f32; hc_hidden];
    for i in 0..hc_hidden {
        let u = saved.up[i];
        d_up_pre[i] = d_up[i] * u * (1.0 - u);
    }

    let mut d_down_act = lora.up.backward(&saved.down_act, &saved.up_lora_h, &d_up_pre);
    linear_transpose_add(&hc.up, &d_up_pre, &mut d_down_act);

    let mut d_down_pre = vec![0.0_f32; cfg.hc_lowrank];
    for i in 0..cfg.hc_lowrank {
        d_down_pre[i] = d_down_act[i] * silu_deriv(saved.down_pre[i]) * inv_hc;
    }

    let d_norm_lora = lora.down.backward(&saved.norm, &saved.down_lora_h, &d_down_pre);
    axpy_f32(&mut d_norm, 1.0, &d_norm_lora);
    linear_transpose_add(&hc.down, &d_down_pre, &mut d_norm);

    rmsnorm_one_centered_backward_add(
        h_in,
        &hc.hc_norm,
        Some(hidden),
        cfg.rms_norm_eps,
        &d_norm,
        d_h_in,
    );
}

fn hc_inject_forward(h_in: &[f32], sub_out: &[f32], inj: &[f32], cfg: &Qwen4Config, out: &mut [f32]) {
    let hidden = cfg.hidden_size;
    for (c, &w) in inj.iter().enumerate().take(cfg.hc_count) {
        let off = c * hidden;
        for d in 0..hidden {
            out[off + d] = h_in[off + d] + w * sub_out[d];
        }
    }
}

fn hc_inject_backward(
    sub_out: &[f32],
    inj: &[f32],
    d_h_out: &[f32],
    cfg: &Qwen4Config,
) -> (Vec<f32>, Vec<f32>) {
    let hidden = cfg.hidden_size;
    let mut d_sub = vec![0.0_f32; hidden];
    let mut d_inj = vec![0.0_f32; cfg.hc_count];
    for (c, &w) in inj.iter().enumerate().take(cfg.hc_count) {
        let off = c * hidden;
        let mut s = 0.0_f32;
        for d in 0..hidden {
            let g = d_h_out[off + d];
            d_sub[d] += w * g;
            s += sub_out[d] * g;
        }
        d_inj[c] = s;
    }
    (d_sub, d_inj)
}

fn ple_lookup_emb(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    hist: &mut [u32],
    hist_len: &mut usize,
    token_id: u32,
) -> Vec<f32> {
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

    let mut emb = vec![0.0_f32; cfg.ple_embed_dim];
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
            decode_bf16_slice(row_bytes, &mut emb[h_idx * ple.head_dim..(h_idx + 1) * ple.head_dim]);
        }
    }
    emb
}

struct PleStepSaved {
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
) -> Vec<PleStepSaved> {
    let t_len = tokens.len();
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let inv_sqrt_hidden = (hidden as f32).sqrt().recip();
    let k_size = cfg.ple_conv_kernel_size;
    let dilation = cfg.ngram_size;

    let mut hist = vec![cfg.eos_token_id; cfg.ngram_size - 1];
    let mut hist_len = 0usize;
    let mut conv_ins = vec![0.0_f32; t_len * hc_hidden];
    let mut saved = Vec::with_capacity(t_len);

    for (t, &tok) in tokens.iter().enumerate() {
        let h_in = h_buf[t * hc_hidden..(t + 1) * hc_hidden].to_vec();
        let emb = ple_lookup_emb(cfg, ple, &mut hist, &mut hist_len, tok);

        let mut key_raw = vec![0.0_f32; hc_hidden];
        matvec_bf16(&ple.key_proj, &emb, &mut key_raw);
        let key_lora_h = lora.key_proj.forward_add(&emb, &mut key_raw);

        let mut key_norm = vec![0.0_f32; hc_hidden];
        rmsnorm_one_centered(&key_raw, &ple.norm_key, Some(hidden), cfg.rms_norm_eps, &mut key_norm);

        let mut val = vec![0.0_f32; hidden];
        matvec_bf16(&ple.value_proj, &emb, &mut val);
        let val_lora_h = lora.value_proj.forward_add(&emb, &mut val);

        let mut query_norm = vec![0.0_f32; hc_hidden];
        rmsnorm_one_centered(&h_in, &ple.norm_query, Some(hidden), cfg.rms_norm_eps, &mut query_norm);

        let mut raw_gates = vec![0.0_f32; hc_count];
        let mut shaped_gates = vec![0.0_f32; hc_count];
        let mut gated = vec![0.0_f32; hc_hidden];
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
            raw_gates[c] = rg;
            shaped_gates[c] = sg;
            for d in 0..hidden {
                gated[off + d] = sg * val[d];
            }
        }

        let conv_in_t = &mut conv_ins[t * hc_hidden..(t + 1) * hc_hidden];
        rmsnorm_one_centered(&gated, &ple.norm_conv, Some(hidden), cfg.rms_norm_eps, conv_in_t);

        let mut conv_acc = vec![0.0_f32; hc_hidden];
        let h_out = &mut h_buf[t * hc_hidden..(t + 1) * hc_hidden];
        for ch in 0..hc_hidden {
            let w = &ple.conv1d[ch * k_size..(ch + 1) * k_size];
            let mut acc = 0.0_f32;
            for (j, &wj) in w.iter().enumerate() {
                let lag = (k_size - 1 - j) * dilation;
                if t >= lag {
                    acc += wj * conv_ins[(t - lag) * hc_hidden + ch];
                }
            }
            conv_acc[ch] = acc;
            h_out[ch] = h_in[ch] + gated[ch] + silu(acc);
        }

        saved.push(PleStepSaved {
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
        });
    }
    saved
}

fn ple_backward_seq(
    cfg: &Qwen4Config,
    ple: &PleWeights,
    lora: &mut PleLora,
    saved: &[PleStepSaved],
    d_h: &mut [f32],
) {
    let t_len = saved.len();
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = hc_count * hidden;
    let inv_sqrt_hidden = (hidden as f32).sqrt().recip();
    let k_size = cfg.ple_conv_kernel_size;
    let dilation = cfg.ngram_size;

    let mut d_conv_in = vec![0.0_f32; t_len * hc_hidden];

    for t in (0..t_len).rev() {
        let st = &saved[t];
        let d_h_out = d_h[t * hc_hidden..(t + 1) * hc_hidden].to_vec();
        let mut d_h_in = d_h_out.clone();
        let mut d_gated = d_h_out.clone();

        for ch in 0..hc_hidden {
            let d_acc = d_h_out[ch] * silu_deriv(st.conv_acc[ch]);
            let w = &ple.conv1d[ch * k_size..(ch + 1) * k_size];
            for (j, &wj) in w.iter().enumerate() {
                let lag = (k_size - 1 - j) * dilation;
                if t >= lag {
                    d_conv_in[(t - lag) * hc_hidden + ch] += wj * d_acc;
                }
            }
        }

        rmsnorm_one_centered_backward_add(
            &st.gated,
            &ple.norm_conv,
            Some(hidden),
            cfg.rms_norm_eps,
            &d_conv_in[t * hc_hidden..(t + 1) * hc_hidden],
            &mut d_gated,
        );

        let mut d_val = vec![0.0_f32; hidden];
        let mut d_key_norm = vec![0.0_f32; hc_hidden];
        let mut d_query_norm = vec![0.0_f32; hc_hidden];
        for c in 0..hc_count {
            let off = c * hidden;
            let sg = st.shaped_gates[c];
            let mut d_sg = 0.0_f32;
            for d in 0..hidden {
                let dg = d_gated[off + d];
                d_val[d] += sg * dg;
                d_sg += st.val[d] * dg;
            }
            let rg = st.raw_gates[c];
            let d_arg_d_raw = if rg.abs() > 1e-6 {
                0.5 / rg.abs().sqrt()
            } else {
                0.0
            };
            let d_rg = d_sg * sg * (1.0 - sg) * d_arg_d_raw * inv_sqrt_hidden;
            for d in 0..hidden {
                d_key_norm[off + d] = d_rg * st.query_norm[off + d];
                d_query_norm[off + d] = d_rg * st.key_norm[off + d];
            }
        }

        rmsnorm_one_centered_backward_add(
            &st.h_in,
            &ple.norm_query,
            Some(hidden),
            cfg.rms_norm_eps,
            &d_query_norm,
            &mut d_h_in,
        );

        let mut d_key_raw = vec![0.0_f32; hc_hidden];
        rmsnorm_one_centered_backward_add(
            &st.key_raw,
            &ple.norm_key,
            Some(hidden),
            cfg.rms_norm_eps,
            &d_key_norm,
            &mut d_key_raw,
        );

        let _ = lora.key_proj.backward(&st.emb, &st.key_lora_h, &d_key_raw);
        let _ = lora.value_proj.backward(&st.emb, &st.val_lora_h, &d_val);
        d_h[t * hc_hidden..(t + 1) * hc_hidden].copy_from_slice(&d_h_in);
    }
}

struct GdnStepSaved {
    x: Vec<f32>,
    qkv_lora_h: Vec<f32>,
    z: Vec<f32>,
    z_lora_h: Vec<f32>,
    conv_pre: Vec<f32>,
    q_pre: Vec<f32>,
    k_pre: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    a: Vec<f32>,
    betas: Vec<f32>,
    decays: Vec<f32>,
    s_prev: Vec<f32>,
    kv_mem: Vec<f32>,
    delta: Vec<f32>,
    o_raw: Vec<f32>,
    heads_out: Vec<f32>,
    out_lora_h: Vec<f32>,
}

fn gdn_forward_seq(
    cfg: &Qwen4Config,
    gdn: &GatedDeltaNetWeights,
    lora: &GdnLora,
    x_seq: &[f32],
    t_len: usize,
    smooth_w8: bool,
) -> (Vec<f32>, Vec<GdnStepSaved>) {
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
    let mut rec_state = vec![0.0_f32; n_vh * head_stride];
    let mut sub_outs = vec![0.0_f32; t_len * h];
    let mut saved = Vec::with_capacity(t_len);

    for t in 0..t_len {
        let x = x_seq[t * h..(t + 1) * h].to_vec();
        let qkv_raw = &mut qkv_raws[t * conv_dim..(t + 1) * conv_dim];
        linear_forward_maybe_smooth(&gdn.in_proj_qkv, &x, qkv_raw, smooth_w8);
        let qkv_lora_h = lora.in_proj_qkv.forward_add(&x, qkv_raw);

        let mut z = vec![0.0_f32; val_dim];
        linear_forward_maybe_smooth(&gdn.in_proj_z, &x, &mut z, smooth_w8);
        let z_lora_h = lora.in_proj_z.forward_add(&x, &mut z);

        let mut b = vec![0.0_f32; n_vh];
        linear_forward_maybe_smooth(&gdn.in_proj_b, &x, &mut b, smooth_w8);

        let mut a = vec![0.0_f32; n_vh];
        linear_forward_maybe_smooth(&gdn.in_proj_a, &x, &mut a, smooth_w8);

        let mut conv_pre = vec![0.0_f32; conv_dim];
        let mut conv_act = vec![0.0_f32; conv_dim];
        for ch in 0..conv_dim {
            let w = &gdn.conv1d[ch * k_size..(ch + 1) * k_size];
            let mut acc = 0.0_f32;
            for (j, &wj) in w.iter().enumerate() {
                let lag = k_size - 1 - j;
                if t >= lag {
                    acc += wj * qkv_raws[(t - lag) * conv_dim + ch];
                }
            }
            conv_pre[ch] = acc;
            conv_act[ch] = silu(acc);
        }

        let q_pre = conv_act[..key_dim].to_vec();
        let k_pre = conv_act[key_dim..key_dim * 2].to_vec();
        let v = conv_act[key_dim * 2..conv_dim].to_vec();

        let mut q = q_pre.clone();
        let mut k = k_pre.clone();
        for kh in 0..n_kh {
            let qh = &mut q[kh * k_hd..(kh + 1) * k_hd];
            l2norm_in_place(qh, 1e-6);
            for qv in qh.iter_mut() {
                *qv *= q_scale;
            }
            l2norm_in_place(&mut k[kh * k_hd..(kh + 1) * k_hd], 1e-6);
        }

        let s_prev = rec_state.clone();
        let mut betas = vec![0.0_f32; n_vh];
        let mut decays = vec![0.0_f32; n_vh];
        let mut kv_mem = vec![0.0_f32; val_dim];
        let mut delta = vec![0.0_f32; val_dim];
        let mut o_raw = vec![0.0_f32; val_dim];
        let mut heads_out = vec![0.0_f32; val_dim];

        for vh in 0..n_vh {
            let kh = vh / v_per_k;
            let q_vec = &q[kh * k_hd..(kh + 1) * k_hd];
            let k_vec = &k[kh * k_hd..(kh + 1) * k_hd];
            let v_vec = &v[vh * v_hd..(vh + 1) * v_hd];
            let beta = sigmoid(b[vh]);
            let decay = (-gdn.a_log[vh].exp() * softplus(a[vh] + gdn.dt_bias[vh])).exp();
            betas[vh] = beta;
            decays[vh] = decay;

            let s_mat = &mut rec_state[vh * head_stride..(vh + 1) * head_stride];
            let kv_s = &mut kv_mem[vh * v_hd..(vh + 1) * v_hd];
            for k_i in 0..k_hd {
                let row = &mut s_mat[k_i * v_hd..(k_i + 1) * v_hd];
                let k_val = k_vec[k_i];
                for v_j in 0..v_hd {
                    let dec = row[v_j] * decay;
                    row[v_j] = dec;
                    kv_s[v_j] += dec * k_val;
                }
            }
            let d_s = &mut delta[vh * v_hd..(vh + 1) * v_hd];
            for v_j in 0..v_hd {
                d_s[v_j] = (v_vec[v_j] - kv_s[v_j]) * beta;
            }
            let o_s = &mut o_raw[vh * v_hd..(vh + 1) * v_hd];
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
            let out_h = &mut heads_out[vh * v_hd..(vh + 1) * v_hd];
            out_h.copy_from_slice(o_s);
            rmsnorm_gated_in_place(
                out_h,
                &z[vh * v_hd..(vh + 1) * v_hd],
                &gdn.norm,
                cfg.rms_norm_eps,
                cfg.output_gate_act,
            );
        }

        let sub_t = &mut sub_outs[t * h..(t + 1) * h];
        linear_forward_maybe_smooth(&gdn.out_proj, &heads_out, sub_t, smooth_w8);
        let out_lora_h = lora.out_proj.forward_add(&heads_out, sub_t);

        saved.push(GdnStepSaved {
            x,
            qkv_lora_h,
            z,
            z_lora_h,
            conv_pre,
            q_pre,
            k_pre,
            q,
            k,
            v,
            a,
            betas,
            decays,
            s_prev,
            kv_mem,
            delta,
            o_raw,
            heads_out,
            out_lora_h,
        });
    }

    (sub_outs, saved)
}

fn gdn_backward_seq(
    cfg: &Qwen4Config,
    gdn: &GatedDeltaNetWeights,
    lora: &mut GdnLora,
    saved: &[GdnStepSaved],
    d_sub_out: &[f32],
    d_x_out: &mut [f32],
) {
    let t_len = saved.len();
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

    let mut d_s_next = vec![0.0_f32; n_vh * head_stride];
    let mut d_qkv_raws = vec![0.0_f32; t_len * conv_dim];
    let mut d_zs = vec![0.0_f32; t_len * val_dim];
    let mut d_bs = vec![0.0_f32; t_len * n_vh];
    let mut d_as = vec![0.0_f32; t_len * n_vh];

    for t in (0..t_len).rev() {
        let st = &saved[t];
        let d_sub = &d_sub_out[t * h..(t + 1) * h];
        let mut d_heads_out = lora.out_proj.backward(&st.heads_out, &st.out_lora_h, d_sub);
        linear_transpose_add(&gdn.out_proj, d_sub, &mut d_heads_out);

        let mut d_q = vec![0.0_f32; key_dim];
        let mut d_k = vec![0.0_f32; key_dim];
        let mut d_v = vec![0.0_f32; val_dim];
        let d_z_t = &mut d_zs[t * val_dim..(t + 1) * val_dim];

        for vh in 0..n_vh {
            let kh = vh / v_per_k;
            let mut d_o_raw = vec![0.0_f32; v_hd];
            rmsnorm_gated_backward(
                &st.o_raw[vh * v_hd..(vh + 1) * v_hd],
                &st.z[vh * v_hd..(vh + 1) * v_hd],
                &gdn.norm,
                cfg.rms_norm_eps,
                cfg.output_gate_act,
                &d_heads_out[vh * v_hd..(vh + 1) * v_hd],
                &mut d_o_raw,
                &mut d_z_t[vh * v_hd..(vh + 1) * v_hd],
            );

            let q_vec = &st.q[kh * k_hd..(kh + 1) * k_hd];
            let k_vec = &st.k[kh * k_hd..(kh + 1) * k_hd];
            let v_vec = &st.v[vh * v_hd..(vh + 1) * v_hd];
            let kv_s = &st.kv_mem[vh * v_hd..(vh + 1) * v_hd];
            let d_s_vec = &st.delta[vh * v_hd..(vh + 1) * v_hd];
            let s_prev = &st.s_prev[vh * head_stride..(vh + 1) * head_stride];
            let d_s = &mut d_s_next[vh * head_stride..(vh + 1) * head_stride];
            let beta = st.betas[vh];
            let decay = st.decays[vh];

            // o_raw = S_t^T @ q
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
                d_q[kh * k_hd + k_i] += dq_acc;
            }

            // S_t = S_dec + k outer delta
            let mut d_delta = vec![0.0_f32; v_hd];
            for k_i in 0..k_hd {
                let d_row = &d_s[k_i * v_hd..(k_i + 1) * v_hd];
                let k_val = k_vec[k_i];
                let mut dk_acc = 0.0_f32;
                for v_j in 0..v_hd {
                    d_delta[v_j] += k_val * d_row[v_j];
                    dk_acc += d_row[v_j] * d_s_vec[v_j];
                }
                d_k[kh * k_hd + k_i] += dk_acc;
            }

            // delta = (v - kv_mem) * beta
            let mut d_beta = 0.0_f32;
            let mut d_kv_mem = vec![0.0_f32; v_hd];
            for v_j in 0..v_hd {
                d_beta += d_delta[v_j] * (v_vec[v_j] - kv_s[v_j]);
                d_v[vh * v_hd + v_j] += d_delta[v_j] * beta;
                d_kv_mem[v_j] = -d_delta[v_j] * beta;
            }

            // kv_mem = S_dec^T @ k, S_dec = decay * S_prev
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
                d_k[kh * k_hd + k_i] += dk_acc;
            }

            d_bs[t * n_vh + vh] = d_beta * beta * (1.0 - beta);
            let sp_in = st.a[vh] + gdn.dt_bias[vh];
            let sp_deriv = if sp_in > 20.0 { 1.0 } else { sigmoid(sp_in) };
            d_as[t * n_vh + vh] = d_decay * decay * (-gdn.a_log[vh].exp()) * sp_deriv;
        }

        let mut d_conv_act = vec![0.0_f32; conv_dim];
        for kh in 0..n_kh {
            let dq_scaled: Vec<f32> = d_q[kh * k_hd..(kh + 1) * k_hd]
                .iter()
                .map(|&v| v * q_scale)
                .collect();
            l2norm_backward_add(
                &st.q_pre[kh * k_hd..(kh + 1) * k_hd],
                1e-6,
                &dq_scaled,
                &mut d_conv_act[kh * k_hd..(kh + 1) * k_hd],
            );
            l2norm_backward_add(
                &st.k_pre[kh * k_hd..(kh + 1) * k_hd],
                1e-6,
                &d_k[kh * k_hd..(kh + 1) * k_hd],
                &mut d_conv_act[key_dim + kh * k_hd..key_dim + (kh + 1) * k_hd],
            );
        }
        d_conv_act[key_dim * 2..conv_dim].copy_from_slice(&d_v);

        for ch in 0..conv_dim {
            let d_acc = d_conv_act[ch] * silu_deriv(st.conv_pre[ch]);
            let w = &gdn.conv1d[ch * k_size..(ch + 1) * k_size];
            for (j, &wj) in w.iter().enumerate() {
                let lag = k_size - 1 - j;
                if t >= lag {
                    d_qkv_raws[(t - lag) * conv_dim + ch] += wj * d_acc;
                }
            }
        }
    }

    for (t, st) in saved.iter().enumerate() {
        let d_x = &mut d_x_out[t * h..(t + 1) * h];
        let d_qkv = &d_qkv_raws[t * conv_dim..(t + 1) * conv_dim];
        let d_z = &d_zs[t * val_dim..(t + 1) * val_dim];
        let d_b = &d_bs[t * n_vh..(t + 1) * n_vh];
        let d_a = &d_as[t * n_vh..(t + 1) * n_vh];

        let dx_qkv = lora.in_proj_qkv.backward(&st.x, &st.qkv_lora_h, d_qkv);
        axpy_f32(d_x, 1.0, &dx_qkv);
        linear_transpose_add(&gdn.in_proj_qkv, d_qkv, d_x);

        let dx_z = lora.in_proj_z.backward(&st.x, &st.z_lora_h, d_z);
        axpy_f32(d_x, 1.0, &dx_z);
        linear_transpose_add(&gdn.in_proj_z, d_z, d_x);

        linear_transpose_add(&gdn.in_proj_b, d_b, d_x);
        linear_transpose_add(&gdn.in_proj_a, d_a, d_x);
    }
}

struct QsaStepSaved {
    x: Vec<f32>,
    q_lora_h: Vec<f32>,
    k_lora_h: Vec<f32>,
    v_lora_h: Vec<f32>,
    qg_raw: Vec<f32>,
    k_raw: Vec<f32>,
    gate: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    sel: Vec<usize>,
    probs: Vec<Vec<f32>>,
    ctx: Vec<f32>,
    attn_out: Vec<f32>,
    o_lora_h: Vec<f32>,
}

struct QsaSeqSaved {
    steps: Vec<QsaStepSaved>,
    q_all: Vec<f32>,
    k_all: Vec<f32>,
    v_all: Vec<f32>,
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

    let i_nq = cfg.indexer_n_heads;
    let i_hd = cfg.indexer_head_dim;
    let i_qk_out = (i_nq + cfg.indexer_kv_heads) * i_hd;
    let compress_ratio = cfg.indexer_compress_ratio;
    let group_budget = cfg.indexer_budget / compress_ratio;
    let inv_sqrt_ihd = (i_hd as f32).sqrt().recip();

    let mut q_all = vec![0.0_f32; t_len * o_in];
    let mut k_all = vec![0.0_f32; t_len * kv_out];
    let mut v_all = vec![0.0_f32; t_len * kv_out];
    let mut sub_outs = vec![0.0_f32; t_len * h];

    let mut compressed_k: Vec<f32> = Vec::new();
    let mut tail_k = vec![0.0_f32; compress_ratio * i_hd];
    let mut tail_len = 0usize;
    let mut tail_start_pos = 0usize;
    let mut cos_g = vec![0.0_f32; rope_half];
    let mut sin_g = vec![0.0_f32; rope_half];
    let mut steps = Vec::with_capacity(t_len);

    for t in 0..t_len {
        let x = x_seq[t * h..(t + 1) * h].to_vec();
        let mut cos = vec![0.0_f32; rope_half];
        let mut sin = vec![0.0_f32; rope_half];
        compute_rope_cos_sin(t, rope_inv_freq, &mut cos, &mut sin);

        let mut qg_raw = vec![0.0_f32; o_in * 2];
        linear_forward_maybe_smooth(&qsa.q_proj, &x, &mut qg_raw, smooth_w8);
        let q_lora_h = lora.q_proj.forward_add(&x, &mut qg_raw);

        let mut k_raw = vec![0.0_f32; kv_out];
        linear_forward_maybe_smooth(&qsa.k_proj, &x, &mut k_raw, smooth_w8);
        let k_lora_h = lora.k_proj.forward_add(&x, &mut k_raw);

        let v_t = &mut v_all[t * kv_out..(t + 1) * kv_out];
        linear_forward_maybe_smooth(&qsa.v_proj, &x, v_t, smooth_w8);
        let v_lora_h = lora.v_proj.forward_add(&x, v_t);

        let mut iqk = vec![0.0_f32; i_qk_out];
        linear_forward_maybe_smooth(&qsa.index_qk_proj, &x, &mut iqk, smooth_w8);

        let mut gate = vec![0.0_f32; o_in];
        for qh in 0..n_q {
            let qg_off = qh * hd * 2;
            let q_dst = &mut q_all[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
            rmsnorm_one_centered(&qg_raw[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
            apply_partial_rope_in_place(q_dst, &cos, &sin);
            gate[qh * hd..(qh + 1) * hd].copy_from_slice(&qg_raw[qg_off + hd..qg_off + hd * 2]);
        }

        for kvh in 0..n_kv {
            let k_dst = &mut k_all[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd];
            rmsnorm_one_centered(&k_raw[kvh * hd..(kvh + 1) * hd], &qsa.k_norm, None, eps, k_dst);
            apply_partial_rope_in_place(k_dst, &cos, &sin);
        }

        // Sparse indexer selection (fixed mask pass-through in backward).
        let mut iq_buf = vec![0.0_f32; i_nq * i_hd];
        for ih in 0..i_nq {
            let iq_dst = &mut iq_buf[ih * i_hd..(ih + 1) * i_hd];
            rmsnorm_one_centered(&iqk[ih * i_hd..(ih + 1) * i_hd], &qsa.index_q_norm, None, eps, iq_dst);
            apply_partial_rope_in_place(iq_dst, &cos, &sin);
        }
        let ik = &iqk[i_nq * i_hd..(i_nq + 1) * i_hd];
        if tail_len == 0 {
            tail_start_pos = t;
        }
        tail_k[tail_len * i_hd..(tail_len + 1) * i_hd].copy_from_slice(ik);
        tail_len += 1;
        if tail_len == compress_ratio {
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
            compute_rope_cos_sin(tail_start_pos, rope_inv_freq, &mut cos_g, &mut sin_g);
            apply_partial_rope_in_place(&mut k_comp, &cos_g, &sin_g);
            compressed_k.extend_from_slice(&k_comp);
            tail_len = 0;
        }

        let kv_len = t + 1;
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

        let mut probs = Vec::with_capacity(n_q);
        let mut ctx = vec![0.0_f32; o_in];
        let mut attn_out = vec![0.0_f32; o_in];
        for qh in 0..n_q {
            let kvh = qh / kv_groups;
            let q_vec = &q_all[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
            let mut s_vec = vec![0.0_f32; sel.len()];
            for (idx, &kt) in sel.iter().enumerate() {
                let k_vec = &k_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                let dot: f32 = q_vec.iter().zip(k_vec).map(|(&a, &b)| a * b).sum();
                s_vec[idx] = dot * scale;
            }
            softmax_in_place(&mut s_vec);
            let ctx_h = &mut ctx[qh * hd..(qh + 1) * hd];
            for (&w, &kt) in s_vec.iter().zip(&sel) {
                let v_vec = &v_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                axpy_f32(ctx_h, w, v_vec);
            }
            let out_h = &mut attn_out[qh * hd..(qh + 1) * hd];
            let g_h = &gate[qh * hd..(qh + 1) * hd];
            for d in 0..hd {
                out_h[d] = ctx_h[d] * sigmoid(g_h[d]);
            }
            probs.push(s_vec);
        }

        let sub_t = &mut sub_outs[t * h..(t + 1) * h];
        linear_forward_maybe_smooth(&qsa.o_proj, &attn_out, sub_t, smooth_w8);
        let o_lora_h = lora.o_proj.forward_add(&attn_out, sub_t);

        steps.push(QsaStepSaved {
            x,
            q_lora_h,
            k_lora_h,
            v_lora_h,
            qg_raw,
            k_raw,
            gate,
            cos,
            sin,
            sel,
            probs,
            ctx,
            attn_out,
            o_lora_h,
        });
    }

    (
        sub_outs,
        QsaSeqSaved {
            steps,
            q_all,
            k_all,
            v_all,
        },
    )
}

fn qsa_backward_seq(
    cfg: &Qwen4Config,
    qsa: &QsaWeights,
    lora: &mut QsaLora,
    saved: &QsaSeqSaved,
    d_sub_out: &[f32],
    d_x_out: &mut [f32],
) {
    let t_len = saved.steps.len();
    let h = cfg.hidden_size;
    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let o_in = n_q * hd;
    let kv_out = n_kv * hd;
    let kv_groups = n_q / n_kv;
    let scale = (hd as f32).sqrt().recip();
    let eps = cfg.rms_norm_eps;

    let mut d_k_all = vec![0.0_f32; t_len * kv_out];
    let mut d_v_all = vec![0.0_f32; t_len * kv_out];

    for t in (0..t_len).rev() {
        let st = &saved.steps[t];
        let d_sub = &d_sub_out[t * h..(t + 1) * h];
        let mut d_attn_out = lora.o_proj.backward(&st.attn_out, &st.o_lora_h, d_sub);
        linear_transpose_add(&qsa.o_proj, d_sub, &mut d_attn_out);

        let mut d_qg = vec![0.0_f32; o_in * 2];
        for qh in 0..n_q {
            let kvh = qh / kv_groups;
            let mut d_ctx = vec![0.0_f32; hd];
            for d in 0..hd {
                let da = d_attn_out[qh * hd + d];
                let gs = sigmoid(st.gate[qh * hd + d]);
                d_ctx[d] = da * gs;
                d_qg[qh * hd * 2 + hd + d] = da * st.ctx[qh * hd + d] * gs * (1.0 - gs);
            }

            let probs = &st.probs[qh];
            let mut d_probs = vec![0.0_f32; st.sel.len()];
            for (idx, &kt) in st.sel.iter().enumerate() {
                let v_vec = &saved.v_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                d_probs[idx] = d_ctx.iter().zip(v_vec).map(|(&a, &b)| a * b).sum();
                axpy_f32(
                    &mut d_v_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd],
                    probs[idx],
                    &d_ctx,
                );
            }

            let mut d_scores = vec![0.0_f32; st.sel.len()];
            softmax_backward(probs, &d_probs, &mut d_scores);

            let q_vec = &saved.q_all[t * o_in + qh * hd..t * o_in + (qh + 1) * hd];
            let mut d_q = vec![0.0_f32; hd];
            for (idx, &kt) in st.sel.iter().enumerate() {
                let ds = d_scores[idx] * scale;
                let k_vec = &saved.k_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                axpy_f32(&mut d_q, ds, k_vec);
                axpy_f32(
                    &mut d_k_all[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd],
                    ds,
                    q_vec,
                );
            }

            apply_partial_rope_backward_in_place(&mut d_q, &st.cos, &st.sin);
            rmsnorm_one_centered_backward_add(
                &st.qg_raw[qh * hd * 2..qh * hd * 2 + hd],
                &qsa.q_norm,
                None,
                eps,
                &d_q,
                &mut d_qg[qh * hd * 2..qh * hd * 2 + hd],
            );
        }

        let d_x = &mut d_x_out[t * h..(t + 1) * h];
        let dx_q = lora.q_proj.backward(&st.x, &st.q_lora_h, &d_qg);
        axpy_f32(d_x, 1.0, &dx_q);
        linear_transpose_add(&qsa.q_proj, &d_qg, d_x);
    }

    for (t, st) in saved.steps.iter().enumerate() {
        let mut d_k_raw = vec![0.0_f32; kv_out];
        for kvh in 0..n_kv {
            let mut d_k = d_k_all[t * kv_out + kvh * hd..t * kv_out + (kvh + 1) * hd].to_vec();
            apply_partial_rope_backward_in_place(&mut d_k, &st.cos, &st.sin);
            rmsnorm_one_centered_backward_add(
                &st.k_raw[kvh * hd..(kvh + 1) * hd],
                &qsa.k_norm,
                None,
                eps,
                &d_k,
                &mut d_k_raw[kvh * hd..(kvh + 1) * hd],
            );
        }
        let d_x = &mut d_x_out[t * h..(t + 1) * h];
        let dx_k = lora.k_proj.backward(&st.x, &st.k_lora_h, &d_k_raw);
        axpy_f32(d_x, 1.0, &dx_k);
        linear_transpose_add(&qsa.k_proj, &d_k_raw, d_x);

        let d_v = &d_v_all[t * kv_out..(t + 1) * kv_out];
        let dx_v = lora.v_proj.backward(&st.x, &st.v_lora_h, d_v);
        axpy_f32(d_x, 1.0, &dx_v);
        linear_transpose_add(&qsa.v_proj, d_v, d_x);
    }
}

struct RoutedSaved {
    exp_idx: usize,
    weight: f32,
    gu: Vec<f32>,
    gu_lora_h: Option<Vec<f32>>,
    mid: Vec<f32>,
    dn_lora_h: Option<Vec<f32>>,
    out: Vec<f32>,
}

struct MoeSaved {
    router_probs: Vec<f32>,
    router_lora_h: Vec<f32>,
    sh_gate: Vec<f32>,
    sh_gate_lora_h: Vec<f32>,
    sh_up: Vec<f32>,
    sh_up_lora_h: Vec<f32>,
    sh_mid: Vec<f32>,
    sh_dn_lora_h: Vec<f32>,
    sh_out: Vec<f32>,
    sh_scale: f32,
    routed: Vec<RoutedSaved>,
}

fn moe_forward_tok(
    cfg: &Qwen4Config,
    moe: &MoeWeights,
    lora: &MoeLora,
    x: &[f32],
    smooth_w8: bool,
) -> (Vec<f32>, MoeSaved) {
    let h = cfg.hidden_size;
    let i_sh = cfg.shared_expert_intermediate_size;
    let i_moe = cfg.moe_intermediate_size;
    let n_exp = moe.num_experts;
    let k_exp = cfg.num_experts_per_tok;

    let mut router = vec![0.0_f32; n_exp];
    linear_forward_maybe_smooth(&moe.gate, x, &mut router, smooth_w8);
    let router_lora_h = lora.gate.forward_add(x, &mut router);
    softmax_in_place(&mut router);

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
    if cfg.norm_topk_prob {
        let sum: f32 = topk.iter().map(|&(_, w)| w).sum();
        let inv = sum.recip();
        for &mut (_, ref mut w) in &mut topk {
            *w *= inv;
        }
    }

    let mut sh_gate = vec![0.0_f32; i_sh];
    linear_forward_maybe_smooth(&moe.shared_gate, x, &mut sh_gate, smooth_w8);
    let sh_gate_lora_h = lora.shared_gate.forward_add(x, &mut sh_gate);

    let mut sh_up = vec![0.0_f32; i_sh];
    linear_forward_maybe_smooth(&moe.shared_up, x, &mut sh_up, smooth_w8);
    let sh_up_lora_h = lora.shared_up.forward_add(x, &mut sh_up);

    let mut sh_mid = vec![0.0_f32; i_sh];
    swiglu_slice(&sh_gate, &sh_up, &mut sh_mid);

    let mut sh_out = vec![0.0_f32; h];
    linear_forward_maybe_smooth(&moe.shared_down, &sh_mid, &mut sh_out, smooth_w8);
    let sh_dn_lora_h = lora.shared_down.forward_add(&sh_mid, &mut sh_out);

    let sh_scale = sigmoid(dot_bf16_f32(moe.shared_expert_gate.bytes(), x));
    let mut sub_out: Vec<f32> = sh_out.iter().map(|&v| v * sh_scale).collect();

    let mut routed = Vec::with_capacity(k_exp);
    for (exp_idx, weight) in topk {
        let mut gu = vec![0.0_f32; 2 * i_moe];
        expert_forward_maybe_smooth(&moe.experts_gate_up, exp_idx, x, &mut gu, smooth_w8);
        let gu_lora_h = lora
            .experts_gate_up
            .as_ref()
            .map(|ls| ls[exp_idx].forward_add(x, &mut gu));

        let mut mid = vec![0.0_f32; i_moe];
        swiglu_slice(&gu[..i_moe], &gu[i_moe..], &mut mid);

        let mut exp_out = vec![0.0_f32; h];
        expert_forward_maybe_smooth(&moe.experts_down, exp_idx, &mid, &mut exp_out, smooth_w8);
        let dn_lora_h = lora
            .experts_down
            .as_ref()
            .map(|ls| ls[exp_idx].forward_add(&mid, &mut exp_out));

        axpy_f32(&mut sub_out, weight, &exp_out);
        routed.push(RoutedSaved {
            exp_idx,
            weight,
            gu,
            gu_lora_h,
            mid,
            dn_lora_h,
            out: exp_out,
        });
    }

    (
        sub_out,
        MoeSaved {
            router_probs: router,
            router_lora_h,
            sh_gate,
            sh_gate_lora_h,
            sh_up,
            sh_up_lora_h,
            sh_mid,
            sh_dn_lora_h,
            sh_out,
            sh_scale,
            routed,
        },
    )
}

fn moe_backward_tok_add(
    cfg: &Qwen4Config,
    moe: &MoeWeights,
    lora: &mut MoeLora,
    x: &[f32],
    saved: &MoeSaved,
    d_sub_out: &[f32],
    d_x: &mut [f32],
) {
    let i_sh = cfg.shared_expert_intermediate_size;
    let i_moe = cfg.moe_intermediate_size;
    let n_exp = moe.num_experts;

    let mut d_w = vec![0.0_f32; saved.routed.len()];
    for (j, r) in saved.routed.iter().enumerate() {
        d_w[j] = d_sub_out.iter().zip(&r.out).map(|(&a, &b)| a * b).sum();
        let d_exp_out: Vec<f32> = d_sub_out.iter().map(|&v| v * r.weight).collect();

        let mut d_mid = if let (Some(ls), Some(lh)) = (&mut lora.experts_down, &r.dn_lora_h) {
            ls[r.exp_idx].backward(&r.mid, lh, &d_exp_out)
        } else {
            vec![0.0_f32; i_moe]
        };
        expert_transpose_add(&moe.experts_down, r.exp_idx, &d_exp_out, &mut d_mid);

        let mut d_gu = vec![0.0_f32; 2 * i_moe];
        for i in 0..i_moe {
            let g = r.gu[i];
            let u = r.gu[i_moe + i];
            d_gu[i] = d_mid[i] * u * silu_deriv(g);
            d_gu[i_moe + i] = d_mid[i] * silu(g);
        }

        if let (Some(ls), Some(lh)) = (&mut lora.experts_gate_up, &r.gu_lora_h) {
            let dx_e = ls[r.exp_idx].backward(x, lh, &d_gu);
            axpy_f32(d_x, 1.0, &dx_e);
        }
        expert_transpose_add(&moe.experts_gate_up, r.exp_idx, &d_gu, d_x);
    }

    let mut d_probs = vec![0.0_f32; n_exp];
    if cfg.norm_topk_prob {
        let sum_p: f32 = saved
            .routed
            .iter()
            .map(|r| saved.router_probs[r.exp_idx])
            .sum();
        let inv_sum = sum_p.recip();
        let dot_dw_w: f32 = d_w
            .iter()
            .zip(&saved.routed)
            .map(|(&dw, r)| dw * r.weight)
            .sum();
        for (&dw, r) in d_w.iter().zip(&saved.routed) {
            d_probs[r.exp_idx] = inv_sum * (dw - dot_dw_w);
        }
    } else {
        for (&dw, r) in d_w.iter().zip(&saved.routed) {
            d_probs[r.exp_idx] = dw;
        }
    }

    let mut d_router = vec![0.0_f32; n_exp];
    softmax_backward(&saved.router_probs, &d_probs, &mut d_router);
    let dx_r = lora.gate.backward(x, &saved.router_lora_h, &d_router);
    axpy_f32(d_x, 1.0, &dx_r);
    linear_transpose_add(&moe.gate, &d_router, d_x);

    let d_sh_scale: f32 = d_sub_out
        .iter()
        .zip(&saved.sh_out)
        .map(|(&a, &b)| a * b)
        .sum();
    let d_sh_gate_dot = d_sh_scale * saved.sh_scale * (1.0 - saved.sh_scale);
    axpy_bf16_f32(d_x, d_sh_gate_dot, moe.shared_expert_gate.bytes());

    let d_sh_out: Vec<f32> = d_sub_out.iter().map(|&v| v * saved.sh_scale).collect();
    let mut d_sh_mid = lora
        .shared_down
        .backward(&saved.sh_mid, &saved.sh_dn_lora_h, &d_sh_out);
    linear_transpose_add(&moe.shared_down, &d_sh_out, &mut d_sh_mid);

    let mut d_sh_gate = vec![0.0_f32; i_sh];
    let mut d_sh_up = vec![0.0_f32; i_sh];
    for i in 0..i_sh {
        d_sh_gate[i] = d_sh_mid[i] * saved.sh_up[i] * silu_deriv(saved.sh_gate[i]);
        d_sh_up[i] = d_sh_mid[i] * silu(saved.sh_gate[i]);
    }
    let dx_up = lora
        .shared_up
        .backward(x, &saved.sh_up_lora_h, &d_sh_up);
    axpy_f32(d_x, 1.0, &dx_up);
    linear_transpose_add(&moe.shared_up, &d_sh_up, d_x);

    let dx_gate = lora
        .shared_gate
        .backward(x, &saved.sh_gate_lora_h, &d_sh_gate);
    axpy_f32(d_x, 1.0, &dx_gate);
    linear_transpose_add(&moe.shared_gate, &d_sh_gate, d_x);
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
    let hidden = cfg.hidden_size;
    let hc_hidden = cfg.hc_count * hidden;

    if let (Some(ple), Some(ple_lora)) = (&layer.ple, &layer_lora.ple) {
        let _ = ple_forward_seq(cfg, ple, ple_lora, tokens, h_buf);
    }

    if let (Some(attn_hc), Some(attn_hc_lora)) = (&layer.attn_hc, &layer_lora.attn_hc) {
        let mut mixed_seq = vec![0.0_f32; t_len * hidden];
        let mut injs = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let (m, s) = hc_mix_forward(
                cfg,
                attn_hc,
                attn_hc_lora,
                &h_buf[t * hc_hidden..(t + 1) * hc_hidden],
                true,
                smooth_w8,
            );
            mixed_seq[t * hidden..(t + 1) * hidden].copy_from_slice(&m);
            injs.push(s.inj);
        }
        let sub_outs = match (&layer.attn, &layer_lora.attn) {
            (LayerAttn::Linear(gdn), LayerAttnLora::Linear(gdn_lora)) => {
                gdn_forward_seq(cfg, gdn, gdn_lora, &mixed_seq, t_len, smooth_w8).0
            }
            (LayerAttn::Full(qsa), LayerAttnLora::Full(qsa_lora)) => {
                qsa_forward_seq(cfg, &model.rope_inv_freq, qsa, qsa_lora, &mixed_seq, t_len, smooth_w8).0
            }
            _ => unreachable!("layer attention mismatch between model and adapter"),
        };
        let mut h_next = vec![0.0_f32; hc_hidden];
        for (t, inj) in injs.iter().enumerate() {
            let h_t = &mut h_buf[t * hc_hidden..(t + 1) * hc_hidden];
            hc_inject_forward(h_t, &sub_outs[t * hidden..(t + 1) * hidden], inj, cfg, &mut h_next);
            h_t.copy_from_slice(&h_next);
        }
    }

    let mut h_next = vec![0.0_f32; hc_hidden];
    for t in 0..t_len {
        let h_t = &mut h_buf[t * hc_hidden..(t + 1) * hc_hidden];
        let (mixed, saved_hc) =
            hc_mix_forward(cfg, &layer.mlp_hc, &layer_lora.mlp_hc, h_t, true, smooth_w8);
        let (sub_out, _) = moe_forward_tok(cfg, &layer.mlp, &layer_lora.moe, &mixed, smooth_w8);
        hc_inject_forward(h_t, &sub_out, &saved_hc.inj, cfg, &mut h_next);
        h_t.copy_from_slice(&h_next);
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
    let cfg = &model.config;
    let vocab = cfg.lm_head_vocab_size;
    let hidden = cfg.hidden_size;
    let hc_hidden = cfg.hc_count * hidden;
    let t_len = token_ids.len();
    assert_eq!(out_logits_batch.len(), t_len * vocab);
    assert_eq!(adapter.layers.len(), model.layers.len());

    let mut h_buf = embed_sequence(model, token_ids);

    for (l_idx, layer_lora) in adapter.layers.iter().enumerate() {
        let layer = &model.layers[l_idx];
        if let (Some(ple), Some(ple_lora)) = (&layer.ple, &layer_lora.ple) {
            let _ = ple_forward_seq(cfg, ple, ple_lora, token_ids, &mut h_buf);
        }

        if let (Some(attn_hc), Some(attn_hc_lora)) = (&layer.attn_hc, &layer_lora.attn_hc) {
            let mut mixed_seq = vec![0.0_f32; t_len * hidden];
            let mut injs = Vec::with_capacity(t_len);
            for t in 0..t_len {
                let (m, s) = hc_mix_forward(
                    cfg,
                    attn_hc,
                    attn_hc_lora,
                    &h_buf[t * hc_hidden..(t + 1) * hc_hidden],
                    true,
                    false,
                );
                mixed_seq[t * hidden..(t + 1) * hidden].copy_from_slice(&m);
                injs.push(s.inj);
            }
            let sub_outs = match (&layer.attn, &layer_lora.attn) {
                (LayerAttn::Linear(gdn), LayerAttnLora::Linear(gdn_lora)) => {
                    gdn_forward_seq(cfg, gdn, gdn_lora, &mixed_seq, t_len, false).0
                }
                (LayerAttn::Full(qsa), LayerAttnLora::Full(qsa_lora)) => {
                    qsa_forward_seq_f16_kv(cfg, &model.rope_inv_freq, qsa, qsa_lora, &mixed_seq, t_len)
                }
                _ => unreachable!("layer attention mismatch between model and adapter"),
            };
            let mut h_next = vec![0.0_f32; hc_hidden];
            for (t, inj) in injs.iter().enumerate() {
                let h_t = &mut h_buf[t * hc_hidden..(t + 1) * hc_hidden];
                hc_inject_forward(h_t, &sub_outs[t * hidden..(t + 1) * hidden], inj, cfg, &mut h_next);
                h_t.copy_from_slice(&h_next);
            }
        }

        let mut h_next = vec![0.0_f32; hc_hidden];
        for t in 0..t_len {
            let h_t = &mut h_buf[t * hc_hidden..(t + 1) * hc_hidden];
            let (mixed, saved_hc) =
                hc_mix_forward(cfg, &layer.mlp_hc, &layer_lora.mlp_hc, h_t, true, false);
            let (sub_out, _) = moe_forward_tok(cfg, &layer.mlp, &layer_lora.moe, &mixed, false);
            hc_inject_forward(h_t, &sub_out, &saved_hc.inj, cfg, &mut h_next);
            h_t.copy_from_slice(&h_next);
        }
    }

    for t in 0..t_len {
        let (mixed, _) = hc_mix_forward(
            cfg,
            &model.final_hc,
            &adapter.final_hc,
            &h_buf[t * hc_hidden..(t + 1) * hc_hidden],
            false,
            false,
        );
        let logits_t = &mut out_logits_batch[t * vocab..(t + 1) * vocab];
        linear_forward_maybe_smooth(&model.lm_head, &mixed, logits_t, false);
        let _ = adapter.lm_head.forward_add(&mixed, logits_t);
    }
}

fn qsa_forward_seq_f16_kv(
    cfg: &Qwen4Config,
    rope_inv_freq: &[f32],
    qsa: &QsaWeights,
    lora: &QsaLora,
    x_seq: &[f32],
    t_len: usize,
) -> Vec<f32> {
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

    let i_nq = cfg.indexer_n_heads;
    let i_hd = cfg.indexer_head_dim;
    let i_qk_out = (i_nq + cfg.indexer_kv_heads) * i_hd;
    let compress_ratio = cfg.indexer_compress_ratio;
    let group_budget = cfg.indexer_budget / compress_ratio;
    let inv_sqrt_ihd = (i_hd as f32).sqrt().recip();

    let mut k_cache: Vec<u16> = Vec::with_capacity(t_len * kv_out);
    let mut v_cache: Vec<u16> = Vec::with_capacity(t_len * kv_out);
    let mut compressed_k: Vec<f32> = Vec::new();
    let mut tail_k = vec![0.0_f32; compress_ratio * i_hd];
    let mut tail_len = 0usize;
    let mut tail_start_pos = 0usize;
    let mut cos = vec![0.0_f32; rope_half];
    let mut sin = vec![0.0_f32; rope_half];
    let mut cos_g = vec![0.0_f32; rope_half];
    let mut sin_g = vec![0.0_f32; rope_half];
    let mut sub_outs = vec![0.0_f32; t_len * h];

    for t in 0..t_len {
        let x = &x_seq[t * h..(t + 1) * h];
        compute_rope_cos_sin(t, rope_inv_freq, &mut cos, &mut sin);

        let mut qg_raw = vec![0.0_f32; o_in * 2];
        linear_forward_maybe_smooth(&qsa.q_proj, x, &mut qg_raw, false);
        let _ = lora.q_proj.forward_add(x, &mut qg_raw);

        let mut k_raw = vec![0.0_f32; kv_out];
        linear_forward_maybe_smooth(&qsa.k_proj, x, &mut k_raw, false);
        let _ = lora.k_proj.forward_add(x, &mut k_raw);

        let mut v_t = vec![0.0_f32; kv_out];
        linear_forward_maybe_smooth(&qsa.v_proj, x, &mut v_t, false);
        let _ = lora.v_proj.forward_add(x, &mut v_t);

        let mut iqk = vec![0.0_f32; i_qk_out];
        linear_forward_maybe_smooth(&qsa.index_qk_proj, x, &mut iqk, false);

        let mut q_t = vec![0.0_f32; o_in];
        let mut gate = vec![0.0_f32; o_in];
        for qh in 0..n_q {
            let qg_off = qh * hd * 2;
            let q_dst = &mut q_t[qh * hd..(qh + 1) * hd];
            rmsnorm_one_centered(&qg_raw[qg_off..qg_off + hd], &qsa.q_norm, None, eps, q_dst);
            apply_partial_rope_in_place(q_dst, &cos, &sin);
            gate[qh * hd..(qh + 1) * hd].copy_from_slice(&qg_raw[qg_off + hd..qg_off + hd * 2]);
        }

        let mut k_tmp = vec![0.0_f32; hd];
        for kvh in 0..n_kv {
            rmsnorm_one_centered(&k_raw[kvh * hd..(kvh + 1) * hd], &qsa.k_norm, None, eps, &mut k_tmp);
            apply_partial_rope_in_place(&mut k_tmp, &cos, &sin);
            k_cache.extend(k_tmp.iter().map(|&v| f32_to_f16(v)));
        }
        v_cache.extend(v_t.iter().map(|&v| f32_to_f16(v)));

        let mut iq_buf = vec![0.0_f32; i_nq * i_hd];
        for ih in 0..i_nq {
            let iq_dst = &mut iq_buf[ih * i_hd..(ih + 1) * i_hd];
            rmsnorm_one_centered(&iqk[ih * i_hd..(ih + 1) * i_hd], &qsa.index_q_norm, None, eps, iq_dst);
            apply_partial_rope_in_place(iq_dst, &cos, &sin);
        }
        let ik = &iqk[i_nq * i_hd..(i_nq + 1) * i_hd];
        if tail_len == 0 {
            tail_start_pos = t;
        }
        tail_k[tail_len * i_hd..(tail_len + 1) * i_hd].copy_from_slice(ik);
        tail_len += 1;
        if tail_len == compress_ratio {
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
            compute_rope_cos_sin(tail_start_pos, rope_inv_freq, &mut cos_g, &mut sin_g);
            apply_partial_rope_in_place(&mut k_comp, &cos_g, &sin_g);
            compressed_k.extend_from_slice(&k_comp);
            tail_len = 0;
        }

        let kv_len = t + 1;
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

        let mut attn_out = vec![0.0_f32; o_in];
        let mut s_vec = vec![0.0_f32; sel.len()];
        for qh in 0..n_q {
            let kvh = qh / kv_groups;
            let q_vec = &q_t[qh * hd..(qh + 1) * hd];
            for (idx, &kt) in sel.iter().enumerate() {
                let k_vec = &k_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                s_vec[idx] = dot_f16_f32(q_vec, k_vec) * scale;
            }
            softmax_in_place(&mut s_vec);
            let out_h = &mut attn_out[qh * hd..(qh + 1) * hd];
            for (&w, &kt) in s_vec.iter().zip(&sel) {
                let v_vec = &v_cache[kt * kv_out + kvh * hd..kt * kv_out + (kvh + 1) * hd];
                axpy_f16_f32(out_h, w, v_vec);
            }
            let g_h = &gate[qh * hd..(qh + 1) * hd];
            for d in 0..hd {
                out_h[d] *= sigmoid(g_h[d]);
            }
        }

        let sub_t = &mut sub_outs[t * h..(t + 1) * h];
        linear_forward_maybe_smooth(&qsa.o_proj, &attn_out, sub_t, false);
        let _ = lora.o_proj.forward_add(&attn_out, sub_t);
    }

    sub_outs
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

    // Map each position to its OPD target(s); reject duplicate positions loudly.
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

    // Head forward + backward over masked OPD target positions only.
    let mut d_h = vec![0.0_f32; t_len * hc_hidden];
    let mut logits = vec![0.0_f32; vocab];
    let mut d_logits = vec![0.0_f32; vocab];
    let mut total_loss = 0.0_f32;

    for (t, tgt_opt) in target_at.iter().enumerate() {
        let Some(tgt) = tgt_opt else {
            continue;
        };
        let h_in_t = &h_cur[t * hc_hidden..(t + 1) * hc_hidden];
        let (mixed, saved_hc) =
            hc_mix_forward(cfg, &model.final_hc, &adapter.final_hc, h_in_t, false, true);
        linear_forward_maybe_smooth(&model.lm_head, &mixed, &mut logits, true);
        let lm_lora_h = adapter.lm_head.forward_add(&mixed, &mut logits);

        let loss = match mode {
            OpdLossMode::ScalarReverseKl => opd_scalar_rkl_step_into(
                &logits,
                tgt.target_token,
                tgt.target_logprob,
                grad_scale,
                &mut d_logits,
            ),
            OpdLossMode::TopKHybridKl {
                fkl_weight,
                temperature,
            } => opd_topk_hybrid_kl_step_into(
                &logits,
                &tgt.top_k_ids,
                &tgt.top_k_logits,
                tgt.log_z,
                fkl_weight,
                temperature,
                grad_scale,
                &mut d_logits,
            ),
        };
        total_loss += loss;

        let mut d_mixed = adapter.lm_head.backward(&mixed, &lm_lora_h, &d_logits);
        linear_transpose_add(&model.lm_head, &d_logits, &mut d_mixed);

        hc_mix_backward_add(
            cfg,
            &model.final_hc,
            &mut adapter.final_hc,
            h_in_t,
            &saved_hc,
            &d_mixed,
            None,
            &mut d_h[t * hc_hidden..(t + 1) * hc_hidden],
        );
    }

    // Reverse-mode layer-by-layer recompute + backward.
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
            let mut mixed_seq = vec![0.0_f32; t_len * hidden];
            let mut hc_saved_vec = Vec::with_capacity(t_len);
            for t in 0..t_len {
                let (m, s) = hc_mix_forward(
                    cfg,
                    attn_hc,
                    attn_hc_lora,
                    &h_after_ple[t * hc_hidden..(t + 1) * hc_hidden],
                    true,
                    true,
                );
                mixed_seq[t * hidden..(t + 1) * hidden].copy_from_slice(&m);
                hc_saved_vec.push(s);
            }
            let (sub_outs, inner_saved) = match (&layer.attn, &layer_lora.attn) {
                (LayerAttn::Linear(gdn), LayerAttnLora::Linear(gdn_lora)) => {
                    let (o, s) = gdn_forward_seq(cfg, gdn, gdn_lora, &mixed_seq, t_len, true);
                    (o, AttnSeqSaved::Linear(s))
                }
                (LayerAttn::Full(qsa), LayerAttnLora::Full(qsa_lora)) => {
                    let (o, s) =
                        qsa_forward_seq(cfg, &model.rope_inv_freq, qsa, qsa_lora, &mixed_seq, t_len, true);
                    (o, AttnSeqSaved::Full(s))
                }
                _ => unreachable!("layer attention mismatch between model and adapter"),
            };
            let mut h_next = vec![0.0_f32; hc_hidden];
            for (t, hc_s) in hc_saved_vec.iter().enumerate() {
                let h_t = &mut h_after_attn[t * hc_hidden..(t + 1) * hc_hidden];
                hc_inject_forward(h_t, &sub_outs[t * hidden..(t + 1) * hidden], &hc_s.inj, cfg, &mut h_next);
                h_t.copy_from_slice(&h_next);
            }
            Some((hc_saved_vec, sub_outs, inner_saved))
        } else {
            None
        };

        // Recompute MLP HC + MoE and immediately backprop into `d_h_after_attn`.
        let mut d_h_after_attn = d_h.clone();
        for t in 0..t_len {
            let h_t = &h_after_attn[t * hc_hidden..(t + 1) * hc_hidden];
            let (mixed, mlp_hc_saved) =
                hc_mix_forward(cfg, &layer.mlp_hc, &layer_lora.mlp_hc, h_t, true, true);
            let (sub_out, moe_saved) =
                moe_forward_tok(cfg, &layer.mlp, &layer_lora.moe, &mixed, true);
            let (d_sub_out, d_inj) = hc_inject_backward(
                &sub_out,
                &mlp_hc_saved.inj,
                &d_h[t * hc_hidden..(t + 1) * hc_hidden],
                cfg,
            );
            let mut d_mixed = vec![0.0_f32; hidden];
            moe_backward_tok_add(
                cfg,
                &layer.mlp,
                &mut layer_lora.moe,
                &mixed,
                &moe_saved,
                &d_sub_out,
                &mut d_mixed,
            );
            hc_mix_backward_add(
                cfg,
                &layer.mlp_hc,
                &mut layer_lora.mlp_hc,
                h_t,
                &mlp_hc_saved,
                &d_mixed,
                Some(&d_inj),
                &mut d_h_after_attn[t * hc_hidden..(t + 1) * hc_hidden],
            );
        }

        // Backprop attention HC + GDN/QSA.
        let mut d_h_after_ple = d_h_after_attn.clone();
        if let (Some(attn_hc), Some(attn_hc_lora), Some((hc_saved_vec, sub_outs, inner_saved))) =
            (&layer.attn_hc, &mut layer_lora.attn_hc, attn_saved)
        {
            let mut d_sub_all = vec![0.0_f32; t_len * hidden];
            let mut d_injs = Vec::with_capacity(t_len);
            for t in 0..t_len {
                let (d_sub, d_inj) = hc_inject_backward(
                    &sub_outs[t * hidden..(t + 1) * hidden],
                    &hc_saved_vec[t].inj,
                    &d_h_after_attn[t * hc_hidden..(t + 1) * hc_hidden],
                    cfg,
                );
                d_sub_all[t * hidden..(t + 1) * hidden].copy_from_slice(&d_sub);
                d_injs.push(d_inj);
            }
            let mut d_mixed_all = vec![0.0_f32; t_len * hidden];
            match (&layer.attn, &mut layer_lora.attn, inner_saved) {
                (LayerAttn::Linear(gdn), LayerAttnLora::Linear(gdn_lora), AttnSeqSaved::Linear(s)) => {
                    gdn_backward_seq(cfg, gdn, gdn_lora, &s, &d_sub_all, &mut d_mixed_all);
                }
                (LayerAttn::Full(qsa), LayerAttnLora::Full(qsa_lora), AttnSeqSaved::Full(s)) => {
                    qsa_backward_seq(cfg, qsa, qsa_lora, &s, &d_sub_all, &mut d_mixed_all);
                }
                _ => unreachable!("layer attention mismatch between model and adapter"),
            }
            for t in 0..t_len {
                hc_mix_backward_add(
                    cfg,
                    attn_hc,
                    attn_hc_lora,
                    &h_after_ple[t * hc_hidden..(t + 1) * hc_hidden],
                    &hc_saved_vec[t],
                    &d_mixed_all[t * hidden..(t + 1) * hidden],
                    Some(&d_injs[t]),
                    &mut d_h_after_ple[t * hc_hidden..(t + 1) * hc_hidden],
                );
            }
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
    Linear(Vec<GdnStepSaved>),
    Full(QsaSeqSaved),
}
