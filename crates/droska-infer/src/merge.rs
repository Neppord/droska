//! Standalone LoRA adapter merge (`DRSKLR01` / `DRSKLR02`) into sharded Qwen4 safetensors checkpoints.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};

use memmap2::MmapOptions;
use serde::Deserialize;

use crate::autograd::Qwen4BackboneLora;
use crate::config::Qwen4Config;
use crate::error::InferError;
use crate::lora::Qwen4LoraAdapter;
use crate::ops::{bf16_to_f32, decode_bf16_slice, f32_to_bf16};
use crate::pool;
use crate::quant::{W8_BLOCK_BYTES, W8_GROUP, decode_row_w8_g64, w8_row_bytes};
use crate::train::LoraLinear;

const MAX_SHARD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MERGE_ROW_CHUNK: usize = 64;
const COPY_FILES: &[&str] = &["generation_config.json", "tiktoken.model", "tokenizer_config.json"];

/// Output weight encoding produced by [`merge_adapter_into_checkpoint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeOutputFormat {
    Preserve,
    Bf16,
    W8,
}

impl MergeOutputFormat {
    pub fn parse(raw: &str) -> Result<Self, InferError> {
        match raw {
            "preserve" => Ok(Self::Preserve),
            "bf16" => Ok(Self::Bf16),
            "w8" => Ok(Self::W8),
            other => Err(InferError::InvalidConfig(format!(
                "invalid --format '{other}', expected preserve|bf16|w8"
            ))),
        }
    }
}

/// Summary statistics returned by [`merge_adapter_into_checkpoint`].
#[derive(Debug, Clone)]
pub struct MergeSummary {
    pub adapter_format: String,
    pub tensors_merged: usize,
    pub tensors_copied: usize,
    pub num_shards: usize,
    pub output_bytes: u64,
    pub ple_base_snapshot: Option<String>,
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct RawTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

enum MergeTarget {
    Dense(LoraLinear),
    Experts(BTreeMap<usize, LoraLinear>),
}

fn peek_adapter_magic(path: &Path) -> Result<[u8; 8], InferError> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    Ok(magic)
}

fn map_adapter_name_to_hf(name: &str) -> Result<(String, Option<usize>), InferError> {
    if name == "lm_head" {
        return Ok(("lm_head.weight".to_owned(), None));
    }
    if name == "final_hc.down" {
        return Ok((
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".to_owned(),
            None,
        ));
    }
    if name == "final_hc.up" {
        return Ok((
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".to_owned(),
            None,
        ));
    }
    let Some(rest) = name.strip_prefix("layers.") else {
        return Err(InferError::InvalidConfig(format!(
            "unrecognized adapter tensor name '{name}'"
        )));
    };
    let Some((layer_str, suffix)) = rest.split_once('.') else {
        return Err(InferError::InvalidConfig(format!(
            "malformed adapter tensor name '{name}'"
        )));
    };
    let layer_idx: usize = layer_str.parse().map_err(|_| {
        InferError::InvalidConfig(format!("invalid layer index in adapter tensor '{name}'"))
    })?;
    let p = format!("model.language_model.layers.{layer_idx}");
    let mapped = match suffix {
        "ple.key_proj" => (format!("{p}.ple.key_proj.weight"), None),
        "ple.value_proj" => (format!("{p}.ple.value_proj.weight"), None),
        "attn_hc.down" => (
            format!("{p}.attn_hyper_connection.input_mix_weight_down.weight"),
            None,
        ),
        "attn_hc.up" => (
            format!("{p}.attn_hyper_connection.input_mix_weight_up.weight"),
            None,
        ),
        "gdn.in_proj_qkv" => (format!("{p}.linear_attn.in_proj_qkv.weight"), None),
        "gdn.in_proj_z" => (format!("{p}.linear_attn.in_proj_z.weight"), None),
        "gdn.out_proj" => (format!("{p}.linear_attn.out_proj.weight"), None),
        "qsa.q_proj" => (format!("{p}.self_attn.q_proj.weight"), None),
        "qsa.k_proj" => (format!("{p}.self_attn.k_proj.weight"), None),
        "qsa.v_proj" => (format!("{p}.self_attn.v_proj.weight"), None),
        "qsa.o_proj" => (format!("{p}.self_attn.o_proj.weight"), None),
        "mlp_hc.down" => (
            format!("{p}.mlp_hyper_connection.input_mix_weight_down.weight"),
            None,
        ),
        "mlp_hc.up" => (
            format!("{p}.mlp_hyper_connection.input_mix_weight_up.weight"),
            None,
        ),
        "moe.gate" => (format!("{p}.mlp.gate.weight"), None),
        "moe.shared_gate" => (format!("{p}.mlp.shared_expert.gate_proj.weight"), None),
        "moe.shared_up" => (format!("{p}.mlp.shared_expert.up_proj.weight"), None),
        "moe.shared_down" => (format!("{p}.mlp.shared_expert.down_proj.weight"), None),
        other => {
            if let Some(e_str) = other.strip_prefix("moe.experts_gate_up.") {
                let e: usize = e_str.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid expert index in '{name}'"))
                })?;
                (format!("{p}.mlp.experts.gate_up_proj"), Some(e))
            } else if let Some(e_str) = other.strip_prefix("moe.experts_down.") {
                let e: usize = e_str.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid expert index in '{name}'"))
                })?;
                (format!("{p}.mlp.experts.down_proj"), Some(e))
            } else {
                return Err(InferError::InvalidConfig(format!(
                    "unrecognized adapter tensor name '{name}'"
                )));
            }
        }
    };
    Ok(mapped)
}

fn load_adapter_targets(
    adapter_path: &Path,
    cfg: &Qwen4Config,
) -> Result<(String, HashMap<String, MergeTarget>), InferError> {
    let magic = peek_adapter_magic(adapter_path)?;
    let mut targets: HashMap<String, MergeTarget> = HashMap::new();
    match &magic {
        b"DRSKLR01" => {
            let adapter = Qwen4LoraAdapter::load_from_file(adapter_path)?;
            if adapter.lm_head.in_dim != cfg.hidden_size
                || adapter.lm_head.out_dim != cfg.lm_head_vocab_size
            {
                return Err(InferError::ShapeMismatch(format!(
                    "DRSKLR01 lm_head dims ({} -> {}) != model ({} -> {})",
                    adapter.lm_head.in_dim,
                    adapter.lm_head.out_dim,
                    cfg.hidden_size,
                    cfg.lm_head_vocab_size
                )));
            }
            targets.insert("lm_head.weight".to_owned(), MergeTarget::Dense(adapter.lm_head));
            Ok(("DRSKLR01".to_owned(), targets))
        }
        b"DRSKLR02" => {
            let adapter = Qwen4BackboneLora::load_from_file_for_config(adapter_path, cfg)?;
            let mut entries = Vec::new();
            adapter.visit_named(|name, m| entries.push((name, m.clone())));
            for (name, m) in entries {
                let (hf_key, expert_opt) = map_adapter_name_to_hf(&name)?;
                match expert_opt {
                    None => {
                        targets.insert(hf_key, MergeTarget::Dense(m));
                    }
                    Some(exp_idx) => match targets.entry(hf_key).or_insert_with(|| MergeTarget::Experts(BTreeMap::new())) {
                        MergeTarget::Experts(map) => {
                            map.insert(exp_idx, m);
                        }
                        MergeTarget::Dense(_) => unreachable!("mixed dense and expert key"),
                    },
                }
            }
            Ok(("DRSKLR02".to_owned(), targets))
        }
        _ => Err(InferError::InvalidConfig(format!(
            "unsupported adapter magic in {}",
            adapter_path.display()
        ))),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SourceEncoding {
    Bf16,
    W8G64,
    Fwht,
    Other,
}

fn strip_quant_suffix(name: &str) -> (&str, SourceEncoding) {
    if let Some(base) = name.strip_suffix(".w8_g64") {
        (base, SourceEncoding::W8G64)
    } else if let Some(base) = name.strip_suffix(".fwht_w4_g64") {
        (base, SourceEncoding::Fwht)
    } else if let Some(base) = name.strip_suffix(".fwht_reg_d4_g32") {
        (base, SourceEncoding::Fwht)
    } else {
        (name, SourceEncoding::Other)
    }
}

fn is_quantizable_base_name(base: &str) -> bool {
    if base == "lm_head.weight" {
        return true;
    }
    if !base.starts_with("model.language_model.") {
        return false;
    }
    base.ends_with(".input_mix_weight_down.weight")
        || base.ends_with(".input_mix_weight_up.weight")
        || base.ends_with(".linear_attn.in_proj_qkv.weight")
        || base.ends_with(".linear_attn.in_proj_z.weight")
        || base.ends_with(".linear_attn.out_proj.weight")
        || base.ends_with(".self_attn.q_proj.weight")
        || base.ends_with(".self_attn.k_proj.weight")
        || base.ends_with(".self_attn.v_proj.weight")
        || base.ends_with(".self_attn.o_proj.weight")
        || base.ends_with(".mlp.experts.gate_up_proj")
        || base.ends_with(".mlp.experts.down_proj")
        || base.ends_with(".mlp.shared_expert.gate_proj.weight")
        || base.ends_with(".mlp.shared_expert.up_proj.weight")
        || base.ends_with(".mlp.shared_expert.down_proj.weight")
}

fn is_skipped_tensor(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("mtp.") || name.starts_with("rotary_emb")
}

fn is_ngram_shard_tensor(name: &str) -> bool {
    name.contains(".ple.ple_embedding.ngram_embedding.shard_")
}

fn lora_add_row(lora: &LoraLinear, row: usize, dst: &mut [f32]) {
    let rank = lora.rank;
    let cols = lora.in_dim;
    let scale = lora.scale;
    let b_row = &lora.b[row * rank..(row + 1) * rank];
    for (k, &bv) in b_row.iter().enumerate() {
        let coeff = scale * bv;
        if coeff == 0.0 {
            continue;
        }
        let a_row = &lora.a[k * cols..(k + 1) * cols];
        for (d, &av) in dst.iter_mut().zip(a_row.iter()) {
            *d += coeff * av;
        }
    }
}

fn pack_row_bf16(src: &[f32], dst: &mut [u8]) {
    for (chunk, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
        *chunk = f32_to_bf16(v).to_le_bytes();
    }
}

/// Pack one FP32 weight row into exact `w8_g64` format: 2-byte BF16 `(absmax/127).max(1e-12)`
/// scale followed by 64 signed `i8` bytes (matching `quant.rs::decode_row_w8_g64` and
/// `scripts/export_qwen4_fwht.py::pack_w8_g64` verbatim).
fn pack_row_w8_g64(src: &[f32], dst: &mut [u8]) {
    debug_assert!(src.len().is_multiple_of(W8_GROUP));
    debug_assert_eq!(dst.len(), w8_row_bytes(src.len()));
    for (grp, blk) in src
        .as_chunks::<W8_GROUP>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<W8_BLOCK_BYTES>().0.iter_mut())
    {
        let absmax = grp.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let sc_bf16 = f32_to_bf16((absmax / 127.0).max(1e-12));
        let sc_f32 = bf16_to_f32(sc_bf16);
        let [b0, b1] = sc_bf16.to_le_bytes();
        blk[0] = b0;
        blk[1] = b1;
        for (q_dst, &w) in blk[2..66].iter_mut().zip(grp.iter()) {
            *q_dst = (w / sc_f32).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

struct TransformedTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

#[derive(Clone, Copy)]
enum SupportedEnc {
    Bf16,
    W8G64,
}

impl SupportedEnc {
    fn from_source(enc: SourceEncoding, name: &str) -> Result<Self, InferError> {
        match enc {
            SourceEncoding::Bf16 => Ok(Self::Bf16),
            SourceEncoding::W8G64 => Ok(Self::W8G64),
            SourceEncoding::Fwht => Err(InferError::InvalidWeights(format!(
                "cannot merge or re-encode FWHT tensor '{name}'; only BF16 and w8_g64 weights are supported"
            ))),
            SourceEncoding::Other => Err(InferError::InvalidWeights(format!(
                "unsupported encoding/dtype for tensor '{name}'; expected BF16 or U8 w8_g64"
            ))),
        }
    }

    fn row_bytes(self, cols: usize, name: &str) -> Result<usize, InferError> {
        match self {
            Self::Bf16 => cols.checked_mul(2).ok_or_else(|| {
                InferError::InvalidWeights(format!("row byte size overflow for tensor '{name}'"))
            }),
            Self::W8G64 => {
                let n_groups = cols / W8_GROUP;
                n_groups.checked_mul(W8_BLOCK_BYTES).ok_or_else(|| {
                    InferError::InvalidWeights(format!(
                        "w8_g64 row byte size overflow for tensor '{name}'"
                    ))
                })
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn transform_weight_tensor(
    name: &str,
    base_name: &str,
    src_enc: SourceEncoding,
    src_shape: &[usize],
    src_bytes: &[u8],
    out_enc: SourceEncoding,
    target: Option<&MergeTarget>,
    writer: &mut ShardWriter,
) -> Result<TransformedTensor, InferError> {
    let src_kind = SupportedEnc::from_source(src_enc, name)?;
    let out_kind = SupportedEnc::from_source(out_enc, base_name)?;
    let (num_mats, rows, cols) = match src_shape {
        [r, c_raw] => {
            let c = if matches!(src_kind, SupportedEnc::W8G64) {
                if !c_raw.is_multiple_of(W8_BLOCK_BYTES) {
                    return Err(InferError::ShapeMismatch(format!(
                        "w8_g64 tensor '{name}' row bytes {c_raw} not divisible by {W8_BLOCK_BYTES}"
                    )));
                }
                (c_raw / W8_BLOCK_BYTES)
                    .checked_mul(W8_GROUP)
                    .ok_or_else(|| {
                        InferError::InvalidWeights(format!(
                            "column count overflow for w8_g64 tensor '{name}'"
                        ))
                    })?
            } else {
                *c_raw
            };
            (1usize, *r, c)
        }
        [n_exp, r, c_raw] => {
            let c = if matches!(src_kind, SupportedEnc::W8G64) {
                if !c_raw.is_multiple_of(W8_BLOCK_BYTES) {
                    return Err(InferError::ShapeMismatch(format!(
                        "w8_g64 tensor '{name}' row bytes {c_raw} not divisible by {W8_BLOCK_BYTES}"
                    )));
                }
                (c_raw / W8_BLOCK_BYTES)
                    .checked_mul(W8_GROUP)
                    .ok_or_else(|| {
                        InferError::InvalidWeights(format!(
                            "column count overflow for w8_g64 tensor '{name}'"
                        ))
                    })?
            } else {
                *c_raw
            };
            (*n_exp, *r, c)
        }
        _ => {
            return Err(InferError::ShapeMismatch(format!(
                "tensor '{name}' has unsupported shape {src_shape:?} for merge/re-encode"
            )));
        }
    };

    if matches!(out_kind, SupportedEnc::W8G64) && !cols.is_multiple_of(W8_GROUP) {
        return Err(InferError::ShapeMismatch(format!(
            "cannot pack tensor '{base_name}' with cols={cols} into w8_g64 (must be divisible by {W8_GROUP})"
        )));
    }

    if let Some(t) = target {
        match (t, src_shape.len()) {
            (MergeTarget::Dense(lora), 2) => {
                if lora.in_dim != cols || lora.out_dim != rows {
                    return Err(InferError::ShapeMismatch(format!(
                        "adapter for '{base_name}' dims ({}, {}) != base ({cols}, {rows})",
                        lora.in_dim, lora.out_dim
                    )));
                }
            }
            (MergeTarget::Experts(map), 3) => {
                for (&e, lora) in map {
                    if e >= num_mats || lora.in_dim != cols || lora.out_dim != rows {
                        return Err(InferError::ShapeMismatch(format!(
                            "expert {e} adapter for '{base_name}' dims ({}, {}) incompatible with base [{num_mats}, {rows}, {cols}]",
                            lora.in_dim, lora.out_dim
                        )));
                    }
                }
            }
            _ => {
                return Err(InferError::ShapeMismatch(format!(
                    "adapter rank mismatch for '{base_name}' (base shape {src_shape:?})"
                )));
            }
        }
    }

    let src_rb = src_kind.row_bytes(cols, name)?;
    let dst_rb = out_kind.row_bytes(cols, base_name)?;
    let total_rows = num_mats.checked_mul(rows).ok_or_else(|| {
        InferError::InvalidWeights(format!("row count overflow for tensor '{name}'"))
    })?;
    let expected_src_bytes = total_rows.checked_mul(src_rb).ok_or_else(|| {
        InferError::InvalidWeights(format!("source byte size overflow for tensor '{name}'"))
    })?;
    if src_bytes.len() != expected_src_bytes {
        return Err(InferError::InvalidWeights(format!(
            "tensor '{name}' byte length {} != expected {expected_src_bytes} for shape {src_shape:?}",
            src_bytes.len()
        )));
    }
    let total_dst_bytes = total_rows.checked_mul(dst_rb).ok_or_else(|| {
        InferError::InvalidWeights(format!("output byte size overflow for tensor '{name}'"))
    })?;

    writer.maybe_flush_for(total_dst_bytes as u64)?;
    let mut out_bytes = vec![0u8; total_dst_bytes];
    let n_chunks = total_rows.div_ceil(MERGE_ROW_CHUNK);
    let out_base = out_bytes.as_mut_ptr() as usize;
    pool::parallel_for_static(n_chunks, |tid, active| {
        let mut row_f32 = vec![0.0_f32; cols];
        let mut ci = tid;
        while ci < n_chunks {
            let r_start = ci * MERGE_ROW_CHUNK;
            let r_end = (r_start + MERGE_ROW_CHUNK).min(total_rows);
            for global_r in r_start..r_end {
                let mat_idx = global_r / rows;
                let local_r = global_r % rows;
                let src_row = &src_bytes[global_r * src_rb..(global_r + 1) * src_rb];
                // SAFETY: Every `global_r` belongs to a unique chunk `ci`, and `ci` values are
                // partitioned disjointly across workers `tid` in `0..active` by `ci += active`.
                // `parallel_for_static` joins all workers before returning.
                let dst_row = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_base as *mut u8).add(global_r * dst_rb),
                        dst_rb,
                    )
                };
                match src_kind {
                    SupportedEnc::Bf16 => decode_bf16_slice(src_row, &mut row_f32),
                    SupportedEnc::W8G64 => decode_row_w8_g64(src_row, cols, &mut row_f32),
                }
                if let Some(t) = target {
                    match t {
                        MergeTarget::Dense(lora) => lora_add_row(lora, local_r, &mut row_f32),
                        MergeTarget::Experts(map) => {
                            if let Some(lora) = map.get(&mat_idx) {
                                lora_add_row(lora, local_r, &mut row_f32);
                            }
                        }
                    }
                }
                match out_kind {
                    SupportedEnc::Bf16 => pack_row_bf16(&row_f32, dst_row),
                    SupportedEnc::W8G64 => pack_row_w8_g64(&row_f32, dst_row),
                }
            }
            ci += active;
        }
    });

    let (out_name, out_dtype, out_shape) = match out_kind {
        SupportedEnc::Bf16 => (
            base_name.to_owned(),
            "BF16",
            if src_shape.len() == 2 {
                vec![rows, cols]
            } else {
                vec![num_mats, rows, cols]
            },
        ),
        SupportedEnc::W8G64 => (
            format!("{base_name}.w8_g64"),
            "U8",
            if src_shape.len() == 2 {
                vec![rows, dst_rb]
            } else {
                vec![num_mats, rows, dst_rb]
            },
        ),
    };
    Ok(TransformedTensor {
        name: out_name,
        dtype: out_dtype,
        shape: out_shape,
        data: out_bytes,
    })
}

struct PendingTensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

struct ShardWriter {
    out_dir: PathBuf,
    pending: Vec<PendingTensor>,
    pending_bytes: u64,
    shard_paths: Vec<(PathBuf, Vec<String>)>,
    tmp_paths: Vec<PathBuf>,
    total_bytes: u64,
}

impl Drop for ShardWriter {
    fn drop(&mut self) {
        for tmp in &self.tmp_paths {
            let _ = fs::remove_file(tmp);
        }
    }
}

impl ShardWriter {
    fn new(out_dir: &Path) -> Self {
        Self {
            out_dir: out_dir.to_path_buf(),
            pending: Vec::new(),
            pending_bytes: 0,
            shard_paths: Vec::new(),
            tmp_paths: Vec::new(),
            total_bytes: 0,
        }
    }

    fn maybe_flush_for(&mut self, next_bytes: u64) -> Result<(), InferError> {
        if !self.pending.is_empty()
            && self
                .pending_bytes
                .checked_add(next_bytes)
                .is_none_or(|sum| sum > MAX_SHARD_BYTES)
        {
            self.flush_shard()?;
        }
        Ok(())
    }

    fn push(&mut self, name: String, dtype: String, shape: Vec<usize>, data: Vec<u8>) -> Result<(), InferError> {
        let len = data.len() as u64;
        self.maybe_flush_for(len)?;
        self.pending_bytes = self.pending_bytes.checked_add(len).ok_or_else(|| {
            InferError::InvalidWeights("pending shard byte size overflow".into())
        })?;
        self.pending.push(PendingTensor {
            name,
            dtype,
            shape,
            data,
        });
        Ok(())
    }

    fn flush_shard(&mut self) -> Result<(), InferError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let idx = self.shard_paths.len() + 1;
        let tmp_path = self.out_dir.join(format!("model-{idx:05}.tmp"));
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut names = Vec::with_capacity(self.pending.len());
        for t in &self.pending {
            let end = offset.checked_add(t.data.len()).ok_or_else(|| {
                InferError::InvalidWeights("shard byte offset overflow".into())
            })?;
            header.insert(
                t.name.clone(),
                serde_json::json!({
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
            names.push(t.name.clone());
        }
        let mut hdr_bytes = serde_json::to_vec(&header)?;
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let file = File::create(&tmp_path)?;
        self.tmp_paths.push(tmp_path.clone());
        let mut w = BufWriter::new(file);
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&hdr_bytes)?;
        for t in &self.pending {
            w.write_all(&t.data)?;
        }
        w.flush()?;
        self.total_bytes = self.total_bytes.checked_add(offset as u64).ok_or_else(|| {
            InferError::InvalidWeights("total output byte size overflow".into())
        })?;
        self.shard_paths.push((tmp_path, names));
        self.pending.clear();
        self.pending_bytes = 0;
        Ok(())
    }

    fn stage_index_tmp(
        &mut self,
        weight_map: &BTreeMap<String, String>,
    ) -> Result<PathBuf, InferError> {
        let index_json = serde_json::json!({
            "metadata": { "total_size": self.total_bytes },
            "weight_map": weight_map,
        });
        let index_bytes = serde_json::to_vec_pretty(&index_json)?;
        let index_tmp = self.out_dir.join("model.safetensors.index.json.tmp");
        let mut index_file = File::create(&index_tmp)?;
        self.tmp_paths.push(index_tmp.clone());
        index_file.write_all(&index_bytes)?;
        index_file.flush()?;
        index_file.sync_all()?;
        Ok(index_tmp)
    }

    fn finish(mut self) -> Result<(usize, u64), InferError> {
        self.flush_shard()?;
        let n = self.shard_paths.len();
        if n == 0 {
            return Err(InferError::InvalidWeights(
                "merge produced zero output tensors".into(),
            ));
        }
        if n == 1 {
            clean_stale_output_files(&self.out_dir)?;
            let (tmp, _) = &self.shard_paths[0];
            fs::rename(tmp, self.out_dir.join("model.safetensors"))?;
            self.tmp_paths.retain(|p| p != tmp);
            clean_orphan_tmp_files(&self.out_dir)?;
            return Ok((1, self.total_bytes));
        }
        let mut weight_map = BTreeMap::new();
        let shard_paths = std::mem::take(&mut self.shard_paths);
        let mut shard_targets = Vec::with_capacity(n);
        for (i, (tmp, names)) in shard_paths.into_iter().enumerate() {
            let final_name = format!("model-{:05}-of-{n:05}.safetensors", i + 1);
            for name in names {
                weight_map.insert(name, final_name.clone());
            }
            shard_targets.push((tmp, final_name));
        }
        let index_tmp = self.stage_index_tmp(&weight_map)?;
        clean_stale_output_files(&self.out_dir)?;
        for (tmp, final_name) in shard_targets {
            fs::rename(&tmp, self.out_dir.join(&final_name))?;
            self.tmp_paths.retain(|p| p != &tmp);
        }
        fs::rename(&index_tmp, self.out_dir.join("model.safetensors.index.json"))?;
        self.tmp_paths.retain(|p| p != &index_tmp);
        clean_orphan_tmp_files(&self.out_dir)?;
        Ok((n, self.total_bytes))
    }
}

fn discover_shards(base_model_dir: &Path) -> Result<Vec<(String, PathBuf)>, InferError> {
    let index_path = base_model_dir.join("model.safetensors.index.json");
    let shard_names: Vec<String> = if index_path.is_file() {
        let index: SafetensorsIndex = serde_json::from_str(&fs::read_to_string(&index_path)?)?;
        let mut set = BTreeSet::new();
        for shard in index.weight_map.into_values() {
            set.insert(shard);
        }
        set.into_iter().collect()
    } else {
        let single = base_model_dir.join("model.safetensors");
        if !single.is_file() {
            return Err(InferError::InvalidWeights(format!(
                "neither model.safetensors.index.json nor model.safetensors found in {}",
                base_model_dir.display()
            )));
        }
        vec!["model.safetensors".to_owned()]
    };

    let canon_base = fs::canonicalize(base_model_dir)?;
    let hf_repo_dir = canon_base
        .parent()
        .filter(|p| p.file_name().is_some_and(|n| n == "snapshots"))
        .and_then(Path::parent);
    let hf_blobs_dir = hf_repo_dir.and_then(|repo| fs::canonicalize(repo.join("blobs")).ok());
    let hf_hub_blobs_dir = hf_repo_dir
        .and_then(Path::parent)
        .filter(|p| p.file_name().is_some_and(|n| n == "hub"))
        .and_then(|hub| fs::canonicalize(hub.join("blobs")).ok());

    let mut out = Vec::with_capacity(shard_names.len());
    for shard_name in shard_names {
        let rel = Path::new(&shard_name);
        if shard_name.is_empty() || !rel.components().all(|c| matches!(c, Component::Normal(_))) {
            return Err(InferError::InvalidWeights(format!(
                "invalid safetensors shard path: {shard_name:?}"
            )));
        }
        let canon_shard = fs::canonicalize(base_model_dir.join(rel))?;
        let allowed = canon_shard.starts_with(&canon_base)
            || hf_blobs_dir
                .as_ref()
                .is_some_and(|b| canon_shard.starts_with(b))
            || hf_hub_blobs_dir
                .as_ref()
                .is_some_and(|b| canon_shard.starts_with(b));
        if !allowed {
            return Err(InferError::InvalidWeights(format!(
                "safetensors shard path escapes base model dir: {shard_name:?}"
            )));
        }
        out.push((shard_name, canon_shard));
    }
    Ok(out)
}

fn clean_stale_output_files(out_dir: &Path) -> Result<(), InferError> {
    for entry in fs::read_dir(out_dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let is_stale_model =
            name.starts_with("model") && name.contains(".safetensors") && !name.ends_with(".tmp");
        let ft = entry.file_type()?;
        if is_stale_model && (ft.is_file() || ft.is_symlink()) {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

fn clean_orphan_tmp_files(out_dir: &Path) -> Result<(), InferError> {
    for entry in fs::read_dir(out_dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let is_orphan_tmp = name.starts_with("model") && name.ends_with(".tmp");
        let ft = entry.file_type()?;
        if is_orphan_tmp && (ft.is_file() || ft.is_symlink()) {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

fn validate_w8_passthrough_len(
    name: &str,
    shape: &[usize],
    actual_len: usize,
) -> Result<(), InferError> {
    if shape.is_empty() {
        return Err(InferError::ShapeMismatch(format!(
            "w8_g64 tensor '{name}' must have non-empty shape"
        )));
    }
    let last_dim = shape[shape.len() - 1];
    if !last_dim.is_multiple_of(W8_BLOCK_BYTES) {
        return Err(InferError::ShapeMismatch(format!(
            "w8_g64 tensor '{name}' row bytes {last_dim} not divisible by {W8_BLOCK_BYTES}"
        )));
    }
    let expected = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            InferError::InvalidWeights(format!("byte length overflow for tensor '{name}'"))
        })?;
    if actual_len != expected {
        return Err(InferError::InvalidWeights(format!(
            "w8_g64 tensor '{name}' byte length {actual_len} != expected {expected} for shape {shape:?}"
        )));
    }
    Ok(())
}

fn validate_bf16_passthrough_len(
    name: &str,
    shape: &[usize],
    actual_len: usize,
) -> Result<(), InferError> {
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            InferError::InvalidWeights(format!("byte length overflow for tensor '{name}'"))
        })?;
    let expected = numel.checked_mul(2).ok_or_else(|| {
        InferError::InvalidWeights(format!("byte length overflow for tensor '{name}'"))
    })?;
    if actual_len != expected {
        return Err(InferError::InvalidWeights(format!(
            "BF16 tensor '{name}' byte length {actual_len} != expected {expected} for shape {shape:?}"
        )));
    }
    Ok(())
}

/// Merge a `DRSKLR01` or `DRSKLR02` LoRA adapter into a standalone Qwen4 safetensors checkpoint
/// written to `out_dir`, streaming source shards one at a time.
pub fn merge_adapter_into_checkpoint(
    base_model_dir: &Path,
    adapter_path: &Path,
    out_dir: &Path,
    format: MergeOutputFormat,
) -> Result<MergeSummary, InferError> {
    let canon_base = fs::canonicalize(base_model_dir)?;
    if out_dir.exists() && fs::canonicalize(out_dir)? == canon_base {
        return Err(InferError::InvalidConfig(
            "out_dir must differ from base_model_dir".into(),
        ));
    }
    let cfg = Qwen4Config::from_dir(base_model_dir)?;
    let (adapter_format, targets) = load_adapter_targets(adapter_path, &cfg)?;
    let shards = discover_shards(base_model_dir)?;

    let mut cfg_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(base_model_dir.join("config.json"))?)?;
    let root_obj = cfg_json
        .as_object_mut()
        .ok_or_else(|| InferError::InvalidConfig("config.json must be a JSON object".into()))?;
    let text_cfg = if root_obj.contains_key("text_config") {
        root_obj
            .get_mut("text_config")
            .and_then(serde_json::Value::as_object_mut)
            .ok_or_else(|| {
                InferError::InvalidConfig("config.json text_config must be a JSON object".into())
            })?
    } else {
        root_obj
    };
    let existing_ple_snap = text_cfg
        .get("ple_base_snapshot")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);

    fs::create_dir_all(out_dir)?;
    let mut writer = ShardWriter::new(out_dir);
    let mut matched_targets: HashSet<String> = HashSet::new();
    let mut saw_ngram_shard = false;
    let mut tensors_merged = 0usize;
    let mut tensors_copied = 0usize;

    for (shard_name, shard_path) in shards {
        let file = File::open(&shard_path)?;
        // SAFETY: Read-only immutable safetensors shard file.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        if mmap.len() < 8 {
            return Err(InferError::InvalidWeights(format!(
                "safetensors shard too small: {shard_name}"
            )));
        }
        let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_base = 8usize
            .checked_add(hlen)
            .ok_or_else(|| InferError::InvalidWeights(format!("header overflow in {shard_name}")))?;
        if data_base > mmap.len() {
            return Err(InferError::InvalidWeights(format!(
                "truncated header in {shard_name}"
            )));
        }
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_base])?;

        for (name, val) in header {
            if name == "__metadata__" {
                continue;
            }
            if is_ngram_shard_tensor(&name) {
                saw_ngram_shard = true;
                continue;
            }
            if is_skipped_tensor(&name) {
                continue;
            }
            if format != MergeOutputFormat::Preserve && name == "quant.fwht_reg_d4_k256.c_i8" {
                continue;
            }
            let meta: RawTensorMeta = serde_json::from_value(val)?;
            let [off0, off1] = meta.data_offsets;
            let byte_start = data_base.checked_add(off0).ok_or_else(|| {
                InferError::InvalidWeights(format!(
                    "data_offsets overflow [{off0}, {off1}] for {name} in {shard_name}"
                ))
            })?;
            let byte_end = data_base.checked_add(off1).ok_or_else(|| {
                InferError::InvalidWeights(format!(
                    "data_offsets overflow [{off0}, {off1}] for {name} in {shard_name}"
                ))
            })?;
            if byte_end < byte_start || byte_end > mmap.len() {
                return Err(InferError::InvalidWeights(format!(
                    "invalid data_offsets [{off0}, {off1}] for {name} in {shard_name}"
                )));
            }
            let src_bytes = &mmap[byte_start..byte_end];

            let (base_name, suf_enc) = strip_quant_suffix(&name);
            let src_enc = match suf_enc {
                SourceEncoding::Other if meta.dtype == "BF16" => SourceEncoding::Bf16,
                SourceEncoding::W8G64 => {
                    if meta.dtype != "U8" {
                        return Err(InferError::InvalidWeights(format!(
                            "w8_g64 tensor '{name}' in {shard_name} has dtype '{}', expected 'U8'",
                            meta.dtype
                        )));
                    }
                    SourceEncoding::W8G64
                }
                other => other,
            };
            let target = targets.get(base_name);
            let quantizable = is_quantizable_base_name(base_name);

            if let Some(tgt) = target {
                matched_targets.insert(base_name.to_owned());
                let out_enc = if !quantizable {
                    SourceEncoding::Bf16
                } else {
                    match format {
                        MergeOutputFormat::Preserve => src_enc,
                        MergeOutputFormat::Bf16 => SourceEncoding::Bf16,
                        MergeOutputFormat::W8 => SourceEncoding::W8G64,
                    }
                };
                let transformed = transform_weight_tensor(
                    &name,
                    base_name,
                    src_enc,
                    &meta.shape,
                    src_bytes,
                    out_enc,
                    Some(tgt),
                    &mut writer,
                )?;
                writer.push(
                    transformed.name,
                    transformed.dtype.to_owned(),
                    transformed.shape,
                    transformed.data,
                )?;
                tensors_merged += 1;
            } else if quantizable
                && let Some(out_enc) = match format {
                    MergeOutputFormat::Preserve => None,
                    MergeOutputFormat::Bf16 => Some(SourceEncoding::Bf16),
                    MergeOutputFormat::W8 => Some(SourceEncoding::W8G64),
                }
            {
                if src_enc == out_enc {
                    match src_enc {
                        SourceEncoding::W8G64 => {
                            validate_w8_passthrough_len(&name, &meta.shape, src_bytes.len())?;
                        }
                        SourceEncoding::Bf16 => {
                            validate_bf16_passthrough_len(&name, &meta.shape, src_bytes.len())?;
                        }
                        SourceEncoding::Fwht | SourceEncoding::Other => {}
                    }
                    writer.maybe_flush_for(src_bytes.len() as u64)?;
                    writer.push(name, meta.dtype, meta.shape, src_bytes.to_vec())?;
                    tensors_copied += 1;
                } else {
                    let transformed = transform_weight_tensor(
                        &name,
                        base_name,
                        src_enc,
                        &meta.shape,
                        src_bytes,
                        out_enc,
                        None,
                        &mut writer,
                    )?;
                    writer.push(
                        transformed.name,
                        transformed.dtype.to_owned(),
                        transformed.shape,
                        transformed.data,
                    )?;
                    tensors_copied += 1;
                }
            } else {
                match src_enc {
                    SourceEncoding::W8G64 => {
                        validate_w8_passthrough_len(&name, &meta.shape, src_bytes.len())?;
                    }
                    SourceEncoding::Bf16 => {
                        validate_bf16_passthrough_len(&name, &meta.shape, src_bytes.len())?;
                    }
                    SourceEncoding::Fwht | SourceEncoding::Other => {}
                }
                writer.maybe_flush_for(src_bytes.len() as u64)?;
                writer.push(name, meta.dtype, meta.shape, src_bytes.to_vec())?;
                tensors_copied += 1;
            }
        }
    }

    for key in targets.keys() {
        if !matched_targets.contains(key) {
            return Err(InferError::InvalidWeights(format!(
                "adapter target tensor '{key}' was not found in {}",
                base_model_dir.display()
            )));
        }
    }

    let (num_shards, output_bytes) = writer.finish()?;

    let final_ple_snap = match existing_ple_snap {
        Some(existing) => Some(existing),
        None if saw_ngram_shard => {
            let snap = canon_base.to_string_lossy().into_owned();
            text_cfg.insert(
                "ple_base_snapshot".to_owned(),
                serde_json::Value::String(snap.clone()),
            );
            Some(snap)
        }
        None => None,
    };

    match format {
        MergeOutputFormat::Preserve => {}
        MergeOutputFormat::Bf16 => {
            text_cfg.remove("quantization");
        }
        MergeOutputFormat::W8 => {
            text_cfg.insert(
                "quantization".to_owned(),
                serde_json::json!({ "preset": "w8" }),
            );
        }
    }
    fs::write(
        out_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_json)?,
    )?;

    for file_name in COPY_FILES {
        let src = base_model_dir.join(file_name);
        if src.is_file() {
            fs::copy(&src, out_dir.join(file_name))?;
        }
    }

    Ok(MergeSummary {
        adapter_format,
        tensors_merged,
        tensors_copied,
        num_shards,
        output_bytes,
        ple_base_snapshot: final_ple_snap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_dir(label: &str) -> PathBuf {
        let mut rnd = [0u8; 4];
        getrandom::fill(&mut rnd).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "droska_merge_test_{label}_{}",
            u32::from_le_bytes(rnd)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut blobs = Vec::new();
        for (name, dtype, shape, data) in tensors {
            let end = offset + data.len();
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
            blobs.extend_from_slice(data);
        }
        let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut bytes = Vec::with_capacity(8 + hdr_bytes.len() + blobs.len());
        bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&hdr_bytes);
        bytes.extend_from_slice(&blobs);
        fs::write(path, bytes).unwrap();
    }

    fn write_minimal_config_and_v1_adapter(dir: &Path, hidden: usize, vocab: usize) -> PathBuf {
        let cfg = serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "vocab_size": vocab,
                "lm_head_vocab_size": vocab,
                "hidden_size": hidden,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "rms_norm_eps": 1e-6,
                "hc_count": 2,
                "hc_lowrank": 4,
                "ple_layer_ids": [],
                "ple_embed_dim": 8,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "split_ngram_parts": 1,
                "eos_token_id": 0,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "output_gate_type": "sigmoid",
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "partial_rotary_factor": 0.5,
                "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
                "indexer_n_heads": 1,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 4,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 4,
                "shared_expert_intermediate_size": 4,
            }
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

        let adapter = Qwen4LoraAdapter {
            lm_head: LoraLinear {
                in_dim: hidden,
                out_dim: vocab,
                rank: 2,
                scale: 1.0,
                a: vec![0.1_f32; 2 * hidden],
                b: vec![0.2_f32; vocab * 2],
                grad_a: vec![0.0_f32; 2 * hidden],
                grad_b: vec![0.0_f32; vocab * 2],
            },
        };
        let path = dir.join("adapter.lora");
        adapter.save_to_file(&path).unwrap();
        path
    }

    #[test]
    fn pack_row_w8_g64_uses_round_ties_even() {
        // With absmax = 127.0, scale is exact BF16 1.0 so ties at .5 exercise round_ties_even directly.
        let mut src = vec![0.0_f32; W8_GROUP];
        src[0] = 127.0;
        src[1] = 0.5;
        src[2] = 1.5;
        src[3] = 2.5;
        src[4] = -0.5;
        src[5] = -1.5;
        src[6] = -2.5;
        let mut dst = vec![0u8; W8_BLOCK_BYTES];
        pack_row_w8_g64(&src, &mut dst);
        let q = &dst[2..66];
        assert_eq!(q[0] as i8, 127);
        assert_eq!(q[1] as i8, 0);
        assert_eq!(q[2] as i8, 2);
        assert_eq!(q[3] as i8, 2);
        assert_eq!(q[4] as i8, 0);
        assert_eq!(q[5] as i8, -2);
        assert_eq!(q[6] as i8, -2);
    }

    #[test]
    fn merge_skips_unused_tensors_guards_quantizable_and_cleans_stale_outputs() {
        let base_dir = make_temp_dir("skip_base");
        let out_dir = make_temp_dir("skip_out");
        let hidden = 64usize;
        let vocab = 4usize;
        let adapter_path = write_minimal_config_and_v1_adapter(&base_dir, hidden, vocab);

        let bf16_zeros = |n: usize| vec![0u8; n * 2];
        write_safetensors(
            &base_dir.join("model.safetensors"),
            &[
                ("lm_head.weight", "BF16", vec![vocab, hidden], bf16_zeros(vocab * hidden)),
                (
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    "BF16",
                    vec![2, hidden],
                    bf16_zeros(2 * hidden),
                ),
                ("model.visual.patch_embed.weight", "BF16", vec![2, hidden], bf16_zeros(2 * hidden)),
                ("mtp.layers.0.self_attn.q_proj.weight", "BF16", vec![2, hidden], bf16_zeros(2 * hidden)),
                ("rotary_emb.inv_freq", "F32", vec![4], vec![0u8; 16]),
                ("other.prefix.self_attn.q_proj.weight", "BF16", vec![2, hidden], bf16_zeros(2 * hidden)),
            ],
        );
        assert!(!is_quantizable_base_name("mtp.layers.0.self_attn.q_proj.weight"));
        assert!(!is_quantizable_base_name("other.prefix.self_attn.q_proj.weight"));
        assert!(is_quantizable_base_name("lm_head.weight"));
        assert!(is_quantizable_base_name(
            "model.language_model.layers.0.self_attn.q_proj.weight"
        ));

        // Seed stale files that must be removed on overwrite, plus one unrelated file that stays.
        fs::write(out_dir.join("model.safetensors.index.json"), "{}").unwrap();
        fs::write(out_dir.join("model-00001-of-00002.safetensors"), b"stale").unwrap();
        fs::write(out_dir.join("model-00001.tmp"), b"stale").unwrap();
        fs::write(out_dir.join("keep.txt"), b"keep").unwrap();

        let summary = merge_adapter_into_checkpoint(
            &base_dir,
            &adapter_path,
            &out_dir,
            MergeOutputFormat::W8,
        )
        .unwrap();
        assert_eq!(summary.tensors_merged, 1);
        assert_eq!(summary.tensors_copied, 2); // q_proj (re-encoded to w8) + other.prefix (copied verbatim)
        assert_eq!(summary.num_shards, 1);

        assert!(!out_dir.join("model.safetensors.index.json").exists());
        assert!(!out_dir.join("model-00001-of-00002.safetensors").exists());
        assert!(!out_dir.join("model-00001.tmp").exists());
        assert!(out_dir.join("keep.txt").exists());

        let out_bytes = fs::read(out_dir.join("model.safetensors")).unwrap();
        let hlen = u64::from_le_bytes(out_bytes[0..8].try_into().unwrap()) as usize;
        let hdr: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&out_bytes[8..8 + hlen]).unwrap();
        assert!(hdr.contains_key("lm_head.weight.w8_g64"));
        assert!(hdr.contains_key("model.language_model.layers.0.self_attn.q_proj.weight.w8_g64"));
        assert!(hdr.contains_key("other.prefix.self_attn.q_proj.weight"));
        assert!(!hdr.contains_key("other.prefix.self_attn.q_proj.weight.w8_g64"));
        assert!(!hdr.contains_key("model.visual.patch_embed.weight"));
        assert!(!hdr.contains_key("mtp.layers.0.self_attn.q_proj.weight"));
        assert!(!hdr.contains_key("rotary_emb.inv_freq"));

        let _ = fs::remove_dir_all(&base_dir);
        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn merge_rejects_invalid_dtypes_truncated_tensors_and_offset_overflow() {
        let hidden = 64usize;
        let vocab = 4usize;

        // 1. Wrong dtype for .w8_g64 tensor (BF16 instead of U8).
        let dir1 = make_temp_dir("bad_dtype");
        let out1 = make_temp_dir("bad_dtype_out");
        let a1 = write_minimal_config_and_v1_adapter(&dir1, hidden, vocab);
        write_safetensors(
            &dir1.join("model.safetensors"),
            &[(
                "lm_head.weight.w8_g64",
                "BF16",
                vec![vocab, W8_BLOCK_BYTES],
                vec![0u8; vocab * W8_BLOCK_BYTES],
            )],
        );
        assert!(matches!(
            merge_adapter_into_checkpoint(&dir1, &a1, &out1, MergeOutputFormat::Bf16),
            Err(InferError::InvalidWeights(msg)) if msg.contains("expected 'U8'")
        ));

        // 2. Unsupported source dtype (F32) on merge target (must not panic on unreachable!).
        let dir2 = make_temp_dir("bad_src_enc");
        let out2 = make_temp_dir("bad_src_enc_out");
        let a2 = write_minimal_config_and_v1_adapter(&dir2, hidden, vocab);
        write_safetensors(
            &dir2.join("model.safetensors"),
            &[(
                "lm_head.weight",
                "F32",
                vec![vocab, hidden],
                vec![0u8; vocab * hidden * 4],
            )],
        );
        assert!(matches!(
            merge_adapter_into_checkpoint(&dir2, &a2, &out2, MergeOutputFormat::Bf16),
            Err(InferError::InvalidWeights(msg)) if msg.contains("unsupported encoding/dtype")
        ));

        // 3. Truncated tensor byte length relative to shape.
        let dir3 = make_temp_dir("bad_len");
        let out3 = make_temp_dir("bad_len_out");
        let a3 = write_minimal_config_and_v1_adapter(&dir3, hidden, vocab);
        write_safetensors(
            &dir3.join("model.safetensors"),
            &[(
                "lm_head.weight",
                "BF16",
                vec![vocab, hidden],
                vec![0u8; vocab * hidden * 2 - 2],
            )],
        );
        assert!(matches!(
            merge_adapter_into_checkpoint(&dir3, &a3, &out3, MergeOutputFormat::Bf16),
            Err(InferError::InvalidWeights(msg)) if msg.contains("byte length")
        ));

        // 4. Shard offset overflow (data_offsets near usize::MAX).
        let dir4 = make_temp_dir("bad_off");
        let out4 = make_temp_dir("bad_off_out");
        let a4 = write_minimal_config_and_v1_adapter(&dir4, hidden, vocab);
        let mut hdr = serde_json::to_vec(&serde_json::json!({
            "lm_head.weight": {
                "dtype": "BF16",
                "shape": [vocab, hidden],
                "data_offsets": [usize::MAX, usize::MAX],
            }
        }))
        .unwrap();
        while !hdr.len().is_multiple_of(8) {
            hdr.push(b' ');
        }
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hdr);
        fs::write(dir4.join("model.safetensors"), raw).unwrap();
        assert!(matches!(
            merge_adapter_into_checkpoint(&dir4, &a4, &out4, MergeOutputFormat::Bf16),
            Err(InferError::InvalidWeights(msg)) if msg.contains("overflow")
        ));

        for d in [dir1, out1, dir2, out2, dir3, out3, dir4, out4] {
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn mid_merge_error_preserves_existing_shards_and_cleans_tmp_files() {
        let base_dir = make_temp_dir("rollback_base");
        let out_dir = make_temp_dir("rollback_out");
        let hidden = 64usize;
        let vocab = 4usize;
        let adapter_path = write_minimal_config_and_v1_adapter(&base_dir, hidden, vocab);

        // Pre-populate valid prior output shards that must stay intact on merge failure.
        let prev_model = b"previous-model-bytes";
        let prev_index = br#"{"weight_map":{}}"#;
        fs::write(out_dir.join("model.safetensors"), prev_model).unwrap();
        fs::write(out_dir.join("model.safetensors.index.json"), prev_index).unwrap();

        // Also confirm ShardWriter::drop unlinks flushed .tmp files without touching prior shards.
        {
            let mut sw = ShardWriter::new(&out_dir);
            sw.push("t".to_owned(), "BF16".to_owned(), vec![2], vec![0u8; 4])
                .unwrap();
            sw.flush_shard().unwrap();
            assert!(out_dir.join("model-00001.tmp").exists());
        }
        assert!(!out_dir.join("model-00001.tmp").exists());
        assert_eq!(fs::read(out_dir.join("model.safetensors")).unwrap(), prev_model);
        assert_eq!(
            fs::read(out_dir.join("model.safetensors.index.json")).unwrap(),
            prev_index
        );

        // Fail mid-merge on second tensor after first tensor succeeded.
        write_safetensors(
            &base_dir.join("model.safetensors"),
            &[
                (
                    "lm_head.weight",
                    "BF16",
                    vec![vocab, hidden],
                    vec![0u8; vocab * hidden * 2],
                ),
                (
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    "BF16",
                    vec![2, hidden],
                    vec![0u8; 2 * hidden * 2 - 2],
                ),
            ],
        );
        assert!(
            merge_adapter_into_checkpoint(
                &base_dir,
                &adapter_path,
                &out_dir,
                MergeOutputFormat::Preserve,
            )
            .is_err()
        );
        assert_eq!(fs::read(out_dir.join("model.safetensors")).unwrap(), prev_model);
        assert_eq!(
            fs::read(out_dir.join("model.safetensors.index.json")).unwrap(),
            prev_index
        );
        let leftovers: Vec<_> = fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            leftovers.iter().all(|n| !n.ends_with(".tmp")),
            "leftover tmp files: {leftovers:?}"
        );

        let _ = fs::remove_dir_all(&base_dir);
        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn merge_rejects_malformed_w8_alignment_and_bf16_passthrough_len() {
        // Direct helper checks for W8 empty shape / misaligned block width and BF16 overflow/mismatch.
        assert!(matches!(
            validate_w8_passthrough_len("t.w8_g64", &[], 0),
            Err(InferError::ShapeMismatch(msg)) if msg.contains("non-empty shape")
        ));
        assert!(matches!(
            validate_w8_passthrough_len("t.w8_g64", &[2, W8_BLOCK_BYTES - 1], 2 * (W8_BLOCK_BYTES - 1)),
            Err(InferError::ShapeMismatch(msg)) if msg.contains("not divisible")
        ));
        assert!(matches!(
            validate_bf16_passthrough_len("t", &[usize::MAX, 2], 0),
            Err(InferError::InvalidWeights(msg)) if msg.contains("overflow")
        ));
        assert!(matches!(
            validate_bf16_passthrough_len("t", &[2, 4], 14),
            Err(InferError::InvalidWeights(msg)) if msg.contains("byte length")
        ));

        // End-to-end merge rejection for both passthrough cases.
        let hidden = 64usize;
        let vocab = 4usize;

        let dir_w8 = make_temp_dir("bad_w8_align");
        let out_w8 = make_temp_dir("bad_w8_align_out");
        let a_w8 = write_minimal_config_and_v1_adapter(&dir_w8, hidden, vocab);
        write_safetensors(
            &dir_w8.join("model.safetensors"),
            &[
                (
                    "lm_head.weight",
                    "BF16",
                    vec![vocab, hidden],
                    vec![0u8; vocab * hidden * 2],
                ),
                (
                    "model.language_model.layers.0.self_attn.q_proj.weight.w8_g64",
                    "U8",
                    vec![2, W8_BLOCK_BYTES + 1],
                    vec![0u8; 2 * (W8_BLOCK_BYTES + 1)],
                ),
            ],
        );
        assert!(matches!(
            merge_adapter_into_checkpoint(&dir_w8, &a_w8, &out_w8, MergeOutputFormat::Preserve),
            Err(InferError::ShapeMismatch(msg)) if msg.contains("not divisible")
        ));

        let dir_bf16 = make_temp_dir("bad_bf16_pass");
        let out_bf16 = make_temp_dir("bad_bf16_pass_out");
        let a_bf16 = write_minimal_config_and_v1_adapter(&dir_bf16, hidden, vocab);
        write_safetensors(
            &dir_bf16.join("model.safetensors"),
            &[
                (
                    "lm_head.weight",
                    "BF16",
                    vec![vocab, hidden],
                    vec![0u8; vocab * hidden * 2],
                ),
                (
                    "other.embed.weight",
                    "BF16",
                    vec![2, 4],
                    vec![0u8; 2 * 4 * 2 + 2],
                ),
            ],
        );
        assert!(matches!(
            merge_adapter_into_checkpoint(&dir_bf16, &a_bf16, &out_bf16, MergeOutputFormat::Preserve),
            Err(InferError::InvalidWeights(msg)) if msg.contains("BF16 tensor")
        ));

        for d in [dir_w8, out_w8, dir_bf16, out_bf16] {
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn staged_index_rollback_and_orphan_tmp_cleanup() {
        let base_dir = make_temp_dir("orphan_base");
        let out_dir = make_temp_dir("orphan_out");
        let missing_dir = out_dir.join("does_not_exist");
        let hidden = 64usize;
        let vocab = 4usize;
        let adapter_path = write_minimal_config_and_v1_adapter(&base_dir, hidden, vocab);

        // 1. flush_shard does not register tmp_path if File::create fails.
        {
            let mut sw = ShardWriter::new(&missing_dir);
            sw.push("t".to_owned(), "BF16".to_owned(), vec![2], vec![0u8; 4])
                .unwrap();
            assert!(sw.flush_shard().is_err());
            assert!(sw.tmp_paths.is_empty());
        }

        // 2. Staged index survives clean_stale_output_files and is removed on drop rollback
        //    without disturbing prior checkpoint files.
        let prev_model = b"prior-model";
        let prev_index = br#"{"weight_map":{"old":"model.safetensors"}}"#;
        fs::write(out_dir.join("model.safetensors"), prev_model).unwrap();
        fs::write(out_dir.join("model.safetensors.index.json"), prev_index).unwrap();
        {
            let mut sw = ShardWriter::new(&out_dir);
            sw.push("t1".to_owned(), "BF16".to_owned(), vec![2], vec![1u8; 4])
                .unwrap();
            sw.flush_shard().unwrap();
            sw.push("t2".to_owned(), "BF16".to_owned(), vec![2], vec![2u8; 4])
                .unwrap();
            sw.flush_shard().unwrap();
            let mut wmap = BTreeMap::new();
            wmap.insert("t1".to_owned(), "model-00001-of-00002.safetensors".to_owned());
            wmap.insert("t2".to_owned(), "model-00002-of-00002.safetensors".to_owned());
            let idx_tmp = sw.stage_index_tmp(&wmap).unwrap();
            assert_eq!(idx_tmp, out_dir.join("model.safetensors.index.json.tmp"));
            assert!(idx_tmp.is_file());
            assert!(sw.tmp_paths.contains(&idx_tmp));
            assert_eq!(sw.tmp_paths.len(), 3);
        }
        assert!(!out_dir.join("model-00001.tmp").exists());
        assert!(!out_dir.join("model-00002.tmp").exists());
        assert!(!out_dir.join("model.safetensors.index.json.tmp").exists());
        assert_eq!(fs::read(out_dir.join("model.safetensors")).unwrap(), prev_model);
        assert_eq!(
            fs::read(out_dir.join("model.safetensors.index.json")).unwrap(),
            prev_index
        );

        // 3. Multi-shard finish writes shards + staged index, skips .tmp during stale cleanup,
        //    renames cleanly, and removes pre-existing orphaned model-00099.tmp.
        fs::write(out_dir.join("model-00099.tmp"), b"orphan").unwrap();
        fs::write(out_dir.join("keep.txt"), b"keep").unwrap();
        {
            let mut sw = ShardWriter::new(&out_dir);
            sw.push("t1".to_owned(), "BF16".to_owned(), vec![2], vec![1u8; 4])
                .unwrap();
            sw.flush_shard().unwrap();
            sw.push("t2".to_owned(), "BF16".to_owned(), vec![2], vec![2u8; 4])
                .unwrap();
            sw.flush_shard().unwrap();
            let (n, total_bytes) = sw.finish().unwrap();
            assert_eq!((n, total_bytes), (2, 8));
        }
        assert!(out_dir.join("model-00001-of-00002.safetensors").is_file());
        assert!(out_dir.join("model-00002-of-00002.safetensors").is_file());
        assert!(out_dir.join("model.safetensors.index.json").is_file());
        assert!(!out_dir.join("model.safetensors").exists());
        assert!(!out_dir.join("model.safetensors.index.json.tmp").exists());
        assert!(!out_dir.join("model-00099.tmp").exists());
        assert!(out_dir.join("keep.txt").is_file());
        let idx: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("model.safetensors.index.json")).unwrap())
                .unwrap();
        assert_eq!(idx["metadata"]["total_size"], 8);
        assert_eq!(idx["weight_map"]["t1"], "model-00001-of-00002.safetensors");
        assert_eq!(idx["weight_map"]["t2"], "model-00002-of-00002.safetensors");

        // 4. Single-shard end-to-end merge also cleans orphaned model-00099.tmp.
        write_safetensors(
            &base_dir.join("model.safetensors"),
            &[(
                "lm_head.weight",
                "BF16",
                vec![vocab, hidden],
                vec![0u8; vocab * hidden * 2],
            )],
        );
        fs::write(out_dir.join("model-00099.tmp"), b"orphan2").unwrap();
        let summary = merge_adapter_into_checkpoint(
            &base_dir,
            &adapter_path,
            &out_dir,
            MergeOutputFormat::Preserve,
        )
        .unwrap();
        assert_eq!(summary.num_shards, 1);
        assert!(out_dir.join("model.safetensors").is_file());
        assert!(!out_dir.join("model.safetensors.index.json").exists());
        assert!(!out_dir.join("model-00099.tmp").exists());
        assert!(out_dir.join("keep.txt").is_file());

        let _ = fs::remove_dir_all(&base_dir);
        let _ = fs::remove_dir_all(&out_dir);
    }
}
