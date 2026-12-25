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
    base == "lm_head.weight"
        || base.ends_with(".input_mix_weight_down.weight")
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
            *q_dst = (w / sc_f32).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

struct TransformedTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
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
) -> Result<TransformedTensor, InferError> {
    if src_enc == SourceEncoding::Fwht {
        return Err(InferError::InvalidWeights(format!(
            "cannot merge or re-encode FWHT tensor '{name}'; only BF16 and w8_g64 weights are supported"
        )));
    }
    let (num_mats, rows, cols) = match src_shape {
        [r, c_raw] => {
            let c = if src_enc == SourceEncoding::W8G64 {
                if !c_raw.is_multiple_of(W8_BLOCK_BYTES) {
                    return Err(InferError::ShapeMismatch(format!(
                        "w8_g64 tensor '{name}' row bytes {c_raw} not divisible by {W8_BLOCK_BYTES}"
                    )));
                }
                (c_raw / W8_BLOCK_BYTES) * W8_GROUP
            } else {
                *c_raw
            };
            (1usize, *r, c)
        }
        [n_exp, r, c_raw] => {
            let c = if src_enc == SourceEncoding::W8G64 {
                if !c_raw.is_multiple_of(W8_BLOCK_BYTES) {
                    return Err(InferError::ShapeMismatch(format!(
                        "w8_g64 tensor '{name}' row bytes {c_raw} not divisible by {W8_BLOCK_BYTES}"
                    )));
                }
                (c_raw / W8_BLOCK_BYTES) * W8_GROUP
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

    if out_enc == SourceEncoding::W8G64 && !cols.is_multiple_of(W8_GROUP) {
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

    let src_rb = match src_enc {
        SourceEncoding::Bf16 => cols * 2,
        SourceEncoding::W8G64 => w8_row_bytes(cols),
        _ => unreachable!(),
    };
    let dst_rb = match out_enc {
        SourceEncoding::Bf16 => cols * 2,
        SourceEncoding::W8G64 => w8_row_bytes(cols),
        _ => unreachable!(),
    };

    let total_rows = num_mats * rows;
    let mut out_bytes = vec![0u8; total_rows * dst_rb];
    pool::par_chunks_mut(&mut out_bytes, dst_rb, |global_r, dst_row| {
        let mat_idx = global_r / rows;
        let local_r = global_r % rows;
        let src_row = &src_bytes[global_r * src_rb..(global_r + 1) * src_rb];
        let mut row_f32 = vec![0.0_f32; cols];
        match src_enc {
            SourceEncoding::Bf16 => decode_bf16_slice(src_row, &mut row_f32),
            SourceEncoding::W8G64 => decode_row_w8_g64(src_row, cols, &mut row_f32),
            _ => unreachable!(),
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
        match out_enc {
            SourceEncoding::Bf16 => pack_row_bf16(&row_f32, dst_row),
            SourceEncoding::W8G64 => pack_row_w8_g64(&row_f32, dst_row),
            _ => unreachable!(),
        }
    });

    let (out_name, out_dtype, out_shape) = match out_enc {
        SourceEncoding::Bf16 => (
            base_name.to_owned(),
            "BF16",
            if src_shape.len() == 2 {
                vec![rows, cols]
            } else {
                vec![num_mats, rows, cols]
            },
        ),
        SourceEncoding::W8G64 => (
            format!("{base_name}.w8_g64"),
            "U8",
            if src_shape.len() == 2 {
                vec![rows, dst_rb]
            } else {
                vec![num_mats, rows, dst_rb]
            },
        ),
        _ => unreachable!(),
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
    total_bytes: u64,
}

impl ShardWriter {
    fn new(out_dir: &Path) -> Self {
        Self {
            out_dir: out_dir.to_path_buf(),
            pending: Vec::new(),
            pending_bytes: 0,
            shard_paths: Vec::new(),
            total_bytes: 0,
        }
    }

    fn push(&mut self, name: String, dtype: String, shape: Vec<usize>, data: Vec<u8>) -> Result<(), InferError> {
        let len = data.len() as u64;
        if !self.pending.is_empty() && self.pending_bytes + len > MAX_SHARD_BYTES {
            self.flush_shard()?;
        }
        self.pending_bytes += len;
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
            let end = offset + t.data.len();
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
        let mut w = BufWriter::new(File::create(&tmp_path)?);
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&hdr_bytes)?;
        for t in &self.pending {
            w.write_all(&t.data)?;
        }
        w.flush()?;
        self.total_bytes += offset as u64;
        self.shard_paths.push((tmp_path, names));
        self.pending.clear();
        self.pending_bytes = 0;
        Ok(())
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
            let (tmp, _) = &self.shard_paths[0];
            fs::rename(tmp, self.out_dir.join("model.safetensors"))?;
            return Ok((1, self.total_bytes));
        }
        let mut weight_map = BTreeMap::new();
        for (i, (tmp, names)) in self.shard_paths.into_iter().enumerate() {
            let final_name = format!("model-{:05}-of-{n:05}.safetensors", i + 1);
            fs::rename(tmp, self.out_dir.join(&final_name))?;
            for name in names {
                weight_map.insert(name, final_name.clone());
            }
        }
        let index_json = serde_json::json!({
            "metadata": { "total_size": self.total_bytes },
            "weight_map": weight_map,
        });
        fs::write(
            self.out_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json)?,
        )?;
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
            if format != MergeOutputFormat::Preserve && name == "quant.fwht_reg_d4_k256.c_i8" {
                continue;
            }
            let meta: RawTensorMeta = serde_json::from_value(val)?;
            let [off0, off1] = meta.data_offsets;
            let byte_start = data_base + off0;
            let byte_end = data_base + off1;
            if byte_end < byte_start || byte_end > mmap.len() {
                return Err(InferError::InvalidWeights(format!(
                    "invalid data_offsets [{off0}, {off1}] for {name} in {shard_name}"
                )));
            }
            let src_bytes = &mmap[byte_start..byte_end];

            let (base_name, suf_enc) = strip_quant_suffix(&name);
            let src_enc = match suf_enc {
                SourceEncoding::Other if meta.dtype == "BF16" => SourceEncoding::Bf16,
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
                )?;
                writer.push(
                    transformed.name,
                    transformed.dtype.to_owned(),
                    transformed.shape,
                    transformed.data,
                )?;
                tensors_merged += 1;
            } else if quantizable && format != MergeOutputFormat::Preserve {
                let out_enc = match format {
                    MergeOutputFormat::Bf16 => SourceEncoding::Bf16,
                    MergeOutputFormat::W8 => SourceEncoding::W8G64,
                    MergeOutputFormat::Preserve => unreachable!(),
                };
                if src_enc == out_enc {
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
