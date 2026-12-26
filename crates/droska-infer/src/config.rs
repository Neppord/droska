use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::error::InferError;

/// Attention layer variant in Qwen4 hybrid blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum LayerType {
    #[serde(rename = "linear_attention")]
    LinearAttention,
    #[serde(rename = "full_attention", alias = "indexed_attention")]
    FullAttention,
    #[serde(rename = "mlp_only")]
    MlpOnly,
}

/// Optional FWHT quantization metadata embedded in `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    #[serde(default)]
    pub codebook_scale: Option<f32>,
}

/// Gate activation supported by Qwen4 gated RMSNorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GateActivation {
    Sigmoid,
    Silu,
}

/// Text model configuration for Qwen4-MoE inference.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub vocab_size: usize,
    pub lm_head_vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub dropped_attn_layers: Vec<usize>,
    pub rms_norm_eps: f32,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_base_snapshot: Option<String>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub split_ngram_parts: usize,
    pub eos_token_id: u32,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub output_gate_act: GateActivation,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f64,
    pub mtp_rope_theta: f64,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub num_experts: usize,
    pub layer_num_experts: Vec<usize>,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub codebook_scale: Option<f32>,
}

/// Sampling/stopping metadata loaded from `generation_config.json`.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub eos_token_ids: Vec<u32>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EosField {
    One(u32),
    Many(Vec<u32>),
}

impl EosField {
    fn into_vec(self) -> Vec<u32> {
        match self {
            Self::One(id) => vec![id],
            Self::Many(ids) => ids,
        }
    }
}

#[derive(Deserialize)]
struct RawRopeParameters {
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    rope_theta: f64,
}

#[derive(Deserialize)]
struct RawMtpConfig {
    #[serde(default)]
    rope_theta: Option<f64>,
}

#[derive(Deserialize)]
struct RawTextConfig {
    vocab_size: usize,
    #[serde(default)]
    lm_head_vocab_size: Option<usize>,
    hidden_size: usize,
    num_hidden_layers: usize,
    #[serde(default)]
    layer_types: Option<Vec<LayerType>>,
    #[serde(default)]
    dropped_attn_layers: Vec<usize>,
    #[serde(default = "default_full_attention_interval")]
    full_attention_interval: usize,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    hc_count: usize,
    hc_lowrank: usize,
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    #[serde(default)]
    ple_base_snapshot: Option<String>,
    #[serde(default)]
    ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv_kernel_size")]
    ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    heads_per_ngram: usize,
    #[serde(default = "default_split_ngram_parts")]
    split_ngram_parts: usize,
    eos_token_id: EosField,
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    #[serde(default = "default_hidden_act")]
    hidden_act: GateActivation,
    #[serde(default)]
    output_gate_type: Option<GateActivation>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    rope_parameters: RawRopeParameters,
    indexer_n_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
    num_experts: usize,
    #[serde(default)]
    layer_num_experts: Option<Vec<usize>>,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    #[serde(default = "default_norm_topk_prob")]
    norm_topk_prob: bool,
    #[serde(default)]
    quantization: Option<QuantizationConfig>,
    #[serde(default)]
    mtp: Option<RawMtpConfig>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawConfigFile {
    Wrapper { text_config: RawTextConfig },
    Text(RawTextConfig),
}

#[derive(Deserialize)]
struct RawGenerationConfig {
    #[serde(default)]
    eos_token_id: Option<EosField>,
}

fn default_full_attention_interval() -> usize {
    4
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_ple_conv_kernel_size() -> usize {
    4
}

fn default_ngram_size() -> usize {
    3
}

fn default_heads_per_ngram() -> usize {
    8
}

fn default_split_ngram_parts() -> usize {
    512
}

fn default_hidden_act() -> GateActivation {
    GateActivation::Silu
}

fn default_norm_topk_prob() -> bool {
    true
}

impl Qwen4Config {
    /// Load text architecture config from `<snapshot_dir>/config.json`.
    pub fn from_dir(snapshot_dir: &Path) -> Result<Self, InferError> {
        let raw_text = fs::read_to_string(snapshot_dir.join("config.json"))?;
        let raw = match serde_json::from_str::<RawConfigFile>(&raw_text)? {
            RawConfigFile::Wrapper { text_config } => text_config,
            RawConfigFile::Text(text_config) => text_config,
        };
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawTextConfig) -> Result<Self, InferError> {
        let mut layer_types = match raw.layer_types {
            Some(types) => types,
            None => (0..raw.num_hidden_layers)
                .map(|idx| {
                    if (idx + 1).is_multiple_of(raw.full_attention_interval) {
                        LayerType::FullAttention
                    } else {
                        LayerType::LinearAttention
                    }
                })
                .collect(),
        };
        if layer_types.len() != raw.num_hidden_layers {
            return Err(InferError::InvalidConfig(format!(
                "layer_types length {} does not match num_hidden_layers {}",
                layer_types.len(),
                raw.num_hidden_layers
            )));
        }

        let mut dropped_attn_layers = raw.dropped_attn_layers;
        dropped_attn_layers.sort_unstable();
        dropped_attn_layers.dedup();
        for &layer_idx in &dropped_attn_layers {
            if layer_idx >= raw.num_hidden_layers {
                return Err(InferError::InvalidConfig(format!(
                    "dropped_attn_layers index {layer_idx} out of range for num_hidden_layers {}",
                    raw.num_hidden_layers
                )));
            }
            layer_types[layer_idx] = LayerType::MlpOnly;
        }

        let mut ple_layer_ids = raw.ple_layer_ids;
        ple_layer_ids.sort_unstable();
        ple_layer_ids.dedup();
        for &layer_id in &ple_layer_ids {
            if layer_id == 0 || layer_id > raw.num_hidden_layers {
                return Err(InferError::InvalidConfig(format!(
                    "ple_layer_ids must be 1-indexed in 1..={}, got {layer_id}",
                    raw.num_hidden_layers
                )));
            }
            if layer_types[layer_id - 1] != LayerType::LinearAttention {
                return Err(InferError::InvalidConfig(format!(
                    "PLE layer {layer_id} must be linear_attention"
                )));
            }
        }

        let eos_ids = raw.eos_token_id.into_vec();
        let eos_token_id = *eos_ids.first().ok_or_else(|| {
            InferError::InvalidConfig("eos_token_id must contain at least one token ID".into())
        })?;

        let ple_embed_dim = raw.ple_embed_dim.unwrap_or(raw.hidden_size);
        let partial_rotary_factor = raw
            .partial_rotary_factor
            .or(raw.rope_parameters.partial_rotary_factor)
            .unwrap_or(1.0);
        let rotary_dim = ((raw.head_dim as f32) * partial_rotary_factor) as usize;

        if raw.vocab_size == 0
            || raw.hidden_size == 0
            || raw.num_hidden_layers == 0
            || raw.hc_lowrank == 0
            || ple_embed_dim == 0
            || raw.moe_intermediate_size == 0
            || raw.shared_expert_intermediate_size == 0
        {
            return Err(InferError::InvalidConfig(
                "model dimensions must all be > 0".into(),
            ));
        }
        if !raw.rms_norm_eps.is_finite() || raw.rms_norm_eps <= 0.0 {
            return Err(InferError::InvalidConfig(
                "rms_norm_eps must be finite and > 0".into(),
            ));
        }
        if !raw.rope_parameters.rope_theta.is_finite() || raw.rope_parameters.rope_theta <= 0.0 {
            return Err(InferError::InvalidConfig(
                "rope_theta must be finite and > 0".into(),
            ));
        }
        if (eos_token_id as usize) >= raw.vocab_size {
            return Err(InferError::InvalidConfig(format!(
                "eos_token_id {eos_token_id} out of range for vocab_size {}",
                raw.vocab_size
            )));
        }
        if raw.hc_count <= 1 {
            return Err(InferError::InvalidConfig("hc_count must be > 1".into()));
        }
        if raw.num_attention_heads == 0 || raw.num_key_value_heads == 0 {
            return Err(InferError::InvalidConfig(
                "attention head counts must be > 0".into(),
            ));
        }
        if raw.head_dim == 0 || raw.head_dim > 512 {
            return Err(InferError::InvalidConfig(format!(
                "head_dim must be in 1..=512, got {}",
                raw.head_dim
            )));
        }
        if !raw.num_attention_heads.is_multiple_of(raw.num_key_value_heads) {
            return Err(InferError::InvalidConfig(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }
        if raw.linear_num_key_heads == 0
            || raw.linear_num_value_heads == 0
            || raw.linear_key_head_dim == 0
        {
            return Err(InferError::InvalidConfig(
                "linear attention head counts and key_head_dim must be > 0".into(),
            ));
        }
        if raw.linear_value_head_dim == 0 || raw.linear_value_head_dim > 256 {
            return Err(InferError::InvalidConfig(format!(
                "linear_value_head_dim must be in 1..=256, got {}",
                raw.linear_value_head_dim
            )));
        }
        if raw.linear_conv_kernel_dim < 2 {
            return Err(InferError::InvalidConfig(format!(
                "linear_conv_kernel_dim must be >= 2, got {}",
                raw.linear_conv_kernel_dim
            )));
        }
        if !raw
            .linear_num_value_heads
            .is_multiple_of(raw.linear_num_key_heads)
        {
            return Err(InferError::InvalidConfig(
                "linear_num_value_heads must be divisible by linear_num_key_heads".into(),
            ));
        }
        if raw.indexer_n_heads == 0
            || raw.indexer_head_dim == 0
            || raw.indexer_compress_ratio == 0
            || raw.indexer_budget == 0
        {
            return Err(InferError::InvalidConfig(
                "indexer head/budget/compress_ratio fields must be > 0".into(),
            ));
        }
        if raw.indexer_kv_heads != 1 {
            return Err(InferError::InvalidConfig(
                "indexer_kv_heads must equal 1".into(),
            ));
        }
        if !raw.indexer_budget.is_multiple_of(raw.indexer_compress_ratio) {
            return Err(InferError::InvalidConfig(
                "indexer_budget must be divisible by indexer_compress_ratio".into(),
            ));
        }
        if raw.ple_conv_kernel_size < 2 {
            return Err(InferError::InvalidConfig(format!(
                "ple_conv_kernel_size must be >= 2, got {}",
                raw.ple_conv_kernel_size
            )));
        }
        if !(2..=8).contains(&raw.ngram_size) {
            return Err(InferError::InvalidConfig(format!(
                "ngram_size must be in 2..=8, got {}",
                raw.ngram_size
            )));
        }
        if raw.split_ngram_parts == 0 || raw.heads_per_ngram == 0 {
            return Err(InferError::InvalidConfig(
                "split_ngram_parts and heads_per_ngram must be > 0".into(),
            ));
        }
        if !partial_rotary_factor.is_finite()
            || partial_rotary_factor <= 0.0
            || partial_rotary_factor > 1.0
        {
            return Err(InferError::InvalidConfig(format!(
                "partial_rotary_factor must be finite and in (0, 1], got {partial_rotary_factor}"
            )));
        }
        if rotary_dim == 0
            || !rotary_dim.is_multiple_of(2)
            || rotary_dim > raw.head_dim
            || rotary_dim > raw.indexer_head_dim
        {
            return Err(InferError::InvalidConfig(format!(
                "invalid rotary_dim {rotary_dim} for head_dim {} and indexer_head_dim {}",
                raw.head_dim, raw.indexer_head_dim
            )));
        }
        let lm_head_vocab_size = raw.lm_head_vocab_size.unwrap_or(raw.vocab_size);
        if lm_head_vocab_size == 0 || lm_head_vocab_size > raw.vocab_size {
            return Err(InferError::InvalidConfig(format!(
                "lm_head_vocab_size {lm_head_vocab_size} must be in 1..=vocab_size ({})",
                raw.vocab_size
            )));
        }

        let layer_num_experts = match raw.layer_num_experts {
            Some(counts) => {
                if counts.len() != raw.num_hidden_layers {
                    return Err(InferError::InvalidConfig(format!(
                        "layer_num_experts length {} does not match num_hidden_layers {}",
                        counts.len(),
                        raw.num_hidden_layers
                    )));
                }
                counts
            }
            None => vec![raw.num_experts; raw.num_hidden_layers],
        };
        if raw.num_experts == 0 || raw.num_experts_per_tok == 0 {
            return Err(InferError::InvalidConfig(
                "num_experts and num_experts_per_tok must be > 0".into(),
            ));
        }
        for (l_idx, &cnt) in layer_num_experts.iter().enumerate() {
            if raw.num_experts_per_tok > cnt {
                return Err(InferError::InvalidConfig(format!(
                    "num_experts_per_tok {} exceeds layer {l_idx} expert count {cnt}",
                    raw.num_experts_per_tok
                )));
            }
        }

        let mtp_rope_theta = raw
            .mtp
            .as_ref()
            .and_then(|m| m.rope_theta)
            .unwrap_or(raw.rope_parameters.rope_theta);
        if !mtp_rope_theta.is_finite() || mtp_rope_theta <= 0.0 {
            return Err(InferError::InvalidConfig(
                "mtp.rope_theta must be finite and > 0".into(),
            ));
        }

        Ok(Self {
            vocab_size: raw.vocab_size,
            lm_head_vocab_size,
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            layer_types,
            dropped_attn_layers,
            rms_norm_eps: raw.rms_norm_eps,
            hc_count: raw.hc_count,
            hc_lowrank: raw.hc_lowrank,
            ple_layer_ids,
            ple_base_snapshot: raw.ple_base_snapshot,
            ple_embed_dim,
            ple_conv_kernel_size: raw.ple_conv_kernel_size,
            ngram_size: raw.ngram_size,
            heads_per_ngram: raw.heads_per_ngram,
            split_ngram_parts: raw.split_ngram_parts,
            eos_token_id,
            linear_conv_kernel_dim: raw.linear_conv_kernel_dim,
            linear_key_head_dim: raw.linear_key_head_dim,
            linear_value_head_dim: raw.linear_value_head_dim,
            linear_num_key_heads: raw.linear_num_key_heads,
            linear_num_value_heads: raw.linear_num_value_heads,
            output_gate_act: raw.output_gate_type.unwrap_or(raw.hidden_act),
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            partial_rotary_factor,
            rope_theta: raw.rope_parameters.rope_theta,
            mtp_rope_theta,
            indexer_n_heads: raw.indexer_n_heads,
            indexer_kv_heads: raw.indexer_kv_heads,
            indexer_head_dim: raw.indexer_head_dim,
            indexer_budget: raw.indexer_budget,
            indexer_compress_ratio: raw.indexer_compress_ratio,
            num_experts: raw.num_experts,
            layer_num_experts,
            num_experts_per_tok: raw.num_experts_per_tok,
            moe_intermediate_size: raw.moe_intermediate_size,
            shared_expert_intermediate_size: raw.shared_expert_intermediate_size,
            norm_topk_prob: raw.norm_topk_prob,
            codebook_scale: raw.quantization.and_then(|q| q.codebook_scale),
        })
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor) as usize
    }

    pub fn has_ple(&self, layer_idx: usize) -> bool {
        self.ple_layer_ids.contains(&(layer_idx + 1))
    }

    pub fn max_experts(&self) -> usize {
        self.layer_num_experts
            .iter()
            .copied()
            .fold(self.num_experts, usize::max)
    }
}

impl GenerationConfig {
    /// Load stop token IDs from `generation_config.json`, falling back to `config.eos_token_id`.
    pub fn from_dir(snapshot_dir: &Path, config: &Qwen4Config) -> Result<Self, InferError> {
        let path = snapshot_dir.join("generation_config.json");
        if !path.is_file() {
            return Ok(Self {
                eos_token_ids: vec![config.eos_token_id],
            });
        }
        let raw_text = fs::read_to_string(path)?;
        let raw: RawGenerationConfig = serde_json::from_str(&raw_text)?;
        let eos_token_ids = match raw.eos_token_id {
            None => vec![config.eos_token_id],
            Some(field) => {
                let ids = field.into_vec();
                if ids.is_empty() {
                    return Err(InferError::InvalidConfig(
                        "generation_config.json eos_token_id must not be empty".into(),
                    ));
                }
                ids
            }
        };
        Ok(Self { eos_token_ids })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config() -> serde_json::Value {
        serde_json::json!({
            "vocab_size": 32,
            "hidden_size": 8,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "rms_norm_eps": 1e-6,
            "hc_count": 2,
            "hc_lowrank": 4,
            "ple_layer_ids": [2],
            "ple_embed_dim": 8,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "split_ngram_parts": 2,
            "eos_token_id": 31,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "partial_rotary_factor": 0.5,
            "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 4,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 6,
            "shared_expert_intermediate_size": 6,
        })
    }

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let mut rnd = [0u8; 4];
        getrandom::fill(&mut rnd).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "droska_cfg_{label}_{}",
            u32::from_le_bytes(rnd)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn rejects_invalid_zero_and_out_of_range_config_dimensions() {
        let cases: &[(&str, serde_json::Value)] = &[
            ("num_attention_heads", serde_json::json!(0)),
            ("num_key_value_heads", serde_json::json!(0)),
            ("linear_conv_kernel_dim", serde_json::json!(1)),
            ("head_dim", serde_json::json!(513)),
            ("partial_rotary_factor", serde_json::json!(1.5)),
            ("ngram_size", serde_json::json!(1)),
            ("eos_token_id", serde_json::json!(32)),
        ];
        for (field, val) in cases {
            let dir = temp_dir(field);
            let mut cfg = base_config();
            cfg[*field] = val.clone();
            fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
            assert!(
                matches!(Qwen4Config::from_dir(&dir), Err(InferError::InvalidConfig(_))),
                "expected InvalidConfig for {field}={val}"
            );
            let _ = fs::remove_dir_all(&dir);
        }

        // Valid config with rotary_dim > head_dim via small head_dim fails cleanly
        let dir = temp_dir("rotary");
        let mut cfg = base_config();
        cfg["head_dim"] = serde_json::json!(2);
        cfg["indexer_head_dim"] = serde_json::json!(8);
        cfg["partial_rotary_factor"] = serde_json::json!(1.0);
        cfg["rope_parameters"]["partial_rotary_factor"] = serde_json::json!(1.0);
        assert!(matches!(Qwen4Config::from_dir(&dir), Err(InferError::Io(_))));
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        assert!(Qwen4Config::from_dir(&dir).is_ok());

        // GenerationConfig rejects empty [] and falls back when key omitted
        let valid_cfg = Qwen4Config::from_dir(&dir).unwrap();
        fs::write(
            dir.join("generation_config.json"),
            serde_json::json!({ "eos_token_id": [] }).to_string(),
        )
        .unwrap();
        assert!(matches!(
            GenerationConfig::from_dir(&dir, &valid_cfg),
            Err(InferError::InvalidConfig(_))
        ));

        fs::write(dir.join("generation_config.json"), "{}").unwrap();
        let gen_cfg = GenerationConfig::from_dir(&dir, &valid_cfg).unwrap();
        assert_eq!(gen_cfg.eos_token_ids, vec![valid_cfg.eos_token_id]);

        let _ = fs::remove_dir_all(&dir);
    }
}
