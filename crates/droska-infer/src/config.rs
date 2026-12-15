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
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub rms_norm_eps: f32,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ple_layer_ids: Vec<usize>,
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
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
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
struct RawTextConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    #[serde(default)]
    layer_types: Option<Vec<LayerType>>,
    #[serde(default = "default_full_attention_interval")]
    full_attention_interval: usize,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    hc_count: usize,
    hc_lowrank: usize,
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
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
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    #[serde(default = "default_norm_topk_prob")]
    norm_topk_prob: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawConfigFile {
    Wrapper { text_config: RawTextConfig },
    Text(RawTextConfig),
}

#[derive(Deserialize)]
struct RawGenerationConfig {
    eos_token_id: EosField,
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
        let layer_types = match raw.layer_types {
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

        if raw.hc_count <= 1 {
            return Err(InferError::InvalidConfig("hc_count must be > 1".into()));
        }
        if !raw.num_attention_heads.is_multiple_of(raw.num_key_value_heads) {
            return Err(InferError::InvalidConfig(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }
        if !raw
            .linear_num_value_heads
            .is_multiple_of(raw.linear_num_key_heads)
        {
            return Err(InferError::InvalidConfig(
                "linear_num_value_heads must be divisible by linear_num_key_heads".into(),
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
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > raw.indexer_head_dim {
            return Err(InferError::InvalidConfig(format!(
                "invalid rotary_dim {rotary_dim} for head_dim {} and indexer_head_dim {}",
                raw.head_dim, raw.indexer_head_dim
            )));
        }
        if raw.num_experts == 0
            || raw.num_experts_per_tok == 0
            || raw.num_experts_per_tok > raw.num_experts
        {
            return Err(InferError::InvalidConfig(
                "num_experts_per_tok must be in 1..=num_experts".into(),
            ));
        }

        Ok(Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            layer_types,
            rms_norm_eps: raw.rms_norm_eps,
            hc_count: raw.hc_count,
            hc_lowrank: raw.hc_lowrank,
            ple_layer_ids,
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
            indexer_n_heads: raw.indexer_n_heads,
            indexer_kv_heads: raw.indexer_kv_heads,
            indexer_head_dim: raw.indexer_head_dim,
            indexer_budget: raw.indexer_budget,
            indexer_compress_ratio: raw.indexer_compress_ratio,
            num_experts: raw.num_experts,
            num_experts_per_tok: raw.num_experts_per_tok,
            moe_intermediate_size: raw.moe_intermediate_size,
            shared_expert_intermediate_size: raw.shared_expert_intermediate_size,
            norm_topk_prob: raw.norm_topk_prob,
        })
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor) as usize
    }

    pub fn has_ple(&self, layer_idx: usize) -> bool {
        self.ple_layer_ids.contains(&(layer_idx + 1))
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
        Ok(Self {
            eos_token_ids: raw.eos_token_id.into_vec(),
        })
    }
}
