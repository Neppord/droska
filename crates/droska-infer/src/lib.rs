pub mod autograd;
pub mod config;
pub mod error;
pub mod generate;
pub mod hebbian;
pub mod lmhead_topk;
pub mod lora;
pub mod merge;
pub mod model;
pub mod mtp;
pub mod opd;
pub mod ops;
pub mod pool;
pub mod quant;
pub mod safetensors;
pub mod serve;
pub mod tokenizer;
pub mod train;
#[cfg(feature = "vulkan")]
pub mod vulkan;
pub mod w8_cache;

use std::env;
use std::fs;
use std::path::PathBuf;

use crate::error::InferError;

/// Default Hugging Face model repository targeted by `droska-infer`.
pub const DEFAULT_MODEL_REPO: &str = "Qwen/Qwen4-35B-A3B";

/// Resolve the local Hugging Face snapshot directory for `repo_id` (`owner/name`) using `refs/main`.
pub fn resolve_hf_snapshot(repo_id: &str) -> Result<PathBuf, InferError> {
    let cache_root = match env::var_os("HF_HOME") {
        Some(path) if !path.is_empty() => PathBuf::from(path),
        _ => {
            let home = env::var_os("HOME").ok_or_else(|| {
                InferError::InvalidConfig("neither HF_HOME nor HOME is set".into())
            })?;
            PathBuf::from(home).join(".cache").join("huggingface")
        }
    };

    let model_dir_name = format!("models--{}", repo_id.replace('/', "--"));
    let model_dir = cache_root.join("hub").join(model_dir_name);
    let ref_path = model_dir.join("refs").join("main");
    let revision = fs::read_to_string(&ref_path).map_err(|err| {
        InferError::InvalidConfig(format!(
            "cannot read HF ref {}: {err}",
            ref_path.display()
        ))
    })?;
    let snapshot_dir = model_dir.join("snapshots").join(revision.trim());
    if !snapshot_dir.is_dir() {
        return Err(InferError::InvalidConfig(format!(
            "HF snapshot directory missing: {}",
            snapshot_dir.display()
        )));
    }
    Ok(snapshot_dir)
}
