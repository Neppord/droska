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

#[cfg(test)]
pub(crate) mod test_tmp {
    use std::fs;
    use std::ops::Deref;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_SEQ: AtomicU64 = AtomicU64::new(0);

    pub(crate) struct TestTempDir(PathBuf);

    fn base_root() -> PathBuf {
        if let Some(dir) = std::env::var_os("CARGO_TARGET_TMPDIR").filter(|v| !v.is_empty()) {
            return PathBuf::from(dir);
        }
        if let Some(dir) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
            return PathBuf::from(dir).join("test-tmp");
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp")
    }

    impl TestTempDir {
        pub(crate) fn new(label: &str) -> Self {
            let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = base_root().join(format!("{label}_{}_{seq}", std::process::id()));
            fs::create_dir_all(&dir).unwrap_or_else(|err| {
                panic!("failed to create test temp dir {}: {err}", dir.display())
            });
            Self(dir)
        }

        #[allow(dead_code)]
        pub(crate) fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Deref for TestTempDir {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl AsRef<Path> for TestTempDir {
        fn as_ref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            if fs::remove_dir_all(&self.0).is_ok() {
                return;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o700));
                if let Ok(entries) = fs::read_dir(&self.0) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if let Ok(meta) = fs::symlink_metadata(&p)
                            && meta.is_dir()
                        {
                            let _ = fs::set_permissions(&p, fs::Permissions::from_mode(0o700));
                        }
                    }
                }
                let _ = fs::remove_dir_all(&self.0);
            }
        }
    }
}
