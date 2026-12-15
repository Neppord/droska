use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use droska_infer::model::Qwen4Model;
use droska_infer::tokenizer::Qwen4Tokenizer;
use droska_infer::{DEFAULT_MODEL_REPO, resolve_hf_snapshot};

use crate::error::AgentError;

/// Thread-safe lazy loader sharing one Qwen4 tokenizer + model across Wizard and Reviewer agents.
pub struct SharedQwen4 {
    model_dir: Option<PathBuf>,
    init_lock: Mutex<()>,
    loaded: OnceLock<(Qwen4Tokenizer, Qwen4Model)>,
}

impl SharedQwen4 {
    pub fn new(model_dir: Option<PathBuf>) -> Self {
        Self {
            model_dir,
            init_lock: Mutex::new(()),
            loaded: OnceLock::new(),
        }
    }

    pub fn get_or_load(&self) -> Result<&(Qwen4Tokenizer, Qwen4Model), AgentError> {
        if let Some(pair) = self.loaded.get() {
            return Ok(pair);
        }
        let _guard = self.init_lock.lock().map_err(|_| {
            AgentError::Io(std::io::Error::other("Qwen4 init lock poisoned".to_owned()))
        })?;
        if let Some(pair) = self.loaded.get() {
            return Ok(pair);
        }
        let resolved_dir = match &self.model_dir {
            Some(dir) => dir.clone(),
            None => resolve_hf_snapshot(DEFAULT_MODEL_REPO)?,
        };
        let tokenizer = Qwen4Tokenizer::load(&resolved_dir)?;
        let model = Qwen4Model::load(&resolved_dir)?;
        let _ = self.loaded.set((tokenizer, model));
        Ok(self.loaded.get().expect("SharedQwen4 must be initialized"))
    }
}
