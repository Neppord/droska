use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, ThreadId};

use droska_protocol::{ToolError, ToolErrorCode};

const LOCK_FILE_NAME: &str = "droska.lock";

struct LockState {
    owner: Option<ThreadId>,
    depth: usize,
    file: Option<File>,
}

struct ReentrantRepoLock {
    state: Mutex<LockState>,
    cv: Condvar,
}

impl ReentrantRepoLock {
    fn new() -> Self {
        Self {
            state: Mutex::new(LockState {
                owner: None,
                depth: 0,
                file: None,
            }),
            cv: Condvar::new(),
        }
    }
}

fn lock_table() -> &'static Mutex<HashMap<PathBuf, Arc<ReentrantRepoLock>>> {
    static TABLE: OnceLock<Mutex<HashMap<PathBuf, Arc<ReentrantRepoLock>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn resolve_git_common_dir(path: &Path) -> Result<PathBuf, ToolError> {
    let output = Command::new("git")
        .arg("-C")
        .arg(path)
        .args(["rev-parse", "--git-common-dir"])
        .output()
        .map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to execute git rev-parse --git-common-dir: {err}"),
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!(
                "{} is not inside a git repository: {}",
                path.display(),
                stderr.trim()
            ),
        });
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    let trimmed = raw.trim();
    let candidate = Path::new(trimmed);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        path.join(candidate)
    };
    std::fs::canonicalize(&joined).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!(
            "failed to canonicalize git common dir '{}': {err}",
            joined.display()
        ),
    })
}

/// RAII guard holding both the in-process reentrant mutex and OS flock on `<git-common-dir>/droska.lock`.
pub struct RepoLockGuard {
    lock: Arc<ReentrantRepoLock>,
}

impl Drop for RepoLockGuard {
    fn drop(&mut self) {
        let mut state = self.lock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.depth -= 1;
        if state.depth == 0 {
            let _file = state.file.take();
            state.owner = None;
            self.lock.cv.notify_one();
        }
    }
}

/// Acquire a thread-reentrant, cross-process exclusive lock for the git repository containing `path`.
pub fn lock_repo(path: &Path) -> Result<RepoLockGuard, ToolError> {
    let common_dir = resolve_git_common_dir(path)?;
    let entry = {
        let mut table = lock_table().lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            table
                .entry(common_dir.clone())
                .or_insert_with(|| Arc::new(ReentrantRepoLock::new())),
        )
    };

    let current = thread::current().id();
    let acquire_os_lock = {
        let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.owner.is_some() && state.owner != Some(current) {
            state = entry.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if state.depth == 0 {
            state.owner = Some(current);
            state.depth = 1;
            true
        } else {
            state.depth += 1;
            false
        }
    };

    if acquire_os_lock {
        let lock_path = common_dir.join(LOCK_FILE_NAME);
        let os_res = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .and_then(|file| file.lock().map(|()| file));
        match os_res {
            Ok(file) => {
                let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
                state.file = Some(file);
            }
            Err(err) => {
                let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
                state.owner = None;
                state.depth = 0;
                entry.cv.notify_all();
                return Err(ToolError {
                    code: ToolErrorCode::IoError,
                    message: format!("failed to lock {}: {err}", lock_path.display()),
                });
            }
        }
    }

    Ok(RepoLockGuard { lock: entry })
}

/// Acquire the repository lock if `path` is inside a git repository; return `None` otherwise.
pub fn try_lock_repo_if_git(path: &Path) -> Option<RepoLockGuard> {
    lock_repo(path).ok()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn reentrant_and_mutually_exclusive_across_threads() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-repo-lock-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let status = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["init", "-q"])
            .status()
            .unwrap();
        assert!(status.success());

        // Same-thread reentrancy must not deadlock.
        let g1 = lock_repo(&dir).unwrap();
        let g2 = lock_repo(&dir).unwrap();
        drop(g2);
        drop(g1);

        // Multi-thread mutual exclusion.
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let dir_c = dir.clone();
            let active_c = Arc::clone(&active);
            let max_c = Arc::clone(&max_active);
            handles.push(thread::spawn(move || {
                for _ in 0..5 {
                    let _g = lock_repo(&dir_c).unwrap();
                    let cur = active_c.fetch_add(1, Ordering::SeqCst) + 1;
                    max_c.fetch_max(cur, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(5));
                    active_c.fetch_sub(1, Ordering::SeqCst);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(max_active.load(Ordering::SeqCst), 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
