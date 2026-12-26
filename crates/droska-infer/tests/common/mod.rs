use std::fs;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_SEQ: AtomicU64 = AtomicU64::new(0);

pub struct TestTempDir(PathBuf);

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
    pub fn new(label: &str) -> Self {
        let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base_root().join(format!("{label}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir).unwrap_or_else(|err| {
            panic!("failed to create test temp dir {}: {err}", dir.display())
        });
        Self(dir)
    }

    #[allow(dead_code)]
    pub fn path(&self) -> &Path {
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

/// Tiny RAM-backed directory used strictly for Unix domain socket paths so `sun_path`
/// stays under Linux's 108-byte limit even in deep worktrees.
#[allow(dead_code)]
pub struct TempSocketDir(PathBuf);

#[allow(dead_code)]
impl TempSocketDir {
    pub fn new(label: &str) -> Self {
        let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ds_{label}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir).unwrap_or_else(|err| {
            panic!("failed to create socket temp dir {}: {err}", dir.display())
        });
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Deref for TempSocketDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempSocketDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempSocketDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
