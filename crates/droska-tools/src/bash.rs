use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use droska_protocol::{BashArgs, BashOutput, ToolError, ToolErrorCode};

use crate::{map_io_error, resolve_non_empty_path};

pub const DEFAULT_BASH_TIMEOUT_MS: u64 = 30_000;
pub const MAX_BASH_TIMEOUT_MS: u64 = 600_000;
pub const MAX_BASH_STREAM_BYTES: usize = 64 * 1024;

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

fn kill_child_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        const SIGKILL: i32 = 9;
        if let Ok(pid) = i32::try_from(child.id())
            && pid > 0
        {
            // SAFETY: `child` was spawned in its own process group (`process_group(0)`),
            // so `-pid` signals only that process group and `kill` has no memory-safety preconditions.
            unsafe {
                kill(-pid, SIGKILL);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

type StreamBuffer = Arc<Mutex<(Vec<u8>, bool)>>;

fn spawn_pipe_reader(mut reader: impl Read + Send + 'static) -> (StreamBuffer, JoinHandle<()>) {
    let state: StreamBuffer = Arc::new(Mutex::new((Vec::new(), false)));
    let thread_state = Arc::clone(&state);
    let handle = thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let mut guard = thread_state.lock().unwrap();
                    let remaining = MAX_BASH_STREAM_BYTES.saturating_sub(guard.0.len());
                    if remaining > 0 {
                        let copy_len = n.min(remaining);
                        guard.0.extend_from_slice(&chunk[..copy_len]);
                        if copy_len < n {
                            guard.1 = true;
                        }
                    } else {
                        guard.1 = true;
                    }
                }
            }
        }
    });
    (state, handle)
}

fn snapshot_stream(state: &StreamBuffer) -> (String, bool) {
    let guard = state.lock().unwrap();
    (
        String::from_utf8_lossy(&guard.0).into_owned(),
        guard.1,
    )
}

pub(crate) struct CommandRun {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub timed_out: bool,
}

pub(crate) fn run_command_with_timeout(
    cmd: &mut Command,
    timeout_ms: u64,
    spawn_label: &str,
) -> Result<CommandRun, ToolError> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to spawn {spawn_label}: {err}"),
    })?;

    let (stdout_buf, stdout_handle) = spawn_pipe_reader(child.stdout.take().expect("piped stdout"));
    let (stderr_buf, stderr_handle) = spawn_pipe_reader(child.stderr.take().expect("piped stderr"));

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                let (stdout, out_trunc) = snapshot_stream(&stdout_buf);
                let (stderr, err_trunc) = snapshot_stream(&stderr_buf);
                return Ok(CommandRun {
                    exit_code: status.code().unwrap_or(-1),
                    stdout,
                    stderr,
                    truncated: out_trunc || err_trunc,
                    timed_out: false,
                });
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_child_tree(&mut child);
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    let (stdout, out_trunc) = snapshot_stream(&stdout_buf);
                    let (stderr, err_trunc) = snapshot_stream(&stderr_buf);
                    return Ok(CommandRun {
                        exit_code: -1,
                        stdout,
                        stderr,
                        truncated: out_trunc || err_trunc,
                        timed_out: true,
                    });
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(err) => {
                kill_child_tree(&mut child);
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(ToolError {
                    code: ToolErrorCode::IoError,
                    message: format!("failed waiting on {spawn_label} child: {err}"),
                });
            }
        }
    }
}

/// Executes a single `bash -c` invocation inside `args.cwd` with bounded output and timeout.
pub(crate) fn run_bash(args: &BashArgs) -> Result<BashOutput, ToolError> {
    if args.command.trim().is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "command must not be empty".to_owned(),
        });
    }
    if args.timeout_ms == 0 || args.timeout_ms > MAX_BASH_TIMEOUT_MS {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("timeout_ms must be between 1 and {MAX_BASH_TIMEOUT_MS}"),
        });
    }

    let cwd = resolve_non_empty_path(&args.cwd)?;
    let meta = std::fs::metadata(&cwd).map_err(|err| map_io_error(err, &cwd))?;
    if !meta.is_dir() {
        return Err(ToolError {
            code: ToolErrorCode::NotADirectory,
            message: format!("{} is not a directory", cwd.display()),
        });
    }

    let mut cmd = Command::new("bash");
    cmd.arg("-c").arg(&args.command).current_dir(&cwd);
    let run = run_command_with_timeout(&mut cmd, args.timeout_ms, "bash")?;
    Ok(BashOutput {
        exit_code: run.exit_code,
        stdout: run.stdout,
        stderr: run.stderr,
        truncated: run.truncated,
        timed_out: run.timed_out,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "droska-bash-{prefix}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn captures_stdout_stderr_cwd_and_exit_codes() {
        let dir = TempDir::new("ok");
        let cwd = dir.path.to_string_lossy().into_owned();

        let ok = run_bash(&BashArgs {
            command: "pwd; echo out; echo err >&2".to_owned(),
            cwd: cwd.clone(),
            timeout_ms: DEFAULT_BASH_TIMEOUT_MS,
        })
        .unwrap();
        assert_eq!(ok.exit_code, 0);
        assert!(!ok.timed_out);
        assert!(!ok.truncated);
        assert!(ok.stdout.contains(&cwd));
        assert!(ok.stdout.contains("out\n"));
        assert_eq!(ok.stderr, "err\n");

        let fail = run_bash(&BashArgs {
            command: "echo fail_msg >&2; exit 7".to_owned(),
            cwd,
            timeout_ms: DEFAULT_BASH_TIMEOUT_MS,
        })
        .unwrap();
        assert_eq!(fail.exit_code, 7);
        assert!(!fail.timed_out);
        assert_eq!(fail.stderr, "fail_msg\n");
    }

    #[test]
    fn validates_inputs_and_cwd() {
        let dir = TempDir::new("invalid");
        let file = dir.path.join("file.txt");
        fs::write(&file, "x").unwrap();

        let empty_cmd = run_bash(&BashArgs {
            command: "   ".to_owned(),
            cwd: dir.path.to_string_lossy().into_owned(),
            timeout_ms: 1000,
        })
        .unwrap_err();
        assert_eq!(empty_cmd.code, ToolErrorCode::InvalidInput);

        let zero_timeout = run_bash(&BashArgs {
            command: "echo hi".to_owned(),
            cwd: dir.path.to_string_lossy().into_owned(),
            timeout_ms: 0,
        })
        .unwrap_err();
        assert_eq!(zero_timeout.code, ToolErrorCode::InvalidInput);

        let huge_timeout = run_bash(&BashArgs {
            command: "echo hi".to_owned(),
            cwd: dir.path.to_string_lossy().into_owned(),
            timeout_ms: MAX_BASH_TIMEOUT_MS + 1,
        })
        .unwrap_err();
        assert_eq!(huge_timeout.code, ToolErrorCode::InvalidInput);

        let missing = run_bash(&BashArgs {
            command: "echo hi".to_owned(),
            cwd: dir.path.join("nope").to_string_lossy().into_owned(),
            timeout_ms: 1000,
        })
        .unwrap_err();
        assert_eq!(missing.code, ToolErrorCode::NotFound);

        let not_dir = run_bash(&BashArgs {
            command: "echo hi".to_owned(),
            cwd: file.to_string_lossy().into_owned(),
            timeout_ms: 1000,
        })
        .unwrap_err();
        assert_eq!(not_dir.code, ToolErrorCode::NotADirectory);
    }

    #[test]
    fn truncates_large_output() {
        let dir = TempDir::new("trunc");
        let out = run_bash(&BashArgs {
            command: "head -c 80000 /dev/zero | tr '\\0' 'a'".to_owned(),
            cwd: dir.path.to_string_lossy().into_owned(),
            timeout_ms: DEFAULT_BASH_TIMEOUT_MS,
        })
        .unwrap();
        assert_eq!(out.exit_code, 0);
        assert!(!out.timed_out);
        assert!(out.truncated);
        assert_eq!(out.stdout.len(), MAX_BASH_STREAM_BYTES);
    }

    #[test]
    fn kills_timed_out_command() {
        let dir = TempDir::new("timeout");
        let out = run_bash(&BashArgs {
            command: "echo start; while true; do :; done".to_owned(),
            cwd: dir.path.to_string_lossy().into_owned(),
            timeout_ms: 80,
        })
        .unwrap();
        assert!(out.timed_out);
        assert_eq!(out.exit_code, -1);
    }

    #[cfg(unix)]
    #[test]
    fn kills_child_process_tree_without_external_kill_binary() {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c").arg("/bin/sleep 30").env("PATH", "");
        let started = Instant::now();
        let run = run_command_with_timeout(&mut cmd, 100, "sh-sleep").unwrap();
        let elapsed = started.elapsed();
        assert!(run.timed_out);
        assert_eq!(run.exit_code, -1);
        assert!(
            elapsed < Duration::from_secs(3),
            "expected grandchild holding stdio pipes to be killed promptly, took {elapsed:?}"
        );
    }
}
