use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use droska_infer_proto::serve::{ClientRequest, ServerEvent};

use crate::error::AgentError;

const INFER_BIN_NAME: &str = "droska-infer";
const STARTUP_TIMEOUT: Duration = Duration::from_secs(300);
const READY_POLL_INTERVAL: Duration = Duration::from_millis(50);
const PING_IO_TIMEOUT: Duration = Duration::from_secs(1);
const MAX_STDERR_BYTES: u64 = 64 * 1024;

static NEXT_SOCKET_SEQ: AtomicU64 = AtomicU64::new(0);

struct RunningInfer {
    child: Child,
    socket_path: PathBuf,
    listen_addr: String,
}

impl Drop for RunningInfer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

/// Thread-safe lazy supervisor sharing one `droska-infer serve` subprocess across agents.
pub struct SharedQwen4 {
    model_dir: Option<PathBuf>,
    init_lock: Mutex<()>,
    running: OnceLock<RunningInfer>,
}

impl SharedQwen4 {
    pub fn new(model_dir: Option<PathBuf>) -> Self {
        Self {
            model_dir,
            init_lock: Mutex::new(()),
            running: OnceLock::new(),
        }
    }

    pub fn get_or_start(&self) -> Result<&str, AgentError> {
        if let Some(running) = self.running.get() {
            return Ok(&running.listen_addr);
        }
        let _guard = self.init_lock.lock().map_err(|_| {
            AgentError::Io(std::io::Error::other("Qwen4 init lock poisoned"))
        })?;
        if let Some(running) = self.running.get() {
            return Ok(&running.listen_addr);
        }
        let binary = resolve_infer_binary(std::env::current_exe().ok().as_deref());
        let socket_path = next_socket_path();
        let running = start_infer_server(
            &binary,
            self.model_dir.as_deref(),
            &socket_path,
            STARTUP_TIMEOUT,
        )?;
        let _ = self.running.set(running);
        Ok(&self
            .running
            .get()
            .expect("SharedQwen4 must be initialized")
            .listen_addr)
    }
}

fn next_socket_path() -> PathBuf {
    let seq = NEXT_SOCKET_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("droska-infer-{}-{seq}.sock", std::process::id()))
}

fn resolve_infer_binary(current_exe: Option<&Path>) -> PathBuf {
    let candidates = current_exe
        .and_then(Path::parent)
        .map(|exe_dir| {
            [
                exe_dir.join(INFER_BIN_NAME),
                exe_dir.join("..").join("release").join(INFER_BIN_NAME),
                exe_dir
                    .join("..")
                    .join("..")
                    .join("release")
                    .join(INFER_BIN_NAME),
            ]
        })
        .into_iter()
        .flatten();
    for candidate in candidates {
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from(INFER_BIN_NAME)
}

fn spawn_stderr_reader(mut stderr: impl Read + Send + 'static) -> JoinHandle<String> {
    thread::spawn(move || {
        let mut captured = Vec::new();
        let _ = stderr
            .by_ref()
            .take(MAX_STDERR_BYTES)
            .read_to_end(&mut captured);
        // Keep draining so the child can never deadlock on a full stderr pipe.
        let _ = std::io::copy(&mut stderr, &mut std::io::sink());
        String::from_utf8_lossy(&captured).trim().to_owned()
    })
}

fn start_infer_server(
    binary: &Path,
    model_dir: Option<&Path>,
    socket_path: &Path,
    timeout: Duration,
) -> Result<RunningInfer, AgentError> {
    let mut cmd = Command::new(binary);
    let listen_addr = format!("unix:{}", socket_path.display());
    cmd.args(["serve", "--listen", &listen_addr]);
    if let Some(dir) = model_dir {
        cmd.arg("--model-dir").arg(dir);
    }
    spawn_and_wait_ready(cmd, binary, socket_path, timeout)
}

fn spawn_and_wait_ready(
    mut cmd: Command,
    binary: &Path,
    socket_path: &Path,
    timeout: Duration,
) -> Result<RunningInfer, AgentError> {
    #[cfg(not(unix))]
    {
        let _ = (&mut cmd, binary, socket_path, timeout);
        return Err(AgentError::ContractViolation(
            "local droska-infer supervision requires Unix domain sockets".to_owned(),
        ));
    }

    #[cfg(unix)]
    {
        if socket_path.symlink_metadata().is_ok() {
            std::fs::remove_file(socket_path)?;
        }

        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                AgentError::ContractViolation(format!(
                    "failed to spawn '{}' ({err}); build it with `cargo build --release -p droska-infer` or ensure `{INFER_BIN_NAME}` is on PATH",
                    binary.display()
                ))
            } else {
                AgentError::Io(err)
            }
        })?;
        let stderr = child.stderr.take().expect("stderr was piped");
        let stderr_handle = spawn_stderr_reader(stderr);

        let running = RunningInfer {
            child,
            socket_path: socket_path.to_path_buf(),
            listen_addr: format!("unix:{}", socket_path.display()),
        };

        let mut running = running;
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = running.child.try_wait()? {
                drop(running);
                let stderr_text = stderr_handle.join().unwrap_or_default();
                let detail = if stderr_text.is_empty() {
                    String::new()
                } else {
                    format!(": {stderr_text}")
                };
                return Err(AgentError::ContractViolation(format!(
                    "`{}` exited early with {status}{detail}",
                    binary.display()
                )));
            }

            match ping_unix_socket(&running.socket_path) {
                Ok(true) => return Ok(running),
                Ok(false) => {}
                Err(msg) => {
                    drop(running);
                    let stderr_text = stderr_handle.join().unwrap_or_default();
                    let detail = if stderr_text.is_empty() {
                        String::new()
                    } else {
                        format!(" (stderr: {stderr_text})")
                    };
                    return Err(AgentError::ContractViolation(format!(
                        "`{}` failed readiness ping: {msg}{detail}",
                        binary.display()
                    )));
                }
            }

            if Instant::now() >= deadline {
                drop(running);
                let stderr_text = stderr_handle.join().unwrap_or_default();
                let detail = if stderr_text.is_empty() {
                    String::new()
                } else {
                    format!(" (stderr: {stderr_text})")
                };
                return Err(AgentError::ContractViolation(format!(
                    "timed out after {}ms waiting for `{}` at unix:{}{detail}",
                    timeout.as_millis(),
                    binary.display(),
                    socket_path.display()
                )));
            }

            thread::sleep(READY_POLL_INTERVAL);
        }
    }
}

#[cfg(unix)]
fn ping_unix_socket(socket_path: &Path) -> Result<bool, String> {
    use std::io::ErrorKind;
    use std::os::unix::net::UnixStream;

    let mut stream = match UnixStream::connect(socket_path) {
        Ok(s) => s,
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::NotFound
                    | ErrorKind::ConnectionRefused
                    | ErrorKind::ConnectionReset
                    | ErrorKind::WouldBlock
                    | ErrorKind::TimedOut
            ) =>
        {
            return Ok(false);
        }
        Err(err) => return Err(format!("connect failed: {err}")),
    };
    let _ = stream.set_read_timeout(Some(PING_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(PING_IO_TIMEOUT));

    let payload = serde_json::to_string(&ClientRequest::Ping).expect("Ping serializes");
    if let Err(err) = stream
        .write_all(payload.as_bytes())
        .and_then(|()| stream.write_all(b"\n"))
        .and_then(|()| stream.flush())
    {
        if matches!(
            err.kind(),
            ErrorKind::BrokenPipe
                | ErrorKind::ConnectionReset
                | ErrorKind::WouldBlock
                | ErrorKind::TimedOut
        ) {
            return Ok(false);
        }
        return Err(format!("write failed: {err}"));
    }

    let mut line = String::new();
    match BufReader::new(stream).read_line(&mut line) {
        Ok(0) => return Ok(false),
        Ok(_) => {}
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::UnexpectedEof
                    | ErrorKind::ConnectionReset
                    | ErrorKind::WouldBlock
                    | ErrorKind::TimedOut
            ) =>
        {
            return Ok(false);
        }
        Err(err) => return Err(format!("read failed: {err}")),
    }

    let event: ServerEvent = serde_json::from_str(line.trim())
        .map_err(|err| format!("invalid event JSON during Ping: {err}"))?;
    match event {
        ServerEvent::Pong { .. } => Ok(true),
        ServerEvent::Error { message } => Err(format!("server error: {message}")),
        other => Err(format!("unexpected event in response to Ping: {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::net::UnixListener;

    use super::*;

    fn temp_test_dir(label: &str) -> PathBuf {
        let seq = NEXT_SOCKET_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-shared-model-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_infer_binary_follows_exact_precedence() {
        let root = temp_test_dir("lookup");
        let target = root.join("target");
        let debug_dir = target.join("debug");
        let deps_dir = debug_dir.join("deps");
        let release_dir = target.join("release");
        fs::create_dir_all(&deps_dir).unwrap();
        fs::create_dir_all(&release_dir).unwrap();

        let exe_in_deps = deps_dir.join("my-test");
        let exe_in_debug = debug_dir.join("droska-server");
        let sibling_bin = debug_dir.join(INFER_BIN_NAME);
        let release_bin = release_dir.join(INFER_BIN_NAME);

        // 4. None present -> PATH fallback.
        assert_eq!(resolve_infer_binary(None), PathBuf::from(INFER_BIN_NAME));
        assert_eq!(
            resolve_infer_binary(Some(&exe_in_deps)),
            PathBuf::from(INFER_BIN_NAME)
        );

        // 3. exe_dir/../../release/droska-infer.
        fs::write(&release_bin, "").unwrap();
        assert_eq!(
            resolve_infer_binary(Some(&exe_in_deps)),
            deps_dir.join("..").join("..").join("release").join(INFER_BIN_NAME)
        );
        assert_eq!(
            fs::canonicalize(resolve_infer_binary(Some(&exe_in_deps))).unwrap(),
            fs::canonicalize(&release_bin).unwrap()
        );

        // 2. exe_dir/../release/droska-infer (from target/debug/droska-server).
        assert_eq!(
            resolve_infer_binary(Some(&exe_in_debug)),
            debug_dir.join("..").join("release").join(INFER_BIN_NAME)
        );
        assert_eq!(
            fs::canonicalize(resolve_infer_binary(Some(&exe_in_debug))).unwrap(),
            fs::canonicalize(&release_bin).unwrap()
        );

        // Verify ../release beats ../../release when both exist.
        let nested_release_dir = root.join("nested").join("release");
        let nested_bin = nested_release_dir.join(INFER_BIN_NAME);
        let nested_exe = root.join("nested").join("debug").join("bin");
        fs::create_dir_all(&nested_release_dir).unwrap();
        fs::create_dir_all(nested_exe.parent().unwrap()).unwrap();
        fs::write(&nested_bin, "").unwrap();
        assert_eq!(
            fs::canonicalize(resolve_infer_binary(Some(&nested_exe))).unwrap(),
            fs::canonicalize(&nested_bin).unwrap()
        );

        // 1. exe_dir/droska-infer beats ../release/droska-infer.
        fs::write(&sibling_bin, "").unwrap();
        assert_eq!(resolve_infer_binary(Some(&exe_in_debug)), sibling_bin);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn start_infer_server_reports_missing_binary_with_build_hint() {
        let dir = temp_test_dir("missing-bin");
        let sock = dir.join("missing.sock");
        let err = start_infer_server(
            &dir.join("nonexistent-droska-infer"),
            None,
            &sock,
            Duration::from_secs(1),
        )
        .err()
        .expect("missing binary must fail");
        let msg = err.to_string();
        assert!(msg.contains("cargo build --release -p droska-infer"), "{msg}");
        assert!(!sock.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn early_exit_reports_stderr_immediately_and_removes_socket() {
        let dir = temp_test_dir("early-exit");
        let sock = dir.join("early.sock");
        let mut cmd = Command::new("/bin/sh");
        cmd.args([
            "-c",
            "touch \"$1\"; echo boom >&2; exit 2",
            "sh",
            sock.to_str().unwrap(),
        ]);

        let started = Instant::now();
        let err = spawn_and_wait_ready(cmd, Path::new("/bin/sh"), &sock, Duration::from_secs(10))
            .err()
            .expect("early exit must fail");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "early exit should fail promptly"
        );
        let msg = err.to_string();
        assert!(msg.contains("boom"), "expected stderr in error: {msg}");
        assert!(msg.contains("2"), "expected exit code in error: {msg}");
        assert!(!sock.exists(), "socket file should be removed on failure");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn timeout_kills_child_and_removes_socket() {
        let dir = temp_test_dir("timeout");
        let sock = dir.join("slow.sock");
        let mut cmd = Command::new("/bin/sh");
        cmd.args([
            "-c",
            "touch \"$1\"; echo loading >&2; exec sleep 60",
            "sh",
            sock.to_str().unwrap(),
        ]);

        let err = spawn_and_wait_ready(
            cmd,
            Path::new("/bin/sh"),
            &sock,
            Duration::from_millis(250),
        )
        .err()
        .expect("timeout must fail");
        let msg = err.to_string();
        assert!(msg.contains("timed out"), "{msg}");
        assert!(msg.contains("loading"), "expected stderr in error: {msg}");
        assert!(!sock.exists(), "socket file should be removed on timeout");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn drop_kills_child_and_removes_socket() {
        let dir = temp_test_dir("drop");
        let sock = dir.join("live.sock");
        fs::write(&sock, "").unwrap();
        let child = Command::new("/bin/sh")
            .args(["-c", "exec sleep 60"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id();
        let running = RunningInfer {
            child,
            socket_path: sock.clone(),
            listen_addr: format!("unix:{}", sock.display()),
        };
        drop(running);
        assert!(!sock.exists(), "Drop must remove socket file");
        assert!(
            !Path::new(&format!("/proc/{pid}")).exists(),
            "Drop must kill and reap child process {pid}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ping_unix_socket_accepts_pong_and_rejects_error() {
        let dir = temp_test_dir("ping");
        let sock = dir.join("ping.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let server = thread::spawn(move || {
            for event in [
                ServerEvent::Pong { max_slots: 2 },
                ServerEvent::Error {
                    message: "bad ping".to_owned(),
                },
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut line = String::new();
                BufReader::new(stream.try_clone().unwrap())
                    .read_line(&mut line)
                    .unwrap();
                let req: ClientRequest = serde_json::from_str(line.trim()).unwrap();
                assert!(matches!(req, ClientRequest::Ping));
                let encoded = serde_json::to_string(&event).unwrap();
                stream.write_all(encoded.as_bytes()).unwrap();
                stream.write_all(b"\n").unwrap();
                stream.flush().unwrap();
            }
        });

        assert_eq!(ping_unix_socket(&sock), Ok(true));
        let err = ping_unix_socket(&sock).unwrap_err();
        assert!(err.contains("bad ping"), "{err}");
        server.join().unwrap();

        let _ = fs::remove_dir_all(&dir);
    }
}
