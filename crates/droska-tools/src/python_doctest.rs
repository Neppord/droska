use std::process::Command;

use droska_protocol::{PythonRunDoctestsArgs, PythonRunDoctestsOutput, ToolError, ToolErrorCode};
use serde::Deserialize;

use crate::{bash, map_io_error, resolve_non_empty_path};

pub const DEFAULT_DOCTEST_TIMEOUT_MS: u64 = 15_000;
pub const MAX_DOCTEST_OUTPUT_BYTES: usize = 16 * 1024;

const DOCTEST_DRIVER: &str = r#"
import contextlib
import doctest
import importlib.util
import io
import json
import os
import sys
import traceback

target_path = sys.argv[1]
verbose = sys.argv[2] == "1"
max_bytes = int(sys.argv[3])

target_dir = os.path.dirname(os.path.abspath(target_path))
if target_dir and target_dir not in sys.path:
    sys.path.insert(0, target_dir)

stem = os.path.splitext(os.path.basename(target_path))[0]
mod_name = stem if (stem.isidentifier() and stem not in sys.modules) else "_droska_doctest_target"
buf = io.StringIO()
attempted = 0
failed = 0
load_error = None
try:
    spec = importlib.util.spec_from_file_location(mod_name, target_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module spec from {target_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        spec.loader.exec_module(mod)
        res = doctest.testmod(mod, name=mod_name, verbose=verbose)
    attempted = res.attempted
    failed = res.failed
except BaseException:
    load_error = traceback.format_exc()
    buf.write(load_error)

raw_out = buf.getvalue()
encoded = raw_out.encode("utf-8")
truncated = len(encoded) > max_bytes
out_text = encoded[:max_bytes].decode("utf-8", errors="ignore") if truncated else raw_out
print(json.dumps({
    "attempted": attempted,
    "failed": failed,
    "output": out_text,
    "truncated": truncated,
    "load_error": load_error is not None,
}))
"#;

#[derive(Deserialize)]
struct DoctestJson {
    attempted: usize,
    failed: usize,
    output: String,
    truncated: bool,
    load_error: bool,
}

/// Runs Python doctests in `args.path` without writing `__pycache__` or `.pyc` files.
pub(crate) fn run_doctests(
    args: &PythonRunDoctestsArgs,
) -> Result<PythonRunDoctestsOutput, ToolError> {
    run_doctests_with_timeout(args, DEFAULT_DOCTEST_TIMEOUT_MS)
}

pub(crate) fn run_doctests_with_timeout(
    args: &PythonRunDoctestsArgs,
    timeout_ms: u64,
) -> Result<PythonRunDoctestsOutput, ToolError> {
    let path = resolve_non_empty_path(&args.path)?;
    let meta = std::fs::metadata(&path).map_err(|err| map_io_error(err, &path))?;
    if !meta.is_file() {
        return Err(ToolError {
            code: ToolErrorCode::NotAFile,
            message: format!("{} is not a file", path.display()),
        });
    }
    let abs_path = std::fs::canonicalize(&path).map_err(|err| map_io_error(err, &path))?;

    let mut cmd = Command::new("python3");
    cmd.arg("-B")
        .arg("-c")
        .arg(DOCTEST_DRIVER)
        .arg(&abs_path)
        .arg(if args.verbose { "1" } else { "0" })
        .arg(MAX_DOCTEST_OUTPUT_BYTES.to_string())
        .env("PYTHONDONTWRITEBYTECODE", "1");
    if let Some(parent) = abs_path.parent()
        && !parent.as_os_str().is_empty()
        && parent.is_dir()
    {
        cmd.current_dir(parent);
    }

    let run = bash::run_command_with_timeout(&mut cmd, timeout_ms, "python3")?;
    if run.timed_out {
        return Ok(PythonRunDoctestsOutput {
            path: args.path.clone(),
            success: false,
            attempted: 0,
            failed: 0,
            output: format!("doctests timed out after {timeout_ms}ms"),
            truncated: run.truncated,
            timed_out: true,
        });
    }

    if let Ok(parsed) = serde_json::from_str::<DoctestJson>(run.stdout.trim()) {
        return Ok(PythonRunDoctestsOutput {
            path: args.path.clone(),
            success: !parsed.load_error && parsed.failed == 0 && run.exit_code == 0,
            attempted: parsed.attempted,
            failed: parsed.failed,
            output: parsed.output,
            truncated: parsed.truncated || run.truncated,
            timed_out: false,
        });
    }

    let mut combined = String::new();
    if !run.stdout.is_empty() {
        combined.push_str(&run.stdout);
    }
    if !run.stderr.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(&run.stderr);
    }
    Ok(PythonRunDoctestsOutput {
        path: args.path.clone(),
        success: false,
        attempted: 0,
        failed: 0,
        output: combined,
        truncated: run.truncated,
        timed_out: false,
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
                "droska-doctest-{prefix}-{}-{id}",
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
    fn passing_doctests_quiet_and_verbose_leave_no_pycache() {
        let dir = TempDir::new("pass");
        let file = dir.path.join("sample.py");
        fs::write(
            &file,
            "def add(a: int, b: int) -> int:\n\
             \x20\x20\x20\x20\"\"\"\n\
             \x20\x20\x20\x20>>> add(1, 2)\n\
             \x20\x20\x20\x203\n\
             \x20\x20\x20\x20>>> add(-1, 1)\n\
             \x20\x20\x20\x200\n\
             \x20\x20\x20\x20\"\"\"\n\
             \x20\x20\x20\x20return a + b\n",
        )
        .unwrap();

        let quiet = run_doctests(&PythonRunDoctestsArgs {
            path: file.to_string_lossy().into_owned(),
            verbose: false,
        })
        .unwrap();
        assert!(quiet.success);
        assert_eq!(quiet.attempted, 2);
        assert_eq!(quiet.failed, 0);
        assert!(quiet.output.is_empty());
        assert!(!quiet.truncated);
        assert!(!quiet.timed_out);
        assert!(!dir.path.join("__pycache__").exists());

        let verbose = run_doctests(&PythonRunDoctestsArgs {
            path: file.to_string_lossy().into_owned(),
            verbose: true,
        })
        .unwrap();
        assert!(verbose.success);
        assert_eq!(verbose.attempted, 2);
        assert_eq!(verbose.failed, 0);
        assert!(verbose.output.contains("ok") || verbose.output.contains("passed"));
        assert!(!dir.path.join("__pycache__").exists());
    }

    #[test]
    fn failing_doctests_report_counts_and_diff() {
        let dir = TempDir::new("fail");
        let file = dir.path.join("bad_math.py");
        fs::write(
            &file,
            "def inc(x: int) -> int:\n\
             \x20\x20\x20\x20\"\"\"\n\
             \x20\x20\x20\x20>>> inc(1)\n\
             \x20\x20\x20\x202\n\
             \x20\x20\x20\x20>>> inc(2)\n\
             \x20\x20\x20\x2099\n\
             \x20\x20\x20\x20\"\"\"\n\
             \x20\x20\x20\x20return x + 1\n",
        )
        .unwrap();

        let out = run_doctests(&PythonRunDoctestsArgs {
            path: file.to_string_lossy().into_owned(),
            verbose: false,
        })
        .unwrap();
        assert!(!out.success);
        assert_eq!(out.attempted, 2);
        assert_eq!(out.failed, 1);
        assert!(out.output.contains("Failed example:"));
        assert!(out.output.contains("Expected:"));
        assert!(out.output.contains("Got:"));
        assert!(!out.timed_out);
    }

    #[test]
    fn zero_doctests_succeeds_with_zero_counts() {
        let dir = TempDir::new("zero");
        let file = dir.path.join("empty.py");
        fs::write(&file, "x = 42\n").unwrap();

        let out = run_doctests(&PythonRunDoctestsArgs {
            path: file.to_string_lossy().into_owned(),
            verbose: false,
        })
        .unwrap();
        assert!(out.success);
        assert_eq!(out.attempted, 0);
        assert_eq!(out.failed, 0);
    }

    #[test]
    fn syntax_error_reports_failure_and_traceback() {
        let dir = TempDir::new("syntax");
        let file = dir.path.join("broken.py");
        fs::write(&file, "def nope(:\n    pass\n").unwrap();

        let out = run_doctests(&PythonRunDoctestsArgs {
            path: file.to_string_lossy().into_owned(),
            verbose: false,
        })
        .unwrap();
        assert!(!out.success);
        assert!(out.output.contains("SyntaxError"));
        assert!(!out.timed_out);
    }

    #[test]
    fn infinite_loop_times_out() {
        let dir = TempDir::new("timeout");
        let file = dir.path.join("hang.py");
        fs::write(&file, "while True:\n    pass\n").unwrap();

        let out = run_doctests_with_timeout(
            &PythonRunDoctestsArgs {
                path: file.to_string_lossy().into_owned(),
                verbose: false,
            },
            150,
        )
        .unwrap();
        assert!(!out.success);
        assert!(out.timed_out);
    }

    #[test]
    fn validates_missing_file_and_directory() {
        let dir = TempDir::new("invalid");
        let missing = run_doctests(&PythonRunDoctestsArgs {
            path: dir.path.join("missing.py").to_string_lossy().into_owned(),
            verbose: false,
        })
        .unwrap_err();
        assert_eq!(missing.code, ToolErrorCode::NotFound);

        let is_dir = run_doctests(&PythonRunDoctestsArgs {
            path: dir.path.to_string_lossy().into_owned(),
            verbose: false,
        })
        .unwrap_err();
        assert_eq!(is_dir.code, ToolErrorCode::NotAFile);
    }
}
