#!/usr/bin/env python3
"""Run KodCode/KodCode-V1 tasks inside offline Docker (--network=none) and record OPD token traces."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "benchmarks" / "kodcode" / "runs"
DOCKERFILE_DIR = REPO_ROOT / "docker" / "kodcode"
DOCKER_IMAGE = "droska-kodcode:latest"
DEFAULT_DATASET_ID = "KodCode/KodCode-V1"
DEFAULT_MAX_TICKS = 25
DEFAULT_TASK_TIMEOUT_SEC = 300
DEFAULT_GRADE_TIMEOUT_SEC = 30
DEFAULT_SERVER_STARTUP_TIMEOUT_SEC = 300.0
DEFAULT_DROSKA_BIN = REPO_ROOT / "target" / "release" / "droska"

TASK_GITIGNORE = "__pycache__/\n*.pyc\n.pytest_cache/\n"
TASK_DROSKA_CONFIG = (
    "tools:\n"
    "  - list_dir\n"
    "  - read_file\n"
    "  - edit_file\n"
    "  - write_file\n"
    "  - ticket\n"
    "  - python\n"
)

_CONTAINER_SEQ = itertools.count(1)
_CONTAINER_LOCK = threading.Lock()
_ACTIVE_CONTAINERS: dict[str, subprocess.Popen[str] | None] = {}
_shutdown_event = threading.Event()


def _next_container_name(prefix: str, slug: str) -> str:
    safe_slug = re.sub(r"[^a-zA-Z0-9_.-]", "-", slug)
    return f"droska-kc-{prefix}-{safe_slug}-{os.getpid()}-{next(_CONTAINER_SEQ)}"


def _start_docker_container(
    container_name: str,
    cmd: list[str],
    *,
    stdout,
    stderr,
    text: bool = True,
) -> subprocess.Popen:
    with _CONTAINER_LOCK:
        if _shutdown_event.is_set():
            raise RuntimeError("shutdown requested")
        proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, text=text)
        _ACTIVE_CONTAINERS[container_name] = proc
        return proc


def _unregister_container(name: str) -> None:
    with _CONTAINER_LOCK:
        _ACTIVE_CONTAINERS.pop(name, None)


def _force_remove_container(name: str) -> None:
    subprocess.run(
        ["docker", "rm", "-f", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _cleanup_all_containers() -> None:
    with _CONTAINER_LOCK:
        items = list(_ACTIVE_CONTAINERS.items())
    for name, proc in items:
        if proc is not None and proc.poll() is None:
            proc.terminate()
        _force_remove_container(name)
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    home = os.path.expanduser("~")
    prefix = f"{home}/.cargo/bin:{home}/.local/bin"
    env["PATH"] = f"{prefix}:{env['PATH']}" if env.get("PATH") else prefix
    return env


def task_id_of(row: dict) -> str:
    if "question_id" in row:
        return str(row["question_id"])
    return str(row["task_id"])


def difficulty_of(row: dict) -> str | None:
    if "gpt_difficulty" in row:
        val = row["gpt_difficulty"]
    else:
        val = row.get("difficulty")
    return None if val is None else str(val)


def unescape_test_source(raw: str) -> str:
    """Safely unescape string-literal-wrapped pytest sources using ast.literal_eval only when needed."""
    text = raw
    for _ in range(2):
        stripped = text.strip()
        if not stripped:
            return text
        try:
            tree = ast.parse(stripped)
        except SyntaxError:
            if "\\n" in text and "\n" not in text:
                for quote in ('"', "'"):
                    try:
                        candidate = ast.literal_eval(f"{quote}{text}{quote}")
                    except (SyntaxError, ValueError):
                        continue
                    if isinstance(candidate, str):
                        text = candidate
                        break
                else:
                    return text
                continue
            return text
        if (
            len(tree.body) == 1
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        ):
            evaluated = ast.literal_eval(stripped)
            if isinstance(evaluated, str):
                text = evaluated
                continue
        return text
    return text


def parse_test_info(raw: object) -> list[dict]:
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError):
            parsed = json.loads(stripped)
    else:
        parsed = raw
    if not isinstance(parsed, list):
        raise ValueError(f"Expected test_info to be a list, got {type(parsed).__name__}")
    return parsed


def _solution_imported_names(test_source: str | None) -> set[str] | None:
    if not test_source:
        return None
    try:
        tree = ast.parse(unescape_test_source(test_source))
    except SyntaxError:
        return None
    names: set[str] = set()
    solution_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "solution":
            for alias in node.names:
                if alias.name == "*":
                    return None
                names.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "solution":
                    solution_aliases.add(alias.asname or alias.name)
    if solution_aliases:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in solution_aliases
            ):
                names.add(node.attr)
    return names


def _entry_symbol_name(entry: dict) -> str:
    name = (entry.get("function_name") or "").strip()
    if name:
        return name
    declaration = (entry.get("function_declaration") or "").strip()
    match = re.match(r"^(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", declaration)
    return match.group(1) if match else ""


def build_solution_stub(problem: dict) -> str:
    entries = parse_test_info(problem.get("test_info"))
    imported_names = _solution_imported_names(problem.get("test"))
    blocks: list[str] = []
    for entry in entries:
        if imported_names is not None:
            sym = _entry_symbol_name(entry)
            if sym not in imported_names:
                continue
        declaration = (entry.get("function_declaration") or "").strip()
        if not declaration:
            name = (entry.get("function_name") or "").strip()
            if not name:
                continue
            params = (entry.get("parameter_list") or "").strip()
            if params.startswith("(") and params.endswith(")"):
                params = params[1:-1].strip()
            declaration = f"def {name}({params}):"
        elif not declaration.endswith(":"):
            declaration = f"{declaration}:"

        lines = [declaration]
        docstring = entry.get("docstring")
        if docstring:
            quote = "'''" if '"""' in docstring else '"""'
            doc_lines = str(docstring).strip("\n").splitlines()
            if len(doc_lines) == 1:
                lines.append(f"    {quote}{doc_lines[0]}{quote}")
            else:
                lines.append(f"    {quote}")
                for line in doc_lines:
                    lines.append(f"    {line}" if line else "")
                lines.append(f"    {quote}")
        lines.append("    pass")
        blocks.append("\n".join(lines))

    if not blocks:
        return "# Implement the solution for this task.\n"
    return "\n\n".join(blocks) + "\n"


def load_dataset_rows(dataset_path: str | None) -> list[dict]:
    if dataset_path is not None:
        path = Path(dataset_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                return [json.loads(line) for line in fh if line.strip()]
        if path.suffix == ".parquet":
            try:
                import pyarrow.parquet as pq  # type: ignore[import-not-found]
            except ImportError:
                from datasets import load_dataset  # type: ignore[import-not-found]

                ds = load_dataset("parquet", data_files=str(path), split="train")
                return [dict(row) for row in ds]
            table = pq.read_table(path)
            return table.to_pylist()
        raise ValueError(f"Unsupported --dataset-path extension {path.suffix!r} (expected .jsonl or .parquet)")

    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset(DEFAULT_DATASET_ID, split="train")
    return [dict(row) for row in ds]


def select_tasks(
    rows: list[dict],
    subset: str | None,
    difficulty: str | None,
    style: str | None,
    start: int,
    limit: int | None,
    seed: int,
    shuffle: bool,
) -> list[dict]:
    filtered = rows
    if subset is not None:
        target_subset = subset.lower()
        filtered = [r for r in filtered if str(r.get("subset", "")).lower() == target_subset]
    if difficulty is not None:
        target_diff = difficulty.lower()
        filtered = [
            r for r in filtered if (difficulty_of(r) or "").lower() == target_diff
        ]
    if style is not None:
        target_style = style.lower()
        filtered = [r for r in filtered if str(r.get("style", "")).lower() == target_style]
    if shuffle:
        filtered = list(filtered)
        random.Random(seed).shuffle(filtered)
    end = start + limit if limit is not None else len(filtered)
    return filtered[start:end]


def ensure_docker_image() -> None:
    inspect = subprocess.run(
        ["docker", "image", "inspect", DOCKER_IMAGE],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if inspect.returncode != 0:
        print(f"Building Docker image {DOCKER_IMAGE} from {DOCKERFILE_DIR} ...", flush=True)
        subprocess.run(
            ["docker", "build", "-t", DOCKER_IMAGE, str(DOCKERFILE_DIR)],
            check=True,
        )


def init_task_repo(task_dir: Path, problem: dict) -> None:
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(task_dir), "init", "-q"], check=True)
    subprocess.run(
        ["git", "-C", str(task_dir), "config", "user.name", "Droska Eval"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(task_dir), "config", "user.email", "eval@droska.local"],
        check=True,
    )
    (task_dir / ".gitignore").write_text(TASK_GITIGNORE, encoding="utf-8")
    (task_dir / ".droska.yml").write_text(TASK_DROSKA_CONFIG, encoding="utf-8")
    (task_dir / "solution.py").write_text(build_solution_stub(problem), encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(task_dir), "add", ".gitignore", ".droska.yml", "solution.py"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(task_dir), "commit", "-q", "-m", "Initial KodCode stub"],
        check=True,
    )


def grade_solution(task_dir: Path, problem: dict, slug: str) -> tuple[bool, str | None]:
    if _shutdown_event.is_set():
        return False, "shutdown requested"
    solution_path = task_dir / "solution.py"
    if not solution_path.is_file():
        return False, "solution.py missing"
    test_src = unescape_test_source(problem["test"])
    if _shutdown_event.is_set():
        return False, "shutdown requested"
    grade_name = _next_container_name("grade", slug)
    proc: subprocess.Popen[str] | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="droska-kc-grade-") as grade_dir_str:
            grade_dir = Path(grade_dir_str)
            shutil.copy2(solution_path, grade_dir / "solution.py")
            (grade_dir / "test_solution.py").write_text(test_src, encoding="utf-8")
            try:
                proc = _start_docker_container(
                    grade_name,
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--name",
                        grade_name,
                        "--network=none",
                        "--user",
                        f"{os.getuid()}:{os.getgid()}",
                        "--read-only",
                        "--tmpfs",
                        "/tmp:rw,nosuid,nodev,size=64m",
                        "--cap-drop=ALL",
                        "--security-opt=no-new-privileges:true",
                        "--memory=512m",
                        "--cpus=1",
                        "--pids-limit=256",
                        "-e",
                        "HOME=/tmp",
                        "-e",
                        "TMPDIR=/tmp",
                        "-e",
                        "PYTHONDONTWRITEBYTECODE=1",
                        "-v",
                        f"{grade_dir.resolve()}:/workspace:ro",
                        "-w",
                        "/workspace",
                        DOCKER_IMAGE,
                        "python3",
                        "-m",
                        "pytest",
                        "-q",
                        "-o",
                        "cache_dir=/tmp/.pytest_cache",
                        "test_solution.py",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except RuntimeError:
                return False, "shutdown requested"
            out, err = proc.communicate(timeout=DEFAULT_GRADE_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        _force_remove_container(grade_name)
        if proc.poll() is None:
            proc.kill()
        proc.communicate()
        return False, f"docker grading timed out after {DEFAULT_GRADE_TIMEOUT_SEC}s"
    finally:
        if proc is not None and _shutdown_event.is_set():
            _force_remove_container(grade_name)
        _unregister_container(grade_name)
    if proc.returncode == 0:
        return True, None
    err_text = (err or out).strip()
    return False, err_text[-800:] if err_text else f"docker exited with {proc.returncode}"


def validate_token_trace(trace: dict, source: str) -> tuple[list[int], list[bool], list[float]]:
    token_ids = trace["token_ids"]
    assistant_mask = trace["assistant_mask"]
    student_logprobs = trace.get("student_logprobs", [])
    if (
        not isinstance(token_ids, list)
        or not isinstance(assistant_mask, list)
        or not isinstance(student_logprobs, list)
    ):
        raise ValueError(f"{source}: token_trace fields must be lists")
    if len(assistant_mask) != len(token_ids):
        raise ValueError(
            f"{source}: assistant_mask length ({len(assistant_mask)}) != token_ids length ({len(token_ids)})"
        )
    if not all(isinstance(t, int) and not isinstance(t, bool) for t in token_ids):
        raise ValueError(f"{source}: token_ids must contain integers")
    if not all(isinstance(m, bool) for m in assistant_mask):
        raise ValueError(f"{source}: assistant_mask must contain booleans")
    if not all(
        isinstance(lp, (int, float)) and not isinstance(lp, bool) and math.isfinite(lp)
        for lp in student_logprobs
    ):
        raise ValueError(f"{source}: student_logprobs must contain finite floats")
    score_positions = [i - 1 for i in range(1, len(token_ids)) if assistant_mask[i]]
    if len(student_logprobs) != len(score_positions):
        raise ValueError(
            f"{source}: student_logprobs length ({len(student_logprobs)}) != "
            f"score_positions length ({len(score_positions)})"
        )
    return token_ids, assistant_mask, [float(lp) for lp in student_logprobs]


def extract_rollouts(task_dir: Path, task_id: str, passed: bool) -> list[dict]:
    transcripts_dir = task_dir / ".droska" / "transcripts"
    if not transcripts_dir.is_dir():
        return []
    rollouts: list[dict] = []
    for path in sorted(transcripts_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        trace = payload.get("token_trace")
        if trace is None:
            continue
        token_ids, assistant_mask, student_logprobs = validate_token_trace(
            trace, str(path)
        )
        rollouts.append(
            {
                "task_id": task_id,
                "passed": passed,
                "token_ids": token_ids,
                "assistant_mask": assistant_mask,
                "student_logprobs": student_logprobs,
                "role": payload["role"],
                "phase": payload["phase"],
            }
        )
    return rollouts


def count_files(directory: Path, suffix: str) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix == suffix)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload))


def atomic_write_jsonl(path: Path, records: list[dict]) -> None:
    content = "".join(json.dumps(rec) + "\n" for rec in records)
    atomic_write_text(path, content)


def run_task(
    problem: dict,
    run_dir: Path,
    droska_bin: Path,
    sock_path: Path,
    max_ticks: int,
    task_timeout: int,
    record_token_trace: bool,
    max_tokens: int | None,
) -> tuple[dict, list[dict]]:
    task_id = task_id_of(problem)
    slug = re.sub(r"[^a-zA-Z0-9_.-]", "_", task_id)
    task_dir = run_dir / "repos" / slug
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{slug}.droska.log"

    if _shutdown_event.is_set():
        raise RuntimeError("shutdown requested")
    init_task_repo(task_dir, problem)

    goal_prompt = (
        f"{problem['question'].strip()}\n\n"
        "Implement the required solution in `solution.py`. "
        "Preserve any existing function signatures, imports, and docstrings in `solution.py`. "
        "Verify your implementation with `python3` without leaving untracked files."
    )

    started = time.monotonic()
    active_path = run_dir / "active" / f"{slug}.json"
    stats_dir = run_dir / "active" / f"{slug}.stats.d"
    if _shutdown_event.is_set():
        raise RuntimeError("shutdown requested")
    container_name = _next_container_name("run", slug)
    droska_exit_code: int | None = None
    droska_error: str | None = None
    run_proc: subprocess.Popen[str] | None = None

    try:
        stats_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            active_path,
            {
                "task_id": task_id,
                "subset": problem.get("subset"),
                "difficulty": difficulty_of(problem),
                "started_at_unix": time.time(),
                "pid": os.getpid(),
            },
        )
        cmd = [
            "docker",
            "run",
            "--rm",
            "--init",
            "--name",
            container_name,
            "--network=none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=256m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--memory=1g",
            "--cpus=2",
            "--pids-limit=256",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "DROSKA_STATS_FILE=/run/droska-stats/stats.json",
            "-e",
            "GIT_CONFIG_COUNT=1",
            "-e",
            "GIT_CONFIG_KEY_0=safe.directory",
            "-e",
            "GIT_CONFIG_VALUE_0=/workspace",
        ]
        if record_token_trace:
            cmd.extend(["-e", "DROSKA_RECORD_TOKEN_TRACE=1"])
        if max_tokens is not None:
            cmd.extend(["-e", f"DROSKA_MAX_TOKENS={max_tokens}"])
        cmd.extend(
            [
                "-v",
                f"{task_dir.resolve()}:/workspace:rw",
                "-v",
                f"{stats_dir.resolve()}:/run/droska-stats:rw",
                "-v",
                f"{droska_bin}:/usr/local/bin/droska:ro",
                "-v",
                f"{sock_path}:/run/droska-infer.sock",
                "-w",
                "/workspace",
                DOCKER_IMAGE,
                "sh",
                "-ec",
                'droska goal --root /workspace -- "$1" && exec droska run --root /workspace --until-done --max-ticks "$2" --infer-addr unix:/run/droska-infer.sock',
                "droska-kodcode",
                goal_prompt,
                str(max_ticks),
            ]
        )
        with log_path.open("w", encoding="utf-8") as log_fh:
            try:
                run_proc = _start_docker_container(
                    container_name,
                    cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                run_proc.wait(timeout=task_timeout)
                droska_exit_code = run_proc.returncode
                if run_proc.returncode != 0:
                    droska_error = f"droska container exited with {run_proc.returncode}"
            except subprocess.TimeoutExpired:
                _force_remove_container(container_name)
                if run_proc.poll() is None:
                    run_proc.kill()
                run_proc.wait()
                droska_exit_code = -1
                droska_error = f"droska run timed out after {task_timeout}s"

        duration_sec = round(time.monotonic() - started, 2)
        if droska_error is not None:
            log_tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            error_lines = [line for line in log_tail if line.startswith("error:")]
            if error_lines:
                droska_error = error_lines[-1][:400]

        if _shutdown_event.is_set():
            raise RuntimeError("shutdown requested")
        grade_passed, grade_error = grade_solution(task_dir, problem, slug)
        tickets = count_files(task_dir / ".droska" / "tickets", ".md")
        transcripts = count_files(task_dir / ".droska" / "transcripts", ".json")
        status_proc = subprocess.run(
            ["git", "-C", str(task_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        clean_worktree = status_proc.stdout.strip() == ""
        passed = grade_passed and droska_exit_code == 0 and clean_worktree
        rollouts = extract_rollouts(task_dir, task_id, passed)
    finally:
        if run_proc is not None and _shutdown_event.is_set():
            _force_remove_container(container_name)
        _unregister_container(container_name)
        shutil.rmtree(stats_dir, ignore_errors=True)
        active_path.unlink(missing_ok=True)

    record = {
        "task_id": task_id,
        "subset": problem.get("subset"),
        "difficulty": difficulty_of(problem),
        "droska_exit_code": droska_exit_code,
        "passed": passed,
        "duration_sec": duration_sec,
        "tickets": tickets,
        "transcripts": transcripts,
        "rollouts": len(rollouts),
        "clean_worktree": clean_worktree,
        "grade_error": grade_error,
        "droska_error": droska_error,
    }
    return record, rollouts


def load_existing_results(results_path: Path) -> dict[str, dict]:
    if not results_path.is_file():
        return {}
    records: dict[str, dict] = {}
    with results_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                records[rec["task_id"]] = rec
    return records


def print_result(rec: dict) -> None:
    tag = "PASS" if rec["passed"] else "FAIL"
    print(
        f"[{tag}] {rec['task_id']} in {rec['duration_sec']:.1f}s "
        f"| droska_rc={rec['droska_exit_code']} | tickets={rec['tickets']} "
        f"| transcripts={rec['transcripts']} | rollouts={rec['rollouts']}",
        flush=True,
    )


def print_summary(selected: list[dict], records: dict[str, dict]) -> None:
    ordered = [records[task_id_of(p)] for p in selected if task_id_of(p) in records]
    total = len(ordered)
    passed = sum(1 for r in ordered if r["passed"])
    pct = (100.0 * passed / total) if total else 0.0
    avg_sec = (sum(r["duration_sec"] for r in ordered) / total) if total else 0.0
    total_tickets = sum(r["tickets"] for r in ordered)
    total_tr = sum(r["transcripts"] for r in ordered)
    total_rollouts = sum(r["rollouts"] for r in ordered)

    print("\n=== KodCode Gym Summary ===")
    print(
        f"pass@1 = {passed}/{total} ({pct:.1f}%) | avg_duration={avg_sec:.1f}s "
        f"| total_tickets={total_tickets} | total_transcripts={total_tr} "
        f"| total_rollouts={total_rollouts}"
    )
    failures = [r for r in ordered if not r["passed"]]
    if failures:
        print("Failures:")
        for r in failures:
            reason = (
                r["grade_error"]
                or r["droska_error"]
                or ("dirty worktree" if not r.get("clean_worktree", True) else "unknown failure")
            )
            first_line = reason.splitlines()[-1][:200]
            print(f"  - {r['task_id']}: {first_line}")


def parse_unix_infer_addr(addr: str) -> Path:
    if not addr.startswith("unix:"):
        raise ValueError(
            f"--infer-addr must use unix:<path> because containers run with --network=none (got {addr!r})"
        )
    sock_str = addr[len("unix:") :]
    if not sock_str:
        raise ValueError("--infer-addr unix: path must be non-empty")
    return Path(sock_str).resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--difficulty", default=None)
    parser.add_argument("--style", default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--run-name", default="kodcode")
    parser.add_argument("--fresh", action="store_true")
    infer_group = parser.add_mutually_exclusive_group(required=True)
    infer_group.add_argument("--model-dir", default=None)
    infer_group.add_argument("--infer-addr", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--droska-bin", default=str(DEFAULT_DROSKA_BIN))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--max-ticks", type=int, default=DEFAULT_MAX_TICKS)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--task-timeout", type=int, default=DEFAULT_TASK_TIMEOUT_SEC)
    parser.add_argument(
        "--server-startup-timeout",
        type=float,
        default=DEFAULT_SERVER_STARTUP_TIMEOUT_SEC,
    )
    parser.add_argument(
        "--record-token-trace",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args(argv)


def _read_ready_line(proc: subprocess.Popen[str], timeout: float) -> str:
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)
    deadline = time.monotonic() + timeout
    buf = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            events = selector.select(timeout=min(remaining, 0.2))
            if not events:
                if proc.poll() is not None:
                    break
                continue
            try:
                chunk = os.read(fd, 4096)
            except BlockingIOError:
                continue
            if not chunk:
                break
            buf.extend(chunk)
            nl_idx = buf.find(b"\n")
            if nl_idx != -1:
                return buf[:nl_idx].decode("utf-8", errors="replace").strip()
    return buf.decode("utf-8", errors="replace").strip()


def stop_infer_server(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except KeyboardInterrupt:
                proc.kill()
                proc.wait()
                raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def _handle_sigterm(_signum: int, _frame: object) -> None:
    _shutdown_event.set()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(128 + signal.SIGTERM)


def start_infer_server(
    droska_bin: Path,
    model_dir: str,
    max_slots: int,
    sock_path: Path,
    run_dir: Path,
    env: dict[str, str],
    adapter: str | None,
    startup_timeout: float,
) -> subprocess.Popen[str]:
    infer_bin = droska_bin.parent / "droska-infer"
    if not infer_bin.is_file():
        raise FileNotFoundError(
            f"Expected droska-infer binary next to {droska_bin}: {infer_bin}"
        )
    listen = f"unix:{sock_path}"
    cmd = [
        str(infer_bin),
        "serve",
        "--model-dir",
        model_dir,
        "--listen",
        listen,
        "--max-slots",
        str(max_slots),
    ]
    if adapter is not None:
        cmd.extend(["--adapter", adapter])
    stderr_log = run_dir / "infer_server.log"
    with stderr_log.open("a", encoding="utf-8") as err_fh:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=err_fh,
            text=True,
            env=env,
        )
    try:
        line = _read_ready_line(proc, startup_timeout)
    except BaseException:
        stop_infer_server(proc)
        raise
    if not line.startswith("READY listen=") or not sock_path.exists():
        stop_infer_server(proc)
        stderr_tail = (
            stderr_log.read_text(encoding="utf-8", errors="replace")[-1000:]
            if stderr_log.is_file()
            else ""
        )
        raise RuntimeError(
            f"droska-infer serve failed to start (stdout={line!r}, rc={proc.returncode}): {stderr_tail}"
        )
    adapter_info = f", adapter={adapter}" if adapter is not None else ""
    print(
        f"Started droska-infer serve at {listen} (max_slots={max_slots}{adapter_info}, pid={proc.pid})",
        flush=True,
    )
    return proc


def main() -> None:
    _shutdown_event.clear()
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        args = parse_args()
        if args.start < 0:
            raise SystemExit("error: --start must be >= 0")
        if args.limit is not None and args.limit < 0:
            raise SystemExit("error: --limit must be >= 0")
        if args.max_ticks < 1:
            raise SystemExit("error: --max-ticks must be >= 1")
        if args.jobs < 1:
            raise SystemExit("error: --jobs must be >= 1")
        if args.task_timeout <= 0:
            raise SystemExit("error: --task-timeout must be > 0")
        if not (math.isfinite(args.server_startup_timeout) and args.server_startup_timeout > 0.0):
            raise SystemExit("error: --server-startup-timeout must be finite and > 0")
        if args.max_tokens is not None and args.max_tokens < 1:
            raise SystemExit("error: --max-tokens must be >= 1")
        external_sock_path: Path | None = None
        if args.infer_addr is not None:
            if args.adapter is not None:
                raise SystemExit(
                    "error: --adapter requires --model-dir (cannot be combined with --infer-addr)"
                )
            try:
                external_sock_path = parse_unix_infer_addr(args.infer_addr)
            except ValueError as exc:
                raise SystemExit(f"error: {exc}") from exc
            if not external_sock_path.exists():
                raise SystemExit(f"error: inference socket not found: {external_sock_path}")
        if args.model_dir is not None and not Path(args.model_dir).is_dir():
            raise SystemExit(f"error: --model-dir not found: {args.model_dir}")
        if args.adapter is not None and not Path(args.adapter).is_file():
            raise SystemExit(f"error: --adapter not found: {args.adapter}")

        droska_bin = Path(args.droska_bin).resolve()
        if not droska_bin.is_file():
            raise SystemExit(f"error: droska binary not found: {droska_bin}")
        if args.infer_addr is None:
            infer_bin = droska_bin.parent / "droska-infer"
            if not infer_bin.is_file():
                raise SystemExit(
                    f"error: Expected droska-infer binary next to {droska_bin}: {infer_bin}"
                )

        rows = load_dataset_rows(args.dataset_path)
        selected = select_tasks(
            rows,
            subset=args.subset,
            difficulty=args.difficulty,
            style=args.style,
            start=args.start,
            limit=args.limit,
            seed=args.seed,
            shuffle=args.shuffle,
        )
        ensure_docker_image()

        run_dir = Path(args.runs_dir) / args.run_name
        if args.fresh and run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_path = run_dir / "results.jsonl"
        rollouts_path = run_dir / "opd_rollouts.jsonl"
        if args.record_token_trace:
            rollouts_path.touch(exist_ok=True)
        records = load_existing_results(results_path)
        pending = [p for p in selected if task_id_of(p) not in records]

        atomic_write_json(
            run_dir / "manifest.json",
            {
                "run_name": args.run_name,
                "benchmark": "kodcode-v1",
                "dataset_path": args.dataset_path,
                "subset": args.subset,
                "difficulty": args.difficulty,
                "style": args.style,
                "seed": args.seed,
                "shuffle": args.shuffle,
                "sandbox": "docker:network=none",
                "model_dir": args.model_dir,
                "infer_addr": args.infer_addr,
                "adapter": args.adapter,
                "record_token_trace": args.record_token_trace,
                "started_at_unix": time.time(),
                "max_ticks": args.max_ticks,
                "max_tokens": args.max_tokens,
                "task_timeout_sec": args.task_timeout,
                "jobs": args.jobs,
                "tasks": [
                    {
                        "task_id": task_id_of(p),
                        "subset": p.get("subset"),
                        "difficulty": difficulty_of(p),
                    }
                    for p in selected
                ],
            },
        )
        infer_desc = (
            f"infer_addr={args.infer_addr}"
            if args.infer_addr is not None
            else f"model_dir={args.model_dir}"
            + (f", adapter={args.adapter}" if args.adapter is not None else "")
        )
        print(
            f"Run '{args.run_name}': {len(selected)} selected, "
            f"{len(selected) - len(pending)} cached, {len(pending)} pending "
            f"(sandbox=docker:network=none, {infer_desc}, "
            f"record_token_trace={args.record_token_trace}, max_ticks={args.max_ticks}, jobs={args.jobs})",
            flush=True,
        )

        env = build_env()
        write_lock = threading.Lock()

        def handle_result(rec: dict, rollouts: list[dict]) -> None:
            with write_lock:
                records[rec["task_id"]] = rec
                atomic_write_jsonl(results_path, list(records.values()))
                if rollouts:
                    with rollouts_path.open("a", encoding="utf-8") as fh:
                        for item in rollouts:
                            fh.write(json.dumps(item) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                print_result(rec)

        if pending:
            sock_dir: Path | None = None
            server_proc: subprocess.Popen[str] | None = None
            pool: ThreadPoolExecutor | None = None
            if external_sock_path is not None:
                sock_path = external_sock_path
            else:
                assert args.model_dir is not None
                sock_dir = Path(tempfile.mkdtemp(prefix="droska-kc-"))
                os.chmod(sock_dir, 0o700)
                sock_path = sock_dir / "infer.sock"
            try:
                if external_sock_path is None:
                    assert args.model_dir is not None
                    server_proc = start_infer_server(
                        droska_bin,
                        args.model_dir,
                        max(1, args.jobs),
                        sock_path,
                        run_dir,
                        env,
                        args.adapter,
                        args.server_startup_timeout,
                    )
                pool = ThreadPoolExecutor(max_workers=max(1, args.jobs))
                futures = {
                    pool.submit(
                        run_task,
                        problem,
                        run_dir,
                        droska_bin,
                        sock_path,
                        args.max_ticks,
                        args.task_timeout,
                        args.record_token_trace,
                        args.max_tokens,
                    ): problem
                    for problem in pending
                }
                for fut in as_completed(futures):
                    problem = futures[fut]
                    try:
                        rec, rollouts = fut.result()
                    except Exception as exc:
                        rec = {
                            "task_id": task_id_of(problem),
                            "subset": problem.get("subset"),
                            "difficulty": difficulty_of(problem),
                            "droska_exit_code": -1,
                            "passed": False,
                            "duration_sec": 0.0,
                            "tickets": 0,
                            "transcripts": 0,
                            "rollouts": 0,
                            "clean_worktree": False,
                            "grade_error": None,
                            "droska_error": f"{type(exc).__name__}: {exc}",
                        }
                        rollouts = []
                    handle_result(rec, rollouts)
            finally:
                _shutdown_event.set()
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                _cleanup_all_containers()
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
                if server_proc is not None:
                    stop_infer_server(server_proc)
                if sock_dir is not None:
                    shutil.rmtree(sock_dir, ignore_errors=True)

        print_summary(selected, records)
        if args.record_token_trace:
            rollout_count = sum(
                1
                for line in rollouts_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if rollout_count == 0:
                print(
                    f"WARNING: 0 OPD rollouts written to {rollouts_path}",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    main()
