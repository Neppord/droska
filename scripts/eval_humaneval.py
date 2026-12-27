#!/usr/bin/env python3
"""Run OpenAI HumanEval tasks inside offline Docker (--network=none) and grade in Docker."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
DATASET_PATH = REPO_ROOT / "benchmarks" / "humaneval" / "HumanEval.jsonl.gz"
RUNS_DIR = REPO_ROOT / "benchmarks" / "humaneval" / "runs"
DOCKERFILE_DIR = REPO_ROOT / "docker" / "humaneval"
DOCKER_IMAGE = "droska-humaneval:latest"
DEFAULT_MODEL = "google-ai-ultra/gemini-helium"
DEFAULT_MAX_TICKS = 25
DEFAULT_TASK_TIMEOUT_SEC = 300
DEFAULT_GRADE_TIMEOUT_SEC = 10
DEFAULT_DROSKA_BIN = REPO_ROOT / "target" / "debug" / "droska"

TASK_GITIGNORE = "__pycache__/\n*.pyc\n.pytest_cache/\n"
TASK_DROSKA_CONFIG = (
    "tools:\n"
    "  - list_dir\n"
    "  - read_file\n"
    "  - edit_file\n"
    "  - write_file\n"
    "  - ticket\n"
    "  - python\n"
    "review_gate:\n"
    "  tool: python__run_doctests\n"
    "  args:\n"
    "    path: solution.py\n"
    "  max_revisions: 2\n"
)

_CONTAINER_SEQ = itertools.count(1)
_CONTAINER_LOCK = threading.Lock()
_ACTIVE_CONTAINERS: set[str] = set()


def _next_container_name(prefix: str, slug: str) -> str:
    safe_slug = re.sub(r"[^a-zA-Z0-9_.-]", "-", slug)
    return f"droska-he-{prefix}-{safe_slug}-{os.getpid()}-{next(_CONTAINER_SEQ)}"


def _register_container(name: str) -> None:
    with _CONTAINER_LOCK:
        _ACTIVE_CONTAINERS.add(name)


def _unregister_container(name: str) -> None:
    with _CONTAINER_LOCK:
        _ACTIVE_CONTAINERS.discard(name)


def _force_remove_container(name: str) -> None:
    subprocess.run(
        ["docker", "rm", "-f", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _cleanup_all_containers() -> None:
    with _CONTAINER_LOCK:
        names = list(_ACTIVE_CONTAINERS)
        _ACTIVE_CONTAINERS.clear()
    for name in names:
        _force_remove_container(name)


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    home = os.path.expanduser("~")
    prefix = f"{home}/.cargo/bin:{home}/.local/bin"
    env["PATH"] = f"{prefix}:{env['PATH']}" if env.get("PATH") else prefix
    return env


def ensure_dataset() -> list[dict]:
    if not DATASET_PATH.is_file():
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading HumanEval dataset to {DATASET_PATH} ...", flush=True)
        urllib.request.urlretrieve(HUMANEVAL_URL, DATASET_PATH)
    with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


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
    (task_dir / "solution.py").write_text(
        problem["prompt"] + "    pass\n", encoding="utf-8"
    )
    subprocess.run(
        ["git", "-C", str(task_dir), "add", ".gitignore", ".droska.yml", "solution.py"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(task_dir), "commit", "-q", "-m", "Initial HumanEval stub"],
        check=True,
    )


def grade_solution(task_dir: Path, problem: dict, slug: str) -> tuple[bool, str | None]:
    solution_path = task_dir / "solution.py"
    if not solution_path.is_file():
        return False, "solution.py missing"
    solution_src = solution_path.read_text(encoding="utf-8")
    entry_point = problem["entry_point"]
    payload = f"{solution_src}\n\n{problem['test']}\ncheck({entry_point})\n"
    grade_name = _next_container_name("grade", slug)
    _register_container(grade_name)
    try:
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--name",
                grade_name,
                "--network=none",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev,size=64m",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges:true",
                "--memory=512m",
                "--cpus=1",
                "--pids-limit=128",
                "-i",
                DOCKER_IMAGE,
                "python3",
                "-",
            ],
            input=payload,
            text=True,
            capture_output=True,
            timeout=DEFAULT_GRADE_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        _force_remove_container(grade_name)
        return False, f"docker grading timed out after {DEFAULT_GRADE_TIMEOUT_SEC}s"
    finally:
        _unregister_container(grade_name)
    if proc.returncode == 0:
        return True, None
    err = (proc.stderr or proc.stdout).strip()
    return False, err[-800:] if err else f"docker exited with {proc.returncode}"


def count_files(directory: Path, suffix: str) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix == suffix)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, path)


def run_task(
    problem: dict,
    run_dir: Path,
    droska_bin: Path,
    sock_path: Path,
    max_ticks: int,
    task_timeout: int,
) -> dict:
    task_id = problem["task_id"]
    entry_point = problem["entry_point"]
    slug = task_id.replace("/", "_")
    task_dir = run_dir / "repos" / slug
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{slug}.droska.log"

    init_task_repo(task_dir, problem)

    goal_prompt = (
        f"Implement `{entry_point}` in `solution.py` to satisfy its docstring "
        "specification and all docstring examples. Preserve the function signature, "
        "existing imports, and any helper functions in `solution.py`. Verify with "
        "`python3` that docstring examples and edge cases pass without leaving "
        "untracked files."
    )

    started = time.monotonic()
    active_path = run_dir / "active" / f"{slug}.json"
    stats_dir = run_dir / "active" / f"{slug}.stats.d"
    stats_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        active_path,
        {
            "task_id": task_id,
            "entry_point": entry_point,
            "started_at_unix": time.time(),
            "pid": os.getpid(),
        },
    )
    container_name = _next_container_name("run", slug)
    _register_container(container_name)
    droska_exit_code: int | None = None
    droska_error: str | None = None

    try:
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
            "droska-humaneval",
            goal_prompt,
            str(max_ticks),
        ]
        with log_path.open("w", encoding="utf-8") as log_fh:
            try:
                run_proc = subprocess.run(
                    cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=task_timeout,
                )
                droska_exit_code = run_proc.returncode
                if run_proc.returncode != 0:
                    droska_error = f"droska container exited with {run_proc.returncode}"
            except subprocess.TimeoutExpired:
                _force_remove_container(container_name)
                droska_exit_code = -1
                droska_error = f"droska run timed out after {task_timeout}s"

        duration_sec = round(time.monotonic() - started, 2)
        if droska_error is not None:
            log_tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            error_lines = [line for line in log_tail if line.startswith("error:")]
            if error_lines:
                droska_error = error_lines[-1][:400]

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
    finally:
        _unregister_container(container_name)
        shutil.rmtree(stats_dir, ignore_errors=True)
        active_path.unlink(missing_ok=True)

    return {
        "task_id": task_id,
        "entry_point": entry_point,
        "droska_exit_code": droska_exit_code,
        "passed": passed,
        "duration_sec": duration_sec,
        "tickets": tickets,
        "transcripts": transcripts,
        "clean_worktree": clean_worktree,
        "grade_error": grade_error,
        "droska_error": droska_error,
    }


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
        f"[{tag}] {rec['task_id']} ({rec['entry_point']}) in {rec['duration_sec']:.1f}s "
        f"| droska_rc={rec['droska_exit_code']} | tickets={rec['tickets']} "
        f"| transcripts={rec['transcripts']}",
        flush=True,
    )


def print_summary(selected: list[dict], records: dict[str, dict]) -> None:
    ordered = [records[p["task_id"]] for p in selected if p["task_id"] in records]
    total = len(ordered)
    passed = sum(1 for r in ordered if r["passed"])
    pct = (100.0 * passed / total) if total else 0.0
    avg_sec = (sum(r["duration_sec"] for r in ordered) / total) if total else 0.0
    total_tickets = sum(r["tickets"] for r in ordered)
    total_tr = sum(r["transcripts"] for r in ordered)

    print("\n=== HumanEval Summary ===")
    print(
        f"pass@1 = {passed}/{total} ({pct:.1f}%) | avg_duration={avg_sec:.1f}s "
        f"| total_tickets={total_tickets} | total_transcripts={total_tr}"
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
            print(f"  - {r['task_id']} ({r['entry_point']}): {first_line}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="helium")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-ticks", type=int, default=DEFAULT_MAX_TICKS)
    parser.add_argument("--task-timeout", type=int, default=DEFAULT_TASK_TIMEOUT_SEC)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--droska-bin", default=str(DEFAULT_DROSKA_BIN))
    return parser.parse_args()


def start_backend_server(
    droska_bin: Path,
    model_dir: str | None,
    api_base: str | None,
    api_key: str | None,
    model: str,
    max_slots: int,
    sock_path: Path,
    run_dir: Path,
    env: dict[str, str],
) -> subprocess.Popen[str]:
    listen = f"unix:{sock_path}"
    if model_dir is not None:
        infer_bin = droska_bin.parent / "droska-infer"
        if not infer_bin.is_file():
            raise FileNotFoundError(
                f"Expected droska-infer binary next to {droska_bin}: {infer_bin}"
            )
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
        label = "droska-infer serve"
    elif api_base is not None:
        cmd = [
            str(droska_bin),
            "proxy",
            "--listen",
            listen,
            "--max-slots",
            str(max_slots),
            "--api-base",
            api_base,
            "--model",
            model,
        ]
        if api_key is not None:
            cmd.extend(["--api-key", api_key])
        label = "droska proxy (openai)"
    else:
        cmd = [
            str(droska_bin),
            "proxy",
            "--listen",
            listen,
            "--max-slots",
            str(max_slots),
            "--pi",
            "--pi-model",
            model,
        ]
        label = "droska proxy (pi)"

    stderr_log = run_dir / "infer_server.log"
    err_fh = stderr_log.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=err_fh,
        text=True,
        env=env,
    )
    err_fh.close()
    assert proc.stdout is not None
    deadline = time.monotonic() + 180.0
    line = ""
    while time.monotonic() < deadline:
        ready_line = proc.stdout.readline()
        if ready_line:
            line = ready_line.strip()
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    if not line.startswith("READY listen=") or not sock_path.exists():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        stderr_tail = (
            stderr_log.read_text(encoding="utf-8", errors="replace")[-1000:]
            if stderr_log.is_file()
            else ""
        )
        raise RuntimeError(
            f"{label} failed to start (stdout={line!r}, rc={proc.returncode}): {stderr_tail}"
        )
    print(
        f"Started {label} at {listen} (max_slots={max_slots}, pid={proc.pid})",
        flush=True,
    )
    return proc


def select_tasks(
    tasks: list[dict], start: int, stride: int, limit: int | None
) -> list[dict]:
    if start < 0:
        raise SystemExit(f"error: --start must be >= 0, got {start}")
    if stride < 1:
        raise SystemExit(f"error: --stride must be >= 1, got {stride}")
    if limit is not None and limit < 0:
        raise SystemExit(f"error: --limit must be >= 0, got {limit}")
    selected = tasks[start::stride]
    return selected[:limit] if limit is not None else selected


def main() -> None:
    args = parse_args()
    if args.model_dir is not None and args.api_base is not None:
        raise SystemExit("error: --model-dir cannot be combined with --api-base")
    droska_bin = Path(args.droska_bin).resolve()
    if not droska_bin.is_file():
        raise SystemExit(f"error: droska binary not found: {droska_bin}")

    tasks = ensure_dataset()
    ensure_docker_image()

    selected = select_tasks(tasks, args.start, args.stride, args.limit)

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"
    records = load_existing_results(results_path)
    pending = [p for p in selected if p["task_id"] not in records]

    if args.model_dir is not None:
        target_desc = f"model_dir={args.model_dir}"
    elif args.api_base is not None:
        target_desc = f"api_base={args.api_base} model={args.model}"
    else:
        target_desc = f"model={args.model}"

    atomic_write_json(
        run_dir / "manifest.json",
        {
            "run_name": args.run_name,
            "benchmark": "humaneval",
            "sandbox": "docker:network=none",
            "target": target_desc,
            "started_at_unix": time.time(),
            "max_ticks": args.max_ticks,
            "task_timeout_sec": args.task_timeout,
            "jobs": args.jobs,
            "stride": args.stride,
            "tasks": [
                {"task_id": p["task_id"], "entry_point": p["entry_point"]}
                for p in selected
            ],
        },
    )
    print(
        f"Run '{args.run_name}': {len(selected)} selected, "
        f"{len(selected) - len(pending)} cached, {len(pending)} pending "
        f"(sandbox=docker:network=none, {target_desc}, max_ticks={args.max_ticks}, jobs={args.jobs}, stride={args.stride})",
        flush=True,
    )

    env = build_env()
    write_lock = threading.Lock()

    def handle_record(rec: dict) -> None:
        with write_lock:
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            records[rec["task_id"]] = rec
            print_result(rec)

    if pending:
        sock_dir = Path(tempfile.mkdtemp(prefix="droska-he-"))
        os.chmod(sock_dir, 0o700)
        sock_path = sock_dir / "infer.sock"
        server_proc: subprocess.Popen[str] | None = None
        try:
            server_proc = start_backend_server(
                droska_bin,
                args.model_dir,
                args.api_base,
                args.api_key,
                args.model,
                max(1, args.jobs),
                sock_path,
                run_dir,
                env,
            )
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                futures = [
                    pool.submit(
                        run_task,
                        problem,
                        run_dir,
                        droska_bin,
                        sock_path,
                        args.max_ticks,
                        args.task_timeout,
                    )
                    for problem in pending
                ]
                for fut in as_completed(futures):
                    handle_record(fut.result())
        finally:
            _cleanup_all_containers()
            if server_proc is not None and server_proc.poll() is None:
                server_proc.terminate()
                try:
                    server_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server_proc.kill()
                    server_proc.wait()
            shutil.rmtree(sock_dir, ignore_errors=True)

    print_summary(selected, records)


if __name__ == "__main__":
    main()
