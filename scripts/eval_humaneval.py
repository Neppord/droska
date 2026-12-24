#!/usr/bin/env python3
"""Run OpenAI HumanEval tasks through droska and grade solutions in isolated Docker."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
DATASET_PATH = REPO_ROOT / "benchmarks" / "humaneval" / "HumanEval.jsonl.gz"
RUNS_DIR = REPO_ROOT / "benchmarks" / "humaneval" / "runs"
DOCKER_IMAGE = "python:3.12-slim"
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
    "  - sim\n"
    "  - python\n"
    "review_gate:\n"
    "  tool: python__run_doctests\n"
    "  args:\n"
    "    path: solution.py\n"
    "  max_revisions: 2\n"
)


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
        print(f"Pulling Docker image {DOCKER_IMAGE} ...", flush=True)
        subprocess.run(["docker", "pull", DOCKER_IMAGE], check=True)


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


def grade_solution(task_dir: Path, problem: dict) -> tuple[bool, str | None]:
    solution_path = task_dir / "solution.py"
    if not solution_path.is_file():
        return False, "solution.py missing"
    solution_src = solution_path.read_text(encoding="utf-8")
    entry_point = problem["entry_point"]
    payload = f"{solution_src}\n\n{problem['test']}\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "--memory=512m",
                "--cpus=1",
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
        return False, f"docker grading timed out after {DEFAULT_GRADE_TIMEOUT_SEC}s"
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
    droska_bin: str,
    model: str,
    model_dir: str | None,
    infer_addr: str | None,
    max_ticks: int,
    task_timeout: int,
    env: dict[str, str],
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
    stats_path = run_dir / "active" / f"{slug}.stats.json"
    atomic_write_json(
        active_path,
        {
            "task_id": task_id,
            "entry_point": entry_point,
            "started_at_unix": time.time(),
            "pid": os.getpid(),
        },
    )
    droska_exit_code: int | None = None
    droska_error: str | None = None

    try:
        with log_path.open("w", encoding="utf-8") as log_fh:
            goal_proc = subprocess.run(
                [droska_bin, "goal", "--root", str(task_dir), "--", goal_prompt],
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            if goal_proc.returncode != 0:
                droska_exit_code = goal_proc.returncode
                droska_error = f"droska goal exited with {goal_proc.returncode}"
            else:
                try:
                    cmd = [
                        droska_bin,
                        "run",
                        "--root",
                        str(task_dir),
                        "--until-done",
                        "--max-ticks",
                        str(max_ticks),
                    ]
                    if infer_addr is not None:
                        cmd.extend(["--infer-addr", infer_addr])
                    elif model_dir is not None:
                        cmd.extend(["--model-dir", model_dir])
                    else:
                        cmd.extend(["--pi", "--pi-model", model])
                    task_env = dict(env)
                    task_env["DROSKA_STATS_FILE"] = str(stats_path)
                    run_proc = subprocess.run(
                        cmd,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        text=True,
                        env=task_env,
                        timeout=task_timeout,
                    )
                    droska_exit_code = run_proc.returncode
                    if run_proc.returncode != 0:
                        droska_error = f"droska run exited with {run_proc.returncode}"
                except subprocess.TimeoutExpired:
                    droska_exit_code = -1
                    droska_error = f"droska run timed out after {task_timeout}s"

        duration_sec = round(time.monotonic() - started, 2)
        if droska_error is not None:
            log_tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            error_lines = [line for line in log_tail if line.startswith("error:")]
            if error_lines:
                droska_error = error_lines[-1][:400]

        grade_passed, grade_error = grade_solution(task_dir, problem)
        sim_tickets = count_files(task_dir / ".sim", ".md")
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
        stats_path.unlink(missing_ok=True)
        active_path.unlink(missing_ok=True)

    return {
        "task_id": task_id,
        "entry_point": entry_point,
        "droska_exit_code": droska_exit_code,
        "passed": passed,
        "duration_sec": duration_sec,
        "sim_tickets": sim_tickets,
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
        f"| droska_rc={rec['droska_exit_code']} | sim={rec['sim_tickets']} "
        f"| transcripts={rec['transcripts']}",
        flush=True,
    )


def print_summary(selected: list[dict], records: dict[str, dict]) -> None:
    ordered = [records[p["task_id"]] for p in selected if p["task_id"] in records]
    total = len(ordered)
    passed = sum(1 for r in ordered if r["passed"])
    pct = (100.0 * passed / total) if total else 0.0
    avg_sec = (sum(r["duration_sec"] for r in ordered) / total) if total else 0.0
    total_sim = sum(r["sim_tickets"] for r in ordered)
    total_tr = sum(r["transcripts"] for r in ordered)

    print("\n=== HumanEval Summary ===")
    print(
        f"pass@1 = {passed}/{total} ({pct:.1f}%) | avg_duration={avg_sec:.1f}s "
        f"| total_sim={total_sim} | total_transcripts={total_tr}"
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
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--max-ticks", type=int, default=DEFAULT_MAX_TICKS)
    parser.add_argument("--task-timeout", type=int, default=DEFAULT_TASK_TIMEOUT_SEC)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--droska-bin", default=str(DEFAULT_DROSKA_BIN))
    return parser.parse_args()


def start_infer_server(
    droska_bin: str,
    model_dir: str,
    max_slots: int,
    run_dir: Path,
    env: dict[str, str],
) -> tuple[subprocess.Popen[str], str]:
    infer_bin = Path(droska_bin).resolve().parent / "droska-infer"
    if not infer_bin.is_file():
        raise FileNotFoundError(f"Expected droska-infer binary next to {droska_bin}: {infer_bin}")
    stderr_log = run_dir / "infer_server.log"
    err_fh = stderr_log.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(infer_bin),
            "serve",
            "--model-dir",
            model_dir,
            "--listen",
            "127.0.0.1:0",
            "--max-slots",
            str(max_slots),
        ],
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
    if not line.startswith("READY listen="):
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
            f"droska-infer serve failed to start (stdout={line!r}, rc={proc.returncode}): {stderr_tail}"
        )
    parts = dict(tok.split("=", 1) for tok in line[len("READY ") :].split() if "=" in tok)
    addr = parts["listen"]
    print(f"Started shared droska-infer server at {addr} (max_slots={max_slots}, pid={proc.pid})", flush=True)
    return proc, addr


def main() -> None:
    args = parse_args()
    tasks = ensure_dataset()
    ensure_docker_image()

    end = args.start + args.limit if args.limit is not None else len(tasks)
    selected = tasks[args.start : end]

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"
    records = load_existing_results(results_path)
    pending = [p for p in selected if p["task_id"] not in records]

    target_desc = f"model_dir={args.model_dir}" if args.model_dir is not None else f"model={args.model}"
    atomic_write_json(
        run_dir / "manifest.json",
        {
            "run_name": args.run_name,
            "benchmark": "humaneval",
            "target": target_desc,
            "started_at_unix": time.time(),
            "max_ticks": args.max_ticks,
            "task_timeout_sec": args.task_timeout,
            "jobs": args.jobs,
            "tasks": [
                {"task_id": p["task_id"], "entry_point": p["entry_point"]}
                for p in selected
            ],
        },
    )
    print(
        f"Run '{args.run_name}': {len(selected)} selected, "
        f"{len(selected) - len(pending)} cached, {len(pending)} pending "
        f"({target_desc}, max_ticks={args.max_ticks}, jobs={args.jobs})",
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
        infer_proc: subprocess.Popen[str] | None = None
        infer_addr: str | None = None
        try:
            if args.model_dir is not None and args.jobs > 1:
                infer_proc, infer_addr = start_infer_server(
                    args.droska_bin,
                    args.model_dir,
                    args.jobs,
                    run_dir,
                    env,
                )
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                futures = [
                    pool.submit(
                        run_task,
                        problem,
                        run_dir,
                        args.droska_bin,
                        args.model,
                        args.model_dir,
                        infer_addr,
                        args.max_ticks,
                        args.task_timeout,
                        env,
                    )
                    for problem in pending
                ]
                for fut in as_completed(futures):
                    handle_record(fut.result())
        finally:
            if infer_proc is not None and infer_proc.poll() is None:
                infer_proc.terminate()
                try:
                    infer_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    infer_proc.kill()
                    infer_proc.wait()

    print_summary(selected, records)


if __name__ == "__main__":
    main()
