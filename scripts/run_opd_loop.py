#!/usr/bin/env python3
"""Score OPD student rollouts against a teacher server, train an adapter, and reload the student."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INFER_BIN = REPO_ROOT / "target" / "release" / "droska-infer"
EVAL_GYM_SCRIPT = Path(__file__).resolve().parent / "eval_kodcode_gym.py"
ADAPTER_SUFFIX = ".drsklr02"
DEFAULT_SERVER_STARTUP_TIMEOUT = 300.0
DEFAULT_RPC_TIMEOUT = 900.0
DEFAULT_GYM_TASK_TIMEOUT = 1200


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as file_handle:
        file_handle.write(content)
        file_handle.flush()
        os.fsync(file_handle.fileno())
    os.replace(tmp_path, path)


def atomic_write_jsonl(path: Path, records: list[dict]) -> None:
    atomic_write_text(path, "".join(json.dumps(rec) + "\n" for rec in records))


def compute_score_positions(
    token_ids: list[int],
    assistant_mask: list[bool],
    student_logprobs: list[float],
    source: str,
) -> list[int]:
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
    return score_positions


def connect_addr(addr: str, timeout: float = DEFAULT_RPC_TIMEOUT) -> socket.socket:
    if addr.startswith("unix:"):
        sock_path = addr[len("unix:") :]
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(sock_path)
        return sock
    host, port_str = addr.rsplit(":", 1)
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return socket.create_connection((host, int(port_str)), timeout=timeout)


class InferClient:
    """Line-delimited JSON client for droska-infer serve (unix:PATH or HOST:PORT)."""

    def __init__(self, addr: str, timeout: float = DEFAULT_RPC_TIMEOUT) -> None:
        self.addr = addr
        self._sock = connect_addr(addr, timeout=timeout)
        self._reader = self._sock.makefile("r", encoding="utf-8", newline="\n")

    def __enter__(self) -> InferClient:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._reader.close()
        finally:
            self._sock.close()

    def _rpc(self, request: dict, expected_type: str) -> dict:
        payload = (json.dumps(request) + "\n").encode("utf-8")
        self._sock.sendall(payload)
        line = self._reader.readline()
        if not line:
            raise RuntimeError(
                f"Server at {self.addr} closed connection waiting for {expected_type!r}"
            )
        event = json.loads(line)
        event_type = event.get("type")
        if event_type == "error":
            raise RuntimeError(f"Server error from {self.addr}: {event['message']}")
        if event_type != expected_type:
            raise RuntimeError(
                f"Expected event {expected_type!r} from {self.addr}, got {event_type!r}: {event}"
            )
        return event

    def ping(self) -> dict:
        return self._rpc({"type": "ping"}, "pong")

    def score_sequence(
        self,
        token_ids: list[int],
        score_positions: list[int],
        top_k: int,
    ) -> dict:
        event = self._rpc(
            {
                "type": "score_sequence",
                "token_ids": token_ids,
                "score_positions": score_positions,
                "top_k": top_k,
            },
            "sequence_scores",
        )
        scores = event["scores"]
        if len(scores) != len(score_positions):
            raise RuntimeError(
                f"sequence_scores returned {len(scores)} entries, expected {len(score_positions)}"
            )
        for entry, pos in zip(scores, score_positions):
            if entry["position"] != pos:
                raise RuntimeError(
                    f"sequence_scores position mismatch: got {entry['position']}, expected {pos}"
                )
            expected_tok = token_ids[pos + 1]
            if entry["target_token"] != expected_tok:
                raise RuntimeError(
                    f"sequence_scores target_token mismatch at pos {pos}: "
                    f"got {entry['target_token']}, expected {expected_tok}"
                )
        return event

    def reload_adapter(self, path: str | None) -> dict:
        return self._rpc({"type": "reload_adapter", "path": path}, "adapter_reloaded")


def _handle_sigterm(_signum: int, _frame: object) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(128 + signal.SIGTERM)


def _append_log_marker(log_path: Path, label: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {label} ===\n")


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


def stop_process(proc: subprocess.Popen[str]) -> None:
    prev_sigterm = signal.signal(signal.SIGTERM, signal.SIG_IGN)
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
        signal.signal(signal.SIGTERM, prev_sigterm)


def _run_interruptible_subprocess(cmd: list[str], grace_timeout: float = 20.0) -> None:
    proc = subprocess.Popen(cmd)
    try:
        proc.wait()
    except BaseException:
        prev_sigterm = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=grace_timeout)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                except KeyboardInterrupt:
                    proc.kill()
                    proc.wait()
                    raise
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
        raise
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def start_infer_server(
    infer_bin: Path,
    model_dir: str,
    sock_path: Path,
    max_slots: int,
    adapter: str | None,
    role: str,
    stderr_log: Path,
    timeout: float,
) -> subprocess.Popen[str]:
    if not infer_bin.is_file():
        raise FileNotFoundError(f"droska-infer binary not found: {infer_bin}")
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
    stderr_log.parent.mkdir(parents=True, exist_ok=True)
    with stderr_log.open("a", encoding="utf-8") as err_fh:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=err_fh,
            text=True,
        )
    try:
        line = _read_ready_line(proc, timeout)
    except BaseException:
        stop_process(proc)
        raise
    if not line.startswith("READY listen=") or not sock_path.exists():
        stop_process(proc)
        stderr_out = (
            stderr_log.read_text(encoding="utf-8", errors="replace")
            if stderr_log.is_file()
            else ""
        )
        raise RuntimeError(
            f"{role} droska-infer serve failed to start (stdout={line!r}, rc={proc.returncode}): "
            f"{stderr_out[-1000:]}"
        )
    return proc


def start_teacher_server(
    infer_bin: Path,
    model_dir: str,
    sock_path: Path,
    stderr_log: Path,
    timeout: float,
) -> subprocess.Popen[str]:
    return start_infer_server(
        infer_bin=infer_bin,
        model_dir=model_dir,
        sock_path=sock_path,
        max_slots=1,
        adapter=None,
        role="Teacher",
        stderr_log=stderr_log,
        timeout=timeout,
    )


def load_rollouts(rollouts_path: Path) -> list[dict]:
    rows: list[dict] = []
    with rollouts_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_and_validate_rollouts(rollouts_path: Path) -> tuple[list[tuple[dict, list[int]]], int]:
    if not rollouts_path.is_file():
        raise FileNotFoundError(f"Rollouts file not found: {rollouts_path}")
    rollouts = load_rollouts(rollouts_path)
    scorable: list[tuple[dict, list[int]]] = []
    skipped = 0
    for idx, rollout in enumerate(rollouts):
        task_id = rollout["task_id"]
        passed = rollout["passed"]
        if not isinstance(task_id, str):
            raise ValueError(f"{rollouts_path}:{idx + 1}: task_id must be a string")
        if not isinstance(passed, bool):
            raise ValueError(f"{rollouts_path}:{idx + 1}: passed must be a boolean")
        token_ids = rollout["token_ids"]
        assistant_mask = rollout["assistant_mask"]
        student_logprobs = rollout["student_logprobs"]
        score_positions = compute_score_positions(
            token_ids,
            assistant_mask,
            student_logprobs,
            f"{rollouts_path}:{idx + 1}",
        )
        if not score_positions:
            skipped += 1
            continue
        scorable.append((rollout, score_positions))
    if not scorable:
        raise RuntimeError(f"No scorable rollouts found in {rollouts_path}")
    return scorable, skipped


def score_rollouts(
    rollouts_path: Path,
    scored_out_path: Path,
    teacher_addr: str | None,
    teacher_model_dir: str | None,
    infer_bin: Path,
    top_k: int,
    rpc_timeout: float,
    server_startup_timeout: float,
) -> list[dict]:
    scorable, skipped = load_and_validate_rollouts(rollouts_path)
    sock_dir: Path | None = None
    teacher_proc: subprocess.Popen[str] | None = None
    scored: list[dict] = []
    try:
        if teacher_addr is None:
            assert teacher_model_dir is not None
            sock_dir = Path(tempfile.mkdtemp(prefix="droska-opd-teacher-"))
            os.chmod(sock_dir, 0o700)
            sock_path = sock_dir / "teacher.sock"
            stderr_log = scored_out_path.parent / "teacher_server.log"
            _append_log_marker(stderr_log, f"teacher start ({rollouts_path.name})")
            teacher_proc = start_teacher_server(
                infer_bin,
                teacher_model_dir,
                sock_path,
                stderr_log=stderr_log,
                timeout=server_startup_timeout,
            )
            active_addr = f"unix:{sock_path}"
        else:
            active_addr = teacher_addr

        with InferClient(active_addr, timeout=rpc_timeout) as client:
            pong = client.ping()
            print(
                f"Connected to teacher at {active_addr} (max_slots={pong['max_slots']}, top_k={top_k})",
                flush=True,
            )
            for rollout, score_positions in scorable:
                token_ids = rollout["token_ids"]
                assistant_mask = rollout["assistant_mask"]
                student_logprobs = rollout["student_logprobs"]
                resp = client.score_sequence(token_ids, score_positions, top_k=top_k)
                scored.append(
                    {
                        "task_id": rollout["task_id"],
                        "passed": bool(rollout["passed"]),
                        "token_ids": token_ids,
                        "assistant_mask": assistant_mask,
                        "student_logprobs": [float(lp) for lp in student_logprobs],
                        "teacher_scores": resp["scores"],
                    }
                )
        if teacher_proc is not None and teacher_proc.poll() is not None:
            raise RuntimeError(
                f"Teacher server exited unexpectedly with code {teacher_proc.returncode} (see {stderr_log})"
            )
    finally:
        if teacher_proc is not None:
            stop_process(teacher_proc)
        if sock_dir is not None:
            shutil.rmtree(sock_dir, ignore_errors=True)

    atomic_write_jsonl(scored_out_path, scored)
    print(
        f"Scored {len(scored)} rollouts (skipped={skipped}) -> {scored_out_path}",
        flush=True,
    )
    return scored


def snapshot_adapters(watch_dir: Path) -> dict[Path, tuple[int, int, int]]:
    snap: dict[Path, tuple[int, int, int]] = {}
    for path in watch_dir.glob(f"*{ADAPTER_SUFFIX}"):
        if path.name.startswith("."):
            continue
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            snap[path] = (st.st_ino, st.st_mtime_ns, st.st_size)
    return snap


def wait_for_updated_adapter(
    watch_dir: Path,
    before: dict[Path, tuple[int, int, int]],
    timeout: float,
    poll_interval: float,
) -> Path:
    deadline = time.monotonic() + timeout
    while True:
        updated: list[tuple[int, str, Path]] = []
        for path in watch_dir.glob(f"*{ADAPTER_SUFFIX}"):
            if path.name.startswith("."):
                continue
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            sig = (st.st_ino, st.st_mtime_ns, st.st_size)
            if before.get(path) != sig:
                updated.append((st.st_mtime_ns, path.name, path))
        if updated:
            updated.sort()
            return updated[-1][2]
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout}s waiting for updated *{ADAPTER_SUFFIX} in {watch_dir}"
            )
        time.sleep(poll_interval)


def run_train_opd(
    infer_bin: Path,
    student_model_dir: str,
    scored_path: Path,
    out_adapter: Path,
    in_adapter: str | None,
    mode: str,
    fkl_weight: float,
    temperature: float,
    rank: int,
    alpha: float,
    lr: float,
    max_grad_norm: float,
    steps: int,
) -> Path:
    if not infer_bin.is_file():
        raise FileNotFoundError(f"droska-infer binary not found: {infer_bin}")
    out_adapter.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(infer_bin),
        "train-opd",
        "--model-dir",
        student_model_dir,
        "--rollouts",
        str(scored_path),
        "--out-adapter",
        str(out_adapter),
    ]
    if in_adapter is not None:
        cmd.extend(["--in-adapter", in_adapter])
    cmd.extend(
        [
            "--mode",
            mode,
            "--fkl-weight",
            str(fkl_weight),
            "--temperature",
            str(temperature),
            "--rank",
            str(rank),
            "--alpha",
            str(alpha),
            "--lr",
            str(lr),
            "--max-grad-norm",
            str(max_grad_norm),
            "--steps",
            str(steps),
        ]
    )
    print(f"Running: {' '.join(cmd)}", flush=True)
    _run_interruptible_subprocess(cmd)
    if not out_adapter.is_file():
        raise RuntimeError(f"train-opd completed without creating {out_adapter}")
    return out_adapter


def publish_watch_dir_batch(
    watch_dir: Path,
    scored: list[dict],
    adapter_timeout: float,
    poll_interval: float,
) -> Path:
    watch_dir.mkdir(parents=True, exist_ok=True)
    before = snapshot_adapters(watch_dir)
    batch_path = watch_dir / f"scored_{time.time_ns()}.jsonl"
    atomic_write_jsonl(batch_path, scored)
    print(f"Published scored batch -> {batch_path}", flush=True)
    adapter_path = wait_for_updated_adapter(
        watch_dir,
        before=before,
        timeout=adapter_timeout,
        poll_interval=poll_interval,
    )
    print(f"Detected updated adapter -> {adapter_path}", flush=True)
    return adapter_path


def reload_student_adapter(
    student_addr: str,
    adapter_path: Path,
    rpc_timeout: float,
) -> dict:
    with InferClient(student_addr, timeout=rpc_timeout) as client:
        pong = client.ping()
        event = client.reload_adapter(str(adapter_path.resolve()))
    print(
        f"Reloaded student at {student_addr} (max_slots={pong['max_slots']}) -> "
        f"path={event['path']} format={event['format']}",
        flush=True,
    )
    return event


def run_merge_adapter(
    infer_bin: Path,
    student_model_dir: str,
    adapter_path: Path,
    merge_out_dir: Path,
    merge_format: str,
) -> None:
    if not infer_bin.is_file():
        raise FileNotFoundError(f"droska-infer binary not found: {infer_bin}")
    cmd = [
        str(infer_bin),
        "merge-adapter",
        "--model-dir",
        student_model_dir,
        "--adapter",
        str(adapter_path),
        "--out-dir",
        str(merge_out_dir),
        "--format",
        merge_format,
    ]
    print(f"Running: {' '.join(cmd)}", flush=True)
    _run_interruptible_subprocess(cmd)


def _validate_numeric_args(args: argparse.Namespace) -> None:
    if not (math.isfinite(args.fkl_weight) and 0.0 <= args.fkl_weight <= 1.0):
        raise SystemExit("error: --fkl-weight must be finite and in [0.0, 1.0]")
    for flag, val in (
        ("--temperature", args.temperature),
        ("--alpha", args.alpha),
        ("--lr", args.lr),
        ("--max-grad-norm", args.max_grad_norm),
        ("--gym-task-timeout", args.gym_task_timeout),
        ("--rpc-timeout", args.rpc_timeout),
        ("--server-startup-timeout", args.server_startup_timeout),
        ("--adapter-timeout", args.adapter_timeout),
        ("--poll-interval", args.poll_interval),
    ):
        if not (math.isfinite(val) and val > 0.0):
            raise SystemExit(f"error: {flag} must be finite and > 0")
    for flag, val in (
        ("--rank", args.rank),
        ("--steps", args.steps),
        ("--gym-max-ticks", args.gym_max_ticks),
    ):
        if val < 1:
            raise SystemExit(f"error: {flag} must be >= 1")


def _validate_merge_args(args: argparse.Namespace) -> None:
    if args.merge_out_dir is None:
        return
    if args.student_model_dir is None:
        raise SystemExit("error: --merge-out-dir requires --student-model-dir")
    if Path(args.merge_out_dir).resolve() == Path(args.student_model_dir).resolve():
        raise SystemExit("error: --merge-out-dir must differ from --student-model-dir")


def _validate_common_paths(args: argparse.Namespace, infer_bin: Path, trainer: str) -> None:
    if args.teacher_model_dir is not None and not Path(args.teacher_model_dir).is_dir():
        raise SystemExit(f"error: --teacher-model-dir not found: {args.teacher_model_dir}")
    if args.student_model_dir is not None and not Path(args.student_model_dir).is_dir():
        raise SystemExit(f"error: --student-model-dir not found: {args.student_model_dir}")
    if args.in_adapter is not None and not Path(args.in_adapter).is_file():
        raise SystemExit(f"error: --in-adapter not found: {args.in_adapter}")
    if args.teacher_addr is not None and args.teacher_addr.startswith("unix:"):
        sock_str = args.teacher_addr[len("unix:") :]
        if not sock_str:
            raise SystemExit("error: --teacher-addr unix: path must be non-empty")
        sock = Path(sock_str)
        if not sock.exists():
            raise SystemExit(f"error: teacher socket not found: {sock}")
    if args.student_addr is not None and args.student_addr.startswith("unix:"):
        sock_str = args.student_addr[len("unix:") :]
        if not sock_str:
            raise SystemExit("error: --student-addr unix: path must be non-empty")
        sock = Path(sock_str)
        if not sock.exists():
            raise SystemExit(f"error: student socket not found: {sock}")
    needs_infer_bin = (
        args.teacher_addr is None
        or (args.rounds is not None and args.student_addr is None)
        or trainer == "droska-infer"
        or args.merge_out_dir is not None
    )
    if needs_infer_bin and not infer_bin.is_file():
        raise SystemExit(f"error: droska-infer binary not found: {infer_bin}")


def run_multi_round(
    args: argparse.Namespace,
    infer_bin: Path,
    top_k: int,
) -> None:
    if args.rounds < 1:
        raise SystemExit("error: --rounds must be >= 1")
    trainer = args.trainer or "droska-infer"
    if trainer == "droska-infer":
        if args.student_model_dir is None:
            raise SystemExit("error: --rounds with --trainer droska-infer requires --student-model-dir")
    elif args.watch_dir is None:
        raise SystemExit("error: --rounds with --trainer watch-dir requires --watch-dir")
    if args.student_addr is None and args.student_model_dir is None:
        raise SystemExit("error: --rounds requires --student-model-dir or --student-addr")
    if args.student_addr is not None and (
        not args.student_addr.startswith("unix:") or not args.student_addr[len("unix:") :]
    ):
        raise SystemExit(
            f"error: --rounds mode requires --student-addr to use unix:<path> (got {args.student_addr!r})"
        )
    for flag, val in (
        ("--work-dir", args.work_dir),
        ("--gym-run-name", args.gym_run_name),
        ("--gym-tasks-per-round", args.gym_tasks_per_round),
        ("--droska-bin", args.droska_bin),
    ):
        if val is None:
            raise SystemExit(f"error: --rounds mode requires {flag}")
    if args.gym_tasks_per_round < 1:
        raise SystemExit("error: --gym-tasks-per-round must be >= 1")
    if args.gym_jobs < 1:
        raise SystemExit("error: --gym-jobs must be >= 1")
    if args.gym_start < 0:
        raise SystemExit("error: --gym-start must be >= 0")
    if args.gym_max_tokens is not None and args.gym_max_tokens < 1:
        raise SystemExit("error: --gym-max-tokens must be >= 1")
    if args.gym_seed != 0 and not args.gym_shuffle:
        raise SystemExit("error: --gym-seed requires --gym-shuffle")
    _validate_common_paths(args, infer_bin, trainer)
    droska_bin = Path(args.droska_bin).resolve()
    if not droska_bin.is_file():
        raise SystemExit(f"error: --droska-bin not found: {droska_bin}")
    if args.gym_dataset is not None and not Path(args.gym_dataset).is_file():
        raise SystemExit(f"error: --gym-dataset not found: {args.gym_dataset}")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    gym_runs_dir = work_dir / "gym_runs"
    student_log = work_dir / "student_server.log"
    teacher_log = work_dir / "teacher_server.log"

    sock_dir = Path(tempfile.mkdtemp(prefix="droska-opd-"))
    os.chmod(sock_dir, 0o700)
    student_sock = sock_dir / "student.sock"
    teacher_sock = sock_dir / "teacher.sock"
    current_adapter: str | None = args.in_adapter
    final_adapter: Path | None = None

    try:
        if args.student_addr is not None and args.in_adapter is not None:
            reload_student_adapter(
                student_addr=args.student_addr,
                adapter_path=Path(args.in_adapter),
                rpc_timeout=args.rpc_timeout,
            )

        for round_idx in range(1, args.rounds + 1):
            start = args.gym_start + (round_idx - 1) * args.gym_tasks_per_round
            round_run_name = f"{args.gym_run_name}_r{round_idx}"

            # 1. Rollout phase: start local student only for this phase unless external --student-addr was supplied.
            student_proc: subprocess.Popen[str] | None = None
            try:
                if args.student_addr is None:
                    student_sock.unlink(missing_ok=True)
                    _append_log_marker(student_log, f"round {round_idx}/{args.rounds} student start")
                    student_proc = start_infer_server(
                        infer_bin=infer_bin,
                        model_dir=args.student_model_dir,
                        sock_path=student_sock,
                        max_slots=args.gym_jobs,
                        adapter=current_adapter,
                        role="Student",
                        stderr_log=student_log,
                        timeout=args.server_startup_timeout,
                    )
                    active_student_addr = f"unix:{student_sock}"
                    print(
                        f"[round {round_idx}/{args.rounds}] Started student server at {active_student_addr} "
                        f"(max_slots={args.gym_jobs}, adapter={current_adapter}, pid={student_proc.pid})",
                        flush=True,
                    )
                else:
                    active_student_addr = args.student_addr

                gym_cmd = [
                    sys.executable,
                    str(EVAL_GYM_SCRIPT),
                    "--runs-dir",
                    str(gym_runs_dir),
                    "--run-name",
                    round_run_name,
                    "--fresh",
                    "--infer-addr",
                    active_student_addr,
                    "--droska-bin",
                    str(droska_bin),
                    "--start",
                    str(start),
                    "--limit",
                    str(args.gym_tasks_per_round),
                    "--jobs",
                    str(args.gym_jobs),
                    "--max-ticks",
                    str(args.gym_max_ticks),
                    "--task-timeout",
                    str(args.gym_task_timeout),
                    "--server-startup-timeout",
                    str(args.server_startup_timeout),
                    "--seed",
                    str(args.gym_seed),
                ]
                if args.gym_shuffle:
                    gym_cmd.append("--shuffle")
                if args.gym_max_tokens is not None:
                    gym_cmd.extend(["--max-tokens", str(args.gym_max_tokens)])
                if args.gym_dataset is not None:
                    gym_cmd.extend(["--dataset-path", args.gym_dataset])
                if args.gym_subset is not None:
                    gym_cmd.extend(["--subset", args.gym_subset])
                if args.gym_difficulty is not None:
                    gym_cmd.extend(["--difficulty", args.gym_difficulty])
                if args.gym_style is not None:
                    gym_cmd.extend(["--style", args.gym_style])

                print(
                    f"[round {round_idx}/{args.rounds}] Running: {' '.join(gym_cmd)}",
                    flush=True,
                )
                _run_interruptible_subprocess(gym_cmd)
                if student_proc is not None and student_proc.poll() is not None:
                    raise RuntimeError(
                        f"Student server exited unexpectedly mid-round with code {student_proc.returncode} (see {student_log})"
                    )
            finally:
                if student_proc is not None:
                    stop_process(student_proc)
                    student_sock.unlink(missing_ok=True)

            # 2. Scoring phase: validate rollouts before launching teacher server.
            rollouts_path = gym_runs_dir / round_run_name / "opd_rollouts.jsonl"
            load_and_validate_rollouts(rollouts_path)
            scored_path = work_dir / f"scored_r{round_idx}.jsonl"
            teacher_proc: subprocess.Popen[str] | None = None
            try:
                if args.teacher_addr is None:
                    teacher_sock.unlink(missing_ok=True)
                    _append_log_marker(teacher_log, f"round {round_idx}/{args.rounds} teacher start")
                    teacher_proc = start_infer_server(
                        infer_bin=infer_bin,
                        model_dir=args.teacher_model_dir,
                        sock_path=teacher_sock,
                        max_slots=1,
                        adapter=None,
                        role="Teacher",
                        stderr_log=teacher_log,
                        timeout=args.server_startup_timeout,
                    )
                    active_teacher_addr = f"unix:{teacher_sock}"
                    print(
                        f"[round {round_idx}/{args.rounds}] Started teacher server at {active_teacher_addr} "
                        f"(pid={teacher_proc.pid})",
                        flush=True,
                    )
                else:
                    active_teacher_addr = args.teacher_addr

                scored = score_rollouts(
                    rollouts_path=rollouts_path,
                    scored_out_path=scored_path,
                    teacher_addr=active_teacher_addr,
                    teacher_model_dir=None,
                    infer_bin=infer_bin,
                    top_k=top_k,
                    rpc_timeout=args.rpc_timeout,
                    server_startup_timeout=args.server_startup_timeout,
                )
                if teacher_proc is not None and teacher_proc.poll() is not None:
                    raise RuntimeError(
                        f"Teacher server exited unexpectedly mid-round with code {teacher_proc.returncode} (see {teacher_log})"
                    )
            finally:
                if teacher_proc is not None:
                    stop_process(teacher_proc)
                    teacher_sock.unlink(missing_ok=True)

            # 3. Training phase.
            if trainer == "droska-infer":
                out_adapter = run_train_opd(
                    infer_bin=infer_bin,
                    student_model_dir=args.student_model_dir,
                    scored_path=scored_path,
                    out_adapter=work_dir / f"adapter_r{round_idx}{ADAPTER_SUFFIX}",
                    in_adapter=current_adapter,
                    mode=args.mode,
                    fkl_weight=args.fkl_weight,
                    temperature=args.temperature,
                    rank=args.rank,
                    alpha=args.alpha,
                    lr=args.lr,
                    max_grad_norm=args.max_grad_norm,
                    steps=args.steps,
                )
            else:
                out_adapter = publish_watch_dir_batch(
                    watch_dir=Path(args.watch_dir),
                    scored=scored,
                    adapter_timeout=args.adapter_timeout,
                    poll_interval=args.poll_interval,
                )

            # 4. Reload external student server; local student restarts with --adapter next round.
            if args.student_addr is not None:
                reload_student_adapter(
                    student_addr=args.student_addr,
                    adapter_path=out_adapter,
                    rpc_timeout=args.rpc_timeout,
                )
            current_adapter = str(out_adapter)
            final_adapter = out_adapter
            print(
                f"[round {round_idx}/{args.rounds}] Completed: "
                f"scored={len(scored)} adapter={out_adapter}",
                flush=True,
            )
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)

    if args.merge_out_dir is not None:
        assert final_adapter is not None
        run_merge_adapter(
            infer_bin=infer_bin,
            student_model_dir=args.student_model_dir,
            adapter_path=final_adapter,
            merge_out_dir=Path(args.merge_out_dir),
            merge_format=args.merge_format,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", default=None, help="Input opd_rollouts.jsonl path (single-round mode)")
    parser.add_argument(
        "--scored-out",
        default=None,
        help="Output scored_opd_rollouts.jsonl path (defaults beside --rollouts)",
    )
    parser.add_argument("--rounds", type=int, default=None, help="Number of OPD rounds (multi-round mode)")
    parser.add_argument("--gym-dataset", default=None)
    parser.add_argument("--gym-run-name", default=None)
    parser.add_argument("--gym-tasks-per-round", type=int, default=None)
    parser.add_argument("--droska-bin", default=None)
    parser.add_argument("--gym-jobs", type=int, default=1)
    parser.add_argument("--gym-max-ticks", type=int, default=25)
    parser.add_argument("--gym-max-tokens", type=int, default=None)
    parser.add_argument("--gym-task-timeout", type=int, default=DEFAULT_GYM_TASK_TIMEOUT)
    parser.add_argument("--gym-start", type=int, default=0)
    parser.add_argument("--gym-shuffle", action="store_true")
    parser.add_argument("--gym-subset", default=None)
    parser.add_argument("--gym-difficulty", default=None)
    parser.add_argument("--gym-style", default=None)
    parser.add_argument("--gym-seed", type=int, default=0)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--merge-out-dir", default=None)
    parser.add_argument(
        "--merge-format",
        choices=("preserve", "bf16", "w8"),
        default="preserve",
    )
    teacher_group = parser.add_mutually_exclusive_group(required=True)
    teacher_group.add_argument("--teacher-addr", default=None)
    teacher_group.add_argument("--teacher-model-dir", default=None)
    parser.add_argument("--student-addr", default=None)
    parser.add_argument("--droska-infer-bin", default=str(DEFAULT_INFER_BIN))
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)
    parser.add_argument(
        "--server-startup-timeout",
        type=float,
        default=DEFAULT_SERVER_STARTUP_TIMEOUT,
    )
    parser.add_argument(
        "--trainer",
        choices=("droska-infer", "watch-dir"),
        default=None,
    )
    # droska-infer trainer flags (matching shared train-opd CLI contract)
    parser.add_argument("--student-model-dir", default=None)
    parser.add_argument("--out-adapter", default=None)
    parser.add_argument("--in-adapter", default=None)
    parser.add_argument("--mode", choices=("scalar-rkl", "topk-hybrid"), default="topk-hybrid")
    parser.add_argument("--fkl-weight", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=1)
    # watch-dir trainer flags
    parser.add_argument("--watch-dir", default=None)
    parser.add_argument("--adapter-timeout", type=float, default=300.0)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        args = parse_args()
        if (args.rollouts is None) == (args.rounds is None):
            raise SystemExit("error: specify exactly one of --rollouts or --rounds")

        top_k = args.top_k
        if top_k is None:
            top_k = 0 if args.mode == "scalar-rkl" else 64
        if top_k < 0:
            raise SystemExit("error: --top-k must be >= 0")
        if args.mode == "topk-hybrid" and top_k < 1:
            raise SystemExit("error: --mode topk-hybrid requires --top-k >= 1")
        _validate_numeric_args(args)
        _validate_merge_args(args)

        infer_bin = Path(args.droska_infer_bin).resolve()
        if args.rounds is not None:
            run_multi_round(args=args, infer_bin=infer_bin, top_k=top_k)
            return

        if args.student_addr is None:
            raise SystemExit("error: --rollouts mode requires --student-addr")
        if args.trainer is None:
            raise SystemExit("error: --rollouts mode requires --trainer")
        if args.trainer == "droska-infer":
            if args.student_model_dir is None or args.out_adapter is None:
                raise SystemExit(
                    "error: --trainer droska-infer requires --student-model-dir and --out-adapter"
                )
        else:
            if args.watch_dir is None:
                raise SystemExit("error: --trainer watch-dir requires --watch-dir")
        _validate_common_paths(args, infer_bin, args.trainer)

        rollouts_path = Path(args.rollouts)
        if not rollouts_path.is_file():
            raise SystemExit(f"error: --rollouts file not found: {rollouts_path}")
        scored_out_path = (
            Path(args.scored_out)
            if args.scored_out is not None
            else rollouts_path.parent / "scored_opd_rollouts.jsonl"
        )

        scored = score_rollouts(
            rollouts_path=rollouts_path,
            scored_out_path=scored_out_path,
            teacher_addr=args.teacher_addr,
            teacher_model_dir=args.teacher_model_dir,
            infer_bin=infer_bin,
            top_k=top_k,
            rpc_timeout=args.rpc_timeout,
            server_startup_timeout=args.server_startup_timeout,
        )

        if args.trainer == "droska-infer":
            adapter_path = run_train_opd(
                infer_bin=infer_bin,
                student_model_dir=args.student_model_dir,
                scored_path=scored_out_path,
                out_adapter=Path(args.out_adapter),
                in_adapter=args.in_adapter,
                mode=args.mode,
                fkl_weight=args.fkl_weight,
                temperature=args.temperature,
                rank=args.rank,
                alpha=args.alpha,
                lr=args.lr,
                max_grad_norm=args.max_grad_norm,
                steps=args.steps,
            )
        else:
            adapter_path = publish_watch_dir_batch(
                watch_dir=Path(args.watch_dir),
                scored=scored,
                adapter_timeout=args.adapter_timeout,
                poll_interval=args.poll_interval,
            )

        reload_student_adapter(
            student_addr=args.student_addr,
            adapter_path=adapter_path,
            rpc_timeout=args.rpc_timeout,
        )
        if args.merge_out_dir is not None:
            run_merge_adapter(
                infer_bin=infer_bin,
                student_model_dir=args.student_model_dir,
                adapter_path=adapter_path,
                merge_out_dir=Path(args.merge_out_dir),
                merge_format=args.merge_format,
            )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    main()
