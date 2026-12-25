#!/usr/bin/env python3
"""Score OPD student rollouts against a teacher server, train an adapter, and reload the student."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INFER_BIN = REPO_ROOT / "target" / "release" / "droska-infer"
ADAPTER_SUFFIX = ".drsklr02"


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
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


def connect_addr(addr: str, timeout: float = 300.0) -> socket.socket:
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

    def __init__(self, addr: str, timeout: float = 300.0) -> None:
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


def start_teacher_server(
    infer_bin: Path,
    model_dir: str,
    sock_path: Path,
    timeout: float = 180.0,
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
        "1",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + timeout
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
        stderr_out = ""
        if proc.poll() is None:
            proc.terminate()
            try:
                _, stderr_out = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                _, stderr_out = proc.communicate()
        else:
            assert proc.stderr is not None
            stderr_out = proc.stderr.read()
        raise RuntimeError(
            f"Teacher droska-infer serve failed to start (stdout={line!r}, rc={proc.returncode}): "
            f"{stderr_out[-1000:]}"
        )
    return proc


def load_rollouts(rollouts_path: Path) -> list[dict]:
    rows: list[dict] = []
    with rollouts_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def score_rollouts(
    rollouts_path: Path,
    scored_out_path: Path,
    teacher_addr: str | None,
    teacher_model_dir: str | None,
    infer_bin: Path,
    top_k: int,
    rpc_timeout: float,
) -> list[dict]:
    rollouts = load_rollouts(rollouts_path)
    sock_dir: Path | None = None
    teacher_proc: subprocess.Popen[str] | None = None
    if teacher_addr is None:
        assert teacher_model_dir is not None
        sock_dir = Path(tempfile.mkdtemp(prefix="droska-opd-teacher-"))
        os.chmod(sock_dir, 0o700)
        sock_path = sock_dir / "teacher.sock"
        teacher_proc = start_teacher_server(infer_bin, teacher_model_dir, sock_path)
        active_addr = f"unix:{sock_path}"
    else:
        active_addr = teacher_addr

    scored: list[dict] = []
    skipped = 0
    try:
        with InferClient(active_addr, timeout=rpc_timeout) as client:
            pong = client.ping()
            print(
                f"Connected to teacher at {active_addr} (max_slots={pong['max_slots']}, top_k={top_k})",
                flush=True,
            )
            for idx, rollout in enumerate(rollouts):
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
    finally:
        if teacher_proc is not None and teacher_proc.poll() is None:
            teacher_proc.terminate()
            try:
                teacher_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                teacher_proc.kill()
                teacher_proc.wait()
        if sock_dir is not None:
            shutil.rmtree(sock_dir, ignore_errors=True)

    atomic_write_jsonl(scored_out_path, scored)
    print(
        f"Scored {len(scored)} rollouts (skipped={skipped}) -> {scored_out_path}",
        flush=True,
    )
    return scored


def snapshot_adapters(watch_dir: Path) -> dict[Path, tuple[int, int]]:
    snap: dict[Path, tuple[int, int]] = {}
    for path in watch_dir.glob(f"*{ADAPTER_SUFFIX}"):
        if path.is_file():
            st = path.stat()
            snap[path] = (st.st_mtime_ns, st.st_size)
    return snap


def wait_for_updated_adapter(
    watch_dir: Path,
    before: dict[Path, tuple[int, int]],
    timeout: float,
    poll_interval: float,
) -> Path:
    deadline = time.monotonic() + timeout
    while True:
        updated: list[tuple[int, str, Path]] = []
        for path in watch_dir.glob(f"*{ADAPTER_SUFFIX}"):
            if not path.is_file():
                continue
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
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
    subprocess.run(cmd, check=True)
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, help="Input opd_rollouts.jsonl path")
    parser.add_argument(
        "--scored-out",
        default=None,
        help="Output scored_opd_rollouts.jsonl path (defaults beside --rollouts)",
    )
    teacher_group = parser.add_mutually_exclusive_group(required=True)
    teacher_group.add_argument("--teacher-addr", default=None)
    teacher_group.add_argument("--teacher-model-dir", default=None)
    parser.add_argument("--student-addr", required=True)
    parser.add_argument("--droska-infer-bin", default=str(DEFAULT_INFER_BIN))
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--rpc-timeout", type=float, default=300.0)
    parser.add_argument(
        "--trainer",
        choices=("droska-infer", "watch-dir"),
        required=True,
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
    args = parse_args()
    if args.trainer == "droska-infer":
        if args.student_model_dir is None or args.out_adapter is None:
            raise SystemExit(
                "error: --trainer droska-infer requires --student-model-dir and --out-adapter"
            )
    else:
        if args.watch_dir is None:
            raise SystemExit("error: --trainer watch-dir requires --watch-dir")

    top_k = args.top_k
    if top_k is None:
        top_k = 0 if args.mode == "scalar-rkl" else 64
    if top_k < 0:
        raise SystemExit("error: --top-k must be >= 0")

    rollouts_path = Path(args.rollouts)
    scored_out_path = (
        Path(args.scored_out)
        if args.scored_out is not None
        else rollouts_path.parent / "scored_opd_rollouts.jsonl"
    )
    infer_bin = Path(args.droska_infer_bin).resolve()

    scored = score_rollouts(
        rollouts_path=rollouts_path,
        scored_out_path=scored_out_path,
        teacher_addr=args.teacher_addr,
        teacher_model_dir=args.teacher_model_dir,
        infer_bin=infer_bin,
        top_k=top_k,
        rpc_timeout=args.rpc_timeout,
    )
    if not scored:
        raise RuntimeError(f"No scorable rollouts found in {rollouts_path}")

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


if __name__ == "__main__":
    main()
