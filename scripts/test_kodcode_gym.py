#!/usr/bin/env python3
"""Offline unit tests for eval_kodcode_gym.py and run_opd_loop.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_kodcode_gym as gym
import run_opd_loop as opd


def _docker_has_kodcode_image() -> bool:
    proc = subprocess.run(
        ["docker", "image", "inspect", gym.DOCKER_IMAGE],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


class _MockInferUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, sock_path: str, max_slots: int = 2) -> None:
        self.max_slots = max_slots
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        super().__init__(sock_path, _MockInferHandler)


class _MockInferTcpServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], max_slots: int = 4) -> None:
        self.max_slots = max_slots
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        super().__init__(addr, _MockInferHandler)


class _MockInferHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        for raw_line in self.rfile:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            req = json.loads(line)
            with self.server.lock:  # type: ignore[attr-defined]
                self.server.requests.append(req)  # type: ignore[attr-defined]
            req_type = req["type"]
            if req_type == "ping":
                resp = {"type": "pong", "max_slots": self.server.max_slots}  # type: ignore[attr-defined]
            elif req_type == "score_sequence":
                token_ids = req["token_ids"]
                top_k = req["top_k"]
                scores = []
                for pos in req["score_positions"]:
                    entry = {
                        "position": pos,
                        "target_token": token_ids[pos + 1],
                        "target_logprob": -0.25 - 0.1 * pos,
                        "log_z": 10.5,
                        "top_k_ids": [] if top_k == 0 else [token_ids[pos + 1], 42],
                        "top_k_logits": [] if top_k == 0 else [10.25, 8.0],
                    }
                    scores.append(entry)
                resp = {
                    "type": "sequence_scores",
                    "scores": scores,
                    "pp_tokens": len(token_ids),
                    "pp_ms": 1.25,
                }
            elif req_type == "reload_adapter":
                resp = {
                    "type": "adapter_reloaded",
                    "path": req["path"],
                    "format": "drsklr02",
                }
            else:
                resp = {"type": "error", "message": f"unexpected request: {req_type}"}
            self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
            self.wfile.flush()


class TestKodCodeFixtureAndRepo(unittest.TestCase):
    def test_load_filter_and_shuffle_jsonl(self) -> None:
        fixtures = [
            {
                "question_id": "Prefill_001",
                "subset": "Prefill",
                "gpt_difficulty": "easy",
                "question": "Add two integers.",
                "test": "from solution import add\ndef test_add():\n    assert add(1, 2) == 3\n",
                "test_info": [
                    {
                        "function_name": "add",
                        "function_declaration": "def add(a: int, b: int) -> int:",
                        "parameter_list": "a: int, b: int",
                        "docstring": "Return a + b.",
                    }
                ],
            },
            {
                "question_id": "Leetcode_002",
                "subset": "Leetcode",
                "gpt_difficulty": "medium",
                "question": "Multiply two integers.",
                "test": "from solution import mul\ndef test_mul():\n    assert mul(2, 3) == 6\n",
                "test_info": [],
            },
            {
                "question_id": "Prefill_003",
                "subset": "Prefill",
                "gpt_difficulty": "hard",
                "question": "Sub two integers.",
                "test": "from solution import sub\ndef test_sub():\n    assert sub(5, 3) == 2\n",
                "test_info": [],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dataset_path = Path(tmp) / "kodcode.jsonl"
            dataset_path.write_text(
                "".join(json.dumps(row) + "\n" for row in fixtures),
                encoding="utf-8",
            )
            loaded = gym.load_dataset_rows(str(dataset_path))
            self.assertEqual(len(loaded), 3)

            prefill = gym.select_tasks(
                loaded, subset="prefill", difficulty=None, start=0, limit=None, seed=0, shuffle=False
            )
            self.assertEqual([gym.task_id_of(r) for r in prefill], ["Prefill_001", "Prefill_003"])

            easy = gym.select_tasks(
                loaded, subset="Prefill", difficulty="EASY", start=0, limit=1, seed=0, shuffle=False
            )
            self.assertEqual([gym.task_id_of(r) for r in easy], ["Prefill_001"])

            shuffled_a = gym.select_tasks(
                loaded, subset=None, difficulty=None, start=0, limit=3, seed=7, shuffle=True
            )
            shuffled_b = gym.select_tasks(
                loaded, subset=None, difficulty=None, start=0, limit=3, seed=7, shuffle=True
            )
            self.assertEqual(
                [gym.task_id_of(r) for r in shuffled_a],
                [gym.task_id_of(r) for r in shuffled_b],
            )
            sliced = gym.select_tasks(
                loaded, subset=None, difficulty=None, start=1, limit=1, seed=7, shuffle=True
            )
            self.assertEqual([gym.task_id_of(r) for r in sliced], [gym.task_id_of(shuffled_a[1])])

    def test_build_solution_stub_variants(self) -> None:
        stub = gym.build_solution_stub(
            {
                "test_info": repr(
                    [
                        {
                            "function_name": "add",
                            "function_declaration": "def add(a: int, b: int) -> int",
                            "docstring": "Return sum.\nHandles negatives.",
                        },
                        {
                            "function_name": "echo",
                            "parameter_list": "s: str",
                            "docstring": 'Preserves """quotes""".',
                        },
                    ]
                )
            }
        )
        self.assertIn("def add(a: int, b: int) -> int:\n", stub)
        self.assertIn('    """\n    Return sum.\n    Handles negatives.\n    """\n    pass', stub)
        self.assertIn("def echo(s: str):\n", stub)
        self.assertIn("    '''Preserves \"\"\"quotes\"\"\".'''\n    pass", stub)
        compile(stub, "solution.py", "exec")

        empty_stub = gym.build_solution_stub({"test_info": []})
        compile(empty_stub, "solution.py", "exec")

    def test_unescape_test_source(self) -> None:
        plain = "from solution import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"
        self.assertEqual(gym.unescape_test_source(plain), plain)

        once_quoted = repr(plain)
        self.assertEqual(gym.unescape_test_source(once_quoted), plain)

        twice_quoted = json.dumps(once_quoted)
        self.assertEqual(gym.unescape_test_source(twice_quoted), plain)

        literal_newlines = r"from solution import add\ndef test_add():\n    assert add(1, 2) == 3"
        self.assertEqual(
            gym.unescape_test_source(literal_newlines),
            "from solution import add\ndef test_add():\n    assert add(1, 2) == 3",
        )

    def test_init_task_repo_creates_clean_committed_repo(self) -> None:
        problem = {
            "question_id": "Prefill_init",
            "test_info": [
                {
                    "function_declaration": "def double(x: int) -> int:",
                    "docstring": "Return 2 * x.",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = Path(tmp) / "repo"
            gym.init_task_repo(task_dir, problem)
            self.assertTrue((task_dir / ".git").is_dir())
            self.assertTrue((task_dir / ".gitignore").is_file())
            self.assertTrue((task_dir / ".droska.yml").is_file())
            self.assertIn("def double(x: int) -> int:", (task_dir / "solution.py").read_text())
            status = subprocess.run(
                ["git", "-C", str(task_dir), "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(status.stdout.strip(), "")

    @unittest.skipUnless(_docker_has_kodcode_image(), f"{gym.DOCKER_IMAGE} image not built")
    def test_grade_solution_in_docker_pass_and_fail(self) -> None:
        escaped_test = json.dumps(
            "from solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
        )
        problem = {"question_id": "Prefill_grade", "test": escaped_test, "test_info": []}
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = Path(tmp) / "repo"
            gym.init_task_repo(task_dir, problem)

            (task_dir / "solution.py").write_text(
                "def add(a: int, b: int) -> int:\n    return a + b\n",
                encoding="utf-8",
            )
            passed, err = gym.grade_solution(task_dir, problem, "prefill_pass")
            self.assertTrue(passed, msg=err)
            self.assertIsNone(err)

            (task_dir / "solution.py").write_text(
                "def add(a: int, b: int) -> int:\n    return a - b\n",
                encoding="utf-8",
            )
            passed, err = gym.grade_solution(task_dir, problem, "prefill_fail")
            self.assertFalse(passed)
            self.assertIsNotNone(err)
            self.assertIn("assert", err)


class TestTranscriptTokenTraceExtraction(unittest.TestCase):
    def test_extract_rollouts_valid_and_skips_missing_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = Path(tmp) / "repo"
            tr_dir = task_dir / ".droska" / "transcripts"
            tr_dir.mkdir(parents=True)

            # assistant_mask[0] is True intentionally: index 0 has no predecessor so only indices 2 and 4 count.
            (tr_dir / "01_with_trace.json").write_text(
                json.dumps(
                    {
                        "id": "t1",
                        "role": "worker",
                        "phase": "implement",
                        "token_trace": {
                            "token_ids": [10, 20, 30, 40, 50],
                            "assistant_mask": [True, False, True, False, True],
                            "student_logprobs": [-0.4, -0.8],
                        },
                    }
                ),
                encoding="utf-8",
            )
            (tr_dir / "02_no_trace.json").write_text(
                json.dumps({"id": "t2", "role": "planner", "phase": "plan"}),
                encoding="utf-8",
            )

            rollouts = gym.extract_rollouts(task_dir, "Prefill_001", passed=True)
            self.assertEqual(len(rollouts), 1)
            rec = rollouts[0]
            self.assertEqual(rec["task_id"], "Prefill_001")
            self.assertTrue(rec["passed"])
            self.assertEqual(rec["role"], "worker")
            self.assertEqual(rec["phase"], "implement")
            self.assertEqual(len(rec["student_logprobs"]), sum(rec["assistant_mask"][1:]))

    def test_extract_rollouts_rejects_invalid_invariants(self) -> None:
        bad_traces = [
            {
                "token_ids": [1, 2, 3],
                "assistant_mask": [False, True],
                "student_logprobs": [-0.1],
            },
            {
                "token_ids": [1, 2, 3],
                "assistant_mask": [False, True, True],
                "student_logprobs": [-0.1],
            },
            {
                "token_ids": [1, 2, 3],
                "assistant_mask": [False, True, False],
                "student_logprobs": [float("nan")],
            },
        ]
        for idx, trace in enumerate(bad_traces):
            with self.subTest(case=idx):
                with tempfile.TemporaryDirectory() as tmp:
                    task_dir = Path(tmp) / "repo"
                    tr_dir = task_dir / ".droska" / "transcripts"
                    tr_dir.mkdir(parents=True)
                    (tr_dir / "bad.json").write_text(
                        json.dumps({"role": "worker", "phase": "act", "token_trace": trace}),
                        encoding="utf-8",
                    )
                    with self.assertRaises(ValueError):
                        gym.extract_rollouts(task_dir, "bad", passed=False)


class TestOpdOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.teacher_sock = self.tmp_dir / "teacher.sock"
        self.student_sock = self.tmp_dir / "student.sock"
        self.teacher = _MockInferUnixServer(str(self.teacher_sock), max_slots=1)
        self.student = _MockInferUnixServer(str(self.student_sock), max_slots=4)
        self.teacher_thread = threading.Thread(target=self.teacher.serve_forever, daemon=True)
        self.student_thread = threading.Thread(target=self.student.serve_forever, daemon=True)
        self.teacher_thread.start()
        self.student_thread.start()

        self.rollouts_path = self.tmp_dir / "opd_rollouts.jsonl"
        self.rollouts_path.write_text(
            json.dumps(
                {
                    "task_id": "Prefill_001",
                    "passed": True,
                    "token_ids": [1, 2, 3, 4],
                    "assistant_mask": [False, False, True, True],
                    "student_logprobs": [-0.3, -0.7],
                    "role": "worker",
                    "phase": "implement",
                }
            )
            + "\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.teacher.shutdown()
        self.teacher.server_close()
        self.student.shutdown()
        self.student.server_close()
        self._tmp.cleanup()

    def test_score_sequence_top_k_0_and_64(self) -> None:
        out_scalar = self.tmp_dir / "scored_scalar.jsonl"
        scored_scalar = opd.score_rollouts(
            rollouts_path=self.rollouts_path,
            scored_out_path=out_scalar,
            teacher_addr=f"unix:{self.teacher_sock}",
            teacher_model_dir=None,
            infer_bin=Path("/nonexistent"),
            top_k=0,
            rpc_timeout=10.0,
        )
        self.assertEqual(len(scored_scalar), 1)
        line = json.loads(out_scalar.read_text(encoding="utf-8").strip())
        self.assertEqual(
            set(line.keys()),
            {
                "task_id",
                "passed",
                "token_ids",
                "assistant_mask",
                "student_logprobs",
                "teacher_scores",
            },
        )
        self.assertEqual([s["position"] for s in line["teacher_scores"]], [1, 2])
        self.assertEqual([s["target_token"] for s in line["teacher_scores"]], [3, 4])
        self.assertEqual(line["teacher_scores"][0]["top_k_ids"], [])
        self.assertEqual(line["teacher_scores"][0]["top_k_logits"], [])

        out_topk = self.tmp_dir / "scored_topk.jsonl"
        opd.score_rollouts(
            rollouts_path=self.rollouts_path,
            scored_out_path=out_topk,
            teacher_addr=f"unix:{self.teacher_sock}",
            teacher_model_dir=None,
            infer_bin=Path("/nonexistent"),
            top_k=64,
            rpc_timeout=10.0,
        )
        line_topk = json.loads(out_topk.read_text(encoding="utf-8").strip())
        self.assertEqual(line_topk["teacher_scores"][0]["top_k_ids"], [3, 42])
        self.assertEqual(line_topk["teacher_scores"][0]["top_k_logits"], [10.25, 8.0])

        score_reqs = [r for r in self.teacher.requests if r["type"] == "score_sequence"]
        self.assertEqual(len(score_reqs), 2)
        self.assertEqual(score_reqs[0]["score_positions"], [1, 2])
        self.assertEqual(score_reqs[0]["top_k"], 0)
        self.assertEqual(score_reqs[1]["top_k"], 64)

    def test_trainer_droska_infer_cli_and_reload(self) -> None:
        args_file = self.tmp_dir / "captured_args.json"
        out_adapter = self.tmp_dir / "next.drsklr02"
        in_adapter = self.tmp_dir / "prev.drsklr02"
        in_adapter.write_bytes(b"DRSKLR02")
        scored_out = self.tmp_dir / "scored_opd_rollouts.jsonl"
        mock_bin = self.tmp_dir / "mock-droska-infer"
        mock_bin.write_text(
            f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
pathlib.Path({str(args_file)!r}).write_text(json.dumps(args), encoding="utf-8")
out_idx = args.index("--out-adapter") + 1
pathlib.Path(args[out_idx]).write_bytes(b"DRSKLR02-next")
""",
            encoding="utf-8",
        )
        mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "run_opd_loop.py"),
                "--rollouts",
                str(self.rollouts_path),
                "--scored-out",
                str(scored_out),
                "--teacher-addr",
                f"unix:{self.teacher_sock}",
                "--student-addr",
                f"unix:{self.student_sock}",
                "--droska-infer-bin",
                str(mock_bin),
                "--trainer",
                "droska-infer",
                "--student-model-dir",
                "/models/student",
                "--out-adapter",
                str(out_adapter),
                "--in-adapter",
                str(in_adapter),
                "--mode",
                "topk-hybrid",
                "--top-k",
                "64",
                "--fkl-weight",
                "0.4",
                "--temperature",
                "1.5",
                "--rank",
                "16",
                "--alpha",
                "32.0",
                "--lr",
                "2e-4",
                "--max-grad-norm",
                "0.5",
                "--steps",
                "3",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Reloaded student", proc.stdout)
        captured = json.loads(args_file.read_text(encoding="utf-8"))
        self.assertEqual(
            captured,
            [
                "train-opd",
                "--model-dir",
                "/models/student",
                "--rollouts",
                str(scored_out),
                "--out-adapter",
                str(out_adapter),
                "--in-adapter",
                str(in_adapter),
                "--mode",
                "topk-hybrid",
                "--fkl-weight",
                "0.4",
                "--temperature",
                "1.5",
                "--rank",
                "16",
                "--alpha",
                "32.0",
                "--lr",
                "0.0002",
                "--max-grad-norm",
                "0.5",
                "--steps",
                "3",
            ],
        )
        reload_reqs = [r for r in self.student.requests if r["type"] == "reload_adapter"]
        self.assertEqual(reload_reqs, [{"type": "reload_adapter", "path": str(out_adapter.resolve())}])

    def test_trainer_watch_dir_atomic_and_reload(self) -> None:
        watch_dir = self.tmp_dir / "watch"
        watch_dir.mkdir()
        produced_adapter = watch_dir / "step1.drsklr02"

        def fake_virvel_trainer() -> None:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                batches = list(watch_dir.glob("scored_*.jsonl"))
                if batches:
                    # Verify no lingering temp file is visible when batch appears.
                    self.assertEqual(list(watch_dir.glob("*.tmp")), [])
                    payload = json.loads(batches[0].read_text(encoding="utf-8").strip())
                    self.assertEqual(payload["task_id"], "Prefill_001")
                    tmp_out = watch_dir / ".step1.drsklr02.tmp"
                    tmp_out.write_bytes(b"DRSKLR02-xpu")
                    os.replace(tmp_out, produced_adapter)
                    return
                time.sleep(0.02)

        trainer_thread = threading.Thread(target=fake_virvel_trainer, daemon=True)
        trainer_thread.start()

        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "run_opd_loop.py"),
                "--rollouts",
                str(self.rollouts_path),
                "--teacher-addr",
                f"unix:{self.teacher_sock}",
                "--student-addr",
                f"unix:{self.student_sock}",
                "--trainer",
                "watch-dir",
                "--watch-dir",
                str(watch_dir),
                "--mode",
                "scalar-rkl",
                "--adapter-timeout",
                "5.0",
                "--poll-interval",
                "0.05",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        trainer_thread.join(timeout=2.0)
        self.assertEqual(list(watch_dir.glob("*.tmp")), [])
        reload_reqs = [r for r in self.student.requests if r["type"] == "reload_adapter"]
        self.assertEqual(
            reload_reqs,
            [{"type": "reload_adapter", "path": str(produced_adapter.resolve())}],
        )

    def test_tcp_client_ping_and_unload_adapter(self) -> None:
        tcp_server = _MockInferTcpServer(("127.0.0.1", 0), max_slots=8)
        port = tcp_server.server_address[1]
        thread = threading.Thread(target=tcp_server.serve_forever, daemon=True)
        thread.start()
        try:
            with opd.InferClient(f"127.0.0.1:{port}", timeout=5.0) as client:
                self.assertEqual(client.ping(), {"type": "pong", "max_slots": 8})
                self.assertEqual(
                    client.reload_adapter(None),
                    {"type": "adapter_reloaded", "path": None, "format": "drsklr02"},
                )
        finally:
            tcp_server.shutdown()
            tcp_server.server_close()


if __name__ == "__main__":
    unittest.main()
