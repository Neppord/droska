#!/usr/bin/env python3
"""Offline unit tests for eval_kodcode_gym.py and run_opd_loop.py."""

from __future__ import annotations

import ast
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
from unittest import mock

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
                "style": "instruct",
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
                "style": "complete",
                "question": "Multiply two integers.",
                "test": "from solution import mul\ndef test_mul():\n    assert mul(2, 3) == 6\n",
                "test_info": [],
            },
            {
                "question_id": "Prefill_003",
                "subset": "Prefill",
                "gpt_difficulty": "hard",
                "style": "complete",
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
                loaded,
                subset="prefill",
                difficulty=None,
                style=None,
                start=0,
                limit=None,
                seed=0,
                shuffle=False,
            )
            self.assertEqual([gym.task_id_of(r) for r in prefill], ["Prefill_001", "Prefill_003"])

            easy = gym.select_tasks(
                loaded,
                subset="Prefill",
                difficulty="EASY",
                style=None,
                start=0,
                limit=1,
                seed=0,
                shuffle=False,
            )
            self.assertEqual([gym.task_id_of(r) for r in easy], ["Prefill_001"])

            complete = gym.select_tasks(
                loaded,
                subset=None,
                difficulty=None,
                style="COMPLETE",
                start=0,
                limit=None,
                seed=0,
                shuffle=False,
            )
            self.assertEqual([gym.task_id_of(r) for r in complete], ["Leetcode_002", "Prefill_003"])

            prefill_instruct = gym.select_tasks(
                loaded,
                subset="Prefill",
                difficulty=None,
                style="instruct",
                start=0,
                limit=None,
                seed=0,
                shuffle=False,
            )
            self.assertEqual([gym.task_id_of(r) for r in prefill_instruct], ["Prefill_001"])

            shuffled_a = gym.select_tasks(
                loaded,
                subset=None,
                difficulty=None,
                style=None,
                start=0,
                limit=3,
                seed=7,
                shuffle=True,
            )
            shuffled_b = gym.select_tasks(
                loaded,
                subset=None,
                difficulty=None,
                style=None,
                start=0,
                limit=3,
                seed=7,
                shuffle=True,
            )
            self.assertEqual(
                [gym.task_id_of(r) for r in shuffled_a],
                [gym.task_id_of(r) for r in shuffled_b],
            )
            sliced = gym.select_tasks(
                loaded,
                subset=None,
                difficulty=None,
                style=None,
                start=1,
                limit=1,
                seed=7,
                shuffle=True,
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
                        {
                            "function_name": "foo",
                            "parameter_list": "(nums)",
                        },
                    ]
                )
            }
        )
        self.assertIn("def add(a: int, b: int) -> int:\n", stub)
        self.assertIn('    """\n    Return sum.\n    Handles negatives.\n    """\n    pass', stub)
        self.assertIn("def echo(s: str):\n", stub)
        self.assertIn("    '''Preserves \"\"\"quotes\"\"\".'''\n    pass", stub)
        self.assertIn("def foo(nums):\n    pass", stub)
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


def _load_parse_drop_attn():
    src = (SCRIPTS_DIR / "export_qwen4_fwht.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="export_qwen4_fwht.py")
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "parse_drop_attn"
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    ns: dict[str, object] = {}
    exec(compile(mod, "export_qwen4_fwht.py", "exec"), ns)
    return ns["parse_drop_attn"]


class TestExportDropAttn(unittest.TestCase):
    def test_parse_drop_attn_valid_and_invalid(self) -> None:
        parse_drop_attn = _load_parse_drop_attn()
        self.assertEqual(parse_drop_attn("", 40), set())
        self.assertEqual(parse_drop_attn("   ", 40), set())
        self.assertEqual(parse_drop_attn("28-39", 40), set(range(28, 40)))
        self.assertEqual(parse_drop_attn("26, 27, 30-39", 40), {26, 27, *range(30, 40)})
        self.assertEqual(parse_drop_attn("3, 3, 2-4", 5), {2, 3, 4})
        for bad_spec in ("40", "-1", "30-20", "1,,2", "1-2-3", "abc"):
            with self.subTest(spec=bad_spec):
                with self.assertRaises(ValueError):
                    parse_drop_attn(bad_spec, 40)


class TestGymInferAddrAndAdapter(unittest.TestCase):
    def test_parse_args_mutually_exclusive(self) -> None:
        args_model = gym.parse_args(["--model-dir", "/models/s", "--adapter", "/tmp/a.drsklr02"])
        self.assertEqual(args_model.model_dir, "/models/s")
        self.assertIsNone(args_model.infer_addr)
        self.assertEqual(args_model.adapter, "/tmp/a.drsklr02")

        args_addr = gym.parse_args(["--infer-addr", "unix:/tmp/student.sock"])
        self.assertIsNone(args_addr.model_dir)
        self.assertEqual(args_addr.infer_addr, "unix:/tmp/student.sock")

        with self.assertRaises(SystemExit):
            gym.parse_args(["--model-dir", "/models/s", "--infer-addr", "unix:/tmp/s.sock"])
        with self.assertRaises(SystemExit):
            gym.parse_args([])

    def test_infer_addr_unix_accepted_tcp_rejected(self) -> None:
        self.assertEqual(
            gym.parse_unix_infer_addr("unix:/tmp/student.sock"),
            Path("/tmp/student.sock").resolve(),
        )
        for bad_addr in ("127.0.0.1:8080", "localhost:9000", "unix:"):
            with self.subTest(addr=bad_addr):
                with self.assertRaises(ValueError):
                    gym.parse_unix_infer_addr(bad_addr)

        with tempfile.TemporaryDirectory() as tmp:
            fake_droska = Path(tmp) / "droska"
            fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
            fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)

            tcp_proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "eval_kodcode_gym.py"),
                    "--infer-addr",
                    "127.0.0.1:8080",
                    "--droska-bin",
                    str(fake_droska),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(tcp_proc.returncode, 0)
            self.assertIn("--network=none", tcp_proc.stderr)

            adapter_proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "eval_kodcode_gym.py"),
                    "--infer-addr",
                    f"unix:{Path(tmp) / 'student.sock'}",
                    "--adapter",
                    str(Path(tmp) / "a.drsklr02"),
                    "--droska-bin",
                    str(fake_droska),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(adapter_proc.returncode, 0)
            self.assertIn("--adapter requires --model-dir", adapter_proc.stderr)

    def test_start_infer_server_forwards_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fake_droska = td / "droska"
            fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
            fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)
            captured_path = td / "captured_serve_args.jsonl"
            fake_infer = td / "droska-infer"
            fake_infer.write_text(
                f"""#!/usr/bin/env python3
import json, pathlib, signal, socket, sys, time
args = sys.argv[1:]
with pathlib.Path({str(captured_path)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
listen = args[args.index("--listen") + 1]
sock_path = listen[len("unix:"):]
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock_path)
srv.listen(1)
print(f"READY listen={{listen}}", flush=True)
running = True
def _stop(_sig, _frame):
    global running
    running = False
signal.signal(signal.SIGTERM, _stop)
while running:
    time.sleep(0.05)
srv.close()
""",
                encoding="utf-8",
            )
            fake_infer.chmod(fake_infer.stat().st_mode | stat.S_IXUSR)

            for adapter in (None, str(td / "init.drsklr02")):
                sock_path = td / ("no_adapter.sock" if adapter is None else "with_adapter.sock")
                proc = gym.start_infer_server(
                    droska_bin=fake_droska,
                    model_dir="/models/student",
                    max_slots=2,
                    sock_path=sock_path,
                    run_dir=td,
                    env=os.environ.copy(),
                    adapter=adapter,
                )
                try:
                    self.assertTrue(sock_path.exists())
                finally:
                    proc.terminate()
                    proc.wait(timeout=5)

            invocations = [
                json.loads(line)
                for line in captured_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(invocations), 2)
            self.assertNotIn("--adapter", invocations[0])
            self.assertEqual(
                invocations[1][invocations[1].index("--adapter") : invocations[1].index("--adapter") + 2],
                ["--adapter", str(td / "init.drsklr02")],
            )

    def test_main_with_external_unix_infer_addr_reuses_socket(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            sock_path = td / "external.sock"
            srv = _MockInferUnixServer(str(sock_path), max_slots=2)
            srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_thread.start()
            try:
                fake_droska = td / "droska"
                fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
                fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)
                dataset_path = td / "kc.jsonl"
                dataset_path.write_text(
                    json.dumps(
                        {
                            "question_id": "Prefill_001",
                            "subset": "Prefill",
                            "gpt_difficulty": "easy",
                            "question": "Return 1.",
                            "test": "def test_ok(): assert True\n",
                            "test_info": [],
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                seen_socks: list[Path] = []

                def fake_run_task(
                    problem,
                    run_dir,
                    droska_bin,
                    task_sock_path,
                    max_ticks,
                    task_timeout,
                    record_token_trace,
                ):
                    seen_socks.append(task_sock_path)
                    rec = {
                        "task_id": gym.task_id_of(problem),
                        "subset": problem.get("subset"),
                        "difficulty": gym.difficulty_of(problem),
                        "droska_exit_code": 0,
                        "passed": True,
                        "duration_sec": 0.1,
                        "tickets": 1,
                        "transcripts": 1,
                        "rollouts": 0,
                        "clean_worktree": True,
                        "grade_error": None,
                        "droska_error": None,
                    }
                    return rec, []

                with (
                    mock.patch.object(gym, "RUNS_DIR", td / "runs"),
                    mock.patch.object(gym, "ensure_docker_image"),
                    mock.patch.object(gym, "start_infer_server") as mock_start,
                    mock.patch.object(gym, "run_task", side_effect=fake_run_task),
                    mock.patch.object(
                        sys,
                        "argv",
                        [
                            "eval_kodcode_gym.py",
                            "--dataset-path",
                            str(dataset_path),
                            "--run-name",
                            "ext_sock_test",
                            "--infer-addr",
                            f"unix:{sock_path}",
                            "--droska-bin",
                            str(fake_droska),
                        ],
                    ),
                ):
                    gym.main()

                mock_start.assert_not_called()
                self.assertEqual(seen_socks, [sock_path.resolve()])
                self.assertTrue(sock_path.exists())
            finally:
                srv.shutdown()
                srv.server_close()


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

    def _write_mock_multiround_tools(
        self,
        events_log: Path,
        runs_dir: Path,
    ) -> tuple[Path, Path, Path]:
        fake_droska = self.tmp_dir / "droska"
        fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
        fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)

        mock_infer = self.tmp_dir / "mock-droska-infer-multi"
        mock_infer.write_text(
            f"""#!/usr/bin/env python3
import json, os, pathlib, signal, socketserver, sys

EVENTS = pathlib.Path({str(events_log)!r})
def log_event(evt):
    with EVENTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(evt) + "\\n")

args = sys.argv[1:]
subcmd = args[0]

if subcmd == "serve":
    listen = args[args.index("--listen") + 1]
    sock_path = listen[len("unix:"):]
    role = "teacher" if pathlib.Path(sock_path).name == "teacher.sock" else "student"
    max_slots = int(args[args.index("--max-slots") + 1])
    log_event({{"kind": "serve", "role": role, "args": args, "pid": os.getpid()}})

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for raw in self.rfile:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                req = json.loads(line)
                log_event({{"kind": "rpc", "role": role, "pid": os.getpid(), "req": req}})
                rtype = req["type"]
                if rtype == "ping":
                    resp = {{"type": "pong", "max_slots": max_slots}}
                elif rtype == "score_sequence":
                    tids = req["token_ids"]
                    top_k = req["top_k"]
                    scores = [
                        {{
                            "position": pos,
                            "target_token": tids[pos + 1],
                            "target_logprob": -0.3,
                            "log_z": 9.0,
                            "top_k_ids": [] if top_k == 0 else [tids[pos + 1], 7],
                            "top_k_logits": [] if top_k == 0 else [8.5, 6.0],
                        }}
                        for pos in req["score_positions"]
                    ]
                    resp = {{"type": "sequence_scores", "scores": scores, "pp_tokens": len(tids), "pp_ms": 0.5}}
                elif rtype == "reload_adapter":
                    resp = {{"type": "adapter_reloaded", "path": req["path"], "format": "drsklr02"}}
                else:
                    resp = {{"type": "error", "message": f"unexpected {{rtype}}"}}
                self.wfile.write((json.dumps(resp) + "\\n").encode("utf-8"))
                self.wfile.flush()

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    srv = Server(sock_path, Handler)
    def _stop(_sig, _frame):
        srv._BaseServer__shutdown_request = True
    signal.signal(signal.SIGTERM, _stop)
    print(f"READY listen={{listen}}", flush=True)
    srv.serve_forever(poll_interval=0.05)
    srv.server_close()
    log_event({{"kind": "serve_stop", "role": role, "pid": os.getpid()}})
elif subcmd == "train-opd":
    log_event({{"kind": "train-opd", "args": args}})
    out_path = pathlib.Path(args[args.index("--out-adapter") + 1])
    out_path.write_bytes(b"DRSKLR02-trained")
elif subcmd == "merge-adapter":
    log_event({{"kind": "merge-adapter", "args": args}})
    out_dir = pathlib.Path(args[args.index("--out-dir") + 1])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text("{{}}", encoding="utf-8")
else:
    raise SystemExit(f"unexpected subcommand: {{subcmd}}")
""",
            encoding="utf-8",
        )
        mock_infer.chmod(mock_infer.stat().st_mode | stat.S_IXUSR)

        mock_gym = self.tmp_dir / "mock_eval_kodcode_gym.py"
        mock_gym.write_text(
            f"""#!/usr/bin/env python3
import json, pathlib, sys
EVENTS = pathlib.Path({str(events_log)!r})
RUNS_DIR = pathlib.Path({str(runs_dir)!r})
args = sys.argv[1:]
with EVENTS.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"kind": "gym", "args": args}}) + "\\n")
run_name = args[args.index("--run-name") + 1]
start = int(args[args.index("--start") + 1])
out_dir = RUNS_DIR / run_name
out_dir.mkdir(parents=True, exist_ok=True)
rollout = {{
    "task_id": f"Task_{{start}}",
    "passed": True,
    "token_ids": [1, 2, 3, 4],
    "assistant_mask": [False, False, True, True],
    "student_logprobs": [-0.3, -0.7],
    "role": "worker",
    "phase": "implement",
}}
(out_dir / "opd_rollouts.jsonl").write_text(json.dumps(rollout) + "\\n", encoding="utf-8")
""",
            encoding="utf-8",
        )
        mock_gym.chmod(mock_gym.stat().st_mode | stat.S_IXUSR)
        return fake_droska, mock_infer, mock_gym

    def test_multi_round_sequential_servers_chaining_and_merge(self) -> None:
        events_log = self.tmp_dir / "events.jsonl"
        runs_dir = self.tmp_dir / "kc_runs"
        work_dir = self.tmp_dir / "work"
        merge_dir = self.tmp_dir / "merged_student"
        init_adapter = self.tmp_dir / "init.drsklr02"
        init_adapter.write_bytes(b"DRSKLR02-init")
        fake_droska, mock_infer, mock_gym = self._write_mock_multiround_tools(events_log, runs_dir)

        argv = [
            "run_opd_loop.py",
            "--rounds",
            "2",
            "--teacher-model-dir",
            "/models/teacher",
            "--student-model-dir",
            "/models/student",
            "--droska-infer-bin",
            str(mock_infer),
            "--droska-bin",
            str(fake_droska),
            "--gym-dataset",
            "/data/kodcode.jsonl",
            "--gym-run-name",
            "opd_test",
            "--gym-tasks-per-round",
            "4",
            "--gym-jobs",
            "3",
            "--gym-max-ticks",
            "12",
            "--gym-task-timeout",
            "90",
            "--gym-subset",
            "Prefill",
            "--gym-difficulty",
            "easy",
            "--gym-style",
            "instruct",
            "--gym-seed",
            "42",
            "--work-dir",
            str(work_dir),
            "--in-adapter",
            str(init_adapter),
            "--merge-out-dir",
            str(merge_dir),
            "--merge-format",
            "w8",
        ]
        with (
            mock.patch.object(opd, "EVAL_GYM_SCRIPT", mock_gym),
            mock.patch.object(opd, "KODCODE_RUNS_DIR", runs_dir),
            mock.patch.object(sys, "argv", argv),
        ):
            opd.main()

        events = [
            json.loads(line)
            for line in events_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        lifecycle = [
            (e["kind"], e.get("role"))
            for e in events
            if e["kind"] in ("serve", "serve_stop", "gym", "train-opd", "merge-adapter")
        ]
        self.assertEqual(
            lifecycle,
            [
                ("serve", "student"),
                ("gym", None),
                ("serve_stop", "student"),
                ("serve", "teacher"),
                ("serve_stop", "teacher"),
                ("train-opd", None),
                ("serve", "student"),
                ("gym", None),
                ("serve_stop", "student"),
                ("serve", "teacher"),
                ("serve_stop", "teacher"),
                ("train-opd", None),
                ("merge-adapter", None),
            ],
        )

        r1_adapter = work_dir / "adapter_r1.drsklr02"
        r2_adapter = work_dir / "adapter_r2.drsklr02"
        serves = [e for e in events if e["kind"] == "serve"]
        s1_args, t1_args, s2_args, t2_args = [e["args"] for e in serves]
        self.assertEqual(s1_args[s1_args.index("--max-slots") + 1], "3")
        self.assertEqual(s1_args[s1_args.index("--adapter") + 1], str(init_adapter))
        self.assertEqual(t1_args[t1_args.index("--max-slots") + 1], "1")
        self.assertNotIn("--adapter", t1_args)
        self.assertEqual(s2_args[s2_args.index("--max-slots") + 1], "3")
        self.assertEqual(s2_args[s2_args.index("--adapter") + 1], str(r1_adapter))
        self.assertEqual(t2_args[t2_args.index("--max-slots") + 1], "1")
        self.assertNotIn("--adapter", t2_args)

        student_sock_addr = s1_args[s1_args.index("--listen") + 1]
        student_sock_path = Path(student_sock_addr[len("unix:") :])
        self.assertFalse(student_sock_path.exists())

        gyms = [e["args"] for e in events if e["kind"] == "gym"]
        self.assertEqual(len(gyms), 2)
        for idx, g_args in enumerate(gyms, start=1):
            self.assertEqual(g_args[g_args.index("--run-name") + 1], f"opd_test_r{idx}")
            self.assertEqual(g_args[g_args.index("--start") + 1], str((idx - 1) * 4))
            self.assertEqual(g_args[g_args.index("--limit") + 1], "4")
            self.assertEqual(g_args[g_args.index("--infer-addr") + 1], student_sock_addr)
            self.assertEqual(g_args[g_args.index("--dataset-path") + 1], "/data/kodcode.jsonl")
            self.assertEqual(g_args[g_args.index("--subset") + 1], "Prefill")
            self.assertEqual(g_args[g_args.index("--difficulty") + 1], "easy")
            self.assertEqual(g_args[g_args.index("--style") + 1], "instruct")
            self.assertEqual(g_args[g_args.index("--seed") + 1], "42")
            self.assertEqual(g_args[g_args.index("--jobs") + 1], "3")
            self.assertEqual(g_args[g_args.index("--max-ticks") + 1], "12")
            self.assertEqual(g_args[g_args.index("--task-timeout") + 1], "90")

        score_rpcs = [
            e for e in events if e["kind"] == "rpc" and e["role"] == "teacher" and e["req"]["type"] == "score_sequence"
        ]
        self.assertEqual(len(score_rpcs), 2)
        self.assertEqual(score_rpcs[0]["pid"], serves[1]["pid"])
        self.assertEqual(score_rpcs[1]["pid"], serves[3]["pid"])

        trains = [e["args"] for e in events if e["kind"] == "train-opd"]
        self.assertEqual(len(trains), 2)
        self.assertEqual(trains[0][trains[0].index("--rollouts") + 1], str(work_dir / "scored_r1.jsonl"))
        self.assertEqual(trains[0][trains[0].index("--in-adapter") + 1], str(init_adapter))
        self.assertEqual(trains[0][trains[0].index("--out-adapter") + 1], str(r1_adapter))
        self.assertEqual(trains[1][trains[1].index("--rollouts") + 1], str(work_dir / "scored_r2.jsonl"))
        self.assertEqual(trains[1][trains[1].index("--in-adapter") + 1], str(r1_adapter))
        self.assertEqual(trains[1][trains[1].index("--out-adapter") + 1], str(r2_adapter))

        reloads = [
            e for e in events if e["kind"] == "rpc" and e["role"] == "student" and e["req"]["type"] == "reload_adapter"
        ]
        self.assertEqual(reloads, [])

        merges = [e["args"] for e in events if e["kind"] == "merge-adapter"]
        self.assertEqual(
            merges,
            [
                [
                    "merge-adapter",
                    "--model-dir",
                    "/models/student",
                    "--adapter",
                    str(r2_adapter),
                    "--out-dir",
                    str(merge_dir),
                    "--format",
                    "w8",
                ]
            ],
        )
        self.assertTrue((merge_dir / "config.json").is_file())

    def test_multi_round_external_student_watch_dir_reloads_each_round(self) -> None:
        events_log = self.tmp_dir / "events_watch.jsonl"
        runs_dir = self.tmp_dir / "kc_runs_watch"
        work_dir = self.tmp_dir / "work_watch"
        watch_dir = self.tmp_dir / "watch_multi"
        watch_dir.mkdir()
        fake_droska, mock_infer, mock_gym = self._write_mock_multiround_tools(events_log, runs_dir)

        produced_adapters: list[Path] = []
        stop_evt = threading.Event()

        def fake_watcher() -> None:
            seen: set[Path] = set()
            while not stop_evt.is_set():
                for batch in sorted(watch_dir.glob("scored_*.jsonl")):
                    if batch in seen:
                        continue
                    seen.add(batch)
                    round_num = len(seen)
                    out = watch_dir / f"watch_r{round_num}.drsklr02"
                    tmp_out = watch_dir / f".watch_r{round_num}.drsklr02.tmp"
                    tmp_out.write_bytes(f"DRSKLR02-r{round_num}".encode("utf-8"))
                    os.replace(tmp_out, out)
                    produced_adapters.append(out.resolve())
                time.sleep(0.02)

        watcher = threading.Thread(target=fake_watcher, daemon=True)
        watcher.start()
        try:
            argv = [
                "run_opd_loop.py",
                "--rounds",
                "2",
                "--teacher-addr",
                f"unix:{self.teacher_sock}",
                "--student-addr",
                f"unix:{self.student_sock}",
                "--trainer",
                "watch-dir",
                "--watch-dir",
                str(watch_dir),
                "--adapter-timeout",
                "5.0",
                "--poll-interval",
                "0.05",
                "--droska-infer-bin",
                str(mock_infer),
                "--droska-bin",
                str(fake_droska),
                "--gym-run-name",
                "opd_watch",
                "--gym-tasks-per-round",
                "2",
                "--work-dir",
                str(work_dir),
            ]
            with (
                mock.patch.object(opd, "EVAL_GYM_SCRIPT", mock_gym),
                mock.patch.object(opd, "KODCODE_RUNS_DIR", runs_dir),
                mock.patch.object(sys, "argv", argv),
            ):
                opd.main()
        finally:
            stop_evt.set()
            watcher.join(timeout=2.0)

        events = [
            json.loads(line)
            for line in events_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([e for e in events if e["kind"] == "serve"], [])
        self.assertEqual([e for e in events if e["kind"] == "train-opd"], [])
        self.assertEqual(len(produced_adapters), 2)
        reloads = [r for r in self.student.requests if r["type"] == "reload_adapter"]
        self.assertEqual(
            reloads,
            [{"type": "reload_adapter", "path": str(p)} for p in produced_adapters],
        )

    def test_multi_round_external_teacher_no_init_adapter_no_merge(self) -> None:
        events_log = self.tmp_dir / "events_ext.jsonl"
        runs_dir = self.tmp_dir / "kc_runs_ext"
        work_dir = self.tmp_dir / "work_ext"
        fake_droska, mock_infer, mock_gym = self._write_mock_multiround_tools(events_log, runs_dir)

        argv = [
            "run_opd_loop.py",
            "--rounds",
            "2",
            "--teacher-addr",
            f"unix:{self.teacher_sock}",
            "--student-model-dir",
            "/models/student",
            "--droska-infer-bin",
            str(mock_infer),
            "--droska-bin",
            str(fake_droska),
            "--gym-run-name",
            "opd_ext",
            "--gym-tasks-per-round",
            "2",
            "--work-dir",
            str(work_dir),
        ]
        with (
            mock.patch.object(opd, "EVAL_GYM_SCRIPT", mock_gym),
            mock.patch.object(opd, "KODCODE_RUNS_DIR", runs_dir),
            mock.patch.object(sys, "argv", argv),
        ):
            opd.main()

        events = [
            json.loads(line)
            for line in events_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        serves = [e for e in events if e["kind"] == "serve"]
        self.assertEqual([e["role"] for e in serves], ["student", "student"])
        self.assertNotIn("--adapter", serves[0]["args"])
        self.assertEqual(
            serves[1]["args"][serves[1]["args"].index("--adapter") + 1],
            str(work_dir / "adapter_r1.drsklr02"),
        )

        trains = [e["args"] for e in events if e["kind"] == "train-opd"]
        self.assertNotIn("--in-adapter", trains[0])
        self.assertEqual(
            trains[1][trains[1].index("--in-adapter") + 1],
            str(work_dir / "adapter_r1.drsklr02"),
        )
        self.assertEqual([e for e in events if e["kind"] == "merge-adapter"], [])
        self.assertEqual(
            len([r for r in self.teacher.requests if r["type"] == "score_sequence"]),
            2,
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
