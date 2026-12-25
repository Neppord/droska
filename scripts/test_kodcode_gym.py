#!/usr/bin/env python3
"""Offline unit tests for eval_kodcode_gym.py and run_opd_loop.py."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import signal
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
                        "log_tail_z": 1.5 - 0.25 * pos,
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
                    "format": "DRSKLR02",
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

    def test_build_solution_stub_filters_by_ast_imports(self) -> None:
        info = [
            {"function_name": "add", "function_declaration": "def add(a, b):"},
            {"function_name": "helper", "function_declaration": "def helper(x):"},
            {"function_declaration": "def mul(a, b):"},
        ]
        # Explicit import (with alias) keeps only original imported symbol name
        stub_explicit = gym.build_solution_stub(
            {
                "test_info": info,
                "test": "from solution import add as my_add\ndef test_a(): assert my_add(1, 2) == 3\n",
            }
        )
        self.assertIn("def add(a, b):", stub_explicit)
        self.assertNotIn("def helper", stub_explicit)
        self.assertNotIn("def mul", stub_explicit)

        # Missing function_name falls back to declaration name
        stub_decl = gym.build_solution_stub(
            {
                "test_info": info,
                "test": "from solution import mul\ndef test_m(): assert mul(2, 3) == 6\n",
            }
        )
        self.assertIn("def mul(a, b):", stub_decl)
        self.assertNotIn("def add", stub_decl)
        self.assertNotIn("def helper", stub_decl)

        # Module import collects attribute accesses on module alias
        stub_mod = gym.build_solution_stub(
            {
                "test_info": info,
                "test": "import solution as sol\ndef test_m(): assert sol.mul(2, 3) == 6\n",
            }
        )
        self.assertIn("def mul(a, b):", stub_mod)
        self.assertNotIn("def add", stub_mod)
        self.assertNotIn("def helper", stub_mod)

        # Wildcard import falls back to all functions
        stub_wild = gym.build_solution_stub(
            {
                "test_info": info,
                "test": "from solution import *\ndef test_a(): assert add(1, 2) == 3\n",
            }
        )
        self.assertIn("def add(a, b):", stub_wild)
        self.assertIn("def helper(x):", stub_wild)
        self.assertIn("def mul(a, b):", stub_wild)

        # AST parse failure falls back to all functions
        stub_syntax_err = gym.build_solution_stub(
            {
                "test_info": info,
                "test": "def broken(:\n",
            }
        )
        self.assertIn("def add(a, b):", stub_syntax_err)
        self.assertIn("def helper(x):", stub_syntax_err)
        self.assertIn("def mul(a, b):", stub_syntax_err)

        # Valid test importing nothing from solution emits comment stub
        stub_none = gym.build_solution_stub(
            {
                "test_info": info,
                "test": "import pytest\ndef test_noop(): assert True\n",
            }
        )
        self.assertEqual(stub_none, "# Implement the solution for this task.\n")

    def test_grade_solution_uses_python3_m_pytest(self) -> None:
        problem = {"question_id": "Prefill_cmd", "test": "def test_ok(): pass\n", "test_info": []}
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = Path(tmp) / "repo"
            gym.init_task_repo(task_dir, problem)
            fake_proc = mock.Mock()
            fake_proc.returncode = 0
            fake_proc.poll.return_value = 0
            fake_proc.communicate.return_value = ("", "")
            with mock.patch.object(gym.subprocess, "Popen", return_value=fake_proc) as mock_popen:
                passed, err = gym.grade_solution(task_dir, problem, "prefill_cmd")
            self.assertTrue(passed)
            self.assertIsNone(err)
            cmd = mock_popen.call_args.args[0]
            img_idx = cmd.index(gym.DOCKER_IMAGE)
            self.assertEqual(cmd[img_idx + 1 : img_idx + 4], ["python3", "-m", "pytest"])
            fake_proc.communicate.assert_called_once_with(timeout=gym.DEFAULT_GRADE_TIMEOUT_SEC)

    def test_default_droska_bin_points_to_release(self) -> None:
        self.assertEqual(gym.DEFAULT_DROSKA_BIN, gym.REPO_ROOT / "target" / "release" / "droska")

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

    def test_validate_token_trace_missing_student_logprobs_uses_default(self) -> None:
        tids, mask, lps = gym.validate_token_trace(
            {"token_ids": [1, 2], "assistant_mask": [False, False]},
            "empty_mask",
        )
        self.assertEqual((tids, mask, lps), ([1, 2], [False, False], []))
        with self.assertRaises(ValueError):
            gym.validate_token_trace(
                {"token_ids": [1, 2], "assistant_mask": [False, True]},
                "missing_lps",
            )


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
    def setUp(self) -> None:
        gym._shutdown_event.clear()

    def tearDown(self) -> None:
        gym._shutdown_event.clear()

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
                    startup_timeout=5.0,
                )
                try:
                    self.assertTrue(sock_path.exists())
                finally:
                    gym.stop_infer_server(proc)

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

    def test_start_infer_server_enforces_selector_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fake_droska = td / "droska"
            fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
            fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)
            fake_infer = td / "droska-infer"
            fake_infer.write_text(
                "#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n",
                encoding="utf-8",
            )
            fake_infer.chmod(fake_infer.stat().st_mode | stat.S_IXUSR)

            t0 = time.monotonic()
            with self.assertRaises(RuntimeError) as ctx:
                gym.start_infer_server(
                    droska_bin=fake_droska,
                    model_dir="/models/student",
                    max_slots=1,
                    sock_path=td / "hang.sock",
                    run_dir=td,
                    env=os.environ.copy(),
                    adapter=None,
                    startup_timeout=0.3,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 2.5)
            self.assertIn("failed to start", str(ctx.exception))

    def test_gym_fresh_runs_dir_max_tokens_empty_rollouts_and_isolation(self) -> None:
        import io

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
                rows = [
                    {
                        "question_id": "Task_fail",
                        "subset": "Prefill",
                        "gpt_difficulty": "easy",
                        "question": "Fail.",
                        "test": "def test_ok(): assert True\n",
                        "test_info": [],
                    },
                    {
                        "question_id": "Task_ok",
                        "subset": "Prefill",
                        "gpt_difficulty": "easy",
                        "question": "Ok.",
                        "test": "def test_ok(): assert True\n",
                        "test_info": [],
                    },
                ]
                dataset_path.write_text(
                    "".join(json.dumps(r) + "\n" for r in rows),
                    encoding="utf-8",
                )
                runs_dir = td / "custom_runs"
                stale_dir = runs_dir / "fresh_run"
                stale_dir.mkdir(parents=True)
                stale_marker = stale_dir / "stale.txt"
                stale_marker.write_text("old", encoding="utf-8")
                seen_max_tokens: list[int | None] = []

                def fake_run_task(
                    problem,
                    run_dir,
                    droska_bin,
                    task_sock_path,
                    max_ticks,
                    task_timeout,
                    record_token_trace,
                    max_tokens,
                ):
                    seen_max_tokens.append(max_tokens)
                    tid = gym.task_id_of(problem)
                    if tid == "Task_fail":
                        raise RuntimeError("boom")
                    return (
                        {
                            "task_id": tid,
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
                        },
                        [],
                    )

                stderr_buf = io.StringIO()
                with (
                    mock.patch.object(gym, "ensure_docker_image"),
                    mock.patch.object(gym, "run_task", side_effect=fake_run_task),
                    mock.patch.object(sys, "stderr", stderr_buf),
                    mock.patch.object(
                        sys,
                        "argv",
                        [
                            "eval_kodcode_gym.py",
                            "--dataset-path",
                            str(dataset_path),
                            "--runs-dir",
                            str(runs_dir),
                            "--run-name",
                            "fresh_run",
                            "--fresh",
                            "--max-tokens",
                            "2048",
                            "--infer-addr",
                            f"unix:{sock_path}",
                            "--droska-bin",
                            str(fake_droska),
                        ],
                    ),
                ):
                    gym.main()

                self.assertFalse(stale_marker.exists())
                self.assertEqual(seen_max_tokens, [2048, 2048])
                rollouts_file = stale_dir / "opd_rollouts.jsonl"
                self.assertTrue(rollouts_file.is_file())
                self.assertEqual(rollouts_file.read_text(encoding="utf-8"), "")
                self.assertIn("WARNING: 0 OPD rollouts", stderr_buf.getvalue())
                results = {
                    rec["task_id"]: rec
                    for rec in (
                        json.loads(line)
                        for line in (stale_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    )
                }
                self.assertFalse(results["Task_fail"]["passed"])
                self.assertIn("RuntimeError: boom", results["Task_fail"]["droska_error"])
                self.assertTrue(results["Task_ok"]["passed"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_run_task_passes_max_tokens_env(self) -> None:
        problem = {
            "question_id": "Tok_001",
            "subset": "Prefill",
            "gpt_difficulty": "easy",
            "question": "Return 1.",
            "test": "def test_ok(): assert True\n",
            "test_info": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fake_droska = td / "droska"
            fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
            fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)
            cmds: list[list[str]] = []

            def fake_popen(cmd, *args, **kwargs):
                cmds.append(cmd)
                proc = mock.Mock()
                proc.returncode = 0
                proc.poll.return_value = 0
                proc.wait.return_value = 0
                return proc

            def fake_status_run(cmd, *args, **kwargs):
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

            with (
                mock.patch.object(gym, "init_task_repo", side_effect=lambda d, _p: d.mkdir(parents=True, exist_ok=True)),
                mock.patch.object(gym, "grade_solution", return_value=(True, None)),
                mock.patch.object(gym, "extract_rollouts", return_value=[]),
                mock.patch.object(gym.subprocess, "Popen", side_effect=fake_popen),
                mock.patch.object(gym.subprocess, "run", side_effect=fake_status_run),
            ):
                gym.run_task(problem, td / "run", fake_droska, td / "s.sock", 5, 30, True, 4096)
                gym.run_task(problem, td / "run", fake_droska, td / "s.sock", 5, 30, True, None)

            docker_cmds = [c for c in cmds if c[0] == "docker"]
            self.assertEqual(len(docker_cmds), 2)
            self.assertIn("DROSKA_MAX_TOKENS=4096", docker_cmds[0])
            self.assertFalse(any(a.startswith("DROSKA_MAX_TOKENS=") for a in docker_cmds[1]))

    def test_gym_sigterm_handler_cleans_up_and_exits_143(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fake_droska = td / "droska"
            fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
            fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)
            stopped_flag = td / "server_stopped.txt"
            started_flag = td / "server_started.txt"
            fake_infer = td / "droska-infer"
            fake_infer.write_text(
                f"""#!/usr/bin/env python3
import pathlib, signal, sys, time
pathlib.Path({str(started_flag)!r}).write_text("1", encoding="utf-8")
def _stop(_sig, _frame):
    pathlib.Path({str(stopped_flag)!r}).write_text("1", encoding="utf-8")
    raise SystemExit(0)
signal.signal(signal.SIGTERM, _stop)
time.sleep(30)
""",
                encoding="utf-8",
            )
            fake_infer.chmod(fake_infer.stat().st_mode | stat.S_IXUSR)
            dataset_path = td / "kc.jsonl"
            dataset_path.write_text(
                json.dumps(
                    {
                        "question_id": "Sig_001",
                        "question": "Return 1.",
                        "test": "def test_ok(): pass\n",
                        "test_info": [],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            model_dir = td / "model"
            model_dir.mkdir()
            driver = td / "driver.py"
            driver.write_text(
                f"""import sys
from unittest import mock
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import eval_kodcode_gym as gym
with mock.patch.object(gym, "ensure_docker_image"):
    sys.argv = [
        "eval_kodcode_gym.py",
        "--dataset-path", {str(dataset_path)!r},
        "--runs-dir", {str(td / "runs")!r},
        "--run-name", "sigterm_run",
        "--model-dir", {str(model_dir)!r},
        "--droska-bin", {str(fake_droska)!r},
        "--server-startup-timeout", "30",
    ]
    gym.main()
""",
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [sys.executable, str(driver)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not started_flag.exists():
                time.sleep(0.02)
            self.assertTrue(started_flag.exists())
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=5.0)
            self.assertEqual(proc.returncode, 128 + signal.SIGTERM)
            self.assertTrue(stopped_flag.exists())
            proc.stdout.close()
            proc.stderr.close()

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
                    max_tokens,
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

    def test_shutdown_event_blocks_grade_and_post_cleanup_spawns(self) -> None:
        problem = {
            "question_id": "Shut_001",
            "subset": "Prefill",
            "gpt_difficulty": "easy",
            "question": "Return 1.",
            "test": "def test_ok(): assert True\n",
            "test_info": [],
        }
        self.addCleanup(gym._shutdown_event.clear)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            task_dir = td / "repo"
            task_dir.mkdir()
            (task_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")
            fake_droska = td / "droska"
            fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
            fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)

            gym._shutdown_event.set()
            with mock.patch.object(gym.subprocess, "Popen") as mock_popen:
                passed, err = gym.grade_solution(task_dir, problem, "shut_001")
            self.assertEqual((passed, err), (False, "shutdown requested"))
            mock_popen.assert_not_called()

            run_dir = td / "run"
            with (
                mock.patch.object(gym, "init_task_repo") as mock_init,
                mock.patch.object(gym, "grade_solution") as mock_grade,
                mock.patch.object(gym.subprocess, "Popen") as mock_popen,
            ):
                with self.assertRaisesRegex(RuntimeError, "shutdown requested"):
                    gym.run_task(problem, run_dir, fake_droska, td / "s.sock", 5, 30, True, None)
            mock_init.assert_not_called()
            mock_popen.assert_not_called()
            mock_grade.assert_not_called()
            self.assertFalse((run_dir / "active" / "Shut_001.json").exists())
            self.assertFalse((run_dir / "active" / "Shut_001.stats.d").exists())

            # Shutdown set during init_task_repo leaves no active/<slug>.json or stats.d.
            gym._shutdown_event.clear()
            run_dir_mid = td / "run_mid"

            def fake_init_sets_shutdown(d: Path, _p: dict) -> None:
                d.mkdir(parents=True, exist_ok=True)
                gym._shutdown_event.set()

            with (
                mock.patch.object(gym, "init_task_repo", side_effect=fake_init_sets_shutdown),
                mock.patch.object(gym.subprocess, "Popen") as mock_popen,
            ):
                with self.assertRaisesRegex(RuntimeError, "shutdown requested"):
                    gym.run_task(problem, run_dir_mid, fake_droska, td / "s.sock", 5, 30, True, None)
            mock_popen.assert_not_called()
            self.assertFalse((run_dir_mid / "active" / "Shut_001.json").exists())
            self.assertFalse((run_dir_mid / "active" / "Shut_001.stats.d").exists())

            # Shutdown triggered right before _start_docker_container cleans up active/<slug>.json and stats.d.
            gym._shutdown_event.clear()
            run_dir_pre_spawn = td / "run_pre_spawn"

            def fake_start_raises_shutdown(*args, **kwargs):
                gym._shutdown_event.set()
                raise RuntimeError("shutdown requested")

            with (
                mock.patch.object(gym, "init_task_repo", side_effect=lambda d, _p: d.mkdir(parents=True, exist_ok=True)),
                mock.patch.object(gym, "_start_docker_container", side_effect=fake_start_raises_shutdown),
                mock.patch.object(gym, "_force_remove_container") as mock_force_rm,
            ):
                with self.assertRaisesRegex(RuntimeError, "shutdown requested"):
                    gym.run_task(problem, run_dir_pre_spawn, fake_droska, td / "s.sock", 5, 30, True, None)
            mock_force_rm.assert_not_called()
            self.assertFalse((run_dir_pre_spawn / "active" / "Shut_001.json").exists())
            self.assertFalse((run_dir_pre_spawn / "active" / "Shut_001.stats.d").exists())

            # Simulate docker rm -f killing the run container (rc=137) after shutdown starts.
            gym._shutdown_event.clear()

            def fake_docker_killed(cmd, *args, **kwargs):
                proc = mock.Mock()
                proc.returncode = 137

                def fake_wait(timeout=None):
                    gym._shutdown_event.set()
                    return 137

                proc.wait.side_effect = fake_wait
                proc.poll.return_value = 137
                return proc

            with (
                mock.patch.object(gym, "init_task_repo", side_effect=lambda d, _p: d.mkdir(parents=True, exist_ok=True)),
                mock.patch.object(gym, "grade_solution") as mock_grade,
                mock.patch.object(gym, "_force_remove_container") as mock_force_rm,
                mock.patch.object(gym.subprocess, "Popen", side_effect=fake_docker_killed),
            ):
                with self.assertRaisesRegex(RuntimeError, "shutdown requested"):
                    gym.run_task(problem, td / "run2", fake_droska, td / "s.sock", 5, 30, True, None)
            mock_grade.assert_not_called()
            mock_force_rm.assert_called_once()
            self.assertEqual(gym._ACTIVE_CONTAINERS, {})

    def test_start_docker_container_and_cleanup_all_containers(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.addCleanup(gym._shutdown_event.clear)
        self.addCleanup(lambda: gym._ACTIVE_CONTAINERS.clear())
        gym._shutdown_event.set()
        with mock.patch.object(gym.subprocess, "Popen") as mock_popen:
            with self.assertRaisesRegex(RuntimeError, "shutdown requested"):
                gym._start_docker_container(
                    "blocked-c",
                    ["docker", "run", "noop"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        mock_popen.assert_not_called()
        self.assertNotIn("blocked-c", gym._ACTIVE_CONTAINERS)

        # Real child process blocked on sleep is terminated by _cleanup_all_containers so pool.shutdown returns promptly.
        gym._shutdown_event.clear()
        started = threading.Event()

        def worker() -> int:
            proc = gym._start_docker_container(
                "live-c",
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            started.set()
            try:
                return proc.wait(timeout=30)
            finally:
                gym._unregister_container("live-c")

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(worker)
            self.assertTrue(started.wait(timeout=5.0))
            self.assertIn("live-c", gym._ACTIVE_CONTAINERS)
            t0 = time.monotonic()
            with mock.patch.object(gym, "_force_remove_container") as mock_force_rm:
                gym._cleanup_all_containers()
            mock_force_rm.assert_called_once_with("live-c")
            self.assertNotEqual(fut.result(timeout=5.0), 0)
            pool.shutdown(wait=True)
            self.assertLess(time.monotonic() - t0, 5.0)
        self.assertNotIn("live-c", gym._ACTIVE_CONTAINERS)

        # Stubborn handle surviving terminate() + 2s wait is escalated to kill(), without clearing dict upfront.
        stubborn = mock.Mock()
        stubborn.poll.return_value = None
        stubborn.wait.side_effect = subprocess.TimeoutExpired(cmd="docker", timeout=2)
        gym._ACTIVE_CONTAINERS["stubborn-c"] = stubborn
        seen_during_rm: dict[str, object] = {}

        def capture_rm(name: str) -> None:
            seen_during_rm[name] = dict(gym._ACTIVE_CONTAINERS)

        with mock.patch.object(gym, "_force_remove_container", side_effect=capture_rm):
            gym._cleanup_all_containers()
        self.assertIn("stubborn-c", seen_during_rm["stubborn-c"])
        stubborn.terminate.assert_called_once()
        stubborn.wait.assert_called_once_with(timeout=2)
        stubborn.kill.assert_called_once()
        self.assertIn("stubborn-c", gym._ACTIVE_CONTAINERS)

    def test_model_dir_and_adapter_validated_before_fresh_wipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fake_droska = td / "droska"
            fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
            fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)
            fake_infer = td / "droska-infer"
            fake_infer.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
            fake_infer.chmod(fake_infer.stat().st_mode | stat.S_IXUSR)
            existing_model = td / "model"
            existing_model.mkdir()
            no_infer_dir = td / "no_infer"
            no_infer_dir.mkdir()
            droska_without_infer = no_infer_dir / "droska"
            droska_without_infer.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
            droska_without_infer.chmod(droska_without_infer.stat().st_mode | stat.S_IXUSR)
            runs_dir = td / "runs"
            run_dir = runs_dir / "keep_me"
            run_dir.mkdir(parents=True)
            keep_file = run_dir / "keep.txt"
            keep_file.write_text("important", encoding="utf-8")

            cases = [
                (fake_droska, ["--model-dir", str(td / "missing_model")], "--model-dir not found"),
                (
                    fake_droska,
                    ["--model-dir", str(existing_model), "--adapter", str(td / "missing.drsklr02")],
                    "--adapter not found",
                ),
                (
                    fake_droska,
                    ["--model-dir", str(existing_model), "--start", "-1"],
                    "--start must be >= 0",
                ),
                (
                    fake_droska,
                    ["--model-dir", str(existing_model), "--limit", "-1"],
                    "--limit must be >= 0",
                ),
                (
                    droska_without_infer,
                    ["--model-dir", str(existing_model)],
                    "Expected droska-infer binary next to",
                ),
            ]
            for droska_path, extra_args, expected in cases:
                with self.subTest(expected=expected):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPTS_DIR / "eval_kodcode_gym.py"),
                            "--runs-dir",
                            str(runs_dir),
                            "--run-name",
                            "keep_me",
                            "--fresh",
                            "--droska-bin",
                            str(droska_path),
                            *extra_args,
                        ],
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(expected, proc.stderr)
                    self.assertTrue(keep_file.is_file())

    def test_stop_infer_server_keyboard_interrupt_kills_and_closes_pipes(self) -> None:
        proc = mock.Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = [KeyboardInterrupt(), -9]
        proc.stdout = mock.Mock()
        proc.stderr = mock.Mock()
        with self.assertRaises(KeyboardInterrupt):
            gym.stop_infer_server(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_count, 2)
        proc.stdout.close.assert_called_once()
        proc.stderr.close.assert_called_once()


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
            server_startup_timeout=5.0,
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
        self.assertEqual([s["log_tail_z"] for s in line["teacher_scores"]], [1.25, 1.0])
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
            server_startup_timeout=5.0,
        )
        line_topk = json.loads(out_topk.read_text(encoding="utf-8").strip())
        self.assertEqual([s["log_tail_z"] for s in line_topk["teacher_scores"]], [1.25, 1.0])
        self.assertEqual(line_topk["teacher_scores"][0]["top_k_ids"], [3, 42])
        self.assertEqual(line_topk["teacher_scores"][0]["top_k_logits"], [10.25, 8.0])

        score_reqs = [r for r in self.teacher.requests if r["type"] == "score_sequence"]
        self.assertEqual(len(score_reqs), 2)
        self.assertEqual(score_reqs[0]["score_positions"], [1, 2])
        self.assertEqual(score_reqs[0]["top_k"], 0)
        self.assertEqual(score_reqs[1]["top_k"], 64)

    def test_trainer_droska_infer_cli_and_reload(self) -> None:
        args_file = self.tmp_dir / "captured_args.jsonl"
        out_adapter = self.tmp_dir / "next.drsklr02"
        in_adapter = self.tmp_dir / "prev.drsklr02"
        in_adapter.write_bytes(b"DRSKLR02")
        student_dir = self.tmp_dir / "student_model"
        student_dir.mkdir()
        merge_dir = self.tmp_dir / "merged_single"
        scored_out = self.tmp_dir / "scored_opd_rollouts.jsonl"
        mock_bin = self.tmp_dir / "mock-droska-infer"
        mock_bin.write_text(
            f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
with pathlib.Path({str(args_file)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if args[0] == "train-opd":
    out_idx = args.index("--out-adapter") + 1
    pathlib.Path(args[out_idx]).write_bytes(b"DRSKLR02-next")
elif args[0] == "merge-adapter":
    out_idx = args.index("--out-dir") + 1
    out_dir = pathlib.Path(args[out_idx])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text("{{}}", encoding="utf-8")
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
                str(student_dir),
                "--out-adapter",
                str(out_adapter),
                "--in-adapter",
                str(in_adapter),
                "--merge-out-dir",
                str(merge_dir),
                "--merge-format",
                "w8",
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
        captured_all = [
            json.loads(line)
            for line in args_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(
            captured_all,
            [
                [
                    "train-opd",
                    "--model-dir",
                    str(student_dir),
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
                [
                    "merge-adapter",
                    "--model-dir",
                    str(student_dir),
                    "--adapter",
                    str(out_adapter),
                    "--out-dir",
                    str(merge_dir),
                    "--format",
                    "w8",
                ],
            ],
        )
        self.assertTrue((merge_dir / "config.json").is_file())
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
        empty_rollouts: bool = False,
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
                            "log_tail_z": -1.5,
                            "top_k_ids": [] if top_k == 0 else [tids[pos + 1], 7],
                            "top_k_logits": [] if top_k == 0 else [8.5, 6.0],
                        }}
                        for pos in req["score_positions"]
                    ]
                    resp = {{"type": "sequence_scores", "scores": scores, "pp_tokens": len(tids), "pp_ms": 0.5}}
                elif rtype == "reload_adapter":
                    resp = {{"type": "adapter_reloaded", "path": req["path"], "format": "DRSKLR02"}}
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
        body_write = (
            '(out_dir / "opd_rollouts.jsonl").write_text("", encoding="utf-8")'
            if empty_rollouts
            else """rollout = {
    "task_id": f"Task_{start}",
    "passed": True,
    "token_ids": [1, 2, 3, 4],
    "assistant_mask": [False, False, True, True],
    "student_logprobs": [-0.3, -0.7],
    "role": "worker",
    "phase": "implement",
}
(out_dir / "opd_rollouts.jsonl").write_text(json.dumps(rollout) + "\\n", encoding="utf-8")"""
        )
        mock_gym.write_text(
            f"""#!/usr/bin/env python3
import json, pathlib, sys
EVENTS = pathlib.Path({str(events_log)!r})
args = sys.argv[1:]
with EVENTS.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"kind": "gym", "args": args}}) + "\\n")
runs_dir = pathlib.Path(args[args.index("--runs-dir") + 1])
run_name = args[args.index("--run-name") + 1]
start = int(args[args.index("--start") + 1])
out_dir = runs_dir / run_name
out_dir.mkdir(parents=True, exist_ok=True)
{body_write}
""",
            encoding="utf-8",
        )
        mock_gym.chmod(mock_gym.stat().st_mode | stat.S_IXUSR)
        return fake_droska, mock_infer, mock_gym

    def test_multi_round_sequential_servers_chaining_and_merge(self) -> None:
        events_log = self.tmp_dir / "events.jsonl"
        work_dir = self.tmp_dir / "work"
        merge_dir = self.tmp_dir / "merged_student"
        teacher_dir = self.tmp_dir / "teacher_model"
        student_dir = self.tmp_dir / "student_model"
        teacher_dir.mkdir()
        student_dir.mkdir()
        dataset_path = self.tmp_dir / "kodcode.jsonl"
        dataset_path.write_text("{}\n", encoding="utf-8")
        init_adapter = self.tmp_dir / "init.drsklr02"
        init_adapter.write_bytes(b"DRSKLR02-init")
        fake_droska, mock_infer, mock_gym = self._write_mock_multiround_tools(events_log)

        argv = [
            "run_opd_loop.py",
            "--rounds",
            "2",
            "--teacher-model-dir",
            str(teacher_dir),
            "--student-model-dir",
            str(student_dir),
            "--droska-infer-bin",
            str(mock_infer),
            "--droska-bin",
            str(fake_droska),
            "--gym-dataset",
            str(dataset_path),
            "--gym-run-name",
            "opd_test",
            "--gym-start",
            "5",
            "--gym-tasks-per-round",
            "4",
            "--gym-jobs",
            "3",
            "--gym-max-ticks",
            "12",
            "--gym-max-tokens",
            "2048",
            "--gym-task-timeout",
            "90",
            "--gym-subset",
            "Prefill",
            "--gym-difficulty",
            "easy",
            "--gym-style",
            "instruct",
            "--gym-shuffle",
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
            self.assertEqual(g_args[g_args.index("--runs-dir") + 1], str(work_dir / "gym_runs"))
            self.assertEqual(g_args[g_args.index("--run-name") + 1], f"opd_test_r{idx}")
            self.assertIn("--fresh", g_args)
            self.assertIn("--shuffle", g_args)
            self.assertEqual(g_args[g_args.index("--start") + 1], str(5 + (idx - 1) * 4))
            self.assertEqual(g_args[g_args.index("--limit") + 1], "4")
            self.assertEqual(g_args[g_args.index("--infer-addr") + 1], student_sock_addr)
            self.assertEqual(g_args[g_args.index("--dataset-path") + 1], str(dataset_path))
            self.assertEqual(g_args[g_args.index("--subset") + 1], "Prefill")
            self.assertEqual(g_args[g_args.index("--difficulty") + 1], "easy")
            self.assertEqual(g_args[g_args.index("--style") + 1], "instruct")
            self.assertEqual(g_args[g_args.index("--seed") + 1], "42")
            self.assertEqual(g_args[g_args.index("--jobs") + 1], "3")
            self.assertEqual(g_args[g_args.index("--max-ticks") + 1], "12")
            self.assertEqual(g_args[g_args.index("--max-tokens") + 1], "2048")
            self.assertEqual(g_args[g_args.index("--task-timeout") + 1], "90")

        teacher_log = (work_dir / "teacher_server.log").read_text(encoding="utf-8")
        self.assertIn("=== round 1/2 teacher start ===", teacher_log)
        self.assertIn("=== round 2/2 teacher start ===", teacher_log)
        student_log = (work_dir / "student_server.log").read_text(encoding="utf-8")
        self.assertIn("=== round 1/2 student start ===", student_log)
        self.assertIn("=== round 2/2 student start ===", student_log)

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
                    str(student_dir),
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
        work_dir = self.tmp_dir / "work_watch"
        watch_dir = self.tmp_dir / "watch_multi"
        watch_dir.mkdir()
        init_adapter = self.tmp_dir / "init_watch.drsklr02"
        init_adapter.write_bytes(b"DRSKLR02-init")
        fake_droska, mock_infer, mock_gym = self._write_mock_multiround_tools(events_log)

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
                "--in-adapter",
                str(init_adapter),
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
            [{"type": "reload_adapter", "path": str(init_adapter.resolve())}]
            + [{"type": "reload_adapter", "path": str(p)} for p in produced_adapters],
        )

    def test_multi_round_external_teacher_no_init_adapter_no_merge(self) -> None:
        events_log = self.tmp_dir / "events_ext.jsonl"
        work_dir = self.tmp_dir / "work_ext"
        student_dir = self.tmp_dir / "student_ext"
        student_dir.mkdir()
        fake_droska, mock_infer, mock_gym = self._write_mock_multiround_tools(events_log)

        argv = [
            "run_opd_loop.py",
            "--rounds",
            "2",
            "--teacher-addr",
            f"unix:{self.teacher_sock}",
            "--student-model-dir",
            str(student_dir),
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

    def test_empty_rollouts_fail_before_teacher_server_launch(self) -> None:
        empty_rollouts = self.tmp_dir / "empty_rollouts.jsonl"
        empty_rollouts.write_text("", encoding="utf-8")
        teacher_dir = self.tmp_dir / "teacher_empty"
        teacher_dir.mkdir()
        student_dir = self.tmp_dir / "student_empty"
        student_dir.mkdir()
        events_log = self.tmp_dir / "events_empty.jsonl"
        fake_droska, mock_infer, mock_gym = self._write_mock_multiround_tools(
            events_log,
            empty_rollouts=True,
        )

        # Single-round score_rollouts must reject before spawning teacher.
        with mock.patch.object(opd, "start_teacher_server") as mock_start:
            with self.assertRaises(RuntimeError):
                opd.score_rollouts(
                    rollouts_path=empty_rollouts,
                    scored_out_path=self.tmp_dir / "scored_empty.jsonl",
                    teacher_addr=None,
                    teacher_model_dir=str(teacher_dir),
                    infer_bin=mock_infer,
                    top_k=64,
                    rpc_timeout=10.0,
                    server_startup_timeout=5.0,
                )
            mock_start.assert_not_called()

        # Multi-round mode must reject before launching teacher server.
        argv = [
            "run_opd_loop.py",
            "--rounds",
            "1",
            "--teacher-model-dir",
            str(teacher_dir),
            "--student-model-dir",
            str(student_dir),
            "--droska-infer-bin",
            str(mock_infer),
            "--droska-bin",
            str(fake_droska),
            "--gym-run-name",
            "opd_empty",
            "--gym-tasks-per-round",
            "1",
            "--work-dir",
            str(self.tmp_dir / "work_empty"),
        ]
        with (
            mock.patch.object(opd, "EVAL_GYM_SCRIPT", mock_gym),
            mock.patch.object(sys, "argv", argv),
        ):
            with self.assertRaises(RuntimeError):
                opd.main()

        events = [
            json.loads(line)
            for line in events_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([e for e in events if e["kind"] == "serve" and e["role"] == "teacher"], [])

    def test_opd_defaults_and_upfront_validation(self) -> None:
        with mock.patch.object(
            sys,
            "argv",
            ["run_opd_loop.py", "--rollouts", str(self.rollouts_path), "--teacher-addr", f"unix:{self.teacher_sock}"],
        ):
            defaults = opd.parse_args()
        self.assertEqual(defaults.rpc_timeout, 900.0)
        self.assertEqual(defaults.gym_task_timeout, 1200)
        self.assertEqual(defaults.server_startup_timeout, 300.0)
        self.assertEqual(defaults.gym_start, 0)
        self.assertFalse(defaults.gym_shuffle)
        self.assertIsNone(defaults.gym_max_tokens)

        student_dir = self.tmp_dir / "val_student"
        student_dir.mkdir()
        fake_droska = self.tmp_dir / "val_droska"
        fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
        fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)
        fake_infer = self.tmp_dir / "val_infer"
        fake_infer.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
        fake_infer.chmod(fake_infer.stat().st_mode | stat.S_IXUSR)

        bad_cases = [
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--student-addr",
                    f"unix:{self.student_sock}",
                    "--trainer",
                    "droska-infer",
                    "--student-model-dir",
                    str(student_dir),
                    "--out-adapter",
                    str(self.tmp_dir / "o.drsklr02"),
                    "--droska-infer-bin",
                    str(fake_infer),
                    "--mode",
                    "topk-hybrid",
                    "--top-k",
                    "0",
                ],
                "top-k >= 1",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--student-addr",
                    f"unix:{self.student_sock}",
                    "--trainer",
                    "droska-infer",
                    "--student-model-dir",
                    str(student_dir),
                    "--merge-out-dir",
                    str(student_dir),
                    "--out-adapter",
                    str(self.tmp_dir / "o.drsklr02"),
                    "--droska-infer-bin",
                    str(fake_infer),
                ],
                "must differ from --student-model-dir",
            ),
            (
                [
                    "--rounds",
                    "1",
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--student-addr",
                    "127.0.0.1:8080",
                    "--trainer",
                    "watch-dir",
                    "--watch-dir",
                    str(self.tmp_dir),
                    "--work-dir",
                    str(self.tmp_dir / "w"),
                    "--gym-run-name",
                    "r",
                    "--gym-tasks-per-round",
                    "1",
                    "--droska-bin",
                    str(fake_droska),
                ],
                "unix:<path>",
            ),
            (
                [
                    "--rounds",
                    "1",
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--student-model-dir",
                    str(student_dir),
                    "--work-dir",
                    str(self.tmp_dir / "w2"),
                    "--gym-run-name",
                    "r",
                    "--gym-tasks-per-round",
                    "1",
                    "--gym-seed",
                    "42",
                    "--droska-bin",
                    str(fake_droska),
                    "--droska-infer-bin",
                    str(fake_infer),
                ],
                "--gym-seed requires --gym-shuffle",
            ),
            (
                [
                    "--rounds",
                    "1",
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--student-model-dir",
                    str(self.tmp_dir / "missing_student"),
                    "--work-dir",
                    str(self.tmp_dir / "w3"),
                    "--gym-run-name",
                    "r",
                    "--gym-tasks-per-round",
                    "1",
                    "--droska-bin",
                    str(fake_droska),
                    "--droska-infer-bin",
                    str(fake_infer),
                ],
                "--student-model-dir not found",
            ),
            (
                [
                    "--rounds",
                    "1",
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--student-model-dir",
                    str(student_dir),
                    "--work-dir",
                    str(self.tmp_dir / "w4"),
                    "--gym-run-name",
                    "r",
                    "--gym-tasks-per-round",
                    "1",
                    "--gym-start",
                    "-1",
                    "--droska-bin",
                    str(fake_droska),
                    "--droska-infer-bin",
                    str(fake_infer),
                ],
                "--gym-start must be >= 0",
            ),
            (
                [
                    "--rounds",
                    "1",
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--student-model-dir",
                    str(student_dir),
                    "--work-dir",
                    str(self.tmp_dir / "w5"),
                    "--gym-run-name",
                    "r",
                    "--gym-tasks-per-round",
                    "1",
                    "--gym-max-tokens",
                    "0",
                    "--droska-bin",
                    str(fake_droska),
                    "--droska-infer-bin",
                    str(fake_infer),
                ],
                "--gym-max-tokens must be >= 1",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    "unix:",
                    "--student-addr",
                    f"unix:{self.student_sock}",
                    "--trainer",
                    "watch-dir",
                    "--watch-dir",
                    str(self.tmp_dir),
                ],
                "--teacher-addr unix: path must be non-empty",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--student-addr",
                    "unix:",
                    "--trainer",
                    "watch-dir",
                    "--watch-dir",
                    str(self.tmp_dir),
                ],
                "--student-addr unix: path must be non-empty",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--fkl-weight",
                    "1.5",
                ],
                "--fkl-weight",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--fkl-weight",
                    "nan",
                ],
                "--fkl-weight",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--temperature",
                    "0",
                ],
                "--temperature",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--rank",
                    "0",
                ],
                "--rank",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--alpha",
                    "-1",
                ],
                "--alpha",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--lr",
                    "0",
                ],
                "--lr",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--max-grad-norm",
                    "0",
                ],
                "--max-grad-norm",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--steps",
                    "0",
                ],
                "--steps",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--gym-max-ticks",
                    "0",
                ],
                "--gym-max-ticks",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--gym-task-timeout",
                    "0",
                ],
                "--gym-task-timeout",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--rpc-timeout",
                    "0",
                ],
                "--rpc-timeout",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--server-startup-timeout",
                    "inf",
                ],
                "--server-startup-timeout",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--adapter-timeout",
                    "-1",
                ],
                "--adapter-timeout",
            ),
            (
                [
                    "--rollouts",
                    str(self.rollouts_path),
                    "--teacher-addr",
                    f"unix:{self.teacher_sock}",
                    "--poll-interval",
                    "0",
                ],
                "--poll-interval",
            ),
        ]
        for args, expected_msg in bad_cases:
            with self.subTest(expected=expected_msg):
                proc = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "run_opd_loop.py"), *args],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(expected_msg, proc.stderr)

    def test_wait_for_updated_adapter_ignores_file_not_found_race(self) -> None:
        watch_dir = self.tmp_dir / "watch_race"
        watch_dir.mkdir()
        vanishing = watch_dir / "vanish.drsklr02"
        vanishing.write_bytes(b"temp")
        final_adapter = watch_dir / "final.drsklr02"
        final_adapter.write_bytes(b"ready")

        orig_stat = Path.stat
        raised_once = False

        def flaky_stat(path_self: Path, *args, **kwargs):
            nonlocal raised_once
            if path_self == vanishing and not raised_once:
                raised_once = True
                raise FileNotFoundError("vanished during atomic rename")
            return orig_stat(path_self, *args, **kwargs)

        with mock.patch.object(Path, "stat", flaky_stat):
            found = opd.wait_for_updated_adapter(
                watch_dir=watch_dir,
                before={},
                timeout=1.0,
                poll_interval=0.01,
            )
        self.assertTrue(raised_once)
        self.assertEqual(found, final_adapter)

    def test_wait_for_updated_adapter_detects_inode_change_and_skips_dotfiles(self) -> None:
        watch_dir = self.tmp_dir / "watch_ino"
        watch_dir.mkdir()
        hidden = watch_dir / ".hidden.drsklr02"
        hidden.write_bytes(b"hidden")
        adapter = watch_dir / "step.drsklr02"
        adapter.write_bytes(b"aaaa")
        before = opd.snapshot_adapters(watch_dir)
        self.assertEqual(list(before.keys()), [adapter])

        orig_st = adapter.stat()
        replacement = watch_dir / ".step.drsklr02.tmp"
        replacement.write_bytes(b"bbbb")
        os.utime(replacement, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
        self.assertNotEqual(replacement.stat().st_ino, orig_st.st_ino)
        os.replace(replacement, adapter)

        found = opd.wait_for_updated_adapter(
            watch_dir=watch_dir,
            before=before,
            timeout=1.0,
            poll_interval=0.01,
        )
        self.assertEqual(found, adapter)

    def test_load_and_validate_rollouts_requires_task_id_and_passed(self) -> None:
        base_row = {
            "task_id": "Prefill_001",
            "passed": True,
            "token_ids": [1, 2, 3],
            "assistant_mask": [False, False, True],
            "student_logprobs": [-0.2],
        }
        for label, row, exc_type in (
            ("missing_task_id", {k: v for k, v in base_row.items() if k != "task_id"}, KeyError),
            ("missing_passed", {k: v for k, v in base_row.items() if k != "passed"}, KeyError),
            ("bad_task_id", {**base_row, "task_id": 123}, ValueError),
            ("bad_passed", {**base_row, "passed": "false"}, ValueError),
        ):
            with self.subTest(case=label):
                p = self.tmp_dir / f"{label}.jsonl"
                p.write_text(json.dumps(row) + "\n", encoding="utf-8")
                with self.assertRaises(exc_type):
                    opd.load_and_validate_rollouts(p)

    def test_sigterm_during_gym_cmd_sends_sigterm_not_sigkill(self) -> None:
        started_flag = self.tmp_dir / "gym_started"
        term_flag = self.tmp_dir / "gym_got_sigterm"
        mock_gym = self.tmp_dir / "mock_gym_sigterm.py"
        mock_gym.write_text(
            f"""#!/usr/bin/env python3
import pathlib, signal, time
def _on_term(_sig, _frame):
    pathlib.Path({str(term_flag)!r}).write_text("sigterm", encoding="utf-8")
    raise SystemExit(128 + signal.SIGTERM)
signal.signal(signal.SIGTERM, _on_term)
pathlib.Path({str(started_flag)!r}).write_text("1", encoding="utf-8")
time.sleep(30)
""",
            encoding="utf-8",
        )
        fake_droska = self.tmp_dir / "droska_sig"
        fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
        fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)
        watch_dir = self.tmp_dir / "watch_sig"
        watch_dir.mkdir()
        driver = self.tmp_dir / "opd_sig_driver.py"
        driver.write_text(
            f"""import pathlib, sys
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import run_opd_loop as opd
opd.EVAL_GYM_SCRIPT = pathlib.Path({str(mock_gym)!r})
sys.argv = [
    "run_opd_loop.py",
    "--rounds", "1",
    "--teacher-addr", {f"unix:{self.teacher_sock}"!r},
    "--student-addr", {f"unix:{self.student_sock}"!r},
    "--trainer", "watch-dir",
    "--watch-dir", {str(watch_dir)!r},
    "--droska-bin", {str(fake_droska)!r},
    "--gym-run-name", "sig_r",
    "--gym-tasks-per-round", "1",
    "--work-dir", {str(self.tmp_dir / "work_sig")!r},
]
opd.main()
""",
            encoding="utf-8",
        )
        proc = subprocess.Popen(
            [sys.executable, str(driver)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not started_flag.exists():
            time.sleep(0.02)
        self.assertTrue(started_flag.exists())
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5.0)
        self.assertEqual(proc.returncode, 128 + signal.SIGTERM)
        self.assertEqual(term_flag.read_text(encoding="utf-8"), "sigterm")
        proc.stdout.close()
        proc.stderr.close()

    def test_mid_round_local_student_crash_raises_runtime_error(self) -> None:
        events_log = self.tmp_dir / "events_student_crash.jsonl"
        work_dir = self.tmp_dir / "work_student_crash"
        teacher_dir = self.tmp_dir / "teacher_crash"
        student_dir = self.tmp_dir / "student_crash"
        teacher_dir.mkdir()
        student_dir.mkdir()
        fake_droska, mock_infer, _ = self._write_mock_multiround_tools(events_log)

        crash_gym = self.tmp_dir / "mock_gym_kill_student.py"
        crash_gym.write_text(
            f"""#!/usr/bin/env python3
import json, os, pathlib, signal, sys, time
events = [json.loads(line) for line in pathlib.Path({str(events_log)!r}).read_text(encoding="utf-8").splitlines() if line.strip()]
student_pid = next(e["pid"] for e in events if e["kind"] == "serve" and e["role"] == "student")
os.kill(student_pid, signal.SIGKILL)
deadline = time.monotonic() + 5.0
stat_path = pathlib.Path(f"/proc/{{student_pid}}/stat")
while time.monotonic() < deadline:
    try:
        stat_text = stat_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        break
    state = stat_text.rsplit(")", 1)[1].lstrip().split(" ", 1)[0]
    if state == "Z":
        break
    time.sleep(0.02)
args = sys.argv[1:]
out_dir = pathlib.Path(args[args.index("--runs-dir") + 1]) / args[args.index("--run-name") + 1]
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "opd_rollouts.jsonl").write_text(json.dumps({{
    "task_id": "Task_0",
    "passed": True,
    "token_ids": [1, 2, 3, 4],
    "assistant_mask": [False, False, True, True],
    "student_logprobs": [-0.3, -0.7],
}}) + "\\n", encoding="utf-8")
""",
            encoding="utf-8",
        )
        crash_gym.chmod(crash_gym.stat().st_mode | stat.S_IXUSR)

        argv = [
            "run_opd_loop.py",
            "--rounds",
            "1",
            "--teacher-model-dir",
            str(teacher_dir),
            "--student-model-dir",
            str(student_dir),
            "--droska-infer-bin",
            str(mock_infer),
            "--droska-bin",
            str(fake_droska),
            "--gym-run-name",
            "opd_crash",
            "--gym-tasks-per-round",
            "1",
            "--work-dir",
            str(work_dir),
        ]
        with (
            mock.patch.object(opd, "EVAL_GYM_SCRIPT", crash_gym),
            mock.patch.object(sys, "argv", argv),
        ):
            with self.assertRaisesRegex(RuntimeError, "Student server exited unexpectedly mid-round"):
                opd.main()

        events = [
            json.loads(line)
            for line in events_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([e for e in events if e["kind"] == "serve" and e["role"] == "teacher"], [])

    def test_opd_start_teacher_server_timeout_and_log_file(self) -> None:
        fake_infer = self.tmp_dir / "hang_teacher"
        fake_infer.write_text(
            "#!/usr/bin/env python3\nimport sys, time\nsys.stderr.write('teacher booting\\n')\nsys.stderr.flush()\ntime.sleep(30)\n",
            encoding="utf-8",
        )
        fake_infer.chmod(fake_infer.stat().st_mode | stat.S_IXUSR)
        log_path = self.tmp_dir / "teacher_timeout.log"
        t0 = time.monotonic()
        with self.assertRaises(RuntimeError) as ctx:
            opd.start_teacher_server(
                infer_bin=fake_infer,
                model_dir=str(self.tmp_dir),
                sock_path=self.tmp_dir / "t.sock",
                stderr_log=log_path,
                timeout=0.3,
            )
        self.assertLess(time.monotonic() - t0, 2.5)
        self.assertIn("teacher booting", str(ctx.exception))
        self.assertIn("teacher booting", log_path.read_text(encoding="utf-8"))

    def test_opd_sigterm_exits_143_and_stops_server(self) -> None:
        started_flag = self.tmp_dir / "opd_srv_started"
        stopped_flag = self.tmp_dir / "opd_srv_stopped"
        fake_infer = self.tmp_dir / "sigterm_infer"
        fake_infer.write_text(
            f"""#!/usr/bin/env python3
import pathlib, signal, time
pathlib.Path({str(started_flag)!r}).write_text("1", encoding="utf-8")
def _stop(_sig, _frame):
    pathlib.Path({str(stopped_flag)!r}).write_text("1", encoding="utf-8")
    raise SystemExit(0)
signal.signal(signal.SIGTERM, _stop)
time.sleep(30)
""",
            encoding="utf-8",
        )
        fake_infer.chmod(fake_infer.stat().st_mode | stat.S_IXUSR)
        teacher_dir = self.tmp_dir / "sig_teacher"
        teacher_dir.mkdir()
        proc = subprocess.Popen(
            [
                sys.executable,
                str(SCRIPTS_DIR / "run_opd_loop.py"),
                "--rollouts",
                str(self.rollouts_path),
                "--teacher-model-dir",
                str(teacher_dir),
                "--student-addr",
                f"unix:{self.student_sock}",
                "--droska-infer-bin",
                str(fake_infer),
                "--trainer",
                "watch-dir",
                "--watch-dir",
                str(self.tmp_dir),
                "--server-startup-timeout",
                "30",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not started_flag.exists():
            time.sleep(0.02)
        self.assertTrue(started_flag.exists())
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5.0)
        self.assertEqual(proc.returncode, 128 + signal.SIGTERM)
        self.assertTrue(stopped_flag.exists())
        proc.stdout.close()
        proc.stderr.close()

    def test_pgid_sigterm_preserves_gym_finally_and_masks_second_sigterm(self) -> None:
        # 1. PGID SIGTERM delivered to both run_opd_loop.py and child eval_kodcode_gym.py
        #    does not abort eval_kodcode_gym.py's finally cleanup.
        gym_started = self.tmp_dir / "pgid_gym_started"
        gym_cleanup_done = self.tmp_dir / "pgid_gym_cleanup_done"
        dataset_path = self.tmp_dir / "pgid_kc.jsonl"
        dataset_path.write_text(
            json.dumps(
                {
                    "question_id": "Pgid_001",
                    "question": "Return 1.",
                    "test": "def test_ok(): pass\n",
                    "test_info": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        fake_droska = self.tmp_dir / "droska_pgid"
        fake_droska.write_text("#!/usr/bin/env sh\nexit 0\n", encoding="utf-8")
        fake_droska.chmod(fake_droska.stat().st_mode | stat.S_IXUSR)
        watch_dir = self.tmp_dir / "watch_pgid"
        watch_dir.mkdir()
        gym_driver = self.tmp_dir / "gym_pgid_driver.py"
        gym_driver.write_text(
            f"""#!/usr/bin/env python3
import os, pathlib, signal, sys, time
from unittest import mock
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import eval_kodcode_gym as gym

def fake_run_task(*args, **kwargs):
    pathlib.Path({str(gym_started)!r}).write_text("1", encoding="utf-8")
    gym._shutdown_event.wait(10.0)
    raise RuntimeError("shutdown requested")

def fake_cleanup():
    time.sleep(0.15)
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(0.15)
    pathlib.Path({str(gym_cleanup_done)!r}).write_text("done", encoding="utf-8")

with (
    mock.patch.object(gym, "ensure_docker_image"),
    mock.patch.object(gym, "run_task", side_effect=fake_run_task),
    mock.patch.object(gym, "_cleanup_all_containers", side_effect=fake_cleanup),
):
    sys.argv = ["eval_kodcode_gym.py", *sys.argv[1:]]
    gym.main()
""",
            encoding="utf-8",
        )
        gym_driver.chmod(gym_driver.stat().st_mode | stat.S_IXUSR)
        opd_driver = self.tmp_dir / "opd_pgid_driver.py"
        opd_driver.write_text(
            f"""import pathlib, sys
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import run_opd_loop as opd
opd.EVAL_GYM_SCRIPT = pathlib.Path({str(gym_driver)!r})
sys.argv = [
    "run_opd_loop.py",
    "--rounds", "1",
    "--teacher-addr", {f"unix:{self.teacher_sock}"!r},
    "--student-addr", {f"unix:{self.student_sock}"!r},
    "--trainer", "watch-dir",
    "--watch-dir", {str(watch_dir)!r},
    "--droska-bin", {str(fake_droska)!r},
    "--gym-dataset", {str(dataset_path)!r},
    "--gym-run-name", "pgid_r",
    "--gym-tasks-per-round", "1",
    "--work-dir", {str(self.tmp_dir / "work_pgid")!r},
]
opd.main()
""",
            encoding="utf-8",
        )
        opd_proc = subprocess.Popen(
            [sys.executable, str(opd_driver)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not gym_started.exists():
            time.sleep(0.02)
        self.assertTrue(gym_started.exists())
        os.killpg(opd_proc.pid, signal.SIGTERM)
        opd_proc.wait(timeout=5.0)
        self.assertEqual(opd_proc.returncode, 128 + signal.SIGTERM)
        self.assertTrue(gym_cleanup_done.exists())
        opd_proc.stdout.close()
        opd_proc.stderr.close()

        # 2. A second SIGTERM during _run_interruptible_subprocess's grace wait does not orphan the child.
        child_started = self.tmp_dir / "grace_child_started"
        child_done = self.tmp_dir / "grace_child_done"
        child_script = self.tmp_dir / "grace_child.py"
        child_script.write_text(
            f"""#!/usr/bin/env python3
import os, pathlib, signal, time
stopping = False
def _on_term(_sig, _frame):
    global stopping
    stopping = True
signal.signal(signal.SIGTERM, _on_term)
pathlib.Path({str(child_started)!r}).write_text(str(os.getpid()), encoding="utf-8")
while not stopping:
    time.sleep(0.02)
time.sleep(0.3)
pathlib.Path({str(child_done)!r}).write_text("clean", encoding="utf-8")
""",
            encoding="utf-8",
        )
        grace_driver = self.tmp_dir / "grace_driver.py"
        grace_driver.write_text(
            f"""import signal, sys
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import run_opd_loop as opd
signal.signal(signal.SIGTERM, opd._handle_sigterm)
opd._run_interruptible_subprocess([sys.executable, {str(child_script)!r}], grace_timeout=5.0)
""",
            encoding="utf-8",
        )
        g_proc = subprocess.Popen(
            [sys.executable, str(grace_driver)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not child_started.exists():
            time.sleep(0.02)
        self.assertTrue(child_started.exists())
        child_pid = int(child_started.read_text(encoding="utf-8"))
        g_proc.send_signal(signal.SIGTERM)
        time.sleep(0.05)
        g_proc.send_signal(signal.SIGTERM)
        g_proc.wait(timeout=5.0)
        self.assertEqual(g_proc.returncode, 128 + signal.SIGTERM)
        self.assertEqual(child_done.read_text(encoding="utf-8"), "clean")
        self.assertFalse(Path(f"/proc/{child_pid}").exists())
        g_proc.stdout.close()
        g_proc.stderr.close()

        # 3. stop_process escalates to kill() on KeyboardInterrupt during wait() and closes pipes.
        mock_proc = mock.Mock()
        mock_proc.poll.return_value = None
        mock_proc.wait.side_effect = [KeyboardInterrupt(), -9]
        mock_proc.stdout = mock.Mock()
        mock_proc.stderr = mock.Mock()
        prev = signal.getsignal(signal.SIGTERM)
        with self.assertRaises(KeyboardInterrupt):
            opd.stop_process(mock_proc)
        mock_proc.terminate.assert_called_once()
        mock_proc.kill.assert_called_once()
        self.assertEqual(mock_proc.wait.call_count, 2)
        mock_proc.stdout.close.assert_called_once()
        mock_proc.stderr.close.assert_called_once()
        self.assertEqual(signal.getsignal(signal.SIGTERM), prev)

    def test_single_round_score_rollouts_cleanup_and_early_exit(self) -> None:
        teacher_dir = self.tmp_dir / "m1_teacher"
        teacher_dir.mkdir()
        temp_parent = self.tmp_dir / "m1_tmp"
        temp_parent.mkdir()
        orig_mkdtemp = tempfile.mkdtemp

        def mkdtemp_in_tmp(prefix: str = "tmp"):
            return orig_mkdtemp(prefix=prefix, dir=str(temp_parent))

        # Startup failure and SIGTERM must clean up droska-opd-teacher-* temp dir.
        for exc in (RuntimeError("boot failed"), SystemExit(128 + signal.SIGTERM)):
            with self.subTest(exc=type(exc).__name__):
                with (
                    mock.patch.object(opd.tempfile, "mkdtemp", side_effect=mkdtemp_in_tmp),
                    mock.patch.object(opd, "start_teacher_server", side_effect=exc),
                ):
                    with self.assertRaises(type(exc)):
                        opd.score_rollouts(
                            rollouts_path=self.rollouts_path,
                            scored_out_path=self.tmp_dir / "never_written.jsonl",
                            teacher_addr=None,
                            teacher_model_dir=str(teacher_dir),
                            infer_bin=Path("/nonexistent"),
                            top_k=0,
                            rpc_timeout=10.0,
                            server_startup_timeout=5.0,
                        )
                self.assertEqual(list(temp_parent.glob("droska-opd-teacher-*")), [])

        # Early local teacher_proc exit raises RuntimeError before writing scored_out_path.
        scored_out = self.tmp_dir / "early_exit_scored.jsonl"
        dead_teacher = mock.Mock()
        dead_teacher.returncode = 137
        dead_teacher.poll.return_value = 137
        dead_teacher.stdout = None
        dead_teacher.stderr = None

        def fake_start_early_exit(_infer_bin, _model_dir, sock_path, stderr_log, timeout):
            os.symlink(self.teacher_sock, sock_path)
            return dead_teacher

        with (
            mock.patch.object(opd.tempfile, "mkdtemp", side_effect=mkdtemp_in_tmp),
            mock.patch.object(opd, "start_teacher_server", side_effect=fake_start_early_exit),
        ):
            with self.assertRaisesRegex(RuntimeError, "Teacher server exited unexpectedly with code 137"):
                opd.score_rollouts(
                    rollouts_path=self.rollouts_path,
                    scored_out_path=scored_out,
                    teacher_addr=None,
                    teacher_model_dir=str(teacher_dir),
                    infer_bin=Path("/nonexistent"),
                    top_k=0,
                    rpc_timeout=10.0,
                    server_startup_timeout=5.0,
                )
        self.assertFalse(scored_out.exists())
        self.assertEqual(list(temp_parent.glob("droska-opd-teacher-*")), [])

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
                    {"type": "adapter_reloaded", "path": None, "format": "DRSKLR02"},
                )
        finally:
            tcp_server.shutdown()
            tcp_server.server_close()


if __name__ == "__main__":
    unittest.main()
