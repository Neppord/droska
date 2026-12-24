#!/usr/bin/env python3
"""Generate non-HumanEval droska agent traces (Python + Rust) and export Qwen4 SFT JSONL."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_ROOT = REPO_ROOT / "benchmarks" / "sft-traces" / "runs"
DEFAULT_RUN_NAME = "droska-sft-v2-flat-ticket"
DEFAULT_OUT_JSONL = Path("/data/virvel_miniswe_lmhead/droska_sft_traces_v2.jsonl")
DEFAULT_OUT_REPORT = Path("/data/virvel_miniswe_lmhead/droska_sft_traces_v2_report.json")
DEFAULT_DROSKA_BIN = REPO_ROOT / "target" / "release" / "droska"
DEFAULT_PI_MODEL = "google-ai-ultra/gemini-helium"
DEFAULT_MAX_TICKS = 100
DEFAULT_TASK_TIMEOUT_SEC = 420
DEFAULT_JOBS = 4

TASK_GITIGNORE = "__pycache__/\n*.pyc\n.pytest_cache/\ntarget/\nCargo.lock\n"
PYTHON_SCOPED_DROSKA_CONFIG = (
    "tools:\n"
    "  - list_dir\n"
    "  - read_file\n"
    "  - edit_file\n"
    "  - write_file\n"
    "  - ticket\n"
    "  - python\n"
)
PYTHON_SCOPED_TASKS = frozenset({
    "py_ini_parser",
    "py_csv_writer",
    "py_token_bucket",
    "py_duration",
    "py_semver",
    "py_ttl_cache",
})
TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def rust_cargo_toml(name: str) -> str:
    return (
        "[workspace]\n\n"
        "[package]\n"
        f'name = "{name}"\n'
        'version = "0.1.0"\n'
        'edition = "2024"\n'
    )


def build_tasks() -> list[dict]:
    """Return 32 original non-HumanEval tasks (22 Python + 10 Rust)."""
    tasks: list[dict] = [
        # --- 12 single-file Python implementation/feature tasks ---
        {
            "task_id": "py_ini_parser",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `parse_ini(text: str) -> dict[str, dict[str, str]]` and "
                "`get_bool(cfg, section, key, default=False)` in `ini_parser.py` handling "
                "sections, `#`/`;` comments, blank lines, whitespace trimming, and rejecting "
                "malformed lines with `ValueError`. Add unit tests in `test_ini_parser.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "ini_parser.py": (
                    "def parse_ini(text: str) -> dict[str, dict[str, str]]:\n"
                    '    """Parse INI text into nested section -> key -> value dict."""\n'
                    "    raise NotImplementedError\n\n"
                    "def get_bool(\n"
                    "    cfg: dict[str, dict[str, str]], section: str, key: str, default: bool = False\n"
                    ") -> bool:\n"
                    '    """Read a boolean value (true/false/yes/no/1/0, case-insensitive)."""\n'
                    "    raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_csv_writer",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement RFC-4180 `parse_csv_line(line: str) -> list[str]` and "
                "`format_csv_row(fields: list[str]) -> str` in `csv_codec.py` supporting quoted fields, "
                "embedded commas, escaped double quotes (`\"\"`), and unclosed-quote `ValueError`. "
                "Add tests in `test_csv_codec.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "csv_codec.py": (
                    "def parse_csv_line(line: str) -> list[str]:\n"
                    '    """Parse one RFC-4180 CSV line without external modules."""\n'
                    "    raise NotImplementedError\n\n"
                    "def format_csv_row(fields: list[str]) -> str:\n"
                    '    """Format fields as a single RFC-4180 CSV row."""\n'
                    "    raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_token_bucket",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `TokenBucket` in `token_bucket.py` with injectable monotonic clock `clock_fn`, "
                "`allow(cost: float = 1.0) -> bool`, `available() -> float`, and validation for negative "
                "capacity/rate/cost (`ValueError`). Add unit tests in `test_token_bucket.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "token_bucket.py": (
                    "import time\n"
                    "from typing import Callable\n\n"
                    "class TokenBucket:\n"
                    "    def __init__(\n"
                    "        self,\n"
                    "        capacity: float,\n"
                    "        refill_per_sec: float,\n"
                    "        clock_fn: Callable[[], float] = time.monotonic,\n"
                    "    ) -> None:\n"
                    "        raise NotImplementedError\n\n"
                    "    def available(self) -> float:\n"
                    "        raise NotImplementedError\n\n"
                    "    def allow(self, cost: float = 1.0) -> bool:\n"
                    "        raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_duration",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `parse_duration(text: str) -> int` and `format_duration(seconds: int) -> str` "
                "in `duration.py` supporting `d`, `h`, `m`, `s` units (e.g. `'1h 30m 5s'` <-> `5405`), "
                "rejecting invalid or negative inputs with `ValueError`, and formatting `0` as `'0s'`. "
                "Verify with unit tests in `test_duration.py` using `python3 -m unittest`."
            ),
            "files": {
                "duration.py": (
                    "def parse_duration(text: str) -> int:\n"
                    '    """Parse a human duration string like \'2h 15m 10s\' into seconds."""\n'
                    "    raise NotImplementedError\n\n"
                    "def format_duration(seconds: int) -> str:\n"
                    '    """Format non-negative integer seconds into compact units like \'1h 2m 3s\'."""\n'
                    "    raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_semver",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `SemVer` parsing, validation, and ordering in `semver.py` supporting "
                "`MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]` (build metadata ignored in comparisons, "
                "prerelease sorts before release, numeric prerelease identifiers compare numerically). "
                "Add unit tests in `test_semver.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "semver.py": (
                    "from dataclasses import dataclass\n\n"
                    "@dataclass(frozen=True)\n"
                    "class SemVer:\n"
                    "    major: int\n"
                    "    minor: int\n"
                    "    patch: int\n"
                    "    prerelease: tuple[str, ...] = ()\n"
                    "    build: tuple[str, ...] = ()\n\n"
                    "    @classmethod\n"
                    '    def parse(cls, raw: str) -> "SemVer":\n'
                    "        raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_ttl_cache",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `TTLCache` in `ttl_cache.py` as a bounded LRU cache with per-entry TTL "
                "expiration and injectable `clock_fn`. Support `get(key, default=None)`, `set(key, value, ttl_sec=None)`, "
                "`delete(key) -> bool`, `purge_expired() -> int`, and `__len__`. Add tests in `test_ttl_cache.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "ttl_cache.py": (
                    "import time\n"
                    "from typing import Any, Callable\n\n"
                    "class TTLCache:\n"
                    "    def __init__(\n"
                    "        self,\n"
                    "        maxsize: int,\n"
                    "        default_ttl: float,\n"
                    "        clock_fn: Callable[[], float] = time.monotonic,\n"
                    "    ) -> None:\n"
                    "        raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_md_table",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `parse_md_table(text: str) -> list[dict[str, str]]` in `md_table.py` "
                "that parses a Markdown pipe table with header + separator row (supporting alignment colons "
                "like `:---`, `:---:`, `---:` and escaped `\\|` pipes) and raises `ValueError` on mismatched column counts. "
                "Add tests in `test_md_table.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "md_table.py": (
                    "def parse_md_table(text: str) -> list[dict[str, str]]:\n"
                    '    """Parse a Markdown pipe table into a list of row dictionaries."""\n'
                    "    raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_cron_match",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `matches_cron(expr: str, dt: datetime) -> bool` in `cron_match.py` supporting "
                "5 fields (`minute hour dom month dow`), wildcards `*`, ranges `a-b`, steps `*/k` and `a-b/k`, "
                "and comma lists, mapping Sunday to `0` or `7` and raising `ValueError` on invalid expressions. "
                "Add tests in `test_cron_match.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "cron_match.py": (
                    "from datetime import datetime\n\n"
                    "def matches_cron(expr: str, dt: datetime) -> bool:\n"
                    '    """Return True if datetime `dt` matches 5-field cron expression `expr`."""\n'
                    "    raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_glob_match",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `glob_match(pattern: str, path: str) -> bool` in `glob_match.py` supporting "
                "`*` (within a single path segment), `?` (single non-slash char), and `**` (zero or more path segments), "
                "normalizing leading `./` and repeated slashes. Add tests in `test_glob_match.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "glob_match.py": (
                    "def glob_match(pattern: str, path: str) -> bool:\n"
                    '    """Match POSIX-style path against glob pattern supporting *, ?, **."""\n'
                    "    raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_dag_sort",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `CycleError(ValueError)` and deterministic `topo_sort(deps: dict[str, list[str]]) -> list[str]` "
                "in `dag_sort.py` using lexicographical tie-breaking for ready nodes (where `deps[node]` lists prerequisites "
                "that must appear before `node`), handling prerequisites omitted as top-level keys. "
                "Add tests in `test_dag_sort.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "dag_sort.py": (
                    "class CycleError(ValueError):\n"
                    "    pass\n\n"
                    "def topo_sort(deps: dict[str, list[str]]) -> list[str]:\n"
                    '    """Return deterministic topological order; raise CycleError on cycles."""\n'
                    "    raise NotImplementedError\n"
                ),
            },
        },
        {
            "task_id": "py_cli_stats",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Extend `cli_stats.py` to support `--format text|json|csv` (default `text`), "
                "computing lines, words, and UTF-8 bytes for stdin or a provided file path, "
                "and exiting non-zero on invalid format. Add tests in `test_cli_stats.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "cli_stats.py": (
                    "import argparse\n"
                    "import sys\n\n"
                    "def compute_stats(text: str) -> dict[str, int]:\n"
                    "    return {\n"
                    '        "lines": len(text.splitlines()),\n'
                    '        "words": len(text.split()),\n'
                    '        "bytes": len(text.encode("utf-8")),\n'
                    "    }\n\n"
                    "def main(argv: list[str] | None = None) -> int:\n"
                    "    parser = argparse.ArgumentParser()\n"
                    '    parser.add_argument("path", nargs="?")\n'
                    "    args = parser.parse_args(argv)\n"
                    "    text = open(args.path, encoding='utf-8').read() if args.path else sys.stdin.read()\n"
                    "    s = compute_stats(text)\n"
                    '    print(f"lines={s[\'lines\']} words={s[\'words\']} bytes={s[\'bytes\']}")\n'
                    "    return 0\n\n"
                    'if __name__ == "__main__":\n'
                    "    raise SystemExit(main())\n"
                ),
            },
        },
        {
            "task_id": "py_template_sub",
            "language": "python",
            "category": "py_single",
            "goal": (
                "Implement `render_template(tmpl: str, values: dict[str, str], strict: bool = False) -> str` "
                "in `template_sub.py` supporting `${var}`, `${var:-default}`, escaped `\\$` literal dollars, "
                "and raising `KeyError` when `strict=True` and a variable has no value or default. "
                "Add tests in `test_template_sub.py` and verify with `python3 -m unittest`."
            ),
            "files": {
                "template_sub.py": (
                    "def render_template(\n"
                    "    tmpl: str, values: dict[str, str], strict: bool = False\n"
                    ") -> str:\n"
                    '    """Substitute ${var} and ${var:-default} placeholders in `tmpl`."""\n'
                    "    raise NotImplementedError\n"
                ),
            },
        },
        # --- 8 multi-file Python refactor / prerequisite / wizard tasks ---
        {
            "task_id": "py_invoice_money",
            "language": "python",
            "category": "py_refactor",
            "goal": (
                "Refactor raw `price_cents: int` to a frozen `Money(cents: int, currency: str = 'USD')` "
                "dataclass across `models.py`, `billing.py`, `formatter.py`, and `test_billing.py`, "
                "raising a typed `CurrencyMismatchError` on cross-currency addition/totals and keeping "
                "`python3 -m unittest` passing."
            ),
            "files": {
                "models.py": (
                    "from dataclasses import dataclass\n\n"
                    "@dataclass(frozen=True)\n"
                    "class LineItem:\n"
                    "    name: str\n"
                    "    price_cents: int\n"
                    "    qty: int = 1\n"
                ),
                "billing.py": (
                    "from models import LineItem\n\n"
                    "def invoice_total_cents(items: list[LineItem]) -> int:\n"
                    "    return sum(item.price_cents * item.qty for item in items)\n"
                ),
                "formatter.py": (
                    "from models import LineItem\n"
                    "from billing import invoice_total_cents\n\n"
                    "def format_cents(cents: int) -> str:\n"
                    "    sign = '-' if cents < 0 else ''\n"
                    "    abs_c = abs(cents)\n"
                    "    return f'{sign}${abs_c // 100}.{abs_c % 100:02d}'\n\n"
                    "def render_invoice(items: list[LineItem]) -> str:\n"
                    "    lines = [f'{i.name} x{i.qty}: {format_cents(i.price_cents * i.qty)}' for i in items]\n"
                    "    lines.append(f'Total: {format_cents(invoice_total_cents(items))}')\n"
                    "    return '\\n'.join(lines)\n"
                ),
                "test_billing.py": (
                    "import unittest\n"
                    "from models import LineItem\n"
                    "from billing import invoice_total_cents\n"
                    "from formatter import render_invoice\n\n"
                    "class BillingTests(unittest.TestCase):\n"
                    "    def test_invoice(self):\n"
                    "        items = [LineItem('Widget', 1250, 2), LineItem('Cable', 500, 1)]\n"
                    "        self.assertEqual(invoice_total_cents(items), 3000)\n"
                    "        self.assertIn('Total: $30.00', render_invoice(items))\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "task_id": "py_log_analyzer",
            "language": "python",
            "category": "py_refactor",
            "goal": (
                "Add `--level` filtering (minimum severity INFO < WARN < ERROR) and `--json` summary "
                "output across `parser.py`, `stats.py`, `cli.py`, and `test_cli.py`, verifying with `python3 -m unittest`."
            ),
            "files": {
                "parser.py": (
                    "from dataclasses import dataclass\n\n"
                    "@dataclass(frozen=True)\n"
                    "class LogEntry:\n"
                    "    level: str\n"
                    "    message: str\n\n"
                    "def parse_lines(text: str) -> list[LogEntry]:\n"
                    "    out = []\n"
                    "    for line in text.splitlines():\n"
                    "        if not line.strip():\n"
                    "            continue\n"
                    "        lvl, _, msg = line.partition(':')\n"
                    "        out.append(LogEntry(lvl.strip().upper(), msg.strip()))\n"
                    "    return out\n"
                ),
                "stats.py": (
                    "from collections import Counter\n"
                    "from parser import LogEntry\n\n"
                    "def summarize(entries: list[LogEntry]) -> dict[str, int]:\n"
                    "    return dict(Counter(e.level for e in entries))\n"
                ),
                "cli.py": (
                    "import argparse\n"
                    "from parser import parse_lines\n"
                    "from stats import summarize\n\n"
                    "def run_cli(text: str, argv: list[str]) -> str:\n"
                    "    parser = argparse.ArgumentParser()\n"
                    "    parser.parse_args(argv)\n"
                    "    counts = summarize(parse_lines(text))\n"
                    "    return ' '.join(f'{k}={counts[k]}' for k in sorted(counts))\n"
                ),
                "test_cli.py": (
                    "import unittest\n"
                    "from cli import run_cli\n\n"
                    "class CliTests(unittest.TestCase):\n"
                    "    def test_basic(self):\n"
                    "        out = run_cli('INFO: boot\\nWARN: slow\\nERROR: fail\\n', [])\n"
                    "        self.assertEqual(out, 'ERROR=1 INFO=1 WARN=1')\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "task_id": "py_task_queue",
            "language": "python",
            "category": "py_refactor",
            "goal": (
                "Add numeric `priority` (lower value dequeues first, FIFO on ties) and exponential retry "
                "backoff (`base_delay * 2**(attempt-1)`) across `task.py`, `queue.py`, `worker.py`, and `test_queue.py`, "
                "keeping `python3 -m unittest` passing."
            ),
            "files": {
                "task.py": (
                    "from dataclasses import dataclass\n\n"
                    "@dataclass\n"
                    "class Task:\n"
                    "    name: str\n"
                    "    attempts: int = 0\n"
                    "    max_attempts: int = 3\n"
                ),
                "queue.py": (
                    "from collections import deque\n"
                    "from task import Task\n\n"
                    "class TaskQueue:\n"
                    "    def __init__(self) -> None:\n"
                    "        self._items: deque[Task] = deque()\n\n"
                    "    def push(self, task: Task) -> None:\n"
                    "        self._items.append(task)\n\n"
                    "    def pop(self) -> Task | None:\n"
                    "        return self._items.popleft() if self._items else None\n"
                ),
                "worker.py": (
                    "from queue import TaskQueue\n"
                    "from task import Task\n\n"
                    "def process_one(q: TaskQueue, handler) -> str:\n"
                    "    task = q.pop()\n"
                    "    if task is None:\n"
                    "        return 'idle'\n"
                    "    task.attempts += 1\n"
                    "    try:\n"
                    "        handler(task)\n"
                    "        return 'done'\n"
                    "    except Exception:\n"
                    "        if task.attempts < task.max_attempts:\n"
                    "            q.push(task)\n"
                    "            return 'retried'\n"
                    "        return 'failed'\n"
                ),
                "test_queue.py": (
                    "import unittest\n"
                    "from task import Task\n"
                    "from queue import TaskQueue\n"
                    "from worker import process_one\n\n"
                    "class QueueTests(unittest.TestCase):\n"
                    "    def test_fifo(self):\n"
                    "        q = TaskQueue()\n"
                    "        q.push(Task('a'))\n"
                    "        q.push(Task('b'))\n"
                    "        self.assertEqual(q.pop().name, 'a')\n"
                    "        self.assertEqual(process_one(q, lambda t: None), 'done')\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "task_id": "py_url_router",
            "language": "python",
            "category": "py_refactor",
            "goal": (
                "Add `:param` path parameter extraction and URL query string parsing across `request.py`, "
                "`router.py`, and `test_router.py` (preferring exact static routes over parameterized routes), "
                "and verify with `python3 -m unittest`."
            ),
            "files": {
                "request.py": (
                    "from dataclasses import dataclass, field\n\n"
                    "@dataclass(frozen=True)\n"
                    "class Request:\n"
                    "    method: str\n"
                    "    raw_path: str\n"
                    "    params: dict[str, str] = field(default_factory=dict)\n"
                    "    query: dict[str, str] = field(default_factory=dict)\n"
                ),
                "router.py": (
                    "from typing import Callable\n"
                    "from request import Request\n\n"
                    "class Router:\n"
                    "    def __init__(self) -> None:\n"
                    "        self._routes: dict[tuple[str, str], Callable[[Request], str]] = {}\n\n"
                    "    def add(self, method: str, pattern: str, handler: Callable[[Request], str]) -> None:\n"
                    "        self._routes[(method.upper(), pattern)] = handler\n\n"
                    "    def dispatch(self, method: str, raw_path: str) -> str:\n"
                    "        handler = self._routes.get((method.upper(), raw_path))\n"
                    "        if handler is None:\n"
                    "            raise KeyError(f'no route for {method} {raw_path}')\n"
                    "        return handler(Request(method.upper(), raw_path))\n"
                ),
                "test_router.py": (
                    "import unittest\n"
                    "from router import Router\n\n"
                    "class RouterTests(unittest.TestCase):\n"
                    "    def test_static_route(self):\n"
                    "        r = Router()\n"
                    "        r.add('GET', '/health', lambda req: 'ok')\n"
                    "        self.assertEqual(r.dispatch('GET', '/health'), 'ok')\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "task_id": "py_unit_convert",
            "language": "python",
            "category": "py_refactor",
            "goal": (
                "Add temperature (`C`, `F`, `K`) and speed (`m/s`, `km/h`, `mph`) conversions plus "
                "`precision: int = 4` rounding across `units.py`, `convert.py`, and `test_convert.py`, "
                "raising `ValueError` for incompatible categories, and verify with `python3 -m unittest`."
            ),
            "files": {
                "units.py": (
                    "LENGTH_TO_METERS = {\n"
                    "    'm': 1.0,\n"
                    "    'km': 1000.0,\n"
                    "    'cm': 0.01,\n"
                    "    'mi': 1609.344,\n"
                    "}\n"
                ),
                "convert.py": (
                    "from units import LENGTH_TO_METERS\n\n"
                    "def convert(value: float, src: str, dst: str) -> float:\n"
                    "    if src not in LENGTH_TO_METERS or dst not in LENGTH_TO_METERS:\n"
                    "        raise ValueError(f'unsupported conversion: {src} -> {dst}')\n"
                    "    return value * LENGTH_TO_METERS[src] / LENGTH_TO_METERS[dst]\n"
                ),
                "test_convert.py": (
                    "import unittest\n"
                    "from convert import convert\n\n"
                    "class ConvertTests(unittest.TestCase):\n"
                    "    def test_length(self):\n"
                    "        self.assertAlmostEqual(convert(2.0, 'km', 'm'), 2000.0)\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "task_id": "py_inventory_cleanup",
            "language": "python",
            "category": "py_refactor",
            "goal": (
                "Add stock `reserve(sku, qty)` and `release(sku, qty)` methods to `Inventory` "
                "(rejecting over-reservation with `ValueError`), update `report.py` to show `on_hand`, "
                "`reserved`, and `available`, remove unused `legacy_count`, and verify `python3 -m unittest`."
            ),
            "files": {
                "store.py": (
                    "class Inventory:\n"
                    "    def __init__(self) -> None:\n"
                    "        self._stock: dict[str, int] = {}\n\n"
                    "    def add(self, sku: str, qty: int) -> None:\n"
                    "        self._stock[sku] = self._stock.get(sku, 0) + qty\n\n"
                    "    def on_hand(self, sku: str) -> int:\n"
                    "        return self._stock.get(sku, 0)\n\n"
                    "    def legacy_count(self) -> int:\n"
                    "        return sum(self._stock.values())\n\n"
                    "    def skus(self) -> list[str]:\n"
                    "        return sorted(self._stock)\n"
                ),
                "report.py": (
                    "from store import Inventory\n\n"
                    "def render_inventory(inv: Inventory) -> str:\n"
                    "    return '\\n'.join(f'{sku}: on_hand={inv.on_hand(sku)}' for sku in inv.skus())\n"
                ),
                "test_store.py": (
                    "import unittest\n"
                    "from store import Inventory\n"
                    "from report import render_inventory\n\n"
                    "class StoreTests(unittest.TestCase):\n"
                    "    def test_add_and_report(self):\n"
                    "        inv = Inventory()\n"
                    "        inv.add('A1', 10)\n"
                    "        self.assertEqual(inv.on_hand('A1'), 10)\n"
                    "        self.assertIn('A1: on_hand=10', render_inventory(inv))\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "task_id": "py_wizard_consolidate",
            "language": "python",
            "category": "py_wizard",
            "goal": (
                "Consolidate formatting helpers from `old_fmt.py` into `fmt.py`, update all imports "
                "across `app.py` and `test_app.py`, delete the obsolete `old_fmt.py` file from the repository, "
                "and verify `python3 -m unittest` passes."
            ),
            "files": {
                "old_fmt.py": (
                    "def format_banner(title: str) -> str:\n"
                    "    return f'=== {title.upper()} ==='\n"
                ),
                "app.py": (
                    "from old_fmt import format_banner\n\n"
                    "def greet(name: str) -> str:\n"
                    "    return format_banner(f'hello {name}')\n"
                ),
                "test_app.py": (
                    "import unittest\n"
                    "from app import greet\n\n"
                    "class AppTests(unittest.TestCase):\n"
                    "    def test_greet(self):\n"
                    "        self.assertEqual(greet('world'), '=== HELLO WORLD ===')\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "task_id": "py_wizard_trim_cleanup",
            "language": "python",
            "category": "py_wizard",
            "goal": (
                "Strip trailing whitespace from all `.py` files under `pkg/`, remove the obsolete "
                "`pkg/legacy_stub.py` file from the repository, and verify `python3 -m unittest` passes."
            ),
            "files": {
                "pkg/__init__.py": "",
                "pkg/math_ops.py": "def double(x: int) -> int:   \n    return x * 2  \n",
                "pkg/legacy_stub.py": "# obsolete stub file\nVALUE = 1\n",
                "test_pkg.py": (
                    "import unittest\n"
                    "from pkg.math_ops import double\n\n"
                    "class PkgTests(unittest.TestCase):\n"
                    "    def test_double(self):\n"
                    "        self.assertEqual(double(6), 12)\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        # --- 2 multi-file Python debugging tasks ---
        {
            "task_id": "py_expr_eval_bugs",
            "language": "python",
            "category": "py_debug",
            "goal": (
                "Fix the bugs in `expr_eval.py` so operator precedence (`*`/`/` before `+`/`-`), "
                "unary minus (e.g. `-3 + 5`, `2 * -4`), and `ZeroDivisionError` on division by zero "
                "all work cleanly, and `python3 -m unittest` passes."
            ),
            "files": {
                "expr_eval.py": (
                    "def evaluate(expr: str) -> float:\n"
                    "    tokens = expr.replace('(', ' ( ').replace(')', ' ) ').split()\n"
                    "    pos = 0\n"
                    "    def parse() -> float:\n"
                    "        nonlocal pos\n"
                    "        val = float(tokens[pos]); pos += 1\n"
                    "        while pos < len(tokens) and tokens[pos] in '+-*/':\n"
                    "            op = tokens[pos]; pos += 1\n"
                    "            rhs = float(tokens[pos]); pos += 1\n"
                    "            if op == '+': val += rhs\n"
                    "            elif op == '-': val -= rhs\n"
                    "            elif op == '*': val *= rhs\n"
                    "            elif op == '/': val = 0.0 if rhs == 0 else val / rhs\n"
                    "        return val\n"
                    "    return parse()\n"
                ),
                "test_expr.py": (
                    "import unittest\n"
                    "from expr_eval import evaluate\n\n"
                    "class ExprTests(unittest.TestCase):\n"
                    "    def test_precedence(self):\n"
                    "        self.assertEqual(evaluate('2 + 3 * 4'), 14.0)\n"
                    "        self.assertEqual(evaluate('( 2 + 3 ) * 4'), 20.0)\n"
                    "    def test_unary_minus(self):\n"
                    "        self.assertEqual(evaluate('-3 + 5'), 2.0)\n"
                    "        self.assertEqual(evaluate('2 * -4'), -8.0)\n"
                    "    def test_div_zero(self):\n"
                    "        with self.assertRaises(ZeroDivisionError):\n"
                    "            evaluate('5 / 0')\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        {
            "task_id": "py_http_headers_bugs",
            "language": "python",
            "category": "py_debug",
            "goal": (
                "Fix the bugs in `http_headers.py` so header lookup is case-insensitive, duplicate headers "
                "join with `', '`, and lines without `':'` or with empty header names raise `ValueError`. "
                "Ensure `python3 -m unittest` passes."
            ),
            "files": {
                "http_headers.py": (
                    "def parse_headers(raw: str) -> dict[str, str]:\n"
                    "    headers: dict[str, str] = {}\n"
                    "    for line in raw.splitlines():\n"
                    "        if not line.strip():\n"
                    "            continue\n"
                    "        if ':' not in line:\n"
                    "            continue\n"
                    "        name, val = line.split(':', 1)\n"
                    "        headers[name.strip()] = val.strip()\n"
                    "    return headers\n\n"
                    "def get_header(headers: dict[str, str], name: str, default: str | None = None) -> str | None:\n"
                    "    return headers.get(name, default)\n"
                ),
                "test_http.py": (
                    "import unittest\n"
                    "from http_headers import parse_headers, get_header\n\n"
                    "class HttpHeaderTests(unittest.TestCase):\n"
                    "    def test_case_and_duplicates(self):\n"
                    "        h = parse_headers('Content-Type: text/plain\\nX-Tag: a\\nx-tag: b\\n')\n"
                    "        self.assertEqual(get_header(h, 'content-type'), 'text/plain')\n"
                    "        self.assertEqual(get_header(h, 'X-TAG'), 'a, b')\n"
                    "    def test_malformed(self):\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            parse_headers('BadLineNoColon')\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            parse_headers(': empty-name')\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
        },
        # --- 10 Rust mini-crate tasks ---
        {
            "task_id": "rs_kv_store",
            "language": "rust",
            "category": "rs_feature",
            "goal": (
                "Add `delete(&mut self, key: &str) -> Option<String>` and sorted "
                "`prefix_scan(&self, prefix: &str) -> Vec<(String, String)>` methods to `KvStore` "
                "in `src/lib.rs`, with passing unit tests under `cargo test`."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("kv_store"),
                "src/lib.rs": (
                    "use std::collections::BTreeMap;\n\n"
                    "#[derive(Default)]\n"
                    "pub struct KvStore {\n"
                    "    data: BTreeMap<String, String>,\n"
                    "}\n\n"
                    "impl KvStore {\n"
                    "    pub fn new() -> Self { Self::default() }\n"
                    "    pub fn set(&mut self, key: impl Into<String>, value: impl Into<String>) {\n"
                    "        self.data.insert(key.into(), value.into());\n"
                    "    }\n"
                    "    pub fn get(&self, key: &str) -> Option<&str> {\n"
                    "        self.data.get(key).map(String::as_str)\n"
                    "    }\n"
                    "}\n\n"
                    "#[cfg(test)]\n"
                    "mod tests {\n"
                    "    use super::*;\n"
                    "    #[test]\n"
                    "    fn set_and_get() {\n"
                    "        let mut kv = KvStore::new();\n"
                    '        kv.set("a", "1");\n'
                    '        assert_eq!(kv.get("a"), Some("1"));\n'
                    "    }\n"
                    "}\n"
                ),
            },
        },
        {
            "task_id": "rs_ring_buffer",
            "language": "rust",
            "category": "rs_feature",
            "goal": (
                "Implement `push_overwrite(&mut self, val: T)`, `drain(&mut self) -> Vec<T>`, "
                "`len(&self) -> usize`, and `is_full(&self) -> bool` on `RingBuffer<T>` in `src/lib.rs` "
                "(panicking if capacity == 0), with unit tests passing under `cargo test`."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("ring_buffer"),
                "src/lib.rs": (
                    "use std::collections::VecDeque;\n\n"
                    "pub struct RingBuffer<T> {\n"
                    "    cap: usize,\n"
                    "    buf: VecDeque<T>,\n"
                    "}\n\n"
                    "impl<T> RingBuffer<T> {\n"
                    "    pub fn new(cap: usize) -> Self {\n"
                    '        assert!(cap > 0, "capacity must be positive");\n'
                    "        Self { cap, buf: VecDeque::with_capacity(cap) }\n"
                    "    }\n"
                    "}\n"
                ),
            },
        },
        {
            "task_id": "rs_slugify",
            "language": "rust",
            "category": "rs_feature",
            "goal": (
                "Implement `slugify(input: &str, sep: char) -> String` in `src/lib.rs` (lowercasing ASCII "
                "alphanumerics, collapsing non-alphanumeric runs to single `sep`, trimming leading/trailing `sep`) "
                "and support optional `--sep <char>` in `src/main.rs`, with passing `cargo test`."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("slugify"),
                "src/lib.rs": (
                    "pub fn slugify(input: &str, sep: char) -> String {\n"
                    "    let _ = (input, sep);\n"
                    "    todo!()\n"
                    "}\n"
                ),
                "src/main.rs": (
                    "fn main() {\n"
                    "    let text = std::env::args().nth(1).unwrap_or_default();\n"
                    '    println!("{}", slugify::slugify(&text, \'-\'));\n'
                    "}\n"
                ),
            },
        },
        {
            "task_id": "rs_date_calc",
            "language": "rust",
            "category": "rs_feature",
            "goal": (
                "Implement `is_leap_year(year: i32) -> bool`, `add_days(date: Date, days: i32) -> Date`, "
                "and `days_between(a: Date, b: Date) -> i32` in `src/lib.rs` for the proleptic Gregorian calendar, "
                "with unit tests covering leap years and year boundaries passing under `cargo test`."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("date_calc"),
                "src/lib.rs": (
                    "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n"
                    "pub struct Date { pub year: i32, pub month: u32, pub day: u32 }\n\n"
                    "pub fn is_leap_year(year: i32) -> bool {\n"
                    "    let _ = year;\n"
                    "    todo!()\n"
                    "}\n\n"
                    "pub fn add_days(date: Date, days: i32) -> Date {\n"
                    "    let _ = (date, days);\n"
                    "    todo!()\n"
                    "}\n\n"
                    "pub fn days_between(a: Date, b: Date) -> i32 {\n"
                    "    let _ = (a, b);\n"
                    "    todo!()\n"
                    "}\n"
                ),
            },
        },
        {
            "task_id": "rs_env_loader",
            "language": "rust",
            "category": "rs_feature",
            "goal": (
                "Implement `parse_dotenv(input: &str) -> Result<Vec<(String, String)>, String>` in `src/lib.rs` "
                "handling blank lines, `#` comments, optional `export ` prefix, single/double quoted values, "
                "and rejecting lines without `=` or empty keys. Add unit tests and verify `cargo test`."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("env_loader"),
                "src/lib.rs": (
                    "pub fn parse_dotenv(input: &str) -> Result<Vec<(String, String)>, String> {\n"
                    "    let _ = input;\n"
                    "    todo!()\n"
                    "}\n"
                ),
            },
        },
        {
            "task_id": "rs_metrics_refactor",
            "language": "rust",
            "category": "rs_refactor",
            "goal": (
                "Add a `Histogram` metric type (recording `f64` samples, count, sum, min, max) alongside "
                "`Counter` across `src/counter.rs`, `src/registry.rs`, `src/report.rs`, and `tests/metrics_tests.rs`, "
                "keeping `cargo test` green."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("metrics_refactor"),
                "src/lib.rs": "pub mod counter;\npub mod registry;\npub mod report;\n",
                "src/counter.rs": (
                    "#[derive(Debug, Default, Clone, PartialEq, Eq)]\n"
                    "pub struct Counter { value: u64 }\n"
                    "impl Counter {\n"
                    "    pub fn inc(&mut self, n: u64) { self.value += n; }\n"
                    "    pub fn get(&self) -> u64 { self.value }\n"
                    "}\n"
                ),
                "src/registry.rs": (
                    "use std::collections::BTreeMap;\n"
                    "use crate::counter::Counter;\n\n"
                    "#[derive(Default)]\n"
                    "pub struct Registry {\n"
                    "    pub counters: BTreeMap<String, Counter>,\n"
                    "}\n"
                    "impl Registry {\n"
                    "    pub fn inc_counter(&mut self, name: &str, n: u64) {\n"
                    "        self.counters.entry(name.to_owned()).or_default().inc(n);\n"
                    "    }\n"
                    "}\n"
                ),
                "src/report.rs": (
                    "use crate::registry::Registry;\n\n"
                    "pub fn render(reg: &Registry) -> String {\n"
                    "    reg.counters\n"
                    "        .iter()\n"
                    '        .map(|(k, v)| format!("{k}={}", v.get()))\n'
                    "        .collect::<Vec<_>>()\n"
                    '        .join("\\n")\n'
                    "}\n"
                ),
                "tests/metrics_tests.rs": (
                    "use metrics_refactor::registry::Registry;\n"
                    "use metrics_refactor::report;\n\n"
                    "#[test]\n"
                    "fn renders_counter() {\n"
                    "    let mut r = Registry::default();\n"
                    '    r.inc_counter("reqs", 3);\n'
                    '    assert_eq!(report::render(&r), "reqs=3");\n'
                    "}\n"
                ),
            },
        },
        {
            "task_id": "rs_config_merge",
            "language": "rust",
            "category": "rs_refactor",
            "goal": (
                "Add a layered `merge_configs(base, overlay)` function and typed `ConfigError` enum "
                "across `src/error.rs`, `src/config.rs`, `src/lib.rs`, and `tests/config_tests.rs`, "
                "rejecting empty keys and type mismatches (scalar vs table), and verify `cargo test` passes."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("config_merge"),
                "src/lib.rs": "pub mod config;\n",
                "src/config.rs": (
                    "use std::collections::BTreeMap;\n\n"
                    "#[derive(Debug, Clone, PartialEq, Eq)]\n"
                    "pub enum Value {\n"
                    "    Text(String),\n"
                    "    Table(BTreeMap<String, Value>),\n"
                    "}\n"
                ),
                "tests/config_tests.rs": (
                    "use config_merge::config::Value;\n\n"
                    "#[test]\n"
                    "fn value_eq() {\n"
                    '    assert_eq!(Value::Text("a".into()), Value::Text("a".into()));\n'
                    "}\n"
                ),
            },
        },
        {
            "task_id": "rs_text_wrap",
            "language": "rust",
            "category": "rs_feature",
            "goal": (
                "Implement greedy `wrap_text(input: &str, width: usize) -> String` in `src/lib.rs` "
                "preserving blank lines, leading indentation, and `\"- \"` bullet continuation indentation "
                "(2 spaces), with unit tests passing under `cargo test`."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("text_wrap"),
                "src/lib.rs": (
                    "pub fn wrap_text(input: &str, width: usize) -> String {\n"
                    "    let _ = (input, width);\n"
                    "    todo!()\n"
                    "}\n"
                ),
            },
        },
        {
            "task_id": "rs_expr_calc_bugs",
            "language": "rust",
            "category": "rs_debug",
            "goal": (
                "Fix operator precedence (`*`/`/` before `+`/`-`), unary minus, and division-by-zero error "
                "handling in `src/lib.rs` so all unit tests pass under `cargo test`."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("expr_calc"),
                "src/lib.rs": (
                    "pub fn eval(input: &str) -> Result<f64, String> {\n"
                    "    let toks: Vec<&str> = input.split_whitespace().collect();\n"
                    "    if toks.is_empty() {\n"
                    '        return Err("empty".into());\n'
                    "    }\n"
                    '    let mut val: f64 = toks[0].parse().map_err(|_| "bad num".to_owned())?;\n'
                    "    let mut i = 1;\n"
                    "    while i + 1 < toks.len() {\n"
                    "        let op = toks[i];\n"
                    '        let rhs: f64 = toks[i + 1].parse().map_err(|_| "bad num".to_owned())?;\n'
                    "        match op {\n"
                    '            "+" => val += rhs,\n'
                    '            "-" => val -= rhs,\n'
                    '            "*" => val *= rhs,\n'
                    '            "/" => val /= rhs,\n'
                    '            _ => return Err(format!("bad op: {op}")),\n'
                    "        }\n"
                    "        i += 2;\n"
                    "    }\n"
                    "    Ok(val)\n"
                    "}\n\n"
                    "#[cfg(test)]\n"
                    "mod tests {\n"
                    "    use super::*;\n"
                    "    #[test]\n"
                    "    fn checks_precedence_unary_and_div_zero() {\n"
                    '        assert_eq!(eval("2 + 3 * 4").unwrap(), 14.0);\n'
                    '        assert_eq!(eval("-3 + 5").unwrap(), 2.0);\n'
                    '        assert_eq!(eval("2 * -4").unwrap(), -8.0);\n'
                    '        assert!(eval("5 / 0").is_err());\n'
                    "    }\n"
                    "}\n"
                ),
            },
        },
        {
            "task_id": "rs_wizard_consolidate",
            "language": "rust",
            "category": "rs_wizard",
            "goal": (
                "Move the helper functions from `src/legacy_util.rs` into `src/util.rs`, update all "
                "references in `src/lib.rs` and `tests/util_tests.rs`, delete the obsolete `src/legacy_util.rs` "
                "file from the repository, and verify `cargo test` passes."
            ),
            "files": {
                "Cargo.toml": rust_cargo_toml("wizard_consolidate"),
                "src/lib.rs": (
                    "pub mod legacy_util;\n\n"
                    "pub fn shout(name: &str) -> String {\n"
                    "    legacy_util::loud(name)\n"
                    "}\n"
                ),
                "src/legacy_util.rs": (
                    "pub fn loud(s: &str) -> String {\n"
                    '    format!("{}!", s.to_ascii_uppercase())\n'
                    "}\n"
                ),
                "tests/util_tests.rs": (
                    "use wizard_consolidate::shout;\n\n"
                    "#[test]\n"
                    "fn shouts() {\n"
                    '    assert_eq!(shout("droska"), "DROSKA!");\n'
                    "}\n"
                ),
            },
        },
    ]
    assert len(tasks) == 32, f"expected 32 tasks, got {len(tasks)}"
    return tasks


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    home = os.path.expanduser("~")
    prefix = f"{home}/.cargo/bin:{home}/.local/bin"
    env["PATH"] = f"{prefix}:{env['PATH']}" if env.get("PATH") else prefix
    env["ZE_AFFINITY_MASK"] = ""
    return env


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, path)


def count_files(directory: Path, suffix: str) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix == suffix)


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


def init_task_repo(task_dir: Path, task: dict) -> None:
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(task_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(task_dir), "config", "user.name", "Droska TraceGen"], check=True)
    subprocess.run(["git", "-C", str(task_dir), "config", "user.email", "traces@droska.local"], check=True)
    (task_dir / ".gitignore").write_text(TASK_GITIGNORE, encoding="utf-8")
    if task["task_id"] in PYTHON_SCOPED_TASKS:
        (task_dir / ".droska.yml").write_text(PYTHON_SCOPED_DROSKA_CONFIG, encoding="utf-8")
    for rel_path, content in task["files"].items():
        full = task_dir / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(task_dir), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(task_dir), "commit", "-q", "-m", "Initial task repo"], check=True)


def run_task(
    task: dict,
    run_dir: Path,
    droska_bin: str,
    pi_model: str,
    max_ticks: int,
    task_timeout: int,
    env: dict[str, str],
) -> dict:
    task_id = task["task_id"]
    entry_point = f"{task['language']}/{task['category']}"
    slug = task_id.replace("/", "_")
    task_dir = run_dir / "repos" / slug
    log_path = run_dir / "logs" / f"{slug}.droska.log"
    active_path = run_dir / "active" / f"{slug}.json"

    init_task_repo(task_dir, task)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    atomic_write_json(
        active_path,
        {
            "task_id": task_id,
            "entry_point": entry_point,
            "started_at_unix": time.time(),
            "pid": os.getpid(),
        },
    )
    rc = -1
    error: str | None = None
    try:
        with log_path.open("w", encoding="utf-8") as log_fh:
            goal_proc = subprocess.run(
                [droska_bin, "goal", "--root", str(task_dir), "--", task["goal"]],
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            if goal_proc.returncode != 0:
                rc = goal_proc.returncode
                error = f"droska goal exited with {rc}"
            else:
                try:
                    run_proc = subprocess.run(
                        [
                            droska_bin,
                            "run",
                            "--root",
                            str(task_dir),
                            "--until-done",
                            "--max-ticks",
                            str(max_ticks),
                            "--pi",
                            "--pi-model",
                            pi_model,
                        ],
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        text=True,
                        env=env,
                        timeout=task_timeout,
                    )
                    rc = run_proc.returncode
                    if rc != 0:
                        error = f"droska run exited with {rc}"
                except subprocess.TimeoutExpired:
                    rc = -1
                    error = f"droska run timed out after {task_timeout}s"

        duration_sec = round(time.monotonic() - started, 2)
        if error is not None:
            log_tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            error_lines = [line for line in log_tail if line.startswith("error:")]
            if error_lines:
                error = error_lines[-1][:400]

        tickets = count_files(task_dir / ".droska" / "tickets", ".md")
        transcripts = count_files(task_dir / ".droska" / "transcripts", ".json")
        status_proc = subprocess.run(
            ["git", "-C", str(task_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        clean_worktree = status_proc.stdout.strip() == ""
    finally:
        active_path.unlink(missing_ok=True)

    return {
        "task_id": task_id,
        "entry_point": entry_point,
        "language": task["language"],
        "category": task["category"],
        "droska_exit_code": rc,
        "passed": rc == 0,
        "duration_sec": duration_sec,
        "tickets": tickets,
        "transcripts": transcripts,
        "clean_worktree": clean_worktree,
        "grade_error": None,
        "droska_error": error,
    }


def normalize_message(msg: dict) -> dict:
    role = msg["role"]
    if role in ("system", "user"):
        return {"role": role, "content": msg.get("content") or ""}
    if role == "assistant":
        raw_tcs = msg.get("tool_calls") or []
        norm_tcs = []
        for idx, tc in enumerate(raw_tcs, start=1):
            norm_tcs.append({
                "id": tc.get("call_id") or f"call_{idx}",
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc.get("arguments", {}), ensure_ascii=False),
                },
            })
        content = msg.get("content") or ""
        if norm_tcs:
            content = TOOL_CALL_BLOCK_RE.sub("", content).strip()
        out: dict = {"role": "assistant", "content": content}
        reasoning = msg.get("reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            out["reasoning_content"] = reasoning
        if norm_tcs:
            out["tool_calls"] = norm_tcs
        return out
    if role == "tool":
        return {
            "role": "tool",
            "tool_call_id": msg.get("tool_call_id") or "",
            "content": msg.get("content") or "",
        }
    raise ValueError(f"unsupported transcript message role: {role!r}")


def export_dataset(
    tasks: list[dict],
    run_dir: Path,
    out_jsonl: Path,
    out_report: Path,
    statuses: list[dict],
) -> dict:
    task_meta = {t["task_id"]: t for t in tasks}
    rows: list[dict] = []
    by_role: Counter[str] = Counter()
    by_phase: Counter[str] = Counter()
    by_lang: Counter[str] = Counter()
    by_cat: Counter[str] = Counter()
    by_tool: Counter[str] = Counter()
    skipped_missing_tools = 0
    skipped_failed = 0
    skipped_no_tc = 0
    skipped_empty_tool_call_id = 0

    toggle = 0
    for task_id in sorted(task_meta):
        tr_dir = run_dir / "repos" / task_id / ".droska" / "transcripts"
        if not tr_dir.is_dir():
            continue
        meta = task_meta[task_id]
        for tr_file in sorted(tr_dir.glob("*.json")):
            tr = json.loads(tr_file.read_text(encoding="utf-8"))
            if tr.get("outcome") != "succeeded":
                skipped_failed += 1
                continue
            tools = tr.get("tools") or []
            if not tools:
                skipped_missing_tools += 1
                continue
            raw_msgs = tr.get("messages") or []
            if not any(m.get("role") == "assistant" and (m.get("tool_calls") or []) for m in raw_msgs):
                skipped_no_tc += 1
                continue

            norm_msgs = [normalize_message(m) for m in raw_msgs]
            has_tool_msg = any(m["role"] == "tool" for m in norm_msgs)
            if has_tool_msg and any(m["role"] == "tool" and not m["tool_call_id"] for m in norm_msgs):
                skipped_empty_tool_call_id += 1

            effort = "high" if (toggle % 2 == 0) else "xhigh"
            toggle += 1
            for m in norm_msgs:
                if m["role"] == "assistant":
                    for tc in m.get("tool_calls", []):
                        by_tool[tc["function"]["name"]] += 1

            role_name = str(tr.get("role", ""))
            phase_name = str(tr.get("phase", ""))
            by_role[role_name] += 1
            by_phase[phase_name] += 1
            by_lang[meta["language"]] += 1
            by_cat[meta["category"]] += 1

            rows.append({
                "id": f"{task_id}/{tr['id']}",
                "task_id": task_id,
                "language": meta["language"],
                "category": meta["category"],
                "role": role_name,
                "phase": phase_name,
                "mikado_goal_id": tr.get("mikado_goal_id"),
                "mikado_node_id": tr.get("mikado_node_id"),
                "ticket_id": tr.get("ticket_id"),
                "reasoning_effort": effort,
                "tools": tools,
                "messages": norm_msgs,
            })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = out_jsonl.with_suffix(out_jsonl.suffix + ".tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_jsonl, out_jsonl)

    tasks_ok = sum(1 for s in statuses if s["passed"])
    tasks_failed = [s for s in statuses if not s["passed"]]
    report = {
        "out_jsonl": str(out_jsonl),
        "total_records": len(rows),
        "tasks_selected": len(tasks),
        "tasks_succeeded": tasks_ok,
        "tasks_failed_count": len(tasks_failed),
        "tasks_failed": tasks_failed,
        "skipped_failed": skipped_failed,
        "skipped_missing_tools": skipped_missing_tools,
        "skipped_no_tool_calls": skipped_no_tc,
        "records_with_empty_tool_call_id": skipped_empty_tool_call_id,
        "by_role": dict(by_role.most_common()),
        "by_phase": dict(by_phase.most_common()),
        "by_language": dict(by_lang.most_common()),
        "by_category": dict(by_cat.most_common()),
        "by_tool": dict(by_tool.most_common()),
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    tmp_report = out_report.with_suffix(out_report.suffix + ".tmp")
    tmp_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp_report, out_report)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    p.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    p.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    p.add_argument("--out-report", type=Path, default=DEFAULT_OUT_REPORT)
    p.add_argument("--droska-bin", type=Path, default=DEFAULT_DROSKA_BIN)
    p.add_argument("--pi-model", default=DEFAULT_PI_MODEL)
    p.add_argument("--max-ticks", type=int, default=DEFAULT_MAX_TICKS)
    p.add_argument("--task-timeout", type=int, default=DEFAULT_TASK_TIMEOUT_SEC)
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--export-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    all_tasks = build_tasks()
    tasks = all_tasks[: args.limit] if args.limit is not None else all_tasks
    run_dir: Path = args.runs_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"
    records = load_existing_results(results_path)
    pending = [t for t in tasks if t["task_id"] not in records]

    if not args.export_only:
        atomic_write_json(
            run_dir / "manifest.json",
            {
                "run_name": args.run_name,
                "benchmark": "sft-traces",
                "target": f"model={args.pi_model}",
                "started_at_unix": time.time(),
                "max_ticks": args.max_ticks,
                "task_timeout_sec": args.task_timeout,
                "jobs": args.jobs,
                "tasks": [
                    {
                        "task_id": t["task_id"],
                        "entry_point": f"{t['language']}/{t['category']}",
                    }
                    for t in tasks
                ],
            },
        )
        env = build_env()
        print(
            f"Run '{args.run_name}': {len(tasks)} selected, "
            f"{len(tasks) - len(pending)} cached, {len(pending)} pending "
            f"(model={args.pi_model}, jobs={args.jobs}, run_dir={run_dir})",
            flush=True,
        )
        write_lock = threading.Lock()

        def handle_record(rec: dict) -> None:
            with write_lock:
                with results_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                records[rec["task_id"]] = rec
                tag = "OK" if rec["passed"] else "FAIL"
                err_suffix = f" | {rec['droska_error']}" if rec["droska_error"] else ""
                print(
                    f"[{tag}] {rec['task_id']} ({rec['entry_point']}) "
                    f"in {rec['duration_sec']:.1f}s | tickets={rec['tickets']} | tr={rec['transcripts']}{err_suffix}",
                    flush=True,
                )

        if pending:
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                futs = [
                    pool.submit(
                        run_task,
                        task,
                        run_dir,
                        str(args.droska_bin),
                        args.pi_model,
                        args.max_ticks,
                        args.task_timeout,
                        env,
                    )
                    for task in pending
                ]
                for fut in as_completed(futs):
                    handle_record(fut.result())

    statuses = [records[t["task_id"]] for t in tasks if t["task_id"] in records]
    report = export_dataset(tasks, run_dir, args.out_jsonl, args.out_report, statuses)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
