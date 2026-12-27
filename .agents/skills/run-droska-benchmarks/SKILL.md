---
name: run-droska-benchmarks
description: >-
  Guides contributors and agents through running, monitoring, resuming, and
  diagnosing droska benchmarks — primarily OpenAI HumanEval inside offline
  Docker (--network=none) containers across local Qwen4, pi CLI, and OpenAI
  backends, plus multi-language trace generation and inference kernel
  benchmarks. Use when a user asks to run HumanEval, evaluate a model in
  droska, monitor eval progress, retry timed-out tasks, or benchmark inference
  throughput.
---

# Run Droska Benchmarks

All HumanEval solving (`droska goal` + `droska run`) and grading run inside hardened, offline Docker containers (`--network=none`) via [eval_humaneval.py](../../../scripts/eval_humaneval.py). The LLM backend always stays on the host and is exposed into containers solely through a bind-mounted Unix domain socket.

## 1. Prerequisites

- Build release binaries once (keep `droska-infer` next to `droska` for local Qwen4 runs):
  ```bash
  cargo build --release --bin droska --bin droska-infer
  ```
  For fast iteration on non-inference binaries, you can build `droska` with `--profile release-fast` while keeping `--release` for `droska-infer` (`droska` resolves `../release/droska-infer` automatically; `eval_humaneval.py --model-dir` still expects `droska-infer` beside `--droska-bin`).
- Ensure `docker` works without `sudo`. On first run, `eval_humaneval.py`:
  - Downloads `benchmarks/humaneval/HumanEval.jsonl.gz` if absent.
  - Builds `droska-humaneval:latest` from [docker/humaneval/Dockerfile](../../../docker/humaneval/Dockerfile) (`python:3.12-slim` + `git`).

## 2. Run HumanEval (Offline Docker)

Always run a small smoke slice (`--limit 3`) before launching all 164 tasks.

### Local Qwen4 (`--model-dir`)
```bash
PYTHONDONTWRITEBYTECODE=1 ZE_AFFINITY_MASK="" RAYON_NUM_THREADS=16 \
  python3 scripts/eval_humaneval.py \
  --run-name qwen4-smoke \
  --model-dir /path/to/packed_model \
  --droska-bin "$PWD/target/release/droska" \
  --jobs 4 \
  --max-ticks 25 \
  --task-timeout 1200 \
  --limit 3
```
Hosts `droska-infer serve --listen unix:<sock> --max-slots <jobs>` so all task containers share one resident model in host RAM. For full 164-task runs, remove `--limit` and scale `--task-timeout` linearly with `--jobs` (see [humaneval-sandbox-and-tuning.md](./references/humaneval-sandbox-and-tuning.md)).

### Progressive Proxy (`--stride 8 → 4 → 1`)

Do **not** use `--limit 32` (`HumanEval/0..31`) as a quality proxy: HumanEval is roughly ordered easiest-to-hardest, so the first 32 tasks can overestimate full 164-task pass@1 by ~2×. Use `--stride` (`tasks[start::stride][:limit]`) with the **same `--run-name`** so prior completed tasks in `results.jsonl` are reused automatically:

```bash
# 1. Quick proxy (21 tasks: 0, 8, 16, ..., 160)
... python3 scripts/eval_humaneval.py --run-name my-run --model-dir /path/to/model --stride 8 --jobs 21 --task-timeout 2400

# 2. Standard single-wave proxy (41 tasks, strict superset of stride=8, ~same wall time due to MoE batching)
... python3 scripts/eval_humaneval.py --run-name my-run --model-dir /path/to/model --stride 4 --jobs 41 --task-timeout 2400

# 3. Full confirmation (123 new -> 164 total)
... python3 scripts/eval_humaneval.py --run-name my-run --model-dir /path/to/model --stride 1 --jobs 48 --task-timeout 7200
```

### Shared-Machine Single-CCD 3D V-Cache Isolation (7950X3D)

When running local Qwen4 evals alongside XPU training or desktop work, pin the run to CCD0 (96 MiB 3D V-Cache):

```bash
taskset -c 0-7,16-23 env PYTHONDONTWRITEBYTECODE=1 ZE_AFFINITY_MASK="" RAYON_NUM_THREADS=8 nice -n 19 \
  python3 scripts/eval_humaneval.py \
  --run-name my-run \
  --model-dir /path/to/packed_model \
  --droska-bin "$PWD/target/release/droska" \
  --stride 4 --jobs 41 --max-ticks 25 --task-timeout 2400
```

Both `taskset -c 0-7,16-23` and `RAYON_NUM_THREADS=8` are required so `droska-infer`'s `pool.rs` does not pin workers onto CCD1 (`8-15,24-31`), leaving CCD1 free for XPU training and desktop work.

### `pi` CLI backend (default)
```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/eval_humaneval.py \
  --run-name helium-smoke \
  --model google-ai-ultra/gemini-helium \
  --droska-bin "$PWD/target/release/droska" \
  --jobs 4 \
  --limit 3
```
Runs `droska proxy --listen unix:<sock> --pi --pi-model <model>` on the host; internet access and `pi` auth remain strictly outside the containers.

### OpenAI-compatible endpoint (`--api-base`)
```bash
OPENAI_API_KEY="sk-..." PYTHONDONTWRITEBYTECODE=1 \
  python3 scripts/eval_humaneval.py \
  --run-name openai-smoke \
  --api-base https://api.example.com/v1 \
  --model my-model \
  --droska-bin "$PWD/target/release/droska" \
  --jobs 4 \
  --limit 3
```
You may also pass `--api-key`; prefer `OPENAI_API_KEY` so the key stays out of process arguments. The host proxy keeps the key out of containers and preserves `tool_call_id`s over `continue_tool_results`.

## 3. Monitor Live Progress

Start the web dashboard against the repository root:
```bash
./target/release/droska serve --no-loop
```
Open `http://127.0.0.1:3000` and switch to the **Eval** tab to view per-challenge progress bars, ETAs, live `pp`/`tg`/`queue`/`pld` stats (from `active/<slug>.stats.d/stats.json`), trailing logs, and the interactive Mikado/ticket graph.

## 4. Resume, Retry, and Diagnose

- **Resume:** Re-run the exact same `--run-name`; completed task IDs in `benchmarks/humaneval/runs/<run_name>/results.jsonl` are skipped automatically. Progressive escalation (`--stride 8` → `--stride 4` → `--stride 1`) works seamlessly via resume on the same `--run-name`.
- **Retry failed/timed-out tasks:** Filter those lines out of `results.jsonl` (keep the lines you want cached), then re-run with the same `--run-name`.
- **Inspect a task failure:**
  - Agent & tool log: `benchmarks/humaneval/runs/<run_name>/logs/<slug>.droska.log` (container paths appear as `/workspace/...`).
  - Host server/proxy log: `benchmarks/humaneval/runs/<run_name>/infer_server.log`.
  - Tickets and Mikado graph: `benchmarks/humaneval/runs/<run_name>/repos/<slug>/.droska/tickets/` or `target/release/droska log --root benchmarks/humaneval/runs/<run_name>/repos/<slug> --graph`.

## 5. Other Benchmarks

- **Multi-language Python + Rust SFT/eval suite:** Run [generate_droska_training_data.py](../../../scripts/generate_droska_training_data.py) (`--run-name`, `--droska-bin`, `--pi-model`, `--jobs`, `--max-ticks`, `--task-timeout`, `--limit`, `--out-jsonl`, `--out-report`). Note: this script runs tasks directly on the host rather than inside the offline HumanEval Docker sandbox.
- **Inference kernel, prefill/decode, and parity benchmarks:** Follow [build-droska-inference-engine](../build-droska-inference-engine/SKILL.md) for `bench_qwen4` (`dump_ref`, `check_ref`, `all`, `bench32`) and hardware profiling.
