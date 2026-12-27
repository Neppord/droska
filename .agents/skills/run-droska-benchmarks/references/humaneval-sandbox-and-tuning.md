# HumanEval Sandbox, Tuning, and Troubleshooting

## 1. Offline Docker Sandbox Architecture

`scripts/eval_humaneval.py` has a single canonical execution path: both solving and grading run inside Docker with `--network=none`.

1. **Host backend listener** (created in a `0700` temp directory via `tempfile.mkdtemp(prefix="droska-he-")` to stay well under Linux's 108-byte `sun_path` limit):
   - `--model-dir` → `<bin_dir>/droska-infer serve --model-dir <PATH> --listen unix:<sock> --max-slots <jobs>`
   - `--api-base` → `<droska_bin> proxy --listen unix:<sock> --max-slots <jobs> --api-base <URL> --model <MODEL>`
   - default → `<droska_bin> proxy --listen unix:<sock> --max-slots <jobs> --pi --pi-model <MODEL>`
2. **Per-task solve container** (`droska-humaneval:latest`, built from [Dockerfile](../../../../docker/humaneval/Dockerfile) in an isolated context so `benchmarks/humaneval/runs/` is never sent to Docker):
   - Isolation: `--network=none`, `--read-only`, `--tmpfs /tmp:rw,nosuid,nodev,size=256m`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--init`, `--rm`.
   - Ownership: `--user <uid>:<gid>`, `-e HOME=/tmp`, `-e TMPDIR=/tmp`, `-e GIT_CONFIG_*` (`safe.directory=/workspace`) so host dashboard and cleanup own all repo files.
   - Limits: `--memory=1g`, `--cpus=2`, `--pids-limit=256`.
   - Exact mounts:
     - `<task_dir>` → `/workspace` (`rw`)
     - `<run_dir>/active/<slug>.stats.d` → `/run/droska-stats` (`rw`, `DROSKA_STATS_FILE=/run/droska-stats/stats.json`)
     - `<droska_bin>` → `/usr/local/bin/droska` (`ro`)
     - `<sock_path>` → `/run/droska-infer.sock`
   - Runs `droska goal --root /workspace -- "$1" && exec droska run --root /workspace --until-done --max-ticks "$2" --infer-addr unix:/run/droska-infer.sock`.
3. **Per-task grade container** (fresh container after solve finishes):
   - `--network=none`, `--read-only`, `--tmpfs /tmp:rw,nosuid,nodev,size=64m`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--memory=512m`, `--cpus=1`, `--pids-limit=128`, `10s` timeout.
   - Pipes `solution.py` + hidden HumanEval `test` + `check(<entry_point>)` to `python3 -`.
4. **Cleanup:** On timeout, Ctrl-C, or exit, `eval_humaneval.py` invokes `docker rm -f <container_name>` for all tracked solve/grade containers, terminates the host server/proxy, removes `active/<slug>.stats.d`, and deletes the temp socket directory.

A task counts as `PASS` only when **all three** hold: Docker grading succeeds, container `droska` exits `0`, and `git status --porcelain` in `repos/<slug>` is clean.

## 2. Slot, Thread, and Timeout Sizing

- **`RAYON_NUM_THREADS`:** Set to physical CPU core count (no SMT). On a dedicated dual-CCD Ryzen 9 7950X3D, `16` physical cores beat `24` and `32` SMT threads by 20–43%. On a shared host (e.g., alongside XPU training or desktop work), isolate strictly to CCD0 (96 MiB 3D V-Cache) using `taskset -c 0-7,16-23 env RAYON_NUM_THREADS=8 nice -n 19` — both `taskset` and `RAYON_NUM_THREADS=8` are required because `pool.rs` orders CCD0 physical cores `0..7` first and calls `sched_setaffinity` per worker, which would otherwise pin extra workers onto CCD1 (`8-15,24-31`).
- **`ZE_AFFINITY_MASK=""`:** Set for CPU-only local Qwen4 runs so Intel XPU runtimes are not initialized unnecessarily.
- **`--jobs` (slots) vs RAM:** Each active container is capped at `1g` (typically much smaller), and the shared `droska-infer serve` process holds one copy of the model weights plus KV/GDN/PLE state per slot. Higher slot counts (`--jobs 32–64`) strongly amortize MoE weight reads, raising active expert utilization from ~`67%` at `9` slots to `97%–99.7%` and delivering `2.3×–3.7×` aggregate decode throughput. Using `--stride 4 --jobs 41` fits all 41 proxy tasks in a single wave.
- **`--stride`:** Selects `tasks[start::stride][:limit]`, avoiding the ~2× optimistic difficulty bias of `--limit 32` (`HumanEval/0..31`) while covering `0..163` uniformly. Because `{0, 8, 16, ...} ⊂ {0, 4, 8, 12, ...} ⊂ {0..163}`, re-running the same `--run-name` supports zero-waste `8 → 4 → 1` escalation via `results.jsonl` resume.
- **`--task-timeout`:** Because `droska-infer serve` schedules 1 PP at a time and batches concurrent TG slots, wall time per task grows with `--jobs`. Practical settings: `2400s` for single-wave `--stride 4`/`8` proxies (enough for healthy solutions while cutting `<think>` loops early) and `7200s` for full `48–64`-slot runs (or scale linearly from `300s` at `--jobs 1`).
- **`--max-ticks`:** Default `25` is plenty for HumanEval single-function problems; raise only when testing longer multi-step goals.

## 3. Run Directory Layout

Under `benchmarks/humaneval/runs/<run_name>/`:

| Path | Purpose |
|---|---|
| `manifest.json` | Run metadata (`sandbox`, `target`, `jobs`, `stride`, `max_ticks`, `task_timeout_sec`, task list). |
| `results.jsonl` | One JSON line per completed task (`passed`, `duration_sec`, `tickets`, `transcripts`, `clean_worktree`, `grade_error`, `droska_error`). Used for resume. |
| `active/<slug>.json` | Live marker for running task (PID + start time). |
| `active/<slug>.stats.d/stats.json` | Live atomic `pp`/`tg`/`queue`/`pld` stats mounted read-write into that task's container only. |
| `logs/<slug>.droska.log` | Combined stdout/stderr from the solve container (`/workspace` paths). |
| `repos/<slug>/` | Task git repo (`solution.py`, `.droska.yml`, `.droska/mikado/`, `.droska/tickets/`, `.droska/transcripts/`). |
| `infer_server.log` | Stderr from host `droska-infer serve` or `droska proxy`. |

## 4. Troubleshooting

- **`GLIBC_2.xx not found` inside container:** Host `droska` was compiled against a newer glibc than `python:3.12-slim` (Debian 13 / `GLIBC 2.41`). Rebuild `droska` against an older glibc / musl target or bump the base image in `docker/humaneval/Dockerfile`.
- **`Expected droska-infer binary next to ...`:** Pass `--droska-bin` pointing at a directory built with both `--bin droska` and `--bin droska-infer`.
- **Docker permission errors:** Verify your user belongs to the `docker` group or rootless Docker is configured (`docker info`).
- **Stuck container after abrupt kill (`SIGKILL`):** Run `docker ps -a --filter name=droska-he` and remove leftovers with `docker rm -f`.
- **Dashboard shows stale run:** Ensure `droska serve --no-loop` was launched from inside the `droska` repo so it discovers `<repo>/benchmarks/`.
