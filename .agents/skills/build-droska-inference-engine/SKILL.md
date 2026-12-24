---
name: build-droska-inference-engine
description: >-
  Guides contributors through designing, implementing, verifying, and profiling a
  hardware-specialized CPU, GPU, or hybrid inference engine for droska (supporting
  compressed Qwen4-MoE checkpoints and the droska-infer serve NDJSON protocol).
  Use when a user asks to build, port, add a hardware backend for, or optimize an
  inference engine targeting their CPU, GPU, or accelerator.
---

# Build a Droska Inference Engine

Use this skill to build a hardware-specialized inference engine for `droska` that targets the contributor's host CPU, GPU, or hybrid setup while staying bit- and protocol-compatible with `droska` agents and eval dashboards.

## Workflow

### 1. Probe Host Hardware and Measure Roofline
Before writing kernels, capture exact machine limits so every optimization targets a measured bottleneck:
- **CPU:** architecture, ISA extensions (`avx512f/bw/vnni/f16c`, `avx2`, ARM `dotprod`/`i8mm`/`sve`), physical cores vs SMT/E-cores, L1d/L2/L3 sizes, CCD/NUMA layout.
- **Memory:** DRAM or unified-memory (UMA) capacity and measured sustained read bandwidth (GB/s) at the target thread count.
- **GPU / Accelerator:** backend API (CUDA, ROCm/HIP, Metal, Intel XPU/SYCL, Vulkan), VRAM/SLM/L2 sizes, compute throughput, PCIe bandwidth, and whether the packed checkpoint fits in VRAM (`optC` ~4.1 GiB, `W8` ~10.3 GiB).

### 2. Choose the Integration Track
Pick one of two clean integration paths:
- **Track A — In-tree Rust backend (`crates/droska-infer`):** feature-gate any platform or SDK dependency in [Cargo.toml](../../../crates/droska-infer/Cargo.toml) (following `vulkan = ["dep:ash"]`). Reuses `Qwen4Tokenizer`, XML tool parsing, Qwen4 sampling, 4-gram Prompt Lookup Decoding (PLD), and the strict 1-PP-at-a-time scheduler in [serve.rs](../../../crates/droska-infer/src/serve.rs). Best for new CPU ISAs (AVX2, NEON/SVE, AMX) or Rust-wrapped GPU backends (CUDA, Metal, Vulkan, ROCm, SYCL).
- **Track B — Standalone external server (`droska run --infer-addr HOST:PORT|unix:PATH`):** implement the newline-delimited JSON TCP or Unix-socket server in any language (C/C++, CUDA, Metal/MLX, Zig, Python) without modifying Rust crates. Wire directly into `droska` and `scripts/eval_humaneval.py`.

### 3. Implement Model Architecture and Weight Formats
Read [architecture-and-formats.md](./references/architecture-and-formats.md) for the exact non-standard Qwen4-MoE architecture (dropped tail attention, 4-stream hyper-connections, GDN + QSA dims, variable per-layer expert counts, disk-backed PLE n-gram table, asymmetric vocab) and all 4 weight formats (`Bf16`, `W8G64`/`W8R16`, `FwhtW4G64`, `FwhtRegD4G32`).

### 4. Satisfy the Wire Protocol and Scheduling Contract
Read [wire-protocol.md](./references/wire-protocol.md) for:
- CLI flags (`--model-dir`, `--listen`, `--max-slots`) and the `READY listen=<HOST:PORT> max_slots=<N>` stdout handshake.
- Exact `ClientRequest` / `ServerEvent` / `TurnStats` / `ParsedAssistantResponse` JSON schemas.
- Official Qwen4 sampling defaults, 4-gram PLD rules, and the strict 1-PP-at-a-time scheduler with exact active `pp_ms`, active `tg_ms`, and `queue_ms` accounting.

### 5. Follow the Hardware Optimization Playbook
Read [hardware-playbooks.md](./references/hardware-playbooks.md) for MoE amortization math, slot sizing vs timeout scaling, and backend-specific kernel/memory/threading recipes (x86-64 AVX-512/AVX2, ARM64/Apple Silicon Metal, NVIDIA CUDA, AMD ROCm, Intel XPU/SYCL, Vulkan, and hybrid CPU+GPU split).

### 6. Verify, Benchmark, and Iterate
Read [verification-and-benchmarking.md](./references/verification-and-benchmarking.md) and pass every gate in order:
1. Per-kernel unit tests vs scalar reference (`< 1e-4`, or `< 1e-5` for FP32 state updates).
2. `cargo test -p droska-infer --test synthetic_qwen4` (or equivalent protocol/state tests for Track B).
3. Reference logit parity via `bench_qwen4` (`dump_ref` / `check_ref`).
4. Roofline benchmarks (`all` + `bench32` + profiler capture) — keep only changes that measurably beat the previous checkpoint.
5. End-to-end smoke test via `scripts/eval_humaneval.py --limit 3`.

## Contribution Checklist
- Keep default workspace builds dependency-free and green on hosts without your hardware:
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace`
  - `cargo check -p droska-web`
- Do not add unrequested CLI flags or break existing `Bf16`, `W8G64`, `FwhtW4G64`, `FwhtRegD4G32`, or scalar fallback paths.
- Keep `prompt_lookup_draft = 4` and official Qwen4 sampling defaults unless explicitly experimenting.
- Document measured host specs, roofline bandwidth, before/after benchmark numbers (`pp1`, `tg1`, `pp4`, `tg4`, `pld`, and multi-slot), parity metrics, and any required feature flags in the PR description.
