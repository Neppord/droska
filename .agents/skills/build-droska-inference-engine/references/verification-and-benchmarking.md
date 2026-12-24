# Verification, Parity, and Benchmarking

Never merge or benchmark a kernel optimization without clearing all 5 verification tiers below.

## Tier 1 — Kernel Unit Tests (Scalar Reference)
Add a focused unit test for every new SIMD or GPU kernel comparing directly against a naive scalar reference across odd tail sizes and edge cases (zeros, negative scales, multi-token lengths):
- Quantized matvec/matmat & FWHT: `max_abs_diff < 1e-4` (see [quant.rs](../../../../crates/droska-infer/src/quant.rs) tests and [ops.rs](../../../../crates/droska-infer/src/ops.rs) `qsa_block_8q_kernels_match_scalar`).
- FP32 recurrent state (GDN): `max_abs_diff < 1e-5` on both `out_head` and final `s_mat` for `len = 1`, small odd `len`, and multi-chunk `len` (see `gdn_recurrence_128_avx512_and_tiled_match_scalar` in [model.rs](../../../../crates/droska-infer/src/model.rs)).
- Verify exact mathematical identity `max |W_q @ x - W_q_rot @ FWHT(x)| < 1e-4` for rotated formats.

## Tier 2 — Synthetic End-to-End & Protocol Tests
For Track A (`crates/droska-infer`):
```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check -p droska-web
```
Key integration tests in [synthetic_qwen4.rs](../../../../crates/droska-infer/tests/synthetic_qwen4.rs):
- `compressed_fwht_dropped_attn_variable_experts_asymmetric_vocab_matches_dequantized_bf16`
- `synthetic_qwen4_prefill_tail_skip_matches_single_token`
- `synthetic_qwen4_multi_slot_matches_single_slot`
- `synthetic_qwen4_serve_four_concurrent_clients`
- `synthetic_qwen4_serve_pp_priority_and_queue_accounting`

For Track B (external server), verify the server passes `ping`, `start_turn`, `continue_tool_results`, `continue_user`, malformed/loop `turn_error` recovery, abrupt TCP EOF slot release, and concurrent PP-first queue accounting.

## Tier 3 — Real-Model Logit Parity Gate
Use [bench_qwen4.rs](../../../../crates/droska-infer/examples/bench_qwen4.rs) to compare logits against an unoptimized FP32-activation reference (`dump_ref` once, `check_ref` after every wave):

```bash
cargo build --release -p droska-infer --example bench_qwen4

# One-time reference capture from the known-good baseline binary:
./target/release/examples/bench_qwen4 /path/to/model dump_ref /tmp/ref_logits.bin

# Gate after every optimization wave:
./target/release/examples/bench_qwen4 /path/to/model check_ref /tmp/ref_logits.bin
```

Pass thresholds:
- **Exact FP32-act / BF16 kernels:** `mean_kl <= 0.001`, `top1_agree == 9/9`, `greedy_match == 8/8`.
- **Quantized-activation kernels (`W8R16` vs `W8G64` FP32-act ref):** `mean_kl <= 0.015`, `max_kl <= 0.040`, `top1_agree == 9/9`, `greedy_match == 8/8`. *(1-ULP rounding changes can shift an `i8` boundary slightly; always confirm the isolated kernel matches scalar to `< 1e-5`.)*
- **For `optC` / `optA` model parity vs PyTorch:** verify `Top1_mint` and `KL_mint` match the checkpoint's published eval report (e.g., `optC` ~`91.1%` / KL `0.125` on `s12` ref).

## Tier 4 — Roofline Benchmarking and Profiling
Run the reproducible suite at the candidate thread/stream/tile configuration (stop competing eval jobs during baseline sweeps):

```bash
./target/release/examples/bench_qwen4 /path/to/model all
./target/release/examples/bench_qwen4 /path/to/model bench32
```

Metrics covered:
- `1-slot PP` (512 tok), `1-slot TG` (32 tok)
- `4-slot PP` (`4x256`), `4-slot TG` (`B=4`), `4-slot PLD` (`B=12`)
- `32-slot PP` (`32x1024`), `32-slot TG` (`B=32`), `32-slot PLD` (`B=96`)

Reference Ryzen 9 7950X3D baseline (`b5d73e1`, `16` physical cores, `45.3 GB/s` DRAM roofline, `packed_s17_drop8_v64k_w8`):
- `1-slot PP`: `419.76 tok/s` | `1-slot TG`: `12.39 tok/s`
- `4-slot PP`: `393.92–407.55 tok/s` | `4-slot TG`: `27.66–27.99 tok/s` | `4-slot PLD`: `66.42 tok/s` (`46.0 GB/s` eff)
- `32-slot PP`: `408.50–411.58 tok/s` | `32-slot TG`: `94.56–95.32 tok/s` | `32-slot PLD`: `222.36 tok/s` (`6.95/slot`)

Profiler commands:
- **Linux CPU:**
  ```bash
  perf stat -e cycles:u,instructions:u,ls_any_fills_from_sys.dram_io_all:u ./target/release/examples/bench_qwen4 /path/to/model pp4
  perf record -F 499 -o /tmp/perf.data ./target/release/examples/bench_qwen4 /path/to/model bench32
  perf report --stdio --sort=symbol --no-children --percent-limit 0.5 -i /tmp/perf.data
  ```
  *(On live `droska-infer serve`, attach with `perf stat -p <PID> ... --timeout 10000` and `timeout -s INT 10 perf record -F 499 -p <PID> ...`.)*
- **NVIDIA CUDA:** `nsys profile` (launch gaps/overlap) + `ncu --set full` (DRAM GB/s, occupancy, SM efficiency).
- **Apple Silicon:** Xcode Instruments (`Metal System Trace` + `Time Profiler`).
- **AMD ROCm:** `rocprof --stats --hsa-trace`.

**Keep-or-revert discipline:** benchmark every wave one hypothesis at a time. Revert experiments that regress or sit inside run-to-run noise (`< ~2%`). Re-sweep thread/tile counts after major microkernel changes (changing register pressure can flip optimal SMT/tile settings).

## Tier 5 — End-to-End HumanEval Smoke Test
Build release binaries (`cargo build --release --bin droska --bin droska-infer --bin droska-server`) and run a 3-task smoke test:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/eval_humaneval.py \
  --run-name engine-smoke \
  --model-dir /path/to/model \
  --droska-bin ./target/release/droska \
  --jobs 4 \
  --limit 3 \
  --task-timeout 1200
```

Confirm clean tool-call XML parsing, zero `turn_error` loops from cache desync, accurate `[qwen4] pp=... | tg=... | q=...ms | pld=...` log lines, and live progress updates in the Eval dashboard (`droska-server --no-loop`).
