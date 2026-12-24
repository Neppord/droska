# Hardware Playbooks and Roofline Math

## 1. MoE Amortization and Slot Sizing

For Qwen4-35B-A3B `W8G64` (`drop8`, `~9.94 GB` quantized weights: `~1.70 GB` dense + `~8.24 GB` routed experts, `E = 64` avg, `k = 8`):

- Expected unique experts touched per step at total batch tokens `B`:
  $$E_{\text{uniq}}(B) = E \cdot \left(1 - \left(1 - \frac{k}{E}\right)^B\right)$$
- Weight bytes per step: `1.70 GB + 8.24 GB * (E_uniq(B) / E)`.
- Per-slot state traffic per step (at `~4K` context): `~96 MiB` GDN FP32 state (read + write) + `~67 MiB` QSA `f16` KV/indexer cache = `~163 MiB/slot/step`.
- **Step time:** `max(bytes_per_step / BW_mem, B / compute_tok_per_s)`.
- **Why multi-slot wins on HumanEval:** agents spend ~95% of turn time in TG (`~630 tok/turn`) and only ~5% in PP (`~866 tok/turn`), with `mean_accept ~ 2–3` tokens/slot/step. Going from `4` to `32` slots pushes live batch size toward the DRAM/compute knee (`B ~ 60–96`) and increases aggregate throughput ~3.6–4x on CPU.
- **Scale task timeout with slots:** when per-slot latency rises slightly with `N`, multiply `--task-timeout` by `N` (e.g., `300s * 32 = 9600s` in `scripts/eval_humaneval.py`) so healthy tasks do not time out.
- **Check RAM/VRAM budget:** `weights + N * (48 MiB GDN + 16 KiB/tok QSA)` plus a single shared scratch buffer (`max_batch_tokens`, e.g., `256` on CPU). On 187 GiB host RAM, 32 slots at ~4–8K ctx use ~15–17 GiB RSS total.

## 2. Backend-Specific Playbooks

### x86-64 CPU (AVX-512 VNNI / AVX2)
Lessons directly proven on Ryzen 9 7950X3D (`45.3 GB/s` DRAM roofline):
- **Threads & pinning ([pool.rs](../../../../crates/droska-infer/src/pool.rs)):** Use **physical cores only** (exclude SMT siblings) and interleave round-robin across CCDs/L3 clusters. On Zen 4 with register-heavy AVX-512 kernels, `32t` SMT regressed `-20%` to `-43%` vs `16t` physical cores due to L1d halving and spinning siblings stalling barriers.
- **Custom spin-then-park pool:** Avoid per-op OS wakeups (`SPIN_TIMEOUT = 2ms`, cache-line-aligned `epoch`/`done_cnt`, `SeqCst` sleeping count to prevent lost wakeups, `dispatch_mu` for safe concurrent callers).
- **W8R16 VNNI layout ([quant.rs](../../../../crates/droska-infer/src/quant.rs)):** Repack `W8G64` at load into 16-row interleaved unsigned bytes (`w ^ 0x80`) + `f32` scales inside anonymous `MADV_HUGEPAGE` mmap, then call `advise_dont_need()` on the source file mmap. Subtract activation `sum128 = 128 * sum(q_x)` per 16-element sub-block once per panel.
- **Microkernel geometry:** For AVX-512 VNNI (32 ZMM regs), L1d-tiled `2 row-groups x P=4` (`32` rows x `4` tokens, `G_TILE=8, MAX_B=128`) beat `1 group x P=8` by sharing every activation load/broadcast across two row-groups with zero register spills (~27 ZMMs live). Use `MaybeUninit` stack accumulators to eliminate `memset`/`memcpy`.
- **AVX2-only fallback (no AVX-512):** Replace `_mm512_dpbusd_epi32` with `_mm256_maddubs_epi16` + `_mm256_madd_epi16` (or `_mm256_dpbusd_avx_epi32` on AVX-VNNI), shrink tile to `1 row-group (8 rows) x P=2..4` to stay inside 16 YMM registers.
- **MoE scheduling:** Sort expert row-range tasks **LPT (descending by `n_tok * n_rows`)** before dynamic dispatch to eliminate straggler tail spin.
- **Non-GEMM traps at high slot counts:**
  - **QSA `hd=256`:** Naive per-KV-token `axpy` RMW over 8 query heads suffered 4 KiB aliasing and hit `12.74%` of live 32-slot cycles. Fix: process 16 KV rows per block into a conflict-free `[8][16][32]` f32 tile, skip exact-zero softmax weights (`to_bits() != 0`), and keep 16 ZMM accumulators in registers across the block (cut live QSA from `16.46%` -> `6.55%`).
  - **GDN `128x128`:** Keep Pass 1 read-only over `s_mat` (apply `decay` once after reduction) and for `len >= 2` tile columns into a contiguous `128x32` (`16 KiB`) L1d stack buffer across all `len` tokens before scattering back once.
  - **GDN `conv1d`:** Loop `lt` outer and a contiguous 64-channel stack buffer inner to avoid 32 KiB power-of-2 L1d stride conflicts.

### ARM64 and Apple Silicon (CPU + Metal)
- **CPU (NEON / SVE):** Use `sdot` (`vdotq_s32`) / `smmla` (`i8mm`) for `W8R16`-style 4- or 8-row tiles; keep weights unsigned/signed to match instruction operand signs. Size threads to **performance cores only** (exclude E-cores — barrier-synchronized matmuls pace to the slowest thread).
- **Apple Metal (UMA):** Zero host/device copies; keep the packed `model.safetensors` (`optC` ~4.1G or `W8` ~10.3G) directly in unified memory buffers (`MTLResourceStorageModeShared`). Fuse dequantization + matmul in Metal compute shaders, stage `FwhtRegD4G32` `1 KiB` LUT in `threadgroup` memory, encode the entire layer stack into one command buffer per forward step (avoid per-op CPU waits), and keep PLE `pread` on CPU with tiny shared-memory H2D row uploads.

### NVIDIA CUDA
- **Memory placement:** `optC` (`4.1 GiB`) fits 6–8 GB GPUs; `W8G64` (`10.3 GiB`) fits 12–16 GB+ GPUs. Keep `embed_tokens` (~970 MiB) and PLE (~41 GB) on host/disk, uploading only the 1–`B` active embedding/PLE rows per step asynchronously over PCIe.
- **Kernels:** Use `dp4a` (`__dp4a`) for `B <= 16` decode and `mma.sync` / Tensor Core W8A8/W8A16 or fused dequant-GEMM for `B >= 16` and `B = 256` PP. Stage `FwhtRegD4G32` `1 KiB` LUT in shared memory (`__shared__`). Run GDN recurrence per `(slot, value_head)` block keeping a `128xK_tile` slice in shared memory/registers across tokens; fuse QSA with FlashAttention-style online softmax for `head_dim = 256`.
- **Launch overhead:** Capture the fixed-shape TG layer loop as a **CUDA Graph** (or fuse small norm/HC/RoPE kernels) so 40 layers of small ops aren't launch-bound.

### AMD ROCm / HIP, Intel XPU / SYCL, and Vulkan
- **AMD ROCm/HIP:** Mirror the CUDA playbook using `__builtin_amdgcn_sdot4` / MFMA, LDS for the `1 KiB` LUT and GDN state tiles, and `hipGraph` capture.
- **Intel XPU/SYCL:** `optC` / `optB` (`21.5 MiB` active layer) is sized to stay resident inside `< 24 MiB` XPU L2. Put the `1 KiB` `fwht_reg_d4` LUT in SLM (`local_accessor`) and fuse FWHT butterfly reductions per work-group.
- **Vulkan ([vulkan.rs](../../../../crates/droska-infer/src/vulkan.rs)):** The existing prototype submits one command buffer + fence per BF16 matvec, which is submission-bound. Any serious Vulkan backend must record an entire layer (or full forward step) into one chained command buffer, keep weights/state resident in device-local VRAM, and use cooperative matrices / `VK_KHR_shader_integer_dot_product` (or DP4a GLSL `subgroup` reductions).

### Hybrid CPU + GPU Split (VRAM-Constrained GPUs)
- Place the hot dense backbone (HC, GDN, QSA, `shared_expert`, `lm_head` ~`1.7 GiB` W8) plus GDN/QSA KV states on GPU, and stream or execute cold routed MoE experts on pinned host RAM / CPU threads (only overlapping when PCIe/CPU expert latency doesn't stall the dense pipeline). Prefer fitting all of `optC` (`4.1 GiB`) on GPU first whenever VRAM >= 6 GiB — it avoids PCIe transfers entirely.
