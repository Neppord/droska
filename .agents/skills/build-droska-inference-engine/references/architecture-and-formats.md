# Qwen4 Architecture and Quantization Formats

`droska` targets compressed **Qwen4-35B-A3B** (`Qwen4MoeForConditionalGeneration`) checkpoints exported as self-contained packed directories (`config.json`, `generation_config.json`, `model.safetensors`, tokenizer files). Do not assume a standard Llama/Qwen MoE layout — handle all 6 architectural quirks below.

## 1. Six Non-Standard Architectural Features

Reference implementation: [config.rs](../../../../crates/droska-infer/src/config.rs), [model.rs](../../../../crates/droska-infer/src/model.rs).

1. **Hybrid 40-layer backbone with dynamic `dropped_attn_layers`:**
   - Parse `layer_types` and `dropped_attn_layers` dynamically from `config.json` (never hardcode layer counts or dropped indices).
   - Active layers use a 3:1 hybrid: `linear_attention` (**GDN**) when `L % 4 != 3`, `full_attention` (**QSA**) otherwise (e.g., for `dropped_attn_layers = [32..39]`, 24 GDN + 8 QSA + 8 MLP-only).
   - Dropped layers (`LayerType::MlpOnly`) remove **both** attention **and** `attn_hyper_connection`; only `mlp_hyper_connection -> mlp -> hc_inject_add` runs.
   - **Tail-skip optimization (`last_stateful_layer()`):** when a forward pass requests zero output logits (`n_out == 0`, i.e., non-final prefill chunks and `StopForward`), stop right after the last layer containing PLE, GDN, or QSA state — skipping that layer's MLP, all trailing `MlpOnly` layers, `hyper_connection_mixer`, and `lm_head` (~22% of model weights on `drop8`).

2. **4-stream Hyper-Connections:**
   - Hidden state flows across `hc_count = 4` parallel residual streams `[B, T, 4, hidden_size]` (`hidden_size = 2048`, `hc_lowrank = 256`).
   - Mixed before every active sub-block by `attn_hyper_connection` / `mlp_hyper_connection` and collapsed after the final layer by `hyper_connection_mixer`.

3. **Exact GDN (Gated DeltaNet) and QSA (Full Attention) dimensions:**
   - **GDN (`linear_attention`):** `16` key heads x `128` (`key_dim = 2048`), `32` value heads x `128` (`value_dim = 4096`), depthwise `conv1d` kernel size `4` (`silu`), gated RMSNorm (`rms_norm_eps = 1e-6`), **FP32 recurrent state** of `32 x 128 x 128` (`2 MiB/layer`, `48 MiB/slot` across 24 GDN layers).
   - **QSA (`full_attention`):** `16` Q heads, `2` KV heads (**8:1 GQA**), `head_dim = 256`, `partial_rotary_factor = 0.25` (`64` RoPE dims, `rope_theta = 1e7`), sigmoid output gate, plus a compressed-key sparse indexer (`indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio`).
   - Cache K and V in **`f16`** (`2 x 2 x 256 x 2 B = 2 KiB/tok/layer`, `16 KiB/tok/slot` across 8 QSA layers). Note `QSA` uses one-centered RMSNorm (`(1.0 + weight)`).

4. **Variable per-layer MoE expert counts:**
   - Read `layer_num_experts` (from `layer_E` metadata; never assume uniform 64). Ranges e.g. `45..84` experts/layer.
   - `top_k = 8`, `moe_intermediate_size = 512` (`gate_up_proj` `[E, 1024, 2048]`, `down_proj` `[E, 2048, 512]`, SwiGLU).
   - Plus dense `shared_expert` (`intermediate = 512`) gated by `shared_expert_gate`.

5. **Disk-backed Layer-2 PLE N-gram table (`ple_layer_ids = [2]`):**
   - `ngram_size = 3` table is ~20.5B BF16 params (~41 GB) across safetensors shards.
   - **Never load into RAM/VRAM.** Serve 1 row (`4 KiB`) per token via positional disk reads (`pread` on Unix) + a small LRU cache.

6. **Asymmetric vocabulary + chat template:**
   - Input: full Qwen4 `tiktoken.model` (`vocab_size = 248320`) feeds `embed_tokens` (`[248320, 2048]` BF16, ~970 MiB, row-lookup only) and Layer-2 PLE token IDs.
   - Output: `lm_head` has dynamic `lm_head_vocab_size` (e.g., `16384`, `48000`, or `65536` — never hardcode). Sample `local_id in 0..lm_head_vocab_size`, then map `global_id = kept_ids[local_id]` before feeding back into `embed_tokens`, PLE, loop detection, and UTF-8 decoding.
   - Stop IDs come from `generation_config.json` (`eos_token_id`, typically `{248046 (<|im_end|>), 248044 (<|endoftext|>)}`).

## 2. Weight Formats (`crates/droska-infer/src/quant.rs`)

All linear and expert projections map onto `LinearWeight` and `ExpertWeight` enums:

| Variant | Group / Super-block | Block Bytes | Layout & Runtime Trick |
|---|---|---:|---|
| `Bf16` | unquantized | `2 B/elem` | Used for norms, routers, `conv1d`, `in_proj_a`/`b`, `dt_bias`, `A_log`, `shared_expert_gate`, `block_inject_weight`, `hyper_connection_mixer`, `embed_tokens`, and BF16 checkpoints. |
| `W8G64` | `W8_GROUP = 64` | `W8_BLOCK_BYTES = 66` | `2 B` BF16 scale + `64 B` signed `int8` (unrotated). Packed `s17_drop8_v64k_w8` checkpoint is `10.294 GiB` (`449` tensors, `9.94 GB` quantized, all `rows % 16 == 0`, `cols % 64 == 0`). |
| `W8R16` *(load-time repack of `W8G64`)* | `16 rows x 64 cols` | `W8R16_BLOCK_BYTES = 1088` | Anonymous hugepage-backed repack: `16 x f32` pre-decoded scales (`64 B`) + `16 quads x 64 B` unsigned bytes (`w ^ 0x80`, `1024 B`) for direct `vpdpbusd` / `dp4a` / `sdot` dot products. Call `RawBytesTensor::advise_dont_need()` after repacking so the file mmap pages don't linger in RSS. |
| `FwhtW4G64` | `FWHT_W4_GROUP = 64` | `FWHT_W4_BLOCK_BYTES = 34` | `2 B` BF16 scale + `32 B` split-32 signed `int4` nibbles (`[-7, +7]`) in FWHT-rotated `K` domain. |
| `FwhtRegD4G32` | `FWHT_REG_D4_SUPER_BLOCK = 256` (`8 x 32` sub-groups) | `FWHT_REG_D4_BLOCK_BYTES = 72` | `2 B` BF16 super-scale (with `cb_scale` folded offline) + `6 B` (`8 x 6-bit` unsigned sub-scales) + `64 B` (`64 x uint8` antipodal codes: 7-bit centroid ID `0..127` + 1-bit sign). Requires `128 x 4 int8` LUT (`512 B`, expanded with `±` to `1 KiB` in registers / SLM / shared memory). |

### Orthonormal FWHT Input-Only Rotation
Because `H = H^T = H^{-1}`, `FwhtW4G64` and `FwhtRegD4G32` store weights **already rotated**. At runtime, apply orthonormal `FWHT(x)` **once** to the input activation vector (`O(K log K)`), share `x_rot` across all 8 active experts (for `gate_up_proj`) and across fused input projections (`qkv`+`z`, `q`+`k`+`v`), and compute `W_q_rot @ x_rot` directly — zero weight un-rotation at runtime.

### Checkpoint Precision Notes
- For **unquantized or `W8`** models, `q_proj`/`k_proj`/`v_proj`/`o_proj`/`in_proj_*`/`mlp.experts.*` are `W8G64` (449 tensors) and small control weights stay `Bf16`.
- For **`optC`** (`2.25 bpw` experts + `4.25 bpw` dense, `~4.1 GiB`), only 2 quantized matmul kernels are needed (`FwhtRegD4G32` + `FwhtW4G64`) with a `1 KiB` LUT and zero gather indirection.
- Always read `codebook_scale` and `lm_head_vocab_size` dynamically from `config.json` and tensors so 16K/48K/64K models load with zero code changes.
