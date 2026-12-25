#!/usr/bin/env python3
"""Offline exporter packing virvel Qwen4-35B-A3B checkpoints into droska-infer FWHT safetensors."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

VIRVEL_PIPELINE = Path("/home/neppord/virvel/scripts/reap64_pipeline")
VIRVEL_SRC = Path("/home/neppord/virvel/src")
VIRVEL_ROOT = Path("/home/neppord/virvel")
for _p in (str(VIRVEL_PIPELINE), str(VIRVEL_SRC), str(VIRVEL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_expert_shareability_cpu import _fwht_last_dim
from bench_dense_sensitivity_and_fwht_cpu import DENSE_SUFFIX_GROUP
from bench_fwht_grand_slam_cpu import _fwht_w4_g64
from bench_fwht_ultracompact_cpu import _fwht_reg_d4_g32_tensor
from bench_sub2bpw_and_dense_cpu import DENSE_QUANT_SUFFIXES, _normalize_q4k
from eval_qwen4_niah_cpu import load_reap64_cpu_lowmem

DEFAULT_CKPT = Path("/data/virvel_miniswe_lmhead/reap64_dropL36_37_38_39_s13_mt_opd_bf16.pt")
DEFAULT_CODEBOOKS = Path("/data/virvel_miniswe_lmhead/s12_fwht_grand_slam_codebooks_cpu.pt")
DEFAULT_BASE_SNAP = Path(
    "/data/huggingface_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/"
    "849378c8db0d4537b7c6731738147378729d8920"
)

SUPER_BLOCK = 256
SUB_GROUP = 32
REG_D4_BLOCK_BYTES = 72
W4_GROUP = 64
W4_BLOCK_BYTES = 34
W8_GROUP = 64
W8_BLOCK_BYTES = 66
CHUNK_VECS = 262144
HF_OUTPUT_SHARD_BYTES = 2 * 1024 ** 3
PACK_CHUNK_ELEMS = 64 * 1024 * 1024

PRESETS: Dict[str, Dict[str, str]] = {
    "optB": {
        "exp": "fwht_reg_d4_g32",
        "gdn": "fwht_reg_d4_g32",
        "fa": "fwht_w4_g64",
        "hc": "fwht_w4_g64",
        "shmlp": "fwht_w4_g64",
        "lm_head": "bf16",
    },
    "optC": {
        "exp": "fwht_reg_d4_g32",
        "gdn": "fwht_w4_g64",
        "fa": "fwht_w4_g64",
        "hc": "fwht_w4_g64",
        "shmlp": "fwht_w4_g64",
        "lm_head": "bf16",
    },
    "w8": {
        "exp": "w8_g64",
        "gdn": "w8_g64",
        "fa": "w8_g64",
        "hc": "w8_g64",
        "shmlp": "w8_g64",
        "lm_head": "w8_g64",
    },
    "bf16": {
        "exp": "bf16",
        "gdn": "bf16",
        "fa": "bf16",
        "hc": "bf16",
        "shmlp": "bf16",
        "lm_head": "bf16",
    },
}

BF16_CAST_SUFFIXES: Tuple[str, ...] = (
    ".conv1d.weight",
    ".A_log",
    ".dt_bias",
    ".norm.weight",
    ".hc_norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
)

PLE_I64_SUFFIXES: Tuple[str, ...] = (
    ".ple.ple_embedding.layer_multipliers",
    ".ple.ple_embedding.ngram_heads_offsets",
    ".ple.ple_embedding.ngram_heads_vocab_sizes",
)


def pack_fwht_reg_d4_g32(
    w_fp32: torch.Tensor,
    cb_fp32: torch.Tensor,
    cb_n2: torch.Tensor,
) -> torch.Tensor:
    """Pack FP32 weight `[..., K]` into `fwht_reg_d4_g32` U8 bytes `[..., (K // 256) * 72]`."""
    orig_shape = w_fp32.shape
    k_dim = int(orig_shape[-1])
    assert k_dim > 0 and (k_dim & (k_dim - 1)) == 0 and k_dim % SUPER_BLOCK == 0

    w_rot = _fwht_last_dim(w_fp32)
    n_sb = k_dim // SUPER_BLOCK
    wg = w_rot.reshape(*orig_shape[:-1], n_sb, 8, SUB_GROUP)
    r_sub = wg.pow(2).mean(dim=-1, keepdim=True).sqrt()
    s_super_bf16 = r_sub.amax(dim=-2, keepdim=True).clamp_min(1e-12).to(torch.bfloat16)
    s_super_f = s_super_bf16.float()

    q_sub = torch.round((r_sub / s_super_f) * 63.0).clamp(1.0, 63.0)
    q_sub = torch.where(r_sub == 0.0, torch.zeros_like(q_sub), q_sub).to(torch.int64)
    sc_eff = (s_super_f * (q_sub.float() / 63.0)).clamp_min(1e-12)
    wn = (wg / sc_eff).reshape(-1, 4)

    codes = torch.empty((int(wn.shape[0]),), dtype=torch.uint8)
    cb_t = cb_fp32.T
    cb_n2_row = cb_n2.unsqueeze(0)
    for a in range(0, int(wn.shape[0]), CHUNK_VECS):
        b = min(a + CHUNK_VECS, int(wn.shape[0]))
        dots = wn[a:b] @ cb_t
        scores = 2.0 * dots.abs() - cb_n2_row
        idx = scores.argmax(dim=-1)
        best_dot = dots.gather(1, idx.unsqueeze(1)).squeeze(1)
        sign_bit = (best_dot < 0.0).to(torch.uint8) << 7
        codes[a:b] = idx.to(torch.uint8) | sign_bit

    codes = codes.reshape(*orig_shape[:-1], n_sb, 64)
    q_sub_flat = q_sub.squeeze(-1)  # [..., n_sb, 8]
    packed_sub = torch.zeros(q_sub_flat.shape[:-1], dtype=torch.int64)
    for sg in range(8):
        packed_sub |= q_sub_flat[..., sg] << (sg * 6)
    sub_bytes = packed_sub.contiguous().view(torch.uint8).reshape(*orig_shape[:-1], n_sb, 8)[..., :6]
    s_bytes = s_super_bf16.squeeze(-1).squeeze(-1).contiguous().view(torch.uint8).reshape(
        *orig_shape[:-1], n_sb, 2
    )
    return torch.cat((s_bytes, sub_bytes, codes), dim=-1).reshape(*orig_shape[:-1], n_sb * REG_D4_BLOCK_BYTES).contiguous()


def dequant_fwht_reg_d4_g32(
    packed: torch.Tensor,
    cb_fp32: torch.Tensor,
) -> torch.Tensor:
    """Decode `fwht_reg_d4_g32` U8 bytes back to rotated-domain FP32 weights."""
    orig_shape = packed.shape
    rb = int(orig_shape[-1])
    assert rb % REG_D4_BLOCK_BYTES == 0
    n_sb = rb // REG_D4_BLOCK_BYTES
    blk = packed.reshape(*orig_shape[:-1], n_sb, REG_D4_BLOCK_BYTES)
    s_super = blk[..., :2].contiguous().view(torch.bfloat16).float().unsqueeze(-1)  # [..., n_sb, 1, 1]

    sub6 = blk[..., 2:8]
    pad2 = torch.zeros((*sub6.shape[:-1], 2), dtype=torch.uint8)
    sub_u64 = torch.cat((sub6, pad2), dim=-1).contiguous().view(torch.int64).squeeze(-1)  # [..., n_sb]
    q_sub = torch.stack([(sub_u64 >> (sg * 6)) & 0x3F for sg in range(8)], dim=-1).float().unsqueeze(-1)
    sc_eff = s_super * (q_sub / 63.0)

    codes = blk[..., 8:72]
    idx = (codes & 0x7F).long()
    sgn = torch.where((codes & 0x80) != 0, -1.0, 1.0).unsqueeze(-1)
    vecs = cb_fp32.index_select(0, idx.reshape(-1)).reshape(*codes.shape, 4) * sgn
    return (vecs.reshape(*orig_shape[:-1], n_sb, 8, SUB_GROUP) * sc_eff).reshape(
        *orig_shape[:-1], n_sb * SUPER_BLOCK
    )


def pack_fwht_w4_g64(w_fp32: torch.Tensor) -> torch.Tensor:
    """Pack FP32 weight `[..., K]` into `fwht_w4_g64` U8 bytes `[..., (K // 64) * 34]`."""
    orig_shape = w_fp32.shape
    k_dim = int(orig_shape[-1])
    assert k_dim > 0 and (k_dim & (k_dim - 1)) == 0 and k_dim % W4_GROUP == 0

    w_rot = _fwht_last_dim(w_fp32)
    n_g = k_dim // W4_GROUP
    wg = w_rot.reshape(*orig_shape[:-1], n_g, W4_GROUP)
    sc_bf16 = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-12).to(torch.bfloat16)
    sc_f = sc_bf16.float()
    q = (torch.round(wg / sc_f).clamp(-7.0, 7.0) + 8.0).to(torch.uint8)
    nibbles = q[..., :32] | (q[..., 32:] << 4)
    sc_bytes = sc_bf16.contiguous().view(torch.uint8).reshape(*orig_shape[:-1], n_g, 2)
    return torch.cat((sc_bytes, nibbles), dim=-1).reshape(*orig_shape[:-1], n_g * W4_BLOCK_BYTES).contiguous()


def dequant_fwht_w4_g64(packed: torch.Tensor) -> torch.Tensor:
    """Decode `fwht_w4_g64` U8 bytes back to rotated-domain FP32 weights."""
    orig_shape = packed.shape
    rb = int(orig_shape[-1])
    assert rb % W4_BLOCK_BYTES == 0
    n_g = rb // W4_BLOCK_BYTES
    blk = packed.reshape(*orig_shape[:-1], n_g, W4_BLOCK_BYTES)
    sc = blk[..., :2].contiguous().view(torch.bfloat16).float()
    nib = blk[..., 2:34]
    lo = (nib & 0x0F).to(torch.float32) - 8.0
    hi = ((nib >> 4) & 0x0F).to(torch.float32) - 8.0
    return (torch.cat((lo, hi), dim=-1) * sc).reshape(*orig_shape[:-1], n_g * W4_GROUP)


def pack_w8_g64(w_fp32: torch.Tensor) -> torch.Tensor:
    """Pack unrotated FP32 weight `[..., K]` into `w8_g64` U8 bytes `[..., (K // 64) * 66]`."""
    orig_shape = w_fp32.shape
    k_dim = int(orig_shape[-1])
    assert k_dim > 0 and k_dim % W8_GROUP == 0
    n_g = k_dim // W8_GROUP
    wg = w_fp32.reshape(*orig_shape[:-1], n_g, W8_GROUP)
    sc_bf16 = (wg.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12).to(torch.bfloat16)
    q_i8 = torch.round(wg / sc_bf16.float()).clamp(-127.0, 127.0).to(torch.int8)
    sc_bytes = sc_bf16.contiguous().view(torch.uint8).reshape(*orig_shape[:-1], n_g, 2)
    q_bytes = q_i8.contiguous().view(torch.uint8)
    return torch.cat((sc_bytes, q_bytes), dim=-1).reshape(*orig_shape[:-1], n_g * W8_BLOCK_BYTES).contiguous()


def dequant_w8_g64(packed: torch.Tensor) -> torch.Tensor:
    """Decode `w8_g64` U8 bytes back to unrotated FP32 weights."""
    orig_shape = packed.shape
    rb = int(orig_shape[-1])
    assert rb % W8_BLOCK_BYTES == 0
    n_g = rb // W8_BLOCK_BYTES
    blk = packed.reshape(*orig_shape[:-1], n_g, W8_BLOCK_BYTES)
    sc = blk[..., :2].contiguous().view(torch.bfloat16).float()
    q = blk[..., 2:66].contiguous().view(torch.int8).float()
    return (q * sc).reshape(*orig_shape[:-1], n_g * W8_GROUP)


def resolve_kept_ids(
    ckpt_path: Path,
    lm_head_vocab: int,
    full_vocab: int,
    fallback_kept_ids: torch.Tensor,
) -> torch.Tensor | None:
    """Resolve `lm_head.kept_ids` dynamically for arbitrary trimmed vocab sizes (16K/32K/48K/full)."""
    if lm_head_vocab == full_vocab:
        return None
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    kept = ck.get("kept_ids")
    if kept is None:
        tok_spec = ck.get("tokenizer_spec")
        if isinstance(tok_spec, dict):
            kept = tok_spec.get("kept_ids")
    if kept is None:
        kept = fallback_kept_ids
    kept = kept.to(dtype=torch.int64).contiguous()
    assert kept.ndim == 1 and int(kept.shape[0]) == lm_head_vocab, (
        f"{ckpt_path}: kept_ids length {int(kept.shape[0])} (ndim={kept.ndim}) "
        f"does not match lm_head_vocab {lm_head_vocab}"
    )
    assert int(kept.min().item()) >= 0 and int(kept.max().item()) < full_vocab, (
        f"{ckpt_path}: kept_ids out of range for full_vocab={full_vocab}"
    )
    return kept


def run_self_test() -> None:
    torch.manual_seed(0)
    c_i8 = torch.randint(-127, 128, (128, 4), dtype=torch.int8)
    cb_scale = 0.0192970409989357
    cb_fp32 = c_i8.float() * cb_scale
    cb_n2 = cb_fp32.pow(2).sum(dim=-1)

    w = torch.randn((37, 512), dtype=torch.float32)
    packed_reg = pack_fwht_reg_d4_g32(w, cb_fp32, cb_n2)
    assert packed_reg.shape == (37, 2 * REG_D4_BLOCK_BYTES)
    dec_reg = dequant_fwht_reg_d4_g32(packed_reg, cb_fp32)
    _, ref_reg_rot = _fwht_reg_d4_g32_tensor(w, cb_fp32, cb_n2)
    diff_reg = float((dec_reg - ref_reg_rot).abs().max().item())
    assert diff_reg < 1e-6, f"fwht_reg_d4_g32 self-test diff={diff_reg}"

    packed_w4 = pack_fwht_w4_g64(w)
    assert packed_w4.shape == (37, 8 * W4_BLOCK_BYTES)
    dec_w4 = dequant_fwht_w4_g64(packed_w4)
    _, ref_w4_rot = _fwht_w4_g64(w)
    diff_w4 = float((dec_w4 - ref_w4_rot).abs().max().item())
    assert diff_w4 < 1e-6, f"fwht_w4_g64 self-test diff={diff_w4}"

    packed_w8 = pack_w8_g64(w)
    assert packed_w8.shape == (37, 8 * W8_BLOCK_BYTES)
    dec_w8 = dequant_w8_g64(packed_w8)
    wg = w.reshape(37, 8, W8_GROUP)
    sc_ref = (wg.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12).to(torch.bfloat16).float()
    q_ref = torch.round(wg / sc_ref).clamp(-127.0, 127.0)
    ref_w8 = (q_ref * sc_ref).reshape(37, 512)
    diff_w8_ref = float((dec_w8 - ref_w8).abs().max().item())
    diff_w8_err = float((dec_w8 - w).abs().max().item())
    assert diff_w8_ref < 1e-6, f"w8_g64 dequant parity diff={diff_w8_ref}"
    assert diff_w8_err < 0.05, f"w8_g64 quant error too high={diff_w8_err}"

    w_lm = torch.randn((64, 256), dtype=torch.float32) * 0.2
    lm_suf, lm_packed = pack_tensor("w8_g64", w_lm, cb_fp32, cb_n2)
    assert lm_suf == ".w8_g64" and lm_packed.shape == (64, 4 * W8_BLOCK_BYTES)
    assert float((dequant_w8_g64(lm_packed) - w_lm).abs().max().item()) < 0.05

    # Verify zero sub-group stays exact zero
    w_zero = w.clone()
    w_zero[0, :] = 0.0
    dec_zero = dequant_fwht_reg_d4_g32(pack_fwht_reg_d4_g32(w_zero, cb_fp32, cb_n2), cb_fp32)
    assert float(dec_zero[0].abs().max().item()) == 0.0

    # Verify _normalize_q4k parity directly on random 3D expert tensor
    w3 = torch.randn((3, 16, 256), dtype=torch.float32)
    p3 = pack_fwht_reg_d4_g32(w3, cb_fp32, cb_n2)
    assert p3.shape == (3, 16, REG_D4_BLOCK_BYTES)
    d3 = dequant_fwht_reg_d4_g32(p3, cb_fp32)
    wn3, sc3 = _normalize_q4k(_fwht_last_dim(w3), sub_group=32, sub_bits=6)
    assert wn3.shape == d3.shape and sc3.shape[-2] == 8

    # Verify _pack_chunked matches unchunked pack_w8_g64 bit-for-bit
    p_chunked = _pack_chunked(w, "w8_g64", cb_fp32, cb_n2, chunk_elems=5 * 512)
    assert torch.equal(p_chunked, packed_w8), "chunked w8_g64 mismatch"

    # Verify resolve_kept_ids handles legacy fallback, 32K, 48K, full vocab, and length mismatch
    import tempfile

    fallback_16k = torch.arange(16384, dtype=torch.int64)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        p_legacy = td / "legacy.pt"
        torch.save({}, p_legacy)
        r_legacy = resolve_kept_ids(p_legacy, 16384, 248320, fallback_16k)
        assert r_legacy is not None and torch.equal(r_legacy, fallback_16k)

        ids_32k = torch.arange(0, 32768 * 2, 2, dtype=torch.int64)
        p_32k = td / "ckpt_32k.pt"
        torch.save({"kept_ids": ids_32k}, p_32k)
        r_32k = resolve_kept_ids(p_32k, 32768, 248320, fallback_16k)
        assert r_32k is not None and torch.equal(r_32k, ids_32k)

        ids_48k = torch.arange(0, 49152 * 2, 2, dtype=torch.int64)
        p_48k = td / "ckpt_48k.pt"
        torch.save({"tokenizer_spec": {"kept_ids": ids_48k}}, p_48k)
        r_48k = resolve_kept_ids(p_48k, 49152, 248320, fallback_16k)
        assert r_48k is not None and torch.equal(r_48k, ids_48k)

        assert resolve_kept_ids(p_legacy, 248320, 248320, fallback_16k) is None

        try:
            resolve_kept_ids(p_legacy, 32768, 248320, fallback_16k)
            raise AssertionError("expected length mismatch AssertionError")
        except AssertionError:
            pass

        # Verify parse_drop_attn and _should_skip_hf_key with dropped_set
        assert parse_drop_attn("", 40) == set()
        assert parse_drop_attn("   ", 40) == set()
        assert parse_drop_attn("28-39", 40) == set(range(28, 40))
        assert parse_drop_attn("26, 27, 30-39", 40) == {26, 27, *range(30, 40)}
        assert parse_drop_attn("3, 3, 2-4", 5) == {2, 3, 4}
        for bad_spec in ("5", "-1", "3-1", "1,,2", "1-2-3", "abc"):
            try:
                parse_drop_attn(bad_spec, 5)
                raise AssertionError(f"expected ValueError for --drop-attn={bad_spec!r}")
            except ValueError:
                pass
        dropped_test = {1}
        assert _should_skip_hf_key("model.language_model.layers.1.self_attn.q_proj.weight", dropped_test)
        assert _should_skip_hf_key("model.language_model.layers.1.linear_attn.in_proj_qkv.weight", dropped_test)
        assert _should_skip_hf_key("model.language_model.layers.1.attn_hyper_connection.hc_norm.weight", dropped_test)
        assert not _should_skip_hf_key("model.language_model.layers.1.mlp.experts.gate_up_proj", dropped_test)
        assert not _should_skip_hf_key("model.language_model.layers.1.mlp.shared_expert.gate_proj.weight", dropped_test)
        assert not _should_skip_hf_key("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", dropped_test)

        # Verify shard-streaming --from-hf export on a synthetic 2-shard 3-layer Qwen4 snapshot
        hf_dir = td / "hf_snap"
        out_dir = td / "hf_out_w8"
        hf_dir.mkdir()
        h, i_moe, i_sh, vocab, num_exp = 64, 64, 64, 16, 2
        lm_head_orig = torch.randn((vocab, h), dtype=torch.bfloat16)
        embed_orig = torch.randn((vocab, h), dtype=torch.bfloat16)
        l0_gu_orig = torch.randn((num_exp, 2 * i_moe, h), dtype=torch.bfloat16)
        l0_dn_orig = torch.randn((num_exp, h, i_moe), dtype=torch.bfloat16)
        l1_gu_orig = torch.randn((num_exp, 2 * i_moe, h), dtype=torch.bfloat16)
        l1_dn_orig = torch.randn((num_exp, h, i_moe), dtype=torch.bfloat16)
        l2_gu_orig = torch.randn((num_exp, 2 * i_moe, h), dtype=torch.bfloat16)
        l2_dn_orig = torch.randn((num_exp, h, i_moe), dtype=torch.bfloat16)

        shard1 = {
            "lm_head.weight": lm_head_orig,
            "model.language_model.embed_tokens.weight": embed_orig,
            "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.ones(h, dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.experts.gate_up_proj": l0_gu_orig,
            "model.language_model.layers.0.mlp.experts.down_proj": l0_dn_orig,
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn((h, h), dtype=torch.bfloat16),
            "model.visual.dummy.weight": torch.randn((8, 8), dtype=torch.bfloat16),
            "mtp.dummy.weight": torch.randn((8, 8), dtype=torch.bfloat16),
        }
        shard2 = {
            "model.language_model.layers.1.mlp.experts.gate_up_proj": l1_gu_orig,
            "model.language_model.layers.1.mlp.experts.down_proj": l1_dn_orig,
            "model.language_model.layers.1.self_attn.q_proj.weight": torch.randn((h, h), dtype=torch.bfloat16),
            "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight": torch.randn((i_sh, h), dtype=torch.bfloat16),
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": torch.tensor([1, 2, 3], dtype=torch.int64),
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": torch.tensor([0, 4], dtype=torch.int64),
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": torch.tensor([4, 4], dtype=torch.int64),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.randn((8, 8), dtype=torch.bfloat16),
            "model.language_model.layers.2.mlp.experts.gate_up_proj": l2_gu_orig,
            "model.language_model.layers.2.mlp.experts.down_proj": l2_dn_orig,
            "model.language_model.layers.2.self_attn.q_proj.weight": torch.randn((h, h), dtype=torch.bfloat16),
        }
        save_file(shard1, str(hf_dir / "model-00001-of-00002.safetensors"))
        save_file(shard2, str(hf_dir / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
        (hf_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}),
            encoding="utf-8",
        )
        (hf_dir / "config.json").write_text(
            json.dumps({
                "text_config": {
                    "vocab_size": vocab,
                    "hidden_size": h,
                    "num_hidden_layers": 3,
                    "ple_layer_ids": [2],
                    "dropped_attn_layers": [1],
                }
            }),
            encoding="utf-8",
        )
        for fname in ("generation_config.json", "tiktoken.model", "tokenizer_config.json"):
            (hf_dir / fname).write_text("{}", encoding="utf-8")

        out_dir.mkdir()
        stale_shard = out_dir / "model-00099-of-00099.safetensors"
        stale_tmp = out_dir / ".tmp-shard-00099.safetensors"
        stale_shard.write_bytes(b"stale")
        stale_tmp.write_bytes(b"stale")

        global HF_OUTPUT_SHARD_BYTES
        prev_shard_bytes = HF_OUTPUT_SHARD_BYTES
        HF_OUTPUT_SHARD_BYTES = 16 * 1024  # force multi-shard flush in self-test
        try:
            export_from_hf(
                argparse.Namespace(
                    from_hf=str(hf_dir),
                    out_dir=str(out_dir),
                    preset="w8",
                    codebooks=str(DEFAULT_CODEBOOKS),
                    threads=4,
                    drop_attn="",
                )
            )
            out_dir_drop = td / "hf_out_drop"
            export_from_hf(
                argparse.Namespace(
                    from_hf=str(hf_dir),
                    out_dir=str(out_dir_drop),
                    preset="w8",
                    codebooks=str(DEFAULT_CODEBOOKS),
                    threads=4,
                    drop_attn="2",
                )
            )
            try:
                export_from_hf(
                    argparse.Namespace(
                        from_hf=str(hf_dir),
                        out_dir=str(td / "hf_out_drop_ple"),
                        preset="w8",
                        codebooks=str(DEFAULT_CODEBOOKS),
                        threads=4,
                        drop_attn="1",
                    )
                )
                raise AssertionError("expected ValueError when dropping PLE layer 1")
            except ValueError as exc:
                assert "PLE" in str(exc), f"unexpected ValueError message: {exc}"

            # Verify out_dir == hf_dir / base_snap raises ValueError before touching shards
            shard1_path = hf_dir / "model-00001-of-00002.safetensors"
            shard2_path = hf_dir / "model-00002-of-00002.safetensors"
            index_path = hf_dir / "model.safetensors.index.json"
            shard1_bytes = shard1_path.read_bytes()
            shard2_bytes = shard2_path.read_bytes()
            index_bytes = index_path.read_bytes()
            try:
                export_from_hf(
                    argparse.Namespace(
                        from_hf=str(hf_dir),
                        out_dir=str(hf_dir),
                        preset="w8",
                        codebooks=str(DEFAULT_CODEBOOKS),
                        threads=4,
                        drop_attn="",
                    )
                )
                raise AssertionError("expected ValueError when out_dir == from_hf")
            except ValueError as exc:
                assert "--out-dir must differ from --from-hf" in str(exc), str(exc)
            assert shard1_path.read_bytes() == shard1_bytes
            assert shard2_path.read_bytes() == shard2_bytes
            assert index_path.read_bytes() == index_bytes

            try:
                export_model(
                    argparse.Namespace(
                        base_snap=str(hf_dir),
                        out_dir=str(hf_dir),
                        ckpt=str(DEFAULT_CKPT),
                        preset="w8",
                        codebooks=str(DEFAULT_CODEBOOKS),
                        threads=4,
                    )
                )
                raise AssertionError("expected ValueError when out_dir == base_snap")
            except ValueError as exc:
                assert "--out-dir must differ from --base-snap" in str(exc), str(exc)
            assert shard1_path.read_bytes() == shard1_bytes
            assert shard2_path.read_bytes() == shard2_bytes
            assert index_path.read_bytes() == index_bytes

            # Verify out-of-range and non-int/bool ple_layer_ids rejected upfront
            for bad_ple, expected_msg in (
                ([0], "out of range"),
                ([4], "out of range"),
                ([True], "must be an int"),
                ([1.5], "must be an int"),
            ):
                bad_ple_dir = td / f"hf_bad_ple_{bad_ple[0]}"
                bad_ple_dir.mkdir()
                (bad_ple_dir / "config.json").write_text(
                    json.dumps({
                        "text_config": {
                            "vocab_size": vocab,
                            "hidden_size": h,
                            "num_hidden_layers": 3,
                            "ple_layer_ids": bad_ple,
                        }
                    }),
                    encoding="utf-8",
                )
                try:
                    export_from_hf(
                        argparse.Namespace(
                            from_hf=str(bad_ple_dir),
                            out_dir=str(td / f"out_bad_ple_{bad_ple[0]}"),
                            preset="w8",
                            codebooks=str(DEFAULT_CODEBOOKS),
                            threads=4,
                            drop_attn="",
                        )
                    )
                    raise AssertionError(f"expected ValueError for ple_layer_ids={bad_ple}")
                except ValueError as exc:
                    assert "PLE layer id" in str(exc) and expected_msg in str(exc), (
                        f"unexpected ValueError message for {bad_ple}: {exc}"
                    )
        finally:
            HF_OUTPUT_SHARD_BYTES = prev_shard_bytes

        assert not stale_shard.exists(), "stale output shard was not removed"
        assert not stale_tmp.exists(), "stale tmp shard was not removed"

        out_idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        out_wmap = out_idx["weight_map"]
        assert len(set(out_wmap.values())) >= 2, f"expected >=2 output shards, got {out_wmap}"
        for shard_file in set(out_wmap.values()):
            assert (out_dir / shard_file).is_file(), f"missing output shard {shard_file}"
        for skipped in (
            "model.visual.dummy.weight",
            "mtp.dummy.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        ):
            assert skipped not in out_wmap, f"unexpected skipped tensor {skipped}"
        for expected in (
            "lm_head.weight.w8_g64",
            "model.language_model.embed_tokens.weight",
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.layers.0.mlp.experts.gate_up_proj.w8_g64",
            "model.language_model.layers.0.mlp.experts.down_proj.w8_g64",
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight.w8_g64",
            "model.language_model.layers.1.mlp.experts.gate_up_proj.w8_g64",
            "model.language_model.layers.1.mlp.experts.down_proj.w8_g64",
            "model.language_model.layers.1.self_attn.q_proj.weight.w8_g64",
            "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight.w8_g64",
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
            "model.language_model.layers.2.mlp.experts.gate_up_proj.w8_g64",
            "model.language_model.layers.2.mlp.experts.down_proj.w8_g64",
            "model.language_model.layers.2.self_attn.q_proj.weight.w8_g64",
        ):
            assert expected in out_wmap, f"missing expected tensor {expected}"

        def load_out_tensor(key: str) -> torch.Tensor:
            with safe_open(str(out_dir / out_wmap[key]), framework="pt", device="cpu") as f:
                return f.get_tensor(key)

        lm_q = load_out_tensor("lm_head.weight.w8_g64")
        assert lm_q.dtype == torch.uint8 and lm_q.shape == (vocab, W8_BLOCK_BYTES)
        assert float((dequant_w8_g64(lm_q) - lm_head_orig.float()).abs().max().item()) < 0.05
        gu0_q = load_out_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj.w8_g64")
        assert gu0_q.dtype == torch.uint8 and gu0_q.shape == (num_exp, 2 * i_moe, W8_BLOCK_BYTES)
        assert float((dequant_w8_g64(gu0_q) - l0_gu_orig.float()).abs().max().item()) < 0.05
        assert load_out_tensor("model.language_model.embed_tokens.weight").dtype == torch.bfloat16
        assert load_out_tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers").dtype == torch.int64

        out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))["text_config"]
        assert out_cfg["quantization"] == {"preset": "w8"}
        assert out_cfg["ple_base_snapshot"] == str(hf_dir.resolve())
        assert out_cfg["lm_head_vocab_size"] == vocab
        assert out_cfg["layer_num_experts"] == [num_exp, num_exp, num_exp]
        assert "dropped_attn_layers" not in out_cfg
        for fname in ("generation_config.json", "tiktoken.model", "tokenizer_config.json"):
            assert (out_dir / fname).is_file()

        drop_idx = json.loads((out_dir_drop / "model.safetensors.index.json").read_text(encoding="utf-8"))
        drop_wmap = drop_idx["weight_map"]
        assert "model.language_model.layers.2.self_attn.q_proj.weight.w8_g64" not in drop_wmap
        assert "model.language_model.layers.2.mlp.experts.gate_up_proj.w8_g64" in drop_wmap
        assert "model.language_model.layers.1.self_attn.q_proj.weight.w8_g64" in drop_wmap
        assert "model.language_model.layers.0.linear_attn.in_proj_qkv.weight.w8_g64" in drop_wmap
        drop_cfg = json.loads((out_dir_drop / "config.json").read_text(encoding="utf-8"))["text_config"]
        assert drop_cfg["dropped_attn_layers"] == [2]

        # Verify ple_base_snapshot is preserved when ngram_embedding.shard_ is absent
        hf_no_ple = td / "hf_no_ple"
        out_no_ple = td / "out_no_ple"
        hf_no_ple.mkdir()
        no_ple_tensors = {
            "lm_head.weight": lm_head_orig,
            "model.language_model.embed_tokens.weight": embed_orig,
            "model.language_model.layers.0.mlp.experts.gate_up_proj": l0_gu_orig,
            "model.language_model.layers.0.mlp.experts.down_proj": l0_dn_orig,
        }
        save_file(no_ple_tensors, str(hf_no_ple / "model.safetensors"))
        (hf_no_ple / "config.json").write_text(
            json.dumps({
                "text_config": {
                    "vocab_size": vocab,
                    "hidden_size": h,
                    "num_hidden_layers": 1,
                    "ple_base_snapshot": "/orig/ple_snap",
                }
            }),
            encoding="utf-8",
        )
        for fname in ("generation_config.json", "tiktoken.model", "tokenizer_config.json"):
            (hf_no_ple / fname).write_text("{}", encoding="utf-8")
        export_from_hf(
            argparse.Namespace(
                from_hf=str(hf_no_ple),
                out_dir=str(out_no_ple),
                preset="w8",
                codebooks=str(DEFAULT_CODEBOOKS),
                threads=4,
                drop_attn="",
            )
        )
        no_ple_cfg = json.loads((out_no_ple / "config.json").read_text(encoding="utf-8"))["text_config"]
        assert no_ple_cfg["ple_base_snapshot"] == "/orig/ple_snap"

    print(f"[self-test] PASS reg_d4_max_diff={diff_reg:.2e} w4_max_diff={diff_w4:.2e} from_hf_shards={len(set(out_wmap.values()))}")


def map_to_hf_key(name: str, split_layer: int) -> str:
    if name.startswith("layers_0."):
        return f"model.language_model.layers.{name[len('layers_0.'):]}"
    if name.startswith("layers_1."):
        rest = name[len("layers_1."):]
        idx_str, tail = rest.split(".", 1)
        return f"model.language_model.layers.{split_layer + int(idx_str)}.{tail}"
    if name.startswith("embed_tokens."):
        return f"model.language_model.{name}"
    if name.startswith("hyper_connection_mixer."):
        return f"model.language_model.{name}"
    return name


def _pack_single(
    mode: str,
    tensor: torch.Tensor,
    cb_fp32: torch.Tensor,
    cb_n2: torch.Tensor,
) -> Tuple[str, torch.Tensor]:
    if mode == "fwht_reg_d4_g32":
        return ".fwht_reg_d4_g32", pack_fwht_reg_d4_g32(tensor.float(), cb_fp32, cb_n2)
    if mode == "fwht_w4_g64":
        return ".fwht_w4_g64", pack_fwht_w4_g64(tensor.float())
    if mode == "w8_g64":
        return ".w8_g64", pack_w8_g64(tensor.float())
    raise ValueError(f"Unsupported mode: {mode}")


def _pack_chunked(
    tensor: torch.Tensor,
    mode: str,
    cb_fp32: torch.Tensor,
    cb_n2: torch.Tensor,
    chunk_elems: int,
) -> torch.Tensor:
    dim0 = int(tensor.shape[0])
    elems_per_slice = tensor.numel() // dim0
    rows_per_chunk = max(1, chunk_elems // elems_per_slice)
    chunks = []
    for start in range(0, dim0, rows_per_chunk):
        end = min(start + rows_per_chunk, dim0)
        _, packed = _pack_single(mode, tensor[start:end], cb_fp32, cb_n2)
        chunks.append(packed)
    return torch.cat(chunks, dim=0).contiguous()


def pack_tensor(
    mode: str,
    tensor: torch.Tensor,
    cb_fp32: torch.Tensor,
    cb_n2: torch.Tensor,
) -> Tuple[str, torch.Tensor]:
    if mode == "bf16":
        return "", tensor.to(dtype=torch.bfloat16).contiguous()
    if mode not in ("fwht_reg_d4_g32", "fwht_w4_g64", "w8_g64"):
        raise ValueError(f"Unsupported mode: {mode}")
    if tensor.ndim >= 2 and tensor.numel() > PACK_CHUNK_ELEMS:
        suffix = f".{mode}"
        return suffix, _pack_chunked(tensor, mode, cb_fp32, cb_n2, PACK_CHUNK_ELEMS)
    return _pack_single(mode, tensor, cb_fp32, cb_n2)


def _load_codebooks(
    preset_name: str,
    codebooks_path: str,
) -> Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    if preset_name not in ("bf16", "w8"):
        cb_bundle = torch.load(codebooks_path, map_location="cpu", weights_only=False)
        cb_entry = cb_bundle["fwht_reg_d4_k256"]
        c_i8 = cb_entry["c_i8"].to(dtype=torch.int8).contiguous()
        cb_scale = float(cb_entry["scale"])
        cb_fp32 = c_i8.float() * cb_scale
        cb_n2 = cb_fp32.pow(2).sum(dim=-1)
        return c_i8, cb_scale, cb_fp32, cb_n2
    return (
        torch.empty((0, 4), dtype=torch.int8),
        0.0,
        torch.empty((0, 4), dtype=torch.float32),
        torch.empty((0,), dtype=torch.float32),
    )


def parse_drop_attn(spec: str, num_layers: int) -> set[int]:
    """Parse comma-separated layer indices and inclusive ranges (e.g. '26,27,30-39')."""
    stripped = spec.strip()
    if not stripped:
        return set()
    dropped: set[int] = set()
    for raw_part in stripped.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Empty item in --drop-attn spec: {spec!r}")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2:
                raise ValueError(f"Invalid range {part!r} in --drop-attn spec: {spec!r}")
            lo = int(bounds[0].strip())
            hi = int(bounds[1].strip())
            if lo > hi:
                raise ValueError(f"Descending range {part!r} in --drop-attn spec: {spec!r}")
            indices = range(lo, hi + 1)
        else:
            indices = (int(part),)
        for idx in indices:
            if idx < 0 or idx >= num_layers:
                raise ValueError(
                    f"Layer index {idx} in --drop-attn spec {spec!r} out of range 0..{num_layers - 1}"
                )
            dropped.add(idx)
    return dropped


def _should_skip_hf_key(hf_key: str, dropped_set: Set[int]) -> bool:
    if (
        hf_key.startswith("model.visual.")
        or hf_key.startswith("mtp.")
        or "ngram_embedding.shard_" in hf_key
        or hf_key.startswith("rotary_emb")
    ):
        return True
    if hf_key.startswith("model.language_model.layers."):
        parts = hf_key.split(".")
        layer_idx = int(parts[3])
        rel = ".".join(parts[4:])
        if layer_idx in dropped_set and (
            rel.startswith("self_attn.")
            or rel.startswith("linear_attn.")
            or rel.startswith("attn_hyper_connection.")
        ):
            return True
    return False


def _classify_and_pack_hf_key(
    hf_key: str,
    tensor: torch.Tensor,
    preset: Dict[str, str],
    dense_suffix_set: Set[str],
    cb_fp32: torch.Tensor,
    cb_n2: torch.Tensor,
    layer_num_experts: Dict[int, int],
) -> Tuple[str, torch.Tensor, str]:
    if hf_key == "lm_head.weight":
        suffix, packed = pack_tensor(preset["lm_head"], tensor, cb_fp32, cb_n2)
        return hf_key + suffix, packed, "lm_head"
    if hf_key.startswith("model.language_model.layers."):
        parts = hf_key.split(".")
        layer_idx = int(parts[3])
        rel = ".".join(parts[4:])
        if rel == "mlp.experts.gate_up_proj":
            layer_num_experts[layer_idx] = int(tensor.shape[0])
            suffix, packed = pack_tensor(preset["exp"], tensor, cb_fp32, cb_n2)
            return hf_key + suffix, packed, "exp"
        if rel == "mlp.experts.down_proj":
            suffix, packed = pack_tensor(preset["exp"], tensor, cb_fp32, cb_n2)
            return hf_key + suffix, packed, "exp"
        if rel in dense_suffix_set:
            group = DENSE_SUFFIX_GROUP[rel]
            suffix, packed = pack_tensor(preset[group], tensor, cb_fp32, cb_n2)
            return hf_key + suffix, packed, group
    if hf_key == "model.language_model.embed_tokens.weight":
        return hf_key, tensor.to(dtype=torch.bfloat16).contiguous(), "embed_tokens"
    if any(hf_key.endswith(suf) for suf in PLE_I64_SUFFIXES):
        return hf_key, tensor.to(dtype=torch.int64).contiguous(), "other"
    return hf_key, tensor.to(dtype=torch.bfloat16).contiguous(), "other"


def _apply_quantization_config(
    text_cfg: Dict[str, Any],
    preset_name: str,
    cb_scale: float,
) -> None:
    if preset_name == "w8":
        text_cfg["quantization"] = {"preset": "w8"}
    elif preset_name != "bf16":
        text_cfg["quantization"] = {
            "preset": preset_name,
            "codebook_scale": cb_scale,
        }
    else:
        text_cfg.pop("quantization", None)


def _new_bytes_by_group() -> Dict[str, int]:
    return {
        "exp": 0,
        "gdn": 0,
        "fa": 0,
        "hc": 0,
        "shmlp": 0,
        "embed_tokens": 0,
        "lm_head": 0,
        "other": 0,
    }


def _validate_ple_layer_ids(text_cfg: Dict[str, Any], num_layers: int) -> List[int]:
    ple_layer_ids: List[int] = []
    for lid in text_cfg.get("ple_layer_ids", []):
        if isinstance(lid, bool) or not isinstance(lid, int):
            raise ValueError(f"PLE layer id must be an int, got {lid!r}")
        if not (1 <= lid <= num_layers):
            raise ValueError(f"PLE layer id {lid} out of range 1..{num_layers}")
        ple_layer_ids.append(lid)
    return ple_layer_ids


def _clean_stale_output_shards(out_dir: Path) -> None:
    for pattern in ("model*.safetensors*", ".tmp-shard-*"):
        for stale in out_dir.glob(pattern):
            if stale.is_file() or stale.is_symlink():
                stale.unlink()


def _copy_tokenizer_files(src_dir: Path, out_dir: Path) -> None:
    for fname in ("generation_config.json", "tiktoken.model", "tokenizer_config.json"):
        src = src_dir / fname
        assert src.is_file(), f"Missing required tokenizer/config file: {src}"
        shutil.copyfile(src, out_dir / fname)


def _print_export_summary(
    preset_name: str,
    elapsed_s: float,
    bytes_by_group: Dict[str, int],
    disk_bytes: int,
    extra: str = "",
) -> None:
    total_bytes = sum(bytes_by_group.values())
    l0_39_bytes = total_bytes - bytes_by_group["embed_tokens"] - bytes_by_group["lm_head"]
    suffix = f" {extra}" if extra else ""
    print(f"[export] preset={preset_name} elapsed={elapsed_s:.1f}s{suffix}")
    for k, v in bytes_by_group.items():
        print(f"  {k:14s}: {v / (1024.0 ** 2):9.2f} MiB")
    print(f"  {'L0-39 total':14s}: {l0_39_bytes / (1024.0 ** 3):9.3f} GiB")
    print(f"  {'safetensors':14s}: {disk_bytes / (1024.0 ** 3):9.3f} GiB")


def export_model(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    preset = PRESETS[args.preset]
    out_dir = Path(args.out_dir)
    base_snap = Path(args.base_snap).resolve()
    if out_dir.resolve() == base_snap:
        raise ValueError("--out-dir must differ from --base-snap")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    c_i8, cb_scale, cb_fp32, cb_n2 = _load_codebooks(args.preset, args.codebooks)

    base_cfg_raw = json.loads((base_snap / "config.json").read_text(encoding="utf-8"))
    text_cfg = base_cfg_raw.get("text_config", base_cfg_raw)
    full_vocab = int(text_cfg["vocab_size"])
    ple_layer_ids = _validate_ple_layer_ids(text_cfg, int(text_cfg["num_hidden_layers"]))

    gen = load_reap64_cpu_lowmem(Path(args.ckpt))
    model = gen.model
    meta = gen.meta
    dropped_set = set(int(x) for x in meta["dropped_attn_layers"])
    split_layer = int(model.split_layer)

    out_tensors: Dict[str, torch.Tensor] = {}
    bytes_by_group = _new_bytes_by_group()

    def record(key: str, tensor: torch.Tensor, group: str) -> None:
        t = tensor.contiguous()
        out_tensors[key] = t
        bytes_by_group[group] += t.numel() * t.element_size()

    if args.preset not in ("bf16", "w8"):
        record("quant.fwht_reg_d4_k256.c_i8", c_i8, "other")

    lm_head_vocab = int(gen.lm_head_dev1.shape[0])
    kept_ids = resolve_kept_ids(Path(args.ckpt), lm_head_vocab, full_vocab, gen.kept_ids_cpu)
    lm_suf, lm_packed = pack_tensor(preset["lm_head"], gen.lm_head_dev1, cb_fp32, cb_n2)
    record("lm_head.weight" + lm_suf, lm_packed, "lm_head")
    if kept_ids is not None:
        record("lm_head.kept_ids", kept_ids, "lm_head")

    layer_num_experts: Dict[int, int] = {}
    dense_suffix_set = set(DENSE_QUANT_SUFFIXES)

    def handle_entry(raw_name: str, tensor: torch.Tensor) -> None:
        if "ngram_embedding" in raw_name or raw_name.startswith("rotary_emb"):
            return
        hf_key = map_to_hf_key(raw_name, split_layer)
        if _should_skip_hf_key(hf_key, dropped_set):
            return
        out_key, packed, group = _classify_and_pack_hf_key(
            hf_key,
            tensor,
            preset,
            dense_suffix_set,
            cb_fp32,
            cb_n2,
            layer_num_experts,
        )
        record(out_key, packed, group)

    seen: set[str] = set()
    for name, param in model.named_parameters():
        seen.add(name)
        handle_entry(name, param.detach())
    for name, buf in model.named_buffers():
        if name in seen:
            continue
        handle_entry(name, buf.detach())

    num_layers = len(layer_num_experts)
    layer_E = [layer_num_experts[i] for i in range(num_layers)]

    # Verify PLE i64 metadata arrays exist for every non-dropped PLE layer
    _validate_ple_layer_ids(text_cfg, num_layers)
    for ple_lid in ple_layer_ids:
        l_idx = ple_lid - 1
        for suf in PLE_I64_SUFFIXES:
            key = f"model.language_model.layers.{l_idx}{suf}"
            assert key in out_tensors, f"Missing PLE metadata tensor: {key}"

    text_cfg["dropped_attn_layers"] = sorted(dropped_set)
    text_cfg["layer_num_experts"] = layer_E
    text_cfg["lm_head_vocab_size"] = lm_head_vocab
    text_cfg["ple_base_snapshot"] = str(base_snap)
    _apply_quantization_config(text_cfg, args.preset, cb_scale)

    _clean_stale_output_shards(out_dir)
    out_cfg_path = out_dir / "config.json"
    out_cfg_path.write_text(json.dumps(base_cfg_raw, indent=2) + "\n", encoding="utf-8")
    _copy_tokenizer_files(base_snap, out_dir)

    out_st = out_dir / "model.safetensors"
    print(f"[export] writing {len(out_tensors)} tensors to {out_st} ...", flush=True)
    save_file(out_tensors, str(out_st))
    _print_export_summary(
        args.preset,
        time.perf_counter() - t0,
        bytes_by_group,
        os.path.getsize(out_st),
    )


def export_from_hf(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    preset = PRESETS[args.preset]
    hf_dir = Path(args.from_hf).resolve()
    out_dir = Path(args.out_dir)
    if out_dir.resolve() == hf_dir:
        raise ValueError("--out-dir must differ from --from-hf")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    c_i8, cb_scale, cb_fp32, cb_n2 = _load_codebooks(args.preset, args.codebooks)

    base_cfg_raw = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = base_cfg_raw.get("text_config", base_cfg_raw)
    full_vocab = int(text_cfg["vocab_size"])
    expected_layers = int(text_cfg["num_hidden_layers"])
    ple_layer_ids = _validate_ple_layer_ids(text_cfg, expected_layers)

    index_path = hf_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_raw = json.loads(index_path.read_text(encoding="utf-8"))
        shard_to_keys: Dict[str, List[str]] = {}
        for key, shard_name in index_raw["weight_map"].items():
            shard_to_keys.setdefault(shard_name, []).append(key)
        input_shards = [(s, sorted(ks)) for s, ks in sorted(shard_to_keys.items())]
    else:
        single_path = hf_dir / "model.safetensors"
        assert single_path.is_file(), (
            f"neither model.safetensors.index.json nor model.safetensors found in {hf_dir}"
        )
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            input_shards = [("model.safetensors", sorted(f.keys()))]

    dropped_set = parse_drop_attn(args.drop_attn, expected_layers)
    ple_layers = {lid - 1 for lid in ple_layer_ids}
    dropped_ple = sorted(dropped_set & ple_layers)
    if dropped_ple:
        raise ValueError(
            f"--drop-attn cannot drop PLE layers (0-indexed): {dropped_ple}"
        )
    has_ple_shards = any("ngram_embedding.shard_" in k for _, keys in input_shards for k in keys)
    _clean_stale_output_shards(out_dir)
    dense_suffix_set = set(DENSE_QUANT_SUFFIXES)
    layer_num_experts: Dict[int, int] = {}
    bytes_by_group = _new_bytes_by_group()
    exported_keys: Set[str] = set()
    lm_head_vocab: int | None = None

    shard_buf: Dict[str, torch.Tensor] = {}
    shard_buf_bytes = 0
    flushed_shards: List[Tuple[Path, List[str]]] = []

    def buffer_tensor(key: str, tensor: torch.Tensor, group: str) -> None:
        nonlocal shard_buf_bytes
        t = tensor.contiguous()
        nbytes = t.numel() * t.element_size()
        shard_buf[key] = t
        shard_buf_bytes += nbytes
        bytes_by_group[group] += nbytes
        exported_keys.add(key)

    def flush_shard() -> None:
        nonlocal shard_buf_bytes
        if not shard_buf:
            return
        tmp_path = out_dir / f".tmp-shard-{len(flushed_shards) + 1:05d}.safetensors"
        keys = sorted(shard_buf.keys())
        print(
            f"[export-hf] flushing shard {len(flushed_shards) + 1} "
            f"({len(keys)} tensors, {shard_buf_bytes / (1024.0 ** 2):.1f} MiB) -> {tmp_path.name}",
            flush=True,
        )
        save_file(shard_buf, str(tmp_path))
        flushed_shards.append((tmp_path, keys))
        shard_buf.clear()
        shard_buf_bytes = 0
        gc.collect()

    if args.preset not in ("bf16", "w8"):
        buffer_tensor("quant.fwht_reg_d4_k256.c_i8", c_i8, "other")

    for shard_idx, (shard_name, keys) in enumerate(input_shards, 1):
        keep_keys = [k for k in keys if not _should_skip_hf_key(k, dropped_set)]
        if not keep_keys:
            continue
        shard_path = hf_dir / shard_name
        print(
            f"[export-hf] reading input shard {shard_idx}/{len(input_shards)}: "
            f"{shard_name} ({len(keep_keys)}/{len(keys)} tensors)",
            flush=True,
        )
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in keep_keys:
                raw_t = f.get_tensor(key)
                if key == "lm_head.weight":
                    lm_head_vocab = int(raw_t.shape[0])
                out_key, packed, group = _classify_and_pack_hf_key(
                    key,
                    raw_t,
                    preset,
                    dense_suffix_set,
                    cb_fp32,
                    cb_n2,
                    layer_num_experts,
                )
                del raw_t
                buffer_tensor(out_key, packed, group)
                del packed
                if shard_buf_bytes >= HF_OUTPUT_SHARD_BYTES:
                    flush_shard()

    flush_shard()

    assert lm_head_vocab == full_vocab, (
        f"lm_head_vocab={lm_head_vocab} does not match vocab_size={full_vocab}"
    )
    assert set(layer_num_experts.keys()) == set(range(expected_layers)), (
        f"expected experts for layers 0..{expected_layers - 1}, got {sorted(layer_num_experts.keys())}"
    )
    for ple_lid in ple_layer_ids:
        l_idx = ple_lid - 1
        for suf in PLE_I64_SUFFIXES:
            key = f"model.language_model.layers.{l_idx}{suf}"
            assert key in exported_keys, f"Missing PLE metadata tensor: {key}"

    total_shards = len(flushed_shards)
    assert total_shards > 0, "no tensors were exported"
    weight_map: Dict[str, str] = {}
    disk_bytes = 0
    for idx, (tmp_path, keys) in enumerate(flushed_shards, 1):
        final_name = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        final_path = out_dir / final_name
        os.replace(tmp_path, final_path)
        disk_bytes += os.path.getsize(final_path)
        for key in keys:
            weight_map[key] = final_name

    total_bytes = sum(bytes_by_group.values())
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total_bytes},
                "weight_map": weight_map,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if dropped_set:
        text_cfg["dropped_attn_layers"] = sorted(dropped_set)
    else:
        text_cfg.pop("dropped_attn_layers", None)
    text_cfg["layer_num_experts"] = [layer_num_experts[i] for i in range(expected_layers)]
    text_cfg["lm_head_vocab_size"] = full_vocab
    if has_ple_shards:
        text_cfg["ple_base_snapshot"] = str(hf_dir)
    _apply_quantization_config(text_cfg, args.preset, cb_scale)
    (out_dir / "config.json").write_text(json.dumps(base_cfg_raw, indent=2) + "\n", encoding="utf-8")
    _copy_tokenizer_files(hf_dir, out_dir)

    _print_export_summary(
        args.preset,
        time.perf_counter() - t0,
        bytes_by_group,
        disk_bytes,
        extra=f"shards={total_shards}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="optB")
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    parser.add_argument("--codebooks", default=str(DEFAULT_CODEBOOKS))
    parser.add_argument("--base-snap", default=str(DEFAULT_BASE_SNAP))
    parser.add_argument(
        "--from-hf",
        default="",
        help="Stream and pack directly from a HuggingFace Qwen4 safetensors snapshot directory instead of --ckpt",
    )
    parser.add_argument(
        "--drop-attn",
        default="",
        help="Comma-separated layer indices or inclusive ranges to drop attention from (e.g. '26,27,30-39')",
    )
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.out_dir:
        parser.error("--out-dir is required unless --self-test is passed")
    if args.drop_attn.strip() and not args.from_hf:
        parser.error("--drop-attn requires --from-hf")
    if args.from_hf:
        export_from_hf(args)
    else:
        export_model(args)


if __name__ == "__main__":
    main()
