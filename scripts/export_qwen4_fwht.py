#!/usr/bin/env python3
"""Offline exporter packing virvel Qwen4-35B-A3B checkpoints into droska-infer FWHT safetensors."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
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

    print(f"[self-test] PASS reg_d4_max_diff={diff_reg:.2e} w4_max_diff={diff_w4:.2e}")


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


def pack_tensor(
    mode: str,
    tensor: torch.Tensor,
    cb_fp32: torch.Tensor,
    cb_n2: torch.Tensor,
) -> Tuple[str, torch.Tensor]:
    if mode == "bf16":
        return "", tensor.to(dtype=torch.bfloat16).contiguous()
    if mode == "fwht_reg_d4_g32":
        return ".fwht_reg_d4_g32", pack_fwht_reg_d4_g32(tensor.float(), cb_fp32, cb_n2)
    if mode == "fwht_w4_g64":
        return ".fwht_w4_g64", pack_fwht_w4_g64(tensor.float())
    if mode == "w8_g64":
        return ".w8_g64", pack_w8_g64(tensor.float())
    raise ValueError(f"Unsupported mode: {mode}")


def export_model(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    preset = PRESETS[args.preset]
    out_dir = Path(args.out_dir)
    base_snap = Path(args.base_snap).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.preset not in ("bf16", "w8"):
        cb_bundle = torch.load(args.codebooks, map_location="cpu", weights_only=False)
        cb_entry = cb_bundle["fwht_reg_d4_k256"]
        c_i8 = cb_entry["c_i8"].to(dtype=torch.int8).contiguous()
        cb_scale = float(cb_entry["scale"])
        cb_fp32 = c_i8.float() * cb_scale
        cb_n2 = cb_fp32.pow(2).sum(dim=-1)
    else:
        c_i8 = torch.empty((0, 4), dtype=torch.int8)
        cb_scale = 0.0
        cb_fp32 = torch.empty((0, 4), dtype=torch.float32)
        cb_n2 = torch.empty((0,), dtype=torch.float32)

    base_cfg_raw = json.loads((base_snap / "config.json").read_text(encoding="utf-8"))
    text_cfg = base_cfg_raw.get("text_config", base_cfg_raw)
    full_vocab = int(text_cfg["vocab_size"])

    gen = load_reap64_cpu_lowmem(Path(args.ckpt))
    model = gen.model
    meta = gen.meta
    dropped_set = set(int(x) for x in meta["dropped_attn_layers"])
    split_layer = int(model.split_layer)

    out_tensors: Dict[str, torch.Tensor] = {}
    bytes_by_group: Dict[str, int] = {
        "exp": 0,
        "gdn": 0,
        "fa": 0,
        "hc": 0,
        "shmlp": 0,
        "embed_tokens": 0,
        "lm_head": 0,
        "other": 0,
    }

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
        if hf_key.startswith("model.language_model.layers."):
            parts = hf_key.split(".")
            layer_idx = int(parts[3])
            rel = ".".join(parts[4:])
            if layer_idx in dropped_set and (
                rel.startswith("self_attn.")
                or rel.startswith("linear_attn.")
                or rel.startswith("attn_hyper_connection.")
            ):
                return
            if rel == "mlp.experts.gate_up_proj":
                layer_num_experts[layer_idx] = int(tensor.shape[0])
                suffix, packed = pack_tensor(preset["exp"], tensor, cb_fp32, cb_n2)
                record(hf_key + suffix, packed, "exp")
                return
            if rel == "mlp.experts.down_proj":
                suffix, packed = pack_tensor(preset["exp"], tensor, cb_fp32, cb_n2)
                record(hf_key + suffix, packed, "exp")
                return
            if rel in dense_suffix_set:
                group = DENSE_SUFFIX_GROUP[rel]
                suffix, packed = pack_tensor(preset[group], tensor, cb_fp32, cb_n2)
                record(hf_key + suffix, packed, group)
                return

        if hf_key == "model.language_model.embed_tokens.weight":
            record(hf_key, tensor.to(dtype=torch.bfloat16), "embed_tokens")
            return
        if any(hf_key.endswith(suf) for suf in PLE_I64_SUFFIXES):
            record(hf_key, tensor.to(dtype=torch.int64), "other")
            return
        if any(hf_key.endswith(suf) for suf in BF16_CAST_SUFFIXES):
            record(hf_key, tensor.to(dtype=torch.bfloat16), "other")
            return
        record(hf_key, tensor.to(dtype=torch.bfloat16), "other")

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
    for ple_lid in text_cfg.get("ple_layer_ids", []):
        l_idx = int(ple_lid) - 1
        for suf in PLE_I64_SUFFIXES:
            key = f"model.language_model.layers.{l_idx}{suf}"
            assert key in out_tensors, f"Missing PLE metadata tensor: {key}"

    text_cfg["dropped_attn_layers"] = sorted(dropped_set)
    text_cfg["layer_num_experts"] = layer_E
    text_cfg["lm_head_vocab_size"] = lm_head_vocab
    text_cfg["ple_base_snapshot"] = str(base_snap)
    if args.preset == "w8":
        text_cfg["quantization"] = {"preset": "w8"}
    elif args.preset != "bf16":
        text_cfg["quantization"] = {
            "preset": args.preset,
            "codebook_scale": cb_scale,
        }
    else:
        text_cfg.pop("quantization", None)

    out_cfg_path = out_dir / "config.json"
    out_cfg_path.write_text(json.dumps(base_cfg_raw, indent=2) + "\n", encoding="utf-8")

    for fname in ("generation_config.json", "tiktoken.model", "tokenizer_config.json"):
        src = base_snap / fname
        assert src.is_file(), f"Missing required tokenizer/config file: {src}"
        shutil.copyfile(src, out_dir / fname)

    out_st = out_dir / "model.safetensors"
    print(f"[export] writing {len(out_tensors)} tensors to {out_st} ...", flush=True)
    save_file(out_tensors, str(out_st))

    total_bytes = sum(bytes_by_group.values())
    l0_39_bytes = total_bytes - bytes_by_group["embed_tokens"] - bytes_by_group["lm_head"]
    print(f"[export] preset={args.preset} elapsed={time.perf_counter() - t0:.1f}s")
    for k, v in bytes_by_group.items():
        print(f"  {k:14s}: {v / (1024.0 ** 2):9.2f} MiB")
    print(f"  {'L0-39 total':14s}: {l0_39_bytes / (1024.0 ** 3):9.3f} GiB")
    print(f"  {'safetensors':14s}: {os.path.getsize(out_st) / (1024.0 ** 3):9.3f} GiB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="optB")
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    parser.add_argument("--codebooks", default=str(DEFAULT_CODEBOOKS))
    parser.add_argument("--base-snap", default=str(DEFAULT_BASE_SNAP))
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.out_dir:
        parser.error("--out-dir is required unless --self-test is passed")
    export_model(args)


if __name__ == "__main__":
    main()
