#!/usr/bin/env python3
"""Idempotent SM80 (Ampere: A100, CMP 170HX) & SM89 (Ada Lovelace) patch applier for SGLang Qwen4 (PR #55182+).

Applies four surgical, reversible patches (with .orig backups):
  1. qwen_sparse_attn_backend.py: Route SM < 9.0 without flash_attn (or
     SGLANG_QSA_TRITON_PACKED=1) to sparse_gqa_packed_decode_triton instead of
     CuTe DSL FA4 (which fails MLIR lowering on SM80/SM89).
  2. dflash_worker_v2.py: Allow SGLANG_DFLASH_DRAFT_CG_MIN_GB (default 1.0) to
     override the hardcoded 1.0 GB gate that disables DFlash2 draft CUDA graphs.
  3. eagle_worker_v2.py: Always share target embed_tokens/lm_head before KV pool
     sizing so MTP frees ~0.96 GB/GPU before KV allocation.
  4. qwen4_exp.py: Decode FP8 E4M3FN PLE embeddings via bit-exact uint8->fp32
     bit-math in Triton so Ampere SM80 (A100 / CMP 170HX, which lack hardware
     tl.float8e4nv) runs Qwen4-35B-A3B-NVFP4 cleanly at full Marlin W4A16 speed.

Usage:
  python3 apply_patches.py --sglang-src /path/to/sglang/python
  python3 apply_patches.py --sglang-src /path/to/sglang/python --check
  python3 apply_patches.py --sglang-src /path/to/sglang/python --revert
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PATCHES = [
    (
        "sglang/srt/layers/attention/qwen_sparse_attn_backend.py",
        "        if is_hip():",
        """        import os as _os
        _use_triton_packed = is_hip() or _os.environ.get("SGLANG_QSA_TRITON_PACKED", "0") == "1"
        if not _use_triton_packed and torch.cuda.is_available() and torch.cuda.get_device_capability() < (9, 0):
            try:
                import flash_attn  # noqa: F401
            except ImportError:
                _use_triton_packed = True
        if _use_triton_packed:""",
        "SGLANG_QSA_TRITON_PACKED",
    ),
    (
        "sglang/srt/speculative/dflash_worker_v2.py",
        "                if available_mem < 1.0:",
        '                _min_draft_cg_gb = float(os.environ.get("SGLANG_DFLASH_DRAFT_CG_MIN_GB", "1.0"))\n                if available_mem < _min_draft_cg_gb:',
        "SGLANG_DFLASH_DRAFT_CG_MIN_GB",
    ),
    (
        "sglang/srt/speculative/eagle_worker_v2.py",
        "        if envs.SGLANG_ENABLE_EMBED_REPLICATION.get():",
        "        if True:  # Free duplicate draft embed/lm_head before KV pool sizing",
        "# Free duplicate draft embed/lm_head before KV pool sizing",
    ),
    (
        "sglang/srt/models/qwen4_exp.py",
        """    if is_fp8:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    else:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    values = tl.load(
        weight_ptr + local_idx * embedding_dim + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.bfloat16)""",
        """    if is_fp8:
        # SM80-compatible bit-exact IEEE float8_e4m3fn -> bf16 decode
        u8_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
        b = tl.load(
            u8_ptr + local_idx * embedding_dim + offsets,
            mask=mask,
            other=0,
        ).to(tl.uint32)
        sign = (b & 0x80) << 24
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        norm_bits = sign | ((exp + 120) << 23) | (mant << 20)
        norm_val = norm_bits.to(tl.float32, bitcast=True)
        sign_f = tl.where((b & 0x80) != 0, -1.0, 1.0)
        sub_val = sign_f * mant.to(tl.float32) * (1.0 / 512.0)
        values = tl.where(exp == 0, sub_val, norm_val).to(tl.bfloat16)
    else:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        values = tl.load(
            weight_ptr + local_idx * embedding_dim + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.bfloat16)""",
        "SM80-compatible bit-exact IEEE float8_e4m3fn",
    ),
]


def resolve_root(path_str: str) -> Path:
    p = Path(path_str).expanduser().resolve()
    if (p / "sglang").is_dir():
        return p
    if (p / "python" / "sglang").is_dir():
        return p / "python"
    for candidate in p.glob("lib/python*/site-packages"):
        if (candidate / "sglang").is_dir():
            return candidate
    raise SystemExit(f"Could not locate sglang package under: {p}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply/check/revert SM89 SGLang Qwen4 patches.")
    ap.add_argument("--sglang-src", required=True, help="Path to SGLang repo, python/ dir, or venv.")
    ap.add_argument("--check", action="store_true", help="Check patch status without modifying files.")
    ap.add_argument("--revert", action="store_true", help="Restore .orig backups.")
    args = ap.parse_args()

    root = resolve_root(args.sglang_src)
    missing = 0

    for rel, old, new, marker in PATCHES:
        target = root / rel
        backup = Path(str(target) + ".orig")
        if not target.is_file():
            print(f"[MISS] {target} not found", file=sys.stderr)
            return 2

        if args.revert:
            if backup.is_file():
                shutil.copy2(backup, target)
                print(f"[REVERTED] {rel}")
            else:
                print(f"[SKIP] {rel} (no .orig backup)")
            continue

        txt = target.read_text(encoding="utf-8")
        if marker in txt:
            print(f"[OK] {rel} (already patched)")
            continue
        if args.check:
            print(f"[PENDING] {rel}")
            missing += 1
            continue
        if old not in txt:
            print(f"[FAIL] Expected target snippet not found in {rel}", file=sys.stderr)
            return 1
        if not backup.exists():
            shutil.copy2(target, backup)
        target.write_text(txt.replace(old, new, 1), encoding="utf-8")
        print(f"[PATCHED] {rel} (backup: {backup.name})")

    if args.check and missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
