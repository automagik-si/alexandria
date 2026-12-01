#!/usr/bin/env python3
"""Idempotent applier/checker/reverter for the 6 minimal SM89 vLLM/Triton patches.

Creates `.py.orig` backups beside every modified file before patching and skips
files that already contain the patch marker.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PATCH_FILE = HERE / "sm89-inkling2.patch"

TARGETS = (
    ("vllm/models/inkling2/quant_config.py", "return 89"),
    ("triton/language/extra/cuda/gdc.py", "_NO_PDL = os.environ.get(\"TRITON_NO_PDL\") == \"1\""),
    ("triton/backends/nvidia/compiler.py", 'args["launch_pdl"] = False'),
    ("vllm/models/inkling2/nvidia/vision.py", "version = 3 if current_platform.is_device_capability_family(90) else 2"),
    ("vllm/models/inkling2/nvidia/ops/conv_mix.py", "current_platform.is_device_capability_family(100)"),
    ("vllm/models/inkling/nvidia/sconv_swa_attn.py", "class _ConvTailManager"),
)


def find_site_packages(venv: Path) -> Path:
    matches = sorted(venv.glob("lib/python*/site-packages"))
    if not matches:
        raise FileNotFoundError(f"no site-packages found under {venv}")
    return matches[0]


def check_status(site_packages: Path) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for rel, marker in TARGETS:
        path = site_packages / rel
        if not path.exists():
            missing.append(f"{rel} (missing file)")
            continue
        if marker not in path.read_text(encoding="utf-8", errors="replace"):
            missing.append(rel)
    return (len(missing) == 0), missing


def apply_patches(site_packages: Path) -> int:
    ok, missing = check_status(site_packages)
    if ok:
        print("All 6 SM89 patches are already present.")
        return 0
    for rel, _ in TARGETS:
        src = site_packages / rel
        bak = src.with_suffix(".py.orig")
        if src.exists() and not bak.exists():
            shutil.copy2(src, bak)
    res = subprocess.run(
        ["patch", "-p1", "--forward", "--batch", "-d", str(site_packages), "-i", str(PATCH_FILE)],
        capture_output=True,
        text=True,
    )
    ok_after, missing_after = check_status(site_packages)
    if ok_after:
        print("Applied SM89 patches cleanly (backups saved as .py.orig).")
        return 0
    print(res.stdout)
    print(res.stderr, file=sys.stderr)
    print(f"Patches still missing: {missing_after}", file=sys.stderr)
    return 1


def revert_patches(site_packages: Path) -> int:
    restored = 0
    for rel, _ in TARGETS:
        src = site_packages / rel
        bak = src.with_suffix(".py.orig")
        if bak.exists():
            shutil.copy2(bak, src)
            restored += 1
    print(f"Restored {restored} files from .py.orig backups.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, required=True, help="Path to vLLM virtualenv")
    parser.add_argument("--check", action="store_true", help="Only verify whether all 6 patches are present")
    parser.add_argument("--revert", action="store_true", help="Restore original files from .py.orig backups")
    args = parser.parse_args()
    sp = find_site_packages(args.venv)
    if args.check:
        ok, missing = check_status(sp)
        if ok:
            print(f"OK: all 6 SM89 patches present in {sp}")
            return 0
        print(f"MISSING in {sp}: {missing}", file=sys.stderr)
        return 1
    if args.revert:
        return revert_patches(sp)
    return apply_patches(sp)


if __name__ == "__main__":
    sys.exit(main())
