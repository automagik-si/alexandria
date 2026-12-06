#!/usr/bin/env python3
"""Anti-Erasure Cryptographic Manifest Generator & Verifier (`scrolls-manifest.sha256.json`).

Computes deterministic SHA-256 digests and byte sizes for Alexandria's core license/manifesto
documents, `llms.txt`, `scrolls.json`, and every scroll registered in `scrolls.json`, so any
public mirror, fork, or offline archive can verify integrity independently.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "scrolls-manifest.sha256.json"
CORE_FILES = [
    "LICENSE",
    "LICENSE-DATA",
    "MANIFESTO-LINK.md",
    "README.md",
    "llms.txt",
    "scrolls.json",
]


def sha256_file(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def build_manifest(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    scrolls_doc = json.loads((repo_root / "scrolls.json").read_text(encoding="utf-8"))
    paths: list[str] = list(CORE_FILES)
    seen: set[str] = set(paths)
    for entry in scrolls_doc.get("scrolls", []):
        rel = str(entry["path"])
        if rel not in seen:
            seen.add(rel)
            paths.append(rel)

    files: list[dict[str, Any]] = []
    for rel in sorted(paths):
        full = repo_root / rel
        if not full.is_file():
            raise FileNotFoundError(f"Manifest target missing on disk: {rel}")
        digest, size = sha256_file(full)
        files.append({"path": rel, "sha256": digest, "bytes": size})

    root_material = "\n".join(f"{f['sha256']}  {f['path']}" for f in files).encode("utf-8")
    bundle_sha256 = hashlib.sha256(root_material).hexdigest()

    return {
        "schema_version": "1.0",
        "canonical_repo": scrolls_doc.get("canonical_repo", "https://github.com/automagik-si/alexandria"),
        "license_code": scrolls_doc.get("license_code", "Apache-2.0"),
        "license_scrolls": scrolls_doc.get("license_scrolls", "CC-BY-4.0"),
        "manifesto_sha256": (scrolls_doc.get("manifesto") or {}).get("sha256"),
        "file_count": len(files),
        "bundle_sha256": bundle_sha256,
        "files": files,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="Verify committed manifest matches files on disk")
    args = ap.parse_args()

    manifest = build_manifest()
    rendered = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"

    if args.check:
        if not args.out.is_file():
            raise SystemExit(f"STALE: missing {args.out}")
        existing = args.out.read_text(encoding="utf-8")
        if existing != rendered:
            raise SystemExit(
                f"STALE: {args.out} does not match current files on disk. "
                "Re-run `PYTHONDONTWRITEBYTECODE=1 python3 scripts/generate_manifest.py`."
            )
        print(
            f"OK {args.out} verified ({manifest['file_count']} files, bundle_sha256={manifest['bundle_sha256'][:16]}...)"
        )
        return 0

    args.out.write_text(rendered, encoding="utf-8")
    print(
        f"Wrote {args.out} ({manifest['file_count']} files, bundle_sha256={manifest['bundle_sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
