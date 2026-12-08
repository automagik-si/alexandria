#!/usr/bin/env python3
"""Ingest the compiled Alexandria Brain knowledge pack into a Brain v3 endpoint.

Zero secrets on the command line: reads the Bearer token strictly from
--token-file (mode 0400/0600) or the ALEXANDRIA_BRAIN_TOKEN environment var.
Supports --dry-run to validate payloads and print the exact sync plan.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_alexandria_brain_pack import REPO_ROOT, build_pack  # noqa: E402


def _validate_url(raw: str) -> str:
    parsed = urllib.parse.urlparse(raw.strip())
    if parsed.username or parsed.password:
        raise ValueError("Brain URL must not embed credentials")
    if parsed.scheme == "https":
        return raw.strip().rstrip("/")
    if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost"):
        return raw.strip().rstrip("/")
    raise ValueError("Brain URL must use https:// (or loopback http://127.0.0.1 for local tests)")


def _read_token(token_file: Path | None) -> str:
    if token_file is not None:
        return token_file.read_text(encoding="utf-8").strip()
    return os.environ.get("ALEXANDRIA_BRAIN_TOKEN", "").strip()


def _post_doc(endpoint: str, token: str, payload: dict[str, Any], timeout_s: float) -> tuple[int, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, resp.read(2048).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read(2048).decode("utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync public Alexandria knowledge pack into alexandria-brain.")
    parser.add_argument("--brain-url", help="Base URL of alexandria-brain (e.g. https://brain-alexandria.automagik.si)")
    parser.add_argument("--ingest-path", default="/v1/documents", help="Relative HTTP ingest path (default: /v1/documents)")
    parser.add_argument("--token-file", type=Path, help="Path to Bearer token file (never pass tokens as CLI flags)")
    parser.add_argument("--timeout", type=float, default=20.0, help="Per-document HTTP timeout in seconds")
    parser.add_argument("--dry-run", action="store_true", help="Compile, privacy-scan, and validate without network I/O")
    args = parser.parse_args(argv)

    docs, manifest = build_pack(REPO_ROOT)
    if args.dry_run:
        print(json.dumps({
            "mode": "dry-run",
            "document_count": manifest["document_count"],
            "total_bytes": manifest["total_bytes"],
            "bundle_sha256": manifest["bundle_sha256"],
            "categories": manifest["categories"],
        }, indent=2))
        return 0

    if not args.brain_url:
        print("error: --brain-url is required unless --dry-run is set", file=sys.stderr)
        return 2

    base = _validate_url(args.brain_url)
    ingest_path = "/" + args.ingest_path.lstrip("/")
    endpoint = f"{base}{ingest_path}"
    token = _read_token(args.token_file)
    if not token:
        print("error: Bearer token required via --token-file or ALEXANDRIA_BRAIN_TOKEN", file=sys.stderr)
        return 2

    ok = 0
    failed = 0
    for doc in docs:
        status, reply = _post_doc(endpoint, token, doc, args.timeout)
        if 200 <= status < 300:
            ok += 1
        else:
            failed += 1
            print(f"FAIL {doc['id']} -> HTTP {status}: {reply[:160]}", file=sys.stderr)

    print(json.dumps({
        "mode": "live",
        "endpoint": endpoint,
        "bundle_sha256": manifest["bundle_sha256"],
        "ingested": ok,
        "failed": failed,
    }, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
