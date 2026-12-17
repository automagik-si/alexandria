#!/usr/bin/env python3
"""Fail-closed public repository privacy scanner for Alexandria.

Scans all git-tracked and non-ignored working-tree text files for:
- Tailscale CGNAT IPs (100.64.0.0/10) and private LAN IPs (10.201.x.x)
- Local machine home directory paths (/home/<user>, /Users/<user>)
- Agent harness internals (.herdr)
- Private API keys / tokens / PEM blocks
- Non-synthetic email addresses (excluding RFC 2606 example.* and known public repo metadata)
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".ico",
    ".pdf",
    ".pyc",
    ".pyo",
    ".whl",
    ".tar",
    ".gz",
    ".zip",
}

ALLOWLIST_TEST_LITERALS = {
    "sk-testsecret1234567890",
    "sk-alex-vm-test000000000000000000000000000000000000000",
    "pessoa@example.org",
}

ALLOWLIST_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "users.noreply.github.com",
    "automagik.si",
    "weunfold.ai",
}

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("local_home_path", re.compile(r"(?:/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+)")),
    ("herdr_internal", re.compile(r"\.herdr\b")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("sk_token", re.compile(r"\bsk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{16,}\b")),
    ("tailscale_authkey", re.compile(r"\btskey-[A-Za-z0-9-]{16,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
]

IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")

HASH_SALT = "alexandria-privacy-v1:"
# Salted SHA-256 prefixes (24 hex chars) of private personal names, private host aliases,
# and private tenant/project identifiers so public scanner code never stores private strings in cleartext.
HASHED_BLOCKLIST: dict[str, str] = {
    "01a9c5254f4f571cc84ba302": "private_personal_name",
    "cee1db1d7a33b3affcc3c014": "private_host_alias",
    "77765396156670ca2cdef410": "private_host_alias",
    "b9a3fc9fb45842cd4d43578c": "private_host_alias",
    "1852b507208dbae5c603df91": "private_host_alias",
    "dcbc88941200f541643f02a2": "private_host_slug",
    "5670fa2cfc27cb0cc5f6cbd0": "private_host_slug",
    "fd51bf8c845192a74f5fb62e": "private_tenant_id",
    "e9f2376a2ba1931b9e6faf8e": "private_tenant_id",
    "82987eb0666648beab223ec1": "private_tenant_id",
    "b59de10f30b0c2c20a496cd7": "private_tenant_id",
    "6abf32bbbcc10a3c3379b7b7": "private_tenant_id",
    "5d56bfbeb91d7416f89a0851": "private_tenant_id",
}


def _digest(token: str) -> str:
    return hashlib.sha256((HASH_SALT + token.lower()).encode("utf-8")).hexdigest()[:24]


def _load_local_blocklist(repo_root: Path) -> list[str]:
    candidates = []
    env_path = os.environ.get("ALEX_PRIVACY_BLOCKLIST", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(repo_root / ".git" / "privacy-blocklist")
    terms: list[str] = []
    for p in candidates:
        if p.is_file():
            for raw in p.read_text(encoding="utf-8").splitlines():
                t = raw.strip().lower()
                if t and not t.startswith("#"):
                    terms.append(t)
    return terms

TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")
PRIVATE_LAN_NETS = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
]
SAFE_DOC_IPS = {
    "0.0.0.0",
    "127.0.0.1",
    "127.0.0.2",
    "255.255.255.255",
}


def list_candidate_files(repo_root: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=repo_root,
        capture_output=True,
        check=True,
    )
    out: list[Path] = []
    for raw in proc.stdout.split(b"\x00"):
        if not raw:
            continue
        rel = raw.decode("utf-8", errors="replace")
        p = repo_root / rel
        if not p.is_file():
            continue
        if p.suffix.lower() in SKIP_EXTENSIONS:
            continue
        if "__pycache__" in p.parts:
            continue
        out.append(p)
    return out


def scan_file(path: Path, repo_root: Path, local_terms: list[str] | None = None) -> list[str]:
    findings: list[str] = []
    rel = path.relative_to(repo_root).as_posix()
    # Skip scanning this scanner script's own regex patterns
    if rel == "scripts/privacy-check.py":
        return findings

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return findings

    for line_no, line in enumerate(text.splitlines(), start=1):
        for label, pattern in FORBIDDEN_PATTERNS:
            for match in pattern.finditer(line):
                val = match.group(0)
                if val in ALLOWLIST_TEST_LITERALS:
                    continue
                # Ignore generic doc placeholder like /home/user or /path/to
                if label == "local_home_path" and val in ("/home/user", "/Users/user"):
                    continue
                findings.append(f"{rel}:{line_no}: [{label}] matched '{val}'")

        # Check hashed private names, host aliases, and tenant IDs
        # (full compound tokens, camelCase/letter-digit splits, sub-tokens, and adjacent pairs)
        for match in TOKEN_RE.finditer(line):
            raw = match.group(0)
            raw_tok = raw.lower()
            normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw)
            normalized = re.sub(r"([a-z])([0-9])", r"\1_\2", normalized.lower())
            candidates_tok = {raw_tok, normalized}
            for variant in (raw_tok, normalized):
                parts = [p for p in re.split(r"[-_]", variant) if p]
                if len(parts) > 1:
                    candidates_tok.update(parts)
                    for i in range(len(parts) - 1):
                        candidates_tok.add(f"{parts[i]}-{parts[i+1]}")
                        candidates_tok.add(f"{parts[i]}_{parts[i+1]}")
                    for i in range(len(parts) - 2):
                        candidates_tok.add(f"{parts[i]}-{parts[i+1]}-{parts[i+2]}")
            for tok in candidates_tok:
                cat = HASHED_BLOCKLIST.get(_digest(tok))
                if cat:
                    findings.append(f"{rel}:{line_no}: [{cat}] matched blocked private token")
                    break

        if local_terms:
            lowered = line.lower()
            for term in local_terms:
                if term in lowered:
                    findings.append(f"{rel}:{line_no}: [local_blocklist] matched blocked term")

        for match in IPV4_RE.finditer(line):
            raw_ip = match.group(0)
            if raw_ip in SAFE_DOC_IPS:
                continue
            try:
                ip = ipaddress.ip_address(raw_ip)
            except ValueError:
                continue
            if ip in TAILSCALE_CGNAT:
                findings.append(f"{rel}:{line_no}: [tailscale_ip] matched '{raw_ip}'")
            elif any(ip in net for net in PRIVATE_LAN_NETS):
                # Allow RFC 5737 / obvious doc placeholders only if explicitly 10.0.0.x? No — fail closed.
                findings.append(f"{rel}:{line_no}: [private_lan_ip] matched '{raw_ip}'")

        for match in EMAIL_RE.finditer(line):
            email = match.group(0)
            if email in ALLOWLIST_TEST_LITERALS:
                continue
            domain = email.rsplit("@", 1)[1].lower()
            if domain in ALLOWLIST_EMAIL_DOMAINS:
                continue
            findings.append(f"{rel}:{line_no}: [email] matched '{email}'")

    return findings


def main() -> int:
    files = list_candidate_files(REPO_ROOT)
    local_terms = _load_local_blocklist(REPO_ROOT)
    all_findings: list[str] = []
    for path in files:
        all_findings.extend(scan_file(path, REPO_ROOT, local_terms=local_terms))

    if all_findings:
        print(f"PRIVACY CHECK FAILED ({len(all_findings)} findings):", file=sys.stderr)
        for item in all_findings:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(f"PRIVACY CHECK PASS ({len(files)} files scanned, 0 findings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
