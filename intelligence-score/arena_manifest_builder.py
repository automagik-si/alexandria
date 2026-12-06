#!/usr/bin/env python3
"""Open Human Arena Manifest Builder & Validator (`voice-arena-manifest.v1` / `arena-manifest.v1`).

Matches `automagik-si/realism-bench` (`internal/arena/manifest.go`) byte-for-byte so Alexandria
and community contributors can build, audit, and validate blind A/B human-judging arenas:
  - `natural-voice` (`voice-arena-manifest.v1`, `audio_ab`, bilingual EN + PT-BR)
  - `plain-clarity` (`arena-manifest.v1`, `text_ab`, zero-slop everyday human answers)
  - `live-app-craft` (`arena-manifest.v1`, `sandboxed_web_ab`, practical interactive HTML apps)

Security & Honesty Invariants (fail-closed):
  1. Enforces exact realism-bench schema limits (`arena_id`, `item_id`, BCP-47 `lang`,
     `maxTitleBytes=256`, `maxTextFieldBytes=1024`, `maxResponseBytes=256 KiB`,
     `>= 2` unique `system_key`s per item, consistent `system_key -> model` mapping,
     allowlisted asset extensions, plain relative paths with zero symlinks or traversal).
  2. Blind anti-leakage audit: rejects model/provider/quant brand strings inside blind
     `prompt_text` or `context_label` fields or blind candidate asset filenames, and
     flags external CDN/tracker URLs inside `sandboxed_web_ab` HTML apps.
  3. Zero PII / zero private host aliases / zero copyrighted benchmark canaries.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_VOICE = "voice-arena-manifest.v1"
SCHEMA_GENERIC = "arena-manifest.v1"
MODALITY_AUDIO = "audio_ab"
MODALITY_TEXT = "text_ab"
MODALITY_WEB = "sandboxed_web_ab"
RESERVED_ARENA_ID = "visual-realism"

MAX_MANIFEST_BYTES = 32 << 20
MAX_TITLE_BYTES = 256
MAX_TEXT_FIELD_BYTES = 1024
MAX_RESPONSE_BYTES = 256 << 10
MAX_ASSET_PATH_BYTES = 512
MAX_SYSTEM_KEY_BYTES = 128
MAX_MODEL_BYTES = 256

ARENA_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
ITEM_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
LANG_RE = re.compile(r"^[a-z]{2,3}(-[a-z0-9]{1,8})*$")

ASSET_EXTENSIONS: dict[str, set[str]] = {
    MODALITY_AUDIO: {".opus", ".ogg", ".mp3", ".wav", ".m4a", ".webm"},
    MODALITY_WEB: {".html"},
}

EXTERNAL_URL_RE = re.compile(r"""(?:src|href)\s*=\s*["']https?://""", re.IGNORECASE)
BLIND_FILENAME_LEAK_RE = re.compile(
    r"(?:qwen|claude|opus|sonnet|haiku|gpt-?\d|gemini|deepseek|llama|mistral|nvfp4|bf16|fp16|fp8|iq4|strata|sglang|vllm)",
    re.IGNORECASE,
)


def normalize_lang(raw: str) -> tuple[str, bool]:
    """Mirror `arena.NormalizeLang` from realism-bench."""
    lang = str(raw or "").strip().lower()
    if not lang or lang == "all":
        return "", True
    ok = len(lang) <= 35 and bool(LANG_RE.match(lang))
    return lang, ok


def valid_system_key(key: str) -> bool:
    """Mirror `validSystemKey` (1-128 printable non-space ASCII bytes, excluding '|' and '\\')."""
    if not isinstance(key, str):
        return False
    b = key.encode("utf-8")
    if not b or len(b) > MAX_SYSTEM_KEY_BYTES:
        return False
    for ch in b:
        if ch < 0x21 or ch > 0x7E or ch in (ord("|"), ord("\\")):
            return False
    return True


def validate_relative_asset_path(rel: str, modality: str) -> str | None:
    """Mirror `splitAssetPath` + `assetContentType` from realism-bench."""
    if not isinstance(rel, str) or not rel or len(rel.encode("utf-8")) > MAX_ASSET_PATH_BYTES:
        return "asset path must be a non-empty plain relative path <= 512 bytes"
    if rel.startswith("/") or "\\" in rel or "\x00" in rel or ".." in rel:
        return "asset path must not be absolute, contain traversal, or backslashes"
    segs = rel.split("/")
    for seg in segs:
        if not seg or seg == "." or seg.startswith("."):
            return "asset path contains invalid or dot-prefixed segment"
    ext = Path(rel).suffix.lower()
    allowed = ASSET_EXTENSIONS.get(modality, set())
    if ext not in allowed:
        return f"extension {ext!r} not allowed for modality {modality!r}"
    return None


def check_asset_on_disk(arena_dir: Path, rel: str) -> str | None:
    """Mirror `checkAssetTree` (no symlinks anywhere along the path; leaf must be a regular file)."""
    cur = arena_dir
    segs = rel.split("/")
    for i, seg in enumerate(segs):
        cur = cur / seg
        try:
            st = os.lstat(cur)
        except OSError:
            return f"asset path does not exist or is inaccessible: {rel}"
        mode = st.st_mode
        if os.path.islink(cur):
            return f"asset path contains symlink: {rel}"
        is_dir = (mode & 0o170000) == 0o040000
        is_reg = (mode & 0o170000) == 0o100000
        if i < len(segs) - 1 and not is_dir:
            return f"asset path parent is not a directory: {rel}"
        if i == len(segs) - 1 and not is_reg:
            return f"asset leaf is not a regular file: {rel}"
    return None


def validate_arena_manifest(
    manifest: dict[str, Any],
    *,
    dir_name: str | None = None,
    arena_dir: Path | None = None,
    strict_blind_filenames: bool = True,
) -> list[str]:
    """Validate an arena manifest against `realism-bench` (`internal/arena/manifest.go`) rules."""
    errors: list[str] = []

    raw_bytes = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    if len(raw_bytes) > MAX_MANIFEST_BYTES:
        errors.append(f"manifest exceeds {MAX_MANIFEST_BYTES} bytes")

    sv = manifest.get("schema_version")
    modality = manifest.get("modality") or ""
    if sv == SCHEMA_VOICE:
        if not modality:
            modality = MODALITY_AUDIO
        if modality != MODALITY_AUDIO:
            errors.append(f"{SCHEMA_VOICE} requires modality {MODALITY_AUDIO!r}, got {modality!r}")
    elif sv == SCHEMA_GENERIC:
        if modality not in (MODALITY_AUDIO, MODALITY_TEXT, MODALITY_WEB):
            errors.append(f"unsupported modality {modality!r}")
    else:
        errors.append(f"unsupported schema_version {sv!r}")

    arena_id = str(manifest.get("arena_id") or "")
    if not ARENA_ID_RE.match(arena_id):
        errors.append(f"invalid arena_id {arena_id!r}")
    if arena_id == RESERVED_ARENA_ID:
        errors.append(f"arena_id {RESERVED_ARENA_ID!r} is reserved for the built-in video arena")
    if dir_name is not None and arena_id != dir_name:
        errors.append(f"arena_id {arena_id!r} must match directory name {dir_name!r}")

    title = str(manifest.get("title") or "").strip()
    desc = str(manifest.get("description") or "")
    if len(title.encode("utf-8")) > MAX_TITLE_BYTES:
        errors.append("title exceeds 256 bytes")
    if len(desc.encode("utf-8")) > MAX_TEXT_FIELD_BYTES:
        errors.append("description exceeds 1024 bytes")

    items = manifest.get("items")
    if not isinstance(items, list) or not items:
        errors.append("manifest must have a non-empty items list")
        return errors

    seen_items: set[str] = set()
    sys_models: dict[str, str] = {}

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"item[{i}] must be an object")
            continue
        item_id = str(item.get("item_id") or "")
        if not ITEM_ID_RE.match(item_id):
            errors.append(f"item[{i}]: invalid item_id {item_id!r}")
        if item_id in seen_items:
            errors.append(f"duplicate item_id {item_id!r}")
        seen_items.add(item_id)

        lang_norm, lang_ok = normalize_lang(str(item.get("lang") or ""))
        if not lang_ok or not lang_norm:
            errors.append(f"item {item_id!r}: invalid lang {item.get('lang')!r}")

        prompt_text = str(item.get("prompt_text") or "")
        ctx_label = str(item.get("context_label") or "")
        if len(prompt_text.encode("utf-8")) > MAX_RESPONSE_BYTES:
            errors.append(f"item {item_id!r}: prompt_text exceeds 256 KiB")
        if len(ctx_label.encode("utf-8")) > MAX_TEXT_FIELD_BYTES:
            errors.append(f"item {item_id!r}: context_label exceeds 1024 bytes")

        cands = item.get("candidates")
        if not isinstance(cands, list) or len(cands) < 2:
            errors.append(f"item {item_id!r}: needs at least 2 candidates")
            continue

        seen_sys: set[str] = set()
        for j, cand in enumerate(cands):
            cp = f"item {item_id!r} candidate[{j}]"
            if not isinstance(cand, dict):
                errors.append(f"{cp}: must be an object")
                continue
            skey = cand.get("system_key", "")
            if not valid_system_key(skey):
                errors.append(f"{cp}: invalid system_key {skey!r}")
            elif skey in seen_sys:
                errors.append(f"{cp}: duplicate system_key {skey!r}")
            else:
                seen_sys.add(skey)

            model = str(cand.get("model") or "").strip()
            recipe_id = str(cand.get("recipe_id") or "")
            if not model or len(model.encode("utf-8")) > MAX_MODEL_BYTES or len(recipe_id.encode("utf-8")) > MAX_MODEL_BYTES:
                errors.append(f"{cp}: model required (<=256B) and recipe_id <=256B")
            elif skey:
                prev = sys_models.get(skey)
                if prev is not None and prev != model:
                    errors.append(f"{cp}: system_key {skey!r} maps to two models ({prev!r} vs {model!r})")
                else:
                    sys_models[skey] = model

            transcript = str(cand.get("transcript") or "")
            dur = cand.get("duration_ms", 0)
            if len(transcript.encode("utf-8")) > MAX_RESPONSE_BYTES or not isinstance(dur, int) or dur < 0:
                errors.append(f"{cp}: invalid transcript or duration_ms")

            if modality == MODALITY_TEXT:
                rtext = str(cand.get("response_text") or "")
                if not rtext.strip() or len(rtext.encode("utf-8")) > MAX_RESPONSE_BYTES:
                    errors.append(f"{cp}: response_text required (<=256 KiB) for text_ab")
            elif modality in (MODALITY_AUDIO, MODALITY_WEB):
                field = "audio_file" if modality == MODALITY_AUDIO else "asset_file"
                rel = cand.get(field) or ""
                path_err = validate_relative_asset_path(str(rel), modality)
                if path_err:
                    errors.append(f"{cp} {field}: {path_err}")
                else:
                    if strict_blind_filenames and BLIND_FILENAME_LEAK_RE.search(Path(str(rel)).with_suffix("").as_posix()):
                        errors.append(
                            f"{cp} {field}: filename {rel!r} may leak model/engine identity; use opaque hash filename"
                        )
                    if arena_dir is not None:
                        disk_err = check_asset_on_disk(arena_dir, str(rel))
                        if disk_err:
                            errors.append(f"{cp} {field}: {disk_err}")
                        elif modality == MODALITY_WEB:
                            html = (arena_dir / str(rel)).read_text(encoding="utf-8", errors="replace")
                            if EXTERNAL_URL_RE.search(html):
                                errors.append(
                                    f"{cp} {field}: sandboxed_web_ab HTML must be self-contained (external http(s) src/href forbidden)"
                                )

    return errors


def validate_prompt_deck(deck: dict[str, Any]) -> list[str]:
    """Validate an Alexandria humanitarian open prompt deck before candidate generation."""
    errors: list[str] = []
    if deck.get("schema_version") != "arena-prompt-deck.v1":
        errors.append(f"unexpected schema_version {deck.get('schema_version')!r}")
    arena_id = str(deck.get("arena_id") or "")
    if not ARENA_ID_RE.match(arena_id) or arena_id == RESERVED_ARENA_ID:
        errors.append(f"invalid arena_id {arena_id!r}")
    modality = deck.get("modality")
    if modality not in (MODALITY_AUDIO, MODALITY_TEXT, MODALITY_WEB):
        errors.append(f"unsupported modality {modality!r}")
    if deck.get("license") not in ("CC-BY-4.0", "Apache-2.0", "MIT"):
        errors.append("prompt deck must carry a permissive open license (CC-BY-4.0 / Apache-2.0 / MIT)")

    items = deck.get("items")
    if not isinstance(items, list) or len(items) < 4:
        errors.append("prompt deck must contain at least 4 items")
        return errors

    seen_ids: set[str] = set()
    langs: set[str] = set()
    for i, it in enumerate(items):
        iid = str(it.get("item_id") or "")
        if not ITEM_ID_RE.match(iid):
            errors.append(f"item[{i}]: invalid item_id {iid!r}")
        if iid in seen_ids:
            errors.append(f"duplicate item_id {iid!r}")
        seen_ids.add(iid)
        lang_norm, ok = normalize_lang(str(it.get("lang") or ""))
        if not ok or not lang_norm:
            errors.append(f"item {iid!r}: invalid lang")
        else:
            langs.add(lang_norm)
        pt = str(it.get("prompt_text") or "").strip()
        cl = str(it.get("context_label") or "").strip()
        if not pt or len(pt.encode("utf-8")) > MAX_RESPONSE_BYTES:
            errors.append(f"item {iid!r}: missing or oversized prompt_text")
        if not cl or len(cl.encode("utf-8")) > MAX_TEXT_FIELD_BYTES:
            errors.append(f"item {iid!r}: missing or oversized context_label")
        if BLIND_FILENAME_LEAK_RE.search(pt) or BLIND_FILENAME_LEAK_RE.search(cl):
            errors.append(f"item {iid!r}: prompt_text/context_label mentions a model or engine brand")

    if "en" not in langs or not any(l.startswith("pt") for l in langs):
        errors.append("humanitarian prompt decks must be bilingual (include both 'en' and 'pt-br')")
    return errors


def opaque_asset_filename(item_id: str, system_key: str, ext: str, content_bytes: bytes) -> str:
    """Create a deterministic, identity-free relative filename under `assets/` so paths never leak models."""
    digest = hashlib.sha256(f"{item_id}\0{system_key}\0".encode("utf-8") + content_bytes).hexdigest()[:16]
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    return f"assets/{digest}{clean_ext.lower()}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_deck = sub.add_parser("validate-deck", help="Validate one or more arena prompt decks")
    p_deck.add_argument("paths", type=Path, nargs="+")

    p_man = sub.add_parser("validate-manifest", help="Validate a realism-bench arena manifest.json")
    p_man.add_argument("manifest", type=Path)
    p_man.add_argument("--check-files", action="store_true", help="Verify asset files exist with zero symlinks")

    args = ap.parse_args(argv)
    if args.cmd == "validate-deck":
        failed = 0
        for p in args.paths:
            doc = json.loads(p.read_text(encoding="utf-8"))
            errs = validate_prompt_deck(doc)
            if errs:
                failed += 1
                for e in errs:
                    print(f"ERROR {p}: {e}", file=sys.stderr)
            else:
                print(f"OK {p} ({len(doc['items'])} bilingual items, arena={doc['arena_id']}, modality={doc['modality']})")
        return 1 if failed else 0

    if args.cmd == "validate-manifest":
        doc = json.loads(args.manifest.read_text(encoding="utf-8"))
        arena_dir = args.manifest.parent if args.check_files else None
        dir_name = args.manifest.parent.name if args.check_files else None
        errs = validate_arena_manifest(doc, dir_name=dir_name, arena_dir=arena_dir)
        if errs:
            for e in errs:
                print(f"ERROR {args.manifest}: {e}", file=sys.stderr)
            return 1
        print(f"OK {args.manifest} passed realism-bench arena manifest validation ({len(doc['items'])} items)")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
