#!/usr/bin/env python3
"""Gateway-First Open Human Arena Candidate Generator (`plain-clarity` & `live-app-craft`).

Generates blind A/B candidate sets from Alexandria's CC-BY-4.0 bilingual humanitarian prompt
decks by routing every request through `https://llm.automagik.si/v1/chat/completions` (so every
benchmark call leaves a permanent gateway trace) and packages a ready-to-deploy
`automagik-si/realism-bench` arena directory (`<out-root>/arenas/<arena_id>/manifest.json`).

Safety & Quality Invariants (fail-closed):
  1. Strips `<think>...</think>` blocks cleanly; rejects unclosed `<think>` leaks.
  2. For `sandboxed_web_ab`, extracts clean self-contained HTML, rejects external `http(s)://`
     `src`/`href` CDN dependencies, and writes opaque SHA-256 filenames (`assets/<16hex>.html`)
     so filenames never leak model identity to blind human judges.
  3. Validates the final `<out-root>/arenas/<arena_id>/manifest.json` against
     `arena_manifest_builder.validate_arena_manifest()` (byte-exact `realism-bench` contract)
     before succeeding.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCORE_DIR = Path(__file__).resolve().parent
if str(SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(SCORE_DIR))

import arena_manifest_builder as amb  # noqa: E402

DEFAULT_GATEWAY_BASE = "https://llm.automagik.si/v1"
USER_AGENT = "alexandria-arena-runner/1.0 (+https://github.com/automagik-si/alexandria)"

THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
HTML_FENCE_RE = re.compile(r"```(?:html)?\s*(<!doctype\s+html.*?</html>|<html.*?</html>)\s*```", re.DOTALL | re.IGNORECASE)
HTML_RAW_RE = re.compile(r"(<!doctype\s+html.*?</html>|<html.*?</html>)", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class CandidateSystem:
    system_key: str
    gateway_model: str
    public_model: str
    recipe_id: str = ""


def parse_system_spec(raw: str) -> CandidateSystem:
    """Parse `system_key=gateway_model|public_model[@recipe_id]` (public_model defaults to gateway_model)."""
    if "=" not in raw:
        raise ValueError(f"System spec must be 'system_key=model[|public_model][@recipe_id]', got {raw!r}")
    skey, rest = raw.split("=", 1)
    recipe_id = ""
    if "@" in rest:
        rest, recipe_id = rest.rsplit("@", 1)
    if "|" in rest:
        gw_model, pub_model = rest.split("|", 1)
    else:
        gw_model, pub_model = rest, rest
    skey, gw_model, pub_model, recipe_id = skey.strip(), gw_model.strip(), pub_model.strip(), recipe_id.strip()
    if not amb.valid_system_key(skey) or not gw_model or not pub_model:
        raise ValueError(f"Invalid system spec components in {raw!r}")
    return CandidateSystem(system_key=skey, gateway_model=gw_model, public_model=pub_model, recipe_id=recipe_id)


def clean_visible_output(raw_text: str) -> str:
    """Strip completed `<think>...</think>` blocks and fail closed on leaked unclosed think tags."""
    cleaned = THINK_CLOSED_RE.sub("", str(raw_text or "")).strip()
    low = cleaned.lower()
    if "<think>" in low or "</think>" in low:
        raise ValueError("Unclosed or leaked <think> tag found in visible candidate output")
    if not cleaned:
        raise ValueError("Empty visible output after stripping reasoning")
    return cleaned


def extract_self_contained_html(raw_text: str) -> str:
    """Extract a single-file offline HTML document and reject external CDN/tracker URLs."""
    cleaned = clean_visible_output(raw_text)
    m = HTML_FENCE_RE.search(cleaned) or HTML_RAW_RE.search(cleaned)
    if not m:
        raise ValueError("No complete HTML document (<!doctype html>...</html>) found in candidate output")
    html = m.group(1).strip()
    if amb.EXTERNAL_URL_RE.search(html):
        raise ValueError("Candidate HTML contains forbidden external http(s) src/href dependency")
    return html + "\n"


def _system_prompt_for_modality(modality: str, lang: str) -> str:
    if modality == amb.MODALITY_WEB:
        return (
            "Return one complete, self-contained offline HTML5 file (`<!doctype html>...</html>`) "
            "with inline CSS and JS, accessible controls, and ZERO external CDN, font, script, or image URLs."
        )
    if lang.lower().startswith("pt"):
        return (
            "Responda em português claro, acolhedor, honesto e direto, sem jargões desnecessários "
            "nem enrolação corporativa."
        )
    return (
        "Answer in clear, calm, honest plain English with zero corporate filler or condescension."
    )


def call_gateway_chat(
    *,
    gateway_base: str,
    api_key: str,
    model: str,
    prompt_text: str,
    system_prompt: str,
    metadata: dict[str, Any],
    temperature: float = 0.7,
    max_tokens: int = 4096,
    timeout_s: float = 120.0,
    ipv4: bool = True,
) -> dict[str, Any]:
    """Send one OpenAI-compatible chat completion through `https://llm.automagik.si/v1`."""
    url = gateway_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_text},
        ],
        "metadata": metadata,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    orig = socket.getaddrinfo
    if ipv4:
        socket.getaddrinfo = lambda h, p, f=0, *r, **k: orig(h, p, socket.AF_INET, *r, **k)  # type: ignore[assignment]
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            req_id = resp.headers.get("x-request-id") or resp.headers.get("x-litellm-call-id")
    finally:
        socket.getaddrinfo = orig
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    parsed = json.loads(raw)
    choices = parsed.get("choices") or []
    if not choices:
        raise ValueError(f"Gateway returned empty choices for model={model!r}")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    usage = parsed.get("usage") or {}
    return {
        "content": content,
        "request_id": req_id or parsed.get("id"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "latency_ms": elapsed_ms,
    }


def generate_arena_bundle(
    *,
    deck_path: Path,
    systems: list[CandidateSystem],
    out_root: Path,
    gateway_base: str = DEFAULT_GATEWAY_BASE,
    api_key: str = "",
    temperature: float = 0.7,
    max_tokens: int = 4096,
    limit_items: int | None = None,
    ipv4: bool = True,
) -> tuple[Path, Path]:
    """Generate and validate `<out_root>/arenas/<arena_id>/manifest.json` + generation receipt."""
    if len(systems) < 2:
        raise ValueError("Blind A/B arenas require at least 2 distinct candidate systems")

    deck = json.loads(deck_path.read_text(encoding="utf-8"))
    deck_errs = amb.validate_prompt_deck(deck)
    if deck_errs:
        raise ValueError("Invalid prompt deck: " + "; ".join(deck_errs))

    arena_id = str(deck["arena_id"])
    modality = str(deck["modality"])
    if modality not in (amb.MODALITY_TEXT, amb.MODALITY_WEB):
        raise ValueError(f"run_arena_candidates.py supports text_ab and sandboxed_web_ab, got {modality!r}")

    arena_dir = out_root / "arenas" / arena_id
    arena_dir.mkdir(parents=True, exist_ok=True)
    if modality == amb.MODALITY_WEB:
        (arena_dir / "assets").mkdir(parents=True, exist_ok=True)

    deck_items = deck["items"][:limit_items] if limit_items else deck["items"]
    manifest_items: list[dict[str, Any]] = []
    receipt_calls: list[dict[str, Any]] = []

    for it in deck_items:
        item_id = str(it["item_id"])
        lang = str(it["lang"])
        prompt_text = str(it["prompt_text"])
        context_label = str(it["context_label"])
        sys_prompt = _system_prompt_for_modality(modality, lang)

        candidates: list[dict[str, Any]] = []
        for sys_spec in systems:
            meta = {
                "benchmark_suite": f"human-arena:{arena_id}",
                "arena_id": arena_id,
                "item_id": item_id,
                "lang": lang,
                "system_key": sys_spec.system_key,
                "recipe_id": sys_spec.recipe_id,
                "routing_mode": "llm.automagik.si" if "llm.automagik.si" in gateway_base else "direct",
            }
            res = call_gateway_chat(
                gateway_base=gateway_base,
                api_key=api_key,
                model=sys_spec.gateway_model,
                prompt_text=prompt_text,
                system_prompt=sys_prompt,
                metadata=meta,
                temperature=temperature,
                max_tokens=max_tokens,
                ipv4=ipv4,
            )

            cand: dict[str, Any] = {
                "system_key": sys_spec.system_key,
                "model": sys_spec.public_model,
            }
            if sys_spec.recipe_id:
                cand["recipe_id"] = sys_spec.recipe_id

            if modality == amb.MODALITY_TEXT:
                clean_text = clean_visible_output(res["content"])
                cand["response_text"] = clean_text
                artifact_sha = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
            else:
                html_doc = extract_self_contained_html(res["content"])
                html_bytes = html_doc.encode("utf-8")
                rel_path = amb.opaque_asset_filename(item_id, sys_spec.system_key, ".html", html_bytes)
                (arena_dir / rel_path).write_bytes(html_bytes)
                cand["asset_file"] = rel_path
                artifact_sha = hashlib.sha256(html_bytes).hexdigest()

            candidates.append(cand)
            receipt_calls.append(
                {
                    "item_id": item_id,
                    "system_key": sys_spec.system_key,
                    "gateway_model": sys_spec.gateway_model,
                    "request_id": res["request_id"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "latency_ms": res["latency_ms"],
                    "artifact_sha256": artifact_sha,
                }
            )

        manifest_items.append(
            {
                "item_id": item_id,
                "lang": lang,
                "context_label": context_label,
                "prompt_text": prompt_text,
                "candidates": candidates,
            }
        )

    manifest = {
        "schema_version": amb.SCHEMA_GENERIC,
        "arena_id": arena_id,
        "title": deck["title"],
        "modality": modality,
        "description": deck.get("description", ""),
        "items": manifest_items,
    }
    errs = amb.validate_arena_manifest(manifest, dir_name=arena_id, arena_dir=arena_dir)
    if errs:
        raise ValueError("Generated manifest failed realism-bench validation: " + "; ".join(errs))

    manifest_path = arena_dir / "manifest.json"
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    receipt = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "arena_id": arena_id,
        "modality": modality,
        "gateway_base": gateway_base,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "items_count": len(manifest_items),
        "systems": [
            {
                "system_key": s.system_key,
                "gateway_model": s.gateway_model,
                "public_model": s.public_model,
                "recipe_id": s.recipe_id,
            }
            for s in systems
        ],
        "calls": receipt_calls,
    }
    receipt_path = arena_dir / "generation_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path, receipt_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deck", type=Path, required=True, help="Path to validated arena prompt deck JSON")
    ap.add_argument(
        "--system",
        action="append",
        required=True,
        help="Candidate spec: system_key=gateway_model[|public_model][@recipe_id] (repeat >=2x)",
    )
    ap.add_argument("--out-root", type=Path, required=True, help="Realism-bench store root (<out-root>/arenas/<id>/)")
    ap.add_argument("--gateway-base", default=os.environ.get("ALEX_BASE_URL", DEFAULT_GATEWAY_BASE))
    ap.add_argument("--api-key-env", default="ALEX_API_KEY", help="Env var holding gateway API key")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--limit-items", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Validate deck & system specs without calling gateway")
    args = ap.parse_args(argv)

    systems = [parse_system_spec(s) for s in args.system]
    deck = json.loads(args.deck.read_text(encoding="utf-8"))
    deck_errs = amb.validate_prompt_deck(deck)
    if deck_errs:
        for e in deck_errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(
            f"DRY-RUN OK: arena={deck['arena_id']} modality={deck['modality']} "
            f"items={len(deck['items'])} systems={len(systems)} gateway={args.gateway_base}"
        )
        return 0

    api_key = os.environ.get(args.api_key_env, "")
    manifest_path, receipt_path = generate_arena_bundle(
        deck_path=args.deck,
        systems=systems,
        out_root=args.out_root,
        gateway_base=args.gateway_base,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        limit_items=args.limit_items,
    )
    print(f"Wrote validated arena manifest -> {manifest_path}")
    print(f"Wrote gateway trace receipt   -> {receipt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
