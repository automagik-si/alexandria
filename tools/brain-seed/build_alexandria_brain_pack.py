#!/usr/bin/env python3
"""Deterministic compiler for the public Alexandria Brain knowledge pack.

Compiles verified, public-only artifacts from automagik-si/alexandria into
content-addressed Markdown + JSONL knowledge documents ready for ingestion
into the dedicated `alexandria-brain` instance on Arca (powering Real Alex CX
on https://automagik.si/alexandria/ and /alexandria/recipes/).

Zero private data: enforces an automatic privacy/leak gate before writing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_REPO = "https://github.com/automagik-si/alexandria/blob/dev"

# Fail-closed leak guard: never allow private IPs, home paths, or secrets into the public Brain pack.
LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("tailscale_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("rfc1918_10", re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("rfc1918_192_168", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("home_path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("herdr_ref", re.compile(r"\.her" + r"dr\b")),
    ("secret_token", re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{24,})\b")),
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_json(repo_root: Path, rel: str) -> Any:
    return json.loads((repo_root / rel).read_text(encoding="utf-8"))


def _scan_leaks(doc_id: str, text: str) -> None:
    for label, pattern in LEAK_PATTERNS:
        m = pattern.search(text)
        if m:
            raise ValueError(f"Privacy leak ({label}) in brain doc {doc_id}: {m.group(0)!r}")


def _fmt_num(val: Any, digits: int = 1) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val:.{digits}f}" if digits > 0 else f"{round(val):,}"
    return "—"


def _build_recipe_docs(repo_root: Path) -> list[dict[str, Any]]:
    catalog = _load_json(repo_root, "recipes.json")
    econ = _load_json(repo_root, "gpu-economics.json")
    updated_at = str(catalog.get("updated_at") or econ.get("updated_at") or "")
    econ_by_id = {e.get("recipe_id"): e for e in econ.get("entries", []) if isinstance(e, dict)}
    gpus = econ.get("gpus", {})

    docs: list[dict[str, Any]] = []
    for r in catalog.get("recipes", []):
        rid = str(r.get("id") or "").strip()
        if not rid:
            continue
        hw = r.get("hardware") or {}
        vm = r.get("verified_metrics") or {}
        slug = str(hw.get("gpu_slug") or "")
        gpu_info = gpus.get(slug) or {}
        econ_row = econ_by_id.get(rid) or {}
        decode_pts = (econ_row.get("measured") or {}).get("decode_tps") or {}
        watts = (econ_row.get("measured") or {}).get("wall_watts") or {}

        is_provisional = r.get("verified") is False or str(r.get("status") or "").startswith("provisional")
        heading_prefix = "Provisional Local Inference Recipe" if is_provisional else "Verified Local Inference Recipe"
        lines = [
            f"# {heading_prefix}: {rid}",
            "",
            f"- **Recipe ID:** `{rid}`",
            f"- **GPU:** {hw.get('gpus') or gpu_info.get('name') or slug}",
            f"- **Architecture:** {hw.get('arch') or gpu_info.get('arch') or '—'}",
            f"- **VRAM Total:** {hw.get('vram_gib_total') or gpu_info.get('vram_gib_total') or '—'} GiB",
            f"- **Inference Engine:** {r.get('engine') or '—'}",
            f"- **Weights Quantization:** {r.get('weights_quant') or '—'}",
            f"- **KV Cache Quantization:** {r.get('kv_quant') or '—'}",
            f"- **Context Window × Parallel Slots:** {r.get('context_window') or '—'} × {r.get('parallel_slots') or '—'}",
            f"- **Native Vision:** {'Yes' if r.get('vision') else 'No'}",
        ]
        if r.get("badge"):
            lines.append(f"- **Category / Badge:** {r['badge']}")
        if gpu_info.get("rent_usd_per_hr") is not None:
            lines.append(f"- **Cloud Rent:** ${_fmt_num(gpu_info['rent_usd_per_hr'], 3)}/hr")
        if gpu_info.get("config_price_usd") is not None:
            lines.append(f"- **Hardware CapEx:** ${_fmt_num(gpu_info['config_price_usd'], 0)}")
        if decode_pts:
            pts = ", ".join(f"c={k}: {v} tok/s" for k, v in sorted(decode_pts.items(), key=lambda kv: int(kv[0])))
            lines.append(f"- **Measured Decode Curve:** {pts}")
        if watts:
            idle_w = f"{watts['idle']}W" if watts.get("idle") is not None else "unmeasured"
            solo_w = f"{watts['solo']}W" if watts.get("solo") is not None else "—"
            sat_w = f"{watts['saturated']}W" if watts.get("saturated") is not None else "—"
            lines.append(
                f"- **Measured Wall Power:** idle={idle_w}, solo={solo_w}, saturated={sat_w}"
            )
        if vm:
            lines.append("")
            lines.append("## Verified Metrics")
            for k in sorted(vm.keys()):
                lines.append(f"- `{k}`: {vm[k]}")
        if r.get("deploy_cmd"):
            lines.extend(["", "## Deploy Command", "```bash", str(r["deploy_cmd"]), "```"])
        elif r.get("agent_prompt"):
            lines.extend(["", "## Agent Setup Prompt", str(r["agent_prompt"])])
        if r.get("recipe_card_url"):
            lines.append(f"\n- **Recipe Card:** {r['recipe_card_url']}")
        if r.get("benchmarks_url"):
            lines.append(f"- **Benchmarks:** {r['benchmarks_url']}")

        body = "\n".join(lines).strip() + "\n"
        doc_id = f"recipe:{rid}"
        _scan_leaks(doc_id, body)
        docs.append({
            "id": doc_id,
            "category": "recipe",
            "source_path": "recipes.json",
            "source_url": r.get("recipe_card_url") or f"{CANONICAL_REPO}/recipes.json",
            "title": f"Recipe {rid} ({hw.get('gpus') or slug})",
            "tags": sorted({
                "recipe",
                "local-inference",
                slug or "gpu",
                str(r.get("engine") or "").lower().split()[0] if r.get("engine") else "engine",
                rid.split("/")[0],
            }),
            "updated_at": updated_at,
            "content_sha256": _sha256(body),
            "content": body,
        })
    return docs


def _build_catalog_docs(repo_root: Path) -> list[dict[str, Any]]:
    open_data = _load_json(repo_root, "web/open-json/open.json")
    updated_at = str(open_data.get("updated_at") or "")
    models = open_data.get("models") or []

    lines = [
        "# Alexandria Public Model Roster & At-Cost Launch Pricing (/open.json)",
        "",
        f"- **Updated:** {updated_at}",
        f"- **Public Models:** {len(models)}",
        "- **Launch Pricing:** At-cost launch (0% launch margin over measured production compute floor); steady-state formula capped at 15% fair margin (10% infrastructure reserve, 5% Commons); zero crypto tokens.",
        "- **Source:** https://automagik.si/alexandria/open/",
        "",
        "| Model ID | Stage | Class | Modality | Input $/1M | Cached $/1M | Output $/1M |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for m in models:
        p = m.get("pricing_usd_per_1m") or m.get("pricing") or {}
        lines.append(
            f"| `{m.get('model_id', '')}` | {m.get('stage', '—')} | {m.get('class', '—')} | "
            f"{m.get('modality', '—')} | {_fmt_num(p.get('input'), 4)} | "
            f"{_fmt_num(p.get('cached_input'), 4)} | {_fmt_num(p.get('output'), 4)} |"
        )
    body = "\n".join(lines).strip() + "\n"
    doc_id = "catalog:open-roster"
    _scan_leaks(doc_id, body)
    return [{
        "id": doc_id,
        "category": "catalog",
        "source_path": "web/open-json/open.json",
        "source_url": f"{CANONICAL_REPO}/web/open-json/open.json",
        "title": "Alexandria Public Model Roster & Open Books Pricing",
        "tags": ["catalog", "pricing", "open-books", "models"],
        "updated_at": updated_at,
        "content_sha256": _sha256(body),
        "content": body,
    }]


def _build_benchmark_docs(repo_root: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []

    bench = _load_json(repo_root, "intelligence-score/alex-bench.json")
    updated_at = str(bench.get("updated_at_utc") or bench.get("updated_at") or "")
    pillars = bench.get("pillars") or {}
    fl = bench.get("frontier_landscape") or {}
    lines = [
        "# Alex-Bench v2.0 & Open Artificial Analysis Frontier Landscape",
        "",
        f"- **Updated:** {updated_at}",
        f"- **Composite Score:** {bench.get('composite_score', '—')}",
        "- **Zero-Max Integrity Rule:** No proprietary (Max) tiers; all frontier references compared at high effort.",
    ]
    if isinstance(pillars, dict):
        lines.extend(["", "## Verified Pillars"])
        for name, info in sorted(pillars.items()):
            if isinstance(info, dict):
                lines.append(f"- **{name}:** score={info.get('score', '—')}, status={info.get('status', '—')}")
    if isinstance(fl.get("models"), list):
        lines.extend(["", "## Frontier Landscape Models"])
        for m in fl["models"]:
            lines.append(
                f"- **{m.get('model', m.get('id', ''))}** ({m.get('effort', 'high')}): "
                f"AA Index={m.get('aa_index', '—')}, output_tps={m.get('output_tps', '—')}, "
                f"blended_usd_1m={m.get('blended_usd_per_1m', '—')}"
            )
    body = "\n".join(lines).strip() + "\n"
    _scan_leaks("bench:alex-bench", body)
    docs.append({
        "id": "bench:alex-bench",
        "category": "benchmark",
        "source_path": "intelligence-score/alex-bench.json",
        "source_url": f"{CANONICAL_REPO}/intelligence-score/alex-bench.json",
        "title": "Alex-Bench v2.0 Pillars & Frontier Landscape",
        "tags": ["benchmarks", "alex-bench", "artificial-analysis", "realism-mark"],
        "updated_at": updated_at,
        "content_sha256": _sha256(body),
        "content": body,
    })

    routers = _load_json(repo_root, "intelligence-score/decision-routers.json")
    r_lines = [
        "# Apache-2.0 Decision Routers Benchmark",
        "",
        f"- **Updated:** {routers.get('updated_at', '—')}",
        f"- **Description:** {routers.get('description', '')}",
        "",
    ]
    for m in routers.get("models", []):
        r_lines.append(
            f"- **{m.get('name', m.get('id', ''))}** (`{m.get('license', 'Apache-2.0')}`): "
            f"std={m.get('acc_std_pct', '—')}%, shuf={m.get('acc_shuf_pct', '—')}%, "
            f"p50={m.get('p50_ms', m.get('isolated_p50_ms', '—'))} ms"
        )
    r_body = "\n".join(r_lines).strip() + "\n"
    _scan_leaks("bench:decision-routers", r_body)
    docs.append({
        "id": "bench:decision-routers",
        "category": "benchmark",
        "source_path": "intelligence-score/decision-routers.json",
        "source_url": f"{CANONICAL_REPO}/intelligence-score/decision-routers.json",
        "title": "Apache-2.0 Decision Routers Shootout",
        "tags": ["benchmarks", "decision-routers", "system-1"],
        "updated_at": str(routers.get("updated_at") or ""),
        "content_sha256": _sha256(r_body),
        "content": r_body,
    })

    pt = _load_json(repo_root, "intelligence-score/power-trio-bench.json")
    pt_body = (
        "# Clean Power-Trio Compound Benchmark (`model: alex`)\n\n"
        f"- **Updated:** {pt.get('updated_at', '—')}\n"
        f"- **Schema Version:** {pt.get('schema_version', '—')}\n"
        f"- **Summary:** {pt.get('summary') or pt.get('description') or '3-suite Open AA-Mirror compound routing benchmark.'}\n"
    )
    _scan_leaks("bench:power-trio", pt_body)
    docs.append({
        "id": "bench:power-trio",
        "category": "benchmark",
        "source_path": "intelligence-score/power-trio-bench.json",
        "source_url": f"{CANONICAL_REPO}/intelligence-score/power-trio-bench.json",
        "title": "Clean Power-Trio Compound Benchmark",
        "tags": ["benchmarks", "power-trio", "compound-routing"],
        "updated_at": str(pt.get("updated_at") or ""),
        "content_sha256": _sha256(pt_body),
        "content": pt_body,
    })
    return docs


def _build_scroll_docs(repo_root: Path) -> list[dict[str, Any]]:
    scrolls = [
        ("scroll:recipes-guide", "recipes/README.md", "Local Inference Recipes Hardware Guide", ["scroll", "recipes", "hardware"]),
        ("scroll:alexandria-readme", "README.md", "Alexandria Architecture & Philosophy", ["scroll", "architecture", "open-intelligence"]),
        ("scroll:alex-bench-methodology", "intelligence-score/ALEX-BENCH.md", "Alex-Bench Methodology", ["scroll", "benchmarks", "methodology"]),
    ]
    docs: list[dict[str, Any]] = []
    for doc_id, rel, title, tags in scrolls:
        path = repo_root / rel
        if not path.is_file():
            continue
        body = path.read_text(encoding="utf-8")
        _scan_leaks(doc_id, body)
        docs.append({
            "id": doc_id,
            "category": "scroll",
            "source_path": rel,
            "source_url": f"{CANONICAL_REPO}/{rel}",
            "title": title,
            "tags": tags,
            "updated_at": "",
            "content_sha256": _sha256(body),
            "content": body,
        })
    return docs


def build_pack(repo_root: Path = REPO_ROOT) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    docs = [
        *_build_recipe_docs(repo_root),
        *_build_catalog_docs(repo_root),
        *_build_benchmark_docs(repo_root),
        *_build_scroll_docs(repo_root),
    ]
    docs.sort(key=lambda d: d["id"])
    bundle_hash = _sha256("\n".join(f"{d['id']}:{d['content_sha256']}" for d in docs))
    manifest = {
        "schema_version": "alexandria.brain_pack.v1",
        "repository": "https://github.com/automagik-si/alexandria",
        "branch": "dev",
        "document_count": len(docs),
        "total_bytes": sum(len(d["content"].encode("utf-8")) for d in docs),
        "bundle_sha256": bundle_hash,
        "categories": {
            cat: sum(1 for d in docs if d["category"] == cat)
            for cat in sorted({d["category"] for d in docs})
        },
        "documents": [
            {
                "id": d["id"],
                "category": d["category"],
                "title": d["title"],
                "source_path": d["source_path"],
                "content_sha256": d["content_sha256"],
                "bytes": len(d["content"].encode("utf-8")),
            }
            for d in docs
        ],
    }
    return docs, manifest


def write_pack(out_dir: Path, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    docs, manifest = build_pack(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_dir = out_dir / "docs"
    md_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / "alexandria-brain-pack.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")

    for d in docs:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", d["id"]).strip("_") + ".md"
        (md_dir / safe_name).write_text(d["content"], encoding="utf-8")

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build public Alexandria Brain knowledge pack.")
    parser.add_argument("--out-dir", type=Path, help="Write JSONL, markdown docs/, and manifest.json here.")
    parser.add_argument("--dry-run", action="store_true", help="Compile and privacy-scan in memory without writing.")
    args = parser.parse_args(argv)

    if args.dry_run or not args.out_dir:
        _, manifest = build_pack(REPO_ROOT)
    else:
        manifest = write_pack(args.out_dir, REPO_ROOT)

    print(json.dumps({
        "schema_version": manifest["schema_version"],
        "document_count": manifest["document_count"],
        "total_bytes": manifest["total_bytes"],
        "categories": manifest["categories"],
        "bundle_sha256": manifest["bundle_sha256"],
        "out_dir": str(args.out_dir) if args.out_dir and not args.dry_run else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
