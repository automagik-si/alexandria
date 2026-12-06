#!/usr/bin/env python3
"""Alexandria Inference-Engine Quality Knowledge Loop (`Realism Mark v2.0` × `gpu-economics.json`).

Joins live Realism Mark v2.0 full-suite scores (`https://realism.automagik.si/api/v1/leaderboard?suite=2.0`)
with Alexandria's measured GPU energy & cost telemetry (`gpu-economics.json` + Realism Mark Recipe Cards)
to rank which inference engines, weight quantizations, and KV-cache precisions produce the
highest-quality tokens per watt-hour and per dollar.

Privacy invariant:
  NEVER copies submitter handles (`user`) or raw `system_key` / `run_id` strings containing
  handles or host aliases into public Alexandria outputs. Entries are keyed strictly by
  `(model, recipe_id, engine, harness, effort)`.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEADERBOARD_URL = "https://realism.automagik.si/api/v1/leaderboard?suite=2.0"
USER_AGENT = "alexandria-engine-quality-loop/1.1 (+https://github.com/automagik-si/alexandria)"
RECIPE_RE = re.compile(r"recipe:([a-z0-9_./-]+)", re.IGNORECASE)


def extract_recipe_id(row: dict[str, Any]) -> str:
    direct = row.get("recipe_id") or row.get("recipe")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    if isinstance(direct, dict) and direct.get("id"):
        return str(direct["id"]).strip()
    sys_key = str(row.get("system_key") or "")
    m = RECIPE_RE.search(sys_key)
    return m.group(1) if m else "unlinked-recipe"


def row_matches_filter(row: dict[str, Any], recipe_id: str, model_filter: str) -> bool:
    if not model_filter:
        return True
    needle = model_filter.lower()
    recipe_obj = row.get("recipe") if isinstance(row.get("recipe"), dict) else {}
    haystack = " ".join(
        [
            str(row.get("model") or ""),
            str(recipe_obj.get("model") or ""),
            str(recipe_obj.get("weights_repo") or ""),
            recipe_id,
        ]
    ).lower()
    return needle in haystack


def fetch_leaderboard(url: str = DEFAULT_LEADERBOARD_URL) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_engine_quality_ranking(
    *,
    leaderboard: dict[str, Any],
    econ: dict[str, Any],
    model_filter: str = "qwen",
) -> dict[str, Any]:
    econ_by_recipe = {str(e["recipe_id"]): e for e in econ.get("entries", [])}
    rows = leaderboard.get("rows") or []

    full_runs: list[dict[str, Any]] = []
    partial_runs: list[dict[str, Any]] = []

    for row in rows:
        recipe_id = extract_recipe_id(row)
        if not row_matches_filter(row, recipe_id, model_filter):
            continue

        recipe_obj = row.get("recipe") if isinstance(row.get("recipe"), dict) else {}
        econ_entry = econ_by_recipe.get(recipe_id)

        model = str(recipe_obj.get("model") or row.get("model") or "")
        scenes_done = int(row.get("scenes_completed") or 0)
        scenes_total = int(row.get("scenes_total") or 5)
        raw_scenes = row.get("scene_scores") or []
        scenes_passed = (
            int(row["scenes_passed"])
            if row.get("scenes_passed") is not None
            else sum(1 for sc in raw_scenes if sc.get("passed"))
        )
        score = float(row.get("score") if row.get("score") is not None else (row.get("avg_scene_score") or 0.0))
        avg_scene_score = float(row.get("avg_scene_score") or score)

        engine = str((econ_entry or {}).get("engine") or recipe_obj.get("engine") or "unknown")
        engine_version = (econ_entry or {}).get("engine_version") or recipe_obj.get("engine_version")
        gpu = str((econ_entry or {}).get("gpu") or recipe_obj.get("hardware_gpus") or "unknown")
        weights_quant = str((econ_entry or {}).get("weights_quant") or recipe_obj.get("weights_quant") or "unknown")
        kv_quant = str((econ_entry or {}).get("kv_quant") or recipe_obj.get("kv_quant") or "unknown")

        # Extract measured energy & throughput from gpu-economics.json when recipe matches
        wh_per_1m_out: float | None = None
        peak_tps: float | None = None
        if econ_entry:
            measured = econ_entry.get("measured") or {}
            decode_map = measured.get("decode_tps") or {}
            if decode_map:
                numeric_tps = [float(v) for v in decode_map.values() if isinstance(v, (int, float)) and v > 0]
                if numeric_tps:
                    peak_tps = round(max(numeric_tps), 1)
            watts = (measured.get("wall_watts") or {}).get("saturated") or (measured.get("wall_watts") or {}).get("solo")
            if watts and peak_tps and peak_tps > 0:
                # Wh per 1M output tokens = watts * (1_000_000 / tps) / 3600
                wh_per_1m_out = round(float(watts) * (1_000_000.0 / peak_tps) / 3600.0, 2)

        pts_per_wh = round(score / wh_per_1m_out, 2) if (wh_per_1m_out and wh_per_1m_out > 0) else None

        # Explicitly omit personal submitter handles (`user` / raw `system_key` / raw `run_id`) for public privacy
        clean_scenes = [
            {
                "id": str(sc.get("id") or ""),
                "label": str(sc.get("label") or ""),
                "completed": bool(sc.get("completed")),
                "passed": bool(sc.get("passed")),
                "score": sc.get("score"),
                "judge_score": sc.get("judge_score"),
                "judge_model": sc.get("judge_model"),
                "failure_reason": sc.get("failure_reason"),
            }
            for sc in raw_scenes
        ]

        avg_judge = row.get("avg_judge_score")
        if avg_judge is None:
            jscores = [float(sc["judge_score"]) for sc in clean_scenes if isinstance(sc.get("judge_score"), (int, float))]
            avg_judge = round(sum(jscores) / len(jscores), 2) if jscores else None

        entry = {
            "model": model,
            "endpoint_alias": str(row.get("model") or ""),
            "recipe_id": recipe_id,
            "engine": engine,
            "engine_version": engine_version,
            "gpu": gpu,
            "weights_quant": weights_quant,
            "kv_quant": kv_quant,
            "harness": str(row.get("harness") or ""),
            "effort": str(row.get("effort") or ""),
            "scenes_completed": scenes_done,
            "scenes_passed": scenes_passed,
            "scenes_total": scenes_total,
            "full_suite": scenes_done >= scenes_total and scenes_total > 0,
            "score": round(score, 1),
            "avg_scene_score": round(avg_scene_score, 1),
            "avg_judge_score": round(float(avg_judge), 2) if avg_judge is not None else None,
            "score_breakdown": {
                "gate": row.get("score_gate"),
                "perf": row.get("score_perf"),
                "orch": row.get("score_orch"),
                "human": row.get("score_human"),
                "craft": row.get("score_craft"),
                "turing": row.get("score_turing"),
            },
            "peak_decode_tps": peak_tps,
            "wh_per_1m_out": wh_per_1m_out,
            "score_per_wh_1m": pts_per_wh,
            "scenes": clean_scenes,
        }

        if entry["full_suite"]:
            full_runs.append(entry)
        else:
            partial_runs.append(entry)

    # Sort full runs strictly by quality score desc, then Opus judge desc, then lower Wh/1M
    full_runs.sort(
        key=lambda x: (
            -float(x["score"]),
            -float(x["avg_judge_score"] or 0.0),
            float(x["wh_per_1m_out"] or 999999.0),
        )
    )
    for idx, item in enumerate(full_runs, start=1):
        item["rank"] = idx

    partial_runs.sort(key=lambda x: (-int(x["scenes_completed"]), -float(x["score"])))

    return {
        "schema_version": "1.1",
        "suite": "realism-mark-v2.0",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_leaderboard_url": DEFAULT_LEADERBOARD_URL,
        "model_filter": model_filter,
        "knowledge_loop_goal": "Rank every full 5/5 Qwen inference-engine run by Realism Mark v2.0 quality, KV precision, and Wh/1M so Alexandria continuously promotes the highest-quality, fastest open inference stacks.",
        "full_runs_count": len(full_runs),
        "partial_runs_count": len(partial_runs),
        "ranked_full_runs": full_runs,
        "in_progress_partial_runs": partial_runs,
    }


def render_markdown(doc: dict[str, Any]) -> str:
    lines = [
        "# Qwen Inference-Engine Quality Ranking (Realism Mark v2.0 Knowledge Loop)",
        "",
        f"- **Updated (UTC):** `{doc['updated_at_utc']}`",
        f"- **Source:** [`{doc['source_leaderboard_url']}`]({doc['source_leaderboard_url']}) × [`gpu-economics.json`](../gpu-economics.json)",
        f"- **Completed Full `5/5` Runs Ranked:** `{doc['full_runs_count']}` *(partial runs tracked separately, never mixed into official rankings)*",
        "",
        "## Official Full-Suite (`5/5` Scenes) Engine Quality Leaderboard",
        "",
        "| Rank | Engine & Version | Weights / KV Quant | GPU Rig | Realism Mark v2.0 | Opus Judge | Breakdown (`Gate/Perf/Orch`) | Peak `tok/s` | `Wh/1M` | Quality / `Wh/1M` | Recipe |",
        "|---:|---|---|---|---:|---:|---|---:|---:|---:|---|",
    ]
    if not doc["ranked_full_runs"]:
        lines.append("| — | *No completed 5/5 runs yet* | — | — | — | — | — | — | — | — | — |")
    else:
        for r in doc["ranked_full_runs"]:
            eng = f"**{r['engine']}**" + (f" ({r['engine_version']})" if r.get("engine_version") else "")
            bd = r["score_breakdown"]
            bd_str = f"{bd.get('gate', 0)}/{bd.get('perf', 0)}/{bd.get('orch', 0)}"
            judge_str = f"**{r['avg_judge_score']}**" if r.get("avg_judge_score") is not None else "—"
            tps_str = f"{r['peak_decode_tps']}" if r["peak_decode_tps"] is not None else "—"
            wh_str = f"{r['wh_per_1m_out']}" if r["wh_per_1m_out"] is not None else "—"
            qwh_str = f"{r['score_per_wh_1m']}" if r["score_per_wh_1m"] is not None else "—"
            passed_str = f"{r.get('scenes_passed', r['scenes_completed'])}/{r['scenes_total']} pass"
            lines.append(
                f"| #{r['rank']} | {eng} | `{r['weights_quant']}` / **`{r['kv_quant']}`** | `{r['gpu']}` "
                f"| **`{r['score']}`** ({passed_str}) | {judge_str} | `{bd_str}` "
                f"| {tps_str} | {wh_str} | {qwh_str} | `{r['recipe_id']}` |"
            )

    if doc["in_progress_partial_runs"]:
        lines.extend(["", "## In-Progress Shootout Arms (Not Yet Ranked Until 5/5)", ""])
        for p in doc["in_progress_partial_runs"]:
            judge_note = f", Opus judge `{p['avg_judge_score']}`" if p.get("avg_judge_score") is not None else ""
            passed_n = p.get("scenes_passed", p["scenes_completed"])
            lines.append(
                f"- **`{p['recipe_id']}`** (`{p['engine']}`, `{p['kv_quant']}` KV, `{p['gpu']}`): "
                f"`{p['scenes_completed']}/{p['scenes_total']}` completed (`{passed_n}` passed), "
                f"suite score `{p['score']}` (avg scene `{p.get('avg_scene_score', p['score'])}`){judge_note}"
            )

    lines.extend(
        [
            "",
            "## Empirical Takeaways (Wave 1 20/20 Complete + Wave 2 Vision Track)",
            "",
            "1. **Wave 1 Matrix (20/20 runs judged by Claude Opus across 4 stacks of identical `Qwen/Qwen4-35B-A3B` weights):**",
            "   - **Opus Visual Quality Ranking:** `Strata Piped MTP UD-IQ4_XS / Q4_0 KV` (`30.4`, 5/5) > `Strata UD-IQ4_XS / Pure FP16 KV` (`27.4`, #1 rental GPU in visual rubric) > `Strata UD-IQ4_XS / Q4_0 KV` (`25.7`) > `SGLang SM80 NVFP4 / Pure BF16 KV` (`24.8`).",
            "   - **Throughput & Energy Efficiency Champion:** `SGLang SM80 NVFP4 / Pure BF16 KV` (`2,669.1 tok/s`, `25.46 Wh/1M`, **`133.54` Realism Mark pts / `Wh/1M`** — `6.9×` higher quality-per-Wh than `2× RTX 4060 Ti`).",
            "   - **Quantization Signal:** On identical `UD-IQ4_XS` weights, keeping `FP16` KV over `Q4_0` KV gained **`+1.70` Opus rubric points** at half the hourly GPU rental price; moving from `UD-IQ4_XS` to `NVFP4` weights cost `-2.60` rubric points even with `BF16` KV.",
            "   - **Critical Wave 1 Confounder Discovered (`2026-12-06`):** All 3 remote-HTTPS rental arms ran before discovering `omp`'s non-loopback `replayReasoningContent` drop (`3.8%–17.3%` thinking turns vs `433/433 = 100%` on `127.0.0.1` — see `scroll:warnings/omp-remote-reasoning-replay-lobotomy@1` in [`scrolls/warnings/README.md`](../scrolls/warnings/README.md)). Adding `requiresReasoningContentForToolCalls: true` fixes remote replay and prefix caching for Wave 2 re-runs.",
            "2. **Wave 2 Vision-in-the-Loop Track (Active):**",
            "   - **Wave 2A (sidecar `alex-vision` on SGLang SM80):** Lifted `r-rain-window` by **`+15.0 pts` (`+76.9%`: `19.5 → 34.5/100`, 66.7 FPS)**, while exposing **Proxy-Vision Dismissal** on `r-glass-counter` (`24.5 → 21.5`, documented in [`scrolls/warnings/README.md`](../scrolls/warnings/README.md)).",
            "   - **Wave 2B (inline native vision `tqllm-vision-bf16`):** Testing whether direct inline multimodal vision eliminates Proxy-Vision Dismissal.",
            "",
            "Refresh live anytime:",
            "```bash",
            "PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/engine_quality_loop.py",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leaderboard-url", default=DEFAULT_LEADERBOARD_URL)
    ap.add_argument("--leaderboard-file", type=Path, default=None, help="Optional offline JSON snapshot")
    ap.add_argument("--economics", type=Path, default=REPO_ROOT / "gpu-economics.json")
    ap.add_argument("--model-filter", default="qwen")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "intelligence-score" / "engine-quality-ranking.json")
    ap.add_argument("--out-md", type=Path, default=REPO_ROOT / "intelligence-score" / "ENGINE-QUALITY-RANKING.md")
    args = ap.parse_args()

    lb = (
        json.loads(args.leaderboard_file.read_text(encoding="utf-8"))
        if args.leaderboard_file
        else fetch_leaderboard(args.leaderboard_url)
    )
    econ = json.loads(args.economics.read_text(encoding="utf-8"))
    doc = build_engine_quality_ranking(leaderboard=lb, econ=econ, model_filter=args.model_filter)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(doc), encoding="utf-8")
    print(
        f"Ranked {doc['full_runs_count']} full Qwen runs ({doc['partial_runs_count']} partial) -> "
        f"{args.out_json} & {args.out_md}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
