#!/usr/bin/env python3
"""Alexandria Inference-Engine Quality Knowledge Loop (`Realism Mark v2.0` × `gpu-economics.json`).

Joins live Realism Mark v2.0 clean Full-Think scores (`https://realism.automagik.si/api/v1/leaderboard?suite=2.0`)
with Alexandria's measured GPU energy & cost telemetry (`gpu-economics.json` + Realism Mark Recipe Cards)
to rank which inference engines, weight quantizations, and KV-cache precisions produce the
highest-quality tokens per watt-hour and per dollar.

Clean-baseline invariant (fail-closed):
  - Strictly includes ONLY runs with timestamp `>= 20261206-080000` UTC (Full-Think era)
    AND non-legacy judge (`judge_model` never `claude` / `opus`; canonical clean judge is
    `gemini-4-neon-medium`).
  - Drops any legacy pre-Full-Think, Opus-judged, or REJECT runs so zero stale/broken
    benchmarks ever enter `engine-quality-ranking.json` or `/alexandria/benchmarks/`.

Privacy invariant:
  NEVER copies submitter handles (`user`) or raw `system_key` / `run_id` strings containing
  handles or host aliases into public Alexandria outputs. Entries are keyed strictly by
  `(model, recipe_id, engine, harness, effort)`.
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEADERBOARD_URL = "https://realism.automagik.si/api/v1/leaderboard?suite=2.0"
USER_AGENT = "alexandria-engine-quality-loop/2.0 (+https://github.com/automagik-si/alexandria)"
RECIPE_RE = re.compile(r"recipe:([a-z0-9_./-]+)", re.IGNORECASE)
RUN_TS_RE = re.compile(r"(\d{8}-\d{6})")

# Clean Full-Think + Gemini 4 Neon Medium baseline cutoff (2026-12-06 08:00:00 UTC)
DEFAULT_MIN_RUN_TS = "20261206-080000"
EXCLUDED_JUDGE_SUBSTRINGS = ("claude", "opus")

EVAL_RECIPE_SUFFIXES = (
    "-vision-loop",
    "-xhigh-vision",
    "-native-vision",
    "-xhigh",
)

GPU_SLUG_LABELS = {
    "rtx-5090-32gb": "1× NVIDIA GeForce RTX 5090 32GB",
    "rtx-pro-6000-96gb": "1× NVIDIA RTX PRO 6000 96GB",
    "rtx-pro-6000-maxq-96gb": "1× NVIDIA RTX PRO 6000 Max-Q 96GB",
    "rtx-pro-5000-48gb": "1× NVIDIA RTX PRO 5000 48GB",
    "rtx-4090-48gb": "1× NVIDIA RTX 4090 48GB",
    "rtx-4060-ti-16gb-x2": "2× NVIDIA GeForce RTX 4060 Ti 16GB",
    "rtx-5070-ti-16gb-x2": "2× NVIDIA GeForce RTX 5070 Ti 16GB",
    "cmp-170hx-64gb": "1× NVIDIA CMP 170HX 64GB",
}

ENGINE_CANONICAL = {
    "sglang": "SGLang",
    "strata": "Strata",
    "vllm": "vLLM",
    "llama": "llama.cpp",
    "llama.cpp": "llama.cpp",
}


def resolve_econ_entry(recipe_id: str, econ_by_recipe: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Match exact recipe_id first, then strip known eval-harness suffixes (never cross-match unrelated recipes)."""
    if recipe_id in econ_by_recipe:
        return econ_by_recipe[recipe_id]
    cur = recipe_id
    changed = True
    while changed:
        changed = False
        for suf in EVAL_RECIPE_SUFFIXES:
            if cur.endswith(suf):
                cur = cur[: -len(suf)]
                changed = True
                if cur in econ_by_recipe:
                    return econ_by_recipe[cur]
    return None


def infer_metadata_from_recipe_id(recipe_id: str) -> dict[str, str]:
    """Infer clean fallback engine/gpu/weights_quant/kv_quant from structured `model/gpu/profile` recipe_ids."""
    parts = [p.strip().lower() for p in str(recipe_id or "").split("/") if p.strip()]
    out: dict[str, str] = {}
    if len(parts) >= 2 and parts[1] in GPU_SLUG_LABELS:
        out["gpu"] = GPU_SLUG_LABELS[parts[1]]
    prof = parts[-1] if parts else ""
    for prefix, canonical in ENGINE_CANONICAL.items():
        if prof.startswith(prefix):
            out["engine"] = canonical
            break
    if "nvfp4" in prof:
        out["weights_quant"] = "NVFP4"
    elif "fp8" in prof:
        out["weights_quant"] = "FP8"
    elif "bf16" in prof and "bf16kv" not in prof:
        out["weights_quant"] = "BF16"
    elif "iq4" in prof or "ud-iq4" in prof:
        out["weights_quant"] = "UD-IQ4_XS"

    if "bf16kv" in prof:
        out["kv_quant"] = "bf16"
    elif "fp16kv" in prof:
        out["kv_quant"] = "fp16"
    elif "fp8kv" in prof:
        out["kv_quant"] = "fp8"
    elif "q4kv" in prof or "q4_0" in prof:
        out["kv_quant"] = "q4_0"
    return out


def extract_recipe_id(row: dict[str, Any]) -> str:
    direct = row.get("recipe_id") or row.get("recipe")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    if isinstance(direct, dict) and direct.get("id"):
        return str(direct["id"]).strip()
    sys_key = str(row.get("system_key") or "")
    m = RECIPE_RE.search(sys_key)
    return m.group(1) if m else "unlinked-recipe"


def extract_run_ts(run_id: str | None) -> str | None:
    if not run_id:
        return None
    m = RUN_TS_RE.search(str(run_id))
    return m.group(1) if m else None


def is_excluded_judge(judge_model: str | None, excluded_judges: tuple[str, ...] = EXCLUDED_JUDGE_SUBSTRINGS) -> bool:
    if not judge_model:
        return False
    low = str(judge_model).strip().lower()
    return any(needle in low for needle in excluded_judges)


def is_rejected_record(obj: dict[str, Any]) -> bool:
    for field in ("status", "verdict", "qa_verdict", "failure_reason"):
        val = str(obj.get(field) or "").strip().lower()
        if val in ("reject", "rejected") or val.startswith("reject:") or val.startswith("rejected:"):
            return True
    return False


def is_clean_scene(
    scene: dict[str, Any],
    *,
    min_run_ts: str = DEFAULT_MIN_RUN_TS,
    excluded_judges: tuple[str, ...] = EXCLUDED_JUDGE_SUBSTRINGS,
) -> bool:
    if not scene.get("completed"):
        return False
    if is_rejected_record(scene):
        return False
    if is_excluded_judge(scene.get("judge_model"), excluded_judges):
        return False
    ts = extract_run_ts(scene.get("run_id"))
    if ts is not None and ts < min_run_ts:
        return False
    return True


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


def fetch_leaderboard(url: str = DEFAULT_LEADERBOARD_URL, *, ipv4: bool = True) -> dict[str, Any]:
    orig_getaddrinfo = socket.getaddrinfo
    if ipv4:
        socket.getaddrinfo = lambda h, p, f=0, *r, **k: orig_getaddrinfo(h, p, socket.AF_INET, *r, **k)  # type: ignore[assignment]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    finally:
        socket.getaddrinfo = orig_getaddrinfo


def build_engine_quality_ranking(
    *,
    leaderboard: dict[str, Any],
    econ: dict[str, Any],
    model_filter: str = "qwen",
    min_run_ts: str = DEFAULT_MIN_RUN_TS,
    excluded_judges: tuple[str, ...] = EXCLUDED_JUDGE_SUBSTRINGS,
) -> dict[str, Any]:
    econ_by_recipe = {str(e["recipe_id"]): e for e in econ.get("entries", [])}
    rows = leaderboard.get("rows") or []

    full_runs: list[dict[str, Any]] = []
    partial_runs: list[dict[str, Any]] = []
    legacy_filtered = 0

    for row in rows:
        recipe_id = extract_recipe_id(row)
        if not row_matches_filter(row, recipe_id, model_filter):
            continue

        if is_rejected_record(row):
            legacy_filtered += 1
            continue

        raw_scenes = row.get("scene_scores") or []
        row_judge = row.get("judge_model")
        row_ts = extract_run_ts(row.get("latest_run_id") or row.get("run_id"))

        # Filter out legacy pre-Full-Think / Opus / REJECT runs fail-closed
        if raw_scenes:
            kept_scenes: list[dict[str, Any]] = []
            dropped_completed = 0
            for sc in raw_scenes:
                if sc.get("completed"):
                    if is_clean_scene(sc, min_run_ts=min_run_ts, excluded_judges=excluded_judges):
                        kept_scenes.append(sc)
                    else:
                        dropped_completed += 1
                else:
                    kept_scenes.append(sc)
            clean_completed = [sc for sc in kept_scenes if sc.get("completed")]
            if not clean_completed:
                legacy_filtered += 1
                continue
            scenes_done = len(clean_completed)
            scenes_passed = sum(1 for sc in clean_completed if sc.get("passed"))
            scenes_total = int(row.get("scenes_total") or 5)
            scene_scores_num = [float(sc["score"]) for sc in clean_completed if isinstance(sc.get("score"), (int, float))]
            if dropped_completed == 0 and row.get("score") is not None:
                score = float(row["score"])
                avg_scene_score = float(row.get("avg_scene_score") or (sum(scene_scores_num) / len(scene_scores_num) if scene_scores_num else score))
            else:
                avg_scene_score = (sum(scene_scores_num) / len(scene_scores_num)) if scene_scores_num else 0.0
                score = avg_scene_score * (scenes_done / max(1, scenes_total))
            effective_scenes = kept_scenes
        else:
            if is_excluded_judge(row_judge, excluded_judges):
                legacy_filtered += 1
                continue
            if row_ts is not None and row_ts < min_run_ts:
                legacy_filtered += 1
                continue
            scenes_done = int(row.get("scenes_completed") or 0)
            scenes_total = int(row.get("scenes_total") or 5)
            scenes_passed = int(row["scenes_passed"]) if row.get("scenes_passed") is not None else scenes_done
            score = float(row.get("score") if row.get("score") is not None else (row.get("avg_scene_score") or 0.0))
            avg_scene_score = float(row.get("avg_scene_score") or score)
            effective_scenes = []

        recipe_obj = row.get("recipe") if isinstance(row.get("recipe"), dict) else {}
        econ_entry = resolve_econ_entry(recipe_id, econ_by_recipe)
        inferred = infer_metadata_from_recipe_id(recipe_id)

        model = str(recipe_obj.get("model") or row.get("model") or "")
        raw_engine = str((econ_entry or {}).get("engine") or recipe_obj.get("engine") or inferred.get("engine") or "unknown")
        engine = ENGINE_CANONICAL.get(raw_engine.strip().lower(), raw_engine)
        engine_version = (econ_entry or {}).get("engine_version") or recipe_obj.get("engine_version")
        gpu = str((econ_entry or {}).get("gpu") or recipe_obj.get("hardware_gpus") or inferred.get("gpu") or "unknown")
        weights_quant = str((econ_entry or {}).get("weights_quant") or recipe_obj.get("weights_quant") or inferred.get("weights_quant") or "unknown")
        kv_quant = str((econ_entry or {}).get("kv_quant") or recipe_obj.get("kv_quant") or inferred.get("kv_quant") or "unknown")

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
            for sc in effective_scenes
        ]

        jscores = [float(sc["judge_score"]) for sc in clean_scenes if isinstance(sc.get("judge_score"), (int, float))]
        if jscores:
            avg_judge = round(sum(jscores) / len(jscores), 2)
            peak_scene_judge = round(max(jscores), 2)
        else:
            avg_judge = round(float(row["avg_judge_score"]), 2) if row.get("avg_judge_score") is not None else None
            peak_scene_judge = avg_judge

        judges_seen = sorted({str(sc["judge_model"]) for sc in clean_scenes if sc.get("judge_model")})
        primary_judge = judges_seen[0] if judges_seen else (str(row_judge) if row_judge else None)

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
            "judge_model": primary_judge,
            "scenes_completed": scenes_done,
            "scenes_passed": scenes_passed,
            "scenes_total": scenes_total,
            "full_suite": scenes_done >= scenes_total and scenes_total > 0,
            "score": round(score, 1),
            "avg_scene_score": round(avg_scene_score, 1),
            "avg_judge_score": avg_judge,
            "peak_scene_judge_score": peak_scene_judge,
            "avg_fps": round(float(row["avg_fps"]), 1) if isinstance(row.get("avg_fps"), (int, float)) else None,
            "effective_tok_per_s": round(float(row["effective_tok_per_s"]), 1) if isinstance(row.get("effective_tok_per_s"), (int, float)) else None,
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

    # Sort full runs strictly by judge score desc, then composite score desc, then lower Wh/1M
    full_runs.sort(
        key=lambda x: (
            -float(x["avg_judge_score"] or 0.0),
            -float(x["score"]),
            float(x["wh_per_1m_out"] or 999999.0),
        )
    )
    for idx, item in enumerate(full_runs, start=1):
        item["rank"] = idx

    partial_runs.sort(
        key=lambda x: (
            -float(x["avg_judge_score"] or 0.0),
            -int(x["scenes_completed"]),
            -float(x["score"]),
        )
    )

    cutoff_iso = f"{min_run_ts[:4]}-{min_run_ts[4:6]}-{min_run_ts[6:8]}T{min_run_ts[9:11]}:{min_run_ts[11:13]}:{min_run_ts[13:15]}Z"
    return {
        "schema_version": "2.0",
        "suite": "realism-mark-v2.0",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_leaderboard_url": DEFAULT_LEADERBOARD_URL,
        "model_filter": model_filter,
        "clean_baseline_policy": {
            "min_run_timestamp": min_run_ts,
            "min_run_utc": cutoff_iso,
            "excluded_judges": list(excluded_judges),
            "canonical_judge": "gemini-4-neon-medium",
            "reason": "Full-Think reasoning replay + Gemini 4 Neon Medium visual judge clean baseline. All legacy pre-Full-Think and Opus-judged runs are purged.",
        },
        "legacy_runs_filtered_out": legacy_filtered,
        "knowledge_loop_goal": "Rank every clean Full-Think 5/5 Qwen inference-engine run by Realism Mark v2.0 Neon Medium quality, KV precision, and Wh/1M so Alexandria continuously promotes the highest-quality, fastest open inference stacks.",
        "full_runs_count": len(full_runs),
        "partial_runs_count": len(partial_runs),
        "ranked_full_runs": full_runs,
        "in_progress_partial_runs": partial_runs,
    }


def render_markdown(doc: dict[str, Any]) -> str:
    policy = doc.get("clean_baseline_policy") or {}
    lines = [
        "# Qwen Inference-Engine Quality Ranking (Realism Mark v2.0 Clean Baseline)",
        "",
        f"- **Updated (UTC):** `{doc['updated_at_utc']}`",
        f"- **Source:** [`{doc['source_leaderboard_url']}`]({doc['source_leaderboard_url']}) × [`gpu-economics.json`](../gpu-economics.json)",
        f"- **Clean Baseline Filter:** `>= {policy.get('min_run_utc', '2026-12-06T08:00:00Z')}` · Judge: `{policy.get('canonical_judge', 'gemini-4-neon-medium')}` *(strictly zero pre-Full-Think, Opus-judged, or REJECT runs)*",
        f"- **Completed Clean `5/5` Runs Ranked:** `{doc['full_runs_count']}` · **Active In-Progress Arms:** `{doc['partial_runs_count']}` *(partial arms tracked separately, never mixed into `5/5` rankings)*",
        "",
        "## Official Full-Suite (`5/5` Scenes) Engine Quality Leaderboard",
        "",
        "| Rank | Engine & Version | Weights / KV Quant | GPU Rig | Neon Judge (0-100) | Peak Scene | Realism Mark v2.0 | Peak `tok/s` | `Wh/1M` | Recipe |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    if not doc["ranked_full_runs"]:
        lines.append("| — | *Wave 3 clean Full-Think 5/5 runs currently completing — see live in-progress arms below* | — | — | — | — | — | — | — | — |")
    else:
        for r in doc["ranked_full_runs"]:
            eng = f"**{r['engine']}**" + (f" ({r['engine_version']})" if r.get("engine_version") else "")
            judge_str = f"**{r['avg_judge_score']}**" if r.get("avg_judge_score") is not None else "—"
            peak_str = f"{r['peak_scene_judge_score']}" if r.get("peak_scene_judge_score") is not None else "—"
            tps_str = f"{r['peak_decode_tps']}" if r["peak_decode_tps"] is not None else "—"
            wh_str = f"{r['wh_per_1m_out']}" if r["wh_per_1m_out"] is not None else "—"
            passed_str = f"{r.get('scenes_passed', r['scenes_completed'])}/{r['scenes_total']} pass"
            lines.append(
                f"| #{r['rank']} | {eng} | `{r['weights_quant']}` / **`{r['kv_quant']}`** | `{r['gpu']}` "
                f"| {judge_str} | {peak_str} | `{r['score']}` ({passed_str}) "
                f"| {tps_str} | {wh_str} | `{r['recipe_id']}` |"
            )

    if doc["in_progress_partial_runs"]:
        lines.extend(["", "## Live Clean In-Progress Arms (Full-Think + Gemini 4 Neon Medium, Not Yet 5/5)", ""])
        lines.append("| Engine | Weights / KV | GPU Rig | Progress | Neon Avg (0-100) | Peak Scene | Avg FPS | Recipe |")
        lines.append("|---|---|---|---|---:|---:|---:|---|")
        for p in doc["in_progress_partial_runs"]:
            judge_str = f"**{p['avg_judge_score']}**" if p.get("avg_judge_score") is not None else "—"
            peak_str = f"{p['peak_scene_judge_score']}" if p.get("peak_scene_judge_score") is not None else "—"
            fps_str = f"{p['avg_fps']}" if p.get("avg_fps") is not None else "—"
            passed_n = p.get("scenes_passed", p["scenes_completed"])
            lines.append(
                f"| `{p['engine']}` | `{p['weights_quant']}` / `{p['kv_quant']}` | `{p['gpu']}` "
                f"| `{p['scenes_completed']}/{p['scenes_total']}` ({passed_n} pass) "
                f"| {judge_str} | {peak_str} | {fps_str} | `{p['recipe_id']}` |"
            )

    lines.extend(
        [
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
    ap.add_argument("--min-run-ts", default=DEFAULT_MIN_RUN_TS, help="Minimum YYYYMMDD-HHMMSS UTC run timestamp")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "intelligence-score" / "engine-quality-ranking.json")
    ap.add_argument("--out-md", type=Path, default=REPO_ROOT / "intelligence-score" / "ENGINE-QUALITY-RANKING.md")
    args = ap.parse_args()

    lb = (
        json.loads(args.leaderboard_file.read_text(encoding="utf-8"))
        if args.leaderboard_file
        else fetch_leaderboard(args.leaderboard_url)
    )
    econ = json.loads(args.economics.read_text(encoding="utf-8"))
    doc = build_engine_quality_ranking(
        leaderboard=lb,
        econ=econ,
        model_filter=args.model_filter,
        min_run_ts=args.min_run_ts,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(doc), encoding="utf-8")
    print(
        f"Ranked {doc['full_runs_count']} clean 5/5 Qwen runs ({doc['partial_runs_count']} clean in-progress, "
        f"{doc['legacy_runs_filtered_out']} legacy filtered out) -> {args.out_json} & {args.out_md}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
