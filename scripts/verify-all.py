#!/usr/bin/env python3
"""Unified verification gate for the Alexandria monorepo.

Runs:
1. All Python unit test suites (tools/alex-roster, cognition/decide, commons/pii)
2. JSON parse & structural validation across all canonical feeds
3. Scrolls index path integrity check (scrolls.json -> real files)
4. Pricing generator smoke tests (table, litellm, open-json)
5. Fail-closed public privacy check (scripts/privacy-check.py)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_JSON_FILES = [
    "alex-catalog.json",
    "recipes.json",
    "gpu-economics.json",
    "jerry-pools.json",
    "canaries.json",
    "scrolls.json",
    "sustainability/grid-factors.json",
    "web/brand/tokens.json",
    "intelligence-score/heldout_prompts.json",
    "intelligence-score/baselines/2026-12-05-qwen4-live-baseline.json",
    "intelligence-score/baselines/2026-12-05-qwen4-live-post-fix.json",
    "intelligence-score/engine-quality-ranking.json",
    "intelligence-score/cluster-capacity/2026-12-05-cluster-saturation.json",
    "runtime/global-pops.json",
    "runtime/resilience-policy.json",
    "runtime/network-resilience-spec.json",
    "finops-playbook.json",
    "web/model-cards/model-cards.json",
]

TEST_DIRS = [
    "tools/alex-roster",
    "tools/alex-cli",
    "cognition/decide",
    "commons/pii",
    "intelligence-score",
    "runtime",
    "runtime/edge-worker",
    "web/model-cards",
]


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n==> {label}")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    if proc.returncode != 0:
        raise SystemExit(f"FAILED: {label} (exit {proc.returncode})")


def verify_json_and_scrolls() -> None:
    print("\n==> Validate canonical JSON files & scrolls.json integrity")
    for rel in CANONICAL_JSON_FILES:
        path = REPO_ROOT / rel
        if not path.is_file():
            raise SystemExit(f"FAILED: missing canonical JSON file {rel}")
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"FAILED: invalid JSON in {rel}: {exc}")
        print(f"  OK {rel}")

    scrolls_doc = json.loads((REPO_ROOT / "scrolls.json").read_text(encoding="utf-8"))
    scrolls = scrolls_doc.get("scrolls", [])
    if not scrolls:
        raise SystemExit("FAILED: scrolls.json has no entries")
    seen_ids: set[str] = set()
    for entry in scrolls:
        sid = entry["id"]
        if sid in seen_ids:
            raise SystemExit(f"FAILED: duplicate scroll id {sid}")
        seen_ids.add(sid)
        target = REPO_ROOT / entry["path"]
        if not target.is_file():
            raise SystemExit(f"FAILED: scroll {sid} points to missing file {entry['path']}")
    print(f"  OK scrolls.json ({len(scrolls)} scrolls verified on disk)")


def verify_pricing_outputs() -> None:
    print("\n==> Smoke-test generate_litellm_pricing.py (table, litellm, open-json)")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    script = str(REPO_ROOT / "tools/alex-roster/generate_litellm_pricing.py")
    for fmt in ("table", "litellm", "open-json"):
        proc = subprocess.run(
            [sys.executable, script, "--format", fmt],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        if fmt in ("litellm", "open-json"):
            parsed = json.loads(proc.stdout)
            if fmt == "open-json":
                assert (
                    parsed["fair_economics"]["carbon_credits"]["status"]
                    == "proposal_until_first_public_receipt"
                )
                assert len(parsed["models"]) >= 24
        print(f"  OK --format {fmt} ({len(proc.stdout)} bytes)")


def main() -> int:
    for test_dir in TEST_DIRS:
        run_step(
            f"Unit tests: {test_dir}",
            [sys.executable, "-m", "unittest", "discover", "-s", test_dir, "-v"],
        )

    verify_json_and_scrolls()
    verify_pricing_outputs()
    run_step(
        "Verify Open Intelligence model cards freshness",
        [sys.executable, "tools/alex-roster/generate_model_cards.py", "--check"],
    )
    run_step(
        "Validate FinOps RLVR seed traces (zero PII/IP/secret/host leak)",
        [sys.executable, "tools/finops/validate_trace.py", "tools/finops/seed_traces_2026_12_05.jsonl"],
    )
    run_step("Fail-closed public privacy check", [sys.executable, "scripts/privacy-check.py"])

    print("\nALL ALEXANDRIA VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
