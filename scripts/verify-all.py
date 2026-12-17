#!/usr/bin/env python3
"""Unified verification gate for the Alexandria monorepo.

Runs:
1. All Python unit test suites (12 modules across catalog, CLI, cognition, commons, intelligence-score, runtime, web)
2. JSON parse & structural validation across all canonical feeds
3. Scrolls index path integrity check (scrolls.json -> real files)
4. Pricing generator smoke tests (table, litellm, open-json)
5. Freshness checks for Open Intelligence Model Cards, /open.json transparency feed, and SHA-256 anti-erasure manifest
6. Relative Markdown link integrity audit across repository documentation
7. FinOps RLVR seed trace validation
8. Fail-closed public privacy check (scripts/privacy-check.py)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_JSON_FILES = [
    "alex-catalog.json",
    "catalog/compute-manifests.json",
    "catalog/schemas/alex-usage-v1.schema.json",
    "catalog/fixtures/alex-usage-v1.sample.json",
    "catalog/schemas/alex-entitlement-create-v1.schema.json",
    "catalog/schemas/alex-entitlement-v1.schema.json",
    "catalog/fixtures/alex-entitlement-create-v1.sample.json",
    "catalog/fixtures/alex-entitlement-created-v1.sample.json",
    "catalog/fixtures/alex-entitlement-list-v1.sample.json",
    "catalog/schemas/alex-intent-create-v1.schema.json",
    "catalog/schemas/alex-intent-v1.schema.json",
    "catalog/schemas/alex-intent-confirm-v1.schema.json",
    "catalog/fixtures/alex-intent-create-v1.sample.json",
    "catalog/fixtures/alex-intent-v1.sample.json",
    "catalog/fixtures/alex-intent-confirm-v1.sample.json",
    "recipes.json",
    "gpu-economics.json",
    "jerry-pools.json",
    "canaries.json",
    "scrolls.json",
    "scrolls-manifest.sha256.json",
    "sustainability/grid-factors.json",
    "web/brand/tokens.json",
    "web/brand/triskle-family/triskle-family.json",
    "intelligence-score/heldout_prompts.json",
    "intelligence-score/baselines/2026-12-05-qwen4-live-baseline.json",
    "intelligence-score/baselines/2026-12-05-qwen4-live-post-fix.json",
    "intelligence-score/engine-quality-ranking.json",
    "intelligence-score/pillar-receipts.json",
    "intelligence-score/quant_benchmarks.json",
    "intelligence-score/frontier-landscape.json",
    "intelligence-score/open-benchmarks-platform-spec.json",
    "intelligence-score/arenas/plain-clarity-prompts.json",
    "intelligence-score/arenas/live-app-craft-prompts.json",
    "intelligence-score/alex-bench.json",
    "intelligence-score/final-answer-slop-spec.json",
    "intelligence-score/alex-bench-ptbr-spec.json",
    "intelligence-score/alex-evolution.json",
    "intelligence-score/aa-visual-benchmarks.json",
    "intelligence-score/decision-routers.json",
    "intelligence-score/power-trio-bench.json",
    "intelligence-score/cluster-capacity/2026-12-05-cluster-saturation.json",
    "intelligence-score/cluster-capacity/2026-12-06-radix-cache-proof.json",
    "intelligence-score/receipts/MANIFEST.json",
    "intelligence-score/receipts/exp_e0_r7_pareto_and_e0c5.json",
    "intelligence-score/receipts/e0_k16_and_w1_receipt.json",
    "intelligence-score/receipts/k16_xhigh_token_alpha_receipt.json",
    "intelligence-score/receipts/exp_k3b_stemkey_scorecard_v2.json",
    "runtime/global-pops.json",
    "runtime/resilience-policy.json",
    "runtime/network-resilience-spec.json",
    "runtime/elastic-scaling-contract.json",
    "runtime/harness-serving-contract.json",
    "runtime/alex-agent/alex-agent-spec.json",
    "runtime/alex-cyber-playbooks.json",
    "runtime/alex-plugin-spec.json",
    "runtime/automagik-cx-role-spec.json",
    "runtime/status-page/status-services.json",
    "runtime/status-page/status-doctor-spec.json",
    "cognition/decide/thesis1-qwen4-experts-spec.json",
    "cognition/voice/voice-pipeline-spec.json",
    "tools/alex-roster/pricing-feed-contract.json",
    "cognition/voice/cekura/cekura-suite-matrix.json",
    "models/tts/tts-adoption-spec.json",
    "finops-playbook.json",
    "web/model-cards/model-cards.json",
    "web/open-json/open-json-schema.json",
    "web/open-json/open.json",
]

TEST_DIRS = [
    "scripts",
    "catalog",
    "benchmarks/crush-luna-v1",
    "recipes",
    "tools/alex-roster",
    "tools/alex-cli",
    "tools/brain-seed",
    "tools/economics",
    "tools/worker-images",
    "cognition/decide",
    "cognition/past",
    "cognition/voice",
    "cognition/ocr",
    "models/tts",
    "models/tts/voxcpm2-lora/tests",
    "commons/pii",
    "commons/distill",
    "intelligence-score",
    "runtime",
    "runtime/edge-worker",
    "runtime/status-page",
    "runtime/alex-agent",
    "sustainability",
    "web/model-cards",
    "web/open-json",
]

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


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


def verify_relative_markdown_links() -> None:
    print("\n==> Audit relative Markdown links across documentation")
    broken: list[str] = []
    checked = 0
    for md_path in sorted(REPO_ROOT.rglob("*.md")):
        if ".git" in md_path.parts:
            continue
        in_fence = False
        for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in MD_LINK_RE.finditer(line):
                raw_target = m.group(1).strip()
                if (
                    not raw_target
                    or raw_target.startswith(("http://", "https://", "mailto:", "#", "file://"))
                    or "{" in raw_target
                ):
                    continue
                target_path = raw_target.split("#", 1)[0].split("?", 1)[0]
                if not target_path:
                    continue
                checked += 1
                resolved = (md_path.parent / target_path).resolve()
                if not resolved.exists():
                    rel_md = md_path.relative_to(REPO_ROOT)
                    broken.append(f"  {rel_md}:{lineno} -> {raw_target}")
    if broken:
        raise SystemExit("FAILED: broken relative Markdown links found:\n" + "\n".join(broken))
    print(f"  OK {checked} relative Markdown links verified across repository")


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
                assert len(parsed["models"]) >= 25
        print(f"  OK --format {fmt} ({len(proc.stdout)} bytes)")


def main() -> int:
    for test_dir in TEST_DIRS:
        run_step(
            f"Unit tests: {test_dir}",
            [sys.executable, "-m", "unittest", "discover", "-s", test_dir, "-v"],
        )

    verify_json_and_scrolls()
    verify_relative_markdown_links()
    verify_pricing_outputs()
    run_step(
        "Validate Alexandria compute manifests (arca-compute-manifest-v1)",
        [sys.executable, "catalog/validate_compute_manifests.py", "--check"],
    )
    run_step(
        "Validate RFC-0018 usage contract (alex.usage.v1)",
        [sys.executable, "catalog/validate_usage_contract.py", "--check"],
    )
    run_step(
        "Validate RFC-0019 MicroVM entitlement contracts (alex.entitlement.v1)",
        [sys.executable, "catalog/validate_entitlement_contract.py", "--check"],
    )
    run_step(
        "Validate RFC-0020 Safe Billing & Consent Mutation contracts (alex.intent.v1)",
        [sys.executable, "catalog/validate_intent_contract.py", "--check"],
    )
    run_step(
        "Self-test RFC-0020 billing adversarial eval release grader (alex-eval-billing-v1)",
        [sys.executable, "intelligence-score/billing_eval_grader.py", "--self-test"],
    )
    run_step(
        "Verify consolidated recipes/README.md freshness",
        [sys.executable, "recipes/build_recipes_readme.py", "--check"],
    )
    run_step(
        "Verify Open Intelligence model cards freshness",
        [sys.executable, "tools/alex-roster/generate_model_cards.py", "--check"],
    )
    run_step(
        "Verify /open.json transparency feed freshness",
        [sys.executable, "web/open-json/generate_open_json.py", "--check"],
    )
    run_step(
        "Verify anti-erasure SHA-256 content manifest",
        [sys.executable, "scripts/generate_manifest.py", "--check"],
    )
    run_step(
        "Validate FinOps RLVR seed traces (zero PII/IP/secret/host leak)",
        [
            sys.executable,
            "tools/finops/validate_trace.py",
            "tools/finops/seed_traces_2026_12_05.jsonl",
            "tools/finops/seed_traces_2026_12_06.jsonl",
        ],
    )
    run_step(
        "Validate benchmark quantization receipts (bench_receipt_v1 anti-contamination & honesty gate)",
        [
            sys.executable,
            "intelligence-score/benchmark_trace_contract.py",
            "validate",
            "intelligence-score/quant_benchmarks.json",
        ],
    )
    run_step(
        "Validate Open Human Arena humanitarian prompt decks (realism-bench schema + bilingual anti-leak)",
        [
            sys.executable,
            "intelligence-score/arena_manifest_builder.py",
            "validate-deck",
            "intelligence-score/arenas/plain-clarity-prompts.json",
            "intelligence-score/arenas/live-app-craft-prompts.json",
        ],
    )
    run_step("Fail-closed public privacy check", [sys.executable, "scripts/privacy-check.py"])

    print("\nALL ALEXANDRIA VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
