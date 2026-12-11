#!/usr/bin/env python3
"""Paired Statistical Gates, Direct GPU Cost Calculator, & Offline Receipt Verifier for Crush Luna v1.

Zero third-party dependencies (pure Python 3.12 stdlib).
Accepts `alex-router-receipt-v1` JSONL rows (including `completion_tokens`, optional
`cached_tokens` defaulting to 0, `prompt_tokens`, `config_sha256`, `arm_id`, `wall_ms`,
`escalated`, `spin_loop_cut`, and fail-closed `passed` handling).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

Z_95 = 1.959963984540054


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided paired McNemar binomial p-value using `math.comb` (zero scipy).

    Args:
        b: count where Arm A failed and Arm B passed (gains).
        c: count where Arm A passed and Arm B failed (regressions).
    """
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative: b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k_min = min(b, c)
    # Exact binomial two-sided tail P(|X - n/2| >= |b - n/2|) = 2 * sum_{k=0}^{k_min} C(n, k) / 2^n
    # Use log-domain or exact integer sum scaled by 2**n safely for large n.
    tail_num = sum(math.comb(n, k) for k in range(0, k_min + 1))
    # Compute 2 * tail_num / 2^n cleanly via ldexp
    p_two = math.ldexp(float(tail_num), 1 - n)
    return min(1.0, p_two)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order and monotonicity."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if p < 0.0 or p > 1.0:
            raise ValueError(f"p-value out of [0, 1]: {p}")
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def _wilson_bounds(k: int, n: int, z: float) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def newcombe_paired_ci(
    a: int,
    b: int,
    c: int,
    d: int,
    z: float = Z_95,
) -> Tuple[float, float]:
    """Newcombe (1998) Method 10 paired proportion difference confidence interval (p_B - p_A).

    Contingency table over matched pairs (n = a + b + c + d):
        a: both A and B passed
        b: A failed, B passed (Arm B gain)
        c: A passed, B failed (Arm A only)
        d: both A and B failed

    Returns:
        (ci_low, ci_high) for `p_B - p_A = (b - c) / n`, clamped to `[-1.0, 1.0]`.
    """
    if min(a, b, c, d) < 0:
        raise ValueError(f"Counts must be non-negative: {(a, b, c, d)}")
    n = a + b + c + d
    if n == 0:
        return (0.0, 0.0)

    # Marginal counts: Arm B passed = a + b; Arm A passed = a + c
    k_b = a + b
    k_a = a + c
    p_b = k_b / n
    p_a = k_a / n
    diff = p_b - p_a

    l_b, u_b = _wilson_bounds(k_b, n, z)
    l_a, u_a = _wilson_bounds(k_a, n, z)

    # Paired correlation phi (Newcombe Method 10, continuity-safe)
    denom_sq = float((a + b) * (c + d) * (a + c) * (b + d))
    if denom_sq <= 0.0:
        phi = 0.0
    else:
        num = abs(a * d - b * c) - n / 2.0
        phi = max(0.0, num) / math.sqrt(denom_sq)
        if (a * d - b * c) < 0:
            phi = -phi

    dl_b = p_b - l_b
    du_b = u_b - p_b
    dl_a = p_a - l_a
    du_a = u_a - p_a

    # Paired variance components
    rad_lo = max(0.0, dl_b * dl_b - 2.0 * phi * dl_b * du_a + du_a * du_a)
    rad_hi = max(0.0, dl_a * dl_a - 2.0 * phi * dl_a * du_b + du_b * du_b)

    ci_lo = max(-1.0, diff - math.sqrt(rad_lo))
    ci_hi = min(1.0, diff + math.sqrt(rad_hi))
    return (ci_lo, ci_hi)


def compute_direct_gpu_cost_per_solved(
    hourly_rate_usd: float,
    agg_tok_s: float,
    utilization: float,
    total_out_tokens: int,
    n_solved: int,
) -> Optional[float]:
    """Exact pre-margin Direct GPU Cost per independently solved task.

    Formula:
        Direct GPU Cost (pre-margin) =
            ($/hr / (agg_tok_s * utilization * 3600)) * actual_output_tokens / independently_solved_tasks

    Returns `None` (never a finite number or inf) when `n_solved <= 0` or parameters are invalid.
    """
    if n_solved <= 0:
        return None
    if hourly_rate_usd < 0.0 or agg_tok_s <= 0.0 or utilization <= 0.0 or total_out_tokens < 0:
        return None
    effective_tok_per_hour = float(agg_tok_s) * float(utilization) * 3600.0
    usd_per_output_token = float(hourly_rate_usd) / effective_tok_per_hour
    return (usd_per_output_token * float(total_out_tokens)) / float(n_solved)


def _is_valid_pass(row: Dict[str, Any]) -> bool:
    """Fail-closed receipt pass check: invalid/timeout/truncated/error rows MUST count as failures."""
    if row.get("error") or row.get("timeout") or row.get("truncated") or row.get("invalid"):
        return False
    status = str(row.get("status") or "").strip().lower()
    if status in ("timeout", "error", "truncated", "invalid", "fail", "failed"):
        return False
    return bool(row.get("passed") is True)


def load_receipt_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    """Load per-item evaluation receipts (`alex-router-receipt-v1` or compatible JSONL)."""
    records: Dict[str, Dict[str, Any]] = {}
    for lineno, raw_ln in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        ln = raw_ln.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        item_id = str(obj.get("id") or obj.get("task_id") or "")
        if not item_id:
            raise ValueError(f"{path}:{lineno}: missing 'id' or 'task_id'")
        if item_id in records:
            raise ValueError(f"{path}:{lineno}: duplicate item id '{item_id}'")
        # Normalize optional alex-router-receipt-v1 fields safely
        normalized = dict(obj)
        normalized["id"] = item_id
        normalized["cached_tokens"] = int(obj.get("cached_tokens") or 0)
        normalized["prompt_tokens"] = int(obj.get("prompt_tokens") or 0)
        normalized["completion_tokens"] = int(
            obj.get("completion_tokens")
            if obj.get("completion_tokens") is not None
            else (obj.get("output_tokens") or 0)
        )
        normalized["passed"] = _is_valid_pass(obj)
        records[item_id] = normalized
    return records


def compare_arms(
    arm_a_rows: Dict[str, Dict[str, Any]],
    arm_b_rows: Dict[str, Dict[str, Any]],
    *,
    battery_pins: Optional[Dict[str, Any]] = None,
    hardware_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run paired McNemar + Newcombe 95% CI + Holm-Bonferroni across overall & per-stratum slices."""
    keys_a = set(arm_a_rows.keys())
    keys_b = set(arm_b_rows.keys())
    if keys_a != keys_b:
        missing_b = sorted(keys_a - keys_b)[:5]
        missing_a = sorted(keys_b - keys_a)[:5]
        raise ValueError(
            f"Paired item ID mismatch: len(A)={len(keys_a)}, len(B)={len(keys_b)}, "
            f"missing_in_B={missing_b}, missing_in_A={missing_a}"
        )
    if battery_pins and len(keys_a) != int(battery_pins["total_items"]):
        raise ValueError(
            f"Item count {len(keys_a)} does not match frozen battery_pins total_items={battery_pins['total_items']}"
        )

    def summarize_slice(ids: Sequence[str]) -> Dict[str, Any]:
        a = b = c = d = 0
        tok_a = tok_b = 0
        cached_a = cached_b = 0
        esc_b = spin_b = 0
        for iid in ids:
            ra = arm_a_rows[iid]
            rb = arm_b_rows[iid]
            pa = bool(ra["passed"])
            pb = bool(rb["passed"])
            if pa and pb:
                a += 1
            elif (not pa) and pb:
                b += 1
            elif pa and (not pb):
                c += 1
            else:
                d += 1
            tok_a += int(ra["completion_tokens"])
            tok_b += int(rb["completion_tokens"])
            cached_a += int(ra["cached_tokens"])
            cached_b += int(rb["cached_tokens"])
            if rb.get("escalated"):
                esc_b += 1
            if rb.get("spin_loop_cut"):
                spin_b += 1
        n = a + b + c + d
        n_a = a + c
        n_b = a + b
        ci_lo, ci_hi = newcombe_paired_ci(a, b, c, d)
        p_val = mcnemar_exact(b, c)
        res: Dict[str, Any] = {
            "n": n,
            "contingency": {"both_pass_a": a, "b_only_wins_b": b, "a_only_wins_c": c, "both_fail_d": d},
            "arm_a_solved": n_a,
            "arm_b_solved": n_b,
            "arm_a_rate": round(n_a / n, 6) if n else 0.0,
            "arm_b_rate": round(n_b / n, 6) if n else 0.0,
            "delta_rate": round((n_b - n_a) / n, 6) if n else 0.0,
            "newcombe_95_ci": [round(ci_lo, 6), round(ci_hi, 6)],
            "mcnemar_p_two_sided": p_val,
            "arm_a_completion_tokens": tok_a,
            "arm_b_completion_tokens": tok_b,
            "arm_a_cached_tokens": cached_a,
            "arm_b_cached_tokens": cached_b,
            "arm_b_escalation_rate": round(esc_b / n, 6) if n else 0.0,
            "arm_b_spin_loop_cut_rate": round(spin_b / n, 6) if n else 0.0,
        }
        if hardware_profiles:
            costs: Dict[str, Dict[str, Optional[float]]] = {}
            for pname, prof in hardware_profiles.items():
                rate = float(prof["hourly_rate_usd"])
                tps = float(prof["agg_tok_s"])
                util = float(prof["utilization"])
                c_a = compute_direct_gpu_cost_per_solved(rate, tps, util, tok_a, n_a)
                c_b = compute_direct_gpu_cost_per_solved(rate, tps, util, tok_b, n_b)
                costs[pname] = {
                    "arm_a_direct_gpu_usd_per_solved": round(c_a, 6) if c_a is not None else None,
                    "arm_b_direct_gpu_usd_per_solved": round(c_b, 6) if c_b is not None else None,
                }
            res["direct_gpu_cost_pre_margin"] = costs
        return res

    all_ids = sorted(keys_a)
    overall = summarize_slice(all_ids)

    by_stratum: Dict[str, List[str]] = {}
    for iid in all_ids:
        st = str(arm_a_rows[iid].get("stratum") or arm_b_rows[iid].get("stratum") or "unknown")
        by_stratum.setdefault(st, []).append(iid)

    stratum_names = sorted(by_stratum.keys())
    strata_reports = {st: summarize_slice(by_stratum[st]) for st in stratum_names}
    raw_ps = [strata_reports[st]["mcnemar_p_two_sided"] for st in stratum_names]
    adj_ps = holm_bonferroni(raw_ps)
    for st, p_adj in zip(stratum_names, adj_ps):
        strata_reports[st]["mcnemar_p_holm"] = p_adj

    return {
        "schema_version": "crush-luna-paired-report-v1",
        "overall": overall,
        "strata": strata_reports,
    }


def verify_receipts_manifest(manifest_path: Path) -> Tuple[bool, List[str]]:
    """Offline SHA-256 verifier supporting both `SHA256SUMS` text files and JSON manifests."""
    errors: List[str] = []
    base_dir = manifest_path.parent
    raw = manifest_path.read_text(encoding="utf-8")

    entries: List[Tuple[str, str]] = []
    if manifest_path.suffix.lower() == ".json":
        doc = json.loads(raw)
        if "files" in doc and isinstance(doc["files"], list):
            for f in doc["files"]:
                entries.append((str(f["sha256"]), str(f["path"])))
        elif "tasks_lock_sha256" in doc and "tasks_lock_filename" in doc:
            entries.append((str(doc["tasks_lock_sha256"]), str(doc["tasks_lock_filename"])))
        else:
            return False, [f"Unrecognized JSON receipt manifest schema in {manifest_path}"]
    else:
        for lineno, line in enumerate(raw.splitlines(), start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split(None, 1)
            if len(parts) != 2:
                errors.append(f"{manifest_path}:{lineno}: malformed SHA256SUMS line")
                continue
            expected_hex, rel_file = parts[0].strip(), parts[1].strip().lstrip("*")
            entries.append((expected_hex, rel_file))

    if not entries:
        return False, [f"No file entries found in {manifest_path}"]

    for expected_hex, rel_file in entries:
        target = base_dir / rel_file
        if not target.is_file():
            errors.append(f"MISSING: {rel_file}")
            continue
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_hex != expected_hex:
            errors.append(f"SHA256 MISMATCH: {rel_file} ({actual_hex} != {expected_hex})")

    return (len(errors) == 0), errors


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-a", type=Path, help="Baseline arm receipts JSONL")
    ap.add_argument("--arm-b", type=Path, help="Candidate arm receipts JSONL")
    ap.add_argument("--battery-pins", type=Path, help="Frozen battery_pins.json")
    ap.add_argument("--arms-config", type=Path, help="Optional arms.yaml (JSON-valid) for hardware profiles")
    ap.add_argument("--out", type=Path, help="Optional path to write paired JSON report")
    ap.add_argument("--verify-receipts", type=Path, help="Offline verify SHA256SUMS or JSON receipt manifest")
    args = ap.parse_args(argv)

    if args.verify_receipts:
        ok, errs = verify_receipts_manifest(args.verify_receipts)
        if not ok:
            for e in errs:
                print(f"ERROR: {e}")
            return 1
        print(f"RECEIPTS VERIFY PASS: {args.verify_receipts}")
        return 0

    if not (args.arm_a and args.arm_b):
        ap.error("--arm-a and --arm-b are required unless --verify-receipts is given")

    pins = json.loads(args.battery_pins.read_text(encoding="utf-8")) if args.battery_pins else None
    hw_profiles = None
    if args.arms_config:
        cfg = json.loads(args.arms_config.read_text(encoding="utf-8"))
        hw_profiles = cfg.get("hardware_profiles")

    rows_a = load_receipt_jsonl(args.arm_a)
    rows_b = load_receipt_jsonl(args.arm_b)
    report = compare_arms(rows_a, rows_b, battery_pins=pins, hardware_profiles=hw_profiles)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
