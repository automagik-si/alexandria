# Commons — Fail-Closed Distillation & Idle-Compute Gate (`commons/distill/`)

> **Honesty Status:** User-contributed Commons datasets published to date remain **`None yet`** ([`../datasets/README.md`](../datasets/README.md)). This module enforces our consent, LGPD, PII-scrubbing, withdrawal-tombstone, and idle-GPU-yielding invariants *in code* before the first opt-in Commons shard is ever assembled.

## Guarantees Enforced in [`distill_pipeline.py`](distill_pipeline.py)
1. **Two-Boundary Consent Hard Gate:** Rejects `arca_private_pod`, `user_profile`, `private_brain`, or any trace without explicit `consent_opt_in=True` on `source_lane="commons_opt_in"`.
2. **LGPD & Secret Default Exclusion:** Rejects prompt injection, API tokens, Tailscale IPs, and health/medical/legal special categories automatically.
3. **Zero-Raw-PII Scrubbing:** Applies [`../pii/brazil_validators.py`](../pii/brazil_validators.py) before storage and attaches an auditable `PiiManifest` containing zero raw PII.
4. **Cryptographic Withdrawal Tombstones:** `apply_withdrawal_tombstones` purges any withdrawn contributor or trace ID cleanly from future distillation shards.
5. **Work-Conserving Idle-GPU Scheduling:** `should_run_idle_distill` starts only below `25%` paid cluster utilization and yields immediately above `35%` or on `alex-voice` queue pressure (`> 50 ms`).

## Run Tests
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s commons/distill -v
```
