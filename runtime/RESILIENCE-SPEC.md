# Alexandria Cloud Resilience & Adversarial Network Architecture

**Born directly from live cluster saturation testing (`2026-12-05`) and the joint `recipes-lead` × `claude-fable-5-2` × `alex-lead` Rust network resilience review.**

During real concurrency sweeps (`c = 1 → 128`, `548` live requests) and multi-hour Realism Mark v2.0 runs on rental GPUs, three real-world failure modes surfaced immediately:
1. Transient upstream `404`/reset blips during worker rolling restarts killed long-running client sessions mid-edit.
2. Round-robin load balancing across a 4-GPU pool plus SGLang's default `enable_cache_report=False` yielded `0.02%` reported prefix cache hits and pushed TTFT from `1.1 s` (`c=8`) to `28.4 s` (`c=64`) while reasoning accuracy stayed `100%`.
3. Scaling beyond first-party GPUs to planetary community GPUs (Phase 2) introduces adversarial nodes that can spoof telemetry, swap cheaper weights, or inspect sensitive prompts during retries.

## Canonical Specs & Executable Reference Code
- **Data-Plane & Priority Policy:** [`resilience-policy.json`](resilience-policy.json)
- **Joint Rust Network, NATS JetStream, Telemetry & Adversarial Phase 2 Contract:** [`network-resilience-spec.json`](network-resilience-spec.json)
- **Executable Reference Implementation (`crates/arca-roster` blueprint):** [`resilience.py`](resilience.py) + [`test_resilience.py`](test_resilience.py)
- **Global Demand-Driven GPU PoPs:** [`global-pops.json`](global-pops.json) + [`edge-worker/worker.js`](edge-worker/worker.js)

## Control-Plane Backbone (Rust-First, Zero Heavy Orchestrators)
- **Day 1 — NATS JetStream (`async-nats`, `Nats-Msg-Id` dedup):** Carries three durable streams — `TELEMETRY` (`telemetry.>`), `NODE_HEALTH` (`node.health.>`), and `DEPLOY` (`deploy.>`). **Hard rule:** inference token bytes *never* touch NATS; request durability lives in the Rust gateway.
- **Global Community Scale — NKey/JWT Leaf Nodes + `iroh` QUIC NAT traversal + `restate` later:** Add `restate` (pure Rust Raft) only when multi-region community payouts outgrow JetStream + SQLite outbox. **Temporal is rejected** (non-Rust, heavy external DB, workflow-shaped rather than edge/event-shaped).

## Production Mechanisms Enforced in Code ([`resilience.py`](resilience.py))

1. **Prefix-Affinity Routing + `--enable-cache-report`:** Primary `sgl-router` cache-aware Radix-tree routing with bounded-load 64-vnode consistent hashing fallback (`prefix_key[:4096]`), spilling cleanly to the next healthy ring neighbor once `inflight == max_inflight`. All SGLang worker recipes enforce `--enable-cache-report`.
2. **3-State Circuit Breaker + 10% Retry Budget + Host-Wide Fault Drain:** Trips `OPEN` after `3` consecutive `404`/`429`/`5xx`/timeout failures, transparently retries on a sibling worker before token #1 is flushed (capped at `<= 10%` retry traffic budget to stop retry storms), sends `: ping` SSE keepalives every `10 s`, probes via real 1-token generation, and drains an entire physical host immediately (`drain_host`) on PCIe drop or `cuInit 999`.
3. **Work-Conserving Priority Admission (`alex-voice` > `alex-fast` > Paid > `alex-free`):** `alex-free` consumes `100%` of idle spare capacity with zero static rate limit and yields instantaneously (`429 Retry-After: 5`) once paid cluster utilization crosses `65%`.
4. **Graceful Worker Drain (`READY` → `DRAINING` → `OFFLINE`):** Zero new requests admitted during rolling restarts or rental GPU replacement while active SSE streams finish cleanly (up to `90 s` grace).
5. **10-Metric Router-Side Telemetry & 4-Step Arca Auto-Rollback (`RouterTelemetry` & `evaluate_canary_rollback`):** Every deploy pins an immutable `recipe_hash`, passes `eval_gate.py` + `canary_runner.py`, canaries `5%` of new sessions for `60 s`, and auto-rolls back (`weight -> 0` in `< 5 s`, `deploy.rollback` NATS event) on ANY trip: error rate `+2.0 pp` above baseline, **any** contract violation (`think_leak`, `bad_tool_call`, `empty`, `truncated`), TTFT p95 `> 1.5x` baseline, or prefix cache hit `< 70%`.
6. **Phase 2 Adversarial Community-Node Defenses (Fable 5.2 Dissent Controls):**
   - **Trusted-Router Measurement Boundary:** Metrics `1–6` and `10` are measured strictly at the trusted router; self-reported community node metrics can never poison `S7` auto-issues or `S8` `alex-finops` training traces.
   - **Hidden Known-Answer Verification Probes (`record_hidden_probe`):** Router injects hidden deterministic verification checks inside normal traffic; failed probes slash payout reputation and quarantine the community node (`OFFLINE`).
   - **Strict Trusted-Tier Routing Classes (`require_trusted_tier=True`):** Retries and spillover for sensitive tenants **never** fail over onto untrusted `community` nodes — failing closed instead of leaking prompts.

Run the resilience test suite:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s runtime -v
```
