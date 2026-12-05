# Alexandria Cloud Resilience Architecture

**Born directly from live cluster saturation testing (`2026-12-05`).**

During real concurrency sweeps (`c = 1 → 64+`) and multi-hour Realism Mark v2.0 runs on rental GPUs, two real-world failure modes showed up immediately:
1. Transient upstream `404`/reset blips during worker rolling restarts killed long-running client sessions mid-edit.
2. Round-robin load balancing across a 4-GPU pool sprayed identical 8K prefixes across all 4 cards (`0%` prefix cache hits), pushing TTFT from `1.1 s` (`c=8`) to `28.4 s` (`c=64`) while accuracy stayed `100%`.

## The 5 Resilience Mechanisms Enforced in Code ([`resilience.py`](resilience.py) & [`resilience-policy.json`](resilience-policy.json))

1. **Bounded-Load Prefix-Affinity Consistent Hashing:** Hashes the first 4 KB of the prompt/session prefix onto a 64-vnode consistent ring so identical system/conversation prefixes hit the **same** GPU worker (recovering 80–95% Radix/KV prefix cache hits), spilling cleanly to the next healthy ring neighbor once `inflight == max_inflight`.
2. **3-State Per-Worker Circuit Breaker + Pre-First-Token Transparent Failover:** Trips `OPEN` after `2` consecutive `404`/`429`/`5xx`/timeout failures, transparently retries on a sibling worker if an error happens **before token #1 is flushed**, and re-admits via `HALF_OPEN` canary probe after `30 s`.
3. **Work-Conserving Priority Admission (`alex-voice` > `alex-fast` > Paid > `alex-free`):** `alex-free` consumes `100%` of idle spare capacity with zero static rate limit and yields instantaneously (`429 Retry-After: 5`) once paid cluster utilization crosses `65%`, so free surges never degrade paid TTFT.
4. **Graceful Worker Drain (`READY` → `DRAINING` → `OFFLINE`):** Zero new requests admitted during rolling restarts or rental GPU replacement while active SSE streams finish cleanly (up to `90 s` grace).
5. **Cross-Tier & Cross-PoP Spillover (`global-pops.json` + Cloudflare Worker):** Paid overload spills across warm sibling pools / regional anchors while Jerry boots fresh pre-baked workers (`< 120 s` from R2).

Run the resilience test suite:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s runtime -v
```
