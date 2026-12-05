# Alexandria Global Inference CDN — Demand-Driven GPU PoPs

**Goal:** Deliver sub-130 ms voice TTFT and blazing streaming worldwide as demand appears on new continents — **with zero idle GPU burn and zero hyperscaler lock-in.**

## 1. Physics Proof (Measured Live on `https://llm.automagik.si/v1`, `2026-12-05`)

Two sequential `alex-voice` streaming requests over **one reused HTTP/2 connection**:

| Request | DNS | TCP | TLS | TTFB | Total |
|---|---:|---:|---:|---:|---:|
| Req 1 (cold handshake) | `19 ms` | `31 ms` | `49 ms` | `878 ms` | `887 ms` |
| Req 2 (reused HTTP/2) | **`0 ms`** | **`0 ms`** | **`0 ms`** | **`367 ms`** | `409 ms` |

What this proves:
1. **Cloudflare Anycast already terminates TLS locally in ~49 ms** (and **`0 ms`** on reused HTTP/2, HTTP/3, or WebSocket/WebRTC connections).
2. **Inter-token streaming has zero extra RTT** once token #1 arrives (`250–475 tok/s`).
3. **Per-turn TTFT cannot beat the speed of light:** `367 ms` on a reused connection is `1×` intercontinental RTT + gateway hops + `~92 ms` GPU TTFT. To get `< 130 ms` global voice latency, the **gateway + GPU must sit in the user's continent** — never hairpinning `São Paulo → US/EU LiteLLM → São Paulo GPU`.

---

## 2. Sovereign Infrastructure Boundary

- **Trusted External Network & Edge Primitives (ONLY 2):**
  1. **Cloudflare** (cheap global edge):
     - **Workers** — geo-routing (`request.cf.continent` / `country`), Thesis 1 session-to-PoP stickiness, zero-cold-start fallback, async Jerry wakeup via `ctx.waitUntil`.
     - **Workers KV** — `< 10 ms` global read cache of active PoP registry (`ready`/`warming`/`cold`), SHA-256 hashed API-key metadata (zero cleartext keys), and catalog price version.
     - **Tunnel (`cloudflared`)** — outbound-only encrypted tunnel per regional PoP (zero exposed public GPU worker ports).
     - **R2 (`$0` egress)** — regional mirror cache for open weights, pre-baked OCI worker layers (`tools/worker-images/`), and scrolls.
     - **Durable Objects** *(optional Phase 2)* — per-region wakeup debounce & sticky session map.
  2. **Tailscale** — private WireGuard mesh (`tag:gpu-worker`) connecting each regional `arca-roster` gateway to its local GPU workers.
- **Everything Else Stays 100% Self-Hosted (Own Infrastructure):**
  - `id.automagik.si` (Automagik ID SSO)
  - `arca` (`crates/arca-roster`, `llm-auth-gate`, compute control plane)
  - `akasha` (Token Farm, billing ledger, Jerry autoscaler, user progressive profile)
  - `alexandria` (open catalog, scrolls, Fair Economics pricing, PII scrubber, eval gate)

---

## 3. Request Lifecycle & Demand-Driven Wakeup

```text
User (e.g., Lisbon / EU)
   │  <15ms TLS @ nearest Cloudflare PoP (LIS)
   ▼
Cloudflare Worker (`runtime/edge-worker/worker.js`)
   ├─ Reads `X-Alex-Pop` (if warm session >4K ctx -> MUST stay pinned to original PoP!)
   ├─ Reads Cloudflare KV `POP_REGISTRY` (<10ms global read)
   │    ├─ If `eu-north` == "ready"  ──▶ Forward via `eu-north` Cloudflare Tunnel
   │    │                                 ──▶ local `arca-roster` ──▶ Tailscale local GPU (Norway 20 gCO2e/kWh!)
   │    └─ If `eu-north` == "cold"   ──▶ Immediately serve via nearest warm anchor (`us-east`)
   │                                      AND `ctx.waitUntil` POST to Jerry/Akasha wakeup hook
   │                                      ──▶ Jerry boots pre-baked OCI worker (<120s from R2)
   │                                      ──▶ Passes `canaries.json` + `<think>` leak check
   │                                      ──▶ Control plane flips KV `eu-north` = "ready"
   │                                      ──▶ New EU sessions pin locally (<130ms voice TTFT!)
   ▼
Idle >25 min on on-demand PoP ──▶ Jerry drains gracefully & scales back to 0 GPUs
```

## 4. Machine-Readable Spec & Reference Worker

- Canonical PoP topology & clean-grid priorities: [`global-pops.json`](global-pops.json)
- Reference Cloudflare Worker edge geo-router: [`edge-worker/worker.js`](edge-worker/worker.js)
- Automated invariant & routing tests: [`edge-worker/test_pop_routing.py`](edge-worker/test_pop_routing.py)

## 5. Sibling Lead Contracts

- **`arca` (`crates/arca-roster`):** Regional lightweight gateway binary runs beside each active PoP's GPU pool (no double-hop back to central LiteLLM), validates keys against synced SHA-256 table / primary control plane, and streams usage receipts async back to Akasha.
- **`inference-recipes` / `jerry-pools.json`:** Regional Vast.ai / bare-metal SKU filters matching `preferred_countries` in `global-pops.json` + R2 weight cache URLs.
- **`akasha` (Jerry):** Exposes authenticated `POST /internal/jerry/pop-wakeup` endpoint triggered asynchronously by the Cloudflare Worker; updates Cloudflare KV `POP_REGISTRY` once a newly woken PoP passes `canaries.json`; feeds each PoP's real `grid_region` (`NO`, `BR`, `FR`, `US`, `GLOBAL_CONSERVATIVE`) into energy/carbon accounting.
