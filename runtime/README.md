# Runtime, Pools, Canaries & Arca Rust Roster

Everything needed to operate reliable, low-latency open-weight GPU pools and manage the Alex roster cleanly in Rust.

## Components

1. **Dynamic 5-Tier Pool Policy — [`../jerry-pools.json`](../jerry-pools.json)**
   - Defines `alex-fast`, `alex-swarm`, `alex-eco`, `alex-vision`, and `alex-voice` (`enable_thinking=false` enforced for sub-100ms Pipecat voice streams), exact Vast.ai SKU filters (`CMP 170HX 64GB` `gpu_ram >= 60000`, `RTX 5090`, `RTX PRO 6000 Max-Q`), zero-cold-start anchors (`min_anchor_gpus = 1`), and Warm Standby `N+1`.
2. **Deterministic Admission & Stealth Health Canaries — [`../canaries.json`](../canaries.json)**
   - 3-prompt canary gate verifying throughput, formatting/reasoning correctness, and network egress before any GPU worker joins a live pool.
3. **Pre-Baked Multi-Arch OCI Worker Images — [`../tools/worker-images/`](../tools/worker-images/README.md)**
   - Pre-compiled `sm_80;sm_89;sm_120` Strata & SGLang worker images targeting `< 120 s` time-to-ready.
4. **Live Metrics TUI — [`../tools/vllm-scope/`](../tools/vllm-scope/README.md)**
   - Zero-Prometheus interactive terminal dashboard for ~70 live vLLM `/metrics`.
5. **Arca Rust Roster Crate Spec — [`../tools/alex-roster/ARCA-ROSTER-RUST-SPEC.md`](../tools/alex-roster/ARCA-ROSTER-RUST-SPEC.md)**
   - Complete implementation blueprint for `crates/arca-roster` in `automagik-si/arca` (Rust Edition 2024, `unsafe_code = "forbid"`, integer pico-USD pricing, license allowlist hard-gate, work-conserving `alex-free` VTC scheduling, and Thesis 1 `router_auto.rs`).
6. **Global Inference CDN (Demand-Driven Regional GPU PoPs) — [`global-pops.json`](global-pops.json) · [`GLOBAL-POPS-SPEC.md`](GLOBAL-POPS-SPEC.md) · [`edge-worker/worker.js`](edge-worker/worker.js)**
   - Sovereign architecture allowing only **Cloudflare** (Workers, KV, Tunnel, `$0`-egress R2) + **Tailscale** (`tag:gpu-worker`) externally while keeping `id.automagik.si`, `arca`, `akasha`, and `alexandria` 100% self-hosted. Wakes regional GPUs (`eu-north`, `ap-northeast`, `af-south`) on demand while preserving Thesis 1 session PoP stickiness.
7. **Alexandria Cloud Resilience Core & Joint Rust Network Contract — [`resilience-policy.json`](resilience-policy.json) · [`network-resilience-spec.json`](network-resilience-spec.json) · [`resilience.py`](resilience.py) · [`RESILIENCE-SPEC.md`](RESILIENCE-SPEC.md)**
   - Bounded-load prefix-affinity consistent hashing, 3-state circuit breakers + 10% retry budget + pre-first-token transparent failover, host-wide PCIe/`cuInit 999` drain, work-conserving priority admission, NATS JetStream telemetry contract, 4-step Arca auto-rollback, and Phase 2 adversarial community-node isolation.
8. **Portable Alex Agent Brain (`alex-agent/`) — [`alex-agent/alex-agent-spec.json`](alex-agent/alex-agent-spec.json) · [`alex-agent/alex_agent.py`](alex-agent/alex_agent.py) · [`alex-agent/README.md`](alex-agent/README.md)**
   - Drop-in Open Intelligence coworker runtime for Akasha DSH + `wa-alex` WhatsApp bridge: grounded read-only feeds, Thesis 1 session routing, `max_bot_hops: 1` Jerry ops delegation, PII/secret log scrubbing, and fail-closed WebAuthn `signature_required` proposals for all fleet/billing changes.
9. **Unified Single-ID Entitlement, `@automagik/alex-dsh` Provider Plugin & Alex Cyber — [`alex-plugin-spec.json`](alex-plugin-spec.json) · [`alex-cyber-playbooks.json`](alex-cyber-playbooks.json) · [`ALEX-UNIFIED-PROVIDER-SPEC.md`](ALEX-UNIFIED-PROVIDER-SPEC.md)**
   - Single Automagik ID (`id.automagik.si`) immediate entitlement across Arca Cloud, Automagik Cloud, and LLM Cloud (`https://llm.automagik.si/v1`), native DSH Model Settings provider plugin (`@automagik/alex-dsh`) exposing all 12 Alex models (including self-hosted Arca linked to Automagik Cloud), full Analytics/Service Health/Decisions contract, and 6 ready-to-run Alex Cyber security playbooks across `omp`, `Claude Code`, `DSH`, and `Automagik`.
10. **Sovereign Public Status Page (`status.automagik.si`) — [`status-page/status-services.json`](status-page/status-services.json) · [`status-page/worker.js`](status-page/worker.js) · [`status-page/README.md`](status-page/README.md)**
    - Independent Cloudflare Workers + KV public status page & 60s synthetic prober monitoring all Automagik public services (`llm.automagik.si`, `id.automagik.si`, `arca.automagik.si`, `automagik.si`, `realism.automagik.si`) with honest 90-day uptime bars, Automagik Design System UI, Atom RSS feed (`/feed.xml`), SVG badge (`/badge.svg`), JSON API (`/api/v1/status.json`), and authenticated Akasha S7 incident webhook (`/internal/incidents`).
11. **Harness <-> Router <-> Serving Co-Design Contract — [`harness-serving-contract.json`](harness-serving-contract.json) · [`test_harness_serving_contract.py`](test_harness_serving_contract.py)**
    - Canonical silicon-derived runtime contract shared across `namastex888/inference-recipes`, `automagik-si/alexandria`, and `automagik-si/alex-harness`: locks the 3 user-facing tiers (`alex` default, `alex-eco`, `alex-free`), transparent `--fast`/`/fast` mode via HTTP header `X-Alex-Speed: standard | fast` (zero system-prompt pollution, Thesis 1 warm-prefix protection), disposable single-context-window `task` subagents (48K soft / 64K hard, zero compaction, `Task Bench` telemetry), Charter-honest subagent pool routing (`alex-eco` stays strictly on `alex-eco` in standard mode), and closed-loop `X-Alex-*` backpressure headers (server-minted HMAC session affinity, never raw client `cache_salt`).
