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
7. **Alexandria Cloud Resilience Core — [`resilience-policy.json`](resilience-policy.json) · [`resilience.py`](resilience.py) · [`RESILIENCE-SPEC.md`](RESILIENCE-SPEC.md)**
   - Bounded-load prefix-affinity consistent hashing (eliminates `0%` multi-GPU prefix cache thrashing), 3-state circuit breakers + pre-first-token transparent failover, work-conserving priority admission (`alex-voice` > `alex-fast` > paid > `alex-free`), and graceful worker drain.
