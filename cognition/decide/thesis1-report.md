# Thesis 1 Cache-Aware Session Hysteresis — Quantitative Simulation

- **Catalog Pricing Version:** `alex-price-2026-12-05-6607f52829` (`tax=15.0% por dentro`, `grid=GLOBAL_CONSERVATIVE`)
- **Sticky Threshold:** `4096` context tokens (94% empirical Radix/KV hit rate when session stays pinned)
- **Methodology:** Replays identical multi-turn workloads through `naive_per_turn` (switches models whenever turn intent shifts) vs `alex_thesis1_hysteresis` (`alex-decide` Turn 1 + Thesis 1 hysteresis + zero-invalidation `alex-date`/`alex-ocr-triage`/`alex-memory-guard` sidecars).

| Workload | Turns | Switches (Naive → Thesis 1) | Uncached Prefill Saved | Energy Saved (`Wh`) | Cost Saved (`USD`) | Sidecars Run |
|---|---:|---:|---:|---:|---:|---:|
| `1-turn-qa` | 1 | 0 → **0** | **0.0%** (350 → 350) | **0.0%** (0.008 → 0.008) | **0.0%** ($0.0001 → $0.0001) | 1 |
| `5-turn-mixed` | 5 | 4 → **1** | **80.1%** (30,200 → 5,995) | **56.8%** (0.243 → 0.105) | **68.4%** ($0.0050 → $0.0016) | 3 |
| `20-turn-coding` | 20 | 19 → **5** | **77.6%** (480,000 → 107,666) | **10.4%** (9.339 → 8.371) | **54.1%** ($0.0722 → $0.0331) | 8 |
| `50-turn-agentic` | 50 | 49 → **4** | **91.6%** (2,477,400 → 206,879) | **61.5%** (53.909 → 20.775) | **84.8%** ($0.3093 → $0.0470) | 13 |

> Notice `20-turn-coding`: Thesis 1 keeps the warm KV prefix through minor intent shifts, **still upgrades cleanly to `alex-vision` on Turn 14 when a real image arrives (gain > recompute penalty)**, and runs `alex-date`, `alex-ocr-triage`, and `alex-memory-guard` as zero-invalidation sidecars without touching the main KV cache.

