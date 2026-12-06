# Alex-Bench — 3-Pillar Open Intelligence Benchmark

- **Updated (UTC):** `2026-12-06T07:52:11.658273+00:00`
- **Canonical Feed:** [`alex-bench.json`](alex-bench.json)
- **Public Reference GPU:** **`1× NVIDIA GeForce RTX 5090 32GB`** (`rtx-5090-32gb`) — tangible single-GPU baseline for what your money buys *(production `alex-*` tiers freely mix heterogeneous GPUs and speed endpoints like `alex-fast` whenever faster or lower Wh/1M)*.
- **3 Pillars:** **1) Realism Mark v2.0** (live) + **2) Unfold Bench** (`weunfold/unfold-bench`, MIT) + **3) Artificial Analysis Intelligence Index (AA)** (external as-is)
- **Strict Honesty Rule:** Composite scores remain `null` (`1/3`) until all 3 pillars carry verified receipts — never rescaled or invented.

## Pillar Status

| # | Pillar | Status | What It Measures | Source |
|---:|---|---|---|---|
| 1 | **Realism Mark v2.0** | `live_verified` | Multi-agent procedural WebGL coding, real-time FPS performance, deterministic gate pass rate, and independent Claude Opus visual craft rubric across 5 canonical scenes. | [https://realism.automagik.si](https://realism.automagik.si) |
| 2 | **Unfold Bench** | `live_upstream_awaiting_alex_submission` | Open personal-agent skills: memory decisions (24 dev tasks), bilingual EN + PT-BR voice expression (160 cases), reflection routing, and PT-BR emotional speech perception (emoUERJ). | [https://weunfold.github.io/](https://weunfold.github.io/) |
| 3 | **Artificial Analysis Intelligence Index (AA)** | `pending_verified_snapshot` | Independent external general-intelligence benchmark suite included as-is for apples-to-apples comparison against frontier proprietary and open models. | [https://artificialanalysis.ai/](https://artificialanalysis.ai/) |

## Model Summary

| Model | Pillars Complete | Realism Mark (Opus 0-100 / Best Composite) | Unfold Bench | Artificial Analysis | Alex-Bench Composite |
|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | `1/3` | **30.4** / `4586.0` (4 stacks 5/5) | `pending_alex_submission` | `pending_verified_snapshot` | — *(pending 3/3)* |

## Unfold Bench Upstream Reference (`v0.1.3`, MIT)

- **Skills Map:** `19` skills (`progress_index: 23.7%`), `77` memory-decide runs, `160` bilingual EN+PT-BR voice-expression cases.
- **Top Local Voice Expression (Upstream):** `Granite 4.2 8B, thinking off` — `64.4` (`say_acc 56.2%`, p50 `2362 ms`).
- **Top Cloud Voice Expression (Upstream):** `Celeris 1 Magnus` — `93.9` (`say_acc 95.6%`, p50 `1444 ms`).

Refresh live anytime:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/alex_bench.py
```
