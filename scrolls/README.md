# Scrolls — Reproducible Inference Recipes & Operational Truth

In Alexandria, a **scroll** is a versioned, reproducible engineering artifact with real hardware receipts (never marketing estimates).

## Primary Recipe Feeds

- [`../recipes.json`](../recipes.json) — 3DMark-style community-tested consumer GPU profiles across `Qwen4-35B-A3B` and `Inkling-2-Mini`.
- [`../gpu-economics.json`](../gpu-economics.json) — Multi-GPU measured throughput, card power (`Wh/1M`), and `$/1M` Open Token economics across 7 tested GPU rigs.
- [`../models/qwen4/MULTI-GPU-RANKING.md`](../models/qwen4/MULTI-GPU-RANKING.md) — 7-GPU multi-engine ranking (RTX PRO 6000 Max-Q 96GB, RTX PRO 5000 48GB, RTX 5090 32GB, 2× RTX 5070 Ti 16GB, RTX 4090 48GB, 2× RTX 4060 Ti 16GB, CMP 170HX 64GB).
- [`../models/qwen4/README.md`](../models/qwen4/README.md) & [`../models/inkling2-mini/README.md`](../models/inkling2-mini/README.md) — Exact flags, patches, client profiles, and per-rig `BENCHMARKS.md` receipts.

## Negative-Result Scrolls (Warnings)

Equally valuable to what works is what broke in production or wasted hours/dollars. See [`warnings/README.md`](warnings/README.md) for documented traps so nobody pays the same tuition twice.
