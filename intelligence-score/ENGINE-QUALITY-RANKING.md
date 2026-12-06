# Qwen Inference-Engine Quality Ranking (Realism Mark v2.0 Knowledge Loop)

- **Updated (UTC):** `2026-12-06T00:36:14.306977+00:00`
- **Source:** [`https://realism.automagik.si/api/v1/leaderboard?suite=2.0`](https://realism.automagik.si/api/v1/leaderboard?suite=2.0) × [`gpu-economics.json`](../gpu-economics.json)
- **Completed Full `5/5` Runs Ranked:** `1` *(partial runs tracked separately, never mixed into official rankings)*

## Official Full-Suite (`5/5` Scenes) Engine Quality Leaderboard

| Rank | Engine & Version | Weights / KV Quant | GPU Rig | Realism Mark v2.0 | Opus Judge | Breakdown (`Gate/Perf/Orch`) | Peak `tok/s` | `Wh/1M` | Quality / `Wh/1M` | Recipe |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---|
| #1 | **Strata** (v0.2.28 (evict-fix)) | `UD-IQ4_XS` / **`q4_0`** | `rtx-4060-ti-16gb-x2` | **`4587.0`** (`5/5`) | **30.4** | `2000/1403/600` | 292.9 | 237.09 | 19.35 | `qwen4-35b-a3b/rtx-4060-ti-16gb-x2/strata-swarm-6x131k-pipedmtp` |

## In-Progress Shootout Arms (Not Yet Ranked Until 5/5)

- **`qwen4-35b-a3b/cmp-170hx-64gb/strata-6x131k-fp16kv`** (`Strata`, `fp16` KV, `cmp-170hx-64gb`): `1/5` scenes, interim score `2600.0`, Opus judge `28.5`
- **`qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k`** (`Strata`, `q4_0` KV, `1× NVIDIA GeForce RTX 5090 32GB`): `1/5` scenes, interim score `1500.0`, Opus judge `26.0`
- **`qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv`** (`SGLang`, `bf16` KV, `cmp-170hx-64gb`): `1/5` scenes, interim score `0.0`

## Active Multi-Engine Shootout Queue (Same `Qwen/Qwen4-35B-A3B` Weights, Different Inference Stacks)

1. **Strata `Q4_0` KV** (`strata-swarm-6x131k-pipedmtp`) — Completed `5/5` baseline.
2. **SGLang `SM80` Pure `BF16` KV** (`cmp-170hx-64gb/sglang-sm80-bf16kv`) — Tests whether zero KV quantization lifts craft/perf/gate scores over `Q4_0` KV.
3. **Strata Pure `FP16` KV** (`cmp-170hx-64gb` / `rtx-5090-32gb`) — Isolates KV precision vs engine kernel impact.
4. **SGLang `NVFP4` `FP8` KV** (`rtx-pro-6000-maxq-96gb` / `2× 4060 Ti`) — Tests FP8 KV quality fidelity at `14.5 Wh/1M`.
5. **tqLLM 2.0.0** — Cross-engine quality receipt.

Refresh live anytime:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/engine_quality_loop.py
```
