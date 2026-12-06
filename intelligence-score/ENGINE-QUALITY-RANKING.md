# Qwen Inference-Engine Quality Ranking (Realism Mark v2.0 Clean Baseline)

- **Updated (UTC):** `2026-12-06T10:16:52.851253+00:00`
- **Source:** [`https://realism.automagik.si/api/v1/leaderboard?suite=2.0`](https://realism.automagik.si/api/v1/leaderboard?suite=2.0) × [`gpu-economics.json`](../gpu-economics.json)
- **Clean Baseline Filter:** `>= 2026-12-06T08:00:00Z` · Judge: `gemini-4-neon-medium` *(strictly zero pre-Full-Think, Opus-judged, or REJECT runs)*
- **Completed Clean `5/5` Runs Ranked:** `0` · **Active In-Progress Arms:** `5` *(partial arms tracked separately, never mixed into `5/5` rankings)*

## Official Full-Suite (`5/5` Scenes) Engine Quality Leaderboard

| Rank | Engine & Version | Weights / KV Quant | GPU Rig | Neon Judge (0-100) | Peak Scene | Realism Mark v2.0 | Peak `tok/s` | `Wh/1M` | Recipe |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| — | *Wave 3 clean Full-Think 5/5 runs currently completing — see live in-progress arms below* | — | — | — | — | — | — | — | — |

## Live Clean In-Progress Arms (Full-Think + Gemini 4 Neon Medium, Not Yet 5/5)

| Engine | Weights / KV | GPU Rig | Progress | Neon Avg (0-100) | Peak Scene | Avg FPS | Recipe |
|---|---|---|---|---:|---:|---:|---|
| `Strata` | `UD-IQ4_XS` / `fp16` | `1× RTX PRO 6000 Blackwell Server 96GB` | `2/5` (2 pass) | **51.5** | 53.0 | 65.4 | `qwen4-35b-a3b/rtx-pro-6000-96gb/strata-6x131k-fp16kv-vision-loop` |
| `SGLang` | `NVFP4 (Marlin W4A16 on SM80)` / `bf16` | `cmp-170hx-64gb` | `4/5` (4 pass) | **42.88** | 49.5 | 106.4 | `qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv` |
| `Strata` | `UD-IQ4_XS` / `q4_0` | `1× NVIDIA GeForce RTX 5090 32GB` | `3/5` (3 pass) | **42.0** | 45.0 | 262.4 | `qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k-vision-loop` |
| `Strata` | `UD-IQ4_XS` / `fp16` | `1× NVIDIA CMP 170HX 64GB HBM2e` | `2/5` (2 pass) | **36.5** | 43.5 | 134.0 | `qwen4-35b-a3b/cmp-170hx-64gb/strata-6x131k-fp16kv-vision-loop` |
| `SGLang` | `NVFP4 via Marlin W4A16 on SM80 + bit-exact FP8 PLE patch` / `bf16` | `1× NVIDIA CMP 170HX 64GB HBM2e` | `2/5` (2 pass) | **33.5** | 38.5 | 153.5 | `qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv-xhigh-vision` |

Refresh live anytime:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/engine_quality_loop.py
```
