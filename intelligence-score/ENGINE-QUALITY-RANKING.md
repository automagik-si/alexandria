# Qwen Inference-Engine Quality Ranking (Realism Mark v2.0 Clean Baseline)

- **Updated (UTC):** `2026-12-06T12:51:21.602136+00:00`
- **Source:** [`https://realism.automagik.si/api/v1/leaderboard?suite=2.0`](https://realism.automagik.si/api/v1/leaderboard?suite=2.0) × [`gpu-economics.json`](../gpu-economics.json)
- **Clean Baseline Filter:** `>= 2026-12-06T08:00:00Z` · Judge: `gemini-4-neon-medium` *(strictly zero pre-Full-Think, Opus-judged, or REJECT runs)*
- **Completed Clean `5/5` Runs Ranked:** `2` · **Active In-Progress Arms:** `4` *(partial arms tracked separately, never mixed into `5/5` rankings)*

## Official Full-Suite (`5/5` Scenes) Engine Quality Leaderboard

| Rank | Engine & Version | Weights / KV Quant | GPU Rig | Neon Judge (0-100) | Peak Scene | Realism Mark v2.0 | Peak `tok/s` | `Wh/1M` | Recipe |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| #1 | **Strata** (v0.2.28 (evict-fix, STRATA_PIPED_MTP=0)) | `UD-IQ4_XS` / **`q4_0`** | `1× NVIDIA GeForce RTX 5090 32GB` | **41.6** | 45.0 | `4241.0` (5/5 pass) | — | — | `qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k-vision-loop` |
| #2 | **SGLang** (1.0 + PR #55182 + SM80 FP8-PLE bit-exact patch (Marlin W4A16, Pure BF16 KV 859K)) | `NVFP4 (Marlin W4A16 on SM80)` / **`bf16`** | `cmp-170hx-64gb` | **41.1** | 49.5 | `3994.0` (5/5 pass) | 2669.1 | 25.46 | `qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv` |

## Live Clean In-Progress Arms (Full-Think + Gemini 4 Neon Medium, Not Yet 5/5)

| Engine | Weights / KV | GPU Rig | Progress | Neon Avg (0-100) | Peak Scene | Avg FPS | Recipe |
|---|---|---|---|---:|---:|---:|---|
| `Strata` | `UD-IQ4_XS` / `fp16` | `1× RTX PRO 6000 Blackwell Server 96GB` | `2/5` (2 pass) | **51.5** | 53.0 | 65.4 | `qwen4-35b-a3b/rtx-pro-6000-96gb/strata-6x131k-fp16kv-vision-loop` |
| `SGLang` | `FP8` / `bf16` | `1× NVIDIA RTX PRO 6000 96GB` | `1/5` (1 pass) | **43.5** | 43.5 | 104.8 | `qwen4-35b-a3b/rtx-pro-6000-96gb/sglang-sm120-fp8-bf16kv-native-vision` |
| `Strata` | `UD-IQ4_XS` / `fp16` | `cmp-170hx-64gb` | `3/5` (3 pass) | **36.0** | 43.5 | 106.4 | `qwen4-35b-a3b/cmp-170hx-64gb/strata-6x131k-fp16kv-vision-loop` |
| `SGLang` | `NVFP4 (Marlin W4A16 on SM80)` / `bf16` | `cmp-170hx-64gb` | `3/5` (3 pass) | **34.67** | 38.5 | 134.4 | `qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv-xhigh-vision` |

Refresh live anytime:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/engine_quality_loop.py
```
