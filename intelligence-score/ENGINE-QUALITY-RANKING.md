# Qwen Inference-Engine Quality Ranking (Realism Mark v2.0 Knowledge Loop)

- **Updated (UTC):** `2026-12-06T07:32:18.543482+00:00`
- **Source:** [`https://realism.automagik.si/api/v1/leaderboard?suite=2.0`](https://realism.automagik.si/api/v1/leaderboard?suite=2.0) × [`gpu-economics.json`](../gpu-economics.json)
- **Completed Full `5/5` Runs Ranked:** `4` *(partial runs tracked separately, never mixed into official rankings)*

## Official Full-Suite (`5/5` Scenes) Engine Quality Leaderboard

| Rank | Engine & Version | Weights / KV Quant | GPU Rig | Realism Mark v2.0 | Opus Judge | Breakdown (`Gate/Perf/Orch`) | Peak `tok/s` | `Wh/1M` | Quality / `Wh/1M` | Recipe |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---|
| #1 | **Strata** (v0.2.28 (evict-fix)) | `UD-IQ4_XS` / **`q4_0`** | `rtx-4060-ti-16gb-x2` | **`4586.0`** (5/5 pass) | **30.4** | `2000/1403/600` | 292.9 | 237.09 | 19.34 | `qwen4-35b-a3b/rtx-4060-ti-16gb-x2/strata-swarm-6x131k-pipedmtp` |
| #2 | **SGLang** (1.0 + PR #55182 + SM80 FP8-PLE bit-exact patch (Marlin W4A16, Pure BF16 KV 859K)) | `NVFP4 (Marlin W4A16 on SM80)` / **`bf16`** | `cmp-170hx-64gb` | **`3400.0`** (4/5 pass) | **24.8** | `1600/1320/480` | 2669.1 | 25.46 | 133.54 | `qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv` |
| #3 | **Strata** (v0.2.28 (evict-fix, STRATA_PIPED_MTP=0)) | `UD-IQ4_XS` / **`q4_0`** | `1× NVIDIA GeForce RTX 5090 32GB` | **`3270.0`** (4/5 pass) | **25.7** | `1600/1140/480` | — | — | — | `qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k` |
| #4 | **Strata** (v0.2.28 (STRATA_PIPED_MTP=0)) | `UD-IQ4_XS` / **`fp16`** | `cmp-170hx-64gb` | **`2920.0`** (4/5 pass) | **27.4** | `1600/840/480` | 241.7 | 209.86 | 13.91 | `qwen4-35b-a3b/cmp-170hx-64gb/strata-6x131k-fp16kv` |

## In-Progress Shootout Arms (Not Yet Ranked Until 5/5)

- **`qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv-vision-loop`** (`SGLang`, `bf16` KV, `1× NVIDIA CMP 170HX 64GB HBM2e`): `2/5` completed (`2` passed), suite score `1641.0` (avg scene `4102.0`), Opus judge `28.0`

## Empirical Takeaways (Wave 1 20/20 Complete + Wave 2 Vision Track)

1. **Wave 1 Matrix (20/20 runs judged by Claude Opus across 4 stacks of identical `Qwen/Qwen4-35B-A3B` weights):**
   - **Opus Visual Quality Ranking:** `Strata Piped MTP UD-IQ4_XS / Q4_0 KV` (`30.4`, 5/5) > `Strata UD-IQ4_XS / Pure FP16 KV` (`27.4`, #1 rental GPU in visual rubric) > `Strata UD-IQ4_XS / Q4_0 KV` (`25.7`) > `SGLang SM80 NVFP4 / Pure BF16 KV` (`24.8`).
   - **Throughput & Energy Efficiency Champion:** `SGLang SM80 NVFP4 / Pure BF16 KV` (`2,669.1 tok/s`, `25.46 Wh/1M`, **`133.54` Realism Mark pts / `Wh/1M`** — `6.9×` higher quality-per-Wh than `2× RTX 4060 Ti`).
   - **Quantization Signal:** On identical `UD-IQ4_XS` weights, keeping `FP16` KV over `Q4_0` KV gained **`+1.70` Opus rubric points** at half the hourly GPU rental price; moving from `UD-IQ4_XS` to `NVFP4` weights cost `-2.60` rubric points even with `BF16` KV.
   - **Critical Wave 1 Confounder Discovered (`2026-12-06`):** All 3 remote-HTTPS rental arms ran before discovering `omp`'s non-loopback `replayReasoningContent` drop (`3.8%–17.3%` thinking turns vs `433/433 = 100%` on `127.0.0.1` — see `scroll:warnings/omp-remote-reasoning-replay-lobotomy@1` in [`scrolls/warnings/README.md`](../scrolls/warnings/README.md)). Adding `requiresReasoningContentForToolCalls: true` fixes remote replay and prefix caching for Wave 2 re-runs.
2. **Wave 2 Vision-in-the-Loop Track (Active):**
   - **Wave 2A (sidecar `alex-vision` on SGLang SM80):** Lifted `r-rain-window` by **`+15.0 pts` (`+76.9%`: `19.5 → 34.5/100`, 66.7 FPS)**, while exposing **Proxy-Vision Dismissal** on `r-glass-counter` (`24.5 → 21.5`, documented in [`scrolls/warnings/README.md`](../scrolls/warnings/README.md)).
   - **Wave 2B (inline native vision `tqllm-vision-bf16`):** Testing whether direct inline multimodal vision eliminates Proxy-Vision Dismissal.

Refresh live anytime:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/engine_quality_loop.py
```
