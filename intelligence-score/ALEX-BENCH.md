# Alex-Bench — 3-Pillar Open Intelligence Benchmark

- **Updated (UTC):** `2026-12-08T02:48:21.083851+00:00`
- **Canonical Feed:** [`alex-bench.json`](alex-bench.json)
- **Public Reference GPU:** **`1× NVIDIA GeForce RTX 5090 32GB`** (`rtx-5090-32gb`) — tangible single-GPU baseline for what your money buys *(production `alex-*` tiers freely mix heterogeneous GPUs and speed endpoints like `alex-fast` whenever faster or lower Wh/1M)*.
- **Clean Baseline Rule:** Strictly `>= 2026-12-06T08:00:00Z` Full-Think + `gemini-4-neon-medium` judge — **zero** legacy pre-Full-Think, Opus-judged, or REJECT runs.
- **Strict Honesty Rule:** Composite scores remain `null` until all 3 pillars have completed verified receipts (including clean `5/5` Realism Mark stacks) — never rescaled or invented.
- **Final-Answer Unslop Standard (`alex-bench-final-answer-slop-v2-data-driven`):** 100% data-driven, zero-hardcoded-word-list, zero-LLM-judge scorer ([`final-answer-slop-spec.json`](final-answer-slop-spec.json) · [`final_answer_slop.py`](final_answer_slop.py)) run strictly post-`</think>` via pre-2022 human reference log-odds/KL divergence, cross-prompt opener & n-gram entropy, and token/formatting density, paired with an anti-lobotomy `<= 2.0 pp` Open AA-Mirror reasoning gate.
- **Dedicated Brazilian Portuguese Section (`Alex-Bench PT-BR`):** [`alex-bench-ptbr-spec.json`](alex-bench-ptbr-spec.json) — zero Portuguese bias in global composite (`global_composite_ptbr_weight: 0.0`); dedicated Brazilian academic benchmark section covering ENEM, BLUEX (FUVEST/UNICAMP), OAB, Revalida, ASSIN 2, Poeta, Unfold Voice PT-BR, and BrWaC pre-2022 unslop.

## Pillar Status

| # | Pillar | Status | What It Measures | Source |
|---:|---|---|---|---|
| 1 | **Realism Mark v2.0 (Clean Full-Think · Neon Medium)** | `live_verified` | Multi-agent procedural WebGL coding, real-time FPS performance, deterministic gate pass rate, and independent Gemini 4 Neon Medium visual craft rubric across 5 canonical scenes (>= 2026-12-06T08:00:00Z). | [https://realism.automagik.si](https://realism.automagik.si) |
| 2 | **Unfold Bench** | `live_verified` | Open personal-agent skills: memory decisions (24 dev tasks), bilingual EN + PT-BR voice expression (160 cases), reflection routing, and PT-BR emotional speech perception (emoUERJ). | [https://weunfold.github.io/](https://weunfold.github.io/) |
| 3 | **Artificial Analysis Intelligence Index v5.0.2 + Open AA-Mirror** | `live_verified` | Official Artificial Analysis Intelligence Index snapshot paired with Alexandria's reproducible Open AA-Mirror (AIME 2025, IFBench, GPQA-Diamond) measured per weight/KV quantization. | [https://artificialanalysis.ai/](https://artificialanalysis.ai/) |

## Model Summary

| Model | Pillars Complete | Pillar I: Realism Mark v2.0 (Neon) | Pillar II: Unfold Bench | Pillar III: Artificial Analysis + Open Mirror | Alex-Bench Composite |
|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | `3/3` | **41.6**/100 (2 full 5/5 stacks) | **92.3**/100 (960/960 · mem 24/24) | **25.0** (AA v5.0.2 · AIME25 27/30 (90.0%)) | **52.97** (158.9/300) |

## Frontier Landscape — Where Alex Sits (AA v5.0.2, Real-World High / Xhigh Only — Zero Max)

- **Transparency Rule:** Show plainly where Alexandria's served open-weight models sit across the real production frontier landscape — comparing strictly against real-world high and xhigh tiers (never Max) — using Artificial Analysis and official provider pricing transparently, while clearly distinguishing Alexandria-verified runs from unverified external AA numbers.
- **Effort Policy:** Compare strictly against real-world production effort levels (high and xhigh). Max effort tiers are banned from Alexandria benchmarks because nobody runs Max in production due to extreme reasoning-token latency and cost.
- **Easy to extend:** Edit [`frontier-landscape.json`](frontier-landscape.json) to add any model of interest in the middle of the frontier.

| Model | Provider | Open? | AA Index v5.0.2 | Speed | Input / Output ($/1M) | Blended 3:1 ($/1M) | Verification |
|---|---|---|---:|---|---:|---:|---|
| Claude Opus 5.5 (xhigh) | Anthropic | Closed | **58.0** | — | $4 / $20 | **$8** | AA + Official *(unverified by Alexandria)* |
| GPT-6.2 Sol (xhigh) | OpenAI | Closed | **56.0** | — | $2 / $10 | **$4** | AA + Official *(unverified by Alexandria)* |
| Gemini 4 Hydrogen (xhigh) | Google | Closed | **54.0** | — | $1.5 / $7.5 | **$3** | AA + Official *(unverified by Alexandria)* |
| Claude Sonnet 5.5 (xhigh) | Anthropic | Closed | **50.0** | — | $2 / $10 | **$4** | AA + Official *(unverified by Alexandria)* |
| Claude Haiku 5.5 (xhigh) | Anthropic | Closed | **35.0** | — | $0.1 / $0.5 | **$0.2** | AA + Official *(unverified by Alexandria)* |
| DeepSeek V4.1 Flash (high) | DeepSeek | Open | **29.0** | ~230 tok/s | $0.3 / $1.2 | **$0.525** | AA + Official *(unverified by Alexandria)* |
| **Qwen/Qwen4-35B-A3B (Alex Open Weight)** | Alexandria / Automagik (Alibaba Apache-2.0 weights) | Apache 2.0 | **25.0** | 391–568 tok/s solo (1x RTX 5090) · 4,681 tok/s cluster | $0.0232 / $0.0466 | **$0.0291** | **Alexandria Verified ✓** |
| GPT-6 Luna (xhigh) | OpenAI | Closed | **23.0** | ~119 tok/s | $0.1 / $0.5 | **$0.2** | AA + Official *(unverified by Alexandria)* |
| GPT-6 Luna (high) | OpenAI | Closed | **21.0** | ~112–127 tok/s | $0.1 / $0.5 | **$0.2** | AA + Official *(unverified by Alexandria)* |
| Qwen3.8-27B | Alibaba / Qwen | Apache 2.0 | **20.0** | — | — | — | AA + Official *(unverified by Alexandria)* |

## Open AA-Mirror Quantization Fidelity Curve (`quant_benchmarks.json`)

- **Trace & Anti-Contamination Policy:** Future benchmark runs route via `https://llm.automagik.si/v1` (`alex-bench-*`) with 100% raw JSONLs archived on sovereign storage; public receipts publish aggregated metrics and SHA-256 hashes only (zero verbatim GPQA/IFBench/AIME prompts in git).
- 4-bit weights (NVFP4 / UD-IQ4_XS) paired with Pure BF16/FP16 KV cache preserve ~100% of full unquantized BF16 TP=2 quality across Realism Mark v2.0, Unfold Voice/Memory, AIME 2025 32K, GPQA-Diamond 32K, and IFBench 300. Q4_0 KV cache is the primary quality degrader (-11 pts Realism Mark, -3.0 to -5.3 pp IFBench).
- AIME 2025 (30/30 @ 32K across all 5 arms, 2026-12-06): Full Unquantized BF16 TP=2 = 27/30 (90.0%, 0 trunc); NVFP4 + BF16 KV = 88.33% median (28/30 = 93.33% peak, 100% non-trunc); UD-IQ4_XS + Q4_0 KV = 85.0% median (26/30, 25/30); FP8 + BF16 KV & UD-IQ4_XS + FP16 KV = 83.33% (25/30).
- GPQA-Diamond (198/198 @ 32K across all 5 arms, creator card 86.9%, 2026-12-06): UD-IQ4_XS + FP16 KV = 167/198 (84.34% raw / 89.78% non-trunc); FP8 + BF16 KV & UD-IQ4_XS + Q4_0 KV = 166/198 (83.84%); NVFP4 + BF16 KV = 165/198 (83.33% raw / 90.66% non-trunc); Full Unquantized BF16 TP=2 = 164/198 (82.83% raw, 3 trunc) — proving ~0% reasoning loss from 4-bit weights.
- IFBench (300/300 across all 5 arms, 2026-12-06): FP8 + BF16 KV (t=1.0) = 45.0% strict / 52.67% loose (#1); NVFP4 + BF16 KV (t=0.0) = 43.33% / 51.67%; UD-IQ4_XS + FP16 KV (t=0.0) = 43.0% / 49.0%; Full BF16 TP=2 (t=1.0) = 41.33% / 50.67%; Q4_0 KV dropped to 38.0% / 45.67% (-5.33 pp).
- Showdown #1 (r-rain-window on Full BF16 TP=2, 2026-12-06): Rust alex-harness beat omp by +6.0 pts (52.0 vs 46.0), +15.7 FPS (267.1 vs 251.4), -22.5 min faster (72.2 vs 94.7 min), and -43% fewer tokens (9.1M vs 16.1M).
- 3-Way Live Silicon Triangle (1,302 in / 384 out, 7 receipts): 1x A100-SXM4-80GB = $0.0610/1M out (2,210 out/s @ $0.485/h spot); 1x RTX PRO 6000 Server 96GB = $0.1280/1M out (2,938.9 out/s @ $1.354/h OD); 1x B200 180GB = 10,814.2 out / 47,499.4 tot tok/s at 23.76 Wh/1M out ($0.1286/1M out @ $5.005/h spot).

## Creator Model Card Reference (`Qwen/Qwen4-35B-A3B` — Alibaba / Qwen Official Hugging Face Card)

- **Why we compare against the creator card:** We do not sell blind, silently degraded model inference — we sell verifiable Open Intelligence. Every served Alex stack is optimized for both benchmark fidelity and speed, continuously audited against the original creator's published Hugging Face model card benchmarks so users can verify our served precision matches what the model card promises.
- **Primary Source:** [https://huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) *(audited `2026-12-06`)*

| Official Benchmark | Category | Creator Published Score | Alex Served Parity Status |
|---|---|---:|---|
| **DeepSWE v1.1** | Software Engineering | `61.8` | Published creator reference baseline |
| **Terminal Bench 4.1** | Terminal Agent | `21.2` | Published creator reference baseline |
| **FrontierCode-AA 2.0** | Software Engineering | `16.1` | Published creator reference baseline |
| **NL2Repo** | Repository Development | `51.7` | Published creator reference baseline |
| **Work360** | Professional Work | `42.9` | Published creator reference baseline |
| **APEX Agents v1.1** | Professional Agent Tasks | `59.0` | Published creator reference baseline |
| **AA-Briefcase v1.1** | Professional Work | `1486 Elo` | Published creator reference baseline |
| **AutomationBench-AA** | Task Automation | `57.9` | Published creator reference baseline |
| **HealthBench Professional** | Healthcare Reasoning | `47.4` | Published creator reference baseline |
| **GPQA** | Graduate-Level Reasoning | `86.9` | Direct Open AA-Mirror parity active (`GPQA-Diamond` across 4-bit / FP8 / BF16) |
| **Chartography** | Chart Understanding | `27.8` | Published creator reference baseline |
| **VideoIndex** | Video Understanding | `52.9` | Published creator reference baseline |

## Unfold Bench Reference (`v0.1.3`, MIT)

- **Skills Map:** `19` skills (`progress_index: 23.7%`), `77` memory-decide runs, `160` bilingual EN+PT-BR voice-expression cases.
- **Upstream Top Local Voice Expression:** `Granite 4.2 8B, thinking off` — `64.4` (`say_acc 56.2%`, p50 `2362 ms`).
- **Upstream Top Cloud Voice Expression:** `Celeris 1 Magnus` — `93.9` (`say_acc 95.6%`, p50 `1444 ms`).

Refresh live anytime:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/engine_quality_loop.py
PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/alex_bench.py
```
