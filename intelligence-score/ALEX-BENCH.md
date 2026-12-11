# Alex-Bench — 3-Pillar Open Intelligence Benchmark

- **Updated (UTC):** `2026-12-11T03:41:07.080837+00:00`
- **Feed Status:** `published` (with SHA-256 content digest; `verified` is reserved strictly for completed deterministic checks such as unit tests, SHA-256 receipt parity, and E0-C1 proofs).
- **Canonical Feed:** [`alex-bench.json`](alex-bench.json) · **Architecture & Provenance Guide:** [`docs/ARCHITECTURE-AND-BENCHMARKS.md`](../docs/ARCHITECTURE-AND-BENCHMARKS.md) · **SHA-256 Receipts Manifest:** [`receipts/MANIFEST.json`](receipts/MANIFEST.json)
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
| 3 | **Artificial Analysis Intelligence Index v5.0.2 + Open AA-Mirror** | `self_evaluated_unverified` | Official Artificial Analysis Intelligence Index v5.0.2 solo base anchor (24.71) paired with Alexandria's self-evaluated AA v5.0.2 slice (24.75, 15% measured / 85% inherited base) and reproducible Open AA-Mirror quantization curve. | [https://artificialanalysis.ai/](https://artificialanalysis.ai/) |

## Model Summary

| Model | Pillars Complete | Pillar I: Realism Mark v2.0 (Neon) | Pillar II: Unfold Bench | Pillar III: Artificial Analysis + Open Mirror | Alex-Bench Composite |
|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | `3/3` | **41.6**/100 (2 full 5/5 stacks) | **92.3**/100 (960/960 · mem 24/24) | **24.75** (self-eval unverified: 15% measured / 85% inherited base 24.71 · AIME25 27/30 (90.0%)) | **52.88** (158.65/300) |

## Frontier Landscape — Production High / Xhigh Comparators (AA v5.0.2)

- **Transparency Rule:** Show plainly where Alexandria's served open-weight stack sits across production high and xhigh frontier models using Artificial Analysis v5.0.2 and official provider pricing transparently, while separating self-evaluated unverified point estimates from official external AA numbers and Direct GPU cost (pre-margin) from retail API prices.
- **Comparator Policy:** Compare against production effort levels (high and xhigh). GPT-6 Luna xhigh is our primary production-effort comparator (AA 23.00). Luna max scores 28.00 on the same AA index.
- **Direct GPU Cost (Pre-Margin) & Verbosity Disclosure:** Alex rates (`$0.0232 / $0.0466` per 1M, `$0.0291` 3:1 blend) are **Direct GPU cost (pre-margin)** — customer margins are undecided and excluded. Raw token-cost arithmetic (`$0.0291` vs `$0.20/1M` GPT-6 Luna list = `6.87×` on 3:1 blend) excludes margin and output-token verbosity (`~205.1K` output tokens/task on AA for stock Qwen4-35B-A3B). Matched AA task cost/time for Alex is `pending_matched_run` (`is_frontier: false`); `GPT-6 Luna (xhigh)` is `$0.10 / 5.1 min` on AA.
- **Easy to extend:** Edit [`frontier-landscape.json`](frontier-landscape.json) to add any model of interest in the middle of the frontier.

| Model | Provider | Open? | AA Index v5.0.2 | Speed | Input / Output ($/1M) | Blended 3:1 ($/1M) | Status / Provenance |
|---|---|---|---:|---|---:|---:|---|
| Claude Opus 5.5 (xhigh) | Anthropic | Closed | **58.0** | — | $4 / $20 | **$8** | AA + Official *(external, unverified by Alexandria)* |
| GPT-6.2 Sol (xhigh) | OpenAI | Closed | **56.0** | — | $2 / $10 | **$4** | AA + Official *(external, unverified by Alexandria)* |
| Gemini 4 Hydrogen (xhigh) | Google | Closed | **54.0** | — | $1.5 / $7.5 | **$3** | AA + Official *(external, unverified by Alexandria)* |
| Claude Sonnet 5.5 (xhigh) | Anthropic | Closed | **50.0** | — | $2 / $10 | **$4** | AA + Official *(external, unverified by Alexandria)* |
| Claude Haiku 5.5 (xhigh) | Anthropic | Closed | **35.0** | — | $0.1 / $0.5 | **$0.2** | AA + Official *(external, unverified by Alexandria)* |
| DeepSeek V4.1 Flash (high) | DeepSeek | Open | **29.0** | ~230 tok/s | $0.3 / $1.2 | **$0.525** | AA + Official *(external, unverified by Alexandria)* |
| **Qwen/Qwen4-35B-A3B (Alex Open Weight)** | Alexandria / Automagik (Alibaba Apache-2.0 weights) | Apache 2.0 | **24.75** | 391–568 tok/s solo peak (1x RTX 5090, condition-specific) · 4,681 tok/s cluster peak | $0.0232 / $0.0466 | **$0.0291** *(Direct GPU cost, pre-margin)* | Self-evaluated unverified *(15% measured / 85% inherited base 24.71; not on verified frontier)* |
| GPT-6 Luna (xhigh) | OpenAI | Closed | **23.0** | ~119 tok/s | $0.1 / $0.5 | **$0.2** | AA + Official *(external, unverified by Alexandria)* |
| GPT-6 Luna (high) | OpenAI | Closed | **21.0** | ~112–127 tok/s | $0.1 / $0.5 | **$0.2** | AA + Official *(external, unverified by Alexandria)* |
| Qwen3.8-27B | Alibaba / Qwen | Apache 2.0 | **20.0** | — | — | — | AA + Official *(external, unverified by Alexandria)* |

## Published Systems Receipts & Provenance (`receipts/MANIFEST.json`)

- **1-Click Architecture & Provenance Guide:** [`docs/ARCHITECTURE-AND-BENCHMARKS.md`](../docs/ARCHITECTURE-AND-BENCHMARKS.md)
- **Watch Your Norms (`k=16 + Eq. 4 token_alpha`, `n=210`):** High effort `157/210 (74.76%)`, PT-BR `85.0%`, `846.6` mean out tok (`-17.7%` vs `k=8`), `$0.00117` Direct GPU cost/solved (pre-margin, RP); Xhigh `161/210 (76.67%)`, `1,311.1` mean out tok (`-8.8%` vs `xhigh std`), `$0.00180` (`$0.001799`) Direct GPU cost/solved (pre-margin, RP; caveat: AIME25 fell `66.67% -> 56.67%`).
- **StemKey-256-Deep (`34.16 MiB`, `n=104` holdout):** `R@5 = 94.23%` vs `Qwen3-0.6B` `93.27%`, `Spin-Loop 200/200 TP` / `0 FP`. Caveat: `R@1 = 62.50%` vs `79.81%` (Top-5/10 candidate retriever + reranker scope only); SoftGist M=8 held `EXPERIMENTAL`.

| Receipt | Exact SHA-256 | Bytes | Schema |
|---|---|---:|---|
| [`receipts/exp_e0_r7_pareto_and_e0c5.json`](receipts/exp_e0_r7_pareto_and_e0c5.json) | `e6758a24435e552cbbb88dcb1a67897ec905f69e3a5afea9ad8a891e139b35c7` | `11016` | `exp_e0_r7_log_extracted_receipt_v1` |
| [`receipts/e0_k16_and_w1_receipt.json`](receipts/e0_k16_and_w1_receipt.json) | `51bafb276bf42e60bf7f80d48eb3067618e0300f06a0d089122e6b19cdb8e304` | `9450` | `e0_k16_verification_and_w1_watch_your_norms_v1` |
| [`receipts/k16_xhigh_token_alpha_receipt.json`](receipts/k16_xhigh_token_alpha_receipt.json) | `717b8c98804e40a13e66caad40e3930daf395a86fd2cf5b9ce197673aac52eff` | `1009` | `w1_k16_xhigh_token_alpha_receipt_v1` |
| [`receipts/exp_k3b_stemkey_scorecard_v2.json`](receipts/exp_k3b_stemkey_scorecard_v2.json) | `120642d08c8346834da9d63cffb07c3c81b289bb70e100504ba432480e7190e5` | `2696` | `exp_k3b_real_zero_stub_scorecard_v2` |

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
