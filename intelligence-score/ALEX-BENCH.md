# Alex-Bench — 3-Pillar Open Intelligence Benchmark

- **Updated (UTC):** `2026-12-06T13:56:18.560238+00:00`
- **Canonical Feed:** [`alex-bench.json`](alex-bench.json)
- **Public Reference GPU:** **`1× NVIDIA GeForce RTX 5090 32GB`** (`rtx-5090-32gb`) — tangible single-GPU baseline for what your money buys *(production `alex-*` tiers freely mix heterogeneous GPUs and speed endpoints like `alex-fast` whenever faster or lower Wh/1M)*.
- **Clean Baseline Rule:** Strictly `>= 2026-12-06T08:00:00Z` Full-Think + `gemini-4-neon-medium` judge — **zero** legacy pre-Full-Think, Opus-judged, or REJECT runs.
- **Strict Honesty Rule:** Composite scores remain `null` until all 3 pillars have completed verified receipts (including clean `5/5` Realism Mark stacks) — never rescaled or invented.

## Pillar Status

| # | Pillar | Status | What It Measures | Source |
|---:|---|---|---|---|
| 1 | **Realism Mark v2.0 (Clean Full-Think · Neon Medium)** | `live_verified` | Multi-agent procedural WebGL coding, real-time FPS performance, deterministic gate pass rate, and independent Gemini 4 Neon Medium visual craft rubric across 5 canonical scenes (>= 2026-12-06T08:00:00Z). | [https://realism.automagik.si](https://realism.automagik.si) |
| 2 | **Unfold Bench** | `live_verified` | Open personal-agent skills: memory decisions (24 dev tasks), bilingual EN + PT-BR voice expression (160 cases), reflection routing, and PT-BR emotional speech perception (emoUERJ). | [https://weunfold.github.io/](https://weunfold.github.io/) |
| 3 | **Artificial Analysis Intelligence Index v5.0.2 + Open AA-Mirror** | `live_verified` | Official Artificial Analysis Intelligence Index snapshot paired with Alexandria's reproducible Open AA-Mirror (AIME 2025, IFBench, GPQA-Diamond) measured per weight/KV quantization. | [https://artificialanalysis.ai/](https://artificialanalysis.ai/) |

## Model Summary

| Model | Pillars Complete | Pillar I: Realism Mark v2.0 (Neon) | Pillar II: Unfold Bench | Pillar III: Artificial Analysis + Open Mirror | Alex-Bench Composite |
|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | `3/3` | **41.6**/100 (2 full 5/5 stacks) | **92.3**/100 (960/960 · mem 24/24) | **25.0** (AA v5.0.2 · AIME25 25/30 (83.3%)) | **52.97** (158.9/300) |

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
| **Qwen/Qwen4-35B-A3B (Alex Open Weight)** | Alexandria / Automagik (Alibaba Apache-2.0 weights) | Apache 2.0 | **25.0** | 391–568 tok/s solo (1x RTX 5090) · 4,681 tok/s cluster | $0.156 / $0.126 | **$0.148** | **Alexandria Verified ✓** |
| GPT-6 Luna (xhigh) | OpenAI | Closed | **23.0** | ~119 tok/s | $0.1 / $0.5 | **$0.2** | AA + Official *(unverified by Alexandria)* |
| GPT-6 Luna (high) | OpenAI | Closed | **21.0** | ~112–127 tok/s | $0.1 / $0.5 | **$0.2** | AA + Official *(unverified by Alexandria)* |
| Qwen3.8-27B | Alibaba / Qwen | Apache 2.0 | **20.0** | — | — | — | AA + Official *(unverified by Alexandria)* |

## Open AA-Mirror Quantization Fidelity Curve (`quant_benchmarks.json`)

- **Trace & Anti-Contamination Policy:** Future benchmark runs route via `https://llm.automagik.si/v1` (`alex-bench-*`) with 100% raw JSONLs archived on sovereign storage; public receipts publish aggregated metrics and SHA-256 hashes only (zero verbatim GPQA/IFBench/AIME prompts in git).
- IFBench (300/300, 2026-12-06): NVFP4 + BF16 KV (t=0.0) scored 43.3% strict / 51.7% loose (#1) and UD-IQ4_XS + FP16 KV scored 43.0% / 49.0%, whereas Q4_0 KV quantization dropped strict accuracy by -5.3 pp to 38.0% / 45.7% — empirically proving why Alexandria prioritizes pure BF16/FP16 KV caches.
- AIME 2025 (30/30 at 32K thinking budget, 2026-12-06): UD-IQ4_XS + FP16 KV (25/30 = 83.3%) tied FP8 + BF16 KV (25/30 = 83.3%) exactly, up +10.0 pp from the earlier 16K budget run (22/30 = 73.3%).
- GPQA-Diamond (creator card = 86.9%, 2026-12-06): All three 4-bit arms completed 198/198 at 16K (77.3%–77.8% raw, 89.5%–92.2% non-truncated, 32K retries in progress), while live FP8 + BF16 KV at 32K is tracking 76/88 (86.4% raw / 89.4% non-truncated, only 3 truncations — in_progress).
- Unfold Voice Expression (160/160 apples-to-apples at t=0.0, 2026-12-06): UD-IQ4_XS + FP16 KV = 92.3, FP8 + BF16 KV = 91.5 (lowest forbid 1.7% & leak 1.9%), NVFP4 + BF16 KV = 91.4, UD-IQ4_XS + Q4_0 KV = 91.0.
- Sovereign Archive (2026-12-06): 32 raw JSONL files (4,674 requests, 15.11M tokens) permanently hashed and bound below; direct-vs-llm.automagik.si parity runs begin once isolated alex-bench-* gateway aliases open.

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
