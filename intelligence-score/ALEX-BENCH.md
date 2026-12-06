# Alex-Bench — 3-Pillar Open Intelligence Benchmark

- **Updated (UTC):** `2026-12-06T10:31:02.917650+00:00`
- **Canonical Feed:** [`alex-bench.json`](alex-bench.json)
- **Public Reference GPU:** **`1× NVIDIA GeForce RTX 5090 32GB`** (`rtx-5090-32gb`) — tangible single-GPU baseline for what your money buys *(production `alex-*` tiers freely mix heterogeneous GPUs and speed endpoints like `alex-fast` whenever faster or lower Wh/1M)*.
- **Clean Baseline Rule:** Strictly `>= 2026-12-06T08:00:00Z` Full-Think + `gemini-4-neon-medium` judge — **zero** legacy pre-Full-Think, Opus-judged, or REJECT runs.
- **Strict Honesty Rule:** Composite scores remain `null` until all 3 pillars have completed verified receipts (including clean `5/5` Realism Mark stacks) — never rescaled or invented.

## Pillar Status

| # | Pillar | Status | What It Measures | Source |
|---:|---|---|---|---|
| 1 | **Realism Mark v2.0 (Clean Full-Think · Neon Medium)** | `live_wave3_in_progress` | Multi-agent procedural WebGL coding, real-time FPS performance, deterministic gate pass rate, and independent Gemini 4 Neon Medium visual craft rubric across 5 canonical scenes (>= 2026-12-06T08:00:00Z). | [https://realism.automagik.si](https://realism.automagik.si) |
| 2 | **Unfold Bench** | `live_verified` | Open personal-agent skills: memory decisions (24 dev tasks), bilingual EN + PT-BR voice expression (160 cases), reflection routing, and PT-BR emotional speech perception (emoUERJ). | [https://weunfold.github.io/](https://weunfold.github.io/) |
| 3 | **Artificial Analysis Intelligence Index v5.0.2 + Open AA-Mirror** | `live_verified` | Official Artificial Analysis Intelligence Index snapshot paired with Alexandria's reproducible Open AA-Mirror (AIME 2025, IFBench, GPQA-Diamond) measured per weight/KV quantization. | [https://artificialanalysis.ai/](https://artificialanalysis.ai/) |

## Model Summary

| Model | Pillars Complete | Pillar I: Realism Mark v2.0 (Neon) | Pillar II: Unfold Bench | Pillar III: Artificial Analysis + Open Mirror | Alex-Bench Composite |
|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | `2/3` | `live_wave3_in_progress` — **51.5**/100 avg (peak **53.0**, 5 clean arms) | **92.3**/100 (960/960 · mem 24/24) | **25.0** (AA v5.0.2 · AIME25 22/30 (73.3%)) | — *(awaiting clean 5/5 Pillar I)* |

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
