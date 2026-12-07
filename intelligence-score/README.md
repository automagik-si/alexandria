# Intelligence Score & Mandatory Speed SLA Promotion Gate

**Alexandria refuses to trade real-world speed for synthetic benchmark theater.**

A model that cannot run fast on the hardware we serve from is not promoted.

## Alex-Bench (3-Pillar Standard) & RTX 5090 Reference Hardware Policy

- **Unified 3-Pillar Benchmark ([`alex-bench.json`](alex-bench.json) · [`ALEX-BENCH.md`](ALEX-BENCH.md)):** Combines **1) Realism Mark v2.0** (live), **2) Unfold Bench** (`weunfold/unfold-bench`, MIT), and **3) Artificial Analysis Intelligence Index (AA)** (external as-is). Composite scores remain strictly `null` until all 3 pillars carry verified receipts.
- **Data-Driven Final-Answer Unslop Standard ([`final-answer-slop-spec.json`](final-answer-slop-spec.json) · [`final_answer_slop.py`](final_answer_slop.py)):** Zero-hardcoded-word-list, zero-LLM-judge scorer applied strictly post-`</think>` (excluding fenced/inline code spans) using statistical over-representation against pre-2022 human reference corpora (Monroe log-odds / KL divergence), language-agnostic cross-prompt opening & n-gram entropy, and token/formatting/script density vs. human baselines, paired with an anti-lobotomy `<= 2.0 pp` AIME 2025 / Open AA-Mirror gate.
- **Dedicated Brazilian Portuguese Section (`Alex-Bench PT-BR`, [`alex-bench-ptbr-spec.json`](alex-bench-ptbr-spec.json)):** Zero Portuguese bias in the global composite (`global_composite_ptbr_weight: 0.0`); dedicated first-class section honoring Brazilian academic benchmarks (ENEM, BLUEX/FUVEST/UNICAMP, OAB, Revalida, ASSIN 2, Poeta, Unfold Voice PT-BR, and BrWaC pre-2022 unslop).
- **Public Reference Hardware (`1× NVIDIA GeForce RTX 5090 32GB`):** Reference benchmark runs standardize on a single off-the-shelf **RTX 5090 32GB** (`rtx-5090-32gb`) so builders and buyers get a tangible baseline of what their money buys. Production `alex-*` pools freely mix heterogeneous GPUs (`CMP 170HX 64GB`, `RTX PRO 6000`, `RTX 5090`, etc.) and speed endpoints (`alex-fast`) whenever they deliver faster turnaround or lower `Wh/1M`.

## Two-Part Promotion Gate

Any challenger model in [`../alex-catalog.json`](../alex-catalog.json) (e.g., `Cyber-Frost-35B-NVFP4`, `Looped-Qwen4-35B-A3B`, `Mubit-Qwen4-35B-A3B-NGram-Memory-512`) must pass **both** gates before replacing the current pinned `Qwen/Qwen4-35B-A3B` weights on any `alex-*` role:

1. **Mandatory `speed_sla` Hardware Gate** (defined per role in `alex-catalog.json`):
   - Must meet or exceed `min_per_stream_tps`, `max_ttft_ms`, and `max_wh_per_1m` on our real target pool hardware (`5090`, `CMP 170HX 64GB`, `PRO 6000 Max-Q`, `2× 4060 Ti 16GB`).
   - Must pass all 3 deterministic health canaries in [`../canaries.json`](../canaries.json).
2. **Held-Out Intelligence Score Gate:**
   - Must beat the incumbent on the role's held-out evaluation suite (including multi-agent **Realism Mark v2.0** runs via `https://llm.automagik.si/v1` for coding/swarm roles, **SecEval / Cyber-10** for `alex-cyber-red` / `alex-cyber-blue`, **PT-BR + EN human naturalness** for `alex-cx`, and **1-NED document accuracy** for `alex-ocr`).
   - Must carry a verified permissive license from `license_policy.public_billing_allowlist` (`Apache-2.0`, `MIT`, `BSD-2/3-Clause`, `CC-BY-4.0`).

## Current Status & Live Measured Baselines (`2026-12-05`)

- **Live Baseline Weights:** All `alex-*` conversational/coding/specialist LLMs are pinned to stock `Qwen/Qwen4-35B-A3B` (`Apache-2.0`).
- **Automated Gate Runner:** [`eval_gate.py`](eval_gate.py) + [`heldout_prompts.json`](heldout_prompts.json) + [`test_eval_gate.py`](test_eval_gate.py).
- **Raw Unfiltered Live Receipts (`https://llm.automagik.si/v1`):**
  - Pre-fix baseline (caught eco-pool missing `--reasoning-parser`): [`baselines/2026-12-05-qwen4-live-baseline.json`](baselines/2026-12-05-qwen4-live-baseline.json)
  - Post-fix live re-run (after zero-downtime eco-pool `--reasoning-parser qwen4 --tool-call-parser qwen4` patch): [`baselines/2026-12-05-qwen4-live-post-fix.json`](baselines/2026-12-05-qwen4-live-post-fix.json)

| Role | Post-Fix Verdict | Quality | Median Decode | Public WAN TTFT p95 | Notes (No Hype as Evidence) |
|---|---|---:|---:|---:|---|
| **`alex`** | **PASS** | `5/5` (`100%`) | **`421.4 tok/s`** | `823.7 ms` | Clean `reasoning_content` split |
| **`alex-fast`** | **PASS** | `3/3` (`100%`) | **`443.7 tok/s`** | `445.2 ms` | Clears `275 tok/s` & `800 ms` SLA over WAN |
| **`alex-free`** | **PASS** | `3/3` (`100%`) | **`110.3 tok/s`** | `691.9 ms` | Flipped from `67%` → **`100%` PASS** after parser fix |
| **`alex-cx`** | **PASS** | `2/2` (`100%`) | **`109.1 tok/s`** | `471.4 ms` | Flipped from `50%` → **`100%` PASS** after parser fix |
| **`alex-eco`** | `4/5` *(settled re-check: `5/5` `100%`, `110.7 tok/s`)* | `100%` *(settled)* | **`114.1 tok/s`** | `445–748 ms` typical *(1 tail spike)* | Zero CoT leaks; 1 prompt queued behind live shared load |
| **`alex-voice`** | `2/2` *(WAN RTT)* | `2/2` (`100%`) | **`253.8 tok/s`** | `430.5 ms` | `reasoning_tokens: 0` verified; `430 ms` includes WAN TLS RTT over `92.6 ms` GPU TTFT |

Run the promotion gate yourself against any endpoint:
```bash
ALEX_API_KEY="$KEY" python3 intelligence-score/eval_gate.py --endpoint https://llm.automagik.si/v1 --roles alex,alex-free,alex-eco,alex-fast,alex-voice,alex-cx
```

- **Inference-Engine Quality Knowledge Loop (Realism Mark v2.0 × GPU Economics):** [`engine_quality_loop.py`](engine_quality_loop.py) → [`ENGINE-QUALITY-RANKING.md`](ENGINE-QUALITY-RANKING.md) & [`engine-quality-ranking.json`](engine-quality-ranking.json) — ranks every completed `5/5` Qwen4 inference-engine run by quality score, KV precision (`BF16` vs `FP16` vs `FP8` vs `Q4_0`), and `Quality / Wh/1M` so we continuously refine our inference stack with empirical receipts.
- **Next Challenger Queue:** `Cyber-Frost-35B-NVFP4`, `Looped-Qwen4-35B-A3B`, `granite-docling-v2-2b`, `GigaAM-Multilingual-v2`.
