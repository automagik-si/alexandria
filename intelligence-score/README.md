# Intelligence Score & Mandatory Speed SLA Promotion Gate

**Alexandria refuses to trade real-world speed for synthetic benchmark theater.**

A model that cannot run fast on the hardware we serve from is not promoted.

## Two-Part Promotion Gate

Any challenger model in [`../alex-catalog.json`](../alex-catalog.json) (e.g., `Cyber-Frost-35B-NVFP4`, `Looped-Qwen4-35B-A3B`, `Mubit-Qwen4-35B-A3B-NGram-Memory-512`) must pass **both** gates before replacing the current pinned `Qwen/Qwen4-35B-A3B` weights on any `alex-*` role:

1. **Mandatory `speed_sla` Hardware Gate** (defined per role in `alex-catalog.json`):
   - Must meet or exceed `min_per_stream_tps`, `max_ttft_ms`, and `max_wh_per_1m` on our real target pool hardware (`5090`, `CMP 170HX 64GB`, `PRO 6000 Max-Q`, `2× 4060 Ti 16GB`).
   - Must pass all 3 deterministic health canaries in [`../canaries.json`](../canaries.json).
2. **Held-Out Intelligence Score Gate:**
   - Must beat the incumbent on the role's held-out evaluation suite (including multi-agent **Realism Mark v2.0** runs via `https://llm.automagik.si/v1` for coding/swarm roles, **SecEval / Cyber-10** for `alex-cyber-red` / `alex-cyber-blue`, **PT-BR + EN human naturalness** for `alex-cx`, and **1-NED document accuracy** for `alex-ocr`).
   - Must carry a verified permissive license from `license_policy.public_billing_allowlist` (`Apache-2.0`, `MIT`, `BSD-2/3-Clause`, `CC-BY-4.0`).

## Current Status & First Live Measured Baseline (`2026-12-05`)

- **Live Baseline Weights:** All `alex-*` conversational/coding/specialist LLMs are pinned to stock `Qwen/Qwen4-35B-A3B` (`Apache-2.0`).
- **Automated Gate Runner:** [`eval_gate.py`](eval_gate.py) + [`heldout_prompts.json`](heldout_prompts.json) + [`test_eval_gate.py`](test_eval_gate.py).
- **Raw Unfiltered Live Receipt (via public HTTPS `https://llm.automagik.si/v1`):** [`baselines/2026-12-05-qwen4-live-baseline.json`](baselines/2026-12-05-qwen4-live-baseline.json)

| Role | Live Verdict | Quality | Median Decode | Public WAN TTFT p95 | Notes (No Hype as Evidence) |
|---|---|---:|---:|---:|---|
| **`alex`** | **PASS** | `5/5` (`100%`) | **`420.3 tok/s`** | `506.1 ms` | Clean `reasoning_content` split |
| **`alex-fast`** | **PASS** | `3/3` (`100%`) | **`476.0 tok/s`** | `444.9 ms` | Clears `275 tok/s` & `800 ms` SLA over WAN |
| **`alex-eco`** | **PASS** | `4/5` (`80%`) | **`114.6 tok/s`** | `1,143.9 ms` | Flagged eco worker CoT-in-`content` leak on CX prompt |
| **`alex-voice`** | `REJECT` *(WAN RTT)* | `2/2` (`100%`) | **`251.2 tok/s`** | `428.3 ms` | `reasoning_tokens: 0` verified; `428 ms` includes WAN TLS RTT over `92.6 ms` GPU TTFT |
| **`alex-free`** | `REJECT` *(CoT leak)* | `2/3` (`67%`) | **`112.2 tok/s`** | `1,313.4 ms` | Same eco-worker missing reasoning parser — fix filed ([warning scroll](../scrolls/warnings/README.md)) |
| **`alex-cx`** | `REJECT` *(CoT leak)* | `1/2` (`50%`) | **`109.6 tok/s`** | `625.1 ms` | Same eco-worker CoT leak caught by live gate |

Run the promotion gate yourself against any endpoint:
```bash
ALEX_API_KEY="$KEY" python3 intelligence-score/eval_gate.py --endpoint https://llm.automagik.si/v1 --roles alex,alex-fast,alex-voice
```

- **Next Challenger Queue:** `Cyber-Frost-35B-NVFP4`, `Looped-Qwen4-35B-A3B`, `granite-docling-v2-2b`, `GigaAM-Multilingual-v2`.
