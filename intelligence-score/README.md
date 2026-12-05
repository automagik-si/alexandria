# Intelligence Score & Mandatory Speed SLA Promotion Gate

**Alexandria refuses to trade real-world speed for synthetic benchmark theater.**

As Felipe's hardware alignment rule states: *"If a given model isn't able to run as fast on our hardware, we don't promote it."*

## Two-Part Promotion Gate

Any challenger model in [`../alex-catalog.json`](../alex-catalog.json) (e.g., `Cyber-Frost-35B-NVFP4`, `Looped-Qwen4-35B-A3B`, `Mubit-Qwen4-35B-A3B-NGram-Memory-512`) must pass **both** gates before replacing the current pinned `Qwen/Qwen4-35B-A3B` weights on any `alex-*` role:

1. **Mandatory `speed_sla` Hardware Gate** (defined per role in `alex-catalog.json`):
   - Must meet or exceed `min_per_stream_tps`, `max_ttft_ms`, and `max_wh_per_1m` on our real target pool hardware (`5090`, `CMP 170HX 64GB`, `PRO 6000 Max-Q`, `2× 4060 Ti 16GB`).
   - Must pass all 3 deterministic health canaries in [`../canaries.json`](../canaries.json).
2. **Held-Out Intelligence Score Gate:**
   - Must beat the incumbent on the role's held-out evaluation suite (including multi-agent **Realism-Bench v2.0** runs via `https://llm.automagik.si/v1` for coding/swarm roles, **SecEval / Cyber-10** for `alex-cyber-red` / `alex-cyber-blue`, **PT-BR + EN human naturalness** for `alex-cx`, and **1-NED document accuracy** for `alex-ocr`).
   - Must carry a verified permissive license from `license_policy.public_billing_allowlist` (`Apache-2.0`, `MIT`, `BSD-2/3-Clause`, `CC-BY-4.0`).

## Current Status

- **Live Baseline:** All `alex-*` conversational/coding/specialist LLMs are pinned to stock `Qwen/Qwen4-35B-A3B` (`Apache-2.0`).
- **Live Canary Proof (RTX 5090):** `525 tok/s` (`alex-fast`) and `92.6 ms` 1st-sentence latency (`alex-voice`, `enable_thinking=false` enforced with `reasoning_tokens: 0`).
- **Held-Out Board Snapshots:** `Pending first challenger wave` (next queue: `Cyber-Frost-35B-NVFP4`, `Looped-Qwen4-35B-A3B`, `granite-docling-v2-2b`, `GigaAM-Multilingual-v2`).
