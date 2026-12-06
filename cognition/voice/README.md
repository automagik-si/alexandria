# Cognition — Sub-500ms Bilingual Voice Pipeline (`cognition/voice/`)

Spec and executable streaming utilities for Alexandria's non-blocking voice lane (`alex-voice`, `alex-turn`, `alex-stt`, and the Apache-2.0 public TTS track).

## Components
- **[`voice-pipeline-spec.json`](voice-pipeline-spec.json)** — Open-weights voice stack contract (`pipecat-ai/smart-turn-v3` BSD-2-Clause + `ai-sage/GigaAM-Multilingual-v2` MIT + `Qwen/Qwen4-35B-A3B` `enable_thinking=false` Apache-2.0 + Apache-2.0 public TTS track; explicitly excluding non-commercial internal demos from public billing).
- **[`voice_budget.py`](voice_budget.py)** — Incremental PT-BR/EN `SentenceStreamChunker` (flushes speakable chunks to TTS on the first sentence/clause boundary without mangling abbreviations, `R$ 10,50` decimals, `v1.2`, or URLs) plus `compute_voice_turn_budget` modeling why regional GPU PoPs (`runtime/global-pops.json`) + persistent HTTP/2/WebRTC keep voice-to-voice response under `500 ms`.
- **[`cekura/`](cekura/README.md)** — Native Cekura Voice Benchmarks integration ([`cekura-suite-matrix.json`](cekura/cekura-suite-matrix.json) + [`alex_cekura_runner.py`](cekura/alex_cekura_runner.py)) covering all 6 [`cekura-ai/cekura-bench`](https://github.com/cekura-ai/cekura-bench) suites (`stt`, `tts`, `turn`, `s2s`, `redteam`, `agent`) with OpenAI-compatible adapters, Pipecat wiring, license hard-gates, and cryptographic SHA-256 receipts (`cekura_alex_receipt_v1`).

## Run Tests
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s cognition/voice -v
```
