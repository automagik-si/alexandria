# GPU Deployment & Benchmarking Handoff — Alexandria TTS Stack (`models/tts/`)

**Audience:** Recipes Lead (`t3td`) & Arca Lead (`t3px`)
**Scope:** Bring up live GPU containers for the Apache-2.0 public TTS track (`alex-tts-qwen3`, `alex-tts-spero1`) and the strictly isolated internal-only reference track (`alex-tts-fish-demo`), then capture real TTFA / RTF / jitter / barge-in / Wh receipts with [`tts_bench.py`](tts_bench.py).

---

## 1. Pre-Flight Checklist & Strict License Isolation

- **Public Gateway (`llm.automagik.si` / LiteLLM / Arca Billing):**
  - **ONLY** wire `alex-tts-qwen3` (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`, Apache-2.0) and `alex-tts-spero1` (`cloud0day3/spero-1`, Apache-2.0).
  - **NEVER** register `fishaudio/drama-3` or `fishaudio/drama-3-int4` in public LiteLLM, public routing tables, or billing pipelines. Both carry the Fish Audio Community License Agreement v1.0 (`2026-10-13`) whose **Section III(c) prohibits any Hosted Service regardless of revenue**.
- **Voice-Actor Consent Gate (for public Alex PT-BR & EN voices):**
  - Mount consented raw human voice-actor `.wav` clips (`24 kHz`, mono, `3–15 s`) plus `voices.json` matching `voice_profile_schema` in [`tts-adoption-spec.json`](tts-adoption-spec.json) (`commercial_rights_verified: true`, `synthetic_fishaudio_origin: false`).
  - Never use FishAudio audio outputs as voice references or training data for public Alex voices.

---

## 2. Step-by-Step GPU Bring-Up

### Track A — Public Apache-2.0 (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`, PT-BR + EN)

Target GPU: `RTX 5090 32GB` (SM120 Blackwell; Dockerfile uses `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel` with safe default `INSTALL_FLASH_ATTN=0` + `QWEN3_ATTN_IMPL=sdpa`) or `RTX 4060 Ti 16GB` / `RTX PRO 6000 96GB` / `A100 80GB`.

```bash
cd models/tts/qwen3-tts
cp .env.qwen3-tts-1.7b-pt-en.example .env
# REQUIRED for -Base checkpoint: mount consented ./voices/voices.json (ALEX_VOICES_FILE)
# OR set QWEN3_TTS_DEFAULT_REF_AUDIO and QWEN3_TTS_DEFAULT_REF_TEXT in .env.
docker compose up -d --build qwen3-tts

# Wait for readiness (including single-model prewarm lookup):
curl -fsS http://127.0.0.1:8100/health
curl -fsS http://127.0.0.1:8100/v1/models
curl -fsS http://127.0.0.1:8100/v1/models/alex-tts-qwen3
```

### Track B — Public Apache-2.0 (`cloud0day3/spero-1`, English `#1` Design Arena)

Target GPU: `RTX 5090 32GB` or `RTX PRO 6000 96GB` / `A100 80GB`.

```bash
cd models/tts/qwen3-tts
docker compose --env-file .env.spero-1-en.example --profile spero up -d --build spero-1

# Wait for readiness:
curl -fsS http://127.0.0.1:8101/health
curl -fsS http://127.0.0.1:8101/v1/models
```

### Track C — Internal Demo Only (`fishaudio/drama-3` / `fishaudio/drama-3-int4`)

Bind **ONLY** to loopback (`127.0.0.1`) or an isolated internal demo VPC — never a public ingress!

- On **`RTX 5090 32GB`** or **`A100 80GB` (SM80)**: set `FISH_MODEL_PATH=fishaudio/drama-3-int4` (`24.0 GB`, W4A16 GPTQ-Marlin).
- On **`RTX PRO 6000 96GB`** or **`H200`**: set `FISH_MODEL_PATH=fishaudio/drama-3` (`41.5 GB`, FP8 MoE + BF16 dense).

```bash
cd models/tts/fishaudio-drama3
cp .env.example .env
# Confirm .env has ALEX_INTERNAL_DEMO_ONLY=1 and ALEX_PUBLIC_BILLING=0
docker compose up -d --build

# Verify fail-closed headers:
curl -i -sS http://127.0.0.1:8102/health | grep -iE 'X-Alex-License-Scope|X-Alex-Commercial-Allowed'
```

---

## 3. Capture Verifiable GPU Receipts (`tts_bench.py`)

Run [`tts_bench.py`](tts_bench.py) against each live container while sampling GPU power (`nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -l 1`):

```bash
# 1) Qwen3-TTS bilingual PT-BR + EN receipt
python3 models/tts/tts_bench.py \
  --base-url http://127.0.0.1:8100 \
  --model alex-tts-qwen3 \
  --voice alex-ptbr-default \
  --language all \
  --response-format pcm \
  --concurrency 1,2,4,8 \
  --barge-in-runs 5 \
  --gpu-label "RTX-5090-32GB" \
  --out /tmp/receipt-qwen3-tts.json

# 2) Spero-1 EN receipt
python3 models/tts/tts_bench.py \
  --base-url http://127.0.0.1:8101 \
  --model alex-tts-spero1 \
  --voice spero-f1 \
  --language en \
  --response-format pcm \
  --concurrency 1,2,4,8 \
  --barge-in-runs 5 \
  --gpu-label "RTX-5090-32GB" \
  --out /tmp/receipt-spero1.json

# 3) Internal FishAudio Drama 3 comparison receipt (internal benchmark only)
python3 models/tts/tts_bench.py \
  --base-url http://127.0.0.1:8102 \
  --model alex-tts-fish-demo \
  --voice default \
  --language all \
  --response-format pcm \
  --concurrency 1,2,4 \
  --barge-in-runs 5 \
  --gpu-label "RTX-5090-32GB" \
  --out /tmp/receipt-fish-drama3-internal.json
```

---

## 4. Promotion Gate to Public `alex-tts` (Arca Lead `t3px`)

Before promoting `alex-tts-qwen3` / `alex-tts-spero1` from `projected_unmeasured` to `live_verified`:

1. **Cekura `tts-bench` Latency & Streaming Gate** (defined in [`tts-adoption-spec.json`](tts-adoption-spec.json)):
   - `ttfa_p50_ms <= 120 ms` and `ttfa_p95_ms <= 180 ms` (streaming `pcm`)
   - `rtf_p95 <= 0.40` (at target operating concurrency)
   - `chunk_jitter_p95_ms <= 60 ms`
   - `barge_in_cancel_p95_ms <= 50 ms`
2. **Bilingual Pronunciation & Quality Spot-Check:**
   - Verify PT-BR currency (`R$ 10,50`), acronyms (`CPF`, `CNPJ`, `PIX`, `LGPD`), and natural conversational cadence.
   - Verify EN currency, numbers, technical terms, and natural conversational cadence.
3. **Energy & Cost Receipt:**
   - Record measured GPU Watts (`nvidia-smi`), audio-seconds generated per GPU-hour, and Wh per 1,000 audio-seconds before updating `gpu-economics.json` and `alex-catalog.json`.
4. **Pipecat Integration Check:**
   - Smoke-test [`models/qwen4/client-profiles/pipecat/pipecat_qwen4_voice.py`](../qwen4/client-profiles/pipecat/pipecat_qwen4_voice.py) with `create_alex_tts_service(model="alex-tts-qwen3", base_url=...)` alongside `create_qwen4_voice_llm(model="alex-voice")` and confirm end-to-end mouth-to-ear latency `< 480 ms` on a regional PoP (`cognition/voice/voice-pipeline-spec.json`).
