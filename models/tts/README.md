# Alexandria TTS Stack (`models/tts/`) — Apache-2.0 Public Track & Internal FishAudio Reference

Unified, production-ready **OpenAI-compatible `/v1/audio/speech`** serving recipes, strict license isolation guards, and streaming latency benchmarking (`tts_bench.py`) for Alexandria's adopted Text-to-Speech models.

> **Honesty Charter Notice:** All Alexandria GPU latencies, throughputs, and VRAM estimates in this directory are explicitly tagged **`projected_unmeasured`** until captured on real GPU hardware with [`tts_bench.py`](tts_bench.py) and committed as verifiable receipts. Upstream vendor numbers (HuggingFace model cards) are cited separately as upstream reference claims, never presented as Alexandria receipts.

---

## 1. Executive Comparison (Live-Verified against HuggingFace Hub on `2026-12-06`)

| Track | Alex Model ID | HuggingFace Repo | License (Verified) | Public Billing / Hosted API? | Params / Disk Size | Languages | Streaming Runtime | Upstream Reference TTFA |
|---|---|---|---|---|---|---|---:|---:|
| **Public Commercial (`alex-tts`)** | **`alex-tts-qwen3`** | [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | **`apache-2.0`** | **YES (`public_commercial_eligible: true`)** | `1.93B` BF16 (`3.86 GB`) · `12.5 Hz` · `24 kHz` | **PT-BR + EN** + 8 more | `qwen-tts` (BF16 + FA2) / vLLM-Omni + [`qwen3-tts/serve_openai_tts.py`](qwen3-tts/serve_openai_tts.py) | `~97 ms` *(upstream claim)* |
| **Public Commercial (`alex-tts`)** | **`alex-tts-spero1`** | [`cloud0day3/spero-1`](https://huggingface.co/cloud0day3/spero-1) *(on `Qwen3-TTS-12Hz-1.7B-Base`)* | **`apache-2.0`** | **YES (`public_commercial_eligible: true`)** | `462 MB` FP32 LoRA + `3.86 GB` base (`4.32 GB`) · `24 kHz` | **EN-US** (`spero-f1` DPO, `spero-m1` GRPO) | `spero-tts` (Triton single-graph BF16) + [`qwen3-tts/serve_openai_tts.py`](qwen3-tts/serve_openai_tts.py) | `~152 ms` *(upstream Blackwell claim, `#1` Design Arena)* |
| **Internal Demo Only** | **`alex-tts-fish-demo`** | [`fishaudio/drama-3`](https://huggingface.co/fishaudio/drama-3) & [`fishaudio/drama-3-int4`](https://huggingface.co/fishaudio/drama-3-int4) | **`fish-audio-research-license`** *(Community License v1.0, `2026-10-13`)* | **NO — HARD BLOCKED** *(Section III(c) forbids Hosted Services)* | `35.9B` total / `3B` active (`41.5 GB` FP8 / `24.0 GB` INT4) · `16` speakers | **PT + EN** + 80+ | SGLang-Omni / vLLM-Omni + fail-closed [`fishaudio-drama3/serve_openai_fish.py`](fishaudio-drama3/serve_openai_fish.py) | `88.9 ms` p50 @ `c=1` *(upstream H200 claim)* |

### Audited Sibling Repos (Primary-Source Verification)

- **Apache-2.0 Public Siblings (Qwen3-TTS family):**
  - `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (`apache-2.0`, `3.83 GB`) — instruction-controlled voice design (generate reference clips -> clone on `1.7B-Base`).
  - `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (`apache-2.0`, `3.83 GB`) — pre-packaged multi-speaker baseline.
  - `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (`apache-2.0`, `1.83 GB`) — compact Apache-2.0 edge fallback.
- **FishAudio Ecosystem (ALL Restricted — Zero Apache-2.0 Weights):**
  - `fishaudio/s2-pro` (`2026-03-09`, `4.56B` Dual-AR, `11.01 GB`, `fish-audio-research-license`, gated non-commercial only).
  - `fishaudio/openaudio-s1-mini` & `fishaudio/fish-speech-1.5` (`cc-by-nc-sa-4.0`, non-commercial).

---

## 2. Hard License Separation & Voice Ownership Rules

1. **Public Commercial Track (`alex-tts-qwen3`, `alex-tts-spero1`):**
   - Strictly **Apache-2.0** weights and serving code.
   - Eligible for public `alex-tts` API routing, billing, Pipecat voice lanes, and Automagik CX.
   - Signature Alex PT-BR and EN voices MUST be built exclusively from **consented raw human voice-actor recordings** with explicit commercial contracts (validated against `voice_profile_schema` in [`tts-adoption-spec.json`](tts-adoption-spec.json)).
2. **Internal Demo Reference Track (`fishaudio/drama-3` & `fishaudio/drama-3-int4`):**
   - Verified verbatim from `fishaudio/drama-3/LICENSE` (Fish Audio Community License Agreement v1.0, Section III(c)): **Hosted Services (API/SDK/model-hosting for third parties) are prohibited regardless of revenue without a separate written license agreement from Fish Audio.**
   - Remains strictly isolated in `internal_only_roster` in [`alex-catalog.json`](../../alex-catalog.json) — **never** emitted to public LiteLLM/billing configs (`test_fish_audio_and_internal_models_never_emit_to_public_litellm`).
   - [`fishaudio-drama3/serve_openai_fish.py`](fishaudio-drama3/serve_openai_fish.py) enforces a **fail-closed runtime guard**: refuses to boot unless `ALEX_INTERNAL_DEMO_ONLY=1`, refuses to boot if `ALEX_PUBLIC_BILLING=1`, and attaches `X-Alex-License-Scope: internal-demo-non-commercial` + `X-Alex-Commercial-Allowed: false` to every response.
   - **Never** use FishAudio outputs to generate synthetic training datasets for public Alex voices.

---

## 3. GPU VRAM Sizing Matrix (`projected_unmeasured`)

> All Alexandria runtime numbers below are **`projected_unmeasured`** capacity guides for deployment planning. Replace with measured receipts via [`tts_bench.py`](tts_bench.py) once deployed on GPU.

| GPU | `alex-tts-qwen3` (`Qwen3-TTS-12Hz-1.7B-Base`) | `alex-tts-spero1` (`cloud0day3/spero-1`) | `alex-tts-fish-demo` (`fishaudio/drama-3` / `drama-3-int4`) |
|---|---|---|---|
| **`RTX 4060 Ti 16GB`** (Ada SM89) | BF16 · `~5.5 GB` VRAM · `c<=4` · est. `115 ms` TTFA *(projected_unmeasured)* | BF16 fast stream · `~6.5 GB` VRAM · `c<=3` · est. `180 ms` TTFA *(projected_unmeasured)* | **Unsupported** (`drama-3-int4` needs `~26.5 GB` VRAM) |
| **`RTX 5090 32GB`** (Blackwell SM120) | BF16 · `~6.5 GB` VRAM · `c<=16` · est. `85 ms` TTFA *(projected_unmeasured)* | BF16 stream / 6-stream · `~10.5 GB` VRAM · `c<=12` · est. `145 ms` TTFA *(projected_unmeasured)* | **`drama-3-int4`** (W4A16 GPTQ-Marlin) · `~26.5 GB` VRAM · `c<=4` · est. `135 ms` TTFA *(projected_unmeasured)* |
| **`RTX PRO 6000 96GB`** (Blackwell) | BF16 · `~8.0 GB` VRAM · `c<=32` · est. `90 ms` TTFA *(projected_unmeasured)* | BF16 6-stream D-sel · `~14.0 GB` VRAM · `c<=24` · est. `150 ms` TTFA *(projected_unmeasured)* | **`drama-3`** (FP8 MoE + BF16 dense) · `~48.0 GB` VRAM · `c<=32` · est. `105 ms` TTFA *(projected_unmeasured)* |
| **`A100 80GB`** (Ampere SM80) | BF16 · `~7.5 GB` VRAM · `c<=24` · est. `95 ms` TTFA *(projected_unmeasured)* | BF16 6-stream D-sel · `~13.5 GB` VRAM · `c<=20` · est. `160 ms` TTFA *(projected_unmeasured)* | **`drama-3-int4`** (W4A16 GPTQ-Marlin; SM80 has no FP8 Tensor Cores) · `~29.0 GB` VRAM · `c<=16` · est. `130 ms` TTFA *(projected_unmeasured)* |

---

## 4. Unified OpenAI `/v1/audio/speech` Contract (Zero Protocol Reinvention)

Every TTS server in `models/tts/` speaks the exact same OpenAI-compatible streaming wire protocol so Pipecat ([`pipecat_qwen4_voice.py`](../qwen4/client-profiles/pipecat/pipecat_qwen4_voice.py)), Automagik, Cekura `tts-bench`, and any OpenAI SDK swap backends with a single `model` + `base_url` change:

- `POST /v1/audio/speech`
  ```json
  {
    "model": "alex-tts-qwen3",
    "input": "Olá! O saldo disponível hoje é de R$ 10,50.",
    "voice": "alex-ptbr-default",
    "response_format": "pcm",
    "speed": 1.0,
    "stream": true
  }
  ```
  - Supported `response_format`: `pcm` (`pcm_s16le`, mono, `24000 Hz`, lowest TTFA — recommended for Pipecat/WebRTC), `wav` (streaming RIFF/WAV header + PCM chunks), `opus`, `mp3`.
  - Streams chunked binary audio immediately as frames decode; client disconnect cancels synthesis immediately (barge-in safe).
- `GET /v1/models` and `GET /v1/models/{model}` — OpenAI model list & single-model lookup (prewarm/readiness compatible) with license scope metadata.
- `GET /health` — readiness & backend status JSON.
- `GET /metrics` — Prometheus text + JSON TTFA/RTF/request counters.

---

## 5. Quickstart

### A. Public Commercial Apache-2.0 Stack (`qwen3-tts` + `spero-1`)

> **Voice Reference Requirement (`-Base` checkpoint):** `Qwen/Qwen3-TTS-12Hz-1.7B-Base` is a voice-cloning Base model (it has no built-in CustomVoice speakers). Either register consented voice profiles in `/voices/voices.json` (`ALEX_VOICES_FILE`) OR set `QWEN3_TTS_DEFAULT_REF_AUDIO` and `QWEN3_TTS_DEFAULT_REF_TEXT` in `.env`. Without either, the server returns a clean HTTP `400` JSON error explaining how to configure them.
> **CUDA / Blackwell Note:** Dockerfiles build on `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel` (SM120 Blackwell / SM89 Ada / SM80 Ampere + `nvcc`). Defaults use portable `QWEN3_ATTN_IMPL=sdpa` and `INSTALL_FLASH_ATTN=0`; set `INSTALL_FLASH_ATTN=1` + `QWEN3_ATTN_IMPL=flash_attention_2` optionally when building for a matching GPU arch.

```bash
cd models/tts/qwen3-tts

# Profile 1: Bilingual PT-BR + EN on Qwen3-TTS-12Hz-1.7B-Base (Apache-2.0)
cp .env.qwen3-tts-1.7b-pt-en.example .env
# Populate ./voices/voices.json OR set QWEN3_TTS_DEFAULT_REF_AUDIO & QWEN3_TTS_DEFAULT_REF_TEXT in .env
docker compose up -d --build qwen3-tts

# Profile 2: Design Arena #1 English on cloud0day3/spero-1 (Apache-2.0)
docker compose --env-file .env.spero-1-en.example --profile spero up -d --build spero-1
```

### B. Internal Demo Only — FishAudio Drama 3 (Non-Commercial Guarded)

```bash
cd models/tts/fishaudio-drama3
cp .env.example .env
# Requires ALEX_INTERNAL_DEMO_ONLY=1 and ALEX_PUBLIC_BILLING=0 (enforced fail-closed!)
docker compose up -d --build
```

### C. Benchmark & Readiness Probe (`tts_bench.py`)

```bash
# Run bilingual PT-BR + EN TTFA, RTF, jitter, barge-in cancel & concurrency probe:
python3 models/tts/tts_bench.py \
  --base-url http://127.0.0.1:8100 \
  --model alex-tts-qwen3 \
  --voice alex-ptbr-default \
  --response-format pcm \
  --concurrency 1,4 \
  --out /tmp/tts-bench-receipt.json
```

### D. Run Verification & Tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s models/tts -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tools/alex-roster -v
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify-all.py
```

---

## 6. Files in `models/tts/`

- [`tts-adoption-spec.json`](tts-adoption-spec.json) — Machine-readable canonical TTS stack spec, verified HF metadata, VRAM matrix, voice-profile consent schema, and Cekura `tts-bench` targets.
- [`qwen3-tts/`](qwen3-tts/docker-compose.yml) — Apache-2.0 public serving recipes for `Qwen/Qwen3-TTS-12Hz-1.7B-Base` and `cloud0day3/spero-1`.
- [`fishaudio-drama3/`](fishaudio-drama3/docker-compose.yml) — Internal-demo-only fail-closed serving recipe for `fishaudio/drama-3` and `fishaudio/drama-3-int4`.
- [`tts_bench.py`](tts_bench.py) — Executable stdlib OpenAI `/v1/audio/speech` benchmark & barge-in probe emitting JSON receipts.
- [`test_tts_recipes.py`](test_tts_recipes.py) — Unit & local in-process HTTP integration test suite (license hard-gate, OpenAI schema/WAV/PCM streaming, barge-in, spec alignment, Pipecat wiring).
- [`DEPLOYMENT-HANDOFF.md`](DEPLOYMENT-HANDOFF.md) — Actionable GPU deployment & benchmarking handoff for Recipes Lead and Arca Lead.
