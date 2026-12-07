# Alexandria TTS Stack (`models/tts/`) — FishAudio Drama 3 Primary Assistant TTS & Apache-2.0 Resale Fallback

Unified, production-ready **OpenAI-compatible `/v1/audio/speech`** serving recipes, strict 3-state fail-closed FACL v1.0 license guards, native `44,100 Hz` PCM streaming (with `24,000 Hz` Pipecat & `16,000 Hz` telephony streaming resample + pre-encoded `vq_codes`), and streaming latency benchmarking ([`tts_bench.py`](tts_bench.py)).

> **Honesty Charter Notice:** **`fishaudio/drama-3-int4` on `1× RTX 5090 32GB` (`sm_120`)** is **`live_verified`** (measured `2026-12-06` via `sglang-omni==0.2.0` on `hongccc/sglang-omni:dev`: `40.7 ms` p50 plain / `52.1 ms` p50 cloned PT-BR+EN TTFA, `50.37×` RT @ `c=16`, `29,913 / 32,607 MiB` peak VRAM, `0.13 ms` barge-in, `$0.0151/hr` speech). All other GPU/model combinations remain explicitly tagged **`projected_unmeasured`** until measured on real GPU hardware and committed as verifiable receipts.

---

## 1. Executive Decision & Comparison (Live-Verified against HuggingFace Hub on `2026-12-06`)

**Primary Decision:** **`fishaudio/drama-3`** / **`fishaudio/drama-3-int4`** is Alexandria's **PRIMARY self-hosted assistant TTS** for Automagik, Alex, and Jerry's own first-party voice assistants and audio pipelines. `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (1.7B) has significantly weaker voice quality and is retained (alongside `cloud0day3/spero-1`) strictly as an **optional Apache-2.0 fallback** if offering standalone third-party public TTS-as-a-Service API resale.

| Priority / Track | Alex Model ID | HuggingFace Repo | License (Verified) | Permitted Scope | Params / Disk Size / Rate | Languages | Streaming Runtime | Upstream Reference TTFA |
|---|---|---|---|---|---|---|---|---:|
| **PRIMARY — First-Party Assistant TTS** | **`alex-tts-drama3`** *(aliases: `alex-tts-pt`, `alex-tts-en`)* | [`fishaudio/drama-3`](https://huggingface.co/fishaudio/drama-3) & [`fishaudio/drama-3-int4`](https://huggingface.co/fishaudio/drama-3-int4) | **[FACL v1.0](https://huggingface.co/fishaudio/drama-3/raw/main/LICENSE)** (`2026-10-13`) | **First-party assistant voice** (`Section III(c)(1)`, `< USD 500,000/yr` gross rev) & internal demo (`Section II`). **Public TTS resale API HARD BLOCKED (`Section III(c)`).** | `35.9B` / `3B` active (`41.5 GB` FP8 / `24.0 GB` INT4) · **`44,100 Hz`** native (`24k`/`16k` resample) · `16` speakers | **PT-BR + EN** + 80+ | SGLang-Omni v0.2.0 (`hongccc/sglang-omni:dev`) + 3-state guarded [`fishaudio-drama3/serve_openai_fish.py`](fishaudio-drama3/serve_openai_fish.py) | **`40.7 ms` plain / `52.1 ms` cloned** *(live_verified `1× RTX 5090 32GB`)* |
| **Optional Fallback — Public TTS Resale Only** | **`alex-tts-qwen3`** | [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | **`apache-2.0`** | Optional fallback for standalone public TTS-as-a-Service resale | `1.93B` BF16 (`3.86 GB`) · `12.5 Hz` · `24,000 Hz` | **PT-BR + EN** + 8 more | `qwen-tts` / vLLM-Omni + [`qwen3-tts/serve_openai_tts.py`](qwen3-tts/serve_openai_tts.py) | `~97 ms` *(upstream claim)* |
| **Optional Fallback — Public TTS Resale Only (EN)** | **`alex-tts-spero1`** | [`cloud0day3/spero-1`](https://huggingface.co/cloud0day3/spero-1) *(on `Qwen3-TTS-12Hz-1.7B-Base`)* | **`apache-2.0`** | Optional EN fallback for standalone public TTS-as-a-Service resale | `462 MB` FP32 LoRA + `3.86 GB` base (`4.32 GB`) · `24,000 Hz` | **EN-US** (`spero-f1`, `spero-m1`) | `spero-tts` + [`qwen3-tts/serve_openai_tts.py`](qwen3-tts/serve_openai_tts.py) | `~152 ms` *(upstream Blackwell claim)* |

### Audited Sibling Repos (Primary-Source Verification)

- **FishAudio Ecosystem (Important Section V Distinction):**
  - `fishaudio/drama-3` & `fishaudio/drama-3-int4` are covered by **Fish Audio Community License v1.0 (FACL v1.0, `2026-10-13`)**, whose Section III(c)(1) explicitly exempts first-party assistant spoken replies.
  - `fishaudio/s2-pro` (`4.56B`, `fish-audio-research-license`) is **explicitly excluded from FACL v1.0 under Section V** — remains strictly internal non-commercial only.
  - `fishaudio/openaudio-s1-mini` & `fishaudio/fish-speech-1.5` (`cc-by-nc-sa-4.0`) remain strictly non-commercial only.
- **Apache-2.0 Optional Fallback Siblings (`Qwen3-TTS` family):**
  - `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (`3.83 GB`), `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (`3.83 GB`), `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (`1.83 GB`).

---

## 2. Three-State Fail-Closed FACL v1.0 License Guard & Compliance Rules

Verified verbatim against [`https://huggingface.co/fishaudio/drama-3/raw/main/LICENSE`](https://huggingface.co/fishaudio/drama-3/raw/main/LICENSE) (FACL v1.0, October 13, 2026):

1. **`public-tts-resale-api` -> HARD BLOCKED (`exit 78` / HTTP `403`, Section III(c)):**
   - Standalone third-party TTS-as-a-Service API/SDK/model-hosting resale is strictly forbidden regardless of revenue without a separate written Fish Audio commercial license.
   - `fishaudio/drama-3` remains isolated in `internal_only_roster` in [`alex-catalog.json`](../../alex-catalog.json) and is **never** emitted to public LiteLLM third-party resale billing (`test_fish_audio_and_internal_models_never_emit_to_public_litellm`).
   - Any startup with `ALEX_PUBLIC_TTS_RESALE=1`, `ALEX_PUBLIC_BILLING=1`, `ALEX_PUBLIC_API_ENABLED=1`, or `ALEX_FISH_LICENSE_SCOPE=public-tts-resale-api` exits immediately (`78`), and any request carrying public billing or resale headers returns HTTP `403`.
2. **`product-assistant-voice` -> ALLOWED (`Section III(c)(1)` + `Section III(a)-(b)`):**
   - Verbatim Section III(c)(1): *"None of the following is a Hosted Service: (1) generating speech for content that You create, select, or control, or that Your own product generates (for example, narration, dubbing, game or app characters, or an assistant's spoken replies), and delivering that speech in or with Your products or services."*
   - Free commercial use while aggregate Annual Gross Revenue is **`< USD 500,000`** (with `30`-day written notice to Fish Audio per Section III(b) + `90`-day transition period upon reaching `$500K/yr`).
   - Mandatory compliance enforced in headers and voice registry:
     - Prominently display **`"Built with Fish Audio"`** (`X-Alex-Attribution: Built with Fish Audio`, Section IV(a)).
     - Consented voice references only (`consent_verified: true`) & zero watermark removal (Section IV(b)).
     - **Strict no-distillation / no-training rule:** NEVER use FishAudio outputs to train, distill, or improve any other speech/audio/voice model (`X-Alex-Training-Use-Allowed: false`, Section IV(b)).
3. **`internal-demo-non-commercial` -> ALLOWED (`Section II`):**
   - Research, evaluation, and internal non-commercial demos (`ALEX_FISH_LICENSE_SCOPE=internal-demo-non-commercial` or backwards-compatible `ALEX_INTERNAL_DEMO_ONLY=1`).

---

## 3. GPU VRAM Sizing & Live-Verified `1× RTX 5090 32GB` Receipts

> **`fishaudio/drama-3-int4` on `1× RTX 5090 32GB` (`sm_120`)** is **`live_verified`** (`hongccc/sglang-omni:dev`, `sglang-omni==0.2.0`, CUDA 13.0, `torch 2.14.1+cu130`; full receipt in [`inference-recipes` `BENCHMARKS.md`](https://github.com/namastex888/inference-recipes/blob/dev/models/fishaudio-drama3/gpus/rtx-5090-32gb/BENCHMARKS.md)). All other entries remain **`projected_unmeasured`**.

| GPU | **PRIMARY: `alex-tts-drama3` (`fishaudio/drama-3` / `drama-3-int4`)** | Optional Fallback: `alex-tts-qwen3` | Optional Fallback: `alex-tts-spero1` |
|---|---|---|---|
| **`RTX 5090 32GB`** (Blackwell SM120) | **`live_verified` `drama-3-int4`** · **`29,913 / 32,607 MiB`** (`2.69 GiB` free, `50,606` BF16 KV tokens, `16` Mamba slots) · **`40.7 ms`** plain / **`52.1 ms`** cloned TTFA · **`50.37×` RT** @ `c=16` · **`$0.0151/hr` speech** · **`0.13 ms`** barge-in · **`44 s`** warm boot | BF16 · `~6.5 GB` VRAM · `c<=16` *(projected_unmeasured)* | BF16 · `~10.5 GB` VRAM · `c<=12` *(projected_unmeasured)* |
| **`RTX PRO 6000 96GB`** (Blackwell) | **`drama-3`** (FP8 MoE + BF16 dense) · `~48.0 GB` VRAM · `c<=32` · est. `105 ms` TTFA *(projected_unmeasured)* | BF16 · `~8.0 GB` VRAM · `c<=32` *(projected_unmeasured)* | BF16 · `~14.0 GB` VRAM · `c<=24` *(projected_unmeasured)* |
| **`A100 80GB`** (Ampere SM80) | **`drama-3-int4`** (W4A16 GPTQ-Marlin; SM80 has no FP8 Tensor Cores) · `~29.0 GB` VRAM · `c<=16` *(projected_unmeasured)* | BF16 · `~7.5 GB` VRAM · `c<=24` *(projected_unmeasured)* | BF16 · `~13.5 GB` VRAM · `c<=20` *(projected_unmeasured)* |
| **`RTX 4060 Ti 16GB`** (Ada SM89) | **Unsupported** (`drama-3-int4` requires `>=32 GB` GPU) | BF16 · `~5.5 GB` VRAM · `c<=4` *(projected_unmeasured)* | BF16 · `~6.5 GB` VRAM · `c<=3` *(projected_unmeasured)* |

### Live-Verified `1× RTX 5090 32GB` Streaming Sweep (`44.1 kHz` PCM, PT-BR + EN)

| Mode & Concurrency | TTFA p50 | TTFA p95 | RTF Mean | Aggregate RT | Peak VRAM | Avg / Peak Watts | Wh / 1,000 audio-s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Plain `c=1`** | **`40.7 ms`** | **`41.6 ms`** | **`0.119`** (`8.4×`) | **`8.29×`** | `29,907 MiB` | `293 / 295 W` | `9.82 Wh` |
| **Plain `c=8`** | **`71.0 ms`** | **`150.0 ms`** | **`0.214`** (`4.7×`) | **`30.77×`** | `29,909 MiB` | `315 / 331 W` | `2.84 Wh` |
| **Plain `c=16`** | **`228.8 ms`** | **`250.8 ms`** | **`0.267`** (`3.7×`) | **`50.37×`** | **`29,913 MiB`** | `336 / 368 W` | **`1.855 Wh`** |
| **Cloned PT-BR+EN `c=1`** | **`52.1 ms`** | **`52.8 ms`** | **`0.121`** (`8.3×`) | **`8.14×`** | `29,907 MiB` | — | — |
| **Cloned PT-BR+EN `c=4`** | **`64.5 ms`** | **`139.5 ms`** | **`0.177`** (`5.6×`) | **`20.56×`** | `29,907 MiB` | — | — |
| **Cloned PT-BR+EN `c=8`** | **`125.4 ms`** | **`209.8 ms`** | **`0.219`** (`4.6×`) | **`30.42×`** | `29,909 MiB` | — | — |

- **Barge-in cancel (`5` runs):** **`0.13 ms` p50 / `0.19 ms` p95**.
- **Economics (`50.37×` RT = `181,332` audio-s / GPU-hr):** **`$0.0151 / hr of speech`** (`$0.00025/min`) at `$0.7611/h` Brazil RTX 5090 (`$0.0117 / hr` at `$0.59/h` US RTX 5090), **`6.68 Wh / hr of speech`**.
- **Warm-boot persistence:** Mount `/root/.triton` and `/root/.cache` as persistent volumes (`docker-compose.yml` includes both) to cut restart time from `~5.5 min` (`sm_120f` JIT) down to **`44 s`**.

---

## 4. Unified OpenAI `/v1/audio/speech` Contract (`44.1 kHz` Native + `24k`/`16k` Resample + `vq_codes`)

Every TTS server in `models/tts/` speaks the exact same OpenAI-compatible streaming wire protocol so Pipecat ([`pipecat_qwen4_voice.py`](../qwen4/client-profiles/pipecat/pipecat_qwen4_voice.py)), Automagik, Cekura `tts-bench`, and any OpenAI SDK swap backends with zero protocol changes:

- `POST /v1/audio/speech`
  ```json
  {
    "model": "alex-tts-drama3",
    "input": "Olá! O saldo disponível hoje é de R$ 10,50.",
    "voice": "speaker:0",
    "response_format": "pcm",
    "sample_rate": 24000,
    "speed": 1.0,
    "stream": true
  }
  ```
  - **Native Drama 3 rate:** `44100 Hz` (`pcm_s16le`, mono) with zero-dependency streaming resample to `24000 Hz` (Pipecat/WebRTC) or `16000 Hz` (telephony/SIP).
  - **Pre-encoded `vq_codes` fast path:** Pass `vq_codes` directly in the request body OR register consented voices in `FISH_VOICES_FILE` to skip per-request reference audio encoding (`~89 ms` upstream TTFA on SGLang-Omni).
  - Supported `response_format`: `pcm`, `wav`, `opus`, `mp3`.
- `GET /v1/models`, `GET /v1/models/{model}`, `GET /health`, `GET /metrics`.

---

## 5. Quickstart

### A. PRIMARY — FishAudio Drama 3 First-Party Assistant TTS

```bash
cd models/tts/fishaudio-drama3
cp .env.example .env
# Defaults to ALEX_FISH_LICENSE_SCOPE=product-assistant-voice, ALEX_FISH_ANNUAL_REV_UNDER_500K=1,
# ALEX_PUBLIC_TTS_RESALE=0, FISH_MODEL_PATH=fishaudio/drama-3-int4, FISH_OUTPUT_SAMPLE_RATE=44100.
docker compose up -d --build
```

### B. Optional Fallback — Apache-2.0 Public TTS Resale Stack (`qwen3-tts` / `spero-1`)

```bash
cd models/tts/qwen3-tts
cp .env.qwen3-tts-1.7b-pt-en.example .env
docker compose up -d --build qwen3-tts
# Or EN fallback:
docker compose --env-file .env.spero-1-en.example --profile spero up -d --build spero-1
```

### C. Benchmark & Verification

```bash
# Benchmark primary Drama 3 assistant gateway (44.1 kHz native or 24 kHz Pipecat resample):
python3 models/tts/tts_bench.py \
  --base-url http://127.0.0.1:8102 \
  --model alex-tts-drama3 \
  --voice speaker:0 \
  --response-format pcm \
  --concurrency 1,4 \
  --out /tmp/tts-bench-drama3-receipt.json

# Run unit & invariant suites:
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s models/tts -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s cognition/voice -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tools/alex-roster -v
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify-all.py
```

---

## 6. Files in `models/tts/`

- [`tts-adoption-spec.json`](tts-adoption-spec.json) — Canonical TTS stack spec (Drama 3 primary assistant TTS + 3-state FACL v1.0 guard + optional Apache-2.0 public resale fallbacks).
- [`fishaudio-drama3/`](fishaudio-drama3/docker-compose.yml) — Primary self-hosted assistant TTS Docker recipe + 3-state fail-closed OpenAI `/v1/audio/speech` gateway (`44.1 kHz` native, `24k`/`16k` resample, `vq_codes`).
- [`qwen3-tts/`](qwen3-tts/docker-compose.yml) — Optional Apache-2.0 fallback recipes for standalone public TTS-as-a-Service resale (`Qwen3-TTS-12Hz-1.7B-Base` and `cloud0day3/spero-1`).
- [`tts_bench.py`](tts_bench.py) — Executable stdlib OpenAI `/v1/audio/speech` benchmark & barge-in probe emitting JSON receipts.
- [`test_tts_recipes.py`](test_tts_recipes.py) — Unit & in-process HTTP integration tests (3-state license hard-gates, 44.1 kHz + 24k/16k resample, `vq_codes`, Pipecat wiring, spec consistency).
- [`DEPLOYMENT-HANDOFF.md`](DEPLOYMENT-HANDOFF.md) — Actionable GPU deployment & benchmarking handoff for Recipes Lead and Arca Lead.
