# GPU Deployment & Benchmarking Handoff — Alexandria TTS Stack (`models/tts/`)

**Audience:** Recipes Lead (`t3td`) & Arca Lead (`t3px`)
**Scope:** Deploy **FishAudio Drama 3 (`fishaudio/drama-3-int4` / `fishaudio/drama-3`)** as our **PRIMARY self-hosted first-party assistant TTS** for Automagik, Alex, and Jerry audio pipelines (plus optional Apache-2.0 fallback `qwen3-tts` / `spero-1` strictly for standalone public TTS-as-a-Service resale), and capture live TTFA / RTF / jitter / barge-in / VRAM / Wh receipts with [`tts_bench.py`](tts_bench.py).

---

## 1. Pre-Flight Compliance & Three-State License Isolation (FACL v1.0)

- **First-Party Assistant Voice Pipelines (`product-assistant-voice` — PRIMARY):**
  - Permitted for **`fishaudio/drama-3`** and **`fishaudio/drama-3-int4`** under **FACL v1.0 Section III(c)(1)** (*first-party assistant spoken replies delivered inside our own products/services are explicitly NOT a Hosted Service*) and **Section III(a)-(b)** (free while aggregate Annual Gross Revenue `< USD 500,000`; `30`-day written notice to Fish Audio per Section III(b) + `90`-day transition upon reaching `$500K/yr`).
  - Keep the Drama 3 gateway bound strictly to loopback / private internal assistant network (`127.0.0.1:8102` or internal Arca service mesh) — **NEVER** expose Drama 3 as a standalone public third-party TTS API.
  - Display **"Built with Fish Audio"** in product UI/docs (`X-Alex-Attribution: Built with Fish Audio`, Section IV(a)), use consented voice references only, and **NEVER** train/distill other models on Drama 3 outputs (Section IV(b)).
- **Public Third-Party TTS-as-a-Service Resale API (`public-tts-resale-api` — HARD BLOCKED for Drama 3):**
  - **NEVER** register `fishaudio/drama-3` or `fishaudio/drama-3-int4` in public LiteLLM third-party TTS resale billing.
  - If offering a standalone third-party public TTS-as-a-Service endpoint, route ONLY to the optional Apache-2.0 fallbacks (`alex-tts-qwen3` / `alex-tts-spero1`).

---

## 2. Step-by-Step GPU Bring-Up

### Track A (PRIMARY — `live_verified` on `1× RTX 5090 32GB`) — FishAudio Drama 3 First-Party Assistant TTS (`sglang-omni`)

- **Docker Base Image:** Uses **`hongccc/sglang-omni:dev`** (`torch 2.14.1+cu130`, CUDA 13.0, prebuilt UCX + flash-attn-4 + FlashInfer + sglang), installing `sglang-omni[fishaudio]` directly into `/opt/sglang/bin/python3`. Persist `/root/.triton` and `/root/.cache` volumes so warm boots take **`44 s`** instead of `~5.5 min` (`sm_120f` JIT).
- **Verified `1× RTX 5090 32GB` (`sm_120`) Flags (`fishaudio/drama-3-int4`):**
  - Peak VRAM **`29,913 / 32,607 MiB`** (`2.69 GiB` free), **`50,606` BF16 KV tokens**, **`16` Mamba slots** (`--preprocessing.total_reserve_bytes 2GiB --preprocessing.factory.reference_encode_graph_max_seconds 0 --tts_engine.gpu_memory_fraction 0.75 --tts_engine.factory.max_running_requests 16 --tts_engine.factory.max_new_tokens 1024 --vocoder.gpu_memory_fraction 0.15 --vocoder.factory.stream_slot_count 32 --vocoder.factory.non_streaming_cuda_graph_max_frames 0`).
  - Live-verified receipts (`44,100 Hz` PCM): **`40.7 ms`** p50 plain / **`52.1 ms`** p50 cloned PT-BR+EN (`c=1`), **`71.0 ms`** p50 (`c=8`, `30.77×` RT), **`228.8 ms`** p50 (`c=16`, **`50.37×` RT**, **`1.855 Wh / 1,000 audio-s`**, **`$0.0151/hr` speech** @ `$0.7611/h` BR 5090), **`0.13 ms` p50 / `0.19 ms` p95** barge-in cancel.
  - Combined `2× RTX 5090` Brazil voice box (`GPU 0` Strata Qwen4 `~94 ms` TTFT + `GPU 1` Drama 3 cloned `~52 ms` TTFA + `~13 ms` regional edge gateway ↔ Brazil node RTT) = **`~160 ms` total LLM + TTS budget** (`>300 ms` headroom under `<480 ms` mouth-to-ear target!).
- On **`RTX PRO 6000 96GB`** or **`H200`**: set `FISH_MODEL_PATH=fishaudio/drama-3` (`41.5 GB`, FP8 MoE + BF16 dense; still `projected_unmeasured` until benchmarked).
- Native output is **`44,100 Hz`** PCM s16le; set `FISH_OUTPUT_SAMPLE_RATE=24000` (Pipecat WebRTC) or `16000` (telephony/SIP) or pass `"sample_rate"` per request. Register consented voices (`audio_path` + `reference_text` or `vq_codes`) in `FISH_VOICES_FILE` (`POST /v1/audio/speech` forwards `references` cleanly to SGLang-Omni v0.2.0).

```bash
cd models/tts/fishaudio-drama3
cp .env.example .env
# Verify .env has:
#   ALEX_FISH_LICENSE_SCOPE=product-assistant-voice
#   ALEX_FISH_ANNUAL_REV_UNDER_500K=1
#   ALEX_PUBLIC_TTS_RESALE=0
#   FISH_MODEL_PATH=fishaudio/drama-3-int4
docker compose up -d --build

# Verify readiness & FACL v1.0 compliance headers:
curl -i -sS http://127.0.0.1:8102/health | grep -iE 'X-Alex-License-Scope|X-Alex-Hosted-Service-Allowed|X-Alex-Product-Assistant-Allowed|X-Alex-Attribution'
curl -fsS http://127.0.0.1:8102/v1/models/alex-tts-drama3
```

### Track B (Optional Fallback — Public TTS Resale Only) — `Qwen3-TTS` & `spero-1` (Apache-2.0)

```bash
cd models/tts/qwen3-tts
cp .env.qwen3-tts-1.7b-pt-en.example .env
# Set consented voices.json OR QWEN3_TTS_DEFAULT_REF_AUDIO + QWEN3_TTS_DEFAULT_REF_TEXT
docker compose up -d --build qwen3-tts
# Optional EN fallback:
docker compose --env-file .env.spero-1-en.example --profile spero up -d --build spero-1
```

---

## 3. Capture Verifiable GPU Receipts (`tts_bench.py`)

Run [`tts_bench.py`](tts_bench.py) against live Drama 3 while sampling GPU power (`nvidia-smi --query-gpu=power.draw,memory.used --format=csv,noheader,nounits -l 1`):

```bash
# Primary Drama 3 bilingual PT-BR + EN receipt on RTX 5090 32GB (drama-3-int4) or PRO 6000 96GB (drama-3)
python3 models/tts/tts_bench.py \
  --base-url http://127.0.0.1:8102 \
  --model alex-tts-drama3 \
  --voice speaker:0 \
  --language all \
  --response-format pcm \
  --concurrency 1,2,4 \
  --barge-in-runs 5 \
  --gpu-label "RTX-5090-32GB" \
  --out /tmp/receipt-fish-drama3-int4.json
```

---

## 4. Production Promotion Gate (`projected_unmeasured` -> `live_verified`)

1. **Cekura `tts-bench` Streaming Gate** ([`tts-adoption-spec.json`](tts-adoption-spec.json)):
   - `ttfa_p50_ms <= 120 ms` (target `~89–110 ms` with pre-encoded `vq_codes`) and `ttfa_p95_ms <= 180 ms`
   - `rtf_p95 <= 0.40` at target operating concurrency (`c=4` on 5090 32GB; `c=16–32` on PRO 6000 96GB)
   - `chunk_jitter_p95_ms <= 60 ms`, `barge_in_cancel_p95_ms <= 50 ms`
2. **Bilingual PT-BR + EN Quality Spot-Check:**
   - Verify PT-BR currency (`R$ 10,50`), acronyms (`CPF`, `CNPJ`, `PIX`, `LGPD`), natural intonation, and `44.1 kHz` -> `24 kHz` Pipecat streaming clarity.
3. **Energy & VRAM Receipt:**
   - Record measured peak VRAM GB, GPU Watts (`nvidia-smi`), audio-seconds per GPU-hour, and Wh per 1,000 audio-seconds before promoting `models/tts/tts-adoption-spec.json` from `projected_unmeasured`.
4. **Pipecat End-to-End Check:**
   - Smoke-test [`models/qwen4/client-profiles/pipecat/pipecat_qwen4_voice.py`](../qwen4/client-profiles/pipecat/pipecat_qwen4_voice.py) with `create_alex_tts_service(model="alex-tts-drama3", base_url="http://127.0.0.1:8102/v1", sample_rate=24000)` paired with `alex-voice` (`Qwen/Qwen4-35B-A3B`, `enable_thinking=false`) and verify `< 480 ms` regional mouth-to-ear latency.
