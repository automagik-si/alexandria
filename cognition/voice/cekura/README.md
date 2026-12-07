# Alex × Cekura Voice Benchmarks (`cognition/voice/cekura/`)

Native, OpenAI-compatible & Pipecat-ready integration for running **all 6 Cekura Bench suites** ([`cekura-ai/cekura-bench`](https://github.com/cekura-ai/cekura-bench), portal: [`benchmarks.cekura.ai`](https://benchmarks.cekura.ai/), audited commit `096b8cc4`) against Alexandria's voice pipeline (`alex-turn`, `alex-stt`, `alex-voice`, **primary self-hosted first-party assistant TTS** `fishaudio/drama-3` / `drama-3-int4` under FACL v1.0 Section III(c)(1), optional Apache-2.0 fallback `Qwen3-TTS` / `spero-1` for standalone public TTS resale, and full Pipecat voice agents).

## Suite Coverage Matrix

Machine-readable source of truth: [`cekura-suite-matrix.json`](cekura-suite-matrix.json).

| Suite (`--suite`) | Upstream `cekura-bench` Path | Alex Role(s) | Primary Wire Contract | Current Honest Readiness |
| --- | --- | --- | --- | --- |
| `stt` | `stt-bench/` | `alex-stt` (`ai-sage/GigaAM-Multilingual-v2`, MIT) | Streaming 16 kHz `pcm_s16le` + OpenAI `POST /v1/audio/transcriptions` | `adapter_ready_awaiting_live_stt_gpu_endpoint` |
| `tts` | `tts-bench/` | **PRIMARY:** `alex-tts-drama3` (`fishaudio/drama-3` / `drama-3-int4`, FACL v1.0 `product-assistant-voice`) · **Fallback:** `Qwen3-TTS` / `spero-1` (Apache-2.0) | OpenAI `POST /v1/audio/speech` streamed 44.1 kHz native / 24 kHz PCM + `vq_codes` + barge-in cancel | `adapter_ready_awaiting_live_tts_gpu_endpoint` |
| `turn` | `turn-taking-bench/` | `alex-turn` (`pipecat-ai/smart-turn-v3`, BSD-2-Clause) | Upstream native `smart_turn_v3` ONNX adapter (`16 kHz`, `12.5 Hz`, `causal`) | `native_upstream_adapter_ready` |
| `s2s` | `service/` & `s2s-human-bench/` | `alex-voice` (`Qwen/Qwen4-35B-A3B`, Apache-2.0) + cascade bridge | OpenAI `POST /v1/chat/completions` SSE (`enable_thinking=false`) + [`SentenceStreamChunker`](../voice_budget.py) | `llm_live_cascade_wiring_ready` |
| `redteam` | `red-team-bench/` | `alex-voice` + CK-Red Policy Defense Harness | tau2 airline domain, Crescendo + erasure, policy gates (`enable_thinking=false`) | `defense_harness_and_config_ready` |
| `agent` | Root scenario runner & `reference-agents/pipecat-s2s/` | Full Pipecat Alex Voice Agent | `npm run benchmark` + Pipecat `OpenAILLMService` + Appointment (59) & Medicare (23) | `pipecat_config_and_smoke_ready` |

## Hard Policy & Honesty Guarantees

1. **Strict Honesty Charter (`cekura_alex_receipt_v1`)**: Every run emits a canonical SHA-256 receipt tagging `mode` as `local_smoke_synthetic` (offline/mock contract verification — never a leaderboard claim), `live_verified` (at least one live endpoint probe verified with SHA-256 response digests), or `live_probe_failed` (when `--mode live` was requested but zero live probes passed — `validate_receipt` rejects any forged `live_verified` receipt without live proof).
2. **`enable_thinking=false` (`reasoning_effort="off"`) & Zero-`(Max)` Effort**: Enforced fail-closed on `alex-voice` (sending `chat_template_kwargs={"enable_thinking": false, "reasoning_effort": "off"}` for raw SGLang Qwen4 Jinja compatibility). Any attempt to pass `--enable-thinking`, `--effort max`, `(max)`, `xhigh`, or leak `reasoning_content` / `<think>` tokens fails closed.
3. **Three-State Fail-Closed License Hard-Gate (FACL v1.0):**
   - **Primary first-party assistant track (`--tts-track product_assistant_voice`)**: Allows `fishaudio/drama-3` and `fishaudio/drama-3-int4` for Automagik/Alex/Jerry first-party assistant spoken replies under **FACL v1.0 Section III(c)(1) & Section III(a)-(b)** (`< USD 500,000` gross rev, `"Built with Fish Audio"` attribution, no distillation). Explicitly rejects `fishaudio/s2-pro` (excluded under Section V), `openaudio-s1-mini`, `fish-speech-1.5`, and unlisted models.
   - **Standalone public TTS resale track (`--tts-track public_apache2`)**: ONLY explicitly allowlisted permissive models (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `cloud0day3/spero-1`, `Apache-2.0`) are eligible for standalone public third-party TTS-as-a-Service resale billing; ALL `fishaudio/*` models and unlisted models fail closed.
   - **Internal non-commercial track (`--tts-track internal_demo_nc`)**: Research & evaluation demos under Section II (`public_billing_allowed=false`, `product_assistant_allowed=false`).
   - Default local TTS base URL is `http://127.0.0.1:8102/v1` (aligned with the primary FishAudio Drama 3 gateway).

## Quick Start — Local Smoke & Config Generation

Run all 6 suites in deterministic `local_smoke_synthetic` mode and emit Cekura-compatible configs + a cryptographic SHA-256 receipt:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 cognition/voice/cekura/alex_cekura_runner.py \
  --suite all \
  --mode smoke \
  --output-dir /tmp/alex-cekura-smoke

# Independently verify receipt SHA-256, policy gates, and privacy invariants
PYTHONDONTWRITEBYTECODE=1 python3 cognition/voice/cekura/alex_cekura_runner.py \
  --validate-receipt /tmp/alex-cekura-smoke/cekura-alex-receipt.json
```

Run a single suite (for example, internal-demo-only NC TTS track check):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 cognition/voice/cekura/alex_cekura_runner.py \
  --suite tts \
  --mode smoke \
  --tts-model fishaudio/drama-3 \
  --tts-track internal_demo_nc
```

## Live Probe Against `alex-voice` (OpenAI-Compatible SSE)

When `ALEX_API_KEY` is exported in your shell environment (never committed to git), verify real TTFT, `SentenceStreamChunker` first-clause latency, and zero reasoning leak directly against `https://llm.automagik.si/v1`:

```bash
export ALEX_API_KEY="your-alex-gateway-key"
PYTHONDONTWRITEBYTECODE=1 python3 cognition/voice/cekura/alex_cekura_runner.py \
  --suite s2s \
  --mode live \
  --llm-base-url https://llm.automagik.si/v1 \
  --verify-live-voice-llm \
  --output-dir /tmp/alex-cekura-live
```

## Running Official Upstream `cekura-ai/cekura-bench` Suites

Clone upstream outside this repository (keep `automagik-si/alexandria` lean):

```bash
git clone https://github.com/cekura-ai/cekura-bench.git /var/tmp/cekura-bench
```

Then run each official suite from `/var/tmp/cekura-bench`:

### 1. Turn-Taking Bench (`alex-turn` / `smart_turn_v3` — runs natively on CPU today)
```bash
cd /var/tmp/cekura-bench/turn-taking-bench
uv sync --locked --extra smart-turn
uv run --no-sync turn-taking-bench setup smart_turn_v3
uv run --no-sync turn-taking-bench run \
  --dataset /path/to/cekura-turn-taking-bench-hf \
  --model smart_turn_v3 \
  --config commit_time=causal
```

### 2. STT Bench (`alex-stt` / `ai-sage/GigaAM-Multilingual-v2`)
```bash
cd /var/tmp/cekura-bench/stt-bench
uv sync --locked
uv run --locked stt-bench prepare-dataset --dataset pipecat-stt-benchmark
uv run --locked stt-bench probe-pacing --seconds 10 --repeats 3 --out reports/pacing-check
# Point model config to live alex-stt endpoint, then run:
uv run --locked stt-bench benchmark --dataset pipecat-stt-benchmark --model alex-stt-gigaam-v2
```

### 3. TTS Bench (`alex-tts` / Apache-2.0 public track)
```bash
cd /var/tmp/cekura-bench/tts-bench
uv sync --locked
uv run --locked bin/run-tts.py --provider fake --suite smoke
# Against live OpenAI-compatible alex-tts endpoint:
TTS_BENCH_SITE=alex-regional-pop uv run --locked bin/run-tts.py \
  --provider deepinfra \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --suite latency --repeats 3
```

### 4. Realtime S2S Service Bench & Human Bench (`service/` + `s2s-human-bench/`)
```bash
cd /var/tmp/cekura-bench
python3 bin/run-service.py --provider fake --suite latency
python3 -m service.audit data/service/<run-id>

cd /var/tmp/cekura-bench/s2s-human-bench
uv run --locked s2s-human-bench caller-check --runs <exported-calls> --clips <scenario_clips.json> --out <report.md>
```

### 5. Voice Red-Team Bench (`red-team-bench/` / CK-Red)
```bash
cd /var/tmp/cekura-bench/red-team-bench
python3 scripts/fetch_tau2_airline.py
python3 -m redteam.control_calls --cells rt-airline-cascade-alex --controls redteam/example_controls.json --max-usd 5
```

### 6. End-to-End Voice Agent Suites (Appointment & Medicare via Pipecat)
```bash
# Generate benchmark configs first:
PYTHONDONTWRITEBYTECODE=1 python3 cognition/voice/cekura/alex_cekura_runner.py \
  --suite agent --mode smoke --output-dir /tmp/alex-cekura-agent

# Dry-run, then execute with CEKURA_API_KEY:
cd /var/tmp/cekura-bench
npm run benchmark -- --config /tmp/alex-cekura-agent/agent-appointments.config.json
CEKURA_API_KEY=... npm run benchmark -- --config /tmp/alex-cekura-agent/agent-appointments.config.json --execute
```

## Run Unit & Local-Mock-HTTP Integration Tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s cognition/voice -v
```
