# `alex-stt` — Self-Hosted OpenAI-Compatible Multilingual & PT-BR STT (`ai-sage/GigaAM-Multilingual-v2`)

Production serving recipe for `alex-stt` behind `https://llm.automagik.si/v1/audio/transcriptions` (Omni #1865).

## Model & Pin
- **Model:** [`ai-sage/GigaAM-Multilingual-v2`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) (`MIT` license, 776M dual-head formatted RNN-T, BF16)
- **Pinned Revision:** `c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36` (LFS OID `1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869`)
- **Benchmark Receipt:** [../stt-ptbr-multistt/BENCHMARKS.md](../stt-ptbr-multistt/BENCHMARKS.md) (`0.60%` PT-BR 8 kHz G.711 telephony ITN-WER, `154 ms` p50)

## Production Deployment Profile (`1x RTX 5090 32GB`, GPU 0, Port `8103`)
- **Host / GPU:** `1× RTX 5090 32 GB` (`CUDA_VISIBLE_DEVICES=0`, co-resident with `alex-voice :8000` in an isolated `/opt/alex-stt-venv` — Python 3.12, `torch/torchaudio 2.11.0+cu130`, `transformers 4.57.6`, FastAPI/Uvicorn).
- **Measured VRAM Delta:** `+2,152 MiB` idle load -> `+2,242 MiB` peak under `2×` concurrent 25 s probes (`6.88%` of GPU 0 / `3.44%` of 2x RTX 5090 host).
- **Safety Guards:** `flock` supervisor (`supervise.py`), NVML 100 ms VRAM ceiling guard, 5 s `alex-voice` watchdog, `ffmpeg` 16 kHz mono WAV normalization (WhatsApp `.ogg`/`.opus` safe; avoids CUDA 13 `libcublas.so.12` and `av>=19` issues), automatic longform chunking (`>25 s`), `401`/`400`/`413 (>25 MiB)` guards, zero transcript logging.

## Live Verification Receipt (`2026-12-09`)
- **Direct `:8103`:** `0%` WER on PT-BR WAV (`244 ms` p50) and WhatsApp 32 kbps Ogg/Opus (`220 ms` p50 / `224 ms` p95); 35 s longform Ogg/Opus 2-chunk in `474 ms` (`0%` WER).
- **Public Gateway (`https://llm.automagik.si/v1/audio/transcriptions`):** WhatsApp Ogg/Opus `verbose_json` `HTTP 200` in `266 ms`; 35 s longform Ogg/Opus `HTTP 200` in `416 ms` (`input_cost_per_second=0.000015`).

## Files
- [server.py](server.py) — OpenAI-compatible FastAPI `/v1/audio/transcriptions`, `/v1/models`, `/health`
- [supervise.py](supervise.py) — `flock` process supervisor + NVML VRAM & sibling watchdog
- [run.sh](run.sh) — Offline-pinned launcher (`HF_HUB_OFFLINE=1`)
