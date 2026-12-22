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

## Run it on a CPU
`server.py` runs without a GPU when these are set:

| Variable | Default | CPU example |
|---|---|---|
| `ALEX_STT_DEVICE` | `cuda:0` | `cpu` |
| `ALEX_STT_THREADS` | `6` | `6` |
| `ALEX_STT_CPU_BF16` | `0` | `1`, only on CPUs with AVX512-BF16 |
| `ALEX_STT_ROOT` | `/opt/alex-stt` | folder with the model snapshot |
| `ALEX_STT_KEY_FILE` | `<root>/api.key` | file with the bearer key |

Start it with `uvicorn server:app --host 127.0.0.1 --port 8103`. `run.sh` and `supervise.py` are for the GPU profile.

Measured 2026-12-22 on a 12-core laptop-class AMD CPU, 6 threads, BF16, about 3.9 GB of RAM, 24 FLEURS pt-BR clips with `language=pt`:

| Audio | WER |
|---|---|
| WAV | 5.43% |
| Opus | 4.63% |
| G.711 mu-law WAV | 6.07% |

A clip took about 1.0 s (p50; 1.4 s at most), about 13x faster than real time. A 42 s file took 3.3 s. The GPU profile is faster (about 0.22-0.24 s for one 4.6 s clip); accuracy was not compared on the same clips.

## Files
- [server.py](server.py) — OpenAI-compatible FastAPI `/v1/audio/transcriptions`, `/v1/models`, `/health`
- [supervise.py](supervise.py) — `flock` process supervisor + NVML VRAM & sibling watchdog
- [run.sh](run.sh) — Offline-pinned launcher (`HF_HUB_OFFLINE=1`)
