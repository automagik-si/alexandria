# syntax=docker/dockerfile:1.7
# INTERNAL-DEMO-ONLY Serving Image for FishAudio Drama 3 (fishaudio/drama-3 & drama-3-int4)
# LICENSE NOTICE: Fish Audio Community License Agreement v1.0 (Section III(c)) forbids Hosted Services.
# NEVER deploy this image behind public billing or third-party hosted APIs.
# Uses CUDA 12.8 -devel (Blackwell SM120 / Ada SM89 / Ampere SM80 + nvcc/headers for SGLang-Omni kernels)
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS sglang-omni-engine

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
      git \
      curl \
      ffmpeg \
      libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv \
    && git clone --depth 1 https://github.com/sgl-project/sglang-omni.git /opt/sglang-omni \
    && cd /opt/sglang-omni \
    && uv pip install --system --prerelease=allow -e ".[fishaudio]"

EXPOSE 8000

ENTRYPOINT ["sgl-omni", "serve"]

# Lightweight fail-closed OpenAI /v1/audio/speech adapter stage
FROM python:3.12-slim AS openai-guard-gateway

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ALEX_INTERNAL_DEMO_ONLY=0 \
    ALEX_PUBLIC_BILLING=0

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY serve_openai_fish.py /app/serve_openai_fish.py

EXPOSE 8102

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=5 \
  CMD curl -fsS "http://127.0.0.1:8102/health" || exit 1

ENTRYPOINT ["python3", "/app/serve_openai_fish.py"]
