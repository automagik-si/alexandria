# syntax=docker/dockerfile:1.7
# PRIMARY SELF-HOSTED FIRST-PARTY ASSISTANT TTS — FishAudio Drama 3 (`fishaudio/drama-3` & `drama-3-int4`)
# LICENSE NOTICE (FACL v1.0, 2026-10-13):
#   - Section III(c)(1): First-party assistant spoken replies delivered inside our own products/services are
#     explicitly NOT a Hosted Service (free < USD 500,000 aggregate annual gross revenue + "Built with Fish Audio").
#   - Section III(c): Standalone third-party public TTS-as-a-Service resale APIs remain HARD BLOCKED.
#
# Verified 1x RTX 5090 32GB (Blackwell sm_120) base image:
#   hongccc/sglang-omni:dev ships torch 2.14.1+cu130, CUDA 13.0, prebuilt UCX, flash-attn-4, FlashInfer & sglang.
#   Install sglang-omni[fishaudio] directly into /opt/sglang/bin/python3 to avoid torch pin mismatches.
#   Persist /root/.triton and /root/.cache as Docker volumes (44s warm boot vs ~5.5m first sm_120f JIT).
FROM hongccc/sglang-omni:dev AS sglang-omni-engine

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    PATH="/opt/sglang/bin:/usr/local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      git \
      curl \
      ffmpeg \
      libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/sgl-project/sglang-omni.git /opt/sglang-omni \
    && cd /opt/sglang-omni \
    && uv pip install --python /opt/sglang/bin/python3 --prerelease=allow -e ".[fishaudio]"

EXPOSE 8000

ENTRYPOINT ["/opt/sglang/bin/sgl-omni", "serve"]

# Lightweight 3-state fail-closed OpenAI /v1/audio/speech adapter stage
FROM python:3.12-slim AS openai-guard-gateway

# Defaults to product-assistant-voice scope, but leaves ALEX_FISH_ANNUAL_REV_UNDER_500K=0 so bare
# container launches STILL fail closed until the operator explicitly attests <$500K/yr rev or supplies
# ALEX_FISH_COMMERCIAL_LICENSE_ID (or switches to internal-demo-non-commercial).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ALEX_FISH_LICENSE_SCOPE=product-assistant-voice \
    ALEX_FISH_ANNUAL_REV_UNDER_500K=0 \
    ALEX_INTERNAL_DEMO_ONLY=0 \
    ALEX_PUBLIC_TTS_RESALE=0 \
    ALEX_PUBLIC_BILLING=0 \
    ALEX_PUBLIC_API_ENABLED=0

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl \
      ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY serve_openai_fish.py /app/serve_openai_fish.py

EXPOSE 8102

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=5 \
  CMD curl -fsS "http://127.0.0.1:8102/health" || exit 1

ENTRYPOINT ["python3", "/app/serve_openai_fish.py"]
