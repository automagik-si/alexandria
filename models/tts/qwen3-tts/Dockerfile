# syntax=docker/dockerfile:1.7
# Apache-2.0 Public Commercial TTS Serving Image
# Supports both Qwen/Qwen3-TTS-12Hz-1.7B-Base (PT-BR + EN) and cloud0day3/spero-1 (EN)
# Uses CUDA 12.8 -devel (Blackwell SM120 / Ada SM89 / Ampere SM80 + nvcc for optional flash-attn)
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel

ARG INSTALL_SPERO=0
ARG INSTALL_FLASH_ATTN=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    TTS_HOST=0.0.0.0 \
    TTS_PORT=8100

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg \
      git \
      libsndfile1 \
      curl \
      ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Core Apache-2.0 serving dependencies
RUN pip install --no-cache-dir \
      "fastapi>=0.115.0" \
      "uvicorn[standard]>=0.32.0" \
      "qwen-tts" \
      "soundfile" \
      "numpy" \
      "huggingface-hub>=0.28.0"

# Optional FlashAttention-2 build for lower VRAM & faster prefill on SM80/SM89/SM90/SM120
RUN if [ "$INSTALL_FLASH_ATTN" = "1" ]; then \
      MAX_JOBS=4 pip install --no-cache-dir flash-attn --no-build-isolation; \
    fi

# Optional cloud0day3/spero-1 (Apache-2.0) inference package
RUN if [ "$INSTALL_SPERO" = "1" ]; then \
      git clone --depth 1 https://huggingface.co/cloud0day3/spero-1 /opt/spero-1 \
      && pip install --no-cache-dir -e /opt/spero-1/spero_tts; \
    fi

COPY serve_openai_tts.py /app/serve_openai_tts.py

EXPOSE 8100

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD curl -fsS "http://127.0.0.1:${TTS_PORT}/health" || exit 1

ENTRYPOINT ["python3", "/app/serve_openai_tts.py"]
