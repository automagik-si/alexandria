# Sovereign Headroom prompt-compression sidecar for LiteLLM Proxy (>= v1.92.0)
# License: headroom-ai is Apache-2.0. Zero external telemetry; loopback bind by default.
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && pip install --no-cache-dir "headroom-ai[proxy]==0.27.0" \
 && apt-get purge -y build-essential \
 && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

ENV HEADROOM_TELEMETRY=off
ENV HEADROOM_COMPRESS_USER_MESSAGES=0

EXPOSE 8787
CMD ["headroom", "proxy", "--host", "127.0.0.1", "--port", "8787"]
