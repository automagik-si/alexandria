# Sovereign Headroom Prompt-Compression Sidecar (`LiteLLM Cost Optimization`)

Self-hosted **`headroom-ai`** (`Apache-2.0`, official multi-arch OCI image `ghcr.io/chopratejas/headroom:0.27.0` or local [`Dockerfile`](Dockerfile), `HEADROOM_TELEMETRY=off`) sidecar for LiteLLM Proxy (`>= v1.92.0`) that compresses oversized `role: "tool"` payloads (file reads, `grep` dumps, DB/RAG outputs) during LiteLLM's `pre_call` hook and reports per-request `tokens_before` / `tokens_after` straight into LiteLLM's **Cost Optimization → Compression savings** panel (`https://llm.automagik.si/ui/cost-optimization/`).

Verified on `2026-12-06` (`ghcr.io/chopratejas/headroom:0.27.0`, `rust_core=loaded`, `Telemetry=DISABLED`, `HEADROOM_COMPRESS_USER_MESSAGES=0`): `6s` cold boot, `597 MiB` RSS, `POST /v1/compress` saved `959 / 8,698` tokens while keeping `system` and `user` messages **byte-identical**.

## Circuit Safety & Radix Cache Rules

1. **Always keep `default_on: false` (opt-in per virtual key or per request):**
   - Never attach `headroom-compression` to `alex-bench-*` benchmark keys so official benchmark scores stay 100% uncompressed and comparable against creator model cards.
2. **Keep `HEADROOM_COMPRESS_USER_MESSAGES=0` initially to protect `99.4%` GPU Radix Prefix Cache:**
   - Compressing bulky `tool` results saves significant input tokens on agentic coding turns, while leaving `system`/`user` prefix history untouched avoids breaking SGLang/Strata byte-exact prefix cache hits.
   - Always A/B measure **net energy (`Wh/1M`) and TTFT** (comparing `Compression savings` in LiteLLM UI against SGLang `prefix_cache_hit_rate`) before enabling wider rollout.
3. **Zero external egress:** Bind the sidecar to loopback/internal VPC (`127.0.0.1:8787`) with `HEADROOM_TELEMETRY=off`.

## Generate Canonical LiteLLM Config with Headroom

```bash
python3 tools/alex-roster/generate_litellm_pricing.py \
  --format litellm \
  --headroom-api-base http://127.0.0.1:8787
```

Emits the opt-in guardrail stanza:

```yaml
guardrails:
  - guardrail_name: headroom-compression
    litellm_params:
      guardrail: headroom
      mode: pre_call
      api_base: http://127.0.0.1:8787
      default_on: false
      unreachable_fallback: fail_open
```

LiteLLM `>= v1.112` also supports DB-backed `POST /guardrails` registration with zero proxy restart (always keep `unreachable_fallback: fail_open` so a sidecar restart never breaks live inference).

## Opt-In Verification (Per Key or Per Request)

```bash
# 1. Create a dedicated opt-in test key (keeps production & alex-bench-* keys untouched)
curl -X POST https://llm.automagik.si/key/generate \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"key_alias":"alex-headroom-eval","guardrails":["headroom-compression"]}'

# 2. Or opt in for a single request (verify x-litellm-applied-guardrails: headroom-compression)
curl -i https://llm.automagik.si/v1/chat/completions \
  -H "Authorization: Bearer $ALEX_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"alex","guardrails":["headroom-compression"],"messages":[{"role":"user","content":"Summarize this tool output..."}]}'
```
