# Cognition & "Understanding the Past"

Alexandria treats intelligence not as one giant monolithic model doing everything expensively, but as a **composed roster of small, permissive, open-weight specialists** coordinated around one cache-warm conversational core (`model: "alex"`).

## 1. Auto-Routed `model: "alex"` & Thesis 1 Cache-Aware Session Hysteresis

**Thesis 1:** Naive per-turn model switching in a multi-turn session destroys `93–96%` Radix/KV prefix cache hits across workers, multiplying prefill compute, watt-hours (`Wh`), and time-to-first-token (TTFT).

**Solution ([`decide/hysteresis.py`](decide/hysteresis.py)):**
- On **Turn 1 (cold prefix)**, `alex-decide` (`hindsight-ai/hs-decide-1-flash`, Apache-2.0, 0.8B, single forward pass `< 15 ms`, zero generated tokens) selects the best `alex-*` model and pins the session.
- On **Turn N (`context_tokens > 4096`)**, the router stays **sticky** on the warm KV prefix unless the expected quality or cost gain clearly exceeds `prefill_recompute_cost + energy_penalty_usd`.
- **Zero-invalidation sidecar micro-calls** run *outside* the main LLM KV cache whenever needed, so the conversation gains temporal precision, document triage, memory safety, and reranking without flushing a single cached KV block.

Run the reference hysteresis tests, quantitative Thesis 1 simulation, or local `model: "alex"` router proxy:
```bash
# Unit tests (including end-to-end HTTP proxy pinning & vision upgrade)
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s cognition/decide -v

# Reproduce Thesis 1 energy & cost savings table (91.6% prefill / 61.5% Wh / 84.8% USD saved on 50-turn sessions)
PYTHONDONTWRITEBYTECODE=1 python3 cognition/decide/bench_thesis1.py --format markdown

# Run the live OpenAI-compatible `model: "alex"` Thesis 1 router proxy locally
python3 cognition/decide/router_proxy.py --port 4190 --upstream https://llm.automagik.si/v1
```
See [`decide/thesis1-report.md`](decide/thesis1-report.md) for the full measured simulation breakdown.

## 1b. Executable Sidecars, OCR Triage & Voice Pipeline
- **[`past/`](past/README.md):** Deterministic bilingual (`EN` + `PT-BR`) `< 1 ms` temporal anchor resolver ([`past/alex_date.py`](past/alex_date.py)) and memory admission / LGPD / tombstone contradiction guard ([`past/memory_guard.py`](past/memory_guard.py)).
- **[`voice/`](voice/README.md):** Sub-500ms bilingual voice pipeline contract ([`voice/voice-pipeline-spec.json`](voice/voice-pipeline-spec.json)), abbreviation-safe streaming TTS sentence chunker, and end-to-end turn latency budget ([`voice/voice_budget.py`](voice/voice_budget.py)).
- **[`ocr/`](ocr/README.md):** Energy-saving PDF OCR page triage (`alex-ocr-triage`, saving `~77%` OCR GPU energy on mixed PDFs) and Brazilian NF-e / FEBRABAN boleto checksum validators ([`ocr/ocr_triage.py`](ocr/ocr_triage.py)).

## 2. The "Understanding the Past" Micro-Model Lane

All models below were live-audited between `2026-11-20` and `2026-12-05` with verified permissive open-source licenses (full metadata in [`../alex-catalog.json`](../alex-catalog.json)):

| Role | Open-Weight Model | License | Params / Latency | Cognitive Purpose |
|---|---|---|---|---|
| `alex-decide` | `hindsight-ai/hs-decide-1-flash` (`v1127`) | Apache-2.0 | 0.8B · `< 15 ms` (0 output tok) | Fast multilingual (PT+EN+vision) routing & escalation decision |
| `alex-decide-pro` | `Cloudflare/clef-flash` | Apache-2.0 | 9B multimodal | Heavy rubric judge & hard multi-criteria decisions (challengers: `Cloudflare/clef`, `shenjunhao/lightdecision-1-4b`, `fabriciocarraro/Martelo-1` PT-BR, `reflection/Iris-Cyber-Probe`) |
| `alex-date` | `hindsight-ai/hs-date-1` | MIT | 4.8M (9.7 MB) · `~1 ms` CPU | Resolves relative dates across 16 languages incl. PT (*"semana passada"*, *"ontem"*) before memory search |
| `alex-memory-guard` | `yuu1ch13/momonga-memory-guard-small` | Apache-2.0 | Small classifier | Guards episodic memory writes against prompt-injection and memory poisoning |
| `alex-ocr-triage` | `davanstrien/ocr-decision-0.8b` | Apache-2.0 | 0.8B · `20–27 ms/page` | Decides which PDF pages need full GPU VLM OCR vs fast native text extraction (saves up to 80% OCR energy) |
| `alex-turn` | `pipecat-ai/smart-turn-v3` | BSD-2-Clause | 8M · `12 ms` CPU | Acoustic end-of-turn detection for natural human voice cadence (challenger: `Beagledata/Turn-Detection-S1`) |
| `alex-rerank` | `hindsight-ai/hs-rerank-1` | MIT | 15M active | Ultra-fast retrieval reranker (32K long-doc arm: `Qwen/Qwen3-Reranker-0.6B`, Apache-2.0) |

## 3. Small Multimodal Specialists

| Role | Open-Weight Model | License | Purpose |
|---|---|---|---|
| `alex-ocr` | `ibm-granite/granite-docling-v2-2b` | Apache-2.0 | Structured document/table/chart OCR (`95.8%` 1-NED over 20,502 pages, `~10 pages/s` MTP) |
| `alex-stt` | `ai-sage/GigaAM-Multilingual-v2` | MIT | Streaming speech-to-text (`4.32%` PT WER, `160/320/640 ms` chunks) |
| `alex-embed-v1` | `Qwen/Qwen3-Embedding-0.6B` | Apache-2.0 | Immutable text embedding (`32K`, `1024d` MRL, laptop-CPU reproducible) |
| `alex-embed-omni-v1` | `google/embeddinggemma-2` | Apache-2.0 | Immutable multimodal embedding (text+code+image+audio+video, `768d` MRL, `8K`, `78.68` MTEB Code) |
| `alex-guard` | `Qwen/Qwen3Guard-Gen-0.6B` | Apache-2.0 | Fast multilingual safety guardrail (streaming companion: `Qwen/Qwen3Guard-Stream-0.6B`) |
| `alex-tts-pt` / `alex-tts-en` *(internal demo only)* | `fishaudio/drama-3` | `fish-audio-research-license` (NC) | Internal voice demo ONLY — hard-blocked from public billing; Apache-2.0 public path = `Qwen/Qwen3-TTS-12Hz-1.7B-Base` + `cloud0day3/spero-1` + consented Alex actor voice |
