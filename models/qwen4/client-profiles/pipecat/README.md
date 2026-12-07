# Pipecat Voice AI Profile for `qwen4-voice` (Sub-100ms LLM Latency Architecture)

Designed for real-time natural-language voice assistants powered by **[Pipecat](https://github.com/pipecat-ai/pipecat)** where the voice model **only speaks naturally, delegates heavy work to background agents, and maintains a compact rolling memory** (`<= 8K` context) — eliminating every millisecond of unnecessary latency.

---

## 1. End-to-End Voice Latency Budget (`Mouth-to-Ear`)

| Pipeline Stage | Target Latency | How `qwen4-voice` Achieves It |
|---|---:|---|
| VAD End-of-Turn + Streaming STT | `120–180 ms` | Silero VAD / Smart Turn + Deepgram / Whisper streaming |
| Network RTT (Pipecat → Worker) | `15–45 ms` | **Low-RTT region pinning** (`US / BR / CA / EU` only — excludes high-RTT hosts!) + HTTP/2 keep-alive |
| **LLM Warm-Prefix TTFT** | **`15–35 ms`** | **Hard `enable_thinking=false`** (zero `<think>` delay!) + **Pure FP16/BF16 KV** + `95%+` VRAM Radix/Prefix Cache hit (only `20–60` new STT tokens prefilled at `6,894–10,647 tok/s`!) |
| **First Spoken Clause (`16` tokens)** | **`30–85 ms`** | `1× RTX 5090` Strata (`391–568 tok/s` = `35 ms`) or SGLang (`189 tok/s` = `85 ms`), strictly isolated from coding workloads (zero `64K` prefill stalls!) |
| Streaming TTS First Audio Frame | `60–100 ms` | Cartesia / ElevenLabs Flash / Kokoro fed sentence-by-sentence |
| **Total LLM → First Spoken Clause** | **`~50–120 ms`** | **Human-conversational responsiveness (`< 450 ms` total mouth-to-ear!)** |

---

## 2. Three-Layer Compact Voice Memory (`~1.6K–2.6K` Active Tokens, `95%+` Cache Hit!)

Never feed raw multi-hour transcripts or tool dumps into a Voice LLM. Keep `qwen4-voice` locked under **`8,192` tokens** using three strict prompt layers:

```text
┌──────────────────────────────────────────────────────────────────────┐
│ Layer 1 — Pinned Static System Prefix (~600 tokens)                  │
│   • Spoken persona + natural voice rules (short sentences, no MD)    │
│   • Compact delegation tool schemas (delegate_task, recall_memory)   │
│   • NEVER mutated mid-call -> 100% VRAM Radix/Prefix Cache HIT!      │
├──────────────────────────────────────────────────────────────────────┤
│ Layer 2 — Async Rolling Memory Block (~400-800 tokens)               │
│   • User profile, preferences, active delegated job statuses         │
│   • Compressed OUT-OF-BAND every ~6 turns by `qwen4-eco` ($0.04/1M)  │
│   • Voice model NEVER stalls summarizing!                            │
├──────────────────────────────────────────────────────────────────────┤
│ Layer 3 — Hot Conversational Tail (last 6-10 turns, ~600-1,200 tok)  │
│   • Immediate spoken back-and-forth only                             │
│   • New user utterance = ~20-60 fresh tokens -> ~7-15 ms prefill!    │
└──────────────────────────────────────────────────────────────────────┘
```

### Delegation Pattern (Zero Awkward Silence!)
When the user asks for anything heavy (coding, deep research, multi-step ops):
1. `qwen4-voice` immediately speaks a natural 1-sentence bridge (*"Perfeito, já passei isso pro time rodar em paralelo — te aviso assim que fechar."*) **AND** emits `delegate_task(goal=..., tier="qwen4-swarm"|"qwen4-eco")` in the same turn.
2. A background agent executes on `qwen4-fast` / `qwen4-swarm` / `qwen4-eco` and injects a 2-line result into Layer 2 (`Async Rolling Memory`) + triggers a proactive voice update when ready.

---

## 3. Server-Side LiteLLM / Gateway Enforcement for `qwen4-voice`

Enforce these defaults directly in LiteLLM / Arca proxy for model alias `qwen4-voice` so even default Pipecat clients get world-record TTFT automatically:
- `extra_body.chat_template_kwargs.enable_thinking = false` *(CRITICAL — guarantees zero `<think>` delay!)*
- `max_tokens` default cap: `256` (hard cap `384`)
- `max_input_tokens` hard guard: `8192`
- Dedicated isolated router pool (`sgl-router :4103` — **never mixed** with `qwen4-eco` or `qwen4-swarm` long prefills!)
- Scale-up SLA: **`ttft_p95 > 250 ms`** OR **`queue_depth >= 2`** OR **`per_stream_tps < 80`** sustained `30 s`

## 4. Reference Pipecat Configuration
See [`pipecat_qwen4_voice.py`](pipecat_qwen4_voice.py) in this directory for:
- `create_qwen4_voice_llm(...)` — drop-in Pipecat `OpenAILLMService` with HTTP/2 keep-alive, `enable_thinking: False`, and delegation tools.
- `create_alex_tts_service(...)` / `build_alex_tts_config(...)` — pluggable OpenAI-compatible `/v1/audio/speech` TTS wiring for [`models/tts/`](../../../tts/README.md) (primary first-party assistant TTS `alex-tts-drama3` on `fishaudio/drama-3-int4` under FACL v1.0 Section III(c)(1) `product-assistant-voice`, 44.1 kHz native / 24 kHz Pipecat resample; plus optional Apache-2.0 public resale fallbacks `alex-tts-qwen3` / `alex-tts-spero1` and internal demo `alex-tts-fish-demo`).
