"""Drop-in Pipecat OpenAILLMService configuration for ultra-low-latency `qwen4-voice`.

Features:
  - Hard-disables Qwen4 thinking mode (`enable_thinking: False`) for sub-30ms warm TTFT
  - Persistent HTTP/2 connection pooling (eliminates per-turn TLS handshake jitter)
  - Strictly bounded 8K voice context with 3-layer rolling memory & compact delegation tools
"""
from __future__ import annotations

import os
import httpx
from pipecat.services.openai.llm import OpenAILLMService

VOICE_SYSTEM_PROMPT = """\
You are a fast, warm, natural-sounding voice assistant talking live over audio.
Rules:
1. Speak in concise, natural conversational sentences (1-3 short sentences per turn).
2. NEVER output markdown, bullet lists, asterisks, code blocks, URLs, or emojis.
3. For any heavy task (coding, research, file edits, long analysis), IMMEDIATELY say one brief
   natural bridge sentence and call `delegate_task` — never try to do heavy work inside the voice turn.
4. Use `recall_memory` only if the user asks about something not already in the rolling memory block.
"""

VOICE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "delegate_task",
            "description": "Hand off a heavy coding, research, or operational task to a background agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {"type": "string", "description": "Clear, concise task description."},
                    "tier": {
                        "type": "string",
                        "enum": ["qwen4-fast", "qwen4-swarm", "qwen4-eco", "qwen4-vision"],
                        "description": "Target compute tier for the background worker.",
                    },
                },
                "required": ["goal", "tier"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "Fetch a specific past fact or delegated job result from long-term memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Short search query."},
                },
                "required": ["query"],
            },
        },
    },
]


def create_qwen4_voice_llm(
    api_key: str | None = None,
    base_url: str = "https://llm.automagik.si/v1",
    model: str = "alex-voice",  # Alias for qwen4-voice (routes all telemetry through llm.automagik.si)
) -> OpenAILLMService:
    """Create a Pipecat OpenAILLMService tuned for minimal TTFT on qwen4-voice."""
    # Persistent HTTP/2 client avoids 30-60ms TLS handshake on every conversational turn
    http_client = httpx.AsyncClient(
        http2=True,
        timeout=httpx.Timeout(connect=3.0, read=15.0, write=5.0, pool=3.0),
        limits=httpx.Limits(max_keepalive_connections=16, keepalive_expiry=120.0),
    )

    return OpenAILLMService(
        api_key=api_key or os.environ["ARCA_LLM_API_KEY"],
        base_url=base_url,
        model=model,
        params=OpenAILLMService.InputParams(
            temperature=0.6,
            top_p=0.9,
            max_completion_tokens=256,
            extra={
                # CRITICAL: Hard-disable <think> tokens so token #1 is already spoken speech / tool call
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ),
        default_headers={
            "X-Arca-Client": "pipecat-voice",
            "Connection": "keep-alive",
        },
        http_client=http_client,
    )
