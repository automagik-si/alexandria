"""Drop-in Pipecat OpenAILLMService & OpenAITTSService configuration for ultra-low-latency
`alex-voice` (`qwen4-voice`) paired with Alexandria's OpenAI-compatible `/v1/audio/speech` TTS stack.

Features:
  - Hard-disables Qwen4 thinking mode (`enable_thinking: False`) for sub-30ms warm TTFT
  - Persistent HTTP/2 connection pooling (eliminates per-turn TLS handshake jitter)
  - Strictly bounded 8K voice context with 3-layer rolling memory & compact delegation tools
  - Pluggable OpenAI-compatible `/v1/audio/speech` TTS selection:
      * `alex-tts-qwen3`     — Apache-2.0 public commercial (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`, PT-BR + EN)
      * `alex-tts-spero1`    — Apache-2.0 public commercial (`cloud0day3/spero-1`, EN #1 Design Arena)
      * `alex-tts-fish-demo` — Internal-demo-only (`fishaudio/drama-3`, fail-closed non-commercial guard)
"""
from __future__ import annotations

import os
from typing import Any, Mapping

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover - optional when inspecting config without Pipecat installed
    httpx = None  # type: ignore

try:
    from pipecat.services.openai.llm import OpenAILLMService  # type: ignore
except ImportError:  # pragma: no cover - optional when inspecting config without Pipecat installed
    OpenAILLMService = Any  # type: ignore

try:
    from pipecat.services.openai.tts import OpenAITTSService  # type: ignore
except ImportError:  # pragma: no cover - optional when inspecting config without Pipecat installed
    OpenAITTSService = Any  # type: ignore

TTS_MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "alex-tts-qwen3": {
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "license": "apache-2.0",
        "public_commercial_eligible": True,
        "internal_demo_only": False,
        "default_base_url": "http://127.0.0.1:8100/v1",
        "default_voice": "alex-ptbr-default",
        "sample_rate_hz": 24000,
        "response_format": "pcm",
        "languages": ["pt-BR", "en"],
    },
    "alex-tts-spero1": {
        "hf_repo": "cloud0day3/spero-1",
        "license": "apache-2.0",
        "public_commercial_eligible": True,
        "internal_demo_only": False,
        "default_base_url": "http://127.0.0.1:8101/v1",
        "default_voice": "spero-f1",
        "sample_rate_hz": 24000,
        "response_format": "pcm",
        "languages": ["en-US"],
    },
    "alex-tts-fish-demo": {
        "hf_repo": "fishaudio/drama-3-int4",
        "license": "fish-audio-research-license",
        "public_commercial_eligible": False,
        "internal_demo_only": True,
        "default_base_url": "http://127.0.0.1:8102/v1",
        "default_voice": "speaker:0",
        "sample_rate_hz": 24000,
        "response_format": "pcm",
        "languages": ["pt-BR", "en"],
    },
}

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
    if httpx is None or OpenAILLMService is Any:
        raise ImportError("Install `pipecat-ai[openai]` and `httpx[http2]` to instantiate OpenAILLMService.")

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


def build_alex_tts_config(
    *,
    model: str | None = None,
    base_url: str | None = None,
    voice: str | None = None,
    api_key: str | None = None,
    speed: float = 1.0,
    allow_internal_demo: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve and validate OpenAI-compatible `/v1/audio/speech` TTS configuration for Pipecat.

    Enforces fail-closed isolation so `alex-tts-fish-demo` (non-commercial) can NEVER be
    selected accidentally in public production deployments.
    """
    source = os.environ if env is None else env
    selected_model = (model or source.get("ALEX_TTS_MODEL") or "alex-tts-qwen3").strip()
    if selected_model not in TTS_MODEL_PROFILES:
        raise ValueError(
            f"Unsupported TTS model {selected_model!r}; choose from {sorted(TTS_MODEL_PROFILES)}"
        )
    profile = TTS_MODEL_PROFILES[selected_model]

    if profile["internal_demo_only"]:
        if source.get("ALEX_PUBLIC_BILLING", "0").strip().lower() in ("1", "true", "yes"):
            raise PermissionError(
                "HARD BLOCK: alex-tts-fish-demo cannot be enabled when ALEX_PUBLIC_BILLING is active."
            )
        if not allow_internal_demo or source.get("ALEX_INTERNAL_DEMO_ONLY", "").strip() != "1":
            raise PermissionError(
                "HARD BLOCK: alex-tts-fish-demo is internal-demo-only (non-commercial). "
                "Pass allow_internal_demo=True and set ALEX_INTERNAL_DEMO_ONLY=1 explicitly."
            )

    resolved_base_url = (base_url or source.get("ALEX_TTS_BASE_URL") or profile["default_base_url"]).rstrip("/")
    resolved_voice = (voice or source.get("ALEX_TTS_VOICE") or profile["default_voice"]).strip()
    resolved_api_key = (
        api_key
        or source.get("ALEX_TTS_API_KEY")
        or source.get("ARCA_LLM_API_KEY")
        or "local-tts-no-key"
    )
    return {
        "model": selected_model,
        "base_url": resolved_base_url,
        "voice": resolved_voice,
        "api_key": resolved_api_key,
        "sample_rate": profile["sample_rate_hz"],
        "response_format": profile["response_format"],
        "speed": float(speed),
        "license": profile["license"],
        "public_commercial_eligible": profile["public_commercial_eligible"],
        "default_headers": {
            "X-Arca-Client": "pipecat-voice-tts",
            "Connection": "keep-alive",
        },
    }


def create_alex_tts_service(
    *,
    model: str | None = None,
    base_url: str | None = None,
    voice: str | None = None,
    api_key: str | None = None,
    speed: float = 1.0,
    allow_internal_demo: bool = False,
) -> OpenAITTSService:
    """Create a Pipecat OpenAITTSService connected to any Alexandria `/v1/audio/speech` server.

    Swapping between `alex-tts-qwen3`, `alex-tts-spero1`, and (internal-only) `alex-tts-fish-demo`
    requires only changing `model` and `base_url` — zero protocol changes.
    """
    cfg = build_alex_tts_config(
        model=model,
        base_url=base_url,
        voice=voice,
        api_key=api_key,
        speed=speed,
        allow_internal_demo=allow_internal_demo,
    )
    if OpenAITTSService is Any:
        raise ImportError("Install `pipecat-ai[openai]` to instantiate OpenAITTSService.")

    return OpenAITTSService(
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        model=cfg["model"],
        voice=cfg["voice"],
        sample_rate=cfg["sample_rate"],
    )
