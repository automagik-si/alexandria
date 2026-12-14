"""Drop-in Pipecat OpenAILLMService & OpenAITTSService configuration for ultra-low-latency
`alex-voice` (`qwen4-voice`) paired with Alexandria's OpenAI-compatible `/v1/audio/speech` TTS stack.

Features:
  - Hard-disables Qwen4 thinking mode (`enable_thinking: False`) for sub-30ms warm TTFT
  - Persistent HTTP/2 connection pooling (eliminates per-turn TLS handshake jitter)
  - Strictly bounded 8K voice context with 3-layer rolling memory & compact delegation tools
  - Pluggable OpenAI-compatible `/v1/audio/speech` TTS selection:
      * `alex-tts` / `alex-tts-voxcpm2` — PRIMARY public & first-party Apache-2.0 TTS (`openbmb/VoxCPM2`,
                                          native 48 kHz WAV with optional 24 kHz / 16 kHz output; live on
                                          `https://llm.automagik.si/v1/audio/speech` and `https://automagik.si/api/alexandria/speech`)
      * `alex-tts-qwen3`                — Optional Apache-2.0 fallback (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`)
      * `alex-tts-spero1`               — Optional Apache-2.0 EN fallback (`cloud0day3/spero-1`)
      * `alex-tts-drama3`               — Internal benchmark / FACL v1.0 gated TTS (`fishaudio/drama-3-int4`,
                                          hard-blocked from standalone third-party public TTS resale API!)
      * `alex-tts-fish-demo`            — Internal non-commercial demo alias (`fishaudio/drama-3-int4`, Section II)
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
    "alex-tts": {
        "hf_repo": "openbmb/VoxCPM2",
        "hf_revision": "7936080b41163874f38610f46f438e2c0757f9fd",
        "role_priority": "primary_public_apache2_tts",
        "license": "apache-2.0",
        "license_scope": "public-commercial-apache-2.0",
        "attribution": "openbmb/VoxCPM2 (Apache-2.0)",
        "public_commercial_eligible": True,
        "public_tts_resale_allowed": True,
        "product_assistant_allowed": True,
        "internal_demo_only": False,
        "default_base_url": "https://llm.automagik.si/v1",
        "default_voice": "alex-ptbr",
        "native_sample_rate_hz": 48000,
        "sample_rate_hz": 48000,
        "supported_output_sample_rates_hz": [48000, 24000, 16000],
        "response_format": "wav",
        "languages": ["pt-BR", "en-US", "es-ES"],
    },
    "alex-tts-voxcpm2": {
        "hf_repo": "openbmb/VoxCPM2",
        "hf_revision": "7936080b41163874f38610f46f438e2c0757f9fd",
        "role_priority": "primary_public_apache2_tts",
        "license": "apache-2.0",
        "license_scope": "public-commercial-apache-2.0",
        "attribution": "openbmb/VoxCPM2 (Apache-2.0)",
        "public_commercial_eligible": True,
        "public_tts_resale_allowed": True,
        "product_assistant_allowed": True,
        "internal_demo_only": False,
        "default_base_url": "https://llm.automagik.si/v1",
        "default_voice": "alex-ptbr",
        "native_sample_rate_hz": 48000,
        "sample_rate_hz": 48000,
        "supported_output_sample_rates_hz": [48000, 24000, 16000],
        "response_format": "wav",
        "languages": ["pt-BR", "en-US", "es-ES"],
    },
    "alex-tts-drama3": {
        "hf_repo": "fishaudio/drama-3-int4",
        "role_priority": "internal_benchmark_only",
        "license": "fish-audio-community-license-v1.0",
        "license_scope": "product-assistant-voice",
        "attribution": "Built with Fish Audio",
        "public_commercial_eligible": False,
        "public_tts_resale_allowed": False,
        "product_assistant_allowed": True,
        "internal_demo_only": False,
        "default_base_url": "http://127.0.0.1:8102/v1",
        "default_voice": "speaker:0",
        "native_sample_rate_hz": 44100,
        "sample_rate_hz": 24000,
        "supported_output_sample_rates_hz": [44100, 24000, 16000],
        "response_format": "pcm",
        "languages": ["pt-BR", "en"],
    },
    "alex-tts-fish-demo": {
        "hf_repo": "fishaudio/drama-3-int4",
        "role_priority": "internal_demo_non_commercial",
        "license": "fish-audio-community-license-v1.0",
        "license_scope": "internal-demo-non-commercial",
        "attribution": "Built with Fish Audio",
        "public_commercial_eligible": False,
        "public_tts_resale_allowed": False,
        "product_assistant_allowed": False,
        "internal_demo_only": True,
        "default_base_url": "http://127.0.0.1:8102/v1",
        "default_voice": "speaker:0",
        "native_sample_rate_hz": 44100,
        "sample_rate_hz": 24000,
        "supported_output_sample_rates_hz": [44100, 24000, 16000],
        "response_format": "pcm",
        "languages": ["pt-BR", "en"],
    },
    "alex-tts-qwen3": {
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "role_priority": "optional_apache2_fallback_public_tts_resale_only",
        "license": "apache-2.0",
        "license_scope": "public-commercial-apache-2.0",
        "attribution": None,
        "public_commercial_eligible": True,
        "public_tts_resale_allowed": True,
        "product_assistant_allowed": True,
        "internal_demo_only": False,
        "default_base_url": "http://127.0.0.1:8100/v1",
        "default_voice": "alex-ptbr-default",
        "native_sample_rate_hz": 24000,
        "sample_rate_hz": 24000,
        "supported_output_sample_rates_hz": [24000],
        "response_format": "pcm",
        "languages": ["pt-BR", "en"],
    },
    "alex-tts-spero1": {
        "hf_repo": "cloud0day3/spero-1",
        "role_priority": "optional_apache2_fallback_public_tts_resale_only",
        "license": "apache-2.0",
        "license_scope": "public-commercial-apache-2.0",
        "attribution": None,
        "public_commercial_eligible": True,
        "public_tts_resale_allowed": True,
        "product_assistant_allowed": True,
        "internal_demo_only": False,
        "default_base_url": "http://127.0.0.1:8101/v1",
        "default_voice": "spero-f1",
        "native_sample_rate_hz": 24000,
        "sample_rate_hz": 24000,
        "supported_output_sample_rates_hz": [24000],
        "response_format": "pcm",
        "languages": ["en-US"],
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
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
            },
        ),
        default_headers={
            "X-Arca-Client": "pipecat-voice",
            "Connection": "keep-alive",
        },
        http_client=http_client,
    )


def _is_truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on", "enabled")


def build_alex_tts_config(
    *,
    model: str | None = None,
    base_url: str | None = None,
    voice: str | None = None,
    api_key: str | None = None,
    sample_rate: int | None = None,
    speed: float = 1.0,
    allow_internal_demo: bool = False,
    allow_product_assistant: bool = True,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve and validate OpenAI-compatible `/v1/audio/speech` TTS configuration for Pipecat.

    Defaults to primary commercial & first-party Apache-2.0 TTS (`alex-tts` on `openbmb/VoxCPM2`,
    native 48 kHz; alias `alex-tts-voxcpm2`), while still enforcing the fail-closed 3-state FACL v1.0
    license guard whenever legacy/internal FishAudio models (`alex-tts-drama3`, `alex-tts-fish-demo`)
    are explicitly selected:
      - `public-tts-resale-api` / `ALEX_PUBLIC_BILLING=1` / `ALEX_PUBLIC_TTS_RESALE=1` -> HARD BLOCKED
      - `product-assistant-voice` (Section III(c)(1), <$500K/yr gross rev or commercial license ID) -> ALLOWED
      - `internal-demo-non-commercial` (`ALEX_INTERNAL_DEMO_ONLY=1`, Section II) -> ALLOWED
    """
    source = os.environ if env is None else env
    selected_model = (model or source.get("ALEX_TTS_MODEL") or "alex-tts").strip()
    if selected_model not in TTS_MODEL_PROFILES:
        raise ValueError(
            f"Unsupported TTS model {selected_model!r}; choose from {sorted(TTS_MODEL_PROFILES)}"
        )
    profile = TTS_MODEL_PROFILES[selected_model]

    if not profile["public_tts_resale_allowed"]:
        if (
            _is_truthy(source.get("ALEX_PUBLIC_BILLING"))
            or _is_truthy(source.get("ALEX_PUBLIC_TTS_RESALE"))
            or _is_truthy(source.get("ALEX_PUBLIC_API_ENABLED"))
            or (source.get("ALEX_FISH_LICENSE_SCOPE") or "").strip().lower() == "public-tts-resale-api"
        ):
            raise PermissionError(
                f"HARD BLOCK (public-tts-resale-api): {selected_model} cannot run in public third-party "
                "TTS resale / public billing mode under FACL v1.0 Section III(c). "
                "Use alex-tts (openbmb/VoxCPM2), alex-tts-qwen3, or alex-tts-spero1 (Apache-2.0) for public TTS API resale."
            )

        if profile["internal_demo_only"]:
            if not allow_internal_demo or source.get("ALEX_INTERNAL_DEMO_ONLY", "").strip() != "1":
                raise PermissionError(
                    "HARD BLOCK: alex-tts-fish-demo is internal-demo-non-commercial. "
                    "Pass allow_internal_demo=True and set ALEX_INTERNAL_DEMO_ONLY=1 explicitly."
                )
        else:
            raw_scope = (source.get("ALEX_FISH_LICENSE_SCOPE") or "").strip().lower()
            under_500k = _is_truthy(source.get("ALEX_FISH_ANNUAL_REV_UNDER_500K"))
            lic_id = (source.get("ALEX_FISH_COMMERCIAL_LICENSE_ID") or "").strip()
            valid_product = (
                allow_product_assistant
                and raw_scope == "product-assistant-voice"
                and (under_500k or bool(lic_id))
            )
            valid_internal = (
                allow_internal_demo
                and (raw_scope == "internal-demo-non-commercial" or source.get("ALEX_INTERNAL_DEMO_ONLY", "").strip() == "1")
            )
            if not (valid_product or valid_internal):
                raise PermissionError(
                    "HARD BLOCK: alex-tts-drama3 requires explicit ALEX_FISH_LICENSE_SCOPE=product-assistant-voice "
                    "(with ALEX_FISH_ANNUAL_REV_UNDER_500K=1 or ALEX_FISH_COMMERCIAL_LICENSE_ID) for first-party "
                    "assistant replies (FACL v1.0 Section III(c)(1)), OR internal-demo-non-commercial opt-in."
                )

    resolved_sr = int(sample_rate if sample_rate is not None else profile["sample_rate_hz"])
    if resolved_sr not in profile["supported_output_sample_rates_hz"]:
        raise ValueError(
            f"Unsupported sample_rate {resolved_sr} for {selected_model}; "
            f"allowed: {profile['supported_output_sample_rates_hz']}"
        )

    resolved_base_url = (base_url or source.get("ALEX_TTS_BASE_URL") or profile["default_base_url"]).rstrip("/")
    resolved_voice = (voice or source.get("ALEX_TTS_VOICE") or profile["default_voice"]).strip()
    resolved_api_key = (
        api_key
        or source.get("ALEX_TTS_API_KEY")
        or source.get("ARCA_LLM_API_KEY")
        or "local-tts-no-key"
    )
    headers = {
        "X-Arca-Client": "pipecat-voice-tts",
        "Connection": "keep-alive",
    }
    if not profile["public_tts_resale_allowed"]:
        headers["X-Alex-TTS-Scope"] = (
            "internal-demo-non-commercial"
            if profile["internal_demo_only"]
            else (source.get("ALEX_FISH_LICENSE_SCOPE") or "product-assistant-voice").strip().lower()
        )
    return {
        "model": selected_model,
        "base_url": resolved_base_url,
        "voice": resolved_voice,
        "api_key": resolved_api_key,
        "sample_rate": resolved_sr,
        "native_sample_rate": profile["native_sample_rate_hz"],
        "response_format": profile["response_format"],
        "speed": float(speed),
        "license": profile["license"],
        "license_scope": profile["license_scope"],
        "attribution": profile["attribution"],
        "public_commercial_eligible": profile["public_commercial_eligible"],
        "public_tts_resale_allowed": profile["public_tts_resale_allowed"],
        "product_assistant_allowed": profile["product_assistant_allowed"],
        "default_headers": headers,
    }


def create_alex_tts_service(
    *,
    model: str | None = None,
    base_url: str | None = None,
    voice: str | None = None,
    api_key: str | None = None,
    sample_rate: int | None = None,
    speed: float = 1.0,
    allow_internal_demo: bool = False,
    allow_product_assistant: bool = True,
) -> OpenAITTSService:
    """Create a Pipecat OpenAITTSService connected to any Alexandria `/v1/audio/speech` server.

    Defaults to primary public & first-party Apache-2.0 TTS (`alex-tts` / `alex-tts-voxcpm2` on
    `openbmb/VoxCPM2`, native 48 kHz), while allowing instant drop-in switching to optional
    Apache-2.0 fallbacks (`alex-tts-qwen3`, `alex-tts-spero1`) or fail-closed internal benchmark
    targets (`alex-tts-drama3`, `alex-tts-fish-demo`) with zero protocol changes.
    """
    cfg = build_alex_tts_config(
        model=model,
        base_url=base_url,
        voice=voice,
        api_key=api_key,
        sample_rate=sample_rate,
        speed=speed,
        allow_internal_demo=allow_internal_demo,
        allow_product_assistant=allow_product_assistant,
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
