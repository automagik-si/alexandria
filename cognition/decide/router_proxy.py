#!/usr/bin/env python3
"""Runnable zero-dependency OpenAI-compatible HTTP proxy implementing Thesis 1 for `model: "alex"`.

Usage:
  python3 cognition/decide/router_proxy.py --port 4190 --upstream https://llm.automagik.si/v1

Behavior:
- Requests for `model: "alex"` are routed through Thesis 1 Cache-Aware Session Hysteresis:
  - Session key derived from `X-Alex-Session-Id` header or SHA-256 of the system+first-user prefix.
  - Detects multimodal vision payloads (`image_url`), temporal recall cues (`alex-date`), PDF triage
    cues (`alex-ocr-triage`), memory-write cues (`alex-memory-guard`), and specialist intent.
  - Pins warm sessions (`> 4096` ctx tokens) unless expected gain exceeds prefill recompute + Wh penalty.
  - Forwards to upstream with `body["model"]` rewritten to `outcome.chosen_model` and attaches live
    observability headers (`X-Alex-Chosen-Model`, `X-Alex-Session-Pinned`, `X-Alex-Prefill-Tokens-Saved`,
    `X-Alex-Wh-Saved`, `X-Alex-Sidecars`, `X-Alex-Reason`).
- All other models (`alex-free`, `alex-fast`, `alex-eco`, etc.) pass through untouched.
- `GET /healthz` and `GET /v1/alex/stats` expose cumulative cache-preservation telemetry.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.server
import json
import os
import re
import secrets
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "alex-roster"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_litellm_pricing import TokenPricing, compute_roster_pricing  # noqa: E402
from hysteresis import CandidateDecision, RoutingOutcome, SessionState, choose_route  # noqa: E402

USER_AGENT = "alex-router-proxy/0.1 (+https://github.com/automagik-si/alexandria)"

TEMPORAL_RE = re.compile(
    r"\b(yesterday|last week|last month|ago|ontem|semana passada|mes passado|mês passado|anteontem)\b",
    re.IGNORECASE,
)
PDF_RE = re.compile(r"\b(\.pdf|invoice|nota fiscal|boleto|ocr|scanned document)\b", re.IGNORECASE)
MEMORY_RE = re.compile(r"\b(remember that|save to memory|lembre que|guarda isso|salva no meu perfil)\b", re.IGNORECASE)
CODE_RE = re.compile(r"(```|\b(def |func |fn |class |SELECT |cargo test|pytest|traceback|refactor)\b)", re.IGNORECASE)
CYBER_RE = re.compile(r"\b(cve-\d{4}|pentest|sql injection|xss|exploit|hardening|threat model)\b", re.IGNORECASE)
TRANSLATE_RE = re.compile(r"\b(translate|traduza|traduzir|em portugues|em português|into english)\b", re.IGNORECASE)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> tuple[int, bool, str]:
    """Estimate total prompt tokens (~4 chars/tok), detect image attachments, and return latest user text."""
    total_chars = 0
    has_image = False
    latest_user = ""
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
            if msg.get("role") == "user":
                latest_user = content
        elif isinstance(content, list):
            parts_text: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type", "")
                if ptype in ("image_url", "input_image"):
                    has_image = True
                    total_chars += 2400  # ~600 visual tokens equivalent
                elif isinstance(part.get("text"), str):
                    total_chars += len(part["text"])
                    parts_text.append(part["text"])
            if msg.get("role") == "user":
                latest_user = " ".join(parts_text)
    return max(1, total_chars // 4), has_image, latest_user


INFERENCE_CACHE_SALT_PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/responses"})
AUTH_SCHEMES_REQUIRING_TOKEN = frozenset({"bearer", "basic", "token", "apikey", "api-key"})


def normalize_request_path(raw_path: str) -> str:
    """Strip query/fragment and collapse duplicate slashes before routing or security checks."""
    path_only = urllib.parse.urlsplit(raw_path).path
    collapsed = re.sub(r"/+", "/", path_only).rstrip("/")
    return collapsed or "/"


def derive_tenant_fingerprint(headers: dict[str, str]) -> str:
    """Derive a non-reversible per-tenant scope STRICTLY from authenticated credentials.

    SEC-01: Inbound `X-Alex-Tenant-Id` headers are NEVER trusted or read (dropped fail-closed to
    prevent cross-tenant PROMPTPEEK cache_salt spoofing). Bare scheme-only headers like
    `Authorization: Bearer` with an empty token also resolve to `anon`.
    """
    lower = {k.lower(): v for k, v in headers.items()}
    auth = (lower.get("authorization") or "").strip()
    if not auth:
        return "anon"
    parts = auth.split(None, 1)
    if len(parts) == 1:
        if parts[0].lower() in AUTH_SCHEMES_REQUIRING_TOKEN:
            return "anon"
        credential = parts[0]
    else:
        token = parts[1].strip()
        if not token:
            return "anon"
        credential = f"{parts[0].lower()}:{token}"
    return "auth:" + hashlib.sha256(credential.encode("utf-8")).hexdigest()[:24]


def derive_session_id(
    headers: dict[str, str],
    messages: list[dict[str, Any]],
    *,
    edge_secret: bytes,
) -> str:
    """Derive a server-minted tenant-scoped session affinity key: HMAC(edge_secret, tenant || session).

    Unauthenticated (`anon`) requests receive a fresh ephemeral session ID per request so anonymous
    callers cannot cross-poison each other's session pin state.
    """
    lower = {k.lower(): v for k, v in headers.items() if k.lower() != "x-alex-tenant-id"}
    tenant_fp = derive_tenant_fingerprint(lower)
    if tenant_fp == "anon":
        ephemeral = secrets.token_hex(16)
        return hmac.new(edge_secret, f"sess:anon:{ephemeral}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    explicit = (lower.get("x-alex-session-id") or "").strip()
    if explicit:
        raw_session = f"hdr:{explicit[:128]}"
    else:
        seed_parts: list[str] = []
        for msg in messages[:2]:
            role = str(msg.get("role", ""))
            content = msg.get("content", "")
            text = content if isinstance(content, str) else json.dumps(content, sort_keys=True)
            seed_parts.append(f"{role}:{text[:512]}")
        raw_session = "msg:" + ("|".join(seed_parts) or "anon-session")
    return hmac.new(edge_secret, f"sess:{tenant_fp}:{raw_session}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def derive_cache_salt(headers: dict[str, str], *, edge_secret: bytes) -> str:
    """Mint an unforgeable per-tenant vLLM/SGLang prefix-cache isolation salt.

    Authenticated callers get a deterministic HMAC over their verified credential fingerprint.
    Unauthenticated callers receive a fresh ephemeral per-request salt so anonymous traffic can
    NEVER share a KV prefix cache across distinct users.
    """
    tenant_fp = derive_tenant_fingerprint(headers)
    if tenant_fp == "anon":
        ephemeral = secrets.token_hex(16)
        return hmac.new(edge_secret, f"salt:anon:{ephemeral}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return hmac.new(edge_secret, f"salt:{tenant_fp}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def classify_intent_heuristic(
    latest_user: str,
    has_image: bool,
    pricing_by_id: dict[str, TokenPricing],
) -> CandidateDecision:
    """Deterministic local fallback classifier until live `alex-decide` (`hs-decide-1-flash`) endpoint is bound."""
    needs_temporal = bool(TEMPORAL_RE.search(latest_user))
    has_pdf = bool(PDF_RE.search(latest_user))
    proposes_mem = bool(MEMORY_RE.search(latest_user))

    if has_image:
        proposed = "alex-vision"
        gain_tokens = None  # Modality capability jump justifies cache recompute
        conf = 0.99
    elif CYBER_RE.search(latest_user):
        proposed = "alex-cyber-blue"
        gain_tokens = 12_000
        conf = 0.85
    elif CODE_RE.search(latest_user):
        proposed = "alex-code"
        gain_tokens = 10_000
        conf = 0.85
    elif TRANSLATE_RE.search(latest_user):
        proposed = "alex-translate"
        gain_tokens = 8_000
        conf = 0.82
    else:
        proposed = "alex-eco"
        gain_tokens = 6_000
        conf = 0.78

    p = pricing_by_id.get(proposed, pricing_by_id["alex-eco"])
    # Scale soft specialist gains in prefill-equivalent tokens so Thesis 1 hysteresis remains
    # invariant as compute prices drop (e.g., $0.15/1M -> $0.03/1M at-cost launch).
    gain = 0.08 if gain_tokens is None else (gain_tokens / 1_000_000.0) * p.input_usd_per_1m
    return CandidateDecision(
        proposed_model=proposed,
        confidence=conf,
        expected_gain_usd=gain,
        target_prefill_usd_per_1m=p.input_usd_per_1m,
        target_prefill_wh_per_1m=p.wh_per_1m_out,
        needs_temporal_recall=needs_temporal,
        has_pdf_attachment=has_pdf,
        proposes_memory_write=proposes_mem,
    )


@dataclass
class RouterEngine:
    upstream_base: str
    pricing_by_id: dict[str, TokenPricing]
    sticky_threshold_tokens: int = 4096
    edge_secret: bytes = field(
        default_factory=lambda: (
            os.environ["ALEX_ROUTER_HMAC_SECRET"].encode("utf-8")
            if os.environ.get("ALEX_ROUTER_HMAC_SECRET")
            else secrets.token_bytes(32)
        )
    )
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _sessions: dict[str, str] = field(default_factory=dict)
    requests_routed: int = 0
    pinned_hits: int = 0
    model_switches: int = 0
    prefill_tokens_saved: int = 0
    wh_saved: float = 0.0
    sidecar_invocations: int = 0

    def mint_cache_salt(self, headers: dict[str, str]) -> str:
        return derive_cache_salt(headers, edge_secret=self.edge_secret)

    def route_chat_request(
        self,
        headers: dict[str, str],
        body: dict[str, Any],
    ) -> tuple[str, RoutingOutcome]:
        messages = body.get("messages") or []
        ctx_tokens, has_image, latest_user = estimate_messages_tokens(messages)
        sid = derive_session_id(headers, messages, edge_secret=self.edge_secret)
        decision = classify_intent_heuristic(latest_user, has_image, self.pricing_by_id)

        with self._lock:
            pinned = self._sessions.get(sid)
            outcome = choose_route(
                SessionState(sid, pinned, ctx_tokens),
                decision,
                sticky_threshold_tokens=self.sticky_threshold_tokens,
            )
            self._sessions[sid] = outcome.chosen_model
            self.requests_routed += 1
            if outcome.session_pinned_hit:
                self.pinned_hits += 1
            if outcome.switched_model:
                self.model_switches += 1
            self.prefill_tokens_saved += outcome.estimated_prefill_tokens_saved
            self.wh_saved += outcome.estimated_wh_saved
            self.sidecar_invocations += len(outcome.sidecar_primitives)

        return sid, outcome

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "router": "alex-thesis1-v1",
                "upstream": self.upstream_base,
                "active_sessions": len(self._sessions),
                "requests_routed": self.requests_routed,
                "pinned_hits": self.pinned_hits,
                "model_switches": self.model_switches,
                "prefill_tokens_saved": self.prefill_tokens_saved,
                "wh_saved": round(self.wh_saved, 4),
                "sidecar_invocations": self.sidecar_invocations,
            }


def make_handler(engine: RouterEngine) -> type[http.server.BaseHTTPRequestHandler]:
    class AlexRouterHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            norm_path = normalize_request_path(self.path)
            if norm_path == "/healthz":
                self._send_json(200, {"status": "ok", "router": "alex-thesis1-v1"})
                return
            if norm_path == "/v1/alex/stats":
                self._send_json(200, engine.stats())
                return
            self._forward_upstream("GET", None, {})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            extra_headers: dict[str, str] = {}
            norm_path = normalize_request_path(self.path)

            stream_requested = False
            if norm_path in INFERENCE_CACHE_SALT_PATHS and raw:
                try:
                    body = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "Invalid JSON body"})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"error": "JSON body must be an object"})
                    return
                stream_requested = bool(body.get("stream", False))
                # SEC-01: Drop untrusted client-supplied x-alex-tenant-id header at edge.
                hdrs = {k.lower(): v for k, v in self.headers.items() if k.lower() != "x-alex-tenant-id"}
                # Strip any client-supplied cache_salt and inject server-minted per-tenant HMAC cache_salt (PROMPTPEEK defense)
                body.pop("cache_salt", None)
                if isinstance(body.get("extra_body"), dict):
                    body["extra_body"].pop("cache_salt", None)
                body["cache_salt"] = engine.mint_cache_salt(hdrs)
                if norm_path == "/v1/chat/completions" and body.get("model") == "alex":
                    sid, outcome = engine.route_chat_request(hdrs, body)
                    body["model"] = outcome.chosen_model
                    extra_headers = {
                        "X-Alex-Router": "thesis1-v1",
                        "X-Alex-Session-Id": sid,
                        "X-Alex-Chosen-Model": outcome.chosen_model,
                        "X-Alex-Session-Pinned": "true" if outcome.session_pinned_hit else "false",
                        "X-Alex-Prefill-Tokens-Saved": str(outcome.estimated_prefill_tokens_saved),
                        "X-Alex-Wh-Saved": f"{outcome.estimated_wh_saved:.6f}",
                        "X-Alex-Sidecars": ",".join(outcome.sidecar_primitives),
                        "X-Alex-Reason": outcome.reason,
                    }
                raw = json.dumps(body).encode("utf-8")

            self._forward_upstream("POST", raw, extra_headers, stream_requested=stream_requested)

        def _forward_upstream(
            self,
            method: str,
            raw_body: bytes | None,
            extra_headers: dict[str, str],
            *,
            stream_requested: bool = False,
        ) -> None:
            rel = self.path
            base = engine.upstream_base.rstrip("/")
            if base.endswith("/v1") and rel.startswith("/v1/"):
                url = base + rel[3:]
            else:
                url = base + rel

            fwd_headers = {"User-Agent": USER_AGENT}
            for hname in ("Authorization", "Content-Type", "Accept"):
                val = self.headers.get(hname)
                if val:
                    fwd_headers[hname] = val
            if raw_body is not None and "Content-Type" not in fwd_headers:
                fwd_headers["Content-Type"] = "application/json"

            req = urllib.request.Request(url, data=raw_body, headers=fwd_headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    ct = resp.headers.get("Content-Type", "application/json")
                    is_sse = stream_requested or ct.lower().startswith("text/event-stream")
                    cost_hdr = resp.headers.get("x-litellm-response-cost")
                    self.close_connection = True
                    if is_sse:
                        # STREAM-01: Incremental chunked SSE pass-through (zero resp.read() buffering!)
                        self.send_response(resp.status)
                        self.send_header("Content-Type", ct)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.send_header("Connection", "close")
                        if cost_hdr:
                            self.send_header("x-litellm-response-cost", cost_hdr)
                        for k, v in extra_headers.items():
                            self.send_header(k, v)
                        self.end_headers()
                        try:
                            while True:
                                chunk = resp.readline()
                                if not chunk:
                                    break
                                self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                                self.wfile.write(chunk)
                                self.wfile.write(b"\r\n")
                                self.wfile.flush()
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            return
                    else:
                        payload = resp.read()
                        self.send_response(resp.status)
                        self.send_header("Content-Type", ct)
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Connection", "close")
                        if cost_hdr:
                            self.send_header("x-litellm-response-cost", cost_hdr)
                        for k, v in extra_headers.items():
                            self.send_header(k, v)
                        self.end_headers()
                        self.wfile.write(payload)
            except urllib.error.HTTPError as err:
                payload = err.read()
                self.close_connection = True
                self.send_response(err.code)
                self.send_header("Content-Type", err.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                for k, v in extra_headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                self._send_json(502, {"error": f"Upstream error: {exc}"}, extra_headers=extra_headers)

    return AlexRouterHandler


def create_server(host: str, port: int, upstream: str) -> tuple[http.server.ThreadingHTTPServer, RouterEngine]:
    catalog = json.loads((REPO_ROOT / "alex-catalog.json").read_text(encoding="utf-8"))
    econ = json.loads((REPO_ROOT / "gpu-economics.json").read_text(encoding="utf-8"))
    pricing = compute_roster_pricing(catalog, econ)
    by_id = {p.model_id: p for p in pricing}
    sticky = int(catalog["auto_router_policy"]["thesis_1_cache_aware_hysteresis"]["sticky_threshold_tokens"])
    engine = RouterEngine(upstream_base=upstream, pricing_by_id=by_id, sticky_threshold_tokens=sticky)
    server = http.server.ThreadingHTTPServer((host, port), make_handler(engine))
    return server, engine


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4190)
    ap.add_argument("--upstream", default="https://llm.automagik.si/v1")
    args = ap.parse_args()

    server, _ = create_server(args.host, args.port, args.upstream)
    print(f"Alex Thesis 1 Router Proxy listening on http://{args.host}:{args.port} -> {args.upstream}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Alex Router Proxy.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
