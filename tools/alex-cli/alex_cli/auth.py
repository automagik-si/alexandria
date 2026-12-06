"""Automagik ID (https://id.automagik.si) device login & Alex API key provisioning.

Primary flow (zero client_secret on CLI, works locally AND over SSH):
  1. `POST https://llm.automagik.si/oidc/cli/device` -> returns `device_code`, `user_code`,
     and `verification_uri_complete`.
  2. Browser opens `verification_uri_complete` -> user completes Automagik ID SSO
     (`id.automagik.si`, scopes `openid profile offline_access`, base claims `sub`/`name`/`picture`
     with zero email required by design).
  3. `llm-auth-gate` upserts the user by `sub`, provisions their personal LiteLLM virtual key
     server-side, and `POST https://llm.automagik.si/oidc/cli/device/poll` returns
     `{status: "approved", api_key, base_url, user_id, name, picture, role}`.

Fallback flows:
  - Live portal onboarding (`https://llm.automagik.si`): signing in once via Automagik ID
    auto-provisions `default-api-key` in the dashboard immediately (`alex login --api-key ...`).
  - Standard RFC 7636 PKCE (`S256`) helpers preserved for direct public OIDC clients.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import secrets
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from . import __version__
from .config import (
    DEFAULT_API_BASE,
    DEFAULT_DEVICE_POLL_URL,
    DEFAULT_DEVICE_START_URL,
    DEFAULT_DISCOVERY_URL,
    DEFAULT_PORTAL_URL,
)

USER_AGENT = f"alex-cli/{__version__} (+https://github.com/automagik-si/alexandria)"


class DeviceFlowUnavailableError(RuntimeError):
    """Raised when the gateway has not enabled /oidc/cli/device yet (HTTP 404/405/501)."""


@dataclass
class PkcePair:
    verifier: str
    challenge: str
    method: str = "S256"


def generate_pkce() -> PkcePair:
    """Generate RFC 7636 PKCE verifier and S256 code_challenge."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return PkcePair(verifier=verifier, challenge=challenge, method="S256")


def build_authorize_url(
    authorization_endpoint: str,
    *,
    client_id: str,
    redirect_uri: str,
    pkce: PkcePair,
    state: str,
    scope: str = "openid profile offline_access",
    prompt: str | None = None,
) -> str:
    params: dict[str, str] = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": scope,
        "state": state,
        "code_challenge": pkce.challenge,
        "code_challenge_method": pkce.method,
    }
    if prompt:
        params["prompt"] = prompt
    return f"{authorization_endpoint}?{urllib.parse.urlencode(params)}"


def _create_connection_ipv4_first(
    address: tuple[str, int],
    timeout: float | None = None,
    source_address: tuple[str, int] | None = None,
) -> socket.socket:
    """Connect preferring IPv4 over IPv6 (with seamless IPv6 fallback) to avoid blackholed AAAA hangs."""
    host, port = address
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    infos.sort(key=lambda item: 0 if item[0] == socket.AF_INET else 1)
    last_err: OSError | None = None
    for af, socktype, proto, _canon, sa in infos:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            if timeout is not None:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except OSError as exc:
            last_err = exc
            if sock is not None:
                sock.close()
    if last_err is not None:
        raise last_err
    raise OSError(f"getaddrinfo returned an empty list for {host}:{port}")


class _IPv4FirstHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        self.sock = _create_connection_ipv4_first((self.host, self.port), self.timeout, self.source_address)
        if self._tunnel_host:
            self._tunnel()


class _IPv4FirstHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        raw_sock = _create_connection_ipv4_first((self.host, self.port), self.timeout, self.source_address)
        if self._tunnel_host:
            self.sock = raw_sock
            self._tunnel()
            server_hostname = self._tunnel_host
        else:
            server_hostname = self.host
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=server_hostname)


class _IPv4FirstHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_IPv4FirstHTTPConnection, req)


class _IPv4FirstHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_IPv4FirstHTTPSConnection, req, context=ssl.create_default_context())


_HTTP_OPENER = urllib.request.build_opener(_IPv4FirstHTTPHandler(), _IPv4FirstHTTPSHandler())


def http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    form_body: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)

    data: bytes | None = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    elif form_body is not None:
        data = urllib.parse.urlencode(form_body).encode("utf-8")
        req_headers["Content-Type"] = "application/x-www-form-urlencoded"

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with _HTTP_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed = {"error": raw[:300]}
        return err.code, parsed


def discover_oidc(discovery_url: str = DEFAULT_DISCOVERY_URL) -> dict[str, Any]:
    status, payload = http_json(discovery_url)
    if status != 200 or "authorization_endpoint" not in payload:
        raise RuntimeError(f"OIDC discovery failed ({status}) at {discovery_url}: {payload}")
    return payload


@dataclass
class DeviceLoginResult:
    api_key: str
    base_url: str
    user_id: str
    subject: str
    name: str
    picture: str
    role: str
    key_source: str
    issued_at: str


def run_device_login(
    *,
    device_start_url: str | None = None,
    device_poll_url: str | None = None,
    open_browser: bool = True,
    create_account: bool = False,
    http_fn: Callable[..., tuple[int, dict[str, Any]]] = http_json,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    on_prompt: Callable[[str, str], None] | None = None,
) -> DeviceLoginResult:
    """Authenticate via Automagik ID through llm-auth-gate's /oidc/cli/device flow."""
    start_url = device_start_url or os.environ.get("ALEX_DEVICE_START_URL", DEFAULT_DEVICE_START_URL)
    poll_url = device_poll_url or os.environ.get("ALEX_DEVICE_POLL_URL", DEFAULT_DEVICE_POLL_URL)

    body: dict[str, Any] = {"client": "alex-cli", "client_version": __version__}
    if create_account:
        body["prompt"] = "create"

    status, start_payload = http_fn(start_url, method="POST", json_body=body)
    if status in (404, 405, 501):
        raise DeviceFlowUnavailableError(f"Device login endpoint returned HTTP {status} at {start_url}")
    if status != 200 or not start_payload.get("device_code"):
        raise RuntimeError(f"Device login initiation failed ({status}): {start_payload}")

    device_code = str(start_payload["device_code"])
    user_code = str(start_payload.get("user_code", ""))
    verify_uri = str(
        start_payload.get("verification_uri_complete")
        or start_payload.get("verification_uri")
        or DEFAULT_PORTAL_URL
    )
    interval = max(1.0, float(start_payload.get("interval", 2.0)))
    expires_in = max(30.0, float(start_payload.get("expires_in", 600.0)))

    if on_prompt is not None:
        on_prompt(verify_uri, user_code)
    else:
        print("\nSign in with Automagik ID to activate your Alex token:")
        print(f"  Open: {verify_uri}")
        if user_code:
            print(f"  Code: {user_code}")
        print("\nWaiting for browser approval (works over SSH too)...")

    if open_browser:
        try:
            webbrowser.open(verify_uri)
        except Exception:
            pass

    deadline = monotonic_fn() + expires_in
    while monotonic_fn() < deadline:
        sleep_fn(interval)
        p_status, p_payload = http_fn(
            poll_url,
            method="POST",
            json_body={"device_code": device_code},
        )
        state = str(p_payload.get("status") or p_payload.get("error") or "").lower()

        if p_status == 200 and (state in ("", "approved", "complete") and p_payload.get("api_key")):
            return DeviceLoginResult(
                api_key=str(p_payload["api_key"]),
                base_url=str(p_payload.get("base_url") or DEFAULT_API_BASE),
                user_id=str(p_payload.get("user_id") or p_payload.get("sub") or ""),
                subject=str(p_payload.get("sub") or p_payload.get("user_id") or ""),
                name=str(p_payload.get("name") or ""),
                picture=str(p_payload.get("picture") or ""),
                role=str(p_payload.get("role") or ""),
                key_source="llm_auth_gate_device",
                issued_at=datetime.now(timezone.utc).isoformat(),
            )

        if p_status in (202, 428) or state in ("authorization_pending", "pending"):
            continue
        if state == "slow_down":
            interval += 2.0
            continue
        if p_status == 410 or state in ("expired", "expired_token"):
            raise RuntimeError("Automagik ID login code expired. Run `alex login` to try again.")
        if p_status == 403 or state in ("denied", "access_denied"):
            raise RuntimeError("Automagik ID login was denied in the browser.")
        raise RuntimeError(f"Unexpected response while polling device login ({p_status}): {p_payload}")

    raise RuntimeError("Timed out waiting for Automagik ID approval. Run `alex login` again.")


def portal_token_instructions(portal_url: str = DEFAULT_PORTAL_URL) -> str:
    return (
        f"1. Open {portal_url} and sign in with Automagik ID (https://id.automagik.si).\n"
        "   First sign-in automatically provisions your personal `default-api-key`.\n"
        "2. Copy your key and run:\n"
        "   alex login --api-key <your-alex-key>"
    )


def probe_live_models(api_base: str, api_key: str) -> list[str]:
    """Query live /models from https://llm.automagik.si/v1 using an explicit User-Agent."""
    url = api_base.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    status, payload = http_json(url, headers=headers, timeout=10.0)
    if status != 200:
        return []
    data = payload.get("data", [])
    if not isinstance(data, list):
        return []
    return sorted(str(item["id"]) for item in data if isinstance(item, dict) and item.get("id"))
