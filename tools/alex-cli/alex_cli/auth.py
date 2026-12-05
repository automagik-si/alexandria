"""Automagik ID (https://id.automagik.si) OAuth2 + PKCE S256 login & Alex key provisioning.

Supports two smooth paths:
1. Browser SSO via Automagik ID OIDC PKCE (`https://id.automagik.si/.well-known/openid-configuration`)
   with an ephemeral `http://127.0.0.1:<port>/callback` listener, fetching userinfo and exchanging
   the Automagik ID token at `https://llm.automagik.si` (override via `ALEX_KEY_EXCHANGE_URL`) for a
   personal Alex API key (starting immediately on zero-friction `alex-free` / `alex`).
2. Direct token onboarding (`--api-key` or interactive browser-assisted paste from
   `https://llm.automagik.si`) so users can launch right away even in headless/SSH terminals or
   before a dedicated public OIDC client_id is activated.
"""

from __future__ import annotations

import base64
import hashlib
import html
import http.server
import json
import os
import secrets
import threading
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .config import (
    DEFAULT_CLIENT_ID,
    DEFAULT_DISCOVERY_URL,
    DEFAULT_KEY_EXCHANGE_URL,
    DEFAULT_PORTAL_URL,
)

USER_AGENT = "alex-cli/0.1 (+https://github.com/automagik-si/alexandria)"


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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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


@dataclass
class OidcLoginResult:
    access_token: str
    refresh_token: str
    id_token: str
    subject: str
    email: str
    name: str
    picture: str
    api_key: str
    key_source: str
    issued_at: str


def run_browser_pkce_login(
    *,
    client_id: str = DEFAULT_CLIENT_ID,
    discovery_url: str = DEFAULT_DISCOVERY_URL,
    key_exchange_url: str | None = None,
    open_browser: bool = True,
    timeout_s: float = 180.0,
    create_account: bool = False,
) -> OidcLoginResult:
    """Run Automagik ID OAuth2 + PKCE S256 login on an ephemeral localhost callback."""
    oidc = discover_oidc(discovery_url)
    pkce = generate_pkce()
    state = secrets.token_urlsafe(24)

    result_box: dict[str, str] = {}
    done = threading.Event()

    class CallbackHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/callback":
                self.send_response(404)
                self.end_headers()
                return
            qs = urllib.parse.parse_qs(parsed.query)
            if "error" in qs:
                result_box["error"] = qs.get("error_description", qs["error"])[0]
                body = (
                    "<html><body style='font-family:system-ui;background:#F7F5EF;color:#15261D;padding:40px'>"
                    "<h2>Automagik ID sign-in did not complete</h2>"
                    f"<p>{html.escape(result_box['error'])}</p>"
                    "<p>You can close this tab and return to your terminal.</p></body></html>"
                )
            elif qs.get("state", [""])[0] != state:
                result_box["error"] = "OAuth state mismatch"
                body = "<html><body><h2>State mismatch</h2></body></html>"
            else:
                result_box["code"] = qs.get("code", [""])[0]
                body = (
                    "<html><body style='font-family:system-ui;background:#F7F5EF;color:#15261D;padding:40px'>"
                    "<h2 style='color:#2E6B4B'>Welcome to Alex (Alexandria)</h2>"
                    "<p>Automagik ID sign-in succeeded. You can close this tab and return to your terminal.</p>"
                    "</body></html>"
                )
            raw = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            done.set()

    server = http.server.HTTPServer(("127.0.0.1", 0), CallbackHandler)
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/callback"

    auth_url = build_authorize_url(
        oidc["authorization_endpoint"],
        client_id=client_id,
        redirect_uri=redirect_uri,
        pkce=pkce,
        state=state,
        prompt="create" if create_account else None,
    )

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        print(f"\nOpening Automagik ID sign-in in your browser:\n  {auth_url}\n")
        if open_browser:
            webbrowser.open(auth_url)
        if not done.wait(timeout=timeout_s):
            raise RuntimeError("Timed out waiting for Automagik ID browser callback.")
    finally:
        server.shutdown()
        server.server_close()

    if "error" in result_box:
        raise RuntimeError(f"Automagik ID returned an error: {result_box['error']}")
    code = result_box.get("code", "")
    if not code:
        raise RuntimeError("Automagik ID callback did not include an authorization code.")

    token_status, token_payload = http_json(
        oidc["token_endpoint"],
        method="POST",
        form_body={
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": pkce.verifier,
        },
    )
    if token_status != 200 or "access_token" not in token_payload:
        raise RuntimeError(f"Token exchange failed ({token_status}): {token_payload}")

    access_token = str(token_payload.get("access_token", ""))
    refresh_token = str(token_payload.get("refresh_token", ""))
    id_token = str(token_payload.get("id_token", ""))

    # Fetch basic identity claims (minimal: sub, name, picture, email if present)
    subject, email, name, picture = "", "", "", ""
    userinfo_url = oidc.get("userinfo_endpoint")
    if userinfo_url and access_token:
        ui_status, ui = http_json(userinfo_url, headers={"Authorization": f"Bearer {access_token}"})
        if ui_status == 200:
            subject = str(ui.get("sub", ""))
            email = str(ui.get("email", ""))
            name = str(ui.get("name", "") or ui.get("given_name", ""))
            picture = str(ui.get("picture", ""))

    # Exchange Automagik ID token for a personal Alex virtual API key when gateway supports it
    exchange_endpoint = key_exchange_url or os.environ.get("ALEX_KEY_EXCHANGE_URL", DEFAULT_KEY_EXCHANGE_URL)
    api_key = ""
    key_source = "automagik_id_oidc"
    if exchange_endpoint and access_token:
        ex_status, ex_payload = http_json(
            exchange_endpoint,
            method="POST",
            headers={"Authorization": f"Bearer {access_token}"},
            json_body={"client": "alex-cli", "default_tier": "alex-free"},
        )
        if ex_status in (200, 201):
            candidate = str(ex_payload.get("api_key") or ex_payload.get("key") or ex_payload.get("token") or "")
            if candidate:
                api_key = candidate
                key_source = "automagik_id_key_exchange"

    if not api_key:
        # Use Automagik ID bearer token directly when gateway accepts OIDC JWT, or prompt user for key
        api_key = access_token

    return OidcLoginResult(
        access_token=access_token,
        refresh_token=refresh_token,
        id_token=id_token,
        subject=subject,
        email=email,
        name=name,
        picture=picture,
        api_key=api_key,
        key_source=key_source,
        issued_at=datetime.now(timezone.utc).isoformat(),
    )


def portal_token_instructions(portal_url: str = DEFAULT_PORTAL_URL) -> str:
    return (
        f"Sign in with Automagik ID at {portal_url} (SSO via https://id.automagik.si) "
        "to view or create your personal Alex API key, then pass it to:\n"
        "  alex login --api-key <your-alex-key>"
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
