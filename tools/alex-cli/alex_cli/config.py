"""Local configuration and credential storage for the Alex CLI.

All files live under `~/.config/alex/` (or `$ALEX_CONFIG_DIR`):
- `config.json`      — non-sensitive preferences (default harness, model, base URL)
- `credentials.json` — API token & Automagik ID OIDC tokens (chmod 0600)
- `profile.json`     — progressive, user-owned profile (chmod 0600, NEVER Commons)
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_API_BASE = "https://llm.automagik.si/v1"
DEFAULT_ANTHROPIC_BASE = "https://llm.automagik.si"
DEFAULT_ID_ISSUER = "https://id.automagik.si/api/auth"
DEFAULT_DISCOVERY_URL = "https://id.automagik.si/.well-known/openid-configuration"
DEFAULT_DEVICE_START_URL = "https://llm.automagik.si/oidc/cli/device"
DEFAULT_DEVICE_POLL_URL = "https://llm.automagik.si/oidc/cli/device/poll"
DEFAULT_PORTAL_URL = "https://llm.automagik.si"
DEFAULT_MODEL = "alex"
DEFAULT_CLIENT_ID = "alex-cli"


def config_dir() -> Path:
    override = os.environ.get("ALEX_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "alex"


@dataclass
class AlexConfig:
    api_base: str = DEFAULT_API_BASE
    anthropic_base: str = DEFAULT_ANTHROPIC_BASE
    id_issuer: str = DEFAULT_ID_ISSUER
    client_id: str = DEFAULT_CLIENT_ID
    default_harness: str = ""
    default_model: str = DEFAULT_MODEL
    default_effort: str = ""
    dsh_profile: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlexConfig":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class AlexCredentials:
    api_key: str = ""
    key_source: str = ""
    access_token: str = ""
    refresh_token: str = ""
    id_token: str = ""
    subject: str = ""
    user_id: str = ""
    role: str = ""
    issued_at: str = ""
    expires_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlexCredentials":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def _write_json_secure(path: Path, payload: dict[str, Any], private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if private:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
        os.chmod(tmp, 0o600)
    else:
        tmp.write_text(raw, encoding="utf-8")
    tmp.replace(path)
    if private:
        os.chmod(path, 0o600)


def load_config(base_dir: Path | None = None) -> AlexConfig:
    path = (base_dir or config_dir()) / "config.json"
    if not path.is_file():
        return AlexConfig()
    try:
        return AlexConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, TypeError):
        return AlexConfig()


def save_config(cfg: AlexConfig, base_dir: Path | None = None) -> Path:
    path = (base_dir or config_dir()) / "config.json"
    _write_json_secure(path, cfg.to_dict(), private=False)
    return path


def load_credentials(base_dir: Path | None = None) -> AlexCredentials:
    path = (base_dir or config_dir()) / "credentials.json"
    if not path.is_file():
        return AlexCredentials()
    try:
        return AlexCredentials.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, TypeError):
        return AlexCredentials()


def save_credentials(creds: AlexCredentials, base_dir: Path | None = None) -> Path:
    path = (base_dir or config_dir()) / "credentials.json"
    _write_json_secure(path, creds.to_dict(), private=True)
    return path


def clear_credentials(base_dir: Path | None = None) -> bool:
    path = (base_dir or config_dir()) / "credentials.json"
    if path.is_file():
        path.unlink()
        return True
    return False


def mask_secret(value: str) -> str:
    if not value:
        return "<unset>"
    if len(value) <= 8:
        return "****"
    return f"{value[:4]}…{value[-4:]}"
