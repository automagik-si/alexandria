"""Progressive, user-owned profile for Alex (strictly private — NEVER shared to Commons).

Onboarding philosophy:
  Stage 0 ("minimal")  — Ask for nothing beyond Automagik ID login. Immediate working token.
  Stage 1 ("identity") — Optional display name, avatar (URL or emoji), preferred language.
  Stage 2 ("living")   — As you talk naturally with Alex via Automagik, Alex can record helpful
                         context you voluntarily share (role, stack, timezone, tone) with full
                         transparency: every learned trait records its timestamp and source,
                         can be edited or deleted anytime, and can be paused with `auto_learn=False`.

Hard Privacy Invariant:
  `commons_sharing` is permanently `False` ("No; never shared"). Profile data belongs exclusively
  to the user's private local config and/or their own Automagik ID account.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import _write_json_secure, config_dir


@dataclass
class LearnedTrait:
    key: str
    value: str
    learned_at: str
    source: str = "conversation"
    confirmed_by_user: bool = False


@dataclass
class UserProfile:
    schema_version: str = "1.0"
    onboarding_stage: str = "minimal"  # minimal -> identity -> living
    subject: str = ""
    display_name: str = ""
    avatar: str = ""
    preferred_language: str = ""
    auto_learn_from_conversations: bool = True
    commons_sharing: bool = False  # Permanent invariant: NEVER shared to Commons
    traits: dict[str, dict[str, Any]] = field(default_factory=dict)
    updated_at: str = ""

    def recompute_stage(self) -> str:
        if self.traits:
            self.onboarding_stage = "living"
        elif self.display_name or self.avatar:
            self.onboarding_stage = "identity"
        else:
            self.onboarding_stage = "minimal"
        return self.onboarding_stage

    def set_identity(
        self,
        *,
        display_name: str | None = None,
        avatar: str | None = None,
        preferred_language: str | None = None,
    ) -> None:
        if display_name is not None:
            self.display_name = display_name.strip()
        if avatar is not None:
            self.avatar = avatar.strip()
        if preferred_language is not None:
            self.preferred_language = preferred_language.strip()
        self.commons_sharing = False
        self.recompute_stage()
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def learn_trait(
        self,
        key: str,
        value: str,
        *,
        source: str = "conversation",
        confirmed: bool = False,
    ) -> bool:
        """Record a conversational profile detail only when auto-learning is enabled (or explicitly confirmed)."""
        if not self.auto_learn_from_conversations and not confirmed:
            return False
        norm_key = key.strip().lower().replace(" ", "_")
        if not norm_key or not value.strip():
            raise ValueError("Trait key and value must be non-empty.")
        now = datetime.now(timezone.utc).isoformat()
        trait = LearnedTrait(
            key=norm_key,
            value=value.strip(),
            learned_at=now,
            source=source.strip() or "conversation",
            confirmed_by_user=confirmed,
        )
        self.traits[norm_key] = asdict(trait)
        self.commons_sharing = False
        self.recompute_stage()
        self.updated_at = now
        return True

    def forget_trait(self, key: str) -> bool:
        norm_key = key.strip().lower().replace(" ", "_")
        if norm_key in self.traits:
            del self.traits[norm_key]
            self.recompute_stage()
            self.updated_at = datetime.now(timezone.utc).isoformat()
            return True
        return False

    def clear_all_learned(self) -> int:
        count = len(self.traits)
        self.traits.clear()
        self.recompute_stage()
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return count

    def to_dict(self) -> dict[str, Any]:
        self.commons_sharing = False
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UserProfile":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        prof = cls(**known)
        prof.commons_sharing = False
        prof.recompute_stage()
        return prof


def load_profile(base_dir: Path | None = None) -> UserProfile:
    path = (base_dir or config_dir()) / "profile.json"
    if not path.is_file():
        return UserProfile()
    try:
        return UserProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, TypeError):
        return UserProfile()


def save_profile(profile: UserProfile, base_dir: Path | None = None) -> Path:
    profile.commons_sharing = False
    path = (base_dir or config_dir()) / "profile.json"
    _write_json_secure(path, profile.to_dict(), private=True)
    return path


def profile_path(base_dir: Path | None = None) -> Path:
    return (base_dir or config_dir()) / "profile.json"


def summarize_profile_for_env(profile: UserProfile) -> dict[str, str]:
    """Return safe environment hints for downstream harnesses (never leaking Commons consent)."""
    env: dict[str, str] = {
        "ALEX_PROFILE_STAGE": profile.onboarding_stage,
        "ALEX_PROFILE_AUTO_LEARN": "1" if profile.auto_learn_from_conversations else "0",
        "ALEX_COMMONS_SHARING": "0",
    }
    if profile.display_name:
        env["ALEX_USER_NAME"] = profile.display_name
    if profile.preferred_language:
        env["ALEX_USER_LANG"] = profile.preferred_language
    if profile.avatar:
        env["ALEX_USER_AVATAR"] = profile.avatar
    return env
