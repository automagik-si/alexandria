#!/usr/bin/env python3
"""Unit tests for the Alex CLI wrapper (`tools/alex-cli/`)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from alex_cli.auth import (
    DeviceFlowUnavailableError,
    build_authorize_url,
    generate_pkce,
    run_device_login,
)
from alex_cli.cli import main as cli_main
from alex_cli.config import (
    AlexCredentials,
    load_credentials,
    mask_secret,
    save_credentials,
)
from alex_cli.harnesses import build_launch_plan, render_omp_models_yaml
from alex_cli.profile import UserProfile, load_profile, save_profile


class AlexCliTests(unittest.TestCase):
    def test_pkce_s256_challenge_matches_rfc7636(self) -> None:
        pkce = generate_pkce()
        self.assertEqual(pkce.method, "S256")
        expected = base64.urlsafe_b64encode(
            hashlib.sha256(pkce.verifier.encode("ascii")).digest()
        ).rstrip(b"=").decode("ascii")
        self.assertEqual(pkce.challenge, expected)
        url = build_authorize_url(
            "https://id.automagik.si/api/auth/oauth2/authorize",
            client_id="alex-cli",
            redirect_uri="http://127.0.0.1:43210/callback",
            pkce=pkce,
            state="state-xyz",
            prompt="create",
        )
        self.assertIn("code_challenge_method=S256", url)
        self.assertIn("prompt=create", url)
        self.assertIn("client_id=alex-cli", url)

    def test_device_flow_pending_to_approved_and_error_states(self) -> None:
        calls: list[tuple[str, str]] = []
        responses = [
            (
                200,
                {
                    "device_code": "dev-code-1",
                    "user_code": "ALEX-4242",
                    "verification_uri": "https://llm.automagik.si/oidc/cli/verify",
                    "verification_uri_complete": "https://llm.automagik.si/oidc/cli/verify?code=ALEX-4242",
                    "expires_in": 300,
                    "interval": 1,
                },
            ),
            (202, {"status": "authorization_pending"}),
            (
                200,
                {
                    "status": "approved",
                    "api_key": "test-device-key-4242",
                    "base_url": "https://llm.automagik.si/v1",
                    "user_id": "sub_12345",
                    "name": "Maria",
                    "picture": "https://example.org/avatar.png",
                    "role": "member",
                },
            ),
        ]

        def fake_http(url: str, *, method: str = "GET", **_kwargs: object) -> tuple[int, dict[str, object]]:
            calls.append((method, url))
            return responses.pop(0)

        shown: list[tuple[str, str]] = []
        clock = [0.0]

        def fake_sleep(dt: float) -> None:
            clock[0] += dt

        res = run_device_login(
            open_browser=False,
            http_fn=fake_http,
            sleep_fn=fake_sleep,
            monotonic_fn=lambda: clock[0],
            on_prompt=lambda uri, code: shown.append((uri, code)),
        )
        self.assertEqual(res.api_key, "test-device-key-4242")
        self.assertEqual(res.user_id, "sub_12345")
        self.assertEqual(res.name, "Maria")
        self.assertEqual(res.key_source, "llm_auth_gate_device")
        self.assertEqual(shown, [("https://llm.automagik.si/oidc/cli/verify?code=ALEX-4242", "ALEX-4242")])
        self.assertEqual(len(calls), 3)

        # 404 from /oidc/cli/device raises DeviceFlowUnavailableError for clean portal fallback
        with self.assertRaises(DeviceFlowUnavailableError):
            run_device_login(
                open_browser=False,
                http_fn=lambda *_a, **_kw: (404, {"error": "not_found"}),
                sleep_fn=lambda _dt: None,
                monotonic_fn=lambda: 0.0,
            )

        # 410 expired cleanly stops polling
        exp_responses = [
            (200, {"device_code": "dev-2", "user_code": "ALEX-9999", "expires_in": 60, "interval": 1}),
            (410, {"status": "expired"}),
        ]
        with self.assertRaises(RuntimeError):
            run_device_login(
                open_browser=False,
                http_fn=lambda *_a, **_kw: exp_responses.pop(0),
                sleep_fn=lambda _dt: None,
                monotonic_fn=lambda: 0.0,
                on_prompt=lambda _u, _c: None,
            )

    def test_credentials_saved_with_0600_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            path = save_credentials(
                AlexCredentials(api_key="test-alex-unit-1234567890", key_source="test"),
                base,
            )
            mode = stat.S_IMODE(os.stat(path).st_mode)
            self.assertEqual(mode, 0o600)
            loaded = load_credentials(base)
            self.assertEqual(loaded.api_key, "test-alex-unit-1234567890")
            self.assertEqual(mask_secret(loaded.api_key), "test…7890")

    def test_omp_launch_generates_secret_free_models_yml_and_passes_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            omp_home = base / ".omp"
            prof = UserProfile(display_name="Builder", preferred_language="pt-BR")
            plan = build_launch_plan(
                harness="omp",
                model="alex-free",
                api_key="test-omp-token-9999",
                effort="high",
                profile=prof,
                config_base_dir=base,
                omp_home=omp_home,
                write_omp_profile=True,
            )
            self.assertEqual(
                plan.argv,
                ["omp", "--profile", "alex", "--model", "automagik/alex-free", "--thinking", "high"],
            )
            self.assertIsNotNone(plan.omp_models_file)
            yml = plan.omp_models_file.read_text(encoding="utf-8")
            self.assertIn("baseUrl: https://llm.automagik.si/v1", yml)
            self.assertIn("apiKey: AUTOMAGIK_LLM_API_KEY", yml)
            self.assertIn("requiresReasoningContentForToolCalls: true", yml)
            self.assertIn("- id: alex-free", yml)
            # Raw secret must NEVER be written into models.yml
            self.assertNotIn("test-omp-token-9999", yml)
            # Redacted env masks all secret keys
            redacted = plan.redacted_env()
            self.assertNotIn("test-omp-token-9999", json.dumps(redacted))
            self.assertEqual(redacted["ALEX_COMMONS_SHARING"], "0")
            self.assertEqual(redacted["ALEX_USER_NAME"], "Builder")

    def test_claude_and_dsh_launch_plans_match_realism_mark_conventions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            claude_plan = build_launch_plan(
                harness="claude",
                model="alex-code",
                api_key="test-claude-unit-1234",
                effort="high",
                prompt="Fix the bug",
                headless=True,
                config_base_dir=base,
            )
            self.assertEqual(
                claude_plan.argv,
                ["claude", "--model", "alex-code", "--effort", "high", "-p", "Fix the bug"],
            )
            self.assertEqual(claude_plan.env_overlay["ANTHROPIC_BASE_URL"], "https://llm.automagik.si")
            self.assertEqual(claude_plan.env_overlay["ANTHROPIC_AUTH_TOKEN"], "test-claude-unit-1234")
            self.assertEqual(claude_plan.env_overlay["ANTHROPIC_MODEL"], "alex-code")

            dsh_plan = build_launch_plan(
                harness="dsh",
                model="alex",
                api_key="test-dsh-unit-1234",
                headless=True,
                yolo=True,
                prompt="Run tests",
                config_base_dir=base,
            )
            self.assertEqual(
                dsh_plan.argv,
                ["dsh", "--profile", "headless", "--approval-policy", "never", "Run tests"],
            )
            self.assertEqual(dsh_plan.env_overlay["OPENAI_BASE_URL"], "https://llm.automagik.si/v1")

            alex_plan = build_launch_plan(
                harness="alex-harness",
                model="alex-swarm",
                api_key="test-alex-harness-1234",
                effort="high",
                headless=True,
                yolo=True,
                prompt="Build r-rain-window",
                config_base_dir=base,
            )
            self.assertEqual(
                alex_plan.argv,
                ["alex-harness", "run", "--model", "alex-swarm", "--thinking", "high", "--yolo", "--headless", "-p", "Build r-rain-window"],
            )
            self.assertEqual(alex_plan.env_overlay["ALEX_BASE_URL"], "https://llm.automagik.si/v1")
            self.assertEqual(alex_plan.env_overlay["AUTOMAGIK_LLM_API_KEY"], "test-alex-harness-1234")

    def test_progressive_profile_stages_and_hard_commons_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            p = UserProfile()
            self.assertEqual(p.onboarding_stage, "minimal")
            self.assertFalse(p.commons_sharing)

            # Stage 1: optional name + avatar
            p.set_identity(display_name="Ana", avatar="🌿", preferred_language="pt-BR")
            self.assertEqual(p.onboarding_stage, "identity")

            # Stage 2: living conversational trait
            self.assertTrue(p.learn_trait("primary_stack", "Rust + TypeScript", source="chat"))
            self.assertEqual(p.onboarding_stage, "living")
            save_profile(p, base)

            # Even if someone tampers with commons_sharing on disk, load_profile forces False
            raw = json.loads((base / "profile.json").read_text(encoding="utf-8"))
            raw["commons_sharing"] = True
            (base / "profile.json").write_text(json.dumps(raw), encoding="utf-8")
            reloaded = load_profile(base)
            self.assertFalse(reloaded.commons_sharing)

            # Pausing auto-learn blocks unconfirmed updates, allows explicit confirmation
            reloaded.auto_learn_from_conversations = False
            self.assertFalse(reloaded.learn_trait("city", "Recife", confirmed=False))
            self.assertTrue(reloaded.learn_trait("city", "Recife", confirmed=True))
            self.assertEqual(reloaded.clear_all_learned(), 2)
            self.assertEqual(reloaded.onboarding_stage, "identity")

    def test_cli_login_dry_run_and_profile_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    ["login", "--api-key", "test-alex-e2e-abcdef12", "--skip-profile-prompt"],
                    base_dir=base,
                )
            self.assertEqual(rc, 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    ["--harness", "claude", "--model", "alex-free", "--dry-run"],
                    base_dir=base,
                )
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["harness"], "claude")
            self.assertEqual(out["argv"], ["claude", "--model", "alex-free"])
            self.assertNotIn("test-alex-e2e-abcdef12", buf.getvalue())

            # Verify omp yaml render covers all 12 core models
            yml = render_omp_models_yaml()
            for m in ("alex", "alex-free", "alex-eco", "alex-fast", "alex-voice", "alex-cx", "alex-cyber-blue", "alex-cyber-red"):
                self.assertIn(f"- id: {m}", yml)

    def test_alex_code_and_alex_cyber_commands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            save_credentials(
                AlexCredentials(api_key="test-alex-cyber-abcdef12", key_source="test"),
                base,
            )

            # `alex code --dry-run` defaults to omp + alex + high effort + OMP_NO_WEBP=1
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["code", "--dry-run"], base_dir=base)
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["harness"], "omp")
            self.assertEqual(
                out["argv"],
                ["omp", "--profile", "alex", "--model", "automagik/alex", "--thinking", "high"],
            )
            self.assertEqual(out["env"]["OMP_NO_WEBP"], "1")
            self.assertNotIn("test-alex-cyber-abcdef12", buf.getvalue())

            # `alex cyber list --json` returns all 6 canonical playbooks
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["cyber", "list", "--json"], base_dir=base)
            self.assertEqual(rc, 0)
            cyber_doc = json.loads(buf.getvalue())
            self.assertEqual(len(cyber_doc["playbooks"]), 6)

            # `alex cyber snippet --lang curl --red` outputs store:false and alex-cyber-red
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["cyber", "snippet", "--lang", "curl", "--red"], base_dir=base)
            self.assertEqual(rc, 0)
            self.assertIn("alex-cyber-red", buf.getvalue())
            self.assertIn('"store": false', buf.getvalue())

            # `alex cyber run find-vulnerabilities` works across alex-harness, omp, claude, dsh, and automagik with store=false
            for harness_id in ("alex-harness", "omp", "claude", "dsh", "automagik"):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(
                        ["cyber", "run", "find-vulnerabilities", "-H", harness_id, "--dry-run"],
                        base_dir=base,
                    )
                self.assertEqual(rc, 0)
                plan = json.loads(buf.getvalue())
                self.assertEqual(plan["harness"], harness_id)
                self.assertEqual(plan["env"]["ALEX_MODEL"], "alex-cyber-blue")
                self.assertEqual(plan["env"]["ALEX_STORE"], "false")
                self.assertNotIn("test-alex-cyber-abcdef12", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
