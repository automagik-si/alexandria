"""Unit tests for scripts/privacy-check.py using synthetic tokens only."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent / "privacy-check.py"


def _load_privacy_check():
    spec = importlib.util.spec_from_file_location("privacy_check", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


privacy_check = _load_privacy_check()


class TestPrivacyCheck(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.synthetic_word = "synthvault"
        self.synthetic_blocklist = {
            privacy_check._digest(self.synthetic_word): "private_tenant_id",
        }

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _scan_text(self, content: str, filename: str = "sample.md") -> list[str]:
        target = self.root / filename
        target.write_text(content, encoding="utf-8")
        with mock.patch.dict(
            privacy_check.HASHED_BLOCKLIST,
            self.synthetic_blocklist,
            clear=True,
        ):
            return privacy_check.scan_file(target, self.root)

    def test_plain_blocked_match(self) -> None:
        findings = self._scan_text("Deploying service for synthvault in production.\n")
        self.assertEqual(len(findings), 1)
        self.assertIn("[private_tenant_id]", findings[0])

    def test_slash_separated_blocked_match(self) -> None:
        findings = self._scan_text("Endpoint path: tenants/synthvault/config\n")
        self.assertEqual(len(findings), 1)
        self.assertIn("[private_tenant_id]", findings[0])

    def test_hyphenated_and_underscored_blocked_match(self) -> None:
        findings = self._scan_text(
            "cluster=alpha-synthvault-prod\n"
            "env=SYNTHVAULT_REGION\n"
        )
        self.assertEqual(len(findings), 2)
        for finding in findings:
            self.assertIn("[private_tenant_id]", finding)

    def test_camelcase_blocked_match(self) -> None:
        findings = self._scan_text(
            "client = synthvaultAdapter()\n"
            "service = mySynthvaultClient()\n"
        )
        self.assertEqual(len(findings), 2)
        for finding in findings:
            self.assertIn("[private_tenant_id]", finding)

    def test_digit_suffixed_blocked_match(self) -> None:
        findings = self._scan_text(
            "node = synthvault102\n"
            "cluster = SYNTHVAULT42\n"
        )
        self.assertEqual(len(findings), 2)
        for finding in findings:
            self.assertIn("[private_tenant_id]", finding)

    def test_clean_file_passes(self) -> None:
        findings = self._scan_text(
            "Public benchmark documentation for Alexandria.\n"
            "No private identifiers appear in this exampleFile123 or foo/bar-alpha.\n"
        )
        self.assertEqual(findings, [])

    def test_synthetic_vm_entitlement_fixture_allowlisted_but_real_vm_key_caught(self) -> None:
        synthetic_fixture_key = "sk-alex-vm-test000000000000000000000000000000000000000"
        self.assertEqual(
            self._scan_text(f'{{"api_key": "{synthetic_fixture_key}"}}\n', filename="fixture.json"),
            [],
        )
        non_allowlisted_vm_key = "sk-alex-vm-" + ("AbCdEf0123456789" * 2) + "abcdefghijk"
        findings = self._scan_text(
            f'{{"api_key": "{non_allowlisted_vm_key}"}}\n', filename="leak.json"
        )
        self.assertEqual(len(findings), 1)
        self.assertIn("[sk_token]", findings[0])


if __name__ == "__main__":
    unittest.main()
