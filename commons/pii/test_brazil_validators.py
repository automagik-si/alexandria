#!/usr/bin/env python3
"""Unit tests for deterministic Brazilian & universal PII validators (`alex-pii`)."""

from __future__ import annotations

import unittest

from brazil_validators import is_valid_cnpj, is_valid_cpf, scrub_text


class BrazilPiiValidatorTests(unittest.TestCase):
    def test_valid_and_invalid_cpf_checksums(self) -> None:
        # Synthetic mathematically valid CPF (52998224725)
        self.assertTrue(is_valid_cpf("529.982.247-25"))
        self.assertTrue(is_valid_cpf("52998224725"))
        # Invalid check digit and repeated digits
        self.assertFalse(is_valid_cpf("529.982.247-26"))
        self.assertFalse(is_valid_cpf("111.111.111-11"))

    def test_valid_and_invalid_cnpj_checksums(self) -> None:
        # Synthetic mathematically valid CNPJ (11.222.333/0001-81)
        self.assertTrue(is_valid_cnpj("11.222.333/0001-81"))
        self.assertTrue(is_valid_cnpj("11222333000181"))
        self.assertFalse(is_valid_cnpj("11.222.333/0001-82"))
        self.assertFalse(is_valid_cnpj("00.000.000/0000-00"))

    def test_scrub_text_redacts_pii_and_emits_zero_raw_pii_manifest(self) -> None:
        sample = (
            "Cliente CPF 529.982.247-25, CNPJ 11.222.333/0001-81, CEP 01310-100, "
            "tel +55 (11) 98765-4321, email pessoa@example.org, "
            "PIX 123e4567-e89b-12d3-a456-426614174000, token sk-testsecret1234567890, "
            "pedido non-cpf 52998224726."
        )
        cleaned, manifest = scrub_text(sample)
        self.assertIn("[REDACTED_CPF]", cleaned)
        self.assertIn("[REDACTED_CNPJ]", cleaned)
        self.assertIn("[REDACTED_CEP]", cleaned)
        self.assertIn("[REDACTED_PHONE]", cleaned)
        self.assertIn("[REDACTED_EMAIL]", cleaned)
        self.assertIn("[REDACTED_UUID]", cleaned)
        self.assertIn("[REDACTED_SECRET]", cleaned)
        # Non-CPF invalid checksum number must NOT be mangled
        self.assertIn("52998224726", cleaned)
        # Manifest must contain zero raw PII
        manifest_str = str(manifest.to_dict())
        for raw in ("529.982.247-25", "11.222.333/0001-81", "01310-100", "pessoa@example.org", "sk-testsecret"):
            self.assertNotIn(raw, manifest_str)
        self.assertEqual(manifest.total_removals, 7)


if __name__ == "__main__":
    unittest.main()
