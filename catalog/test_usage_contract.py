#!/usr/bin/env python3
"""Unit tests for the RFC-0018 `GET /v1/alex/me/usage` contract (`alex.usage.v1`).

Covers the canonical schema, committed private `capped_metered` sample fixture, valid
opt-in / verified-retirement variants, and negative fail-closed tests for every hard invariant.
"""

from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path

CATALOG_DIR = Path(__file__).resolve().parent
if str(CATALOG_DIR) not in sys.path:
    sys.path.insert(0, str(CATALOG_DIR))

import validate_usage_contract as vuc  # noqa: E402


class UsageContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = vuc.load_strict_json(vuc.DEFAULT_SCHEMA_PATH)
        self.sample = vuc.load_strict_json(vuc.DEFAULT_FIXTURE_PATH)

    def test_live_schema_and_sample_fixture_pass_validation(self) -> None:
        self.assertEqual(vuc.validate_schema_document(self.schema), [])
        self.assertEqual(vuc.validate_usage_payload(self.sample), [])
        self.assertEqual(vuc.main(["--check"]), 0)

    def test_valid_commons_opt_in_and_cap_exhaustion_and_verified_retirement_variants(self) -> None:
        # 1. Valid commons_opt_in with verified usefulness & 50% capped dividend + cap hit clamping remaining to 0
        opt_in = copy.deepcopy(self.sample)
        opt_in["plan"]["privacy_lane"] = "commons_opt_in"
        opt_in["plan"]["scheduling"] = "paused"
        opt_in["spending"]["monthly_cap_minor"] = 2500
        opt_in["spending"]["used_minor"] = 2450
        opt_in["spending"]["reserved_inflight_minor"] = 150
        opt_in["spending"]["remaining_minor"] = 0  # max(0, 2500 - 2450 - 150) == 0
        opt_in["commons"]["lane_enabled"] = True
        opt_in["commons"]["consent_version"] = "commons-v1-2026-12"
        opt_in["commons"]["dividend_status"] = "enrolled_accruing"
        opt_in["commons"]["verified_usefulness_units"] = 7
        opt_in["commons"]["estimated_dividend_credit_minor"] = 1225  # exact 50% of 2450
        self.assertEqual(vuc.validate_usage_payload(opt_in), [])

        # 2. Valid verified retirement receipt variant
        verified = copy.deepcopy(self.sample)
        verified["sustainability"]["retirement_status"] = "verified_retirement_receipt_published"
        verified["sustainability"]["retired_gco2e"] = 29.601
        verified["sustainability"]["retirement_receipt_url"] = (
            "https://registry.example.org/retirements/alexandria-2026-12-001"
        )
        verified["cost_breakdown_minor"]["carbon_removal_minor"] = 50
        verified["cost_breakdown_minor"]["compute_minor"] = 2400
        self.assertEqual(vuc.validate_usage_payload(verified), [])

    def test_rejects_non_integer_bool_and_negative_money_fields(self) -> None:
        for field, bad_val in (
            ("monthly_cap_minor", 100.5),
            ("used_minor", True),
            ("reserved_inflight_minor", -1),
            ("prepaid_balance_minor", False),
            ("settlement_threshold_minor", "3862"),
        ):
            bad = copy.deepcopy(self.sample)
            bad["spending"][field] = bad_val
            errors = vuc.validate_usage_payload(bad)
            self.assertTrue(errors, f"Expected failure for spending.{field}={bad_val!r}")

        bad_breakdown = copy.deepcopy(self.sample)
        bad_breakdown["cost_breakdown_minor"]["compute_minor"] = 2450.0
        self.assertTrue(vuc.validate_usage_payload(bad_breakdown))

    def test_rejects_invalid_used_pico_usd_strings(self) -> None:
        for bad_pico in (4250000000000, "-1", "01", "12.34", "1e12", "", " 42", "abc", None):
            bad = copy.deepcopy(self.sample)
            bad["spending"]["used_pico_usd"] = bad_pico
            errors = vuc.validate_usage_payload(bad)
            self.assertTrue(
                any("used_pico_usd" in e for e in errors),
                f"Expected used_pico_usd rejection for {bad_pico!r}, got {errors}",
            )

        # Canonical "0" is valid
        zero_pico = copy.deepcopy(self.sample)
        zero_pico["spending"]["used_pico_usd"] = "0"
        self.assertEqual(vuc.validate_usage_payload(zero_pico), [])

    def test_rejects_remaining_minor_reconciliation_mismatch(self) -> None:
        bad = copy.deepcopy(self.sample)
        bad["spending"]["remaining_minor"] = 7401  # expected 7400
        errors = vuc.validate_usage_payload(bad)
        self.assertTrue(any("remaining_minor" in e for e in errors), errors)

        # Overshoot beyond cap must clamp remaining_minor to 0, never leave nonzero
        bad_overshoot = copy.deepcopy(self.sample)
        bad_overshoot["spending"]["monthly_cap_minor"] = 2000
        bad_overshoot["spending"]["remaining_minor"] = 1
        errors2 = vuc.validate_usage_payload(bad_overshoot)
        self.assertTrue(any("remaining_minor" in e for e in errors2), errors2)

    def test_rejects_cost_breakdown_sum_and_spending_used_mismatch(self) -> None:
        # Parts sum != total_minor
        bad_parts = copy.deepcopy(self.sample)
        bad_parts["cost_breakdown_minor"]["taxes_minor"] = 1
        errors = vuc.validate_usage_payload(bad_parts)
        self.assertTrue(any("sum of parts" in e for e in errors), errors)

        # total_minor != spending.used_minor
        bad_total = copy.deepcopy(self.sample)
        bad_total["cost_breakdown_minor"]["compute_minor"] = 2400
        bad_total["cost_breakdown_minor"]["total_minor"] = 2400
        errors2 = vuc.validate_usage_payload(bad_total)
        self.assertTrue(any("total_minor" in e and "used_minor" in e for e in errors2), errors2)

    def test_rejects_private_lane_or_arca_pod_with_commons_enabled(self) -> None:
        bad_priv = copy.deepcopy(self.sample)
        bad_priv["plan"]["privacy_lane"] = "private"
        bad_priv["commons"]["lane_enabled"] = True
        errors = vuc.validate_usage_payload(bad_priv)
        self.assertTrue(any("privacy_lane='private' forbids commons.lane_enabled=true" in e for e in errors), errors)

        bad_pod = copy.deepcopy(self.sample)
        bad_pod["plan"]["execution_boundary"] = "arca_isolated_pod"
        bad_pod["plan"]["privacy_lane"] = "commons_opt_in"
        bad_pod["commons"]["lane_enabled"] = True
        bad_pod["commons"]["consent_version"] = "commons-v1-2026-12"
        bad_pod["commons"]["dividend_status"] = "enrolled_zero_surplus"
        errors2 = vuc.validate_usage_payload(bad_pod)
        self.assertTrue(any("arca_isolated_pod" in e for e in errors2), errors2)

    def test_rejects_commons_dividend_exceeding_cap_and_non_text_only(self) -> None:
        bad_div = copy.deepcopy(self.sample)
        bad_div["plan"]["privacy_lane"] = "commons_opt_in"
        bad_div["commons"]["lane_enabled"] = True
        bad_div["commons"]["consent_version"] = "commons-v1-2026-12"
        bad_div["commons"]["dividend_status"] = "enrolled_accruing"
        bad_div["commons"]["estimated_dividend_credit_minor"] = 1226  # > 2450 // 2 == 1225
        errors = vuc.validate_usage_payload(bad_div)
        self.assertTrue(any("50% cap" in e for e in errors), errors)

        bad_text_only = copy.deepcopy(self.sample)
        bad_text_only["commons"]["text_reviewed_only"] = False
        errors2 = vuc.validate_usage_payload(bad_text_only)
        self.assertTrue(any("text_reviewed_only" in e for e in errors2), errors2)

    def test_rejects_visionless_modality_access(self) -> None:
        bad = copy.deepcopy(self.sample)
        bad["plan"]["modality_access"] = "text"
        errors = vuc.validate_usage_payload(bad)
        self.assertTrue(any("modality_access" in e for e in errors), errors)

    def test_rejects_energy_wh_total_mismatch_and_non_finite_values(self) -> None:
        # Within 1e-6 tolerance passes
        within_eps = copy.deepcopy(self.sample)
        within_eps["sustainability"]["energy_wh"]["total"] = 143.0 + 5e-7
        self.assertEqual(vuc.validate_usage_payload(within_eps), [])

        # Beyond 1e-6 tolerance fails closed
        bad_sum = copy.deepcopy(self.sample)
        bad_sum["sustainability"]["energy_wh"]["total"] = 143.0 + 2e-6
        errors = vuc.validate_usage_payload(bad_sum)
        self.assertTrue(any("energy_wh.total" in e for e in errors), errors)

        # Non-finite float rejected
        bad_nan = copy.deepcopy(self.sample)
        bad_nan["sustainability"]["energy_wh"]["estimated"] = math.nan
        self.assertTrue(vuc.validate_usage_payload(bad_nan))

    def test_rejects_ghg_target_only_with_nonzero_retired_or_receipt_or_billed_carbon(self) -> None:
        bad_retired = copy.deepcopy(self.sample)
        bad_retired["sustainability"]["retired_gco2e"] = 0.001
        errors1 = vuc.validate_usage_payload(bad_retired)
        self.assertTrue(any("retired_gco2e == 0" in e for e in errors1), errors1)

        bad_url = copy.deepcopy(self.sample)
        bad_url["sustainability"]["retirement_receipt_url"] = "https://registry.example.org/r/1"
        errors2 = vuc.validate_usage_payload(bad_url)
        self.assertTrue(any("retirement_receipt_url=null" in e for e in errors2), errors2)

        bad_billed = copy.deepcopy(self.sample)
        bad_billed["cost_breakdown_minor"]["carbon_removal_minor"] = 10
        bad_billed["cost_breakdown_minor"]["compute_minor"] = 2440
        errors3 = vuc.validate_usage_payload(bad_billed)
        self.assertTrue(any("carbon_removal_minor must be 0" in e for e in errors3), errors3)

        bad_verified = copy.deepcopy(self.sample)
        bad_verified["sustainability"]["retirement_status"] = "verified_retirement_receipt_published"
        bad_verified["sustainability"]["retired_gco2e"] = 0.0
        bad_verified["sustainability"]["retirement_receipt_url"] = "http://insecure.example.org/r/1"
        errors4 = vuc.validate_usage_payload(bad_verified)
        self.assertTrue(any("retired_gco2e > 0" in e for e in errors4), errors4)
        self.assertTrue(any("https://" in e for e in errors4), errors4)

    def test_rejects_assistant_direct_mutation_or_conversational_yes_or_non_503(self) -> None:
        bad_mut = copy.deepcopy(self.sample)
        bad_mut["assistant_capabilities"]["direct_mutation_permitted"] = True
        errors1 = vuc.validate_usage_payload(bad_mut)
        self.assertTrue(any("direct_mutation_permitted" in e for e in errors1), errors1)

        bad_yes = copy.deepcopy(self.sample)
        bad_yes["assistant_capabilities"]["conversational_yes_permitted"] = True
        errors2 = vuc.validate_usage_payload(bad_yes)
        self.assertTrue(any("conversational_yes_permitted" in e for e in errors2), errors2)

        bad_mech = copy.deepcopy(self.sample)
        bad_mech["assistant_capabilities"]["confirmation_mechanism"] = "chat_reply"
        errors3 = vuc.validate_usage_payload(bad_mech)
        self.assertTrue(any("confirmation_mechanism" in e for e in errors3), errors3)

        bad_code = copy.deepcopy(self.sample)
        bad_code["assistant_capabilities"]["fail_closed_http_status"] = 200
        errors4 = vuc.validate_usage_payload(bad_code)
        self.assertTrue(any("fail_closed_http_status" in e for e in errors4), errors4)

    def test_rejects_unknown_extra_keys_and_invalid_period_order(self) -> None:
        bad_extra = copy.deepcopy(self.sample)
        bad_extra["unexpected_field"] = "leak"
        errors1 = vuc.validate_usage_payload(bad_extra)
        self.assertTrue(any("unexpected extra keys" in e for e in errors1), errors1)

        bad_period = copy.deepcopy(self.sample)
        bad_period["period"]["start_utc"] = "2027-01-01T00:00:00Z"
        bad_period["period"]["end_utc"] = "2026-12-01T00:00:00Z"
        errors2 = vuc.validate_usage_payload(bad_period)
        self.assertTrue(any("start_utc must be strictly earlier than end_utc" in e for e in errors2), errors2)


if __name__ == "__main__":
    unittest.main()
