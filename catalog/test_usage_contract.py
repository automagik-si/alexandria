#!/usr/bin/env python3
"""Unit tests for the RFC-0018 `GET /v1/alex/me/usage` contract (`alex.usage.v1`).

Covers the live JSON Schema Draft 2020-12 evaluator, committed private `capped_metered`
sample fixture, valid opt-in / verified-retirement variants, and negative fail-closed
tests for every hard financial, privacy, schema, URL, Decimal, and assistant invariant.
"""

from __future__ import annotations

import copy
from decimal import Decimal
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
        self.assertEqual(vuc.validate_against_schema(self.sample, self.schema), [])
        self.assertEqual(vuc.validate_usage_payload(self.sample), [])
        self.assertEqual(vuc.validate_usage_document(self.sample, self.schema), [])
        self.assertEqual(vuc.main(["--check"]), 0)

    def test_valid_commons_opt_in_exact_cap_exhaustion_and_verified_retirement_variants(self) -> None:
        # 1. Valid commons_opt_in with verified usefulness & exact 50% cap + exact cap exhaustion (2450+150==2600)
        opt_in = copy.deepcopy(self.sample)
        opt_in["plan"]["privacy_lane"] = "commons_opt_in"
        opt_in["plan"]["scheduling"] = "paused"
        opt_in["spending"]["monthly_cap_minor"] = 2600
        opt_in["spending"]["used_minor"] = 2450
        opt_in["spending"]["reserved_inflight_minor"] = 150
        opt_in["spending"]["remaining_minor"] = 0
        opt_in["commons"]["lane_enabled"] = True
        opt_in["commons"]["consent_version"] = "commons-v1-2026-12"
        opt_in["commons"]["dividend_status"] = "enrolled_accruing"
        opt_in["commons"]["verified_usefulness_units"] = 7
        opt_in["commons"]["estimated_dividend_credit_minor"] = 1225  # exact 50% of 2450
        self.assertEqual(vuc.validate_usage_document(opt_in, self.schema), [])

        # 2. Valid enrolled_zero_surplus with 0 dividend credit
        zero_surplus = copy.deepcopy(opt_in)
        zero_surplus["commons"]["dividend_status"] = "enrolled_zero_surplus"
        zero_surplus["commons"]["estimated_dividend_credit_minor"] = 0
        self.assertEqual(vuc.validate_usage_document(zero_surplus, self.schema), [])

        # 3. Valid verified retirement receipt variant
        verified = copy.deepcopy(self.sample)
        verified["sustainability"]["retirement_status"] = "verified_retirement_receipt_published"
        verified["sustainability"]["retired_gco2e"] = Decimal("29.601")
        verified["sustainability"]["retirement_receipt_url"] = (
            "https://registry.example.org/retirements/alexandria-2026-12-001"
        )
        verified["cost_breakdown_minor"]["carbon_removal_minor"] = 50
        verified["cost_breakdown_minor"]["compute_minor"] = 2400
        self.assertEqual(vuc.validate_usage_document(verified, self.schema), [])

    def test_rejects_cap_overshoot_even_when_remaining_is_zero(self) -> None:
        overshoot = copy.deepcopy(self.sample)
        overshoot["spending"]["monthly_cap_minor"] = 2500
        overshoot["spending"]["used_minor"] = 2450
        overshoot["spending"]["reserved_inflight_minor"] = 150  # 2600 > 2500!
        overshoot["spending"]["remaining_minor"] = 0
        errors = vuc.validate_usage_payload(overshoot)
        self.assertTrue(any("cap overshoot forbidden" in e for e in errors), errors)

    def test_rejects_remaining_minor_reconciliation_mismatch(self) -> None:
        bad = copy.deepcopy(self.sample)
        bad["spending"]["remaining_minor"] = 7401  # expected 7400
        errors = vuc.validate_usage_payload(bad)
        self.assertTrue(any("remaining_minor" in e for e in errors), errors)

    def test_schema_and_validator_parity_on_commons_and_unfunded_dividends(self) -> None:
        # 1. lane_enabled=true with null consent_version -> rejected by BOTH schema & validator
        bad_null_consent = copy.deepcopy(self.sample)
        bad_null_consent["plan"]["privacy_lane"] = "commons_opt_in"
        bad_null_consent["commons"]["lane_enabled"] = True
        bad_null_consent["commons"]["consent_version"] = None
        bad_null_consent["commons"]["dividend_status"] = "enrolled_zero_surplus"
        self.assertTrue(vuc.validate_against_schema(bad_null_consent, self.schema))
        self.assertTrue(vuc.validate_usage_payload(bad_null_consent))

        # 2. lane_enabled=true with dividend_status=not_enrolled -> rejected by BOTH
        bad_not_enrolled = copy.deepcopy(self.sample)
        bad_not_enrolled["plan"]["privacy_lane"] = "commons_opt_in"
        bad_not_enrolled["commons"]["lane_enabled"] = True
        bad_not_enrolled["commons"]["consent_version"] = "commons-v1-2026-12"
        bad_not_enrolled["commons"]["dividend_status"] = "not_enrolled"
        self.assertTrue(vuc.validate_against_schema(bad_not_enrolled, self.schema))
        self.assertTrue(vuc.validate_usage_payload(bad_not_enrolled))

        # 3. lane_enabled=false with positive dividend or non-not_enrolled status -> rejected by BOTH
        bad_disabled_credit = copy.deepcopy(self.sample)
        bad_disabled_credit["plan"]["privacy_lane"] = "commons_opt_in"
        bad_disabled_credit["commons"]["lane_enabled"] = False
        bad_disabled_credit["commons"]["dividend_status"] = "enrolled_accruing"
        bad_disabled_credit["commons"]["verified_usefulness_units"] = 5
        bad_disabled_credit["commons"]["estimated_dividend_credit_minor"] = 100
        self.assertTrue(vuc.validate_against_schema(bad_disabled_credit, self.schema))
        self.assertTrue(vuc.validate_usage_payload(bad_disabled_credit))

        # 4. dividend_status=enrolled_zero_surplus with positive dividend -> rejected by BOTH
        bad_zero_surplus = copy.deepcopy(self.sample)
        bad_zero_surplus["plan"]["privacy_lane"] = "commons_opt_in"
        bad_zero_surplus["commons"]["lane_enabled"] = True
        bad_zero_surplus["commons"]["consent_version"] = "commons-v1-2026-12"
        bad_zero_surplus["commons"]["dividend_status"] = "enrolled_zero_surplus"
        bad_zero_surplus["commons"]["verified_usefulness_units"] = 5
        bad_zero_surplus["commons"]["estimated_dividend_credit_minor"] = 100
        self.assertTrue(vuc.validate_against_schema(bad_zero_surplus, self.schema))
        self.assertTrue(vuc.validate_usage_payload(bad_zero_surplus))

        # 5. verified_usefulness_units=0 with positive dividend -> rejected by BOTH
        bad_zero_usefulness = copy.deepcopy(self.sample)
        bad_zero_usefulness["plan"]["privacy_lane"] = "commons_opt_in"
        bad_zero_usefulness["commons"]["lane_enabled"] = True
        bad_zero_usefulness["commons"]["consent_version"] = "commons-v1-2026-12"
        bad_zero_usefulness["commons"]["dividend_status"] = "enrolled_accruing"
        bad_zero_usefulness["commons"]["verified_usefulness_units"] = 0
        bad_zero_usefulness["commons"]["estimated_dividend_credit_minor"] = 100
        self.assertTrue(vuc.validate_against_schema(bad_zero_usefulness, self.schema))
        self.assertTrue(vuc.validate_usage_payload(bad_zero_usefulness))

    def test_schema_evaluator_fails_closed_when_schema_mutated(self) -> None:
        # Mutate `minimum` on spending.used_minor above sample's 2450
        mutated_min = copy.deepcopy(self.schema)
        mutated_min["properties"]["spending"]["properties"]["used_minor"]["minimum"] = 99999
        errs_min = vuc.validate_against_schema(self.sample, mutated_min)
        self.assertTrue(any("minimum" in e for e in errs_min), errs_min)

        # Mutate `allOf` if/then rule to forbid sample's currency BRL when private
        mutated_allof = copy.deepcopy(self.schema)
        mutated_allof["allOf"].append(
            {
                "if": {
                    "properties": {"plan": {"properties": {"privacy_lane": {"const": "private"}}}}
                },
                "then": {
                    "properties": {"spending": {"properties": {"currency": {"const": "USD"}}}}
                },
            }
        )
        errs_allof = vuc.validate_against_schema(self.sample, mutated_allof)
        self.assertTrue(any("currency" in e and "USD" in e for e in errs_allof), errs_allof)

        # Unknown keyword anywhere inside nested if/then/else fails closed via recursive pre-pass
        mutated_kw = copy.deepcopy(self.schema)
        mutated_kw["x_unsupported_guard"] = True
        errs_kw = vuc.validate_against_schema(self.sample, mutated_kw)
        self.assertTrue(any("unsupported JSON Schema keyword" in e for e in errs_kw), errs_kw)

        mutated_if_not = copy.deepcopy(self.schema)
        mutated_if_not["allOf"].append(
            {
                "if": {"not": {"const": 0}},
                "then": {"properties": {"account": {"properties": {"state_version": {"minimum": 0}}}}},
            }
        )
        self.assertTrue(
            any("unsupported JSON Schema keyword" in e for e in vuc.validate_schema_document(mutated_if_not))
        )
        self.assertTrue(
            any("unsupported JSON Schema keyword" in e for e in vuc.validate_against_schema(self.sample, mutated_if_not))
        )

        # Exact integer comparisons above 10^100 never silently skip minimum/maximum bounds
        errs_hi = vuc.validate_against_schema(10**120, {"type": "integer", "maximum": 10**110})
        self.assertTrue(any("maximum" in e for e in errs_hi), errs_hi)
        errs_lo = vuc.validate_against_schema(-(10**120), {"type": "integer", "minimum": 0})
        self.assertTrue(any("minimum" in e for e in errs_lo), errs_lo)
        self.assertEqual(
            vuc.validate_against_schema(10**120, {"type": "integer", "minimum": 10**110, "maximum": 10**130}),
            [],
        )

    def test_rejects_invalid_https_retirement_receipt_urls(self) -> None:
        overlong_host = "https://" + ("a" * 60 + ".") * 4 + "example.com/r"  # 255-char host > 253
        bad_urls = (
            "https:///",
            "https://127.1/r",
            "https://0x7f.1/r",
            "https://example.123/r",
            overlong_host,
            "https://xn--lsa.com/r",
            "https://xn--bcher-kva.example.org/r",
            "https://XN--bcher-kva.example.org/r",
            "https://xn--invalid---.com/r",
            "https://sub.xn--foo.example.org/r",
            "https://localhost/r/1",
            "https://sub.localhost/r/1",
            "https://service.local/r/1",
            "https://127.0.0.1/r/1",
            "https://198.51.100.1/r/1",
            "https://user:pass@example.org/r/1",
            "https://registry/r/1",
            "https://registry.example.org:8443/r/1",
            "http://registry.example.org/r/1",
            "https://registry.example.org/r/1\n",
            "https://registry.example.org/r/1\r",
            "https://registry.example.org/r/1\u2028x",
            "https://registry.example.org/r/1 ",
        )
        python_only_host_rejects = {
            overlong_host,
            "https://sub.localhost/r/1",
            "https://service.local/r/1",
        }
        for bad_url in bad_urls:
            cand = copy.deepcopy(self.sample)
            cand["sustainability"]["retirement_status"] = "verified_retirement_receipt_published"
            cand["sustainability"]["retired_gco2e"] = Decimal("29.601")
            cand["sustainability"]["retirement_receipt_url"] = bad_url
            payload_errs = vuc.validate_usage_payload(cand)
            self.assertTrue(
                any("retirement_receipt_url" in e for e in payload_errs),
                f"Expected payload rejection for {bad_url!r}, got {payload_errs}",
            )
            if bad_url not in python_only_host_rejects:
                schema_errs = vuc.validate_against_schema(cand, self.schema)
                self.assertTrue(
                    schema_errs,
                    f"Expected JSON Schema rejection for {bad_url!r}",
                )

        # Canonical ASCII public registry hostname passes both schema and validator
        valid_ascii = copy.deepcopy(self.sample)
        valid_ascii["sustainability"]["retirement_status"] = "verified_retirement_receipt_published"
        valid_ascii["sustainability"]["retired_gco2e"] = Decimal("29.601")
        valid_ascii["sustainability"]["retirement_receipt_url"] = (
            "https://registry.example.org/retirements/alexandria-2026-12-001"
        )
        self.assertEqual(vuc.validate_usage_document(valid_ascii, self.schema), [])

    def test_rejects_trailing_newlines_and_unicode_regex_parity_bypasses(self) -> None:
        cases = (
            (("spending", "used_pico_usd"), "42\n"),
            (("spending", "used_pico_usd"), "\uff14\uff12"),
            (("spending", "currency"), "BRL\n"),
            (("account", "account_id"), "acct_sample_private_001\n"),
            (("period", "period_id"), "2026-12\n"),
            (("period", "period_id"), "\uff12\uff10\uff12\uff16-\uff11\uff12"),
            (("generated_at_utc",), "2026-12-17T15:00:00Z\n"),
            (("generated_at_utc",), "\uff12\uff10\uff12\uff16-\uff11\uff12-\uff11\uff17T\uff11\uff15:\uff10\uff10:\uff10\uff10Z"),
            (("spending", "price_version"), "alex-price-2026-12-12-0000000000\n"),
            (("sustainability", "grid_region"), "BR\n"),
        )
        for path_keys, bad_val in cases:
            cand = copy.deepcopy(self.sample)
            target = cand
            for k in path_keys[:-1]:
                target = target[k]
            target[path_keys[-1]] = bad_val
            self.assertTrue(
                vuc.validate_against_schema(cand, self.schema),
                f"Schema failed to reject {bad_val!r} on {path_keys}",
            )
            self.assertTrue(
                vuc.validate_usage_payload(cand),
                f"Validator failed to reject {bad_val!r} on {path_keys}",
            )

        # Control / line-separator characters in consent_version rejected by both schema and validator
        for bad_cv in ("v\r2", "v\n", "v\u20282", "v\u20292", " v1", "v1 "):
            cand = copy.deepcopy(self.sample)
            cand["plan"]["privacy_lane"] = "commons_opt_in"
            cand["commons"]["lane_enabled"] = True
            cand["commons"]["consent_version"] = bad_cv
            cand["commons"]["dividend_status"] = "enrolled_zero_surplus"
            self.assertTrue(vuc.validate_against_schema(cand, self.schema), repr(bad_cv))
            self.assertTrue(vuc.validate_usage_payload(cand), repr(bad_cv))

    def test_strict_json_parsing_rejects_duplicate_keys_nan_hostile_numbers_and_types(self) -> None:
        # Duplicate JSON object keys rejected at parse time
        with self.assertRaises(vuc.UsageContractError):
            vuc.loads_strict_json('{"a": 1, "a": 2}')

        # Non-standard NaN / Infinity rejected at parse time
        with self.assertRaises(vuc.UsageContractError):
            vuc.loads_strict_json('{"a": NaN}')
        with self.assertRaises(vuc.UsageContractError):
            vuc.loads_strict_json('{"a": Infinity}')

        # Hostile huge exponents & 4500-digit integer tokens fail cleanly as UsageContractError (never crash)
        for hostile_json in (
            '{"x": 1e1000000}',
            '{"x": 1e999999999999999}',
            '{"x": 1e400}',
            '{"x": ' + ("9" * 4500) + "}",
        ):
            with self.assertRaises(vuc.UsageContractError):
                vuc.loads_strict_json(hostile_json)

        # Unhashable hostile types ([] and {}) return clean validation errors, never TypeError
        hostile = copy.deepcopy(self.sample)
        hostile["contract_status"] = []
        hostile["plan"]["billing_mode"] = {}
        hostile["plan"]["privacy_lane"] = ["private"]
        hostile["commons"]["dividend_status"] = {"x": 1}
        hostile["sustainability"]["retirement_status"] = []
        self.assertTrue(vuc.validate_against_schema(hostile, self.schema))
        self.assertTrue(vuc.validate_usage_payload(hostile))

        # Direct in-memory Decimal("1e1000000") and 10**5000 fail closed cleanly without raising
        bad_inmem_dec = copy.deepcopy(self.sample)
        bad_inmem_dec["sustainability"]["energy_wh"]["measured"] = Decimal("1e1000000")
        bad_inmem_dec["sustainability"]["energy_wh"]["total"] = Decimal("1e1000000")
        self.assertTrue(vuc.validate_usage_document(bad_inmem_dec, self.schema))

        bad_inmem_int = copy.deepcopy(self.sample)
        bad_inmem_int["spending"]["used_minor"] = 10**5000
        self.assertTrue(vuc.validate_usage_document(bad_inmem_int, self.schema))

    def test_hostile_4500_digit_int_in_every_fixture_field_never_crashes(self) -> None:
        def _collect_paths(node: object, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
            paths: list[tuple[str, ...]] = []
            if isinstance(node, dict):
                for k, v in node.items():
                    cur = (*prefix, k)
                    paths.append(cur)
                    paths.extend(_collect_paths(v, cur))
            return paths

        all_paths = _collect_paths(self.sample)
        self.assertGreaterEqual(len(all_paths), 62)

        hostile_values = (10**4499, Decimal("1e1000000"), [10**4499])
        for path in all_paths:
            for hostile_val in hostile_values:
                cand = copy.deepcopy(self.sample)
                target = cand
                for k in path[:-1]:
                    target = target[k]
                target[path[-1]] = hostile_val
                errs = vuc.validate_usage_document(cand, self.schema)
                self.assertTrue(errs, f"Expected fail-closed rejection for {path} = {type(hostile_val).__name__}")

    def test_exact_fraction_energy_and_removal_target_prevent_precision_aliasing(self) -> None:
        # 2^53 + 1 aliases 2^53 in IEEE-754 float64 -> rejected via exact Fraction
        raw_alias = (
            '{"measured": 9007199254740992, "allocated": 1, "estimated": 0, "total": 9007199254740992}'
        )
        cand = copy.deepcopy(self.sample)
        cand["sustainability"]["energy_wh"] = vuc.loads_strict_json(raw_alias)
        errors = vuc.validate_usage_payload(cand)
        self.assertTrue(any("energy_wh.total" in e for e in errors), errors)

        # 10^28 + 1 aliases 10^28 in default 28-digit Decimal -> rejected fail-closed!
        cand_10e28 = copy.deepcopy(self.sample)
        cand_10e28["sustainability"]["energy_wh"] = {
            "measured": 10**28,
            "allocated": 1,
            "estimated": 0,
            "total": 10**28,
        }
        self.assertTrue(vuc.validate_usage_payload(cand_10e28))

        # Exact Fraction catches sub-epsilon-crossing drift even near 10^18 magnitude (24+ digits)
        cand_near_max = copy.deepcopy(self.sample)
        cand_near_max["sustainability"]["energy_wh"] = {
            "measured": Decimal("999999999999999999"),
            "allocated": Decimal("0.000002"),
            "estimated": Decimal("0"),
            "total": Decimal("999999999999999999"),
        }
        errs_near = vuc.validate_usage_payload(cand_near_max)
        self.assertTrue(any("energy_wh.total" in e for e in errs_near), errs_near)

        # Huge removal-target drift caught via exact Fraction
        cand_drift = copy.deepcopy(self.sample)
        cand_drift["sustainability"]["operating_emissions_gco2e"] = Decimal("100000000000000000")
        cand_drift["sustainability"]["target_removal_multiplier"] = Decimal("2")
        cand_drift["sustainability"]["target_removal_gco2e"] = Decimal("200000000000000001")
        errs_drift = vuc.validate_usage_payload(cand_drift)
        self.assertTrue(any("target_removal_gco2e" in e for e in errs_drift), errs_drift)

        # target_removal_multiplier == 0 rejected by both schema and validator
        bad_mult = copy.deepcopy(self.sample)
        bad_mult["sustainability"]["target_removal_multiplier"] = Decimal("0")
        bad_mult["sustainability"]["target_removal_gco2e"] = Decimal("0")
        self.assertTrue(vuc.validate_against_schema(bad_mult, self.schema))
        self.assertTrue(vuc.validate_usage_payload(bad_mult))

        # Inconsistent target_removal_gco2e != operating_emissions_gco2e * target_removal_multiplier rejected
        bad_target = copy.deepcopy(self.sample)
        bad_target["sustainability"]["target_removal_gco2e"] = Decimal("10.0")
        errs_target = vuc.validate_usage_payload(bad_target)
        self.assertTrue(any("target_removal_gco2e" in e for e in errs_target), errs_target)

    def test_rejects_non_integer_bool_and_negative_money_fields(self) -> None:
        for field, bad_val in (
            ("monthly_cap_minor", Decimal("100.5")),
            ("used_minor", True),
            ("reserved_inflight_minor", -1),
            ("prepaid_balance_minor", False),
            ("settlement_threshold_minor", "3901"),
        ):
            bad = copy.deepcopy(self.sample)
            bad["spending"][field] = bad_val
            self.assertTrue(vuc.validate_against_schema(bad, self.schema), field)
            self.assertTrue(vuc.validate_usage_payload(bad), field)

        bad_breakdown = copy.deepcopy(self.sample)
        bad_breakdown["cost_breakdown_minor"]["compute_minor"] = Decimal("2450.0")
        self.assertTrue(vuc.validate_against_schema(bad_breakdown, self.schema))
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

        zero_pico = copy.deepcopy(self.sample)
        zero_pico["spending"]["used_pico_usd"] = "0"
        self.assertEqual(vuc.validate_usage_document(zero_pico, self.schema), [])

    def test_rejects_cost_breakdown_sum_and_spending_used_mismatch(self) -> None:
        bad_parts = copy.deepcopy(self.sample)
        bad_parts["cost_breakdown_minor"]["taxes_minor"] = 1
        errors = vuc.validate_usage_payload(bad_parts)
        self.assertTrue(any("sum of parts" in e for e in errors), errors)

        bad_total = copy.deepcopy(self.sample)
        bad_total["cost_breakdown_minor"]["compute_minor"] = 2400
        bad_total["cost_breakdown_minor"]["total_minor"] = 2400
        errors2 = vuc.validate_usage_payload(bad_total)
        self.assertTrue(any("total_minor" in e and "used_minor" in e for e in errors2), errors2)

    def test_rejects_private_lane_or_arca_pod_with_commons_enabled(self) -> None:
        bad_priv = copy.deepcopy(self.sample)
        bad_priv["plan"]["privacy_lane"] = "private"
        bad_priv["commons"]["lane_enabled"] = True
        self.assertTrue(vuc.validate_against_schema(bad_priv, self.schema))
        errors = vuc.validate_usage_payload(bad_priv)
        self.assertTrue(any("privacy_lane='private' forbids commons.lane_enabled=true" in e for e in errors), errors)

        bad_pod = copy.deepcopy(self.sample)
        bad_pod["plan"]["execution_boundary"] = "arca_isolated_pod"
        bad_pod["plan"]["privacy_lane"] = "commons_opt_in"
        bad_pod["commons"]["lane_enabled"] = True
        bad_pod["commons"]["consent_version"] = "commons-v1-2026-12"
        bad_pod["commons"]["dividend_status"] = "enrolled_zero_surplus"
        self.assertTrue(vuc.validate_against_schema(bad_pod, self.schema))
        errors2 = vuc.validate_usage_payload(bad_pod)
        self.assertTrue(any("arca_isolated_pod" in e for e in errors2), errors2)

    def test_rejects_commons_dividend_exceeding_cap_and_non_text_only(self) -> None:
        bad_div = copy.deepcopy(self.sample)
        bad_div["plan"]["privacy_lane"] = "commons_opt_in"
        bad_div["commons"]["lane_enabled"] = True
        bad_div["commons"]["consent_version"] = "commons-v1-2026-12"
        bad_div["commons"]["dividend_status"] = "enrolled_accruing"
        bad_div["commons"]["verified_usefulness_units"] = 7
        bad_div["commons"]["estimated_dividend_credit_minor"] = 1226  # > 2450 // 2 == 1225
        errors = vuc.validate_usage_payload(bad_div)
        self.assertTrue(any("50% cap" in e for e in errors), errors)

        bad_text_only = copy.deepcopy(self.sample)
        bad_text_only["commons"]["text_reviewed_only"] = False
        self.assertTrue(vuc.validate_against_schema(bad_text_only, self.schema))
        errors2 = vuc.validate_usage_payload(bad_text_only)
        self.assertTrue(any("text_reviewed_only" in e for e in errors2), errors2)

    def test_rejects_visionless_modality_access(self) -> None:
        bad = copy.deepcopy(self.sample)
        bad["plan"]["modality_access"] = "text"
        self.assertTrue(vuc.validate_against_schema(bad, self.schema))
        errors = vuc.validate_usage_payload(bad)
        self.assertTrue(any("modality_access" in e for e in errors), errors)

    def test_rejects_energy_wh_total_mismatch_and_non_finite_values(self) -> None:
        within_eps = copy.deepcopy(self.sample)
        within_eps["sustainability"]["energy_wh"]["total"] = Decimal("143.0000005")
        self.assertEqual(vuc.validate_usage_document(within_eps, self.schema), [])

        bad_sum = copy.deepcopy(self.sample)
        bad_sum["sustainability"]["energy_wh"]["total"] = Decimal("143.000002")
        errors = vuc.validate_usage_payload(bad_sum)
        self.assertTrue(any("energy_wh.total" in e for e in errors), errors)

        bad_nan = copy.deepcopy(self.sample)
        bad_nan["sustainability"]["energy_wh"]["estimated"] = math.nan
        self.assertTrue(vuc.validate_usage_payload(bad_nan))

    def test_rejects_ghg_target_only_with_nonzero_retired_or_receipt_or_billed_carbon(self) -> None:
        bad_retired = copy.deepcopy(self.sample)
        bad_retired["sustainability"]["retired_gco2e"] = Decimal("0.001")
        self.assertTrue(vuc.validate_against_schema(bad_retired, self.schema))
        errors1 = vuc.validate_usage_payload(bad_retired)
        self.assertTrue(any("retired_gco2e == 0" in e for e in errors1), errors1)

        bad_url = copy.deepcopy(self.sample)
        bad_url["sustainability"]["retirement_receipt_url"] = "https://registry.example.org/r/1"
        self.assertTrue(vuc.validate_against_schema(bad_url, self.schema))
        errors2 = vuc.validate_usage_payload(bad_url)
        self.assertTrue(any("retirement_receipt_url=null" in e for e in errors2), errors2)

        bad_billed = copy.deepcopy(self.sample)
        bad_billed["cost_breakdown_minor"]["carbon_removal_minor"] = 10
        bad_billed["cost_breakdown_minor"]["compute_minor"] = 2440
        self.assertTrue(vuc.validate_against_schema(bad_billed, self.schema))
        errors3 = vuc.validate_usage_payload(bad_billed)
        self.assertTrue(any("carbon_removal_minor must be 0" in e for e in errors3), errors3)

        bad_verified = copy.deepcopy(self.sample)
        bad_verified["sustainability"]["retirement_status"] = "verified_retirement_receipt_published"
        bad_verified["sustainability"]["retired_gco2e"] = Decimal("0")
        bad_verified["sustainability"]["retirement_receipt_url"] = "http://insecure.example.org/r/1"
        self.assertTrue(vuc.validate_against_schema(bad_verified, self.schema))
        errors4 = vuc.validate_usage_payload(bad_verified)
        self.assertTrue(any("retired_gco2e > 0" in e for e in errors4), errors4)
        self.assertTrue(any("https://" in e for e in errors4), errors4)

    def test_rejects_assistant_direct_mutation_or_conversational_yes_or_non_503(self) -> None:
        bad_mut = copy.deepcopy(self.sample)
        bad_mut["assistant_capabilities"]["direct_mutation_permitted"] = True
        self.assertTrue(vuc.validate_against_schema(bad_mut, self.schema))
        errors1 = vuc.validate_usage_payload(bad_mut)
        self.assertTrue(any("direct_mutation_permitted" in e for e in errors1), errors1)

        bad_yes = copy.deepcopy(self.sample)
        bad_yes["assistant_capabilities"]["conversational_yes_permitted"] = True
        self.assertTrue(vuc.validate_against_schema(bad_yes, self.schema))
        errors2 = vuc.validate_usage_payload(bad_yes)
        self.assertTrue(any("conversational_yes_permitted" in e for e in errors2), errors2)

        bad_mech = copy.deepcopy(self.sample)
        bad_mech["assistant_capabilities"]["confirmation_mechanism"] = "chat_reply"
        self.assertTrue(vuc.validate_against_schema(bad_mech, self.schema))
        errors3 = vuc.validate_usage_payload(bad_mech)
        self.assertTrue(any("confirmation_mechanism" in e for e in errors3), errors3)

        bad_code = copy.deepcopy(self.sample)
        bad_code["assistant_capabilities"]["fail_closed_http_status"] = 200
        self.assertTrue(vuc.validate_against_schema(bad_code, self.schema))
        errors4 = vuc.validate_usage_payload(bad_code)
        self.assertTrue(any("fail_closed_http_status" in e for e in errors4), errors4)

    def test_rejects_unknown_extra_keys_and_invalid_period_order(self) -> None:
        bad_extra = copy.deepcopy(self.sample)
        bad_extra["unexpected_field"] = "leak"
        self.assertTrue(vuc.validate_against_schema(bad_extra, self.schema))
        errors1 = vuc.validate_usage_payload(bad_extra)
        self.assertTrue(any("unexpected extra keys" in e for e in errors1), errors1)

        bad_period = copy.deepcopy(self.sample)
        bad_period["period"]["start_utc"] = "2027-01-01T00:00:00Z"
        bad_period["period"]["end_utc"] = "2026-12-01T00:00:00Z"
        errors2 = vuc.validate_usage_payload(bad_period)
        self.assertTrue(any("start_utc must be strictly earlier than end_utc" in e for e in errors2), errors2)


if __name__ == "__main__":
    unittest.main()
