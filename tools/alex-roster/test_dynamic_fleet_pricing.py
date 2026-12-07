#!/usr/bin/env python3
"""Unit tests for the Deterministic Dynamic Fleet-Cost Pricing Engine."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from dynamic_fleet_pricing import (
    BRAZIL_INTL_CARD_IOF_RATE,
    ActiveFleetNode,
    DynamicRatchetPolicy,
    FleetPricingError,
    build_live_pricing_feed,
    compute_checkout_total,
    compute_pool_live_pricing,
)

ROSTER_DIR = Path(__file__).resolve().parent


class DynamicFleetPricingTests(unittest.TestCase):
    def test_pro6000_single_node_reproduces_00291_launch_at_cost_floor(self) -> None:
        node = ActiveFleetNode(
            node_id="pool-pro6000-01",
            pool="alex-eco",
            ownership="rented_cloud",
            gpu_sku="rtx-pro-6000-maxq-96gb",
            hourly_rent_usd=0.89,
            avg_watts=276.1,
            measured_prefill_tps=10646.7,
            measured_decode_tps=5306.7,
        )
        p = compute_pool_live_pricing("alex-eco", [node])
        self.assertAlmostEqual(p.input_usd_per_1m, 0.023221, places=5)
        self.assertAlmostEqual(p.cache_read_usd_per_1m, 0.002322, places=5)
        self.assertAlmostEqual(p.output_usd_per_1m, 0.046587, places=5)
        self.assertAlmostEqual(p.blended_3_to_1_usd_per_1m, 0.0291, places=4)
        self.assertEqual(p.ratchet_action, "cold_init")

    def test_adding_contributor_zero_rent_gpu_drops_price_immediately(self) -> None:
        cloud = ActiveFleetNode(
            node_id="cloud-1",
            pool="alex-eco",
            ownership="rented_cloud",
            gpu_sku="rtx-pro-6000-maxq-96gb",
            hourly_rent_usd=0.89,
            avg_watts=276.1,
            measured_prefill_tps=10646.7,
            measured_decode_tps=5306.7,
        )
        baseline = compute_pool_live_pricing("alex-eco", [cloud])

        contrib = ActiveFleetNode(
            node_id="contrib-1",
            pool="alex-eco",
            ownership="community_contributor",
            gpu_sku="rtx-4060-ti-16gb-x2",
            hourly_rent_usd=0.0,
            avg_watts=250.0,
            measured_prefill_tps=2409.0,
            measured_decode_tps=837.9,
        )
        mixed = compute_pool_live_pricing(
            "alex-eco",
            [cloud, contrib],
            previous_input_usd_per_1m=baseline.input_usd_per_1m,
            previous_output_usd_per_1m=baseline.output_usd_per_1m,
        )
        self.assertEqual(mixed.contributor_nodes, 1)
        self.assertEqual(mixed.ratchet_action, "drop_immediate")
        self.assertLess(mixed.blended_3_to_1_usd_per_1m, baseline.blended_3_to_1_usd_per_1m)

    def test_spot_spike_is_ema_smoothed_and_clamped_by_ceiling(self) -> None:
        expensive = ActiveFleetNode(
            node_id="spot-spike-1",
            pool="alex-eco",
            ownership="rented_cloud",
            gpu_sku="rtx-pro-6000-maxq-96gb",
            hourly_rent_usd=2.50,
            avg_watts=280.0,
            measured_prefill_tps=8000.0,
            measured_decode_tps=4000.0,
        )
        pol = DynamicRatchetPolicy(spike_ema_alpha=0.15, max_ceiling_output_usd_per_1m=0.08)
        smoothed = compute_pool_live_pricing(
            "alex-eco",
            [expensive],
            previous_input_usd_per_1m=0.0232,
            previous_output_usd_per_1m=0.0466,
            policy=pol,
        )
        self.assertEqual(smoothed.ratchet_action, "spike_smoothed")
        # Must NOT jump all the way to raw $0.1736/1M in one tick!
        self.assertLess(smoothed.output_usd_per_1m, 0.07)

        extreme = ActiveFleetNode(
            node_id="spot-extreme",
            pool="alex-eco",
            ownership="rented_cloud",
            gpu_sku="rtx-pro-6000-maxq-96gb",
            hourly_rent_usd=25.0,
            avg_watts=280.0,
            measured_prefill_tps=5000.0,
            measured_decode_tps=2000.0,
        )
        clamped = compute_pool_live_pricing(
            "alex-eco",
            [extreme],
            previous_input_usd_per_1m=0.0232,
            previous_output_usd_per_1m=0.0466,
            policy=pol,
        )
        self.assertEqual(clamped.ratchet_action, "ceiling_clamped")
        self.assertEqual(clamped.output_usd_per_1m, 0.08)

    def test_checkout_itemizes_brazil_638_iof_on_intl_card_and_zero_on_pix(self) -> None:
        card = compute_checkout_total(10.0, payment_rail="credit_card_intl_br")
        self.assertAlmostEqual(card["iof_rate"], BRAZIL_INTL_CARD_IOF_RATE, places=4)
        self.assertAlmostEqual(card["iof_usd"], 0.638, places=4)
        self.assertAlmostEqual(card["total_usd"], 10.638, places=4)
        self.assertIn("6.38%", card["disclosure"])

        pix = compute_checkout_total(10.0, payment_rail="pix_br")
        self.assertEqual(pix["iof_usd"], 0.0)
        self.assertEqual(pix["total_usd"], 10.0)

        with self.assertRaises(FleetPricingError):
            compute_checkout_total(10.0, payment_rail="crypto_token")

    def test_unhealthy_nodes_excluded_and_margin_cap_enforced(self) -> None:
        bad_node = ActiveFleetNode(
            node_id="dead-1",
            pool="alex-eco",
            ownership="rented_cloud",
            gpu_sku="rtx-5090-32gb",
            hourly_rent_usd=0.50,
            avg_watts=300.0,
            measured_prefill_tps=5000.0,
            measured_decode_tps=1200.0,
            healthy=False,
        )
        with self.assertRaises(FleetPricingError):
            compute_pool_live_pricing("alex-eco", [bad_node])

        ok_node = ActiveFleetNode(
            node_id="live-1",
            pool="alex-eco",
            ownership="rented_cloud",
            gpu_sku="rtx-5090-32gb",
            hourly_rent_usd=0.467,
            avg_watts=360.0,
            measured_prefill_tps=4694.9,
            measured_decode_tps=1241.4,
        )
        with self.assertRaises(FleetPricingError):
            compute_pool_live_pricing("alex-eco", [ok_node], policy=DynamicRatchetPolicy(global_margin_rate=0.25))

        feed = build_live_pricing_feed([compute_pool_live_pricing("alex-eco", [ok_node])])
        self.assertEqual(feed["pricing_phase"], "launch_at_cost")
        self.assertEqual(feed["tax_disclosure_mode"], "itemized_at_checkout")
        self.assertAlmostEqual(feed["brazil_international_card_iof_rate"], 0.0638, places=4)

        contract = json.loads((ROSTER_DIR / "pricing-feed-contract.json").read_text(encoding="utf-8"))
        self.assertEqual(contract["governance_invariants"]["payment_rail_iof_rates"]["credit_card_intl_br"], 0.0638)

    def test_ceiling_clamps_downward_and_deadband_branches_and_rejects_nonfinite_telemetry(self) -> None:
        from dynamic_fleet_pricing import apply_asymmetric_ratchet

        pol = DynamicRatchetPolicy(max_ceiling_input_usd_per_1m=0.05, max_ceiling_output_usd_per_1m=0.08)
        # Tightened ceiling below prev: downward drop (0.10 -> 0.09) MUST still clamp to 0.08!
        val_drop, act_drop = apply_asymmetric_ratchet(
            observed_raw_usd_per_1m=0.09,
            previous_published_usd_per_1m=0.10,
            ceiling_usd_per_1m=0.08,
            policy=pol,
        )
        self.assertEqual(val_drop, 0.08)
        self.assertEqual(act_drop, "ceiling_clamped")

        # Deadband hold above tightened ceiling MUST still clamp to 0.08!
        val_hold, act_hold = apply_asymmetric_ratchet(
            observed_raw_usd_per_1m=0.099,
            previous_published_usd_per_1m=0.10,
            ceiling_usd_per_1m=0.08,
            policy=pol,
        )
        self.assertEqual(val_hold, 0.08)
        self.assertEqual(act_hold, "ceiling_clamped")

        # Non-finite & negative PUE telemetry MUST fail closed
        for bad_kwargs in (
            {"pue_overhead": -1.5, "ownership": "owned_self_hosted"},
            {"pue_overhead": 0.9, "ownership": "owned_self_hosted"},
            {"measured_prefill_tps": float("inf")},
            {"measured_decode_tps": float("nan")},
            {"hourly_rent_usd": float("nan")},
        ):
            base = dict(
                node_id="bad",
                pool="alex-eco",
                ownership="rented_cloud",
                gpu_sku="rtx-5090-32gb",
                hourly_rent_usd=0.5,
                avg_watts=300.0,
                measured_prefill_tps=5000.0,
                measured_decode_tps=1200.0,
            )
            base.update(bad_kwargs)
            with self.assertRaises(FleetPricingError):
                ActiveFleetNode(**base)  # type: ignore[arg-type]

        # Non-finite previous_published & out-of-range policy bounds MUST fail closed
        with self.assertRaises(FleetPricingError):
            apply_asymmetric_ratchet(
                observed_raw_usd_per_1m=0.03,
                previous_published_usd_per_1m=float("nan"),
                ceiling_usd_per_1m=0.08,
                policy=pol,
            )
        for bad_pol in (
            {"spike_ema_alpha": 2.5},
            {"spike_ema_alpha": 0.0},
            {"global_margin_rate": 0.50},
            {"drop_trigger_pct": 1.0},
            {"cache_read_discount_ratio": 1.5},
        ):
            with self.assertRaises(FleetPricingError):
                DynamicRatchetPolicy(**bad_pol)  # type: ignore[arg-type]

        # Input ceiling_clamped MUST NOT be masked by output drop_immediate
        node = ActiveFleetNode(
            node_id="in-ceil",
            pool="alex-eco",
            ownership="rented_cloud",
            gpu_sku="rtx-5090-32gb",
            hourly_rent_usd=1.0,
            avg_watts=300.0,
            measured_prefill_tps=1000.0,  # raw_in = $0.2778 > 0.05 ceiling
            measured_decode_tps=10000.0,  # raw_out = $0.0278 < 0.04 prev
        )
        res = compute_pool_live_pricing(
            "alex-eco",
            [node],
            previous_input_usd_per_1m=0.04,
            previous_output_usd_per_1m=0.04,
            policy=pol,
        )
        self.assertEqual(res.input_pico_usd_per_token, 50_000)
        self.assertAlmostEqual(res.input_usd_per_1m, 0.05, places=6)
        self.assertEqual(res.ratchet_action, "ceiling_clamped")

        # Sustained moderate rise (+10%) must NOT get stuck in hold_deadband — it converges smoothly!
        moderate_pol = DynamicRatchetPolicy(spike_ema_alpha=0.15, drop_trigger_pct=0.02, max_ceiling_output_usd_per_1m=0.50)
        cur = 0.10
        for _ in range(15):
            cur, act = apply_asymmetric_ratchet(
                observed_raw_usd_per_1m=0.11,
                previous_published_usd_per_1m=cur,
                ceiling_usd_per_1m=0.50,
                policy=moderate_pol,
            )
        self.assertGreater(cur, 0.107)
        self.assertLessEqual(cur, 0.11)
        # Sub-deadband jitter (+1%) stays cleanly held
        held, act_jitter = apply_asymmetric_ratchet(
            observed_raw_usd_per_1m=0.101,
            previous_published_usd_per_1m=0.10,
            ceiling_usd_per_1m=0.50,
            policy=moderate_pol,
        )
        self.assertEqual(held, 0.10)
        self.assertEqual(act_jitter, "hold_deadband")

        # Checkout integer pico-USD ledger fields align exactly
        chk = compute_checkout_total(10.0, payment_rail="credit_card_intl_br")
        self.assertEqual(chk["subtotal_pico_usd"], 10 * 10**12)
        self.assertEqual(chk["iof_pico_usd"], 638_000_000_000)
        self.assertEqual(chk["total_pico_usd"], 10_638_000_000_000)


if __name__ == "__main__":
    unittest.main()
