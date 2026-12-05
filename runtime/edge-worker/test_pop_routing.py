#!/usr/bin/env python3
"""Unit tests verifying `runtime/global-pops.json` invariants and Cloudflare Worker geo-routing."""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class GlobalPopRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pops_doc = json.loads((REPO_ROOT / "runtime" / "global-pops.json").read_text(encoding="utf-8"))
        self.grid_doc = json.loads((REPO_ROOT / "sustainability" / "grid-factors.json").read_text(encoding="utf-8"))

    def test_sovereignty_boundary_allows_only_cloudflare_and_tailscale(self) -> None:
        external = self.pops_doc["sovereignty_boundary"]["trusted_external_edge_and_mesh"]
        self.assertEqual(sorted(external), ["cloudflare", "tailscale"])
        inv = self.pops_doc["routing_invariants"]
        self.assertTrue(inv["avoid_double_hop"])
        self.assertTrue(inv["thesis_1_pop_stickiness"])
        self.assertTrue(inv["canary_gate_required_before_ready"])
        self.assertTrue(inv["zero_waste_alex_free_uses_local_spare_capacity"])

    def test_all_pops_have_valid_grid_regions_and_fallbacks(self) -> None:
        grid_regions = set(self.grid_doc["regional_grid_gco2e_per_kwh"].keys())
        pops = {p["pop_id"]: p for p in self.pops_doc["pops"]}
        anchors = [p for p in pops.values() if p["tier"] == "anchor"]
        self.assertGreaterEqual(len(anchors), 2)

        for pid, pop in pops.items():
            self.assertIn(pop["grid_region"], grid_regions, f"Unknown grid_region on {pid}")
            self.assertTrue(pop["fallback_order"], f"Missing fallback_order on {pid}")
            for fb in pop["fallback_order"]:
                self.assertIn(fb, pops, f"Fallback {fb} on {pid} does not exist")
                self.assertNotEqual(fb, pid, f"Self-fallback on {pid}")
            if pop["tier"] == "on_demand":
                self.assertEqual(pop["min_anchor_gpus"], 0)
                self.assertGreater(pop["wakeup_policy"]["drain_idle_minutes"], 0)

        for cont, target_pop in self.pops_doc["continent_to_primary_pop"].items():
            self.assertIn(target_pop, pops, f"Continent {cont} maps to unknown pop {target_pop}")

    def test_cloudflare_worker_js_routing_logic_via_node_when_available(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        worker_url = (REPO_ROOT / "runtime" / "edge-worker" / "worker.js").resolve().as_uri()
        js_test = f"""
import assert from 'node:assert/strict';
import {{ resolvePopRoute }} from '{worker_url}';

const reg = {{
  'sa-east': {{ status: 'ready', origin: 'https://sa-east.pop.example', grid_region: 'BR' }},
  'us-east': {{ status: 'ready', origin: 'https://us-east.pop.example', grid_region: 'US' }},
  'eu-north': {{ status: 'cold', origin: 'https://eu-north.pop.example', grid_region: 'NO' }},
}};

// 1. Cold EU user falls back to warm us-east anchor AND triggers wakeup for eu-north
const r1 = resolvePopRoute({{ continent: 'EU', pinnedPop: null, registry: reg }});
assert.equal(r1.popId, 'us-east');
assert.equal(r1.fallback, true);
assert.equal(r1.wakeupPopId, 'eu-north');

// 2. Once eu-north becomes ready, warm session pinned to us-east STAYS pinned (Thesis 1!)
reg['eu-north'].status = 'ready';
const r2 = resolvePopRoute({{ continent: 'EU', pinnedPop: 'us-east', registry: reg }});
assert.equal(r2.popId, 'us-east');
assert.equal(r2.fallback, false);
assert.equal(r2.wakeupPopId, null);
assert.equal(r2.reason, 'thesis1_pinned_pop_hit');

// 3. New EU session pins directly to clean-grid Norway/EU PoP
const r3 = resolvePopRoute({{ continent: 'EU', pinnedPop: null, registry: reg }});
assert.equal(r3.popId, 'eu-north');
assert.equal(r3.gridRegion, 'NO');
assert.equal(r3.fallback, false);
assert.equal(r3.wakeupPopId, null);

console.log('WORKER_JS_ROUTING_OK');
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", js_test],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("WORKER_JS_ROUTING_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
