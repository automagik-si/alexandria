#!/usr/bin/env python3
"""Unit tests for tools/publish_alexandria_metrics.py fail-closed D1 publisher."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import publish_alexandria_metrics as pub  # noqa: E402


class PublishAlexandriaMetricsTests(unittest.TestCase):
    def test_all_eight_canonical_feeds_pass_dry_run_under_512kib(self) -> None:
        self.assertEqual(
            set(pub.FEED_FILES.keys()),
            {
                "model-cards",
                "alex-bench",
                "engine-quality-ranking",
                "open",
                "recipes",
                "gpu-economics",
                "decision-routers",
                "power-trio-bench",
            },
        )
        for fname, path in pub.FEED_FILES.items():
            self.assertTrue(path.is_file(), f"Missing feed file for {fname}: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            res = pub.publish_feed_dict(fname, payload, dry_run=True)
            self.assertEqual(res["status"], "dry_run_ok", fname)
            self.assertLessEqual(res["bytes"], pub.MAX_BODY_BYTES, fname)

    def test_sha256_preserves_key_order_matching_js_json_stringify(self) -> None:
        sample = {"z_key": 1, "a_key": "café"}
        compact, digest = pub.compact_json_and_sha256(sample)
        self.assertEqual(compact, '{"z_key":1,"a_key":"café"}')
        self.assertEqual(digest, hashlib.sha256(compact.encode("utf-8")).hexdigest())

    def test_ecma262_number_and_array_index_key_parity_with_v8(self) -> None:
        cases = [
            (0.0, "0"),
            (-0.0, "0"),
            (14.0, "14"),
            (9.5e-5, "0.000095"),
            (1e-6, "0.000001"),
            (9.999999e-7, "9.999999e-7"),
            (1.23e-7, "1.23e-7"),
            (1e20, "100000000000000000000"),
            (1e21, "1e+21"),
            (-9.5e-5, "-0.000095"),
            ({"10": 1, "2": 2, "a": 3, "0": 4, "01": 5}, '{"0":4,"2":2,"10":1,"a":3,"01":5}'),
            ({"²": 1, "2": 2, "a": 3}, '{"2":2,"²":1,"a":3}'),
        ]
        for value, expected in cases:
            self.assertEqual(pub.js_stringify(value), expected, f"Mismatch for {value!r}")

        for bad_float in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                pub.js_stringify({"x": bad_float})

        node_bin = shutil.which("node")
        if node_bin:
            for fname, path in pub.FEED_FILES.items():
                raw = path.read_text(encoding="utf-8")
                _, py_digest = pub.compact_json_and_sha256(json.loads(raw))
                js_compact = subprocess.check_output(
                    [
                        node_bin,
                        "-e",
                        'const fs=require("fs"); process.stdout.write(JSON.stringify(JSON.parse(fs.readFileSync(0,"utf8"))));',
                    ],
                    input=raw.encode("utf-8"),
                )
                js_digest = hashlib.sha256(js_compact).hexdigest()
                self.assertEqual(py_digest, js_digest, f"V8 SHA-256 mismatch on {fname}")

    def test_hygiene_gate_rejects_private_ips_paths_and_secrets(self) -> None:
        bad_payloads = [
            {"ip": ".".join(["100", "64", "1", "2"])},
            {"ip": ".".join(["192", "168", "1", "10"])},
            {"path": "/".join(["", "home", "tester", "repo"])},
            {"paths": ["/".join(["", "home", "user"]), "/".join(["", "home", "privateacct", "repo"])]},
            {"token": "sk-" + "A" * 24},
        ]
        for bad in bad_payloads:
            with self.assertRaises(ValueError):
                pub.build_envelope("open", bad)

    def test_rejects_oversized_payload_and_missing_token_when_not_dry_run(self) -> None:
        huge = {"blob": "x" * (pub.MAX_BODY_BYTES + 1024)}
        with self.assertRaises(ValueError):
            pub.publish_feed_dict("open", huge, dry_run=True)

        old = pub.os.environ.pop("ALEXANDRIA_METRICS_PUBLISH_TOKEN", None)
        try:
            with self.assertRaises(RuntimeError):
                pub.publish_feed_dict("open", {"ok": True}, dry_run=False, token="")
        finally:
            if old is not None:
                pub.os.environ["ALEXANDRIA_METRICS_PUBLISH_TOKEN"] = old


if __name__ == "__main__":
    unittest.main()
