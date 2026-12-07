#!/usr/bin/env python3
"""Unit tests for tools/publish_alexandria_metrics.py fail-closed D1 publisher."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import publish_alexandria_metrics as pub  # noqa: E402


class PublishAlexandriaMetricsTests(unittest.TestCase):
    def test_all_four_canonical_feeds_pass_dry_run_under_512kib(self) -> None:
        self.assertEqual(
            set(pub.FEED_FILES.keys()),
            {"model-cards", "alex-bench", "engine-quality-ranking", "open"},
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
