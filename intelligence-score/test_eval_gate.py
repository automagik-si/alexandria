#!/usr/bin/env python3
"""Unit tests for Alexandria's Speed-SLA & Intelligence Score Promotion Gate."""

from __future__ import annotations

import http.server
import json
import threading
import unittest
from pathlib import Path

from eval_gate import (
    PromptResult,
    evaluate_checks,
    evaluate_promotion_gate,
    run_streaming_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class EvalGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = json.loads((REPO_ROOT / "alex-catalog.json").read_text(encoding="utf-8"))

    def test_evaluate_checks_catches_wrong_answer_and_voice_reasoning(self) -> None:
        self.assertEqual(
            evaluate_checks("9945", {"must_contain_any": ["9945"]}),
            [],
        )
        self.assertIn(
            "reasoning_tokens_nonzero:12",
            evaluate_checks("Bom dia!", {"require_zero_reasoning_tokens": True}, reasoning_tokens=12),
        )
        self.assertIn(
            "contains_forbidden:Como uma IA",
            evaluate_checks("Como uma IA, sinto muito.", {"must_not_contain": ["Como uma IA"]}),
        )

    def test_promotion_gate_rejects_slow_model_even_at_100_percent_quality(self) -> None:
        slow_results = [
            PromptResult("p1", "reasoning", True, 200, 180.0, 2000.0, 42.0, 20, 80, 0, 0.0001),
            PromptResult("p2", "coding", True, 200, 210.0, 2200.0, 45.0, 25, 90, 0, 0.0001),
        ]
        # alex-fast requires >= 275 tok/s! A 45 tok/s challenger MUST be rejected!
        v = evaluate_promotion_gate(
            role="alex-fast",
            candidate_model="slow-challenger",
            candidate_license="apache-2.0",
            endpoint="https://llm.automagik.si/v1",
            catalog=self.catalog,
            results=slow_results,
        )
        self.assertEqual(v.verdict, "REJECT")
        self.assertTrue(any(f.startswith("speed_sla_tps_failed:") for f in v.gate_failures))

    def test_promotion_gate_rejects_non_commercial_license(self) -> None:
        fast_results = [
            PromptResult("p1", "reasoning", True, 200, 150.0, 400.0, 400.0, 20, 80, 0, 0.0001),
        ]
        v = evaluate_promotion_gate(
            role="alex-eco",
            candidate_model="nc-challenger",
            candidate_license="cc-by-nc-4.0",
            endpoint="https://llm.automagik.si/v1",
            catalog=self.catalog,
            results=fast_results,
        )
        self.assertEqual(v.verdict, "REJECT")
        self.assertIn("license_rejected:cc-by-nc-4.0", v.gate_failures)

    def test_streaming_sse_parser_measures_ttft_tps_and_cost_header(self) -> None:
        class MockSseHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                events = [
                    {"choices": [{"delta": {"content": "Bom "}}]},
                    {"choices": [{"delta": {"content": "dia, tudo bem hoje?"}}]},
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 18,
                            "completion_tokens": 12,
                            "completion_tokens_details": {"reasoning_tokens": 0},
                        },
                    },
                ]
                body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
                raw = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("x-litellm-response-cost", "0.0000042")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = http.server.HTTPServer(("127.0.0.1", 0), MockSseHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            res = run_streaming_prompt(
                endpoint=f"http://127.0.0.1:{port}/v1",
                api_key="test-key",
                model="alex-voice",
                prompt_spec={
                    "id": "voice_test",
                    "category": "voice_realtime",
                    "messages": [{"role": "user", "content": "Oi"}],
                    "checks": {"min_words": 3, "require_zero_reasoning_tokens": True},
                },
            )
            self.assertTrue(res.passed, f"Unexpected failures: {res.failures}")
            self.assertEqual(res.http_status, 200)
            self.assertEqual(res.completion_tokens, 12)
            self.assertEqual(res.reasoning_tokens, 0)
            self.assertAlmostEqual(res.response_cost_usd or 0.0, 0.0000042, places=7)
            self.assertGreater(res.decode_tps, 0.0)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
