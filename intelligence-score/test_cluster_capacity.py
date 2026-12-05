#!/usr/bin/env python3
"""Unit tests for Alexandria's Scientific Cluster Capacity & Quality-Under-Load Benchmark."""

from __future__ import annotations

import http.server
import json
import threading
import unittest

from cluster_capacity_bench import (
    build_task_batch,
    render_markdown_report,
    run_sweep,
    verify_task_output,
)


class ClusterCapacityBenchTests(unittest.TestCase):
    def test_parameterized_task_batch_and_verifiers(self) -> None:
        tasks = build_task_batch(14, seed_offset=0, include_long_prefix=True)
        self.assertEqual(len(tasks), 14)
        cats = {t.category for t in tasks}
        self.assertEqual(
            cats,
            {"math_exact", "code_python", "json_extract", "cyber_triage", "pt_br_cx", "translate_pt_en", "needle_8k_prefix"},
        )
        # Ensure two math tasks have distinct expected answers (zero trivial duplication)
        math_tasks = [t for t in tasks if t.category == "math_exact"]
        self.assertNotEqual(math_tasks[0].expected["value"], math_tasks[1].expected["value"])

        # Verify strict JSON & CoT leak detection
        ok, leak, fails = verify_task_output('{"batch_id":"ALEX-1000","gpus":2,"wh_per_1m":14}', {"kind": "strict_json", "batch_id": "ALEX-1000", "gpus": 2, "wh_per_1m": 14})
        self.assertTrue(ok)
        self.assertFalse(leak)
        self.assertEqual(fails, [])

        ok2, leak2, fails2 = verify_task_output("<think>hmm</think> 42", {"kind": "contains_int", "value": "42"})
        self.assertFalse(ok2)
        self.assertTrue(leak2)
        self.assertIn("cot_leak_in_content", fails2)

    def test_concurrent_keepalive_sweep_end_to_end_on_mock_server(self) -> None:
        class MockCluster(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                user_msg = body["messages"][-1]["content"]
                # Return a valid answer matching math/needle/translation/json so verifier tests real parsing
                if "Compute (" in user_msg:
                    expr = user_msg.split("Compute ", 1)[1].split(".", 1)[0]
                    ans = str(eval(expr, {"__builtins__": {}}))
                elif "sum_evens_" in user_msg:
                    fn = user_msg.split("def ", 1)[1].split("(", 1)[0]
                    ans = f"def {fn}(nums: list[int]) -> int:\n    return sum(x for x in nums if x % 2 == 0)"
                elif "strict JSON" in user_msg:
                    import re
                    bid = re.search(r"Batch (ALEX-\d+)", user_msg).group(1)
                    gpus = int(re.search(r"on (\d+) GPUs", user_msg).group(1))
                    wh = int(re.search(r"using (\d+) Wh", user_msg).group(1))
                    ans = json.dumps({"batch_id": bid, "gpus": gpus, "wh_per_1m": wh})
                elif "cur.execute" in user_msg:
                    ans = "SQL injection vulnerability. Safe fix: cur.execute('SELECT * FROM accounts WHERE x = %s', (val,))"
                elif "portugues brasileiro" in user_msg:
                    ans = "Oi! Sinto muito pelo atraso na sua entrega, vou verificar agora mesmo para voce e te aviso rapidinho."
                elif "Calibration token" in user_msg:
                    import re
                    ans = re.search(r"(NEEDLE-ALEX-\d+)", user_msg).group(1)
                else:
                    ans = "Open intelligence belongs to humanity and runs with energy transparency."

                events = [
                    {"choices": [{"delta": {"reasoning_content": "checking..."}}]},
                    {"choices": [{"delta": {"content": ans}}]},
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 500,
                            "completion_tokens": 40,
                            "prompt_tokens_details": {"cached_tokens": 400},
                            "completion_tokens_details": {"reasoning_tokens": 10},
                        },
                    },
                ]
                raw = ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("x-litellm-response-cost", "0.00001")
                self.end_headers()
                self.wfile.write(raw)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockCluster)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            summaries, receipts = run_sweep(
                endpoint=f"http://127.0.0.1:{port}/v1",
                api_key="test-key",
                model="alex-eco",
                levels=[1, 4],
                requests_per_level=7,
            )
            self.assertEqual(len(summaries), 2)
            self.assertEqual(len(receipts), 14)
            self.assertEqual(summaries[0]["quality_pass_rate_pct"], 100.0)
            self.assertEqual(summaries[1]["quality_pass_rate_pct"], 100.0)
            self.assertEqual(summaries[1]["prefix_cache_hit_pct"], 80.0)
            self.assertEqual(summaries[1]["cot_leaks"], 0)
            md = render_markdown_report(
                {
                    "generated_at_utc": "2026-12-05T00:00:00+00:00",
                    "endpoint": "http://127.0.0.1/v1",
                    "totals": {
                        "requests": 14,
                        "http_200": 14,
                        "errors": 0,
                        "overall_quality_pass_rate_pct": 100.0,
                        "cot_leaks": 0,
                        "prompt_tokens": 7000,
                        "cached_tokens": 5600,
                        "completion_tokens": 560,
                        "reasoning_tokens": 140,
                        "peak_aggregate_output_tps": summaries[1]["aggregate_output_tps"],
                    },
                    "sweeps": [{"model": "alex-eco", "levels": summaries}],
                }
            )
            self.assertIn("Alexandria Cluster Capacity", md)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
