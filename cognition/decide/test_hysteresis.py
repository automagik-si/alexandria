#!/usr/bin/env python3
"""Unit tests for Thesis 1 Cache-Aware Session Hysteresis (`model: alex`)."""

from __future__ import annotations

import http.server
import json
import threading
import unittest
import urllib.request

from bench_thesis1 import run_benchmark
from hysteresis import CandidateDecision, SessionState, choose_route
from router_proxy import create_server


class HysteresisTests(unittest.TestCase):
    def test_cold_turn_1_routes_and_attaches_sidecars(self) -> None:
        s = SessionState(session_id="s1", pinned_model=None, context_tokens=300)
        d = CandidateDecision(
            proposed_model="alex-cx",
            confidence=0.92,
            expected_gain_usd=0.001,
            target_prefill_usd_per_1m=0.156,
            target_prefill_wh_per_1m=20.0,
            needs_temporal_recall=True,
            has_pdf_attachment=True,
        )
        out = choose_route(s, d)
        self.assertEqual(out.chosen_model, "alex-cx")
        self.assertFalse(out.session_pinned_hit)
        self.assertEqual(out.sidecar_primitives, ("alex-date", "alex-ocr-triage"))

    def test_warm_60k_session_resists_low_gain_switch_and_preserves_cache(self) -> None:
        s = SessionState(session_id="s2", pinned_model="alex-eco", context_tokens=60_000)
        d = CandidateDecision(
            proposed_model="alex-code",
            confidence=0.71,
            expected_gain_usd=0.001,  # smaller than 60K prefill recompute cost (~$0.0094)
            target_prefill_usd_per_1m=0.156,
            target_prefill_wh_per_1m=25.0,
            proposes_memory_write=True,
        )
        out = choose_route(s, d)
        self.assertEqual(out.chosen_model, "alex-eco")
        self.assertTrue(out.session_pinned_hit)
        self.assertFalse(out.switched_model)
        self.assertEqual(out.estimated_prefill_tokens_saved, 60_000)
        self.assertGreater(out.estimated_wh_saved, 1.0)
        self.assertEqual(out.sidecar_primitives, ("alex-memory-guard",))

    def test_warm_session_switches_only_when_gain_clearly_beats_penalty(self) -> None:
        s = SessionState(session_id="s3", pinned_model="alex-eco", context_tokens=10_000)
        d = CandidateDecision(
            proposed_model="alex-vision",
            confidence=0.98,
            expected_gain_usd=0.05,  # clearly exceeds 10K prefill recompute cost (~$0.0019)
            target_prefill_usd_per_1m=0.187,
            target_prefill_wh_per_1m=30.0,
        )
        out = choose_route(s, d)
        self.assertEqual(out.chosen_model, "alex-vision")
        self.assertTrue(out.switched_model)

    def test_thesis1_benchmark_proves_energy_and_prefill_savings_on_deep_sessions(self) -> None:
        report = run_benchmark()
        by_w = {row["workload"]: row for row in report["comparisons"]}
        deep = by_w["50-turn-agentic"]
        self.assertGreater(deep["prefill_tokens_saved_pct"], 85.0)
        self.assertGreater(deep["wh_saved_pct"], 50.0)
        self.assertGreater(deep["usd_saved_pct"], 70.0)
        # Allows shallow-context early routing (<=5 switches) while eliminating >90% of naive switches (49)
        self.assertLessEqual(deep["thesis1_switches"], 5)
        self.assertGreaterEqual(deep["naive_switches"], 40)
        code20 = by_w["20-turn-coding"]
        self.assertLess(code20["thesis1_switches"], code20["naive_switches"] // 2)
        self.assertGreater(code20["prefill_tokens_saved_pct"], 70.0)

    def test_router_proxy_pins_warm_session_and_switches_on_vision(self) -> None:
        seen_models: list[str] = []

        class MockUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                seen_models.append(body["model"])
                resp = json.dumps({"id": "cmpl-test", "model": body["model"], "choices": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        upstream = http.server.HTTPServer(("127.0.0.1", 0), MockUpstream)
        u_port = upstream.server_address[1]
        proxy, engine = create_server("127.0.0.1", 0, f"http://127.0.0.1:{u_port}/v1")
        p_port = proxy.server_address[1]

        t1 = threading.Thread(target=upstream.serve_forever, daemon=True)
        t2 = threading.Thread(target=proxy.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            def post(payload: dict[str, object], sid: str) -> tuple[dict[str, str], dict[str, object]]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{p_port}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer auth-session-owner",
                        "X-Alex-Session-Id": sid,
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    return dict(r.headers.items()), json.loads(r.read().decode("utf-8"))

            # Turn 1 (cold): coding prompt -> routes & pins to alex-code
            h1, _ = post(
                {"model": "alex", "messages": [{"role": "user", "content": "def add(a, b): refactor this"}]},
                "sess-1",
            )
            self.assertEqual(h1["X-Alex-Chosen-Model"], "alex-code")
            self.assertEqual(h1["X-Alex-Session-Pinned"], "false")

            # Turn 2 (warm ~12K ctx): minor translation request + temporal cue -> recompute penalty (~$0.0019) > gain ($0.0012), stays pinned on alex-code + attaches alex-date!
            big_ctx = "context " * 6000  # ~12,000 tokens
            h2, _ = post(
                {
                    "model": "alex",
                    "messages": [
                        {"role": "system", "content": big_ctx},
                        {"role": "user", "content": "Translate what happened yesterday into English"},
                    ],
                },
                "sess-1",
            )
            self.assertEqual(h2["X-Alex-Chosen-Model"], "alex-code")
            self.assertEqual(h2["X-Alex-Session-Pinned"], "true")
            self.assertIn("alex-date", h2["X-Alex-Sidecars"])
            self.assertGreater(int(h2["X-Alex-Prefill-Tokens-Saved"]), 4096)

            # Turn 3 (warm >4K ctx): real image arrives -> upgrades cleanly to alex-vision!
            h3, _ = post(
                {
                    "model": "alex",
                    "messages": [
                        {"role": "system", "content": big_ctx},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Inspect this chart"},
                                {"type": "image_url", "image_url": {"url": "https://example.org/chart.png"}},
                            ],
                        },
                    ],
                },
                "sess-1",
            )
            self.assertEqual(h3["X-Alex-Chosen-Model"], "alex-vision")
            self.assertEqual(seen_models, ["alex-code", "alex-code", "alex-vision"])
            self.assertEqual(engine.stats()["pinned_hits"], 1)
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_router_proxy_isolates_session_pins_and_cache_salt_per_tenant(self) -> None:
        seen_bodies: list[dict[str, object]] = []

        class MockUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                seen_bodies.append(body)
                resp = json.dumps({"id": "cmpl-iso", "model": body["model"], "choices": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        upstream = http.server.HTTPServer(("127.0.0.1", 0), MockUpstream)
        u_port = upstream.server_address[1]
        proxy, _ = create_server("127.0.0.1", 0, f"http://127.0.0.1:{u_port}/v1")
        p_port = proxy.server_address[1]

        t1 = threading.Thread(target=upstream.serve_forever, daemon=True)
        t2 = threading.Thread(target=proxy.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            def post(payload: dict[str, object], auth: str, sid: str) -> dict[str, str]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{p_port}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {auth}",
                        "X-Alex-Session-Id": sid,
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    return dict(r.headers.items())

            # Tenant A pins 'shared-sess' on alex-code; attempts to spoof cache_salt
            h_a = post(
                {
                    "model": "alex",
                    "cache_salt": "forged-client-salt",
                    "extra_body": {"cache_salt": "forged-nested-salt"},
                    "messages": [{"role": "user", "content": "def sort_items(xs): refactor"}],
                },
                "tenant-token-alpha",
                "shared-sess",
            )
            # Tenant B sends identical X-Alex-Session-Id and huge context with translation prompt
            big_ctx = "shared prefix " * 4000
            h_b = post(
                {
                    "model": "alex",
                    "cache_salt": "forged-client-salt",
                    "messages": [
                        {"role": "system", "content": big_ctx},
                        {"role": "user", "content": "Translate this into Portuguese"},
                    ],
                },
                "tenant-token-beta",
                "shared-sess",
            )

            # Session IDs and server-minted cache_salts MUST be strictly disjoint per tenant
            self.assertNotEqual(h_a["X-Alex-Session-Id"], h_b["X-Alex-Session-Id"])
            self.assertNotEqual(h_a["X-Alex-Session-Id"], "shared-sess")
            self.assertEqual(h_a["X-Alex-Chosen-Model"], "alex-code")
            # Tenant B must NOT inherit Tenant A's alex-code pin!
            self.assertEqual(h_b["X-Alex-Chosen-Model"], "alex-translate")
            self.assertEqual(h_b["X-Alex-Session-Pinned"], "false")

            salt_a = seen_bodies[0].get("cache_salt")
            salt_b = seen_bodies[1].get("cache_salt")
            self.assertIsInstance(salt_a, str)
            self.assertIsInstance(salt_b, str)
            self.assertNotEqual(salt_a, "forged-client-salt")
            self.assertNotEqual(salt_b, "forged-client-salt")
            self.assertNotEqual(salt_a, salt_b)
            self.assertNotIn("cache_salt", seen_bodies[0].get("extra_body", {}))
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_router_proxy_drops_forged_tenant_header_and_streams_sse_incrementally(self) -> None:
        import time

        seen_bodies: list[dict[str, object]] = []

        class StreamingMockUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                seen_bodies.append(body)
                self.close_connection = True
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n')
                    self.wfile.flush()
                    time.sleep(0.25)
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"world"}}]}\n\n')
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    resp = json.dumps({"id": "cmpl-sec", "model": body["model"], "choices": []}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(resp)

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StreamingMockUpstream)
        u_port = upstream.server_address[1]
        proxy, _ = create_server("127.0.0.1", 0, f"http://127.0.0.1:{u_port}/v1")
        p_port = proxy.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        try:
            # 1) SEC-01: Two different credentials spoofing identical X-Alex-Tenant-Id MUST get disjoint salts/sessions!
            for token in ("key-alpha", "key-beta"):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{p_port}/v1/chat/completions",
                    data=json.dumps({"model": "alex", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {token}",
                        "X-Alex-Tenant-Id": "victim-tenant",
                        "X-Alex-Session-Id": "same-sess",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    r.read()
            self.assertNotEqual(seen_bodies[0]["cache_salt"], seen_bodies[1]["cache_salt"])

            # 2) SEC-01 anonymous isolation + bare `Bearer` + query-string/double-slash/responses bypass defense!
            anon_sids: list[str] = []
            for idx, (path, auth_hdr) in enumerate(
                (
                    ("/v1/chat/completions", None),
                    ("/v1/chat/completions", "Bearer   "),
                    ("/v1/chat/completions?bypass=1", "Bearer key-bypass-check"),
                    ("//v1/chat/completions?x=2", "Bearer key-bypass-check"),
                    ("/v1/responses?trace=1", "Bearer key-bypass-check"),
                )
            ):
                hdrs = {
                    "Content-Type": "application/json",
                    "X-Alex-Tenant-Id": "forged-anon",
                    "X-Alex-Session-Id": "shared-anon-sess",
                }
                if auth_hdr is not None:
                    hdrs["Authorization"] = auth_hdr
                req = urllib.request.Request(
                    f"http://127.0.0.1:{p_port}{path}",
                    data=json.dumps(
                        {
                            "model": "alex",
                            "cache_salt": f"forged-salt-{idx}",
                            "extra_body": {"cache_salt": f"forged-nested-{idx}"},
                            "messages": [{"role": "user", "content": "hi"}],
                        }
                    ).encode("utf-8"),
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    if idx < 2:
                        anon_sids.append(r.headers.get("X-Alex-Session-Id", ""))
                    r.read()

            # Bare `Authorization: Bearer   ` and missing auth both get fresh disjoint ephemeral salts & session IDs!
            self.assertNotEqual(seen_bodies[2]["cache_salt"], seen_bodies[3]["cache_salt"])
            self.assertNotEqual(anon_sids[0], anon_sids[1])
            # Query-string, double-slash, and /v1/responses MUST ALL strip forged cache_salt & inject server HMAC!
            for idx in range(2, 7):
                self.assertNotEqual(seen_bodies[idx]["cache_salt"], f"forged-salt-{idx - 2}")
                self.assertNotIn("cache_salt", seen_bodies[idx].get("extra_body", {}))
            # Authenticated key across normalized chat/completions + responses paths gets consistent tenant salt
            self.assertEqual(seen_bodies[4]["cache_salt"], seen_bodies[5]["cache_salt"])
            self.assertEqual(seen_bodies[4]["cache_salt"], seen_bodies[6]["cache_salt"])

            # 3) STREAM-01: SSE first chunk MUST arrive BEFORE upstream's 0.25s pause finishes!
            t0 = time.perf_counter()
            req_sse = urllib.request.Request(
                f"http://127.0.0.1:{p_port}/v1/chat/completions",
                data=json.dumps(
                    {"model": "alex", "stream": True, "messages": [{"role": "user", "content": "stream test"}]}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer stream-user"},
                method="POST",
            )
            with urllib.request.urlopen(req_sse, timeout=5) as resp:
                self.assertEqual(resp.headers.get("X-Alex-Router"), "thesis1-v1")
                first_line = resp.readline()
                first_elapsed = time.perf_counter() - t0
                rest = resp.read()
            self.assertIn(b"hello ", first_line)
            self.assertLess(first_elapsed, 0.18, f"SSE buffered instead of streaming! first_elapsed={first_elapsed:.3f}s")
            self.assertIn(b"world", rest)
            self.assertIn(b"[DONE]", rest)
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()


if __name__ == "__main__":
    unittest.main()
