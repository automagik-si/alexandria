#!/usr/bin/env python3
"""End-to-end tests for the gateway-first Open Human Arena candidate runner."""

from __future__ import annotations

import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

SCORE_DIR = Path(__file__).resolve().parent
if str(SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(SCORE_DIR))

import arena_manifest_builder as amb  # noqa: E402
import run_arena_candidates as rac  # noqa: E402


class _MockGatewayServer:
    def __init__(self, handler_fn: Any) -> None:
        self._handler_fn = handler_fn
        self.received_metadata: list[dict[str, Any]] = []
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.received_metadata.append(payload.get("metadata") or {})
                resp_obj = parent._handler_fn(payload)
                body = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-Request-Id", f"gw-req-{len(parent.received_metadata):03d}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    def __enter__(self) -> "_MockGatewayServer":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.srv.shutdown()
        self.srv.server_close()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


class RunArenaCandidatesTests(unittest.TestCase):
    def test_clean_visible_output_strips_think_and_rejects_unclosed_think(self) -> None:
        self.assertEqual(rac.clean_visible_output("<think>private chain</think>\nCalm answer."), "Calm answer.")
        with self.assertRaises(ValueError):
            rac.clean_visible_output("<think>truncated chain without closing tag")

    def test_extract_html_rejects_external_cdn_links(self) -> None:
        good = "```html\n<!doctype html><html><head><title>OK</title></head><body><p>Offline</p></body></html>\n```"
        self.assertTrue(rac.extract_self_contained_html(good).startswith("<!doctype html>"))

        bad = '<!doctype html><html><head><script src="https://cdn.example.com/lib.js"></script></head><body></body></html>'
        with self.assertRaises(ValueError):
            rac.extract_self_contained_html(bad)

    def test_generates_validated_text_ab_and_sandboxed_web_ab_arenas_end_to_end(self) -> None:
        def mock_reply(payload: dict[str, Any]) -> dict[str, Any]:
            model = payload["model"]
            arena_id = (payload.get("metadata") or {}).get("arena_id")
            if arena_id == "live-app-craft":
                content = (
                    "<think>plan layout</think>\n```html\n"
                    f"<!doctype html><html><head><title>Tool</title></head>"
                    f"<body><main data-v='{len(model)}'><button>Go</button></main></body></html>\n```"
                )
            else:
                content = f"<think>draft calm reply</think>\nPlain helpful guidance ({len(model)})."
            return {
                "id": "chatcmpl-test",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 120},
            }

        systems = [
            rac.parse_system_spec("sys-qwen4-bf16=alex-bench-nvfp4|Qwen/Qwen4-35B-A3B@qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv"),
            rac.parse_system_spec("sys-qwen4-fp8=alex-bench-fp8|Qwen/Qwen4-35B-A3B@qwen4-35b-a3b/rtx-pro-6000-96gb/sglang-sm120-fp8-bf16kv"),
        ]

        with _MockGatewayServer(mock_reply) as gw, tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)

            # 1. text_ab (plain-clarity)
            m_text, r_text = rac.generate_arena_bundle(
                deck_path=SCORE_DIR / "arenas" / "plain-clarity-prompts.json",
                systems=systems,
                out_root=out_root,
                gateway_base=gw.base_url,
                limit_items=2,
            )
            text_doc = json.loads(m_text.read_text(encoding="utf-8"))
            self.assertEqual(amb.validate_arena_manifest(text_doc, dir_name="plain-clarity", arena_dir=m_text.parent), [])
            self.assertEqual(len(text_doc["items"]), 2)
            self.assertNotIn("<think>", m_text.read_text(encoding="utf-8"))

            # 2. sandboxed_web_ab (live-app-craft)
            m_web, r_web = rac.generate_arena_bundle(
                deck_path=SCORE_DIR / "arenas" / "live-app-craft-prompts.json",
                systems=systems,
                out_root=out_root,
                gateway_base=gw.base_url,
                limit_items=2,
            )
            web_doc = json.loads(m_web.read_text(encoding="utf-8"))
            self.assertEqual(amb.validate_arena_manifest(web_doc, dir_name="live-app-craft", arena_dir=m_web.parent), [])
            for item in web_doc["items"]:
                for cand in item["candidates"]:
                    self.assertTrue(cand["asset_file"].startswith("assets/"))
                    self.assertTrue((m_web.parent / cand["asset_file"]).is_file())

            web_receipt = json.loads(r_web.read_text(encoding="utf-8"))
            self.assertEqual(len(web_receipt["calls"]), 4)
            self.assertTrue(all(c["request_id"].startswith("gw-req-") for c in web_receipt["calls"]))
            self.assertEqual(len(gw.received_metadata), 8)


if __name__ == "__main__":
    unittest.main()
