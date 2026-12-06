#!/usr/bin/env python3
"""Unit tests for the Sovereign Cloudflare Edge Status Page (`runtime/status-page/`)."""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STATUS_DIR = REPO_ROOT / "runtime" / "status-page"


class StatusPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = json.loads((STATUS_DIR / "status-services.json").read_text(encoding="utf-8"))
        self.doctor_spec = json.loads((STATUS_DIR / "status-doctor-spec.json").read_text(encoding="utf-8"))

    def test_service_registry_and_brand_assets_present(self) -> None:
        self.assertEqual(self.spec["domain"], "status.automagik.si")
        self.assertEqual(self.spec["sovereignty"]["external_vendors"], ["cloudflare"])
        self.assertTrue(self.spec["sovereignty"]["independent_failure_domain"])
        self.assertEqual(self.doctor_spec["bot_id"], "status-doctor")
        self.assertEqual(self.doctor_spec["hosting"]["max_bot_hops"], 1)

        assets = STATUS_DIR / "public" / "assets"
        for fname in (
            "automagik-lockup-three-colours-ink-header.svg",
            "automagik-lockup-three-colours-cream-header.svg",
            "genie-faces.webp",
            "triskle-doctor.webp",
            "manrope-latin.woff2",
            "dm-sans-latin.woff2",
            "icon.png",
        ):
            self.assertTrue((assets / fname).is_file(), f"Missing official Automagik asset {fname}")

    def test_worker_js_end_to_end_via_node(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        worker_url = (STATUS_DIR / "worker.js").resolve().as_uri()
        js_test = f"""
import assert from 'node:assert/strict';
import {{ handleRequest, runScheduledProbes }} from '{worker_url}';

class MemoryKV {{
  constructor() {{ this.map = new Map(); }}
  async get(k) {{ return this.map.has(k) ? this.map.get(k) : null; }}
  async put(k, v) {{ this.map.set(k, v); }}
}}

const kv = new MemoryKV();
const env = {{
  STATUS_KV: kv,
  STATUS_INGEST_SECRET: 'test-status-ingest-secret-1234',
  STATUS_PROBE_API_KEY: 'test-probe-key-1234',
}};

// 1. Before probes, honest initializing state
let resp = await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env);
assert.equal(resp.status, 200);
let doc = await resp.json();
assert.equal(doc.overall.code, 'initializing');

// 2. Healthy probe sweep
const healthyFetch = async (url) => {{
  if (url.endsWith('/v1/models')) {{
    return new Response(JSON.stringify({{
      data: ['alex','alex-fast','alex-eco','alex-swarm','alex-voice','alex-vision','alex-free','alex-cyber-blue'].map(id => ({{ id }}))
    }}), {{ status: 200 }});
  }}
  if (url.includes('openid-configuration')) {{
    return new Response(JSON.stringify({{ authorization_endpoint: 'https://id.automagik.si/authorize' }}), {{ status: 200 }});
  }}
  if (url.endsWith('/open.json')) {{
    return new Response(JSON.stringify({{ models: [{{ id: 'alex' }}] }}), {{ status: 200 }});
  }}
  return new Response('ok', {{ status: 200 }});
}};

await runScheduledProbes(env, {{ fetchFn: healthyFetch, nowIso: '2026-12-06T08:00:00.000Z' }});
resp = await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env);
doc = await resp.json();
assert.equal(doc.overall.code, 'operational');

// 3. Pinned notice board (fail-closed without secret, works with secret, escapes XSS)
const unauthPin = await handleRequest(new Request('https://status.automagik.si/internal/notices', {{
  method: 'POST',
  body: JSON.stringify({{ message: 'hi' }}),
}}), env);
assert.equal(unauthPin.status, 401);

const pinResp = await handleRequest(new Request('https://status.automagik.si/internal/notices', {{
  method: 'POST',
  headers: {{ Authorization: 'Bearer test-status-ingest-secret-1234', 'Content-Type': 'application/json' }},
  body: JSON.stringify({{
    id: 'pin-1',
    message: 'Planned quick update tonight <script>alert(1)</script>',
    author: 'Status Doctor',
    tone: 'info',
  }}),
}}), env);
assert.equal(pinResp.status, 200);

// 4. Embedded Status Doctor ask endpoint (plain human answer on edge fallback)
const askResp = await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/ask', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json' }},
  body: JSON.stringify({{ question: 'Is everything working?' }}),
}}), env);
assert.equal(askResp.status, 200);
const askData = await askResp.json();
assert.equal(askData.ok, true);
assert.ok(askData.reply.includes('Alex AI'));

// 5. Public outage report submission + authenticated read by Status Doctor
const repResp = await handleRequest(new Request('https://status.automagik.si/api/v1/reports', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json' }},
  body: JSON.stringify({{ app: 'Sign-In', message: 'Passkey popup timed out on mobile' }}),
}}), env);
assert.equal(repResp.status, 200);
const repData = await repResp.json();
assert.ok(repData.report_id.startsWith('rep-'));

const unauthRep = await handleRequest(new Request('https://status.automagik.si/internal/reports'), env);
assert.equal(unauthRep.status, 401);

const readRep = await handleRequest(new Request('https://status.automagik.si/internal/reports', {{
  headers: {{ Authorization: 'Bearer test-status-ingest-secret-1234' }},
}}), env);
assert.equal(readRep.status, 200);
const repList = await readRep.json();
assert.equal(repList.reports.length, 1);
assert.equal(repList.reports[0].app, 'Sign-In');

// 6. Rendered HTML includes Automagik Design System assets, Genie/Omni, Pinned Board, Status Doctor, zero XSS & zero secrets
const html = await (await handleRequest(new Request('https://status.automagik.si/'), env)).text();
assert.ok(html.includes('/assets/genie-faces.webp'));
assert.ok(html.includes('/assets/triskle-doctor.webp'));
assert.ok(!html.includes('/assets/omni-faces.webp'));
assert.ok(html.includes('/assets/automagik-lockup-three-colours-ink-header.svg'));
assert.ok(html.includes('Pinned updates'));
assert.ok(html.includes('Ask Status Doctor'));
assert.ok(html.includes('Report a problem'));
assert.ok(html.includes('fab-doctor'));

// 6b. When STATUS_DOCTOR_EMBED_URL is set, floating chat bubble mounts the real Automagik chat iframe
const embedHtml = await (await handleRequest(
  new Request('https://status.automagik.si/'),
  {{ ...env, STATUS_DOCTOR_EMBED_URL: 'https://status-doctor.automagik.si/chat' }}
)).text();
assert.ok(embedHtml.includes('<iframe class="chat-frame" src="https://status-doctor.automagik.si/chat"'));
assert.ok(!html.includes('<script>alert(1)</script>'));
assert.ok(html.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
assert.ok(!html.includes('test-status-ingest-secret-1234'));
assert.ok(!html.includes('test-probe-key-1234'));

// 7. Atom feed & SVG badge valid
const xml = await (await handleRequest(new Request('https://status.automagik.si/feed.xml'), env)).text();
assert.ok(xml.includes('<feed xmlns="http://www.w3.org/2005/Atom">'));
const svg = await (await handleRequest(new Request('https://status.automagik.si/badge.svg'), env)).text();
assert.ok(svg.includes('<svg'));

console.log('STATUS_PAGE_V2_OK');
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", js_test],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("STATUS_PAGE_V2_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
