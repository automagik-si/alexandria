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

    def test_service_registry_invariants_and_sovereignty(self) -> None:
        self.assertEqual(self.spec["domain"], "status.automagik.si")
        self.assertEqual(self.spec["sovereignty"]["external_vendors"], ["cloudflare"])
        self.assertTrue(self.spec["sovereignty"]["independent_failure_domain"])

        group_ids = {g["id"] for g in self.spec["groups"]}
        seen_ids: set[str] = set()
        for svc in self.spec["services"]:
            self.assertIn(svc["group"], group_ids)
            self.assertNotIn(svc["id"], seen_ids)
            seen_ids.add(svc["id"])
            self.assertTrue(svc["url"].startswith("https://"))

        for required in ("llm-gateway", "llm-auth-gate", "automagik-id", "arca-cloud", "arca-open-json", "automagik-web", "realism-mark"):
            self.assertIn(required, seen_ids)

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

// 1. Before any probes, page renders honestly with no_data (never fabricated 100% green)
let resp = await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env);
assert.equal(resp.status, 200);
let doc = await resp.json();
assert.equal(doc.overall.code, 'initializing');
assert.equal(doc.components[0].uptime_90d_pct, null);

// 2. Run scheduled probe sweep where everything is healthy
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
assert.equal(doc.components.find(c => c.id === 'llm-gateway').uptime_90d_pct, 100);

// 3. Simulate origin outage (2 consecutive failures on llm-gateway) -> edge auto-incident & survival
const failingGatewayFetch = async (url) => {{
  if (url.includes('/health/readiness')) throw new Error('origin unreachable');
  return healthyFetch(url);
}};
await runScheduledProbes(env, {{ fetchFn: failingGatewayFetch, nowIso: '2026-12-06T08:01:00.000Z' }});
await runScheduledProbes(env, {{ fetchFn: failingGatewayFetch, nowIso: '2026-12-06T08:02:00.000Z' }});
resp = await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env);
doc = await resp.json();
assert.equal(doc.overall.code, 'major_outage');
assert.ok(doc.incidents.some(i => i.id === 'edge-auto-llm-gateway' && i.status === 'investigating'));

// 4. Recovery auto-resolves the edge incident
await runScheduledProbes(env, {{ fetchFn: healthyFetch, nowIso: '2026-12-06T08:03:00.000Z' }});
resp = await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env);
doc = await resp.json();
assert.equal(doc.overall.code, 'operational');
assert.ok(doc.incidents.some(i => i.id === 'edge-auto-llm-gateway' && i.status === 'resolved'));

// 5. Internal incident webhook fails closed without auth
const unauth = await handleRequest(new Request('https://status.automagik.si/internal/incidents', {{
  method: 'POST',
  body: JSON.stringify({{ title: 'fake' }}),
}}), env);
assert.equal(unauth.status, 401);

// 6. Authenticated S7 incident with XSS payload is properly escaped in HTML & Atom XML
const authInc = await handleRequest(new Request('https://status.automagik.si/internal/incidents', {{
  method: 'POST',
  headers: {{ Authorization: 'Bearer test-status-ingest-secret-1234', 'Content-Type': 'application/json' }},
  body: JSON.stringify({{
    id: 's7-test-1',
    title: 'GPU worker drain <script>alert(1)</script>',
    status: 'monitoring',
    impact: 'minor',
    components: ['alex-eco'],
    message: 'Failover active; zero dropped requests.',
  }}),
}}), env);
assert.equal(authInc.status, 200);

const html = await (await handleRequest(new Request('https://status.automagik.si/'), env)).text();
assert.ok(html.includes('Automagik Status'));
assert.ok(!html.includes('<script>alert(1)</script>'));
assert.ok(html.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
assert.ok(!html.includes('test-status-ingest-secret-1234'));
assert.ok(!html.includes('test-probe-key-1234'));

const xml = await (await handleRequest(new Request('https://status.automagik.si/feed.xml'), env)).text();
assert.ok(xml.includes('<feed xmlns="http://www.w3.org/2005/Atom">'));
assert.ok(!xml.includes('<script>alert(1)</script>'));

const svg = await (await handleRequest(new Request('https://status.automagik.si/badge.svg'), env)).text();
assert.ok(svg.includes('<svg'));

console.log('STATUS_PAGE_WORKER_OK');
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", js_test],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("STATUS_PAGE_WORKER_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
