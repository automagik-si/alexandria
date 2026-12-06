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
        self.cx_spec = json.loads((REPO_ROOT / "runtime" / "automagik-cx-role-spec.json").read_text(encoding="utf-8"))

    def test_service_registry_and_brand_assets_present(self) -> None:
        self.assertEqual(self.spec["domain"], "status.automagik.si")
        self.assertEqual(self.spec["sovereignty"]["external_vendors"], ["cloudflare"])
        self.assertTrue(self.spec["sovereignty"]["independent_failure_domain"])
        self.assertEqual(self.doctor_spec["bot_id"], "status-doctor")
        self.assertEqual(self.doctor_spec["hosting"]["max_bot_hops"], 1)
        self.assertEqual(self.doctor_spec["cx_role_spec"], "runtime/automagik-cx-role-spec.json")
        self.assertEqual(self.cx_spec["public_rating_contract"]["scale_max"], 5.0)
        self.assertEqual(self.cx_spec["implementation_honesty"]["crm_backend"], "planned_not_yet_built")
        self.assertIn("storage_and_retrieval_boundary", self.cx_spec["isolation_and_awareness_architecture"]["zero_cross_customer_leakage"]["enforced_at"])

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

// 6. Rendered HTML includes Automagik Design System assets, Genie + Triskle Doctor, Pinned Board, same-origin Status Doctor chat bubble, zero XSS & zero secrets
const html = await (await handleRequest(new Request('https://status.automagik.si/'), env)).text();
assert.ok(html.includes('/assets/genie-faces.webp'));
assert.ok(html.includes('/assets/triskle-doctor.webp'));
assert.ok(!html.includes('/assets/omni-faces.webp'));
assert.ok(html.includes('/assets/automagik-lockup-three-colours-ink-header.svg'));
assert.ok(html.includes('Pinned updates'));
assert.ok(html.includes('Ask Doctor'));
assert.ok(!html.includes('Ask Status Doctor'));
assert.ok(html.includes('Report a problem'));
assert.ok(html.includes('fab-doctor'));
assert.ok(html.includes('id="chat-form"'));
assert.ok(html.includes('/api/v1/doctor/chat'));
assert.ok(html.includes('id="doctor-rating-pill"'));
assert.ok(html.includes('Was this helpful?'));
assert.ok(html.includes('/api/v1/doctor/feedback'));
assert.ok(html.includes('id="privacy-toast"'));
assert.ok(html.includes('No tracking cookies.'));
assert.ok(html.includes('https://automagik.si/privacy/'));

// 6b. When STATUS_DOCTOR_API_URL is set, doctor_agent_live is true without leaking the private origin URL to public HTML/JSON
const apiLiveHtml = await (await handleRequest(
  new Request('https://status.automagik.si/'),
  {{ ...env, STATUS_DOCTOR_API_URL: 'https://private-doctor-origin.internal/doctor/chat' }}
)).text();
assert.ok(apiLiveHtml.includes('Live Automagik agent'));
assert.ok(!apiLiveHtml.includes('private-doctor-origin.internal'));

// 6c. Optional STATUS_DOCTOR_EMBED_URL still lazily mounts iframe with deterministic 6s fallback
const embedHtml = await (await handleRequest(
  new Request('https://status.automagik.si/'),
  {{ ...env, STATUS_DOCTOR_EMBED_URL: 'https://status-doctor.automagik.si/embed/chat' }}
)).text();
assert.ok(embedHtml.includes('data-embed-url="https://status-doctor.automagik.si/embed/chat"'));
assert.ok(embedHtml.includes('id="chat-fallback"'));
assert.ok(embedHtml.includes('mountAutomagikFrame'));
assert.ok(!html.includes('<script>alert(1)</script>'));
assert.ok(html.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
assert.ok(!html.includes('test-status-ingest-secret-1234'));
assert.ok(!html.includes('test-probe-key-1234'));

// 7. Gap 1 (Same-Origin /api/v1/doctor/chat Proxy + CF Access Service Token + Deterministic Fallback + Edge IP Rate Limit)
let capturedHeaders = null;
let capturedBody = null;
const doctorSuccessFetch = async (url, init) => {{
  capturedHeaders = init?.headers || null;
  capturedBody = JSON.parse(init?.body || '{{}}');
  return new Response(JSON.stringify({{ reply: 'Everything looks calm from Status Doctor.', mood: 'wave' }}), {{ status: 200 }});
}};
const doctorEnv = {{
  ...env,
  STATUS_DOCTOR_API_URL: 'https://status-doctor.automagik.si/doctor/chat',
  STATUS_DOCTOR_API_TOKEN: 'doc-tok-999',
  CF_ACCESS_CLIENT_ID: 'cf-client-id-abc',
  CF_ACCESS_CLIENT_SECRET: 'cf-client-secret-xyz',
}};
const docOkResp = await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/chat', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.10' }},
  body: JSON.stringify({{
    session_id: 'sess-123',
    message: 'How is Alex AI?',
    history: [{{ role: 'user', content: 'hi' }}, {{ role: 'assistant', content: 'hello' }}],
  }}),
}}), doctorEnv, {{ fetchFn: doctorSuccessFetch, rateStore: new Map() }});
assert.equal(docOkResp.status, 200);
const docOkData = await docOkResp.json();
assert.equal(docOkData.source, 'isolated_status_doctor');
assert.equal(capturedHeaders['CF-Access-Client-Id'], 'cf-client-id-abc');
assert.equal(capturedHeaders['CF-Access-Client-Secret'], 'cf-client-secret-xyz');
assert.equal(capturedHeaders['Authorization'], 'Bearer doc-tok-999');
assert.equal(capturedBody.session_id, 'sess-123');
assert.equal(capturedBody.message, 'How is Alex AI?');
assert.equal(capturedBody.history.length, 2);

// Edge IP rate limit returns 429 on 13th message in 60s window (zero KV writes)
const rlStore = new Map();
for (let i = 0; i < 12; i++) {{
  const r = await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/chat', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '198.51.100.42' }},
    body: JSON.stringify({{ message: 'ping ' + i }}),
  }}), env, {{ rateStore: rlStore, nowDate: new Date('2026-12-06T08:00:00.000Z') }});
  assert.equal(r.status, 200);
}}
const rlBlocked = await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/chat', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '198.51.100.42' }},
  body: JSON.stringify({{ message: 'one too many' }}),
}}), env, {{ rateStore: rlStore, nowDate: new Date('2026-12-06T08:00:10.000Z') }});
assert.equal(rlBlocked.status, 429);
assert.ok(Number(rlBlocked.headers.get('Retry-After')) >= 1);

// When Status Doctor errors or both LLMs fail -> deterministic edge fallback immediately
const doctorFailingFetch = async () => new Response('upstream failure', {{ status: 503 }});
const docFailResp = await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/chat', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.11' }},
  body: JSON.stringify({{ message: 'Is Alex AI up?' }}),
}}), doctorEnv, {{ fetchFn: doctorFailingFetch, rateStore: new Map() }});
assert.equal(docFailResp.status, 200);
const docFailData = await docFailResp.json();
assert.equal(docFailData.ok, true);
assert.equal(docFailData.source, 'deterministic_edge_fallback');
assert.ok(docFailData.reply.includes('Alex AI'));

// When Status Doctor throws / aborts -> deterministic edge fallback immediately
const doctorThrowFetch = async () => {{ throw new Error('AbortError'); }};
const docAbortResp = await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/ask', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.12' }},
  body: JSON.stringify({{ question: 'status' }}),
}}), doctorEnv, {{ fetchFn: doctorThrowFetch, rateStore: new Map() }});
assert.equal(docAbortResp.status, 200);
const docAbortData = await docAbortResp.json();
assert.equal(docAbortData.source, 'deterministic_edge_fallback');

// 8. Gap 2 (Two-Vantage Incident Confirmation via POST /internal/vantage-probe)
// 8a. Fail-closed without Bearer auth
const unauthVantage = await handleRequest(new Request('https://status.automagik.si/internal/vantage-probe', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json' }},
  body: JSON.stringify({{ results: [{{ id: 'llm-gateway', ok: true }}] }}),
}}), env);
assert.equal(unauthVantage.status, 401);

// 8b. Second vantage reports llm-gateway healthy at 08:02Z (while Edge fails 2x at 08:02Z & 08:04Z -> single-vantage blip suppressed!)
const t0 = new Date('2026-12-06T08:02:00.000Z');
const svHealthyResp = await handleRequest(new Request('https://status.automagik.si/internal/vantage-probe', {{
  method: 'POST',
  headers: {{ Authorization: 'Bearer test-status-ingest-secret-1234', 'Content-Type': 'application/json' }},
  body: JSON.stringify({{
    vantage: 'isolated_status_doctor',
    results: [{{ id: 'llm-gateway', ok: true, status: 200, latencyMs: 140 }}],
  }}),
}}), env, {{ nowDate: t0 }});
assert.equal(svHealthyResp.status, 200);

const edgeLlmFailFetch = async (url) => {{
  if (url.includes('llm.automagik.si')) return new Response('bad gateway', {{ status: 502 }});
  return healthyFetch(url);
}};
await runScheduledProbes(env, {{ fetchFn: edgeLlmFailFetch, nowIso: '2026-12-06T08:02:30.000Z' }});
await runScheduledProbes(env, {{ fetchFn: edgeLlmFailFetch, nowIso: '2026-12-06T08:04:30.000Z' }});

let snap = await (await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env, {{ nowDate: new Date('2026-12-06T08:04:30.000Z') }})).json();
assert.equal(snap.schema_version, '2.1');
assert.equal(snap.second_vantage.active, true);
assert.equal(snap.incidents.filter((i) => i.id === 'edge-auto-llm-gateway' && i.status !== 'resolved').length, 0);
assert.equal(snap.components.find((c) => c.id === 'llm-gateway').vantage_confirmation, 'single_vantage_unconfirmed');

// 8c. Now second vantage ALSO sees llm-gateway down -> incident opens immediately with two_vantage_confirmed!
const svDownResp = await handleRequest(new Request('https://status.automagik.si/internal/vantage-probe', {{
  method: 'POST',
  headers: {{ Authorization: 'Bearer test-status-ingest-secret-1234', 'Content-Type': 'application/json' }},
  body: JSON.stringify({{
    vantage: 'isolated_status_doctor',
    results: [{{ id: 'llm-gateway', ok: false, status: 502, detail: 'Bad Gateway' }}],
  }}),
}}), env, {{ nowDate: new Date('2026-12-06T08:05:00.000Z') }});
assert.equal(svDownResp.status, 200);

snap = await (await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env, {{ nowDate: new Date('2026-12-06T08:05:00.000Z') }})).json();
const autoInc = snap.incidents.find((i) => i.id === 'edge-auto-llm-gateway' && i.status !== 'resolved');
assert.ok(autoInc, 'expected two-vantage confirmed auto-incident to open');
assert.equal(autoInc.source, 'two_vantage_confirmed');
assert.equal(snap.components.find((c) => c.id === 'llm-gateway').vantage_confirmation, 'two_vantage_confirmed');

// 8d. Both recover -> incident auto-resolves!
await runScheduledProbes(env, {{ fetchFn: healthyFetch, nowIso: '2026-12-06T08:07:00.000Z' }});
// Still open until second vantage agrees it recovered
snap = await (await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env, {{ nowDate: new Date('2026-12-06T08:07:00.000Z') }})).json();
assert.equal(snap.incidents.find((i) => i.id === 'edge-auto-llm-gateway').status, 'investigating');

await handleRequest(new Request('https://status.automagik.si/internal/vantage-probe', {{
  method: 'POST',
  headers: {{ Authorization: 'Bearer test-status-ingest-secret-1234', 'Content-Type': 'application/json' }},
  body: JSON.stringify({{
    vantage: 'isolated_status_doctor',
    results: [{{ id: 'llm-gateway', ok: true, status: 200, latencyMs: 110 }}],
  }}),
}}), env, {{ nowDate: new Date('2026-12-06T08:07:30.000Z') }});
snap = await (await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env, {{ nowDate: new Date('2026-12-06T08:07:30.000Z') }})).json();
assert.equal(snap.incidents.find((i) => i.id === 'edge-auto-llm-gateway').status, 'resolved');
assert.equal(snap.components.find((c) => c.id === 'llm-gateway').vantage_confirmation, 'agree_healthy');

// 8e. Home-ISP blip on second vantage alone (Edge healthy, second vantage fails) -> NO incident opens, single_vantage_unconfirmed!
await handleRequest(new Request('https://status.automagik.si/internal/vantage-probe', {{
  method: 'POST',
  headers: {{ Authorization: 'Bearer test-status-ingest-secret-1234', 'Content-Type': 'application/json' }},
  body: JSON.stringify({{
    vantage: 'isolated_status_doctor',
    results: [{{ id: 'automagik-id', ok: false, status: 0, detail: 'ISP blip' }}],
  }}),
}}), env, {{ nowDate: new Date('2026-12-06T08:08:00.000Z') }});
snap = await (await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env, {{ nowDate: new Date('2026-12-06T08:08:00.000Z') }})).json();
assert.equal(snap.incidents.filter((i) => i.id === 'edge-auto-automagik-id' && i.status !== 'resolved').length, 0);
assert.equal(snap.components.find((c) => c.id === 'automagik-id').vantage_confirmation, 'single_vantage_unconfirmed');

// 8f. Second vantage goes stale (>10m) -> Edge requires 3 consecutive failures before opening cloudflare_edge_probe incident
const edgeArcaFailFetch = async (url) => {{
  if (url.includes('arca.automagik.si')) return new Response('down', {{ status: 503 }});
  return healthyFetch(url);
}};
await runScheduledProbes(env, {{ fetchFn: edgeArcaFailFetch, nowIso: '2026-12-06T08:25:00.000Z' }});
await runScheduledProbes(env, {{ fetchFn: edgeArcaFailFetch, nowIso: '2026-12-06T08:27:00.000Z' }});
snap = await (await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env, {{ nowDate: new Date('2026-12-06T08:27:00.000Z') }})).json();
assert.equal(snap.second_vantage.active, false);
assert.equal(snap.incidents.filter((i) => i.id === 'edge-auto-arca-cloud' && i.status !== 'resolved').length, 0);

await runScheduledProbes(env, {{ fetchFn: edgeArcaFailFetch, nowIso: '2026-12-06T08:29:00.000Z' }});
snap = await (await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env, {{ nowDate: new Date('2026-12-06T08:29:00.000Z') }})).json();
const staleFallbackInc = snap.incidents.find((i) => i.id === 'edge-auto-arca-cloud' && i.status !== 'resolved');
assert.ok(staleFallbackInc, 'expected 3-failure edge fallback incident when second vantage is stale');
assert.equal(staleFallbackInc.source, 'cloudflare_edge_probe');
assert.equal(snap.components.find((c) => c.id === 'arca-cloud').vantage_confirmation, 'edge_only');

// 9. Uber-style 0.0-5.0 Doctor helpfulness rating via POST /api/v1/doctor/feedback
// Initially honest null score (0 votes -> "New", never fabricated 5.0!)
snap = await (await handleRequest(new Request('https://status.automagik.si/api/v1/status.json'), env)).json();
assert.equal(snap.doctor_rating.score, null);
assert.equal(snap.doctor_rating.total, 0);

// Invalid vote -> 400
const badVote = await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/feedback', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.50' }},
  body: JSON.stringify({{ vote: 'maybe', turn_id: 'turn-bad' }}),
}}), env, {{ rateStore: new Map() }});
assert.equal(badVote.status, 400);

// 1st vote: up -> 5.0 (1)
const v1 = await (await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/feedback', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.51' }},
  body: JSON.stringify({{ vote: 'up', turn_id: 'turn-a' }}),
}}), env, {{ rateStore: new Map() }})).json();
assert.equal(v1.duplicate, false);
assert.equal(v1.rating.score, 5.0);
assert.equal(v1.rating.total, 1);

// Duplicate vote on same turn_id -> ignored, count unchanged!
const v1Dup = await (await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/feedback', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.51' }},
  body: JSON.stringify({{ vote: 'up', turn_id: 'turn-a' }}),
}}), env, {{ rateStore: new Map() }})).json();
assert.equal(v1Dup.duplicate, true);
assert.equal(v1Dup.rating.total, 1);

// 2nd vote: down -> 2.5 (2); 3rd & 4th votes: up -> 3.8 (4)
await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/feedback', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.52' }},
  body: JSON.stringify({{ vote: 'down', turn_id: 'turn-b' }}),
}}), env, {{ rateStore: new Map() }});
await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/feedback', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.53' }},
  body: JSON.stringify({{ vote: 'up', turn_id: 'turn-c' }}),
}}), env, {{ rateStore: new Map() }});
const v4 = await (await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/feedback', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.54' }},
  body: JSON.stringify({{ vote: 'up', turn_id: 'turn-d' }}),
}}), env, {{ rateStore: new Map() }})).json();
assert.equal(v4.rating.up, 3);
assert.equal(v4.rating.down, 1);
assert.equal(v4.rating.total, 4);
assert.equal(v4.rating.score, 3.8);

// Rated HTML shows Uber-driver-style profile badge '3.8 (4)' and FAB badge '★ 3.8'
const ratedHtml = await (await handleRequest(new Request('https://status.automagik.si/'), env)).text();
assert.ok(ratedHtml.includes('3.8 (4)'));
assert.ok(ratedHtml.includes('★ 3.8'));

// Chat reply returns a fresh turn_id + live doctor_rating
const chatTurn = await (await handleRequest(new Request('https://status.automagik.si/api/v1/doctor/chat', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': '203.0.113.55' }},
  body: JSON.stringify({{ message: 'Is Sign-In up?' }}),
}}), env, {{ rateStore: new Map() }})).json();
assert.ok(chatTurn.turn_id && chatTurn.turn_id.startsWith('turn-'));
assert.equal(chatTurn.doctor_rating.score, 3.8);

// 10. Atom feed & SVG badge valid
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
