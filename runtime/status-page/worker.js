/**
 * Sovereign Cloudflare Edge Status Page for `https://status.automagik.si`
 *
 * Independent failure domain on Cloudflare Workers + KV:
 * - Cron (`* * * * *`) probes all Automagik public endpoints & Alex model tiers every 60s
 * - Stores rolling 90-day daily uptime buckets (honest `no_data` for unprobed days — zero fake history)
 * - Auto-opens & auto-resolves edge-detected incidents if origin goes dark, AND accepts
 *   authenticated S7 incident webhooks from Akasha (`POST /internal/incidents`)
 * - Serves Automagik Design System HTML (`/`), JSON API (`/api/v1/status.json`, `/api/v1/components.json`),
 *   Atom RSS feed (`/feed.xml`), and embeddable SVG badge (`/badge.svg`).
 */

export const DEFAULT_GROUPS = [
  { id: "llm_cloud", name: "LLM Cloud & Alex API", description: "Inference gateway at https://llm.automagik.si/v1" },
  { id: "identity", name: "Automagik ID", description: "Unified OIDC & Passkey provider at https://id.automagik.si" },
  { id: "cloud_platforms", name: "Arca Cloud & Automagik Web", description: "Arca Cloud, /open.json ledger, and Automagik web" },
  { id: "benchmarks", name: "Open Benchmarks", description: "Public evaluation & leaderboard services" },
];

export const DEFAULT_SERVICES = [
  { id: "llm-gateway", group: "llm_cloud", name: "Chat Completions Gateway (Readiness)", probe_type: "http_get", url: "https://llm.automagik.si/health/readiness", expected_status: [200], degraded_latency_ms: 2000 },
  { id: "llm-auth-gate", group: "llm_cloud", name: "LLM Auth Gate & CLI OIDC", probe_type: "http_get", url: "https://llm.automagik.si/health/liveliness", expected_status: [200], degraded_latency_ms: 2000 },
  { id: "alex-auto", group: "llm_cloud", name: "Alex Auto (Cache-Aware Router)", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "alex-fast", group: "llm_cloud", name: "Alex Fast (Solo Speed Tier)", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-fast", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "alex-eco", group: "llm_cloud", name: "Alex Eco (Fair-Economics Pool)", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-eco", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "alex-swarm", group: "llm_cloud", name: "Alex Swarm (Multi-Agent Pool)", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-swarm", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "alex-voice", group: "llm_cloud", name: "Alex Voice (Sub-100ms Realtime)", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-voice", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 2000 },
  { id: "alex-vision", group: "llm_cloud", name: "Alex Vision (Multimodal)", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-vision", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3500 },
  { id: "alex-free", group: "llm_cloud", name: "Alex Free ($0 Spare Capacity)", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-free", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3500 },
  { id: "alex-cyber", group: "llm_cloud", name: "Alex Cyber (Blue / Red · Zero-Retention)", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-cyber-blue", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "automagik-id", group: "identity", name: "Automagik ID (OIDC Discovery & Passkey)", probe_type: "http_get", url: "https://id.automagik.si/.well-known/openid-configuration", expected_status: [200], must_contain: "authorization_endpoint", degraded_latency_ms: 2500 },
  { id: "arca-cloud", group: "cloud_platforms", name: "Arca Cloud Control Plane", probe_type: "http_get", url: "https://arca.automagik.si/status/", expected_status: [200], degraded_latency_ms: 2500 },
  { id: "arca-open-json", group: "cloud_platforms", name: "Open Transparency Ledger (/open.json)", probe_type: "http_get", url: "https://arca.automagik.si/open.json", expected_status: [200], must_contain: "models", degraded_latency_ms: 2500 },
  { id: "automagik-web", group: "cloud_platforms", name: "Automagik Web & Alexandria", probe_type: "http_get", url: "https://automagik.si", expected_status: [200], degraded_latency_ms: 2500 },
  { id: "realism-mark", group: "benchmarks", name: "Realism Mark Arena & Leaderboard", probe_type: "http_get", url: "https://realism.automagik.si", expected_status: [200], degraded_latency_ms: 2500 },
];

const KV_STATE_KEY = "status:state:v1";
const HISTORY_DAYS = 90;
const USER_AGENT = "automagik-status-edge/1.0 (+https://status.automagik.si)";

export function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function dayKeyFromIso(iso) {
  return String(iso).slice(0, 10);
}

export function lastNDays(nowDate, count = HISTORY_DAYS) {
  const days = [];
  const base = new Date(Date.UTC(nowDate.getUTCFullYear(), nowDate.getUTCMonth(), nowDate.getUTCDate()));
  for (let i = count - 1; i >= 0; i -= 1) {
    const d = new Date(base.getTime() - i * 86400000);
    days.push(d.toISOString().slice(0, 10));
  }
  return days;
}

export function classifyProbe({ ok, status, latencyMs, degradedLatencyMs = 3000 }) {
  if (!ok) return "outage";
  if (typeof latencyMs === "number" && latencyMs > degradedLatencyMs) return "degraded";
  return "operational";
}

export function computeDayState(bucket) {
  if (!bucket || !bucket.total) {
    return { status: "no_data", uptimePct: null, avgLatencyMs: null, total: 0 };
  }
  const upCount = (bucket.operational || 0) + (bucket.degraded || 0);
  const uptimePct = Number(((upCount / bucket.total) * 100).toFixed(2));
  const avgLatencyMs = bucket.latencyCount ? Math.round(bucket.latencySumMs / bucket.latencyCount) : null;
  let status = "operational";
  if (uptimePct < 95.0) status = "outage";
  else if (uptimePct < 99.5 || (bucket.degraded || 0) > bucket.total * 0.25) status = "degraded";
  return { status, uptimePct, avgLatencyMs, total: bucket.total };
}

export function computeOverallStatus(components, incidents) {
  const activeIncidents = (incidents || []).filter((inc) => inc.status !== "resolved");
  const states = components.map((c) => c.current_status);
  const outageCount = states.filter((s) => s === "outage").length;
  const degradedCount = states.filter((s) => s === "degraded").length;
  const hasCriticalIncident = activeIncidents.some((i) => i.impact === "critical" || i.impact === "major");

  if (outageCount >= 3 || (outageCount >= 1 && components.some((c) => c.id === "llm-gateway" && c.current_status === "outage"))) {
    return { code: "major_outage", label: "Major Service Outage" };
  }
  if (outageCount >= 1 || hasCriticalIncident) {
    return { code: "partial_outage", label: "Partial System Outage" };
  }
  if (degradedCount >= 1 || activeIncidents.length > 0) {
    return { code: "degraded", label: "Degraded Performance" };
  }
  if (states.every((s) => s === "no_data")) {
    return { code: "initializing", label: "Monitoring Initializing" };
  }
  return { code: "operational", label: "All Systems Operational" };
}

function emptyState() {
  return {
    schema_version: "1.0",
    updated_at: null,
    components: {},
    incidents: [],
  };
}

export async function loadState(kv) {
  if (!kv) return emptyState();
  const raw = await kv.get(KV_STATE_KEY);
  if (!raw) return emptyState();
  try {
    const parsed = JSON.parse(raw);
    return {
      schema_version: "1.0",
      updated_at: parsed.updated_at || null,
      components: parsed.components && typeof parsed.components === "object" ? parsed.components : {},
      incidents: Array.isArray(parsed.incidents) ? parsed.incidents : [],
    };
  } catch {
    return emptyState();
  }
}

export async function saveState(kv, state) {
  if (!kv) return;
  await kv.put(KV_STATE_KEY, JSON.stringify(state));
}

function constantTimeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string" || a.length === 0 || a.length !== b.length) {
    return false;
  }
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

function authorizeInternal(request, secret) {
  if (!secret || typeof secret !== "string" || secret.length < 8) return false;
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return false;
  return constantTimeEqual(auth.slice(7).trim(), secret);
}

export async function probeService(service, { fetchFn = fetch, apiKey = "", cachedModels = null, cachedOpenJson = null } = {}) {
  const started = Date.now();
  const timeoutMs = 8000;

  // Reuse batched /v1/models or /open.json lookup for llm_model tiers to avoid N redundant requests
  if (service.probe_type === "llm_model") {
    if (cachedModels && cachedModels.checked) {
      const found = cachedModels.models.has(service.model_id);
      const ok = cachedModels.ok && found;
      const state = classifyProbe({
        ok,
        status: cachedModels.status,
        latencyMs: cachedModels.latencyMs,
        degradedLatencyMs: service.degraded_latency_ms,
      });
      return {
        id: service.id,
        ok,
        status: cachedModels.status,
        state,
        latencyMs: cachedModels.latencyMs,
        detail: ok ? `model ${service.model_id} active` : (cachedModels.ok ? `model ${service.model_id} missing from /v1/models` : cachedModels.error || "gateway unreachable"),
      };
    }
    if (cachedOpenJson && cachedOpenJson.checked) {
      if (cachedOpenJson.ok && cachedOpenJson.models.size === 0) {
        return {
          id: service.id,
          ok: true,
          status: cachedOpenJson.status,
          state: "no_data",
          latencyMs: cachedOpenJson.latencyMs,
          detail: "set STATUS_PROBE_API_KEY for direct /v1/models tier check",
        };
      }
      const found = cachedOpenJson.models.has(service.model_id);
      const ok = cachedOpenJson.ok && found;
      const state = classifyProbe({
        ok,
        status: cachedOpenJson.status,
        latencyMs: cachedOpenJson.latencyMs,
        degradedLatencyMs: service.degraded_latency_ms,
      });
      return {
        id: service.id,
        ok,
        status: cachedOpenJson.status,
        state,
        latencyMs: cachedOpenJson.latencyMs,
        detail: ok ? `listed live in /open.json` : (cachedOpenJson.error || `model ${service.model_id} unavailable`),
      };
    }
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers = { "User-Agent": USER_AGENT, Accept: "application/json,text/html,*/*" };
    if (apiKey && service.probe_type === "llm_model") {
      headers.Authorization = `Bearer ${apiKey}`;
    }
    const resp = await fetchFn(service.url, { method: "GET", headers, signal: controller.signal });
    const latencyMs = Date.now() - started;
    const expected = service.expected_status || [200];
    let ok = expected.includes(resp.status);
    let detail = `HTTP ${resp.status}`;
    if (ok && service.must_contain) {
      const body = await resp.text();
      if (!body.includes(service.must_contain)) {
        ok = false;
        detail = `missing expected token "${service.must_contain}"`;
      }
    }
    return {
      id: service.id,
      ok,
      status: resp.status,
      state: classifyProbe({ ok, status: resp.status, latencyMs, degradedLatencyMs: service.degraded_latency_ms }),
      latencyMs,
      detail,
    };
  } catch (err) {
    return {
      id: service.id,
      ok: false,
      status: 0,
      state: "outage",
      latencyMs: Date.now() - started,
      detail: err && err.name === "AbortError" ? "timeout" : String(err?.message || err || "network error"),
    };
  } finally {
    clearTimeout(timer);
  }
}

export function recordProbeBatch(state, results, nowIso, { consecutiveThreshold = 2 } = {}) {
  const day = dayKeyFromIso(nowIso);
  const keepDays = new Set(lastNDays(new Date(nowIso), HISTORY_DAYS));
  state.updated_at = nowIso;

  for (const res of results) {
    const existing = state.components[res.id] || {
      current_status: "no_data",
      last_checked_at: null,
      last_latency_ms: null,
      last_http_status: null,
      last_detail: "",
      consecutive_failures: 0,
      days: {},
    };
    existing.current_status = res.state;
    existing.last_checked_at = nowIso;
    existing.last_latency_ms = res.latencyMs;
    existing.last_http_status = res.status;
    existing.last_detail = res.detail || "";
    existing.consecutive_failures = res.ok ? 0 : (existing.consecutive_failures || 0) + 1;

    if (res.state !== "no_data") {
      const b = existing.days[day] || { total: 0, operational: 0, degraded: 0, outage: 0, latencySumMs: 0, latencyCount: 0 };
      b.total += 1;
      b[res.state] = (b[res.state] || 0) + 1;
      if (typeof res.latencyMs === "number" && res.latencyMs >= 0) {
        b.latencySumMs += res.latencyMs;
        b.latencyCount += 1;
      }
      existing.days[day] = b;
    }

    // Prune days outside rolling 90-day window
    for (const dk of Object.keys(existing.days)) {
      if (!keepDays.has(dk)) delete existing.days[dk];
    }
    state.components[res.id] = existing;

    // Autonomous edge incident detection & auto-resolution (survives origin outage!)
    const autoId = `edge-auto-${res.id}`;
    const openAuto = state.incidents.find((inc) => inc.id === autoId && inc.status !== "resolved");
    if (!res.ok && existing.consecutive_failures >= consecutiveThreshold) {
      if (!openAuto) {
        state.incidents.unshift({
          id: autoId,
          title: `${res.id} unreachable from Cloudflare Edge`,
          status: "investigating",
          impact: res.id === "llm-gateway" || res.id === "automagik-id" ? "major" : "minor",
          components: [res.id],
          source: "cloudflare_edge_probe",
          created_at: nowIso,
          updated_at: nowIso,
          resolved_at: null,
          updates: [{ at: nowIso, status: "investigating", message: `Edge probe failed (${res.detail || "unreachable"}) across ${existing.consecutive_failures} consecutive checks.` }],
        });
      }
    } else if (res.ok && openAuto) {
      openAuto.status = "resolved";
      openAuto.updated_at = nowIso;
      openAuto.resolved_at = nowIso;
      openAuto.updates.unshift({ at: nowIso, status: "resolved", message: `Edge probe recovered (${res.detail || "HTTP 200"} in ${res.latencyMs}ms).` });
    }
  }

  // Keep bounded incident history (latest 50)
  state.incidents = state.incidents.slice(0, 50);
  return state;
}

export function ingestIncident(state, payload, nowIso) {
  const id = String(payload.id || `inc-${Date.now()}`).trim();
  const title = String(payload.title || "").trim();
  if (!title) throw new Error("Incident title is required");
  const status = ["investigating", "identified", "monitoring", "resolved"].includes(payload.status) ? payload.status : "investigating";
  const impact = ["none", "minor", "major", "critical"].includes(payload.impact) ? payload.impact : "minor";
  const components = Array.isArray(payload.components) ? payload.components.map(String) : [];
  const message = String(payload.message || title).trim();

  let existing = state.incidents.find((inc) => inc.id === id);
  if (existing) {
    existing.title = title;
    existing.status = status;
    existing.impact = impact;
    if (components.length) existing.components = components;
    existing.updated_at = nowIso;
    if (status === "resolved") existing.resolved_at = nowIso;
    existing.updates.unshift({ at: nowIso, status, message });
    existing.updates = existing.updates.slice(0, 25);
  } else {
    existing = {
      id,
      title,
      status,
      impact,
      components,
      source: String(payload.source || "akasha_s7"),
      created_at: nowIso,
      updated_at: nowIso,
      resolved_at: status === "resolved" ? nowIso : null,
      updates: [{ at: nowIso, status, message }],
    };
    state.incidents.unshift(existing);
    state.incidents = state.incidents.slice(0, 50);
  }
  state.updated_at = nowIso;
  return existing;
}

export async function runScheduledProbes(env, { fetchFn = fetch, services = DEFAULT_SERVICES, nowIso = new Date().toISOString() } = {}) {
  const state = await loadState(env?.STATUS_KV);
  const apiKey = env?.STATUS_PROBE_API_KEY || "";

  // Batch fetch /v1/models (if probe API key present) or fallback to public /open.json
  let cachedModels = null;
  let cachedOpenJson = null;
  if (apiKey) {
    const t0 = Date.now();
    try {
      const resp = await fetchFn("https://llm.automagik.si/v1/models", {
        headers: { Authorization: `Bearer ${apiKey}`, "User-Agent": USER_AGENT },
      });
      const latencyMs = Date.now() - t0;
      if (resp.status === 200) {
        const doc = await resp.json();
        const ids = new Set((doc?.data || []).map((m) => String(m.id)));
        cachedModels = { checked: true, ok: true, status: 200, latencyMs, models: ids };
      } else {
        cachedModels = { checked: true, ok: false, status: resp.status, latencyMs, models: new Set(), error: `HTTP ${resp.status}` };
      }
    } catch (err) {
      cachedModels = { checked: true, ok: false, status: 0, latencyMs: Date.now() - t0, models: new Set(), error: String(err?.message || err) };
    }
  } else {
    const t0 = Date.now();
    try {
      const resp = await fetchFn("https://arca.automagik.si/open.json", {
        headers: { "User-Agent": USER_AGENT },
      });
      const latencyMs = Date.now() - t0;
      if (resp.status === 200) {
        const doc = await resp.json();
        const list = Array.isArray(doc?.models)
          ? doc.models
          : (Array.isArray(doc?.alexandria?.models) ? doc.alexandria.models : []);
        const ids = new Set(list.map((m) => String(m.id)));
        cachedOpenJson = { checked: true, ok: true, status: 200, latencyMs, models: ids };
      } else {
        cachedOpenJson = { checked: true, ok: false, status: resp.status, latencyMs, models: new Set(), error: `HTTP ${resp.status}` };
      }
    } catch (err) {
      cachedOpenJson = { checked: true, ok: false, status: 0, latencyMs: Date.now() - t0, models: new Set(), error: String(err?.message || err) };
    }
  }

  const results = await Promise.all(
    services.map((svc) => probeService(svc, { fetchFn, apiKey, cachedModels, cachedOpenJson }))
  );
  recordProbeBatch(state, results, nowIso);
  await saveState(env?.STATUS_KV, state);
  return { state, results };
}

export function buildPublicSnapshot(state, { groups = DEFAULT_GROUPS, services = DEFAULT_SERVICES, nowDate = new Date() } = {}) {
  const daysList = lastNDays(nowDate, HISTORY_DAYS);
  const components = services.map((svc) => {
    const rec = state.components[svc.id] || { current_status: "no_data", last_checked_at: null, last_latency_ms: null, days: {} };
    let totalChecks = 0;
    let totalUp = 0;
    const history = daysList.map((dk) => {
      const b = rec.days?.[dk];
      const summary = computeDayState(b);
      if (b && b.total) {
        totalChecks += b.total;
        totalUp += (b.operational || 0) + (b.degraded || 0);
      }
      return { date: dk, status: summary.status, uptime_pct: summary.uptimePct, avg_latency_ms: summary.avgLatencyMs, samples: summary.total };
    });
    const uptime90d = totalChecks > 0 ? Number(((totalUp / totalChecks) * 100).toFixed(2)) : null;
    return {
      id: svc.id,
      group: svc.group,
      name: svc.name,
      current_status: rec.current_status || "no_data",
      uptime_90d_pct: uptime90d,
      last_latency_ms: rec.last_latency_ms ?? null,
      last_checked_at: rec.last_checked_at ?? null,
      history,
    };
  });

  const overall = computeOverallStatus(components, state.incidents);
  return {
    schema_version: "1.0",
    domain: "status.automagik.si",
    updated_at: state.updated_at || nowDate.toISOString(),
    overall,
    groups,
    components,
    incidents: state.incidents,
  };
}

export function renderBadgeSvg(overall) {
  const colorMap = {
    operational: "#2E6B4B",
    degraded: "#B45309",
    partial_outage: "#C53030",
    major_outage: "#991B1B",
    initializing: "#475569",
  };
  const bg = colorMap[overall.code] || "#475569";
  const label = escapeHtml(overall.label);
  return `<svg xmlns="http://www.w3.org/2000/svg" width="248" height="24" role="img" aria-label="Automagik Status: ${label}">
  <rect width="104" height="24" rx="4" fill="#1e1923"/>
  <rect x="100" width="148" height="24" rx="4" fill="${bg}"/>
  <rect x="100" width="4" height="24" fill="${bg}"/>
  <g fill="#f3e9dd" font-family="system-ui,-apple-system,sans-serif" font-size="11" font-weight="600">
    <text x="10" y="16">Automagik</text>
    <text x="112" y="16">${label}</text>
  </g>
</svg>`;
}

export function renderAtomFeed(snapshot) {
  const updated = escapeHtml(snapshot.updated_at);
  const entries = (snapshot.incidents || []).slice(0, 20).map((inc) => {
    const latest = (inc.updates || [])[0];
    return `  <entry>
    <id>urn:automagik:status:incident:${escapeHtml(inc.id)}</id>
    <title>[${escapeHtml(inc.status.toUpperCase())}] ${escapeHtml(inc.title)}</title>
    <updated>${escapeHtml(inc.updated_at || snapshot.updated_at)}</updated>
    <link href="https://status.automagik.si/#incident-${escapeHtml(inc.id)}"/>
    <summary>${escapeHtml(latest ? latest.message : inc.title)}</summary>
  </entry>`;
  }).join("\n");

  return `<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Automagik Status — Incident Feed</title>
  <id>https://status.automagik.si/feed.xml</id>
  <updated>${updated}</updated>
  <link href="https://status.automagik.si/" rel="alternate"/>
  <link href="https://status.automagik.si/feed.xml" rel="self"/>
${entries}
</feed>`;
}

export function renderStatusHtml(snapshot) {
  const statusLabels = {
    operational: "Operational",
    degraded: "Degraded",
    outage: "Outage",
    no_data: "No data yet",
  };
  const bannerClass = `banner-${escapeHtml(snapshot.overall.code)}`;

  const groupsHtml = snapshot.groups.map((grp) => {
    const comps = snapshot.components.filter((c) => c.group === grp.id);
    const rows = comps.map((c) => {
      const bars = c.history.map((d) => {
        const tip = d.uptime_pct === null
          ? `${d.date} — No probe data recorded`
          : `${d.date} — ${d.uptime_pct}% uptime (${d.avg_latency_ms ?? "—"}ms avg, ${d.samples} probes)`;
        return `<span class="bar bar-${escapeHtml(d.status)}" title="${escapeHtml(tip)}"></span>`;
      }).join("");
      const uptimeText = c.uptime_90d_pct === null ? "Collecting…" : `${c.uptime_90d_pct.toFixed(2)}% uptime`;
      const latText = c.last_latency_ms === null ? "" : `${c.last_latency_ms} ms`;
      return `<div class="component">
        <div class="comp-head">
          <span class="comp-name">${escapeHtml(c.name)}</span>
          <span class="comp-meta">
            ${latText ? `<span class="lat">${escapeHtml(latText)}</span>` : ""}
            <span class="pill pill-${escapeHtml(c.current_status)}">${escapeHtml(statusLabels[c.current_status] || c.current_status)}</span>
          </span>
        </div>
        <div class="bars" aria-label="90-day uptime history for ${escapeHtml(c.name)}">${bars}</div>
        <div class="bar-legend"><span>90 days ago</span><span class="uptime-num">${escapeHtml(uptimeText)}</span><span>Today</span></div>
      </div>`;
    }).join("\n");

    return `<section class="group-card">
      <div class="group-head">
        <h2>${escapeHtml(grp.name)}</h2>
        <p>${escapeHtml(grp.description)}</p>
      </div>
      ${rows}
    </section>`;
  }).join("\n");

  const incidentsHtml = (snapshot.incidents || []).length
    ? snapshot.incidents.slice(0, 10).map((inc) => {
        const updates = (inc.updates || []).slice(0, 5).map((u) =>
          `<li><span class="inc-tag">${escapeHtml(u.status)}</span> <span class="inc-time">${escapeHtml(u.at)}</span> — ${escapeHtml(u.message)}</li>`
        ).join("");
        return `<article class="incident" id="incident-${escapeHtml(inc.id)}">
          <div class="inc-head">
            <h3>${escapeHtml(inc.title)}</h3>
            <span class="pill pill-${inc.status === "resolved" ? "operational" : "outage"}">${escapeHtml(inc.status)}</span>
          </div>
          <ul class="inc-updates">${updates}</ul>
        </article>`;
      }).join("\n")
    : `<p class="empty-incidents">No incidents reported in the current window. Independent 60-second edge probes are active.</p>`;

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Automagik Status — ${escapeHtml(snapshot.overall.label)}</title>
  <link rel="alternate" type="application/atom+xml" title="Automagik Status Feed" href="/feed.xml"/>
  <style>
    :root{color-scheme:dark light;--bg:#1e1923;--paper:#2b2431;--sunk:#18141c;--ink:#f3e9dd;--muted:rgba(243,233,221,.72);--line:rgba(243,233,221,.12);--accent:#7fd8ea;--ok:#34d399;--warn:#fbbf24;--bad:#f87171;--nodata:rgba(243,233,221,.16);--head:Manrope,"DM Sans",system-ui,-apple-system,sans-serif;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
    @media (prefers-color-scheme:light){:root{--bg:#f6eee2;--paper:#fffdf9;--sunk:#efe5d6;--ink:#3c3049;--muted:rgba(60,48,73,.72);--line:rgba(60,48,73,.14);--accent:#007087;--ok:#2E6B4B;--warn:#b45309;--bad:#c53030;--nodata:rgba(60,48,73,.14)}}
    *{box-sizing:border-box}
    body{margin:0;background:var(--bg);color:var(--ink);font:400 15px/1.55 var(--head);-webkit-font-smoothing:antialiased}
    .wrap{max-width:920px;margin:0 auto;padding:34px 20px 64px}
    header{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:24px}
    .brand{font-size:20px;font-weight:700;letter-spacing:-.02em}
    .brand span{color:var(--accent);font-weight:500}
    nav{display:flex;gap:12px;flex-wrap:wrap;font-size:13px}
    nav a{color:var(--muted);text-decoration:none;padding:6px 10px;border:1px solid var(--line);border-radius:8px}
    nav a:hover{color:var(--ink);border-color:var(--accent)}
    .banner{padding:20px 24px;border-radius:14px;border:1px solid var(--line);margin-bottom:28px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;background:var(--paper)}
    .banner h1{margin:0;font-size:22px;display:flex;align-items:center;gap:10px}
    .dot{width:12px;height:12px;border-radius:50%;display:inline-block}
    .banner-operational .dot{background:var(--ok)}
    .banner-degraded .dot{background:var(--warn)}
    .banner-partial_outage .dot,.banner-major_outage .dot{background:var(--bad)}
    .banner-initializing .dot{background:var(--accent)}
    .updated{font:500 12px/1 var(--mono);color:var(--muted)}
    .group-card{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin-bottom:18px}
    .group-head{margin-bottom:14px;border-bottom:1px solid var(--line);padding-bottom:12px}
    .group-head h2{margin:0 0 2px;font-size:16px}
    .group-head p{margin:0;font-size:13px;color:var(--muted)}
    .component{padding:12px 0;border-bottom:1px solid var(--line)}
    .component:last-child{border-bottom:0;padding-bottom:0}
    .comp-head{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:8px;flex-wrap:wrap}
    .comp-name{font-weight:600;font-size:14px}
    .comp-meta{display:flex;align-items:center;gap:10px}
    .lat{font:500 12px/1 var(--mono);color:var(--muted)}
    .pill{font:600 11px/1 var(--mono);padding:4px 8px;border-radius:999px;text-transform:uppercase;letter-spacing:.03em}
    .pill-operational{background:color-mix(in srgb,var(--ok) 18%,transparent);color:var(--ok)}
    .pill-degraded{background:color-mix(in srgb,var(--warn) 18%,transparent);color:var(--warn)}
    .pill-outage{background:color-mix(in srgb,var(--bad) 20%,transparent);color:var(--bad)}
    .pill-no_data{background:var(--nodata);color:var(--muted)}
    .bars{display:grid;grid-template-columns:repeat(90,1fr);gap:2px;height:28px}
    .bar{border-radius:2px;background:var(--nodata)}
    .bar-operational{background:var(--ok)}
    .bar-degraded{background:var(--warn)}
    .bar-outage{background:var(--bad)}
    .bar-legend{display:flex;justify-content:space-between;font:400 11px/1 var(--mono);color:var(--muted);margin-top:6px}
    .incidents-card{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin-top:24px}
    .incidents-card h2{margin:0 0 12px;font-size:16px}
    .incident{padding:12px 0;border-bottom:1px solid var(--line)}
    .incident:last-child{border-bottom:0}
    .inc-head{display:flex;justify-content:space-between;align-items:center;gap:10px}
    .inc-head h3{margin:0;font-size:14px}
    .inc-updates{margin:8px 0 0;padding-left:18px;font-size:13px;color:var(--muted)}
    .inc-tag{font:600 11px/1 var(--mono);text-transform:uppercase;color:var(--ink)}
    .inc-time{font:400 11px/1 var(--mono)}
    .empty-incidents{margin:0;font-size:13px;color:var(--muted)}
    footer{margin-top:28px;font-size:12px;color:var(--muted);display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px}
    footer a{color:var(--accent);text-decoration:none}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">automagik <span>status</span></div>
      <nav>
        <a href="/api/v1/status.json">JSON API</a>
        <a href="/feed.xml">RSS / Atom</a>
        <a href="/badge.svg">Badge SVG</a>
        <a href="https://arca.automagik.si/open.json">Open Ledger</a>
      </nav>
    </header>
    <div class="banner ${bannerClass}">
      <h1><span class="dot"></span>${escapeHtml(snapshot.overall.label)}</h1>
      <div class="updated">Updated ${escapeHtml(snapshot.updated_at)} · Sovereign Edge Probe</div>
    </div>
    ${groupsHtml}
    <section class="incidents-card">
      <h2>Incident History</h2>
      ${incidentsHtml}
    </section>
    <footer>
      <span>Independent Cloudflare Edge monitor · Unprobed days honestly shown as no-data.</span>
      <span><a href="https://automagik.si">automagik.si</a> · <a href="https://llm.automagik.si">llm.automagik.si</a> · <a href="https://id.automagik.si">id.automagik.si</a></span>
    </footer>
  </div>
</body>
</html>`;
}

export async function handleRequest(request, env, { fetchFn = fetch, nowDate = new Date() } = {}) {
  const url = new URL(request.url);
  const path = url.pathname;
  const cors = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
  };

  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: cors });
  }

  if (path === "/internal/incidents" && request.method === "POST") {
    if (!authorizeInternal(request, env?.STATUS_INGEST_SECRET)) {
      return new Response(JSON.stringify({ error: "unauthorized" }), { status: 401, headers: { ...cors, "Content-Type": "application/json" } });
    }
    try {
      const payload = await request.json();
      const state = await loadState(env?.STATUS_KV);
      const incident = ingestIncident(state, payload, nowDate.toISOString());
      await saveState(env?.STATUS_KV, state);
      return new Response(JSON.stringify({ ok: true, incident }), { status: 200, headers: { ...cors, "Content-Type": "application/json" } });
    } catch (err) {
      return new Response(JSON.stringify({ error: String(err?.message || err) }), { status: 400, headers: { ...cors, "Content-Type": "application/json" } });
    }
  }

  if (path === "/internal/probe-now" && request.method === "POST") {
    if (!authorizeInternal(request, env?.STATUS_INGEST_SECRET)) {
      return new Response(JSON.stringify({ error: "unauthorized" }), { status: 401, headers: { ...cors, "Content-Type": "application/json" } });
    }
    const { results } = await runScheduledProbes(env, { fetchFn, nowIso: nowDate.toISOString() });
    return new Response(JSON.stringify({ ok: true, probed: results.length, results }), { status: 200, headers: { ...cors, "Content-Type": "application/json" } });
  }

  const state = await loadState(env?.STATUS_KV);
  const snapshot = buildPublicSnapshot(state, { nowDate });

  if (path === "/api/v1/status.json") {
    const compact = {
      schema_version: snapshot.schema_version,
      domain: snapshot.domain,
      updated_at: snapshot.updated_at,
      overall: snapshot.overall,
      groups: snapshot.groups,
      components: snapshot.components.map(({ history, ...rest }) => rest),
      incidents: snapshot.incidents,
    };
    return new Response(JSON.stringify(compact, null, 2), {
      status: 200,
      headers: { ...cors, "Content-Type": "application/json; charset=utf-8", "Cache-Control": "public, max-age=30" },
    });
  }

  if (path === "/api/v1/components.json") {
    return new Response(JSON.stringify(snapshot, null, 2), {
      status: 200,
      headers: { ...cors, "Content-Type": "application/json; charset=utf-8", "Cache-Control": "public, max-age=30" },
    });
  }

  if (path === "/feed.xml") {
    return new Response(renderAtomFeed(snapshot), {
      status: 200,
      headers: { ...cors, "Content-Type": "application/atom+xml; charset=utf-8", "Cache-Control": "public, max-age=60" },
    });
  }

  if (path === "/badge.svg") {
    return new Response(renderBadgeSvg(snapshot.overall), {
      status: 200,
      headers: { ...cors, "Content-Type": "image/svg+xml; charset=utf-8", "Cache-Control": "public, max-age=30" },
    });
  }

  if (path === "/" || path === "/index.html") {
    return new Response(renderStatusHtml(snapshot), {
      status: 200,
      headers: { ...cors, "Content-Type": "text/html; charset=utf-8", "Cache-Control": "public, max-age=30" },
    });
  }

  return new Response("Not Found", { status: 404, headers: cors });
}

export default {
  async fetch(request, env) {
    return handleRequest(request, env);
  },
  async scheduled(_event, env, ctx) {
    ctx.waitUntil(runScheduledProbes(env));
  },
};
