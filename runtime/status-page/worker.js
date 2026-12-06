/**
 * Automagik Status (`https://status.automagik.si`) — Sovereign Cloudflare Edge Worker
 *
 * - Runs on Cloudflare Workers + KV + Static Assets (`public/assets/*` — Automagik Stage theme, Genie & Omni)
 * - Probes all public Automagik services every 2 minutes from Cloudflare Edge (independent failure domain)
 * - Plain, non-technical language for everyday visitors; honest 90-day bars (unprobed days stay neutral)
 * - Top Pinned Message Board (`POST/DELETE /internal/notices`) managed by Status Doctor / Automagik team
 * - Embedded Status Doctor (`POST /api/v1/doctor/ask`) + User Outage Reports (`POST /api/v1/reports`)
 *   with seamless handoff to Akasha's Status Doctor coworker AND resilient edge fallback if origin is down.
 */

export const DEFAULT_SERVICES = [
  // Primary human-facing services
  { id: "llm-gateway", group: "alex_ai", primary: true, name: "Alex AI", summary: "Chat, coding, voice & vision", probe_type: "http_get", url: "https://llm.automagik.si/health/readiness", expected_status: [200], degraded_latency_ms: 2000 },
  { id: "llm-auth-gate", group: "alex_ai", primary: false, name: "Alex Sign-In Gate", summary: "API & CLI sign-in", probe_type: "http_get", url: "https://llm.automagik.si/health/liveliness", expected_status: [200], degraded_latency_ms: 2000 },
  { id: "alex-auto", group: "alex_ai", primary: false, name: "Alex Auto", summary: "Everyday chat & coding", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "alex-fast", group: "alex_ai", primary: false, name: "Alex Fast", summary: "Quick replies", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-fast", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "alex-eco", group: "alex_ai", primary: false, name: "Alex Eco", summary: "Low-cost everyday tier", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-eco", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "alex-swarm", group: "alex_ai", primary: false, name: "Alex Swarm", summary: "Parallel agent tasks", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-swarm", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "alex-voice", group: "alex_ai", primary: false, name: "Alex Voice", summary: "Live voice conversations", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-voice", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 2000 },
  { id: "alex-vision", group: "alex_ai", primary: false, name: "Alex Vision", summary: "Reading images & screenshots", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-vision", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3500 },
  { id: "alex-free", group: "alex_ai", primary: false, name: "Alex Free", summary: "Free community tier", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-free", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3500 },
  { id: "alex-cyber", group: "alex_ai", primary: false, name: "Alex Cyber", summary: "Security checks", probe_type: "llm_model", url: "https://llm.automagik.si/v1/models", model_id: "alex-cyber-blue", fallback_public_url: "https://arca.automagik.si/open.json", expected_status: [200], degraded_latency_ms: 3000 },
  { id: "automagik-id", group: "core", primary: true, name: "Sign-In", summary: "Logging into your account", probe_type: "http_get", url: "https://id.automagik.si/.well-known/openid-configuration", expected_status: [200], must_contain: "authorization_endpoint", degraded_latency_ms: 2500 },
  { id: "arca-cloud", group: "core", primary: true, name: "Arca Cloud", summary: "Your cloud workspaces", probe_type: "http_get", url: "https://arca.automagik.si/status/", expected_status: [200], degraded_latency_ms: 2500 },
  { id: "arca-open-json", group: "core", primary: false, name: "Open Ledger", summary: "Public live numbers", probe_type: "http_get", url: "https://arca.automagik.si/open.json", expected_status: [200], must_contain: "models", degraded_latency_ms: 2500 },
  { id: "automagik-web", group: "core", primary: true, name: "Automagik Website", summary: "automagik.si & Alexandria", probe_type: "http_get", url: "https://automagik.si", expected_status: [200], degraded_latency_ms: 2500 },
  { id: "realism-mark", group: "core", primary: true, name: "Realism Mark", summary: "Open AI benchmarks", probe_type: "http_get", url: "https://realism.automagik.si", expected_status: [200], degraded_latency_ms: 2500 },
];

export const DEFAULT_GROUPS = [
  { id: "alex_ai", name: "Alex AI", description: "Chat, coding, voice & vision" },
  { id: "core", name: "Automagik Apps", description: "Sign-in, cloud workspaces & websites" },
];

const KV_STATE_KEY = "status:state:v1";
const HISTORY_DAYS = 90;
const USER_AGENT = "automagik-status-edge/2.0 (+https://status.automagik.si)";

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

export function classifyProbe({ ok, latencyMs, degradedLatencyMs = 3000 }) {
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
    return { code: "major_outage", label: "We're fixing an outage", shortLabel: "Outage" };
  }
  if (outageCount >= 1 || hasCriticalIncident) {
    return { code: "partial_outage", label: "Some apps are having trouble", shortLabel: "Partial outage" };
  }
  if (degradedCount >= 1 || activeIncidents.length > 0) {
    return { code: "degraded", label: "A few things are running slow", shortLabel: "Running slow" };
  }
  if (states.every((s) => s === "no_data")) {
    return { code: "initializing", label: "Checking everything now…", shortLabel: "Checking" };
  }
  return { code: "operational", label: "All systems working", shortLabel: "All working" };
}

function emptyState() {
  return {
    schema_version: "2.1",
    updated_at: null,
    components: {},
    second_vantage: { updated_at: null, vantage: null, results: {} },
    doctor_rating: { up: 0, down: 0, updated_at: null, recent_turn_ids: [] },
    incidents: [],
    notices: [],
    reports: [],
  };
}

export async function loadState(kv) {
  if (!kv) return emptyState();
  const raw = await kv.get(KV_STATE_KEY);
  if (!raw) return emptyState();
  try {
    const parsed = JSON.parse(raw);
    return {
      schema_version: "2.1",
      updated_at: parsed.updated_at || null,
      components: parsed.components && typeof parsed.components === "object" ? parsed.components : {},
      second_vantage:
        parsed.second_vantage && typeof parsed.second_vantage === "object"
          ? {
              updated_at: parsed.second_vantage.updated_at || null,
              vantage: parsed.second_vantage.vantage || null,
              results: parsed.second_vantage.results && typeof parsed.second_vantage.results === "object" ? parsed.second_vantage.results : {},
            }
          : { updated_at: null, vantage: null, results: {} },
      doctor_rating:
        parsed.doctor_rating && typeof parsed.doctor_rating === "object"
          ? {
              up: Math.max(0, Math.floor(Number(parsed.doctor_rating.up || 0))),
              down: Math.max(0, Math.floor(Number(parsed.doctor_rating.down || 0))),
              updated_at: parsed.doctor_rating.updated_at || null,
              recent_turn_ids: Array.isArray(parsed.doctor_rating.recent_turn_ids)
                ? parsed.doctor_rating.recent_turn_ids.slice(-250).map(String)
                : [],
            }
          : { up: 0, down: 0, updated_at: null, recent_turn_ids: [] },
      incidents: Array.isArray(parsed.incidents) ? parsed.incidents : [],
      notices: Array.isArray(parsed.notices) ? parsed.notices : [],
      reports: Array.isArray(parsed.reports) ? parsed.reports : [],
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

  if (service.probe_type === "llm_model") {
    if (cachedModels && cachedModels.checked) {
      const found = cachedModels.models.has(service.model_id);
      const ok = cachedModels.ok && found;
      return {
        id: service.id,
        ok,
        status: cachedModels.status,
        state: classifyProbe({ ok, latencyMs: cachedModels.latencyMs, degradedLatencyMs: service.degraded_latency_ms }),
        latencyMs: cachedModels.latencyMs,
        detail: ok ? `${service.name} is ready` : (cachedModels.ok ? `${service.name} is temporarily offline` : "gateway unreachable"),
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
          detail: "waiting for live tier feed",
        };
      }
      const found = cachedOpenJson.models.has(service.model_id);
      const ok = cachedOpenJson.ok && found;
      return {
        id: service.id,
        ok,
        status: cachedOpenJson.status,
        state: classifyProbe({ ok, latencyMs: cachedOpenJson.latencyMs, degradedLatencyMs: service.degraded_latency_ms }),
        latencyMs: cachedOpenJson.latencyMs,
        detail: ok ? `${service.name} is ready` : `${service.name} unavailable`,
      };
    }
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers = { "User-Agent": USER_AGENT, Accept: "application/json,text/html,*/*" };
    if (apiKey && service.probe_type === "llm_model") headers.Authorization = `Bearer ${apiKey}`;
    const resp = await fetchFn(service.url, { method: "GET", headers, signal: controller.signal });
    const latencyMs = Date.now() - started;
    const expected = service.expected_status || [200];
    let ok = expected.includes(resp.status);
    let detail = `HTTP ${resp.status}`;
    if (ok && service.must_contain) {
      const body = await resp.text();
      if (!body.includes(service.must_contain)) {
        ok = false;
        detail = "unexpected response";
      }
    }
    return {
      id: service.id,
      ok,
      status: resp.status,
      state: classifyProbe({ ok, latencyMs, degradedLatencyMs: service.degraded_latency_ms }),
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
      detail: err && err.name === "AbortError" ? "timed out" : "unreachable",
    };
  } finally {
    clearTimeout(timer);
  }
}

const SECOND_VANTAGE_MAX_AGE_MS = 10 * 60 * 1000;

function isTimestampFresh(tsIso, nowIso) {
  if (!tsIso) return false;
  const age = Date.parse(nowIso) - Date.parse(tsIso);
  return Number.isFinite(age) && age >= 0 && age <= SECOND_VANTAGE_MAX_AGE_MS;
}

function isSecondVantageFresh(state, nowIso) {
  return isTimestampFresh(state.second_vantage?.updated_at, nowIso);
}

function reconcileAutoIncident(state, serviceId, nowIso, { consecutiveThreshold = 2 } = {}) {
  const svc = DEFAULT_SERVICES.find((s) => s.id === serviceId);
  const label = svc ? svc.name : serviceId;
  const edge = state.components[serviceId];
  if (!edge) return;

  const autoId = `edge-auto-${serviceId}`;
  const openAuto = state.incidents.find((inc) => inc.id === autoId && inc.status !== "resolved");
  const edgeDown = edge.current_status === "outage" && (edge.consecutive_failures || 0) >= consecutiveThreshold;

  const svRec = state.second_vantage?.results?.[serviceId] || null;
  const svRecAt = svRec?.at || state.second_vantage?.updated_at || null;
  const svHasOpinion = Boolean(svRec && typeof svRec.ok === "boolean" && isTimestampFresh(svRecAt, nowIso));
  const svAgreesDown = svHasOpinion ? svRec.ok === false : false;

  // Gap 2 (Two-Vantage Incident Confirmation):
  // - When second vantage is fresh and has probed this service, BOTH Cloudflare Edge AND isolated Status Doctor must agree it is down.
  // - Prevents a single home-ISP blip or single edge PoP glitch from creating a false public outage!
  // - If second vantage is stale/offline (>10m), require 3 consecutive edge failures before opening an incident.
  const confirmedDown = svHasOpinion
    ? (edgeDown && svAgreesDown)
    : (edge.current_status === "outage" && (edge.consecutive_failures || 0) >= Math.max(consecutiveThreshold, 3));

  const anyDown = edgeDown || svAgreesDown;
  edge.vantage_confirmation = svHasOpinion
    ? (confirmedDown ? "two_vantage_confirmed" : (anyDown ? "single_vantage_unconfirmed" : "agree_healthy"))
    : "edge_only";

  if (confirmedDown) {
    if (!openAuto) {
      const msg = svHasOpinion
        ? `Confirmed from two independent locations (Cloudflare Edge + isolated Status Doctor): ${label} is not responding and we're looking into it now.`
        : `We noticed ${label} stopped responding across multiple checks and we're looking into it now.`;
      state.incidents.unshift({
        id: autoId,
        title: `${label} is having trouble`,
        status: "investigating",
        impact: serviceId === "llm-gateway" || serviceId === "automagik-id" ? "major" : "minor",
        components: [serviceId],
        source: svHasOpinion ? "two_vantage_confirmed" : "cloudflare_edge_probe",
        created_at: nowIso,
        updated_at: nowIso,
        resolved_at: null,
        updates: [{ at: nowIso, status: "investigating", message: msg }],
      });
    }
  } else if (edge.current_status === "operational" && (!svHasOpinion || svRec.ok === true) && openAuto) {
    openAuto.status = "resolved";
    openAuto.updated_at = nowIso;
    openAuto.resolved_at = nowIso;
    openAuto.updates.unshift({ at: nowIso, status: "resolved", message: `${label} is back up and working normally.` });
  }
}

export function recordSecondVantage(state, payload, nowIso, { consecutiveThreshold = 2 } = {}) {
  const vantage = String(payload?.vantage || "isolated_status_doctor").trim().slice(0, 64);
  const list = Array.isArray(payload?.results) ? payload.results : [];
  if (!list.length) throw new Error("results array is required");

  const mapped = { ...(state.second_vantage?.results || {}) };
  const touched = [];
  for (const item of list) {
    if (!item || !item.id) continue;
    const id = String(item.id).trim();
    mapped[id] = {
      ok: Boolean(item.ok),
      status: Number(item.status || 0),
      latencyMs: typeof item.latencyMs === "number" ? item.latencyMs : null,
      detail: String(item.detail || "").slice(0, 160),
      at: nowIso,
    };
    touched.push(id);
  }
  state.second_vantage = { updated_at: nowIso, vantage, results: mapped };
  for (const id of touched) {
    reconcileAutoIncident(state, id, nowIso, { consecutiveThreshold });
  }
  state.incidents = state.incidents.slice(0, 50);
  state.updated_at = nowIso;
  return { vantage, recorded: touched.length, updated_at: nowIso };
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

    for (const dk of Object.keys(existing.days)) {
      if (!keepDays.has(dk)) delete existing.days[dk];
    }
    state.components[res.id] = existing;
    reconcileAutoIncident(state, res.id, nowIso, { consecutiveThreshold });
  }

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
      source: String(payload.source || "status_doctor"),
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

export function upsertNotice(state, payload, nowIso) {
  const id = String(payload.id || `pin-${Date.now()}`).trim();
  const text = String(payload.message || payload.text || "").trim().slice(0, 400);
  if (!text) throw new Error("Notice message is required");
  const tone = ["info", "warn", "good"].includes(payload.tone) ? payload.tone : "info";
  const author = String(payload.author || "Status Doctor").trim().slice(0, 60);
  const pinned = payload.pinned !== false;

  const list = Array.isArray(state.notices) ? state.notices : [];
  const idx = list.findIndex((n) => n.id === id);
  const notice = { id, message: text, tone, author, pinned, updated_at: nowIso };
  if (idx >= 0) list[idx] = notice;
  else list.unshift(notice);
  state.notices = list.filter((n) => n.pinned).slice(0, 5);
  state.updated_at = nowIso;
  return notice;
}

export function removeNotice(state, id) {
  const before = (state.notices || []).length;
  state.notices = (state.notices || []).filter((n) => n.id !== id);
  return state.notices.length < before;
}

export function computeDoctorRating(raw) {
  const up = Math.max(0, Math.floor(Number(raw?.up || 0)));
  const down = Math.max(0, Math.floor(Number(raw?.down || 0)));
  const total = up + down;
  const score = total > 0 ? Number(((up / total) * 5).toFixed(1)) : null;
  return {
    score,
    scale: 5.0,
    up,
    down,
    total,
    updated_at: raw?.updated_at || null,
  };
}

export function recordDoctorFeedback(state, payload, nowIso) {
  const vote = String(payload?.vote || "").trim().toLowerCase();
  if (vote !== "up" && vote !== "down") {
    throw new Error("vote must be 'up' or 'down'");
  }
  const turnId = String(payload?.turn_id || "").replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 64);
  if (!state.doctor_rating || typeof state.doctor_rating !== "object") {
    state.doctor_rating = { up: 0, down: 0, updated_at: null, recent_turn_ids: [] };
  }
  const seen = Array.isArray(state.doctor_rating.recent_turn_ids) ? state.doctor_rating.recent_turn_ids : [];
  if (turnId && seen.includes(turnId)) {
    return { duplicate: true, rating: computeDoctorRating(state.doctor_rating) };
  }
  if (vote === "up") {
    state.doctor_rating.up = Math.max(0, Math.floor(Number(state.doctor_rating.up || 0))) + 1;
  } else {
    state.doctor_rating.down = Math.max(0, Math.floor(Number(state.doctor_rating.down || 0))) + 1;
  }
  state.doctor_rating.updated_at = nowIso;
  if (turnId) {
    seen.push(turnId);
    state.doctor_rating.recent_turn_ids = seen.slice(-250);
  }
  return { duplicate: false, rating: computeDoctorRating(state.doctor_rating) };
}

export function recordUserReport(state, payload, nowIso) {
  const app = String(payload.app || "Something else").trim().slice(0, 80);
  const message = String(payload.message || "").trim().slice(0, 500);
  if (message.length < 3) throw new Error("Please tell us briefly what happened.");
  const id = `rep-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  const report = {
    id,
    app,
    message,
    created_at: nowIso,
    status: "open",
  };
  state.reports = [report, ...(state.reports || [])].slice(0, 50);
  return report;
}

export function answerDoctorFallback(question, snapshot) {
  const q = String(question || "").trim().toLowerCase();
  const down = snapshot.components.filter((c) => c.current_status === "outage");
  const slow = snapshot.components.filter((c) => c.current_status === "degraded");
  const activeInc = (snapshot.incidents || []).filter((i) => i.status !== "resolved");
  const latestResolved = (snapshot.incidents || []).find((i) => i.status === "resolved");

  if (q.includes("sign") || q.includes("login") || q.includes("log in") || q.includes("account") || q.includes("entrar")) {
    const idComp = snapshot.components.find((c) => c.id === "automagik-id");
    if (idComp?.current_status === "outage") {
      return {
        mood: "fail",
        reply: "Sign-In is having trouble right now, so logging in may fail. Our team is already working on it — try again in a few minutes, or tap Report a problem so we can track your case.",
      };
    }
    return {
      mood: "wave",
      reply: "Sign-In is up and working right now. If your browser is stuck, try refreshing the page or signing in with a passkey. Still stuck? Tap Report a problem and tell me what you saw.",
    };
  }

  if (q.includes("last") || q.includes("history") || q.includes("past") || q.includes("outage")) {
    if (activeInc.length) {
      const inc = activeInc[0];
      return {
        mood: "work",
        reply: `We currently have one open issue: "${inc.title}". Latest note: ${inc.updates?.[0]?.message || "Our team is investigating."}`,
      };
    }
    if (latestResolved) {
      return {
        mood: "wave",
        reply: `Everything is up now. Our last resolved issue was "${latestResolved.title}" (${latestResolved.resolved_at?.slice(0, 10) || "recently"}).`,
      };
    }
    return {
      mood: "wave",
      reply: "No recent outages have been recorded. Everything we monitor is up and running smoothly.",
    };
  }

  if (down.length) {
    const names = down.slice(0, 3).map((c) => c.name).join(", ");
    return {
      mood: "fail",
      reply: `Right now ${names} ${down.length === 1 ? "is" : "are"} having trouble. We're actively working to bring ${down.length === 1 ? "it" : "them"} back. You can also send a quick report below if you're seeing something else.`,
    };
  }
  if (slow.length) {
    const names = slow.slice(0, 3).map((c) => c.name).join(", ");
    return {
      mood: "work",
      reply: `${names} ${slow.length === 1 ? "is" : "are"} responding slower than usual right now, while everything else looks healthy. Hang tight — we're watching it closely.`,
    };
  }
  return {
    mood: "wave",
    reply: "All Automagik apps — Alex AI, Sign-In, Arca Cloud, the website, and Realism Mark — are up and running normally right now. If something feels broken for you, tap Report a problem and tell me what happened!",
  };
}

export async function runScheduledProbes(env, { fetchFn = fetch, services = DEFAULT_SERVICES, nowIso = new Date().toISOString() } = {}) {
  const state = await loadState(env?.STATUS_KV);
  const apiKey = env?.STATUS_PROBE_API_KEY || "";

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

export function buildPublicSnapshot(state, { groups = DEFAULT_GROUPS, services = DEFAULT_SERVICES, nowDate = new Date(), doctorEmbedUrl = "", doctorApiLive = false } = {}) {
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
      primary: Boolean(svc.primary),
      name: svc.name,
      summary: svc.summary || "",
      current_status: rec.current_status || "no_data",
      vantage_confirmation: rec.vantage_confirmation || "edge_only",
      uptime_90d_pct: uptime90d,
      last_latency_ms: rec.last_latency_ms ?? null,
      last_checked_at: rec.last_checked_at ?? null,
      history,
    };
  });

  const overall = computeOverallStatus(components, state.incidents);
  const nowIso = nowDate.toISOString();
  return {
    schema_version: "2.1",
    domain: "status.automagik.si",
    updated_at: state.updated_at || nowIso,
    overall,
    second_vantage: {
      active: isSecondVantageFresh(state, nowIso),
      updated_at: state.second_vantage?.updated_at || null,
    },
    doctor_embed_url: String(doctorEmbedUrl || "").trim(),
    doctor_agent_live: Boolean(doctorApiLive || (doctorEmbedUrl && String(doctorEmbedUrl).trim())),
    doctor_rating: computeDoctorRating(state.doctor_rating),
    groups,
    notices: (state.notices || []).filter((n) => n.pinned !== false),
    components,
    incidents: state.incidents || [],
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
  const label = escapeHtml(overall.shortLabel || overall.label);
  return `<svg xmlns="http://www.w3.org/2000/svg" width="216" height="24" role="img" aria-label="Automagik Status: ${label}">
  <rect width="102" height="24" rx="5" fill="#3c3049"/>
  <rect x="98" width="118" height="24" rx="5" fill="${bg}"/>
  <rect x="98" width="4" height="24" fill="${bg}"/>
  <g fill="#fffdf9" font-family="system-ui,-apple-system,sans-serif" font-size="11" font-weight="600">
    <text x="12" y="16">Automagik</text>
    <text x="110" y="16">${label}</text>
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
  <title>Automagik Status</title>
  <id>https://status.automagik.si/feed.xml</id>
  <updated>${updated}</updated>
  <link href="https://status.automagik.si/" rel="alternate"/>
  <link href="https://status.automagik.si/feed.xml" rel="self"/>
${entries}
</feed>`;
}

function renderStatusRow(c) {
  const labels = {
    operational: { text: "Working", icon: "✓" },
    degraded: { text: "Slow", icon: "!" },
    outage: { text: "Down", icon: "×" },
    no_data: { text: "Checking", icon: "·" },
  };
  const st = labels[c.current_status] || labels.no_data;
  const bars = c.history.map((d) => {
    const tip = d.uptime_pct === null
      ? `${d.date} · No data yet`
      : `${d.date} · ${d.uptime_pct}% up`;
    return `<span class="bar bar-${escapeHtml(d.status)}" title="${escapeHtml(tip)}"></span>`;
  }).join("");
  const uptimeText = c.uptime_90d_pct === null ? "New monitor" : `${c.uptime_90d_pct.toFixed(c.uptime_90d_pct === 100 ? 0 : 2)}% up`;

  return `<div class="service-row">
    <div class="service-head">
      <div>
        <div class="service-name">${escapeHtml(c.name)}</div>
        ${c.summary ? `<div class="service-sub">${escapeHtml(c.summary)}</div>` : ""}
      </div>
      <span class="pill pill-${escapeHtml(c.current_status)}"><span aria-hidden="true">${st.icon}</span> ${escapeHtml(st.text)}</span>
    </div>
    <div class="bars" role="img" aria-label="${escapeHtml(c.name)} 90-day uptime: ${escapeHtml(uptimeText)}">${bars}</div>
    <div class="bar-legend"><span>90 days ago</span><span class="uptime-num">${escapeHtml(uptimeText)}</span><span>Today</span></div>
  </div>`;
}

export function renderStatusHtml(snapshot) {
  const genieByCode = {
    operational: { mood: "wave", tone: "calm", say: "All good! Everything is running smoothly." },
    degraded: { mood: "work", tone: "oops", say: "A few things feel slow. We're on it." },
    partial_outage: { mood: "fail", tone: "oops", say: "Some apps are having trouble. We're fixing it." },
    major_outage: { mood: "fail", tone: "oops", say: "Something broke — we're fixing it right now." },
    initializing: { mood: "wait", tone: "calm", say: "Checking everything right now…" },
  };
  const genie = genieByCode[snapshot.overall.code] || genieByCode.initializing;

  const primaryServices = snapshot.components.filter((c) => c.primary);
  const alexSubModels = snapshot.components.filter((c) => c.group === "alex_ai" && !c.primary && c.id !== "llm-auth-gate");

  const primaryRowsHtml = primaryServices.map((c) => {
    if (c.id === "llm-gateway") {
      const subRows = alexSubModels.map((m) => {
        const stText = m.current_status === "operational" ? "Working" : m.current_status === "degraded" ? "Slow" : m.current_status === "outage" ? "Down" : "Ready";
        const pillCls = m.current_status === "no_data" ? "no_data" : m.current_status;
        return `<div class="sub-row"><span><strong>${escapeHtml(m.name)}</strong> <span class="sub-note">${escapeHtml(m.summary)}</span></span><span class="pill pill-${escapeHtml(pillCls)}">${escapeHtml(stText)}</span></div>`;
      }).join("");
      return `${renderStatusRow(c)}
      <details class="sub-models">
        <summary>See individual Alex AI models (${alexSubModels.length})</summary>
        <div class="sub-list">${subRows}</div>
      </details>`;
    }
    return renderStatusRow(c);
  }).join("\n");

  const noticesHtml = (snapshot.notices || []).length
    ? snapshot.notices.map((n) => `
        <div class="pin-item pin-${escapeHtml(n.tone)}">
          <p class="pin-text">${escapeHtml(n.message)}</p>
          <span class="pin-meta">${escapeHtml(n.author)} · ${escapeHtml(String(n.updated_at || "").slice(0, 16).replace("T", " "))} UTC</span>
        </div>`).join("")
    : `<p class="pin-empty">No pinned notices right now.</p>`;

  const rating = snapshot.doctor_rating || { score: null, scale: 5.0, up: 0, down: 0, total: 0 };
  const ratingHeaderText = rating.total > 0 ? `${rating.score.toFixed(1)} (${rating.total})` : "New";
  const ratingFabText = rating.total > 0 ? `★ ${rating.score.toFixed(1)}` : "";
  const thumbUpSvg = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/></svg>`;
  const thumbDownSvg = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/></svg>`;

  const deterministicSummary = answerDoctorFallback("status", snapshot).reply;
  const doctorDrawerBody = snapshot.doctor_embed_url
    ? `<div class="chat-host" id="chat-host" data-embed-url="${escapeHtml(snapshot.doctor_embed_url)}">
        <div class="chat-fallback" id="chat-fallback" hidden>
          <img src="/assets/triskle-doctor.webp" width="64" height="64" alt="Automagik Status Doctor"/>
          <h3>Live chat is momentarily busy</h3>
          <p>${escapeHtml(deterministicSummary)}</p>
        </div>
      </div>`
    : `<div class="chat-body" id="chat-body">
        <div class="chat-log" id="chat-log" role="log" aria-live="polite">
          <div class="chat-msg chat-msg-bot">
            <p>${escapeHtml(deterministicSummary)}</p>
            <div class="chat-foot">
              <span class="chat-meta">${snapshot.doctor_agent_live ? "Status Doctor · Live" : "Live status check"}</span>
              <div class="chat-fb" data-turn-id="">
                <span class="fb-label">Was this helpful?</span>
                <button class="fb-btn" type="button" data-vote="up" aria-label="Yes, helpful">${thumbUpSvg}</button>
                <button class="fb-btn" type="button" data-vote="down" aria-label="No, not helpful">${thumbDownSvg}</button>
              </div>
            </div>
          </div>
        </div>
        <div class="chat-chips" id="chat-chips">
          <button class="chip" type="button" data-prompt="Is everything working?">Is everything working?</button>
          <button class="chip" type="button" data-prompt="Any recent outages?">Any recent outages?</button>
          <button class="chip" type="button" data-prompt="I can't sign in">Sign-In help</button>
        </div>
        <form class="chat-compose" id="chat-form">
          <input class="chat-input" id="chat-input" type="text" maxlength="500" placeholder="Ask what's going on…" autocomplete="off" required/>
          <button class="chat-send" id="chat-send" type="submit">Send</button>
        </form>
      </div>`;

  const incidentsHtml = (snapshot.incidents || []).length
    ? snapshot.incidents.slice(0, 8).map((inc) => {
        const updates = (inc.updates || []).slice(0, 4).map((u) =>
          `<li><span class="inc-tag">${escapeHtml(u.status)}</span> ${escapeHtml(u.message)} <span class="inc-time">${escapeHtml(String(u.at || "").slice(0, 16).replace("T", " "))} UTC</span></li>`
        ).join("");
        const resolved = inc.status === "resolved";
        return `<article class="incident" id="incident-${escapeHtml(inc.id)}">
          <div class="inc-head">
            <h3>${escapeHtml(inc.title)}</h3>
            <span class="pill pill-${resolved ? "operational" : "outage"}">${escapeHtml(resolved ? "Fixed" : "Fixing")}</span>
          </div>
          <ul class="inc-updates">${updates}</ul>
        </article>`;
      }).join("\n")
    : `<p class="empty-incidents">No recent outages.</p>`;

  const checkedPretty = String(snapshot.updated_at || "").slice(0, 16).replace("T", " ") + " UTC";

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"/>
  <meta name="color-scheme" content="light dark"/>
  <meta name="theme-color" content="#d3eff4" media="(prefers-color-scheme: light)"/>
  <meta name="theme-color" content="#173840" media="(prefers-color-scheme: dark)"/>
  <title>Automagik Status · ${escapeHtml(snapshot.overall.label)}</title>
  <link rel="icon" type="image/png" href="/assets/icon.png"/>
  <link rel="preload" href="/assets/manrope-latin.woff2" as="font" type="font/woff2" crossorigin/>
  <link rel="preload" href="/assets/genie-faces.webp" as="image" type="image/webp"/>
  <link rel="alternate" type="application/atom+xml" title="Automagik Status Feed" href="/feed.xml"/>
  <style>
    @font-face{font-family:"DM Sans";font-style:normal;font-weight:100 1000;font-display:swap;src:url("/assets/dm-sans-latin.woff2") format("woff2")}
    @font-face{font-family:Manrope;font-style:normal;font-weight:200 800;font-display:swap;src:url("/assets/manrope-latin.woff2") format("woff2")}
    :root{color-scheme:light;
      --bg:#f6eee2;--paper:#fffdf9;--sunk:#efe5d6;--ink:#3c3049;--accent:#007087;
      --muted:rgba(60,48,73,.72);
      --stage:linear-gradient(170deg,#d3eff4 0%,#e4dcf5 52%,#f7d9ea 100%);--spot:rgba(255,253,249,.7);
      --line:rgba(60,48,73,.12);--line-2:rgba(60,48,73,.22);--hover:rgba(60,48,73,.05);
      --cyan:#8fdcec;--cyan-ink:#1d4753;--lilac:#e6dcf6;--lilac-ink:#4b3a73;--rose:#f6d8ec;--rose-ink:#3c3049;
      --ring:#a73d83;--ok:#256f4c;--warn:#a65e00;--bad:#a8322b;--nodata:rgba(60,48,73,.14);
      --sky:rgba(60,48,73,.26);--sky-arc:rgba(167,61,131,.42);--node-cyan:#3fc1e0;--node-lilac:#9d72ee;--node-pink:#e5488f;
      --clay:inset 2px 2px 3px rgba(255,255,255,.6),inset -2px -3px 5px rgba(91,59,34,.14),0 2px 0 rgba(91,59,34,.12),0 10px 22px -8px rgba(111,81,53,.32);
      --window:0 1px 0 rgba(91,59,34,.06),0 24px 60px -28px rgba(60,48,73,.38);
      --press:inset 0 1px 0 rgba(255,255,255,.18),0 2px 0 rgba(0,0,0,.18),0 10px 20px -10px rgba(60,48,73,.6);
      --head:Manrope,"DM Sans",ui-sans-serif,system-ui,-apple-system,sans-serif;
      --body:"DM Sans",ui-sans-serif,system-ui,-apple-system,sans-serif}
    @media (prefers-color-scheme:dark){:root{color-scheme:dark;
      --bg:#1e1923;--paper:#2b2431;--sunk:#18141c;--ink:#f3e9dd;--accent:#7fd8ea;--muted:rgba(243,233,221,.72);
      --stage:linear-gradient(170deg,#173840 0%,#2a2440 52%,#3d2234 100%);--spot:rgba(255,245,235,.1);
      --line:rgba(243,233,221,.12);--line-2:rgba(243,233,221,.22);--hover:rgba(255,240,225,.06);
      --cyan:#5cbdd1;--cyan-ink:#0d262c;--lilac:#413556;--lilac-ink:#f1e9ff;--rose:#5c3556;--rose-ink:#fdf0f8;
      --ring:#f2a6dc;--ok:#4ade80;--warn:#fbbf24;--bad:#ff9a8f;--nodata:rgba(243,233,221,.15);
      --sky:rgba(243,233,221,.22);--sky-arc:rgba(242,166,220,.42);
      --clay:inset 2px 2px 3px rgba(255,255,255,.22),inset -2px -3px 5px rgba(0,0,0,.35),0 2px 0 rgba(0,0,0,.35),0 10px 22px -8px rgba(0,0,0,.55);
      --window:0 1px 0 rgba(0,0,0,.4),0 24px 60px -24px rgba(0,0,0,.72);
      --press:inset 0 1px 0 rgba(255,255,255,.45),0 2px 0 rgba(0,0,0,.4),0 10px 20px -10px rgba(0,0,0,.75)}}
    *{box-sizing:border-box}
    [hidden]{display:none !important}
    body{position:relative;margin:0;min-height:100vh;background:var(--bg);color:var(--ink);font:400 15px/1.55 var(--body);-webkit-font-smoothing:antialiased;overflow-x:hidden}
    :focus-visible{outline:3px solid var(--ring);outline-offset:3px}
    .stage{position:fixed;inset:0;height:460px;overflow:hidden;background:var(--stage);pointer-events:none;z-index:0}
    .stage::after{content:"";position:absolute;inset:auto 0 0;height:55%;background:linear-gradient(transparent,var(--bg))}
    .sky{display:none;position:absolute;top:24px;width:320px;height:420px;overflow:visible}
    .sky-left{right:calc(50% + 360px)}
    .sky-right{left:calc(50% + 360px)}
    .sky-line{fill:none;stroke:var(--sky);stroke-width:1.4}
    .sky-arc{fill:none;stroke:var(--sky-arc);stroke-width:2.4;stroke-linecap:round;stroke-dasharray:1 11}
    .node{stroke:rgba(255,255,255,.5);stroke-width:1.4}
    .node-cyan{fill:var(--node-cyan)}.node-lilac{fill:var(--node-lilac)}.node-pink{fill:var(--node-pink)}
    @media (min-width:1080px){.sky{display:block}}
    .wrap{position:relative;z-index:1;max-width:740px;margin:0 auto;padding:28px 18px 56px}
    .brand{display:flex;align-items:center;justify-content:center;gap:10px;margin-bottom:14px}
    .brand img{display:block;height:28px;width:auto}
    .brand-tag{font:700 12px/1 var(--head);letter-spacing:.08em;text-transform:uppercase;padding:5px 10px;border-radius:999px;background:var(--paper);border:1px solid var(--line);color:var(--muted)}
    /* Genie host sitting on top of the main card */
    .host{position:relative;z-index:2;display:grid;grid-template-columns:auto minmax(0,1fr);align-items:end;gap:10px;margin:0 8px -14px}
    .pet-spot{position:relative;display:grid;place-items:center}
    .pet-spot::before{content:"";position:absolute;inset:-14% -24% 0;border-radius:50%;background:radial-gradient(closest-side,var(--spot),transparent);pointer-events:none}
    .pet{position:relative;z-index:1;width:116px;aspect-ratio:192/208;background:url("/assets/genie-faces.webp") 0 0/700% 100% no-repeat}
    [data-mood="wave"] .pet{background-position-x:16.6667%}
    [data-mood="jump"] .pet{background-position-x:33.3333%}
    [data-mood="work"] .pet{background-position-x:50%}
    [data-mood="hmm"] .pet{background-position-x:66.6667%}
    [data-mood="wait"] .pet{background-position-x:83.3333%}
    [data-mood="fail"] .pet{background-position-x:100%}
    .bubble{position:relative;justify-self:start;align-self:center;max-width:34ch;margin:0 0 22px;padding:11px 16px;border-radius:18px;background:var(--cyan);color:var(--cyan-ink);font:600 .95rem/1.38 var(--head);box-shadow:var(--clay);text-wrap:balance}
    .bubble::after{content:"";position:absolute;left:-6px;top:50%;width:13px;height:13px;margin-top:-6.5px;background:inherit;transform:rotate(45deg);border-radius:3px}
    .bubble[data-tone="oops"]{background:var(--rose);color:var(--rose-ink)}
    .card{position:relative;z-index:1;border-radius:26px;background:var(--paper);border:1px solid var(--line);box-shadow:var(--window);padding:26px 24px}
    .card + .card{margin-top:16px}
    .hero-row{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:18px}
    h1{margin:0;font:800 clamp(1.5rem,1.25rem + 1vw,1.85rem)/1.15 var(--head);letter-spacing:-.03em}
    .updated{font:500 12px/1 var(--body);color:var(--muted)}
    /* Top Pinned Board */
    .board{padding:14px 16px;border-radius:16px;background:var(--lilac);color:var(--lilac-ink);margin-bottom:16px}
    .board-head{display:flex;align-items:center;gap:6px;font:800 11px/1 var(--head);letter-spacing:.12em;text-transform:uppercase;opacity:.8;margin-bottom:6px}
    .pin-item + .pin-item{margin-top:10px;padding-top:10px;border-top:1px solid color-mix(in srgb,currentColor 16%,transparent)}
    .pin-text{margin:0;font:600 14px/1.45 var(--body)}
    .pin-meta{display:block;margin-top:4px;font-size:12px;opacity:.75}
    .pin-empty{margin:0;font-size:14px;opacity:.9}
    /* Compact Report-a-problem strip inside hero card */
    .report-bar{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;padding:12px 14px;border-radius:14px;background:var(--sunk);border:1px solid var(--line)}
    .report-bar span{font-size:13.5px;color:var(--muted)}
    .btn{appearance:none;display:inline-flex;align-items:center;justify-content:center;gap:8px;min-height:40px;padding:8px 15px;border-radius:12px;border:1px solid transparent;font:700 13.5px/1.2 var(--head);cursor:pointer;transition:transform .14s ease,border-color .14s ease}
    .btn.primary{background:var(--ink);color:var(--bg);box-shadow:var(--press)}
    .btn.secondary{background:var(--paper);color:var(--ink);border-color:var(--line-2)}
    .btn:hover:not(:disabled){transform:translateY(-1px)}
    .panel{margin-top:12px;padding-top:12px;border-top:1px solid var(--line)}
    .row-form{display:grid;gap:10px}
    .input,select{width:100%;padding:10px 12px;border-radius:11px;border:1px solid var(--line-2);background:var(--paper);color:var(--ink);font:400 14px/1.4 var(--body)}
    .answer{margin-top:10px;padding:11px 13px;border-radius:12px;background:var(--paper);border:1px solid color-mix(in srgb,var(--ok) 45%,transparent);font-size:13.5px;line-height:1.45}
    /* Floating Automagik Status Doctor chat bubble */
    .fab-wrap{position:fixed;right:20px;bottom:20px;z-index:40;display:flex;flex-direction:column;align-items:flex-end;gap:12px}
    .chat-drawer{width:min(390px,calc(100vw - 28px));height:min(540px,calc(100vh - 110px));border-radius:22px;background:var(--paper);border:1px solid var(--line-2);box-shadow:0 24px 64px -16px rgba(0,0,0,.42);display:flex;flex-direction:column;overflow:hidden}
    .chat-head{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:12px 14px;background:var(--sunk);border-bottom:1px solid var(--line)}
    .chat-head-id{display:flex;align-items:center;gap:10px;min-width:0}
    .chat-head-id img{width:34px;height:34px;object-fit:contain;display:block;flex-shrink:0}
    .chat-name-row{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
    .chat-head-id strong{display:block;font:800 14px/1.15 var(--head)}
    .chat-head-id small{display:block;font-size:11.5px;color:var(--muted);margin-top:2px}
    .rating-pill{display:inline-flex;align-items:center;gap:3px;padding:2px 7px;border-radius:999px;background:var(--paper);border:1px solid var(--line-2);font:800 11.5px/1.2 var(--head);color:var(--ink)}
    .rating-star{color:#d98a00}
    .chat-close{appearance:none;width:32px;height:32px;border-radius:10px;border:1px solid var(--line);background:var(--paper);color:var(--ink);font:700 16px/1 var(--head);cursor:pointer;flex-shrink:0}
    .chat-host{flex:1;display:flex;flex-direction:column;position:relative;background:var(--paper)}
    .chat-frame{flex:1;width:100%;height:100%;border:0;background:var(--paper)}
    .chat-fallback{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:24px 22px;gap:10px}
    .chat-fallback h3{margin:4px 0 0;font:800 16px/1.2 var(--head)}
    .chat-fallback p{margin:0;font-size:13.5px;color:var(--muted);max-width:30ch;line-height:1.5}
    .chat-body{flex:1;display:flex;flex-direction:column;min-height:0;background:var(--paper)}
    .chat-log{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px}
    .chat-msg{max-width:88%;padding:10px 13px;border-radius:16px;font-size:13.5px;line-height:1.45;word-wrap:break-word}
    .chat-msg p{margin:0}
    .chat-msg-bot{align-self:flex-start;background:var(--sunk);color:var(--ink);border:1px solid var(--line);border-bottom-left-radius:5px}
    .chat-msg-user{align-self:flex-end;background:var(--ink);color:var(--bg);border-bottom-right-radius:5px}
    .chat-foot{margin-top:7px;padding-top:6px;border-top:1px solid var(--line);display:flex;flex-direction:column;gap:5px}
    .chat-meta{display:block;font-size:11px;opacity:.68}
    .chat-fb{display:flex;align-items:center;gap:6px;font-size:11.5px;color:var(--muted)}
    .fb-label{margin-right:2px}
    .fb-btn{appearance:none;display:inline-flex;align-items:center;justify-content:center;width:26px;height:24px;border-radius:8px;border:1px solid var(--line-2);background:var(--paper);color:var(--muted);cursor:pointer;transition:transform .12s ease,color .12s ease,border-color .12s ease}
    .fb-btn:hover:not(:disabled){color:var(--ink);border-color:var(--ink);transform:translateY(-1px)}
    .fb-btn.picked-up{color:var(--ok);border-color:var(--ok);background:color-mix(in srgb,var(--ok) 12%,var(--paper))}
    .fb-btn.picked-down{color:var(--bad);border-color:var(--bad);background:color-mix(in srgb,var(--bad) 12%,var(--paper))}
    .fb-btn:disabled{cursor:default;opacity:.75}
    .fab-rating{font:800 12px/1 var(--head);padding:3px 7px;border-radius:999px;background:var(--sunk);border:1px solid var(--line);color:var(--ink)}
    .chat-chips{display:flex;flex-wrap:wrap;gap:6px;padding:0 12px 8px}
    .chip{appearance:none;border:1px solid var(--line-2);background:var(--paper);color:var(--ink);border-radius:999px;padding:5px 10px;font:600 12px/1.2 var(--body);cursor:pointer}
    .chip:hover{background:var(--hover)}
    .chat-compose{display:flex;gap:8px;padding:10px 12px;border-top:1px solid var(--line);background:var(--sunk)}
    .chat-input{flex:1;min-width:0;padding:9px 12px;border-radius:11px;border:1px solid var(--line-2);background:var(--paper);color:var(--ink);font:400 13.5px/1.35 var(--body)}
    .chat-send{appearance:none;padding:0 14px;border-radius:11px;border:0;background:var(--ink);color:var(--bg);font:700 13px/1 var(--head);cursor:pointer}
    .chat-send:disabled{opacity:.55;cursor:default}
    .fab{appearance:none;display:inline-flex;align-items:center;gap:10px;padding:8px 16px 8px 10px;border-radius:999px;border:1px solid var(--line-2);background:var(--paper);color:var(--ink);font:800 14px/1 var(--head);box-shadow:0 14px 36px -10px rgba(30,25,35,.48),var(--clay);cursor:pointer;transition:transform .16s ease}
    .fab:hover{transform:translateY(-2px)}
    .fab img{width:40px;height:40px;object-fit:contain;display:block}
    .fab-dot{width:8px;height:8px;border-radius:50%;background:var(--ok);display:inline-block}
    .fab-dot.pending{background:var(--accent)}
    /* Discreet app-notification style privacy & EU AI Act toast (zero tracking, zero modal wall) */
    .p-toast{width:min(306px,calc(100vw - 28px));padding:12px 14px;border-radius:18px;background:color-mix(in srgb,var(--paper) 96%,transparent);backdrop-filter:blur(12px);border:1px solid var(--line-2);box-shadow:0 16px 40px -14px rgba(30,25,35,.36),var(--clay);font-size:12.5px;line-height:1.42;color:var(--ink)}
    .p-toast-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:5px}
    .p-toast-title{display:inline-flex;align-items:center;gap:6px;font:800 12px/1 var(--head);letter-spacing:.01em;color:var(--ink)}
    .p-toast-x{appearance:none;width:22px;height:22px;border-radius:7px;border:0;background:transparent;color:var(--muted);font:700 15px/1 var(--head);cursor:pointer;display:inline-grid;place-items:center}
    .p-toast-x:hover{background:var(--hover);color:var(--ink)}
    .p-toast p{margin:0;color:var(--muted)}
    .p-toast-foot{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:9px}
    .p-toast-link{font:600 12px/1 var(--body);color:var(--accent);text-decoration:none}
    .p-toast-link:hover{text-decoration:underline}
    .p-toast-ok{appearance:none;padding:5px 11px;border-radius:999px;border:0;background:var(--ink);color:var(--bg);font:700 11.5px/1.1 var(--head);cursor:pointer}
    .p-toast-ok:hover{opacity:.9}
    /* Services list */
    .section-title{margin:0 0 12px;font:800 15px/1.2 var(--head)}
    .service-row{padding:14px 0;border-bottom:1px solid var(--line)}
    .service-row:last-of-type{border-bottom:0;padding-bottom:0}
    .service-head{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:8px}
    .service-name{font:700 15px/1.25 var(--head)}
    .service-sub{font-size:13px;color:var(--muted)}
    .pill{display:inline-flex;align-items:center;gap:5px;font:700 12px/1 var(--head);padding:5px 10px;border-radius:999px;white-space:nowrap}
    .pill-operational{background:color-mix(in srgb,var(--ok) 15%,transparent);color:var(--ok)}
    .pill-degraded{background:color-mix(in srgb,var(--warn) 18%,transparent);color:var(--warn)}
    .pill-outage{background:color-mix(in srgb,var(--bad) 18%,transparent);color:var(--bad)}
    .pill-no_data{background:var(--nodata);color:var(--muted)}
    .bars{display:grid;grid-template-columns:repeat(90,1fr);gap:2px;height:24px}
    .bar{border-radius:2px;background:var(--nodata)}
    .bar-operational{background:var(--ok)}.bar-degraded{background:var(--warn)}.bar-outage{background:var(--bad)}
    .bar-legend{display:flex;justify-content:space-between;font-size:11.5px;color:var(--muted);margin-top:5px}
    .sub-models{margin:2px 0 12px;padding:8px 12px;border-radius:12px;background:var(--sunk);border:1px solid var(--line)}
    .sub-models summary{font:700 12.5px/1.3 var(--head);color:var(--muted);cursor:pointer;list-style:none}
    .sub-models summary::-webkit-details-marker{display:none}
    .sub-models summary::before{content:"▸ "}
    .sub-models[open] summary::before{content:"▾ "}
    .sub-list{margin-top:8px;display:grid;gap:6px}
    .sub-row{display:flex;justify-content:space-between;align-items:center;gap:10px;font-size:13px;padding:4px 0;border-top:1px solid var(--line)}
    .sub-note{color:var(--muted);font-size:12px;margin-left:4px}
    /* Incidents */
    .incident{padding:12px 0;border-bottom:1px solid var(--line)}
    .incident:last-child{border-bottom:0;padding-bottom:0}
    .inc-head{display:flex;justify-content:space-between;align-items:center;gap:10px}
    .inc-head h3{margin:0;font:700 14.5px/1.3 var(--head)}
    .inc-updates{margin:8px 0 0;padding-left:18px;font-size:13.5px;color:var(--muted)}
    .inc-tag{font:700 11px/1 var(--head);text-transform:uppercase;color:var(--ink);margin-right:4px}
    .inc-time{font-size:11.5px;opacity:.75;margin-left:4px}
    .empty-incidents{margin:0;font-size:14px;color:var(--muted)}
    footer{margin-top:22px;text-align:center;font-size:12.5px;color:var(--muted);display:flex;justify-content:center;gap:14px;flex-wrap:wrap}
    footer a{color:var(--muted);text-decoration:none}
    footer a:hover{color:var(--accent);text-decoration:underline}
    @media (prefers-reduced-motion:reduce){.btn{transition:none}}
  </style>
</head>
<body>
  <div class="stage" aria-hidden="true">
    <svg class="sky sky-left" viewBox="0 0 360 520" focusable="false"><path class="sky-line" d="M34 96 150 212 60 318M150 212l150 60"/><path class="sky-arc" d="M96 36c92 60 132 150 118 262"/><circle class="node node-cyan" cx="34" cy="96" r="7"/><circle class="node node-lilac" cx="150" cy="212" r="15"/><circle class="node node-pink" cx="60" cy="318" r="8"/><circle class="node node-cyan" cx="300" cy="272" r="6"/></svg>
    <svg class="sky sky-right" viewBox="0 0 360 520" focusable="false"><path class="sky-line" d="M326 120 214 196l72 132M214 196 70 150"/><path class="sky-arc" d="M300 470C190 430 120 350 110 250"/><circle class="node node-pink" cx="326" cy="120" r="9"/><circle class="node node-cyan" cx="214" cy="196" r="13"/><circle class="node node-lilac" cx="286" cy="328" r="8"/><circle class="node node-pink" cx="70" cy="150" r="5"/></svg>
  </div>
  <main class="wrap">
    <header class="brand">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="/assets/automagik-lockup-three-colours-cream-header.svg"/>
        <img src="/assets/automagik-lockup-three-colours-ink-header.svg" width="174" height="28" alt="Automagik"/>
      </picture>
      <span class="brand-tag">Status</span>
    </header>

    <div class="host" data-mood="${escapeHtml(genie.mood)}">
      <div class="pet-spot" aria-hidden="true"><div class="pet"></div></div>
      <p class="bubble" data-tone="${escapeHtml(genie.tone)}" role="status">${escapeHtml(genie.say)}</p>
    </div>

    <section class="card" aria-labelledby="overall-title">
      <div class="hero-row">
        <h1 id="overall-title">${escapeHtml(snapshot.overall.label)}</h1>
        <span class="updated">Checked ${escapeHtml(checkedPretty)}</span>
      </div>

      <div class="board" aria-label="Pinned updates">
        <div class="board-head"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/></svg> Pinned updates</div>
        ${noticesHtml}
      </div>

      <div class="report-bar">
        <span>Seeing something off on your end?</span>
        <button class="btn secondary" id="btn-report" type="button">Report a problem</button>
      </div>

      <div class="panel" id="panel-report" hidden>
        <form class="row-form" id="form-report">
          <select id="rep-app" aria-label="Which app?">
            <option value="Alex AI">Alex AI</option>
            <option value="Sign-In">Sign-In</option>
            <option value="Arca Cloud">Arca Cloud</option>
            <option value="Automagik Website">Automagik Website</option>
            <option value="Realism Mark">Realism Mark</option>
            <option value="Something else">Something else</option>
          </select>
          <input class="input" id="rep-msg" type="text" maxlength="500" placeholder="What happened? (e.g. page won't load, login timed out)" required/>
          <div><button class="btn primary" id="rep-submit" type="submit">Send report</button></div>
        </form>
        <div class="answer" id="rep-answer" hidden></div>
      </div>
    </section>

    <section class="card" aria-label="Services">
      <h2 class="section-title">Services</h2>
      ${primaryRowsHtml}
    </section>

    <section class="card" aria-label="Recent updates">
      <h2 class="section-title">Recent updates</h2>
      ${incidentsHtml}
    </section>

    <footer>
      <a href="https://automagik.si">automagik.si</a>
      <a href="https://llm.automagik.si">Alex AI</a>
      <a href="https://automagik.si/privacy">Privacy</a>
      <a href="/feed.xml">RSS</a>
      <a href="/api/v1/status.json">JSON</a>
      <a href="/badge.svg">Badge</a>
    </footer>
  </main>

  <div class="fab-wrap" aria-label="Status Doctor Chat">
    <aside class="p-toast" id="privacy-toast" role="status" aria-label="Privacy and AI notice">
      <div class="p-toast-head">
        <span class="p-toast-title"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg> Privacy &amp; AI</span>
        <button class="p-toast-x" id="privacy-x" type="button" aria-label="Dismiss notice">×</button>
      </div>
      <p>No tracking cookies. We don&rsquo;t store your private chats, and AI replies are always labeled.</p>
      <div class="p-toast-foot">
        <a class="p-toast-link" href="https://automagik.si/privacy" target="_blank" rel="noopener">Privacy policy</a>
        <button class="p-toast-ok" id="privacy-ok" type="button">Got it</button>
      </div>
    </aside>
    <section class="chat-drawer" id="chat-drawer" hidden aria-label="Automagik Status Doctor Chat">
      <div class="chat-head">
        <div class="chat-head-id">
          <img src="/assets/triskle-doctor.webp" width="34" height="34" alt=""/>
          <div>
            <div class="chat-name-row">
              <strong>Status Doctor</strong>
              <span class="rating-pill" id="doctor-rating-pill" title="Autonomous support rating (0.0–5.0 from visitor helpfulness votes)">
                <span class="rating-star" aria-hidden="true">★</span>
                <span id="doctor-rating-text">${escapeHtml(ratingHeaderText)}</span>
              </span>
            </div>
            <small>${snapshot.doctor_agent_live ? "Live Automagik agent" : "Live status helper · full agent connecting soon"}</small>
          </div>
        </div>
        <button class="chat-close" id="chat-close" type="button" aria-label="Close chat">×</button>
      </div>
      ${doctorDrawerBody}
    </section>
    <button class="fab" id="fab-doctor" type="button" aria-expanded="false" aria-controls="chat-drawer">
      <img src="/assets/triskle-doctor.webp" width="40" height="40" alt=""/>
      <span>Ask Status Doctor</span>
      <span class="fab-rating" id="fab-rating"${ratingFabText ? "" : " hidden"}>${escapeHtml(ratingFabText)}</span>
      <span class="fab-dot ${snapshot.doctor_agent_live ? "" : "pending"}" aria-hidden="true"></span>
    </button>
  </div>

  <script>
  (() => {
    const btnRep = document.getElementById("btn-report");
    const pRep = document.getElementById("panel-report");
    const repAns = document.getElementById("rep-answer");
    const fab = document.getElementById("fab-doctor");
    const drawer = document.getElementById("chat-drawer");
    const closeBtn = document.getElementById("chat-close");
    const pToast = document.getElementById("privacy-toast");
    const pOk = document.getElementById("privacy-ok");
    const pX = document.getElementById("privacy-x");
    const PRIV_KEY = "automagik_privacy_notice_v1";

    function isPrivacyDismissed() {
      try { return localStorage.getItem(PRIV_KEY) === "1"; } catch { return false; }
    }
    function dismissPrivacy() {
      if (pToast) pToast.hidden = true;
      try { localStorage.setItem(PRIV_KEY, "1"); } catch {}
    }
    if (pToast && isPrivacyDismissed()) pToast.hidden = true;
    if (pOk) pOk.addEventListener("click", dismissPrivacy);
    if (pX) pX.addEventListener("click", dismissPrivacy);

    const host = document.getElementById("chat-host");
    const fallback = document.getElementById("chat-fallback");
    let frameMounted = false;

    function mountAutomagikFrame() {
      if (!host || frameMounted) return;
      const src = host.dataset.embedUrl;
      if (!src) return;
      frameMounted = true;
      const frame = document.createElement("iframe");
      frame.className = "chat-frame";
      frame.src = src;
      frame.title = "Automagik Status Doctor Chat";
      frame.allow = "microphone";
      let loaded = false;
      const timer = setTimeout(() => {
        if (!loaded && fallback) {
          frame.hidden = true;
          fallback.hidden = false;
        }
      }, 6000);
      frame.addEventListener("load", () => {
        loaded = true;
        clearTimeout(timer);
      });
      frame.addEventListener("error", () => {
        clearTimeout(timer);
        frame.hidden = true;
        if (fallback) fallback.hidden = false;
      });
      host.prepend(frame);
    }

    function setDrawer(open) {
      drawer.hidden = !open;
      fab.setAttribute("aria-expanded", String(open));
      if (pToast) pToast.hidden = open || isPrivacyDismissed();
      if (open) {
        mountAutomagikFrame();
        const chatIn = document.getElementById("chat-input");
        if (chatIn) chatIn.focus();
      }
    }
    fab.addEventListener("click", () => setDrawer(drawer.hidden));
    closeBtn.addEventListener("click", () => setDrawer(false));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !drawer.hidden) setDrawer(false); });

    const chatForm = document.getElementById("chat-form");
    const chatInput = document.getElementById("chat-input");
    const chatSend = document.getElementById("chat-send");
    const chatLog = document.getElementById("chat-log");
    const chatChips = document.getElementById("chat-chips");
    const chatHistory = [];
    const sessionId = (typeof crypto !== "undefined" && crypto.randomUUID)
      ? crypto.randomUUID().slice(0, 16)
      : "sd-" + Math.random().toString(36).slice(2, 12);
    const ratingTextEl = document.getElementById("doctor-rating-text");
    const fabRatingEl = document.getElementById("fab-rating");
    const initFb = chatLog ? chatLog.querySelector(".chat-fb") : null;
    if (initFb && !initFb.dataset.turnId) {
      initFb.dataset.turnId = "welcome-" + sessionId;
    }

    function updateRatingUi(rating) {
      if (!rating || typeof rating.total !== "number") return;
      if (ratingTextEl) {
        ratingTextEl.textContent = rating.total > 0 && typeof rating.score === "number"
          ? rating.score.toFixed(1) + " (" + rating.total + ")"
          : "New";
      }
      if (fabRatingEl) {
        if (rating.total > 0 && typeof rating.score === "number") {
          fabRatingEl.textContent = "★ " + rating.score.toFixed(1);
          fabRatingEl.hidden = false;
        }
      }
    }

    function makeThumbSvg(kind) {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("width", "13");
      svg.setAttribute("height", "13");
      svg.setAttribute("viewBox", "0 0 24 24");
      svg.setAttribute("fill", "none");
      svg.setAttribute("stroke", "currentColor");
      svg.setAttribute("stroke-width", "2.1");
      svg.setAttribute("stroke-linecap", "round");
      svg.setAttribute("stroke-linejoin", "round");
      svg.setAttribute("aria-hidden", "true");
      const paths = kind === "up"
        ? ["M7 10v12", "M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"]
        : ["M17 14V2", "M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"];
      for (const d of paths) {
        const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
        p.setAttribute("d", d);
        svg.appendChild(p);
      }
      return svg;
    }

    function appendBubble(role, text, meta, turnId) {
      if (!chatLog) return null;
      const wrap = document.createElement("div");
      wrap.className = "chat-msg " + (role === "user" ? "chat-msg-user" : "chat-msg-bot");
      const p = document.createElement("p");
      p.textContent = text;
      wrap.appendChild(p);
      if (meta || turnId) {
        const foot = document.createElement("div");
        foot.className = "chat-foot";
        if (meta) {
          const m = document.createElement("span");
          m.className = "chat-meta";
          m.textContent = meta;
          foot.appendChild(m);
        }
        if (turnId) {
          const fb = document.createElement("div");
          fb.className = "chat-fb";
          fb.dataset.turnId = turnId;
          const lbl = document.createElement("span");
          lbl.className = "fb-label";
          lbl.textContent = "Was this helpful?";
          fb.appendChild(lbl);
          for (const kind of ["up", "down"]) {
            const btn = document.createElement("button");
            btn.className = "fb-btn";
            btn.type = "button";
            btn.dataset.vote = kind;
            btn.setAttribute("aria-label", kind === "up" ? "Yes, helpful" : "No, not helpful");
            btn.appendChild(makeThumbSvg(kind));
            fb.appendChild(btn);
          }
          foot.appendChild(fb);
        }
        wrap.appendChild(foot);
      }
      chatLog.appendChild(wrap);
      chatLog.scrollTop = chatLog.scrollHeight;
      return wrap;
    }

    if (chatLog) {
      chatLog.addEventListener("click", async (e) => {
        const btn = e.target.closest("button.fb-btn");
        if (!btn || btn.disabled) return;
        const bar = btn.closest(".chat-fb");
        if (!bar) return;
        const vote = btn.dataset.vote;
        const turnId = bar.dataset.turnId || ("turn-" + Date.now());
        const buttons = bar.querySelectorAll("button.fb-btn");
        buttons.forEach((b) => { b.disabled = true; });
        btn.classList.add(vote === "up" ? "picked-up" : "picked-down");
        const lbl = bar.querySelector(".fb-label");
        if (lbl) lbl.textContent = "Saving…";
        try {
          const res = await fetch("/api/v1/doctor/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ vote, turn_id: turnId, session_id: sessionId })
          });
          const data = await res.json();
          if (res.ok && data.rating) {
            updateRatingUi(data.rating);
            if (lbl) lbl.textContent = "Thanks for rating!";
          } else {
            if (lbl) lbl.textContent = data.error || "Saved locally";
          }
        } catch {
          if (lbl) lbl.textContent = "Couldn't save vote";
          buttons.forEach((b) => { b.disabled = false; });
        }
      });
    }

    async function sendDoctorMessage(text) {
      const msg = String(text || "").trim();
      if (!msg || !chatLog) return;
      if (chatChips) chatChips.hidden = true;
      appendBubble("user", msg);
      const pending = appendBubble("bot", "Checking live status…");
      if (chatSend) chatSend.disabled = true;
      try {
        const res = await fetch("/api/v1/doctor/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: sessionId, message: msg, history: chatHistory.slice(-6) })
        });
        const data = await res.json();
        if (pending) pending.remove();
        if (res.ok && data.reply) {
          const label = data.source === "isolated_status_doctor" ? "Status Doctor · Live" : "Live status check";
          appendBubble("bot", data.reply, label, data.turn_id || ("turn-" + Date.now()));
          if (data.doctor_rating) updateRatingUi(data.doctor_rating);
          chatHistory.push({ role: "user", content: msg });
          chatHistory.push({ role: "assistant", content: data.reply });
        } else {
          appendBubble("bot", data.error || "Please wait a moment and try again.");
        }
      } catch {
        if (pending) pending.remove();
        appendBubble("bot", "Couldn't reach the status service right now — please try again.");
      } finally {
        if (chatSend) chatSend.disabled = false;
        if (chatInput) chatInput.focus();
      }
    }

    if (chatForm && chatInput) {
      chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const val = chatInput.value.trim();
        if (!val) return;
        chatInput.value = "";
        sendDoctorMessage(val);
      });
    }
    if (chatChips) {
      chatChips.addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-prompt]");
        if (!btn) return;
        sendDoctorMessage(btn.dataset.prompt);
      });
    }

    btnRep.addEventListener("click", () => {
      const open = pRep.hidden;
      pRep.hidden = !open;
      if (open) document.getElementById("rep-msg").focus();
    });

    document.getElementById("form-report").addEventListener("submit", async (e) => {
      e.preventDefault();
      const app = document.getElementById("rep-app").value;
      const msg = document.getElementById("rep-msg").value.trim();
      if (!msg) return;
      repAns.hidden = false;
      repAns.textContent = "Sending…";
      try {
        const res = await fetch("/api/v1/reports", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ app, message: msg })
        });
        const data = await res.json();
        if (res.ok) {
          repAns.textContent = data.message || "Got it! Your report was saved and sent to the team.";
          document.getElementById("rep-msg").value = "";
        } else {
          repAns.textContent = data.error || "Please add a short note about what happened.";
        }
      } catch {
        repAns.textContent = "Couldn't send that just now — please try again.";
      }
    });
  })();
  </script>
</body>
</html>`;
}

const EDGE_RATE_BUCKETS = new Map();

export function checkEdgeRateLimit(key, nowMs, { limit = 12, windowMs = 60_000, store = EDGE_RATE_BUCKETS } = {}) {
  const bucketKey = String(key || "unknown");
  if (store.size > 1000) {
    for (const [k, v] of store.entries()) {
      if (nowMs >= v.resetAt) store.delete(k);
    }
  }
  const cur = store.get(bucketKey);
  if (!cur || nowMs >= cur.resetAt) {
    store.set(bucketKey, { count: 1, resetAt: nowMs + windowMs });
    return { allowed: true, remaining: Math.max(0, limit - 1), retryAfterSec: 0 };
  }
  if (cur.count >= limit) {
    return { allowed: false, remaining: 0, retryAfterSec: Math.max(1, Math.ceil((cur.resetAt - nowMs) / 1000)) };
  }
  cur.count += 1;
  return { allowed: true, remaining: Math.max(0, limit - cur.count), retryAfterSec: 0 };
}

function clientIpFromRequest(request) {
  const cfIp = request.headers.get("CF-Connecting-IP");
  if (cfIp) return cfIp.trim().slice(0, 64);
  const xff = request.headers.get("X-Forwarded-For");
  if (xff) return xff.split(",")[0].trim().slice(0, 64);
  return "anonymous";
}

export async function handleRequest(request, env, { fetchFn = fetch, nowDate = new Date(), rateStore = EDGE_RATE_BUCKETS } = {}) {
  const url = new URL(request.url);
  const path = url.pathname;
  const cors = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
  };

  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: cors });
  }

  // Authenticated internal endpoints (Akasha S7 + Status Doctor coworker)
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

  if (path === "/internal/notices" && request.method === "POST") {
    if (!authorizeInternal(request, env?.STATUS_INGEST_SECRET)) {
      return new Response(JSON.stringify({ error: "unauthorized" }), { status: 401, headers: { ...cors, "Content-Type": "application/json" } });
    }
    try {
      const payload = await request.json();
      const state = await loadState(env?.STATUS_KV);
      const notice = upsertNotice(state, payload, nowDate.toISOString());
      await saveState(env?.STATUS_KV, state);
      return new Response(JSON.stringify({ ok: true, notice }), { status: 200, headers: { ...cors, "Content-Type": "application/json" } });
    } catch (err) {
      return new Response(JSON.stringify({ error: String(err?.message || err) }), { status: 400, headers: { ...cors, "Content-Type": "application/json" } });
    }
  }

  if (path.startsWith("/internal/notices/") && request.method === "DELETE") {
    if (!authorizeInternal(request, env?.STATUS_INGEST_SECRET)) {
      return new Response(JSON.stringify({ error: "unauthorized" }), { status: 401, headers: { ...cors, "Content-Type": "application/json" } });
    }
    const id = decodeURIComponent(path.slice("/internal/notices/".length));
    const state = await loadState(env?.STATUS_KV);
    const removed = removeNotice(state, id);
    await saveState(env?.STATUS_KV, state);
    return new Response(JSON.stringify({ ok: true, removed }), { status: 200, headers: { ...cors, "Content-Type": "application/json" } });
  }

  if (path === "/internal/reports" && request.method === "GET") {
    if (!authorizeInternal(request, env?.STATUS_INGEST_SECRET)) {
      return new Response(JSON.stringify({ error: "unauthorized" }), { status: 401, headers: { ...cors, "Content-Type": "application/json" } });
    }
    const state = await loadState(env?.STATUS_KV);
    return new Response(JSON.stringify({ ok: true, reports: state.reports || [] }), { status: 200, headers: { ...cors, "Content-Type": "application/json" } });
  }

  if (path === "/internal/vantage-probe" && request.method === "POST") {
    if (!authorizeInternal(request, env?.STATUS_INGEST_SECRET)) {
      return new Response(JSON.stringify({ error: "unauthorized" }), { status: 401, headers: { ...cors, "Content-Type": "application/json" } });
    }
    try {
      const payload = await request.json();
      const state = await loadState(env?.STATUS_KV);
      const summary = recordSecondVantage(state, payload, nowDate.toISOString());
      await saveState(env?.STATUS_KV, state);
      return new Response(JSON.stringify({ ok: true, ...summary }), { status: 200, headers: { ...cors, "Content-Type": "application/json" } });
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

  // Public interactive Status Doctor endpoints (same-origin Worker proxy: zero anonymous origin traffic!)
  if ((path === "/api/v1/doctor/chat" || path === "/api/v1/doctor/ask") && request.method === "POST") {
    const rl = checkEdgeRateLimit(`chat:${clientIpFromRequest(request)}`, nowDate.getTime(), { limit: 12, windowMs: 60_000, store: rateStore });
    if (!rl.allowed) {
      return new Response(
        JSON.stringify({ ok: false, error: "Too many messages right now — please wait a few seconds and try again." }),
        { status: 429, headers: { ...cors, "Content-Type": "application/json", "Retry-After": String(rl.retryAfterSec) } }
      );
    }
    try {
      const body = await request.json();
      const question = String(body?.message ?? body?.question ?? "").trim().slice(0, 500);
      if (!question) {
        return new Response(JSON.stringify({ error: "Ask a short question first." }), { status: 400, headers: { ...cors, "Content-Type": "application/json" } });
      }
      const sessionId = String(body?.session_id || "").replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 64);
      const history = Array.isArray(body?.history)
        ? body.history
            .slice(-8)
            .filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string" && m.content.trim())
            .map((m) => ({ role: m.role, content: m.content.trim().slice(0, 600) }))
        : [];
      const state = await loadState(env?.STATUS_KV);
      const snapshot = buildPublicSnapshot(state, {
        nowDate,
        doctorEmbedUrl: env?.STATUS_DOCTOR_EMBED_URL || "",
        doctorApiLive: Boolean(env?.STATUS_DOCTOR_API_URL && String(env.STATUS_DOCTOR_API_URL).trim()),
      });

      const turnId = `turn-${nowDate.getTime().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

      // Gap 1 (No-AI Deterministic Fallback): bounded 8s timeout + Cloudflare Access service-token + Bearer auth
      if (env?.STATUS_DOCTOR_API_URL) {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 8000);
        try {
          const upstreamHeaders = { "Content-Type": "application/json", "User-Agent": USER_AGENT };
          if (env.STATUS_DOCTOR_API_TOKEN) upstreamHeaders.Authorization = `Bearer ${env.STATUS_DOCTOR_API_TOKEN}`;
          if (env.CF_ACCESS_CLIENT_ID && env.CF_ACCESS_CLIENT_SECRET) {
            upstreamHeaders["CF-Access-Client-Id"] = env.CF_ACCESS_CLIENT_ID;
            upstreamHeaders["CF-Access-Client-Secret"] = env.CF_ACCESS_CLIENT_SECRET;
          }
          const up = await fetchFn(env.STATUS_DOCTOR_API_URL, {
            method: "POST",
            headers: upstreamHeaders,
            signal: controller.signal,
            body: JSON.stringify({
              session_id: sessionId || undefined,
              turn_id: turnId,
              message: question,
              question,
              history,
              overall: snapshot.overall,
              doctor_rating: snapshot.doctor_rating,
              components: snapshot.components.filter((c) => c.primary).map((c) => ({ id: c.id, name: c.name, status: c.current_status })),
              incidents: snapshot.incidents.slice(0, 5),
              notices: snapshot.notices,
            }),
          });
          if (up.ok) {
            const data = await up.json();
            const replyText = typeof data?.reply === "string" && data.reply.trim()
              ? data.reply.trim()
              : (typeof data?.message === "string" && data.message.trim() ? data.message.trim() : "");
            if (replyText) {
              return new Response(JSON.stringify({ ok: true, turn_id: turnId, source: "isolated_status_doctor", mood: data.mood || "wave", reply: replyText, doctor_rating: snapshot.doctor_rating }), {
                status: 200,
                headers: { ...cors, "Content-Type": "application/json" },
              });
            }
          }
        } catch {
          // Graceful deterministic edge fallback below when Doctor times out or is unreachable
        } finally {
          clearTimeout(timer);
        }
      }

      const fallback = answerDoctorFallback(question, snapshot);
      return new Response(JSON.stringify({ ok: true, turn_id: turnId, source: "deterministic_edge_fallback", doctor_rating: snapshot.doctor_rating, ...fallback }), {
        status: 200,
        headers: { ...cors, "Content-Type": "application/json" },
      });
    } catch {
      return new Response(JSON.stringify({ error: "Invalid request." }), { status: 400, headers: { ...cors, "Content-Type": "application/json" } });
    }
  }

  if (path === "/api/v1/doctor/feedback" && request.method === "POST") {
    const rl = checkEdgeRateLimit(`fb:${clientIpFromRequest(request)}`, nowDate.getTime(), { limit: 20, windowMs: 60_000, store: rateStore });
    if (!rl.allowed) {
      return new Response(
        JSON.stringify({ ok: false, error: "Too many ratings right now — please wait a moment." }),
        { status: 429, headers: { ...cors, "Content-Type": "application/json", "Retry-After": String(rl.retryAfterSec) } }
      );
    }
    try {
      const body = await request.json();
      const state = await loadState(env?.STATUS_KV);
      const outcome = recordDoctorFeedback(state, body, nowDate.toISOString());
      if (!outcome.duplicate) {
        await saveState(env?.STATUS_KV, state);
      }
      return new Response(JSON.stringify({ ok: true, duplicate: outcome.duplicate, rating: outcome.rating }), {
        status: 200,
        headers: { ...cors, "Content-Type": "application/json" },
      });
    } catch (err) {
      return new Response(JSON.stringify({ error: String(err?.message || "Invalid feedback") }), {
        status: 400,
        headers: { ...cors, "Content-Type": "application/json" },
      });
    }
  }

  if (path === "/api/v1/reports" && request.method === "POST") {
    const rl = checkEdgeRateLimit(`report:${clientIpFromRequest(request)}`, nowDate.getTime(), { limit: 6, windowMs: 60_000, store: rateStore });
    if (!rl.allowed) {
      return new Response(
        JSON.stringify({ ok: false, error: "You've sent a few reports already — please wait a minute before sending another." }),
        { status: 429, headers: { ...cors, "Content-Type": "application/json", "Retry-After": String(rl.retryAfterSec) } }
      );
    }
    try {
      const body = await request.json();
      const state = await loadState(env?.STATUS_KV);
      const report = recordUserReport(state, body, nowDate.toISOString());
      await saveState(env?.STATUS_KV, state);

      // Best-effort forward to isolated Status Doctor coworker webhook (bounded 3.5s timeout + CF Access service token)
      if (env?.STATUS_REPORT_WEBHOOK_URL) {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 3500);
        try {
          const whHeaders = { "Content-Type": "application/json", "User-Agent": USER_AGENT };
          if (env.STATUS_DOCTOR_API_TOKEN) whHeaders.Authorization = `Bearer ${env.STATUS_DOCTOR_API_TOKEN}`;
          if (env.CF_ACCESS_CLIENT_ID && env.CF_ACCESS_CLIENT_SECRET) {
            whHeaders["CF-Access-Client-Id"] = env.CF_ACCESS_CLIENT_ID;
            whHeaders["CF-Access-Client-Secret"] = env.CF_ACCESS_CLIENT_SECRET;
          }
          await fetchFn(env.STATUS_REPORT_WEBHOOK_URL, { method: "POST", headers: whHeaders, signal: controller.signal, body: JSON.stringify(report) });
        } catch {
          // Already safely persisted in edge STATUS_KV
        } finally {
          clearTimeout(timer);
        }
      }

      return new Response(JSON.stringify({
        ok: true,
        report_id: report.id,
        message: "Got it! Status Doctor logged your report and alerted the team.",
      }), { status: 200, headers: { ...cors, "Content-Type": "application/json" } });
    } catch (err) {
      return new Response(JSON.stringify({ error: String(err?.message || "Invalid report") }), { status: 400, headers: { ...cors, "Content-Type": "application/json" } });
    }
  }

  const state = await loadState(env?.STATUS_KV);
  const snapshot = buildPublicSnapshot(state, {
    nowDate,
    doctorEmbedUrl: env?.STATUS_DOCTOR_EMBED_URL || "",
    doctorApiLive: Boolean(env?.STATUS_DOCTOR_API_URL && String(env.STATUS_DOCTOR_API_URL).trim()),
  });

  if (path === "/api/v1/status.json") {
    const compact = {
      schema_version: snapshot.schema_version,
      domain: snapshot.domain,
      updated_at: snapshot.updated_at,
      overall: snapshot.overall,
      second_vantage: snapshot.second_vantage,
      doctor_agent_live: snapshot.doctor_agent_live,
      doctor_rating: snapshot.doctor_rating,
      notices: snapshot.notices,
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
