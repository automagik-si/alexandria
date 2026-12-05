/**
 * Alexandria Global Inference CDN — Cloudflare Worker Edge Geo-Router
 *
 * Trusted external primitives: Cloudflare (Workers, KV, Tunnel, R2) + Tailscale mesh only.
 * Everything else (id.automagik.si, arca, akasha, alexandria) stays 100% self-hosted at home.
 *
 * Responsibilities:
 *   1. Pin warm sessions (`X-Alex-Pop`) to their original PoP (Thesis 1 KV cache preservation).
 *   2. Route new sessions from `request.cf.continent` to the closest `ready` regional PoP.
 *   3. If the home continent's PoP is `cold` or `warming`, immediately serve via the nearest
 *      warm anchor PoP (zero dropped requests) AND asynchronously signal home Jerry/Akasha
 *      via `ctx.waitUntil` to wake a local GPU PoP (debounced in KV).
 *   4. Emit transparent observability headers (`X-Alex-Edge-Colo`, `X-Alex-Pop`,
 *      `X-Alex-Pop-State`, `X-Alex-Fallback`, `X-Alex-Grid-Region`).
 */

const CONTINENT_TO_PRIMARY_POP = {
  SA: "sa-east",
  NA: "us-east",
  EU: "eu-north",
  AS: "ap-northeast",
  OC: "ap-northeast",
  AF: "af-south",
};

const FALLBACK_ORDERS = {
  "sa-east": ["us-east", "eu-north"],
  "us-east": ["sa-east", "eu-north"],
  "eu-north": ["us-east", "sa-east"],
  "ap-northeast": ["us-east", "eu-north"],
  "af-south": ["eu-north", "sa-east"],
};

/**
 * Pure routing decision function (shared between live Worker and automated tests).
 *
 * @param {object} params
 * @param {string} params.continent - Cloudflare `request.cf.continent` (e.g. "SA", "EU", "AS")
 * @param {string|null} params.pinnedPop - Client `X-Alex-Pop` header for warm multi-turn sessions
 * @param {Record<string, {status: string, origin: string, grid_region?: string}>} params.registry
 * @returns {{popId: string, origin: string, gridRegion: string, state: string, fallback: boolean, wakeupPopId: string|null, reason: string}}
 */
export function resolvePopRoute({ continent, pinnedPop, registry }) {
  const normCont = String(continent || "SA").toUpperCase();
  const primaryPop = CONTINENT_TO_PRIMARY_POP[normCont] || "sa-east";

  // 1. Thesis 1 PoP stickiness: keep warm sessions on their pinned PoP whenever it is ready
  if (pinnedPop && registry[pinnedPop] && registry[pinnedPop].status === "ready") {
    return {
      popId: pinnedPop,
      origin: registry[pinnedPop].origin,
      gridRegion: registry[pinnedPop].grid_region || "GLOBAL_CONSERVATIVE",
      state: "ready",
      fallback: false,
      wakeupPopId: null,
      reason: "thesis1_pinned_pop_hit",
    };
  }

  // 2. Ideal path: user's primary regional PoP is warm & canary-verified
  if (registry[primaryPop] && registry[primaryPop].status === "ready") {
    return {
      popId: primaryPop,
      origin: registry[primaryPop].origin,
      gridRegion: registry[primaryPop].grid_region || "GLOBAL_CONSERVATIVE",
      state: "ready",
      fallback: false,
      wakeupPopId: null,
      reason: "primary_regional_pop_ready",
    };
  }

  // 3. Cold-start bridge: serve immediately from nearest warm fallback anchor while signaling Jerry
  const primaryState = (registry[primaryPop] && registry[primaryPop].status) || "cold";
  const shouldWake = primaryState === "cold";
  const fallbacks = FALLBACK_ORDERS[primaryPop] || ["sa-east", "us-east"];

  for (const candidate of fallbacks) {
    if (registry[candidate] && registry[candidate].status === "ready") {
      return {
        popId: candidate,
        origin: registry[candidate].origin,
        gridRegion: registry[candidate].grid_region || "GLOBAL_CONSERVATIVE",
        state: primaryState,
        fallback: true,
        wakeupPopId: shouldWake ? primaryPop : null,
        reason: `fallback_while_${primaryPop}_${primaryState}`,
      };
    }
  }

  // 4. Last-resort fallback: pick any ready PoP in registry
  for (const [pid, info] of Object.entries(registry)) {
    if (info && info.status === "ready") {
      return {
        popId: pid,
        origin: info.origin,
        gridRegion: info.grid_region || "GLOBAL_CONSERVATIVE",
        state: primaryState,
        fallback: true,
        wakeupPopId: shouldWake ? primaryPop : null,
        reason: "last_resort_ready_pop",
      };
    }
  }

  throw new Error("No ready regional GPU PoP available in POP_REGISTRY");
}

async function loadRegistry(env) {
  if (env.POP_REGISTRY) {
    const raw = await env.POP_REGISTRY.get("pops_v1", "json");
    if (raw && typeof raw === "object") {
      return raw;
    }
  }
  // Safe default single-anchor fallback pointing to home gateway origin
  const defaultOrigin = env.DEFAULT_ORIGIN || "https://llm.automagik.si";
  return {
    "sa-east": { status: "ready", origin: defaultOrigin, grid_region: "BR" },
  };
}

async function maybeWakeRegionalPop(env, popId, continent, country) {
  if (!popId || !env.JERRY_WAKEUP_URL || !env.JERRY_WAKEUP_TOKEN) {
    return;
  }
  // Debounce wakeup calls in KV for 90s so bursts don't storm Jerry
  const debounceKey = `wakeup_lock:${popId}`;
  if (env.POP_REGISTRY) {
    const existing = await env.POP_REGISTRY.get(debounceKey);
    if (existing) {
      return;
    }
    await env.POP_REGISTRY.put(debounceKey, String(Date.now()), { expirationTtl: 90 });
  }
  await fetch(env.JERRY_WAKEUP_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${env.JERRY_WAKEUP_TOKEN}`,
      "User-Agent": "alexandria-edge-worker/1.0",
    },
    body: JSON.stringify({
      pop_id: popId,
      continent,
      country,
      requested_at: new Date().toISOString(),
    }),
  }).catch(() => {});
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const cf = request.cf || {};
    const continent = cf.continent || "SA";
    const country = cf.country || "BR";
    const colo = cf.colo || "UNKNOWN";

    if (url.pathname === "/_edge/healthz") {
      const registry = await loadRegistry(env);
      return new Response(
        JSON.stringify({ status: "ok", colo, continent, pops: Object.keys(registry) }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    const registry = await loadRegistry(env);
    const pinnedPop = request.headers.get("X-Alex-Pop");
    const route = resolvePopRoute({ continent, pinnedPop, registry });

    if (route.wakeupPopId) {
      ctx.waitUntil(maybeWakeRegionalPop(env, route.wakeupPopId, continent, country));
    }

    const targetUrl = new URL(url.pathname + url.search, route.origin);
    const fwdHeaders = new Headers(request.headers);
    fwdHeaders.set("X-Alex-Edge-Colo", colo);
    fwdHeaders.set("X-Alex-Edge-Continent", continent);
    fwdHeaders.set("X-Alex-Target-Pop", route.popId);

    const upstreamResp = await fetch(targetUrl.toString(), {
      method: request.method,
      headers: fwdHeaders,
      body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
      redirect: "manual",
    });

    const outHeaders = new Headers(upstreamResp.headers);
    outHeaders.set("X-Alex-Edge-Colo", colo);
    outHeaders.set("X-Alex-Pop", route.popId);
    outHeaders.set("X-Alex-Pop-State", route.state);
    outHeaders.set("X-Alex-Fallback", route.fallback ? "true" : "false");
    outHeaders.set("X-Alex-Grid-Region", route.gridRegion);
    outHeaders.set("X-Alex-Pop-Reason", route.reason);

    return new Response(upstreamResp.body, {
      status: upstreamResp.status,
      statusText: upstreamResp.statusText,
      headers: outHeaders,
    });
  },
};
