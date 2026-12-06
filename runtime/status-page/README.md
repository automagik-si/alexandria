# Automagik Status (`https://status.automagik.si`)

Zero-dependency **Cloudflare Workers + KV + Static Assets** public status page and synthetic prober for every Automagik app (`Alex AI`, `Sign-In`, `Arca Cloud`, `Automagik Website`, `Realism Mark`), paired with an **isolated Automagik `Status Doctor` instance** (completely decoupled from Akasha so Status Doctor stays online even during an Akasha or LLM cluster outage!).

## Highlights

- **Independent failure domain:** Edge page + KV + static Automagik brand assets live 100% on Cloudflare Edge; Status Doctor runs in its own isolated Automagik instance (see [`status-doctor-spec.json`](status-doctor-spec.json)).
- **Automagik Stage Design System & Characters:** Cream-by-day / plum-by-night Stage sky, constellations, official 3-color lockup, **Genie** reacting to live system health, and **Omni** hosting the embedded Status Doctor.
- **Plain human language:** Simple non-technical names (`Working`, `Slow`, `Down`), 5 clean primary rows with collapsible Alex AI models, honest 90-day bars (unprobed days stay neutral).
- **Top Pinned Board & Embedded Status Doctor:** Pinned notices (`POST/DELETE /internal/notices`), inline **Ask Status Doctor** (`POST /api/v1/doctor/ask` with resilient edge fallback), and 2-field visitor **Report a problem** (`POST /api/v1/reports`).

## Routes

| Route | Purpose |
| :--- | :--- |
| `GET /` | Public Automagik Stage status page with Pinned Board, Status Doctor, and 90-day bars |
| `GET /api/v1/status.json` | Machine-readable live status, pinned notices & incidents (CORS-enabled) |
| `GET /api/v1/components.json` | Full 90-day daily uptime buckets |
| `POST /api/v1/doctor/ask` | Visitor question -> isolated Status Doctor (with instant edge fallback) |
| `POST /api/v1/reports` | Visitor outage report -> stored in KV & forwarded to Status Doctor |
| `GET /feed.xml` | Atom 1.0 incident feed |
| `GET /badge.svg` | Embeddable SVG status badge |
| `POST /internal/notices` | Bearer-authenticated Pinned Board upsert |
| `DELETE /internal/notices/:id` | Bearer-authenticated Pinned Board remove |
| `POST /internal/incidents` | Bearer-authenticated incident upsert |
| `GET /internal/reports` | Bearer-authenticated visitor outage report queue |
| `POST /internal/probe-now` | Bearer-authenticated immediate probe sweep |

## Deploy in 4 Commands

```bash
cd runtime/status-page
cp wrangler.toml.example wrangler.toml
npx wrangler kv namespace create STATUS_KV   # paste returned id into wrangler.toml
npx wrangler secret put STATUS_INGEST_SECRET
npx wrangler secret put STATUS_PROBE_API_KEY # optional: enables direct /v1/models tier check
npx wrangler deploy
```

After deploy, seed the first live sample immediately:

```bash
curl -X POST https://status.automagik.si/internal/probe-now \
  -H "Authorization: Bearer $STATUS_INGEST_SECRET"
```
