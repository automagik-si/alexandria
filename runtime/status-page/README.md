# Sovereign Edge Status Page (`https://status.automagik.si`)

Zero-dependency **Cloudflare Workers + KV** public status page and synthetic prober for every Automagik service (`llm.automagik.si`, `id.automagik.si`, `arca.automagik.si`, `automagik.si`, `realism.automagik.si`).

## Why Cloudflare Edge?

- **True independent failure domain:** Stays 100% online and reports outages even if every origin server goes dark.
- **100% sovereign:** Zero 3rd-party status SaaS vendors; fits inside the Cloudflare + Tailscale external boundary at `$0/mo`.
- **Honest 90-day bars:** Unprobed days render explicitly as `no_data` — never fabricated 100% green history.
- **Automagik Design System:** Cream-by-day / plum-by-night Stage palette matching `id.automagik.si` and `automagik.si`.

## Public & Internal Routes

| Route | Purpose |
| :--- | :--- |
| `GET /` | Public HTML status page with 90-day uptime bars, live latency, and incident history |
| `GET /api/v1/status.json` | Machine-readable live status summary (CORS-enabled) |
| `GET /api/v1/components.json` | Full 90-day daily uptime buckets for every service |
| `GET /feed.xml` | Valid Atom 1.0 incident feed |
| `GET /badge.svg` | Live embeddable SVG status badge |
| `POST /internal/incidents` | Bearer-authenticated webhook for Akasha S7 auto-incidents |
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
