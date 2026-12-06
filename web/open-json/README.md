# Alexandria `/open.json` Transparency Feed (`web/open-json/`)

Machine-readable public transparency endpoint contract served by **Akasha** and **`automagik.si/alexandria`**, proving Fair Economics math, open-weight provenance, live measured receipts, and strict Charter honesty without marketing fluff.

## Files
- **[`open-json-schema.json`](open-json-schema.json)** — JSON Schema Draft 2020-12 contract.
- **[`generate_open_json.py`](generate_open_json.py)** — Deterministic generator & CI freshness verifier (`--check`).
- **[`open.json`](open.json)** — Generated snapshot verified in CI against `alex-catalog.json`, `sustainability/grid-factors.json`, `runtime/global-pops.json`, and live benchmark receipts.
- **[`test_open_json.py`](test_open_json.py)** — Unit tests enforcing Charter honesty (carbon removal = `Proposal` until first public receipt, user Commons datasets = `None yet`, zero crypto tokens, zero internal model leaks).

## Regenerate & Verify
```bash
PYTHONDONTWRITEBYTECODE=1 python3 web/open-json/generate_open_json.py
PYTHONDONTWRITEBYTECODE=1 python3 web/open-json/generate_open_json.py --check
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s web/open-json -v
```
