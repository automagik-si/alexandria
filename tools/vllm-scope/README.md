# vllm-scope

**Live, interactive terminal UI for any local or remote vLLM server — zero Prometheus, zero Grafana.**

Reads vLLM's built-in `/metrics` HTTP endpoint directly and turns its ~70 raw counters, gauges, and histograms into real-time throughput sparklines, P50/P95/P99 latency tables, speculative-decoding per-position decay bars, KV/prefix cache insights, automatic plain-English diagnostics, and a searchable Metrics Explorer.

## Quick Start (1 command, anywhere — Linux or macOS)

From inside this repo:
```bash
uv run --project tools/vllm-scope vllm-scope http://127.0.0.1:8000
```

Or run directly from GitHub without cloning (`uvx`):
```bash
uvx --from "git+https://github.com/namastex888/inference-recipes.git#subdirectory=tools/vllm-scope" \
  vllm-scope https://your-vllm-server:8000
```

## Options

| Flag / Env | Description |
|---|---|
| `URL` / `VLLM_SCOPE_URL` | Base server URL or explicit `/metrics` URL (default: `http://127.0.0.1:8000`) |
| `--token` / `VLLM_SCOPE_TOKEN` | Optional Bearer token if your proxy requires authentication |
| `--interval 1.0` | Poll interval in seconds (`0.5`–`10.0`) |
| `-k`, `--insecure` | Skip TLS certificate verification for self-signed endpoints |

## Keybindings

- `1`–`5`: Switch tabs (**Overview**, **Latency**, **Spec Decode**, **KV & Cache**, **Metrics Explorer**)
- `/`: Jump to live metric filter in **Explorer**
- `u`: Switch target vLLM server URL on the fly
- `p`: Pause / resume polling
- `+` / `-`: Adjust refresh interval
- `r`: Reset sparkline history
- `q` / `Ctrl+C`: Quit
