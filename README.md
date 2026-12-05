# Alexandria

**Human, open, collective, sustainable intelligence — built in public, mirrored everywhere, impossible to erase.**

Alexandria is the unified open monorepo of the **[`we unfold`](https://weunfold.ai/manifesto.html) / Open Intelligence** initiative ([`automagik.si/alexandria`](https://automagik.si/alexandria) · [`weunfold.ai/initiatives/alexandria/`](https://weunfold.ai/initiatives/alexandria/)). It brings together everything required to run, price, route, benchmark, scrub, and sustain open-weight intelligence on real hardware — from one-command consumer GPU inference recipes to the **Alex** public model catalog (`https://llm.automagik.si/v1`), Thesis 1 cache-aware auto-routing, deterministic Brazilian & universal PII scrubbing, and honest carbon-accounting ledgers.

> **Multi-mirror resilience ("so it can't burn"):**
> - Canonical: [`github.com/automagik-si/alexandria`](https://github.com/automagik-si/alexandria)
> - Public mirror: [`github.com/weunfold/alexandria`](https://github.com/weunfold/alexandria)
> - Legacy inference-recipes bridge: [`github.com/namastex888/inference-recipes`](https://github.com/namastex888/inference-recipes)
> - Licenses: **Apache-2.0** ([`LICENSE`](LICENSE)) for code · **CC BY 4.0** ([`LICENSE-DATA`](LICENSE-DATA)) for scrolls, benchmarks, and data · [Manifesto Link](MANIFESTO-LINK.md) · [Agent Index (`llms.txt`)](llms.txt)

---

## The 9 Pillars of Alexandria

| Pillar | Directory / Feed | What Lives Here |
|---|---|---|
| **1. Alex Catalog & Fair Economics** | [`alex-catalog.json`](alex-catalog.json) · [`catalog/`](catalog/README.md) · [`tools/alex-roster/`](tools/alex-roster/ARCA-ROSTER-RUST-SPEC.md) | 24 public `alex-*` roles, 5 internal-only license-gated roles, deterministic integer pico-USD pricing generator (`table`, `litellm`, `open-json`), Rust `crates/arca-roster` spec |
| **2. Scrolls (GPU Recipes & Warnings)** | [`recipes.json`](recipes.json) · [`gpu-economics.json`](gpu-economics.json) · [`models/`](models/qwen4/README.md) · [`scrolls/`](scrolls/README.md) | Verified consumer GPU inference recipes, pure BF16 KV records, 7-GPU economics ranking, and negative-result [warnings](scrolls/warnings/README.md) |
| **3. Cognition & Understanding the Past** | [`cognition/`](cognition/README.md) · [`cognition/decide/`](cognition/decide/hysteresis.py) | `model: "alex"` auto-router with **Thesis 1 Cache-Aware Session Hysteresis**, plus zero-invalidation sidecar micro-models (`alex-decide`, `alex-date`, `alex-memory-guard`, `alex-ocr-triage`, `alex-turn`, `alex-rerank`) |
| **4. Commons, Consent & PII Scrubber** | [`commons/consent/`](commons/consent/README.md) · [`commons/pii/`](commons/pii/brazil_validators.py) · [`commons/datasets/`](commons/datasets/README.md) | Two-boundary privacy contract (Arca private pods & Brain = *"No; never shared"*), deterministic Brazilian/universal PII scrubber (`alex-pii`) with zero-raw-PII audit manifests, LGPD health/legal exclusion |
| **5. Intelligence Score & Speed Gate** | [`intelligence-score/`](intelligence-score/README.md) | Held-out evaluation board + mandatory `speed_sla` promotion gate so no challenger model degrades live user speed |
| **6. Sustainability & Carbon Ledger** | [`sustainability/`](sustainability/carbon-policy.md) · [`sustainability/grid-factors.json`](sustainability/grid-factors.json) · [`sustainability/receipts/`](sustainability/receipts/README.md) | Per-token `Wh/1M`, `gCO2e/1M`, PUE `1.15`, and `2×` verified carbon removal at `$150/t` pass-through — strictly labelled **Proposal** until the first public retirement receipt is published (zero crypto tokens) |
| **7. Runtime, Pools & Canaries** | [`runtime/`](runtime/README.md) · [`jerry-pools.json`](jerry-pools.json) · [`canaries.json`](canaries.json) · [`tools/worker-images/`](tools/worker-images/README.md) · [`tools/vllm-scope/`](tools/vllm-scope/README.md) | Dynamic 5-tier GPU pool policy, 3-prompt health canaries, pre-baked SM80/89/120 OCI worker builds, and the `vllm-scope` live TUI |
| **8. Calm Brand & Web Tokens** | [`web/brand/`](web/brand/README.md) · [`web/brand/tokens.json`](web/brand/tokens.json) | Green, natural, calm botanical design system (*calm — yet blazing fast*) shared across `automagik.si/alexandria` and `weunfold.ai` |
| **9. Master Index, CI & Mirroring** | [`scrolls.json`](scrolls.json) · [`scripts/`](scripts/verify-all.py) · [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Automated unit tests, JSON schema & invariant verification, fail-closed public privacy scanner, and dual-remote release mirroring |

---

## Alex Public Model Roster & Fair Economics

All public `alex-*` LLMs currently run on stock **`Qwen/Qwen4-35B-A3B`** (`Apache-2.0`, 3.8B active / 35B total) while we align hardware capacity and benchmark challengers under mandatory `speed_sla` gates.

- **Fair Economics Formula:**
  - `50%` target utilization (never pricing off 100%-saturated synthetic bursts)
  - `15%` fair margin = `10%` infrastructure reserve (capped at 6 months runway) + `5%` Commons training & `alex-free` marginal energy
  - **Half-Savings** on our own measured efficiency gains (`50%` immediate user price cut / `50%` reserve until capped, then `100%` to users — never pegged to competitor pricing)
  - **2× Verified Carbon Removal (*Proposal until first public receipt*):** `$150/tonne CO2e` direct pass-through (`0%` margin, `PUE 1.15`, zero crypto/tradable tokens)
  - **Brazilian *por dentro* tax gross-up:** `gross = net / (1 - tax_rate)` (default `15%`, overridable via `ALEX_TAX_RATE`)
- **Zero-Waste `alex-free` (`$0.00`):** Work-conserving spare capacity — no static rate limit when idle capacity exists; tracks real `Wh/1M` and `gCO2e/1M` internally funded by the 5% Commons slice.
- **License Hard-Gate:** Only permissive commercial licenses (`Apache-2.0`, `MIT`, `BSD-2/3-Clause`, `CC-BY-4.0`) may ever enter the public billing roster. Research/NC weights (e.g., `fishaudio/drama-3` internal PT-BR/EN voice demo) are hard-blocked from public pricing and LiteLLM generation by unit tests.

Inspect live computed pricing or emit LiteLLM / `/open.json` feeds directly:

```bash
python3 tools/alex-roster/generate_litellm_pricing.py --format table
python3 tools/alex-roster/generate_litellm_pricing.py --format open-json
```

---

## Quick Start — Self-Host Consumer GPU Inference (1 command)

Anyone can run Alexandria's verified inference recipes locally with zero obligation to our cloud:

```bash
git clone https://github.com/automagik-si/alexandria.git && cd alexandria
./deploy.sh --model inkling2-mini --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv
```

Preview the exact command without launching:

```bash
./deploy.sh --model inkling2-mini --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv --dry-run
```

---

## Verified Consumer GPU Model Families

| Model Family | Status | Verified Consumer GPU Rigs | Best Verified Throughput | Folder |
|---|---|---|---|---|
| **Inkling-2-Mini** *(26.4B MoE, NVFP4, DSpark + [HF Variants](models/inkling2-mini/VARIANTS.md))* | **Live & Verified** | 2× RTX 4060 Ti 16GB (SM89, no P2P) | **350.77 tok/s** steady (`Prime`, 16s @ 200k) · **334.05 tok/s** (`Base`) · **315.0 tok/s** (`Prime`, 8s @ 262k) | [models/inkling2-mini](models/inkling2-mini/README.md) |
| **Qwen4-35B-A3B** *(35B MoE, 3.8B active, GDN/QSA + 20B PLE, Native Vision, **7-GPU Multi-Engine Ranking**)* | **Live & Verified** | **7 GPU Configs:** RTX PRO 6000 Max-Q 96GB · RTX PRO 5000 48GB · RTX 5090 32GB · 2× RTX 5070 Ti 16GB · RTX 4090 48GB · 2× RTX 4060 Ti 16GB · CMP 170HX 64GB | **`5,306.7 tok/s`** (`PRO 6000 96GB` `c=128`, `14.5 Wh/1M`) · **`2,669.1 tok/s`** (`CMP 170HX 64GB` SM80 patch, **Pure BF16 KV**, **`$0.045/1M`** / `$0.039` floor!) · **`567.5 / 391.3 tok/s`** (`RTX 5090` `c=1`) | [models/qwen4](models/qwen4/README.md) · [7-GPU Ranking](models/qwen4/MULTI-GPU-RANKING.md) |

---

## Featured Leaderboard — Qwen4-35B-A3B (2× RTX 4060 Ti 16GB, Ada SM89, No P2P)

Benchmarked across **4 engines** (`SGLang NVFP4`, `Strata qwen4-opt`, `tqLLM 2.0.0`, `llama.cpp`) with Q4+ weights only, `reasoning_effort=high`, `<= 200 ms` `nvidia-smi` telemetry, full-context admission proofs, and multi-agent Realism-Bench v2.0 swarm runs.

| Profile & Engine | KV Cache | Context × Slots | Spec / Architecture | 1-Stream | Peak Aggregate | Highlights | Recipe |
|---|---|---|---:|---:|---:|---|---|
| **`sglang-maxtps-s64`** (SGLang NVFP4) | FP8 KV (`164K`) | `131K` (`64` seqs) | TP2 NVFP4 + BF16 Mamba | 63.3 tok/s | **`924.59 tok/s` pk** (`837.9` E2E @ `c=64`) | All-time consumer record (`64/64` OK, `0` OOM) | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`sglang-131k-nvfp4-s32`** (SGLang NVFP4) | **Pure BF16 KV** | `131K` (`32` seqs) | TP2 NVFP4 + BF16 Mamba | 63.3 / 61.0 | **`588.63 tok/s`** (`588.8` pk @ `c=32`) | Zero KV quant record (`+67.8%` vs Inkling-2-Mini-Prime) | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`strata-w24-batch48`** *(27-line patch)* | `Q4_0` KV (`393K`) | `8K × 48` | `WINDOW_MAX_T=24` + `NTILES=3` | 144.4 tok/s | **`585.56 tok/s` pk** (`407.5` E2E @ `c=48`) | `+63.1%` over vanilla `w8`, `100%` experts in VRAM | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`strata-w16-batch32`** (Strata stock flag) | `Q4_0` KV (`524K`) | `16K × 32` | `WINDOW_MAX_T=16` adaptive | **144.4 tok/s** | **`560.1 tok/s` pk** (`419.1` E2E @ `c=32`) | Adaptive `c=1` MTP ↔ `c=32` (`+56%` vs `w8`) | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`strata-swarm-6x131k-pipedmtp`** (Strata `v0.2.28`) | `Q4_0` KV (`786K` + `12G` RAM) | **`131K × 6`** | `PIPED_MTP=1` Zero-Compaction | **124.4 tok/s** | **`300.41 tok/s`** (`292.9` live 5-slot, `328K` KV!) | **41.6m** Realism-Bench v2.0 PASS (`207.7 FPS`, `$0.020`) | [Recipe Card](models/qwen4/gpus/rtx-4060-ti-16gb-x2/RECIPE-CARD.md) |
| **`sglang-swarm-vision-hicache-s16`** (SGLang) | FP8 (`87K`+`354K` RAM) | **`80K` (`16` seqs)** | **Native Vision** + Host-Only Mamba + `LPM` | 62.0 tok/s | **`255.5 tok/s`** live swarm | **5× 720p PNGs in `13.10 s`** (`1,033 MiB` free), `89.1%` cache | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`strata-262k-mtp-pipe2`** *(default)* | **Pure FP16 KV** | **`262K` × 1** | Native `Q4_0` MTP + 2-stage pipe | **127.2 / 108.2** *(145.4 pk)* | **127.24 tok/s** (`205.4` code edit) | `262K` admission PASS (`2,500 / 1,532 MiB` free) | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| `tqLLM 2.0.0` (`--split layer --split-at 20`) | FP16 / GGUF | `262K` (`16×16K`) | Flash-Next greedy MTP + `40.5K` vocab | **149.28** *(JSON `temp=0`)* | `211.41 tok/s` (`c=16`) | `0.35 s` 48K cache reuse; `40.8 tok/s` @ `temp=1.0` | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| `llama-262k-tensor-mtp` (`llama.cpp`) | **Pure F16 KV** | **`262K` × 1** | Tensor-split + native MTP3 | 83.5 / 70.4 | 83.52 tok/s (`c=1`) | Cross-engine reference | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |

---

## Featured Leaderboard — Inkling-2-Mini (BF16 KV only)

All rows measured on realistic 4k coding prompts (`1,024` output tokens, `temperature=1.0`, `reasoning_effort=high`, full-context admission proofs `PASS` at `>= 150 MiB` headroom) and 95k long-context coding prompts, with `<= 200 ms` `nvidia-smi` telemetry.

| GPU Rig | Profile | Context | Max Seqs | Spec Decode | 1-stream (4k / 95k) | Peak Steady (Streams) | Peak Batch | Card Power (steady / peak) | Recipe |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `200k-dspark-s16-dynspec` | 200,000 | 16 | Dyn DSpark `7/5/3` + CG trim + Ada 2-stage | **86.4 / 85.5 tok/s** | **334.05 tok/s** (16) | **201.68 tok/s** | 83–86 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-dspark-s8-dynspec` *(default)* | **262,144** | **8** | Dyn DSpark `7/5` + CG trim + Ada 2-stage | **85.4 / 74.6 tok/s** *(83.6 peak)* | **263.48 tok/s** (8) | **171.81 tok/s** | 86–88 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `200k-dspark-s16-b2048` | 200,000 | 16 | DSpark (7) + TMA guard | **86.7 / 89.3 tok/s** | **298.5 tok/s** *(peak 310.6)* (16) | **185.2 tok/s** | 82–92 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-dspark-s4` | 262,144 | 4 | DSpark (7) | 85.8 / 73.1 tok/s | 175.0 tok/s (4) | 128.4 tok/s | 84–94 W / 104 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-nospec-s16` | 262,144 | 16 | None | 56.9 / 41.3 tok/s | 256.8 tok/s (16) | 173.5 tok/s | 81–91 W / 104 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |

> **Have a different GPU rig** or a new model recipe? Copy `models/<model>/gpus/_template/`, run the benchmark, and open a PR — see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Live Metrics TUI — `vllm-scope`

Explore **all ~70 vLLM `/metrics`** live from any local or remote server (**zero Prometheus, zero Grafana**):

```bash
uv run --project tools/vllm-scope vllm-scope http://127.0.0.1:8000
```

Or run from anywhere via `uvx` without cloning:

```bash
uvx --from "git+https://github.com/automagik-si/alexandria.git#subdirectory=tools/vllm-scope" \
  vllm-scope https://your-vllm-server:8000
```

---

## Verify Everything Locally

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify-all.py
```

This single gate runs all unit tests (`tools/alex-roster`, `cognition/decide`, `commons/pii`), validates every JSON feed & invariant, checks LiteLLM + `/open.json` generation, and runs the fail-closed public privacy scanner (`scripts/privacy-check.py`).
