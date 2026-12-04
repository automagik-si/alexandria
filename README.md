# Inference Recipes

**One-command, community-tested LLM inference recipes for consumer GPUs.**

Squeeze every last `tok/s`, megabyte of VRAM, and watt out of consumer RTX 30/40/50-series rigs — **zero KV quantization (pure BF16 KV)** for primary profiles, real coding benchmarks, and reproducible receipts.

## Quick Start (1 command)

```bash
git clone https://github.com/namastex888/inference-recipes.git && cd inference-recipes
./deploy.sh --model inkling2-mini --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv
```

Preview the exact command without launching:
```bash
./deploy.sh --model inkling2-mini --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv --dry-run
```

---

## Model Families

| Model Family | Status | Verified Consumer GPU Rigs | Best Verified Throughput | Folder |
|---|---|---|---|---|
| **Inkling-2-Mini** *(26.4B MoE, NVFP4, DSpark + [HF Variants](models/inkling2-mini/VARIANTS.md))* | **Live & Verified** | 2× RTX 4060 Ti 16GB (SM89, no P2P) | **350.77 tok/s** steady (`Prime`, 16s @ 200k) · **334.05 tok/s** (`Base`) · **315.0 tok/s** (`Prime`, 8s @ 262k) | [models/inkling2-mini](models/inkling2-mini/README.md) |
| **Qwen4-35B-A3B** *(35B MoE, 3.8B active, GDN/QSA + 20B PLE, Strata & SGLang NVFP4)* | **Live & Verified** | 2× RTX 4060 Ti 16GB (SM89, no P2P) | **588.63 tok/s** steady (SGLang NVFP4, 32s @ 131k) · **359.12 tok/s** (Strata, 8s) · **127.2 tok/s** med / **145.4 peak** (Strata, 1s @ 262k) | [models/qwen4](models/qwen4/README.md) |

---

## Featured Leaderboard — Qwen4-35B-A3B (Pure BF16 / FP16 KV only)

All rows measured on realistic 4k & 95k coding prompts (`1,024` output tokens, `temperature=1.0`, `reasoning_effort=high`, Q4+ weights only, zero KV cache quantization) with `<= 200 ms` `nvidia-smi` telemetry and verified full-context admission proofs (`>= 150 MiB` VRAM headroom).

| GPU Rig | Profile & Engine | Context | Max Seqs | Spec Decode | 1-stream (4k / 95k) | Peak Steady (Streams) | Peak Batch | Card Power (steady mean) | Recipe |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | **`strata-262k-mtp-pipe2`** *(default)* | **262,144** | 1 | Native `Q4_0` MTP + 2-stage pipe | **127.2 / 108.2 tok/s** *(145.4 pk)* | **127.24 tok/s** (1) | 103.3 tok/s | 81–84 / 103–114 W | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | **`strata-batch8-32k`** | 32,768 × 8 | **8** | 2-group pipelined batch | **117.5 tok/s** | **359.12 tok/s** (8) | **225.8 tok/s** | 115 / 136 W | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | **`sglang-131k-nvfp4-s32`** | 131,072 | **32** | None (TP2 NVFP4 + BF16 Mamba) | 63.3 / 61.0 tok/s | **588.63 tok/s** *(588.8 pk)* (32) | **316.4 tok/s** | 89 / 91 W | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `llama-262k-tensor-mtp` | **262,144** | 1 | Native `draft-mtp` (3) | 83.5 / 70.4 tok/s | 83.52 tok/s (1) | 66.6 tok/s | 89 / 90 W | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |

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

> **Have a different GPU rig** (2× RTX 3090, 1× RTX 4090, 2× RTX 4070 Ti Super, 2× RTX 5060 Ti, 1× RTX 5090, 2× RTX 5070 Ti) or a **Qwen4** recipe? Copy `models/<model>/gpus/_template/`, run the benchmark, and open a PR — see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Live Metrics TUI — `vllm-scope`

Explore **all ~70 vLLM `/metrics`** live from any local or remote server (**zero Prometheus, zero Grafana**) — real-time sparklines, P50/P95/P99 latency tables, speculative-decoding per-position decay bars, KV & prefix cache analytics, automatic plain-English diagnostics, and a searchable Metrics Explorer:

```bash
uv run --project tools/vllm-scope vllm-scope http://127.0.0.1:8000
```

Or run from anywhere via `uvx` without cloning:
```bash
uvx --from "git+https://github.com/namastex888/inference-recipes.git#subdirectory=tools/vllm-scope" \
  vllm-scope https://your-vllm-server:8000
```

See [tools/vllm-scope/README.md](tools/vllm-scope/README.md) for keybindings and options.

---

## Repository Layout

```text
inference-recipes/
├── deploy.sh                         # Top-level 1-command launcher (--model <name> ...)
├── CONTRIBUTING.md                   # Rules & checklist for adding GPU rigs or model families
├── tools/
│   └── vllm-scope/                   # Interactive Textual TUI for live local/remote vLLM /metrics
└── models/
    ├── inkling2-mini/                # Inkling-2-Mini NVFP4 + SM89 patches, overlays, capacity & bench
    │   ├── deploy.sh
    │   ├── capacity.py
    │   ├── bench.py
    │   ├── patches/vllm-sm89/
    │   ├── plugins/{conv-tail-fix,sm89-opt}/
    │   ├── client-profiles/omp/
    │   └── gpus/<gpu-slug>/
    └── qwen4/                        # Qwen4-35B-A3B Strata q4_lite, SGLang NVFP4 SM89 & llama.cpp recipes
        ├── deploy.sh
        ├── bench.py
        ├── patches/sglang-sm89/
        ├── client-profiles/omp/
        └── gpus/<gpu-slug>/
```

## License

Apache-2.0. Model weights and engine licenses remain governed by their respective upstream repositories.
