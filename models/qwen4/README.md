# Qwen4-35B-A3B — Multi-GPU & Consumer GPU Recipes

> **NEW — 7-GPU Multi-Engine Ranking & Rent-vs-Buy Economics:** See **[`MULTI-GPU-RANKING.md`](MULTI-GPU-RANKING.md)** (`RTX PRO 6000 Max-Q 96GB`, `RTX PRO 5000 48GB`, `RTX 5090 32GB`, `2× RTX 5070 Ti 16GB`, `RTX 4090 48GB`, `2× RTX 4060 Ti 16GB`, `CMP 170HX 64GB`) and machine-readable **[`gpu-economics.json`](../../gpu-economics.json)** (Schema v1.1).

Verified, one-command serving recipes for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3.8B active, 40 hybrid Gated DeltaNet + Qwen Sparse Attention layers, 20B PLE n-gram table in host RAM, native 1M context, native multimodal Vision) on consumer and workstation NVIDIA GPUs — **zero overquantization (Q4+ weights only)**, real multi-agent coding benchmarks, and reproducible receipts across **Strata**, **SGLang**, **`tqLLM 2.0.0`**, and **`llama.cpp`**.

## Which Profile Should I Pick?

On `2× RTX 4060 Ti 16GB` (Ada SM89, no P2P, 576 GB/s aggregate bandwidth), pick the profile that matches your workload:

| Use Case | Recommended Profile | Engine & Weights | Context / KV | Verified Speed |
|---|---|---|---|---|
| **Daily Single-Stream Coding (`c=1`, full 262K, pure KV)** | **`strata-262k-mtp-pipe2`** *(default)* | Official Strata `v0.2.28` (`q4_lite`) · `UD-IQ4_XS` + `Q4_0` MTP | **262,144** (**Pure FP16 KV**) | **`127.24 tok/s`** med (**`145.43` pk**, `205.4` edit) · **`108.2`** @ 95k · **`262k` admission PASS** |
| **Adaptive Multi-Agent Swarm (Text-Only, `c=1..6`, Realism-Bench Winner)** | **`strata-swarm-6x131k-pipedmtp`** ([Recipe Card](gpus/rtx-4060-ti-16gb-x2/RECIPE-CARD.md)) | Official Strata `v0.2.28` + `evict-fix` + `PIPED_MTP=1` · `UD-IQ4_XS` | **`6 × 131K` (`786K` `Q4_0` KV + `12 GiB` RAM)** | **`124.4 tok/s`** (`c=1` EN code) ↔ **`292.9–300.4 tok/s` live 5–6 slot** (`328K` live KV) · **41.6m** Realism-Bench v2.0 PASS (`$0.020`) |
| **Multimodal Agentic Swarm (Native Qwen4 Vision)** | **`sglang-swarm-vision-hicache-s16`** | SGLang PR #55182 + SM89 patches · `NVFP4` + Host-Only Mamba + 8 GB HiCache + `LPM` | **80K** (`87K` VRAM FP8 + `354K` RAM = `440K` KV) | **`62.0`** (`c=1`) ↔ **`255.5 tok/s` live swarm** · **5× 720p PNGs in `13.10 s`** (`1,033 MiB` free, `0` OOM) · `89.1%` cache |
| **Adaptive `c=1..32` Strata (Stock Build Flag)** | **`strata-w16-batch32`** | Strata (`-DSTRATA_WINDOW_MAX_T=16`) · `UD-IQ4_XS` | `32 × 16K` (`524K` `Q4_0` KV) | **`144.4`** (`c=1` MTP) ↔ **`560.1 tok/s` PEAK** (`419.1` E2E @ `c=32`, `+56%` vs `w8`) |
| **Peak Strata `c=32..48` (27-Line Patch)** | **`strata-w24-batch48`** | Strata + [`strata-w24-ntiles3.patch`](patches/strata-w24/README.md) | `48 × 8K` (`393K` `Q4_0` KV, 100% experts) | **`585.56 tok/s` PEAK** (`407.5` E2E @ `c=48`, **`+63.1%`** vs vanilla `w8`) |
| **Pure BF16 KV Peak Aggregate (`c=16..32`)** | **`sglang-131k-nvfp4-s32`** | SGLang PR #55182 + SM89 patches · `NVFP4` | 131,072 (**Pure BF16 KV**) | **`588.63 tok/s`** steady (`588.8` pk) @ `c=32` · **`437.9`** @ `c=16` |
| **All-Time Max-TPS Record (`c=32..64`, Text-Only)** | **`sglang-maxtps-s64`** | SGLang PR #55182 + SM89 patches · `NVFP4` | 131,072 (FP8 KV `164K`, `--disable-multimodal`) | **`924.59 tok/s` PEAK** (**`837.9` E2E** @ `c=64`) · `745.8` @ `c=48` · `636.0` @ `c=32` |
| **Small Team Pure FP16 KV (`c=2..8`)** | `strata-batch8-32k` / `strata-batch8-64k-int8kv` | Strata `qwen4-opt` · `UD-IQ4_XS` | `8×32K` FP16 / `8×64K` INT8 + piped MTP | **`359.1`** (`c=8` FP16) · **`251.6`** (`c=4`) / **`427.1` pk** (`c=8` INT8 piped MTP) |

---

## Quick Start 1 — Official Strata `v0.2.28` (`q4_lite`) (Fastest Single-Stream & Text-Only Agentic Swarms)

### 1. Build Strata for Qwen4-35B-A3B (`q4_lite` Geometry)

> **Important:** Official [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.28+` natively includes `q4_lite` (`40L / 256E / H=2048`) and beats earlier forks by `+2.5–9.7%`. Configure with **`-DSTRATA_GEOMETRY=q4_lite`**. For long-running `STRATA_PIPED_MTP` swarms, use our [`official-fix/evict-deferred-batch-graphs`](https://github.com/namastex888/Strata/tree/official-fix/evict-deferred-batch-graphs) branch (fixes a deferred-commit CUDA graph leak in `Verifier::evict_batch_graph()`).

```bash
# Official v0.2.28 + deferred-commit CUDA graph eviction fix (recommended for 6x131K piped MTP):
git clone -b official-fix/evict-deferred-batch-graphs https://github.com/namastex888/Strata.git strata-qwen4
# (Or stock upstream: git clone https://github.com/Niko1221/Strata.git strata-qwen4)
cd strata-qwen4

# Standard q4_lite build (for default 262K, strata-swarm-6x131k-pipedmtp, strata-batch8-*):
cmake -B build-q4lite -S engine -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-q4lite --target strata -j

# Optional wide-window build for strata-w16-batch32 (560.1 tok/s peak @ c=32):
cmake -B build-w16 -S engine -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=16 \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-w16 --target strata -j
```

*(For **`strata-w24-batch48` (`585.56 tok/s` peak)**, apply the 27-line patch in [patches/strata-w24/README.md](patches/strata-w24/README.md) first.)*

### 2. Download & Pack `UD-IQ4_XS` + Native `Q4_0` MTP

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ4_XS/*" \
  --include "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" \
  --local-dir /data/qwen4-gguf

mkdir -p /data/qwen4-strata

# 1) Split 40-layer trunk (byte-exact slice, zero re-quantization)
python3 strata-qwen4/terminal/tools/qwen4_split_gguf.py \
  --gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out  /data/qwen4-strata/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf

# 2) Build lightweight native pack (~696 MB; experts are read directly from trunk40.gguf)
python3 strata-qwen4/terminal/tools/iq_pack.py \
  --gguf /data/qwen4-strata/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf \
  --out  /data/qwen4-strata/pack-trunk40 \
  --compat-bf16

# 3) Build native Q4_0 MTP runtime pack + 40.5K EN/code draft vocab (~497 MB)
python3 strata-qwen4/terminal/tools/qwen4_mtp_rt.py \
  --gguf /data/qwen4-gguf/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --out  /data/qwen4-strata/mtp-rt-q4_0 \
  --experts q4_0
cp strata-qwen4/terminal/data/draft_vocab_en.bin /data/qwen4-strata/mtp-rt-q4_0/draft_vocab.bin

# 4) Generate neutral 40x256 expert profile (keeps 10,240/10,240 experts resident in VRAM)
python3 -c '
import sys
sys.path += ["strata-qwen4/terminal", "strata-qwen4/terminal/tools"]
from gguf_reader import GGUFFile
from strata_control.setup_config import neutral_profile_if_other_shape
neutral_profile_if_other_shape(
    "strata-qwen4/terminal/data/expert-profile.bin",
    "/data/qwen4-strata/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf",
    "/data/qwen4-strata/pack-trunk40",
    GGUFFile,
)
'
```

### 3. Launch (1 Command)

```bash
# 262K pure FP16 KV single-stream champion (default):
./deploy.sh --model qwen4 \
  --strata-dir /path/to/strata-qwen4 \
  --strata-data-dir /data/qwen4-strata \
  --ple-gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf

# Adaptive 6x131K multi-agent coding swarm (122 c=1 / 293 tok/s c=5, 41.6m v2.0 PASS):
./deploy.sh --model qwen4 --profile strata-swarm-6x131k-pipedmtp \
  --strata-dir /path/to/strata-qwen4 \
  --strata-data-dir /data/qwen4-strata \
  --ple-gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf

# Adaptive 32-stream build-w16 (144 c=1 <-> 560.1 tok/s peak @ c=32):
./deploy.sh --model qwen4 --profile strata-w16-batch32 \
  --strata-dir /path/to/strata-qwen4 \
  --strata-data-dir /data/qwen4-strata \
  --ple-gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

---

## Quick Start 2 — SGLang NVFP4 TP2 (Multimodal Vision + HiCache Swarm & `924.59 tok/s` Max-TPS)

```bash
# 1) Download RadixArk NVFP4 weights (~44 GiB, includes 19.1 GiB FP8 PLE table kept in host RAM)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir /data/Qwen4-35B-A3B-NVFP4

# 2A) Multimodal Vision + Host-Only Mamba + 8 GB DDR5 HiCache + LPM swarm (5-PNG Vision PASS):
./deploy.sh --model qwen4 --profile sglang-swarm-vision-hicache-s16 \
  --model-dir /data/Qwen4-35B-A3B-NVFP4 \
  --venv /path/to/sglang/.venv \
  --sglang-src /path/to/sglang-qwen4-src

# 2B) All-time max-throughput 64-stream profile (924.59 tok/s peak / 837.9 E2E, text-only):
./deploy.sh --model qwen4 --profile sglang-maxtps-s64 \
  --model-dir /data/Qwen4-35B-A3B-NVFP4 \
  --venv /path/to/sglang/.venv \
  --sglang-src /path/to/sglang-qwen4-src

# 2C) Pure BF16 KV 32-stream peak (588.63 tok/s steady):
./deploy.sh --model qwen4 --profile sglang-131k-nvfp4-s32 \
  --model-dir /data/Qwen4-35B-A3B-NVFP4 \
  --venv /path/to/sglang/.venv \
  --sglang-src /path/to/sglang-qwen4-src
```

> **SM89 Tip:** `deploy.sh` automatically applies the 3 minimal SM89 patches (with `.orig` backups) and intentionally **omits** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (which wastes `+0.43 GB/GPU` during weight load on Ada SM89). Manage patches anytime:
> ```bash
> python3 models/qwen4/patches/sglang-sm89/apply_patches.py --sglang-src /path/to/sglang-qwen4-src --check
> python3 models/qwen4/patches/sglang-sm89/apply_patches.py --sglang-src /path/to/sglang-qwen4-src --revert
> ```

---

## Client Configuration — Zero-Compaction Agentic Swarm (`omp`)

Pair any local Qwen4 server with our verified `omp` client configs:
- **[client-profiles/omp/models.yml](client-profiles/omp/models.yml):** Sets `thinkingFormat: openai`, `reasoningContentField: reasoning_content`, `reasoningEffortMap` (`minimal/low→low`, `medium/high→high`, `xhigh→xhigh`), `input: [text, image]` (for SGLang Vision profiles; drop `image` for text-only Strata), `contextWindow: 131072` (raise to `262144` for `strata-262k-mtp-pipe2`), and **`maxTokens: 49152`** (eliminating mid-tool-call `stop=length` truncations at `--effort high`).
- **[client-profiles/omp/config.yml](client-profiles/omp/config.yml):** Zero-Compaction Orchestrator + parallel worker profile (`defaultThinkingLevel: high`, `task.eager: always`, `task.autoParallel: on`, `task.softRequestBudget: 12`, `read.defaultLimit: 200`, `read.summarize.enabled: true`, `compaction.supersedeReads: true`, `compaction.dropUseless: true`, `provider.appendOnlyContext: on`, and `compaction.thresholdPercent: 85` + `midTurnEnabled: true` as an emergency guard against multi-PNG vision loops exceeding 131K).

See [gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) for the complete 4-engine benchmark matrix (including `tqLLM 2.0.0`, `llama.cpp`, PCIe Gen3 x4 → Gen4 x8 ceiling analysis, and Realism-Bench v2.0 swarm receipts).
