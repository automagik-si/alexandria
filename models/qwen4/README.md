# Qwen4-35B-A3B — Consumer GPU Recipes

Verified, one-command serving recipes for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3.8B active, 40 hybrid Gated DeltaNet + Qwen Sparse Attention layers, 20B PLE n-gram table in host RAM, native 1M context) on consumer NVIDIA GPUs — **zero overquantization (Q4+ weights only)** and **zero KV cache quantization (100% pure BF16 / FP16 KV)** across every primary profile.

## Which Engine Should I Pick?

On `2× RTX 4060 Ti 16GB` (Ada SM89, no P2P, 576 GB/s aggregate bandwidth), **two complementary champions** emerge depending on concurrency:

| Use Case | Recommended Profile | Engine & Weights | Context (Pure KV) | Verified Speed |
|---|---|---|---|---|
| **Coding Agents / Single-Stream (`c=1`, full 262K)** | **`strata-262k-mtp-pipe2`** *(default)* | Strata `qwen4-opt` (`q4_lite`) · `UD-IQ4_XS` + `Q4_0` MTP | **262,144** (**FP16 KV**) | **`127.24 tok/s`** med (**`145.43` peak**) 4k · **`108.15 tok/s`** 95k · **`262k` admission PASS** (`2,500 / 1,532 MiB` free) |
| **Small Team / Multi-Agent (`c=2..8`)** | **`strata-batch8-32k`** / `strata-batch4-64k` | Strata `qwen4-opt` (`q4_lite`) · `UD-IQ4_XS` | `32k × 8` / `64k × 4` (**FP16 KV**) | **`359.12 tok/s`** (`c=8`, `35.8/stream`) · **`235.01 tok/s`** (`c=4`, `51.4/stream`) |
| **Maximum Aggregate Throughput (`c=16..32`)** | **`sglang-131k-nvfp4-s32`** | SGLang PR #55182 + SM89 patches · `RadixArk/Qwen4-35B-A3B-NVFP4` | 131,072 (**BF16 KV**) | **`588.63 tok/s`** med (**`588.80` peak**) @ `c=32` · **`437.91`** @ `c=16` |
| **SGLang 131K Admission-Verified (`c=1..16`)** | **`sglang-131k-nvfp4-s16`** | SGLang PR #55182 + SM89 patches · `RadixArk/Qwen4-35B-A3B-NVFP4` | **131,072** (**BF16 KV**) | **`131k` admission PASS** (`391 / 392 MiB` free) · `437.9 tok/s` @ `c=16` |

---

## Quick Start 1 — Strata `qwen4-opt` (`262K` Pure FP16 KV, Default Champion)

### 1. Build Strata for Qwen4-35B-A3B (`q4_lite` Geometry)

> **Important:** Upstream/fork Strata defaults to Flash-Next geometry (`48L / 512E / H=2560`). For Qwen4-35B-A3B (`40L / 256E / H=2048`), you **must** configure with **`-DSTRATA_GEOMETRY=q4_lite`**.

```bash
git clone -b qwen4-opt https://github.com/alesha-pro/Strata.git strata-qwen4
cd strata-qwen4
cmake -B build-q4lite -S engine -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-q4lite --target strata -j
```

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

# 4) Generate neutral 40x256 expert profile (all 10,240/10,240 experts stay resident in VRAM)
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
# Preview exact command without starting:
./deploy.sh --model qwen4 \
  --strata-dir /path/to/strata-qwen4 \
  --strata-data-dir /data/qwen4-strata \
  --ple-gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --dry-run

# Launch 262K pure FP16 KV champion (default):
./deploy.sh --model qwen4 \
  --strata-dir /path/to/strata-qwen4 \
  --strata-data-dir /data/qwen4-strata \
  --ple-gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf

# Or launch 8-stream concurrent profile (359.1 tok/s @ c=8):
./deploy.sh --model qwen4 --profile strata-batch8-32k \
  --strata-dir /path/to/strata-qwen4 \
  --strata-data-dir /data/qwen4-strata \
  --ple-gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

---

## Quick Start 2 — SGLang NVFP4 TP2 (`588.63 tok/s` Peak Aggregate, Pure BF16 KV)

```bash
# 1) Download RadixArk NVFP4 weights (~44 GiB, includes 19.1 GiB FP8 PLE table kept in host RAM)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir /data/Qwen4-35B-A3B-NVFP4

# 2) Launch peak 32-stream profile (automatically applies 3 minimal SM89 patches with .orig backups):
./deploy.sh --model qwen4 --profile sglang-131k-nvfp4-s32 \
  --model-dir /data/Qwen4-35B-A3B-NVFP4 \
  --venv /path/to/sglang/.venv \
  --sglang-src /path/to/sglang-qwen4-src
```

Manage the 3 minimal SM89 SGLang patches independently anytime:
```bash
python3 models/qwen4/patches/sglang-sm89/apply_patches.py --sglang-src /path/to/sglang-qwen4-src --check
python3 models/qwen4/patches/sglang-sm89/apply_patches.py --sglang-src /path/to/sglang-qwen4-src --revert
```

---

## Verified Consumer GPU Leaderboard (Pure BF16 / FP16 KV only)

| GPU Rig | Profile & Engine | Context | Max Seqs | Spec Decode | 1-stream (4k / 95k) | Peak Steady (Streams) | Peak Batch | Card Power (mean) | Folder |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | **`strata-262k-mtp-pipe2`** *(default)* | **262,144** | 1 | Native `Q4_0` MTP + 2-stage pipe | **127.2 / 108.2 tok/s** *(145.4 pk)* | **127.24 tok/s** (1) | 103.3 tok/s | 81–84 / 103–114 W | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | **`strata-batch8-32k`** | 32,768 × 8 | **8** | 2-group pipelined batch | **117.5 tok/s** | **359.12 tok/s** (8) | **225.8 tok/s** | 115 / 136 W | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | **`sglang-131k-nvfp4-s32`** | 131,072 | **32** | None (TP2 NVFP4 + BF16 Mamba) | 63.3 / 61.0 tok/s | **588.63 tok/s** *(588.8 pk)* (32) | **316.4 tok/s** | 89 / 91 W | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `llama-262k-tensor-mtp` | **262,144** | 1 | Native `draft-mtp` (3) | 83.5 / 70.4 tok/s | 83.52 tok/s (1) | 66.6 tok/s | 89 / 90 W | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |

## Client Configuration (`omp`)

Use [client-profiles/omp/models.yml](client-profiles/omp/models.yml) — it explicitly sets `reasoningContentField: reasoning_content`, `defaultLevel: high`, `maxTokens: 65536`, and `contextWindow: 262144` so thinking traces and multi-turn tool calls work without silent truncation.
