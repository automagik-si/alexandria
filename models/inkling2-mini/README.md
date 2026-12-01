# Inkling-2-Mini — Consumer GPU Recipes

Verified, one-command deployment recipes for [Thinking Machines' Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B MoE, 128 experts, 48 looped layer visits) on consumer NVIDIA GPUs — **pure BF16 KV**, full reasoning & tool calling, and high-concurrency **DSpark** speculative decoding.

## Quick Start

```bash
# From repo root:
./deploy.sh --model inkling2-mini --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv

# Or directly from this folder:
cd models/inkling2-mini
./deploy.sh --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv
```

Preview without launching:
```bash
./deploy.sh --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv --dry-run
```

## Verified Consumer GPU Leaderboard (BF16 KV only)

| GPU Rig | Profile | Context | Max Seqs | Spec Decode | 1-stream (4k / 95k) | Peak Steady (Streams) | Peak Batch | Card Power (steady / peak) | Folder |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `200k-dspark-s16-dynspec` | 200,000 | 16 | Dyn DSpark `7/5/3` + CG trim + Ada 2-stage | **86.4 / 85.5 tok/s** | **334.05 tok/s** (16) | **201.68 tok/s** | 83–86 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-dspark-s8-dynspec` *(default)* | **262,144** | **8** | Dyn DSpark `7/5` + CG trim + Ada 2-stage | **85.4 / 74.6 tok/s** *(83.6 peak)* | **263.48 tok/s** (8) | **171.81 tok/s** | 86–88 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `200k-dspark-s16-b2048` | 200,000 | 16 | DSpark (7) + TMA guard | **86.7 / 89.3 tok/s** | **298.5 tok/s** *(peak 310.6)* (16) | **185.2 tok/s** | 82–92 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-dspark-s4` | 262,144 | 4 | DSpark (7) | 85.8 / 73.1 tok/s | 175.0 tok/s (4) | 128.4 tok/s | 84–94 W / 104 W (of 165 W) | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-nospec-s16` | 262,144 | 16 | None | 56.9 / 41.3 tok/s | 256.8 tok/s (16) | 173.5 tok/s | 81–91 W / 104 W (of 165 W) | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |

> **Community Variants:** See [VARIANTS.md](VARIANTS.md) for drop-in Hugging Face Inkling-2-Mini NVFP4 + DSpark derivatives (uncensored, anti-overthinking Prime, authorized cybersecurity, and GGUF tracks).

## Why These Patches & Plugins Exist

Consumer Ada (SM89) GPUs hit four walls trying to run Inkling-2-Mini NVFP4 out of the box:
1. **Hard capability gates (`SM90+`):** vLLM's `inkling2` quantizer, Triton PDL (`griddepcontrol`), Vision FA3, and `conv_mix` block SM89 even though the underlying NVFP4/MXFP8/BF16 kernels work cleanly on Ada.
2. **VRAM & KV math:** With BF16 KV (no KV quantization), fitting 200k–262k + DSpark CUDA graphs inside 2× 16 GB requires `INKLING_CONV_TAIL=1` plus exact KV byte sizing (`capacity.py`).
3. **Silent prefix-cache miss bug in `conv-tail`:** Tail-only conv-state allocation misses prefix cache hits on 61 of 64 prompt length residues (`87 s` cold prefill instead of `0.2 s`). `plugins/conv-tail-fix` fixes this non-destructively via `vllm.general_plugins`.
4. **Silent client downgrades:** Default agent configs often ship `reasoning_effort: medium` and `maxTokens: 16384`. Use [client-profiles/omp/models.yml](client-profiles/omp/models.yml) for native `high` reasoning and `65536` max output tokens.
