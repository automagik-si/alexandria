# Inkling-2-Mini — Consumer GPU Recipes

Verified, one-command deployment recipes for [Thinking Machines' Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B MoE, 128 experts, 48 looped layer visits) on consumer NVIDIA GPUs — **pure BF16 KV**, full reasoning & tool calling, and high-concurrency **DSpark** speculative decoding.

## Reproducible Setup (From Scratch)

### 1. Prerequisites & Verified Stack
- **GPU:** 2× NVIDIA RTX 4060 Ti 16GB (Ada SM89, no P2P required) — or adapt `KV_BYTES` to your cards using `python3 capacity.py`
- **Verified Engine Stack:** NVIDIA driver `620.70.06` (CUDA `13.2`), `vllm 0.34.1rc1.dev230+g54b5e7fa6` (Inkling-2 vLLM build), `torch 2.14.0+cu132`, `triton 3.8.0`, `flashinfer 0.7.4`, `uv` / Python `3.12`
- Install the Inkling-2-capable `vLLM` virtualenv per the [official `thinkingmachines/Inkling-2-Mini` model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (or your Inkling-2 vLLM nightly wheel).

### 2. Download Weights (`~18.8 GiB`, includes `mtp.safetensors` for DSpark)

```bash
# Recommended drop-in (1.89x-2.72x faster real coding, 350.8 tok/s @ 16s, 315.0 tok/s @ 8s):
hf download nokeepai/Inkling-2-Mini-Prime --local-dir /models/inkling-2-mini-prime

# Or the official base checkpoint:
hf download thinkingmachines/Inkling-2-Mini --local-dir /models/inkling-2-mini-nvfp4
```

### 3. Clone, Patch (Idempotent), and Launch (1 Command)

All **6 minimal SM89 vLLM/Triton patches** (`patches/vllm-sm89/sm89-inkling2.patch`) and **2 non-destructive plugins** (`plugins/conv-tail-fix`, `plugins/sm89-opt`) are included in this repo. `deploy.sh` checks/applies the patches automatically (creating `.py.orig` backups) and injects the plugins via `PYTHONPATH`:

```bash
git clone https://github.com/namastex888/inference-recipes.git && cd inference-recipes

# Preview the exact command without launching:
./deploy.sh --model inkling2-mini \
  --model-dir /models/inkling-2-mini-prime \
  --venv /path/to/vllm/.venv \
  --dry-run

# Launch default 262k-dspark-s8-dynspec profile (full 262k ctx, 8 concurrent streams, BF16 KV):
./deploy.sh --model inkling2-mini \
  --model-dir /models/inkling-2-mini-prime \
  --venv /path/to/vllm/.venv

# Or launch peak 16-stream 200k-dspark-s16-dynspec profile (up to 350.77 tok/s steady):
./deploy.sh --model inkling2-mini \
  --profile 200k-dspark-s16-dynspec \
  --model-dir /models/inkling-2-mini-prime \
  --venv /path/to/vllm/.venv

# Multi-agent long-context boost: add 24 GiB pinned CPU RAM KV offload (~906k hot BF16 KV tokens total):
./deploy.sh --model inkling2-mini \
  --model-dir /models/inkling-2-mini-prime \
  --venv /path/to/vllm/.venv \
  --cpu-kv-offload-gb 24
```

### Multi-Agent CPU RAM KV Offloading (`38.8×` Reload Speedup, Pure BF16 KV)

When running **3+ simultaneous long-context (`~100k` token) coding agents** on `2× 16 GB` GPUs, their combined contexts exceed the `262k` GPU VRAM KV budget and evict each other's prefix caches (causing `~54 s` cold prefills per turn).

Passing `--cpu-kv-offload-gb 24` activates vLLM's native **`SimpleCPUOffloadConnector`** (`VLLM_USE_SIMPLE_KV_OFFLOAD=1`, `cuMemcpyBatchAsync`, zero `/dev/shm` usage) paired with our external-KV-aware `plugins/conv-tail-fix`, adding **`~644k` extra hot BF16 KV tokens in CPU RAM** (`~906k` total hot KV tokens across GPU + CPU, **0 MB extra VRAM**, **zero KV quantization**):

- **Verified 3× 96k-token ping-pong proof (`287k > 262k` GPU VRAM):**
  - Cold prefill: `54.16 s` / `53.84 s` / `53.92 s` (`0%` cache hit)
  - Reload evicted sessions from CPU RAM (`source="host"`, `1,598` blocks): **`1.48 s` / `1.39 s` / `1.39 s`** (**`99.95%` cache hit**, **`36.6× – 38.8×` faster**)

Manage the 6 SM89 patches independently anytime:
```bash
python3 models/inkling2-mini/patches/vllm-sm89/apply_patches.py --venv /path/to/vllm/.venv --check
python3 models/inkling2-mini/patches/vllm-sm89/apply_patches.py --venv /path/to/vllm/.venv --revert
```

## Verified Consumer GPU Leaderboard (BF16 KV only)

| GPU Rig | Checkpoint & Profile | Context | Max Seqs | Spec Decode | 1-stream (4k / 95k) | Peak Steady (Streams) | Peak Batch | Card Power (steady / peak) | Folder |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | **`Prime`** · `200k-dspark-s16-dynspec` | 200,000 | 16 | Dyn DSpark `7/5/3` + CG trim + Ada 2-stage | **108.4 / 63.1 tok/s** | **350.77 tok/s** (16) | 183.79 tok/s | 84–87 W / 93 W (of 165 W) | [VARIANTS.md](VARIANTS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | **`Prime`** · `262k-dspark-s8-dynspec` *(recommended)* | **262,144** | **8** | Dyn DSpark `7/5` + CG trim + Ada 2-stage | **121.8 / 62.6 tok/s** | **315.01 tok/s** *(327.1 pk)* (8) | 158.51 tok/s | 83–88 W / 93 W (of 165 W) | [VARIANTS.md](VARIANTS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `Base` · `200k-dspark-s16-dynspec` | 200,000 | 16 | Dyn DSpark `7/5/3` + CG trim + Ada 2-stage | **86.4 / 85.5 tok/s** | **334.05 tok/s** (16) | **201.68 tok/s** | 83–86 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `Base` · `262k-dspark-s8-dynspec` *(default)* | **262,144** | **8** | Dyn DSpark `7/5` + CG trim + Ada 2-stage | **85.4 / 74.6 tok/s** *(83.6 pk)* | **263.48 tok/s** (8) | **171.81 tok/s** | 86–88 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `OpenUncensored` · `262k-dspark-s8-dynspec` | **262,144** | **8** | Dyn DSpark `7/5` + CG trim + Ada 2-stage | 83.0 / 69.3 tok/s | **263.88 tok/s** (8) · **`40/40`** coding | **175.34 tok/s** | 85–88 W / 95 W (of 165 W) | [VARIANTS.md](VARIANTS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `Base` · `262k-nospec-s16` | 262,144 | 16 | None | 56.9 / 41.3 tok/s | 256.8 tok/s (16) | 173.5 tok/s | 81–91 W / 104 W (of 165 W) | [rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |

> **Community Variants:** See [VARIANTS.md](VARIANTS.md) for drop-in Hugging Face Inkling-2-Mini NVFP4 + DSpark derivatives (anti-overthinking Prime, `40/40` OpenUncensored, Cyber-LoRA vLLM remap fix, `dealignai` U8 warning, and GGUF tracks).

## Why These Patches & Plugins Exist

Consumer Ada (SM89) GPUs hit four walls trying to run Inkling-2-Mini NVFP4 out of the box:
1. **Hard capability gates (`SM90+`):** vLLM's `inkling2` quantizer, Triton PDL (`griddepcontrol`), Vision FA3, and `conv_mix` block SM89 even though the underlying NVFP4/MXFP8/BF16 kernels work cleanly on Ada.
2. **VRAM & KV math:** With BF16 KV (no KV quantization), fitting 200k–262k + DSpark CUDA graphs inside 2× 16 GB requires `INKLING_CONV_TAIL=1` plus exact KV byte sizing (`capacity.py`).
3. **Silent prefix-cache miss bug in `conv-tail`:** Tail-only conv-state allocation misses prefix cache hits on 61 of 64 prompt length residues (`87 s` cold prefill instead of `0.2 s`). `plugins/conv-tail-fix` fixes this non-destructively via `vllm.general_plugins`.
4. **Silent client downgrades:** Default agent configs often ship `reasoning_effort: medium` and `maxTokens: 16384`. Use [client-profiles/omp/models.yml](client-profiles/omp/models.yml) for native `high` reasoning and `65536` max output tokens.
