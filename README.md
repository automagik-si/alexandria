# Inkling-2-Mini on Consumer GPUs

Community-maintained, **one-command deployment** and verified serving recipes for [Thinking Machines' Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B MoE, 128 experts, 48 looped layer visits) on consumer NVIDIA GPUs — **zero KV quantization (pure BF16 KV)**, full reasoning & tool calling, and high-concurrency speculative decoding (**DSpark**).

## Quick Start (1 command)

```bash
git clone https://github.com/namastex888/inkling-consumer-inference.git && cd inkling-consumer-inference
./deploy.sh --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv
```

`deploy.sh` automatically:
1. Detects your GPUs (`nvidia-smi` count, model, SM compute capability, VRAM),
2. Selects the matching profile under `gpus/<rig>/` (or override with `--gpu <slug> --profile <name>`),
3. Applies the minimal SM89 patches idempotently into your vLLM venv (with `.orig` backups),
4. Loads the non-destructive `vllm.general_plugins` overlays (including the `conv-tail` prefix-cache boundary fix: 150k cached prompts hit in `0.2 s` instead of `87 s`),
5. Starts `vllm serve` on `http://127.0.0.1:8000` with BF16 KV and prints a ready-to-paste client config.

Preview the exact command without launching:
```bash
./deploy.sh --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv --dry-run
```

---

## Verified Consumer GPU Leaderboard (BF16 KV only)

All rows below are measured on realistic 4k coding prompts (`1,024` output tokens, `temperature=1.0`, `reasoning_effort=high`, 3 repeats for baseline/200k/262k profiles and 2 repeats for `200k-dspark-s16-b2048` — all four profiles passed full-context admission proofs) and 95k long-context coding prompts, with `<= 200 ms` `nvidia-smi` power telemetry.

| GPU Rig | Profile | Context | Max Seqs | Spec Decode | 1-stream (4k / 95k) | Peak Steady (Streams) | Peak Batch | Card Power (steady / peak) | Folder |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `200k-dspark-s16-b2048` | 200,000 | 16 | DSpark (7) + TMA guard | **86.7 / 89.3 tok/s** | **298.5 tok/s** *(peak 310.6)* (16) | **185.2 tok/s** | 82–92 W / 103 W (of 165 W) | [gpus/rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `200k-dspark-s16` | 200,000 | 16 | DSpark (7) | **85.8 / 71.0 tok/s** | **285.0 tok/s** (16) | **183.5 tok/s** | 82–94 W / 105 W (of 165 W) | [gpus/rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-dspark-s4` | 262,144 | 4 | DSpark (7) | **85.8 / 73.1 tok/s** | **175.0 tok/s** (4) | 128.4 tok/s | 84–94 W / 104 W (of 165 W) | [gpus/rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-nospec-s16` | 262,144 | 16 | None | 56.9 / 41.3 tok/s | **256.8 tok/s** (16) | 173.5 tok/s | 81–91 W / 104 W (of 165 W) | [gpus/rtx-4060-ti-16gb-x2](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |

> **Have a different GPU rig** (2× RTX 3090, 1× RTX 4090, 2× RTX 4070 Ti Super, 2× RTX 5060 Ti, 1× RTX 5090, 2× RTX 5070 Ti)? Copy `gpus/_template/`, run the benchmark, and open a PR — see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Why This Repo Exists

Consumer Ada (SM89) GPUs hit four walls trying to run Inkling-2-Mini NVFP4 out of the box:
1. **Hard capability gates (`SM90+`):** vLLM's `inkling2` quantizer, Triton PDL (`griddepcontrol`), Vision FA3, and `conv_mix` block SM89 even though the underlying NVFP4/MXFP8/BF16 kernels work cleanly on Ada.
2. **VRAM & KV math:** With BF16 KV (no KV quantization), fitting 200k–262k + DSpark CUDA graphs inside 2× 16 GB requires `INKLING_CONV_TAIL=1` plus exact KV byte sizing (`capacity.py`).
3. **Silent prefix-cache miss bug in `conv-tail`:** Tail-only conv-state allocation misses prefix cache hits on 61 of 64 prompt length residues (`87 s` cold prefill instead of `0.2 s`). Our non-destructive `plugins/conv-tail-fix` plugin fixes this without touching vLLM site-packages.
4. **Silent client downgrades:** Default agent configs often ship `reasoning_effort: medium` (0.7 instead of Inkling-2-Mini's native `0.9` high) and `maxTokens: 16384` (truncating long reasoning/file-writing turns). See [client-profiles/omp/models.yml](client-profiles/omp/models.yml) for the clean full-capability profile.

## Repository Layout

- `deploy.sh` — 1-command GPU auto-detect, patch verification, plugin wiring, and launch.
- `capacity.py` — exact KV-page & CUDA-graph VRAM calculator for Inkling-2-Mini + DSpark.
- `patches/vllm-sm89/` — minimal unified patches + idempotent `apply_patches.py` (with `.orig` backup & `--revert`).
- `plugins/conv-tail-fix/` — `vllm.general_plugins` prefix-cache boundary fix for `INKLING_CONV_TAIL=1`.
- `plugins/sm89-opt/` — optional SM89 kernel overlays (`ll_gemm_sm120` + Hopper TMA guard for `BATCH >= 2048`).
- `client-profiles/omp/` — `omp` client profile configured for native `high` reasoning & `65536` max tokens.
- `gpus/<rig>/` — one self-contained folder per consumer GPU configuration (`profile-*.env` + `BENCHMARKS.md`).

## License

Apache-2.0. Model weights and engine licenses remain governed by their respective upstream repositories.
