# Pre-Baked GPU Worker Images & Canary Gate (Jerry / Arca Token Farm)

This folder holds the reproducible OCI worker build specs, unified fail-fast entrypoint, and zero-dependency 3-prompt canary gate consumed by **Jerry** (Akasha GPU & Open-Tokens pool manager) and **Arca** (`sgl-router` + LiteLLM).

## Why Pre-Baked Images Matter
Building Strata CUDA fatbins or installing SGLang + patches on a fresh ephemeral cloud GPU takes `8–12 min`, destroying demand-driven autoscaling ROI. Pre-baking `SM80;SM89;SM120` binaries + patches + `hf_transfer` cuts time-to-ready to **`< 120 seconds`**.

## Images
| Image Tag | Architectures | Engine & Patches | Target Tiers (`jerry-pools.json`) |
|---|---|---|---|
| `ghcr.io/automagik-si/arca-llm-worker:strata-v0.2.28-fatbin` | `sm_80`, `sm_89`, `sm_120` | Strata `v0.2.28` (`q4_lite`, `evict-fix`, `STRATA_PIPED_MTP` auto-set by GPU count) | `qwen4-fast`, `qwen4-swarm` |
| `ghcr.io/automagik-si/arca-llm-worker:sglang-pr55182-sm80-sm89-sm120` | `sm_80`, `sm_89`, `sm_120` | SGLang `1.0` + PR `#55182` + [`apply_patches.py`](../../models/qwen4/patches/sglang-sm89/apply_patches.py) (incl. SM80 bit-exact FP8 PLE patch!) | `qwen4-eco`, `qwen4-swarm` |

## Build Commands (Run from Repo Root)
```bash
# 1. Strata multi-arch fatbin worker (RTX 5090, PRO 5000, RTX 4090 48GB, 2x RTX 5070 Ti, CMP 170HX)
docker build -f tools/worker-images/Dockerfile.strata \
  -t ghcr.io/automagik-si/arca-llm-worker:strata-v0.2.28-fatbin .

# 2. SGLang SM80/SM89/SM120 patched worker (CMP 170HX 64GB, RTX PRO 6000 96GB, RTX PRO 5000 48GB)
docker build -f tools/worker-images/Dockerfile.sglang \
  -t ghcr.io/automagik-si/arca-llm-worker:sglang-pr55182-sm80-sm89-sm120 .
```

## Fail-Fast Entrypoint (`entrypoint.sh`)
1. Runs `cuInit(0)` via `libcuda.so.1` + `nvidia-smi` VRAM floor check (`MIN_VRAM_GIB`) in `< 5 s`. Exits **`42`** immediately on wedged/misconfigured cloud hosts so Jerry destroys & blacklists them before paying for weight downloads.
2. Pulls weights with `HF_HUB_ENABLE_HF_TRANSFER=1` into `/data` (skips download if cached).
3. Launches the exact verified recipe specified by `RECIPE_ID` (from [`recipes.json`](../../recipes.json) / [`jerry-pools.json`](../../jerry-pools.json)).

## Admission & Health Canary Gate (`canary_runner.py`)
Zero-dependency Python 3 CLI running the deterministic 3-prompt suite in [`canaries.json`](../../canaries.json):
1. `exact_arithmetic` — verifies exact integer arithmetic (`14396`) & catches corrupted quant/FP8 PLE decode.
2. `code_generation` — verifies Python code coherence & measures steady streaming decode `tok/s`.
3. `prefill_4k_needle` — injects a deterministic ~4K-token telemetry haystack with needle `ARCA-CANARY-7391-KILO` + sum `5859`, validating KV cache / Mamba state and `TTFT (ms)`.

```bash
python3 tools/worker-images/canary_runner.py \
  --base-url http://10.66.0.12:8000/v1 \
  --recipe-id qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv
```
Returns exit code `0` + JSON receipt on PASS, `1` on FAIL (Jerry immediately destroys & 24h-blacklists `machine_id`).
