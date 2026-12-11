# Pre-Baked GPU Worker Images & Canary Gate (Jerry / Arca Token Farm)

This folder holds the reproducible OCI worker build specs, unified fail-fast entrypoint, and zero-dependency 3-prompt canary gate consumed by **Jerry** (Akasha GPU & Open-Tokens pool manager) and **Arca** (`sgl-router` + LiteLLM).

## Why Pre-Baked Images & JIT Caches Matter
Building Strata CUDA 13.0 fatbins or compiling SGLang SM80/SM100/SM120 Triton/TorchInductor/FlashInfer kernels from scratch takes **`8–12 min`** (`518.8 s` measured on `A100-SXM4-80GB`, `490 s` on `B200 180GB`, `476 s` on `RTX PRO 6000 96GB`), destroying demand-driven autoscaling ROI.
Pre-baking `SM80;SM89;SM100;SM120` binaries + patches + architecture JIT caches (`sglang-jit-sm80.tgz` `13 MB`, `sglang-jit-sm120.tgz` `31 MB`) slashes warm time-to-ready **`5–8×`** (`~100 s` SGLang, `24 s` Strata!).

## Images
| Image Tag | Architectures | Engine & Patches | Target Tiers (`jerry-pools.json`) |
|---|---|---|---|
| `ghcr.io/automagik-si/arca-llm-worker:strata-v0.2.28-cu130-fatbin` | `sm_80`, `sm_89`, `sm_120` | Strata `v0.2.28` CUDA `13.0` (`q4_lite`, `120a-real` FP4, `evict-fix`, `STRATA_PIPED_MTP` auto-set) | `qwen4-voice`, `qwen4-fast`, `qwen4-swarm` |
| `ghcr.io/automagik-si/arca-alex-node:sglang-1.0.0-jit-fatbin` | `sm_80`, `sm_89`, `sm_100`, `sm_120` | SGLang `1.0.0` + CUDA `13.0.88` + [`apply_patches.py`](../../models/qwen4/patches/sglang-sm89/apply_patches.py) + pre-baked JIT cache + contributor telemetry tags | **Priority 0 Self-Hosted Contributors ("Minerar Token")**, `qwen4-eco`, `qwen4-vision`, `qwen4-swarm` |

## Self-Hosted GPU Contributor ("Minerar Token" — Priority 0)
Any workstation or homelab GPU (Dogfood #0: `2× RTX 4060 Ti 16GB`, Pure BF16 KV, `588.6 tok/s`, `$0.00/h` cloud rent) can join the Arca Open-Tokens pool with one command by setting `ARCA_CONTRIBUTOR_ID`, `ARCA_NODE_ID`, and `ARCA_RECIPE_ID`. Every completed request is attributed in LiteLLM → ClickHouse/Lens for transparent Open-Tokens rev-share while enforcing our **Pure BF16/FP16 KV** quality floor.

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

## Watch Your Norms (k=16 + Eq. 4 token_alpha) for Qwen4-35B-A3B SGLang Pools

The six Qwen4-35B-A3B SGLang recipes default to `QWEN4_EXPERT_TOP_K=16` and
`W1_NORM_MODE=token_alpha`, with `W1_K_TRAIN=8`. The worker passes the expert count
through SGLang's `--json-model-override-args` and enables the TopK hook at Python
startup. Set `W1_NORM_MODE=off` (or `standard`) to keep the chosen expert count
with standard SGLang weights. Set `QWEN4_EXPERT_TOP_K=8 W1_NORM_MODE=off` to
reproduce the standard training-width baseline. `W1_NORM_MODE=global_alpha`
uses the Eq. 3 scalar `W1_GLOBAL_ALPHA` (default `1.0`).

Apply the Eq. 4 core after SGLang's `TopK.forward_cuda` or `TopK.forward_native`
returns materialized routing weights. Here `w` is `out.topk_weights`,
`r = self.topk_config.top_k - max(0, self.topk_config.num_shared_topk_slots)` is
the routed expert count (matching upstream SGLang's `TopKConfig.top_k = routed +
num_shared_topk_slots`), and `k_train` is the training expert count. Both
router-written and appended shared-expert columns `w[:, r:]` stay untouched, and
`r == k_train` skips cleanly even when `num_shared_topk_slots > 0`. See
*Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs* (Ebing & Glavaš, EMNLP 2026, pp. 54296–54341).

```python
probs = torch.softmax(router_logits.float(), dim=-1)
mass_r, mass_train = (probs.topk(k, dim=-1).values.sum(-1, keepdim=True) for k in (r, k_train))
w[:, :r].mul_((mass_r / mass_train.clamp_min(1e-8)).to(w.dtype))
```

Qwen4-35B-A3B-NVFP4 results on the 210-item E0 R7 suite.

| Expert count and mode | Overall accuracy | PT-BR accuracy | Mean output tokens | USD per solved item |
|---|---:|---:|---:|---:|
| k=8 standard | 68.57% | 67.5% | 1,029 | $0.00145 |
| k=16 standard | 71.43% | | | |
| k=16 token_alpha | 74.76% | 85.0% | 847 | $0.00117 |

At k=4, token_alpha raised overall accuracy from 50.95% to 64.29% (+13.34
percentage points).

## Opt-In Qwen4 Native MTP / EAGLE-3 Speculative Decoding (`QWEN4_SPECULATIVE_*`)

All Qwen4-35B-A3B SGLang recipes default to speculative decoding **disabled**
(`QWEN4_SPECULATIVE_ALGORITHM=""`) so existing launch command lines remain
byte-identical unless opted in for A/B benchmarks.

| Env Var | Default | Accepted Values | SGLang Flag |
|---|---|---|---|
| `QWEN4_SPECULATIVE_ALGORITHM` | `""` (off) | `""`, `off`, `none` (disabled); `NEXTN`, `EAGLE3`, `EAGLE` | `--speculative-algorithm` |
| `QWEN4_SPECULATIVE_NUM_STEPS` | `3` | positive integer | `--speculative-num-steps` |
| `QWEN4_SPECULATIVE_EAGLE_TOPK` | `1` | positive integer | `--speculative-eagle-topk` |
| `QWEN4_SPECULATIVE_NUM_DRAFT_TOKENS` | `4` | positive integer | `--speculative-num-draft-tokens` |
| `QWEN4_SPECULATIVE_DRAFT_MODEL_PATH` | `""` (omitted) | optional path/repo | `--speculative-draft-model-path` |

Invalid algorithm names or non-positive speculative step/topk/draft-token counts
fail closed with exit code `2` before CUDA initialization.

## Admission & Health Canary Gate (`canary_runner.py`)
Zero-dependency Python 3 CLI running the deterministic 3-prompt suite in [`canaries.json`](../../canaries.json):
1. `exact_arithmetic` — verifies exact integer arithmetic (`14396`) & catches corrupted quant/FP8 PLE decode.
2. `code_generation` — verifies Python code coherence & measures steady streaming decode `tok/s`.
3. `prefill_4k_needle` — injects a deterministic ~4K-token telemetry haystack with needle `ARCA-CANARY-7391-KILO` + sum `5859`, validating KV cache / Mamba state and `TTFT (ms)`.

```bash
python3 tools/worker-images/canary_runner.py \
  --base-url http://192.0.2.12:8000/v1 \
  --recipe-id qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv
```
Returns exit code `0` + JSON receipt on PASS, `1` on FAIL (Jerry immediately destroys & 24h-blacklists `machine_id`).
