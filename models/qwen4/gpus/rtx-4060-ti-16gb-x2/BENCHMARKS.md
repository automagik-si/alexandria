# Benchmarks: Qwen4-35B-A3B on 2× NVIDIA GeForce RTX 4060 Ti 16GB (Ada SM89)

## Hardware & Software
- **GPUs:** 2× NVIDIA GeForce RTX 4060 Ti 16GB (AD106, SM 8.9, 34 SMs, 288 GB/s GDDR6 each = 576 GB/s aggregate, 165 W TDP each; total `16,380 MiB` per card)
- **PCIe / P2P:** Card 0 on PCIe Gen 3 x4 (chipset PHB, `~3.0 GB/s`), Card 1 on PCIe Gen 4 x8 (CPU-direct, `~13.2–14.0 GB/s`); **no P2P** (`NCCL_P2P_DISABLE=1`; default NCCL ring/SHM AllReduce measured at `34.0 µs` for `M=1` → `2.72 ms` across 80 layers, `108.5 µs` for `M=32`)
- **Host CPU / RAM:** AMD Ryzen 9 5950X (16C/32T), 56 GiB container RAM (holds Qwen4's 20B PLE n-gram table in host RAM, zero SSD paging; also provides 8 GiB DDR5/DDR4 host HiCache for SGLang)
- **Driver / CUDA:** NVIDIA `620.70.06`, CUDA Toolkit `13.2.86`
- **4 Engines Evaluated:**
  - **Official Strata `v0.2.28`** (`Niko1221/Strata`, commit `f60fcb3`, engine `0.1.75.0`, plus our deferred-commit CUDA graph eviction fix in `namastex888/Strata@official-fix/evict-deferred-batch-graphs` and `official-feat/v0228-w24-wide-piped-mtp`; earlier baseline also evaluated on `alesha-pro/Strata` `a8f4598`; compiled with `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`, `-DSTRATA_WINDOW_MAX_T=16` (`build-w16`), and our 27-line `-DSTRATA_WINDOW_MAX_T=24` + `NTILES=3` patch (`build-w24`, see `../../patches/strata-w24/`)) on `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` + `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` packed to `Q4_0` + `40.5K` EN/code draft vocab) — see full [Recipe Card](RECIPE-CARD.md)
  - **SGLang PR #55182** (`b69214f` + 3 minimal SM89 patches in `../../patches/sglang-sm89/`, `torch 2.14.1+cu130`, `triton 3.8.0` with `TRITON_NO_PDL=1`, `flashinfer 0.7.4`, `sglang-kernel 0.4.11`) on `RadixArk/Qwen4-35B-A3B-NVFP4` (+ `RadixArk/Qwen4-35B-A3B-Dflash2`)
  - **`tqLLM 2.0.0`** (`turbo-tan/tqllm`, commit `5429504`, compiled from source for `SM89` + NCCL multi-GPU) on the exact same `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` with in-file `blk.40` MTP + `40.5K` draft vocab)
  - **`llama.cpp` `b12977` / `b12992`** (both stock CUDA 13.5 and SM89 source build with `-DGGML_CUDA_NCCL=ON`) on `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` + in-file `blk.40` MTP and converted `qwen4-dflash2-q8_0.gguf`)
- **Strict Quality & Telemetry Policy:**
  - **Zero overquantization:** Q4+ weights only (`UD-IQ4_XS` / `NVFP4` W4A4 experts + BF16 dense); no Q3/Q2.
  - **Clear KV separation:** Pure unquantized BF16/FP16 KV profiles are benchmarked separately from quantized KV (`fp8_e4m3`, `int8`, `q4_0`) swarm/max-throughput profiles.
  - **Standard Synthetic Workload:** Deterministic coding prompts (`4,000` input tokens `short`, `95,000` input tokens `long`), `1,024` output tokens, `temperature=1.0`, `reasoning_effort=high`, cache-busting nonces per request, `>= 2` repeats (3 repeats on primary Strata `262k` champion), `<= 200 ms` `nvidia-smi` telemetry.

---

## 4-Engine Summary Leaderboard (2× RTX 4060 Ti 16GB, Ada SM89, No P2P)

| Tier / Use Case | Engine & Profile | Weights / KV Cache | Streams | Verified Speed | Key Notes |
|---|---|---|---:|---|---|
| **All-Time Peak Aggregate** | **SGLang `sglang-maxtps-s64`** | NVFP4 / FP8 KV (`164K`) | `c=64` | **`924.59 tok/s` PEAK** (`837.9` E2E) | `13.2/stream`, `64/64` OK, `0` OOM, coherent JS/GLSL; `636.0` @ `c=32`, `745.8` @ `c=48` |
| **Pure BF16 KV Peak** | **SGLang `sglang-131k-nvfp4-s32`** | NVFP4 / **Pure BF16 KV** | `c=32` | **`588.63 tok/s`** steady (`588.8` pk) | Zero KV quantization; `+67.8%` over `Inkling-2-Mini-Prime` |
| **Strata `build-w24` Patch Peak** | **Strata `strata-w24-batch48`** *(27-line patch)* | `UD-IQ4_XS` / `Q4_0` KV (`393K`) | `c=32..48` | **`585.56 tok/s` PEAK** (`407.5` E2E @ `c=48`) | **`+63.1%`** over vanilla `w8` (`359.1`), `100%` experts in VRAM, `1,031 / 662 MiB` free |
| **Strata `build-w16` Stock Flag** | **Strata `strata-w16-batch32`** | `UD-IQ4_XS` / `Q4_0` KV (`524K`) | `c=1 ↔ 32` | **`144.4`** (`c=1`) ↔ **`560.1 tok/s` PEAK** (`c=32`) | **`+56%`** over vanilla `w8`, `419.1` E2E, `1,515 / 1,128 MiB` free |
| **Strata `c=4..8` Piped MTP** | **Strata `strata-batch8-64k-int8kv`** | `UD-IQ4_XS` / `INT8` KV (`524K`) | `c=1 / 4 / 8` | `147.6` / **`251.6`** (`62.9`/s) / **`427.1` pk** | `STRATA_PIPED_MTP=1`, `+18.7%` over vanilla `batch-8` |
| **Adaptive Agentic Swarm (Text)** | **Strata `strata-swarm-6x131k-pipedmtp`** ([Recipe Card](RECIPE-CARD.md)) | `UD-IQ4_XS` / `Q4_0` KV (`786K` + `12 GiB` RAM) | `c=1 ↔ 6` | **`124.4`** (`c=1` EN code) ↔ **`292.9–300.4 tok/s`** (`c=5..6`) | `327,617` live KV tokens in VRAM! **41.6 min** Realism-Bench v2.0 PASS (`207.7 FPS`, `$0.020`) |
| **Multimodal Agentic Swarm (Vision)** | **SGLang `sglang-swarm-vision-hicache-s16`** | NVFP4 / FP8 KV (`87K` VRAM + `354K` RAM) | `c=1 ↔ 16` | **`62.0`** (`c=1`) ↔ **`255.5 tok/s` live swarm** | **Native Qwen4 Vision** (5× 720p PNGs in `13.10 s`, `1,033/1,161 MiB` free, `0` OOM), `89.1%` HiCache hit |
| **262K Pure FP16 KV Single-Stream** | **Strata `strata-262k-mtp-pipe2`** *(default)* | `UD-IQ4_XS` / **Pure FP16 KV (`262K`)** | `c=1` | **`127.24 tok/s`** med (**`145.43` pk**, `205.4` edit) | `108.2 tok/s` @ 95K ctx; `262K` admission PASS (`2,500 / 1,532 MiB` free) |
| **Greedy JSON Single-Stream** | **`tqLLM 2.0.0`** (`--split layer --split-at 20`) | `UD-IQ4_XS` + in-file MTP (`40.5K` vocab) | `c=1` / `c=16` | **`149.28 tok/s`** (`c=1` JSON greedy) / `211.4` (`c=16`) | `0.35 s` 48K cache reuse (`136K tok/s` eff.), `5.4 GiB` free/card; `40.8–42.5 tok/s` at `temp=1.0` |
| **Cross-Engine Reference (`c=1`)** | **`llama.cpp` `llama-262k-tensor-mtp`** | `UD-IQ4_XS` / **Pure F16 KV (`262K`)** | `c=1` | `83.52 tok/s` (4k) / `70.35` (95k) | Tensor-split + native MTP3 |

---

## Capacity & Full-Context Admission Proofs (Pure BF16 / FP16 KV)

| Profile | Engine | Context | Max Seqs | KV Dtype | Full-Context Admission Request | Elapsed (Prefill + Decode) | Peak VRAM (GPU 0 / 1) | Headroom (bar >= 150 MiB) |
|---|---|---:|---:|---|---|---:|---:|---:|
| **`strata-262k-mtp-pipe2`** *(default)* | Strata `q4_lite` | **262,144** | 1 | **FP16 (pure)** | **`262,003` tokens PASS** (`261,971` in + `32` out) | `88.78 s` (`2,951 tok/s`) | `13,880 / 14,848 MiB` | **`2,500 / 1,532 MiB`** |
| **`sglang-131k-nvfp4-s16`** | SGLang NVFP4 | **131,072** | 16 | **BF16 (pure)** | **`131,001` tokens PASS** (`130,969` in + `32` out) | `54.37 s` (`2,409 tok/s`) | `15,989 / 15,988 MiB` | **`391 / 392 MiB`** |
| `sglang-131k-nvfp4-s32` *(peak BF16)* | SGLang NVFP4 | 131,072 | **32** | **BF16 (pure)** | `173,312` KV tokens (`32 × 5k` streams `0/0` preempt/OOM) | — | `15,860 / 15,875 MiB` | **`520 / 505 MiB`** |
| `strata-batch8-32k` | Strata `q4_lite` | 32,768 / slot | **8** | **FP16 (pure)** | `262,144` total KV across 8 slots (`0/0` preempt/OOM) | — | `14,526 / 14,988 MiB` | **`1,854 / 1,392 MiB`** |
| `llama-262k-tensor-mtp` | `llama.cpp` | **262,144** | 1 | **F16 (pure)** | `262,144` cells allocated (`95k` long `0/0` preempt/OOM) | — | `15,282 / 15,298 MiB` | **`1,098 / 1,082 MiB`** |

---

## Throughput & Power Matrix

### 1. `strata-262k-mtp-pipe2` *(Default — Single-Stream & Agentic 262K Pure FP16 KV Champion)*

Runs `10,240 / 10,240` (100%) MoE experts resident in VRAM (`5,120` on GPU 0 + `5,120` on GPU 1), `262,144`-token pure FP16 KV, 20B PLE table pinned in host RAM (`--ple-io ram`), `--layer-split 20 --pipeline-windows 2`, `--prefill 1024`, native `Q4_0` MTP (`40,525` EN/code draft vocab), and 12 GiB host-RAM conversation prefix cache (`~46 ms` reuse on 95k prompts, `~651 ms` host-RAM restore at 106k context).

| Run | Workload | Streams | Batch tok/s | Steady Decode tok/s | Peak Steady | Per-Stream tok/s | TTFT p50 / p95 (s) | GPU0 / GPU1 W (mean) | GPU0 / GPU1 W (p95) | Peak VRAM (GPU0 / 1) | Preempt / OOM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned `c1-pf1024` (3 reps) | short (4k) | 1 | 101.90 | **127.24** | **145.43** | **127.02** | **1.70 / 1.70** | 81.0 / 105.7 W | 86.5 / 116.6 W | `13,880 / 14,848 MiB` | 0 / 0 |
| `answer_room=false` (3 reps) | short (4k) | 1 | 99.63 | **119.48** | 126.95 | 119.37 | 1.72 / 1.72 | 82.7 / 106.2 W | 89.0 / 116.9 W | `13,880 / 14,848 MiB` | 0 / 0 |
| `answer_room=false` (3 reps) | long (95k) | 1 | **24.15** | **104.67** | 105.89 | 104.57 | **32.61 / 32.61** | 82.0 / 114.4 W | 89.8 / 118.0 W | `13,880 / 14,848 MiB` | 0 / 0 |
| Baseline `pf512` (2 reps) | short (4k) | 1 | 103.25 | **127.22** | 130.37 | 127.10 | 1.87 / 1.87 | 83.4 / 102.8 W | 90.7 / 111.0 W | `13,776 / 14,844 MiB` | 0 / 0 |
| Baseline `pf512` (2 reps) | long (95k) | 1 | 20.20 | **108.15** | 108.48 | 108.03 | 38.87 / 38.87 | 83.7 / 111.8 W | 90.0 / 116.9 W | `13,776 / 14,844 MiB` | 0 / 0 |

**Strata Ablations Verified on 2× RTX 4060 Ti (SM89, 262K FP16 KV):**
- **PCIe topology (`--gpu 0,1` vs `--gpu 1,0`):** Placing Card 1 (PCIe Gen 4 x8, `13.2 GB/s` direct to CPU) as the Main stage (`--gpu 0,1`) wins decisively over `--gpu 1,0` (`127.24` vs `111.04` tok/s short; `104.67–108.15` vs `89.37` tok/s at 95k).
- **2-stage pipeline (`--pipeline-windows 2` vs `0`):** `+2.7%` faster decode (`127.24` vs `123.84` tok/s) with both GPUs active.
- **Ada SM89 defaults vs Ampere `sm_86` flags:** Keeping Strata's native `sm_89` defaults beats forcing `STRATA_QFUSE=1` (`117.20` tok/s) or `STRATA_Q8_INPLACE=1 + STRATA_L2_PF=1` (`116.90` tok/s).
- **Prefill chunk size (`--prefill 1024` vs `512` vs `2048`):** `--prefill 1024` is optimal — slashing 95k TTFT from `38.87 s` → **`32.61 s`** (`~2,913 tok/s`) and 4k TTFT from `1.87 s` → **`1.70 s`**.
- **Real multi-turn agentic telemetry (live 146k-token session):** Sustained **`120–144 tok/s`** at `120,692` tokens (`99.4%` prefix cache reuse in `462–633 ms`), **`102.1 tok/s`** over a single continuous `33,992`-token generation (`51k → 85k` ctx), and **`205.4 tok/s`** over `7,628` code-editing tokens at `146,523` tokens (`93.0%` suffix-draft acceptance).

---

### 2. Strata Concurrent & Adaptive Swarm Scaling (`c=2..48`: Stock `w8`, Piped MTP, `build-w16`, Patched `build-w24`)

Strata's automatic 2-group pipelined batching keeps **both GPUs active simultaneously (~250 W combined)** while transferring only **1 activation tensor per step** across layer 20 (`32–128 KB`), making it virtually immune to GPU 0's PCIe Gen3 x4 link. When concurrency drops to `c=1`, Strata automatically re-engages native `Q4_0` MTP (`122–147.6 tok/s`)!

| Profile | Build / KV | Slots × Ctx (Total KV) | Resident Experts | Streams | E2E Batch tok/s | Peak / Steady Decode tok/s | Per-Stream tok/s | Free VRAM (GPU0 / 1) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `strata-batch4-64k` | stock `w8` / **FP16** | `4 × 64K` (`262K`) | `10,240/10,240` | 2 / 4 | 111.5 / 151.3 | **145.0** / **235.0** | 67.7 / 50.1 | `2,324 / 1,168 MiB` |
| `strata-batch8-32k` | stock `w8` / **FP16** | `8 × 32K` (`262K`) | `10,240/10,240` | 4 / 8 | 168.7 / 225.8 | **235.0** / **359.1** | 51.4 / 35.8 | `1,854 / 1,392 MiB` |
| **`strata-batch8-64k-int8kv`** | stock `w8` + `PIPED_MTP=1` / `INT8` | `8 × 64K` (`524K`) | `10,240/10,240` | 1 / 4 / 8 | — | `147.6` / **`251.6`** / **`427.1`** | 147.6 / **62.9** / 53.4 | `>1,000 MiB` |
| **`strata-swarm-6x131k-pipedmtp`** ([Card](RECIPE-CARD.md)) | `Niko1221/Strata v0.2.28` + `evict-fix` + `PIPED_MTP=1` / `Q4_0` | **`6 × 131K` (`786K`)** | `10,186/10,240` (99.5%) | 1 / **6** | `260.1` (`145.8` 41.6m E2E) | `95.9` chat / **`124.4`** code / **`300.41`** (`292.9` live 5-slot) | 124.4 / **50.1** *(328K live KV!)* | `1,317 / 198 MiB` |
| **`strata-w16-batch32`** | `-DSTRATA_WINDOW_MAX_T=16` / `Q4_0` | `32 × 16K` (`524K`) | `10,240/10,240` | 1 / 16 / 24 / **32** | — / 359.6 / 383.9 / **419.1** | **`144.4`** / — / — / **`560.1`** | 144.4 / 22.5 / 16.0 / 13.1 | `1,515 / 1,128 MiB` |
| **`strata-w24-batch48`** *(patch, `v0.2.28`)* | `-DSTRATA_WINDOW_MAX_T=24` + `NTILES=3` / `Q4_0` | `48 × 8K` (`393K`) | **`10,240/10,240`** | **32** / **48** | **`435.75`** (`+9.7%` vs `a8f4598`) / **`427.53`** | **`585.56`** *(peak)* | 15.6 / 10.3 | `1,009 / 672 MiB` |

**Strata Wide-Window Patch Engineering Notes (`../../patches/strata-w24/`):**
- Compiling stock Strata with `-DSTRATA_WINDOW_MAX_T=16` (`build-w16`) alone jumps peak throughput **`+56%`** (`359.1 → 560.1 tok/s`) with zero source changes.
- Our clean **27-line / 5-file patch** (`strata-w24-ntiles3.patch`) unlocks `-DSTRATA_WINDOW_MAX_T=24` (`2 × 24 = 48` pipelined slots, fitting the existing 256-thread `resident_plan_kernel` since `24 × 10 = 240 <= 256`) and instantiates single-pass INT8 Tensor Core `NTILES=3` for `T=17..24`, reaching **`585.56 tok/s` PEAK** (**`+63.1%`** over vanilla `w8`, `48/48` OK, coherent code).
- **Expert-residency cliff at 48 slots:** Using `--max-context 16384 --parallel 48` spills `368` experts on GPU 1 (`9,872/10,240`), capping peak at `~552 tok/s`. Keeping `--max-context 8192` (`393K` KV) preserves `10,240/10,240` (100%) VRAM residency and unlocks the full `585.56 tok/s` peak.
- **KV cache choice on `6 × 131K`:** `--kv k8v4` spilled `948` experts (`9,292/10,240`); switching to `--kv q4_0` restored `10,197/10,240` (99.6%) residency with `1,480 / 378 MiB` headroom and sustained `292.93 tok/s` at `327,617` live KV tokens!
- **Wide-Window `STRATA_PIPED_MTP` + Upstream Eviction Leak Fix (`namastex888/Strata` `feat/w24-wide-piped-mtp`):**
  - Fixed a real deferred-commit CUDA graph leak in `Verifier::evict_batch_graph()` (`verify.cpp`), which destroyed `exec_bm_` & `commit_bm_` on eviction but leaked `save_bm_` & `dcommit_bm_`.
  - Lifted `STRATA_PIPED_MTP`'s group-row cap from `kVerifyNarrowT` (`8`) to `kVerifyMaxT` (`16`/`24`) in `generate.cpp`, unlocking `STRATA_PIPED_MTP=1` on `--parallel 16` (`16 × 16K`, `1,022 MiB` free VRAM): **`110.4` (`c=1` `t=1.0`) / `119.4` (`t=0.0`)**, **`265.0 tok/s` (`66.3/stream` @ `c=4`)**, **`353.0 tok/s` (`+7.4%` vs plain `328.7` @ `c=8` `t=1.0`)**, **`374.6 tok/s` (`c=8` `t=0.0`)**, and **`429.1 tok/s` (`376.9` E2E @ `c=16` `t=0.0`)**.
  - Verified the exact MoE crossover at `c=6` (`6 × 131K`, `temp=1.0`, `--effort high`): `PIPED_MTP=1` (`294.4 tok/s`, `49.1/stream`) decisively beats `PIPED_MTP=2/3/4` (`233.0 / 202.7 / 178.4 tok/s`) because extra draft rows multiply distinct routed MoE experts faster than 2nd/3rd-draft acceptance at `temp=1.0`.

---

### 3. SGLang NVFP4 TP2 — Pure BF16 KV (`588.63 tok/s`), Max-TPS `s64` (`924.59 tok/s`), & Multimodal Vision + HiCache

Runs `RadixArk/Qwen4-35B-A3B-NVFP4` on SGLang PR #55182 + our 3 minimal SM89 patches (`--tp 2`, NO `--ep 2`, `--mamba-ssm-dtype bfloat16`, `--disable-prefill-cuda-graph`, `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=0`, `SGLANG_QSA_TRITON_PACKED=1`).

| Profile | KV Dtype / Vision | Workload | Streams | E2E Batch tok/s | Steady / Peak Decode tok/s | Per-Stream tok/s | TTFT p50 (s) | GPU0 / GPU1 W (mean) | Peak VRAM (GPU0 / 1) | Preempt / OOM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sglang-maxtps-s64`** | FP8 KV (`164K`) / Text-only | code | 32 | **636.0** | — | 20.0 | — | — | `<15,900 MiB` | 0 / 0 |
| **`sglang-maxtps-s64`** | FP8 KV (`164K`) / Text-only | code | 48 | **745.8** | — | 15.8 | — | — | `<15,900 MiB` | 0 / 0 |
| **`sglang-maxtps-s64`** | FP8 KV (`164K`) / Text-only | code | **64** | **837.9** | **`924.59` PEAK** *(861–924.6)* | 13.2 | — | — | `<15,950 MiB` | 0 / 0 |
| **`sglang-131k-nvfp4-s32`** | **Pure BF16 KV** / Vision | short (4k) | 1 | 57.83 | 63.34 | 63.28 | **1.54** | 88.7 / 89.7 W | `15,802 / 15,818 MiB` | 0 / 0 |
| **`sglang-131k-nvfp4-s32`** | **Pure BF16 KV** / Vision | short (4k) | 16 | 267.30 | **437.91** | 21.16 | 12.92 | 88.3 / 89.8 W | `15,802 / 15,818 MiB` | 0 / 0 |
| **`sglang-131k-nvfp4-s32`** | **Pure BF16 KV** / Vision | short (4k) | 24 | 296.66 | **523.04** | 16.01 | 18.92 | 89.7 / 91.4 W | `15,826 / 15,842 MiB` | 0 / 0 |
| **`sglang-131k-nvfp4-s32`** | **Pure BF16 KV** / Vision | short (4k) | **32** | **316.37** | **588.63** (`588.8` pk) | 13.01 | 24.92 | 88.8 / 90.6 W | `15,860 / 15,875 MiB` | 0 / 0 |
| **`sglang-swarm-vision-hicache-s16`** | FP8 (`87K` VRAM + `354K` RAM) / **5-PNG Vision** | live swarm | 1–16 | — | `62.0` (`c=1`) / **`255.5` live swarm** | 20–62 | `0.28` *(hit)* | ~85–95 W | `14,967 / 14,836` *(after 5 PNGs)* | 0 / 0 |
| `sglang-nvfp4-dflash2-cg` | Pure BF16 KV / Vision | short (4k) | 1 | 76.09 | **85.97** (`94.1` wave) | 85.89 | 1.55 | 81.4 / 80.9 W | `15,712 / 15,728 MiB` | 0 / 0 |
| `sglang-nvfp4-mtp3` (`eagle_v2`) | Pure BF16 KV / Vision | short (4k) | 1 / 2 | 65.8 / 96.2 | 74.35 / **117.57** | 74.3 / 56.4 | 1.78 / 2.87 | 86.5 / 84.3 W | `15,444 / 15,460 MiB` | 0 / 0 |

**Critical SGLang Consumer-GPU Tuning Discoveries (`2× 16 GB`, Ada SM89):**
1. **Never export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on SM89:** Inflates weight-load VRAM by **`+0.43 GB/GPU`** (`12.65` vs `12.22 GB`), throwing away **`55,104` FP8 KV tokens**.
2. **Host-Only Mamba + 8 GB DDR5 HiCache (`SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1` + `--mamba-radix-cache-strategy extra_buffer_lazy` + `--enable-hierarchical-cache --hicache-size 4 --hicache-write-policy write_through`):**
   - Note: `--mamba-radix-cache-strategy no_buffer` fails on Qwen4 QSA (`AssertionError: no_buffer only supports page_size=1`, whereas QSA uses `page_size=64`); `extra_buffer_lazy` + `HOST_ONLY_CHECKPOINT=1` is the working combo.
   - Offloads Radix Mamba checkpoints to host RAM while keeping **`482,880` total KV tokens** (`131,584` VRAM + `351,296` host RAM) at `mem=0.89`, sustaining **`89.1%` peak prefix cache hit rate** (`2.99M` tokens served directly from DDR5 RAM, `0` dropped HiCache tokens, `0` retractions).
3. **Why `--mem-fraction-static 0.86` is Required for Sustained Multi-Image Native Qwen4 Vision (`546 MiB` GPU-0 Parent-Process Discovery):**
   - At `0.92` (`174,656` VRAM KV, `427 MiB` free), encoding 5 simultaneous 1280×720 PNGs OOM'd immediately by `14 MiB`.
   - At `0.89` (`131,584` VRAM KV, `1.11 / 1.09 GiB` free at boot), initial 5-PNG Vision passed, **but** after 2+ hours of continuous multimodal serving SGLang's parent launcher process accumulated a **`546 MiB` CUDA context exclusively on GPU 0**, shrinking GPU 0 headroom to `24.44 MiB` and triggering a `40 MiB` ViT activation OOM during a second 5-PNG batch!
   - Lowering to **`0.86`** (`86,720` VRAM FP8 KV + `353,728` DDR5 HiCache = **`440,448` total KV**, `119` host Mamba slots, `1,620 / 1,601 MiB` free at boot) encodes **5 simultaneous 1280×720 WebGL PNGs (`10,250` tokens) in `13.10 s`** while leaving **`1,033 / 1,161 MiB` still free on GPU 0 / GPU 1** — comfortably absorbing the `546 MiB` GPU-0 parent context with `~500 MiB` to spare!
4. **`--schedule-policy lpm` vs `fcfs`:** Prevents head-of-line blocking where a 90K Orchestrator request stalls small 16K–29K subagents waiting behind it.
5. **Pure `--tp 2` vs `--tp 2 --ep 2`:** Pure `--tp 2` wins across all concurrencies (`+6.4%` @ `c=1`, `+4.4%` @ `c=16`, `+3.4%` @ `c=32`); `--mamba-ssm-dtype bfloat16` halves GDN state VRAM (`30.7 → 15.35 MB/req`) AND speeds up decode by `+5.3–5.8%`.

**Theoretical Hardware Ceiling (PCIe Gen3 x4 → Gen4 x8 on GPU 0):**
- In SGLang TP2 `bs=64`, each `69.2 ms` decode step performs 80 host-staged AllReduces × `256 KB` = **`20.5 MB/step`**.
- GPU 0's PCIe Gen3 x4 (`~3.0 GB/s`) accounts for `~6.8 ms/step` (`9.8%`). Moving GPU 0 to symmetric **PCIe Gen4 x8 (`~14.0 GB/s`)** saves **`~5.1 ms/step`**, lifting `bs=64` peak decode from **`924.59 tok/s` → `~1,000+ tok/s`** (`+8%` at `c=64`, and `+15–20%` at `c=1`).

---

### 4. `tqLLM 2.0.0` (`turbo-tan/tqllm`, commits `5429504` → `fdd255e`) — Dual-GPU Consumer Evaluation

Compiled from source for SM89 + NCCL (`tqserve`, 135 MB) and evaluated apples-to-apples on the **exact same `UD-IQ4_XS` GGUF** (using in-file `blk.40` MTP + `40.5K` draft vocab + `mmproj-BF16.gguf`).

| Configuration | Workload | Streams | Decode / E2E tok/s | Notes |
|---|---|---:|---:|---|
| `--split layer --split-at 20 --np 1 --exact on` | JSON greedy (`temp=0`, think off) | 1 | **`149.28` decode** (`142.8` E2E; `125.7` on 60-obj mixed) | **Fastest `c=1` JSON greedy** (`+3.4%` over Strata's `144.4`), `4.5–5.4 GiB` free VRAM/card, `22.8s` boot (`fdd255e`) |
| `--split layer --split-at 20 --np 1 --exact on` | Code greedy (`temp=0`, think off) | 1 | `103.83–110.93` | `48K` cold prefill `1,852 tok/s` (`26.14 s`); **warm `48K` prefix reuse in `0.35 s` (`136,372 tok/s` eff.)**, decode `105.68` |
| `--split layer --split-at 20 --np 1 --exact on` | Sampled (`temp=1.0`, `--effort high`) | 1 | **`40.76–45.63`** (`45.63` on `fdd255e`) | Flash-Next MTP path only drafts greedy (`temp=0`), so full-sampling coding agents stay `2.3–2.8×` behind Strata |
| `--split layer --split-at 20 --mmproj mmproj-BF16.gguf` | Multi-GPU Native Vision (`fdd255e`) | 1 | *Unsupported (`HTTP 500`)* | `tqserve: generation failed: image input runs on one GPU (not with --split)` — Vision on `qwen4exp` is single-GPU only; SGLang `mem=0.86` remains the only working multi-GPU Vision engine on `2× 16 GB` |
| `--split layer --split-at 20 --np 16 --context 262144 --exact off` | Multi-stream (`16 × 16K`, `2.97 GiB` free) | 1 / 4 / 8 / **16** | `76.2` / `133.3` / `112.8` / **`211.41` E2E** | Serial layer-split leaves each card idle ~50% (`57.6 / 55.0 W`) vs Strata's 2-group pipelined `~250 W` (`585.6` = `2.77×` faster) |
| `--split experts --exact off` | Multi-GPU expert split | 1 | `22–30` | Only `188/256` experts fit per 16 GB card → 68 experts spill to host RAM |

*(Why `tqLLM`'s headline `556 tok/s` differs from dual 4060 Ti: `556 tok/s` was measured on a single high-bandwidth 936+ GB/s GPU at greedy `temp=0` with thinking off; on dual 16 GB cards with 288 GB/s each, `tqLLM 2.0.0` shines for single-stream greedy JSON/structured extraction, instant `0.35 s` 48K cache restore, and built-in `--reasoning-budget` / `--reasoning-answer-reserve`, while Strata and SGLang dominate sampled `--effort high` agents and multi-stream swarms.)*

---

### 5. `llama.cpp` `b12977` / `b12992` *(Cross-Engine Reference, 262K Pure F16 KV)*

Evaluated `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, `-ot per_layer_token_embd=CPU`, `-ctk f16 -ctv f16`, `262,144` ctx) across both stock CUDA 13.5 (`b12977`) and a custom SM89 source build with `-DGGML_CUDA_NCCL=ON` (`b12992`).

| Configuration | Workload | Streams | Batch tok/s | Steady Decode tok/s | Peak Steady | TTFT p50 (s) | GPU0 / GPU1 W (mean) | Peak VRAM (GPU0 / 1) | Preempt / OOM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b12977` `--split-mode tensor` + MTP3 | short (4k) | 1 | 66.64 | **83.52** | 84.50 | 3.10 | 88.6 / 87.7 W | `15,282 / 15,298 MiB` | 0 / 0 |
| `b12977` `--split-mode tensor` + MTP3 | long (95k) | 1 | 12.59 | **70.35** | 70.57 | 66.75 | 89.7 / 90.4 W | `15,282 / 15,298 MiB` | 0 / 0 |
| `b12977` `--split-mode layer` + MTP3 | short (4k) | 1 | 68.29 | 77.64 | 79.86 | **1.80** | 52.4 / 88.4 W | `13,594 / 14,496 MiB` | 0 / 0 |
| `b12977` `--split-mode layer` + MTP3 | long (95k) | 1 | 19.30 | 69.25 | 69.92 | **38.29** | 51.5 / 87.7 W | `13,594 / 14,500 MiB` | 0 / 0 |
| `b12992` NCCL `--split-mode tensor` + MTP2 | smoke | 1 | — | 83.67 | 83.67 | — | — | `15,148 / 15,164 MiB` | 0 / 0 |
| `b12992` `--split-mode layer` + `draft-dflash2` (`Q8_0`) | smoke | 1 | — | 70.37 | 70.37 | — | — | `13,528 / 13,998 MiB` | 0 / 0 |
| `b13007` *(MTP `#33778`+`#33702`)* `--split-mode tensor` | reasoning (`t=1.0` / `t=0.0`) | 1 | 66.9 / 67.7 | **69.5** (`len=2.03`) / **77.2** (`len=2.26`) | 77.2 | 0.57 | — | `15,232 / 15,248 MiB` | 0 / 0 |

---

## End-to-End Agentic Swarm Evaluation (Realism-Bench v2.0 `r-rain-window`, `omp` Zero-Compaction)

Multi-module procedural Three.js / WebGL2 benchmark (`1 Lead + 4 parallel subagents`, Zero-Asset + Determinism + Counterfactual + Real-Time FPS gate) comparing engines and client tuning at full recommended `--effort high`:

| Arm | Engine & Profile | Effort / Vision | Gate | Real-Time FPS | Wall Time | Effective E2E tok/s | Peak Live Swarm | Prefix Cache Hit | Energy / Cost | Subagents / LOC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline** | SGLang `s24` (no HiCache) | `--effort low` / Blind | PASS | `211.4 FPS` | `6,058.4 s` (`101.0m`) | — | — | — | — | `4/4` (poor visual quality) |
| **Arm 1 (Speed + Zero-Compaction Champion)** | **Strata `strata-swarm-6x131k-pipedmtp`** | **`--effort high`** / Blind | **100% PASS** (`det=0.00`) | **`207.7 FPS`** (`p95 11.2 ms`) | **`2,494.3 s` (`41.6m`, `2.43×` faster!)** | **`145.8 tok/s`** (`363.7K` out) | **`292.93 tok/s`** (`5` slots, **`327,617` live KV**) | **`92.85%`** (`7.87M` cached) | **`136.28 Wh`** (`196.6 W`, **`$0.020`**) | `4/4` (peak 4), `38` batches, `2,014` LOC |
| **Arm 2A (Vision Diagnostic Run)** | SGLang `sglang-swarm-vision-hicache-s16` (`threshold=95%`) | **`--effort high`** / **Native Vision** | FAIL* (`openSignE` mid-bisect) | `210.3 FPS` (`p95 12.1 ms`) | `7,184.2 s` (`119.7m`) | `53.9 tok/s` (`387.5K` out) | `255.5 tok/s` (`0` OOM) | `71.0–89.1%` (`+431K–2.99M` RAM hits) | `326.90 Wh` (`163.8 W`, `$0.049`) | `4/4` (peak 4), `2,197` LOC; hit `132,644 > 131,072` during visual bisect |

*\*Key Agentic Lessons Captured Directly in `../../client-profiles/omp/{models.yml,config.yml}`:*
1. **Raise `maxTokens` from `32768` → `49152`:** At `--effort high`, complex shader+geometry turns regularly output 28K–40K tokens; `32768` caused `8×` `stop=length` mid-tool truncations wasting 262K tokens, while `49152` eliminated them completely.
2. **Multimodal Vision Context Guard (`thresholdPercent: 85` + `midTurnEnabled: true`):** Each 1280×720 PNG adds `+2,040 image_tokens`. With `thresholdPercent: 95` and `midTurnEnabled: false`, Qwen4 autonomously inspected its screenshots with Native Vision, spotted the mirrored `"OPEN"` reflection and dotted undersampled bokeh, injected a 1-line `shared.glassPass = null` visual bisect, and then crossed `132,644 > 131,072` inside that single multi-tool debug turn right before removing the bisect line. Lowering to `thresholdPercent: 85` + `midTurnEnabled: true` prevents HTTP 400 overflows while preserving Zero-Compaction across normal Phase 1–3 execution.
3. **Never dumb down `--effort`:** Moving from `--effort low` to `--effort high` delivered a dramatic leap in procedural realism while Strata `6 × 131K` + Zero-Compaction `omp` still ran **`2.43×` faster** than the `--effort low` SGLang baseline!
