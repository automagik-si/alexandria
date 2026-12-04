# Benchmarks: Qwen4-35B-A3B on 2× NVIDIA GeForce RTX 4060 Ti 16GB (Ada SM89)

## Hardware & Software
- **GPUs:** 2× NVIDIA GeForce RTX 4060 Ti 16GB (AD106, SM 8.9, 34 SMs, 288 GB/s GDDR6 each = 576 GB/s aggregate, 165 W TDP each; total `16,380 MiB` per card)
- **PCIe / P2P:** Card 0 on PCIe Gen 3 x4 (chipset PHB, ~2.9 GB/s), Card 1 on PCIe Gen 4 x8 (CPU-direct, ~13.2 GB/s); **no P2P** (`NCCL_P2P_DISABLE=1`; default NCCL ring/SHM AllReduce measured at `34.0 µs` for `M=1` -> `2.72 ms` across 80 layers, `108.5 µs` for `M=32`)
- **Host CPU / RAM:** AMD Ryzen 9 5950X (16C/32T), 56 GiB container RAM (holds Qwen4's 20B PLE n-gram table in host RAM, zero SSD paging)
- **Driver / CUDA:** NVIDIA `620.70.06`, CUDA Toolkit `13.2.86`
- **Engines Evaluated:**
  - **Strata `qwen4-opt`** (`alesha-pro/Strata`, commit `a8f4598`, compiled with `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`, cuBLASLt MXFP8 dense prefill enabled) on `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` + `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` packed to `Q4_0` + `40.5K` EN/code draft vocab)
  - **SGLang PR #55182** (`b69214f` + 3 minimal SM89 patches in `../../patches/sglang-sm89/`, `torch 2.14.1+cu130`, `triton 3.8.0` with `TRITON_NO_PDL=1`, `flashinfer 0.7.4`, `sglang-kernel 0.4.11`) on `RadixArk/Qwen4-35B-A3B-NVFP4` (+ `RadixArk/Qwen4-35B-A3B-Dflash2`)
  - **`llama.cpp` `b12977` / `b12992`** (both stock CUDA 13.5 and SM89 source build with `-DGGML_CUDA_NCCL=ON`) on `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` + in-file `blk.40` MTP and converted `qwen4-dflash2-q8_0.gguf`)
- **Strict Quality & Telemetry Policy:**
  - **Zero overquantization:** Q4+ weights only (`UD-IQ4_XS` / `NVFP4` W4A4 experts + BF16 dense); no Q3/Q2.
  - **Zero KV cache quantization:** All primary profiles use **100% pure unquantized BF16 / FP16 KV** (`--kv fp16`, `--kv-cache-dtype auto`, `-ctk f16 -ctv f16`).
  - **Workload:** Deterministic coding prompts (`4,000` input tokens `short`, `95,000` input tokens `long`), `1,024` output tokens, `temperature=1.0`, `reasoning_effort=high`, cache-busting nonces per request, `>= 2` repeats (3 repeats on primary Strata `262k` champion), `<= 200 ms` `nvidia-smi` telemetry.

---

## Capacity & Full-Context Admission Proofs (Pure BF16 / FP16 KV)

| Profile | Engine | Context | Max Seqs | KV Dtype | Full-Context Admission Request | Elapsed (Prefill + Decode) | Peak VRAM (GPU 0 / 1) | Headroom (bar >= 150 MiB) |
|---|---|---:|---:|---|---|---:|---:|---:|
| **`strata-262k-mtp-pipe2`** *(default)* | Strata `q4_lite` | **262,144** | 1 | **FP16 (pure)** | **`262,003` tokens PASS** (`261,971` in + `32` out) | `88.78 s` (`2,951 tok/s`) | `13,880 / 14,848 MiB` | **`2,500 / 1,532 MiB`** |
| **`sglang-131k-nvfp4-s16`** | SGLang NVFP4 | **131,072** | 16 | **BF16 (pure)** | **`131,001` tokens PASS** (`130,969` in + `32` out) | `54.37 s` (`2,409 tok/s`) | `15,989 / 15,988 MiB` | **`391 / 392 MiB`** |
| `sglang-131k-nvfp4-s32` *(peak agg)* | SGLang NVFP4 | 131,072 | **32** | **BF16 (pure)** | `173,312` KV tokens (`32 × 5k` streams `0/0` preempt/OOM) | — | `15,860 / 15,875 MiB` | **`520 / 505 MiB`** |
| `strata-batch8-32k` | Strata `q4_lite` | 32,768 / slot | **8** | **FP16 (pure)** | `262,144` total KV across 8 slots (`0/0` preempt/OOM) | — | `14,526 / 14,988 MiB` | **`1,854 / 1,392 MiB`** |
| `llama-262k-tensor-mtp` | `llama.cpp` | **262,144** | 1 | **F16 (pure)** | `262,144` cells allocated (`95k` long `0/0` preempt/OOM) | — | `15,282 / 15,298 MiB` | **`1,098 / 1,082 MiB`** |

---

## Throughput & Power Matrix

### 1. `strata-262k-mtp-pipe2` *(Default — Single-Stream & Agentic 262K Champion)*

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
- **Prefill chunk size (`--prefill 1024` vs `512` vs `2048`):** `--prefill 1024` is optimal — slashing 95k TTFT from `38.87 s` -> **`32.61 s`** (`~2,913 tok/s`) and 4k TTFT from `1.87 s` -> **`1.70 s`**.
- **Real multi-turn agentic telemetry (live 121k-token session):** Sustained **`120–144 tok/s`** at `120,692` tokens (`99.4%` prefix cache reuse in `462–633 ms`) and **`102.1 tok/s`** over a single continuous `33,992`-token generation at `51k -> 85k` context.

---

### 2. `strata-batch8-32k` & `strata-batch4-64k` *(Low/Mid-Concurrency `c=2..8` Champion, Pure FP16 KV)*

Uses Strata's automatic 2-group pipelined batching across both cards (`100%` experts resident in VRAM, pure FP16 KV). Beats SGLang NVFP4 across **`c=1..8`** (`+28.3%` faster at `c=8`).

| Profile | Workload | Streams | Batch tok/s | Steady Decode tok/s | Peak Steady | Per-Stream tok/s | TTFT p50 / p95 (s) | GPU0 / GPU1 W (mean) | Peak VRAM (GPU0 / 1) | Preempt / OOM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `strata-batch4-64k` | short (4k) | 1 | 92.63 | 114.16 | 115.85 | 114.06 | 2.08 / 2.08 | 67.7 / 87.4 W | `14,040 / 15,196 MiB` | 0 / 0 |
| `strata-batch4-64k` | short (4k) | 2 | 111.46 | **144.99** | 145.00 | **67.73** | 3.18 / 4.16 | 92.9 / 119.7 W | `14,048 / 15,204 MiB` | 0 / 0 |
| `strata-batch4-64k` | short (4k) | 4 | 151.25 | **234.98** | 235.12 | **50.06** | 5.23 / 8.01 | 100.9 / 124.3 W | `14,056 / 15,212 MiB` | 0 / 0 |
| `strata-batch8-32k` | short (4k) | 1 | 98.24 | 117.51 | 119.67 | 117.39 | 1.71 / 1.71 | 69.8 / 90.7 W | `14,484 / 14,948 MiB` | 0 / 0 |
| `strata-batch8-32k` | short (4k) | 4 | 168.73 | **235.01** | 235.09 | **51.41** | 4.33 / 6.61 | 101.6 / 125.2 W | `14,500 / 14,964 MiB` | 0 / 0 |
| `strata-batch8-32k` | short (4k) | **8** | **225.82** | **359.12** | **359.67** | **35.84** | 7.67 / 12.91 | 115.0 / 135.8 W | `14,526 / 14,988 MiB` | 0 / 0 |

---

### 3. `sglang-131k-nvfp4-s32` *(All-Time Peak Aggregate Throughput Champion — `588.63 tok/s`, Pure BF16 KV)*

Runs `RadixArk/Qwen4-35B-A3B-NVFP4` on SGLang PR #55182 + our 3 minimal SM89 patches (`--tp 2`, NO `--ep 2`, `--kv-cache-dtype auto`, `--mamba-ssm-dtype bfloat16`, `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=0`, `SGLANG_QSA_TRITON_PACKED=1`). Sets a new all-time BF16-KV aggregate throughput record on `2× RTX 4060 Ti 16GB` (**+67.8%** over `Inkling-2-Mini-Prime`'s `350.77 tok/s`).

| Profile | Workload | Streams | Batch tok/s | Steady Decode tok/s | Peak Steady | Per-Stream tok/s | TTFT p50 / p95 (s) | Accept Len | GPU0 / GPU1 W (mean) | Peak VRAM (GPU0 / 1) | Preempt / OOM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sglang-131k-nvfp4-s32`** | short (4k) | 1 | 57.83 | 63.34 | 63.37 | 63.28 | **1.54 / 1.54** | — | 88.7 / 89.7 W | `15,802 / 15,818 MiB` | 0 / 0 |
| **`sglang-131k-nvfp4-s32`** | short (4k) | 16 | 267.30 | **437.91** | 438.13 | 21.16 | 12.92 / 22.96 | — | 88.3 / 89.8 W | `15,802 / 15,818 MiB` | 0 / 0 |
| **`sglang-131k-nvfp4-s32`** | short (4k) | 24 | 296.66 | **523.04** | 523.73 | 16.01 | 18.92 / 34.41 | — | 89.7 / 91.4 W | `15,826 / 15,842 MiB` | 0 / 0 |
| **`sglang-131k-nvfp4-s32`** | short (4k) | **32** | **316.37** | **588.63** | **588.80** | 13.01 | 24.92 / 45.87 | — | 88.8 / 90.6 W | `15,860 / 15,875 MiB` | 0 / 0 |
| `sglang-nvfp4-tp2` (FP32 Mamba) | short (4k) | 2 / 4 / 8 | 93.0 / 142.5 / 198.9 | 108.2 / 179.9 / 280.0 | 281.2 | 52.2 / 41.3 / 29.9 | 2.40 / 3.95 / 6.94 | — | 86.2–86.5 / 85.3–88.7 W | `15,228 / 15,244 MiB` | 0 / 0 |
| `sglang-nvfp4-tp2` (FP32 Mamba) | long (95k) | 1 | 3.29 | 60.98 | 61.02 | 60.50 | 36.59 / 36.59 | — | 91.5 / 93.0 W | `15,230 / 15,246 MiB` | 0 / 0 |
| `sglang-nvfp4-dflash2-cg` | short (4k) | 1 | 76.09 | **85.97** | **94.13** *(c=2 wave)* | 85.89 | 1.55 / 1.55 | **2.85** | 81.4 / 80.9 W | `15,712 / 15,728 MiB` | 0 / 0 |
| `sglang-nvfp4-mtp3` (`eagle_v2` patch) | short (4k) | 1 / 2 | 65.8 / 96.2 | 74.35 / **117.57** | 75.8 / 119.9 | 74.3 / 56.4 | 1.78 / 2.87 | 2.36 / 2.17 | 86.0–87.0 / 83.4–85.2 W | `15,444 / 15,460 MiB` | 0 / 0 |

**SGLang Ablations Verified on 2× RTX 4060 Ti (SM89, Pure BF16 KV):**
- **Pure `--tp 2` vs `--tp 2 --ep 2`:** Pure `--tp 2` beats `--ep 2` across all concurrencies (`+6.4%` at `c=1`: `63.34` vs `59.52`; `+4.4%` at `c=16`: `437.91` vs `419.58`; `+3.4%` at `c=32`: `588.63` vs `569.03`). Sharding `moe_intermediate_size=512` cleanly `256+256` avoids expert routing imbalance across 2 ranks.
- **`--mamba-ssm-dtype bfloat16` vs FP32 Mamba:** Halves GDN recurrent state VRAM (`30.7 -> 15.35 MB/req`) AND speeds up decode by **`+5.3–5.8%`** (`c=16`: `415.79 -> 437.91`, `c=24`: `494.89 -> 523.04`) while keeping KV cache 100% pure BF16.
- **Why NVFP4 single-stream trails Strata GGUF:** `RadixArk/Qwen4-35B-A3B-NVFP4` quantizes routed MoE experts to W4A4 (`16.88 GiB`) while leaving dense/GDN/QSA/shared/embed/lm_head (~`5.2 GiB`) and visual weights in BF16 (`12.22 GB/card` loaded), roughly doubling active bytes read per `c=1` token compared to `UD-IQ4_XS`.

---

### 4. `llama.cpp` `b12977` / `b12992` *(Cross-Engine Reference, 262K Pure F16 KV)*

Evaluated `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, `-ot per_layer_token_embd=CPU`, `-ctk f16 -ctv f16`, `262,144` ctx) across both stock CUDA 13.5 (`b12977`) and a custom SM89 source build with `-DGGML_CUDA_NCCL=ON` (`b12992`), testing `--split-mode tensor`, `--split-mode layer`, native `draft-mtp`, and converted `RadixArk/Qwen4-35B-A3B-Dflash2` (`Q8_0` GGUF, `--spec-type draft-dflash2`).

| Configuration | Workload | Streams | Batch tok/s | Steady Decode tok/s | Peak Steady | TTFT p50 (s) | GPU0 / GPU1 W (mean) | Peak VRAM (GPU0 / 1) | Preempt / OOM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b12977` `--split-mode tensor` + MTP3 | short (4k) | 1 | 66.64 | **83.52** | 84.50 | 3.10 | 88.6 / 87.7 W | `15,282 / 15,298 MiB` | 0 / 0 |
| `b12977` `--split-mode tensor` + MTP3 | long (95k) | 1 | 12.59 | **70.35** | 70.57 | 66.75 | 89.7 / 90.4 W | `15,282 / 15,298 MiB` | 0 / 0 |
| `b12977` `--split-mode layer` + MTP3 | short (4k) | 1 | 68.29 | 77.64 | 79.86 | **1.80** | 52.4 / 88.4 W | `13,594 / 14,496 MiB` | 0 / 0 |
| `b12977` `--split-mode layer` + MTP3 | long (95k) | 1 | 19.30 | 69.25 | 69.92 | **38.29** | 51.5 / 87.7 W | `13,594 / 14,500 MiB` | 0 / 0 |
| `b12992` NCCL `--split-mode tensor` + MTP2 | smoke | 1 | — | 83.67 | 83.67 | — | — | `15,148 / 15,164 MiB` | 0 / 0 |
| `b12992` `--split-mode layer` + `draft-dflash2` (`Q8_0`) | smoke | 1 | — | 70.37 | 70.37 | — | — | `13,528 / 13,998 MiB` | 0 / 0 |

*(Note: compiling `llama.cpp` with `-DGGML_CUDA_NCCL=ON` matched non-NCCL `split-mode tensor` within noise — `83.67` vs `83.52` tok/s — confirming that `llama.cpp` is kernel-launch/compute-bound on Qwen4's 40 hybrid GDN/QSA+PLE layers rather than AllReduce-bound.)*

---

## End-to-End Agentic Session Telemetry (`omp` + `reasoning_effort=high`, `262K` Pure FP16 KV)

Verified live multi-turn tool-calling + thinking (`reasoning_content` + streaming `tool_calls`) session against `strata-262k-mtp-pipe2` via `omp` (`maxTokens: 65536`, `effort: high`):
- **Prefix cache reuse:** `99.4% – 99.8%` reuse up to `146,523` tokens (`51,509 / 51,616` tokens reused in `256 ms`; `143,229 / 146,523` tokens reused in `1.68 s`; `106,296`-token host-RAM conversation cache restore in `651 ms`).
- **Sustained long-context agentic decode:** `102.1 tok/s` sustained over a continuous `33,992`-token turn (`51k -> 85k` ctx), `124.0 tok/s` over `12,889` tokens (`106k -> 119k` ctx), and **`205.4 tok/s`** over `7,628` code-editing tokens at `146,523` tokens (`93.0%` suffix-draft acceptance, `4,974 / 5,350`).
- **Peak VRAM throughout 146K agentic session:** `13,880 / 14,848 MiB` (`2,500 / 1,532 MiB` free headroom, `0` preemptions, `0` OOM).
