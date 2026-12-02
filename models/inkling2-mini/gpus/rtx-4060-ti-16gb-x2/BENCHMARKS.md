# Benchmarks: 2× NVIDIA GeForce RTX 4060 Ti 16GB (Ada SM89)

## Hardware & Software
- **GPUs:** 2× NVIDIA GeForce RTX 4060 Ti 16GB (AD106, SM 8.9, 34 SMs, 288 GB/s GDDR6, 165 W TDP each; allocatable `15,999 / 15,996 MiB`)
- **PCIe / P2P:** Card 0 on PCIe Gen 3 x4 (chipset PHB), Card 1 on PCIe Gen 4 x8 (CPU); **no P2P** (`PYNCCL` collectives)
- **Driver / CUDA / vLLM:** NVIDIA `620.70.06`, CUDA `13.2.2`, vLLM `0.34.1rc1.dev230+g54b5e7fa6`, torch `2.14.0+cu132`, triton `3.8.0`, flashinfer `0.7.4`, NCCL `2.30.7`
- **Model:** `thinkingmachines/Inkling-2-Mini` NVFP4/MXFP8 checkpoint, **BF16 KV (`kv_cache_dtype=auto`, zero KV quantization)**
- **Workload:** 16 distinct 4,000-token realistic coding prompts (`short`) + 2 distinct 95,000-token coding prompts (`long`), `1,024` output tokens, `temperature=1.0`, `reasoning_effort=high`, fresh `cache_salt` per request, 3 repeats, `<= 200 ms` `nvidia-smi` sampling.

## Capacity & Admission Proofs

| Profile | `MAX_LEN` | `MAX_SEQS` | `KV_BYTES` | Startup KV Line | Full Admission Request | Peak VRAM (GPU 0 / 1) | Headroom (bar >= 150 MiB) |
|---|---:|---:|---:|---|---|---:|---:|
| **`200k-dspark-s16-dynspec`** | 200,000 | 16 | `4,320,000,000` | `200,547 tokens (1.00x)` | `199,936` tokens PASS (6/6) | `15,434 / 15,450 MiB` | **`565 / 546 MiB`** |
| **`262k-dspark-s8-dynspec`** *(default)* | 262,144 | 8 | `5,250,000,000` | `262,438 tokens (1.00x)` | `262,080` tokens PASS (6/6) | `15,800 / 15,816 MiB` | **`199 / 180 MiB`** |
| `200k-dspark-s16-b2048` | 200,000 | 16 | `4,320,000,000` | `200,547 tokens (1.00x)` | `199,936` tokens PASS (6/6) | `15,828 / 15,844 MiB` | **`171 / 152 MiB`** |
| `200k-dspark-s16` | 200,000 | 16 | `4,110,000,000` | `200,575 tokens (1.00x)` | `199,936` tokens PASS (6/6) | `15,300 / 15,316 MiB` | **`699 / 680 MiB`** |
| `262k-dspark-s4` | 262,144 | 4 | `5,250,000,000` | `262,438 tokens (1.00x)` | `262,080` tokens PASS | `15,708 / 15,724 MiB` | **`291 / 272 MiB`** |
| `262k-nospec-s16` | 262,144 | 16 | `5,600,000,000` | `277,692 tokens (1.06x)` | `262,080` tokens PASS | `15,334 / 15,350 MiB` | **`665 / 646 MiB`** |

## Throughput & Power Matrix

### `200k-dspark-s16-dynspec` (Peak 16-Stream Throughput Record)

Trims unused decode/prefill CUDA graphs (`128/64`), enables Ada 2-stage `_k_group_kernel` (`LMARK_SM89_ADA_STAGES=1`), and schedules dynamic DSpark speculation (`[[1,4,7],[5,8,5],[9,16,3]]`), cutting 16-stream PCIe AllReduce payload in half (`M=128 -> M=64`, `35.1 ms -> 19.3 ms/step`).

**Official Base (`thinkingmachines/Inkling-2-Mini`):**

| Workload | Streams | Batch tok/s | Steady decode tok/s | Per-stream tok/s | TTFT p50 / p95 (s) | DSpark Accept | GPU0 / GPU1 Steady W (mean) | Preempt / OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short (4k) | 1 | 74.36 | **86.41** | 86.32 | 1.92 / 1.92 | 34.0% | 82.9 / 83.2 W | 0 / 0 |
| short (4k) | 4 | 127.06 | 177.25 | 41.56 | 5.67 / 7.45 | 33.0% | 86.0 / 86.1 W | 0 / 0 |
| short (4k) | 8 | 165.34 | **256.48** | 28.26 | 9.54 / 14.98 | 41.0% | 85.6 / 86.4 W | 0 / 0 |
| short (4k) | 16 | **201.68** | **334.05** | 16.99 | 17.26 / 30.18 | 52.0% | 84.2 / 86.2 W | 0 / 0 |
| long (95k) | 1 | 16.38 | **85.51** | 85.42 | **50.43** / 50.43 | 41.0% | 89.6 / 92.0 W | 0 / 0 |

**`nokeepai/Inkling-2-Mini-Prime` (Drop-In NVFP4 + DSpark — New All-Time BF16-KV Peak Record):**

| Workload | Streams | Batch tok/s | Steady decode tok/s | Per-stream tok/s | TTFT p50 / p95 (s) | DSpark Accept | GPU0 / GPU1 Steady W (mean) | Preempt / OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short (4k) | 1 | 89.84 | **108.44** | 108.33 | 1.91 / 1.91 | 47.0% | 85.4 / 86.9 W | 0 / 0 |
| short (4k) | 4 | 140.31 | **227.00** | 56.53 | 5.74 / 7.54 | 46.0% | 86.2 / 87.4 W | 0 / 0 |
| short (4k) | 8 | 148.84 | **292.36** | 30.94 | 9.66 / 15.14 | 48.0% | 85.2 / 86.5 W | 0 / 0 |
| short (4k) | 16 | 183.79 | **350.77** | 17.66 | 17.45 / 30.48 | 53.0% | 83.7 / 85.6 W | 0 / 0 |
| long (95k) | 1 | 15.27 | 63.09 | 63.03 | 50.84 / 50.84 | 27.0% | 88.0 / 91.3 W | 0 / 0 |

*(Full community variant comparison — including `Inkling-2-Mini-Prime` `315.01 tok/s` @ 8s on `262k` and `OpenUncensored/Inkling-2-Mini-Uncensored` `263.88 tok/s` / `40/40` coding pass rate — is in [VARIANTS.md](../../VARIANTS.md).)*

### `262k-dspark-s8-dynspec` (Default — Full 262k, Zero Extra Compactions)

Trims unused CUDA graphs (`48/48`) to reclaim ~250–400 MiB/card, doubling full-262k DSpark concurrency from `MAX_SEQS=4` to **`MAX_SEQS=8`** while keeping `199 / 180 MiB` admission headroom on `262,080` tokens.

| Workload | Streams | Batch tok/s | Steady decode tok/s | Per-stream tok/s | TTFT p50 / p95 (s) | DSpark Accept | GPU0 / GPU1 Steady W (mean) | Preempt / OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short (4k) | 1 | 73.47 | **85.37** | 85.28 | 1.94 / 1.94 | 33.0% | 86.3 / 88.2 W | 0 / 0 |
| short (4k) | 4 | 126.63 | 170.17 | 39.95 | 5.39 / 7.66 | 31.0% | 87.6 / 88.8 W | 0 / 0 |
| short (4k) | 8 | **171.81** | **263.48** | 28.24 | 9.42 / 15.63 | 42.0% | 86.4 / 87.7 W | 0 / 0 |
| long (95k) | 1 | 15.63 | **74.56** *(83.6 peak)* | 74.48 | 51.63 / 51.63 | 35.0% | 88.5 / 91.8 W | 0 / 0 |

### `200k-dspark-s16` (Baseline C200, 3 Repeats)

| Workload | Streams | Batch tok/s | Steady decode tok/s | Per-stream tok/s | TTFT p50 / p95 (s) | DSpark Accept | GPU0 / GPU1 Steady W (mean) | Batch Peak W | Preempt / OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short (4k) | 1 | 73.80 | 85.79 | 85.71 | 1.92 / 1.92 | 33.0% | 86.1 / 87.5 W | 90.3 / 93.2 W | 0 / 0 |
| short (4k) | 2 | 96.78 | 119.59 | 58.39 | 3.11 / 3.77 | 31.0% | 86.9 / 88.1 W | 89.7 / 92.6 W | 0 / 0 |
| short (4k) | 4 | 123.90 | 166.15 | 38.79 | 5.34 / 7.60 | 29.0% | 87.4 / 88.6 W | 90.2 / 92.7 W | 0 / 0 |
| short (4k) | 8 | 157.60 | **236.60** | 26.27 | 9.35 / 15.80 | 32.0% | 85.9 / 87.3 W | 90.4 / 93.0 W | 0 / 0 |
| short (4k) | 16 | **183.46** | **284.97** | 15.38 | 17.99 / 33.23 | 30.0% | 82.1 / 84.5 W | 90.2 / 92.8 W | 0 / 0 |
| long (95k) | 1 | 15.56 | **71.02** | 70.95 | 51.26 / 51.26 | 31.0% | 88.7 / 91.7 W | 102.0 / 104.9 W | 0 / 0 |
| long (95k) | 2 | 16.68 | **98.78** | 35.15 | 77.93 / 101.53 | 33.0% | 91.1 / 93.8 W | 102.5 / 104.4 W | 0 / 0 |

### `262k-dspark-s4`

| Workload | Streams | Batch tok/s | Steady decode tok/s | Per-stream tok/s | TTFT p50 / p95 (s) | DSpark Accept | GPU0 / GPU1 Steady W (mean) | Batch Peak W | Preempt / OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short (4k) | 1 | 73.63 | 85.83 | 85.75 | 1.94 / 1.94 | 33.0% | 84.3 / 85.7 W | 85.8 / 88.4 W | 0 / 0 |
| short (4k) | 2 | 96.58 | 119.71 | 58.41 | 3.15 / 3.82 | 31.0% | 86.9 / 87.9 W | 89.0 / 90.6 W | 0 / 0 |
| short (4k) | 4 | 125.65 | **174.97** | 40.25 | 5.41 / 7.69 | 31.0% | 87.7 / 89.0 W | 89.5 / 92.1 W | 0 / 0 |
| short (4k) | 8 (queued) | 128.38 | - (2 waves) | 38.25 | 19.20 / 39.95 | 31.0% | 87.8 / 89.9 W | 90.0 / 92.3 W | 0 / 0 |
| long (95k) | 1 | 15.55 | **73.13** | 73.06 | 51.86 / 51.86 | 34.0% | 88.5 / 91.9 W | 101.1 / 104.3 W | 0 / 0 |
| long (95k) | 2 | 16.65 | **106.41** | 37.05 | 79.07 / 102.86 | 36.0% | 90.9 / 94.0 W | 101.0 / 104.3 W | 0 / 0 |

### `262k-nospec-s16`

| Workload | Streams | Batch tok/s | Steady decode tok/s | Per-stream tok/s | TTFT p50 / p95 (s) | GPU0 / GPU1 Steady W (mean) | Batch Peak W | Preempt / OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short (4k) | 1 | 51.33 | 56.91 | 56.85 | 1.94 / 1.94 | 84.7 / 84.9 W | 84.6 / 85.8 W | 0 / 0 |
| short (4k) | 2 | 72.90 | 84.29 | 41.46 | 3.37 / 3.80 | 80.5 / 82.2 W | 91.1 / 91.1 W | 0 / 0 |
| short (4k) | 4 | 103.20 | 127.68 | 30.38 | 5.81 / 7.56 | 83.3 / 84.7 W | 89.2 / 92.0 W | 0 / 0 |
| short (4k) | 8 | 133.90 | 182.29 | 20.62 | 9.73 / 15.17 | 84.8 / 85.8 W | 89.0 / 92.4 W | 0 / 0 |
| short (4k) | 16 | **173.52** | **256.78** | 13.63 | 17.56 / 30.65 | 88.5 / 90.5 W | 89.7 / 93.2 W | 0 / 0 |
| long (95k) | 1 | 13.36 | 41.30 | 41.26 | 51.84 / 51.84 | 85.3 / 88.5 W | 101.2 / 104.4 W | 0 / 0 |
| long (95k) | 2 | 14.70 | 56.67 | 20.63 | 78.54 / 101.64 | 83.9 / 86.6 W | 101.5 / 103.9 W | 0 / 0 |

## SM89 Kernel & Scheduler Overlays (`plugins/sm89-opt`)
- **`200k-dspark-s16-b2048` (`LMARK_SM89_NO_TMA=1` + `BATCH=2048`, `KV_BYTES=4,320,000,000`, `683/664 MiB` startup headroom):** Prevents the latent Hopper TMA crash in `linear.py:165` on SM89 and achieves **`298.48 tok/s` steady decode median (peak `310.63 tok/s`)** / **`185.24 tok/s` batch** at 16 streams (`TTFT p50/p95: 17.28/31.30 s`), `86.66 tok/s` (`c=1` short), and `89.27 tok/s` at 95k (`TTFT 50.87 s`), 0 preemptions / 0 OOM.
- **`LMARK_SM89_LL_GEMM=1` (`ll_gemm_sm120` + `qkv_bmm` enabled on SM89):** Runs natively on Ada (`-4.9%` on plain `M=1`, `+2.9%` at `c=4`, `+3.6%` at 95k; on C200 DSpark `87.7` median / `91.2` peak at `c=1`, `285.6` / `291.1` peak at `c=16`, `77.3` at 95k).
- **`--async-scheduling` on C200 (`KV_BYTES=4,450,000,000`, `585/566 MiB` startup headroom):** Boots cleanly (`203,451 @ 1.02x`), parity with `no-async` (`85.1` / `285.5` / `70.5 tok/s`) because 38 ms DSpark steps already amortize host scheduling.

## Alternative Engines Evaluated on This Hardware (BF16 KV)
- **`ninfer-all` (SM89 native, `Inkling-2-Mini-UD-Q8_K_XL-ninfer-v3.ninfer`):** Boots cleanly in ~10 s, but `--tensor-parallel` only shards routed experts and places all BF16 attention + KV + `lm_head` on GPU 0 (15.6 GiB GPU 0 vs 8.0 GiB GPU 1; pipeline split unsupported on Inkling 2). Max BF16 context is `100k c=1`: `34.5` (`none`) / `52.0` (`dspark`) / `67.1` (`dflash2`, peak `77.6`) tok/s short and `37.6` tok/s at 95k (`8k c=4` with `dflash2` = `95.3` tok/s steady). GPU 0 draws `126–138 W`, GPU 1 `58–77 W`.
- **`SGLang` (`0.5.24.dev2291` with SM89 Marlin + Triton no-PDL patches):** Loads NVFP4 weights cleanly with `--disable-prefill-cuda-graph`, then fails CuTe DSL PTX assembly on SM89 (`sglang/kernels/ops/layernorm/inkling2_cute_utils.py:346`: `griddepcontrol` requires `sm_90+`).
