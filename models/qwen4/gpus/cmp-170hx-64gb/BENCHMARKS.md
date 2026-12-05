# Benchmarks: Qwen4-35B-A3B on 1× NVIDIA CMP 170HX 64GB HBM2e (Ampere SM80)

> **Machine-Readable Catalog:** [`recipes.json`](../../../../recipes.json) · **Economics Feed:** [`gpu-economics.json`](../../../../gpu-economics.json)  
> **Multi-GPU Ranking:** [`MULTI-GPU-RANKING.md`](../../MULTI-GPU-RANKING.md)

## Silicon Inspection & Hardware Limits (`cudaDeviceGetAttribute`)
- **GPU:** `1× NVIDIA CMP 170HX 64GB` (custom 64 GB GA100 mining SKU — **4× 16 GB HBM2e stacks = 64 GB physical ceiling; no 80 GB version exists**)
- **Compute:** Ampere `SM 8.0`, **`70 SMs`** (vs A100's 108), `32 MiB` L2, `1,410 MHz` core, `1,728 MHz` memory on `4096-bit` bus (**`1,525 GB/s` real HBM2e bandwidth**), `180–250 W` TDP, `~40 W` idle, `PCIe Gen 2 x16` (`6.3 GB/s`), `ECC=0`, **no native FP8 or NVFP4 Tensor Cores**
- **Measured Rental Rate (`2026-12-05`):** `$0.431/h` per GPU in 4× cluster on Vast.ai (live 1× floor `$0.373/h`)
- **Best Multi-GPU Topology:** Run **1 independent model per GPU** (zero PCIe Gen2 penalty) behind a cache-aware router (`sgl-model-gateway --policy cache_aware`) rather than TP/PP across PCIe Gen2! Always set **`STRATA_PIPED_MTP=0`** on single-GPU Strata (`+16%` faster `c=1`: `147.7 → 171.0 tok/s`).

---

## Multi-Engine Matrix (`1× CMP 170HX 64GB HBM2e`)

| Engine & Profile | Weights / KV | Slots × Context | Concurrency | Aggregate E2E tok/s | Per-Stream Decode tok/s | `7.3K` Prefill | Avg / Peak GPU W | Peak VRAM | Saturated `$/1M` (`$0.431/h`) | Energy (`Wh/1M`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SGLang 1.0 SM80 Marlin** *(our 12-line FP8 PLE patch!)* | `NVFP4` (Marlin W4A16) / **Pure BF16 KV (`859K`)** | **`98` Mamba slots × `131K`** | `c=16` / `c=32` / **`c=64`** / `c=128` | `1,062.3` / `1,782.4` / **`2,669.1`** / `2,568.7` | `73.6` / `58.5` / **`44.1`** / `38.8` *(`111.9` `c=1`)* | `2,146 tok/s` | `217.6` / `238.3` / **`244.6 W`** (`56 °C`) | `60.4 GiB` | **`$0.0448`** *(`$0.0388` @ `$0.373/h`!!)* | **`25.5 Wh`** |
| **Strata `6×131K` Pure FP16 KV** | `UD-IQ4_XS` / **FP16** | `6 × 131K` (`786K`) | `c=1` / `c=6` | `156.8` / `241.7` | **`175.0`** *(`205.5` JSON)* / `43.9` | `1,777 tok/s` | `187.7` / `182.6 W` | `45.6 GiB` | `$0.495` | `209.9 Wh` |
| **Strata `w24` `24×16K` Q4 KV** | `UD-IQ4_XS` / `Q4_0` | `24 × 16K` (`393K`) | `c=1` / `c=6` / `c=24` | `159.5` / `330.7` / `349.3` *(pk `360.7`)* | `169.6` / `59.1` / `15.8` | `2,433 tok/s` | `183.5` / `203.7` / `200.0 W` | `29.9 GiB` | `$0.342` | `159.0 Wh` |
| **Strata `w24` `12×131K` Mega-KV** | `UD-IQ4_XS` / `Q4_0` | **`12 × 131K` (`1.57M`!)** | `c=1` / `c=12` | — / `346.5` | `165.0` / `~29` | — | `~200 W` | `36.5 GiB` | `$0.345` | `~160 Wh` |
| **Strata `Q8_0` 8-bit Lossless** | **`Q8_0`** / `INT8` | `4 × 131K` (`524K`) | `c=1` Code / JSON | — | **`119.2`** / **`151.3`** | — | `~190 W` | `45.8 GiB` | — | — |
| **`tqLLM 2.0.0` Native Vision** | `UD-IQ4_XS` + `mmproj-BF16` | `64K` + PNG Vision | `c=1` Code / JSON / PNG | — | `106.1` / `155.4` / `149.3` *(`0.24s` TTFT!)* | — | — | `22.5 GiB` | — | — |
| **`llama.cpp` Native Vision** | `UD-IQ4_XS` + `mmproj-BF16` | `262K` Pure F16 KV | `c=1` Code / PNG | — | `87.3–87.9` *(`1.63s` PNG TTFT)* | — | — | `28.0 GiB` | — | — |

---

## SM80 SGLang Breakthrough & Verdict
- **Why stock SGLang failed on SM80:** SGLang PR #55182's PLE embedding gather kernel (`qwen4_exp.py`) cast host-pinned FP8 pointers to `tl.float8e4nv`, which fails Triton compilation on Ampere SM80 (`type fp8e4nv not supported in this architecture`).
- **Our 12-line SM80 fix ([`patches/sglang-sm89/apply_patches.py`](../../patches/sglang-sm89/apply_patches.py)):** Decodes `float8_e4m3fn` bit-exact via `uint8 -> fp32` bit-math inside Triton (`TRITON_NO_PDL=1 SGLANG_QSA_TRITON_PACKED=1 SGLANG_ENABLE_JIT_DEEPGEMM=0 --kv-cache-dtype bfloat16 --mamba-ssm-dtype bfloat16 --mem-fraction-static 0.88 --disable-prefill-cuda-graph`). Verified 100% coherent on Python code generation & arithmetic.
- **Economics Verdict:** With our SM80 patch, **`1× CMP 170HX 64GB`** jumps **`7.64×`** over Strata (`349 → 2,669.1 tok/s` @ `c=64`, **`44.1 tok/s` per stream**, **Pure BF16 KV `859K`**) and becomes the **#1 cheapest `$/1M` Open-Token GPU measured on Vast.ai (`$0.0448/1M` at `$0.431/h`; `$0.0388/1M` at `$0.373/h` floor!)**, beating `RTX PRO 6000 Max-Q 96GB` by 30% on Vast.ai `$/1M`! Trade-offs vs `PRO 6000 96GB`: `5×` slower prefill (`2,146` vs `10,647 tok/s`), `2×` slower solo `c=1` (`112–175` vs `340–481 tok/s`), and `25.5` vs `14.5 Wh/1M`.
