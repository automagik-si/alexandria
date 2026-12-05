# Benchmarks: Qwen4-35B-A3B on 2× NVIDIA GeForce RTX 5070 Ti 16GB (SM120, No P2P)

> **Machine-Readable Catalog:** [`recipes.json`](../../../../recipes.json) · **Economics Feed:** [`gpu-economics.json`](../../../../gpu-economics.json)  
> **Multi-GPU Ranking:** [`MULTI-GPU-RANKING.md`](../../MULTI-GPU-RANKING.md)

## Hardware & Environment
- **GPUs:** `2× NVIDIA GeForce RTX 5070 Ti 16GB` (`16,303 MiB` GDDR7 each = `32 GiB` total, Compute Capability `12.0` / SM120, `280 W` TDP each, PCIe Gen 3 x16, **no P2P**, `31–33 W` idle combined)
- **Measured Rental Rate (`2026-12-05`):** `$0.363/h` GPU base on Vast.ai (live market floor `$0.320/h` = `$0.16/GPU`!)
- **Headline Finding:** On `2× 16 GB` PCIe Gen3 without P2P, **Strata `6×131K` Swarm (`--layer-split 22`, `564.4 tok/s`, `$0.179/1M`) beats SGLang `TP=2` NVFP4 (`493.4 tok/s`, `$0.204/1M`) on BOTH solo speed AND peak batch throughput!**

---

## 1. Strata `v0.2.28` (`build-w24`, `--layer-split 22`, `STRATA_PIPED_MTP=1`) — Winner for `2× 16 GB` Blackwell

> **Critical `2× 16 GB` Tuning Notes:**
> - Use **`--layer-split 22`** (not `20`) so GPU 0 (`15,074 MiB`) and GPU 1 (`14,878 MiB`, which also holds MTP + LM head) stay balanced with `>1.1 GiB` headroom on both cards.
> - Do not exceed `--parallel 24` when built with `-DSTRATA_VERIFY_MAX_T=24` (`--parallel 48` triggers `verify: batch rows out of range`).

| Profile & Workload | Concurrency | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | Avg / Peak GPU W | Peak VRAM (GPU0 / 1) | Temp | Saturated `$/1M` (`$0.363/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`6×131K` Prefill `7.3K`** | 1 | `2.176` TTFT | **`3,346.6 tok/s`** | — | — | `15,074 / 14,878 MiB` | — | — | — |
| **`6×131K` `c=1` JSON (`t=0.0`)** | 1 | `1.72` | **`296.8`** | **`327.0`** | `248.6 / 276.1 W` | `15,074 / 14,878 MiB` | `59 °C` | `$0.3397` | `232.6 Wh` |
| **`6×131K` `c=1` Code (`t=1.0`, `high`)** | 1 | `2.52` | **`202.9`** | **`220.1`** | `204.0 / 273.9 W` | `15,074 / 14,878 MiB` | `57 °C` | `$0.4970` | `279.3 Wh` |
| **`6×131K` `c=6` Swarm (`t=1.0`, `high`)** | **6** | **`5.44`** | **`564.4`** | **`109.7`** | **`326.0 / 419.5 W`** | `15,182 / 14,970 MiB` | `66 °C` | **`$0.1787`** *(`$0.157` @ `$0.32/h`)* | **`160.4 Wh`** |
| **`24×8K` `c=12` (`t=1.0`, `high`)** | 12 | `11.32` | `542.9` | `51.5` | `336.0 / 391.6 W` | `14,354 / 13,810 MiB` | `59 °C` | `$0.1857` | `171.9 Wh` |
| **`24×8K` `c=24` (`t=1.0`, `high`)** | 24 | `23.42` | `524.8` | `24.9` | `360.5 / 425.2 W` | `14,646 / 14,048 MiB` | `64 °C` | `$0.1921` | `190.8 Wh` |

---

## 2. SGLang 1.0 `TP=2` Native SM120 NVFP4 (`--disable-custom-all-reduce`, `--disable-prefill-cuda-graph`)

> **Why Strata beats SGLang here:** Without NVLink P2P, `TP=2` pays 80 PCIe Gen3 AllReduces per token (`--disable-custom-all-reduce` is mandatory to prevent P2P hang during FlashInfer autotune), and `2× 16 GB` leaves only ~5 simultaneous Mamba slots at `mem=0.88`.

| Wave | Concurrency | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | Avg / Peak GPU W | Peak VRAM (GPU0 / 1) | Saturated `$/1M` (`$0.363/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` *(decode)* | 1 | *(cold JIT)* | — | `129.1` | `293.3 W` pk | `15,324 / 15,324 MiB` | — | — |
| `c=16` | 16 | `21.58` | `379.6` | `107.8` | `275.7 / 307.8 W` | `15,324 / 15,324 MiB` | `$0.2656` | `201.8 Wh` |
| `c=32` | 32 | `36.52` | `448.7` | `107.7` | `286.0 / 307.4 W` | `15,326 / 15,326 MiB` | `$0.2247` | `177.1 Wh` |
| `c=64` | 64 | `66.41` | **`493.4`** | `107.0` *(queued)* | `292.6 / 305.8 W` | `15,326 / 15,326 MiB` | `$0.2044` | `164.7 Wh` |
