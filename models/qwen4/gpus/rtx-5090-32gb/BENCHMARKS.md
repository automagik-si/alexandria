# Benchmarks: Qwen4-35B-A3B on 1× NVIDIA GeForce RTX 5090 32GB (SM120)

> **Machine-Readable Catalog:** [`recipes.json`](../../../../recipes.json) · **Economics Feed:** [`gpu-economics.json`](../../../../gpu-economics.json)  
> **Multi-GPU Ranking:** [`MULTI-GPU-RANKING.md`](../../MULTI-GPU-RANKING.md)

## Hardware & Environment
- **GPU:** `1× NVIDIA GeForce RTX 5090` (`32,607 MiB` GDDR7, Compute Capability `12.0` / SM120, `575 W` TDP, `15.8 W` idle)
- **Measured Rental Rate (`2026-12-05`):** `$0.567/h` GPU base on Vast.ai (live market floor `$0.467/h`)
- **Engines Tested:** `Strata v0.2.28` (`build-w24`, `UD-IQ4_XS` + `Q4_0` MTP, `STRATA_PIPED_MTP=0`), `SGLang 1.0 + PR #55182` (Native SM120 NVFP4, `--mem-fraction-static 0.88`, `--disable-prefill-cuda-graph`), and `tqLLM 2.0.0` (`tqserve`)

---

## 1. Strata `v0.2.28` (`build-w24`, `STRATA_PIPED_MTP=0`) — Fastest Interactive Solo & `c=1..6` Swarm on Earth

| Engine & Workload | Concurrency | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | Avg / Peak GPU W | Peak VRAM | Temp | Saturated `$/1M` (`$0.567/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Strata `7.3K` Prefill** | 1 | `1.053` TTFT | **`6,893.9 tok/s`** | — | — | `25,594 MiB` | — | — | — |
| **Strata `c=1` JSON (`t=0.0`)** | 1 | `0.96` | **`532.3`** | **`567.5`** | `413.1 / 417.6 W` | `25,594 MiB` | `45 °C` | `$0.2959` | `215.6 Wh` |
| **Strata `c=1` Code (`t=1.0`, `high`)** | 1 | `1.37` | **`373.5`** | **`391.3`** | `253.6 / 406.1 W` | `25,594 MiB` | `43 °C` | `$0.4216` | `188.6 Wh` |
| **Strata `c=6` Swarm (`t=1.0`, `high`)** | **6** | **`4.62`** | **`664.7`** | **`117.7`** | `371.4 / 395.4 W` | `25,676 MiB` | `45 °C` | **`$0.2369`** | **`155.2 Wh`** |
| **Strata `c=12` (`t=1.0`, `high`)** | 12 | `10.87` | `565.4` | `49.5` | `333.3 / 342.4 W` | `26,086 MiB` | `47 °C` | `$0.2785` | `163.7 Wh` |
| **Strata `c=24` (`t=1.0`, `high`)** | 24 | `20.61` | `596.2` | `26.1` | `362.7 / 371.7 W` | `26,554 MiB` | `53 °C` | `$0.2642` | `169.0 Wh` |
| **`tqLLM 2.0.0` `c=1` JSON (`t=0.0`)** | 1 | `2.00` | `256.1` | `271.8` | `208.7 / 269.4 W` | `22,104 MiB` | `46 °C` | `$0.6151` | `226.4 Wh` |
| **`tqLLM 2.0.0` `c=1` Code (`t=1.0`)** | 1 | `4.51` | `113.5` | `116.3` | `190.8 / 269.4 W` | `22,104 MiB` | `46 °C` | `$1.3875` | `466.9 Wh` |

---

## 2. SGLang 1.0 Native SM120 NVFP4 (`c=1..64` — `2×` Batch Throughput Over Strata)

> **Critical 32 GB Flag:** Pass `--disable-prefill-cuda-graph` with `--mem-fraction-static 0.88` (at `0.90` with prefill graphs enabled, capture OOMs by `128 MiB`). With `23.4 GiB` NVFP4 weights, 32 GB leaves ~`5 GiB` for ~10–12 active Mamba slots (queuing cleanly at `c=16..64`).

| Wave | Concurrency | Total Out Tokens | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | MTok / hr | Avg / Peak GPU W | Peak VRAM | Temp | Saturated `$/1M` (`$0.567/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prefill `7.3K`** | 1 | `7,281` in | `1.551` TTFT | `4,694.9 tok/s` | — | — | — | `30,188 MiB` | — | — | — |
| `c=1` *(decode)* | 1 | 512 | *(cold JIT)* | — | `189.2` | — | `367.1 W` pk | `30,188 MiB` | `43 °C` | — | — |
| **`c=16`** | 16 | 8,192 | `7.93` | **`1,033.5`** | `135.8` | `3.72` | `387.1 / 407.5 W` | `30,190 MiB` | `47 °C` | `$0.1524` | `104.0 Wh` |
| **`c=32`** | 32 | 16,384 | `14.63` | **`1,119.8`** | `137.7` | `4.03` | `396.8 / 417.0 W` | `30,190 MiB` | `51 °C` | `$0.1406` | `98.4 Wh` |
| **`c=64`** | **64** | **32,768** | **`26.40`** | **`1,241.4`** | **`136.8`** *(queued)* | **`4.47`** | **`409.1 / 423.0 W`** | `30,190 MiB` | `56 °C` | **`$0.1269`** *(`$0.104` @ `$0.467/h`)* | **`91.5 Wh`** |
