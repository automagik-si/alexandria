# Benchmarks: Qwen4-35B-A3B on 1× NVIDIA GeForce RTX 4090 48GB (Ada SM89, Modded VRAM)

> **Machine-Readable Catalog:** [`recipes.json`](../../../../recipes.json) · **Economics Feed:** [`gpu-economics.json`](../../../../gpu-economics.json)  
> **Multi-GPU Ranking:** [`MULTI-GPU-RANKING.md`](../../MULTI-GPU-RANKING.md)

## Hardware & Environment
- **GPU:** `1× NVIDIA GeForce RTX 4090 48GB` (`49,140 MiB` GDDR6X aftermarket VRAM mod, Compute Capability `8.9` / Ada SM89, `300 W` power limit, `24.8 W` idle, driver `595.91.07`)
- **Measured Rental Rate (`2026-12-05`):** `$0.481/h` GPU base on Vast.ai (live market floor `$0.401/h`)
- **Engines Tested:** `Strata v0.2.28` (`build-w24`, `UD-IQ4_XS` + `Q4_0` MTP, `STRATA_PIPED_MTP=0`) and `tqLLM 2.0.0` (`tqserve`, `UD-IQ4_XS`)

---

## Measured Throughput & Power Matrix (`Strata v0.2.28` + `tqLLM 2.0.0`)

| Engine & Workload | Concurrency | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | Avg / Peak GPU W | Peak VRAM | Temp | Saturated `$/1M` (`$0.481/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Strata `7.3K` Prefill** | 1 | `1.419` TTFT | **`5,131.8 tok/s`** | — | — | `25,466 MiB` | — | — | — |
| **Strata `c=1` JSON (`t=0.0`)** | 1 | `1.49` | **`344.1`** | **`375.0`** | `268.5 / 297.9 W` | `25,468 MiB` | `48 °C` | `$0.3883` | `216.7 Wh` |
| **Strata `c=1` Code (`t=1.0`, `high`)** | 1 | `1.99` | **`257.8`** | **`276.9`** | `200.4 / 299.6 W` | `25,466 MiB` | `46 °C` | `$0.5183` | `216.0 Wh` |
| **Strata `c=6` Swarm (`t=1.0`, `high`)** | 6 | `6.60` | **`465.6`** | **`84.6`** | `268.8 / 297.8 W` | `25,778 MiB` | `50 °C` | `$0.2870` | `160.4 Wh` |
| **Strata `c=12` (`t=1.0`, `high`)** | 12 | `12.42` | `494.7` | `44.8` | `252.0 / 274.6 W` | `26,394 MiB` | `53 °C` | `$0.2701` | `141.5 Wh` |
| **Strata `c=24` (`t=1.0`, `high`)** | **24** | **`21.90`** | **`561.1`** | `25.2` | **`275.0 / 292.6 W`** | `27,610 MiB` | `57 °C` | **`$0.2381`** *(`$0.199` @ `$0.401/h`)* | **`136.2 Wh`** |
| **`tqLLM 2.0.0` `c=1` JSON (`t=0.0`)** | 1 | `1.62` | **`315.3`** | **`347.8`** | `165.1 / 243.7 W` | `21,990 MiB` | `49 °C` | `$0.4238` | `145.5 Wh` |
| **`tqLLM 2.0.0` `c=1` Code (`t=1.0`)** | 1 | `4.12` | `124.4` | `128.7` | `190.5 / 270.7 W` | `21,990 MiB` | `49 °C` | `$1.0744` | `425.5 Wh` |

> **Deployment Note:** Modded `RTX 4090 48GB` cards occasionally fail `cuInit` (`CUDA_ERROR_NO_DEVICE`) on misconfigured host drivers (`615.x`); verify `cuInit(0) == 0` before committing long-running leases. On healthy hosts (`595.91+`), the 48 GB VRAM comfortably fits `100%` of experts plus large FP16/INT8/Q4 KV pools on one card with zero multi-GPU PCIe overhead.
