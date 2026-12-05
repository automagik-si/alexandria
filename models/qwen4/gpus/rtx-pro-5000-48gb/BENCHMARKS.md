# Benchmarks: Qwen4-35B-A3B on 1× NVIDIA RTX PRO 5000 Blackwell 48GB (SM120)

> **Machine-Readable Catalog:** [`recipes.json`](../../../../recipes.json) · **Economics Feed:** [`gpu-economics.json`](../../../../gpu-economics.json)  
> **Multi-GPU Ranking:** [`MULTI-GPU-RANKING.md`](../../MULTI-GPU-RANKING.md)

## Hardware & Environment
- **GPU:** `1× NVIDIA RTX PRO 5000 Blackwell` (`48,935 MiB` GDDR7 ECC, Compute Capability `12.0` / SM120, `300 W` TDP, `6.5 W` idle)
- **Measured Rental Rate (`2026-12-05`):** `$0.609/h` GPU base on Vast.ai (live floor `$0.607/h`)
- **Engines Tested:** `SGLang 1.0 + PR #55182` (Native SM120 NVFP4, FP8 KV, `977,792` KV tokens + `288` Mamba slots in `46.7 GiB` VRAM), `Strata v0.2.28` (`build-w24`, `UD-IQ4_XS` + `Q4_0` MTP, `STRATA_PIPED_MTP=0`), and `tqLLM 2.0.0` (`tqserve`, `UD-IQ4_XS`)

---

## 1. SGLang 1.0 Native SM120 NVFP4 (`c=1..64` — `c=16..64` Team Sweet Spot Champion)

| Wave | Concurrency | Total Out Tokens | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | MTok / hr | Avg / Peak GPU W | Peak VRAM | Temp | Saturated `$/1M` (`$0.609/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prefill `7.3K`** | 1 | `7,281` in | `1.966` TTFT | `3,703.5 tok/s` | — | — | — | `46,692 MiB` | — | — | — |
| `c=1` *(decode)* | 1 | 512 | *(cold JIT)* | — | `148.9` | — | `227.1 W` pk | `46,692 MiB` | `51 °C` | — | — |
| **`c=16`** | 16 | 8,192 | `6.17` | **`1,328.5`** | **`92.6`** | `4.78` | `237.3 / 267.0 W` | `46,692 MiB` | `49 °C` | **`$0.1273`** | `49.6 Wh` |
| **`c=32`** | **32** | **16,384** | **`7.30`** | **`2,245.3`** *(`2,416.9` dec)* | **`75.5`** | **`8.08`** | **`276.2 / 296.1 W`** | `46,692 MiB` | `54 °C` | **`$0.0753`** | **`34.2 Wh`** |
| **`c=64`** | 64 | 32,768 | `14.64` | **`2,237.8`** | **`65.2`** | `8.06` | `272.6 / 301.9 W` | `46,692 MiB` | `60 °C` | **`$0.0756`** | **`33.8 Wh`** |

> **Key Takeaway:** At half the rental price of `RTX PRO 6000 Max-Q 96GB` (`$0.609/h` vs `$1.221/h`), `RTX PRO 5000 48GB` hits full compute saturation at just `c=32` (`2,245.3 tok/s`, `75.5 tok/s` per stream, **`$0.0753/1M`**) — beating **both** `RTX 5090` (`$0.127/1M`) and `RTX PRO 6000` (`$0.127/1M` @ `c=32`, `$0.085/1M` @ `c=64`) across `c=16..64`.

---

## 2. Strata `v0.2.28` (`build-w24`, `STRATA_PIPED_MTP=0`) & `tqLLM 2.0.0`

| Engine & Workload | Concurrency | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | Avg / Peak GPU W | Peak VRAM | Temp | Saturated `$/1M` (`$0.609/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Strata `7.3K` Prefill** | 1 | `1.412` TTFT | **`5,156.9 tok/s`** | — | — | `25,614 MiB` | — | — | — |
| **Strata `c=1` JSON (`t=0.0`)** | 1 | `1.34` | **`381.5`** | **`413.2`** | `230.2 / 246.1 W` | `25,614 MiB` | `41 °C` | `$0.4434` | `167.6 Wh` |
| **Strata `c=1` Code (`t=1.0`, `high`)** | 1 | `1.77` | **`288.8`** | **`303.9`** | `170.6 / 252.6 W` | `25,614 MiB` | `40 °C` | `$0.5858` | `164.1 Wh` |
| **Strata `c=6` Swarm (`t=1.0`, `high`)** | 6 | `6.08` | **`505.2`** | **`91.5`** | `218.2 / 241.2 W` | `25,748 MiB` | `45 °C` | **`$0.3348`** | **`120.0 Wh`** |
| **Strata `c=12` (`t=1.0`, `high`)** | 12 | `13.71` | `448.0` | `40.0` | `201.6 / 215.3 W` | `26,124 MiB` | `50 °C` | `$0.3776` | `125.0 Wh` |
| **Strata `c=24` (`t=1.0`, `high`)** | 24 | `25.49` | `482.1` | `21.3` | `227.7 / 240.5 W` | `26,598 MiB` | `61 °C` | `$0.3509` | `131.2 Wh` |
| **`tqLLM 2.0.0` `c=1` JSON (`t=0.0`)** | 1 | `2.26` | `226.6` | `241.1` | `139.6 / 179.4 W` | `21,898 MiB` | `54 °C` | `$0.7464` | `171.1 Wh` |
| **`tqLLM 2.0.0` `c=1` Code (`t=1.0`)** | 1 | `4.49` | `113.9` | `117.1` | `134.4 / 173.7 W` | `21,898 MiB` | `55 °C` | `$1.4851` | `327.7 Wh` |
