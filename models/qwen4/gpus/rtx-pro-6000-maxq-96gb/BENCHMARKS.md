# Benchmarks: Qwen4-35B-A3B on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q 96GB (SM120)

> **Machine-Readable Catalog:** [`recipes.json`](../../../../recipes.json) · **Economics Feed:** [`gpu-economics.json`](../../../../gpu-economics.json)  
> **Multi-GPU Ranking:** [`MULTI-GPU-RANKING.md`](../../MULTI-GPU-RANKING.md)

## Hardware & Environment
- **GPU:** `1× NVIDIA RTX PRO 6000 Blackwell Max-Q` (`97,887 MiB` GDDR7 ECC, Compute Capability `12.0` / SM120, `280 W` TDP, `10.1 W` idle)
- **Measured Rental Rate (`2026-12-05`):** `$1.221/h` GPU base on Vast.ai (live Vast.ai floor `$1.000/h`, RunPod Community `$0.89/h`)
- **Engines Tested:** `SGLang 1.0 + PR #55182` (Native SM120 NVFP4, FP8 KV, `3,288,384` KV tokens + `976` Mamba slots in `94.5 GiB` VRAM), `Strata v0.2.28` (`build-w24`, `UD-IQ4_XS` + `Q4_0` MTP, `STRATA_PIPED_MTP=0`), and `tqLLM 2.0.0` (`tqserve`, `UD-IQ4_XS`)
- **Workload:** Coding prompt (`temperature=1.0`, `reasoning_effort=high`, `512` output tokens/stream, cache-busting nonces) + JSON greedy (`temperature=0.0`) + `7,281`-token prefill TTFT + `200 ms` `nvidia-smi` power telemetry

---

## 1. SGLang 1.0 Native SM120 NVFP4 (`c=1..128` — All-Time Throughput, `$/1M` & Energy Champion)

Flags: `--model-path RadixArk/Qwen4-35B-A3B-NVFP4 --tp 1 --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --mem-fraction-static 0.90 --context-length 131072 --max-running-requests 128 --trust-remote-code --chat-template .../tokenizer-compat/chat_template.jinja --disable-multimodal` (`SGLANG_ENABLE_JIT_DEEPGEMM=0` on CUDA 12.8 host image; `SGLANG_QSA_TRITON_PACKED=1`).

| Wave | Concurrency | Total Out Tokens | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | MTok / hr | Avg / Peak GPU W | Peak VRAM | Temp | Saturated `$/1M` (`$1.221/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prefill `7.3K`** | 1 | `7,281` in | `0.684` TTFT | **`10,646.7 tok/s`** | — | — | — | `94,488 MiB` | — | — | — |
| `c=1` *(decode)* | 1 | 512 | *(cold JIT)* | — | **`175.4`** | — | `254.8 W` pk | `94,488 MiB` | `66 °C` | — | — |
| **`c=16`** | 16 | 8,192 | `5.11` | **`1,601.8`** | **`110.1`** | `5.77` | `263.8 / 286.3 W` | `94,488 MiB` | `63 °C` | `$0.2117` | `45.7 Wh` |
| **`c=32`** | 32 | 16,384 | `6.13` | **`2,673.7`** | **`86.6`** | `9.63` | `272.6 / 280.7 W` | `94,488 MiB` | `66 °C` | `$0.1269` | `28.3 Wh` |
| **`c=64`** | 64 | 32,768 | `8.22` | **`3,985.5`** | **`65.6`** | `14.35` | `276.0 / 280.2 W` | `94,488 MiB` | `70 °C` | `$0.0851` | `19.2 Wh` |
| **`c=128`** | **128** | **65,536** | **`12.35`** | **`5,306.7`** *(`5,519.8` dec)* | **`43.1`** | **`19.10`** | **`276.1 / 281.8 W`** | `94,732 MiB` | `74 °C` | **`$0.0639`** *(`$0.052` @ `$1.00/h` / `$0.047` @ `$0.89/h`)* | **`14.5 Wh`** (`$0.0022` @ `$0.15/kWh`) |

> **Why it crushes 32 GB GPUs by `4.27×`:** With `23.4 GiB` NVFP4 weights leaving `~68 GiB` purely for `976` Mamba slots + `3.28M` FP8 KV tokens, all 128 streams run simultaneously in one NVFP4 Tensor Core batch — still well above `30 tok/s` per stream (`43.1 tok/s`) with only `276 W` board draw!

---

## 2. Strata `v0.2.28` (`build-w24`, `UD-IQ4_XS` + `Q4_0` MTP, `STRATA_PIPED_MTP=0`) & `tqLLM 2.0.0`

| Engine & Workload | Concurrency | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | Avg / Peak GPU W | Peak VRAM | Temp | Saturated `$/1M` (`$1.221/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Strata `7.3K` Prefill** | 1 | `1.067` TTFT | **`6,823.5 tok/s`** | — | — | `25,636 MiB` | — | — | — |
| **Strata `c=1` JSON (`t=0.0`)** | 1 | `1.14` | **`447.2`** | **`481.0`** | `244.8 / 255.2 W` | `25,636 MiB` | `45 °C` | `$0.7584` | `152.1 Wh` |
| **Strata `c=1` Code (`t=1.0`, `high`)** | 1 | `1.58` | **`323.7`** | **`340.0`** | `177.4 / 272.1 W` | `25,636 MiB` | `44 °C` | `$1.0478` | `152.2 Wh` |
| **Strata `c=6` Swarm (`t=1.0`, `high`)** | 6 | `5.56` | **`552.2`** | **`98.9`** | `235.4 / 254.2 W` | `25,782 MiB` | `49 °C` | `$0.6142` | **`118.4 Wh`** |
| **Strata `c=12` (`t=1.0`, `high`)** | 12 | `13.20` | `465.6` | `41.1` | `207.8 / 218.4 W` | `26,206 MiB` | `53 °C` | `$0.7285` | `124.0 Wh` |
| **Strata `c=24` (`t=1.0`, `high`)** | 24 | `24.83` | `494.9` | `21.6` | `230.8 / 239.7 W` | `26,664 MiB` | `65 °C` | `$0.6853` | `129.5 Wh` |
| **`tqLLM 2.0.0` `c=1` JSON (`t=0.0`)** | 1 | `1.59` | `322.2` | `343.0` | `141.2 / 198.7 W` | `22,144 MiB` | `62 °C` | `$1.0526` | `121.7 Wh` |
| **`tqLLM 2.0.0` `c=1` Code (`t=1.0`)** | 1 | `3.62` | `141.5` | `146.1` | `161.3 / 199.1 W` | `22,144 MiB` | `62 °C` | `$2.3963` | `316.6 Wh` |
