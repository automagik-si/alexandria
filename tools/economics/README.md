# `tools/economics` — Live-Calibrated 3-Way Triangle Roofline Projector (v2.1 FINAL) & Silicon Receipts (`Qwen/Qwen4-35B-A3B`)

Pure-Python, zero-dependency dual-workload roofline projector calibrated across **47 live batch measurements on 7 GPU configurations** (`2026-12-05/06`, **6.62% E2E RMSPE** / **7.82% decode RMSPE**):

- **Silicon physics proved by 3-way live subtraction:**
  - Exact FP8 − NVFP4 weight delta: **`+14.35 GiB`** (`23.40` vs `37.75 GB`, verified identically on both B200 and RTX PRO 6000 Server).
  - Sustained effective BW efficiency: **`SM120 600W Server = 0.88`** (`1.58 TB/s` eff — explains `+30%` over A100 despite `-12%` datasheet BW), **`SM120 280W Max-Q = 0.78`** (`-11%` TDP cap), **`SM100 Dual-Die HBM3e = 0.64`** (`5.12 TB/s` eff), **`SM80 HBM2e Marlin = 0.64`** (`1.31 TB/s` eff).
- **Workload A (`--workload api`, `1,302 in / 384 out`, `0%` cache) vs Workload B (`--workload decode`, `50 in / 512 out`, Radix-cached):** proves a **2.3×–3.2× zero-CapEx cost drop** from sticky RadixAttention prefix-cache routing (`A100` → `$0.026/1M`, `PRO 6000 Server` → `$0.034/1M`, `B200` → `$0.030–$0.037/1M`).

## Live-Verified 3-Way Triangle Receipts (`2026-12-06`, `1,302-in / 384-out` unique prompts, `temp=1.0`, `200ms` watts)

| GPU & Stack | Rate | `c=1` Decode / TTFT | Peak `c` | Output `tok/s` | Total `tok/s` | Power | Energy (`Wh/1M` out / tot) | Cost (`$/1M` out / tot) |
|---|---:|---|---:|---:|---:|---:|---|---|
| **1× NVIDIA A100-SXM4-80GB** (`NVFP4 SM80 W4A16 + Pure BF16 KV`) | `$0.485/h` | `104.5 tok/s` / `159.8 ms` | `141/141` | `2,210.0` | `9,706.6` | `375 W` | `47.14 / 10.73` | **`$0.0610 / $0.0139`** |
| **1× NVIDIA RTX PRO 6000 Server 96GB** (`FP8 SM120 + Pure BF16 KV`) | `$1.354/h` | `159.3 tok/s` / `80.8 ms` | `128/128` | `2,477.4` | `10,881.8` | `395 W` | `44.30 / 10.09` | `$0.1518 / $0.0346` |
| **1× NVIDIA RTX PRO 6000 Server 96GB** (`NVFP4 SM120 + Pure BF16 KV`) | `$1.354/h` | `168.3 tok/s` / `83.5 ms` | `160/160` | `2,870.3` | `12,607.3` | `428 W` | `41.37 / 9.42` | `$0.1310 / $0.0298` |
| **1× NVIDIA RTX PRO 6000 Server 96GB** (`NVFP4 SM120 + FP8 KV`) | `$1.354/h` | `167.6 tok/s` / `72.5 ms` | `160/160` | `2,938.9` | `12,908.4` | `430 W` | `40.64 / 9.25` | `$0.1280 / $0.0291` |
| **1× NVIDIA B200 180GB** (`FP8 Native SM100 + Pure BF16 KV`) | `$5.005/h` | `314.6 tok/s` / `37.1 ms` | `256/256` | `8,767.0` | `38,507.7` | `954 W` | `30.23 / 6.88` | `$0.1586 / $0.0361` |
| **1× NVIDIA B200 180GB** (`NVFP4 Native SM100 + Pure BF16 KV`) | `$5.005/h` | **`330.8 tok/s`** / `33.1 ms` | `256/256` | `10,151.6` | `44,707.1` | `943 W` | `25.80 / 5.86` | `$0.1370 / $0.0311` |
| **1× NVIDIA B200 180GB** (`NVFP4 Native SM100 + FP8 KV`) | `$5.005/h` | `322.8 tok/s` / **`31.5 ms`** | `256/256` | **`10,814.2`** | **`47,499.4`** | `925 W` | **`23.76 / 5.41`** | `$0.1286 / $0.0293` |

Every unmeasured projection row emitted by `--table` stays explicitly tagged `"evidence_state": "projected_unmeasured"` — never substituted for `live_verified` hardware receipts.

## Usage

```bash
# Print all 7 live_verified 3-way triangle silicon receipts (2026-12-06)
python3 tools/economics/qwen4_roofline.py --receipts

# Backtest v2.1 FINAL fit across 47 live batch points on 7 GPU configs (6.62% E2E RMSPE)
python3 tools/economics/qwen4_roofline.py --backtest

# Compare all 20 catalog GPU configs on uncached API (1302/384) or Radix-cached decode (50/512)
python3 tools/economics/qwen4_roofline.py --table --workload api
python3 tools/economics/qwen4_roofline.py --table --workload decode
```
