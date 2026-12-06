# `tools/economics` — Live-Calibrated Dual-Workload Roofline Projector (v2.0) & Silicon Receipts (`Qwen/Qwen4-35B-A3B`)

Pure-Python, zero-dependency dual-workload roofline projector calibrated across **23 live silicon measurements on 6 GPUs** (`2026-12-05/06`, **8.56% batch E2E RMSPE**; flagship peaks matched within **`-1.6%` to `+2.3%`**):

- **Workload A (`--workload api`, `1,302 in / 384 out`, `0%` prefix cache, `tot/out = 4.39×`):** captures interleaved chunked-prefill HBM contention (`0.065 GB/prefill-tok`) and wave-start/tail drain tax (`24%` E2E prefill tax).
- **Workload B (`--workload decode`, `50 in / 512 out` / Radix-cached prefix hit):** models steady prefix-cached serving — showing why sticky RadixAttention routing unlocks a **2.5×–3.0× zero-CapEx cost drop** (`A100-SXM4-80GB` down toward `$0.025/1M out`, `B200 180GB` down toward `$0.035–$0.043/1M out`).

## Live-Verified Datacenter Receipts (`2026-12-06`, `1,302-in / 384-out` unique prompts, `temp=1.0`, `200ms` `nvidia-smi` watts)

| GPU & Stack | Spot $/h | `c=1` Decode / TTFT | Peak `c` | Output `tok/s` | Total `tok/s` | Power | Energy (`Wh/1M` out / tot) | Spot Cost (`$/1M` out / tot) |
|---|---:|---|---:|---:|---:|---:|---|---|
| **1× NVIDIA A100-SXM4-80GB** (`NVFP4 SM80 W4A16 + Pure BF16 KV`) | `$0.485` | `104.5 tok/s` / `159.8 ms` | `141/141` | **`2,210.0`** | **`9,706.6`** | `375 W` | `47.14 / 10.73` | **`$0.0610 / $0.0139`** |
| **1× NVIDIA B200 180GB** (`FP8 Native SM100 + Pure BF16 KV`) | `$5.005` | `314.6 tok/s` / `37.1 ms` | `256/256` | `8,767.0` | `38,507.7` | `954 W` | `30.23 / 6.88` | `$0.1586 / $0.0361` |
| **1× NVIDIA B200 180GB** (`NVFP4 Native SM100 + Pure BF16 KV`) | `$5.005` | **`330.8 tok/s`** / `33.1 ms` | `256/256` | `10,151.6` | `44,707.1` | `943 W` | `25.80 / 5.86` | `$0.1370 / $0.0311` |
| **1× NVIDIA B200 180GB** (`NVFP4 Native SM100 + FP8 KV`) | `$5.005` | `322.8 tok/s` / **`31.5 ms`** | `256/256` | **`10,814.2`** | **`47,499.4`** | `925 W` | **`23.76 / 5.41`** | `$0.1286 / $0.0293` |

Every unmeasured projection row emitted by `--table` stays explicitly tagged `"evidence_state": "projected_unmeasured"` — never substituted for `live_verified` hardware receipts.

## Usage

```bash
# Print live_verified A100-SXM4-80GB & B200-180GB receipts (2026-12-06)
python3 tools/economics/qwen4_roofline.py --receipts

# Backtest v2.0 fit across all 23 live silicon measurements on 6 GPUs (8.56% RMSPE)
python3 tools/economics/qwen4_roofline.py --backtest

# Compare all catalog GPUs on uncached API (1302/384) or Radix-cached decode (50/512)
python3 tools/economics/qwen4_roofline.py --table --workload api
python3 tools/economics/qwen4_roofline.py --table --workload decode

# Project any custom GPU
python3 tools/economics/qwen4_roofline.py --name "Custom GPU" --arch cdna4 --precision mxfp4 \
  --kv bf16 --vram 288 --bw 8.0 --tdp 1400 --spot 2.45 --od 5.00 --workload api
```
