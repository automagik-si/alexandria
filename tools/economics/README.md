# `tools/economics` — Calibrated GPU Roofline Projector & Live Datacenter Receipts (`Qwen/Qwen4-35B-A3B`)

Pure-Python, zero-dependency 3-wall (`VRAM`, `BW`, `COMPUTE`, `SCHED`) + binomial MoE expert-activation roofline tool calibrated directly against `automagik-si/alexandria`'s `live_verified` receipts ([`gpu-economics.json`](../../gpu-economics.json)), alongside live datacenter silicon receipts measured on `2026-12-06`.

## Live-Verified Datacenter Receipts (`2026-12-06`, `1024-in / 384-out` unique prompts, `temp=1.0`, `200ms` `nvidia-smi` watts)

| GPU & Stack | Spot $/h | `c=1` Decode / TTFT | Peak `c` | Output `tok/s` | Total `tok/s` | Power | Energy (`Wh/1M` out / tot) | Spot Cost (`$/1M` out / tot) |
|---|---:|---|---:|---:|---:|---:|---|---|
| **1× NVIDIA A100-SXM4-80GB** (`NVFP4 SM80 W4A16 + Pure BF16 KV`) | `$0.485` | `104.5 tok/s` / `159.8 ms` | `141` (`141/141`) | **`2,210.0`** | **`9,706.6`** | `375 W` | `47.14 / 10.73` | **`$0.0610 / $0.0139`** |
| **1× NVIDIA B200 180GB** (`FP8 Native SM100 + Pure BF16 KV`) | `$5.005` | `314.6 tok/s` / `37.1 ms` | `256` (`256/256`) | `8,767.0` | `38,507.7` | `954 W` | `30.23 / 6.88` | `$0.1586 / $0.0361` |
| **1× NVIDIA B200 180GB** (`NVFP4 Native SM100 + Pure BF16 KV`) | `$5.005` | **`330.8 tok/s`** / `33.1 ms` | `256` (`256/256`) | `10,151.6` | `44,707.1` | `943 W` | `25.80 / 5.86` | `$0.1370 / $0.0311` |
| **1× NVIDIA B200 180GB** (`NVFP4 Native SM100 + FP8 KV`) | `$5.005` | `322.8 tok/s` / **`31.5 ms`** | `256` (`256/256`) | **`10,814.2`** | **`47,499.4`** | `925 W` | **`23.76 / 5.41`** | `$0.1286 / $0.0293` |

Every unmeasured candidate row emitted by `--table` stays explicitly tagged `"evidence_state": "projected_unmeasured"` — never substituted for `live_verified` hardware receipts.

## Usage

```bash
# Print live_verified A100-SXM4-80GB & B200-180GB receipts (2026-12-06)
python3 tools/economics/qwen4_roofline.py --receipts

# Verify model fit against live_verified RTX PRO 6000 Max-Q & CMP 170HX anchors
python3 tools/economics/qwen4_roofline.py --calibrate

# Compare unmeasured NVIDIA, AMD Instinct, and TPU candidates
python3 tools/economics/qwen4_roofline.py --table

# Project any custom consumer or datacenter GPU
python3 tools/economics/qwen4_roofline.py --name "Custom GPU" --precision fp8 --kv bf16 \
  --vram 192 --bw 5.3 --tflops 2615 --tdp 750 --spot 1.85 --od 2.39 --stack-eff 0.88
```
