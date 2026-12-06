# `tools/economics` — Calibrated GPU Roofline Projector (`Qwen/Qwen4-35B-A3B`)

Pure-Python, zero-dependency 3-wall (`VRAM`, `BW`, `COMPUTE`, `SCHED`) + binomial MoE expert-activation roofline tool calibrated directly against `automagik-si/alexandria`'s `live_verified` receipts ([`gpu-economics.json`](../../gpu-economics.json)).

Every projected row is explicitly tagged `"evidence_state": "projected_unmeasured"` — use it to decide which unmeasured GPUs justify a bounded 1-hour silicon benchmark, never as a substitute for live hardware receipts.

## Usage

```bash
# Verify model fit against live_verified RTX PRO 6000 Max-Q & CMP 170HX anchors
python3 tools/economics/qwen4_roofline.py --calibrate

# Compare 13 unmeasured NVIDIA, AMD Instinct, and TPU candidates
python3 tools/economics/qwen4_roofline.py --table

# Project any custom consumer or datacenter GPU
python3 tools/economics/qwen4_roofline.py --name "Custom GPU" --precision fp8 --kv bf16 \
  --vram 192 --bw 5.3 --tflops 2615 --tdp 750 --spot 1.85 --od 2.39 --stack-eff 0.88
```
