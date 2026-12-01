# Benchmarks: `<Your GPU Rig Name>`

## Hardware & Software
- **GPUs:** `<count>x <GPU model> <VRAM> GB (SM<cc>, <GDDR bandwidth> GB/s, <TDP> W TDP)`
- **PCIe / P2P:** `<gen/width per card; P2P yes/no>`
- **Driver / CUDA / vLLM:** `<versions>`
- **KV dtype:** `bfloat16` (unquantized)

## Capacity & Admission Proof
- Startup `GPU KV cache size`: `<tokens> tokens (<x>x)`
- Full-context admission (`<MAX_LEN - 64>` tokens): `<PASS/FAIL>`, peak VRAM `<MiB>`, headroom `<MiB>`

## Throughput & Power (4k Coding Prompts, 1,024 out, `temp=1.0`, `reasoning_effort=high`)

| Profile | Streams | Batch tok/s | Steady decode tok/s | Per-stream tok/s | TTFT p50 / p95 (s) | Card W (mean / p95) | Preempt / OOM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `default` | 1 | | | | | | 0 / 0 |
| `default` | 4 | | | | | | 0 / 0 |
| `default` | 8 | | | | | | 0 / 0 |
| `default` | 16 | | | | | | 0 / 0 |
| `default` (95k) | 1 | | | | | | 0 / 0 |
| `default` (95k) | 2 | | | | | | 0 / 0 |
