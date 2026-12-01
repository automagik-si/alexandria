# Contributing a Consumer GPU Profile

Help build the best open-source consumer GPU inference matrix for Inkling-2-Mini!

## Rules for Verified Profiles

1. **BF16 KV only (`kv_cache_dtype=auto`, `dtype=bfloat16`)** for primary profiles — if you also test FP8/INT8 KV, label it clearly in a separate experimental table.
2. **Weights Q4+ only** (NVFP4/MXFP8 official checkpoint or Q4+ GGUF; no Q3).
3. **Reproducible numbers with receipts:**
   - Exact GPU model, VRAM, PCIe link (`gen` & `width`), driver/CUDA/vLLM versions.
   - Startup `GPU KV cache size` line and peak `nvidia-smi` VRAM during a full-context admission request (`>= 150 MiB` headroom below allocatable VRAM).
   - Realistic coding prompts (not random/wikitext tokens, which distort DSpark acceptance), `1,024` output tokens, `temperature=1.0`, `reasoning_effort=high`, `>= 2` repeats.
   - `<= 200 ms` `nvidia-smi` per-card power, clocks, and utilization.
   - Zero private hostnames, IPs, emails, or local paths in submitted logs.

## Steps to Add Your GPU Rig

1. Copy the template folder:
   ```bash
   cp -r gpus/_template gpus/<your-gpu-slug>
   # Examples: gpus/rtx-3090-24gb-x2, gpus/rtx-4090-24gb-x1, gpus/rtx-5060-ti-16gb-x2
   ```
2. Size your `KV_BYTES` with `capacity.py`:
   ```bash
   python3 capacity.py --length 262144 --dspark --conv-tail --conv-tail-fix
   ```
3. Fill in `gpus/<your-gpu-slug>/profile-*.env` and test launch with `./deploy.sh --gpu <your-gpu-slug> --profile <name>`.
4. Record your throughput, watts, clocks, and admission headroom in `gpus/<your-gpu-slug>/BENCHMARKS.md`.
5. Add one row to the leaderboard in the root `README.md` and open a PR!
