# Contributing to Inference Recipes

Help build the most trustworthy, reproducible open-source consumer GPU inference matrix across **Inkling-2-Mini**, the **Qwen4** family, and other local models!

## Rules for Verified Profiles

1. **BF16 KV only (`kv_cache_dtype=auto`, `dtype=bfloat16`)** for primary profiles — if you also test FP8/INT8 KV, label it clearly in a separate experimental table.
2. **Weights Q4+ only** (official NVFP4/MXFP8/FP8/BF16 checkpoints or Q4+ GGUF; no Q3).
3. **Reproducible numbers with receipts:**
   - Exact GPU model, VRAM, PCIe link (`gen` & `width`), driver/CUDA/engine versions.
   - Startup `GPU KV cache size` line and peak `nvidia-smi` VRAM during a full-context admission request (`>= 150 MiB` headroom below allocatable VRAM).
   - Realistic coding/agent prompts (not random/wikitext tokens, which distort speculative acceptance), `1,024` output tokens, `temperature=1.0`, native reasoning effort, `>= 2` repeats.
   - `<= 200 ms` `nvidia-smi` per-card power, clocks, and utilization.
   - Zero private hostnames, IPs, emails, or local paths in submitted logs.

## Adding a New GPU Rig to an Existing Model

1. Copy the model's template folder:
   ```bash
   cp -r models/<model>/gpus/_template models/<model>/gpus/<your-gpu-slug>
   # Examples: rtx-3090-24gb-x2, rtx-4090-24gb-x1, rtx-5060-ti-16gb-x2, rtx-5090-32gb-x1
   ```
2. Size your `KV_BYTES` (for Inkling-2-Mini, run `python3 models/inkling2-mini/capacity.py --length 262144 --dspark --conv-tail --conv-tail-fix`).
3. Fill in `profile-*.env` and test launch with:
   ```bash
   ./deploy.sh --model <model> --gpu <your-gpu-slug> --profile <name> --dry-run
   ```
4. Record your throughput, watts, clocks, and admission headroom in `BENCHMARKS.md`.
5. Add one row to the leaderboard in `models/<model>/README.md` (and root `README.md`) and open a PR!

## Adding a New Model Family

Create `models/<family>/` with:
- `README.md` (architecture notes, serving caveats, leaderboard),
- `deploy.sh` (1-command auto-detect launcher),
- `gpus/_template/` + at least one verified `gpus/<rig>/` folder with receipts.
