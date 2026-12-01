# Qwen4 Family — Consumer GPU Recipes

Community-verified, one-command serving recipes for the **Qwen4** model family on consumer NVIDIA GPUs (RTX 30/40/50 series) — pure BF16 KV primary profiles, real coding & reasoning benchmarks, and reproducible admission receipts.

> **Status:** Layout ready — first verified consumer GPU profiles coming soon! Copy `gpus/_template/` to submit your rig.

## Planned / Community Leaderboard (BF16 KV only)

| Model Variant | GPU Rig | Engine | Context | Max Seqs | 1-stream | Peak Steady | Card Power | Folder |
|---|---|---|---:|---:|---:|---:|---:|---|
| *Pending first verified run* | — | — | — | — | — | — | — | [gpus/_template](gpus/_template/BENCHMARKS.md) |

## Contributing a Qwen4 Recipe

1. Copy `gpus/_template/` to `gpus/<your-gpu-slug>/`.
2. Fill in your launch parameters (`profile-default.env`) and verified benchmark/admission receipts (`BENCHMARKS.md`).
3. Open a PR — see [../../CONTRIBUTING.md](../../CONTRIBUTING.md).
