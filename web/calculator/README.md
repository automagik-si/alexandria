# Alexandria GPU Rent-vs-Buy & Payback Calculator

Absorbed cleanly from `automagik-si/realism-bench` (`dev @ aa836b7`) as part of the Realism Mark / Alexandria split so Realism Mark stays a pure 3D video benchmark while Alexandria hosts all GPU economics, Open Tokens math, and inference recipes.

## Contents

- [`lib/gpuEconomics.ts`](lib/gpuEconomics.ts) — Pure Fable-audited (`claude-fable-5-2`) GPU Rent-vs-Buy & Payback Economics Engine (v1.1) with `worthit` v1.1 workload import. Default standard reference GPU: **`1× NVIDIA GeForce RTX 5090 32GB`** (`rtx-5090-32gb`); multi-GPU, modded-VRAM, and mining rigs (`2× RTX 4060 Ti`, `RTX 4090 48GB`, `CMP 170HX 64GB`) are labelled cleanly via `rig_class` for opt-in comparison.
- [`pages/GPUEconomics.tsx`](pages/GPUEconomics.tsx) — Interactive React calculator UI comparing Cloud API vs Cloud GPU Rental vs Local Hardware Buy on identical duty cycles.
- [`styles/gpu-economics.css`](styles/gpu-economics.css) — Dedicated calculator layout & card styles (designed to consume [`../brand/tokens.json`](../brand/tokens.json)).
- [`server/economics.go`](server/economics.go) — Reference Go HTTP caching proxy serving canonical [`../../gpu-economics.json`](../../gpu-economics.json) and [`../../recipes.json`](../../recipes.json).

## Canonical Data Feeds

- `https://raw.githubusercontent.com/automagik-si/alexandria/main/gpu-economics.json`
- `https://raw.githubusercontent.com/automagik-si/alexandria/main/recipes.json`
