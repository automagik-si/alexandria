# Inkling-2-Mini Community Variants Compatibility Matrix

Because `models/inkling2-mini/deploy.sh` accepts any local checkpoint path (`--model-dir <path>`) and optional `--served-model-name <id>`, drop-in NVFP4/MXFP8 Inkling-2-Mini derivatives run with the exact same SM89 patches, KV sizing (`capacity.py`), and DSpark speculative decoding speed.

> **Quality policy:** Primary verified profiles in this repo use **Q4+ weights** and **pure BF16 KV**.

## 1. Drop-In NVFP4 + DSpark Compatible (`deploy.sh` works unchanged)

These checkpoints preserve the native vendor NVFP4 (layers 0–19) + MXFP8 (layers 20–23) layout and ~19.5 GB VRAM footprint (identical `KV_BYTES` and headroom on 2× 16 GB cards):

| Hugging Face Repo | Focus / Real Problem Solved | Notes |
|---|---|---|
| `thinkingmachines/Inkling-2-Mini` | Official base NVFP4/MXFP8 + `mtp.safetensors` (DSpark) | Verified baseline in all leaderboards |
| `dealignai/Inkling-2-Mini-UNCENSORED-NVFP4` | Surgical refusal ablation on BF16 attention projections (`layers 4–23`) while retaining native NVFP4/MXFP8 experts + vision + DSpark `mtp.safetensors` | 100% drop-in for `./deploy.sh --model inkling2-mini --model-dir <path> --served-model-name Inkling-2-Mini-Uncensored` |
| `OpenUncensored/Inkling-2-Mini-Uncensored` | Foundational directional ablation preserving native NVFP4/MXFP8 experts and thinking/CoT modes | Same drop-in deployment path |
| `nokeepai/Inkling-2-Mini-Prime` | Reduces over-thinking / thinking loops (~50% fewer wasted reasoning tokens) and improves multi-step debugging adherence | Retains standard safety alignment; verify NVFP4 vs LoRA/merged weights before launch |
| `harness-hub/Inkling-2-Mini-pi-adapted` | Coding and autonomous agent fine-tune | Drop-in when packaged in Inkling-2 NVFP4/MXFP8 format |

## 2. Authorized Cybersecurity / Red-Team Engineering Track

| Hugging Face Repo | Format | Serving Notes |
|---|---|---|
| `sergiogmn/Inkling-2-Mini-Cyber-LoRA` | PEFT LoRA targeting BF16 `self_attn.o_proj` | Inkling-2 vLLM disallows LoRA on NVFP4 *experts*, whereas attention-only `o_proj` edits/merges preserve NVFP4 experts cleanly |
| `sergiogmn/Inkling-2-Mini-Cyber-GGUF` | GGUF | Run via `llama.cpp` or `ninfer-all` (Q4+/Q8 primary track) |
| `orcarouter/Inkling-2-Mini-abliterated` | Community abliterated build | Security & vulnerability research track |

## 3. GGUF / Alternative Engine Track (`llama.cpp` / `ninfer-all`, Q4+/Q8)

| Hugging Face Repo | Notes |
|---|---|
| `unsloth/Inkling-2-Mini-GGUF` (`UD-Q8_K_XL` / `UD-Q4_K_XL`) | Standard Q4+/Q8 GGUF builds for `llama.cpp` / `ninfer-all` and unified-memory rigs |
| `OBLITERATUS/Inkling-2-Mini-OBLITERATED` | Loop-aware scaling + final-layer skip engineered for Inkling-2-Mini's 3-pass looped core (GGUF) |
| `yanauto/Inkling-2-Mini-heretic` | Multi-pass arbitrary-rank orthogonal projection across loop passes |

## 4. Larger Sibling (`Inkling-2-Small`)

- `thinkingmachines/Inkling-2-Small` (NVFP4/MXFP8) — open for community PRs on multi-GPU 24–32 GB rigs (e.g. 2×–4× RTX 4090 / 5090).
