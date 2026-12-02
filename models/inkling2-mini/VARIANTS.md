# Inkling-2-Mini Community Variants — Verified Compatibility & Benchmarks

Because `models/inkling2-mini/deploy.sh` accepts any local checkpoint path (`--model-dir <path>`) and optional `--served-model-name <id>`, drop-in NVFP4/MXFP8 Inkling-2-Mini derivatives run with the exact same SM89 patches, KV sizing (`capacity.py`), and DSpark speculative decoding stack.

> **Quality policy:** Primary verified profiles in this repo use **Q4+ weights** and **pure BF16 KV** (`temperature=1.0`, `reasoning_effort=high`).

---

## 1. Verified Benchmarks on `2× RTX 4060 Ti 16GB` (SM89, `262k-dspark-s8-dynspec`, BF16 KV)

All numbers below were measured on the **exact same hardware, pinned 4k/95k coding prompts (`bench.py`), and 40-slot Python coding battery (`fixture-v2`)** with `MAX_LEN=262144`, `MAX_SEQS=8`, `KV_BYTES=5250000000`, dynamic DSpark `[[1,4,7],[5,8,5]]`, and pure BF16 KV:

| Variant | Boot & `262,080` Admission | 1s @ 4k Steady (Accept) | 4s @ 4k Steady | 8s @ 4k Steady (Peak) | 1s @ 95k Steady / TTFT | 40-Slot Coding Battery | Coding Tokens (Wall) | Deep-Chat `high` Median Tokens | Tool Call / Prefix Cache |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`thinkingmachines/Inkling-2-Mini`** *(Base)* | **PASS (6/6)** · `199/180 MiB` | `85.37 tok/s` (`~33%`) | `~186 tok/s` | `263.48 tok/s` | **`74.56 tok/s`** (`83.6` pk) / `51.2 s` | **`39/40`** (`0` loops) | `62,067` (`687.9 s`) | `6,700` (`23,292` reason ch) | PASS / `99.67%` |
| **`nokeepai/Inkling-2-Mini-Prime`** *(NVFP4 + DSpark)* | **PASS (6/6)** · `199/180 MiB` | **`121.80 tok/s`** (**`54.0%`**) | **`220.26 tok/s`** (`44.0%`) | **`315.01 tok/s`** (**`327.09` pk**, `52.0%`) | `62.64 tok/s` / `51.65 s` (`27.0%`) | **`39/40`** (`0` loops) | **`25,379`** (**`253.1 s` · `2.72×` faster**) | **`1,227`** (`1,017` reason ch · `-81.7%`) | PASS / `99.67%` |
| **`dealignai/Inkling-2-Mini-UNCENSORED-NVFP4`** | **FAIL (vLLM boot)** | — | — | — | — | — | — | — | See warning below |
| **`sergiogmn/Inkling-2-Mini-Cyber-LoRA`** (`6.6 MiB`) | **LoRA loads**, OOMs by `20 MiB` at `262k-s8` | — | — | — | — | — | — | — | Use `200k` or disable LoRA graph specialization |

### Key Hardware Findings

1. **`nokeepai/Inkling-2-Mini-Prime` is a verified 100% NVFP4 + DSpark drop-in (`18.81 GiB` with `mtp.safetensors`):**
   - **Why it hits `121.80 tok/s` at 1 stream and `315.01 tok/s` at 8 streams at full `262k`:** its tighter, less hesitant token distribution raises DSpark speculative acceptance from **`~33%` → `54.0%` (1s) / `52.0%` (8s)**!
   - **Compound speedup:** `+42.7%` raw 1-stream decode speed **× `2.45×` fewer tokens** (`25,379` vs `62,067`) = **`2.72×` faster wall-clock (`253.1 s` vs `687.9 s`)** at identical `39/40` coding pass rate (`0` loops, `0` caps).
   - **End-to-end 300-turn full-stack coding-agent eval (`N=3` vs `N=3`, `262k` ctx, `max_tokens=65536`, `effort=high`):**
     - **Base (`N=3`):** median **`99.4 min`** (`68.1 / 105.6 / 99.4 min`), `260.8k` output / **`94.3k` reasoning tokens**, `1/2/2` compactions (`3/3` PASS).
     - **`Inkling-2-Mini-Prime` (`N=3`):** median **`52.6 min`** (`90.1 / 52.6 / 52.0 min` — **`1.89×` faster than Base**, **`3.28×` faster than non-speculative `172.4 min`**), `191.1k` output / **`42.6k` reasoning tokens (`-54.9%`!)**, **`2/1/1` compactions** (`3/3` working builds & tests passing).
   - **Note:** Use the **merged NVFP4 checkpoint (`nokeepai/Inkling-2-Mini-Prime`)**, NOT `nokeepai/Inkling-2-Mini-Prime-LoRA` (the standalone LoRA uses `target_modules: "all-linear"` which cannot be served live on NVFP4 MoE experts).
   - **Launch command:**
     ```bash
     ./deploy.sh --model inkling2-mini \
       --model-dir /path/to/Inkling-2-Mini-Prime \
       --venv /path/to/vllm/.venv \
       --served-model-name Inkling-2-Mini-Prime
     ```

2. **WARNING on `dealignai/Inkling-2-Mini-UNCENSORED-NVFP4` (vLLM boot bug):**
   - Verified on `vLLM` (NVFP4 SM89): fails during weight loading with:
     `ValueError: model.layers.0.mlp.experts.w13_weight_scale: checkpoint dtype torch.uint8 != torch.float8_e4m3fn`
   - Safetensors header inspection confirms `dealignai` saved `w13_weight_scale` / `w2_weight_scale` with dtype tag `U8` instead of `F8_E4M3`.
   - **Working alternative:** Header-verified **`OpenUncensored/Inkling-2-Mini-Uncensored`** (`18.80 GiB`, includes `mtp.safetensors`) preserves proper **`F8_E4M3`** scale dtypes matching the official base checkpoint!

3. **`sergiogmn/Inkling-2-Mini-Cyber-LoRA` (`6.6 MiB` BF16 `self_attn.o_proj` adapter):**
   - Targets **only** the 20 BF16 `layers.{4..23}.self_attn.o_proj.linear` projections (`r=16, alpha=32`) — zero NVFP4 expert edits!
   - Verified on vLLM `--enable-lora --max-lora-rank 16`: the adapter **loads natively alongside NVFP4 + DSpark** and captures all 24 LoRA CUDA graphs, missing `262k-s8` by only **20 MiB** during DSpark speculator capture because `cudagraph_specialize_lora` defaults to `True`.
   - **How to fit on 2× 16 GB:** run with `--profile 200k-dspark-s16-dynspec` (`565 MiB` headroom) or set `"cudagraph_specialize_lora": false` in `--compilation-config`.

---

## 2. Full Community Compatibility Matrix

### Drop-In NVFP4 + DSpark Compatible (`deploy.sh` works unchanged)

| Hugging Face Repo | Status on 2× RTX 4060 Ti (vLLM) | Focus / Real Problem Solved |
|---|---|---|
| `thinkingmachines/Inkling-2-Mini` | **Verified PASS (`262k`, `39/40`)** | Official base NVFP4/MXFP8 + `mtp.safetensors` (DSpark) |
| `nokeepai/Inkling-2-Mini-Prime` | **Verified PASS (`262k`, `39/40`, `121.8 / 315.0 tok/s`)** | Cuts wasted over-thinking tokens by `59–82%`, boosts DSpark acceptance to `54%`, `2.72×` faster coding wall-clock |
| `OpenUncensored/Inkling-2-Mini-Uncensored` | **Header verified (`F8_E4M3` + `mtp.safetensors`)** | Foundational directional ablation on BF16 attention projections preserving native NVFP4/MXFP8 experts |
| `dealignai/Inkling-2-Mini-UNCENSORED-NVFP4` | **FAILS vLLM boot (`U8` scale dtype bug)** | Exported NVFP4 scales as `uint8` instead of `float8_e4m3fn` — use `OpenUncensored` instead for vLLM |
| `harness-hub/Inkling-2-Mini-pi-adapted` | Community (untested here) | Coding and autonomous agent fine-tune |

### Authorized Cybersecurity / Red-Team Engineering Track

| Hugging Face Repo | Format | Serving Notes |
|---|---|---|
| `sergiogmn/Inkling-2-Mini-Cyber-LoRA` | PEFT LoRA (`6.6 MiB`, BF16 `o_proj` only) | Loads natively in vLLM `--enable-lora` on NVFP4+DSpark; use `200k` profile or `"cudagraph_specialize_lora": false` on 16 GB cards |
| `sergiogmn/Inkling-2-Mini-Cyber-GGUF` | GGUF | Run via `llama.cpp` or `ninfer-all` (Q4+/Q8 primary track) |
| `orcarouter/Inkling-2-Mini-abliterated` | Community abliterated build | Security & vulnerability research track |

### GGUF / Alternative Engine Track (`llama.cpp` / `ninfer-all`, Q4+/Q8)

| Hugging Face Repo | Notes |
|---|---|
| `unsloth/Inkling-2-Mini-GGUF` (`UD-Q8_K_XL` / `UD-Q4_K_XL`) | Standard Q4+/Q8 GGUF builds for `llama.cpp` / `ninfer-all` |
| `OBLITERATUS/Inkling-2-Mini-OBLITERATED` | Loop-aware scaling + final-layer skip engineered for Inkling-2-Mini's 3-pass looped core (GGUF) |
| `yanauto/Inkling-2-Mini-heretic` | Multi-pass arbitrary-rank orthogonal projection across loop passes |

### Larger Sibling (`Inkling-2-Small`)

- `thinkingmachines/Inkling-2-Small` (NVFP4/MXFP8) — open for community PRs on multi-GPU 24–32 GB rigs (e.g. 2×–4× RTX 4090 / 5090).
