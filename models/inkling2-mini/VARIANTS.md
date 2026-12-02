# Inkling-2-Mini Community Variants — Verified Compatibility & Benchmarks

Because `models/inkling2-mini/deploy.sh` accepts any local checkpoint path (`--model-dir <path>`) and optional `--served-model-name <id>`, drop-in NVFP4/MXFP8 Inkling-2-Mini derivatives run with the exact same SM89 patches, KV sizing (`capacity.py`), and DSpark speculative decoding stack.

> **Quality policy:** Primary verified profiles in this repo use **Q4+ weights** and **pure BF16 KV** (`temperature=1.0`, `reasoning_effort=high`).

---

## 1. Verified Benchmarks on `2× RTX 4060 Ti 16GB` (SM89, BF16 KV)

### A. Full-Context `262k-dspark-s8-dynspec` Shootout (`MAX_LEN=262144`, `MAX_SEQS=8`, `KV_BYTES=5,250,000,000`)

All rows below were measured on the **exact same hardware, pinned 4k/95k coding prompts (`bench.py`), and 40-slot Python coding battery (`fixture-v2`)** with dynamic DSpark `[[1,4,7],[5,8,5]]` and pure BF16 KV:

| Variant | Boot & `262,080` Admission | 1s @ 4k Steady (Accept) | 4s @ 4k Steady | 8s @ 4k Steady (Peak) | 1s @ 95k Steady / TTFT | 40-Slot Coding Battery | Coding Tokens (Wall) | Deep-Chat `high` Median Tokens | Tool Call / Prefix Cache |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`thinkingmachines/Inkling-2-Mini`** *(Base)* | **PASS (6/6)** · `199/180 MiB` | `85.37 tok/s` (`~33%`) | `170.17 tok/s` | `263.48 tok/s` | **`74.56 tok/s`** (`83.6` pk) / `51.6 s` | `39/40` (`0` loops) | `62,067` (`687.9 s`) | `6,700` (`23,292` reason ch) | PASS / `99.67%` |
| **`nokeepai/Inkling-2-Mini-Prime`** *(NVFP4 + DSpark)* | **PASS (6/6)** · `199/180 MiB` | **`121.80 tok/s`** (**`54.0%`**) | **`220.26 tok/s`** (`44.0%`) | **`315.01 tok/s`** (**`327.09` pk**, `52.0%`) | `62.64 tok/s` / `51.65 s` (`27.0%`) | `39/40` (`0` loops) | **`25,379`** (**`253.1 s` · `2.72×` faster**) | **`1,227`** (`1,017` reason ch · `-81.7%`) | PASS / `99.67%` |
| **`OpenUncensored/Inkling-2-Mini-Uncensored`** *(NVFP4 + DSpark)* | **PASS (6/6)** · `199/180 MiB` | `83.03 tok/s` (`33.0%`) | `161.89 tok/s` (`29.0%`) | **`263.88 tok/s`** (`267.42` pk, `43.0%`) | `69.27 tok/s` / `51.61 s` (`31.0%`) | **`40/40`** (**`100%`**, `0` loops) | `70,581` (`771.1 s`) | `5,290` (`15,452` reason ch · `-21%`) | PASS / `99.67%` (`0/5` sec refusals) |
| **`dealignai/Inkling-2-Mini-UNCENSORED-NVFP4`** | **FAIL (vLLM boot)** | — | — | — | — | — | — | — | `U8 != F8_E4M3` bug (see below) |
| **`sergiogmn/Inkling-2-Mini-Cyber-LoRA`** (`6.6 MiB`) | **Boots & registers `model="cyber"`** at `200k-s16` (`299/280 MiB` free) after key remap | — | — | — | — | — | — | — | Requires `o_proj.linear → wo_ud` remap + `"cudagraph_specialize_lora": false` (see below) |

### B. Peak 16-Stream Record on `200k-dspark-s16-dynspec` (`MAX_LEN=200000`, `MAX_SEQS=16`, `KV_BYTES=4,320,000,000`)

| Variant | `199,936` Admission | 1s @ 4k Steady (Accept) | 4s @ 4k Steady | 8s @ 4k Steady | 16s @ 4k Steady (Batch) | 1s @ 95k Steady / TTFT | GPU0 / GPU1 Steady W | Preempt / OOM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`thinkingmachines/Inkling-2-Mini`** *(Base)* | **PASS (6/6)** · `565/546 MiB` | `86.41 tok/s` (`34%`) | `177.25 tok/s` | `256.48 tok/s` | `334.05 tok/s` (**`201.68`** batch, `52%`) | **`85.51 tok/s`** / `50.43 s` | `83–86 W` / `83–86 W` | `0 / 0` |
| **`nokeepai/Inkling-2-Mini-Prime`** *(NVFP4 + DSpark)* | **PASS (6/6)** · `565/546 MiB` | **`108.44 tok/s`** (`47%`) | **`227.00 tok/s`** (`+28.1%`) | **`292.36 tok/s`** (`+14.0%`) | **`350.77 tok/s`** (`183.79` batch, `53%`) | `63.09 tok/s` / `50.84 s` | `84–86 W` / `86–87 W` | `0 / 0` |

---

### Key Hardware & Engineering Findings

1. **`nokeepai/Inkling-2-Mini-Prime` — New Peak Throughput & Fastest End-to-End Agent (`18.81 GiB` with `mtp.safetensors`):**
   - **New BF16-KV throughput records on `2× RTX 4060 Ti 16GB`:** **`350.77 tok/s` steady** at 16 streams (`200k-dspark-s16-dynspec`), **`315.01 tok/s`** (`327.09` peak) at 8 streams (`262k-dspark-s8-dynspec`), and **`121.80 tok/s`** at 1 stream (`+42.7%` vs Base) driven by higher DSpark speculative acceptance (**`54.0%`** vs `~33%`).
   - **Compound coding speedup:** `+42.7%` 1-stream decode speed **× `2.45×` fewer tokens** (`25,379` vs `62,067`) = **`2.72×` faster wall-clock (`253.1 s` vs `687.9 s`)** at identical `39/40` coding pass rate (`0` loops, `0` caps).
   - **End-to-end 300-turn full-stack coding-agent eval (`N=3` vs `N=3`, `262k` ctx, `max_tokens=65536`, `effort=high`) + objective quality audit:**
     - **Base (`N=3`):** median **`99.4 min`** (`68.1 / 105.6 / 99.4 min`), `260.8k` output / `94.3k` reasoning tokens, `1/2/2` compactions; median `29` passing unit tests (`29/23/33`, 100% pass), `0/0 px` desktop/mobile overflow, `0` console/external errors, median max transfer `260.1 KiB`, `4,568` source LOC.
     - **`Inkling-2-Mini-Prime` (`N=3`):** median **`52.6 min`** (`90.1 / 52.6 / 52.0 min` — **`1.89×` faster than Base**, **`3.28×` faster than non-speculative `172.4 min`**), `191.1k` output / **`42.6k` reasoning tokens (`-54.9%`)**, **`2/1/1` compactions**; **zero quality regression** — median **`33` passing unit tests** (`16/33/40`, 100% pass, highest peak `40/40`), **`0/0 px` overflow** on all 3 runs, **`0` console/external errors**, leaner median transfer **`227.8 KiB`**, `4,593` source LOC.
   - **Note:** Use the **merged NVFP4 checkpoint (`nokeepai/Inkling-2-Mini-Prime`)**, NOT `nokeepai/Inkling-2-Mini-Prime-LoRA` (the standalone LoRA uses `target_modules: "all-linear"` which cannot be served live on NVFP4 MoE experts).
   - **Launch command:**
     ```bash
     ./deploy.sh --model inkling2-mini \
       --model-dir /path/to/Inkling-2-Mini-Prime \
       --venv /path/to/vllm/.venv \
       --served-model-name Inkling-2-Mini-Prime
     ```

2. **`OpenUncensored/Inkling-2-Mini-Uncensored` — Verified 100% vLLM Drop-In & `40/40` Coding Battery Winner (`18.80 GiB` with `mtp.safetensors`):**
   - Preserves native **`F8_E4M3`** NVFP4 scale tensors, boots cleanly in 69 s at full `262,438` KV tokens, passes **`262,080`-token admission (`199 / 180 MiB` free)**, matches Base speed (`83.03` @ 1s, **`263.88 tok/s`** @ 8s / **`175.34` batch**, `69.27` @ 95k), passes tool-calling & `99.67%` prefix cache, scores **`0/5` refusals** on authorized security-engineering prompts, and achieves a **perfect `40/40` (`100%`, `0` loops)** on the 40-slot `fixture-v2` coding battery!
   - **WARNING on `dealignai/Inkling-2-Mini-UNCENSORED-NVFP4` (vLLM boot bug):** fails vLLM weight loading with `ValueError: model.layers.0.mlp.experts.w13_weight_scale: checkpoint dtype torch.uint8 != torch.float8_e4m3fn` because scales were exported with dtype tag `U8`. Use **`OpenUncensored/Inkling-2-Mini-Uncensored`** instead for vLLM!

3. **`sergiogmn/Inkling-2-Mini-Cyber-LoRA` (`6.6 MiB` BF16 `o_proj` adapter) — Exact vLLM Fix Verified:**
   - Targets **only** the 20 BF16 `layers.{4..23}.self_attn.o_proj.linear` projections (`r=16, alpha=32`) — zero NVFP4 expert edits!
   - **Two verified gotchas on vLLM + 16 GB cards:**
     1. **VRAM:** On `262k-s8`, default `cudagraph_specialize_lora=True` exceeds 16 GB by ~20 MiB. Running on `200k-dspark-s16` with `"cudagraph_specialize_lora": false` in `--compilation-config` fits cleanly with **`299 / 280 MiB` free VRAM**.
     2. **PEFT vs vLLM module name mismatch:** Upstream HF/PEFT names the projection `self_attn.o_proj.linear`, whereas vLLM's `Inkling2` model expects **`wo_ud`** (`ValueError: expected target modules in {'wk_dv', 'wq_du', 'wo_ud', 'wv_dv', 'gate_attn', 'wr_du', 'attn_sink_proj'}`).
   - **Verified 5-line remap fix:** renaming `.self_attn.o_proj.linear.` → `.self_attn.wo_ud.` in `adapter_model.safetensors` and setting `"target_modules": ["wo_ud"]` in `adapter_config.json` lets vLLM boot cleanly in 70 s and register `model="cyber"` natively alongside NVFP4 + DSpark!

---

## 2. Full Community Compatibility Matrix

### Drop-In NVFP4 + DSpark Compatible (`deploy.sh` works unchanged)

| Hugging Face Repo | Status on 2× RTX 4060 Ti (vLLM) | Focus / Real Problem Solved |
|---|---|---|
| `thinkingmachines/Inkling-2-Mini` | **Verified PASS (`262k` & `200k`, `39/40`, `334.1 tok/s`)** | Official base NVFP4/MXFP8 + `mtp.safetensors` (DSpark) |
| `nokeepai/Inkling-2-Mini-Prime` | **Verified PASS (`262k` & `200k`, `39/40`, `350.8 tok/s` @ 16s / `315.0` @ 8s)** | Cuts wasted over-thinking tokens by `55–82%`, boosts DSpark acceptance to `54%`, `1.89×–2.72×` faster real coding |
| `OpenUncensored/Inkling-2-Mini-Uncensored` | **Verified PASS (`262k`, `40/40` `100%`, `263.9 tok/s` @ 8s)** | Directional ablation on BF16 attention projections preserving native `F8_E4M3` NVFP4 experts (`0/5` security refusals, zero coding loss) |
| `dealignai/Inkling-2-Mini-UNCENSORED-NVFP4` | **FAILS vLLM boot (`U8` scale dtype bug)** | Exported NVFP4 scales as `uint8` instead of `float8_e4m3fn` — use `OpenUncensored` instead for vLLM |
| `harness-hub/Inkling-2-Mini-pi-adapted` | Community (untested here) | Coding and autonomous agent fine-tune |

### Authorized Cybersecurity / Red-Team Engineering Track

| Hugging Face Repo | Format | Serving Notes |
|---|---|---|
| `sergiogmn/Inkling-2-Mini-Cyber-LoRA` | PEFT LoRA (`6.6 MiB`, BF16 `o_proj` only) | Boots & registers `model="cyber"` natively in vLLM (`200k-s16`, `299/280 MiB` free) after remapping `.self_attn.o_proj.linear.` → `.self_attn.wo_ud.` + `"cudagraph_specialize_lora": false` |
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
