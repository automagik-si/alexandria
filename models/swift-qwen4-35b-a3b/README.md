# `ukisai/Swift-Qwen4-35B-A3B` — Provisional Serving Profile on 1× RTX PRO 6000 96GB (`SM120`)

- **Recipe ID:** `swift-qwen4-35b-a3b/rtx-pro-6000-96gb/vllm-fp8-bf16kv-262k-mtp3` (**Provisional (`provisional-57k-probe`, `verified: false`)** — pending dedicated single-request `262,144`-token full-context admission receipt per [`CONTRIBUTING.md`](../../CONTRIBUTING.md))
- **Public Roster Tier:** `alex-swift` (in [`alex-catalog.json`](../../alex-catalog.json))
- **Base Lineage:** Post-trained fast-thinking derivative of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Apache-2.0`)
- **Attested Receipt:** [`attest_swift_fp8_mtp3.json`](./attest_swift_fp8_mtp3.json) (`sha256: 6666f58e001c3b8f0c6bf5896b050fc658d0def0ff8725189a3b4b293b9cc832`)

---

## 1. Pinned Checkpoints & License Hygiene (Audited Live 2026-12-11)

| Role | Hugging Face Repository | Pinned Revision (SHA) | License | Gated | Notes |
|---|---|---|---|---|---|
| **Attested FP8 Serving Checkpoint** | [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) | `c9ab7645f3b6189146df38466aa398f662292976` | `Apache-2.0` | `false` | `57 GB` on disk — native `128×128` block-FP8 routed MoE experts + exact BF16 attention weights + clean MTP head, zero re-quantization drift vs `Qwen/Qwen4-35B-A3B-FP8` |
| **BF16 Reference Checkpoint** | [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) | `b4be5d497ee6c2ac6312aa32f88fdfead364422e` | `Apache-2.0` | `false` | `105.1 GiB` full-precision BF16 reference weights |

Official sibling quantization repos published upstream (not separately attested by this receipt): `ukisai/Swift-Qwen4-35B-A3B-Basalt`, `ukisai/Swift-Qwen4-35B-A3B-GGUF`, `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`, and `ukisai/Swift-Qwen4-35B-A3B-MLX-{8bit,6bit,4bit}`.

---

## 2. Compliance & Hardware Attested

- **Engine:** `vllm/vllm-openai:qwen4` (`VLLM_USE_RUST_FRONTEND=1`, Blackwell `SM120` native FP8 + lossless MTP=3 self-speculative decoding)
- **Hardware Attested:** 1× NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB (`97,887 MiB`, CUDA driver `580.196.07`)
- **Compliance ([`CONTRIBUTING.md`](../../CONTRIBUTING.md)):**
  - Pure BF16 KV cache (`--kv-cache-dtype auto --dtype bfloat16`)
  - Native `128×128` block-FP8 routed MoE experts + exact BF16 attention weights
  - Startup `vllm:cache_config_info` in both verbatim receipts proves **`1,665,501` KV cache tokens** (`kv_cache_max_concurrency=6.353×` at `262,144`, `num_gpu_blocks=1690`, `cache_dtype=auto`) allocated inside **`86,055 MiB` VRAM** with **`11,832 MiB` headroom** (`78×` above the `150 MiB` floor)
  - Live long-context prompt sweep measured **`57,037` prompt tokens**; a dedicated single-request `262,144`-token full-context admission probe (per [`CONTRIBUTING.md`](../../CONTRIBUTING.md)) is honestly marked **`unmeasured / pending`** (never fabricated)
  - Tool calling (`--enable-auto-tool-choice --tool-call-parser qwen4`) verified `PASS`
  - Prometheus `/metrics` verified live (`76.6 KB` payload including `vllm:spec_decode_*` and `vllm:prefix_cache_*`)

---

## 3. Exact Reproducible Launch Command

```bash
docker run -d --name vllm-swift-qwen4 \
  --gpus all --ipc=host --network=host \
  -v /path/to/models:/models \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 \
  /models/Swift-Qwen4-35B-A3B-FP8 \
  --served-model-name ukisai/Swift-Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.90 \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --default-chat-template-kwargs '{"reasoning_effort": "xhigh"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --host 0.0.0.0 --port 8000
```

---

## 4. Author Sampling Protocol & `high` vs `xhigh` Effort Notes

### Recommended Author Sampling Parameters
- `temperature`: `1.0`
- `top_p`: `0.95`
- `top_k`: `20`
- `min_p`: `0.0`
- `presence_penalty`: `0.0`
- `repetition_penalty`: `1.0`
- `context_window`: `262,144`

### `high` vs `xhigh` Reasoning Effort Protocol
- **Default `xhigh`:** Served with `--default-chat-template-kwargs '{"reasoning_effort": "xhigh"}'` per upstream author guidance. According to the upstream author model card (**upstream author claim, not Alexandria-verified**), `low` effort dips below the base model on GPQA-Diamond (`82.22%` vs `84.24%`), whereas `Swift-Qwen4-35B-A3B` was specifically post-trained and evaluated for `xhigh`.
- **Per-Request Override Verified Bit-Identical:** Do not hard-lock requests to a single effort level; per-request `reasoning_effort` override was attested bit-identical across **both** top-level `reasoning_effort` and `chat_template_kwargs.reasoning_effort` (`low`, `high`, `xhigh`; defaults to `xhigh` when omitted).
- **Measured `high` vs `xhigh` Trade-Off (Attested):**
  - `c=1` coding 3-rep mean (`2,048` completion tokens): `high` **`208.08 tok/s`** (peak `212.87 tok/s`, TTFT `35.9 ms`) vs `xhigh` **`195.40 tok/s`** (peak `202.36 tok/s`, TTFT `35.4 ms`).
  - `c=1` uncapped math (`seed=42`): `high` generated `1,600` tokens in `6.03 s` (`265.3 tok/s`) vs `xhigh` `1,307` tokens in `4.96 s` (`263.7 tok/s`), bit-identical across top-level `reasoning_effort` and `chat_template_kwargs.reasoning_effort`.

---

## 5. Attested Performance & Telemetry

All measured values below come verbatim from [`attest_swift_fp8_mtp3.json`](./attest_swift_fp8_mtp3.json) (`sha256: 6666f58e001c3b8f0c6bf5896b050fc658d0def0ff8725189a3b4b293b9cc832`) and its companion silicon attestation log:

| Metric | Measured Value | Notes |
|---|---:|---|
| **Cold container boot to `/health`** | `208 s` | Includes `57 GB` FP8 load + CUDA graphs + MTP init |
| **`c=1` `xhigh` Decode (3-rep coding mean)** | **`195.40 tok/s`** | E2E `194.83 tok/s`, peak `202.36 tok/s`, TTFT `35.4 ms`, `1.572 J/tok` |
| **`c=1` `high` Decode (3-rep coding mean)** | **`208.08 tok/s`** | E2E `207.42 tok/s`, peak `212.87 tok/s`, TTFT `35.9 ms` |
| **`c=1` Uncapped Math (`high` vs `xhigh`, `seed=42`)** | **`265.3` / `263.7 tok/s`** | `high`: `1,600` tok (`6.03 s`) vs `xhigh`: `1,307` tok (`4.96 s`); bit-identical across both override paths |
| **`c=4` Aggregate Throughput** | **`515.48 tok/s`** | `128.87 tok/s` per stream; `4,096` tokens in `7.946 s` (`0.596 J/tok`) |
| **Long-Context Prefill (`57,037` prompt tok)** | **`26,211.9 tok/s`** | `2,176.0 ms` (`2.18 s`) TTFT; startup `vllm:cache_config_info` proves `1,665,501` KV tok (`6.353×` @ `262,144`, `num_gpu_blocks=1690`, `cache_dtype=auto`); dedicated single-request `262,144`-token admission probe is **`unmeasured / pending`** |
| **Lossless `MTP=3` Speculative Acceptance** | **`2.29 tok/step`** | `9,260` accepted / `7,177` drafts (`pos0=63.6%`, `pos1=39.6%`, `pos2=25.8%`) |
| **Peak VRAM / Min Headroom** | **`86,055 MiB` / `11,832 MiB`** | `150 ms` `nvidia-smi` telemetry (`477` samples, `97,887 MiB` total, `>= 150 MiB` floor `PASS`) |
| **Mean / Peak GPU Power & SM Clock** | **`307.1 W` / `473.8 W`** | Mean SM clock `2,413.0 MHz` |
| **Tool-Call Parser (`qwen4`)** | **`PASS`** | Valid `get_weather` structured function call + reasoning |
| **Per-Request Effort Override** | **`PASS`** | Verified bit-identical for top-level `reasoning_effort` & `chat_template_kwargs.reasoning_effort` |

---

## 6. Upstream Author Benchmark Claims (Not Alexandria-Verified)

> **Honesty note:** The quality deltas below are reported on the upstream `ukisai/Swift-Qwen4-35B-A3B` model card as **upstream author claims** against base `Qwen/Qwen4-35B-A3B` at `reasoning_effort="xhigh"`. They have **not** yet been independently reproduced by Alexandria.

- **Terminal-Bench 2.1 (upstream author claim):** `~77.12%` vs `70.11%` (`+7.0 pp`), `-54.2%` median / `-48.2%` mean thinking tokens, `2.5×` faster
- **LiveCodeBench (upstream author claim):** `72.16%` vs `65.03%` (`+7.1 pp`), `-40.5%` mean tokens
- **DeepSWE v1.1 (upstream author claim):** `53.39%` vs `52.21%` (`+1.2 pp`), `-25.5%` mean tokens
- **AIME 2026 (upstream author claim):** `95.33%` vs `94.00%` (`+1.33 pp`), `-30.6%` mean tokens
- **GPQA-Diamond `low` caveat (upstream author claim):** `82.22%` at `low` vs `84.24%` base (use `high` or `xhigh`)

---

## 7. Matched Vanilla Attestation (`qwen4-35b-a3b/rtx-pro-6000-96gb/vllm-fp8-bf16kv-262k-mtp3`)

For a strict apples-to-apples hardware and benchmark A/B comparison (`high` and `xhigh`), we ran the exact same container (`vllm/vllm-openai:qwen4`, `VLLM_USE_RUST_FRONTEND=1`), Pure BF16 KV (`262,144` ctx), lossless `MTP=3`, `qwen4` parsers, sampling parameters, and 1× NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB host, swapping **only** the checkpoint to vanilla `Qwen/Qwen4-35B-A3B-FP8`:

- **Recipe ID:** `qwen4-35b-a3b/rtx-pro-6000-96gb/vllm-fp8-bf16kv-262k-mtp3` (**Provisional (`provisional-57k-probe`, `verified: false`)** — excluded from verified recipe rankings pending single-request `262,144`-token admission receipt per [`CONTRIBUTING.md`](../../CONTRIBUTING.md))
- **Pinned Vanilla Checkpoint (audited live 2026-12-12):** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) @ `96ea0a8503cae69ab63ba4710bce595e50d2998e` (`Apache-2.0`, `gated=false`)
- **Attested Vanilla Receipt:** [`attest_vanilla_fp8_mtp3.json`](./attest_vanilla_fp8_mtp3.json) (`sha256: 5b7f9f7c2dc5aec5fe948ee0553a0d02a9e30ffd14e1cf79b7f076007d425ed8`)

### Exact Reproducible Vanilla Launch Command

```bash
docker run -d --name vllm-vanilla-qwen4 \
  --gpus all --ipc=host --network=host \
  -v /path/to/models:/models \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 \
  /models/Qwen4-35B-A3B-FP8 \
  --served-model-name Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.90 \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --default-chat-template-kwargs '{"reasoning_effort": "xhigh"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --host 0.0.0.0 --port 8000
```

### Bit-Identical Silicon & Throughput Parity Table (Swift vs Vanilla)

| Metric | Swift (`attest_swift_fp8_mtp3.json`) | Vanilla (`attest_vanilla_fp8_mtp3.json`) | Parity Notes |
|---|---:|---:|---|
| **KV Cache Pool / Max Concurrency (`262k`)** | `1,665,501` tok (`6.353×`) | `1,665,501` tok (`6.353×`) | Bit-identical startup `vllm:cache_config_info` (`num_gpu_blocks=1690`, `cache_dtype=auto`) |
| **Peak VRAM / Min Headroom** | `86,055 MiB` / `11,832 MiB` | `86,055 MiB` / `11,832 MiB` | Bit-identical (`>= 150 MiB` floor `PASS` during `57,037`-tok sweep) |
| **Mean / Peak GPU Power & SM Clock** | `307.1 W` / `473.8 W` (`2,413.0 MHz`) | `307.2 W` / `471.6 W` (`2,413.2 MHz`) | `150 ms` `nvidia-smi` (`477` vs `483` samples); idle GPU power not separately sampled (`null`) |
| **Long-Context Prefill (`57,037` prompt tok)** | `26,211.9 tok/s` (`2,176.0 ms` TTFT) | `26,177.0 tok/s` (`2,178.9 ms` TTFT) | Live sweep `57,037` tok; dedicated single-request `262,144`-token admission probe (`CONTRIBUTING.md`) is **`unmeasured / pending`** on both |
| **`c=1` `xhigh` Decode (3-rep mean / median)** | `195.40` / `198.96 tok/s` (`35.4 ms` TTFT) | `199.58` / `198.18 tok/s` (`38.4 ms` TTFT) | `1.572` vs `1.539 J/tok` |
| **`c=1` `high` Decode (3-rep mean / median)** | `208.08` / `206.50 tok/s` (`35.9 ms` TTFT) | `199.60` / `196.20 tok/s` (`32.4 ms` TTFT) | Per-request override verified `PASS` on both |
| **`c=4` Aggregate Throughput (`4,096` tok)** | `515.48 tok/s` (`128.87`/stream, `7.946 s`) | `505.08 tok/s` (`126.27`/stream, `8.110 s`) | `0.596` vs `0.608 J/tok` |
| **Lossless `MTP=3` Acceptance** | `2.29 tok/step` (`pos0=63.6%`, `pos1=39.6%`, `pos2=25.8%`) | `2.26 tok/step` (`pos0=63.0%`, `pos1=38.6%`, `pos2=24.5%`) | `9,260/7,177` vs `9,170/7,269` accepted/drafts |
| **Tool-Call Parser (`qwen4`)** | `PASS` | `PASS` | Structured `get_weather` + reasoning |

---

## 8. Matched Realism Mark v2.0 4-Suite A/B Results (`alex 0.5.0`, 20 Scenes Total)

All four 5-scene suites (`r-rain-window`, `r-glass-counter`, `r-wet-lot`, `dusk-regatta`, `last-call`; `concurrency=5`) ran back-to-back on the same attested 1× RTX PRO 6000 Blackwell Server Edition 96GB stack (`vllm/vllm-openai:qwen4`, Pure BF16 KV, `262k`, `MTP=3`, `alex 0.5.0`).

> **Honesty notice:** Conformance gates, coding wall time, generated tokens, GPU energy, and rendered WebGL FPS are measured across all 20 scenes. **Vanilla visual judge scores (`xhigh` and `high`) are currently `pending` (awaiting visual judge quota reset)** — do not draw a visual-quality A/B conclusion until Vanilla's visual judge completes.

### 4-Suite Summary

| Suite (Model · Effort) | Conformance | Coding Wall | Generated Tokens | Aggregate Tok/s | GPU Energy (Avg W) | Realtime (Avg FPS) | Visual Judge (`/100`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Swift `xhigh`** | **`5/5 PASS`** | **`3,292.5 s`** | **`2,154,277`** | `654.3 tok/s` | **`309.36 Wh`** (`339 W`) | **`4/5 RT`** (`261.1 FPS`) | `41.32` (5 scenes) |
| **Swift `high`** | `4/5 PASS` (`R2` Zero-Asset FAIL) | `2,031.3 s` | `1,047,231` | `515.6 tok/s` | `181.19 Wh` (`321 W`) | `3/5 RT` (`272.5 FPS` on 4 passing) | `38.88` (4 passing scenes) |
| **Vanilla `xhigh`** | **`5/5 PASS`** | `5,019.5 s` | `3,661,464` | `729.4 tok/s` | `494.67 Wh` (`355 W`) | `3/5 RT` (`150.6 FPS`) | **`pending`** (quota reset) |
| **Vanilla `high`** | **`5/5 PASS`** | `4,909.3 s` | `1,810,739` | `368.8 tok/s` | `354.13 Wh` (`260 W`) | `4/5 RT` (`129.7 FPS`) | **`pending`** (quota reset) |

### Headline Matched `xhigh` A/B Deltas (`5/5 PASS` vs `5/5 PASS`)
- **Coding wall time:** **`-34.4%`** (`3,292.5 s` vs `5,019.5 s`)
- **Generated tokens:** **`-41.2%`** (`2,154,277` vs `3,661,464`)
- **Measured GPU energy:** **`-37.5%`** (`309.36 Wh` vs `494.67 Wh`)
- **Average WebGL FPS:** **`1.73×`** (`261.1` vs `150.6 FPS`; `4/5 RT` vs `3/5 RT`)
- **Visual-quality A/B verdict:** **`pending`** until Vanilla's visual judge completes (Swift `xhigh` scored `41.32/100` across 5 scenes; Swift `high` scored `38.88/100` across 4 passing scenes with `R2 r-glass-counter` failing the Zero-Asset conformance gate).

### Public Realism Mark v2.0 Run Links

| Scene | Swift `xhigh` | Swift `high` | Vanilla `xhigh` (judge pending) | Vanilla `high` (judge pending) |
|---|---|---|---|---|
| **R1 (`r-rain-window`)** | [`270.5 FPS` · `2089s`](https://realism.automagik.si/runs/r-rain-window/20261212-021223_alex_local-swift-qwen4-35b-a3b-fp8) | [`174.3 FPS` · `1423s`](https://realism.automagik.si/runs/r-rain-window/20261212-030508_alex_local-swift-qwen4-35b-a3b-fp8) | [`234.6 FPS` · `3827s`](https://realism.automagik.si/runs/r-rain-window/20261212-044559_alex_qwen-qwen4-35b-a3b-fp8) | [`95.0 FPS` · `1833s`](https://realism.automagik.si/runs/r-rain-window/20261212-061919_alex_qwen-qwen4-35b-a3b-fp8) |
| **R2 (`r-glass-counter`)** | [`537.1 FPS` · `2463s`](https://realism.automagik.si/runs/r-glass-counter/20261212-021226_alex_local-swift-qwen4-35b-a3b-fp8) | `FAIL` (Zero-Asset, `1354s`) | [`95.0 FPS` · `3930s`](https://realism.automagik.si/runs/r-glass-counter/20261212-044602_alex_qwen-qwen4-35b-a3b-fp8) | [`156.2 FPS` · `1946s`](https://realism.automagik.si/runs/r-glass-counter/20261212-061938_alex_qwen-qwen4-35b-a3b-fp8) |
| **R3 (`r-wet-lot`)** | [`149.4 FPS` · `2854s`](https://realism.automagik.si/runs/r-wet-lot/20261212-021228_alex_local-swift-qwen4-35b-a3b-fp8) | [`114.6 FPS` · `2030s`](https://realism.automagik.si/runs/r-wet-lot/20261212-030521_alex_local-swift-qwen4-35b-a3b-fp8) | [`98.5 FPS` · `4862s`](https://realism.automagik.si/runs/r-wet-lot/20261212-044603_alex_qwen-qwen4-35b-a3b-fp8) | [`175.9 FPS` · `2041s`](https://realism.automagik.si/runs/r-wet-lot/20261212-061946_alex_qwen-qwen4-35b-a3b-fp8) |
| **C1 (`dusk-regatta`)** | [`144.8 FPS` · `2541s`](https://realism.automagik.si/runs/dusk-regatta/20261212-021230_alex_local-swift-qwen4-35b-a3b-fp8) | [`173.6 FPS` · `1869s`](https://realism.automagik.si/runs/dusk-regatta/20261212-030541_alex_local-swift-qwen4-35b-a3b-fp8) | [`143.6 FPS` · `3950s`](https://realism.automagik.si/runs/dusk-regatta/20261212-044638_alex_qwen-qwen4-35b-a3b-fp8) | [`95.9 FPS` · `2653s`](https://realism.automagik.si/runs/dusk-regatta/20261212-061954_alex_qwen-qwen4-35b-a3b-fp8) |
| **C2 (`last-call`)** | [`203.5 FPS` · `3292s`](https://realism.automagik.si/runs/last-call/20261212-021258_alex_local-swift-qwen4-35b-a3b-fp8) | [`627.6 FPS` · `1745s`](https://realism.automagik.si/runs/last-call/20261212-030603_alex_local-swift-qwen4-35b-a3b-fp8) | [`181.2 FPS` · `5018s`](https://realism.automagik.si/runs/last-call/20261212-044644_alex_qwen-qwen4-35b-a3b-fp8) | [`125.6 FPS` · `4908s`](https://realism.automagik.si/runs/last-call/20261212-061959_alex_qwen-qwen4-35b-a3b-fp8) |
