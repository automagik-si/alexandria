# `ukisai/Swift-Qwen4-35B-A3B` — Attested Serving Recipe on 1× RTX PRO 6000 96GB (`SM120`)

- **Recipe ID:** `swift-qwen4-35b-a3b/rtx-pro-6000-96gb/vllm-fp8-bf16kv-262k-mtp3`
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
  - Full `262,144` context admitted with **`11,832 MiB` VRAM headroom** (`78×` above the `150 MiB` floor; `1,665,501` KV cache tokens / `6.35` max concurrency at full 262K)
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
| **Long-Context Prefill (`57,037` prompt tok)** | **`26,211.9 tok/s`** | `2,176.0 ms` (`2.18 s`) TTFT, `advertised_max_model_len = 262,144` |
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

## 7. Matched Vanilla A/B Protocol (`Qwen/Qwen4-35B-A3B-FP8`)

For a strict apples-to-apples Realism Mark v2.0 / benchmark A/B comparison (`high` and `xhigh`), swap **only** the model path (`Qwen/Qwen4-35B-A3B-FP8`) and `--served-model-name Qwen/Qwen4-35B-A3B-FP8` while keeping every other flag (`vllm/vllm-openai:qwen4`, `VLLM_USE_RUST_FRONTEND=1`, `--dtype bfloat16 --kv-cache-dtype auto`, `--max-model-len 262144`, `MTP=3`, `--reasoning-parser qwen4`, `--enable-auto-tool-choice --tool-call-parser qwen4`, sampling parameters, and hardware) 100% identical.
