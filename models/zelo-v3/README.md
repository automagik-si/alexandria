# `weunfold/zelo` v3 — Omni-Modal Brazilian Compliance, PII & Safe-Rewrite Guard (`4.54B`, Apache-2.0)

> **Base lineage:** Built on [`maritaca-ai/S5-nano`](https://huggingface.co/maritaca-ai/S5-nano) (revision `fe3a3581`, Apache-2.0), which Maritaca AI built on [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (Copyright 2026 Alibaba Cloud, Apache-2.0).
> **Weights & Code:** [`huggingface.co/weunfold/zelo`](https://huggingface.co/weunfold/zelo) · [`github.com/weunfold/zelo`](https://github.com/weunfold/zelo) · [`weunfold.ai/models/zelo/`](https://weunfold.ai/models/zelo/)

---

## 1. Architecture & Serving Recipe (Stock BF16 & Online FP8 — Zero Adapter Overhead)

- **Model class:** `Qwen3_5ForConditionalGeneration` (`4,539,265,536` params stock BF16; `mtp.*` omitted; `333,514,240`-param `Qwen3_5VisionModel` tower frozen and verified `297/297` tensors byte-identical to `maritaca-ai/S5-nano`).
- **Training method:** Rank-128 all-layer LoRA across all `200` Attention + Gated DeltaNet (`GDN`) + MLP linear modules -> CPT (14 official Brazilian legal/regulatory texts) -> DFT + zero-VRAM Base-KL -> SDFT (60 steps) -> GSPO/SAPO RLVR (100 scheduled steps, 11 applied) -> in-place merge -> **WISE-45** (`0.45 * FT + 0.55 * Base`).
- **Minimum library:** `transformers >= 5.19.0`. No `trust_remote_code` required.

### Verified SGLang Launch Commands (`sglang 0.0.0.dev1+g51d9f3de3`)

```bash
# BF16 (8.62 GB model weights; smoke-tested text + base64 vision)
python3 -m sglang.launch_server \
  --model-path weunfold/zelo \
  --served-model-name weunfold/zelo \
  --host 127.0.0.1 --port 30000 \
  --dtype bfloat16 --context-length 32768

# Online FP8 (5.93 GB model weights; vision tower & embeddings stay BF16)
python3 -m sglang.launch_server \
  --model-path weunfold/zelo \
  --served-model-name weunfold/zelo \
  --host 127.0.0.1 --port 30000 \
  --dtype bfloat16 --quantization fp8 --context-length 32768
```

> **Required request parameters:** All evaluated numbers use **non-thinking mode and greedy decoding**. Always pass `"temperature": 0` and `"chat_template_kwargs": {"enable_thinking": false}` on `/v1/chat/completions`.

---

## 2. Verified Silicon Receipts (`1× NVIDIA RTX PRO 6000 Blackwell Max-Q 96GB`, BF16)

| Track / Split | Key Metrics | Latency & Scope Notes |
| --- | --- | --- |
| **General & Vision Regression Checks** | `general_30`: **`27/30` (`90.00%`)** vs base `26/30` (`86.67%`); `prose_PPL`: `6.647` (base `6.252`); `vision_10`: **`10/10` (`100.0%`)** | 10 synthetic 640×260 rendered-text regression images (6 general + 4 PII spotting) |
| **Track 1 — `decide` (7Q System-1, `n=628×7`)** | Mean 7Q Acc **`97.11%`** · Verdict Acc **`96.97%`** (`95.83%` macro-F1) · `95.70%` kept at val-fitted 1%-error thresholds | Realised test error `0.49%–3.03%` (`3.03%` on verdict); `258.85 ms` p50 (`eval_code_readout_decide` readout) |
| **Track 2 — `test_pii_br_real` (`n=213`)** | Verdict **`96.24%`** · Typed Span F1 **`88.29%`** (`98.08%` verbatim) | `46.52 ms` p50 (`bs=24`) / `241.90 ms` (`bs=1`) |
| **Track 2 — `test_anonymed_br` (`n=299`)** | Verdict **`100.00%`** · Typed Span F1 **`93.35%`** (`99.53%` verbatim) | `155.83 ms` p50 (`bs=24`) |
| **Track 2 — `test_compliance_br` (`n=116`)** | Verdict **`89.66%`** (`85.91%` macro-F1) · `BLOCK` prec `100%` / recall `80.95%` (12/63 missed) · `ESCALATE` F1 `100%` · span prec `40.0%` | `78.02 ms` p50 (`bs=24`) / `838.69 ms` (`bs=1`) |
| **Track 2 — `holdout_br_agentic_pii` (OOD, `n=354`)** | Verdict **`92.66%`** · Typed Span F1 **`83.49%`** (`83.85%` untyped, `96.42%` verbatim) | Best span F1 of arms tested (`+2.64pp`–`+3.77pp` over `GLiNER2-PII`, optimistic across 4 WISE weights; `GLiNER2-PII` FT leads verdict at `97.46%`) |
| **Track 2 — In-domain PT/EN (`n=6,000`)** | `test_pii_br` **`99.19%`** F1 · `test_pii_br_hard` **`98.00%`** F1 · `test_nemotron_en` **`97.66%`** F1 | `51.1–86.6 ms` p50 (`bs=24`) |
| **Track 3 — `rewrite` (`n=82`)** | Action Acc **`97.56%`** (`96.83%` macro-F1) · `OK` 1-token `100.0%` · `7/7` safety keyword pass · Body F1 `65.46%` | `99.97 ms` p50 (`bs=16`) / `808.89 ms` (`bs=1`) |
| **Live SGLang Smoke Test (`U4`)** | BF16 (`8.62 GB` weights): `OK` **`31.0 ms`**, `ESCALATE` **`144.1 ms`**, `MASK` `313.7 ms`, Vision **`339.3 ms`** · FP8 (`5.93 GB` weights): `MASK` **`240.9 ms`** | Exact released checkpoint (`transformers` bs=1: `8.455 GiB` loaded / `8.549 GiB` peak) |

### Honest Baseline Trade-Offs
- Single-task `vllm-sr/d3.1-nano` (`2.21B`) leads `decide`-only (`98.91%` vs `97.11%` at `84.0 ms`), `GLiNER2-PII` (`205M`) leads `test_pii_br_real` (`92.39%` vs `88.29%`) and `test_anonymed_br` (`96.31%` vs `93.35%`) at `11.5 ms`, and full fine-tuning (`Arm 2A`) leads in-domain compliance (`93.97%`) and rewrite body F1 (`96.26%`) while collapsing general ability (`3.33%`) and vision (`0%`). Zelo trades those single-task margins for one Apache-2.0 omni-modal checkpoint covering all three tracks plus vision at base general capability.
