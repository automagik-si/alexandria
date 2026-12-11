# Alex & Alexandria — Architecture, Provenance & Verifiable Benchmark Receipts

> **Publication Status:** Published (`2026-12-11 UTC`) with deterministic SHA-256 receipts.
> **Evidence Boundary:** Public source code and verbatim SHA-256 experiment receipts below support describing Alex as an open-source Rust agent runtime (`automagik-si/alex`) and a `Qwen/Qwen4-35B-A3B`-derived serving stack with an in-engine Watch Your Norms Eq. 4 calibration hook (`sglang_norm_topk_hook.py`) and crash-tested atomic expert-splice tooling (`splice.rs`). Alexandria does **not** claim to have trained new foundation weights from scratch, and reserves **"verified"** strictly for completed deterministic checks (unit tests, SHA-256 parity, and E0-C1 proofs).

---

## 1. End-to-End Serving & Atomic Expert-Splice Architecture

```mermaid
flowchart LR
    Req["Client Request"] --> Harness["Rust Harness & Policy<br/>(automagik-si/alex:<br/>DataGuard + Vault + SimWorld)"]
    Harness --> Router["Optional Request Router<br/>(Session Affinity / Cache-Aware)"]
    Router --> SGLang["SGLang Serving Engine<br/>(RadixAttention + CUDA Graphs)"]
    SGLang --> Base["Qwen4-35B-A3B Base Checkpoint<br/>(Alibaba Apache-2.0 Weights)<br/>+ In-Layer Eq. 4 token_alpha Hook<br/>(sglang_norm_topk_hook.py)"]
    Base --> Splice["Optional .axp Atomic Expert Splice<br/>(Registered Expert Tensors via splice.rs)"]
    Splice --> Grader["Grader & SHA-256 Receipt<br/>(intelligence-score/receipts/MANIFEST.json)"]

    subgraph AXP["Side Path: .axp Atomic Build & Crash-Tested Activation (Distinct from Live Worker Reload)"]
        direction LR
        Build["Build & Hash .axp<br/>Expert Payload"] --> Stage["Stage & Fsync<br/>(splice.rs)"]
        Stage --> Rename["Atomic Rename &<br/>Anchor Update"]
        Rename --> Swap["Current Symlink Swap<br/>(Crash-Tested: crash.rs)"]
    end

    Swap -.->|"Atomic Checkpoint Pointer Commit"| Splice
```

**Important architectural boundaries:**
- **Inherited base weights vs. Alex runtime code:** All language modeling foundation weights come from upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0). Alex contributes the Rust agent runtime, policy/vault primitives, SGLang in-layer norm-calibration hook, and atomic checkpoint-activation tooling.
- **Atomic checkpoint activation vs. live worker adoption:** `plugins/expert/src/splice.rs` performs atomic staging, `fsync`, rename, anchor update, and symlink swap (covered by failpoint tests in `plugins/expert/tests/crash.rs`). Live worker drain, checkpoint reload, and time-to-first-healthy response are tracked as a separate operational boundary.
- **Cryptography scope:** `plugins/vault/src/crypto.rs` implements ML-DSA-87 / SLH-DSA algorithm paths following FIPS 204; an open-source algorithm implementation does **not** imply NIST CMVP cryptographic module validation.

---

## 2. Provenance Table: Inherited Assets vs. Alex Open-Source Contributions

| Layer / Component | Owner / Origin | License | Public Source / Reference | Role & Boundary |
|---|---|---|---|---|
| **Foundation Weights** (`Qwen/Qwen4-35B-A3B`) | Alibaba / Qwen (Inherited Upstream) | Apache-2.0 | [HF Model Card](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Base 35B-A3B MoE checkpoint (`k=8` native); official AA v5.0.2 solo base anchor = **`24.71`** (rounded display `25`). |
| **Norm-Preserving Eq. 4** (*Watch Your Norms*) | Ebing & Glavaš, EMNLP 2026 (Upstream Paper) | Academic | [arXiv:2612.13386](https://arxiv.org/abs/2612.13386) | Credited for the test-time routing-norm scaling equation (Eq. 4). |
| **In-Layer SGLang Hook & `k=16` Expansion** | Alexandria / Alex Contribution | Apache-2.0 | [`sglang_norm_topk_hook.py`](../tools/worker-images/sglang_norm_topk_hook.py) · [GitHub](https://github.com/automagik-si/alexandria/blob/dev/tools/worker-images/sglang_norm_topk_hook.py) · [Unit Tests](../tools/worker-images/test_sglang_norm_topk_hook.py) · [SGLang #57122](https://github.com/sgl-project/sglang/issues/57122) | Applies token-level Eq. 4 (`token_alpha`) inside SGLang MoE TopK routing with CUDA-graph compatibility and `k=16` expansion ablations. |
| **Atomic `.axp` Expert Splice** | Alex Contribution (`automagik-si/alex`) | Apache-2.0 | [`plugins/expert/src/splice.rs`](https://github.com/automagik-si/alex/blob/dev/plugins/expert/src/splice.rs) · [`plugins/expert/tests/crash.rs`](https://github.com/automagik-si/alex/blob/dev/plugins/expert/tests/crash.rs) | Atomic stage, fsync, rename, anchor update, symlink swap, and crash-recovery tests for expert-slot updates. |
| **DataGuard Contract** | Alex Contribution (`automagik-si/alex`) | Apache-2.0 | [`crates/alex-protocol/src/dataguard.rs`](https://github.com/automagik-si/alex/blob/dev/crates/alex-protocol/src/dataguard.rs) | Policy contract for data boundaries and guard verification inside the Rust harness. |
| **Vault Dual PQ Crypto** | Alex Contribution (`automagik-si/alex`) | Apache-2.0 | [`plugins/vault/src/crypto.rs`](https://github.com/automagik-si/alex/blob/dev/plugins/vault/src/crypto.rs) | ML-DSA-87 / SLH-DSA dual signing implementation (not FIPS CMVP module-validated). |
| **SimWorld Deterministic Replay** | Alex Contribution (`automagik-si/alex`) | Apache-2.0 | [`plugins/simworld`](https://github.com/automagik-si/alex/tree/dev/plugins/simworld) | Deterministic simulation environment and replay harness for agent runtime validation. |
| **Canonical Benchmark Feeds** | Alexandria Contribution | CC-BY-4.0 / Apache-2.0 | [`alex-bench.json`](../intelligence-score/alex-bench.json) · [`ALEX-BENCH.md`](../intelligence-score/ALEX-BENCH.md) · [`MANIFEST.json`](../intelligence-score/receipts/MANIFEST.json) | Published feeds and verbatim SHA-256 receipts (feed is **published**; **verified** applies strictly to completed deterministic checks). |

---

## 3. Verbatim Public SHA-256 Receipts & Transparent Caveats

All four raw JSON receipts are committed verbatim under [`intelligence-score/receipts/`](../intelligence-score/receipts/MANIFEST.json) and indexed in [`intelligence-score/receipts/MANIFEST.json`](../intelligence-score/receipts/MANIFEST.json).

Verify every file's byte-exact SHA-256 locally in one command:

```bash
sha256sum intelligence-score/receipts/exp_e0_r7_pareto_and_e0c5.json \
          intelligence-score/receipts/e0_k16_and_w1_receipt.json \
          intelligence-score/receipts/k16_xhigh_token_alpha_receipt.json \
          intelligence-score/receipts/exp_k3b_stemkey_scorecard_v2.json
```

| Receipt File | Exact SHA-256 | Bytes | Key Reported Results | Transparent Caveats |
|---|---|---:|---|---|
| [`exp_e0_r7_pareto_and_e0c5.json`](../intelligence-score/receipts/exp_e0_r7_pareto_and_e0c5.json) | `e6758a24435e552cbbb88dcb1a67897ec905f69e3a5afea9ad8a891e139b35c7` | `11016` | **6/6 E0-C1 override proofs passed** (`k in {1,2,4,8,16,24}`, `observed_k == requested_k`); 14 NVFP4 2D Pareto cells (`n=210`). | E0-C5 byte-model check and `B=32` speed points ran with `ignore_eos=False` (early-exit artifact); use `e0_k16_and_w1_receipt.json` for clean `ignore_eos=True` `B={1,8,32}` speed measurements. |
| [`e0_k16_and_w1_receipt.json`](../intelligence-score/receipts/e0_k16_and_w1_receipt.json) | `51bafb276bf42e60bf7f80d48eb3067618e0300f06a0d089122e6b19cdb8e304` | `9450` | Clean `ignore_eos=True` speed (`k=8` vs `k=16`: `+5.4%` B=1, `+2.2%` B=8, `+0.8%` B=32); `k=16 + Eq. 4 token_alpha` high effort: **`157/210 (74.76%)`**, PT-BR **`85.0%`**, `846.6` mean out tok (`-17.7%` vs `k=8` `1,028.8`), **`$0.00117`** Direct GPU cost/solved (pre-margin, RP); `k=4` rescue `+13.34 pp`. | Speed rows compare across `k` (`k=8` vs `k=16`); paired hook off-vs-on at equal `k` is pending. `n=210` totals are team-reported aggregates without published paired item-level uncertainty. |
| [`k16_xhigh_token_alpha_receipt.json`](../intelligence-score/receipts/k16_xhigh_token_alpha_receipt.json) | `717b8c98804e40a13e66caad40e3930daf395a86fd2cf5b9ce197673aac52eff` | `1009` | `k=16 + Eq. 4 token_alpha` `xhigh` effort: **`161/210 (76.67%)`**, GSM8K `98.33%`, Polyglot `55.0%`, PT-BR `80.0%`, Tool JSON `77.5%`, `1,311.1` mean out tok (`-8.8%` vs `xhigh std` `1,438.3`), **`$0.001799`** (`$0.00180`) Direct GPU cost/solved (pre-margin, RP). | AIME25 dropped from `66.67%` (plain `k=16 xhigh`) to `56.67%` (calibrated `k=16 xhigh`) on the 30-item slice; paired item-level matrix and multi-seed confirmatory holdout are pending. |
| [`exp_k3b_stemkey_scorecard_v2.json`](../intelligence-score/receipts/exp_k3b_stemkey_scorecard_v2.json) | `120642d08c8346834da9d63cffb07c3c81b289bb70e100504ba432480e7190e5` | `2696` | `StemKey-256-Deep` (`34.16 MiB`, zero-overlap 396/104 split, 4,961 sessions): **`R@5 = 94.23%`** vs `Qwen3-Embedding-0.6B` `93.27%`, `R@10 = 96.15%`; **Spin-Loop detector `200/200 TP` / `0/200 FP`**. | **Top-5/10 candidate retriever + reranker scope only:** `R@1 = 62.50%` (`MRR 0.7663`) vs `Qwen3-0.6B` `R@1 = 79.81%` (`MRR 0.8539`). **SoftGist M=8 held `EXPERIMENTAL`** (`n=40`, `17.5%` vs `15.0%` teacher / `10.0%` canary). L0 60Hz gate not shipped (`false`). |

---

## 4. Benchmark Methodology & Cost Honesty Disclosures

1. **AA Intelligence Index v5.0.2 (`24.75`, `self_evaluated_unverified`):**
   - Official solo base anchor (`Qwen/Qwen4-35B-A3B`) = **`24.71`** (rounded to `25` on AA's public display).
   - Measured public slice = **`15%`** of total AA weight (`AA-Omniscience v1.1`: accuracy `18.933% -> 19.67%` [`+0.074` pts], non-hallucination `79.564% -> 78.84%` [`-0.036` pts], net `+0.04` pts -> **`24.75`**).
   - Inherited weight = **`85%`** at `0.0` delta (`40%` public-runnable pending + `45%` private). No paired uncertainty is published for this imputed point estimate; Alex is **not** plotted as a verified AA frontier point.
   - **Production Comparator Footnote:** *"GPT-6 Luna xhigh is our primary production-effort comparator (AA 23.00). Luna max scores 28.00 on the same AA index."*

2. **AA Task Cost & Wall Time (Pending Matched Run):**
   - On AA's comparison snapshot (`2026-12-11`), `GPT-6 Luna xhigh` reports **`$0.10 / 5.1 min`** per task; stock `Qwen4-35B-A3B` reports **`$0.55`** (`~205.1K` output tokens/task; AA lists `27.3 min` on the comparison page and `22.3 min` on the model summary — snapshot date and endpoint must be pinned whenever quoting Qwen4 task wall time).
   - Alex's matched AA task cost and task time are **`null` (`pending_matched_run`, `is_frontier: false`)** until a matched multi-arm run is published.

3. **Direct GPU Cost (Pre-Margin) & Verbosity Honesty:**
   - `$0.0232 / $0.0466` per 1M input/output tokens (`$0.0291` on a 3:1 blend) is **Direct GPU cost (pre-margin)**. Customer gross margins have **not** been finalized and are **not** invented or included here.
   - Token-price arithmetic alone (`$0.0291` vs `$0.20/1M` GPT-6 Luna list = `6.87×` on a 3:1 blend) excludes both customer margin and output-token verbosity (`~205K` output tokens/task for stock Qwen4 on AA).
   - Verbosity-adjusted Direct GPU cost per solved task (pre-margin) on our published `n=210` E0 R7 / W1 receipts: **`$0.00117`** (`k=16 + Eq. 4`, high effort, `846.6` mean out tokens, `-17.7%` vs `k=8`) and **`$0.00180`** (`$0.001799`, `k=16 + Eq. 4`, xhigh effort, `1,311.1` mean out tokens, `-8.8%` vs `xhigh std`).
