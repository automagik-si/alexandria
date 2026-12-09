# Context Tax Calibrated for Alex (`4K → 239K`)

Empirical calibration of Rogerio Chaves / LangWatch's [*The Context Tax: When to Compact Your Coding Agent*](https://langwatch.ai/blog/context-tax-when-to-compact) (2,451 sessions, 287,748 traced Claude Code API calls, 873 compactions) against live measurements on **Alex** (`Qwen/Qwen4-35B-A3B`, `NVFP4` weights + `fp4_e4m3_block16` KV cache + SGLang RadixAttention, `262,144` context window).

## Key Findings

1. **Zero Retrieval or Verbatim-Edit Cliff Through `234K` Tokens (184 Trials, 0 Errors):**
   - **RULER-4 (`4K → 203K`, 112 trials):** `99.1%` overall mean (`100.0%` on Multi-Key NIAH, Frequent-Word Aggregation, and 3-Stage Policy Override at every length; `97.5%` overall at `203,115` tokens; flat `~11,000 tok/s` prefill).
   - **Agentic Stress Suite (`16K → 234K`, 72 trials):** **`100.0%`** across every length up to **`234,467` tokens** on character-for-character code editing under noisy tool logs (`verbatim_edit`), zero-lexical-overlap semantic retrieval (`nolima_sem`), and conflicting commit overrides (`multi_override`).

2. **LangWatch's `C^2.55` Tax Is a Cloud API Billing Artifact — Self-Hosted Radix Cost Stays Flat (`169×` Cheaper at `239K`):**
   - On per-token cloud APIs, cached input tokens are still billed on every tool call (`$0.0166 → $0.0772/step` across `38K → 239K`).
   - On Alex (`3:1` GDN linear attention + sparse QSA + `fp4_e4m3_block16` RadixAttention), simulating LangWatch's exact `+1,470` fresh tokens/step loop delivers **`95.5% → 99.3%` Radix cache hit**, **`0.339 s → 0.580 s` warm TTFT**, **`70–110 tok/s` decode**, and flat marginal GPU cost (**`$0.00046–$0.00056/step`** — **`169.2×` cheaper** at `239K`).

3. **LangWatch's Verbatim-Tail Compaction Thesis Confirmed (`50% → 100%` Recovery at `160K`):**
   - Compressing `161K → 4.0K` (lossy summary only, matching LangWatch's `0.8%` survival) drops recent verbatim code-edit accuracy from **`100.0% → 0.0%`** (`50.0%` combined).
   - Preserving a **`32K` verbatim tail** alongside the `4K` digest (`32.0K` total) restores **`100.0%` combined accuracy** while cutting KV occupancy **`5.0×`** and cold prefill **`4.6×`** (`10.52 s → 2.27 s`).

4. **Radix-Native Compaction Policy (Alex Harness):**
   - Publish **`262,144`** context at the server so un-compacted/external callers never fail, and run dynamic **Radix-aware compaction** in the Rust harness: ride warm prefixes (`>=90%` hit, `<50%` KV pressure) up to **`200K–240K`**; compact immediately to **`4K digest + 32K–60K verbatim tail`** when a prefix is evicted (`<30%` hit) or KV pressure rises (`>=70%`), keeping byte-identical `tools` and `tool_choice: "auto"` on warm-fork summarization (`97.7%–99.5%` Radix hit vs `0.0%` when `tool_choice: "none"` strips `<tools>`).

## Reproduce

```bash
python3 intelligence-score/context-tax/run_ruler_curve.py --url http://127.0.0.1:8000/v1/chat/completions --out /tmp/ruler4.json
python3 intelligence-score/context-tax/run_langwatch_calibration.py --url http://127.0.0.1:8000/v1/chat/completions --out /tmp/langwatch.json
```

## Attribution

- Rogerio Chaves, *The Context Tax: When to Compact Your Coding Agent*, LangWatch (August 2, 2026): https://langwatch.ai/blog/context-tax-when-to-compact
