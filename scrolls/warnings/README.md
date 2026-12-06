# Negative-Result Scrolls (Warnings)

> *Publishing what broke saves the entire community more compute, watts, and hours than cherry-picking only winning charts.*

Every entry below was observed firsthand during live Alexandria hardware and router bring-up.

---

### `scroll:warnings/vast-spoofed-geo-cn@1` — Spoofed Geolocation on Rental GPUs
- **Observed:** Some marketplace GPU hosts advertised outside mainland China actually routed through restricted networks with severed Hugging Face / PyPI / registry connectivity or extreme packet loss, stalling cold-start worker builds and causing silent canary failures.
- **Guardrail:** Always run the deterministic 3-prompt admission canary ([`../../canaries.json`](../../canaries.json)) plus egress/latency checks before registering any GPU node into a live `alex-*` pool, and filter out unreliable host IDs in [`../../jerry-pools.json`](../../jerry-pools.json).

---

### `scroll:warnings/cmp170hx-40gb-vs-64gb@1` — CMP 170HX 40GB vs 64GB Memory Trap
- **Observed:** Two physically similar `CMP 170HX` boards circulate on rental marketplaces — `40 GB` HBM2e and `64 GB` modded boards. The `40 GB` board cannot hold the `Qwen4-35B-A3B` pure BF16 KV high-concurrency profile that reaches `2,669.1 tok/s` (`$0.045/1M`) on `CMP 170HX 64GB`.
- **Guardrail:** Explicitly filter `gpu_ram >= 60000` (MiB) in [`../../jerry-pools.json`](../../jerry-pools.json) when provisioning `alex-eco` on CMP 170HX nodes.

---

### `scroll:warnings/sglang-sm80-fp8-ple@1` — SGLang Ampere (SM80) FP8-PLE Crash Without Patch
- **Observed:** Stock SGLang kernels assume native FP8 tensor core paths (`SM89`/`SM90`/`SM120`) for Qwen4's 20B Per-Layer Embedding (PLE) / linear-attention hybrid layers, failing or severely degrading on Ampere `SM80` cards (`CMP 170HX`, `A100`).
- **Guardrail:** Use our verified `SM80` patch and pre-baked multi-arch (`sm_80;sm_89;sm_120`) worker build specs in [`../../models/qwen4/`](../../models/qwen4/README.md) and [`../../tools/worker-images/`](../../tools/worker-images/README.md).

---

### `scroll:warnings/litellm-v1-112-2-db-pricing-strip@1` — LiteLLM v1.112.2 Silently Strips `model_info`-Only Pricing on `/model/new`
- **Observed:** When dynamically registering models into LiteLLM v1.112.2 via `POST /model/new` (DB-backed mode), passing `input_cost_per_token`, `cache_read_input_token_cost`, and `output_cost_per_token` **only** inside `model_info` caused LiteLLM to persist `$0.0000 / 1M` on all 16 live models — silently billing `$0.00` unless read back and verified!
- **Guardrail:**
  1. [`../../tools/alex-roster/generate_litellm_pricing.py`](../../tools/alex-roster/generate_litellm_pricing.py) emits all three pricing fields inside **both** `litellm_params` and `model_info` (enforced by unit test `test_fish_audio_and_internal_models_never_emit_to_public_litellm`).
  2. Always verify live DB deployments with a read-back check (`GET /model/info`) **and** a live completion checking the `x-litellm-response-cost` HTTP header.

---

### `scroll:warnings/eco-pool-cot-leak-into-content@1` — Reasoning Chain-of-Thought Leaking Into User `content` Without `--reasoning-parser` *(Resolved)*
- **Observed:** On `2026-12-05`, our first live run of [`../../intelligence-score/eval_gate.py`](../../intelligence-score/eval_gate.py) against `https://llm.automagik.si/v1` (raw receipt: [`../../intelligence-score/baselines/2026-12-05-qwen4-live-baseline.json`](../../intelligence-score/baselines/2026-12-05-qwen4-live-baseline.json)) passed `alex` (`5/5`, `420.3 tok/s`) and `alex-fast` (`3/3`, `476.0 tok/s`) cleanly, while immediately catching `alex-eco` / `alex-free` / `alex-cx` leaking raw English thinking traces directly into `delta.content` (`reasoning_tokens: 0`) whenever the backing SGLang SM80 worker omitted `--reasoning-parser qwen4 --tool-call-parser qwen4`.
- **Resolved (`2026-12-05`):** Zero-downtime rolling restart across all eco workers with `--reasoning-parser qwen4 --tool-call-parser qwen4`, plus permanent guards in `tools/worker-images/entrypoint.sh` and `tools/worker-images/canary_runner.py` blocking `<think>` leaks at admission. Post-fix live re-run ([`2026-12-05-qwen4-live-post-fix.json`](../../intelligence-score/baselines/2026-12-05-qwen4-live-post-fix.json)) flipped `alex-free` (`3/3`, `110.3 tok/s`) and `alex-cx` (`2/2`, `109.1 tok/s`) to **100% PASS** with zero CoT leaks across all 6 roles.
- **Guardrail:** Always run `intelligence-score/eval_gate.py` (with `max_tokens >= 1024` for reasoning models plus strict Portuguese CX checks) against every pool after deploy.

---

### `scroll:warnings/sglang-enable-cache-report-billing@1` — SGLang Defaults to `enable_cache_report=False` (Silently Hides 90% Prefix-Cache Discounts!) *(Mitigation Landed in Recipes)*
- **Observed:** On `2026-12-05`, our 548-request live cluster saturation sweep ([`2026-12-05-CLUSTER-SATURATION-REPORT.md`](../../intelligence-score/cluster-capacity/2026-12-05-CLUSTER-SATURATION-REPORT.md)) pushed ~580K shared 8K prefix tokens through our 4× SM80 SGLang workers and measured **`cached_tokens: 0.02%`**. Inspecting live SGLang `server_args` revealed that SGLang defaults to `enable_cache_report: False` — meaning even when RadixAttention hits cache in VRAM, SGLang omits `prompt_tokens_details.cached_tokens`, causing downstream OpenAI gateways (LiteLLM / `arca-roster`) to bill users **10× full input price** instead of our 90%-discounted cache-read rate (`$0.0156/1M`)!
- **Mitigation Landed (`2026-12-05`):** Added `--enable-cache-report` across all 6 SGLang worker recipes in [`tools/worker-images/entrypoint.sh`](../../tools/worker-images/entrypoint.sh) and [`models/qwen4/deploy.sh`](../../models/qwen4/deploy.sh), and enforced `prefix_cache_hit_below_pct: 70.0` as an automatic Arca canary rollback trip in [`runtime/network-resilience-spec.json`](../../runtime/network-resilience-spec.json) and [`runtime/resilience.py`](../../runtime/resilience.py).
- **Guardrail:**
  1. Always pass `--enable-cache-report` on every SGLang worker launch (`tools/worker-images/entrypoint.sh`).
  2. Put prefix-affinity / cache-aware routing (`sgl-router` or [`runtime/resilience.py`](../../runtime/resilience.py) bounded-load consistent hashing) in front of multi-GPU SGLang pools so shared prefixes stop thrashing across round-robin workers.

---

### `scroll:warnings/sgl-router-local-model-path-blind-radix@1` — `sgl-router --policy cache_aware` Goes Blind When Workers Serve Local `/data/...` Model Paths
- **Observed:** On `2026-12-05`, diagnosing the `0.02%` prefix-cache hit rate from our 548-request saturation sweep uncovered a second silent failure right alongside `enable_cache_report=False`: even when `sgl-router` (`smg`) is explicitly started with `--policy cache_aware` (Radix-tree prefix routing), workers launched against pre-downloaded local directories (`--model-path /data/<model-dir>`) report `model_path: "/data/<model-dir>"` on `/get_model_info`. Without an explicit tokenizer path or Hugging Face repo ID, `sgl-router` attempts to download `"/data/<model-dir>"` from Hugging Face Hub, receives `HTTP 404`, fails tokenizer initialization, and silently degrades its Radix-tree router to blind request distribution — turning an intended 80–95% prefix-cache hit pool into near-0% cache thrashing with no hard startup crash!
- **Guardrail:**
  1. Always pass an explicit `--tokenizer-path` (either a local path mounted on the router or the canonical Hugging Face repo ID) to `sgl-router --policy cache_aware`, or advertise a resolvable HF model ID on `/get_model_info`.
  2. Pair with `--enable-cache-report` on every SGLang worker and enforce `prefix_cache_hit_below_pct: 70.0` in [`runtime/network-resilience-spec.json`](../../runtime/network-resilience-spec.json) / [`runtime/resilience.py`](../../runtime/resilience.py) so a blind router immediately trips canary rollback before reaching 100% traffic.
