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

### `scroll:warnings/sgl-router-local-model-path-blind-radix@1` — `sgl-router --policy cache_aware` Goes Blind on Local `/data/...` Paths (and Directory `--tokenizer-path` Crashes on Qwen4 `chat_template.jinja`)
- **Observed (`2026-12-05` → `2026-12-06`):** Diagnosing the `0.02%` prefix-cache hit rate from our 548-request saturation sweep uncovered a two-layer trap in `sgl-router` (`smg 0.3.2`) with `--policy cache_aware`:
  1. Workers launched against pre-downloaded local directories (`--model-path /data/<model-dir>`) report `model_path: "/data/<model-dir>"` on `/get_model_info`. Without an explicit `--tokenizer-path`, `sgl-router` tries to fetch `"/data/<model-dir>"` from Hugging Face Hub (`HTTP 404`), fails tokenizer initialization, and silently degrades its Radix-tree router to blind distribution.
  2. Even worse, pointing `--tokenizer-path` at a **local Qwen4 model directory** causes `smg 0.3.2`'s Jinja engine to fail parsing Qwen4's `chat_template.jinja` (`unknown statement generation` at `chat:229`).
- **Verified Fix (`smg 0.3.2` dry-test):** Point `--tokenizer-path` directly at the **`tokenizer.json` FILE** (e.g. `--tokenizer-path /etc/sgl-router/tokenizer/tokenizer.json`), NOT the directory! That skips the unsupported Jinja block while registering the full Qwen4 tokenizer cleanly (`vocab_size: Some(248044)`, `with caching`, `AddTokenizer`, zero HF `404`), paired with `--tokenizer-cache-enable-l0 --retry-max-retries 2 --cb-failure-threshold 3`.
- **Guardrail:**
  1. Pass `--tokenizer-path /path/to/tokenizer.json` (exact file) + `--tokenizer-cache-enable-l0` to `sgl-router --policy cache_aware` for Qwen4-family models.
  2. Pair with `--enable-cache-report` on every SGLang worker and enforce `prefix_cache_hit_below_pct: 70.0` in [`runtime/network-resilience-spec.json`](../../runtime/network-resilience-spec.json) / [`runtime/resilience.py`](../../runtime/resilience.py) so a blind router immediately trips canary rollback before reaching 100% traffic.

---

### `scroll:warnings/proxy-vision-dismissal@1` — Text-Only Coding Agents Overrule Accurate Sidecar Vision Critics (*Proxy-Vision Dismissal*)
- **Observed (`2026-12-06`, Realism Mark v2.0 Wave 2A):** Pairing a text-only coding model (`Qwen4-35B-A3B` on SGLang SM80) with an external `alex-vision` sidecar tool produced a dramatic **`+15.0 pt` (`+76.9%`)** jump on `r-rain-window` (`19.5 → 34.5/100`, `66.7 FPS` real-time) when targeted visual questions flagged `"vertical bars"` on headlights and the coder repaired the bokeh shader. However, on `r-glass-counter` (`24.5 → 21.5/100`), the exact same `alex-vision` sidecar **correctly diagnosed** a `300×150` default-canvas scaling bug (`"blocky pixelation/aliasing"`), yet the text-only coding agent dismissed the vision sidecar's report as `"unreliable"` because it trusted its own `numpy` pixel-variance heuristics instead.
- **Root Cause:** Text-only agents exhibit an epistemic bias against text summaries returned by an external vision proxy whenever those summaries conflict with programmatic metrics the agent computed itself.
- **Guardrail:**
  1. When visual verification gates ship-critical output (UI layouts, WebGL scenes, charts, OCR tables), route directly to **inline native vision** (`alex-vision`, Thesis 1 vision upgrade) so the coding model inspects pixels directly rather than second-guessing a proxy summary.
  2. When a sidecar vision critic must be used, pair its critique with deterministic structural assertions (e.g., verifying `canvas.width >= 1280` / DOM bounding boxes) so the coding agent cannot wave away concrete pixel-level defects.

---

### `scroll:warnings/tqllm-multiturn-toolcall-loop-cf524@1` — `tqLLM 2.0.0` Multi-Turn Tool-Call Degeneracy (94× Loop → Cloudflare `524`) & WebP Decode Failure
- **Observed (`2026-12-06`, Realism Mark v2.0 Wave 2B):**
  1. Running `r-glass-counter` directly on `tqLLM 2.0.0` (`vision-bf16`) as a long-horizon multi-turn coding agent worked through Phase 1–2, then entered a **94× degenerate malformed tool-call loop (`bash({"command": true})`)** until hitting Cloudflare's `100 s` idle origin timeout (`HTTP 524`).
  2. Separately, sending `image/webp` attachments to `tqLLM`'s `stb_image` vision loader returns `HTTP 500` (`cannot decode image`), whereas PNG inputs succeed reliably in `1.8–12 s` (`OMP_NO_WEBP=1`).
- **Architectural Verdict:** Keep **strict engine specialization** — use `tqLLM 2.0.0` (`mmproj-BF16`) strictly as a **stateless vision sidecar** (`1.8–12 s` PNG inspection, which drove `+15.0 pts` on `r-rain-window`), and keep **multi-turn agentic coding loops** on **`Strata Pure FP16 KV`** or **`SGLang SM80`**.
- **Guardrail:**
  1. Enforce **`10 s` `: ping` SSE keepalives** and **schema-valid tool-call delta buffering + `bad_tool_call` contract-violation circuit-breaking** ([`runtime/network-resilience-spec.json`](../../runtime/network-resilience-spec.json)) so degenerate tool loops terminate immediately instead of burning 100 s into a Cloudflare `524`.
  2. Transcode `image/webp` → `image/png` at the gateway (or set `OMP_NO_WEBP=1` in harnesses) before forwarding images to `stb_image`-backed vision workers.

---

### `scroll:warnings/omp-remote-reasoning-replay-lobotomy@1` — `omp` Silently Drops `reasoning_content` on Non-Loopback HTTPS Gateways (46× Reasoning Drop + Prefix-Cache Invalidation!)
- **Observed (`2026-12-06`, Root-Caused in `@oh-my-pi/pi-catalog/src/compat/resolve.ts`):** Comparing our Wave 1 Realism Mark v2.0 traces revealed why a local loopback (`127.0.0.1`) rig scored `30.40/100` (`5/5 PASS`) while identical `Qwen4-35B-A3B` weights behind our remote HTTPS gateway (`https://llm.automagik.si/v1`) scored `24.80–27.40/100`:
  - `omp` enables `replayReasoningContent` automatically **only** when `isLocalOpenAICompatBackend === true` (`localhost` / `127.0.0.1`).
  - On loopback, the agent replayed reasoning across **`433/433` turns (`100%` thinking, `1.07M` reasoning chars)** in `r-rain-window`.
  - Over remote HTTPS (`https://llm.automagik.si/v1`), `omp` silently stripped `reasoning_content` from assistant history on every turn! Qwen4's chat template then rendered empty `<think></think>` blocks on prior turns, collapsing thinking to **`3.8%–17.3%` of turns** (`6/134`, `11/289`, `31/179` — **`46×` less reasoning!**) **and mutating prior prompt tokens on every turn, invalidating Radix/KV prefix cache hits!**
- **Verified Fix:** Explicitly set **`requiresReasoningContentForToolCalls: true`** inside `compat:` on every OpenAI-compatible `omp` provider/model config talking to a remote gateway.
- **Guardrail:**
  1. Enforced permanently in [`tools/alex-cli/alex_cli/harnesses.py`](../../tools/alex-cli/alex_cli/harnesses.py) (verified by unit test in [`tools/alex-cli/test_alex_cli.py`](../../tools/alex-cli/test_alex_cli.py)) and across all `models/*/client-profiles/omp/models*.yml` templates.
  2. Never compare loopback vs remote HTTPS agent runs without auditing prior-turn `reasoning_content` replay rates first!

---

### `scroll:warnings/antislop-lora-deep-thinking-truncation@1` — Style / Anti-Slop LoRA Merge Truncates Deep `<think>` Backtracking (`-39.7 pp` on AIME 2025!)
- **Observed (`2026-12-07`, Full Official 32K Open AA-Mirror Audit):** Merging `Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA` (`scale=0.75`, lossless BF16 merge) onto `Qwen4-35B-A3B-NVFP4` passed short-horizon prose/STEM checks and eliminated em-dashes on Unfold Voice (`17.32 → 0.00 em-dash/1k`, `100%` zero-em-dash). However, running the full official **AIME 2025 (32K, Pure BF16 KV, identical `chat_template`)** exposed a severe deep-reasoning lobotomy:
  - **Pristine Base `Qwen4-35B-A3B-NVFP4`:** **`28/30` (`93.3%`)**, average **`8,203`** reasoning tokens inside `<think>`.
  - **`Qwen4-35B-A3B-AntiSlop-0.75-NVFP4`:** **`15/28` (`53.6%`, `-39.7 pp`!)**, average **`2,969`** reasoning tokens — prematurely terminating deep `<think>` backtracking! Live Terminal-Bench 4.1 Lean 4 runs showed the exact same signature (`~165` think tokens/turn).
  - Meanwhile, **`RecursiveSI/flint-v1.1`** + **`newsbang/adjudex-4b-v7`** routing (`0/28` AIME misroutes) and SGLang `#52703` multimodal prefix cache (`95%` hit) were 100% clean; rolling Pool A back to pristine Base `Qwen4-35B-A3B-NVFP4` immediately restored AIME 2025 accuracy (`9/9 = 100%` on clean re-run start).
- **Root Cause:** Unmasked style/anti-slop LoRAs trained without loss masking across `<think>...</think>` penalize verbose, repetitive verification language inside chain-of-thought just like prose slop — teaching the model to abort multi-step self-correction early.
- **Guardrail (Locked in [`runtime/harness-serving-contract.json`](../../runtime/harness-serving-contract.json) & [`intelligence-score/final-answer-slop-spec.json`](../../intelligence-score/final-answer-slop-spec.json)):**
  1. **Mandatory Deep-Reasoning Gate (`<= 2.0 pp`):** Never promote any weight merge/LoRA onto reasoning, coding, or agentic pools (`alex`, `alex-eco`, `alex-code`, `alex-swarm`) without completing all 30 AIME 2025 questions (`30/30` evaluated at 32K) + Open AA-Mirror within `<= 2.0 pp` of base accuracy and auditing mean `<think>` token length.
  2. **Strict Specialist Isolation & Deploy Separation:** Keep pristine Base `Qwen4-35B-A3B-NVFP4` on reasoning/coding pools; scope `AntiSlop-0.75` strictly to non-reasoning voice/prose pools (`alex-voice`, isolated chat/prose). Never bundle weight merges with serving-engine upgrades, and keep `alex-bench-*` pinned to immutable verified checkpoints.
  3. **100% `<think>` Loss-Masked Post-`</think>` Training:** Any future answer-only anti-slop training for reasoning models MUST apply `100%` loss masking across all `<think>...</think>` tokens (or use a post-`</think>`-only `lm_head` LoRA) and evaluate naturalness strictly post-`</think>` via our zero-word-list data-driven scorer ([`intelligence-score/final_answer_slop.py`](../../intelligence-score/final_answer_slop.py)).
