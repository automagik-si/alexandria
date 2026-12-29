<div align="center">

# Alexandria

### Open, collective, sustainable intelligence — built so humans thrive, mirrored so nobody can burn it.

[![Verify & Privacy CI](https://github.com/automagik-si/alexandria/actions/workflows/ci.yml/badge.svg)](https://github.com/automagik-si/alexandria/actions/workflows/ci.yml)
[![Code License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-2E6B4B.svg)](LICENSE)
[![Data & Scrolls: CC BY 4.0](https://img.shields.io/badge/scrolls%20%26%20data-CC%20BY%204.0-4F8A64.svg)](LICENSE-DATA)
[![Part of we unfold](https://img.shields.io/badge/movement-we%20unfold%20%2F%20Open%20Intelligence-15261D.svg)](MANIFESTO-LINK.md)

<br/>

*The first Library of Alexandria burned because humanity kept its memory in one fragile room.*  
*This time, intelligence lives in plain text, runs on consumer GPUs, costs what electricity costs, and forks in one command.*  
**Nobody owns it. Nobody can lock it. Every human gets to thrive.**

[Local Inference Recipes](recipes/) · [Live vs. Spec Status](#whats-live-vs-spec-vs-proposal-audited-2026-12-06) · [Real Silicon Proof](#proof-first-real-numbers-from-real-silicon) · [Alex-Bench & Frontier](#alex-bench-v20-open-benchmarks--frontier-landscape) · [Fair Economics](#fair-economics-open-books-to-the-pico-dollar) · [Small Minds Together](#small-open-minds-working-together) · [Use It Today](#use-it-today) · [GPU Leaderboards](#verified-consumer-gpu-leaderboards)

</div>

---

## Why We Built This

Humanity is standing in front of the greatest amplifier of human mind we have ever made — yet the default future turns eight billion people into permanent renters of closed black boxes: silent quant downgrades, opaque tolls, and private lives traded for a chat box.

**We don't sell blind, degraded inference — we sell verifiable Open Intelligence.** Every served endpoint is audited against its creator's published model card and priced from measured GPU physics instead of hype.

**Alexandria** ([`automagik-si/alexandria`](https://github.com/automagik-si/alexandria) · [Local Inference Recipes (`recipes/`)](recipes/) · [`weunfold.ai/initiatives/alexandria/`](https://weunfold.ai/initiatives/alexandria/)) consolidates the former `namastex888/inference-recipes` repository and ships:

- **[Hardware-ranked local GPU inference recipes](recipes/)** (`33` verified configs across `32 GB–180 GB` rigs, pure BF16 KV records, kernel patches, `<= 200 ms` GPU power telemetry, and interactive finder + **Inference Alex** at [`automagik.si/alexandria/recipes/`](https://automagik.si/alexandria/recipes/)).
- **25 permissive public Alex roles** (`Apache-2.0` / `MIT` / `BSD`) + work-conserving `alex-free` + [Open Intelligence Model Cards](web/model-cards/model-cards.json).
- **Clean 3-pillar Open Benchmarks (`Alex-Bench v2.0`)** auditing our served stacks against Alibaba's official model card and the frontier landscape.
- **Small open minds that understand the past** — cache-aware routing hysteresis, tenant-scoped HMAC session/cache isolation, and zero-invalidation sidecars.
- **Two hard privacy boundaries enforced in code** — private pods and local memory are permanently *"No; never shared"*; any opt-in Commons lane scrubs Brazilian & universal PII deterministically before disk.

> **Zero crypto. Zero hype as evidence.** Part of [**`we unfold`**](https://weunfold.ai/manifesto.html) ([Manifesto Link](MANIFESTO-LINK.md)). "Open Tokens" means LLM inference tokens only — never a cryptocurrency or tradable asset. Every capability states its audited status (`Live`, `Spec`, or `Proposal`), and CI fails closed on drift or privacy leaks.

---

## What's Live vs. Spec vs. Proposal *(Audited `2026-12-06`)*

| Surface / Capability | State | Verified Evidence / Scope (`2026-12-06`) | Path |
|---|---|---|---|
| **Sovereign Status Page** | **Live** | [`status.automagik.si`](https://status.automagik.si/) & [`status.json`](https://status.automagik.si/api/v1/status.json) (`200`): 90-day bars, Pinned Board, two-vantage outage checks, GDPR/LGPD notice, deterministic `status.json` lookup + rating | [`runtime/status-page/`](runtime/status-page/README.md) |
| **Isolated Doctor AI Agent** | **Spec** | `doctor_agent_live: false` in live `status.json` (`2026-12-06`) — **not a live AI agent yet**; edge falls back to `status.json` until the isolated microVM is live | [`status-doctor-spec.json`](runtime/status-page/status-doctor-spec.json) |
| **Realism Mark v2.0 Arena** | **Live** | [`realism.automagik.si`](https://realism.automagik.si/) (`200`): Full-Think + `gemini-4-neon-medium` baseline (`>= 2026-12-06T08:00Z`; 26 legacy runs purged), live `/api/v1/arenas` (`200`), Privacy notice | [`ENGINE-QUALITY-RANKING.md`](intelligence-score/ENGINE-QUALITY-RANKING.md) |
| **Alexandria Portal, API & ID** | **Live** | [`automagik.si/alexandria/`](https://automagik.si/alexandria/) ([`/calculator/`](https://automagik.si/alexandria/calculator/), [`/open/`](https://automagik.si/alexandria/open/), [`/open.json`](https://automagik.si/alexandria/open.json), [`/privacy/`](https://automagik.si/privacy/)), [`weunfold.ai/initiatives/alexandria/`](https://weunfold.ai/initiatives/alexandria/), [`llm.automagik.si`](https://llm.automagik.si/), [`id.automagik.si`](https://id.automagik.si/.well-known/openid-configuration), [`arca.automagik.si/open.json`](https://arca.automagik.si/open.json) | [`web/open-json/open.json`](web/open-json/open.json) |
| **Alex-Bench v2.0 & Quant Curve** | **Live** | [`automagik.si/alexandria/benchmarks/`](https://automagik.si/alexandria/benchmarks/) (`200`): clean `3/3` **`52.97/100`** on `Qwen/Qwen4-35B-A3B` (`2026-12-06`), Open AA-Mirror (`32`-file SHA-256 archive), 12 creator baselines, 10-model frontier table | [`ALEX-BENCH.md`](intelligence-score/ALEX-BENCH.md) · [`quant_benchmarks.json`](intelligence-score/quant_benchmarks.json) |
| **Open Intelligence Model Cards** | **Live** | [`automagik.si/alexandria/models/`](https://automagik.si/alexandria/models/) (`200`): 25 public permissive model cards with HF links, Fair Economics, measured hardware receipts, and creator baselines | [`model-cards.json`](web/model-cards/model-cards.json) |
| **Open Benchmarks & Human Arenas** | **Spec** | Live `realism.automagik.si/api/v1/arenas` (`200`); passkey login fail-closed `503` pending OIDC client config; bilingual EN+PT-BR decks (`plain-clarity`, `live-app-craft`) + gateway runner | [`open-benchmarks-platform-spec.json`](intelligence-score/open-benchmarks-platform-spec.json) · [`run_arena_candidates.py`](intelligence-score/run_arena_candidates.py) |
| **Triskle Clay Role Family** | **Spec** | 5 transparent `256×256` WebP clay role sprites (`triskle-doctor`, `triskle-cx`, `triskle-cyber`, `triskle-code`, `triskle-ops`) + registry | [`web/brand/triskle-family/triskle-family.json`](web/brand/triskle-family/triskle-family.json) |
| **2× Verified Carbon Ledger** | **Proposal** | `proposal_until_first_public_receipt` (`0` tonnes retired to date); 2× removal calculator & zero-crypto receipt validator tested in CI | [`sustainability/carbon_ledger.py`](sustainability/carbon_ledger.py) · [`carbon-policy.md`](sustainability/carbon-policy.md) |
| **`alex-free` Fair-Access Scheduler** | **Spec** | Tested `work_conserving_vtc_decay` reference scheduler (`100%` idle solo capacity, `1200s` decay, Sybil bucket hierarchy, AIMD paid `p95 TTFT` guard) | [`runtime/free_access_scheduler.py`](runtime/free_access_scheduler.py) |
| **Tenant-Scoped Router Isolation** | **Spec** | Reference router with server-minted `HMAC(edge_secret, tenant \|\| session)` affinity and stripped client-forged `cache_salt` (PROMPTPEEK cross-tenant defense) | [`cognition/decide/router_proxy.py`](cognition/decide/router_proxy.py) |
| **`alex` `v0.3.0` Rust CLI & Harness** | **Live** | [`automagik-si/alex v0.3.0`](https://github.com/automagik-si/alex/releases/tag/v0.3.0) (`200`): `8.57 MiB` Rust binary, serverless `alex app-server`, native OpenAI `/v1/*`, inline Ratatui TUI, `SHA256SUMS` (Linux `x86_64` + macOS `arm64`) | [`tools/alex-cli/`](tools/alex-cli/README.md) · [`runtime/alex-plugin-spec.json`](runtime/alex-plugin-spec.json) |

---

## Proof First: Real Numbers From Real Silicon

Every figure below was directly measured on hardware and carries its date and repository receipt:

| What We Measured | Verified Number | Date | Hardware / Condition | Receipt |
|---|---:|---|---|---|
| **Peak Throughput & Energy** | **`5,306.7 tok/s`** · **`14.5 Wh/1M`** | `2026-12-05` | `RTX PRO 6000 Max-Q 96GB` (`c=128`, Qwen4-35B-A3B) | [`MULTI-GPU-RANKING.md`](models/qwen4/MULTI-GPU-RANKING.md) |
| **Pure BF16 KV Floor** | **`2,669.1 tok/s`** · **`$0.045/1M`** raw | `2026-12-05` | `CMP 170HX 64GB` (SM80 FP8-PLE patch, zero KV quant) | [`gpu-economics.json`](gpu-economics.json) |
| **Desk Consumer Hardware** | **`924.59 tok/s`** pk · **`144.4 tok/s`** `c=1` | `2026-12-05` | `2× RTX 4060 Ti 16GB` (SM89, no NVLink / no P2P) | [`BENCHMARKS.md`](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **Single-Stream Fast & Voice** | **`532.3 / 567.5 tok/s`** (`c=1`) · **`92.6 ms`** 1st sentence | `2026-12-05` | `1× RTX 5090 32GB` (`Strata` JSON & `alex-voice` `464–519 tok/s`) | [`rtx-5090-32gb/BENCHMARKS.md`](models/qwen4/gpus/rtx-5090-32gb/BENCHMARKS.md) · [`jerry-pools.json`](jerry-pools.json) |
| **Cluster Saturation Proof** | **`548/548`** HTTP `200` · **`0`** CoT leaks · **`>4,000 tok/s`** | `2026-12-05` | Live `llm.automagik.si` cluster sweep | [`2026-12-05-CLUSTER-SATURATION-REPORT.md`](intelligence-score/cluster-capacity/2026-12-05-CLUSTER-SATURATION-REPORT.md) |
| **Radix Prefix Cache Proof** | **`99.4%`** warmed 8K hit · **`1,695 ms`** `c=64` p50 TTFT | `2026-12-06` | `134/134` HTTP `200`, `100%` quality pass | [`2026-12-06-RADIX-CACHE-PROOF-REPORT.md`](intelligence-score/cluster-capacity/2026-12-06-RADIX-CACHE-PROOF-REPORT.md) |
| **Clean 3/3 Alex-Bench Card** | **`52.88/100`** (`158.65/300`) on `Qwen4-35B-A3B` | `2026-12-11` | Realism `41.6` (`5/5` RTX 5090 #1) · Unfold `92.3` · AA `24.75` *(self-eval unverified; solo base `24.71`)* | [`ALEX-BENCH.md`](intelligence-score/ALEX-BENCH.md) · [`ARCHITECTURE-AND-BENCHMARKS.md`](docs/ARCHITECTURE-AND-BENCHMARKS.md) |
| **Assistant TTS (`Drama 3 INT4`)** | **`40.7 ms`** plain / **`52.1 ms`** cloned · **`50.4×` RT** | `2026-12-06` | `1× RTX 5090 32GB` (`$0.0151/hr`, `0.13 ms` barge-in, FACL III(c)(1)) | [`models/tts/README.md`](models/tts/README.md) |

---

## Alex-Bench v2.0: Open Benchmarks & Frontier Landscape

Alex-Bench evaluates served open-weight models across **3 clean pillars** (`>= 2026-12-06T08:00:00Z`, zero legacy pre-Full-Think or Opus-judged runs) and audits served stacks against the **original creator's Hugging Face model card** (`Qwen/Qwen4-35B-A3B`, Alibaba/Qwen official figures audited `2026-12-06`: `GPQA 86.9`, `DeepSWE v1.1 61.8`, `APEX Agents v1.1 59.0`, `AutomationBench-AA 57.9`, `VideoIndex 52.9`, `NL2Repo 51.7`, `HealthBench Pro 47.4`, `Work360 42.9`, `Chartography 27.8`, `Terminal Bench 4.1 21.2`, `FrontierCode-AA 2.0 16.1`, `AA-Briefcase v1.1 1486 Elo` — [`pillar-receipts.json`](intelligence-score/pillar-receipts.json)):

- **Pillar I — Realism Mark v2.0 (Clean Full-Think · `gemini-4-neon-medium`, measured `2026-12-06`):** Public Reference **`1× RTX 5090 32GB`** (`Strata`, `UD-IQ4_XS / q4_0`) leads `#1` at **`5/5` (`41.6/100`, score `4241`)**, ahead of `#2` `CMP 170HX 64GB` (`SGLang NVFP4 / BF16 KV`, **`41.1/100`**, `3994`); active in-progress arms include `RTX PRO 6000 96GB` `Strata` (`51.5/100`, `2/5`) and `SGLang FP8 BF16 KV` (`43.5/100`, `1/5`) ([`ENGINE-QUALITY-RANKING.md`](intelligence-score/ENGINE-QUALITY-RANKING.md)).
- **Pillar II — Unfold Bench (`weunfold/unfold-bench`, MIT, measured `2026-12-06`):** **`92.3/100`** (`UD-IQ4_XS / FP16 KV`, `say_acc 98.1%`, `PT-BR 100%`, `+27.9` pts above local `Granite 4.2 8B = 64.4`), `FP8 BF16 KV` **`91.5`** (lowest `1.7%` forbid / `1.9%` leak), plus **`24/24` (`100%`)** on `memory_decide` ([`pillar-receipts.json`](intelligence-score/pillar-receipts.json)).
- **Pillar III — AA v5.0.2 + Open AA-Mirror Quantization Curve (`2026-12-11`):** AA v5.0.2 = **`24.75`** (`self_evaluated_unverified`: `15%` measured AA-Omniscience slice + `85%` inherited `0.0` delta from official solo base `Qwen4-35B-A3B = 24.71`, comprising `40%` public-runnable pending + `45%` private; no paired uncertainty); **AIME 2025 `32K`**: `FP8 BF16 KV` & `UD-IQ4_XS FP16 KV` tied **`25/30` (`83.3%`)**; **IFBench `300/300`**: `NVFP4 BF16 KV` **`43.3%` strict / `51.7%` loose** (`#1`) vs `Q4_0 KV` `38.0%` (`-5.3 pp` KV drop); **GPQA-Diamond** (creator `86.9%`): 4-bit `16K` `198/198` (`77.8%` raw / `92.2%` non-trunc), `FP8 32K` in-progress `76/88` (`86.4%`) ([`quant_benchmarks.json`](intelligence-score/quant_benchmarks.json) · [`receipts/MANIFEST.json`](intelligence-score/receipts/MANIFEST.json)).

### Frontier Landscape Comparison *(AA v5.0.2, Production `high`/`xhigh` Comparators, `2026-12-11`, [`frontier-landscape.json`](intelligence-score/frontier-landscape.json) · [`ARCHITECTURE-AND-BENCHMARKS.md`](docs/ARCHITECTURE-AND-BENCHMARKS.md))*

> *GPT-6 Luna xhigh is our primary production-effort comparator (AA 23.00). Luna max scores 28.00 on the same AA index.*
> *Alex token rates (`$0.0232 / $0.0466`, `$0.0291` 3:1 blend) are **Direct GPU cost (pre-margin)** — customer margins are undecided and excluded. Raw 3:1 token arithmetic (`$0.0291` vs `$0.20/1M` Luna list = `6.87×`) excludes margin and output-token verbosity (`~205K` output tokens/task on AA for stock Qwen4); matched AA task cost/time for Alex is `pending_matched_run` (`GPT-6 Luna xhigh` = `$0.10 / 5.1m`).*

| Model | Provider | Open? | AA v5.0.2 | Speed | In / Out ($/1M) | 3:1 ($/1M) | Status / Provenance |
|---|---|---|---:|---|---:|---:|---|
| Claude Opus 5.5 *(xhigh / high)* | Anthropic | Closed | **58.0** *(52H)* | — | `$4 / $20` | `$8.00` | AA + Official *(ext)* |
| GPT-6.2 Sol *(xhigh / high)* | OpenAI | Closed | **56.0** *(55H)* | — | `$2 / $10` | `$4.00` | AA + Official *(ext)* |
| Gemini 4 Hydrogen *(xhigh / high)* | Google | Closed | **54.0** *(51H)* | — | `$1.50 / $7.50` | `$3.00` | AA + Official *(ext)* |
| Claude Sonnet 5.5 *(xhigh / high)* | Anthropic | Closed | **50.0** *(41H)* | — | `$2 / $10` | `$4.00` | AA + Official *(ext)* |
| Claude Haiku 5.5 *(xhigh / high)* | Anthropic | Closed | **35.0** *(30H)* | — | `$0.10 / $0.50` | `$0.20` | AA + Official *(ext)* |
| DeepSeek V4.1 Flash *(high)* | DeepSeek | Open | **29.0** | `~230 tok/s` | `$0.30 / $1.20` | `$0.525` | AA + Official *(ext)* |
| **Qwen/Qwen4-35B-A3B (Alex)** | **Alexandria** | **Apache-2.0** | **24.75** *(self-eval)* | `391–568 tok/s` solo peak | `$0.0232 / $0.0466` *(Direct GPU cost, pre-margin)* | **`$0.0291`** *(pre-margin; `$0` free)* | Self-evaluated unverified *(15% meas. / 85% base `24.71`)* |
| GPT-6 Luna *(xhigh)* | OpenAI | Closed | **23.0** | `~119 tok/s` | `$0.10 / $0.50` | `$0.20` | AA + Official *(`$0.10 / 5.1m` AA task)* |
| GPT-6 Luna *(high)* | OpenAI | Closed | **21.0** | `~112–127 tok/s` | `$0.10 / $0.50` | `$0.20` | AA + Official *(ext)* |
| Qwen3.8-27B | Alibaba | Apache-2.0 | **20.0** | — | — | — | AA + Official *(ref)* |

---

## Small Open Minds Working Together

Mid-session model switching evicts warmed KV prefixes (measured warmed 8K Radix hit rate on `2026-12-06`: **`99.4%`**, [`2026-12-06-RADIX-CACHE-PROOF-REPORT.md`](intelligence-score/cluster-capacity/2026-12-06-RADIX-CACHE-PROOF-REPORT.md)). **Thesis 1** (`model: "alex"`) routes on Turn 1 via a zero-output classifier (`alex-decide`), holds the warm KV prefix with cache-aware hysteresis ([`cognition/decide/hysteresis.py`](cognition/decide/hysteresis.py)), isolates sessions and vLLM `cache_salt` per tenant via server-minted HMAC ([`cognition/decide/router_proxy.py`](cognition/decide/router_proxy.py)), and attaches zero-invalidation sidecars (`alex-date`, `alex-ocr-triage`, `alex-memory-guard`, `alex-turn`, `alex-rerank`, `alex-guard`).

```text
User Prompt / Audio / Document
              │
              ▼
  ┌───────────────────────┐     Zero-Invalidation "Understanding the Past" Sidecars
  │  alex-decide (0.8B)   │────▶ alex-date (4.8M)          Resolve relative dates ("ontem")
  │  Turn-1 zero-out cls  │────▶ alex-ocr-triage (0.8B)    Skip GPU OCR on clean text PDFs
  └───────────┬───────────┘────▶ alex-memory-guard         Block episodic memory poisoning
              │            ────▶ alex-turn (8M)            Natural human voice turn-taking
              │            ────▶ alex-rerank (15M active)  Rerank retrieved memories
              ▼            ────▶ alex-guard (0.6B)         Multilingual safety check
  ┌───────────────────────┐
  │ Thesis 1 Hysteresis   │  Tenant-scoped HMAC pin + cache_salt; hold warm KV unless gain > penalty
  └───────────┬───────────┘
              │
   ┌──────────┼──────────┬──────────────┬──────────────┐
   ▼          ▼          ▼              ▼              ▼
alex-free  alex-eco  alex-fast     alex-voice     Specialists (Spec)
 $0.00/1M  $0.029/1M 532.3/567.5   92.6ms 1st     alex-ocr (2B docling)
 spare GPU & cx/     tok/s c=1     sentence       alex-stt (776M ASR)
 capacity  code/     & swarm/      (no thinking)  alex-embed-v1 & omni-v1 (immutable)
           cyber     vision
```

Every public role is **license hard-gated in CI** (`Apache-2.0`, `MIT`, `BSD-2/3`, `CC-BY-4.0`). `fishaudio/drama-3` serves first-party assistant voice under FACL v1.0 III(c)(1) (`< $500K/yr` rev + `"Built with Fish Audio"`) and stays isolated in `internal_only_roster` (public TTS resale blocked by CI).

---

## Fair Economics: Open Books to the Pico-Dollar

Every public price is computed deterministically in integer pico-dollars (`10⁻¹² USD/token`) from measured GPU receipts (`gpu-economics.json`) by [`generate_litellm_pricing.py`](tools/alex-roster/generate_litellm_pricing.py). Launch runs **at cost (`0%` launch margin, `15%` steady-state cap)**; taxes & Brazil `6.38%` intl card IOF are **itemized at checkout**, and **2× Verified Carbon Removal (`Proposal`, `$150/t`, zero crypto)** is tracked transparently without billing until first public retirement ([`carbon_ledger.py`](sustainability/carbon_ledger.py)).

### Core Public Tiers *(Price Version `alex-price-2026-12-12-4e64eb4638`, at-cost launch, taxes/IOF itemized at checkout)*

| Model ID | Role | Energy (`Wh/1M`) | 2× Carbon *(Proposal)* | Input / 1M | Cached / 1M | Output / 1M | Dedicated GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| **`alex-free`** | Work-conserving spare GPU capacity | `25.46` | `$0.00351` *(Commons)* | **`$0.0000`** | **`$0.0000`** | **`$0.0000`** | — |
| **`alex`** | Auto-routed core (`alex-decide` + Thesis 1) | `14.45` | `$0.00199` | **`$0.0232`** | **`$0.0023`** | **`$0.0466`** | — |
| **`alex-eco`** | High-efficiency default (+ `cx`/`code`/`translate`/`cyber-*`/`finops`) | `14.45` | `$0.00199` | **`$0.0232`** | **`$0.0023`** | **`$0.0466`** | — |
| **`alex-voice`** | Real-time voice (`enable_thinking=false`) | `109.96` | `$0.01517` | **`$0.0276`** | **`$0.0028`** | **`$0.1255`** | — |
| **`alex-swarm`** | Multi-agent parallel coding swarm | `155.21` | `$0.02142` | **`$0.0188`** | **`$0.0019`** | **`$0.1952`** | `$0.467/h` |
| **`alex-fast`** | High single-stream speed (`RTX 5090`) | `188.61` | `$0.02603` | **`$0.0188`** | **`$0.0019`** | **`$0.3473`** | `$0.467/h` |
| **`alex-vision`** | Native multimodal vision + HiCache | `209.86` | `$0.02896` | **`$0.0583`** | **`$0.0058`** | **`$0.4287`** | — |

All 25 public models (including specialist targets `alex-decide`, `alex-date`, `alex-memory-guard`, `alex-ocr-triage`, `alex-turn`, `alex-embed-v1`, `alex-embed-omni-v1`, `alex-rerank`, `alex-ocr`, `alex-stt`, `alex-guard`) live in [`alex-catalog.json`](alex-catalog.json) and [`web/model-cards/model-cards.json`](web/model-cards/model-cards.json), and recompute locally via:
```bash
python3 tools/alex-roster/generate_litellm_pricing.py --format table
python3 tools/alex-roster/generate_litellm_pricing.py --format open-json
```

---

## Two Hard Privacy Promises (Enforced in Code)

*Private lives are not the price of participation.*

1. **Private Pods & Local Memory (`No; never shared`):** Isolated Arca pods and local Brain/episodic memory are **never** collected, logged to Commons, or used for training. Self-hosting carries **zero telemetry and zero obligation**.
2. **Opt-In Commons Lane (Auditable & Reversible):** Opt-in contributors get upfront disclosure, deterministic Brazilian & universal PII scrubbing **before storage** ([`commons/pii/brazil_validators.py`](commons/pii/brazil_validators.py) — mod-11 CPF/CNPJ, ANATEL phones, CEP, PIX UUIDs, emails, secrets, emitting zero-raw-PII `PiiManifest` records), default LGPD exclusion of health & legal domains, and cryptographic withdrawal tombstones ([`commons/distill/`](commons/distill/README.md)). Commons datasets published to date (`2026-12-06`): **`None yet`** ([`commons/datasets/README.md`](commons/datasets/README.md)).

---

## Use It Today

### 1. Start with `alex` CLI (`alex`, `alex code`, `alex cyber` → `alex-harness`, `omp`, `claude`, `dsh`, `automagik`)

```bash
curl -fsSL https://raw.githubusercontent.com/automagik-si/alexandria/dev/install.sh | bash
# or from a local clone: ./install.sh
uvx --from "git+https://github.com/automagik-si/alexandria.git#subdirectory=tools/alex-cli" alex
./tools/alex-cli/alex code --dry-run
./tools/alex-cli/alex cyber list
```

### 2. Self-Host on Consumer GPUs (1 Command, Zero Obligation)

```bash
git clone https://github.com/automagik-si/alexandria.git && cd alexandria
./deploy.sh --model inkling2-mini --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv --dry-run
```

### 3. Call the Live OpenAI-Compatible Endpoint (`https://llm.automagik.si/v1`)

```bash
curl https://llm.automagik.si/v1/chat/completions \
  -H "Authorization: Bearer $ALEX_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"alex","messages":[{"role":"user","content":"Explain why open weights matter in 3 calm sentences."}]}'
```

### 4. Watch Live GPU `/metrics` Without Prometheus (`vllm-scope`)

```bash
uvx --from "git+https://github.com/automagik-si/alexandria.git#subdirectory=tools/vllm-scope" vllm-scope http://127.0.0.1:8000
```

### 5. Audit & Verify Every Invariant Locally

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify-all.py
```
Measured `2026-12-29` (`scripts/verify-all.py`): runs **`310` unit tests across `25` suites**, validates **`69` canonical JSON files**, **`45` scrolls**, relative Markdown links, Open Intelligence Model Cards, `/open.json`, SHA-256 anti-erasure manifest, FinOps RLVR traces, `bench_receipt_v1` anti-contamination gate, bilingual arena prompt decks, and fail-closed privacy check (`scripts/privacy-check.py`, `0` findings).

---

## Verified Consumer GPU Leaderboards

Public reference benchmarks standardize on **`1× NVIDIA GeForce RTX 5090 32GB`** (measured `2026-12-05`: `532.3` E2E / `567.5` burst tok/s `c=1`, `$0.467–$0.567/h` Vast.ai rental, [RTX 5090 Benchmarks](models/qwen4/gpus/rtx-5090-32gb/BENCHMARKS.md)) while production `alex-*` pools freely mix heterogeneous GPUs (`CMP 170HX 64GB`, `RTX PRO 6000`, `RTX 5090`) for speed and low `Wh/1M`.

| Model Family | Status | Verified GPU Rigs | Best Measured Throughput | Folder |
|---|---|---|---|---|
| **Qwen4-35B-A3B** *(35B MoE, 3.8B active, Native Vision, **7-GPU Ranking**)* | **Verified** (`2026-12-05`) | 7 rigs: RTX PRO 6000 Max-Q 96GB · RTX PRO 5000 48GB · RTX 5090 32GB · 2× RTX 5070 Ti 16GB · RTX 4090 48GB · 2× RTX 4060 Ti 16GB · CMP 170HX 64GB | **`5,306.7 tok/s`** (`PRO 6000 96GB` `c=128`, `14.5 Wh/1M`) · **`2,669.1 tok/s`** (`CMP 170HX 64GB` Pure BF16 KV, `$0.045/1M` raw) · **`532.3 / 567.5 tok/s`** (`RTX 5090` `c=1`) | [models/qwen4](models/qwen4/README.md) · [7-GPU Ranking](models/qwen4/MULTI-GPU-RANKING.md) |
| **Inkling-2-Mini** *(26.4B MoE, NVFP4, DSpark + [HF Variants](models/inkling2-mini/VARIANTS.md))* | **Verified** (`2026-12-01`–`02`) | 2× RTX 4060 Ti 16GB (SM89, no P2P) | **350.77 tok/s** steady (`Prime`, 16s @ 200k) · **334.05 tok/s** (`Base`) · **315.0 tok/s** (`Prime`, 8s @ 262k) | [models/inkling2-mini](models/inkling2-mini/README.md) |

<details>
<summary><strong>Expand Qwen4-35B-A3B 4-Engine Desk Hardware Deep Dive (2× RTX 4060 Ti 16GB, Ada SM89, No P2P, measured 2026-12-05)</strong></summary>

Full receipts: [`models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md`](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) · [`RECIPE-CARD.md`](models/qwen4/gpus/rtx-4060-ti-16gb-x2/RECIPE-CARD.md)

| Profile & Engine | KV Cache | Context × Slots | Architecture | 1-Stream | Peak Aggregate | Highlights |
|---|---|---|---:|---:|---:|---|
| **`sglang-maxtps-s64`** (SGLang NVFP4) | FP8 (`164K`) | `131K` (`64` seqs) | TP2 NVFP4 + BF16 Mamba | 63.3 tok/s | **`924.59 tok/s` pk** (`837.9` E2E @ `c=64`) | `64/64` OK, `0` OOM |
| **`sglang-131k-nvfp4-s32`** (SGLang NVFP4) | **Pure BF16** | `131K` (`32` seqs) | TP2 NVFP4 + BF16 Mamba | 63.3 / 61.0 | **`588.63 tok/s`** (`588.8` pk @ `c=32`) | Zero KV quant record |
| **`strata-w24-batch48`** *(27-line patch)* | `Q4_0` (`393K`) | `8K × 48` | `WINDOW_MAX_T=24` + `NTILES=3` | 144.4 tok/s | **`585.56 tok/s` pk** (`407.5` E2E @ `c=48`) | `+63.1%` over vanilla `w8` |
| **`strata-swarm-6x131k-pipedmtp`** (Strata `v0.2.28`) | `Q4_0` (`786K`+`12G` RAM) | **`131K × 6`** | `PIPED_MTP=1` Zero-Compaction | **124.4 tok/s** | **`300.41 tok/s`** (`292.9` live 5-slot) | 41.6m coding swarm (`$0.020`) |
| **`sglang-swarm-vision-hicache-s16`** (SGLang) | FP8 (`87K`+`354K` RAM) | **`80K` (`16` seqs)** | **Native Vision** + Host Mamba + `LPM` | 62.0 tok/s | **`255.5 tok/s`** live swarm | 5× 720p PNGs in `13.10 s`, `89.1%` cache |
| **`strata-262k-mtp-pipe2`** *(default)* | **Pure FP16** | **`262K` × 1** | Native `Q4_0` MTP + 2-stage pipe | **127.2 / 108.2** | **127.24 tok/s** (`205.4` code edit) | `262K` admission PASS |
| `llama-262k-tensor-mtp` (`llama.cpp`) | **Pure F16** | **`262K` × 1** | Tensor-split + native MTP3 | 83.5 / 70.4 | 83.52 tok/s (`c=1`) | Cross-engine reference |

</details>

<details>
<summary><strong>Expand Inkling-2-Mini Verified Leaderboard (Pure BF16 KV, 2× RTX 4060 Ti 16GB, measured 2026-12-01–02)</strong></summary>

Full receipts: [`models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md`](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md)

| Profile | Context | Seqs | Spec Decode | 1-stream (4k / 95k) | Peak Steady (Streams) | Card Power |
|---|---:|---:|---|---:|---:|---:|
| `200k-dspark-s16-dynspec` | 200,000 | 16 | Dyn DSpark `7/5/3` + Ada 2-stage | **86.4 / 85.5 tok/s** | **334.05 tok/s** (16) | 83–86 W / 103 W |
| `262k-dspark-s8-dynspec` *(default)* | **262,144** | **8** | Dyn DSpark `7/5` + Ada 2-stage | **85.4 / 74.6 tok/s** | **263.48 tok/s** (8) | 86–88 W / 103 W |
| `200k-dspark-s16-b2048` | 200,000 | 16 | DSpark (7) + TMA guard | **86.7 / 89.3 tok/s** | **298.5 tok/s** (16) | 82–92 W / 103 W |

</details>

---

## Inside the Monorepo (The 9 Pillars)

| # | Pillar | Key Paths |
|---:|---|---|
| **1** | **Alex Catalog & Fair Economics** | [`alex-catalog.json`](alex-catalog.json) · [`catalog/`](catalog/README.md) · [`tools/alex-roster/`](tools/alex-roster/ARCA-ROSTER-RUST-SPEC.md) |
| **2** | **Scrolls (GPU Recipes & Warnings)** | [`recipes.json`](recipes.json) · [`gpu-economics.json`](gpu-economics.json) · [`models/`](models/qwen4/README.md) · [`scrolls/warnings/`](scrolls/warnings/README.md) |
| **3** | **Cognition, Past, Voice & OCR** | [`cognition/`](cognition/README.md) · [`cognition/decide/router_proxy.py`](cognition/decide/router_proxy.py) · [`cognition/past/`](cognition/past/README.md) · [`cognition/voice/`](cognition/voice/README.md) · [`cognition/ocr/`](cognition/ocr/README.md) |
| **4** | **Commons, Consent, Profile, PII & Distill** | [`commons/consent/`](commons/consent/README.md) · [`commons/profile/`](commons/profile/README.md) · [`commons/pii/brazil_validators.py`](commons/pii/brazil_validators.py) · [`commons/distill/`](commons/distill/README.md) |
| **5** | **Alex-Bench v2.0, Frontier & Human Arenas** | [`intelligence-score/ALEX-BENCH.md`](intelligence-score/ALEX-BENCH.md) · [`frontier-landscape.json`](intelligence-score/frontier-landscape.json) · [`open-benchmarks-platform-spec.json`](intelligence-score/open-benchmarks-platform-spec.json) · [Realism Mark](https://realism.automagik.si) |
| **6** | **Sustainability & 2× Carbon Ledger *(Proposal)*** | [`sustainability/carbon_ledger.py`](sustainability/carbon_ledger.py) · [`sustainability/carbon-policy.md`](sustainability/carbon-policy.md) · [`sustainability/grid-factors.json`](sustainability/grid-factors.json) · [`sustainability/receipts/`](sustainability/receipts/README.md) |
| **7** | **Runtime, Status Edge, Scheduler, CLI & CX** | [`runtime/status-page/`](runtime/status-page/README.md) · [`runtime/free_access_scheduler.py`](runtime/free_access_scheduler.py) · [`runtime/automagik-cx-role-spec.json`](runtime/automagik-cx-role-spec.json) · [`runtime/alex-plugin-spec.json`](runtime/alex-plugin-spec.json) · [`tools/alex-cli/`](tools/alex-cli/README.md) |
| **8** | **Model Cards, `/open.json`, Brand & Calculator** | [`web/model-cards/`](web/model-cards/README.md) · [`web/open-json/`](web/open-json/README.md) · [`web/brand/triskle-family/`](web/brand/triskle-family/triskle-family.json) · [`web/calculator/`](web/calculator/README.md) |
| **9** | **Master Index, Anti-Erasure Manifest & CI** | [`scrolls.json`](scrolls.json) · [`scrolls-manifest.sha256.json`](scrolls-manifest.sha256.json) · [`llms.txt`](llms.txt) · [`scripts/verify-all.py`](scripts/verify-all.py) · [`scripts/privacy-check.py`](scripts/privacy-check.py) |

---

## Don't Just Star It — Fork It, Mirror It, Add Your GPU

1. **Fork and mirror Alexandria.** Libraries survive when copies outnumber matches.
2. **Benchmark your own GPU rig.** Copy `models/<model>/gpus/_template/`, run with real watt-hour telemetry, and open a PR — see [`CONTRIBUTING.md`](CONTRIBUTING.md).
3. **Challenge any model in the roster.** Found a faster, warmer, smarter permissive model? Open a PR with weights, license, and hardware speed receipts.
4. **Publish what broke.** Add negative results and footguns to [`scrolls/warnings/`](scrolls/warnings/README.md) so the next builder keeps their weekend.

---

<div align="center">

**Alexandria** · Part of [**`we unfold`**](https://weunfold.ai/manifesto.html) *(Open Intelligence)*  
[`automagik.si/alexandria/`](https://automagik.si/alexandria/) · [`weunfold.ai/initiatives/alexandria/`](https://weunfold.ai/initiatives/alexandria/) · [`status.automagik.si`](https://status.automagik.si) · [`realism.automagik.si`](https://realism.automagik.si) · [`llms.txt`](llms.txt)

*Code: [Apache-2.0](LICENSE) · Scrolls & Data: [CC BY 4.0](LICENSE-DATA)*  
*Canonical: [`automagik-si/alexandria`](https://github.com/automagik-si/alexandria) · Local GPU recipes: [`recipes/`](recipes/) (consolidated from former `namastex888/inference-recipes`)*

</div>
