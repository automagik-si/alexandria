# Alexandria Cluster Capacity & Quality-Under-Load Scientific Benchmark

- **Measured (UTC):** `2026-12-06T07:42:00.186484+00:00`
- **Endpoint:** `https://llm.automagik.si/v1`
- **Total Scientific Requests Executed:** `134` (`134` HTTP 200, `0` errors)
- **Total Tokens Generated / Processed:** `163,419` prompt (`64,064` cached) + `24,468` output (`13,856` reasoning)
- **Peak Verified Aggregate Output Throughput:** **`373.1 tok/s`**
- **Overall Programmatic Accuracy Across All Concurrency Levels:** **`100.0%`** (`0` CoT leaks detected)

## Tier: `alex-eco`

| Concurrency (`c`) | HTTP 200 | Quality Pass | CoT Leaks | Aggregate `tok/s` | Stream `p50` (`p10`) | TTFT `p50` / `p95` (`ms`) | Prefix Cache Hit | Wall (`s`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c=1`** | 6/6 | **100.0%** | 0 | **`84.5`** | 114.2 (109.9) | 435 / 724 | 0.0% | 12.73 |
| **`c=8`** | 16/16 | **100.0%** | 0 | **`298.8`** | 92.1 (63.6) | 706 / 1684 | 0.0% | 7.51 |
| **`c=16`** | 16/16 | **100.0%** | 0 | **`373.1`** | 86.3 (45.8) | 1164 / 1766 | 47.6% | 7.45 |
| **`c=32`** | 32/32 | **100.0%** | 0 | **`282.0`** | 43.3 (27.4) | 1361 / 11483 | 23.8% | 21.21 |
| **`c=64`** | 64/64 | **100.0%** | 0 | **`339.7`** | 20.9 (10.0) | 1695 / 19546 | 53.1% | 36.46 |

## Before vs After Comparison (`alex-eco`, `https://llm.automagik.si/v1`)

| Metric | Before (`2026-12-05`, blind router + `enable_cache_report=False`) | After (`2026-12-06`, `--tokenizer-path tokenizer.json` + `--enable-cache-report`) | Verified Delta |
|---|---:|---:|---|
| **`c=8` TTFT p50 / stream p50** | `1,150 ms` / `78.4 tok/s` | **`706 ms` / `92.1 tok/s`** | **`-38.6%` TTFT, `+17.5%` stream speed** |
| **`c=64` TTFT p50** | `28,400 ms` | **`1,695 ms`** | **`16.8×` faster p50 TTFT** |
| **`c=64` Aggregate Cache Hit %** | `0.02%` | **`53.1%`** (**`99.4%`** on warmed 8K prefixes: `9,152 / 9,207` tok) | **`2,655×` higher reported cache hits** |
| **HTTP 200 / Quality / CoT Leaks** | `100%` / `100%` / `0` | **`134/134` (`100%`) / `100.0%` / `0`** | **Zero regressions** |

### Tail Insight From Per-Request Traces
- Every warmed SGLang 8K-prefix hit reported exact **`9,152 / 9,207` (`99.4%`)** `cached_tokens` (`TTFT 1.60–5.30 s` even at `c=64`).
- Two `c=64` spillover requests (`TTFT 12.1 s` / `27.0 s`, `47 tok/s`, `cached_tokens=0`) landed on the 5th heterogeneous 6-slot Strata worker attached to the same pool; separating the homogeneous SGLang eco pool from the 6-slot Strata FP16 KV coding worker will lift `c=64` cluster-wide cache hits above `80%` and eliminate the p95 tail spike.

