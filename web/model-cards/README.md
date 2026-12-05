# Alexandria Website — Open Intelligence Model Cards

Every public `alex-*` model gets a live, transparent **Open Intelligence Model Card** designed for [`automagik.si/alexandria`](https://automagik.si/alexandria) and [`weunfold.ai/initiatives/alexandria/`](https://weunfold.ai/initiatives/alexandria/).

## What Every Model Card Shows Transparently

1. **The Alex Role Name & Capability Target** (`alex`, `alex-free`, `alex-eco`, `alex-fast`, `alex-voice`, `alex-cx`, `alex-code`, `alex-finops`, `alex-decide`, `alex-ocr`, `alex-stt`, `alex-embed-v1`, etc.).
2. **Current Active Open-Weight Choice** — exact Hugging Face repo link, verified permissive license (`Apache-2.0`, `MIT`, `BSD-2-Clause`), and parameter counts.
3. **Origin & "Give It Back" Pledge** — clearly displays whether weights are currently community-inherited or trained/fine-tuned by Alexandria, with an explicit commitment that **whenever we train our own models, they are published openly back to Hugging Face** and continuously improved for everyone.
4. **Open Books & Real Silicon Receipts** — Fair Economics `$/1M`, `Wh/1M`, `2× Carbon Removal` (*Proposal* until first public receipt), mandatory `speed_sla`, challengers under benchmark, and latest live verified throughput/quality receipts.

## Files

- [`model-cards.json`](model-cards.json) — Deterministic compiled feed of all 25 public `alex-*` model cards (auto-checked for freshness in CI!).
- [`AlexModelCards.tsx`](AlexModelCards.tsx) — Drop-in React component consuming `model-cards.json` (defaults to canonical `https://raw.githubusercontent.com/automagik-si/alexandria/main/web/model-cards/model-cards.json`).
- [`model-cards.css`](model-cards.css) — Calm botanical stylesheet using [`../brand/tokens.json`](../brand/tokens.json) (warm ivory/sand paper, forest ink, moss accents — zero neon AI slop).
- [`index.html`](index.html) — Standalone static preview page (zero build step; run `python3 -m http.server -d web/model-cards 8080`).
- [`test_model_cards.py`](test_model_cards.py) — Automated invariants + freshness check.

## Regenerate After Catalog Updates

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/alex-roster/generate_model_cards.py
```
