# Sustainability & 2× Verified Carbon Removal Policy

> **Status: `Proposal` (`proposal_until_first_public_receipt`)**
> Per the `we unfold` Charter (*"No hype as evidence. We won't claim progress we can't show"*), this policy is published publicly as an explicit engineering and pricing commitment and remains labelled **Proposal** until our first public third-party carbon retirement receipt URL is published in [`receipts/README.md`](receipts/README.md).

## Why Energy & Carbon Are First-Class Fields in Alexandria

Every GPU inference profile in [`../gpu-economics.json`](../gpu-economics.json) measures real card power (`<= 200 ms` `nvidia-smi` telemetry) and computes **`Wh / 1M tokens`**. That lets us compute carbon impact directly from physics instead of marketing guesses:

```text
effective_wh_per_1m = measured_gpu_wh_per_1m × PUE (1.15)
gco2e_per_1m        = (effective_wh_per_1m / 1000) × grid_gco2e_per_kwh
carbon_usd_per_1m   = (gco2e_per_1m / 1_000_000) × retirement_multiplier (2.0) × $150.00 / tonne
```

## Five Non-Negotiable Rules

1. **2× Verified Removal, Zero Margin:** We retire **2×** the estimated Scope 2 electricity emissions of every token served (including `alex-free`) at **$150/tonne CO2e** durable verified removal, passed through at **0% margin**.
2. **Zero Crypto / Tradable Carbon Tokens:** No blockchain credits, no speculative carbon coins, no opaque retail offsets. Only auditable third-party registry retirements with public serial numbers and URLs.
3. **Conservative Default When Grid Is Unknown:** Unless a worker node's datacenter grid region is verified (e.g., Brazil `90 gCO2e/kWh`, Norway `20 gCO2e/kWh`), accounting defaults to `GLOBAL_CONSERVATIVE = 400 gCO2e/kWh`.
4. **Caching & Small Models Are Climate Tech:** Every KV prefix hit preserved by Thesis 1 (`cognition/decide/hysteresis.py`), every PDF page skipped by `alex-ocr-triage`, and every `14.5 Wh/1M` efficient GPU profile avoids energy before a single gram of CO2e is emitted.
5. **Enforced in Code:** `tools/alex-roster/test_alex_roster.py` fails CI if `alex-catalog.json` ever claims `carbon_credits.status = "live"` without a non-null `first_public_retirement_receipt_url`.
