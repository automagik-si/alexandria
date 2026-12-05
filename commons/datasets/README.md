# Commons Datasets Ledger

> **Charter Honesty Rule ("No hype as evidence"):** We never list unbuilt datasets as shipped.

## Published User Commons Datasets

**User Commons datasets published to date:** `None yet`

*(Separately from user Commons conversations — which remain `None yet` — Alexandria publishes sanitized internal operational FinOps RLVR seed traces containing zero user prompts or PII in [`../../tools/finops/seed_traces_2026_12_05.jsonl`](../../tools/finops/seed_traces_2026_12_05.jsonl), validated in CI by `tools/finops/validate_trace.py` to seed the future `alex-finops` model.)*

## Publication Preconditions

Before the first Alexandria Commons dataset snapshot (`v1`) is published here under **CC BY 4.0**, all of the following gates must pass in CI and public audit:

1. Upfront consent receipts recorded for every contributed trace (zero traces from Arca private pods or Brain).
2. Deterministic `alex-pii` scrubbing ([`../pii/brazil_validators.py`](../pii/brazil_validators.py)) + second-pass NER verification with zero-raw-PII `PiiManifest` logs.
3. LGPD health & legal domain exclusion filter verified with precision/recall receipts.
4. Withdrawal tombstone pipeline verified end-to-end.
5. Independent public red-team PII leakage audit passing at `0` leaked personal identifiers.
