# Commons Datasets Ledger

> **Charter Honesty Rule ("No hype as evidence"):** We never list unbuilt datasets as shipped.

## Published Datasets

**Datasets published to date:** `None yet`

## Publication Preconditions

Before the first Alexandria Commons dataset snapshot (`v1`) is published here under **CC BY 4.0**, all of the following gates must pass in CI and public audit:

1. Upfront consent receipts recorded for every contributed trace (zero traces from Arca private pods or Brain).
2. Deterministic `alex-pii` scrubbing ([`../pii/brazil_validators.py`](../pii/brazil_validators.py)) + second-pass NER verification with zero-raw-PII `PiiManifest` logs.
3. LGPD health & legal domain exclusion filter verified with precision/recall receipts.
4. Withdrawal tombstone pipeline verified end-to-end.
5. Independent public red-team PII leakage audit passing at `0` leaked personal identifiers.
