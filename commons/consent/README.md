# Consent & Privacy Boundary Contract

> *From the `we unfold` Manifesto: "Private lives are not the price of participation."*

Alexandria enforces a hard **two-boundary architecture** in code and infrastructure — never a vague privacy toggle buried in settings.

## Boundary 1 — Isolated Private Pods & Brain (`No; never shared`)

- **Arca Private Pods** and local **Brain / episodic memory** are **never** collected, never logged to Commons, and never used for training.
- Status: **`No; never shared`** (permanent architectural boundary).
- Self-hosting any recipe in this repository carries **zero obligation** to share telemetry, prompts, or data back to Alexandria.

## Boundary 2 — Commons API Lane (Opt-In / Disclosed Upfront)

When a user or developer explicitly opts into the subsidized/Commons API lane to help make open weights smarter for humanity:

1. **Disclosed upfront** before the first request is accepted.
2. **Deterministic PII scrubbing BEFORE storage (`commons/pii/`):**
   - [`../pii/brazil_validators.py`](../pii/brazil_validators.py) strips Brazilian CPF/CNPJ (validated with mod-11 checksums so non-CPF IDs aren't mangled), CEP, phone numbers, emails, PIX UUIDs, and API keys/secrets.
   - Every scrubbed record emits an auditable **`PiiManifest`** containing **zero raw PII** (counts and categories only, verified by unit tests).
3. **LGPD Sensitive Domain Default Exclusion:**
   - Prompts classified as **health** or **legal** are excluded from Commons collection by default (Brazilian LGPD Art. 11 sensitive data protection).
4. **Right to Withdraw (Tombstones):**
   - Users can revoke Commons consent and issue cryptographic withdrawal tombstones removing their contributed records from all future dataset snapshots.
5. **Given Back to Humanity:**
   - Every resulting scrubbed dataset (once published) is released publicly under **CC BY 4.0** so anyone can inspect, audit, and train on it.

Run the deterministic PII scrubber tests:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s commons/pii -v
```
