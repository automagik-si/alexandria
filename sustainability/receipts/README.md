# Carbon Removal Receipts Ledger

**Status:** `Proposal` (`proposal_until_first_public_receipt`)
**Verified tonnes retired to date:** `None yet`

Once our first quarterly carbon retirement executes against real metered `Wh` consumption from `https://llm.automagik.si/v1`, every retirement will be appended here with:

- Period covered (`YYYY-QN`) and total metered `kWh` (with `PUE 1.15`)
- Regional grid factors applied (`grid-factors.json`)
- Computed `kgCO2e` emitted and `2× kgCO2e` retired
- Registry name, project ID, public retirement certificate URL, and SHA-256 checksum of the receipt PDF

Only after the first verified public receipt URL is recorded here and linked in `alex-catalog.json` (`economics.carbon_credits.first_public_retirement_receipt_url`) will the status flip from `proposal_until_first_public_receipt` to `live_verified`.
