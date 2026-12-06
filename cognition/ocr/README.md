# Cognition — Document OCR Triage & Financial Checksum Validators (`cognition/ocr/`)

Reference sidecar for `alex-ocr-triage` (`davanstrien/ocr-decision-0.8b`, Apache-2.0) and `alex-ocr` (`ibm-granite/granite-docling-v2-2b`, Apache-2.0).

## Capabilities ([`ocr_triage.py`](ocr_triage.py))
1. **Energy-Saving Page Triage (`triage_pdf_page`):** Routes clean born-digital PDF pages to fast CPU native extraction (`~3 ms`, `0.0005 Wh/page`) and sends only scanned images, tables/charts, broken fonts, and handwritten/stamped pages to GPU VLM OCR (`~77%` energy and latency savings on realistic 80/20 PDF batches).
2. **Deterministic Brazilian Document Validators:**
   - **NF-e / DANFE (`is_valid_nfe_access_key`):** Verifies 44-digit `chave de acesso` mod-11 check digits and month bounds.
   - **FEBRABAN Banking Boleto (`is_valid_boleto_linha_digitavel`):** Verifies all three mod-10 field check digits plus the reconstructed 44-digit barcode mod-11 check digit.

## Run Tests
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s cognition/ocr -v
```
