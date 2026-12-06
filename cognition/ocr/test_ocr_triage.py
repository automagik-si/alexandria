#!/usr/bin/env python3
"""Unit tests for OCR page triage & Brazilian NF-e / FEBRABAN boleto validators (`cognition/ocr/`)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

OCR_DIR = Path(__file__).resolve().parent
if str(OCR_DIR) not in sys.path:
    sys.path.insert(0, str(OCR_DIR))

from ocr_triage import (
    PageSignals,
    _febraban_barcode_mod11,
    _febraban_mod10,
    compute_nfe_check_digit,
    estimate_batch_ocr_savings,
    is_valid_boleto_linha_digitavel,
    is_valid_nfe_access_key,
    triage_pdf_page,
)


class OcrTriageAndBrazilDocTests(unittest.TestCase):
    def test_triage_routes_born_digital_to_native_and_scans_or_tables_to_vlm(self) -> None:
        clean = triage_pdf_page(PageSignals(page_number=1, extracted_char_count=1800, image_area_ratio=0.05))
        self.assertEqual(clean.route, "native_text_extract")

        scanned = triage_pdf_page(PageSignals(page_number=2, extracted_char_count=0, image_area_ratio=0.92))
        self.assertEqual(scanned.route, "gpu_vlm_ocr")
        self.assertEqual(scanned.reason, "scanned_image_page")

        table = triage_pdf_page(
            PageSignals(page_number=3, extracted_char_count=900, image_area_ratio=0.10, table_or_chart_detected=True)
        )
        self.assertEqual(table.route, "gpu_vlm_ocr")
        self.assertEqual(table.reason, "complex_table_or_chart")

    def test_batch_triage_achieves_high_energy_savings_on_mixed_pdfs(self) -> None:
        # 8 clean born-digital pages + 2 scanned/table pages (realistic 80/20 enterprise PDF batch)
        pages = [PageSignals(page_number=i, extracted_char_count=2000, image_area_ratio=0.02) for i in range(1, 9)] + [
            PageSignals(page_number=9, extracted_char_count=10, image_area_ratio=0.95),
            PageSignals(page_number=10, extracted_char_count=500, image_area_ratio=0.20, table_or_chart_detected=True),
        ]
        stats = estimate_batch_ocr_savings(pages)
        self.assertEqual(stats["native_pages"], 8)
        self.assertEqual(stats["vlm_pages"], 2)
        self.assertGreater(stats["energy_saved_pct"], 75.0)
        self.assertGreater(stats["latency_saved_pct"], 75.0)

    def test_nfe_44_digit_access_key_mod11_validation(self) -> None:
        # Synthetic UF=35, AAMM=2612, CNPJ=00000000000191, mod=55, ser=001, nNF=000000123, tpEmis=1, cNF=12345678
        prefix43 = "3526120000000000019155001000000123112345678"
        dv = compute_nfe_check_digit(prefix43)
        valid_key = f"{prefix43}{dv}"
        self.assertTrue(is_valid_nfe_access_key(valid_key))
        # Flip last digit -> must fail!
        bad_key = f"{prefix43}{(dv + 1) % 10}"
        self.assertFalse(is_valid_nfe_access_key(bad_key))
        # Invalid month (13) -> must fail!
        bad_month_prefix = "3526130000000000019155001000000123112345678"
        self.assertFalse(is_valid_nfe_access_key(f"{bad_month_prefix}{compute_nfe_check_digit(bad_month_prefix)}"))

    def test_febraban_boleto_47_digit_linha_digitavel_validation(self) -> None:
        # Build a mathematically valid synthetic 47-digit banking boleto linha digitável
        bank_currency = "0019"
        fator_valor = "99990000015000"  # R$ 150,00
        campo_livre = "1234567890123456789012345"  # 25 digits
        barcode_no_dv = bank_currency + fator_valor + campo_livre
        dv_geral = _febraban_barcode_mod11(barcode_no_dv)

        c1 = bank_currency + campo_livre[0:5]
        c2 = campo_livre[5:15]
        c3 = campo_livre[15:25]
        linha = f"{c1}{_febraban_mod10(c1)}{c2}{_febraban_mod10(c2)}{c3}{_febraban_mod10(c3)}{dv_geral}{fator_valor}"

        self.assertEqual(len(linha), 47)
        self.assertTrue(is_valid_boleto_linha_digitavel(linha))

        # Corrupt a single digit in campo_livre -> caught immediately!
        corrupted = linha[:12] + ("0" if linha[12] != "0" else "1") + linha[13:]
        self.assertFalse(is_valid_boleto_linha_digitavel(corrupted))


if __name__ == "__main__":
    unittest.main()
