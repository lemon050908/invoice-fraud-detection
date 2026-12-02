"""End-to-end OCR on a rendered, tilted invoice. Skipped when Tesseract is missing."""
import random

import pytest

pytest.importorskip("cv2")
pytesseract = pytest.importorskip("pytesseract")

import ingestion_pipeline as ip  # noqa: E402
import layout_parser as lp  # noqa: E402

try:
    pytesseract.get_tesseract_version()
    HAVE_TESSERACT = True
except Exception:
    HAVE_TESSERACT = False


@pytest.mark.skipif(not HAVE_TESSERACT, reason="Tesseract is not installed")
def test_ocr_reads_values_and_straightens_a_tilted_page(tmp_path):
    from PIL import Image

    image, _, expected = lp.make_invoice(random.Random(3), lp.TEST_VENDORS)
    path = tmp_path / "invoice.png"
    image.rotate(3, resample=Image.Resampling.BICUBIC, fillcolor="white").save(path)

    page = ip.process_file(path, tmp_path / "out")["pages"][0]
    texts = {w["text"] for w in page["words"]}
    assert expected["INVOICE_NUMBER"] in texts and expected["TOTAL_AMOUNT"] in texts
    assert abs(page["correction_angle"] + 3) <= 1
    assert all(len(w["bbox"]) == 4 and w["bbox"][0] < w["bbox"][2] for w in page["words"])
    assert (tmp_path / "out" / "invoice_png_ocr.json").exists()
