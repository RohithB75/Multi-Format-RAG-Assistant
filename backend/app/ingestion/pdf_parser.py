"""
PDF parsing with OCR fallback.

Most PDFs have a real text layer (pdfplumber handles these directly).
Scanned PDFs (image-only pages) need OCR. We check per-page: if
pdfplumber extracts near-empty text, we rasterize that page and run
Tesseract on it instead of failing silently.
"""
import pdfplumber
from pdf2image import convert_from_path
import pytesseract


def _ocr_page(pdf_path: str, page_number: int) -> str:
    """Rasterize a single page and OCR it. page_number is 1-indexed."""
    images = convert_from_path(
        pdf_path, first_page=page_number, last_page=page_number, dpi=300
    )
    if not images:
        return ""
    return pytesseract.image_to_string(images[0])


def parse_pdf(pdf_path: str) -> list[dict]:
    """
    Returns a list of {"text": str, "page": int} dicts, one per page.
    Falls back to OCR automatically for image-only pages.
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()

            # Heuristic: a real text page has more than a handful of chars.
            # Anything shorter is very likely a scanned/image page.
            if len(text) < 20:
                text = _ocr_page(pdf_path, i).strip()

            if text:
                pages.append({"text": text, "page": i})

    return pages
