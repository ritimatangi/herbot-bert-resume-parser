"""
extractor.py – Text Extraction Module for HerBOT Resume Parser.

This module handles extracting raw text from resume files in three formats:
1. PDF  – using pdfplumber (with OCR fallback for scanned pages)
2. DOCX – using python-docx (paragraphs + table cells)
3. Image (JPG, JPEG, PNG) – using pytesseract OCR with OpenCV preprocessing

Key Design Decisions:
- Imports are done lazily inside functions so the app does not crash at startup
  if an optional dependency is missing.
- PDF extraction tries pdfplumber first; if a page yields no text, it falls back
  to OCR on a rendered image of that page.
- Image preprocessing (grayscale, denoising, thresholding) improves OCR accuracy
  on noisy or low-quality scans.
- Unsupported file types raise ValueError with a clear message.
"""

from __future__ import annotations

import os

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".jpg", ".jpeg", ".png"}


def extract_text(file_path: str) -> str:
    """
    Extract text from a resume file by auto-detecting its extension.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        text = extract_from_pdf(file_path)
    elif ext == ".docx":
        text = extract_from_docx(file_path)
    elif ext in {".jpg", ".jpeg", ".png"}:
        text = extract_from_image(file_path)
    else:
        raise ValueError(
            f"Unsupported file format '{ext}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if not text or not text.strip():
        raise ValueError(
            f"No text could be extracted from '{file_path}'. "
            "The file may be empty, corrupted, or contain only non-text content."
        )

    return text


def extract_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file page-by-page using pdfplumber.
    Falls back to OCR for pages with no text layer.
    """
    try:
        import pdfplumber
    except ImportError as e:
        raise ImportError(
            "pdfplumber is not installed in the active environment. "
            "Run: python -m pip install pdfplumber"
        ) from e

    all_text = []

    try:
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()

                if page_text and page_text.strip():
                    all_text.append(page_text)
                else:
                    try:
                        page_image = page.to_image(resolution=300)
                        pil_image = page_image.original
                        ocr_text = _ocr_pil_image(pil_image)
                        if ocr_text and ocr_text.strip():
                            all_text.append(ocr_text)
                    except Exception as ocr_err:
                        print(
                            f"[WARNING] OCR fallback failed for page {page_num} "
                            f"of '{file_path}': {ocr_err}"
                        )
    except Exception as e:
        raise ValueError(f"Failed to read PDF '{file_path}': {e}") from e

    return "\n".join(all_text)


def extract_from_docx(file_path: str) -> str:
    """
    Extract text from a DOCX file, including paragraphs and table cells.
    """
    try:
        from docx import Document
    except ImportError as e:
        raise ImportError(
            "python-docx is not installed in the active environment. "
            "Run: python -m pip install python-docx"
        ) from e

    try:
        doc = Document(file_path)
    except Exception as e:
        raise ValueError(f"Failed to read DOCX '{file_path}': {e}") from e

    parts = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_texts = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_texts:
                parts.append(" | ".join(row_texts))

    return "\n".join(parts)


def extract_from_image(file_path: str) -> str:
    """
    Extract text from an image file using Tesseract OCR.
    """
    try:
        from PIL import Image
        import pytesseract
        import cv2
    except ImportError as e:
        raise ImportError(
            "Image OCR dependencies are missing. "
            "Run: python -m pip install pytesseract Pillow opencv-python"
        ) from e

    try:
        image = cv2.imread(file_path)
        if image is None:
            raise ValueError(f"OpenCV could not read image '{file_path}'.")
    except Exception as e:
        raise ValueError(f"Failed to load image '{file_path}': {e}") from e

    processed = preprocess_image_for_ocr(image)
    pil_image = Image.fromarray(processed)
    text = pytesseract.image_to_string(pil_image)
    return text


def preprocess_image_for_ocr(image):
    """
    Apply preprocessing steps to an image before OCR to improve accuracy.
    """
    try:
        import cv2
    except ImportError as e:
        raise ImportError(
            "opencv-python is not installed in the active environment. "
            "Run: python -m pip install opencv-python"
        ) from e

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )
    return thresh


def _ocr_pil_image(pil_image) -> str:
    """
    Run Tesseract OCR on a PIL Image and return the text.
    """
    try:
        import pytesseract
    except ImportError as e:
        raise ImportError(
            "pytesseract is not installed in the active environment. "
            "Run: python -m pip install pytesseract"
        ) from e

    return pytesseract.image_to_string(pil_image)