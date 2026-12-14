"""Safe PDF validation, SHA-256 fingerprinting, and page-wise text extraction."""

import hashlib
import logging
import re
import shutil
import subprocess
from pathlib import Path
from pypdf import PdfReader

logger = logging.getLogger(__name__)


def sanitize_filename(filename: str) -> str:
    """Strip path traversal components and restrict filename characters safely."""
    name = Path(filename).name.strip()
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    if not name or name.startswith("."):
        name = f"document_{name or 'upload'}.pdf"
    if not name.lower().endswith(".pdf"):
        raise ValueError("Only .pdf files are supported.")
    return name


def validate_and_hash_pdf(file_bytes: bytes, filename: str, max_upload_mb: int = 50) -> tuple[str, str]:
    """Validate PDF header, size, and readability; return (safe_name, sha256)."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
    max_bytes = max_upload_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise ValueError(f"File exceeds {max_upload_mb} MB limit ({len(file_bytes)} bytes).")
    if not file_bytes.lstrip()[:8].startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file: missing %PDF header signature.")
    safe_name = sanitize_filename(filename)
    sha256 = hashlib.sha256(file_bytes).hexdigest()
    return safe_name, sha256


def _pdftotext_page(pdf_path: Path, page_num: int) -> str:
    """Fallback single-page extraction using poppler pdftotext if available."""
    if not shutil.which("pdftotext"):
        return ""
    res = subprocess.run(
        ["pdftotext", "-f", str(page_num), "-l", str(page_num), "-layout", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return res.stdout if res.returncode == 0 else ""


def extract_pages(pdf_path: Path) -> list[dict]:
    """Extract text page-by-page using pypdf, preserving physical PDF page numbers."""
    reader = PdfReader(str(pdf_path))
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported without decryption.")

    pages: list[dict] = []
    for idx, page in enumerate(reader.pages, start=1):
        warnings: list[str] = []
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("pypdf extraction failed on page %d: %s", idx, exc)
            text = ""
            warnings.append(f"pypdf error on page {idx}: {exc}")

        if len(text.strip()) < 40:
            fallback = _pdftotext_page(pdf_path, idx)
            if len(fallback.strip()) > len(text.strip()):
                text = fallback
                warnings.append("Used pdftotext fallback for extraction.")

        # Detect embedded images when text is very short/empty (possible scanned page)
        has_images = False
        try:
            resources = page.get("/Resources") or {}
            xobj = resources.get("/XObject") if hasattr(resources, "get") else None
            if xobj:
                xobj_resolved = xobj.get_object()
                for obj in xobj_resolved.values():
                    resolved = obj.get_object()
                    if resolved.get("/Subtype") == "/Image":
                        has_images = True
                        break
        except Exception:
            pass

        needs_ocr = len(text.strip()) < 40 and has_images
        if len(text.strip()) == 0:
            warnings.append("Empty extracted text on page.")
        elif len(text.strip()) < 80:
            warnings.append("Unusually short extracted text (< 80 chars).")
        if needs_ocr:
            warnings.append("Page contains image XObjects with minimal text; OCR recommended.")

        pages.append(
            {
                "page_number": idx,
                "raw_text": text,
                "char_count": len(text),
                "needs_ocr": needs_ocr,
                "warnings": warnings,
            }
        )
    return pages

