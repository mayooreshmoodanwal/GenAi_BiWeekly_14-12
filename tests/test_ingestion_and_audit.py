"""Unit and integration tests for AeroVantage X9 ingestion, audit, chunking, and fact extraction."""

from pathlib import Path
import pytest

from app.ingestion import (
    build_audit_report,
    build_sections_and_chunks,
    extract_pages,
    extract_technical_facts,
    process_pages_and_boilerplate,
    validate_and_hash_pdf,
)

MANUAL_PDF = Path(__file__).resolve().parent.parent / "aerovantage_x9_drone_manual_50p.pdf"


def test_pdf_validation_rejects_bad_files():
    with pytest.raises(ValueError):
        validate_and_hash_pdf(b"", "empty.pdf")
    with pytest.raises(ValueError):
        validate_and_hash_pdf(b"%PDF-1.4...", "not_a_pdf.txt")
    with pytest.raises(ValueError):
        validate_and_hash_pdf(b"NOTPDFDATA", "bad.pdf")


def test_page_extraction_and_audit_on_manual():
    raw_bytes = MANUAL_PDF.read_bytes()
    name, sha = validate_and_hash_pdf(raw_bytes, MANUAL_PDF.name)
    assert name == "aerovantage_x9_drone_manual_50p.pdf"
    assert len(sha) == 64

    raw_pages = extract_pages(MANUAL_PDF)
    assert len(raw_pages) == 50
    assert [p["page_number"] for p in raw_pages] == list(range(1, 51))

    pages = process_pages_and_boilerplate(raw_pages)
    audit = build_audit_report("doc_1", name, sha, len(raw_bytes), pages)

    assert audit.total_pages == 50
    assert audit.extracted_pages == 50
    assert audit.short_or_empty_pages == []
    assert audit.pages_requiring_ocr == []
    assert audit.unique_technical_pages == [12, 29, 44]
    assert len(audit.boilerplate_pages) == 47
    assert "ERR_IMU_MAG_07" in audit.error_codes_detected

    # Verify page 29 module vs section header separation
    p29 = pages[28]
    assert p29.page_number == 29
    assert p29.module == 29
    assert "GIMBAL" in (p29.module_title or "")
    assert p29.section == "6.4"
    assert "LIPO BATTERY" in (p29.section_heading or "")
    assert not p29.is_boilerplate


def test_chunking_and_numerical_fact_extraction():
    pages = process_pages_and_boilerplate(extract_pages(MANUAL_PDF))
    sections, chunks = build_sections_and_chunks("doc_1", MANUAL_PDF.name, pages)

    assert len(sections) >= 50
    assert len(chunks) >= 50
    # Ensure no chunk merges across page boundaries
    page_set = {c.page_number for c in chunks}
    assert page_set == set(range(1, 51))

    facts = extract_technical_facts("doc_1", MANUAL_PDF.name, pages)
    values = {(f.page, f.value) for f in facts}
    assert (12, "ERR_IMU_MAG_07") in values
    assert (12, "15") in values
    assert (29, "3.60") in values
    assert (29, "3.45") in values
    assert (29, "3.30") in values
    assert (44, "38") in values
    assert (44, "70") in values
    assert (44, "19.5") in values
    # Ensure Stage 3 Critical didn't produce bogus "3 C" temperature fact
    assert all(not (f.value == "3" and f.unit == "C") for f in facts)

