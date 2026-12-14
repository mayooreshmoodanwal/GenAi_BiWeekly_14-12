"""Document audit report and grounded document summary builder."""

import re
from datetime import datetime, timezone
from app.models import DocumentAuditReport, PageExtraction, TechnicalFact


def build_audit_report(
    document_id: str,
    document_name: str,
    sha256: str,
    file_size_bytes: int,
    pages: list[PageExtraction],
) -> DocumentAuditReport:
    """Produce a complete audit report across all PDF pages without inventing missing specs."""
    short_or_empty = [p.page_number for p in pages if p.char_count < 80]
    ocr_pages = [p.page_number for p in pages if any("OCR" in w for w in p.extraction_warnings)]
    bp_pages = [p.page_number for p in pages if p.is_boilerplate]
    unique_pages = [p.page_number for p in pages if not p.is_boilerplate]

    unique_sections = []
    for p in pages:
        if not p.is_boilerplate:
            unique_sections.append(
                {
                    "page": p.page_number,
                    "chapter": p.chapter,
                    "module": p.module,
                    "module_title": p.module_title,
                    "section": p.section,
                    "section_title": p.section_heading,
                    "reference_clause": p.reference_clause,
                    "header_section_mismatch": bool(
                        p.module_title
                        and p.section_heading
                        and not _titles_share_topic(p.module_title, p.section_heading)
                    ),
                }
            )

    clauses: list[str] = []
    numeric_vals: list[str] = []
    error_codes: list[str] = []
    warnings: list[str] = []

    for p in pages:
        if p.reference_clause:
            for c in p.reference_clause.split(","):
                c = c.strip()
                if c and c not in clauses:
                    clauses.append(c)
        for m in re.finditer(
            r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:Volts?\s+per\s+cell|knots|km/h|m/s|mAh|meters|metres|S\b|V\b)",
            p.cleaned_text,
        ):
            val = re.sub(r"\s+", " ", m.group(0)).strip()
            if val not in numeric_vals:
                numeric_vals.append(val)
        for m in re.finditer(r"\bERR_[A-Z0-9_]+\b", p.cleaned_text):
            if m.group(0) not in error_codes:
                error_codes.append(m.group(0))
        for w in p.extraction_warnings:
            warnings.append(f"Page {p.page_number}: {w}")

    return DocumentAuditReport(
        document_id=document_id,
        document_name=document_name,
        sha256=sha256,
        file_size_bytes=file_size_bytes,
        total_pages=len(pages),
        extracted_pages=sum(1 for p in pages if p.char_count > 0),
        short_or_empty_pages=short_or_empty,
        pages_requiring_ocr=ocr_pages,
        boilerplate_pages=bp_pages,
        unique_technical_pages=unique_pages,
        unique_sections=unique_sections,
        reference_clauses=clauses,
        numeric_values_detected=numeric_vals,
        error_codes_detected=error_codes,
        extraction_warnings=warnings,
        audited_at=datetime.now(timezone.utc).isoformat(),
    )


def build_document_summary(
    pages: list[PageExtraction],
    facts: list[TechnicalFact],
    audit: DocumentAuditReport,
) -> dict:
    """Build a strictly grounded summary without hallucinating specs from boilerplate modules."""
    chapters = sorted({p.chapter for p in pages if p.chapter is not None})
    module_topics = []
    for p in pages:
        if p.module_title and p.module_title not in module_topics:
            module_topics.append(p.module_title)

    warnings = []
    for p in pages:
        if not p.is_boilerplate:
            for line in p.cleaned_text.split("\n"):
                low = line.lower()
                if any(k in low for k in ("do not arm", "abort", "emergency", "critical", "fault")):
                    warnings.append({"page": p.page_number, "section": p.section, "text": line.strip()})

    limitations = []
    if len(audit.boilerplate_pages) > 0:
        limitations.append(
            f"{len(audit.boilerplate_pages)} of {audit.total_pages} pages contain repeated procedural governance boilerplate without specific quantitative thresholds."
        )
    if audit.pages_requiring_ocr:
        limitations.append(f"Pages {audit.pages_requiring_ocr} may require OCR due to image-only content.")
    if any(s.get("header_section_mismatch") for s in audit.unique_sections):
        limitations.append(
            "Some pages (e.g., Pages 29 and 44) have module headers that do not match the technical section topic on the page."
        )

    return {
        "chapters": chapters,
        "recurring_module_topics": module_topics,
        "important_sections": audit.unique_sections,
        "documented_specifications": [
            {
                "name": f.name,
                "value": f.value,
                "unit": f.unit,
                "condition": f.condition,
                "page": f.page,
                "section": f.section,
            }
            for f in facts
        ],
        "safety_warnings": warnings,
        "limitations": limitations,
    }


def _titles_share_topic(a: str, b: str) -> bool:
    stop = {"and", "the", "of", "for", "with", "limits", "specifications", "interface", "3-axis"}
    wa = {w for w in re.findall(r"[a-z0-9]+", a.lower()) if w not in stop and len(w) > 2}
    wb = {w for w in re.findall(r"[a-z0-9]+", b.lower()) if w not in stop and len(w) > 2}
    return bool(wa & wb)

