"""Page-aware text normalization, structure parsing, and boilerplate detection."""

import hashlib
import re
from collections import Counter
from app.models import PageExtraction

DOC_HEADER_RE = re.compile(
    r"^AeroVantage X9 Industrial Hexacopter Technical Maintenance Manual\s*-\s*Official Reference Corpus\s*$",
    re.I | re.M,
)
DOC_PAGE_LINE_RE = re.compile(r"^Document Page\s+(\d+)\s+of\s+(\d+)\s*$", re.I | re.M)
FOOTER_LINE_RE = re.compile(
    r"^Page\s+(\d+)\s+of\s+(\d+)\s*(?:\|\s*Confidential.*)?$",
    re.I | re.M,
)
CHAPTER_MODULE_RE = re.compile(
    r"CHAPTER\s+(\d+)\s*\|\s*MODULE\s+(\d+(?:\.\d+)?)\s*:\s*(.+?)(?=\n={3,}|\n-{3,}|\nSECTION|\n\d+\.|\Z)",
    re.I | re.S,
)
SECTION_RE = re.compile(
    r"(?m)^\s*SECTION\s+([0-9]+(?:\.[0-9]+)*)\s*:\s*([^\n]+)"
)
REF_CLAUSE_RE = re.compile(
    r"(?:\bRef-\d+-\d+\b|Reference Clause\s+\d+(?:\.\d+)*)",
    re.I,
)


def clean_page_text(raw_text: str) -> str:
    """Clean headers/footers and broken line wraps while preserving numbers, codes, sections, and bullets."""
    t = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "")
    t = DOC_HEADER_RE.sub("", t)
    t = DOC_PAGE_LINE_RE.sub("", t)
    t = FOOTER_LINE_RE.sub("", t)
    # Remove full-width divider lines like =====
    t = re.sub(r"(?m)^\s*[=_-]{5,}\s*$", "", t)
    # Normalize common ligatures without altering numbers/symbols
    t = t.replace("ﬁ", "fi").replace("ﬂ", "fl")
    # De-hyphenate line-wrapped words (lowercase continuation) while preserving ERR_ / hyphenated codes
    t = re.sub(r"([a-z])-\n([a-z])", r"\1\2", t)

    # Collapse wrapped lines inside paragraphs without breaking headings, sections, bullets, or numbered lists
    lines = [line.rstrip() for line in t.split("\n")]
    out_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue

        is_structural = bool(
            re.match(r"^(?:CHAPTER\s+\d+|SECTION\s+\d|MODULE\s+\d|\d+\.\s|\d+\.\d+|- |\* |• |Operational Compliance Note)", stripped, re.I)
        )
        if not out_lines or out_lines[-1] == "" or is_structural:
            out_lines.append(stripped)
        else:
            prev = out_lines[-1]
            # Keep heading lines separated from following prose
            is_prev_heading = bool(
                re.match(r"^(?:CHAPTER\s+\d+|SECTION\s+\d|\d+\.\s+)", prev, re.I)
                and (prev.endswith((")", ":")) or "(Reference Clause" in prev or prev.isupper())
            )
            if is_prev_heading:
                out_lines.append(stripped)
            elif prev.endswith((".", ":", "!", "?", ")")) and re.match(r"^(?:SECTION|CHAPTER|Operational|\d+\.)", stripped, re.I):
                out_lines.append(stripped)
            elif prev.endswith((".", "!", "?")) and len(prev) < 60:
                out_lines.append(stripped)
            else:
                out_lines[-1] = f"{prev} {stripped}"

    cleaned = "\n".join(out_lines)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_metadata_fields(raw_text: str) -> dict:
    """Parse printed page number, chapter, module, module title, section, and reference clauses."""
    printed_page = None
    m_pg = DOC_PAGE_LINE_RE.search(raw_text) or FOOTER_LINE_RE.search(raw_text)
    if m_pg:
        printed_page = int(m_pg.group(1))

    chapter = None
    module = None
    module_title = None
    m_cm = CHAPTER_MODULE_RE.search(raw_text)
    if m_cm:
        chapter = int(m_cm.group(1))
        module = int(float(m_cm.group(2)))
        module_title = re.sub(r"\s+", " ", m_cm.group(3)).strip()

    m_sec = SECTION_RE.search(raw_text)
    section = m_sec.group(1).strip() if m_sec else None
    section_heading = re.sub(r"\s+", " ", m_sec.group(2)).strip() if m_sec else None

    clauses = REF_CLAUSE_RE.findall(raw_text)
    reference_clause = ", ".join(dict.fromkeys(c.strip() for c in clauses)) if clauses else None

    # Fallback section from Reference Clause if explicit SECTION X.Y absent
    if not section and clauses:
        m_num = re.search(r"(\d+\.\d+)", clauses[0])
        if m_num:
            section = m_num.group(1)

    return {
        "printed_page_number": printed_page,
        "chapter": chapter,
        "module": module,
        "module_title": module_title,
        "section": section,
        "section_heading": section_heading,
        "reference_clause": reference_clause,
    }


def _boilerplate_fingerprint(cleaned_text: str, module_title: str | None) -> str:
    """Normalize away page/module/topic tokens so structurally identical boilerplate pages cluster together."""
    norm = cleaned_text
    # Remove the top CHAPTER | MODULE line
    norm = re.sub(r"(?im)^CHAPTER\s+\d+\s*\|\s*MODULE\s+\d+(?:\.\d+)?\s*:.*$", "", norm)
    if module_title:
        norm = re.sub(re.escape(module_title), "TOPIC_TITLE", norm, flags=re.I)
    norm = re.sub(r"\bReference Clause\s+\d+\.\d+\b", "Reference Clause X.Y", norm, flags=re.I)
    norm = re.sub(r"\bModule\s+\d+\b", "Module N", norm, flags=re.I)
    norm = re.sub(r"\bPage\s+\d+\b", "Page N", norm, flags=re.I)
    norm = re.sub(r"\s+", " ", norm).strip().lower()
    return hashlib.md5(norm.encode("utf-8")).hexdigest()[:12]


def process_pages_and_boilerplate(raw_pages: list[dict]) -> list[PageExtraction]:
    """Clean all extracted pages, separate module vs section headers, and flag repeated boilerplate."""
    prelim: list[dict] = []
    fp_counts: Counter[str] = Counter()

    for p in raw_pages:
        raw_text = p["raw_text"]
        meta = _extract_metadata_fields(raw_text)
        # Strip the complete CHAPTER | MODULE header block (even when wrapped across lines) before cleaning body
        raw_without_header = CHAPTER_MODULE_RE.sub("", raw_text, count=1)
        cleaned = clean_page_text(raw_without_header)
        fp = _boilerplate_fingerprint(cleaned, meta["module_title"])
        fp_counts[fp] += 1
        prelim.append(
            {
                **p,
                **meta,
                "cleaned_text": cleaned,
                "fp": fp,
            }
        )

    extractions: list[PageExtraction] = []
    for item in prelim:
        # Only mark as boilerplate if the normalized body repeats >= 3 times across pages AND lacks unique SECTION X.Y / ERR_ codes
        has_explicit_section = bool(SECTION_RE.search(item["raw_text"]))
        has_error_code = bool(re.search(r"\bERR_[A-Z0-9_]+\b", item["raw_text"]))
        is_bp = (fp_counts[item["fp"]] >= 3) and not has_explicit_section and not has_error_code

        extractions.append(
            PageExtraction(
                page_number=item["page_number"],
                printed_page_number=item["printed_page_number"],
                chapter=item["chapter"],
                module=item["module"],
                module_title=item["module_title"],
                section=item["section"],
                reference_clause=item["reference_clause"],
                page_heading=item["module_title"],
                section_heading=item["section_heading"],
                raw_text=item["raw_text"],
                cleaned_text=item["cleaned_text"],
                char_count=item["char_count"],
                is_boilerplate=is_bp,
                boilerplate_cluster_id=item["fp"] if is_bp else None,
                extraction_warnings=item["warnings"],
            )
        )
    return extractions
