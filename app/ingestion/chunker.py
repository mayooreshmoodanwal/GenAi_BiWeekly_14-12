"""Structure-aware, page-aware, and token-aware parent-child chunking."""

import hashlib
import re
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.models import ChunkRecord, PageExtraction, SectionRecord

_ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Exact cl100k_base token count."""
    return len(_ENC.encode(text))


def _split_page_into_sections(page: PageExtraction) -> list[tuple[str | None, str | None, str]]:
    """Split a single page's cleaned text into logical sections without crossing page boundaries."""
    text = page.cleaned_text.strip()
    if not text:
        return []

    # If the page has a clear SECTION X.Y: TITLE block, preserve the core technical section together
    # and optionally keep trailing Operational Compliance Note attached or distinct
    lines = text.split("\n")
    blocks: list[tuple[str | None, str | None, list[str]]] = []
    cur_sec = page.section
    cur_title = page.section_heading or page.module_title
    cur_lines: list[str] = []

    sec_pat = re.compile(r"^\s*SECTION\s+([0-9]+(?:\.[0-9]+)*)\s*:\s*(.+)$", re.I)
    num_clause_pat = re.compile(r"^\s*(\d+\.\s+.+?)\s*(?:\(Reference Clause\s+([0-9]+(?:\.[0-9]+)*)\))?$", re.I)

    for line in lines:
        m_sec = sec_pat.match(line)
        if m_sec:
            if cur_lines:
                blocks.append((cur_sec, cur_title, cur_lines))
                cur_lines = []
            cur_sec = m_sec.group(1).strip()
            cur_title = m_sec.group(2).strip()
            cur_lines.append(line)
            continue

        # On boilerplate/multi-clause pages, detect numbered sub-headings ("1. Overview...", "2. Standard...")
        m_num = num_clause_pat.match(line)
        if m_num and not page.section_heading and len(line) < 120:
            if cur_lines:
                blocks.append((cur_sec, cur_title, cur_lines))
                cur_lines = []
            cur_sec = m_num.group(2).strip() if m_num.group(2) else page.section
            cur_title = re.sub(r"^\d+\.\s*", "", m_num.group(1)).strip()
            cur_lines.append(line)
            continue

        cur_lines.append(line)

    if cur_lines:
        blocks.append((cur_sec, cur_title, cur_lines))

    return [(s, t, "\n".join(ls).strip()) for s, t, ls in blocks if "\n".join(ls).strip()]


def build_sections_and_chunks(
    document_id: str,
    document_name: str,
    pages: list[PageExtraction],
    target_tokens: int = 500,
    overlap_tokens: int = 80,
    max_tokens: int = 650,
) -> tuple[list[SectionRecord], list[ChunkRecord]]:
    """Create parent section records and retrieval chunks per page without merging unrelated pages."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=target_tokens,
        chunk_overlap=overlap_tokens,
        separators=["\n\n", "\n- ", "\n", ". ", " ", ""],
    )

    sections: list[SectionRecord] = []
    chunks: list[ChunkRecord] = []

    for page in pages:
        # On unique technical pages (e.g., pages 12, 29, 44), keep the entire technical section
        # intact as one complete parent-child unit unless it exceeds max_tokens.
        if not page.is_boilerplate and count_tokens(page.cleaned_text) <= max_tokens:
            section_id = f"{document_id}_p{page.page_number}_s0"
            sec_title = page.section_heading or page.module_title
            sec_rec = SectionRecord(
                section_id=section_id,
                document_id=document_id,
                page_number=page.page_number,
                chapter=page.chapter,
                module=page.module,
                module_title=page.module_title,
                section=page.section,
                reference_clause=page.reference_clause,
                section_title=sec_title,
                text=page.cleaned_text,
                is_boilerplate=False,
            )
            sections.append(sec_rec)
            chunks.append(
                _make_chunk(
                    chunk_id=f"{document_id}-p{page.page_number}-c0",
                    document_id=document_id,
                    document_name=document_name,
                    page=page,
                    section_id=section_id,
                    section_code=page.section,
                    section_title=sec_title,
                    text=page.cleaned_text,
                    chunk_type="section",
                )
            )
            continue

        page_sections = _split_page_into_sections(page)
        if not page_sections:
            continue

        chunk_idx = 0
        for sec_idx, (sec_code, sec_title, sec_text) in enumerate(page_sections):
            section_id = f"{document_id}_p{page.page_number}_s{sec_idx}"
            sec_rec = SectionRecord(
                section_id=section_id,
                document_id=document_id,
                page_number=page.page_number,
                chapter=page.chapter,
                module=page.module,
                module_title=page.module_title,
                section=sec_code or page.section,
                reference_clause=page.reference_clause,
                section_title=sec_title,
                text=sec_text,
                is_boilerplate=page.is_boilerplate,
            )
            sections.append(sec_rec)

            tok_len = count_tokens(sec_text)
            if tok_len <= max_tokens:
                chunks.append(
                    _make_chunk(
                        chunk_id=f"{document_id}-p{page.page_number}-c{chunk_idx}",
                        document_id=document_id,
                        document_name=document_name,
                        page=page,
                        section_id=section_id,
                        section_code=sec_code or page.section,
                        section_title=sec_title,
                        text=sec_text,
                        chunk_type="section",
                    )
                )
                chunk_idx += 1
            else:
                pieces = splitter.split_text(sec_text)
                for piece in pieces:
                    piece = piece.strip()
                    if not piece:
                        continue
                    chunks.append(
                        _make_chunk(
                            chunk_id=f"{document_id}-p{page.page_number}-c{chunk_idx}",
                            document_id=document_id,
                            document_name=document_name,
                            page=page,
                            section_id=section_id,
                            section_code=sec_code or page.section,
                            section_title=sec_title,
                            text=piece,
                            chunk_type="child",
                        )
                    )
                    chunk_idx += 1

    return sections, chunks


def _make_chunk(
    chunk_id: str,
    document_id: str,
    document_name: str,
    page: PageExtraction,
    section_id: str,
    section_code: str | None,
    section_title: str | None,
    text: str,
    chunk_type: str,
) -> ChunkRecord:
    """Build ChunkRecord with provenance prefix in normalized_text for accurate indexing."""
    header_parts = [f"Page {page.page_number}"]
    if page.chapter is not None:
        header_parts.append(f"Chapter {page.chapter}")
    if page.module is not None:
        header_parts.append(f"Module {page.module}")
    if section_code:
        header_parts.append(f"Section {section_code}")
    if section_title:
        header_parts.append(section_title)
    if page.reference_clause:
        header_parts.append(page.reference_clause)

    normalized_text = f"[{' | '.join(header_parts)}]\n{text}"
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    return ChunkRecord(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=document_name,
        page_number=page.page_number,
        printed_page_number=page.printed_page_number,
        chapter=page.chapter,
        module=page.module,
        module_title=page.module_title,
        section=section_code,
        reference_clause=page.reference_clause,
        section_title=section_title,
        parent_section_id=section_id,
        chunk_type=chunk_type,  # type: ignore[arg-type]
        token_count=count_tokens(text),
        text=text,
        normalized_text=normalized_text,
        content_hash=content_hash,
        is_boilerplate=page.is_boilerplate,
        source_type="original_pdf",
    )

