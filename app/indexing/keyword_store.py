"""Persistent BM25 and exact technical identifier keyword index."""

import json
import re
import threading
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from app.models import ChunkRecord

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did",
    "i", "my", "me", "you", "your", "we", "our", "to", "of", "for",
    "in", "on", "at", "and", "or", "what", "which", "who", "how", "when",
    "where", "why", "can", "will", "be", "with", "it", "this", "that",
    "there", "from", "by", "as", "into", "about",
}

EXACT_IDENTIFIER_RE = re.compile(
    r"\b(?:ERR_[A-Z0-9_]+|Ref-\d+-\d+|SECTION\s+\d+(?:\.\d+)*|MODULE\s+\d+(?:\.\d+)?|"
    r"\d+\.\d+|\d{1,3}(?:,\d{3})+|\d+\s*(?:knots|km/h|m/s|mAh|Volts?|V|meters|metres|6S)|RTK-GPS)\b",
    re.I,
)


def tokenize_technical(text: str) -> list[str]:
    """Tokenize text while preserving error codes, decimals, section numbers, and hyphenated terms."""
    normalized = text.replace(",", "")
    tokens = re.findall(r"[a-z0-9]+(?:[._-][0-9a-z]+)*", normalized.lower())
    out: list[str] = []
    for tok in tokens:
        if tok in STOPWORDS:
            continue
        out.append(tok)
        # Also index sub-parts of underscore-joined codes like err_imu_mag_07
        if "_" in tok or "-" in tok:
            for part in re.split(r"[_-]", tok):
                if part and part not in STOPWORDS and len(part) >= 2:
                    out.append(part)
    return out


class KeywordIndex:
    """Disk-persisted BM25Okapi + exact-identifier index over normalized chunk texts."""

    def __init__(self, persist_path: Path):
        self.persist_path = persist_path
        self._lock = threading.Lock()
        self.chunk_ids: list[str] = []
        self.tokenized_docs: list[list[str]] = []
        self.chunk_meta: list[dict] = []
        self.bm25: Optional[BM25Okapi] = None
        self.load()

    def build_from_chunks(self, chunks: list[ChunkRecord]) -> None:
        with self._lock:
            self.chunk_ids = [c.chunk_id for c in chunks]
            self.tokenized_docs = [tokenize_technical(c.normalized_text) for c in chunks]
            self.chunk_meta = [
                {
                    "document_id": c.document_id,
                    "page_number": c.page_number,
                    "section": c.section,
                    "is_boilerplate": c.is_boilerplate,
                    "text_lower": c.normalized_text.lower(),
                }
                for c in chunks
            ]
            self.bm25 = BM25Okapi(self.tokenized_docs) if self.tokenized_docs else None
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunk_ids": self.chunk_ids,
            "tokenized_docs": self.tokenized_docs,
            "chunk_meta": self.chunk_meta,
        }
        self.persist_path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self) -> None:
        with self._lock:
            if not self.persist_path.exists():
                return
            try:
                payload = json.loads(self.persist_path.read_text(encoding="utf-8"))
                self.chunk_ids = payload.get("chunk_ids", [])
                self.tokenized_docs = payload.get("tokenized_docs", [])
                self.chunk_meta = payload.get("chunk_meta", [])
                self.bm25 = BM25Okapi(self.tokenized_docs) if self.tokenized_docs else None
            except Exception:
                self.chunk_ids = []
                self.tokenized_docs = []
                self.chunk_meta = []
                self.bm25 = None

    def search_bm25(
        self,
        query: str,
        top_k: int = 20,
        document_id: Optional[str] = None,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
        include_boilerplate: bool = True,
    ) -> list[tuple[str, float]]:
        with self._lock:
            if not self.bm25 or not self.chunk_ids:
                return []
            q_tokens = tokenize_technical(query)
            if not q_tokens:
                return []
            scores = self.bm25.get_scores(q_tokens)
            order = np.argsort(-scores)
            hits: list[tuple[str, float]] = []
            for idx in order:
                score = float(scores[idx])
                if score <= 0:
                    break
                meta = self.chunk_meta[idx]
                if not _matches_filters(meta, document_id, page_number, section, include_boilerplate):
                    continue
                hits.append((self.chunk_ids[idx], score))
                if len(hits) >= top_k:
                    break
            return hits

    def search_exact_identifiers(
        self,
        query: str,
        top_k: int = 10,
        document_id: Optional[str] = None,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
    ) -> list[tuple[str, float, list[str]]]:
        """Exact matching for error codes, decimals, sections, units, and quoted phrases."""
        identifiers = [m.group(0).strip().lower() for m in EXACT_IDENTIFIER_RE.finditer(query)]
        # Add explicit section references like "section 6.4" -> "6.4"
        for m in re.finditer(r"\bsection\s+(\d+(?:\.\d+)*)\b", query, re.I):
            identifiers.append(m.group(1).lower())
        for m in re.finditer(r"\bpage\s+(\d+)\b", query, re.I):
            identifiers.append(f"page {m.group(1)}")
        identifiers = list(dict.fromkeys(identifiers))
        if not identifiers:
            return []

        with self._lock:
            scored: list[tuple[str, float, list[str]]] = []
            for cid, meta in zip(self.chunk_ids, self.chunk_meta):
                if not _matches_filters(meta, document_id, page_number, section, True):
                    continue
                text_low = meta["text_lower"]
                matched = [ident for ident in identifiers if ident in text_low or ident.replace(",", "") in text_low.replace(",", "")]
                if matched:
                    # Prefer non-boilerplate chunks slightly on ties
                    bonus = 0.25 if not meta["is_boilerplate"] else 0.0
                    scored.append((cid, float(len(matched)) + bonus, matched))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_k]


def _matches_filters(
    meta: dict,
    document_id: Optional[str],
    page_number: Optional[int],
    section: Optional[str],
    include_boilerplate: bool,
) -> bool:
    if document_id and meta["document_id"] != document_id:
        return False
    if page_number is not None and meta["page_number"] != page_number:
        return False
    if section and (meta.get("section") or "").lower() != section.lower():
        return False
    if not include_boilerplate and meta.get("is_boilerplate"):
        return False
    return True

