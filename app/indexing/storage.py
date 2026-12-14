"""SQLite persistence layer for documents, pages, sections, chunks, facts, conversations, feedback, and eval runs."""

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.models import (
    ChatMessageRecord,
    Citation,
    ChunkRecord,
    ConversationDetail,
    ConversationSummary,
    DocumentAuditReport,
    DocumentRecord,
    EvalCaseResult,
    EvalSummary,
    PageExtraction,
    RetrievalDebugTrace,
    RetrievedPassage,
    SectionRecord,
    TechnicalFact,
)


class AppStorage:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    document_name TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    total_pages INTEGER NOT NULL,
                    extracted_pages INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    unique_section_count INTEGER NOT NULL DEFAULT 0,
                    boilerplate_page_count INTEGER NOT NULL DEFAULT 0,
                    fact_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    ingestion_errors_json TEXT NOT NULL DEFAULT '[]',
                    embedding_provider TEXT,
                    embedding_model TEXT,
                    indexed_at TEXT,
                    created_at TEXT NOT NULL,
                    audit_report_json TEXT,
                    summary_json TEXT
                );

                CREATE TABLE IF NOT EXISTS pages (
                    document_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    printed_page_number INTEGER,
                    chapter INTEGER,
                    module INTEGER,
                    module_title TEXT,
                    section TEXT,
                    reference_clause TEXT,
                    page_heading TEXT,
                    section_heading TEXT,
                    raw_text TEXT NOT NULL,
                    cleaned_text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    is_boilerplate INTEGER NOT NULL DEFAULT 0,
                    boilerplate_cluster_id TEXT,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY (document_id, page_number),
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS sections (
                    section_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chapter INTEGER,
                    module INTEGER,
                    module_title TEXT,
                    section TEXT,
                    reference_clause TEXT,
                    section_title TEXT,
                    text TEXT NOT NULL,
                    is_boilerplate INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    printed_page_number INTEGER,
                    chapter INTEGER,
                    module INTEGER,
                    module_title TEXT,
                    section TEXT,
                    reference_clause TEXT,
                    section_title TEXT,
                    parent_section_id TEXT,
                    chunk_type TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    is_boilerplate INTEGER NOT NULL DEFAULT 0,
                    source_type TEXT NOT NULL DEFAULT 'original_pdf',
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS facts (
                    fact_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    fact_type TEXT NOT NULL,
                    name TEXT NOT NULL,
                    value TEXT NOT NULL,
                    unit TEXT,
                    condition TEXT,
                    page INTEGER NOT NULL,
                    section TEXT,
                    error_code TEXT,
                    source_text TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    document_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    answerable INTEGER,
                    confidence TEXT,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    retrieved_passages_json TEXT NOT NULL DEFAULT '[]',
                    used_facts_json TEXT NOT NULL DEFAULT '[]',
                    limitations_json TEXT NOT NULL DEFAULT '[]',
                    debug_trace_json TEXT,
                    provider_used TEXT,
                    model_used TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    message_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    notes TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    category_breakdown_json TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS index_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------- Documents ----------

    def get_document_by_sha256(self, sha256: str) -> Optional[DocumentRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? LIMIT 1", (sha256,)
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE document_id = ? LIMIT 1", (document_id,)
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_doc(r) for r in rows]

    def upsert_document(self, doc: DocumentRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO documents (
                    document_id, document_name, sha256, file_size_bytes, total_pages, extracted_pages,
                    chunk_count, unique_section_count, boilerplate_page_count, fact_count,
                    status, ingestion_errors_json, embedding_provider, embedding_model,
                    indexed_at, created_at, audit_report_json, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    document_name=excluded.document_name,
                    sha256=excluded.sha256,
                    file_size_bytes=excluded.file_size_bytes,
                    total_pages=excluded.total_pages,
                    extracted_pages=excluded.extracted_pages,
                    chunk_count=excluded.chunk_count,
                    unique_section_count=excluded.unique_section_count,
                    boilerplate_page_count=excluded.boilerplate_page_count,
                    fact_count=excluded.fact_count,
                    status=excluded.status,
                    ingestion_errors_json=excluded.ingestion_errors_json,
                    embedding_provider=excluded.embedding_provider,
                    embedding_model=excluded.embedding_model,
                    indexed_at=excluded.indexed_at,
                    audit_report_json=excluded.audit_report_json,
                    summary_json=excluded.summary_json
                """,
                (
                    doc.document_id,
                    doc.document_name,
                    doc.sha256,
                    doc.file_size_bytes,
                    doc.total_pages,
                    doc.extracted_pages,
                    doc.chunk_count,
                    doc.unique_section_count,
                    doc.boilerplate_page_count,
                    doc.fact_count,
                    doc.status,
                    json.dumps(doc.ingestion_errors),
                    doc.embedding_provider,
                    doc.embedding_model,
                    doc.indexed_at,
                    doc.created_at,
                    doc.audit_report.model_dump_json() if doc.audit_report else None,
                    json.dumps(doc.summary) if doc.summary else None,
                ),
            )

    def delete_document(self, document_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

    def replace_document_content(
        self,
        document_id: str,
        pages: list[PageExtraction],
        sections: list[SectionRecord],
        chunks: list[ChunkRecord],
        facts: list[TechnicalFact],
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
            self._conn.execute("DELETE FROM sections WHERE document_id = ?", (document_id,))
            self._conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            self._conn.execute("DELETE FROM facts WHERE document_id = ?", (document_id,))

            self._conn.executemany(
                """
                INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        document_id,
                        p.page_number,
                        p.printed_page_number,
                        p.chapter,
                        p.module,
                        p.module_title,
                        p.section,
                        p.reference_clause,
                        p.page_heading,
                        p.section_heading,
                        p.raw_text,
                        p.cleaned_text,
                        p.char_count,
                        int(p.is_boilerplate),
                        p.boilerplate_cluster_id,
                        json.dumps(p.extraction_warnings),
                    )
                    for p in pages
                ],
            )
            self._conn.executemany(
                "INSERT INTO sections VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        s.section_id,
                        s.document_id,
                        s.page_number,
                        s.chapter,
                        s.module,
                        s.module_title,
                        s.section,
                        s.reference_clause,
                        s.section_title,
                        s.text,
                        int(s.is_boilerplate),
                    )
                    for s in sections
                ],
            )
            self._conn.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        c.chunk_id,
                        c.document_id,
                        c.document_name,
                        c.page_number,
                        c.printed_page_number,
                        c.chapter,
                        c.module,
                        c.module_title,
                        c.section,
                        c.reference_clause,
                        c.section_title,
                        c.parent_section_id,
                        c.chunk_type,
                        c.token_count,
                        c.text,
                        c.normalized_text,
                        c.content_hash,
                        int(c.is_boilerplate),
                        c.source_type,
                    )
                    for c in chunks
                ],
            )
            self._conn.executemany(
                "INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        f.fact_id,
                        f.document_id,
                        f.document_name,
                        f.fact_type,
                        f.name,
                        f.value,
                        f.unit,
                        f.condition,
                        f.page,
                        f.section,
                        f.error_code,
                        f.source_text,
                    )
                    for f in facts
                ],
            )

    def get_page(self, document_id: str, page_number: int) -> Optional[PageExtraction]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM pages WHERE document_id = ? AND page_number = ?",
                (document_id, page_number),
            ).fetchone()
        return self._row_to_page(row) if row else None

    def list_pages(self, document_id: str) -> list[PageExtraction]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM pages WHERE document_id = ? ORDER BY page_number ASC",
                (document_id,),
            ).fetchall()
        return [self._row_to_page(r) for r in rows]

    def list_sections(self, document_id: Optional[str] = None) -> list[SectionRecord]:
        with self._lock:
            if document_id:
                rows = self._conn.execute(
                    "SELECT * FROM sections WHERE document_id = ? ORDER BY page_number ASC",
                    (document_id,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM sections ORDER BY page_number ASC").fetchall()
        return [
            SectionRecord(
                section_id=r["section_id"],
                document_id=r["document_id"],
                page_number=r["page_number"],
                chapter=r["chapter"],
                module=r["module"],
                module_title=r["module_title"],
                section=r["section"],
                reference_clause=r["reference_clause"],
                section_title=r["section_title"],
                text=r["text"],
                is_boilerplate=bool(r["is_boilerplate"]),
            )
            for r in rows
        ]

    def list_chunks(self, document_id: Optional[str] = None) -> list[ChunkRecord]:
        with self._lock:
            if document_id:
                rows = self._conn.execute(
                    "SELECT * FROM chunks WHERE document_id = ? ORDER BY page_number ASC, chunk_id ASC",
                    (document_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM chunks ORDER BY document_id ASC, page_number ASC, chunk_id ASC"
                ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
        return {r["chunk_id"]: self._row_to_chunk(r) for r in rows}

    def list_facts(self, document_id: Optional[str] = None) -> list[TechnicalFact]:
        with self._lock:
            if document_id:
                rows = self._conn.execute(
                    "SELECT * FROM facts WHERE document_id = ? ORDER BY page ASC", (document_id,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM facts ORDER BY page ASC").fetchall()
        return [
            TechnicalFact(
                fact_id=r["fact_id"],
                document_id=r["document_id"],
                document_name=r["document_name"],
                fact_type=r["fact_type"],
                name=r["name"],
                value=r["value"],
                unit=r["unit"],
                condition=r["condition"],
                page=r["page"],
                section=r["section"],
                error_code=r["error_code"],
                source_text=r["source_text"],
            )
            for r in rows
        ]

    # ---------- Conversations & Messages ----------

    def create_conversation(
        self, conversation_id: str, title: str, document_id: Optional[str] = None
    ) -> ConversationSummary:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
                (conversation_id, title, document_id, now, now),
            )
        return ConversationSummary(
            conversation_id=conversation_id,
            title=title,
            document_id=document_id,
            message_count=0,
            created_at=now,
            updated_at=now,
        )

    def rename_conversation(self, conversation_id: str, title: str) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ?",
                (title, now, conversation_id),
            )
        return cur.rowcount > 0

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,)
            )
        return cur.rowcount > 0

    def clear_conversation_messages(self, conversation_id: str) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?", (conversation_id,)
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (now, conversation_id),
            )
        return cur.rowcount >= 0

    def list_conversations(self) -> list[ConversationSummary]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.*, COUNT(m.message_id) AS msg_count
                FROM conversations c
                LEFT JOIN messages m ON c.conversation_id = m.conversation_id
                GROUP BY c.conversation_id
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
        return [
            ConversationSummary(
                conversation_id=r["conversation_id"],
                title=r["title"],
                document_id=r["document_id"],
                message_count=r["msg_count"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def get_conversation(self, conversation_id: str) -> Optional[ConversationDetail]:
        with self._lock:
            c_row = self._conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
            if not c_row:
                return None
            m_rows = self._conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
        messages = [self._row_to_message(r) for r in m_rows]
        return ConversationDetail(
            conversation_id=c_row["conversation_id"],
            title=c_row["title"],
            document_id=c_row["document_id"],
            message_count=len(messages),
            created_at=c_row["created_at"],
            updated_at=c_row["updated_at"],
            messages=messages,
        )

    def add_message(self, msg: ChatMessageRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg.message_id,
                    msg.conversation_id,
                    msg.role,
                    msg.content,
                    int(msg.answerable) if msg.answerable is not None else None,
                    msg.confidence,
                    json.dumps([c.model_dump() for c in msg.citations]),
                    json.dumps([p.model_dump() for p in msg.retrieved_passages]),
                    json.dumps([f.model_dump() for f in msg.used_facts]),
                    json.dumps(msg.limitations),
                    msg.debug_trace.model_dump_json() if msg.debug_trace else None,
                    msg.provider_used,
                    msg.model_used,
                    msg.created_at,
                ),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (msg.created_at, msg.conversation_id),
            )

    # ---------- Feedback & Eval Runs & Index Metadata ----------

    def save_feedback(self, feedback_id: str, message_id: str, conversation_id: str, label: str, notes: str | None) -> dict:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?)",
                (feedback_id, message_id, conversation_id, label, notes, now),
            )
        return {
            "feedback_id": feedback_id,
            "message_id": message_id,
            "conversation_id": conversation_id,
            "label": label,
            "notes": notes,
            "created_at": now,
        }

    def list_feedback(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM feedback ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def save_eval_run(self, summary: EvalSummary) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO eval_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    summary.run_id,
                    summary.label,
                    summary.document_id,
                    json.dumps(summary.config),
                    json.dumps(summary.metrics),
                    json.dumps(summary.category_breakdown),
                    json.dumps([r.model_dump() for r in summary.results]),
                    summary.created_at,
                ),
            )

    def list_eval_runs(self) -> list[EvalSummary]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM eval_runs ORDER BY created_at DESC").fetchall()
        out: list[EvalSummary] = []
        for r in rows:
            out.append(
                EvalSummary(
                    run_id=r["run_id"],
                    label=r["label"],
                    document_id=r["document_id"],
                    config=json.loads(r["config_json"]),
                    total_cases=len(json.loads(r["results_json"])),
                    answerable_cases=sum(1 for x in json.loads(r["results_json"]) if not x["should_refuse"]),
                    unanswerable_cases=sum(1 for x in json.loads(r["results_json"]) if x["should_refuse"]),
                    metrics=json.loads(r["metrics_json"]),
                    category_breakdown=json.loads(r["category_breakdown_json"]),
                    results=[EvalCaseResult(**x) for x in json.loads(r["results_json"])],
                    created_at=r["created_at"],
                )
            )
        return out

    def set_index_meta(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO index_metadata VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def get_index_meta(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM index_metadata").fetchall()
        return {r["key"]: r["value"] for r in rows}

    # ---------- Row Mappers ----------

    def _row_to_doc(self, r: sqlite3.Row) -> DocumentRecord:
        audit = DocumentAuditReport(**json.loads(r["audit_report_json"])) if r["audit_report_json"] else None
        summary = json.loads(r["summary_json"]) if r["summary_json"] else None
        return DocumentRecord(
            document_id=r["document_id"],
            document_name=r["document_name"],
            sha256=r["sha256"],
            file_size_bytes=r["file_size_bytes"],
            total_pages=r["total_pages"],
            extracted_pages=r["extracted_pages"],
            chunk_count=r["chunk_count"],
            unique_section_count=r["unique_section_count"],
            boilerplate_page_count=r["boilerplate_page_count"],
            fact_count=r["fact_count"],
            status=r["status"],
            ingestion_errors=json.loads(r["ingestion_errors_json"]),
            embedding_provider=r["embedding_provider"],
            embedding_model=r["embedding_model"],
            indexed_at=r["indexed_at"],
            created_at=r["created_at"],
            audit_report=audit,
            summary=summary,
        )

    def _row_to_page(self, r: sqlite3.Row) -> PageExtraction:
        return PageExtraction(
            page_number=r["page_number"],
            printed_page_number=r["printed_page_number"],
            chapter=r["chapter"],
            module=r["module"],
            module_title=r["module_title"],
            section=r["section"],
            reference_clause=r["reference_clause"],
            page_heading=r["page_heading"],
            section_heading=r["section_heading"],
            raw_text=r["raw_text"],
            cleaned_text=r["cleaned_text"],
            char_count=r["char_count"],
            is_boilerplate=bool(r["is_boilerplate"]),
            boilerplate_cluster_id=r["boilerplate_cluster_id"],
            extraction_warnings=json.loads(r["warnings_json"]),
        )

    def _row_to_chunk(self, r: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=r["chunk_id"],
            document_id=r["document_id"],
            document_name=r["document_name"],
            page_number=r["page_number"],
            printed_page_number=r["printed_page_number"],
            chapter=r["chapter"],
            module=r["module"],
            module_title=r["module_title"],
            section=r["section"],
            reference_clause=r["reference_clause"],
            section_title=r["section_title"],
            parent_section_id=r["parent_section_id"],
            chunk_type=r["chunk_type"],
            token_count=r["token_count"],
            text=r["text"],
            normalized_text=r["normalized_text"],
            content_hash=r["content_hash"],
            is_boilerplate=bool(r["is_boilerplate"]),
            source_type=r["source_type"],
        )

    def _row_to_message(self, r: sqlite3.Row) -> ChatMessageRecord:
        return ChatMessageRecord(
            message_id=r["message_id"],
            conversation_id=r["conversation_id"],
            role=r["role"],
            content=r["content"],
            answerable=bool(r["answerable"]) if r["answerable"] is not None else None,
            confidence=r["confidence"],
            citations=[Citation(**c) for c in json.loads(r["citations_json"])],
            retrieved_passages=[RetrievedPassage(**p) for p in json.loads(r["retrieved_passages_json"])],
            used_facts=[TechnicalFact(**f) for f in json.loads(r["used_facts_json"])],
            limitations=json.loads(r["limitations_json"]),
            debug_trace=RetrievalDebugTrace(**json.loads(r["debug_trace_json"])) if r["debug_trace_json"] else None,
            provider_used=r["provider_used"],
            model_used=r["model_used"],
            created_at=r["created_at"],
        )

