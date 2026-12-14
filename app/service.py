"""Application service coordinator tying together ingestion, indexing, retrieval, generation, and evaluation."""

import json
import logging
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import Settings
from app.evaluation.runner import EvaluationRunner
from app.generation.pipeline import RagGenerationPipeline
from app.generation.providers import LLMService
from app.indexing.embeddings import EmbeddingService, ProviderUnavailableError
from app.indexing.keyword_store import KeywordIndex
from app.indexing.storage import AppStorage
from app.indexing.vector_store import PersistentVectorStore
from app.ingestion import (
    build_audit_report,
    build_document_summary,
    build_sections_and_chunks,
    extract_pages,
    extract_technical_facts,
    process_pages_and_boilerplate,
    validate_and_hash_pdf,
)
from app.models import (
    ChatMessageRecord,
    ChatRequest,
    CompareRequest,
    ConversationDetail,
    ConversationSummary,
    DocumentRecord,
    EvalRunRequest,
    EvalSummary,
    FeedbackRequest,
    RetrievedPassage,
    SearchRequest,
    SettingsUpdateRequest,
    StructuredAnswer,
    TechnicalFact,
)
from app.retrieval.engine import HybridRetrievalEngine
from app.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class AppService:
    """Thread-safe service facade for FastAPI endpoints and tests."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.ensure_dirs()
        self.storage = AppStorage(self.settings.sqlite_path)
        self.embedding_service = EmbeddingService(self.settings)
        self.vector_store = PersistentVectorStore(self.settings.chroma_dir, self.embedding_service)
        self.keyword_index = KeywordIndex(self.settings.bm25_path)
        self.reranker = CrossEncoderReranker(self.settings)
        self.retrieval = HybridRetrievalEngine(
            self.settings, self.storage, self.vector_store, self.keyword_index, self.reranker
        )
        self.llm_service = LLMService(self.settings)
        self.pipeline = RagGenerationPipeline(
            self.settings, self.storage, self.retrieval, self.llm_service
        )
        self.evaluator = EvaluationRunner(self.settings, self.storage, self.pipeline)
        self._ingest_lock = threading.Lock()
        self._indexing_logs: dict[str, list[str]] = {}

    def close(self) -> None:
        self.storage.close()

    def bootstrap_default_manual_if_empty(self, default_pdf: Optional[Path] = None) -> Optional[DocumentRecord]:
        """Index the bundled AeroVantage X9 manual on fresh empty state; reuse persisted index afterwards."""
        existing = self.storage.list_documents()
        if existing:
            # Ensure BM25 keyword index is synced if deleted externally while SQLite persisted
            if not self.keyword_index.chunk_ids:
                self.keyword_index.build_from_chunks(self.storage.list_chunks())
            return existing[0]

        pdf_path = default_pdf or Path("aerovantage_x9_drone_manual_50p.pdf")
        if pdf_path.exists():
            logger.info("Fresh store detected; indexing %s", pdf_path)
            doc, _ = self.ingest_pdf_bytes(pdf_path.read_bytes(), pdf_path.name)
            return doc
        return None

    # ---------- Ingestion & Index Management ----------

    def ingest_pdf_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        force_reindex: bool = False,
        target_tokens: Optional[int] = None,
        overlap_tokens: Optional[int] = None,
    ) -> tuple[DocumentRecord, bool]:
        """Validate, store, audit, chunk, and index a PDF. Returns (DocumentRecord, was_duplicate)."""
        safe_name, sha256 = validate_and_hash_pdf(
            file_bytes, filename, max_upload_mb=self.settings.max_upload_mb
        )

        with self._ingest_lock:
            existing = self.storage.get_document_by_sha256(sha256)
            if existing and not force_reindex:
                return existing, True

            doc_id = existing.document_id if existing else f"doc_{sha256[:12]}"
            logs: list[str] = [f"Validated {safe_name} ({len(file_bytes)} bytes, sha256={sha256[:12]}...)"]
            self._indexing_logs[doc_id] = logs

            pdf_dest = self.settings.uploads_dir / f"{doc_id}_{safe_name}"
            pdf_dest.write_bytes(file_bytes)
            now = datetime.now(timezone.utc).isoformat()

            # Persist initial uploaded state
            initial_doc = DocumentRecord(
                document_id=doc_id,
                document_name=safe_name,
                sha256=sha256,
                file_size_bytes=len(file_bytes),
                total_pages=0,
                extracted_pages=0,
                status="indexing",
                created_at=existing.created_at if existing else now,
            )
            self.storage.upsert_document(initial_doc)

            try:
                raw_pages = extract_pages(pdf_dest)
                logs.append(f"Extracted {len(raw_pages)} physical pages.")
                pages = process_pages_and_boilerplate(raw_pages)
                bp_count = sum(1 for p in pages if p.is_boilerplate)
                logs.append(f"Boilerplate check complete: {bp_count} repeated boilerplate pages, {len(pages) - bp_count} unique pages.")

                t_tok = target_tokens or self.settings.chunk_target_tokens
                o_tok = overlap_tokens or self.settings.chunk_overlap_tokens
                sections, chunks = build_sections_and_chunks(
                    doc_id,
                    safe_name,
                    pages,
                    target_tokens=t_tok,
                    overlap_tokens=o_tok,
                    max_tokens=self.settings.chunk_max_tokens,
                )
                facts = extract_technical_facts(doc_id, safe_name, pages)
                audit = build_audit_report(doc_id, safe_name, sha256, len(file_bytes), pages)
                summary = build_document_summary(pages, facts, audit)
                logs.append(f"Built {len(sections)} sections, {len(chunks)} chunks, {len(facts)} verified technical facts.")

                # Remove old vectors for this doc if re-indexing
                self.vector_store.delete_document(doc_id)
                self.storage.replace_document_content(doc_id, pages, sections, chunks, facts)
                self.vector_store.upsert_chunks(chunks)

                # Rebuild BM25 across all persisted chunks
                all_chunks = self.storage.list_chunks()
                self.keyword_index.build_from_chunks(all_chunks)
                self.retrieval.invalidate_cache()

                indexed_at = datetime.now(timezone.utc).isoformat()
                self.storage.set_index_meta("embedding_provider", self.embedding_service.provider_name)
                self.storage.set_index_meta("embedding_model", self.embedding_service.model_name)
                self.storage.set_index_meta("last_indexed_at", indexed_at)
                self.storage.set_index_meta("chunk_target_tokens", str(t_tok))
                self.storage.set_index_meta("chunk_overlap_tokens", str(o_tok))

                final_doc = DocumentRecord(
                    document_id=doc_id,
                    document_name=safe_name,
                    sha256=sha256,
                    file_size_bytes=len(file_bytes),
                    total_pages=audit.total_pages,
                    extracted_pages=audit.extracted_pages,
                    chunk_count=len(chunks),
                    unique_section_count=len(audit.unique_sections),
                    boilerplate_page_count=len(audit.boilerplate_pages),
                    fact_count=len(facts),
                    status="indexed",
                    ingestion_errors=audit.extraction_warnings,
                    embedding_provider=self.embedding_service.provider_name,
                    embedding_model=self.embedding_service.model_name,
                    indexed_at=indexed_at,
                    created_at=initial_doc.created_at,
                    audit_report=audit,
                    summary=summary,
                )
                self.storage.upsert_document(final_doc)
                logs.append(f"Indexed cleanly into ChromaDB + BM25 ({self.embedding_service.provider_name}/{self.embedding_service.model_name}).")
                return final_doc, False
            except Exception as exc:
                logs.append(f"ERROR: {exc}")
                initial_doc.status = "error"
                initial_doc.ingestion_errors = [str(exc)]
                self.storage.upsert_document(initial_doc)
                raise

    def reindex_document(
        self,
        document_id: str,
        target_tokens: Optional[int] = None,
        overlap_tokens: Optional[int] = None,
    ) -> DocumentRecord:
        doc = self.storage.get_document(document_id)
        if not doc:
            raise FileNotFoundError(f"Document '{document_id}' not found.")
        pdf_path = self.get_document_pdf_path(document_id)
        if not pdf_path or not pdf_path.exists():
            raise FileNotFoundError(f"Stored PDF file missing for '{document_id}'.")
        updated, _ = self.ingest_pdf_bytes(
            pdf_path.read_bytes(),
            doc.document_name,
            force_reindex=True,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
        return updated

    def reindex_all(self) -> list[DocumentRecord]:
        """Full vector store reset + re-index across all uploaded documents (for embedding switches)."""
        docs = self.storage.list_documents()
        self.vector_store.reset_collection()
        reindexed: list[DocumentRecord] = []
        for d in docs:
            reindexed.append(self.reindex_document(d.document_id))
        return reindexed

    def delete_document(self, document_id: str) -> bool:
        doc = self.storage.get_document(document_id)
        if not doc:
            return False
        with self._ingest_lock:
            self.vector_store.delete_document(document_id)
            self.storage.delete_document(document_id)
            self.keyword_index.build_from_chunks(self.storage.list_chunks())
            self.retrieval.invalidate_cache()
            pdf_path = self.get_document_pdf_path(document_id)
            if pdf_path and pdf_path.exists():
                pdf_path.unlink(missing_ok=True)
        return True

    def get_document_pdf_path(self, document_id: str) -> Optional[Path]:
        doc = self.storage.get_document(document_id)
        if not doc:
            return None
        candidate = self.settings.uploads_dir / f"{document_id}_{doc.document_name}"
        if candidate.exists():
            return candidate
        # Fallback match inside uploads_dir safely
        for p in self.settings.uploads_dir.glob(f"{document_id}_*.pdf"):
            if p.resolve().parent == self.settings.uploads_dir.resolve():
                return p
        return None

    def get_document_logs(self, document_id: str) -> list[str]:
        return self._indexing_logs.get(document_id, [])

    def get_suggested_questions(self, document_id: Optional[str] = None) -> list[dict]:
        """Generate suggested questions directly grounded in verified unique sections & facts."""
        docs = self.storage.list_documents()
        target_id = document_id or (docs[0].document_id if docs else None)
        if not target_id:
            return []
        facts = self.storage.list_facts(target_id)
        suggestions: list[dict] = []

        if any(f.error_code == "ERR_IMU_MAG_07" for f in facts):
            suggestions.append(
                {
                    "question": "What does ERR_IMU_MAG_07 indicate and what is the recovery procedure?",
                    "page": 12,
                    "section": "3.2",
                }
            )
        if any(f.fact_type == "battery_voltage_threshold" for f in facts):
            suggestions.append(
                {
                    "question": "What are the three 6S LiPo battery voltage cutoff stages and thresholds?",
                    "page": 29,
                    "section": "6.4",
                }
            )
            suggestions.append(
                {
                    "question": "At what cell voltage is forced emergency RTH triggered?",
                    "page": 29,
                    "section": "6.4",
                }
            )
        if any(f.fact_type == "wind_speed_limit" for f in facts):
            suggestions.append(
                {
                    "question": "What is the certified maximum sustained wind speed in knots, km/h, and m/s?",
                    "page": 44,
                    "section": "9.3",
                }
            )
        # Generic fallback from unique sections for any arbitrary uploaded PDF
        if not suggestions:
            doc = self.storage.get_document(target_id)
            if doc and doc.audit_report:
                for sec in doc.audit_report.unique_sections[:4]:
                    title = sec.get("section_title") or sec.get("module_title") or f"Page {sec['page']}"
                    suggestions.append(
                        {
                            "question": f"What specifications or procedures are documented in {title}?",
                            "page": sec["page"],
                            "section": sec.get("section"),
                        }
                    )
        return suggestions

    # ---------- Chat & Conversations ----------

    def chat(self, req: ChatRequest) -> dict:
        conv_id = req.conversation_id
        if not conv_id:
            conv_id = f"conv_{uuid.uuid4().hex[:10]}"
            title = req.question.strip()[:56] + ("..." if len(req.question.strip()) > 56 else "")
            self.storage.create_conversation(conv_id, title=title, document_id=req.document_id)
        elif not self.storage.get_conversation(conv_id):
            title = req.question.strip()[:56]
            self.storage.create_conversation(conv_id, title=title, document_id=req.document_id)

        now_u = datetime.now(timezone.utc).isoformat()
        user_msg = ChatMessageRecord(
            message_id=f"msg_{uuid.uuid4().hex[:10]}",
            conversation_id=conv_id,
            role="user",
            content=req.question,
            created_at=now_u,
        )
        self.storage.add_message(user_msg)

        # Auto-title if conversation still has default title
        conv = self.storage.get_conversation(conv_id)
        if conv and conv.title in ("New Session", "New Conversation") and len(conv.messages) == 1:
            short = req.question.strip()[:56] + ("..." if len(req.question.strip()) > 56 else "")
            self.storage.rename_conversation(conv_id, short)

        answer, passages, trace = self.pipeline.answer_question(
            question=req.question,
            conversation_id=conv_id,
            document_id=req.document_id,
        )

        now_a = datetime.now(timezone.utc).isoformat()
        assistant_msg = ChatMessageRecord(
            message_id=f"msg_{uuid.uuid4().hex[:10]}",
            conversation_id=conv_id,
            role="assistant",
            content=answer.answer,
            answerable=answer.answerable,
            confidence=answer.confidence,
            citations=answer.citations,
            retrieved_passages=passages,
            used_facts=answer.used_facts,
            limitations=answer.limitations,
            debug_trace=trace if req.include_debug else None,
            provider_used=answer.provider_used,
            model_used=answer.model_used,
            created_at=now_a,
        )
        self.storage.add_message(assistant_msg)

        return {
            "conversation_id": conv_id,
            "message": assistant_msg.model_dump(),
            "debug_trace": trace.model_dump() if req.include_debug else None,
        }

    # ---------- Search & Compare ----------

    def search(self, req: SearchRequest) -> dict:
        passages, facts, trace = self.retrieval.retrieve(
            question=req.query,
            document_id=req.document_id,
            page_number=req.page_number,
            section=req.section,
            top_k=req.top_k,
            include_boilerplate=req.include_boilerplate,
        )
        return {
            "query": req.query,
            "passages": [p.model_dump() for p in passages],
            "facts": [f.model_dump() for f in facts],
            "latency_ms": trace.retrieval_latency_ms,
        }

    def compare(self, req: CompareRequest) -> dict:
        """Compare 2-5 documented topics or specifications with independent verified citations per item."""
        comparisons = []
        for item in req.items:
            ans, passages, trace = self.pipeline.answer_question(
                question=f"What does the manual state about {item}?",
                document_id=req.document_id,
                top_k=3,
            )
            comparisons.append(
                {
                    "item": item,
                    "answer": ans.answer,
                    "answerable": ans.answerable,
                    "confidence": ans.confidence,
                    "citations": [c.model_dump() for c in ans.citations],
                    "facts": [f.model_dump() for f in ans.used_facts],
                    "latency_ms": trace.retrieval_latency_ms + trace.generation_latency_ms,
                }
            )
        return {"comparisons": comparisons}

    # ---------- Settings & Health ----------

    def get_health_and_stats(self) -> dict:
        docs = self.storage.list_documents()
        llm_status = self.llm_service.check_providers()
        emb_status = self.embedding_service.check_availability()
        index_meta = self.storage.get_index_meta()

        total_pages = sum(d.total_pages for d in docs)
        extracted_pages = sum(d.extracted_pages for d in docs)
        total_chunks = sum(d.chunk_count for d in docs)
        unique_sections = sum(d.unique_section_count for d in docs)
        boilerplate_pages = sum(d.boilerplate_page_count for d in docs)
        total_facts = sum(d.fact_count for d in docs)
        ingestion_errors = sum(len(d.ingestion_errors) for d in docs)

        return {
            "status": "ok",
            "dashboard": {
                "uploaded_documents": len(docs),
                "total_pages_processed": total_pages,
                "extracted_pages": extracted_pages,
                "indexed_chunks": total_chunks,
                "chroma_vectors": self.vector_store.count(),
                "bm25_chunks": len(self.keyword_index.chunk_ids),
                "unique_content_sections": unique_sections,
                "duplicate_boilerplate_pages": boilerplate_pages,
                "technical_facts_indexed": total_facts,
                "ingestion_warnings_count": ingestion_errors,
                "last_indexing_time": index_meta.get("last_indexed_at"),
            },
            "active_config": {
                "llm_provider": self.settings.llm_provider,
                "ollama_model": self.settings.ollama_model,
                "gemini_model": self.settings.gemini_model,
                "embedding_provider": self.embedding_service.provider_name,
                "embedding_model": self.embedding_service.model_name,
                "reranker_provider": self.settings.reranker_provider,
                "reranker_active_backend": self.reranker.active_backend,
                "chunk_target_tokens": self.settings.chunk_target_tokens,
                "chunk_overlap_tokens": self.settings.chunk_overlap_tokens,
                "final_top_k": self.settings.final_top_k,
            },
            "providers": {
                "llm": llm_status,
                "embedding": emb_status,
            },
        }

    def update_settings(self, req: SettingsUpdateRequest) -> dict:
        old_emb = self.settings.embedding_provider
        if req.llm_provider is not None:
            self.settings.llm_provider = req.llm_provider
        if req.ollama_model is not None:
            self.settings.ollama_model = req.ollama_model
        if req.gemini_model is not None:
            self.settings.gemini_model = req.gemini_model
        if req.embedding_provider is not None:
            self.settings.embedding_provider = req.embedding_provider
        if req.reranker_provider is not None:
            self.settings.reranker_provider = req.reranker_provider
        if req.chunk_target_tokens is not None:
            self.settings.chunk_target_tokens = req.chunk_target_tokens
        if req.chunk_overlap_tokens is not None:
            self.settings.chunk_overlap_tokens = req.chunk_overlap_tokens
        if req.final_top_k is not None:
            self.settings.final_top_k = req.final_top_k

        self.retrieval.invalidate_cache()
        reindexed = False
        if req.embedding_provider is not None and req.embedding_provider != old_emb:
            # Verify availability first before resetting collection
            status = self.embedding_service.check_availability()
            if not status.get("available"):
                # Revert cleanly and raise explicit actionable error
                self.settings.embedding_provider = old_emb
                raise ProviderUnavailableError(
                    req.embedding_provider,
                    status.get("detail", "Embedding provider unavailable."),
                    status.get("setup_steps", []),
                )
            self.reindex_all()
            reindexed = True

        return {"updated": True, "reindexed": reindexed, "health": self.get_health_and_stats()}

