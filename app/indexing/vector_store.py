"""Persistent ChromaDB vector store with metadata filtering and document isolation."""

import threading
from pathlib import Path
from typing import Optional

import chromadb

from app.indexing.embeddings import EmbeddingService
from app.models import ChunkRecord

COLLECTION_NAME = "aerovantage_chunks"


class PersistentVectorStore:
    """Manages persistent ChromaDB vectors, metadata filtering, deletion, and full re-indexing."""

    def __init__(self, chroma_dir: Path, embedding_service: EmbeddingService):
        self.chroma_dir = chroma_dir
        self.embedding_service = embedding_service
        self._lock = threading.Lock()
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        with self._lock:
            return self._collection.count()

    def upsert_chunks(self, chunks: list[ChunkRecord], batch_size: int = 32) -> int:
        if not chunks:
            return 0
        texts = [c.normalized_text for c in chunks]
        vectors = self.embedding_service.embed_documents(texts, batch_size=batch_size)

        with self._lock:
            for i in range(0, len(chunks), batch_size):
                batch_chunks = chunks[i : i + batch_size]
                batch_vecs = vectors[i : i + batch_size]
                self._collection.upsert(
                    ids=[c.chunk_id for c in batch_chunks],
                    embeddings=batch_vecs,
                    documents=[c.text for c in batch_chunks],
                    metadatas=[_chunk_to_chroma_meta(c) for c in batch_chunks],
                )
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            existing = self._collection.get(where={"document_id": document_id}, include=[])
            ids = existing.get("ids", [])
            if ids:
                self._collection.delete(ids=ids)

    def reset_collection(self) -> None:
        with self._lock:
            try:
                self._client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            self._collection = self._get_or_create_collection()

    def query(
        self,
        query_text: str,
        top_k: int = 20,
        document_id: Optional[str] = None,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
        include_boilerplate: bool = True,
    ) -> list[tuple[str, float]]:
        """Return [(chunk_id, cosine_similarity), ...] sorted best-first."""
        q_vec = self.embedding_service.embed_query(query_text)
        where = _build_where_filter(document_id, page_number, section, include_boilerplate)

        with self._lock:
            total = self._collection.count()
            if total == 0:
                return []
            res = self._collection.query(
                query_embeddings=[q_vec],
                n_results=min(top_k, total),
                where=where,
                include=["distances"],
            )

        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        return [(cid, max(0.0, 1.0 - float(dist))) for cid, dist in zip(ids, dists)]


def _chunk_to_chroma_meta(c: ChunkRecord) -> dict:
    # Chroma metadata values must be str, int, float, or bool (not None)
    meta = {
        "document_id": c.document_id,
        "document_name": c.document_name,
        "page_number": int(c.page_number),
        "is_boilerplate": bool(c.is_boilerplate),
        "chunk_type": c.chunk_type,
        "content_hash": c.content_hash,
    }
    if c.chapter is not None:
        meta["chapter"] = int(c.chapter)
    if c.module is not None:
        meta["module"] = int(c.module)
    if c.section:
        meta["section"] = str(c.section)
    if c.section_title:
        meta["section_title"] = str(c.section_title)[:200]
    if c.module_title:
        meta["module_title"] = str(c.module_title)[:200]
    return meta


def _build_where_filter(
    document_id: Optional[str],
    page_number: Optional[int],
    section: Optional[str],
    include_boilerplate: bool,
) -> Optional[dict]:
    clauses: list[dict] = []
    if document_id:
        clauses.append({"document_id": document_id})
    if page_number is not None:
        clauses.append({"page_number": int(page_number)})
    if section:
        clauses.append({"section": str(section)})
    if not include_boilerplate:
        clauses.append({"is_boilerplate": False})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}

