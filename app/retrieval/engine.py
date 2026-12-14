"""6-stage hybrid retrieval engine: Query understanding, parallel retrieval, RRF, reranking, and context assembly."""

import hashlib
import re
import threading
import time
from typing import Optional

from app.config import Settings
from app.indexing.keyword_store import KeywordIndex, tokenize_technical
from app.indexing.storage import AppStorage
from app.indexing.vector_store import PersistentVectorStore
from app.models import ChatMessageRecord, ChunkRecord, RetrievalDebugTrace, RetrievedPassage, TechnicalFact
from app.retrieval.query_understanding import understand_query
from app.retrieval.reranker import CrossEncoderReranker


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60, weights: Optional[list[float]] = None) -> dict[str, float]:
    """Compute Reciprocal Rank Fusion scores across multiple ranked chunk_id lists."""
    w_list = weights or [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    for lst, w in zip(ranked_lists, w_list):
        for rank, cid in enumerate(lst, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    return scores


class HybridRetrievalEngine:
    """Combines dense semantic search, BM25, exact identifier matching, technical facts, RRF, and reranking."""

    def __init__(
        self,
        settings: Settings,
        storage: AppStorage,
        vector_store: PersistentVectorStore,
        keyword_index: KeywordIndex,
        reranker: CrossEncoderReranker,
    ):
        self.settings = settings
        self.storage = storage
        self.vector_store = vector_store
        self.keyword_index = keyword_index
        self.reranker = reranker
        self._cache_lock = threading.Lock()
        self._query_cache: dict[str, tuple[list[RetrievedPassage], list[TechnicalFact], RetrievalDebugTrace]] = {}

    def invalidate_cache(self) -> None:
        with self._cache_lock:
            self._query_cache.clear()

    def retrieve(
        self,
        question: str,
        history: Optional[list[ChatMessageRecord]] = None,
        document_id: Optional[str] = None,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
        top_k: Optional[int] = None,
        use_hybrid: bool = True,
        use_reranker: bool = True,
        include_boilerplate: bool = True,
    ) -> tuple[list[RetrievedPassage], list[TechnicalFact], RetrievalDebugTrace]:
        t0 = time.perf_counter()
        k_final = top_k or self.settings.final_top_k

        # Only cache stateless queries (no follow-up history)
        cache_key = None
        if self.settings.enable_query_cache and not history:
            cache_key = hashlib.md5(
                f"{question}|{document_id}|{page_number}|{section}|{k_final}|{use_hybrid}|{use_reranker}|{include_boilerplate}|{self.settings.embedding_provider}|{self.settings.reranker_provider}".encode()
            ).hexdigest()
            with self._cache_lock:
                if cache_key in self._query_cache:
                    return self._query_cache[cache_key]

        # Stage 1 & 2: Query understanding & safe multi-query expansion
        qu = understand_query(question, history)
        expanded = qu["expanded_queries"]
        targets = qu["targets"]

        # Only narrow by page/section if caller passed explicit UI filters;
        # query-detected page/section targets act as strong metadata boosts (and exact filter when explicitly requested like "page 44")
        explicit_page = page_number
        explicit_section = section
        explicit_module = targets.get("module")
        target_page = page_number if page_number is not None else targets.get("page_number")
        target_section = section if section is not None else targets.get("section")

        # Stage 3: Parallel Retrieval (Dense + BM25 + Exact ID + Auxiliary Fact Index)
        dense_lists: list[list[str]] = []
        bm25_lists: list[list[str]] = []
        dense_score_map: dict[str, float] = {}
        bm25_score_map: dict[str, float] = {}
        exact_score_map: dict[str, float] = {}
        matched_terms_map: dict[str, set[str]] = {}

        for q in expanded:
            d_hits = self.vector_store.query(
                q,
                top_k=self.settings.dense_top_k,
                document_id=document_id,
                page_number=explicit_page,
                section=explicit_section,
                include_boilerplate=include_boilerplate,
            )
            dense_lists.append([cid for cid, _ in d_hits])
            for cid, sc in d_hits:
                dense_score_map[cid] = max(dense_score_map.get(cid, 0.0), sc)

            if use_hybrid:
                b_hits = self.keyword_index.search_bm25(
                    q,
                    top_k=self.settings.bm25_top_k,
                    document_id=document_id,
                    page_number=explicit_page,
                    section=explicit_section,
                    include_boilerplate=include_boilerplate,
                )
                bm25_lists.append([cid for cid, _ in b_hits])
                for cid, sc in b_hits:
                    bm25_score_map[cid] = max(bm25_score_map.get(cid, 0.0), sc)

        exact_hits = []
        if use_hybrid:
            exact_hits = self.keyword_index.search_exact_identifiers(
                qu["effective_query"],
                top_k=10,
                document_id=document_id,
                page_number=explicit_page,
                section=explicit_section,
            )
            for cid, sc, terms in exact_hits:
                exact_score_map[cid] = sc
                matched_terms_map.setdefault(cid, set()).update(terms)

        # Auxiliary Technical Fact Index lookup
        fact_matches = self._search_facts(qu["effective_query"], document_id=document_id)

        # Metadata-targeted direct lookup (e.g. "Which page is Section 9.3?" or "What is on page 44?")
        meta_boost_ids: list[str] = []
        if target_page is not None or target_section or explicit_module is not None:
            all_doc_chunks = self.storage.list_chunks(document_id=document_id)
            for c in all_doc_chunks:
                if target_page is not None and c.page_number == target_page:
                    meta_boost_ids.append(c.chunk_id)
                elif target_section and c.section and c.section.lower() == target_section.lower():
                    meta_boost_ids.append(c.chunk_id)
                elif explicit_module is not None and c.module == explicit_module:
                    meta_boost_ids.append(c.chunk_id)

        # Stage 4: RRF Fusion
        ranked_sources: list[list[str]] = []
        weights: list[float] = []
        for idx, dl in enumerate(dense_lists):
            if dl:
                ranked_sources.append(dl)
                weights.append(1.0 if idx == 0 else 0.7)
        for idx, bl in enumerate(bm25_lists):
            if bl:
                ranked_sources.append(bl)
                weights.append(1.15 if idx == 0 else 0.75)
        if exact_hits:
            ranked_sources.append([cid for cid, _, _ in exact_hits])
            weights.append(1.5)
        if meta_boost_ids:
            ranked_sources.append(meta_boost_ids)
            weights.append(1.6)

        rrf_scores = reciprocal_rank_fusion(ranked_sources, k=self.settings.rrf_k, weights=weights)
        if not rrf_scores:
            trace = RetrievalDebugTrace(
                original_query=question,
                effective_query=qu["effective_query"],
                intent=qu["intent"],
                expanded_queries=expanded,
                fact_matches=fact_matches,
                retrieval_latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
            return [], fact_matches, trace

        # Fetch chunk records for top fused candidates
        top_fused_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:20]
        chunk_map: dict[str, ChunkRecord] = self.storage.get_chunks_by_ids(top_fused_ids)

        # Down-weight boilerplate unless user explicitly targeted a specific boilerplate page/module/clause
        explicit_bp_lookup = bool(target_page is not None or explicit_module is not None or "reference clause" in question.lower())
        adjusted_rrf: list[tuple[str, float]] = []
        for cid in top_fused_ids:
            chunk = chunk_map.get(cid)
            if not chunk:
                continue
            sc = rrf_scores[cid]
            if chunk.is_boilerplate and not explicit_bp_lookup:
                sc *= self.settings.boilerplate_score_penalty
            adjusted_rrf.append((cid, sc))
        adjusted_rrf.sort(key=lambda x: x[1], reverse=True)

        # Stage 5: Reranking
        rerank_pool_ids = [cid for cid, _ in adjusted_rrf[:12]]
        rerank_chunks = [chunk_map[cid] for cid in rerank_pool_ids if cid in chunk_map]

        if use_reranker and rerank_chunks:
            probs, logits, rr_backend = self.reranker.score_pairs(
                qu["effective_query"],
                [c.text for c in rerank_chunks],
            )
        else:
            probs = [min(1.0, dense_score_map.get(c.chunk_id, 0.35)) for c in rerank_chunks]
            logits = [0.0] * len(rerank_chunks)
            rr_backend = "disabled"

        q_toks = set(tokenize_technical(qu["effective_query"]))
        passages: list[RetrievedPassage] = []
        for c, rr_prob, rr_logit in zip(rerank_chunks, probs, logits):
            d_sc = dense_score_map.get(c.chunk_id, 0.0)
            b_sc = bm25_score_map.get(c.chunk_id, 0.0)
            e_sc = exact_score_map.get(c.chunk_id, 0.0)
            fused_sc = rrf_scores.get(c.chunk_id, 0.0)

            # Combined final ranking score: Cross-Encoder dominates, boosted by exact matches/metadata,
            # penalized for generic boilerplate when not explicitly requested
            final_sc = (0.68 * rr_prob) + (0.20 * d_sc) + (0.12 * min(1.0, e_sc / 2.0))
            if target_page is not None and c.page_number == target_page:
                final_sc += 0.25
            if target_section and c.section and c.section.lower() == target_section.lower():
                final_sc += 0.25
            if c.is_boilerplate and not explicit_bp_lookup:
                final_sc *= self.settings.boilerplate_score_penalty

            c_toks = set(tokenize_technical(c.normalized_text))
            matched = sorted(matched_terms_map.get(c.chunk_id, set()) | (q_toks & c_toks))[:12]

            passages.append(
                RetrievedPassage(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    document_name=c.document_name,
                    page_number=c.page_number,
                    section=c.section,
                    section_title=c.section_title,
                    module=c.module,
                    module_title=c.module_title,
                    text=c.text,
                    dense_score=round(d_sc, 4),
                    bm25_score=round(b_sc, 4),
                    exact_match_score=round(e_sc, 4),
                    rrf_score=round(fused_sc, 5),
                    rerank_score=round(rr_logit if rr_backend == "onnx_cross_encoder" else rr_prob, 4),
                    final_score=round(final_sc, 4),
                    is_boilerplate=c.is_boilerplate,
                    matched_terms=matched,
                )
            )

        passages.sort(key=lambda p: p.final_score, reverse=True)
        final_passages = passages[:k_final]

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        trace = RetrievalDebugTrace(
            original_query=question,
            effective_query=qu["effective_query"],
            intent=qu["intent"],
            expanded_queries=expanded,
            dense_results=[
                {"chunk_id": cid, "score": round(dense_score_map.get(cid, 0.0), 4)}
                for cid in (dense_lists[0][:8] if dense_lists else [])
            ],
            bm25_results=[
                {"chunk_id": cid, "score": round(bm25_score_map.get(cid, 0.0), 4)}
                for cid in (bm25_lists[0][:8] if bm25_lists else [])
            ],
            exact_matches=[
                {"chunk_id": cid, "score": sc, "terms": terms} for cid, sc, terms in exact_hits[:8]
            ],
            fact_matches=fact_matches,
            rrf_rankings=[
                {"chunk_id": cid, "rrf_score": round(sc, 5), "is_boilerplate": chunk_map[cid].is_boilerplate}
                for cid, sc in adjusted_rrf[:10]
                if cid in chunk_map
            ],
            reranked_passages=final_passages,
            final_context_chunks=[p.chunk_id for p in final_passages],
            retrieval_latency_ms=latency_ms,
        )

        if cache_key:
            with self._cache_lock:
                if len(self._query_cache) > 256:
                    self._query_cache.clear()
                self._query_cache[cache_key] = (final_passages, fact_matches, trace)

        return final_passages, fact_matches, trace

    def _search_facts(self, query: str, document_id: Optional[str] = None, limit: int = 8) -> list[TechnicalFact]:
        """Match query terms, error codes, and numeric tokens against the auxiliary fact index."""
        facts = self.storage.list_facts(document_id=document_id)
        if not facts:
            return []
        generic_fact_stop = {
            "aerovantage", "x9", "drone", "hexacopter", "manual", "industrial",
            "maximum", "minimum", "limit", "limits", "threshold", "thresholds",
            "specified", "procedure", "procedures", "value", "values", "page",
            "section", "module", "clause", "certified", "operations", "system",
            "aircraft", "technical", "maintenance",
        }
        q_toks = set(tokenize_technical(query)) - generic_fact_stop
        q_low = query.lower()
        scored: list[tuple[float, TechnicalFact]] = []

        for f in facts:
            score = 0.0
            if f.error_code and f.error_code.lower() in q_low:
                score += 5.0
            if f.value.lower() in q_low:
                score += 4.0
            if f.section and f.section.lower() in q_low:
                score += 3.0
            fact_toks = set(tokenize_technical(f"{f.name} {f.fact_type} {f.condition or ''} {f.source_text}")) - generic_fact_stop
            overlap = len(q_toks & fact_toks)
            score += overlap * 1.2
            if score >= 2.0:
                scored.append((score, f))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[:limit]]
