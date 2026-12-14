# Architecture Reference — AeroVantage X9 RAG System

## Pipeline Data Flow

```text
aerovantage_x9_drone_manual_50p.pdf (or uploaded PDF)
  │
  ├─► app/ingestion/loader.py     → validate_and_hash_pdf() + extract_pages() [1..50]
  ├─► app/ingestion/cleaner.py    → clean_page_text() + separate module/section headers + boilerplate cluster IDs
  ├─► app/ingestion/chunker.py    → build_sections_and_chunks() [page-isolated, parent-child, tiktoken]
  ├─► app/ingestion/facts.py      → extract_technical_facts() [ERR codes, LED states, V/knots/mAh/distances]
  ├─► app/ingestion/audit.py      → build_audit_report() + build_document_summary()
  │
  ├─► app/indexing/storage.py     → SQLite WAL (documents, pages, sections, chunks, facts, conversations, feedback, eval_runs)
  ├─► app/indexing/vector_store.py→ Persistent ChromaDB (hnsw:space=cosine)
  └─► app/indexing/keyword_store.py → Disk-persisted BM25Okapi + Exact Identifier Index
```

## Query & Verification Flow

```text
POST /api/chat (or /api/search, /api/compare, /api/retrieval/debug)
  │
  ├─► app/retrieval/query_understanding.py → intent classification, follow-up resolution, safe query expansion
  ├─► app/retrieval/engine.py              → parallel Dense + BM25 + Exact ID + Auxiliary Fact search
  │                                          → RRF fusion (k=60) + boilerplate penalty
  │                                          → ONNX Cross-Encoder reranking (Xenova/ms-marco-MiniLM-L-6-v2)
  ├─► app/generation/pipeline.py           → evidence sufficiency gate (refuses missing specs)
  ├─► app/generation/providers.py          → configurable Gemini / Ollama / Grounded Extractive
  └─► app/generation/pipeline.py           → citation verification + numerical cross-checking
```

## Evolution from `provks/GenAI`

| Dimension | `provks/GenAI` Baseline | AeroVantage X9 Production Build |
|---|---|---|
| PDF Extraction | Flattened `load.py`, hardcoded path | SHA-256 validated, page-isolated `loader.py` + `pdftotext` fallback |
| Text Cleaning | Basic notebook regexes | Boilerplate clustering + module vs. section title decoupling |
| Chunking | `split.py` (`chunk_size=50`) | Page-isolated parent-child sections (`450–650` token ceiling, `tiktoken`) |
| Persistence | `InMemoryVectorStore` | Persistent ChromaDB + SQLite WAL + persisted BM25 JSON |
| Hybrid & Rerank | Word-overlap / N-LLM calls | `BM25Okapi` + Exact ID + `RRF` + local ONNX Cross-Encoder + Fact index |
| Grounding | Simple string prompt | Structured JSON + citation page validator + numeric cross-checker |
| UI & Viewer | `day4-rag-website` notes/diagram | Editorial FastAPI + HTML/CSS/JS workspace + offline PDF.js viewer |
| Evaluation | 3-item `rag_eval.py` / `3.4` | Reproducible 28-case benchmark across 9 categories + persisted runs |

