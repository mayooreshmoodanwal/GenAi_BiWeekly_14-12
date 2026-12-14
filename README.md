# AeroVantage X9 Technical Document Intelligence

Production-quality, document-grounded Retrieval-Augmented Generation (RAG) assistant built on top of the concepts and patterns from [provks/GenAI](https://github.com/provks/GenAI) and calibrated for the 50-page **AeroVantage X9 Industrial Hexacopter Technical Maintenance Manual** (`aerovantage_x9_drone_manual_50p.pdf`).

---

## Architecture & RAG Pipeline

```text
PDF Upload
    |
    v
PDF Validation (size, %PDF header, safe filename, SHA-256 deduplication)
    |
    v
Page-wise Extraction (pypdf + pdftotext fallback, physical page tracking)
    |
    v
Cleaning & Section Detection (header/footer strip, Chapter/Module/Section/Ref separation, boilerplate fingerprinting)
    |
    v
Structure-aware Chunking (page-isolated, parent-child sections, tiktoken bounds)
    |
    v
Metadata Enrichment & Auxiliary Technical Fact Extraction (error codes, thresholds, units)
    |
    +----------------------+----------------------+
    |                                             |
    v                                             v
Dense Embeddings                           Keyword & Fact Indexes
(local ONNX MiniLM / Ollama / Gemini)      (BM25Okapi + Exact IDs + SQLite Facts)
    |                                             |
    v                                             v
Persistent ChromaDB                        Persisted BM25 JSON + SQLite
    |                                             |
    +----------------------+----------------------+
                           |
                           v
                Query Understanding & Safe Expansion
                           |
                           v
             Parallel Hybrid Retrieval + RRF Fusion (k=60)
                           |
                           v
           Cross-Encoder Reranking (Xenova/ms-marco-MiniLM-L-6-v2 ONNX)
                           |
                           v
            Evidence Sufficiency & Refusal Gate
                           |
                           v
         Grounded Generation (Ollama / Gemini / Extractive)
                           |
                           v
      Citation Verification & Numerical Cross-Check
                           |
                           v
       Final Answer + Clickable Page Citations + Built-in PDF Viewer
```

---

## Key Features

- **Document Audit & Boilerplate Isolation**: Automatically audits all 50 pages, separates page/module titles from actual technical section titles (critical on Pages 29 and 44), and down-weights the 47 generic governance boilerplate pages so unique technical sections (`Section 3.2` p.12, `Section 6.4` p.29, `Section 9.3` p.44) dominate retrieval.
- **Auxiliary Technical Fact Index**: Extracts verifiable error codes (`ERR_IMU_MAG_07`), LED indicators (`Solid Green`, `3 Rapid Red + 2 Solid Amber`), LiPo cell thresholds (`3.60 V`, `3.45 V`, `3.30 V`), battery specs (`22,000 mAh 6S`), and wind limits (`38 knots`, `70 km/h`, `19.5 m/s`) traced to exact source lines.
- **6-Stage Hybrid Retrieval**: Combines query intent & conversational reference resolution, safe code-preserving multi-query expansion, parallel dense cosine search + `BM25Okapi` + exact identifier matching + fact lookup, `RRF` fusion, ONNX Cross-Encoder re-ranking, and evidence-sufficiency validation.
- **Grounded Generation & Citation Verification**: Every factual claim and quantitative value is verified against retrieved passages; unverified LLM numbers trigger safe fallback, and out-of-scope / undocumented specs are explicitly declined.
- **Conversational Memory**: Multi-session persistent chat history (create, rename, clear, delete, export Markdown/JSON) that resolves follow-ups while always re-retrieving from the indexed PDF.
- **Built-in PDF Viewer & Warm Editorial UI**: Offline PDF.js canvas viewer with page jump, zoom, in-PDF search, and passage highlighting alongside Source Inspector, Section Explorer, Search & Compare, Evaluation Centre, and Settings.

---

## Technology Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn, Pydantic v2, SQLite (WAL persistence)
- **PDF Processing**: `pypdf`, `tiktoken`, `pdftotext` fallback
- **Vector & Keyword Indexing**: Persistent `ChromaDB` (`hnsw:space: cosine`), `rank_bm25` (`BM25Okapi`)
- **Embeddings & Reranking**: Local ONNX `all-MiniLM-L6-v2` (default offline) + `Xenova/ms-marco-MiniLM-L-6-v2` ONNX Cross-Encoder; configurable `Ollama` (`nomic-embed-text`) & `Google Gemini`
- **LLM Integrations**: Configurable `auto` / `ollama` (`qwen2.5-coder:7b`, etc.) / `gemini` (`gemini-2.5-flash`) / deterministic `extractive` mode
- **Frontend**: Vanilla HTML5 / CSS3 / ES Modules + local `pdfjs-dist` (`pdf.mjs`), warm cream/coffee/olive/peach palette

---

## Installation & Environment Setup

1. **Create and activate the virtual environment**:
   ```bash
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   uv pip install --python .venv/bin/python -r requirements.txt
   ```
   *(Or with standard `pip`: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.)*

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Key variables in `.env`:
   - `LLM_PROVIDER`: `auto` (default), `ollama`, `gemini`, or `extractive`
   - `OLLAMA_BASE_URL` / `OLLAMA_MODEL`: e.g. `http://127.0.0.1:11434` and `qwen2.5-coder:7b`
   - `GEMINI_API_KEY` / `GEMINI_MODEL`: optional Google Gemini key & `gemini-2.5-flash`
   - `EMBEDDING_PROVIDER`: `local_onnx` (default offline), `ollama` (`nomic-embed-text`), or `gemini`
   - `RERANKER_PROVIDER`: `auto`, `onnx_cross_encoder`, `heuristic`, `llm`, or `none`
   - `DATA_DIR`: persistent storage path (`./data`)

---

## Running the Application

```bash
.venv/bin/uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.
On first launch, if the index is empty and `aerovantage_x9_drone_manual_50p.pdf` is present in the project root, it is automatically audited, chunked, and indexed into `./data/chroma_db`, `./data/app.db`, and `./data/bm25_index.json`. Subsequent restarts reload the persisted index immediately.

---

## How Workflows Operate

- **Uploading Documents**: Go to **Document Library**, drag-and-drop or browse a `.pdf` file, inspect its file metadata, and click **Process & Index PDF**. Duplicate files (matching SHA-256) reuse the existing index unless **Force re-index** is checked.
- **Indexing**: Extracts each page independently, strips running headers/footers, detects repeated boilerplate clusters, builds parent-child chunks (`450–650` token ceiling), extracts numerical/error-code facts, embeds chunks into ChromaDB, and builds the persisted BM25 index.
- **Retrieval**: Runs query understanding/follow-up resolution, safe query expansion, parallel dense + BM25 + exact-ID + fact lookup, RRF (`k=60`), boilerplate down-weighting, and Cross-Encoder re-ranking.
- **Evaluation**: Open **Evaluation Centre** (or `POST /api/evaluation/run`) to run the 28-case benchmark measuring `Recall@K`, `Precision@K`, `MRR`, `Context Precision`, `Context Recall`, `Key-Fact Accuracy`, `Faithfulness`, `Citation Accuracy`, `Answer Relevance`, `Answer Correctness`, `Unanswerable Accuracy`, and `p50/p95 Latency`.

---

## Running Automated Tests

```bash
.venv/bin/pytest -v
```

---

## Troubleshooting

- **Ollama model unreachable (`503`)**: Start Ollama with `ollama serve`, pull your model (`ollama pull qwen2.5-coder:7b` or `ollama pull nomic-embed-text`), or switch `LLM_PROVIDER` to `gemini` or `extractive` in **Settings**.
- **Gemini `GEMINI_API_KEY` missing (`503`)**: Add a valid key to `.env` and restart, or select `ollama` / `extractive` in **Settings**.
- **Switching Embedding Providers**: Changing `embedding_provider` via `/api/settings` automatically resets and re-indexes all documents in ChromaDB so vector spaces remain consistent.

