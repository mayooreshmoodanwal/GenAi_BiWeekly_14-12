# Phase 1: Repository & Document Audit Report

## 1. Reference Repository Audit (`https://github.com/provks/GenAI`)

### Existing Reusable Concepts & Components
- **`load.py` & `3.1_Document_Ingestion_and_Chunking.ipynb`**: Page-wise PDF reading with `pypdf`, page metadata preservation (`source`, `page`), and regex cleaning (removing headers/footers, fixing ligatures, de-hyphenation, joining wrapped lines while keeping headings/bullets).
- **`split.py`, `rag/ingest.py` & `3.1`**: `RecursiveCharacterTextSplitter` hierarchy (`["\n\n", "\n", ". ", " ", ""]`), `add_start_index=True`, `chunk_id` provenance, and empirical `chunk_size` sweeping (`3.4`).
- **`emeb.py`, `rag/ingest.py` & `3.2`**: Normalized vector embeddings, `Chroma` persistent store with cosine space (`metadata={"hnsw:space": "cosine"}`), metadata filtering (`where=`), and Ollama `nomic-embed-text` / Gemini integration.
- **`retrieve.py`, `retrieve_hybrid.py`, `retrieve_multiquery.py`, `retrieve_rerank.py` & `3.3`/`3.4`**:
  - Hybrid dense + sparse keyword retrieval fused via **Reciprocal Rank Fusion (`RRF`, `k=60`)**.
  - Code-preserving tokenization (`[a-z0-9]+(?:[-.][0-9a-z]+)*`) for exact error IDs and technical codes.
  - Multi-query expansion, **Cross-Encoder** two-stage re-ranking, **MMR** deduplication, and relevance-threshold refusal gating.
- **`ask.py`, `rag/ask.py`, `chain_with_memory.py`, `grounded_tutor.py`, `day4-rag-website/`**: Grounded prompt templates, exact refusal handling, structured JSON output (`answer`, `confidence`, `topic`), token logging, conversational memory (`MessagesPlaceholder`), and FastAPI + CORS `/ask` web architecture.
- **`rag_eval.py` & `3.3`/`3.4`**: Golden test set evaluation (`Hit@K`, `Recall@K`, `Precision@K`, `MRR`, `Key-fact accuracy`, `Faithfulness`, `Stale-source rate`, `Negative-rejection`, `Citation accuracy`, `Latency p95`).

### Weaknesses & Gaps Fixed in This Build
1. **Hardcoded local paths** (`/Users/abhijain/Desktop/langchain/...`) in Unit 3 scripts -> replaced with configurable paths and upload lifecycle.
2. **Toy chunk size** (`chunk_size=50, chunk_overlap=5` in `split.py`) and non-page-aware flattening (`load.py` joins all pages into one string, destroying page provenance) -> replaced with page-first, section-aware, token-bounded parent-child chunking.
3. **Ephemeral `InMemoryVectorStore`** in root `emeb.py`/`ask.py` -> replaced with persistent **ChromaDB** (`PersistentClient`) + persistent **SQLite + BM25** indexes.
4. **Naive hybrid & costly reranking** (`retrieve_hybrid.py` lacks BM25/RRF; `retrieve_rerank.py` calls the LLM once per chunk) -> replaced with true `BM25Okapi` + exact identifier index + `RRF` + configurable Cross-Encoder reranking.
5. **Missing web backend & UI code** (`day4-rag-website` only had notes/diagrams; no `server.py` or `index.html`) -> built full FastAPI backend + editorial frontend + built-in PDF viewer.
6. **No boilerplate mitigation or auxiliary numerical fact index** -> added boilerplate fingerprinting/down-weighting and a dedicated traceable numerical/technical fact index.

---

## 2. Document Audit: `aerovantage_x9_drone_manual_50p.pdf`

- **File metadata**: `103,806` bytes, PDF 1.4, `50` pages (`612 x 792 pts`, Letter), unencrypted, clean digital text layer (`0` pages requiring OCR).
- **Character counts**: `1,010` to `1,580` characters per page; all 50 pages extracted cleanly (`0` empty pages).
- **Macro structure**: 5 Chapters (`CHAPTER 1` through `CHAPTER 5`), 50 sequential Modules (`MODULE 1.0` through `MODULE 50.0`), cycling through 5 recurring module titles:
  1. `CARBON-FIBER AIRFRAME TORQUE SPECIFICATIONS AND ROTOR BALANCING` (Pages 1, 6, 11, 16, 21, 26, 31, 36, 41, 46)
  2. `DUAL-REDUNDANT RTK-GPS TELEMETRY LINK AND ANTENNA PLACEMENT` (Pages 2, 7, 12, 17, 22, 27, 32, 37, 42, 47)
  3. `BRUSHLESS ESC PWM CALIBRATION AND THERMAL DISSIPATION LIMITS` (Pages 3, 8, 13, 18, 23, 28, 33, 38, 43, 48)
  4. `3-AXIS GIMBAL STABILIZATION DAMPERS AND PAYLOAD MOUNTING INTERFACE` (Pages 4, 9, 14, 19, 24, 29, 34, 39, 44, 49)
  5. `PRE-FLIGHT INSPECTION CHECKLISTS AND AIRSPACE GEOFENCING COMPLIANCE` (Pages 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)

### Boilerplate vs. Unique Technical Content Finding
- **47 boilerplate pages** (Pages 1–11, 13–28, 30–43, 45–50): Contain three standardized governance/archival templates (`Reference Clause N.1`, `N.2`, `N.3`) parameterized only by page number, module number, and topic title.
- **3 unique technical specification pages**:
  1. **Page 12** (`CHAPTER 2 | MODULE 12.0` -> `SECTION 3.2: FLIGHT CONTROLLER DIAGNOSTIC LED BLINK CODES`, `Ref-3-12`):
     - `Solid Green`: RTK-GPS 3D Fix locked, ready for takeoff.
     - `3 Rapid Red Flashes followed by 2 Solid Amber Flashes`: Primary IMU Magnetometer Calibration Fault & Compass Interference Lockout (`ERR_IMU_MAG_07`). Do not arm motors; relocate at least `15 meters` away from steel structures; run `6-axis` compass calibration.
  2. **Page 29** (`CHAPTER 3 | MODULE 29.0` [gimbal header mismatch] -> `SECTION 6.4: 6S LIPO BATTERY VOLTAGE CUTOFF & FORCED RETURN-TO-HOME (RTH)`, `Ref-3-29`):
     - Dual `22,000 mAh` `6S` LiPo smart batteries monitored at individual cell level.
     - Stage 1 Low Voltage Warning: `3.60 Volts per cell` (amber telemetry alert).
     - Stage 2 Forced Emergency Return-to-Home (RTH): `3.45 Volts per cell`.
     - Stage 3 Critical Auto-Land: `3.30 Volts per cell`.
  3. **Page 44** (`CHAPTER 5 | MODULE 44.0` [gimbal header mismatch] -> `SECTION 9.3: ENVIRONMENTAL OPERATING ENVELOPE & WIND SPEED LIMITS`, `Ref-3-44`):
     - Maximum sustained wind speed: `38 knots` (`70 km/h` or `19.5 m/s`). Abort operations immediately if wind gusts exceed this limit.

### Critical Design Implications
1. **Header/Section decoupling**: Pages 29 and 44 carry a gimbal module header while documenting battery cutoffs and wind limits — the chunker and metadata extractor MUST keep `module_title` (page heading) separate from `section_title` (technical section heading).
2. **Boilerplate down-weighting**: Generic repeated clauses must be detected (`is_boilerplate=True`), kept indexed with page provenance for clause/module queries, and down-weighted during semantic/hybrid ranking so they never crowd out Pages 12, 29, or 44.
3. **Exact technical preservation**: Error codes (`ERR_IMU_MAG_07`), sections (`3.2`, `6.4`, `9.3`), reference clauses (`Ref-3-12`, `Ref-3-29`, `Ref-3-44`, `1.1`–`50.3`), and numerical thresholds (`3.60 V`, `3.45 V`, `3.30 V`, `38 knots`, `70 km/h`, `19.5 m/s`, `22,000 mAh`, `6S`, `15 meters`, `6-axis`) must be preserved intact and cross-indexed.

