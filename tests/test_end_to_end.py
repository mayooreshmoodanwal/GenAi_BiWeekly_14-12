"""Unit and integration tests for indexing, persistence across restarts, hybrid retrieval, mocked LLM verification, and FastAPI endpoints."""

from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings
from app.models import ChatRequest, CompareRequest, EvalRunRequest, SearchRequest
from app.service import AppService

MANUAL_PDF = Path(__file__).resolve().parent.parent / "aerovantage_x9_drone_manual_50p.pdf"


def _make_temp_settings(tmp_path: Path, llm_provider: str = "extractive") -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        llm_provider=llm_provider,
        embedding_provider="local_onnx",
        reranker_provider="auto",
    )


def test_persistence_across_restart_and_deletion(tmp_path: Path):
    cfg = _make_temp_settings(tmp_path)
    svc1 = AppService(cfg)
    doc, dup1 = svc1.ingest_pdf_bytes(MANUAL_PDF.read_bytes(), MANUAL_PDF.name)
    assert not dup1
    assert doc.total_pages == 50
    assert svc1.vector_store.count() == doc.chunk_count

    # Duplicate upload detection
    doc_dup, dup2 = svc1.ingest_pdf_bytes(MANUAL_PDF.read_bytes(), MANUAL_PDF.name)
    assert dup2
    assert doc_dup.document_id == doc.document_id
    svc1.close()

    # Re-open fresh AppService simulating server restart without re-ingesting
    svc2 = AppService(cfg)
    docs_after = svc2.storage.list_documents()
    assert len(docs_after) == 1
    assert docs_after[0].document_id == doc.document_id
    assert svc2.vector_store.count() == doc.chunk_count
    assert len(svc2.keyword_index.chunk_ids) == doc.chunk_count

    # Hybrid retrieval works from persisted indexes
    passages, facts, _ = svc2.retrieval.retrieve("What does ERR_IMU_MAG_07 indicate?", document_id=doc.document_id)
    assert passages[0].page_number == 12
    assert passages[0].section == "3.2"
    assert any(f.error_code == "ERR_IMU_MAG_07" for f in facts)

    # Delete removes from SQLite, ChromaDB, and BM25
    assert svc2.delete_document(doc.document_id)
    assert svc2.storage.list_documents() == []
    assert svc2.vector_store.count() == 0
    assert svc2.keyword_index.chunk_ids == []
    svc2.close()


def test_mocked_llm_citation_and_number_verification(tmp_path: Path):
    cfg = _make_temp_settings(tmp_path, llm_provider="gemini")
    cfg.gemini_api_key = "test-mock-key"
    svc = AppService(cfg)
    doc, _ = svc.ingest_pdf_bytes(MANUAL_PDF.read_bytes(), MANUAL_PDF.name)

    # Case 1: Mocked LLM returns hallucinated page (Page 99) and hallucinated number (99.9 V)
    hallucinated_json = '{"answer": "Forced RTH triggers at 99.9 Volts per cell (Page 99).", "answerable": true, "citations": [{"document": "aerovantage_x9_drone_manual_50p.pdf", "page": 99, "section": "6.4", "excerpt": "fake"}], "confidence": "high", "limitations": []}'
    with patch.object(svc.llm_service, "generate_text", return_value=(hallucinated_json, "gemini", "gemini-2.5-flash")):
        res = svc.chat(ChatRequest(question="At what voltage is forced emergency RTH triggered?", document_id=doc.document_id))
        msg = res["message"]
        # Pipeline catches unverified 99.9 Volts and drops fake Page 99, returning grounded Page 29 / 3.45 V
        assert "3.45" in msg["content"]
        assert all(c["page"] == 29 for c in msg["citations"])
        assert any("unverified" in lim.lower() or "99" in lim for lim in msg["limitations"])

    # Case 2: Mocked LLM returns accurate grounded JSON
    grounded_json = '{"answer": "Forced emergency RTH triggers at 3.45 Volts per cell (Page 29, Section 6.4).", "answerable": true, "citations": [{"document": "aerovantage_x9_drone_manual_50p.pdf", "page": 29, "section": "6.4", "excerpt": "Stage 2 Forced Emergency Return-to-Home (RTH): Triggered automatically when any cell drops to a minimum threshold of 3.45 Volts per cell."}], "confidence": "high", "limitations": []}'
    with patch.object(svc.llm_service, "generate_text", return_value=(grounded_json, "gemini", "gemini-2.5-flash")):
        res = svc.chat(ChatRequest(question="At what voltage is forced emergency RTH triggered?", document_id=doc.document_id))
        msg = res["message"]
        assert msg["answerable"] is True
        assert msg["confidence"] == "high"
        assert msg["citations"][0]["page"] == 29
        assert "3.45" in msg["content"]

    svc.close()


def test_mandatory_benchmarks_followups_and_api_routes(tmp_path: Path):
    cfg = _make_temp_settings(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Upload manual via API
        with open(MANUAL_PDF, "rb") as fh:
            up = client.post(
                "/api/documents/upload",
                files={"file": (MANUAL_PDF.name, fh, "application/pdf")},
            )
        assert up.status_code == 200
        doc_id = up.json()["document"]["document_id"]

        # Health endpoint shows real stats
        health = client.get("/api/health").json()
        assert health["dashboard"]["total_pages_processed"] == 50
        assert health["dashboard"]["unique_content_sections"] == 3

        # Page endpoint preserves metadata
        pg29 = client.get(f"/api/documents/{doc_id}/pages/29").json()
        assert pg29["page"]["section"] == "6.4"
        assert "3.45" in pg29["page"]["cleaned_text"]

        # Multi-turn follow-up conversation
        r1 = client.post("/api/chat", json={"question": "What is the Stage 1 battery warning threshold?", "document_id": doc_id}).json()
        conv_id = r1["conversation_id"]
        assert "3.60" in r1["message"]["content"]
        assert r1["message"]["citations"][0]["page"] == 29

        r2 = client.post("/api/chat", json={"question": "What about Stage 3?", "conversation_id": conv_id, "document_id": doc_id}).json()
        assert "3.30" in r2["message"]["content"]
        assert r2["message"]["citations"][0]["page"] == 29

        # Unanswerable query properly declined
        r_oos = client.post("/api/chat", json={"question": "What is the maximum payload weight of the AeroVantage X9?", "document_id": doc_id}).json()
        assert r_oos["message"]["answerable"] is False
        assert r_oos["message"]["citations"] == []

        # Search, Compare, Debug endpoints
        sr = client.post("/api/search", json={"query": "38 knots", "document_id": doc_id}).json()
        assert sr["passages"][0]["page_number"] == 44

        cmp_res = client.post("/api/compare", json={"items": ["Stage 1 warning", "Stage 2 RTH"], "document_id": doc_id}).json()
        assert len(cmp_res["comparisons"]) == 2

        dbg = client.post("/api/retrieval/debug", json={"question": "ERR_IMU_MAG_07", "document_id": doc_id}).json()
        assert dbg["debug_trace"]["intent"] == "error_code_or_diagnostic"

        # Evaluation endpoint runs full 28-case benchmark
        ev = client.post("/api/evaluation/run", json={"document_id": doc_id, "label": "ci_test"}).json()
        metrics = ev["summary"]["metrics"]
        assert metrics["recall_at_5"] == 1.0
        assert metrics["mrr"] == 1.0
        assert metrics["key_fact_accuracy"] == 1.0
        assert metrics["citation_accuracy"] == 1.0
        assert metrics["unanswerable_accuracy"] == 1.0
        assert metrics["overall_pass_rate"] == 1.0


def test_mandatory_5_assessment_dataset(tmp_path: Path):
    from app.evaluation.dataset import MANDATORY_ASSESSMENT_CASES

    cfg = _make_temp_settings(tmp_path)
    svc = AppService(cfg)
    doc, _ = svc.ingest_pdf_bytes(MANUAL_PDF.read_bytes(), MANUAL_PDF.name)
    summary = svc.evaluator.run(
        EvalRunRequest(document_id=doc.document_id, label="mandatory_5"),
        cases=MANDATORY_ASSESSMENT_CASES,
    )
    assert summary.total_cases == 5
    assert summary.metrics["overall_pass_rate"] == 1.0
    assert summary.metrics["citation_accuracy"] == 1.0
    assert summary.metrics["unanswerable_accuracy"] == 1.0

    # Ensure Q1 cites ONLY Page 12 / Section 3.2 (not spurious Page 29)
    q1 = svc.chat(ChatRequest(question=MANDATORY_ASSESSMENT_CASES[0].question, document_id=doc.document_id))["message"]
    assert [(c["page"], c["section"]) for c in q1["citations"]] == [(12, "3.2")]
    assert "ERR_IMU_MAG_07" in q1["content"]
    svc.close()

