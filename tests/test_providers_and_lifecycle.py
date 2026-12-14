"""Tests for provider error handling, re-indexing, conversation management, export, and feedback."""

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from app.api.main import create_app
from app.config import Settings
from app.indexing.embeddings import ProviderUnavailableError
from app.service import AppService

MANUAL_PDF = Path(__file__).resolve().parent.parent / "aerovantage_x9_drone_manual_50p.pdf"


def test_unavailable_providers_surface_clear_errors(tmp_path: Path):
    cfg = Settings(
        data_dir=tmp_path / "data",
        llm_provider="gemini",
        gemini_api_key="",
        embedding_provider="local_onnx",
    )
    svc = AppService(cfg)
    with pytest.raises(ProviderUnavailableError) as exc_info:
        svc.llm_service.resolve_provider()
    assert exc_info.value.provider == "gemini"
    assert exc_info.value.setup_steps

    # Explicit ollama without running server fails explicitly (never silent fallback)
    cfg.llm_provider = "ollama"
    cfg.ollama_base_url = "http://127.0.0.1:19999"
    with pytest.raises(ProviderUnavailableError) as exc_ol:
        svc.llm_service.resolve_provider()
    assert exc_ol.value.provider == "ollama"
    assert exc_ol.value.setup_steps
    svc.close()


def test_conversations_export_feedback_and_reindex(tmp_path: Path):
    cfg = Settings(
        data_dir=tmp_path / "data",
        llm_provider="extractive",
        embedding_provider="local_onnx",
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        with open(MANUAL_PDF, "rb") as fh:
            doc_id = client.post(
                "/api/documents/upload",
                files={"file": (MANUAL_PDF.name, fh, "application/pdf")},
            ).json()["document"]["document_id"]

        chat_res = client.post(
            "/api/chat",
            json={"question": "What is the wind speed limit?", "document_id": doc_id, "include_debug": True},
        ).json()
        conv_id = chat_res["conversation_id"]
        msg_id = chat_res["message"]["message_id"]
        assert chat_res["debug_trace"] is not None

        # Rename conversation
        ren = client.patch(f"/api/conversations/{conv_id}", json={"title": "Wind Limit Check"})
        assert ren.status_code == 200

        # Export Markdown
        md = client.get(f"/api/conversations/{conv_id}/export?format=markdown")
        assert md.status_code == 200
        assert "Wind Limit Check" in md.text
        assert "Page 44" in md.text

        # Submit feedback
        fb = client.post(
            "/api/feedback",
            json={"message_id": msg_id, "conversation_id": conv_id, "label": "helpful", "notes": "Exact knots/kmh/ms"},
        )
        assert fb.status_code == 200

        # Re-index with different chunk parameters
        ri = client.post(f"/api/documents/{doc_id}/index?target_tokens=400&overlap_tokens=60")
        assert ri.status_code == 200
        assert ri.json()["document"]["status"] == "indexed"

        # Clear and delete conversation
        assert client.post(f"/api/conversations/{conv_id}/clear").status_code == 200
        assert client.get(f"/api/conversations/{conv_id}").json()["conversation"]["messages"] == []
        assert client.delete(f"/api/conversations/{conv_id}").status_code == 200

        # SSE streaming chat endpoint + static frontend & PDF file endpoints
        sse = client.post(
            "/api/chat",
            json={"question": "What does ERR_IMU_MAG_07 indicate?", "document_id": doc_id, "stream": True},
        )
        assert sse.status_code == 200
        assert "event: token" in sse.text
        assert "event: done" in sse.text
        assert "ERR_IMU_MAG_07" in sse.text

        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/vendor/pdfjs/pdf.mjs").status_code == 200
        pdf_resp = client.get(f"/api/documents/{doc_id}/file")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert len(client.get(f"/api/documents/{doc_id}/facts").json()["facts"]) >= 14
        assert len(client.get(f"/api/documents/{doc_id}/chunks").json()["chunks"]) >= 50
