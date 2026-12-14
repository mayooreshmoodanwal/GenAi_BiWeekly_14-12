"""REST and SSE streaming API routes for documents, chat, search, comparison, debug, and evaluation."""

import json
import uuid
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse

from app.indexing.embeddings import ProviderUnavailableError
from app.models import (
    ChatRequest,
    CompareRequest,
    EvalRunRequest,
    FeedbackRequest,
    SearchRequest,
    SettingsUpdateRequest,
)
from app.service import AppService

router = APIRouter(prefix="/api")


def _svc(request: Request) -> AppService:
    return request.app.state.service


def _handle_provider_error(exc: ProviderUnavailableError) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={
            "error": str(exc),
            "provider": exc.provider,
            "setup_steps": exc.setup_steps,
        },
    )


# ---------- Health & Settings ----------


@router.get("/health")
async def health(request: Request):
    return await run_in_threadpool(_svc(request).get_health_and_stats)


@router.post("/settings")
async def update_settings(request: Request, body: SettingsUpdateRequest):
    try:
        return await run_in_threadpool(_svc(request).update_settings, body)
    except ProviderUnavailableError as exc:
        raise _handle_provider_error(exc)


# ---------- Documents & Indexing ----------


@router.post("/documents/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    force_reindex: bool = Form(default=False),
):
    data = await file.read()
    try:
        doc, was_dup = await run_in_threadpool(
            _svc(request).ingest_pdf_bytes,
            data,
            file.filename or "upload.pdf",
            force_reindex,
        )
        return {
            "document": doc.model_dump(),
            "duplicate": was_dup,
            "message": "Identical document already indexed (SHA-256 match); reused existing index."
            if was_dup
            else f"Indexed {doc.total_pages} pages into {doc.chunk_count} chunks.",
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ProviderUnavailableError as exc:
        raise _handle_provider_error(exc)


@router.get("/documents")
async def list_documents(request: Request):
    docs = await run_in_threadpool(_svc(request).storage.list_documents)
    return {"documents": [d.model_dump() for d in docs]}


@router.get("/documents/{document_id}")
async def get_document(request: Request, document_id: str):
    svc = _svc(request)
    doc = await run_in_threadpool(svc.storage.get_document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    sections = await run_in_threadpool(svc.storage.list_sections, document_id)
    facts = await run_in_threadpool(svc.storage.list_facts, document_id)
    suggestions = await run_in_threadpool(svc.get_suggested_questions, document_id)
    logs = svc.get_document_logs(document_id)
    return {
        "document": doc.model_dump(),
        "sections": [s.model_dump() for s in sections],
        "facts": [f.model_dump() for f in facts],
        "suggested_questions": suggestions,
        "logs": logs,
    }


@router.delete("/documents/{document_id}")
async def delete_document(request: Request, document_id: str):
    ok = await run_in_threadpool(_svc(request).delete_document, document_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "document_id": document_id}


@router.post("/documents/{document_id}/index")
async def reindex_document(
    request: Request,
    document_id: str,
    target_tokens: Optional[int] = Query(default=None),
    overlap_tokens: Optional[int] = Query(default=None),
):
    try:
        doc = await run_in_threadpool(
            _svc(request).reindex_document, document_id, target_tokens, overlap_tokens
        )
        return {"document": doc.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ProviderUnavailableError as exc:
        raise _handle_provider_error(exc)


@router.get("/documents/{document_id}/status")
async def document_status(request: Request, document_id: str):
    svc = _svc(request)
    doc = await run_in_threadpool(svc.storage.get_document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "document_id": doc.document_id,
        "status": doc.status,
        "total_pages": doc.total_pages,
        "extracted_pages": doc.extracted_pages,
        "chunk_count": doc.chunk_count,
        "fact_count": doc.fact_count,
        "indexed_at": doc.indexed_at,
        "logs": svc.get_document_logs(document_id),
    }


@router.get("/documents/{document_id}/pages/{page_number}")
async def get_document_page(request: Request, document_id: str, page_number: int):
    svc = _svc(request)
    page = await run_in_threadpool(svc.storage.get_page, document_id, page_number)
    if not page:
        raise HTTPException(status_code=404, detail="Page not found.")
    facts = [f.model_dump() for f in svc.storage.list_facts(document_id) if f.page == page_number]
    chunks = [c.model_dump() for c in svc.storage.list_chunks(document_id) if c.page_number == page_number]
    return {"page": page.model_dump(), "facts": facts, "chunks": chunks}


@router.get("/documents/{document_id}/chunks")
async def list_document_chunks(request: Request, document_id: str):
    chunks = await run_in_threadpool(_svc(request).storage.list_chunks, document_id)
    return {"chunks": [c.model_dump() for c in chunks]}


@router.get("/documents/{document_id}/facts")
async def list_document_facts(request: Request, document_id: str):
    facts = await run_in_threadpool(_svc(request).storage.list_facts, document_id)
    return {"facts": [f.model_dump() for f in facts]}


@router.get("/documents/{document_id}/file")
async def serve_document_pdf(request: Request, document_id: str):
    pdf_path = await run_in_threadpool(_svc(request).get_document_pdf_path, document_id)
    if not pdf_path or not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF file not found.")
    return FileResponse(str(pdf_path), media_type="application/pdf", filename=pdf_path.name)


# ---------- Chat & Conversations ----------


@router.post("/chat")
async def chat(request: Request, body: ChatRequest):
    svc = _svc(request)
    if not body.stream:
        try:
            return await run_in_threadpool(svc.chat, body)
        except ProviderUnavailableError as exc:
            raise _handle_provider_error(exc)

    async def event_stream():
        try:
            result = await run_in_threadpool(svc.chat, body)
            msg = result["message"]
            text = msg["content"]
            # Stream answer in readable word chunks over SSE, then emit verified final payload
            words = text.split(" ")
            buf = []
            for w in words:
                buf.append(w)
                if len(buf) >= 6:
                    yield f"event: token\ndata: {json.dumps({'text': ' '.join(buf) + ' '})}\n\n"
                    buf = []
            if buf:
                yield f"event: token\ndata: {json.dumps({'text': ' '.join(buf)})}\n\n"
            yield f"event: done\ndata: {json.dumps(result)}\n\n"
        except ProviderUnavailableError as exc:
            err = {"error": str(exc), "provider": exc.provider, "setup_steps": exc.setup_steps}
            yield f"event: error\ndata: {json.dumps(err)}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/conversations")
async def list_conversations(request: Request):
    convs = await run_in_threadpool(_svc(request).storage.list_conversations)
    return {"conversations": [c.model_dump() for c in convs]}


@router.post("/conversations")
async def create_conversation(request: Request, body: Optional[dict] = None):
    payload = body or {}
    conv_id = f"conv_{uuid.uuid4().hex[:10]}"
    title = str(payload.get("title") or "New Session").strip()[:80]
    doc_id = payload.get("document_id")
    conv = await run_in_threadpool(_svc(request).storage.create_conversation, conv_id, title, doc_id)
    return {"conversation": conv.model_dump()}


@router.get("/conversations/{conversation_id}")
async def get_conversation(request: Request, conversation_id: str):
    conv = await run_in_threadpool(_svc(request).storage.get_conversation, conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"conversation": conv.model_dump()}


@router.patch("/conversations/{conversation_id}")
async def rename_conversation(request: Request, conversation_id: str, body: dict):
    title = str(body.get("title") or "").strip()[:80]
    if not title:
        raise HTTPException(status_code=400, detail="Title cannot be empty.")
    ok = await run_in_threadpool(_svc(request).storage.rename_conversation, conversation_id, title)
    if not ok:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"updated": True, "title": title}


@router.post("/conversations/{conversation_id}/clear")
async def clear_conversation(request: Request, conversation_id: str):
    await run_in_threadpool(_svc(request).storage.clear_conversation_messages, conversation_id)
    return {"cleared": True}


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(request: Request, conversation_id: str):
    ok = await run_in_threadpool(_svc(request).storage.delete_conversation, conversation_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True}


@router.get("/conversations/{conversation_id}/export")
async def export_conversation(
    request: Request,
    conversation_id: str,
    format: str = Query(default="markdown", pattern="^(markdown|json)$"),
):
    conv = await run_in_threadpool(_svc(request).storage.get_conversation, conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    if format == "json":
        return conv.model_dump()

    lines = [f"# {conv.title}", f"Session ID: `{conv.conversation_id}`", ""]
    for m in conv.messages:
        role_lbl = "Technician" if m.role == "user" else "AeroVantage Technical Assistant"
        lines.append(f"## {role_lbl} ({m.created_at})")
        lines.append(m.content)
        if m.citations:
            cites = ", ".join(
                f"Page {c.page}" + (f" (Section {c.section})" if c.section else "")
                for c in m.citations
            )
            lines.append(f"\n**Verified Citations:** {cites}")
        lines.append("")
    return PlainTextResponse("\n".join(lines), media_type="text/markdown")


@router.post("/feedback")
async def submit_feedback(request: Request, body: FeedbackRequest):
    fb = await run_in_threadpool(
        _svc(request).storage.save_feedback,
        f"fb_{uuid.uuid4().hex[:10]}",
        body.message_id,
        body.conversation_id,
        body.label,
        body.notes,
    )
    return {"feedback": fb}


@router.get("/feedback")
async def list_feedback(request: Request):
    items = await run_in_threadpool(_svc(request).storage.list_feedback)
    return {"feedback": items}


# ---------- Search, Compare & Retrieval Debug ----------


@router.post("/search")
async def search_manual(request: Request, body: SearchRequest):
    try:
        return await run_in_threadpool(_svc(request).search, body)
    except ProviderUnavailableError as exc:
        raise _handle_provider_error(exc)


@router.post("/compare")
async def compare_specs(request: Request, body: CompareRequest):
    try:
        return await run_in_threadpool(_svc(request).compare, body)
    except ProviderUnavailableError as exc:
        raise _handle_provider_error(exc)


@router.post("/retrieval/debug")
async def retrieval_debug(request: Request, body: ChatRequest):
    svc = _svc(request)
    try:
        history = []
        if body.conversation_id:
            conv = await run_in_threadpool(svc.storage.get_conversation, body.conversation_id)
            if conv:
                history = conv.messages
        passages, facts, trace = await run_in_threadpool(
            svc.retrieval.retrieve,
            body.question,
            history,
            body.document_id,
        )
        return {
            "debug_trace": trace.model_dump(),
            "passages": [p.model_dump() for p in passages],
            "facts": [f.model_dump() for f in facts],
        }
    except ProviderUnavailableError as exc:
        raise _handle_provider_error(exc)


# ---------- Evaluation ----------


@router.get("/evaluation/cases")
async def get_eval_cases():
    from app.evaluation.dataset import AEROVANTAGE_EVAL_CASES

    return {"cases": [c.model_dump() for c in AEROVANTAGE_EVAL_CASES]}


@router.get("/evaluation/summary")
async def get_eval_summary(request: Request):
    runs = await run_in_threadpool(_svc(request).storage.list_eval_runs)
    return {"runs": [r.model_dump() for r in runs]}


@router.post("/evaluation/run")
async def run_evaluation(request: Request, body: EvalRunRequest):
    try:
        summary = await run_in_threadpool(_svc(request).evaluator.run, body)
        return {"summary": summary.model_dump()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ProviderUnavailableError as exc:
        raise _handle_provider_error(exc)

