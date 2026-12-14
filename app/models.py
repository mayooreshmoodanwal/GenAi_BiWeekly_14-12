"""Pydantic data models for ingestion, audit, retrieval, chat, and evaluation."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class PageExtraction(BaseModel):
    page_number: int
    printed_page_number: Optional[int] = None
    chapter: Optional[int] = None
    module: Optional[int] = None
    module_title: Optional[str] = None
    section: Optional[str] = None
    reference_clause: Optional[str] = None
    page_heading: Optional[str] = None
    section_heading: Optional[str] = None
    raw_text: str
    cleaned_text: str
    char_count: int
    is_boilerplate: bool = False
    boilerplate_cluster_id: Optional[str] = None
    extraction_warnings: list[str] = Field(default_factory=list)


class SectionRecord(BaseModel):
    section_id: str
    document_id: str
    page_number: int
    chapter: Optional[int] = None
    module: Optional[int] = None
    module_title: Optional[str] = None
    section: Optional[str] = None
    reference_clause: Optional[str] = None
    section_title: Optional[str] = None
    text: str
    is_boilerplate: bool = False


class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    printed_page_number: Optional[int] = None
    chapter: Optional[int] = None
    module: Optional[int] = None
    module_title: Optional[str] = None
    section: Optional[str] = None
    reference_clause: Optional[str] = None
    section_title: Optional[str] = None
    parent_section_id: Optional[str] = None
    chunk_type: Literal["section", "child"] = "section"
    token_count: int
    text: str
    normalized_text: str
    content_hash: str
    is_boilerplate: bool = False
    source_type: str = "original_pdf"


class TechnicalFact(BaseModel):
    fact_id: str
    document_id: str
    document_name: str
    fact_type: str
    name: str
    value: str
    unit: Optional[str] = None
    condition: Optional[str] = None
    page: int
    section: Optional[str] = None
    error_code: Optional[str] = None
    source_text: str


class DocumentAuditReport(BaseModel):
    document_id: str
    document_name: str
    sha256: str
    file_size_bytes: int
    total_pages: int
    extracted_pages: int
    short_or_empty_pages: list[int] = Field(default_factory=list)
    pages_requiring_ocr: list[int] = Field(default_factory=list)
    boilerplate_pages: list[int] = Field(default_factory=list)
    unique_technical_pages: list[int] = Field(default_factory=list)
    unique_sections: list[dict] = Field(default_factory=list)
    reference_clauses: list[str] = Field(default_factory=list)
    numeric_values_detected: list[str] = Field(default_factory=list)
    error_codes_detected: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    audited_at: str


class DocumentRecord(BaseModel):
    document_id: str
    document_name: str
    sha256: str
    file_size_bytes: int
    total_pages: int
    extracted_pages: int
    chunk_count: int = 0
    unique_section_count: int = 0
    boilerplate_page_count: int = 0
    fact_count: int = 0
    status: Literal["uploaded", "indexing", "indexed", "error"] = "uploaded"
    ingestion_errors: list[str] = Field(default_factory=list)
    embedding_provider: Optional[str] = None
    embedding_model: Optional[str] = None
    indexed_at: Optional[str] = None
    created_at: str
    audit_report: Optional[DocumentAuditReport] = None
    summary: Optional[dict] = None


class Citation(BaseModel):
    document_id: str
    document: str
    page: int
    section: Optional[str] = None
    module: Optional[int] = None
    excerpt: str
    verified: bool = True
    score: Optional[float] = None


class RetrievedPassage(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    section: Optional[str] = None
    section_title: Optional[str] = None
    module: Optional[int] = None
    module_title: Optional[str] = None
    text: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    exact_match_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0
    is_boilerplate: bool = False
    matched_terms: list[str] = Field(default_factory=list)


class RetrievalDebugTrace(BaseModel):
    original_query: str
    effective_query: str
    intent: str
    expanded_queries: list[str] = Field(default_factory=list)
    dense_results: list[dict] = Field(default_factory=list)
    bm25_results: list[dict] = Field(default_factory=list)
    exact_matches: list[dict] = Field(default_factory=list)
    fact_matches: list[TechnicalFact] = Field(default_factory=list)
    rrf_rankings: list[dict] = Field(default_factory=list)
    reranked_passages: list[RetrievedPassage] = Field(default_factory=list)
    final_context_chunks: list[str] = Field(default_factory=list)
    citation_validation: list[dict] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    provider_used: str = ""
    model_used: str = ""


class StructuredAnswer(BaseModel):
    answer: str
    answerable: bool
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"
    limitations: list[str] = Field(default_factory=list)
    used_facts: list[TechnicalFact] = Field(default_factory=list)
    provider_used: str = ""
    model_used: str = ""


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: Optional[str] = None
    document_id: Optional[str] = None
    include_debug: bool = False
    stream: bool = False


class ChatMessageRecord(BaseModel):
    message_id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    answerable: Optional[bool] = None
    confidence: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)
    retrieved_passages: list[RetrievedPassage] = Field(default_factory=list)
    used_facts: list[TechnicalFact] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    debug_trace: Optional[RetrievalDebugTrace] = None
    provider_used: Optional[str] = None
    model_used: Optional[str] = None
    created_at: str


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    document_id: Optional[str] = None
    message_count: int = 0
    created_at: str
    updated_at: str


class ConversationDetail(ConversationSummary):
    messages: list[ChatMessageRecord] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    document_id: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    include_boilerplate: bool = False
    top_k: int = Field(default=10, ge=1, le=30)


class CompareRequest(BaseModel):
    items: list[str] = Field(min_length=2, max_length=5)
    document_id: Optional[str] = None


class FeedbackRequest(BaseModel):
    message_id: str
    conversation_id: str
    label: Literal["helpful", "incorrect", "missing_information", "incorrect_citation"]
    notes: Optional[str] = Field(default=None, max_length=1000)


class SettingsUpdateRequest(BaseModel):
    llm_provider: Optional[Literal["auto", "ollama", "gemini", "extractive"]] = None
    ollama_model: Optional[str] = None
    gemini_model: Optional[str] = None
    embedding_provider: Optional[Literal["local_onnx", "ollama", "gemini"]] = None
    reranker_provider: Optional[Literal["auto", "onnx_cross_encoder", "heuristic", "llm", "none"]] = None
    chunk_target_tokens: Optional[int] = Field(default=None, ge=120, le=1200)
    chunk_overlap_tokens: Optional[int] = Field(default=None, ge=0, le=300)
    final_top_k: Optional[int] = Field(default=None, ge=1, le=20)


class EvalCase(BaseModel):
    case_id: str
    category: str
    question: str
    expected_answer: str
    required_key_facts: list[str] = Field(default_factory=list)
    expected_page: Optional[int] = None
    expected_section: Optional[str] = None
    should_refuse: bool = False
    follow_up_parent_question: Optional[str] = None


class EvalCaseResult(BaseModel):
    case_id: str
    category: str
    question: str
    should_refuse: bool
    expected_page: Optional[int] = None
    expected_section: Optional[str] = None
    answer: str
    answerable: bool
    cited_pages: list[int] = Field(default_factory=list)
    retrieved_pages: list[int] = Field(default_factory=list)
    recall_at_k: float
    precision_at_k: float
    mrr: float
    context_recall: float
    context_precision: float
    key_fact_accuracy: float
    faithfulness: float
    citation_accuracy: float
    answer_relevance: float
    answer_correctness: float
    unanswerable_accuracy: Optional[float] = None
    latency_ms: float
    passed: bool


class EvalRunRequest(BaseModel):
    document_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=15)
    chunk_target_tokens: Optional[int] = None
    chunk_overlap_tokens: Optional[int] = None
    use_reranker: bool = True
    use_hybrid: bool = True
    label: Optional[str] = None


class EvalSummary(BaseModel):
    run_id: str
    label: str
    document_id: str
    config: dict
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    metrics: dict
    category_breakdown: dict
    results: list[EvalCaseResult]
    created_at: str

