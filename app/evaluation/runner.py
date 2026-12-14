"""Reproducible RAG evaluation runner computing retrieval, generation, citation, and refusal metrics."""

import re
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from app.config import Settings
from app.evaluation.dataset import AEROVANTAGE_EVAL_CASES
from app.generation.pipeline import RagGenerationPipeline
from app.indexing.keyword_store import tokenize_technical
from app.indexing.storage import AppStorage
from app.models import (
    ChatMessageRecord,
    EvalCase,
    EvalCaseResult,
    EvalRunRequest,
    EvalSummary,
)


class EvaluationRunner:
    """Executes the 28-case evaluation benchmark and persists metrics for comparison."""

    def __init__(
        self,
        settings: Settings,
        storage: AppStorage,
        pipeline: RagGenerationPipeline,
    ):
        self.settings = settings
        self.storage = storage
        self.pipeline = pipeline

    def run(self, req: EvalRunRequest, cases: Optional[list[EvalCase]] = None) -> EvalSummary:
        eval_cases = cases or AEROVANTAGE_EVAL_CASES
        docs = self.storage.list_documents()
        doc_id = req.document_id or (docs[0].document_id if docs else "none")
        if not docs:
            raise ValueError("No indexed documents found. Upload and index a PDF before running evaluation.")

        results: list[EvalCaseResult] = []
        latencies: list[float] = []

        for case in eval_cases:
            t0 = time.perf_counter()
            history: list[ChatMessageRecord] = []

            # Simulate single prior turn for follow-up evaluation cases
            if case.follow_up_parent_question:
                parent_ans, _, _ = self.pipeline.answer_question(
                    question=case.follow_up_parent_question,
                    document_id=doc_id,
                    top_k=req.top_k,
                    use_hybrid=req.use_hybrid,
                    use_reranker=req.use_reranker,
                )
                now = datetime.now(timezone.utc).isoformat()
                history = [
                    ChatMessageRecord(
                        message_id="eval_u",
                        conversation_id="eval",
                        role="user",
                        content=case.follow_up_parent_question,
                        created_at=now,
                    ),
                    ChatMessageRecord(
                        message_id="eval_a",
                        conversation_id="eval",
                        role="assistant",
                        content=parent_ans.answer,
                        citations=parent_ans.citations,
                        answerable=parent_ans.answerable,
                        created_at=now,
                    ),
                ]

            passages, facts, trace = self.pipeline.retrieval.retrieve(
                question=case.question,
                history=history,
                document_id=doc_id,
                top_k=req.top_k,
                use_hybrid=req.use_hybrid,
                use_reranker=req.use_reranker,
            )

            # Generate answer using the pipeline (injecting simulated history if follow-up)
            sufficient, reason = self.pipeline._check_evidence_sufficiency(
                trace.effective_query, passages, facts
            )
            if not sufficient:
                answerable = False
                answer_text = f"Insufficient evidence: {reason}"
                cited_pages: list[int] = []
            else:
                from app.generation.prompts import SYSTEM_PROMPT, build_rag_user_prompt
                user_prompt = build_rag_user_prompt(case.question, passages, facts, history)
                raw_text, provider_used, model_used = self.pipeline.llm.generate_text(SYSTEM_PROMPT, user_prompt)
                if provider_used == "extractive" or not raw_text:
                    ans = self.pipeline._synthesize_extractive(trace.effective_query, passages, facts)
                else:
                    ans = self.pipeline._parse_and_verify_llm_output(
                        raw_text, passages, facts, provider_used, model_used
                    )
                answerable = ans.answerable
                answer_text = ans.answer
                cited_pages = [c.page for c in ans.citations]

            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            latencies.append(elapsed_ms)

            retrieved_pages = [p.page_number for p in passages]

            if case.should_refuse:
                unans_ok = 1.0 if not answerable else 0.0
                res = EvalCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    question=case.question,
                    should_refuse=True,
                    expected_page=None,
                    expected_section=None,
                    answer=answer_text,
                    answerable=answerable,
                    cited_pages=cited_pages,
                    retrieved_pages=retrieved_pages,
                    recall_at_k=1.0,
                    precision_at_k=1.0,
                    mrr=1.0,
                    context_recall=1.0,
                    context_precision=1.0,
                    key_fact_accuracy=unans_ok,
                    faithfulness=unans_ok,
                    citation_accuracy=unans_ok,
                    answer_relevance=unans_ok,
                    answer_correctness=unans_ok,
                    unanswerable_accuracy=unans_ok,
                    latency_ms=elapsed_ms,
                    passed=bool(unans_ok == 1.0),
                )
            else:
                exp_pg = case.expected_page
                rank = next((i for i, pg in enumerate(retrieved_pages, 1) if pg == exp_pg), None)
                recall_k = 1.0 if rank is not None else 0.0
                prec_k = sum(1 for pg in retrieved_pages if pg == exp_pg) / max(1, len(retrieved_pages))
                mrr = (1.0 / rank) if rank is not None else 0.0

                # Rank-weighted context precision (AP style)
                hits_seen = 0
                ap_sum = 0.0
                for idx, pg in enumerate(retrieved_pages, 1):
                    if pg == exp_pg:
                        hits_seen += 1
                        ap_sum += hits_seen / idx
                ctx_prec = (ap_sum / hits_seen) if hits_seen else 0.0
                ctx_rec = recall_k

                kf_acc = _check_key_facts(answer_text, case.required_key_facts) if answerable else 0.0
                cit_acc = 1.0 if (answerable and exp_pg in cited_pages) else 0.0
                faith = _compute_faithfulness(answer_text, passages) if answerable else 0.0
                rel = _token_relevance(case.question, answer_text) if answerable else 0.0
                corr = round(0.75 * kf_acc + 0.25 * _token_relevance(case.expected_answer, answer_text), 4) if answerable else 0.0

                passed = bool(answerable and recall_k == 1.0 and kf_acc >= 0.99 and cit_acc == 1.0)
                res = EvalCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    question=case.question,
                    should_refuse=False,
                    expected_page=case.expected_page,
                    expected_section=case.expected_section,
                    answer=answer_text,
                    answerable=answerable,
                    cited_pages=cited_pages,
                    retrieved_pages=retrieved_pages,
                    recall_at_k=round(recall_k, 4),
                    precision_at_k=round(prec_k, 4),
                    mrr=round(mrr, 4),
                    context_recall=round(ctx_rec, 4),
                    context_precision=round(ctx_prec, 4),
                    key_fact_accuracy=round(kf_acc, 4),
                    faithfulness=round(faith, 4),
                    citation_accuracy=round(cit_acc, 4),
                    answer_relevance=round(rel, 4),
                    answer_correctness=round(corr, 4),
                    unanswerable_accuracy=None,
                    latency_ms=elapsed_ms,
                    passed=passed,
                )
            results.append(res)

        ans_res = [r for r in results if not r.should_refuse]
        unans_res = [r for r in results if r.should_refuse]

        metrics = {
            f"recall_at_{req.top_k}": round(float(np.mean([r.recall_at_k for r in ans_res])), 4) if ans_res else 0.0,
            f"precision_at_{req.top_k}": round(float(np.mean([r.precision_at_k for r in ans_res])), 4) if ans_res else 0.0,
            "mrr": round(float(np.mean([r.mrr for r in ans_res])), 4) if ans_res else 0.0,
            "context_precision": round(float(np.mean([r.context_precision for r in ans_res])), 4) if ans_res else 0.0,
            "context_recall": round(float(np.mean([r.context_recall for r in ans_res])), 4) if ans_res else 0.0,
            "key_fact_accuracy": round(float(np.mean([r.key_fact_accuracy for r in ans_res])), 4) if ans_res else 0.0,
            "faithfulness": round(float(np.mean([r.faithfulness for r in ans_res])), 4) if ans_res else 0.0,
            "citation_accuracy": round(float(np.mean([r.citation_accuracy for r in ans_res])), 4) if ans_res else 0.0,
            "answer_relevance": round(float(np.mean([r.answer_relevance for r in ans_res])), 4) if ans_res else 0.0,
            "answer_correctness": round(float(np.mean([r.answer_correctness for r in ans_res])), 4) if ans_res else 0.0,
            "unanswerable_accuracy": round(float(np.mean([r.unanswerable_accuracy or 0.0 for r in unans_res])), 4) if unans_res else 1.0,
            "overall_pass_rate": round(float(np.mean([1.0 if r.passed else 0.0 for r in results])), 4),
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        }

        cat_groups: dict[str, list[EvalCaseResult]] = defaultdict(list)
        for r in results:
            cat_groups[r.category].append(r)

        cat_breakdown = {
            cat: {
                "count": len(items),
                "pass_rate": round(float(np.mean([1.0 if i.passed else 0.0 for i in items])), 4),
                "mrr": round(float(np.mean([i.mrr for i in items])), 4),
                "key_fact_accuracy": round(float(np.mean([i.key_fact_accuracy for i in items])), 4),
                "citation_accuracy": round(float(np.mean([i.citation_accuracy for i in items])), 4),
            }
            for cat, items in cat_groups.items()
        }

        summary = EvalSummary(
            run_id=f"eval_{uuid.uuid4().hex[:8]}",
            label=req.label or f"hybrid={req.use_hybrid}, rerank={req.use_reranker}, k={req.top_k}",
            document_id=doc_id,
            config={
                "top_k": req.top_k,
                "use_hybrid": req.use_hybrid,
                "use_reranker": req.use_reranker,
                "embedding_provider": self.settings.embedding_provider,
                "embedding_model": self.pipeline.retrieval.vector_store.embedding_service.model_name,
                "llm_provider": self.settings.llm_provider,
                "chunk_target_tokens": req.chunk_target_tokens or self.settings.chunk_target_tokens,
                "chunk_overlap_tokens": req.chunk_overlap_tokens or self.settings.chunk_overlap_tokens,
            },
            total_cases=len(results),
            answerable_cases=len(ans_res),
            unanswerable_cases=len(unans_res),
            metrics=metrics,
            category_breakdown=cat_breakdown,
            results=results,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.storage.save_eval_run(summary)
        return summary


def _check_key_facts(answer: str, required_facts: list[str]) -> float:
    if not required_facts:
        return 1.0
    ans_compact = answer.lower().replace(",", "")
    matched = 0
    for f in required_facts:
        f_norm = f.lower().replace(",", "")
        if f_norm in ans_compact:
            matched += 1
    return matched / len(required_facts)


def _compute_faithfulness(answer: str, passages) -> float:
    """Verify quantitative tokens and claims in answer are supported by retrieved passages."""
    ev_text = "\n".join(p.text for p in passages).lower().replace(",", "")
    ans_nums = re.findall(r"\b(?:err_[a-z0-9_]+|\d+\.\d+|\d{4,})\b", answer.lower().replace(",", ""))
    if ans_nums:
        grounded = sum(1 for n in ans_nums if n in ev_text) / len(ans_nums)
    else:
        grounded = 1.0
    a_toks = set(tokenize_technical(answer))
    e_toks = set(tokenize_technical(ev_text))
    lexical = len(a_toks & e_toks) / max(1, min(len(a_toks), 15))
    return min(1.0, round(0.6 * grounded + 0.4 * min(1.0, lexical), 4))


def _token_relevance(target: str, answer: str) -> float:
    t_toks = set(tokenize_technical(target))
    a_toks = set(tokenize_technical(answer))
    if not t_toks:
        return 1.0
    return min(1.0, len(t_toks & a_toks) / max(1, min(len(t_toks), 6)))

