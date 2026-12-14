"""Configurable candidate reranker: ONNX Cross-Encoder, batched LLM, or heuristic fallback."""

import json
import logging
import math
import threading
from typing import Optional

import numpy as np

from app.config import Settings
from app.indexing.keyword_store import tokenize_technical

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Reranks retrieved candidate passages with Xenova/ms-marco-MiniLM-L-6-v2 ONNX or configured fallback."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._tokenizer = None
        self._session = None
        self._onnx_failed = False

    @property
    def active_backend(self) -> str:
        req = self.settings.reranker_provider
        if req == "none":
            return "none"
        if req == "heuristic":
            return "heuristic"
        if req == "llm":
            return "llm"
        if req in ("auto", "onnx_cross_encoder"):
            if not self._onnx_failed and self._ensure_onnx_loaded():
                return "onnx_cross_encoder"
            if req == "onnx_cross_encoder":
                return "onnx_unavailable_heuristic_fallback"
            return "heuristic"
        return "heuristic"

    def _ensure_onnx_loaded(self) -> bool:
        if self._session is not None and self._tokenizer is not None:
            return True
        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return True
            try:
                from huggingface_hub import hf_hub_download
                import onnxruntime as ort
                from tokenizers import Tokenizer

                repo = self.settings.cross_encoder_model
                tok_path = hf_hub_download(repo_id=repo, filename="tokenizer.json")
                model_path = hf_hub_download(repo_id=repo, filename="onnx/model_quantized.onnx")

                tok = Tokenizer.from_file(tok_path)
                tok.enable_truncation(max_length=512)
                tok.enable_padding()
                sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
                self._tokenizer = tok
                self._session = sess
                return True
            except Exception as exc:
                logger.warning("ONNX CrossEncoder unavailable (%s); falling back to heuristic reranker.", exc)
                self._onnx_failed = True
                return False

    def score_pairs(
        self,
        query: str,
        passages: list[str],
        llm_scorer=None,
    ) -> tuple[list[float], list[float], str]:
        """Return (normalized_0_to_1_scores, raw_logits, backend_name)."""
        if not passages:
            return [], [], self.settings.reranker_provider

        mode = self.settings.reranker_provider
        if mode == "none":
            zeros = [0.5] * len(passages)
            return zeros, [0.0] * len(passages), "none"

        if mode in ("auto", "onnx_cross_encoder") and not self._onnx_failed and self._ensure_onnx_loaded():
            try:
                pairs = [(query, p) for p in passages]
                enc = self._tokenizer.encode_batch(pairs)
                ids = np.array([e.ids for e in enc], dtype=np.int64)
                mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
                inp_names = {i.name for i in self._session.get_inputs()}
                feeds = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in inp_names:
                    feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
                raw = self._session.run(None, feeds)[0].reshape(-1).tolist()
                probs = [_sigmoid(float(r)) for r in raw]
                return probs, [float(r) for r in raw], "onnx_cross_encoder"
            except Exception as exc:
                logger.warning("ONNX CrossEncoder inference failed (%s); using heuristic.", exc)

        if mode == "llm" and llm_scorer is not None:
            try:
                scores = llm_scorer(query, passages)
                if len(scores) == len(passages):
                    probs = [max(0.0, min(1.0, float(s) / 10.0)) for s in scores]
                    return probs, [float(s) for s in scores], "llm_batched"
            except Exception as exc:
                logger.warning("Batched LLM rerank failed (%s); using heuristic.", exc)

        # Heuristic lexical + exact code overlap fallback
        q_toks = set(tokenize_technical(query))
        probs, logits = [], []
        for p in passages:
            p_toks = set(tokenize_technical(p))
            overlap = len(q_toks & p_toks) / max(1, len(q_toks))
            probs.append(round(overlap, 4))
            logits.append(round((overlap - 0.35) * 10.0, 4))
        return probs, logits, "heuristic"

