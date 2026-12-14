"""Configurable embedding providers: local ONNX MiniLM, Ollama (nomic-embed-text), or Google Gemini."""

import logging
import threading
from typing import Sequence

import httpx
import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)


class ProviderUnavailableError(RuntimeError):
    """Raised when a configured provider cannot be reached or lacks credentials/models."""

    def __init__(self, provider: str, message: str, setup_steps: list[str]):
        super().__init__(message)
        self.provider = provider
        self.setup_steps = setup_steps


class EmbeddingService:
    """Thread-safe embedding provider wrapper supporting batch encoding and L2 normalization."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._local_ef = None

    @property
    def provider_name(self) -> str:
        return self.settings.embedding_provider

    @property
    def model_name(self) -> str:
        if self.provider_name == "ollama":
            return self.settings.ollama_embed_model
        if self.provider_name == "gemini":
            return self.settings.gemini_embed_model
        return self.settings.local_embed_model_name

    def check_availability(self) -> dict:
        p = self.provider_name
        if p == "local_onnx":
            return {"available": True, "provider": p, "model": self.model_name, "detail": "Offline ONNX MiniLM-L6-v2 ready"}
        if p == "ollama":
            try:
                r = httpx.get(f"{self.settings.ollama_base_url}/api/tags", timeout=3.0)
                if r.status_code != 200:
                    return {
                        "available": False,
                        "provider": p,
                        "model": self.model_name,
                        "detail": f"Ollama returned HTTP {r.status_code}",
                        "setup_steps": [f"Run `ollama serve` and `ollama pull {self.model_name}`"],
                    }
                models = [m.get("name", "") for m in r.json().get("models", [])]
                has_model = any(m == self.model_name or m.startswith(f"{self.model_name}:") for m in models)
                return {
                    "available": has_model,
                    "provider": p,
                    "model": self.model_name,
                    "detail": "Ready" if has_model else f"Model '{self.model_name}' not pulled in Ollama",
                    "setup_steps": [] if has_model else [f"Run `ollama pull {self.model_name}`"],
                }
            except Exception as exc:
                return {
                    "available": False,
                    "provider": p,
                    "model": self.model_name,
                    "detail": f"Cannot reach Ollama at {self.settings.ollama_base_url}: {exc}",
                    "setup_steps": ["Start Ollama with `ollama serve`", f"Pull embeddings: `ollama pull {self.model_name}`"],
                }
        if p == "gemini":
            has_key = bool(self.settings.gemini_api_key.strip())
            return {
                "available": has_key,
                "provider": p,
                "model": self.model_name,
                "detail": "API key configured" if has_key else "GEMINI_API_KEY is not set",
                "setup_steps": [] if has_key else ["Set GEMINI_API_KEY in .env or Settings"],
            }
        return {"available": False, "provider": p, "model": self.model_name, "detail": f"Unknown embedding provider: {p}"}

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        p = self.provider_name
        if p == "local_onnx":
            ef = self._get_local_ef()
            out: list[list[float]] = []
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                vecs = ef(batch)
                out.extend(_normalize_list(v) for v in vecs)
            return out

        if p == "ollama":
            self._ensure_ollama_embed_ready()
            from langchain_ollama import OllamaEmbeddings

            emb = OllamaEmbeddings(
                model=self.settings.ollama_embed_model,
                base_url=self.settings.ollama_base_url,
            )
            out = []
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                vecs = emb.embed_documents(batch)
                out.extend(_normalize_list(v) for v in vecs)
            return out

        if p == "gemini":
            if not self.settings.gemini_api_key.strip():
                raise ProviderUnavailableError(
                    "gemini",
                    "GEMINI_API_KEY is missing for Gemini embeddings.",
                    ["Add GEMINI_API_KEY=<your_key> to .env or switch embedding_provider to local_onnx."],
                )
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            emb = GoogleGenerativeAIEmbeddings(
                model=self.settings.gemini_embed_model,
                google_api_key=self.settings.gemini_api_key,
            )
            out = []
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                vecs = emb.embed_documents(batch)
                out.extend(_normalize_list(v) for v in vecs)
            return out

        raise ProviderUnavailableError("unknown", f"Unsupported embedding provider: {p}", [])

    def embed_query(self, text: str) -> list[float]:
        p = self.provider_name
        if p == "local_onnx":
            ef = self._get_local_ef()
            return _normalize_list(ef([text])[0])
        if p == "ollama":
            self._ensure_ollama_embed_ready()
            from langchain_ollama import OllamaEmbeddings

            emb = OllamaEmbeddings(
                model=self.settings.ollama_embed_model,
                base_url=self.settings.ollama_base_url,
            )
            return _normalize_list(emb.embed_query(text))
        if p == "gemini":
            if not self.settings.gemini_api_key.strip():
                raise ProviderUnavailableError(
                    "gemini",
                    "GEMINI_API_KEY is missing for Gemini embeddings.",
                    ["Set GEMINI_API_KEY in .env or use local_onnx embeddings."],
                )
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            emb = GoogleGenerativeAIEmbeddings(
                model=self.settings.gemini_embed_model,
                google_api_key=self.settings.gemini_api_key,
            )
            return _normalize_list(emb.embed_query(text))
        raise ProviderUnavailableError("unknown", f"Unsupported embedding provider: {p}", [])

    def _get_local_ef(self):
        with self._lock:
            if self._local_ef is None:
                from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

                self._local_ef = DefaultEmbeddingFunction()
            return self._local_ef

    def _ensure_ollama_embed_ready(self) -> None:
        status = self.check_availability()
        if not status.get("available"):
            raise ProviderUnavailableError(
                "ollama",
                status.get("detail", "Ollama embeddings unavailable"),
                status.get("setup_steps", []),
            )


def _normalize_list(vec) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.tolist()

