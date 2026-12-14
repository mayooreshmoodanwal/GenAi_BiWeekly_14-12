"""Application configuration using environment variables and Pydantic Settings."""

from pathlib import Path
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server & Storage
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000)
    data_dir: Path = Field(default=Path("./data"))
    max_upload_mb: int = Field(default=50)
    cors_origins: list[str] = Field(default=["*"])

    # LLM Provider
    llm_provider: str = Field(default="auto")  # auto | ollama | gemini | extractive
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="qwen2.5-coder:7b")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")

    # Embedding Provider
    embedding_provider: str = Field(default="local_onnx")  # local_onnx | ollama | gemini
    ollama_embed_model: str = Field(default="nomic-embed-text")
    gemini_embed_model: str = Field(default="models/text-embedding-004")
    local_embed_model_name: str = Field(default="all-MiniLM-L6-v2")

    # Reranker Provider
    reranker_provider: str = Field(default="auto")  # auto | onnx_cross_encoder | heuristic | llm | none
    cross_encoder_model: str = Field(default="Xenova/ms-marco-MiniLM-L-6-v2")

    # Chunking Configuration
    chunk_target_tokens: int = Field(default=500, ge=120, le=1200)
    chunk_overlap_tokens: int = Field(default=80, ge=0, le=300)
    chunk_max_tokens: int = Field(default=650, ge=150, le=1500)

    # Retrieval Configuration
    dense_top_k: int = Field(default=20, ge=1, le=50)
    bm25_top_k: int = Field(default=20, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    final_top_k: int = Field(default=5, ge=1, le=20)
    boilerplate_score_penalty: float = Field(default=0.35, ge=0.05, le=1.0)
    min_evidence_score: float = Field(default=0.18, ge=0.0, le=1.0)
    request_timeout_seconds: int = Field(default=45, ge=5, le=180)
    enable_query_cache: bool = Field(default=True)

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma_db"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def bm25_path(self) -> Path:
        return self.data_dir / "bm25_index.json"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings

