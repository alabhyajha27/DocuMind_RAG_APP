"""Central configuration, loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
Backend = Literal["numpy", "faiss"]


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_effort: Literal["low", "medium", "high"] = "low"
    llm_temperature: float = Field(0.1, ge=0, le=2)
    llm_max_tokens: int = Field(2000, ge=64, le=32000)
    llm_timeout_seconds: float = Field(30, gt=0)
    llm_max_retries: int = Field(2, ge=0, le=5)

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_batch_size: int = Field(32, ge=1)

    chunk_size: int = Field(180, ge=10)
    chunk_overlap: int = Field(40, ge=0)

    retrieval_backend: Backend = "numpy"
    top_k: int = Field(5, ge=1, le=20)
    similarity_threshold: float = Field(0.25, ge=-1, le=1)
    max_context_words: int = Field(1500, ge=100)
    history_limit: int = Field(5, ge=0, le=50, description="Past exchanges kept per session")
    max_sessions: int = Field(500, ge=1)

    data_dir: Path = PROJECT_ROOT / "data"
    max_upload_mb: int = Field(20, ge=1)
    max_pdf_pages: int = Field(500, ge=1)
    app_api_key: SecretStr | None = None
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vector_store"

    @property
    def database_path(self) -> Path:
        return self.vector_dir / "metadata.db"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
