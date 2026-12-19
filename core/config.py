"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the EvaLLM backend and evaluation engine."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="EVALLM_",
        extra="ignore",
    )

    database_url: str = Field(
        default="sqlite+aiosqlite:///./evallm.db",
        description="Async SQLAlchemy database URL (PostgreSQL asyncpg in production).",
    )
    llm_provider: Literal["mock", "openai_compatible"] = Field(
        default="mock",
        description="LLM backend used for LLM-as-a-Judge and dynamic user simulation.",
    )
    llm_base_url: str = Field(default="https://api.openai.com/v1")
    llm_api_key: str | None = Field(default=None)
    judge_model: str = Field(default="gpt-4o-mini")
    simulator_model: str = Field(default="gpt-4o-mini")
    max_concurrency: int = Field(default=8, ge=1, le=64)
    recipes_dir: Path = Field(default=Path("recipes"))
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    langfuse_public_key: str | None = Field(default=None, alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str | None = Field(default=None, alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(default="https://cloud.langfuse.com", alias="LANGFUSE_HOST")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
