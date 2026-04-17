from __future__ import annotations

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # OpenAI
    openai_api_key: SecretStr
    openai_llm_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-large"
    openai_embedding_dimensions: int = 3072

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_name: str = "user_memories"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    session_ttl_seconds: int = 3600

    # PostgreSQL
    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag_memory"

    # Neo4j (Phase 4)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("password")

    # App
    log_level: str = "INFO"
    environment: str = "development"
    max_window_size: int = 20
    summarization_interval: int = 5


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the singleton Settings instance, creating it on first call.

    Returns:
        Settings: The application settings loaded from environment variables.
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
