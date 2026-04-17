# src/rag_memory/memory/client.py
from __future__ import annotations

import logging
from typing import Any

from mem0 import AsyncMemory

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_memory_client: AsyncMemory | None = None


def _build_mem0_config() -> dict[str, Any]:
    settings = get_settings()
    api_key = settings.openai_api_key.get_secret_value()
    return {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "url": settings.qdrant_url,
                "collection_name": settings.qdrant_collection_name,
                "embedding_model_dims": settings.openai_embedding_dimensions,
                **(
                    {"api_key": settings.qdrant_api_key.get_secret_value()}
                    if settings.qdrant_api_key
                    else {}
                ),
            },
        },
        "llm": {
            "provider": "openai",
            "config": {"model": settings.openai_llm_model, "api_key": api_key},
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": settings.openai_embedding_model,
                "api_key": api_key,
                "embedding_dims": settings.openai_embedding_dimensions,
            },
        },
    }


def get_memory_client() -> AsyncMemory:
    global _memory_client
    if _memory_client is None:
        _memory_client = AsyncMemory.from_config(_build_mem0_config())
    return _memory_client


async def add_memory(
    messages: list[dict[str, str]],
    user_id: str,
    memory_client: AsyncMemory | None = None,
) -> dict[str, Any]:
    client = memory_client or get_memory_client()
    result = await client.add(messages, user_id=user_id)
    logger.debug("Memory added for user %s", user_id)
    return result


async def search_memory(
    query: str,
    user_id: str,
    top_k: int = 10,
    memory_client: AsyncMemory | None = None,
) -> list[dict[str, Any]]:
    client = memory_client or get_memory_client()
    results = await client.search(query, user_id=user_id, limit=top_k)
    return results.get("results", [])
