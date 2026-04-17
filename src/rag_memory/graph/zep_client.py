# src/rag_memory/graph/zep_client.py
from __future__ import annotations

import logging
from datetime import datetime

from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_graphiti_client: Graphiti | None = None


def get_graph_client() -> Graphiti:
    global _graphiti_client
    if _graphiti_client is None:
        settings = get_settings()
        _graphiti_client = Graphiti(
            uri=settings.neo4j_uri,
            user=settings.neo4j_user,
            password=settings.neo4j_password.get_secret_value(),
        )
    return _graphiti_client


async def init_graph_store() -> None:
    client = get_graph_client()
    await client.build_indices_and_constraints()
    logger.info("Graphiti indices and constraints created")


async def close_graph_store() -> None:
    global _graphiti_client
    if _graphiti_client is not None:
        await _graphiti_client.close()
        _graphiti_client = None


async def add_episode(
    name: str,
    body: str,
    reference_time: datetime,
    graph_client: Graphiti | None = None,
) -> None:
    client = graph_client or get_graph_client()
    await client.add_episode(
        name=name,
        episode_body=body,
        source=EpisodeType.text,
        source_description="session_summary",
        reference_time=reference_time,
    )
    logger.debug("Added episode '%s' to knowledge graph", name)


async def search_graph(
    query: str,
    num_results: int = 5,
    graph_client: Graphiti | None = None,
) -> list[str]:
    client = graph_client or get_graph_client()
    results = await client.search(query=query, num_results=num_results)
    return [r.fact for r in results if hasattr(r, "fact")]
