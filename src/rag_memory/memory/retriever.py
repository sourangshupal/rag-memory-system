# src/rag_memory/memory/retriever.py
from __future__ import annotations

import asyncio
import logging
import math

logger = logging.getLogger(__name__)

_RRF_K = 60
_DECAY_LAMBDA = 0.01


def rrf_score(rank: int, k: int = _RRF_K) -> float:
    return 1.0 / (k + rank)


def apply_recency_decay(base_score: float, days_old: float) -> float:
    return base_score * math.exp(-_DECAY_LAMBDA * days_old)


def fuse_results(
    vector_results: list[str],
    graph_results: list[str],
    pg_results: list[str],
    days_old_map: dict[str, float],
) -> list[str]:
    """
    Apply RRF across three ranked result lists, then apply recency decay.
    Returns a deduplicated, re-ranked list of memory identifiers.
    """
    scores: dict[str, float] = {}

    for rank, item in enumerate(vector_results, start=1):
        scores[item] = scores.get(item, 0.0) + rrf_score(rank)

    for rank, item in enumerate(graph_results, start=1):
        scores[item] = scores.get(item, 0.0) + rrf_score(rank)

    for rank, item in enumerate(pg_results, start=1):
        scores[item] = scores.get(item, 0.0) + rrf_score(rank)

    # Apply recency decay
    for item in scores:
        days_old = days_old_map.get(item, 0.0)
        scores[item] = apply_recency_decay(scores[item], days_old)

    return sorted(scores, key=lambda x: scores[x], reverse=True)


async def parallel_retrieve(
    query: str,
    user_id: str,
    top_k: int = 10,
) -> list[str]:
    """
    Fan out to all three retrieval sources in parallel, then fuse with RRF.
    Falls back gracefully if any source is unavailable.
    """
    from rag_memory.graph.zep_client import search_graph
    from rag_memory.memory.client import search_memory
    from rag_memory.profile.repository import get_active_facts

    async def _vector() -> list[str]:
        try:
            results = await search_memory(query=query, user_id=user_id, top_k=top_k)
            return [m.get("memory", m.get("text", "")) for m in results]
        except Exception as exc:
            logger.warning("Vector retrieval failed: %s", exc)
            return []

    async def _graph() -> list[str]:
        try:
            return await search_graph(query=query, num_results=top_k)
        except Exception as exc:
            logger.warning("Graph retrieval failed: %s", exc)
            return []

    async def _pg() -> list[str]:
        try:
            facts = await get_active_facts(user_id=user_id)
            return [f"{f['fact_key']}: {f['fact_value']}" for f in facts]
        except Exception as exc:
            logger.warning("PG retrieval failed: %s", exc)
            return []

    vector_r, graph_r, pg_r = await asyncio.gather(_vector(), _graph(), _pg())

    fused = fuse_results(
        vector_results=vector_r,
        graph_results=graph_r,
        pg_results=pg_r,
        days_old_map={},  # days_old defaults to 0 when not available
    )

    return fused[:top_k]
