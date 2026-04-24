# tests/unit/test_parallel_retrieve.py
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_parallel_retrieve_fuses_all_three_sources():
    # All three retrievers are local imports inside parallel_retrieve — patch at source
    with (
        patch("rag_memory.memory.client.search_memory", AsyncMock(return_value=[{"memory": "vec-mem"}])),
        patch("rag_memory.graph.zep_client.search_graph", AsyncMock(return_value=["graph-fact"])),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[
            {"fact_key": "name", "fact_value": "Paul"}
        ])),
    ):
        from rag_memory.memory.retriever import parallel_retrieve
        result = await parallel_retrieve(query="test", user_id="u1", top_k=10)

    assert "vec-mem" in result
    assert "graph-fact" in result
    assert "name: Paul" in result


@pytest.mark.asyncio
async def test_parallel_retrieve_handles_vector_failure():
    with (
        patch("rag_memory.memory.client.search_memory", AsyncMock(side_effect=RuntimeError("qdrant down"))),
        patch("rag_memory.graph.zep_client.search_graph", AsyncMock(return_value=["graph-fact"])),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[])),
    ):
        from rag_memory.memory.retriever import parallel_retrieve
        result = await parallel_retrieve(query="test", user_id="u1")

    assert "graph-fact" in result


@pytest.mark.asyncio
async def test_parallel_retrieve_handles_graph_failure():
    with (
        patch("rag_memory.memory.client.search_memory", AsyncMock(return_value=[{"memory": "vec"}])),
        patch("rag_memory.graph.zep_client.search_graph", AsyncMock(side_effect=RuntimeError("neo4j down"))),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[])),
    ):
        from rag_memory.memory.retriever import parallel_retrieve
        result = await parallel_retrieve(query="test", user_id="u1")

    assert "vec" in result


@pytest.mark.asyncio
async def test_parallel_retrieve_handles_pg_failure():
    with (
        patch("rag_memory.memory.client.search_memory", AsyncMock(return_value=[{"memory": "vec"}])),
        patch("rag_memory.graph.zep_client.search_graph", AsyncMock(return_value=[])),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(side_effect=RuntimeError("pg down"))),
    ):
        from rag_memory.memory.retriever import parallel_retrieve
        result = await parallel_retrieve(query="test", user_id="u1")

    assert "vec" in result


@pytest.mark.asyncio
async def test_parallel_retrieve_returns_empty_when_all_fail():
    with (
        patch("rag_memory.memory.client.search_memory", AsyncMock(side_effect=RuntimeError())),
        patch("rag_memory.graph.zep_client.search_graph", AsyncMock(side_effect=RuntimeError())),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(side_effect=RuntimeError())),
    ):
        from rag_memory.memory.retriever import parallel_retrieve
        result = await parallel_retrieve(query="test", user_id="u1")

    assert result == []


@pytest.mark.asyncio
async def test_parallel_retrieve_respects_top_k():
    many = [{"memory": f"mem-{i}"} for i in range(20)]
    with (
        patch("rag_memory.memory.client.search_memory", AsyncMock(return_value=many)),
        patch("rag_memory.graph.zep_client.search_graph", AsyncMock(return_value=[])),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[])),
    ):
        from rag_memory.memory.retriever import parallel_retrieve
        result = await parallel_retrieve(query="test", user_id="u1", top_k=5)

    assert len(result) <= 5


@pytest.mark.asyncio
async def test_parallel_retrieve_uses_text_field_fallback():
    with (
        patch("rag_memory.memory.client.search_memory", AsyncMock(return_value=[{"text": "text-fallback"}])),
        patch("rag_memory.graph.zep_client.search_graph", AsyncMock(return_value=[])),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[])),
    ):
        from rag_memory.memory.retriever import parallel_retrieve
        result = await parallel_retrieve(query="test", user_id="u1")

    assert "text-fallback" in result
