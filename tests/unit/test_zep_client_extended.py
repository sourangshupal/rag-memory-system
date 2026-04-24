# tests/unit/test_zep_client_extended.py
from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def reset_graphiti_client():
    import rag_memory.graph.zep_client as z
    z._graphiti_client = None
    yield
    z._graphiti_client = None


def _make_mock_graphiti():
    mock = AsyncMock()
    mock.build_indices_and_constraints = AsyncMock()
    mock.close = AsyncMock()
    mock.add_episode = AsyncMock()
    mock.search = AsyncMock(return_value=[])
    return mock


# ── get_graph_client ─────────────────────────────────────────────────────────

def test_get_graph_client_creates_instance():
    mock_graphiti_cls = MagicMock(return_value=_make_mock_graphiti())
    with patch("rag_memory.graph.zep_client.Graphiti", mock_graphiti_cls):
        import rag_memory.graph.zep_client as z
        client = z.get_graph_client()
    assert client is not None
    mock_graphiti_cls.assert_called_once()


def test_get_graph_client_returns_same_instance():
    mock_instance = _make_mock_graphiti()
    with patch("rag_memory.graph.zep_client.Graphiti", return_value=mock_instance):
        import rag_memory.graph.zep_client as z
        c1 = z.get_graph_client()
        c2 = z.get_graph_client()
    assert c1 is c2


# ── init_graph_store ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_init_graph_store_calls_build_indices():
    mock_client = _make_mock_graphiti()
    with patch("rag_memory.graph.zep_client.get_graph_client", return_value=mock_client):
        import rag_memory.graph.zep_client as z
        await z.init_graph_store()
    mock_client.build_indices_and_constraints.assert_awaited_once()


# ── close_graph_store ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_close_graph_store_calls_close_and_nils():
    mock_client = _make_mock_graphiti()
    import rag_memory.graph.zep_client as z
    z._graphiti_client = mock_client
    await z.close_graph_store()
    mock_client.close.assert_awaited_once()
    assert z._graphiti_client is None


@pytest.mark.asyncio
async def test_close_graph_store_is_noop_when_none():
    import rag_memory.graph.zep_client as z
    z._graphiti_client = None
    await z.close_graph_store()  # should not raise


# ── search_graph ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_search_graph_returns_fact_strings():
    result_node = MagicMock()
    result_node.fact = "Paul works at Anthropic"
    mock_client = _make_mock_graphiti()
    mock_client.search = AsyncMock(return_value=[result_node])

    from rag_memory.graph.zep_client import search_graph
    results = await search_graph(query="Paul", num_results=5, graph_client=mock_client)

    assert results == ["Paul works at Anthropic"]


@pytest.mark.asyncio
async def test_search_graph_filters_nodes_without_fact():
    node_with = MagicMock(spec=["fact"])
    node_with.fact = "has fact"
    node_without = MagicMock(spec=[])  # no .fact attribute

    mock_client = _make_mock_graphiti()
    mock_client.search = AsyncMock(return_value=[node_with, node_without])

    from rag_memory.graph.zep_client import search_graph
    results = await search_graph(query="q", graph_client=mock_client)

    assert results == ["has fact"]


@pytest.mark.asyncio
async def test_search_graph_returns_empty_on_no_results():
    mock_client = _make_mock_graphiti()
    mock_client.search = AsyncMock(return_value=[])

    from rag_memory.graph.zep_client import search_graph
    results = await search_graph(query="unknown", graph_client=mock_client)

    assert results == []
