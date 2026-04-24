# tests/unit/test_graph_init.py
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_init_graph_creates_compiled_graph():
    mock_pool = AsyncMock()
    mock_pool.open = AsyncMock()
    mock_checkpointer = AsyncMock()
    mock_checkpointer.setup = AsyncMock()
    mock_compiled = MagicMock()

    mock_pool_cls = MagicMock(return_value=mock_pool)
    mock_saver_cls = MagicMock(return_value=mock_checkpointer)

    mock_builder = MagicMock()
    mock_builder.compile = MagicMock(return_value=mock_compiled)
    mock_state_graph = MagicMock(return_value=mock_builder)

    with (
        patch("rag_memory.chat.graph.AsyncConnectionPool", mock_pool_cls),
        patch("rag_memory.chat.graph.AsyncPostgresSaver", mock_saver_cls),
        patch("rag_memory.chat.graph.StateGraph", mock_state_graph),
    ):
        import rag_memory.chat.graph as g
        g._graph = None
        g._pool = None
        await g.init_graph()

    assert g._graph is mock_compiled
    mock_pool.open.assert_awaited_once()
    mock_checkpointer.setup.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_graph_closes_pool_and_nils_it():
    mock_pool = AsyncMock()
    mock_pool.close = AsyncMock()

    import rag_memory.chat.graph as g
    g._pool = mock_pool

    await g.close_graph()

    mock_pool.close.assert_awaited_once()
    assert g._pool is None


@pytest.mark.asyncio
async def test_close_graph_is_noop_when_pool_none():
    import rag_memory.chat.graph as g
    g._pool = None
    await g.close_graph()  # should not raise


def test_get_graph_raises_when_uninitialized():
    import rag_memory.chat.graph as g
    g._graph = None
    with pytest.raises(RuntimeError, match="Graph not initialized"):
        g.get_graph()


def test_get_graph_returns_graph_when_initialized():
    import rag_memory.chat.graph as g
    fake = MagicMock()
    g._graph = fake
    assert g.get_graph() is fake
    g._graph = None  # cleanup
