# tests/unit/test_zep_client.py
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_add_episode_calls_graphiti():
    with patch("rag_memory.graph.zep_client.Graphiti") as MockGraphiti:
        mock_g = AsyncMock()
        mock_g.add_episode = AsyncMock(return_value=None)
        mock_g.build_indices_and_constraints = AsyncMock(return_value=None)
        MockGraphiti.return_value = mock_g

        import rag_memory.graph.zep_client as zc
        zc._graphiti_client = None
        with patch.object(zc, "_graphiti_client", mock_g):
            from rag_memory.graph.zep_client import add_episode
            await add_episode(
                name="session_123",
                body="Paul works at KrishAI as an ML researcher",
                reference_time=datetime.utcnow(),
                graph_client=mock_g,
            )

        mock_g.add_episode.assert_called_once()


@pytest.mark.asyncio
async def test_search_graph_returns_list():
    with patch("rag_memory.graph.zep_client.Graphiti") as MockGraphiti:
        mock_fact = MagicMock()
        mock_fact.fact = "Paul works at KrishAI"
        mock_g = AsyncMock()
        mock_g.search = AsyncMock(return_value=[mock_fact])
        MockGraphiti.return_value = mock_g

        from rag_memory.graph.zep_client import search_graph
        results = await search_graph(
            query="Where does Paul work?",
            num_results=5,
            graph_client=mock_g,
        )

    assert len(results) == 1
    assert results[0] == "Paul works at KrishAI"
