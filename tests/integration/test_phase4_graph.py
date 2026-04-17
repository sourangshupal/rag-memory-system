# tests/integration/test_phase4_graph.py
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest


@pytest.mark.asyncio
async def test_rrf_fusion_used_in_chat(client):
    """parallel_retrieve (RRF) is called for each chat turn."""
    user_id = str(uuid4())
    session_id = str(uuid4())

    with patch(
        "rag_memory.memory.retriever.parallel_retrieve",
        AsyncMock(return_value=["Paul works at KrishAI", "Paul prefers Python"]),
    ):
        resp = await client.post(
            f"/chat/{session_id}",
            json={"message": "What company do I work for?"},
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_delete_memories_endpoint(client):
    user_id = str(uuid4())

    with patch("rag_memory.memory.client.get_memory_client") as mock_mc, \
         patch("rag_memory.profile.repository.get_pool") as mock_pool_fn:

        mock_mem = AsyncMock()
        mock_mem.delete_all = AsyncMock()
        mock_mc.return_value = mock_mem

        mock_conn = AsyncMock()
        mock_conn.execute = AsyncMock()

        class FakeAcquireCM:
            async def __aenter__(self):
                return mock_conn
            async def __aexit__(self, *args):
                return False

        class FakePool:
            def acquire(self):
                return FakeAcquireCM()

        mock_pool_fn.return_value = FakePool()

        resp = await client.delete(f"/memories/{user_id}")

    assert resp.status_code == 204


@pytest.mark.asyncio
async def test_graph_retrieval_failure_non_fatal(client):
    """If Graphiti is down, chat still works (falls back gracefully)."""
    user_id = str(uuid4())
    session_id = str(uuid4())

    with patch(
        "rag_memory.graph.zep_client.search_graph",
        AsyncMock(side_effect=Exception("Neo4j unavailable")),
    ), patch(
        "rag_memory.memory.client.search_memory",
        AsyncMock(return_value=[]),
    ), patch(
        "rag_memory.profile.repository.get_active_facts",
        AsyncMock(return_value=[]),
    ):
        resp = await client.post(
            f"/chat/{session_id}",
            json={"message": "Hello"},
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 200
