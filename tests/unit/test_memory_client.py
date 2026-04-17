# tests/unit/test_memory_client.py
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_get_memory_client_returns_instance(mock_env):
    with patch("rag_memory.memory.client.AsyncMemory") as MockMemory:
        mock_instance = MagicMock()
        MockMemory.from_config.return_value = mock_instance

        import rag_memory.memory.client as mc
        mc._memory_client = None

        from rag_memory.memory.client import get_memory_client
        client = get_memory_client()
        assert client is not None
        mc._memory_client = None


@pytest.mark.asyncio
async def test_search_memory_returns_list(mock_env):
    mock_results = {"results": [{"memory": "Paul prefers Python", "score": 0.9}]}

    with patch("rag_memory.memory.client.AsyncMemory") as MockMemory:
        mock_instance = AsyncMock()
        mock_instance.search = AsyncMock(return_value=mock_results)
        MockMemory.from_config.return_value = mock_instance

        from rag_memory.memory.client import search_memory
        results = await search_memory(
            query="programming language",
            user_id="user-abc",
            top_k=5,
            memory_client=mock_instance,
        )

    assert len(results) == 1
    assert results[0]["memory"] == "Paul prefers Python"


@pytest.mark.asyncio
async def test_add_memory_calls_add(mock_env):
    mock_result = {"results": [{"id": "mem-1"}]}

    with patch("rag_memory.memory.client.AsyncMemory") as MockMemory:
        mock_instance = AsyncMock()
        mock_instance.add = AsyncMock(return_value=mock_result)
        MockMemory.from_config.return_value = mock_instance

        from rag_memory.memory.client import add_memory
        result = await add_memory(
            messages=[{"role": "user", "content": "I work at KrishAI"}],
            user_id="user-abc",
            memory_client=mock_instance,
        )

    assert result is not None
    mock_instance.add.assert_called_once()
