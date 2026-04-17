# tests/conftest.py
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient


@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    """Patch all required env vars for every test."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-for-tests")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/rag_memory_test",
    )
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/1")
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_PASSWORD", "password")


def _make_mock_pool():
    """Return a mock asyncpg pool that supports 'async with pool.acquire()'."""
    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock()
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)
    mock_pool = MagicMock()
    mock_pool.acquire = MagicMock(return_value=mock_conn)
    return mock_pool


@pytest.fixture
def mock_graph():
    """Patch LangGraph so tests don't need a real PG connection."""
    fake_result = {
        "messages": [MagicMock(content="Test response from mock LLM")],
        "user_id": "user-test",
        "session_id": "sess-test",
        "retrieved_memories": [],
        "turn_count": 1,
    }
    mock_ainvoke = AsyncMock(return_value=fake_result)
    mock_compiled = MagicMock()
    mock_compiled.ainvoke = mock_ainvoke

    with (
        patch("rag_memory.chat.graph.init_graph", AsyncMock()),
        patch("rag_memory.chat.graph.close_graph", AsyncMock()),
        patch("rag_memory.graph.zep_client.init_graph_store", AsyncMock()),
        patch("rag_memory.graph.zep_client.close_graph_store", AsyncMock()),
        patch("rag_memory.chat.graph.get_graph", return_value=mock_compiled),
        patch("rag_memory.api.routes.get_graph", return_value=mock_compiled),
        patch("rag_memory.profile.repository.init_pool", AsyncMock(return_value=MagicMock())),
        patch("rag_memory.profile.repository.close_pool", AsyncMock()),
        patch("rag_memory.profile.models.run_migrations", AsyncMock()),
        patch("rag_memory.profile.repository.get_pool", return_value=_make_mock_pool()),
        patch("rag_memory.memory.client.search_memory", AsyncMock(return_value=[])),
    ):
        yield mock_ainvoke


@pytest.fixture
def mock_redis():
    """Patch redis for tests that hit the session store."""
    mock_r = AsyncMock()
    mock_r.setex = AsyncMock(return_value=True)
    mock_r.get = AsyncMock(return_value=None)
    mock_r.delete = AsyncMock(return_value=1)
    mock_r.aclose = AsyncMock()
    with patch("rag_memory.api.routes.aioredis.from_url", return_value=mock_r):
        yield mock_r


@pytest_asyncio.fixture
async def client(mock_graph, mock_redis):
    import rag_memory.config as cfg
    cfg._settings = None
    from rag_memory.main import create_app
    app = create_app()
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac
