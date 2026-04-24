# tests/unit/test_repository_extended.py
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _make_mock_pool():
    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock()
    mock_conn.fetch = AsyncMock(return_value=[])
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)
    mock_pool = MagicMock()
    mock_pool.acquire = MagicMock(return_value=mock_conn)
    mock_pool.close = AsyncMock()
    return mock_pool, mock_conn


# ── pool lifecycle ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_init_pool_creates_asyncpg_pool():
    mock_pool = MagicMock()
    with patch("asyncpg.create_pool", AsyncMock(return_value=mock_pool)):
        import rag_memory.profile.repository as repo
        repo._pool = None
        result = await repo.init_pool("postgresql://localhost/test")
    assert result is mock_pool
    assert repo._pool is mock_pool


@pytest.mark.asyncio
async def test_close_pool_closes_and_nils():
    mock_pool, _ = _make_mock_pool()
    import rag_memory.profile.repository as repo
    repo._pool = mock_pool
    await repo.close_pool()
    mock_pool.close.assert_awaited_once()
    assert repo._pool is None


@pytest.mark.asyncio
async def test_close_pool_is_noop_when_none():
    import rag_memory.profile.repository as repo
    repo._pool = None
    await repo.close_pool()  # should not raise


def test_get_pool_raises_when_uninitialized():
    import rag_memory.profile.repository as repo
    repo._pool = None
    with pytest.raises(RuntimeError, match="DB pool not initialized"):
        repo.get_pool()


# ── upsert_fact ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_upsert_fact_executes_two_statements():
    mock_pool, mock_conn = _make_mock_pool()
    import rag_memory.profile.repository as repo
    repo._pool = mock_pool

    await repo.upsert_fact(
        user_id="u1",
        key="name",
        value="Paul",
        confidence=0.9,
        session_id="s1",
    )

    assert mock_conn.execute.await_count == 2


# ── get_active_facts ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_active_facts_returns_list_of_dicts():
    mock_pool, mock_conn = _make_mock_pool()
    mock_conn.fetch = AsyncMock(return_value=[
        {"fact_key": "name", "fact_value": "Paul", "confidence": 0.9},
    ])
    import rag_memory.profile.repository as repo
    repo._pool = mock_pool

    result = await repo.get_active_facts(user_id="u1")

    assert len(result) == 1
    assert result[0]["fact_key"] == "name"
    assert result[0]["fact_value"] == "Paul"


@pytest.mark.asyncio
async def test_get_active_facts_returns_empty_when_no_rows():
    mock_pool, mock_conn = _make_mock_pool()
    mock_conn.fetch = AsyncMock(return_value=[])
    import rag_memory.profile.repository as repo
    repo._pool = mock_pool

    result = await repo.get_active_facts(user_id="u-unknown")
    assert result == []
