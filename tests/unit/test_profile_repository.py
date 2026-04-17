from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest


@pytest.mark.asyncio
async def test_upsert_preference_called_with_correct_args():
    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock()

    with patch("rag_memory.profile.repository.get_pool") as mock_pool_fn:
        mock_pool = MagicMock()
        mock_pool.acquire = MagicMock(
            return_value=MagicMock(
                __aenter__=AsyncMock(return_value=mock_conn),
                __aexit__=AsyncMock(return_value=False),
            )
        )
        mock_pool_fn.return_value = mock_pool

        from rag_memory.profile.repository import upsert_preference
        await upsert_preference(
            user_id=str(uuid4()),
            key="response_style",
            value="technical",
            confidence=0.9,
            session_id=str(uuid4()),
        )

    mock_conn.execute.assert_called_once()
    call_sql = mock_conn.execute.call_args[0][0]
    assert "user_preferences" in call_sql


@pytest.mark.asyncio
async def test_get_preferences_returns_list():
    mock_conn = AsyncMock()
    mock_conn.fetch = AsyncMock(return_value=[
        {"preference_key": "response_style", "preference_value": "technical", "confidence": 0.9}
    ])

    with patch("rag_memory.profile.repository.get_pool") as mock_pool_fn:
        mock_pool = MagicMock()
        mock_pool.acquire = MagicMock(
            return_value=MagicMock(
                __aenter__=AsyncMock(return_value=mock_conn),
                __aexit__=AsyncMock(return_value=False),
            )
        )
        mock_pool_fn.return_value = mock_pool

        from rag_memory.profile.repository import get_preferences
        prefs = await get_preferences(user_id=str(uuid4()))

    assert len(prefs) == 1
    assert prefs[0]["preference_key"] == "response_style"
