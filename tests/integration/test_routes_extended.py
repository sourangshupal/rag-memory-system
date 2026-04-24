# tests/integration/test_routes_extended.py
from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest


# ── DELETE /sessions/{session_id} ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_end_session_triggers_writeback_when_turns_exist(client, mock_redis):
    session_id = str(uuid4())
    user_id = str(uuid4())
    turns = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    mock_redis.get = AsyncMock(return_value=json.dumps(turns))

    mock_task = MagicMock()
    mock_task.delay = MagicMock()

    # process_session_end is imported inside the route via local import — patch at source
    with patch("rag_memory.memory.writeback.process_session_end", mock_task):
        resp = await client.delete(
            f"/sessions/{session_id}",
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 204
    mock_redis.delete.assert_awaited_once()
    mock_task.delay.assert_called_once_with(
        user_id=user_id,
        session_id=session_id,
        turns=turns,
    )


@pytest.mark.asyncio
async def test_end_session_no_writeback_when_session_not_found(client, mock_redis):
    mock_redis.get = AsyncMock(return_value=None)
    mock_task = MagicMock()
    mock_task.delay = MagicMock()

    with patch("rag_memory.memory.writeback.process_session_end", mock_task):
        resp = await client.delete(
            f"/sessions/{uuid4()}",
            headers={"x-user-id": str(uuid4())},
        )

    assert resp.status_code == 204
    mock_task.delay.assert_not_called()


@pytest.mark.asyncio
async def test_end_session_no_writeback_when_turns_list_empty(client, mock_redis):
    mock_redis.get = AsyncMock(return_value=json.dumps([]))
    mock_task = MagicMock()
    mock_task.delay = MagicMock()

    with patch("rag_memory.memory.writeback.process_session_end", mock_task):
        resp = await client.delete(
            f"/sessions/{uuid4()}",
            headers={"x-user-id": str(uuid4())},
        )

    assert resp.status_code == 204
    mock_task.delay.assert_not_called()


# ── chat: incremental summarization dispatch ─────────────────────────────────

@pytest.mark.asyncio
async def test_chat_dispatches_incremental_summary_at_interval(client, mock_graph):
    """When turn_count % summarization_interval == 0, run_incremental_summary.delay fires."""
    fake_result = {
        "messages": [MagicMock(content="response")],
        "user_id": "u",
        "session_id": "s",
        "retrieved_memories": [],
        "turn_count": 5,  # matches default summarization_interval=5
    }
    mock_graph.return_value = fake_result

    mock_summary_task = MagicMock()
    mock_summary_task.delay = MagicMock()

    with patch("rag_memory.memory.writeback.run_incremental_summary", mock_summary_task):
        resp = await client.post(
            f"/chat/{uuid4()}",
            json={"message": "hello"},
            headers={"x-user-id": str(uuid4())},
        )

    assert resp.status_code == 200
    mock_summary_task.delay.assert_called_once()


# ── DELETE /memories/{user_id} error paths ───────────────────────────────────

@pytest.mark.asyncio
async def test_delete_memories_continues_when_mem0_fails(client):
    mock_mem_client = MagicMock()
    mock_mem_client.delete_all = AsyncMock(side_effect=RuntimeError("qdrant down"))

    with patch("rag_memory.memory.client.get_memory_client", return_value=mock_mem_client):
        resp = await client.delete(f"/memories/{uuid4()}")

    assert resp.status_code == 204


@pytest.mark.asyncio
async def test_delete_memories_continues_when_pg_fails(client):
    mock_mem_client = MagicMock()
    mock_mem_client.delete_all = AsyncMock()

    failing_conn = AsyncMock()
    failing_conn.execute = AsyncMock(side_effect=RuntimeError("pg down"))
    failing_conn.__aenter__ = AsyncMock(return_value=failing_conn)
    failing_conn.__aexit__ = AsyncMock(return_value=False)
    failing_pool = MagicMock()
    failing_pool.acquire = MagicMock(return_value=failing_conn)

    with (
        patch("rag_memory.memory.client.get_memory_client", return_value=mock_mem_client),
        patch("rag_memory.profile.repository.get_pool", return_value=failing_pool),
    ):
        resp = await client.delete(f"/memories/{uuid4()}")

    assert resp.status_code == 204
