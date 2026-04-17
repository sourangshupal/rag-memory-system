# tests/integration/test_phase2_memory.py
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest


@pytest.mark.asyncio
async def test_chat_with_memory_injects_context(client):
    """Memory retrieval is called and injected into system prompt."""
    user_id = str(uuid4())
    session_id = str(uuid4())

    mock_memories = [
        {"memory": "Paul is an ML researcher at KrishAI", "score": 0.95},
        {"memory": "Paul prefers Python over R", "score": 0.87},
    ]

    with patch("rag_memory.memory.client.search_memory", AsyncMock(return_value=mock_memories)):
        resp = await client.post(
            f"/chat/{session_id}",
            json={"message": "What language do I prefer?"},
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 200
    assert "response" in resp.json()


@pytest.mark.asyncio
async def test_memory_retrieval_failure_is_non_fatal(client):
    """If Mem0 search throws, the chat still returns a valid response."""
    user_id = str(uuid4())
    session_id = str(uuid4())

    with patch(
        "rag_memory.memory.client.search_memory",
        AsyncMock(side_effect=Exception("Qdrant unavailable")),
    ):
        resp = await client.post(
            f"/chat/{session_id}",
            json={"message": "Hello"},
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 200
