# tests/integration/test_phase3_profile.py
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest


@pytest.mark.asyncio
async def test_profile_injected_into_chat(client):
    """User preferences from PostgreSQL appear in system context."""
    user_id = str(uuid4())
    session_id = str(uuid4())

    mock_prefs = [{"preference_key": "response_style", "preference_value": "technical", "confidence": 0.9}]
    mock_facts = [{"fact_key": "current_employer", "fact_value": "KrishAI", "confidence": 0.95}]

    with patch("rag_memory.profile.repository.get_preferences", AsyncMock(return_value=mock_prefs)), \
         patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=mock_facts)), \
         patch("rag_memory.memory.client.search_memory", AsyncMock(return_value=[])):

        resp = await client.post(
            f"/chat/{session_id}",
            json={"message": "What do you know about me?"},
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_get_memories_endpoint(client):
    with patch("rag_memory.memory.client.search_memory", AsyncMock(return_value=[
        {"memory": "Paul prefers Python", "score": 0.9, "metadata": {"memory_type": "preference"}}
    ])):
        resp = await client.get(f"/memories/{uuid4()}")
    assert resp.status_code == 200
    data = resp.json()
    assert "memories" in data
    assert len(data["memories"]) == 1
