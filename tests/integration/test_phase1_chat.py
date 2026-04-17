# tests/integration/test_phase1_chat.py
from uuid import uuid4

import pytest


@pytest.mark.asyncio
async def test_health_endpoint(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_create_user(client):
    resp = await client.post("/users", json={"name": "Paul", "email": "paul@test.com"})
    assert resp.status_code == 201
    data = resp.json()
    assert "user_id" in data


@pytest.mark.asyncio
async def test_create_session(client):
    user_id = str(uuid4())
    resp = await client.post("/sessions", json={"user_id": user_id})
    assert resp.status_code == 201
    assert "session_id" in resp.json()


@pytest.mark.asyncio
async def test_chat_returns_response(client):
    user_id = str(uuid4())
    session_id = str(uuid4())
    resp = await client.post(
        f"/chat/{session_id}",
        json={"message": "Hello, what is RAG?"},
        headers={"x-user-id": user_id},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "response" in data
    assert len(data["response"]) > 0
    assert data["turn_count"] == 1


@pytest.mark.asyncio
async def test_chat_rejects_empty_message(client):
    resp = await client.post(
        f"/chat/{uuid4()}",
        json={"message": ""},
        headers={"x-user-id": str(uuid4())},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_get_memories_empty(client):
    user_id = str(uuid4())
    resp = await client.get(f"/memories/{user_id}")
    assert resp.status_code == 200
    assert resp.json()["memories"] == []
