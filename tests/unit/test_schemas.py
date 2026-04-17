# tests/unit/test_schemas.py
from uuid import UUID
import pytest
from pydantic import ValidationError
from rag_memory.api.schemas import (
    ChatRequest,
    ChatResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    CreateUserRequest,
    CreateUserResponse,
    MemoryItem,
    MemoryListResponse,
    HealthResponse,
)


def test_chat_request_rejects_empty_message():
    with pytest.raises(ValidationError):
        ChatRequest(message="")


def test_chat_request_valid():
    req = ChatRequest(message="Hello, world!")
    assert req.message == "Hello, world!"


def test_create_user_response_has_uuid():
    from uuid import uuid4
    resp = CreateUserResponse(user_id=uuid4())
    assert isinstance(resp.user_id, UUID)


def test_memory_item_shape():
    from uuid import uuid4
    item = MemoryItem(
        memory_id=uuid4(),
        content="Paul prefers Python",
        memory_type="preference",
        importance_score=0.9,
    )
    assert item.memory_type == "preference"


def test_health_response():
    resp = HealthResponse(status="ok")
    assert resp.status == "ok"
