# src/rag_memory/api/schemas.py
from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field


class CreateUserRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    email: str = Field(..., min_length=3, max_length=300)


class CreateUserResponse(BaseModel):
    user_id: UUID


class CreateSessionRequest(BaseModel):
    user_id: UUID


class CreateSessionResponse(BaseModel):
    session_id: UUID


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10_000)


class ChatResponse(BaseModel):
    response: str
    session_id: UUID
    turn_count: int


class MemoryItem(BaseModel):
    memory_id: UUID
    content: str
    memory_type: str
    importance_score: float


class MemoryListResponse(BaseModel):
    user_id: UUID
    memories: list[MemoryItem]


class HealthResponse(BaseModel):
    status: str
