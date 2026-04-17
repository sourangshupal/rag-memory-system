# src/rag_memory/api/routes.py
from __future__ import annotations

import json
import logging
from uuid import UUID, uuid4

import redis.asyncio as aioredis
from fastapi import APIRouter, Header, Request
from langchain_core.messages import HumanMessage

from rag_memory.api.schemas import (
    ChatRequest,
    ChatResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    CreateUserRequest,
    CreateUserResponse,
    HealthResponse,
    MemoryItem,
    MemoryListResponse,
)
from rag_memory.chat.graph import get_graph
from rag_memory.config import get_settings
from rag_memory.summarization.incremental import should_summarize

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post("/users", response_model=CreateUserResponse, status_code=201)
async def create_user(body: CreateUserRequest, request: Request) -> CreateUserResponse:
    from rag_memory.profile.repository import get_pool
    user_id = uuid4()
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO users (user_id, name, email) VALUES ($1, $2, $3) "
            "ON CONFLICT (email) DO NOTHING",
            str(user_id), body.name, body.email,
        )
    return CreateUserResponse(user_id=user_id)


@router.post("/sessions", response_model=CreateSessionResponse, status_code=201)
async def create_session(
    body: CreateSessionRequest,
    request: Request,
) -> CreateSessionResponse:
    session_id = uuid4()
    settings = get_settings()
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    try:
        key = f"session:{body.user_id}:{session_id}"
        await r.setex(key, settings.session_ttl_seconds, json.dumps([]))
    finally:
        await r.aclose()
    return CreateSessionResponse(session_id=session_id)


@router.delete("/sessions/{session_id}", status_code=204)
async def end_session(
    session_id: UUID,
    x_user_id: UUID = Header(...),
) -> None:
    """End a session and trigger async writeback."""
    settings = get_settings()
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    try:
        key = f"session:{x_user_id}:{session_id}"
        raw = await r.get(key)
        await r.delete(key)
    finally:
        await r.aclose()

    turns = json.loads(raw) if raw else []
    if turns:
        from rag_memory.memory.writeback import process_session_end
        process_session_end.delay(
            user_id=str(x_user_id),
            session_id=str(session_id),
            turns=turns,
        )


@router.post("/chat/{session_id}", response_model=ChatResponse)
async def chat(
    session_id: UUID,
    body: ChatRequest,
    x_user_id: UUID = Header(...),
) -> ChatResponse:
    graph = get_graph()
    config = {"configurable": {"thread_id": str(session_id)}}

    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content=body.message)],
            "user_id": str(x_user_id),
            "session_id": str(session_id),
            "retrieved_memories": [],
            "turn_count": 0,
        },
        config=config,
    )

    ai_message = result["messages"][-1]

    # Dispatch incremental summarization every N turns (non-blocking)
    turn_count = result.get("turn_count", 1)
    if should_summarize(turn_count, get_settings().summarization_interval):
        from rag_memory.memory.writeback import run_incremental_summary

        run_incremental_summary.delay(
            session_id=str(session_id),
            new_turns=[
                {"role": "user", "content": body.message},
                {"role": "assistant", "content": ai_message.content},
            ],
        )

    return ChatResponse(
        response=ai_message.content,
        session_id=session_id,
        turn_count=result.get("turn_count", 1),
    )


@router.get("/memories/{user_id}", response_model=MemoryListResponse)
async def list_memories(user_id: UUID) -> MemoryListResponse:
    from rag_memory.memory.client import search_memory
    raw = await search_memory(query="", user_id=str(user_id), top_k=50)
    items = [
        MemoryItem(
            memory_id=uuid4(),
            content=m.get("memory", m.get("text", "")),
            memory_type=m.get("metadata", {}).get("memory_type", "general"),
            importance_score=m.get("score", 0.5),
        )
        for m in raw
    ]
    return MemoryListResponse(user_id=user_id, memories=items)


@router.delete("/memories/{user_id}", status_code=204)
async def delete_all_memories(user_id: UUID) -> None:
    """Right-to-forget: cascade delete all user data across all stores."""
    from rag_memory.memory.client import get_memory_client
    from rag_memory.profile.repository import get_pool

    # 1. Delete from Mem0 (Qdrant)
    try:
        mem_client = get_memory_client()
        await mem_client.delete_all(user_id=str(user_id))
    except Exception as exc:
        logger.warning("Mem0 delete failed: %s", exc)

    # 2. Delete from PostgreSQL
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM user_preferences WHERE user_id = $1", str(user_id)
            )
            await conn.execute(
                "DELETE FROM user_facts WHERE user_id = $1", str(user_id)
            )
            await conn.execute(
                "DELETE FROM session_metadata WHERE user_id = $1", str(user_id)
            )
            await conn.execute(
                "DELETE FROM users WHERE user_id = $1", str(user_id)
            )
    except Exception as exc:
        logger.warning("PostgreSQL delete failed: %s", exc)

    logger.info("All memories deleted for user %s", user_id)
