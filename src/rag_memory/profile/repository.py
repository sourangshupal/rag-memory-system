from __future__ import annotations

import logging
from typing import Any

import asyncpg

logger = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None


def get_pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("DB pool not initialized — call init_pool() first")
    return _pool


async def init_pool(database_url: str) -> asyncpg.Pool:
    global _pool
    _pool = await asyncpg.create_pool(database_url, min_size=2, max_size=10)
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool:
        await _pool.close()
        _pool = None


async def upsert_preference(
    user_id: str,
    key: str,
    value: str,
    confidence: float,
    session_id: str,
) -> None:
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO user_preferences
                (user_id, preference_key, preference_value, confidence, source_session_id)
            VALUES ($1, $2, $3, $4, $5::uuid)
            ON CONFLICT (user_id, preference_key)
            DO UPDATE SET
                preference_value = EXCLUDED.preference_value,
                confidence = EXCLUDED.confidence,
                source_session_id = EXCLUDED.source_session_id,
                updated_at = NOW()
            WHERE EXCLUDED.confidence >= user_preferences.confidence
            """,
            user_id, key, value, confidence, session_id,
        )


async def get_preferences(user_id: str) -> list[dict[str, Any]]:
    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT preference_key, preference_value, confidence "
            "FROM user_preferences WHERE user_id = $1 ORDER BY confidence DESC",
            user_id,
        )
    return [dict(r) for r in rows]


async def upsert_fact(
    user_id: str,
    key: str,
    value: str,
    confidence: float,
    session_id: str,
) -> None:
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE user_facts
            SET superseded_at = NOW()
            WHERE user_id = $1 AND fact_key = $2 AND superseded_at IS NULL
            """,
            user_id, key,
        )
        await conn.execute(
            """
            INSERT INTO user_facts
                (user_id, fact_key, fact_value, confidence, source_session_id)
            VALUES ($1, $2, $3, $4, $5::uuid)
            """,
            user_id, key, value, confidence, session_id,
        )


async def get_active_facts(user_id: str) -> list[dict[str, Any]]:
    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT fact_key, fact_value, confidence FROM user_facts "
            "WHERE user_id = $1 AND superseded_at IS NULL ORDER BY confidence DESC",
            user_id,
        )
    return [dict(r) for r in rows]
