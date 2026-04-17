from __future__ import annotations

import asyncpg

CREATE_USERS_TABLE = """
CREATE TABLE IF NOT EXISTS users (
    user_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT NOT NULL,
    email       TEXT NOT NULL UNIQUE,
    timezone    TEXT DEFAULT 'UTC',
    preferred_language TEXT DEFAULT 'en',
    profile_summary TEXT DEFAULT '',
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    updated_at  TIMESTAMPTZ DEFAULT NOW()
);
"""

CREATE_USER_PREFERENCES_TABLE = """
CREATE TABLE IF NOT EXISTS user_preferences (
    pref_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL,
    preference_key  TEXT NOT NULL,
    preference_value TEXT NOT NULL,
    confidence      FLOAT DEFAULT 0.5,
    source_session_id UUID,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (user_id, preference_key)
);
"""

CREATE_USER_FACTS_TABLE = """
CREATE TABLE IF NOT EXISTS user_facts (
    fact_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL,
    fact_key        TEXT NOT NULL,
    fact_value      TEXT NOT NULL,
    confidence      FLOAT DEFAULT 0.5,
    source_session_id UUID,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    superseded_at   TIMESTAMPTZ,
    superseded_by_fact_id UUID
);
"""

CREATE_SESSION_METADATA_TABLE = """
CREATE TABLE IF NOT EXISTS session_metadata (
    session_id  UUID PRIMARY KEY,
    user_id     UUID NOT NULL,
    start_time  TIMESTAMPTZ DEFAULT NOW(),
    end_time    TIMESTAMPTZ,
    turn_count  INT DEFAULT 0,
    status      TEXT DEFAULT 'active'
);
"""

ALL_TABLES = [
    CREATE_USERS_TABLE,
    CREATE_USER_PREFERENCES_TABLE,
    CREATE_USER_FACTS_TABLE,
    CREATE_SESSION_METADATA_TABLE,
]


async def run_migrations(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        for ddl in ALL_TABLES:
            await conn.execute(ddl)
