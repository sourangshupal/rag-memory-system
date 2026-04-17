# RAG Chat Application — Design Spec

**Date:** 2026-04-17
**Author:** Paul (KrishAI Technologies)
**Status:** Approved

---

## Context

This spec translates the existing `rag_memory_system_plan.md` (multi-tier RAG memory architecture) into a concrete, buildable implementation. The goal is a production-ready RAG-based chat application with three-tier memory (short-term, long-term vector, temporal knowledge graph), exposed as a headless FastAPI REST API.

The plan document describes the architecture in detail. This spec records the specific technology choices made for this implementation and the phased delivery plan.

---

## Technology Choices

| Concern | Choice | Rationale |
|---------|--------|-----------|
| Interface | FastAPI headless REST API | No UI needed; clean API for external integration |
| Vector store | Qdrant (local Docker dev, Qdrant Cloud prod) | Canonical stack; matches CLAUDE.md |
| Memory SDK | Mem0 OSS v1.0.11 | Wraps Qdrant + Zep; clean add/search API |
| Knowledge graph | Zep Graphiti via `graphiti-core` (self-hosted) | Temporal entity tracking; `graphiti-core` is the OSS SDK (not `zep-python` which is cloud-only) |
| LLM (chat + async) | gpt-4o-mini | Cost-effective; sufficient for RAG + summarization |
| Embedding model | text-embedding-3-large (3072 dims) | Canonical; high quality for conversational text |
| Session store | Redis (local Docker dev, Upstash prod) | Sub-ms latency, TTL-gated sessions |
| Relational store | PostgreSQL + asyncpg | User profiles, preferences, facts, session metadata |
| Orchestration | LangGraph StateGraph (v1.1.0) | Native checkpointing, background tasks, state graph |
| LG checkpointer | langgraph-checkpoint-postgres | PostgreSQL-backed agent state persistence |
| Async queue | Celery + Redis broker | Write-back and summarization off the critical path |
| Evaluation | RAGAS only | Standard RAG metrics; faithful, relevant, precise |
| Package manager | uv | Canonical per CLAUDE.md |

---

## Package Versions (pinned, April 2026)

```toml
# [project.dependencies]
openai = ">=2.32.0"
langchain = ">=1.2.10"
langchain-openai = ">=1.1.10"
langchain-community = ">=0.4.1"
langchain-qdrant = ">=1.1.0"
langgraph = ">=1.1.0"
langgraph-checkpoint-postgres = ">=2.0.0"
qdrant-client = ">=1.17.0"
mem0ai = ">=1.0.11"
graphiti-core = ">=0.3.0"          # Zep's self-hosted temporal graph SDK
langchain-core = ">=0.3.0"
pydantic = ">=2.12.0"
pydantic-settings = ">=2.8.0"
fastapi = ">=0.120.0"
uvicorn = {version = ">=0.34.0", extras = ["standard"]}
redis = ">=5.0.0"
celery = ">=5.4.0"
asyncpg = ">=0.30.0"
tenacity = ">=9.0.0"
tiktoken = ">=0.9.0"
httpx = ">=0.28.0"
rich = ">=14.0.0"
python-dotenv = ">=1.0.0"
ragas = ">=0.4.3"

# [project.optional-dependencies.dev]
pytest = ">=8.4.0"
pytest-asyncio = ">=0.25.0"
ruff = ">=0.11.0"
mypy = ">=1.15.0"
```

---

## Project Structure

```
rag-memory-system/
├── pyproject.toml
├── .python-version              ← "3.12"
├── .env.example
├── docker-compose.yml           ← Qdrant + Redis + PostgreSQL
├── Dockerfile
│
├── src/
│   └── rag_memory/
│       ├── config.py            ← pydantic-settings BaseSettings
│       ├── main.py              ← FastAPI app factory + lifespan
│       │
│       ├── memory/
│       │   ├── client.py        ← Mem0 client (Qdrant + Zep config)
│       │   ├── retriever.py     ← retrieval fusion: RRF + recency decay
│       │   ├── assembler.py     ← context assembly + token budgeting
│       │   └── writeback.py     ← Celery tasks for async write-back
│       │
│       ├── summarization/
│       │   ├── incremental.py   ← rolling N-turn summarizer (Redis-backed)
│       │   ├── session.py       ← session-end LLM extraction (structured JSON)
│       │   └── profile.py       ← weekly user-level roll-up batch job
│       │
│       ├── graph/
│       │   └── zep_client.py    ← Zep Graphiti: entity extract + graph upsert
│       │
│       ├── chat/
│       │   ├── graph.py         ← LangGraph StateGraph definition
│       │   ├── state.py         ← AgentState TypedDict
│       │   └── nodes.py         ← retrieve_node, generate_node, writeback_node
│       │
│       ├── profile/
│       │   ├── models.py        ← asyncpg table definitions
│       │   └── repository.py    ← DB read/write operations
│       │
│       ├── evaluation/
│       │   └── ragas_eval.py    ← RAGAS pipeline runner
│       │
│       └── api/
│           ├── routes.py        ← all FastAPI route handlers
│           └── schemas.py       ← Pydantic request/response models
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   └── integration/
│
└── scripts/
    ├── ingest.py
    └── evaluate.py
```

---

## Per-Turn Data Flow

```
POST /chat/{session_id}
        │
1. Resolve user_id from X-User-ID header
        │
2. Load sliding window buffer from Redis
   key: session:{user_id}:{session_id}  TTL: 3600s
        │
3. Query Classifier (gpt-4o-mini)
   → query_type | temporal_scope | entity_targets
        │
4. Parallel Retrieval
   ├── Mem0 vector search     (Qdrant, top-10, filter user_id)
   ├── Zep graph traversal    (entity overlap)
   └── PostgreSQL fact lookup (exact preference/fact match)
        │
5. Retrieval Fusion
   RRF(k=60) + recency decay exp(-0.01 * days_old)
   → ranked top-K memory chunks
        │
6. Context Assembly (token budget)
   [system | user_profile | long-term_memories
    | sliding_window | current_message]
        │
7. LangGraph node → gpt-4o-mini → response
        │
        ├── Return response (sync, non-blocking)
        │
        └── Celery write-back (async, off critical path)
               ├── append turn to Redis buffer
               ├── every 5 turns: incremental summary
               └── on session_end:
                     session summary + entity extraction
                     + graph upsert + Mem0 add() + PostgreSQL update
```

---

## REST API Surface

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/users` | Create user → `user_id` |
| `POST` | `/sessions` | Start session → `session_id` |
| `DELETE` | `/sessions/{session_id}` | End session → trigger Tier 3 pipeline |
| `POST` | `/chat/{session_id}` | Send message → response |
| `GET` | `/memories/{user_id}` | List stored memories (debug) |
| `DELETE` | `/memories/{user_id}` | Right-to-forget cascade delete |
| `GET` | `/health` | Health check |

Auth: `X-User-ID` header (UUID). No JWT in initial build.

---

## Token Budget Per Request

| Slot | Content | Budget |
|------|---------|--------|
| System prompt | Base instructions | 500 tokens |
| User profile | Preferences + summary | 300 tokens |
| Long-term memories | RRF top-K chunks | 1000 tokens |
| Sliding window | Last 20 turns | 2000 tokens |
| Current message | User query | 500 tokens |
| Response reservation | gpt-4o-mini output | 1000 tokens |

---

## Phased Delivery Plan

### Phase 1 — Scaffold + Short-Term Memory
**Scope:** Everything needed for a coherent, session-persistent chat experience with no long-term memory.

- uv project init, pyproject.toml with all pinned deps
- pydantic-settings config (`config.py`)
- Docker Compose: Qdrant, Redis, PostgreSQL
- FastAPI app factory + lifespan + `/health`
- LangGraph StateGraph skeleton (`chat/graph.py`, `chat/state.py`, `chat/nodes.py`)
- langgraph-checkpoint-postgres wired up
- Redis session store: sliding window deque (maxlen=20)
- `/users`, `/sessions`, `/chat/{session_id}` endpoints
- Unit tests: session buffer append/pop, config loading

**Commit:** `feat: phase 1 — scaffold, short-term memory, LangGraph + FastAPI`

**Success:** `POST /chat` returns coherent responses across 20 turns; session survives server restart via PG checkpointer.

---

### Phase 2 — Long-Term Vector Memory
**Scope:** Cross-session recall via semantic search.

- Mem0 client setup (`memory/client.py`): Qdrant backend config
- Qdrant collection creation: `user_memories` with HNSW index
- Celery + Redis broker setup (`memory/writeback.py`)
- Session-end summarization (`summarization/session.py`): structured JSON extraction
- Mem0 `add()` call on session end
- Mem0 `search()` at retrieval time, injected into context assembler
- `memory/assembler.py`: token budget enforcement
- Integration test: fact mentioned in session 1 recalled in session 2

**Commit:** `feat: phase 2 — long-term vector memory via Mem0 + Qdrant`

**Success:** assistant correctly recalls topics from previous sessions.

---

### Phase 3 — Relational Profile Store
**Scope:** Precise, structured user profile and preference injection.

- `profile/models.py`: `users`, `user_preferences`, `user_facts`, `session_metadata` tables
- asyncpg connection pool in FastAPI lifespan
- Entity + fact extraction on session end (`graph/zep_client.py` NER pass)
- `profile/repository.py`: upsert preferences, facts; supersede stale facts
- User profile block injected into system prompt each session
- `/memories/{user_id}` GET endpoint
- Unit tests: fact supersession, preference upsert idempotency

**Commit:** `feat: phase 3 — relational profile store + entity extraction`

**Success:** assistant applies preferences (e.g. response style) without being reminded.

---

### Phase 4 — Temporal Knowledge Graph + RRF Fusion
**Scope:** Temporal entity reasoning + full retrieval fusion.

- Zep Graphiti Docker service added to docker-compose.yml
- `graph/zep_client.py`: full graph upsert (entity nodes, timestamped edges)
- Temporal conflict resolution (confidence-weighted supersession)
- Graph traversal wired into parallel retrieval step
- `memory/retriever.py`: full RRF(k=60) + recency decay across all 3 sources
- Query classifier LLM call routes retrieval strategy
- `DELETE /memories/{user_id}` right-to-forget endpoint (cascade Qdrant + Zep + PG)
- Integration test: fact update ("I changed jobs") handled correctly

**Commit:** `feat: phase 4 — Zep Graphiti graph memory + RRF retrieval fusion`

**Success:** assistant correctly handles fact updates and reasons about temporal order.

---

### Phase 5 — Production Hardening + Evaluation
**Scope:** Memory hygiene, decay, evaluation suite, production Docker config.

- Rolling incremental summarization every 5 turns (`summarization/incremental.py`)
- Weekly user-level roll-up batch job (`summarization/profile.py`, Celery beat)
- Importance score decay (Celery periodic task: `last_accessed_at` update)
- `evaluation/ragas_eval.py`: faithfulness, answer_relevancy, context_precision, context_recall
- `scripts/evaluate.py`: runner against golden test set
- Dockerfile + docker-compose production hardening (healthchecks, restart policies)
- README quickstart
- Full integration test run

**Commit:** `feat: phase 5 — incremental summarization, memory decay, RAGAS eval`

**Success:** memory quality stable with session count; LongMemEval target >0.7; RAGAS faithfulness >0.7.

---

## Verification Plan

After each phase:
1. `docker compose up -d` → all services healthy
2. Run `pytest tests/` → all tests pass
3. `POST /chat/{session_id}` with test messages → correct response
4. Phase-specific integration test (described per phase above)

After Phase 5:
- Run `python scripts/evaluate.py` → RAGAS scores printed
- Manually test right-to-forget: delete user → all stores empty
- Verify cross-user data isolation: two users, query each other's facts → zero results

---

## Key Invariants

1. Every retrieval call filters by `user_id` — no exceptions.
2. All LLM write-back operations are async (Celery) — never block the response.
3. Secrets via pydantic `SecretStr`, never logged or printed.
4. Use `AsyncQdrantClient` everywhere — never sync client in FastAPI paths.
5. `uv pip install` only — never bare `pip`.
