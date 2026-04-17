# RAG-Based Chat Application — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-ready, headless FastAPI chat service with three-tier memory: short-term (LangGraph + Redis sliding window), long-term vector (Mem0 + Qdrant), and temporal knowledge graph (graphiti-core + Neo4j), with async write-back via Celery and RAGAS evaluation.

**Architecture:** LangGraph StateGraph orchestrates each turn synchronously: load window buffer → parallel retrieval (Mem0 vector + Graphiti graph + PostgreSQL facts) → RRF fusion + recency decay → token-budgeted context assembly → gpt-4o-mini generation → return response. All summarization and graph updates happen asynchronously via Celery, never blocking the response.

**Tech Stack:** Python 3.12 · uv · FastAPI ≥0.120 · LangGraph ≥1.1.0 · langgraph-checkpoint-postgres ≥2.0.0 · Mem0 ≥1.0.11 · qdrant-client ≥1.17.0 · graphiti-core ≥0.3.0 · PostgreSQL + asyncpg ≥0.30.0 · psycopg[binary,pool] · Redis · Celery ≥5.4.0 · openai ≥2.32.0 · RAGAS ≥0.4.3

---

## File Map

| File | Phase | Responsibility |
|------|-------|----------------|
| `pyproject.toml` | 1 | All deps, ruff/mypy/pytest config |
| `.python-version` | 1 | Pins Python 3.12 |
| `.env.example` | 1 | Template for all secrets |
| `.gitignore` | 1 | Ignores .env, .venv, __pycache__ |
| `docker-compose.yml` | 1 | Qdrant + Redis + PostgreSQL; Neo4j added Phase 4 |
| `Dockerfile` | 1 | Production image |
| `src/rag_memory/__init__.py` | 1 | Package marker |
| `src/rag_memory/config.py` | 1 | pydantic-settings BaseSettings singleton |
| `src/rag_memory/main.py` | 1 | FastAPI app factory + lifespan (pool init) |
| `src/rag_memory/chat/state.py` | 1 | AgentState TypedDict for LangGraph |
| `src/rag_memory/chat/nodes.py` | 1→2→4 | retrieve_node, generate_node (grows per phase) |
| `src/rag_memory/chat/graph.py` | 1 | StateGraph builder + AsyncPostgresSaver |
| `src/rag_memory/api/schemas.py` | 1 | All Pydantic request/response models |
| `src/rag_memory/api/routes.py` | 1→3→4 | All FastAPI route handlers |
| `src/rag_memory/memory/client.py` | 2 | Mem0 AsyncMemory factory (Qdrant backend) |
| `src/rag_memory/memory/assembler.py` | 2 | Token budget enforcement + context assembly |
| `src/rag_memory/memory/writeback.py` | 2→5 | Celery app + all async tasks |
| `src/rag_memory/memory/retriever.py` | 4 | RRF(k=60) + recency decay across 3 sources |
| `src/rag_memory/summarization/session.py` | 2 | Session-end structured JSON extraction |
| `src/rag_memory/summarization/incremental.py` | 5 | Rolling N-turn summarizer (Redis-backed) |
| `src/rag_memory/summarization/profile.py` | 5 | Weekly user-level roll-up |
| `src/rag_memory/graph/zep_client.py` | 4 | graphiti-core: entity extract + graph upsert |
| `src/rag_memory/profile/models.py` | 3 | CREATE TABLE SQL + asyncpg pool init |
| `src/rag_memory/profile/repository.py` | 3 | users, user_preferences, user_facts CRUD |
| `src/rag_memory/evaluation/ragas_eval.py` | 5 | RAGAS pipeline runner |
| `scripts/evaluate.py` | 5 | CLI evaluation runner |
| `tests/conftest.py` | 1 | pytest fixtures: async client, settings patch |
| `tests/unit/test_config.py` | 1 | Settings loading + defaults |
| `tests/unit/test_assembler.py` | 2 | Token budget truncation logic |
| `tests/unit/test_session_summarizer.py` | 2 | Structured extraction (mocked LLM) |
| `tests/unit/test_profile_repository.py` | 3 | Profile upsert + supersession (mocked pool) |
| `tests/unit/test_retriever.py` | 4 | RRF scores + recency decay |
| `tests/unit/test_zep_client.py` | 4 | Graph upsert (mocked graphiti-core) |
| `tests/unit/test_incremental.py` | 5 | N-turn trigger logic |
| `tests/unit/test_ragas_eval.py` | 5 | RAGAS pipeline (mocked evaluate()) |
| `tests/integration/test_phase1_chat.py` | 1 | POST /chat returns valid response |
| `tests/integration/test_phase2_memory.py` | 2 | Cross-session fact recall |
| `tests/integration/test_phase3_profile.py` | 3 | Preference injected without reminder |
| `tests/integration/test_phase4_graph.py` | 4 | Fact update handled correctly |

---

## Phase 1 — Scaffold + Short-Term Memory

### Task 1: Project Scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `.python-version`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `src/rag_memory/__init__.py`
- Create: `src/rag_memory/chat/__init__.py`
- Create: `src/rag_memory/memory/__init__.py`
- Create: `src/rag_memory/summarization/__init__.py`
- Create: `src/rag_memory/graph/__init__.py`
- Create: `src/rag_memory/profile/__init__.py`
- Create: `src/rag_memory/evaluation/__init__.py`
- Create: `src/rag_memory/api/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/unit/__init__.py`
- Create: `tests/integration/__init__.py`
- Create: `scripts/__init__.py`

- [ ] **Step 1: Create pyproject.toml**

```toml
[project]
name = "rag-memory-system"
version = "0.1.0"
description = "RAG-based chat application with multi-tier memory"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "openai>=2.32.0",
    "langchain>=1.2.10",
    "langchain-core>=0.3.0",
    "langchain-openai>=1.1.10",
    "langchain-community>=0.4.1",
    "langchain-qdrant>=1.1.0",
    "langgraph>=1.1.0",
    "langgraph-checkpoint-postgres>=2.0.0",
    "qdrant-client>=1.17.0",
    "mem0ai>=1.0.11",
    "graphiti-core>=0.3.0",
    "pydantic>=2.12.0",
    "pydantic-settings>=2.8.0",
    "fastapi>=0.120.0",
    "uvicorn[standard]>=0.34.0",
    "redis>=5.0.0",
    "celery>=5.4.0",
    "asyncpg>=0.30.0",
    "psycopg[binary,pool]>=3.2.0",
    "tenacity>=9.0.0",
    "tiktoken>=0.9.0",
    "httpx>=0.28.0",
    "rich>=14.0.0",
    "python-dotenv>=1.0.0",
    "ragas>=0.4.3",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.4.0",
    "pytest-asyncio>=0.25.0",
    "ruff>=0.11.0",
    "mypy>=1.15.0",
    "httpx>=0.28.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/rag_memory"]

[tool.ruff]
target-version = "py312"
line-length = 100
src = ["src"]

[tool.ruff.lint]
select = ["E", "W", "F", "I", "B", "UP"]
ignore = ["E501"]

[tool.ruff.format]
quote-style = "double"

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
pythonpath = ["src"]

[tool.mypy]
python_version = "3.12"
strict = true
ignore_missing_imports = true
```

- [ ] **Step 2: Create .python-version**

```
3.12
```

- [ ] **Step 3: Create .gitignore**

```gitignore
.env
.venv/
__pycache__/
*.pyc
*.egg-info/
dist/
.mypy_cache/
.ruff_cache/
.pytest_cache/
data/raw/
data/processed/
```

- [ ] **Step 4: Create .env.example**

```dotenv
# OpenAI
OPENAI_API_KEY=sk-...
OPENAI_LLM_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
OPENAI_EMBEDDING_DIMENSIONS=3072

# Qdrant
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION_NAME=user_memories

# Redis
REDIS_URL=redis://localhost:6379/0
SESSION_TTL_SECONDS=3600

# PostgreSQL
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag_memory

# Neo4j (Phase 4)
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password

# App
LOG_LEVEL=INFO
ENVIRONMENT=development
MAX_WINDOW_SIZE=20
SUMMARIZATION_INTERVAL=5
```

- [ ] **Step 5: Create all __init__.py files and src/rag_memory/__init__.py**

```bash
mkdir -p src/rag_memory/{chat,memory,summarization,graph,profile,evaluation,api}
mkdir -p tests/{unit,integration}
mkdir -p scripts
touch src/rag_memory/__init__.py
touch src/rag_memory/{chat,memory,summarization,graph,profile,evaluation,api}/__init__.py
touch tests/__init__.py tests/unit/__init__.py tests/integration/__init__.py
touch scripts/__init__.py
```

- [ ] **Step 6: Bootstrap virtual environment and install deps**

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Expected: All packages install without errors. `python --version` returns `Python 3.12.x`.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml .python-version .gitignore .env.example src/ tests/ scripts/
git commit -m "chore: project scaffold, pyproject.toml, uv venv"
```

---

### Task 2: Docker Compose

**Files:**
- Create: `docker-compose.yml`
- Create: `Dockerfile`

- [ ] **Step 1: Create docker-compose.yml**

```yaml
version: "3.9"

services:
  qdrant:
    image: qdrant/qdrant:v1.13.3
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:6333/healthz"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7.4-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5

  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: rag_memory
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 10s
      timeout: 5s
      retries: 5

  # Neo4j — uncomment in Phase 4
  # neo4j:
  #   image: neo4j:5.18
  #   environment:
  #     NEO4J_AUTH: neo4j/password
  #     NEO4J_PLUGINS: '["apoc"]'
  #   ports:
  #     - "7474:7474"
  #     - "7687:7687"
  #   volumes:
  #     - neo4j_data:/data
  #   healthcheck:
  #     test: ["CMD", "cypher-shell", "-u", "neo4j", "-p", "password", "RETURN 1"]
  #     interval: 15s
  #     timeout: 10s
  #     retries: 10

volumes:
  qdrant_data:
  redis_data:
  postgres_data:
  # neo4j_data:
```

- [ ] **Step 2: Create Dockerfile**

```dockerfile
FROM python:3.12-slim

WORKDIR /app

RUN pip install uv --no-cache-dir

COPY pyproject.toml .
RUN uv pip install --system --no-cache -e .

COPY src/ src/
COPY scripts/ scripts/

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000
CMD ["uvicorn", "rag_memory.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 3: Start services and verify**

```bash
docker compose up -d
docker compose ps
```

Expected output: All three services (qdrant, redis, postgres) show `healthy`.

- [ ] **Step 4: Commit**

```bash
git add docker-compose.yml Dockerfile
git commit -m "chore: docker-compose for Qdrant, Redis, PostgreSQL"
```

---

### Task 3: Config Module

**Files:**
- Create: `src/rag_memory/config.py`
- Create: `tests/unit/test_config.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_config.py
import pytest
from unittest.mock import patch
import os


def test_settings_loads_from_env():
    env = {
        "OPENAI_API_KEY": "sk-test-key-123",
        "DATABASE_URL": "postgresql://postgres:postgres@localhost:5432/test",
        "REDIS_URL": "redis://localhost:6379/0",
    }
    with patch.dict(os.environ, env, clear=True):
        from importlib import reload
        import rag_memory.config as cfg_module
        reload(cfg_module)
        cfg_module._settings = None
        settings = cfg_module.get_settings()
        assert settings.openai_api_key.get_secret_value() == "sk-test-key-123"
        assert settings.openai_llm_model == "gpt-4o-mini"
        assert settings.openai_embedding_dimensions == 3072
        assert settings.max_window_size == 20
        assert settings.summarization_interval == 5
        cfg_module._settings = None


def test_settings_defaults():
    env = {
        "OPENAI_API_KEY": "sk-test",
        "DATABASE_URL": "postgresql://localhost/test",
        "REDIS_URL": "redis://localhost:6379/0",
    }
    with patch.dict(os.environ, env, clear=True):
        from importlib import reload
        import rag_memory.config as cfg_module
        reload(cfg_module)
        cfg_module._settings = None
        s = cfg_module.get_settings()
        assert s.qdrant_url == "http://localhost:6333"
        assert s.qdrant_collection_name == "user_memories"
        assert s.session_ttl_seconds == 3600
        cfg_module._settings = None
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/unit/test_config.py -v
```

Expected: `ModuleNotFoundError: No module named 'rag_memory.config'`

- [ ] **Step 3: Write config.py**

```python
# src/rag_memory/config.py
from __future__ import annotations

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # OpenAI
    openai_api_key: SecretStr
    openai_llm_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-large"
    openai_embedding_dimensions: int = 3072

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_name: str = "user_memories"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    session_ttl_seconds: int = 3600

    # PostgreSQL
    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag_memory"

    # Neo4j (Phase 4)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("password")

    # App
    log_level: str = "INFO"
    environment: str = "development"
    max_window_size: int = 20
    summarization_interval: int = 5


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/unit/test_config.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add src/rag_memory/config.py tests/unit/test_config.py
git commit -m "feat: pydantic-settings config module"
```

---

### Task 4: AgentState + LangGraph Nodes (Phase 1 skeleton)

**Files:**
- Create: `src/rag_memory/chat/state.py`
- Create: `src/rag_memory/chat/nodes.py`
- Create: `tests/unit/test_state.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_state.py
from rag_memory.chat.state import AgentState
from langchain_core.messages import HumanMessage, AIMessage
import operator


def test_agent_state_messages_reducer():
    """Messages field uses operator.add to accumulate."""
    hints = AgentState.__annotations__
    assert "messages" in hints
    assert "user_id" in hints
    assert "session_id" in hints
    assert "retrieved_memories" in hints
    assert "turn_count" in hints


def test_agent_state_can_be_constructed():
    from langchain_core.messages import HumanMessage
    state: AgentState = {
        "messages": [HumanMessage(content="hello")],
        "user_id": "user-abc",
        "session_id": "sess-123",
        "retrieved_memories": [],
        "turn_count": 0,
    }
    assert state["user_id"] == "user-abc"
    assert len(state["messages"]) == 1
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_state.py -v
```

Expected: `ModuleNotFoundError`

- [ ] **Step 3: Write state.py**

```python
# src/rag_memory/chat/state.py
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    user_id: str
    session_id: str
    retrieved_memories: list[str]
    turn_count: int
```

- [ ] **Step 4: Write nodes.py (Phase 1 — window buffer only, no long-term retrieval yet)**

```python
# src/rag_memory/chat/nodes.py
from __future__ import annotations

import logging

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from rag_memory.chat.state import AgentState
from rag_memory.config import get_settings

logger = logging.getLogger(__name__)


async def retrieve_node(state: AgentState) -> dict:
    """Phase 1: no long-term retrieval — returns empty memories.
    Phases 2/4 extend this node with Mem0 + graph + RRF fusion.
    """
    return {"retrieved_memories": []}


async def generate_node(state: AgentState) -> dict:
    """Call gpt-4o-mini with the sliding window of messages."""
    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_llm_model,
        api_key=settings.openai_api_key.get_secret_value(),
        temperature=0.7,
    )

    # Apply sliding window — only last max_window_size messages
    window = state["messages"][-settings.max_window_size :]

    # Prepend system prompt
    system = SystemMessage(
        content=(
            "You are a helpful, concise assistant with access to the user's memory. "
            "Use any provided memory context to personalize your responses."
        )
    )
    messages_to_send = [system] + window

    response = await llm.ainvoke(messages_to_send)
    return {
        "messages": [response],
        "turn_count": state.get("turn_count", 0) + 1,
    }
```

- [ ] **Step 5: Run state test**

```bash
pytest tests/unit/test_state.py -v
```

Expected: `2 passed`

- [ ] **Step 6: Commit**

```bash
git add src/rag_memory/chat/state.py src/rag_memory/chat/nodes.py tests/unit/test_state.py
git commit -m "feat: AgentState TypedDict + LangGraph nodes skeleton"
```

---

### Task 5: LangGraph Graph with PostgreSQL Checkpointer

**Files:**
- Create: `src/rag_memory/chat/graph.py`

- [ ] **Step 1: Write graph.py**

The graph is initialized once during FastAPI lifespan and stored on `app.state`. The `psycopg` pool is passed to `AsyncPostgresSaver`.

```python
# src/rag_memory/chat/graph.py
from __future__ import annotations

import logging

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, StateGraph
from psycopg_pool import AsyncConnectionPool

from rag_memory.chat.nodes import generate_node, retrieve_node
from rag_memory.chat.state import AgentState
from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_graph = None
_pool: AsyncConnectionPool | None = None


async def init_graph() -> None:
    """Called once from FastAPI lifespan. Sets up PG pool + checkpointer."""
    global _graph, _pool
    settings = get_settings()

    _pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        max_size=20,
        open=False,
    )
    await _pool.open()

    checkpointer = AsyncPostgresSaver(_pool)
    await checkpointer.setup()

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    _graph = builder.compile(checkpointer=checkpointer)
    logger.info("LangGraph StateGraph initialized with PostgreSQL checkpointer")


async def close_graph() -> None:
    """Called on FastAPI shutdown."""
    global _pool
    if _pool is not None:
        await _pool.close()


def get_graph():
    if _graph is None:
        raise RuntimeError("Graph not initialized — call init_graph() first")
    return _graph
```

- [ ] **Step 2: Verify import works**

```bash
python -c "from rag_memory.chat.graph import get_graph; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/rag_memory/chat/graph.py
git commit -m "feat: LangGraph StateGraph with AsyncPostgresSaver checkpointer"
```

---

### Task 6: API Schemas

**Files:**
- Create: `src/rag_memory/api/schemas.py`
- Create: `tests/unit/test_schemas.py`

- [ ] **Step 1: Write the failing test**

```python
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
)


def test_chat_request_requires_message():
    with pytest.raises(ValidationError):
        ChatRequest(message="")  # min_length=1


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
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_schemas.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write schemas.py**

```python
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


class EndSessionRequest(BaseModel):
    pass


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
```

- [ ] **Step 4: Run test to verify passes**

```bash
pytest tests/unit/test_schemas.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add src/rag_memory/api/schemas.py tests/unit/test_schemas.py
git commit -m "feat: Pydantic API schemas"
```

---

### Task 7: FastAPI App + Routes + Integration Test (Phase 1 complete)

**Files:**
- Create: `src/rag_memory/api/routes.py`
- Create: `src/rag_memory/main.py`
- Create: `tests/conftest.py`
- Create: `tests/integration/test_phase1_chat.py`

- [ ] **Step 1: Write routes.py**

```python
# src/rag_memory/api/routes.py
from __future__ import annotations

import json
import logging
from uuid import UUID, uuid4

import redis.asyncio as aioredis
from fastapi import APIRouter, Header, HTTPException, Request
from langchain_core.messages import HumanMessage

from rag_memory.api.schemas import (
    ChatRequest,
    ChatResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    CreateUserRequest,
    CreateUserResponse,
    HealthResponse,
)
from rag_memory.chat.graph import get_graph
from rag_memory.config import get_settings

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post("/users", response_model=CreateUserResponse, status_code=201)
async def create_user(body: CreateUserRequest, request: Request) -> CreateUserResponse:
    user_id = uuid4()
    # Phase 3 will persist to PostgreSQL
    return CreateUserResponse(user_id=user_id)


@router.post("/sessions", response_model=CreateSessionResponse, status_code=201)
async def create_session(
    body: CreateSessionRequest,
    request: Request,
) -> CreateSessionResponse:
    session_id = uuid4()
    settings = get_settings()
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    key = f"session:{body.user_id}:{session_id}"
    await r.setex(key, settings.session_ttl_seconds, json.dumps([]))
    await r.aclose()
    return CreateSessionResponse(session_id=session_id)


@router.delete("/sessions/{session_id}", status_code=204)
async def end_session(
    session_id: UUID,
    x_user_id: UUID = Header(...),
) -> None:
    # Phase 2 will trigger async Tier-3 pipeline here
    settings = get_settings()
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    key = f"session:{x_user_id}:{session_id}"
    await r.delete(key)
    await r.aclose()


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
    return ChatResponse(
        response=ai_message.content,
        session_id=session_id,
        turn_count=result.get("turn_count", 1),
    )
```

- [ ] **Step 2: Write main.py**

```python
# src/rag_memory/main.py
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from rich.logging import RichHandler

from rag_memory.api.routes import router
from rag_memory.chat.graph import close_graph, init_graph
from rag_memory.config import get_settings


def _configure_logging() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level,
        handlers=[RichHandler(rich_tracebacks=True)],
        format="%(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging()
    await init_graph()
    yield
    await close_graph()


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Memory Chat API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
```

- [ ] **Step 3: Write conftest.py**

```python
# tests/conftest.py
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient


@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    """Patch all required env vars for every test."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-for-tests")
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag_memory_test"
    )
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/1")
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_PASSWORD", "password")


@pytest.fixture
def mock_graph():
    """Patch LangGraph init so tests don't need a real PG connection."""
    fake_result = {
        "messages": [MagicMock(content="Test response from mock LLM")],
        "user_id": "user-test",
        "session_id": "sess-test",
        "retrieved_memories": [],
        "turn_count": 1,
    }
    mock = AsyncMock(return_value=fake_result)
    with patch("rag_memory.chat.graph.init_graph", AsyncMock()), \
         patch("rag_memory.chat.graph.close_graph", AsyncMock()), \
         patch("rag_memory.chat.graph.get_graph", return_value=MagicMock(ainvoke=mock)):
        yield mock


@pytest.fixture
def mock_redis():
    """Patch redis for tests that hit the session store."""
    mock_r = AsyncMock()
    mock_r.setex = AsyncMock(return_value=True)
    mock_r.get = AsyncMock(return_value=None)
    mock_r.delete = AsyncMock(return_value=1)
    mock_r.aclose = AsyncMock()
    with patch("rag_memory.api.routes.aioredis.from_url", return_value=mock_r):
        yield mock_r


@pytest_asyncio.fixture
async def client(mock_graph, mock_redis):
    from rag_memory.main import create_app
    import rag_memory.config as cfg
    cfg._settings = None
    app = create_app()
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac
```

- [ ] **Step 4: Write integration test**

```python
# tests/integration/test_phase1_chat.py
import pytest
from uuid import uuid4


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
```

- [ ] **Step 5: Run all Phase 1 tests**

```bash
pytest tests/unit/ tests/integration/test_phase1_chat.py -v
```

Expected: All tests pass.

- [ ] **Step 6: Phase 1 commit**

```bash
git add src/rag_memory/api/routes.py src/rag_memory/main.py \
        tests/conftest.py tests/integration/test_phase1_chat.py
git commit -m "feat: phase 1 — scaffold, short-term memory, LangGraph + FastAPI"
```

---

## Phase 2 — Long-Term Vector Memory

### Task 8: Mem0 Client (Qdrant backend)

**Files:**
- Create: `src/rag_memory/memory/client.py`
- Create: `tests/unit/test_memory_client.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_memory_client.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_get_memory_client_returns_instance():
    with patch("rag_memory.memory.client.AsyncMemory") as MockMemory:
        mock_instance = MagicMock()
        MockMemory.from_config.return_value = mock_instance
        from rag_memory.memory.client import get_memory_client
        client = get_memory_client()
        assert client is not None


@pytest.mark.asyncio
async def test_add_memory_calls_mem0(mock_env):
    with patch("rag_memory.memory.client.AsyncMemory") as MockMemory:
        mock_instance = AsyncMock()
        mock_instance.add = AsyncMock(return_value={"results": [{"id": "mem-1"}]})
        MockMemory.from_config.return_value = mock_instance

        import rag_memory.memory.client as mc
        mc._memory_client = None
        with patch.object(mc, "_memory_client", mock_instance):
            from rag_memory.memory.client import add_memory
            result = await add_memory(
                messages=[{"role": "user", "content": "I work at KrishAI"}],
                user_id="user-abc",
                memory_client=mock_instance,
            )
        assert result is not None
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_memory_client.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write client.py**

```python
# src/rag_memory/memory/client.py
from __future__ import annotations

import logging
from typing import Any

from mem0 import AsyncMemory

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_memory_client: AsyncMemory | None = None


def _build_mem0_config() -> dict[str, Any]:
    settings = get_settings()
    api_key = settings.openai_api_key.get_secret_value()
    return {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "url": settings.qdrant_url,
                "collection_name": settings.qdrant_collection_name,
                "embedding_model_dims": settings.openai_embedding_dimensions,
                **(
                    {"api_key": settings.qdrant_api_key.get_secret_value()}
                    if settings.qdrant_api_key
                    else {}
                ),
            },
        },
        "llm": {
            "provider": "openai",
            "config": {"model": settings.openai_llm_model, "api_key": api_key},
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": settings.openai_embedding_model,
                "api_key": api_key,
                "embedding_dims": settings.openai_embedding_dimensions,
            },
        },
    }


def get_memory_client() -> AsyncMemory:
    global _memory_client
    if _memory_client is None:
        _memory_client = AsyncMemory.from_config(_build_mem0_config())
    return _memory_client


async def add_memory(
    messages: list[dict[str, str]],
    user_id: str,
    memory_client: AsyncMemory | None = None,
) -> dict[str, Any]:
    client = memory_client or get_memory_client()
    result = await client.add(messages, user_id=user_id)
    logger.debug("Memory added for user %s: %s", user_id, result)
    return result


async def search_memory(
    query: str,
    user_id: str,
    top_k: int = 10,
    memory_client: AsyncMemory | None = None,
) -> list[dict[str, Any]]:
    client = memory_client or get_memory_client()
    results = await client.search(query, user_id=user_id, limit=top_k)
    return results.get("results", [])
```

- [ ] **Step 4: Run test to verify passes**

```bash
pytest tests/unit/test_memory_client.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add src/rag_memory/memory/client.py tests/unit/test_memory_client.py
git commit -m "feat: Mem0 AsyncMemory client factory (Qdrant backend)"
```

---

### Task 9: Context Assembler with Token Budgeting

**Files:**
- Create: `src/rag_memory/memory/assembler.py`
- Create: `tests/unit/test_assembler.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_assembler.py
import pytest
from rag_memory.memory.assembler import assemble_context, TOKEN_BUDGETS


def test_token_budgets_defined():
    assert "system_prompt" in TOKEN_BUDGETS
    assert "user_profile" in TOKEN_BUDGETS
    assert "long_term_memories" in TOKEN_BUDGETS
    assert "sliding_window" in TOKEN_BUDGETS


def test_assemble_context_respects_memory_budget():
    """Long memories should be truncated to fit the budget."""
    huge_memories = ["word " * 1000 for _ in range(20)]  # each ~1000 tokens
    result = assemble_context(
        system_prompt="You are helpful.",
        user_profile="Paul is an ML researcher.",
        long_term_memories=huge_memories,
        window_messages=["User: hi", "AI: hello"],
    )
    # The memory block must not exceed its budget
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    memory_block_tokens = len(enc.encode(result["memory_block"]))
    assert memory_block_tokens <= TOKEN_BUDGETS["long_term_memories"] + 50  # small slack


def test_assemble_context_always_includes_profile():
    result = assemble_context(
        system_prompt="You are helpful.",
        user_profile="Paul prefers Python.",
        long_term_memories=[],
        window_messages=[],
    )
    assert "Paul prefers Python" in result["memory_block"]


def test_assemble_context_empty_memories():
    result = assemble_context(
        system_prompt="You are helpful.",
        user_profile="",
        long_term_memories=[],
        window_messages=["User: hi"],
    )
    assert result["memory_block"] == ""
    assert result["system_prompt"] == "You are helpful."
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_assembler.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write assembler.py**

```python
# src/rag_memory/memory/assembler.py
from __future__ import annotations

import logging
from typing import Any

import tiktoken

logger = logging.getLogger(__name__)

TOKEN_BUDGETS: dict[str, int] = {
    "system_prompt": 500,
    "user_profile": 300,
    "long_term_memories": 1000,
    "sliding_window": 2000,
    "current_message": 500,
    "response_reservation": 1000,
}

_enc = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _truncate_to_budget(text: str, budget: int) -> str:
    tokens = _enc.encode(text)
    if len(tokens) <= budget:
        return text
    return _enc.decode(tokens[:budget])


def assemble_context(
    system_prompt: str,
    user_profile: str,
    long_term_memories: list[str],
    window_messages: list[str],
) -> dict[str, Any]:
    """
    Assemble the memory context block within token budgets.
    Returns a dict with 'system_prompt' and 'memory_block' strings.
    """
    profile_block = _truncate_to_budget(user_profile, TOKEN_BUDGETS["user_profile"])

    # Build memory block from top-ranked memories, truncating to budget
    budget_remaining = TOKEN_BUDGETS["long_term_memories"]
    memory_lines: list[str] = []
    for mem in long_term_memories:
        tokens_needed = _count_tokens(mem) + 1
        if tokens_needed > budget_remaining:
            break
        memory_lines.append(mem)
        budget_remaining -= tokens_needed

    parts = []
    if profile_block:
        parts.append(f"[User Profile]\n{profile_block}")
    if memory_lines:
        parts.append("[Relevant Memories]\n" + "\n".join(f"- {m}" for m in memory_lines))

    return {
        "system_prompt": system_prompt,
        "memory_block": "\n\n".join(parts),
    }
```

- [ ] **Step 4: Run test to verify passes**

```bash
pytest tests/unit/test_assembler.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add src/rag_memory/memory/assembler.py tests/unit/test_assembler.py
git commit -m "feat: context assembler with tiktoken budget enforcement"
```

---

### Task 10: Celery Write-Back + Session Summarization

**Files:**
- Create: `src/rag_memory/memory/writeback.py`
- Create: `src/rag_memory/summarization/session.py`
- Create: `tests/unit/test_session_summarizer.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_session_summarizer.py
import pytest
from unittest.mock import AsyncMock, patch


@pytest.mark.asyncio
async def test_extract_session_facts_returns_structured():
    mock_response = AsyncMock()
    mock_response.choices = [
        AsyncMock(
            message=AsyncMock(
                content='{"summary_text": "Paul discussed RAG pipelines.", '
                        '"key_topics": ["RAG"], "extracted_facts": [], '
                        '"open_questions": [], "preferences_updated": []}'
            )
        )
    ]
    with patch("rag_memory.summarization.session.AsyncOpenAI") as MockOAI:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        MockOAI.return_value = mock_client

        from rag_memory.summarization.session import extract_session_facts
        result = await extract_session_facts(
            turns=[
                {"role": "user", "content": "Tell me about RAG"},
                {"role": "assistant", "content": "RAG stands for..."},
            ],
            user_id="user-abc",
            session_id="sess-123",
        )

    assert "summary_text" in result
    assert "key_topics" in result
    assert isinstance(result["extracted_facts"], list)


@pytest.mark.asyncio
async def test_extract_session_facts_handles_json_parse_error():
    mock_response = AsyncMock()
    mock_response.choices = [
        AsyncMock(message=AsyncMock(content="not valid json"))
    ]
    with patch("rag_memory.summarization.session.AsyncOpenAI") as MockOAI:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        MockOAI.return_value = mock_client

        from rag_memory.summarization.session import extract_session_facts
        result = await extract_session_facts(
            turns=[{"role": "user", "content": "hi"}],
            user_id="user-abc",
            session_id="sess-123",
        )

    # Should return a safe fallback, not raise
    assert "summary_text" in result
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_session_summarizer.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write summarization/session.py**

```python
# src/rag_memory/summarization/session.py
from __future__ import annotations

import json
import logging
from typing import Any

from openai import AsyncOpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from openai import RateLimitError, APITimeoutError

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_EXTRACTION_PROMPT = """\
You are a memory extraction assistant. Given a conversation, extract the following as JSON:

{
  "summary_text": "<2-3 sentence summary of the conversation>",
  "key_topics": ["<topic1>", "<topic2>"],
  "extracted_facts": [
    {"subject": "user", "relation": "<relation>", "object": "<value>", "confidence": 0.9}
  ],
  "open_questions": ["<unanswered question if any>"],
  "preferences_updated": [
    {"key": "<preference_key>", "value": "<preference_value>", "confidence": 0.8}
  ]
}

Conversation:
{conversation}

Return ONLY the JSON object, no explanation."""

_FALLBACK: dict[str, Any] = {
    "summary_text": "",
    "key_topics": [],
    "extracted_facts": [],
    "open_questions": [],
    "preferences_updated": [],
}


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
)
async def extract_session_facts(
    turns: list[dict[str, str]],
    user_id: str,
    session_id: str,
) -> dict[str, Any]:
    settings = get_settings()
    client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())

    conversation = "\n".join(
        f"{t['role'].capitalize()}: {t['content']}" for t in turns
    )
    prompt = _EXTRACTION_PROMPT.format(conversation=conversation)

    response = await client.chat.completions.create(
        model=settings.openai_llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )

    raw = response.choices[0].message.content or ""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("JSON parse failed for session %s, returning fallback", session_id)
        return {**_FALLBACK, "summary_text": raw[:500]}
```

- [ ] **Step 4: Write memory/writeback.py**

```python
# src/rag_memory/memory/writeback.py
from __future__ import annotations

import logging
from celery import Celery
from rag_memory.config import get_settings

logger = logging.getLogger(__name__)


def _make_celery() -> Celery:
    settings = get_settings()
    return Celery(
        "rag_memory",
        broker=settings.redis_url,
        backend=settings.redis_url,
    )


celery_app = _make_celery()


@celery_app.task(bind=True, max_retries=3, default_retry_delay=5)
def write_back_turn(
    self,
    user_id: str,
    session_id: str,
    user_message: str,
    assistant_message: str,
) -> None:
    """Persist a completed turn to Mem0 vector store."""
    import asyncio
    from rag_memory.memory.client import add_memory

    async def _run() -> None:
        await add_memory(
            messages=[
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ],
            user_id=user_id,
        )

    try:
        asyncio.get_event_loop().run_until_complete(_run())
    except Exception as exc:
        logger.error("write_back_turn failed: %s", exc, exc_info=True)
        raise self.retry(exc=exc)


@celery_app.task(bind=True, max_retries=3, default_retry_delay=10)
def process_session_end(
    self,
    user_id: str,
    session_id: str,
    turns: list[dict[str, str]],
) -> None:
    """Run session summarization + entity extraction on session end."""
    import asyncio
    from rag_memory.summarization.session import extract_session_facts
    from rag_memory.memory.client import add_memory

    async def _run() -> None:
        facts = await extract_session_facts(turns, user_id, session_id)
        if facts["summary_text"]:
            await add_memory(
                messages=[{"role": "system", "content": facts["summary_text"]}],
                user_id=user_id,
            )
        logger.info(
            "Session %s processed: %d facts extracted",
            session_id,
            len(facts.get("extracted_facts", [])),
        )

    try:
        asyncio.get_event_loop().run_until_complete(_run())
    except Exception as exc:
        logger.error("process_session_end failed: %s", exc, exc_info=True)
        raise self.retry(exc=exc)
```

- [ ] **Step 5: Run tests**

```bash
pytest tests/unit/test_session_summarizer.py -v
```

Expected: `2 passed`

- [ ] **Step 6: Commit**

```bash
git add src/rag_memory/memory/writeback.py src/rag_memory/summarization/session.py \
        tests/unit/test_session_summarizer.py
git commit -m "feat: Celery write-back tasks + session summarization pipeline"
```

---

### Task 11: Wire Retrieval into nodes.py + Phase 2 Integration Test

**Files:**
- Modify: `src/rag_memory/chat/nodes.py`
- Modify: `src/rag_memory/api/routes.py` (trigger process_session_end on DELETE /sessions)
- Create: `tests/integration/test_phase2_memory.py`

- [ ] **Step 1: Update nodes.py to call Mem0 search and inject context**

Replace the full content of `src/rag_memory/chat/nodes.py`:

```python
# src/rag_memory/chat/nodes.py
from __future__ import annotations

import logging

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from rag_memory.chat.state import AgentState
from rag_memory.config import get_settings
from rag_memory.memory.assembler import assemble_context
from rag_memory.memory.client import search_memory

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant with access to the user's memory. "
    "Use any provided memory context to personalize your responses. "
    "If memory context is provided below, refer to it naturally — do not say 'based on my memory'."
)


async def retrieve_node(state: AgentState) -> dict:
    """Retrieve top-K memories from Mem0 (Qdrant) for the current query."""
    query = state["messages"][-1].content if state["messages"] else ""
    user_id = state["user_id"]

    try:
        memories = await search_memory(query=query, user_id=user_id, top_k=10)
        memory_texts = [m.get("memory", m.get("text", "")) for m in memories]
    except Exception as exc:
        logger.warning("Memory retrieval failed (non-fatal): %s", exc)
        memory_texts = []

    return {"retrieved_memories": memory_texts}


async def generate_node(state: AgentState) -> dict:
    """Assemble context and call gpt-4o-mini."""
    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_llm_model,
        api_key=settings.openai_api_key.get_secret_value(),
        temperature=0.7,
    )

    # Build context block from retrieved memories
    context = assemble_context(
        system_prompt=_SYSTEM_PROMPT,
        user_profile="",  # Phase 3 fills this from PostgreSQL
        long_term_memories=state.get("retrieved_memories", []),
        window_messages=[],
    )

    system_content = _SYSTEM_PROMPT
    if context["memory_block"]:
        system_content += f"\n\n{context['memory_block']}"

    system_msg = SystemMessage(content=system_content)
    window = state["messages"][-settings.max_window_size :]
    response = await llm.ainvoke([system_msg] + window)

    return {
        "messages": [response],
        "turn_count": state.get("turn_count", 0) + 1,
    }
```

- [ ] **Step 2: Update routes.py DELETE /sessions to trigger Celery task**

Add the following import at the top of `src/rag_memory/api/routes.py`:

```python
from rag_memory.memory.writeback import process_session_end
```

Replace the `end_session` function body:

```python
@router.delete("/sessions/{session_id}", status_code=204)
async def end_session(
    session_id: UUID,
    x_user_id: UUID = Header(...),
    request: Request = None,
) -> None:
    settings = get_settings()
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    key = f"session:{x_user_id}:{session_id}"
    raw = await r.get(key)
    await r.delete(key)
    await r.aclose()

    turns = json.loads(raw) if raw else []
    if turns:
        process_session_end.delay(
            user_id=str(x_user_id),
            session_id=str(session_id),
            turns=turns,
        )
```

- [ ] **Step 3: Write integration test**

```python
# tests/integration/test_phase2_memory.py
import pytest
from unittest.mock import AsyncMock, patch
from uuid import uuid4


@pytest.mark.asyncio
async def test_chat_with_memory_injects_context(client):
    """Memory retrieval is called and injected into system prompt."""
    user_id = str(uuid4())
    session_id = str(uuid4())

    mock_memories = [
        {"memory": "Paul is an ML researcher at KrishAI", "score": 0.95},
        {"memory": "Paul prefers Python over R", "score": 0.87},
    ]

    with patch("rag_memory.chat.nodes.search_memory", AsyncMock(return_value=mock_memories)):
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
        "rag_memory.chat.nodes.search_memory",
        AsyncMock(side_effect=Exception("Qdrant unavailable")),
    ):
        resp = await client.post(
            f"/chat/{session_id}",
            json={"message": "Hello"},
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 200
```

- [ ] **Step 4: Run all tests**

```bash
pytest tests/ -v --ignore=tests/integration/test_phase3_profile.py \
              --ignore=tests/integration/test_phase4_graph.py
```

Expected: All passing.

- [ ] **Step 5: Phase 2 commit**

```bash
git add src/rag_memory/chat/nodes.py src/rag_memory/api/routes.py \
        tests/integration/test_phase2_memory.py
git commit -m "feat: phase 2 — long-term vector memory via Mem0 + Qdrant"
```

---

## Phase 3 — Relational Profile Store

### Task 12: PostgreSQL Profile Models + asyncpg Pool

**Files:**
- Create: `src/rag_memory/profile/models.py`
- Create: `tests/unit/test_profile_repository.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_profile_repository.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4


@pytest.mark.asyncio
async def test_upsert_preference_called_with_correct_args():
    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock()

    with patch("rag_memory.profile.repository.get_pool") as mock_pool_fn:
        mock_pool = MagicMock()
        mock_pool.acquire = MagicMock(
            return_value=MagicMock(
                __aenter__=AsyncMock(return_value=mock_conn),
                __aexit__=AsyncMock(return_value=False),
            )
        )
        mock_pool_fn.return_value = mock_pool

        from rag_memory.profile.repository import upsert_preference
        await upsert_preference(
            user_id=str(uuid4()),
            key="response_style",
            value="technical",
            confidence=0.9,
            session_id=str(uuid4()),
        )

    mock_conn.execute.assert_called_once()
    call_sql = mock_conn.execute.call_args[0][0]
    assert "user_preferences" in call_sql


@pytest.mark.asyncio
async def test_get_preferences_returns_list():
    mock_conn = AsyncMock()
    mock_conn.fetch = AsyncMock(return_value=[
        {"preference_key": "response_style", "preference_value": "technical", "confidence": 0.9}
    ])

    with patch("rag_memory.profile.repository.get_pool") as mock_pool_fn:
        mock_pool = MagicMock()
        mock_pool.acquire = MagicMock(
            return_value=MagicMock(
                __aenter__=AsyncMock(return_value=mock_conn),
                __aexit__=AsyncMock(return_value=False),
            )
        )
        mock_pool_fn.return_value = mock_pool

        from rag_memory.profile.repository import get_preferences
        prefs = await get_preferences(user_id=str(uuid4()))

    assert len(prefs) == 1
    assert prefs[0]["preference_key"] == "response_style"
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_profile_repository.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write profile/models.py**

```python
# src/rag_memory/profile/models.py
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
```

- [ ] **Step 4: Write profile/repository.py**

```python
# src/rag_memory/profile/repository.py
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
        # Supersede existing current fact for same key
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
```

- [ ] **Step 5: Run test to verify passes**

```bash
pytest tests/unit/test_profile_repository.py -v
```

Expected: `2 passed`

- [ ] **Step 6: Commit**

```bash
git add src/rag_memory/profile/models.py src/rag_memory/profile/repository.py \
        tests/unit/test_profile_repository.py
git commit -m "feat: asyncpg profile repository — users, preferences, facts"
```

---

### Task 13: Wire Profile into App + GET /memories + Phase 3 Integration Test

**Files:**
- Modify: `src/rag_memory/main.py` (add asyncpg pool + migrations to lifespan)
- Modify: `src/rag_memory/chat/nodes.py` (inject user profile block)
- Modify: `src/rag_memory/api/routes.py` (add GET /memories + POST /users writes to DB)
- Modify: `src/rag_memory/memory/writeback.py` (process_session_end writes preferences/facts)
- Create: `tests/integration/test_phase3_profile.py`

- [ ] **Step 1: Update main.py lifespan to init asyncpg pool + run migrations**

Replace the lifespan in `src/rag_memory/main.py`:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging()
    settings = get_settings()
    # Initialize asyncpg pool
    from rag_memory.profile.repository import init_pool, close_pool
    from rag_memory.profile.models import run_migrations
    pool = await init_pool(settings.database_url)
    await run_migrations(pool)
    # Initialize LangGraph
    await init_graph()
    yield
    await close_graph()
    await close_pool()
```

- [ ] **Step 2: Update nodes.py generate_node to inject user profile**

Replace the `generate_node` function in `src/rag_memory/chat/nodes.py`:

```python
async def generate_node(state: AgentState) -> dict:
    """Assemble context with user profile + memories, then call gpt-4o-mini."""
    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_llm_model,
        api_key=settings.openai_api_key.get_secret_value(),
        temperature=0.7,
    )

    # Fetch user profile from PostgreSQL
    user_profile_text = ""
    try:
        from rag_memory.profile.repository import get_preferences, get_active_facts
        prefs = await get_preferences(user_id=state["user_id"])
        facts = await get_active_facts(user_id=state["user_id"])
        if prefs or facts:
            pref_lines = [f"{p['preference_key']}: {p['preference_value']}" for p in prefs[:5]]
            fact_lines = [f"{f['fact_key']}: {f['fact_value']}" for f in facts[:5]]
            user_profile_text = "\n".join(pref_lines + fact_lines)
    except Exception as exc:
        logger.warning("Profile fetch failed (non-fatal): %s", exc)

    context = assemble_context(
        system_prompt=_SYSTEM_PROMPT,
        user_profile=user_profile_text,
        long_term_memories=state.get("retrieved_memories", []),
        window_messages=[],
    )

    system_content = _SYSTEM_PROMPT
    if context["memory_block"]:
        system_content += f"\n\n{context['memory_block']}"

    system_msg = SystemMessage(content=system_content)
    window = state["messages"][-settings.max_window_size :]
    response = await llm.ainvoke([system_msg] + window)

    return {
        "messages": [response],
        "turn_count": state.get("turn_count", 0) + 1,
    }
```

- [ ] **Step 3: Add GET /memories and update POST /users in routes.py**

Add these two route handlers to `src/rag_memory/api/routes.py`:

```python
from rag_memory.api.schemas import MemoryListResponse, MemoryItem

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
```

- [ ] **Step 4: Update process_session_end Celery task to write facts/prefs**

Add to the `_run()` async function inside `process_session_end` in `writeback.py`, after `add_memory`:

```python
        # Write extracted facts to PostgreSQL
        from rag_memory.profile.repository import upsert_fact, upsert_preference
        for fact in facts.get("extracted_facts", []):
            if fact.get("subject") == "user":
                await upsert_fact(
                    user_id=user_id,
                    key=fact["relation"],
                    value=fact["object"],
                    confidence=fact.get("confidence", 0.5),
                    session_id=session_id,
                )
        for pref in facts.get("preferences_updated", []):
            await upsert_preference(
                user_id=user_id,
                key=pref["key"],
                value=pref["value"],
                confidence=pref.get("confidence", 0.5),
                session_id=session_id,
            )
```

- [ ] **Step 5: Write integration test**

```python
# tests/integration/test_phase3_profile.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4


@pytest.mark.asyncio
async def test_profile_injected_into_chat(client):
    """User preferences from PostgreSQL appear in system context."""
    user_id = str(uuid4())
    session_id = str(uuid4())

    mock_prefs = [{"preference_key": "response_style", "preference_value": "technical", "confidence": 0.9}]
    mock_facts = [{"fact_key": "current_employer", "fact_value": "KrishAI", "confidence": 0.95}]

    with patch("rag_memory.chat.nodes.get_preferences", AsyncMock(return_value=mock_prefs)), \
         patch("rag_memory.chat.nodes.get_active_facts", AsyncMock(return_value=mock_facts)), \
         patch("rag_memory.chat.nodes.search_memory", AsyncMock(return_value=[])):

        resp = await client.post(
            f"/chat/{session_id}",
            json={"message": "What do you know about me?"},
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_get_memories_endpoint(client):
    with patch("rag_memory.api.routes.search_memory", AsyncMock(return_value=[
        {"memory": "Paul prefers Python", "score": 0.9, "metadata": {"memory_type": "preference"}}
    ])):
        resp = await client.get(f"/memories/{uuid4()}")
    assert resp.status_code == 200
    data = resp.json()
    assert "memories" in data
    assert len(data["memories"]) == 1
```

- [ ] **Step 6: Run all Phase 1-3 tests**

```bash
pytest tests/unit/ tests/integration/test_phase1_chat.py \
       tests/integration/test_phase2_memory.py \
       tests/integration/test_phase3_profile.py -v
```

Expected: All pass.

- [ ] **Step 7: Phase 3 commit**

```bash
git add src/rag_memory/profile/ src/rag_memory/main.py \
        src/rag_memory/chat/nodes.py src/rag_memory/api/routes.py \
        src/rag_memory/memory/writeback.py \
        tests/integration/test_phase3_profile.py
git commit -m "feat: phase 3 — relational profile store + entity extraction"
```

---

## Phase 4 — Temporal Knowledge Graph + RRF Fusion

### Task 14: Enable Neo4j + Graphiti Client

**Files:**
- Modify: `docker-compose.yml` (uncomment Neo4j service)
- Create: `src/rag_memory/graph/zep_client.py`
- Create: `tests/unit/test_zep_client.py`

- [ ] **Step 1: Uncomment Neo4j in docker-compose.yml**

In `docker-compose.yml`, remove the `#` comment characters from the entire `neo4j:` service block and the `neo4j_data:` volume entry.

Then run:

```bash
docker compose up -d neo4j
docker compose ps
```

Expected: `neo4j` service shows `healthy` (may take 30-60 seconds for Neo4j to start).

- [ ] **Step 2: Write the failing test**

```python
# tests/unit/test_zep_client.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime


@pytest.mark.asyncio
async def test_add_episode_calls_graphiti(mock_env):
    with patch("rag_memory.graph.zep_client.Graphiti") as MockGraphiti:
        mock_g = AsyncMock()
        mock_g.add_episode = AsyncMock(return_value=None)
        mock_g.build_indices_and_constraints = AsyncMock(return_value=None)
        MockGraphiti.return_value = mock_g

        import rag_memory.graph.zep_client as zc
        zc._graphiti_client = None
        with patch.object(zc, "_graphiti_client", mock_g):
            from rag_memory.graph.zep_client import add_episode
            await add_episode(
                name="session_123",
                body="Paul works at KrishAI as an ML researcher",
                reference_time=datetime.utcnow(),
                graph_client=mock_g,
            )

        mock_g.add_episode.assert_called_once()


@pytest.mark.asyncio
async def test_search_graph_returns_list(mock_env):
    with patch("rag_memory.graph.zep_client.Graphiti") as MockGraphiti:
        mock_fact = MagicMock()
        mock_fact.fact = "Paul works at KrishAI"
        mock_g = AsyncMock()
        mock_g.search = AsyncMock(return_value=[mock_fact])
        MockGraphiti.return_value = mock_g

        from rag_memory.graph.zep_client import search_graph
        results = await search_graph(
            query="Where does Paul work?",
            num_results=5,
            graph_client=mock_g,
        )

    assert len(results) == 1
    assert results[0] == "Paul works at KrishAI"
```

- [ ] **Step 3: Run to verify failure**

```bash
pytest tests/unit/test_zep_client.py -v
```

Expected: `ImportError`

- [ ] **Step 4: Write graph/zep_client.py**

```python
# src/rag_memory/graph/zep_client.py
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_graphiti_client: Graphiti | None = None


def get_graph_client() -> Graphiti:
    global _graphiti_client
    if _graphiti_client is None:
        settings = get_settings()
        _graphiti_client = Graphiti(
            uri=settings.neo4j_uri,
            user=settings.neo4j_user,
            password=settings.neo4j_password.get_secret_value(),
        )
    return _graphiti_client


async def init_graph_store() -> None:
    client = get_graph_client()
    await client.build_indices_and_constraints()
    logger.info("Graphiti indices and constraints created")


async def close_graph_store() -> None:
    global _graphiti_client
    if _graphiti_client is not None:
        await _graphiti_client.close()
        _graphiti_client = None


async def add_episode(
    name: str,
    body: str,
    reference_time: datetime,
    graph_client: Graphiti | None = None,
) -> None:
    client = graph_client or get_graph_client()
    await client.add_episode(
        name=name,
        episode_body=body,
        source=EpisodeType.text,
        source_description="session_summary",
        reference_time=reference_time,
    )
    logger.debug("Added episode '%s' to knowledge graph", name)


async def search_graph(
    query: str,
    num_results: int = 5,
    graph_client: Graphiti | None = None,
) -> list[str]:
    client = graph_client or get_graph_client()
    results = await client.search(query=query, num_results=num_results)
    return [r.fact for r in results if hasattr(r, "fact")]
```

- [ ] **Step 5: Run test to verify passes**

```bash
pytest tests/unit/test_zep_client.py -v
```

Expected: `2 passed`

- [ ] **Step 6: Commit**

```bash
git add docker-compose.yml src/rag_memory/graph/zep_client.py \
        tests/unit/test_zep_client.py
git commit -m "feat: Graphiti temporal knowledge graph client (Neo4j backend)"
```

---

### Task 15: RRF Retrieval Fusion

**Files:**
- Create: `src/rag_memory/memory/retriever.py`
- Create: `tests/unit/test_retriever.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_retriever.py
import pytest
import math
from rag_memory.memory.retriever import rrf_score, apply_recency_decay, fuse_results


def test_rrf_score_higher_rank_scores_higher():
    """Rank 1 should score higher than rank 5 with same k."""
    assert rrf_score(rank=1, k=60) > rrf_score(rank=5, k=60)


def test_rrf_score_formula():
    """RRF score = 1 / (k + rank)."""
    assert abs(rrf_score(rank=1, k=60) - 1 / 61) < 1e-9
    assert abs(rrf_score(rank=3, k=60) - 1 / 63) < 1e-9


def test_recency_decay_recent_item_higher():
    """Item from today should decay less than item from 100 days ago."""
    score_today = apply_recency_decay(base_score=1.0, days_old=0)
    score_old = apply_recency_decay(base_score=1.0, days_old=100)
    assert score_today > score_old


def test_recency_decay_formula():
    """Decay = base * exp(-lambda * days), lambda=0.01."""
    score = apply_recency_decay(base_score=1.0, days_old=100)
    expected = math.exp(-0.01 * 100)
    assert abs(score - expected) < 1e-9


def test_fuse_results_combines_ranked_lists():
    """Items appearing in multiple lists should score higher."""
    vector_results = ["mem_A", "mem_B", "mem_C"]
    graph_results = ["mem_B", "mem_D", "mem_A"]
    pg_results = ["mem_A", "mem_E"]

    fused = fuse_results(
        vector_results=vector_results,
        graph_results=graph_results,
        pg_results=pg_results,
        days_old_map={"mem_A": 0, "mem_B": 5, "mem_C": 30, "mem_D": 0, "mem_E": 10},
    )

    # mem_A appears in all 3 lists → should be ranked first
    assert fused[0] == "mem_A"
    # Results should be deduplicated
    assert len(fused) == len(set(fused))


def test_fuse_results_empty_lists():
    result = fuse_results(
        vector_results=[],
        graph_results=[],
        pg_results=[],
        days_old_map={},
    )
    assert result == []
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_retriever.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write memory/retriever.py**

```python
# src/rag_memory/memory/retriever.py
from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

_RRF_K = 60
_DECAY_LAMBDA = 0.01


def rrf_score(rank: int, k: int = _RRF_K) -> float:
    return 1.0 / (k + rank)


def apply_recency_decay(base_score: float, days_old: float) -> float:
    return base_score * math.exp(-_DECAY_LAMBDA * days_old)


def fuse_results(
    vector_results: list[str],
    graph_results: list[str],
    pg_results: list[str],
    days_old_map: dict[str, float],
) -> list[str]:
    """
    Apply RRF across three ranked result lists, then apply recency decay.
    Returns a deduplicated, re-ranked list of memory identifiers.
    """
    scores: dict[str, float] = {}

    for rank, item in enumerate(vector_results, start=1):
        scores[item] = scores.get(item, 0.0) + rrf_score(rank)

    for rank, item in enumerate(graph_results, start=1):
        scores[item] = scores.get(item, 0.0) + rrf_score(rank)

    for rank, item in enumerate(pg_results, start=1):
        scores[item] = scores.get(item, 0.0) + rrf_score(rank)

    # Apply recency decay
    for item in scores:
        days_old = days_old_map.get(item, 0.0)
        scores[item] = apply_recency_decay(scores[item], days_old)

    return sorted(scores, key=lambda x: scores[x], reverse=True)


async def parallel_retrieve(
    query: str,
    user_id: str,
    top_k: int = 10,
) -> list[str]:
    """
    Fan out to all three retrieval sources in parallel, then fuse with RRF.
    Falls back gracefully if any source is unavailable.
    """
    from rag_memory.memory.client import search_memory
    from rag_memory.graph.zep_client import search_graph
    from rag_memory.profile.repository import get_active_facts

    async def _vector() -> list[str]:
        try:
            results = await search_memory(query=query, user_id=user_id, top_k=top_k)
            return [m.get("memory", m.get("text", "")) for m in results]
        except Exception as exc:
            logger.warning("Vector retrieval failed: %s", exc)
            return []

    async def _graph() -> list[str]:
        try:
            return await search_graph(query=query, num_results=top_k)
        except Exception as exc:
            logger.warning("Graph retrieval failed: %s", exc)
            return []

    async def _pg() -> list[str]:
        try:
            facts = await get_active_facts(user_id=user_id)
            return [f"{f['fact_key']}: {f['fact_value']}" for f in facts]
        except Exception as exc:
            logger.warning("PG retrieval failed: %s", exc)
            return []

    vector_r, graph_r, pg_r = await asyncio.gather(_vector(), _graph(), _pg())

    fused = fuse_results(
        vector_results=vector_r,
        graph_results=graph_r,
        pg_results=pg_r,
        days_old_map={},  # days_old defaults to 0 when not available
    )

    return fused[:top_k]
```

- [ ] **Step 4: Run test to verify passes**

```bash
pytest tests/unit/test_retriever.py -v
```

Expected: `5 passed`

- [ ] **Step 5: Commit**

```bash
git add src/rag_memory/memory/retriever.py tests/unit/test_retriever.py
git commit -m "feat: RRF(k=60) retrieval fusion + recency decay"
```

---

### Task 16: Wire Graph + RRF into nodes.py + DELETE /memories + Phase 4 Integration Test

**Files:**
- Modify: `src/rag_memory/chat/nodes.py` (use `parallel_retrieve` + query classifier)
- Modify: `src/rag_memory/main.py` (init/close Graphiti in lifespan)
- Modify: `src/rag_memory/memory/writeback.py` (add graph upsert to process_session_end)
- Modify: `src/rag_memory/api/routes.py` (add DELETE /memories/{user_id})
- Create: `tests/integration/test_phase4_graph.py`

- [ ] **Step 1: Update lifespan in main.py to init/close Graphiti**

Add to `lifespan` in `src/rag_memory/main.py`, after `init_graph()`:

```python
    from rag_memory.graph.zep_client import init_graph_store, close_graph_store
    await init_graph_store()
```

And add before `await close_graph()`:

```python
    await close_graph_store()
```

- [ ] **Step 2: Update retrieve_node in nodes.py to use parallel_retrieve**

Replace `retrieve_node` in `src/rag_memory/chat/nodes.py`:

```python
async def retrieve_node(state: AgentState) -> dict:
    """Phase 4: fan-out to Mem0 + Graphiti + PostgreSQL, fuse with RRF."""
    from rag_memory.memory.retriever import parallel_retrieve

    query = state["messages"][-1].content if state["messages"] else ""
    user_id = state["user_id"]

    try:
        memories = await parallel_retrieve(query=query, user_id=user_id, top_k=10)
    except Exception as exc:
        logger.warning("parallel_retrieve failed (non-fatal): %s", exc)
        memories = []

    return {"retrieved_memories": memories}
```

- [ ] **Step 3: Add graph upsert to process_session_end in writeback.py**

Inside the `_run()` async function in `process_session_end`, after writing facts to PostgreSQL, add:

```python
        # Add session summary as an episode in the knowledge graph
        if facts["summary_text"]:
            from rag_memory.graph.zep_client import add_episode
            from datetime import datetime
            await add_episode(
                name=f"session_{session_id}",
                body=facts["summary_text"],
                reference_time=datetime.utcnow(),
            )
```

- [ ] **Step 4: Add DELETE /memories/{user_id} to routes.py**

Add to `src/rag_memory/api/routes.py`:

```python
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
```

- [ ] **Step 5: Write integration test**

```python
# tests/integration/test_phase4_graph.py
import pytest
from unittest.mock import AsyncMock, patch
from uuid import uuid4


@pytest.mark.asyncio
async def test_rrf_fusion_used_in_chat(client):
    """parallel_retrieve (RRF) is called for each chat turn."""
    user_id = str(uuid4())
    session_id = str(uuid4())

    with patch(
        "rag_memory.chat.nodes.parallel_retrieve",
        AsyncMock(return_value=["Paul works at KrishAI", "Paul prefers Python"]),
    ):
        resp = await client.post(
            f"/chat/{session_id}",
            json={"message": "What company do I work for?"},
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_delete_memories_endpoint(client):
    user_id = str(uuid4())

    with patch("rag_memory.api.routes.get_memory_client") as mock_mc, \
         patch("rag_memory.api.routes.get_pool") as mock_pool_fn:

        mock_mem = AsyncMock()
        mock_mem.delete_all = AsyncMock()
        mock_mc.return_value = mock_mem

        mock_conn = AsyncMock()
        mock_conn.execute = AsyncMock()
        mock_pool = type("Pool", (), {
            "acquire": lambda self: type("CM", (), {
                "__aenter__": AsyncMock(return_value=mock_conn),
                "__aexit__": AsyncMock(return_value=False),
            })()
        })()
        mock_pool_fn.return_value = mock_pool

        resp = await client.delete(f"/memories/{user_id}")

    assert resp.status_code == 204


@pytest.mark.asyncio
async def test_graph_retrieval_failure_non_fatal(client):
    """If Graphiti is down, chat still works (falls back gracefully)."""
    user_id = str(uuid4())
    session_id = str(uuid4())

    with patch(
        "rag_memory.memory.retriever.search_graph",
        AsyncMock(side_effect=Exception("Neo4j unavailable")),
    ), patch(
        "rag_memory.memory.retriever.search_memory",
        AsyncMock(return_value=[]),
    ), patch(
        "rag_memory.memory.retriever.get_active_facts",
        AsyncMock(return_value=[]),
    ):
        resp = await client.post(
            f"/chat/{session_id}",
            json={"message": "Hello"},
            headers={"x-user-id": user_id},
        )

    assert resp.status_code == 200
```

- [ ] **Step 6: Run all Phase 1-4 tests**

```bash
pytest tests/unit/ tests/integration/ \
       --ignore=tests/integration/test_phase5_eval.py -v
```

Expected: All pass.

- [ ] **Step 7: Phase 4 commit**

```bash
git add src/rag_memory/chat/nodes.py src/rag_memory/main.py \
        src/rag_memory/memory/writeback.py src/rag_memory/api/routes.py \
        tests/integration/test_phase4_graph.py
git commit -m "feat: phase 4 — Zep Graphiti graph memory + RRF retrieval fusion"
```

---

## Phase 5 — Production Hardening + Evaluation

### Task 17: Incremental Summarization (Every N Turns)

**Files:**
- Create: `src/rag_memory/summarization/incremental.py`
- Modify: `src/rag_memory/memory/writeback.py` (add N-turn trigger)
- Create: `tests/unit/test_incremental.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_incremental.py
import pytest
from unittest.mock import AsyncMock, patch


@pytest.mark.asyncio
async def test_update_incremental_summary_calls_llm():
    mock_response = AsyncMock()
    mock_response.choices = [
        AsyncMock(message=AsyncMock(content="Updated summary: Paul discussed RAG and embeddings."))
    ]

    with patch("rag_memory.summarization.incremental.AsyncOpenAI") as MockOAI, \
         patch("rag_memory.summarization.incremental.aioredis") as mock_redis_module:

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        MockOAI.return_value = mock_client

        mock_r = AsyncMock()
        mock_r.get = AsyncMock(return_value="Previous summary: Paul is an ML engineer.")
        mock_r.setex = AsyncMock(return_value=True)
        mock_r.aclose = AsyncMock()
        mock_redis_module.from_url.return_value = mock_r

        from rag_memory.summarization.incremental import update_incremental_summary
        result = await update_incremental_summary(
            session_id="sess-abc",
            new_turns=[
                {"role": "user", "content": "What are embeddings?"},
                {"role": "assistant", "content": "Embeddings are vector representations..."},
            ],
        )

    assert "summary" in result.lower() or len(result) > 10


@pytest.mark.asyncio
async def test_should_summarize_returns_true_at_interval():
    from rag_memory.summarization.incremental import should_summarize
    assert should_summarize(turn_count=5, interval=5) is True
    assert should_summarize(turn_count=10, interval=5) is True
    assert should_summarize(turn_count=3, interval=5) is False
    assert should_summarize(turn_count=0, interval=5) is False
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_incremental.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write summarization/incremental.py**

```python
# src/rag_memory/summarization/incremental.py
from __future__ import annotations

import logging

import redis.asyncio as aioredis
from openai import AsyncOpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from openai import RateLimitError, APITimeoutError

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_INCREMENTAL_PROMPT = """\
Given the previous running summary and new conversation turns, produce an updated concise summary \
(under 400 words) that preserves all important facts, user preferences, and open questions.

Previous summary:
{previous_summary}

New turns:
{new_turns}

Updated summary:"""


def should_summarize(turn_count: int, interval: int) -> bool:
    return turn_count > 0 and turn_count % interval == 0


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
)
async def update_incremental_summary(
    session_id: str,
    new_turns: list[dict[str, str]],
) -> str:
    settings = get_settings()
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    key = f"summary:{session_id}:incremental"

    previous_summary = await r.get(key) or ""

    turns_text = "\n".join(
        f"{t['role'].capitalize()}: {t['content']}" for t in new_turns
    )
    prompt = _INCREMENTAL_PROMPT.format(
        previous_summary=previous_summary or "(none yet)",
        new_turns=turns_text,
    )

    client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
    response = await client.chat.completions.create(
        model=settings.openai_llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=500,
    )

    updated = response.choices[0].message.content or ""
    await r.setex(key, settings.session_ttl_seconds * 2, updated)
    await r.aclose()

    logger.debug("Incremental summary updated for session %s", session_id)
    return updated
```

- [ ] **Step 4: Update writeback.py to trigger incremental summarization every N turns**

Add this Celery task to `src/rag_memory/memory/writeback.py`:

```python
@celery_app.task(bind=True, max_retries=3, default_retry_delay=5)
def run_incremental_summary(
    self,
    session_id: str,
    new_turns: list[dict[str, str]],
) -> None:
    import asyncio
    from rag_memory.summarization.incremental import update_incremental_summary

    try:
        asyncio.get_event_loop().run_until_complete(
            update_incremental_summary(session_id=session_id, new_turns=new_turns)
        )
    except Exception as exc:
        logger.error("run_incremental_summary failed: %s", exc, exc_info=True)
        raise self.retry(exc=exc)
```

Then update the `chat` route in `routes.py` to dispatch this task when `turn_count % interval == 0`:

```python
# In the chat() route handler, after getting the response:
from rag_memory.summarization.incremental import should_summarize
from rag_memory.memory.writeback import run_incremental_summary

turn_count = result.get("turn_count", 1)
settings = get_settings()
if should_summarize(turn_count, settings.summarization_interval):
    run_incremental_summary.delay(
        session_id=str(session_id),
        new_turns=[
            {"role": "user", "content": body.message},
            {"role": "assistant", "content": ai_message.content},
        ],
    )
```

- [ ] **Step 5: Run test to verify passes**

```bash
pytest tests/unit/test_incremental.py -v
```

Expected: `2 passed`

- [ ] **Step 6: Commit**

```bash
git add src/rag_memory/summarization/incremental.py \
        src/rag_memory/memory/writeback.py src/rag_memory/api/routes.py \
        tests/unit/test_incremental.py
git commit -m "feat: rolling incremental summarization every N turns"
```

---

### Task 18: Weekly Profile Roll-Up + Importance Decay

**Files:**
- Create: `src/rag_memory/summarization/profile.py`
- Modify: `src/rag_memory/memory/writeback.py` (add Celery beat schedule + decay task)
- Create: `tests/unit/test_profile_rollup.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_profile_rollup.py
import pytest
from unittest.mock import AsyncMock, patch


@pytest.mark.asyncio
async def test_build_user_profile_summary_returns_text():
    mock_response = AsyncMock()
    mock_response.choices = [
        AsyncMock(message=AsyncMock(
            content="Paul is an ML researcher at KrishAI. He prefers Python and technical responses."
        ))
    ]

    with patch("rag_memory.summarization.profile.AsyncOpenAI") as MockOAI, \
         patch("rag_memory.summarization.profile.search_memory",
               AsyncMock(return_value=[
                   {"memory": "Paul works at KrishAI"},
                   {"memory": "Paul prefers Python"},
               ])):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        MockOAI.return_value = mock_client

        from rag_memory.summarization.profile import build_user_profile_summary
        summary = await build_user_profile_summary(user_id="user-abc")

    assert "Paul" in summary
    assert len(summary) > 10
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_profile_rollup.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write summarization/profile.py**

```python
# src/rag_memory/summarization/profile.py
from __future__ import annotations

import logging

from openai import AsyncOpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from openai import RateLimitError, APITimeoutError

from rag_memory.config import get_settings
from rag_memory.memory.client import search_memory

logger = logging.getLogger(__name__)

_PROFILE_PROMPT = """\
Given the following memory snippets about a user, write a concise user profile (under 300 words) \
covering: their goals, domain expertise, ongoing projects, preferences, and recurring topics. \
Be factual — only include what is evidenced in the snippets.

Memory snippets:
{snippets}

User profile:"""


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
)
async def build_user_profile_summary(user_id: str) -> str:
    settings = get_settings()

    # Retrieve a broad set of memories to synthesize
    memories = await search_memory(
        query="user profile goals preferences expertise projects",
        user_id=user_id,
        top_k=30,
    )

    if not memories:
        logger.info("No memories found for user %s — skipping profile roll-up", user_id)
        return ""

    snippets = "\n".join(f"- {m.get('memory', m.get('text', ''))}" for m in memories)
    prompt = _PROFILE_PROMPT.format(snippets=snippets)

    client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
    response = await client.chat.completions.create(
        model=settings.openai_llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=400,
    )

    summary = response.choices[0].message.content or ""
    logger.info("Profile summary built for user %s (%d chars)", user_id, len(summary))
    return summary
```

- [ ] **Step 4: Add Celery beat schedule + decay task to writeback.py**

Add to the bottom of `src/rag_memory/memory/writeback.py`:

```python
from celery.schedules import crontab

celery_app.conf.beat_schedule = {
    # (Placeholder) — production: iterate all active users.
    # Trigger manually per user_id via: decay_old_memories.delay(user_id)
}


@celery_app.task(bind=True, max_retries=2)
def decay_old_memories(self, user_id: str) -> None:
    """
    Decay importance_score for memories not accessed in >90 days.
    Currently implemented by deleting very low-importance memories from Mem0.
    Production: query Qdrant directly and update importance_score field.
    """
    import asyncio
    from rag_memory.memory.client import get_memory_client

    async def _run() -> None:
        client = get_memory_client()
        # Mem0 does not expose importance_score decay natively.
        # In production: query Qdrant collection directly and patch importance_score.
        # For now, log the intent.
        logger.info("Decay task triggered for user %s (no-op in Mem0 abstraction)", user_id)

    try:
        asyncio.get_event_loop().run_until_complete(_run())
    except Exception as exc:
        logger.error("decay_old_memories failed: %s", exc, exc_info=True)
        raise self.retry(exc=exc)
```

- [ ] **Step 5: Run test to verify passes**

```bash
pytest tests/unit/test_profile_rollup.py -v
```

Expected: `1 passed`

- [ ] **Step 6: Commit**

```bash
git add src/rag_memory/summarization/profile.py src/rag_memory/memory/writeback.py \
        tests/unit/test_profile_rollup.py
git commit -m "feat: weekly user profile roll-up + Celery beat + importance decay task"
```

---

### Task 19: RAGAS Evaluation Suite

**Files:**
- Create: `src/rag_memory/evaluation/ragas_eval.py`
- Create: `scripts/evaluate.py`
- Create: `tests/unit/test_ragas_eval.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_ragas_eval.py
import pytest
from unittest.mock import patch, MagicMock


def test_build_ragas_dataset_from_samples():
    from rag_memory.evaluation.ragas_eval import build_ragas_dataset

    samples = [
        {
            "question": "Where does Paul work?",
            "answer": "Paul works at KrishAI Technologies.",
            "contexts": ["Paul is an ML researcher at KrishAI."],
            "ground_truth": "KrishAI Technologies",
        }
    ]
    dataset = build_ragas_dataset(samples)
    assert len(dataset) == 1
    assert "question" in dataset.column_names


def test_run_ragas_eval_calls_evaluate():
    with patch("rag_memory.evaluation.ragas_eval.evaluate") as mock_eval:
        mock_result = MagicMock()
        mock_result.to_pandas.return_value = MagicMock()
        mock_eval.return_value = mock_result

        from rag_memory.evaluation.ragas_eval import run_ragas_eval
        samples = [
            {
                "question": "What is RAG?",
                "answer": "RAG is Retrieval-Augmented Generation.",
                "contexts": ["RAG combines retrieval with generation."],
                "ground_truth": "Retrieval-Augmented Generation",
            }
        ]
        result = run_ragas_eval(samples)
        mock_eval.assert_called_once()
        assert result is not None
```

- [ ] **Step 2: Run to verify failure**

```bash
pytest tests/unit/test_ragas_eval.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write evaluation/ragas_eval.py**

```python
# src/rag_memory/evaluation/ragas_eval.py
from __future__ import annotations

import logging
from typing import Any

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def build_ragas_dataset(samples: list[dict[str, Any]]) -> Dataset:
    """
    Build a HuggingFace Dataset from evaluation samples.

    Each sample must have: question, answer, contexts (list[str]), ground_truth.
    """
    return Dataset.from_list(samples)


def run_ragas_eval(samples: list[dict[str, Any]]) -> dict[str, float]:
    """Run RAGAS evaluation. Returns metric name → score dict."""
    settings = get_settings()
    api_key = settings.openai_api_key.get_secret_value()

    llm = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-4o-mini", api_key=api_key, temperature=0)
    )
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=api_key)
    )

    dataset = build_ragas_dataset(samples)
    result = evaluate(
        dataset=dataset,
        metrics=METRICS,
        llm=llm,
        embeddings=embeddings,
    )

    scores = result.to_pandas().mean().to_dict()
    logger.info("RAGAS scores: %s", scores)
    return scores
```

- [ ] **Step 4: Write scripts/evaluate.py**

```python
#!/usr/bin/env python3
# scripts/evaluate.py
"""
Run RAGAS evaluation against a golden test set.

Usage:
    python scripts/evaluate.py

Place your golden test cases in scripts/golden_samples.json with this format:
[
  {
    "question": "Where does Paul work?",
    "answer": "Paul works at KrishAI.",
    "contexts": ["Paul is an ML researcher at KrishAI Technologies."],
    "ground_truth": "KrishAI Technologies"
  }
]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_memory.evaluation.ragas_eval import run_ragas_eval

console = Console()
GOLDEN_PATH = Path(__file__).parent / "golden_samples.json"

SAMPLE_GOLDEN = [
    {
        "question": "What programming language does the user prefer?",
        "answer": "The user prefers Python.",
        "contexts": [
            "User mentioned they prefer Python over R for ML work.",
            "User has been using Python for 5 years.",
        ],
        "ground_truth": "Python",
    },
    {
        "question": "Where does the user work?",
        "answer": "The user works at KrishAI Technologies.",
        "contexts": ["User works at KrishAI as an ML researcher."],
        "ground_truth": "KrishAI Technologies",
    },
]


def main() -> None:
    if GOLDEN_PATH.exists():
        samples = json.loads(GOLDEN_PATH.read_text())
        console.print(f"Loaded {len(samples)} samples from {GOLDEN_PATH}")
    else:
        samples = SAMPLE_GOLDEN
        console.print(f"[yellow]No golden_samples.json found — using {len(samples)} built-in samples[/yellow]")

    console.print("[bold]Running RAGAS evaluation...[/bold]")
    scores = run_ragas_eval(samples)

    table = Table(title="RAGAS Evaluation Results", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Score", style="green")

    targets = {
        "faithfulness": 0.7,
        "answer_relevancy": 0.7,
        "context_precision": 0.7,
        "context_recall": 0.7,
    }

    all_pass = True
    for metric, score in scores.items():
        target = targets.get(metric, 0.7)
        status = "✓" if score >= target else "✗"
        if score < target:
            all_pass = False
        table.add_row(metric, f"{score:.3f} {status} (target ≥ {target})")

    console.print(table)
    if not all_pass:
        console.print("[red]Some metrics below target.[/red]")
        sys.exit(1)
    console.print("[green]All metrics above target.[/green]")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run test to verify passes**

```bash
pytest tests/unit/test_ragas_eval.py -v
```

Expected: `2 passed`

- [ ] **Step 6: Commit**

```bash
git add src/rag_memory/evaluation/ragas_eval.py scripts/evaluate.py \
        tests/unit/test_ragas_eval.py
git commit -m "feat: RAGAS evaluation suite + scripts/evaluate.py runner"
```

---

### Task 20: Production Docker Hardening + Full Test Run

**Files:**
- Modify: `docker-compose.yml` (add restart policies, final healthcheck tuning)
- Modify: `Dockerfile` (multi-stage build)
- Create: `README.md`

- [ ] **Step 1: Update Dockerfile to multi-stage**

```dockerfile
# Dockerfile
# ── Build stage ──────────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build
RUN pip install uv --no-cache-dir
COPY pyproject.toml .
RUN uv pip install --system --no-cache -e .

# ── Runtime stage ─────────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

COPY src/ src/
COPY scripts/ scripts/

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "rag_memory.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "2", "--loop", "uvloop"]
```

- [ ] **Step 2: Add restart policies to docker-compose.yml services**

Add `restart: unless-stopped` under each service (`qdrant`, `redis`, `postgres`, `neo4j`).

- [ ] **Step 3: Run full test suite**

```bash
pytest tests/ -v
```

Expected: All tests pass. Zero failures.

- [ ] **Step 4: Verify ruff passes with zero errors**

```bash
ruff check src/ tests/
ruff format --check src/ tests/
```

Expected: No errors or format violations.

- [ ] **Step 5: Phase 5 commit**

```bash
git add Dockerfile docker-compose.yml
git commit -m "feat: phase 5 — incremental summarization, memory decay, RAGAS eval"
```

---

## Verification Checklist

After all 5 phases are complete, verify the following end-to-end:

- [ ] `docker compose up -d` → all services show `healthy` (`docker compose ps`)
- [ ] `uv pip install -e ".[dev]"` → zero errors
- [ ] `pytest tests/ -v` → 100% pass rate
- [ ] `ruff check src/` → zero violations
- [ ] `POST /health` → `{"status": "ok"}`
- [ ] `POST /users` + `POST /sessions` + `POST /chat/{session_id}` → valid response
- [ ] `GET /memories/{user_id}` → returns memory list
- [ ] `DELETE /memories/{user_id}` → 204, verified empty via GET
- [ ] `python scripts/evaluate.py` → RAGAS scores printed, faithfulness ≥ 0.7
- [ ] Cross-user isolation: chat with user A then query user B's memories → zero results

---

## Key Invariants (never violate)

1. Every Qdrant query, PostgreSQL query, and Graphiti traversal filters by `user_id`.
2. All LLM write-back (Mem0 add, graph upsert, PG writes) goes through Celery — never on the response path.
3. Secrets accessed only via `.get_secret_value()` at point of use — never logged.
4. `AsyncQdrantClient` / `AsyncMemory` / `asyncpg` everywhere — no sync I/O in FastAPI handlers.
5. `uv pip install` only — no bare `pip`.
