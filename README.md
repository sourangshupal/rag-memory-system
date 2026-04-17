# RAG Memory System

A production-ready, headless FastAPI chat service with three-tier persistent memory: short-term session context, long-term vector memory, and a temporal knowledge graph.

## What it does

Every chat turn triggers a pipeline that retrieves relevant memories from three sources, fuses them with Reciprocal Rank Fusion, assembles a token-budgeted context, and calls `gpt-4o-mini` to generate a response. All memory writes happen asynchronously via Celery so the response is never blocked.

```
User message → [Redis window] + [Mem0/Qdrant search] + [Graphiti graph] + [PostgreSQL facts]
             → RRF fusion → token-budgeted context → gpt-4o-mini → response
```

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI 0.120+ |
| Orchestration | LangGraph 1.1+ with AsyncPostgresSaver |
| Short-term memory | Redis sliding window (20 turns, TTL 1 h) |
| Long-term vector memory | Mem0 OSS + Qdrant (text-embedding-3-large, 3072 dims) |
| Temporal knowledge graph | Zep Graphiti (`graphiti-core`) + Neo4j 5.18 |
| Relational profile | PostgreSQL 16 + asyncpg |
| Async write-back | Celery 5.4 + Redis broker |
| LLM | gpt-4o-mini |
| Evaluation | RAGAS |
| Package manager | uv |

## Quick start

```bash
# 1. Clone and set up
git clone <repo>
cd rag-memory-system
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

# 2. Configure secrets
cp .env.example .env
# Edit .env — set OPENAI_API_KEY at minimum

# 3. Start infrastructure
docker compose up -d

# 4. Run the API
uvicorn rag_memory.main:app --reload --host 0.0.0.0 --port 8000
```

API is live at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

## Five-minute walkthrough

```bash
# Create a user
USER_ID=$(curl -s -X POST http://localhost:8000/users \
  -H "Content-Type: application/json" \
  -d '{"name":"Paul","email":"paul@example.com"}' | jq -r .user_id)

# Start a session
SESSION_ID=$(curl -s -X POST http://localhost:8000/sessions \
  -H "Content-Type: application/json" \
  -d "{\"user_id\":\"$USER_ID\"}" | jq -r .session_id)

# Chat
curl -X POST "http://localhost:8000/chat/$SESSION_ID" \
  -H "Content-Type: application/json" \
  -H "X-User-ID: $USER_ID" \
  -d '{"message":"I work at KrishAI as an ML researcher"}'

# End the session (triggers async memory write-back)
curl -X DELETE "http://localhost:8000/sessions/$SESSION_ID" \
  -H "X-User-ID: $USER_ID"
```

## Documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | System design, data flow diagrams, memory tiers |
| [Getting Started](docs/getting-started.md) | Full setup guide, environment variables, running locally and in Docker |
| [API Reference](docs/api-reference.md) | All endpoints with request/response examples |
| [Memory System](docs/memory-system.md) | How the three-tier memory works, retrieval fusion, summarization pipeline |

## Running tests

```bash
pytest tests/ -v
```

48 tests across unit and integration suites. All pass with mocked external services.

## Evaluation

```bash
python scripts/evaluate.py
```

Runs RAGAS (faithfulness, answer relevancy, context precision, context recall) against a golden test set. Target: ≥ 0.7 on all metrics.

## License

MIT
