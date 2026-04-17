# Getting Started

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.12+ | Managed via `uv` |
| uv | latest | `pip install uv` or `brew install uv` |
| Docker Desktop | 4.x+ | Required for all backing services |
| OpenAI API key | — | `gpt-4o-mini` + `text-embedding-3-large` |

## Installation

### 1. Create the virtual environment

```bash
cd rag-memory-system
uv venv --python 3.12
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
uv pip install -e ".[dev]"
```

This installs both production and development dependencies (pytest, ruff, mypy) in editable mode.

### 3. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your values:

```dotenv
# Required
OPENAI_API_KEY=sk-...

# Optional — defaults work for local Docker setup
OPENAI_LLM_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
OPENAI_EMBEDDING_DIMENSIONS=3072

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION_NAME=user_memories

REDIS_URL=redis://localhost:6379/0
SESSION_TTL_SECONDS=3600

DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag_memory

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=<change-me>

LOG_LEVEL=INFO
ENVIRONMENT=development
MAX_WINDOW_SIZE=20
SUMMARIZATION_INTERVAL=5
```

The only **required** variable is `OPENAI_API_KEY`. All others have working defaults for local development.

## Starting infrastructure

The project uses Docker Compose for all four backing services.

```bash
docker compose up -d
```

This starts:

| Service | Port | Purpose |
|---|---|---|
| Qdrant | 6333, 6334 | Vector store for long-term memory |
| Redis | 6379 | Session window buffer + Celery broker |
| PostgreSQL | 5432 | User profiles, facts, LangGraph state |
| Neo4j | 7474 (HTTP), 7687 (Bolt) | Temporal knowledge graph |

### Verify all services are healthy

```bash
docker compose ps
```

All four services should show `healthy`. Neo4j takes 30–60 seconds on first start (APOC plugin initialization).

```bash
# Check individually
curl http://localhost:6333/healthz          # Qdrant
redis-cli ping                              # Redis → PONG
psql postgresql://postgres:postgres@localhost:5432/rag_memory -c "SELECT 1"
curl http://localhost:7474                  # Neo4j browser
```

## Running the API

### Development (with auto-reload)

```bash
uvicorn rag_memory.main:app --reload --host 0.0.0.0 --port 8000
```

On startup the app will:
1. Create asyncpg connection pool to PostgreSQL
2. Run `CREATE TABLE IF NOT EXISTS` migrations for users, preferences, facts, session_metadata
3. Initialize the LangGraph StateGraph with PostgreSQL checkpointer
4. Connect to Neo4j via Graphiti and build graph indices

You should see rich-formatted logs:

```
INFO     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO     LangGraph StateGraph initialized with PostgreSQL checkpointer
INFO     Graphiti indices and constraints created
```

### Interactive API docs

Once the server is running:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health check**: http://localhost:8000/health

## Running Celery workers

The API dispatches background tasks (memory write-back, summarization) to Celery. For full functionality in development, start a worker in a second terminal:

```bash
source .venv/bin/activate
celery -A rag_memory.memory.writeback.celery_app worker --loglevel=info
```

The worker processes:
- `write_back_turn` — persists individual turns to Mem0
- `process_session_end` — session summarization + entity extraction + graph upsert
- `run_incremental_summary` — rolling summarization every N turns
- `decay_old_memories` — importance score decay (triggered manually)

> **Note:** The API works without a Celery worker running — async tasks will queue in Redis and execute when a worker connects. Chat responses are never blocked by this.

## Running with Docker (production)

```bash
# Build the image
docker build -t rag-memory-system .

# Run the container (requires infrastructure already up)
docker run -p 8000:8000 --env-file .env rag-memory-system
```

## Running tests

```bash
# Full suite
pytest tests/ -v

# Unit tests only (no Docker required)
pytest tests/unit/ -v

# Integration tests (requires Docker services)
pytest tests/integration/ -v
```

All 48 tests use mocked external services and do not require running infrastructure.

## Running the RAGAS evaluation

```bash
python scripts/evaluate.py
```

By default uses two built-in sample questions. To use your own golden set, create `scripts/golden_samples.json`:

```json
[
  {
    "question": "Where does Paul work?",
    "answer": "Paul works at KrishAI Technologies.",
    "contexts": ["Paul is an ML researcher at KrishAI."],
    "ground_truth": "KrishAI Technologies"
  }
]
```

Target scores: ≥ 0.7 on faithfulness, answer relevancy, context precision, context recall.

## Startup flow diagram

```mermaid
flowchart TD
    A["git clone + cd rag-memory-system"] --> B["uv venv --python 3.12"]
    B --> C["source .venv/bin/activate"]
    C --> D["uv pip install -e '.[dev]'"]
    D --> E["cp .env.example .env\nSet OPENAI_API_KEY"]
    E --> F["docker compose up -d"]
    F --> G{All services healthy?}
    G -->|No — wait 60s| F
    G -->|Yes| H["uvicorn rag_memory.main:app --reload"]
    H --> I["Optional: celery worker in second terminal"]
    I --> J["API ready at :8000"]
    J --> K["POST /users → create user"]
    K --> L["POST /sessions → create session"]
    L --> M["POST /chat/{session_id} → chat"]
```

## Troubleshooting

### PostgreSQL connection refused

The API connects to `localhost:5432`. If running the API in Docker alongside the compose stack, use the service name `postgres` instead of `localhost` in `DATABASE_URL`.

### Neo4j takes too long to start

First boot downloads the APOC plugin. Run `docker compose logs -f neo4j` to watch startup. The healthcheck retries 10 times at 15-second intervals (2.5 minutes total).

### `OPENAI_API_KEY` not found

The app will raise `ValidationError` on startup if `OPENAI_API_KEY` is not set. Confirm your `.env` file is in the project root directory (same level as `pyproject.toml`).

### Qdrant collection not found

The Qdrant collection is created lazily by Mem0 on the first `add()` call. If `search()` fails with a "collection not found" error, send a chat message first to trigger the write-back pipeline.
