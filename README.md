<div align="center">

# 🧠 RAG Memory System

### A production-ready, multi-tier persistent memory layer for LLM chat applications

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.120+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1+-FF6F00?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.17+-DC143C?style=for-the-badge&logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.18-008CC1?style=for-the-badge&logo=neo4j&logoColor=white)](https://neo4j.com/)
[![Redis](https://img.shields.io/badge/Redis-7.4-DC382D?style=for-the-badge&logo=redis&logoColor=white)](https://redis.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-48%20passing-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)]()
[![uv](https://img.shields.io/badge/uv-package%20manager-5C4EE5?style=for-the-badge)](https://docs.astral.sh/uv/)
[![AWS CDK](https://img.shields.io/badge/AWS%20CDK-2.130+-FF9900?style=for-the-badge&logo=amazon-aws&logoColor=white)](https://aws.amazon.com/cdk/)

<br/>

> **Give your LLM a memory that never forgets.** A headless REST API that provides GPT-4o-mini with short-term session context, long-term semantic memory, and a temporal knowledge graph — all fused together at every turn with sub-second latency.

<br/>

```
┌─────────────────────────────────────────────────────────────────────┐
│  User message → Tier 1 (Redis window)                               │
│               + Tier 2 (Mem0 / Qdrant vector search)               │
│               + Tier 3 (Graphiti / Neo4j knowledge graph)          │
│               + Tier 4 (PostgreSQL structured facts)               │
│                    ↓                                                │
│             RRF Fusion + Recency Decay                              │
│                    ↓                                                │
│          Token-budgeted context assembly                            │
│                    ↓                                                │
│               gpt-4o-mini → Response                               │
│                    ↓                                                │
│    (async) Celery → summarize → extract → write all tiers          │
└─────────────────────────────────────────────────────────────────────┘
```

</div>

---

## ✨ Why this project?

Most LLM chat applications lose everything when a session ends. This project solves that with a **four-tier memory architecture** that mirrors how humans remember things:

| Tier | Analogy | Technology | What it stores |
|---|---|---|---|
| 🟡 **Short-term** | Working memory | Redis sliding window | Last 20 turns of the current session |
| 🔵 **Long-term vector** | Episodic memory | Mem0 + Qdrant | Semantic facts extracted from past sessions |
| 🟢 **Temporal graph** | Episodic + semantic memory | Graphiti + Neo4j | Entities, relations, and how they change over time |
| 🟠 **Relational profile** | Procedural memory | PostgreSQL | Structured user preferences and facts with confidence scores |

**Every response is informed by all four tiers simultaneously**, fused with Reciprocal Rank Fusion and recency decay to surface the most relevant context.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                           FastAPI Process                                │
│                                                                          │
│   POST /chat/{session_id}                                                │
│         │                                                                │
│         ▼                                                                │
│   ┌─────────────────────────────────────────────────────────────┐        │
│   │                   LangGraph StateGraph                      │        │
│   │                                                             │        │
│   │   retrieve_node  ──────────────────────────────────────     │        │
│   │       │                │                   │               │        │
│   │       ▼                ▼                   ▼               │        │
│   │  Mem0/Qdrant    Graphiti/Neo4j        PostgreSQL           │        │
│   │  (vector)       (graph)               (facts)             │        │
│   │       │                │                   │               │        │
│   │       └────────────────┴───────────────────┘               │        │
│   │                        │                                    │        │
│   │              RRF Fusion + Recency Decay                     │        │
│   │                        │                                    │        │
│   │              Context Assembler (token budget)               │        │
│   │                        │                                    │        │
│   │               generate_node → gpt-4o-mini                  │        │
│   └─────────────────────────────────────────────────────────────┘        │
│         │                                                                │
│         ▼                                                                │
│   Response (sync, immediate)          Celery queue (async write-back)   │
└──────────────────────────────────────────────────────────────────────────┘
```

📐 Full architecture diagrams, data flow, and memory tier details are in [`docs/architecture.md`](docs/architecture.md).

---

## 🚀 Quick Start

### Prerequisites

| Tool | Version | Install |
|---|---|---|
| Python | 3.12+ | — |
| uv | latest | `pip install uv` or `brew install uv` |
| Docker Desktop | 4.x+ | [docker.com](https://www.docker.com/products/docker-desktop/) |
| OpenAI API key | — | [platform.openai.com](https://platform.openai.com/) |

### 1️⃣ Clone and install

```bash
git clone https://github.com/sourangshupal/rag-memory-system.git
cd rag-memory-system

uv venv --python 3.12
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

uv pip install -e ".[dev]"
```

### 2️⃣ Configure environment

```bash
cp .env.example .env
```

Open `.env` and set your OpenAI API key — that's the only **required** value:

```dotenv
OPENAI_API_KEY=sk-...            # ← required
```

Everything else has working defaults for the local Docker setup.

### 3️⃣ Start all backing services

```bash
docker compose up -d
```

This starts Qdrant (vector store), Redis (session buffer + Celery broker), PostgreSQL (profiles + LangGraph state), and Neo4j (knowledge graph). Wait for all 4 to show `healthy`:

```bash
docker compose ps
```

### 4️⃣ Run the API

```bash
uvicorn rag_memory.main:app --reload --host 0.0.0.0 --port 8000
```

### 5️⃣ (Optional) Start a Celery worker

The API works without a worker — tasks queue in Redis and execute when a worker connects. For full async memory write-back in development:

```bash
celery -A rag_memory.memory.writeback.celery_app worker --loglevel=info
```

**🎉 API is live at `http://localhost:8000`**
Interactive docs: `http://localhost:8000/docs`

---

## 💬 Five-Minute Walkthrough

```bash
# 1. Create a user
USER_ID=$(curl -s -X POST http://localhost:8000/users \
  -H "Content-Type: application/json" \
  -d '{"name":"Paul","email":"paul@example.com"}' | jq -r .user_id)

echo "User ID: $USER_ID"

# 2. Start a session
SESSION_ID=$(curl -s -X POST http://localhost:8000/sessions \
  -H "Content-Type: application/json" \
  -d "{\"user_id\":\"$USER_ID\"}" | jq -r .session_id)

echo "Session ID: $SESSION_ID"

# 3. Chat (the API will remember this across future sessions)
curl -X POST "http://localhost:8000/chat/$SESSION_ID" \
  -H "Content-Type: application/json" \
  -H "X-User-ID: $USER_ID" \
  -d '{"message":"I work at KrishAI as an ML researcher and prefer Python over R."}'

# 4. Ask a follow-up in the same session
curl -X POST "http://localhost:8000/chat/$SESSION_ID" \
  -H "Content-Type: application/json" \
  -H "X-User-ID: $USER_ID" \
  -d '{"message":"What language should I use for my next project?"}'
# → Response will reference Python based on what you just said

# 5. End session → triggers async memory write-back to all tiers
curl -X DELETE "http://localhost:8000/sessions/$SESSION_ID" \
  -H "X-User-ID: $USER_ID"

# 6. Start a NEW session — memory persists across sessions!
SESSION_ID2=$(curl -s -X POST http://localhost:8000/sessions \
  -H "Content-Type: application/json" \
  -d "{\"user_id\":\"$USER_ID\"}" | jq -r .session_id)

curl -X POST "http://localhost:8000/chat/$SESSION_ID2" \
  -H "Content-Type: application/json" \
  -H "X-User-ID: $USER_ID" \
  -d '{"message":"What do you know about me?"}'
# → "You work at KrishAI as an ML researcher and prefer Python over R."

# 7. Inspect stored memories
curl "http://localhost:8000/memories/$USER_ID" | jq .
```

---

## 🗺️ How Memory Works

### Retrieval Fusion (every chat turn)

When a message arrives, the system fans out to all three retrieval sources **in parallel**, then merges results using Reciprocal Rank Fusion with recency decay:

```
score(item) = Σ [1 / (60 + rank_i)] × exp(−0.01 × days_old)
              across all source lists
```

Items appearing in multiple sources are naturally boosted. Recent memories dominate over old ones.

### Session Write-Back (async, never blocks responses)

When a session ends:
1. 🤖 LLM extracts structured facts + preferences from the full conversation
2. 📝 Summary → Mem0 (Qdrant vector store)
3. 🗃️ Facts → PostgreSQL `user_facts` table (with supersession — newer facts overwrite older ones)
4. ⚙️ Preferences → PostgreSQL `user_preferences` (confidence-weighted upsert)
5. 🕸️ Episode → Neo4j knowledge graph (timestamped, enables temporal reasoning)

### Incremental Summarization

Every 5 turns during a long session, a rolling summary is maintained in Redis so very long conversations never exceed the LLM context window.

📖 Full details: [`docs/memory-system.md`](docs/memory-system.md)

---

## 📡 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `POST` | `/users` | Create a user, get `user_id` |
| `POST` | `/sessions` | Start a new chat session |
| `POST` | `/chat/{session_id}` | Send a message, get a response |
| `DELETE` | `/sessions/{session_id}` | End session, trigger memory write-back |
| `GET` | `/memories/{user_id}` | List all stored memories (debug) |
| `DELETE` | `/memories/{user_id}` | Right-to-forget: cascade delete all user data |

📖 Full reference with request/response schemas: [`docs/api-reference.md`](docs/api-reference.md)

---

## 🧪 Testing

```bash
# Full suite (48 tests — no running infrastructure required)
pytest tests/ -v

# Unit tests only
pytest tests/unit/ -v

# Integration tests
pytest tests/integration/ -v
```

All tests use mocked external services and run in isolation.

```
======================== 48 passed in 3.65s ========================
```

### RAGAS Evaluation

Measure RAG quality with automated metrics (faithfulness, answer relevancy, context precision, context recall):

```bash
python scripts/evaluate.py
```

Target scores: **≥ 0.7** on all metrics. Provide your own golden test set in `scripts/golden_samples.json`.

---

## ⚙️ Configuration

All configuration is via `.env` / environment variables. Every setting has a working default for local development — only `OPENAI_API_KEY` is required.

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | **Required.** Your OpenAI key |
| `OPENAI_LLM_MODEL` | `gpt-4o-mini` | LLM for generation + extraction |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model |
| `OPENAI_EMBEDDING_DIMENSIONS` | `3072` | Embedding dimensions |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant vector store |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis for sessions + Celery |
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/rag_memory` | PostgreSQL |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j for the knowledge graph |
| `NEO4J_PASSWORD` | `password` | Neo4j password |
| `MAX_WINDOW_SIZE` | `20` | Sliding window size (turns) |
| `SUMMARIZATION_INTERVAL` | `5` | Trigger incremental summarization every N turns |
| `SESSION_TTL_SECONDS` | `3600` | Redis session expiry |

---

## 🛠️ Tech Stack

<div align="center">

| Layer | Technology | Why |
|---|---|---|
| 🌐 **API** | FastAPI 0.120+ | Async-native, automatic OpenAPI docs |
| 🔀 **Orchestration** | LangGraph 1.1+ | Stateful graph with PostgreSQL checkpointer — survives restarts |
| ⚡ **Short-term memory** | Redis 7.4 | Sub-millisecond session window, TTL-based expiry |
| 🔍 **Vector memory** | Mem0 OSS + Qdrant | Deduplication + merging on write; cosine HNSW on read |
| 🕸️ **Knowledge graph** | Graphiti + Neo4j 5.18 | Temporal entity reasoning — "user changed jobs last month" |
| 🗃️ **Relational profile** | PostgreSQL 16 + asyncpg | Confidence-weighted fact supersession and preference upsert |
| 🔄 **Async workers** | Celery 5.4 | Write-back never blocks the response path |
| 🤖 **LLM** | gpt-4o-mini | Generation, extraction, summarization |
| 📊 **Embeddings** | text-embedding-3-large | 3072-dim cosine embeddings |
| 📏 **Evaluation** | RAGAS 0.4+ | Faithfulness, relevancy, precision, recall |
| 📦 **Package manager** | uv | Fast, deterministic, PEP 517 compliant |

</div>

---

## ☁️ AWS Deployment

A full AWS CDK v2 (Python) infrastructure is included in the `cdk/` directory — 5 stacks, 3 environment configs (dev / staging / prod):

```
NetworkStack → SecurityStack → DataStack → ComputeStack → ObservabilityStack
```

| Local service | AWS service |
|---|---|
| Redis | ElastiCache for Redis 7 (Cluster Mode OFF) |
| PostgreSQL | Aurora PostgreSQL Serverless v2 + RDS Proxy |
| Qdrant | ECS Fargate + Amazon EFS |
| Neo4j | EC2 `r6i.large` + EBS `gp3` |
| FastAPI API | ECS Fargate + Application Load Balancer + WAF |
| Celery workers | ECS Fargate Spot (80/20 split) |

**Estimated monthly cost:**

| Environment | Estimate |
|---|---|
| 🧪 Dev | ~$350–450/month |
| 🔬 Staging | ~$700–900/month |
| 🚀 Production | ~$2,200–2,800/month |

**Deploy:**

```bash
cd cdk
pip install -r requirements.txt
cdk bootstrap aws://ACCOUNT/REGION
cdk deploy --all --context env=dev
```

📖 Full deployment guide: [`docs/aws-deployment-steps.md`](docs/aws-deployment-steps.md)
📐 Architecture reference: [`docs/deployment-aws.md`](docs/deployment-aws.md)

---

## 📁 Project Structure

```
rag-memory-system/
├── 📄 pyproject.toml              # All dependencies + tool config
├── 🐳 docker-compose.yml          # Qdrant, Redis, PostgreSQL, Neo4j
├── 🐳 Dockerfile                  # Multi-stage production image
├── ⚙️ buildspec-build.yml         # CodeBuild: test → build → push ECR
├── ⚙️ buildspec-migrate.yml       # CodeBuild: run DB migrations
│
├── src/rag_memory/
│   ├── config.py                  # pydantic-settings — all env vars
│   ├── main.py                    # FastAPI app factory + lifespan
│   ├── api/
│   │   ├── routes.py              # All route handlers
│   │   └── schemas.py             # Pydantic request/response models
│   ├── chat/
│   │   ├── state.py               # AgentState TypedDict
│   │   ├── nodes.py               # retrieve_node + generate_node
│   │   └── graph.py               # LangGraph StateGraph + checkpointer
│   ├── memory/
│   │   ├── client.py              # Mem0 AsyncMemory factory
│   │   ├── assembler.py           # Token budget enforcement
│   │   ├── retriever.py           # RRF fusion + recency decay
│   │   └── writeback.py           # Celery tasks
│   ├── summarization/
│   │   ├── session.py             # Session-end structured extraction
│   │   ├── incremental.py         # Rolling N-turn summarizer
│   │   └── profile.py             # Weekly user profile roll-up
│   ├── graph/
│   │   └── zep_client.py          # Graphiti / Neo4j client
│   ├── profile/
│   │   ├── models.py              # SQL schema + migrations
│   │   └── repository.py          # asyncpg CRUD
│   └── evaluation/
│       └── ragas_eval.py          # RAGAS pipeline runner
│
├── tests/
│   ├── unit/                      # 30 unit tests (no infra required)
│   └── integration/               # 18 integration tests (mocked)
│
├── scripts/
│   └── evaluate.py                # RAGAS CLI runner
│
├── cdk/                           # AWS CDK infrastructure (Python)
│   ├── app.py                     # CDK app entry point
│   ├── config/                    # dev.json, staging.json, prod.json
│   └── stacks/
│       ├── network_stack.py       # VPC, subnets, VPC endpoints
│       ├── security_stack.py      # IAM, SGs, Secrets Manager, KMS, WAF
│       ├── data_stack.py          # Aurora, ElastiCache, EFS, Neo4j EC2
│       ├── compute_stack.py       # ECS, ALB, auto-scaling, Lambda metric
│       └── observability_stack.py # Dashboards, alarms, SNS
│
└── docs/
    ├── architecture.md            # System design + Mermaid diagrams
    ├── getting-started.md         # Full local setup guide
    ├── api-reference.md           # All endpoints documented
    ├── memory-system.md           # Memory tier deep-dive
    ├── deployment-aws.md          # AWS architecture reference
    └── aws-deployment-steps.md    # Step-by-step deploy guide
```

---

## 🔐 Security

- **User isolation** — every Qdrant query, PostgreSQL query, and graph traversal filters by `user_id`. Cross-user data leakage is impossible at the search level.
- **Secrets** — all credentials stored in `SecretStr` (pydantic). Never logged. Accessed via `.get_secret_value()` at point of use only.
- **Async everywhere** — `AsyncQdrantClient`, `AsyncMemory`, `asyncpg` — no sync I/O in FastAPI handlers.
- **Right-to-forget** — `DELETE /memories/{user_id}` cascades across Qdrant, PostgreSQL, and session state.
- **AWS** — Secrets Manager + KMS encryption, WAF on ALB, no public IPs in data or app tiers.

---

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. **Fork** the repository
2. **Create a branch** — `git checkout -b feat/your-feature`
3. **Write tests first** — the project follows TDD; add tests in `tests/unit/` or `tests/integration/`
4. **Implement** your change
5. **Verify everything passes**:
   ```bash
   pytest tests/ -v
   ruff check src/
   ruff format --check src/
   ```
6. **Commit** with a descriptive message
7. **Open a Pull Request**

### Development philosophy

- All LLM write-back goes through Celery — never on the response path
- Every retrieval call must filter by `user_id`
- Secrets accessed only via `.get_secret_value()` — never logged
- `uv pip install` only — no bare `pip`
- Async I/O throughout — no `asyncio.get_event_loop().run_until_complete()` in FastAPI handlers

---

## 📚 Documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | System design, component diagram, per-turn data flow |
| [Getting Started](docs/getting-started.md) | Full setup guide — local, Docker, troubleshooting |
| [API Reference](docs/api-reference.md) | Every endpoint with curl examples and Python snippets |
| [Memory System](docs/memory-system.md) | Four-tier memory deep-dive, RRF fusion, summarization pipeline |
| [AWS Architecture](docs/deployment-aws.md) | Production AWS architecture with Mermaid diagrams |
| [AWS Deploy Guide](docs/aws-deployment-steps.md) | Step-by-step deployment — secrets, CDK, smoke tests |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Built with ❤️ using Python 3.12 · FastAPI · LangGraph · Mem0 · Qdrant · Graphiti · Neo4j · Celery · AWS CDK

⭐ **Star this repo** if you find it useful!

</div>
