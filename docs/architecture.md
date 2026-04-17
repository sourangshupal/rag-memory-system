# Architecture

## System Overview

The RAG Memory System is a headless REST API that gives a large language model a persistent, multi-tier memory across sessions and users. Each chat turn runs a synchronous retrieval-generation pipeline; all memory writes happen off the critical path via Celery workers.

## Component Diagram

```mermaid
graph TB
    Client["API Client<br/>(curl / app)"]

    subgraph API["FastAPI Process"]
        Routes["Routes<br/>/chat /users /sessions /memories"]
        LG["LangGraph StateGraph<br/>retrieve → generate"]
        Assembler["Context Assembler<br/>token budget enforcement"]
    end

    subgraph Workers["Celery Workers (async)"]
        WB["write_back_turn"]
        SE["process_session_end"]
        IS["run_incremental_summary"]
        DM["decay_old_memories"]
    end

    subgraph Storage["Storage Layer"]
        Redis["Redis<br/>session window + broker"]
        Qdrant["Qdrant<br/>vector store (Mem0)"]
        PG["PostgreSQL<br/>profiles + LangGraph state"]
        Neo4j["Neo4j<br/>temporal knowledge graph"]
    end

    LLM["OpenAI<br/>gpt-4o-mini"]

    Client -->|POST /chat| Routes
    Routes --> LG
    LG -->|retrieve_node| Qdrant
    LG -->|retrieve_node| Neo4j
    LG -->|retrieve_node| PG
    LG --> Assembler
    Assembler --> LLM
    LLM -->|response| Routes
    Routes -->|async .delay()| Workers
    Workers --> Redis
    Workers --> Qdrant
    Workers --> PG
    Workers --> Neo4j
    LG -->|checkpointer| PG
    Routes -->|session buffer| Redis
```

## Per-Turn Data Flow

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI
    participant LG as LangGraph
    participant R as Redis
    participant V as Qdrant (Mem0)
    participant G as Neo4j (Graphiti)
    participant P as PostgreSQL
    participant LLM as gpt-4o-mini
    participant CQ as Celery Queue

    C->>API: POST /chat/{session_id}<br/>X-User-ID header + message body
    API->>LG: ainvoke(AgentState)
    
    par Parallel retrieval (retrieve_node)
        LG->>V: search_memory(query, user_id, top_k=10)
        LG->>G: search_graph(query, num_results=10)
        LG->>P: get_active_facts(user_id)
    end

    LG->>LG: RRF fusion + recency decay → ranked memories
    LG->>P: get_preferences(user_id)
    LG->>LG: assemble_context (token budget)
    LG->>LLM: [system + profile + memories + window + message]
    LLM-->>LG: assistant response
    LG-->>API: AgentState with response

    API-->>C: ChatResponse (sync, immediate)

    opt every summarization_interval turns
        API->>CQ: run_incremental_summary.delay(session_id, turns)
    end

    Note over CQ,P: All write-back is async — never blocks response
```

## Memory Tiers

```mermaid
graph LR
    subgraph T1["Tier 1 — Short-Term (in-session)"]
        RW["Redis sliding window<br/>maxlen=20 turns, TTL=1h"]
        PGC["PG checkpointer<br/>LangGraph state per thread"]
    end

    subgraph T2["Tier 2 — Long-Term Vector"]
        MEM["Mem0 AsyncMemory<br/>add() / search()"]
        QD["Qdrant collection<br/>user_memories<br/>text-embedding-3-large 3072d"]
    end

    subgraph T3["Tier 3 — Temporal Knowledge Graph"]
        GR["Zep Graphiti<br/>add_episode() / search()"]
        N4J["Neo4j 5.18<br/>entity nodes + timestamped edges"]
    end

    subgraph T4["Tier 4 — Relational Profile"]
        PGP["PostgreSQL<br/>users / preferences / facts<br/>session_metadata"]
    end

    T1 -->|session end → Celery| T2
    T1 -->|session end → Celery| T3
    T1 -->|session end → Celery| T4
```

## Retrieval Fusion

```mermaid
flowchart TD
    Q["User query"]
    
    Q --> V["Mem0 vector search<br/>top-10 semantic matches"]
    Q --> G["Graphiti graph search<br/>entity + relation facts"]
    Q --> P["PostgreSQL lookup<br/>active user facts"]

    V --> RRF
    G --> RRF
    P --> RRF

    RRF["RRF fusion<br/>score = Σ 1/(60 + rank)<br/>per result list"]
    RRF --> RD["Recency decay<br/>score × exp(−0.01 × days_old)"]
    RD --> TOP["Top-K ranked memories"]
    TOP --> CTX["Context assembly<br/>1000-token budget"]
```

## Summarization Pipeline

```mermaid
flowchart LR
    TURN["Chat turn N"]
    
    TURN -->|every 5 turns| INC["Incremental summarizer<br/>rolling Redis-backed summary"]
    TURN -->|session end| SE["Session extractor<br/>structured JSON facts"]

    SE --> |facts + prefs| PG["PostgreSQL<br/>user_facts / user_preferences"]
    SE --> |summary text| MEM["Mem0 add()"]
    SE --> |episode| GR["Graphiti add_episode()"]

    INC --> RS["Redis<br/>summary:{session_id}:incremental<br/>TTL = 2 × session TTL"]
```

## Application Startup Sequence

```mermaid
sequenceDiagram
    participant UV as uvicorn
    participant APP as FastAPI lifespan
    participant PG as PostgreSQL
    participant LG as LangGraph
    participant N4J as Neo4j

    UV->>APP: startup
    APP->>PG: init_pool() — asyncpg connection pool
    APP->>PG: run_migrations() — CREATE TABLE IF NOT EXISTS
    APP->>PG: AsyncPostgresSaver.setup() — LangGraph checkpoint tables
    APP->>N4J: build_indices_and_constraints() — Graphiti schema
    APP-->>UV: ready — serving requests

    UV->>APP: shutdown signal
    APP->>N4J: close_graph_store()
    APP->>LG: close_graph() — close PG pool (checkpointer)
    APP->>PG: close_pool() — close asyncpg pool
```

## Token Budget Per Request

| Slot | Content | Budget |
|---|---|---|
| System prompt | Base instructions | 500 tokens |
| User profile | Preferences + active facts | 300 tokens |
| Long-term memories | RRF top-K chunks | 1 000 tokens |
| Sliding window | Last 20 turns | 2 000 tokens |
| Current message | User query | 500 tokens |
| Response reservation | gpt-4o-mini output | 1 000 tokens |
| **Total** | | **5 300 tokens** |

## Key Invariants

1. Every retrieval call filters by `user_id` — no cross-user data leakage.
2. All LLM write-back (Mem0 add, graph upsert, PG writes) goes through Celery — never on the response path.
3. Secrets accessed only via `.get_secret_value()` at point of use — never logged.
4. `AsyncQdrantClient` / `AsyncMemory` / `asyncpg` everywhere — no sync I/O in FastAPI handlers.
5. `uv pip install` only — no bare `pip`.
