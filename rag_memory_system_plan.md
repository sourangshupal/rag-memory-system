# RAG-Based Memory System — Implementation Plan

> **Author:** Paul (KrishAI Technologies / USD)
> **Date:** April 2026
> **Purpose:** Production implementation plan for a multi-tier RAG memory system with short-term, long-term, and summarization layers for a personalized chat application.

---

## Table of Contents

1. [Why Standard RAG Is Not Enough](#1-why-standard-rag-is-not-enough)
2. [Architecture Overview](#2-architecture-overview)
3. [Tier 1 — Short-Term Memory](#3-tier-1--short-term-memory)
4. [Tier 2 — Long-Term Memory](#4-tier-2--long-term-memory)
5. [Tier 3 — Summarization and Consolidation Pipeline](#5-tier-3--summarization-and-consolidation-pipeline)
6. [Retrieval Fusion Strategy](#6-retrieval-fusion-strategy)
7. [Context Assembly and Prompt Injection](#7-context-assembly-and-prompt-injection)
8. [Memory Write-Back Strategy](#8-memory-write-back-strategy)
9. [Open-Source Tools](#9-open-source-tools)
10. [Enterprise and Paid Tools](#10-enterprise-and-paid-tools)
11. [Recommended Production Stack](#11-recommended-production-stack)
12. [Data Schemas and Storage Design](#12-data-schemas-and-storage-design)
13. [Multi-Session Identity and User Scoping](#13-multi-session-identity-and-user-scoping)
14. [Privacy, Forgetting, and Data Governance](#14-privacy-forgetting-and-data-governance)
15. [Evaluation Framework](#15-evaluation-framework)
16. [Phased Rollout Plan](#16-phased-rollout-plan)
17. [Key Design Decisions Summary](#17-key-design-decisions-summary)

---

## 1. Why Standard RAG Is Not Enough

Traditional RAG is fundamentally read-only. The model retrieves context from a static knowledge base, generates a response, and forgets everything. The next conversation starts from scratch. This is acceptable for document Q&A use cases, but it is a critical failure for personalized chat applications where:

- The user expects the assistant to remember their name, preferences, ongoing projects, and past decisions.
- The assistant needs to reason across multiple sessions spanning days or weeks.
- Knowledge is dynamic — facts change, users update their goals, and old information becomes stale.

The solution is a bidirectional, tiered memory architecture. Each user interaction reads from memory and writes back into it. The architecture distinguishes between three fundamentally different types of memory:

| Memory Type | Scope | Duration | Storage Medium |
|---|---|---|---|
| Short-term | In-session working context | Minutes to hours | In-process + Redis |
| Long-term | Cross-session persistent knowledge | Weeks to years | Vector DB + Graph DB + RDBMS |
| Procedural | How the agent should behave per user | Persistent | System prompt + profile store |

---

## 2. Architecture Overview

The system has five logical layers that work in sequence on every user turn:

```
User message / query
        │
        ▼
Memory Orchestrator (LangGraph StateGraph)
        │               │
        ▼               ▼
Short-Term Memory   Long-Term Memory
(Tier 1)            (Tier 2)
        │               │
        └───────┬───────┘
                ▼
  Summarization & Consolidation Pipeline
  (Tier 3 — runs async on session end)
                │
                ▼
      Hybrid Retrieval Fusion
      (BM25 + Dense + Graph)
                │
                ▼
    Context Assembly & Compression
                │
                ▼
           LLM Response
                │
         (write-back loop)
                │
                ▼
      Long-Term Memory update
```

**Key principle:** reading from memory is synchronous (on the critical path of the user response). Writing to long-term memory is always asynchronous (off the critical path, triggered by a background job or session end event).

---

## 3. Tier 1 — Short-Term Memory

Short-term memory is in-session, ephemeral state. Its job is to give the LLM a coherent conversational window without exceeding the context budget. It has three sub-components.

### 3.1 Sliding Window Buffer

- Keep the last `k` conversation turns in memory as a structured list of message objects.
- Recommended starting value: `k = 10–20` turns.
- On every new turn: append the new `(user, assistant)` message pair, then pop the oldest pair if the list exceeds `k`.
- This is the "working memory" of the system — zero latency, zero infrastructure.
- Each item in the buffer should carry: `role`, `content`, `timestamp`, `session_id`, `turn_index`.

**When to use:** always — this is the baseline for every chat application regardless of other tiers.

**Tuning guidance:** a higher `k` gives more coherent conversations but consumes more tokens. Start at 10 and tune upward based on your token budget and observed coherence quality.

### 3.2 Redis Session Store

- Store the current session's conversation buffer in Redis, keyed as `session:{user_id}:{session_id}`.
- Set a TTL of 30–60 minutes of inactivity (auto-expire idle sessions).
- On every turn: read the buffer from Redis, append the new turn, write back.
- Redis provides sub-millisecond read/write latency and supports pub/sub for real-time features (typing indicators, multi-device sync).
- Structure the Redis value as a serialized JSON list of message objects.

**Why Redis over in-process memory:** stateless deployment — any server instance can pick up the session because state is externalized. Mandatory for horizontal scaling.

**Additional Redis use cases in this system:**
- Caching the most recent retrieval results for repeated queries (semantic cache with a short TTL).
- Rate-limiting memory write operations per user.
- Pub/sub for session lifecycle events (session_started, session_ended, memory_updated).

### 3.3 Session Checkpoint Store (LangGraph)

- LangGraph's `StateGraph` with a persistent checkpointer (PostgreSQL or SQLite backend) stores the full agent state at every super-step.
- This includes: conversation history, tool call results, intermediate reasoning steps, active plan state, current entity slots.
- On crash or interruption, the agent resumes exactly where it left off.
- The checkpoint also acts as the trigger for the async summarization pipeline: when a session is marked `completed`, the checkpoint payload is handed off to the Tier 3 pipeline.

**What a checkpoint captures:**
- Raw message history for this session.
- Tool call history and results.
- Current working memory (entity slots, active topic, pending clarifications).
- Retrieval audit log (which memories were retrieved and used).

---

## 4. Tier 2 — Long-Term Memory

Long-term memory is cross-session, persistent knowledge about the user. It is what transforms a generic chatbot into a personalized assistant. It has three parallel sub-stores, each serving a different type of knowledge.

### 4.1 Vector Store — Episodic and Semantic Memory

**Purpose:** store and semantically retrieve summaries of past conversations and extracted knowledge chunks.

**What gets stored here:**
- Session-level summaries produced by the Tier 3 pipeline.
- Extracted knowledge chunks (user preferences, stated goals, significant facts).
- User-generated content that should be retrievable later (documents they shared, tasks they defined).

**Schema per stored memory object:**
- `memory_id` — UUID
- `user_id` — foreign key (mandatory, used as a partition/filter key on every query)
- `session_id` — the originating session
- `content` — the text of the memory
- `memory_type` — one of: `session_summary`, `preference`, `fact`, `task`, `document_chunk`
- `embedding` — the vector encoding of `content`
- `importance_score` — float 0–1, used for decay and retrieval ranking
- `created_at`, `last_accessed_at` — timestamps
- `source_turns` — list of turn indices from the originating session

**Retrieval strategy:**
- Embed the current user query with the same embedding model used at index time.
- Run ANN search filtered by `user_id == X` and optionally by `memory_type`.
- Return top-k results (k=5 to 10), ranked by combined relevance + recency score.

**Recommended tools:** Zilliz Cloud (managed Milvus), pgvector on PostgreSQL (simpler, colocated with your relational store).

### 4.2 Temporal Knowledge Graph — Entity and Relation Memory

**Purpose:** store structured facts about the user as a graph of entities and time-stamped relationships.

**Why a graph:** relational facts have a temporal dimension and are interconnected. "Paul works at KrishAI" is a fact — but it has a valid-from date. "Paul teaches at USD" is a second fact. The relationship between these two facts (concurrent roles) is itself meaningful. A graph captures this naturally; a flat table does not.

**What gets stored here:**
- User entity node: `(User {id: user_id, name: ..., created_at: ...})`
- Preference nodes: `(Topic), (Tool), (Style)`
- Relation edges with timestamps: `(User)-[:PREFERS {since: ...}]->(Topic)`, `(User)-[:WORKS_AT {from: ..., to: ...}]->(Company)`
- Event nodes for significant occurrences: `(User)-[:COMPLETED]->(Task {name: ..., date: ...})`

**Temporal handling:**
- When a fact changes (user updates their role), do not delete the old edge — add a `to` timestamp to it and create a new edge. This preserves the full history.
- At retrieval time, filter by `to IS NULL OR to > now()` to get current facts, or query without the filter to get historical context.

**Retrieval strategy:**
- Extract named entities from the current user query using NER.
- Traverse the graph from the `User` node to those entity nodes.
- Return the most recently valid relationships and their connected facts.

**Recommended tools:** Zep Graphiti (open-source, built for this use case), Neo4j Aura (managed), FalkorDB (lightweight, Redis-compatible).

### 4.3 Relational Store — Structured Profile and Fact Memory

**Purpose:** store structured, queryable facts that need precise lookup — not semantic search.

**What gets stored here:**
- `users` table: `user_id`, `name`, `email`, `created_at`, `preferred_language`, `timezone`.
- `user_preferences` table: `user_id`, `preference_key`, `preference_value`, `confidence`, `updated_at`. Example: `{user_id: X, preference_key: "response_style", preference_value: "technical_deep_dive", confidence: 0.9}`.
- `user_facts` table: `user_id`, `fact_key`, `fact_value`, `source_session`, `created_at`, `superseded_at`. This is the ground truth for extracted facts.
- `session_metadata` table: `session_id`, `user_id`, `start_time`, `end_time`, `turn_count`, `summary_id`, `status`.
- `memory_access_log` table: `memory_id`, `accessed_at`, `query_embedding_hash`. Used for updating `last_accessed_at` and importance decay.

**Why colocate with pgvector:** you can run a hybrid query — exact match on `user_id` and `preference_key` combined with a vector similarity search on `content` — in a single SQL query. This eliminates a round-trip.

**Recommended tools:** PostgreSQL with the `pgvector` extension.

---

## 5. Tier 3 — Summarization and Consolidation Pipeline

This is the pipeline that converts short-term session content into durable long-term memory. It runs asynchronously — always off the critical path of the user response.

**Trigger events:**
- Session end (user explicitly closes the session or the Redis TTL fires).
- Rolling trigger: every N=5 turns within an active session (for incremental summarization only).
- Manual trigger: admin or user-initiated memory consolidation.

### 5.1 Incremental Summarization

**Runs:** every N turns within a live session.

**Process:**
1. Retrieve the current running summary from Redis (or start with an empty string for the first N turns).
2. Append the last N turns to the running summary.
3. Call the LLM with prompt: "Given the previous summary and the following new turns, produce an updated concise summary that preserves all important facts, user preferences, and open questions."
4. Store the updated running summary back in Redis.
5. If the session ends, this running summary becomes the input for session-level summarization.

**Key design choices:**
- Keep the incremental summary under 500 tokens to avoid it dominating the context budget.
- Mark information that should be treated as high-priority (user explicitly said "remember this") with a special tag so downstream extraction treats it with higher confidence.

### 5.2 Session-Level Summarization

**Runs:** on session end, takes the final incremental summary + the last batch of raw turns.

**Process:**
1. Retrieve the session's final incremental summary and the raw turn archive from the checkpoint store.
2. Call the LLM with a structured extraction prompt targeting: key discussion topics, decisions made, open questions, user preferences revealed, facts stated, tasks defined.
3. Store the session summary as a new vector in Tier 2 (type: `session_summary`).
4. Write `session_metadata` record to PostgreSQL with `status = completed` and `summary_id` pointing to the stored vector.

**Output format:** a structured JSON object with fields for `summary_text`, `key_topics[]`, `extracted_facts[]`, `open_questions[]`, `preferences_updated[]`.

### 5.3 Hierarchical Summarization — User-Level Roll-Up

**Runs:** periodically (e.g., weekly) or when session count for a user exceeds a threshold (e.g., 10 new sessions since last roll-up).

**Process:**
1. Retrieve all session-level summaries for the user from the past N days.
2. Call the LLM with a prompt to synthesize a durable user-level summary: "Given these session summaries, produce a concise profile of this user's goals, preferences, domain expertise, ongoing projects, and recurring topics."
3. Store the user-level summary as a single vector entry (type: `user_profile_summary`).
4. Update the `users` table with a `profile_summary_id` pointing to this entry.
5. This user-level summary is always included in the retrieval context for new sessions (high-priority slot in the context budget).

### 5.4 Entity and Fact Extraction

**Runs:** on session end, in parallel with session-level summarization.

**Process:**
1. Run an NER pass over the session's raw turns and the produced session summary.
2. Extract structured triples: `(subject, relation, object)` — e.g., `(user, prefers, Python)`, `(user, currently_working_on, "multimodal RAG pipeline")`, `(user, works_at, "KrishAI Technologies")`.
3. For each extracted triple:
   - If the relation already exists in the knowledge graph with the same object: update the `last_confirmed_at` timestamp (corroboration signal).
   - If the relation exists with a different object: close the old edge (add `to` timestamp) and create a new edge.
   - If the relation is new: create the node and edge.
4. Write extracted facts to the `user_facts` table in PostgreSQL.
5. Update `user_preferences` table for any preference-type facts.

**Confidence scoring:** not all extractions are equal. Weight by: explicit user statement ("I prefer X") = 0.95 confidence; implied preference (repeatedly chose option X) = 0.6 confidence; single mention = 0.4 confidence. Store confidence in the graph edge and the fact table row.

---

## 6. Retrieval Fusion Strategy

When a new user query arrives, retrieval runs across all tiers in parallel. The results are fused into a single ranked candidate list before context assembly.

### 6.1 Retrieval Sources and Signals

| Source | Type | Signal | Weight |
|---|---|---|---|
| Sliding window buffer | Exact (in-process) | Recency | Always included |
| Redis session cache | Semantic (recent) | Query similarity to cached results | TTL-gated |
| Vector store (Zilliz) | Semantic (long-term) | Cosine similarity to query embedding | 0.5 |
| Knowledge graph (Zep) | Structured traversal | Entity overlap with query | 0.3 |
| PostgreSQL fact table | Exact lookup | Preference key match | 0.2 |
| User-level summary | Always included | User profile relevance | High-priority slot |

### 6.2 Fusion Algorithm — Reciprocal Rank Fusion (RRF)

RRF combines multiple ranked lists into a single list without requiring score normalization. For each candidate memory chunk `d`:

```
RRF_score(d) = Σ_r [ 1 / (k + rank_r(d)) ]
```

where `k = 60` (standard constant), and `rank_r(d)` is the rank of `d` in result list `r`.

After RRF scoring, apply a **recency decay** multiplier:

```
final_score = RRF_score × e^(-λ × days_since_created)
```

where `λ = 0.01` (slow decay — a memory from 3 months ago retains ~75% of its score).

### 6.3 Retrieval Filters Applied Before Fusion

Every retrieval call must apply these filters before scoring:

- `user_id == current_user_id` — mandatory partition filter.
- `superseded_at IS NULL` — exclude stale/overridden facts.
- `importance_score >= 0.2` — exclude very low-confidence memories.
- Optional: `memory_type IN [...]` — if the query classifier determines the query is about a specific memory type (e.g., "what tasks do I have open?" targets only `task` type memories).

### 6.4 Query Classification

Before retrieval, run a lightweight query classifier (can be a simple LLM call with a structured prompt) to determine:

- **Query type:** factual lookup, preference inquiry, task status, general conversation, emotional support.
- **Temporal scope:** is the user asking about something current, historical, or future?
- **Entity targets:** which entities in the user's knowledge graph are relevant?

The classifier output routes the retrieval strategy: a factual lookup query emphasizes the graph and relational store; a conversational query emphasizes the vector store; a task query filters by `memory_type = task`.

---

## 7. Context Assembly and Prompt Injection

After retrieval fusion produces a ranked candidate list, context assembly selects what actually goes into the LLM prompt and in what order.

### 7.1 Token Budget Allocation

Define a total token budget for the memory context block (separate from the user's document context in a RAG pipeline). A reasonable starting allocation for a 128k-context model:

| Slot | Content | Token budget |
|---|---|---|
| System prompt | Base instructions | 500–1000 |
| User profile summary | User-level roll-up summary | 200–400 |
| Short-term buffer | Last k turns | 1000–3000 |
| Long-term memories | Top retrieved chunks | 500–1500 |
| Document context | Retrieved RAG chunks | 2000–8000 |
| Response reservation | For LLM output | 1000–2000 |

### 7.2 Injection Order

Inject memory into the prompt in this order (most reliable context positioning for LLMs):

1. **System prompt** — base persona and instructions.
2. **User profile block** — always injected, static per session: "About this user: {user_level_summary}. Known preferences: {top_preferences}."
3. **Relevant long-term memories** — injected as a `<memory>` block with source annotations: "From a conversation on {date}: {memory_content}."
4. **Conversation window** — the most recent k turns.
5. **Document context** — retrieved RAG chunks from external knowledge base (if applicable).
6. **Current user message** — the new query.

### 7.3 Context Compression Strategies

When retrieved content exceeds the token budget, apply these techniques in order:

1. **Truncation by rank:** drop the lowest-scoring memories first. Never truncate the user profile block or the recent conversation window.
2. **Summary substitution:** if a long session summary exceeds its token allocation, call the LLM to produce a shorter version of that summary on the fly.
3. **Selective entity injection:** instead of injecting full memory chunks, inject only the extracted facts relevant to the current query (from the graph traversal results). Much more token-efficient.

---

## 8. Memory Write-Back Strategy

Every LLM response is a potential source of new memory. The write-back loop extracts new knowledge from the response and routes it back into the appropriate Tier 2 stores.

### 8.1 What to Write Back

| Signal | Source | Destination |
|---|---|---|
| New explicit preference ("I prefer X") | User message or assistant confirmation | `user_preferences` table + graph edge |
| Corrected fact ("Actually, I moved to...") | User message | Supersede old fact in graph, insert new fact |
| Completed task | User message ("I finished X") | Update task memory, set `completed_at` |
| New topic introduction | Entire turn | Incremental summarization trigger |
| User feedback on a response | Thumbs up/down signal | Update `importance_score` of memories that were injected into that response |

### 8.2 Async Write-Back Architecture

- All write-back operations are enqueued as background jobs (use Celery with Redis broker, or LangGraph's background task support).
- The LLM response is returned to the user immediately — writes never block the response.
- On job failure, use exponential backoff with a dead-letter queue. Failed memory writes should be logged and retried — losing a memory write silently is worse than a delayed write.

### 8.3 Conflict Resolution

When a new extracted fact contradicts an existing stored fact:

1. If confidence of new fact > confidence of existing fact × 1.5: supersede the old fact, create new fact.
2. If confidence is similar: flag as `conflicting`, store both, and surface the conflict in the user-level summary for the agent to clarify in a future turn ("I remember you mentioned X — has that changed?").
3. If the user explicitly corrects ("I told you X, but it's actually Y"): always supersede, confidence = 1.0.

---

## 9. Open-Source Tools

### Mem0

- **GitHub stars:** ~48k
- **License:** Apache 2.0
- **What it does:** a complete memory management SDK with LLM-based extraction, vector store integration, and an optional knowledge graph layer. Provides a clean `add_memory(message, user_id)` and `search_memory(query, user_id)` API.
- **Strengths:** drop-in integration with LangGraph, CrewAI, and OpenAI SDK; automatic memory compression (up to 80% token reduction claimed); graph memory on the Pro plan.
- **Weaknesses:** LLM-based extraction means it can silently drop context the model deems unimportant; self-hosted version lacks some cloud-only graph features.
- **Best for:** teams that want a managed, production-ready memory layer with minimal wiring.
- **Benchmark:** 66.9% accuracy on LoCoMo at 1.4s average latency.

### Letta (formerly MemGPT)

- **GitHub stars:** ~35k
- **License:** Apache 2.0
- **What it does:** treats the LLM like an operating system. Three memory tiers: core memory (always in-context), archival memory (external vector store), recall memory (conversation history). The agent itself manages what moves between tiers.
- **Strengths:** agent autonomy over its own memory; can handle documents far exceeding the context window; strong for long-running autonomous tasks.
- **Weaknesses:** more complex to configure than Mem0; the agent-driven memory management can be unpredictable in production.
- **Best for:** autonomous agents and agentic workflows where the agent itself needs to decide what to remember.

### LangMem SDK (LangChain)

- **GitHub stars:** part of LangChain ecosystem (~95k stars)
- **License:** MIT
- **What it does:** LangChain's native memory SDK. Supports three memory types: episodic (past interactions), semantic (facts and preferences), and procedural (agent self-updating its own system instructions).
- **Strengths:** zero-friction integration if your stack is already LangGraph; procedural memory (agent rewrites its own instructions) has no equivalent in other tools; free and open source.
- **Weaknesses:** requires LangGraph StateGraph — does not work with older LangChain chains; less mature than Mem0.
- **Best for:** teams already running on LangGraph who want native, well-integrated memory without an additional service.

### Zep / Graphiti

- **GitHub stars:** ~5k (Zep), growing
- **License:** Apache 2.0 (OSS core)
- **What it does:** builds a temporal knowledge graph (Graphiti) from conversations. Tracks when facts were true, supports bi-temporal queries ("what did we know on date X?"), and provides a hybrid vector + graph retrieval layer.
- **Strengths:** best-in-class for temporal fact tracking; strong for applications where "how did this change over time?" is a core requirement; self-hostable.
- **Weaknesses:** more infrastructure to operate than Mem0; smaller community.
- **Best for:** customer-facing chatbots and support systems where fact temporality matters (CRM use cases, medical, finance).

### MemMachine

- **Released:** April 2025
- **License:** open-source
- **What it does:** combines short-term memory, long-term episodic memory, and profile memory in a ground-truth-preserving architecture. Minimizes routine LLM-based extraction (stores raw episodes, extracts lazily).
- **Strengths:** highest benchmark scores on LoCoMo (0.9169 with gpt-4.1-mini); ground-truth-preserving design avoids the silent information loss of LLM-extraction approaches.
- **Weaknesses:** very new — limited community, limited production evidence.
- **Best for:** research-oriented teams or those prioritizing benchmark accuracy over ecosystem maturity.

---

## 10. Enterprise and Paid Tools

### Mem0 Cloud

- **Pricing:** $19–$249/month (Pro plan includes graph memory).
- **What you get:** fully managed vector + graph memory with compliance features, auto-scaling, and a REST API. No infrastructure to operate.
- **Best for:** teams that need a fast path to production without operating vector DB and graph DB infrastructure.

### Zep Cloud

- **Pricing:** Free tier → $475/month (Enterprise).
- **What you get:** managed Graphiti temporal knowledge graph, hosted vector store, compliance controls, SOC 2 in progress.
- **Best for:** production deployments where temporal knowledge tracking is a core requirement.

### Redis Cloud (Upstash or Redis Cloud)

- **Pricing:** Upstash free tier → pay-per-request; Redis Cloud from ~$7/month.
- **What you get:** managed Redis for the short-term session store and semantic cache. Eliminates Redis operational overhead (replication, persistence, patching).
- **Critical:** self-hosted Redis is a maintenance burden at production scale. Use a managed service.

### Zilliz Cloud

- **Pricing:** free tier → usage-based.
- **What you get:** managed Milvus 2.x with auto-scaling, serverless option, and built-in BGE-M3 support. Already in Paul's canonical production stack.
- **Best for:** the long-term vector store tier — partition by `user_id`, apply metadata filters at query time.

### Neo4j Aura

- **Pricing:** Free tier → ~$65/month (AuraDB Professional).
- **What you get:** managed Neo4j graph database. Cypher query language, APOC procedures, full-text index on top of graph traversal.
- **Best for:** the temporal knowledge graph tier if you want full graph query expressiveness without operating your own Neo4j instance.

### PostgreSQL on Supabase or Neon

- **Pricing:** both have generous free tiers; Supabase Pro from $25/month.
- **What you get:** managed PostgreSQL with pgvector extension available. Supabase also gives you a REST API, real-time subscriptions, and row-level security — all useful for multi-tenant memory applications.
- **Best for:** the relational profile and fact store, and as a colocated vector store if you prefer to consolidate infrastructure.

---

## 11. Recommended Production Stack

This stack is aligned with the existing canonical production environment.

| Component | Tool | Rationale |
|---|---|---|
| Orchestration | LangGraph `StateGraph` with PostgreSQL checkpointer | Native checkpointing, background tasks, state persistence |
| Short-term buffer | Python `deque(maxlen=20)` | Zero-latency, in-process working memory |
| Session store | Redis Cloud (Upstash) | Sub-ms latency, managed, TTL-gated sessions |
| Semantic cache | Redis (same instance, separate key namespace) | Avoid redundant embedding + retrieval on repeated queries |
| Long-term vector store | Zilliz Cloud | Already in production stack; BGE-M3 + ColBERT late interaction |
| Embedding model | BGE-M3 | Multilingual, strong on conversational text |
| Knowledge graph | Zep Graphiti (self-hosted) or Zep Cloud | Temporal knowledge tracking, Cypher-like query support |
| Relational + profile store | PostgreSQL + pgvector (Supabase) | Unified relational + vector queries, row-level security for multi-tenancy |
| Summarization LLM | `gpt-oss-120b` via Together AI | Existing ReACT agent; async summarization calls are non-latency-sensitive |
| Memory SDK layer | Mem0 OSS | Wraps vector + graph, provides clean `add/search` API |
| Background job queue | Celery with Redis broker (or LangGraph background tasks) | Async write-back and summarization pipeline |
| Package manager | `uv` | Canonical for this stack |

---

## 12. Data Schemas and Storage Design

### 12.1 Redis Key Conventions

```
session:{user_id}:{session_id}           → JSON list of message objects
                                           TTL: 3600s (1 hour of inactivity)

cache:{user_id}:{query_hash}            → JSON list of retrieved memory IDs
                                           TTL: 300s

summary:{session_id}:incremental        → String (current running summary)
                                           TTL: 7200s (2 hours)

ratelimit:{user_id}:memory_writes       → Integer counter
                                           TTL: 60s
```

### 12.2 Zilliz (Vector Store) Collections

**Collection: `user_memories`**

| Field | Type | Description |
|---|---|---|
| `memory_id` | VARCHAR (UUID) | Primary key |
| `user_id` | VARCHAR | Partition key — every query must filter by this |
| `session_id` | VARCHAR | Origin session |
| `content` | VARCHAR | Full text of the memory |
| `embedding` | FLOAT_VECTOR(1024) | BGE-M3 encoding of `content` |
| `memory_type` | VARCHAR | Enum: session_summary, preference, fact, task, user_profile_summary |
| `importance_score` | FLOAT | 0.0–1.0, decays over time |
| `created_at` | INT64 | Unix timestamp |
| `last_accessed_at` | INT64 | Unix timestamp, updated on retrieval |
| `source_turn_ids` | JSON | List of turn indices from origin session |

**Index:** HNSW on `embedding`, with `user_id` as partition key.

### 12.3 PostgreSQL Tables

**`users` table**

| Column | Type | Notes |
|---|---|---|
| `user_id` | UUID PK | |
| `name` | TEXT | |
| `email` | TEXT | |
| `timezone` | TEXT | |
| `preferred_language` | TEXT | |
| `profile_summary_id` | UUID FK | → `user_memories.memory_id` |
| `created_at` | TIMESTAMPTZ | |
| `updated_at` | TIMESTAMPTZ | |

**`user_preferences` table**

| Column | Type | Notes |
|---|---|---|
| `pref_id` | UUID PK | |
| `user_id` | UUID FK | |
| `preference_key` | TEXT | e.g., "response_style", "domain_expertise" |
| `preference_value` | TEXT | e.g., "technical", "machine_learning" |
| `confidence` | FLOAT | 0.0–1.0 |
| `source_session_id` | UUID | |
| `created_at` | TIMESTAMPTZ | |
| `updated_at` | TIMESTAMPTZ | |

**`user_facts` table**

| Column | Type | Notes |
|---|---|---|
| `fact_id` | UUID PK | |
| `user_id` | UUID FK | |
| `fact_key` | TEXT | e.g., "current_employer", "ongoing_project" |
| `fact_value` | TEXT | |
| `confidence` | FLOAT | |
| `source_session_id` | UUID | |
| `created_at` | TIMESTAMPTZ | |
| `superseded_at` | TIMESTAMPTZ | NULL if current |
| `superseded_by_fact_id` | UUID FK | Links to the newer fact |

**`session_metadata` table**

| Column | Type | Notes |
|---|---|---|
| `session_id` | UUID PK | |
| `user_id` | UUID FK | |
| `start_time` | TIMESTAMPTZ | |
| `end_time` | TIMESTAMPTZ | |
| `turn_count` | INT | |
| `summary_id` | UUID FK | → `user_memories.memory_id` |
| `status` | TEXT | Enum: active, completed, abandoned |

---

## 13. Multi-Session Identity and User Scoping

Every operation in the memory system is scoped to a `user_id`. This is the single most important invariant in the architecture.

### 13.1 Identity Requirements

- Every session must be authenticated before the memory system is engaged. Do not allow anonymous sessions to write to long-term memory.
- `user_id` must be resolved before the first retrieval call. It is a filter on every vector query, every graph traversal, and every SQL lookup.
- Use UUIDs for `user_id` — never use sequential integers (avoids enumeration attacks and accidental cross-user data leakage from off-by-one bugs).

### 13.2 Session Lifecycle

```
authenticate(user) → resolve user_id
create_session(user_id) → session_id, Redis TTL starts
  loop:
    receive_message(session_id, user_message)
    retrieve_memories(user_id, query)
    assemble_context(memories, window_buffer)
    call_llm(context) → response
    return response to user
    update_window_buffer(session_id, user_message, response)
    enqueue_write_back(session_id, user_message, response)
  end_session(session_id) → trigger async pipeline
    summarize_session(session_id)
    extract_facts(session_id)
    update_graph(user_id, facts)
    store_summary_vector(user_id, summary)
    mark_session_completed(session_id)
```

### 13.3 Multi-Tenancy Considerations

If this is a multi-tenant SaaS application:

- Add `tenant_id` as an additional partition layer on top of `user_id`.
- Every query must filter by both `tenant_id` and `user_id`.
- Use PostgreSQL row-level security (RLS) to enforce tenant isolation at the database level.
- Consider separate Zilliz collections per tenant for the largest tenants, shared collections with partition-key filtering for smaller tenants.

---

## 14. Privacy, Forgetting, and Data Governance

### 14.1 Memory Decay

Memories should not persist forever at full weight. Implement a decay mechanism:

- **Recency decay:** the `importance_score` of a memory decays exponentially with time since last access. Memories never accessed in 90 days drop below the retrieval threshold and are excluded from results (but not deleted).
- **Corroboration boost:** each time a memory is referenced or corroborated in a new session, its `importance_score` is boosted by a small amount (e.g., +0.1, capped at 1.0). Facts mentioned repeatedly are more important.
- **Explicit deprecation:** when a user explicitly corrects or supersedes a fact, the old fact's `importance_score` is set to 0.0 and `superseded_at` is set. It is retained for audit but never retrieved.

### 14.2 User Right to Forget

The system must support user-initiated memory deletion:

- **Delete a specific memory:** set `importance_score = 0.0` and `superseded_at = now()` in the fact table; delete the corresponding vector from Zilliz; remove the graph edge in Zep.
- **Delete all memories for a user:** cascade delete all `user_memories`, `user_preferences`, `user_facts`, `session_metadata` rows for the `user_id`; delete all Zilliz vectors filtered by `user_id`; delete the user's subgraph in Zep.
- Implement a `DELETE /users/{user_id}/memories` API endpoint that triggers the full cascade within 24 hours.

### 14.3 Data Minimization

- Only store information that has a defined retrieval use case. Do not store raw conversation turns in the long-term store — only processed summaries and extracted facts.
- Raw session checkpoints (which contain turn-by-turn content) should be purged after the Tier 3 pipeline has run and the session is marked `completed`.
- PII fields in the fact and preference tables should be encrypted at rest.

---

## 15. Evaluation Framework

### 15.1 Benchmarks

Use these standardized benchmarks to evaluate your memory system:

| Benchmark | What it tests | Target score |
|---|---|---|
| **LongMemEval** (ICLR 2025) | Information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention | > 0.7 overall |
| **LoCoMo** | Long-horizon persona-grounded conversations (up to 35 sessions), QA, event summarization | > 0.85 overall |
| **Custom regression suite** | Your application-specific memory scenarios | 100% pass rate |

### 15.2 Metrics to Track in Production

| Metric | Definition | Target |
|---|---|---|
| Memory hit rate | % of queries where at least one relevant memory was retrieved | > 70% |
| Memory precision | % of retrieved memories the LLM actually used in its response | > 60% |
| Context utilization | % of allocated memory token budget used per query | 70–90% |
| Write-back latency (p99) | Time from session end to memory fully written | < 30 seconds |
| Fact accuracy | % of extracted facts verified as correct by human evaluation | > 85% |
| Retrieval latency (p99) | Time for full retrieval fusion step | < 500ms |
| User correction rate | % of sessions where user corrects a stated memory | Target: < 5% |

### 15.3 Regression Testing Strategy

- Maintain a golden set of user profiles with known facts, preferences, and session histories.
- After every code change to the memory pipeline, run the golden set through the full retrieval + context assembly path.
- Assert that known facts appear in the assembled context for queries that should trigger them.
- Assert that superseded facts do not appear.
- Assert that cross-user memory leakage is zero.

---

## 16. Phased Rollout Plan

### Phase 1 — Short-Term Memory Only (Week 1–2)

**Goal:** establish the foundation. Ship a coherent, session-persistent chat experience.

- Implement the sliding window buffer (deque, maxlen=20).
- Integrate Redis Cloud for session persistence.
- Implement LangGraph StateGraph with PostgreSQL checkpointer.
- No long-term memory — each new session starts fresh.

**Success criteria:** users can have a coherent 20-turn conversation; session survives a server restart.

### Phase 2 — Long-Term Vector Memory (Week 3–4)

**Goal:** cross-session recall of past conversations via semantic search.

- Stand up Zilliz collection for `user_memories`.
- Implement session-end trigger and session-level summarization pipeline.
- Implement embedding + upsert of session summaries.
- Implement semantic retrieval at query time, injected into the prompt context.

**Success criteria:** the assistant correctly recalls topics and facts from previous sessions when the user references them.

### Phase 3 — Relational Profile Store (Week 5)

**Goal:** fast, precise lookup of user preferences and explicit facts.

- Stand up `user_preferences` and `user_facts` tables in PostgreSQL.
- Implement entity and fact extraction on session end.
- Implement preference lookup at query time (injected as structured context).
- Implement user profile block in the system prompt.

**Success criteria:** the assistant correctly applies user preferences (e.g., technical depth, language) without being reminded.

### Phase 4 — Knowledge Graph (Week 6–7)

**Goal:** temporal, relational reasoning across user facts and entities.

- Deploy Zep Graphiti (self-hosted) or activate Zep Cloud.
- Implement graph upsert on fact extraction.
- Implement graph traversal in the retrieval fusion step.
- Implement temporal conflict resolution and fact supersession.

**Success criteria:** the assistant correctly handles fact updates ("I changed jobs") and reasons about the temporal order of user events.

### Phase 5 — Incremental Summarization and Decay (Week 8)

**Goal:** production-grade memory hygiene.

- Implement rolling incremental summarization (every N=5 turns).
- Implement hierarchical user-level summary roll-up (weekly batch job).
- Implement importance score decay with last_accessed_at tracking.
- Implement user right-to-forget API.

**Success criteria:** memory quality does not degrade with session count; old stale facts do not pollute retrieval; system passes LongMemEval benchmark targets.

---

## 17. Key Design Decisions Summary

| Decision | Chosen approach | Alternatives considered |
|---|---|---|
| Short-term storage | Redis + sliding window | In-process only (no cross-instance persistence) |
| Long-term vector store | Zilliz Cloud | pgvector only (simpler), Qdrant |
| Knowledge graph | Zep Graphiti | Neo4j Aura, FalkorDB |
| Summarization strategy | Incremental + hierarchical | Single-pass end-of-session only |
| Retrieval fusion | RRF (Reciprocal Rank Fusion) | Weighted linear combination, cross-encoder re-ranking |
| Write-back timing | Fully async (off critical path) | Synchronous (blocks response — rejected) |
| Identity scoping | UUID user_id partition key on all stores | Tenant-level isolation (reserve for multi-tenant SaaS) |
| Memory decay | Exponential importance score decay | Hard deletion after N days |
| Fact conflict resolution | Temporal supersession with confidence weighting | Last-write-wins (rejected — loses history) |
| Memory SDK | Mem0 OSS as abstraction layer | Direct Zilliz + Zep integration (more control, more code) |

---

*End of Implementation Plan*

*Next steps: LangGraph StateGraph scaffold, Mem0 OSS integration layer, Zilliz collection setup with BGE-M3 schema.*
