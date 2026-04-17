# API Reference

Base URL: `http://localhost:8000`

Auth: `X-User-ID` header (UUID). Pass the `user_id` returned from `POST /users` on every chat and session-management request.

Interactive docs: `http://localhost:8000/docs`

---

## Endpoints

### Health

#### `GET /health`

Returns API status. Use for liveness probes.

**Response**

```json
{ "status": "ok" }
```

**Example**

```bash
curl http://localhost:8000/health
```

---

### Users

#### `POST /users`

Creates a new user and persists them to PostgreSQL. Returns a UUID that is used as `X-User-ID` on all subsequent requests.

**Request body**

```json
{
  "name": "Paul",
  "email": "paul@example.com"
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `name` | string | Yes | 1–200 characters |
| `email` | string | Yes | 3–300 characters, must be unique |

**Response** `201 Created`

```json
{
  "user_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

**Example**

```bash
USER_ID=$(curl -s -X POST http://localhost:8000/users \
  -H "Content-Type: application/json" \
  -d '{"name":"Paul","email":"paul@example.com"}' | jq -r .user_id)

echo "User ID: $USER_ID"
```

---

### Sessions

Sessions gate the short-term memory window. Each session gets its own Redis key and its own LangGraph thread (for state persistence across restarts). When a session ends, the full conversation is asynchronously summarized, fact-extracted, and written to all memory tiers.

#### `POST /sessions`

Creates a new chat session for a user.

**Request body**

```json
{
  "user_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

**Response** `201 Created`

```json
{
  "session_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7"
}
```

**Example**

```bash
SESSION_ID=$(curl -s -X POST http://localhost:8000/sessions \
  -H "Content-Type: application/json" \
  -d "{\"user_id\":\"$USER_ID\"}" | jq -r .session_id)
```

#### `DELETE /sessions/{session_id}`

Ends a session. Reads the session turns from Redis, deletes the key, and dispatches `process_session_end` to Celery for async summarization and memory write-back.

**Headers**

| Header | Required | Value |
|---|---|---|
| `X-User-ID` | Yes | UUID of the session owner |

**Response** `204 No Content`

**Example**

```bash
curl -X DELETE "http://localhost:8000/sessions/$SESSION_ID" \
  -H "X-User-ID: $USER_ID"
```

**What happens after DELETE**

```mermaid
sequenceDiagram
    participant API
    participant Redis
    participant Celery
    participant Mem0
    participant PG
    participant Graphiti

    API->>Redis: GET session:{user_id}:{session_id}
    Redis-->>API: conversation turns JSON
    API->>Redis: DELETE key
    API->>Celery: process_session_end.delay(user_id, session_id, turns)
    API-->>Client: 204 No Content

    Note over Celery,Graphiti: Async — runs in background

    Celery->>LLM: extract_session_facts(turns)
    LLM-->>Celery: {summary, facts, preferences}
    Celery->>Mem0: add(summary)
    Celery->>PG: upsert_fact() for each extracted fact
    Celery->>PG: upsert_preference() for each preference
    Celery->>Graphiti: add_episode(summary)
```

---

### Chat

#### `POST /chat/{session_id}`

Sends a message and returns the assistant response. This is the main endpoint. Each call runs the full retrieval-fusion-generation pipeline.

**Path parameter**

| Parameter | Type | Description |
|---|---|---|
| `session_id` | UUID | Session created via `POST /sessions` |

**Headers**

| Header | Required | Value |
|---|---|---|
| `X-User-ID` | Yes | UUID of the user |
| `Content-Type` | Yes | `application/json` |

**Request body**

```json
{
  "message": "I work at KrishAI as an ML researcher"
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `message` | string | Yes | 1–10 000 characters |

**Response** `200 OK`

```json
{
  "response": "That's great! Machine learning research at KrishAI sounds fascinating. What are you currently working on?",
  "session_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "turn_count": 1
}
```

| Field | Type | Description |
|---|---|---|
| `response` | string | The assistant's reply |
| `session_id` | UUID | Echo of the session ID |
| `turn_count` | integer | Number of turns in this session so far |

**What happens on each call**

```mermaid
flowchart LR
    MSG["message"] --> RET

    subgraph RET["retrieve_node (parallel)"]
        V["Mem0 vector search"]
        G["Graphiti graph"]
        P["PostgreSQL facts"]
    end

    RET --> RRF["RRF fusion\n+ recency decay"]
    RRF --> CTX["Context assembler\ntoken budget"]
    CTX --> GEN["generate_node\ngpt-4o-mini"]
    GEN --> RESP["response"]

    RESP -->|turn_count % interval == 0| CELERY["Celery: run_incremental_summary"]
```

**Example — single turn**

```bash
curl -X POST "http://localhost:8000/chat/$SESSION_ID" \
  -H "Content-Type: application/json" \
  -H "X-User-ID: $USER_ID" \
  -d '{"message": "What is RAG?"}'
```

**Example — full conversation with httpx (Python)**

```python
import httpx
from uuid import UUID

BASE = "http://localhost:8000"

with httpx.Client() as client:
    # Create user
    user_id = client.post(
        f"{BASE}/users",
        json={"name": "Paul", "email": "paul@example.com"},
    ).json()["user_id"]

    # Create session
    session_id = client.post(
        f"{BASE}/sessions",
        json={"user_id": user_id},
    ).json()["session_id"]

    headers = {"X-User-ID": user_id, "Content-Type": "application/json"}

    # Chat loop
    for message in [
        "I work at KrishAI as an ML researcher",
        "I prefer Python over R",
        "What do you know about me so far?",
    ]:
        resp = client.post(
            f"{BASE}/chat/{session_id}",
            json={"message": message},
            headers=headers,
        )
        data = resp.json()
        print(f"User: {message}")
        print(f"Assistant: {data['response']}\n")

    # End session — triggers async memory write-back
    client.delete(f"{BASE}/sessions/{session_id}", headers=headers)
```

---

### Memories

#### `GET /memories/{user_id}`

Lists all stored long-term memories for a user. Calls Mem0 search with an empty query to retrieve up to 50 records. Intended for debugging and inspection.

**Path parameter**

| Parameter | Type | Description |
|---|---|---|
| `user_id` | UUID | The user to query |

**Response** `200 OK`

```json
{
  "user_id": "550e8400-e29b-41d4-a716-446655440000",
  "memories": [
    {
      "memory_id": "a1b2c3d4-...",
      "content": "Paul works at KrishAI as an ML researcher",
      "memory_type": "fact",
      "importance_score": 0.92
    },
    {
      "memory_id": "e5f6a7b8-...",
      "content": "Paul prefers Python over R",
      "memory_type": "preference",
      "importance_score": 0.87
    }
  ]
}
```

**Example**

```bash
curl "http://localhost:8000/memories/$USER_ID" | jq .
```

#### `DELETE /memories/{user_id}`

Right-to-forget: cascades a delete across all memory stores for a user.

**What gets deleted**

| Store | Operation |
|---|---|
| Qdrant (Mem0) | `delete_all(user_id)` |
| PostgreSQL | DELETE from `user_preferences`, `user_facts`, `session_metadata`, `users` |
| Note | Neo4j episodes are not currently deleted (planned for a future version) |

**Response** `204 No Content`

**Example**

```bash
curl -X DELETE "http://localhost:8000/memories/$USER_ID"
```

---

## Error responses

All validation errors return `422 Unprocessable Entity` with a Pydantic error detail:

```json
{
  "detail": [
    {
      "loc": ["body", "message"],
      "msg": "String should have at least 1 character",
      "type": "string_too_short"
    }
  ]
}
```

Missing required headers (`X-User-ID`) return `422` with a similar structure.

---

## Complete workflow example

```mermaid
sequenceDiagram
    participant C as Client
    participant API

    C->>API: POST /users {name, email}
    API-->>C: {user_id}

    C->>API: POST /sessions {user_id}
    API-->>C: {session_id}

    loop N turns
        C->>API: POST /chat/{session_id}<br/>X-User-ID + message
        API-->>C: {response, session_id, turn_count}
    end

    C->>API: DELETE /sessions/{session_id}<br/>X-User-ID
    API-->>C: 204

    Note over API: async: summarize → extract facts → write to Mem0/PG/Neo4j

    C->>API: POST /sessions {user_id}
    API-->>C: {new_session_id}

    C->>API: POST /chat/{new_session_id}<br/>"What do you know about me?"
    Note over API: Retrieves memories from previous session
    API-->>C: {response with recalled context}

    C->>API: GET /memories/{user_id}
    API-->>C: {memories list}

    C->>API: DELETE /memories/{user_id}
    API-->>C: 204 (right-to-forget)
```

---

## Rate limits and quotas

The API itself has no built-in rate limiting. OpenAI API rate limits apply. Celery tasks include exponential back-off retry logic (3 attempts, 2–30 second delays) for `RateLimitError` and `APITimeoutError`.
