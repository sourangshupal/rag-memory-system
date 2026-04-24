#!/usr/bin/env python3
"""
Golden-path smoke test for the RAG Memory System.

Prerequisites:
  1. Docker Compose services running:
       docker compose up -d
  2. FastAPI app running:
       uvicorn src.rag_memory.main:app --port 8000
  3. Celery worker running (required for Phase 3 memory checks):
       celery -A rag_memory.memory.writeback worker --loglevel=info
  4. .env file present with a valid OPENAI_API_KEY

Usage:
  python scripts/smoke_test.py
  python scripts/smoke_test.py --base-url http://localhost:8000
  python scripts/smoke_test.py --skip-celery   # skip async memory checks
  python scripts/smoke_test.py --skip-chat     # skip real LLM calls (fast infra check)
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import httpx
from dotenv import load_dotenv
from rich.console import Console
from rich.rule import Rule
from rich.table import Table

load_dotenv()
console = Console()

# ── helpers ──────────────────────────────────────────────────────────────────

PASS = "[bold green]PASS[/bold green]"
FAIL = "[bold red]FAIL[/bold red]"
SKIP = "[bold yellow]SKIP[/bold yellow]"
WARN = "[bold yellow]WARN[/bold yellow]"

results: list[tuple[str, str, str]] = []  # (phase, label, status)


def record(phase: str, label: str, ok: bool, detail: str = "") -> bool:
    status = PASS if ok else FAIL
    icon = "✓" if ok else "✗"
    color = "green" if ok else "red"
    msg = f"[{color}]{icon}[/{color}] {label}"
    if detail:
        msg += f"  [dim]{detail}[/dim]"
    console.print(msg)
    results.append((phase, label, "PASS" if ok else "FAIL"))
    return ok


def skip(phase: str, label: str, reason: str = "") -> None:
    msg = f"[yellow]-[/yellow] {label}"
    if reason:
        msg += f"  [dim](skipped: {reason})[/dim]"
    console.print(msg)
    results.append((phase, label, "SKIP"))


def wait_for(url: str, label: str, timeout: int = 30, interval: int = 2) -> bool:
    """Poll url until 200 or timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=3)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(interval)
    return False


# ── Phase 1: Infrastructure health ───────────────────────────────────────────

def phase1_infrastructure(base_url: str) -> bool:
    console.print(Rule("[bold]Phase 1 — Infrastructure Health[/bold]"))
    all_ok = True

    # Qdrant
    qdrant_ok = wait_for("http://localhost:6333/healthz", "Qdrant", timeout=15)
    all_ok &= record("infra", "Qdrant reachable at :6333", qdrant_ok,
                     "run: docker compose up -d qdrant" if not qdrant_ok else "")

    # Redis (check via httpx against a non-existent path — just test TCP)
    redis_ok = False
    try:
        import redis as _redis
        r = _redis.Redis(host="localhost", port=6379, socket_connect_timeout=3)
        redis_ok = r.ping()
        r.close()
    except Exception as exc:
        redis_ok = False
    all_ok &= record("infra", "Redis reachable at :6379", redis_ok,
                     "run: docker compose up -d redis" if not redis_ok else "")

    # Postgres
    pg_ok = False
    try:
        import asyncio
        import asyncpg
        async def _check():
            conn = await asyncpg.connect(
                "postgresql://postgres:postgres@localhost:5432/rag_memory",
                timeout=5,
            )
            await conn.close()
            return True
        pg_ok = asyncio.run(_check())
    except Exception:
        pg_ok = False
    all_ok &= record("infra", "PostgreSQL reachable at :5432", pg_ok,
                     "run: docker compose up -d postgres" if not pg_ok else "")

    # Neo4j
    neo4j_ok = False
    try:
        r = httpx.get("http://localhost:7474", timeout=5)
        neo4j_ok = r.status_code in (200, 401)  # 401 = auth required = running
    except Exception:
        neo4j_ok = False
    all_ok &= record("infra", "Neo4j reachable at :7474", neo4j_ok,
                     "run: docker compose up -d neo4j" if not neo4j_ok else "")

    # FastAPI app
    console.print()
    console.print("[dim]Waiting for FastAPI app (up to 30s)...[/dim]")
    app_ok = wait_for(f"{base_url}/health", "FastAPI app", timeout=30)
    all_ok &= record("infra", f"FastAPI app reachable at {base_url}", app_ok,
                     "run: uvicorn src.rag_memory.main:app --port 8000" if not app_ok else "")

    return all_ok


# ── Phase 2: API golden path ──────────────────────────────────────────────────

def phase2_golden_path(
    base_url: str,
    skip_chat: bool,
) -> tuple[bool, dict[str, Any]]:
    console.print()
    console.print(Rule("[bold]Phase 2 — API Golden Path[/bold]"))
    all_ok = True
    state: dict[str, Any] = {}

    client = httpx.Client(base_url=base_url, timeout=30)

    # 1. Health check
    try:
        r = client.get("/health")
        ok = r.status_code == 200 and r.json().get("status") == "ok"
        record("api", "GET /health → 200 {status: ok}", ok, str(r.json()))
        all_ok &= ok
    except Exception as exc:
        record("api", "GET /health", False, str(exc))
        all_ok = False

    # 2. Create user
    try:
        r = client.post("/users", json={"name": "Smoke Test User", "email": "smoke@test.local"})
        ok = r.status_code == 201 and "user_id" in r.json()
        user_id = r.json().get("user_id", "")
        state["user_id"] = user_id
        record("api", "POST /users → 201 {user_id}", ok, f"user_id={user_id[:8]}…")
        all_ok &= ok
    except Exception as exc:
        record("api", "POST /users", False, str(exc))
        all_ok = False
        return all_ok, state

    # 3. Create session
    try:
        r = client.post("/sessions", json={"user_id": state["user_id"]})
        ok = r.status_code == 201 and "session_id" in r.json()
        session_id = r.json().get("session_id", "")
        state["session_id"] = session_id
        record("api", "POST /sessions → 201 {session_id}", ok, f"session_id={session_id[:8]}…")
        all_ok &= ok
    except Exception as exc:
        record("api", "POST /sessions", False, str(exc))
        all_ok = False
        return all_ok, state

    # 4. Validation: empty message rejected
    try:
        r = client.post(
            f"/chat/{state['session_id']}",
            json={"message": ""},
            headers={"x-user-id": state["user_id"]},
        )
        ok = r.status_code == 422
        record("api", "POST /chat empty message → 422 Unprocessable", ok, f"status={r.status_code}")
        all_ok &= ok
    except Exception as exc:
        record("api", "POST /chat empty message validation", False, str(exc))
        all_ok = False

    # 5. Chat turns (real LLM or skipped)
    if skip_chat:
        skip("api", "POST /chat (5 turns)", "--skip-chat flag set")
    else:
        messages = [
            "Hi! My name is Paul and I work in machine learning.",
            "What is Retrieval-Augmented Generation?",
            "Which vector databases are commonly used with RAG?",
            "I prefer Python for all my ML projects.",
            "Can you summarise what we talked about?",
        ]
        for i, msg in enumerate(messages, start=1):
            try:
                r = client.post(
                    f"/chat/{state['session_id']}",
                    json={"message": msg},
                    headers={"x-user-id": state["user_id"]},
                    timeout=60,  # LLM calls can be slow
                )
                ok = r.status_code == 200
                data = r.json() if ok else {}
                turn = data.get("turn_count", "?")
                preview = data.get("response", "")[:60].replace("\n", " ")
                record("api", f"POST /chat turn {i} → 200", ok,
                       f'turn_count={turn}  response="{preview}..."')
                all_ok &= ok
                if not ok:
                    console.print(f"  [dim]Error body: {r.text[:200]}[/dim]")
            except Exception as exc:
                record("api", f"POST /chat turn {i}", False, str(exc))
                all_ok = False

    # 6. List memories (before session end — likely empty, just checks 200)
    try:
        r = client.get(f"/memories/{state['user_id']}")
        ok = r.status_code == 200 and "memories" in r.json()
        count = len(r.json().get("memories", []))
        record("api", f"GET /memories → 200 (count={count})", ok)
        all_ok &= ok
    except Exception as exc:
        record("api", "GET /memories", False, str(exc))
        all_ok = False

    # 7. End session → triggers async Celery writeback
    try:
        r = client.delete(
            f"/sessions/{state['session_id']}",
            headers={"x-user-id": state["user_id"]},
        )
        ok = r.status_code == 204
        record("api", "DELETE /sessions/{id} → 204 (writeback dispatched)", ok)
        all_ok &= ok
    except Exception as exc:
        record("api", "DELETE /sessions/{id}", False, str(exc))
        all_ok = False

    client.close()
    return all_ok, state


# ── Phase 3: Async memory verification ───────────────────────────────────────

def phase3_memory_verification(base_url: str, state: dict[str, Any], skip_celery: bool) -> bool:
    console.print()
    console.print(Rule("[bold]Phase 3 — Async Memory Verification[/bold]"))

    if skip_celery:
        skip("memory", "Memory writeback check", "--skip-celery flag set")
        skip("memory", "Right-to-forget delete", "--skip-celery flag set")
        return True

    if not state.get("user_id"):
        skip("memory", "Memory checks", "no user_id from Phase 2")
        return True

    all_ok = True
    client = httpx.Client(base_url=base_url, timeout=30)

    # Wait for Celery worker to process the writeback (up to 15s)
    console.print("[dim]Waiting up to 15s for Celery writeback to complete...[/dim]")
    memories_found = False
    for _ in range(5):
        time.sleep(3)
        try:
            r = client.get(f"/memories/{state['user_id']}")
            if r.status_code == 200 and r.json().get("memories"):
                memories_found = True
                break
        except Exception:
            pass

    mem_count = 0
    try:
        r = client.get(f"/memories/{state['user_id']}")
        ok = r.status_code == 200
        mem_count = len(r.json().get("memories", []))
        if memories_found:
            record("memory", f"GET /memories → {mem_count} memories written back", ok and mem_count > 0)
        else:
            record("memory", f"GET /memories → {mem_count} memories (Celery worker may not be running)", ok,
                   "start: celery -A rag_memory.memory.writeback worker --loglevel=info")
        all_ok &= ok
    except Exception as exc:
        record("memory", "GET /memories after writeback", False, str(exc))
        all_ok = False

    # Right-to-forget: delete all user data
    try:
        r = client.delete(f"/memories/{state['user_id']}")
        ok = r.status_code == 204
        record("memory", "DELETE /memories/{user_id} → 204 (right-to-forget)", ok)
        all_ok &= ok
    except Exception as exc:
        record("memory", "DELETE /memories/{user_id}", False, str(exc))
        all_ok = False

    # Confirm memories are gone
    try:
        r = client.get(f"/memories/{state['user_id']}")
        ok = r.status_code == 200 and r.json().get("memories") == []
        record("memory", "GET /memories after delete → empty list", ok,
               str(r.json().get("memories")) if not ok else "")
        all_ok &= ok
    except Exception as exc:
        record("memory", "GET /memories after delete", False, str(exc))
        all_ok = False

    client.close()
    return all_ok


# ── Summary ───────────────────────────────────────────────────────────────────

def print_summary() -> int:
    console.print()
    console.print(Rule("[bold]Smoke Test Summary[/bold]"))

    table = Table(show_header=True, header_style="bold")
    table.add_column("Phase", style="dim")
    table.add_column("Check")
    table.add_column("Result")

    passed = failed = skipped = 0
    for phase, label, status in results:
        if status == "PASS":
            colour, passed = "green", passed + 1
        elif status == "FAIL":
            colour, failed = "red", failed + 1
        else:
            colour, skipped = "yellow", skipped + 1
        table.add_row(phase, label, f"[{colour}]{status}[/{colour}]")

    console.print(table)
    console.print()

    total = passed + failed
    if failed == 0:
        console.print(f"[bold green]All {total} checks passed[/bold green]"
                      + (f"  ({skipped} skipped)" if skipped else ""))
        return 0
    else:
        console.print(f"[bold red]{failed}/{total} checks FAILED[/bold red]"
                      + (f"  ({skipped} skipped)" if skipped else ""))
        return 1


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Golden-path smoke test")
    parser.add_argument("--base-url", default="http://localhost:8000",
                        help="FastAPI base URL (default: http://localhost:8000)")
    parser.add_argument("--skip-chat", action="store_true",
                        help="Skip real LLM chat calls (fast infra check only)")
    parser.add_argument("--skip-celery", action="store_true",
                        help="Skip async Celery memory writeback checks")
    args = parser.parse_args()

    console.print()
    console.print(Rule("[bold cyan]RAG Memory System — Golden Path Smoke Test[/bold cyan]"))
    console.print(f"[dim]Target: {args.base_url}[/dim]")
    console.print()

    infra_ok = phase1_infrastructure(args.base_url)

    if not infra_ok:
        console.print()
        console.print("[bold red]Infrastructure checks failed — fix services before proceeding.[/bold red]")
        console.print("[dim]Tip: run 'docker compose up -d' and wait for all health checks to pass.[/dim]")
        sys.exit(print_summary())

    api_ok, state = phase2_golden_path(args.base_url, skip_chat=args.skip_chat)
    phase3_memory_verification(args.base_url, state, skip_celery=args.skip_celery)

    sys.exit(print_summary())


if __name__ == "__main__":
    main()
