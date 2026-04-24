# tests/unit/test_writeback.py
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def celery_eager():
    """Run Celery tasks synchronously in-process."""
    from rag_memory.memory.writeback import celery_app
    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True
    yield
    celery_app.conf.task_always_eager = False
    celery_app.conf.task_eager_propagates = False


# ── write_back_turn ──────────────────────────────────────────────────────────

def test_write_back_turn_calls_add_memory():
    mock_add = AsyncMock()
    # add_memory is imported inside the task via local import
    with patch("rag_memory.memory.client.add_memory", mock_add):
        from rag_memory.memory.writeback import write_back_turn
        write_back_turn(
            user_id="user-1",
            session_id="sess-1",
            user_message="Hello",
            assistant_message="Hi there",
        )
    mock_add.assert_awaited_once()
    msgs = mock_add.await_args.kwargs["messages"]
    assert any(m["role"] == "user" for m in msgs)
    assert any(m["role"] == "assistant" for m in msgs)


def test_write_back_turn_retries_on_failure():
    mock_add = AsyncMock(side_effect=RuntimeError("boom"))
    with patch("rag_memory.memory.client.add_memory", mock_add):
        from rag_memory.memory.writeback import write_back_turn
        with pytest.raises(Exception):
            write_back_turn(
                user_id="u",
                session_id="s",
                user_message="x",
                assistant_message="y",
            )


# ── process_session_end ──────────────────────────────────────────────────────

def test_process_session_end_calls_add_memory_with_summary():
    mock_facts = AsyncMock(return_value={
        "summary_text": "User discussed RAG.",
        "extracted_facts": [],
        "preferences_updated": [],
    })
    mock_add = AsyncMock()
    mock_episode = AsyncMock()
    with (
        patch("rag_memory.summarization.session.extract_session_facts", mock_facts),
        patch("rag_memory.memory.client.add_memory", mock_add),
        patch("rag_memory.graph.zep_client.add_episode", mock_episode),
    ):
        from rag_memory.memory.writeback import process_session_end
        process_session_end(
            user_id="u1",
            session_id="s1",
            turns=[{"role": "user", "content": "hi"}],
        )
    mock_add.assert_awaited_once()
    mock_episode.assert_awaited_once()


def test_process_session_end_upserts_facts_and_prefs():
    mock_facts = AsyncMock(return_value={
        "summary_text": "Summary.",
        "extracted_facts": [
            {"subject": "user", "relation": "name", "object": "Paul", "confidence": 0.9}
        ],
        "preferences_updated": [
            {"key": "theme", "value": "dark", "confidence": 0.8}
        ],
    })
    mock_add = AsyncMock()
    mock_upsert_fact = AsyncMock()
    mock_upsert_pref = AsyncMock()
    mock_episode = AsyncMock()
    with (
        patch("rag_memory.summarization.session.extract_session_facts", mock_facts),
        patch("rag_memory.memory.client.add_memory", mock_add),
        patch("rag_memory.profile.repository.upsert_fact", mock_upsert_fact),
        patch("rag_memory.profile.repository.upsert_preference", mock_upsert_pref),
        patch("rag_memory.graph.zep_client.add_episode", mock_episode),
    ):
        from rag_memory.memory.writeback import process_session_end
        process_session_end(user_id="u1", session_id="s1", turns=[])
    mock_upsert_fact.assert_awaited_once()
    mock_upsert_pref.assert_awaited_once()


def test_process_session_end_skips_add_memory_when_no_summary():
    mock_facts = AsyncMock(return_value={
        "summary_text": "",
        "extracted_facts": [],
        "preferences_updated": [],
    })
    mock_add = AsyncMock()
    mock_episode = AsyncMock()
    with (
        patch("rag_memory.summarization.session.extract_session_facts", mock_facts),
        patch("rag_memory.memory.client.add_memory", mock_add),
        patch("rag_memory.graph.zep_client.add_episode", mock_episode),
    ):
        from rag_memory.memory.writeback import process_session_end
        process_session_end(user_id="u", session_id="s", turns=[])
    mock_add.assert_not_awaited()
    mock_episode.assert_not_awaited()


def test_process_session_end_retries_on_failure():
    mock_facts = AsyncMock(side_effect=RuntimeError("db down"))
    with patch("rag_memory.summarization.session.extract_session_facts", mock_facts):
        from rag_memory.memory.writeback import process_session_end
        with pytest.raises(Exception):
            process_session_end(user_id="u", session_id="s", turns=[])


# ── run_incremental_summary ──────────────────────────────────────────────────

def test_run_incremental_summary_calls_updater():
    mock_update = AsyncMock()
    with patch("rag_memory.summarization.incremental.update_incremental_summary", mock_update):
        from rag_memory.memory.writeback import run_incremental_summary
        run_incremental_summary(
            session_id="sess-1",
            new_turns=[{"role": "user", "content": "hi"}],
        )
    mock_update.assert_awaited_once_with(
        session_id="sess-1",
        new_turns=[{"role": "user", "content": "hi"}],
    )


def test_run_incremental_summary_retries_on_failure():
    mock_update = AsyncMock(side_effect=RuntimeError("oops"))
    with patch("rag_memory.summarization.incremental.update_incremental_summary", mock_update):
        from rag_memory.memory.writeback import run_incremental_summary
        with pytest.raises(Exception):
            run_incremental_summary(session_id="s", new_turns=[])


# ── decay_old_memories ───────────────────────────────────────────────────────

def test_decay_old_memories_runs_without_error():
    from rag_memory.memory.writeback import decay_old_memories
    decay_old_memories(user_id="user-1")
