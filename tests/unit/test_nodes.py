# tests/unit/test_nodes.py
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage


def _make_state(**overrides):
    base = {
        "messages": [HumanMessage(content="What is RAG?")],
        "user_id": "user-42",
        "session_id": "sess-42",
        "retrieved_memories": [],
        "turn_count": 0,
    }
    base.update(overrides)
    return base


# ── retrieve_node ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_retrieve_node_returns_memories():
    # parallel_retrieve is imported inside retrieve_node — patch at source
    mock_retrieve = AsyncMock(return_value=["memory A", "memory B"])
    with patch("rag_memory.memory.retriever.parallel_retrieve", mock_retrieve):
        from rag_memory.chat.nodes import retrieve_node
        result = await retrieve_node(_make_state())
    assert result == {"retrieved_memories": ["memory A", "memory B"]}
    mock_retrieve.assert_awaited_once_with(
        query="What is RAG?", user_id="user-42", top_k=10
    )


@pytest.mark.asyncio
async def test_retrieve_node_returns_empty_list_on_failure():
    mock_retrieve = AsyncMock(side_effect=RuntimeError("qdrant down"))
    with patch("rag_memory.memory.retriever.parallel_retrieve", mock_retrieve):
        from rag_memory.chat.nodes import retrieve_node
        result = await retrieve_node(_make_state())
    assert result == {"retrieved_memories": []}


@pytest.mark.asyncio
async def test_retrieve_node_uses_last_message_as_query():
    mock_retrieve = AsyncMock(return_value=[])
    state = _make_state(messages=[
        HumanMessage(content="First"),
        HumanMessage(content="Second"),
    ])
    with patch("rag_memory.memory.retriever.parallel_retrieve", mock_retrieve):
        from rag_memory.chat.nodes import retrieve_node
        await retrieve_node(state)
    assert mock_retrieve.await_args.kwargs["query"] == "Second"


@pytest.mark.asyncio
async def test_retrieve_node_empty_messages_uses_empty_query():
    mock_retrieve = AsyncMock(return_value=[])
    with patch("rag_memory.memory.retriever.parallel_retrieve", mock_retrieve):
        from rag_memory.chat.nodes import retrieve_node
        result = await retrieve_node(_make_state(messages=[]))
    assert result == {"retrieved_memories": []}
    assert mock_retrieve.await_args.kwargs["query"] == ""


# ── generate_node ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_generate_node_calls_llm_and_returns_message():
    fake_response = AIMessage(content="RAG stands for Retrieval-Augmented Generation.")
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=fake_response)

    # get_preferences/get_active_facts imported inside generate_node — patch at source
    with (
        patch("rag_memory.chat.nodes.ChatOpenAI", return_value=mock_llm),
        patch("rag_memory.profile.repository.get_preferences", AsyncMock(return_value=[])),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[])),
    ):
        from rag_memory.chat.nodes import generate_node
        result = await generate_node(_make_state())

    assert result["messages"] == [fake_response]
    assert result["turn_count"] == 1
    mock_llm.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_generate_node_increments_turn_count():
    fake_response = AIMessage(content="ok")
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=fake_response)

    with (
        patch("rag_memory.chat.nodes.ChatOpenAI", return_value=mock_llm),
        patch("rag_memory.profile.repository.get_preferences", AsyncMock(return_value=[])),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[])),
    ):
        from rag_memory.chat.nodes import generate_node
        result = await generate_node(_make_state(turn_count=4))

    assert result["turn_count"] == 5


@pytest.mark.asyncio
async def test_generate_node_injects_memories_into_system_message():
    fake_response = AIMessage(content="noted")
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=fake_response)
    state = _make_state(retrieved_memories=["User likes Python", "User works at Acme"])

    with (
        patch("rag_memory.chat.nodes.ChatOpenAI", return_value=mock_llm),
        patch("rag_memory.profile.repository.get_preferences", AsyncMock(return_value=[])),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[])),
    ):
        from rag_memory.chat.nodes import generate_node
        await generate_node(state)

    system_content = mock_llm.ainvoke.await_args[0][0][0].content
    assert "User likes Python" in system_content


@pytest.mark.asyncio
async def test_generate_node_continues_when_profile_fetch_fails():
    fake_response = AIMessage(content="ok")
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=fake_response)

    with (
        patch("rag_memory.chat.nodes.ChatOpenAI", return_value=mock_llm),
        patch("rag_memory.profile.repository.get_preferences", AsyncMock(side_effect=RuntimeError("pg down"))),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[])),
    ):
        from rag_memory.chat.nodes import generate_node
        result = await generate_node(_make_state())

    assert result["messages"] == [fake_response]


@pytest.mark.asyncio
async def test_generate_node_builds_profile_from_prefs_and_facts():
    fake_response = AIMessage(content="noted")
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=fake_response)

    with (
        patch("rag_memory.chat.nodes.ChatOpenAI", return_value=mock_llm),
        patch("rag_memory.profile.repository.get_preferences", AsyncMock(return_value=[
            {"preference_key": "language", "preference_value": "Python"}
        ])),
        patch("rag_memory.profile.repository.get_active_facts", AsyncMock(return_value=[
            {"fact_key": "name", "fact_value": "Paul"}
        ])),
    ):
        from rag_memory.chat.nodes import generate_node
        await generate_node(_make_state())

    system_content = mock_llm.ainvoke.await_args[0][0][0].content
    assert "language: Python" in system_content
    assert "name: Paul" in system_content
