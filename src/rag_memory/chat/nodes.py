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
        from rag_memory.profile.repository import get_active_facts, get_preferences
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
