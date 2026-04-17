# src/rag_memory/chat/nodes.py
from __future__ import annotations

import logging

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from rag_memory.chat.state import AgentState
from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant with access to the user's memory. "
    "Use any provided memory context to personalize your responses. "
    "If memory context is provided below, refer to it naturally — do not say 'based on my memory'."
)


async def retrieve_node(state: AgentState) -> dict:
    """Phase 1: no long-term retrieval — returns empty memories.
    Phases 2/4 extend this node with Mem0 + graph + RRF fusion.
    """
    return {"retrieved_memories": []}


async def generate_node(state: AgentState) -> dict:
    """Call gpt-4o-mini with the sliding window of messages."""
    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_llm_model,
        api_key=settings.openai_api_key.get_secret_value(),
        temperature=0.7,
    )

    # Apply sliding window — only last max_window_size messages
    window = state["messages"][-settings.max_window_size :]

    system_msg = SystemMessage(content=_SYSTEM_PROMPT)
    response = await llm.ainvoke([system_msg] + window)

    return {
        "messages": [response],
        "turn_count": state.get("turn_count", 0) + 1,
    }
