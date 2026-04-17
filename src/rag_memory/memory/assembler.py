# src/rag_memory/memory/assembler.py
from __future__ import annotations

import logging
from typing import Any

import tiktoken

logger = logging.getLogger(__name__)

TOKEN_BUDGETS: dict[str, int] = {
    "system_prompt": 500,
    "user_profile": 300,
    "long_term_memories": 1000,
    "sliding_window": 2000,
    "current_message": 500,
    "response_reservation": 1000,
}

_enc = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _truncate_to_budget(text: str, budget: int) -> str:
    tokens = _enc.encode(text)
    if len(tokens) <= budget:
        return text
    return _enc.decode(tokens[:budget])


def assemble_context(
    system_prompt: str,
    user_profile: str,
    long_term_memories: list[str],
    window_messages: list[str],
) -> dict[str, Any]:
    """
    Assemble the memory context block within token budgets.

    Args:
        system_prompt: The system prompt text.
        user_profile: A summary of the user profile.
        long_term_memories: List of long-term memory strings to include.
        window_messages: List of sliding-window message strings (reserved for future use).

    Returns:
        A dict with keys "system_prompt" and "memory_block".
    """
    profile_block = _truncate_to_budget(user_profile, TOKEN_BUDGETS["user_profile"])

    budget_remaining = TOKEN_BUDGETS["long_term_memories"]
    memory_lines: list[str] = []
    for mem in long_term_memories:
        tokens_needed = _count_tokens(mem) + 1
        if tokens_needed > budget_remaining:
            break
        memory_lines.append(mem)
        budget_remaining -= tokens_needed

    parts: list[str] = []
    if profile_block:
        parts.append(f"[User Profile]\n{profile_block}")
    if memory_lines:
        parts.append("[Relevant Memories]\n" + "\n".join(f"- {m}" for m in memory_lines))

    return {
        "system_prompt": system_prompt,
        "memory_block": "\n\n".join(parts),
    }
