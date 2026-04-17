# tests/unit/test_assembler.py
import pytest
from rag_memory.memory.assembler import assemble_context, TOKEN_BUDGETS


def test_token_budgets_defined():
    assert "system_prompt" in TOKEN_BUDGETS
    assert "user_profile" in TOKEN_BUDGETS
    assert "long_term_memories" in TOKEN_BUDGETS
    assert "sliding_window" in TOKEN_BUDGETS


def test_assemble_context_respects_memory_budget():
    """Memories exceeding the budget should be truncated."""
    huge_memories = ["word " * 500 for _ in range(10)]  # each ~500 tokens
    result = assemble_context(
        system_prompt="You are helpful.",
        user_profile="Paul is an ML researcher.",
        long_term_memories=huge_memories,
        window_messages=[],
    )
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    memory_block_tokens = len(enc.encode(result["memory_block"]))
    assert memory_block_tokens <= TOKEN_BUDGETS["long_term_memories"] + 100


def test_assemble_context_always_includes_profile():
    result = assemble_context(
        system_prompt="You are helpful.",
        user_profile="Paul prefers Python.",
        long_term_memories=[],
        window_messages=[],
    )
    assert "Paul prefers Python" in result["memory_block"]


def test_assemble_context_empty_inputs():
    result = assemble_context(
        system_prompt="You are helpful.",
        user_profile="",
        long_term_memories=[],
        window_messages=[],
    )
    assert result["memory_block"] == ""
    assert result["system_prompt"] == "You are helpful."


def test_assemble_context_returns_system_prompt():
    result = assemble_context(
        system_prompt="Be concise.",
        user_profile="",
        long_term_memories=[],
        window_messages=[],
    )
    assert result["system_prompt"] == "Be concise."
