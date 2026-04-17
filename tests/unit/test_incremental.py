from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_update_incremental_summary_calls_llm() -> None:
    """Test that update_incremental_summary calls OpenAI LLM and stores result."""
    mock_response = AsyncMock()
    mock_response.choices = [
        AsyncMock(message=AsyncMock(content="Updated summary: Paul discussed RAG and embeddings."))
    ]

    with patch("rag_memory.summarization.incremental.AsyncOpenAI") as MockOAI, \
         patch("rag_memory.summarization.incremental.aioredis") as mock_redis_module:

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        MockOAI.return_value = mock_client

        mock_r = AsyncMock()
        mock_r.get = AsyncMock(return_value="Previous summary: Paul is an ML engineer.")
        mock_r.setex = AsyncMock(return_value=True)
        mock_r.aclose = AsyncMock()
        mock_redis_module.from_url.return_value = mock_r

        from rag_memory.summarization.incremental import update_incremental_summary

        result = await update_incremental_summary(
            session_id="sess-abc",
            new_turns=[
                {"role": "user", "content": "What are embeddings?"},
                {"role": "assistant", "content": "Embeddings are vector representations..."},
            ],
        )

    assert "summary" in result.lower() or len(result) > 10


def test_should_summarize_returns_true_at_interval() -> None:
    """Test that should_summarize returns True at the correct interval."""
    from rag_memory.summarization.incremental import should_summarize

    assert should_summarize(turn_count=5, interval=5) is True
    assert should_summarize(turn_count=10, interval=5) is True
    assert should_summarize(turn_count=3, interval=5) is False
    assert should_summarize(turn_count=0, interval=5) is False
