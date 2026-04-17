from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_extract_session_facts_returns_structured():
    mock_response = AsyncMock()
    mock_response.choices = [
        AsyncMock(
            message=AsyncMock(
                content='{"summary_text": "Paul discussed RAG pipelines.", '
                        '"key_topics": ["RAG"], "extracted_facts": [], '
                        '"open_questions": [], "preferences_updated": []}'
            )
        )
    ]
    with patch("rag_memory.summarization.session.AsyncOpenAI") as MockOAI:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        MockOAI.return_value = mock_client

        from rag_memory.summarization.session import extract_session_facts
        result = await extract_session_facts(
            turns=[
                {"role": "user", "content": "Tell me about RAG"},
                {"role": "assistant", "content": "RAG stands for..."},
            ],
            user_id="user-abc",
            session_id="sess-123",
        )

    assert "summary_text" in result
    assert "key_topics" in result
    assert isinstance(result["extracted_facts"], list)


@pytest.mark.asyncio
async def test_extract_session_facts_handles_json_parse_error():
    mock_response = AsyncMock()
    mock_response.choices = [
        AsyncMock(message=AsyncMock(content="not valid json"))
    ]
    with patch("rag_memory.summarization.session.AsyncOpenAI") as MockOAI:
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        MockOAI.return_value = mock_client

        from rag_memory.summarization.session import extract_session_facts
        result = await extract_session_facts(
            turns=[{"role": "user", "content": "hi"}],
            user_id="user-abc",
            session_id="sess-123",
        )

    # Should return a safe fallback, not raise
    assert "summary_text" in result
