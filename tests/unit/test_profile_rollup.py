from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_build_user_profile_summary_returns_text():
    mock_response = AsyncMock()
    mock_response.choices = [
        AsyncMock(
            message=AsyncMock(
                content="Paul is an ML researcher at KrishAI. He prefers Python and technical responses."
            )
        )
    ]

    with patch("rag_memory.summarization.profile.AsyncOpenAI") as MockOAI, patch(
        "rag_memory.summarization.profile.search_memory",
        AsyncMock(return_value=[
            {"memory": "Paul works at KrishAI"},
            {"memory": "Paul prefers Python"},
        ]),
    ):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        MockOAI.return_value = mock_client

        from rag_memory.summarization.profile import build_user_profile_summary

        summary = await build_user_profile_summary(user_id="user-abc")

    assert "Paul" in summary
    assert len(summary) > 10


@pytest.mark.asyncio
async def test_build_user_profile_summary_empty_when_no_memories():
    with patch(
        "rag_memory.summarization.profile.search_memory",
        AsyncMock(return_value=[]),
    ):
        from rag_memory.summarization.profile import build_user_profile_summary

        summary = await build_user_profile_summary(user_id="user-xyz")

    assert summary == ""
