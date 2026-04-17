from __future__ import annotations

import logging

import redis.asyncio as aioredis
from openai import APITimeoutError, AsyncOpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_INCREMENTAL_PROMPT = """\
Given the previous running summary and new conversation turns, produce an updated concise summary \
(under 400 words) that preserves all important facts, user preferences, and open questions.

Previous summary:
{previous_summary}

New turns:
{new_turns}

Updated summary:"""


def should_summarize(turn_count: int, interval: int) -> bool:
    """Check if a summarization should occur at this turn count.

    Args:
        turn_count: The current turn number.
        interval: The summarization interval (summarize every N turns).

    Returns:
        True if (turn_count > 0 and turn_count % interval == 0), False otherwise.
    """
    return turn_count > 0 and turn_count % interval == 0


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
)
async def update_incremental_summary(
    session_id: str,
    new_turns: list[dict[str, str]],
) -> str:
    """Update the rolling incremental summary with new conversation turns.

    Retrieves the previous summary from Redis, generates a new condensed summary
    incorporating the new turns, and stores it back to Redis.

    Args:
        session_id: The session identifier.
        new_turns: List of dicts with 'role' and 'content' keys.

    Returns:
        The updated summary text.
    """
    settings = get_settings()
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    key = f"summary:{session_id}:incremental"

    try:
        previous_summary = await r.get(key) or ""

        turns_text = "\n".join(
            f"{t['role'].capitalize()}: {t['content']}" for t in new_turns
        )
        prompt = _INCREMENTAL_PROMPT.format(
            previous_summary=previous_summary or "(none yet)",
            new_turns=turns_text,
        )

        client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
        response = await client.chat.completions.create(
            model=settings.openai_llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=500,
        )

        updated = response.choices[0].message.content or ""
        await r.setex(key, settings.session_ttl_seconds * 2, updated)
    finally:
        await r.aclose()

    logger.debug("Incremental summary updated for session %s", session_id)
    return updated
