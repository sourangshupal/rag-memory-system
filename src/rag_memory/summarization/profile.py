from __future__ import annotations

import logging

from openai import APITimeoutError, AsyncOpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from rag_memory.config import get_settings
from rag_memory.memory.client import search_memory

logger = logging.getLogger(__name__)

_PROFILE_PROMPT = """\
Given the following memory snippets about a user, write a concise user profile (under 300 words) \
covering: their goals, domain expertise, ongoing projects, preferences, and recurring topics. \
Be factual — only include what is evidenced in the snippets.

Memory snippets:
{snippets}

User profile:"""


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
)
async def build_user_profile_summary(user_id: str) -> str:
    """Build a concise user profile by synthesizing memory snippets via LLM."""
    settings = get_settings()

    memories = await search_memory(
        query="user profile goals preferences expertise projects",
        user_id=user_id,
        top_k=30,
    )

    if not memories:
        logger.info("No memories found for user %s — skipping profile roll-up", user_id)
        return ""

    snippets = "\n".join(f"- {m.get('memory', m.get('text', ''))}" for m in memories)
    prompt = _PROFILE_PROMPT.format(snippets=snippets)

    client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
    response = await client.chat.completions.create(
        model=settings.openai_llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=400,
    )

    summary = response.choices[0].message.content or ""
    logger.info("Profile summary built for user %s (%d chars)", user_id, len(summary))
    return summary
