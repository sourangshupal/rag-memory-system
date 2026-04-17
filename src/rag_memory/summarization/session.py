from __future__ import annotations

import json
import logging
from typing import Any

from openai import APITimeoutError, AsyncOpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_EXTRACTION_PROMPT = """\
You are a memory extraction assistant. Given a conversation, extract the following as JSON:

{{
  "summary_text": "<2-3 sentence summary of the conversation>",
  "key_topics": ["<topic1>", "<topic2>"],
  "extracted_facts": [
    {{"subject": "user", "relation": "<relation>", "object": "<value>", "confidence": 0.9}}
  ],
  "open_questions": ["<unanswered question if any>"],
  "preferences_updated": [
    {{"key": "<preference_key>", "value": "<preference_value>", "confidence": 0.8}}
  ]
}}

Conversation:
{conversation}

Return ONLY the JSON object, no explanation."""

_FALLBACK: dict[str, Any] = {
    "summary_text": "",
    "key_topics": [],
    "extracted_facts": [],
    "open_questions": [],
    "preferences_updated": [],
}


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
)
async def extract_session_facts(
    turns: list[dict[str, str]],
    user_id: str,
    session_id: str,
) -> dict[str, Any]:
    settings = get_settings()
    client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())

    conversation = "\n".join(
        f"{t['role'].capitalize()}: {t['content']}" for t in turns
    )
    prompt = _EXTRACTION_PROMPT.format(conversation=conversation)

    response = await client.chat.completions.create(
        model=settings.openai_llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )

    raw = response.choices[0].message.content or ""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("JSON parse failed for session %s, returning fallback", session_id)
        return {**_FALLBACK, "summary_text": raw[:500]}
