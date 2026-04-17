from __future__ import annotations

import logging

from celery import Celery

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)


def _make_celery() -> Celery:
    settings = get_settings()
    return Celery(
        "rag_memory",
        broker=settings.redis_url,
        backend=settings.redis_url,
    )


celery_app = _make_celery()


@celery_app.task(bind=True, max_retries=3, default_retry_delay=5)
def write_back_turn(
    self,
    user_id: str,
    session_id: str,
    user_message: str,
    assistant_message: str,
) -> None:
    """Persist a completed turn to Mem0 vector store."""
    import asyncio

    from rag_memory.memory.client import add_memory

    async def _run() -> None:
        await add_memory(
            messages=[
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ],
            user_id=user_id,
        )

    try:
        asyncio.get_event_loop().run_until_complete(_run())
    except Exception as exc:
        logger.error("write_back_turn failed: %s", exc, exc_info=True)
        raise self.retry(exc=exc) from exc


@celery_app.task(bind=True, max_retries=3, default_retry_delay=10)
def process_session_end(
    self,
    user_id: str,
    session_id: str,
    turns: list[dict[str, str]],
) -> None:
    """Run session summarization + entity extraction on session end."""
    import asyncio

    from rag_memory.memory.client import add_memory
    from rag_memory.summarization.session import extract_session_facts

    async def _run() -> None:
        facts = await extract_session_facts(turns, user_id, session_id)
        if facts["summary_text"]:
            await add_memory(
                messages=[{"role": "system", "content": facts["summary_text"]}],
                user_id=user_id,
            )
        logger.info(
            "Session %s processed: %d facts extracted",
            session_id,
            len(facts.get("extracted_facts", [])),
        )

        # Write extracted facts to PostgreSQL
        from rag_memory.profile.repository import upsert_fact, upsert_preference
        for fact in facts.get("extracted_facts", []):
            if fact.get("subject") == "user":
                await upsert_fact(
                    user_id=user_id,
                    key=fact["relation"],
                    value=fact["object"],
                    confidence=fact.get("confidence", 0.5),
                    session_id=session_id,
                )
        for pref in facts.get("preferences_updated", []):
            await upsert_preference(
                user_id=user_id,
                key=pref["key"],
                value=pref["value"],
                confidence=pref.get("confidence", 0.5),
                session_id=session_id,
            )

        # Add session summary as an episode in the knowledge graph
        if facts["summary_text"]:
            from datetime import datetime

            from rag_memory.graph.zep_client import add_episode
            await add_episode(
                name=f"session_{session_id}",
                body=facts["summary_text"],
                reference_time=datetime.utcnow(),
            )

    try:
        asyncio.get_event_loop().run_until_complete(_run())
    except Exception as exc:
        logger.error("process_session_end failed: %s", exc, exc_info=True)
        raise self.retry(exc=exc) from exc


@celery_app.task(bind=True, max_retries=3, default_retry_delay=5)
def run_incremental_summary(
    self,
    session_id: str,
    new_turns: list[dict[str, str]],
) -> None:
    """Run rolling incremental summarization every N turns."""
    import asyncio

    from rag_memory.summarization.incremental import update_incremental_summary

    try:
        asyncio.get_event_loop().run_until_complete(
            update_incremental_summary(session_id=session_id, new_turns=new_turns)
        )
    except Exception as exc:
        logger.error("run_incremental_summary failed: %s", exc, exc_info=True)
        raise self.retry(exc=exc) from exc


celery_app.conf.beat_schedule = {
    # Production: iterate all active users.
    # Trigger manually per user_id via: decay_old_memories.delay(user_id)
}


@celery_app.task(bind=True, max_retries=2)
def decay_old_memories(self, user_id: str) -> None:
    """
    Decay importance_score for memories not accessed in >90 days.
    Currently logs intent; production would query Qdrant directly to update scores.
    """
    import asyncio

    async def _run() -> None:
        logger.info("Decay task triggered for user %s (no-op in Mem0 abstraction)", user_id)

    try:
        asyncio.get_event_loop().run_until_complete(_run())
    except Exception as exc:
        logger.error("decay_old_memories failed: %s", exc, exc_info=True)
        raise self.retry(exc=exc) from exc
