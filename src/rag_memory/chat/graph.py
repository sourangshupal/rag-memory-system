from __future__ import annotations

import logging

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, StateGraph
from psycopg_pool import AsyncConnectionPool

from rag_memory.chat.nodes import generate_node, retrieve_node
from rag_memory.chat.state import AgentState
from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

_graph = None
_pool: AsyncConnectionPool | None = None


async def init_graph() -> None:
    """Called once from FastAPI lifespan. Sets up PG pool + checkpointer."""
    global _graph, _pool
    settings = get_settings()

    _pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        max_size=20,
        open=False,
    )
    await _pool.open()

    checkpointer = AsyncPostgresSaver(_pool)
    await checkpointer.setup()

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    _graph = builder.compile(checkpointer=checkpointer)
    logger.info("LangGraph StateGraph initialized with PostgreSQL checkpointer")


async def close_graph() -> None:
    """Called on FastAPI shutdown."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def get_graph():
    if _graph is None:
        raise RuntimeError("Graph not initialized — call init_graph() first")
    return _graph
