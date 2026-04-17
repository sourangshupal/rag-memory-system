# src/rag_memory/main.py
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from rich.logging import RichHandler

from rag_memory.api.routes import router
from rag_memory.chat.graph import close_graph, init_graph
from rag_memory.config import get_settings


def _configure_logging() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level,
        handlers=[RichHandler(rich_tracebacks=True)],
        format="%(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging()
    settings = get_settings()
    from rag_memory.profile.models import run_migrations
    from rag_memory.profile.repository import close_pool, init_pool
    pool = await init_pool(settings.database_url)
    await run_migrations(pool)
    await init_graph()
    from rag_memory.graph.zep_client import close_graph_store, init_graph_store
    await init_graph_store()
    yield
    await close_graph_store()
    await close_graph()
    await close_pool()


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Memory Chat API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
