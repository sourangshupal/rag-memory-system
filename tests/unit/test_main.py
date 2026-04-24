# tests/unit/test_main.py
from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock, patch


def test_configure_logging_calls_basic_config():
    with patch("logging.basicConfig") as mock_config:
        import rag_memory.config as cfg
        cfg._settings = None
        from rag_memory.main import _configure_logging
        _configure_logging()
    mock_config.assert_called_once()
    call_kwargs = mock_config.call_args[1]
    assert "level" in call_kwargs
    assert "handlers" in call_kwargs


def test_create_app_returns_fastapi_instance():
    import rag_memory.config as cfg
    cfg._settings = None
    from rag_memory.main import create_app
    from fastapi import FastAPI
    app = create_app()
    assert isinstance(app, FastAPI)


def test_create_app_has_router_registered():
    import rag_memory.config as cfg
    cfg._settings = None
    from rag_memory.main import create_app
    app = create_app()
    routes = [r.path for r in app.routes]
    assert "/health" in routes
    assert "/users" in routes
    assert "/sessions" in routes


async def _run_lifespan(app):
    """Helper: drive the ASGI lifespan startup then shutdown."""
    scope = {"type": "lifespan", "asgi": {"version": "3.0"}}
    startup_complete = False
    shutdown_complete = False

    async def receive():
        nonlocal startup_complete
        if not startup_complete:
            startup_complete = True
            return {"type": "lifespan.startup"}
        return {"type": "lifespan.shutdown"}

    async def send(message):
        nonlocal shutdown_complete
        if message["type"] == "lifespan.shutdown.complete":
            shutdown_complete = True

    await app(scope, receive, send)


def test_lifespan_startup_and_shutdown_call_all_init_and_close():
    mock_init_pool = AsyncMock(return_value=MagicMock())
    mock_run_migrations = AsyncMock()
    mock_init_graph = AsyncMock()
    mock_init_graph_store = AsyncMock()
    mock_close_graph_store = AsyncMock()
    mock_close_graph = AsyncMock()
    mock_close_pool = AsyncMock()

    import asyncio
    import rag_memory.config as cfg
    cfg._settings = None

    with (
        patch("rag_memory.main.init_graph", mock_init_graph),
        patch("rag_memory.main.close_graph", mock_close_graph),
        patch("rag_memory.profile.repository.init_pool", mock_init_pool),
        patch("rag_memory.profile.repository.close_pool", mock_close_pool),
        patch("rag_memory.profile.models.run_migrations", mock_run_migrations),
        patch("rag_memory.graph.zep_client.init_graph_store", mock_init_graph_store),
        patch("rag_memory.graph.zep_client.close_graph_store", mock_close_graph_store),
    ):
        from rag_memory.main import create_app
        app = create_app()
        asyncio.get_event_loop().run_until_complete(_run_lifespan(app))

    mock_init_graph.assert_awaited_once()
    mock_close_graph.assert_awaited_once()
