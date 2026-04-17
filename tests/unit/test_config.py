import os
from unittest.mock import patch


def test_settings_loads_from_env():
    env = {
        "OPENAI_API_KEY": "sk-test-key-123",
        "DATABASE_URL": "postgresql://postgres:postgres@localhost:5432/test",
        "REDIS_URL": "redis://localhost:6379/0",
    }
    with patch.dict(os.environ, env, clear=True):
        from importlib import reload

        import rag_memory.config as cfg_module
        reload(cfg_module)
        cfg_module._settings = None
        settings = cfg_module.get_settings()
        assert settings.openai_api_key.get_secret_value() == "sk-test-key-123"
        assert settings.openai_llm_model == "gpt-4o-mini"
        assert settings.openai_embedding_dimensions == 3072
        assert settings.max_window_size == 20
        assert settings.summarization_interval == 5
        cfg_module._settings = None


def test_settings_defaults():
    env = {
        "OPENAI_API_KEY": "sk-test",
        "DATABASE_URL": "postgresql://localhost/test",
        "REDIS_URL": "redis://localhost:6379/0",
    }
    with patch.dict(os.environ, env, clear=True):
        from importlib import reload

        import rag_memory.config as cfg_module
        reload(cfg_module)
        cfg_module._settings = None
        s = cfg_module.get_settings()
        assert s.qdrant_url == "http://localhost:6333"
        assert s.qdrant_collection_name == "user_memories"
        assert s.session_ttl_seconds == 3600
        cfg_module._settings = None
