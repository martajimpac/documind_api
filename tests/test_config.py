"""Chat settings (SPEC RF-02, RF-12)."""

import pytest

from app.core.config import get_settings


@pytest.fixture(autouse=True)
def base_env(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co/")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "secret")
    for name in (
        "GROQ_API_KEY", "GROQ_MODEL", "GROQ_BASE_URL", "RAG_TOP_K", "RAG_MIN_SIMILARITY",
        "CHAT_MAX_QUESTION_CHARS", "CHAT_RATE_LIMIT_PER_MINUTE", "GROQ_MAX_RETRY_WAIT_SECONDS", "GROQ_REASONING_EFFORT",
    ):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_and_optional_groq_key():
    settings = get_settings()

    assert settings.groq_api_key is None
    assert settings.groq_model == "openai/gpt-oss-120b"
    assert settings.groq_reasoning_effort == "low"
    assert settings.groq_base_url == "https://api.groq.com/openai/v1"
    assert settings.rag_top_k == 6
    assert settings.rag_min_similarity == 0.5  # calibrated in rag-chat T-12 (2026-12-21)
    assert settings.chat_max_question_chars == 1000
    assert settings.chat_rate_limit_per_minute == 10
    assert settings.groq_max_retry_wait_seconds == 5.0


def test_overrides_from_the_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", " gsk_test ")
    monkeypatch.setenv("RAG_TOP_K", "4")
    monkeypatch.setenv("RAG_MIN_SIMILARITY", "0.4")
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "2")
    settings = get_settings()

    assert settings.groq_api_key == "gsk_test"
    assert settings.rag_top_k == 4
    assert settings.rag_min_similarity == 0.4
    assert settings.chat_rate_limit_per_minute == 2


def test_reasoning_effort_can_be_changed_or_turned_off(monkeypatch):
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "medium")
    assert get_settings().groq_reasoning_effort == "medium"

    get_settings.cache_clear()
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "off")
    assert get_settings().groq_reasoning_effort is None
