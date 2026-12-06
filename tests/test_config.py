import pytest

from src.config import VENUES, load_settings


def test_defaults():
    s = load_settings()
    assert s.num_ctx == 8192
    assert s.model == "llama3"
    assert s.temperature == 0.0
    assert s.section_token_budget == 2500
    assert VENUES == ("ieee", "acm", "arr")


def test_env_override(monkeypatch):
    monkeypatch.setenv("REVIEWER_MODEL", "llama3:8b")
    monkeypatch.setenv("REVIEWER_OLLAMA_URL", "http://127.0.0.1:9999")
    s = load_settings()
    assert s.model == "llama3:8b"
    assert s.ollama_url == "http://127.0.0.1:9999"


def test_at_most_four_checks_per_llm_call_by_default():
    from src.config import Settings

    assert Settings().max_checks_per_call == 4


def test_failure_handling_defaults():
    from src.config import Settings

    s = Settings()
    assert s.llm_timeout_s == 600.0
    assert s.llm_attempts == 2
    assert s.fallback_model is None


def test_fallback_model_env_override(monkeypatch):
    monkeypatch.setenv("REVIEWER_FALLBACK_MODEL", "qwen2.5:7b")
    assert load_settings().fallback_model == "qwen2.5:7b"


def test_reranker_on_by_default(monkeypatch):
    from src.config import Settings

    monkeypatch.delenv("REVIEWER_RERANKER_MODEL", raising=False)
    assert Settings().reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert load_settings().reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert Settings().rerank_candidates == 20


@pytest.mark.parametrize("value", ["none", "off", "None", ""])
def test_reranker_env_var_turns_it_off(monkeypatch, value):
    monkeypatch.setenv("REVIEWER_RERANKER_MODEL", value)
    assert load_settings().reranker_model is None


def test_reranker_env_var_picks_another_model(monkeypatch):
    monkeypatch.setenv("REVIEWER_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L12-v2")
    assert load_settings().reranker_model == "cross-encoder/ms-marco-MiniLM-L12-v2"
