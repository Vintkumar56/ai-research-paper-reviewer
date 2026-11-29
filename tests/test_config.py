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
