import httpx
import pytest
import requests

from src.config import Settings
from src.llm.client import (
    LLMConnectionError,
    LLMOutputError,
    LLMTimeoutError,
    OllamaUnavailableError,
    PromptTooLongError,
    check_ollama,
    is_transient,
    make_llm,
    structured_call,
)
from src.llm.schemas import InvalidOutput, ReviewComment, SectionReview
from tests.fakes import ScriptedLLM

S = Settings()
GOOD = SectionReview(comments=[ReviewComment(kind="strength", text="Clear statement of the task.")])


def test_make_llm_sets_context_and_determinism():
    llm = make_llm(S)
    assert llm.num_ctx == 8192
    assert llm.temperature == 0
    assert llm.seed == 42
    assert llm.model == "llama3"
    assert llm.base_url == "http://localhost:11434"
    assert llm.num_predict == S.output_reserve_tokens


def test_structured_call_uses_json_schema_method():
    fake = ScriptedLLM([GOOD])
    structured_call(fake, SectionReview, "sys", "user", settings=S)
    assert fake.bindings[0] == (SectionReview, "json_schema", True)


def test_structured_call_returns_parsed():
    fake = ScriptedLLM([GOOD])
    assert structured_call(fake, SectionReview, "sys", "user", settings=S) == GOOD
    assert len(fake.calls) == 1


def test_structured_call_retries_once_then_succeeds():
    fake = ScriptedLLM([("bad", "{oops"), GOOD])
    assert structured_call(fake, SectionReview, "sys", "user", settings=S) == GOOD
    assert len(fake.calls) == 2
    assert "previous output was invalid" in fake.calls[1][-1].content


def test_structured_call_retries_once_then_raises():
    fake = ScriptedLLM([("bad", "{oops"), ("bad", "{still bad")])
    with pytest.raises(LLMOutputError) as exc:
        structured_call(fake, SectionReview, "sys", "user", settings=S)
    assert len(fake.calls) == 2
    assert exc.value.schema_name == "SectionReview"
    assert exc.value.raw_text == "{still bad"


def test_validation_failure_triggers_retry():
    calls = []

    def validate(out):
        calls.append(out)
        if len(calls) == 1:
            raise InvalidOutput("paper_quote 'x' does not appear verbatim")

    fake = ScriptedLLM([GOOD, GOOD])
    assert structured_call(fake, SectionReview, "sys", "user", settings=S, validate=validate) == GOOD
    assert len(fake.calls) == 2
    assert "does not appear verbatim" in fake.calls[1][-1].content


def test_prompt_too_long_is_refused_before_call():
    fake = ScriptedLLM([GOOD])
    with pytest.raises(PromptTooLongError):
        structured_call(fake, SectionReview, "sys", "x" * 40000, settings=S)
    assert fake.calls == []


def test_connection_error_is_not_retried():
    fake = ScriptedLLM([httpx.ConnectError("refused"), GOOD])
    with pytest.raises(OllamaUnavailableError, match="ollama serve"):
        structured_call(fake, SectionReview, "sys", "user", settings=S)
    assert len(fake.calls) == 1


def test_make_llm_sets_request_timeout():
    llm = make_llm(S)
    assert llm.client_kwargs["timeout"] == S.llm_timeout_s
    assert llm._client._client.timeout.read == S.llm_timeout_s  # reaches the real httpx client


def test_timeout_raises_llm_timeout_error_without_inner_retry():
    fake = ScriptedLLM([httpx.ReadTimeout("timed out"), GOOD])
    with pytest.raises(LLMTimeoutError, match="600"):
        structured_call(fake, SectionReview, "sys", "user", settings=S)
    assert len(fake.calls) == 1


@pytest.mark.parametrize("exc", [httpx.ConnectError("refused"), ConnectionError("dropped"),
                                 httpx.RemoteProtocolError("peer closed connection mid-response"),
                                 httpx.ReadError("connection reset")])
def test_connection_drop_raises_llm_connection_error(exc):
    fake = ScriptedLLM([exc])
    with pytest.raises(LLMConnectionError, match="ollama serve") as info:
        structured_call(fake, SectionReview, "sys", "user", settings=S)
    assert isinstance(info.value, OllamaUnavailableError)  # CLI and app handling unchanged


def test_is_transient_only_for_timeouts_and_connection_drops():
    assert is_transient(LLMTimeoutError("t"))
    assert is_transient(LLMConnectionError("c"))
    assert not is_transient(LLMOutputError("SectionReview", "bad", ""))
    assert not is_transient(PromptTooLongError("long"))
    assert not is_transient(OllamaUnavailableError("Model 'llama3' not found"))
    assert not is_transient(ValueError("x"))


class _Resp:
    def __init__(self, models):
        self._models = models

    def raise_for_status(self):
        pass

    def json(self):
        return {"models": [{"name": m} for m in self._models]}


def test_check_ollama_down(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(OllamaUnavailableError, match="ollama serve"):
        check_ollama(S)


def test_check_ollama_model_missing(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(["mistral:latest"]))
    with pytest.raises(OllamaUnavailableError, match="ollama pull llama3"):
        check_ollama(S)


def test_check_ollama_ok_with_latest_tag(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(["llama3:latest"]))
    check_ollama(S)
