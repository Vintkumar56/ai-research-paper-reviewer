"""The only module that talks to the LLM: ChatOllama with JSON-schema structured output."""

from __future__ import annotations

import threading
from typing import Callable, TypeVar

import httpx
import requests
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.llm.schemas import InvalidOutput
from src.parsing.sections import estimate_tokens

T = TypeVar("T", bound=BaseModel)


class LLMOutputError(RuntimeError):
    def __init__(self, schema_name: str, last_error: str, raw_text: str):
        super().__init__(f"{schema_name}: invalid LLM output after one retry: {last_error}")
        self.schema_name = schema_name
        self.last_error = last_error
        self.raw_text = raw_text


class PromptTooLongError(ValueError):
    pass


class OllamaUnavailableError(RuntimeError):
    pass


class LLMConnectionError(OllamaUnavailableError):
    """The connection to Ollama failed or dropped during a request (transient: worth retrying)."""


class LLMTimeoutError(RuntimeError):
    """An Ollama request took longer than `llm_timeout_s` (transient: worth retrying)."""


def is_transient(exc: BaseException) -> bool:
    """Errors a retry or the fallback model may fix. Invalid output and too-long prompts are not."""
    return isinstance(exc, (LLMTimeoutError, LLMConnectionError))


def _not_running(settings: Settings) -> LLMConnectionError:
    return LLMConnectionError(
        f"Ollama is not running at {settings.ollama_url}. Start it with: ollama serve"
    )


class _CountingBound:
    def __init__(self, owner: "CountingLLM", bound):
        self._owner, self._bound = owner, bound

    def invoke(self, messages, *args, **kwargs):
        with self._owner._count_lock:
            self._owner.llm_calls += 1
        return self._bound.invoke(messages, *args, **kwargs)


class CountingLLM:
    """Wraps a chat model; `llm_calls` counts every request sent (retries included).
    Other attributes are passed through to the wrapped model."""

    def __init__(self, inner):
        self.inner = inner
        self.llm_calls = 0
        self._count_lock = threading.Lock()

    def with_structured_output(self, *args, **kwargs):
        return _CountingBound(self, self.inner.with_structured_output(*args, **kwargs))

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def make_llm(settings: Settings, model: str | None = None) -> ChatOllama:
    return ChatOllama(
        model=model or settings.model,
        base_url=settings.ollama_url,
        temperature=settings.temperature,
        num_ctx=settings.num_ctx,
        num_predict=settings.output_reserve_tokens,
        seed=settings.seed,
        client_kwargs={"timeout": settings.llm_timeout_s},
    )


def _model_present(wanted: str, names: list[str]) -> bool:
    if ":" in wanted:
        return wanted in names
    return any(n == wanted or n.split(":")[0] == wanted for n in names)


def check_ollama(settings: Settings) -> None:
    try:
        resp = requests.get(f"{settings.ollama_url}/api/tags", timeout=3)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise _not_running(settings) from e
    names = [m.get("name", "") for m in resp.json().get("models", [])]
    if not _model_present(settings.model, names):
        raise OllamaUnavailableError(
            f"Model '{settings.model}' not found in Ollama. Run: ollama pull {settings.model}"
        )


def structured_call(llm, schema: type[T], system: str, user: str, *, settings: Settings,
                    validate: Callable[[T], None] | None = None) -> T:
    budget = settings.num_ctx - settings.output_reserve_tokens
    used = estimate_tokens(system + user)
    if used > budget:
        raise PromptTooLongError(f"prompt is ~{used} tokens; limit is {budget} (num_ctx {settings.num_ctx})")

    bound = llm.with_structured_output(schema, method="json_schema", include_raw=True)
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    last_error, raw_text = "", ""
    for attempt in range(2):
        try:
            result = bound.invoke(messages)
        except httpx.TimeoutException as e:
            raise LLMTimeoutError(f"LLM request timed out after {settings.llm_timeout_s:g} s") from e
        except (httpx.TransportError, ConnectionError) as e:  # refused, reset or dropped mid-response
            raise _not_running(settings) from e
        raw = result.get("raw")
        raw_text = getattr(raw, "content", "") or ""
        parsed = result.get("parsed")
        err = result.get("parsing_error")
        if err is None and parsed is None:
            err = ValueError("no structured output returned")
        if err is None:
            try:
                if validate is not None:
                    validate(parsed)
                return parsed
            except (InvalidOutput, ValidationError) as e:
                err = e
        last_error = str(err)
        if attempt == 0:
            messages = messages + [HumanMessage(content=(
                f"Your previous output was invalid: {last_error}. "
                "Return only JSON matching the schema."
            ))]
    raise LLMOutputError(schema.__name__, last_error, raw_text)
