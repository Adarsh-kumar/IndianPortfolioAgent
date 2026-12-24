from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib3.util.retry import Retry

import requests
from requests.adapters import HTTPAdapter

from indian_portfolio_agent.config import get_settings

# Transient HTTP statuses worth retrying with backoff.
_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

# Default retry budget for a single OpenRouter call.
DEFAULT_MAX_ATTEMPTS = 4
_BACKOFF_BASE_S = 1.0
_BACKOFF_CAP_S = 30.0


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class Citation:
    """A URL citation returned by the web-search plugin."""
    url: str
    title: str
    content: str  # snippet
    start_index: int = 0
    end_index: int = 0


@dataclass(frozen=True)
class ChatResponse:
    """Rich response that carries content + optional citations."""
    content: str
    citations: list[Citation] = field(default_factory=list)
    finish_reason: str = ""

    @property
    def was_truncated(self) -> bool:
        """True when the model hit the max_tokens ceiling mid-answer.

        Callers parsing strict JSON must check this: a truncated response
        yields unparseable output that is indistinguishable from an empty
        result unless the finish_reason is inspected.
        """
        return self.finish_reason == "length"


class OpenRouterError(RuntimeError):
    pass


class OpenRouterRetryableError(OpenRouterError):
    """A transient failure (rate limit, 5xx, timeout) that exhausted retries."""


# ---------------------------------------------------------------------------
# Thread-local persistent session with connection pooling
# ---------------------------------------------------------------------------
_thread_local = threading.local()


def _get_session() -> requests.Session:
    """Return a per-thread Session with keep-alive connection pooling."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=16,
            pool_maxsize=16,
            max_retries=Retry(total=0),  # we handle retries ourselves
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _thread_local.session = session
    return session


def _parse_annotations(message: dict) -> list[Citation]:
    """Extract url_citation annotations from the response message."""
    citations: list[Citation] = []
    for ann in message.get("annotations", []):
        if ann.get("type") == "url_citation":
            uc = ann.get("url_citation", {})
            citations.append(Citation(
                url=uc.get("url", ""),
                title=uc.get("title", ""),
                content=uc.get("content", ""),
                start_index=uc.get("start_index", 0),
                end_index=uc.get("end_index", 0),
            ))
    return citations


def openrouter_chat(
    messages: list[ChatMessage],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout_s: int = 90,
    extra_headers: dict[str, str] | None = None,
    json_mode: bool = True,
    plugins: list[dict[str, Any]] | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> str:
    """
    Call OpenRouter's chat completions endpoint.

    Returns the assistant message content as a string.  Note this discards
    ``finish_reason`` — if you parse the result as strict JSON, prefer
    ``openrouter_chat_rich()`` so you can detect truncation.
    """
    resp = _call(
        messages, model=model, temperature=temperature, max_tokens=max_tokens,
        timeout_s=timeout_s, extra_headers=extra_headers, json_mode=json_mode,
        plugins=plugins, max_attempts=max_attempts,
    )
    return resp.content


def openrouter_chat_rich(
    messages: list[ChatMessage],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout_s: int = 120,
    extra_headers: dict[str, str] | None = None,
    json_mode: bool = False,
    plugins: list[dict[str, Any]] | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> ChatResponse:
    """
    Call OpenRouter and return a ``ChatResponse`` with content + citations.

    Use this when the web-search plugin is enabled so you can access
    ``response.citations``, or when you need ``finish_reason`` to detect a
    truncated response.
    """
    return _call(
        messages, model=model, temperature=temperature, max_tokens=max_tokens,
        timeout_s=timeout_s, extra_headers=extra_headers, json_mode=json_mode,
        max_attempts=max_attempts,
        plugins=plugins,
    )


def _retry_after_seconds(resp: requests.Response, attempt: int) -> float:
    """Honour a Retry-After header when present, else exponential backoff."""
    raw = resp.headers.get("Retry-After")
    if raw:
        try:
            return min(float(raw), _BACKOFF_CAP_S)
        except ValueError:
            pass
    return _backoff_seconds(attempt)


def _backoff_seconds(attempt: int) -> float:
    """Exponential backoff with full jitter, capped."""
    window = min(_BACKOFF_BASE_S * (2 ** attempt), _BACKOFF_CAP_S)
    return random.uniform(0.0, window)


def _call(
    messages: list[ChatMessage],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout_s: int = 90,
    extra_headers: dict[str, str] | None = None,
    json_mode: bool = True,
    plugins: list[dict[str, Any]] | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> ChatResponse:
    """Internal call that returns a ChatResponse.

    Retries transient failures (429, 5xx, connection/read timeouts) with
    exponential backoff.  Non-transient errors (4xx other than rate limits)
    raise immediately — retrying those just burns quota.
    """
    s = get_settings()
    if s.openrouter_api_key is None:
        raise OpenRouterError("Missing IPA_OPENROUTER_API_KEY in environment/.env")

    base_url = s.openrouter_base_url.rstrip("/")
    url = f"{base_url}/chat/completions"
    payload: dict[str, Any] = {
        "model": model or s.openrouter_model,
        "temperature": float(temperature if temperature is not None else s.openrouter_temperature),
        "messages": [{"role": m.role, "content": m.content} for m in messages],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if plugins:
        payload["plugins"] = plugins

    headers = {
        "Authorization": f"Bearer {s.openrouter_api_key.get_secret_value()}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    session = _get_session()
    body = json.dumps(payload)
    last_error: str = ""

    for attempt in range(max_attempts):
        is_last = attempt == max_attempts - 1

        try:
            resp = session.post(url, headers=headers, data=body, timeout=timeout_s)
        except (requests.Timeout, requests.ConnectionError) as e:
            # Previously these escaped as a bare exception and the caller
            # dropped the whole batch.  Retry them.
            last_error = f"{type(e).__name__}: {e}"
            if is_last:
                raise OpenRouterRetryableError(
                    f"OpenRouter unreachable after {max_attempts} attempts: {last_error}"
                ) from e
            time.sleep(_backoff_seconds(attempt))
            continue

        if resp.status_code in _RETRYABLE_STATUS:
            last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if is_last:
                raise OpenRouterRetryableError(
                    f"OpenRouter failed after {max_attempts} attempts: {last_error}"
                )
            time.sleep(_retry_after_seconds(resp, attempt))
            continue

        if resp.status_code >= 400:
            # Non-transient (bad request, auth, unknown model) — fail fast.
            raise OpenRouterError(f"OpenRouter error {resp.status_code}: {resp.text[:500]}")

        data = resp.json()
        try:
            choice = data["choices"][0]
            message = choice["message"]
            content = str(message.get("content", ""))
            citations = _parse_annotations(message)
            return ChatResponse(
                content=content,
                citations=citations,
                finish_reason=str(choice.get("finish_reason") or ""),
            )
        except (KeyError, IndexError, TypeError) as e:
            raise OpenRouterError(f"Unexpected OpenRouter response shape: {data}") from e

    # Unreachable: the loop either returns or raises on the final attempt.
    raise OpenRouterRetryableError(f"OpenRouter call failed: {last_error}")

