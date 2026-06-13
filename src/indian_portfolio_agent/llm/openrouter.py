from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any
from urllib3.util.retry import Retry

import requests
from requests.adapters import HTTPAdapter

from indian_portfolio_agent.config import get_settings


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


class OpenRouterError(RuntimeError):
    pass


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
) -> str:
    """
    Call OpenRouter's chat completions endpoint.

    Returns the assistant message content as a string.
    For web-search with citations, use ``openrouter_chat_rich()`` instead.
    """
    resp = _call(
        messages, model=model, temperature=temperature, max_tokens=max_tokens,
        timeout_s=timeout_s, extra_headers=extra_headers, json_mode=json_mode,
        plugins=plugins,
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
) -> ChatResponse:
    """
    Call OpenRouter and return a ``ChatResponse`` with content + citations.

    Use this when the web-search plugin is enabled so you can access
    ``response.citations``.
    """
    return _call(
        messages, model=model, temperature=temperature, max_tokens=max_tokens,
        timeout_s=timeout_s, extra_headers=extra_headers, json_mode=json_mode,
        plugins=plugins,
    )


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
) -> ChatResponse:
    """Internal call that returns a ChatResponse."""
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
    resp = session.post(url, headers=headers, data=json.dumps(payload), timeout=timeout_s)
    if resp.status_code >= 400:
        raise OpenRouterError(f"OpenRouter error {resp.status_code}: {resp.text[:500]}")

    data = resp.json()
    try:
        message = data["choices"][0]["message"]
        content = str(message.get("content", ""))
        citations = _parse_annotations(message)
        return ChatResponse(content=content, citations=citations)
    except Exception as e:  # pragma: no cover
        raise OpenRouterError(f"Unexpected OpenRouter response shape: {data}") from e

