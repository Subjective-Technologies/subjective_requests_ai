"""Server-side call to CLIProxy. The client key never leaves this process."""
from __future__ import annotations

import os
import time
from urllib.parse import urlsplit

import httpx

from .features import Feature

DEFAULT_PROXY_URL = "http://127.0.0.1:8317/v1"
DEFAULT_MESSAGE_MODEL = "claude-sonnet-5"
DEFAULT_MAX_TOKENS = 1024
PROXY_TIMEOUT_SECONDS = 120
RATE_LIMIT_PAUSE_SECONDS = 2


class ProxyError(Exception):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def proxy_url() -> str:
    return os.environ.get("CLIPROXY_URL", DEFAULT_PROXY_URL).rstrip("/")


def proxy_api_key() -> str:
    return os.environ.get("CLIPROXY_API_KEY", "").strip()


def message_model() -> str:
    return os.environ.get("SUBJECTIVE_REQUESTS_AI_MODEL", DEFAULT_MESSAGE_MODEL).strip() or DEFAULT_MESSAGE_MODEL


def complete_message(user_text: str, images: list[str] | None = None, *, client: httpx.Client | None = None) -> tuple[str, str]:
    """One user message. images are data URLs. The server chooses the model."""
    content: str | list = user_text
    if images:
        parts: list[dict] = []
        if user_text:
            parts.append({"type": "text", "text": user_text})
        for url in images:
            parts.append({"type": "image_url", "image_url": {"url": url}})
        content = parts
    return _complete(
        model=message_model(),
        messages=[{"role": "user", "content": content}],
        max_tokens=DEFAULT_MAX_TOKENS,
        client=client,
    )


def complete(feature: Feature, user_text: str, *, client: httpx.Client | None = None) -> tuple[str, str]:
    return _complete(
        model=feature.model,
        messages=[
            {"role": "system", "content": feature.system},
            {"role": "user", "content": user_text},
        ],
        max_tokens=feature.max_tokens,
        client=client,
    )


def _complete(model: str, messages: list, max_tokens: int, *, client: httpx.Client | None) -> tuple[str, str]:
    key = proxy_api_key()
    url = proxy_url()
    parts = urlsplit(url)
    if not key:
        raise ProxyError("proxy_unconfigured")
    if parts.scheme not in {"http", "https"} or not parts.netloc or parts.username or parts.password:
        raise ProxyError("proxy_unconfigured")
    body = {"model": model, "messages": messages, "max_tokens": max_tokens}
    owns_client = client is None
    client = client or httpx.Client(timeout=PROXY_TIMEOUT_SECONDS, trust_env=False)
    try:
        try:
            return _read(_post(client, url, key, body), model)
        except ProxyError as exc:
            if exc.code != "rate_limited":
                raise
            time.sleep(RATE_LIMIT_PAUSE_SECONDS)
            return _read(_post(client, url, key, body), model)
    finally:
        if owns_client:
            client.close()


def _post(client: httpx.Client, url: str, key: str, body: dict) -> httpx.Response:
    try:
        return client.post(url + "/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
    except httpx.HTTPError as exc:
        raise ProxyError("proxy_unreachable") from exc


def _read(response: httpx.Response, model: str) -> tuple[str, str]:
    if response.status_code == 429:
        raise ProxyError("rate_limited")
    if response.status_code != 200:
        raise ProxyError("proxy_rejected")
    try:
        data = response.json()
        message = data["choices"][0]["message"]["content"]
        model = str(data.get("model") or model)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ProxyError("proxy_rejected") from exc
    if not isinstance(message, str) or not message.strip():
        raise ProxyError("proxy_rejected")
    return message, model
