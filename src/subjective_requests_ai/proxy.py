"""Server-side call to CLIProxy. The client key never leaves this process."""
from __future__ import annotations

import logging
import os
import re
import time
from urllib.parse import urlsplit

import httpx

from .features import Feature

log = logging.getLogger(__name__)

DEFAULT_PROXY_URL = "http://127.0.0.1:8317/v1"
# The model for /message calls that name no provider or model, and for the speech
# feature. Claude Haiku reads images, is the fastest Claude model and costs about a
# twentieth of Sonnet; on VirtuaGlass's prompts it matched deepseek-flash, which it
# replaced (2026_12_29). SUBJECTIVE_REQUESTS_AI_MODEL overrides it.
DEFAULT_MESSAGE_MODEL = "claude/claude-haiku-5-5"
DEFAULT_MAX_TOKENS = 1024
# Image calls (Solve Problem) need room: a 1,024-token answer was cut off, and
# DeepSeek counts its reasoning as output. When reasoning uses the whole limit the
# answer comes back empty, and the call goes to the fallback model.
IMAGE_MAX_TOKENS = 8192
PROXY_TIMEOUT_SECONDS = 120
RATE_LIMIT_PAUSE_SECONDS = 2
# When the chosen model fails a /message call, this "<provider>/<model>" answers instead
# (unless the chosen model is this one).
# SUBJECTIVE_REQUESTS_AI_FALLBACK_MODEL overrides it; "off" turns the fallback off.
DEFAULT_FALLBACK_MODEL = "claude/claude-sonnet-5"
# (first model, fallback) seconds. VirtuaGlass gives up after 120 s with images and
# 90 s without, so both attempts must fit in that.
IMAGE_ATTEMPT_SECONDS = (50, 60)
TEXT_ATTEMPT_SECONDS = (30, 50)
MODELS_TTL_SECONDS = 300
MAX_MODEL_NAME = 128

_models_cache: tuple[float, frozenset[str]] | None = None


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


def allowed_models(*, client: httpx.Client | None = None) -> frozenset[str]:
    """Models a caller may name.

    SUBJECTIVE_REQUESTS_AI_MODELS (comma-separated) limits the choice when it is set.
    Otherwise the caller may name any model CLIProxy lists at /v1/models.
    The server default is always allowed.
    """
    configured = _configured_models()
    if configured:
        return frozenset(configured | {message_model()})
    return frozenset(_proxy_models(client=client) | {message_model()})


def _proxy_models(*, client: httpx.Client | None) -> frozenset[str]:
    global _models_cache
    now = time.monotonic()
    if _models_cache is not None and _models_cache[0] > now:
        return _models_cache[1]
    key = proxy_api_key()
    if not key:
        raise ProxyError("proxy_unconfigured")
    owns_client = client is None
    client = client or httpx.Client(timeout=PROXY_TIMEOUT_SECONDS, trust_env=False)
    try:
        try:
            response = client.get(proxy_url() + "/models", headers={"Authorization": f"Bearer {key}"})
        except httpx.HTTPError as exc:
            raise ProxyError("proxy_unreachable") from exc
    finally:
        if owns_client:
            client.close()
    if response.status_code != 200:
        raise ProxyError("proxy_rejected")
    try:
        names = frozenset(str(item["id"]) for item in response.json()["data"] if item.get("id"))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ProxyError("proxy_rejected") from exc
    _models_cache = (now + MODELS_TTL_SECONDS, names)
    return names


PROVIDER_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
DEFAULT_PROVIDER_MODELS = {"claude": "claude-sonnet-5", "deepseek": "deepseek-flash"}


class ModelRejected(Exception):
    """The caller named a model or provider this server does not offer."""

    def __init__(self, code: str = "unknown_model"):
        self.code = code
        super().__init__(code)


def provider_default_model(provider: str) -> str:
    """The model used when a caller names a provider and no model.

    SUBJECTIVE_REQUESTS_AI_PROVIDER_MODELS is "claude=claude-sonnet-5,deepseek=deepseek-flash".
    """
    defaults = dict(DEFAULT_PROVIDER_MODELS)
    for pair in os.environ.get("SUBJECTIVE_REQUESTS_AI_PROVIDER_MODELS", "").split(","):
        name, _, model = pair.partition("=")
        if name.strip() and model.strip():
            defaults[name.strip()] = model.strip()
    return defaults.get(provider, "")


def resolve_message_model(
    requested: str | None,
    provider: str | None = None,
    *,
    client: httpx.Client | None = None,
) -> str:
    """The model name sent to CLIProxy for one /message call.

    Without provider: the caller's model if allowed, else the server default.
    With provider: "<provider>/<model>". CLIProxy sends a prefixed name only to the
    API-key connection whose prefix is that provider.
    """
    name = (requested or "").strip()
    chosen_provider = (provider or "").strip()
    if not chosen_provider:
        if not name:
            return message_model()
        if len(name) > MAX_MODEL_NAME or name not in allowed_models(client=client):
            raise ModelRejected("unknown_model")
        return name
    if not PROVIDER_NAME.match(chosen_provider):
        raise ModelRejected("unknown_provider")
    offered = _proxy_models(client=client)
    if not any(model.startswith(chosen_provider + "/") for model in offered):
        raise ModelRejected("unknown_provider")
    if name.startswith(chosen_provider + "/"):
        name = name[len(chosen_provider) + 1:]
    default = provider_default_model(chosen_provider)
    name = name or default
    if not name:
        raise ModelRejected("model_required")
    full = f"{chosen_provider}/{name}"
    if len(full) > MAX_MODEL_NAME:
        raise ModelRejected("unknown_model")
    configured = _configured_models()
    if configured:
        allowed = full in configured or name in configured or name == default
    else:
        allowed = full in offered or name == default
    if not allowed:
        raise ModelRejected("unknown_model")
    return full


def _configured_models() -> set[str]:
    return {name.strip() for name in os.environ.get("SUBJECTIVE_REQUESTS_AI_MODELS", "").split(",") if name.strip()}


def complete_message(
    user_text: str,
    images: list[str] | None = None,
    *,
    model: str | None = None,
    client: httpx.Client | None = None,
    timeout: float = PROXY_TIMEOUT_SECONDS,
) -> tuple[str, str, dict | None]:
    """One user message. images are data URLs. model defaults to the server's model."""
    content: str | list = user_text
    if images:
        parts: list[dict] = []
        if user_text:
            parts.append({"type": "text", "text": user_text})
        for url in images:
            parts.append({"type": "image_url", "image_url": {"url": url}})
        content = parts
    return _complete(
        model=model or message_model(),
        messages=[{"role": "user", "content": content}],
        max_tokens=IMAGE_MAX_TOKENS if images else DEFAULT_MAX_TOKENS,
        client=client,
        timeout=timeout,
    )


def fallback_model() -> tuple[str, str] | None:
    """(provider, model) that answers when the chosen model fails, or None when it is off."""
    name = os.environ.get("SUBJECTIVE_REQUESTS_AI_FALLBACK_MODEL", "").strip() or DEFAULT_FALLBACK_MODEL
    provider, _, model = name.partition("/")
    return (provider, model) if provider and model else None


def complete_with_fallback(
    user_text: str, images: list[str] | None, *, model: str
) -> tuple[str, str, dict | None, str | None]:
    """complete_message, retried once on the fallback model when the chosen model fails.

    The last item is the fallback provider when it answered, else None: the meter prices
    the call by the provider that answered. When both fail, the first error is reported.
    """
    fallback = fallback_model()
    if fallback is not None and model == "/".join(fallback):
        fallback = None
    if fallback is None:
        return (*complete_message(user_text, images, model=model), None)
    first, second = IMAGE_ATTEMPT_SECONDS if images else TEXT_ATTEMPT_SECONDS
    try:
        return (*complete_message(user_text, images, model=model, timeout=first), None)
    except ProxyError as exc:
        provider, name = fallback
        log.warning("%s failed (%s); asking %s/%s", model, exc.code, provider, name)
        try:
            chosen = resolve_message_model(name, provider)
            return (*complete_message(user_text, images, model=chosen, timeout=second), provider)
        except (ProxyError, ModelRejected) as again:
            log.warning("the fallback failed too (%s)", again.code)
            raise exc from again


def complete(feature: Feature, user_text: str, *, client: httpx.Client | None = None) -> tuple[str, str, dict | None]:
    return _complete(
        model=feature.model,
        messages=[
            {"role": "system", "content": feature.system},
            {"role": "user", "content": user_text},
        ],
        max_tokens=feature.max_tokens,
        client=client,
    )


def _complete(
    model: str, messages: list, max_tokens: int, *, client: httpx.Client | None, timeout: float = PROXY_TIMEOUT_SECONDS
) -> tuple[str, str, dict | None]:
    key = proxy_api_key()
    url = proxy_url()
    parts = urlsplit(url)
    if not key:
        raise ProxyError("proxy_unconfigured")
    if parts.scheme not in {"http", "https"} or not parts.netloc or parts.username or parts.password:
        raise ProxyError("proxy_unconfigured")
    body = {"model": model, "messages": messages, "max_tokens": max_tokens}
    owns_client = client is None
    client = client or httpx.Client(timeout=timeout, trust_env=False)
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


def _read(response: httpx.Response, model: str) -> tuple[str, str, dict | None]:
    """The reply text, the model that answered, and CLIProxy's token usage for this call."""
    if response.status_code == 429:
        raise ProxyError("rate_limited")
    if response.status_code != 200:
        # The status only: an upstream body can hold account details or the prompt.
        log.warning("upstream refused the call: status=%s model=%s", response.status_code, model)
        raise ProxyError("proxy_rejected")
    try:
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]["content"]
        finish = choice.get("finish_reason")
        model = str(data.get("model") or model)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        log.warning("upstream reply is not a chat completion: model=%s", model)
        raise ProxyError("proxy_rejected") from exc
    if not isinstance(message, str) or not message.strip():
        log.warning("upstream reply is empty: finish_reason=%s model=%s usage=%s", finish, model, token_usage(data.get("usage")))
        raise ProxyError("answer_too_long" if finish == "length" else "proxy_rejected")
    return message, model, token_usage(data.get("usage"))


def token_usage(raw) -> dict | None:
    """CLIProxy's OpenAI-format usage as input, output, reasoning and cached token counts.

    None when CLIProxy sent no usage. reasoning_tokens is part of output_tokens and
    cached_tokens is part of input_tokens, as the provider reports them.
    """
    if not isinstance(raw, dict):
        return None
    prompt_details = raw.get("prompt_tokens_details") if isinstance(raw.get("prompt_tokens_details"), dict) else {}
    completion_details = raw.get("completion_tokens_details") if isinstance(raw.get("completion_tokens_details"), dict) else {}
    usage = {
        "input_tokens": _count(raw.get("prompt_tokens")),
        "output_tokens": _count(raw.get("completion_tokens")),
        "reasoning_tokens": _count(completion_details.get("reasoning_tokens")),
        "cached_tokens": _count(prompt_details.get("cached_tokens")),
    }
    if usage["input_tokens"] is None and usage["output_tokens"] is None:
        return None
    return usage


def _count(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value
