"""HTTP API. Applications send a message, or call a feature by name."""
from __future__ import annotations

import base64
import binascii
import json
import os
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .auth import AuthError, authenticate
from . import clue_v2_1
from .features import validate_clue, MAX_INPUT_BYTES, FeatureError, get_feature, render_input
from .gate import GateBusy, gate, request_key
from .management_proxy import MANAGEMENT_ROUTES, forward_management
from .proxy import ModelRejected, ProxyError, complete, complete_with_fallback, resolve_message_model

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_IMAGES_BYTES = 8 * 1024 * 1024
MAX_MESSAGE_BODY_BYTES = 14 * 1024 * 1024
_DATA_URL = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL | re.IGNORECASE)

app = FastAPI(title="subjective_requests_ai", docs_url=None, redoc_url=None, openapi_url=None)

for _path, _methods in MANAGEMENT_ROUTES:
    app.add_api_route(_path, forward_management, methods=_methods)


class ImageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    media_type: str
    data: str


class MessageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = ""
    images: list[ImageBody] = Field(default_factory=list)
    model: str | None = None
    provider: str | None = None


class FeatureBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: dict


@app.middleware("http")
async def limit_message_body(request: Request, call_next):
    if request.url.path == "/message":
        raw = request.headers.get("content-length")
        if raw is not None:
            try:
                size = int(raw)
            except ValueError:
                return JSONResponse(status_code=400, content={"error": "bad_input"})
            if size > MAX_MESSAGE_BODY_BYTES:
                return JSONResponse(status_code=400, content={"error": "image_too_large"})
    return await call_next(request)


@app.get("/healthz")
def healthz():
    # "object": CLIProxy settings live in the bucket and survive restarts.
    # "local": they are rebuilt from the environment at every start.
    store = "object" if os.environ.get("OBJECTSTORE_ENDPOINT", "").strip() else "local"
    return {"ok": True, "cliproxy_settings": store}


def image_data_urls(images: list[ImageBody]) -> list[str]:
    """Turn caller images into data URLs. Rejects remote URLs and unknown types."""
    if len(images) > MAX_IMAGES:
        raise FeatureError("bad_image")
    total = 0
    urls: list[str] = []
    for image in images:
        url, size = _one_image(image.media_type, image.data)
        total += size
        if size > MAX_IMAGE_BYTES or total > MAX_IMAGES_BYTES:
            raise FeatureError("image_too_large")
        urls.append(url)
    return urls


def _one_image(media_type: str, data: str) -> tuple[str, int]:
    media_type = (media_type or "").strip().lower()
    raw = (data or "").strip()
    matched = _DATA_URL.match(raw)
    if matched:
        declared = matched.group(1).strip().lower()
        if media_type and media_type != declared and not (media_type == "image/jpg" and declared == "image/jpeg"):
            raise FeatureError("bad_image")
        media_type = declared
        raw = matched.group(2)
    if media_type == "image/jpg":
        media_type = "image/jpeg"
    if media_type not in ALLOWED_IMAGE_TYPES:
        raise FeatureError("bad_image")
    raw = "".join(raw.split())
    if not raw or raw.lower().startswith(("http://", "https://")):
        raise FeatureError("bad_image")
    raw += "=" * ((-len(raw)) % 4)
    try:
        decoded = base64.b64decode(raw, validate=True)
    except binascii.Error:
        raise FeatureError("bad_image") from None
    if not decoded or not _image_magic(media_type, decoded):
        raise FeatureError("bad_image")
    return f"data:{media_type};base64,{raw}", len(decoded)


def _image_magic(media_type: str, decoded: bytes) -> bool:
    if media_type == "image/png":
        return decoded.startswith(b"\x89PNG\r\n\x1a\n")
    if media_type == "image/jpeg":
        return decoded.startswith(b"\xff\xd8\xff")
    if media_type == "image/gif":
        return decoded.startswith((b"GIF87a", b"GIF89a"))
    if media_type == "image/webp":
        return len(decoded) >= 12 and decoded[:4] == b"RIFF" and decoded[8:12] == b"WEBP"
    return False


# A /message call with images goes to the image model, Claude Haiku (it solved the
# Solve Problem screenshots as well as Sonnet), unless the caller chose a Claude model.
# SUBJECTIVE_REQUESTS_AI_IMAGE_MODEL ("<provider>/<model>") overrides it.
DEFAULT_IMAGE_MODEL = "claude/claude-haiku-5-5"


def image_model() -> tuple[str, str]:
    """(provider, model) for image calls. SUBJECTIVE_REQUESTS_AI_IMAGE_MODEL is "<provider>/<model>"."""
    name = os.environ.get("SUBJECTIVE_REQUESTS_AI_IMAGE_MODEL", "").strip() or DEFAULT_IMAGE_MODEL
    provider, _, model = name.partition("/")
    if not provider or not model:
        provider, _, model = DEFAULT_IMAGE_MODEL.partition("/")
    return provider, model


def image_route(provider: str | None, model: str | None) -> tuple[str | None, str | None]:
    """The (provider, model) that answers a call with images."""
    if (provider or "").strip().lower() == "claude":
        return provider, model
    if not (provider or "").strip() and (model or "").strip().lower().startswith("claude"):
        return provider, model
    return image_model()


@app.post("/message")
def send_message(body: MessageBody, request: Request):
    try:
        authenticate(request.headers)
        text = body.message.strip()
        images = image_data_urls(body.images)
        if not text and not images:
            raise FeatureError("bad_input")
        if text and len(text.encode("utf-8")) > MAX_INPUT_BYTES:
            raise FeatureError("input_too_large")
        provider = (body.provider or "").strip() or None
        requested = body.model
        if images:
            provider, requested = image_route(provider, requested)
        chosen = resolve_message_model(requested, provider)
        called = []

        def call_claude():
            called.append(True)
            return complete_with_fallback(text, images, model=chosen)

        output, model, *extra = gate.execute(
            request_key(json.dumps({"message": text, "images": images, "model": chosen}, separators=(",", ":"))),
            call_claude,
        )
    except AuthError as exc:
        return JSONResponse(status_code=exc.status, content={"error": exc.code})
    except FeatureError as exc:
        return JSONResponse(status_code=400, content={"error": exc.code})
    except ModelRejected as exc:
        return JSONResponse(status_code=400, content={"error": exc.code})
    except (ProxyError, GateBusy) as exc:
        return _upstream_error(exc)
    # A reply from the cache, or from an identical call already in flight, cost no tokens.
    cached = not called
    usage = None if cached or not extra else extra[0]
    reply: dict = {"model": model, "output": output, "cached": cached, "usage": usage}
    # The provider that answered: the meter prices the call by it.
    if len(extra) > 1 and extra[1]:
        provider = extra[1]
    if provider:
        reply = {"provider": provider, **reply}
    return reply


@app.post("/v1/features/{feature_id}")
def run_feature(feature_id: str, body: FeatureBody, request: Request):
    try:
        caller = authenticate(request.headers)
        feature = get_feature(feature_id)
        clue = feature_id == clue_v2_1.FEATURE_ID
        if clue:
            validate_clue(body.input)
        user_text = render_input(body.input)
        identity = {"feature": feature_id, "input": user_text}
        if clue:
            identity.update(account=[caller.company, caller.user_id], model=feature.model,
                            prompt=request_key(feature.system))
        called = []

        def call_model():
            called.append(True)
            return complete(feature, user_text)

        output, model, *extra = gate.execute(
            request_key(json.dumps(identity, separators=(",", ":"))),
            call_model,
            cacheable=clue_v2_1.cacheable if clue else None,
        )
    except AuthError as exc:
        return JSONResponse(status_code=exc.status, content={"error": exc.code})
    except FeatureError as exc:
        status = 404 if exc.code == "unknown_feature" else 400
        return JSONResponse(status_code=status, content={"error": exc.code})
    except (ProxyError, GateBusy) as exc:
        return _upstream_error(exc)
    # Same accounting as /message: a cached reply cost no tokens; usage is what CLIProxy reported.
    cached = not called
    usage = None if cached or not extra else extra[0]
    return {"feature": feature_id, "model": model, "output": output, "cached": cached, "usage": usage}


def _upstream_error(exc: BaseException) -> JSONResponse:
    if isinstance(exc, GateBusy) or (isinstance(exc, ProxyError) and exc.code in {"rate_limited", "busy"}):
        return JSONResponse(status_code=503, content={"error": "busy"}, headers={"Retry-After": "5"})
    if isinstance(exc, ProxyError) and exc.code in {"proxy_unconfigured", "proxy_unreachable"}:
        return JSONResponse(status_code=503, content={"error": exc.code})
    code = exc.code if isinstance(exc, ProxyError) else "proxy_rejected"
    return JSONResponse(status_code=502, content={"error": code})
