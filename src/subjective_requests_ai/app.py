"""HTTP API. Applications send a message, or call a feature by name."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from .auth import AuthError, authenticate
from .features import MAX_INPUT_BYTES, FeatureError, get_feature, render_input
from .management_proxy import MANAGEMENT_ROUTES, forward_management
from .proxy import ProxyError, complete, complete_message

app = FastAPI(title="subjective_requests_ai", docs_url=None, redoc_url=None, openapi_url=None)

for _path, _methods in MANAGEMENT_ROUTES:
    app.add_api_route(_path, forward_management, methods=_methods)


class MessageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str


class FeatureBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: dict


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/message")
def send_message(body: MessageBody, request: Request):
    try:
        authenticate(request.headers)
        text = body.message.strip()
        if not text:
            raise FeatureError("bad_input")
        if len(text.encode("utf-8")) > MAX_INPUT_BYTES:
            raise FeatureError("input_too_large")
        output, model = complete_message(text)
    except AuthError as exc:
        return JSONResponse(status_code=exc.status, content={"error": exc.code})
    except FeatureError as exc:
        return JSONResponse(status_code=400, content={"error": exc.code})
    except ProxyError as exc:
        status = 503 if exc.code in {"proxy_unconfigured", "proxy_unreachable"} else 502
        return JSONResponse(status_code=status, content={"error": exc.code})
    return {"model": model, "output": output}


@app.post("/v1/features/{feature_id}")
def run_feature(feature_id: str, body: FeatureBody, request: Request):
    try:
        authenticate(request.headers)
        feature = get_feature(feature_id)
        user_text = render_input(body.input)
        if len(user_text.encode("utf-8")) > MAX_INPUT_BYTES:
            raise FeatureError("input_too_large")
        output, model = complete(feature, user_text)
    except AuthError as exc:
        return JSONResponse(status_code=exc.status, content={"error": exc.code})
    except FeatureError as exc:
        status = 404 if exc.code == "unknown_feature" else 400
        return JSONResponse(status_code=status, content={"error": exc.code})
    except ProxyError as exc:
        status = 503 if exc.code in {"proxy_unconfigured", "proxy_unreachable"} else 502
        return JSONResponse(status_code=status, content={"error": exc.code})
    return {"feature": feature_id, "model": model, "output": output}
