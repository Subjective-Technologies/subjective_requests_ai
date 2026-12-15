import json

import httpx
import pytest
from fastapi.testclient import TestClient

from subjective_requests_ai import app as app_module
from subjective_requests_ai.auth import Caller
from subjective_requests_ai.features import FEATURES, Feature, FeatureError, get_feature, render_input
from subjective_requests_ai.proxy import ProxyError, complete


@pytest.fixture
def feature():
    FEATURES["rewrite_note"] = Feature(model="claude-sonnet-5", system="Rewrite the note.", max_tokens=64)
    yield
    FEATURES.pop("rewrite_note", None)


def test_unknown_feature_is_rejected():
    with pytest.raises(FeatureError, match="unknown_feature"):
        get_feature("missing_feature")


def test_input_cannot_choose_the_model():
    with pytest.raises(FeatureError, match="bad_input"):
        render_input({"model": "claude-opus-5-5", "text": "hello"})


def test_feature_call_uses_the_server_key(monkeypatch, feature):
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    monkeypatch.setenv("CLIPROXY_URL", "http://127.0.0.1:8317/v1")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "model": "claude-sonnet-5",
            "choices": [{"message": {"content": "rewritten"}}],
        })

    output, model = complete(
        FEATURES["rewrite_note"],
        render_input({"text": "hello"}),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert output == "rewritten" and model == "claude-sonnet-5"
    assert seen["auth"] == "Bearer server-side-key"
    assert seen["body"]["model"] == "claude-sonnet-5"
    assert seen["body"]["messages"][1]["content"] == '{"text":"hello"}'


def test_http_feature_requires_the_caller(monkeypatch, feature):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.setattr(app_module, "complete", lambda feature, text: ("done", feature.model))
    client = TestClient(app_module.app)
    response = client.post("/v1/features/rewrite_note", json={"input": {"text": "hello"}})
    assert response.status_code == 200
    assert response.json() == {"feature": "rewrite_note", "model": "claude-sonnet-5", "output": "done"}


def test_company_rejection(monkeypatch):
    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_COMPANY", raising=False)
    client = TestClient(app_module.app)
    response = client.post(
        "/v1/features/rewrite_note",
        json={"input": {"text": "hello"}},
        headers={"X-User-Id": "user-1", "X-Company-Name": "Other", "X-Firebase-Token": "a.b.c"},
    )
    assert response.status_code == 403
    assert response.json()["error"] == "company_rejected"


def test_proxy_failure_does_not_return_upstream_body(monkeypatch, feature):
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="secret upstream detail")

    with pytest.raises(ProxyError, match="proxy_rejected"):
        complete(FEATURES["rewrite_note"], "{}", client=httpx.Client(transport=httpx.MockTransport(handler)))
