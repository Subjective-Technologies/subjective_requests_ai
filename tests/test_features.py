import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from subjective_requests_ai import app as app_module
from subjective_requests_ai.auth import Caller
from subjective_requests_ai.features import FEATURES, Feature, FeatureError, get_feature, render_input
from subjective_requests_ai.client import RequestsAI, RequestsAIError
from subjective_requests_ai.proxy import ProxyError, complete, complete_message
from subjective_requests_ai.gate import Gate
from subjective_requests_ai import client as client_module
from subjective_requests_ai import proxy as proxy_module
from subjective_requests_ai.management_proxy import forward_bytes
from subjective_requests_ai.runtime_config import render_cliproxy_config, write_auth_files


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

    output, model, _usage = complete(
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
    assert response.json() == {"feature": "rewrite_note", "model": "claude-sonnet-5", "output": "done",
                               "cached": False, "usage": None}


def test_http_feature_reports_token_usage_and_cache_hits(monkeypatch, feature):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    usage = {"input_tokens": 1200, "output_tokens": 300, "reasoning_tokens": 0, "cached_tokens": 0}
    monkeypatch.setattr(app_module, "complete", lambda feature, text: ("done", feature.model, usage))
    client = TestClient(app_module.app)
    first = client.post("/v1/features/rewrite_note", json={"input": {"text": "same"}}).json()
    again = client.post("/v1/features/rewrite_note", json={"input": {"text": "same"}}).json()
    assert first["cached"] is False and first["usage"] == usage
    assert again["cached"] is True and again["usage"] is None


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


def test_client_request_sends_the_feature_and_returns_the_text():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["user"] = request.headers["x-user-id"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"feature": "rewrite_note", "model": "claude-sonnet-5", "output": "rewritten"})

    client = RequestsAI(
        "https://requests-ai.subjectivetechnologies.com",
        user_id="user-1",
        company="Subjective Technologies",
        firebase_token="firebase-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.request("rewrite_note", text="hello") == "rewritten"
    assert seen["url"].endswith("/v1/features/rewrite_note")
    assert seen["user"] == "user-1"
    assert seen["body"] == {"input": {"text": "hello"}}


def test_client_surfaces_the_error_code():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "unknown_feature"})

    client = RequestsAI(
        "https://requests-ai.subjectivetechnologies.com",
        user_id="user-1",
        company="Subjective Technologies",
        firebase_token="firebase-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(RequestsAIError) as caught:
        client.request("missing_feature", text="hello")
    assert caught.value.status == 404 and caught.value.code == "unknown_feature"


def test_proxy_failure_does_not_return_upstream_body(monkeypatch, feature):
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="secret upstream detail")

    with pytest.raises(ProxyError, match="proxy_rejected"):
        complete(FEATURES["rewrite_note"], "{}", client=httpx.Client(transport=httpx.MockTransport(handler)))


@pytest.mark.parametrize("finish,code", [("length", "answer_too_long"), ("stop", "proxy_rejected")])
def test_an_empty_answer_says_whether_it_ran_out_of_tokens(monkeypatch, caplog, finish, code):
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    reply = {
        "choices": [{"finish_reason": finish, "message": {"content": ""}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4096},
    }
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply)))
    with pytest.raises(ProxyError) as caught:
        proxy_module.complete_message("private question", ["data:image/png;base64,AA=="], model="m", client=client)
    assert caught.value.code == code
    assert f"finish_reason={finish}" in caplog.text
    assert "private question" not in caplog.text


def test_management_panel_is_enabled_in_the_generated_config():
    text = render_cliproxy_config(api_key="server-key", auth_dir="/var/lib/subjective_requests_ai/auths")
    assert "disable-control-panel: false" in text
    assert 'host: "127.0.0.1"' in text


def test_management_proxy_keeps_the_call_local(monkeypatch):
    monkeypatch.setenv("CLIPROXY_URL", "http://127.0.0.1:8317/v1")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["forwarded"] = request.headers.get("x-forwarded-for")
        seen["proto"] = request.headers.get("x-forwarded-proto")
        seen["cookie"] = request.headers.get("cookie")
        seen["match"] = request.headers.get("if-match")
        return httpx.Response(200, text="panel", headers={"set-cookie": "cpa_session=abc; HttpOnly", "etag": '"abc123"'})

    response = forward_bytes(
        "GET",
        "/management.html",
        "",
        [("x-forwarded-for", "203.0.113.8"), ("cookie", "kept=yes"), ("if-match", '"abc123"')],
        b"",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert response.status_code == 200
    assert response.body == b"panel"
    assert seen["url"] == "http://127.0.0.1:8317/management.html"
    assert seen["forwarded"] is None
    assert seen["proto"] == "https"
    assert seen["cookie"] == "kept=yes"
    assert "cpa_session=abc" in response.headers["set-cookie"]
    assert seen["match"] == '"abc123"'
    assert response.headers["etag"] == '"abc123"'


def test_auth_files_come_from_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPROXY_AUTH_DIR", str(tmp_path))
    monkeypatch.setenv("CLIPROXY_AUTH_NAME_0", "claude.json")
    monkeypatch.setenv("CLIPROXY_AUTH_BODY_0", "{\"type\":\"claude\"}")
    monkeypatch.setenv("CLIPROXY_AUTH_NAME_1", "../evil.json")
    monkeypatch.setenv("CLIPROXY_AUTH_BODY_1", "{}")
    write_auth_files()
    written = list(tmp_path.iterdir())
    assert written == [tmp_path / "claude.json"]
    assert written[0].read_text() == "{\"type\":\"claude\"}"


def test_message_uses_the_server_model(monkeypatch):
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    monkeypatch.setenv("SUBJECTIVE_REQUESTS_AI_MODEL", "claude-sonnet-5")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "model": "claude-sonnet-5",
            "choices": [{"message": {"content": "Yes, I'm here."}}],
        })

    output, model, _usage = complete_message(
        "Hello, are you there?",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert output == "Yes, I'm here." and model == "claude-sonnet-5"
    assert seen["body"]["model"] == "claude-sonnet-5"
    assert seen["body"]["messages"] == [{"role": "user", "content": "Hello, are you there?"}]


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


def test_http_message(monkeypatch):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.setattr(proxy_module, "complete_message", lambda text, images=None, model=None, timeout=None: ("Yes, I'm here.", "claude-sonnet-5"))
    client = TestClient(app_module.app)
    response = client.post("/message", json={"message": "Hello, are you there?"})
    assert response.status_code == 200
    assert response.json() == {"model": "claude-sonnet-5", "output": "Yes, I'm here.", "cached": False, "usage": None}


def test_message_sends_images(monkeypatch):
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "model": "claude-sonnet-5",
            "choices": [{"message": {"content": "a red pixel"}}],
        })

    output, model, _usage = complete_message(
        "What is in these pictures?",
        [f"data:image/png;base64,{PNG}", f"data:image/png;base64,{PNG}"],
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert output == "a red pixel" and model == "claude-sonnet-5"
    content = seen["body"]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "What is in these pictures?"}
    assert content[1]["type"] == "image_url" and content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[2]["type"] == "image_url"


def test_http_message_accepts_images(monkeypatch):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.setattr(app_module, "resolve_message_model", lambda model, provider: f"{provider}/{model}")
    seen = {}

    def fake(text, images=None, model=None, timeout=None):
        seen["text"] = text
        seen["images"] = images
        return "a red pixel", "claude-sonnet-5"

    monkeypatch.setattr(proxy_module, "complete_message", fake)
    client = TestClient(app_module.app)
    response = client.post("/message", json={
        "message": "What is this?",
        "images": [{"media_type": "image/png", "data": PNG}, {"media_type": "image/png", "data": PNG}],
    })
    assert response.status_code == 200
    assert seen["text"] == "What is this?"
    assert len(seen["images"]) == 2
    assert seen["images"][0].startswith("data:image/png;base64,")


def test_http_message_rejects_a_remote_image(monkeypatch):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    client = TestClient(app_module.app)
    response = client.post("/message", json={
        "message": "What is this?",
        "images": [{"media_type": "image/png", "data": "https://example.com/pixel.png"}],
    })
    assert response.status_code == 400
    assert response.json()["error"] == "bad_image"


def test_http_message_rejects_too_many_images(monkeypatch):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    client = TestClient(app_module.app)
    response = client.post("/message", json={
        "images": [{"media_type": "image/png", "data": PNG}] * 5,
    })
    assert response.status_code == 400
    assert response.json()["error"] == "bad_image"


@pytest.fixture
def no_model_cache(monkeypatch):
    monkeypatch.setattr(proxy_module, "_models_cache", None)


def test_message_uses_a_caller_chosen_model_from_the_allow_list(monkeypatch, no_model_cache):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.setenv("SUBJECTIVE_REQUESTS_AI_MODELS", "claude-opus-5-5, claude-haiku-5-5")
    seen = {}

    def fake(text, images=None, model=None, timeout=None):
        seen["model"] = model
        return "hi", model

    monkeypatch.setattr(proxy_module, "complete_message", fake)
    client = TestClient(app_module.app)
    response = client.post("/message", json={"message": "hello from opus", "model": "claude-opus-5-5"})
    assert response.status_code == 200
    assert response.json() == {"model": "claude-opus-5-5", "output": "hi", "cached": False, "usage": None}
    assert seen["model"] == "claude-opus-5-5"


def test_message_without_a_model_uses_the_server_default(monkeypatch, no_model_cache):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_MODEL", raising=False)
    seen = {}

    def fake(text, images=None, model=None, timeout=None):
        seen["model"] = model
        return "hi", model

    monkeypatch.setattr(proxy_module, "complete_message", fake)
    client = TestClient(app_module.app)
    response = client.post("/message", json={"message": "hello from the default"})
    assert response.status_code == 200
    assert seen["model"] == "claude/claude-haiku-5-5"


def test_message_rejects_a_model_outside_the_allow_list(monkeypatch, no_model_cache):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.setenv("SUBJECTIVE_REQUESTS_AI_MODELS", "claude-haiku-5-5")
    monkeypatch.setattr(proxy_module, "complete_message", lambda *a, **k: pytest.fail("must not call Claude"))
    client = TestClient(app_module.app)
    response = client.post("/message", json={"message": "hello", "model": "claude-opus-5-5"})
    assert response.status_code == 400
    assert response.json() == {"error": "unknown_model"}


def test_allowed_models_come_from_cliproxy_when_no_list_is_set(monkeypatch, no_model_cache):
    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_MODELS", raising=False)
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer server-side-key"
        return httpx.Response(200, json={"data": [{"id": "claude-opus-5-5"}, {"id": "claude-haiku-5-5"}]})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    assert proxy_module.resolve_message_model("claude-opus-5-5", client=http) == "claude-opus-5-5"
    assert proxy_module.resolve_message_model("claude-haiku-5-5", client=http) == "claude-haiku-5-5"
    assert calls["n"] == 1
    with pytest.raises(proxy_module.ModelRejected):
        proxy_module.resolve_message_model("gpt-unknown", client=http)


def test_message_cache_keeps_models_apart(monkeypatch, no_model_cache):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.setenv("SUBJECTIVE_REQUESTS_AI_MODELS", "claude-opus-5-5,claude-haiku-5-5")
    monkeypatch.setattr(proxy_module, "complete_message", lambda text, images=None, model=None, timeout=None: (f"from {model}", model))
    client = TestClient(app_module.app)
    first = client.post("/message", json={"message": "same words, two models", "model": "claude-opus-5-5"})
    second = client.post("/message", json={"message": "same words, two models", "model": "claude-haiku-5-5"})
    assert first.json()["output"] == "from claude-opus-5-5"
    assert second.json()["output"] == "from claude-haiku-5-5"


def test_message_sends_the_chosen_model_to_cliproxy(monkeypatch):
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"model": "claude-opus-5-5", "choices": [{"message": {"content": "ok"}}]})

    output, model, _usage = complete_message("hello", model="claude-opus-5-5", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert seen["body"]["model"] == "claude-opus-5-5" and model == "claude-opus-5-5"


def test_client_message_sends_the_model():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {"message": "Which model?", "model": "claude-opus-5-5"}
        return httpx.Response(200, json={"model": "claude-opus-5-5", "output": "opus"})

    client = RequestsAI(
        "https://requests-ai.subjectivetechnologies.com",
        user_id="user-1",
        company="Subjective Technologies",
        firebase_token="firebase-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.message("Which model?", model="claude-opus-5-5") == "opus"


def test_client_message_returns_the_text():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {
            "message": "What is this?",
            "images": [{"media_type": "image/png", "data": "aaaa"}],
        }
        return httpx.Response(200, json={"model": "claude-sonnet-5", "output": "a red pixel"})

    client = RequestsAI(
        "https://requests-ai.subjectivetechnologies.com",
        user_id="user-1",
        company="Subjective Technologies",
        firebase_token="firebase-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.message("What is this?", images=[{"media_type": "image/png", "data": "aaaa"}]) == "a red pixel"


def test_gate_runs_one_call_for_the_same_prompt():
    g = Gate()
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        time.sleep(0.05)
        return ("pong", "claude-sonnet-5")

    results = []

    def worker():
        results.append(g.execute("same", fn))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls["n"] == 1
    assert results == [("pong", "claude-sonnet-5")] * 4


def test_gate_runs_different_prompts_one_at_a_time():
    g = Gate()
    order = []

    def first():
        order.append("first-start")
        time.sleep(0.05)
        order.append("first-end")
        return ("one", "m")

    def second():
        order.append("second-start")
        time.sleep(0.02)
        order.append("second-end")
        return ("two", "m")

    threads = [
        threading.Thread(target=lambda: g.execute("a", first)),
        threading.Thread(target=lambda: g.execute("b", second)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    first_span = (order.index("first-start"), order.index("first-end"))
    second_span = (order.index("second-start"), order.index("second-end"))
    assert first_span[1] < second_span[0] or second_span[1] < first_span[0]


def test_rate_limit_is_retried_once(monkeypatch):
    monkeypatch.setattr("subjective_requests_ai.proxy.RATE_LIMIT_PAUSE_SECONDS", 0)
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    seen = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["n"] += 1
        if seen["n"] == 1:
            return httpx.Response(429, json={"error": "rate"})
        return httpx.Response(200, json={"model": "claude-sonnet-5", "choices": [{"message": {"content": "ok"}}]})

    output, _model, _usage = complete_message("hello", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert output == "ok"
    assert seen["n"] == 2


def test_http_message_hides_a_claude_rate_limit(monkeypatch):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))

    def fail(text, images=None, model=None, timeout=None):
        raise ProxyError("rate_limited")

    monkeypatch.setattr(proxy_module, "complete_message", fail)
    client = TestClient(app_module.app)
    response = client.post("/message", json={"message": "a rate limited prompt"})
    assert response.status_code == 503
    assert response.json()["error"] == "busy"
    assert response.headers["retry-after"] == "5"


def test_claude_api_key_is_written_and_oauth_is_skipped(tmp_path, monkeypatch):
    text = render_cliproxy_config(api_key="server-key", auth_dir=str(tmp_path), claude_api_key="sk-test-claude")
    assert "name: claude-api" in text
    assert 'api-key: "sk-test-claude"' in text
    # Haiku 5.5 is listed explicitly (CLIProxy's catalog may predate it), and prompts are never rewritten.
    assert '- name: "claude-haiku-5-5"' in text and '- name: "claude-sonnet-5"' in text
    assert 'mode: "never"' in text
    monkeypatch.setenv("CLIPROXY_AUTH_DIR", str(tmp_path))
    monkeypatch.setenv("CLIPROXY_CLAUDE_API_KEY", "sk-test-claude")
    monkeypatch.setenv("CLIPROXY_AUTH_NAME_0", "claude.json")
    monkeypatch.setenv("CLIPROXY_AUTH_BODY_0", "{\"type\":\"claude\"}")
    monkeypatch.setenv("CLIPROXY_AUTH_NAME_1", "other.json")
    monkeypatch.setenv("CLIPROXY_AUTH_BODY_1", "{\"type\":\"gemini\"}")
    write_auth_files()
    assert list(tmp_path.iterdir()) == [tmp_path / "other.json"]


def test_client_sends_one_identical_message(monkeypatch):
    client_module._client_cache.clear()
    seen = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["n"] += 1
        time.sleep(0.05)
        return httpx.Response(200, json={"model": "claude-sonnet-5", "output": "once"})

    client = RequestsAI(
        "https://requests-ai.subjectivetechnologies.com",
        user_id="user-1",
        company="Subjective Technologies",
        firebase_token="firebase-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    results = []
    threads = [threading.Thread(target=lambda: results.append(client.message("say once"))) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen["n"] == 1
    assert results == ["once", "once", "once"]


def _cliproxy_models(*ids):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": name} for name in ids]})
    return httpx.Client(transport=httpx.MockTransport(handler))


OFFERED = ("claude-sonnet-5", "claude/claude-sonnet-5", "claude/claude-opus-5-5",
           "deepseek-flash", "deepseek/deepseek-flash", "deepseek/deepseek-v4-pro")


def test_provider_prefixes_the_model(monkeypatch, no_model_cache):
    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_MODELS", raising=False)
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    http = _cliproxy_models(*OFFERED)
    assert proxy_module.resolve_message_model("deepseek-v4-pro", "deepseek", client=http) == "deepseek/deepseek-v4-pro"
    assert proxy_module.resolve_message_model("deepseek/deepseek-v4-pro", "deepseek", client=http) == "deepseek/deepseek-v4-pro"
    assert proxy_module.resolve_message_model("claude-opus-5-5", "claude", client=http) == "claude/claude-opus-5-5"


def test_provider_without_a_model_uses_the_provider_default(monkeypatch, no_model_cache):
    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_MODELS", raising=False)
    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_PROVIDER_MODELS", raising=False)
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    http = _cliproxy_models(*OFFERED)
    assert proxy_module.resolve_message_model(None, "deepseek", client=http) == "deepseek/deepseek-flash"
    assert proxy_module.resolve_message_model("", "claude", client=http) == "claude/claude-sonnet-5"
    monkeypatch.setenv("SUBJECTIVE_REQUESTS_AI_PROVIDER_MODELS", "deepseek=deepseek-v4-pro")
    assert proxy_module.resolve_message_model(None, "deepseek", client=http) == "deepseek/deepseek-v4-pro"


def test_unknown_provider_and_model_are_rejected(monkeypatch, no_model_cache):
    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_MODELS", raising=False)
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    http = _cliproxy_models(*OFFERED)
    for provider, model, code in [
        ("openai", "gpt-5", "unknown_provider"),
        ("Deep Seek", None, "unknown_provider"),
        ("deepseek", "claude-opus-5-5", "unknown_model"),
        ("grok", None, "unknown_provider"),
    ]:
        with pytest.raises(proxy_module.ModelRejected) as caught:
            proxy_module.resolve_message_model(model, provider, client=http)
        assert caught.value.code == code


def test_provider_with_no_default_needs_a_model(monkeypatch, no_model_cache):
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    http = _cliproxy_models("kimi/kimi-k2")
    with pytest.raises(proxy_module.ModelRejected) as caught:
        proxy_module.resolve_message_model(None, "kimi", client=http)
    assert caught.value.code == "model_required"


def test_allow_list_applies_to_provider_models(monkeypatch, no_model_cache):
    monkeypatch.setenv("SUBJECTIVE_REQUESTS_AI_MODELS", "claude-haiku-5-5")
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")
    http = _cliproxy_models(*OFFERED)
    assert proxy_module.resolve_message_model(None, "deepseek", client=http) == "deepseek/deepseek-flash"
    with pytest.raises(proxy_module.ModelRejected):
        proxy_module.resolve_message_model("deepseek-v4-pro", "deepseek", client=http)


def test_http_message_with_a_provider(monkeypatch, no_model_cache):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.setattr(app_module, "resolve_message_model", lambda model, provider: f"{provider}/{model or 'deepseek-flash'}")
    seen = {}

    def fake(text, images=None, model=None, timeout=None):
        seen["model"] = model
        return "hello", "deepseek-flash"

    monkeypatch.setattr(proxy_module, "complete_message", fake)
    client = TestClient(app_module.app)
    response = client.post("/message", json={"message": "hello via deepseek", "provider": "deepseek"})
    assert response.status_code == 200
    assert response.json() == {"provider": "deepseek", "model": "deepseek-flash", "output": "hello", "cached": False, "usage": None}
    assert seen["model"] == "deepseek/deepseek-flash"


def test_http_message_reports_an_unknown_provider(monkeypatch):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))

    def reject(model, provider):
        raise proxy_module.ModelRejected("unknown_provider")

    monkeypatch.setattr(app_module, "resolve_message_model", reject)
    client = TestClient(app_module.app)
    response = client.post("/message", json={"message": "hello", "provider": "openai"})
    assert response.status_code == 400
    assert response.json() == {"error": "unknown_provider"}


def test_config_gives_each_provider_its_prefix(tmp_path):
    text = render_cliproxy_config(api_key="server-key", auth_dir=str(tmp_path),
                                  claude_api_key="sk-test-claude", deepseek_api_key="sk-test-deepseek")
    assert text.count("api-keys:\n") == 2
    assert 'prefix: "claude"' in text and 'prefix: "deepseek"' in text
    assert 'base-url: "https://api.deepseek.com/v1"' in text
    assert 'api-key: "sk-test-deepseek"' in text
    assert '- name: "deepseek-flash"' in text and '- name: "deepseek-v4-pro"' in text
    only_claude = render_cliproxy_config(api_key="server-key", auth_dir=str(tmp_path), claude_api_key="sk-test-claude")
    assert "openai-compatibility" not in only_claude
    neither = render_cliproxy_config(api_key="server-key", auth_dir=str(tmp_path))
    assert neither.count("api-keys:") == 1


def test_client_message_sends_the_provider():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {"message": "Which provider?", "provider": "deepseek"}
        return httpx.Response(200, json={"provider": "deepseek", "model": "deepseek-flash", "output": "deepseek"})

    client = RequestsAI(
        "https://requests-ai.subjectivetechnologies.com",
        user_id="user-1",
        company="Subjective Technologies",
        firebase_token="firebase-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.message("Which provider?", provider="deepseek") == "deepseek"


USAGE = {"prompt_tokens": 36, "completion_tokens": 10, "total_tokens": 46,
         "prompt_tokens_details": {"cached_tokens": 4}, "completion_tokens_details": {"reasoning_tokens": 8}}


def test_message_returns_cliproxy_token_usage(monkeypatch):
    monkeypatch.setenv("CLIPROXY_API_KEY", "server-side-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "deepseek-flash", "usage": USAGE,
                                         "choices": [{"message": {"content": "4"}}]})

    output, model, usage = complete_message("2+2?", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert (output, model) == ("4", "deepseek-flash")
    assert usage == {"input_tokens": 36, "output_tokens": 10, "reasoning_tokens": 8, "cached_tokens": 4}


def test_missing_or_odd_usage_is_none():
    assert proxy_module.token_usage(None) is None
    assert proxy_module.token_usage({"total_tokens": 5}) is None
    assert proxy_module.token_usage({"prompt_tokens": "12", "completion_tokens": 3}) == {
        "input_tokens": None, "output_tokens": 3, "reasoning_tokens": None, "cached_tokens": None}


def test_http_message_reports_usage_and_a_repeat_costs_nothing(monkeypatch):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    usage = {"input_tokens": 36, "output_tokens": 10, "reasoning_tokens": 8, "cached_tokens": 0}
    calls = {"n": 0}

    def fake(text, images=None, model=None, timeout=None):
        calls["n"] += 1
        return "4", "claude-sonnet-5", usage

    monkeypatch.setattr(proxy_module, "complete_message", fake)
    client = TestClient(app_module.app)
    first = client.post("/message", json={"message": "token usage repeat check"})
    second = client.post("/message", json={"message": "token usage repeat check"})
    assert first.json() == {"model": "claude-sonnet-5", "output": "4", "cached": False, "usage": usage}
    assert second.json() == {"model": "claude-sonnet-5", "output": "4", "cached": True, "usage": None}
    assert calls["n"] == 1


def test_healthz_says_where_cliproxy_settings_live(monkeypatch):
    monkeypatch.delenv("OBJECTSTORE_ENDPOINT", raising=False)
    assert TestClient(app_module.app).get("/healthz").json() == {"ok": True, "cliproxy_settings": "local"}
    monkeypatch.setenv("OBJECTSTORE_ENDPOINT", "https://example.r2.cloudflarestorage.com")
    assert TestClient(app_module.app).get("/healthz").json() == {"ok": True, "cliproxy_settings": "object"}



def test_images_go_to_haiku_unless_claude_was_chosen(monkeypatch):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_IMAGE_MODEL", raising=False)
    chosen = []
    monkeypatch.setattr(app_module, "resolve_message_model",
                        lambda model, provider: chosen.append((model, provider)) or f"{provider}/{model}")
    monkeypatch.setattr(proxy_module, "complete_message", lambda text, images=None, model=None, timeout=None: ("42", model))
    client = TestClient(app_module.app)
    image = [{"media_type": "image/png", "data": PNG}]
    for i, choice in enumerate([{}, {"provider": "deepseek"}, {"provider": "deepseek", "model": "deepseek-v4-pro"},
                                {"model": "deepseek-flash"}]):
        response = client.post("/message", json={"message": f"Solve {i}", "images": image, **choice})
        assert response.status_code == 200
        # DeepSeek no longer reads screenshots: the reply names Claude, which answered.
        assert response.json()["provider"] == "claude"
    assert chosen == [("claude-haiku-5-5", "claude")] * 4


def test_images_stay_on_claude_when_claude_was_chosen(monkeypatch):
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    chosen = []
    monkeypatch.setattr(app_module, "resolve_message_model",
                        lambda model, provider: chosen.append((model, provider)) or "x")
    monkeypatch.setattr(proxy_module, "complete_message", lambda text, images=None, model=None, timeout=None: ("ok", "m"))
    client = TestClient(app_module.app)
    image = [{"media_type": "image/png", "data": PNG}]
    assert client.post("/message", json={"message": "a", "images": image, "provider": "claude"}).json()["provider"] == "claude"
    client.post("/message", json={"message": "b", "images": image, "model": "claude-sonnet-5"})
    # Text keeps the chosen provider.
    assert client.post("/message", json={"message": "c", "provider": "claude"}).json()["provider"] == "claude"
    client.post("/message", json={"message": "d"})
    assert chosen == [(None, "claude"), ("claude-sonnet-5", None), (None, "claude"), (None, None)]


def test_image_model_can_be_configured(monkeypatch):
    monkeypatch.setenv("SUBJECTIVE_REQUESTS_AI_IMAGE_MODEL", "claude/claude-sonnet-5")
    assert app_module.image_route("deepseek", None) == ("claude", "claude-sonnet-5")
    monkeypatch.setenv("SUBJECTIVE_REQUESTS_AI_IMAGE_MODEL", "nonsense")
    assert app_module.image_route(None, None) == ("claude", "claude-haiku-5-5")


def test_image_calls_get_a_bigger_answer_limit(monkeypatch):
    seen = []
    monkeypatch.setattr(proxy_module, "_complete", lambda model, messages, max_tokens, client, timeout: seen.append(max_tokens) or ("", model, None))
    proxy_module.complete_message("hi", model="m")
    proxy_module.complete_message("solve", ["data:image/png;base64,AA=="], model="m")
    assert seen == [proxy_module.DEFAULT_MAX_TOKENS, proxy_module.IMAGE_MAX_TOKENS]


def _fallback_client(monkeypatch, answers):
    """A /message client where answers[model] is the reply, or the ProxyError code to raise."""
    asked = []

    def fake(text, images=None, model=None, timeout=None):
        asked.append(model)
        answer = answers[model]
        if isinstance(answer, str):
            raise ProxyError(answer)
        return answer

    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_FALLBACK_MODEL", raising=False)
    monkeypatch.setattr(app_module, "authenticate", lambda headers: Caller("user-1", "Subjective Technologies"))
    monkeypatch.setattr(app_module, "gate", type(app_module.gate)())
    monkeypatch.setattr(proxy_module, "_proxy_models",
                        lambda client=None: frozenset({"deepseek/deepseek-flash", "claude/claude-haiku-5-5", "claude/claude-sonnet-5"}))
    monkeypatch.setattr(proxy_module, "complete_message", fake)
    return TestClient(app_module.app), asked


SOLVE = {"message": "Solve", "images": [{"media_type": "image/png", "data": PNG}], "provider": "deepseek"}


@pytest.mark.parametrize("code", ["answer_too_long", "proxy_rejected", "rate_limited", "proxy_unreachable"])
def test_sonnet_answers_when_the_first_model_fails(monkeypatch, code):
    usage = {"input_tokens": 5, "output_tokens": 2, "reasoning_tokens": 0, "cached_tokens": 0}
    client, asked = _fallback_client(monkeypatch, {
        "claude/claude-haiku-5-5": code, "claude/claude-sonnet-5": ("42", "claude-sonnet-5", usage)})
    first = client.post("/message", json=SOLVE)
    assert first.status_code == 200
    # Named and priced as Claude, also when it comes from the cache.
    assert first.json() == {"provider": "claude", "model": "claude-sonnet-5", "output": "42", "cached": False, "usage": usage}
    again = client.post("/message", json=SOLVE).json()
    assert again["provider"] == "claude" and again["cached"] is True
    assert asked == ["claude/claude-haiku-5-5", "claude/claude-sonnet-5"]


def test_the_first_error_is_reported_when_both_fail(monkeypatch):
    client, asked = _fallback_client(monkeypatch, {
        "claude/claude-haiku-5-5": "answer_too_long", "claude/claude-sonnet-5": "proxy_rejected"})
    response = client.post("/message", json=SOLVE)
    assert (response.status_code, response.json()) == (502, {"error": "answer_too_long"})
    assert len(asked) == 2


def test_no_fallback_when_it_is_off_or_the_fallback_model_was_chosen(monkeypatch):
    client, asked = _fallback_client(monkeypatch, {
        "claude/claude-haiku-5-5": "proxy_rejected", "claude/claude-sonnet-5": "proxy_rejected"})
    assert client.post("/message", json={"message": "a", "provider": "claude"}).status_code == 502
    monkeypatch.setenv("SUBJECTIVE_REQUESTS_AI_FALLBACK_MODEL", "off")
    assert client.post("/message", json=SOLVE).status_code == 502
    assert asked == ["claude/claude-sonnet-5", "claude/claude-haiku-5-5"]


def test_text_calls_fall_back_from_haiku_and_from_deepseek(monkeypatch):
    usage = {"input_tokens": 5, "output_tokens": 2, "reasoning_tokens": 0, "cached_tokens": 0}
    client, asked = _fallback_client(monkeypatch, {
        "claude/claude-haiku-5-5": "proxy_rejected", "deepseek/deepseek-flash": "rate_limited",
        "claude/claude-sonnet-5": ("42", "claude-sonnet-5", usage)})
    monkeypatch.delenv("SUBJECTIVE_REQUESTS_AI_MODEL", raising=False)
    assert client.post("/message", json={"message": "default"}).json()["provider"] == "claude"
    assert client.post("/message", json={"message": "named", "provider": "deepseek"}).json()["provider"] == "claude"
    assert asked == ["claude/claude-haiku-5-5", "claude/claude-sonnet-5", "deepseek/deepseek-flash", "claude/claude-sonnet-5"]


def test_both_attempts_fit_in_the_time_virtuaglass_waits():
    assert sum(proxy_module.IMAGE_ATTEMPT_SECONDS) < 120
    assert sum(proxy_module.TEXT_ATTEMPT_SECONDS) < 90
