"""Call the feature gateway from any Subjective application.

message() sends one message. request() calls a named feature. This client
sends the Firebase headers. It may name a model the server allows. It never holds the CLIProxy key.

One process sends one message at a time. An identical message returns the
saved reply instead of calling the API again.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time

import httpx


_CLIENT_TTL_SECONDS = 600
_CLIENT_CACHE_LIMIT = 16
_client_mu = threading.Lock()
_client_cache: dict[str, tuple[float, str]] = {}


class RequestsAIError(Exception):
    def __init__(self, status: int, code: str):
        self.status = status
        self.code = code
        super().__init__(f"{status} {code}")


class RequestsAI:
    def __init__(self, base_url: str, *, user_id: str, company: str, firebase_token: str, client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.user_id = user_id
        self.company = company
        self.firebase_token = firebase_token
        self._client = client

    def message(
        self,
        text: str = "",
        images: list[dict] | None = None,
        model: str | None = None,
        provider: str | None = None,
    ) -> str:
        """Send one message and any images. model and provider are optional.

        provider names the CLIProxy API-key connection ("claude", "deepseek").
        Without them the server default is used.

        Returns the model text."""
        if not isinstance(text, str):
            raise RequestsAIError(400, "bad_input")
        pictures = list(images or [])
        if not text.strip() and not pictures:
            raise RequestsAIError(400, "bad_input")
        payload: dict = {"message": text}
        if pictures:
            payload["images"] = pictures
        if model:
            payload["model"] = model
        if provider:
            payload["provider"] = provider
        key = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        with _client_mu:
            cached = _client_cache.get(key)
            if cached is not None and cached[0] > time.monotonic():
                return cached[1]
            output = self._call_once("/message", payload)
            _client_cache[key] = (time.monotonic() + _CLIENT_TTL_SECONDS, output)
            while len(_client_cache) > _CLIENT_CACHE_LIMIT:
                _client_cache.pop(next(iter(_client_cache)))
            return output

    def request(self, feature: str, **fields) -> str:
        """Send one feature. Keyword arguments are the input object. Returns the model text."""
        if not feature or not fields:
            raise RequestsAIError(400, "bad_input")
        return self._call(f"/v1/features/{feature}", {"input": fields})

    def _call_once(self, path: str, payload: dict) -> str:
        try:
            return self._call(path, payload)
        except RequestsAIError as exc:
            if exc.status != 503 or exc.code != "busy":
                raise
            time.sleep(5)
            return self._call(path, payload)

    def _call(self, path: str, payload: dict) -> str:
        owns = self._client is None
        client = self._client or httpx.Client(timeout=90, trust_env=False)
        try:
            response = client.post(
                f"{self.base_url}{path}",
                headers={
                    "X-User-Id": self.user_id,
                    "X-Company-Name": self.company,
                    "X-Firebase-Token": self.firebase_token,
                },
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise RequestsAIError(503, "unreachable") from exc
        finally:
            if owns:
                client.close()
        try:
            body = response.json()
        except ValueError as exc:
            raise RequestsAIError(response.status_code, "bad_response") from exc
        if response.status_code != 200:
            raise RequestsAIError(response.status_code, str(body.get("error") or "request_failed"))
        output = body.get("output")
        if not isinstance(output, str) or not output:
            raise RequestsAIError(502, "bad_response")
        return output
