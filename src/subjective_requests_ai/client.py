"""Call the feature gateway from any Subjective application.

message() sends one message. request() calls a named feature. This client
sends the Firebase headers. It does not choose a model or hold the CLIProxy key.
"""
from __future__ import annotations

import httpx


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

    def message(self, text: str = "", images: list[dict] | None = None) -> str:
        """Send one message and any images. Returns the model text."""
        if not isinstance(text, str):
            raise RequestsAIError(400, "bad_input")
        pictures = list(images or [])
        if not text.strip() and not pictures:
            raise RequestsAIError(400, "bad_input")
        payload: dict = {"message": text}
        if pictures:
            payload["images"] = pictures
        return self._call("/message", payload)

    def request(self, feature: str, **fields) -> str:
        """Send one feature. Keyword arguments are the input object. Returns the model text."""
        if not feature or not fields:
            raise RequestsAIError(400, "bad_input")
        return self._call(f"/v1/features/{feature}", {"input": fields})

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
