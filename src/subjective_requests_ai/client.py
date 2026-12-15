"""Call a named feature from any Subjective application.

The application sends the feature name and its input. This client sends the
Firebase headers. It does not choose a model or hold the CLIProxy key.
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

    def request(self, feature: str, **fields) -> str:
        """Send one feature. Keyword arguments are the input object. Returns the model text."""
        if not feature or not fields:
            raise RequestsAIError(400, "bad_input")
        owns = self._client is None
        client = self._client or httpx.Client(timeout=90, trust_env=False)
        try:
            response = client.post(
                f"{self.base_url}/v1/features/{feature}",
                headers={
                    "X-User-Id": self.user_id,
                    "X-Company-Name": self.company,
                    "X-Firebase-Token": self.firebase_token,
                },
                json={"input": fields},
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
