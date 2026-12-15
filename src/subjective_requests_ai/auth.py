"""Application callers. A Firebase user id, a company name, and a Firebase ID token."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .firebase_auth import FirebaseTokenError, verify_firebase_id_token

USER_ID_HEADER = "x-user-id"
COMPANY_HEADER = "x-company-name"
FIREBASE_TOKEN_HEADER = "x-firebase-token"
COMPANY_NAME_FILE = Path("/company_name")


class AuthError(Exception):
    def __init__(self, status: int, code: str):
        self.status = status
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class Caller:
    user_id: str
    company: str


def expected_company() -> str:
    name = os.environ.get("SUBJECTIVE_REQUESTS_AI_COMPANY", "").strip()
    if name:
        return name
    try:
        return COMPANY_NAME_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def authenticate(headers, *, verify=verify_firebase_id_token) -> Caller:
    """Accept a caller whose Firebase subject is the stated user and whose company is this installation."""
    user_id = str(headers.get(USER_ID_HEADER) or "").strip()
    company = str(headers.get(COMPANY_HEADER) or "").strip()
    token = str(headers.get(FIREBASE_TOKEN_HEADER) or "").strip()
    if not user_id or not company or not token:
        raise AuthError(401, "auth_required")
    expected = expected_company()
    if not expected or company != expected:
        raise AuthError(403, "company_rejected")
    try:
        payload = verify(token)
    except FirebaseTokenError:
        raise AuthError(401, "bad_token") from None
    if payload.get("sub") != user_id:
        raise AuthError(401, "user_mismatch")
    return Caller(user_id, company)
