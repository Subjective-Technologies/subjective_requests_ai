"""Publish CLIProxy's management panel on this API's hostname.

CLIProxy stays on 127.0.0.1:8317. The browser talks to this process. Forwarded
client IP headers are removed so CLIProxy treats the call as local.
"""
from __future__ import annotations

from urllib.parse import urlsplit

import httpx
from fastapi import Request
from fastapi.responses import Response

from .proxy import proxy_url

_DROP = {
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "x-forwarded-for",
    "x-real-ip",
    "forwarded",
}

MANAGEMENT_ROUTES = (
    ("/management.html", ["GET", "HEAD"]),
    ("/management/session", ["POST"]),
    ("/management/logout", ["POST"]),
    ("/v0/management", ["GET", "POST", "PUT", "PATCH", "DELETE"]),
    ("/v0/management/{path:path}", ["GET", "POST", "PUT", "PATCH", "DELETE"]),
    ("/v8/management", ["GET", "POST", "PUT", "PATCH", "DELETE"]),
    ("/v8/management/{path:path}", ["GET", "POST", "PUT", "PATCH", "DELETE"]),
    ("/anthropic/callback", ["GET"]),
    ("/codex/callback", ["GET"]),
    ("/antigravity/callback", ["GET"]),
    ("/devin/callback", ["GET"]),
    ("/callback", ["GET"]),
)


def cliproxy_origin() -> str:
    url = proxy_url()
    if url.endswith("/v1"):
        url = url[:-3]
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


async def forward_management(request: Request, path: str = "") -> Response:
    del path
    body = b"" if request.method in {"GET", "HEAD"} else await request.body()
    return forward_bytes(request.method, request.url.path, request.url.query, list(request.headers.items()), body)


def forward_bytes(method: str, path: str, query: str, headers: list[tuple[str, str]], body: bytes, *, client: httpx.Client | None = None) -> Response:
    url = cliproxy_origin() + path
    if query:
        url += "?" + query
    upstream_headers = {}
    for key, value in headers:
        if key.lower() in _DROP:
            continue
        upstream_headers[key] = value
    upstream_headers["x-forwarded-proto"] = "https"
    owns = client is None
    client = client or httpx.Client(timeout=60, trust_env=False)
    try:
        upstream = client.request(method, url, headers=upstream_headers, content=body)
    except httpx.HTTPError:
        return Response(content=b'{"error":"proxy_unreachable"}', status_code=503, media_type="application/json")
    finally:
        if owns:
            client.close()
    response = Response(content=upstream.content, status_code=upstream.status_code)
    for key, value in upstream.headers.multi_items():
        if key.lower() in _DROP:
            continue
        if key.lower() == "set-cookie":
            response.headers.append("set-cookie", value)
        else:
            response.headers[key] = value
    return response
