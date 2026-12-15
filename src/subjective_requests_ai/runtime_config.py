"""CLIProxy config written at start. The API key is read from the environment, never from git."""
from __future__ import annotations

import json
import os
from pathlib import Path


def render_cliproxy_config(*, api_key: str, auth_dir: str, port: int = 8317, claude_api_key: str = "") -> str:
    if not api_key or any(char in api_key for char in "\n\r"):
        raise ValueError("CLIPROXY_API_KEY is required")
    quoted_key = json.dumps(api_key)
    quoted_dir = json.dumps(auth_dir)
    claude = ""
    provider_key = claude_api_key.strip()
    if provider_key:
        if any(char in provider_key for char in "\n\r"):
            raise ValueError("CLIPROXY_CLAUDE_API_KEY is invalid")
        claude = (
            "api-keys:\n"
            "  claude:\n"
            "    - name: claude-api\n"
            "      keys:\n"
            f"        - api-key: {json.dumps(provider_key)}\n"
        )
    return (
        "config-version: 8\n"
        "server:\n"
        "  host: \"127.0.0.1\"\n"
        f"  port: {int(port)}\n"
        "  tls:\n"
        "    enable: false\n"
        "management:\n"
        "  allow-remote: false\n"
        "  secret-key: \"\"\n"
        "  disable-control-panel: false\n"
        "access:\n"
        "  api-keys:\n"
        f"    - {quoted_key}\n"
        f"{claude}"
        "oauth:\n"
        f"  auth-dir: {quoted_dir}\n"
    )


def write_auth_files() -> None:
    """Provider logins arrive as secrets and are rewritten on every start.

    The container disk does not keep them. A name must be one json filename.
    """
    auth_dir = Path(os.environ.get("CLIPROXY_AUTH_DIR", "/var/lib/subjective_requests_ai/auths"))
    auth_dir.mkdir(parents=True, exist_ok=True)
    for index in range(12):
        name = os.environ.get(f"CLIPROXY_AUTH_NAME_{index}", "").strip()
        body = os.environ.get(f"CLIPROXY_AUTH_BODY_{index}")
        if not name and not body:
            break
        if not _auth_filename(name) or not body or not body.strip():
            continue
        if os.environ.get("CLIPROXY_CLAUDE_API_KEY", "").strip() and _claude_oauth(body):
            continue
        path = auth_dir / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o600)


def _claude_oauth(body: str) -> bool:
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return False
    return isinstance(data, dict) and str(data.get("type") or "").lower() == "claude"


def _auth_filename(name: str) -> bool:
    if not name or name != Path(name).name or not name.endswith(".json"):
        return False
    if ".." in name or name.startswith("."):
        return False
    return True


def write_cliproxy_config(path: Path) -> None:
    key = os.environ.get("CLIPROXY_API_KEY", "").strip()
    auth_dir = os.environ.get("CLIPROXY_AUTH_DIR", "/var/lib/subjective_requests_ai/auths")
    text = render_cliproxy_config(
        api_key=key,
        auth_dir=auth_dir,
        claude_api_key=os.environ.get("CLIPROXY_CLAUDE_API_KEY", ""),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
