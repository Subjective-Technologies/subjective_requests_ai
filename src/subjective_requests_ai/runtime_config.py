"""CLIProxy config written at start. The API key is read from the environment, never from git."""
from __future__ import annotations

import json
import os
from pathlib import Path


DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_MODELS = ("deepseek-flash", "deepseek-v4-pro")
# Claude models the claude connection serves. Listed explicitly because CLIProxy's
# built-in catalog may not know a model newer than its release (claude-haiku-5-5).
CLAUDE_MODELS = ("claude-haiku-5-5", "claude-sonnet-5")


def render_cliproxy_config(
    *,
    api_key: str,
    auth_dir: str,
    port: int = 8317,
    claude_api_key: str = "",
    deepseek_api_key: str = "",
    deepseek_models: tuple[str, ...] = DEFAULT_DEEPSEEK_MODELS,
) -> str:
    """CLIProxy config. Each API-key connection has a prefix equal to its provider name,

    so "deepseek/deepseek-flash" reaches only the deepseek connection. Unprefixed names
    still reach any connection that serves the model.
    """
    if not api_key or any(char in api_key for char in "\n\r"):
        raise ValueError("CLIPROXY_API_KEY is required")
    quoted_key = json.dumps(api_key)
    quoted_dir = json.dumps(auth_dir)
    providers = ""
    claude_key = _provider_key(claude_api_key, "CLIPROXY_CLAUDE_API_KEY")
    if claude_key:
        providers += (
            "  claude:\n"
            "    - name: claude-api\n"
            "      prefix: \"claude\"\n"
            "      models:\n"
            + "".join(f"        - name: {json.dumps(m)}\n          alias: {json.dumps(m)}\n" for m in CLAUDE_MODELS)
            + "      keys:\n"
            f"        - api-key: {json.dumps(claude_key)}\n"
            # Never rewrite the system prompt: VirtuaGlass's feature prompt must reach Claude as written.
            "          cloak:\n"
            "            mode: \"never\"\n"
        )
    deepseek_key = _provider_key(deepseek_api_key, "CLIPROXY_DEEPSEEK_API_KEY")
    if deepseek_key:
        names = tuple(model.strip() for model in deepseek_models if model.strip()) or DEFAULT_DEEPSEEK_MODELS
        models = "".join(f"        - name: {json.dumps(model)}\n" for model in names)
        providers += (
            "  openai-compatibility:\n"
            "    - name: \"deepseek\"\n"
            "      prefix: \"deepseek\"\n"
            f"      base-url: {json.dumps(DEEPSEEK_BASE_URL)}\n"
            "      keys:\n"
            f"        - api-key: {json.dumps(deepseek_key)}\n"
            "      models:\n"
            f"{models}"
        )
    upstreams = "api-keys:\n" + providers if providers else ""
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
        f"{upstreams}"
        "oauth:\n"
        f"  auth-dir: {quoted_dir}\n"
    )


def _provider_key(value: str, name: str) -> str:
    key = (value or "").strip()
    if any(char in key for char in "\n\r"):
        raise ValueError(f"{name} is invalid")
    return key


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
        deepseek_api_key=os.environ.get("CLIPROXY_DEEPSEEK_API_KEY", ""),
        deepseek_models=tuple(
            name.strip()
            for name in os.environ.get("CLIPROXY_DEEPSEEK_MODELS", ",".join(DEFAULT_DEEPSEEK_MODELS)).split(",")
            if name.strip()
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
