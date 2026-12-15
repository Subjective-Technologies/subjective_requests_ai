#!/bin/sh
# Start CLIProxy on localhost, then the feature API. The API key and Claude logins stay on this machine.
set -eu

auth_dir="${CLIPROXY_AUTH_DIR:-/var/lib/subjective_requests_ai/auths}"
config_path="${CLIPROXY_CONFIG:-/tmp/cliproxy.yaml}"
mkdir -p "$auth_dir"
python - <<'PY'
import os
from pathlib import Path
from subjective_requests_ai.runtime_config import write_cliproxy_config
write_cliproxy_config(Path(os.environ.get("CLIPROXY_CONFIG", "/tmp/cliproxy.yaml")))
PY

CLIProxyAPI --config "$config_path" &
proxy_pid=$!
trap 'kill "$proxy_pid"' EXIT INT TERM
export CLIPROXY_URL="${CLIPROXY_URL:-http://127.0.0.1:8317/v1}"
exec python -m subjective_requests_ai
