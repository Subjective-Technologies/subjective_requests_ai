# subjective_requests_ai

Applications send one message. This service checks the caller, then asks CLIProxy. The application never holds the CLIProxy key. The default model is `SUBJECTIVE_REQUESTS_AI_MODEL` (default `deepseek/deepseek-flash`, which reads images at a tenth of Claude's credits; it also answers the speech feature); a `/message` call may name another one.

```http
POST /message
X-User-Id: <firebase uid>
X-Company-Name: <this installation's company>
X-Firebase-Token: <firebase id token>
Content-Type: application/json

{"message": "Hello, are you there?"}
```

Images are optional. Each image is base64, or a `data:` URL in `data`. Remote URLs are rejected. At most 4 images, 4 MB each, 8 MB together. Types: `image/jpeg`, `image/png`, `image/gif`, `image/webp`.

```json
{
  "message": "What is in these pictures?",
  "images": [
    {"media_type": "image/png", "data": "<base64>"}
  ]
}
```

`message` may be empty when `images` is present. The reply is `{"model", "output"}`.

`model` is optional on `/message`:

```json
{"message": "Hello, are you there?", "model": "claude-opus-5-5"}
```

Without it the server default is used. When `SUBJECTIVE_REQUESTS_AI_MODELS` is set (comma-separated), only those models and the default are accepted. When it is not set, any model CLIProxy lists at `/v1/models` is accepted (the list is cached for 5 minutes). Any other name is HTTP 400 `unknown_model`, and Claude is not called. The reply's `model` is the model that answered. Named features still choose their own model; their input cannot name one.

`provider` is optional on `/message` and names the CLIProxy API-key connection, `claude` or `deepseek`:

```json
{"message": "Hello, are you there?", "provider": "deepseek", "model": "deepseek-v4-pro"}
```

The service sends `<provider>/<model>` to CLIProxy, which uses only the connection with that prefix. Without `model` the provider default is used (`claude-sonnet-5`, `deepseek-flash`; override with `SUBJECTIVE_REQUESTS_AI_PROVIDER_MODELS="claude=...,deepseek=..."`). A provider CLIProxy does not offer is HTTP 400 `unknown_provider`; a model that provider does not offer is `unknown_model`; a provider without a default and no `model` is `model_required`. The reply adds `"provider"` when one was named: the provider that answered, which the AI credit meter prices the call by.

A `/message` call with `images` goes to `deepseek/deepseek-flash`, which reads images (`deepseek-v4-pro` does not), whatever `provider` or `model` it names, unless it names Claude (`"provider": "claude"`, or a `claude-*` model without a provider), which also reads images at ten times the credits. The reply then says `"provider": "deepseek"`. `SUBJECTIVE_REQUESTS_AI_IMAGE_MODEL` (`<provider>/<model>`) changes the image model. Calls with images may answer up to 8,192 output tokens (1,024 for text).

When DeepSeek fails a `/message` call (refused, timed out, rate limited, or an empty answer because reasoning used the whole limit), `claude/claude-sonnet-5` answers it once, even if the caller named DeepSeek. The reply then says `"provider": "claude"` and is priced as Claude. `SUBJECTIVE_REQUESTS_AI_FALLBACK_MODEL` (`<provider>/<model>`) changes the fallback model; `off` turns it off. When both fail, the first error is returned; `answer_too_long` means the model used the whole limit without answering.

Every `/message` reply also has `cached` and `usage`:

```json
{"model": "deepseek-flash", "output": "4", "cached": false,
 "usage": {"input_tokens": 36, "output_tokens": 10, "reasoning_tokens": 8, "cached_tokens": 0}}
```

`usage` is CLIProxy's token count for this call (`reasoning_tokens` is part of `output_tokens`, `cached_tokens` part of `input_tokens`). A reply served from the 10-minute cache, or from an identical call already in flight, has `cached: true` and `usage: null`, because it cost nothing. `usage` is also null when CLIProxy reports none.

The service sends one Claude call at a time. An identical message, including the same images and model, reuses that reply for 10 minutes. When the slot is full, or Claude answers 429, the response is HTTP 503 `busy` with `Retry-After: 5`. Callers wait and try once. They do not open another request while one is in flight.

`CLIPROXY_CLAUDE_API_KEY` is the Anthropic API key CLIProxy uses for Claude. When it is set, Claude OAuth files are not written. Many desktops share this one key, so the single-call gate stays in front of it.

From Python:

```python
from subjective_requests_ai.client import RequestsAI

ai = RequestsAI(
    "https://requests-ai.subjectivetechnologies.com",
    user_id=uid,
    company="Subjective Technologies",
    firebase_token=token,
)
text = ai.message("Hello, are you there?")
text = ai.message("Hello, are you there?", model="claude-opus-5-5")
text = ai.message("Hello, are you there?", provider="deepseek")
```

From JavaScript, `js/requestFeature.mjs`:

```js
import { sendMessage } from "./requestFeature.mjs";

const text = await sendMessage(
  "https://requests-ai.subjectivetechnologies.com",
  "Hello, are you there?",
  { userId: uid, company: "Subjective Technologies", firebaseToken: token },
);
```

A named feature is still `POST /v1/features/{name}` with `{"input": {...}}`, via `ai.request(name, ...)` or `requestFeature`. Add one in `src/subjective_requests_ai/features.py` when an application needs a fixed prompt.

The container image and the Cloudflare Worker live in `subjective_docker` at `subjective-requests-ai/`, the same place as the other service containers.

CLIProxy is the `cliproxy` submodule (`Subjective-Technologies/CLIProxyAPI`). Its client key is `CLIPROXY_API_KEY`. Claude logins stay in `CLIPROXY_AUTH_DIR` and are not part of this repository. `FIREBASE_PROJECT_ID` and `SUBJECTIVE_REQUESTS_AI_COMPANY` identify this installation.

`GET /healthz` is open. Every feature call requires the three headers above.

The management panel is on the same host at `/management.html`. Sign in with the Firebase user id, the Firebase token, and the company name. CLIProxy stays on `127.0.0.1:8317`. `MANAGEMENT_PASSWORD` enables those routes. The config file is rewritten when the container starts, so panel edits last until the next start.

## Automatic speech clues

`POST /v1/features/virtuaglass_clue_v2_1` accepts only `{"input":{"context":["We chose Redis."],"current":"Why?"}}`. Earlier speech is ordered and limited to five nonblank strings and 1,200 characters combined. Current is a separate nonblank string of up to 4,000 characters. The canonical serialized input is limited to 16,000 UTF-8 bytes. Clients supply no instructions or model options.

The existing authenticated feature handler sends the configured message model one system message from `clue_v2_1.py` and one user message containing the canonical JSON. Gate identity includes caller, feature, prompt digest, model and serialized input. The server caches a conservative subset of two-line responses. Clients must validate every reply. Silence and malformed responses are never stored as useful clues. Keep the existing response envelope and manual `/message` behavior. Bump the feature name and client namespace together when changing the prompt.

Run `PYTHONPATH=src python -m pytest -q tests` with development dependencies. Roll out server support before enabling the corresponding desktop route. If reverting the service, first switch clients to observation mode or explicitly set `VG_SPEECH_ROUTE=legacy` and restart. No automatic fallback occurs on a missing feature.
