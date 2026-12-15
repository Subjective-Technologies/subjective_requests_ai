# subjective_requests_ai

Applications call a named feature. This service checks the caller, then asks CLIProxy. The application does not choose the model, the prompt, or the CLIProxy key.

```http
POST /v1/features/rewrite_note
X-User-Id: <firebase uid>
X-Company-Name: <this installation's company>
X-Firebase-Token: <firebase id token>
Content-Type: application/json

{"input": {"text": "hello"}}
```

The reply is `{"feature", "model", "output"}`.

Add a feature in `src/subjective_requests_ai/features.py`. The name is the contract every application uses.

CLIProxy is the `cliproxy` submodule (`Subjective-Technologies/CLIProxyAPI`). Its client key is `CLIPROXY_API_KEY`. Claude logins stay in `CLIPROXY_AUTH_DIR` and are not part of this repository. `FIREBASE_PROJECT_ID` and `SUBJECTIVE_REQUESTS_AI_COMPANY` identify this installation.

`GET /healthz` is open. Every feature call requires the three headers above.
