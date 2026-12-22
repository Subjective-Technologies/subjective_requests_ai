/**
 * Send one message, or call a named feature, from a browser or Node application.
 *
 * sendMessage(baseUrl, "Hello, are you there?", { userId, company, firebaseToken })
 * sendMessage(baseUrl, "What is in this picture?", auth, [{ media_type: "image/png", data: base64 }])
 * sendMessage(baseUrl, "Hello", auth, [], { model: "claude-opus-5-5" })
 * sendMessage(baseUrl, "Hello", auth, [], { provider: "deepseek", model: "deepseek-flash" })
 * requestFeature(baseUrl, "rewrite_note", { text: "hello" }, auth)
 * both return the model text.
 */
export async function sendMessage(baseUrl, message, auth, images, options) {
  const text = typeof message === "string" ? message : "";
  const pictures = Array.isArray(images) ? images : [];
  if (!text.trim() && pictures.length === 0) {
    throw Object.assign(new Error("bad_input"), { status: 400, code: "bad_input" });
  }
  const payload = { message: text };
  if (pictures.length) payload.images = pictures;
  const model = options && typeof options.model === "string" ? options.model.trim() : "";
  if (model) payload.model = model;
  const provider = options && typeof options.provider === "string" ? options.provider.trim() : "";
  if (provider) payload.provider = provider;
  return postJson(baseUrl, "/message", payload, auth);
}

export async function requestFeature(baseUrl, feature, input, auth) {
  if (!feature || !input || typeof input !== "object" || !Object.keys(input).length) {
    throw Object.assign(new Error("bad_input"), { status: 400, code: "bad_input" });
  }
  return postJson(baseUrl, `/v1/features/${feature}`, { input }, auth);
}

async function postJson(baseUrl, path, payload, auth) {
  const root = String(baseUrl || "").replace(/\/$/, "");
  let response;
  try {
    response = await fetch(`${root}${path}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-User-Id": auth.userId,
        "X-Company-Name": auth.company,
        "X-Firebase-Token": auth.firebaseToken,
      },
      body: JSON.stringify(payload),
    });
  } catch (error) {
    throw Object.assign(new Error("unreachable"), { status: 503, code: "unreachable", cause: error });
  }
  let body = {};
  try {
    body = await response.json();
  } catch (error) {
    throw Object.assign(new Error("bad_response"), { status: response.status, code: "bad_response", cause: error });
  }
  if (!response.ok) {
    const code = body.error || "request_failed";
    throw Object.assign(new Error(code), { status: response.status, code });
  }
  if (typeof body.output !== "string" || !body.output) {
    throw Object.assign(new Error("bad_response"), { status: 502, code: "bad_response" });
  }
  return body.output;
}
