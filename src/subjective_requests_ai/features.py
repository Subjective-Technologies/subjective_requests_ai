"""Named features. An application picks a name. It does not choose the model or the prompt."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

FEATURE_ID = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
MAX_INPUT_BYTES = 16_000


@dataclass(frozen=True)
class Feature:
    model: str
    system: str
    max_tokens: int = 1024


# Add a feature here when an application needs one. The name is the contract.
FEATURES: dict[str, Feature] = {}


class FeatureError(Exception):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def get_feature(feature_id: str) -> Feature:
    if not FEATURE_ID.fullmatch(feature_id or ""):
        raise FeatureError("bad_feature")
    feature = FEATURES.get(feature_id)
    if feature is None:
        raise FeatureError("unknown_feature")
    return feature


def render_input(payload: dict) -> str:
    """The user message sent to the model. Only the application's input object is included."""
    if not isinstance(payload, dict) or not payload:
        raise FeatureError("bad_input")
    if any(key in payload for key in ("model", "messages", "system", "prompt")):
        raise FeatureError("bad_input")
    rendered = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(rendered.encode("utf-8")) > MAX_INPUT_BYTES:
        raise FeatureError("input_too_large")
    return rendered
