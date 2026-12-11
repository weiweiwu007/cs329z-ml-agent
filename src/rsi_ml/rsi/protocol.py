"""Reply format: every LLM reply is exactly one JSON object with a fixed set of keys."""

from __future__ import annotations

import json


class ProtocolError(ValueError):
    """The reply is not the one JSON object the loop asked for."""


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _reject_constant(value):
    raise ValueError(f"Non-JSON number: {value}")


_DECODER = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def parse_object(text: str, keys: set[str]) -> dict:
    """Decode strictly: no Markdown fence, no text around the object, no repair."""
    stripped = text.strip()
    if not stripped:
        raise ProtocolError("The reply was empty.")
    try:
        obj, end = _DECODER.raw_decode(stripped)
    except ValueError as error:
        raise ProtocolError(
            f"The reply is not valid JSON ({error}). Reply with one JSON object only, "
            "with no Markdown fence and no text before or after it."
        ) from None
    if stripped[end:].strip():
        raise ProtocolError("There is text after the JSON object. Reply with the object only.")
    if not isinstance(obj, dict):
        raise ProtocolError("The reply must be a JSON object.")
    if set(obj) != keys:
        missing, extra = sorted(keys - set(obj)), sorted(set(obj) - keys)
        raise ProtocolError(
            f"The object must have exactly the keys {sorted(keys)}. "
            f"Missing: {missing}. Not allowed: {extra}."
        )
    return obj
