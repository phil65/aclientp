"""Shared JSON-RPC framing and normalization helpers for ACP v1 <-> v2 adapters."""

from typing import Any, Literal, TypeIs

import anyenv


V1_PROTOCOL_VERSION = 1
V2_PROTOCOL_VERSION = 2
INTERNAL_ERROR = -32603
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
REQUEST_CANCELLED = -32800

type JsonRecord = dict[str, Any]
type IdKey = tuple[type, Any]
type CompatMode = Literal["pending", "v1", "v2"]


def is_int(value: object) -> TypeIs[int]:
    """Return True when ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_nonneg_int(value: object) -> TypeIs[int]:
    """Return True when ``value`` is a non-negative ``int`` (excluding ``bool``)."""
    return is_int(value) and value >= 0


def id_key(msg_id: object) -> IdKey | None:
    """Return a hashable, type-safe lookup key for a JSON-RPC request ID."""
    if msg_id is None or isinstance(msg_id, str | int | float):
        return (type(msg_id), msg_id)
    return None


def encode_frame(message: JsonRecord) -> bytes:
    """Encode a JSON-RPC dict as a single newline-delimited UTF-8 frame."""
    return (anyenv.dump_json(message) + "\n").encode()


def try_decode_dict(frame: bytes) -> JsonRecord | None:
    """Decode one NDJSON frame into a non-empty JSON object, or return ``None``."""
    try:
        line = frame.decode().strip()
    except UnicodeDecodeError:
        return None
    if not line:
        return None
    try:
        parsed = anyenv.load_json(line)
    except anyenv.JsonLoadError:
        return None
    if not isinstance(parsed, dict) or not parsed:
        return None
    return parsed


def normalize_implementation(raw: object, *, default_name: str = "agent") -> JsonRecord:
    """Normalize an ACP ``Implementation`` dict with required ``name`` and ``version``."""
    src = raw if isinstance(raw, dict) else {}
    raw_name = src.get("name")
    raw_version = src.get("version")
    out: JsonRecord = {
        "name": raw_name if isinstance(raw_name, str) and raw_name else default_name,
        "version": raw_version if isinstance(raw_version, str) and raw_version else "0.0.0",
    }
    if isinstance(title := src.get("title"), str):
        out["title"] = title
    if isinstance(meta := src.get("_meta"), dict):
        out["_meta"] = meta
    return out


def to_capability_marker(value: object) -> JsonRecord | None:
    """Convert a v1 boolean or v2 object capability marker to a v2 dict marker."""
    if value is True:
        return {}
    if isinstance(value, dict):
        return value
    return None


def normalize_usage(raw: object) -> JsonRecord | None:
    """Normalize a turn ``Usage`` object with required non-negative token counts."""
    if not isinstance(raw, dict):
        return None
    input_tokens = raw.get("inputTokens")
    output_tokens = raw.get("outputTokens")
    if not is_nonneg_int(input_tokens) or not is_nonneg_int(output_tokens):
        return None
    raw_total = raw.get("totalTokens")
    total_tokens = raw_total if is_nonneg_int(raw_total) else input_tokens + output_tokens
    out: JsonRecord = {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "totalTokens": total_tokens,
    }
    for key in ("thoughtTokens", "cachedReadTokens", "cachedWriteTokens"):
        if is_nonneg_int(val := raw.get(key)):
            out[key] = val
    return out
