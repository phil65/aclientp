"""JSON helpers for peer-controlled input."""

import json
from typing import Any, NoReturn

import anyenv


def _reject_constant(token: str) -> NoReturn:
    raise ValueError(f"Unexpected JSON constant: {token}")


def _sanitize_surrogates(value: Any) -> Any:
    if isinstance(value, str):
        return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    if isinstance(value, list):
        return [_sanitize_surrogates(item) for item in value]
    if isinstance(value, dict):
        return {_sanitize_surrogates(k): _sanitize_surrogates(v) for k, v in value.items()}
    return value


def decode_json(data: str | bytes) -> Any:
    """Decode JSON, replacing lone UTF-16 surrogates with U+FFFD.

    Raises ``anyenv.JsonLoadError`` when ``data`` is not valid JSON.
    """
    try:
        return anyenv.load_json(data)
    except anyenv.JsonLoadError, TypeError, UnicodeError:
        try:
            parsed = json.loads(data, parse_constant=_reject_constant)
        except (
            json.JSONDecodeError,
            TypeError,
            UnicodeError,
            ValueError,
            RecursionError,
        ) as exc:
            raise anyenv.JsonLoadError("Invalid JSON") from exc
        return _sanitize_surrogates(parsed)


def decode_object(data: str | bytes) -> dict[str, Any] | None:
    """Decode a JSON object, or return None for anything else.

    Covers malformed JSON, invalid UTF-8 and valid JSON that is not an object
    (``1``, ``[1]``, ``"x"``), so a peer cannot crash a transport with any of them.
    """
    try:
        message = decode_json(data)
    except anyenv.JsonLoadError:
        return None
    return message if isinstance(message, dict) else None


def single_line(frame: str) -> str:
    """A JSON text as one NDJSON line.

    Raw CR/LF can only be whitespace between JSON tokens (inside strings they must be
    escaped), so replacing them with spaces keeps the JSON intact.
    """
    return frame.replace("\r", " ").replace("\n", " ")
