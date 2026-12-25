"""JSON helpers for peer-controlled input."""

import re
from typing import Any

import anyenv


_ESCAPE = re.compile(
    r"""\\(?:
        u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}  # a complete pair
        |(?P<lone>u[dD][89a-fA-F][0-9a-fA-F]{2})
        |.  # any other escape, also of a backslash
    )""",
    re.VERBOSE | re.DOTALL,
)


def _replace_lone_surrogates(text: str) -> str:
    return _ESCAPE.sub(lambda m: "\\ufffd" if m["lone"] else m[0], text)


def decode_json(data: str | bytes) -> Any:
    """Decode JSON, replacing lone UTF-16 surrogates with U+FFFD.

    JavaScript peers send them as escapes when they cut a text inside an emoji. Everything
    else that the parser refuses (nesting without end, ``NaN``) stays refused.

    Raises ``anyenv.JsonLoadError`` when ``data`` is not valid JSON.
    """
    try:
        return anyenv.load_json(data)
    except (anyenv.JsonLoadError, TypeError, UnicodeError) as exc:
        try:
            text = data if isinstance(data, str) else data.decode()
        except UnicodeDecodeError:
            text = ""
        replaced = _replace_lone_surrogates(text)
        if replaced == text:
            raise anyenv.JsonLoadError("Invalid JSON") from exc
        return anyenv.load_json(replaced)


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


class LineBuffer:
    """Puts newline-delimited frames together from chunks, in linear time.

    Only new chunks are searched for newlines, and the parts of a frame are joined once: a
    single growing buffer would be copied and searched again for every chunk.
    """

    def __init__(self) -> None:
        self._parts: list[bytes] = []

    def feed(self, chunk: bytes) -> list[bytes]:
        """Add a chunk; returns the frames it completes, without their newlines."""
        if b"\n" not in chunk:
            self._parts.append(chunk)
            return []
        first, *rest = chunk.split(b"\n")
        frames = [b"".join([*self._parts, first]), *rest]
        self._parts = [frames.pop()]
        return frames

    def rest(self) -> bytes:
        """What came after the last newline."""
        return b"".join(self._parts)


def single_line(frame: str) -> str:
    """A JSON text as one NDJSON line.

    Raw CR/LF can only be whitespace between JSON tokens (inside strings they must be
    escaped), so replacing them with spaces keeps the JSON intact.
    """
    return frame.replace("\r", " ").replace("\n", " ")
