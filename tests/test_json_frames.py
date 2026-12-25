"""Peer-controlled frames that are not JSON objects never crash a transport."""

import asyncio
from typing import Any

import anyenv
import anyio
import pytest

from aclientp._json import LineBuffer, decode_object, single_line
from aclientp.bridge.ws_server import _forward_ws_to_agent, _iter_agent_messages
from aclientp.http_server import _AgentOutput, _Backlog
from aclientp.http_transport import _PostWriter
from aclientp.ws_transport import _FrameReader, _FrameWriter


TIMEOUT = 2
JUNK = [b"1", b"[1]", b'"x"', b"null", b"{", b"\xff\xfe"]


@pytest.mark.parametrize("data", JUNK)
def test_decode_object_rejects_non_objects(data: bytes) -> None:
    assert decode_object(data) is None


def test_decode_object_accepts_objects() -> None:
    assert decode_object('{"a": 1}') == {"a": 1}
    assert decode_object(b'{"a": 1}') == {"a": 1}


def test_single_line_keeps_pretty_printed_json_intact() -> None:
    pretty = anyenv.dump_json({"a": "x\ny", "b": [1, 2]}, indent=True)
    assert "\n" in pretty
    line = single_line(pretty.replace("\n", "\r\n"))
    assert "\n" not in line
    assert "\r" not in line
    assert anyenv.load_json(line) == {"a": "x\ny", "b": [1, 2]}


async def test_agent_output_drops_non_objects() -> None:
    delivered: list[dict[str, Any]] = []
    output = _AgentOutput(delivered.append, _Backlog(10_000, 1), lambda: None)
    await output.send(b"\n".join([*JUNK, b'{"jsonrpc": "2.0", "method": "x"}', b""]))
    assert delivered == [{"jsonrpc": "2.0", "method": "x"}]


class _FakeClientSocket:
    def __init__(self, frames: list[str | bytes]) -> None:
        self.frames = frames

    async def recv(self) -> str | bytes:
        from websockets.exceptions import ConnectionClosed

        if not self.frames:
            raise ConnectionClosed(None, None)
        return self.frames.pop(0)


async def test_websocket_client_joins_multi_line_frames() -> None:
    pretty = '{\n  "jsonrpc": "2.0",\r\n  "method": "x"\n}'
    reader = _FrameReader(_FakeClientSocket([b"binary", pretty]))  # type: ignore[arg-type]
    data = await reader.receive()
    assert data.count(b"\n") == 1
    assert anyenv.load_json(data) == {"jsonrpc": "2.0", "method": "x"}
    with pytest.raises(anyio.EndOfStream):
        await reader.receive()


class _FakeAgentStdout:
    def __init__(self, data: bytes) -> None:
        self.data = data

    async def receive(self, max_bytes: int = 65536) -> bytes:
        data, self.data = self.data, b""
        return data


async def test_ws_bridge_skips_non_object_agent_output() -> None:
    reader = _FakeAgentStdout(b"\n".join([*JUNK, b'{"id": 1}', b""]))
    async with asyncio.timeout(TIMEOUT):
        messages = [msg async for msg in _iter_agent_messages(reader)]  # type: ignore[arg-type]
    assert messages == [{"id": 1}]


class _FakeServerSocket:
    def __init__(self, frames: list[str]) -> None:
        self.frames = frames
        self.sent: list[dict[str, Any]] = []

    def __aiter__(self) -> _FakeServerSocket:
        return self

    async def __anext__(self) -> str:
        if not self.frames:
            raise StopAsyncIteration
        return self.frames.pop(0)

    async def send(self, data: str) -> None:
        self.sent.append(anyenv.load_json(data, return_type=dict))


async def test_ws_bridge_answers_non_object_client_frames() -> None:
    forwarded: list[dict[str, Any]] = []

    class _FakeAgentStdin:
        async def send(self, data: bytes) -> None:
            forwarded.append(anyenv.load_json(data, return_type=dict))

    socket = _FakeServerSocket(["1", "[1]", "{", '{"jsonrpc": "2.0", "method": "x"}'])
    async with asyncio.timeout(TIMEOUT):
        await _forward_ws_to_agent(socket, _FakeAgentStdin())  # type: ignore[arg-type]
    assert forwarded == [{"jsonrpc": "2.0", "method": "x"}]
    error = {"code": -32700, "message": "Parse error"}
    assert socket.sent == [{"jsonrpc": "2.0", "id": None, "error": error}] * 3


def test_decode_object_replaces_lone_surrogates_and_preserves_emoji() -> None:
    """Lone UTF-16 surrogates from JS slices become U+FFFD instead of dropping the frame (#32)."""
    raw = r'{"title": "Fix \ud83d and \ud83d\ude00", "nested": ["\ude00"], "k\ud83d": 1}'
    parsed = decode_object(raw)
    assert parsed == {"title": "Fix \ufffd and \U0001f600", "nested": ["\ufffd"], "k\ufffd": 1}
    assert decode_object(raw.encode()) == parsed
    # Non-standard JSON constants stay rejected.
    assert decode_object('{"x": NaN}') is None
    assert decode_object('{"x": Infinity}') is None


@pytest.mark.parametrize("text", ["1", r'"\ud83d"'])
@pytest.mark.parametrize("depth", [300, 5000])
def test_decode_object_refuses_deep_nesting(depth: int, text: str) -> None:
    """It can't be written again, and must not end the connection with a RecursionError."""
    assert decode_object('{"a":' * depth + text + "}" * depth) is None


def test_decode_object_leaves_escaped_backslashes() -> None:
    assert decode_object(r'{"a": "\\ud83d", "b": "\ud83d"}') == {"a": "\\ud83d", "b": "\ufffd"}


async def test_connection_delivers_response_with_lone_surrogate() -> None:
    """Connection does not drop a JSON-RPC response containing a lone surrogate (#32)."""
    from aclientp.connection import Connection

    send_in, recv_in = anyio.create_memory_object_stream[bytes](16)
    send_out, recv_out = anyio.create_memory_object_stream[bytes](16)

    async def noop(method: str, params: Any, is_notification: bool) -> Any:
        return {}

    conn = Connection(noop, send_out, recv_in)
    try:
        async with asyncio.timeout(TIMEOUT):
            req_task = asyncio.create_task(conn.send_request("_title", {}))
            raw_req = await recv_out.receive()
            req = anyenv.load_json(raw_req, return_type=dict)
            frame = f'{{"jsonrpc":"2.0","id":{req["id"]},"result":{{"title":"Fix \\ud83d"}}}}\n'
            await send_in.send(frame.encode())
            result = await req_task
        assert result == {"title": "Fix \ufffd"}
    finally:
        await conn.close()
        await send_in.aclose()
        await recv_out.aclose()


def test_line_buffer() -> None:
    buffer = LineBuffer()
    fed = [buffer.feed(chunk) for chunk in (b"a", b"b\nc", b"", b"\n\nd\ne", b"f")]
    assert fed == [[], [b"ab"], [], [b"c", b"", b"d"], []]
    assert buffer.rest() == b"ef"


class _Chunk(bytes):
    """Part of a frame: must be kept as it is until the frame is complete."""

    __slots__ = ()

    def __radd__(self, other: bytes) -> bytes:
        raise AssertionError("Copied the frame's beginning for one more chunk")


async def test_large_messages_are_joined_once() -> None:
    """Else the time for a message grows with the square of its size."""
    chunks = [_Chunk(part) for part in (b'{"id": ', b"1, ", b'"result"', b": {}}\n")]
    received: list[Any] = []

    class Peer:
        closed = False

        async def send(self, message: Any) -> None:
            received.append(message if isinstance(message, dict) else anyenv.load_json(message))

    class AgentStdout:
        async def receive(self, max_bytes: int = 65536) -> bytes:
            return next(parts, b"")

    writers = [
        _AgentOutput(received.append, _Backlog(10_000, 1), lambda: None),
        _FrameWriter(Peer()),  # ty: ignore[invalid-argument-type]
        _PostWriter(Peer()),  # ty: ignore[invalid-argument-type]
    ]
    for writer in writers:
        for chunk in chunks:
            await writer.send(chunk)
    parts = iter(chunks)
    received += [msg async for msg in _iter_agent_messages(AgentStdout())]  # ty: ignore[invalid-argument-type]
    assert received == [{"id": 1, "result": {}}] * 4
