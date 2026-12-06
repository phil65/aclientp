"""Tests for ACPWebSocketServer framing, reconnect, and lifecycle."""

import asyncio

import anyenv
import anyio
from anyio.abc import ByteReceiveStream
import websockets.exceptions

from aclientp.bridge.ws_server import ACPWebSocketServer


TIMEOUT = 5


class _ChunkStream(ByteReceiveStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        for chunk in chunks:
            self._queue.put_nowait(chunk)

    async def push(self, chunk: bytes | None) -> None:
        await self._queue.put(chunk)

    async def receive(self, max_bytes: int = 65536) -> bytes:
        chunk = await self._queue.get()
        if chunk is None:
            raise anyio.EndOfStream
        return chunk

    async def aclose(self) -> None:
        pass


class _FakeWebSocket:
    def __init__(self, *, fail_send: bool = False) -> None:
        self.fail_send = fail_send
        self.sent: list[str] = []
        self.closed = False
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, data: str) -> None:
        if self.fail_send:
            raise websockets.exceptions.ConnectionClosed(None, None)
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True
        await self._incoming.put(None)

    def __aiter__(self) -> _FakeWebSocket:
        return self

    async def __anext__(self) -> str:
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


async def test_blank_line_before_message_in_same_chunk_does_not_stall() -> None:
    server = ACPWebSocketServer(command="echo")
    server._reader = _ChunkStream([b'\n{"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n'])
    msg = await asyncio.wait_for(server._read_jsonrpc_message(), TIMEOUT)
    assert msg == {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}


async def test_forwarder_survives_client_disconnect_and_signals_shutdown_on_eof() -> None:
    server = ACPWebSocketServer(command="echo")
    stream = _ChunkStream([])
    server._reader = stream
    ws1 = _FakeWebSocket(fail_send=True)
    ws2 = _FakeWebSocket()
    server._websocket = ws1  # type: ignore[assignment]

    forward = asyncio.create_task(server._agent_to_websocket())
    # Message 1 hits ConnectionClosed on ws1; forwarder must stay alive.
    await stream.push(b'{"jsonrpc":"2.0","id":1,"result":{}}\n')
    await asyncio.sleep(0.05)
    assert not forward.done()

    # Client 2 connects and receives message 2.
    server._websocket = ws2  # type: ignore[assignment]
    await stream.push(b'{"jsonrpc":"2.0","id":2,"result":{"ok":true}}\n')
    await asyncio.sleep(0.05)
    assert len(ws2.sent) == 1
    assert anyenv.load_json(ws2.sent[0]) == {"jsonrpc": "2.0", "id": 2, "result": {"ok": True}}

    # Agent EOF closes the active socket and sets shutdown.
    await stream.push(None)
    await asyncio.wait_for(forward, TIMEOUT)
    assert server._shutdown.is_set()
    assert ws2.closed


async def test_reconnecting_client_not_cleared_by_previous_disconnect() -> None:
    server = ACPWebSocketServer(command="echo")
    ws1 = _FakeWebSocket()
    ws2 = _FakeWebSocket()

    t1 = asyncio.create_task(server._handle_client(ws1))  # type: ignore[arg-type]
    await asyncio.sleep(0.02)
    assert server._websocket is ws1

    t2 = asyncio.create_task(server._handle_client(ws2))  # type: ignore[arg-type]
    await asyncio.wait_for(t1, TIMEOUT)
    assert ws1.closed
    assert server._websocket is ws2

    await ws2.close()
    await asyncio.wait_for(t2, TIMEOUT)
    assert server._websocket is None


async def test_ws_transport_drops_a_frame_that_is_not_utf8() -> None:
    from aclientp.ws_transport import _FrameWriter

    sent: list[str] = []

    class FakeSocket:
        async def send(self, text: str) -> None:
            sent.append(text)

    writer = _FrameWriter(FakeSocket())  # ty: ignore[invalid-argument-type]
    await writer.send(b'\xff\xfe{"bad": 1}\n{"ok": 1}\n')

    assert sent == ['{"ok": 1}']
