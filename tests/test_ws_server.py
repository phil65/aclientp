"""Tests for ACPWebSocketServer framing, reconnect, and lifecycle."""

import asyncio

import anyenv
import anyio
from anyio.abc import ByteReceiveStream
import pytest
import websockets.exceptions

from aclientp.bridge.ws_server import (
    ACPWebSocketServer,
    _forward_agent_to_ws,
    _iter_agent_messages,
)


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
    stream = _ChunkStream([b'\n{"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n'])
    msg = await asyncio.wait_for(anext(_iter_agent_messages(stream)), TIMEOUT)
    assert msg == {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}


async def test_forwarder_closes_only_its_websocket_on_agent_eof() -> None:
    stream = _ChunkStream([])
    ws = _FakeWebSocket()
    forward = asyncio.create_task(_forward_agent_to_ws(stream, ws))  # type: ignore[arg-type]

    await stream.push(b'{"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n')
    await asyncio.sleep(0.05)
    assert len(ws.sent) == 1
    assert anyenv.load_json(ws.sent[0]) == {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}

    # Agent EOF closes its WebSocket cleanly.
    await stream.push(None)
    await asyncio.wait_for(forward, TIMEOUT)
    assert ws.closed


async def test_forwarder_stops_when_websocket_closed() -> None:
    stream = _ChunkStream([b'{"jsonrpc":"2.0","id":1,"result":{}}\n'])
    ws = _FakeWebSocket(fail_send=True)
    await asyncio.wait_for(_forward_agent_to_ws(stream, ws), TIMEOUT)  # type: ignore[arg-type]
    assert ws.sent == []


async def test_ws_transport_drops_a_frame_that_is_not_utf8() -> None:
    from aclientp.ws_transport import _FrameWriter

    sent: list[str] = []

    class FakeSocket:
        async def send(self, text: str) -> None:
            sent.append(text)

    writer = _FrameWriter(FakeSocket())  # ty: ignore[invalid-argument-type]
    await writer.send(b'\xff\xfe{"bad": 1}\n{"ok": 1}\n')

    assert sent == ['{"ok": 1}']


async def test_ws_bridge_spawns_isolated_agent_per_connection() -> None:
    """Each WebSocket client gets its own agent subprocess (#33)."""
    import contextlib
    import socket
    import sys

    import websockets

    agent_script = """
import json, os, sys
initialized = False
for line in sys.stdin:
    m = json.loads(line)
    if m["method"] == "initialize":
        if initialized:
            err = {"code": -32600, "message": "Invalid request", "data": {"details": "repeated"}}
            print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "error": err}), flush=True)
        else:
            initialized = True
            res = {"pid": os.getpid()}
            print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": res}), flush=True)
    elif m["method"] == "exit":
        sys.exit(0)
"""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    bridge = ACPWebSocketServer(
        command=sys.executable,
        args=["-c", agent_script],
        host="127.0.0.1",
        port=port,
    )
    server_task = asyncio.create_task(bridge.serve())
    url = f"ws://127.0.0.1:{port}"
    try:
        async with asyncio.timeout(10):
            while True:
                try:
                    ws1 = await websockets.connect(url)
                    break
                except OSError:
                    await asyncio.sleep(0.05)

            # Two concurrent clients must both stay open with distinct agent PIDs.
            async with ws1:
                await ws1.send(
                    anyenv.dump_json({"jsonrpc": "2.0", "id": 0, "method": "initialize"})
                )
                r1 = anyenv.load_json(await ws1.recv(), return_type=dict)
                assert "result" in r1

                async with websockets.connect(url) as ws2:
                    await ws2.send(
                        anyenv.dump_json({"jsonrpc": "2.0", "id": 0, "method": "initialize"})
                    )
                    r2 = anyenv.load_json(await ws2.recv(), return_type=dict)
                    assert "result" in r2
                    assert r1["result"]["pid"] != r2["result"]["pid"]

                    # Exiting ws2's agent closes only ws2, not ws1 or the server.
                    await ws2.send(anyenv.dump_json({"jsonrpc": "2.0", "id": 1, "method": "exit"}))
                    with contextlib.suppress(websockets.exceptions.ConnectionClosed):
                        await ws2.recv()

                # A third client can still connect and initialize cleanly.
                async with websockets.connect(url) as ws3:
                    await ws3.send(
                        anyenv.dump_json({"jsonrpc": "2.0", "id": 0, "method": "initialize"})
                    )
                    r3 = anyenv.load_json(await ws3.recv(), return_type=dict)
                    assert "result" in r3
                    assert r3["result"]["pid"] not in {r1["result"]["pid"], r2["result"]["pid"]}
    finally:
        server_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await server_task


@pytest.mark.parametrize("transport", ["http", "ws"])
async def test_bridge_cli_forwards_user_env_and_drops_bridge_token(transport: str) -> None:
    """aclientp-bridge forwards user env vars and strips ACP_BRIDGE_TOKEN (#35)."""
    import os
    import socket
    import subprocess
    import sys

    from aclientp import connect_remote_transport

    agent_script = """
import json, os, sys
for line in sys.stdin:
    m = json.loads(line)
    names = ("ANTHROPIC_API_KEY", "HTTPS_PROXY", "XDG_CONFIG_HOME", "ACP_BRIDGE_TOKEN")
    res = {n: os.environ.get(n) for n in names}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": res}), flush=True)
"""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    env = {
        **os.environ,
        "ANTHROPIC_API_KEY": "sk-test",
        "HTTPS_PROXY": "http://proxy.invalid:3128",
        "XDG_CONFIG_HOME": "/tmp/xdg-test",
        "ACP_BRIDGE_TOKEN": "bridge-secret",
        "NO_PROXY": "127.0.0.1",
        "PYTHONIOENCODING": "cp1252",  # as on Windows when the output isn't a console
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "aclientp.bridge",
            "-t",
            transport,
            "-p",
            str(port),
            "--",
            sys.executable,
            "-c",
            agent_script,
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/acp" if transport == "http" else f"ws://127.0.0.1:{port}"
    headers = {"Authorization": "Bearer bridge-secret"}
    try:
        async with asyncio.timeout(15):
            # Wait until server starts listening.
            while True:
                assert proc.poll() is None, "the bridge has ended"
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    await asyncio.sleep(0.05)
            async with connect_remote_transport(url, headers=headers) as (reader, writer):
                await writer.send(b'{"jsonrpc":"2.0","id":0,"method":"initialize","params":{}}\n')
                raw = await reader.receive()
                reply = anyenv.load_json(raw, return_type=dict)
        assert reply["result"] == {
            "ANTHROPIC_API_KEY": "sk-test",
            "HTTPS_PROXY": "http://proxy.invalid:3128",
            "XDG_CONFIG_HOME": "/tmp/xdg-test",
            "ACP_BRIDGE_TOKEN": None,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
