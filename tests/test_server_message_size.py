"""The WebSocket servers accept messages as large as the client's transport does."""

import asyncio
import contextlib
import socket
import sys
from typing import TYPE_CHECKING, Any

import anyenv
import pytest

from aclientp.agent.protocol import Agent
from aclientp.bridge.ws_server import ACPWebSocketServer
from aclientp.schema import InitializeRequest, InitializeResponse
from aclientp.transports import HttpTransport, WebSocketTransport, serve


if TYPE_CHECKING:
    from collections.abc import Coroutine


TIMEOUT = 20

STDIO_AGENT = """
import json, sys

for line in sys.stdin:
    answer = {"jsonrpc": "2.0", "id": json.loads(line)["id"], "result": {"protocolVersion": 1}}
    print(json.dumps(answer), flush=True)
"""


class InitializeAgent(Agent):
    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        return InitializeResponse(protocol_version=1)


def _server(kind: str, port: int) -> Coroutine[Any, Any, None]:
    match kind:
        case "websocket":
            return serve(InitializeAgent(), WebSocketTransport(host="127.0.0.1", port=port))  # type: ignore[abstract]
        case "http":
            return serve(InitializeAgent(), HttpTransport(host="127.0.0.1", port=port))  # type: ignore[abstract]
        case _:
            args = ["-c", STDIO_AGENT]
            bridge = ACPWebSocketServer(
                command=sys.executable, args=args, host="127.0.0.1", port=port
            )
            return bridge.serve()


# Above the default limits: 1 MiB of `websockets`, 16 MiB of uvicorn
@pytest.mark.parametrize(("kind", "size"), [("websocket", 2), ("http", 17), ("bridge", 2)])
async def test_server_accepts_large_messages(kind: str, size: int) -> None:
    import websockets

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": 1, "_meta": {"data": "x" * (size << 20)}},
    }
    server = asyncio.create_task(_server(kind, port))
    try:
        async with asyncio.timeout(TIMEOUT):
            while True:
                try:
                    socket_ = await websockets.connect(f"ws://127.0.0.1:{port}/acp")
                    break
                except OSError:
                    await asyncio.sleep(0.05)
            async with socket_:
                await socket_.send(anyenv.dump_json(message))
                answer = anyenv.load_json(await socket_.recv(), return_type=dict)
    finally:
        server.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await server
    assert answer["result"]["protocolVersion"] == 1
