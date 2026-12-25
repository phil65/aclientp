"""WebSocket server that bridges to a stdio ACP agent.

Spawns one stdio-based ACP agent subprocess per WebSocket connection, allowing
multiple clients and reconnects without sharing agent state.

Usage:
    python -m aclientp.bridge.ws_server "uv run agentpool serve-acp" --port 8765
"""

import asyncio
import contextlib
from dataclasses import dataclass, field
import logging
from typing import TYPE_CHECKING, Any

import anyenv
import anyio
import websockets

from aclientp._json import decode_object
from aclientp.server_auth import check_exposure
from aclientp.transports import spawn_stdio_transport, websocket_handshake_guard
from aclientp.ws_transport import MAX_MESSAGE_BYTES


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping
    from pathlib import Path

    from anyio.abc import ByteReceiveStream, ByteSendStream
    from websockets.asyncio.server import ServerConnection

    from aclientp.server_auth import HandshakeAuthenticate

logger = logging.getLogger(__name__)


async def _iter_agent_messages(reader: ByteReceiveStream) -> AsyncGenerator[dict[str, Any]]:
    """Yield JSON-RPC objects from an agent's stdout, skipping blank/non-object lines."""
    buffer = b""
    while True:
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            if not line.strip():
                continue
            if (message := decode_object(line)) is not None:
                yield message
            else:
                logger.warning("Dropping non-JSON-object agent output: %.200r", line)
        try:
            chunk = await reader.receive(65536)
        except Exception:  # noqa: BLE001
            break
        if not chunk:
            break
        buffer += chunk
    if buffer.strip():
        if (message := decode_object(buffer)) is not None:
            yield message
        else:
            logger.warning("Dropping non-JSON-object agent output: %.200r", buffer)


async def _forward_agent_to_ws(reader: ByteReceiveStream, websocket: ServerConnection) -> None:
    """Forward JSON-RPC objects from an agent's stdout to its WebSocket client."""
    async for message in _iter_agent_messages(reader):
        try:
            await websocket.send(anyenv.dump_json(message))
            logger.debug("Agent → WebSocket: %s", message.get("method", message.get("id")))
        except websockets.exceptions.ConnectionClosed:
            logger.debug("WebSocket closed while forwarding agent message")
            return
        except Exception:
            logger.exception("Error forwarding agent → WebSocket")
            return
    logger.info("Agent stdout closed")
    with contextlib.suppress(Exception):
        await websocket.close()


async def _forward_ws_to_agent(websocket: ServerConnection, writer: ByteSendStream) -> None:
    """Forward JSON-RPC objects from a WebSocket client to its agent's stdin."""
    try:
        async for raw_message in websocket:
            if (message := decode_object(raw_message)) is None:
                logger.warning("Invalid JSON-RPC message from WebSocket: %.200r", raw_message)
                error = {"code": -32700, "message": "Parse error"}
                error_response = {"jsonrpc": "2.0", "id": None, "error": error}
                await websocket.send(anyenv.dump_json(error_response))
                continue
            logger.debug("WebSocket → Agent: %s", message.get("method", message.get("id")))
            data = anyenv.dump_json(message) + "\n"
            await writer.send(data.encode())
    except (
        websockets.exceptions.ConnectionClosed,
        anyio.BrokenResourceError,
        anyio.ClosedResourceError,
    ):
        logger.info("WebSocket client disconnected")


@dataclass(kw_only=True)
class ACPWebSocketServer:
    """WebSocket server that bridges each client to its own stdio ACP agent subprocess."""

    command: str
    """command to spawn the ACP agent."""

    args: list[str] = field(default_factory=list)
    """arguments for the command."""

    host: str = "localhost"
    """host to bind the WebSocket server to."""

    port: int = 8765
    """port for the WebSocket server."""

    env: Mapping[str, str | None] | None = None
    """environment variables for the subprocess."""

    inherit_defaults: bool = True
    """Start from ``default_environment()``; pass ``False`` with a complete ``env``."""

    cwd: str | Path | None = None
    """working directory for the subprocess."""

    authenticate: HandshakeAuthenticate | None = None
    """Identifies clients from the upgrade request (None: 401). Required off loopback."""

    allow_origins: list[str] = field(default_factory=list)
    """Browser origins allowed to connect; other ``Origin`` headers get 403."""

    allow_unauthenticated: bool = False
    """Serve without ``authenticate`` off loopback anyway (e.g. behind a proxy)."""

    def __post_init__(self) -> None:
        self._shutdown = asyncio.Event()

    async def _serve_connection(
        self,
        websocket: ServerConnection,
        reader: ByteReceiveStream,
        writer: ByteSendStream,
    ) -> None:
        """Relay messages between one WebSocket client and its agent streams."""
        async with anyio.create_task_group() as tg:

            async def run_agent_to_ws() -> None:
                await _forward_agent_to_ws(reader, websocket)
                tg.cancel_scope.cancel()

            async def run_ws_to_agent() -> None:
                await _forward_ws_to_agent(websocket, writer)
                tg.cancel_scope.cancel()

            tg.start_soon(run_agent_to_ws)
            tg.start_soon(run_ws_to_agent)

    async def _handle_client(self, websocket: ServerConnection) -> None:
        """Handle a WebSocket client connection with a dedicated agent subprocess."""
        cmd_str = f"{self.command} {' '.join(self.args)}".strip()
        logger.info("WebSocket client connected; starting ACP agent: %s", cmd_str)
        spawn = spawn_stdio_transport(
            self.command,
            *self.args,
            env=self.env,
            cwd=self.cwd,
            inherit_defaults=self.inherit_defaults,
        )
        async with spawn as (reader, writer, _process):
            await self._serve_connection(websocket, reader, writer)

    async def serve(self) -> None:
        """Start the WebSocket server."""
        check_exposure(
            self.host,
            authenticated=self.authenticate is not None,
            allow_unauthenticated=self.allow_unauthenticated,
            what="the ACP WebSocket bridge",
        )
        guard = websocket_handshake_guard(self.authenticate, self.allow_origins)
        try:
            async with websockets.serve(
                self._handle_client,
                self.host,
                self.port,
                process_request=guard,
                max_size=MAX_MESSAGE_BYTES,
            ):
                url = f"ws://{self.host}:{self.port}"
                logger.info("ACP Bridge serving %s %s at %s", self.command, self.args, url)
                await self._shutdown.wait()
        finally:
            self._shutdown.set()
