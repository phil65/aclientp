"""**UNSTABLE**: serve a FastMCP server over MCP-over-ACP.

:class:`FastMCPHandler` adapts a ``fastmcp.FastMCP`` server (or the MCP SDK's own
``MCPServer``) into an :data:`~aclientp.mcp_over_acp.McpRequestHandler` for
:meth:`McpOverAcpProvider.register_server
<aclientp.mcp_over_acp.McpOverAcpProvider.register_server>`::

    from fastmcp import FastMCP
    from aclientp.mcp_fastmcp import fastmcp_handler

    server = FastMCP("project-tools")

    @server.tool
    def echo(message: str) -> str:
        return message

    async with fastmcp_handler(server) as handler:
        tools = provider.register_server(conn, name="project-tools", handler=handler)

Each ``mcp/message`` request is served through the server's own MCP 2026-07-28 request
pipeline: FastMCP's in-memory transport runs the server (its lifespan included) over a
pair of memory streams, and every request is written to it as the JSON-RPC request the
caller sent, with its per-request ``_meta`` envelope. So discovery, tools, resources,
prompts, progress notifications, ``subscriptions/listen`` (list-changed and resource
update events) and cancellation behave as they do over FastMCP's other transports.

Inside a tool, :func:`current_mcp_operation` returns the :class:`McpOperation` being
served, with the ACP ``session_id`` and ``tool_call_id`` the caller named. A tool cannot
reject a request for its session (FastMCP turns what a tool raises into a tool error
result): decide that in the registration's ``admit`` check, which runs first.

Needs the ``fastmcp`` extra (``pip install aclientp[fastmcp]``).

Mirrors ``fromMcpServer`` of the pinned TypeScript SDK (``src/mcp/mcp-server.ts``), which
drives the MCP TypeScript SDK's request pipeline the same way.
"""

import asyncio
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
import itertools
from typing import TYPE_CHECKING, Any, Self, cast

import structlog

from aclientp.exceptions import RequestError
from aclientp.mcp_over_acp import McpBindingErrorCode, McpOperation, McpOutcome


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastmcp import FastMCP
    from mcp.server.mcpserver import MCPServer
    from mcp.shared._stream_protocols import ReadStream, WriteStream
    from mcp.shared.message import SessionMessage


logger = structlog.get_logger(__name__)

SUBSCRIPTION_ID_META_KEY = "io.modelcontextprotocol/subscriptionId"
"""Inner MCP ``_meta`` key tagging the frames of a ``subscriptions/listen`` stream."""

_current_operation: ContextVar[McpOperation | None] = ContextVar(
    "aclientp_mcp_operation", default=None
)


def current_mcp_operation() -> McpOperation | None:
    """The MCP-over-ACP request a FastMCP tool (or resource, prompt) is serving.

    ``None`` outside a request served by :class:`FastMCPHandler`. Read
    :attr:`~aclientp.mcp_over_acp.McpOperation.session_id` and
    :attr:`~aclientp.mcp_over_acp.McpOperation.tool_call_id` from it.
    """
    return _current_operation.get()


@dataclass(frozen=True, slots=True)
class _Notification:
    method: str
    params: dict[str, Any] | None


class _Stopped:
    """Queued for a request the stopped server will never answer."""


@dataclass(slots=True)
class _Pending:
    operation: McpOperation
    events: asyncio.Queue[_Notification | McpOutcome | _Stopped] = field(
        default_factory=asyncio.Queue
    )


class _Pipe:
    """Stands in for FastMCP's client session: hands out the raw client streams."""

    def __init__(
        self,
        read_stream: ReadStream[SessionMessage | Exception],
        write_stream: WriteStream[SessionMessage],
        **_: Any,
    ) -> None:
        self.read_stream = read_stream
        self.write_stream = write_stream

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        pass


class FastMCPHandler:
    """Serves a FastMCP server's MCP requests for :class:`McpOverAcpProvider`.

    Pass the handler itself as a registration's ``handler``. It starts the server (and
    its lifespan) on the first request, or on :meth:`start` / ``async with``, and stops
    it on :meth:`aclose`. One handler can serve several registrations and connections.
    """

    def __init__(self, server: FastMCP[Any] | MCPServer) -> None:
        """Adapt ``server``; nothing runs until the first request or :meth:`start`."""
        self.server = server
        self._runner: asyncio.Task[None] | None = None
        self._write: WriteStream[SessionMessage] | None = None
        self._ready: asyncio.Future[None] | None = None
        """Done once the server runs, or failed to start."""
        self._pending: dict[str | int, _Pending] = {}
        self._fallback_ids = itertools.count(1)
        self._background: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        """Start the server and its lifespan, unless already running.

        Raises:
            RuntimeError: The handler was closed, or the server stopped.
            Exception: The server's lifespan failed to start.
        """
        if self._runner is None:
            self._ready = asyncio.get_running_loop().create_future()
            # A fresh context: a lazy start must not carry the first request's contextvars
            # (log bindings, spans, the current operation) into the long-lived server task
            self._runner = asyncio.create_task(
                self._serve(self._ready), name="aclientp-fastmcp", context=Context()
            )
            # A failed start is reported through `ready`; mark the errors retrieved
            self._runner.add_done_callback(lambda task: task.cancelled() or task.exception())
            self._ready.add_done_callback(lambda ready: ready.exception())
        elif self._runner.done():
            msg = "FastMCP handler is closed"
            raise RuntimeError(msg)
        assert self._ready is not None
        # Shielded: a cancelled request must not stop the start others wait for too
        await asyncio.shield(self._ready)

    async def aclose(self) -> None:
        """Stop the server; requests still waiting fail with ``-32603``."""
        # A closed handler stays closed: its finished runner makes `start` refuse
        if (runner := self._runner) is None:
            return
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)

    async def __aenter__(self) -> Self:
        try:
            await self.start()
        except asyncio.CancelledError:  # Python does not call __aexit__ then
            await self.aclose()
            raise
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def __call__(self, operation: McpOperation) -> McpOutcome:
        """Serve one MCP-over-ACP request through the server's request pipeline."""
        from mcp.shared.message import SessionMessage
        from mcp.types import JSONRPCRequest

        await self.start()
        write = self._write
        if write is None or self._runner is None or self._runner.done():
            raise RequestError(McpBindingErrorCode.INTERNAL_ERROR, "FastMCP server is not running")
        # The caller's ID is the inner JSON-RPC ID (as over HTTP), unless another
        # registration served by this handler has the same one in flight.
        rpc_id: str | int = operation.request_id
        if rpc_id in self._pending:
            rpc_id = f"{operation.request_id}#{next(self._fallback_ids)}"
        pending = self._pending[rpc_id] = _Pending(operation)
        request = JSONRPCRequest(
            jsonrpc="2.0", id=rpc_id, method=operation.method, params=operation.params
        )
        try:
            # The server runs the request in the context captured here
            token = _current_operation.set(operation)
            try:
                await write.send(SessionMessage(request))
            finally:
                _current_operation.reset(token)
            while True:
                event = await pending.events.get()
                if isinstance(event, _Stopped):
                    raise RequestError(McpBindingErrorCode.INTERNAL_ERROR, "FastMCP server stopped")
                if isinstance(event, McpOutcome):
                    return event
                params = event.params
                if rpc_id != operation.request_id:
                    params = _restore_subscription_id(params, rpc_id, operation.request_id)
                await operation.notify(event.method, params)
        except asyncio.CancelledError:
            # The server stops the request's work; it sends no response for it
            self._spawn(self._send_cancel(rpc_id))
            raise
        finally:
            self._pending.pop(rpc_id, None)

    async def _serve(self, ready: asyncio.Future[None]) -> None:
        from fastmcp.client.transports import FastMCPTransport
        from fastmcp.client.transports.base import TransportOptions

        transport = FastMCPTransport(self.server)
        options = TransportOptions(session_class=cast("Any", _Pipe))
        try:
            async with transport.connect_session(transport_options=options) as session:
                pipe = cast("_Pipe", session)
                self._write = pipe.write_stream
                ready.set_result(None)
                await self._read(pipe.read_stream)
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else RuntimeError(str(exc)))
            raise
        finally:
            self._write = None
            for pending in self._pending.values():
                pending.events.put_nowait(_Stopped())

    async def _read(self, stream: ReadStream[SessionMessage | Exception]) -> None:
        from mcp.shared.message import ServerMessageMetadata, SessionMessage
        from mcp.types import (
            JSONRPCError,
            JSONRPCNotification,
            JSONRPCRequest,
            JSONRPCResponse,
        )

        async for item in _iterate(stream):
            if isinstance(item, Exception):
                logger.warning("FastMCP server stream error", error=str(item))
                continue
            message = item.message
            if isinstance(message, JSONRPCResponse | JSONRPCError):
                pending = self._pending.get(message.id) if message.id is not None else None
                if pending is None:
                    logger.debug("Dropped FastMCP response without request", id=message.id)
                    continue
                if isinstance(message, JSONRPCResponse):
                    outcome = McpOutcome(result=message.result)
                else:
                    outcome = McpOutcome(error=message.error.model_dump(exclude_none=True))
                pending.events.put_nowait(outcome)
            elif isinstance(message, JSONRPCNotification):
                metadata = item.metadata
                related = (
                    metadata.related_request_id
                    if isinstance(metadata, ServerMessageMetadata)
                    else None
                )
                pending = self._pending.get(related) if related is not None else None
                if pending is None:
                    # MCP 2026-07-28 has no session: events reach callers only
                    # through their `subscriptions/listen` requests.
                    logger.debug("Dropped unrelated FastMCP notification", method=message.method)
                    continue
                pending.events.put_nowait(_Notification(message.method, message.params))
            elif isinstance(message, JSONRPCRequest):
                # MCP 2026-07-28 has no server-to-client requests
                error = JSONRPCError.model_validate({
                    "jsonrpc": "2.0",
                    "id": message.id,
                    "error": {"code": -32601, "message": f"Method not found: {message.method}"},
                })
                await self._write_message(SessionMessage(error))

    async def _write_message(self, message: SessionMessage) -> None:
        if (write := self._write) is not None:
            try:
                await write.send(message)
            except Exception:  # noqa: BLE001
                logger.debug("Could not write to the FastMCP server")

    async def _send_cancel(self, rpc_id: str | int) -> None:
        from mcp.shared.message import SessionMessage
        from mcp.types import JSONRPCNotification

        notification = JSONRPCNotification(
            jsonrpc="2.0", method="notifications/cancelled", params={"requestId": rpc_id}
        )
        await self._write_message(SessionMessage(notification))

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)


async def _iterate(
    stream: ReadStream[SessionMessage | Exception],
) -> AsyncIterator[SessionMessage | Exception]:
    import anyio

    try:
        async for item in stream:
            yield item
    except anyio.ClosedResourceError, anyio.EndOfStream:
        return


def _restore_subscription_id(
    params: dict[str, Any] | None, rpc_id: str | int, request_id: str
) -> dict[str, Any] | None:
    """Tag a forwarded frame with the caller's request ID instead of the inner one."""
    if params is None or not isinstance(meta := params.get("_meta"), dict):
        return params
    if meta.get(SUBSCRIPTION_ID_META_KEY) != rpc_id:
        return params
    return {**params, "_meta": {**meta, SUBSCRIPTION_ID_META_KEY: request_id}}


def fastmcp_handler(server: FastMCP[Any] | MCPServer) -> FastMCPHandler:
    """Adapt a FastMCP server into an MCP-over-ACP request handler.

    Shorthand for :class:`FastMCPHandler`; use it with ``async with`` (or call
    :meth:`FastMCPHandler.aclose`) to stop the server again.
    """
    return FastMCPHandler(server)
