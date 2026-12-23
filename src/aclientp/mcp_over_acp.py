"""**UNSTABLE**: MCP-over-ACP: serve and call MCP servers over the ACP connection.

An ACP component (usually the client) declares an MCP server with ``"type": "acp"`` in a
session's ``mcpServers``; the other side (usually the agent) then sends independent MCP
2026-07-28 requests to its ``serverId`` as ``mcp/message`` requests. Request-scoped MCP
notifications travel back as ``mcp/message`` notifications, cancellation is ACP's
``$/cancel_request``. There is no MCP initialization handshake or MCP session.

- :class:`McpOverAcpProvider` hosts MCP servers on a connection and answers ``mcp/message``
  requests for them. A server's ``admit`` check decides, before its handler runs, which
  requests it serves (for example only requests that name an ACP session).
- :class:`McpOverAcpCaller` sends MCP requests to declared servers and routes the
  request-scoped notifications to the request that owns them.

Both work for ACP v1 and v2 alike (the binding is the same JSON on both): pass the side
connection (anything with a ``connection`` property) or the
:class:`~aclientp.connection.Connection` itself. Wire them up in the side's
``mcp_message`` / ``mcp_notification`` handlers::

    provider = McpOverAcpProvider()

    class MyClient(Client):  # v1; a v2 client returns `.to_v2()`
        def __init__(self, conn: ClientSideConnection) -> None:
            self.conn = conn

        async def mcp_message(self, params: MessageMcpRequest) -> MessageMcpResponse:
            return (await provider.handle_request(self.conn, params)).to_v1()

Spec: the MCP-over-ACP RFD (``docs/rfds/mcp-over-acp.mdx`` of agent-client-protocol).
Mirrors ``McpOverAcpProvider`` / ``McpOverAcpCaller`` of the pinned TypeScript SDK
(``src/mcp/core.ts``, ``schema/references.toml``), including its ``admit`` check.
"""

import asyncio
from dataclasses import dataclass, field
from enum import IntEnum
import inspect
from typing import TYPE_CHECKING, Any, Never, Protocol, Self, cast
import uuid
import weakref

import structlog

from aclientp.exceptions import RequestError


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from aclientp.connection import Connection
    from aclientp.schema import AcpMcpServer, MessageMcpResponse as V1MessageMcpResponse
    from aclientp.schema.v2 import (
        McpServerAcp,
        MessageMcpError as V2MessageMcpError,
        MessageMcpResult as V2MessageMcpResult,
    )


logger = structlog.get_logger(__name__)

MCP_MESSAGE_METHOD = "mcp/message"
"""ACP method carrying MCP requests and request-scoped notifications."""

MCP_PROTOCOL_VERSION = "2026-07-28"
"""The only MCP revision this binding supports."""

MCP_META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
"""Inner MCP ``_meta`` key carrying the request's MCP protocol version."""

MCP_META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
"""Inner MCP ``_meta`` key carrying the caller's MCP client capabilities."""

MCP_META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
"""Inner MCP ``_meta`` key carrying the caller's MCP client info."""

DEFAULT_MAX_ACTIVE_REQUESTS = 64
"""Concurrently active requests per server, unless the registration says otherwise."""

_UNSUPPORTED_PROTOCOL_VERSION = -32022  # MCP's UnsupportedProtocolVersion
_SESSION_REQUIRED = (
    # Read by the agent, and through an HTTP bridge by a model that cannot add a
    # session: a statement, not an instruction (as in the TypeScript SDK).
    "this MCP server needs to know which ACP session the request is for, and the agent did not say"
)


class McpBindingErrorCode(IntEnum):
    """The outer ACP error codes an ``mcp/message`` request can fail with.

    These are general ACP codes, read together with the method that failed: the
    binding has none of its own. They are never inner MCP error codes; an inner MCP
    error travels inside a successful ACP response (:class:`McpOutcome`).
    """

    INVALID_PARAMS = -32602
    """Malformed envelope, a duplicate active ``(serverId, requestId)``, or a
    ``sessionId`` the provider rejects or needs and did not get."""
    REQUEST_CANCELLED = -32800
    """The ACP operation was cancelled."""
    OVERLOADED = -32004
    """The receiver reached a capacity limit (``max_active_requests``); a later attempt
    can succeed."""
    RESOURCE_NOT_FOUND = -32002
    """No registration is available for the requested server ID."""
    INTERNAL_ERROR = -32603
    """The backend or transport failed without a valid MCP outcome."""


class HasConnection(Protocol):
    """A side connection (v1 or v2, agent or client) exposing its JSON-RPC connection."""

    @property
    def connection(self) -> Connection: ...


type ConnectionLike = Connection | HasConnection
"""A :class:`~aclientp.connection.Connection` or a side connection wrapping one."""


def _connection_of(target: ConnectionLike) -> Connection:
    return cast("Connection", getattr(target, "connection", target))


# --- Outcomes and errors ------------------------------------------------------------


def _is_mcp_error(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(code := value.get("code"), int)
        and not isinstance(code, bool)
        and isinstance(value.get("message"), str)
    )


@dataclass(frozen=True, slots=True)
class McpOutcome:
    """The single inner MCP outcome of an ``mcp/message`` request: a result or an error.

    ``error`` set means an inner MCP error (an MCP code, never an ACP one); otherwise
    ``result`` is the inner MCP result, which may be ``None`` (JSON ``null``). Both are
    opaque JSON: unknown fields are kept as they are.
    """

    result: Any = None
    """The inner MCP result (any JSON value); ignored when ``error`` is set."""

    error: dict[str, Any] | None = None
    """The inner MCP error object: integer ``code``, string ``message``, optional ``data``."""

    meta: dict[str, Any] | None = None
    """ACP metadata of the carrier (its ``_meta``), separate from the inner MCP ``_meta``."""

    def __post_init__(self) -> None:
        if self.error is not None and not _is_mcp_error(self.error):
            msg = "an MCP error needs an integer `code` and a string `message`"
            raise ValueError(msg)

    @classmethod
    def failure(
        cls,
        code: int,
        message: str,
        *args: Any,
        meta: dict[str, Any] | None = None,
    ) -> McpOutcome:
        """An inner MCP error; pass ``data`` as third argument (``None`` is sent as ``null``)."""
        error: dict[str, Any] = {"code": code, "message": message}
        if args:
            (error["data"],) = args
        return cls(error=error, meta=meta)

    @property
    def is_error(self) -> bool:
        """Whether this is an inner MCP error."""
        return self.error is not None

    def to_wire(self) -> dict[str, Any]:
        """The carrier as JSON: exactly one of ``result`` and ``error``, plus ``_meta``."""
        carrier: dict[str, Any] = (
            {"error": self.error} if self.error is not None else {"result": self.result}
        )
        if self.meta is not None:
            carrier["_meta"] = self.meta
        return carrier

    def to_v1(self) -> V1MessageMcpResponse:
        """The ACP v1 response (``Client.mcp_message`` / ``Agent.mcp_message``)."""
        from aclientp.schema import MessageMcpResponse

        return MessageMcpResponse.model_validate(self.to_wire())

    def to_v2(self) -> V2MessageMcpResult | V2MessageMcpError:
        """The ACP v2 response (``mcp_message`` of a v2 client or agent)."""
        from aclientp.schema.v2 import MessageMcpError, MessageMcpResult

        if self.error is not None:
            return MessageMcpError.model_validate(self.to_wire())
        return MessageMcpResult.model_validate(self.to_wire())

    @classmethod
    def from_wire(cls, value: Any) -> McpOutcome | None:
        """Parse a received carrier; ``None`` if it is not one.

        ``result`` wins when both outcome keys are present; a ``_meta`` that is not an
        object is ignored.
        """
        if not isinstance(value, dict):
            return None
        meta = value.get("_meta")
        meta = meta if isinstance(meta, dict) else None
        if "result" in value:
            return cls(result=value["result"], meta=meta)
        if _is_mcp_error(error := value.get("error")):
            return cls(error=error, meta=meta)
        return None


class McpProtocolError(Exception):
    """An inner MCP protocol error raised by a server handler.

    It is answered in the outcome's ``error`` carrier, not as an outer ACP error.
    """

    def __init__(self, code: int, message: str, *args: Any) -> None:
        """Create the error; pass ``data`` as third argument."""
        super().__init__(message)
        self.code = code
        self.message = message
        self._data = args

    def to_outcome(self) -> McpOutcome:
        """This error as an inner MCP outcome."""
        return McpOutcome.failure(self.code, self.message, *self._data)


class McpSessionError(Exception):
    """Rejects an MCP-over-ACP request because of its ``sessionId``.

    The request has none and the server needs one, or the server's own check refuses
    the one it has. Raise it from a server's ``admit`` check (where
    :meth:`McpAdmission.require_session` and :meth:`McpAdmission.reject_session` raise
    it), or from a handler before it does any of the request's work. The caller gets an
    outer ``-32602`` with this message, not an inner MCP error.
    """


# --- Provider -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Envelope:
    server_id: str
    request_id: str
    method: str
    params: dict[str, Any] | None
    session_id: str | None
    tool_call_id: str | None
    meta: dict[str, Any] | None

    @classmethod
    def parse(cls, params: Any) -> _Envelope:
        """From a v1 or v2 ``MessageMcpRequest``/``MessageMcpNotification`` or its JSON."""
        if isinstance(params, dict):
            from aclientp.schema import MessageMcpRequest

            params = MessageMcpRequest.model_validate(params)
        inner = getattr(params, "params", None)
        session_id = getattr(params, "session_id", None)
        tool_call_id = getattr(params, "tool_call_id", None)
        meta = getattr(params, "field_meta", None)
        return cls(
            server_id=params.server_id,
            request_id=params.request_id,
            method=params.method,
            # v2 models use pydantic's MISSING for omitted fields
            params=inner if isinstance(inner, dict) else None,
            session_id=session_id if isinstance(session_id, str) else None,
            tool_call_id=tool_call_id if isinstance(tool_call_id, str) else None,
            meta=meta if isinstance(meta, dict) else None,
        )


@dataclass(slots=True, kw_only=True)
class McpAdmission:
    """One ``mcp/message`` request as a server's ``admit`` check sees it.

    The check runs before the handler and decides whether the request is served at all.
    """

    server_id: str
    """The declared server the request is addressed to."""
    request_id: str
    """The caller's logical MCP request ID."""
    method: str
    """Inner MCP method, such as ``tools/call`` or ``server/discover``."""
    params: dict[str, Any] | None
    """Inner MCP params; ``null`` and omission are both ``None``."""
    session_id: str | None
    """The ACP session whose work caused the request, if the caller named one.

    A statement by the caller, not a credential: before acting on a session by it, check
    that it is active on this connection (or an announced child of an active session),
    and that this server was declared to it or one of its ancestors."""
    tool_call_id: str | None
    """The tool call in that session the request is part of, if the caller named one."""

    @property
    def tool_name(self) -> str | None:
        """The tool a ``tools/call`` request names (``params.name``), else ``None``."""
        if self.method != "tools/call" or self.params is None:
            return None
        name = self.params.get("name")
        return name if isinstance(name, str) else None

    def require_session(self) -> str:
        """Return :attr:`session_id`; raise :class:`McpSessionError` if there is none."""
        if self.session_id is None:
            raise McpSessionError(_SESSION_REQUIRED)
        return self.session_id

    def reject_session(self, message: str | None = None) -> Never:
        """Reject the request for its session (or its lack of one).

        Without a message, the error names the rejected ``sessionId``, or says what
        :meth:`require_session` says when the request has none.
        """
        if message is None:
            message = (
                _SESSION_REQUIRED
                if self.session_id is None
                else f"this MCP server rejected sessionId {self.session_id!r}"
            )
        raise McpSessionError(message)


@dataclass(slots=True, kw_only=True)
class McpOperation:
    """One MCP request a server handler serves.

    The handler runs in a task of its own. It is cancelled (``asyncio.CancelledError``)
    when the caller cancels the request, the registration is disposed, or the ACP
    connection closes; the request is answered with ``-32800`` once it has finished.
    """

    server_id: str
    """The declared server receiving this request."""
    request_id: str
    """The caller's logical MCP request ID, also the inner JSON-RPC ID."""
    method: str
    """Inner MCP method, such as ``tools/call`` or ``server/discover``."""
    params: dict[str, Any] | None
    """Inner MCP params; ``null`` and omission are both ``None``."""
    protocol_version: str
    """MCP protocol version from the inner ``_meta``."""
    client_capabilities: dict[str, Any]
    """MCP client capabilities from the inner ``_meta``."""
    client_info: Any
    """MCP client info from the inner ``_meta``, if supplied (self-reported, not an identity)."""
    session_id: str | None
    """The ACP session whose work caused this request, if the caller named one.

    Decide whether a request needs a session, and check the one it names, in the
    server's ``admit`` check, which runs before the handler."""
    tool_call_id: str | None
    """The tool call in that session the request is part of, if the caller named one.
    Its report in ``session/update`` can arrive after this request."""
    envelope_meta: dict[str, Any] | None
    """Outer ACP metadata of the envelope (its ``_meta``)."""
    _connection: Connection = field(repr=False)
    _done: bool = field(default=False, repr=False)

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send an MCP notification for this request (e.g. ``notifications/progress``).

        Dropped once the request has completed.
        """
        if self._done:
            return
        message: dict[str, Any] = {
            "serverId": self.server_id,
            "requestId": self.request_id,
            "method": method,
        }
        if params is not None:
            message["params"] = params
        await self._connection.send_notification(MCP_MESSAGE_METHOD, message)


type McpRequestHandler = Callable[[McpOperation], Awaitable[McpOutcome]]
"""Serves one MCP request: return the outcome, or raise :class:`McpProtocolError` for an
inner MCP error. Any other exception (a ``RequestError`` too) is answered as ``-32603``."""

type McpAdmitCheck = Callable[[McpAdmission], Awaitable[None] | None]
"""Admits a request by returning, rejects it by raising :class:`McpSessionError`."""


class _BindingError(Exception):
    """A failure detected by the binding itself, answered as ``-32603``."""


class _AdmissionError(Exception):
    """``admit`` raised something other than :class:`McpSessionError`."""

    def __init__(self, raised: Exception) -> None:
        super().__init__("MCP server admission check failed")
        self.raised = raised


@dataclass(slots=True)
class _ActiveOperation:
    task: asyncio.Task[McpOutcome]
    """Runs the binding's checks, ``admit`` and the handler, apart from the task
    answering the request, so disposal cancels only the operation."""
    cancelled: bool = False

    def cancel(self) -> None:
        """Cancel the operation once: a second cancellation would abort its cleanup."""
        if not self.cancelled:
            self.cancelled = True
            self.task.cancel()

    async def settle(self) -> None:
        """Wait until the operation finished, even if the waiting task is cancelled.

        Raises:
            asyncio.CancelledError: The waiting task was cancelled meanwhile.
        """
        cancelled = False
        while not self.task.done():
            try:
                await asyncio.wait({self.task})
            except asyncio.CancelledError:
                cancelled = True
        if not self.task.cancelled():
            self.task.exception()  # Retrieved: reported through the response, or dropped
        if cancelled:
            raise asyncio.CancelledError


@dataclass(slots=True)
class _ServerEntry:
    server_id: str
    handler: McpRequestHandler
    admit: McpAdmitCheck | None
    max_active_requests: int
    active: dict[str, _ActiveOperation] = field(default_factory=dict)


@dataclass(slots=True)
class _ProviderConnection:
    servers: dict[str, _ServerEntry] = field(default_factory=dict)
    used_ids: set[str] = field(default_factory=set)
    """Server IDs ever registered on this connection; never rebound."""


class McpServerRegistration:
    """An MCP server registered on an ACP connection by :class:`McpOverAcpProvider`."""

    def __init__(self, name: str, server_id: str, release: Callable[[], Awaitable[None]]) -> None:
        self.name = name
        """Human-readable server name."""
        self.server_id = server_id
        """Opaque server ID, unique for the lifetime of the ACP connection."""
        self._release = release

    @property
    def declaration(self) -> AcpMcpServer:
        """The ACP v1 declaration to put into a session's ``mcp_servers``."""
        from aclientp.schema import AcpMcpServer

        return AcpMcpServer(name=self.name, server_id=self.server_id)

    @property
    def v2_declaration(self) -> McpServerAcp:
        """The ACP v2 declaration to put into a session's ``mcp_servers``."""
        from aclientp.schema.v2 import McpServerAcp

        return McpServerAcp(name=self.name, server_id=self.server_id)

    async def dispose(self) -> None:
        """Remove the registration.

        Later requests fail with ``-32002`` (Resource not found); active ones are
        cancelled (``-32800``), and this returns once their handlers (and pending
        ``admit`` checks) have settled.
        """
        await self._release()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.dispose()


class McpOverAcpProvider:
    """Serves MCP servers to an ACP peer over ``mcp/message``.

    Create one provider per app, answer ``mcp/message`` requests with
    :meth:`handle_request`, then register servers on each connection::

        provider = McpOverAcpProvider()
        tools = provider.register_server(conn, name="tools", handler=handle_tools)
        await conn.new_session(NewSessionRequest(cwd=cwd, mcp_servers=[tools.declaration]))

    Several servers can be registered on one connection; requests are dispatched by
    ``serverId``.

    If a server's tools depend on the session, register it once per session (the handler
    can be the same): agents often send ``server/discover`` and ``tools/list`` during
    session setup without a ``sessionId``, and can cache the tool list per ``serverId``.
    A child session can inherit its parent's servers and then uses the same ``serverId``,
    so check the ``sessionId`` of each ``tools/call`` to limit what a child can do.
    """

    def __init__(self) -> None:
        self._connections: weakref.WeakKeyDictionary[Connection, _ProviderConnection] = (
            weakref.WeakKeyDictionary()
        )

    def register_server(
        self,
        connection: ConnectionLike,
        *,
        name: str,
        handler: McpRequestHandler,
        admit: McpAdmitCheck | None = None,
        server_id: str | None = None,
        max_active_requests: int = DEFAULT_MAX_ACTIVE_REQUESTS,
    ) -> McpServerRegistration:
        """Register an MCP server on the connection.

        The server serves requests as soon as this returns, so publish its declaration
        only afterwards.

        Args:
            connection: The ACP connection (or side connection) to serve it on.
            name: Human-readable server name, used in the declaration.
            handler: Serves the server's MCP requests.
            admit: Decides, before ``handler``, whether a request is served. It runs
                after the binding's own checks (registered server, unused request ID,
                under ``max_active_requests``, valid MCP metadata), and holds the
                request ID and an active slot while it runs. Raise
                :class:`McpSessionError` (or call ``require_session`` /
                ``reject_session``) to reject the request with ``-32602``; any other
                exception fails the check (``-32603``). Without it, every request
                reaches the handler.
            server_id: Opaque server ID; defaults to a fresh random one. An ID can be
                registered at most once per connection, even after it was disposed.
            max_active_requests: Concurrently active requests; more fail with ``-32004``
                (Overloaded).

        Raises:
            ValueError: The server ID was already registered on this connection, or
                ``max_active_requests`` is not positive.
        """
        conn = _connection_of(connection)
        state = self._connections.setdefault(conn, _ProviderConnection())
        server_id = server_id if server_id is not None else _generate_id(name)
        if server_id in state.used_ids:
            msg = f"MCP server ID {server_id} was already registered on this connection"
            raise ValueError(msg)
        if max_active_requests < 1:
            msg = "max_active_requests must be a positive integer"
            raise ValueError(msg)
        state.used_ids.add(server_id)
        entry = _ServerEntry(server_id, handler, admit, max_active_requests)
        state.servers[server_id] = entry

        async def release() -> None:
            if state.servers.get(server_id) is entry:
                del state.servers[server_id]
            # Also on a second call, until the cancelled work has settled
            operations = list(entry.active.values())
            for operation in operations:
                operation.cancel()
            if tasks := {operation.task for operation in operations}:
                await asyncio.wait(tasks)  # Each request reports its own cancellation

        return McpServerRegistration(name, server_id, release)

    async def handle_request(self, connection: ConnectionLike, params: Any) -> McpOutcome:
        """Answer an incoming ``mcp/message`` request.

        Args:
            connection: The connection the request came in on.
            params: The request: a v1 or v2 ``MessageMcpRequest``, or its JSON.

        Returns:
            The inner MCP outcome; convert it with :meth:`McpOutcome.to_v1` or
            :meth:`McpOutcome.to_v2` for the side's response.

        Raises:
            RequestError: A binding failure, with the binding's outer error code.
        """
        conn = _connection_of(connection)
        envelope = _Envelope.parse(params)
        state = self._connections.get(conn)
        server = state.servers.get(envelope.server_id) if state is not None else None
        if server is None:
            data = {"serverId": envelope.server_id}
            raise RequestError(
                McpBindingErrorCode.RESOURCE_NOT_FOUND, "MCP server registration unavailable", data
            )
        if envelope.request_id in server.active:
            data = {"serverId": envelope.server_id, "requestId": envelope.request_id}
            raise RequestError(
                McpBindingErrorCode.INVALID_PARAMS, "duplicate active MCP request ID", data
            )
        if len(server.active) >= server.max_active_requests:
            data = {"serverId": envelope.server_id}
            raise RequestError(
                McpBindingErrorCode.OVERLOADED,
                "MCP-over-ACP active request limit exceeded",
                data,
            )
        task = asyncio.create_task(self._run(server, envelope, conn))
        active = server.active[envelope.request_id] = _ActiveOperation(task)
        # The peer's EOF cancels the work too (the connection only cancels on close())
        disconnected = asyncio.create_task(conn.wait_closed())
        try:
            try:
                await asyncio.wait({task, disconnected}, return_when=asyncio.FIRST_COMPLETED)
                if not task.done():
                    active.cancel()
            except asyncio.CancelledError:  # `$/cancel_request` or close()
                active.cancel()
                raise
            finally:
                # Cleanup finishes before the answer (and before the ID is free again)
                await active.settle()
        finally:
            disconnected.cancel()
            server.active.pop(envelope.request_id, None)
        if task.cancelled():  # The registration was disposed, or the peer went away
            raise RequestError.request_cancelled()
        if isinstance(exc := task.exception(), Exception):
            raise _outer_error(exc, envelope) from exc
        if exc is not None:
            raise exc
        return task.result()

    async def _run(
        self,
        server: _ServerEntry,
        envelope: _Envelope,
        conn: Connection,
    ) -> McpOutcome:
        meta = envelope.params.get("_meta") if envelope.params is not None else None
        meta = meta if isinstance(meta, dict) else {}
        protocol_version = meta.get(MCP_META_PROTOCOL_VERSION)
        capabilities = meta.get(MCP_META_CLIENT_CAPABILITIES)
        if not isinstance(protocol_version, str):
            return _invalid_mcp_params(f"missing {MCP_META_PROTOCOL_VERSION} in params._meta")
        if protocol_version != MCP_PROTOCOL_VERSION:
            data = {"supported": [MCP_PROTOCOL_VERSION], "requested": protocol_version}
            return McpOutcome.failure(
                _UNSUPPORTED_PROTOCOL_VERSION, "Unsupported protocol version", data
            )
        if not isinstance(capabilities, dict):
            return _invalid_mcp_params(f"missing {MCP_META_CLIENT_CAPABILITIES} in params._meta")
        # Work cancelled before it started never starts
        await asyncio.sleep(0)

        if server.admit is not None:
            admission = McpAdmission(
                server_id=envelope.server_id,
                request_id=envelope.request_id,
                method=envelope.method,
                params=envelope.params,
                session_id=envelope.session_id,
                tool_call_id=envelope.tool_call_id,
            )
            try:
                result = server.admit(admission)
                if inspect.isawaitable(result):
                    await result
            except McpSessionError:
                raise
            except Exception as exc:
                raise _AdmissionError(exc) from exc
            # Cancelled, or the registration disposed, while the check ran
            await asyncio.sleep(0)

        operation = McpOperation(
            server_id=envelope.server_id,
            request_id=envelope.request_id,
            method=envelope.method,
            params=envelope.params,
            protocol_version=protocol_version,
            client_capabilities=capabilities,
            client_info=meta.get(MCP_META_CLIENT_INFO),
            session_id=envelope.session_id,
            tool_call_id=envelope.tool_call_id,
            envelope_meta=envelope.meta,
            _connection=conn,
        )
        try:
            outcome = await server.handler(operation)
        except McpProtocolError as exc:
            outcome = exc.to_outcome()
        finally:
            # Stop forwarding notifications before the final response is sent
            operation._done = True
        if not isinstance(outcome, McpOutcome):
            msg = f"MCP server handler returned {type(outcome).__name__}, not an McpOutcome"
            raise _BindingError(msg)
        return outcome


def _invalid_mcp_params(message: str) -> McpOutcome:
    return McpOutcome.failure(-32602, f"Invalid params: {message}")


def _outer_error(exc: Exception, envelope: _Envelope) -> RequestError:
    """The outer ACP error answering a failed ``mcp/message`` request."""
    # Unlike the TypeScript SDK, a handler's RequestError(-32800) (a nested request the
    # peer cancelled) is a failure like any other: cancellation is asyncio's here.
    if isinstance(exc, McpSessionError):
        data = {"serverId": envelope.server_id}
        if envelope.session_id is not None:
            data["sessionId"] = envelope.session_id
        return RequestError(McpBindingErrorCode.INVALID_PARAMS, str(exc), data)
    if isinstance(exc, _BindingError):
        return RequestError(McpBindingErrorCode.INTERNAL_ERROR, str(exc))
    # Never let the server's own ACP error pose as a binding error code
    if isinstance(exc, _AdmissionError):
        message, raised = str(exc), exc.raised
    else:
        message, raised = "MCP server handler failed", exc
    data: dict[str, Any] = {"details": _describe(raised)}
    if isinstance(raised, RequestError):
        data["code"] = raised.code
    return RequestError(McpBindingErrorCode.INTERNAL_ERROR, message, data)


def _describe(exc: BaseException) -> str:
    try:
        return str(exc) or type(exc).__name__
    except Exception:  # noqa: BLE001
        return f"<unprintable {type(exc).__name__}>"


# --- Caller ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class McpNotification:
    """A request-scoped MCP notification received for an in-flight request."""

    method: str
    """Inner MCP notification method, such as ``notifications/progress``."""
    params: dict[str, Any] | None = None
    """Inner MCP notification params, if any."""
    meta: dict[str, Any] | None = None
    """Outer ACP metadata of the envelope, if any."""


type McpNotificationListener = Callable[[McpNotification], Awaitable[None] | None]


def with_mcp_request_meta(
    params: Mapping[str, Any] | None,
    *,
    client_capabilities: Mapping[str, Any] | None = None,
    client_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Add the per-request metadata MCP 2026-07-28 requires to ``params._meta``.

    Values already in ``params._meta`` are kept.
    """
    base = dict(params or {})
    existing = base.get("_meta")
    meta = dict(existing) if isinstance(existing, dict) else {}
    meta.setdefault(MCP_META_PROTOCOL_VERSION, MCP_PROTOCOL_VERSION)
    meta.setdefault(MCP_META_CLIENT_CAPABILITIES, dict(client_capabilities or {}))
    if client_info is not None:
        meta.setdefault(MCP_META_CLIENT_INFO, dict(client_info))
    base["_meta"] = meta
    return base


class McpOverAcpCaller:
    """Calls MCP servers that an ACP peer declared with ``"type": "acp"``.

    Create one caller per app and pass incoming ``mcp/message`` notifications to
    :meth:`handle_notification`, so progress and subscription events reach the request
    that owns them::

        caller = McpOverAcpCaller(client_info={"name": "my-agent", "version": "1"})

        class MyAgent(Agent):
            async def mcp_notification(self, params: MessageMcpNotification) -> None:
                await caller.handle_notification(self.conn, params)

        outcome = await caller.request(
            conn, server.server_id, "tools/call", {"name": "echo", "arguments": {}},
            session_id=session_id, tool_call_id=tool_call_id,
        )
    """

    def __init__(
        self,
        *,
        client_capabilities: Mapping[str, Any] | None = None,
        client_info: Mapping[str, Any] | None = None,
    ) -> None:
        """Create a caller.

        Args:
            client_capabilities: MCP client capabilities sent with every request whose
                params do not carry them; defaults to ``{}``.
            client_info: MCP client info (``name``, ``version``) sent with every request
                whose params do not carry it.
        """
        self.client_capabilities = dict(client_capabilities or {})
        self.client_info = dict(client_info) if client_info is not None else None
        self._routes: weakref.WeakKeyDictionary[
            Connection, dict[tuple[str, str], McpNotificationListener | None]
        ] = weakref.WeakKeyDictionary()

    async def request(
        self,
        connection: ConnectionLike,
        server_id: str,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        session_id: str | None = None,
        tool_call_id: str | None = None,
        request_id: str | None = None,
        on_notification: McpNotificationListener | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> McpOutcome:
        """Send one MCP request to a declared server and return its inner outcome.

        The required MCP metadata is added to ``params._meta`` unless already there.
        Inner MCP errors are returned (:attr:`McpOutcome.error`); outer failures raise.
        Cancelling the calling task sends ``$/cancel_request`` (best effort: the provider
        may still complete the request).

        Args:
            connection: The ACP connection (or side connection) to the provider.
            server_id: The declared server's ``serverId``.
            method: Inner MCP method, such as ``tools/call``.
            params: Inner MCP params.
            session_id: The ACP session whose work caused this request (a child
                session's ID for its work). Pass it whenever known, never a guess: a
                provider may reject requests without it.
            tool_call_id: The tool call in that session the request is part of; report
                the tool call in ``session/update`` first when possible. Needs
                ``session_id``.
            request_id: Logical MCP request ID; defaults to a fresh random one. Never
                reuse one still active for the same server on this connection.
            on_notification: Receives the request's MCP notifications (progress,
                subscription events); ones arriving after the request settled are dropped.
            meta: Outer ACP metadata of the envelope (separate from the inner ``_meta``).

        Raises:
            ValueError: ``tool_call_id`` without ``session_id``, or ``request_id`` is
                already active for this server.
            RequestError: An outer ACP failure: cancellation, a binding error, or an
                invalid response carrier (``-32603``).
            ConnectionError: The connection is closed.
        """
        if tool_call_id is not None and session_id is None:
            msg = (
                f"MCP request for tool call {tool_call_id} has no session_id. Pass the "
                "session_id of the session that reports this tool call, or leave "
                "tool_call_id out"
            )
            raise ValueError(msg)
        conn = _connection_of(connection)
        routes = self._routes.setdefault(conn, {})
        request_id = request_id if request_id is not None else _generate_id("mcp-request")
        key = (server_id, request_id)
        if key in routes:
            msg = f"MCP request {request_id} is already active for server {server_id}"
            raise ValueError(msg)
        envelope: dict[str, Any] = {
            "serverId": server_id,
            "requestId": request_id,
            "method": method,
            "params": with_mcp_request_meta(
                params, client_capabilities=self.client_capabilities, client_info=self.client_info
            ),
        }
        if session_id is not None:
            envelope["sessionId"] = session_id
        if tool_call_id is not None:
            envelope["toolCallId"] = tool_call_id
        if meta is not None:
            envelope["_meta"] = dict(meta)
        routes[key] = on_notification
        try:
            response = await conn.send_request(MCP_MESSAGE_METHOD, envelope)
        finally:
            routes.pop(key, None)
        if (outcome := McpOutcome.from_wire(response)) is None:
            raise RequestError(
                McpBindingErrorCode.INTERNAL_ERROR,
                "Invalid MCP-over-ACP response carrier",
                {"response": response},
            )
        return outcome

    async def handle_notification(self, connection: ConnectionLike, params: Any) -> None:
        """Route an incoming ``mcp/message`` notification to the request that owns it.

        Args:
            connection: The connection the notification came in on.
            params: A v1 or v2 ``MessageMcpNotification``, or its JSON.

        Notifications for unknown or completed requests are dropped; a failing listener
        is logged.
        """
        if isinstance(params, dict):
            from aclientp.schema import MessageMcpNotification

            params = MessageMcpNotification.model_validate(params)
        envelope = _Envelope.parse(params)
        routes = self._routes.get(_connection_of(connection))
        key = (envelope.server_id, envelope.request_id)
        if routes is None or key not in routes or (listener := routes[key]) is None:
            return
        notification = McpNotification(envelope.method, envelope.params, envelope.meta)
        try:
            result = listener(notification)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("MCP-over-ACP notification listener failed", key=key)


# --- Helpers --------------------------------------------------------------------------


def is_acp_mcp_server(server: Any) -> bool:
    """Whether a session's ``mcp_servers`` entry is a server provided over ACP (v1 or v2)."""
    if isinstance(server, dict):
        return (
            server.get("type") == "acp"
            and isinstance(server.get("name"), str)
            and isinstance(server.get("serverId"), str)
        )
    return getattr(server, "type", None) == "acp" and isinstance(
        getattr(server, "server_id", None), str
    )


def _generate_id(prefix: str) -> str:
    return f"{prefix}:{uuid.uuid4()}"
