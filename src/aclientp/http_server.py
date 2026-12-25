"""Server side of ACP's Streamable HTTP & WebSocket transport (experimental).

Implements the server of the "Streamable HTTP & WebSocket Transport" RFD
(``docs/rfds/streamable-http-websocket-transport.mdx`` in the ACP repository), routing
like the TypeScript SDK's ``AcpServer`` (``@agentclientprotocol/sdk/experimental``), on
one endpoint:

- ``POST`` sends a client message. ``initialize`` (without ``Acp-Connection-Id``) creates a
  connection and is answered directly (200, ``Acp-Connection-Id`` header); everything else
  is answered ``202`` and its response is delivered on an SSE stream.
- ``GET`` opens an SSE stream: the connection's (``Acp-Connection-Id``) or a session's
  (plus ``Acp-Session-Id``). ``GET`` with ``Upgrade: websocket`` opens a WebSocket instead,
  carrying one JSON-RPC message per text frame.
- ``DELETE`` ends the connection.

Routing: a response goes where its request came from (the session named by the request,
or the connection), except ``session/load``, which is answered on the connection stream
(as in the TypeScript SDK; ``session/resume`` is answered on its session's stream).
Agent requests and notifications naming a session go to that session's stream, others to
the connection's; the client's answers to agent requests must name the same session.

One deviation from the RFD: messages for a session the client cannot know yet (no
response, client message or stream has named it) go to the connection stream. Otherwise
an agent request made while handling ``session/new`` (e.g. running a command in a client
terminal) would wait for a session stream the client can only open after that response,
and the two would deadlock. Clients accept messages on either stream.
Streams buffer until a receiver attaches and allow one receiver at a time (409). Missed
messages are not replayed (ACP v1).

Backpressure (like the TypeScript SDK): once a connection holds ``max_buffered_bytes`` of
output its client has not taken, the agent's writes wait; a client that takes nothing for
``max_output_stall`` seconds meanwhile is dropped (HTTP and WebSocket alike).

A client that crashed or lost its network sends no ``DELETE``. So an HTTP connection ends
once it had neither an open SSE stream nor a ``POST`` for ``idle_timeout`` seconds, which
leaves a client the time to come back. A WebSocket connection ends with its socket.

Each connection runs its own agent connection, like the WebSocket transport.

Security (see :mod:`aclientp.server_auth`): ``authenticate`` checks every request and
WebSocket upgrade (401), and requests whose ``Origin`` is not in ``allow_origins`` are
refused (403) before that, so web pages cannot drive a local agent.
"""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
import contextlib
from dataclasses import dataclass, field
import logging
from typing import TYPE_CHECKING, Any
import uuid

import anyenv
import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream

from aclientp._json import decode_json, decode_object
from aclientp.server_auth import bearer_token_auth, normalize_origin, origin_allowed
from aclientp.ws_transport import MAX_MESSAGE_BYTES


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator
    import socket

    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
    from starlette.applications import Starlette
    from starlette.requests import HTTPConnection, Request
    from starlette.responses import Response
    from starlette.types import Receive, Scope, Send
    from starlette.websockets import WebSocket
    import uvicorn


logger = logging.getLogger(__name__)

HEADER_CONNECTION_ID = "acp-connection-id"
HEADER_SESSION_ID = "acp-session-id"
JSON_MIME_TYPE = "application/json"
EVENT_STREAM_MIME_TYPE = "text/event-stream"
KEEPALIVE_SECONDS = 15.0
DEFAULT_MAX_BUFFERED_BYTES = 64 * 1024 * 1024
"""Output a connection may hold for its client before the agent has to wait."""
DEFAULT_MAX_OUTPUT_STALL_SECONDS = 60.0
"""How long a client may take nothing while over the limit before the connection closes."""
DEFAULT_IDLE_TIMEOUT_SECONDS = 600.0
"""How long a client may be gone (no open stream, no POST) before its connection closes."""
INITIALIZE_TIMEOUT_SECONDS = 60.0
SHUTDOWN_TIMEOUT_SECONDS = 5
"""How long a shutdown waits for a client that does not take the end of its streams."""

SESSION_SCOPED_METHODS = frozenset({
    "session/archive",
    "session/cancel",
    "session/close",
    "session/delete",
    "session/fork",
    "session/load",
    "session/prompt",
    "session/resume",
    "session/rewind",
    "session/set_config_option",
    "session/set_mode",
    "session/set_model",
    "session/set_title",
    "session/status",
    "session/unarchive",
    "terminal/cancel",
    "tool_call/cancel",
})
"""Client methods whose POST must carry ``Acp-Session-Id``."""

type JsonMessage = dict[str, Any]
type Route = str | None
"""A session ID, or None for the connection stream."""
type ServeConnection = Callable[[ByteReceiveStream, ByteSendStream], Awaitable[None]]
"""Serves one ACP connection over newline-delimited JSON byte streams until EOF."""
type Authenticate = Callable[[HTTPConnection], Awaitable[str | None]]
"""Identifies the caller (None: rejected with 401). Connections belong to their creator."""

__all__ = ["AcpHttpServer", "Authenticate", "ServeConnection", "bearer_token_auth"]


def _origin_allowed(conn: HTTPConnection, allow_origins: list[str]) -> bool:
    """Browser requests (with ``Origin``) only from allowed origins; see server_auth."""
    origins = conn.headers.getlist("origin")
    if len(origins) > 1:
        return False
    return origin_allowed(origins[0] if origins else None, allow_origins)


def _id_key(message_id: object) -> str | None:
    match message_id:
        case bool():
            return None
        case str():
            return f"string:{message_id}"
        case int() | float():
            return f"number:{message_id}"
        case None:
            return "null"
        case _:
            return None


def _params_session_id(message: JsonMessage) -> str | None:
    params = message.get("params")
    if isinstance(params, dict) and isinstance(session_id := params.get("sessionId"), str):
        return session_id
    return None


def _result_session_id(message: JsonMessage) -> str | None:
    result = message.get("result")
    if isinstance(result, dict) and isinstance(session_id := result.get("sessionId"), str):
        return session_id
    return None


def _is_response(message: JsonMessage) -> bool:
    return "method" not in message and "id" in message


def _is_request(message: JsonMessage) -> bool:
    return "method" in message and "id" in message


class _Backlog:
    """Output of one connection that its client has not taken yet (all its streams).

    Like the TypeScript SDK: above ``limit`` the agent's writes wait for the client; a
    client that takes nothing for ``stall`` seconds meanwhile is not coming back for it.
    """

    def __init__(self, limit: int, stall: float) -> None:
        self.limit = limit
        self.stall = stall
        self.bytes = 0
        self.closed = False
        self._progress = asyncio.Event()

    def add(self, size: int) -> None:
        self.bytes += size

    def taken(self, size: int) -> None:
        self.bytes -= size
        self._progress.set()

    def close(self) -> None:
        self.closed = True
        self._progress.set()

    async def wait_for_room(self) -> bool:
        """Wait until the backlog is below the limit (False: the client stalled)."""
        while self.bytes > self.limit and not self.closed:
            self._progress.clear()
            try:
                async with asyncio.timeout(self.stall):
                    await self._progress.wait()
            except TimeoutError:
                return False
        return True


class _Mailbox:
    """Outbound messages of one stream, buffered until its (single) receiver takes them."""

    def __init__(self, backlog: _Backlog) -> None:
        self._queue: deque[str] = deque()
        self._wakeup = asyncio.Event()
        self._backlog = backlog
        self.has_receiver = False
        self.finished = False

    def push(self, text: str) -> None:
        if not self.finished:
            self._queue.append(text)
            self._backlog.add(len(text))
            self._wakeup.set()

    def finish(self) -> None:
        self.finished = True
        self._wakeup.set()

    async def receive(self, timeout: float) -> str | None:
        """Next message; "" on timeout (keep-alive), None once finished and drained."""
        while not self._queue:
            if self.finished:
                return None
            self._wakeup.clear()
            try:
                async with asyncio.timeout(timeout):
                    await self._wakeup.wait()
            except TimeoutError:
                return ""
        text = self._queue.popleft()
        self._backlog.taken(len(text))
        return text


class _AgentInput(ByteReceiveStream):
    """Client messages for the agent, as newline-delimited JSON."""

    def __init__(self, stream: MemoryObjectReceiveStream[bytes]) -> None:
        self._stream = stream

    async def receive(self, max_bytes: int = 65536) -> bytes:
        try:
            return await self._stream.receive()
        except (anyio.EndOfStream, anyio.ClosedResourceError) as exc:
            raise anyio.EndOfStream from exc

    async def aclose(self) -> None:
        await self._stream.aclose()


class _AgentOutput(ByteSendStream):
    """Splits the agent's newline-delimited JSON into messages for routing.

    Writes wait while the client is behind (see :class:`_Backlog`); if it stalls, the
    write fails, which closes the agent connection.
    """

    def __init__(
        self,
        deliver: Callable[[JsonMessage], None],
        backlog: _Backlog,
        on_stall: Callable[[], None],
    ) -> None:
        self._deliver = deliver
        self._backlog = backlog
        self._on_stall = on_stall
        self._buffer = b""

    async def send(self, item: bytes) -> None:
        self._buffer += item
        *lines, self._buffer = self._buffer.split(b"\n")
        for line in lines:
            if not line.strip():
                continue
            if (message := decode_object(line)) is None:
                logger.warning("Dropping non-JSON-object agent output: %.200r", line)
                continue
            self._deliver(message)
        if not await self._backlog.wait_for_room():
            self._on_stall()
            raise anyio.BrokenResourceError

    async def aclose(self) -> None:
        pass


@dataclass
class _Connection:
    """One client connection and the agent connection serving it."""

    connection_id: str
    owner: str
    to_agent: MemoryObjectSendStream[bytes]
    backlog: _Backlog
    connection_stream: _Mailbox = field(init=False)
    session_streams: dict[str, _Mailbox] = field(default_factory=dict)
    pending_routes: dict[str, Route] = field(default_factory=dict)
    """Client request keys -> where the agent's response goes."""
    client_response_routes: dict[str, Route] = field(default_factory=dict)
    """Agent request keys -> the session the client must answer in."""
    known_sessions: set[str] = field(default_factory=set)
    """Sessions the client can know: named by a response, a client message or a stream."""
    initial_response: asyncio.Future[JsonMessage] | None = None
    task: asyncio.Task[None] | None = None
    websocket: bool = False
    closed: bool = False
    idle_timeout: float | None = None
    on_idle: Callable[[], None] | None = None
    """Called once the client was gone for ``idle_timeout`` seconds."""
    open_streams: int = 0
    """SSE streams the client is reading."""
    idle_timer: asyncio.TimerHandle | None = None
    """Runs only while there are none."""

    def __post_init__(self) -> None:
        self.connection_stream = _Mailbox(self.backlog)

    def seen(self) -> None:
        """The client is there: the time without it starts over (with its last stream's end)."""
        if self.idle_timer is not None:
            self.idle_timer.cancel()
            self.idle_timer = None
        if not self.idle_timeout or self.on_idle is None or self.open_streams or self.closed:
            return
        loop = asyncio.get_running_loop()
        self.idle_timer = loop.call_later(self.idle_timeout, self.on_idle)

    def open_stream(self, stream: _Mailbox) -> Callable[[], None]:
        """The client starts to read ``stream``; returns what to call when it stops."""
        stream.has_receiver = True
        self.open_streams += 1
        self.seen()

        def close() -> None:
            stream.has_receiver = False
            self.open_streams -= 1
            self.seen()

        return close

    def session_stream(self, session_id: str) -> _Mailbox:
        if (stream := self.session_streams.get(session_id)) is None:
            stream = _Mailbox(self.backlog)
            if self.closed:
                stream.finish()
            self.session_streams[session_id] = stream
        return stream

    def deliver(self, message: JsonMessage) -> None:
        """Route one agent message."""
        key = _id_key(message["id"]) if "id" in message else None
        if _is_response(message):
            future = self.initial_response
            if future is not None and not future.done():
                future.set_result(message)
                return
            route = self.pending_routes.pop(key, None) if key is not None else None
            if (session_id := _result_session_id(message)) is not None:
                self.known_sessions.add(session_id)
        else:
            route = _params_session_id(message)
            # A session the client can't know yet (e.g. an agent request made while it
            # handles the session/new that creates it) has no stream the client could
            # open, so its messages use the connection stream instead of waiting forever.
            if route is not None and route not in self.known_sessions:
                route = None
            if _is_request(message) and key is not None:
                self.client_response_routes[key] = route
        stream = self.connection_stream if route is None else self.session_stream(route)
        stream.push(anyenv.dump_json(message))

    async def send_to_agent(self, message: JsonMessage) -> None:
        """Queue a client message for the agent.

        Raises:
            ConnectionError: The agent connection ended (or is ending).
        """
        try:
            await self.to_agent.send(anyenv.dump_json(message).encode() + b"\n")
        except (anyio.BrokenResourceError, anyio.ClosedResourceError) as exc:
            raise ConnectionError("Agent connection closed") from exc

    def finish(self) -> None:
        self.closed = True
        self.seen()  # Stops the timer
        self.backlog.close()
        self.connection_stream.finish()
        for stream in self.session_streams.values():
            stream.finish()
        if self.initial_response is not None and not self.initial_response.done():
            self.initial_response.set_exception(ConnectionError("Agent closed the connection"))


def _text(body: str, status: int) -> Response:
    from starlette.responses import PlainTextResponse

    return PlainTextResponse(body, status_code=status)


def _event_stream(stream: _Mailbox, on_end: Callable[[], None]) -> Response:
    """The SSE response of an outbound stream whose receiver slot the caller has taken."""
    from starlette.responses import StreamingResponse

    async def events() -> AsyncIterator[bytes]:
        yield b":\n\n"
        while (text := await stream.receive(KEEPALIVE_SECONDS)) is not None:
            yield f"data: {text}\n\n".encode() if text else b":\n\n"

    class EventStream(StreamingResponse):
        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            # The response gives the slot back, however it ends: for a client that is
            # gone before the first chunk ``events`` never starts and could not do it,
            # and every later GET of the stream would be refused (409).
            try:
                await super().__call__(scope, receive, send)
            finally:
                on_end()

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return EventStream(events(), media_type=EVENT_STREAM_MIME_TYPE, headers=headers)


async def _deny(websocket: WebSocket, reason: str, status: int) -> None:
    """Refuse a WebSocket upgrade before accepting it."""
    # A real HTTP status where the server supports denial responses (uvicorn does)
    if "websocket.http.response" in websocket.scope.get("extensions", {}):
        await websocket.send_denial_response(_text(reason, status))
    else:
        await websocket.close(code=1008, reason=reason)


@dataclass
class AcpHttpServer:
    """ASGI app serving ACP over Streamable HTTP and WebSocket on one endpoint."""

    serve_connection: ServeConnection
    """Runs the agent for one connection."""
    path: str = "/acp"
    authenticate: Authenticate | None = None
    """Caller identification; None accepts everyone (local use only)."""
    allow_origins: list[str] = field(default_factory=list)
    """Origins of browser clients (CORS). Requests with another ``Origin`` header are
    refused with 403, WebSocket upgrades included; requests without one are allowed."""
    max_buffered_bytes: int = DEFAULT_MAX_BUFFERED_BYTES
    """Output a connection may hold for its client before the agent has to wait."""
    max_output_stall: float = DEFAULT_MAX_OUTPUT_STALL_SECONDS
    """Seconds a client may take nothing while over the limit before it is dropped."""
    idle_timeout: float | None = DEFAULT_IDLE_TIMEOUT_SECONDS
    """Seconds an HTTP client may be gone (no open stream, no POST) before its connection
    ends, also during a prompt. None or 0 keeps such connections until the server stops."""
    connections: dict[str, _Connection] = field(default_factory=dict)
    _background: set[asyncio.Task[None]] = field(default_factory=set, init=False, repr=False)
    """Removals started from sync callbacks; referenced so they aren't garbage-collected."""

    def app(self) -> Starlette:
        """The Starlette application."""
        from starlette.applications import Starlette
        from starlette.middleware import Middleware
        from starlette.middleware.cors import CORSMiddleware
        from starlette.routing import Route as HttpRoute, WebSocketRoute

        routes = [
            HttpRoute(self.path, self._http, methods=["POST", "GET", "DELETE"]),
            WebSocketRoute(self.path, self._websocket),
        ]
        middleware = []
        if self.allow_origins:
            middleware.append(
                Middleware(
                    CORSMiddleware,
                    # Starlette compares origins verbatim; browsers send them lowercase
                    # and without a trailing slash, as `origin_allowed` normalizes them.
                    allow_origins=[normalize_origin(o) for o in self.allow_origins],
                    allow_methods=["GET", "POST", "DELETE"],
                    allow_headers=["*"],
                    expose_headers=["Acp-Connection-Id"],
                )
            )

        @contextlib.asynccontextmanager
        async def lifespan(_app: Starlette) -> AsyncGenerator[None]:
            try:
                yield
            finally:
                await self.close()

        return Starlette(routes=routes, middleware=middleware, lifespan=lifespan)

    async def close(self) -> None:
        """End all connections."""
        await asyncio.gather(*(self._remove(c) for c in list(self.connections.values())))
        # Wait for any stall-triggered removals that already popped their connection.
        if pending := list(self._background):
            await asyncio.gather(*pending, return_exceptions=True)

    # --- connections ------------------------------------------------------------------

    def _open(
        self, owner: str, *, websocket: bool = False
    ) -> tuple[_Connection, MemoryObjectReceiveStream[bytes]]:
        send, receive = anyio.create_memory_object_stream[bytes](max_buffer_size=1024)
        backlog = _Backlog(self.max_buffered_bytes, self.max_output_stall)
        connection = _Connection(
            connection_id=str(uuid.uuid4()),
            owner=owner,
            to_agent=send,
            backlog=backlog,
            websocket=websocket,
        )
        if not websocket:

            def on_idle() -> None:
                logger.info(
                    "Closing ACP connection %s: the client was gone for %ss",
                    connection.connection_id,
                    self.idle_timeout,
                )
                self._remove_soon(connection)

            connection.idle_timeout = self.idle_timeout
            connection.on_idle = on_idle
        self.connections[connection.connection_id] = connection
        return connection, receive

    def _remove_soon(self, connection: _Connection) -> None:
        """Remove a connection from a sync callback."""
        task = asyncio.get_running_loop().create_task(self._remove(connection))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _output(
        self, connection: _Connection, deliver: Callable[[JsonMessage], None]
    ) -> _AgentOutput:
        """The agent's output for a connection; a stalled client drops the connection."""

        def on_stall() -> None:
            logger.warning(
                "Closing ACP connection %s: the client took no output for %ss",
                connection.connection_id,
                self.max_output_stall,
            )
            self._remove_soon(connection)

        return _AgentOutput(deliver, connection.backlog, on_stall)

    def _start(
        self, connection: _Connection, agent_input: ByteReceiveStream, output: ByteSendStream
    ) -> None:
        async def run() -> None:
            try:
                await self.serve_connection(agent_input, output)
            except Exception:
                logger.exception("ACP connection %s failed", connection.connection_id)
            finally:
                connection.finish()
                self.connections.pop(connection.connection_id, None)
                # Nobody reads the agent's input anymore: closing it fails senders
                # (also ones waiting on a full buffer) instead of blocking them forever.
                with anyio.CancelScope(shield=True):
                    await agent_input.aclose()

        connection.task = asyncio.create_task(run(), name=f"acp-http-{connection.connection_id}")

    async def _remove(self, connection: _Connection) -> None:
        self.connections.pop(connection.connection_id, None)
        connection.finish()
        await connection.to_agent.aclose()  # EOF: the agent connection closes
        if (task := connection.task) is not None:
            try:
                async with asyncio.timeout(5):
                    await asyncio.shield(task)
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def _admit(self, conn: HTTPConnection) -> str | tuple[str, int]:
        """The caller's identity, or why it is refused (reason, HTTP status).

        The Origin check comes first: browsers apply no CORS to WebSockets, and a page
        must not reach the agent even on an unauthenticated local server.
        """
        if not _origin_allowed(conn, self.allow_origins):
            return "Forbidden origin", 403
        owner = await self._caller(conn)
        return ("Unauthorized", 401) if owner is None else owner

    async def _caller(self, conn: HTTPConnection) -> str | None:
        if self.authenticate is None:
            return "anonymous"
        return await self.authenticate(conn)

    def _owned(self, connection_id: str | None, owner: str) -> _Connection | None:
        """The caller's HTTP connection (other callers' and WebSocket ones look unknown)."""
        if connection_id is None:
            return None
        connection = self.connections.get(connection_id)
        if connection is None or connection.owner != owner or connection.websocket:
            return None
        return connection

    # --- HTTP -------------------------------------------------------------------------

    async def _http(self, request: Request) -> Response:
        owner = await self._admit(request)
        if isinstance(owner, tuple):
            return _text(*owner)
        match request.method:
            case "POST":
                return await self._post(request, owner)
            case "GET":
                return self._get(request, owner)
            case "DELETE":
                connection = self._owned(request.headers.get(HEADER_CONNECTION_ID), owner)
                if connection is None:
                    return _text("Unknown Acp-Connection-Id", 404)
                await self._remove(connection)
                return _text("", 202)
            case _:
                return _text("Method Not Allowed", 405)

    @staticmethod
    async def _read_message(request: Request) -> JsonMessage | Response:
        """The POSTed JSON-RPC message, or the error response for an invalid body."""
        from starlette.responses import JSONResponse

        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != JSON_MIME_TYPE:
            return _text("Unsupported Media Type", 415)
        try:
            message = decode_json(await request.body())
        except anyenv.JsonLoadError:
            return _text("Invalid JSON", 400)
        if isinstance(message, list):
            error = {"code": -32600, "message": "JSON-RPC batches are not supported"}
            return JSONResponse({"jsonrpc": "2.0", "id": None, "error": error}, status_code=400)
        if not isinstance(message, dict):
            return _text("Invalid JSON-RPC message", 400)
        return message

    async def _post(self, request: Request, owner: str) -> Response:
        message = await self._read_message(request)
        if not isinstance(message, dict):
            return message
        connection_id = request.headers.get(HEADER_CONNECTION_ID)
        if message.get("method") == "initialize" and _is_request(message) and connection_id is None:
            return await self._initialize(message, owner)
        return await self._forward(request, message, owner, connection_id)

    async def _forward(
        self, request: Request, message: JsonMessage, owner: str, connection_id: str | None
    ) -> Response:
        """Pass a message of an existing connection to its agent (202)."""
        if connection_id is None:
            return _text("Missing Acp-Connection-Id", 400)
        connection = self._owned(connection_id, owner)
        if connection is None or connection.closed:
            return _text("Unknown Acp-Connection-Id", 404)
        connection.seen()
        header_session = request.headers.get(HEADER_SESSION_ID)
        if _is_response(message):
            error = self._route_client_response(connection, message, header_session)
        else:
            error = self._route_client_message(connection, message, header_session)
        if error is not None:
            return _text(error, 400)
        try:
            await connection.send_to_agent(message)
        except ConnectionError:
            return _text("Unknown Acp-Connection-Id", 404)
        return _text("", 202)

    @staticmethod
    def _route_client_message(
        connection: _Connection, message: JsonMessage, header_session: str | None
    ) -> str | None:
        params_session = _params_session_id(message)
        method = message.get("method")
        needs_header = method in SESSION_SCOPED_METHODS or params_session is not None
        if needs_header and header_session is None:
            return "Missing Acp-Session-Id"
        if (
            header_session is not None
            and params_session is not None
            and header_session != params_session
        ):
            return "Mismatched Acp-Session-Id"
        route = header_session or params_session
        if route is not None:
            connection.known_sessions.add(route)
        if _is_request(message) and (key := _id_key(message["id"])) is not None:
            connection.pending_routes[key] = None if method == "session/load" else route
        return None

    @staticmethod
    def _route_client_response(
        connection: _Connection, message: JsonMessage, header_session: str | None
    ) -> str | None:
        key = _id_key(message["id"]) if "id" in message else None
        if key is None or key not in connection.client_response_routes:
            return None
        route = connection.client_response_routes[key]
        if route is not None and header_session is None:
            return "Missing Acp-Session-Id"
        if route is not None and header_session != route:
            return "Mismatched Acp-Session-Id"
        del connection.client_response_routes[key]
        return None

    async def _initialize(self, message: JsonMessage, owner: str) -> Response:
        from starlette.responses import JSONResponse

        connection, agent_input = self._open(owner)
        connection.initial_response = asyncio.get_running_loop().create_future()
        output = self._output(connection, connection.deliver)
        self._start(connection, _AgentInput(agent_input), output)
        committed = False
        try:
            try:
                await connection.send_to_agent(message)
                async with asyncio.timeout(INITIALIZE_TIMEOUT_SECONDS):
                    response = await connection.initial_response
            except (TimeoutError, ConnectionError) as exc:
                error = {"code": -32603, "message": "Initialize failed", "data": str(exc)}
                body = {"jsonrpc": "2.0", "id": message.get("id"), "error": error}
                return JSONResponse(body, status_code=500)
            connection.initial_response = None
            if "error" in response:
                return JSONResponse(response, status_code=200)
            committed = True
            connection.seen()
            headers = {"Acp-Connection-Id": connection.connection_id}
            return JSONResponse(response, status_code=200, headers=headers)
        finally:
            if not committed:
                with anyio.CancelScope(shield=True):
                    await self._remove(connection)

    def _get(self, request: Request, owner: str) -> Response:
        if EVENT_STREAM_MIME_TYPE not in request.headers.get("accept", "").lower():
            return _text("Not Acceptable", 406)
        connection_id = request.headers.get(HEADER_CONNECTION_ID)
        if connection_id is None:
            return _text("Missing Acp-Connection-Id", 400)
        connection = self._owned(connection_id, owner)
        if connection is None:
            return _text("Unknown Acp-Connection-Id", 404)
        session_id = request.headers.get(HEADER_SESSION_ID)
        if session_id is not None:
            connection.known_sessions.add(session_id)
        stream = (
            connection.connection_stream
            if session_id is None
            else connection.session_stream(session_id)
        )
        if stream.has_receiver:
            return _text("Outbound stream already has an active receiver", 409)
        return _event_stream(stream, connection.open_stream(stream))

    # --- WebSocket --------------------------------------------------------------------

    async def _websocket(self, websocket: WebSocket) -> None:
        from starlette.websockets import WebSocketDisconnect

        owner = await self._admit(websocket)
        if isinstance(owner, tuple):
            await _deny(websocket, *owner)
            return
        connection, agent_input = self._open(owner, websocket=True)

        # Everything goes out on the socket in order; using the connection stream means
        # ending the connection (agent gone, client stalled) also closes the socket.
        outbox = connection.connection_stream
        outbox.has_receiver = True
        sender: asyncio.Task[None] | None = None
        try:

            def deliver(message: JsonMessage) -> None:
                outbox.push(anyenv.dump_json(message))

            self._start(connection, _AgentInput(agent_input), self._output(connection, deliver))
            await websocket.accept(
                headers=[(b"acp-connection-id", connection.connection_id.encode())]
            )

            async def pump_out() -> None:
                while (text := await outbox.receive(KEEPALIVE_SECONDS)) is not None:
                    if text:  # "" is a keep-alive tick; the socket pings by itself
                        await websocket.send_text(text)
                await websocket.close()

            sender = asyncio.create_task(pump_out())
            while True:
                frame = await websocket.receive()
                if frame["type"] == "websocket.disconnect":
                    break
                text = frame.get("text")
                if text is None:
                    continue  # Binary frames are ignored
                try:
                    message = decode_json(text)
                except anyenv.JsonLoadError:
                    continue
                if isinstance(message, list):
                    error = {"code": -32600, "message": "JSON-RPC batches are not supported"}
                    outbox.push(anyenv.dump_json({"jsonrpc": "2.0", "id": None, "error": error}))
                    continue
                if isinstance(message, dict):
                    await connection.send_to_agent(message)
        except WebSocketDisconnect, ConnectionError:
            pass  # The client or the agent left
        finally:
            with anyio.CancelScope(shield=True):
                outbox.finish()
                if sender is not None:
                    sender.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await sender
                await self._remove(connection)


def uvicorn_server(
    acp: AcpHttpServer, app: Starlette, *, host: str, port: int, log_level: str
) -> uvicorn.Server:
    """A uvicorn server for ``app`` (of ``acp``) that ends the connections on shutdown.

    uvicorn's shutdown waits for open responses, and a client keeps its SSE streams open
    all the time: only :meth:`AcpHttpServer.close` ends them.
    """
    import uvicorn

    class Server(uvicorn.Server):
        async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
            closing = asyncio.create_task(acp.close())
            try:
                await super().shutdown(sockets)
            finally:
                await closing

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level=log_level,
        ws_max_size=MAX_MESSAGE_BYTES,
        timeout_graceful_shutdown=SHUTDOWN_TIMEOUT_SECONDS,
    )
    return Server(config)
