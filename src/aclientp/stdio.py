import asyncio
from collections import deque
import contextlib
from contextlib import asynccontextmanager
import logging
import os
import queue
import sys
import threading
from typing import TYPE_CHECKING, Any, Self

import anyenv
import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream
from pydantic import BaseModel, ValidationError
from stdiorpc import (
    ChannelClosedError,
    Framing,
    IncomingRpcMessage,
    JsonRpcChannel,
    RpcError,
    RpcRequest,
)

from aclientp._json import decode_json
from aclientp.agent.connection import AgentSideConnection
from aclientp.client.connection import ClientSideConnection
from aclientp.connection import (
    CANCEL_REQUEST_METHOD,
    Connection,
    _error_data,
    current_request_id,
)
from aclientp.exceptions import RequestError, validation_error_data
from aclientp.transports import (
    _make_stderr_callback,
    _merge_environment,
    _StdioChannelProcess,
    spawn_stdio_transport,
)
from aclientp.ws_transport import MAX_MESSAGE_BYTES


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Mapping
    from pathlib import Path

    from anyio.abc import Process

    from aclientp.agent.protocol import Agent
    from aclientp.client.protocol import Client
    from aclientp.connection import MethodHandler, NotificationFilter, RequestId, StreamObserver

logger = logging.getLogger(__name__)


class StdinStream(ByteReceiveStream):
    """Stdin as a ByteReceiveStream, read by a daemon thread.

    A blocking read cannot be interrupted. In the default executor it would keep
    ``asyncio.run`` from returning until the client sends data or closes the pipe, so an
    agent could not exit on its own (on a fatal error or a signal) while the client
    keeps stdin open. A daemon thread does not hold the interpreter. It reads the file
    descriptor (``os.read``), not ``sys.stdin.buffer``: a daemon thread blocked inside
    the buffered reader would hold its lock at interpreter shutdown, which is fatal.
    """

    def __init__(self, fd: int | None = None) -> None:
        """Read from file descriptor ``fd`` (default: stdin's)."""
        self._fd = fd
        self._requests: queue.SimpleQueue[tuple[asyncio.AbstractEventLoop, int]] = (
            queue.SimpleQueue()
        )
        self._waiters: deque[tuple[asyncio.Future[bytes], int]] = deque()
        self._thread: threading.Thread | None = None
        self._reading = False
        self._eof = False
        self._unclaimed = b""  # Read for a receive() that was cancelled meanwhile

    async def receive(self, max_bytes: int = 65536) -> bytes:
        """Read up to ``max_bytes``, returning as soon as any data is available."""
        if self._unclaimed:
            data, self._unclaimed = self._unclaimed[:max_bytes], self._unclaimed[max_bytes:]
            return data
        if self._eof:
            raise anyio.EndOfStream
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bytes] = loop.create_future()
        self._waiters.append((future, max_bytes))
        self._schedule_read(loop, max_bytes)
        data = await future
        if not data:
            raise anyio.EndOfStream
        return data

    def _schedule_read(self, loop: asyncio.AbstractEventLoop, max_bytes: int) -> None:
        if self._reading or self._eof:
            return
        if self._thread is None:
            fd = sys.stdin.fileno() if self._fd is None else self._fd
            self._thread = threading.Thread(
                target=self._read_loop, args=(fd,), name="acp-stdin", daemon=True
            )
            self._thread.start()
        self._reading = True
        self._requests.put((loop, max_bytes))

    def _read_loop(self, fd: int) -> None:
        while True:
            loop, max_bytes = self._requests.get()
            try:
                # Returns as soon as any data is available (up to max_bytes)
                data = os.read(fd, max_bytes)
            except Exception as exc:  # noqa: BLE001
                self._deliver(loop, None, exc)
                continue
            self._deliver(loop, data, None)
            if not data:
                return

    def _deliver(
        self, loop: asyncio.AbstractEventLoop, data: bytes | None, exc: Exception | None
    ) -> None:
        with contextlib.suppress(RuntimeError):  # The event loop is closed
            loop.call_soon_threadsafe(self._on_read, data, exc)

    def _on_read(self, data: bytes | None, exc: Exception | None) -> None:
        self._reading = False
        if exc is not None:
            while self._waiters:
                waiter, _ = self._waiters.popleft()
                if not waiter.cancelled():
                    waiter.set_exception(exc)
                    break
        elif not data:
            self._eof = True
            while self._waiters:
                waiter, _ = self._waiters.popleft()
                if not waiter.cancelled():
                    waiter.set_result(b"")
            return
        else:
            self._unclaimed += data
            while self._unclaimed and self._waiters:
                waiter, max_bytes = self._waiters.popleft()
                if waiter.cancelled():
                    continue
                chunk, self._unclaimed = self._unclaimed[:max_bytes], self._unclaimed[max_bytes:]
                waiter.set_result(chunk)
        # Drop any cancelled waiters left at the head and continue reading if needed.
        while self._waiters and self._waiters[0][0].cancelled():
            self._waiters.popleft()
        if self._waiters:
            waiter, max_bytes = self._waiters[0]
            self._schedule_read(waiter.get_loop(), max_bytes)

    async def aclose(self) -> None:
        """Close is a no-op for stdin."""


class StdoutStream(ByteSendStream):
    """Wrapper for stdout that implements ByteSendStream interface."""

    async def send(self, item: bytes) -> None:
        """Write bytes to stdout.

        Raises:
            anyio.BrokenResourceError: The reader of stdout went away (broken pipe).
        """
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, self._write, item)
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise anyio.BrokenResourceError from exc

    def _write(self, data: bytes) -> None:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()

    async def aclose(self) -> None:
        """Close is a no-op for stdout."""


async def stdio_streams() -> tuple[StdinStream, StdoutStream]:
    """Create stdio anyio-compatible streams (cross-platform).

    Returns (stdin, stdout) as byte stream wrappers compatible with
    ByteReceiveStream and ByteSendStream interfaces.

    stdout then carries the protocol: an unconfigured structlog (which prints to stdout)
    is pointed at stderr, so log lines do not end up between the messages.
    """
    keep_logs_off_stdout()
    return StdinStream(), StdoutStream()


def keep_logs_off_stdout() -> None:
    """Send structlog's output to stderr unless the application configured structlog."""
    import structlog

    if not structlog.is_configured():
        structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))


def _encode_json_bytes(value: Any) -> bytes:
    if isinstance(value, BaseModel):
        return value.model_dump_json(by_alias=True, exclude_none=True).encode()
    return anyenv.dump_json(value).encode()


def _log_skipped_frame(reason: str, preview: bytes) -> None:
    logger.warning("Skipping JSON-RPC frame (%s): %.200r", reason, preview)


class StdioRpcConnection:
    """``aclientp.Connection``-compatible adapter backed directly by ``stdiorpc.JsonRpcChannel``."""

    def __init__(self, handler: MethodHandler, channel: JsonRpcChannel) -> None:
        self._handler = handler
        self._channel = channel
        self._closing: asyncio.Task[object] | None = None

    def _on_skipped(self, reason: str, preview: bytes) -> None:
        _log_skipped_frame(reason, preview)
        if reason == "oversized" and self._closing is None and not self._channel.closed:
            self._closing = asyncio.create_task(self.close())

    @classmethod
    def _wrap_handler(cls, handler: MethodHandler) -> Callable[[IncomingRpcMessage], Any]:
        async def _rpc_handler(msg: IncomingRpcMessage) -> bytes | None:
            params = decode_json(msg.params) if msg.params is not None else None
            if isinstance(msg, RpcRequest):
                token = current_request_id.set(msg.id)
                try:
                    result = await handler(msg.method, params, False)
                except RequestError as exc:
                    try:
                        data = _encode_json_bytes(exc.data) if exc.data is not None else None
                    except Exception:
                        logger.exception("Failed to encode error data for %s", msg.method)
                        raise RpcError.internal_error(
                            data=b'{"details":"<unserializable response>"}'
                        ) from exc
                    raise RpcError(exc.code, str(exc), data=data) from exc
                except ValidationError as exc:
                    data = _encode_json_bytes(validation_error_data(exc))
                    raise RpcError.invalid_params(data=data) from exc
                except Exception as exc:
                    logger.exception("Unhandled error while handling request %s", msg.method)
                    err_data = _encode_json_bytes(_error_data(exc))
                    raise RpcError.internal_error(data=err_data) from exc
                finally:
                    current_request_id.reset(token)
                if result is None:
                    return b"null"
                try:
                    return _encode_json_bytes(result)
                except Exception as exc:
                    logger.exception("Failed to encode response for %s", msg.method)
                    raise RpcError.internal_error(
                        data=b'{"details":"<unserializable response>"}'
                    ) from exc
            await handler(msg.method, params, True)
            return None

        return _rpc_handler

    @classmethod
    def spawn(
        cls,
        handler: MethodHandler,
        command: str,
        *args: str,
        env: Mapping[str, str | None] | None = None,
        cwd: str | Path | None = None,
        log_stderr: bool = False,
        stderr_log_level: int = logging.WARNING,
        on_stderr: Callable[[str], object] | None = None,
        reject_batches: bool = False,
        strict_request_ids: bool = False,
        max_frame_bytes: int = MAX_MESSAGE_BYTES,
        inherit_defaults: bool = True,
    ) -> StdioRpcConnection:
        """Spawn a subprocess and speak JSON-RPC 2.0 directly over ``stdiorpc.JsonRpcChannel``.

        ``env`` is merged over ``default_environment()`` unless ``inherit_defaults=False``
        (``env`` is then the complete environment, e.g. ``agent_environment()``).
        """
        merged_env = _merge_environment(env, inherit_defaults=inherit_defaults)
        stderr_cb = _make_stderr_callback(
            command, log=log_stderr, log_level=stderr_log_level, on_stderr=on_stderr
        )
        conn: StdioRpcConnection | None = None

        def on_skipped(reason: str, preview: bytes) -> None:
            if conn is not None:
                conn._on_skipped(reason, preview)
            else:
                _log_skipped_frame(reason, preview)

        channel = JsonRpcChannel.spawn(
            [command, *args],
            handler=cls._wrap_handler(handler),
            cwd=cwd,
            env=merged_env,
            clear_env=True,
            framing=Framing.NDJSON,
            max_frame_bytes=max_frame_bytes,
            reject_batches=reject_batches,
            strict_request_ids=strict_request_ids,
            on_stderr=stderr_cb,
            on_skipped=on_skipped,
            reject_windows_batch=False,
        )
        conn = cls(handler, channel)
        return conn

    @classmethod
    def from_fds(
        cls,
        handler: MethodHandler,
        read_fd: int,
        write_fd: int,
        *,
        reject_batches: bool = False,
        strict_request_ids: bool = False,
        max_frame_bytes: int = MAX_MESSAGE_BYTES,
    ) -> StdioRpcConnection:
        """Attach to existing Unix file descriptors (duplicates them)."""
        conn: StdioRpcConnection | None = None

        def on_skipped(reason: str, preview: bytes) -> None:
            if conn is not None:
                conn._on_skipped(reason, preview)
            else:
                _log_skipped_frame(reason, preview)

        channel = JsonRpcChannel.from_fds(
            read_fd,
            write_fd,
            handler=cls._wrap_handler(handler),
            framing=Framing.NDJSON,
            max_frame_bytes=max_frame_bytes,
            reject_batches=reject_batches,
            strict_request_ids=strict_request_ids,
            on_skipped=on_skipped,
        )
        conn = cls(handler, channel)
        return conn

    @property
    def channel(self) -> JsonRpcChannel:
        """The underlying ``stdiorpc.JsonRpcChannel``."""
        return self._channel

    @property
    def closed(self) -> bool:
        """Whether the connection was closed or the peer disconnected."""
        return self._channel.closed

    @property
    def reject_batches(self) -> bool:
        """Whether incoming JSON-RPC batch arrays are rejected with ``-32600``."""
        return self._channel.reject_batches

    @reject_batches.setter
    def reject_batches(self, value: bool) -> None:
        self._channel.reject_batches = value

    @property
    def strict_request_ids(self) -> bool:
        """Whether non-int/str request IDs are rejected with ``-32600``."""
        return self._channel.strict_request_ids

    @strict_request_ids.setter
    def strict_request_ids(self, value: bool) -> None:
        self._channel.strict_request_ids = value

    async def send_request(
        self,
        method: str,
        params: Any | None = None,
        *,
        on_answered: Callable[[dict[str, Any]], None] | None = None,
    ) -> Any:
        """Send a request and wait for the peer's response."""
        raw_params = _encode_json_bytes(params) if params is not None else None
        rpc_on_answered: Callable[[bytes | None, RpcError | None], None] | None = None
        if on_answered is not None:

            def _on_answered(result_bytes: bytes | None, err: RpcError | None) -> None:
                if err is not None:
                    msg: dict[str, Any] = {
                        "jsonrpc": "2.0",
                        "error": {
                            "code": err.code,
                            "message": err.message,
                            "data": err.parsed_data(),
                        },
                    }
                else:
                    msg = {
                        "jsonrpc": "2.0",
                        "result": decode_json(result_bytes) if result_bytes is not None else None,
                    }
                on_answered(msg)

            rpc_on_answered = _on_answered
        try:
            raw_result = await self._channel.request(
                method, raw_params, on_answered=rpc_on_answered
            )
        except RpcError as exc:
            raise RequestError(exc.code, exc.message, exc.parsed_data()) from exc
        return decode_json(raw_result)

    async def request_object(self, method: str, params: Any | None = None) -> dict[str, Any]:
        """Send a request whose result is a JSON object (``null`` becomes ``{}``)."""
        match await self.send_request(method, params):
            case None:
                return {}
            case dict() as result:
                return result
            case other:
                details = f"Expected an object result for {method}, got {type(other).__name__}"
                raise RequestError.internal_error({"details": details})

    async def send_notification(self, method: str, params: Any | None = None) -> None:
        """Send a notification and flush it to the underlying pipe.

        Raises:
            ConnectionError: The connection is closed, or the peer reads nothing for 5 seconds.
        """
        if self.closed:
            raise ChannelClosedError("Connection closed")
        raw_params = _encode_json_bytes(params) if params is not None else None
        self._channel.notify(method, raw_params)
        try:
            await self._channel.flush()
        except TimeoutError as exc:  # after stdiorpc 0.2.0; before, a ChannelClosedError
            raise ChannelClosedError(str(exc)) from exc

    async def cancel_request(self, request_id: RequestId) -> None:
        """Ask the peer to cancel an in-flight request (``$/cancel_request``)."""
        await self.send_notification(CANCEL_REQUEST_METHOD, {"requestId": request_id})

    async def wait_for_notifications(self, select: NotificationFilter | None = None) -> None:
        """Wait until matching in-flight notification handlers finish."""
        if select is None:
            await self._channel.wait_for_notifications()
            return

        def _select(method: str, raw_params: bytes | None) -> bool:
            params = decode_json(raw_params) if raw_params is not None else None
            return select(method, params)

        await self._channel.wait_for_notifications(_select)

    async def wait_closed(self) -> None:
        """Wait until the peer sends EOF or ``close()`` completes."""
        await self._channel.wait_closed()

    async def close(self, *, shutdown_timeout: float = 2.0) -> None:
        """Flush queued frames, cancel active handlers, and cleanly terminate the child."""
        with anyio.CancelScope(shield=True):
            if self._closing is not None and self._closing is not asyncio.current_task():
                await self._closing
                return
            await self._channel.close(
                flush_timeout=shutdown_timeout,
                graceful_timeout=shutdown_timeout,
                terminate_timeout=shutdown_timeout,
            )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()


@asynccontextmanager
async def spawn_stdio_connection(
    handler: MethodHandler,
    command: str,
    *args: str,
    env: Mapping[str, str | None] | None = None,
    cwd: str | Path | None = None,
    observers: list[StreamObserver] | None = None,
    log_stderr: bool = False,
    on_stderr: Callable[[str], object] | None = None,
    shutdown_timeout: float = 2.0,
    max_message_bytes: int = MAX_MESSAGE_BYTES,
) -> AsyncGenerator[tuple[Connection | StdioRpcConnection, Process]]:
    """Spawn a subprocess and bind its stdio to a low-level JSON-RPC connection.

    When ``observers`` is not set, uses ``stdiorpc.JsonRpcChannel`` directly (zero-copy
    JSON-RPC 2.0 over Rust-framed stdio); falls back to ``Connection`` when observers are
    requested.

    Args:
        handler: Method handler for the connection.
        command: The command to execute.
        *args: Arguments for the command.
        env: Environment variables merged with defaults (``None`` removes an inherited var).
        cwd: Working directory for the subprocess.
        observers: Optional stream observers.
        log_stderr: If True, log stderr output from the subprocess.
        on_stderr: Called with each stderr line (read in background).
        shutdown_timeout: Timeout for graceful shutdown.
        max_message_bytes: Largest message accepted from the subprocess. A larger one
            ends the connection: it may be a response, and its request would wait forever.
    """
    if observers is None:
        conn = StdioRpcConnection.spawn(
            handler,
            command,
            *args,
            env=env,
            cwd=cwd,
            log_stderr=log_stderr,
            on_stderr=on_stderr,
            max_frame_bytes=max_message_bytes,
        )
        process = _StdioChannelProcess(conn.channel)
        try:
            yield conn, process
        finally:
            await conn.close(shutdown_timeout=shutdown_timeout)
        return

    async with spawn_stdio_transport(
        command,
        *args,
        env=env,
        cwd=cwd,
        shutdown_timeout=shutdown_timeout,
        log_stderr=log_stderr,
        on_stderr=on_stderr,
        max_message_bytes=max_message_bytes,
    ) as (reader, writer, process):
        stream_conn = Connection(handler, writer, reader, observers=observers)
        try:
            yield stream_conn, process
        finally:
            with anyio.CancelScope(shield=True):  # see spawn_stdio_transport
                await stream_conn.close()


@asynccontextmanager
async def spawn_agent_process(
    to_client: Callable[[Agent], Client],
    command: str,
    *args: str,
    env: Mapping[str, str | None] | None = None,
    cwd: str | Path | None = None,
    log_stderr: bool = False,
    **connection_kwargs: Any,
) -> AsyncGenerator[tuple[ClientSideConnection, Process]]:
    """Spawn an ACP agent subprocess and return a ClientSideConnection to it.

    Args:
        to_client: Factory function that creates a Client from an Agent.
        command: The command to execute.
        *args: Arguments for the command.
        env: Environment variables for the subprocess.
        cwd: Working directory for the subprocess.
        log_stderr: If True, log stderr output from the subprocess.
        **connection_kwargs: Additional arguments for ClientSideConnection.
    """
    async with spawn_stdio_transport(
        command,
        *args,
        env=env,
        cwd=cwd,
        log_stderr=log_stderr,
    ) as (reader, writer, process):
        conn = ClientSideConnection(to_client, writer, reader, **connection_kwargs)
        try:
            yield conn, process
        finally:
            with anyio.CancelScope(shield=True):  # see spawn_stdio_transport
                await conn.close()


@asynccontextmanager
async def spawn_client_process(
    to_agent: Callable[[AgentSideConnection], Agent],
    command: str,
    *args: str,
    env: Mapping[str, str | None] | None = None,
    cwd: str | Path | None = None,
    log_stderr: bool = False,
    **connection_kwargs: Any,
) -> AsyncGenerator[tuple[AgentSideConnection, Process]]:
    """Spawn an ACP client subprocess and return an AgentSideConnection to it.

    Args:
        to_agent: Factory function that creates an Agent from an AgentSideConnection.
        command: The command to execute.
        *args: Arguments for the command.
        env: Environment variables for the subprocess.
        cwd: Working directory for the subprocess.
        log_stderr: If True, log stderr output from the subprocess.
        **connection_kwargs: Additional arguments for AgentSideConnection.
    """
    async with spawn_stdio_transport(
        command,
        *args,
        env=env,
        cwd=cwd,
        log_stderr=log_stderr,
    ) as (reader, writer, process):
        conn = AgentSideConnection(to_agent, writer, reader, **connection_kwargs)
        try:
            yield conn, process
        finally:
            with anyio.CancelScope(shield=True):  # see spawn_stdio_transport
                await conn.close()


async def run_agent(
    agent: Agent | Callable[[AgentSideConnection], Agent],
    input_stream: ByteSendStream | None = None,
    output_stream: ByteReceiveStream | None = None,
    **connection_kwargs: Any,
) -> None:
    """Run an ACP agent over stdio or provided streams.

    This is the recommended entry point for running agents. It handles stream
    setup and connection lifecycle automatically, and returns once the client
    disconnects (or raises when cancelled).

    Args:
        agent: An Agent implementation or a factory callable that takes
            an AgentSideConnection and returns an Agent. Using a factory allows
            the agent to access the connection for client communication.
        input_stream: ByteSendStream the agent writes to (defaults to stdout).
        output_stream: ByteReceiveStream the agent reads from (defaults to stdin).
        **connection_kwargs: Additional keyword arguments for AgentSideConnection.

    Example with direct agent:
        ```python
        class MyAgent(Agent):
            async def initialize(self, params: InitializeRequest) -> InitializeResponse:
                return InitializeResponse(protocol_version=params.protocol_version)
            # ... implement protocol methods ...

        await run_agent(MyAgent())
        ```

    Example with factory:
        ```python
        class MyAgent(Agent):
            def __init__(self, connection: AgentSideConnection):
                self.connection = connection
            # ... implement protocol methods ...

        def create_agent(conn: AgentSideConnection) -> MyAgent:
            return MyAgent(conn)

        await run_agent(create_agent)
        ```
    """
    if (input_stream is None) != (output_stream is None):
        msg = "Pass both input_stream and output_stream, or neither to use stdio"
        raise ValueError(msg)
    if input_stream is None or output_stream is None:
        output_stream, input_stream = await stdio_streams()

    conn = AgentSideConnection(agent, input_stream, output_stream, **connection_kwargs)
    try:
        await conn.wait_closed()
    finally:
        with anyio.CancelScope(shield=True):
            await conn.close()


def connect_to_agent(
    client: Client,
    input_stream: ByteSendStream,
    output_stream: ByteReceiveStream,
    **connection_kwargs: Any,
) -> ClientSideConnection:
    """Create a ClientSideConnection to an ACP agent.

    This is the recommended entry point for client-side connections.

    Args:
        client: The client implementation.
        input_stream: ByteSendStream for sending to the agent.
        output_stream: ByteReceiveStream for receiving from the agent.
        **connection_kwargs: Additional keyword arguments for ClientSideConnection.

    Returns:
        A ClientSideConnection connected to the agent.
    """

    # Create a factory that ignores the connection parameter
    def client_factory(connection: Agent) -> Client:
        return client

    return ClientSideConnection(client_factory, input_stream, output_stream, **connection_kwargs)
