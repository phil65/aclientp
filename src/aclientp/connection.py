"""ACP Connection."""

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from contextvars import ContextVar
from dataclasses import dataclass
import inspect
from typing import TYPE_CHECKING, Any, Literal, Self, TypeIs

import anyenv
import anyio
from pydantic import BaseModel, ValidationError
import structlog

from aclientp.exceptions import RequestError
from aclientp.task import (
    DefaultMessageDispatcher,
    InMemoryMessageQueue,
    InMemoryMessageStateStore,
    MessageSender,
    RpcTask,
    TaskSupervisor,
)


if TYPE_CHECKING:
    from anyio.abc import ByteReceiveStream, ByteSendStream

    from aclientp.task import MessageDispatcher, MessageQueue, MessageStateStore


JsonValue = Any
MethodHandler = Callable[[str, JsonValue | None, bool], Awaitable[JsonValue | None]]
NotificationFilter = Callable[[str, JsonValue | None], bool]
"""Selects notifications by ``(method, params)``."""

RequestId = int | str


logger = structlog.get_logger(__name__)

CANCEL_REQUEST_METHOD = "$/cancel_request"
_LOG_LINE_LIMIT = 500

# The completion future of the notification handled by the current task, if any.
_current_notification: ContextVar[asyncio.Future[None] | None] = ContextVar(
    "acp_current_notification", default=None
)
current_request_id: ContextVar[Any] = ContextVar("acp_current_request_id", default=None)
"""The ID of the request being handled (as received), for handlers that check it."""


StreamDirection = Literal["incoming", "outgoing"]


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """A message seen on the stream, passed to observers.

    ``message`` is the connection's own dict, not a copy (copying every message, file
    contents and images included, cost more than the observers did): treat it as
    read-only, and copy it before keeping it past the call or changing it.
    """

    direction: StreamDirection
    message: dict[str, Any]


StreamObserver = Callable[[StreamEvent], Coroutine[Any, Any, None] | None]


def is_request_id(value: Any) -> TypeIs[RequestId]:
    """Whether ``value`` is a JSON-RPC request id usable for correlation.

    ``bool`` is excluded explicitly: Python would otherwise alias ``true`` with ``1``.
    """
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


class Connection:
    """Minimal JSON-RPC 2.0 connection over newline-delimited JSON frames.

    Using anyio streams for cross-platform compatibility.

    - Outgoing messages always include {"jsonrpc": "2.0"}
    - Requests and notifications are dispatched to a single async handler
    - Responses resolve pending futures by id
    - Malformed frames from the peer are logged and skipped, never fatal
    - Once the peer disconnects or the connection is closed, pending requests fail
      and new sends raise ``ConnectionError``

    Ordering: notifications run concurrently (each in its own task, started in the
    order received), but a request only returns (or raises the peer's error) once the
    notifications received before its response have been handled. A caller sees the
    effects of everything the peer sent before answering, e.g. a turn's or a replay's
    updates before the response that ends it. Not waited for: the notification the
    calling task itself handles (a handler sending a request), and notifications
    received after the response. A notification handler that waits for something the
    caller only does after its request returns would deadlock.
    """

    def __init__(
        self,
        handler: MethodHandler,
        writer: ByteSendStream,
        reader: ByteReceiveStream,
        *,
        queue: MessageQueue | None = None,
        state_store: MessageStateStore | None = None,
        dispatcher_type: type[MessageDispatcher] | None = None,
        sender_type: type[MessageSender] | None = None,
        observers: list[StreamObserver] | None = None,
        reject_batches: bool = False,
        strict_request_ids: bool = False,
    ) -> None:
        self._handler = handler
        # ACP v2: answer a JSON array (a JSON-RPC batch) with a single -32600 instead
        # of skipping it, and reject requests whose ID is not a string or integer.
        self.reject_batches = reject_batches
        self.strict_request_ids = strict_request_ids
        self._writer = writer
        self._reader = reader
        self._next_request_id = 0
        self._state = state_store or InMemoryMessageStateStore()
        self._tasks = TaskSupervisor(source="acp.Connection", error_handlers=[self._on_task_error])
        self._queue = queue or InMemoryMessageQueue()
        self._closed = False
        self._disconnected = asyncio.Event()
        self._observers: list[StreamObserver] = list(observers or [])
        # Incoming requests queued or currently being handled, for `$/cancel_request`
        self._inflight: dict[
            RequestId, asyncio.Task[dict[str, Any]] | Literal["queued", "cancelled"]
        ] = {}
        # Notifications received but not handled yet, with their (method, params)
        self._pending_notifications: dict[asyncio.Future[None], tuple[str, JsonValue | None]] = {}
        # Requests sent and not answered yet; per answered one, the notifications that
        # were pending when its response came
        self._awaiting: set[int] = set()
        self._handled_before: dict[int, set[asyncio.Future[None]]] = {}
        self._on_answered: dict[int, Callable[[dict[str, Any]], None]] = {}
        sender_type = sender_type or MessageSender
        self._sender = sender_type(self._writer, self._tasks)
        dispatcher_type = dispatcher_type or DefaultMessageDispatcher
        self._dispatcher = dispatcher_type(
            queue=self._queue,
            supervisor=self._tasks,
            store=self._state,
            request_runner=self._run_request,
            notification_runner=self._run_notification,
        )
        self._dispatcher.start()
        self._recv_task = self._tasks.create(
            self._receive_loop(),
            name="acp.Connection.receive",
            on_error=self._on_receive_error,
        )

    @property
    def closed(self) -> bool:
        """Whether the connection was closed or the peer disconnected."""
        return self._closed or self._disconnected.is_set()

    async def close(self) -> None:
        """Stop the receive loop and cancel any in-flight handler tasks.

        Messages already queued for sending (e.g. ``$/cancel_request``) are flushed
        first. A handler may close its own connection; no response is guaranteed
        for the request it is handling.
        """
        if self._closed:
            return
        self._closed = True
        with anyio.CancelScope(shield=True):
            try:
                await self._dispatcher.stop()
                await self._sender.close()
            finally:
                try:
                    await self._tasks.shutdown()
                finally:
                    self._disconnect(ConnectionError("Connection closed"))

    async def wait_closed(self) -> None:
        """Wait until the peer disconnected (EOF) or the connection was closed."""
        await self._disconnected.wait()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def send_request(
        self,
        method: str,
        params: JsonValue | None = None,
        *,
        on_answered: Callable[[dict[str, Any]], None] | None = None,
    ) -> Any:
        """Send a request and wait for the peer's response.

        Returns (or raises the peer's error) once the notifications received before the
        response have been handled (see the class docs). Cancelling the caller sends
        ``$/cancel_request`` for a request still in flight.

        ``on_answered`` is called with the response message as soon as it is read,
        before any later message is handled (the caller resumes only once the earlier
        notifications were handled, and later messages may be handled meanwhile).

        Raises:
            RequestError: The peer answered with an error.
            ConnectionError: The connection is closed or got closed before a response.
        """
        self._raise_if_closed()
        request_id = self._next_request_id
        self._next_request_id += 1
        future = self._state.register_outgoing(request_id, method)
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:  # JSON-RPC allows omitting params, not ``null``
            payload["params"] = params
        self._awaiting.add(request_id)
        if on_answered is not None:
            self._on_answered[request_id] = on_answered
        try:
            await self._sender.send(payload)
            self._notify_observers("outgoing", payload)
            try:
                return await future
            finally:  # Answered (result or error): first what the peer sent before
                self._awaiting.discard(request_id)
                if (before := self._handled_before.pop(request_id, None)) is not None:
                    await self._wait_handled(before)
        except BaseException as exc:
            answered = future.done() and not future.cancelled()
            future.cancel()  # Nobody waits for it anymore
            if not answered:
                self._state.reject_outgoing(request_id, RequestError.request_cancelled())
                # A request cancelled while queued for sending still gets written.
                if isinstance(exc, asyncio.CancelledError):
                    self._send_cancel_request(request_id)
            raise
        finally:
            self._awaiting.discard(request_id)
            self._handled_before.pop(request_id, None)
            self._on_answered.pop(request_id, None)

    async def request_object(self, method: str, params: JsonValue | None = None) -> dict[str, Any]:
        """Send a request whose result is a JSON object, as for all ACP methods.

        A ``null`` result is treated as an empty object.

        Raises:
            RequestError: The peer answered with an error or a non-object result.
            ConnectionError: The connection is closed or got closed before a response.
        """
        match await self.send_request(method, params):
            case None:
                return {}
            case dict() as result:
                return result
            case other:
                details = f"Expected an object result for {method}, got {type(other).__name__}"
                raise RequestError.internal_error({"details": details})

    async def send_notification(self, method: str, params: JsonValue | None = None) -> None:
        """Send a notification.

        Raises:
            ConnectionError: The connection is closed.
        """
        self._raise_if_closed()
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:  # JSON-RPC allows omitting params, not ``null``
            payload["params"] = params
        await self._sender.send(payload)
        self._notify_observers("outgoing", payload)

    async def cancel_request(self, request_id: RequestId) -> None:
        """Ask the peer to cancel a request this side issued (``$/cancel_request``)."""
        await self.send_notification(CANCEL_REQUEST_METHOD, {"requestId": request_id})

    async def wait_for_notifications(self, select: NotificationFilter | None = None) -> None:
        """Wait until the notifications received so far have been handled.

        Requests already wait for the notifications received before their response
        (see the class docs); this waits for all received so far, e.g. before acting on
        a notification. Notifications received later, and the one handled by the
        calling task, are not waited for.

        Args:
            select: Only wait for notifications matching this ``(method, params)`` filter.
        """
        pending = {
            done
            for done, (method, params) in self._pending_notifications.items()
            if select is None or select(method, params)
        }
        await self._wait_handled(pending)

    async def _wait_handled(self, notifications: set[asyncio.Future[None]]) -> None:
        """Wait until ``notifications`` are handled (except the calling task's own)."""
        current = _current_notification.get()
        if pending := {done for done in notifications if done is not current and not done.done()}:
            await asyncio.wait(pending)

    def _send_cancel_request(self, request_id: RequestId) -> None:
        """Enqueue ``$/cancel_request`` without awaiting, so it survives cancellation."""
        if self.closed:
            return
        payload = {
            "jsonrpc": "2.0",
            "method": CANCEL_REQUEST_METHOD,
            "params": {"requestId": request_id},
        }
        try:
            written = self._sender.send_nowait(payload)
        except ConnectionError:
            return
        self._notify_observers("outgoing", payload)

        def _log_failure(fut: asyncio.Future[None]) -> None:
            if not fut.cancelled() and (exc := fut.exception()) is not None:
                logger.debug("Failed to send $/cancel_request", request_id=request_id, exc=exc)

        written.add_done_callback(_log_failure)

    def _handle_cancel_request(self, params: Any) -> None:
        if not isinstance(params, dict) or not is_request_id(request_id := params.get("requestId")):
            return
        # Unknown or already answered requests are ignored, as required by the spec.
        entry = self._inflight.get(request_id)
        if entry == "queued":
            self._inflight[request_id] = "cancelled"
        elif isinstance(entry, asyncio.Task):
            entry.cancel()

    async def _receive_loop(self) -> None:
        """Read newline-delimited JSON messages.

        Frames are split on bytes, so there is no 64KB line limit (unlike asyncio's
        readline()) and a UTF-8 sequence split across chunks stays whole.
        """
        # Parts of the incomplete frame; only new chunks are searched for newlines,
        # so a large frame is reassembled in linear time.
        pending: list[bytes] = []
        try:
            async for chunk in self._reader:
                if b"\n" not in chunk:
                    pending.append(chunk)
                    continue
                first, *rest = chunk.split(b"\n")
                pending.append(first)
                await self._handle_frame(b"".join(pending))
                *complete, last = rest
                for frame in complete:
                    await self._handle_frame(frame)
                pending = [last] if last else []
            # A final frame without trailing newline
            await self._handle_frame(b"".join(pending))
        except asyncio.CancelledError:
            return
        except anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream:
            pass
        # EOF / closed: reject in-flight requests so callers get an error
        # instead of hanging forever (e.g. subprocess crash during initialize).
        self._disconnect(ConnectionError("Connection closed: remote end sent EOF"))

    async def _handle_frame(self, frame: bytes) -> None:
        try:
            line = frame.decode()
        except UnicodeDecodeError:
            # Skipped like any malformed frame (replacing the bytes would deliver
            # corrupted strings), instead of killing the connection.
            logger.warning(
                "Skipping JSON-RPC frame that is not UTF-8", line=repr(frame[:_LOG_LINE_LIMIT])
            )
            return
        await self._handle_line(line)

    async def _handle_line(self, line: str) -> None:
        if self.reject_batches and _is_batch(line):
            await self._reply_error(None, RequestError.invalid_request({"details": "batch"}))
            return
        if message := self._decode_line(line):
            self._notify_observers("incoming", message)
            await self._process_message(message)

    async def _reply_error(self, request_id: RequestId | None, error: RequestError) -> None:
        payload = {"jsonrpc": "2.0", "id": request_id, "error": error.to_error_obj()}
        try:
            await self._sender.send(payload)
        except ConnectionError:
            if not self.closed:
                raise
            return
        self._notify_observers("outgoing", payload)

    def _decode_line(self, line: str) -> dict[str, Any] | None:
        """Decode one frame, returning None for blank or malformed ones.

        Like the Rust and TypeScript SDKs, malformed frames are skipped rather than
        answered, so a peer printing stray output to stdout cannot break the session.
        """
        if not (line := line.strip()):
            return None
        try:
            message = anyenv.load_json(line)
        except anyenv.JsonLoadError:
            logger.warning("Skipping unparsable JSON-RPC frame", line=line[:_LOG_LINE_LIMIT])
            return None
        if not isinstance(message, dict) or not message:
            # Includes batches, which ACP does not use.
            logger.warning("Skipping non-object JSON-RPC frame", line=line[:_LOG_LINE_LIMIT])
            return None
        return message

    async def _process_message(self, message: dict[str, Any]) -> None:
        if self._closed:
            # close() stops the dispatcher before the receive loop is cancelled; lines
            # read in between are dropped instead of published into the closed queue.
            return
        match message:
            case {"method": str() as method, **rest} if "id" not in rest:
                if method == CANCEL_REQUEST_METHOD:
                    self._handle_cancel_request(message.get("params"))
                    return
                done = asyncio.get_running_loop().create_future()
                self._pending_notifications[done] = (method, message.get("params"))
                await self._queue.publish(RpcTask("notification", message, done))
            case {"method": str(), "id": request_id}:
                if self.strict_request_ids and not is_request_id(request_id):
                    error = RequestError.invalid_request({"details": "ID must be string/int"})
                    await self._reply_error(None, error)
                    return
                if is_request_id(request_id):
                    self._inflight[request_id] = "queued"
                await self._queue.publish(RpcTask("request", message))
            case {"method": _, "id": request_id}:  # A request whose method is no string
                error = RequestError.invalid_request({"details": "method must be a string"})
                await self._reply_error(request_id if is_request_id(request_id) else None, error)
            case {"id": _} if "result" in message or "error" in message:
                self._handle_response(message)
            case _:
                logger.warning("Ignoring invalid JSON-RPC message", message=message)

    def _notify_observers(self, direction: StreamDirection, message: dict[str, Any]) -> None:
        if not self._observers:
            return
        event = StreamEvent(direction, message)
        for observer in list(self._observers):
            try:
                result = observer(event)
            except Exception:
                logger.exception("Stream observer failed")
                continue
            if inspect.isawaitable(result) and not self._tasks.closed:
                name = f"acp.Connection.observer.{direction}"
                # A Future or other awaitable is not a coroutine `create_task` accepts
                coro = result if inspect.iscoroutine(result) else _await(result)
                self._tasks.create(coro, name=name, on_error=self._on_observer_error)

    def _on_observer_error(self, task: asyncio.Task[Any], exc: BaseException) -> None:
        logger.error("Stream observer coroutine failed", exc_info=exc)

    async def _run_request(self, task: RpcTask) -> dict[str, Any]:
        """Run a request handler and send its response.

        The handler runs in its own task, so ``$/cancel_request`` can cancel it without
        also cancelling delivery of the response the peer still expects.
        """
        message = task.message
        request_id = message["id"]
        if is_request_id(request_id) and self._inflight.get(request_id) == "cancelled":
            del self._inflight[request_id]
            err = RequestError.request_cancelled()
            payload = {"jsonrpc": "2.0", "id": request_id, "error": err.to_error_obj()}
        else:
            handler = self._tasks.create(
                self._execute_request(message), name="acp.Connection.handler"
            )
            if is_request_id(request_id):
                self._inflight[request_id] = handler

                def _forget(done: asyncio.Task[dict[str, Any]]) -> None:
                    if self._inflight.get(request_id) is done:
                        del self._inflight[request_id]

                handler.add_done_callback(_forget)
            # Unlike `await handler`, this does not re-raise the handler's cancellation.
            await asyncio.wait({handler})
            if handler.cancelled():  # By `$/cancel_request` or from inside the handler
                err = RequestError.request_cancelled()
                payload = {"jsonrpc": "2.0", "id": request_id, "error": err.to_error_obj()}
            else:
                payload = handler.result()
        try:
            try:
                await self._sender.send(payload)
            except ConnectionError:
                raise
            except Exception:  # Not encodable: the peer still gets an answer
                logger.exception("Failed to encode response", request_id=request_id)
                details = {"details": "<unserializable response>"}
                error = RequestError.internal_error(details).to_error_obj()
                payload = {"jsonrpc": "2.0", "id": request_id, "error": error}
                await self._sender.send(payload)
        except ConnectionError:
            if not self.closed:
                raise
            # The connection went away while the handler was running.
            logger.debug("Dropping response: connection closed", request_id=request_id)
            return payload
        self._notify_observers("outgoing", payload)
        return payload

    async def _execute_request(self, message: dict[str, Any]) -> dict[str, Any]:
        """Run the handler and turn its outcome into a response payload."""
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}
        method = message["method"]
        current_request_id.set(message["id"])  # This handler task's own context
        try:
            result = await self._handler(method, message.get("params"), False)
        except RequestError as exc:
            payload["error"] = exc.to_error_obj()
        except ValidationError as exc:
            # pydantic's own JSON: `input` may hold any object, which `errors()` keeps as is
            errors = anyenv.load_json(exc.json(include_url=False, include_context=False))
            payload["error"] = RequestError.invalid_params({"errors": errors}).to_error_obj()
        except Exception as exc:
            logger.exception("Unhandled error while handling request", method=method)
            payload["error"] = RequestError.internal_error(_error_data(exc)).to_error_obj()
        else:
            if isinstance(result, BaseModel):
                result = result.model_dump(mode="json", by_alias=True, exclude_none=True)
            payload["result"] = result
        return payload

    async def _run_notification(self, task: RpcTask) -> None:
        method = task.message["method"]
        token = _current_notification.set(task.done)
        try:
            await self._handler(method, task.message.get("params"), True)
        except Exception:
            logger.exception("Unhandled error while handling notification", method=method)
        finally:
            _current_notification.reset(token)
            if task.done is not None:
                self._complete_notification(task.done)

    def _complete_notification(self, done: asyncio.Future[None]) -> None:
        self._pending_notifications.pop(done, None)
        if not done.done():
            done.set_result(None)

    def _handle_response(self, message: dict[str, Any]) -> None:
        request_id = message["id"]
        # Outgoing ids are integers; anything else (e.g. `id: null` in a peer's parse
        # error report) cannot belong to a request of ours.
        if not isinstance(request_id, int) or isinstance(request_id, bool):
            logger.warning("Ignoring response with unknown id", message=message)
            return
        if request_id in self._awaiting:
            # What the peer sent before this response is handled before it is delivered
            self._handled_before[request_id] = set(self._pending_notifications)
        if (on_answered := self._on_answered.pop(request_id, None)) is not None:
            try:
                on_answered(message)
            except Exception:
                logger.exception("on_answered callback failed", request_id=request_id)
        if "error" in message:
            error = RequestError.from_error_obj(message["error"])
            self._state.reject_outgoing(request_id, error)
        else:
            self._state.resolve_outgoing(request_id, message.get("result"))

    def _raise_if_closed(self) -> None:
        if self.closed:
            raise ConnectionError("Connection closed")

    def _disconnect(self, error: ConnectionError) -> None:
        self._disconnected.set()
        self._state.reject_all_outgoing(error)
        # Notifications that will never run must not block `wait_for_notifications`.
        # Queued ones still run after a peer EOF, but not after close().
        if self._closed:
            self._inflight.clear()
            for done in list(self._pending_notifications):
                self._complete_notification(done)

    def _on_receive_error(self, task: asyncio.Task[Any], exc: BaseException) -> None:
        logger.error("Receive loop failed", exc_info=exc)
        self._disconnect(ConnectionError(f"Connection failed: {exc!r}"))

    def _on_task_error(self, task: asyncio.Task[Any], exc: BaseException) -> None:
        logger.error("Background task failed", task=task.get_name(), exc_info=exc)


async def _await(awaitable: Awaitable[Any]) -> None:
    await awaitable


def _error_data(exc: Exception) -> dict[str, Any]:
    """The ``data`` of an internal error for ``exc``, even if it cannot be printed."""
    try:
        text = str(exc)
    except Exception:  # noqa: BLE001
        return {"details": f"<unprintable {type(exc).__name__}>"}
    try:
        return anyenv.load_json(text, return_type=dict)
    except Exception:  # noqa: BLE001
        return {"details": text}


def _is_batch(line: str) -> bool:
    """Whether a frame is a JSON array (a JSON-RPC batch); malformed JSON is not."""
    if not (stripped := line.strip()).startswith("["):
        return False
    try:
        return isinstance(anyenv.load_json(stripped), list)
    except anyenv.JsonLoadError:
        return False
