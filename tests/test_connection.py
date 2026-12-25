"""Robustness tests for the JSON-RPC connection layer.

The peer is driven with raw NDJSON frames over in-memory streams, so every test
controls exactly what goes over the wire.
"""

import asyncio
import time
from typing import TYPE_CHECKING, Any

import anyenv
import pydantic
import pytest

from aclientp import RequestError
from aclientp.agent.connection import AgentSideConnection
from aclientp.client.connection import ClientSideConnection
from aclientp.client.implementations.noop_client import NoOpClient
from aclientp.connection import Connection, StreamEvent
from aclientp.schema import PromptRequest, SessionNotification, TextContentBlock
from aclientp.schema.session_updates import SessionInfoUpdate, UsageUpdate
from aclientp.task import RpcTask, TaskSupervisor
from tests.streams import TIMEOUT, Peer, make_streams


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


async def _noop_handler(method: str, params: Any, is_notification: bool) -> Any:
    return {}


@pytest.fixture
async def pair() -> AsyncIterator[tuple[Connection, Peer]]:
    writer, reader, peer = make_streams()
    conn = Connection(_noop_handler, writer, reader)
    yield conn, peer
    await conn.close()


async def _request(conn: Connection, peer: Peer) -> tuple[asyncio.Task[Any], Any]:
    """Send a request from `conn`, returning its task and the id the peer saw."""
    task = asyncio.create_task(conn.send_request("ping", {}))
    request = await peer.receive()
    return task, request["id"]


# --- responses ---------------------------------------------------------------


async def test_error_response_without_data_raises_request_error(
    pair: tuple[Connection, Peer],
) -> None:
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    error = {"code": -32601, "message": "Method not found"}  # `data` is optional
    await peer.send({"jsonrpc": "2.0", "id": request_id, "error": error})
    with pytest.raises(RequestError) as exc_info:
        await asyncio.wait_for(task, TIMEOUT)
    assert exc_info.value.code == -32601
    assert str(exc_info.value) == "Method not found"
    assert exc_info.value.data is None


async def test_null_result_resolves_to_none(pair: tuple[Connection, Peer]) -> None:
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    await peer.send({"jsonrpc": "2.0", "id": request_id, "result": None})
    assert await asyncio.wait_for(task, TIMEOUT) is None


async def test_request_object_rejects_non_object_result(pair: tuple[Connection, Peer]) -> None:
    conn, peer = pair
    task = asyncio.create_task(conn.request_object("ping", {}))
    request_id = (await peer.receive())["id"]
    await peer.send({"jsonrpc": "2.0", "id": request_id, "result": [1, 2]})
    with pytest.raises(RequestError, match="Internal error"):
        await asyncio.wait_for(task, TIMEOUT)


async def test_responses_with_foreign_ids_are_ignored(pair: tuple[Connection, Peer]) -> None:
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    # `true` must not alias request id 1 / 0, strings and null belong to no request of ours
    for foreign_id in (True, False, str(request_id), None, 1.0):
        await peer.send({"jsonrpc": "2.0", "id": foreign_id, "result": {"wrong": True}})
    await peer.send({"jsonrpc": "2.0", "id": request_id, "result": {"right": True}})
    assert await asyncio.wait_for(task, TIMEOUT) == {"right": True}


# --- malformed input ---------------------------------------------------------


async def test_malformed_frames_do_not_stop_the_receive_loop(
    pair: tuple[Connection, Peer],
) -> None:
    conn, peer = pair
    junk = [
        b"not json at all\n",
        b"[1, 2]\n",
        b"null\n",
        b"42\n",
        b"{}\n",
        b'{"jsonrpc": "2.0"}\n',
        b'{"foo": "bar"}\n',
        b'{"jsonrpc": "2.0", "method": 5}\n',
        b"   \n",
        b"\r\n",
    ]
    for frame in junk:
        await peer.send_raw(frame)
    task, request_id = await _request(conn, peer)
    await peer.send_raw(b'{"jsonrpc": "2.0", "id": %d, "result": {"ok": 1}}\r\n' % request_id)
    assert await asyncio.wait_for(task, TIMEOUT) == {"ok": 1}


async def test_frame_split_across_chunks_and_multibyte_characters(
    pair: tuple[Connection, Peer],
) -> None:
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    frame = anyenv.dump_json({"jsonrpc": "2.0", "id": request_id, "result": {"t": "ü€"}}) + "\n"
    data = frame.encode()
    split = data.index("€".encode()) + 1  # inside the multi-byte sequence
    await peer.send_raw(data[:split])
    await peer.send_raw(data[split:])
    assert await asyncio.wait_for(task, TIMEOUT) == {"t": "ü€"}


async def test_invalid_utf8_frame_does_not_stop_the_receive_loop(
    pair: tuple[Connection, Peer],
) -> None:
    conn, peer = pair
    await peer.send_raw(b"\xff\xfe garbage\n")
    task, request_id = await _request(conn, peer)
    await peer.send_raw(b'{"jsonrpc": "2.0", "id": %d, "result": {"ok": 1}}\n' % request_id)
    assert await asyncio.wait_for(task, TIMEOUT) == {"ok": 1}
    assert not conn.closed


async def test_invalid_utf8_inside_a_json_string_skips_the_frame(
    pair: tuple[Connection, Peer],
) -> None:
    """A frame that isn't UTF-8 is skipped, not delivered with U+FFFD in its strings."""
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    await peer.send_raw(
        b'{"jsonrpc": "2.0", "id": %d, "result": {"text": "caf\xe9"}}\n' % request_id
    )
    await peer.send_raw(b'{"jsonrpc": "2.0", "id": %d, "result": {"ok": 1}}\n' % request_id)
    assert await asyncio.wait_for(task, TIMEOUT) == {"ok": 1}
    assert not conn.closed


async def test_utf8_split_across_chunks_is_decoded(pair: tuple[Connection, Peer]) -> None:
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    message = {"jsonrpc": "2.0", "id": request_id, "result": {"t": "caf\u00e9"}}
    frame = (anyenv.dump_json(message) + "\n").encode()
    cut = frame.index(b"\xc3") + 1
    await peer.send_raw(frame[:cut])
    await peer.send_raw(frame[cut:])
    assert await asyncio.wait_for(task, TIMEOUT) == {"t": "caf\u00e9"}


async def test_large_frame_in_many_chunks_is_reassembled_quickly(
    pair: tuple[Connection, Peer],
) -> None:
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    blob = "x" * (32 * 1024 * 1024)
    frame = anyenv.dump_json({"jsonrpc": "2.0", "id": request_id, "result": {"b": blob}}) + "\n"
    data = frame.encode()
    chunk = 65536
    start = time.perf_counter()
    for i in range(0, len(data), chunk):
        await peer.send_raw(data[i : i + chunk])
    result = await asyncio.wait_for(task, 10)
    elapsed = time.perf_counter() - start
    assert len(result["b"]) == len(blob)
    assert elapsed < 3, elapsed  # quadratic reassembly: ~4 s for 32 MB


async def test_final_frame_without_newline_is_processed() -> None:
    received: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        received.append(method)

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    await peer.send_raw(b'{"jsonrpc": "2.0", "method": "last"}')
    await peer.hang_up()
    await asyncio.wait_for(conn.wait_closed(), TIMEOUT)
    await asyncio.wait_for(conn.wait_for_notifications(), TIMEOUT)
    assert received == ["last"]
    await conn.close()


# --- connection lifecycle ----------------------------------------------------


async def test_pending_request_fails_when_peer_hangs_up(pair: tuple[Connection, Peer]) -> None:
    conn, peer = pair
    task, _ = await _request(conn, peer)
    await peer.hang_up()
    with pytest.raises(ConnectionError):
        await asyncio.wait_for(task, TIMEOUT)
    assert conn.closed


async def test_sends_after_peer_hang_up_fail_fast(pair: tuple[Connection, Peer]) -> None:
    conn, peer = pair
    await peer.hang_up()
    await asyncio.wait_for(conn.wait_closed(), TIMEOUT)
    for _ in range(3):  # Every attempt must fail, none may hang
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(conn.send_notification("note", {}), TIMEOUT)
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(conn.send_request("ping", {}), TIMEOUT)


async def test_sends_after_write_failure_fail_fast() -> None:
    writer, reader, peer = make_streams()
    conn = Connection(_noop_handler, writer, reader)
    await peer.to_peer.aclose()  # Writes break, reads stay open
    for _ in range(3):
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(conn.send_notification("note", {}), TIMEOUT)
    await conn.close()


async def test_send_request_after_close_fails_fast(pair: tuple[Connection, Peer]) -> None:
    conn, _peer = pair
    await conn.close()
    with pytest.raises(ConnectionError):
        await asyncio.wait_for(conn.send_request("ping", {}), TIMEOUT)


async def test_close_rejects_pending_requests(pair: tuple[Connection, Peer]) -> None:
    conn, peer = pair
    task, _ = await _request(conn, peer)
    await conn.close()
    with pytest.raises(ConnectionError):
        await asyncio.wait_for(task, TIMEOUT)


async def test_handler_can_close_its_own_connection() -> None:
    conn_ref: list[Connection] = []
    closed = asyncio.Event()

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        await conn_ref[0].close()
        closed.set()
        return {}

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    conn_ref.append(conn)
    await peer.send({"jsonrpc": "2.0", "id": 1, "method": "shutdown"})
    await asyncio.wait_for(closed.wait(), TIMEOUT)
    assert conn.closed


async def test_cancel_request_is_flushed_by_close(pair: tuple[Connection, Peer]) -> None:
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await conn.close()  # Right away: the queued `$/cancel_request` must still go out
    cancel = await peer.receive()
    assert cancel["method"] == "$/cancel_request"
    assert cancel["params"] == {"requestId": request_id}


async def test_requests_and_notifications_without_params_omit_the_key(
    pair: tuple[Connection, Peer],
) -> None:
    # JSON-RPC allows leaving params out, not `"params": null` (upstream #2920).
    conn, peer = pair
    task = asyncio.create_task(conn.send_request("ping"))
    request = await peer.receive()
    assert "params" not in request
    await peer.send({"jsonrpc": "2.0", "id": request["id"], "result": {}})
    await asyncio.wait_for(task, TIMEOUT)
    await conn.send_notification("_note")
    assert "params" not in await peer.receive()
    await conn.send_notification("_note", {"a": 1})
    assert (await peer.receive())["params"] == {"a": 1}


# --- request handling --------------------------------------------------------


async def test_unhandled_handler_error_becomes_internal_error() -> None:
    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        raise ValueError("boom")

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    await peer.send({"jsonrpc": "2.0", "id": "abc", "method": "explode"})
    response = await peer.receive()
    assert response["id"] == "abc"
    assert response["error"]["code"] == -32603
    assert response["error"]["data"] == {"details": "boom"}
    await conn.close()


async def test_cancel_request_answers_with_request_cancelled() -> None:
    started = asyncio.Event()

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        started.set()
        await asyncio.sleep(10)

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    await peer.send({"jsonrpc": "2.0", "id": "req-1", "method": "slow"})
    await asyncio.wait_for(started.wait(), TIMEOUT)
    # Malformed and unknown cancellations are ignored
    for params in (None, {}, {"requestId": True}, {"requestId": "other"}):
        await peer.send({"jsonrpc": "2.0", "method": "$/cancel_request", "params": params})
    await peer.send({
        "jsonrpc": "2.0",
        "method": "$/cancel_request",
        "params": {"requestId": "req-1"},
    })
    response = await peer.receive()
    assert response == {
        "jsonrpc": "2.0",
        "id": "req-1",
        "error": {"code": -32800, "message": "Request cancelled", "data": None},
    }
    await conn.close()


async def test_cancel_request_in_same_chunk_cancels_queued_request() -> None:
    called: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        called.append(method)
        return {"ok": True}

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    # A cancellation before a request exists is ignored; one arriving right after
    # the request (in the same chunk, before dispatch starts) must cancel it.
    await peer.send_raw(
        b'{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":"later"}}\n'
        b'{"jsonrpc":"2.0","id":"queued","method":"work"}\n'
        b'{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":"queued"}}\n'
        b'{"jsonrpc":"2.0","id":"later","method":"ok"}\n'
    )
    responses = [await peer.receive(), await peer.receive()]
    by_id = {resp["id"]: resp for resp in responses}
    assert by_id["queued"]["error"]["code"] == -32800
    assert by_id["later"]["result"] == {"ok": True}
    assert called == ["ok"]
    await conn.close()


# --- notification ordering ---------------------------------------------------


async def test_wait_for_notifications_waits_for_matching_ones() -> None:
    release = asyncio.Event()
    handled: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        if method == "slow":
            await release.wait()
        handled.append(method)

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    await peer.send({"jsonrpc": "2.0", "method": "slow"})
    await peer.send({"jsonrpc": "2.0", "method": "fast"})
    await asyncio.sleep(0.05)
    assert handled == ["fast"]
    # Only waiting for "fast" returns right away
    await asyncio.wait_for(conn.wait_for_notifications(lambda m, _p: m == "fast"), TIMEOUT)
    waiter = asyncio.create_task(conn.wait_for_notifications())
    await asyncio.sleep(0.05)
    assert not waiter.done()
    release.set()
    await asyncio.wait_for(waiter, TIMEOUT)
    assert handled == ["fast", "slow"]
    await conn.close()


async def test_wait_for_notifications_from_a_notification_handler_does_not_deadlock() -> None:
    conn_ref: list[Connection] = []
    done = asyncio.Event()

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        await conn_ref[0].wait_for_notifications()
        done.set()

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    conn_ref.append(conn)
    await peer.send({"jsonrpc": "2.0", "method": "note"})
    await asyncio.wait_for(done.wait(), TIMEOUT)
    await conn.close()


async def test_close_releases_notification_waiters() -> None:
    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        await asyncio.sleep(10)

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    await peer.send({"jsonrpc": "2.0", "method": "stuck"})
    await asyncio.sleep(0.05)
    waiter = asyncio.create_task(conn.wait_for_notifications())
    await conn.close()
    await asyncio.wait_for(waiter, TIMEOUT)


class _SlowUpdatesClient(NoOpClient):
    def __init__(self) -> None:
        self.updates: list[SessionNotification] = []

    async def session_update(self, params: SessionNotification) -> None:
        await asyncio.sleep(0.05)  # E.g. awaiting a signal emission
        self.updates.append(params)


async def test_prompt_returns_after_its_session_updates_were_handled() -> None:
    writer, reader, peer = make_streams()
    client = _SlowUpdatesClient()
    conn = ClientSideConnection(client, writer, reader)
    request = PromptRequest(session_id="s1", prompt=[TextContentBlock(text="hi")])
    prompt = asyncio.create_task(conn.prompt(request))
    request_id = (await peer.receive())["id"]
    chunk = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "x"}}
    frames = [
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s1", "update": chunk},
        }
        for _ in range(3)
    ]
    frames.append({"jsonrpc": "2.0", "id": request_id, "result": {"stopReason": "end_turn"}})
    await peer.send_raw("".join(anyenv.dump_json(f) + "\n" for f in frames).encode())
    response = await asyncio.wait_for(prompt, TIMEOUT)
    assert response.stop_reason == "end_turn"
    assert len(client.updates) == 3
    await conn.close()


# --- helpers -----------------------------------------------------------------


async def test_supervisor_shutdown_from_supervised_task() -> None:
    supervisor = TaskSupervisor(source="test")
    other = supervisor.create(asyncio.sleep(10))

    async def shut_down() -> str:
        await supervisor.shutdown()
        return "survived"

    task = supervisor.create(shut_down())
    assert await asyncio.wait_for(task, TIMEOUT) == "survived"
    assert other.cancelled()


@pytest.mark.parametrize(
    ("error", "code", "message", "data"),
    [
        ({"code": 1, "message": "m", "data": {"x": 1}}, 1, "m", {"x": 1}),
        ({"code": 1, "message": "m"}, 1, "m", None),
        ({}, -32603, "Error", None),
        ({"code": True, "message": ""}, -32603, "Error", None),
        ({"code": "1", "message": 5}, -32603, "Error", None),
    ],
)
def test_request_error_from_error_obj(
    error: dict[str, Any], code: int, message: str, data: Any
) -> None:
    exc = RequestError.from_error_obj(error)
    assert (exc.code, str(exc), exc.data) == (code, message, data)


def test_request_error_from_non_object() -> None:
    exc = RequestError.from_error_obj("oops")
    assert exc.code == -32603
    assert exc.data == {"details": "Malformed error response", "error": "oops"}


async def test_responses_wait_for_the_notifications_received_before_them() -> None:
    """The peer's order holds: what it sent before answering is handled first."""
    handled: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        await asyncio.sleep(0.1 if method == "early" else 0)
        handled.append(method)

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    task, request_id = await _request(conn, peer)
    await peer.send({"jsonrpc": "2.0", "method": "early"})
    await peer.send({"jsonrpc": "2.0", "id": request_id, "result": {}})
    await peer.send({"jsonrpc": "2.0", "method": "late"})

    assert await asyncio.wait_for(task, TIMEOUT) == {}
    assert "early" in handled  # Handled before the response was delivered
    await conn.close()


async def test_error_responses_wait_for_earlier_notifications_too() -> None:
    handled: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        await asyncio.sleep(0.1)
        handled.append(method)

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    task, request_id = await _request(conn, peer)
    await peer.send({"jsonrpc": "2.0", "method": "early"})
    error = {"code": -32603, "message": "Internal error"}
    await peer.send({"jsonrpc": "2.0", "id": request_id, "error": error})
    with pytest.raises(RequestError):
        await asyncio.wait_for(task, TIMEOUT)
    assert handled == ["early"]
    await conn.close()


async def test_a_notification_handler_awaiting_a_request_does_not_deadlock() -> None:
    """The handler's own notification is not waited for by the request it sends."""
    conn_ref: list[Connection] = []
    results: list[Any] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        if method == "note":
            results.append(await conn_ref[0].send_request("ping", {}))

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    conn_ref.append(conn)
    await peer.send({"jsonrpc": "2.0", "method": "note"})
    request = await asyncio.wait_for(peer.receive(), TIMEOUT)
    await peer.send({"jsonrpc": "2.0", "id": request["id"], "result": {"ok": True}})
    async with asyncio.timeout(TIMEOUT):
        while not results:
            await asyncio.sleep(0.01)
    assert results == [{"ok": True}]
    await conn.close()


async def test_close_while_the_peer_streams_notifications_logs_no_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lines read after close() are dropped, not published into the closed queue."""
    errors: list[BaseException] = []
    monkeypatch.setattr(Connection, "_on_receive_error", lambda self, task, exc: errors.append(exc))

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        await asyncio.sleep(0)

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)

    async def flood() -> None:
        while True:
            await peer.send({"jsonrpc": "2.0", "method": "session/update", "params": {}})

    flooding = asyncio.create_task(flood())
    await asyncio.sleep(0.05)
    for _ in range(20):  # several close points while lines keep arriving
        await asyncio.sleep(0)
    await conn.close()
    await asyncio.sleep(0.05)
    flooding.cancel()
    assert errors == []


# --- every request is answered -----------------------------------------------


class _UnprintableError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no str for you")


class _Model(pydantic.BaseModel):
    x: int


async def _answer_of(handler: Any) -> dict[str, Any]:
    """Send one request to a connection running ``handler``; return the peer's answer."""
    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    try:
        await peer.send({"jsonrpc": "2.0", "id": 7, "method": "boom", "params": {}})
        return await peer.receive()  # Fails after TIMEOUT instead of hanging
    finally:
        await conn.close()


async def test_non_json_result_is_answered_with_internal_error() -> None:
    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        return {"x": object()}

    answer = await _answer_of(handler)
    assert answer["id"] == 7
    assert answer["error"]["code"] == -32603
    assert answer["error"]["data"] == {"details": "<unserializable response>"}


async def test_request_error_with_non_json_data_is_answered() -> None:
    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        raise RequestError(-32000, "boom", {"o": object()})

    answer = await _answer_of(handler)
    assert answer["id"] == 7
    assert answer["error"]["code"] == -32603


async def test_unprintable_exception_is_answered() -> None:
    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        raise _UnprintableError

    answer = await _answer_of(handler)
    assert answer["error"]["code"] == -32603
    assert answer["error"]["data"] == {"details": "<unprintable _UnprintableError>"}


async def test_validation_error_with_non_json_input_is_answered() -> None:
    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        return _Model(x=object())  # type: ignore[arg-type]

    answer = await _answer_of(handler)
    assert answer["error"]["code"] == -32602
    (error,) = answer["error"]["data"]["errors"]
    assert error["loc"] == ["x"]
    assert isinstance(error["input"], str)


@pytest.mark.parametrize(("count", "listed"), [(20, 20), (1000, 20)])
async def test_validation_errors_of_a_long_list_are_limited(count: int, listed: int) -> None:
    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        return PromptRequest.model_validate({"sessionId": "s", "prompt": [0] * count})

    answer = await _answer_of(handler)
    assert answer["error"]["code"] == -32602
    data = answer["error"]["data"]
    assert [error["loc"] for error in data["errors"]] == [["prompt", i] for i in range(listed)]
    assert data.get("errorCount") == (count if count > listed else None)


async def test_observer_returning_a_future_keeps_the_connection_alive() -> None:
    def observer(event: StreamEvent) -> Any:
        future = asyncio.get_running_loop().create_future()
        future.set_result(None)
        return future

    writer, reader, peer = make_streams()
    conn = Connection(_noop_handler, writer, reader, observers=[observer])
    try:
        await conn.send_notification("ping", {})
        assert (await peer.receive())["method"] == "ping"
        await peer.send({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}})
        assert (await peer.receive()) == {"jsonrpc": "2.0", "id": 1, "result": {}}
    finally:
        await conn.close()


async def test_observers_see_the_message_itself_not_a_copy() -> None:
    """Observers get the dict the handler reads (no per-message deep copy)."""
    observed: list[dict[str, Any]] = []
    handled: list[Any] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        handled.append(params)
        return {}

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader, observers=[lambda e: observed.append(e.message)])
    try:
        params = {"blob": "x" * 1000}
        await peer.send({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": params})
        assert (await peer.receive())["id"] == 1
        incoming = next(m for m in observed if m.get("method") == "ping")
        assert incoming["params"] is handled[0]
    finally:
        await conn.close()


async def test_close_completes_under_cancelled_anyio_scope() -> None:
    import anyio

    writer, reader, _peer = make_streams()
    conn = Connection(_noop_handler, writer, reader)
    with anyio.CancelScope() as scope:
        scope.cancel()
        await conn.close()
    assert conn.closed
    assert conn._disconnected.is_set()
    assert not conn._tasks._tasks


async def test_run_command_releases_terminal_under_anyio_cancellation() -> None:
    import anyio

    from aclientp.agent.acp_requests import ACPRequests
    from aclientp.client.implementations.headless_client import HeadlessACPClient

    client = HeadlessACPClient()
    requests = ACPRequests(client, "sess-1")
    with anyio.move_on_after(0.1):
        await requests.run_command("sleep", args=["10"])
    assert client.list_active_terminals() == []


# --- malformed messages and close ------------------------------------------------


async def test_object_with_id_but_no_result_or_error_does_not_resolve_requests(
    pair: tuple[Connection, Peer],
) -> None:
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    await peer.send({"jsonrpc": "2.0", "id": request_id})  # Neither result nor error

    await asyncio.sleep(0.05)
    assert not task.done()
    await peer.send({"jsonrpc": "2.0", "id": request_id, "result": {"ok": True}})
    assert await asyncio.wait_for(task, TIMEOUT) == {"ok": True}


async def test_request_with_non_string_method_is_rejected(pair: tuple[Connection, Peer]) -> None:
    conn, peer = pair
    task, request_id = await _request(conn, peer)
    await peer.send({"jsonrpc": "2.0", "id": request_id, "method": 5})

    reply = await peer.receive()

    assert reply["id"] == request_id
    assert reply["error"]["code"] == -32600
    assert not task.done()  # Not taken for the answer to our request
    task.cancel()


async def test_close_does_not_start_handlers_for_queued_messages() -> None:
    started: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        started.append(method)

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    # Queue messages without letting the dispatcher run, then close.
    await conn._queue.publish(RpcTask("request", {"jsonrpc": "2.0", "id": 1, "method": "a"}))
    await conn._queue.publish(RpcTask("notification", {"jsonrpc": "2.0", "method": "b"}))
    await conn.close()

    assert started == []
    del peer


async def test_on_answered_runs_before_later_messages_are_handled() -> None:
    order: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        await asyncio.sleep(0.05 if method == "early" else 0)
        order.append(method)

    writer, reader, peer = make_streams()
    conn = Connection(handler, writer, reader)
    task = asyncio.create_task(
        conn.send_request("ping", {}, on_answered=lambda msg: order.append("answered"))
    )
    request = await peer.receive()
    await peer.send({"jsonrpc": "2.0", "method": "early"})
    await peer.send({"jsonrpc": "2.0", "id": request["id"], "result": {}})
    await peer.send({"jsonrpc": "2.0", "method": "late"})
    await asyncio.wait_for(task, TIMEOUT)
    await asyncio.wait_for(conn.wait_for_notifications(), TIMEOUT)

    assert order.index("answered") < order.index("late")
    await conn.close()


async def test_client_class_is_used_as_factory() -> None:
    made: list[object] = []

    class MyClient(NoOpClient):
        def __init__(self, connection: object) -> None:
            super().__init__()
            made.append(connection)

    writer, reader, _peer = make_streams()
    conn = ClientSideConnection(MyClient, writer, reader)

    assert made == [conn]
    await conn.close()


@pytest.mark.parametrize(
    ("update", "wire"),
    [
        (SessionInfoUpdate(title=None), {"title": None}),
        (SessionInfoUpdate(title="Fix", updated_at=None), {"title": "Fix", "updatedAt": None}),
        (SessionInfoUpdate(title="Fix"), {"title": "Fix"}),
        # An invalid value counts as left out, not as cleared
        (SessionInfoUpdate.model_validate({"title": 5, "updatedAt": None}), {"updatedAt": None}),
        (
            UsageUpdate(used=1, size=2, cumulative_usage=None),
            {"used": 1, "size": 2, "cumulativeUsage": None},
        ),
        (
            UsageUpdate.model_validate({"used": 1, "size": 2, "cumulativeUsage": {}, "cost": None}),
            {"used": 1, "size": 2},
        ),
    ],
)
async def test_v1_agent_sends_null_for_cleared_fields(
    update: SessionInfoUpdate | UsageUpdate, wire: dict[str, Any]
) -> None:
    writer, reader, peer = make_streams()
    conn = AgentSideConnection(lambda _: object(), writer, reader)  # type: ignore[arg-type]
    try:
        await conn.session_update(SessionNotification(session_id="s", update=update))
        sent = (await peer.receive())["params"]["update"]
    finally:
        await conn.close()
    assert sent == {"sessionUpdate": update.session_update, **wire}


def test_cleared_fields_respect_include_and_exclude() -> None:
    update = SessionInfoUpdate(title=None)
    assert "title" in update.model_dump(exclude_none=True)
    assert "title" not in update.model_dump(exclude={"title"})
    assert "title" not in update.model_dump(include={"session_update"})


def test_cleared_fields_are_in_the_json_schema() -> None:
    schema = SessionInfoUpdate.model_json_schema(mode="serialization")
    assert {"title", "updatedAt", "sessionUpdate"} <= schema["properties"].keys()
