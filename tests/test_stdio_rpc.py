"""Tests for `StdioRpcConnection` and `spawn_stdio_connection` backed by `stdiorpc`."""

import asyncio
import contextlib
import os
import sys
from typing import TYPE_CHECKING, Any

import anyenv
import anyio
import pydantic
import pytest

from aclientp.connection import Connection, StreamEvent, current_request_id
from aclientp.exceptions import RequestError
from aclientp.stdio import StdioRpcConnection, spawn_stdio_connection
from aclientp.transports import _StdioChannelWriteStream, spawn_stdio_transport
from aclientp.ws_transport import MAX_MESSAGE_BYTES


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from stdiorpc import JsonRpcChannel, StdioChannel


TIMEOUT = 3.0
SPAWN_TIMEOUT = 30.0
"""Steps that start a Python subprocess (imports aclientp first): only a guard against
hangs, generous so a busy machine does not fail them (6 s seen under load)."""

SUBPROCESS_AGENT = """
import asyncio
from aclientp.agent.implementations.testing import TestAgent
from aclientp.stdio import run_agent

asyncio.run(run_agent(TestAgent()))
"""


class _PipePeer:
    """Raw NDJSON peer speaking over a Unix pipe pair connected to `StdioRpcConnection.from_fds`."""

    def __init__(self, read_fd: int, write_fd: int) -> None:
        self._read_fd = read_fd
        self._write_fd = write_fd
        self._closed_r = False
        self._closed_w = False
        self._buf = b""

    def send_raw(self, data: bytes) -> None:
        os.write(self._write_fd, data)

    def send(self, msg: dict[str, Any]) -> None:
        self.send_raw((anyenv.dump_json(msg) + "\n").encode())

    async def receive(self) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        async with asyncio.timeout(TIMEOUT):
            while b"\n" not in self._buf:
                chunk = await loop.run_in_executor(None, os.read, self._read_fd, 65536)
                if not chunk:
                    raise EOFError("pipe peer hit EOF")
                self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return anyenv.load_json(line, return_type=dict)

    def close_write(self) -> None:
        if not self._closed_w:
            self._closed_w = True
            os.close(self._write_fd)

    def close(self) -> None:
        self.close_write()
        if not self._closed_r:
            self._closed_r = True
            os.close(self._read_fd)


@contextlib.asynccontextmanager
async def _pipe_pair(
    handler: Any,
    *,
    reject_batches: bool = False,
    strict_request_ids: bool = False,
    max_frame_bytes: int = MAX_MESSAGE_BYTES,
) -> AsyncIterator[tuple[StdioRpcConnection, _PipePeer]]:
    if sys.platform == "win32":
        pytest.skip("Unix pipe-pair helper")
    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()
    conn = StdioRpcConnection.from_fds(
        handler,
        p2c_r,
        c2p_w,
        reject_batches=reject_batches,
        strict_request_ids=strict_request_ids,
        max_frame_bytes=max_frame_bytes,
    )
    # `from_fds` duplicates both fds; close our local copies so peer EOF works cleanly.
    os.close(p2c_r)
    os.close(c2p_w)
    peer = _PipePeer(c2p_r, p2c_w)
    try:
        yield conn, peer
    finally:
        peer.close()
        await conn.close()


async def _noop(method: str, params: Any, is_notification: bool) -> Any:
    return {}


async def test_spawn_stdio_connection_runs_full_acp_session() -> None:
    updates: list[dict[str, Any]] = []

    async def client_handler(method: str, params: Any, is_notification: bool) -> Any:
        if is_notification and method == "session/update":
            updates.append(params)
        return None

    async with spawn_stdio_connection(client_handler, sys.executable, "-c", SUBPROCESS_AGENT) as (
        conn,
        _process,
    ):
        assert isinstance(conn, StdioRpcConnection)
        init = await asyncio.wait_for(
            conn.request_object("initialize", {"protocolVersion": 1}), SPAWN_TIMEOUT
        )
        assert init["protocolVersion"] == 1

        session = await asyncio.wait_for(
            conn.request_object("session/new", {"cwd": "/tmp", "mcpServers": []}), SPAWN_TIMEOUT
        )
        session_id = session["sessionId"]

        prompt = await asyncio.wait_for(
            conn.request_object(
                "session/prompt",
                {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": "hello stdiorpc"}],
                },
            ),
            SPAWN_TIMEOUT,
        )
        assert prompt["stopReason"] == "end_turn"
        assert conn.channel.stats.frames_in >= 3
        assert conn.channel.stats.frames_out >= 3


async def test_spawn_stdio_connection_with_observers_uses_connection() -> None:
    events: list[StreamEvent] = []

    async with spawn_stdio_connection(
        _noop,
        sys.executable,
        "-c",
        SUBPROCESS_AGENT,
        observers=[events.append],
    ) as (conn, _process):
        assert isinstance(conn, Connection)
        init = await asyncio.wait_for(
            conn.request_object("initialize", {"protocolVersion": 1}), SPAWN_TIMEOUT
        )
        assert init["protocolVersion"] == 1
        assert any(ev.direction == "outgoing" for ev in events)
        assert any(ev.direction == "incoming" for ev in events)


async def test_jsonrpc_request_response_null_and_foreign_ids() -> None:
    async with _pipe_pair(_noop) as (conn, peer):
        task = asyncio.create_task(conn.send_request("ping", {"k": "v"}))
        req = await peer.receive()
        assert req["method"] == "ping"
        assert req["params"] == {"k": "v"}
        req_id = req["id"]

        for foreign in (True, False, str(req_id), None, req_id + 0.5):
            peer.send({"jsonrpc": "2.0", "id": foreign, "result": {"wrong": True}})
        peer.send({"jsonrpc": "2.0", "id": req_id, "result": None})
        assert await asyncio.wait_for(task, TIMEOUT) is None


async def test_jsonrpc_error_response_maps_to_request_error() -> None:
    async with _pipe_pair(_noop) as (conn, peer):
        task = asyncio.create_task(conn.send_request("missing"))
        req = await peer.receive()
        assert "params" not in req
        peer.send({
            "jsonrpc": "2.0",
            "id": req["id"],
            "error": {"code": -32601, "message": "Method not found"},
        })
        with pytest.raises(RequestError) as exc_info:
            await asyncio.wait_for(task, TIMEOUT)
        assert exc_info.value.code == -32601
        assert str(exc_info.value) == "Method not found"
        assert exc_info.value.data is None


async def test_jsonrpc_on_answered_runs_before_later_messages() -> None:
    order: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        if method == "slow":
            await asyncio.sleep(0.05)
        order.append(method)
        return None

    async with _pipe_pair(handler) as (conn, peer):
        task = asyncio.create_task(
            conn.send_request("ping", {}, on_answered=lambda msg: order.append(f"ans:{msg}"))
        )
        req_id = (await peer.receive())["id"]
        peer.send({"jsonrpc": "2.0", "method": "slow"})
        peer.send({"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}})
        peer.send({"jsonrpc": "2.0", "method": "after"})
        assert await asyncio.wait_for(task, TIMEOUT) == {"ok": True}
        await asyncio.wait_for(conn.wait_for_notifications(), TIMEOUT)
        ans_idx = next(i for i, item in enumerate(order) if item.startswith("ans:"))
        assert ans_idx < order.index("after")


async def test_jsonrpc_wait_for_notifications_filter() -> None:
    release_slow = asyncio.Event()
    finished: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        if method == "slow":
            await release_slow.wait()
        finished.append(method)
        return None

    async with _pipe_pair(handler) as (conn, peer):
        peer.send({"jsonrpc": "2.0", "method": "slow", "params": {"tag": "hold"}})
        peer.send({"jsonrpc": "2.0", "method": "fast", "params": {"tag": "go"}})
        await asyncio.sleep(0.05)
        await asyncio.wait_for(
            conn.wait_for_notifications(lambda method, _params: method == "fast"),
            TIMEOUT,
        )
        assert "fast" in finished
        assert "slow" not in finished
        release_slow.set()
        await asyncio.wait_for(conn.wait_for_notifications(), TIMEOUT)
        assert "slow" in finished


async def test_jsonrpc_skips_malformed_and_invalid_utf8_and_reassembles_split_utf8() -> None:
    async with _pipe_pair(_noop) as (conn, peer):
        for junk in (
            b"not json at all\n",
            b"[1, 2]\n",
            b"null\n",
            b"{}\n",
            b"\xff\xfe garbage\n",
            b'{"jsonrpc":"2.0","id":999,"result":{"text":"caf\xe9"}}\n',
            b"   \r\n",
        ):
            peer.send_raw(junk)

        task = asyncio.create_task(conn.send_request("ping", {}))
        req_id = (await peer.receive())["id"]
        frame = (
            anyenv.dump_json({"jsonrpc": "2.0", "id": req_id, "result": {"t": "café€"}}) + "\n"
        ).encode()
        cut = frame.index("€".encode()) + 1
        peer.send_raw(frame[:cut])
        peer.send_raw(frame[cut:])
        assert await asyncio.wait_for(task, TIMEOUT) == {"t": "café€"}
        assert not conn.closed


async def test_jsonrpc_final_frame_without_newline_is_processed() -> None:
    seen: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        seen.append(method)

    async with _pipe_pair(handler) as (conn, peer):
        peer.send_raw(b'{"jsonrpc":"2.0","method":"last"}')
        peer.close_write()
        await asyncio.wait_for(conn.wait_closed(), TIMEOUT)
        await asyncio.wait_for(conn.wait_for_notifications(), TIMEOUT)
        assert seen == ["last"]


async def test_jsonrpc_notification_before_response_barrier_and_no_deadlock() -> None:
    handled: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        if method == "early":
            await asyncio.sleep(0.08)
        handled.append(method)

    async with _pipe_pair(handler) as (conn, peer):
        task = asyncio.create_task(conn.send_request("prompt", {}))
        req_id = (await peer.receive())["id"]
        peer.send({"jsonrpc": "2.0", "method": "early"})
        peer.send({"jsonrpc": "2.0", "id": req_id, "result": {"done": True}})
        assert await asyncio.wait_for(task, TIMEOUT) == {"done": True}
        assert "early" in handled


async def test_jsonrpc_notification_handler_sending_request_does_not_deadlock() -> None:
    conn_ref: list[StdioRpcConnection] = []
    results: list[Any] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        if method == "note":
            results.append(await conn_ref[0].send_request("ping", {}))

    async with _pipe_pair(handler) as (conn, peer):
        conn_ref.append(conn)
        peer.send({"jsonrpc": "2.0", "method": "note"})
        req = await peer.receive()
        peer.send({"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}})
        async with asyncio.timeout(TIMEOUT):
            while not results:
                await asyncio.sleep(0.01)
        assert results == [{"ok": True}]


async def test_jsonrpc_cancel_request_inflight_and_outgoing_flush() -> None:
    started = asyncio.Event()

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        started.set()
        await asyncio.sleep(10)

    async with _pipe_pair(handler) as (conn, peer):
        peer.send({"jsonrpc": "2.0", "id": "req-1", "method": "slow"})
        await asyncio.wait_for(started.wait(), TIMEOUT)
        peer.send({
            "jsonrpc": "2.0",
            "method": "$/cancel_request",
            "params": {"requestId": "req-1"},
        })
        resp = await peer.receive()
        assert resp["id"] == "req-1"
        assert resp["error"]["code"] == -32800

        out_task = asyncio.create_task(conn.send_request("work", {}))
        out_req = await peer.receive()
        out_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await out_task
        await conn.close()
        cancel_msg = await peer.receive()
        assert cancel_msg["method"] == "$/cancel_request"
        assert cancel_msg["params"] == {"requestId": out_req["id"]}


async def test_jsonrpc_strict_ids_reject_batches_and_current_request_id() -> None:
    seen_ids: list[Any] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        seen_ids.append(current_request_id.get())
        return {"id_seen": current_request_id.get()}

    async with _pipe_pair(handler) as (conn, peer):
        conn.reject_batches = True
        conn.strict_request_ids = True
        assert conn.reject_batches is True
        assert conn.strict_request_ids is True

        peer.send_raw(b'[{"jsonrpc":"2.0","id":1,"method":"ping"}]\n')
        batch_err = await peer.receive()
        assert batch_err["error"]["code"] == -32600

        peer.send({"jsonrpc": "2.0", "id": True, "method": "ping"})
        bool_err = await peer.receive()
        assert bool_err["error"]["code"] == -32600

        peer.send({"jsonrpc": "2.0", "id": "ok-1", "method": "ping"})
        ok_resp = await peer.receive()
        assert ok_resp == {"jsonrpc": "2.0", "id": "ok-1", "result": {"id_seen": "ok-1"}}
        assert seen_ids == ["ok-1"]


class _Model(pydantic.BaseModel):
    x: int


async def test_jsonrpc_handler_errors_and_validation_errors_are_answered() -> None:
    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        if method == "unserializable":
            return {"bad": object()}
        if method == "validate":
            return _Model(x=object())  # type: ignore[arg-type]
        if method == "validate_list":
            return pydantic.TypeAdapter(list[int]).validate_python(["x"] * 1000)
        raise ValueError("boom")

    async with _pipe_pair(handler) as (_conn, peer):
        peer.send({"jsonrpc": "2.0", "id": 1, "method": "unserializable"})
        r1 = await peer.receive()
        assert r1["error"]["code"] == -32603

        peer.send({"jsonrpc": "2.0", "id": 2, "method": "validate"})
        r2 = await peer.receive()
        assert r2["error"]["code"] == -32602
        assert r2["error"]["data"]["errors"][0]["loc"] == ["x"]
        assert "errorCount" not in r2["error"]["data"]

        peer.send({"jsonrpc": "2.0", "id": 5, "method": "validate_list"})
        many = (await peer.receive())["error"]["data"]
        assert (len(many["errors"]), many["errorCount"]) == (20, 1000)

        peer.send({"jsonrpc": "2.0", "id": 3, "method": "explode"})
        r3 = await peer.receive()
        assert r3["error"]["code"] == -32603
        assert r3["error"]["data"] == {"details": "boom"}


async def test_jsonrpc_cancel_in_same_chunk_matches_acp_spec() -> None:
    called: list[str] = []

    async def handler(method: str, params: Any, is_notification: bool) -> Any:
        called.append(method)
        return {"ok": True}

    async with _pipe_pair(handler) as (_conn, peer):
        peer.send_raw(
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


class _NextFlushTimeoutError(TimeoutError):
    """As `stdiorpc.FlushTimeoutError`, which 0.2.0 doesn't have: no `ConnectionError`."""


NOT_READING = "import time; time.sleep(60)"


def _shorten_flush(
    monkeypatch: pytest.MonkeyPatch, channel: StdioChannel | JsonRpcChannel, *, simulated: bool
) -> None:
    """Let `flush()` give up early, as the installed stdiorpc does or as the next one."""
    flush = channel.flush

    async def give_up_early(timeout: float = 0.0) -> None:
        if simulated:
            raise _NextFlushTimeoutError("Flush timed out")
        await flush(timeout=0.05)

    monkeypatch.setattr(channel, "flush", give_up_early)


@pytest.mark.parametrize("simulated", [False, True])
async def test_notification_to_a_peer_that_does_not_read(
    monkeypatch: pytest.MonkeyPatch, *, simulated: bool
) -> None:
    async with (
        asyncio.timeout(SPAWN_TIMEOUT),
        spawn_stdio_connection(
            lambda *_: None, sys.executable, "-c", NOT_READING, shutdown_timeout=0.1
        ) as (conn, _process),
    ):
        assert isinstance(conn, StdioRpcConnection)
        _shorten_flush(monkeypatch, conn.channel, simulated=simulated)
        with pytest.raises(ConnectionError, match="Flush timed out"):
            await conn.send_notification("n", {"data": "x" * 1_000_000})


@pytest.mark.parametrize("simulated", [False, True])
async def test_stream_to_a_peer_that_does_not_read(
    monkeypatch: pytest.MonkeyPatch, *, simulated: bool
) -> None:
    async with (
        asyncio.timeout(SPAWN_TIMEOUT),
        spawn_stdio_transport(sys.executable, "-c", NOT_READING, shutdown_timeout=0.1) as (
            _reader,
            writer,
            _process,
        ),
    ):
        assert isinstance(writer, _StdioChannelWriteStream)
        _shorten_flush(monkeypatch, writer._channel, simulated=simulated)
        line = b'"' + b"x" * 1_000_000 + b'"'
        with pytest.raises(anyio.BrokenResourceError):
            await writer.send(line + b"\n")
        await writer.send(line)  # kept until the line ends or the stream is closed
        await writer.aclose()


SIZED_ANSWERS = """
import json, sys

result_first = sys.argv[1] == "result_first"
for line in sys.stdin:
    m = json.loads(line)
    res = {"data": "x" * m["params"]["size"]}
    if result_first:
        payload = {"jsonrpc": "2.0", "result": res, "id": m["id"]}
    else:
        payload = {"jsonrpc": "2.0", "id": m["id"], "result": res}
    print(json.dumps(payload), flush=True)
"""


async def test_spawn_stdio_connection_accepts_large_response_over_16_mib() -> None:
    """Default frame limit is MAX_MESSAGE_BYTES (64 MiB), not 16 MiB (#49)."""
    size = 17 << 20
    async with (
        asyncio.timeout(SPAWN_TIMEOUT),
        spawn_stdio_connection(_noop, sys.executable, "-c", SIZED_ANSWERS, "id_first") as (
            conn,
            _process,
        ),
    ):
        assert isinstance(conn, StdioRpcConnection)
        result = await conn.send_request("_read", {"size": size})
    assert len(result["data"]) == size


@pytest.mark.parametrize("order", ["result_first", "id_first"])
@pytest.mark.parametrize("with_observers", [False, True])
async def test_spawn_stdio_connection_oversized_frame_fails_request_and_closes(
    caplog: pytest.LogCaptureFixture,
    order: str,
    *,
    with_observers: bool,
) -> None:
    """Oversized frames close the connection so send_request fails instead of hanging (#49)."""
    observers = [lambda _ev: None] if with_observers else None
    expected: tuple[type[Exception], ...] = (
        (ConnectionError, RequestError)
        if order == "id_first" and not with_observers
        else (ConnectionError,)
    )
    async with (
        asyncio.timeout(SPAWN_TIMEOUT),
        spawn_stdio_connection(
            _noop,
            sys.executable,
            "-c",
            SIZED_ANSWERS,
            order,
            observers=observers,
            max_message_bytes=1000,
        ) as (conn, _process),
    ):
        assert await conn.send_request("_read", {"size": 10}) == {"data": "x" * 10}
        with pytest.raises(expected):
            await asyncio.wait_for(conn.send_request("_read", {"size": 1000}), TIMEOUT)
        await asyncio.wait_for(conn.wait_closed(), TIMEOUT)
    assert "(oversized)" in caplog.text


async def test_stdio_rpc_from_fds_oversized_frame_closes_and_fails_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """from_fds also aborts on oversized frames when id is not in the truncated preview (#49)."""
    async with _pipe_pair(_noop, max_frame_bytes=1000) as (conn, peer):
        task = asyncio.create_task(conn.send_request("_read", {"size": 1000}))
        req = await peer.receive()
        # Put "result" before "id" so the id is beyond the truncated preview.
        peer.send({"jsonrpc": "2.0", "result": {"data": "x" * 1000}, "id": req["id"]})
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(task, TIMEOUT)
        await asyncio.wait_for(conn.wait_closed(), TIMEOUT)
        assert conn.closed
    assert "(oversized)" in caplog.text
