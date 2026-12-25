"""Streamable HTTP client transport, against an in-process fake of the RFD's server side."""

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any

import anyenv
import httpx2
import pytest

from aclientp.client.connection import ClientSideConnection
from aclientp.client.implementations import NoOpClient
from aclientp.exceptions import RequestError
from aclientp.http_relay import parse_header
from aclientp.http_transport import _iter_sse_lines, connect_http_transport
from aclientp.schema import (
    CloseSessionRequest,
    DeleteSessionRequest,
    InitializeRequest,
    NewSessionRequest,
    PromptRequest,
    SessionNotification,
    TextContentBlock,
)


URL = "http://agent.test/acp"
CONNECTION = "conn-1"
SESSION = "sess-1"
TIMEOUT = 5


@dataclass
class FakeServer:
    """The server side of the RFD's Streamable HTTP mode, as far as these tests need it."""

    prompt_status: int = 202
    conn_queue: asyncio.Queue[dict[str, Any] | None] = field(default_factory=asyncio.Queue)
    session_queues: dict[str, asyncio.Queue[dict[str, Any] | None]] = field(default_factory=dict)
    posts: list[tuple[dict[str, str], dict[str, Any]]] = field(default_factory=list)
    streams: list[str | None] = field(default_factory=list)
    deleted: bool = False
    pending_prompt: object = None
    junk: list[str] = field(default_factory=list)
    """Raw SSE events sent before the messages of every stream."""

    def _session_queue(self, session_id: str) -> asyncio.Queue[dict[str, Any] | None]:
        return self.session_queues.setdefault(session_id, asyncio.Queue())

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        match request.method:
            case "POST":
                return await self._post(request)
            case "GET":
                return self._get(request)
            case "DELETE":
                self.deleted = True
                return httpx2.Response(202)
            case _:
                return httpx2.Response(405)

    async def _post(self, request: httpx2.Request) -> httpx2.Response:
        message = anyenv.load_json(request.content, return_type=dict)
        headers = {k.lower(): v for k, v in request.headers.items()}
        self.posts.append((headers, message))
        if message.get("method") == "initialize":
            result = {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}
            body = {"jsonrpc": "2.0", "id": message["id"], "result": result}
            return httpx2.Response(200, json=body, headers={"Acp-Connection-Id": CONNECTION})
        if headers.get("acp-connection-id") != CONNECTION:
            return httpx2.Response(404, text="Unknown Acp-Connection-Id")
        match message.get("method"):
            case "session/new":
                response = {"jsonrpc": "2.0", "id": message["id"], "result": {"sessionId": SESSION}}
                await self.conn_queue.put(response)
            case "session/prompt":
                if self.prompt_status != 202:
                    return httpx2.Response(self.prompt_status, text="busy")
                self.pending_prompt = message["id"]
                queue = self._session_queue(headers["acp-session-id"])
                chunk = {"content": {"type": "text", "text": "hi"}}
                update = {"sessionUpdate": "agent_message_chunk", **chunk}
                await queue.put({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {"sessionId": SESSION, "update": update},
                })
                await queue.put({
                    "jsonrpc": "2.0",
                    "id": "srv-1",
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": SESSION,
                        "toolCall": {"toolCallId": "t1"},
                        "options": [{"optionId": "allow", "name": "Allow", "kind": "allow_once"}],
                    },
                })
            case None if message.get("id") == "srv-1":  # The client's permission answer
                queue = self._session_queue(headers["acp-session-id"])
                result = {"stopReason": "end_turn"}
                await queue.put({"jsonrpc": "2.0", "id": self.pending_prompt, "result": result})
            case _:
                pass
        return httpx2.Response(202)

    def _get(self, request: httpx2.Request) -> httpx2.Response:
        if "text/event-stream" not in request.headers.get("accept", ""):
            return httpx2.Response(406)
        if request.headers.get("acp-connection-id") != CONNECTION:
            return httpx2.Response(404)
        session_id = request.headers.get("acp-session-id")
        self.streams.append(session_id)
        queue = self.conn_queue if session_id is None else self._session_queue(session_id)

        async def events() -> Any:
            yield b":\n\n"  # keep-alive comment
            for event in self.junk:
                yield event.encode()
            while (message := await queue.get()) is not None:
                yield f"data: {anyenv.dump_json(message)}\n\n".encode()

        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, content=events())


class RecordingClient(NoOpClient):
    def __init__(self) -> None:
        self.updates: list[SessionNotification] = []

    async def session_update(self, params: SessionNotification) -> None:
        self.updates.append(params)


def _client(server: FakeServer) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(server.handle))


async def test_full_flow_over_streamable_http() -> None:
    server = FakeServer()
    recorder = RecordingClient()
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http, headers={"X-API-Key": "k"}) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: recorder, writer, reader)
        async with asyncio.timeout(TIMEOUT):
            init = await conn.initialize(InitializeRequest(protocol_version=1))
            assert init.agent_capabilities is not None
            assert init.agent_capabilities.load_session
            session = await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            assert session.session_id == SESSION
            prompt = PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="hello")])
            result = await conn.prompt(prompt)
        assert result.stop_reason == "end_turn"
        await conn.close()
    assert server.streams == [None, SESSION]  # Connection stream, then the session's
    assert server.deleted
    assert [u.update.session_update for u in recorder.updates] == ["agent_message_chunk"]
    # Session-scoped POSTs (the prompt and the permission answer) carry both headers
    by_method = {message.get("method") or message.get("id"): h for h, message in server.posts}
    for key in ("session/prompt", "srv-1"):
        assert by_method[key]["acp-connection-id"] == CONNECTION
        assert by_method[key]["acp-session-id"] == SESSION
    assert "acp-session-id" not in by_method["session/new"]
    assert all(h["x-api-key"] == "k" for h, _ in server.posts)


async def test_non_object_sse_events_are_dropped() -> None:
    server = FakeServer(junk=["data: 1\n\n", "data: [1]\n\n", 'data: "x"\n\n', "data: {\n\n"])
    recorder = RecordingClient()
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: recorder, writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            prompt = PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="hello")])
            result = await conn.prompt(prompt)
        await conn.close()
    assert result.stop_reason == "end_turn"


async def test_http_error_fails_only_the_request() -> None:
    server = FakeServer(prompt_status=500)
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            prompt = PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="x")])
            with pytest.raises(RequestError) as exc_info:
                await conn.prompt(prompt)
            assert exc_info.value.data == {"status": 500, "body": "busy"}
            # The connection is still usable
            session = await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
        assert session.session_id == SESSION
        await conn.close()


async def test_rejected_initialize_is_a_json_rpc_error() -> None:
    async def reject(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, text="Invalid API key")

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(reject)) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            with pytest.raises(RequestError) as exc_info:
                await conn.initialize(InitializeRequest(protocol_version=1))
        assert exc_info.value.data == {"status": 401, "body": "Invalid API key"}
        await conn.close()


def test_parse_header_expands_environment_variables() -> None:
    env = {"KEY": "secret"}
    assert parse_header("X-API-Key: ${KEY}", env) == ("X-API-Key", "secret")
    assert parse_header("Authorization: Bearer $KEY", env) == ("Authorization", "Bearer secret")
    with pytest.raises(ValueError, match="unset environment variable"):
        parse_header("X-API-Key: ${MISSING}", env)
    with pytest.raises(ValueError, match="expected 'Name: value'"):
        parse_header("no-colon", env)


async def test_posts_have_a_read_timeout_and_sse_streams_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = FakeServer()
    timeouts: dict[str, list[Any]] = {"GET": [], "POST": []}

    async def recording(request: httpx2.Request) -> httpx2.Response:
        if request.method in timeouts:
            timeouts[request.method].append(request.extensions["timeout"]["read"])
        return await server.handle(request)

    real_client = httpx2.AsyncClient

    def owned_client(**kwargs: Any) -> httpx2.AsyncClient:
        return real_client(transport=httpx2.MockTransport(recording), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", owned_client)
    async with connect_http_transport(URL, timeout=7) as (reader, writer):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
        await conn.close()
    assert timeouts["POST"]
    assert set(timeouts["POST"]) == {7}
    assert timeouts["GET"]
    assert set(timeouts["GET"]) == {None}


async def test_own_client_has_no_limit_of_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    """Over HTTP/1.1 every session keeps one, and a POST must not wait for them."""
    limits: list[httpx2.Limits] = []
    real_client = httpx2.AsyncClient

    def owned_client(**kwargs: Any) -> httpx2.AsyncClient:
        limits.append(kwargs["limits"])
        return real_client(**kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", owned_client)
    async with connect_http_transport(URL):
        pass
    assert [limit.max_connections for limit in limits] == [None]


async def test_request_before_initialize_returns_invalid_request_and_allows_init() -> None:
    server = FakeServer()
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            with pytest.raises(RequestError) as exc_info:
                await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            assert exc_info.value.code == -32600
            init = await conn.initialize(InitializeRequest(protocol_version=1))
        assert init.protocol_version == 1
        await conn.close()


async def test_failed_initialize_json_rpc_error_can_be_retried() -> None:
    attempts = 0
    server = FakeServer()

    async def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        if request.method == "POST":
            message = anyenv.load_json(request.content, return_type=dict)
            if message.get("method") == "initialize":
                attempts += 1
                if attempts == 1:
                    body = {
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "error": {"code": -32602, "message": "Invalid params"},
                    }
                    return httpx2.Response(200, json=body)
        return await server.handle(request)

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            with pytest.raises(RequestError) as exc_info:
                await conn.initialize(InitializeRequest(protocol_version=1))
            assert exc_info.value.code == -32602
            init = await conn.initialize(InitializeRequest(protocol_version=1))
        assert init.protocol_version == 1
        await conn.close()


async def test_rejected_initialize_with_connection_id_is_retried_on_that_connection() -> None:
    """A server may keep the connection of a rejected ``initialize`` (TypeScript SDK 2.16)."""
    server = FakeServer()
    initialize_ids: list[str | None] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            message = anyenv.load_json(request.content, return_type=dict)
            if message.get("method") == "initialize":
                initialize_ids.append(request.headers.get("acp-connection-id"))
                reply = {"jsonrpc": "2.0", "id": message["id"]}
                if len(initialize_ids) == 1:
                    body = reply | {"error": {"code": -32602, "message": "Invalid params"}}
                    return httpx2.Response(
                        200, json=body, headers={"Acp-Connection-Id": CONNECTION}
                    )
                await server.conn_queue.put(reply | {"result": {"protocolVersion": 1}})
                return httpx2.Response(202)
        return await server.handle(request)

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            with pytest.raises(RequestError) as exc_info:
                await conn.initialize(InitializeRequest(protocol_version=1))
            assert exc_info.value.code == -32602
            init = await conn.initialize(InitializeRequest(protocol_version=1))
        assert init.protocol_version == 1
        await conn.close()
    assert initialize_ids == [None, CONNECTION]
    assert server.deleted


async def test_rejected_initialize_stays_the_answer_when_the_stream_fails() -> None:
    async def handle(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(404)
        message = anyenv.load_json(request.content, return_type=dict)
        error = {"code": -32602, "message": "Invalid params"}
        body = {"jsonrpc": "2.0", "id": message["id"], "error": error}
        return httpx2.Response(200, json=body, headers={"Acp-Connection-Id": CONNECTION})

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            with pytest.raises(RequestError) as exc_info:
                await conn.initialize(InitializeRequest(protocol_version=1))
        assert exc_info.value.code == -32602
        await conn.close()


async def test_batch_array_yields_invalid_request_and_keeps_transport_open() -> None:
    server = FakeServer()
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        async with asyncio.timeout(TIMEOUT):
            await writer.send(b"[]\n")
            raw = await reader.receive()
            reply = anyenv.load_json(raw, return_type=dict)
            assert reply["id"] is None
            assert reply["error"]["code"] == -32600
            conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
            init = await conn.initialize(InitializeRequest(protocol_version=1))
            assert init.protocol_version == 1
            await conn.close()


async def test_sse_preserves_unicode_line_separators_in_json() -> None:
    """U+2028, U+2029, and U+0085 inside JSON strings must not split SSE lines."""
    special_text = "line1\u2028line2\u2029line3\x85end"
    received_text: list[str] = []

    class CaptureClient(NoOpClient):
        async def session_update(self, params: SessionNotification) -> None:
            content = getattr(params.update, "content", None)
            if content is not None and hasattr(content, "text"):
                received_text.append(content.text)

    server = FakeServer()
    original_post = server._post

    async def post_with_unicode(request: httpx2.Request) -> httpx2.Response:
        message = anyenv.load_json(request.content, return_type=dict)
        if message.get("method") == "session/prompt":
            queue = server._session_queue(request.headers["acp-session-id"])
            update = {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": special_text},
            }
            await queue.put({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": SESSION, "update": update},
            })
            await queue.put({
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": {"stopReason": "end_turn"},
            })
            return httpx2.Response(202)
        return await original_post(request)

    server._post = post_with_unicode  # type: ignore[method-assign]

    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: CaptureClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            res = await conn.prompt(
                PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="go")])
            )
        assert res.stop_reason == "end_turn"
        assert received_text == [special_text]
        await conn.close()


async def test_session_reattach_recovers_when_pre_post_get_fails() -> None:
    """A 404/409 on GET before session/load POST must not poison subsequent prompts."""
    from aclientp.schema import LoadSessionRequest

    attached = False
    server = FakeServer()
    original_get = server._get
    original_post = server._post

    def gated_get(request: httpx2.Request) -> httpx2.Response:
        if request.headers.get("acp-session-id") == SESSION and not attached:
            return httpx2.Response(404, text="Session not attached yet")
        return original_get(request)

    async def load_post(request: httpx2.Request) -> httpx2.Response:
        nonlocal attached
        message = anyenv.load_json(request.content, return_type=dict)
        if message.get("method") == "session/load":
            attached = True
            await server.conn_queue.put({"jsonrpc": "2.0", "id": message["id"], "result": {}})
            return httpx2.Response(202)
        return await original_post(request)

    server._get = gated_get  # type: ignore[method-assign]
    server._post = load_post  # type: ignore[method-assign]

    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.load_session(
                LoadSessionRequest(cwd="/tmp", mcp_servers=[], session_id=SESSION)
            )
            res = await conn.prompt(
                PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="hello")])
            )
        assert res.stop_reason == "end_turn"
        await conn.close()


@pytest.mark.parametrize("body", ["[1, 2]", '"hello"', "null"])
async def test_initialize_response_that_is_no_object_is_a_json_rpc_error(body: str) -> None:
    async def answer(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, text=body, headers={"Acp-Connection-Id": CONNECTION})

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(answer)) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            with pytest.raises(RequestError, match="not a JSON-RPC object"):
                await conn.initialize(InitializeRequest(protocol_version=1))
        await conn.close()


class _ChunkedResponse:
    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks

    async def aiter_text(self) -> Any:
        for chunk in self.chunks:
            yield chunk


async def _sse_lines(chunks: list[str]) -> list[str]:
    response: Any = _ChunkedResponse(chunks)
    return [line async for line in _iter_sse_lines(response)]


@pytest.mark.parametrize(
    ("chunks", "lines"),
    [
        (["a\r\nb\nc\rd\n"], ["a", "b", "c", "d"]),
        (["a\r", "\nb\n"], ["a", "b"]),  # CRLF split across chunks is one break
        (["a\r", "b\n"], ["a", "b"]),  # A lone CR at a chunk's end is a break
        (["a\r", "\n", "\nb"], ["a", "", "b"]),
        (["\ufeffdata: x\n"], ["data: x"]),
        (["da", "ta: ", "x\n\n"], ["data: x", ""]),
        (["data: \u2028x\n"], ["data: \u2028x"]),
        (["tail"], ["tail"]),
    ],
)
async def test_sse_line_splitting(chunks: list[str], lines: list[str]) -> None:
    assert await _sse_lines(chunks) == lines


async def test_sse_long_line_in_many_chunks_is_split_quickly() -> None:
    chunks = ["x" * 1024] * 20_000  # One 20 MiB line
    started = time.perf_counter()
    lines = await _sse_lines([*chunks, "\n"])
    assert len(lines) == 1
    assert len(lines[0]) == 20_000 * 1024
    assert time.perf_counter() - started < 2


@pytest.mark.parametrize("suffix", ["", "\n", "\n: keepalive"])
async def test_sse_trailing_event_without_blank_line_is_delivered(suffix: str) -> None:
    """A final SSE data line lacking a terminating blank line or newline is still flushed."""
    server = FakeServer()
    original_get = server._get

    def trailing_get(request: httpx2.Request) -> httpx2.Response:
        if request.headers.get("acp-session-id") != SESSION:
            return original_get(request)

        async def events() -> Any:
            queue = server._session_queue(SESSION)
            first = await queue.get()
            assert first is not None
            yield f"data: {anyenv.dump_json(first)}\n\n".encode()
            second = await queue.get()
            assert second is not None
            yield f"data: {anyenv.dump_json(second)}\n\n".encode()
            final = await queue.get()
            assert final is not None
            # Stream closes right after the final data line without a blank-line terminator.
            yield f"data: {anyenv.dump_json(final)}{suffix}".encode()

        return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, content=events())

    server._get = trailing_get  # type: ignore[method-assign]
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            res = await conn.prompt(
                PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="hi")])
            )
        assert res.stop_reason == "end_turn"
        await conn.close()


async def test_ended_session_sse_fails_pending_and_next_prompt_reopens() -> None:
    """An ended session stream fails its in-flight prompt; the next prompt reopens it.

    As in the TypeScript SDK: the session is not detached (python-sdk #226 is not followed),
    and other sessions on the shared connection are not affected.
    """
    server = FakeServer()
    session_2 = "sess-2"
    sessions_created = iter([SESSION, session_2])
    original_post = server._post
    prompt_started = asyncio.Event()
    hang_first_prompt = True

    async def custom_post(request: httpx2.Request) -> httpx2.Response:
        nonlocal hang_first_prompt
        message = anyenv.load_json(request.content, return_type=dict)
        headers = {k.lower(): v for k, v in request.headers.items()}
        match message.get("method"):
            case "session/new":
                server.posts.append((headers, message))
                sid = next(sessions_created)
                await server.conn_queue.put({
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {"sessionId": sid},
                })
                return httpx2.Response(202)
            case "session/prompt" if hang_first_prompt:
                hang_first_prompt = False
                server.posts.append((headers, message))
                prompt_started.set()
                return httpx2.Response(202)
            case "session/prompt":
                server.posts.append((headers, message))
                await server._session_queue(headers["acp-session-id"]).put({
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {"stopReason": "end_turn"},
                })
                return httpx2.Response(202)
            case _:
                return await original_post(request)

    server._post = custom_post  # type: ignore[method-assign]
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            s1 = await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            s2 = await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            assert (s1.session_id, s2.session_id) == (SESSION, session_2)

            in_flight = asyncio.create_task(
                conn.prompt(PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="1")]))
            )
            await prompt_started.wait()
            # Server ends session 1's SSE stream cleanly.
            await server._session_queue(SESSION).put(None)
            with pytest.raises(RequestError, match="session stream closed"):
                await in_flight

            # Other sessions on the shared connection keep working.
            res2 = await conn.prompt(
                PromptRequest(session_id=session_2, prompt=[TextContentBlock(text="other")])
            )
            assert res2.stop_reason == "end_turn"

            # The next prompt on session 1 opens a fresh stream and succeeds.
            res1 = await conn.prompt(
                PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="2")])
            )
            assert res1.stop_reason == "end_turn"
            assert server.streams.count(SESSION) == 2
        await conn.close()


@dataclass
class ClosingServer(FakeServer):
    """Answers `session/close` and `session/delete`, and a prompt only with `answer_prompt`."""

    prompt_started: asyncio.Event = field(default_factory=asyncio.Event)
    stream_ended: asyncio.Event = field(default_factory=asyncio.Event)

    async def _post(self, request: httpx2.Request) -> httpx2.Response:
        message = anyenv.load_json(request.content, return_type=dict)
        match message.get("method"):
            case "session/prompt":
                self.pending_prompt = message["id"]
                self.prompt_started.set()
            case "session/close" | "session/delete":
                await self.answer(message["id"], {})
            case _:
                return await super()._post(request)
        return httpx2.Response(202)

    async def answer(self, request_id: object, result: dict[str, Any]) -> None:
        response = {"jsonrpc": "2.0", "id": request_id, "result": result}
        await self._session_queue(SESSION).put(response)

    def _get(self, request: httpx2.Request) -> httpx2.Response:
        response = super()._get(request)
        if request.headers.get("acp-session-id") != SESSION:
            return response

        async def events() -> Any:
            try:
                async for chunk in response.aiter_raw():
                    yield chunk
            finally:
                self.stream_ended.set()

        return httpx2.Response(200, headers=response.headers, content=events())


async def test_stream_of_a_closed_session_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    grace = 0.01
    monkeypatch.setattr("aclientp.http_transport.SESSION_END_GRACE_SECONDS", grace)
    server = ClosingServer()
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            prompt = PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="1")])
            in_flight = asyncio.create_task(conn.prompt(prompt))
            await server.prompt_started.wait()
            await conn.close_session(CloseSessionRequest(session_id=SESSION))
            # The answer of the cancelled prompt can come after that of session/close
            await asyncio.sleep(5 * grace)
            await server.answer(server.pending_prompt, {"stopReason": "cancelled"})
            assert (await in_flight).stop_reason == "cancelled"
            await server.stream_ended.wait()

            # A later request of the session gets a new stream
            await conn.delete_session(DeleteSessionRequest(session_id=SESSION))
        assert server.streams == [None, SESSION, SESSION]
        await conn.close()


async def test_session_deleted_right_after_it_was_closed_keeps_its_stream() -> None:
    """The server would refuse a second one until it has noticed the end of the first."""
    server = ClosingServer()
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            await conn.close_session(CloseSessionRequest(session_id=SESSION))
            await conn.delete_session(DeleteSessionRequest(session_id=SESSION))
        assert server.streams == [None, SESSION]
        await conn.close()


async def test_immediate_eof_fails_prompt_and_load_reply_survives_stream_end() -> None:
    """A stream that ends right after opening fails the prompt instead of hanging.

    ``session/load`` is answered on the connection stream, so a session stream ending while
    it is in flight must not fail it.
    """
    from aclientp.schema import LoadSessionRequest

    server = FakeServer()
    original_get = server._get
    original_post = server._post
    immediate_eof = True
    load_posted = asyncio.Event()
    release_load = asyncio.Event()

    def gated_get(request: httpx2.Request) -> httpx2.Response:
        if request.headers.get("acp-session-id") == SESSION and immediate_eof:
            server.streams.append(SESSION)

            async def empty() -> Any:
                if False:
                    yield b""

            return httpx2.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=empty()
            )
        return original_get(request)

    async def gated_post(request: httpx2.Request) -> httpx2.Response:
        message = anyenv.load_json(request.content, return_type=dict)
        if message.get("method") == "session/load":
            server.posts.append(({}, message))
            load_posted.set()
            await release_load.wait()
            await server.conn_queue.put({"jsonrpc": "2.0", "id": message["id"], "result": {}})
            return httpx2.Response(202)
        return await original_post(request)

    server._get = gated_get  # type: ignore[method-assign]
    server._post = gated_post  # type: ignore[method-assign]
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            # Allow the immediate-EOF stream task to finish before prompting.
            await asyncio.sleep(0.05)

            # The prompt reopens the stream, which ends at once: it fails without a POST.
            posts_before = len(server.posts)
            with pytest.raises(RequestError, match="session stream closed"):
                await conn.prompt(
                    PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="1")])
                )
            assert len(server.posts) == posts_before

            # The session stream ends while session/load is in flight: the load still succeeds.
            immediate_eof = False
            load = asyncio.create_task(
                conn.load_session(
                    LoadSessionRequest(session_id=SESSION, cwd="/tmp", mcp_servers=[])
                )
            )
            await load_posted.wait()
            await server._session_queue(SESSION).put(None)
            await asyncio.sleep(0.05)
            release_load.set()
            await load

            res = await conn.prompt(
                PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="2")])
            )
            assert res.stop_reason == "end_turn"
        await conn.close()


async def test_resume_without_a_session_stream_opens_it_after_the_post() -> None:
    """``session/resume`` is answered on its session stream (as in the TypeScript SDK).

    If the stream could not open before the POST (the server attaches the session only on
    resume), the client opens it right after, and the buffered reply arrives.
    """
    from aclientp.schema import ResumeSessionRequest

    attached = False
    server = FakeServer()
    original_get = server._get
    original_post = server._post

    def gated_get(request: httpx2.Request) -> httpx2.Response:
        if request.headers.get("acp-session-id") == SESSION and not attached:
            return httpx2.Response(404, text="Session not attached yet")
        return original_get(request)

    async def resume_post(request: httpx2.Request) -> httpx2.Response:
        nonlocal attached
        message = anyenv.load_json(request.content, return_type=dict)
        if message.get("method") == "session/resume":
            attached = True
            reply = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
            await server._session_queue(SESSION).put(reply)
            return httpx2.Response(202)
        return await original_post(request)

    server._get = gated_get  # type: ignore[method-assign]
    server._post = resume_post  # type: ignore[method-assign]
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.resume_session(
                ResumeSessionRequest(session_id=SESSION, cwd="/tmp", mcp_servers=[])
            )
            res = await conn.prompt(
                PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="hello")])
            )
        assert res.stop_reason == "end_turn"
        await conn.close()


async def test_post_ack_error_after_sse_reply_preserves_connection() -> None:
    """If the SSE reply already arrived, a stalled/failed POST ack must not drop the transport."""
    server = FakeServer()
    original_post = server._post
    stalled_once = False

    async def stalling_post(request: httpx2.Request) -> httpx2.Response:
        nonlocal stalled_once
        message = anyenv.load_json(request.content, return_type=dict)
        if message.get("method") == "session/prompt" and not stalled_once:
            stalled_once = True
            await server._session_queue(SESSION).put({
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": {"stopReason": "end_turn"},
            })
            # Let the SSE reader deliver the response before the POST ack fails.
            await asyncio.sleep(0.05)
            raise httpx2.ReadTimeout("POST ack timed out", request=request)
        return await original_post(request)

    server._post = stalling_post  # type: ignore[method-assign]
    async with (
        _client(server) as http,
        connect_http_transport(URL, client=http) as (reader, writer),
    ):
        conn = ClientSideConnection(lambda _agent: NoOpClient(), writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            first = await conn.prompt(
                PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="first")])
            )
            assert first.stop_reason == "end_turn"
            # The connection is still open and serves another prompt.
            second = await conn.prompt(
                PromptRequest(session_id=SESSION, prompt=[TextContentBlock(text="second")])
            )
            assert second.stop_reason == "end_turn"
        await conn.close()


async def test_caller_exception_is_not_wrapped_in_exception_group() -> None:
    """Exceptions raised inside connect_http_transport pass through unwrapped (#40)."""
    server = FakeServer()
    root = ValueError("root cause")
    with pytest.raises(KeyError, match="mine") as exc_info:
        async with (
            _client(server) as http,
            connect_http_transport(URL, client=http),
        ):
            raise KeyError("mine") from root
    assert exc_info.value.__cause__ is root
    assert exc_info.value.__context__ is None

    with pytest.raises(ExceptionGroup, match="caller group") as eg_info:
        async with (
            _client(server) as http,
            connect_http_transport(URL, client=http),
        ):
            raise ExceptionGroup("caller group", [ValueError("a"), KeyError("b")])
    assert len(eg_info.value.exceptions) == 2
