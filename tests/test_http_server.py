"""Streamable HTTP & WebSocket server, served by uvicorn and used by real clients."""

import asyncio
import contextlib
import socket
import sys
from typing import TYPE_CHECKING, Any
import uuid

import anyenv
import httpx2
import pytest
from starlette.requests import ClientDisconnect

from aclientp.agent.protocol import Agent
from aclientp.client.connection import ClientSideConnection
from aclientp.client.implementations import NoOpClient
from aclientp.http_server import AcpHttpServer, bearer_token_auth
from aclientp.http_transport import connect_http_transport
from aclientp.schema import (
    AgentMessageChunk,
    InitializeRequest,
    InitializeResponse,
    LoadSessionRequest,
    LoadSessionResponse,
    NewSessionRequest,
    NewSessionResponse,
    PermissionOption,
    PromptRequest,
    PromptResponse,
    RequestPermissionRequest,
    SessionNotification,
    TextContentBlock,
    ToolCallUpdate,
)
from aclientp.transports import HttpTransport, serve
from aclientp.ws_transport import WebSocketTransportError, connect_remote_transport


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from aclientp.agent.connection import AgentSideConnection


TOKEN = "test-token"
TIMEOUT = 10


class EchoAgent(Agent):
    """Streams one chunk, asks for permission, and replays it on session/load."""

    def __init__(self, conn: AgentSideConnection) -> None:
        self.conn = conn

    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        return InitializeResponse.create(
            title="Echo", name="echo", version="1", protocol_version=1, load_session=True
        )

    async def new_session(self, params: NewSessionRequest) -> NewSessionResponse:
        return NewSessionResponse(session_id=f"sess-{uuid.uuid4().hex[:8]}")

    async def load_session(self, params: LoadSessionRequest) -> LoadSessionResponse:
        await self._say(params.session_id, "replayed")
        return LoadSessionResponse()

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        await self._say(params.session_id, "thinking")
        option = PermissionOption(option_id="allow", name="Allow", kind="allow_once")
        tool_call = ToolCallUpdate(tool_call_id="t1")
        request = RequestPermissionRequest(
            session_id=params.session_id, tool_call=tool_call, options=[option]
        )
        response = await self.conn.request_permission(request)
        outcome = response.outcome.outcome
        await self._say(params.session_id, f"permission: {outcome}")
        return PromptResponse(stop_reason="end_turn")

    async def _say(self, session_id: str, text: str) -> None:
        update = AgentMessageChunk.text(text)
        await self.conn.session_update(SessionNotification(session_id=session_id, update=update))


class SetupRequestAgent(EchoAgent):
    """Asks the client something while it creates the session (before answering)."""

    async def new_session(self, params: NewSessionRequest) -> NewSessionResponse:
        session_id = f"sess-{uuid.uuid4().hex[:8]}"
        option = PermissionOption(option_id="allow", name="Allow", kind="allow_once")
        request = RequestPermissionRequest(
            session_id=session_id, tool_call=ToolCallUpdate(tool_call_id="setup"), options=[option]
        )
        await self.conn.request_permission(request)
        return NewSessionResponse(session_id=session_id)


class RecordingClient(NoOpClient):
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def session_update(self, params: SessionNotification) -> None:
        match params.update:
            case AgentMessageChunk(content=TextContentBlock(text=text)):
                self.texts.append(text)
            case _:
                pass


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


@pytest.fixture(params=[EchoAgent, SetupRequestAgent], ids=["echo", "setup-request"])
async def url(request: pytest.FixtureRequest) -> AsyncIterator[str]:
    agent_type: type[EchoAgent] = request.param
    port = _free_port()
    shutdown = asyncio.Event()
    transport = HttpTransport(host="127.0.0.1", port=port, authenticate=bearer_token_auth(TOKEN))
    agent = serve(lambda conn: agent_type(conn), transport, shutdown_event=shutdown)
    task = asyncio.create_task(agent)
    endpoint = f"http://127.0.0.1:{port}/acp"
    async with httpx2.AsyncClient() as http:
        for _ in range(100):
            try:
                await http.get(endpoint)
                break
            except httpx2.ConnectError:
                await asyncio.sleep(0.05)
    yield endpoint
    shutdown.set()
    await asyncio.wait_for(task, TIMEOUT)


AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.mark.parametrize("scheme", ["http", "ws"])
async def test_client_full_flow_and_reattach(url: str, scheme: str) -> None:
    url = url.replace("http://", f"{scheme}://")
    recorder = RecordingClient()
    async with connect_remote_transport(url, headers=AUTH) as (reader, writer):
        conn = ClientSideConnection(lambda _agent: recorder, writer, reader)
        async with asyncio.timeout(TIMEOUT):
            init = await conn.initialize(InitializeRequest(protocol_version=1))
            assert init.agent_info is not None
            assert init.agent_info.title == "Echo"
            session = await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            prompt = [TextContentBlock(text="hi")]
            result = await conn.prompt(PromptRequest(session_id=session.session_id, prompt=prompt))
        assert result.stop_reason == "end_turn"
        assert recorder.texts == ["thinking", "permission: selected"]
        await conn.close()

    # A new connection reattaches the session; the replay arrives on its session stream
    recorder = RecordingClient()
    async with connect_remote_transport(url, headers=AUTH) as (reader, writer):
        conn = ClientSideConnection(lambda _agent: recorder, writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            load = LoadSessionRequest(session_id=session.session_id, cwd="/tmp", mcp_servers=[])
            await conn.load_session(load)
        assert recorder.texts == ["replayed"]
        await conn.close()


async def test_websocket(url: str) -> None:
    import websockets

    ws_url = url.replace("http://", "ws://")
    async with websockets.connect(ws_url, additional_headers=AUTH) as ws:
        assert ws.response is not None
        assert ws.response.headers["acp-connection-id"]

        async def call(message_id: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
            await ws.send(
                anyenv.dump_json({
                    "jsonrpc": "2.0",
                    "id": message_id,
                    "method": method,
                    "params": params,
                })
            )
            while True:
                message = anyenv.load_json(await ws.recv(), return_type=dict)
                if message.get("id") == message_id and "method" not in message:
                    return message
                if message.get("method") == "session/request_permission":
                    outcome = {"outcome": {"outcome": "selected", "optionId": "allow"}}
                    await ws.send(
                        anyenv.dump_json({"jsonrpc": "2.0", "id": message["id"], "result": outcome})
                    )

        async with asyncio.timeout(TIMEOUT):
            init = await call(1, "initialize", {"protocolVersion": 1})
            assert init["result"]["agentInfo"]["title"] == "Echo"
            session = await call(2, "session/new", {"cwd": "/tmp", "mcpServers": []})
            session_id = session["result"]["sessionId"]
            prompt = {"sessionId": session_id, "prompt": [{"type": "text", "text": "hi"}]}
            result = await call(3, "session/prompt", prompt)
        assert result["result"]["stopReason"] == "end_turn"
        await ws.send("[1, 2]")
        batch_error = anyenv.load_json(await ws.recv(), return_type=dict)
        assert batch_error["error"]["code"] == -32600


async def test_protocol_errors_and_auth(url: str) -> None:
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    async with httpx2.AsyncClient(timeout=TIMEOUT) as http:
        assert (await http.post(url, json=init)).status_code == 401
        response = await http.post(url, json=init, headers=AUTH)
        assert response.status_code == 200
        connection_id = response.headers["acp-connection-id"]
        conn_headers = {**AUTH, "Acp-Connection-Id": connection_id}
        # Batches are rejected, as are session-scoped methods without the session header
        assert (await http.post(url, json=[init], headers=conn_headers)).status_code == 400
        prompt = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {"sessionId": "s"},
        }
        missing = await http.post(url, json=prompt, headers=conn_headers)
        assert (missing.status_code, missing.text) == (400, "Missing Acp-Session-Id")
        rewind = {**prompt, "method": "session/rewind", "params": {}}
        missing = await http.post(url, json=rewind, headers=conn_headers)
        assert (missing.status_code, missing.text) == (400, "Missing Acp-Session-Id")
        bad_type = await http.post(url, content="{}", headers=conn_headers)
        assert bad_type.status_code == 415
        # One receiver per stream; unknown connections are 404
        get_headers = {**conn_headers, "Accept": "text/event-stream"}
        async with http.stream("GET", url, headers=get_headers) as stream:
            assert stream.status_code == 200
            second = await http.get(url, headers=get_headers)
            assert second.status_code == 409  # One receiver per stream
        unknown = {**AUTH, "Acp-Connection-Id": "nope", "Accept": "text/event-stream"}
        assert (await http.get(url, headers=unknown)).status_code == 404
        assert (await http.delete(url, headers=conn_headers)).status_code == 202
        assert (await http.delete(url, headers=conn_headers)).status_code == 404


STDIO_AGENT = """
import asyncio
from aclientp.agent.protocol import Agent
from aclientp.schema import (
    AgentMessageChunk, InitializeResponse, NewSessionResponse, PromptResponse, SessionNotification,
)
from aclientp.transports import serve


class Echo(Agent):
    def __init__(self, conn):
        self.conn = conn

    async def initialize(self, params):
        return InitializeResponse.create(
            title="stdio echo", name="echo", version="1", protocol_version=1
        )

    async def new_session(self, params):
        return NewSessionResponse(session_id="sess-stdio")

    async def prompt(self, params):
        update = AgentMessageChunk.text("from stdio")
        notification = SessionNotification(session_id=params.session_id, update=update)
        await self.conn.session_update(notification)
        return PromptResponse(stop_reason="end_turn")


asyncio.run(serve(lambda conn: Echo(conn)))
"""


async def test_bridge_relays_a_stdio_agent(tmp_path: Path) -> None:
    from aclientp.bridge import ACPBridge, BridgeSettings

    script = tmp_path / "echo_agent.py"
    script.write_text(STDIO_AGENT)
    port = _free_port()
    settings = BridgeSettings(port=port, log_level="WARNING")
    bridge = ACPBridge(command=sys.executable, args=[str(script)], settings=settings)
    task = asyncio.create_task(bridge.run())
    url = f"http://127.0.0.1:{port}/acp"
    try:
        async with httpx2.AsyncClient() as http:
            for _ in range(100):
                try:
                    status = await http.get(f"http://127.0.0.1:{port}/status")
                    break
                except httpx2.ConnectError:
                    await asyncio.sleep(0.05)
            assert status.json()["connections"] == 0
        recorder = RecordingClient()
        async with connect_http_transport(url) as (reader, writer):
            conn = ClientSideConnection(lambda _agent: recorder, writer, reader)
            async with asyncio.timeout(TIMEOUT):
                init = await conn.initialize(InitializeRequest(protocol_version=1))
                assert init.agent_info is not None
                assert init.agent_info.title == "stdio echo"
                session = await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
                prompt = [TextContentBlock(text="hi")]
                await conn.prompt(PromptRequest(session_id=session.session_id, prompt=prompt))
            await conn.close()
        assert recorder.texts == ["from stdio"]
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def test_shutdown_does_not_wait_for_an_attached_client() -> None:
    port = _free_port()
    shutdown = asyncio.Event()
    transport = HttpTransport(host="127.0.0.1", port=port)
    task = asyncio.create_task(serve(EchoAgent, transport, shutdown_event=shutdown))
    base = f"http://127.0.0.1:{port}"
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    async with httpx2.AsyncClient(timeout=TIMEOUT) as http:
        await _wait_until_served(http, base)
        response = await http.post(f"{base}/acp", json=init)
        headers = {
            "Acp-Connection-Id": response.headers["acp-connection-id"],
            "Accept": "text/event-stream",
        }
        async with http.stream("GET", f"{base}/acp", headers=headers) as stream:
            chunks = stream.aiter_raw()
            assert await anext(chunks) == b":\n\n"
            shutdown.set()
            assert [chunk async for chunk in chunks] == []  # Ended by the server, not cut off
            await asyncio.wait_for(task, TIMEOUT)


EOF_AGENT = """
import json, pathlib, sys

for line in sys.stdin:
    answer = {"jsonrpc": "2.0", "id": json.loads(line)["id"], "result": {"protocolVersion": 1}}
    print(json.dumps(answer), flush=True)
pathlib.Path(sys.argv[1]).write_text("clean")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM kills on Windows")
async def test_bridge_ends_on_sigterm_while_a_client_is_attached(tmp_path: Path) -> None:
    script = tmp_path / "agent.py"
    script.write_text(EOF_AGENT)
    marker = tmp_path / "marker"
    port = _free_port()
    agent = [sys.executable, str(script), str(marker)]
    bridge = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "aclientp.bridge", "--port", str(port), "--", *agent
    )
    base = f"http://127.0.0.1:{port}"
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    try:
        async with httpx2.AsyncClient(timeout=TIMEOUT) as http:
            await _wait_until_served(http, base)
            response = await http.post(f"{base}/acp", json=init)
            headers = {
                "Acp-Connection-Id": response.headers["acp-connection-id"],
                "Accept": "text/event-stream",
            }
            async with http.stream("GET", f"{base}/acp", headers=headers):
                bridge.terminate()
                await asyncio.wait_for(bridge.wait(), TIMEOUT)
    finally:
        if bridge.returncode is None:
            bridge.kill()
            await bridge.wait()
    assert marker.read_text() == "clean"  # The agent was shut down too


async def _wait_until_served(http: httpx2.AsyncClient, url: str) -> None:
    async with asyncio.timeout(TIMEOUT):
        while True:
            try:
                await http.get(url)
                break
            except httpx2.ConnectError:
                await asyncio.sleep(0.05)


async def test_websocket_client_rejected_without_token(url: str) -> None:
    ws_url = url.replace("http://", "ws://")
    with pytest.raises(WebSocketTransportError, match=r"rejected \(401\): Unauthorized"):
        async with connect_remote_transport(ws_url):
            pass


async def test_unsupported_scheme() -> None:
    with pytest.raises(ValueError, match="Unsupported ACP URL"):
        async with connect_remote_transport("ftp://agent.test/acp"):
            pass


class FloodAgent(EchoAgent):
    """Streams many updates per prompt (to fill a slow client's backlog)."""

    async def new_session(self, params: NewSessionRequest) -> NewSessionResponse:
        return NewSessionResponse(session_id="flood")

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        for i in range(50):
            await self._say(params.session_id, f"chunk {i:02d} " + "x" * 80)
        return PromptResponse(stop_reason="end_turn")


@pytest.fixture
async def flood_server() -> AsyncIterator[tuple[str, AcpHttpServer]]:
    """A flood agent behind a tiny backlog limit and a short stall timeout."""
    import uvicorn

    from aclientp.agent.connection import AgentSideConnection

    async def serve_connection(reader: Any, writer: Any) -> None:
        conn = AgentSideConnection(lambda c: FloodAgent(c), writer, reader)  # type: ignore[abstract]
        await conn.wait_closed()

    server = AcpHttpServer(serve_connection, max_buffered_bytes=500, max_output_stall=0.5)
    port = _free_port()
    config = uvicorn.Config(server.app(), host="127.0.0.1", port=port, log_level="warning")
    uvicorn_server = uvicorn.Server(config)
    task = asyncio.create_task(uvicorn_server.serve())
    while not uvicorn_server.started:
        await asyncio.sleep(0.01)
    yield f"http://127.0.0.1:{port}/acp", server
    uvicorn_server.should_exit = True
    await asyncio.wait_for(task, TIMEOUT)


@pytest.mark.parametrize("scheme", ["http", "ws"])
async def test_slow_client_gets_everything(
    flood_server: tuple[str, AcpHttpServer], scheme: str
) -> None:
    url, server = flood_server
    peaks: list[int] = []

    class SlowClient(RecordingClient):
        async def session_update(self, params: SessionNotification) -> None:
            peaks.extend(c.backlog.bytes for c in server.connections.values())
            await asyncio.sleep(0.005)
            await super().session_update(params)

    recorder = SlowClient()
    async with connect_remote_transport(url.replace("http://", f"{scheme}://")) as streams:
        reader, writer = streams
        conn = ClientSideConnection(lambda _agent: recorder, writer, reader)
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(InitializeRequest(protocol_version=1))
            await conn.new_session(NewSessionRequest(cwd="/tmp", mcp_servers=[]))
            prompt = PromptRequest(session_id="flood", prompt=[TextContentBlock(text="go")])
            result = await conn.prompt(prompt)
        await conn.close()
    assert result.stop_reason == "end_turn"
    assert len(recorder.texts) == 50
    # The agent waited instead of buffering everything (limit + one message)
    assert max(peaks) <= 500 + 400


async def test_stalled_client_is_dropped(flood_server: tuple[str, AcpHttpServer]) -> None:
    url, server = flood_server
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    async with httpx2.AsyncClient(timeout=TIMEOUT) as http:
        response = await http.post(url, json=init)
        connection_id = response.headers["acp-connection-id"]
        headers = {"Acp-Connection-Id": connection_id, "Acp-Session-Id": "flood"}
        params = {"sessionId": "flood", "prompt": [{"type": "text", "text": "go"}]}
        prompt = {"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": params}
        assert (await http.post(url, json=prompt, headers=headers)).status_code == 202
        # Nobody reads the session stream: the backlog stays bounded, then the connection goes
        async with asyncio.timeout(TIMEOUT):
            while connection_id in server.connections:
                assert server.connections[connection_id].backlog.bytes <= 500 + 400
                await asyncio.sleep(0.05)
        unknown = await http.post(url, json=prompt, headers=headers)
        assert unknown.status_code == 404


async def test_v2_http_initialize_lifecycle() -> None:
    """Streamable HTTP preserves v2 initialize rules (pre-init, retry, repeat, post-request)."""
    from tests.v2.test_runtime import EchoAgent as V2EchoAgent

    port = _free_port()
    shutdown = asyncio.Event()
    transport = HttpTransport(host="127.0.0.1", port=port)
    task = asyncio.create_task(
        serve(None, transport, v2_agent=V2EchoAgent, shutdown_event=shutdown)
    )
    endpoint = f"http://127.0.0.1:{port}/acp"
    try:
        async with httpx2.AsyncClient() as http:
            for _ in range(100):
                try:
                    await http.get(endpoint)
                    break
                except httpx2.ConnectError:
                    await asyncio.sleep(0.05)

        async with connect_http_transport(endpoint) as (reader, writer):
            buf = b""

            async def call(payload: dict[str, Any]) -> dict[str, Any]:
                nonlocal buf
                await writer.send(anyenv.dump_json(payload).encode() + b"\n")
                while b"\n" not in buf:
                    buf += await reader.receive()
                line, buf = buf.split(b"\n", 1)
                return anyenv.load_json(line, return_type=dict)

            valid_init = {
                "protocolVersion": 2,
                "info": {"name": "c", "version": "1"},
                "capabilities": {},
            }
            async with asyncio.timeout(TIMEOUT):
                # 1. Request before initialize -> -32600 (ACP-ERROR-005)
                pre = await call({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": "/tmp"},
                })
                assert pre["error"]["code"] == -32600

                # 2. Failed initialize -> -32602, transport stays open for retry (ACP-INIT-211)
                bad = await call({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "initialize",
                    "params": {"info": {"name": "c", "version": "1"}},
                })
                assert bad["error"]["code"] == -32602

                # 3. Corrected initialize succeeds
                ok1 = await call({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "initialize",
                    "params": valid_init,
                })
                assert ok1["result"]["protocolVersion"] == 2

                # 4. Repeated initialize before other requests succeeds (ACP-INIT-212)
                ok2 = await call({
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "initialize",
                    "params": valid_init,
                })
                assert ok2["result"]["protocolVersion"] == 2

                # 5. Another request, then repeated initialize -> -32600 (ACP-INIT-215)
                other = await call({"jsonrpc": "2.0", "id": 5, "method": "_tck/probe"})
                assert other["error"]["code"] == -32601
                late = await call({
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "initialize",
                    "params": valid_init,
                })
                assert late["error"]["code"] == -32600
    finally:
        shutdown.set()
        await asyncio.wait_for(task, TIMEOUT)


async def test_initialize_cancel_cleans_up_connection_and_agent_task() -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def slow_agent(reader: Any, writer: Any) -> None:
        started.set()
        try:
            async for _ in reader:
                pass
        finally:
            stopped.set()

    server = AcpHttpServer(slow_agent)
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    task = asyncio.create_task(server._initialize(init, "anonymous"))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert server.connections == {}
    assert stopped.is_set()


async def test_websocket_accept_failure_cleans_up_connection() -> None:
    stopped = asyncio.Event()

    async def agent(reader: Any, writer: Any) -> None:
        try:
            async for _ in reader:
                pass
        finally:
            stopped.set()

    from starlette.datastructures import Headers

    class FailingWebSocket:
        headers = Headers()

        async def accept(self, **_kwargs: Any) -> None:
            raise RuntimeError("client dropped during upgrade")

    server = AcpHttpServer(agent)
    with pytest.raises(RuntimeError, match="client dropped"):
        await server._websocket(FailingWebSocket())  # type: ignore[arg-type]
    assert server.connections == {}
    assert stopped.is_set()


async def test_http_endpoints_cannot_hijack_websocket_connection(
    flood_server: tuple[str, AcpHttpServer],
) -> None:
    url, server = flood_server
    ws_url = url.replace("http://", "ws://")
    async with connect_remote_transport(ws_url):
        (connection_id,) = server.connections
        assert server.connections[connection_id].connection_stream.has_receiver is True
        async with httpx2.AsyncClient(timeout=TIMEOUT) as http:
            get_resp = await http.get(
                url,
                headers={"Accept": "text/event-stream", "Acp-Connection-Id": connection_id},
            )
            post_resp = await http.post(
                url,
                json={"jsonrpc": "2.0", "method": "_inject"},
                headers={"Acp-Connection-Id": connection_id},
            )
            del_resp = await http.delete(url, headers={"Acp-Connection-Id": connection_id})
        assert get_resp.status_code == 404
        assert post_resp.status_code == 404
        assert del_resp.status_code == 404


async def test_messages_for_an_ended_agent_fail_instead_of_blocking() -> None:
    from aclientp.http_server import _AgentInput

    async def short_lived_agent(reader: Any, writer: Any) -> None:
        return

    server = AcpHttpServer(short_lived_agent)
    connection, agent_input = server._open("anonymous")
    server._start(connection, _AgentInput(agent_input), server._output(connection, lambda _: None))
    assert connection.task is not None
    await asyncio.wait_for(connection.task, TIMEOUT)

    message = {"jsonrpc": "2.0", "method": "_note"}

    async def flood() -> None:
        for _ in range(2000):  # More than the agent input's buffer holds
            await connection.send_to_agent(message)

    with pytest.raises(ConnectionError):
        await asyncio.wait_for(flood(), TIMEOUT)


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_stream_can_be_opened_again_after_a_client_that_left_before_the_headers(
    spec_version: str,
) -> None:
    """The receiver slot is given back even when the response body never starts.

    ``send`` fails on the response start (the client is gone, ASGI 2.4), so the body
    generator never runs; the next GET of the stream must not be refused with 409.
    """

    async def agent(reader: Any, writer: Any) -> None:
        async for line in reader:
            request = anyenv.load_json(line.decode())
            result = {"jsonrpc": "2.0", "id": request["id"], "result": {"protocolVersion": 1}}
            await writer.send((anyenv.dump_json(result) + "\n").encode())

    server = AcpHttpServer(agent)
    app = server.app()
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    connection_id = (await server._initialize(init, "anonymous")).headers["acp-connection-id"]
    stream = server.connections[connection_id].connection_stream

    async def get(*, client_gone: bool) -> list[int]:
        statuses: list[int] = []
        first_chunk = asyncio.Event()
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/acp",
            "query_string": b"",
            "headers": [
                (b"accept", b"text/event-stream"),
                (b"acp-connection-id", connection_id.encode()),
            ],
            "asgi": {"version": "3.0", "spec_version": spec_version},
        }

        async def receive() -> dict[str, Any]:
            await first_chunk.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                statuses.append(message["status"])
                if client_gone:
                    raise OSError("client gone")
            else:
                first_chunk.set()
                if spec_version == "2.4":  # where a disconnect shows as a failing send
                    raise OSError("client gone")

        with contextlib.suppress(OSError, ClientDisconnect):
            await asyncio.wait_for(app(scope, receive, send), TIMEOUT)
        return statuses

    try:
        assert await get(client_gone=True) == [200]
        assert stream.has_receiver is False
        assert await get(client_gone=False) == [200]
        assert stream.has_receiver is False
    finally:
        await server.close()


async def _answer_initialize(reader: Any, writer: Any) -> None:
    async for line in reader:
        request = anyenv.load_json(line.decode())
        result = {"jsonrpc": "2.0", "id": request["id"], "result": {"protocolVersion": 1}}
        await writer.send((anyenv.dump_json(result) + "\n").encode())


INITIALIZE = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}


async def test_a_client_that_never_comes_back_loses_its_connection() -> None:
    ended = asyncio.Event()

    async def agent(reader: Any, writer: Any) -> None:
        await _answer_initialize(reader, writer)
        ended.set()

    server = AcpHttpServer(agent, idle_timeout=0.01)
    response = await server._initialize(INITIALIZE, "anonymous")
    assert response.status_code == 200
    await asyncio.wait_for(ended.wait(), TIMEOUT)
    assert server.connections == {}


async def test_an_open_stream_keeps_the_connection() -> None:
    server = AcpHttpServer(_answer_initialize)
    response = await server._initialize(INITIALIZE, "anonymous")
    connection = server.connections[response.headers["acp-connection-id"]]
    after_initialize = connection.idle_timer
    assert after_initialize is not None

    reading, gone = asyncio.Event(), asyncio.Event()
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/acp",
        "query_string": b"",
        "headers": [
            (b"accept", b"text/event-stream"),
            (b"acp-connection-id", connection.connection_id.encode()),
        ],
        "asgi": {"version": "3.0", "spec_version": "2.3"},
    }

    async def receive() -> dict[str, Any]:
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body":
            reading.set()

    client = asyncio.create_task(server.app()(scope, receive, send))
    await asyncio.wait_for(reading.wait(), TIMEOUT)
    assert after_initialize.cancelled()
    assert connection.idle_timer is None
    connection.seen()  # A POST meanwhile
    assert connection.idle_timer is None

    connection.idle_timeout = 0.01
    gone.set()
    await asyncio.wait_for(client, TIMEOUT)
    assert connection.task is not None
    await asyncio.wait_for(connection.task, TIMEOUT)
    assert server.connections == {}


async def test_each_post_starts_the_time_without_client_again() -> None:
    server = AcpHttpServer(_answer_initialize)
    response = await server._initialize(INITIALIZE, "anonymous")
    connection_id = response.headers["acp-connection-id"]
    connection = server.connections[connection_id]
    after_initialize = connection.idle_timer
    transport = httpx2.ASGITransport(app=server.app())
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
        headers = {"Acp-Connection-Id": connection_id}
        ping = {"jsonrpc": "2.0", "id": 2, "method": "_ping"}
        assert (await http.post("/acp", json=ping, headers=headers)).status_code == 202
        assert after_initialize is not None
        assert after_initialize.cancelled()
        after_post = connection.idle_timer
        assert after_post is not None
        assert not after_post.cancelled()
        assert (await http.delete("/acp", headers=headers)).status_code == 202
    assert after_post.cancelled()


@pytest.mark.parametrize("never", [None, 0])
async def test_connections_without_an_idle_time(never: float | None) -> None:
    server = AcpHttpServer(_answer_initialize, idle_timeout=never)
    response = await server._initialize(INITIALIZE, "anonymous")
    assert server.connections[response.headers["acp-connection-id"]].idle_timer is None
    await server.close()

    websocket, _ = AcpHttpServer(_answer_initialize)._open("anonymous", websocket=True)
    websocket.seen()
    assert websocket.idle_timer is None


@pytest.mark.parametrize(
    ("options", "expected"),
    [([], 600.0), (["--idle-timeout", "5"], 5.0), (["--idle-timeout=0"], None)],
)
def test_bridge_idle_timeout_option(
    options: list[str], expected: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aclientp.bridge import __main__ as cli

    started: list[Any] = []
    monkeypatch.setattr(cli.anyio, "run", started.append)
    monkeypatch.setattr(sys, "argv", ["aclientp-bridge", *options, "my-agent"])
    cli.main()
    [run] = started
    assert run.__self__._server.idle_timeout == expected


def test_cors_gets_origins_in_the_form_browsers_send() -> None:
    from starlette.middleware.cors import CORSMiddleware

    async def agent(reader: Any, writer: Any) -> None:
        return

    server = AcpHttpServer(agent, allow_origins=["https://App.Example.com/"])
    (cors,) = [m for m in server.app().user_middleware if m.cls is CORSMiddleware]
    assert cors.kwargs["allow_origins"] == ["https://app.example.com"]
