"""MCP-over-ACP: provider and caller over in-process ACP connections (v1 and v2)."""

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import anyio
import pytest

from aclientp.agent.connection import AgentSideConnection
from aclientp.agent.implementations.testing import TestAgent
from aclientp.client.connection import ClientSideConnection
from aclientp.client.implementations import NoOpClient
from aclientp.exceptions import RequestError
from aclientp.mcp_over_acp import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_CLIENT_INFO,
    MCP_META_PROTOCOL_VERSION,
    MCP_PROTOCOL_VERSION,
    McpAdmission,
    McpBindingErrorCode,
    McpNotification,
    McpOperation,
    McpOutcome,
    McpOverAcpCaller,
    McpOverAcpProvider,
    McpProtocolError,
    McpSessionError,
    is_acp_mcp_server,
    with_mcp_request_meta,
)
from aclientp.schema import (
    MessageMcpNotification,
    MessageMcpRequest,
    MessageMcpResponse,
    NewSessionRequest,
)
from aclientp.schema.v2 import (
    Implementation,
    InitializeRequest as V2InitializeRequest,
    InitializeResponse as V2InitializeResponse,
    MessageMcpNotification as V2MessageMcpNotification,
    MessageMcpRequest as V2MessageMcpRequest,
    MessageMcpResponse as V2MessageMcpResponse,
)
from aclientp.v2.agent import Agent as V2Agent, AgentSideConnection as V2AgentSideConnection
from aclientp.v2.client import Client as V2Client, ClientSideConnection as V2ClientSideConnection
from tests.streams import TIMEOUT, MemoryReader, MemoryWriter


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _pipe() -> tuple[MemoryWriter, MemoryReader]:
    send, receive = anyio.create_memory_object_stream[bytes](100)
    return MemoryWriter(send), MemoryReader(receive)


# --- v1 sides: the client provides the servers, the agent calls them --------------------


class ProvidingClient(NoOpClient):
    def __init__(self, conn: ClientSideConnection, provider: McpOverAcpProvider) -> None:
        self.conn = conn
        self.provider = provider

    async def mcp_message(self, params: MessageMcpRequest) -> MessageMcpResponse:
        return (await self.provider.handle_request(self.conn, params)).to_v1()


class CallingAgent(TestAgent):
    def __init__(self, conn: AgentSideConnection, caller: McpOverAcpCaller) -> None:
        super().__init__()
        self.conn = conn
        self.caller = caller

    async def mcp_notification(self, params: MessageMcpNotification) -> None:
        await self.caller.handle_notification(self.conn, params)


@dataclass
class Pair:
    client: ClientSideConnection
    """The client's side: provides the servers."""
    agent: AgentSideConnection
    """The agent's side: calls them."""
    provider: McpOverAcpProvider
    caller: McpOverAcpCaller
    agent_output: MemoryWriter
    """The agent's stream to the client: closing it is the agent going away."""


@pytest.fixture
async def pair() -> AsyncIterator[Pair]:
    provider = McpOverAcpProvider()
    caller = McpOverAcpCaller(client_info={"name": "agent", "version": "1"})
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent = AgentSideConnection(
        lambda conn: CallingAgent(conn, caller), to_client_writer, to_agent_reader
    )
    client = ClientSideConnection(
        lambda conn: ProvidingClient(conn, provider),  # ty: ignore[invalid-argument-type]
        to_agent_writer,
        to_client_reader,
    )
    yield Pair(client, agent, provider, caller, to_client_writer)
    await client.close()
    await agent.close()


async def _echo(operation: McpOperation) -> McpOutcome:
    params = operation.params or {}
    text = params.get("arguments", {}).get("message", "")
    return McpOutcome(result={"content": [{"type": "text", "text": text}], "isError": False})


async def test_tool_call_round_trip_with_attribution_and_progress(pair: Pair) -> None:
    seen: list[McpOperation] = []

    async def handler(operation: McpOperation) -> McpOutcome:
        seen.append(operation)
        await operation.notify("notifications/progress", {"progressToken": "p", "progress": 1})
        return await _echo(operation)

    tools = pair.provider.register_server(pair.client, name="tools", handler=handler)
    received: list[McpNotification] = []
    outcome = await asyncio.wait_for(
        pair.caller.request(
            pair.agent,
            tools.server_id,
            "tools/call",
            {"name": "echo", "arguments": {"message": "hi"}},
            session_id="s1",
            tool_call_id="call-1",
            on_notification=received.append,
        ),
        TIMEOUT,
    )

    assert not outcome.is_error
    assert outcome.result["content"][0]["text"] == "hi"
    (operation,) = seen
    assert operation.server_id == tools.server_id
    assert operation.method == "tools/call"
    assert operation.session_id == "s1"
    assert operation.tool_call_id == "call-1"
    assert operation.protocol_version == MCP_PROTOCOL_VERSION
    assert operation.client_info == {"name": "agent", "version": "1"}
    assert operation.client_capabilities == {}
    assert received == [
        McpNotification("notifications/progress", {"progressToken": "p", "progress": 1})
    ]


async def test_declaration_goes_into_session_setup(pair: Pair) -> None:
    tools = pair.provider.register_server(pair.client, name="tools", handler=_echo, server_id="t")
    request = NewSessionRequest(cwd="/w", mcp_servers=[tools.declaration])
    wire = request.model_dump(mode="json", by_alias=True, exclude_none=True)
    assert wire["mcpServers"] == [{"type": "acp", "name": "tools", "serverId": "t"}]
    assert is_acp_mcp_server(tools.declaration)
    assert is_acp_mcp_server(tools.v2_declaration)
    assert is_acp_mcp_server(wire["mcpServers"][0])
    assert not is_acp_mcp_server({"type": "http", "name": "x", "url": "http://x"})


async def test_inner_errors_are_outcomes_not_acp_errors(pair: Pair) -> None:
    async def handler(operation: McpOperation) -> McpOutcome:
        # -32000 collides with ACP's auth-required code: it must stay an inner error
        raise McpProtocolError(-32000, "Unknown tool", None)

    tools = pair.provider.register_server(pair.client, name="tools", handler=handler)
    outcome = await pair.caller.request(pair.agent, tools.server_id, "tools/call", {"name": "x"})
    assert outcome.error == {"code": -32000, "message": "Unknown tool", "data": None}


async def test_null_result_and_unknown_error_fields_survive_v1(pair: Pair) -> None:
    results = iter([
        McpOutcome(result=None, meta={"m": 1}),
        McpOutcome(error={"code": 7, "message": "m", "extra": True}),
    ])

    async def handler(operation: McpOperation) -> McpOutcome:
        return next(results)

    tools = pair.provider.register_server(pair.client, name="tools", handler=handler)
    first = await pair.caller.request(pair.agent, tools.server_id, "ping")
    second = await pair.caller.request(pair.agent, tools.server_id, "ping")
    assert (first.result, first.error, first.meta) == (None, None, {"m": 1})
    assert second.error == {"code": 7, "message": "m", "extra": True}


async def test_binding_validates_the_inner_mcp_metadata(pair: Pair) -> None:
    tools = pair.provider.register_server(pair.client, name="tools", handler=_echo)
    conn = pair.agent.connection

    def envelope(meta: dict[str, Any]) -> dict[str, Any]:
        return {
            "serverId": tools.server_id,
            "requestId": "r",
            "method": "tools/list",
            "params": {"_meta": meta},
        }

    missing = await conn.send_request("mcp/message", envelope({}))
    assert missing["error"]["code"] == -32602
    old = {MCP_META_PROTOCOL_VERSION: "2025-06-18", MCP_META_CLIENT_CAPABILITIES: {}}
    unsupported = await conn.send_request("mcp/message", envelope(old))
    assert unsupported["error"] == {
        "code": -32022,
        "message": "Unsupported protocol version",
        "data": {"supported": [MCP_PROTOCOL_VERSION], "requested": "2025-06-18"},
    }


async def test_unknown_server_is_unavailable(pair: Pair) -> None:
    with pytest.raises(RequestError) as info:
        await pair.caller.request(pair.agent, "nope", "tools/list")
    assert info.value.code == McpBindingErrorCode.SERVER_UNAVAILABLE
    assert info.value.data == {"serverId": "nope"}


async def test_admit_decides_by_tool_and_session(pair: Pair) -> None:
    open_sessions = {"s1"}
    admitted: list[McpAdmission] = []

    async def admit(request: McpAdmission) -> None:
        admitted.append(request)
        if request.tool_name != "word_count":
            return
        if request.require_session() not in open_sessions:
            request.reject_session()

    handled: list[str] = []

    async def handler(operation: McpOperation) -> McpOutcome:
        handled.append(operation.method)
        return McpOutcome(result={})

    tools = pair.provider.register_server(pair.client, name="t", handler=handler, admit=admit)
    call = {"name": "word_count", "arguments": {}}

    await pair.caller.request(pair.agent, tools.server_id, "tools/list")
    await pair.caller.request(pair.agent, tools.server_id, "tools/call", call, session_id="s1")
    with pytest.raises(RequestError) as missing:
        await pair.caller.request(pair.agent, tools.server_id, "tools/call", call)
    with pytest.raises(RequestError) as rejected:
        await pair.caller.request(pair.agent, tools.server_id, "tools/call", call, session_id="x")

    assert handled == ["tools/list", "tools/call"]
    assert [a.tool_name for a in admitted] == [None, "word_count", "word_count", "word_count"]
    assert missing.value.code == -32602
    assert "needs to know which ACP session" in str(missing.value)
    assert missing.value.data == {"serverId": tools.server_id}
    assert rejected.value.code == -32602
    assert str(rejected.value) == "this MCP server rejected sessionId 'x'"
    assert rejected.value.data == {"serverId": tools.server_id, "sessionId": "x"}


async def test_a_failing_admit_check_is_a_backend_failure(pair: Pair) -> None:
    def admit(request: McpAdmission) -> None:
        raise RuntimeError("database down")

    tools = pair.provider.register_server(pair.client, name="t", handler=_echo, admit=admit)
    with pytest.raises(RequestError) as info:
        await pair.caller.request(pair.agent, tools.server_id, "tools/list")
    assert info.value.code == McpBindingErrorCode.BACKEND_FAILED
    assert str(info.value) == "MCP server admission check failed"
    assert info.value.data == {"details": "database down"}


async def test_handler_failures(pair: Pair) -> None:
    async def handler(operation: McpOperation) -> McpOutcome:
        match operation.method:
            case "boom":
                raise RequestError(-32000, "auth required")
            case "session":
                raise McpSessionError("not this one")
            case _:
                return {"result": 1}  # ty: ignore[invalid-return-type]

    tools = pair.provider.register_server(pair.client, name="t", handler=handler)
    errors = {}
    for method in ("boom", "session", "invalid"):
        with pytest.raises(RequestError) as info:
            await pair.caller.request(pair.agent, tools.server_id, method)
        errors[method] = info.value
    # The server's own ACP error never poses as a binding error code
    assert errors["boom"].code == McpBindingErrorCode.BACKEND_FAILED
    assert errors["boom"].data == {"details": "auth required", "code": -32000}
    assert errors["session"].code == McpBindingErrorCode.INVALID_PARAMS
    assert errors["invalid"].code == McpBindingErrorCode.BACKEND_FAILED


async def test_duplicate_ids_and_the_active_request_limit(pair: Pair) -> None:
    release = asyncio.Event()
    started = asyncio.Event()

    async def handler(operation: McpOperation) -> McpOutcome:
        started.set()
        await release.wait()
        return McpOutcome(result={})

    tools = pair.provider.register_server(
        pair.client, name="t", handler=handler, max_active_requests=1
    )
    first = asyncio.create_task(
        pair.caller.request(pair.agent, tools.server_id, "x", request_id="r1")
    )
    await asyncio.wait_for(started.wait(), TIMEOUT)
    # The caller refuses to reuse its own active ID; a raw duplicate reaches the provider
    with pytest.raises(ValueError, match="already active"):
        await pair.caller.request(pair.agent, tools.server_id, "x", request_id="r1")
    raw = {"serverId": tools.server_id, "requestId": "r1", "method": "x"}
    with pytest.raises(RequestError) as duplicate:
        await pair.agent.connection.send_request("mcp/message", raw)
    with pytest.raises(RequestError) as limited:
        await pair.caller.request(pair.agent, tools.server_id, "x", request_id="r2")
    release.set()
    await asyncio.wait_for(first, TIMEOUT)

    assert duplicate.value.code == McpBindingErrorCode.INVALID_PARAMS
    assert limited.value.code == McpBindingErrorCode.RESOURCE_LIMIT_EXCEEDED
    # The slot and the ID are free again
    await pair.caller.request(pair.agent, tools.server_id, "x", request_id="r1")


async def test_cancelling_the_caller_cancels_the_handler(pair: Pair) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(operation: McpOperation) -> McpOutcome:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return McpOutcome(result={})

    tools = pair.provider.register_server(pair.client, name="t", handler=handler)
    task = asyncio.create_task(pair.caller.request(pair.agent, tools.server_id, "slow"))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    task.cancel()
    await asyncio.wait_for(cancelled.wait(), TIMEOUT)
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_dispose_cancels_active_requests_and_retires_the_id(pair: Pair) -> None:
    started = asyncio.Event()
    late: list[str] = []

    async def handler(operation: McpOperation) -> McpOutcome:
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            await operation.notify("notifications/cleanup")  # Still part of the request
            late.append("cleaned up")
        return McpOutcome(result={})

    tools = pair.provider.register_server(pair.client, name="t", handler=handler, server_id="t")
    received: list[McpNotification] = []
    task = asyncio.create_task(
        pair.caller.request(pair.agent, "t", "slow", on_notification=received.append)
    )
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await asyncio.wait_for(tools.dispose(), TIMEOUT)
    assert late == ["cleaned up"]  # dispose() waited for the handler
    with pytest.raises(RequestError) as info:
        await asyncio.wait_for(task, TIMEOUT)
    assert info.value.code == McpBindingErrorCode.REQUEST_CANCELLED
    assert received == [McpNotification("notifications/cleanup")]
    with pytest.raises(RequestError) as gone:
        await pair.caller.request(pair.agent, "t", "x")
    assert gone.value.code == McpBindingErrorCode.SERVER_UNAVAILABLE
    with pytest.raises(ValueError, match="already registered"):
        pair.provider.register_server(pair.client, name="t", handler=_echo, server_id="t")


async def test_admit_pending_while_disposed_never_runs_the_handler(pair: Pair) -> None:
    in_admit = asyncio.Event()
    handled: list[str] = []

    async def admit(request: McpAdmission) -> None:
        in_admit.set()
        await asyncio.sleep(60)

    async def handler(operation: McpOperation) -> McpOutcome:
        handled.append(operation.method)
        return McpOutcome(result={})

    tools = pair.provider.register_server(pair.client, name="t", handler=handler, admit=admit)
    task = asyncio.create_task(pair.caller.request(pair.agent, tools.server_id, "x"))
    await asyncio.wait_for(in_admit.wait(), TIMEOUT)
    await tools.dispose()
    with pytest.raises(RequestError) as info:
        await asyncio.wait_for(task, TIMEOUT)
    assert info.value.code == McpBindingErrorCode.REQUEST_CANCELLED
    assert handled == []


async def test_caller_input_checks() -> None:
    caller = McpOverAcpCaller()
    with pytest.raises(ValueError, match="has no session_id"):
        await caller.request(object(), "s", "tools/call", tool_call_id="c")  # ty: ignore[invalid-argument-type]


def test_request_meta_keeps_what_the_caller_supplied() -> None:
    meta = {MCP_META_PROTOCOL_VERSION: "custom", "progressToken": 1}
    params = with_mcp_request_meta({"_meta": meta}, client_info={"name": "a", "version": "1"})
    assert params["_meta"] == {
        MCP_META_PROTOCOL_VERSION: "custom",
        "progressToken": 1,
        MCP_META_CLIENT_CAPABILITIES: {},
        MCP_META_CLIENT_INFO: {"name": "a", "version": "1"},
    }
    assert meta == {MCP_META_PROTOCOL_VERSION: "custom", "progressToken": 1}


def test_outcome_carrier_parsing() -> None:
    assert McpOutcome.from_wire({"result": 1, "error": {"code": 1, "message": "m"}}) == McpOutcome(
        result=1
    )
    assert McpOutcome.from_wire({"error": {"code": True, "message": "m"}}) is None
    assert McpOutcome.from_wire({"result": None, "_meta": "junk"}) == McpOutcome()
    assert McpOutcome.failure(1, "m").to_wire() == {"error": {"code": 1, "message": "m"}}
    with pytest.raises(ValueError, match="integer `code`"):
        McpOutcome(error={"code": "1", "message": "m"})


# --- v2 sides ---------------------------------------------------------------------------

INFO = Implementation(name="test", version="1")


class V2ProvidingClient(V2Client):
    def __init__(self, conn: V2ClientSideConnection, provider: McpOverAcpProvider) -> None:
        self.conn = conn
        self.provider = provider

    async def mcp_message(self, params: V2MessageMcpRequest) -> V2MessageMcpResponse:
        return (await self.provider.handle_request(self.conn, params)).to_v2()


class V2CallingAgent(V2Agent):
    def __init__(self, conn: V2AgentSideConnection, caller: McpOverAcpCaller) -> None:
        self.conn = conn
        self.caller = caller

    async def initialize(self, params: V2InitializeRequest) -> V2InitializeResponse:
        return V2InitializeResponse(protocol_version=2, info=INFO)

    async def mcp_notification(self, params: V2MessageMcpNotification) -> None:
        await self.caller.handle_notification(self.conn, params)


async def test_v2_round_trip() -> None:
    provider = McpOverAcpProvider()
    caller = McpOverAcpCaller()
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent = V2AgentSideConnection(
        lambda conn: V2CallingAgent(conn, caller), to_client_writer, to_agent_reader
    )
    client = V2ClientSideConnection(
        lambda conn: V2ProvidingClient(conn, provider), to_agent_writer, to_client_reader
    )
    try:
        await client.initialize(V2InitializeRequest(protocol_version=2, info=INFO))

        async def handler(operation: McpOperation) -> McpOutcome:
            await operation.notify("notifications/progress", {"progress": 1})
            if operation.method == "fail":
                raise McpProtocolError(-32601, "no such method", None)
            return McpOutcome(result=None)

        tools = provider.register_server(client, name="tools", handler=handler)
        assert tools.v2_declaration.server_id == tools.server_id
        received: list[McpNotification] = []

        async def listen(notification: McpNotification) -> None:
            received.append(notification)

        ok = await caller.request(agent, tools.server_id, "ping", on_notification=listen)
        failed = await caller.request(agent, tools.server_id, "fail", session_id="s")
    finally:
        await client.close()
        await agent.close()

    assert ok == McpOutcome(result=None)
    assert failed.error == {"code": -32601, "message": "no such method", "data": None}
    assert received == [McpNotification("notifications/progress", {"progress": 1})]


async def test_closing_the_connection_cancels_the_handler(pair: Pair) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(operation: McpOperation) -> McpOutcome:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return McpOutcome(result={})

    tools = pair.provider.register_server(pair.client, name="t", handler=handler)
    task = asyncio.create_task(pair.caller.request(pair.agent, tools.server_id, "slow"))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await pair.client.close()
    await asyncio.wait_for(cancelled.wait(), TIMEOUT)
    task.cancel()
    with pytest.raises((asyncio.CancelledError, ConnectionError, RequestError)):
        await task


async def test_the_peer_going_away_cancels_the_handler(pair: Pair) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(operation: McpOperation) -> McpOutcome:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return McpOutcome(result={})

    tools = pair.provider.register_server(pair.client, name="t", handler=handler)
    task = asyncio.create_task(pair.caller.request(pair.agent, tools.server_id, "slow"))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await pair.agent_output.aclose()  # The provider's side reads EOF
    await asyncio.wait_for(cancelled.wait(), TIMEOUT)
    with pytest.raises((asyncio.CancelledError, ConnectionError, RequestError)):
        await task


async def test_cleanup_survives_a_second_cancellation_and_a_second_dispose(pair: Pair) -> None:
    started = asyncio.Event()
    in_cleanup = asyncio.Event()
    finish_cleanup = asyncio.Event()
    cleaned: list[str] = []

    async def handler(operation: McpOperation) -> McpOutcome:
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            in_cleanup.set()
            await finish_cleanup.wait()  # Cancelled again here, it would not finish
            cleaned.append("done")
        return McpOutcome(result={})

    tools = pair.provider.register_server(pair.client, name="t", handler=handler)
    task = asyncio.create_task(pair.caller.request(pair.agent, tools.server_id, "slow"))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    first = asyncio.create_task(tools.dispose())
    await asyncio.wait_for(in_cleanup.wait(), TIMEOUT)
    second = asyncio.create_task(tools.dispose())
    task.cancel()  # The caller gives up too: `$/cancel_request` during the cleanup
    await asyncio.sleep(0.05)
    assert not first.done()
    assert not second.done()  # A second dispose() also waits for the cleanup
    finish_cleanup.set()
    await asyncio.wait_for(asyncio.gather(first, second), TIMEOUT)
    assert cleaned == ["done"]
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_nested_cancelled_request_is_a_handler_failure(pair: Pair) -> None:
    async def handler(operation: McpOperation) -> McpOutcome:
        raise RequestError.request_cancelled()  # e.g. a nested request the peer cancelled

    tools = pair.provider.register_server(pair.client, name="t", handler=handler)
    with pytest.raises(RequestError) as info:
        await pair.caller.request(pair.agent, tools.server_id, "x")
    assert info.value.code == McpBindingErrorCode.BACKEND_FAILED
    assert info.value.data == {"details": "Request cancelled", "code": -32800}
