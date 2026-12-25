"""MCP-over-ACP with a real FastMCP server behind the provider (both ACP ends in-process)."""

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
    McpAdmission,
    McpNotification,
    McpOverAcpCaller,
    McpOverAcpProvider,
    McpServerRegistration,
)
from tests.streams import TIMEOUT, MemoryReader, MemoryWriter


fastmcp = pytest.importorskip("fastmcp")

from aclientp.mcp_fastmcp import FastMCPHandler, current_mcp_operation, fastmcp_handler  # noqa: E402


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fastmcp import FastMCP

    from aclientp.schema import MessageMcpNotification, MessageMcpRequest, MessageMcpResponse


def _pipe() -> tuple[MemoryWriter, MemoryReader]:
    send, receive = anyio.create_memory_object_stream[bytes](100)
    return MemoryWriter(send), MemoryReader(receive)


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
class Setup:
    client: ClientSideConnection
    agent: AgentSideConnection
    provider: McpOverAcpProvider
    caller: McpOverAcpCaller
    server: FastMCP[Any]
    handler: FastMCPHandler
    gate: asyncio.Event
    """Released by the test to let the `slow` tool finish."""
    seen: list[tuple[str | None, str | None]]
    """(session_id, tool_call_id) each `whoami` call saw."""
    cancelled: asyncio.Event

    def register(self, **kwargs: Any) -> McpServerRegistration:
        return self.provider.register_server(
            self.client, name="project", handler=self.handler, **kwargs
        )

    async def request(
        self, registration: McpServerRegistration, method: str, params: Any = None, **kwargs: Any
    ) -> Any:
        coro = self.caller.request(self.agent, registration.server_id, method, params, **kwargs)
        return await asyncio.wait_for(coro, TIMEOUT)


def _server(gate: asyncio.Event, seen: list[Any], cancelled: asyncio.Event) -> FastMCP[Any]:
    from fastmcp import Context, FastMCP

    server = FastMCP("project")

    @server.tool
    def echo(message: str) -> str:
        """Echo the message."""
        return message

    @server.tool
    def whoami() -> str:
        operation = current_mcp_operation()
        assert operation is not None
        seen.append((operation.session_id, operation.tool_call_id))
        return operation.session_id or "-"

    @server.tool
    async def slow(ctx: Context) -> str:
        await ctx.report_progress(1, 2, "halfway")
        try:
            await gate.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    @server.resource("notes://readme", mime_type="text/plain")
    def readme() -> str:
        return "read me"

    @server.prompt
    def greet(name: str) -> str:
        """Greet someone."""
        return f"Hello, {name}!"

    return server


@pytest.fixture
async def setup() -> AsyncIterator[Setup]:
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
    gate, seen, cancelled = asyncio.Event(), [], asyncio.Event()
    server = _server(gate, seen, cancelled)
    async with fastmcp_handler(server) as handler:
        yield Setup(client, agent, provider, caller, server, handler, gate, seen, cancelled)
    await client.close()
    await agent.close()


async def test_discover_and_list(setup: Setup) -> None:
    project = setup.register()
    discovered = await setup.request(project, "server/discover")
    assert not discovered.is_error, discovered.error
    assert "tools" in discovered.result["capabilities"]

    tools = await setup.request(project, "tools/list")
    assert {tool["name"] for tool in tools.result["tools"]} == {"echo", "whoami", "slow"}
    resources = await setup.request(project, "resources/list")
    assert [r["uri"] for r in resources.result["resources"]] == ["notes://readme"]
    prompts = await setup.request(project, "prompts/list")
    assert [p["name"] for p in prompts.result["prompts"]] == ["greet"]


async def test_tool_resource_and_prompt(setup: Setup) -> None:
    project = setup.register()
    call = await setup.request(
        project, "tools/call", {"name": "echo", "arguments": {"message": "hi"}}
    )
    assert not call.is_error, call.error
    assert call.result["content"] == [{"type": "text", "text": "hi"}]
    assert call.result.get("isError") is not True

    read = await setup.request(project, "resources/read", {"uri": "notes://readme"})
    assert read.result["contents"][0]["text"] == "read me"

    prompt = await setup.request(
        project, "prompts/get", {"name": "greet", "arguments": {"name": "Ada"}}
    )
    assert prompt.result["messages"][0]["content"]["text"] == "Hello, Ada!"


async def test_unknown_tool_and_method_are_inner_errors(setup: Setup) -> None:
    project = setup.register()
    unknown_tool = await setup.request(project, "tools/call", {"name": "nope", "arguments": {}})
    # FastMCP answers an unknown tool with a tool error result
    assert unknown_tool.result["isError"] is True
    assert unknown_tool.result["content"][0]["text"] == "Unknown tool: 'nope'"
    unknown_method = await setup.request(project, "nope/nope")
    assert unknown_method.error is not None
    assert unknown_method.error["code"] == -32601


async def test_tools_see_the_acp_attribution(setup: Setup) -> None:
    project = setup.register()
    call = {"name": "whoami", "arguments": {}}
    await setup.request(project, "tools/call", call, session_id="s1", tool_call_id="t1")
    await setup.request(project, "tools/call", call)
    assert setup.seen == [("s1", "t1"), (None, None)]
    assert current_mcp_operation() is None


async def test_progress_reaches_the_caller(setup: Setup) -> None:
    project = setup.register()
    received: list[McpNotification] = []
    setup.gate.set()
    outcome = await setup.request(
        project,
        "tools/call",
        {"name": "slow", "arguments": {}, "_meta": {"progressToken": "p1"}},
        on_notification=received.append,
    )
    assert outcome.result["content"][0]["text"] == "done"
    assert [n.method for n in received] == ["notifications/progress"]
    assert received[0].params is not None
    assert received[0].params["progressToken"] == "p1"
    assert received[0].params["progress"] == 1
    assert received[0].params["message"] == "halfway"


async def test_cancelling_a_call_cancels_the_tool(setup: Setup) -> None:
    project = setup.register()
    progressed = asyncio.Event()
    call = asyncio.create_task(
        setup.caller.request(
            setup.agent,
            project.server_id,
            "tools/call",
            {"name": "slow", "arguments": {}, "_meta": {"progressToken": "p"}},
            on_notification=lambda _: progressed.set(),
        )
    )
    await asyncio.wait_for(progressed.wait(), TIMEOUT)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await asyncio.wait_for(setup.cancelled.wait(), TIMEOUT)
    # The handler keeps serving
    echo = await setup.request(
        project, "tools/call", {"name": "echo", "arguments": {"message": "x"}}
    )
    assert echo.result["content"][0]["text"] == "x"


async def test_list_changed_through_subscriptions_listen(setup: Setup) -> None:
    project = setup.register()
    received: list[McpNotification] = []
    acknowledged = asyncio.Event()

    def on_notification(notification: McpNotification) -> None:
        received.append(notification)
        if notification.method == "notifications/subscriptions/acknowledged":
            acknowledged.set()

    listen = asyncio.create_task(
        setup.caller.request(
            setup.agent,
            project.server_id,
            "subscriptions/listen",
            {"notifications": {"toolsListChanged": True}},
            request_id="listen-1",
            on_notification=on_notification,
        )
    )
    await asyncio.wait_for(acknowledged.wait(), TIMEOUT)
    setup.server.add_tool(fastmcp.tools.Tool.from_function(lambda: "new", name="added"))
    await setup.server.notify_tools_changed()
    for _ in range(100):
        if any(n.method == "notifications/tools/list_changed" for n in received):
            break
        await asyncio.sleep(0.01)
    listen.cancel()
    with pytest.raises(asyncio.CancelledError):
        await listen
    changed = [n for n in received if n.method == "notifications/tools/list_changed"]
    assert changed
    # Tagged with the caller's own request ID
    assert changed[0].params is not None
    assert changed[0].params["_meta"]["io.modelcontextprotocol/subscriptionId"] == "listen-1"


async def test_admit_still_applies(setup: Setup) -> None:
    def admit(request: McpAdmission) -> None:
        if request.tool_name == "whoami":
            request.require_session()

    project = setup.register(admit=admit)
    call = {"name": "whoami", "arguments": {}}
    with pytest.raises(RequestError) as info:
        await setup.request(project, "tools/call", call)
    assert info.value.code == -32602
    assert setup.seen == []
    await setup.request(project, "tools/call", call, session_id="s1")
    assert setup.seen == [("s1", None)]


async def test_closed_handler_refuses_requests(setup: Setup) -> None:
    project = setup.register()
    await setup.handler.aclose()
    with pytest.raises(RequestError) as info:
        await setup.request(project, "tools/list")
    assert info.value.code == -32603


async def test_lazy_start_and_shared_handler() -> None:
    gate, seen, cancelled = asyncio.Event(), [], asyncio.Event()
    handler = FastMCPHandler(_server(gate, seen, cancelled))
    provider = McpOverAcpProvider()
    caller = McpOverAcpCaller()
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
    try:
        # Two registrations on one handler, the same request ID in flight on both
        one = provider.register_server(client, name="one", handler=handler)
        two = provider.register_server(client, name="two", handler=handler)
        call = {"name": "slow", "arguments": {}, "_meta": {"progressToken": "p"}}
        progressed: list[McpNotification] = []
        calls = [
            asyncio.create_task(
                caller.request(
                    agent,
                    server.server_id,
                    "tools/call",
                    call,
                    request_id="same",
                    on_notification=progressed.append,
                )
            )
            for server in (one, two)
        ]
        for _ in range(200):
            if len(progressed) == 2:
                break
            await asyncio.sleep(0.01)
        assert len(progressed) == 2
        gate.set()
        outcomes = await asyncio.wait_for(asyncio.gather(*calls), TIMEOUT)
        assert [o.result["content"][0]["text"] for o in outcomes] == ["done", "done"]
    finally:
        await handler.aclose()
        await client.close()
        await agent.close()


async def test_a_failing_lifespan_fails_start() -> None:
    from contextlib import asynccontextmanager

    from fastmcp import FastMCP

    @asynccontextmanager
    async def lifespan(server: FastMCP[Any]) -> AsyncIterator[None]:
        raise RuntimeError("no database")
        yield

    handler = FastMCPHandler(FastMCP("broken", lifespan=lifespan))
    with pytest.raises(RuntimeError, match="no database"):
        await handler.start()
    with pytest.raises(RuntimeError, match="closed"):
        await handler.start()


@dataclass
class SlowLifespan:
    """A server whose lifespan waits for the test before the server is ready."""

    starting: asyncio.Event
    release: asyncio.Event
    events: list[str]

    @classmethod
    def handler(cls) -> tuple[SlowLifespan, FastMCPHandler]:
        from contextlib import asynccontextmanager

        from fastmcp import FastMCP

        state = cls(asyncio.Event(), asyncio.Event(), [])

        @asynccontextmanager
        async def lifespan(server: FastMCP[Any]) -> AsyncIterator[None]:
            state.starting.set()
            try:
                await state.release.wait()
                state.events.append("up")
                yield
            finally:
                state.events.append("down")

        return state, FastMCPHandler(FastMCP("slow", lifespan=lifespan))


async def test_a_request_cancelled_during_the_start_does_not_stop_the_server() -> None:
    state, handler = SlowLifespan.handler()
    try:
        async with asyncio.timeout(TIMEOUT):
            first = asyncio.create_task(handler.start())
            await state.starting.wait()
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(handler.start())
            await asyncio.sleep(0)
            assert not second.done()  # waits for the start that goes on
            state.release.set()
            await second
            assert handler._write is not None
            await handler.start()
        assert state.events == ["up"]
    finally:
        await handler.aclose()
    assert state.events == ["up", "down"]


async def test_cancelled_while_entering_the_handler_stops_the_server() -> None:
    state, handler = SlowLifespan.handler()
    async with asyncio.timeout(TIMEOUT):
        entering = asyncio.create_task(handler.__aenter__())
        await state.starting.wait()
        entering.cancel()
        with pytest.raises(asyncio.CancelledError):
            await entering
    assert state.events == ["down"]


async def test_lazy_start_does_not_inherit_the_callers_context() -> None:
    from contextvars import ContextVar

    from fastmcp import FastMCP

    marker: ContextVar[str] = ContextVar("marker")
    marker.set("first request")
    handler = fastmcp_handler(FastMCP("ctx"))
    await handler.start()
    try:
        runner = handler._runner
        assert runner is not None
        assert marker not in runner.get_context()
    finally:
        await handler.aclose()
