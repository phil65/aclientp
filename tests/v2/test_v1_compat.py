"""Tests for client-side ACP v1 compatibility (``aclientp.v1_compat``)."""

import asyncio
from dataclasses import dataclass, field
import difflib
from typing import TYPE_CHECKING, Any

import anyenv
import anyio
import pytest

from aclientp import (
    Agent,
    AgentSideConnection,
    is_v1_initialize_result,
    v1_compat_info,
    wrap_v1_compat,
)
from aclientp.exceptions import RequestError
from aclientp.schema import (
    AgentCapabilities as V1AgentCapabilities,
    AgentMessageChunk as V1AgentMessageChunk,
    FileEditToolCallContent as V1DiffContent,
    Implementation as V1Implementation,
    InitializeRequest as V1InitializeRequest,
    InitializeResponse as V1InitializeResponse,
    LoadSessionRequest as V1LoadSessionRequest,
    LoadSessionResponse as V1LoadSessionResponse,
    McpCapabilities as V1McpCapabilities,
    NewSessionRequest as V1NewSessionRequest,
    NewSessionResponse as V1NewSessionResponse,
    PermissionOption as V1PermissionOption,
    PromptCapabilities as V1PromptCapabilities,
    PromptRequest as V1PromptRequest,
    PromptResponse as V1PromptResponse,
    RequestPermissionRequest as V1RequestPermissionRequest,
    SelectSessionConfigOption as V1SelectConfigOption,
    SessionConfigSelectOption as V1SelectOption,
    SessionNotification as V1SessionNotification,
    SetSessionConfigOptionRequest as V1SetConfigOptionRequest,
    SetSessionConfigOptionResponse as V1SetConfigOptionResponse,
    ToolCallProgress as V1ToolCallProgress,
    ToolCallStart as V1ToolCallStart,
    ToolCallUpdate as V1ToolCallUpdate,
    Usage as V1Usage,
)
from aclientp.schema.v2 import (
    AgentMessageChunk,
    AgentThoughtChunk,
    AuthMethodTerminal,
    AvailableCommandsUpdate,
    BooleanSessionConfigOption,
    CancelSessionNotification,
    ClientCapabilities,
    CloseSessionRequest,
    Command,
    ConfigOptionUpdate,
    DeleteSessionRequest,
    Diff,
    DiffPatch,
    EnvVariable,
    ForkSessionRequest,
    HttpHeader,
    IdleStateSessionUpdate,
    Implementation,
    InitializeRequest,
    InitializeResponse,
    ListSessionsRequest,
    LoginAuthRequest,
    LogoutAuthRequest,
    McpServerAcp,
    McpServerHttp,
    McpServerStdio,
    MessageMcpRequest,
    MessageMcpResponse,
    MessageMcpResult,
    ModifyDiffChange,
    NewSessionRequest,
    NewSessionResponse,
    PlanItems,
    PlanUpdate,
    PromptRequest,
    PromptResponse,
    ReplayFromStart,
    RequestPermissionRequest,
    RequestPermissionResponse,
    ResumeSessionRequest,
    RunningStateSessionUpdate,
    SelectedPermissionOutcome,
    SelectSessionConfigOption,
    SetConfigOptionBooleanRequest,
    SetConfigOptionIdRequest,
    SetSessionConfigOptionRequest,
    SetSessionConfigOptionResponse,
    SystemPrompt,
    TextCommandInput,
    TextContent,
    ToolCallPermissionSubject,
    ToolCallSessionUpdate,
    UnknownReplayFrom,
    UpdateSessionNotification,
    UserMessageChunk,
    supports,
)
from aclientp.v1_adapter import _translate_diff_to_v1_items
from aclientp.v1_compat import (
    V1_COMPAT_META_KEY,
    V1_MODE_CONFIG_ID,
    V1_MODEL_CONFIG_ID,
    V1CompatInfo,
    _normalize_tool_call_content,
    _rewrite_session_setup_params_for_v1,
    _to_v1_client_capabilities,
    format_rpc_error_detail,
)
from aclientp.v2.agent import Agent as V2Agent, AgentSideConnection as V2AgentSideConnection
from aclientp.v2.client import Client as V2Client, ClientSideConnection as V2ClientSideConnection
from tests.streams import TIMEOUT, MemoryReader, MemoryWriter, Peer, make_streams


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


INFO = Implementation(name="v2-test-client", version="1.0.0")


def _pipe() -> tuple[MemoryWriter, MemoryReader]:
    send, receive = anyio.create_memory_object_stream[bytes](100)
    return MemoryWriter(send), MemoryReader(receive)


def _made_up(message_id: str) -> str:
    """A message ID of the bridge without the part that differs per connection."""
    prefix, connection, rest = message_id.split("-", 2)
    assert prefix == "v1"
    assert len(connection) == 8
    return rest


# --- Helper unit tests ---------------------------------------------------------------


def test_is_v1_initialize_result_detects_v1_and_v1_shaped_v2() -> None:
    assert is_v1_initialize_result({"protocolVersion": 1, "agentInfo": {"name": "agy"}}) is True
    assert (
        is_v1_initialize_result({
            "protocolVersion": 2,
            "agentInfo": {"name": "antigravity-acp", "version": "1.5.2"},
            "agentCapabilities": {},
        })
        is True
    )
    assert (
        is_v1_initialize_result({
            "protocolVersion": 2,
            "info": {"name": "claude-agent-acp", "version": "0.24.0"},
            "capabilities": {},
        })
        is False
    )
    assert is_v1_initialize_result({"protocolVersion": 3, "info": {"name": "future"}}) is False
    # Python bool is a subclass of int: True must not match protocolVersion == 1.
    assert is_v1_initialize_result({"protocolVersion": True}) is False
    assert is_v1_initialize_result(None) is False
    assert is_v1_initialize_result("v1") is False


def test_format_rpc_error_detail() -> None:
    assert (
        format_rpc_error_detail("Internal error", {"details": "OAuth token expired"})
        == "Internal error: OAuth token expired"
    )
    assert (
        format_rpc_error_detail("Internal error", "Rate limit exceeded")
        == "Internal error: Rate limit exceeded"
    )
    assert format_rpc_error_detail("Auth required", {"message": "Auth required"}) == "Auth required"
    assert format_rpc_error_detail("Internal error", None) == "Internal error"
    assert (
        format_rpc_error_detail("  ", {"error": "Something broke"})
        == "Agent error: Something broke"
    )


# --- Mock raw-wire v1 agent (mirrors .ref/v1-compat.test.ts) -------------------------


type NotifyFn = Callable[[str, dict[str, Any]], Awaitable[None]]
type RequestClientFn = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
type OnPromptFn = Callable[
    [dict[str, Any], NotifyFn, RequestClientFn],
    Awaitable[dict[str, Any]],
]


type OnLoadFn = Callable[
    [dict[str, Any], NotifyFn],
    Awaitable[dict[str, Any]],
]


@dataclass
class V1MockLog:
    methods: list[str] = field(default_factory=list)
    news: list[dict[str, Any]] = field(default_factory=list)
    loads: list[dict[str, Any]] = field(default_factory=list)
    resumes: list[dict[str, Any]] = field(default_factory=list)
    forks: list[dict[str, Any]] = field(default_factory=list)
    lists: list[dict[str, Any]] = field(default_factory=list)
    set_config_options: list[dict[str, Any]] = field(default_factory=list)
    set_models: list[dict[str, Any]] = field(default_factory=list)
    set_modes: list[dict[str, Any]] = field(default_factory=list)
    closes: list[dict[str, Any]] = field(default_factory=list)
    client_responses: list[dict[str, Any]] = field(default_factory=list)


class MockV1Agent:
    """Raw JSON-RPC v1 peer for protocol translation tests."""

    def __init__(
        self,
        peer: Peer,
        *,
        protocol_version: int = 1,
        load_session: bool = True,
        supports_resume: bool = False,
        supports_list: bool = False,
        supports_close: bool = False,
        antigravity_system_prompt: bool = False,
        native_system_prompt: bool = False,
        mcp_acp: bool = False,
        native_config_options: bool = False,
        on_prompt: OnPromptFn | None = None,
        on_load: OnLoadFn | None = None,
        init_meta: dict[str, Any] | None = None,
    ) -> None:
        self.peer = peer
        self.init_meta = init_meta
        self.protocol_version = protocol_version
        self.load_session = load_session
        self.supports_resume = supports_resume
        self.supports_list = supports_list
        self.supports_close = supports_close
        self.antigravity_system_prompt = antigravity_system_prompt
        self.native_system_prompt = native_system_prompt
        self.mcp_acp = mcp_acp
        self.native_config_options = native_config_options
        self.on_prompt = on_prompt
        self.on_load = on_load
        self.log = V1MockLog()

        self.current_model = "gemini-4-neon"
        self.current_mode = "default"
        self.current_thought = "high"
        self.current_verbose = False
        self._next_id = 1000
        self._pending_client_reqs: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._loop_task = asyncio.create_task(self._run())

    def _make_native_config_options(self) -> list[dict[str, Any]]:
        thought_options = (
            [
                {"value": "low", "name": "Low"},
                {"value": "high", "name": "High"},
                {"value": "xhigh", "name": "Extra"},
            ]
            if self.current_model == "gemini-4-neon"
            else [
                {"value": "low", "name": "Low"},
                {"value": "high", "name": "High"},
            ]
        )
        return [
            {
                "id": "model",
                "name": "Model",
                "category": "model",
                "type": "select",
                "currentValue": self.current_model,
                "options": [
                    {"value": "gemini-4-neon", "name": "Gemini 4 Neon"},
                    {"value": "claude-opus-5-5", "name": "Claude Opus 5.5"},
                ],
            },
            {
                "id": "thought_level",
                "name": "Thinking Level",
                "category": "thought_level",
                "type": "select",
                "currentValue": self.current_thought,
                "options": thought_options,
            },
            {
                "id": "mode",
                "name": "Mode",
                "category": "mode",
                "type": "select",
                "currentValue": self.current_mode,
                "options": [
                    {"value": "default", "name": "Default"},
                    {"value": "plan", "name": "Plan"},
                ],
            },
            {
                "id": "verbose",
                "name": "Verbose",
                "type": "boolean",
                "currentValue": self.current_verbose,
            },
        ]

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        await self.peer.send({"jsonrpc": "2.0", "method": method, "params": params})

    async def request_client(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending_client_reqs[req_id] = fut
        await self.peer.send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        return await fut

    async def _run(self) -> None:
        try:
            while True:
                msg = await self.peer.receive()
                task = asyncio.create_task(self._dispatch(msg))
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)
        except anyio.EndOfStream, anyio.ClosedResourceError, asyncio.CancelledError:
            return

    async def _dispatch(self, msg: dict[str, Any]) -> None:
        msg_id = msg.get("id")
        if (
            isinstance(msg_id, int)
            and not isinstance(msg_id, bool)
            and "method" not in msg
            and msg_id in self._pending_client_reqs
        ):
            fut = self._pending_client_reqs.pop(msg_id)
            self.log.client_responses.append(msg)
            if not fut.done():
                fut.set_result(msg)
            return

        method = str(msg.get("method") or "")
        params: dict[str, Any] = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        self.log.methods.append(method)

        if method == "initialize":
            session_caps: dict[str, Any] = {}
            if self.supports_resume:
                session_caps["resume"] = {}
            if self.supports_list:
                session_caps["list"] = {}
            if self.supports_close:
                session_caps["close"] = {}
            if self.native_system_prompt:
                session_caps["systemPrompt"] = {}
            agent_caps: dict[str, Any] = {
                "loadSession": self.load_session,
                "promptCapabilities": {"image": True, "audio": False, "embeddedContext": True},
                "mcpCapabilities": {
                    "http": True,
                    **({"acp": True} if self.mcp_acp else {}),
                },
                "sessionCapabilities": session_caps,
            }
            if self.antigravity_system_prompt:
                agent_caps["_meta"] = {"antigravity": {"systemPrompt": {"append": True}}}
            await self.peer.send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": self.protocol_version,
                    "agentInfo": {"name": "Fake v1 Agent", "version": "1.5.24"},
                    "agentCapabilities": agent_caps,
                    "authMethods": [
                        {"id": "oauth-personal", "name": "Google", "description": "OAuth"}
                    ],
                    **({"_meta": self.init_meta} if self.init_meta is not None else {}),
                },
            })
        elif method == "session/new":
            self.log.news.append(params)
            result: dict[str, Any] = (
                {
                    "sessionId": "v1-sess-1",
                    "configOptions": self._make_native_config_options(),
                    "availableCommands": [
                        {
                            "name": "review",
                            "description": "Review code",
                            "input": {"hint": "file"},
                        }
                    ],
                }
                if self.native_config_options
                else {
                    "sessionId": "v1-sess-1",
                    "models": {
                        "currentModelId": self.current_model,
                        "availableModels": [
                            {"modelId": "gemini-4-neon", "name": "Gemini 4 Neon"},
                            {"modelId": "claude-opus-5-5", "name": "Claude Opus 5.5"},
                        ],
                    },
                    "modes": {
                        "currentModeId": self.current_mode,
                        "availableModes": [
                            {"id": "default", "name": "Default"},
                            {"id": "plan", "name": "Plan"},
                        ],
                    },
                }
            )
            await self.peer.send({"jsonrpc": "2.0", "id": msg_id, "result": result})
        elif method == "session/load":
            self.log.loads.append(params)
            if self.on_load is not None:
                outcome = await self.on_load(params, self.notify)
                if "__error" in outcome:
                    await self.peer.send({
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "error": outcome["__error"],
                    })
                else:
                    await self.peer.send({"jsonrpc": "2.0", "id": msg_id, "result": outcome})
            else:
                res: dict[str, Any] = {}
                if self.native_config_options:
                    res["configOptions"] = self._make_native_config_options()
                await self.peer.send({"jsonrpc": "2.0", "id": msg_id, "result": res})
        elif method == "session/resume":
            self.log.resumes.append(params)
            res = {}
            if self.native_config_options:
                res["configOptions"] = self._make_native_config_options()
            await self.peer.send({"jsonrpc": "2.0", "id": msg_id, "result": res})
        elif method == "session/list":
            self.log.lists.append(params)
            await self.peer.send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "sessions": [{"sessionId": "v1-sess-1", "cwd": "/work", "title": "Saved"}]
                },
            })
        elif method == "session/fork":
            self.log.forks.append(params)
            await self.peer.send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "sessionId": "v1-sess-fork-1",
                    "configOptions": self._make_native_config_options()
                    if self.native_config_options
                    else [],
                },
            })
        elif method == "session/set_config_option":
            self.log.set_config_options.append(params)
            cid = params.get("configId")
            val = params.get("value")
            if cid == "model":
                self.current_model = str(val)
            elif cid == "mode":
                self.current_mode = str(val)
            elif cid == "thought_level":
                self.current_thought = str(val)
            elif cid == "verbose" and isinstance(val, bool):
                self.current_verbose = val
            await self.peer.send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"configOptions": self._make_native_config_options()},
            })
        elif method == "session/set_model":
            self.log.set_models.append(params)
            self.current_model = str(params.get("modelId"))
            await self.peer.send({"jsonrpc": "2.0", "id": msg_id, "result": {}})
        elif method == "session/set_mode":
            self.log.set_modes.append(params)
            self.current_mode = str(params.get("modeId"))
            await self.peer.send({"jsonrpc": "2.0", "id": msg_id, "result": {}})
        elif method == "session/close":
            self.log.closes.append(params)
            await self.peer.send({"jsonrpc": "2.0", "id": msg_id, "result": {}})
        elif method == "session/prompt":
            outcome = (
                await self.on_prompt(params, self.notify, self.request_client)
                if self.on_prompt is not None
                else {"stopReason": "end_turn"}
            )
            if "__error" in outcome:
                await self.peer.send({"jsonrpc": "2.0", "id": msg_id, "error": outcome["__error"]})
            else:
                await self.peer.send({"jsonrpc": "2.0", "id": msg_id, "result": outcome})
        elif "id" in msg:
            await self.peer.send({
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })

    async def close(self) -> None:
        self._loop_task.cancel()
        for task in list(self._bg_tasks):
            task.cancel()
        await asyncio.gather(self._loop_task, *self._bg_tasks, return_exceptions=True)


class RecordingV2Client(V2Client):
    """v2 client that records updates, permissions, and MCP calls."""

    def __init__(self) -> None:
        self.updates: list[UpdateSessionNotification] = []
        self.permission_requests: list[RequestPermissionRequest] = []
        self.mcp_requests: list[MessageMcpRequest] = []
        self.idle_event = asyncio.Event()

    async def session_update(self, params: UpdateSessionNotification) -> None:
        self.updates.append(params)
        if isinstance(params.update, IdleStateSessionUpdate):
            self.idle_event.set()

    async def request_permission(
        self, params: RequestPermissionRequest
    ) -> RequestPermissionResponse:
        self.permission_requests.append(params)
        return RequestPermissionResponse(
            outcome=SelectedPermissionOutcome(option_id=params.options[0].option_id)
        )

    async def mcp_message(self, params: MessageMcpRequest) -> MessageMcpResponse:
        self.mcp_requests.append(params)
        return MessageMcpResult(result={"tools": [{"name": "box"}]})


# --- Ported cases from .ref/v1-compat.test.ts ----------------------------------------


async def test_native_v1_config_options_and_close() -> None:
    writer, reader, peer = make_streams()
    mock = MockV1Agent(
        peer,
        protocol_version=1,
        supports_close=True,
        native_config_options=True,
    )
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        init = await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        assert init.protocol_version == 2
        assert init.info.name == "Fake v1 Agent"
        assert init.info.version == "1.5.24"
        assert supports(init.capabilities, "session.prompt.image")
        assert not supports(init.capabilities, "session.prompt.audio")
        assert supports(init.capabilities, "session.prompt.embeddedContext")
        assert supports(init.capabilities, "session.mcp.http")
        assert not supports(init.capabilities, "session.mcp.acp")
        assert init.auth_methods is not None
        assert init.auth_methods[0].method_id == "oauth-personal"

        session = await asyncio.wait_for(conn.new_session(NewSessionRequest(cwd="/work")), TIMEOUT)
        assert session.session_id == "v1-sess-1"
        assert [o.config_id for o in session.config_options] == [
            "model",
            "thought_level",
            "mode",
            "verbose",
        ]
        assert session.available_commands == [
            Command(
                name="review",
                description="Review code",
                input=TextCommandInput(hint="file"),
            )
        ]

        # Switch select model -> `type: "id"` stripped; dynamic thought_level options update.
        updated = await asyncio.wait_for(
            conn.set_session_config_option(
                SetConfigOptionIdRequest(
                    session_id=session.session_id,
                    config_id="model",
                    value="claude-opus-5-5",
                )
            ),
            TIMEOUT,
        )
        assert "type" not in mock.log.set_config_options[0]
        assert mock.log.set_config_options[0] == {
            "sessionId": "v1-sess-1",
            "configId": "model",
            "value": "claude-opus-5-5",
        }
        opus_thought = next(o for o in updated.config_options if o.config_id == "thought_level")
        assert isinstance(opus_thought, SelectSessionConfigOption)
        assert [o.value for o in opus_thought.options] == ["low", "high"]  # type: ignore[union-attr]

        # Toggle boolean option -> `type: "boolean"` preserved for v1.35 compatibility.
        updated_bool = await asyncio.wait_for(
            conn.set_session_config_option(
                SetConfigOptionBooleanRequest(
                    session_id=session.session_id,
                    config_id="verbose",
                    value=True,
                )
            ),
            TIMEOUT,
        )
        assert mock.log.set_config_options[1]["type"] == "boolean"
        verbose_opt = next(o for o in updated_bool.config_options if o.config_id == "verbose")
        assert isinstance(verbose_opt, BooleanSessionConfigOption)
        assert verbose_opt.current_value is True

        await asyncio.wait_for(
            conn.close_session(CloseSessionRequest(session_id=session.session_id)), TIMEOUT
        )
        assert len(mock.log.closes) == 1
    finally:
        await conn.close()
        await mock.close()


async def test_synthesized_model_mode_options_v1_claiming_v2_and_short_circuited_close() -> None:
    writer, reader, peer = make_streams()
    mock = MockV1Agent(
        peer,
        protocol_version=2,  # v1-shaped server echoing 2
        supports_close=False,
        native_config_options=False,
    )
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        init = await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        assert init.info.name == "Fake v1 Agent"

        session = await asyncio.wait_for(conn.new_session(NewSessionRequest(cwd="/work")), TIMEOUT)
        model_opt = next(o for o in session.config_options if o.category == "model")
        mode_opt = next(o for o in session.config_options if o.category == "mode")
        assert model_opt.config_id == V1_MODEL_CONFIG_ID
        assert mode_opt.config_id == V1_MODE_CONFIG_ID

        after_model = await asyncio.wait_for(
            conn.set_session_config_option(
                SetConfigOptionIdRequest(
                    session_id=session.session_id,
                    config_id=V1_MODEL_CONFIG_ID,
                    value="claude-opus-5-5",
                )
            ),
            TIMEOUT,
        )
        assert mock.log.set_models == [{"sessionId": "v1-sess-1", "modelId": "claude-opus-5-5"}]
        assert (
            next(
                o for o in after_model.config_options if o.config_id == V1_MODEL_CONFIG_ID
            ).current_value
            == "claude-opus-5-5"
        )

        after_mode = await asyncio.wait_for(
            conn.set_session_config_option(
                SetConfigOptionIdRequest(
                    session_id=session.session_id,
                    config_id=V1_MODE_CONFIG_ID,
                    value="plan",
                )
            ),
            TIMEOUT,
        )
        assert mock.log.set_modes == [{"sessionId": "v1-sess-1", "modeId": "plan"}]
        assert (
            next(
                o for o in after_mode.config_options if o.config_id == V1_MODE_CONFIG_ID
            ).current_value
            == "plan"
        )

        # session/close short-circuited because agent didn't advertise close.
        await asyncio.wait_for(
            conn.close_session(CloseSessionRequest(session_id=session.session_id)), TIMEOUT
        )
        assert mock.log.closes == []
    finally:
        await conn.close()
        await mock.close()


async def test_complete_v1_turn_with_chunks_plan_diff_permission_mode_system_prompt_mcp() -> None:
    writer, reader, peer = make_streams()
    log_ref: list[V1MockLog] = []

    async def on_prompt(
        params: dict[str, Any],
        notify: NotifyFn,
        request_client: RequestClientFn,
    ) -> dict[str, Any]:
        session_id = str(params["sessionId"])
        assert "idempotencyKey" not in params
        sent_servers = log_ref[0].news[0]["mcpServers"]
        acp_server = next(s for s in sent_servers if s.get("type") == "acp")
        assert acp_server["name"] == "cad"

        mcp_resp = await request_client(
            "mcp/message",
            {
                "serverId": acp_server["serverId"],
                "requestId": "req-1",
                "method": "tools/list",
            },
        )
        assert mcp_resp["result"] == {"result": {"tools": [{"name": "box"}]}}

        await notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "Thinking..."},
                },
            },
        )
        await notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "plan",
                    "entries": [
                        {"content": "Read file", "priority": "high", "status": "in_progress"}
                    ],
                },
            },
        )
        await notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-1",
                    "name": "edit_file",
                    "title": "Edit notes",
                    "status": "in_progress",
                    "rawInput": {"path": "/notes.md"},
                },
            },
        )
        perm_resp = await request_client(
            "session/request_permission",
            {
                "sessionId": session_id,
                "toolCall": {"toolCallId": "tc-1", "title": "Edit notes"},
                "options": [
                    {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                    {"optionId": "reject", "name": "Reject", "kind": "reject_once"},
                ],
            },
        )
        assert perm_resp["result"] == {"outcome": {"outcome": "selected", "optionId": "allow"}}

        await notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-1",
                    "status": "completed",
                    "content": [
                        {"type": "diff", "path": "/notes.md", "oldText": "a", "newText": "b"}
                    ],
                },
            },
        )
        await notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {"sessionUpdate": "current_mode_update", "currentModeId": "plan"},
            },
        )
        await notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Hello from v1!"},
                },
            },
        )
        return {
            "stopReason": "end_turn",
            "usage": {"inputTokens": 120, "outputTokens": 30},
        }

    mock = MockV1Agent(
        peer,
        protocol_version=1,
        native_config_options=True,
        antigravity_system_prompt=True,
        mcp_acp=True,
        on_prompt=on_prompt,
    )
    log_ref.append(mock.log)
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        init = await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        assert supports(init.capabilities, "session.systemPrompt")
        assert supports(init.capabilities, "session.mcp.acp")

        session = await asyncio.wait_for(
            conn.new_session(
                NewSessionRequest(
                    cwd="/work",
                    system_prompt=SystemPrompt(
                        mode="append", content=[TextContent(text="Be concise.")]
                    ),
                    mcp_servers=[
                        McpServerStdio(
                            name="helper",
                            command="/usr/bin/helper",
                            args=["--run"],
                        ),
                        McpServerAcp(name="cad", server_id="srv-cad"),
                    ],
                )
            ),
            TIMEOUT,
        )

        # Antigravity systemPrompt.append rewritten into _meta and stripped from top-level.
        assert "systemPrompt" not in mock.log.news[0]
        assert mock.log.news[0]["_meta"]["antigravity"]["systemPrompt"]["append"] == "Be concise."
        # v2 stdio server stripped `type: "stdio"` for v1; acp server kept `type: "acp"`.
        sent_servers = mock.log.news[0]["mcpServers"]
        assert next(s for s in sent_servers if s["name"] == "helper") == {
            "name": "helper",
            "command": "/usr/bin/helper",
            "args": ["--run"],
            "env": [],
        }
        assert next(s for s in sent_servers if s["name"] == "cad") == {
            "type": "acp",
            "name": "cad",
            "serverId": "srv-cad",
        }

        prompt_resp = await asyncio.wait_for(
            conn.prompt(
                PromptRequest(
                    session_id=session.session_id,
                    prompt=[TextContent(text="Do the thing")],
                    idempotency_key="idem-1",
                )
            ),
            TIMEOUT,
        )
        assert _made_up(prompt_resp.message_id) == "prompt-1"

        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        updates = [n.update for n in client.updates]

        assert isinstance(updates[0], RunningStateSessionUpdate)

        thought = next(u for u in updates if isinstance(u, AgentThoughtChunk))
        assert _made_up(thought.message_id) == "agent_thought_chunk-1"
        assert isinstance(thought.content, TextContent)
        assert thought.content.text == "Thinking..."

        plan_update = next(u for u in updates if isinstance(u, PlanUpdate))
        assert isinstance(plan_update.plan, PlanItems)
        assert plan_update.plan.plan_id == "default"
        assert len(plan_update.plan.entries) == 1
        assert plan_update.plan.entries[0].content == "Read file"

        tool_updates = [u for u in updates if isinstance(u, ToolCallSessionUpdate)]
        assert len(tool_updates) == 2
        assert tool_updates[0].tool_call_id == "tc-1"
        assert tool_updates[0].status == "in_progress"
        assert tool_updates[1].status == "completed"
        assert tool_updates[1].content is not None
        assert len(tool_updates[1].content) == 1
        diff_content = tool_updates[1].content[0]
        assert isinstance(diff_content, Diff)
        assert len(diff_content.changes) == 1
        assert isinstance(diff_content.changes[0], ModifyDiffChange)
        assert diff_content.changes[0].path == "/notes.md"
        assert isinstance(diff_content.patch, DiffPatch)
        assert diff_content.patch.text == (
            "diff --git /notes.md /notes.md\n--- /notes.md\n+++ /notes.md\n@@ -1 +1 @@\n"
            "-a\n\\ No newline at end of file\n+b\n\\ No newline at end of file\n"
        )

        cfg_update = next(u for u in updates if isinstance(u, ConfigOptionUpdate))
        mode_cfg = next(o for o in cfg_update.config_options if o.config_id == "mode")
        assert mode_cfg.current_value == "plan"

        msg_chunk = next(u for u in updates if isinstance(u, AgentMessageChunk))
        assert _made_up(msg_chunk.message_id) == "agent_message_chunk-2"
        assert isinstance(msg_chunk.content, TextContent)
        assert msg_chunk.content.text == "Hello from v1!"

        idle = next(u for u in updates if isinstance(u, IdleStateSessionUpdate))
        assert idle.stop_reason == "end_turn"
        assert idle.usage is not None
        assert idle.usage.input_tokens == 120
        assert idle.usage.output_tokens == 30
        assert idle.usage.total_tokens == 150

        assert len(client.permission_requests) == 1
        perm = client.permission_requests[0]
        assert perm.title == "Edit notes"
        assert isinstance(perm.subject, ToolCallPermissionSubject)
        assert perm.subject.tool_call.tool_call_id == "tc-1"
        assert perm.subject.tool_call.title == "Edit notes"
        assert len(client.mcp_requests) == 1
    finally:
        await conn.close()
        await mock.close()


async def test_prompt_error_surfaces_rpc_error_details_on_idle_state_update() -> None:
    writer, reader, peer = make_streams()

    async def on_prompt(
        params: dict[str, Any],
        notify: NotifyFn,
        request_client: RequestClientFn,
    ) -> dict[str, Any]:
        return {
            "__error": {
                "code": -32603,
                "message": "Internal error",
                "data": {"details": "Invalid OAuth credentials"},
            }
        }

    mock = MockV1Agent(peer, protocol_version=1, on_prompt=on_prompt)
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        session = await asyncio.wait_for(conn.new_session(NewSessionRequest(cwd="/work")), TIMEOUT)
        await asyncio.wait_for(
            conn.prompt(
                PromptRequest(session_id=session.session_id, prompt=[TextContent(text="Hi")])
            ),
            TIMEOUT,
        )
        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)

        idle = next(
            n.update for n in client.updates if isinstance(n.update, IdleStateSessionUpdate)
        )
        assert idle.stop_reason == "error"
        assert idle.error is not None
        assert idle.error.code == -32603
        assert idle.error.message == "Internal error: Invalid OAuth credentials"
        assert idle.error.data == {"details": "Invalid OAuth credentials"}
    finally:
        await conn.close()
        await mock.close()


async def test_a_v1_agents_notices_and_compactions_reach_the_client() -> None:
    writer, reader, peer = make_streams()
    summary = {"type": "text", "text": "Kept: the plan."}

    async def on_prompt(
        params: dict[str, Any],
        notify: NotifyFn,
        request_client: RequestClientFn,
    ) -> dict[str, Any]:
        for update in (
            {"sessionUpdate": "compaction_update", "compactionId": "c1", "status": "in_progress"},
            {"sessionUpdate": "compaction_summary_chunk", "compactionId": "c1", "content": summary},
            {"sessionUpdate": "compaction_update", "compactionId": "c1", "status": "completed"},
            {"sessionUpdate": "notice", "severity": "warning", "title": "Stop says: logged"},
        ):
            await notify("session/update", {"sessionId": params["sessionId"], "update": update})
        return {"stopReason": "end_turn"}

    mock = MockV1Agent(peer, protocol_version=1, on_prompt=on_prompt)
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        session = await asyncio.wait_for(conn.new_session(NewSessionRequest(cwd="/work")), TIMEOUT)
        await asyncio.wait_for(
            conn.prompt(
                PromptRequest(session_id=session.session_id, prompt=[TextContent(text="Hi")])
            ),
            TIMEOUT,
        )
        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)

        seen = [
            n.update.model_dump(by_alias=True, exclude_unset=True)
            for n in client.updates
            if n.update.session_update.startswith(("compaction", "notice"))
        ]
        assert seen == [
            {"sessionUpdate": "compaction_update", "compactionId": "c1", "status": "in_progress"},
            {"sessionUpdate": "compaction_summary_chunk", "compactionId": "c1", "content": summary},
            {"sessionUpdate": "compaction_update", "compactionId": "c1", "status": "completed"},
            {"sessionUpdate": "notice", "severity": "warning", "title": "Stop says: logged"},
        ]
    finally:
        await conn.close()
        await mock.close()


async def test_rejects_concurrent_steering_prompt_with_method_not_found() -> None:
    writer, reader, peer = make_streams()
    prompt_started = asyncio.Event()
    release_first = asyncio.Event()

    async def on_prompt(
        params: dict[str, Any],
        notify: NotifyFn,
        request_client: RequestClientFn,
    ) -> dict[str, Any]:
        prompt_started.set()
        await release_first.wait()
        return {"stopReason": "end_turn"}

    mock = MockV1Agent(peer, protocol_version=1, on_prompt=on_prompt)
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        session = await asyncio.wait_for(conn.new_session(NewSessionRequest(cwd="/work")), TIMEOUT)

        first = await asyncio.wait_for(
            conn.prompt(
                PromptRequest(session_id=session.session_id, prompt=[TextContent(text="First")])
            ),
            TIMEOUT,
        )
        assert _made_up(first.message_id) == "prompt-1"
        await asyncio.wait_for(prompt_started.wait(), TIMEOUT)

        with pytest.raises(RequestError) as exc_info:
            await asyncio.wait_for(
                conn.prompt(
                    PromptRequest(session_id=session.session_id, prompt=[TextContent(text="Steer")])
                ),
                TIMEOUT,
            )
        assert exc_info.value.code == -32601

        release_first.set()
        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        idle = next(
            n.update for n in client.updates if isinstance(n.update, IdleStateSessionUpdate)
        )
        assert idle.stop_reason == "end_turn"
    finally:
        await conn.close()
        await mock.close()


async def test_a_prompt_retry_does_not_reach_a_v1_agent_again() -> None:
    writer, reader, peer = make_streams()
    prompts: list[Any] = []
    release = asyncio.Event()

    async def on_prompt(
        params: dict[str, Any], notify: NotifyFn, request_client: RequestClientFn
    ) -> dict[str, Any]:
        prompts.append(params["prompt"])
        await release.wait()
        return {"stopReason": "end_turn"}

    mock = MockV1Agent(peer, on_prompt=on_prompt)
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))

    async def prompt(key: str) -> str:
        request = PromptRequest(
            session_id="s", prompt=[TextContent(text="hi")], idempotency_key=key
        )
        return (await asyncio.wait_for(conn.prompt(request), TIMEOUT)).message_id

    try:
        request = InitializeRequest(protocol_version=2, info=INFO)
        await asyncio.wait_for(conn.initialize(request), TIMEOUT)
        first = await prompt("k1")
        assert await prompt("k1") == first  # While the turn runs
        with pytest.raises(RequestError):
            await prompt("k2")  # No steering: refused, so the key stays unused
        release.set()
        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        assert await prompt("k1") == first
        assert len(prompts) == 1
        client.idle_event.clear()
        assert await prompt("k2") != first
        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        assert len(prompts) == 2
    finally:
        await conn.close()
        await mock.close()


async def test_resume_fork_commands_and_config_option_updates_preserve_synthetic() -> None:
    writer, reader, peer = make_streams()

    async def on_prompt(
        params: dict[str, Any],
        notify: NotifyFn,
        request_client: RequestClientFn,
    ) -> dict[str, Any]:
        sid = str(params["sessionId"])
        await notify(
            "session/update",
            {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "available_commands_update",
                    "availableCommands": [
                        {"name": "lint", "description": "Run linter", "input": {"hint": "path"}}
                    ],
                },
            },
        )
        # Native config_option_update without model/mode should preserve synthetic ones.
        await notify(
            "session/update",
            {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": [
                        {
                            "id": "speed",
                            "name": "Speed",
                            "type": "select",
                            "currentValue": "fast",
                            "options": [
                                {
                                    "group": "perf",
                                    "name": "Performance",
                                    "options": [{"value": "fast", "name": "Fast"}],
                                }
                            ],
                        }
                    ],
                },
            },
        )
        return {"stopReason": "end_turn"}

    mock = MockV1Agent(
        peer,
        protocol_version=1,
        native_config_options=False,
        on_prompt=on_prompt,
    )
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        session = await asyncio.wait_for(conn.new_session(NewSessionRequest(cwd="/work")), TIMEOUT)
        await asyncio.wait_for(
            conn.prompt(
                PromptRequest(session_id=session.session_id, prompt=[TextContent(text="Go")])
            ),
            TIMEOUT,
        )
        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)

        cmd_update = next(
            n.update for n in client.updates if isinstance(n.update, AvailableCommandsUpdate)
        )
        assert cmd_update.available_commands == [
            Command(name="lint", description="Run linter", input=TextCommandInput(hint="path"))
        ]

        cfg_update = next(
            n.update for n in client.updates if isinstance(n.update, ConfigOptionUpdate)
        )
        ids = [o.config_id for o in cfg_update.config_options]
        assert ids == ["speed", V1_MODEL_CONFIG_ID, V1_MODE_CONFIG_ID]

        # Resume and fork responses are normalized too.
        resumed = await asyncio.wait_for(
            conn.resume_session(ResumeSessionRequest(session_id=session.session_id, cwd="/work")),
            TIMEOUT,
        )
        assert resumed.config_options == []

        forked = await asyncio.wait_for(
            conn.fork_session(ForkSessionRequest(session_id=session.session_id, cwd="/work")),
            TIMEOUT,
        )
        assert forked.session_id == "v1-sess-fork-1"
    finally:
        await conn.close()
        await mock.close()


async def test_real_v2_agent_passes_through_untouched() -> None:
    writer, reader, peer = make_streams()
    seen_requests: list[dict[str, Any]] = []

    async def run_v2_peer() -> None:
        try:
            while True:
                msg = await peer.receive()
                seen_requests.append(msg)
                method = msg.get("method")
                if method == "initialize":
                    await peer.send({
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {
                            "protocolVersion": 2,
                            "info": {"name": "real-v2", "version": "2.0.0"},
                            "capabilities": {"session": {"systemPrompt": {}, "mcp": {"acp": {}}}},
                        },
                    })
                elif method == "session/set_config_option":
                    await peer.send({
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {"configOptions": []},
                    })
        except anyio.EndOfStream, anyio.ClosedResourceError, asyncio.CancelledError:
            return

    peer_task = asyncio.create_task(run_v2_peer())
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        init = await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        assert init.info.name == "real-v2"
        assert v1_compat_info(init) is None

        # v2 `type: "id"` is NOT stripped when speaking to a real v2 agent.
        await asyncio.wait_for(
            conn.set_session_config_option(
                SetConfigOptionIdRequest(session_id="s1", config_id="model", value="m2")
            ),
            TIMEOUT,
        )
        set_req = next(m for m in seen_requests if m.get("method") == "session/set_config_option")
        assert set_req["params"] == {
            "sessionId": "s1",
            "configId": "model",
            "type": "id",
            "value": "m2",
        }
    finally:
        await conn.close()
        peer_task.cancel()
        await asyncio.gather(peer_task, return_exceptions=True)


async def test_v2_passthrough_preserves_second_frame_in_initialize_chunk() -> None:
    writer, reader, peer = make_streams()
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        init_task = asyncio.create_task(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO))
        )
        req = await peer.receive()
        frames = [
            {
                "jsonrpc": "2.0",
                "id": req["id"],
                "result": {"protocolVersion": 2, "info": {"name": "v2", "version": "2.0"}},
            },
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "s1",
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "messageId": "m1",
                        "content": {"type": "text", "text": "hello"},
                    },
                },
            },
        ]
        await peer.send_raw("".join(anyenv.dump_json(f) + "\n" for f in frames).encode())
        init = await asyncio.wait_for(init_task, TIMEOUT)
        assert init.protocol_version == 2
        await asyncio.wait_for(conn.connection.wait_for_notifications(), TIMEOUT)
        assert len(client.updates) == 1
        assert isinstance(client.updates[0].update, AgentMessageChunk)
        assert client.updates[0].update.message_id == "m1"
    finally:
        await conn.close()


# --- End-to-end tests with real aclientp v1 and v2 AgentSideConnection ---------------


class RealV1TestAgent(Agent):
    """Real aclientp v1 Agent exercising text chunks, tool calls, permissions, and load."""

    def __init__(self, conn: AgentSideConnection) -> None:
        self.conn = conn
        self.received_prompts: list[V1PromptRequest] = []
        self.loaded_sessions: list[V1LoadSessionRequest] = []

    async def initialize(self, params: V1InitializeRequest) -> V1InitializeResponse:
        return V1InitializeResponse(
            protocol_version=1,
            agent_info=V1Implementation(name="real-v1-agent", version="1.2.3"),
            agent_capabilities=V1AgentCapabilities(
                load_session=True,
                prompt_capabilities=V1PromptCapabilities(image=True, embedded_context=True),
                mcp_capabilities=V1McpCapabilities(http=True),
            ),
        )

    async def new_session(self, params: V1NewSessionRequest) -> V1NewSessionResponse:
        return V1NewSessionResponse(
            session_id="real-v1-session",
            config_options=[
                V1SelectConfigOption(
                    id="model",
                    name="Model",
                    category="model",
                    current_value="fast",
                    options=[
                        V1SelectOption(value="fast", name="Fast"),
                        V1SelectOption(value="smart", name="Smart"),
                    ],
                )
            ],
        )

    async def load_session(self, params: V1LoadSessionRequest) -> V1LoadSessionResponse:
        self.loaded_sessions.append(params)
        await self.conn.session_update(
            V1SessionNotification(
                session_id=params.session_id,
                update=V1AgentMessageChunk.text("Replayed history"),
            )
        )
        return V1LoadSessionResponse(
            config_options=[
                V1SelectConfigOption(
                    id="model",
                    name="Model",
                    category="model",
                    current_value="smart",
                    options=[
                        V1SelectOption(value="fast", name="Fast"),
                        V1SelectOption(value="smart", name="Smart"),
                    ],
                )
            ]
        )

    async def set_session_config_option(
        self, params: V1SetConfigOptionRequest
    ) -> V1SetConfigOptionResponse:
        assert params.type is None
        return V1SetConfigOptionResponse(
            config_options=[
                V1SelectConfigOption(
                    id="model",
                    name="Model",
                    category="model",
                    current_value=str(params.value),
                    options=[
                        V1SelectOption(value="fast", name="Fast"),
                        V1SelectOption(value="smart", name="Smart"),
                    ],
                )
            ]
        )

    async def prompt(self, params: V1PromptRequest) -> V1PromptResponse:
        self.received_prompts.append(params)
        await self.conn.session_update(
            V1SessionNotification(
                session_id=params.session_id,
                update=V1ToolCallStart(
                    tool_call_id="tc-real-1",
                    title="Write file",
                    status="in_progress",
                ),
            )
        )
        perm = await self.conn.request_permission(
            V1RequestPermissionRequest(
                session_id=params.session_id,
                tool_call=V1ToolCallUpdate(tool_call_id="tc-real-1", title="Write file"),
                options=[
                    V1PermissionOption(option_id="allow", name="Allow", kind="allow_once"),
                    V1PermissionOption(option_id="deny", name="Deny", kind="reject_once"),
                ],
            )
        )
        assert perm.outcome.outcome == "selected"
        await self.conn.session_update(
            V1SessionNotification(
                session_id=params.session_id,
                update=V1ToolCallProgress(
                    tool_call_id="tc-real-1",
                    status="completed",
                    content=[V1DiffContent(path="/work/out.txt", old_text=None, new_text="ok")],
                ),
            )
        )
        await self.conn.session_update(
            V1SessionNotification(
                session_id=params.session_id,
                update=V1AgentMessageChunk.text("Done!"),
            )
        )
        return V1PromptResponse(
            stop_reason="end_turn",
            usage=V1Usage(input_tokens=50, output_tokens=10, total_tokens=60),
        )


async def test_e2e_v2_client_drives_real_v1_agent() -> None:
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()

    agents: list[RealV1TestAgent] = []

    def make_agent(conn: AgentSideConnection) -> RealV1TestAgent:
        agent = RealV1TestAgent(conn)
        agents.append(agent)
        return agent

    agent_conn = AgentSideConnection(make_agent, to_client_writer, to_agent_reader)
    client = RecordingV2Client()
    client_conn = V2ClientSideConnection(client, *wrap_v1_compat(to_agent_writer, to_client_reader))
    try:
        init = await asyncio.wait_for(
            client_conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        assert init.protocol_version == 2
        assert init.info.name == "real-v1-agent"
        assert init.info.version == "1.2.3"
        assert supports(init.capabilities, "session.prompt.image")
        assert supports(init.capabilities, "session.mcp.http")

        # The v1 agent's real session support, in `_meta`.
        compat = v1_compat_info(init)
        assert compat is not None
        assert compat.protocol_version == 1
        assert compat.supports_load
        assert compat.can_resume
        assert not compat.supports_resume
        assert not compat.supports_list
        assert not compat.supports_close
        assert compat.agent_capabilities["loadSession"] is True

        # Agent does not advertise sessionCapabilities.list -> method not found.
        with pytest.raises(RequestError) as list_error:
            await asyncio.wait_for(client_conn.list_sessions(ListSessionsRequest()), TIMEOUT)
        assert list_error.value.code == -32601

        session = await asyncio.wait_for(
            client_conn.new_session(NewSessionRequest(cwd="/work")), TIMEOUT
        )
        assert session.session_id == "real-v1-session"
        assert session.config_options[0].config_id == "model"

        cfg_resp = await asyncio.wait_for(
            client_conn.set_session_config_option(
                SetConfigOptionIdRequest(
                    session_id=session.session_id, config_id="model", value="smart"
                )
            ),
            TIMEOUT,
        )
        assert cfg_resp.config_options[0].current_value == "smart"

        prompt_resp = await asyncio.wait_for(
            client_conn.prompt(
                PromptRequest(
                    session_id=session.session_id,
                    prompt=[TextContent(text="Write out.txt")],
                )
            ),
            TIMEOUT,
        )
        assert _made_up(prompt_resp.message_id) == "prompt-1"

        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        updates = [n.update for n in client.updates]

        assert isinstance(updates[0], RunningStateSessionUpdate)

        tool_updates = [u for u in updates if isinstance(u, ToolCallSessionUpdate)]
        assert len(tool_updates) == 2
        assert tool_updates[0].tool_call_id == "tc-real-1"
        assert tool_updates[0].title == "Write file"
        assert tool_updates[1].status == "completed"
        assert tool_updates[1].content is not None
        diff = tool_updates[1].content[0]
        assert isinstance(diff, Diff)
        assert diff.changes[0].operation == "add"
        assert diff.changes[0].path == "/work/out.txt"  # type: ignore[union-attr]

        assert len(client.permission_requests) == 1
        assert client.permission_requests[0].title == "Write file"
        assert isinstance(client.permission_requests[0].subject, ToolCallPermissionSubject)

        text_chunks = [u for u in updates if isinstance(u, AgentMessageChunk)]
        assert len(text_chunks) == 1
        assert isinstance(text_chunks[0].content, TextContent)
        assert text_chunks[0].content.text == "Done!"

        idle = updates[-1]
        assert isinstance(idle, IdleStateSessionUpdate)
        assert idle.stop_reason == "end_turn"
        assert idle.usage is not None
        assert idle.usage.total_tokens == 60

        # Real v1 agent implements load_session only (no session/resume):
        # 1) Resume without replayFrom calls load_session and drops replayed updates.
        client.updates.clear()
        silent_resumed = await asyncio.wait_for(
            client_conn.resume_session(
                ResumeSessionRequest(session_id=session.session_id, cwd="/work")
            ),
            TIMEOUT,
        )
        assert silent_resumed.config_options[0].current_value == "smart"
        assert len(agents[0].loaded_sessions) == 1
        # Replayed updates dropped; only the current state (v2 resume without replay).
        assert [n.update.session_update for n in client.updates] == ["state_update"]
        client.updates.clear()

        # 2) Resume with replayFrom calls load_session and forwards replayed updates translated.
        replayed_resumed = await asyncio.wait_for(
            client_conn.resume_session(
                ResumeSessionRequest(
                    session_id=session.session_id,
                    cwd="/work",
                    replay_from=ReplayFromStart(),
                )
            ),
            TIMEOUT,
        )
        assert replayed_resumed.config_options[0].current_value == "smart"
        assert len(agents[0].loaded_sessions) == 2
        assert [n.update.session_update for n in client.updates] == [
            "agent_message_chunk",
            "replay_complete",
            "state_update",
        ]
        replayed = client.updates[0].update
        assert isinstance(replayed, AgentMessageChunk)
        assert isinstance(replayed.content, TextContent)
        assert replayed.content.text == "Replayed history"
    finally:
        await client_conn.close()
        await agent_conn.close()


class RealV2TestAgent(V2Agent):
    """Real aclientp v2 Agent verifying pass-through through ``wrap_v1_compat``."""

    def __init__(self, conn: V2AgentSideConnection) -> None:
        self.conn = conn
        self.set_config_requests: list[SetSessionConfigOptionRequest] = []

    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        return InitializeResponse(
            protocol_version=2,
            info=Implementation(name="real-v2-agent", version="2.0.0"),
        )

    async def new_session(self, params: NewSessionRequest) -> NewSessionResponse:
        return NewSessionResponse(session_id="real-v2-session")

    async def set_session_config_option(
        self, params: SetSessionConfigOptionRequest
    ) -> SetSessionConfigOptionResponse:
        self.set_config_requests.append(params)
        return SetSessionConfigOptionResponse(config_options=[])

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=params.session_id,
                update=AgentMessageChunk(message_id="a1", content=TextContent(text="Native v2")),
            )
        )
        await self.conn.session_update(
            UpdateSessionNotification(
                session_id=params.session_id,
                update=IdleStateSessionUpdate(stop_reason="end_turn"),
            )
        )
        return PromptResponse(message_id="u-native-1")


async def test_e2e_v2_client_passes_through_real_v2_agent() -> None:
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()

    agents: list[RealV2TestAgent] = []

    def make_agent(conn: V2AgentSideConnection) -> RealV2TestAgent:
        agent = RealV2TestAgent(conn)
        agents.append(agent)
        return agent

    agent_conn = V2AgentSideConnection(make_agent, to_client_writer, to_agent_reader)
    client = RecordingV2Client()
    client_conn = V2ClientSideConnection(client, *wrap_v1_compat(to_agent_writer, to_client_reader))
    try:
        init = await asyncio.wait_for(
            client_conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        assert init.protocol_version == 2
        assert init.info.name == "real-v2-agent"

        session = await asyncio.wait_for(
            client_conn.new_session(NewSessionRequest(cwd="/work")), TIMEOUT
        )
        await asyncio.wait_for(
            client_conn.set_session_config_option(
                SetConfigOptionIdRequest(
                    session_id=session.session_id, config_id="model", value="m2"
                )
            ),
            TIMEOUT,
        )
        assert len(agents[0].set_config_requests) == 1
        assert isinstance(agents[0].set_config_requests[0], SetConfigOptionIdRequest)

        prompt_resp = await asyncio.wait_for(
            client_conn.prompt(
                PromptRequest(
                    session_id=session.session_id,
                    prompt=[TextContent(text="hello")],
                )
            ),
            TIMEOUT,
        )
        assert prompt_resp.message_id == "u-native-1"

        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        updates = [n.update for n in client.updates]
        assert [type(u) for u in updates] == [AgentMessageChunk, IdleStateSessionUpdate]
        assert isinstance(updates[0], AgentMessageChunk)
        assert updates[0].message_id == "a1"
    finally:
        await client_conn.close()
        await agent_conn.close()


async def test_native_system_prompt_preserved_and_split_chunk_framing() -> None:
    writer, reader, peer = make_streams()
    wrapped_writer, wrapped_reader = wrap_v1_compat(writer, reader)

    # Split an outgoing initialize request across two writes.
    init_bytes = (
        anyenv.dump_json({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "c", "version": "1"}},
        })
        + "\n"
    ).encode()
    await wrapped_writer.send(init_bytes[:15])
    await wrapped_writer.send(init_bytes[15:])
    got_init = await peer.receive()
    assert got_init["method"] == "initialize"

    # Split the v1 initialize response across two chunks.
    resp_bytes = (
        anyenv.dump_json({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "split-v1", "version": "1.0"},
                "agentCapabilities": {"sessionCapabilities": {"systemPrompt": {}}},
            },
        })
        + "\n"
    ).encode()
    await peer.send_raw(resp_bytes[:20])
    await peer.send_raw(resp_bytes[20:])

    # Read with small max_bytes to exercise partial-read buffering.
    received = bytearray()
    while b"\n" not in received:
        received += await asyncio.wait_for(wrapped_reader.receive(16), TIMEOUT)
    parsed_init = anyenv.load_json(received.decode(), return_type=dict)
    assert parsed_init["result"]["protocolVersion"] == 2
    assert parsed_init["result"]["capabilities"]["session"]["systemPrompt"] == {}

    # With nativeSystemPrompt=True, systemPrompt stays at top-level.
    await wrapped_writer.send(
        (
            anyenv.dump_json({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {
                    "cwd": "/work",
                    "systemPrompt": {
                        "mode": "append",
                        "content": [{"type": "text", "text": "Stay focused"}],
                    },
                },
            })
            + "\n"
        ).encode()
    )
    got_new = await peer.receive()
    assert got_new["params"]["systemPrompt"] == {
        "mode": "append",
        "content": [{"type": "text", "text": "Stay focused"}],
    }

    # Permission request without title falls back to "Permission required" and normalizes diff.
    await peer.send({
        "jsonrpc": "2.0",
        "id": "p1",
        "method": "session/request_permission",
        "params": {
            "sessionId": "s1",
            "toolCall": {
                "toolCallId": "tc-9",
                "content": [{"type": "diff", "path": "/a.py", "oldText": "x", "newText": "y"}],
            },
            "options": [{"optionId": "ok", "name": "OK", "kind": "allow_once"}],
        },
    })
    perm_line = await asyncio.wait_for(wrapped_reader.receive(), TIMEOUT)
    perm_msg = anyenv.load_json(perm_line.decode(), return_type=dict)
    assert perm_msg["params"]["title"] == "Permission required"
    assert perm_msg["params"]["subject"]["toolCall"]["content"] == [
        {
            "type": "diff",
            "changes": [{"operation": "modify", "path": "/a.py"}],
            "patch": {
                "format": "git_patch",
                "text": (
                    "diff --git /a.py /a.py\n--- /a.py\n+++ /a.py\n@@ -1 +1 @@\n"
                    "-x\n\\ No newline at end of file\n+y\n\\ No newline at end of file\n"
                ),
            },
        }
    ]

    await wrapped_writer.aclose()
    await wrapped_reader.aclose()


# --- session/resume -> session/load and session/list fallbacks -----------------------


async def test_resume_with_replay_from_uses_load_and_forwards_translated_updates() -> None:
    writer, reader, peer = make_streams()

    async def on_load(params: dict[str, Any], notify: NotifyFn) -> dict[str, Any]:
        sid = str(params["sessionId"])
        await notify(
            "session/update",
            {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Past message"},
                },
            },
        )
        await notify(
            "session/update",
            {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-old",
                    "title": "Read file",
                    "status": "completed",
                },
            },
        )
        return {
            "configOptions": [
                {
                    "id": "model",
                    "name": "Model",
                    "category": "model",
                    "type": "select",
                    "currentValue": "gemini-4-neon",
                    "options": [{"value": "gemini-4-neon", "name": "Gemini 4 Neon"}],
                }
            ]
        }

    # Even when both loadSession and sessionCapabilities.resume are advertised,
    # replayFrom uses session/load so history is replayed.
    mock = MockV1Agent(
        peer,
        protocol_version=1,
        load_session=True,
        supports_resume=True,
        on_load=on_load,
    )
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        resumed = await asyncio.wait_for(
            conn.resume_session(
                ResumeSessionRequest(
                    session_id="s-replay",
                    cwd="/work",
                    replay_from=ReplayFromStart(),
                )
            ),
            TIMEOUT,
        )
        assert len(mock.log.loads) == 1
        assert mock.log.resumes == []
        assert "replayFrom" not in mock.log.loads[0]
        assert mock.log.loads[0]["mcpServers"] == []
        assert [o.config_id for o in resumed.config_options] == ["model"]

        # The replay, then `replay_complete` and the current state (v2 resume contract).
        assert [n.update.session_update for n in client.updates] == [
            "agent_message_chunk",
            "tool_call_update",
            "replay_complete",
            "state_update",
        ]
        assert isinstance(client.updates[3].update, IdleStateSessionUpdate)
        msg_update = client.updates[0].update
        assert isinstance(msg_update, AgentMessageChunk)
        assert _made_up(msg_update.message_id) == "agent_message_chunk-1"
        assert isinstance(msg_update.content, TextContent)
        assert msg_update.content.text == "Past message"
        tool_update = client.updates[1].update
        assert isinstance(tool_update, ToolCallSessionUpdate)
        assert tool_update.tool_call_id == "tc-old"

        # Any custom replayFrom cursor is treated as start and routed to session/load.
        client.updates.clear()
        await asyncio.wait_for(
            conn.resume_session(
                ResumeSessionRequest(
                    session_id="s-replay",
                    cwd="/work",
                    replay_from=UnknownReplayFrom(type="cursor"),
                )
            ),
            TIMEOUT,
        )
        assert len(mock.log.loads) == 2
        assert "replayFrom" not in mock.log.loads[1]
        assert [n.update.session_update for n in client.updates][-2:] == [
            "replay_complete",
            "state_update",
        ]
        assert len(client.updates) == 4
    finally:
        await conn.close()
        await mock.close()


async def test_resume_without_replay_via_load_drops_only_target_session_updates() -> None:
    writer, reader, peer = make_streams()
    fail_next = False

    async def on_load(params: dict[str, Any], notify: NotifyFn) -> dict[str, Any]:
        sid = str(params["sessionId"])
        # Replayed update for the session being loaded -> MUST be dropped.
        await notify(
            "session/update",
            {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Dropped replay"},
                },
            },
        )
        # Update for a DIFFERENT session during the same window -> MUST pass through.
        await notify(
            "session/update",
            {
                "sessionId": "other-session",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Other session live update"},
                },
            },
        )
        if fail_next:
            return {"__error": {"code": -32002, "message": "Session not found"}}
        return {
            "modes": {
                "currentModeId": "plan",
                "availableModes": [{"id": "plan", "name": "Plan"}],
            }
        }

    mock = MockV1Agent(
        peer,
        protocol_version=1,
        load_session=True,
        supports_resume=False,
        on_load=on_load,
    )
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        resumed = await asyncio.wait_for(
            conn.resume_session(ResumeSessionRequest(session_id="s-silent", cwd="/work")),
            TIMEOUT,
        )
        assert len(mock.log.loads) == 1
        assert mock.log.resumes == []
        assert [o.config_id for o in resumed.config_options] == [V1_MODE_CONFIG_ID]

        # Only the other session's update arrived; target session's replay was dropped,
        # its current state follows before the response.
        assert len(client.updates) == 2
        assert client.updates[1].session_id == "s-silent"
        assert isinstance(client.updates[1].update, IdleStateSessionUpdate)
        assert client.updates[0].session_id == "other-session"
        assert isinstance(client.updates[0].update, AgentMessageChunk)
        assert isinstance(client.updates[0].update.content, TextContent)
        assert client.updates[0].update.content.text == "Other session live update"

        # After the load response, later updates for s-silent pass through normally.
        client.updates.clear()
        await mock.notify(
            "session/update",
            {
                "sessionId": "s-silent",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "After load"},
                },
            },
        )
        await asyncio.sleep(0.05)
        await asyncio.wait_for(conn.connection.wait_for_notifications(), TIMEOUT)
        assert len(client.updates) == 1
        assert client.updates[0].session_id == "s-silent"

        # A failing silent load must also release update suppression.
        client.updates.clear()
        fail_next = True
        with pytest.raises(RequestError) as exc_info:
            await asyncio.wait_for(
                conn.resume_session(ResumeSessionRequest(session_id="s-silent", cwd="/work")),
                TIMEOUT,
            )
        assert exc_info.value.code == -32002
        # Only other-session's update passed during the failed load.
        assert [u.session_id for u in client.updates] == ["other-session"]

        client.updates.clear()
        await mock.notify(
            "session/update",
            {
                "sessionId": "s-silent",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "After failed load"},
                },
            },
        )
        await asyncio.sleep(0.05)
        await asyncio.wait_for(conn.connection.wait_for_notifications(), TIMEOUT)
        assert len(client.updates) == 1
        assert client.updates[0].session_id == "s-silent"
    finally:
        await conn.close()
        await mock.close()


async def test_resume_prefers_v1_resume_when_available_and_falls_back_with_replay() -> None:
    writer, reader, peer = make_streams()
    mock = MockV1Agent(
        peer,
        protocol_version=1,
        load_session=True,
        supports_resume=True,
        native_config_options=True,
    )
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        # Without replayFrom: v1 session/resume is preferred over session/load.
        resumed = await asyncio.wait_for(
            conn.resume_session(ResumeSessionRequest(session_id="s-1", cwd="/work")),
            TIMEOUT,
        )
        assert len(mock.log.resumes) == 1
        assert mock.log.loads == []
        assert [o.config_id for o in resumed.config_options] == [
            "model",
            "thought_level",
            "mode",
            "verbose",
        ]
    finally:
        await conn.close()
        await mock.close()

    # With replayFrom when loadSession is False but sessionCapabilities.resume is True:
    # falls back to v1 session/resume with replayFrom stripped.
    writer2, reader2, peer2 = make_streams()
    mock2 = MockV1Agent(
        peer2,
        protocol_version=1,
        load_session=False,
        supports_resume=True,
        native_config_options=True,
    )
    conn2 = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer2, reader2))
    try:
        await asyncio.wait_for(
            conn2.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        resumed2 = await asyncio.wait_for(
            conn2.resume_session(
                ResumeSessionRequest(
                    session_id="s-2",
                    cwd="/work",
                    replay_from=ReplayFromStart(),
                )
            ),
            TIMEOUT,
        )
        assert len(mock2.log.resumes) == 1
        assert "replayFrom" not in mock2.log.resumes[0]
        assert mock2.log.loads == []
        assert len(resumed2.config_options) == 4
    finally:
        await conn2.close()
        await mock2.close()


async def test_resume_returns_method_not_found_when_neither_load_nor_resume_supported() -> None:
    writer, reader, peer = make_streams()
    mock = MockV1Agent(
        peer,
        protocol_version=1,
        load_session=False,
        supports_resume=False,
    )
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        for replay_from in (None, ReplayFromStart()):
            with pytest.raises(RequestError) as exc_info:
                await asyncio.wait_for(
                    conn.resume_session(
                        ResumeSessionRequest(
                            session_id="s-none",
                            cwd="/work",
                            replay_from=replay_from,
                        )
                    ),
                    TIMEOUT,
                )
            assert exc_info.value.code == -32601
            assert str(exc_info.value) == "session/resume is not supported by this ACP v1 agent"
        assert mock.log.loads == []
        assert mock.log.resumes == []
    finally:
        await conn.close()
        await mock.close()


async def test_session_list_unsupported_and_forwarding() -> None:
    # Without sessionCapabilities.list -> answered locally with method not found, so a
    # client can tell "no list" from "no sessions".
    writer, reader, peer = make_streams()
    mock = MockV1Agent(peer, protocol_version=1, supports_list=False)
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        with pytest.raises(RequestError) as exc_info:
            await asyncio.wait_for(conn.list_sessions(ListSessionsRequest()), TIMEOUT)
        assert exc_info.value.code == -32601
        assert str(exc_info.value) == "session/list is not supported by this ACP v1 agent"
        assert mock.log.lists == []
    finally:
        await conn.close()
        await mock.close()

    # With sessionCapabilities.list -> forwarded to the v1 agent.
    writer2, reader2, peer2 = make_streams()
    mock2 = MockV1Agent(peer2, protocol_version=1, supports_list=True)
    conn2 = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer2, reader2))
    try:
        await asyncio.wait_for(
            conn2.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        listed2 = await asyncio.wait_for(conn2.list_sessions(ListSessionsRequest()), TIMEOUT)
        assert len(mock2.log.lists) == 1
        assert len(listed2.sessions) == 1
        assert listed2.sessions[0].session_id == "v1-sess-1"
    finally:
        await conn2.close()
        await mock2.close()


async def test_session_cancel_cancels_pending_v1_permission_requests() -> None:
    """v2: the agent cancels its permission requests on session/cancel; a v1 agent does not.

    A v1 agent waits for the client's `cancelled` outcome, while a v2 client waits for
    the agent's `$/cancel_request`: without the adapter both would wait forever.
    """
    writer, reader, peer = make_streams()
    permission_answer: list[dict[str, Any]] = []

    async def on_prompt(
        params: dict[str, Any],
        notify: NotifyFn,
        request_client: RequestClientFn,
    ) -> dict[str, Any]:
        response = await request_client(
            "session/request_permission",
            {
                "sessionId": params["sessionId"],
                "toolCall": {"toolCallId": "tc-1", "title": "rm -rf build"},
                "options": [{"optionId": "allow", "name": "Allow", "kind": "allow_once"}],
            },
        )
        permission_answer.append(response)
        return {"stopReason": "cancelled"}

    class WaitingV2Client(RecordingV2Client):
        def __init__(self) -> None:
            super().__init__()
            self.permission_asked = asyncio.Event()
            self.permission_cancelled = asyncio.Event()

        async def request_permission(
            self, params: RequestPermissionRequest
        ) -> RequestPermissionResponse:
            self.permission_asked.set()
            try:
                await asyncio.Event().wait()  # the user never answers
            except asyncio.CancelledError:
                self.permission_cancelled.set()
                raise
            raise AssertionError

    mock = MockV1Agent(peer, protocol_version=1, on_prompt=on_prompt)
    client = WaitingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        session = await asyncio.wait_for(conn.new_session(NewSessionRequest(cwd="/work")), TIMEOUT)
        await asyncio.wait_for(
            conn.prompt(
                PromptRequest(session_id=session.session_id, prompt=[TextContent(text="Hi")])
            ),
            TIMEOUT,
        )
        await asyncio.wait_for(client.permission_asked.wait(), TIMEOUT)
        await conn.cancel(CancelSessionNotification(session_id=session.session_id))
        await asyncio.wait_for(client.permission_cancelled.wait(), TIMEOUT)
        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        assert permission_answer[0]["result"] == {"outcome": {"outcome": "cancelled"}}
        idle = next(
            n.update for n in client.updates if isinstance(n.update, IdleStateSessionUpdate)
        )
        assert idle.stop_reason == "cancelled"
    finally:
        await conn.close()
        await mock.close()


# --- The v1 agent's real capabilities (`_meta`, `v1_compat_info`) ----------------------


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"load_session": True},
            {"load": True, "resume": False, "list": False, "close": False},
        ),
        (
            {"load_session": False, "supports_resume": True, "supports_list": True},
            {"load": False, "resume": True, "list": True, "close": False},
        ),
        (
            {"load_session": False, "supports_close": True},
            {"load": False, "resume": False, "list": False, "close": True},
        ),
    ],
)
async def test_initialize_meta_carries_v1_session_support(
    kwargs: dict[str, Any], expected: dict[str, bool]
) -> None:
    writer, reader, peer = make_streams()
    mock = MockV1Agent(peer, protocol_version=1, **kwargs)
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        init = await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        assert isinstance(init.field_meta, dict)
        meta = init.field_meta[V1_COMPAT_META_KEY]
        assert {k: meta[k] for k in expected} == expected
        assert meta["protocolVersion"] == 1
        assert meta["agentCapabilities"]["loadSession"] is kwargs["load_session"]
        assert "sessionCapabilities" in meta["agentCapabilities"]

        info = v1_compat_info(init)
        assert info is not None
        assert info.supports_load is expected["load"]
        assert info.supports_resume is expected["resume"]
        assert info.supports_list is expected["list"]
        assert info.supports_close is expected["close"]
        assert info.can_resume is (expected["load"] or expected["resume"])
        assert info.to_meta() == meta
        # The raw JSON result works too.
        assert v1_compat_info({"_meta": {V1_COMPAT_META_KEY: meta}}) == info
    finally:
        await conn.close()
        await mock.close()


async def test_initialize_meta_keeps_agent_meta_and_v1_shaped_version() -> None:
    writer, reader, peer = make_streams()
    mock = MockV1Agent(peer, protocol_version=2, load_session=True, init_meta={"vendor": 1})
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        init = await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        assert isinstance(init.field_meta, dict)
        assert init.field_meta["vendor"] == 1
        info = v1_compat_info(init)
        assert info is not None
        assert info.protocol_version == 2
        assert info.supports_load
    finally:
        await conn.close()
        await mock.close()


def test_v1_compat_info_lenient_parsing() -> None:
    assert v1_compat_info({}) is None
    assert v1_compat_info({"_meta": None}) is None
    assert v1_compat_info({"_meta": {V1_COMPAT_META_KEY: "nope"}}) is None
    assert (
        v1_compat_info(
            InitializeResponse(protocol_version=2, info=Implementation(name="a", version="1"))
        )
        is None
    )
    assert v1_compat_info({"_meta": {V1_COMPAT_META_KEY: {"list": 1}}}) == V1CompatInfo(
        protocol_version=1,
        agent_capabilities={},
        supports_load=False,
        supports_resume=False,
        supports_list=False,
        supports_close=False,
    )


# --- initialize: the client's capabilities for a v1 agent ----------------------------

V1_BASE_CLIENT_CAPS: dict[str, Any] = {
    "fs": {"readTextFile": False, "writeTextFile": False},
    "terminal": False,
    "plan": {},
    "session": {
        "tokenUsage": {},
        "notices": {},
        "compaction": {},
        "configOptions": {"boolean": {}},
    },
}
V1_RESULT = {"protocolVersion": 1, "agentCapabilities": {}, "agentInfo": {"name": "v1"}}
V2_RESULT = {"protocolVersion": 2, "info": {"name": "v2", "version": "2"}, "capabilities": {}}


def test_diff_texts_become_a_git_patch() -> None:
    lines = [f"line {n}\n" for n in range(1, 21)]
    old, new = "".join(lines), "".join([*lines[:9], "changed\n", *lines[10:]])
    content = [
        {"type": "diff", "path": "/work/a b.py", "oldText": old, "newText": new},
        {"type": "diff", "path": "/work/new.py", "oldText": None, "newText": "one\r\ntwo\x0c2\n"},
        {"type": "diff", "path": 'C:\\a\t"b".py', "newText": ""},
        {"type": "diff", "path": "/work/same.py", "oldText": "x\n", "newText": "x\n"},
    ]
    diffs = _normalize_tool_call_content(content)
    assert [diff["changes"][0]["operation"] for diff in diffs] == ["modify", "add", "add", "modify"]
    assert [diff.get("patch", {}).get("text") for diff in diffs] == [
        (
            "diff --git /work/a b.py /work/a b.py\n--- /work/a b.py\t\n+++ /work/a b.py\t\n"
            "@@ -7,7 +7,7 @@\n line 7\n line 8\n line 9\n-line 10\n+changed\n"
            " line 11\n line 12\n line 13\n"
        ),
        (
            "diff --git /work/new.py /work/new.py\nnew file mode 100644\n--- /dev/null\n"
            "+++ /work/new.py\n@@ -0,0 +1,2 @@\n+one\r\n+two\x0c2\n"
        ),
        'diff --git "C:\\\\a\\t\\"b\\".py" "C:\\\\a\\t\\"b\\".py"\nnew file mode 100644\n',
        None,
    ]


@pytest.mark.parametrize("limit", [None, 0])
def test_a_large_diff_does_not_block_for_long(
    limit: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if limit is not None:
        monkeypatch.setattr("aclientp.v1_compat._MAX_DIFF_STEPS", limit)
    searched = 0
    search = difflib.SequenceMatcher[str].find_longest_match

    def count(
        self: difflib.SequenceMatcher[str], alo: int, ahi: int, blo: int, bhi: int
    ) -> difflib.Match:
        nonlocal searched
        searched += ahi - alo
        return search(self, alo, ahi, blo, bhi)

    monkeypatch.setattr(difflib.SequenceMatcher, "find_longest_match", count)
    old = [f"line {n}\n" for n in range(3000)]
    new = [f"changed {n}\n" if n % 3 == 1 else line for n, line in enumerate(old)]
    # Without lines to split it at, the limit is what ends the search
    repeated = [f"{n % 7}\n" for n in range(190)]
    repeated_new = ["new\n" if n % 3 == 1 else line for n, line in enumerate(repeated)]
    for before, after in ((old, new), (repeated, repeated_new)):
        item = {
            "type": "diff",
            "path": "/a",
            "oldText": "".join(before),
            "newText": "".join(after),
        }
        [diff] = _normalize_tool_call_content([item])
        _, _, _, hunk, *lines = diff["patch"]["text"].splitlines(keepends=True)
        assert hunk == f"@@ -1,{len(before)} +1,{len(after)} @@\n"
        assert [line[1:] for line in lines if line[0] in " -"] == before
        assert [line[1:] for line in lines if line[0] in " +"] == after
        if before is old and limit is None:
            assert sum(line[0] == "-" for line in lines) == 1000
    assert searched < (200_000 if limit is None else 1)


def test_v1_adapter_reads_the_git_patch_back() -> None:
    items = [
        {"type": "diff", "path": "/a b.py", "oldText": "x\n\ny", "newText": "x\n\nz\n"},
        {"type": "diff", "path": '/ü".py', "oldText": None, "newText": "--- a\n+++ b\n"},
        {"type": "diff", "path": "C:\\a.py", "oldText": "-x\n", "newText": ""},
    ]
    for item in items:
        [diff] = _normalize_tool_call_content([item])
        assert _translate_diff_to_v1_items(diff) == [item]


def test_to_v1_client_capabilities() -> None:
    assert _to_v1_client_capabilities(None) == V1_BASE_CLIENT_CAPS
    assert _to_v1_client_capabilities({}) == V1_BASE_CLIENT_CAPS
    mapped = _to_v1_client_capabilities({
        "auth": {"terminal": {}, "_meta": {"a": 1}},
        "elicitation": {"form": {}, "url": {}},
        "session": {
            "promptSuggestions": {"image": {}, "embeddedContext": {}},
            "commands": {},  # no v1 counterpart
            "rewind": {},  # cursors are not translated
            "_meta": {"s": 1},
        },
        "_meta": {"c": 1},
    })
    assert mapped == {
        **V1_BASE_CLIENT_CAPS,
        "auth": {"terminal": True, "_meta": {"a": 1}},
        "elicitation": {"form": {}, "url": {}},
        "session": {
            **V1_BASE_CLIENT_CAPS["session"],
            "promptSuggestions": {"image": {}, "embeddedContext": {}},
            "_meta": {"s": 1},
        },
        "_meta": {"c": 1},
    }
    assert _to_v1_client_capabilities({"auth": {}})["auth"] == {"terminal": False}


async def test_initialize_tells_a_v1_agent_the_clients_capabilities_and_info() -> None:
    writer, reader, peer = make_streams()
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    capabilities = ClientCapabilities.model_validate({"elicitation": {"form": {}}})
    request = InitializeRequest(protocol_version=2, info=INFO, capabilities=capabilities)
    try:
        pending = asyncio.create_task(conn.initialize(request))
        seen = await peer.receive()
        await peer.send({"jsonrpc": "2.0", "id": seen["id"], "result": V1_RESULT})
        init = await asyncio.wait_for(pending, TIMEOUT)
    finally:
        await conn.close()

    params = seen["params"]
    # v2's own fields stay: the same request serves a v2 agent.
    assert params["protocolVersion"] == 2
    assert params["info"] == {"name": "v2-test-client", "version": "1.0.0"}
    assert params["capabilities"] == {"elicitation": {"form": {}}}
    assert params["clientInfo"] == params["info"]
    assert params["clientCapabilities"] == {**V1_BASE_CLIENT_CAPS, "elicitation": {"form": {}}}
    assert v1_compat_info(init) is not None


async def test_initialize_asks_again_without_v1_fields_when_a_strict_agent_refuses_them() -> None:
    writer, reader, peer = make_streams()
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        pending = asyncio.create_task(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO))
        )
        first = await peer.receive()
        refusal = {"code": -32602, "message": "Unknown field clientInfo"}
        await peer.send({"jsonrpc": "2.0", "id": first["id"], "error": refusal})
        second = await peer.receive()
        await peer.send({"jsonrpc": "2.0", "id": second["id"], "result": V2_RESULT})
        init = await asyncio.wait_for(pending, TIMEOUT)
    finally:
        await conn.close()

    assert "clientCapabilities" in first["params"]
    assert second["id"] == first["id"]
    assert second["params"] == {
        "protocolVersion": 2,
        "info": {"name": "v2-test-client", "version": "1.0.0"},
    }
    assert init.info.name == "v2"
    assert v1_compat_info(init) is None


async def test_a_refusal_as_the_agents_last_words_reaches_the_client() -> None:
    """Refused without a line end, then EOF: nobody to ask again, the client gets the error."""
    writer, reader, peer = make_streams()
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        pending = asyncio.create_task(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO))
        )
        first = await peer.receive()
        refusal = {"code": -32602, "message": "Unknown field clientInfo"}
        answer = {"jsonrpc": "2.0", "id": first["id"], "error": refusal}
        await peer.send_raw(anyenv.dump_json(answer).encode())  # no newline
        await peer.from_peer.aclose()
        with pytest.raises(RequestError) as refused:
            await asyncio.wait_for(pending, TIMEOUT)
    finally:
        await conn.close()
    assert refused.value.code == -32602
    assert str(refused.value) == "Unknown field clientInfo"


class _OneAtATime(MemoryWriter):
    """A byte stream that, like a socket, takes one ``send()`` at a time."""

    def __init__(self, stream: Any) -> None:
        super().__init__(stream)
        self.sending = False
        self.release = asyncio.Event()
        self.entered = asyncio.Event()

    async def send(self, item: bytes) -> None:
        if self.sending:
            raise anyio.BusyResourceError("sending to")
        self.sending = True
        self.entered.set()
        try:
            await self.release.wait()
            await super().send(item)
        finally:
            self.sending = False


async def test_the_repeated_initialize_waits_for_a_write_in_progress() -> None:
    """The reader repeats a refused ``initialize`` on the stream the writer uses."""
    writer, reader, peer = make_streams()
    slow = _OneAtATime(writer._stream)
    slow.release.set()
    compat_writer, compat_reader = wrap_v1_compat(slow, reader)
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 2}}
    await compat_writer.send((anyenv.dump_json(init) + "\n").encode())
    first = await peer.receive()
    # The client writes again (its write is under way) while the refusal comes in.
    slow.release.clear()
    slow.entered.clear()
    note = {"jsonrpc": "2.0", "method": "_ext/hello", "params": {}}
    writing = asyncio.create_task(compat_writer.send((anyenv.dump_json(note) + "\n").encode()))
    await asyncio.wait_for(slow.entered.wait(), TIMEOUT)
    refusal = {"code": -32602, "message": "Unknown field clientInfo"}
    await peer.send({"jsonrpc": "2.0", "id": first["id"], "error": refusal})
    reading = asyncio.create_task(compat_reader.receive())
    await asyncio.sleep(0.05)  # the reader has the refusal and wants to write
    slow.release.set()
    await asyncio.wait_for(writing, TIMEOUT)
    # Both arrive whole, in order: the client's message, then the repeated initialize.
    assert (await peer.receive())["method"] == "_ext/hello"
    again = await peer.receive()
    assert (again["method"], again["id"]) == ("initialize", 1)
    assert "clientCapabilities" not in again["params"]
    await peer.send({"jsonrpc": "2.0", "id": 1, "result": V2_RESULT})
    answer = anyenv.load_json((await asyncio.wait_for(reading, TIMEOUT)).decode())
    assert answer["result"]["info"]["name"] == "v2"  # not the refusal
    await compat_reader.aclose()


async def _initialized_v1(
    result: dict[str, Any], client: V2Client | None = None
) -> tuple[V2ClientSideConnection, Peer, InitializeResponse]:
    """A v2 client connected to a v1 agent (``Peer``) that answered with ``result``."""
    writer, reader, peer = make_streams()
    conn = V2ClientSideConnection(client or V2Client(), *wrap_v1_compat(writer, reader))
    request = InitializeRequest(protocol_version=2, info=INFO)
    call = asyncio.create_task(conn.initialize(request))
    message = await asyncio.wait_for(peer.receive(), TIMEOUT)
    await peer.send({
        "jsonrpc": "2.0",
        "id": message["id"],
        "result": {"protocolVersion": 1, **result},
    })
    return conn, peer, await asyncio.wait_for(call, TIMEOUT)


async def test_messages_without_ids_get_one_each() -> None:
    def chunk(kind: str, text: str, **extra: Any) -> dict[str, Any]:
        content = {"type": "text", "text": text}
        return {"sessionUpdate": f"{kind}_chunk", "content": content, **extra}

    tool_call = {"sessionUpdate": "tool_call", "toolCallId": "t", "title": "Read"}
    tool_call_update = {"sessionUpdate": "tool_call_update", "toolCallId": "t"}
    plan = {"sessionUpdate": "plan", "entries": []}
    history = [
        chunk("user_message", "question 1"),
        chunk("agent_message", "answer "),
        chunk("agent_message", "1"),
        chunk("user_message", "question 2"),
        chunk("agent_message", "answer 2"),
    ]
    turn = [
        chunk("agent_message", "Let me "),
        tool_call_update,
        chunk("agent_message", "look."),
        tool_call,
        chunk("agent_message", "Found it."),
        plan,
        chunk("agent_message", "Next."),
        chunk("agent_message", "Own ID", messageId="m1"),
        chunk("agent_message", "Done."),
    ]
    writer, reader, peer = make_streams()

    async def on_load(params: dict[str, Any], notify: NotifyFn) -> dict[str, Any]:
        for update in history:
            await notify("session/update", {"sessionId": params["sessionId"], "update": update})
        return {}

    async def on_prompt(
        params: dict[str, Any], notify: NotifyFn, request_client: RequestClientFn
    ) -> dict[str, Any]:
        for update in turn:
            await notify("session/update", {"sessionId": params["sessionId"], "update": update})
        return {"stopReason": "end_turn"}

    mock = MockV1Agent(peer, on_load=on_load, on_prompt=on_prompt)
    client = RecordingV2Client()
    conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
    try:
        await asyncio.wait_for(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO)), TIMEOUT
        )
        resume = ResumeSessionRequest(session_id="s", cwd="/", replay_from=ReplayFromStart())
        await asyncio.wait_for(conn.resume_session(resume), TIMEOUT)
        await asyncio.wait_for(conn.resume_session(resume), TIMEOUT)
        for _ in range(2):
            client.idle_event.clear()
            prompt = PromptRequest(session_id="s", prompt=[TextContent(text="hi")])
            await asyncio.wait_for(conn.prompt(prompt), TIMEOUT)
            await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
    finally:
        await conn.close()
        await mock.close()

    messages: dict[str, str] = {}
    for notification in client.updates:
        match notification.update:
            case UserMessageChunk(message_id=key, content=TextContent(text=text)):
                messages[key] = messages.get(key, "") + text
            case AgentMessageChunk(message_id=key, content=TextContent(text=text)) if key != "m1":
                messages[key] = messages.get(key, "") + text
    replayed = ["question 1", "answer 1", "question 2", "answer 2"]
    said = ["Let me look.", "Found it.", "Next.", "Done."]
    assert list(messages.values()) == [*replayed, *replayed, *said, *said]


async def test_made_up_message_ids_differ_between_connections() -> None:
    answer = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Hi"}}

    async def on_prompt(
        params: dict[str, Any], notify: NotifyFn, request_client: RequestClientFn
    ) -> dict[str, Any]:
        await notify("session/update", {"sessionId": params["sessionId"], "update": answer})
        return {"stopReason": "end_turn"}

    prompt_ids: set[str | None] = set()
    answer_ids: set[str] = set()
    for _ in range(2):
        writer, reader, peer = make_streams()
        mock = MockV1Agent(peer, on_prompt=on_prompt)
        client = RecordingV2Client()
        conn = V2ClientSideConnection(client, *wrap_v1_compat(writer, reader))
        try:
            request = InitializeRequest(protocol_version=2, info=INFO)
            await asyncio.wait_for(conn.initialize(request), TIMEOUT)
            prompt = PromptRequest(session_id="s", prompt=[TextContent(text="hi")])
            prompt_ids.add((await asyncio.wait_for(conn.prompt(prompt), TIMEOUT)).message_id)
            await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        finally:
            await conn.close()
            await mock.close()
        updates = [n.update for n in client.updates]
        answer_ids |= {u.message_id for u in updates if isinstance(u, AgentMessageChunk)}
    assert len(prompt_ids) == len(answer_ids) == 2


@pytest.mark.parametrize("logout", [True, False])
async def test_login_and_logout_use_the_v1_methods(logout: bool) -> None:
    capabilities = {"auth": {"logout": {}}} if logout else {}
    conn, peer, _ = await _initialized_v1({"agentCapabilities": capabilities})
    try:
        login = asyncio.create_task(conn.login(LoginAuthRequest(method_id="browser")))
        message = await asyncio.wait_for(peer.receive(), TIMEOUT)
        assert (message["method"], message["params"]) == ("authenticate", {"methodId": "browser"})
        await peer.send({"jsonrpc": "2.0", "id": message["id"], "result": {}})
        await asyncio.wait_for(login, TIMEOUT)

        if not logout:
            with pytest.raises(RequestError, match="auth/logout is not supported by this ACP v1"):
                await asyncio.wait_for(conn.logout(LogoutAuthRequest()), TIMEOUT)
            return
        call = asyncio.create_task(conn.logout(LogoutAuthRequest()))
        message = await asyncio.wait_for(peer.receive(), TIMEOUT)
        assert message["method"] == "logout"
        await peer.send({"jsonrpc": "2.0", "id": message["id"], "result": {}})
        await asyncio.wait_for(call, TIMEOUT)
    finally:
        await conn.close()


def _text_chunk(text: str) -> dict[str, Any]:
    update = {
        "sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": text},
    }
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"sessionId": "s", "update": update},
    }


@pytest.mark.parametrize("agent_reacts", [True, False])
async def test_close_ends_the_running_prompt(
    agent_reacts: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not agent_reacts:
        monkeypatch.setattr("aclientp.v1_compat.CLOSE_TIMEOUT_SECONDS", 0.0)
    client = RecordingV2Client()
    capabilities = {"loadSession": True}
    conn, peer, _ = await _initialized_v1({"agentCapabilities": capabilities}, client)
    try:
        request = PromptRequest(session_id="s", prompt=[TextContent(text="hi")])
        await asyncio.wait_for(conn.prompt(request), TIMEOUT)
        prompt = await asyncio.wait_for(peer.receive(), TIMEOUT)
        closing = [
            asyncio.create_task(conn.close_session(CloseSessionRequest(session_id="s")))
            for _ in range(2)
        ]
        cancel = await asyncio.wait_for(peer.receive(), TIMEOUT)
        assert cancel == {
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": "s"},
        }
        end = {"jsonrpc": "2.0", "id": prompt["id"], "result": {"stopReason": "cancelled"}}
        if agent_reacts:
            await peer.send(_text_chunk("last words"))
            await peer.send(end)
        await asyncio.wait_for(asyncio.gather(*closing), TIMEOUT)
        updates = [notification.update for notification in client.updates]
        assert isinstance(updates[-1], IdleStateSessionUpdate)
        assert updates[-1].stop_reason == "cancelled"
        assert len(updates) == (3 if agent_reacts else 2)

        # Nothing more is sent for the session, until it is resumed.
        if not agent_reacts:
            await peer.send(end)
        await peer.send(_text_chunk("too late"))
        # Answered once the bridge has seen all of the above
        await peer.send({"jsonrpc": "2.0", "id": "ping", "method": "_ping", "params": {}})
        assert (await asyncio.wait_for(peer.receive(), TIMEOUT))["id"] == "ping"
        resume = ResumeSessionRequest(session_id="s", cwd="/", replay_from=ReplayFromStart())
        resuming = asyncio.create_task(conn.resume_session(resume))
        load = await asyncio.wait_for(peer.receive(), TIMEOUT)
        assert load["method"] == "session/load"
        await peer.send(_text_chunk("replay"))
        await peer.send({"jsonrpc": "2.0", "id": load["id"], "result": {}})
        await asyncio.wait_for(resuming, TIMEOUT)
        after_close = [notification.update for notification in client.updates[len(updates) :]]
        texts = [
            update.content.text
            for update in after_close
            if isinstance(update, AgentMessageChunk) and isinstance(update.content, TextContent)
        ]
        assert texts == ["replay"]
        assert len(after_close) == 3  # with `replay_complete` and `idle`
    finally:
        await conn.close()


async def test_a_new_session_with_the_id_of_a_closed_one_is_open() -> None:
    client = RecordingV2Client()
    conn, peer, _ = await _initialized_v1({}, client)
    prompt = PromptRequest(session_id="s", prompt=[TextContent(text="hi")], idempotency_key="k")
    try:
        old = await asyncio.wait_for(conn.prompt(prompt), TIMEOUT)
        request = await asyncio.wait_for(peer.receive(), TIMEOUT)
        result = {"stopReason": "end_turn"}
        await peer.send({"jsonrpc": "2.0", "id": request["id"], "result": result})
        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        client.updates.clear()
        await asyncio.wait_for(conn.close_session(CloseSessionRequest(session_id="s")), TIMEOUT)
        creating = asyncio.create_task(conn.new_session(NewSessionRequest(cwd="/")))
        request = await asyncio.wait_for(peer.receive(), TIMEOUT)
        await peer.send({"jsonrpc": "2.0", "id": request["id"], "result": {"sessionId": "s"}})
        await asyncio.wait_for(creating, TIMEOUT)
        await peer.send(_text_chunk("welcome"))
        await peer.send({"jsonrpc": "2.0", "id": "ping", "method": "_ping", "params": {}})
        assert (await asyncio.wait_for(peer.receive(), TIMEOUT))["id"] == "ping"
        assert [type(notification.update) for notification in client.updates] == [AgentMessageChunk]
        new = await asyncio.wait_for(conn.prompt(prompt), TIMEOUT)
        assert new.message_id != old.message_id  # Its keys are its own
    finally:
        await conn.close()


@pytest.mark.parametrize(
    ("method", "capabilities", "kept"),
    [
        ("session/delete", {"resume": {}, "delete": {}}, False),
        ("session/close", {"resume": {}, "close": {}}, True),  # A resume brings it back
        ("session/close", {"close": {}}, False),
        ("session/close", {}, False),  # Closed by the bridge
    ],
)
async def test_prompt_keys_end_with_their_session(
    method: str, capabilities: dict[str, Any], kept: bool
) -> None:
    client = RecordingV2Client()
    agent = {"agentCapabilities": {"sessionCapabilities": capabilities}}
    conn, peer, _ = await _initialized_v1(agent, client)

    async def answer(request: asyncio.Task[Any], result: dict[str, Any]) -> Any:
        received = await asyncio.wait_for(peer.receive(), TIMEOUT)
        await peer.send({"jsonrpc": "2.0", "id": received["id"], "result": result})
        return await asyncio.wait_for(request, TIMEOUT)

    def prompt() -> asyncio.Task[Any]:
        content = [TextContent(text="hi")]
        request = PromptRequest(session_id="s", prompt=content, idempotency_key="k")
        return asyncio.create_task(conn.prompt(request))

    try:
        first = await answer(prompt(), {"stopReason": "end_turn"})
        await asyncio.wait_for(client.idle_event.wait(), TIMEOUT)
        if method == "session/delete":
            await answer(
                asyncio.create_task(conn.delete_session(DeleteSessionRequest(session_id="s"))), {}
            )
        elif "close" in capabilities:
            await answer(
                asyncio.create_task(conn.close_session(CloseSessionRequest(session_id="s"))), {}
            )
        else:
            await asyncio.wait_for(conn.close_session(CloseSessionRequest(session_id="s")), TIMEOUT)
        if kept:
            resume = ResumeSessionRequest(session_id="s", cwd="/")
            await answer(asyncio.create_task(conn.resume_session(resume)), {})
        retry = await asyncio.wait_for(prompt(), TIMEOUT)
    finally:
        await conn.close()

    assert (retry.message_id == first.message_id) is kept


async def test_terminal_auth_methods_keep_args_and_env() -> None:
    method = {"type": "terminal", "id": "tui", "name": "Terminal"}
    conn, _, init = await _initialized_v1({
        "authMethods": [{**method, "args": ["login"], "env": {"A": "1"}}, method]
    })
    await conn.close()
    assert init.auth_methods == [
        AuthMethodTerminal(
            method_id="tui",
            name="Terminal",
            args=["login"],
            env=[EnvVariable(name="A", value="1")],
        ),
        AuthMethodTerminal(method_id="tui", name="Terminal"),
    ]


@pytest.mark.parametrize("codes", [(-32000,), (-32602, -32602)])
async def test_initialize_errors_reach_the_client(codes: tuple[int, ...]) -> None:
    """Another error is not retried; a second refusal is the answer."""
    writer, reader, peer = make_streams()
    conn = V2ClientSideConnection(RecordingV2Client(), *wrap_v1_compat(writer, reader))
    try:
        pending = asyncio.create_task(
            conn.initialize(InitializeRequest(protocol_version=2, info=INFO))
        )
        for attempt, code in enumerate(codes):
            seen = await peer.receive()
            error = {"code": code, "message": f"refused {attempt}"}
            await peer.send({"jsonrpc": "2.0", "id": seen["id"], "error": error})
        with pytest.raises(RequestError) as refused:
            await asyncio.wait_for(pending, TIMEOUT)
    finally:
        await conn.close()
    assert refused.value.code == codes[-1]
    assert str(refused.value) == f"refused {len(codes) - 1}"


@pytest.mark.parametrize("mode", ["new", "resume_no_replay", "resume_with_replay"])
async def test_pre_response_session_state_updates_are_preserved(mode: str) -> None:
    """Commands, config options, title and usage announced during setup are kept (#34)."""
    client = RecordingV2Client()
    conn, peer, _ = await _initialized_v1({"agentCapabilities": {"loadSession": True}}, client)
    try:

        def _update(u: dict[str, Any]) -> dict[str, Any]:
            return {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": "s", "update": u},
            }

        if mode == "new":
            pending = asyncio.create_task(conn.new_session(NewSessionRequest(cwd="/")))
        else:
            replay = ReplayFromStart() if mode == "resume_with_replay" else None
            pending = asyncio.create_task(
                conn.resume_session(
                    ResumeSessionRequest(session_id="s", cwd="/", replay_from=replay)
                )
            )

        req = await asyncio.wait_for(peer.receive(), TIMEOUT)
        if mode != "new":
            # History updates that must be dropped only when replayFrom is omitted.
            await peer.send(_text_chunk("old answer"))
            await peer.send(
                _update({
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc1",
                    "title": "read",
                })
            )
            await peer.send(_update({"sessionUpdate": "plan", "entries": []}))
        await peer.send(
            _update({
                "sessionUpdate": "available_commands_update",
                "availableCommands": [{"name": "plan", "description": "Make a plan"}],
            })
        )
        await peer.send(
            _update({
                "sessionUpdate": "config_option_update",
                "configOptions": [
                    {
                        "id": "mode",
                        "name": "Mode",
                        "type": "select",
                        "currentValue": "code",
                        "options": [{"value": "code", "name": "Code"}],
                    }
                ],
            })
        )
        await peer.send(_update({"sessionUpdate": "session_info_update", "title": "My session"}))
        await peer.send(_update({"sessionUpdate": "usage_update", "used": 1000, "size": 200000}))
        result = {"sessionId": "s"} if mode == "new" else {}
        await peer.send({"jsonrpc": "2.0", "id": req["id"], "result": result})

        resp = await asyncio.wait_for(pending, TIMEOUT)
        dumped = resp.model_dump(by_alias=True, exclude_unset=True)
        assert dumped.get("availableCommands") == [
            {"type": "command", "name": "plan", "description": "Make a plan"}
        ]
        assert [opt["configId"] for opt in dumped.get("configOptions", [])] == ["mode"]

        kinds = [n.update.session_update for n in client.updates]
        if mode == "resume_no_replay":
            assert "agent_message_chunk" not in kinds
            assert "tool_call_update" not in kinds
            assert "plan_update" not in kinds
            assert kinds == ["session_info_update", "usage_update", "state_update"]
        elif mode == "resume_with_replay":
            assert "agent_message_chunk" in kinds
            assert "session_info_update" in kinds
            assert "usage_update" in kinds
            assert kinds[-2:] == ["replay_complete", "state_update"]
        else:
            assert "session_info_update" in kinds
            assert "usage_update" in kinds
    finally:
        await conn.close()


async def test_suppressed_load_merges_info_and_clears_on_error() -> None:
    """Failed suppressed load discards held updates; successful load merges split info (#34)."""
    client = RecordingV2Client()
    conn, peer, _ = await _initialized_v1({"agentCapabilities": {"loadSession": True}}, client)
    try:

        def _update(u: dict[str, Any]) -> dict[str, Any]:
            return {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": "s", "update": u},
            }

        # First attempt fails after sending partial state.
        pending = asyncio.create_task(
            conn.resume_session(ResumeSessionRequest(session_id="s", cwd="/", replay_from=None))
        )
        req = await asyncio.wait_for(peer.receive(), TIMEOUT)
        await peer.send(_update({"sessionUpdate": "session_info_update", "title": "Stale"}))
        await peer.send(
            _update({
                "sessionUpdate": "available_commands_update",
                "availableCommands": [{"name": "stale", "description": "Stale"}],
            })
        )
        await peer.send({
            "jsonrpc": "2.0",
            "id": req["id"],
            "error": {"code": -32000, "message": "not found"},
        })
        with pytest.raises(RequestError):
            await asyncio.wait_for(pending, TIMEOUT)
        assert client.updates == []

        # Second attempt succeeds with split session_info_update and no commands.
        pending = asyncio.create_task(
            conn.resume_session(ResumeSessionRequest(session_id="s", cwd="/", replay_from=None))
        )
        req = await asyncio.wait_for(peer.receive(), TIMEOUT)
        await peer.send(_update({"sessionUpdate": "session_info_update", "title": "Fresh"}))
        await peer.send(
            _update({
                "sessionUpdate": "session_info_update",
                "updatedAt": "2026-12-25T00:00:00Z",
            })
        )
        await peer.send({"jsonrpc": "2.0", "id": req["id"], "result": {}})
        resp = await asyncio.wait_for(pending, TIMEOUT)
        dumped = resp.model_dump(by_alias=True, exclude_unset=True)
        assert "availableCommands" not in dumped
        info_updates = [
            n.update for n in client.updates if n.update.session_update == "session_info_update"
        ]
        assert len(info_updates) == 1
        assert info_updates[0].model_dump(by_alias=True, exclude_unset=True) == {
            "sessionUpdate": "session_info_update",
            "title": "Fresh",
            "updatedAt": "2026-12-25T00:00:00Z",
        }
    finally:
        await conn.close()


def test_http_mcp_servers_get_the_headers_v1_requires() -> None:
    params = NewSessionRequest(
        cwd="/work",
        mcp_servers=[
            McpServerHttp(name="plain", url="https://a.test/mcp"),
            McpServerHttp(
                name="auth", url="https://b.test/mcp", headers=[HttpHeader(name="X", value="1")]
            ),
        ],
    )
    out = _rewrite_session_setup_params_for_v1(
        params.model_dump(mode="json", by_alias=True),
        native_system_prompt=True,
        antigravity_system_prompt=False,
    )
    assert out["mcpServers"] == [
        {"type": "http", "name": "plain", "url": "https://a.test/mcp", "headers": []},
        {
            "type": "http",
            "name": "auth",
            "url": "https://b.test/mcp",
            "headers": [{"name": "X", "value": "1"}],
        },
    ]
