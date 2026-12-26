"""Tests for agent-side ACP v1 adapter (``aclientp.v1_adapter``)."""

import asyncio
import base64
from typing import TYPE_CHECKING, Any

import anyenv
import anyio
import pytest

from aclientp import (
    Client as V1Client,
    ClientSideConnection as V1ClientSideConnection,
    RequestError,
    wrap_v1_client,
)
from aclientp.agent.implementations.testing import TestAgent as V1TestAgent
from aclientp.router import RoutedAgentConnection
from aclientp.schema import (
    AgentMessageChunk as V1AgentMessageChunk,
    AvailableCommandsUpdate as V1AvailableCommandsUpdate,
    CancelNotification as V1CancelNotification,
    ClientCapabilities as V1ClientCapabilities,
    CloseSessionRequest as V1CloseSessionRequest,
    ConfigOptionUpdate as V1ConfigOptionUpdate,
    ContentToolCallContent as V1ContentToolCallContent,
    CurrentModeUpdate as V1CurrentModeUpdate,
    ElicitationCapabilities as V1ElicitationCapabilities,
    ElicitationFormCapabilities as V1ElicitationFormCapabilities,
    ElicitationRequest as V1ElicitationRequest,
    ElicitationResponse as V1ElicitationResponse,
    FileEditToolCallContent as V1FileEditToolCallContent,
    Implementation as V1Implementation,
    InitializeRequest as V1InitializeRequest,
    ListSessionsRequest as V1ListSessionsRequest,
    LoadSessionRequest as V1LoadSessionRequest,
    NewSessionRequest as V1NewSessionRequest,
    PromptRequest as V1PromptRequest,
    RequestPermissionRequest as V1RequestPermissionRequest,
    RequestPermissionResponse as V1RequestPermissionResponse,
    SessionNotification as V1SessionNotification,
    SetSessionConfigOptionRequest as V1SetConfigOptionRequest,
    SetSessionModeRequest as V1SetSessionModeRequest,
    StdioMcpServer as V1StdioMcpServer,
    TextContentBlock as V1TextContentBlock,
    ToolCallProgress as V1ToolCallProgress,
    ToolCallStart as V1ToolCallStart,
)
from aclientp.schema.v2 import (
    AcceptElicitationResponse,
    AgentCapabilities as V2AgentCapabilities,
    AgentMessageChunk as V2AgentMessageChunk,
    AgentThoughtChunk as V2AgentThoughtChunk,
    AuthMethodAgent as V2AuthMethodAgent,
    AuthMethodTerminal as V2AuthMethodTerminal,
    BooleanSessionConfigOption as V2BooleanConfigOption,
    CancelSessionNotification as V2CancelNotification,
    CloseSessionRequest as V2CloseSessionRequest,
    CloseSessionResponse as V2CloseSessionResponse,
    Command as V2Command,
    CommandPermissionSubject as V2CommandPermissionSubject,
    CompactionUpdate as V2CompactionUpdate,
    ConfigOptionUpdate as V2ConfigOptionUpdate,
    Content as V2ToolCallContent,
    Diff as V2Diff,
    DiffPatch as V2DiffPatch,
    ElicitationSchema as V2ElicitationSchema,
    EnvVariable as V2EnvVariable,
    FormElicitationRequest as V2FormElicitationRequest,
    IdleStateSessionUpdate as V2IdleStateUpdate,
    Implementation as V2Implementation,
    InitializeRequest as V2InitializeRequest,
    InitializeResponse as V2InitializeResponse,
    ListSessionsRequest as V2ListSessionsRequest,
    ListSessionsResponse as V2ListSessionsResponse,
    McpAcpCapabilities as V2McpAcpCapabilities,
    McpCapabilities as V2McpCapabilities,
    McpHttpCapabilities as V2McpHttpCapabilities,
    ModifyDiffChange as V2ModifyDiffChange,
    NewSessionRequest as V2NewSessionRequest,
    NewSessionResponse as V2NewSessionResponse,
    Notice as V2Notice,
    PermissionOption as V2PermissionOption,
    PromptCapabilities as V2PromptCapabilities,
    PromptImageCapabilities as V2PromptImageCapabilities,
    PromptRequest as V2PromptRequest,
    PromptResponse as V2PromptResponse,
    ReplayComplete as V2ReplayComplete,
    ReplayFromStart as V2ReplayFromStart,
    RequestPermissionRequest as V2RequestPermissionRequest,
    ResumeSessionRequest as V2ResumeSessionRequest,
    ResumeSessionResponse as V2ResumeSessionResponse,
    RunningStateSessionUpdate as V2RunningStateUpdate,
    SelectedPermissionOutcome as V2SelectedPermissionOutcome,
    SelectSessionConfigOption as V2SelectConfigOption,
    SessionCapabilities as V2SessionCapabilities,
    SessionConfigSelectOption as V2SelectOption,
    SessionForkCapabilities as V2SessionForkCapabilities,
    SessionInfo as V2SessionInfo,
    SessionReference as V2SessionReference,
    SetConfigOptionIdRequest as V2SetConfigOptionIdRequest,
    SetSessionConfigOptionRequest as V2SetConfigOptionRequest,
    SetSessionConfigOptionResponse as V2SetConfigOptionResponse,
    StringPropertySchema as V2StringPropertySchema,
    SubagentUpdate as V2SubagentUpdate,
    Terminal as V2TerminalContent,
    TerminalExitStatus as V2TerminalExitStatus,
    TerminalOutputChunk as V2TerminalOutputChunk,
    TerminalUpdate as V2TerminalUpdate,
    TextCommandInput as V2TextCommandInput,
    TextContent as V2TextContent,
    ToolCallContentChunk as V2ToolCallContentChunk,
    ToolCallPermissionSubject as V2ToolCallPermissionSubject,
    ToolCallSessionUpdate as V2ToolCallSessionUpdate,
    ToolCallUpdate as V2ToolCallUpdate,
    UpdateSessionNotification as V2UpdateNotification,
    Usage as V2Usage,
    UserMessage as V2UserMessage,
)
from aclientp.v1_adapter import _V1AdapterBridge
from aclientp.v2.agent import (
    Agent as V2Agent,
    AgentSideConnection as V2AgentSideConnection,
)
from aclientp.v2.client import (
    Client as V2Client,
    ClientSideConnection as V2ClientSideConnection,
)
from tests.streams import TIMEOUT, MemoryReader, MemoryWriter, make_streams


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


def _pipe() -> tuple[MemoryWriter, MemoryReader]:
    send, receive = anyio.create_memory_object_stream[bytes](100)
    return MemoryWriter(send), MemoryReader(receive)


def _decode(frames: list[bytes]) -> list[dict[str, Any]]:
    return [anyenv.load_json(frame.decode()) for frame in frames]


def _encode(msg: dict[str, Any]) -> bytes:
    return (anyenv.dump_json(msg) + "\n").encode()


def _init_v1_bridge(
    bridge: _V1AdapterBridge,
    *,
    client_caps: dict[str, Any] | None = None,
    agent_result: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run v1 initialize through ``bridge`` and return (v2_req, v1_resp)."""
    v1_req: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": 1,
            "clientInfo": {"name": "zed", "version": "1.2.3"},
            "clientCapabilities": client_caps if client_caps is not None else {},
        },
    }
    to_agent, to_client = bridge.handle_incoming(v1_req, _encode(v1_req))
    assert to_client == []
    assert len(to_agent) == 1
    v2_req = _decode(to_agent)[0]

    v2_resp: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": agent_result
        if agent_result is not None
        else {
            "protocolVersion": 2,
            "info": {"name": "v2-agent", "version": "2.0.0"},
            "capabilities": {"session": {}},
        },
    }
    v1_frames = bridge.handle_outgoing(v2_resp, _encode(v2_resp))
    assert len(v1_frames) == 1
    return v2_req, _decode(v1_frames)[0]


# --- Unit tests: initialize ----------------------------------------------------------


def test_initialize_translates_request_and_response_full_capabilities() -> None:
    bridge = _V1AdapterBridge()
    v2_req, v1_resp = _init_v1_bridge(
        bridge,
        client_caps={
            "auth": {"terminal": True},
            "elicitation": {"form": {}, "url": {}},
            "session": {"promptSuggestions": {"image": {}}},
            "fs": {"readTextFile": True},
            "terminal": True,
        },
        agent_result={
            "protocolVersion": 2,
            "info": {"name": "pool", "version": "3.0.0", "title": "AgentPool"},
            "capabilities": {
                "session": {
                    "prompt": {"image": {}, "embeddedContext": {}, "skill": {}},
                    "mcp": {"stdio": {}, "http": {}, "acp": {}},
                    "fork": {},
                    "delete": {},
                    "archive": {},
                    "status": {},
                    "options": {},
                    "title": {},
                    "additionalDirectories": {},
                    "systemPrompt": {"mode": {"override": {}}},
                },
                "auth": {"status": {}},
                "providers": {},
            },
            "authMethods": [
                {"type": "agent", "methodId": "oauth", "name": "OAuth", "description": "Sign in"},
                {
                    "type": "terminal",
                    "methodId": "cli",
                    "name": "CLI Login",
                    "args": ["login"],
                    "env": [{"name": "MODE", "value": "1"}],
                },
                {"type": "custom_unknown", "methodId": "x", "name": "X"},
            ],
        },
    )

    assert bridge.mode == "v1"
    assert v2_req["params"] == {
        "protocolVersion": 2,
        "info": {"name": "zed", "version": "1.2.3"},
        "capabilities": {
            "auth": {"terminal": {}},
            "elicitation": {"form": {}, "url": {}},
            "session": {"promptSuggestions": {"image": {}}},
        },
    }
    assert v1_resp["result"] == {
        "protocolVersion": 1,
        "agentInfo": {"name": "pool", "version": "3.0.0", "title": "AgentPool"},
        "agentCapabilities": {
            "loadSession": True,
            "promptCapabilities": {"image": True, "audio": False, "embeddedContext": True},
            "mcpCapabilities": {"http": True, "sse": False, "acp": True},
            "sessionCapabilities": {
                "list": {},
                "resume": {},
                "close": {},
                "fork": {},
                "delete": {},
                "archive": {},
                "status": {},
                "options": {},
                "title": {},
                "additionalDirectories": {},
                "systemPrompt": {"mode": {"override": {}}},
            },
            "auth": {"status": {}, "logout": {}},
            "providers": {},
        },
        "authMethods": [
            {"id": "oauth", "name": "OAuth", "description": "Sign in"},
            {
                "id": "cli",
                "name": "CLI Login",
                "type": "terminal",
                "args": ["login"],
                "env": {"MODE": "1"},
            },
        ],
    }


def test_initialize_without_session_capability_sets_load_session_false() -> None:
    bridge = _V1AdapterBridge()
    _, v1_resp = _init_v1_bridge(
        bridge,
        agent_result={
            "protocolVersion": 2,
            "info": {"name": "minimal", "version": "0.1.0"},
        },
    )
    caps = v1_resp["result"]["agentCapabilities"]
    assert caps["loadSession"] is False
    assert caps["sessionCapabilities"] == {}


def test_initialize_coerces_legacy_date_string_and_missing_client_info() -> None:
    bridge = _V1AdapterBridge()
    v1_req: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2024-11-05"},
    }
    to_agent, _ = bridge.handle_incoming(v1_req, _encode(v1_req))
    v2_req = _decode(to_agent)[0]
    assert v2_req["params"] == {
        "protocolVersion": 2,
        "info": {"name": "client", "version": "0.0.0"},
    }


def test_initialize_version_zero_passes_through_for_v2_rejection() -> None:
    bridge = _V1AdapterBridge()
    req: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": 0, "info": {"name": "v2-client", "version": "1.0"}},
    }
    raw = _encode(req)
    to_agent, _ = bridge.handle_incoming(req, raw)
    assert to_agent == [raw]
    assert bridge.mode == "pending"


def test_initialize_v2_client_switches_to_passthrough_on_success() -> None:
    bridge = _V1AdapterBridge()
    v2_req: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": 2, "info": {"name": "v2-client", "version": "1.0"}},
    }
    raw = _encode(v2_req)
    to_agent, _ = bridge.handle_incoming(v2_req, raw)
    assert to_agent == [raw]
    assert bridge.mode == "pending"

    v2_resp: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"protocolVersion": 2, "info": {"name": "v2-agent", "version": "1.0"}},
    }
    raw_resp = _encode(v2_resp)
    out = bridge.handle_outgoing(v2_resp, raw_resp)
    assert out == [raw_resp]
    assert bridge.mode == "v2"


def test_initialize_error_does_not_lock_mode() -> None:
    bridge = _V1AdapterBridge()
    v1_req: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": 1},
    }
    bridge.handle_incoming(v1_req, _encode(v1_req))
    err_resp: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "error": {"code": -32603, "message": "boom"},
    }
    out = bridge.handle_outgoing(err_resp, _encode(err_resp))
    assert _decode(out)[0]["error"]["code"] == -32603
    assert bridge.mode == "pending"


# --- Unit tests: session setup, load, list, close, status, options, auth -------------


def test_session_new_translates_mcp_servers_config_options_modes_and_commands() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    req: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "session/new",
        "params": {
            "cwd": "/work",
            "mcpServers": [
                {"name": "local", "command": "/bin/mcp", "args": [], "env": []},
                {"type": "http", "name": "remote", "url": "https://example.com", "headers": []},
                {"type": "acp", "name": "bridge", "serverId": "srv-1"},
            ],
            "configOptions": [
                {"configId": "mode", "value": "plan"},
                {"configId": "verbose", "type": "boolean", "value": True},
            ],
        },
    }
    to_agent, _ = bridge.handle_incoming(req, _encode(req))
    v2_req = _decode(to_agent)[0]
    assert v2_req["params"]["mcpServers"] == [
        {"type": "stdio", "name": "local", "command": "/bin/mcp", "args": [], "env": []},
        {"type": "http", "name": "remote", "url": "https://example.com", "headers": []},
        {"type": "acp", "name": "bridge", "serverId": "srv-1"},
    ]
    assert v2_req["params"]["configOptions"] == [
        {"configId": "mode", "type": "id", "value": "plan"},
        {"configId": "verbose", "type": "boolean", "value": True},
    ]

    v2_resp: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {
            "sessionId": "s1",
            "configOptions": [
                {
                    "configId": "mode_opt",
                    "name": "Mode",
                    "category": "mode",
                    "type": "select",
                    "currentValue": "code",
                    "options": [
                        {
                            "groupId": "g1",
                            "name": "Standard",
                            "options": [
                                {"value": "code", "name": "Code", "description": "Edit code"},
                                {"value": "plan", "name": "Plan"},
                            ],
                        }
                    ],
                },
                {
                    "configId": "verbose",
                    "name": "Verbose",
                    "type": "boolean",
                    "currentValue": True,
                },
                {"configId": "future", "name": "Future", "type": "slider", "currentValue": 5},
            ],
            "availableCommands": [
                {
                    "type": "command",
                    "name": "review",
                    "description": "Review code",
                    "input": {"type": "text", "hint": "file"},
                },
                {"type": "skill", "name": "deploy", "description": "Deploy skill"},
            ],
        },
    }
    out = _decode(bridge.handle_outgoing(v2_resp, _encode(v2_resp)))
    assert len(out) == 2
    assert out[0]["result"] == {
        "sessionId": "s1",
        "configOptions": [
            {
                "id": "mode_opt",
                "name": "Mode",
                "category": "mode",
                "type": "select",
                "currentValue": "code",
                "options": [
                    {
                        "group": "g1",
                        "name": "Standard",
                        "options": [
                            {"value": "code", "name": "Code", "description": "Edit code"},
                            {"value": "plan", "name": "Plan"},
                        ],
                    }
                ],
            },
            {
                "id": "verbose",
                "name": "Verbose",
                "type": "boolean",
                "currentValue": True,
            },
        ],
        "modes": {
            "currentModeId": "code",
            "availableModes": [
                {"id": "code", "name": "Code", "description": "Edit code"},
                {"id": "plan", "name": "Plan"},
            ],
        },
    }
    assert out[1] == {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "s1",
            "update": {
                "sessionUpdate": "available_commands_update",
                "availableCommands": [
                    {
                        "name": "review",
                        "description": "Review code",
                        "input": {"hint": "file"},
                    }
                ],
            },
        },
    }


def test_session_load_maps_to_resume_with_replay_and_drops_replay_complete_and_state() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    req: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "session/load",
        "params": {
            "sessionId": "s1",
            "cwd": "/work",
            "mcpServers": [{"name": "t", "command": "/bin/t", "args": [], "env": []}],
        },
    }
    to_agent, _ = bridge.handle_incoming(req, _encode(req))
    v2_req = _decode(to_agent)[0]
    assert v2_req["method"] == "session/resume"
    assert v2_req["params"]["replayFrom"] == {"type": "start"}
    assert v2_req["params"]["mcpServers"][0]["type"] == "stdio"

    # Replayed message -> forwarded as chunk
    replay_user = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "s1",
            "update": {
                "sessionUpdate": "user_message",
                "messageId": "m1",
                "content": [{"type": "text", "text": "hello"}],
            },
        },
    }
    assert _decode(bridge.handle_outgoing(replay_user, _encode(replay_user))) == [
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "user_message_chunk",
                    "messageId": "m1",
                    "content": {"type": "text", "text": "hello"},
                },
            },
        }
    ]

    # replay_complete & idle state_update preceding response -> dropped
    for upd in (
        {"sessionUpdate": "replay_complete"},
        {"sessionUpdate": "state_update", "state": "idle"},
    ):
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s1", "update": upd},
        }
        assert bridge.handle_outgoing(notif, _encode(notif)) == []

    # Resume response -> LoadSessionResponse (no sessionId)
    v2_resp: dict[str, Any] = {"jsonrpc": "2.0", "id": 3, "result": {}}
    out = _decode(bridge.handle_outgoing(v2_resp, _encode(v2_resp)))
    assert out == [{"jsonrpc": "2.0", "id": 3, "result": {}}]


def test_session_list_status_options_auth_and_close() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    # authenticate -> auth/login, logout -> auth/logout
    auth_req = {
        "jsonrpc": "2.0",
        "id": 10,
        "method": "authenticate",
        "params": {"methodId": "oauth"},
    }
    assert (
        _decode(bridge.handle_incoming(auth_req, _encode(auth_req))[0])[0]["method"] == "auth/login"
    )
    logout_req = {"jsonrpc": "2.0", "id": 11, "method": "logout"}
    assert (
        _decode(bridge.handle_incoming(logout_req, _encode(logout_req))[0])[0]["method"]
        == "auth/logout"
    )

    # session/list drops null nextCursor and null optional fields
    list_req = {"jsonrpc": "2.0", "id": 12, "method": "session/list", "params": {}}
    bridge.handle_incoming(list_req, _encode(list_req))
    list_resp = {
        "jsonrpc": "2.0",
        "id": 12,
        "result": {
            "sessions": [
                {
                    "sessionId": "s1",
                    "cwd": "/work",
                    "title": None,
                    "updatedAt": "2026-01-01T00:00:00Z",
                }
            ],
            "nextCursor": None,
        },
    }
    out_list = _decode(bridge.handle_outgoing(list_resp, _encode(list_resp)))[0]
    assert out_list["result"] == {
        "sessions": [{"sessionId": "s1", "cwd": "/work", "updatedAt": "2026-01-01T00:00:00Z"}]
    }

    # session/status strips v2-only state
    st_req = {"jsonrpc": "2.0", "id": 13, "method": "session/status", "params": {"sessionId": "s1"}}
    bridge.handle_incoming(st_req, _encode(st_req))
    st_resp = {
        "jsonrpc": "2.0",
        "id": 13,
        "result": {"status": "open", "state": {"state": "idle"}},
    }
    assert _decode(bridge.handle_outgoing(st_resp, _encode(st_resp)))[0]["result"] == {
        "status": "open"
    }

    # session/options synthesizes modes
    opt_req = {"jsonrpc": "2.0", "id": 14, "method": "session/options", "params": {"cwd": "/work"}}
    bridge.handle_incoming(opt_req, _encode(opt_req))
    opt_resp = {
        "jsonrpc": "2.0",
        "id": 14,
        "result": {
            "configOptions": [
                {
                    "configId": "mode",
                    "name": "Mode",
                    "category": "mode",
                    "type": "select",
                    "currentValue": "ask",
                    "options": [{"value": "ask", "name": "Ask"}],
                }
            ],
            "availableCommands": [{"type": "command", "name": "a", "description": "b"}],
        },
    }
    out_opt = _decode(bridge.handle_outgoing(opt_resp, _encode(opt_resp)))[0]
    assert out_opt["result"]["modes"] == {
        "currentModeId": "ask",
        "availableModes": [{"id": "ask", "name": "Ask"}],
    }
    assert "availableCommands" not in out_opt["result"]


# --- Unit tests: session/prompt & concurrent prompts ---------------------------------


def test_prompt_held_until_idle_with_usage_and_errors() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    p1 = {
        "jsonrpc": "2.0",
        "id": 20,
        "method": "session/prompt",
        "params": {"sessionId": "s1", "prompt": [{"type": "text", "text": "hi"}]},
    }
    to_agent, to_client = bridge.handle_incoming(p1, _encode(p1))
    assert to_client == []
    assert len(to_agent) == 1

    # v2 ack ({messageId}) is suppressed
    ack = {"jsonrpc": "2.0", "id": 20, "result": {"messageId": "m1"}}
    assert bridge.handle_outgoing(ack, _encode(ack)) == []

    # running & requires_action are suppressed
    for st in ("running", "requires_action", "unknown"):
        upd = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s1", "update": {"sessionUpdate": "state_update", "state": st}},
        }
        assert bridge.handle_outgoing(upd, _encode(upd)) == []

    # idle answers the held prompt with stopReason and usage
    idle = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "s1",
            "update": {
                "sessionUpdate": "state_update",
                "state": "idle",
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
            },
        },
    }
    out = _decode(bridge.handle_outgoing(idle, _encode(idle)))
    assert out == [
        {
            "jsonrpc": "2.0",
            "id": 20,
            "result": {
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
            },
        }
    ]

    # stopReason "error" or error object -> JSON-RPC error response
    p2 = {
        "jsonrpc": "2.0",
        "id": 21,
        "method": "session/prompt",
        "params": {"sessionId": "s1", "prompt": [{"type": "text", "text": "fail"}]},
    }
    bridge.handle_incoming(p2, _encode(p2))
    bridge.handle_outgoing({"jsonrpc": "2.0", "id": 21, "result": {"messageId": "m2"}}, b"")
    idle_err = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "s1",
            "update": {
                "sessionUpdate": "state_update",
                "state": "idle",
                "stopReason": "error",
                "error": {"code": -32000, "message": "Rate limited", "data": {"retryAfter": 5}},
            },
        },
    }
    out_err = _decode(bridge.handle_outgoing(idle_err, _encode(idle_err)))
    assert out_err == [
        {
            "jsonrpc": "2.0",
            "id": 21,
            "error": {"code": -32000, "message": "Rate limited", "data": {"retryAfter": 5}},
        }
    ]

    # JSON-RPC error directly on v2 session/prompt -> forwarded & removed from pending
    p3 = {
        "jsonrpc": "2.0",
        "id": 22,
        "method": "session/prompt",
        "params": {"sessionId": "s1", "prompt": [{"type": "text", "text": "bad"}]},
    }
    bridge.handle_incoming(p3, _encode(p3))
    rpc_err = {
        "jsonrpc": "2.0",
        "id": 22,
        "error": {"code": -32602, "message": "Invalid params"},
    }
    assert _decode(bridge.handle_outgoing(rpc_err, _encode(rpc_err))) == [rpc_err]
    # Later idle with no pending prompt is dropped
    assert bridge.handle_outgoing(idle, _encode(idle)) == []


def _v1_prompt(req_id: int, text: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/prompt",
        "params": {"sessionId": "s1", "prompt": [{"type": "text", "text": text}]},
    }


def _idle(stop_reason: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "s1",
            "update": {"sessionUpdate": "state_update", "state": "idle", "stopReason": stop_reason},
        },
    }


def test_idle_answers_every_accepted_prompt_steered_or_queued() -> None:
    """`idle` means no foreground work is left: all accepted prompts are done."""
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)
    for req_id, text in ((30, "first"), (31, "steered or queued")):
        p = _v1_prompt(req_id, text)
        to_agent, _ = bridge.handle_incoming(p, _encode(p))
        assert len(to_agent) == 1
        ack = {"jsonrpc": "2.0", "id": req_id, "result": {"messageId": f"m-{req_id}"}}
        assert bridge.handle_outgoing(ack, b"") == []

    idle = _idle("end_turn")
    assert _decode(bridge.handle_outgoing(idle, _encode(idle))) == [
        {"jsonrpc": "2.0", "id": 30, "result": {"stopReason": "end_turn"}},
        {"jsonrpc": "2.0", "id": 31, "result": {"stopReason": "end_turn"}},
    ]
    assert bridge.handle_outgoing(idle, _encode(idle)) == []  # nothing held any more


def test_prompt_not_yet_accepted_waits_for_the_next_idle() -> None:
    """An `idle` that precedes a prompt's acceptance ends the earlier turn only."""
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)
    first = _v1_prompt(30, "first")
    bridge.handle_incoming(first, _encode(first))
    bridge.handle_outgoing({"jsonrpc": "2.0", "id": 30, "result": {"messageId": "m-30"}}, b"")
    second = _v1_prompt(31, "second")
    bridge.handle_incoming(second, _encode(second))

    idle1 = _idle("end_turn")
    assert _decode(bridge.handle_outgoing(idle1, _encode(idle1))) == [
        {"jsonrpc": "2.0", "id": 30, "result": {"stopReason": "end_turn"}}
    ]
    bridge.handle_outgoing({"jsonrpc": "2.0", "id": 31, "result": {"messageId": "m-31"}}, b"")
    idle2 = _idle("max_tokens")
    assert _decode(bridge.handle_outgoing(idle2, _encode(idle2))) == [
        {"jsonrpc": "2.0", "id": 31, "result": {"stopReason": "max_tokens"}}
    ]


# --- Unit tests: set_mode, set_config_option, config_option_update -------------------


def test_set_mode_and_config_option_update_emits_current_mode_update() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    # Before any mode option is known -> -32601
    set_mode_early = {
        "jsonrpc": "2.0",
        "id": 40,
        "method": "session/set_mode",
        "params": {"sessionId": "s1", "modeId": "plan"},
    }
    to_agent, to_client = bridge.handle_incoming(set_mode_early, _encode(set_mode_early))
    assert to_agent == []
    assert _decode(to_client)[0]["error"]["code"] == -32601

    # config_option_update announces mode option -> also emits current_mode_update
    cfg_upd = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "s1",
            "update": {
                "sessionUpdate": "config_option_update",
                "configOptions": [
                    {
                        "configId": "agent_mode",
                        "name": "Mode",
                        "category": "mode",
                        "type": "select",
                        "currentValue": "code",
                        "options": [
                            {"value": "code", "name": "Code"},
                            {"value": "plan", "name": "Plan"},
                        ],
                    }
                ],
            },
        },
    }
    out = _decode(bridge.handle_outgoing(cfg_upd, _encode(cfg_upd)))
    assert len(out) == 2
    assert out[0]["params"]["update"]["sessionUpdate"] == "config_option_update"
    assert out[0]["params"]["update"]["configOptions"][0]["id"] == "agent_mode"
    assert out[1]["params"]["update"] == {
        "sessionUpdate": "current_mode_update",
        "currentModeId": "code",
    }

    # session/set_mode now translates to session/set_config_option on agent_mode
    set_mode = {
        "jsonrpc": "2.0",
        "id": 41,
        "method": "session/set_mode",
        "params": {"sessionId": "s1", "modeId": "plan"},
    }
    to_agent, to_client = bridge.handle_incoming(set_mode, _encode(set_mode))
    assert to_client == []
    assert _decode(to_agent)[0] == {
        "jsonrpc": "2.0",
        "id": 41,
        "method": "session/set_config_option",
        "params": {
            "sessionId": "s1",
            "configId": "agent_mode",
            "type": "id",
            "value": "plan",
        },
    }
    v2_set_resp = {"jsonrpc": "2.0", "id": 41, "result": {"configOptions": []}}
    assert _decode(bridge.handle_outgoing(v2_set_resp, _encode(v2_set_resp))) == [
        {"jsonrpc": "2.0", "id": 41, "result": {}}
    ]

    # session/set_mode for an unknown session still forwards to v2 so the agent
    # answers -32002 (Resource not found) instead of the adapter returning -32601.
    set_mode_unknown = {
        "jsonrpc": "2.0",
        "id": 410,
        "method": "session/set_mode",
        "params": {"sessionId": "never-created", "modeId": "plan"},
    }
    to_agent, to_client = bridge.handle_incoming(set_mode_unknown, _encode(set_mode_unknown))
    assert to_client == []
    assert _decode(to_agent)[0] == {
        "jsonrpc": "2.0",
        "id": 410,
        "method": "session/set_config_option",
        "params": {
            "sessionId": "never-created",
            "configId": "agent_mode",
            "type": "id",
            "value": "plan",
        },
    }

    # session/set_config_option adds type: "id" for select, preserves type: "boolean"
    set_sel = {
        "jsonrpc": "2.0",
        "id": 42,
        "method": "session/set_config_option",
        "params": {"sessionId": "s1", "configId": "model", "value": "fast"},
    }
    assert (
        _decode(bridge.handle_incoming(set_sel, _encode(set_sel))[0])[0]["params"]["type"] == "id"
    )
    set_bool = {
        "jsonrpc": "2.0",
        "id": 43,
        "method": "session/set_config_option",
        "params": {"sessionId": "s1", "configId": "verbose", "type": "boolean", "value": False},
    }
    assert (
        _decode(bridge.handle_incoming(set_bool, _encode(set_bool))[0])[0]["params"]["type"]
        == "boolean"
    )


# --- Unit tests: tool calls, chunks, diffs, plans, terminals, subagents, drops -------


def test_tool_call_upsert_patch_semantics_diff_and_content_chunks() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    def send_update(upd: dict[str, Any]) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s1", "update": upd},
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))

    # 1. First upsert -> tool_call (with fallback title from name, paused -> in_progress)
    out1 = send_update({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "tc-1",
        "name": "edit_file",
        "kind": "edit",
        "status": "paused",
        "capabilities": {"cancel": {}},
    })
    assert out1[0]["params"]["update"] == {
        "sessionUpdate": "tool_call",
        "toolCallId": "tc-1",
        "name": "edit_file",
        "title": "edit_file",
        "kind": "edit",
        "status": "in_progress",
    }

    # 2. Pure capabilities-only patch -> dropped
    assert (
        send_update({
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-1",
            "capabilities": None,
        })
        == []
    )

    # 3. Content chunk 1 -> tool_call_update with [chunk1]
    out_c1 = send_update({
        "sessionUpdate": "tool_call_content_chunk",
        "toolCallId": "tc-1",
        "content": {"type": "content", "content": {"type": "text", "text": "part1"}},
    })
    assert out_c1[0]["params"]["update"] == {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "tc-1",
        "content": [{"type": "content", "content": {"type": "text", "text": "part1"}}],
    }

    # 4. Content chunk 2 (diff) -> tool_call_update with FULL accumulated [chunk1, v1 diff]
    out_c2 = send_update({
        "sessionUpdate": "tool_call_content_chunk",
        "toolCallId": "tc-1",
        "content": {
            "type": "diff",
            "changes": [{"operation": "modify", "path": "/a.py"}],
            "patch": {"format": "git_patch", "text": "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y"},
        },
    })
    content_c2 = out_c2[0]["params"]["update"]["content"]
    assert len(content_c2) == 2
    assert content_c2[0]["content"]["text"] == "part1"
    assert content_c2[1] == {
        "type": "diff",
        "path": "/a.py",
        "oldText": "x\n",
        "newText": "y\n",
    }

    # 5. Patch with null content/locations/status -> clears content & locations, resets status
    out_clear = send_update({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "tc-1",
        "content": None,
        "locations": None,
        "status": None,
    })
    assert out_clear[0]["params"]["update"] == {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "tc-1",
        "status": "pending",
        "locations": [],
        "content": [],
    }

    # 6. Cancelled status maps to failed
    out_cancel = send_update({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "tc-1",
        "status": "cancelled",
    })
    assert out_cancel[0]["params"]["update"] == {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "tc-1",
        "status": "failed",
    }


def test_agent_owned_terminal_rendered_on_referencing_tool_call() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    def send_update(upd: dict[str, Any]) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s1", "update": upd},
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))

    # Terminal announced before tool call references it -> buffered
    assert (
        send_update({
            "sessionUpdate": "terminal_update",
            "terminalId": "term-1",
            "command": "echo hi",
            "cwd": "/work",
        })
        == []
    )

    # Tool call references term-1 -> renders command as text content
    out_tc = send_update({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "tc-exec",
        "title": "Run echo",
        "kind": "execute",
        "status": "in_progress",
        "content": [{"type": "terminal", "terminalId": "term-1"}],
    })
    assert out_tc[0]["params"]["update"]["sessionUpdate"] == "tool_call"
    assert out_tc[0]["params"]["update"]["content"] == [
        {"type": "content", "content": {"type": "text", "text": "$ echo hi"}}
    ]

    # Output chunks (including multibyte UTF-8 split across chunks!)
    raw_bytes = "héllo\n".encode()
    part1, part2 = raw_bytes[:2], raw_bytes[2:]
    send_update({
        "sessionUpdate": "terminal_output_chunk",
        "terminalId": "term-1",
        "data": base64.b64encode(part1).decode("ascii"),
    })
    out_o2 = send_update({
        "sessionUpdate": "terminal_output_chunk",
        "terminalId": "term-1",
        "data": base64.b64encode(part2).decode("ascii"),
    })
    assert out_o2[0]["params"]["update"]["content"][0]["content"]["text"] == "$ echo hi\nhéllo\n"

    # Exit status arrives -> updates tool call content with exit code
    out_exit = send_update({
        "sessionUpdate": "terminal_update",
        "terminalId": "term-1",
        "exitStatus": {"exitCode": 0},
    })
    assert out_exit[0]["params"]["update"]["content"][0]["content"]["text"] == (
        "$ echo hi\nhéllo\n\n[exit code: 0]"
    )


def test_subagent_and_child_session_folded_into_parent_tool_call() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    def send_update(session_id: str, upd: dict[str, Any]) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": session_id, "update": upd},
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))

    # Parent tool call starts referencing child session
    out_start = send_update(
        "s1",
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-sub",
            "title": "Subtask",
            "status": "in_progress",
            "content": [{"type": "session", "sessionId": "child-1"}],
        },
    )
    assert out_start[0]["params"]["update"]["sessionUpdate"] == "tool_call"

    # subagent_update updates the parent tool call's title and is not forwarded itself
    out_sub = send_update(
        "s1",
        {
            "sessionUpdate": "subagent_update",
            "sessionId": "child-1",
            "title": "Research auth",
        },
    )
    assert out_sub == [
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-sub",
                    "title": "Research auth",
                },
            },
        }
    ]

    # Child streamed text is folded into parent tool call's content
    out_c1 = send_update(
        "child-1",
        {
            "sessionUpdate": "agent_message_chunk",
            "messageId": "cm-1",
            "content": {"type": "text", "text": "Found "},
        },
    )
    assert out_c1[0]["params"]["sessionId"] == "s1"
    assert out_c1[0]["params"]["update"] == {
        "sessionUpdate": "tool_call_update",
        "toolCallId": "tc-sub",
        "content": [{"type": "content", "content": {"type": "text", "text": "Found "}}],
    }

    out_c2 = send_update(
        "child-1",
        {
            "sessionUpdate": "agent_message_chunk",
            "messageId": "cm-1",
            "content": {"type": "text", "text": "3 files."},
        },
    )
    assert out_c2[0]["params"]["update"]["content"] == [
        {"type": "content", "content": {"type": "text", "text": "Found 3 files."}}
    ]

    # Non-folded child updates are dropped
    for dropped in (
        {"sessionUpdate": "state_update", "state": "running"},
        {
            "sessionUpdate": "tool_call_content_chunk",
            "toolCallId": "child-tc",
            "content": {"type": "content", "content": {"type": "text", "text": "raw"}},
        },
        {"sessionUpdate": "usage_update", "used": 10, "size": 100},
        {"sessionUpdate": "state_update", "state": "idle", "stopReason": "end_turn"},
    ):
        assert send_update("child-1", dropped) == []


def test_plan_usage_session_info_and_dropped_v2_updates() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    def send_update(upd: dict[str, Any]) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s1", "update": upd},
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))

    # plan_update (items) -> plan (cancelled -> completed)
    out_plan = send_update({
        "sessionUpdate": "plan_update",
        "plan": {
            "type": "items",
            "planId": "main",
            "entries": [
                {"content": "Step 1", "priority": "high", "status": "in_progress"},
                {"content": "Step 2", "priority": "low", "status": "cancelled"},
            ],
        },
    })
    assert out_plan[0]["params"]["update"] == {
        "sessionUpdate": "plan",
        "entries": [
            {"content": "Step 1", "priority": "high", "status": "in_progress"},
            {"content": "Step 2", "priority": "low", "status": "completed"},
        ],
    }

    # usage_update & session_info_update pass through
    out_usage = send_update({
        "sessionUpdate": "usage_update",
        "used": 100,
        "size": 1000,
        "cost": None,
    })
    assert out_usage[0]["params"]["update"] == {
        "sessionUpdate": "usage_update",
        "used": 100,
        "size": 1000,
    }

    out_info = send_update({
        "sessionUpdate": "session_info_update",
        "title": "Chat",
        "updatedAt": None,
    })
    assert out_info[0]["params"]["update"] == {
        "sessionUpdate": "session_info_update",
        "title": "Chat",
        "updatedAt": None,  # Cleared: a patch in v1 too
    }

    # Dropped v2 updates without baseline v1 equivalent
    for dropped in (
        {"sessionUpdate": "replay_complete"},
        {
            "sessionUpdate": "plan_update",
            "plan": {"type": "markdown", "planId": "m", "content": "# Hi"},
        },
        {"sessionUpdate": "plan_removed", "planId": "main"},
        {"sessionUpdate": "session_message", "messageId": "sm1"},
        {
            "sessionUpdate": "session_message_chunk",
            "messageId": "sm1",
            "content": {"type": "text", "text": "x"},
        },
        {"sessionUpdate": "cursor_update", "cursorId": "c1"},
        {
            "sessionUpdate": "compaction_summary_chunk",
            "compactionId": "cmp1",
            "content": {"type": "text", "text": "s"},
        },
        {"sessionUpdate": "prompt_suggestions_update", "suggestions": []},
        {"sessionUpdate": "future_update_kind", "foo": 1},
    ):
        assert send_update(dropped) == []


def test_diff_git_patch_modify_single_adjacent_and_non_adjacent_hunks() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    def send_diff(diff: dict[str, Any], tc_id: str) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tc_id,
                    "title": "Edit",
                    "kind": "edit",
                    "content": [diff],
                },
            },
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))[0]["params"]["update"][
            "content"
        ]

    # Non-adjacent hunks -> separated by "..." in both oldText and newText
    non_adj = send_diff(
        {
            "type": "diff",
            "changes": [{"operation": "modify", "path": "/repo/src/app.py"}],
            "patch": {
                "format": "git_patch",
                "text": (
                    "diff --git a/src/app.py b/src/app.py\n"
                    "index 1111111..2222222 100644\n"
                    "--- a/src/app.py\n"
                    "+++ b/src/app.py\n"
                    "@@ -1,3 +1,3 @@\n"
                    " a\n"
                    "-b\n"
                    "+B\n"
                    " c\n"
                    "@@ -20,3 +20,3 @@\n"
                    " x\n"
                    "-y\n"
                    "+Y\n"
                    " z\n"
                    "\\ No newline at end of file\n"
                ),
            },
        },
        "tc-non-adj",
    )
    assert non_adj == [
        {
            "type": "diff",
            "path": "/repo/src/app.py",
            # The patch ends with "\\ No newline at end of file": z has none
            "oldText": "a\nb\nc\n...\nx\ny\nz",
            "newText": "a\nB\nc\n...\nx\nY\nz",
        }
    ]

    # Adjacent hunks -> joined directly without "..."
    adj = send_diff(
        {
            "type": "diff",
            "changes": [{"operation": "modify", "path": "/repo/src/adj.py"}],
            "patch": {
                "format": "git_patch",
                "text": (
                    "--- a/src/adj.py\t2026-01-01\n"
                    "+++ b/src/adj.py\t2026-01-01\n"
                    "@@ -1,2 +1,2 @@\n"
                    "-a\n"
                    "+A\n"
                    " b\n"
                    "@@ -3,2 +3,2 @@\n"
                    " c\n"
                    "-d\n"
                    "+D\n"
                ),
            },
        },
        "tc-adj",
    )
    assert adj == [
        {
            "type": "diff",
            "path": "/repo/src/adj.py",
            "oldText": "a\nb\nc\nd\n",
            "newText": "A\nb\nc\nD\n",
        }
    ]

    # Lines starting with "---" / "+++" inside a hunk are not mistaken for file headers
    dashes = send_diff(
        {
            "type": "diff",
            "changes": [{"operation": "modify", "path": "/repo/doc.md"}],
            "patch": {
                "format": "git_patch",
                "text": (
                    "--- a/doc.md\n+++ b/doc.md\n@@ -1,3 +1,3 @@\n # Title\n----\n++++\n End\n"
                ),
            },
        },
        "tc-dashes",
    )
    assert dashes == [
        {
            "type": "diff",
            "path": "/repo/doc.md",
            "oldText": "# Title\n---\nEnd\n",
            "newText": "# Title\n+++\nEnd\n",
        }
    ]


def test_diff_git_patch_add_delete_move_copy_and_multi_file() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    def send_diff(diff: dict[str, Any], tc_id: str) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tc_id,
                    "title": "Edit",
                    "content": [diff],
                },
            },
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))[0]["params"]["update"][
            "content"
        ]

    # Multi-file patch covering add, delete, move (with edit), and copy (with edit)
    multi = send_diff(
        {
            "type": "diff",
            "changes": [
                {"operation": "add", "path": "/repo/new.py"},
                {"operation": "delete", "path": "/repo/old.py"},
                {"operation": "move", "oldPath": "/repo/a.py", "path": "/repo/b.py"},
                {"operation": "copy", "oldPath": "/repo/src.py", "path": "/repo/dst.py"},
            ],
            "patch": {
                "format": "git_patch",
                "text": (
                    "diff --git a/new.py b/new.py\n"
                    "new file mode 100644\n"
                    "--- /dev/null\n"
                    "+++ b/new.py\n"
                    "@@ -0,0 +1,2 @@\n"
                    "+hello\n"
                    "+world\n"
                    "diff --git a/old.py b/old.py\n"
                    "deleted file mode 100644\n"
                    "--- a/old.py\n"
                    "+++ /dev/null\n"
                    "@@ -1,2 +0,0 @@\n"
                    "-gone1\n"
                    "-gone2\n"
                    "diff --git a/a.py b/b.py\n"
                    "similarity index 75%\n"
                    "rename from a.py\n"
                    "rename to b.py\n"
                    "--- a/a.py\n"
                    "+++ b/b.py\n"
                    "@@ -1,2 +1,2 @@\n"
                    " keep\n"
                    "-old_val\n"
                    "+new_val\n"
                    "diff --git a/src.py b/dst.py\n"
                    "similarity index 80%\n"
                    "copy from src.py\n"
                    "copy to dst.py\n"
                    "--- a/src.py\n"
                    "+++ b/dst.py\n"
                    "@@ -1 +1 @@\n"
                    "-x\n"
                    "+y\n"
                ),
            },
        },
        "tc-multi",
    )
    assert multi == [
        {"type": "diff", "path": "/repo/new.py", "oldText": None, "newText": "hello\nworld\n"},
        {"type": "diff", "path": "/repo/old.py", "oldText": "gone1\ngone2\n", "newText": ""},
        {
            "type": "content",
            "content": {"type": "text", "text": "Moved /repo/a.py -> /repo/b.py"},
        },
        {
            "type": "diff",
            "path": "/repo/b.py",
            "oldText": "keep\nold_val\n",
            "newText": "keep\nnew_val\n",
        },
        {
            "type": "content",
            "content": {"type": "text", "text": "Copied /repo/src.py -> /repo/dst.py"},
        },
        {"type": "diff", "path": "/repo/dst.py", "oldText": "x\n", "newText": "y\n"},
    ]

    # Empty new file & empty deleted file & quoted path with spaces
    empty_ops = send_diff(
        {
            "type": "diff",
            "changes": [
                {"operation": "add", "path": "/repo/my file.txt"},
                {"operation": "delete", "path": "/repo/empty.txt"},
            ],
            "patch": {
                "format": "git_patch",
                "text": (
                    'diff --git "a/my file.txt" "b/my file.txt"\n'
                    "new file mode 100644\n"
                    "index 0000000..e69de29\n"
                    "diff --git a/empty.txt b/empty.txt\n"
                    "deleted file mode 100644\n"
                    "index e69de29..0000000\n"
                ),
            },
        },
        "tc-empty",
    )
    assert empty_ops == [
        {"type": "diff", "path": "/repo/my file.txt", "oldText": None, "newText": ""},
        {"type": "diff", "path": "/repo/empty.txt", "oldText": "", "newText": ""},
    ]


def test_diff_fallbacks_to_text_for_binary_unknown_format_and_unparseable() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    def send_diff(diff: dict[str, Any], tc_id: str) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tc_id,
                    "title": "Edit",
                    "content": [diff],
                },
            },
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))[0]["params"]["update"][
            "content"
        ]

    # Binary patch -> text fallback
    binary_patch = (
        "diff --git a/img.png b/img.png\n"
        "index 111..222 100644\n"
        "Binary files a/img.png and b/img.png differ\n"
    )
    out_bin = send_diff(
        {
            "type": "diff",
            "changes": [{"operation": "modify", "path": "/repo/img.png", "fileType": "binary"}],
            "patch": {"format": "git_patch", "text": binary_patch},
        },
        "tc-bin",
    )
    assert out_bin == [{"type": "content", "content": {"type": "text", "text": binary_patch}}]

    # Unknown format -> text fallback
    out_fmt = send_diff(
        {
            "type": "diff",
            "changes": [{"operation": "modify", "path": "/a.py"}],
            "patch": {"format": "custom_diff", "text": "custom payload"},
        },
        "tc-fmt",
    )
    assert out_fmt == [{"type": "content", "content": {"type": "text", "text": "custom payload"}}]

    # Missing patch -> changes summary fallback
    out_no_patch = send_diff(
        {"type": "diff", "changes": [{"operation": "modify", "path": "/a.py"}]},
        "tc-nopatch",
    )
    assert out_no_patch == [
        {"type": "content", "content": {"type": "text", "text": "modify /a.py"}}
    ]

    # Truncated / unparseable hunk -> text fallback
    bad_patch = "--- a/a.py\n+++ b/a.py\n@@ -1,5 +1,5 @@\n-only one line\n"
    out_bad = send_diff(
        {
            "type": "diff",
            "changes": [{"operation": "modify", "path": "/a.py"}],
            "patch": {"format": "git_patch", "text": bad_patch},
        },
        "tc-bad",
    )
    assert out_bad == [{"type": "content", "content": {"type": "text", "text": bad_patch}}]

    # Mixed multi-file patch (binary + text) -> text file becomes v1 diff, binary stays text
    mixed_patch = (
        "diff --git a/img.png b/img.png\n"
        "index 111..222 100644\n"
        "GIT binary patch\n"
        "literal 0\n"
        "HcmV?d00001\n\n"
        "diff --git a/a.py b/a.py\n"
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    out_mixed = send_diff(
        {
            "type": "diff",
            "changes": [
                {"operation": "modify", "path": "/repo/img.png", "fileType": "binary"},
                {"operation": "modify", "path": "/repo/a.py"},
            ],
            "patch": {"format": "git_patch", "text": mixed_patch},
        },
        "tc-mixed",
    )
    assert len(out_mixed) == 2
    assert out_mixed[0]["type"] == "content"
    assert "GIT binary patch" in out_mixed[0]["content"]["text"]
    assert out_mixed[1] == {
        "type": "diff",
        "path": "/repo/a.py",
        "oldText": "old\n",
        "newText": "new\n",
    }


def test_notice_and_compaction_render_as_agent_message_chunks_without_answering_prompt() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    # Hold and accept a prompt on s1
    p = _v1_prompt(70, "work")
    bridge.handle_incoming(p, _encode(p))
    assert (
        bridge.handle_outgoing({"jsonrpc": "2.0", "id": 70, "result": {"messageId": "m-70"}}, b"")
        == []
    )

    def send_update(upd: dict[str, Any]) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s1", "update": upd},
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))

    # Info notice (plain)
    out_info = send_update({"sessionUpdate": "notice", "severity": "info", "title": "Indexed"})
    assert out_info == [
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Indexed\n"},
                },
            },
        }
    ]

    # Warning & error notices with description
    out_warn = send_update({
        "sessionUpdate": "notice",
        "severity": "warning",
        "title": "Slow network",
        "description": "Retrying in 5s",
    })
    assert out_warn[0]["params"]["update"]["content"]["text"] == "⚠️ Slow network: Retrying in 5s\n"

    out_err = send_update({
        "sessionUpdate": "notice",
        "severity": "error",
        "title": "MCP server crashed",
    })
    assert out_err[0]["params"]["update"]["content"]["text"] == "⚠️ MCP server crashed\n"

    # Compaction lifecycle: start (omitted status defaults to in_progress), intermediate patch,
    # completed, and duplicate completed
    out_cmp_start = send_update({"sessionUpdate": "compaction_update", "compactionId": "c1"})
    assert out_cmp_start[0]["params"]["update"] == {
        "sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": "Compacting context...\n"},
    }
    # Summary patch without status change does not repeat start line
    assert (
        send_update({
            "sessionUpdate": "compaction_update",
            "compactionId": "c1",
            "summary": [{"type": "text", "text": "Summarized 10 turns"}],
        })
        == []
    )
    out_cmp_done = send_update({
        "sessionUpdate": "compaction_update",
        "compactionId": "c1",
        "status": "completed",
    })
    assert out_cmp_done[0]["params"]["update"]["content"]["text"] == "Context compacted.\n"
    assert (
        send_update({
            "sessionUpdate": "compaction_update",
            "compactionId": "c1",
            "status": "completed",
        })
        == []
    )

    # Failed compaction with error & cancelled compaction
    out_cmp_fail = send_update({
        "sessionUpdate": "compaction_update",
        "compactionId": "c2",
        "status": "failed",
        "error": "token budget exceeded",
    })
    assert (
        out_cmp_fail[0]["params"]["update"]["content"]["text"]
        == "Context compaction failed: token budget exceeded\n"
    )
    out_cmp_cancel = send_update({
        "sessionUpdate": "compaction_update",
        "compactionId": "c3",
        "status": "cancelled",
    })
    assert (
        out_cmp_cancel[0]["params"]["update"]["content"]["text"]
        == "Context compaction cancelled.\n"
    )

    # Held prompt is still pending and answered only on state_update: idle
    idle = _idle("end_turn")
    assert _decode(bridge.handle_outgoing(idle, _encode(idle))) == [
        {"jsonrpc": "2.0", "id": 70, "result": {"stopReason": "end_turn"}}
    ]


def test_child_session_folds_thinking_and_tool_calls_into_parent_tool_call() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    def send_update(session_id: str, upd: dict[str, Any]) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": session_id, "update": upd},
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))

    send_update(
        "s1",
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-sub",
            "title": "Researcher",
            "status": "in_progress",
            "content": [{"type": "session", "sessionId": "child-1"}],
        },
    )

    # Streamed thinking across multiple chunks + multiline -> single accumulated text item
    send_update(
        "child-1",
        {
            "sessionUpdate": "agent_thought_chunk",
            "messageId": "th-1",
            "content": {"type": "text", "text": "Checking "},
        },
    )
    out_th2 = send_update(
        "child-1",
        {
            "sessionUpdate": "agent_thought_chunk",
            "messageId": "th-1",
            "content": {"type": "text", "text": "auth.\nNext step"},
        },
    )
    content = out_th2[0]["params"]["update"]["content"]
    assert len(content) == 1
    assert content[0]["content"]["text"] == "💭 Checking auth.\n💭 Next step"

    # Duplicate agent_thought upsert with same messageId is skipped
    assert (
        send_update(
            "child-1",
            {
                "sessionUpdate": "agent_thought",
                "messageId": "th-1",
                "content": [{"type": "text", "text": "Checking auth.\nNext step"}],
            },
        )
        == []
    )

    # Child tool calls: start, intermediate (no-op), completed, failed, cancelled
    out_t1_start = send_update(
        "child-1",
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "c-tc1",
            "title": "Read auth.py",
            "status": "in_progress",
        },
    )
    assert out_t1_start[0]["params"]["update"]["content"][0]["content"]["text"] == (
        "💭 Checking auth.\n💭 Next step\n🔧 Read auth.py\n"
    )
    # Intermediate progress update does not repeat start line
    assert (
        send_update(
            "child-1",
            {"sessionUpdate": "tool_call_update", "toolCallId": "c-tc1", "status": "in_progress"},
        )
        == []
    )
    out_t1_end = send_update(
        "child-1",
        {"sessionUpdate": "tool_call_update", "toolCallId": "c-tc1", "status": "completed"},
    )
    assert out_t1_end[0]["params"]["update"]["content"][0]["content"]["text"].endswith(
        "🔧 Read auth.py\n✅ Read auth.py\n"
    )
    # Duplicate terminal update is a no-op
    assert (
        send_update(
            "child-1",
            {"sessionUpdate": "tool_call_update", "toolCallId": "c-tc1", "status": "completed"},
        )
        == []
    )

    # Failed and cancelled child tool calls
    send_update(
        "child-1",
        {"sessionUpdate": "tool_call_update", "toolCallId": "c-tc2", "name": "run_cmd"},
    )
    send_update(
        "child-1",
        {"sessionUpdate": "tool_call_update", "toolCallId": "c-tc2", "status": "failed"},
    )
    send_update(
        "child-1",
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "c-tc3",
            "title": "Fetch docs",
            "status": "cancelled",
        },
    )
    out_msg = send_update(
        "child-1",
        {
            "sessionUpdate": "agent_message_chunk",
            "messageId": "cm-1",
            "content": {"type": "text", "text": "Summary ready."},
        },
    )
    final_content = out_msg[0]["params"]["update"]["content"]
    assert len(final_content) == 1
    assert final_content[0]["content"]["text"] == (
        "💭 Checking auth.\n"
        "💭 Next step\n"
        "🔧 Read auth.py\n"
        "✅ Read auth.py\n"
        "🔧 run_cmd\n"
        "❌ run_cmd\n"
        "❌ Fetch docs\n"
        "Summary ready."
    )


def test_unlinked_child_session_folds_into_parent_as_agent_message_chunk() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)

    # Hold a prompt on parent s1
    p = _v1_prompt(80, "delegate")
    bridge.handle_incoming(p, _encode(p))
    bridge.handle_outgoing({"jsonrpc": "2.0", "id": 80, "result": {"messageId": "m-80"}}, b"")

    def send_update(session_id: str, upd: dict[str, Any]) -> list[dict[str, Any]]:
        notif = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": session_id, "update": upd},
        }
        return _decode(bridge.handle_outgoing(notif, _encode(notif)))

    # Announce child session without any parent tool call
    assert (
        send_update(
            "s1",
            {"sessionUpdate": "subagent_update", "sessionId": "bg-1", "title": "Background helper"},
        )
        == []
    )

    chunks: list[str] = []
    for upd in (
        {
            "sessionUpdate": "agent_thought_chunk",
            "messageId": "t1",
            "content": {"type": "text", "text": "Scanning"},
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "bg-tc1",
            "title": "Grep",
            "status": "in_progress",
        },
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "bg-tc1",
            "status": "completed",
        },
        {
            "sessionUpdate": "agent_message_chunk",
            "messageId": "m1",
            "content": {"type": "text", "text": "All "},
        },
        {
            "sessionUpdate": "agent_message_chunk",
            "messageId": "m1",
            "content": {"type": "text", "text": "clear."},
        },
    ):
        out = send_update("bg-1", upd)
        assert len(out) == 1
        assert out[0]["params"]["sessionId"] == "s1"
        assert out[0]["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
        chunks.append(out[0]["params"]["update"]["content"]["text"])

    assert "".join(chunks) == "💭 Scanning\n🔧 Grep\n✅ Grep\nAll clear."

    # Child idle must not answer the parent's held prompt
    assert send_update("bg-1", {"sessionUpdate": "state_update", "state": "idle"}) == []
    assert _decode(bridge.handle_outgoing(_idle("end_turn"), b"")) == [
        {"jsonrpc": "2.0", "id": 80, "result": {"stopReason": "end_turn"}}
    ]


def test_agent_requests_permission_mcp_elicitation_and_dropped_client_notifications() -> None:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge, client_caps={"elicitation": {"form": {}}})

    # Permission request with subject.type == "tool_call"
    perm_tc = {
        "jsonrpc": "2.0",
        "id": 99,
        "method": "session/request_permission",
        "params": {
            "sessionId": "s1",
            "title": "Allow edit?",
            "subject": {
                "type": "tool_call",
                "toolCall": {"toolCallId": "tc-1", "title": "Edit main.py", "kind": "edit"},
            },
            "options": [{"optionId": "allow", "name": "Allow", "kind": "allow_once"}],
        },
    }
    out_tc = _decode(bridge.handle_outgoing(perm_tc, _encode(perm_tc)))[0]
    assert out_tc["params"] == {
        "sessionId": "s1",
        "options": [{"optionId": "allow", "name": "Allow", "kind": "allow_once"}],
        "toolCall": {"toolCallId": "tc-1", "title": "Edit main.py", "kind": "edit"},
    }

    # Permission request with subject.type == "command" -> synthesized execute toolCall
    perm_cmd = {
        "jsonrpc": "2.0",
        "id": 100,
        "method": "session/request_permission",
        "params": {
            "sessionId": "s1",
            "title": "Run command?",
            "subject": {"type": "command", "command": "rm -rf build", "cwd": "/work"},
            "options": [{"optionId": "ok", "name": "OK", "kind": "allow_once"}],
        },
    }
    out_cmd = _decode(bridge.handle_outgoing(perm_cmd, _encode(perm_cmd)))[0]
    tc = out_cmd["params"]["toolCall"]
    assert tc["kind"] == "execute"
    assert tc["title"] == "rm -rf build"
    assert tc["content"] == [
        {"type": "content", "content": {"type": "text", "text": "rm -rf build"}}
    ]
    assert tc["rawInput"] == {"command": "rm -rf build", "cwd": "/work"}

    # mcp/message & elicitation/create pass through
    for req in (
        {
            "jsonrpc": "2.0",
            "id": 101,
            "method": "mcp/message",
            "params": {"serverId": "srv-1", "requestId": "r1", "method": "tools/list"},
        },
        {
            "jsonrpc": "2.0",
            "id": 102,
            "method": "elicitation/create",
            "params": {
                "mode": "form",
                "message": "Enter token",
                "sessionId": "s1",
                "requestedSchema": {"type": "object", "properties": {"token": {"type": "string"}}},
            },
        },
    ):
        raw = _encode(req)
        assert bridge.handle_outgoing(req, raw) == [raw]

    # Client notifications: session/cancel, mcp/message, $/cancel_request, _ext pass; others drop
    for method in ("session/cancel", "mcp/message", "$/cancel_request", "_custom/ping"):
        notif = {"jsonrpc": "2.0", "method": method, "params": {}}
        raw = _encode(notif)
        assert bridge.handle_incoming(notif, raw) == ([raw], [])

    dropped_notif = {"jsonrpc": "2.0", "method": "v1/legacy_notification", "params": {}}
    assert bridge.handle_incoming(dropped_notif, _encode(dropped_notif)) == ([], [])


# --- End-to-end tests: real v1 ClientSideConnection <-> real v2 Agent ----------------


class FullV2Agent(V2Agent):
    """Real aclientp v2 Agent exercising streaming, tools, permissions, terminals, load, cancel."""

    def __init__(self, conn: V2AgentSideConnection) -> None:
        self.conn = conn
        self.received_init: V2InitializeRequest | None = None
        self.received_new: list[V2NewSessionRequest] = []
        self.received_resumes: list[V2ResumeSessionRequest] = []
        self.received_set_configs: list[V2SetConfigOptionRequest] = []
        self.mode = "code"
        self.sessions: dict[str, str] = {}
        self.cancel_events: dict[str, asyncio.Event] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    def _config_options(self) -> list[V2SelectConfigOption | V2BooleanConfigOption]:
        return [
            V2SelectConfigOption(
                config_id="mode",
                name="Mode",
                category="mode",
                current_value=self.mode,
                options=[
                    V2SelectOption(value="code", name="Code", description="Write code"),
                    V2SelectOption(value="plan", name="Plan", description="Plan only"),
                ],
            ),
            V2BooleanConfigOption(config_id="verbose", name="Verbose", current_value=False),
        ]

    async def initialize(self, params: V2InitializeRequest) -> V2InitializeResponse:
        self.received_init = params
        return V2InitializeResponse(
            protocol_version=2,
            info=V2Implementation(name="full-v2-agent", version="2.1.0"),
            capabilities=V2AgentCapabilities(
                session=V2SessionCapabilities(
                    prompt=V2PromptCapabilities(image=V2PromptImageCapabilities()),
                    mcp=V2McpCapabilities(http=V2McpHttpCapabilities(), acp=V2McpAcpCapabilities()),
                    fork=V2SessionForkCapabilities(),
                )
            ),
            auth_methods=[
                V2AuthMethodAgent(method_id="oauth", name="OAuth"),
                V2AuthMethodTerminal(
                    method_id="cli",
                    name="CLI",
                    args=["--auth"],
                    env=[V2EnvVariable(name="K", value="V")],
                ),
            ],
        )

    async def new_session(self, params: V2NewSessionRequest) -> V2NewSessionResponse:
        self.received_new.append(params)
        sid = f"sess-{len(self.sessions) + 1}"
        self.sessions[sid] = params.cwd
        return V2NewSessionResponse(
            session_id=sid,
            config_options=self._config_options(),
            available_commands=[
                V2Command(
                    name="test",
                    description="Run tests",
                    input=V2TextCommandInput(hint="pattern"),
                )
            ],
        )

    async def resume_session(self, params: V2ResumeSessionRequest) -> V2ResumeSessionResponse:
        self.received_resumes.append(params)
        if isinstance(params.replay_from, V2ReplayFromStart):
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=params.session_id,
                    update=V2UserMessage(
                        message_id="hist-u1",
                        content=[V2TextContent(text="earlier question")],
                    ),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=params.session_id,
                    update=V2AgentMessageChunk(
                        message_id="hist-a1",
                        content=V2TextContent(text="earlier answer"),
                    ),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(session_id=params.session_id, update=V2ReplayComplete())
            )
        await self.conn.session_update(
            V2UpdateNotification(session_id=params.session_id, update=V2IdleStateUpdate())
        )
        return V2ResumeSessionResponse(config_options=self._config_options())

    async def list_sessions(self, params: V2ListSessionsRequest) -> V2ListSessionsResponse:
        return V2ListSessionsResponse(
            sessions=[
                V2SessionInfo(session_id=sid, cwd=cwd, title="Demo")
                for sid, cwd in self.sessions.items()
            ]
        )

    async def close_session(self, params: V2CloseSessionRequest) -> V2CloseSessionResponse:
        self.sessions.pop(params.session_id, None)
        return V2CloseSessionResponse()

    async def set_session_config_option(
        self, params: V2SetConfigOptionRequest
    ) -> V2SetConfigOptionResponse:
        self.received_set_configs.append(params)
        if isinstance(params, V2SetConfigOptionIdRequest) and params.config_id == "mode":
            self.mode = params.value
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=params.session_id,
                    update=V2ConfigOptionUpdate(config_options=self._config_options()),
                )
            )
        return V2SetConfigOptionResponse(config_options=self._config_options())

    async def prompt(self, params: V2PromptRequest) -> V2PromptResponse:
        block = params.prompt[0]
        assert isinstance(block, V2TextContent)
        text = block.text
        cancel_ev = asyncio.Event()
        self.cancel_events[params.session_id] = cancel_ev

        task = asyncio.create_task(self._run_turn(params.session_id, text, cancel_ev))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return V2PromptResponse(message_id=f"u-{text}")

    async def _run_turn(self, session_id: str, text: str, cancel_ev: asyncio.Event) -> None:
        await self.conn.session_update(
            V2UpdateNotification(session_id=session_id, update=V2RunningStateUpdate())
        )
        if text == "WAIT_CANCEL":
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=session_id,
                    update=V2AgentMessageChunk(
                        message_id="a-cancel",
                        content=V2TextContent(text="Starting..."),
                    ),
                )
            )
            await cancel_ev.wait()
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=session_id,
                    update=V2IdleStateUpdate(stop_reason="cancelled"),
                )
            )
            return

        if text == "ELICIT":
            resp = await self.conn.create_elicitation(
                V2FormElicitationRequest(
                    session_id=session_id,
                    message="Provide token",
                    requested_schema=V2ElicitationSchema(
                        properties={"token": V2StringPropertySchema(title="Token")}
                    ),
                )
            )
            val = (
                resp.content["token"]
                if isinstance(resp, AcceptElicitationResponse) and resp.content
                else ""
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=session_id,
                    update=V2AgentMessageChunk(
                        message_id="a-elicit",
                        content=V2TextContent(text=f"token={val}"),
                    ),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=session_id,
                    update=V2IdleStateUpdate(stop_reason="end_turn"),
                )
            )
            return

        # Full turn: tool call upsert + chunk, permission request (command & tool_call),
        # agent-owned terminal, subagent, and streamed agent text.
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2ToolCallSessionUpdate(
                    tool_call_id="tc-read",
                    name="read_file",
                    title="Read README",
                    kind="read",
                    status="in_progress",
                ),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2ToolCallContentChunk(
                    tool_call_id="tc-read",
                    content=V2ToolCallContent(content=V2TextContent(text="line 1\n")),
                ),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2ToolCallContentChunk(
                    tool_call_id="tc-read",
                    content=V2ToolCallContent(content=V2TextContent(text="line 2\n")),
                ),
            )
        )
        perm_tc = await self.conn.request_permission(
            V2RequestPermissionRequest(
                session_id=session_id,
                title="Approve read?",
                subject=V2ToolCallPermissionSubject(
                    tool_call=V2ToolCallUpdate(
                        tool_call_id="tc-read", title="Read README", kind="read"
                    )
                ),
                options=[V2PermissionOption(option_id="allow", name="Allow", kind="allow_once")],
            )
        )
        assert isinstance(perm_tc.outcome, V2SelectedPermissionOutcome)
        assert perm_tc.outcome.option_id == "allow"
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2ToolCallSessionUpdate(tool_call_id="tc-read", status="completed"),
            )
        )

        # Agent-owned terminal + command permission
        perm_cmd = await self.conn.request_permission(
            V2RequestPermissionRequest(
                session_id=session_id,
                title="Run pytest?",
                subject=V2CommandPermissionSubject(command="pytest -q", cwd="/work"),
                options=[V2PermissionOption(option_id="run", name="Run", kind="allow_once")],
            )
        )
        assert isinstance(perm_cmd.outcome, V2SelectedPermissionOutcome)
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2TerminalUpdate(terminal_id="term-1", command="pytest -q", cwd="/work"),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2ToolCallSessionUpdate(
                    tool_call_id="tc-term",
                    title="Run tests",
                    kind="execute",
                    status="in_progress",
                    content=[V2TerminalContent(terminal_id="term-1")],
                ),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2TerminalOutputChunk.from_bytes("term-1", b"2 passed\n"),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2TerminalUpdate(
                    terminal_id="term-1",
                    exit_status=V2TerminalExitStatus(exit_code=0),
                ),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2ToolCallSessionUpdate(tool_call_id="tc-term", status="completed"),
            )
        )

        # Subagent folded into parent tool call
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2ToolCallSessionUpdate(
                    tool_call_id="tc-sub",
                    title="Helper",
                    status="in_progress",
                    content=[V2SessionReference(session_id="child-s1")],
                ),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2SubagentUpdate(session_id="child-s1", title="Subagent summary"),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id="child-s1",
                update=V2AgentMessageChunk(
                    message_id="child-m1",
                    content=V2TextContent(text="All checks green."),
                ),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2ToolCallSessionUpdate(tool_call_id="tc-sub", status="completed"),
            )
        )

        # Final streamed assistant message + idle
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2AgentMessageChunk(
                    message_id="a1",
                    content=V2TextContent(text=f"Done: {text}"),
                ),
            )
        )
        await self.conn.session_update(
            V2UpdateNotification(
                session_id=session_id,
                update=V2IdleStateUpdate(
                    stop_reason="end_turn",
                    usage=V2Usage(input_tokens=40, output_tokens=10, total_tokens=50),
                ),
            )
        )

    async def cancel(self, params: V2CancelNotification) -> None:
        if ev := self.cancel_events.get(params.session_id):
            ev.set()


class RecordingV1Client(V1Client):
    """Real aclientp v1 Client that records updates, permissions, and elicitations."""

    def __init__(self) -> None:
        self.updates: list[V1SessionNotification] = []
        self.permissions: list[V1RequestPermissionRequest] = []
        self.elicitations: list[V1ElicitationRequest] = []
        self.chunk_event = asyncio.Event()

    async def session_update(self, params: V1SessionNotification) -> None:
        self.updates.append(params)
        if isinstance(params.update, V1AgentMessageChunk):
            self.chunk_event.set()

    async def request_permission(
        self, params: V1RequestPermissionRequest
    ) -> V1RequestPermissionResponse:
        self.permissions.append(params)
        return V1RequestPermissionResponse.allowed(params.options[0].option_id)

    async def elicitation(self, params: V1ElicitationRequest) -> V1ElicitationResponse:
        self.elicitations.append(params)
        return V1ElicitationResponse.accept({"token": "secret-123"})


async def test_e2e_v1_client_drives_v2_only_routed_agent_connection() -> None:
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()

    agents: list[FullV2Agent] = []

    def make_agent(conn: V2AgentSideConnection) -> FullV2Agent:
        agent = FullV2Agent(conn)
        agents.append(agent)
        return agent

    routed = RoutedAgentConnection(to_client_writer, to_agent_reader, v2=make_agent)
    client = RecordingV1Client()
    client_conn = V1ClientSideConnection(client, to_agent_writer, to_client_reader)
    try:
        # 1. initialize
        init = await asyncio.wait_for(
            client_conn.initialize(
                V1InitializeRequest(
                    protocol_version=1,
                    client_info=V1Implementation(name="v1-client", version="1.0.0"),
                    client_capabilities=V1ClientCapabilities(
                        elicitation=V1ElicitationCapabilities(form=V1ElicitationFormCapabilities())
                    ),
                )
            ),
            TIMEOUT,
        )
        assert init.protocol_version == 1
        assert init.agent_info is not None
        assert init.agent_info.name == "full-v2-agent"
        assert init.agent_capabilities is not None
        assert init.agent_capabilities.load_session is True
        assert init.agent_capabilities.prompt_capabilities is not None
        assert init.agent_capabilities.prompt_capabilities.image is True
        assert init.agent_capabilities.mcp_capabilities is not None
        assert init.agent_capabilities.mcp_capabilities.http is True
        assert init.agent_capabilities.mcp_capabilities.acp is True
        assert init.agent_capabilities.session_capabilities is not None
        assert init.agent_capabilities.session_capabilities.list is not None
        assert init.agent_capabilities.session_capabilities.resume is not None
        assert init.agent_capabilities.session_capabilities.close is not None
        assert init.agent_capabilities.session_capabilities.fork is not None
        assert routed.protocol_version == 1
        assert routed.v2_side is not None
        assert routed.v1_side is None

        # 2. new_session (with synthesized modes + stdio mcpServer + available_commands_update)
        session = await asyncio.wait_for(
            client_conn.new_session(
                V1NewSessionRequest(
                    cwd="/work",
                    mcp_servers=[
                        V1StdioMcpServer(name="tools", command="/bin/tools", args=[], env=[])
                    ],
                )
            ),
            TIMEOUT,
        )
        assert session.session_id == "sess-1"
        assert session.modes is not None
        assert session.modes.current_mode_id == "code"
        assert [m.id for m in session.modes.available_modes] == ["code", "plan"]
        assert session.config_options is not None
        assert [o.id for o in session.config_options] == ["mode", "verbose"]
        assert agents[0].received_new[0].mcp_servers is not None
        assert len(agents[0].received_new[0].mcp_servers) == 1
        assert agents[0].received_new[0].mcp_servers[0].type == "stdio"

        # Wait briefly for the post-response available_commands_update notification
        for _ in range(20):
            if any(isinstance(u.update, V1AvailableCommandsUpdate) for u in client.updates):
                break
            await asyncio.sleep(0.01)
        cmd_updates = [
            u.update for u in client.updates if isinstance(u.update, V1AvailableCommandsUpdate)
        ]
        assert len(cmd_updates) == 1
        assert cmd_updates[0].available_commands[0].name == "test"

        # 3. prompt with tool calls, chunks, permissions, terminal, subagent, streamed text
        client.updates.clear()
        prompt_resp = await asyncio.wait_for(
            client_conn.prompt(
                V1PromptRequest(
                    session_id=session.session_id,
                    prompt=[V1TextContentBlock(text="hello")],
                )
            ),
            TIMEOUT,
        )
        assert prompt_resp.stop_reason == "end_turn"
        assert prompt_resp.usage is not None
        assert prompt_resp.usage.input_tokens == 40
        assert prompt_resp.usage.output_tokens == 10
        assert prompt_resp.usage.total_tokens == 50

        # Tool call lifecycle: tc-read started as tool_call, updated with accumulated chunks
        tc_starts = [u.update for u in client.updates if isinstance(u.update, V1ToolCallStart)]
        assert {t.tool_call_id for t in tc_starts} == {"tc-read", "tc-term", "tc-sub"}

        read_updates = [
            u.update
            for u in client.updates
            if isinstance(u.update, V1ToolCallProgress) and u.update.tool_call_id == "tc-read"
        ]
        # Second content chunk carries both lines (full accumulated content)
        chunk_contents = [u.content for u in read_updates if u.content is not None]
        assert len(chunk_contents) == 2
        assert len(chunk_contents[1]) == 2
        assert isinstance(chunk_contents[1][0], V1ContentToolCallContent)
        assert isinstance(chunk_contents[1][1], V1ContentToolCallContent)
        assert isinstance(chunk_contents[1][0].content, V1TextContentBlock)
        assert isinstance(chunk_contents[1][1].content, V1TextContentBlock)
        assert chunk_contents[1][0].content.text == "line 1\n"
        assert chunk_contents[1][1].content.text == "line 2\n"

        # Terminal updates rendered as text on tc-term
        term_updates = [
            u.update
            for u in client.updates
            if isinstance(u.update, V1ToolCallProgress)
            and u.update.tool_call_id == "tc-term"
            and u.update.content is not None
        ]
        assert term_updates
        last_term_block = term_updates[-1].content[-1]
        assert isinstance(last_term_block, V1ContentToolCallContent)
        assert isinstance(last_term_block.content, V1TextContentBlock)
        assert "$ pytest -q" in last_term_block.content.text
        assert "2 passed" in last_term_block.content.text
        assert "[exit code: 0]" in last_term_block.content.text

        # Subagent folded into tc-sub (title + text content), no child-s1 notifications leaked
        assert all(u.session_id == "sess-1" for u in client.updates)
        sub_updates = [
            u.update
            for u in client.updates
            if isinstance(u.update, V1ToolCallProgress) and u.update.tool_call_id == "tc-sub"
        ]
        assert any(u.title == "Subagent summary" for u in sub_updates)
        assert any(
            u.content
            and isinstance(u.content[0], V1ContentToolCallContent)
            and isinstance(u.content[0].content, V1TextContentBlock)
            and u.content[0].content.text == "All checks green."
            for u in sub_updates
        )

        # Both tool_call and command permission requests reached the v1 client
        assert len(client.permissions) == 2
        assert client.permissions[0].tool_call.tool_call_id == "tc-read"
        assert client.permissions[1].tool_call.kind == "execute"
        assert client.permissions[1].tool_call.title == "pytest -q"

        # Streamed assistant text
        agent_chunks = [
            u.update for u in client.updates if isinstance(u.update, V1AgentMessageChunk)
        ]
        assert any(
            isinstance(c.content, V1TextContentBlock) and c.content.text == "Done: hello"
            for c in agent_chunks
        )

        # 4. Elicitation round-trip
        client.updates.clear()
        elicit_resp = await asyncio.wait_for(
            client_conn.prompt(
                V1PromptRequest(
                    session_id=session.session_id,
                    prompt=[V1TextContentBlock(text="ELICIT")],
                )
            ),
            TIMEOUT,
        )
        assert elicit_resp.stop_reason == "end_turn"
        assert len(client.elicitations) == 1
        assert any(
            isinstance(u.update, V1AgentMessageChunk)
            and isinstance(u.update.content, V1TextContentBlock)
            and u.update.content.text == "token=secret-123"
            for u in client.updates
        )

        # 5. set_mode -> v2 set_config_option + current_mode_update
        client.updates.clear()
        await asyncio.wait_for(
            client_conn.set_session_mode(
                V1SetSessionModeRequest(session_id=session.session_id, mode_id="plan")
            ),
            TIMEOUT,
        )
        assert agents[0].mode == "plan"
        assert any(
            isinstance(u.update, V1CurrentModeUpdate) and u.update.current_mode_id == "plan"
            for u in client.updates
        )
        assert any(isinstance(u.update, V1ConfigOptionUpdate) for u in client.updates)

        # set_session_config_option directly
        cfg_resp = await asyncio.wait_for(
            client_conn.set_session_config_option(
                V1SetConfigOptionRequest(
                    session_id=session.session_id,
                    config_id="mode",
                    value="code",
                )
            ),
            TIMEOUT,
        )
        assert any(o.id == "mode" and o.current_value == "code" for o in cfg_resp.config_options)

        # 6. load_session with replay
        client.updates.clear()
        load_resp = await asyncio.wait_for(
            client_conn.load_session(
                V1LoadSessionRequest(session_id=session.session_id, cwd="/work")
            ),
            TIMEOUT,
        )
        assert load_resp.modes is not None
        assert load_resp.modes.current_mode_id == "code"
        assert isinstance(agents[0].received_resumes[-1].replay_from, V2ReplayFromStart)
        replayed_texts = [
            u.update.content.text
            for u in client.updates
            if hasattr(u.update, "content") and isinstance(u.update.content, V1TextContentBlock)
        ]
        assert replayed_texts == ["earlier question", "earlier answer"]

        # 7. cancel
        client.updates.clear()
        client.chunk_event.clear()
        prompt_task = asyncio.create_task(
            client_conn.prompt(
                V1PromptRequest(
                    session_id=session.session_id,
                    prompt=[V1TextContentBlock(text="WAIT_CANCEL")],
                )
            )
        )
        await asyncio.wait_for(client.chunk_event.wait(), TIMEOUT)
        await client_conn.cancel(V1CancelNotification(session_id=session.session_id))
        cancelled_resp = await asyncio.wait_for(prompt_task, TIMEOUT)
        assert cancelled_resp.stop_reason == "cancelled"

        # 8. list_sessions & close_session
        listed = await asyncio.wait_for(client_conn.list_sessions(V1ListSessionsRequest()), TIMEOUT)
        assert [s.session_id for s in listed.sessions] == ["sess-1"]
        await asyncio.wait_for(
            client_conn.close_session(V1CloseSessionRequest(session_id=session.session_id)), TIMEOUT
        )
        listed_after = await asyncio.wait_for(
            client_conn.list_sessions(V1ListSessionsRequest()), TIMEOUT
        )
        assert listed_after.sessions == []
    finally:
        await client_conn.close()
        await routed.close()


async def test_wrap_v1_client_direct_serves_v1_and_passes_through_v2() -> None:
    # 1. v1 client via wrap_v1_client around V2AgentSideConnection
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent_conn = V2AgentSideConnection(
        FullV2Agent, *wrap_v1_client(to_client_writer, to_agent_reader)
    )
    v1_client = RecordingV1Client()
    v1_conn = V1ClientSideConnection(v1_client, to_agent_writer, to_client_reader)
    try:
        init = await asyncio.wait_for(
            v1_conn.initialize(
                V1InitializeRequest(
                    protocol_version=1,
                    client_info=V1Implementation(name="direct-v1", version="1.0"),
                )
            ),
            TIMEOUT,
        )
        assert init.protocol_version == 1
        assert init.agent_info is not None
        assert init.agent_info.name == "full-v2-agent"
    finally:
        await v1_conn.close()
        await agent_conn.close()

    # 2. v2 client via wrap_v1_client passes straight through
    to_agent_writer2, to_agent_reader2 = _pipe()
    to_client_writer2, to_client_reader2 = _pipe()
    agent_conn2 = V2AgentSideConnection(
        FullV2Agent, *wrap_v1_client(to_client_writer2, to_agent_reader2)
    )

    class _NoopV2Client(V2Client):
        pass

    v2_conn = V2ClientSideConnection(_NoopV2Client(), to_agent_writer2, to_client_reader2)
    try:
        init2 = await asyncio.wait_for(
            v2_conn.initialize(
                V2InitializeRequest(
                    protocol_version=2,
                    info=V2Implementation(name="direct-v2", version="1.0"),
                )
            ),
            TIMEOUT,
        )
        assert init2.protocol_version == 2
        assert init2.info.name == "full-v2-agent"
        sess2 = await asyncio.wait_for(
            v2_conn.new_session(V2NewSessionRequest(cwd="/work")), TIMEOUT
        )
        assert sess2.session_id == "sess-1"
    finally:
        await v2_conn.close()
        await agent_conn2.close()


async def test_routed_with_explicit_v1_agent_keeps_v1_path_unchanged() -> None:
    writer, reader, peer = make_streams()
    routed = RoutedAgentConnection(writer, reader, v1=V1TestAgent(), v2=FullV2Agent)
    try:
        await peer.send({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": 1, "clientCapabilities": {}},
        })
        reply = await asyncio.wait_for(peer.receive(), TIMEOUT)
        assert reply["result"]["protocolVersion"] == 1
        assert reply["result"]["agentInfo"]["name"] == "test-agent"
        assert routed.v1_side is not None
        assert routed.v2_side is None
    finally:
        await routed.close()


async def test_wrap_v1_client_handles_split_chunks_and_eof_trailing_frame() -> None:
    writer, reader, peer = make_streams()
    wrapped_writer, wrapped_reader = wrap_v1_client(writer, reader)

    # Send a v1 initialize split across arbitrary byte boundaries
    init_bytes = _encode({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": 1, "clientInfo": {"name": "split", "version": "1.0"}},
    })
    await peer.send_raw(init_bytes[:15])
    await peer.send_raw(init_bytes[15:])

    received = await asyncio.wait_for(wrapped_reader.receive(), TIMEOUT)
    parsed = anyenv.load_json(received.decode())
    assert parsed["params"]["protocolVersion"] == 2
    assert parsed["params"]["info"]["name"] == "split"

    # Send response split across two chunks too
    resp_bytes = _encode({
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"protocolVersion": 2, "info": {"name": "a", "version": "1"}},
    })
    await wrapped_writer.send(resp_bytes[:10])
    await wrapped_writer.send(resp_bytes[10:])
    client_reply = await asyncio.wait_for(peer.receive(), TIMEOUT)
    assert client_reply["result"]["protocolVersion"] == 1

    await wrapped_writer.aclose()
    await wrapped_reader.aclose()


async def test_v1_client_receives_rpc_error_from_v2_agent_prompt() -> None:
    class FailingV2Agent(V2Agent):
        async def initialize(self, params: V2InitializeRequest) -> V2InitializeResponse:
            return V2InitializeResponse(
                protocol_version=2,
                info=V2Implementation(name="failing", version="1.0"),
                capabilities=V2AgentCapabilities(session=V2SessionCapabilities()),
            )

        async def new_session(self, params: V2NewSessionRequest) -> V2NewSessionResponse:
            return V2NewSessionResponse(session_id="s1")

        async def prompt(self, params: V2PromptRequest) -> V2PromptResponse:
            raise RequestError.invalid_params({"details": "bad prompt"})

    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    routed = RoutedAgentConnection(to_client_writer, to_agent_reader, v2=FailingV2Agent())
    client_conn = V1ClientSideConnection(RecordingV1Client(), to_agent_writer, to_client_reader)
    try:
        await asyncio.wait_for(
            client_conn.initialize(V1InitializeRequest(protocol_version=1)), TIMEOUT
        )
        sess = await asyncio.wait_for(
            client_conn.new_session(V1NewSessionRequest(cwd="/work")), TIMEOUT
        )
        with pytest.raises(RequestError) as exc_info:
            await asyncio.wait_for(
                client_conn.prompt(
                    V1PromptRequest(
                        session_id=sess.session_id,
                        prompt=[V1TextContentBlock(text="boom")],
                    )
                ),
                TIMEOUT,
            )
        assert exc_info.value.code == -32602
    finally:
        await client_conn.close()
        await routed.close()


async def test_e2e_routed_v2_agent_delivers_v1_diff_notices_compaction_and_subagents() -> None:
    """End-to-end via RoutedAgentConnection(v2=...) with a real v1 client."""

    class RichV2Agent(V2Agent):
        def __init__(self, conn: V2AgentSideConnection) -> None:
            self.conn = conn
            self._tasks: set[asyncio.Task[None]] = set()

        async def initialize(self, params: V2InitializeRequest) -> V2InitializeResponse:
            return V2InitializeResponse(
                protocol_version=2,
                info=V2Implementation(name="rich-v2", version="1.0"),
                capabilities=V2AgentCapabilities(session=V2SessionCapabilities()),
            )

        async def new_session(self, params: V2NewSessionRequest) -> V2NewSessionResponse:
            return V2NewSessionResponse(session_id="s1")

        async def prompt(self, params: V2PromptRequest) -> V2PromptResponse:
            task = asyncio.create_task(self._run(params.session_id))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return V2PromptResponse(message_id="u1")

        async def _run(self, sid: str) -> None:
            await self.conn.session_update(
                V2UpdateNotification(session_id=sid, update=V2RunningStateUpdate())
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=sid,
                    update=V2Notice(
                        severity="warning",
                        title="Low disk space",
                        description="200MB left",
                    ),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=sid,
                    update=V2CompactionUpdate(compaction_id="cmp-1", status="in_progress"),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=sid,
                    update=V2CompactionUpdate(compaction_id="cmp-1", status="completed"),
                )
            )
            # Edit tool call carrying a multi-hunk git_patch diff
            patch_text = (
                "diff --git a/main.py b/main.py\n"
                "--- a/main.py\n"
                "+++ b/main.py\n"
                "@@ -1,3 +1,3 @@\n"
                " import os\n"
                "-DEBUG = False\n"
                "+DEBUG = True\n"
                " \n"
                "@@ -20,2 +20,2 @@\n"
                "-return 1\n"
                "+return 0\n"
                " # end\n"
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=sid,
                    update=V2ToolCallSessionUpdate(
                        tool_call_id="tc-edit",
                        title="Edit main.py",
                        kind="edit",
                        status="completed",
                        content=[
                            V2Diff(
                                changes=[V2ModifyDiffChange(path="/work/main.py")],
                                patch=V2DiffPatch(format="git_patch", text=patch_text),
                            )
                        ],
                    ),
                )
            )
            # Linked subagent with thinking + child tool call + message
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=sid,
                    update=V2ToolCallSessionUpdate(
                        tool_call_id="tc-sub",
                        title="Helper",
                        status="in_progress",
                        content=[V2SessionReference(session_id="child-1")],
                    ),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id="child-1",
                    update=V2AgentThoughtChunk(
                        message_id="ct-1",
                        content=V2TextContent(text="Planning"),
                    ),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id="child-1",
                    update=V2ToolCallSessionUpdate(
                        tool_call_id="sub-tc", title="Check types", status="in_progress"
                    ),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id="child-1",
                    update=V2ToolCallSessionUpdate(tool_call_id="sub-tc", status="completed"),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id="child-1",
                    update=V2AgentMessageChunk(
                        message_id="cm-1", content=V2TextContent(text="Clean.")
                    ),
                )
            )
            # Unlinked child session announced via subagent_update only
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=sid,
                    update=V2SubagentUpdate(session_id="child-bg", title="Background"),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id="child-bg",
                    update=V2AgentMessageChunk(
                        message_id="bg-m1", content=V2TextContent(text="BG note.")
                    ),
                )
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=sid,
                    update=V2IdleStateUpdate(stop_reason="end_turn"),
                )
            )

    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    routed = RoutedAgentConnection(to_client_writer, to_agent_reader, v2=RichV2Agent)
    client = RecordingV1Client()
    client_conn = V1ClientSideConnection(client, to_agent_writer, to_client_reader)
    try:
        await asyncio.wait_for(
            client_conn.initialize(V1InitializeRequest(protocol_version=1)), TIMEOUT
        )
        sess = await asyncio.wait_for(
            client_conn.new_session(V1NewSessionRequest(cwd="/work")), TIMEOUT
        )
        resp = await asyncio.wait_for(
            client_conn.prompt(
                V1PromptRequest(
                    session_id=sess.session_id,
                    prompt=[V1TextContentBlock(text="go")],
                )
            ),
            TIMEOUT,
        )
        assert resp.stop_reason == "end_turn"
        assert all(u.session_id == "s1" for u in client.updates)

        # Edit tool call arrived with v1 FileEditToolCallContent (type="diff")
        edit_starts = [
            u.update
            for u in client.updates
            if isinstance(u.update, V1ToolCallStart) and u.update.tool_call_id == "tc-edit"
        ]
        assert len(edit_starts) == 1
        assert edit_starts[0].content is not None
        assert len(edit_starts[0].content) == 1
        diff_item = edit_starts[0].content[0]
        assert isinstance(diff_item, V1FileEditToolCallContent)
        assert diff_item.path == "/work/main.py"
        assert diff_item.old_text == "import os\nDEBUG = False\n\n...\nreturn 1\n# end\n"
        assert diff_item.new_text == "import os\nDEBUG = True\n\n...\nreturn 0\n# end\n"

        # Notice, compaction, and unlinked child text arrived as V1AgentMessageChunk
        msg_text = "".join(
            u.update.content.text
            for u in client.updates
            if isinstance(u.update, V1AgentMessageChunk)
            and isinstance(u.update.content, V1TextContentBlock)
        )
        assert "⚠️ Low disk space: 200MB left\n" in msg_text
        assert "Compacting context...\n" in msg_text
        assert "Context compacted.\n" in msg_text
        assert "BG note." in msg_text

        # Linked subagent folded thinking + tool call + message into single text item on tc-sub
        sub_updates = [
            u.update
            for u in client.updates
            if isinstance(u.update, V1ToolCallProgress)
            and u.update.tool_call_id == "tc-sub"
            and u.update.content is not None
        ]
        assert sub_updates
        last_sub = sub_updates[-1].content
        assert last_sub is not None
        assert len(last_sub) == 1
        assert isinstance(last_sub[0], V1ContentToolCallContent)
        assert isinstance(last_sub[0].content, V1TextContentBlock)
        assert last_sub[0].content.text == ("💭 Planning\n🔧 Check types\n✅ Check types\nClean.")
    finally:
        await client_conn.close()
        await routed.close()


# --- user messages: a v1 client shows its own prompts itself ------------------------


def _user_message(session_id: str, text: str, message_id: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": session_id,
            "update": {
                "sessionUpdate": "user_message",
                "messageId": message_id,
                "content": [{"type": "text", "text": text}],
            },
        },
    }


def _send_prompt(bridge: _V1AdapterBridge, req_id: int, text: str) -> None:
    msg = _v1_prompt(req_id, text)
    bridge.handle_incoming(msg, _encode(msg))


def _ack(bridge: _V1AdapterBridge, req_id: int, message_id: str) -> list[dict[str, Any]]:
    msg = {"jsonrpc": "2.0", "id": req_id, "result": {"messageId": message_id}}
    return _decode(bridge.handle_outgoing(msg, _encode(msg)))


def _out(bridge: _V1AdapterBridge, msg: dict[str, Any]) -> list[dict[str, Any]]:
    return _decode(bridge.handle_outgoing(msg, _encode(msg)))


def _update(kind: str, **fields: Any) -> dict[str, Any]:
    params = {"sessionId": "s1", "update": {"sessionUpdate": kind, **fields}}
    return {"jsonrpc": "2.0", "method": "session/update", "params": params}


def _chunk(kind: str, text: str, message_id: str) -> dict[str, Any]:
    return _update(kind, messageId=message_id, content={"type": "text", "text": text})


def _texts(frames: list[dict[str, Any]]) -> list[tuple[str, str]]:
    updates = [frame["params"]["update"] for frame in frames]
    return [(u["sessionUpdate"], u["content"]["text"]) for u in updates]


def _v1_bridge() -> _V1AdapterBridge:
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)
    return bridge


def test_the_echo_of_an_own_prompt_is_dropped_but_a_load_replay_keeps_it() -> None:
    """A v2 agent echoes each inserted prompt; v1 clients show their own prompts."""
    bridge = _v1_bridge()
    _send_prompt(bridge, 49, "my prompt")
    assert _out(bridge, _user_message("s1", "my prompt", "m1")) == []
    assert _ack(bridge, 49, "m1") == []
    assert _out(bridge, _user_message("s1", "my prompt", "m1")) == []  # Sent again

    load = {
        "jsonrpc": "2.0",
        "id": 50,
        "method": "session/load",
        "params": {"sessionId": "s1", "cwd": "/w", "mcpServers": []},
    }
    to_agent, _ = bridge.handle_incoming(load, _encode(load))
    assert _decode(to_agent)[0]["method"] == "session/resume"
    replayed = _out(bridge, _user_message("s1", "my prompt", "m1"))
    assert _texts(replayed) == [("user_message_chunk", "my prompt")]
    _out(bridge, {"jsonrpc": "2.0", "id": 50, "result": {}})
    _send_prompt(bridge, 51, "next prompt")
    assert _out(bridge, _user_message("s1", "next prompt", "m2")) == []


def test_a_failed_load_ends_the_replay_window() -> None:
    bridge = _v1_bridge()
    load = {
        "jsonrpc": "2.0",
        "id": 51,
        "method": "session/load",
        "params": {"sessionId": "s1", "cwd": "/w", "mcpServers": []},
    }
    bridge.handle_incoming(load, _encode(load))
    _out(bridge, {"jsonrpc": "2.0", "id": 51, "error": {"code": -32002, "message": "not found"}})
    _send_prompt(bridge, 52, "my prompt")
    assert _out(bridge, _user_message("s1", "my prompt", "m1")) == []


def test_user_messages_of_others_reach_the_client() -> None:
    bridge = _v1_bridge()
    shown = _out(bridge, _user_message("s1", "from another client", "m1"))
    assert _texts(shown) == [("user_message_chunk", "from another client")]
    assert shown[0]["params"]["update"]["messageId"] == "m1"
    chunks = [_out(bridge, _chunk("user_message_chunk", t, "m2")) for t in ("one ", "two")]
    assert [_texts(c) for c in chunks] == [
        [("user_message_chunk", "one ")],
        [("user_message_chunk", "two")],
    ]


def test_an_echo_after_the_response_is_dropped() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "hi")
    _ack(bridge, 60, "m1")
    assert _out(bridge, _user_message("s1", "rewritten", "m1")) == []


def test_an_echo_in_chunks_is_dropped() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "hello there")
    for part in ("hello ", "there"):
        assert _out(bridge, _chunk("user_message_chunk", part, "m1")) == []
    assert _ack(bridge, 60, "m1") == []


def test_a_message_of_another_client_shows_while_an_own_prompt_is_queued() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "mine")
    assert _out(bridge, _user_message("s1", "theirs", "m1")) == []  # Maybe a rewritten "mine"
    assert _out(bridge, _state("running")) == []
    frames = _out(bridge, _chunk("agent_message_chunk", "answer", "a1"))
    assert _texts(frames) == [("user_message_chunk", "theirs"), ("agent_message_chunk", "answer")]
    assert _out(bridge, _state("idle", stopReason="end_turn")) == []
    assert _out(bridge, _user_message("s1", "mine", "m2")) == []
    assert _ack(bridge, 60, "m2") == []


def test_the_response_settles_whose_the_message_before_was() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "mine")
    assert _out(bridge, _user_message("s1", "theirs", "m1")) == []
    assert _out(bridge, _user_message("s1", "mine", "m2")) == []
    assert _texts(_ack(bridge, 60, "m2")) == [("user_message_chunk", "theirs")]


def test_a_prompt_the_agent_rewrote_is_recognized_by_its_response() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "/fix")
    assert _out(bridge, _user_message("s1", "Fix the bug", "m1")) == []
    assert _out(bridge, _state("running")) == []
    assert _ack(bridge, 60, "m1") == []
    frames = _out(bridge, _chunk("agent_message_chunk", "ok", "a1"))
    assert _texts(frames) == [("agent_message_chunk", "ok")]


def test_a_cancelled_prompt_releases_the_message_held_back_for_it() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "mine")
    assert _out(bridge, _user_message("s1", "theirs", "m1")) == []
    error = {"jsonrpc": "2.0", "id": 60, "error": {"code": -32800, "message": "cancelled"}}
    shown, answer = _out(bridge, error)
    assert _texts([shown]) == [("user_message_chunk", "theirs")]
    assert answer["result"] == {"stopReason": "cancelled"}


def _cancel_request(bridge: _V1AdapterBridge, req_id: int) -> list[dict[str, Any]]:
    params = {"requestId": req_id}
    msg = {"jsonrpc": "2.0", "method": "$/cancel_request", "params": params}
    to_agent, to_client = bridge.handle_incoming(msg, _encode(msg))
    assert to_client == []
    return _decode(to_agent)


SESSION_CANCEL = {"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": "s1"}}


def test_cancelling_the_request_of_an_accepted_prompt_cancels_the_turn() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "first")
    _ack(bridge, 60, "m1")
    _send_prompt(bridge, 61, "steered")
    _ack(bridge, 61, "m2")
    assert _cancel_request(bridge, 60) == []  # The other prompt is part of the turn
    assert _cancel_request(bridge, 61) == [SESSION_CANCEL]
    answers = _out(bridge, _state("idle", stopReason="cancelled"))
    assert [answer["result"]["stopReason"] for answer in answers] == ["cancelled"] * 2


def test_cancelling_the_request_of_a_prompt_not_accepted_yet_is_passed_on() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "running")
    _ack(bridge, 60, "m1")
    _send_prompt(bridge, 61, "queued")
    [passed_on] = _cancel_request(bridge, 61)
    assert passed_on["method"] == "$/cancel_request"
    assert _cancel_request(bridge, 60) == [SESSION_CANCEL]

    alone = _v1_bridge()  # What runs can be the turn of another client
    _send_prompt(alone, 60, "queued")
    assert [frame["method"] for frame in _cancel_request(alone, 60)] == ["$/cancel_request"]


async def test_cancelling_the_prompt_call_of_a_v1_client_stops_the_turn() -> None:
    agents: list[FullV2Agent] = []

    def create_agent(conn: V2AgentSideConnection) -> FullV2Agent:
        agents.append(FullV2Agent(conn))
        return agents[0]

    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    routed = RoutedAgentConnection(to_client_writer, to_agent_reader, v2=create_agent)
    client = RecordingV1Client()
    conn = V1ClientSideConnection(client, to_agent_writer, to_client_reader)
    try:
        async with asyncio.timeout(TIMEOUT):
            await conn.initialize(V1InitializeRequest(protocol_version=1))
            session_id = (await conn.new_session(V1NewSessionRequest(cwd="/work"))).session_id
            block = V1TextContentBlock(text="WAIT_CANCEL")
            prompt = V1PromptRequest(session_id=session_id, prompt=[block])
            call = asyncio.create_task(conn.prompt(prompt))
            await client.chunk_event.wait()
            call.cancel()
            await agents[0].cancel_events[session_id].wait()
    finally:
        await conn.close()
        await routed.close()


def test_the_same_text_from_two_clients_shows_once() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "go")
    assert _out(bridge, _user_message("s1", "go", "theirs")) == []
    assert _out(bridge, _state("running")) == []
    _out(bridge, _chunk("agent_message_chunk", "ok", "a1"))
    assert _out(bridge, _state("idle", stopReason="end_turn")) == []
    assert _out(bridge, _user_message("s1", "go", "mine")) == []
    [shown] = _ack(bridge, 60, "mine")  # And the prompt is not answered with their turn's end
    assert shown["params"]["update"]["messageId"] == "theirs"
    assert _out(bridge, _state("running")) == []
    [answer] = _out(bridge, _state("idle", stopReason="end_turn"))
    assert answer == {"jsonrpc": "2.0", "id": 60, "result": {"stopReason": "end_turn"}}


@pytest.mark.parametrize("text", ["/fix", "Fix the bug"])
def test_a_queued_prompt_is_not_answered_with_the_end_of_the_turn_before(text: str) -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, text)
    _out(bridge, _state("running"))
    _out(bridge, _state("idle", stopReason="end_turn"))
    assert _out(bridge, _user_message("s1", "Fix the bug", "m1")) == []
    assert _ack(bridge, 60, "m1") == []
    _out(bridge, _state("running"))
    assert [f["id"] for f in _out(bridge, _state("idle", stopReason="end_turn"))] == [60]


def test_a_steer_acknowledged_after_the_turn_it_went_into_is_answered() -> None:
    bridge = _v1_bridge()
    _out(bridge, _state("running"))
    _send_prompt(bridge, 60, "steer")
    assert _out(bridge, _user_message("s1", "steer", "m1")) == []
    assert _out(bridge, _state("idle", stopReason="end_turn")) == []
    answer = {"jsonrpc": "2.0", "id": 60, "result": {"stopReason": "end_turn"}}
    assert _ack(bridge, 60, "m1") == [answer]


def test_a_message_that_starts_like_the_own_prompt_is_not_lost() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "Please fix the bug")
    for part in ("Please ", "delete the cache"):
        assert _out(bridge, _chunk("user_message_chunk", part, "m1")) == []
    frames = _out(bridge, _chunk("agent_message_chunk", "ok", "a1"))
    assert "".join(text for kind, text in _texts(frames) if kind == "user_message_chunk") == (
        "Please delete the cache"
    )
    assert _out(bridge, _user_message("s1", "Please fix the bug", "m2")) == []


def test_an_own_echo_waits_for_its_response_past_agent_output() -> None:
    """A steer: the running turn may say something between the echo and the response."""
    bridge = _v1_bridge()
    _out(bridge, _state("running"))
    _send_prompt(bridge, 60, "mine")
    assert _out(bridge, _update("user_message", messageId="m1")) == []  # Content follows
    assert _out(bridge, _user_message("s1", "mine", "m1")) == []
    frames = _out(bridge, _chunk("agent_message_chunk", "ok", "a1"))
    assert _texts(frames) == [("agent_message_chunk", "ok")]
    assert _ack(bridge, 60, "m1") == []


def test_other_images_are_not_the_own_prompt() -> None:
    bridge = _v1_bridge()
    image = {"type": "image", "mimeType": "image/png", "data": "bWluZQ=="}
    msg = _v1_prompt(60, "")
    msg["params"]["prompt"] = [image]
    bridge.handle_incoming(msg, _encode(msg))
    other = _update("user_message", messageId="m1", content=[{**image, "data": "dGhlaXJz"}])
    assert _out(bridge, other) == []
    frames = _out(bridge, _chunk("agent_message_chunk", "ok", "a1"))
    assert [f["params"]["update"]["sessionUpdate"] for f in frames] == [
        "user_message_chunk",
        "agent_message_chunk",
    ]


def test_a_message_held_back_past_several_updates_is_sent_once() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "mine")
    _send_prompt(bridge, 61, "mine too")
    assert _out(bridge, _update("user_message", messageId="m1", content=[])) == []
    assert _out(bridge, _chunk("user_message_chunk", "theirs", "m1")) == []
    frames = _out(bridge, _chunk("agent_message_chunk", "ok", "a1"))
    assert _texts(frames) == [("user_message_chunk", "theirs"), ("agent_message_chunk", "ok")]


def test_the_own_echo_before_the_same_text_of_another_client_is_not_shown() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "go")
    for mid in ("mine", "theirs"):
        assert _out(bridge, _user_message("s1", "go", mid)) == []
    assert len(_out(bridge, _chunk("agent_message_chunk", "ok", "a1"))) == 1
    [shown] = _ack(bridge, 60, "mine")
    assert shown["params"]["update"]["messageId"] == "theirs"


def test_a_rewritten_prompt_is_not_shown_for_updates_that_are_no_output() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "/fix")
    assert _out(bridge, _user_message("s1", "Fix the bug", "m1")) == []
    info = _out(bridge, _update("session_info_update", title="Fix"))
    assert [f["params"]["update"]["sessionUpdate"] for f in info] == ["session_info_update"]
    _out(bridge, _state("running"))
    assert _out(bridge, _state("idle", stopReason="end_turn")) == []
    assert _out(bridge, _user_message("s1", "Fix the bug", "m1")) == []  # Sent again
    answer = {"jsonrpc": "2.0", "id": 60, "result": {"stopReason": "end_turn"}}
    assert _ack(bridge, 60, "m1") == [answer]


def test_a_child_sessions_idle_releases_nothing() -> None:
    bridge = _v1_bridge()
    child = _update("subagent_update", sessionId="sub1", title="Sub", state="running")
    _out(bridge, child)
    _send_prompt(bridge, 60, "/fix")
    assert _out(bridge, _user_message("s1", "Fix the bug", "m1")) == []
    idle = _state("idle")
    idle["params"]["sessionId"] = "sub1"
    assert _out(bridge, idle) == []
    assert _ack(bridge, 60, "m1") == []
    assert "sub1" not in bridge.sessions


def test_a_failed_load_keeps_the_messages_held_back() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "mine")
    assert _out(bridge, _user_message("s1", "theirs", "m1")) == []
    load = {
        "jsonrpc": "2.0",
        "id": 50,
        "method": "session/load",
        "params": {"sessionId": "s1", "cwd": "/w", "mcpServers": []},
    }
    bridge.handle_incoming(load, _encode(load))
    _out(bridge, {"jsonrpc": "2.0", "id": 50, "error": {"code": -32002, "message": "no"}})
    assert _texts(_ack(bridge, 60, "m2")) == [("user_message_chunk", "theirs")]


def test_a_permission_request_comes_after_the_message_that_led_to_it() -> None:
    bridge = _v1_bridge()
    _send_prompt(bridge, 60, "mine")
    assert _out(bridge, _user_message("s1", "delete it", "m1")) == []
    request = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "session/request_permission",
        "params": {"sessionId": "s1", "title": "Delete", "options": []},
    }
    assert [f["method"] for f in _out(bridge, request)] == [
        "session/update",
        "session/request_permission",
    ]


def test_a_load_replays_the_messages_of_others_seen_live() -> None:
    bridge = _v1_bridge()
    assert _out(bridge, _user_message("s1", "theirs", "m1"))
    load = {
        "jsonrpc": "2.0",
        "id": 50,
        "method": "session/load",
        "params": {"sessionId": "s1", "cwd": "/w", "mcpServers": []},
    }
    bridge.handle_incoming(load, _encode(load))
    replayed = _out(bridge, _user_message("s1", "theirs", "m1"))
    assert _texts(replayed) == [("user_message_chunk", "theirs")]


def _update_in(session_id: str, kind: str, **fields: Any) -> dict[str, Any]:
    msg = _update(kind, **fields)
    msg["params"]["sessionId"] = session_id
    return msg


def _say(session_id: str, text: str) -> dict[str, Any]:
    content = {"type": "text", "text": text}
    return _update_in(session_id, "agent_message_chunk", messageId="m", content=content)


def _delegate(tool_call_id: str, child_id: str) -> dict[str, Any]:
    """A tool call of ``s1`` that runs the subagent ``child_id``."""
    content = [{"type": "session", "sessionId": child_id}]
    return _update("tool_call_update", toolCallId=tool_call_id, title="Delegate", content=content)


def _nested_bridge() -> _V1AdapterBridge:
    """``s1`` has the subagent ``child``, which has the subagent ``grandchild``."""
    bridge = _v1_bridge()
    # The inner one first: how they belong together shows only after the second update
    for parent, child in (("child", "grandchild"), ("s1", "child")):
        assert _out(bridge, _update_in(parent, "subagent_update", sessionId=child)) == []
    return bridge


def test_a_nested_subagent_without_tool_call_writes_into_the_visible_session() -> None:
    [frame] = _out(_nested_bridge(), _say("grandchild", "hello"))
    assert frame["params"]["sessionId"] == "s1"
    assert _texts([frame]) == [("agent_message_chunk", "hello")]


def test_a_nested_subagent_writes_into_the_tool_call_of_the_outer_one() -> None:
    bridge = _nested_bridge()
    _out(bridge, _delegate("t1", "child"))
    frames = []
    for session_id, text in (
        ("child", "I "),
        ("child", "delegate."),
        ("grandchild", "I "),
        ("grandchild", "search."),
        ("child", "Done."),
    ):
        [frame] = _out(bridge, _say(session_id, text))
        assert frame["params"]["sessionId"] == "s1"
        assert frame["params"]["update"]["toolCallId"] == "t1"
        frames.append(frame)
    [content] = frames[-1]["params"]["update"]["content"]
    assert content["content"]["text"] == "I delegate.\nI search.\nDone."


def test_a_permission_request_of_a_nested_subagent_arrives_in_the_visible_session() -> None:
    bridge = _nested_bridge()
    _send_prompt(bridge, 60, "mine")
    assert _out(bridge, _user_message("s1", "theirs", "m1")) == []
    request = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "session/request_permission",
        "params": {"sessionId": "grandchild", "title": "Delete", "options": []},
    }
    message, permission = _out(bridge, request)
    assert _texts([message]) == [("user_message_chunk", "theirs")]
    assert permission["method"] == "session/request_permission"
    assert permission["params"]["sessionId"] == "s1"


def test_closing_a_session_forgets_nested_subagents() -> None:
    bridge = _nested_bridge()
    close = {
        "jsonrpc": "2.0",
        "id": 70,
        "method": "session/close",
        "params": {"sessionId": "s1"},
    }
    bridge.handle_incoming(close, _encode(close))
    _out(bridge, {"jsonrpc": "2.0", "id": 70, "result": {}})
    assert bridge.child_sessions == {}


def test_subagents_that_are_each_others_parent_send_nothing() -> None:
    bridge = _v1_bridge()
    for parent, child in (("a", "b"), ("b", "a")):
        assert _out(bridge, _update_in(parent, "subagent_update", sessionId=child)) == []
    assert _out(bridge, _say("a", "hello")) == []


def test_a_second_load_replays_the_same_as_the_first() -> None:
    bridge = _v1_bridge()
    output = base64.b64encode(b"a.py").decode()
    terminal = [{"type": "terminal", "terminalId": "term"}]
    history = [
        _update("tool_call_update", toolCallId="t0", title="List", content=terminal),
        _update("terminal_output_chunk", terminalId="term", data=output),
        _update("subagent_update", sessionId="child", title="Helper"),
        _update_in("child", "subagent_update", sessionId="grandchild"),
        _delegate("t1", "child"),
        _say("child", "I delegate."),
        _update_in("child", "tool_call_update", toolCallId="c1", title="Ask", status="completed"),
        _say("grandchild", "I search."),
        _update("compaction_update", compactionId="k1", status="completed"),
        _update("replay_complete"),
    ]
    replays = []
    for req_id in (1, 2):
        load = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/load",
            "params": {"sessionId": "s1", "cwd": "/w", "mcpServers": []},
        }
        bridge.handle_incoming(load, _encode(load))
        replays.append([frame for msg in history for frame in _out(bridge, msg)])
        _out(bridge, {"jsonrpc": "2.0", "id": req_id, "result": {}})
    first, second = replays
    assert [f["params"]["update"]["sessionUpdate"] for f in first].count("tool_call") == 2
    assert second == first


def test_a_refused_load_changes_nothing_for_the_running_turn() -> None:
    def chunk(text: str) -> dict[str, Any]:
        data = base64.b64encode(text.encode()).decode()
        return _update("terminal_output_chunk", terminalId="term", data=data)

    bridge = _v1_bridge()
    terminal = [{"type": "terminal", "terminalId": "term"}]
    before = [
        _update("tool_call_update", toolCallId="t0", title="Run tests", content=terminal),
        chunk("one "),
        _update("subagent_update", sessionId="child", title="Helper"),
        _delegate("t1", "child"),
        _say("child", "I look. "),
    ]
    for msg in before:
        _out(bridge, msg)
    load = {
        "jsonrpc": "2.0",
        "id": 50,
        "method": "session/load",
        "params": {"sessionId": "s1", "cwd": "/w", "mcpServers": []},
    }
    bridge.handle_incoming(load, _encode(load))
    refused = {"jsonrpc": "2.0", "id": 50, "error": {"code": -32602, "message": "busy"}}
    assert _out(bridge, refused) == [refused]

    for msg, tool_call_id, text in (
        (chunk("two"), "t0", "one two"),
        (_say("child", "Found it."), "t1", "I look. Found it."),
    ):
        [frame] = _out(bridge, msg)
        update = frame["params"]["update"]
        assert (update["sessionUpdate"], update["toolCallId"]) == ("tool_call_update", tool_call_id)
        [content] = update["content"]
        assert content["content"]["text"] == text


def test_what_arrives_before_a_load_is_refused_is_not_lost() -> None:
    def chunk(text: str) -> dict[str, Any]:
        data = base64.b64encode(text.encode()).decode()
        return _update("terminal_output_chunk", terminalId="term", data=data)

    def texts(frames: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
        updates = [frame["params"]["update"] for frame in frames if "params" in frame]
        return [
            (update["sessionUpdate"], update["toolCallId"], update["content"][0]["content"]["text"])
            for update in updates
        ]

    def bridge_with_a_load() -> _V1AdapterBridge:
        bridge = _v1_bridge()
        terminal = [{"type": "terminal", "terminalId": "term"}]
        for msg in (
            _update("tool_call_update", toolCallId="t0", title="Run tests", content=terminal),
            chunk("one "),
            _update("subagent_update", sessionId="child", title="Helper"),
            _delegate("t1", "child"),
            _say("child", "I look. "),
            _update("subagent_update", sessionId="silent", title="Without a tool call"),
        ):
            _out(bridge, msg)
        params = {"sessionId": "s1", "cwd": "/w", "mcpServers": []}
        load = {"jsonrpc": "2.0", "id": 50, "method": "session/load", "params": params}
        bridge.handle_incoming(load, _encode(load))
        return bridge

    refused = {"jsonrpc": "2.0", "id": 50, "error": {"code": -32602, "message": "busy"}}
    bridge = bridge_with_a_load()
    for msg in (chunk("two "), _say("child", "Still looking. "), _update("replay_complete")):
        _out(bridge, msg)
    assert len(_out(bridge, _say("silent", "Hello."))) == 1  # A message, sent as it comes
    frames = _out(bridge, refused)
    assert texts(frames) == [
        ("tool_call_update", "t0", "one two "),
        ("tool_call_update", "t1", "I look. Still looking. "),
    ]
    assert frames[-1] == refused
    after = [*_out(bridge, chunk("three")), *_out(bridge, _say("child", "Found it."))]
    assert texts(after) == [
        ("tool_call_update", "t0", "one two three"),
        ("tool_call_update", "t1", "I look. Still looking. Found it."),
    ]

    # Refused in the middle of a replay, which has the same text again
    bridge = bridge_with_a_load()
    content = {"type": "text", "text": "Run the tests"}
    _out(bridge, _update("user_message_chunk", messageId="u1", content=content))
    _out(bridge, chunk("one "))
    assert _out(bridge, refused) == [refused]
    assert texts(_out(bridge, chunk("two"))) == [("tool_call_update", "t0", "one two")]


def test_a_subagent_that_asks_before_the_replay_announces_it_is_known() -> None:
    bridge = _nested_bridge()
    load = {
        "jsonrpc": "2.0",
        "id": 50,
        "method": "session/load",
        "params": {"sessionId": "s1", "cwd": "/w", "mcpServers": []},
    }
    bridge.handle_incoming(load, _encode(load))
    request = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "session/request_permission",
        "params": {"sessionId": "grandchild", "title": "Delete", "options": []},
    }
    [permission] = _out(bridge, request)
    assert permission["params"]["sessionId"] == "s1"


def _state(state: str, **extra: Any) -> dict[str, Any]:
    update = {"sessionUpdate": "state_update", "state": state, **extra}
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"sessionId": "s1", "update": update},
    }


def test_turn_that_ends_before_the_prompt_ack_answers_the_v1_prompt() -> None:
    """v2 allows a prompt's work to end before its response; the v1 prompt must not hang."""
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)
    p = _v1_prompt(40, "fails fast")
    bridge.handle_incoming(p, _encode(p))
    running = _state("running")
    assert bridge.handle_outgoing(running, _encode(running)) == []
    idle = _state("idle", stopReason="error", error={"code": -32603, "message": "model down"})
    assert bridge.handle_outgoing(idle, _encode(idle)) == []  # not accepted yet
    ack = {"jsonrpc": "2.0", "id": 40, "result": {"messageId": "m-40"}}
    assert _decode(bridge.handle_outgoing(ack, _encode(ack))) == [
        {"jsonrpc": "2.0", "id": 40, "error": {"code": -32603, "message": "model down"}}
    ]
    assert bridge.handle_outgoing(idle, _encode(idle)) == []  # answered once


def test_running_after_an_early_idle_keeps_the_prompt_held() -> None:
    """A queued prompt whose turn starts before its ack waits for that turn's idle."""
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)
    first = _v1_prompt(41, "first")
    bridge.handle_incoming(first, _encode(first))
    bridge.handle_outgoing({"jsonrpc": "2.0", "id": 41, "result": {"messageId": "m-41"}}, b"")
    second = _v1_prompt(42, "queued")
    bridge.handle_incoming(second, _encode(second))
    for frame in (_state("requires_action"), _state("running")):
        assert bridge.handle_outgoing(frame, _encode(frame)) == []
    idle1 = _state("idle", stopReason="end_turn")
    assert _decode(bridge.handle_outgoing(idle1, _encode(idle1))) == [
        {"jsonrpc": "2.0", "id": 41, "result": {"stopReason": "end_turn"}}
    ]
    running = _state("running")  # the queued prompt's own turn
    assert bridge.handle_outgoing(running, _encode(running)) == []
    ack = {"jsonrpc": "2.0", "id": 42, "result": {"messageId": "m-42"}}
    assert bridge.handle_outgoing(ack, _encode(ack)) == []
    idle2 = _state("idle", stopReason="max_tokens")
    assert _decode(bridge.handle_outgoing(idle2, _encode(idle2))) == [
        {"jsonrpc": "2.0", "id": 42, "result": {"stopReason": "max_tokens"}}
    ]


def test_prompt_cancelled_before_insertion_answers_v1_with_cancelled() -> None:
    """v2 answers an uninserted prompt cancelled by session/cancel with -32800.

    v1 requires the `cancelled` stop reason for a prompt ended by `session/cancel`.
    """
    bridge = _V1AdapterBridge()
    _init_v1_bridge(bridge)
    p = _v1_prompt(43, "held")
    bridge.handle_incoming(p, _encode(p))
    cancel = {"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": "s1"}}
    assert bridge.handle_incoming(cancel, _encode(cancel)) == ([_encode(cancel)], [])
    err = {"jsonrpc": "2.0", "id": 43, "error": {"code": -32800, "message": "Request cancelled"}}
    assert _decode(bridge.handle_outgoing(err, _encode(err))) == [
        {"jsonrpc": "2.0", "id": 43, "result": {"stopReason": "cancelled"}}
    ]


async def test_v1_prompt_answered_when_v2_turn_fails_before_the_prompt_response() -> None:
    class FastFailV2Agent(V2Agent):
        def __init__(self, conn: V2AgentSideConnection) -> None:
            self.conn = conn

        async def initialize(self, params: V2InitializeRequest) -> V2InitializeResponse:
            return V2InitializeResponse(
                protocol_version=2,
                info=V2Implementation(name="fast-fail", version="1.0"),
                capabilities=V2AgentCapabilities(session=V2SessionCapabilities()),
            )

        async def new_session(self, params: V2NewSessionRequest) -> V2NewSessionResponse:
            return V2NewSessionResponse(session_id="s1")

        async def prompt(self, params: V2PromptRequest) -> V2PromptResponse:
            # Inserted, then the work fails before the response is sent (allowed by v2).
            sid = params.session_id
            await self.conn.session_update(
                V2UpdateNotification(session_id=sid, update=V2RunningStateUpdate())
            )
            await self.conn.session_update(
                V2UpdateNotification(
                    session_id=sid, update=V2IdleStateUpdate(stop_reason="end_turn")
                )
            )
            return V2PromptResponse(message_id="u1")

    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    routed = RoutedAgentConnection(to_client_writer, to_agent_reader, v2=FastFailV2Agent)
    client_conn = V1ClientSideConnection(RecordingV1Client(), to_agent_writer, to_client_reader)
    try:
        await asyncio.wait_for(
            client_conn.initialize(V1InitializeRequest(protocol_version=1)), TIMEOUT
        )
        sess = await asyncio.wait_for(
            client_conn.new_session(V1NewSessionRequest(cwd="/work")), TIMEOUT
        )
        resp = await asyncio.wait_for(
            client_conn.prompt(
                V1PromptRequest(session_id=sess.session_id, prompt=[V1TextContentBlock(text="hi")])
            ),
            TIMEOUT,
        )
        assert resp.stop_reason == "end_turn"
    finally:
        await client_conn.close()
        await routed.close()


async def test_wrap_v1_client_throttles_and_truncates_terminal_output() -> None:
    """Rapid terminal_output_chunk bursts are throttled and capped instead of O(n^2) (#17)."""
    from anyio.abc import ByteReceiveStream, ByteSendStream

    class _Sink(ByteSendStream):
        def __init__(self) -> None:
            self.frames: list[dict[str, Any]] = []
            self.total_bytes = 0

        async def send(self, item: bytes) -> None:
            self.total_bytes += len(item)
            self.frames.append(anyenv.load_json(item, return_type=dict))

        async def aclose(self) -> None:
            pass

    class _Source(ByteReceiveStream):
        def __init__(self, *msgs: dict[str, Any]) -> None:
            self.msgs = [_encode(m) for m in msgs]

        async def receive(self, max_bytes: int = 65536) -> bytes:
            return self.msgs.pop(0)

        async def aclose(self) -> None:
            pass

    sink = _Sink()
    init = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": 1}}
    writer, reader = wrap_v1_client(sink, _Source(init))
    try:

        async def send(**m: Any) -> None:
            await writer.send(_encode({"jsonrpc": "2.0", **m}))

        async def update(**u: Any) -> None:
            await send(method="session/update", params={"sessionId": "s", "update": u})

        await reader.receive()
        await send(
            id=0,
            result={
                "protocolVersion": 2,
                "info": {"name": "a", "version": "1"},
                "capabilities": {"session": {}},
            },
        )
        await update(
            sessionUpdate="tool_call_update",
            toolCallId="t",
            title="make",
            content=[{"type": "terminal", "terminalId": "x"}],
        )
        sink.frames.clear()
        sink.total_bytes = 0

        # Send ~512 KiB in 128 chunks of 4 KiB each (used to send 128 frames / ~33 MiB).
        chunk = b"x" * 4090 + b"\n"
        for i in range(128):
            payload = chunk if i < 127 else b"TAIL-MARKER\n"
            await update(
                sessionUpdate="terminal_output_chunk",
                terminalId="x",
                data=base64.b64encode(payload).decode(),
            )

        assert len(sink.frames) <= 4
        assert sink.total_bytes < 512 * 1024

        # Terminal exit immediately flushes the final truncated tail with exit status.
        await update(sessionUpdate="terminal_update", terminalId="x", exitStatus={"exitCode": 0})
        final_text = sink.frames[-1]["params"]["update"]["content"][0]["content"]["text"]
        assert "truncated" in final_text.lower()
        assert "TAIL-MARKER" in final_text
        assert "[exit code: 0]" in final_text
    finally:
        await writer.aclose()


async def test_wrap_v1_client_throttles_and_truncates_subagent_text() -> None:
    """Rapid linked subagent chunks are throttled, capped, and flushed on idle/end (#17)."""
    from anyio.abc import ByteReceiveStream, ByteSendStream

    class _Sink(ByteSendStream):
        def __init__(self) -> None:
            self.frames: list[dict[str, Any]] = []
            self.total_bytes = 0

        async def send(self, item: bytes) -> None:
            self.total_bytes += len(item)
            self.frames.append(anyenv.load_json(item, return_type=dict))

        async def aclose(self) -> None:
            pass

    class _Source(ByteReceiveStream):
        def __init__(self, *msgs: dict[str, Any]) -> None:
            self.msgs = [_encode(m) for m in msgs]

        async def receive(self, max_bytes: int = 65536) -> bytes:
            return self.msgs.pop(0)

        async def aclose(self) -> None:
            pass

    sink = _Sink()
    init = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": 1}}
    writer, reader = wrap_v1_client(sink, _Source(init))
    try:

        async def send(**m: Any) -> None:
            await writer.send(_encode({"jsonrpc": "2.0", **m}))

        async def update(sid: str, **u: Any) -> None:
            await send(method="session/update", params={"sessionId": sid, "update": u})

        await reader.receive()
        await send(
            id=0,
            result={
                "protocolVersion": 2,
                "info": {"name": "a", "version": "1"},
                "capabilities": {"session": {}},
            },
        )
        await update("s", sessionUpdate="subagent_update", sessionId="child", title="Worker")
        await update(
            "s",
            sessionUpdate="tool_call_update",
            toolCallId="t-sub",
            title="Worker",
            content=[{"type": "session", "sessionId": "child"}],
        )
        sink.frames.clear()
        sink.total_bytes = 0

        for i in range(128):
            text = ("y" * 2048) if i < 127 else "SUBAGENT-END"
            await update(
                "child",
                sessionUpdate="agent_message_chunk",
                messageId="m1",
                content={"type": "text", "text": text},
            )

        assert len(sink.frames) <= 4
        assert sink.total_bytes < 512 * 1024

        # Parent tool call completion flushes the latest subagent text with truncation note.
        await update("s", sessionUpdate="tool_call_update", toolCallId="t-sub", status="completed")
        final_upd = sink.frames[-1]["params"]["update"]
        assert final_upd["status"] == "completed"
        final_text = final_upd["content"][0]["content"]["text"]
        assert "truncated" in final_text.lower()
        assert "SUBAGENT-END" in final_text
    finally:
        await writer.aclose()


async def test_wrap_v1_client_flushes_throttled_output_on_timer_and_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Throttled snapshots flush automatically after the interval and on idle (#17)."""
    from anyio.abc import ByteReceiveStream, ByteSendStream

    monkeypatch.setattr("aclientp.v1_adapter.SNAPSHOT_INTERVAL_SECONDS", 0.05)

    class _Sink(ByteSendStream):
        def __init__(self) -> None:
            self.frames: list[dict[str, Any]] = []

        async def send(self, item: bytes) -> None:
            self.frames.append(anyenv.load_json(item, return_type=dict))

        async def aclose(self) -> None:
            pass

    class _Source(ByteReceiveStream):
        def __init__(self, *msgs: dict[str, Any]) -> None:
            self.msgs = [_encode(m) for m in msgs]

        async def receive(self, max_bytes: int = 65536) -> bytes:
            return self.msgs.pop(0)

        async def aclose(self) -> None:
            pass

    sink = _Sink()
    init = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": 1}}
    writer, reader = wrap_v1_client(sink, _Source(init))
    try:

        async def send(**m: Any) -> None:
            await writer.send(_encode({"jsonrpc": "2.0", **m}))

        async def update(**u: Any) -> None:
            await send(method="session/update", params={"sessionId": "s", "update": u})

        await reader.receive()
        await send(
            id=0,
            result={
                "protocolVersion": 2,
                "info": {"name": "a", "version": "1"},
                "capabilities": {"session": {}},
            },
        )
        await update(
            sessionUpdate="tool_call_update",
            toolCallId="t",
            title="run",
            content=[{"type": "terminal", "terminalId": "x"}],
        )
        sink.frames.clear()

        # First chunk emits immediately; second chunk is coalesced and flushed by timer.
        await update(
            sessionUpdate="terminal_output_chunk",
            terminalId="x",
            data=base64.b64encode(b"first\n").decode(),
        )
        await update(
            sessionUpdate="terminal_output_chunk",
            terminalId="x",
            data=base64.b64encode(b"second\n").decode(),
        )
        assert len(sink.frames) == 1
        assert sink.frames[0]["params"]["update"]["content"][0]["content"]["text"] == "first\n"

        async with asyncio.timeout(5):
            while len(sink.frames) < 2:
                await asyncio.sleep(0.01)
        assert (
            sink.frames[1]["params"]["update"]["content"][0]["content"]["text"] == "first\nsecond\n"
        )

        # Third + fourth chunks: fourth is held, then flushed immediately on state_update: idle.
        await asyncio.sleep(0.2)  # the interval, with room for coarse timers
        await update(
            sessionUpdate="terminal_output_chunk",
            terminalId="x",
            data=base64.b64encode(b"third\n").decode(),
        )
        await update(
            sessionUpdate="terminal_output_chunk",
            terminalId="x",
            data=base64.b64encode(b"fourth\n").decode(),
        )
        assert len(sink.frames) == 3
        await update(sessionUpdate="state_update", state="idle", stopReason="end_turn")
        assert len(sink.frames) == 4
        assert (
            sink.frames[3]["params"]["update"]["content"][0]["content"]["text"]
            == "first\nsecond\nthird\nfourth\n"
        )
    finally:
        await writer.aclose()


class _SlowSink:
    """Takes a while to write the second half of a message, like a full pipe."""

    def __init__(self) -> None:
        self.data = b""
        self.delay = 0.0

    async def send(self, item: bytes) -> None:
        self.data += item[: len(item) // 2]
        await asyncio.sleep(self.delay)
        self.data += item[len(item) // 2 :]

    async def aclose(self) -> None:
        pass

    def last_output(self) -> str:
        lines = [anyenv.load_json(line, return_type=dict) for line in self.data.splitlines()]
        updates = [line["params"]["update"] for line in lines if "params" in line]
        shown = [u["content"] for u in updates if u["sessionUpdate"] == "tool_call_update"]
        return shown[-1][0]["content"]["text"]


async def _held_back_output(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_SlowSink, Any, Callable[..., Awaitable[None]]]:
    """A v1 client that has seen "first", with "second" held back."""
    monkeypatch.setattr("aclientp.v1_adapter.SNAPSHOT_INTERVAL_SECONDS", 0.2)

    class _Source:
        async def receive(self, max_bytes: int = 65536) -> bytes:
            params = {"protocolVersion": 1}
            return _encode({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": params})

    sink = _SlowSink()
    writer, reader = wrap_v1_client(sink, _Source())  # type: ignore[arg-type]

    async def update(kind: str, **fields: Any) -> None:
        await writer.send(_encode(_update(kind, **fields)))

    await reader.receive()
    info = {"name": "a", "version": "1"}
    result = {"protocolVersion": 2, "info": info, "capabilities": {"session": {}}}
    await writer.send(_encode({"jsonrpc": "2.0", "id": 0, "result": result}))
    terminal = {"type": "terminal", "terminalId": "x"}
    await update("tool_call_update", toolCallId="t", title="run", content=[terminal])
    for text in (b"first\n", b"second\n"):
        data = base64.b64encode(text).decode()
        await update("terminal_output_chunk", terminalId="x", data=data)
    assert sink.last_output() == "first\n"
    return sink, writer, update


async def test_throttled_output_is_written_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another update meanwhile must not stop the message that is being written."""
    sink, writer, update = await _held_back_output(monkeypatch)
    sink.delay = 0.3
    size = len(sink.data)
    async with asyncio.timeout(5):
        while len(sink.data) == size:
            await asyncio.sleep(0.01)
    await update("plan_removed", planId="p")  # sends nothing to a v1 client
    await writer.aclose()
    assert sink.last_output() == "first\nsecond\n"


async def test_throttled_output_waits_for_another_message(monkeypatch: pytest.MonkeyPatch) -> None:
    sink, writer, update = await _held_back_output(monkeypatch)
    sink.delay = 0.5
    text = {"type": "text", "text": "x"}
    await update("agent_message_chunk", messageId="m", content=text)  # past the interval
    await writer.aclose()
    assert sink.last_output() == "first\nsecond\n"


async def test_throttled_output_is_sent_before_the_end(monkeypatch: pytest.MonkeyPatch) -> None:
    sink, writer, _ = await _held_back_output(monkeypatch)
    await writer.aclose()
    assert sink.last_output() == "first\nsecond\n"


async def test_a_client_that_does_not_read_does_not_hold_up_the_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("aclientp.v1_adapter.CLOSE_FLUSH_SECONDS", 0.1)
    sink, writer, _ = await _held_back_output(monkeypatch)
    sink.delay = 60
    async with asyncio.timeout(5):
        await writer.aclose()


def test_terminal_truncation_keeps_valid_utf8_boundary() -> None:
    """Truncating multibyte UTF-8 terminal output does not emit leading U+FFFD (#17)."""
    bridge = _V1AdapterBridge(max_terminal_output_bytes=10)
    _init_v1_bridge(bridge)
    _out(
        bridge,
        _update(
            "tool_call_update",
            toolCallId="t",
            title="run",
            content=[{"type": "terminal", "terminalId": "x"}],
        ),
    )
    # 4-byte emoji repeated 4 times = 16 bytes -> truncated to <= 10 bytes on a valid char boundary.
    frames = _out(
        bridge,
        _update(
            "terminal_output_chunk",
            terminalId="x",
            data=base64.b64encode("😀😀😀😀".encode()).decode(),
        ),
    )
    text = frames[0]["params"]["update"]["content"][0]["content"]["text"]
    assert "\ufffd" not in text
    assert text.startswith("[... output truncated ...]\n")
    assert text.endswith("😀😀")
