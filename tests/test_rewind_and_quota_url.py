"""Session rewind and a quota pool's ``url`` (schema v1.38.0 / v2.0.0-beta.7)."""

import asyncio
from typing import Any

import anyenv
import anyio
from pydantic import MISSING, TypeAdapter, ValidationError
import pytest

from aclientp import (
    AgentSideConnection as V1AgentSideConnection,
    ClientSideConnection as V1ClientSideConnection,
    DefaultACPClient,
    RequestError,
    RewindSessionRequest as V1RewindSessionRequest,
    RewindSessionResponse as V1RewindSessionResponse,
)
from aclientp.agent.implementations.testing import TestAgent as V1TestAgent
from aclientp.schema import (
    ClientSessionCapabilities as V1ClientSessionCapabilities,
    CursorCapabilities as V1CursorCapabilities,
    CursorRewindCapabilities as V1CursorRewindCapabilities,
    QuotaPool as V1QuotaPool,
    SessionNotification as V1SessionNotification,
    SessionRewindCapabilities as V1SessionRewindCapabilities,
    SessionRewound as V1SessionRewound,
    SessionUpdate as V1SessionUpdate,
)
from aclientp.schema.v2 import (
    ClientCapabilities,
    CursorCapabilities,
    CursorRewindCapabilities,
    CursorUpdate,
    Implementation,
    InitializeRequest,
    InitializeResponse,
    QuotaPool,
    RewindSessionRequest,
    RewindSessionResponse,
    SessionRewindCapabilities,
    SessionRewound,
    SessionUpdate,
    UnknownSessionUpdate,
    UpdateSessionNotification,
    to_wire,
)
from aclientp.v1_adapter import _V1AdapterBridge
from aclientp.v2.agent import Agent, AgentSideConnection
from aclientp.v2.client import Client, ClientSideConnection
from tests.streams import TIMEOUT, MemoryReader, MemoryWriter


INFO = Implementation(name="test", version="1")
V1_UPDATES: TypeAdapter[Any] = TypeAdapter(V1SessionUpdate)
V2_UPDATES: TypeAdapter[Any] = TypeAdapter(SessionUpdate)


def _pipe() -> tuple[MemoryWriter, MemoryReader]:
    send, receive = anyio.create_memory_object_stream[bytes](100)
    return MemoryWriter(send), MemoryReader(receive)


# --- Models -------------------------------------------------------------------------


def test_v1_rewind_models() -> None:
    request = V1RewindSessionRequest.model_validate({"sessionId": "s_1", "cursorId": "cur_1"})
    assert (request.session_id, request.cursor_id) == ("s_1", "cur_1")
    assert request.model_dump(by_alias=True, exclude_none=True) == {
        "sessionId": "s_1",
        "cursorId": "cur_1",
    }
    with pytest.raises(ValidationError):
        V1RewindSessionRequest.model_validate({"sessionId": "s_1"})

    update = V1_UPDATES.validate_python({"sessionUpdate": "session_rewound", "cursorId": "cur_1"})
    assert isinstance(update, V1SessionRewound)
    assert update.cursor_id == "cur_1"
    with pytest.raises(ValidationError):
        V1_UPDATES.validate_python({"sessionUpdate": "session_rewound"})

    client = V1ClientSessionCapabilities.model_validate({"cursors": {}, "rewind": {}})
    assert isinstance(client.rewind, V1SessionRewindCapabilities)
    assert V1ClientSessionCapabilities.model_validate({"rewind": None}).rewind is None
    cursor = V1CursorCapabilities.model_validate({"fork": {}, "rewind": {}})
    assert isinstance(cursor.rewind, V1CursorRewindCapabilities)
    assert V1CursorCapabilities.model_validate({"fork": {}}).rewind is None


def test_v2_rewind_models() -> None:
    request = RewindSessionRequest.model_validate({"sessionId": "s_1", "cursorId": "cur_1"})
    assert to_wire(request) == {"sessionId": "s_1", "cursorId": "cur_1"}
    with pytest.raises(ValidationError):
        RewindSessionRequest.model_validate({"sessionId": "s_1"})

    update = V2_UPDATES.validate_python({"sessionUpdate": "session_rewound", "cursorId": "cur_1"})
    assert isinstance(update, SessionRewound)
    assert to_wire(update) == {"sessionUpdate": "session_rewound", "cursorId": "cur_1"}
    # A malformed update fails; it is no "custom or future" update.
    with pytest.raises(ValidationError):
        V2_UPDATES.validate_python({"sessionUpdate": "session_rewound"})
    assert isinstance(V2_UPDATES.validate_python({"sessionUpdate": "_mine"}), UnknownSessionUpdate)

    caps = ClientCapabilities.model_validate({"session": {"rewind": {}}})
    assert caps.session is not MISSING
    assert caps.session is not None
    assert isinstance(caps.session.rewind, SessionRewindCapabilities)
    assert to_wire(caps) == {"session": {"rewind": {}}}

    cursor = V2_UPDATES.validate_python({
        "sessionUpdate": "cursor_update",
        "cursorId": "cur_1",
        "anchor": {"type": "user_message", "messageId": "m_1", "position": "before"},
        "capabilities": {"fork": {}, "rewind": {}},
    })
    assert isinstance(cursor, CursorUpdate)
    assert isinstance(cursor.capabilities, CursorCapabilities)
    assert isinstance(cursor.capabilities.rewind, CursorRewindCapabilities)


# --- Connections --------------------------------------------------------------------


class RewindAgent(Agent):
    def __init__(self, conn: AgentSideConnection) -> None:
        self.conn = conn

    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        return InitializeResponse(protocol_version=2, info=INFO)

    async def rewind_session(self, params: RewindSessionRequest) -> RewindSessionResponse:
        if params.cursor_id != "cur_1":
            raise RequestError.invalid_params({"cursorId": params.cursor_id})
        update = SessionRewound(cursor_id=params.cursor_id)
        await self.conn.session_update(
            UpdateSessionNotification(session_id=params.session_id, update=update)
        )
        return RewindSessionResponse()


class RecordingClient(Client):
    def __init__(self) -> None:
        self.updates: list[UpdateSessionNotification] = []

    async def session_update(self, params: UpdateSessionNotification) -> None:
        self.updates.append(params)


async def test_v2_rewind_roundtrip() -> None:
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent_conn = AgentSideConnection(RewindAgent, to_client_writer, to_agent_reader)
    client = RecordingClient()
    conn = ClientSideConnection(client, to_agent_writer, to_client_reader)
    try:
        await conn.initialize(InitializeRequest(protocol_version=2, info=INFO))
        request = RewindSessionRequest(session_id="s_1", cursor_id="cur_1")
        response = await asyncio.wait_for(conn.rewind_session(request), TIMEOUT)
        await asyncio.wait_for(conn.connection.wait_for_notifications(), TIMEOUT)
        unknown = RewindSessionRequest(session_id="s_1", cursor_id="gone")
        with pytest.raises(RequestError) as refused:
            await asyncio.wait_for(conn.rewind_session(unknown), TIMEOUT)
    finally:
        await conn.close()
        await agent_conn.close()

    assert isinstance(response, RewindSessionResponse)
    assert [(u.session_id, u.update) for u in client.updates] == [
        ("s_1", SessionRewound(cursor_id="cur_1"))
    ]
    assert refused.value.code == -32602


async def test_v2_rewind_is_method_not_found_by_default() -> None:
    class Plain(Agent):
        def __init__(self, conn: AgentSideConnection) -> None:
            self.conn = conn

        async def initialize(self, params: InitializeRequest) -> InitializeResponse:
            return InitializeResponse(protocol_version=2, info=INFO)

    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent_conn = AgentSideConnection(Plain, to_client_writer, to_agent_reader)
    conn = ClientSideConnection(RecordingClient(), to_agent_writer, to_client_reader)
    try:
        await conn.initialize(InitializeRequest(protocol_version=2, info=INFO))
        request = RewindSessionRequest(session_id="s_1", cursor_id="cur_1")
        with pytest.raises(RequestError) as missing:
            await asyncio.wait_for(conn.rewind_session(request), TIMEOUT)
    finally:
        await conn.close()
        await agent_conn.close()
    assert missing.value.code == -32601


class V1RewindAgent(V1TestAgent):
    conn: V1AgentSideConnection

    async def rewind_session(self, params: V1RewindSessionRequest) -> V1RewindSessionResponse:
        update = V1SessionRewound(cursor_id=params.cursor_id)
        await self.conn.session_update(
            V1SessionNotification(session_id=params.session_id, update=update)
        )
        return V1RewindSessionResponse()


async def test_v1_rewind_roundtrip() -> None:
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent = V1RewindAgent()
    agent_conn = V1AgentSideConnection(agent, to_client_writer, to_agent_reader)
    agent.conn = agent_conn
    client = DefaultACPClient()
    client_conn = V1ClientSideConnection(client, to_agent_writer, to_client_reader)
    try:
        request = V1RewindSessionRequest(session_id="s_1", cursor_id="cur_1")
        response = await asyncio.wait_for(client_conn.rewind_session(request), TIMEOUT)
        for _ in range(100):
            if client.notifications:
                break
            await asyncio.sleep(0.01)
    finally:
        await client_conn.close()
        await agent_conn.close()

    assert isinstance(response, V1RewindSessionResponse)
    assert [(n.session_id, n.update) for n in client.notifications] == [
        ("s_1", V1SessionRewound(cursor_id="cur_1"))
    ]


async def test_v1_rewind_is_method_not_found_by_default() -> None:
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent_conn = V1AgentSideConnection(V1TestAgent(), to_client_writer, to_agent_reader)
    client_conn = V1ClientSideConnection(DefaultACPClient(), to_agent_writer, to_client_reader)
    try:
        request = V1RewindSessionRequest(session_id="s_1", cursor_id="cur_1")
        with pytest.raises(RequestError) as missing:
            await asyncio.wait_for(client_conn.rewind_session(request), TIMEOUT)
    finally:
        await client_conn.close()
        await agent_conn.close()
    assert missing.value.code == -32601


# --- v1 adapter ---------------------------------------------------------------------


def _encode(msg: dict[str, Any]) -> bytes:
    return (anyenv.dump_json(msg) + "\n").encode()


def test_v1_adapter_drops_session_rewound_like_cursor_updates() -> None:
    """A v1 client behind the adapter gets no cursors, so it has nothing to rewind."""
    bridge = _V1AdapterBridge()
    init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": 1,
            "clientCapabilities": {"session": {"cursors": {}, "rewind": {}}},
        },
    }
    frames, _ = bridge.handle_incoming(init, _encode(init))
    to_agent = anyenv.load_json(frames[0].decode())
    assert "rewind" not in (to_agent["params"].get("capabilities", {}).get("session") or {})
    result = {"protocolVersion": 2, "info": {"name": "a", "version": "1"}, "capabilities": {}}
    response = {"jsonrpc": "2.0", "id": 1, "result": result}
    bridge.handle_outgoing(response, _encode(response))

    for update in (
        {"sessionUpdate": "session_rewound", "cursorId": "cur_1"},
        {"sessionUpdate": "cursor_update", "cursorId": "cur_1", "capabilities": {"rewind": {}}},
    ):
        note = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s_1", "update": update},
        }
        assert bridge.handle_outgoing(note, _encode(note)) == []


# --- Quota pool url -----------------------------------------------------------------


def test_quota_pool_url() -> None:
    url = "https://claude.ai/settings/usage"
    raw = {"poolId": "plan", "url": url, "meters": []}

    pool = QuotaPool.model_validate(raw)
    assert pool.url == url
    assert to_wire(pool) == raw
    assert QuotaPool.model_validate({"poolId": "plan", "meters": []}).url is MISSING
    assert QuotaPool.model_validate({"poolId": "plan", "url": None, "meters": []}).url is None
    # A malformed value falls back to "not reported", it does not fail the snapshot.
    assert QuotaPool.model_validate({"poolId": "plan", "url": 3, "meters": []}).url is MISSING

    v1_pool = V1QuotaPool.model_validate(raw)
    assert v1_pool.url == url
    assert v1_pool.model_dump(by_alias=True, exclude_none=True) == raw
    assert V1QuotaPool.model_validate({"poolId": "plan", "meters": []}).url is None
    assert V1QuotaPool.model_validate({"poolId": "plan", "url": 3, "meters": []}).url is None
