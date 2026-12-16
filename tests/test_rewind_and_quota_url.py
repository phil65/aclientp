"""Session rewind (v2 only since schema v1.39.0) and a quota pool's ``url``."""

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
)
from aclientp.agent.implementations.testing import TestAgent as V1TestAgent
from aclientp.schema import (
    ClientSessionCapabilities as V1ClientSessionCapabilities,
    CursorCapabilities as V1CursorCapabilities,
    QuotaPool as V1QuotaPool,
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


def test_v1_has_no_rewind() -> None:
    """Upstream #3138: a v1 client can't tell rewind positions apart, so rewind is v2-only."""
    with pytest.raises(ValidationError):
        V1_UPDATES.validate_python({"sessionUpdate": "session_rewound", "cursorId": "cur_1"})
    assert "rewind" not in V1ClientSessionCapabilities.model_fields
    assert "rewind" not in V1CursorCapabilities.model_fields
    # Cursors and forking at one stay
    assert V1CursorCapabilities.model_validate({"fork": {}}).fork is not None
    assert V1ClientSessionCapabilities.model_validate({"cursors": {}}).cursors is not None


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


async def test_a_v1_agent_answers_rewind_with_method_not_found() -> None:
    """What an older client that still calls ``session/rewind`` on v1 gets."""
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent_conn = V1AgentSideConnection(V1TestAgent(), to_client_writer, to_agent_reader)
    client_conn = V1ClientSideConnection(DefaultACPClient(), to_agent_writer, to_client_reader)
    try:
        with pytest.raises(RequestError) as missing:
            await asyncio.wait_for(
                client_conn._conn.request_object(
                    "session/rewind", {"sessionId": "s_1", "cursorId": "c"}
                ),
                TIMEOUT,
            )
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
