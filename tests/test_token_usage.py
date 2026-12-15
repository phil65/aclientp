"""Token usage ahead of its release (upstream #3129, after v1.38.0 / v2.0.0-beta.7).

``token_usage`` updates, ``cumulativeUsage`` on ``usage_update``, ``Usage`` with only
``totalTokens`` required, and the removed end-of-turn ``usage`` that is still read.
"""

import asyncio
from typing import Any

import anyenv
import anyio
from pydantic import MISSING, TypeAdapter, ValidationError
import pytest

from aclientp.schema import (
    ClientSessionCapabilities as V1ClientSessionCapabilities,
    CumulativeUsage as V1CumulativeUsage,
    IdleStateUpdate as V1IdleStateUpdate,
    ModelUsage as V1ModelUsage,
    PromptResponse as V1PromptResponse,
    SessionUpdate as V1SessionUpdate,
    TokenUsage as V1TokenUsage,
    TokenUsageCapabilities as V1TokenUsageCapabilities,
    Usage as V1Usage,
    UsageUpdate as V1UsageUpdate,
)
from aclientp.schema.v2 import (
    CumulativeUsage,
    IdleStateSessionUpdate,
    Implementation,
    InitializeRequest,
    InitializeResponse,
    ModelUsage,
    PromptRequest,
    PromptResponse,
    SessionUpdate,
    TextContent,
    TokenUsage,
    UpdateSessionNotification,
    Usage,
    UsageUpdate,
    to_wire,
)
from aclientp.v1_adapter import _V1AdapterBridge
from aclientp.v1_compat import _V1CompatBridge
from aclientp.v2.agent import Agent, AgentSideConnection
from aclientp.v2.client import Client, ClientSideConnection
from tests.streams import TIMEOUT, MemoryReader, MemoryWriter


INFO = Implementation(name="test", version="1")
V1_UPDATES: TypeAdapter[Any] = TypeAdapter(V1SessionUpdate)
V2_UPDATES: TypeAdapter[Any] = TypeAdapter(SessionUpdate)

FULL_USAGE = {
    "totalTokens": 53000,
    "inputTokens": 35000,
    "outputTokens": 18000,
    "thoughtTokens": 12000,
    "cachedReadTokens": 5000,
    "cachedWriteTokens": 1000,
}
CUMULATIVE = {
    "totalTokens": 53000,
    "inputTokens": 35000,
    "outputTokens": 18000,
    "models": [
        {"model": "claude-fable-5-2", "usage": {"totalTokens": 50000}},
        {"model": "claude-haiku-5-5", "usage": {"totalTokens": 3000, "inputTokens": 2500}},
    ],
}


def _pipe() -> tuple[MemoryWriter, MemoryReader]:
    send, receive = anyio.create_memory_object_stream[bytes](100)
    return MemoryWriter(send), MemoryReader(receive)


def _encode(msg: dict[str, Any]) -> bytes:
    return (anyenv.dump_json(msg) + "\n").encode()


def _decode(frames: list[bytes]) -> list[dict[str, Any]]:
    return [anyenv.load_json(frame.decode()) for frame in frames]


# --- Models -------------------------------------------------------------------------


def test_v1_usage_needs_only_the_total() -> None:
    usage = V1Usage.model_validate({"totalTokens": 7})
    assert (usage.total_tokens, usage.input_tokens, usage.output_tokens) == (7, None, None)
    assert usage.model_dump(by_alias=True, exclude_none=True) == {"totalTokens": 7}
    assert V1Usage.model_validate({"totalTokens": 7, "inputTokens": None}).input_tokens is None
    # A malformed count is "not reported"; a missing or malformed total fails.
    assert V1Usage.model_validate({"totalTokens": 7, "inputTokens": -1}).input_tokens is None
    with pytest.raises(ValidationError):
        V1Usage.model_validate({"inputTokens": 3, "outputTokens": 4})
    with pytest.raises(ValidationError):
        V1Usage.model_validate({"totalTokens": -1})

    full = V1Usage.model_validate(FULL_USAGE)
    assert full.model_dump(by_alias=True, exclude_none=True) == FULL_USAGE


def test_v1_token_usage_models() -> None:
    raw = {"sessionUpdate": "token_usage", "usage": FULL_USAGE, "model": "claude-fable-5-2"}
    update = V1_UPDATES.validate_python(raw)
    assert isinstance(update, V1TokenUsage)
    assert (update.model, update.usage.total_tokens) == ("claude-fable-5-2", 53000)
    assert update.model_dump(by_alias=True, exclude_none=True) == raw
    bare = V1_UPDATES.validate_python({"sessionUpdate": "token_usage", "usage": {"totalTokens": 1}})
    assert bare.model is None
    with pytest.raises(ValidationError):
        V1_UPDATES.validate_python({"sessionUpdate": "token_usage"})

    raw_update = {"sessionUpdate": "usage_update", "used": 10, "size": 100}
    total = V1_UPDATES.validate_python({**raw_update, "cumulativeUsage": CUMULATIVE})
    assert isinstance(total, V1UsageUpdate)
    assert isinstance(total.cumulative_usage, V1CumulativeUsage)
    assert total.cumulative_usage.total_tokens == 53000
    assert total.cumulative_usage.models == [
        V1ModelUsage(model="claude-fable-5-2", usage=V1Usage(total_tokens=50000)),
        V1ModelUsage(model="claude-haiku-5-5", usage=V1Usage(total_tokens=3000, input_tokens=2500)),
    ]
    assert total.model_dump(by_alias=True, exclude_none=True)["cumulativeUsage"] == CUMULATIVE
    assert V1_UPDATES.validate_python(raw_update).cumulative_usage is None
    # A malformed total does not cost the client the context window state.
    broken = V1_UPDATES.validate_python({**raw_update, "cumulativeUsage": {"models": []}})
    assert (broken.used, broken.cumulative_usage) == (10, None)

    caps = V1ClientSessionCapabilities.model_validate({"tokenUsage": {}})
    assert isinstance(caps.token_usage, V1TokenUsageCapabilities)
    assert V1ClientSessionCapabilities.model_validate({"tokenUsage": None}).token_usage is None
    assert V1ClientSessionCapabilities.model_validate({}).token_usage is None
    advertised = V1ClientSessionCapabilities(token_usage=V1TokenUsageCapabilities())
    assert advertised.model_dump(by_alias=True, exclude_none=True) == {"tokenUsage": {}}


def test_v1_removed_end_of_turn_usage_is_still_read() -> None:
    response = V1PromptResponse.model_validate({"stopReason": "end_turn", "usage": FULL_USAGE})
    assert response.usage is not None
    assert response.usage.total_tokens == 53000
    assert V1PromptResponse.model_validate({"stopReason": "end_turn"}).usage is None
    idle = V1IdleStateUpdate.model_validate({"state": "idle", "usage": {"totalTokens": 5}})
    assert idle.usage == V1Usage(total_tokens=5)


def test_v2_usage_needs_only_the_total() -> None:
    usage = Usage.model_validate({"totalTokens": 7})
    assert usage.input_tokens is MISSING
    assert usage.output_tokens is MISSING
    assert to_wire(usage) == {"totalTokens": 7}
    explicit = Usage.model_validate({"totalTokens": 7, "inputTokens": None})
    assert explicit.input_tokens is None
    assert to_wire(explicit) == {"totalTokens": 7, "inputTokens": None}
    assert Usage.model_validate({"totalTokens": 7, "outputTokens": "x"}).output_tokens is MISSING
    with pytest.raises(ValidationError):
        Usage.model_validate({"inputTokens": 3, "outputTokens": 4})
    assert to_wire(Usage.model_validate(FULL_USAGE)) == FULL_USAGE


def test_v2_token_usage_models() -> None:
    raw = {"sessionUpdate": "token_usage", "usage": FULL_USAGE, "model": "claude-fable-5-2"}
    update = V2_UPDATES.validate_python(raw)
    assert isinstance(update, TokenUsage)
    assert to_wire(update) == raw
    bare = TokenUsage(usage=Usage(total_tokens=1))
    assert bare.model is MISSING
    assert to_wire(bare) == {"sessionUpdate": "token_usage", "usage": {"totalTokens": 1}}
    # A malformed update fails; it is no "custom or future" update.
    with pytest.raises(ValidationError):
        V2_UPDATES.validate_python({"sessionUpdate": "token_usage"})

    total = V2_UPDATES.validate_python({
        "sessionUpdate": "usage_update",
        "cumulativeUsage": CUMULATIVE,
    })
    assert isinstance(total, UsageUpdate)
    assert isinstance(total.cumulative_usage, CumulativeUsage)
    assert total.cumulative_usage.models == [
        ModelUsage(model="claude-fable-5-2", usage=Usage(total_tokens=50000)),
        ModelUsage(model="claude-haiku-5-5", usage=Usage(total_tokens=3000, input_tokens=2500)),
    ]
    # On its own, without used and size: all four are patch fields.
    assert to_wire(total) == {"sessionUpdate": "usage_update", "cumulativeUsage": CUMULATIVE}
    assert UsageUpdate(used=5).cumulative_usage is MISSING
    assert to_wire(UsageUpdate(used=5)) == {"sessionUpdate": "usage_update", "used": 5}
    cleared = UsageUpdate(cumulative_usage=None)
    assert to_wire(cleared) == {"sessionUpdate": "usage_update", "cumulativeUsage": None}


def test_v2_removed_idle_usage_is_still_read() -> None:
    raw = {"sessionUpdate": "state_update", "state": "idle", "usage": {"totalTokens": 5}}
    idle = V2_UPDATES.validate_python(raw)
    assert isinstance(idle, IdleStateSessionUpdate)
    assert idle.usage == Usage(total_tokens=5)
    assert to_wire(idle) == raw


# --- v2 connection ------------------------------------------------------------------


class MeteredAgent(Agent):
    """Reports one model call before the turn ends, then the session's total."""

    def __init__(self, conn: AgentSideConnection) -> None:
        self.conn = conn

    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        return InitializeResponse(protocol_version=2, info=INFO)

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        sid = params.session_id
        call = TokenUsage(
            usage=Usage(total_tokens=30, input_tokens=20, output_tokens=10), model="m"
        )
        total = UsageUpdate(cumulative_usage=CumulativeUsage(total_tokens=130))
        for update in (call, total, IdleStateSessionUpdate(stop_reason="end_turn")):
            await self.conn.session_update(UpdateSessionNotification(session_id=sid, update=update))
        return PromptResponse(message_id="u1")


class RecordingClient(Client):
    def __init__(self) -> None:
        self.updates: list[Any] = []

    async def session_update(self, params: UpdateSessionNotification) -> None:
        self.updates.append(params.update)


async def test_v2_agent_reports_token_usage_before_the_turn_ends() -> None:
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent_conn = AgentSideConnection(MeteredAgent, to_client_writer, to_agent_reader)
    client = RecordingClient()
    conn = ClientSideConnection(client, to_agent_writer, to_client_reader)
    try:
        await conn.initialize(InitializeRequest(protocol_version=2, info=INFO))
        request = PromptRequest(session_id="s_1", prompt=[TextContent(text="hi")])
        await asyncio.wait_for(conn.prompt(request), TIMEOUT)
        await asyncio.wait_for(conn.connection.wait_for_notifications(), TIMEOUT)
    finally:
        await conn.close()
        await agent_conn.close()

    call, total, idle = client.updates
    assert isinstance(call, TokenUsage)
    assert (call.model, call.usage.total_tokens, call.usage.input_tokens) == ("m", 30, 20)
    assert isinstance(total, UsageUpdate)
    assert total.cumulative_usage == CumulativeUsage(total_tokens=130)
    assert total.used is MISSING
    assert isinstance(idle, IdleStateSessionUpdate)
    assert idle.usage is MISSING


# --- v1 adapter (v1 client, v2 agent) -----------------------------------------------


def _adapter(session_caps: dict[str, Any] | None) -> _V1AdapterBridge:
    bridge = _V1AdapterBridge()
    params: dict[str, Any] = {"protocolVersion": 1}
    if session_caps is not None:
        params["clientCapabilities"] = {"session": session_caps}
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params}
    frames, _ = bridge.handle_incoming(init, _encode(init))
    # v2 has no capability for token usage: nothing of it reaches the agent.
    assert "tokenUsage" not in anyenv.dump_json(_decode(frames)[0])
    result = {"protocolVersion": 2, "info": {"name": "a", "version": "1"}, "capabilities": {}}
    response = {"jsonrpc": "2.0", "id": 1, "result": result}
    bridge.handle_outgoing(response, _encode(response))
    return bridge


def _send_update(bridge: _V1AdapterBridge, update: dict[str, Any]) -> list[dict[str, Any]]:
    params = {"sessionId": "s_1", "update": update}
    note = {"jsonrpc": "2.0", "method": "session/update", "params": params}
    return [f["params"]["update"] for f in _decode(bridge.handle_outgoing(note, _encode(note)))]


@pytest.mark.parametrize(
    ("session_caps", "advertised"),
    [({"tokenUsage": {}}, True), ({"tokenUsage": None}, False), ({}, False), (None, False)],
)
def test_v1_adapter_sends_token_usage_only_to_a_client_that_advertised_it(
    session_caps: dict[str, Any] | None, advertised: bool
) -> None:
    bridge = _adapter(session_caps)
    update = {"sessionUpdate": "token_usage", "usage": {"totalTokens": 9}, "model": "m"}
    assert _send_update(bridge, update) == ([update] if advertised else [])


def test_v1_adapter_reports_a_subagents_token_usage_on_the_session_the_client_sees() -> None:
    bridge = _adapter({"tokenUsage": {}})
    bridge._get_child("child", "s_1")
    bridge._get_child("grandchild", "child")
    update = {"sessionUpdate": "token_usage", "usage": {"totalTokens": 4}}
    for session_id in ("child", "grandchild"):
        params = {"sessionId": session_id, "update": update}
        note = {"jsonrpc": "2.0", "method": "session/update", "params": params}
        out = _decode(bridge.handle_outgoing(note, _encode(note)))
        assert [f["params"] for f in out] == [{"sessionId": "s_1", "update": update}]

    silent = _adapter(None)
    silent._get_child("child", "s_1")
    params = {"sessionId": "child", "update": update}
    note = {"jsonrpc": "2.0", "method": "session/update", "params": params}
    assert silent.handle_outgoing(note, _encode(note)) == []


def _turn(bridge: _V1AdapterBridge, request_id: int, updates: list[dict[str, Any]]) -> Any:
    """Run one v1 prompt turn; returns the ``session/prompt`` result the client gets."""
    params = {"sessionId": "s_1", "prompt": [{"type": "text", "text": "hi"}]}
    prompt = {"jsonrpc": "2.0", "id": request_id, "method": "session/prompt", "params": params}
    bridge.handle_incoming(prompt, _encode(prompt))
    ack = {"jsonrpc": "2.0", "id": request_id, "result": {"messageId": f"m{request_id}"}}
    assert bridge.handle_outgoing(ack, _encode(ack)) == []
    frames: list[dict[str, Any]] = []
    for update in updates:
        note_params = {"sessionId": "s_1", "update": update}
        note = {"jsonrpc": "2.0", "method": "session/update", "params": note_params}
        frames += _decode(bridge.handle_outgoing(note, _encode(note)))
    return next(f["result"] for f in frames if f.get("id") == request_id)


def test_v1_adapter_does_not_report_a_turns_tokens_twice() -> None:
    """An agent in transition sends ``token_usage`` and the removed idle ``usage``."""
    legacy = {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
    call = {"sessionUpdate": "token_usage", "usage": legacy}
    idle = {"sessionUpdate": "state_update", "state": "idle", "stopReason": "end_turn"}
    both = [call, {**idle, "usage": legacy}]

    new_client = _adapter({"tokenUsage": {}})
    assert _turn(new_client, 10, both) == {"stopReason": "end_turn"}
    # A turn without token_usage (an older agent) still reports through the response.
    assert _turn(new_client, 11, [{**idle, "usage": legacy}]) == {
        "stopReason": "end_turn",
        "usage": legacy,
    }
    old_client = _adapter(None)
    assert _turn(old_client, 10, both) == {"stopReason": "end_turn", "usage": legacy}


def test_v1_adapter_carries_cumulative_usage_on_full_v1_updates() -> None:
    bridge = _adapter(None)
    base = {"sessionUpdate": "usage_update"}
    # v1 needs used and size: a total on its own waits for them.
    assert _send_update(bridge, {**base, "cumulativeUsage": CUMULATIVE}) == []
    known = {**base, "used": 10, "size": 100}
    assert _send_update(bridge, known) == [{**known, "cumulativeUsage": CUMULATIVE}]
    newer = {"totalTokens": 60000}
    assert _send_update(bridge, {**base, "cumulativeUsage": newer}) == [
        {**known, "cumulativeUsage": newer}
    ]
    # Cleared: sent as null, which clears it in v1 too (leaving it out would keep it).
    assert _send_update(bridge, {**base, "used": 20, "cumulativeUsage": None}) == [
        {**base, "used": 20, "size": 100, "cumulativeUsage": None}
    ]


# --- v1 compat (v2 client, v1 agent) ------------------------------------------------


def test_v1_compat_passes_a_v1_agents_token_usage_on() -> None:
    bridge = _V1CompatBridge()
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 2}}
    bridge.handle_outgoing(init)
    result = {"protocolVersion": 1, "agentCapabilities": {}}
    response = {"jsonrpc": "2.0", "id": 1, "result": result}
    bridge.handle_incoming(response, _encode(response))
    assert bridge.mode == "v1"
    bridge.to_client.clear()

    updates = [
        {"sessionUpdate": "token_usage", "usage": {"totalTokens": 9}, "model": "m"},
        {"sessionUpdate": "usage_update", "used": 10, "size": 100, "cumulativeUsage": CUMULATIVE},
    ]
    for update in updates:
        params = {"sessionId": "s_1", "update": update}
        note = {"jsonrpc": "2.0", "method": "session/update", "params": params}
        bridge.handle_incoming(note, _encode(note))
    received = [f["params"]["update"] for f in _decode(list(bridge.to_client))]
    assert received == updates
    call, total = (V2_UPDATES.validate_python(update) for update in received)
    assert isinstance(call, TokenUsage)
    assert isinstance(total, UsageUpdate)
    assert total.cumulative_usage is not MISSING
    assert total.cumulative_usage is not None
    assert total.cumulative_usage.total_tokens == 53000


def _v1_bridge() -> _V1CompatBridge:
    """A compat bridge that has found its agent to speak v1."""
    bridge = _V1CompatBridge()
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 2}}
    bridge.handle_outgoing(init)
    result = {"protocolVersion": 1, "agentCapabilities": {}}
    response = {"jsonrpc": "2.0", "id": 1, "result": result}
    bridge.handle_incoming(response, _encode(response))
    assert bridge.mode == "v1"
    bridge.to_client.clear()
    return bridge


def _v1_turn(bridge: _V1CompatBridge, request_id: int, *, token_usage: bool) -> Any:
    """Run a turn of a v1 agent that answers with ``usage``; returns the idle state update."""
    params = {"sessionId": "s_1", "prompt": [{"type": "text", "text": "hi"}]}
    prompt = {"jsonrpc": "2.0", "id": request_id, "method": "session/prompt", "params": params}
    assert bridge.handle_outgoing(prompt) is not None
    usage = {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
    if token_usage:
        update = {"sessionUpdate": "token_usage", "usage": usage}
        note_params = {"sessionId": "s_1", "update": update}
        note = {"jsonrpc": "2.0", "method": "session/update", "params": note_params}
        bridge.handle_incoming(note, _encode(note))
    result = {"stopReason": "end_turn", "usage": usage}
    response = {"jsonrpc": "2.0", "id": request_id, "result": result}
    bridge.handle_incoming(response, _encode(response))
    updates = [f["params"]["update"] for f in _decode(list(bridge.to_client)) if "params" in f]
    bridge.to_client.clear()
    assert [u["sessionUpdate"] for u in updates if u["sessionUpdate"] == "token_usage"] == (
        ["token_usage"] if token_usage else []
    )
    return next(u for u in updates if u.get("state") == "idle")


def test_v1_compat_does_not_report_a_turns_tokens_twice() -> None:
    """A v1 agent in transition sends ``token_usage`` and ``usage`` on the prompt response."""
    bridge = _v1_bridge()
    assert "usage" not in _v1_turn(bridge, 2, token_usage=True)
    # A turn without token_usage still reports through the idle state, as before.
    idle = _v1_turn(bridge, 3, token_usage=False)
    assert idle["usage"] == {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
    assert "usage" not in _v1_turn(bridge, 4, token_usage=True)
