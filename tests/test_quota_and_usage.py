"""Quota status (schema v1.37.0 / v2.0.0-beta.6) and v2 ``usage_update`` patches."""

import asyncio
from typing import Any

import anyenv
import anyio
from pydantic import MISSING

from aclientp import (
    AgentSideConnection as V1AgentSideConnection,
    ClientSideConnection as V1ClientSideConnection,
    DefaultACPClient,
    QuotaStatusRequest as V1QuotaStatusRequest,
    QuotaStatusResponse as V1QuotaStatusResponse,
    QuotaStatusUpdateNotification as V1QuotaStatusUpdateNotification,
)
from aclientp.agent.implementations.testing import TestAgent as V1TestAgent
from aclientp.schema import (
    AgentCapabilities as V1AgentCapabilities,
    QuotaMeter as V1QuotaMeter,
    QuotaPool as V1QuotaPool,
)
from aclientp.schema.v2 import (
    QUOTA_EXCEEDED,
    AgentCapabilities,
    Error,
    Implementation,
    InitializeRequest,
    InitializeResponse,
    QuotaCapabilities,
    QuotaExceededErrorData,
    QuotaMeter,
    QuotaPool,
    QuotaStatusRequest,
    QuotaStatusResponse,
    QuotaStatusUpdateNotification,
    UpdateSessionNotification,
    UsageUpdate,
    to_wire,
)
from aclientp.v1_adapter import _V1AdapterBridge
from aclientp.v1_compat import _normalize_initialize_result
from aclientp.v2.agent import Agent, AgentSideConnection
from aclientp.v2.client import Client, ClientSideConnection
from tests.streams import TIMEOUT, MemoryReader, MemoryWriter


INFO = Implementation(name="test", version="1")
POOLS = [
    QuotaPool(
        pool_id="plan",
        label="Plan usage",
        state="available",
        meters=[
            QuotaMeter(meter_id="5h", used_percent=42.5, window="PT5H", status="ok"),
            QuotaMeter(meter_id="credits", remaining=12.5, unit="USD"),
        ],
    )
]


def _pipe() -> tuple[MemoryWriter, MemoryReader]:
    send, receive = anyio.create_memory_object_stream[bytes](100)
    return MemoryWriter(send), MemoryReader(receive)


class QuotaAgent(Agent):
    def __init__(self, conn: AgentSideConnection) -> None:
        self.conn = conn

    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        caps = AgentCapabilities(quota=QuotaCapabilities())
        return InitializeResponse(protocol_version=2, info=INFO, capabilities=caps)

    async def quota_status(self, params: QuotaStatusRequest) -> QuotaStatusResponse:
        await self.conn.quota_status_update(QuotaStatusUpdateNotification(pools=[]))
        return QuotaStatusResponse(pools=POOLS)


class QuotaClient(Client):
    def __init__(self) -> None:
        self.snapshots: list[QuotaStatusUpdateNotification] = []

    async def quota_status_update(self, params: QuotaStatusUpdateNotification) -> None:
        self.snapshots.append(params)


async def test_v2_quota_status_and_update() -> None:
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent_conn = AgentSideConnection(QuotaAgent, to_client_writer, to_agent_reader)
    client = QuotaClient()
    conn = ClientSideConnection(client, to_agent_writer, to_client_reader)
    try:
        init = await conn.initialize(InitializeRequest(protocol_version=2, info=INFO))
        status = await asyncio.wait_for(conn.quota_status(QuotaStatusRequest()), TIMEOUT)
        await asyncio.wait_for(conn.connection.wait_for_notifications(), TIMEOUT)
    finally:
        await conn.close()
        await agent_conn.close()

    assert to_wire(init.capabilities)["quota"] == {}
    assert status.pools == POOLS
    assert to_wire(status)["pools"][0]["meters"][0] == {
        "meterId": "5h",
        "usedPercent": 42.5,
        "window": "PT5H",
        "status": "ok",
    }
    assert [s.pools for s in client.snapshots] == [[]]


def test_v2_quota_lenient_parsing() -> None:
    raw = {
        "pools": [
            {"poolId": "p", "state": "_custom", "meters": [{"meterId": "m", "used": "x"}, 3]},
            {"label": "no id"},
        ]
    }
    status = QuotaStatusResponse.model_validate(raw)
    assert len(status.pools) == 1
    pool = status.pools[0]
    assert pool.state == "_custom"
    assert [m.meter_id for m in pool.meters] == ["m"]
    assert pool.meters[0].used is MISSING  # a bad value falls back to the default


def test_v2_quota_exceeded_error_data_and_custom_data_kept() -> None:
    quota = Error.model_validate({
        "code": QUOTA_EXCEEDED,
        "message": "Quota exceeded",
        "data": {"poolId": "plan", "meterId": "5h", "resetsAt": "2026-12-10T12:00:00Z"},
    })
    assert isinstance(quota.data, QuotaExceededErrorData)
    assert quota.data.meter_id == "5h"
    # Every field of QuotaExceededErrorData is optional: custom data must stay whole.
    custom = {"errorKind": "rate_limit", "rateLimit": {"resetsAt": 1}}
    other = Error.model_validate({"code": -32603, "message": "x", "data": custom})
    assert other.data == custom


def test_v2_usage_update_is_a_patch() -> None:
    cleared = UsageUpdate.model_validate({"sessionUpdate": "usage_update", "used": None})
    assert to_wire(cleared) == {"sessionUpdate": "usage_update", "used": None}
    only_cost = UsageUpdate.model_validate({
        "sessionUpdate": "usage_update",
        "cost": {"amount": 0.5, "currency": "USD"},
    })
    assert to_wire(only_cost) == {
        "sessionUpdate": "usage_update",
        "cost": {"amount": 0.5, "currency": "USD"},
    }
    note = UpdateSessionNotification(session_id="s", update=UsageUpdate(size=1000))
    assert to_wire(note)["update"] == {"sessionUpdate": "usage_update", "size": 1000}


class V1QuotaAgent(V1TestAgent):
    async def quota_status(self, params: V1QuotaStatusRequest) -> V1QuotaStatusResponse:
        pool = V1QuotaPool(pool_id="plan", meters=[V1QuotaMeter(meter_id="week", limit=10)])
        return V1QuotaStatusResponse(pools=[pool])


class V1QuotaClient(DefaultACPClient):
    def __init__(self) -> None:
        super().__init__()
        self.snapshots: list[V1QuotaStatusUpdateNotification] = []

    async def quota_status_update(self, params: V1QuotaStatusUpdateNotification) -> None:
        self.snapshots.append(params)


async def test_v1_quota_status_and_update() -> None:
    to_agent_writer, to_agent_reader = _pipe()
    to_client_writer, to_client_reader = _pipe()
    agent_conn = V1AgentSideConnection(V1QuotaAgent(), to_client_writer, to_agent_reader)
    client = V1QuotaClient()
    client_conn = V1ClientSideConnection(client, to_agent_writer, to_client_reader)
    try:
        status = await asyncio.wait_for(client_conn.quota_status(V1QuotaStatusRequest()), TIMEOUT)
        update = V1QuotaStatusUpdateNotification(pools=status.pools)
        await agent_conn.quota_status_update(update)
        for _ in range(100):
            if client.snapshots:
                break
            await asyncio.sleep(0.01)
    finally:
        await client_conn.close()
        await agent_conn.close()

    assert status.pools[0].meters[0].limit == 10
    assert client.snapshots == [update]
    caps = V1AgentCapabilities.model_validate({"quota": {}})
    assert caps.quota is not None


def _bridge_v1() -> _V1AdapterBridge:
    bridge = _V1AdapterBridge()
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
    bridge.handle_incoming(init, _encode(init))
    result = {
        "protocolVersion": 2,
        "info": {"name": "a", "version": "1"},
        "capabilities": {"quota": {}},
    }
    response = {"jsonrpc": "2.0", "id": 1, "result": result}
    out = _decode(bridge.handle_outgoing(response, _encode(response)))
    assert out[0]["result"]["agentCapabilities"]["quota"] == {}
    return bridge


def _encode(msg: dict[str, Any]) -> bytes:
    return (anyenv.dump_json(msg) + "\n").encode()


def _decode(frames: list[bytes]) -> list[dict[str, Any]]:
    return [anyenv.load_json(frame.decode()) for frame in frames]


def test_v1_adapter_turns_usage_patches_into_full_v1_updates() -> None:
    bridge = _bridge_v1()

    def send(update: dict[str, Any]) -> list[dict[str, Any]]:
        msg = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s1", "update": {"sessionUpdate": "usage_update", **update}},
        }
        return [f["params"]["update"] for f in _decode(bridge.handle_outgoing(msg, _encode(msg)))]

    # v1 needs used and size: nothing until both are known
    assert send({"used": 10}) == []
    assert send({"size": 100, "_meta": {"a": 1, "b": 2}}) == [
        {"sessionUpdate": "usage_update", "used": 10, "size": 100, "_meta": {"a": 1, "b": 2}}
    ]
    cost = {"amount": 0.5, "currency": "USD"}
    assert send({"cost": cost, "_meta": {"a": None}}) == [
        {"sessionUpdate": "usage_update", "used": 10, "size": 100, "cost": cost, "_meta": {"b": 2}}
    ]
    assert send({"used": 20, "cost": None, "_meta": None}) == [
        {"sessionUpdate": "usage_update", "used": 20, "size": 100}
    ]
    # Cleared size: v1 cannot say "unknown", so the update is dropped
    assert send({"size": None}) == []


def test_v1_compat_carries_quota_and_auth_status_capabilities() -> None:
    v1_result = {
        "protocolVersion": 1,
        "agentInfo": {"name": "a", "version": "1"},
        "agentCapabilities": {"auth": {"status": {}, "logout": {}}, "quota": {}},
    }
    caps = _normalize_initialize_result(v1_result, antigravity_system_prompt=False)["capabilities"]
    assert caps["quota"] == {}
    assert caps["auth"] == {"status": {}}
