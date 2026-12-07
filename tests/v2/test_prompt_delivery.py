"""Prompt delivery: steer or queue a prompt sent while the agent works (upcoming upstream #1261)."""

import asyncio
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import MISSING, ValidationError
import pytest

from aclientp.schema.v2 import (
    AgentCapabilities,
    Implementation,
    InitializeRequest,
    InitializeResponse,
    PromptCapabilities,
    PromptDeliveryCapabilities,
    PromptDeliveryQueueCapabilities,
    PromptDeliverySteerCapabilities,
    PromptRequest,
    PromptResponse,
    SessionCapabilities,
)
from aclientp.v2.agent import Agent, AgentSideConnection
from tests.streams import TIMEOUT, make_streams


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from tests.streams import Peer


PROMPT = [{"type": "text", "text": "use the retry helper"}]


@pytest.mark.parametrize("delivery", ["steer", "queue"])
def test_delivery_round_trips(delivery: str) -> None:
    request = PromptRequest.model_validate({
        "sessionId": "s",
        "prompt": PROMPT,
        "delivery": delivery,
    })

    assert request.delivery == delivery
    assert (
        request.model_dump(mode="json", by_alias=True, exclude_unset=True)["delivery"] == delivery
    )


@pytest.mark.parametrize("payload", [{}, {"delivery": None}])
def test_omitted_or_null_delivery_means_none(payload: dict[str, Any]) -> None:
    request = PromptRequest.model_validate({"sessionId": "s", "prompt": PROMPT, **payload})

    assert request.delivery in (MISSING, None)


@pytest.mark.parametrize("delivery", ["later", "STEER", 1])
def test_unknown_delivery_fails_validation(delivery: object) -> None:
    """The enum is closed: the agent acts on it, so an unknown value is no fallback."""
    with pytest.raises(ValidationError):
        PromptRequest.model_validate({"sessionId": "s", "prompt": PROMPT, "delivery": delivery})


def test_capability_lists_supported_values() -> None:
    caps = PromptCapabilities.model_validate({"delivery": {"steer": {}, "queue": None}})

    assert isinstance(caps.delivery, PromptDeliveryCapabilities)
    assert isinstance(caps.delivery.steer, PromptDeliverySteerCapabilities)
    assert caps.delivery.queue is None


def test_capability_serializes_both_values() -> None:
    caps = PromptCapabilities(
        delivery=PromptDeliveryCapabilities(
            steer=PromptDeliverySteerCapabilities(), queue=PromptDeliveryQueueCapabilities()
        )
    )

    dumped = caps.model_dump(mode="json", by_alias=True, exclude_unset=True)
    assert dumped == {"delivery": {"steer": {}, "queue": {}}}


# --- over a connection ----------------------------------------------------------


class DeliveryAgent(Agent):
    """Records each prompt's delivery and advertises both values."""

    seen: ClassVar[list[object]] = []

    def __init__(self, conn: AgentSideConnection) -> None:
        self.conn = conn

    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        delivery = PromptDeliveryCapabilities(
            steer=PromptDeliverySteerCapabilities(), queue=PromptDeliveryQueueCapabilities()
        )
        session = SessionCapabilities(prompt=PromptCapabilities(delivery=delivery))
        return InitializeResponse(
            protocol_version=2,
            info=Implementation(name="a", version="1"),
            capabilities=AgentCapabilities(session=session),
        )

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        self.seen.append(params.delivery)
        return PromptResponse(message_id=f"m{len(self.seen)}")


@pytest.fixture
async def peer() -> AsyncIterator[Peer]:
    DeliveryAgent.seen = []
    writer, reader, peer = make_streams()
    conn = AgentSideConnection(DeliveryAgent, writer, reader)
    params = {"protocolVersion": 2, "info": {"name": "c", "version": "1"}}
    await peer.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": params})
    init = await asyncio.wait_for(peer.receive(), TIMEOUT)
    assert init["result"]["capabilities"]["session"]["prompt"]["delivery"] == {
        "steer": {},
        "queue": {},
    }
    yield peer
    await conn.close()


async def _prompt(peer: Peer, request_id: int, delivery: object = MISSING) -> dict[str, Any]:
    params: dict[str, Any] = {"sessionId": "s", "prompt": PROMPT}
    if delivery is not MISSING:
        params["delivery"] = delivery
    await peer.send({
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "session/prompt",
        "params": params,
    })
    reply: dict[str, Any] = await asyncio.wait_for(peer.receive(), TIMEOUT)
    assert reply["id"] == request_id
    return reply


async def test_delivery_reaches_the_agent(peer: Peer) -> None:
    await _prompt(peer, 1, "steer")
    await _prompt(peer, 2, "queue")
    await _prompt(peer, 3)

    assert DeliveryAgent.seen[:2] == ["steer", "queue"]
    assert DeliveryAgent.seen[2] in (MISSING, None)


async def test_unknown_delivery_over_the_wire_is_invalid_params(peer: Peer) -> None:
    """Rejected before the agent sees it, so nothing is inserted."""
    reply = await _prompt(peer, 1, "later")

    assert reply["error"]["code"] == -32602
    assert DeliveryAgent.seen == []
