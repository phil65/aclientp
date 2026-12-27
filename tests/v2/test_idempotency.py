"""Tests for v2 prompt deduplication by ``idempotencyKey`` (upstream #2847)."""

import asyncio
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import MISSING, ValidationError
import pytest

from aclientp.exceptions import RequestError
from aclientp.schema.v2 import (
    Implementation,
    InitializeRequest,
    InitializeResponse,
    PromptRequest,
    PromptResponse,
)
from aclientp.v2.agent import Agent, AgentSideConnection
from aclientp.v2.idempotency import (
    IdempotencyBackend,
    IdempotencyStore,
    InMemoryIdempotencyBackend,
)
from tests.streams import TIMEOUT, make_streams


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from tests.streams import Peer


# --- the store ------------------------------------------------------------------


async def test_retry_returns_the_recorded_message() -> None:
    store = IdempotencyStore()
    async with store.claim("s", "k") as claim:
        assert not claim.is_retry
        await claim.record("m1")
    async with store.claim("s", "k") as retry:
        assert retry.is_retry
        assert retry.message_id == "m1"
        with pytest.raises(RuntimeError):
            await retry.record("m2")
    assert await store.lookup("s", "k") == "m1"


async def test_keys_are_scoped_to_the_session_and_case_sensitive() -> None:
    store = IdempotencyStore()
    async with store.claim("s", "k") as claim:
        await claim.record("m1")
    for session, key in (("other", "k"), ("s", "K")):
        async with store.claim(session, key) as claim:
            assert claim.message_id is None


@pytest.mark.parametrize("key", [None, MISSING])
async def test_no_key_never_deduplicates(key: Any) -> None:
    store = IdempotencyStore()
    for message_id in ("m1", "m2"):
        async with store.claim("s", key) as claim:
            assert not claim.is_retry
            await claim.record(message_id)


async def test_failed_attempt_records_nothing() -> None:
    store = IdempotencyStore()
    with pytest.raises(ValueError, match="insert failed"):
        async with store.claim("s", "k"):
            raise ValueError("insert failed")
    async with store.claim("s", "k") as claim:
        assert not claim.is_retry


async def test_concurrent_attempts_insert_once() -> None:
    store = IdempotencyStore()
    inserted: list[str] = []

    async def attempt(n: int) -> str:
        async with store.claim("s", "k") as claim:
            if claim.message_id is not None:
                return claim.message_id
            await asyncio.sleep(0.01)  # the other attempts arrive meanwhile
            inserted.append(f"m{n}")
            await claim.record(f"m{n}")
            return f"m{n}"

    results = await asyncio.gather(*(attempt(n) for n in range(5)))

    assert inserted == ["m0"]
    assert set(results) == {"m0"}
    assert store._running == {}  # released


async def test_a_waiting_retry_shares_the_error_of_the_first_attempt() -> None:
    """E.g. a held prompt that ``session/cancel`` drops: a retry must not insert it."""
    store = IdempotencyStore()
    holding, dropped = asyncio.Event(), asyncio.Event()

    async def first() -> None:
        async with store.claim("s", "k"):
            holding.set()
            await dropped.wait()
            raise RequestError.request_cancelled()

    async def retry() -> None:
        async with store.claim("s", "k"):
            pytest.fail("the retry became a new submission")

    attempts = [asyncio.create_task(first())]
    await holding.wait()
    attempts += [asyncio.create_task(retry()) for _ in range(2)]
    await asyncio.sleep(0)
    dropped.set()
    outcomes = await asyncio.wait_for(asyncio.gather(*attempts, return_exceptions=True), TIMEOUT)

    assert [getattr(outcome, "code", outcome) for outcome in outcomes] == [-32800] * 3
    async with store.claim("s", "k") as later:  # The key stays unused
        assert not later.is_retry


async def test_a_retry_shares_the_cancellation_by_the_agent() -> None:
    """The first request is answered with ``-32800`` then, whoever cancelled it."""
    store = IdempotencyStore()
    holding, dropped = asyncio.Event(), asyncio.Event()

    async def first() -> None:
        async with store.claim("s", "k"):
            holding.set()
            await dropped.wait()
            raise asyncio.CancelledError

    async def retry() -> None:
        async with store.claim("s", "k"):
            pytest.fail("the retry became a new submission")

    attempts = [asyncio.create_task(first())]
    await holding.wait()
    attempts.append(asyncio.create_task(retry()))
    await asyncio.sleep(0)
    dropped.set()
    cancelled, shared = await asyncio.gather(*attempts, return_exceptions=True)

    assert isinstance(cancelled, asyncio.CancelledError)
    assert isinstance(shared, RequestError)
    assert shared.code == -32800


@pytest.mark.parametrize("failure", ["cancelled", "backend error"])
async def test_an_unfinished_lookup_is_no_outcome(failure: str) -> None:
    """The key may be recorded: the next attempt looks it up itself."""
    looking, broken = asyncio.Event(), asyncio.Event()

    class SlowBackend(InMemoryIdempotencyBackend):
        async def get(self, session_id: str, key: str) -> str | None:
            if not looking.is_set():
                looking.set()
                await broken.wait()
                raise OSError("storage is gone")
            return await super().get(session_id, key)

    store = IdempotencyStore(SlowBackend())
    await store.backend.put("s", "k", "m0")

    async def attempt() -> str | None:
        async with store.claim("s", "k") as claim:
            return claim.message_id

    first = asyncio.create_task(attempt())
    await looking.wait()
    retry = asyncio.create_task(attempt())
    await asyncio.sleep(0)
    if failure == "cancelled":
        first.cancel()
    else:
        broken.set()
    outcome, message_id = await asyncio.gather(first, retry, return_exceptions=True)

    assert isinstance(outcome, asyncio.CancelledError if failure == "cancelled" else OSError)
    assert message_id == "m0"


async def test_an_error_after_the_insertion_is_not_shared() -> None:
    store = IdempotencyStore()
    recorded, fail = asyncio.Event(), asyncio.Event()

    async def first() -> None:
        async with store.claim("s", "k") as claim:
            await claim.record("m1")
            recorded.set()
            await fail.wait()
            raise ValueError("turn failed")

    async def retry() -> str | None:
        async with store.claim("s", "k") as claim:
            return claim.message_id

    attempts = [asyncio.create_task(first())]
    await recorded.wait()
    attempts.append(asyncio.create_task(retry()))
    await asyncio.sleep(0)
    fail.set()
    error, message_id = await asyncio.gather(*attempts, return_exceptions=True)

    assert isinstance(error, ValueError)
    assert message_id == "m1"


async def test_custom_backend_survives_a_new_store() -> None:
    class DictBackend:  # e.g. the agent's session storage
        def __init__(self, data: dict[tuple[str, str], str]) -> None:
            self.data = data

        async def get(self, session_id: str, key: str) -> str | None:
            return self.data.get((session_id, key))

        async def put(self, session_id: str, key: str, message_id: str) -> None:
            self.data[session_id, key] = message_id

    persisted: dict[tuple[str, str], str] = {}
    assert isinstance(DictBackend(persisted), IdempotencyBackend)
    async with IdempotencyStore(DictBackend(persisted)).claim("s", "k") as claim:
        await claim.record("m1")

    restarted = IdempotencyStore(DictBackend(persisted))

    assert await restarted.lookup("s", "k") == "m1"


async def test_in_memory_backend_forgets_a_session() -> None:
    backend = InMemoryIdempotencyBackend()
    await backend.put("s", "k", "m1")
    backend.forget_session("s")
    assert await backend.get("s", "k") is None


# --- key validation -------------------------------------------------------------


@pytest.mark.parametrize("key", ["", "x" * 256, 42, ["k"]])
def test_invalid_keys_fail_validation(key: object) -> None:
    with pytest.raises(ValidationError):
        PromptRequest.model_validate({
            "sessionId": "s",
            "prompt": [{"type": "text", "text": "hi"}],
            "idempotencyKey": key,
        })


@pytest.mark.parametrize("key", ["k", "x" * 255, "é" * 255, None])
def test_valid_keys(key: str | None) -> None:
    request = PromptRequest.model_validate({
        "sessionId": "s",
        "prompt": [{"type": "text", "text": "hi"}],
        "idempotencyKey": key,
    })
    assert request.idempotency_key == key


# --- over a connection ----------------------------------------------------------


class DedupAgent(Agent):
    """Inserts one message per key, like an agent advertising ``capabilities.session``."""

    store: ClassVar[IdempotencyStore] = IdempotencyStore()
    turns: ClassVar[list[str]] = []

    def __init__(self, conn: AgentSideConnection) -> None:
        self.conn = conn

    async def initialize(self, params: InitializeRequest) -> InitializeResponse:
        return InitializeResponse(protocol_version=2, info=Implementation(name="a", version="1"))

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        async with self.store.claim(params.session_id, params.idempotency_key) as claim:
            if claim.message_id is not None:
                return PromptResponse(message_id=claim.message_id)
            message_id = f"m{len(self.turns)}"
            await claim.record(message_id)
        self.turns.append(message_id)
        return PromptResponse(message_id=message_id)


@pytest.fixture
async def peer() -> AsyncIterator[Peer]:
    DedupAgent.store = IdempotencyStore()
    DedupAgent.turns = []
    writer, reader, peer = make_streams()
    conn = AgentSideConnection(DedupAgent, writer, reader)
    params = {"protocolVersion": 2, "info": {"name": "c", "version": "1"}}
    await peer.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": params})
    await asyncio.wait_for(peer.receive(), TIMEOUT)
    yield peer
    await conn.close()


async def _prompt(peer: Peer, request_id: int, key: object = MISSING) -> dict[str, Any]:
    params: dict[str, Any] = {"sessionId": "s", "prompt": [{"type": "text", "text": "hi"}]}
    if key is not MISSING:
        params["idempotencyKey"] = key
    await peer.send({
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "session/prompt",
        "params": params,
    })
    reply: dict[str, Any] = await asyncio.wait_for(peer.receive(), TIMEOUT)
    assert reply["id"] == request_id
    return reply


async def test_retry_over_the_wire_returns_the_original_message(peer: Peer) -> None:
    first = await _prompt(peer, 1, "key-1")
    retry = await _prompt(peer, 2, "key-1")
    other = await _prompt(peer, 3, "key-2")

    assert first["result"] == retry["result"] == {"messageId": "m0"}
    assert other["result"] == {"messageId": "m1"}
    assert DedupAgent.turns == ["m0", "m1"]


@pytest.mark.parametrize("key", ["", "x" * 256, 7])
async def test_invalid_key_over_the_wire_is_invalid_params(peer: Peer, key: object) -> None:
    reply = await _prompt(peer, 1, key)

    assert reply["error"]["code"] == -32602
    assert DedupAgent.turns == []


class HoldingAgent(DedupAgent):
    """Holds each prompt, as during a running turn, until ``release`` is set."""

    holding: ClassVar[asyncio.Event]
    release: ClassVar[asyncio.Event]

    async def prompt(self, params: PromptRequest) -> PromptResponse:
        async with self.store.claim(params.session_id, params.idempotency_key) as claim:
            if claim.message_id is not None:
                return PromptResponse(message_id=claim.message_id)
            self.holding.set()
            await self.release.wait()
            await claim.record("m0")
        self.turns.append("m0")
        return PromptResponse(message_id="m0")


async def _holding_connection() -> tuple[AgentSideConnection, Peer]:
    writer, reader, peer = make_streams()
    conn = AgentSideConnection(HoldingAgent, writer, reader)
    params = {"protocolVersion": 2, "info": {"name": "c", "version": "1"}}
    await peer.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": params})
    await asyncio.wait_for(peer.receive(), TIMEOUT)
    return conn, peer


@pytest.fixture
def holding_agent() -> None:
    HoldingAgent.store = IdempotencyStore()
    HoldingAgent.turns = []
    HoldingAgent.holding = asyncio.Event()
    HoldingAgent.release = asyncio.Event()


async def _send_prompt(peer: Peer, request_id: int) -> None:
    prompt = [{"type": "text", "text": "hi"}]
    params = {"sessionId": "s", "prompt": prompt, "idempotencyKey": "k"}
    message = {"jsonrpc": "2.0", "id": request_id, "method": "session/prompt", "params": params}
    await peer.send(message)


@pytest.mark.usefixtures("holding_agent")
async def test_cancel_request_answers_the_waiting_retry_too() -> None:
    conn, peer = await _holding_connection()
    try:
        await _send_prompt(peer, 1)
        await asyncio.wait_for(HoldingAgent.holding.wait(), TIMEOUT)
        await _send_prompt(peer, 2)
        await asyncio.sleep(0.05)  # Its handler waits for the first one now
        await peer.send({
            "jsonrpc": "2.0",
            "method": "$/cancel_request",
            "params": {"requestId": 1},
        })
        replies = [await asyncio.wait_for(peer.receive(), TIMEOUT) for _ in range(2)]
    finally:
        await conn.close()

    assert {reply["id"]: reply["error"]["code"] for reply in replies} == {1: -32800, 2: -32800}
    assert HoldingAgent.turns == []


@pytest.mark.usefixtures("holding_agent")
async def test_a_retry_on_the_next_connection_outlives_the_first_one() -> None:
    first, first_peer = await _holding_connection()
    second, second_peer = await _holding_connection()
    try:
        await _send_prompt(first_peer, 1)
        await asyncio.wait_for(HoldingAgent.holding.wait(), TIMEOUT)
        await _send_prompt(second_peer, 1)
        await asyncio.sleep(0.05)  # Its handler waits for the first one now
        await first.close()
        HoldingAgent.release.set()
        reply = await asyncio.wait_for(second_peer.receive(), TIMEOUT)
    finally:
        await first.close()
        await second.close()

    assert reply["result"] == {"messageId": "m0"}
    assert HoldingAgent.turns == ["m0"]
