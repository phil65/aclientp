"""**UNSTABLE**: Deduplicating v2 ``session/prompt`` retries by ``idempotencyKey``.

The Client sends the same ``idempotencyKey`` on every attempt of one submission. An
Agent that advertises ``capabilities.session`` MUST insert at most one user message per
key and session, and answer a retry with the ``messageId`` of the message it already
inserted, without starting another turn. It MUST recognize the key for as long as it
retains the message, across connections and restarts, so the record belongs in the
same storage as the session.

Invalid keys (empty, longer than 255 characters, not a string) already fail validation
of :class:`~aclientp.schema.v2.PromptRequest`, which the connection answers with
``-32602``.

:class:`IdempotencyStore` maps ``(session_id, idempotency_key)`` to the ``messageId``
and makes concurrent attempts with the same key share one outcome. Records live in an
:class:`IdempotencyBackend`: :class:`InMemoryIdempotencyBackend` by default, or one
backed by the agent's session storage::

    store = IdempotencyStore(MySessionStorageBackend(storage))


    async def prompt(self, params: PromptRequest) -> PromptResponse:
        async with store.claim(params.session_id, params.idempotency_key) as claim:
            if claim.message_id is not None:  # a retry: already inserted
                return PromptResponse(message_id=claim.message_id)
            message_id = insert_user_message(params)  # may raise: retries fail with it
            await claim.record(message_id)
        start_turn(params.session_id, message_id)
        return PromptResponse(message_id=message_id)

Give each inserted message a new ``messageId``. One derived from the key alone comes back
when the agent has forgotten the key (e.g. that of a command it does not store) and the
prompt is inserted again. Never send keys to the client, e.g. in updates or a replay.

``$/cancel_request`` cancels the handler at whatever it awaits. Once the message is
inserted, the request must succeed, so let nothing interrupt the insertion,
:meth:`PromptClaim.record` and the start of the turn if one of them awaits: run them in a
task of their own and wait for it with :func:`asyncio.shield` (example: "Prompt retries" in
the README). Otherwise a cancellation in between answers ``-32800`` for an inserted message
without a record, and a retry inserts it again.

Limits: ``$/cancel_request`` for an attempt that waits for another one, or still looks up
its key, ends only that request, not the prompt. A retry whose handler has not started when
the first attempt fails is a new submission. A cancelled attempt that is still cleaning up
when its connection closes counts as closed, so a waiting retry takes over.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import anyio
from pydantic import MISSING

from aclientp.exceptions import RequestError
from aclientp.task.supervisor import SHUTDOWN_MESSAGE


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


@runtime_checkable
class IdempotencyBackend(Protocol):
    """Where :class:`IdempotencyStore` keeps its records.

    Back it with the agent's session storage so keys survive a restart, and drop a
    session's records together with the session.
    """

    async def get(self, session_id: str, key: str) -> str | None:
        """The ``messageId`` recorded for ``key`` in the session, or ``None``.

        Raise if the records can't be read: the prompt then fails, and the client can
        retry it. ``None`` would insert it again if it was recorded.
        """
        ...

    async def put(self, session_id: str, key: str, message_id: str) -> None:
        """Record ``message_id`` as the message inserted for ``key`` in the session."""
        ...


class InMemoryIdempotencyBackend:
    """Records kept in memory: enough for live-only sessions, lost on restart."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, str]] = {}

    async def get(self, session_id: str, key: str) -> str | None:
        return self._records.get(session_id, {}).get(key)

    async def put(self, session_id: str, key: str, message_id: str) -> None:
        self._records.setdefault(session_id, {})[key] = message_id

    def forget_session(self, session_id: str) -> None:
        """Drop the records of a session (e.g. when it is deleted)."""
        self._records.pop(session_id, None)


@dataclass
class PromptClaim:
    """One attempt of a ``session/prompt`` submission, held by :meth:`IdempotencyStore.claim`."""

    session_id: str
    key: str | None
    """The ``idempotencyKey``; ``None`` when the request had none (no deduplication)."""

    message_id: str | None
    """The message already inserted for this key (the attempt is a retry), else ``None``."""

    _store: IdempotencyStore = field(repr=False)

    @property
    def is_retry(self) -> bool:
        """Whether a message was already inserted for this key."""
        return self.message_id is not None

    async def record(self, message_id: str) -> None:
        """Record the inserted message; call it before answering the request.

        Without a key there is nothing to record. Raises ``RuntimeError`` for a retry,
        which must not insert a second message.
        """
        if self.message_id is not None:
            msg = f"idempotency key already recorded for message {self.message_id!r}"
            raise RuntimeError(msg)
        if self.key is not None:
            await self._store.backend.put(self.session_id, self.key, message_id)
        self.message_id = message_id


@dataclass
class _Attempt:
    """The attempt that holds a key; others with the key wait for its end."""

    ended: anyio.Event = field(default_factory=anyio.Event)
    error: Exception | None = None
    """Why it inserted nothing: the outcome of the attempts that waited, too."""


class IdempotencyStore:
    """Maps ``(session_id, idempotency_key)`` to the ``messageId`` inserted for it."""

    def __init__(self, backend: IdempotencyBackend | None = None) -> None:
        # `is None`: a custom backend may be falsy (e.g. a mapping that is empty yet).
        self.backend: IdempotencyBackend = (
            InMemoryIdempotencyBackend() if backend is None else backend
        )
        self._running: dict[tuple[str, str], _Attempt] = {}

    async def lookup(self, session_id: str, key: str) -> str | None:
        """The ``messageId`` recorded for ``key`` in the session, or ``None``."""
        return await self.backend.get(session_id, key)

    @asynccontextmanager
    async def claim(
        self, session_id: str, key: str | MISSING | None
    ) -> AsyncGenerator[PromptClaim]:
        """Hold ``key`` for one attempt; ``claim.message_id`` is set for a retry.

        An attempt that arrives while another one with the same key and session is still
        inserting waits for it and shares its outcome, as v2 requires: the ``messageId``,
        or the error the body raised before :meth:`PromptClaim.record` (``-32800`` if it
        was cancelled, e.g. by ``$/cancel_request``). Nothing is recorded then, and a
        later attempt is a new submission. If the attempt ends without an outcome, the
        next one takes over: its connection closed, the backend could not look up the key,
        or the body neither recorded a message nor raised. ``MISSING`` and ``None`` mean
        no key: the claim never deduplicates.
        """
        if key is MISSING or key is None:
            yield PromptClaim(session_id, None, None, self)
            return
        slot = (session_id, key)
        while (running := self._running.get(slot)) is not None:
            await running.ended.wait()
            if running.error is not None:
                raise running.error
        attempt = self._running[slot] = _Attempt()
        try:
            # Failed or cancelled, this is no outcome of the prompt: it may be recorded.
            recorded = await self.backend.get(session_id, key)
            claim = PromptClaim(session_id, key, recorded, self)
            try:
                yield claim
            except asyncio.CancelledError as exc:
                # The end of the connection is no outcome: a retry on the next one goes on.
                if claim.message_id is None and exc.args != (SHUTDOWN_MESSAGE,):
                    attempt.error = RequestError.request_cancelled()
                raise
            except Exception as exc:
                if claim.message_id is None:
                    attempt.error = exc
                raise
        finally:
            del self._running[slot]
            attempt.ended.set()
