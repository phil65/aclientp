"""Smaller fixes from the 2026-12 review: helpers, bundled clients, tooling."""

import asyncio
from typing import Any

import pytest

from aclientp.agent.acp_requests import ACPRequests, OutputTruncatedError
from aclientp.agent.notifications import ACPNotifications
from aclientp.client.implementations import DefaultACPClient, HeadlessACPClient, NoOpClient
from aclientp.schema import (
    AllowedOutcome,
    PermissionOption,
    RequestPermissionRequest,
    SessionNotification,
    ToolCallStart,
    ToolCallUpdate,
)
from aclientp.task.sender import _find_non_serializable
from aclientp.tool_call_reporter import ToolCallReporter


class _Recorder:
    def __init__(self) -> None:
        self.updates: list[Any] = []

    async def session_update(self, params: SessionNotification) -> None:
        self.updates.append(params.update)


def _reporter(**kwargs: Any) -> tuple[ToolCallReporter, _Recorder]:
    recorder = _Recorder()
    notifications = ACPNotifications(recorder, "s")  # ty: ignore[invalid-argument-type]
    return ToolCallReporter(notifications, "t1", "Run", **kwargs), recorder


async def test_reporter_start_sends_initial_status_and_raw_output() -> None:
    reporter, recorder = _reporter(status="in_progress", raw_output={"n": 1})
    await reporter.start()
    (start,) = recorder.updates
    assert isinstance(start, ToolCallStart)
    assert start.status == "in_progress"
    assert start.raw_output == {"n": 1}


async def test_create_tool_reporter_sends_the_tool_name() -> None:
    recorder = _Recorder()
    notifications = ACPNotifications(recorder, "s")  # ty: ignore[invalid-argument-type]
    reporter = await notifications.create_tool_reporter("t1", "Reading a.py", name="read_file")
    await reporter.complete()
    start, update = recorder.updates
    assert isinstance(start, ToolCallStart)
    assert start.name == "read_file"
    assert start.title == "Reading a.py"
    assert update.status == "completed"


async def test_reporter_replace_replaces_message_and_clears_lists() -> None:
    reporter, recorder = _reporter()
    await reporter.update(message="first", locations=["/a"])
    await reporter.update(message="second", locations=[], replace=True)
    last = recorder.updates[-1].model_dump(by_alias=True, exclude_none=True)
    assert [block["content"]["text"] for block in last["content"]] == ["second"]
    assert last["locations"] == []


async def test_reporter_preserves_state_when_update_is_rejected() -> None:
    """A rejected progress update must not mutate stored state or duplicate on retry."""
    from pydantic import ValidationError

    from aclientp.schema import TextContentBlock

    reporter, recorder = _reporter(status="in_progress")
    await reporter.update(title="Step 1", message="ok", locations=["/a"])
    before_updates = len(recorder.updates)

    with pytest.raises(ValidationError):
        await reporter.update(
            title="Rejected",
            status="completed",
            message="should not stick",
            locations=["/bad"],
            content=[TextContentBlock(text="bare block")],  # type: ignore[list-item]
        )

    assert len(recorder.updates) == before_updates
    assert reporter.title == "Step 1"
    assert reporter.status == "in_progress"
    assert [loc.path for loc in reporter.locations] == ["/a"]
    assert reporter.content == ["ok"]

    # Retrying with valid data appends once with no leftover entries from the failed call.
    await reporter.update(title="Step 2", message="ok 2", locations=["/b"])
    assert reporter.title == "Step 2"
    assert [loc.path for loc in reporter.locations] == ["/a", "/b"]
    assert reporter.content == ["ok", "ok 2"]


async def test_reporter_concurrent_updates_are_not_lost() -> None:
    """Updates whose sends overlap each build on the last committed state."""
    import asyncio

    reporter, recorder = _reporter(status="in_progress")
    await reporter.start()
    original = recorder.session_update

    async def slow_session_update(params: Any) -> None:
        await asyncio.sleep(0.01)
        await original(params)

    recorder.session_update = slow_session_update  # type: ignore[method-assign]
    await asyncio.gather(reporter.update(message="one"), reporter.update(locations=["/a"]))
    assert reporter.content == ["one"]
    assert [loc.path for loc in reporter.locations] == ["/a"]
    last = recorder.updates[-1].model_dump(mode="json", by_alias=True, exclude_none=True)
    assert [loc["path"] for loc in last["locations"]] == ["/a"]
    assert len(last["content"]) == 1


def _permission_request(*kinds: str) -> RequestPermissionRequest:
    options = [
        PermissionOption(option_id=f"o-{kind}", name=kind, kind=kind)  # ty: ignore[invalid-argument-type]
        for kind in kinds
    ]
    return RequestPermissionRequest(
        session_id="s", tool_call=ToolCallUpdate(tool_call_id="t"), options=options
    )


@pytest.mark.parametrize("client_type", [DefaultACPClient, HeadlessACPClient, NoOpClient])
@pytest.mark.parametrize(
    ("offered", "selected"),
    [
        (["reject_once", "allow_once"], "o-allow_once"),
        (["reject_always", "allow_always", "allow_once"], "o-allow_once"),
        (["reject_once", "allow_always"], "o-allow_always"),
        (["reject_once", "reject_always"], None),
        ([], None),
    ],
)
async def test_bundled_clients_grant_permission_whatever_the_order(
    client_type: type[DefaultACPClient | HeadlessACPClient | NoOpClient],
    offered: list[str],
    selected: str | None,
) -> None:
    response = await client_type().request_permission(_permission_request(*offered))
    match response.outcome:
        case AllowedOutcome(option_id=option_id):
            assert option_id == selected
        case outcome:
            assert selected is None
            assert outcome.outcome == "cancelled"


@pytest.mark.parametrize(
    "queued",
    [
        AllowedOutcome(option_id="x"),
        {"outcome": AllowedOutcome(option_id="x")},
        {"outcome": "selected", "optionId": "x"},
    ],
)
async def test_default_client_permission_queue_accepts_models_and_wire_form(
    queued: Any,
) -> None:
    client = DefaultACPClient(permission_outcomes=[queued])
    response = await client.request_permission(_permission_request("allow_once"))
    assert isinstance(response.outcome, AllowedOutcome)
    assert response.outcome.option_id == "x"


async def test_idempotency_store_keeps_a_falsy_custom_backend() -> None:
    from aclientp.v2.idempotency import IdempotencyStore, InMemoryIdempotencyBackend

    class EmptyBackend(InMemoryIdempotencyBackend):
        def __len__(self) -> int:
            return 0

    backend = EmptyBackend()
    assert IdempotencyStore(backend).backend is backend


def test_non_serializable_report_survives_cycles() -> None:
    payload: dict[str, Any] = {"a": [1, object()]}
    payload["self"] = payload
    report = dict(_find_non_serializable(payload))
    assert report["$.self"] == "<cycle>"
    assert "$.a[1]" in report


class _TerminalClient:
    """Answers terminal requests; the command never exits on its own."""

    def __init__(self, *, truncated: bool) -> None:
        self.truncated = truncated
        self.killed = False

    async def create_terminal(self, params: Any) -> Any:
        return type("R", (), {"terminal_id": "term"})()

    async def wait_for_terminal_exit(self, params: Any) -> Any:
        await asyncio.sleep(10)

    async def kill_terminal(self, params: Any) -> None:
        self.killed = True

    async def terminal_output(self, params: Any) -> Any:
        return type("R", (), {"output": "partial", "truncated": self.truncated})()

    async def release_terminal(self, params: Any) -> None:
        return None


async def test_run_command_timeout_zero_times_out() -> None:
    client = _TerminalClient(truncated=False)
    requests = ACPRequests(client, "s")  # ty: ignore[invalid-argument-type]
    output, exit_code = await asyncio.wait_for(requests.run_command("sleep", timeout_seconds=0), 2)
    assert (output, exit_code) == ("partial", None)
    assert client.killed


async def test_run_command_timeout_checks_truncation() -> None:
    requests = ACPRequests(_TerminalClient(truncated=True), "s")  # ty: ignore[invalid-argument-type]
    with pytest.raises(OutputTruncatedError):
        await requests.run_command("sleep", timeout_seconds=0, fail_on_truncation=True)


class _SlowTerminalClient(_TerminalClient):
    """Answers `terminal/create` only when the test says so."""

    def __init__(self) -> None:
        super().__init__(truncated=False)
        self.asked = asyncio.Event()
        self.answer: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self.released: list[str] = []

    async def create_terminal(self, params: Any) -> Any:
        self.asked.set()
        return type("R", (), {"terminal_id": await self.answer})()

    async def release_terminal(self, params: Any) -> None:
        self.released.append(params.terminal_id)


@pytest.mark.parametrize("created", [True, False])
async def test_cancelled_while_the_terminal_is_created_releases_it(created: bool) -> None:
    client = _SlowTerminalClient()
    requests = ACPRequests(client, "s")  # ty: ignore[invalid-argument-type]
    async with asyncio.timeout(4):  # less than ABANDONED_TERMINAL_TIMEOUT
        task = asyncio.create_task(requests.run_command("sleep"))
        await client.asked.wait()
        task.cancel()
        await asyncio.sleep(0)
        if created:
            client.answer.set_result("term")
        else:
            client.answer.set_exception(RuntimeError("not allowed"))
        with pytest.raises(asyncio.CancelledError):
            await task
    assert client.released == (["term"] if created else [])


async def test_cancelled_create_terminal_does_not_wait_forever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("aclientp.agent.acp_requests.ABANDONED_TERMINAL_TIMEOUT", 0.01)
    client = _SlowTerminalClient()
    requests = ACPRequests(client, "s")  # ty: ignore[invalid-argument-type]
    async with asyncio.timeout(4):
        task = asyncio.create_task(requests.create_terminal("sleep"))
        await client.asked.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert client.answer.cancelled()  # the request is cancelled after all


def test_debug_store_logs_the_method_of_answered_requests(tmp_path: Any) -> None:
    from aclientp.task import DebuggingMessageStateStore

    debug_file = tmp_path / "debug.jsonl"
    store = DebuggingMessageStateStore(debug_file=str(debug_file))

    async def run() -> None:
        store.register_outgoing(1, "session/prompt")
        store.resolve_outgoing(1, {})
        rejected = store.register_outgoing(2, "session/new")
        from aclientp import RequestError

        store.reject_outgoing(2, RequestError.internal_error())
        assert isinstance(rejected.exception(), RequestError)

    asyncio.run(run())
    text = debug_file.read_text()
    assert '"unknown"' not in text
    assert text.count("session/prompt") >= 2


def test_constraints_of_the_schema_itself_win_over_nested_ones() -> None:
    from aclientp.schema_reference import _constraints

    schema = {"maxLength": 5, "anyOf": [{"type": "string", "maxLength": 9}, {"type": "null"}]}
    assert _constraints(schema)["max_length"] == 5


def test_github_lists_are_read_past_the_first_page(monkeypatch: pytest.MonkeyPatch) -> None:
    from aclientp import schema_reference

    pages = {1: list(range(100)), 2: list(range(100, 130))}
    calls: list[dict[str, Any]] = []

    def fake_github(endpoint: str, **params: Any) -> Any:
        calls.append(params)
        return pages.get(params["page"], [])

    monkeypatch.setattr(schema_reference, "_github", fake_github)
    assert schema_reference._github_pages("repos/x/commits") == list(range(130))
    assert [c["page"] for c in calls] == [1, 2]


async def test_fetch_agent_prefers_the_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    from aclientp.registry import fetch

    builtin = fetch._BUILTIN_AGENTS[0]
    newer = builtin.model_copy(update={"version": "99.0.0"})

    async def registry() -> Any:
        return type("Registry", (), {"agents": [newer]})()

    monkeypatch.setattr(fetch, "fetch_registry", registry)
    assert await fetch.fetch_agent(builtin.id) is newer

    async def offline() -> Any:
        raise OSError("offline")

    monkeypatch.setattr(fetch, "fetch_registry", offline)
    assert await fetch.fetch_agent(builtin.id) is builtin


async def test_bridge_status_refuses_foreign_origins() -> None:
    from starlette.requests import Request

    from aclientp.bridge import ACPBridge, BridgeSettings

    bridge = ACPBridge(
        command="true", settings=BridgeSettings(allow_origins=["https://ok.example"])
    )

    def request(origin: str) -> Request:
        headers = [(b"origin", origin.encode())]
        return Request({"type": "http", "method": "GET", "path": "/status", "headers": headers})

    assert (await bridge._handle_status(request("https://evil.example"))).status_code == 403
    assert (await bridge._handle_status(request("https://ok.example"))).status_code == 200
