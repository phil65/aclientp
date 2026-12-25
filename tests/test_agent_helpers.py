"""Agent-side helpers and the bundled clients' file and terminal handling."""

import asyncio
import datetime as dt
import signal
import sys
from typing import TYPE_CHECKING, Any

import pytest

from aclientp.agent.connection import AgentSideConnection
from aclientp.agent.notifications import ACPNotifications
from aclientp.client.implementations import DefaultACPClient, HeadlessACPClient
from aclientp.client.implementations._lines import select_lines
from aclientp.client.implementations.headless_client import _exit_status
from aclientp.schema import (
    ReadTextFileRequest,
    SessionNotification,
    ToolCallProgress,
    ToolCallStart,
)
from aclientp.tool_call_state import ToolCallState
from tests.streams import make_streams


if TYPE_CHECKING:
    from pathlib import Path


class _Recorder:
    def __init__(self) -> None:
        self.updates: list[SessionNotification] = []

    async def session_update(self, params: SessionNotification) -> None:
        self.updates.append(params)


async def _sent_update(**kwargs: Any) -> dict[str, Any]:
    recorder = _Recorder()
    notifications = ACPNotifications(recorder, "s")  # ty: ignore[invalid-argument-type]
    method = kwargs.pop("method")
    await getattr(notifications, method)("t1", **kwargs)
    (notification,) = recorder.updates
    assert isinstance(notification.update, ToolCallProgress)
    return notification.update.model_dump(mode="json", by_alias=True, exclude_none=True)


async def test_tool_call_progress_without_content_keeps_the_shown_content() -> None:
    update = await _sent_update(method="tool_call_progress", status="in_progress")
    assert "content" not in update


async def test_tool_call_update_with_empty_content_clears_it() -> None:
    update = await _sent_update(method="tool_call_update", content=[])
    assert update["content"] == []


async def test_tool_call_state_sends_the_tool_name() -> None:
    # Upstream: 8bed149 (python-sdk keeps `name` in its session snapshots; clients can only
    # keep it if the agent sends it).
    recorder = _Recorder()
    notifications = ACPNotifications(recorder, "s")  # ty: ignore[invalid-argument-type]
    state = ToolCallState(notifications, "t1", "read_file", "Read a.txt", "read", {"path": "a.txt"})
    await state.start()
    (notification,) = recorder.updates
    assert isinstance(notification.update, ToolCallStart)
    assert notification.update.name == "read_file"
    assert notification.update.title == "Read a.txt"


async def test_tool_call_state_keeps_has_content_on_failure_and_allows_explicit_clear() -> None:
    from pydantic import ValidationError

    from aclientp.schema import ContentToolCallContent, TextContentBlock

    recorder = _Recorder()
    notifications = ACPNotifications(recorder, "s")  # ty: ignore[invalid-argument-type]
    state = ToolCallState(notifications, "t1", "read_file", "Read a.txt", "read", {"path": "a.txt"})
    await state.start()

    with pytest.raises(ValidationError):
        await state.update(content=[TextContentBlock(text="bare")])  # type: ignore[list-item]
    assert state.has_content is False

    await state.update(content=[ContentToolCallContent.text("hello")], locations=["/a"])
    assert state.has_content is True

    await state.update(content=[], locations=[])
    assert state.has_content is False
    last = recorder.updates[-1].update.model_dump(mode="json", by_alias=True, exclude_none=True)
    assert last["content"] == []
    assert last["locations"] == []


async def test_agent_side_sends_json_values_in_any_typed_fields() -> None:
    """`raw_output` is `Any`: a datetime in it must be sent as JSON, not fail to encode."""
    writer, reader, peer = make_streams()
    conn = AgentSideConnection(lambda _conn: object(), writer, reader)  # ty: ignore[invalid-argument-type]
    when = dt.datetime(2026, 1, 2, tzinfo=dt.UTC)
    update = ToolCallProgress(tool_call_id="t1", raw_output={"when": when})
    await conn.session_update(SessionNotification(session_id="s", update=update))

    message = await peer.receive()

    assert message["params"]["update"]["rawOutput"] == {"when": "2026-01-02T00:00:00Z"}
    await conn.close()


@pytest.mark.parametrize(
    ("line", "limit", "expected"),
    [
        (None, None, "a\nb\nc\n"),
        (2, None, "b\nc\n"),
        (None, 0, ""),
        (2, 1, "b\n"),
        (0, 1, "a\n"),
    ],
)
def test_select_lines(line: int | None, limit: int | None, expected: str) -> None:
    assert select_lines("a\nb\nc\n", line, limit) == expected


async def test_in_memory_default_client_applies_line_and_limit() -> None:
    client = DefaultACPClient(allow_file_operations=True, use_real_files=False)
    client.files["/f"] = "a\nb\nc\n"
    request = ReadTextFileRequest(session_id="s", path="/f", line=2, limit=1)
    assert (await client.read_text_file(request)).content == "b\n"


def test_select_lines_splits_only_on_lf_crlf_cr() -> None:
    """select_lines ignores Unicode/control line breaks that editors do not count (#36)."""
    content = "a = 'x\u2028y'\r\nb = '\f\x0b\u0085\u2029'\nc = 3\rd = 4\n"
    assert select_lines(content, 1, 1) == "a = 'x\u2028y'\r\n"
    assert select_lines(content, 2, 1) == "b = '\f\x0b\u0085\u2029'\n"
    assert select_lines(content, 3, 1) == "c = 3\r"
    assert select_lines(content, 4, 1) == "d = 4\n"


@pytest.mark.parametrize("client_kind", ["headless", "default"])
async def test_bundled_clients_preserve_crlf_and_editor_line_numbers(
    tmp_path: Path, client_kind: str
) -> None:
    """Bundled clients preserve CRLF/CR/LF on read+write and count editor lines (#36)."""
    from aclientp.schema import WriteTextFileRequest

    client: DefaultACPClient | HeadlessACPClient = (
        HeadlessACPClient(working_dir=tmp_path, allow_file_operations=True)
        if client_kind == "headless"
        else DefaultACPClient(allow_file_operations=True, use_real_files=True)
    )
    path = tmp_path / "sample.txt"
    path.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    read_res = await client.read_text_file(ReadTextFileRequest(session_id="s", path=str(path)))
    assert read_res.content == "one\r\ntwo\r\nthree\r\n"

    await client.write_text_file(
        WriteTextFileRequest(
            session_id="s", path=str(path), content=read_res.content.replace("two", "2")
        )
    )
    assert path.read_bytes() == b"one\r\n2\r\nthree\r\n"

    path.write_bytes("a = 'x\u2028y'\nb = '\f'\nc = 3\n".encode())
    line2 = await client.read_text_file(
        ReadTextFileRequest(session_id="s", path=str(path), line=2, limit=1)
    )
    line3 = await client.read_text_file(
        ReadTextFileRequest(session_id="s", path=str(path), line=3, limit=1)
    )
    assert line2.content == "b = '\f'\n"
    assert line3.content == "c = 3\n"


def test_exit_status_maps_negative_codes_to_signals() -> None:
    assert _exit_status(0, None) == (0, None)
    assert _exit_status(3, None) == (3, None)
    assert _exit_status(-signal.SIGTERM, None) == (None, "SIGTERM")
    assert _exit_status(None, None) == (None, None)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
async def test_headless_terminal_reports_exit_status_and_signals(tmp_path: Path) -> None:
    from aclientp.schema import (
        CreateTerminalRequest,
        TerminalOutputRequest,
        WaitForTerminalExitRequest,
    )

    client = HeadlessACPClient(working_dir=tmp_path, allow_file_operations=True)
    done = await client.create_terminal(
        CreateTerminalRequest(session_id="s", command="sh", args=["-c", "exit 3"])
    )
    wait = WaitForTerminalExitRequest(session_id="s", terminal_id=done.terminal_id)
    assert (await client.wait_for_terminal_exit(wait)).exit_code == 3
    output = await client.terminal_output(
        TerminalOutputRequest(session_id="s", terminal_id=done.terminal_id)
    )
    assert output.exit_status is not None
    assert output.exit_status.exit_code == 3

    killed = await client.create_terminal(
        CreateTerminalRequest(session_id="s", command="sh", args=["-c", "kill -TERM $$"])
    )
    wait = WaitForTerminalExitRequest(session_id="s", terminal_id=killed.terminal_id)
    response = await asyncio.wait_for(client.wait_for_terminal_exit(wait), 10)
    assert response.exit_code is None  # Not -15: ACP's exit code is a uint32
    assert response.signal == "SIGTERM"
    await client.cleanup()


async def test_debug_mock_agent_answers_like_an_acp_agent() -> None:
    from aclientp.agent.implementations.debug_server.mock_agent import MockAgent
    from aclientp.agent.implementations.debug_server.models import DebugState
    from aclientp.exceptions import RequestError
    from aclientp.schema import (
        LoadSessionRequest,
        SetSessionConfigOptionRequest,
        SetSessionConfigOptionResponse,
    )

    agent = MockAgent(DebugState())
    with pytest.raises(RequestError) as exc_info:
        await agent.load_session(LoadSessionRequest(session_id="nope", cwd="/"))
    assert exc_info.value.code == -32002
    request = SetSessionConfigOptionRequest(session_id="s", config_id="c", value="v")
    response = await agent.set_session_config_option(request)
    assert isinstance(response, SetSessionConfigOptionResponse)
