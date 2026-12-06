"""A slow client's commands time out as timeouts, not as missing files."""

from typing import Any
from unittest.mock import AsyncMock

import pytest

from aclientp.filesystem import ACPFileSystem


def _filesystem(output: str, exit_code: int | None, **kwargs: Any) -> tuple[ACPFileSystem, Any]:
    fs = ACPFileSystem(client=AsyncMock(), session_id="s", **kwargs)
    run_command = AsyncMock(return_value=(output, exit_code))
    fs.requests.run_command = run_command  # type: ignore[method-assign]
    return fs, run_command


async def test_a_listing_that_times_out_raises_timeout_error() -> None:
    fs, _ = _filesystem("", None)  # The client killed the command: no exit code
    with pytest.raises(TimeoutError, match="did not finish"):
        await fs._ls("/project/.claude/skills")


async def test_a_failing_listing_is_still_a_missing_directory() -> None:
    fs, _ = _filesystem("ls: cannot access", 2)
    with pytest.raises(FileNotFoundError):
        await fs._ls("/nowhere")


async def test_checks_that_time_out_raise_instead_of_answering() -> None:
    fs, _ = _filesystem("", None)
    for check in (fs._info, fs._exists, fs._isdir, fs._isfile):
        with pytest.raises(TimeoutError):
            await check("/project/file.txt")


async def test_commands_get_the_configured_timeout() -> None:
    fs, run_command = _filesystem("", 2, command_timeout=90)
    with pytest.raises(FileNotFoundError):
        await fs._ls("/nowhere")
    assert run_command.await_args.kwargs["timeout_seconds"] == 90
    fs, run_command = _filesystem("", 2)
    with pytest.raises(FileNotFoundError):
        await fs._ls("/nowhere")
    assert run_command.await_args.kwargs["timeout_seconds"] == 30
