"""Spawning stdio agents with `spawn_stdio_transport`."""

import errno
import signal
import sys

import anyio
import pytest

from aclientp.client.connection import ClientSideConnection
from aclientp.client.implementations import NoOpClient
from aclientp.transports import _shutdown_process, spawn_stdio_transport


TIMEOUT = 20

SCRIPT = """
import sys

import anyio
sys.stderr.write("first line\\nsecond ")
sys.stderr.flush()
sys.stderr.write("line\\ncrashed without newline")
sys.stderr.flush()
sys.stdin.read()
"""


async def test_on_stderr_gets_every_line_including_the_last() -> None:
    lines: list[str] = []
    async with spawn_stdio_transport(sys.executable, "-c", SCRIPT, on_stderr=lines.append) as (
        _reader,
        _writer,
        process,
    ):
        pass

    assert process.returncode == 0
    assert lines == ["first line", "second line", "crashed without newline"]


async def test_unread_stderr_is_drained_so_the_agent_never_blocks() -> None:
    # 1 MiB on stderr: far more than a pipe buffer. Without draining, the child would
    # block on write and never read stdin / exit.
    script = "import sys; sys.stderr.write('x' * (1 << 20)); sys.stderr.flush(); sys.stdin.read()"
    with anyio.fail_after(10):
        async with spawn_stdio_transport(sys.executable, "-c", script) as (_r, _w, process):
            await anyio.sleep(0.5)
    assert process.returncode == 0


async def test_child_is_stopped_when_the_caller_is_cancelled() -> None:
    script = "import time; time.sleep(30)"
    # The deadline starts inside the block: a slow spawn must not cancel __aenter__.
    with anyio.CancelScope() as scope:
        async with spawn_stdio_transport(sys.executable, "-c", script, shutdown_timeout=0.5) as (
            _r,
            _w,
            process,
        ):
            scope.deadline = anyio.current_time() + 0.2
            await anyio.sleep(30)
    assert scope.cancelled_caught
    assert process.returncode is not None


async def test_spawned_agent_is_stopped_when_the_caller_is_cancelled() -> None:
    from aclientp.client.implementations.noop_client import NoOpClient
    from aclientp.stdio import spawn_agent_process

    script = "import time; time.sleep(30)"
    spawned = spawn_agent_process(lambda _agent: NoOpClient(), sys.executable, "-c", script)
    with anyio.CancelScope() as scope:
        async with spawned as (_conn, process):
            scope.deadline = anyio.current_time() + 0.2
            await anyio.sleep(30)
    assert scope.cancelled_caught
    assert process.returncode is not None


async def test_stderr_progress_with_carriage_returns_is_split_into_lines() -> None:
    script = (
        # Bytes: text-mode stderr would translate \n to \r\n on Windows.
        "import sys\n"
        "err = sys.stderr.buffer\n"
        "for i in range(3):\n"
        "    err.write(f'progress {i}\\r'.encode()); err.flush()\n"
        "err.write(b'done\\r\\nnext\\n'); err.flush()\n"
        "sys.stdin.read()\n"
    )
    lines: list[str] = []
    async with spawn_stdio_transport(sys.executable, "-c", script, on_stderr=lines.append):
        pass
    assert lines == ["progress 0", "progress 1", "progress 2", "done", "next"]


async def test_stderr_partial_line_is_bounded() -> None:
    from aclientp.transports import MAX_STDERR_LINE_BYTES

    size = MAX_STDERR_LINE_BYTES * 3
    script = f"import sys; sys.stderr.write('x' * {size}); sys.stderr.flush(); sys.stdin.read()"
    lines: list[str] = []
    async with spawn_stdio_transport(sys.executable, "-c", script, on_stderr=lines.append):
        await anyio.sleep(0.5)
    assert sum(len(line) for line in lines) == size
    assert all(len(line) <= MAX_STDERR_LINE_BYTES * 2 for line in lines)


class _ExitingProcess:
    """A child that exits on its own right after the graceful wait timed out."""

    stdin = None

    def __init__(self) -> None:
        self.waits = 0

    async def wait(self) -> int:
        self.waits += 1
        if self.waits == 1:
            await anyio.sleep(10)  # Times out
        return 0

    def terminate(self) -> None:
        raise ProcessLookupError

    def kill(self) -> None:
        raise ProcessLookupError


async def test_shutdown_tolerates_a_child_that_already_exited() -> None:
    process = _ExitingProcess()
    await _shutdown_process(process, 0.01)  # ty: ignore[invalid-argument-type]
    assert process.waits == 2


async def test_writer_aclose_half_closes_stdin_and_wait_returns_exit_code() -> None:
    script = (
        "import sys\n"
        "data = sys.stdin.read()\n"
        "sys.stdout.write(data)\n"
        "sys.stdout.flush()\n"
        "sys.exit(7)\n"
    )
    async with spawn_stdio_transport(sys.executable, "-c", script) as (reader, writer, process):
        await writer.send(b'{"hello":"world"}\n')
        await writer.aclose()
        reply = await reader.receive()
        assert reply == b'{"hello":"world"}\n'
        assert await process.wait() == 7
        assert process.returncode == 7


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal exit codes")
async def test_process_wait_reports_negative_signal_returncode() -> None:
    script = "import time; time.sleep(30)"
    async with spawn_stdio_transport(sys.executable, "-c", script) as (_r, _w, process):
        process.send_signal(signal.SIGTERM)
        code = await process.wait()
        assert code == -signal.SIGTERM
        assert process.returncode == -signal.SIGTERM


async def test_spawn_env_none_removes_inherited_var() -> None:
    script = (
        "import json, os\n"
        'print(json.dumps({"home": os.environ.get("HOME"), "x": os.environ.get("X")}), flush=True)'
    )
    async with spawn_stdio_transport(
        sys.executable,
        "-c",
        script,
        env={"HOME": None, "X": "1"},
    ) as (reader, _writer, process):
        raw = await reader.receive()
        assert b'"home": null' in raw
        assert b'"x": "1"' in raw
        assert await process.wait() == 0


async def test_spawn_missing_command_raises_file_not_found_with_errno() -> None:
    with pytest.raises(FileNotFoundError) as exc_info:
        async with spawn_stdio_transport("definitely-nonexistent-aclientp-binary-xyz"):
            pass
    if sys.platform != "win32":
        assert exc_info.value.errno == errno.ENOENT


SIZED_ANSWERS = """
import json, sys

for line in sys.stdin:
    message = json.loads(line)
    result = {"protocolVersion": 1}
    if message["method"] != "initialize":
        result = {"data": "x" * message["params"]["size"]}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
"""


async def test_large_response_arrives() -> None:
    size = 17 << 20  # More than the 16 MiB that stdiorpc accepts by default
    spawned = spawn_stdio_transport(sys.executable, "-c", SIZED_ANSWERS)
    with anyio.fail_after(TIMEOUT):
        async with (
            spawned as (reader, writer, _process),
            ClientSideConnection(NoOpClient(), writer, reader) as conn,
        ):
            result = await conn.ext_method("_read", {"size": size})
    assert len(result["data"]) == size


async def test_too_large_response_fails_its_request(caplog: pytest.LogCaptureFixture) -> None:
    spawned = spawn_stdio_transport(sys.executable, "-c", SIZED_ANSWERS, max_message_bytes=1000)
    with anyio.fail_after(TIMEOUT):
        async with (
            spawned as (reader, writer, process),
            ClientSideConnection(NoOpClient(), writer, reader) as conn,
        ):
            assert await conn.ext_method("_read", {"size": 10}) == {"data": "x" * 10}
            with pytest.raises(ConnectionError):
                await conn.ext_method("_read", {"size": 1000})
    assert process.returncode == 0
    assert "(oversized)" in caplog.text


async def test_output_that_is_not_utf8_does_not_end_the_connection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = "import sys; sys.stdout.buffer.write(b'\\xff\\n'); sys.stdout.flush()" + SIZED_ANSWERS
    spawned = spawn_stdio_transport(sys.executable, "-c", script)
    with anyio.fail_after(TIMEOUT):
        async with (
            spawned as (reader, writer, _process),
            ClientSideConnection(NoOpClient(), writer, reader) as conn,
        ):
            assert await conn.ext_method("_read", {"size": 1}) == {"data": "x"}
    assert "(invalid_utf8)" in caplog.text


async def test_signal_methods_after_exit_do_not_call_os_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """terminate/kill/send_signal raise ProcessLookupError after exit without signalling (#39)."""
    killed: list[tuple[int, int]] = []

    def fake_kill(pid: int, sig: int) -> None:
        killed.append((pid, sig))

    async with spawn_stdio_transport(sys.executable, "-c", "pass") as (_r, _w, process):
        assert await process.wait() == 0
        assert process.returncode == 0
        monkeypatch.setattr("aclientp.transports.os.kill", fake_kill)
        with pytest.raises(ProcessLookupError):
            process.terminate()
        with pytest.raises(ProcessLookupError):
            process.kill()
        with pytest.raises(ProcessLookupError):
            process.send_signal(signal.SIGTERM)
    assert killed == []
