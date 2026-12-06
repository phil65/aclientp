"""Spawning stdio agents with `spawn_stdio_transport`."""

import sys

import anyio

from aclientp.transports import _shutdown_process, spawn_stdio_transport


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
