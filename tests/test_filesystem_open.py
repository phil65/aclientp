"""Writing and reading through `ACPFileSystem.open()` (fsspec's sync file API)."""

from typing import TYPE_CHECKING

import pytest

from aclientp.client.implementations import HeadlessACPClient
from aclientp.filesystem import ACPFileSystem


if TYPE_CHECKING:
    from pathlib import Path


def test_open_write_and_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "out.txt"
    # A local file at the remote path's name must not be what gets uploaded.
    monkeypatch.chdir(tmp_path)
    client = HeadlessACPClient(
        working_dir=tmp_path, allow_file_operations=True, auto_grant_permissions=True
    )
    fs = ACPFileSystem(client=client, session_id="s")
    with fs.open(str(target), "wb") as f:
        f.write(b"hello")
    assert target.read_text() == "hello"
    with fs.open(str(target), "rb") as f:
        assert f.read() == b"hello"


def test_open_write_exceeding_blocksize_keeps_all_chunks(tmp_path: Path) -> None:
    from aclientp.filesystem import ACPFile

    target = tmp_path / "large.txt"
    client = HeadlessACPClient(
        working_dir=tmp_path, allow_file_operations=True, auto_grant_permissions=True
    )
    fs = ACPFileSystem(client=client, session_id="s")
    part1 = b"A" * 64
    part2 = b"B" * 32
    with ACPFile(fs, str(target), "wb", block_size=16) as f:
        f.write(part1)
        f.flush()
        f.write(part2)
    assert target.read_bytes() == part1 + part2


async def test_truncated_binary_read_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aclientp import filesystem

    target = tmp_path / "image.png"
    target.write_bytes(bytes(range(256)) * 4)
    monkeypatch.setattr(filesystem, "MAX_COMMAND_OUTPUT_BYTES", 16)
    client = HeadlessACPClient(
        working_dir=tmp_path, allow_file_operations=True, auto_grant_permissions=True
    )
    fs = ACPFileSystem(client=client, session_id="s")
    try:
        with pytest.raises(FileNotFoundError, match="truncated"):
            await fs._cat_file(str(target))
    finally:
        await client.cleanup()


async def test_complete_binary_read(tmp_path: Path) -> None:
    target = tmp_path / "image.png"
    data = bytes(range(256)) * 4
    target.write_bytes(data)
    client = HeadlessACPClient(
        working_dir=tmp_path, allow_file_operations=True, auto_grant_permissions=True
    )
    fs = ACPFileSystem(client=client, session_id="s")
    try:
        assert await fs._cat_file(str(target)) == data
    finally:
        await client.cleanup()


async def test_headless_client_file_io_runs_in_a_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pathlib
    import threading

    from aclientp.schema import ReadTextFileRequest, WriteTextFileRequest

    threads: list[int] = []
    real_read, real_write = pathlib.Path.read_text, pathlib.Path.write_text

    def read_text(self: pathlib.Path, *args: object, **kwargs: object) -> str:
        threads.append(threading.get_ident())
        return real_read(self, *args, **kwargs)  # type: ignore[arg-type]

    def write_text(self: pathlib.Path, *args: object, **kwargs: object) -> int:
        threads.append(threading.get_ident())
        return real_write(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(pathlib.Path, "write_text", write_text)
    client = HeadlessACPClient(
        working_dir=tmp_path, allow_file_operations=True, auto_grant_permissions=True
    )
    target = str(tmp_path / "f.txt")
    await client.write_text_file(WriteTextFileRequest(session_id="s", path=target, content="hi"))
    response = await client.read_text_file(ReadTextFileRequest(session_id="s", path=target))
    await client.cleanup()
    assert response.content == "hi"
    assert threads
    assert threading.get_ident() not in threads


def _fs(tmp_path: Path) -> ACPFileSystem:
    client = HeadlessACPClient(
        working_dir=tmp_path, allow_file_operations=True, auto_grant_permissions=True
    )
    return ACPFileSystem(client=client, session_id="s")


def test_reading_an_empty_file(tmp_path: Path) -> None:
    target = tmp_path / "empty.txt"
    target.write_text("")
    with _fs(tmp_path).open(str(target), "rb") as f:
        assert f.read() == b""


def test_eager_cache_reads_in_the_constructor(tmp_path: Path) -> None:
    from aclientp.filesystem import ACPFile

    target = tmp_path / "data.txt"
    target.write_text("cached")
    with ACPFile(_fs(tmp_path), str(target), "rb", cache_type="all") as f:
        assert f.read() == b"cached"


async def test_paths_with_the_acp_prefix(tmp_path: Path) -> None:
    target = tmp_path / "data.txt"
    target.write_text("prefixed")
    fs = _fs(tmp_path)
    assert await fs._cat_file(f"acp://{target}") == b"prefixed"
    assert await fs._exists(f"acp://{target}")


async def test_makedirs_creates_parents_and_honors_exist_ok(tmp_path: Path) -> None:
    fs = _fs(tmp_path)
    nested = tmp_path / "a" / "b" / "c"
    await fs._makedirs(str(nested))
    assert nested.is_dir()
    with pytest.raises(FileExistsError):
        await fs._makedirs(str(nested))
    await fs._makedirs(str(nested), exist_ok=True)
