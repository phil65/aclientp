"""Tests for registry binary preparation and archive extraction."""

import io
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any
import zipfile

import httpx2

from aclientp.registry.model import BinaryDistribution
from aclientp.registry.prepare import prepare_binary


if TYPE_CHECKING:
    import pytest


async def test_prepare_binary_closes_temp_file_before_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows forbids reopening an open NamedTemporaryFile by path."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("bin/my-agent", b"#!/bin/sh\necho hi\n")
    archive_bytes = buf.getvalue()

    real_ntf = tempfile.NamedTemporaryFile
    captured: list[Any] = []

    def tracking_ntf(*args: Any, **kwargs: Any) -> Any:
        handle = real_ntf(*args, **kwargs)
        captured.append(handle)
        return handle

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", tracking_ntf)

    from aclientp.registry import prepare as prepare_mod

    real_extract = prepare_mod.extract_binary
    closed_during_extract: list[bool] = []

    def checking_extract(**kwargs: Any) -> Path:
        closed_during_extract.append(captured[-1].closed)
        return real_extract(**kwargs)

    monkeypatch.setattr(prepare_mod, "extract_binary", checking_extract)

    real_client = httpx2.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx2.AsyncClient:
        transport = httpx2.MockTransport(lambda _req: httpx2.Response(200, content=archive_bytes))
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", mock_client)

    dist = BinaryDistribution(archive="https://example.test/agent.zip", cmd="./my-agent")
    cmd = await prepare_binary(dist, ["--flag"], bin_dir=tmp_path)
    assert cmd == [str(tmp_path / "my-agent"), "--flag"]
    assert closed_during_extract == [True]
    assert not Path(captured[-1].name).exists()
    assert (tmp_path / "my-agent").read_bytes() == b"#!/bin/sh\necho hi\n"


def test_extract_binary_rejects_traversal_and_invalid_names(tmp_path: Path) -> None:
    import pytest

    from aclientp.registry.archive import extract_binary

    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"binary")
    dest = tmp_path / "bin"
    for bad in ("", ".", "..", "../evil", "/tmp/evil", "sub/name", "sub\\name"):
        with pytest.raises(ValueError, match="Invalid binary name"):
            extract_binary(raw, bad, dest)


async def test_prepare_binary_rejects_invalid_cmd_names(tmp_path: Path) -> None:
    import pytest

    for bad_cmd in ("", ".", "..", "foo/..", "/"):
        dist = BinaryDistribution(archive="https://example.test/a.zip", cmd=bad_cmd)
        with pytest.raises(ValueError, match="Invalid binary name"):
            await prepare_binary(dist, [], bin_dir=tmp_path)


def test_extract_from_zip_skips_unix_symlinks(tmp_path: Path) -> None:
    import stat

    from aclientp.registry.archive import extract_binary

    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        link = zipfile.ZipInfo("bin/my-agent")
        link.create_system = 3  # Unix
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(link, "../libexec/my-agent")
        zf.writestr("libexec/my-agent", b"REAL_BINARY")

    dest = tmp_path / "out"
    result = extract_binary(archive, "my-agent", dest)
    assert result.read_bytes() == b"REAL_BINARY"


def test_extract_binary_is_atomic_on_failure(tmp_path: Path) -> None:
    import pytest

    from aclientp.registry.archive import extract_binary

    archive = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("other-file", b"hello")

    dest = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        extract_binary(archive, "missing-agent", dest)
    # Neither target nor leftover temp files remain.
    assert list(dest.iterdir()) == []
