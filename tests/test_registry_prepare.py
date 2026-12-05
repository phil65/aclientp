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
