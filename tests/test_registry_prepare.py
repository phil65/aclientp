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


def _serve_archives(monkeypatch: pytest.MonkeyPatch, archives: dict[str, bytes]) -> list[str]:
    """Serve *archives* by URL through a mocked httpx2 client; return the fetched URLs."""
    fetched: list[str] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        fetched.append(str(request.url))
        return httpx2.Response(200, content=archives[str(request.url)])

    real_client = httpx2.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx2.AsyncClient:
        return real_client(*args, transport=httpx2.MockTransport(respond), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", mock_client)
    return fetched


def _binary_agent(version: str, archive: str, agent_id: str = "agent-x") -> Any:
    from aclientp.registry.model import DistributionUnion, RegistryAgent, get_platform_key

    dist = BinaryDistribution(archive=archive, cmd="./my-agent")
    return RegistryAgent(
        id=agent_id,
        name="My agent",
        version=version,
        description="test",
        license="MIT",
        distribution=DistributionUnion(binary={get_platform_key(): dist}),
    )


async def test_registry_upgrade_replaces_the_cached_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1, v2 = "https://example.test/v1/agent", "https://example.test/v2/agent"
    fetched = _serve_archives(monkeypatch, {v1: b"release 1", v2: b"release 2"})
    old = await _binary_agent("1.0.0", v1).prepare(bin_dir=tmp_path)
    assert Path(old[0]).read_bytes() == b"release 1"

    # The same release again comes from the cache.
    assert await _binary_agent("1.0.0", v1).prepare(bin_dir=tmp_path) == old
    assert len(fetched) == 1

    new = await _binary_agent("2.0.0", v2).prepare(bin_dir=tmp_path)
    assert new != old
    assert Path(new[0]).read_bytes() == b"release 2"
    assert len(fetched) == 2
    # The older release is removed after the upgrade.
    assert not Path(old[0]).exists()
    assert [p.name for p in (tmp_path / "agent-x").iterdir()] == [Path(new[0]).parent.name]


async def test_republished_archive_under_the_same_version_is_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archives = {"https://example.test/a": b"first build", "https://example.test/b": b"rebuild"}
    _serve_archives(monkeypatch, archives)
    first = await _binary_agent("1.0.0", "https://example.test/a").prepare(bin_dir=tmp_path)
    second = await _binary_agent("1.0.0", "https://example.test/b").prepare(bin_dir=tmp_path)
    assert first != second
    assert Path(second[0]).read_bytes() == b"rebuild"


async def test_an_unrelated_binary_of_the_same_name_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_archives(monkeypatch, {"https://example.test/a": b"registry build"})
    # Where the version-blind cache used to look for the agent's binary.
    (tmp_path / "my-agent").write_bytes(b"unrelated")
    cmd = await _binary_agent("1.0.0", "https://example.test/a").prepare(bin_dir=tmp_path)
    assert Path(cmd[0]).read_bytes() == b"registry build"
    assert (tmp_path / "my-agent").read_bytes() == b"unrelated"


def test_cache_dir_keeps_registry_values_inside_the_root(tmp_path: Path) -> None:
    from aclientp.registry.prepare import binary_cache_dir

    for agent_id, version in (("../evil", "1.0"), ("a/b", "../../x"), ("..", ".."), ("", "")):
        release = binary_cache_dir(agent_id, version, "https://example.test/a", tmp_path)
        assert release.resolve().is_relative_to(tmp_path.resolve())
        assert release.parent.parent == tmp_path
