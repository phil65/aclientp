"""Tests for registry binary preparation and archive extraction."""

import io
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any
import zipfile

import httpx2
import pytest

from aclientp.registry import archive as archives
from aclientp.registry.model import BinaryDistribution
from aclientp.registry.prepare import prepare_binary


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

    real_extract = prepare_mod.extract_release
    closed_during_extract: list[bool] = []

    def checking_extract(**kwargs: Any) -> Path:
        closed_during_extract.append(captured[-1].closed)
        return real_extract(**kwargs)

    monkeypatch.setattr(prepare_mod, "extract_release", checking_extract)

    real_client = httpx2.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx2.AsyncClient:
        transport = httpx2.MockTransport(lambda _req: httpx2.Response(200, content=archive_bytes))
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", mock_client)

    dist = BinaryDistribution(archive="https://example.test/agent.zip", cmd="./bin/my-agent")
    cmd = await prepare_binary(dist, ["--flag"], bin_dir=tmp_path)
    installed = tmp_path / "files" / "bin" / "my-agent"
    assert cmd == [str(installed), "--flag"]
    assert closed_during_extract == [True]
    assert not Path(captured[-1].name).exists()
    assert installed.read_bytes() == b"#!/bin/sh\necho hi\n"


async def test_prepare_binary_rejects_commands_outside_the_archive(tmp_path: Path) -> None:
    bad_commands = ("", ".", "..", "foo/..", "/", "/tmp/evil", "../evil", "..\\evil", "C:\\evil")
    for bad_cmd in bad_commands:
        dist = BinaryDistribution(archive="https://example.test/a.zip", cmd=bad_cmd)
        with pytest.raises(ValueError, match="Invalid binary name"):
            await prepare_binary(dist, [], bin_dir=tmp_path)


def _zip(path: Path, files: dict[str, str], links: dict[str, str] | None = None) -> Path:
    """A ZIP as made on Unix: executable ``files`` and symlinks (name -> target)."""
    with zipfile.ZipFile(path, "w") as archive:
        entries = [(files, stat.S_IFREG | 0o755), (links or {}, stat.S_IFLNK | 0o777)]
        for contents, mode in entries:
            for name, content in contents.items():
                info = zipfile.ZipInfo(name)
                info.create_system = 3  # Unix
                info.external_attr = mode << 16
                archive.writestr(info, content)
    return path


def _tar(path: Path, files: dict[str, str], links: dict[str, str] | None = None) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = 0o755
            archive.addfile(info, io.BytesIO(content.encode()))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            archive.addfile(info)
    return path


@pytest.mark.parametrize("pack", [_zip, _tar])
def test_extract_release_keeps_all_files(pack: Any, tmp_path: Path) -> None:
    files = {
        "completions/bash/agent": "# bash completion",
        "app/bin/agent": '#!/bin/sh\nexec "$(dirname "$0")/../lib/runtime"\n',
        "app/lib/runtime": "#!/bin/sh\necho agent runs\n",
    }
    archive = pack(tmp_path / "release", files)
    command = archives.extract_release(archive, "./app/bin/agent", tmp_path / "out")
    assert command == tmp_path / "out" / "app" / "bin" / "agent"
    for name, content in files.items():
        assert (tmp_path / "out" / name).read_text() == content
    if sys.platform != "win32":
        result = subprocess.run([command], capture_output=True, text=True, check=True)
        assert result.stdout == "agent runs\n"


def test_extract_release_accepts_windows_separators(tmp_path: Path) -> None:
    archive = _zip(tmp_path / "release", {"bin/agent.exe": "MZ", "bin/lib.dll": "MZ"})
    command = archives.extract_release(archive, ".\\bin\\agent.exe", tmp_path / "out")
    assert command == tmp_path / "out" / "bin" / "agent.exe"


def test_extract_release_finds_a_command_at_another_path(tmp_path: Path) -> None:
    archive = _zip(tmp_path / "release", {"a/b/c/agent": "other", "agent-1.0/agent": "real"})
    command = archives.extract_release(archive, "./agent", tmp_path / "out")
    assert command.read_text() == "real"


@pytest.mark.skipif(sys.platform == "win32", reason="Symlinks need a privilege on Windows")
@pytest.mark.parametrize("pack", [_zip, _tar])
def test_extract_release_keeps_symlinks(pack: Any, tmp_path: Path) -> None:
    links = {"bin/my-agent": "../libexec/my-agent"}
    archive = pack(tmp_path / "release", {"libexec/my-agent": "REAL_BINARY"}, links)
    command = archives.extract_release(archive, "bin/my-agent", tmp_path / "out")
    assert command.is_symlink()
    assert command.read_text() == "REAL_BINARY"


@pytest.mark.skipif(sys.platform == "win32", reason="Symlinks need a privilege on Windows")
@pytest.mark.parametrize(
    ("pack", "links"),
    [
        (_tar, {"data": "/usr/bin/python3"}),
        (_tar, {"data": "../../outside"}),
        (_zip, {"data": "/usr/bin/python3"}),
        (_zip, {"data": "../../outside"}),
        # Inside, as long as the second link does not exist
        (_zip, {"data": "here/../outside", "here": "."}),
    ],
)
def test_extract_release_leaves_out_links_out_of_the_archive(
    pack: Any, links: dict[str, str], tmp_path: Path
) -> None:
    archive = pack(tmp_path / "release", {"agent": "binary"}, links)
    command = archives.extract_release(archive, "agent", tmp_path / "out")
    assert command.read_text() == "binary"
    assert not (tmp_path / "out" / "data").is_symlink()


def test_extract_release_is_atomic_on_failure(tmp_path: Path) -> None:
    archive = _zip(tmp_path / "release", {"other-file": "hello"})
    with pytest.raises(FileNotFoundError):
        archives.extract_release(archive, "missing-agent", tmp_path / "out")
    # Neither the target nor leftover temp files remain.
    assert list(tmp_path.iterdir()) == [archive]


def test_extract_release_keeps_what_another_process_installed(tmp_path: Path) -> None:
    archive = _zip(tmp_path / "release", {"agent": "mine"})
    installed = tmp_path / "out" / "agent"
    installed.parent.mkdir()
    installed.write_text("theirs")
    assert archives.extract_release(archive, "agent", tmp_path / "out") == installed
    assert installed.read_text() == "theirs"


def test_extract_release_preserves_concurrent_install_before_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A concurrent install finishing right before rename is never deleted (#50)."""
    archive = _zip(tmp_path / "release", {"agent": "mine", "runtime": "mine-rt"})
    dest = tmp_path / "out"
    orig_chmod = Path.chmod

    def racing_chmod(self: Path, mode: int, **kwargs: Any) -> None:
        orig_chmod(self, mode, **kwargs)
        if self.name == "agent" and not dest.exists():
            dest.mkdir(parents=True)
            (dest / "agent").write_text("theirs")
            (dest / "runtime").write_text("theirs-rt")

    monkeypatch.setattr(Path, "chmod", racing_chmod)
    installed = archives.extract_release(archive, "agent", dest)
    assert installed == dest / "agent"
    assert (dest / "agent").read_text() == "theirs"
    assert (dest / "runtime").read_text() == "theirs-rt"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "release"]


def test_extract_release_handles_race_during_broken_dir_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A concurrent install racing with broken-dir cleanup does not raise ENOTEMPTY (#50)."""
    import shutil

    archive = _zip(tmp_path / "release", {"agent": "mine"})
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "stale").write_text("broken-leftover")
    orig_rmtree = shutil.rmtree

    def racing_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        orig_rmtree(path, *args, **kwargs)
        if Path(path) == dest:
            dest.mkdir(parents=True)
            (dest / "agent").write_text("process-A-installed")

    monkeypatch.setattr(shutil, "rmtree", racing_rmtree)
    installed = archives.extract_release(archive, "agent", dest)
    assert installed == dest / "agent"
    assert installed.read_text() == "process-A-installed"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "release"]


@pytest.mark.parametrize("kind", ["empty_dir", "broken_dir", "stray_file"])
def test_extract_release_replaces_invalid_dest(tmp_path: Path, kind: str) -> None:
    archive = _zip(tmp_path / "release", {"agent": "fresh"})
    dest = tmp_path / "out"
    if kind == "empty_dir":
        dest.mkdir()
    elif kind == "broken_dir":
        dest.mkdir()
        (dest / "unrelated").write_text("leftover")
    else:
        dest.write_text("not-a-dir")
    installed = archives.extract_release(archive, "agent", dest)
    assert installed == dest / "agent"
    assert installed.read_text() == "fresh"


def test_extract_release_concurrent_threads_succeed(tmp_path: Path) -> None:
    """Multiple concurrent extract_release() calls to the same dest_dir all succeed (#50)."""
    from concurrent.futures import ThreadPoolExecutor

    archive = _zip(tmp_path / "release", {"agent": "binary", "runtime": "rt"})
    dest = tmp_path / "out"
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda _: archives.extract_release(archive, "agent", dest), range(8))
        )
    assert results == [dest / "agent"] * 8
    assert (dest / "agent").read_text() == "binary"
    assert (dest / "runtime").read_text() == "rt"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "release"]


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


async def test_registry_upgrade_installs_the_new_release(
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
    # The older release may still be running and load more of its files.
    assert Path(old[0]).read_bytes() == b"release 1"


async def test_releases_that_are_not_started_anymore_are_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    urls = [f"https://example.test/v{n}/agent" for n in range(3)]
    fetched = _serve_archives(monkeypatch, {url: url.encode() for url in urls})
    agents = [_binary_agent(f"{n}.0.0", url) for n, url in enumerate(urls)]
    paths = [Path((await agent.prepare(bin_dir=tmp_path))[0]) for agent in agents]
    three_weeks_ago = time.time() - 21 * 24 * 60 * 60
    for path in paths:
        os.utime(path.parents[1], (three_weeks_ago, three_weeks_ago))

    # Starting a cached release counts as using it.
    await agents[1].prepare(bin_dir=tmp_path)
    assert [path.exists() for path in paths] == [False, True, False]
    await agents[2].prepare(bin_dir=tmp_path)
    assert [path.exists() for path in paths] == [False, True, True]
    assert len(fetched) == 4


async def test_republished_archive_under_the_same_version_is_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archives = {"https://example.test/a": b"first build", "https://example.test/b": b"rebuild"}
    _serve_archives(monkeypatch, archives)
    first = await _binary_agent("1.0.0", "https://example.test/a").prepare(bin_dir=tmp_path)
    second = await _binary_agent("1.0.0", "https://example.test/b").prepare(bin_dir=tmp_path)
    assert first != second
    assert Path(second[0]).read_bytes() == b"rebuild"


@pytest.mark.parametrize("old_cache", [False, True])
async def test_the_whole_release_is_installed(
    old_cache: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aclientp.registry.prepare import binary_cache_dir

    url = "https://example.test/a.zip"
    files = {"completions/my-agent": "completion", "my-agent": "launcher", "runtime": "runtime"}
    _serve_archives(monkeypatch, {url: _zip(tmp_path / "release", files).read_bytes()})
    if old_cache:
        # Earlier versions kept the binary only, directly in the release directory.
        release = binary_cache_dir("agent-x", "1.0.0", url, tmp_path)
        release.mkdir(parents=True)
        (release / "my-agent").write_text("launcher")
    cmd = await _binary_agent("1.0.0", url).prepare(bin_dir=tmp_path)
    assert Path(cmd[0]).read_text() == "launcher"
    assert Path(cmd[0]).with_name("runtime").read_text() == "runtime"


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


def _which_finding(found: dict[str, str]) -> Any:
    """A ``shutil.which`` that finds the full paths in ``found`` (keyed by the looked-up path)."""

    def which(cmd: Any, *_args: Any, **_kwargs: Any) -> str | None:
        return found.get(str(cmd))

    return which


def test_prepare_npx_spawns_the_cmd_shim_by_its_path_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CreateProcess doesn't find npm's npx.cmd by the bare name ``npx`` (#82 in agentpool)."""
    import shutil
    import sys

    from aclientp.registry.model import NpxDistribution
    from aclientp.registry.prepare import prepare_npx

    shim = str(tmp_path / "npx.cmd")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", os.pathsep.join(["relative", str(tmp_path)]))
    found = {str(tmp_path / "npx"): shim, str(Path("relative/bunx")): "relative\\bunx.exe"}
    monkeypatch.setattr(shutil, "which", _which_finding(found))
    cmd = prepare_npx(NpxDistribution(package="some-agent@1.0", args=["--acp"]), ["-v"])
    # bunx in a relative PATH entry (the working directory) is not used
    assert cmd == [shim, "-y", "some-agent@1.0", "--acp", "-v"]


def test_prepare_npx_uses_the_runner_found_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import sys

    from aclientp.registry.model import NpxDistribution
    from aclientp.registry.prepare import prepare_npx

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", _which_finding({"bunx": "/opt/bun/bin/bunx"}))
    cmd = prepare_npx(NpxDistribution(package="some-agent"), [])
    assert cmd == ["/opt/bun/bin/bunx", "some-agent"]


@pytest.mark.skipif(sys.platform != "win32", reason="CreateProcess and .cmd shims: Windows")
def test_prepare_npx_command_runs_a_cmd_shim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For real: the prepared command spawns an npx.cmd that is the only runner on PATH."""
    import subprocess

    from aclientp.registry.model import NpxDistribution
    from aclientp.registry.prepare import prepare_npx

    (tmp_path / "npx.cmd").write_text("@echo npx %*\r\n")
    monkeypatch.setenv("PATH", str(tmp_path))
    cmd = prepare_npx(NpxDistribution(package="some-agent"), [])
    assert Path(cmd[0]).name.lower() == "npx.cmd"
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "npx -y some-agent"


def test_prepare_uvx_does_not_pin_python_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    from aclientp.registry.model import UvxDistribution
    from aclientp.registry.prepare import prepare_uvx

    monkeypatch.setattr("aclientp.registry.prepare.shutil.which", lambda name: f"/bin/{name}")
    dist = UvxDistribution(package="some-agent==1.0", args=["acp"])
    assert prepare_uvx(dist, ["-v"]) == ["uvx", "some-agent==1.0", "acp", "-v"]
    assert prepare_uvx(dist, [], python="3.14") == [
        "uvx",
        "--python",
        "3.14",
        "some-agent==1.0",
        "acp",
    ]
    assert dist.format_args() == ("some-agent==1.0", "acp")


async def test_prepare_launch_returns_the_distribution_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from aclientp.registry.model import (
        AgentLaunch,
        DistributionUnion,
        RegistryAgent,
        UvxDistribution,
    )

    monkeypatch.setattr("aclientp.registry.prepare.shutil.which", lambda name: f"/bin/{name}")
    agent = RegistryAgent(
        id="fast-agent",
        name="fast-agent",
        version="1",
        description="d",
        license="MIT",
        distribution=DistributionUnion(
            uvx=UvxDistribution(
                package="fast-agent-acp", args=["-x"], env={"FAST_AGENT_MODEL": "m"}
            )
        ),
    )
    launch = await agent.prepare_launch()
    assert launch == AgentLaunch(
        command=["uvx", "fast-agent-acp", "-x"], env={"FAST_AGENT_MODEL": "m"}
    )


def test_registry_allows_missing_license_and_skips_invalid_entries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Missing optional license and a broken entry must not break the whole registry (#38)."""
    import anyenv

    from aclientp.registry.model import Registry

    payload = {
        "version": "1.0.0",
        "agents": [
            {
                "id": "with-license",
                "name": "With License",
                "version": "1.0.0",
                "description": "ok",
                "license": "MIT",
                "distribution": {"npx": {"package": "with-license"}},
            },
            {
                "id": "no-license",
                "name": "No License",
                "version": "1.0.0",
                "description": "ok",
                "distribution": {"npx": {"package": "no-license"}},
            },
            {
                "id": "broken-entry",
                "name": "Broken",
                # missing version, description, distribution
            },
        ],
    }
    for reg in (
        Registry.model_validate(payload),
        Registry.model_validate_json(anyenv.dump_json(payload)),
    ):
        assert [a.id for a in reg.agents] == ["with-license", "no-license"]
        assert reg.agents[0].license == "MIT"
        assert reg.agents[1].license is None
    assert "broken-entry" in caplog.text


def test_get_platform_key_detects_musl_and_refuses_glibc_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alpine/musl selects the -musl binary target instead of a glibc build (#37)."""
    import platform

    from aclientp.registry.model import RegistryAgent, get_platform_key

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "libc_ver", lambda: ("musl", "1.2"))

    assert get_platform_key() == "linux-x86_64-musl"

    with_musl = RegistryAgent.model_validate({
        "id": "a",
        "name": "A",
        "version": "1.0",
        "description": "d",
        "distribution": {
            "binary": {
                "linux-x86_64": {"archive": "https://example.test/glibc.tar.gz", "cmd": "./a"},
                "linux-x86_64-musl": {"archive": "https://example.test/musl.tar.gz", "cmd": "./a"},
            }
        },
    })
    assert isinstance(with_musl.dist, BinaryDistribution)
    assert with_musl.dist.archive == "https://example.test/musl.tar.gz"

    glibc_only = RegistryAgent.model_validate({
        "id": "b",
        "name": "B",
        "version": "1.0",
        "description": "d",
        "distribution": {
            "binary": {
                "linux-x86_64": {"archive": "https://example.test/glibc.tar.gz", "cmd": "./b"},
            }
        },
    })
    with pytest.raises(ValueError, match="linux-x86_64-musl"):
        _ = glibc_only.dist


async def test_dist_falls_back_to_binary_when_npx_or_uvx_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agents with npx/uvx and a platform binary use the binary when no runner is on PATH (#37)."""
    from aclientp.registry.model import NpxDistribution, RegistryAgent, get_platform_key

    platform_key = get_platform_key()
    data = {
        "id": "dual",
        "name": "Dual",
        "version": "1.0",
        "description": "d",
        "distribution": {
            "npx": {"package": "dual-acp"},
            "binary": {
                platform_key: {"archive": "https://example.test/dual.tar.gz", "cmd": "./dual"}
            },
        },
    }

    monkeypatch.setattr("aclientp.registry.prepare.shutil.which", lambda _name: None)
    agent_no_node = RegistryAgent.model_validate(data)
    assert isinstance(agent_no_node.dist, BinaryDistribution)

    monkeypatch.setattr(
        "aclientp.registry.prepare.shutil.which",
        lambda name: "/usr/bin/npx" if str(name).endswith("npx") else None,
    )
    agent_with_node = RegistryAgent.model_validate(data)
    assert isinstance(agent_with_node.dist, NpxDistribution)

    # Without any platform binary, missing runner still surfaces the clear npx RuntimeError.
    npx_only = RegistryAgent.model_validate({
        "id": "npx-only",
        "name": "Npx Only",
        "version": "1.0",
        "description": "d",
        "distribution": {"npx": {"package": "npx-only"}},
    })
    monkeypatch.setattr("aclientp.registry.prepare.shutil.which", lambda _name: None)
    with pytest.raises(RuntimeError, match="Neither bunx nor npx found"):
        await npx_only.prepare()
