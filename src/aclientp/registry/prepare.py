"""Resolve a registry agent to a runnable command.

For uvx/npx distributions the command is built directly.
For binary distributions the archive is downloaded and extracted if needed.
"""

import asyncio
import contextlib
import hashlib
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import TYPE_CHECKING

import httpx2
import platformdirs

from aclientp.registry.archive import extract_release, find_command


if TYPE_CHECKING:
    from aclientp.registry.model import BinaryDistribution, NpxDistribution, UvxDistribution


logger = logging.getLogger(__name__)

DEFAULT_BIN_DIR = platformdirs.user_cache_path("aclientp") / "agents"
"""Root of the binary cache: one directory per agent, one subdirectory per release."""

_RELEASE_FILES = "files"
"""Subdirectory of a release's cache directory with the extracted archive."""

_KEEP_UNUSED_SECONDS = 14 * 24 * 60 * 60
"""How long a release that is not started anymore stays in the cache."""

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def _path_part(value: str) -> str:
    """Turn a registry value into a single safe path component."""
    part = _UNSAFE.sub("_", value).strip(".")
    return part or "_"


def binary_cache_dir(agent_id: str, version: str, archive: str, root: Path) -> Path:
    """Return the cache directory of one release of a binary agent.

    The directory is keyed by agent id, version and archive URL, so a registry
    upgrade (or a re-published archive under the same version) gets its own
    directory instead of reusing an older binary.
    """
    digest = hashlib.sha256(archive.encode()).hexdigest()[:12]
    return root / _path_part(agent_id) / f"{_path_part(version)}-{digest}"


def _remove_unused_releases(release_dir: Path) -> None:
    """Best effort: delete the agent's other releases that were not started for a while.

    Not right after an update: an agent that still runs may load more of its files. The
    modification time of a release's directory tells its last start (or installation).
    """
    with contextlib.suppress(OSError):
        os.utime(release_dir)
    oldest = time.time() - _KEEP_UNUSED_SECONDS
    for sibling in release_dir.parent.iterdir():
        with contextlib.suppress(OSError):
            if sibling != release_dir and sibling.is_dir() and sibling.stat().st_mtime < oldest:
                shutil.rmtree(sibling, ignore_errors=True)


def _which(name: str) -> str | None:
    """The full path of program *name* on PATH, or ``None``.

    On Windows only absolute PATH entries are searched (``shutil.which`` would look in
    the working directory first), with PATHEXT: npm's ``npx`` is ``npx.cmd``, which
    CreateProcess doesn't find by the bare name, so callers spawn the returned path.
    """
    if sys.platform != "win32":
        return shutil.which(name)
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        directory = Path(entry)
        # With a directory part, which() looks only there (PATHEXT applied)
        if entry and directory.is_absolute() and (found := shutil.which(directory / name)):
            return found
    return None


def _find_program(*candidates: str) -> tuple[str, str] | None:
    """The first candidate found on PATH: its name and its full path; else ``None``."""
    for name in candidates:
        if path := _which(name):
            return name, path
    return None


def has_npx_runner() -> bool:
    """Return whether ``bunx`` or ``npx`` is available on PATH."""
    return _find_program("bunx", "npx") is not None


def has_uvx_runner() -> bool:
    """Return whether ``uvx`` is available on PATH."""
    return _which("uvx") is not None


def prepare_npx(dist: NpxDistribution, extra_args: list[str]) -> list[str]:
    """Build command list for an npx/bunx distribution (the runner by its full path)."""
    found = _find_program("bunx", "npx")
    if found is None:
        raise RuntimeError("Neither bunx nor npx found on PATH. Install bun or node.")
    runner, path = found
    base = [path]
    if runner == "npx":
        base.append("-y")
    return [*base, dist.package, *dist.args, *extra_args]


def prepare_uvx(
    dist: UvxDistribution, extra_args: list[str], *, python: str | None = None
) -> list[str]:
    """Build command list for a uvx distribution.

    *python* pins the interpreter (``uvx --python``); by default uv picks one that fits the
    package.
    """
    if not shutil.which("uvx"):
        raise RuntimeError("uvx not found on PATH. Install uv.")
    pin = ["--python", python] if python else []
    return ["uvx", *pin, dist.package, *dist.args, *extra_args]


async def prepare_binary(
    dist: BinaryDistribution,
    extra_args: list[str],
    bin_dir: Path,
) -> list[str]:
    """Download + extract a binary distribution into *bin_dir* if not already there.

    *bin_dir* holds one release only (see :func:`binary_cache_dir`), with all files of its
    archive: a binary found there is used as is.
    """
    files_dir = bin_dir / _RELEASE_FILES
    if (bin_path := find_command(files_dir, dist.cmd)) is not None:
        logger.info("Binary already cached at %s", bin_path)
        return [str(bin_path), *dist.args, *extra_args]

    logger.info("Downloading binary from %s", dist.archive)
    with tempfile.NamedTemporaryFile(delete=True, delete_on_close=False) as tmp:
        async with httpx2.AsyncClient(
            timeout=httpx2.Timeout(connect=30.0, read=120.0, write=120.0, pool=30.0),
            follow_redirects=True,
        ) as client:
            response = await client.get(dist.archive)
            response.raise_for_status()
            tmp.write(response.content)
        tmp.close()

        bin_path = await asyncio.to_thread(
            extract_release,
            archive_path=Path(tmp.name),
            cmd=dist.cmd,
            dest_dir=files_dir,
        )

    logger.info("Binary installed to %s", bin_path)
    return [str(bin_path), *dist.args, *extra_args]


async def prepare_registry_binary(
    agent_id: str,
    version: str,
    dist: BinaryDistribution,
    extra_args: list[str],
    root: Path = DEFAULT_BIN_DIR,
) -> list[str]:
    """Resolve a binary agent of the registry to a command, downloading it if needed.

    The binary is cached per release under *root* (see :func:`binary_cache_dir`).
    The agent's other releases are removed once they were not started for two weeks.
    """
    release_dir = binary_cache_dir(agent_id, version, dist.archive, root)
    cmd = await prepare_binary(dist, extra_args, release_dir)
    _remove_unused_releases(release_dir)
    return cmd
