"""Resolve a registry agent to a runnable command.

For uvx/npx distributions the command is built directly.
For binary distributions the archive is downloaded and extracted if needed.
"""

import asyncio
import hashlib
import logging
from pathlib import Path
import re
import shutil
import tempfile
from typing import TYPE_CHECKING

import httpx2
import platformdirs

from aclientp.registry.archive import extract_binary, validate_binary_name


if TYPE_CHECKING:
    from aclientp.registry.model import BinaryDistribution, NpxDistribution, UvxDistribution


logger = logging.getLogger(__name__)

DEFAULT_BIN_DIR = platformdirs.user_cache_path("aclientp") / "agents"
"""Root of the binary cache: one directory per agent, one subdirectory per release."""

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


def _remove_other_releases(release_dir: Path) -> None:
    """Best effort: delete the agent's other cached releases next to *release_dir*."""
    for sibling in release_dir.parent.iterdir():
        if sibling != release_dir and sibling.is_dir():
            # A binary that is still running cannot be deleted on Windows; skip it.
            shutil.rmtree(sibling, ignore_errors=True)


def _find_program(*candidates: str) -> str | None:
    """Return the first candidate that is found on PATH, or ``None``."""
    for name in candidates:
        if shutil.which(name):
            return name
    return None


def prepare_npx(dist: NpxDistribution, extra_args: list[str]) -> list[str]:
    """Build command list for an npx/bunx distribution."""
    runner = _find_program("bunx", "npx")
    if runner is None:
        raise RuntimeError("Neither bunx nor npx found on PATH. Install bun or node.")
    base = [runner]
    if runner == "npx":
        base.append("-y")
    return [*base, dist.package, *dist.args, *extra_args]


def prepare_uvx(dist: UvxDistribution, extra_args: list[str]) -> list[str]:
    """Build command list for a uvx distribution."""
    if not shutil.which("uvx"):
        raise RuntimeError("uvx not found on PATH. Install uv.")
    return ["uvx", "--python", "3.13", dist.package, *dist.args, *extra_args]


async def prepare_binary(
    dist: BinaryDistribution,
    extra_args: list[str],
    bin_dir: Path,
) -> list[str]:
    """Download + extract a binary distribution into *bin_dir* if not already there.

    *bin_dir* holds one release only (see :func:`binary_cache_dir`): a binary
    found there is used as is.
    """
    binary_name = validate_binary_name(Path(dist.cmd).name)
    bin_dir.mkdir(parents=True, exist_ok=True)
    bin_path = bin_dir / binary_name
    cmd = [str(bin_path), *dist.args, *extra_args]

    if bin_path.is_file():
        logger.info("Binary already cached at %s", bin_path)
        return cmd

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

        await asyncio.to_thread(
            extract_binary,
            archive_path=Path(tmp.name),
            binary_name=binary_name,
            dest_dir=bin_dir,
        )

    logger.info("Binary installed to %s", bin_path)
    return cmd


async def prepare_registry_binary(
    agent_id: str,
    version: str,
    dist: BinaryDistribution,
    extra_args: list[str],
    root: Path = DEFAULT_BIN_DIR,
) -> list[str]:
    """Resolve a binary agent of the registry to a command, downloading it if needed.

    The binary is cached per release under *root* (see :func:`binary_cache_dir`).
    After a new release is installed, the agent's older releases are removed.
    """
    release_dir = binary_cache_dir(agent_id, version, dist.archive, root)
    binary_name = validate_binary_name(Path(dist.cmd).name)
    fresh = not (release_dir / binary_name).is_file()
    cmd = await prepare_binary(dist, extra_args, release_dir)
    if fresh:
        _remove_other_releases(release_dir)
    return cmd
