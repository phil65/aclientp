"""Binary archive extraction utilities."""

import contextlib
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile


logger = logging.getLogger(__name__)


def command_parts(cmd: str) -> list[str]:
    r"""Split a registry ``cmd`` (a path inside the archive, ``/`` or ``\``) into its parts.

    Raises:
        ValueError: *cmd* names no file, or can be outside the archive.
    """
    parts = [part for part in re.split(r"[/\\]", cmd) if part not in {"", "."}]
    if not parts or cmd.startswith(("/", "\\")) or any(p == ".." or ":" in p for p in parts):
        msg = f"Invalid binary name: {cmd!r}"
        raise ValueError(msg)
    return parts


def find_command(root: Path, cmd: str) -> Path | None:
    """The file *cmd* names in the extracted release *root*, if it is there.

    If the archive does not have it at that path, the file of the same name closest to the
    root is used.
    """
    parts = command_parts(cmd)
    if (path := root.joinpath(*parts)).is_file():
        return path
    same_name = [path for path in root.rglob("*") if path.name == parts[-1] and path.is_file()]
    return min(same_name, key=lambda path: (len(path.parts), str(path)), default=None)


def _extract_zip(archive_path: Path, dest: Path) -> None:
    """Extract a ZIP archive with its executable bits and symlinks, inside *dest* only."""
    links: list[tuple[Path, str]] = []
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            mode = member.external_attr >> 16  # 0 if the archive has no Unix attributes
            path = Path(archive.extract(member, dest))  # Keeps the path inside dest
            if stat.S_ISLNK(mode):
                links.append((path, os.fsdecode(path.read_bytes())))
                path.unlink()
            elif mode and not member.is_dir():
                path.chmod(mode & 0o755 | 0o600)
    # After all files, so that none is written through a link
    for path, target in links:
        path.symlink_to(target)
    root = dest.resolve()
    for path, target in links:  # With all links in place: one can go through another
        if not path.resolve().is_relative_to(root):
            logger.warning("Skipped link %s: %r is outside of the archive", path.name, target)
            path.unlink()


def _tar_filter(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """The ``data`` filter, but one refused member does not fail the installation.

    Some agents ship a virtual environment, whose ``python`` links to an absolute path.
    """
    try:
        return tarfile.data_filter(member, dest)
    except tarfile.FilterError as exc:
        logger.warning("Skipped a member of the archive: %s", exc)
        return None


def extract_release(archive_path: Path, cmd: str, dest_dir: Path) -> Path:
    """Extract a downloaded release into *dest_dir* and return the path of its command.

    Supports ZIP and TAR (gz/bz2/xz) archives. If *archive_path* is not a recognised
    archive format, it is the binary itself and copied to *cmd* inside *dest_dir*.
    Links that lead out of the archive are left out.

    The release is extracted next to *dest_dir* and moved into place, so interrupted
    extractions never leave a partial installation.

    Raises:
        FileNotFoundError: The archive does not contain *cmd*.
    """
    parts = command_parts(cmd)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=dest_dir.parent, prefix=f".{dest_dir.name}."))
    try:
        if zipfile.is_zipfile(archive_path):
            _extract_zip(archive_path, tmp_dir)
        elif tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, "r:*") as archive:
                archive.extractall(tmp_dir, filter=_tar_filter)
        else:
            # Not an archive — copy directly
            binary = tmp_dir.joinpath(*parts)
            binary.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archive_path, binary)
        if (found := find_command(tmp_dir, cmd)) is None:
            raise FileNotFoundError(f"Binary {cmd!r} not found in archive {archive_path!r}")
        found.chmod(0o755)
        # Another process may have installed the release meanwhile: then its files stay.
        try:
            tmp_dir.rename(dest_dir)
        except OSError:
            if (installed := find_command(dest_dir, cmd)) is not None:
                return installed
            if dest_dir.is_dir() and not dest_dir.is_symlink():
                shutil.rmtree(dest_dir, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    dest_dir.unlink(missing_ok=True)
            try:
                tmp_dir.rename(dest_dir)
            except OSError:
                if (installed := find_command(dest_dir, cmd)) is not None:
                    return installed
                raise
        return dest_dir / found.relative_to(tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
