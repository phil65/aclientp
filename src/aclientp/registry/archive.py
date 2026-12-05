"""Binary archive extraction utilities."""

import contextlib
import os
from pathlib import Path
import shutil
import stat
import tarfile
import tempfile
import zipfile


def validate_binary_name(binary_name: str) -> str:
    """Validate that ``binary_name`` is a single safe filename."""
    if (
        not binary_name
        or binary_name in {".", ".."}
        or "/" in binary_name
        or "\\" in binary_name
        or Path(binary_name).name != binary_name
    ):
        msg = f"Invalid binary name: {binary_name!r}"
        raise ValueError(msg)
    return binary_name


def _is_zip_symlink(member: zipfile.ZipInfo) -> bool:
    return stat.S_ISLNK(member.external_attr >> 16)


def _extract_from_zip(archive_path: Path, binary_name: str, dest_path: Path) -> Path:
    """Extract a binary from a ZIP archive."""
    with zipfile.ZipFile(archive_path, "r") as zip_ref:
        for member in zip_ref.infolist():
            if member.is_dir() or _is_zip_symlink(member):
                continue
            if Path(member.filename).name != binary_name:
                continue
            with zip_ref.open(member, "r") as source, dest_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            return dest_path
    raise FileNotFoundError(f"Binary {binary_name!r} not found in ZIP archive {archive_path!r}")


def _extract_from_tar(archive_path: Path, binary_name: str, dest_path: Path) -> Path:
    """Extract a binary from a TAR archive."""
    with tarfile.open(archive_path, "r:*") as tar_ref:
        for member in tar_ref.getmembers():
            if not member.isfile():
                continue
            if Path(member.name).name != binary_name:
                continue
            source = tar_ref.extractfile(member)
            if source is None:
                continue
            with source, dest_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            return dest_path
    raise FileNotFoundError(f"Binary {binary_name!r} not found in TAR archive {archive_path!r}")


def extract_binary(archive_path: Path, binary_name: str, dest_dir: Path) -> Path:
    """Extract a named binary from an archive, or copy it if not an archive.

    Supports ZIP and TAR (gz/bz2/xz) archives. If *archive_path* is not a
    recognised archive format the file is copied directly to *dest_dir*.

    Writes to a temporary file in *dest_dir*, marks it executable, and moves it
    atomically into place so interrupted extractions never leave a partial binary.

    Returns the path to the extracted/copied binary.
    """
    validate_binary_name(binary_name)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / binary_name
    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=f".{binary_name}.")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if zipfile.is_zipfile(archive_path):
            _extract_from_zip(archive_path, binary_name, tmp_path)
        elif tarfile.is_tarfile(archive_path):
            _extract_from_tar(archive_path, binary_name, tmp_path)
        else:
            # Not an archive — copy directly
            shutil.copyfile(archive_path, tmp_path)
        tmp_path.chmod(0o755)
        tmp_path.replace(dest_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return dest_path
