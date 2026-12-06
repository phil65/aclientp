"""Filesystem implementation for ACP (Agent Communication Protocol) sessions."""

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Required, overload

from anyenv import get_os_command_provider
from fsspec.asyn import sync_wrapper
from fsspec.spec import AbstractBufferedFile
from upathtools.filesystems.base import BaseAsyncFileSystem, BaseUPath, FileInfo

from aclientp._mime import guess_type, is_binary_mime
from aclientp.agent.acp_requests import ACPRequests
from aclientp.agent.notifications import ACPNotifications


class AcpInfo(FileInfo, total=False):
    """Info dict for ACP filesystem paths."""

    islink: bool
    timestamp: str | None
    permissions: str | None
    size: Required[int]


if TYPE_CHECKING:
    from aclientp.client.protocol import Client


logger = logging.getLogger(__name__)

MAX_COMMAND_OUTPUT_BYTES = 64 * 1024 * 1024
"""Output limit asked for commands whose output must be complete (binary reads, listings).

Clients may cap terminal output; truncated output is an error, not a shorter result.
"""


class ACPFile(AbstractBufferedFile):  # type: ignore[misc]
    """File-like object for ACP filesystem operations."""

    def __init__(self, fs: ACPFileSystem, path: str, mode: str = "rb", **kwargs: Any) -> None:
        """Initialize ACP file handle."""
        # Before `super().__init__()`: an eager cache (`cache_type="all"`) reads there.
        self._content: bytes | None = None
        super().__init__(fs, path, mode, **kwargs)
        self.forced = False
        self.fs = fs  # assign again here just for typing

    def _fetch_range(self, start: int | None, end: int | None) -> bytes:
        """Fetch byte range from file (sync wrapper)."""
        if self._content is None:
            # Run the async operation in the event loop
            self._content = self.fs.cat_file(self.path)
            assert isinstance(self._content, bytes)  # Empty files are b""

        if start is None and end is None:
            return self._content
        return self._content[start:end]

    def _upload_chunk(self, final: bool = False) -> bool:
        """Upload buffered data to file (sync wrapper)."""
        if not final:
            return False
        if self.buffer:
            # Run the async operation in the event loop (`_pipe_file` decodes).
            self.fs.pipe_file(self.path, self.buffer.getvalue())
        return True


class ACPPath(BaseUPath[AcpInfo]):
    """Path for ACP filesystem."""

    __slots__ = ()


class ACPFileSystem(BaseAsyncFileSystem[ACPPath, AcpInfo]):
    """Async filesystem for ACP sessions."""

    protocol = "acp"
    sep = "/"
    upath_cls = ACPPath

    def __init__(
        self,
        client: Client,
        session_id: str,
        *,
        use_cli_find: bool = True,
        command_timeout: int = 30,
        **kwargs: Any,
    ) -> None:
        """Initialize ACP filesystem.

        Args:
            client: ACP client for operations
            session_id: Session identifier
            use_cli_find: Use CLI find command for _find/_glob operations.
                When True (default), uses a single `find` command for recursive
                file discovery, which is much more efficient over the protocol
                barrier than walking the tree with multiple ls calls.
            command_timeout: Seconds a terminal command (listing, stat, tests) may take
                on the client; longer ones (copies, finds) get at least their own
            **kwargs: Additional filesystem options
        """
        super().__init__(**kwargs)
        self.client = client
        self.session_id = session_id
        self.requests = ACPRequests(client, session_id)
        self.notifications = ACPNotifications(client, session_id)
        self.command_provider = get_os_command_provider()
        self.use_cli_find = use_cli_find
        self.command_timeout = command_timeout

    async def _run_command(
        self, command: str, *, timeout: int | None = None, **kwargs: Any
    ) -> tuple[str, int]:
        """Run ``command`` in a client terminal; its output and exit code.

        Raises:
            TimeoutError: The command did not finish in time (a slow client is no
                missing file)
        """
        seconds = max(timeout or 0, self.command_timeout)
        output, exit_code = await self.requests.run_command(
            command, timeout_seconds=seconds, **kwargs
        )
        if exit_code is None:
            msg = f"{command!r} did not finish within {seconds}s"
            raise TimeoutError(msg)
        return output, exit_code

    def _local_path(self, path: str) -> str:
        """``path`` without the ``acp://`` prefix (the root stays ``/``)."""
        stripped = self._strip_protocol(path)
        return (stripped if isinstance(stripped, str) else stripped[0]) or "/"

    async def _cat_file(
        self, path: str, start: int | None = None, end: int | None = None, **kwargs: Any
    ) -> bytes:
        """Read file content via ACP session.

        Args:
            path: File path to read
            start: Start byte position (not supported by ACP)
            end: End byte position (not supported by ACP)
            **kwargs: Additional options

        Returns:
            File content as bytes

        Raises:
            NotImplementedError: If byte range is requested (ACP doesn't support
                partial reads)
        """
        path = self._local_path(path)
        if start is not None or end is not None:
            raise NotImplementedError("ACP filesystem does not support byte range reads")

        mime_type = guess_type(path)

        if not is_binary_mime(mime_type):
            # Text (or unknown) file - use read_text_file directly
            try:
                content = await self.requests.read_text_file(path)
                return content.encode("utf-8")
            except TimeoutError:  # A slow client, not a missing file
                raise
            except Exception as e:
                raise FileNotFoundError(f"Could not read file {path}: {e}") from e

        # Binary file - use base64 encoding via terminal command
        try:
            b64_cmd = self.command_provider.get_command("base64_encode")
            cmd_str = b64_cmd.create_command(path)
            output, exit_code = await self._run_command(
                cmd_str,
                timeout=30,
                output_byte_limit=MAX_COMMAND_OUTPUT_BYTES,
                fail_on_truncation=True,
            )

            if exit_code != 0:
                raise FileNotFoundError(f"Could not read binary file {path}: {output}")  # noqa: TRY301

            return b64_cmd.parse_command(output)
        except TimeoutError:  # A slow client, not a missing file
            raise
        except Exception as e:
            raise FileNotFoundError(f"Could not read file {path}: {e}") from e

    cat_file = sync_wrapper(_cat_file)

    async def _put_file(
        self, lpath: str, rpath: str, mode: str = "overwrite", **kwargs: Any
    ) -> None:
        """Upload a local file to the remote ACP filesystem.

        Args:
            lpath: Local filesystem path to read from
            rpath: Remote path to write to (protocol prefix already stripped)
            mode: Write mode
            **kwargs: Additional options
        """
        rpath = self._local_path(rpath)
        content = Path(lpath).read_bytes()
        try:
            await self.requests.write_text_file(rpath, content.decode("utf-8"))
        except TimeoutError:  # A slow client, not a missing file
            raise
        except Exception as e:
            raise OSError(f"Could not write {lpath} to {rpath}: {e}") from e

    put_file = sync_wrapper(_put_file)

    async def _pipe_file(
        self,
        path: str,
        value: bytes,
        mode: str = "overwrite",
        **kwargs: Any,
    ) -> None:
        """Write bytes directly to a file path.

        This is the fsspec standard method for writing data to a file.
        Wraps _put_file for compatibility.

        Args:
            path: File path to write
            value: Bytes to write
            mode: Write mode, either 'overwrite' or 'append'
            **kwargs: Additional options
        """
        path = self._local_path(path)
        val = value.decode() if isinstance(value, bytes) else value
        try:
            await self.requests.write_text_file(path, val)
        except TimeoutError:  # A slow client, not a missing file
            raise
        except Exception as e:
            raise OSError(f"Could not write file {path}: {e}") from e

    pipe_file = sync_wrapper(_pipe_file)

    @overload
    async def _ls(self, path: str, detail: Literal[True] = ..., **kwargs: Any) -> list[AcpInfo]: ...

    @overload
    async def _ls(self, path: str, detail: Literal[False], **kwargs: Any) -> list[str]: ...

    async def _ls(self, path: str, detail: bool = True, **kwargs: Any) -> list[AcpInfo] | list[str]:
        """List directory contents via terminal command.

        Uses 'ls -la' command through ACP terminal to get directory listings.

        Args:
            path: Directory path to list
            detail: Whether to return detailed file information
            **kwargs: Additional options

        Returns:
            List of file information dictionaries or file names
        """
        path = self._local_path(path)
        # Use OS-specific command to list directory contents
        list_cmd = self.command_provider.get_command("list_directory")
        ls_cmd = list_cmd.create_command(path)

        try:
            output, exit_code = await self._run_command(
                ls_cmd,
                output_byte_limit=MAX_COMMAND_OUTPUT_BYTES,
                fail_on_truncation=True,
            )

            if exit_code != 0:
                raise FileNotFoundError(f"Error listing directory {path!r}: {output}")  # noqa: TRY301

            result = list_cmd.parse_command(output, path)
            if detail:
                return [
                    AcpInfo(
                        name=item.path,  # fsspec expects full path in 'name'
                        type="file" if item.type == "link" else item.type,
                        size=item.size,
                        islink=item.type == "link",
                        timestamp=item.timestamp,
                        permissions=item.permissions,
                    )
                    for item in result
                ]
            return [item.path for item in result]  # Return full paths for consistency

        except TimeoutError:  # A slow client, not a missing file
            raise

        except Exception as e:
            raise FileNotFoundError(f"Could not list directory {path}: {e}") from e

    ls = sync_wrapper(_ls)

    async def _info(self, path: str, **kwargs: Any) -> AcpInfo:
        """Get file information via stat command.

        Args:
            path: File path to get info for
            **kwargs: Additional options

        Returns:
            File information dictionary
        """
        path = self._local_path(path)
        info_cmd = self.command_provider.get_command("file_info")
        stat_cmd = info_cmd.create_command(path)

        try:
            output, exit_code = await self._run_command(stat_cmd)

            if exit_code != 0:
                raise FileNotFoundError(f"File not found: {path}")
            file_info = info_cmd.parse_command(output.strip(), path)
            return AcpInfo(
                name=file_info.path,
                type="file" if file_info.type == "link" else file_info.type,
                size=file_info.size,
                islink=file_info.type == "link",
                timestamp=file_info.timestamp,
                permissions=file_info.permissions,
            )

        except TimeoutError:  # A slow client, not a missing file
            raise

        except (OSError, ValueError) as e:
            # Fallback: try to get basic info from ls
            try:
                ls_result = await self._ls(str(Path(path).parent), detail=True)
                filename = Path(path).name

                for item in ls_result:
                    if Path(item["name"]).name == filename:
                        return AcpInfo(
                            name=path,  # fsspec expects full path in 'name'
                            type=item["type"],
                            size=item["size"],
                            islink=item.get("islink", False),
                            timestamp=item.get("timestamp"),
                            permissions=item.get("permissions"),
                        )

                raise FileNotFoundError(f"File not found: {path}")
            except TimeoutError:  # A slow client, not a missing file
                raise
            except OSError, ValueError:
                raise FileNotFoundError(f"Could not get file info for {path}: {e}") from e

    info = sync_wrapper(_info)

    async def _exists(self, path: str, **kwargs: Any) -> bool:
        """Check if file exists via test command.

        Args:
            path: File path to check
            **kwargs: Additional options

        Returns:
            True if file exists, False otherwise
        """
        path = self._local_path(path)
        exists_cmd = self.command_provider.get_command("exists")
        test_cmd = exists_cmd.create_command(path)

        try:
            output, exit_code = await self._run_command(test_cmd)
        except TimeoutError:  # A slow client, not a missing file
            raise
        except OSError, ValueError:
            return False
        else:
            return exists_cmd.parse_command(output, exit_code)

    exists = sync_wrapper(_exists)

    async def _isdir(self, path: str, **kwargs: Any) -> bool:
        """Check if path is a directory via test command.

        Args:
            path: Path to check
            **kwargs: Additional options

        Returns:
            True if path is a directory, False otherwise
        """
        path = self._local_path(path)
        isdir_cmd = self.command_provider.get_command("is_directory")
        test_cmd = isdir_cmd.create_command(path)

        try:
            output, exit_code = await self._run_command(test_cmd)
        except TimeoutError:  # A slow client, not a missing file
            raise
        except OSError, ValueError:
            return False
        else:
            return isdir_cmd.parse_command(output, exit_code)

    isdir = sync_wrapper(_isdir)

    async def _isfile(self, path: str, **kwargs: Any) -> bool:
        """Check if path is a file via test command.

        Args:
            path: Path to check
            **kwargs: Additional options

        Returns:
            True if path is a file, False otherwise
        """
        path = self._local_path(path)
        isfile_cmd = self.command_provider.get_command("is_file")
        test_cmd = isfile_cmd.create_command(path)

        try:
            output, exit_code = await self._run_command(test_cmd)
        except TimeoutError:  # A slow client, not a missing file
            raise
        except OSError, ValueError:
            return False
        else:
            return isfile_cmd.parse_command(output, exit_code)

    isfile = sync_wrapper(_isfile)

    async def _makedirs(self, path: str, exist_ok: bool = False, **kwargs: Any) -> None:
        """Create directories via mkdir command.

        Args:
            path: Directory path to create
            exist_ok: Don't raise error if directory already exists
            **kwargs: Additional options
        """
        path = self._local_path(path)
        # fsspec's makedirs always creates the parents; `exist_ok` only decides
        # whether an existing directory is an error.
        if not exist_ok and await self._exists(path):
            raise FileExistsError(path)
        create_cmd = self.command_provider.get_command("create_directory")
        mkdir_cmd = create_cmd.create_command(path, parents=True)

        try:
            output, exit_code = await self._run_command(mkdir_cmd)
            success = create_cmd.parse_command(output, exit_code)
            if not success:
                raise OSError(f"Error creating directory {path}: {output}")  # noqa: TRY301
        except TimeoutError:  # A slow client, not a missing file
            raise
        except Exception as e:
            raise OSError(f"Could not create directory {path}: {e}") from e

    makedirs = sync_wrapper(_makedirs)

    async def _cp_file(self, path1: str, path2: str, **kwargs: Any) -> None:
        """Copy a file from path1 to path2.

        Uses CLI cp/copy command for efficiency - single round-trip and
        native binary file support without base64 encoding overhead.

        Args:
            path1: Source file path
            path2: Destination file path
            **kwargs: Additional options
        """
        path1 = self._local_path(path1)
        path2 = self._local_path(path2)
        copy_cmd = self.command_provider.get_command("copy_path")
        cmd_str = copy_cmd.create_command(path1, path2, recursive=False)

        try:
            output, exit_code = await self._run_command(cmd_str, timeout=30)
            success = copy_cmd.parse_command(output, exit_code)
            if not success:
                raise OSError(f"Error copying {path1} to {path2}: {output}")  # noqa: TRY301
        except TimeoutError:  # A slow client, not a missing file
            raise
        except Exception as e:
            raise OSError(f"Could not copy {path1} to {path2}: {e}") from e

    cp_file = sync_wrapper(_cp_file)

    async def _rm(
        self,
        path: str,
        recursive: bool = False,
        batch_size: int | None = None,
        maxdepth: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Remove file or directory via rm command.

        Args:
            path: Path to remove
            recursive: Remove directories recursively
            batch_size: Batch size when removing directories (recursively)
            maxdepth: Maximum recursion depth (not supported by the remote rm command)
            **kwargs: Additional options
        """
        path = self._local_path(path)
        if recursive and maxdepth is not None:
            raise NotImplementedError("Depth-limited recursive removal is not supported")
        remove_cmd = self.command_provider.get_command("remove_path")
        rm_cmd = remove_cmd.create_command(path, recursive=recursive)

        try:
            output, exit_code = await self._run_command(rm_cmd)
            success = remove_cmd.parse_command(output, exit_code)
            if not success:
                raise OSError(f"Error removing {path}: {output}")  # noqa: TRY301
        except TimeoutError:  # A slow client, not a missing file
            raise
        except Exception as e:
            raise OSError(f"Could not remove {path}: {e}") from e

    rm = sync_wrapper(_rm)

    @overload
    async def _find(
        self,
        path: str,
        maxdepth: int | None = None,
        withdirs: bool = False,
        *,
        detail: Literal[False] = False,
        **kwargs: Any,
    ) -> list[str]: ...

    @overload
    async def _find(
        self,
        path: str,
        maxdepth: int | None = None,
        withdirs: bool = False,
        *,
        detail: Literal[True],
        **kwargs: Any,
    ) -> dict[str, AcpInfo]: ...

    async def _find(
        self,
        path: str,
        maxdepth: int | None = None,
        withdirs: bool = False,
        **kwargs: Any,
    ) -> list[str] | dict[str, AcpInfo]:
        """Find files recursively.

        When use_cli_find is enabled, uses a single CLI find command instead of
        walking the directory tree with multiple ls calls. This is much more
        efficient over the protocol barrier.

        Args:
            path: Root path to search from
            maxdepth: Maximum depth to descend (None for unlimited)
            withdirs: Include directories in results
            **kwargs: Additional options (detail=True returns dict with info)

        Returns:
            List of paths, or dict mapping paths to info if detail=True
        """
        if not self.use_cli_find:
            # Fall back to default fsspec implementation (walks tree with _ls)
            return await super()._find(path, maxdepth=maxdepth, withdirs=withdirs, **kwargs)  # type: ignore[no-any-return]

        detail = kwargs.get("detail", False)
        stripped = self._strip_protocol(path)
        search_path = stripped if isinstance(stripped, str) else stripped[0]

        # Determine file_type filter
        file_type: Literal["file", "directory", "all"] = "all" if withdirs else "file"

        # Use anyenv find command
        find_cmd = self.command_provider.get_command("find")
        cmd_str = find_cmd.create_command(
            search_path, maxdepth=maxdepth, file_type=file_type, with_stats=detail
        )

        try:
            output, exit_code = await self._run_command(
                cmd_str,
                timeout=60,
                output_byte_limit=MAX_COMMAND_OUTPUT_BYTES,
                fail_on_truncation=True,
            )

            if exit_code != 0:
                # If find fails, fall back to default implementation
                logger.warning("CLI find failed, falling back to walk: %s", output)
                return await super()._find(path, maxdepth=maxdepth, withdirs=withdirs, **kwargs)  # type: ignore[no-any-return]

            entries = find_cmd.parse_command(output, search_path)

            if detail:
                # Return dict with info from find output
                return {
                    entry.path: AcpInfo(
                        name=entry.path,
                        type="file" if entry.type == "link" else entry.type,
                        size=entry.size,
                        islink=entry.type == "link",
                        timestamp=entry.timestamp,
                        permissions=entry.permissions,
                    )
                    for entry in entries
                    if entry.name not in (".", "..")
                }
            return [entry.path for entry in entries if entry.name not in (".", "..")]

        except Exception as e:  # noqa: BLE001
            logger.warning("CLI find error, falling back to walk: %s", e)
            return await super()._find(path, maxdepth=maxdepth, withdirs=withdirs, **kwargs)  # type: ignore[no-any-return]

    find = sync_wrapper(_find)  # pyright: ignore[reportAssignmentType]

    def open(
        self,
        path: str,
        mode: str = "rb",
        block_size: int | None = None,
        cache_options: dict[str, Any] | None = None,
        compression: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> ACPFile:
        """Open file for reading or writing.

        Args:
            path: File path to open
            mode: File mode ('rb', 'wb', 'ab', 'xb')
            block_size: Block size for reading/writing
            cache_options: Cache options for reading/writing
            compression: Compression options for reading/writing
            **kwargs: Additional options

        Returns:
            File-like object
        """
        # Convert text modes to binary modes for fsspec compatibility
        match mode:
            case "r":
                mode = "rb"
            case "w":
                mode = "wb"
            case "a":
                mode = "ab"
            case "x":
                mode = "xb"

        return ACPFile(self, path, mode, **kwargs)
