"""Line ranges of ``fs/read_text_file``."""


def select_lines(content: str, line: int | None, limit: int | None) -> str:
    """The lines from ``line`` (1-based, default 1), at most ``limit`` of them.

    ``limit=0`` reads no lines; ``None`` means no limit. Line endings are kept.
    """
    if line is None and limit is None:
        return content
    lines = content.splitlines(keepends=True)
    start = max(line - 1, 0) if line is not None else 0
    end = len(lines) if limit is None else start + limit
    return "".join(lines[start:end])
