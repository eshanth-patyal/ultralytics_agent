from __future__ import annotations

from pathlib import Path


def read_source_at_line(
    repo_root: Path,
    relative_path: str,
    line: int,
    end_line: int | None = None,
    padding: int = 8,
) -> str:
    """Return numbered source lines around a location in the Ultralytics checkout."""
    relative_path = (relative_path or "").strip().lstrip("/")
    if not relative_path:
        return "A relative path is required."

    root = repo_root.resolve()
    path = (root / relative_path).resolve()
    if root != path and root not in path.parents:
        return f"Path is outside the repo: {relative_path}"
    if not path.is_file():
        return f"File not found: {relative_path}"

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return f"{relative_path} is empty."

    if line < 1:
        return "line must be 1 or greater."

    if end_line and end_line >= line:
        start = line
        stop = end_line
    else:
        start = line - padding
        stop = line + padding

    start = max(1, start)
    stop = min(len(lines), stop)
    numbered = [f"{number}: {lines[number - 1]}" for number in range(start, stop + 1)]
    return f"{relative_path}:{start}-{stop}\n" + "\n".join(numbered)
