"""Notes MCP server exposing local note search, read, and creation tools via FastMCP."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from mcpowered_agent.config.settings import get_settings
from mcpowered_agent.utils.helpers import resolve_safe_path
from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)

mcp = FastMCP(
    "notes-server",
    instructions="Manage local text notes safely inside the configured notes directory.",
)

_ALLOWED_TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".json", ".csv", ".log"}


def _get_notes_dir(notes_dir: Path | None = None) -> Path:
    """Resolve and ensure the active notes directory exists."""
    if notes_dir is not None:
        target = notes_dir.resolve()
    else:
        env_dir = os.getenv("NOTES_DIRECTORY", "").strip()
        if env_dir:
            target = Path(env_dir).resolve()
        else:
            target = get_settings(require_llm=False).notes_directory.resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def search_notes_impl(query: str, notes_dir: Path | None = None) -> dict[str, Any]:
    """Search text files in the notes directory using case-insensitive matching."""
    cleaned_query = query.strip() if isinstance(query, str) else ""
    if not cleaned_query:
        raise ValueError("Search query must not be empty.")

    base_dir = _get_notes_dir(notes_dir)
    needle = cleaned_query.lower()
    matches: list[dict[str, Any]] = []

    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in _ALLOWED_TEXT_EXTENSIONS and entry.suffix != "":
            continue
        resolved = entry.resolve()
        if not resolved.is_relative_to(base_dir):
            continue

        try:
            text = resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping unreadable note %s: %s", entry.name, exc)
            continue

        matching_lines: list[dict[str, Any]] = []
        for idx, line in enumerate(text.splitlines(), start=1):
            if needle in line.lower():
                matching_lines.append({"line_number": idx, "text": line})

        filename_match = needle in entry.name.lower()
        if filename_match or matching_lines:
            matches.append(
                {
                    "filename": entry.name,
                    "filename_match": filename_match,
                    "match_count": len(matching_lines),
                    "matching_lines": matching_lines[:10],
                }
            )

    logger.info("search_notes query=%r matches=%d", cleaned_query, len(matches))
    return {
        "query": cleaned_query,
        "count": len(matches),
        "matches": matches,
    }


def read_note_impl(filename: str, notes_dir: Path | None = None) -> dict[str, Any]:
    """Read a note safely from within the configured notes directory."""
    base_dir = _get_notes_dir(notes_dir)
    target = resolve_safe_path(base_dir, filename)

    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Note {filename!r} was not found in the notes directory.")

    content = target.read_text(encoding="utf-8")
    logger.info("read_note filename=%s bytes=%d", target.name, len(content.encode("utf-8")))
    return {
        "filename": target.name,
        "content": content,
        "size_bytes": len(content.encode("utf-8")),
    }


def create_note_impl(
    filename: str,
    content: str,
    overwrite: bool = False,
    notes_dir: Path | None = None,
) -> dict[str, Any]:
    """Create a new note in the notes directory with filename validation and overwrite protection."""
    if not isinstance(content, str):
        raise ValueError("Note content must be a string.")

    base_dir = _get_notes_dir(notes_dir)
    target = resolve_safe_path(base_dir, filename)

    if target.suffix and target.suffix.lower() not in _ALLOWED_TEXT_EXTENSIONS:
        raise ValueError(
            f"Unsupported note extension {target.suffix!r}. "
            f"Allowed extensions: {sorted(_ALLOWED_TEXT_EXTENSIONS)}"
        )

    if target.exists() and not overwrite:
        raise FileExistsError(
            f"Note {target.name!r} already exists. Pass overwrite=True to replace it."
        )

    existed = target.exists()
    target.write_text(content, encoding="utf-8")
    logger.info("create_note filename=%s overwritten=%s", target.name, existed)
    return {
        "filename": target.name,
        "status": "overwritten" if existed else "created",
        "size_bytes": len(content.encode("utf-8")),
    }


def list_notes_impl(notes_dir: Path | None = None) -> dict[str, Any]:
    """List all valid text note files inside the configured notes directory."""
    base_dir = _get_notes_dir(notes_dir)
    notes: list[dict[str, Any]] = []

    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in _ALLOWED_TEXT_EXTENSIONS and entry.suffix != "":
            continue
        resolved = entry.resolve()
        if not resolved.is_relative_to(base_dir):
            continue
        stat = resolved.stat()
        notes.append(
            {
                "filename": entry.name,
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )

    logger.info("list_notes count=%d", len(notes))
    return {"count": len(notes), "notes": notes}


def update_note_impl(
    filename: str,
    content: str,
    append: bool = False,
    notes_dir: Path | None = None,
) -> dict[str, Any]:
    """Replace or append content in an existing note safely."""
    if not isinstance(content, str):
        raise ValueError("Note content must be a string.")

    base_dir = _get_notes_dir(notes_dir)
    target = resolve_safe_path(base_dir, filename)

    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Note {filename!r} was not found in the notes directory.")

    if append:
        existing = target.read_text(encoding="utf-8")
        separator = "" if (not existing or existing.endswith("\n") or content.startswith("\n")) else "\n"
        new_content = f"{existing}{separator}{content}"
    else:
        new_content = content

    target.write_text(new_content, encoding="utf-8")
    logger.info("update_note filename=%s append=%s", target.name, append)
    return {
        "filename": target.name,
        "status": "appended" if append else "updated",
        "size_bytes": len(new_content.encode("utf-8")),
    }


def delete_note_impl(filename: str, notes_dir: Path | None = None) -> dict[str, Any]:
    """Delete an existing note inside the notes directory safely."""
    base_dir = _get_notes_dir(notes_dir)
    target = resolve_safe_path(base_dir, filename)

    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Note {filename!r} was not found in the notes directory.")

    target.unlink()
    logger.info("delete_note filename=%s", target.name)
    return {"filename": target.name, "status": "deleted"}


@mcp.tool()
def search_notes(query: str) -> dict[str, Any]:
    """Search text notes inside the notes directory using case-insensitive matching.

    Args:
        query: Non-empty text keyword or phrase to search across note filenames and contents.
    """
    return search_notes_impl(query)


@mcp.tool()
def read_note(filename: str) -> dict[str, Any]:
    """Read the full contents of a specific note inside the notes directory.

    Args:
        filename: Name of the note file (no directory traversal or path separators).
    """
    return read_note_impl(filename)


@mcp.tool()
def create_note(filename: str, content: str, overwrite: bool = False) -> dict[str, Any]:
    """Create a new note file inside the notes directory.

    Args:
        filename: Valid note filename without path separators (e.g., 'meeting_notes.txt').
        content: Text content to write to the note.
        overwrite: Set to True only when explicitly permitted to overwrite an existing note.
    """
    return create_note_impl(filename, content, overwrite=overwrite)


@mcp.tool()
def list_notes() -> dict[str, Any]:
    """List all notes currently available in the notes directory."""
    return list_notes_impl()


@mcp.tool()
def update_note(filename: str, content: str, append: bool = False) -> dict[str, Any]:
    """Update an existing note by replacing or appending text.

    Args:
        filename: Name of an existing note inside the notes directory.
        content: New text content to write or append.
        append: Set True to append to the existing note instead of replacing it.
    """
    return update_note_impl(filename, content, append=append)


@mcp.tool()
def delete_note(filename: str) -> dict[str, Any]:
    """Delete a note file from the notes directory.

    Args:
        filename: Name of the note file to delete (no directory traversal).
    """
    return delete_note_impl(filename)


def main() -> None:
    """Run the Notes MCP server over stdio transport."""
    logger.info("Starting Notes MCP server over stdio")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

