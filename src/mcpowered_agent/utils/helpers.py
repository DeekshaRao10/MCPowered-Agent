"""Shared validation, path-safety, and formatting helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class PathSecurityError(ValueError):
    """Raised when a requested file path violates directory boundaries or naming rules."""


def validate_note_filename(filename: str) -> str:
    """Validate a note filename to prevent path traversal and invalid characters."""
    if not isinstance(filename, str):
        raise PathSecurityError("Filename must be a string.")

    cleaned = filename.strip()
    if not cleaned:
        raise PathSecurityError("Filename must not be empty.")

    if "\x00" in cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise PathSecurityError(
            f"Invalid filename {filename!r}: path separators and '..' are not allowed."
        )

    if not _SAFE_FILENAME_RE.match(cleaned):
        raise PathSecurityError(
            f"Invalid filename {filename!r}: use letters, numbers, '.', '_', or '-' only."
        )

    return cleaned


def resolve_safe_path(base_dir: Path, filename: str) -> Path:
    """Resolve a filename safely inside `base_dir`, blocking directory traversal."""
    safe_name = validate_note_filename(filename)
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / safe_name).resolve()

    if candidate == base_resolved or not candidate.is_relative_to(base_resolved):
        raise PathSecurityError(
            f"Access denied for {filename!r}: path escapes the allowed directory."
        )

    return candidate


def safe_json_dumps(data: Any, indent: int | None = None) -> str:
    """Serialize data to JSON with a safe fallback for non-JSON-native objects."""
    return json.dumps(data, indent=indent, default=str, ensure_ascii=False)


def truncate_text(text: str, max_length: int = 500) -> str:
    """Truncate text cleanly to at most `max_length` characters."""
    if max_length < 4:
        return text[:max_length]
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."

