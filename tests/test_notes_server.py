"""Unit tests for the Notes MCP server domain functions."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcpowered_agent.servers.notes_server import (
    create_note_impl,
    delete_note_impl,
    list_notes_impl,
    read_note_impl,
    search_notes_impl,
    update_note_impl,
)
from mcpowered_agent.utils.helpers import PathSecurityError


def test_create_and_read_note(tmp_path: Path) -> None:
    created = create_note_impl("project_plan.txt", "Phase 1: Build Notes MCP server", notes_dir=tmp_path)
    assert created["filename"] == "project_plan.txt"
    assert created["status"] == "created"

    read_back = read_note_impl("project_plan.txt", notes_dir=tmp_path)
    assert read_back["filename"] == "project_plan.txt"
    assert read_back["content"] == "Phase 1: Build Notes MCP server"


def test_create_note_prevents_overwrite_without_permission(tmp_path: Path) -> None:
    create_note_impl("daily.txt", "Initial entry", notes_dir=tmp_path)

    with pytest.raises(FileExistsError):
        create_note_impl("daily.txt", "Replaced entry", notes_dir=tmp_path)

    overwritten = create_note_impl(
        "daily.txt",
        "Replaced entry",
        overwrite=True,
        notes_dir=tmp_path,
    )
    assert overwritten["status"] == "overwritten"
    assert read_note_impl("daily.txt", notes_dir=tmp_path)["content"] == "Replaced entry"


def test_search_notes_case_insensitive(tmp_path: Path) -> None:
    create_note_impl("alpha.txt", "Model Context Protocol\nSecond line", notes_dir=tmp_path)
    create_note_impl("beta.md", "Unrelated shopping list", notes_dir=tmp_path)

    result = search_notes_impl("model context", notes_dir=tmp_path)
    assert result["count"] == 1
    assert result["matches"][0]["filename"] == "alpha.txt"
    assert result["matches"][0]["match_count"] == 1
    assert result["matches"][0]["matching_lines"][0]["line_number"] == 1


def test_search_notes_empty_query_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        search_notes_impl("   ", notes_dir=tmp_path)


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "../secret.txt",
        "..\\secret.txt",
        "nested/note.txt",
        "/etc/passwd",
        ".hidden.txt",
    ],
)
def test_notes_block_directory_traversal_and_invalid_names(
    tmp_path: Path,
    bad_name: str,
) -> None:
    with pytest.raises(PathSecurityError):
        read_note_impl(bad_name, notes_dir=tmp_path)

    with pytest.raises(PathSecurityError):
        create_note_impl(bad_name, "content", notes_dir=tmp_path)


def test_read_missing_note_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_note_impl("does_not_exist.txt", notes_dir=tmp_path)


def test_list_update_and_delete_notes(tmp_path: Path) -> None:
    create_note_impl("first.txt", "Line 1", notes_dir=tmp_path)
    create_note_impl("second.md", "Notes", notes_dir=tmp_path)

    listed = list_notes_impl(notes_dir=tmp_path)
    assert listed["count"] == 2
    assert [n["filename"] for n in listed["notes"]] == ["first.txt", "second.md"]

    appended = update_note_impl("first.txt", "Line 2", append=True, notes_dir=tmp_path)
    assert appended["status"] == "appended"
    assert read_note_impl("first.txt", notes_dir=tmp_path)["content"] == "Line 1\nLine 2"

    replaced = update_note_impl("first.txt", "Fresh content", append=False, notes_dir=tmp_path)
    assert replaced["status"] == "updated"
    assert read_note_impl("first.txt", notes_dir=tmp_path)["content"] == "Fresh content"

    deleted = delete_note_impl("second.md", notes_dir=tmp_path)
    assert deleted == {"filename": "second.md", "status": "deleted"}
    assert list_notes_impl(notes_dir=tmp_path)["count"] == 1

    with pytest.raises(FileNotFoundError):
        delete_note_impl("second.md", notes_dir=tmp_path)

