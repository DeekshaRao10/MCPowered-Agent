"""Database MCP server exposing safe, parameterized SQLite record tools via FastMCP."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from mcpowered_agent.config.settings import get_settings
from mcpowered_agent.database.connection import DatabaseConnection
from mcpowered_agent.database.models import RecordRepository
from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)

mcp = FastMCP(
    "database-server",
    instructions="Search, retrieve, and store structured records in the SQLite database.",
)


def _get_repository(db_path: Path | None = None) -> RecordRepository:
    if db_path is not None:
        resolved_path = db_path.resolve()
    else:
        env_db = os.getenv("DATABASE_PATH", "").strip()
        if env_db:
            resolved_path = Path(env_db).resolve()
        else:
            resolved_path = get_settings(require_llm=False).database_path.resolve()
    return RecordRepository(DatabaseConnection(resolved_path))


def search_records_impl(query: str, db_path: Path | None = None) -> dict[str, Any]:
    """Search database records safely using parameterized SQL."""
    repo = _get_repository(db_path)
    records = repo.search_records(query)
    return {
        "query": query.strip(),
        "count": len(records),
        "records": [record.to_dict() for record in records],
    }


def get_all_records_impl(db_path: Path | None = None) -> dict[str, Any]:
    """Retrieve all records from the SQLite database."""
    repo = _get_repository(db_path)
    records = repo.get_all_records()
    return {
        "count": len(records),
        "records": [record.to_dict() for record in records],
    }


def add_record_impl(title: str, content: str, db_path: Path | None = None) -> dict[str, Any]:
    """Insert a new record into the SQLite database using parameterized SQL."""
    repo = _get_repository(db_path)
    record = repo.add_record(title, content)
    return {
        "status": "created",
        "record": record.to_dict(),
    }


def update_record_impl(
    record_id: int,
    title: str | None = None,
    content: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Update an existing SQLite record safely using parameterized SQL."""
    repo = _get_repository(db_path)
    record = repo.update_record(record_id, title=title, content=content)
    return {
        "status": "updated",
        "record": record.to_dict(),
    }


def delete_record_impl(record_id: int, db_path: Path | None = None) -> dict[str, Any]:
    """Delete an existing SQLite record by ID using parameterized SQL."""
    repo = _get_repository(db_path)
    repo.delete_record(record_id)
    return {
        "status": "deleted",
        "id": record_id,
    }


@mcp.tool()
def search_records(query: str) -> dict[str, Any]:
    """Search database records case-insensitively across title and content.

    Args:
        query: Non-empty search keyword or phrase.
    """
    return search_records_impl(query)


@mcp.tool()
def get_all_records() -> dict[str, Any]:
    """Retrieve all stored records from the SQLite database."""
    return get_all_records_impl()


@mcp.tool()
def add_record(title: str, content: str) -> dict[str, Any]:
    """Add a new structured record to the SQLite database.

    Args:
        title: Short descriptive title for the record.
        content: Body content of the record.
    """
    return add_record_impl(title, content)


@mcp.tool()
def update_record(
    record_id: int,
    title: str | None = None,
    content: str | None = None,
) -> dict[str, Any]:
    """Update an existing record in the SQLite database by ID.

    Args:
        record_id: Positive integer ID of the record to update.
        title: Optional replacement title.
        content: Optional replacement body content.
    """
    return update_record_impl(record_id, title=title, content=content)


@mcp.tool()
def delete_record(record_id: int) -> dict[str, Any]:
    """Delete a record from the SQLite database by ID.

    Args:
        record_id: Positive integer ID of the record to delete.
    """
    return delete_record_impl(record_id)


def main() -> None:
    """Run the Database MCP server over stdio transport."""
    logger.info("Starting Database MCP server over stdio")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

