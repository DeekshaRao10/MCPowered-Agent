"""Typed data models and parameterized SQLite repositories."""

from __future__ import annotations

from dataclasses import dataclass

from mcpowered_agent.database.connection import DatabaseConnection


@dataclass(slots=True)
class RecordModel:
    """Represents a row in the `records` table."""

    id: int
    title: str
    content: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class ConversationModel:
    """Represents a row in the `conversations` table."""

    session_id: str
    title: str | None
    created_at: str
    updated_at: str


@dataclass(slots=True)
class MessageModel:
    """Represents a row in the `messages` table."""

    id: int
    session_id: str
    role: str
    content: str
    created_at: str


class RecordRepository:
    """Safe, parameterized SQLite operations for the `records` table."""

    def __init__(self, db: DatabaseConnection) -> None:
        self.db = db
        self.db.ensure_initialized()

    def add_record(self, title: str, content: str) -> RecordModel:
        """Insert a new record using parameterized SQL."""
        cleaned_title = title.strip() if isinstance(title, str) else ""
        cleaned_content = content.strip() if isinstance(content, str) else ""
        if not cleaned_title:
            raise ValueError("Record title must not be empty.")
        if not cleaned_content:
            raise ValueError("Record content must not be empty.")

        with self.db.get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO records (title, content) VALUES (?, ?)",
                (cleaned_title, cleaned_content),
            )
            row_id = cursor.lastrowid
            row = conn.execute(
                "SELECT id, title, content, created_at, updated_at FROM records WHERE id = ?",
                (row_id,),
            ).fetchone()

        assert row is not None
        return RecordModel(
            id=int(row["id"]),
            title=str(row["title"]),
            content=str(row["content"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def get_all_records(self) -> list[RecordModel]:
        """Retrieve all records ordered from newest to oldest."""
        with self.db.get_connection() as conn:
            rows = conn.execute(
                "SELECT id, title, content, created_at, updated_at "
                "FROM records ORDER BY id DESC"
            ).fetchall()

        return [
            RecordModel(
                id=int(row["id"]),
                title=str(row["title"]),
                content=str(row["content"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        ]

    def search_records(self, query: str) -> list[RecordModel]:
        """Search records case-insensitively by title or content using parameterized LIKE."""
        cleaned_query = query.strip() if isinstance(query, str) else ""
        if not cleaned_query:
            raise ValueError("Search query must not be empty.")

        escaped = (
            cleaned_query.lower()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        pattern = f"%{escaped}%"

        with self.db.get_connection() as conn:
            rows = conn.execute(
                "SELECT id, title, content, created_at, updated_at "
                "FROM records "
                "WHERE lower(title) LIKE ? ESCAPE '\\' OR lower(content) LIKE ? ESCAPE '\\' "
                "ORDER BY id DESC",
                (pattern, pattern),
            ).fetchall()

        return [
            RecordModel(
                id=int(row["id"]),
                title=str(row["title"]),
                content=str(row["content"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        ]

    def update_record(
        self,
        record_id: int,
        *,
        title: str | None = None,
        content: str | None = None,
    ) -> RecordModel:
        """Update an existing record's title and/or content using parameterized SQL."""
        if not isinstance(record_id, int) or isinstance(record_id, bool) or record_id < 1:
            raise ValueError("record_id must be a positive integer.")

        new_title = title.strip() if isinstance(title, str) else None
        new_content = content.strip() if isinstance(content, str) else None
        if title is not None and not new_title:
            raise ValueError("Updated title must not be empty.")
        if content is not None and not new_content:
            raise ValueError("Updated content must not be empty.")
        if new_title is None and new_content is None:
            raise ValueError("Provide at least one of title or content to update.")

        with self.db.get_connection() as conn:
            existing = conn.execute(
                "SELECT id, title, content FROM records WHERE id = ?",
                (record_id,),
            ).fetchone()
            if existing is None:
                raise LookupError(f"Record with id={record_id} was not found.")

            final_title = new_title if new_title is not None else str(existing["title"])
            final_content = new_content if new_content is not None else str(existing["content"])
            conn.execute(
                "UPDATE records "
                "SET title = ?, content = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
                "WHERE id = ?",
                (final_title, final_content, record_id),
            )
            row = conn.execute(
                "SELECT id, title, content, created_at, updated_at FROM records WHERE id = ?",
                (record_id,),
            ).fetchone()

        assert row is not None
        return RecordModel(
            id=int(row["id"]),
            title=str(row["title"]),
            content=str(row["content"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def delete_record(self, record_id: int) -> bool:
        """Delete a record by ID using parameterized SQL."""
        if not isinstance(record_id, int) or isinstance(record_id, bool) or record_id < 1:
            raise ValueError("record_id must be a positive integer.")

        with self.db.get_connection() as conn:
            cursor = conn.execute("DELETE FROM records WHERE id = ?", (record_id,))
            if cursor.rowcount == 0:
                raise LookupError(f"Record with id={record_id} was not found.")
        return True

