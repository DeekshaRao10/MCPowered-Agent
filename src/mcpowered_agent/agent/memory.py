"""SQLite-backed multi-session conversation memory with tool-log persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from mcpowered_agent.agent.executor import ToolExecutionRecord
from mcpowered_agent.database.connection import DatabaseConnection
from mcpowered_agent.database.models import ConversationModel, MessageModel
from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)

_VALID_ROLES = {"user", "assistant", "system"}


def _serialize_tool_executions(tool_executions: list[Any] | None) -> str | None:
    if not tool_executions:
        return None
    serialized: list[dict[str, Any]] = []
    for item in tool_executions:
        if is_dataclass(item):
            serialized.append(asdict(item))
        elif isinstance(item, dict):
            serialized.append(dict(item))
    return json.dumps(serialized, default=str) if serialized else None


def _deserialize_tool_executions(raw_json: str | None) -> list[ToolExecutionRecord]:
    if not raw_json:
        return []
    try:
        items = json.loads(raw_json)
    except ValueError:
        return []
    if not isinstance(items, list):
        return []
    records: list[ToolExecutionRecord] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        records.append(
            ToolExecutionRecord(
                call_id=str(item.get("call_id", "")),
                tool_name=str(item.get("tool_name", "")),
                server_name=str(item.get("server_name", "unknown")),
                arguments=item.get("arguments") if isinstance(item.get("arguments"), dict) else {},
                output=str(item.get("output", "")),
                is_error=bool(item.get("is_error", False)),
                duration_ms=float(item.get("duration_ms", 0.0)),
            )
        )
    return records


class ConversationMemory:
    """Persists multi-session conversation history and tool activity in SQLite."""

    def __init__(self, db_path: str | Path | DatabaseConnection) -> None:
        self.db = (
            db_path
            if isinstance(db_path, DatabaseConnection)
            else DatabaseConnection(db_path)
        )
        self.db.ensure_initialized()

    def ensure_session(self, session_id: str, title: str | None = None) -> ConversationModel:
        """Create a conversation session row if it does not already exist."""
        cleaned_id = session_id.strip() if isinstance(session_id, str) else ""
        if not cleaned_id:
            raise ValueError("session_id must not be empty.")

        with self.db.get_connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO conversations (session_id, title) VALUES (?, ?)",
                (cleaned_id, title),
            )
            row = conn.execute(
                "SELECT session_id, title, created_at, updated_at "
                "FROM conversations WHERE session_id = ?",
                (cleaned_id,),
            ).fetchone()

        assert row is not None
        return ConversationModel(
            session_id=str(row["session_id"]),
            title=row["title"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_executions: list[Any] | None = None,
    ) -> MessageModel:
        """Store a message (and optional tool execution logs) for `session_id`."""
        if role not in _VALID_ROLES:
            raise ValueError(f"Invalid message role {role!r}. Must be one of {sorted(_VALID_ROLES)}.")
        cleaned_content = content.strip() if isinstance(content, str) else ""
        if not cleaned_content:
            raise ValueError("Message content must not be empty.")

        self.ensure_session(session_id)
        tool_logs_json = _serialize_tool_executions(tool_executions)

        with self.db.get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO messages (session_id, role, content, tool_logs_json) "
                "VALUES (?, ?, ?, ?)",
                (session_id, role, cleaned_content, tool_logs_json),
            )
            conn.execute(
                "UPDATE conversations "
                "SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), "
                "    title = COALESCE(title, ?) "
                "WHERE session_id = ?",
                (cleaned_content[:60] if role == "user" else None, session_id),
            )
            row = conn.execute(
                "SELECT id, session_id, role, content, created_at FROM messages WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()

        assert row is not None
        return MessageModel(
            id=int(row["id"]),
            session_id=str(row["session_id"]),
            role=str(row["role"]),
            content=str(row["content"]),
            created_at=str(row["created_at"]),
        )

    def get_recent_messages(
        self,
        session_id: str,
        limit: int = 20,
    ) -> list[dict[str, str]]:
        """Retrieve the most recent `{role, content}` messages for LLM context."""
        if limit < 1:
            return []

        with self.db.get_connection() as conn:
            rows = conn.execute(
                "SELECT role, content FROM ("
                "  SELECT id, role, content FROM messages "
                "  WHERE session_id = ? ORDER BY id DESC LIMIT ?"
                ") ORDER BY id ASC",
                (session_id, int(limit)),
            ).fetchall()

        return [{"role": str(row["role"]), "content": str(row["content"])} for row in rows]

    def get_session_history(
        self,
        session_id: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve messages with persisted tool execution logs and timestamps."""
        if limit < 1:
            return []

        with self.db.get_connection() as conn:
            rows = conn.execute(
                "SELECT role, content, tool_logs_json, created_at FROM ("
                "  SELECT id, role, content, tool_logs_json, created_at FROM messages "
                "  WHERE session_id = ? ORDER BY id DESC LIMIT ?"
                ") ORDER BY id ASC",
                (session_id, int(limit)),
            ).fetchall()

        return [
            {
                "role": str(row["role"]),
                "content": str(row["content"]),
                "created_at": str(row["created_at"]),
                "tool_executions": _deserialize_tool_executions(row["tool_logs_json"]),
            }
            for row in rows
        ]

    def export_session_markdown(self, session_id: str) -> str:
        """Render a conversation session and its tool logs as clean Markdown."""
        history = self.get_session_history(session_id, limit=500)
        lines = [f"# MCPowered-Agent Conversation (`{session_id}`)", ""]
        if not history:
            lines.append("_No messages in this session._")
            return "\n".join(lines)

        for entry in history:
            speaker = "User" if entry["role"] == "user" else "Assistant"
            lines.append(f"## {speaker} ({entry['created_at']})")
            lines.append("")
            lines.append(entry["content"])
            lines.append("")
            tools: list[ToolExecutionRecord] = entry.get("tool_executions") or []
            if tools:
                lines.append("### MCP Tool Calls")
                for rec in tools:
                    status = "ERROR" if rec.is_error else "OK"
                    lines.append(
                        f"- `{rec.tool_name}` (`{rec.server_name}`, {status}, {rec.duration_ms:.0f} ms)"
                    )
                lines.append("")
        return "\n".join(lines)

    def list_sessions(self) -> list[ConversationModel]:
        """List all saved conversation sessions ordered by most recently updated."""
        with self.db.get_connection() as conn:
            rows = conn.execute(
                "SELECT session_id, title, created_at, updated_at "
                "FROM conversations ORDER BY updated_at DESC"
            ).fetchall()

        return [
            ConversationModel(
                session_id=str(row["session_id"]),
                title=row["title"],
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        ]

    def clear_session(self, session_id: str) -> None:
        """Delete all stored messages for `session_id`."""
        with self.db.get_connection() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute(
                "UPDATE conversations "
                "SET title = NULL, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
                "WHERE session_id = ?",
                (session_id,),
            )
        logger.info("Cleared conversation history for session '%s'", session_id)
