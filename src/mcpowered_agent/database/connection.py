"""SQLite database connection management and schema initialization."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)

_SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class DatabaseConnection:
    """Manages SQLite connections and schema initialization safely."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialized = False

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection with automatic commit/rollback."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create required tables and indexes if they do not exist."""
        schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self.get_connection() as conn:
            conn.executescript(schema_sql)
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "tool_logs_json" not in columns:
                conn.execute("ALTER TABLE messages ADD COLUMN tool_logs_json TEXT")
        self._initialized = True
        logger.info("Initialized SQLite database at %s", self.db_path)

    def ensure_initialized(self) -> None:
        """Initialize the schema once per DatabaseConnection instance."""
        if not self._initialized:
            self.initialize()

