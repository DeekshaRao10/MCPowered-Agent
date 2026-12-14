"""Initialize the SQLite database schema and optionally seed sample records."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mcpowered_agent.config.settings import get_settings
from mcpowered_agent.database.connection import DatabaseConnection
from mcpowered_agent.database.models import RecordRepository


def main(argv: list[str] | None = None) -> None:
    """Create database tables and optionally seed starter records."""
    parser = argparse.ArgumentParser(description="Initialize MCPowered-Agent SQLite database.")
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Insert sample records if the records table is currently empty.",
    )
    args = parser.parse_args(argv)

    settings = get_settings(require_llm=False, ensure_dirs=True)
    db = DatabaseConnection(settings.database_path)
    db.initialize()
    print(f"Database initialized at: {settings.database_path}")

    if args.seed:
        repo = RecordRepository(db)
        if not repo.get_all_records():
            repo.add_record(
                "MCP Architecture Principle",
                "Build once, connect any tool. All agent tool calls flow through MCP.",
            )
            repo.add_record(
                "Supported Built-in Servers",
                "Notes Server, GitHub Server, and SQLite Database Server.",
            )
            print("Seeded 2 sample records.")
        else:
            print("Records table already contains data; skipped seeding.")


if __name__ == "__main__":
    main()

