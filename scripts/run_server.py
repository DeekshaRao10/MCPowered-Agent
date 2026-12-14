"""CLI helper to start any built-in MCP server over stdio."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for launching an MCP server."""
    parser = argparse.ArgumentParser(description="Run an MCPowered-Agent MCP server over stdio.")
    parser.add_argument(
        "server",
        choices=["notes", "github", "database"],
        help="Name of the MCP server to run.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Dispatch to the requested MCP server entrypoint."""
    args = parse_args(argv)

    if args.server == "notes":
        from mcpowered_agent.servers.notes_server import main as run_notes

        run_notes()
    elif args.server == "github":
        from mcpowered_agent.servers.github_server import main as run_github

        run_github()
    elif args.server == "database":
        from mcpowered_agent.servers.database_server import main as run_database

        run_database()


if __name__ == "__main__":
    main()

