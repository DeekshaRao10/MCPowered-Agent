"""Independent FastMCP servers and default server configuration factory."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcpowered_agent.config.settings import Settings
    from mcpowered_agent.mcp.client import MCPServerConfig


def build_default_server_configs(settings: Settings) -> list[MCPServerConfig]:
    """Build stdio MCPServerConfig entries for the built-in Notes, GitHub, and Database servers."""
    from mcpowered_agent.mcp.client import MCPServerConfig

    python_exe = sys.executable
    src_path = str((settings.project_root / "src").resolve())
    existing_pythonpath = os.getenv("PYTHONPATH", "").strip()
    pythonpath = (
        f"{src_path}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else src_path
    )

    base_env = {
        "PYTHONPATH": pythonpath,
        "LOG_LEVEL": settings.log_level,
    }
    github_env = dict(base_env)
    if settings.github_token:
        github_env["GITHUB_TOKEN"] = settings.github_token

    return [
        MCPServerConfig(
            name="notes",
            command=python_exe,
            args=["-m", "mcpowered_agent.servers.notes_server"],
            env={**base_env, "NOTES_DIRECTORY": str(settings.notes_directory)},
            cwd=str(settings.project_root),
        ),
        MCPServerConfig(
            name="github",
            command=python_exe,
            args=["-m", "mcpowered_agent.servers.github_server"],
            env=github_env,
            cwd=str(settings.project_root),
        ),
        MCPServerConfig(
            name="database",
            command=python_exe,
            args=["-m", "mcpowered_agent.servers.database_server"],
            env={**base_env, "DATABASE_PATH": str(settings.database_path)},
            cwd=str(settings.project_root),
        ),
    ]
