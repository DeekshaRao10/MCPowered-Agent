"""Integration tests for MCPClient discovering and executing tools over stdio."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from mcpowered_agent.mcp.client import (
    MCPClient,
    MCPConnectionError,
    MCPServerConfig,
)


async def test_mcp_client_discovers_and_executes_notes_tools(tmp_path: Path) -> None:
    config = MCPServerConfig(
        name="notes",
        command=sys.executable,
        args=["-m", "mcpowered_agent.servers.notes_server"],
        env={"NOTES_DIRECTORY": str(tmp_path)},
        timeout_seconds=15.0,
    )

    async with MCPClient(config) as client:
        assert client.is_connected is True

        tools = await client.list_tools()
        tool_names = {tool.name for tool in tools}
        assert {"search_notes", "read_note", "create_note"}.issubset(tool_names)

        for tool in tools:
            assert tool.server_name == "notes"
            assert tool.description
            assert isinstance(tool.input_schema, dict)

        create_res = await client.call_tool(
            "create_note",
            {"filename": "mcp_test.txt", "content": "Hello from MCP stdio client!"},
        )
        assert create_res.is_error is False
        assert "created" in create_res.content

        search_res = await client.call_tool("search_notes", {"query": "HELLO"})
        assert search_res.is_error is False
        parsed_search = json.loads(search_res.content)
        assert parsed_search["count"] == 1
        assert parsed_search["matches"][0]["filename"] == "mcp_test.txt"

        read_res = await client.call_tool("read_note", {"filename": "mcp_test.txt"})
        assert read_res.is_error is False
        parsed_read = json.loads(read_res.content)
        assert parsed_read["content"] == "Hello from MCP stdio client!"

        traversal_res = await client.call_tool("read_note", {"filename": "../escape.txt"})
        assert traversal_res.is_error is True

    assert client.is_connected is False
    with pytest.raises(MCPConnectionError):
        await client.list_tools()


async def test_mcp_client_handles_connection_failure() -> None:
    config = MCPServerConfig(
        name="broken",
        command="nonexistent_mcp_binary_12345",
        args=[],
        timeout_seconds=3.0,
    )
    client = MCPClient(config)

    with pytest.raises(MCPConnectionError):
        await client.connect()

    assert client.is_connected is False

