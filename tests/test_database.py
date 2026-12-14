"""Tests for SQLite database, Database MCP server, GitHub client, and multi-server MCP."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import httpx
import pytest

from mcpowered_agent.agent.executor import ToolExecutionRecord
from mcpowered_agent.agent.memory import ConversationMemory
from mcpowered_agent.database.connection import DatabaseConnection
from mcpowered_agent.database.models import RecordRepository
from mcpowered_agent.integrations.github_client import (
    GitHubAuthError,
    GitHubClient,
    GitHubClientError,
    GitHubNotFoundError,
    GitHubRateLimitError,
)
from mcpowered_agent.mcp.client import MCPServerConfig
from mcpowered_agent.mcp.manager import MCPManager
from mcpowered_agent.servers.database_server import (
    add_record_impl,
    delete_record_impl,
    get_all_records_impl,
    search_records_impl,
    update_record_impl,
)


def test_sqlite_schema_and_record_repository(tmp_path: Path) -> None:
    db_file = tmp_path / "test_agent.db"
    db = DatabaseConnection(db_file)
    db.initialize()

    with db.get_connection() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    assert {"records", "conversations", "messages"}.issubset(tables)

    repo = RecordRepository(db)
    created = repo.add_record("MCP Note", "Parameterized SQL keeps queries safe.")
    assert created.id >= 1
    assert created.title == "MCP Note"

    all_records = repo.get_all_records()
    assert len(all_records) == 1

    # Ensure LIKE wildcards are escaped safely and search is case-insensitive
    repo.add_record("100% Coverage", "Pytest suite")
    percent_matches = repo.search_records("100%")
    assert len(percent_matches) == 1
    assert percent_matches[0].title == "100% Coverage"

    sql_injection_probe = repo.search_records("'; DROP TABLE records; --")
    assert sql_injection_probe == []
    assert len(repo.get_all_records()) == 2


def test_database_server_impl_functions(tmp_path: Path) -> None:
    db_file = tmp_path / "srv.db"
    added = add_record_impl("Architecture", "Build once, connect any tool", db_path=db_file)
    assert added["status"] == "created"
    assert added["record"]["title"] == "Architecture"

    fetched = get_all_records_impl(db_path=db_file)
    assert fetched["count"] == 1

    searched = search_records_impl("connect any tool", db_path=db_file)
    assert searched["count"] == 1

    rec_id = added["record"]["id"]
    updated = update_record_impl(rec_id, title="Updated Title", db_path=db_file)
    assert updated["status"] == "updated"
    assert updated["record"]["title"] == "Updated Title"
    assert updated["record"]["content"] == "Build once, connect any tool"

    deleted = delete_record_impl(rec_id, db_path=db_file)
    assert deleted == {"status": "deleted", "id": rec_id}
    assert get_all_records_impl(db_path=db_file)["count"] == 0

    with pytest.raises(LookupError):
        delete_record_impl(rec_id, db_path=db_file)


async def test_github_client_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/search/repositories":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "full_name": "modelcontextprotocol/python-sdk",
                            "description": "Official MCP Python SDK",
                            "html_url": "https://github.com/modelcontextprotocol/python-sdk",
                            "stargazers_count": 5000,
                            "language": "Python",
                        }
                    ]
                },
            )
        if request.url.path == "/repos/octocat/Hello-World":
            return httpx.Response(
                200,
                json={
                    "full_name": "octocat/Hello-World",
                    "description": "My first repository",
                    "html_url": "https://github.com/octocat/Hello-World",
                    "stargazers_count": 100,
                    "forks_count": 20,
                    "open_issues_count": 3,
                    "language": "Ruby",
                    "default_branch": "master",
                    "updated_at": "2026-01-01T00:00:00Z",
                },
            )
        if request.url.path == "/users/octocat/repos":
            return httpx.Response(
                200,
                json=[
                    {
                        "full_name": "octocat/Spoon-Knife",
                        "description": "Forking test",
                        "html_url": "https://github.com/octocat/Spoon-Knife",
                        "stargazers_count": 999,
                        "language": "HTML",
                        "updated_at": "2026-01-02T00:00:00Z",
                    }
                ],
            )
        if request.url.path == "/repos/octocat/Hello-World/readme":
            encoded = base64.b64encode(b"# Hello World\nSample README").decode("ascii")
            return httpx.Response(
                200,
                json={
                    "name": "README.md",
                    "html_url": "https://github.com/octocat/Hello-World/blob/master/README.md",
                    "encoding": "base64",
                    "content": encoded,
                },
            )
        if request.url.path == "/repos/octocat/Hello-World/issues":
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 42,
                        "title": "Add MCP support",
                        "state": "open",
                        "user": {"login": "octocat"},
                        "comments": 2,
                        "html_url": "https://github.com/octocat/Hello-World/issues/42",
                        "updated_at": "2026-01-03T00:00:00Z",
                    }
                ],
            )
        if request.url.path == "/search/code":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "path": "src/server.py",
                            "name": "server.py",
                            "repository": {"full_name": "modelcontextprotocol/python-sdk"},
                            "html_url": "https://github.com/modelcontextprotocol/python-sdk/blob/main/src/server.py",
                            "sha": "abc123",
                        }
                    ]
                },
            )
        if request.url.path == "/repos/missing/repo":
            return httpx.Response(404, json={"message": "Not Found"})
        if request.url.path == "/repos/rate/limit":
            return httpx.Response(
                403,
                headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1700000000"},
                json={"message": "API rate limit exceeded"},
            )
        if request.url.path == "/repos/auth/fail":
            return httpx.Response(401, json={"message": "Bad credentials"})
        raise httpx.ConnectError("Network down", request=request)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        gh = GitHubClient(token="fake-token", client=http_client)

        search = await gh.search_repositories("mcp")
        assert len(search) == 1
        assert search[0]["name"] == "modelcontextprotocol/python-sdk"

        repo = await gh.get_repository("octocat", "Hello-World")
        assert repo["stars"] == 100
        assert repo["default_branch"] == "master"

        user_repos = await gh.get_user_repositories("octocat")
        assert user_repos[0]["name"] == "octocat/Spoon-Knife"

        readme = await gh.get_repository_readme("octocat", "Hello-World")
        assert "Sample README" in readme["content"]

        issues = await gh.list_issues("octocat", "Hello-World")
        assert issues[0]["number"] == 42
        assert issues[0]["author"] == "octocat"

        code = await gh.search_code("FastMCP")
        assert code[0]["path"] == "src/server.py"

        with pytest.raises(GitHubNotFoundError):
            await gh.get_repository("missing", "repo")

        with pytest.raises(GitHubRateLimitError):
            await gh.get_repository("rate", "limit")

        with pytest.raises(GitHubAuthError):
            await gh.get_repository("auth", "fail")

        with pytest.raises(GitHubClientError, match="network error"):
            await gh.get_repository("network", "down")


async def test_multi_server_manager_discovers_all_three_servers(tmp_path: Path) -> None:
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    db_file = tmp_path / "multi.db"

    configs = [
        MCPServerConfig(
            name="notes",
            command=sys.executable,
            args=["-m", "mcpowered_agent.servers.notes_server"],
            env={"NOTES_DIRECTORY": str(notes_dir)},
        ),
        MCPServerConfig(
            name="github",
            command=sys.executable,
            args=["-m", "mcpowered_agent.servers.github_server"],
        ),
        MCPServerConfig(
            name="database",
            command=sys.executable,
            args=["-m", "mcpowered_agent.servers.database_server"],
            env={"DATABASE_PATH": str(db_file)},
        ),
    ]

    async with MCPManager(configs) as manager:
        statuses = {s.name: s for s in manager.get_server_statuses()}
        assert statuses["notes"].connected and statuses["notes"].tool_count == 6
        assert statuses["github"].connected and statuses["github"].tool_count == 6
        assert statuses["database"].connected and statuses["database"].tool_count == 5

        tool_names = {t.qualified_name for t in manager.list_tools()}
        assert tool_names == {
            "search_notes",
            "read_note",
            "create_note",
            "list_notes",
            "update_note",
            "delete_note",
            "search_repositories",
            "get_repository",
            "get_user_repositories",
            "get_repository_readme",
            "list_issues",
            "search_code",
            "search_records",
            "get_all_records",
            "add_record",
            "update_record",
            "delete_record",
        }

        # Execute across both Notes and Database servers through unified MCPManager
        note_res = await manager.call_tool(
            "create_note",
            {"filename": "phase3.txt", "content": "Multi-server MCP active"},
        )
        assert not note_res.is_error

        db_res = await manager.call_tool(
            "add_record",
            {"title": "Phase 3", "content": "Database MCP server verified"},
        )
        assert not db_res.is_error
        parsed = json.loads(db_res.content)
        assert parsed["status"] == "created"


def test_conversation_memory_sessions_and_clear(tmp_path: Path) -> None:
    memory = ConversationMemory(tmp_path / "memory.db")
    memory.add_message("s1", "user", "Hello")
    memory.add_message(
        "s1",
        "assistant",
        "Hi there!",
        tool_executions=[
            ToolExecutionRecord(
                call_id="c1",
                tool_name="list_notes",
                server_name="notes",
                arguments={},
                output='{"count": 1}',
                is_error=False,
                duration_ms=12.5,
            )
        ],
    )
    memory.add_message("s2", "user", "Second session")

    s1_msgs = memory.get_recent_messages("s1", limit=10)
    assert s1_msgs == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]

    persisted_history = memory.get_session_history("s1", limit=10)
    assert len(persisted_history[1]["tool_executions"]) == 1
    assert persisted_history[1]["tool_executions"][0].tool_name == "list_notes"

    exported_md = memory.export_session_markdown("s1")
    assert "list_notes" in exported_md
    assert "Hi there!" in exported_md

    sessions = {s.session_id: s for s in memory.list_sessions()}
    assert {"s1", "s2"}.issubset(sessions)
    assert sessions["s1"].title == "Hello"

    memory.clear_session("s1")
    assert memory.get_recent_messages("s1", limit=10) == []
    assert len(memory.get_recent_messages("s2", limit=10)) == 1
