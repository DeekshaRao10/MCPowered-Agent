"""Unit and integration tests for ToolRegistry, MCPManager, Sarvam client, and MCPAgent."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mcpowered_agent.agent.core import AgentRuntime, MCPAgent
from mcpowered_agent.agent.memory import ConversationMemory
from mcpowered_agent.config.settings import ConfigurationError, Settings
from mcpowered_agent.integrations.openai_client import OpenAIClient
from mcpowered_agent.mcp.client import MCPServerConfig, MCPToolDefinition
from mcpowered_agent.mcp.manager import MCPManager
from mcpowered_agent.mcp.tool_registry import ToolRegistry, ToolValidationError


class FakeChatCompletionsAPI:
    """Fake `client.chat.completions` supporting queued scripted responses."""

    def __init__(self, scripted_responses: list[Any]) -> None:
        self._responses = list(scripted_responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("No more scripted chat completion responses available.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def _chat_reply(
    response_id: str,
    content: str = "",
    tool_calls: list[tuple[str, str, dict[str, Any]]] | None = None,
) -> SimpleNamespace:
    formatted_calls = [
        SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for call_id, name, args in (tool_calls or [])
    ]
    return SimpleNamespace(
        id=response_id,
        model="sarvam-105b",
        usage={"total_tokens": 50},
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    tool_calls=formatted_calls,
                )
            )
        ],
    )


def _make_fake_sarvam(scripted_responses: list[Any]) -> tuple[OpenAIClient, FakeChatCompletionsAPI]:
    fake_chat = FakeChatCompletionsAPI(scripted_responses)
    fake_sdk_client = SimpleNamespace(chat=SimpleNamespace(completions=fake_chat))
    client = OpenAIClient(
        api_key="sarvam-test-key",
        model="sarvam-105b",
        client=fake_sdk_client,  # type: ignore[arg-type]
    )
    return client, fake_chat


def test_tool_registry_validates_and_disambiguates() -> None:
    registry = ToolRegistry()
    registry.register_tools(
        "alpha",
        [
            MCPToolDefinition(
                server_name="alpha",
                name="ping",
                description="Alpha ping",
                input_schema={
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            )
        ],
    )
    registry.register_tools(
        "beta",
        [
            MCPToolDefinition(
                server_name="beta",
                name="ping",
                description="Beta ping",
                input_schema={"type": "object", "properties": {}},
            )
        ],
    )

    openai_tools = registry.to_openai_tools()
    names = {t["function"]["name"] for t in openai_tools}
    assert names == {"ping", "beta__ping"}
    assert registry.resolve_tool("beta__ping") == ("beta", "ping")

    with pytest.raises(ToolValidationError):
        registry.validate_arguments("ping", {})

    assert registry.validate_arguments("ping", {"target": "localhost"}) == {"target": "localhost"}


async def test_mcp_manager_isolates_failed_server(tmp_path: Path) -> None:
    configs = [
        MCPServerConfig(
            name="notes",
            command=sys.executable,
            args=["-m", "mcpowered_agent.servers.notes_server"],
            env={"NOTES_DIRECTORY": str(tmp_path)},
        ),
        MCPServerConfig(
            name="broken",
            command="definitely_missing_executable_999",
            args=[],
            timeout_seconds=2.0,
        ),
    ]

    async with MCPManager(configs) as manager:
        statuses = {s.name: s for s in manager.get_server_statuses()}
        assert statuses["notes"].connected is True
        assert statuses["notes"].tool_count == 6
        assert statuses["broken"].connected is False
        assert statuses["broken"].error is not None

        tool_names = {t.qualified_name for t in manager.list_tools()}
        assert {
            "search_notes",
            "read_note",
            "create_note",
            "list_notes",
            "update_note",
            "delete_note",
        } == tool_names


async def test_agent_executes_multi_step_mcp_tools(tmp_path: Path) -> None:
    scripted = [
        _chat_reply(
            "resp_1",
            tool_calls=[
                (
                    "call_1",
                    "create_note",
                    {"filename": "sprint.txt", "content": "MCPowered-Agent Phase 2 passed"},
                )
            ],
        ),
        _chat_reply(
            "resp_2",
            tool_calls=[("call_2", "read_note", {"filename": "sprint.txt"})],
        ),
        _chat_reply(
            "resp_3",
            content="Created sprint.txt and verified its contents: MCPowered-Agent Phase 2 passed.",
        ),
    ]
    llm_client, fake_api = _make_fake_sarvam(scripted)

    events: list[str] = []

    def on_event(event_type: str, _payload: dict[str, Any]) -> None:
        events.append(event_type)

    notes_config = MCPServerConfig(
        name="notes",
        command=sys.executable,
        args=["-m", "mcpowered_agent.servers.notes_server"],
        env={"NOTES_DIRECTORY": str(tmp_path)},
    )

    async with MCPManager([notes_config]) as manager:
        agent = MCPAgent(llm_client, manager, max_iterations=5)
        result = await agent.run(
            "Create a note named sprint.txt and read it back.",
            session_id="test-session",
            on_tool_event=on_event,
        )

    assert result.error is None
    assert "MCPowered-Agent Phase 2 passed" in result.answer
    assert result.iterations == 3
    assert [t.tool_name for t in result.tool_executions] == ["create_note", "read_note"]
    assert all(not t.is_error for t in result.tool_executions)
    assert events == ["tool_start", "tool_complete", "tool_start", "tool_complete"]
    assert (tmp_path / "sprint.txt").read_text(encoding="utf-8") == "MCPowered-Agent Phase 2 passed"

    # Verify discovered MCP tools were passed dynamically to Sarvam Chat Completions
    first_call_tools = {t["function"]["name"] for t in fake_api.calls[0]["tools"]}
    assert first_call_tools == {
        "search_notes",
        "read_note",
        "create_note",
        "list_notes",
        "update_note",
        "delete_note",
    }


async def test_agent_handles_tool_errors_and_iteration_limit(tmp_path: Path) -> None:
    looping_call = _chat_reply(
        "resp_loop",
        tool_calls=[("call_missing", "read_note", {"filename": "missing.txt"})],
    )
    synthesis_reply = _chat_reply(
        "resp_final",
        content="The requested note does not exist after checking.",
    )
    llm_client, fake_api = _make_fake_sarvam([looping_call, looping_call, synthesis_reply])

    notes_config = MCPServerConfig(
        name="notes",
        command=sys.executable,
        args=["-m", "mcpowered_agent.servers.notes_server"],
        env={"NOTES_DIRECTORY": str(tmp_path)},
    )

    async with MCPManager([notes_config]) as manager:
        agent = MCPAgent(llm_client, manager, max_iterations=2)
        result = await agent.run("Read missing.txt", session_id="err-session")

    assert result.iterations == 2
    assert len(result.tool_executions) == 2
    assert all(t.is_error for t in result.tool_executions)
    assert "does not exist" in result.answer
    assert "tools" not in fake_api.calls[-1]


async def test_agent_persists_history_in_sqlite_memory(tmp_path: Path) -> None:
    scripted = [
        _chat_reply("resp_m1", content="Remembered that your favorite protocol is MCP."),
        _chat_reply("resp_m2", content="You told me your favorite protocol is MCP."),
    ]
    llm_client, fake_api = _make_fake_sarvam(scripted)
    memory = ConversationMemory(tmp_path / "agent_mem.db")

    async with MCPManager([]) as manager:
        agent = MCPAgent(llm_client, manager, memory=memory)
        first = await agent.run("My favorite protocol is MCP.", session_id="persist-1")
        assert "MCP" in first.answer

        second = await agent.run("What did I say?", session_id="persist-1")
        assert "MCP" in second.answer

    # Second call must include system prompt + prior SQLite conversation history
    second_messages = fake_api.calls[1]["messages"]
    assert second_messages[0]["role"] == "system"
    assert second_messages[1:] == [
        {"role": "user", "content": "My favorite protocol is MCP."},
        {"role": "assistant", "content": "Remembered that your favorite protocol is MCP."},
        {"role": "user", "content": "What did I say?"},
    ]


def test_sarvam_settings_and_headers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    empty_env = tmp_path / ".env"
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "s.db"))
    monkeypatch.setenv("NOTES_DIRECTORY", str(tmp_path / "notes"))

    missing_settings = Settings.from_env(env_file=empty_env)
    with pytest.raises(ConfigurationError, match="SARVAM_API_KEY"):
        missing_settings.validate(require_llm=True)

    monkeypatch.setenv("SARVAM_API_KEY", "sarvam_test_key")
    settings = Settings.from_env(env_file=empty_env)
    settings.validate(require_llm=True, ensure_dirs=True)
    assert settings.sarvam_api_key == "sarvam_test_key"
    assert settings.sarvam_model == "sarvam-105b"
    assert settings.sarvam_base_url == "https://api.sarvam.ai/v1"

    client = OpenAIClient(settings)
    assert client._client.default_headers.get("api-subscription-key") == "sarvam_test_key"


def test_agent_runtime_without_sarvam_key_still_connects_mcp(tmp_path: Path) -> None:
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    settings = Settings(
        sarvam_api_key="",
        sarvam_model="sarvam-105b",
        database_path=tmp_path / "runtime.db",
        notes_directory=notes_dir,
        project_root=Path(__file__).resolve().parents[1],
    )
    settings.validate(require_llm=False, ensure_dirs=True)

    runtime = AgentRuntime(settings=settings, auto_connect=True)
    try:
        assert runtime.is_llm_ready is False
        statuses = {s.name: s for s in runtime.get_server_statuses()}
        assert statuses["notes"].connected is True
        assert statuses["github"].connected is True
        assert statuses["database"].connected is True
        assert len(runtime.get_available_tools()) == 17

        reply = runtime.chat("Hello", session_id="no-key")
        assert reply.error is not None
        assert "SARVAM_API_KEY" in reply.error
    finally:
        runtime.shutdown()
