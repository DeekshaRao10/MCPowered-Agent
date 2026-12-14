"""Core AI agent orchestrating LLM reasoning, dynamic MCP tool calling, and memory."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Coroutine, Protocol, TypeVar

from mcpowered_agent.agent.executor import (
    AgentExecutor,
    ToolEventCallback,
    ToolExecutionRecord,
)
from mcpowered_agent.agent.memory import ConversationMemory
from mcpowered_agent.agent.planner import AgentPlanner
from mcpowered_agent.config.settings import Settings, get_settings
from mcpowered_agent.database.models import ConversationModel
from mcpowered_agent.integrations.openai_client import OpenAIClient, OpenAIClientError
from mcpowered_agent.mcp.manager import MCPManager, ServerStatus
from mcpowered_agent.mcp.tool_registry import RegisteredTool
from mcpowered_agent.servers import build_default_server_configs
from mcpowered_agent.utils.logger import get_logger

_T = TypeVar("_T")

logger = get_logger(__name__)


class MemoryStore(Protocol):
    """Protocol for conversation history backends used by MCPAgent."""

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_executions: list[Any] | None = None,
    ) -> Any:
        """Persist a message in the given session."""

    def get_recent_messages(self, session_id: str, limit: int = 20) -> list[dict[str, str]]:
        """Return recent `{role, content}` messages ordered chronologically."""

    def clear_session(self, session_id: str) -> None:
        """Clear messages for a session."""


class InMemorySessionStore:
    """Lightweight fallback session store when SQLite memory is not attached."""

    def __init__(self) -> None:
        self._sessions: dict[str, list[dict[str, str]]] = {}

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_executions: list[Any] | None = None,
    ) -> None:
        del tool_executions
        self._sessions.setdefault(session_id, []).append({"role": role, "content": content})

    def get_recent_messages(self, session_id: str, limit: int = 20) -> list[dict[str, str]]:
        messages = self._sessions.get(session_id, [])
        return list(messages[-limit:])

    def clear_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


@dataclass(slots=True)
class AgentResponse:
    """Final response returned by `MCPAgent.run`."""

    session_id: str
    answer: str
    tool_executions: list[ToolExecutionRecord] = field(default_factory=list)
    iterations: int = 0
    error: str | None = None


class MCPAgent:
    """AI agent that dynamically discovers and executes tools over MCP."""

    def __init__(
        self,
        llm_client: OpenAIClient,
        mcp_manager: MCPManager,
        *,
        memory: MemoryStore | None = None,
        planner: AgentPlanner | None = None,
        executor: AgentExecutor | None = None,
        max_iterations: int = 8,
        history_window: int = 20,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self.llm_client = llm_client
        self.mcp_manager = mcp_manager
        self.memory: MemoryStore = memory or InMemorySessionStore()
        self.planner = planner or AgentPlanner()
        self.executor = executor or AgentExecutor(mcp_manager)
        self.max_iterations = max_iterations
        self.history_window = history_window

    async def run(
        self,
        user_message: str,
        *,
        session_id: str = "default",
        on_tool_event: ToolEventCallback | None = None,
    ) -> AgentResponse:
        """Process a user message through the LLM + MCP tool-calling loop."""
        cleaned_message = user_message.strip() if isinstance(user_message, str) else ""
        if not cleaned_message:
            raise ValueError("User message must not be empty.")

        history = self.memory.get_recent_messages(session_id, limit=self.history_window)
        input_items: list[dict[str, Any]] = [
            {"role": item["role"], "content": item["content"]}
            for item in history
            if item.get("role") in {"user", "assistant"} and item.get("content")
        ]
        input_items.append({"role": "user", "content": cleaned_message})

        tool_executions: list[ToolExecutionRecord] = []
        iterations = 0

        try:
            for iteration in range(self.max_iterations):
                iterations = iteration + 1
                available_tools = self.mcp_manager.list_tools()
                llm_tools = self.mcp_manager.get_openai_tools()
                plan = self.planner.build_plan(
                    cleaned_message,
                    available_tools,
                    iteration=iteration,
                    max_iterations=self.max_iterations,
                )

                llm_response = await self.llm_client.generate_response(
                    input_items,
                    instructions=plan.instructions,
                    tools=llm_tools if llm_tools else None,
                    tool_choice=plan.tool_choice,
                )

                if not llm_response.tool_calls:
                    final_answer = llm_response.text or "I completed the request."
                    self.memory.add_message(session_id, "user", cleaned_message)
                    self.memory.add_message(
                        session_id,
                        "assistant",
                        final_answer,
                        tool_executions=tool_executions,
                    )
                    return AgentResponse(
                        session_id=session_id,
                        answer=final_answer,
                        tool_executions=tool_executions,
                        iterations=iterations,
                    )

                if llm_response.raw_output:
                    input_items.extend(llm_response.raw_output)

                for tool_call in llm_response.tool_calls:
                    record = await self.executor.execute(
                        tool_call,
                        on_tool_event=on_tool_event,
                    )
                    tool_executions.append(record)
                    input_items.append(
                        self.llm_client.format_tool_result_item(
                            tool_call.call_id,
                            record.output,
                        )
                    )

            # Max iterations reached while the model was still requesting tools:
            # perform one final synthesis call without tools so the user gets a grounded reply.
            logger.warning(
                "Reached max_iterations=%d for session '%s'; synthesizing final answer.",
                self.max_iterations,
                session_id,
            )
            final_synthesis = await self.llm_client.generate_response(
                input_items,
                instructions=(
                    "Maximum tool-calling iterations reached. Do not request any further tools. "
                    "Summarize what you found and explain any remaining steps clearly."
                ),
                tools=None,
                tool_choice="none",
            )
            final_answer = (
                final_synthesis.text
                or "Reached the maximum tool-calling iterations before completing all steps."
            )
            self.memory.add_message(session_id, "user", cleaned_message)
            self.memory.add_message(
                session_id,
                "assistant",
                final_answer,
                tool_executions=tool_executions,
            )
            return AgentResponse(
                session_id=session_id,
                answer=final_answer,
                tool_executions=tool_executions,
                iterations=iterations,
            )
        except OpenAIClientError as exc:
            logger.error("Agent failed due to OpenAI error: %s", exc)
            return AgentResponse(
                session_id=session_id,
                answer=f"I encountered an LLM service error: {exc}",
                tool_executions=tool_executions,
                iterations=iterations,
                error=str(exc),
            )

    def clear_history(self, session_id: str = "default") -> None:
        """Clear saved conversation history for a session."""
        self.memory.clear_session(session_id)


class AgentRuntime:
    """Thread-safe synchronous facade managing an event loop, MCPManager, and MCPAgent.

    Designed for synchronous UI layers (like Streamlit) so MCP server subprocesses
    remain connected across reruns while all tool calls still route through MCP.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        auto_connect: bool = True,
    ) -> None:
        self.settings = settings or get_settings(require_llm=False, ensure_dirs=True)
        self.memory = ConversationMemory(self.settings.database_path)
        self.mcp_manager = MCPManager(build_default_server_configs(self.settings))
        self.config_error: str | None = None
        self.llm_client: OpenAIClient | None = None
        self.agent: MCPAgent | None = None

        if self.settings.is_llm_configured:
            try:
                self.llm_client = OpenAIClient(self.settings)
                self.agent = MCPAgent(
                    self.llm_client,
                    self.mcp_manager,
                    memory=self.memory,
                    max_iterations=self.settings.agent_max_iterations,
                )
            except OpenAIClientError as exc:
                self.config_error = str(exc)
        else:
            self.config_error = (
                "SARVAM_API_KEY is not set. Add it to .env to enable LLM responses."
            )

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="mcpowered-agent-loop",
            daemon=True,
        )
        self._thread.start()

        if auto_connect:
            self._submit(self.mcp_manager.connect_all())

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coro: Coroutine[Any, Any, _T], timeout: float = 120.0) -> _T:
        future: Future[_T] = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    @property
    def is_llm_ready(self) -> bool:
        """Return True when the OpenAI client and agent are configured."""
        return self.agent is not None

    def get_server_statuses(self) -> list[ServerStatus]:
        """Return current connection status for every registered MCP server."""
        return self.mcp_manager.get_server_statuses()

    def get_available_tools(self) -> list[RegisteredTool]:
        """Return all dynamically discovered MCP tools."""
        return self.mcp_manager.list_tools()

    def refresh_tools(self) -> list[RegisteredTool]:
        """Re-discover tools from all connected MCP servers."""
        return self._submit(self.mcp_manager.refresh_tools())

    def reconnect_server(self, name: str) -> ServerStatus:
        """Reconnect a registered MCP server and refresh its tools."""
        async def _reconnect() -> ServerStatus:
            await self.mcp_manager.disconnect_server(name)
            return await self.mcp_manager.connect_server(name)

        return self._submit(_reconnect())

    def get_messages(self, session_id: str, limit: int = 50) -> list[dict[str, str]]:
        """Retrieve conversation history for `session_id`."""
        return self.memory.get_recent_messages(session_id, limit=limit)

    def get_chat_history(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Retrieve conversation history including persisted MCP tool execution logs."""
        return self.memory.get_session_history(session_id, limit=limit)

    def export_session_markdown(self, session_id: str) -> str:
        """Export a conversation session as Markdown."""
        return self.memory.export_session_markdown(session_id)

    def list_sessions(self) -> list[ConversationModel]:
        """Return persisted conversation sessions."""
        return self.memory.list_sessions()

    def clear_session(self, session_id: str) -> None:
        """Clear all stored messages for `session_id`."""
        self.memory.clear_session(session_id)

    def submit_chat(
        self,
        user_message: str,
        *,
        session_id: str = "default",
        on_tool_event: ToolEventCallback | None = None,
    ) -> Future[AgentResponse]:
        """Submit a user message asynchronously and return a Future[AgentResponse]."""
        if self.agent is None:
            completed: Future[AgentResponse] = Future()
            completed.set_result(
                AgentResponse(
                    session_id=session_id,
                    answer=(
                        "SARVAM_API_KEY is missing. "
                        "Please set `SARVAM_API_KEY` in your `.env` file and restart."
                    ),
                    error=self.config_error,
                )
            )
            return completed

        return asyncio.run_coroutine_threadsafe(
            self.agent.run(
                user_message,
                session_id=session_id,
                on_tool_event=on_tool_event,
            ),
            self._loop,
        )

    def chat(
        self,
        user_message: str,
        *,
        session_id: str = "default",
        on_tool_event: ToolEventCallback | None = None,
    ) -> AgentResponse:
        """Send a user message through MCPAgent synchronously."""
        return self.submit_chat(
            user_message,
            session_id=session_id,
            on_tool_event=on_tool_event,
        ).result(timeout=120.0)

    def shutdown(self) -> None:
        """Close all MCP connections and stop the background event loop."""
        try:
            self._submit(self.mcp_manager.close_all(), timeout=15.0)
        except Exception as exc:
            logger.debug("Error during runtime shutdown: %s", exc)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5.0)
