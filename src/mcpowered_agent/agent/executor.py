"""Tool execution layer routing LLM tool requests through the MCP manager."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from mcpowered_agent.integrations.openai_client import LLMToolCall
from mcpowered_agent.mcp.client import MCPClientError
from mcpowered_agent.mcp.manager import MCPManager
from mcpowered_agent.mcp.tool_registry import ToolValidationError
from mcpowered_agent.utils.helpers import safe_json_dumps
from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class ToolExecutionRecord:
    """Structured record of a single MCP tool execution."""

    call_id: str
    tool_name: str
    server_name: str
    arguments: dict[str, Any]
    output: str
    is_error: bool
    duration_ms: float


ToolEventCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]


async def _emit_event(
    callback: ToolEventCallback | None,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    if callback is None:
        return
    maybe_awaitable = callback(event_type, payload)
    if maybe_awaitable is not None:
        await maybe_awaitable


class AgentExecutor:
    """Executes tool calls via MCPManager with argument validation and error handling."""

    def __init__(self, mcp_manager: MCPManager) -> None:
        self.mcp_manager = mcp_manager

    async def execute(
        self,
        tool_call: LLMToolCall,
        on_tool_event: ToolEventCallback | None = None,
    ) -> ToolExecutionRecord:
        """Validate and execute one LLM tool call through MCP."""
        start = time.perf_counter()
        server_name = "unknown"

        try:
            registered = self.mcp_manager.registry.get_tool(tool_call.name)
            server_name = registered.server_name
        except ToolValidationError:
            pass

        await _emit_event(
            on_tool_event,
            "tool_start",
            {
                "call_id": tool_call.call_id,
                "tool_name": tool_call.name,
                "server_name": server_name,
                "arguments": tool_call.arguments,
            },
        )

        if tool_call.parse_error:
            duration_ms = (time.perf_counter() - start) * 1000.0
            record = ToolExecutionRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.name,
                server_name=server_name,
                arguments={},
                output=safe_json_dumps({"error": tool_call.parse_error}),
                is_error=True,
                duration_ms=duration_ms,
            )
            await _emit_event(
                on_tool_event,
                "tool_error",
                {"record": record},
            )
            return record

        try:
            result = await self.mcp_manager.call_tool(
                tool_call.name,
                tool_call.arguments,
            )
            duration_ms = (time.perf_counter() - start) * 1000.0
            record = ToolExecutionRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.name,
                server_name=result.server_name,
                arguments=tool_call.arguments,
                output=result.content or safe_json_dumps({"status": "ok"}),
                is_error=result.is_error,
                duration_ms=duration_ms,
            )
        except (ToolValidationError, MCPClientError) as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            logger.warning("Tool execution error for '%s': %s", tool_call.name, exc)
            record = ToolExecutionRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.name,
                server_name=server_name,
                arguments=tool_call.arguments,
                output=safe_json_dumps({"error": str(exc)}),
                is_error=True,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            logger.exception("Unexpected error executing tool '%s'", tool_call.name)
            record = ToolExecutionRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.name,
                server_name=server_name,
                arguments=tool_call.arguments,
                output=safe_json_dumps({"error": f"Unexpected tool failure: {exc}"}),
                is_error=True,
                duration_ms=duration_ms,
            )

        event_name = "tool_error" if record.is_error else "tool_complete"
        await _emit_event(on_tool_event, event_name, {"record": record})
        return record

