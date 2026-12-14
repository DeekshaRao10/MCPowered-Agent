"""Dynamic MCP tool registry with JSON Schema validation and OpenAI schema conversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jsonschema

from mcpowered_agent.mcp.client import MCPToolDefinition
from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)


class ToolValidationError(ValueError):
    """Raised when a requested tool is unknown or its arguments fail schema validation."""


@dataclass(slots=True)
class RegisteredTool:
    """A discovered MCP tool mapped to its origin server and LLM-facing name."""

    qualified_name: str
    server_name: str
    tool_name: str
    description: str
    input_schema: dict[str, Any]


def _normalize_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Ensure an MCP input schema is a valid JSON Schema object definition."""
    if not isinstance(schema, dict) or not schema:
        return {"type": "object", "properties": {}, "additionalProperties": True}

    normalized = dict(schema)
    normalized.setdefault("type", "object")
    if normalized.get("type") == "object" and "properties" not in normalized:
        normalized["properties"] = {}
    return normalized


class ToolRegistry:
    """Stores dynamically discovered MCP tools and routes calls back to servers."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register_tools(
        self,
        server_name: str,
        tools: list[MCPToolDefinition],
    ) -> list[RegisteredTool]:
        """Register all tools discovered from a server, disambiguating name collisions."""
        self.unregister_server(server_name)
        registered: list[RegisteredTool] = []

        for tool in tools:
            exposed_name = tool.name
            existing = self._tools.get(exposed_name)
            if existing is not None and existing.server_name != server_name:
                exposed_name = f"{server_name}__{tool.name}"

            entry = RegisteredTool(
                qualified_name=exposed_name,
                server_name=server_name,
                tool_name=tool.name,
                description=tool.description or f"MCP tool '{tool.name}' from '{server_name}'.",
                input_schema=_normalize_schema(tool.input_schema),
            )
            self._tools[exposed_name] = entry
            registered.append(entry)

        logger.info("Registered %d tool(s) for server '%s'", len(registered), server_name)
        return registered

    def unregister_server(self, server_name: str) -> None:
        """Remove all tools belonging to `server_name`."""
        to_remove = [
            name for name, entry in self._tools.items() if entry.server_name == server_name
        ]
        for name in to_remove:
            del self._tools[name]

    def clear(self) -> None:
        """Remove all registered tools."""
        self._tools.clear()

    def get_tool(self, qualified_name: str) -> RegisteredTool:
        """Look up a registered tool by its exposed name."""
        tool = self._tools.get(qualified_name)
        if tool is None:
            raise ToolValidationError(
                f"Unknown tool '{qualified_name}'. Available tools: {sorted(self._tools)}"
            )
        return tool

    def resolve_tool(self, qualified_name: str) -> tuple[str, str]:
        """Return `(server_name, original_tool_name)` for an exposed tool name."""
        tool = self.get_tool(qualified_name)
        return tool.server_name, tool.tool_name

    def list_tools(self, server_name: str | None = None) -> list[RegisteredTool]:
        """Return registered tools, optionally filtered by server name."""
        tools = list(self._tools.values())
        if server_name is not None:
            tools = [t for t in tools if t.server_name == server_name]
        return sorted(tools, key=lambda t: (t.server_name, t.qualified_name))

    def validate_arguments(
        self,
        qualified_name: str,
        arguments: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Validate tool arguments against the tool's discovered JSON Schema."""
        tool = self.get_tool(qualified_name)
        payload = {} if arguments is None else arguments
        if not isinstance(payload, dict):
            raise ToolValidationError(
                f"Arguments for tool '{qualified_name}' must be a JSON object."
            )

        try:
            jsonschema.validate(instance=payload, schema=tool.input_schema)
        except jsonschema.ValidationError as exc:
            raise ToolValidationError(
                f"Invalid arguments for tool '{qualified_name}': {exc.message}"
            ) from exc

        return payload

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Convert registered MCP tools into Chat Completions function tool definitions."""
        definitions: list[dict[str, Any]] = []
        for tool in self.list_tools():
            definitions.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.qualified_name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
            )
        return definitions

