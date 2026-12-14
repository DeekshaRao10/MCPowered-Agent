"""MCP server lifecycle manager coordinating multiple MCP clients and a shared tool registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mcpowered_agent.mcp.client import (
    MCPClient,
    MCPConnectionError,
    MCPServerConfig,
    MCPToolResult,
)
from mcpowered_agent.mcp.tool_registry import RegisteredTool, ToolRegistry
from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class ServerStatus:
    """Connection and discovery status for a registered MCP server."""

    name: str
    connected: bool
    tool_count: int = 0
    error: str | None = None


class MCPManager:
    """Manages multiple MCP server connections and provides a unified tool interface."""

    def __init__(
        self,
        server_configs: list[MCPServerConfig] | None = None,
        registry: ToolRegistry | None = None,
    ) -> None:
        self._configs: dict[str, MCPServerConfig] = {}
        self._clients: dict[str, MCPClient] = {}
        self._statuses: dict[str, ServerStatus] = {}
        self.registry = registry or ToolRegistry()

        if server_configs:
            for config in server_configs:
                self.register_server(config)

    async def __aenter__(self) -> MCPManager:
        await self.connect_all()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close_all()

    def register_server(self, config: MCPServerConfig) -> None:
        """Register an MCP server configuration without immediately connecting."""
        self._configs[config.name] = config
        if config.name not in self._statuses:
            self._statuses[config.name] = ServerStatus(name=config.name, connected=False)
        logger.info("Registered MCP server configuration '%s'", config.name)

    async def connect_server(self, name: str) -> ServerStatus:
        """Connect to a single registered MCP server and discover its tools."""
        config = self._configs.get(name)
        if config is None:
            raise MCPConnectionError(f"MCP server '{name}' is not registered.")

        existing = self._clients.get(name)
        if existing is not None and existing.is_connected:
            tools = await existing.list_tools()
            registered = self.registry.register_tools(name, tools)
            status = ServerStatus(name=name, connected=True, tool_count=len(registered))
            self._statuses[name] = status
            return status

        client = MCPClient(config)
        try:
            await client.connect()
            tools = await client.list_tools()
            registered = self.registry.register_tools(name, tools)
        except Exception as exc:
            await client.close()
            self.registry.unregister_server(name)
            self._clients.pop(name, None)
            status = ServerStatus(name=name, connected=False, tool_count=0, error=str(exc))
            self._statuses[name] = status
            logger.error("Could not initialize MCP server '%s': %s", name, exc)
            return status

        self._clients[name] = client
        status = ServerStatus(name=name, connected=True, tool_count=len(registered))
        self._statuses[name] = status
        return status

    async def connect_all(self) -> dict[str, ServerStatus]:
        """Connect to all registered servers and discover tools from each."""
        results: dict[str, ServerStatus] = {}
        for name in list(self._configs):
            results[name] = await self.connect_server(name)
        return results

    async def disconnect_server(self, name: str) -> None:
        """Disconnect a single server and remove its tools from the registry."""
        client = self._clients.pop(name, None)
        if client is not None:
            await client.close()
        self.registry.unregister_server(name)
        if name in self._configs:
            self._statuses[name] = ServerStatus(name=name, connected=False, tool_count=0)

    async def close_all(self) -> None:
        """Safely disconnect all active MCP servers and clear registered tools."""
        for name in reversed(list(self._clients)):
            await self.disconnect_server(name)
        self.registry.clear()

    async def refresh_tools(self) -> list[RegisteredTool]:
        """Re-discover tools from all currently connected MCP servers."""
        for name, client in list(self._clients.items()):
            if client.is_connected:
                try:
                    tools = await client.list_tools()
                    registered = self.registry.register_tools(name, tools)
                    self._statuses[name] = ServerStatus(
                        name=name, connected=True, tool_count=len(registered)
                    )
                except Exception as exc:
                    logger.error("Failed refreshing tools from '%s': %s", name, exc)
                    self._statuses[name] = ServerStatus(
                        name=name, connected=False, tool_count=0, error=str(exc)
                    )
                    self.registry.unregister_server(name)
        return self.registry.list_tools()

    def list_tools(self, server_name: str | None = None) -> list[RegisteredTool]:
        """Return all discovered tools across connected servers."""
        return self.registry.list_tools(server_name=server_name)

    def get_openai_tools(self) -> list[dict[str, Any]]:
        """Return discovered tools formatted for Chat Completions function calling."""
        return self.registry.to_openai_tools()

    def get_server_statuses(self) -> list[ServerStatus]:
        """Return status objects for all registered MCP servers."""
        return [self._statuses[name] for name in sorted(self._statuses)]

    async def call_tool(
        self,
        qualified_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPToolResult:
        """Validate arguments and execute a tool on its owning MCP server."""
        validated_args = self.registry.validate_arguments(qualified_name, arguments)
        server_name, actual_tool_name = self.registry.resolve_tool(qualified_name)

        client = self._clients.get(server_name)
        if client is None or not client.is_connected:
            raise MCPConnectionError(
                f"Server '{server_name}' for tool '{qualified_name}' is not connected."
            )

        logger.info(
            "Routing tool '%s' -> server='%s' tool='%s'",
            qualified_name,
            server_name,
            actual_tool_name,
        )
        return await client.call_tool(actual_tool_name, validated_args)
