"""MCP client wrapper built on the official MCP Python SDK (stdio transport)."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult

from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)


class MCPClientError(RuntimeError):
    """Base exception for MCP client errors."""


class MCPConnectionError(MCPClientError):
    """Raised when connecting to or communicating with an MCP server fails."""


class MCPToolExecutionError(MCPClientError):
    """Raised when an MCP tool call fails at the protocol or transport level."""


@dataclass(slots=True)
class MCPServerConfig:
    """Connection configuration for an external MCP server process."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    timeout_seconds: float = 30.0


@dataclass(slots=True)
class MCPToolDefinition:
    """Normalized metadata for a tool discovered from an MCP server."""

    server_name: str
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(slots=True)
class MCPToolResult:
    """Normalized result returned from executing an MCP tool."""

    server_name: str
    tool_name: str
    content: str
    structured_content: Any | None = None
    is_error: bool = False


class MCPClient:
    """Asynchronous MCP client managing a single server connection over stdio.

    The underlying `stdio_client` and `ClientSession` context managers run in a
    dedicated background task so AnyIO cancel scopes remain isolated to one task
    regardless of connect/disconnect ordering across multiple servers.
    """

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._session: ClientSession | None = None
        self._connected = False
        self._stop_event: asyncio.Event | None = None
        self._runner_task: asyncio.Task[None] | None = None

    @property
    def is_connected(self) -> bool:
        """Return True when the client holds an initialized MCP session."""
        return self._connected and self._session is not None

    async def __aenter__(self) -> MCPClient:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def connect(self) -> None:
        """Start the MCP server subprocess and initialize the MCP session."""
        if self.is_connected:
            return

        merged_env = os.environ.copy()
        if self.config.env:
            merged_env.update(self.config.env)

        server_params = StdioServerParameters(
            command=self.config.command,
            args=self.config.args,
            env=merged_env,
            cwd=self.config.cwd,
        )

        loop = asyncio.get_running_loop()
        ready_future: asyncio.Future[None] = loop.create_future()
        self._stop_event = asyncio.Event()
        self._runner_task = asyncio.create_task(
            self._run_connection(server_params, ready_future),
            name=f"mcp-client-{self.config.name}",
        )

        try:
            await asyncio.wait_for(ready_future, timeout=self.config.timeout_seconds)
        except Exception as exc:
            await self.close()
            logger.error("Failed to connect to MCP server %s: %s", self.config.name, exc)
            raise MCPConnectionError(
                f"Failed to connect to MCP server '{self.config.name}': {exc}"
            ) from exc

        logger.info("Connected to MCP server '%s'", self.config.name)

    async def _run_connection(
        self,
        server_params: StdioServerParameters,
        ready_future: asyncio.Future[None],
    ) -> None:
        """Own the stdio transport and session lifecycle inside a single task."""
        assert self._stop_event is not None
        try:
            async with AsyncExitStack() as exit_stack:
                read_stream, write_stream = await exit_stack.enter_async_context(
                    stdio_client(server_params)
                )
                session = await exit_stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await session.initialize()
                self._session = session
                self._connected = True
                if not ready_future.done():
                    ready_future.set_result(None)
                await self._stop_event.wait()
        except asyncio.CancelledError:
            if not ready_future.done():
                ready_future.set_exception(
                    MCPConnectionError(f"Connection to '{self.config.name}' was cancelled.")
                )
        except Exception as exc:
            if not ready_future.done():
                ready_future.set_exception(exc)
            else:
                logger.debug("MCP client '%s' loop ended with error: %s", self.config.name, exc)
        finally:
            self._session = None
            self._connected = False

    async def close(self) -> None:
        """Safely close the MCP session and underlying transport."""
        runner = self._runner_task
        stop_event = self._stop_event
        self._runner_task = None
        self._stop_event = None
        self._session = None
        self._connected = False

        if stop_event is not None:
            stop_event.set()

        if runner is not None and not runner.done():
            try:
                await asyncio.wait_for(runner, timeout=5.0)
            except asyncio.TimeoutError:
                runner.cancel()
                try:
                    await runner
                except BaseException:
                    pass
            except BaseException as exc:
                logger.debug(
                    "Suppressed teardown exception for server '%s': %s",
                    self.config.name,
                    exc,
                )

        logger.info("Disconnected from MCP server '%s'", self.config.name)

    def _require_session(self) -> ClientSession:
        if not self.is_connected or self._session is None:
            raise MCPConnectionError(
                f"MCP client for '{self.config.name}' is not connected."
            )
        return self._session

    async def list_tools(self) -> list[MCPToolDefinition]:
        """Discover all tools exposed by the connected MCP server."""
        session = self._require_session()
        try:
            response = await asyncio.wait_for(
                session.list_tools(),
                timeout=self.config.timeout_seconds,
            )
        except Exception as exc:
            raise MCPConnectionError(
                f"Failed to list tools from MCP server '{self.config.name}': {exc}"
            ) from exc

        tools: list[MCPToolDefinition] = []
        for tool in response.tools:
            schema = tool.inputSchema if isinstance(tool.inputSchema, dict) else {"type": "object"}
            tools.append(
                MCPToolDefinition(
                    server_name=self.config.name,
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=schema,
                )
            )
        logger.info(
            "Discovered %d tool(s) from MCP server '%s': %s",
            len(tools),
            self.config.name,
            [t.name for t in tools],
        )
        return tools

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPToolResult:
        """Invoke a tool dynamically by name with JSON arguments."""
        session = self._require_session()
        payload = arguments if arguments is not None else {}

        try:
            result: CallToolResult = await asyncio.wait_for(
                session.call_tool(tool_name, arguments=payload),
                timeout=self.config.timeout_seconds,
            )
        except Exception as exc:
            logger.error(
                "MCP call_tool failed on server '%s' tool '%s': %s",
                self.config.name,
                tool_name,
                exc,
            )
            raise MCPToolExecutionError(
                f"Tool '{tool_name}' on server '{self.config.name}' failed: {exc}"
            ) from exc

        text_parts: list[str] = []
        for block in result.content:
            text_value = getattr(block, "text", None)
            if isinstance(text_value, str):
                text_parts.append(text_value)
            elif hasattr(block, "model_dump"):
                text_parts.append(json.dumps(block.model_dump(), default=str))
            else:
                text_parts.append(str(block))

        structured = getattr(result, "structuredContent", None)
        combined_text = "\n".join(part for part in text_parts if part)
        if not combined_text and structured is not None:
            combined_text = json.dumps(structured, default=str)

        is_error = bool(getattr(result, "isError", False))
        return MCPToolResult(
            server_name=self.config.name,
            tool_name=tool_name,
            content=combined_text,
            structured_content=structured,
            is_error=is_error,
        )
