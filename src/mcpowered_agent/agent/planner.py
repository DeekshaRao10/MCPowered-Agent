"""Agent request planner guiding dynamic tool selection and multi-step execution."""

from __future__ import annotations

from dataclasses import dataclass

from mcpowered_agent.mcp.tool_registry import RegisteredTool


@dataclass(slots=True)
class AgentPlan:
    """Planning output passed to the LLM for the current reasoning iteration."""

    tools_available: bool
    available_tool_count: int
    instructions: str
    tool_choice: str


_BASE_SYSTEM_INSTRUCTIONS = """\
You are MCPowered-Agent, an intelligent AI assistant connected to external tools via the Model Context Protocol (MCP).

Core operating rules:
1. Decide dynamically whether to answer directly or invoke one or more discovered MCP tools based solely on the user's request and the tool descriptions/schemas provided to you.
2. Never fabricate tool outputs, file contents, repository data, or database records. If you need information from an external source, call the appropriate discovered tool.
3. For multi-step requests, chain tool calls logically across turns (for example, searching first to discover identifiers, then reading details or writing results).
4. Validate your arguments carefully against each tool's JSON schema before calling it.
5. If a tool returns an error, inspect the error message: either retry with corrected arguments or clearly explain the limitation/failure to the user.
6. Synthesize tool outputs into a concise, accurate, helpful final answer.
"""


class AgentPlanner:
    """Prepares dynamic instructions and tool-calling policy for each agent step."""

    def build_plan(
        self,
        user_message: str,
        available_tools: list[RegisteredTool],
        *,
        iteration: int = 0,
        max_iterations: int = 8,
    ) -> AgentPlan:
        """Analyze request context and discovered MCP tools to produce an execution plan."""
        if not user_message or not user_message.strip():
            raise ValueError("User message must not be empty.")

        tools_available = len(available_tools) > 0
        if tools_available:
            servers = sorted({tool.server_name for tool in available_tools})
            server_summary = ", ".join(servers)
            tool_lines = "\n".join(
                f"- {tool.qualified_name} (server: {tool.server_name}): {tool.description}"
                for tool in available_tools
            )
            iteration_note = ""
            if iteration >= max_iterations - 1:
                iteration_note = (
                    "\nNote: You are on the final tool-calling iteration. "
                    "Synthesize the best possible final answer from the information gathered so far."
                )
            instructions = (
                f"{_BASE_SYSTEM_INSTRUCTIONS}\n"
                f"Connected MCP servers: {server_summary}\n"
                f"Currently discovered tools ({len(available_tools)}):\n"
                f"{tool_lines}"
                f"{iteration_note}"
            )
            tool_choice = "auto"
        else:
            instructions = (
                f"{_BASE_SYSTEM_INSTRUCTIONS}\n"
                "No external MCP tools are currently connected. Answer directly using your knowledge "
                "and inform the user if external tool access is required."
            )
            tool_choice = "none"

        return AgentPlan(
            tools_available=tools_available,
            available_tool_count=len(available_tools),
            instructions=instructions,
            tool_choice=tool_choice,
        )

