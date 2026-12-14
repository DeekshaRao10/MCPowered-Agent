"""UI helpers for rendering MCP tool execution status and details."""

from __future__ import annotations

import html
import json
from typing import Any

import streamlit as st

from mcpowered_agent.agent.executor import ToolExecutionRecord


def format_tool_event(event_type: str, payload: dict[str, Any]) -> str | None:
    """Format an agent tool lifecycle event into a concise status message."""
    if event_type == "tool_start":
        tool_name = payload.get("tool_name", "tool")
        server_name = payload.get("server_name", "mcp")
        return f"Running `{tool_name}` on `{server_name}` server..."
    if event_type == "tool_complete":
        record: ToolExecutionRecord = payload["record"]
        return f"Completed `{record.tool_name}` ({record.duration_ms:.0f} ms)"
    if event_type == "tool_error":
        record = payload["record"]
        return f"Tool `{record.tool_name}` returned an error ({record.duration_ms:.0f} ms)"
    return None


def render_tool_executions(executions: list[ToolExecutionRecord]) -> None:
    """Render an expandable summary of MCP tool executions for an assistant turn."""
    if not executions:
        return

    with st.expander(f"MCP Tool Activity ({len(executions)} call(s))", expanded=False):
        for idx, record in enumerate(executions, start=1):
            badge_class = "mcp-badge-err" if record.is_error else "mcp-badge-ok"
            badge_text = "ERROR" if record.is_error else "OK"
            st.markdown(
                f"**{idx}.** <span class='mcp-tool-pill'>{html.escape(record.tool_name)}</span> "
                f"<span class='{badge_class}'>{badge_text}</span> "
                f"<span class='mcp-tool-count'>server: {html.escape(record.server_name)} · {record.duration_ms:.0f} ms</span>",
                unsafe_allow_html=True,
            )
            col_args, col_out = st.columns(2)
            with col_args:
                st.caption("Arguments")
                st.code(json.dumps(record.arguments, indent=2, default=str), language="json")
            with col_out:
                st.caption("Output")
                try:
                    parsed = json.loads(record.output)
                    st.code(json.dumps(parsed, indent=2, default=str), language="json")
                except (ValueError, TypeError):
                    st.code(record.output, language="text")
