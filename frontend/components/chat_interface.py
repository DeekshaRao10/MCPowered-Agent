"""Main Streamlit workspace featuring Agent Chat and live MCP Inspector tabs."""

from __future__ import annotations

import html
import json
import queue
import time
from collections import defaultdict
from typing import Any

import streamlit as st

from frontend.components.tool_status import format_tool_event, render_tool_executions
from mcpowered_agent.agent.core import AgentRuntime

_STARTER_PROMPTS = [
    ("Notes", "List all my notes and summarize sample_notes.txt"),
    ("GitHub", "Search GitHub for model context protocol"),
    ("Database", "Show all records in the database"),
]


def _drain_events(
    event_queue: queue.Queue[tuple[str, dict[str, Any]]],
    status_box: Any,
) -> None:
    while True:
        try:
            event_type, payload = event_queue.get_nowait()
        except queue.Empty:
            break
        message = format_tool_event(event_type, payload)
        if message:
            status_box.write(message)


def _render_hero_header(runtime: AgentRuntime, message_count: int) -> None:
    statuses = runtime.get_server_statuses()
    connected_count = sum(1 for s in statuses if s.connected)
    tool_count = len(runtime.get_available_tools())
    model_name = html.escape(runtime.settings.sarvam_model)

    st.markdown(
        f'<div class="mcp-hero">'
        f"<div>"
        f'<div class="mcp-hero-title">MCPowered-Agent</div>'
        f'<div class="mcp-hero-sub">Build Once, Connect Any Tool · Sarvam AI + Model Context Protocol</div>'
        f"</div>"
        f'<div class="mcp-stat-group">'
        f'<div class="mcp-stat-chip">Model <strong>{model_name}</strong></div>'
        f'<div class="mcp-stat-chip">Servers <strong>{connected_count}/{len(statuses)}</strong></div>'
        f'<div class="mcp-stat-chip">Tools <strong>{tool_count}</strong></div>'
        f'<div class="mcp-stat-chip">Messages <strong>{message_count}</strong></div>'
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_mcp_inspector(runtime: AgentRuntime) -> None:
    statuses = runtime.get_server_statuses()
    tools = runtime.get_available_tools()
    tools_by_server = defaultdict(list)
    for tool in tools:
        tools_by_server[tool.server_name].append(tool)

    cols = st.columns(max(1, len(statuses)))
    for col, status in zip(cols, statuses):
        with col:
            dot_class = "mcp-dot-ok" if status.connected else "mcp-dot-err"
            state_label = "Connected" if status.connected else "Offline"
            st.markdown(
                f'<div class="mcp-inspector-card">'
                f'<div><span class="{dot_class}">●</span><strong>{html.escape(status.name.capitalize())} Server</strong></div>'
                f'<div class="mcp-tool-count" style="margin-top:0.2rem;">{state_label} · {status.tool_count} discovered tools</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    for server_name in sorted(tools_by_server):
        st.markdown(f"#### {server_name.capitalize()} Tools")
        for tool in tools_by_server[server_name]:
            with st.expander(f"{tool.qualified_name} — {tool.description.splitlines()[0]}", expanded=False):
                st.caption("Description")
                st.write(tool.description)
                st.caption("JSON Input Schema")
                st.code(json.dumps(tool.input_schema, indent=2), language="json")


def render_chat_interface(runtime: AgentRuntime, session_id: str) -> None:
    """Render the command-center header, Chat tab, and MCP Inspector tab."""
    history = runtime.get_chat_history(session_id, limit=100)
    _render_hero_header(runtime, len(history))

    if not runtime.is_llm_ready and runtime.config_error:
        st.warning(runtime.config_error)

    chat_tab, inspector_tab = st.tabs(["Agent Chat", "MCP Inspector"])

    with inspector_tab:
        _render_mcp_inspector(runtime)

    with chat_tab:
        selected_starter: str | None = None
        if not history:
            st.markdown('<div class="mcp-empty-title">Quick Launch</div>', unsafe_allow_html=True)
            cols = st.columns(len(_STARTER_PROMPTS))
            for idx, (col, (domain, sample)) in enumerate(zip(cols, _STARTER_PROMPTS)):
                with col:
                    if st.button(f"{domain}: {sample}", key=f"starter_{idx}", use_container_width=True):
                        selected_starter = sample

        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("tool_executions"):
                    render_tool_executions(msg["tool_executions"])

        typed_prompt = st.chat_input("Ask across Notes, GitHub, or Database...")
        prompt = typed_prompt or selected_starter
        if not prompt:
            return

        with st.chat_message("user"):
            st.markdown(prompt)

        event_queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()

        with st.chat_message("assistant"):
            with st.status("Thinking and selecting MCP tools...", expanded=True) as status_box:
                future = runtime.submit_chat(
                    prompt,
                    session_id=session_id,
                    on_tool_event=lambda evt, data: event_queue.put((evt, data)),
                )
                while not future.done():
                    _drain_events(event_queue, status_box)
                    time.sleep(0.05)
                _drain_events(event_queue, status_box)
                response = future.result(timeout=120.0)

                if response.error:
                    status_box.update(label="Completed with error", state="error", expanded=False)
                elif response.tool_executions:
                    status_box.update(
                        label=f"Completed using {len(response.tool_executions)} MCP tool call(s)",
                        state="complete",
                        expanded=False,
                    )
                else:
                    status_box.update(label="Answered directly", state="complete", expanded=False)

            if response.error:
                st.error(response.answer)
            else:
                st.markdown(response.answer)

            if response.tool_executions:
                render_tool_executions(response.tool_executions)

        if selected_starter:
            st.rerun()
