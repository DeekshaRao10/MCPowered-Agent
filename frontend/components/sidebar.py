"""Sleek dark sidebar for session controls and live MCP server status."""

from __future__ import annotations

import html

import streamlit as st

from mcpowered_agent.agent.core import AgentRuntime


def render_sidebar(runtime: AgentRuntime) -> str:
    """Render sidebar controls and return the active `session_id`."""
    with st.sidebar:
        st.markdown('<div class="mcp-brand">MCPowered-Agent</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="mcp-model-pill">Sarvam · {html.escape(runtime.settings.sarvam_model)}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="mcp-section-label">Session</div>', unsafe_allow_html=True)
        sessions = runtime.list_sessions()
        session_ids = [s.session_id for s in sessions]
        if "default" not in session_ids:
            session_ids.insert(0, "default")

        current_session = st.session_state.get("session_id", "default")
        if current_session not in session_ids:
            session_ids.insert(0, current_session)

        if len(session_ids) > 1:
            selected_session = st.selectbox(
                "Session",
                options=session_ids,
                index=session_ids.index(current_session),
                key="session_selector",
                label_visibility="collapsed",
            )
            st.session_state["session_id"] = selected_session
        else:
            selected_session = current_session
            st.session_state["session_id"] = selected_session

        col_new, col_clear, col_export = st.columns(3)
        with col_new:
            if st.button("New", use_container_width=True, help="Start a new chat session"):
                new_id = f"chat-{len(session_ids) + 1}"
                runtime.memory.ensure_session(new_id)
                st.session_state["session_id"] = new_id
                st.rerun()

        with col_clear:
            if st.button("Clear", use_container_width=True, help="Clear current chat history"):
                runtime.clear_session(selected_session)
                st.rerun()

        with col_export:
            has_messages = bool(runtime.get_messages(selected_session, limit=1))
            markdown_export = (
                runtime.export_session_markdown(selected_session) if has_messages else ""
            )
            st.download_button(
                "Export",
                data=markdown_export,
                file_name=f"mcpowered-agent-{selected_session}.md",
                mime="text/markdown",
                disabled=not has_messages,
                use_container_width=True,
                help="Download conversation as Markdown",
            )

        statuses = runtime.get_server_statuses()
        tools = runtime.get_available_tools()

        hdr_col, btn_col = st.columns([0.65, 0.35])
        with hdr_col:
            st.markdown(
                f'<div class="mcp-section-label">Servers ({len(tools)} tools)</div>',
                unsafe_allow_html=True,
            )
        with btn_col:
            if st.button("Refresh", use_container_width=True, key="refresh_mcp"):
                runtime.refresh_tools()
                st.rerun()

        for status in statuses:
            dot_class = "mcp-dot-ok" if status.connected else "mcp-dot-err"
            state_text = f"{status.tool_count} tools" if status.connected else "offline"
            safe_name = html.escape(status.name.capitalize())
            st.markdown(
                f'<div class="mcp-server-row">'
                f'<span><span class="{dot_class}">●</span><strong>{safe_name}</strong></span>'
                f'<span class="mcp-tool-count">{state_text}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

            if status.error:
                st.error(status.error)
                if st.button(f"Reconnect {status.name}", key=f"reconnect_{status.name}"):
                    runtime.reconnect_server(status.name)
                    st.rerun()

    return selected_session
