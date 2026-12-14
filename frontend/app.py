"""Streamlit entrypoint for MCPowered-Agent."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from frontend.components.chat_interface import render_chat_interface
from frontend.components.sidebar import render_sidebar
from mcpowered_agent.agent.core import AgentRuntime
from mcpowered_agent.config.settings import get_settings


def _load_css() -> None:
    css_path = PROJECT_ROOT / "frontend" / "styles" / "style.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


@st.cache_resource
def get_agent_runtime() -> AgentRuntime:
    """Initialize and cache the shared AgentRuntime across Streamlit reruns."""
    settings = get_settings(require_llm=False, ensure_dirs=True)
    return AgentRuntime(settings=settings, auto_connect=True)


def main() -> None:
    st.set_page_config(
        page_title="MCPowered-Agent",
        page_icon="🔌",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _load_css()

    runtime = get_agent_runtime()
    active_session = render_sidebar(runtime)
    render_chat_interface(runtime, active_session)


if __name__ == "__main__":
    main()

