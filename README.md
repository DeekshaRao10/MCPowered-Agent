# MCPowered-Agent

**Build Once, Connect Any Tool.**

A modular AI agent powered by **Sarvam AI** and the **Model Context Protocol (MCP)**. Instead of hardcoding tool logic inside the agent, `MCPowered-Agent` connects to independent MCP servers over `stdio`, discovers tools and JSON schemas dynamically at runtime, validates arguments, executes multi-step tool calls through MCP, and persists conversations and tool logs in SQLite.

---

## Architecture

```text
User
  │
  ▼
Streamlit Command Center (frontend/app.py)
  │  ├── Agent Chat + Live Tool Activity
  │  └── MCP Inspector (Servers & JSON Schemas)
  ▼
Agent Runtime & Core (src/mcpowered_agent/agent/)
  │
  ├──────────────────────────┐
  ▼                          ▼
Sarvam AI API          SQLite Memory
(sarvam-105b)          (conversations, messages, tool logs)
  │
  ▼
MCP Client ─► MCP Manager ─► Dynamic Tool Registry
  │
  ├─────────────────┬─────────────────┐
  ▼                 ▼                 ▼
Notes Server    GitHub Server   Database Server
(data/notes/)   (GitHub REST)   (SQLite records)
```

All tool execution flows strictly through MCP—the agent never imports or calls server implementations directly.

---

## Built-in MCP Servers (17 Tools)

| Server | Tools | Capabilities |
|---|---|---|
| **Notes** (`notes_server.py`) | `search_notes`, `read_note`, `create_note`, `list_notes`, `update_note`, `delete_note` | Case-insensitive search, safe read/write/append/delete with path-traversal protection |
| **GitHub** (`github_server.py`) | `search_repositories`, `get_repository`, `get_user_repositories`, `get_repository_readme`, `list_issues`, `search_code` | Public repo discovery, README decoding, issues, code search via HTTPX |
| **Database** (`database_server.py`) | `search_records`, `get_all_records`, `add_record`, `update_record`, `delete_record` | Parameterized SQLite CRUD (no arbitrary SQL exposed to the LLM) |

---

## Tech Stack

- **Python 3.11+** · **MCP Python SDK (`FastMCP`, `ClientSession`)**
- **Sarvam AI** (`sarvam-105b` via Chat Completions API)
- **SQLite** (conversation memory, tool logs, structured records)
- **HTTPX** (async GitHub REST integration)
- **JSON Schema** (runtime tool argument validation)
- **Streamlit** (dark command-center UI with live tool status & Markdown export)
- **Pytest** (`pytest`, `pytest-asyncio`)

---

## How to Run

### 1. One-Time Setup

```powershell
# Create virtual environment (Python 3.11+)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### 2. Configure `.env`

Edit `.env` in the project root and add your Sarvam API key:

```env
SARVAM_API_KEY=your_sarvam_api_key_here
SARVAM_MODEL=sarvam-105b
SARVAM_BASE_URL=https://api.sarvam.ai/v1
GITHUB_TOKEN=
DATABASE_PATH=data/agent.db
NOTES_DIRECTORY=data/notes/
LOG_LEVEL=INFO
AGENT_MAX_ITERATIONS=8
```

- `SARVAM_API_KEY`: Required for LLM responses.
- `GITHUB_TOKEN`: Optional (leave blank for public repos; add a PAT to avoid rate limits).

### 3. Initialize the Database

```powershell
.venv\Scripts\python.exe scripts/setup_db.py --seed
```

### 4. Launch the Web App (Streamlit UI)

Run directly using the virtual environment (works even without activating `.venv`):

```powershell
.venv\Scripts\streamlit.exe run frontend/app.py
```

Or, if `.venv` is already activated:

```powershell
streamlit run frontend/app.py
```

Then open the local URL printed in the terminal (usually `http://localhost:8501`).

### 5. Run Standalone MCP Servers (Optional)

The UI starts all three MCP servers automatically, or you can run any server individually over `stdio`:

```powershell
.venv\Scripts\python.exe scripts/run_server.py notes
.venv\Scripts\python.exe scripts/run_server.py github
.venv\Scripts\python.exe scripts/run_server.py database
```

### 6. Run from Python (Optional)

```python
from mcpowered_agent.agent.core import AgentRuntime
from mcpowered_agent.config.settings import get_settings

runtime = AgentRuntime(get_settings(require_llm=True))
try:
    response = runtime.chat("List all my notes and show all database records.")
    print(response.answer)
finally:
    runtime.shutdown()
```

---

## Example Prompts

- *"List all my notes and summarize `sample_notes.txt`."*
- *"Create a note named `ideas.txt` with 3 MCP project ideas, then append a 4th."*
- *"Search GitHub for `model context protocol` and save the top repository in the database."*
- *"Fetch the README and open issues for `modelcontextprotocol/python-sdk`."*
- *"Show all records in the database and update record 1."*

---

## Extending MCPowered-Agent

### Add a Tool to an Existing Server

Add an `@mcp.tool()` function in `src/mcpowered_agent/servers/notes_server.py` (or `github_server.py` / `database_server.py`) and click **Refresh** in the sidebar. `ToolRegistry` discovers and registers it automatically.

### Connect a New MCP Server

1. Create a FastMCP server in `src/mcpowered_agent/servers/my_server.py`.
2. Add an `MCPServerConfig` entry to `build_default_server_configs()` in `src/mcpowered_agent/servers/__init__.py`.
3. Restart the app—all tools from the new server become available immediately without editing `agent/core.py`.

---

## Project Structure

```text
MCPowered-Agent/
├── .streamlit/config.toml        # Dark theme configuration
├── frontend/
│   ├── app.py                    # Streamlit entrypoint
│   ├── components/
│   │   ├── chat_interface.py     # Hero bar, Agent Chat & MCP Inspector tabs
│   │   ├── sidebar.py            # Sessions, export & server status
│   │   └── tool_status.py        # Live & persisted tool call cards
│   └── styles/style.css
├── src/mcpowered_agent/
│   ├── agent/                    # core.py, planner.py, executor.py, memory.py
│   ├── mcp/                      # client.py, manager.py, tool_registry.py
│   ├── servers/                  # notes_server.py, github_server.py, database_server.py
│   ├── integrations/             # openai_client.py (Sarvam), github_client.py
│   ├── database/                 # connection.py, models.py, schema.sql
│   ├── config/settings.py
│   └── utils/                    # helpers.py, logger.py
├── scripts/                      # setup_db.py, run_server.py
├── data/notes/sample_notes.txt
└── tests/                        # test_agent.py, test_database.py, test_mcp_client.py, test_notes_server.py
```

---

## Testing

All tests mock external Sarvam and GitHub network calls—no real API keys are required:

```powershell
pytest -v
```
