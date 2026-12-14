"""GitHub MCP server exposing repository search and inspection tools via FastMCP."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from mcpowered_agent.integrations.github_client import GitHubClient
from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)

mcp = FastMCP(
    "github-server",
    instructions="Search and inspect public GitHub repositories via the GitHub REST API.",
)


def _get_github_client() -> GitHubClient:
    return GitHubClient()


@mcp.tool()
async def search_repositories(query: str, limit: int = 10) -> dict[str, Any]:
    """Search GitHub repositories matching a query string.

    Args:
        query: Non-empty GitHub repository search query (e.g., 'model context protocol').
        limit: Maximum number of repositories to return (1-30).
    """
    client = _get_github_client()
    repos = await client.search_repositories(query, limit=limit)
    return {
        "query": query.strip(),
        "count": len(repos),
        "repositories": repos,
    }


@mcp.tool()
async def get_repository(owner: str, repo: str) -> dict[str, Any]:
    """Retrieve metadata for a specific GitHub repository.

    Args:
        owner: GitHub username or organization name.
        repo: Repository name.
    """
    client = _get_github_client()
    return await client.get_repository(owner, repo)


@mcp.tool()
async def get_user_repositories(username: str, limit: int = 10) -> dict[str, Any]:
    """Retrieve public repositories for a GitHub user.

    Args:
        username: GitHub account username.
        limit: Maximum number of repositories to return (1-30).
    """
    client = _get_github_client()
    repos = await client.get_user_repositories(username, limit=limit)
    return {
        "username": username.strip(),
        "count": len(repos),
        "repositories": repos,
    }


@mcp.tool()
async def get_repository_readme(owner: str, repo: str) -> dict[str, Any]:
    """Fetch and decode the README content for a GitHub repository.

    Args:
        owner: GitHub username or organization name.
        repo: Repository name.
    """
    client = _get_github_client()
    return await client.get_repository_readme(owner, repo)


@mcp.tool()
async def list_issues(
    owner: str,
    repo: str,
    state: str = "open",
    limit: int = 10,
) -> dict[str, Any]:
    """List issues for a GitHub repository.

    Args:
        owner: GitHub username or organization name.
        repo: Repository name.
        state: Filter issues by 'open', 'closed', or 'all'.
        limit: Maximum number of issues to return (1-30).
    """
    client = _get_github_client()
    issues = await client.list_issues(owner, repo, state=state, limit=limit)
    return {
        "repository": f"{owner.strip()}/{repo.strip()}",
        "state": state,
        "count": len(issues),
        "issues": issues,
    }


@mcp.tool()
async def search_code(query: str, limit: int = 10) -> dict[str, Any]:
    """Search code across GitHub repositories.

    Args:
        query: Code search query (for example, 'FastMCP repo:modelcontextprotocol/python-sdk').
        limit: Maximum number of matches to return (1-30).
    """
    client = _get_github_client()
    matches = await client.search_code(query, limit=limit)
    return {
        "query": query.strip(),
        "count": len(matches),
        "matches": matches,
    }


def main() -> None:
    """Run the GitHub MCP server over stdio transport."""
    logger.info("Starting GitHub MCP server over stdio")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

