"""Async GitHub REST API client powered by HTTPX."""

from __future__ import annotations

import base64
import os
import re
from typing import Any

import httpx

from mcpowered_agent.utils.logger import get_logger

logger = get_logger(__name__)

_GITHUB_API_BASE = "https://api.github.com"
_GITHUB_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class GitHubClientError(RuntimeError):
    """Base exception for GitHub REST API failures."""


class GitHubRateLimitError(GitHubClientError):
    """Raised when GitHub API rate limits are exceeded."""


class GitHubNotFoundError(GitHubClientError):
    """Raised when a GitHub user or repository is not found."""


class GitHubAuthError(GitHubClientError):
    """Raised when GitHub rejects credentials."""


def _validate_segment(value: str, field_name: str) -> str:
    cleaned = value.strip() if isinstance(value, str) else ""
    if not cleaned or not _GITHUB_SEGMENT_RE.match(cleaned) or cleaned in {".", ".."}:
        raise ValueError(f"Invalid GitHub {field_name}: {value!r}")
    return cleaned


class GitHubClient:
    """Asynchronous GitHub REST API client with optional token authentication."""

    def __init__(
        self,
        token: str | None = None,
        *,
        base_url: str = _GITHUB_API_BASE,
        timeout_seconds: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_token = token if token is not None else (os.getenv("GITHUB_TOKEN", "").strip() or None)
        self._headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "MCPowered-Agent/0.1.0",
        }
        if resolved_token:
            self._headers["Authorization"] = f"Bearer {resolved_token}"

        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            if self._external_client is not None:
                response = await self._external_client.request(
                    method,
                    url,
                    headers=self._headers,
                    params=params,
                    timeout=self.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.request(
                        method,
                        url,
                        headers=self._headers,
                        params=params,
                    )
        except httpx.TimeoutException as exc:
            raise GitHubClientError(f"GitHub API request timed out for {path}: {exc}") from exc
        except httpx.RequestError as exc:
            raise GitHubClientError(f"GitHub API network error for {path}: {exc}") from exc

        return self._handle_response(response, path)

    def _handle_response(self, response: httpx.Response, path: str) -> Any:
        status = response.status_code
        remaining = response.headers.get("x-ratelimit-remaining")
        reset_at = response.headers.get("x-ratelimit-reset")

        if status == 429 or (status == 403 and remaining == "0"):
            reset_hint = f" (reset epoch: {reset_at})" if reset_at else ""
            raise GitHubRateLimitError(
                f"GitHub API rate limit exceeded{reset_hint}. "
                "Provide GITHUB_TOKEN to increase rate limits."
            )

        if status == 401:
            raise GitHubAuthError("GitHub authentication failed. Verify GITHUB_TOKEN.")

        if status == 404:
            raise GitHubNotFoundError(f"GitHub resource not found at {path}.")

        if status >= 400:
            detail = ""
            try:
                body = response.json()
                if isinstance(body, dict):
                    detail = str(body.get("message", ""))
            except ValueError:
                detail = response.text[:200]
            raise GitHubClientError(
                f"GitHub API error {status} for {path}: {detail or 'Request failed'}"
            )

        return response.json()

    async def search_repositories(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Search public GitHub repositories matching `query`."""
        cleaned = query.strip() if isinstance(query, str) else ""
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        per_page = max(1, min(int(limit), 30))

        payload = await self._request(
            "GET",
            "/search/repositories",
            params={"q": cleaned, "per_page": per_page, "sort": "stars", "order": "desc"},
        )
        items = payload.get("items", []) if isinstance(payload, dict) else []
        return [
            {
                "name": repo.get("full_name") or repo.get("name"),
                "description": repo.get("description") or "",
                "url": repo.get("html_url") or "",
                "stars": repo.get("stargazers_count", 0),
                "language": repo.get("language"),
            }
            for repo in items
        ]

    async def get_repository(self, owner: str, repo: str) -> dict[str, Any]:
        """Retrieve detailed metadata for a GitHub repository."""
        safe_owner = _validate_segment(owner, "owner")
        safe_repo = _validate_segment(repo, "repo")
        data = await self._request("GET", f"/repos/{safe_owner}/{safe_repo}")
        return {
            "name": data.get("full_name") or f"{safe_owner}/{safe_repo}",
            "description": data.get("description") or "",
            "url": data.get("html_url") or "",
            "stars": data.get("stargazers_count", 0),
            "forks": data.get("forks_count", 0),
            "open_issues": data.get("open_issues_count", 0),
            "language": data.get("language"),
            "default_branch": data.get("default_branch"),
            "updated_at": data.get("updated_at"),
        }

    async def get_user_repositories(self, username: str, limit: int = 10) -> list[dict[str, Any]]:
        """Retrieve public repositories owned by a GitHub user."""
        safe_user = _validate_segment(username, "username")
        per_page = max(1, min(int(limit), 30))
        items = await self._request(
            "GET",
            f"/users/{safe_user}/repos",
            params={"type": "owner", "sort": "updated", "per_page": per_page},
        )
        if not isinstance(items, list):
            return []
        return [
            {
                "name": repo.get("full_name") or repo.get("name"),
                "description": repo.get("description") or "",
                "url": repo.get("html_url") or "",
                "stars": repo.get("stargazers_count", 0),
                "language": repo.get("language"),
                "updated_at": repo.get("updated_at"),
            }
            for repo in items
        ]

    async def get_repository_readme(
        self,
        owner: str,
        repo: str,
        max_chars: int = 12000,
    ) -> dict[str, Any]:
        """Fetch and decode the README content for a GitHub repository."""
        safe_owner = _validate_segment(owner, "owner")
        safe_repo = _validate_segment(repo, "repo")
        data = await self._request("GET", f"/repos/{safe_owner}/{safe_repo}/readme")

        encoded = data.get("content", "") if isinstance(data, dict) else ""
        encoding = data.get("encoding", "") if isinstance(data, dict) else ""
        if encoding == "base64" and isinstance(encoded, str):
            text = base64.b64decode(encoded).decode("utf-8", errors="replace")
        else:
            text = str(encoded)

        truncated = len(text) > max_chars
        if truncated:
            text = text[:max_chars] + "\n... [README truncated]"

        return {
            "repository": f"{safe_owner}/{safe_repo}",
            "name": data.get("name", "README.md") if isinstance(data, dict) else "README.md",
            "url": data.get("html_url", "") if isinstance(data, dict) else "",
            "truncated": truncated,
            "content": text,
        }

    async def list_issues(
        self,
        owner: str,
        repo: str,
        state: str = "open",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """List issues (and PR flags) for a GitHub repository."""
        safe_owner = _validate_segment(owner, "owner")
        safe_repo = _validate_segment(repo, "repo")
        cleaned_state = state.strip().lower() if isinstance(state, str) else "open"
        if cleaned_state not in {"open", "closed", "all"}:
            raise ValueError("Issue state must be one of 'open', 'closed', or 'all'.")
        per_page = max(1, min(int(limit), 30))

        items = await self._request(
            "GET",
            f"/repos/{safe_owner}/{safe_repo}/issues",
            params={"state": cleaned_state, "per_page": per_page},
        )
        if not isinstance(items, list):
            return []

        return [
            {
                "number": issue.get("number"),
                "title": issue.get("title") or "",
                "state": issue.get("state") or cleaned_state,
                "author": (issue.get("user") or {}).get("login") if isinstance(issue.get("user"), dict) else None,
                "comments": issue.get("comments", 0),
                "is_pull_request": "pull_request" in issue,
                "url": issue.get("html_url") or "",
                "updated_at": issue.get("updated_at"),
            }
            for issue in items
        ]

    async def search_code(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Search public GitHub code matching `query`."""
        cleaned = query.strip() if isinstance(query, str) else ""
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        per_page = max(1, min(int(limit), 30))

        payload = await self._request(
            "GET",
            "/search/code",
            params={"q": cleaned, "per_page": per_page},
        )
        items = payload.get("items", []) if isinstance(payload, dict) else []
        return [
            {
                "path": item.get("path") or "",
                "name": item.get("name") or "",
                "repository": (item.get("repository") or {}).get("full_name")
                if isinstance(item.get("repository"), dict)
                else "",
                "url": item.get("html_url") or "",
                "sha": item.get("sha") or "",
            }
            for item in items
        ]

