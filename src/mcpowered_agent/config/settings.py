"""Application configuration loaded from environment variables and .env files."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


def _default_project_root() -> Path:
    """Return the repository root directory based on this module's location."""
    return Path(__file__).resolve().parents[3]


@dataclass(slots=True)
class Settings:
    """Centralized configuration for MCPowered-Agent."""

    sarvam_api_key: str = ""
    sarvam_model: str = "sarvam-105b"
    sarvam_base_url: str = "https://api.sarvam.ai/v1"
    github_token: str | None = None
    database_path: Path = field(default_factory=lambda: Path("data/agent.db"))
    notes_directory: Path = field(default_factory=lambda: Path("data/notes"))
    log_level: str = "INFO"
    agent_max_iterations: int = 8
    project_root: Path = field(default_factory=_default_project_root)

    @property
    def is_llm_configured(self) -> bool:
        """Return True when SARVAM_API_KEY is configured."""
        return bool(self.sarvam_api_key)

    @classmethod
    def from_env(
        cls,
        env_file: str | Path | None = None,
        override: bool = False,
    ) -> Settings:
        """Load settings from environment variables and an optional .env file."""
        project_root = _default_project_root()
        if env_file is not None:
            dotenv_path = Path(env_file)
            if dotenv_path.exists():
                load_dotenv(dotenv_path=dotenv_path, override=override)
        else:
            dotenv_path = project_root / ".env"
            if dotenv_path.exists():
                load_dotenv(dotenv_path=dotenv_path, override=override)
            else:
                load_dotenv(override=override)

        raw_max_iter = os.getenv("AGENT_MAX_ITERATIONS", "8").strip()
        try:
            max_iterations = int(raw_max_iter)
        except ValueError as exc:
            raise ConfigurationError(
                f"AGENT_MAX_ITERATIONS must be an integer, got {raw_max_iter!r}."
            ) from exc

        db_raw = os.getenv("DATABASE_PATH", "data/agent.db").strip() or "data/agent.db"
        notes_raw = os.getenv("NOTES_DIRECTORY", "data/notes/").strip() or "data/notes/"

        db_path = Path(db_raw)
        if not db_path.is_absolute():
            db_path = (project_root / db_path).resolve()

        notes_dir = Path(notes_raw)
        if not notes_dir.is_absolute():
            notes_dir = (project_root / notes_dir).resolve()

        github_token = os.getenv("GITHUB_TOKEN", "").strip() or None

        return cls(
            sarvam_api_key=os.getenv("SARVAM_API_KEY", "").strip(),
            sarvam_model=os.getenv("SARVAM_MODEL", "sarvam-105b").strip() or "sarvam-105b",
            sarvam_base_url=(
                os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai/v1").strip()
                or "https://api.sarvam.ai/v1"
            ),
            github_token=github_token,
            database_path=db_path,
            notes_directory=notes_dir,
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
            agent_max_iterations=max_iterations,
            project_root=project_root,
        )

    def validate(self, require_llm: bool = True, ensure_dirs: bool = True) -> None:
        """Validate settings at startup and optionally prepare local directories."""
        if self.agent_max_iterations < 1:
            raise ConfigurationError("AGENT_MAX_ITERATIONS must be at least 1.")

        if not self.sarvam_model:
            raise ConfigurationError("SARVAM_MODEL must not be empty.")

        if not self.sarvam_base_url:
            raise ConfigurationError("SARVAM_BASE_URL must not be empty.")

        if require_llm and not self.sarvam_api_key:
            raise ConfigurationError(
                "SARVAM_API_KEY is required. Set it in your environment or .env file."
            )

        if ensure_dirs:
            self.notes_directory.mkdir(parents=True, exist_ok=True)
            self.database_path.parent.mkdir(parents=True, exist_ok=True)


def get_settings(require_llm: bool = False, ensure_dirs: bool = True) -> Settings:
    """Load and validate application settings."""
    settings = Settings.from_env()
    settings.validate(require_llm=require_llm, ensure_dirs=ensure_dirs)
    return settings
