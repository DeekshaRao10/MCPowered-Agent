"""Logging configuration that writes safely to stderr (preserving stdout for MCP stdio)."""

from __future__ import annotations

import logging
import os
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str, level: str | None = None) -> logging.Logger:
    """Return a configured logger that writes to stderr.

    MCP stdio servers communicate JSON-RPC over stdout, so all diagnostic logs
    must be directed to stderr.
    """
    logger = logging.getLogger(name)
    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(numeric_level)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False

    return logger

