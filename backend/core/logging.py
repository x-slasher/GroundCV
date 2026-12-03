"""Logging setup with content redaction (hard rule 6).

Wrap any CV, JD or user text in `UserText` before it can reach a log call. The redaction
filter replaces every `UserText` value, in the message or nested in the args, with
`<redacted N chars>`. Log IDs, counts, timings, states and error types only.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

SESSION_LOG_NAME = "session.log"
_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


class UserText(str):
    """A string that holds user content and must never be logged."""

    __slots__ = ()


def _marker(value: UserText) -> str:
    return f"<redacted {len(value)} chars>"


def redact(value: Any) -> Any:
    """Return `value` with every `UserText` inside it replaced by a redaction marker."""
    if isinstance(value, UserText):
        return _marker(value)
    if isinstance(value, tuple):
        return tuple(redact(v) for v in value)
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, set | frozenset):
        return type(value)(redact(v) for v in value)
    if isinstance(value, dict):
        return {redact(k): redact(v) for k, v in value.items()}
    return value


class RedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = redact(record.args)
            else:
                record.args = tuple(redact(a) for a in record.args)
        return True


_FILTER = RedactionFilter()


def _attach(handler: logging.Handler) -> logging.Handler:
    if _FILTER not in handler.filters:
        handler.addFilter(_FILTER)
    handler.setFormatter(logging.Formatter(_FORMAT))
    return handler


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever sys.stderr is at the moment, so a replaced and closed stderr (a test
    runner, a redirected CLI) never breaks logging."""

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property  # type: ignore[override]
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:
        pass


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger with a redacting stderr handler."""
    root = logging.getLogger()
    root.setLevel(level)
    if not any(getattr(h, "_groundcv", False) for h in root.handlers):
        handler = _attach(_StderrHandler())
        handler._groundcv = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    for handler in root.handlers:
        _attach(handler)
    # Request lines from the HTTP client add noise and nothing useful at INFO level.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def add_session_log(session_dir: Path) -> logging.Handler:
    """Write logs into the session folder so they are deleted with the session."""
    session_dir.mkdir(parents=True, exist_ok=True)
    handler = _attach(logging.FileHandler(session_dir / SESSION_LOG_NAME, encoding="utf-8"))
    logging.getLogger().addHandler(handler)
    return handler


def remove_session_log(handler: logging.Handler) -> None:
    logging.getLogger().removeHandler(handler)
    handler.close()


def redacting_handler(handler: logging.Handler) -> logging.Handler:
    """Attach the redaction filter to any handler (used by tests and extra sinks)."""
    return _attach(handler)
