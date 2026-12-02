"""Logging infrastructure with console output, rotating files, and secret redaction."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from logging.handlers import RotatingFileHandler
from pathlib import Path

REDACTED_TOKEN = "[REDACTED]"
DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"

# Regex patterns to scrub API keys, Bearer tokens, and auth header values even if leaked in errors.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Google API keys typically start with AIza...
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    # Bearer tokens
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    # Header or env key-value pairs for credentials
    re.compile(
        r"(?i)((?:x-goog-api-key|authorization|gemini_api_key|cloudflare_api_token|cf[_-]?api[_-]?token|api[_-]?key)\s*[:=]\s*['\"]?)([^\s'\",;}\]]+)"
    ),
)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub known secret patterns and explicit secret literals from text."""
    if not text:
        return text

    sanitized = text
    for secret in extra_secrets:
        if secret and len(secret.strip()) >= 4:
            sanitized = sanitized.replace(secret, REDACTED_TOKEN)

    sanitized = _SECRET_PATTERNS[0].sub(REDACTED_TOKEN, sanitized)
    sanitized = _SECRET_PATTERNS[1].sub(rf"\1{REDACTED_TOKEN}", sanitized)
    sanitized = _SECRET_PATTERNS[2].sub(rf"\1{REDACTED_TOKEN}", sanitized)
    return sanitized


class SecretRedactionFilter(logging.Filter):
    """Logging filter that scrubs credentials from log record messages."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s and len(s.strip()) >= 4)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered_msg = record.getMessage()
        except Exception:
            rendered_msg = str(record.msg)

        record.msg = redact_secrets(rendered_msg, self._secrets)
        record.args = None
        return True


class RedactingFormatter(logging.Formatter):
    """Formatter that guarantees redaction across formatted messages and exception tracebacks."""

    def __init__(
        self,
        fmt: str = DEFAULT_LOG_FORMAT,
        datefmt: str = DEFAULT_DATE_FORMAT,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self._secrets = tuple(s for s in secrets if s and len(s.strip()) >= 4)

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return redact_secrets(formatted, self._secrets)


def close_logger_handlers(logger: logging.Logger) -> None:
    """Close and detach all handlers from the given logger (safe on Windows)."""
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.flush()
            handler.close()
        except OSError:
            pass


def setup_logger(
    *,
    name: str = "benzara",
    log_level: str | int = "INFO",
    log_dir: Path | str | None = Path("output"),
    log_filename: str = "benzara_agent.log",
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
    secrets_to_redact: Iterable[str] = (),
    console_enabled: bool = True,
) -> logging.Logger:
    """Configure and return an isolated logger with console + rotating file handlers."""
    logger = logging.getLogger(name)
    close_logger_handlers(logger)

    resolved_level = (
        getattr(logging, log_level.upper(), logging.INFO)
        if isinstance(log_level, str)
        else log_level
    )
    logger.setLevel(resolved_level)
    logger.propagate = False

    secret_tuple = tuple(s for s in secrets_to_redact if s and len(s.strip()) >= 4)
    redaction_filter = SecretRedactionFilter(secret_tuple)
    formatter = RedactingFormatter(secrets=secret_tuple)

    if console_enabled:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(resolved_level)
        console_handler.setFormatter(formatter)
        console_handler.addFilter(redaction_filter)
        logger.addHandler(console_handler)

    if log_dir is not None:
        log_path = Path(log_dir) / "logs" / log_filename
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            filename=log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redaction_filter)
        logger.addHandler(file_handler)

    return logger
