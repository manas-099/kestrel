"""Logging configuration: terminal + rotating file, with secret redaction."""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from typing import Sequence

from kestrel.config.settings import PROJECT_ROOT


class RedactFilter(logging.Filter):
    """Never let a bot token or API key reach the terminal or the log file."""

    def __init__(self, secrets: Sequence[str]):
        super().__init__()
        self.secrets = [s for s in secrets if s and len(s) >= 6]

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for secret in self.secrets:
            msg = msg.replace(secret, "***")
        record.msg, record.args = msg, ()
        return True


def setup_logging(level_name: str, secrets: Sequence[str]) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
        except Exception:
            pass

    level = getattr(logging, (level_name or "INFO").upper(), logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")

    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler(
            PROJECT_ROOT / "kestrel.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        ),
    ]
    redact = RedactFilter(secrets)
    for handler in handlers:
        handler.setFormatter(fmt)
        handler.addFilter(redact)

    logging.basicConfig(level=level, handlers=handlers, force=True)

    # httpx logs every request URL at INFO, and Telegram's URL contains the
    # bot token. Keep third-party transport logs quiet.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
