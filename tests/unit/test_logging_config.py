"""Unit tests for logging setup and the secret-redaction filter."""

from __future__ import annotations

import logging

import kestrel.config.logging_config as logging_config
from kestrel.config.logging_config import RedactFilter, setup_logging


def make_record(message: str, *args) -> logging.LogRecord:
    return logging.LogRecord(
        name="kestrel.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=args,
        exc_info=None,
    )


def test_redact_filter_replaces_secret_in_args():
    secret = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi"
    record = make_record("token=%s", secret)
    assert RedactFilter([secret]).filter(record) is True
    assert record.getMessage() == "token=***"


def test_redact_filter_replaces_every_occurrence_and_secret():
    token = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi"
    api_key = "sk-or-v1-supersecretvalue"
    record = make_record("token=%s twice %s key=%s", token, token, api_key)
    assert RedactFilter([token, api_key]).filter(record) is True
    assert record.getMessage() == "token=*** twice *** key=***"


def test_redact_filter_ignores_short_or_empty_secrets():
    record = make_record("short=abc empty= and word=%s", "abc")
    assert RedactFilter(["abc", "", None]).filter(record) is True
    assert record.getMessage() == "short=abc empty= and word=abc"


def test_redact_filter_without_secrets_leaves_record_untouched():
    record = make_record("plain %s", "message")
    assert RedactFilter([]).filter(record) is True
    assert record.getMessage() == "plain message"


def _run_with_logging(tmp_path, monkeypatch, level_name: str, log_once: tuple[str, tuple]):
    monkeypatch.setattr(logging_config, "PROJECT_ROOT", tmp_path)
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    try:
        setup_logging(level_name, ["supersecret-token"])
        level, message, args = log_once
        logging.getLogger("kestrel.test").log(level, message, *args)
        for handler in root.handlers:
            handler.flush()
        log_file = tmp_path / "kestrel.log"
        return root.level, log_file.read_text(encoding="utf-8") if log_file.exists() else ""
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()
        for handler in old_handlers:
            root.addHandler(handler)
        root.setLevel(old_level)


def test_setup_logging_writes_rotating_file_and_redacts_secret(tmp_path, monkeypatch):
    level, contents = _run_with_logging(
        tmp_path,
        monkeypatch,
        "DEBUG",
        (logging.INFO, "startup token=%s", ("supersecret-token",)),
    )
    assert level == logging.DEBUG
    assert (tmp_path / "kestrel.log").exists()
    assert "startup token=***" in contents
    assert "supersecret-token" not in contents


def test_setup_logging_quiets_httpx_loggers(tmp_path, monkeypatch):
    _run_with_logging(tmp_path, monkeypatch, "INFO", (logging.INFO, "hello %s", ("world",)))
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING


def test_setup_logging_unknown_level_falls_back_to_info(tmp_path, monkeypatch):
    level, _ = _run_with_logging(tmp_path, monkeypatch, "NOT-A-LEVEL", (logging.INFO, "hi", ()))
    assert level == logging.INFO


def test_setup_logging_can_use_lowercase_level(tmp_path, monkeypatch):
    level, _ = _run_with_logging(tmp_path, monkeypatch, "warning", (logging.WARNING, "warn %s", ("x",)))
    assert level == logging.WARNING
