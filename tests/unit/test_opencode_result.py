"""Unit tests for opencode result parsing and failure classification."""

from __future__ import annotations

import pytest

from kestrel.infrastructure.subagents.opencode.result import (
    classify_failure,
    find_link,
    is_safe_link,
    read_text,
)

HOSTS = ("gemini.google.com", "g.co", "docs.google.com")
SAFE = "https://gemini.google.com/share/abc123"


# --------------------------------------------------------------------------- #
# read_text                                                                    #
# --------------------------------------------------------------------------- #
def test_read_text_returns_empty_string_for_missing_file(tmp_path):
    assert read_text(tmp_path / "nope.txt") == ""


def test_read_text_reads_utf8(tmp_path):
    path = tmp_path / "f.txt"
    path.write_text("héllo ✓", encoding="utf-8")
    assert read_text(path) == "héllo ✓"


def test_read_text_ignores_invalid_bytes(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"ok\xff\xfeend")
    assert read_text(path).startswith("ok")
    assert read_text(path).endswith("end")


# --------------------------------------------------------------------------- #
# is_safe_link                                                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "url",
    [
        "https://gemini.google.com/share/abc",
        "https://GEMINI.Google.com/share/abc",
        "https://gemini.google.com:443/share/abc",
        "https://sub.gemini.google.com/share/abc",
        "https://g.co/kgs/xyz",
        "https://docs.google.com/document/d/1",
        "https://deep.sub.gemini.google.com/x",
    ],
)
def test_is_safe_link_accepts_allowed_hosts_and_subdomains(url):
    assert is_safe_link(url, HOSTS) is True


@pytest.mark.parametrize(
    "url",
    [
        "http://gemini.google.com/share/abc",          # not https
        "https://evil.example.com/share/abc",          # other host
        "https://gemini.google.com.evil.com/share/abc",  # allowed host as prefix
        "https://notgemini.google.com/share/abc",       # suffix without dot boundary
        "https://gemini.google.com@evil.com/x",         # userinfo trick
        "https://evil.com/?u=https://gemini.google.com",  # allowed host only in query
        "gemini.google.com/share/abc",                  # no scheme
        "",
    ],
)
def test_is_safe_link_rejects_everything_else(url):
    assert is_safe_link(url, HOSTS) is False


def test_is_safe_link_normalizes_allowed_host_entries():
    hosts = ("Gemini.Google.com.", "G.CO", "")
    assert is_safe_link("https://gemini.google.com/x", hosts) is True
    assert is_safe_link("https://g.co/x", hosts) is True


def test_is_safe_link_with_no_allowed_hosts_rejects_everything():
    assert is_safe_link(SAFE, ()) is False
    assert is_safe_link(SAFE, [""]) is False


# --------------------------------------------------------------------------- #
# find_link                                                                    #
# --------------------------------------------------------------------------- #
def test_find_link_missing_files_returns_nothing(tmp_path):
    assert find_link(tmp_path / "result.txt", tmp_path / "opencode.log", HOSTS) == (None, None)


def test_find_link_reads_safe_link_from_result_file(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text(SAFE + "\n", encoding="utf-8")
    log.write_text("https://gemini.google.com/share/fromlog\n", encoding="utf-8")
    assert find_link(result, log, HOSTS) == (SAFE, None)


def test_find_link_strips_trailing_punctuation_from_result_link(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text("Here is the page: " + SAFE + ".\n", encoding="utf-8")
    assert find_link(result, log, HOSTS) == (SAFE, None)


def test_find_link_handles_link_wrapped_in_parentheses_or_markdown(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text(f"[my page]({SAFE})\n", encoding="utf-8")
    assert find_link(result, log, HOSTS) == (SAFE, None)
    result.write_text(f"({SAFE})\n", encoding="utf-8")
    assert find_link(result, log, HOSTS) == (SAFE, None)


def test_find_link_uses_first_safe_link_in_result_file(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    first = "https://gemini.google.com/share/first"
    second = "https://g.co/kgs/second"
    result.write_text(f"{first}\n{second}\n", encoding="utf-8")
    assert find_link(result, log, HOSTS) == (first, None)


def test_find_link_falls_back_to_last_safe_link_in_log(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    log.write_text(
        "opened https://gemini.google.com/share/first\n"
        "then https://gemini.google.com/share/second.\n"
        "also https://evil.example.com/share/third\n",
        encoding="utf-8",
    )
    assert find_link(result, log, HOSTS) == ("https://gemini.google.com/share/second", None)


def test_find_link_skips_unsafe_result_link_and_uses_safe_log_link(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text("https://evil.example.com/share/abc\n", encoding="utf-8")
    log.write_text("final: https://docs.google.com/document/d/xyz\n", encoding="utf-8")
    assert find_link(result, log, HOSTS) == ("https://docs.google.com/document/d/xyz", None)


def test_find_link_returns_nothing_when_only_unsafe_links_exist(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text("https://evil.example.com/share/abc\n", encoding="utf-8")
    log.write_text("https://evil.example.com/share/def\n", encoding="utf-8")
    assert find_link(result, log, HOSTS) == (None, None)


def test_find_link_respects_custom_allowed_hosts(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text(SAFE + "\n", encoding="utf-8")
    log.write_text("https://docs.google.com/document/d/xyz\n", encoding="utf-8")
    assert find_link(result, log, ("docs.google.com",)) == (
        "https://docs.google.com/document/d/xyz",
        None,
    )


def test_find_link_can_disable_the_log_fallback_for_failed_runs(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    log.write_text(f"navigated to {SAFE}\n", encoding="utf-8")

    assert find_link(result, log, HOSTS, allow_log_fallback=False) == (None, None)


def test_find_link_still_accepts_explicit_result_file_when_log_fallback_is_disabled(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text(SAFE + "\n", encoding="utf-8")
    log.write_text("https://g.co/kgs/later\n", encoding="utf-8")

    assert find_link(result, log, HOSTS, allow_log_fallback=False) == (SAFE, None)


def test_find_link_still_reports_result_error_when_log_fallback_is_disabled(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text("ERROR: quota gone\n", encoding="utf-8")
    log.write_text(SAFE + "\n", encoding="utf-8")

    assert find_link(result, log, HOSTS, allow_log_fallback=False) == (None, "ERROR: quota gone")


def test_find_link_returns_error_line_from_result_file(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text("ERROR: gemini limit reached\n", encoding="utf-8")
    log.write_text(SAFE + "\n", encoding="utf-8")  # log link must NOT override the error
    assert find_link(result, log, HOSTS) == (None, "ERROR: gemini limit reached")


def test_find_link_detects_lowercase_error_prefix(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text("error: login required\n", encoding="utf-8")
    assert find_link(result, log, HOSTS) == (None, "error: login required")


def test_find_link_truncates_long_error_to_200_chars(tmp_path):
    result = tmp_path / "result.txt"
    log = tmp_path / "opencode.log"
    result.write_text("ERROR: " + "x" * 500, encoding="utf-8")
    link, error = find_link(result, log, HOSTS)
    assert link is None
    assert error is not None
    assert len(error) == 200
    assert error.startswith("ERROR: ")


# --------------------------------------------------------------------------- #
# classify_failure                                                             #
# --------------------------------------------------------------------------- #
def test_classify_failure_prefers_result_error_over_everything():
    reason = classify_failure(
        result_error="ERROR: login required",
        timed_out=True,
        exit_code=1,
        log_tail="429 rate limit",
    )
    assert reason == "ERROR: login required"


def test_classify_failure_reports_timeout_before_exit_code_and_limit_words():
    reason = classify_failure(
        result_error=None,
        timed_out=True,
        exit_code=1,
        log_tail="429 rate limit",
    )
    assert reason == "the run took too long and was stopped"


@pytest.mark.parametrize(
    "log_tail",
    [
        "HTTP 429 returned",
        "Rate limit exceeded, please retry",
        "QUOTA exhausted for today",
        "RESOURCE_EXHAUSTED",
        "too many requests",
        "You have reached your limit for this model",
    ],
)
def test_classify_failure_detects_usage_limit_words_case_insensitively(log_tail):
    reason = classify_failure(result_error=None, timed_out=False, exit_code=1, log_tail=log_tail)
    assert reason == "today's free usage limit looks finished (Gemini or the OpenCode model)"


def test_classify_failure_ignores_limit_words_outside_the_last_5000_chars():
    log_tail = "rate limit " + "x" * 6000
    reason = classify_failure(result_error=None, timed_out=False, exit_code=0, log_tail=log_tail)
    assert reason == "no page link was returned"


def test_classify_failure_reports_nonzero_exit_code():
    reason = classify_failure(result_error=None, timed_out=False, exit_code=3, log_tail="boom")
    assert reason == "opencode exited with code 3"


@pytest.mark.parametrize("exit_code", [0, None])
def test_classify_failure_defaults_to_no_link_when_process_finished_cleanly(exit_code):
    reason = classify_failure(result_error=None, timed_out=False, exit_code=exit_code, log_tail="")
    assert reason == "no page link was returned"


def test_classify_failure_handles_none_or_empty_log_tail():
    assert classify_failure(result_error=None, timed_out=False, exit_code=0, log_tail=None) == (
        "no page link was returned"
    )
    assert classify_failure(result_error=None, timed_out=False, exit_code=2, log_tail="") == (
        "opencode exited with code 2"
    )
