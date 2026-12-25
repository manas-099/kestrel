"""Result parsing for an opencode job-search run.

Ported from the original bot: the worker writes ONLY the final share link (or
an "ERROR: ..." line) to runs/<id>/result.txt. Links are accepted only on the
configured allowed hosts, because page content could try to smuggle a
phishing link into the result.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

URL_RE = re.compile(r"https://[^\s)>\"'\]]+")

LIMIT_WORDS = (
    "429",
    "rate limit",
    "quota",
    "resource_exhausted",
    "too many requests",
    "reached your limit",
)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def is_safe_link(url: str, allowed_hosts: Sequence[str]) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    allowed = [h.lower().rstrip(".") for h in allowed_hosts if h]
    return parsed.scheme == "https" and any(
        host == h or host.endswith("." + h) for h in allowed
    )


def find_link(
    result_file: Path,
    log_file: Path,
    allowed_hosts: Sequence[str],
    *,
    allow_log_fallback: bool = True,
) -> tuple[str | None, str | None]:
    """Return (link, error).

    Prefers result.txt. Falls back to the last allowed link in the log when
    result.txt has no usable link (e.g. the worker wrote the link only to its
    output). An "ERROR..." result.txt line is returned as the error.
    Callers pass allow_log_fallback=False when the run failed (for example a
    timeout), because navigation URLs in the worker log are not a result.
    """
    text = read_text(result_file).strip()
    if text.upper().startswith("ERROR"):
        return None, text[:200]

    for url in URL_RE.findall(text):
        cleaned = url.rstrip(".,;:")
        if is_safe_link(cleaned, allowed_hosts):
            return cleaned, None

    if not allow_log_fallback:
        return None, None
    for url in reversed(URL_RE.findall(read_text(log_file))):
        cleaned = url.rstrip(".,;:")
        if is_safe_link(cleaned, allowed_hosts):
            return cleaned, None
    return None, None


def classify_failure(
    *,
    result_error: str | None,
    timed_out: bool,
    exit_code: int | None,
    log_tail: str,
) -> str:
    if result_error:
        return result_error
    if timed_out:
        return "the run took too long and was stopped"
    tail = (log_tail or "")[-5000:].lower()
    if any(word in tail for word in LIMIT_WORDS):
        return "today's free usage limit looks finished (Gemini or the OpenCode model)"
    if exit_code not in (0, None):
        return f"opencode exited with code {exit_code}"
    return "no page link was returned"
