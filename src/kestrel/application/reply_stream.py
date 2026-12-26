"""Incrementally extract the user-visible text from a streamed supervisor reply."""
from __future__ import annotations

import re

_ACTION_RE = re.compile(r'"action"\s*:\s*"([^"]*)"')
_MESSAGE_RE = re.compile(r'"message"\s*:\s*"')
_SIMPLE_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f",
                   "n": "\n", "r": "\r", "t": "\t"}


def _decode_partial_json_string(s: str, start: int) -> str:
    """Decode a JSON string body starting at s[start]; stop at the closing quote
    or before an escape sequence that is not complete yet."""
    out: list[str] = []
    i = start
    while i < len(s):
        ch = s[i]
        if ch == '"':
            break
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= len(s):
            break                                   # lone backslash at the end
        nxt = s[i + 1]
        if nxt == "u":
            hex4 = s[i + 2 : i + 6]
            if len(hex4) < 4:
                break                               # \uXXXX not complete yet
            try:
                out.append(chr(int(hex4, 16)))
            except ValueError:
                out.append("?")
            i += 6
        else:
            out.append(_SIMPLE_ESCAPES.get(nxt, nxt))
            i += 2
    text = "".join(out)
    if text and "\ud800" <= text[-1] <= "\udbff":       # high surrogate waiting for its pair
        text = text[:-1]
    # join \ud83d\ude00 style surrogate pairs into real characters
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def visible_text(raw: str) -> str | None:
    """Text the owner may see so far, or None while nothing is displayable.

    - plain text (model ignored the JSON format)  -> shown as is
    - JSON with action "chat"                     -> the decoded "message" value
    - JSON with any other action / no action yet  -> None (nothing is shown)
    """
    s = raw.lstrip()
    if s and len(s) < 3 and set(s) == {"`"}:        # might still become a ``` fence
        return None
    if s.startswith("```"):                         # ```json fence
        newline = s.find("\n")
        if newline == -1:
            return None
        s = s[newline + 1 :].lstrip()
    if not s:
        return None
    if s[0] != "{":
        return s
    action = _ACTION_RE.search(s)
    if action is None or action.group(1).strip().lower() != "chat":
        return None
    message = _MESSAGE_RE.search(s)
    if message is None:
        return None
    return _decode_partial_json_string(s, message.end())


class StreamingReplyExtractor:
    """feed(chunk) -> the NEW visible characters (possibly empty)."""

    def __init__(self) -> None:
        self._raw = ""
        self._shown = ""

    @property
    def raw(self) -> str:
        return self._raw

    @property
    def shown(self) -> str:
        return self._shown

    def feed(self, chunk: str) -> str:
        self._raw += chunk
        visible = visible_text(self._raw)
        if visible is None or not visible.startswith(self._shown):
            return ""
        delta = visible[len(self._shown):]
        self._shown = visible
        return delta
