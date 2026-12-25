"""Parse the supervisor LLM's raw reply into a SupervisorDecision.

The model is asked for a single JSON object. Free models sometimes wrap it in
code fences or add prose around it, so extraction is deliberately forgiving:
find the first balanced JSON object, validate the action, and when nothing
usable is found fall back to treating the raw text as a plain chat reply
(never crash, never invent an action).
"""

from __future__ import annotations

import json

from kestrel.domain.models import SupervisorAction, SupervisorDecision

MAX_CHAT_CHARS = 3500


def parse_supervisor_decision(raw: str) -> SupervisorDecision:
    text = (raw or "").strip()
    if not text:
        return _chat("Sorry, I could not come up with a reply just now. Please try again.")

    data = _load_first_json_object(text)
    if not isinstance(data, dict):
        return _chat(_clean_raw_text(text))

    action = str(data.get("action", "")).strip().lower()

    if action == SupervisorAction.CHAT.value:
        message = data.get("message")
        if isinstance(message, str) and message.strip():
            return _chat(message)
        return _chat("Okay.")

    if action == SupervisorAction.START_JOB_SEARCH.value:
        query = data.get("query") or data.get("task") or ""
        return SupervisorDecision(
            action=SupervisorAction.START_JOB_SEARCH,
            task=str(query).strip(),
        )

    if action == SupervisorAction.START_TASK.value:
        subagent = str(data.get("subagent") or "general").strip().lower()
        task = str(data.get("task") or "").strip()
        return SupervisorDecision(
            action=SupervisorAction.START_TASK,
            subagent=subagent,
            task=task,
        )

    if action == SupervisorAction.CANCEL_TASK.value:
        return SupervisorDecision(action=SupervisorAction.CANCEL_TASK)

    # Unknown/missing action: salvage a chat message if there is one.
    message = data.get("message")
    if isinstance(message, str) and message.strip():
        return _chat(message)
    return _chat(_clean_raw_text(text))


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _chat(message: str) -> SupervisorDecision:
    return SupervisorDecision(action=SupervisorAction.CHAT, message=_truncate(message.strip()))


def _truncate(text: str) -> str:
    text = text.strip()
    if len(text) <= MAX_CHAT_CHARS:
        return text
    return text[: MAX_CHAT_CHARS - 3].rstrip() + "..."


def _clean_raw_text(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned or "Okay."


def _load_first_json_object(text: str) -> dict | None:
    try:
        direct = json.loads(text)
        if isinstance(direct, dict):
            return direct
    except (ValueError, TypeError):
        pass

    start = text.find("{")
    while start != -1:
        end = _matching_brace(text, start)
        if end is not None:
            try:
                candidate = json.loads(text[start : end + 1])
            except (ValueError, TypeError):
                candidate = None
            if isinstance(candidate, dict):
                return candidate
        start = text.find("{", start + 1)
    return None


def _matching_brace(text: str, start: int) -> int | None:
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return None
