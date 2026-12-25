"""Maps opencode's streamed output lines to a coarse, user-friendly phase.

Why heuristics: the opencode worker is an opaque subprocess. Its log lines
(tool calls like browse_navigate / browse_fill / browse_click...) are the only
live signal we have of which stage of the job-search task it is in. Phases
only ever move forward, so stray text mentioning "Deep Research" early on
cannot drag the status backwards or skip ahead.
"""

from __future__ import annotations

PHASE_STARTING = "starting the browser agent"
PHASE_OPENING_GEMINI = "opening Gemini"
PHASE_SUBMITTING_PROMPT = "submitting the Deep Research prompt"
PHASE_RESEARCH = "waiting for the Deep Research report"
PHASE_BUILDING_PAGE = "creating the shareable web page"
PHASE_SHARING = "sharing the finished page"

PHASES: tuple[str, ...] = (
    PHASE_STARTING,
    PHASE_OPENING_GEMINI,
    PHASE_SUBMITTING_PROMPT,
    PHASE_RESEARCH,
    PHASE_BUILDING_PAGE,
    PHASE_SHARING,
)
_INDEX = {phase: index for index, phase in enumerate(PHASES)}


class OpencodeProgressTracker:
    """Feed it log lines; it returns a new phase name when one is reached."""

    def __init__(self) -> None:
        self._index = 0

    @property
    def phase(self) -> str:
        return PHASES[self._index]

    def feed(self, line: str) -> str | None:
        low = (line or "").lower()
        if not low.strip():
            return None
        candidate = self._detect(low)
        if candidate is None:
            return None
        index = _INDEX[candidate]
        if index <= self._index:
            return None
        self._index = index
        return candidate

    def _detect(self, low: str) -> str | None:
        # "creating a web page" is the most specific marker: the agent fills
        # the Gemini prompt box with "Create a web page from the research report."
        if "browse_fill" in low and "create a web page" in low:
            return PHASE_BUILDING_PAGE

        # Once the page exists the agent opens the Share menu / copies a link.
        if self._index >= _INDEX[PHASE_BUILDING_PAGE] and "share" in low:
            return PHASE_SHARING

        # Waiting for the research plan / report only starts after the prompt
        # was filled in; before that, "research plan" text can be UI noise.
        if self._index >= _INDEX[PHASE_SUBMITTING_PROMPT] and (
            "research plan" in low or "browse_wait_for" in low
        ):
            return PHASE_RESEARCH

        if "browse_fill" in low and "you are a job research assistant" in low:
            return PHASE_SUBMITTING_PROMPT

        if "browse_navigate" in low and "gemini.google.com" in low:
            return PHASE_OPENING_GEMINI

        return None
