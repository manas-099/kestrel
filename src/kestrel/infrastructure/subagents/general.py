"""Dummy general-purpose subagent.

Placeholder for the future general-purpose worker: it reports a couple of
phases (so status questions work the same way as with opencode) and then
returns a stub acknowledgement. Replace the body of `run` with a real agent
later - nothing outside this file needs to change.
"""

from __future__ import annotations

import asyncio

from kestrel.domain.ports import ProgressCallback, SubagentInfo, SubagentOutcome, SubagentPort

PHASE_THINKING = "thinking about the task (placeholder agent)"
PHASE_WRITING = "writing the reply (placeholder agent)"


class GeneralSubagent(SubagentPort):
    def __init__(self, delay_seconds: float = 2.0):
        self._delay = max(0.0, float(delay_seconds))

    @property
    def info(self) -> SubagentInfo:
        seconds = max(1, int(round(self._delay)))
        return SubagentInfo(
            name="general",
            title="General task",
            description=(
                "General-purpose worker for tasks that are not job searches. "
                "Placeholder for now: it only acknowledges the task and returns a stub reply."
            ),
            expected_min_seconds=seconds,
            expected_max_seconds=max(seconds * 3, seconds + 2),
        )

    def validate(self) -> str | None:
        return None

    async def run(self, task_id: str, request: str, report: ProgressCallback) -> SubagentOutcome:
        report(PHASE_THINKING)
        await asyncio.sleep(self._delay)
        report(PHASE_WRITING)
        clean_request = (request or "").strip() or "(empty request)"
        return SubagentOutcome(
            ok=True,
            result=(
                "Done. [general placeholder] I received this task: "
                f"{clean_request}. The general-purpose agent is only a stub right now "
                "and will be implemented later."
            ),
        )
