"""Supervisor decision models.

The supervisor LLM does not call tools directly: it replies with one JSON
object choosing an action. The application layer validates that decision and
executes it, so the model can never mutate state by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class SupervisorAction(str, Enum):
    CHAT = "chat"
    START_JOB_SEARCH = "start_job_search"
    START_TASK = "start_task"
    CANCEL_TASK = "cancel_task"


@dataclass(frozen=True)
class SupervisorDecision:
    action: SupervisorAction
    message: str = ""      # chat: what to tell the owner
    subagent: str = ""     # start_task: which worker subagent
    task: str = ""         # start_task / start_job_search: task description
