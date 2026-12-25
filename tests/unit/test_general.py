"""Unit tests for the placeholder GeneralSubagent."""

from __future__ import annotations

import pytest

from kestrel.infrastructure.subagents.general import (
    PHASE_THINKING,
    PHASE_WRITING,
    GeneralSubagent,
)


def test_info_describes_the_general_worker():
    info = GeneralSubagent(delay_seconds=2.0).info
    assert info.name == "general"
    assert info.title == "General task"
    assert "General-purpose worker" in info.description
    assert "Placeholder" in info.description


@pytest.mark.parametrize(
    ("delay", "expected_min", "expected_max"),
    [
        (0.0, 1, 3),
        (1.0, 1, 3),
        (2.0, 2, 6),
        (3.0, 3, 9),
        (5.0, 5, 15),
        (0.2, 1, 3),
    ],
)
def test_info_expected_range_scales_with_the_configured_delay(delay, expected_min, expected_max):
    info = GeneralSubagent(delay_seconds=delay).info
    assert info.expected_min_seconds == expected_min
    assert info.expected_max_seconds == expected_max
    assert info.expected_min_seconds <= info.expected_max_seconds


def test_negative_delay_is_clamped_to_zero():
    info = GeneralSubagent(delay_seconds=-5.0).info
    assert info.expected_min_seconds == 1
    assert info.expected_max_seconds == 3


def test_validate_always_passes():
    assert GeneralSubagent(delay_seconds=0.0).validate() is None


async def test_run_reports_phases_in_order_and_acknowledges_the_request():
    phases: list[str] = []
    outcome = await GeneralSubagent(delay_seconds=0.0).run(
        "task-1", "  summarise these notes  ", phases.append
    )

    assert phases == [PHASE_THINKING, PHASE_WRITING]
    assert outcome.ok is True
    assert outcome.error is None
    assert "Done. [general placeholder]" in outcome.result
    assert "summarise these notes" in outcome.result
    assert "only a stub right now" in outcome.result


@pytest.mark.parametrize("request_text", ["", "   ", None])
async def test_run_uses_placeholder_for_empty_request(request_text):
    outcome = await GeneralSubagent(delay_seconds=0.0).run(
        "task-1", request_text, lambda phase: None
    )
    assert outcome.ok is True
    assert "(empty request)" in outcome.result


async def test_run_waits_for_the_delay_before_the_writing_phase(monkeypatch):
    sleeps: list[float] = []
    real_sleep = __import__("asyncio").sleep

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr("kestrel.infrastructure.subagents.general.asyncio.sleep", fake_sleep)
    phases: list[str] = []
    await GeneralSubagent(delay_seconds=0.25).run("t", "x", phases.append)
    assert sleeps == [0.25]
    assert phases == [PHASE_THINKING, PHASE_WRITING]
