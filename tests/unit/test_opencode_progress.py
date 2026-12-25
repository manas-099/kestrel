"""Unit tests for OpencodeProgressTracker: line -> forward-only phase."""

from __future__ import annotations

import pytest

from kestrel.infrastructure.subagents.opencode.progress import (
    PHASE_BUILDING_PAGE,
    PHASE_OPENING_GEMINI,
    PHASE_RESEARCH,
    PHASE_SHARING,
    PHASE_STARTING,
    PHASE_SUBMITTING_PROMPT,
    PHASES,
    OpencodeProgressTracker,
)

NAVIGATE_GEMINI = "INFO browse_navigate url=https://gemini.google.com/app"
FILL_RESEARCH_PROMPT = "browse_fill text='You are a job research assistant. Find jobs.'"
WAIT_RESEARCH = "browse_wait_for text='Research plan'"
FILL_CREATE_PAGE = "browse_fill text='Create a web page from the research report.'"
CLICK_SHARE = "click Share and copy link"


def advance_to(*lines: str) -> OpencodeProgressTracker:
    tracker = OpencodeProgressTracker()
    for line in lines:
        tracker.feed(line)
    return tracker


# --------------------------------------------------------------------------- #
# phase constants                                                                 #
# --------------------------------------------------------------------------- #
def test_phase_constants_and_order():
    assert PHASES == (
        PHASE_STARTING,
        PHASE_OPENING_GEMINI,
        PHASE_SUBMITTING_PROMPT,
        PHASE_RESEARCH,
        PHASE_BUILDING_PAGE,
        PHASE_SHARING,
    )


def test_initial_phase_is_starting():
    tracker = OpencodeProgressTracker()
    assert tracker.phase == PHASE_STARTING


# --------------------------------------------------------------------------- #
# individual transitions                                                          #
# --------------------------------------------------------------------------- #
def test_detects_opening_gemini():
    tracker = OpencodeProgressTracker()
    assert tracker.feed(NAVIGATE_GEMINI) == PHASE_OPENING_GEMINI
    assert tracker.phase == PHASE_OPENING_GEMINI


def test_detection_is_case_insensitive():
    tracker = OpencodeProgressTracker()
    line = "BROWSE_NAVIGATE HTTPS://GEMINI.GOOGLE.COM/APP"
    assert tracker.feed(line) == PHASE_OPENING_GEMINI


@pytest.mark.parametrize("blank", ["", "   ", "\t", None])
def test_blank_lines_are_ignored(blank):
    tracker = OpencodeProgressTracker()
    assert tracker.feed(blank) is None
    assert tracker.phase == PHASE_STARTING


def test_unknown_lines_do_not_change_the_phase():
    tracker = OpencodeProgressTracker()
    assert tracker.feed("some random tool output") is None
    assert tracker.phase == PHASE_STARTING


def test_detects_submitting_the_research_prompt():
    tracker = advance_to(NAVIGATE_GEMINI)
    assert tracker.feed(FILL_RESEARCH_PROMPT) == PHASE_SUBMITTING_PROMPT


def test_research_plan_is_detected_after_the_prompt_is_submitted():
    tracker = advance_to(NAVIGATE_GEMINI, FILL_RESEARCH_PROMPT)
    assert tracker.feed("thinking: research plan received") == PHASE_RESEARCH


def test_browse_wait_for_is_detected_as_research_after_submission():
    tracker = advance_to(NAVIGATE_GEMINI, FILL_RESEARCH_PROMPT)
    assert tracker.feed(WAIT_RESEARCH) == PHASE_RESEARCH


def test_create_web_page_line_is_detected_as_building_page():
    tracker = advance_to(NAVIGATE_GEMINI, FILL_RESEARCH_PROMPT, WAIT_RESEARCH)
    assert tracker.feed(FILL_CREATE_PAGE) == PHASE_BUILDING_PAGE


def test_share_click_is_detected_as_sharing_once_the_page_exists():
    tracker = advance_to(NAVIGATE_GEMINI, FILL_RESEARCH_PROMPT, WAIT_RESEARCH, FILL_CREATE_PAGE)
    assert tracker.feed(CLICK_SHARE) == PHASE_SHARING
    assert tracker.phase == PHASE_SHARING


def test_share_text_variant_is_detected():
    tracker = advance_to(FILL_CREATE_PAGE)
    assert tracker.feed("browse_click 'Share'") == PHASE_SHARING


# --------------------------------------------------------------------------- #
# guards against jumping ahead or going backwards                                 #
# --------------------------------------------------------------------------- #
def test_research_words_before_submission_are_ignored():
    tracker = advance_to(NAVIGATE_GEMINI)
    assert tracker.feed("research plan loading") is None
    assert tracker.feed(WAIT_RESEARCH) is None
    assert tracker.phase == PHASE_OPENING_GEMINI


def test_share_words_before_the_page_exists_are_ignored():
    tracker = advance_to(NAVIGATE_GEMINI, FILL_RESEARCH_PROMPT, WAIT_RESEARCH)
    assert tracker.feed(CLICK_SHARE) is None
    assert tracker.phase == PHASE_RESEARCH


def test_create_page_line_wins_even_if_it_also_mentions_the_research_prompt():
    # The specific "create a web page" marker is checked before submission.
    tracker = OpencodeProgressTracker()
    line = "browse_fill 'You are a job research assistant. Create a web page from the report.'"
    assert tracker.feed(line) == PHASE_BUILDING_PAGE


def test_earlier_markers_do_not_move_the_phase_backwards():
    tracker = advance_to(
        NAVIGATE_GEMINI, FILL_RESEARCH_PROMPT, WAIT_RESEARCH, FILL_CREATE_PAGE, CLICK_SHARE
    )
    for line in (NAVIGATE_GEMINI, FILL_RESEARCH_PROMPT, WAIT_RESEARCH, FILL_CREATE_PAGE):
        assert tracker.feed(line) is None
    assert tracker.phase == PHASE_SHARING


def test_repeating_the_current_phase_marker_returns_none():
    tracker = advance_to(NAVIGATE_GEMINI)
    assert tracker.feed(NAVIGATE_GEMINI) is None
    assert tracker.feed(NAVIGATE_GEMINI + "?q=1") is None


def test_feed_after_research_does_not_regress_on_submission_marker():
    tracker = advance_to(NAVIGATE_GEMINI, FILL_RESEARCH_PROMPT, WAIT_RESEARCH)
    assert tracker.feed(FILL_RESEARCH_PROMPT) is None
    assert tracker.phase == PHASE_RESEARCH


def test_phase_can_skip_straight_to_building_then_sharing():
    tracker = OpencodeProgressTracker()
    assert tracker.feed(FILL_CREATE_PAGE) == PHASE_BUILDING_PAGE
    assert tracker.feed(CLICK_SHARE) == PHASE_SHARING
    assert tracker.feed(FILL_CREATE_PAGE) is None
    assert tracker.phase == PHASE_SHARING


def test_full_sequence_reports_each_phase_exactly_once():
    tracker = OpencodeProgressTracker()
    output = [
        NAVIGATE_GEMINI,
        FILL_RESEARCH_PROMPT,
        WAIT_RESEARCH,
        FILL_CREATE_PAGE,
        CLICK_SHARE,
        CLICK_SHARE,
    ]
    seen = [phase for phase in (tracker.feed(line) for line in output) if phase is not None]
    assert seen == [
        PHASE_OPENING_GEMINI,
        PHASE_SUBMITTING_PROMPT,
        PHASE_RESEARCH,
        PHASE_BUILDING_PAGE,
        PHASE_SHARING,
    ]
