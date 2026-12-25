"""Unit tests for OpencodeSubagent helpers that need no subprocess."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import kestrel.infrastructure.subagents.opencode.adapter as adapter_module
from kestrel.config.settings import OpencodeSettings
from kestrel.infrastructure.subagents.opencode import progress
from kestrel.infrastructure.subagents.opencode.adapter import OpencodeSubagent, _strip_ansi


def make_settings(**overrides) -> OpencodeSettings:
    base = dict(
        OPENCODE_CMD="opencode",
        OPENCODE_ATTACH="",
        RUN_TIMEOUT_MIN="60",
        SYSTEM_PROMPT_FILE="system_prompt.md",
        RUNS_DIR="runs",
        JOB_SEARCH_ETA_MIN="10",
        JOB_SEARCH_ETA_MAX="40",
        ALLOWED_LINK_HOSTS="gemini.google.com,g.co",
    )
    base.update(overrides)
    return OpencodeSettings(_env_file=None, **base)


def write_prompt(root: Path, text: str, name: str = "system_prompt.md") -> None:
    (root / name).write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- #
# _strip_ansi                                                                    #
# --------------------------------------------------------------------------- #
def test_strip_ansi_removes_colour_and_cursor_codes():
    raw = "\x1b[32mINFO\x1b[0m \x1b[1;31merror\x1b[0m \x1b[2Kdone"
    assert _strip_ansi(raw) == "INFO error done"


def test_strip_ansi_leaves_plain_text_untouched():
    assert _strip_ansi("plain [brackets] and $symbols") == "plain [brackets] and $symbols"


# --------------------------------------------------------------------------- #
# info                                                                          #
# --------------------------------------------------------------------------- #
def test_info_uses_configured_eta_minutes_and_static_identity():
    subagent = OpencodeSubagent(
        make_settings(JOB_SEARCH_ETA_MIN="15", JOB_SEARCH_ETA_MAX="45"), project_root=Path(".")
    )
    info = subagent.info
    assert info.name == "opencode"
    assert info.title == "Job search"
    assert "browser job-search worker" in info.description
    assert info.expected_min_seconds == 900
    assert info.expected_max_seconds == 2700


def test_info_invalid_eta_falls_back_to_defaults():
    subagent = OpencodeSubagent(
        make_settings(JOB_SEARCH_ETA_MIN="nope", JOB_SEARCH_ETA_MAX="0"), project_root=Path(".")
    )
    assert subagent.info.expected_min_seconds == 600
    assert subagent.info.expected_max_seconds == 2400


# --------------------------------------------------------------------------- #
# validate                                                                      #
# --------------------------------------------------------------------------- #
def test_validate_reports_missing_prompt_file(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter_module.shutil, "which", lambda name: "/usr/bin/opencode")
    problem = OpencodeSubagent(make_settings(), project_root=tmp_path).validate()
    assert problem == "system_prompt.md is empty. Add your job search prompt."


def test_validate_reports_empty_prompt_file(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter_module.shutil, "which", lambda name: "/usr/bin/opencode")
    write_prompt(tmp_path, " \n\t ")
    problem = OpencodeSubagent(make_settings(), project_root=tmp_path).validate()
    assert problem == "system_prompt.md is empty. Add your job search prompt."


def test_validate_reports_unfilled_placeholders(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter_module.shutil, "which", lambda name: "/usr/bin/opencode")
    write_prompt(tmp_path, "Find [YOUR CITY] jobs in [REMOTE / HYBRID].")
    problem = OpencodeSubagent(make_settings(), project_root=tmp_path).validate()
    assert problem == (
        "system_prompt.md still has placeholders "
        "['[YOUR CITY]', '[REMOTE / HYBRID]']. Fill them in first."
    )


def test_validate_uses_the_configured_prompt_file_name(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter_module.shutil, "which", lambda name: "/usr/bin/opencode")
    write_prompt(tmp_path, "Find [CITY] jobs.", name="my_prompt.md")
    subagent = OpencodeSubagent(make_settings(SYSTEM_PROMPT_FILE="my_prompt.md"), project_root=tmp_path)
    problem = subagent.validate()
    assert problem is not None
    assert problem.startswith("my_prompt.md still has placeholders ['[CITY]']")


def test_validate_reports_missing_opencode_executable(tmp_path, monkeypatch):
    write_prompt(tmp_path, "Find remote python jobs.")
    monkeypatch.setattr(adapter_module.shutil, "which", lambda name: None)
    problem = OpencodeSubagent(make_settings(OPENCODE_CMD="my-opencode"), project_root=tmp_path).validate()
    assert problem == (
        "'my-opencode' was not found on PATH. Install OpenCode, or set "
        "OPENCODE_CMD in .env to its full path."
    )


def test_validate_returns_none_when_everything_is_ready(tmp_path, monkeypatch):
    write_prompt(tmp_path, "Find remote python jobs.")
    monkeypatch.setattr(adapter_module.shutil, "which", lambda name: "/usr/bin/opencode")
    assert OpencodeSubagent(make_settings(), project_root=tmp_path).validate() is None


def test_validate_with_command_override_still_checks_the_prompt(tmp_path):
    write_prompt(tmp_path, "Find [CITY] jobs.")
    subagent = OpencodeSubagent(
        make_settings(), project_root=tmp_path, command_prefix_override=["echo"]
    )
    assert "still has placeholders" in subagent.validate()


# --------------------------------------------------------------------------- #
# command construction                                                          #
# --------------------------------------------------------------------------- #
def test_command_prefix_uses_which_and_adds_run(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_which(name):
        calls.append(name)
        return "/opt/bin/opencode"

    monkeypatch.setattr(adapter_module.shutil, "which", fake_which)
    subagent = OpencodeSubagent(make_settings(OPENCODE_CMD="custom-oc"), project_root=tmp_path)
    assert subagent._command_prefix() == ["/opt/bin/opencode", "run"]
    assert calls == ["custom-oc"]


def test_command_prefix_adds_attach_flag_when_configured(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter_module.shutil, "which", lambda name: "C:/tools/opencode.exe")
    subagent = OpencodeSubagent(
        make_settings(OPENCODE_ATTACH="  http://localhost:4096  "), project_root=tmp_path
    )
    assert subagent._command_prefix() == [
        "C:/tools/opencode.exe", "run", "--attach", "http://localhost:4096",
    ]


def test_command_prefix_returns_none_when_executable_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter_module.shutil, "which", lambda name: None)
    subagent = OpencodeSubagent(make_settings(), project_root=tmp_path)
    assert subagent._command_prefix() is None


def test_command_prefix_override_skips_which(tmp_path, monkeypatch):
    def fail_which(name):
        raise AssertionError("shutil.which should not be called with an override")

    monkeypatch.setattr(adapter_module.shutil, "which", fail_which)
    subagent = OpencodeSubagent(
        make_settings(OPENCODE_CMD="missing-but-ignored"),
        project_root=tmp_path,
        command_prefix_override=["python", "-c", "pass"],
    )
    assert subagent._command_prefix() == ["python", "-c", "pass"]
    assert subagent.validate() == "system_prompt.md is empty. Add your job search prompt."


# --------------------------------------------------------------------------- #
# timeout and run() refusals                                                    #
# --------------------------------------------------------------------------- #
def test_timeout_uses_override_or_settings(tmp_path):
    subagent = OpencodeSubagent(make_settings(RUN_TIMEOUT_MIN="5"), project_root=tmp_path)
    assert subagent._timeout() == 300.0
    overridden = OpencodeSubagent(
        make_settings(RUN_TIMEOUT_MIN="5"), project_root=tmp_path, timeout_seconds_override=1.5
    )
    assert overridden._timeout() == 1.5


async def test_run_returns_error_without_reporting_phases_when_command_is_missing(tmp_path, monkeypatch):
    write_prompt(tmp_path, "Find remote python jobs.")
    monkeypatch.setattr(adapter_module.shutil, "which", lambda name: None)
    phases: list[str] = []
    outcome = await OpencodeSubagent(make_settings(OPENCODE_CMD="my-opencode"), project_root=tmp_path).run(
        "t1", "find jobs", phases.append
    )
    assert outcome.ok is False
    assert "'my-opencode' was not found on PATH" in outcome.error
    assert phases == []
    assert not (tmp_path / "runs").exists()


async def test_run_returns_validation_problem_before_creating_run_files(tmp_path):
    write_prompt(tmp_path, "Find [CITY] jobs.")
    phases: list[str] = []
    subagent = OpencodeSubagent(
        make_settings(),
        project_root=tmp_path,
        command_prefix_override=["python", "-c", "raise SystemExit(9)"],
    )
    outcome = await subagent.run("t1", "find jobs", phases.append)
    assert outcome.ok is False
    assert "still has placeholders ['[CITY]']" in outcome.error
    assert phases == []
    assert not (tmp_path / "runs").exists()


async def test_run_turns_os_error_starting_the_process_into_a_failure_outcome(tmp_path, monkeypatch):
    write_prompt(tmp_path, "Find remote python jobs.")

    async def failing_exec(*args, **kwargs):
        raise OSError("no such executable")

    monkeypatch.setattr(adapter_module.asyncio, "create_subprocess_exec", failing_exec)
    phases: list[str] = []
    subagent = OpencodeSubagent(
        make_settings(), project_root=tmp_path, command_prefix_override=["bogus-binary"]
    )
    outcome = await subagent.run("t1", "find jobs", phases.append)
    assert outcome.ok is False
    assert outcome.error == "Could not start opencode: no such executable"
    assert phases == [progress.PHASE_STARTING]
    assert (tmp_path / "runs" / "t1" / "task.md").exists()
