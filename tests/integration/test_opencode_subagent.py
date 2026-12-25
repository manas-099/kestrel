"""Integration tests: OpencodeSubagent driving real child processes.

The opencode binary is replaced with `python -c <script>`, so the adapter's
real subprocess streaming, log writing, phase tracking, result parsing, timeout
kill and cancellation cleanup all run for real, but offline.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time

import pytest

from kestrel.config.settings import OpencodeSettings
from kestrel.infrastructure.subagents.opencode import progress
from kestrel.infrastructure.subagents.opencode.adapter import OpencodeSubagent
from tests.helpers import wait_until

SUCCESS_SCRIPT = r'''
import pathlib
print("\x1b[32mINFO\x1b[0m browse_navigate https://gemini.google.com/app", flush=True)
print("browse_fill text='You are a job research assistant. Find backend jobs.'", flush=True)
print("browse_wait_for text='Waiting for the research plan'", flush=True)
print("browse_fill text='Create a web page from the research report.'", flush=True)
print("click Share and copy link", flush=True)
run_dir = pathlib.Path("runs") / "run-ok"
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "result.txt").write_text("https://gemini.google.com/share/abc123\n", encoding="utf-8")
print("done", file=__import__("sys").stderr, flush=True)
'''

FALLBACK_LOG_SCRIPT = r'''
print("opened https://gemini.google.com/share/fromlog", flush=True)
print("browse_fill text='Create a web page from the research report.'", flush=True)
print("click Share", flush=True)
'''

ERROR_RESULT_SCRIPT = r'''
import pathlib
run_dir = pathlib.Path("runs") / "run-err"
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "result.txt").write_text("ERROR: gemini limit reached\n", encoding="utf-8")
print("giving up", flush=True)
'''

UNSAFE_LINK_SCRIPT = r'''
import pathlib
run_dir = pathlib.Path("runs") / "run-unsafe"
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "result.txt").write_text("https://evil.example.com/share/phish\n", encoding="utf-8")
print("page: https://evil.example.com/share/phish", flush=True)
'''

LIMIT_LOG_SCRIPT = r'''
print("HTTP 429: rate limit reached for this model", flush=True)
raise SystemExit(3)
'''

CRASH_SCRIPT = r'''
import sys
print("something broke", flush=True)
print("more detail on stderr", file=sys.stderr, flush=True)
raise SystemExit(3)
'''

TIMEOUT_SCRIPT = r'''
import time
print("browse_navigate https://gemini.google.com/app", flush=True)
print("sleeping now", flush=True)
time.sleep(60)
'''

CANCEL_SCRIPT = r'''
import os, pathlib, time
run_dir = pathlib.Path("runs")
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "child.pid").write_text(str(os.getpid()), encoding="utf-8")
print("browse_navigate https://gemini.google.com/app", flush=True)
print("sleeping now", flush=True)
time.sleep(60)
'''


def make_subagent(
    root,
    script_body: str,
    *,
    task_timeout: float = 30.0,
    prompt: str = "Find remote Python jobs for a senior engineer.",
    prompt_file: str = "system_prompt.md",
    runs_dir: str = "runs",
    allowed_hosts: str = "gemini.google.com,g.co,docs.google.com",
) -> OpencodeSubagent:
    (root / prompt_file).write_text(prompt, encoding="utf-8")
    settings = OpencodeSettings(
        _env_file=None,
        OPENCODE_CMD="opencode-not-used-in-tests",
        OPENCODE_ATTACH="",
        RUN_TIMEOUT_MIN="60",
        SYSTEM_PROMPT_FILE=prompt_file,
        RUNS_DIR=runs_dir,
        JOB_SEARCH_ETA_MIN="10",
        JOB_SEARCH_ETA_MAX="40",
        ALLOWED_LINK_HOSTS=allowed_hosts,
    )
    return OpencodeSubagent(
        settings,
        project_root=root,
        command_prefix_override=[sys.executable, "-c", script_body],
        timeout_seconds_override=task_timeout,
    )


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return str(pid) in (result.stdout or "")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# --------------------------------------------------------------------------- #
# happy path                                                                     #
# --------------------------------------------------------------------------- #
async def test_successful_run_streams_phases_writes_task_log_and_returns_the_link(tmp_path):
    subagent = make_subagent(tmp_path, SUCCESS_SCRIPT)
    phases: list[str] = []

    outcome = await subagent.run("run-ok", "find backend jobs in Berlin", phases.append)

    assert outcome.ok is True
    assert outcome.error is None
    assert outcome.result == "Done. Your job search page:\nhttps://gemini.google.com/share/abc123"
    assert phases == [
        progress.PHASE_STARTING,
        progress.PHASE_OPENING_GEMINI,
        progress.PHASE_SUBMITTING_PROMPT,
        progress.PHASE_RESEARCH,
        progress.PHASE_BUILDING_PAGE,
        progress.PHASE_SHARING,
    ]

    run_dir = tmp_path / "runs" / "run-ok"
    assert run_dir.is_dir()
    result_text = (run_dir / "result.txt").read_text(encoding="utf-8")
    assert result_text.strip() == "https://gemini.google.com/share/abc123"

    task_text = (run_dir / "task.md").read_text(encoding="utf-8")
    assert "runs/run-ok/result.txt" in task_text
    assert "RUN_ID" not in task_text
    assert "Find remote Python jobs for a senior engineer." in task_text
    assert "find backend jobs in Berlin" in task_text

    log_text = (run_dir / "opencode.log").read_text(encoding="utf-8")
    assert "\x1b" not in log_text
    assert "INFO browse_navigate https://gemini.google.com/app" in log_text
    assert "browse_wait_for text='Waiting for the research plan'" in log_text
    assert "click Share and copy link" in log_text
    assert "done" in log_text  # stderr is merged into the same log


async def test_link_written_only_to_worker_output_is_found_via_log_fallback(tmp_path):
    subagent = make_subagent(tmp_path, FALLBACK_LOG_SCRIPT)
    phases: list[str] = []

    outcome = await subagent.run("run-fallback", "find jobs", phases.append)

    assert outcome.ok is True
    assert outcome.result == "Done. Your job search page:\nhttps://gemini.google.com/share/fromlog"
    assert phases == [
        progress.PHASE_STARTING,
        progress.PHASE_BUILDING_PAGE,
        progress.PHASE_SHARING,
    ]
    assert not (tmp_path / "runs" / "run-fallback" / "result.txt").exists()
    log_text = (tmp_path / "runs" / "run-fallback" / "opencode.log").read_text(encoding="utf-8")
    assert "opened https://gemini.google.com/share/fromlog" in log_text


# --------------------------------------------------------------------------- #
# failure classification                                                         #
# --------------------------------------------------------------------------- #
async def test_error_written_to_result_file_fails_the_task(tmp_path):
    subagent = make_subagent(tmp_path, ERROR_RESULT_SCRIPT)
    phases: list[str] = []

    outcome = await subagent.run("run-err", "find jobs", phases.append)

    assert outcome.ok is False
    assert outcome.result is None
    assert outcome.error == "ERROR: gemini limit reached.\nLog: runs/run-err/opencode.log"
    assert phases == [progress.PHASE_STARTING]


async def test_unsafe_result_link_is_rejected_and_reported_as_missing_link(tmp_path):
    subagent = make_subagent(tmp_path, UNSAFE_LINK_SCRIPT)

    outcome = await subagent.run("run-unsafe", "find jobs", lambda phase: None)

    assert outcome.ok is False
    assert "no page link was returned" in outcome.error
    assert "https://evil.example.com" not in outcome.error
    assert outcome.error.endswith("Log: runs/run-unsafe/opencode.log")


async def test_usage_limit_in_worker_log_is_classified_as_limit_reached(tmp_path):
    subagent = make_subagent(tmp_path, LIMIT_LOG_SCRIPT)

    outcome = await subagent.run("run-limit", "find jobs", lambda phase: None)

    assert outcome.ok is False
    assert outcome.error == (
        "today's free usage limit looks finished (Gemini or the OpenCode model).\n"
        "Log: runs/run-limit/opencode.log"
    )


async def test_nonzero_exit_without_limit_words_is_reported_as_exit_code(tmp_path):
    subagent = make_subagent(tmp_path, CRASH_SCRIPT)

    outcome = await subagent.run("run-crash", "find jobs", lambda phase: None)

    assert outcome.ok is False
    assert outcome.error == "opencode exited with code 3.\nLog: runs/run-crash/opencode.log"
    log_text = (tmp_path / "runs" / "run-crash" / "opencode.log").read_text(encoding="utf-8")
    assert "something broke" in log_text
    assert "more detail on stderr" in log_text


async def test_allowed_hosts_override_controls_which_result_links_are_accepted(tmp_path):
    # The worker returns the default gemini host, which is NOT in this custom allow-list.
    subagent = make_subagent(
        tmp_path,
        SUCCESS_SCRIPT.replace("abc123", "abc123"),
        allowed_hosts="docs.google.com",
    )
    phases: list[str] = []

    outcome = await subagent.run("run-ok", "find jobs", phases.append)

    assert outcome.ok is False
    assert "no page link was returned" in outcome.error
    # The run itself still completed and reported every phase.
    assert progress.PHASE_SHARING in phases
    assert (tmp_path / "runs" / "run-ok" / "result.txt").exists()


# --------------------------------------------------------------------------- #
# timeout                                                                        #
# --------------------------------------------------------------------------- #
async def test_timeout_kills_the_worker_and_reports_failure(tmp_path):
    subagent = make_subagent(tmp_path, TIMEOUT_SCRIPT, task_timeout=1.0)
    phases: list[str] = []

    started = time.monotonic()
    outcome = await asyncio.wait_for(
        subagent.run("run-timeout", "find jobs", phases.append), timeout=20
    )
    elapsed = time.monotonic() - started

    assert outcome.ok is False
    assert outcome.error == (
        "the run took too long and was stopped.\n"
        "Log: runs/run-timeout/opencode.log"
    )
    assert elapsed < 15, f"timeout cleanup took {elapsed:.1f}s"
    assert phases == [progress.PHASE_STARTING, progress.PHASE_OPENING_GEMINI]
    log_text = (tmp_path / "runs" / "run-timeout" / "opencode.log").read_text(encoding="utf-8")
    assert "sleeping now" in log_text


# --------------------------------------------------------------------------- #
# cancellation                                                                   #
# --------------------------------------------------------------------------- #
async def test_cancelling_the_task_kills_the_worker_process_tree(tmp_path):
    subagent = make_subagent(tmp_path, CANCEL_SCRIPT, task_timeout=120.0)
    phases: list[str] = []
    run_task = asyncio.create_task(
        subagent.run("run-cancel", "find jobs", phases.append),
        name="test-opencode-cancel",
    )
    try:
        await wait_until(lambda: progress.PHASE_OPENING_GEMINI in phases, timeout=15)
        pid_file = tmp_path / "runs" / "child.pid"
        await wait_until(
            lambda: pid_file.exists() and pid_file.read_text(encoding="utf-8").strip().isdigit(),
            timeout=5,
        )
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _pid_alive(pid) is True

        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run_task, timeout=20)

        await wait_until(lambda: not _pid_alive(pid), timeout=15)
    finally:
        if not run_task.done():
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)


# --------------------------------------------------------------------------- #
# configuration                                                                    #
# --------------------------------------------------------------------------- #
async def test_custom_prompt_file_and_absolute_runs_dir_are_used(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    external_runs = tmp_path / "external_runs"
    runs_posix = external_runs.as_posix()
    script = f'''
import pathlib
run_dir = pathlib.Path({runs_posix!r}) / "run-abs"
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "result.txt").write_text("https://g.co/kgs/abs\\n", encoding="utf-8")
print("ok", flush=True)
'''
    subagent = make_subagent(
        project,
        script,
        prompt="Custom data-science prompt.",
        prompt_file="job_prompt.md",
        runs_dir=str(external_runs),
    )
    phases: list[str] = []

    outcome = await subagent.run("run-abs", "find data roles", phases.append)

    assert outcome.ok is True
    assert outcome.result == "Done. Your job search page:\nhttps://g.co/kgs/abs"
    assert phases == [progress.PHASE_STARTING]
    assert (external_runs / "run-abs" / "task.md").exists()
    assert (external_runs / "run-abs" / "opencode.log").exists()
    assert not (project / "runs").exists()
    task_text = (external_runs / "run-abs" / "task.md").read_text(encoding="utf-8")
    assert "Custom data-science prompt." in task_text
    assert "find data roles" in task_text
