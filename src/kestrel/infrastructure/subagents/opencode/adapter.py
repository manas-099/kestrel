"""OpencodeSubagent: runs the job search through `opencode run`.

This is the same subprocess flow as the original bot (task.md -> opencode run
-> runs/<id>/opencode.log + result.txt), wrapped as a SubagentPort:

  * streams opencode output to the terminal log and runs/<id>/opencode.log
  * maps output lines to live progress phases (OpencodeProgressTracker)
  * enforces RUN_TIMEOUT_MIN and kills the whole process tree on timeout
  * kills the process tree cleanly when the task is cancelled by the supervisor
  * parses result.txt (or the log fallback) into a link or a failure reason
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import signal
import time
from pathlib import Path
from typing import Sequence

from kestrel.config.settings import PROJECT_ROOT, OpencodeSettings
from kestrel.domain.ports import ProgressCallback, SubagentInfo, SubagentOutcome, SubagentPort
from kestrel.infrastructure.subagents.opencode.progress import (
    PHASE_STARTING,
    OpencodeProgressTracker,
)
from kestrel.infrastructure.subagents.opencode.result import (
    classify_failure,
    find_link,
    read_text,
)
from kestrel.infrastructure.subagents.opencode.task_template import (
    find_placeholders,
    render_task,
)

logger = logging.getLogger("kestrel.subagent.opencode")

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


async def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    """Stop the subprocess and every child it started.

    On Windows a plain kill leaves child processes running, so taskkill /T is
    used; on POSIX the whole process group is killed. Mirrors the original bot.
    """
    if proc.returncode is not None:
        return
    try:
        if os.name == "nt":
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/F", "/T", "/PID", str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.kill()
    except Exception as exc:  # already gone, or no permission
        logger.debug("kill note: %s", exc)
    try:
        await asyncio.wait_for(proc.wait(), 10)
    except asyncio.TimeoutError:
        logger.warning("opencode did not exit after being killed (pid %s)", proc.pid)


class OpencodeSubagent(SubagentPort):
    def __init__(
        self,
        settings: OpencodeSettings,
        *,
        project_root: Path | None = None,
        command_prefix_override: Sequence[str] | None = None,
        timeout_seconds_override: float | None = None,
    ):
        self._settings = settings
        self._project_root = Path(project_root) if project_root else PROJECT_ROOT
        self._command_override = list(command_prefix_override) if command_prefix_override else None
        self._timeout_override = timeout_seconds_override

    # ------------------------------------------------------------------ SubagentPort
    @property
    def info(self) -> SubagentInfo:
        return SubagentInfo(
            name="opencode",
            title="Job search",
            description=(
                "Runs the browser job-search worker (opencode driving Gemini Deep Research) "
                "and returns a link to a shared web page with matching job openings."
            ),
            expected_min_seconds=self._settings.eta_min_seconds,
            expected_max_seconds=self._settings.eta_max_seconds,
        )

    def validate(self) -> str | None:
        prompt_file = self._settings.SYSTEM_PROMPT_FILE
        prompt = read_text(self._prompt_path()).strip()
        if not prompt:
            return f"{prompt_file} is empty. Add your job search prompt."
        left = find_placeholders(prompt)
        if left:
            return f"{prompt_file} still has placeholders {left}. Fill them in first."
        if self._command_prefix() is None:
            return (
                f"'{self._settings.OPENCODE_CMD}' was not found on PATH. "
                "Install OpenCode, or set OPENCODE_CMD in .env to its full path."
            )
        return None

    async def run(self, task_id: str, request: str, report: ProgressCallback) -> SubagentOutcome:
        prefix = self._command_prefix()
        if prefix is None:
            return SubagentOutcome(
                ok=False,
                error=(
                    f"'{self._settings.OPENCODE_CMD}' was not found on PATH. "
                    "Install OpenCode, or set OPENCODE_CMD in .env to its full path."
                ),
            )
        problem = self.validate()
        if problem:
            return SubagentOutcome(ok=False, error=problem)

        prompt = read_text(self._prompt_path()).strip()
        run_dir = self._runs_dir() / task_id
        run_dir.mkdir(parents=True, exist_ok=True)
        task_path = run_dir / "task.md"
        task_path.write_text(render_task(task_id, prompt, request), encoding="utf-8")

        log_path = run_dir / "opencode.log"
        rel_log = self._display_path(log_path)
        rel_task = self._display_path(task_path)
        cmd = [*prefix, f"Read {rel_task} and follow it exactly."]

        tracker = OpencodeProgressTracker()
        report(PHASE_STARTING)
        timeout = self._timeout()
        logger.info("[task %s] launching: %s", task_id, " ".join(cmd))

        try:
            exit_code, timed_out = await self._run_process(
                cmd, log_path, tracker, report, timeout, task_id
            )
        except OSError as exc:
            logger.error("[task %s] could not start opencode: %s", task_id, exc)
            return SubagentOutcome(ok=False, error=f"Could not start opencode: {exc}")

        link, result_error = find_link(
            run_dir / "result.txt",
            log_path,
            self._settings.allowed_hosts,
            allow_log_fallback=not timed_out,
        )
        if link:
            logger.info("[task %s] job search OK: %s", task_id, link)
            return SubagentOutcome(ok=True, result=f"Done. Your job search page:\n{link}")

        reason = classify_failure(
            result_error=result_error,
            timed_out=timed_out,
            exit_code=exit_code,
            log_tail=read_text(log_path),
        )
        logger.error("[task %s] job search failed: %s", task_id, reason)
        return SubagentOutcome(ok=False, error=f"{reason}.\nLog: {rel_log}")

    # ------------------------------------------------------------------ internals
    def _prompt_path(self) -> Path:
        return self._project_root / self._settings.SYSTEM_PROMPT_FILE

    def _runs_dir(self) -> Path:
        runs = Path(self._settings.RUNS_DIR)
        return runs if runs.is_absolute() else self._project_root / runs

    def _display_path(self, path: Path) -> str:
        try:
            return path.relative_to(self._project_root).as_posix()
        except ValueError:
            return str(path)

    def _timeout(self) -> float:
        if self._timeout_override is not None:
            return float(self._timeout_override)
        return float(self._settings.timeout_seconds)

    def _command_prefix(self) -> list[str] | None:
        if self._command_override is not None:
            return list(self._command_override)
        executable = shutil.which(self._settings.OPENCODE_CMD)
        if not executable:
            return None
        command = [executable, "run"]
        attach = self._settings.OPENCODE_ATTACH.strip()
        if attach:
            command += ["--attach", attach]
        return command

    async def _run_process(
        self,
        cmd: list[str],
        log_path: Path,
        tracker: OpencodeProgressTracker,
        report: ProgressCallback,
        timeout: float,
        task_id: str,
    ) -> tuple[int | None, bool]:
        started = time.monotonic()
        with open(log_path, "w", encoding="utf-8") as log_file:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self._project_root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                limit=2**20,
                start_new_session=(os.name != "nt"),
            )
            logger.info("[task %s] opencode started (pid %s)", task_id, proc.pid)

            async def pump() -> None:
                while True:
                    try:
                        raw = await proc.stdout.readline()
                    except ValueError:
                        logger.warning(
                            "[task %s] skipped an over-long opencode output line", task_id
                        )
                        continue
                    if not raw:
                        break
                    line = _strip_ansi(raw.decode("utf-8", "replace")).rstrip()
                    log_file.write(line + "\n")
                    log_file.flush()
                    if line.strip():
                        logger.info("[opencode %s] %s", task_id, line[:300])
                        new_phase = tracker.feed(line)
                        if new_phase:
                            report(new_phase)

            async def heartbeat() -> None:
                while True:
                    await asyncio.sleep(60)
                    logger.info(
                        "[task %s] still running... %d min elapsed",
                        task_id, (time.monotonic() - started) // 60,
                    )

            pump_task = asyncio.create_task(pump())
            beat = asyncio.create_task(heartbeat())
            timed_out = False
            try:
                await asyncio.wait_for(proc.wait(), timeout)
            except asyncio.TimeoutError:
                timed_out = True
                logger.error(
                    "[task %s] timeout after %d min, stopping opencode", task_id, timeout // 60
                )
                await _kill_tree(proc)
            except asyncio.CancelledError:
                logger.info("[task %s] cancellation requested, stopping opencode", task_id)
                await _kill_tree(proc)
                pump_task.cancel()
                await asyncio.gather(pump_task, return_exceptions=True)
                raise
            finally:
                beat.cancel()
                await asyncio.gather(beat, return_exceptions=True)

            try:  # child processes can keep the pipe open, so do not wait forever
                await asyncio.wait_for(pump_task, 10)
            except asyncio.TimeoutError:
                pump_task.cancel()
                await asyncio.gather(pump_task, return_exceptions=True)
                logger.warning(
                    "[task %s] output pipe still open 10s after exit; moving on", task_id
                )
            return proc.returncode, timed_out
