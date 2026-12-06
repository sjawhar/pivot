"""What `pivot run --tui` and `pivot repro --tui` do once the TUI exits in run mode.

Each test runs the command in a subprocess, through ``tui_stub_runner``, which puts a stub app in
place of ``pivot_tui.run.PivotApp``: the command's engine, its socket, its event poller and its
worker are real, and the stub app quits, crashes or raises as the test's ``Stub`` says. Each
command runs in a project of its own with one stage, `slow`, which records its worker's pid,
writes `slow.started`, waits until the test or the stub writes ``tui_stub_runner.RELEASE`` (for
at most ``_STAGE_BOUND_S``), ends with the outcome written there, and in its ``finally`` block,
which a stop by SIGTERM also runs, takes ``_CLEANUP_S`` and then writes `slow.cleaned`. One test
adds a stage `after`, which reads `slow`'s output and writes `after.ran`.

The Ctrl+C ending a test compares with is measured in the same test: the same command without
``--tui``, stopped by SIGINT while `slow` runs. Its ending is what it prints after that SIGINT,
and its exit status. The ending of a ``--tui`` command is what it prints after the stub app's
``run()`` ended; its stdout must equal the other's, and its stderr must end with the other's,
since a warning that the event poller logs while the command stops may come first. Neither
ending holds the warnings loky's resource tracker prints when it exits (``_helper_own_lines``):
that is a process of its own, which shares the command's stderr and can write after the
command's last line, with either ending.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING, NamedTuple

import click
import pytest

from pivot import exceptions
from pivot.cli import errors
from tests import helpers
from tests.cli import tui_stub_runner

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="reads the /proc process table"
)

_RUNNER = pathlib.Path(tui_stub_runner.__file__)

_RUN = ["run", "slow"]
_REPRO = ["repro"]
_TUI = "--tui"
_NO_STAGES = "No stages to run"

# The exit messages the TUI sets after a confirmed quit while one stage runs
_EXIT_MESSAGE = "Run cancelled: 1 running stage(s) stopped."
_FAILED_CANCEL_EXIT_MESSAGE = f"{_EXIT_MESSAGE} The cancel request failed: connection lost."
_ENGINE_ERROR = "the engine failed"
_NOT_STOPPED = "`slow` was not stopped and cleaned up before the command exited:\n"
_RAISED = "the TUI failed"
# Textual's return code for an app that ends on an unhandled exception
_CRASH_RETURN_CODE = 1

_START_S = 120.0  # bounds each wait for a marker or for the stub app's run() to end
_EXIT_S = 120.0  # bounds each wait for a command to exit
_STAGE_BOUND_S = 600  # `slow` waits for its release at most this long
_CLEANUP_S = 2  # `slow`'s cleanup takes this long, as removing a container does
_OUTLAST_S = 7.0  # longer than 5 s: the command waits for its engine with no time limit
_SETTLE_S = 2.0  # lets a command whose TUI exited reach its wait; shorter than 5 s
_APART_S = 0.5  # between two SIGINTs, inside the stop's cleanup

# The project's paths are str globals: Pivot fingerprints a stage's module-level values, and it
# refuses a Path
_PIPELINE = """\
import os
import pathlib
import time

from pivot import Pipeline, stage

MARKERS = {markers!r}
RELEASE = {release!r}
WITH_AFTER = {with_after!r}


def _path(name):
    return pathlib.Path(MARKERS) / name


def _mark(name, text=""):
    staged = _path(name + ".partial")
    staged.write_text(text)
    os.replace(staged, _path(name))


@stage
def slow() -> str:
    start = pathlib.Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
    _mark("slow.pid", f"{{os.getpid()}} {{start}}")
    try:
        _mark("slow.started")
        release = _path(RELEASE)
        deadline = time.monotonic() + {bound_s}
        while not release.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        outcome = release.read_text() if release.exists() else "no release"
        _mark("slow.ended", outcome)
        if outcome != "ok":
            raise RuntimeError(f"slow ended with {{outcome}}")
        return outcome
    finally:
        _mark("slow.cleanup-started")
        time.sleep({cleanup_s})
        _mark("slow.cleaned")


@stage
def after(value: str) -> str:
    _mark("after.ran", value)
    return value


with Pipeline("t") as pipeline:
    done = slow()
    if WITH_AFTER:
        after(done)
"""


class _Trace(NamedTuple):
    """What the stage `slow` had done when its command exited."""

    started: bool
    ended: str | None  # the outcome it ended with on its own ("ok", "fail"), or None
    cleaned: bool  # its cleanup ran to its end


# `slow` stopped while it waited, its cleanup run to its end
_STOPPED = _Trace(started=True, ended=None, cleaned=True)


@dataclasses.dataclass(frozen=True)
class _Ending:
    """What a command printed after a point of its run, on stdout and stderr, and its exit
    status."""

    stdout: str
    stderr: str
    returncode: int


@dataclasses.dataclass(frozen=True)
class _Finished:
    """A command that exited, as the test read it right after the exit."""

    returncode: int
    stdout: bytes
    stderr: bytes
    trace: _Trace
    live_workers: list[int]  # the pid of `slow`'s worker, when it outlived the command
    report: tui_stub_runner.Report | None

    def text(self) -> str:
        return (
            f"exit status {self.returncode}\nstdout:\n{self.stdout.decode(errors='replace')}"
            + f"\nstderr:\n{self.stderr.decode(errors='replace')}"
        )

    def stdout_lines(self) -> list[str]:
        return self.stdout.decode(errors="replace").splitlines()

    def stderr_lines(self) -> list[str]:
        return self.stderr.decode(errors="replace").splitlines()

    def after(self, stdout_offset: int, stderr_offset: int) -> _Ending:
        """What the command printed after it had written ``stdout_offset`` bytes on stdout and
        ``stderr_offset`` bytes on stderr, without the lines of loky's resource tracker."""
        return _Ending(
            stdout=self.stdout[stdout_offset:].decode(errors="replace"),
            stderr=_helper_own_lines(self.stderr[stderr_offset:].decode(errors="replace")),
            returncode=self.returncode,
        )

    def tui_report(self) -> tui_stub_runner.Report:
        assert self.report is not None, f"the stub app wrote no report:\n{self.text()}"
        return self.report

    def after_tui(self) -> _Ending:
        """What the command printed after the stub app's run() ended."""
        report = self.tui_report()
        return self.after(report["stdout_offset"], report["stderr_offset"])


# A warning loky's resource tracker prints when it exits, as Python's warnings module writes it:
# `<path>/loky/backend/resource_tracker.py:<line>: UserWarning: resource_tracker: ...`, then the
# source line it was raised at, indented
_TRACKER_WARNING = re.compile(r"^\S*/loky/backend/resource_tracker\.py:\d+: \w+: ")


def _helper_own_lines(stderr: str) -> str:
    """``stderr`` without the warnings loky's resource tracker printed at its exit, such as
    "There appear to be 1 leaked semlock objects to clean up at shutdown" after a stop killed a
    worker: that process shares the command's stderr, so it can write them after the command's
    last line, and they say nothing of how the command ended. Each warning is its line and the
    indented source line after it."""
    kept = list[str]()
    skip_source = False
    for line in stderr.splitlines(keepends=True):
        if _TRACKER_WARNING.match(line):
            skip_source = True
            continue
        if skip_source and line.startswith("  "):
            continue
        skip_source = False
        kept.append(line)
    return "".join(kept)


def _helper_wait_until(predicate: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _helper_alive(pid: int, start: str) -> bool:
    """Whether ``pid`` is a live process, not a zombie, that started at ``start`` (field 22 of
    /proc/<pid>/stat), so not a later process that reuses the pid."""
    try:
        fields = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return False
    return fields[0] != "Z" and fields[19] == start


@dataclasses.dataclass(frozen=True)
class _Command:
    """A `pivot` command run through the stub runner, its stdout and stderr in files."""

    proc: subprocess.Popen[bytes]
    base: pathlib.Path
    root: pathlib.Path
    markers: pathlib.Path

    def output(self) -> str:
        return "\n".join(
            f"{name}:\n{(self.base / name).read_text(errors='replace')}"
            for name in ("stdout", "stderr")
        )

    def wait_for(self, name: str) -> None:
        """Wait until the marker ``name`` exists, while the command runs."""
        path = self.markers / name
        _helper_wait_until(lambda: path.exists() or self.proc.poll() is not None, _START_S)
        assert path.exists(), f"no marker {name} (exit status {self.proc.poll()}):\n{self.output()}"

    def wait_for_tui_exit(self) -> None:
        """Wait until the stub app's run() has ended: it writes its report then."""
        path = self.base / "report.json"
        _helper_wait_until(lambda: path.exists() or self.proc.poll() is not None, _START_S)
        assert path.exists(), f"the stub app's run() never ended:\n{self.output()}"

    def alive(self) -> bool:
        return self.proc.poll() is None

    def output_sizes(self) -> tuple[int, int]:
        return (self.base / "stdout").stat().st_size, (self.base / "stderr").stat().st_size

    def interrupt(self) -> None:
        self.proc.send_signal(signal.SIGINT)

    def release(self, outcome: str) -> None:
        tui_stub_runner.release(self.markers, outcome)

    def release_poller(self) -> None:
        tui_stub_runner.release_poller(self.markers)

    def trace(self) -> _Trace:
        ended = self.markers / "slow.ended"
        return _Trace(
            started=(self.markers / "slow.started").exists(),
            ended=ended.read_text() if ended.exists() else None,
            cleaned=(self.markers / "slow.cleaned").exists(),
        )

    def workers(self) -> list[tuple[int, str]]:
        """The pid and start time `slow`'s worker recorded, if it ran."""
        path = self.markers / "slow.pid"
        if not path.exists():
            return []
        pid, start = path.read_text().split()
        return [(int(pid), start)]

    def live_workers(self) -> list[int]:
        return [pid for pid, start in self.workers() if _helper_alive(pid, start)]

    def finish(self) -> _Finished:
        """Wait for the command to exit; read the stage's markers and workers first, then the
        output and the stub app's report."""
        try:
            self.proc.wait(timeout=_EXIT_S)
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"the command did not exit within {_EXIT_S:g} s ({self.trace()}, live workers "
                + f"{self.live_workers()}):\n{self.output()}"
            )
        trace = self.trace()
        live_workers = self.live_workers()
        report = self.base / "report.json"
        return _Finished(
            returncode=self.proc.returncode,
            stdout=(self.base / "stdout").read_bytes(),
            stderr=(self.base / "stderr").read_bytes(),
            trace=trace,
            live_workers=live_workers,
            report=tui_stub_runner.read_report(report) if report.exists() else None,
        )

    def kill(self) -> None:
        """SIGKILL the command and `slow`'s worker, each by its own pid, if still alive."""
        if self.proc.poll() is None:
            self.proc.kill()
        for pid in self.live_workers():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        self.proc.wait(timeout=10)


@contextlib.contextmanager
def _helper_command(
    base: pathlib.Path, command: list[str], stub: tui_stub_runner.Stub, *, with_after: bool = False
) -> Iterator[_Command]:
    """Start ``command`` through the stub runner, with ``stub``, in a new project under ``base``,
    and kill whatever of it is left on exit. With ``with_after``, the project also has the stage
    `after`, which reads `slow`'s output and writes `after.ran`."""
    base.mkdir()
    root, home = helpers.git_project(base)
    markers = base / "markers"
    markers.mkdir()
    (root / "pipeline.py").write_text(
        _PIPELINE.format(
            markers=str(markers),
            release=tui_stub_runner.RELEASE,
            with_after=with_after,
            bound_s=_STAGE_BOUND_S,
            cleanup_s=_CLEANUP_S,
        )
    )
    config = base / "stub.json"
    tui_stub_runner.write_config(config, stub, markers=markers, report=base / "report.json")
    with (base / "stdout").open("wb") as stdout, (base / "stderr").open("wb") as stderr:
        proc = subprocess.Popen(
            [sys.executable, str(_RUNNER), str(config), *command],
            cwd=root,
            env=helpers.cli_env(home, PYTHONUNBUFFERED="1"),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
        )
    run = _Command(proc, base, root, markers)
    try:
        yield run
    finally:
        run.kill()


def _helper_ctrl_c_ending(base: pathlib.Path, command: list[str]) -> _Ending:
    """The Ctrl+C ending of ``command``, run without ``--tui`` and stopped by SIGINT while `slow`
    runs: what it prints after the SIGINT, and its exit status."""
    with _helper_command(base, command, tui_stub_runner.Stub()) as plain:
        plain.wait_for("slow.started")
        sizes = plain.output_sizes()
        plain.interrupt()
        done = plain.finish()
    assert done.trace == _STOPPED, f"SIGINT did not stop `slow` without --tui:\n{done.text()}"
    return done.after(*sizes)


def _helper_run_ctrl_c_ending(base: pathlib.Path) -> _Ending:
    return _helper_ctrl_c_ending(base, _RUN)


def _helper_completed(base: pathlib.Path, command: list[str], outcome: str) -> _Finished:
    """``command`` run without ``--tui`` until `slow` ends on its own with ``outcome``."""
    with _helper_command(base, command, tui_stub_runner.Stub()) as plain:
        plain.wait_for("slow.started")
        plain.release(outcome)
        return plain.finish()


def _helper_error_ending(error: BaseException) -> _Ending:
    """The ending of a command that raised ``error``, as Pivot's error handling words it and
    click prints it."""
    shown = io.StringIO()
    failure = click.ClickException(errors.format_unhandled_error(error))
    failure.show(file=shown)
    return _Ending(stdout="", stderr=shown.getvalue(), returncode=failure.exit_code)


def _helper_runtime_error_ending(base: pathlib.Path) -> _Ending:
    return _helper_error_ending(RuntimeError(_RAISED))


def _helper_interrupt(command: _Command, count: int) -> None:
    """Send the command ``count`` SIGINTs, ``_APART_S`` apart."""
    for index in range(count):
        time.sleep(_APART_S if index else 0)
        command.interrupt()


# A person confirms the quit prompt while `slow` runs: the TUI sends `cancel` and exits
_CONFIRMED_QUIT = tui_stub_runner.Stub(
    wait_for="slow.started", request="cancel", exit_message=_EXIT_MESSAGE, quit_requested=True
)

_COMMANDS = [pytest.param(_RUN, id="run"), pytest.param(_REPRO, id="repro")]


@pytest.mark.parametrize(
    ("command", "never_printed"),
    [
        # Only `pivot run` prints "No stages to run" under --tui, after a run with no result
        pytest.param(_RUN, [_NO_STAGES], id="run"),
        pytest.param(_REPRO, list[str](), id="repro"),
    ],
)
def test_confirmed_tui_quit_stops_running_stages_and_waits(
    tmp_path: pathlib.Path, command: list[str], never_printed: list[str]
) -> None:
    """A confirmed quit while `slow` runs, which it does until a release that never comes: the
    command stops `slow`, whose cleanup runs to its end before the command exits, leaves no
    worker, prints the exit message once and, as `pivot run`, never "No stages to run". The
    stub app waits on `slow.started`, sends `cancel` and returns."""
    with _helper_command(tmp_path / "tui", [*command, _TUI], _CONFIRMED_QUIT) as tui:
        done = tui.finish()

    request = done.tui_report()["request"]
    assert request is not None, "the stub app sent no cancel"
    assert request["outcome"] == "accepted", f"{request}\n{done.text()}"
    assert done.trace == _STOPPED, _NOT_STOPPED + done.text()
    assert done.live_workers == [], f"a worker outlived the command:\n{done.text()}"
    assert done.stderr_lines().count(_EXIT_MESSAGE) == 1, done.text()
    assert [line for line in done.stdout_lines() if line in never_printed] == [], done.text()


@pytest.mark.parametrize("command", _COMMANDS)
def test_confirmed_tui_quit_ends_as_ctrl_c_does(tmp_path: pathlib.Path, command: list[str]) -> None:
    """After a confirmed quit, the command prints the exit message and then ends with what the
    same command without --tui prints when SIGINT stops it during the same stage, and with its
    exit status. The stub app waits on `slow.started`, sends `cancel` and returns."""
    plain = _helper_ctrl_c_ending(tmp_path / "plain", command)

    with _helper_command(tmp_path / "tui", [*command, _TUI], _CONFIRMED_QUIT) as tui:
        done = tui.finish()

    ending = done.after_tui()
    assert ending.stdout == plain.stdout, done.text()
    assert ending.stderr.endswith(f"{_EXIT_MESSAGE}\n{plain.stderr}"), (
        f"expected the exit message, then {plain.stderr!r}:\n{done.text()}"
    )
    assert done.stderr_lines().count(_EXIT_MESSAGE) == 1, done.text()
    assert ending.returncode == plain.returncode, done.text()


def test_confirmed_quit_after_the_last_stage_ended_still_ends_as_ctrl_c_does(
    tmp_path: pathlib.Path,
) -> None:
    """A confirmed quit, after which `slow` ends on its own before the TUI exits: the stub app
    waits on `slow.started`, sends `cancel`, lets `slow` end with "ok", and returns only once the
    engine thread posted TuiShutdown, so the run's result is there already. The command still
    prints the exit message and ends as `pivot run slow` stopped by SIGINT ends."""
    plain = _helper_ctrl_c_ending(tmp_path / "plain", _RUN)
    stub = tui_stub_runner.Stub(
        wait_for="slow.started",
        request="cancel",
        release="ok",
        wait_for_shutdown=True,
        exit_message=_EXIT_MESSAGE,
        quit_requested=True,
    )

    with _helper_command(tmp_path / "tui", [*_RUN, _TUI], stub) as tui:
        done = tui.finish()

    assert done.trace == _Trace(started=True, ended="ok", cleaned=True), done.text()
    assert done.tui_report()["shutdown_error"] is None, done.text()
    ending = done.after_tui()
    assert ending.stdout == plain.stdout, done.text()
    assert ending.stderr.endswith(f"{_EXIT_MESSAGE}\n{plain.stderr}"), (
        f"expected the exit message, then {plain.stderr!r}:\n{done.text()}"
    )
    assert done.stderr_lines().count(_EXIT_MESSAGE) == 1, done.text()
    assert ending.returncode == plain.returncode, done.text()


def test_tui_quit_after_a_failed_cancel_still_stops_the_stages(tmp_path: pathlib.Path) -> None:
    """A confirmed quit whose `cancel` fails, so no cancel reaches the engine: the stub app waits
    on `slow.started`, closes its connection, calls `cancel`, which raises, and returns with an
    exit message that names the failure. The command still stops `slow`, leaves no worker,
    prints that message and ends as `pivot repro` stopped by SIGINT ends."""
    plain = _helper_ctrl_c_ending(tmp_path / "plain", _REPRO)
    stub = tui_stub_runner.Stub(
        wait_for="slow.started",
        request="cancel-on-a-closed-connection",
        exit_message=_FAILED_CANCEL_EXIT_MESSAGE,
        quit_requested=True,
    )

    with _helper_command(tmp_path / "tui", [*_REPRO, _TUI], stub) as tui:
        done = tui.finish()

    request = done.tui_report()["request"]
    assert request is not None, "the stub app sent no cancel"
    assert request["outcome"] == "failed", f"the cancel did not fail: {request}"
    assert done.trace == _STOPPED, _NOT_STOPPED + done.text()
    assert done.live_workers == [], f"a worker outlived the command:\n{done.text()}"
    ending = done.after_tui()
    assert ending.stdout == plain.stdout, done.text()
    assert ending.stderr.endswith(f"{_FAILED_CANCEL_EXIT_MESSAGE}\n{plain.stderr}"), (
        f"expected the exit message, then {plain.stderr!r}:\n{done.text()}"
    )
    assert done.stderr_lines().count(_FAILED_CANCEL_EXIT_MESSAGE) == 1, done.text()
    assert ending.returncode == plain.returncode, done.text()


def test_confirmed_quit_reports_an_engine_error_raised_while_stopping(
    tmp_path: pathlib.Path,
) -> None:
    """A confirmed quit, and an engine that raises a PivotError as it stops: the command stops
    `slow`, prints the exit message, then ends with that error, as an engine error ends the
    command. The stub app waits on `slow.started`, sends `cancel` and returns; the engine raises
    once it has left its block and stopped its workers."""
    expected = _helper_error_ending(exceptions.PivotError(_ENGINE_ERROR))
    stub = dataclasses.replace(_CONFIRMED_QUIT, engine_error=_ENGINE_ERROR)

    with _helper_command(tmp_path / "tui", [*_RUN, _TUI], stub) as tui:
        done = tui.finish()

    assert done.trace == _STOPPED, _NOT_STOPPED + done.text()
    assert done.live_workers == [], f"a worker outlived the command:\n{done.text()}"
    ending = done.after_tui()
    assert ending.stdout == expected.stdout, done.text()
    assert ending.stderr.endswith(f"{_EXIT_MESSAGE}\n{expected.stderr}"), (
        f"expected the exit message, then {expected.stderr!r}:\n{done.text()}"
    )
    assert ending.returncode == expected.returncode, done.text()


def test_tui_quit_before_any_stage_runs_cancels_the_run(tmp_path: pathlib.Path) -> None:
    """`q` pressed before the first stage runs, so the TUI exits with no prompt: the stub app
    sets quit_requested with no exit message, sends nothing and returns at once. The command
    cancels the run: no stage runs past the command (`slow` either never started, or was stopped
    and cleaned up, if its worker reached it first), and the command ends as `pivot run slow`
    stopped by SIGINT ends."""
    plain = _helper_ctrl_c_ending(tmp_path / "plain", _RUN)
    stub = tui_stub_runner.Stub(quit_requested=True)

    with _helper_command(tmp_path / "tui", [*_RUN, _TUI], stub) as tui:
        done = tui.finish()

    assert done.trace in (_Trace(started=False, ended=None, cleaned=False), _STOPPED), done.text()
    assert done.live_workers == [], f"a worker outlived the command:\n{done.text()}"
    ending = done.after_tui()
    assert ending.stdout == plain.stdout, done.text()
    assert ending.stderr.endswith(plain.stderr), f"expected {plain.stderr!r}:\n{done.text()}"
    assert ending.returncode == plain.returncode, done.text()
    assert _NO_STAGES not in done.stdout_lines(), done.text()


def test_tui_quit_as_the_engine_ends_reports_the_run(tmp_path: pathlib.Path) -> None:
    """`q` set as the engine ends: the stub app waits on `slow.started`, lets `slow` end with
    "ok", waits until the engine thread posted TuiShutdown, then sets quit_requested with no exit
    message and returns. The run ended before the quit, so the command reports it: `slow`'s
    output, and the exit status of `pivot run slow` without --tui."""
    plain = _helper_completed(tmp_path / "plain", _RUN, "ok")
    stub = tui_stub_runner.Stub(
        wait_for="slow.started", release="ok", wait_for_shutdown=True, quit_requested=True
    )

    with _helper_command(tmp_path / "tui", [*_RUN, _TUI], stub) as tui:
        done = tui.finish()
        output = tui.root / "data" / "t" / "slow.txt"

    assert done.trace == _Trace(started=True, ended="ok", cleaned=True), done.text()
    assert done.tui_report()["shutdown_error"] is None, done.text()
    assert output.read_text() == "ok", done.text()
    assert done.returncode == plain.returncode, f"{done.text()}\nwithout --tui: {plain.text()}"
    assert _NO_STAGES not in done.stdout_lines(), done.text()


def test_tui_exit_after_the_run_ended_reports_the_run(tmp_path: pathlib.Path) -> None:
    """The TUI exits on TuiShutdown, with no quit: the stub app waits on `slow.started`, lets
    `slow` end with "ok", waits until the engine thread posted TuiShutdown and returns. The
    command reports the run: `slow`'s output, and the exit status of `pivot run slow` without
    --tui."""
    plain = _helper_completed(tmp_path / "plain", _RUN, "ok")
    stub = tui_stub_runner.Stub(wait_for="slow.started", release="ok", wait_for_shutdown=True)

    with _helper_command(tmp_path / "tui", [*_RUN, _TUI], stub) as tui:
        done = tui.finish()
        output = tui.root / "data" / "t" / "slow.txt"

    assert done.trace == _Trace(started=True, ended="ok", cleaned=True), done.text()
    assert output.read_text() == "ok", done.text()
    assert done.returncode == plain.returncode, f"{done.text()}\nwithout --tui: {plain.text()}"
    assert _NO_STAGES not in done.stdout_lines(), done.text()


def test_tui_that_ends_on_its_own_waits_for_the_run(tmp_path: pathlib.Path) -> None:
    """A TUI that ends on its own while `slow` runs: the stub app waits on `slow.started` and
    returns 0 with no quit. The command is still waiting ``_OUTLAST_S`` later, longer than 5 s,
    as its wait has no time limit; `slow` then ends with "fail", and the command exits with the
    status of `pivot run slow` without --tui, whose stage failed."""
    plain = _helper_completed(tmp_path / "plain", _RUN, "fail")
    stub = tui_stub_runner.Stub(wait_for="slow.started")

    with _helper_command(tmp_path / "tui", [*_RUN, _TUI], stub) as tui:
        tui.wait_for_tui_exit()
        time.sleep(_OUTLAST_S)
        waited = tui.alive()
        tui.release("fail")
        done = tui.finish()

    assert waited, f"the command exited while `slow` ran:\n{done.text()}"
    assert done.trace == _Trace(started=True, ended="fail", cleaned=True), done.text()
    assert done.returncode == plain.returncode, f"{done.text()}\nwithout --tui: {plain.text()}"
    assert _NO_STAGES not in done.stdout_lines(), done.text()


def test_tui_crash_during_a_run_waits_for_the_run_and_exits_with_its_code(
    tmp_path: pathlib.Path,
) -> None:
    """A TUI that crashes while `slow` runs, in a `pivot repro --tui` of `slow` and of `after`,
    which reads `slow`'s output: the stub app waits on `slow.started` and returns with the return
    code Textual gives an app that died on an unhandled exception. The command is still running
    ``_OUTLAST_S`` later; `slow` then ends with "ok", `after` runs, and the command exits with
    the TUI's return code. `after` tells a command that waited for its run from one that gave
    up on it and only lingers while Python's exit waits for the running stage, since that exit
    lets no new stage start."""
    stub = tui_stub_runner.Stub(wait_for="slow.started", return_code=_CRASH_RETURN_CODE)

    with _helper_command(tmp_path / "tui", [*_REPRO, _TUI], stub, with_after=True) as tui:
        tui.wait_for_tui_exit()
        time.sleep(_OUTLAST_S)
        waited = tui.alive()
        tui.release("ok")
        done = tui.finish()
        after_ran = (tui.markers / "after.ran").exists()

    assert waited, f"the command exited while `slow` ran:\n{done.text()}"
    assert done.trace == _Trace(started=True, ended="ok", cleaned=True), done.text()
    assert after_ran, f"the command exited before its run's last stage ran:\n{done.text()}"
    assert done.returncode == _CRASH_RETURN_CODE, done.text()


def test_engine_error_wins_over_the_tui_return_code(tmp_path: pathlib.Path) -> None:
    """An engine that raises a PivotError as it ends, and a TUI that exits with return code 1
    on the TuiShutdown that carries that error: the stub app waits on `slow.started`, lets `slow`
    end with "ok", waits for TuiShutdown and returns with return code 1. The command ends with
    the engine's error, not with the bare return code."""
    expected = _helper_error_ending(exceptions.PivotError(_ENGINE_ERROR))
    stub = tui_stub_runner.Stub(
        wait_for="slow.started",
        release="ok",
        wait_for_shutdown=True,
        return_code=1,
        engine_error=_ENGINE_ERROR,
    )

    with _helper_command(tmp_path / "tui", [*_RUN, _TUI], stub) as tui:
        done = tui.finish()

    assert done.tui_report()["shutdown_error"] is not None, (
        f"no error in TuiShutdown: {done.text()}"
    )
    ending = done.after_tui()
    assert ending.stdout == expected.stdout, done.text()
    assert ending.stderr.endswith(expected.stderr), f"expected {expected.stderr!r}:\n{done.text()}"
    assert ending.returncode == expected.returncode, done.text()


@pytest.mark.parametrize(
    ("raised", "expected_ending"),
    [
        pytest.param("KeyboardInterrupt", _helper_run_ctrl_c_ending, id="keyboard-interrupt"),
        pytest.param("RuntimeError", _helper_runtime_error_ending, id="runtime-error"),
    ],
)
def test_tui_that_raises_stops_the_engine_and_raises_again(
    tmp_path: pathlib.Path,
    raised: tui_stub_runner.Raised,
    expected_ending: Callable[[pathlib.Path], _Ending],
) -> None:
    """A TUI whose run() raises while `slow` runs (a SIGINT from outside the terminal, or any
    other exception): the stub app waits on `slow.started` and raises. The command stops
    `slow`, whose cleanup runs to its end, leaves no worker, then ends with the exception: as
    `pivot run slow` stopped by SIGINT ends, or with the error Pivot prints for it."""
    expected = expected_ending(tmp_path / "plain")
    stub = tui_stub_runner.Stub(wait_for="slow.started", raises=raised, raise_message=_RAISED)

    with _helper_command(tmp_path / "tui", [*_RUN, _TUI], stub) as tui:
        done = tui.finish()

    assert done.trace == _STOPPED, _NOT_STOPPED + done.text()
    assert done.live_workers == [], f"a worker outlived the command:\n{done.text()}"
    ending = done.after_tui()
    assert ending.stdout == expected.stdout, done.text()
    assert ending.stderr.endswith(expected.stderr), f"expected {expected.stderr!r}:\n{done.text()}"
    assert ending.returncode == expected.returncode, done.text()


@pytest.mark.parametrize(
    ("delay", "count"),
    [
        pytest.param(_SETTLE_S, 1, id="one-sigint"),
        pytest.param(_SETTLE_S, 2, id="two-sigints"),
        pytest.param(_OUTLAST_S, 1, id="one-sigint-after-five-seconds"),
    ],
)
def test_ctrl_c_while_the_command_waits_stops_the_stages_and_ends_as_ctrl_c_does(
    tmp_path: pathlib.Path, delay: float, count: int
) -> None:
    """Ctrl+C after the TUI has left the terminal, while the command waits for the run: the stub
    app waits on `slow.started` and returns 0 with no quit; ``delay`` later (``_SETTLE_S``, or
    ``_OUTLAST_S``, longer than 5 s) the command gets SIGINT, once or twice ``_APART_S`` apart
    (the second lands while `slow` cleans up). The command stops `slow`, whose cleanup runs to
    its end, leaves no worker, and ends as `pivot run slow` stopped by SIGINT ends."""
    plain = _helper_ctrl_c_ending(tmp_path / "plain", _RUN)
    stub = tui_stub_runner.Stub(wait_for="slow.started")

    with _helper_command(tmp_path / "tui", [*_RUN, _TUI], stub) as tui:
        tui.wait_for_tui_exit()
        time.sleep(delay)
        _helper_interrupt(tui, count)
        done = tui.finish()

    assert done.trace == _STOPPED, _NOT_STOPPED + done.text()
    assert done.live_workers == [], f"a worker outlived the command:\n{done.text()}"
    ending = done.after_tui()
    assert ending.stdout == plain.stdout, done.text()
    assert ending.stderr.endswith(plain.stderr), f"expected {plain.stderr!r}:\n{done.text()}"
    assert ending.returncode == plain.returncode, done.text()


def test_ctrl_c_while_the_command_waits_on_the_poller_stops_the_stages(
    tmp_path: pathlib.Path,
) -> None:
    """Ctrl+C while the command waits for its event poller's thread: the stub app holds the
    poller's thread in its first update, waits on `slow.started` and returns 0 with no quit, so
    the command waits on that thread; ``_SETTLE_S`` later the command gets SIGINT, and then the
    hold ends. The command stops `slow`, whose cleanup runs to its end, leaves no worker, and
    ends as `pivot repro` stopped by SIGINT ends."""
    plain = _helper_ctrl_c_ending(tmp_path / "plain", _REPRO)
    stub = tui_stub_runner.Stub(wait_for="slow.started", hold_poller=True)

    with _helper_command(tmp_path / "tui", [*_REPRO, _TUI], stub) as tui:
        tui.wait_for_tui_exit()
        time.sleep(_SETTLE_S)
        tui.interrupt()
        tui.release_poller()
        done = tui.finish()

    assert done.trace == _STOPPED, _NOT_STOPPED + done.text()
    assert done.live_workers == [], f"a worker outlived the command:\n{done.text()}"
    ending = done.after_tui()
    assert ending.stdout == plain.stdout, done.text()
    assert ending.stderr.endswith(plain.stderr), f"expected {plain.stderr!r}:\n{done.text()}"
    assert ending.returncode == plain.returncode, done.text()
