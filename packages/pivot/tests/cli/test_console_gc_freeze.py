from __future__ import annotations

import gc
import json
import queue
import signal
import subprocess
import sys
import threading
import typing

import pytest

from conftest import isolated_pivot_dir
from pivot import cli
from tests import helpers

if typing.TYPE_CHECKING:
    import pathlib

    import click.testing

# Runs `pivot repro --watch --jsonl` in the working directory as the `pivot` console script does,
# and appends one JSON line to the file argv[1] for each `gc.freeze` or `gc.unfreeze` call, each
# import of the project's pipeline.py (through `probe_load`) and the end of the command, the last
# two after collecting. One collection can leave garbage that the next one frees, so it collects
# until a collection finds nothing, at most ten times. The worker processes import this file as
# `__mp_main__` (multiprocessing's spawn), so only the console process runs the command and has
# `probe_load`.
_CONSOLE = r"""
import gc
import json
import os
import pathlib
import sys
import weakref

from pivot import cli

if __name__ == "__main__":
    log_path = sys.argv[1]
    root = pathlib.Path.cwd().resolve()
    stages = []
    freeze, unfreeze = gc.freeze, gc.unfreeze

    def record(call, **fields):
        fields.update(call=call, pid=os.getpid(), count=gc.get_freeze_count())
        with open(log_path, "a") as log:
            log.write(json.dumps(fields) + "\n")

    def user_modules():
        files = [getattr(module, "__file__", None) for module in list(sys.modules.values())]
        return sorted(
            file
            for file in files
            if isinstance(file, str) and pathlib.Path(file).resolve().is_relative_to(root)
        )

    def logged_freeze():
        freeze()
        record("freeze", user_modules=user_modules())

    def logged_unfreeze():
        unfreeze()
        record("unfreeze")

    def alive():
        for _ in range(10):
            if not gc.collect():
                break
        return [ref() is not None for ref in stages]

    def probe_load(stage, collecting):
        record("load", collecting=collecting, alive=alive())
        stages.append(weakref.ref(stage))

    gc.freeze, gc.unfreeze = logged_freeze, logged_unfreeze
    sys.argv = ["pivot", "repro", "--watch", "--jsonl", "--debounce", "50"]
    status = None
    try:
        cli._console_main()
    except SystemExit as stop:
        status = stop.code
    record("exit", alive=alive())
    sys.exit(status)
"""

# The project's pipeline.py; SUFFIX changes the stage's code, so each edit reloads and reruns it.
# In the console process it hands its stage to `probe_load` with whether the collector runs while
# it is imported, then calls the CLI nested inside the session: the call looks up `list` and
# stops at the group's own option check, before it changes the session's logging or state.
_PIPELINE = """\
import gc
import sys

import click

from pivot import Pipeline, cli, stage


@stage
def process(value: str) -> str:
    return value.upper() + SUFFIX


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt", t=str))

probe_load = getattr(sys.modules["__main__"], "probe_load", None)
if probe_load is not None:
    probe_load(process, gc.isenabled())
    try:
        cli.cli.main(args=["--quiet", "--verbose", "list"], standalone_mode=False)
    except click.UsageError:
        pass
"""


class _ConsoleSession:
    """`_CONSOLE` running in a project, and the JSON lines it printed."""

    log: pathlib.Path
    process: subprocess.Popen[str]
    lines: queue.Queue[str | None]
    stderr: list[str]

    def __init__(self, root: pathlib.Path, home: pathlib.Path, console: pathlib.Path) -> None:
        self.log = console.parent / "console.jsonl"
        self.process = subprocess.Popen(
            [sys.executable, str(console), str(self.log)],
            cwd=root,
            env=helpers.cli_env(home),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.lines = queue.Queue[str | None]()
        self.stderr = list[str]()
        assert self.process.stdout is not None and self.process.stderr is not None
        threading.Thread(target=self._read, args=(self.process.stdout,), daemon=True).start()
        threading.Thread(target=self._collect, args=(self.process.stderr,), daemon=True).start()

    def _read(self, stream: typing.TextIO) -> None:
        for line in stream:
            self.lines.put(line)
        self.lines.put(None)

    def _collect(self, stream: typing.TextIO) -> None:
        for line in stream:
            self.stderr.append(line)

    def next_stage_status(self) -> str:
        """The status of the next `stage_complete` event."""
        while True:
            try:
                line = self.lines.get(timeout=120)
            except queue.Empty:
                pytest.fail(f"no output in 120 s: {''.join(self.stderr)}")
            if line is None:
                pytest.fail(f"watch exited {self.process.wait()}: {''.join(self.stderr)}")
            try:
                event: object = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                typed = typing.cast("dict[str, object]", event)
                if typed.get("type") == "stage_complete":
                    return str(typed["status"])

    def stop(self) -> int:
        """Stop the session with Ctrl-C and return its exit code."""
        self.process.send_signal(signal.SIGINT)
        return self.process.wait(timeout=60)

    def kill(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()

    def records(self) -> list[dict[str, typing.Any]]:
        """The lines `_CONSOLE` wrote in the console process, in order."""
        records = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [record for record in records if record["pid"] == self.process.pid]


def test_a_watch_session_freezes_only_its_start_and_its_reloads_free_old_pipelines(
    tmp_path: pathlib.Path,
) -> None:
    """The console process freezes twice, both before any module of the project is imported,
    and never during a reload or a run, nor for a CLI call nested in the session. The collector
    runs while each load of pipeline.py imports, so a pipeline that a reload replaced is
    collected, and once the session ends every pipeline but the last loaded is."""
    home = tmp_path / "home"
    root = tmp_path / "project"
    root.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("first\n")
    (root / "pipeline.py").write_text(_PIPELINE.replace("SUFFIX", repr("0")))
    console = tmp_path / "bin" / "pivot"
    console.parent.mkdir()
    console.write_text(_CONSOLE)

    session = _ConsoleSession(root, home, console)
    try:
        statuses = [session.next_stage_status()]
        for suffix in ("1", "2", "3"):
            pipeline = _PIPELINE.replace("SUFFIX", repr(suffix))
            helpers.publish_file(root / "pipeline.py", pipeline, staging=tmp_path)
            statuses.append(session.next_stage_status())
        returncode = session.stop()
    finally:
        session.kill()

    records = session.records()
    loads = [record for record in records if record["call"] == "load"]
    ends = [record["alive"] for record in records if record["call"] == "exit"]
    observed = {
        "exit code": returncode,
        "stage statuses": statuses,
        "calls": [record["call"] for record in records],
        "project modules at each freeze": [
            record["user_modules"] for record in records if record["call"] == "freeze"
        ],
        "collector on at each load": [record["collecting"] for record in loads],
        "first reload's pipeline alive at the last load": loads[-1]["alive"][1],
        "replaced pipelines alive at exit": [alive[:-1] for alive in ends],
    }
    assert observed == {
        "exit code": 0,
        "stage statuses": ["ran", "ran", "ran", "ran"],
        "calls": ["freeze", "freeze", "load", "load", "load", "load", "exit"],
        "project modules at each freeze": [[], []],
        "collector on at each load": [True, True, True, True],
        "first reload's pipeline alive at the last load": False,
        "replaced pipelines alive at exit": [[False, False, False]],
    }, (records, "".join(session.stderr))


def test_embedded_invocations_freeze_nothing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An embedder's process keeps everything collectable: neither a command run through Click's
    test runner nor one run through `pivot.cli.main()` freezes an object for the collector."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "input.txt").write_text("first\n")
        (root / "pipeline.py").write_text(_PIPELINE.replace("SUFFIX", repr("0")))
        before = gc.get_freeze_count()

        result = runner.invoke(cli.cli, ["status"])
        after_runner = gc.get_freeze_count()
        monkeypatch.setattr(sys, "argv", ["pivot", "status"])
        with pytest.raises(SystemExit) as exited:
            cli.main()
        after_main = gc.get_freeze_count()

    assert (result.exit_code, exited.value.code) == (0, 0), result.output
    assert (after_runner, after_main) == (before, before)
