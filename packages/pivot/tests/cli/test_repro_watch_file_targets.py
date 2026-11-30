"""`pivot repro --watch <dir>/pipeline.py` and stages added to the named file.

A watch session given a pipeline.py target runs what that file holds at each reload: a stage
added to it while the session runs runs too, as `pivot repro --watch` in that file's directory
runs it after the same edit.
"""

from __future__ import annotations

import json
import queue
import signal
import subprocess
import threading
import time
import typing

import pytest

from tests import helpers

if typing.TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

_ROOT = """\
from pivot import Pipeline, stage


@stage
def total() -> str:
    return "root"
{added}

with Pipeline("root") as pipeline:
    total()
{call}"""

_EXTRA = """\
from pivot import Pipeline, stage


@stage
def only() -> str:
    return "only"
{added}

with Pipeline("extra") as pipeline:
    only()
{call}"""

_ADDED = '\n\n@stage\ndef added() -> str:\n    return "added"\n'
_ADDED_CALL = "    added()\n"


def _start_watch(
    project: pathlib.Path, target: str
) -> tuple[subprocess.Popen[str], queue.Queue[str]]:
    process = subprocess.Popen(
        [helpers.PIVOT, "repro", "--watch", "--jsonl", "--debounce", "50", target],
        cwd=project,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    messages = queue.Queue[str]()

    def read(stream: typing.TextIO) -> None:
        for line in stream:
            messages.put(line)

    assert process.stdout is not None and process.stderr is not None
    threading.Thread(target=read, args=(process.stdout,), daemon=True).start()
    threading.Thread(target=read, args=(process.stderr,), daemon=True).start()
    return process, messages


def _events_until(
    process: subprocess.Popen[str],
    messages: queue.Queue[str],
    predicate: Callable[[dict[str, typing.Any]], bool],
) -> list[dict[str, typing.Any]]:
    """Every JSON event the session printed, up to and including the first that matches."""
    deadline = time.monotonic() + 30
    seen = list[str]()
    events = list[dict[str, typing.Any]]()
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(f"watch exited {process.returncode}: {''.join(seen)}")
        try:
            line = messages.get(timeout=0.1)
        except queue.Empty:
            continue
        seen.append(line)
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        typed = typing.cast("dict[str, typing.Any]", event)
        events.append(typed)
        if predicate(typed):
            return events
    pytest.fail(f"timed out waiting for event: {''.join(seen)}")


def _is_idle(event: dict[str, typing.Any]) -> bool:
    """A watch session reports the end of each run as the engine going idle."""
    return event.get("type") == "engine_state_changed" and event.get("state") == "idle"


@pytest.mark.parametrize(
    ("target", "file", "added_stage"),
    [
        pytest.param("pipeline.py", "pipeline.py", "root/added", id="discovered"),
        pytest.param("extra/pipeline.py", "extra/pipeline.py", "extra/added", id="extra"),
    ],
)
def test_watch_of_a_pipeline_file_target_runs_a_stage_added_to_that_file(
    tmp_path: pathlib.Path, target: str, file: str, added_stage: str
) -> None:
    """`pivot repro --watch <file>` runs the stages <file> defines after each reload, as
    `pivot repro --watch` in its directory does, a stage the edit added included."""
    project = tmp_path / "project"
    (project / "extra").mkdir(parents=True)
    (project / ".git").mkdir()
    (project / ".pivot").mkdir()
    (project / "pipeline.py").write_text(_ROOT.format(added="", call=""))
    (project / "extra" / "pipeline.py").write_text(_EXTRA.format(added="", call=""))
    template = _ROOT if file == "pipeline.py" else _EXTRA
    process, messages = _start_watch(project, target)
    try:
        _events_until(process, messages, _is_idle)
        (project / file).write_text(template.format(added=_ADDED, call=_ADDED_CALL))
        rerun = _events_until(
            process,
            messages,
            lambda event: event.get("type") == "pipeline_reloaded" and event.get("error") is None,
        )
        rerun += _events_until(process, messages, _is_idle)

        completed = {
            event["stage"]: event.get("status")
            for event in rerun
            if event.get("type") == "stage_complete"
        }
        assert completed.get(added_stage) == "ran", rerun
        assert (project / "data" / added_stage).with_suffix(".txt").read_text() == "added"
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
