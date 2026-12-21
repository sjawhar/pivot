"""pivot-tui 0.12.8, the release published from commit 788a999d, against this engine.

A pivot-tui release keeps working with the pivot releases after it: the engine may add events,
fields and states, and removes or renames none that the TUI reads. These tests install
pivot-tui 0.12.8 from PyPI into a directory of its own, put it ahead of the workspace's
pivot-tui on ``PYTHONPATH``, and run ``pivot repro --tui`` with it: the command's own engine, RPC
server and wiring, and the release's own RPC client, event poller and app, which runs headless.
Probes in the command's process read what the release's poller received and what its app
shows, without changing how either handles an event. Each run settles a stage ahead of its
start while both workers are busy, and makes the engine give one of the event orders that
settling ahead added. Installing from PyPI needs uv and the registry, so the tests run only in
CI, which names uv's executable in ``PIVOT_TEST_UV``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from pivot.engine.types import StageExecutionState
from pivot.types import StageStatus
from tests import helpers

if TYPE_CHECKING:
    import pathlib

pytestmark = pytest.mark.skipif(
    not os.environ.get("CI"), reason="installs pivot-tui 0.12.8 from PyPI; runs in CI"
)

# The wheel PyPI holds for pivot-tui 0.12.8. Its pivot_tui package is the one commit 788a999d
# holds, file for file.
_RELEASED_TUI = (
    "pivot-tui==0.12.8"
    " --hash=sha256:be3e2ae826965ff2bcaaa21000c45908031f72e76841df0948e6b29f9f81d428"
)

_FIRST = "tui/first"
_OTHER = "tui/other"
_LATE = "tui/late"
_EXTRA = "tui/extra"

# Bounds the probe's command: each of its waits ends after 120 s, and its stages after 300 s
_PROBE_S = 600

# Each stage but late waits for its marker file, so the probe decides when it ends: first fails
# where its marker reads "fail".
_PIPELINE = """\
import pathlib
import time

from pivot import Pipeline, stage

MARKERS = {markers!r}


def _helper_marker(name: str) -> str:
    path = pathlib.Path(MARKERS) / name
    deadline = time.monotonic() + 300
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(str(path))
        time.sleep(0.05)
    return path.read_text()


@stage
def first() -> str:
    if _helper_marker("first") == "fail":
        raise RuntimeError("first fails as the test asked")
    return "first"


@stage
def other() -> str:
    _helper_marker("other")
    return "other"


@stage
def late() -> str:
    return "late"


@stage
def extra() -> str:
    _helper_marker("extra")
    return "extra"


with Pipeline("tui") as pipeline:
    first()
    other()
    late()
    extra()
"""

# Runs `pivot repro --tui` in its own process with the released pivot-tui first on sys.path.
# Before the run it takes WRITE on late's one output, as another process writing it would, so
# late's settle waits for it; in the cancel scenario it holds late's settle before it decides
# instead, where the run's stop does not end the wait. Its probes record what the released
# poller received, and what the released app shows when it handles a marker update posted after
# the events the scenario waits for; the app runs headless. Spawned workers import this script as
# __mp_main__, so only __main__ acts.
_PROBE = """\
import importlib.metadata
import json
import logging
import pathlib
import sys
import threading
import time

import pivot_tui
import pivot_tui.event_poller
import pivot_tui.run
import textual.app
from pivot import cli, types
from pivot.engine import agent_rpc
from pivot.engine import engine as engine_mod
from pivot.engine.types import StageExecutionState
from pivot.executor import settle
from pivot.storage import artifact_lock
from pivot_tui.widgets import stage_list

WAIT_S = 120.0
SNAPSHOT = {"type": "snapshot"}


def write_whole(path, text):
    staged = path.with_name(f".{path.name}.partial")
    staged.write_text(text)
    staged.replace(path)


def snapshot(app):
    return {
        "title": str(app.title),
        "stages": {name: [info.status.value, info.reason] for name, info in app._stages.items()},
        "rows": [str(row.visual) for row in app.query(stage_list.StageRow)],
    }


def main():
    config = json.loads(pathlib.Path(sys.argv[1]).read_text())
    markers = pathlib.Path(config["markers"])
    first, other, late, extra = config["first"], config["other"], config["late"], config["extra"]
    evidence = {"steps": [], "errors": [], "records": [], "snapshot": None}
    received = []
    apps = []
    changed = threading.Condition()
    late_waiting = threading.Event()
    late_gate = threading.Event()
    cancel_taken = threading.Event()
    snapshot_taken = threading.Event()
    ended = threading.Event()

    def note_change():
        with changed:
            changed.notify_all()

    class Kept(logging.Handler):
        def emit(self, record):
            evidence["records"].append(f"{record.levelname} {record.name}: {record.getMessage()}")

    tui_logger = logging.getLogger("pivot_tui")
    tui_logger.setLevel(logging.WARNING)
    tui_logger.addHandler(Kept(logging.WARNING))

    late_key = types.identity_key(types.ArtifactIdentity(late, None))
    holder = artifact_lock.LocalFlockLockService(pathlib.Path(".pivot", "locks")).acquire_many(
        [artifact_lock.LockRequest(key=late_key, mode=artifact_lock.LockMode.WRITE)]
    )

    real_settle = settle.settle_stage

    def observed_settle(stage_name, *args, **kwargs):
        told = kwargs.get("on_lock_status")
        if stage_name == late and config["scenario"] == "cancel":
            # Held where no stop of the run ends the wait, so the settle goes on after a cancel
            late_waiting.set()
            note_change()
            late_gate.wait(WAIT_S)
        elif stage_name == late and told is not None:

            def on_lock_status(key, mode, elapsed):
                told(key, mode, elapsed)
                late_waiting.set()
                note_change()

            kwargs["on_lock_status"] = on_lock_status
        return real_settle(stage_name, *args, **kwargs)

    settle.settle_stage = observed_settle

    real_cancel = engine_mod.Engine._handle_cancel_requested

    async def observed_cancel(self):
        await real_cancel(self)
        cancel_taken.set()
        note_change()

    engine_mod.Engine._handle_cancel_requested = observed_cancel

    real_process = pivot_tui.event_poller.EventPoller._process_batch

    def observed_process(self, batch):
        real_process(self, batch)
        with changed:
            received.extend(batch["events"])
            changed.notify_all()

    pivot_tui.event_poller.EventPoller._process_batch = observed_process

    app_class = pivot_tui.run.PivotApp
    real_init = app_class.__init__
    real_update = app_class.on_tui_update

    def recording_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        apps.append(self)

    def observed_update(self, event):
        if event.msg is SNAPSHOT:
            evidence["snapshot"] = snapshot(self)
            snapshot_taken.set()
            note_change()
            return
        real_update(self, event)

    def headless_run(self):
        return textual.app.App.run(self, headless=True, size=(120, 40))

    app_class.__init__ = recording_init
    app_class.on_tui_update = observed_update
    app_class.run = headless_run

    if config["malform"]:
        real_handle = agent_rpc.EventBuffer.handle_sync

        def malforming(self, event):
            if event["type"] == "stage_completed" and event["stage"] == late:
                event = {**event, "index": str(event["index"])}
            real_handle(self, event)

        agent_rpc.EventBuffer.handle_sync = malforming

    def until(what, seen):
        deadline = time.monotonic() + WAIT_S
        with changed:
            while not seen():
                if ended.is_set():
                    raise RuntimeError(f"the run ended before {what}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no {what} within {WAIT_S:g} s")
                changed.wait(0.1)
        evidence["steps"].append(what)

    def events_of(stage):
        return [item["event"] for item in received if item["event"].get("stage") == stage]

    def started(stage):
        return any(event["type"] == "stage_started" for event in events_of(stage))

    def completed(stage, status=None):
        return any(
            event["type"] == "stage_completed" and status in (None, event["status"])
            for event in events_of(stage)
        )

    def entered(stage, state):
        return any(
            event["type"] == "stage_state_changed" and event["state"] == state
            for event in events_of(stage)
        )

    def fail_fast():
        write_whole(markers / "first", "fail")
        until("block of extra by fail-fast", lambda: completed(extra, "blocked"))
        holder.release()
        until("completion of late", lambda: completed(late))

    def lock_wait():
        write_whole(markers / "first", "ok")
        write_whole(markers / "other", "go")
        until(
            "wait of late on its lock at its start",
            lambda: entered(late, StageExecutionState.WAITING_ON_LOCK),
        )
        holder.release()
        until(
            "completion of first, other and late, and start of extra",
            lambda: all(completed(stage) for stage in (first, other, late)) and started(extra),
        )

    def cancel():
        until(
            "connection of the released app's client",
            lambda: bool(apps) and apps[0]._client is not None,
        )
        app = apps[0]
        evidence["cancel_accepted"] = app.call_from_thread(app._client.cancel)
        until("the engine's take of the cancel", cancel_taken.is_set)
        holder.release()
        late_gate.set()
        until("completion of late", lambda: completed(late))

    scenarios = {"fail-fast": fail_fast, "lock-wait": lock_wait, "cancel": cancel}

    def orchestrate():
        try:
            until("late's settle ahead under way", late_waiting.is_set)
            scenarios[config["scenario"]]()
            apps[0].post_message(pivot_tui.run.TuiUpdate(SNAPSHOT))
            until("snapshot of the released app", snapshot_taken.is_set)
        except Exception as error:
            evidence["errors"].append(f"{type(error).__name__}: {error}")
        finally:
            holder.release()
            late_gate.set()
            for name in ("first", "other", "extra"):
                if not (markers / name).exists():
                    write_whole(markers / name, "go")

    orchestrator = threading.Thread(target=orchestrate, daemon=True)
    orchestrator.start()
    sys.argv = ["pivot", "repro", "--tui"]
    exit_code = 0
    try:
        cli.main()
    except SystemExit as stop:
        exit_code = 0 if stop.code is None else stop.code
    finally:
        ended.set()
        note_change()
        orchestrator.join(WAIT_S)
        evidence["exit_code"] = exit_code
        evidence["received"] = received
        evidence["pivot_tui"] = {
            "file": pivot_tui.__file__,
            "version": importlib.metadata.version("pivot-tui"),
        }
        write_whole(pathlib.Path(config["evidence"]), json.dumps(evidence))


if __name__ == "__main__":
    main()
"""


@pytest.fixture(scope="module")
def released_tui(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """pivot-tui 0.12.8 installed without its dependencies into a directory of its own, which a
    command puts first on ``PYTHONPATH`` to import it in place of the workspace's pivot-tui."""
    target = tmp_path_factory.mktemp("pivot-tui-0.12.8")
    requirements = tmp_path_factory.mktemp("requirements") / "pivot-tui.txt"
    requirements.write_text(_RELEASED_TUI + "\n")
    installed = subprocess.run(
        [
            helpers.uv_executable(),
            "pip",
            "install",
            "--python",
            sys.executable,
            "--target",
            str(target),
            "--no-deps",
            "--require-hashes",
            "-r",
            str(requirements),
        ],
        env=helpers.clean_env(),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    return target


def _helper_project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """A project of ``_PIPELINE`` that runs two workers, its home, and its stages' marker
    directory."""
    root, home = helpers.git_project(tmp_path)
    markers = tmp_path / "markers"
    markers.mkdir()
    (root / "pipeline.py").write_text(_PIPELINE.format(markers=str(markers)))
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "core.max_workers", "2"))
    return root, home, markers


def _helper_run_released_tui(
    tmp_path: pathlib.Path,
    project: tuple[pathlib.Path, pathlib.Path, pathlib.Path],
    released_tui: pathlib.Path,
    scenario: str,
    *,
    malform: bool = False,
) -> dict[str, Any]:
    """What ``_PROBE`` saw in a ``pivot repro --tui`` of ``project`` with the released pivot-tui:
    the events its poller received, what its app showed, the pivot-tui records at WARNING and
    above, and the command's exit code. With ``malform``, the server's buffer gets late's
    ``stage_completed`` with its index as a string, which the release's poller cannot read."""
    root, home, markers = project
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    config = tmp_path / "probe.json"
    evidence_path = tmp_path / "evidence.json"
    config.write_text(
        json.dumps(
            {
                "markers": str(markers),
                "evidence": str(evidence_path),
                "scenario": scenario,
                "malform": malform,
                "first": _FIRST,
                "other": _OTHER,
                "late": _LATE,
                "extra": _EXTRA,
            }
        )
    )
    ran = subprocess.run(
        [sys.executable, str(probe), str(config)],
        cwd=root,
        env=helpers.cli_env(home, PYTHONPATH=str(released_tui)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=_PROBE_S,
        check=False,
    )
    output = ran.stdout + ran.stderr
    assert evidence_path.exists(), output
    evidence: dict[str, Any] = json.loads(evidence_path.read_text())
    assert evidence["errors"] == [], f"{evidence['errors']} after {evidence['steps']}:\n{output}"
    assert evidence["pivot_tui"] == {
        "file": str(released_tui / "pivot_tui" / "__init__.py"),
        "version": "0.12.8",
    }, "the command did not import the released pivot-tui"
    return evidence


def _helper_lifecycle(received: list[dict[str, Any]], stage: str) -> list[tuple[object, ...]]:
    """What the released poller received of ``stage``'s course, in order: each state it entered
    with the one it left, its start, and its end with its status and reason."""
    seen = list[tuple[object, ...]]()
    for item in received:
        event = item["event"]
        if event.get("stage") != stage:
            continue
        match event["type"]:
            case "stage_state_changed":
                seen.append((event["type"], event["state"], event["previous_state"]))
            case "stage_started":
                seen.append((event["type"],))
            case "stage_completed":
                seen.append((event["type"], event["status"], event["reason"]))
            case _:
                pass
    return seen


def _helper_first(received: list[dict[str, Any]], **fields: object) -> int:
    """Where the first event the released poller received that holds ``fields`` stands."""
    return next(
        index
        for index, item in enumerate(received)
        if all(item["event"].get(key) == value for key, value in fields.items())
    )


def _helper_reason(received: list[dict[str, Any]], stage: str) -> str:
    """The reason of ``stage``'s ``stage_completed`` as the released poller received it."""
    return received[_helper_first(received, type="stage_completed", stage=stage)]["event"]["reason"]


def _helper_symbols(evidence: dict[str, Any]) -> dict[str, str]:
    """The status symbol that ends each stage's row in the released app."""
    rows: list[str] = evidence["snapshot"]["rows"]
    return {
        stage: next(row for row in rows if f" {stage} " in row).rstrip()[-1]
        for stage in (_FIRST, _OTHER, _LATE, _EXTRA)
    }


def test_pivot_tui_0_12_8_shows_a_stage_settled_ahead_that_ends_cached_after_fail_fast(
    tmp_path: pathlib.Path, released_tui: pathlib.Path
) -> None:
    """first and other run on the two workers. late, cached by a run before, settles ahead while
    the test holds WRITE on its output, as another process writing it would, so its settle
    waits. first fails, and fail-fast blocks extra: the run starts no more stages. Once the lock
    is let go, late's settle ends cached, so its first events after READY, PREPARING then
    COMPLETED, cached, come after the run stopped starting stages, with no ``stage_started``.
    The released poller reads them, and the app shows late cached beside first failed, extra
    blocked and other running, each with the reason the engine gave."""
    project = _helper_project(tmp_path)
    root, home, _ = project
    helpers.ok(helpers.run_pivot(root, home, "repro", _LATE))

    evidence = _helper_run_released_tui(tmp_path, project, released_tui, "fail-fast")

    received: list[dict[str, Any]] = evidence["received"]
    assert _helper_lifecycle(received, _LATE) == [
        ("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING),
        ("stage_state_changed", StageExecutionState.PREPARING, StageExecutionState.READY),
        ("stage_state_changed", StageExecutionState.COMPLETED, StageExecutionState.PREPARING),
        ("stage_completed", StageStatus.CACHED, "unchanged"),
    ], received
    blocked = _helper_first(
        received, type="stage_completed", stage=_EXTRA, status=StageStatus.BLOCKED
    )
    preparing = _helper_first(
        received,
        type="stage_state_changed",
        stage=_LATE,
        state=StageExecutionState.PREPARING,
    )
    assert preparing > blocked, "late was announced before fail-fast stopped starting stages"
    assert evidence["snapshot"]["stages"] == {
        _FIRST: [StageStatus.FAILED, _helper_reason(received, _FIRST)],
        _OTHER: [StageStatus.IN_PROGRESS, ""],
        _LATE: [StageStatus.CACHED, "unchanged"],
        _EXTRA: [StageStatus.BLOCKED, _helper_reason(received, _EXTRA)],
    }, evidence["snapshot"]
    assert _helper_symbols(evidence) == {_FIRST: "✗", _OTHER: "▶", _LATE: "↺", _EXTRA: "◇"}, (
        evidence["snapshot"]
    )
    assert evidence["snapshot"]["title"] == "pivot run (3/4)", evidence["snapshot"]
    assert evidence["records"] == [], "the released pivot-tui logged a failure"
    assert evidence["exit_code"] == 1, "the run of a failed stage did not exit 1"


def test_pivot_tui_0_12_8_shows_a_stage_settled_ahead_that_ends_cached_after_a_cancel(
    tmp_path: pathlib.Path, released_tui: pathlib.Path
) -> None:
    """first and other run on the two workers. late, cached by a run before, settles ahead, held
    before it decides. The released client sends ``cancel``, so the run starts no more stages;
    once the engine took it, late's settle goes on and ends cached, so its first events after
    READY, PREPARING then COMPLETED, cached, come after the cancel, with no ``stage_started``.
    The released poller reads them, and the app shows late cached beside first and other
    running and extra ready, which the run cancels once first and other have ended."""
    project = _helper_project(tmp_path)
    root, home, _ = project
    helpers.ok(helpers.run_pivot(root, home, "repro", _LATE))

    evidence = _helper_run_released_tui(tmp_path, project, released_tui, "cancel")

    received: list[dict[str, Any]] = evidence["received"]
    assert evidence["cancel_accepted"] is True, "the engine did not accept the cancel"
    assert _helper_lifecycle(received, _LATE) == [
        ("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING),
        ("stage_state_changed", StageExecutionState.PREPARING, StageExecutionState.READY),
        ("stage_state_changed", StageExecutionState.COMPLETED, StageExecutionState.PREPARING),
        ("stage_completed", StageStatus.CACHED, "unchanged"),
    ], received
    assert evidence["snapshot"]["stages"] == {
        _FIRST: [StageStatus.IN_PROGRESS, ""],
        _OTHER: [StageStatus.IN_PROGRESS, ""],
        _LATE: [StageStatus.CACHED, "unchanged"],
        _EXTRA: [StageStatus.READY, ""],
    }, evidence["snapshot"]
    assert _helper_symbols(evidence) == {_FIRST: "▶", _OTHER: "▶", _LATE: "↺", _EXTRA: "○"}, (
        evidence["snapshot"]
    )
    assert evidence["snapshot"]["title"] == "pivot run (1/4)", evidence["snapshot"]
    assert evidence["records"] == [], "the released pivot-tui logged a failure"
    assert evidence["exit_code"] == 0, "a cancelled run with no failed stage did not exit 0"


def test_pivot_tui_0_12_8_shows_a_stage_whose_settle_ahead_waited_for_its_lock(
    tmp_path: pathlib.Path, released_tui: pathlib.Path
) -> None:
    """first and other run on the two workers. late settles ahead while the test holds WRITE on
    its output, as another process writing it would, so its settle waits, and the engine
    announces no wait while late has not started. Once a worker returns, late starts: PREPARING,
    then WAITING_ON_LOCK, as its settle still waits. The lock is let go, and late runs. The
    released poller reads these events, and the app shows first, other and late run, each with
    the reason the engine gave, and extra, which started after them, running."""
    project = _helper_project(tmp_path)

    evidence = _helper_run_released_tui(tmp_path, project, released_tui, "lock-wait")

    received: list[dict[str, Any]] = evidence["received"]
    lifecycle = _helper_lifecycle(received, _LATE)
    assert lifecycle[:3] == [
        ("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING),
        ("stage_state_changed", StageExecutionState.PREPARING, StageExecutionState.READY),
        ("stage_state_changed", StageExecutionState.WAITING_ON_LOCK, StageExecutionState.PREPARING),
    ], received
    assert ("stage_started",) in lifecycle[3:], received
    assert lifecycle[-1][:2] == ("stage_completed", StageStatus.RAN), received
    freed = min(
        _helper_first(received, type="stage_completed", stage=_FIRST),
        _helper_first(received, type="stage_completed", stage=_OTHER),
    )
    preparing = _helper_first(
        received,
        type="stage_state_changed",
        stage=_LATE,
        state=StageExecutionState.PREPARING,
    )
    assert preparing > freed, "late started before a worker returned"
    assert evidence["snapshot"]["stages"] == {
        _FIRST: [StageStatus.RAN, _helper_reason(received, _FIRST)],
        _OTHER: [StageStatus.RAN, _helper_reason(received, _OTHER)],
        _LATE: [StageStatus.RAN, _helper_reason(received, _LATE)],
        _EXTRA: [StageStatus.IN_PROGRESS, ""],
    }, evidence["snapshot"]
    assert _helper_symbols(evidence) == {_FIRST: "●", _OTHER: "●", _LATE: "●", _EXTRA: "▶"}, (
        evidence["snapshot"]
    )
    assert evidence["snapshot"]["title"] == "pivot run (3/4)", evidence["snapshot"]
    assert evidence["records"] == [], "the released pivot-tui logged a failure"
    assert evidence["exit_code"] == 0, "the run did not exit 0"


def test_pivot_tui_0_12_8_keeps_the_row_of_a_completion_it_cannot_read(
    tmp_path: pathlib.Path, released_tui: pathlib.Path
) -> None:
    """The control of the fail-fast test: the same run, but the server hands out late's
    ``stage_completed`` with its index as a string. The released poller receives it and drops
    it, as its own check of the index says, so the app keeps late's row ready. The fail-fast
    test reads the app's rows and stages, so it fails where the release cannot read an event."""
    project = _helper_project(tmp_path)
    root, home, _ = project
    helpers.ok(helpers.run_pivot(root, home, "repro", _LATE))

    evidence = _helper_run_released_tui(tmp_path, project, released_tui, "fail-fast", malform=True)

    received: list[dict[str, Any]] = evidence["received"]
    completion = received[_helper_first(received, type="stage_completed", stage=_LATE)]["event"]
    assert isinstance(completion["index"], str), completion
    assert evidence["snapshot"]["stages"][_LATE] == [StageStatus.READY, ""], evidence["snapshot"]
    assert _helper_symbols(evidence)[_LATE] == "○", evidence["snapshot"]
    assert evidence["snapshot"]["stages"][_EXTRA][0] == StageStatus.BLOCKED, evidence["snapshot"]
