from __future__ import annotations

import contextlib
import json
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Generator


_PROBE_BOOTSTRAP = """\
import asyncio
import json
import pathlib
import runpy
import sys

import textual.app
import textual.events
import textual.widgets

from pivot.cli import _run_common
from pivot.engine import sources
from pivot_tui import run as run_tui

cli, evidence, mode = sys.argv[1:]
evidence = pathlib.Path(evidence)
original_compose = textual.app.App._on_compose
original_dispatch = textual.app.App._dispatch_message
original_stop = sources.FilesystemSource.stop_and_wait
original_finish = _run_common._finish_watch_tui
original_mount = run_tui.PivotApp.on_mount
app_mount_seen = False


def record(event, **fields):
    with evidence.open("a") as stream:
        stream.write(json.dumps({"event": event, **fields}) + "\\n")


async def held_compose(self):
    await original_compose(self)
    if not isinstance(self, run_tui.PivotApp):
        return
    header = self.query_one(textual.widgets.Header)
    header.query_one("HeaderTitle", textual.widgets.Static)
    record(
        "compose-held",
        header_mounted=header.is_mounted,
        app_running=self.is_running,
        app_mount_seen=app_mount_seen,
    )
    try:
        async with asyncio.timeout(20):
            await asyncio.Event().wait()
    except asyncio.CancelledError:
        record("compose-cancelled", app_mount_seen=app_mount_seen)
        raise
    except TimeoutError:
        record("gate-expired")
        raise RuntimeError("compose probe gate expired") from None


async def observed_dispatch(self, message):
    global app_mount_seen
    if isinstance(self, run_tui.PivotApp) and isinstance(message, textual.events.Mount):
        app_mount_seen = True
        record("app-mount-dispatched")
    await original_dispatch(self, message)


def observed_stop(self):
    original_stop(self)
    record("watch-source-stopped")


def observed_finish(poller_stop, stop_engine, poller_thread, watch_source):
    result = original_finish(poller_stop, stop_engine, poller_thread, watch_source)
    record(
        "watch-cleanup-finished",
        poller_alive=poller_thread.is_alive(),
        poller_stop=poller_stop.is_set(),
        engine_stop=stop_engine.is_set(),
        watch_source_present=watch_source is not None,
    )
    return result


async def live_header_failure(self):
    header = self.query_one(textual.widgets.Header)
    title = header.query_one("HeaderTitle", textual.widgets.Static)
    record(
        "live-header",
        app_running=self.is_running,
        app_mount_seen=app_mount_seen,
        header_running=header.is_running,
        header_mounted=header.is_mounted,
        header_attached=header.is_attached,
    )
    await title.remove()
    record(
        "live-title-removed",
        app_running=self.is_running,
        header_running=header.is_running,
        header_attached=header.is_attached,
        title_count=len(header.query("HeaderTitle")),
    )
    self.title = "A live Header lookup failure must remain an error"
    record("watched-title-queued")
    # Later watched changes and this sentinel share the Header's FIFO queue.
    header.call_next(live_attempt_finished, self)


def live_attempt_finished(app):
    record("live-attempt-completed", app_running=app.is_running)
    app.exit(return_code=0)


async def observed_mount(self):
    await original_mount(self)
    self.call_after_refresh(live_header_failure, self)


if mode == "compose":
    textual.app.App._on_compose = held_compose
elif mode == "live":
    run_tui.PivotApp.on_mount = observed_mount
else:
    raise ValueError("unknown Header probe mode: " + mode)
textual.app.App._dispatch_message = observed_dispatch
sources.FilesystemSource.stop_and_wait = observed_stop
_run_common._finish_watch_tui = observed_finish
record("probe-installed", mode=mode)
sys.argv = [cli, "repro", "--watch", "--tui"]
runpy.run_path(cli, run_name="__main__")
"""


def _helper_events(path: pathlib.Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    # A reader can see an append before its final newline reaches the file.
    return [
        json.loads(line)
        for line in path.read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]


@contextlib.contextmanager
def _helper_probe(
    tmp_path: pathlib.Path, mode: str
) -> Generator[tuple[subprocess.Popen[bytes], pathlib.Path, pathlib.Path]]:
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(helpers.one_stage_pipeline_code("startup", "hello"))
    evidence = tmp_path / "header-events.jsonl"
    output = tmp_path / "pivot.log"
    with output.open("wb") as stream:
        proc = subprocess.Popen(
            [sys.executable, "-c", _PROBE_BOOTSTRAP, helpers.PIVOT, str(evidence), mode],
            cwd=root,
            env=helpers.cli_env(home, TERM="xterm-256color", NO_COLOR="1"),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            yield proc, evidence, output
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)


def _helper_wait_for_event(
    proc: subprocess.Popen[bytes], evidence: pathlib.Path, output: pathlib.Path, event: str
) -> dict[str, object]:
    deadline = time.monotonic() + 30
    while True:
        for row in _helper_events(evidence):
            if row["event"] == event:
                return row
        if proc.poll() is not None or time.monotonic() >= deadline:
            pytest.fail(
                f"probe setup failed before {event}; not a qualifying Header failure\n"
                + f"events: {_helper_events(evidence)!r}\n{output.read_text(errors='replace')}"
            )
        time.sleep(0.01)


def _helper_wait_for_exit(proc: subprocess.Popen[bytes], output: pathlib.Path) -> str:
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pytest.fail(
            "probe outcome deadline expired; not a qualifying Header failure\n"
            + output.read_text(errors="replace")
        )
    return output.read_text(errors="replace")


def _helper_assert_watch_cleanup(events: list[dict[str, object]]) -> None:
    assert {"event": "watch-source-stopped"} in events, events
    assert {
        "event": "watch-cleanup-finished",
        "poller_alive": False,
        "poller_stop": True,
        "engine_stop": True,
        "watch_source_present": True,
    } in events, events


def test_watch_tui_quit_during_compose_exits_cleanly(tmp_path: pathlib.Path) -> None:
    with _helper_probe(tmp_path, "compose") as (proc, evidence, output):
        held = _helper_wait_for_event(proc, evidence, output, "compose-held")
        assert held == {
            "event": "compose-held",
            "header_mounted": True,
            "app_running": True,
            "app_mount_seen": False,
        }, f"probe setup did not reach Header-initialized pre-Mount composition: {held!r}"
        proc.send_signal(signal.SIGINT)
        diagnostic = _helper_wait_for_exit(proc, output)
        events = _helper_events(evidence)
        assert {"event": "compose-cancelled", "app_mount_seen": False} in events, (
            "probe did not witness composition cancellation; not a qualifying red",
            events,
            diagnostic,
        )
        assert not any(row["event"] == "gate-expired" for row in events), events
        assert not any(row["event"] == "app-mount-dispatched" for row in events), events
        _helper_assert_watch_cleanup(events)
        assert proc.returncode == 0, diagnostic
        assert "Watch mode stopped." in diagnostic, diagnostic
        assert "NoMatches" not in diagnostic, diagnostic
        assert "Traceback" not in diagnostic, diagnostic
        assert "Exception in callback" not in diagnostic, diagnostic


def test_watch_tui_live_header_lookup_failure_is_not_suppressed(tmp_path: pathlib.Path) -> None:
    with _helper_probe(tmp_path, "live") as (proc, evidence, output):
        live = _helper_wait_for_event(proc, evidence, output, "live-header")
        assert live == {
            "event": "live-header",
            "app_running": True,
            "app_mount_seen": True,
            "header_running": True,
            "header_mounted": True,
            "header_attached": True,
        }, f"probe setup did not reach a live App and Header: {live!r}"
        diagnostic = _helper_wait_for_exit(proc, output)
        events = _helper_events(evidence)
        assert {
            "event": "live-title-removed",
            "app_running": True,
            "header_running": True,
            "header_attached": True,
            "title_count": 0,
        } in events, ("probe setup did not remove the live HeaderTitle", events, diagnostic)
        assert {"event": "watched-title-queued"} in events, events
        _helper_assert_watch_cleanup(events)
        assert proc.returncode != 0, (events, diagnostic)
        assert "NoMatches" in diagnostic, diagnostic
        assert "HeaderTitle" in diagnostic, diagnostic
