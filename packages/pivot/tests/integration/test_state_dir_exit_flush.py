"""A fingerprint-cache entry is written to the state directory of the run that produced it,
whenever and wherever the flush that writes it runs, and whenever the value is edited.

A flush runs where the producer no longer does. A TUI session's engine thread keeps
fingerprinting a reload after the quit has returned from the command, so process exit flushes
what that thread queued; a library caller flushes at process exit as well, after whatever its
program did next. Neither reads `core.state_dir` again, so a change in between takes nothing:
the session's entries stay in `s1` when the link the value names moves to `s2` (an edit of the
value itself reloads a watch session, a new load), the library's in `libstate`, and the edited
directory gets nothing.

Every library entry point holds one state-directory record for its call
(`state_dir.entry_invocation`), and a pipeline's fingerprints and runs start it from the
directory the pipeline resolved when it loaded. So a stage that edits `core.state_dir` moves no
entry of its own run, including the stages the engine fingerprints only once that stage has
finished; a caller who edits the value keeps a loaded pipeline in one directory, and a pipeline
loaded after the edit uses the new one.
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import subprocess
import sys
import time
import typing

import anyio
import pytest

from pivot.engine import types as engine_types
from pivot.storage import state
from tests import helpers
from tests.integration import manifest_reload_probe, native_watcher_probe, serve_test_support

if typing.TYPE_CHECKING:
    import pathlib


_ONE_STAGE_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def process(value: str) -> str:
    return value.upper()


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt", t=str))
"""

# The reload's fingerprinting must still be running when the quit reaches the close callbacks,
# so the reloaded pipeline has many stages and says when its import starts.
_RELOAD_STAGES = 200

_LIBRARY_CALLER = """\
import os
import pathlib
import sys


def main() -> None:
    os.chdir(sys.argv[1])

    from pivot import discovery, executor

    executor.run(pipeline=discovery.discover_pipeline())
    pathlib.Path(".pivot/config.yaml").write_text("core:\\n  state_dir: otherstate\\n")


if __name__ == "__main__":
    main()
"""

_CHAIN_PIPELINE = """\
import pathlib

from pivot import Pipeline, stage


@stage
def first(value: str) -> str:
    pathlib.Path(".pivot/config.yaml").write_text("core:\\n  state_dir: otherstate\\n")
    return value.upper()


@stage
def second(value: str) -> str:
    return value + "-second"


with Pipeline("lib") as pipeline:
    second(first(pipeline.input("input.txt", t=str)))
"""

_LONGER_CHAIN_PIPELINE = """\
import pathlib

from pivot import Pipeline, stage


def helper_a(value: str) -> str:
    return value.upper()


def helper_b(value: str) -> str:
    return value + "b"


def helper_c(value: str) -> str:
    return value + "c"


@stage
def a(value: str) -> str:
    pathlib.Path(".pivot/config.yaml").write_text("core:\\n  state_dir: otherstate\\n")
    return helper_a(value)


@stage
def b(value: str) -> str:
    return helper_b(value)


@stage
def c(value: str) -> str:
    return helper_c(value)


with Pipeline("lib") as pipeline:
    c(b(a(pipeline.input("input.txt", t=str))))
"""

_RUN_CALLER = """\
import os
import sys


def main() -> None:
    os.chdir(sys.argv[1])

    from pivot import discovery, executor

    results = executor.run(pipeline=discovery.discover_pipeline())
    assert results, results
    assert all(r["status"] == "ran" for r in results.values()), results


if __name__ == "__main__":
    main()
"""

_RUNS_AFTER_A_NEW_LOAD_CALLER = """\
import os
import pathlib
import sys


def main() -> None:
    os.chdir(sys.argv[1])

    from pivot import discovery, executor

    executor.run(pipeline=discovery.discover_pipeline())
    pathlib.Path(".pivot/config.yaml").write_text("core:\\n  state_dir: otherstate\\n")
    executor.run(pipeline=discovery.discover_pipeline())


if __name__ == "__main__":
    main()
"""

_REUSED_PIPELINE_CALLER = """\
import os
import pathlib
import sys


def main() -> None:
    os.chdir(sys.argv[1])

    from pivot import discovery, exceptions, executor

    pipeline = discovery.discover_pipeline()
    executor.run(pipeline=pipeline)
    pathlib.Path(".pivot/config.yaml").write_text("core:\\n  state_dir: otherstate\\n")
    try:
        executor.run(pipeline=pipeline, force=True)
    except exceptions.PipelineConfigError as error:
        print(f"REFUSED: {error}")


if __name__ == "__main__":
    main()
"""

_TWO_INDEPENDENT_STAGES = """\
from pivot import Pipeline, stage


def helper_first(value: str) -> str:
    return value.upper()


def helper_second(value: str) -> str:
    return value + "-second"


@stage
def first(value: str) -> str:
    return helper_first(value)


@stage
def second(value: str) -> str:
    return helper_second(value)


with Pipeline("lib") as pipeline:
    raw = pipeline.input("input.txt", t=str)
    first(raw)
    second(raw)
"""

_DIRECT_FINGERPRINT_CALLER = """\
import os
import pathlib
import sys


def main() -> None:
    os.chdir(sys.argv[1])

    from pivot import discovery, fingerprint

    pipeline = discovery.discover_pipeline()
    pipeline.ensure_fingerprint("lib/first")
    pathlib.Path(".pivot/config.yaml").write_text("core:\\n  state_dir: otherstate\\n")
    pipeline.ensure_fingerprint("lib/second")
    fingerprint.flush_and_close()


if __name__ == "__main__":
    main()
"""

# Fingerprints a pipeline, edits the value, then loads the pipeline again and fingerprints it
# again, with no flush that closes the readonly lookup database between the two loads.
_FINGERPRINTS_AFTER_A_NEW_LOAD_CALLER = """\
import os
import pathlib
import sys


def main() -> None:
    os.chdir(sys.argv[1])

    from pivot import discovery

    pipeline = discovery.discover_pipeline()
    for name in pipeline.list_stages():
        pipeline.ensure_fingerprint(name)
    pathlib.Path(".pivot/config.yaml").write_text("core:\\n  state_dir: otherstate\\n")
    pipeline = discovery.discover_pipeline()
    for name in pipeline.list_stages():
        pipeline.ensure_fingerprint(name)


if __name__ == "__main__":
    main()
"""


def _reload_pipeline(count: int) -> str:
    """A pipeline of ``count`` independent stages that reports the start of its import."""
    lines = [
        "import pathlib",
        "",
        "from pivot import Pipeline, stage",
        "",
        "pathlib.Path('reload_started').touch()",
    ]
    for index in range(count):
        lines += [
            "",
            "",
            f"def helper_{index}(value: str) -> str:",
            f"    return value.upper() + '{index}'",
            "",
            "",
            "@stage",
            f"def stage_{index}(value: str) -> str:",
            f"    return helper_{index}(value)",
        ]
    lines += [
        "",
        "",
        'with Pipeline("test") as pipeline:',
        '    raw = pipeline.input("input.txt", t=str)',
    ]
    lines += [f"    stage_{index}(raw)" for index in range(count)]
    return "\n".join(lines) + "\n"


def _project(tmp_path: pathlib.Path, state_dir: str) -> tuple[pathlib.Path, pathlib.Path]:
    home = tmp_path / "home"
    root = tmp_path / "project"
    root.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / ".pivot" / "config.yaml").write_text(f"core:\n  state_dir: {state_dir}\n")
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("first\n")
    (root / "pipeline.py").write_text(_ONE_STAGE_PIPELINE)
    return home, root


def _cached_keys(state_dir: pathlib.Path, prefix: bytes) -> int:
    """How many fingerprint-cache entries of one kind the state database holds."""
    with state.StateDB(state_dir, readonly=True) as db:
        return len(list(db.iter_prefix(prefix)))


def _run_library_caller(
    tmp_path: pathlib.Path, home: pathlib.Path, root: pathlib.Path, source: str
) -> subprocess.CompletedProcess[str]:
    """Run ``source`` as a program that imports pivot, never ``pivot.cli``, in ``root``."""
    caller = tmp_path / "caller.py"
    caller.write_text(source)
    return subprocess.run(
        [sys.executable, str(caller), str(root)],
        cwd=root,
        env=helpers.cli_env(home),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
        check=False,
    )


def _wait_for(
    proc: subprocess.Popen[bytes],
    log: pathlib.Path,
    done: typing.Callable[[], bool],
    what: str,
) -> None:
    """Wait up to 60 seconds for ``done`` while the pivot process keeps running."""
    deadline = time.monotonic() + 60
    while not done():
        assert proc.poll() is None, f"pivot exited before {what}:\n{log.read_text()}"
        assert time.monotonic() < deadline, f"no {what} after 60 s:\n{log.read_text()}"
        time.sleep(0.05)


@dataclasses.dataclass
class _NativeTuiRun:
    proc: subprocess.Popen[bytes]
    log: pathlib.Path
    directory: pathlib.Path
    gates: dict[str, int]

    def records(self) -> list[dict[str, object]]:
        path = self.directory / "native.jsonl"
        if not path.exists():
            return []
        return helpers.jsonl_events(path.read_text())

    def diagnostics(self) -> str:
        return self.log.read_text(errors="replace") + "\n" + repr(self.records())

    def release(self, name: str) -> None:
        os.write(self.gates[name], b"x")

    def close(self) -> None:
        for name in self.gates:
            self.release(name)
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)
        for descriptor in self.gates.values():
            os.close(descriptor)


def _helper_start_native_tui(
    tmp_path: pathlib.Path, home: pathlib.Path, root: pathlib.Path
) -> _NativeTuiRun:
    directory = tmp_path / "native-probe"
    directory.mkdir()
    gates = dict[str, int]()
    for name in ("begin-quit", "final-release"):
        path = directory / name
        os.mkfifo(path)
        gates[name] = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    log = tmp_path / "native-tui.log"
    with log.open("wb") as output:
        proc = subprocess.Popen(
            [
                sys.executable,
                native_watcher_probe.__file__,
                str(directory),
                helpers.PIVOT,
            ],
            cwd=root,
            env=helpers.cli_env(home, TERM="xterm-256color", PYTHONFAULTHANDLER="1"),
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    return _NativeTuiRun(proc, log, directory, gates)


def _helper_wait_native(
    run: _NativeTuiRun,
    event: str,
    *,
    call: object = None,
    context: object = None,
    deadline: float | None = None,
) -> dict[str, object]:
    if deadline is None:
        deadline = time.monotonic() + 30
    while True:
        for record in run.records():
            if (
                record["event"] == event
                and (call is None or record["call"] == call)
                and (context is None or record["context"] == context)
            ):
                return record
        assert run.proc.poll() is None, (
            f"watch exited before {event} was acknowledged:\n{run.diagnostics()}"
        )
        assert time.monotonic() < deadline, f"no {event} within 30 s:\n{run.diagnostics()}"
        time.sleep(0.01)


def _helper_quit_inside_native_watch(run: _NativeTuiRun) -> list[dict[str, object]]:
    _helper_wait_native(run, "ui_ready")
    (run.directory / "arm").touch()
    entered = _helper_wait_native(run, "native_entry")
    deadline = time.monotonic() + 30
    run.proc.send_signal(signal.SIGINT)
    run.release("begin-quit")
    _helper_wait_native(run, "stop_observed", context=entered["context"], deadline=deadline)
    assert run.proc.poll() is None, run.diagnostics()
    assert not any(record["event"] == "final_atexit" for record in run.records()), (
        "the command finalized while its native operation was still held:\n" + run.diagnostics()
    )
    run.release("final-release")
    try:
        run.proc.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        pytest.fail(
            "watch did not exit after its native watcher was released:\n" + run.diagnostics()
        )
    assert run.proc.returncode == 0, run.diagnostics()
    records = run.records()
    _helper_assert_native_closed_before_finalization(records)
    return records


def _helper_assert_native_closed_before_finalization(records: list[dict[str, object]]) -> None:
    final = [index for index, record in enumerate(records) if record["event"] == "final_atexit"]
    assert len(final) == 1, records
    final_index = final[0]
    assert records[final_index]["active_calls"] == [], records
    assert records[final_index]["active_contexts"] == [], records
    entered = [
        (index, record) for index, record in enumerate(records) if record["event"] == "native_entry"
    ]
    assert len(entered) == 1, records
    entry_index, entry = entered[0]
    stopped = [
        (index, record)
        for index, record in enumerate(records)
        if record["event"] == "stop_observed" and record["context"] == entry["context"]
    ]
    assert len(stopped) == 1, records
    stopped_index, stop_record = stopped[0]
    returned = [
        index
        for index, record in enumerate(records)
        if record["event"] == "native_return" and record["call"] == stop_record["call"]
    ]
    assert len(returned) == 1, records
    returned_index = returned[0]
    closed = [
        index
        for index, record in enumerate(records)
        if record["event"] == "native_context_closed" and record["context"] == entry["context"]
    ]
    assert len(closed) == 1, records
    closed_index = closed[0]
    assert entry_index < stopped_index < returned_index < closed_index < final_index, records
    for record in records[:final_index]:
        if record["event"] == "native_call":
            assert any(
                later["event"] == "native_return" and later["call"] == record["call"]
                for later in records[:final_index]
            ), records


def test_quit_during_reload_preserves_active_native_resource(tmp_path: pathlib.Path) -> None:
    home, root = _project(tmp_path, "s1")
    (root / "s1").mkdir()
    (root / "state").symlink_to("s1")
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: state\n")
    started = tmp_path / "reload_started"
    run = _helper_start_native_tui(tmp_path, home, root)
    try:
        _wait_for(run.proc, run.log, (root / "data" / "test" / "process.txt").exists, "startup run")
        helpers.publish_file(
            root / "pipeline.py",
            _reload_pipeline(_RELOAD_STAGES).replace(
                "pathlib.Path('reload_started')", f"pathlib.Path({str(started)!r})"
            ),
            staging=tmp_path,
        )
        _wait_for(run.proc, run.log, started.exists, "reload import")
        (root / "s2").mkdir()
        relinked = root / "state.relinked"
        relinked.symlink_to("s2")
        relinked.replace(root / "state")
        _helper_quit_inside_native_watch(run)
        assert not any((root / "s2").iterdir()), run.diagnostics()
        assert _cached_keys(root / "s1", b"sm:") > 0, run.diagnostics()
        assert _cached_keys(root / "s1", b"fp:") > 0, run.diagnostics()
    finally:
        run.close()


def test_idle_tui_quit_stops_the_native_watcher_before_exit(tmp_path: pathlib.Path) -> None:
    home, root = _project(tmp_path, ".pivot")
    # Exercise default resolution, not an explicit core.state_dir: .pivot value.
    (root / ".pivot" / "config.yaml").unlink()
    run = _helper_start_native_tui(tmp_path, home, root)
    try:
        output = root / "data" / "test" / "process.txt"
        _wait_for(run.proc, run.log, output.exists, "startup run")
        anyio.run(_helper_wait_for_engine_event, root, run, "engine_state_changed", "idle")
        _helper_quit_inside_native_watch(run)
        assert output.read_text() == "FIRST\n", run.diagnostics()
        assert _cached_keys(root / ".pivot", b"sm:") > 0, run.diagnostics()
        assert _cached_keys(root / ".pivot", b"fp:") > 0, run.diagnostics()
    finally:
        run.close()


_ARTIFACT_WRITE_HOLDER = """\
import pathlib
import sys

from pivot import config, discovery
from pivot.storage import artifact_lock

root, entered, release = map(pathlib.Path, sys.argv[1:])
pipeline = discovery.discover_pipeline(root)
assert pipeline is not None
requests = artifact_lock.expand_lock_requests({}, pipeline.get_stage("test/process")["outs"], root)
assert requests and all(request["mode"] is artifact_lock.LockMode.WRITE for request in requests)
service = artifact_lock.LocalFlockLockService(config.get_state_dir() / "locks")
with service.acquire_many(requests):
    entered.write_text("WRITE held")
    with release.open("rb") as gate:
        assert gate.read(1) == b"x"
"""


async def _helper_connect(
    socket_path: pathlib.Path, run: _NativeTuiRun
) -> serve_test_support.Connection:
    """A connection to the TUI session's RPC socket once its listener accepts one.

    Binding creates the socket file before the listener accepts connections, so a connect as soon
    as the file exists can be refused; this retries, as long as the session runs, until the
    caller's deadline."""
    while True:
        try:
            return await serve_test_support.Connection.open(socket_path)
        except (ConnectionRefusedError, FileNotFoundError):
            assert run.proc.poll() is None, run.diagnostics()
            await anyio.sleep(0.01)


async def _helper_wait_for_engine_event(
    root: pathlib.Path, run: _NativeTuiRun, event_type: str, state_value: str | int
) -> None:
    version = 0
    socket_path = root / ".pivot" / "agent.sock"
    with anyio.fail_after(30):
        async with await _helper_connect(socket_path, run) as connection:
            while True:
                await connection.send(
                    {
                        "jsonrpc": "2.0",
                        "method": "events_since",
                        "params": {"version": version},
                        "id": "native-probe-events",
                    }
                )
                reply = await connection.reply()
                with (run.directory / "rpc-events.jsonl").open("a") as output:
                    output.write(json.dumps(reply) + "\n")
                result = typing.cast("dict[str, list[dict[str, object]]]", reply["result"])
                for versioned in result["events"]:
                    version = typing.cast("int", versioned["version"])
                    event = typing.cast("dict[str, object]", versioned["event"])
                    if event["type"] != event_type:
                        continue
                    if event["state"] != state_value:
                        continue
                    if event_type == "stage_state_changed":
                        assert event["stage"] == "test/process", event
                    return
                assert run.proc.poll() is None, run.diagnostics()
                await anyio.sleep(0.01)


def test_tui_quit_stops_watcher_while_an_independent_writer_holds_the_artifact_lock(
    tmp_path: pathlib.Path,
) -> None:
    home, root = _project(tmp_path, ".pivot")
    cached = helpers.run_pivot(root, home, "repro")
    assert cached.returncode == 0, cached.stdout + cached.stderr
    output = root / "data" / "test" / "process.txt"
    original_output = output.read_bytes()
    entered = tmp_path / "writer-entered"
    release = tmp_path / "writer-release"
    os.mkfifo(release)
    gate = os.open(release, os.O_RDWR | os.O_NONBLOCK)
    holder_log = tmp_path / "writer.log"
    with holder_log.open("wb") as log:
        writer = subprocess.Popen(
            [sys.executable, "-c", _ARTIFACT_WRITE_HOLDER, str(root), str(entered), str(release)],
            cwd=root,
            env=helpers.cli_env(home),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    run: _NativeTuiRun | None = None
    try:
        _wait_for(writer, holder_log, entered.exists, "independent output WRITE lock")
        assert entered.read_text() == "WRITE held"
        run = _helper_start_native_tui(tmp_path, home, root)
        _wait_for(run.proc, run.log, (root / ".pivot" / "agent.sock").exists, "RPC socket")
        anyio.run(
            _helper_wait_for_engine_event,
            root,
            run,
            "stage_state_changed",
            engine_types.StageExecutionState.WAITING_ON_LOCK,
        )
        assert writer.poll() is None, holder_log.read_text()
        _helper_quit_inside_native_watch(run)
        assert writer.poll() is None, (
            "watch quit depended on releasing the independent WRITE holder"
        )
        assert output.read_bytes() == original_output == b"FIRST\n", run.diagnostics()
        assert _cached_keys(root / ".pivot", b"sm:") > 0, run.diagnostics()
        assert _cached_keys(root / ".pivot", b"fp:") > 0, run.diagnostics()
    finally:
        # A mutant that joins the lock-blocked engine is killed/reaped before releasing its lock.
        if run is not None:
            run.close()
        os.write(gate, b"x")
        os.close(gate)
        try:
            writer.wait(timeout=10)
        except subprocess.TimeoutExpired:
            writer.kill()
            writer.wait(timeout=10)
    assert writer.returncode == 0, holder_log.read_text(errors="replace")


_WRITE_OPEN_PROBE = """\
import argparse
import atexit
import json
import os
import pathlib
import runpy
import sys
import threading
import time
import traceback
from unittest import mock


class _OpenProbe:
    def __init__(self, directory, target):
        self.directory = directory
        self.target = target
        self.pid = os.getpid()
        self.real_open = pathlib.Path.open
        self.lock = threading.Lock()
        self.selected = False
        self.hold = threading.Event()

    def record(self, event, **fields):
        record = {
            "event": event,
            "pid": os.getpid(),
            "tid": threading.get_native_id(),
            "thread": threading.current_thread().name,
            "daemon": threading.current_thread().daemon,
            "monotonic_ns": time.monotonic_ns(),
            **fields,
        }
        with self.lock, self.real_open(self.directory / "write-open.jsonl", "a") as output:
            output.write(json.dumps(record) + "\\n")

    def open(self, path, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
        observed = os.getpid() == self.pid and path == self.target
        selected = False
        if observed:
            current = threading.current_thread()
            with self.lock:
                if (
                    not self.selected
                    and mode == "a+b"
                    and current.name == "pivot reload"
                    and current.daemon
                    and (self.directory / "arm-open").exists()
                ):
                    self.selected = selected = True
            self.record("open_enter", path=str(path), mode=mode, selected=selected)
        if selected:
            self.record(
                "pre_open_gate",
                operation="pathlib.Path.open",
                path=str(path),
                mode=mode,
                stack=traceback.format_stack(),
            )
            (self.directory / "pre-open-entered").touch()
            # Hold before opening pivot-write.lock so no kernel flock is acquired.
            self.hold.wait()
        try:
            result = self.real_open(path, mode, buffering, encoding, errors, newline)
        except BaseException as error:
            if observed:
                self.record("open_error", path=str(path), error=repr(error))
            raise
        if observed:
            self.record("open_return", path=str(path), fd=result.fileno())
        return result

    def report(self):
        self.record("final_atexit", selected=self.selected)


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("target", type=pathlib.Path)
    parser.add_argument("native_probe", type=pathlib.Path)
    parser.add_argument("entrypoint")
    arguments = parser.parse_args()
    probe = _OpenProbe(arguments.directory, arguments.target)
    atexit.register(probe.report)
    sys.argv = [str(arguments.native_probe), str(arguments.directory), arguments.entrypoint]
    with mock.patch.object(pathlib.Path, "open", autospec=True, side_effect=probe.open):
        runpy.run_path(str(arguments.native_probe), run_name="__main__")


if __name__ == "__main__":
    _main()
"""


def _helper_start_write_open_tui(
    tmp_path: pathlib.Path, home: pathlib.Path, root: pathlib.Path
) -> _NativeTuiRun:
    directory = tmp_path / "native-probe"
    directory.mkdir()
    probe_script = directory / "write_open_probe.py"
    probe_script.write_text(_WRITE_OPEN_PROBE)
    gates = dict[str, int]()
    for name in ("begin-quit", "final-release"):
        path = directory / name
        os.mkfifo(path)
        gates[name] = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    log = tmp_path / "pivot.log"
    try:
        with log.open("wb") as output:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(probe_script),
                    str(directory),
                    str(root / "s1" / "state.lmdb" / "pivot-write.lock"),
                    native_watcher_probe.__file__,
                    helpers.PIVOT,
                ],
                cwd=root,
                env=helpers.cli_env(home, TERM="xterm-256color", PYTHONFAULTHANDLER="1"),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
    except BaseException:
        for descriptor in gates.values():
            os.close(descriptor)
        raise
    return _NativeTuiRun(proc, log, directory, gates)


async def _helper_read_rpc_events(
    connection: serve_test_support.Connection, run: _NativeTuiRun, version: int
) -> tuple[int, list[dict[str, object]]]:
    await connection.send(
        {
            "jsonrpc": "2.0",
            "method": "events_since",
            "params": {"version": version},
            "id": "cache-ownership-events",
        }
    )
    reply = await connection.reply()
    with (run.directory / "rpc-events.jsonl").open("a") as output:
        output.write(json.dumps(reply) + "\n")
    result = typing.cast("dict[str, object]", reply["result"])
    entries = typing.cast("list[dict[str, object]]", result["events"])
    return typing.cast("int", result["version"]), [
        typing.cast("dict[str, object]", entry["event"]) for entry in entries
    ]


async def _helper_reload_until_write_open_or_reloaded(
    tmp_path: pathlib.Path, root: pathlib.Path, run: _NativeTuiRun
) -> str:
    version = 0
    completed_run: str | None = None
    with anyio.fail_after(30):
        async with await _helper_connect(root / "s1" / "agent.sock", run) as connection:
            startup_done = False
            while not startup_done:
                version, events = await _helper_read_rpc_events(connection, run, version)
                for event in events:
                    if event["type"] == "stage_completed" and event["stage"] == "test/process":
                        assert event["status"] == "ran", events
                        completed_run = typing.cast("str", event["run_id"])
                        assert completed_run, events
                    if event["type"] == "engine_state_changed" and event["state"] == "idle":
                        startup_done = (
                            completed_run is not None and event["run_id"] == completed_run
                        )
                assert run.proc.poll() is None, run.diagnostics()
                if not startup_done:
                    await anyio.sleep(0.01)
            (run.directory / "startup.json").write_text(
                json.dumps({"run_id": completed_run, "version": version}) + "\n"
            )
            (run.directory / "arm-open").touch()
            helpers.publish_file(
                root / "pipeline.py",
                _reload_pipeline(_RELOAD_STAGES).replace(
                    "pathlib.Path('reload_started')",
                    f"pathlib.Path({str(tmp_path / 'reload_started')!r})",
                ),
                staging=tmp_path,
            )
            while True:
                if (run.directory / "pre-open-entered").exists():
                    return "path_open"
                version, events = await _helper_read_rpc_events(connection, run, version)
                for event in events:
                    if event["type"] == "pipeline_reloaded":
                        assert event["error"] is None, event
                        assert "test/stage_0" in typing.cast("list[str]", event["stages"]), event
                        return "pipeline_reloaded"
                assert run.proc.poll() is None, run.diagnostics()
                await anyio.sleep(0.01)


# Run externally (process signals + native watcher):
# uv run pytest -p no:xdist -p no:cacheprovider -vv --tb=long \
#   packages/pivot/tests/integration/test_state_dir_exit_flush.py::test_quit_saves_a_completed_fingerprint_batch_before_the_reload_writer_opens
# Boundary assumption: StateDB._write_transaction opens s1/state.lmdb/pivot-write.lock via
# pathlib.Path.open("a+b") before acquiring flock; pausing the reload thread there keeps no
# kernel lock held while testing whether completed cache entries remain visible to main-thread exit.
def test_quit_saves_a_completed_fingerprint_batch_before_the_reload_writer_opens(
    tmp_path: pathlib.Path,
) -> None:
    """Quit persists completed caches while a reload is paused before opening its write lock."""
    home, root = _project(tmp_path, "s1")
    (root / "s1").mkdir()
    (root / "state").symlink_to("s1")
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: state\n")
    run = _helper_start_write_open_tui(tmp_path, home, root)
    try:
        _wait_for(run.proc, run.log, (root / "s1" / "agent.sock").exists, "RPC socket")
        readiness = anyio.run(_helper_reload_until_write_open_or_reloaded, tmp_path, root, run)
        (run.directory / "readiness.json").write_text(json.dumps({"source": readiness}) + "\n")
        assert readiness == "path_open", "the reload did not pause before opening its write lock"
        (root / "s2").mkdir()
        relinked = root / "state.relinked"
        relinked.symlink_to("s2")
        relinked.replace(root / "state")
        _helper_quit_inside_native_watch(run)
        sm_count = _cached_keys(root / "s1", b"sm:")
        fp_count = _cached_keys(root / "s1", b"fp:")
        s2_entries = sorted(path.name for path in (root / "s2").iterdir())
        observation = {
            "cli_exit": run.proc.returncode,
            "state_link": os.readlink(root / "state"),
            "s2_entries": s2_entries,
            "sm:": sm_count,
            "fp:": fp_count,
            "readiness": readiness,
        }
        (run.directory / "cache-observation.json").write_text(json.dumps(observation) + "\n")
        output_text = run.log.read_text(errors="replace")
        assert run.proc.returncode == 0, output_text
        assert not s2_entries, observation
        assert sm_count > 0, output_text
        assert fp_count > 0, output_text
    finally:
        run.close()


def test_a_tui_quit_while_the_engine_fingerprints_writes_its_caches_to_its_own_state_dir(
    tmp_path: pathlib.Path,
) -> None:
    """The reload's fingerprint caches go to `s1`, the directory it loaded with, though the
    directory `core.state_dir` names moves to `s2` before the quit's flush. The value names a
    link, re-pointed rather than edited: an edit of `.pivot/config.yaml` reloads a watch session
    into the new directory (L3w), which is a load of its own."""
    home, root = _project(tmp_path, "s1")
    (root / "s1").mkdir()
    (root / "state").symlink_to("s1")
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: state\n")
    log = tmp_path / "pivot.log"
    started = root / "reload_started"
    with log.open("wb") as output:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--tui", "--debounce", "50"],
            cwd=root,
            env=helpers.cli_env(home, TERM="xterm-256color"),
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        _wait_for(proc, log, (root / "data" / "test" / "process.txt").exists, "startup run")
        # The reload re-fingerprints every stage: the engine thread is still doing that when
        # the quit below returns from the command.
        helpers.publish_file(
            root / "pipeline.py", _reload_pipeline(_RELOAD_STAGES), staging=tmp_path
        )
        _wait_for(proc, log, started.exists, "reload")
        (root / "s2").mkdir()
        relinked = root / "state.relinked"
        relinked.symlink_to("s2")
        relinked.replace(root / "state")
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    output_text = log.read_text(errors="replace")
    assert proc.returncode == 0, output_text
    assert not any((root / "s2").iterdir()), sorted(p.name for p in (root / "s2").iterdir())
    assert _cached_keys(root / "s1", b"sm:") > 0, output_text
    assert _cached_keys(root / "s1", b"fp:") > 0, output_text


def test_a_library_caller_that_edits_the_value_before_exit_keeps_its_caches(
    tmp_path: pathlib.Path,
) -> None:
    home, root = _project(tmp_path, "libstate")

    ran = _run_library_caller(tmp_path, home, root, _LIBRARY_CALLER)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert not (root / "otherstate").exists(), sorted(
        p.name for p in (root / "otherstate").iterdir()
    )
    assert _cached_keys(root / "libstate", b"sm:") > 0, ran.stdout + ran.stderr
    assert _cached_keys(root / "libstate", b"fp:") > 0, ran.stdout + ran.stderr


def test_a_library_run_whose_stage_edits_the_value_keeps_later_entries_in_its_dir(
    tmp_path: pathlib.Path,
) -> None:
    """`first -> second`: the engine fingerprints `second` only once `first` has finished, so
    the edited value is on disk when `second`'s entries are produced. They belong to the run,
    which chose `libstate` before `first` ran."""
    home, root = _project(tmp_path, "libstate")
    (root / "pipeline.py").write_text(_CHAIN_PIPELINE)

    ran = _run_library_caller(tmp_path, home, root, _RUN_CALLER)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert not (root / "otherstate").exists(), sorted(
        p.relative_to(root).as_posix() for p in (root / "otherstate").rglob("*")
    )
    # One stage manifest for each of the two stages, and the run's manifest, in libstate.
    assert _cached_keys(root / "libstate", b"sm:") == 2, ran.stdout + ran.stderr
    assert _cached_keys(root / "libstate", b"run:") == 1, ran.stdout + ran.stderr


def test_a_library_run_of_a_longer_chain_keeps_every_entry_in_its_own_state_dir(
    tmp_path: pathlib.Path,
) -> None:
    """`a -> b -> c`, where `a` edits the value: the stages the engine fingerprints after it
    file their AST hashes and manifests in the run's directory, as 0.5.2 and main do."""
    home, root = _project(tmp_path, "libstate")
    (root / "pipeline.py").write_text(_LONGER_CHAIN_PIPELINE)

    ran = _run_library_caller(tmp_path, home, root, _RUN_CALLER)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert not (root / "otherstate").exists(), sorted(
        p.relative_to(root).as_posix() for p in (root / "otherstate").rglob("*")
    )
    counts = {
        prefix: _cached_keys(root / "libstate", prefix) for prefix in (b"fp:", b"sm:", b"run:")
    }
    # Each stage files its own function and its helper, its manifest, and the run files one
    # manifest of its own.
    assert counts == {b"fp:": 6, b"sm:": 3, b"run:": 1}, (counts, ran.stdout + ran.stderr)


def test_a_pipeline_loaded_again_after_an_edit_runs_in_the_new_state_dir(
    tmp_path: pathlib.Path,
) -> None:
    """Each load resolves the value once, so the second pipeline's locks and run go there."""
    home, root = _project(tmp_path, "libstate")

    ran = _run_library_caller(tmp_path, home, root, _RUNS_AFTER_A_NEW_LOAD_CALLER)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert _cached_keys(root / "libstate", b"run:") == 1, ran.stdout + ran.stderr
    assert _cached_keys(root / "otherstate", b"run:") == 1, ran.stdout + ran.stderr
    assert (root / "otherstate" / "stages" / "test" / "process.lock").is_file(), ran.stderr


def test_a_reused_pipeline_refuses_to_run_after_its_state_dir_moves(tmp_path: pathlib.Path) -> None:
    """A loaded pipeline's stages record the directory it loaded with. Once `core.state_dir`
    names another, a run of it refuses, naming both directories, rather than write locks where
    no `pivot gc` reads them; it writes nothing in either directory."""
    home, root = _project(tmp_path, "libstate")

    ran = _run_library_caller(tmp_path, home, root, _REUSED_PIPELINE_CALLER)

    out = " ".join((ran.stdout + ran.stderr).split())
    assert ran.returncode == 0, out
    assert "REFUSED:" in out and "libstate" in out and "otherstate" in out, out
    assert "Load the pipeline again" in out, out
    assert not (root / "otherstate").exists(), sorted(
        p.relative_to(root).as_posix() for p in (root / "otherstate").rglob("*")
    )
    assert _cached_keys(root / "libstate", b"run:") == 1, out


def test_direct_fingerprints_of_one_pipeline_use_the_state_dir_it_loaded_with(
    tmp_path: pathlib.Path,
) -> None:
    """`Pipeline.ensure_fingerprint` of two stages, with the value edited between them: both
    stages file their entries under the directory the pipeline resolved when it loaded."""
    home, root = _project(tmp_path, "libstate")
    (root / "pipeline.py").write_text(_TWO_INDEPENDENT_STAGES)

    ran = _run_library_caller(tmp_path, home, root, _DIRECT_FINGERPRINT_CALLER)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert not (root / "otherstate").exists(), sorted(
        p.relative_to(root).as_posix() for p in (root / "otherstate").rglob("*")
    )
    assert _cached_keys(root / "libstate", b"sm:") == 2, ran.stdout + ran.stderr
    assert _cached_keys(root / "libstate", b"fp:") == 4, ran.stdout + ran.stderr


def test_a_pipeline_loaded_after_an_edit_reads_and_fills_the_new_state_dir_s_caches(
    tmp_path: pathlib.Path,
) -> None:
    """The fingerprint caches are read where a miss would file its entry: the first pipeline's
    directory holds what its lookups found there, and the second pipeline, loaded after the
    edit, finds nothing in `otherstate` and so fills it with entries of its own."""
    home, root = _project(tmp_path, "libstate")
    (root / "pipeline.py").write_text(_TWO_INDEPENDENT_STAGES)

    ran = _run_library_caller(tmp_path, home, root, _FINGERPRINTS_AFTER_A_NEW_LOAD_CALLER)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    for state_dir in ("libstate", "otherstate"):
        assert _cached_keys(root / state_dir, b"sm:") == 2, (state_dir, ran.stderr)
        assert _cached_keys(root / state_dir, b"fp:") == 4, (state_dir, ran.stderr)


# Record the runtime surface with these commands alongside the pytest/JUnit output:
# readlink -f /usr/bin/python3.13
# /usr/bin/python3.13 -VV
# uv run python -c 'import importlib.metadata as m; print(m.version("lmdb"))'
# uv run python -c 'import importlib.metadata as m; print(m.version("watchfiles"))'
# uv run python -c 'import lmdb, watchfiles; print(lmdb.__file__, watchfiles.__file__)'
# case_file=packages/pivot/tests/integration/test_state_dir_exit_flush.py
# uv run pytest -p no:xdist -p no:cacheprovider -vv --tb=long \
#   "$case_file::test_aborted_reload_preserves_completed_manifest_candidates" \
#   "$case_file::test_successful_reload_keeps_its_replacement_manifest_candidate" \
#   "$case_file::test_reload_pins_manifest_state_before_import" \
#   "$case_file::test_refused_config_reload_preserves_completed_manifest_candidates"


def _helper_run_manifest_reload(
    tmp_path: pathlib.Path, home: pathlib.Path, root: pathlib.Path, arguments: list[str]
) -> manifest_reload_probe.ReloadEvidence:
    # Isolate the intentionally abandoned import, including its import hooks, from pytest.
    source = (
        "import runpy\n"
        "import sys\n\n"
        f"sys.argv.extend({arguments!r})\n"
        f"runpy.run_path({manifest_reload_probe.__file__!r}, run_name='__main__')\n"
    )
    ran = _run_library_caller(tmp_path, home, root, source)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    return typing.cast(
        "manifest_reload_probe.ReloadEvidence",
        json.loads((tmp_path / "manifest-evidence.json").read_text()),
    )


@pytest.mark.parametrize(
    ("storage", "outcome", "reload_count"),
    [
        pytest.param("buffered", "cancelled", 0, id="buffered-cancelled"),
        pytest.param("buffered", "rejected", 1, id="buffered-rejected"),
        pytest.param("persisted", "cancelled", 0, id="persisted-cancelled"),
        pytest.param("persisted", "rejected", 1, id="persisted-rejected"),
    ],
)
def test_aborted_reload_preserves_completed_manifest_candidates(
    tmp_path: pathlib.Path, storage: str, outcome: str, reload_count: int
) -> None:
    home, root = _project(tmp_path, "state")
    (root / "s1").mkdir()
    (root / "s2").mkdir()
    (root / "state").symlink_to("s1")

    evidence = _helper_run_manifest_reload(tmp_path, home, root, [outcome, storage, ""])

    original = evidence["original"]
    assert not evidence["import_returned"], "the blocked import must not be released for quit"
    assert not evidence["completions"], "an aborted import cannot produce a replacement run"
    assert len(evidence["reloads"]) == reload_count, evidence["reloads"]
    assert all(
        event["error"] is not None and "rejected before replacement" in event["error"]
        for event in evidence["reloads"]
    ), evidence["reloads"]
    assert original["producing_directory"] == str(root / "s1")
    assert evidence["after_flush"] == original, evidence
    with state.StateDB(root / "s1", readonly=True) as db:
        assert db.get_raw(bytes.fromhex(original["key"])) == bytes.fromhex(original["value"])
    assert not any((root / "s2").iterdir()), sorted((root / "s2").iterdir())


@pytest.mark.parametrize(
    "storage",
    [
        pytest.param("buffered", id="buffered"),
        pytest.param("persisted", id="persisted"),
    ],
)
def test_refused_config_reload_preserves_completed_manifest_candidates(
    tmp_path: pathlib.Path, storage: str
) -> None:
    home, root = _project(tmp_path, "libstate")
    (root / "s2").mkdir()

    evidence = _helper_run_manifest_reload(tmp_path, home, root, ["config-refused", storage, ""])

    assert len(evidence["reloads"]) == 1, evidence["reloads"]
    assert evidence["reloads"][0]["stages"] == ["test/process"], evidence["reloads"]
    error = evidence["reloads"][0]["error"]
    assert error is not None, evidence["reloads"]
    assert str(root / ".pivot" / "config.yaml") in error, error
    assert not (root / "import_started").exists(), "a config refusal must precede user import"
    assert not evidence["started"], evidence["started"]
    assert not evidence["completions"], evidence["completions"]
    assert not (root / "data" / "test" / "process.txt").exists()
    original = evidence["original"]
    assert original["producing_directory"] == str(root / "libstate")
    assert evidence["after_flush"] == original, evidence
    with state.StateDB(root / "libstate", readonly=True) as db:
        assert db.get_raw(bytes.fromhex(original["key"])) == bytes.fromhex(original["value"])
    assert not any((root / "s2").iterdir()), sorted((root / "s2").iterdir())


def test_successful_reload_keeps_its_replacement_manifest_candidate(
    tmp_path: pathlib.Path,
) -> None:
    home, root = _project(tmp_path, "libstate")

    evidence = _helper_run_manifest_reload(tmp_path, home, root, ["successful", "persisted", ""])

    original = evidence["original"]
    replacement = evidence["before_flush"]
    assert replacement is not None, "ordinary reload must flush its newly computed candidate"
    assert replacement["key"] == original["key"], "the helper edit must replace the same key"
    assert replacement["value"] != original["value"]
    assert replacement["manifest"] != original["manifest"]
    assert replacement["sources"]["stage_helpers.py"] != original["sources"]["stage_helpers.py"]
    assert replacement["producing_directory"] == str(root / "libstate")
    assert evidence["after_flush"] == replacement, evidence
    assert len(evidence["reloads"]) == 1, evidence["reloads"]
    assert evidence["reloads"][0]["error"] is None, evidence["reloads"]
    assert evidence["reloads"][0]["stages_modified"] == ["test/process"]
    assert [(event["stage"], event["status"]) for event in evidence["completions"]] == [
        ("test/process", "ran")
    ], evidence["completions"]
    assert (root / "data" / "test" / "process.txt").read_text() == "replacement:FIRST\n"
    with state.StateDB(root / "libstate", readonly=True) as db:
        assert db.get_raw(bytes.fromhex(original["key"])) == bytes.fromhex(replacement["value"])


@pytest.mark.parametrize(
    ("initial_config", "producing_directory", "change"),
    [
        pytest.param("{}\n", ".pivot", "config", id="default-config-edit"),
        pytest.param("core:\n  state_dir: s1\n", "s1", "config", id="configured-config-edit"),
        pytest.param("core:\n  state_dir: state\n", "s1", "symlink", id="configured-symlink-move"),
    ],
)
def test_reload_pins_manifest_state_before_import(
    tmp_path: pathlib.Path, initial_config: str, producing_directory: str, change: str
) -> None:
    home, root = _project(tmp_path, ".pivot")
    (root / ".pivot" / "config.yaml").write_text(initial_config)
    (root / "s1").mkdir()
    (root / "s2").mkdir()
    (root / "state").symlink_to("s1")

    evidence = _helper_run_manifest_reload(tmp_path, home, root, ["pin", "persisted", change])

    original = evidence["original"]
    fresh = evidence["before_flush"]
    assert fresh is not None, "the post-change stage must produce a candidate in the pinned dir"
    assert fresh["key"] != original["key"], "an old retained candidate cannot prove pinning"
    assert bytes.fromhex(fresh["key"]).startswith(b"sm:test/fresh\0")
    assert fresh["sources"]["pipeline.py"] != original["sources"]["pipeline.py"]
    assert fresh["producing_directory"] == str(root / producing_directory)
    assert evidence["after_flush"] == fresh, evidence
    assert len(evidence["reloads"]) == 1, evidence["reloads"]
    assert evidence["reloads"][0]["error"] is None, evidence["reloads"]
    assert evidence["reloads"][0]["stages_added"] == ["test/fresh"]
    assert evidence["reloads"][0]["stages_removed"] == ["test/process"]
    assert not evidence["completions"], "the old target must disappear without starting a run"
    with state.StateDB(root / producing_directory, readonly=True) as db:
        assert db.get_raw(bytes.fromhex(fresh["key"])) == bytes.fromhex(fresh["value"])
    assert not any((root / "s2").iterdir()), sorted((root / "s2").iterdir())
