"""`pivot repro` stopped by Ctrl-C (SIGINT) while a stage's settle waits for a lock that another
process holds (an artifact lock, or the cache's naming lock a collection holds): the run stops
within a bound, and leaves no artifact lock and no naming lock of the cache held."""

from __future__ import annotations

import contextlib
import fcntl
import os
import pathlib
import signal
import subprocess
import time
from typing import TYPE_CHECKING, NamedTuple

import pytest

from pivot import api, discovery, types
from pivot.storage import artifact_lock, naming
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def held() -> str:
    return "held"


@stage
def other() -> str:
    return "other"


with Pipeline("p") as pipeline:
    held()
    other()
"""


class _Output(NamedTuple):
    key: str
    """The artifact lock key."""
    path: pathlib.Path
    """The workspace path."""


def _output(root: pathlib.Path, stage_name: str) -> _Output:
    """``stage_name``'s one output, from the pipeline at ``root``."""
    with pytest.MonkeyPatch.context() as patch, api.project_scope(root):
        patch.chdir(root)
        patch.syspath_prepend(str(root))
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"
        (out,) = pipeline.get_stage(stage_name)["outs"]
        path = root / helpers.get_output_path(stage_name, pipeline=pipeline)
        return _Output(types.identity_key(out.identity), path)


def _completed(stdout: pathlib.Path) -> set[str]:
    """Each stage the `--jsonl` run writing ``stdout`` has reported complete so far."""
    return {
        event["stage"]
        for event in helpers.jsonl_events(stdout.read_text())
        if event["type"] == "stage_complete"
    }


def _held_lock_files(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    """Each of ``paths`` that exists and on which a process holds a lock: an exclusive one
    cannot be taken at once."""
    held = list[pathlib.Path]()
    for path in paths:
        if not path.exists():
            continue
        fd = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            held.append(path)
        finally:
            os.close(fd)
    return held


@contextlib.contextmanager
def _collecting(cache_dir: pathlib.Path) -> Iterator[None]:
    """Hold the cache's collection lock, its naming turnstile and its naming lock exclusively, in
    gc's order, as `pivot gc` holds them while it deletes."""
    paths = (naming.register_root(cache_dir) / naming.GC_LOCK, *naming.naming_lock_paths(cache_dir))
    with contextlib.ExitStack() as held:
        for path in paths:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
            held.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield


def _logs(stdout: pathlib.Path, stderr: pathlib.Path) -> str:
    return stdout.read_text() + stderr.read_text()


def _wait_until(
    done: Callable[[], bool],
    proc: subprocess.Popen[bytes],
    stdout: pathlib.Path,
    stderr: pathlib.Path,
) -> None:
    """Wait, at most 60 s, until ``done``, the run ``proc`` (writing ``stdout`` and ``stderr``)
    still going."""
    deadline = time.monotonic() + 60
    while not done():
        assert proc.poll() is None, _logs(stdout, stderr)
        assert time.monotonic() < deadline, _logs(stdout, stderr)
        time.sleep(0.1)


def test_ctrl_c_stops_a_run_whose_settle_waits_for_an_artifact_lock(tmp_path: pathlib.Path) -> None:
    """Another process holds WRITE on p/held's output, so p/held's settle waits for READ on it
    while p/other runs. Ctrl-C then ends the run within 20 s, long before that process lets go,
    with p/held never completed."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / ".pivot" / "locks").mkdir()
    holder = artifact_lock.LocalFlockLockService(root / ".pivot" / "locks").acquire_many(
        [
            artifact_lock.LockRequest(
                key=_output(root, "p/held").key, mode=artifact_lock.LockMode.WRITE
            )
        ]
    )
    stdout = tmp_path / "repro.stdout"
    stderr = tmp_path / "repro.stderr"
    with stdout.open("wb") as out, stderr.open("wb") as err:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--jsonl"],
            cwd=root,
            env=helpers.cli_env(home),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
        )
    try:
        deadline = time.monotonic() + 60
        while "p/other" not in _completed(stdout) and time.monotonic() < deadline:
            assert proc.poll() is None, stdout.read_text() + stderr.read_text()
            time.sleep(0.1)
        seen = _completed(stdout)
        assert seen == {"p/other"}, stdout.read_text() + stderr.read_text()

        proc.send_signal(signal.SIGINT)
        stopped_at = time.monotonic()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=20)
        stopped_in = time.monotonic() - stopped_at
        still_running = proc.poll() is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
        holder.release()

    logs = stdout.read_text() + stderr.read_text()
    assert not still_running, f"the run went on {stopped_in:.1f} s after Ctrl-C:\n{logs}"
    assert "p/held" not in _completed(stdout), logs
    held = _held_lock_files(
        [
            *(root / ".pivot" / "locks").iterdir(),
            *naming.naming_lock_paths(root / ".pivot" / "cache"),
        ]
    )
    assert held == [], f"a lock stays held after the run stopped: {held}"


def test_ctrl_c_stops_a_run_whose_settle_waits_for_the_naming_lock(tmp_path: pathlib.Path) -> None:
    """p/held's output is gone, so its settle restores it from the cache, registering the project
    in a naming unit first. A stand-in for `pivot gc` holds the cache's collection lock, turnstile
    and naming lock exclusively, so that unit waits. Ctrl-C then ends the run within 20 s, long
    before the collection lets go, with p/held never completed.

    Another process holds WRITE on p/held's output until p/other completed, after the run's start
    registered the project, and the collection holds its locks; Ctrl-C comes once p/held's settle
    holds that artifact lock, past its wait for it."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    held = _output(root, "p/held")
    held.path.unlink()
    locks = root / ".pivot" / "locks"
    holder = artifact_lock.LocalFlockLockService(locks).acquire_many(
        [artifact_lock.LockRequest(key=held.key, mode=artifact_lock.LockMode.WRITE)]
    )
    artifact_locks = list(locks.iterdir())
    cache_dir = root / ".pivot" / "cache"
    stdout = tmp_path / "repro.stdout"
    stderr = tmp_path / "repro.stderr"
    with stdout.open("wb") as out, stderr.open("wb") as err:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--jsonl"],
            cwd=root,
            env=helpers.cli_env(home),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
        )
    try:
        _wait_until(lambda: "p/other" in _completed(stdout), proc, stdout, stderr)
        assert _completed(stdout) == {"p/other"}, _logs(stdout, stderr)
        with _collecting(cache_dir):
            holder.release()
            _wait_until(lambda: _held_lock_files(artifact_locks) != [], proc, stdout, stderr)

            proc.send_signal(signal.SIGINT)
            stopped_at = time.monotonic()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=20)
            stopped_in = time.monotonic() - stopped_at
            still_running = proc.poll() is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
        holder.release()

    logs = _logs(stdout, stderr)
    assert not still_running, f"the run went on {stopped_in:.1f} s after Ctrl-C:\n{logs}"
    assert "p/held" not in _completed(stdout), logs
    left = _held_lock_files(
        [
            *locks.iterdir(),
            naming.register_root(cache_dir) / naming.GC_LOCK,
            *naming.naming_lock_paths(cache_dir),
        ]
    )
    assert left == [], f"a lock stays held after the run stopped: {left}"
