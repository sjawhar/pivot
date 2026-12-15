"""`pivot repro` stopped by Ctrl-C (SIGINT) while a stage's settle waits for an artifact lock that
another process holds: the run stops within a bound, and leaves no artifact lock and no naming
lock of the cache held."""

from __future__ import annotations

import contextlib
import fcntl
import os
import pathlib
import signal
import subprocess
import time

import pytest

from pivot import api, discovery, types
from pivot.storage import artifact_lock, naming
from tests import helpers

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


def _output_key(root: pathlib.Path, stage_name: str) -> str:
    """The artifact lock key of ``stage_name``'s one output, from the pipeline at ``root``."""
    with pytest.MonkeyPatch.context() as patch, api.project_scope(root):
        patch.chdir(root)
        patch.syspath_prepend(str(root))
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"
        (out,) = pipeline.get_stage(stage_name)["outs"]
        return types.identity_key(out.identity)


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
                key=_output_key(root, "p/held"), mode=artifact_lock.LockMode.WRITE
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
