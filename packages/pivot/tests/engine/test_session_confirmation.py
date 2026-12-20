"""A stage's cached fingerprint keeps no worker-origin confirmation past a write of the run.

The program that runs Pivot holds namespace package ``sc_pp.ns`` inside regular package ``sc_pp``.
The ``__init__`` of ``sc_pp`` in ``liba`` reads ``mode.txt`` with a plain ``open`` and extends its
``__path__`` over ``libb`` only where that read gives ``extend``, so a worker imports ``sc_pp.ns``
with two portions or with one. A stage that covers ``sc_pp.ns`` is checked in its fingerprint
(``loaded_source.check_worker_imports``) by a new interpreter started as a worker starts, whose read
of ``mode.txt`` nothing records. A write of the run that changes ``mode.txt`` after the registry
cached such a fingerprint makes the next use of it confirm again, which now refuses the stage.

The session rows run the engine in this process as a watch session does: its snapshot fingerprints
every stage while ``mode.txt`` gives ``extend``, then its run restores p/mk's output (``CFR1``) or
runs p/mk, which publishes it (``CFR1P``), writing ``plain`` there, and p/use's settle must not
take the snapshot's confirmation: the run refuses p/use, as a one-shot ``pivot repro`` does. Where
the write leaves ``mode.txt``'s bytes as they were (``CFR0``, ``CFR0P``), p/use skips after a
restore of the edited ``other.txt``, and runs after a publication, which changed ``other.txt``."""

from __future__ import annotations

import functools
import importlib
import os
import sys
from typing import TYPE_CHECKING

import anyio
import pytest

from pivot import exceptions, loaded_source, stage_code
from pivot.engine import engine, sinks, sources
from pivot.storage import run_writes
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterator

    from pivot import api
    from pivot.engine.types import StageCompleted
    from pivot.registry import PipelineLike

_REFUSAL = "a worker would import"
_INIT = """\
import pathlib
import pkgutil

if pathlib.Path({mode!r}).read_text() == "extend":
    __path__ = pkgutil.extend_path(__path__, __name__)
"""
_EXTENDING = "import pkgutil\n\n__path__ = pkgutil.extend_path(__path__, __name__)\n"
_USE_ONLY = """\
import sc_pp.ns.x
from pivot import Pipeline, stage


@stage
def use() -> str:
    return sc_pp.ns.x.f("x")


with Pipeline("p") as pipeline:
    use()
"""
_PIPELINE = """\
from typing import Annotated

import sc_pp.ns.x
from pivot import Pipeline, directory, stage


@stage
def mk() -> Annotated[dict[str, str], directory]:
    return {{"mode.txt": sc_pp.ns.x.f({mode!r}), "other.txt": {other!r}}}


@stage
def use(parts: dict[str, str]) -> str:
    return sc_pp.ns.x.f("x") + str(len(parts))


with Pipeline("p") as pipeline:
    use(mk())
"""
_HOLDER = """\
import sc_pp.ns
from pivot import Pipeline

with Pipeline("holder") as pipeline:
    pass
"""


def _helper_libraries(base: pathlib.Path, mode: pathlib.Path) -> list[str]:
    """``sc_pp`` in ``liba``, whose ``__init__`` reads ``mode``, and in ``libb``, whose
    ``__init__`` always extends; each holds a portion of ``sc_pp.ns``. The search path entries,
    ``liba`` first."""
    liba, libb = base / "liba", base / "libb"
    (liba / "sc_pp" / "ns").mkdir(parents=True)
    (liba / "sc_pp" / "__init__.py").write_text(_INIT.format(mode=str(mode)))
    (liba / "sc_pp" / "ns" / "x.py").write_text("def f(value):\n    return value\n")
    (libb / "sc_pp" / "ns").mkdir(parents=True)
    (libb / "sc_pp" / "__init__.py").write_text(_EXTENDING)
    (libb / "sc_pp" / "ns" / "bmod.py").write_text("VALUE = 1\n")
    return [str(liba), str(libb)]


@pytest.fixture
def hold(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[list[str]], None]]:
    """Hold ``sc_pp.ns`` as a program that loaded it before it ran Pivot: `hold(entries)` puts
    ``entries`` first on `sys.path` and imports it with them, by discovering another pipeline
    that imports it, as a notebook that loaded one pipeline before another does. Its import
    session records the source of ``sc_pp``, which a module this process imported itself after
    it started would lack. The confirmation caches start empty, and every module of ``sc_pp`` is
    removed again once the test ends."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    monkeypatch.setattr(loaded_source, "_confirmed_held", type(loaded_source._confirmed_held)())

    def held(entries: list[str]) -> None:
        for entry in reversed(entries):
            monkeypatch.syspath_prepend(entry)
        importlib.invalidate_caches()
        helpers.discover_project(tmp_path / "holder", monkeypatch, {}, _HOLDER)
        assert len(list(sys.modules["sc_pp.ns"].__path__)) == 2, "the program holds both portions"

    yield held
    for name in [name for name in sys.modules if name.partition(".")[0] == "sc_pp"]:
        del sys.modules[name]


def _helper_replace(file: pathlib.Path, text: str) -> None:
    # A committed output can be a read-only link of its cache object.
    file.unlink()
    file.write_text(text)


def _helper_ensure(pipeline: PipelineLike, root: pathlib.Path) -> None:
    del root
    pipeline.ensure_fingerprint("p/use")


def _helper_stage_code(pipeline: PipelineLike, root: pathlib.Path) -> None:
    stage_code.stage_code(pipeline, pipeline.get_stage("p/use"), root, foresee=None)


@pytest.mark.parametrize(
    ("written", "refused"),
    [
        pytest.param("plain", True, id="write-changes-a-file-the-confirmation-read"),
        pytest.param("extend", False, id="write-leaves-its-bytes"),
    ],
)
@pytest.mark.parametrize(
    "use",
    [
        pytest.param(_helper_ensure, id="ensure_fingerprint"),
        pytest.param(_helper_stage_code, id="stage_code"),
    ],
)
def test_a_cached_fingerprint_confirms_again_after_a_write_of_the_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[list[str]], None],
    use: Callable[[PipelineLike, pathlib.Path], None],
    written: str,
    refused: bool,
) -> None:
    """The first use of p/use's fingerprint confirms both portions of ``sc_pp.ns`` and caches
    it. The run then writes ``mode.txt`` and notes the write: where it now holds ``plain``, the
    next use confirms again, and the worker's one portion refuses the stage; where it holds the
    same bytes, the stage is allowed again."""
    mode = tmp_path / "mode.txt"
    mode.write_text("extend")
    hold(_helper_libraries(tmp_path, mode))
    pipeline = helpers.discover_project(tmp_path, monkeypatch, {}, _USE_ONLY)
    root = tmp_path / "project"
    use(pipeline, root)

    _helper_replace(mode, written)
    run_writes.disk_written()

    if refused:
        with pytest.raises(exceptions.PivotError, match=_REFUSAL):
            use(pipeline, root)
    else:
        use(pipeline, root)


def _helper_session_project(
    tmp_path: pathlib.Path, locked: str, entries: list[str]
) -> pathlib.Path:
    """The project at ``tmp_path/project``: p/mk and p/use run once by ``pivot repro`` in a
    process that holds nothing, p/mk writing ``mode.txt`` holding ``locked``. Before that run
    ``mode.txt`` holds ``plain``, so ``sc_pp`` extends nothing there."""
    root, home = helpers.git_project(tmp_path)
    mode = root / "data" / "p" / "mk" / "mode.txt"
    mode.parent.mkdir(parents=True)
    mode.write_text("plain")
    (root / "pipeline.py").write_text(_PIPELINE.format(mode=locked, other="o"))
    env: dict[str, str | None] = {
        "PYTHONPATH": os.pathsep.join([*entries, os.environ.get("PYTHONPATH", "")]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    helpers.ok(helpers.run_pivot(root, home, "repro", extra_env=env))
    return root


async def _helper_snapshot_then_run(pipeline: api.PipelineLike) -> dict[str, StageCompleted]:
    """In one engine, as a watch session starts: its snapshot of every stage's fingerprint, then
    a run of every stage."""
    async with engine.Engine(pipeline=pipeline) as eng:
        await eng._fingerprint_watched_stages()
        collector = sinks.ResultCollectorSink()
        eng.add_sink(collector)
        eng.add_source(
            sources.OneShotSource(stages=None, force=False, reason="test", checkout_missing=False)
        )
        await eng.run(exit_on_completion=True)
        return await collector.get_results()


@pytest.mark.parametrize(
    ("write", "changes"),
    [
        pytest.param("restore", True, id="CFR1-session-restore-changes-a-file-read-by-open"),
        pytest.param("restore", False, id="CFR0-session-restore-leaves-a-file-read-by-open"),
        pytest.param("publish", True, id="CFR1P-session-publication-changes-a-file-read-by-open"),
        pytest.param("publish", False, id="CFR0P-session-publication-leaves-a-file-read-by-open"),
    ],
)
def test_a_session_confirms_again_after_its_run_writes_a_file_the_confirmation_read(
    tmp_path: pathlib.Path,
    hold: Callable[[list[str]], None],
    write: str,
    changes: bool,
) -> None:
    """``mode.txt`` gives ``extend`` when the session starts, so this process holds ``sc_pp.ns``
    with both portions and the snapshot's checks of p/mk and p/use confirm the same. The run
    then restores p/mk's output (it was edited) or publishes it (p/mk's code changed, so it
    runs). Where p/mk's lock holds ``plain``, that write changes ``mode.txt``, and p/use's settle
    must confirm again: the run refuses p/use. Where p/mk writes the bytes ``mode.txt`` already
    holds, p/use skips after a restore of the edited ``other.txt``, and runs after a publication,
    which changed ``other.txt``."""
    locked = "plain" if changes else "extend"
    mode = tmp_path / "project" / "data" / "p" / "mk" / "mode.txt"
    entries = _helper_libraries(tmp_path, mode)
    root = _helper_session_project(tmp_path, locked, entries)
    if write == "publish":
        (root / "pipeline.py").write_text(_PIPELINE.format(mode=locked, other="o2"))
    if changes:
        _helper_replace(mode, "extend")
    else:
        _helper_replace(mode.parent / "other.txt", "edited")
    hold(entries)

    with agreement._loaded(root) as pipeline:
        results = anyio.run(functools.partial(_helper_snapshot_then_run, pipeline))

    shown = {stage: (row.get("outcome"), row["reason"]) for stage, row in results.items()}
    assert results["p/mk"].get("outcome") == ("restore" if write == "restore" else "run"), shown
    assert mode.read_text() == locked
    if changes:
        assert results["p/use"].get("outcome") == "cannot_run", shown
        assert _REFUSAL in results["p/use"]["reason"], shown
    else:
        assert results["p/use"].get("outcome") == ("skip" if write == "restore" else "run"), shown
