from __future__ import annotations

import errno
import fcntl
import functools
import logging
import os
import pathlib
import shutil
import stat
from typing import TYPE_CHECKING

import pytest

from conftest import isolated_pivot_dir
from pivot import cli, config, discovery, exceptions, orphans, status, types
from pivot import state_dir as state_dir_mod
from pivot.executor import settle
from pivot.storage import artifact_lock, cache, lock, ownership, state, workspace
from pivot.storage import store as store_mod
from tests.cli import map_removal_project

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    import click.testing

    from pivot import registry

# p/cut, p/pack and p/look are mapped over p/plan's files: p/cut writes a plot under plots/p,
# where no other stage writes, p/pack a directory, beside which its instances commit a listing,
# and p/look reads the path SEEN names beside its key's file
_PIPELINE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(
    entry: dict[str, int],
) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"cut": entry["value"] * 2}


@stage
def pack(
    entry: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"entry.yaml": entry}


@stage
def look(entry: dict[str, int], seen: pathlib.Path) -> dict[str, int]:
    return {"value": entry["value"], "seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    cut(pipeline.map(planned))
    pack(pipeline.map(planned))
    look(pipeline.map(planned), pipeline.input("seen", path="SEEN", t=pathlib.Path))
"""

_LOOK = '    look(pipeline.map(planned), pipeline.input("seen", path="SEEN", t=pathlib.Path))\n'
_CUT = "    cut(pipeline.map(planned))\n"
# ``_PIPELINE`` with p/look registered before p/cut and p/pack, so the run expands it first
_LOOK_FIRST = _PIPELINE.replace(_LOOK, "").replace(_CUT, _LOOK + _CUT)

_ORPHANS_FILE = "data/p/pack@x/entry.yaml"
_ORPHANS_DIRECTORY = "plots/p"

_KEPT = frozenset({"p/pack@a", "p/pack@b"})
_ALL = _KEPT | {"p/pack@x"}


def _gone(directory: pathlib.Path) -> None:
    """Remove the directory output at ``directory``, which a checkout can make a symlink."""
    if directory.is_symlink():
        directory.unlink()
    elif directory.exists():
        shutil.rmtree(directory)


def _plan_files(root: pathlib.Path, keys: Collection[str]) -> None:
    """p/plan's input and output on disk for ``keys``, as its run writes them."""
    output = root / "data" / "p" / "plan"
    _gone(output)
    output.mkdir(parents=True)
    raw = root / "data" / "raw" / "plan.yaml"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(f"{key}: 1\n" for key in sorted(keys)))
    for key in keys:
        (output / f"{key}.yaml").write_text("value: 1\n")


def _committed(
    runner: click.testing.CliRunner,
    root: pathlib.Path,
    seen: str = _ORPHANS_FILE,
    text: str = _PIPELINE,
) -> registry.PipelineLike:
    """``text``, ``_PIPELINE`` by default, p/look reading ``seen``, with p/plan, p/cut and p/pack
    committed over keys a, b and x (`pivot commit`, which runs nothing), then p/plan committed
    again over keys a and b alone, which expands nothing: p/cut@x and p/pack@x keep their locks
    and outputs, and their key left p/plan's listing. No p/look instance is committed. The
    pipeline as loaded."""
    (root / "pipeline.py").write_text(text.replace("SEEN", seen))
    _plan_files(root, ("a", "b", "x"))
    plots = root / "plots" / "p"
    plots.mkdir(parents=True)
    for key in ("a", "b", "x"):
        (plots / f"cut@{key}.yaml").write_text("cut: 2\n")
        output = root / "data" / "p" / f"pack@{key}"
        output.mkdir(parents=True)
        (output / "entry.yaml").write_text("value: 1\n")
    for target in ("p/plan", "p/cut", "p/pack"):
        committed = runner.invoke(cli.cli, ["commit", target])
        assert committed.exit_code == 0, committed.output
    assert map_removal_project.instance_files(root, "p/pack@x") == [
        "p/pack@x.lock",
        "p/pack@x=.listing",
    ]
    _plan_files(root, ("a", "b"))
    recommitted = runner.invoke(cli.cli, ["commit", "p/plan"])
    assert recommitted.exit_code == 0, recommitted.output
    pipeline = discovery.discover_pipeline(project_root=root)
    assert pipeline is not None, "the project defines a pipeline"
    return pipeline


def _producer_keys(root: pathlib.Path, pipeline: registry.PipelineLike) -> list[tuple[str, str]]:
    """The keys of p/plan's directory by the lock it has now, as the run reads them again."""
    state_dir = root / ".pivot"
    return orphans.current_keys(
        pipeline.get_template("p/pack")["source"],
        pipeline.get_stage("p/plan"),
        default_state_dir=state_dir,
        cache_dir=state_dir / "cache" / "files",
    )


def _foreseen(root: pathlib.Path, pipeline: registry.PipelineLike) -> orphans.RemovalWrites:
    """A prediction's writes of a removal: each foreseen, with no write bit set before."""
    return orphans.RemovalWrites(
        status._make_workspace_store(pipeline),
        foresight=settle.Foresight(
            cache.Published(root / ".pivot" / "cache" / "files"),
            cache.ForeseenRestores({}, workspace.Foreseen.empty(), root / ".pivot"),
        ),
    )


def _made(pipeline: registry.PipelineLike) -> orphans.RemovalWrites:
    """The run's writes of a removal: each made."""
    return orphans.RemovalWrites(status._make_workspace_store(pipeline), foresight=None)


def _to_remove(
    root: pathlib.Path,
    pipeline: registry.PipelineLike,
    planned: Collection[str],
    *,
    no_commit: bool = False,
    writes: orphans.RemovalWrites | None = None,
) -> list[str]:
    """The instances of p/pack an expansion over ``planned`` removes (``orphans_to_remove``),
    p/plan's READ held through ``writes``, a prediction's (``_foreseen``) by default."""
    state_dir = root / ".pivot"
    with orphans.orphans_to_remove(
        pipeline.get_template("p/pack"),
        pipeline.get_stage("p/plan"),
        planned,
        functools.partial(_producer_keys, root, pipeline),
        writes=_foreseen(root, pipeline) if writes is None else writes,
        removes=not no_commit,
        project_root=root,
        default_state_dir=state_dir,
        cache_dir=state_dir / "cache" / "files",
    ) as orphaned:
        return orphaned


def _removal(
    root: pathlib.Path,
    pipeline: registry.PipelineLike,
    writes: orphans.RemovalWrites,
) -> orphans.OrphanRemoval | None:
    """The removal of p/pack@x as the shared decision gives it, its writes made or foreseen
    through ``writes``."""
    state_dir = root / ".pivot"
    files = state_dir / "cache" / "files"
    return orphans.orphan_removal(
        pipeline.get_template("p/pack")["info"],
        "p/pack@x",
        orphans.KEY_LEFT_THE_PLAN,
        writes=writes,
        project_root=root,
        cache_dir=files,
        default_state_dir=state_dir,
        published=cache.Published(files),
    )


def _warned_removal(
    root: pathlib.Path,
    pipeline: registry.PipelineLike,
    writes: orphans.RemovalWrites,
    caplog: pytest.LogCaptureFixture,
) -> tuple[orphans.OrphanRemoval | None, list[str]]:
    """``_removal`` through ``writes``, and each warning it gave."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
        removal = _removal(root, pipeline, writes)
    return removal, _warnings(caplog)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Each warning the shared decision gave."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "pivot.orphans" and record.levelno >= logging.WARNING
    ]


def test_an_orphan_goes_with_its_outputs_and_files(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Key x left p/plan's listing: the expansion over a and b removes p/pack@x, its output and
    the lock and listing beside it. The prediction's removal foresees its output's file, the
    output, then the listing and the lock deleted, each read as gone through the walk's view,
    and writes nothing."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        writes = _foreseen(root, pipeline)

        with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
            orphaned = _to_remove(root, pipeline, _KEPT)
            removal = _removal(root, pipeline, writes)

        output = root / "data" / "p" / "pack@x"
        files = [
            lock.get_stages_dir(root / ".pivot") / "p" / name
            for name in ("pack@x=.listing", "pack@x.lock")
        ]
        assert orphaned == ["p/pack@x"]
        assert removal is not None, _warnings(caplog)
        assert [writes.view.lexists(path) for path in (output / "entry.yaml", output, *files)] == [
            False
        ] * 4
        assert removal.paths == [output]
        assert removal.state_dir == root / ".pivot"
        assert removal.files == files
        assert removal.record_dirs == []
        assert _warnings(caplog) == []
        assert (output / "entry.yaml").is_file()
        assert map_removal_project.instance_files(root, "p/pack@x") != []


def test_a_directory_the_run_made_in_an_orphan_it_removes_is_made_again_for_a_write(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """The run made a directory inside p/pack@x's output (``config.make_dirs``), which it then
    makes no more; its removal of p/pack@x takes that directory, so it forgets what it made
    (``config.forget_made_dirs``), and a write there afterwards finds the directory made again,
    as before the run remembered any."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        inside = root / "data" / "p" / "pack@x" / "sub"
        token = state_dir_mod.begin_invocation(report=False)
        try:
            config.forget_made_dirs()
            config.make_dirs(inside)
            removal = _removal(root, pipeline, _made(pipeline))
            removed = not inside.parent.exists()
            config.make_dirs(inside)
            (inside / "written.yaml").write_text("value: 2\n")
        finally:
            state_dir_mod.end_invocation(token)

        assert removal is not None, "the run removes p/pack@x"
        assert removed, "the removal takes the output that held the directory"
        assert (inside / "written.yaml").read_text() == "value: 2\n"


@pytest.mark.usefixtures("set_project_root")
def test_an_orphans_later_output_remakes_the_restore_lock_directory_an_earlier_output_removed(
    tmp_path: pathlib.Path,
) -> None:
    """The first output contains the instance's restore locks. Removing it deletes the lock
    directory while the run still remembers making it; the second output's lock open must
    remake that directory before the removal can finish."""
    first = tmp_path / "data" / "a"
    second = tmp_path / "data" / "z"
    state_dir = first / "state"
    locks = state_dir / "locks"
    first.mkdir(parents=True)
    second.write_text("stage output\n")
    published = cache.Published(None)
    claims = ownership.StageClaims(
        locked={},
        no_commit={},
        recorder=None,
        cache_dir=None,
        published=published,
        view=workspace.DISK,
    )
    plan = orphans.OrphanRemoval([first, second], claims, [], [], state_dir)
    store = store_mod.WorkspaceStore(tmp_path, "pipe", {})
    token = state_dir_mod.begin_invocation(report=False)
    try:
        config.forget_made_dirs()
        config.make_dirs(locks)
        orphans.RemovalWrites(store, foresight=None).remove_outputs("pipe/stage@old", plan)
    finally:
        state_dir_mod.end_invocation(token)

    assert not second.exists()
    assert locks.is_dir()
    assert not (first / "state" / "stages").exists()


def test_a_key_the_producers_listing_holds_now_is_kept(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """The plan names keys a and b, but p/plan's lock, read again, still lists x: another run
    brought x back, so the expansion keeps p/pack@x."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        _plan_files(root, ("a", "b", "x"))
        recommitted = runner.invoke(cli.cli, ["commit", "p/plan"])
        assert recommitted.exit_code == 0, recommitted.output

        assert _to_remove(root, pipeline, _KEPT) == []


def test_an_output_holding_a_users_file_keeps_the_orphan_whole(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A file tracked inside p/pack@x's output is the user's: the removal is refused before it
    removes anything, with a warning naming the instance and that file, and no write is
    foreseen: the walk's view still reads the output whole."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        (root / "data" / "p" / "pack@x" / "notes.txt").write_text("mine\n")
        tracked = runner.invoke(cli.cli, ["track", "data/p/pack@x/notes.txt"])
        assert tracked.exit_code == 0, tracked.output
        writes = _foreseen(root, pipeline)

        with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
            orphaned = _to_remove(root, pipeline, _KEPT)
            removal = _removal(root, pipeline, writes)

        assert orphaned == ["p/pack@x"]
        assert removal is None
        output = root / "data" / "p" / "pack@x"
        assert [writes.view.lexists(path) for path in (output / "entry.yaml", output)] == [
            True,
            True,
        ]
        (warning,) = _warnings(caplog)
        assert "p/pack@x" in warning, warning
        assert "notes.txt" in warning, warning


def _replaced_by_a_directory(root: pathlib.Path) -> None:
    """p/plan's lock made a directory, which no read of it can parse."""
    lock_file = root / ".pivot" / "stages" / "p" / "plan.lock"
    lock_file.unlink()
    lock_file.mkdir()


@pytest.mark.parametrize(
    ("planned", "no_commit", "warned"),
    [
        pytest.param(_KEPT, False, True, id="orphaned-instance"),
        pytest.param(_KEPT, True, False, id="no-commit"),
        pytest.param(_ALL, False, False, id="no-orphan"),
    ],
)
def test_an_unreadable_producer_lock_removes_nothing(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    planned: frozenset[str],
    no_commit: bool,
    warned: bool,
) -> None:
    """p/plan's lock cannot be read again: an expansion that has an orphan to remove removes
    none, with a warning naming p/plan; one under ``--no-commit``, and one with no orphan, read
    nothing, so they warn about nothing."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        _replaced_by_a_directory(root)

        with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
            orphaned = _to_remove(root, pipeline, planned, no_commit=no_commit)

        assert orphaned == []
        warnings = _warnings(caplog)
        assert len(warnings) == int(warned), warnings
        assert all("p/plan" in warning for warning in warnings), warnings


def test_an_unreadable_producer_listing_removes_nothing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Neither the listing committed beside p/plan's lock nor the cache's copy can be read: the
    expansion removes no orphan, with a warning naming p/plan."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        map_removal_project.drop_cached(
            root,
            {map_removal_project.recorded_listing(root / ".pivot" / "stages" / "p" / "plan.lock")},
        )
        for committed in (root / ".pivot" / "stages" / "p").glob("plan=*.listing"):
            committed.write_text("not a listing\n")

        with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
            orphaned = _to_remove(root, pipeline, _KEPT)

        assert orphaned == []
        (warning,) = _warnings(caplog)
        assert "p/plan" in warning, warning


def test_a_producer_lock_the_removal_cannot_take_removes_nothing_in_the_run_or_a_prediction(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A directory stands where the artifact lock of p/plan's directory belongs, so READ on it
    cannot be taken. The run's writes, which take it, and a prediction's, which foresee it, each
    remove no orphan and give back control, with one warning each, the same, naming p/plan."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        source = pipeline.get_template("p/pack")["source"]
        blocked = artifact_lock.lock_path(root / ".pivot" / "locks", types.identity_key(source))
        blocked.unlink(missing_ok=True)
        blocked.mkdir(parents=True)
        removed = dict[str, list[str]]()
        warned = dict[str, list[str]]()

        for name, writes in (("run", _made(pipeline)), ("prediction", _foreseen(root, pipeline))):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
                removed[name] = _to_remove(root, pipeline, _KEPT, writes=writes)
            warned[name] = _warnings(caplog)

    assert removed == {"run": [], "prediction": []}
    assert len(warned["run"]) == 1, warned
    assert warned["prediction"] == warned["run"], warned
    assert "p/plan" in warned["run"][0], warned


def _refuse_flock(_fd: int, _operation: int) -> None:
    """``fcntl.flock`` on a filesystem that refuses it (Lustre without `flock`), for the run's
    locks and a prediction's probe of them alike."""
    raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))


def test_a_filesystem_that_refuses_flock_keeps_old_instances_in_the_run_and_a_prediction(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """p/count is no longer mapped, and the state directory's filesystem refuses ``flock()``
    (ENOSYS). The run cannot take WRITE on the outputs of the instances p/count keeps from when
    it was, so it keeps each, with a warning, and p/plan and p/look fail at their artifact locks.
    A prediction, which takes no lock, reads the same refusal (``artifact_lock.flock_refused``):
    the shared removal keeps p/count@a with the run's warning, and the walk removes neither
    instance, gives the same warnings, fails p/plan and p/look with that refusal as their reason,
    and has p/count wait on p/plan, writing nothing."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_COUNTED)
        _plan_files(root, ("a", "b"))
        outputs = [root / "data" / "p" / f"count@{key}.yaml" for key in ("a", "b")]
        for output in outputs:
            output.write_text("count: 1\n")
        for target in ("p/plan", "p/count"):
            committed = runner.invoke(cli.cli, ["commit", target])
            assert committed.exit_code == 0, committed.output
        (root / "pipeline.py").write_text(_UNMAPPED)
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"
        state_dir = root / ".pivot"
        files = state_dir / "cache" / "files"
        monkeypatch.setattr(fcntl, "flock", _refuse_flock)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
            _, walked = status.walk_decisions(
                pipeline, None, None, None, single_stage=False, force=False
            )
        walk_warnings = _warnings(caplog)
        removals = dict[str, tuple[orphans.OrphanRemoval | None, list[str]]]()
        for name, writes in (("prediction", _foreseen(root, pipeline)), ("run", _made(pipeline))):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
                removal = orphans.orphan_removal(
                    pipeline.get_stage("p/count"),
                    "p/count@a",
                    orphans.no_longer_mapped("p/count"),
                    writes=writes,
                    project_root=root,
                    cache_dir=files,
                    default_state_dir=state_dir,
                    published=cache.Published(files),
                )
            removals[name] = (removal, _warnings(caplog))
        kept = [output.is_file() for output in outputs]

    refused = f"[Errno {errno.ENOSYS}] {os.strerror(errno.ENOSYS)}"
    warned = [
        f"Cannot remove 'p/count@{key}', {orphans.no_longer_mapped('p/count')}: {refused}"
        for key in ("a", "b")
    ]
    assert removals == {"prediction": (None, warned[:1]), "run": (None, warned[:1])}
    assert (walked.removed, walk_warnings) == ({}, warned)
    refusal = ("cannot_run", os.strerror(errno.ENOSYS))
    assert {
        stage: (_outcome(walked, stage), explanation["reason"])
        for stage, explanation in walked.explanations.items()
    } == {
        "p/plan": refusal,
        "p/count": ("waits", "Upstream stale (p/plan)"),
        "p/look": refusal,
    }
    assert kept == [True, True]


_PAIRED = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, loaders, stage


class Pair(TypedDict):
    left: str
    right: str


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pair(entry: dict[str, int]) -> Pair:
    return {"left": "left", "right": "right"}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    pair(pipeline.map(planned))
"""


def _paired_committed(runner: click.testing.CliRunner, root: pathlib.Path) -> registry.PipelineLike:
    """p/pair has two outputs over a and b, committed; b then leaves p/plan's listing."""
    (root / "pipeline.py").write_text(_PAIRED)
    _plan_files(root, ("a", "b"))
    for key in ("a", "b"):
        output = root / "data" / "p" / f"pair@{key}"
        output.mkdir(parents=True)
        for field in ("left", "right"):
            (output / f"{field}.txt").write_text(field)
    for target in ("p/plan", "p/pair"):
        committed = runner.invoke(cli.cli, ["commit", target])
        assert committed.exit_code == 0, committed.output
    _plan_files(root, ("a",))
    recommitted = runner.invoke(cli.cli, ["commit", "p/plan"])
    assert recommitted.exit_code == 0, recommitted.output
    pipeline = discovery.discover_pipeline(project_root=root)
    assert pipeline is not None
    return pipeline


def _refuse_one_lock(
    refused: pathlib.Path, real: Callable[[int, int], None], fd: int, operation: int
) -> None:
    """``flock`` where only ``refused``'s filesystem refuses locks."""
    if operation != fcntl.LOCK_UN and os.fstat(fd).st_ino == refused.stat().st_ino:
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))
    real(fd, operation)


def _paired_removal(
    root: pathlib.Path, pipeline: registry.PipelineLike, writes: orphans.RemovalWrites
) -> orphans.OrphanRemoval | None:
    state_dir = root / ".pivot"
    return orphans.orphan_removal(
        pipeline.get_template("p/pair")["info"],
        "p/pair@b",
        orphans.KEY_LEFT_THE_PLAN,
        writes=writes,
        project_root=root,
        cache_dir=state_dir / "cache" / "files",
        default_state_dir=state_dir,
        published=cache.Published(state_dir / "cache" / "files"),
    )


@pytest.mark.parametrize(
    "refused_index",
    [pytest.param(1, id="second-lock"), pytest.param(0, id="first-lock-control")],
)
def test_an_orphans_later_artifact_lock_refusal_keeps_it_in_the_run_and_prediction(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    refused_index: int,
) -> None:
    """p/pair@b has two outputs, only one's artifact lock on a filesystem refusing flock
    (ENOLCK), reached by a symlink into a directory of its own so that no other lock file shares
    that filesystem: the prediction probes a lock file no stage has made yet, such as p/plan's,
    through the first regular file its directory lists (``artifact_lock.flock_refused``), which
    in the lock directory itself could be the refused one in any order. The run and its
    prediction keep the whole instance with the same warning, whether that lock is first or
    second in key order; the full prediction's walk keeps it too."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _paired_committed(runner, root)
        lock_dir = root / ".pivot" / "locks"
        requests = [f"p/pair@b:{field}" for field in ("left", "right")]
        for key in requests:
            artifact_lock.lock_path(lock_dir, key).touch()
        refused = tmp_path / "refusing-filesystem" / "lock"
        refused.parent.mkdir()
        refused.touch()
        link = artifact_lock.lock_path(lock_dir, requests[refused_index])
        link.unlink()
        link.symlink_to(refused)
        monkeypatch.setattr(
            fcntl, "flock", functools.partial(_refuse_one_lock, refused, fcntl.flock)
        )
        answers = dict[str, tuple[orphans.OrphanRemoval | None, list[str]]]()
        for name, writes in (("prediction", _foreseen(root, pipeline)), ("run", _made(pipeline))):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
                result = _paired_removal(root, pipeline, writes)
            answers[name] = result, _warnings(caplog)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
            _, walked = status.walk_decisions(
                pipeline, None, None, None, single_stage=False, force=False
            )
        warning = (
            f"Cannot remove 'p/pair@b', {orphans.KEY_LEFT_THE_PLAN}: "
            f"[Errno {errno.ENOLCK}] {os.strerror(errno.ENOLCK)}"
        )
        assert answers == {"prediction": (None, [warning]), "run": (None, [warning])}
        assert (walked.removed, _warnings(caplog)) == ({}, [warning])
        assert [
            (root / "data" / "p" / "pair@b" / f"{field}.txt").read_text()
            for field in ("left", "right")
        ] == ["left", "right"]


def test_an_orphans_restore_lock_refusal_keeps_it_in_the_run_and_prediction(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """p/pair@b's artifact locks work, but its first output's restore lock sits on a filesystem
    refusing flock (ENOLCK). Both the run and prediction keep the instance and its outputs,
    with the same warning, before removing any output."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _paired_committed(runner, root)
        output = root / "data" / "p" / "pair@b" / "left.txt"
        state_dir = root / ".pivot"
        with cache.restore_lock(output, state_dir):
            pass
        refused = cache._get_lock_path(output, state_dir)
        monkeypatch.setattr(
            fcntl, "flock", functools.partial(_refuse_one_lock, refused, fcntl.flock)
        )
        answers = dict[str, tuple[orphans.OrphanRemoval | None, list[str]]]()
        for name, writes in (("prediction", _foreseen(root, pipeline)), ("run", _made(pipeline))):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
                result = _paired_removal(root, pipeline, writes)
            answers[name] = result, _warnings(caplog)
        warning = (
            f"Cannot remove 'p/pair@b', {orphans.KEY_LEFT_THE_PLAN}: "
            f"[Errno {errno.ENOLCK}] {os.strerror(errno.ENOLCK)}"
        )
        assert answers == {"prediction": (None, [warning]), "run": (None, [warning])}
        assert [
            (root / "data" / "p" / "pair@b" / f"{field}.txt").read_text()
            for field in ("left", "right")
        ] == ["left", "right"]


def _database_data_file_read_only(root: pathlib.Path) -> None:
    """The state database's data file read-only to this user."""
    (root / ".pivot" / "state.lmdb" / "data.mdb").chmod(0o444)


def _database_write_lock_read_only(root: pathlib.Path) -> None:
    """The state database's write lock file, which each write transaction opens, read-only."""
    (root / ".pivot" / "state.lmdb" / "pivot-write.lock").chmod(0o444)


def _database_write_lock_dangling(root: pathlib.Path) -> None:
    """The state database's write lock file a symlink into a directory that does not exist, as a
    `core.state_dir` move can leave the other state directory's: the open that would make the
    symlink's target finds nothing."""
    write_lock = root / ".pivot" / "state.lmdb" / "pivot-write.lock"
    write_lock.unlink()
    write_lock.symlink_to(root / "missing" / "pivot-write.lock")


def _lock_directory_read_only(root: pathlib.Path) -> None:
    """`.pivot/stages/p`, which holds p/pack@x's listing and lock, without its write bits."""
    (root / ".pivot" / "stages" / "p").chmod(0o555)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a file or directory whatever its mode")
@pytest.mark.parametrize(
    ("spoil", "named"),
    [
        pytest.param(
            _database_data_file_read_only,
            "cannot be written by this user",
            id="database-data-file-read-only",
        ),
        pytest.param(
            _database_write_lock_read_only, "pivot-write.lock", id="database-write-lock-read-only"
        ),
        pytest.param(
            _database_write_lock_dangling,
            "No such file or directory",
            id="database-write-lock-dangling",
        ),
        pytest.param(_lock_directory_read_only, "pack@x=.listing", id="lock-directory-read-only"),
    ],
)
def test_each_write_after_an_orphans_outputs_is_foreseen_with_the_runs_error(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    spoil: Callable[[pathlib.Path], None],
    named: str,
) -> None:
    """p/pack@x keeps a `nocommit:` record beside its listing and lock. Once its outputs are
    gone, the removal clears that record, then unlinks its listing and lock; where the database
    or the directory of the lock refuses that write, the run fails there and keeps the instance,
    with a warning naming what refused. The prediction, the same removal with each write
    foreseen, foresees the outputs deleted and keeps the instance with the same warning, writing
    nothing: its view reads the outputs gone and the listing and lock still there."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        map_removal_project.rewrite_no_commit_record(
            root / ".pivot", "p/pack@x", {"instance_of": "p/pack"}
        )
        spoil(root)
        output = root / "data" / "p" / "pack@x"
        files = [
            lock.get_stages_dir(root / ".pivot") / "p" / name
            for name in ("pack@x=.listing", "pack@x.lock")
        ]
        writes = _foreseen(root, pipeline)

        foreseen = _warned_removal(root, pipeline, writes, caplog)
        seen = [writes.view.lexists(path) for path in (output / "entry.yaml", output, *files)]
        untouched = (output / "entry.yaml").is_file()
        ran = _warned_removal(root, pipeline, _made(pipeline), caplog)

        assert untouched, "the prediction deleted the output"
        assert seen == [False, False, True, True]
        assert not output.exists(), "the run deleted the output before the write that fails"
        assert map_removal_project.instance_files(root, "p/pack@x") != []
    assert foreseen == ran
    removal, warned = ran
    assert removal is None
    (warning,) = warned
    assert named in warning, warning


@pytest.mark.skipif(os.geteuid() == 0, reason="root unlinks in a directory whatever its mode")
def test_unlinks_before_a_refused_one_leave_the_lock_file_report_as_the_run_leaves_it(
    tmp_path: pathlib.Path,
) -> None:
    """During a `core.state_dir` move, p/cut@x's listing, restart proof and lock are in
    state/stages and a copy of its lock is in the old .pivot/stages, whose p directory is this
    user's at mode 0555. The run's removal unlinks the listing, the restart proof and the lock in
    state, then meets EACCES on the copy and keeps the instance. The foreseen removal meets the
    same error after it records the three unlinks in the walk's view, so the lock-file report
    read through that view names none of them, as the report of the disk after the run names
    none."""
    stages = tmp_path / "state" / "stages"
    old = tmp_path / ".pivot" / "stages"
    files = [
        stages / "p" / "cut@x=.listing",
        lock.restart_proof_path(stages, "p/cut@x"),
        stages / "p" / "cut@x.lock",
        old / "p" / "cut@x.lock",
    ]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    (old / "p").chmod(0o555)
    store = store_mod.WorkspaceStore(tmp_path, "pipe", {})
    restores = cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / "state")
    writes = orphans.RemovalWrites(
        store, foresight=settle.Foresight(cache.Published(None), restores)
    )

    before = lock.find_orphaned_locks(stages, set[str](), workspace.DISK)
    with pytest.raises(PermissionError) as foreseen:
        writes.remove_files(files)
    reported = lock.find_orphaned_locks(stages, set[str](), restores.workspace)
    seen = [restores.workspace.lexists(path) for path in files]
    with pytest.raises(PermissionError) as ran:
        orphans.RemovalWrites(store, foresight=None).remove_files(files)
    after = lock.find_orphaned_locks(stages, set[str](), workspace.DISK)

    assert before == ["p/cut@x", "p/cut@x.incremental", "p/cut@x=.listing"]
    assert reported == after == []
    assert seen == [False, False, False, True]
    assert [(error.value.errno, str(error.value.filename)) for error in (foreseen, ran)] == [
        (errno.EACCES, str(files[3]))
    ] * 2


@pytest.mark.usefixtures("set_project_root")
def test_a_refused_output_removal_leaves_the_backup_it_removed_first_gone_in_the_view(
    tmp_path: pathlib.Path,
) -> None:
    """A killed removal of p/pack@x's directory output left its backup beside it, which holds no
    user file, and the output now holds a file the user tracks. The run's removal of the output
    removes that backup first, then refuses the output and keeps it. The foreseen removal
    refuses in the same words, and its view reads the backup gone, as the disk has it after the
    run, and the output still there."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    store = store_mod.WorkspaceStore(tmp_path, "pipe", {}, cache_dir=cache_dir)
    output = tmp_path / "data" / "p" / "pack@x"
    output.mkdir(parents=True)
    (output / "notes.txt").write_text("mine\n")
    (output / "notes.txt.pvt").write_text("path: notes.txt\n")
    token = cache._restore_target_token(output)
    backup = output.parent / f"{cache._BACKUP_TEMP_PREFIX}{token}.old"
    backup.mkdir()
    (backup / "entry.yaml").write_text("value: 1\n")
    state_dir = tmp_path / ".pivot"
    (state_dir / "locks").mkdir(parents=True)
    claims = ownership.StageClaims(
        locked={},
        no_commit={},
        recorder=None,
        cache_dir=cache_dir,
        published=cache.Published(cache_dir),
        view=workspace.DISK,
    )
    removal = orphans.OrphanRemoval([output], claims, [], [], state_dir)
    restores = cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir)

    with pytest.raises(exceptions.OutputOwnershipError) as foreseen:
        orphans.RemovalWrites(
            store, foresight=settle.Foresight(cache.Published(cache_dir), restores)
        ).remove_outputs("p/pack@x", removal)
    seen = (restores.workspace.lexists(backup), restores.workspace.lexists(output))
    with pytest.raises(exceptions.OutputOwnershipError) as ran:
        orphans.RemovalWrites(store, foresight=None).remove_outputs("p/pack@x", removal)

    assert str(foreseen.value) == str(ran.value)
    assert seen == (os.path.lexists(backup), os.path.lexists(output)) == (False, True)


def test_a_no_commit_member_linked_into_a_removed_tree_is_no_member_of_the_orphan(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """p/pack@x's `nocommit:` record lists `x.pvt` in its output with the content of
    `data/N/meta.pvt`, and `x.pvt` is now a link to that file, whose directory the run removes
    before p/pack@x goes. Once the run removed it, the link dangles, so `x.pvt` holds nothing the
    record lists: no member, and the run keeps p/pack@x with a warning naming it. The prediction,
    whose view records that removal, reads the record's member through the view and keeps
    p/pack@x with the same warning."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        gone = root / "data" / "N"
        gone.mkdir()
        (gone / "meta.pvt").write_text("path: meta\n")
        content = cache.hash_file(gone / "meta.pvt")[0]
        (root / "data" / "p" / "pack@x" / "x.pvt").symlink_to("../../N/meta.pvt")
        map_removal_project.rewrite_no_commit_record(
            root / ".pivot",
            "p/pack@x",
            {"instance_of": "p/pack", "pvt_members": {"data/p/pack@x/x.pvt": content}},
        )
        restores = cache.ForeseenRestores({}, workspace.Foreseen.empty(), root / ".pivot")
        restores.workspace.remove([gone])
        writes = orphans.RemovalWrites(
            status._make_workspace_store(pipeline),
            foresight=settle.Foresight(
                cache.Published(root / ".pivot" / "cache" / "files"), restores
            ),
        )

        foreseen = _warned_removal(root, pipeline, writes, caplog)
        shutil.rmtree(gone)
        ran = _warned_removal(root, pipeline, _made(pipeline), caplog)

        assert (root / "data" / "p" / "pack@x" / "entry.yaml").is_file()
    assert foreseen == ran
    removal, warned = ran
    assert removal is None
    assert len(warned) == 1, warned


def _record_alone(root: pathlib.Path) -> None:
    """p/cut@x's lock deleted and its outputs kept in its `nocommit:` record alone, at the path
    the lock recorded, as a `--no-commit` run of a never committed instance leaves them."""
    _recorded(root, ".yaml")
    (lock.get_stages_dir(root / ".pivot") / "p" / "cut@x.lock").unlink()


def _record_after_the_lock(root: pathlib.Path) -> None:
    """p/cut@x's lock kept, recording plots/p/cut@x.yaml, and a later `nocommit:` record of the
    same output at plots/p/cut@x.json, as a `--no-commit` run after p/cut wrote JSON leaves it."""
    _recorded(root, ".json")


def _recorded(root: pathlib.Path, suffix: str) -> None:
    """p/cut@x's `nocommit:` record of the outputs its lock records, each at plots/p/cut@x with
    ``suffix``."""
    lock_data = lock.StageLock("p/cut@x", lock.get_stages_dir(root / ".pivot")).read(foresee=None)
    assert lock_data is not None
    hashes = {
        types.identity_key(identity): record["hash"]
        for identity, record in lock_data["output_hashes"].items()
    }
    map_removal_project.rewrite_no_commit_record(
        root / ".pivot",
        "p/cut@x",
        {
            "output_hashes": hashes,
            "output_paths": dict.fromkeys(hashes, f"plots/p/cut@x{suffix}"),
            "instance_of": "p/cut",
        },
    )


@pytest.mark.parametrize(
    ("form", "held"),
    [
        pytest.param(_record_alone, ["cut@a.yaml", "cut@b.yaml", "cut@x.yaml"], id="record-alone"),
        pytest.param(
            _record_after_the_lock,
            ["cut@a.yaml", "cut@b.yaml", "cut@x.json", "cut@x.yaml"],
            id="record-after-the-lock",
        ),
    ],
)
def test_a_waiting_instance_holds_the_paths_its_removal_takes(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    form: Callable[[pathlib.Path], None],
    held: list[str],
) -> None:
    """A stage that reads a path an existing instance of p/cut holds waits on p/cut, whose
    expansion may remove that instance (``orphans.instance_paths``). The paths it holds are the
    ones its removal deletes: those its lock records and those its `nocommit:` records record,
    so an instance that only a record names holds its path, and a record of a later path adds
    that path to the lock's."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        form(root)
        state_dir = root / ".pivot"
        paths = orphans.instance_paths(
            pipeline.get_template("p/cut"),
            project_root=root,
            default_state_dir=state_dir,
            cache_dir=state_dir / "cache" / "files",
            foresee=None,
        )

        assert sorted({pathlib.Path(path).name for path in paths.values()}) == held


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_a_write_bit_set_before_the_removal_lets_its_record_clear_through(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """p/pack@x keeps a `nocommit:` record, and the state database's directory, which holds no
    write lock file, is this user's at mode 0555, so the record's clear cannot make that file
    there. A chmod the run made before the removal (a restore's into that directory) set the
    directory's owner write bit: the run's removal then clears the record and removes the
    instance, and so does the prediction's, whose check of the write lock file reads that bit
    among the walk's view (``cache.ForeseenRestores.workspace``)."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        state_dir = root / ".pivot"
        map_removal_project.rewrite_no_commit_record(
            state_dir, "p/pack@x", {"instance_of": "p/pack"}
        )
        database = state_dir / "state.lmdb"
        (database / "pivot-write.lock").unlink()
        database.chmod(0o555)
        restores = cache.ForeseenRestores({}, workspace.Foreseen.with_bits([database]), state_dir)
        writes = orphans.RemovalWrites(
            status._make_workspace_store(pipeline),
            foresight=settle.Foresight(cache.Published(state_dir / "cache" / "files"), restores),
        )

        foreseen = _warned_removal(root, pipeline, writes, caplog)
        database.chmod(0o755)
        ran = _warned_removal(root, pipeline, _made(pipeline), caplog)

        assert map_removal_project.instance_files(root, "p/pack@x") == []
        with state.StateDB(state_dir, readonly=True) as state_db:
            assert state_db.get_no_commit_record("p/pack@x") is None
    assert (foreseen[0] is not None, foreseen[1]) == (True, [])
    assert (ran[0] is not None, ran[1]) == (True, [])


def _outcome(walked: status.WalkResult, stage: str) -> str:
    """``stage``'s outcome as ``walked`` decided it."""
    explanation = walked.explanations[stage]
    assert "outcome" in explanation, explanation
    return explanation["outcome"]


def test_each_walk_decides_the_removal_where_it_expands_the_mapped_stage(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot status p/pack p/look@a` and `pivot status` each walk the run of their targets. Each
    finds that p/pack's expansion removes p/pack@x, so p/look@a, and in the walk of every stage
    p/look@b, which the targets' walk does not reach, finds the file it reads missing. Neither
    walk removes it."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        targets = ["p/pack", "p/look@a"]
        resolved = status.decision_targets(pipeline, targets, single_stage=False)

        _, walked = status.walk_decisions(
            pipeline, targets, resolved, None, single_stage=False, force=False
        )
        _, everything = status.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False
        )

        assert "p/look@b" not in walked.explanations
        assert _outcome(walked, "p/look@a") == "cannot_run"
        assert _outcome(everything, "p/look@b") == "cannot_run"
        assert (root / "data" / "p" / "pack@x" / "entry.yaml").is_file()


_LOOKS = ("p/look@a", "p/look@b")


def _decided(
    pipeline: registry.PipelineLike, stages: Collection[str]
) -> dict[str, tuple[str, str | None]]:
    """The outcome and run key of each of ``stages`` as `pivot status` decides it."""
    _, walked = status.walk_decisions(pipeline, None, None, None, single_stage=False, force=False)
    decided = dict[str, tuple[str, str | None]]()
    for stage in stages:
        explanation = walked.explanations[stage]
        assert "run_key" in explanation, explanation
        decided[stage] = (_outcome(walked, stage), explanation["run_key"])
    return decided


@pytest.mark.parametrize(
    ("text", "seen", "outcome"),
    [
        pytest.param(_PIPELINE, _ORPHANS_FILE, "cannot_run", id="the-orphans-file"),
        pytest.param(
            _PIPELINE, _ORPHANS_DIRECTORY, "run", id="a-directory-holding-the-orphans-output"
        ),
        pytest.param(_LOOK_FIRST, _ORPHANS_FILE, "cannot_run", id="a-reader-the-run-expands-first"),
    ],
)
def test_a_stage_after_an_expansion_is_decided_on_the_workspace_its_removal_leaves(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, text: str, seen: str, outcome: str
) -> None:
    """p/look's instances read ``seen``, which the removals of p/cut@x and p/pack@x change. The
    run expands every mapped stage it reaches, p/cut's and p/pack's removals included, before
    any of their instances settles, so p/look's instances read the workspace those removals
    leave, whether p/look is registered after p/cut and p/pack or before them: the walk decides
    them, with the outputs still on disk, as it decides them once those outputs are gone."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root, seen, text)

        predicted = _decided(pipeline, _LOOKS)
        _gone(root / "data" / "p" / "pack@x")
        (root / "plots" / "p" / "cut@x.yaml").unlink()
        removed = _decided(pipeline, _LOOKS)

    assert predicted == removed
    assert {stage: decided for stage, (decided, _) in predicted.items()} == dict.fromkeys(
        _LOOKS, outcome
    )


# p/count is mapped over p/plan's files; ``_UNMAPPED`` registers it again under the same name,
# reading the whole directory, with p/look reading what p/count@a wrote
_COUNTED = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(entry: dict[str, int]) -> dict[str, int]:
    return {"count": 1}


with Pipeline("p") as pipeline:
    count(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
"""

_UNMAPPED = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(files: dict[str, dict[str, int]]) -> dict[str, int]:
    return {"count": len(files)}


@stage
def look(seen: pathlib.Path) -> dict[str, int]:
    return {"seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    count(plan(pipeline.input("plan.yaml", t=dict[str, int])))
    look(pipeline.input("seen", path="data/p/count@a.yaml", t=pathlib.Path))
"""


def test_a_stage_is_decided_on_the_workspace_the_removal_of_old_instances_leaves(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """p/count is no longer mapped: the run removes the instances it keeps from when it was,
    before any stage, so p/look finds the file it reads missing. The walk decides p/look, with
    those outputs still on disk, as it decides it once they are gone."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_COUNTED)
        _plan_files(root, ("a", "b"))
        outputs = [root / "data" / "p" / f"count@{key}.yaml" for key in ("a", "b")]
        for output in outputs:
            output.write_text("count: 1\n")
        for target in ("p/plan", "p/count"):
            committed = runner.invoke(cli.cli, ["commit", target])
            assert committed.exit_code == 0, committed.output
        (root / "pipeline.py").write_text(_UNMAPPED)
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"

        predicted = _decided(pipeline, ["p/look"])
        for output in outputs:
            output.unlink()
        removed = _decided(pipeline, ["p/look"])

    assert predicted == removed == {"p/look": ("cannot_run", None)}


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_a_removal_that_sets_a_write_bit_lets_a_later_restore_into_that_directory_through(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """plots/p is this user's, with its owner write bit clear, and p/cut@a's plot is missing
    under its matching lock: p/cut's expansion removes p/cut@x's plot there, whose unlink first
    sets that bit, so p/cut@a's restore into plots/p, after it, meets no problem, as the run's.
    The walk changes nothing on disk."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        plots = root / "plots" / "p"
        (plots / "cut@a.yaml").unlink()
        plots.chmod(0o555)

        _, walked = status.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False
        )

        assert "p/cut@a" not in walked.errors, walked.errors
        assert _outcome(walked, "p/cut@a") == "restore"
        assert plots in walked.effects["p/cut"].workspace.writable
        assert stat.S_IMODE(plots.stat().st_mode) == 0o555
        assert (plots / "cut@x.yaml").is_file()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a directory whatever its mode")
def test_a_removal_that_fails_partway_counts_only_what_it_deleted(tmp_path: pathlib.Path) -> None:
    """A directory output holds a file and a directory this user cannot read: the run's removal
    renames it aside, deletes the file, fails to open the directory, and puts what is left back.
    The foreseen removal gives that failure and counts the file alone as deleted."""
    output = tmp_path / "data" / "p" / "pack@x"
    unreadable = output / "kept"
    unreadable.mkdir(parents=True)
    (output / "entry.yaml").write_text("value: 1\n")
    (unreadable / "inner.yaml").write_text("value: 2\n")
    unreadable.chmod(0o000)
    removed = list[pathlib.Path]()

    problem = cache.remove_output_problem(
        output,
        _checks_nothing,
        cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot"),
        removed,
        state_dir=tmp_path / ".pivot",
    )

    assert problem is not None
    assert removed == [output / "entry.yaml"]
    assert (output / "entry.yaml").is_file()


def _checks_nothing(path: pathlib.Path) -> None:
    """A removal's check that refuses nothing."""
    del path
