from __future__ import annotations

import functools
import logging
import os
import pathlib
import shutil
import stat
from typing import TYPE_CHECKING

import pytest

from conftest import isolated_pivot_dir
from pivot import cli, discovery, orphans, status, types
from pivot.engine import engine as engine_mod
from pivot.storage import artifact_lock, cache, lock, state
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


def _to_remove(
    root: pathlib.Path,
    pipeline: registry.PipelineLike,
    planned: Collection[str],
    *,
    no_commit: bool = False,
    hold: orphans.Hold = orphans.foreseen_hold,
) -> list[str]:
    """The instances of p/pack an expansion over ``planned`` removes (``orphans_to_remove``),
    p/plan's READ held by ``hold``, a prediction's by default."""
    state_dir = root / ".pivot"
    with orphans.orphans_to_remove(
        pipeline.get_template("p/pack"),
        pipeline.get_stage("p/plan"),
        planned,
        functools.partial(_producer_keys, root, pipeline),
        hold=hold,
        no_commit=no_commit,
        project_root=root,
        default_state_dir=state_dir,
        cache_dir=state_dir / "cache" / "files",
    ) as orphaned:
        return orphaned


def _taken(
    lock_dir: pathlib.Path, requests: list[artifact_lock.LockRequest]
) -> artifact_lock.LockHandle:
    """The run's hold: the artifact locks of ``requests`` in ``lock_dir``, taken."""
    return artifact_lock.LocalFlockLockService(lock_dir).acquire_many(requests)


def _removal(
    root: pathlib.Path,
    pipeline: registry.PipelineLike,
    applied: list[orphans.OrphanRemoval],
) -> orphans.OrphanRemoval | None:
    """The removal of p/pack@x as the shared decision gives it, its locks foreseen, and each
    removal it decides handed to ``applied``."""
    state_dir = root / ".pivot"
    files = state_dir / "cache" / "files"
    return orphans.orphan_removal(
        pipeline.get_template("p/pack")["info"],
        "p/pack@x",
        orphans.KEY_LEFT_THE_PLAN,
        hold=orphans.foreseen_hold,
        apply=applied.append,
        project_root=root,
        cache_dir=files,
        default_state_dir=state_dir,
        published=cache.Published(files),
    )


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
    the lock and listing beside it, and the decision itself writes nothing."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        applied = list[orphans.OrphanRemoval]()

        with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
            orphaned = _to_remove(root, pipeline, _KEPT)
            removal = _removal(root, pipeline, applied)

        assert orphaned == ["p/pack@x"]
        assert removal is not None, _warnings(caplog)
        assert applied == [removal]
        assert removal.paths == [root / "data" / "p" / "pack@x"]
        stages = lock.get_stages_dir(root / ".pivot")
        assert sorted(str(path.relative_to(stages)) for path in removal.files) == [
            "p/pack@x.lock",
            "p/pack@x=.listing",
        ]
        assert removal.record_dirs == []
        assert _warnings(caplog) == []
        assert (root / "data" / "p" / "pack@x" / "entry.yaml").is_file()
        assert map_removal_project.instance_files(root, "p/pack@x") != []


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
    removes anything, with a warning naming the instance and that file, and nothing is applied."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        (root / "data" / "p" / "pack@x" / "notes.txt").write_text("mine\n")
        tracked = runner.invoke(cli.cli, ["track", "data/p/pack@x/notes.txt"])
        assert tracked.exit_code == 0, tracked.output
        applied = list[orphans.OrphanRemoval]()

        with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
            orphaned = _to_remove(root, pipeline, _KEPT)
            removal = _removal(root, pipeline, applied)

        assert orphaned == ["p/pack@x"]
        assert removal is None
        assert applied == []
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
    cannot be taken. The run's hold, which takes it, and a prediction's, which foresees it, each
    remove no orphan and give back control, with one warning each, the same, naming p/plan."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        source = pipeline.get_template("p/pack")["source"]
        blocked = artifact_lock.lock_path(root / ".pivot" / "locks", types.identity_key(source))
        blocked.unlink(missing_ok=True)
        blocked.mkdir(parents=True)
        removed = dict[str, list[str]]()
        warned = dict[str, list[str]]()

        for name, hold in (("run", _taken), ("prediction", orphans.foreseen_hold)):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="pivot.orphans"):
                removed[name] = _to_remove(root, pipeline, _KEPT, hold=hold)
            warned[name] = _warnings(caplog)

    assert removed == {"run": [], "prediction": []}
    assert len(warned["run"]) == 1, warned
    assert warned["prediction"] == warned["run"], warned
    assert "p/plan" in warned["run"][0], warned


def _database_data_file_read_only(root: pathlib.Path) -> None:
    """The state database's data file read-only to this user."""
    (root / ".pivot" / "state.lmdb" / "data.mdb").chmod(0o444)


def _database_write_lock_read_only(root: pathlib.Path) -> None:
    """The state database's write lock file, which each write transaction opens, read-only."""
    (root / ".pivot" / "state.lmdb" / "pivot-write.lock").chmod(0o444)


def _lock_directory_read_only(root: pathlib.Path) -> None:
    """`.pivot/stages/p`, which holds p/pack@x's listing and lock, without its write bits."""
    (root / ".pivot" / "stages" / "p").chmod(0o555)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a file or directory whatever its mode")
@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(_database_data_file_read_only, id="database-data-file-read-only"),
        pytest.param(_database_write_lock_read_only, id="database-write-lock-read-only"),
        pytest.param(_lock_directory_read_only, id="lock-directory-read-only"),
    ],
)
def test_each_write_after_an_orphans_outputs_is_foreseen_with_the_runs_error(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    spoil: Callable[[pathlib.Path], None],
) -> None:
    """p/pack@x keeps a `nocommit:` record beside its listing and lock. Once its outputs are
    gone, the run's removal clears that record, then unlinks its listing and lock; where the
    database or the directory of the lock refuses that write, the run fails there and keeps the
    instance. The foreseen removal meets the same error."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        state_dir = root / ".pivot"
        map_removal_project.rewrite_no_commit_record(
            state_dir, "p/pack@x", {"instance_of": "p/pack"}
        )
        spoil(root)
        removal = _removal(root, pipeline, [])
        assert removal is not None
        assert removal.record_dirs == [state_dir]

        foreseen = orphans.records_and_files_problem(removal, set[pathlib.Path]())
        with pytest.raises((state.StateDBError, OSError)) as raised:
            engine_mod._apply_removal(
                status._make_workspace_store(pipeline), "p/pack@x", state_dir, removal
            )

    assert foreseen is not None
    assert (type(foreseen), str(foreseen)) == (type(raised.value), str(raised.value))


def _outcome(walked: status.WalkResult, stage: str) -> str:
    """``stage``'s outcome as ``walked`` decided it."""
    explanation = walked.explanations[stage]
    assert "outcome" in explanation, explanation
    return explanation["outcome"]


def test_a_later_walk_of_the_command_applies_the_removal_an_earlier_walk_found(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot status p/pack p/look@a` walks its targets, then every stage, keeping what the first
    walk settled. The first walk finds that p/pack's expansion removes p/pack@x, so p/look@a finds
    the file it reads missing; the second applies that removal where it expands p/pack, so
    p/look@b, which it alone decides, finds the file missing too. Neither walk removes it."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        pipeline = _committed(runner, root)
        targets = ["p/pack", "p/look@a"]
        resolved = status.decision_targets(pipeline, targets, single_stage=False)

        _, walked = status.walk_decisions(
            pipeline, targets, resolved, None, single_stage=False, force=False
        )
        _, everything = status.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False, known=walked.settled()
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
        assert plots in walked.effects["p/cut"].writable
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
        cache.ForeseenRestores({}, set[pathlib.Path](), tmp_path / ".pivot"),
        removed,
        state_dir=tmp_path / ".pivot",
    )

    assert problem is not None
    assert removed == [output / "entry.yaml"]
    assert (output / "entry.yaml").is_file()


def _checks_nothing(path: pathlib.Path) -> None:
    """A removal's check that refuses nothing."""
    del path
