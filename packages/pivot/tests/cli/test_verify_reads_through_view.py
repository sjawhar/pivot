from __future__ import annotations

import json
import os
import pathlib
import shutil
import time
from typing import TYPE_CHECKING, NamedTuple

import pytest

from pivot import cli, exceptions
from pivot.storage import cache, listing, lock, track, workspace
from pivot.types import is_dir_hash
from tests import conftest, helpers
from tests.cli import keep_going_agreement, test_verify
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import click.testing
    from _pytest.mark import ParameterSet
    from pytest_mock import MockerFixture


# =============================================================================
# An Imported Directory Whose Sidecar the Run's Start Removes
# =============================================================================

_NOTE_HEADER = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def note(corpus: pathlib.Path) -> dict[str, list[str]]:
    return {"files": sorted(path.name for path in corpus.iterdir())}


"""

_NOTE_MAPPED = (
    _NOTE_HEADER
    + """\
@stage
def T(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {"own.txt": "own\\n"}


with Pipeline("q") as pipeline:
    T(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
    note(pipeline.input("corpus", t=pathlib.Path))
"""
)
"""`q/T` mapped over `q/plan`'s files, so `q/T@x` writes the directory `data/q/T@x`, and `q/note`
reading the directory input `data/raw/corpus`."""

_NOTE_PLAIN = (
    _NOTE_HEADER
    + """\
@stage
def T(
    entries: dict[str, int],
) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"t": len(entries)}


with Pipeline("q") as pipeline:
    T(pipeline.input("plan.yaml", t=dict[str, int]))
    note(pipeline.input("corpus", t=pathlib.Path))
"""
)
"""`_NOTE_MAPPED` with `q/T` no longer mapped (a plot)."""

_NOTE_NESTED = (
    _NOTE_PLAIN
    + """

@stage
def f(entries: dict[str, int]) -> str:
    return "f\\n"


with Pipeline("q/T@x") as inner:
    f(inner.input("plan.yaml", t=dict[str, int]))

pipeline.include(inner)
"""
)
"""`_NOTE_PLAIN` with stage `f` of a pipeline named `q/T@x`, which writes `data/q/T@x/f.txt`,
inside the output of the old instance `q/T@x`."""


def _helper_seeded(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """`_NOTE_MAPPED`'s project at ``root``, run whole."""
    corpus = root / "data" / "raw" / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("a")
    (root / "data" / "raw" / "plan.yaml").write_text("x: 1\n")
    (root / "pipeline.py").write_text(_NOTE_MAPPED)
    seeded = runner.invoke(cli.cli, ["repro"])
    assert seeded.exit_code == 0, seeded.output


def _helper_instance_linked(root: pathlib.Path, keep: pathlib.Path) -> None:
    """Move the output of the old instance `q/T@x` to ``keep`` and put a symlink to it there."""
    instance = root / "data" / "q" / "T@x"
    instance.rename(keep)
    instance.symlink_to(keep, target_is_directory=True)


def test_verify_reads_an_imported_directorys_sidecar_as_the_starts_removal_leaves_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`q/note` reads the directory input `data/raw/corpus`, which `pivot import` recorded: its
    `.pvt` names the content `q/note`'s lock records, and the `.pvt.listing` beside it does not
    hash to that record. The `.pvt` is a symlink through `data/q/T@x`, the output of an old
    instance of `q/T`, which is now plain, and that output is a symlink to `keep`, which holds
    the record. The start of a run of `q/T` and `q/note` removes `q/T@x`, the link with it, so
    the `.pvt` dangles when `q/note` is decided: its dry run skips `q/note`, and `pivot verify
    q/T q/note`, reading the `.pvt` as that removal leaves it, passes `q/note`, as the walk
    decides it. `pivot verify q/note` alone, whose run removes no instance, reads the `.pvt`
    standing and fails `q/note` with the refusal of its listing."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_seeded(runner, root)
        locked = lock.StageLock("q/note", lock.get_stages_dir(root / ".pivot")).read(foresee=None)
        assert locked is not None
        (recorded,) = locked["dep_hashes"].values()
        assert is_dir_hash(recorded)
        keep = tmp_path / "keep"
        _helper_instance_linked(root, keep)
        record = track.PvtData(
            path="corpus",
            hash=recorded["hash"],
            size=recorded["size"],
            nfiles=recorded["nfiles"],
            source=track.ImportSource(
                repo="https://example.com/source.git",
                rev="main",
                rev_lock="0" * 40,
                stage="p/corpus",
                path="data/p/corpus",
                remote="s3://bucket/cache",
            ),
        )
        track.write_pvt_file(keep / "corpus.pvt", record)
        corpus = root / "data" / "raw" / "corpus"
        (corpus.parent / "corpus.pvt").symlink_to(os.path.join("..", "q", "T@x", "corpus.pvt"))
        (corpus.parent / "corpus.pvt.listing").write_text("not a listing\n")
        (root / "pipeline.py").write_text(_NOTE_PLAIN)
        files_dir = root / ".pivot" / "cache" / "files"
        with pytest.raises(exceptions.CorruptListingError) as refused:
            track.tracked_members(
                corpus,
                record,
                files_dir,
                on_stale=listing.OnStale.REFUSE,
                published=cache.Published(files_dir),
                view=workspace.DISK,
            )

        both = runner.invoke(cli.cli, ["verify", "q/T", "q/note", "--json"])
        alone = runner.invoke(cli.cli, ["verify", "q/note", "--json"])
        dry = json.loads(runner.invoke(cli.cli, ["repro", "--dry-run", "--json"]).stdout)

    assert {
        "both": (both.exit_code, test_verify._verified_stages(both.stdout)),
        "alone": (alone.exit_code, test_verify._verified_stages(alone.stdout)),
        "dry run": (dry["stages"]["q/note"]["outcome"], sorted(dry["would_remove"])),
    } == {
        "both": (1, {"q/T": ("failed", "No previous run"), "q/note": ("passed", "")}),
        "alone": (1, {"q/note": ("failed", refused.value.with_remedy())}),
        "dry run": ("skip", ["q/T@x"]),
    }, both.output + alone.output


def test_verify_reads_an_output_below_an_instance_the_start_removes_as_missing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`q/T` was mapped over key x, and `q/T@x` wrote `data/q/T@x`; `q/T` is now plain. Stage
    `f` of a pipeline named `q/T@x` wrote `data/q/T@x/f.txt`, inside that output, which then
    became a symlink to `keep`, holding all of it. The start of a run of `q/T` and `q/T@x/f`
    removes `q/T@x`, the link with it, so `f`'s output is missing under its matching lock and
    the run restores it: its dry run says so, and `pivot verify q/T q/T@x/f`, reading the
    workspace as that removal leaves it, fails `f` for that missing file, as it fails a stage
    whose output a restore must bring back, never passing it for the file the link reaches."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_seeded(runner, root)
        (root / "pipeline.py").write_text(_NOTE_NESTED)
        seeded = runner.invoke(cli.cli, ["repro", "q/T@x/f"])
        assert seeded.exit_code == 0, seeded.output
        _helper_instance_linked(root, tmp_path / "keep")
        assert (root / "data" / "q" / "T@x" / "f.txt").read_text() == "f\n"

        verified = runner.invoke(cli.cli, ["verify", "q/T", "q/T@x/f", "--json"])
        dry = json.loads(runner.invoke(cli.cli, ["repro", "--dry-run", "--json"]).stdout)

    assert {
        "verify": (verified.exit_code, test_verify._verified_stages(verified.stdout)),
        "dry run": (dry["stages"]["q/T@x/f"]["outcome"], sorted(dry["would_remove"])),
    } == {
        "verify": (
            1,
            {
                "q/T": ("failed", "No previous run"),
                "q/T@x/f": ("failed", "Missing files: data/q/T@x/f.txt"),
            },
        ),
        "dry run": ("restore", ["q/T@x"]),
    }, verified.output


# =============================================================================
# An Output Missing From the Workspace, Its Object in the Cache
# =============================================================================

_COPY = """\
from pivot import Pipeline, stage


@stage
def copy(text: str) -> str:
    return text


with Pipeline("p") as pipeline:
    copy(pipeline.input("in.txt", t=str))
"""
"""`p/copy`, which writes its input's text to `data/p/copy.txt`."""


@pytest.mark.parametrize(
    ("removed", "flags", "verified", "outcome"),
    [
        pytest.param((), (), (0, ("passed", "")), "skip", id="present"),
        pytest.param(
            ("data/p/copy.txt",),
            (),
            (1, ("failed", "Missing files: data/p/copy.txt")),
            "restore",
            id="missing",
        ),
        pytest.param(
            (), ("--allow-missing",), (0, ("passed", "")), "skip", id="present-allow-missing"
        ),
        pytest.param(
            ("data/p/copy.txt",),
            ("--allow-missing",),
            (0, ("passed", "")),
            "restore",
            id="missing-allow-missing",
        ),
    ],
)
def test_verify_reads_an_output_missing_from_the_workspace_whose_object_the_cache_holds(  # noqa: PLR0913 - the case beside its expected results
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    removed: tuple[str, ...],
    flags: tuple[str, ...],
    verified: tuple[int, tuple[str, str]],
    outcome: str,
) -> None:
    """`p/copy` ran, so its lock matches and the cache holds its output's object. With that
    output removed from the workspace (``removed``), the walk restores `p/copy` from the cache,
    and `pivot verify` fails it for the missing file, as it fails a stage whose output a restore
    must bring back; with `--allow-missing`, which asks only that each object be in the cache or
    on the remote (here one that holds nothing), verify passes it on the cache's copy. With the
    output in place the walk skips `p/copy`, and verify passes it with or without the flag."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "in.txt").write_text("text\n")
        (root / "pipeline.py").write_text(_COPY)
        seeded = runner.invoke(cli.cli, ["repro"])
        assert seeded.exit_code == 0, seeded.output
        for path in removed:
            (root / path).unlink()

        dry = json.loads(runner.invoke(cli.cli, ["repro", *flags, "--dry-run", "--json"]).stdout)
        test_verify._setup_mock_remote(mocker, files_exist_on_remote=False)
        result = runner.invoke(cli.cli, ["verify", *flags, "--json"])

    exit_code, row = verified
    assert {
        "verify": (result.exit_code, test_verify._verified_stages(result.stdout)),
        "dry run": dry["stages"]["p/copy"]["outcome"],
    } == {"verify": (exit_code, {"p/copy": row}), "dry run": outcome}, result.output


# =============================================================================
# A Tracked Directory's Listing, as the Run's Start Reads It
# =============================================================================

_V1 = "a,b\n1,2\n"
_V2 = "a,b\n3,4\n"

_TRACKED_HEADER = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def X(seen: pathlib.Path) -> str:
    return seen.read_text().upper()


"""

_TRACKED_MAPPED = (
    _TRACKED_HEADER
    + """\
@stage
def T(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {"L.txt": LISTING}


with Pipeline("q") as pipeline:
    T(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
    X(pipeline.input("csv", path="trk/x.csv", t=pathlib.Path))
"""
)
"""`q/T` mapped over `q/plan`'s files, so `q/T@x` writes `data/q/T@x/L.txt` holding ``LISTING``,
and `q/X` reading `trk/x.csv`, a file of the tracked directory `trk/`."""

_TRACKED_PLAIN = (
    _TRACKED_HEADER
    + """\
@stage
def T(
    entries: dict[str, int],
) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"t": len(entries)}


with Pipeline("q") as pipeline:
    T(pipeline.input("plan.yaml", t=dict[str, int]))
    X(pipeline.input("csv", path="trk/x.csv", t=pathlib.Path))
"""
)
"""`_TRACKED_MAPPED` with `q/T` no longer mapped (a plot)."""

_X_ONLY = """\
import pathlib

from pivot import Pipeline, stage


@stage
def X(seen: pathlib.Path) -> str:
    return seen.read_text().upper()


with Pipeline("q") as pipeline:
    X(pipeline.input("csv", path="trk/x.csv", t=pathlib.Path))
"""
"""`q/X` alone, reading `trk/x.csv`."""


def _helper_ok(runner: click.testing.CliRunner, *args: str) -> None:
    result = runner.invoke(cli.cli, list(args))
    assert result.exit_code == 0, result.output


def _helper_rmtree(path: pathlib.Path) -> None:
    """Remove the directory ``path``, giving each directory below it its owner bits first."""
    for directory, _, _ in os.walk(path):
        pathlib.Path(directory).chmod(0o755)
    shutil.rmtree(path)


def _helper_tracked(runner: click.testing.CliRunner, root: pathlib.Path, text: str) -> None:
    """`trk/x.csv` holding ``text``, and `trk/` tracked again (``pivot track --force``)."""
    trk = root / "trk"
    if trk.exists():
        trk.chmod(0o755)
        (trk / "x.csv").unlink()
    else:
        trk.mkdir()
    (trk / "x.csv").write_text(text)
    _helper_ok(runner, "track", "--force", "trk")


def _helper_drop_object(root: pathlib.Path, content_hash: str) -> None:
    """Remove the cache's object at ``content_hash``."""
    cached = cache.get_cache_path(root / ".pivot" / "cache" / "files", content_hash)
    cached.parent.chmod(0o755)
    cached.unlink()


def _helper_old_instance_project(
    runner: click.testing.CliRunner, root: pathlib.Path, *, linked: bool
) -> None:
    """`q/T` was mapped over key x, and `q/T@x` wrote `data/q/T@x/L.txt` holding `trk/`'s listing
    at `_V2`; `q/X` read `trk/x.csv` at `_V1`, which its lock records. Then `q/T` became plain,
    so the run's start removes `q/T@x`, and `trk/` was tracked again at `_V2`; the cache lacks
    the object at that listing's hash (also `L.txt`'s object, copied out), and `trk/` is
    missing. With ``linked`` `trk.pvt.listing` is a symlink to `data/q/T@x/L.txt`; else it is
    the file `pivot track` wrote."""
    (root / ".pivot" / "config.yaml").write_text("cache:\n  checkout_mode:\n  - copy\n")
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text("x: 1\n")
    committed = root / "trk.pvt.listing"
    _helper_tracked(runner, root, _V2)
    v2_listing = committed.read_text()
    v2 = track.read_pvt_file(root / "trk.pvt")
    assert v2 is not None
    _helper_tracked(runner, root, _V1)
    (root / "pipeline.py").write_text(_TRACKED_MAPPED.replace("LISTING", repr(v2_listing)))
    _helper_ok(runner, "repro")
    (root / "pipeline.py").write_text(_TRACKED_PLAIN)
    _helper_tracked(runner, root, _V2)
    assert committed.read_text() == v2_listing
    _helper_drop_object(root, v2["hash"])
    if linked:
        committed.unlink()
        committed.symlink_to("data/q/T@x/L.txt")
    _helper_rmtree(root / "trk")
    assert committed.read_text() == v2_listing


def _helper_leftover_project(
    runner: click.testing.CliRunner, root: pathlib.Path, *, earlier_restore: bool
) -> None:
    """`q/X` reads `trk/x.csv` and never ran; `trk/` is tracked and missing, its file objects in
    the cache but not its listing's. `trk.pvt.listing` is a symlink to the listing in a restore
    temporary `.pivot_restore_x.dir/` two hours old in the project root, which a directory
    restore there clears as stale (`trk/`'s own restore, after it reads that listing). With
    ``earlier_restore``, the tracked directory `aa/` is missing too, its objects in the cache:
    its restore comes first, in the sorted order, and clears the temporary before `trk/`'s
    restore reads the listing."""
    (root / "pipeline.py").write_text(_X_ONLY)
    _helper_tracked(runner, root, _V2)
    committed = root / "trk.pvt.listing"
    listed = committed.read_bytes()
    record = track.read_pvt_file(root / "trk.pvt")
    assert record is not None
    if earlier_restore:
        (root / "aa").mkdir()
        (root / "aa" / "a.txt").write_text("a")
        _helper_ok(runner, "track", "aa")
        _helper_rmtree(root / "aa")
    leftover = root / ".pivot_restore_x.dir"
    leftover.mkdir()
    (leftover / "L.txt").write_bytes(listed)
    old = time.time() - 2 * 60 * 60
    os.utime(leftover, (old, old))
    committed.unlink()
    committed.symlink_to(".pivot_restore_x.dir/L.txt")
    _helper_drop_object(root, record["hash"])
    _helper_rmtree(root / "trk")


class _Decided(NamedTuple):
    """How a run or a prediction of it ended: its exit code, its error (its stderr from its last
    `Error:` line; empty where it exits 0), and each stage's outcome and run key."""

    code: int
    error: str
    stages: dict[str, tuple[object, object]]


def _helper_predicted(result: click.testing.Result, *, text: bool) -> _Decided:
    """A prediction's ``_Decided``: its stages from `--explain`'s text on stderr (``text``) or
    from the `--json` document, none where it refuses."""
    error = keep_going_agreement._error(result.stderr, ())
    if result.exit_code != 0:
        return _Decided(result.exit_code, error, {})
    if text:
        rows = agreement._text_rows(result.stderr)
        return _Decided(
            0, error, {name: (seen.outcome, seen.run_key) for name, seen in rows.items()}
        )
    stages = json.loads(result.stdout)["stages"]
    return _Decided(
        0, error, {name: (row["outcome"], row["run_key"]) for name, row in stages.items()}
    )


def _helper_ran(result: click.testing.Result) -> _Decided:
    """A `--json` run's ``_Decided``: each stage it completed."""
    completed = helpers.completed_stages(result.stdout) if result.exit_code == 0 else {}
    return _Decided(
        result.exit_code,
        keep_going_agreement._error(result.stderr, ()),
        {name: (event["outcome"], event["run_key"]) for name, event in completed.items()},
    )


_TRACKED_SURFACES = {
    "allow-missing dry run": (("repro", "--allow-missing", "--dry-run", "--json"), False),
    "allow-missing explain": (("repro", "--allow-missing", "--explain"), True),
    "allow-missing keep-going dry run": (
        ("repro", "--allow-missing", "--keep-going", "--dry-run", "--json"),
        False,
    ),
    "allow-missing keep-going explain": (
        ("repro", "--allow-missing", "--keep-going", "--explain"),
        True,
    ),
    "checkout-missing dry run": (("repro", "--checkout-missing", "--dry-run", "--json"), False),
    "checkout-missing explain": (("repro", "--checkout-missing", "--explain"), True),
    "checkout-missing keep-going dry run": (
        ("repro", "--checkout-missing", "--keep-going", "--dry-run", "--json"),
        False,
    ),
    "checkout-missing keep-going explain": (
        ("repro", "--checkout-missing", "--keep-going", "--explain"),
        True,
    ),
    "leave-out dry run": (
        ("repro", "--all", "--keep-going", "--checkout-missing", "--dry-run", "--json"),
        False,
    ),
}
"""Each prediction of a run that brings the missing `trk/` back: by its `.pvt` (`--allow-missing`)
or by the start's restore (`--checkout-missing`), with whether it prints `--explain`'s text."""

# The predictions each test can read, by its name
_EVERY = {
    "test_tracked_listing_predictions_read_it_as_the_start_reads_it": tuple(_TRACKED_SURFACES),
    "test_checkout_missing_predictions_take_the_listing_each_restore_reads": tuple(
        name for name in _TRACKED_SURFACES if name.startswith("checkout-missing")
    ),
}

# The predictions each case reads in the normal test job, by its node name: between them the
# cases of each test read each prediction it can read (``_EVERY``)
_PARTS: dict[str, tuple[str, ...]] = {
    "test_tracked_listing_predictions_read_it_as_the_start_reads_it[linked]": (
        "allow-missing dry run",
        "allow-missing keep-going explain",
        "checkout-missing explain",
        "checkout-missing keep-going dry run",
        "leave-out dry run",
    ),
    "test_tracked_listing_predictions_read_it_as_the_start_reads_it[file]": (
        "allow-missing explain",
        "allow-missing keep-going dry run",
        "checkout-missing dry run",
        "checkout-missing keep-going explain",
    ),
    "test_checkout_missing_predictions_take_the_listing_each_restore_reads"
    + "[its-own-restore-clears-it-after]": (
        "checkout-missing dry run",
        "checkout-missing keep-going explain",
    ),
    "test_checkout_missing_predictions_take_the_listing_each_restore_reads"
    + "[an-earlier-restore-clears-it-before]": (
        "checkout-missing explain",
        "checkout-missing keep-going dry run",
    ),
}

# The full grid: each case, on every prediction its test can read
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every prediction of their test
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The predictions the case of ``request`` reads: every one its test can read (``_EVERY``)
    where the range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else its part
    (``_PARTS``)."""
    case = request.node.name
    return _EVERY[case.partition("[")[0]] if case in _SEEDED else _PARTS[case]


_LINKED_CASES: list[ParameterSet] = [
    pytest.param(True, id="linked"),
    pytest.param(False, id="file"),
]


@pytest.mark.parametrize("linked", _LINKED_CASES)
def test_tracked_listing_predictions_read_it_as_the_start_reads_it(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    linked: bool,
) -> None:
    """`_helper_old_instance_project`'s project. The run `pivot repro --checkout-missing
    --keep-going` reads `trk.pvt.listing` at its start's step 4, before it removes `q/T@x`,
    restores `trk/` at `_V2` from it, removes `q/T@x` (the link then dangles) and runs `q/X`,
    whose lock records `_V1`. Each prediction of a run that brings `trk/` back, by its `.pvt`
    or by that restore, that the case reads (``_surfaces``) takes the listing as step 4 reads
    it, never as the removal of `q/T@x` leaves it, and gives each stage the run's outcome and
    run key, with the link (``linked``) as with the file `pivot track` wrote."""
    surfaces = _surfaces(request)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_old_instance_project(runner, root, linked=linked)
        predicted = {
            name: _helper_predicted(runner.invoke(cli.cli, list(args)), text=text)
            for name, (args, text) in _TRACKED_SURFACES.items()
            if name in surfaces
        }
        ran = runner.invoke(cli.cli, ["repro", "--checkout-missing", "--keep-going", "--json"])
        after = {
            "trk/x.csv": (root / "trk" / "x.csv").read_text(),
            "q/T@x": os.path.lexists(root / "data" / "q" / "T@x"),
        }

    decided = _helper_ran(ran)
    assert (decided.code, decided.stages["q/X"][0], after) == (
        0,
        "run",
        {"trk/x.csv": _V2, "q/T@x": False},
    ), ran.output
    assert {
        name: seen._replace(
            stages={stage: row for stage, row in seen.stages.items() if stage in decided.stages}
        )
        for name, seen in predicted.items()
    } == dict.fromkeys(predicted, decided), ran.output


_RESTORE_ORDER_CASES: list[ParameterSet] = [
    pytest.param(False, (0, True), id="its-own-restore-clears-it-after"),
    pytest.param(True, (1, False), id="an-earlier-restore-clears-it-before"),
]


@pytest.mark.parametrize(("earlier_restore", "ran_and_restored"), _RESTORE_ORDER_CASES)
def test_checkout_missing_predictions_take_the_listing_each_restore_reads(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    earlier_restore: bool,
    ran_and_restored: tuple[int, bool],
) -> None:
    """`_helper_leftover_project`'s project. The run `pivot repro --checkout-missing` reads
    `trk.pvt.listing` once, at its start, where `trk/`'s restore reads it. Where only that
    restore clears the temporary, after its read, it restores `trk/` and runs `q/X`; where
    `aa/`'s restore clears it first (``earlier_restore``), the listing link dangles, the cache
    lacks the listing, `trk/` stays missing and the run refuses before any stage. Each
    prediction the case reads (``_surfaces``) reads the listing as that restore reads it, once,
    in the restores' order, and gives the run's error or each stage's outcome and run key."""
    surfaces = _surfaces(request)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_leftover_project(runner, root, earlier_restore=earlier_restore)
        predicted = {
            name: _helper_predicted(runner.invoke(cli.cli, list(args)), text=text)
            for name, (args, text) in _TRACKED_SURFACES.items()
            if name in surfaces
        }
        ran = runner.invoke(cli.cli, ["repro", "--checkout-missing", "--json"])
        restored = (root / "trk" / "x.csv").is_file()

    decided = _helper_ran(ran)
    assert (decided.code, restored) == ran_and_restored, ran.output
    assert predicted == dict.fromkeys(predicted, decided), ran.output


def test_verify_allow_missing_reads_a_tracked_listing_as_the_start_reads_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """`_helper_old_instance_project`'s project, `trk.pvt.listing` the symlink to
    `data/q/T@x/L.txt`, and a remote that holds nothing. `pivot verify --allow-missing` takes
    `trk/`'s listing as the run's start reads it, before the removal of `q/T@x` leaves the link
    dangling: `q/X`'s input changed, as the run that brings `trk/` back runs it, and `trk/`'s
    committed listing, read through the link, hashes to its record."""
    test_verify._setup_mock_remote(mocker, files_exist_on_remote=False)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_old_instance_project(runner, root, linked=True)
        verified = runner.invoke(cli.cli, ["verify", "--allow-missing", "--json"])

    assert (verified.exit_code, test_verify._verified_stages(verified.stdout)) == (
        1,
        {
            "q/T": ("failed", "No previous run"),
            "q/X": ("failed", "Input dependencies changed: csv"),
        },
    ), verified.output


def test_tracked_listing_parts_cover_every_prediction() -> None:
    """Each case of the tests that predict has a part (``_PARTS``), and each part is a part of
    the predictions its test can read (``_EVERY``), never empty; between them the parts of each
    test hold each prediction it can read, and so each of ``_TRACKED_SURFACES``. A set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)
    tests = (
        (test_tracked_listing_predictions_read_it_as_the_start_reads_it, _LINKED_CASES),
        (
            test_checkout_missing_predictions_take_the_listing_each_restore_reads,
            _RESTORE_ORDER_CASES,
        ),
    )
    held = dict[str, set[str]]()

    assert set(_PARTS) == {
        f"{test.__name__}[{param.id}]" for test, params in tests for param in params
    }
    for case, part in _PARTS.items():
        test = case.partition("[")[0]
        assert part and set(part) <= set(_EVERY[test]), case
        held[test] = held.get(test, set[str]()) | set(part)
    assert held == {test: set(every) for test, every in _EVERY.items()}
    assert {surface for part in _PARTS.values() for surface in part} == set(_TRACKED_SURFACES)
    assert outside is None, outside
