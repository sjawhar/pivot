"""Each prediction follows what the run's restores write before it reads: a link a restore makes,
a parent directory it recreates, a sidecar a user's link reaches through a restored target, and a
cache object an edit through a hard link changed, which a directory's restore stages.

The normal test job runs each test case on a part of its predictions (``_PARTS``), with the run
they predict: between them the parts hold every prediction, the regression rows of one test hold
every prediction of that test between them (``_REGRESSION_GROUPS``), and a lone regression row's
part holds the prediction its defect was first seen on (``_FIRST_SEEN``).
``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0 to N-1 of the full grid (``_FULL``, each case on every
prediction), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a range that is empty or reaches
past the grid fails ``test_restored_entry_parts_cover_every_prediction``.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
import xxhash
import yaml

from pivot.storage import cache, removal
from tests import helpers
from tests.cli import test_restored_code_decisions as restored
from tests.cli import test_shared_run_cache as shared
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


_HEADER = """\
from typing import Annotated

from pivot import Pipeline, directory, no_fingerprint, stage


@stage
def u(raw: str) -> str:
    return raw + 'u\\n'


@stage
def d(raw: str) -> Annotated[dict[str, str], directory]:
    return {'member.txt': raw + 'd\\n'}


"""
_CONSUMER = """\
@stage
@no_fingerprint(code_deps=[DECLARED])
def n(raw: object) -> str:
    return 'consumer\\n'


with Pipeline('p') as pipeline:
    n(PRODUCER(pipeline.input('seed.txt')))
"""
_CSV = """\
from typing import Annotated

import pandas
from pivot import Pipeline, loaders, stage


@stage
def inc() -> Annotated[pandas.DataFrame, loaders.CSV()]:
    return pandas.DataFrame({'value': [1]})


with Pipeline('h') as pipeline:
    inc()
"""
_PROBE = b"project-side probe\n"

# The predictions of `pivot repro` (``restored._helper_ordinary_predictions``), and those of a
# run given flags (``restored._helper_command_predictions``)
_ORDINARY = restored._ORDINARY_KINDS
_COMMAND = restored._COMMAND_KINDS

_LINKS_TEST = "test_predictions_follow_the_links_an_upstream_restore_makes"
_PARENT_CODE_TEST = (
    "test_a_code_dependency_on_a_parent_an_upstream_restore_recreates_is_a_directory"
)
_PARENT_INPUT_TEST = (
    "test_a_directory_input_holds_the_file_the_start_restores_into_its_recreated_parent"
)
_CSV_TEST = "test_an_output_the_start_restores_from_its_sidecar_matches_its_lock"
_RECREATED_OUTPUT_TEST = "test_an_output_directory_the_start_restores_a_file_into_matches_its_lock"
_SIDECAR_LINK_TEST = "test_a_sidecar_link_is_read_after_the_restore_that_writes_its_target"
_DIRECTORY_LINK_TEST = "test_an_output_holding_a_link_to_a_directory_the_start_restores_is_restored"
_EDITED_OBJECT_TEST = (
    "test_a_directory_restore_from_an_object_edited_through_its_hard_link_ends_as_foreseen"
)
_CROSS_OUTPUT_TEST = "test_a_restore_meets_the_edit_another_outputs_check_read_in_their_object"

# The predictions each test case compares in the normal test job, by the case's node name
_PARTS: dict[str, tuple[str, ...]] = {
    f"{_LINKS_TEST}[whole-tree-symlink]": ("dry_run", "status"),
    f"{_LINKS_TEST}[single-file-symlink]": ("explain", "rpc"),
    f"{_LINKS_TEST}[filewise-member-symlink]": ("api", "status_explain"),
    f"{_LINKS_TEST}[copied-tree-control]": ("dry_run",),
    f"{_PARENT_CODE_TEST}[recreated-parent]": ("explain", "api"),
    f"{_PARENT_CODE_TEST}[empty-parent-control]": ("status",),
    f"{_PARENT_INPUT_TEST}[recreated-parent]": ("dry_run",),
    f"{_PARENT_INPUT_TEST}[empty-parent-control]": ("explain",),
    f"{_CSV_TEST}[restored-output]": ("dry_run",),
    f"{_CSV_TEST}[present-output-control]": ("explain",),
    f"{_RECREATED_OUTPUT_TEST}[present-output-control]": ("explain",),
    f"{_SIDECAR_LINK_TEST}[present-target-control]": ("rpc",),
    f"{_DIRECTORY_LINK_TEST}[present-target-control-repro]": ("dry_run",),
    f"{_DIRECTORY_LINK_TEST}[present-target-control-keep-going]": ("explain",),
    f"{_DIRECTORY_LINK_TEST}[present-target-control-leave-out]": ("dry_run",),
    f"{_EDITED_OBJECT_TEST}[hard-link-edited]": ("dry_run", "explain"),
    f"{_EDITED_OBJECT_TEST}[copy-control]": ("dry_run",),
    f"{_CROSS_OUTPUT_TEST}[shared-object]": ("dry_run", "status"),
    f"{_CROSS_OUTPUT_TEST}[private-copy-control]": ("dry_run",),
    # Regression rows: each test's rows between them hold every prediction it makes, and a lone
    # row the prediction its defect was first seen on
    f"{_RECREATED_OUTPUT_TEST}[recreated-parent]": ("dry_run",),
    f"{_RECREATED_OUTPUT_TEST}[kept-parent]": ("explain",),
    f"{_SIDECAR_LINK_TEST}[restored-target]": ("dry_run",),
    f"{_DIRECTORY_LINK_TEST}[restored-target-repro]": ("dry_run",),
    f"{_DIRECTORY_LINK_TEST}[restored-target-keep-going]": ("explain",),
    f"{_DIRECTORY_LINK_TEST}[restored-target-leave-out]": ("dry_run",),
    f"{_EDITED_OBJECT_TEST}[hard-link-hidden-edit]": _ORDINARY,
    f"{_CROSS_OUTPUT_TEST}[shared-object-hidden-edit]": _ORDINARY,
}

# The regression rows of each test with more than one, which hold every prediction of their
# test between them
_REGRESSION_GROUPS = {
    _RECREATED_OUTPUT_TEST: (
        f"{_RECREATED_OUTPUT_TEST}[recreated-parent]",
        f"{_RECREATED_OUTPUT_TEST}[kept-parent]",
    ),
    _DIRECTORY_LINK_TEST: (
        f"{_DIRECTORY_LINK_TEST}[restored-target-repro]",
        f"{_DIRECTORY_LINK_TEST}[restored-target-keep-going]",
        f"{_DIRECTORY_LINK_TEST}[restored-target-leave-out]",
    ),
}

# The prediction each lone regression row's defect was first seen on
_FIRST_SEEN = {
    f"{_SIDECAR_LINK_TEST}[restored-target]": "dry_run",
    f"{_EDITED_OBJECT_TEST}[hard-link-hidden-edit]": "dry_run",
    f"{_CROSS_OUTPUT_TEST}[shared-object-hidden-edit]": "dry_run",
}

# The full grid: each test case, on every prediction
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which compare every prediction
_SEEDED = helpers.seeded_cases(_FULL, [])

# The tests that predict `pivot repro` itself, on every prediction of ``_ORDINARY``
_ORDINARY_TESTS = (
    _LINKS_TEST,
    _PARENT_CODE_TEST,
    _SIDECAR_LINK_TEST,
    _EDITED_OBJECT_TEST,
    _CROSS_OUTPUT_TEST,
)


def _surfaces(request: pytest.FixtureRequest, every: tuple[str, ...]) -> tuple[str, ...]:
    """The predictions the test case of ``request``, which can make ``every``, compares: every
    one where the range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else its part
    (``_PARTS``)."""
    case = request.node.name
    return every if case in _SEEDED else _PARTS[case]


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "restored-entry-projects")


def _helper_seed(producer: str, directory: pathlib.Path) -> None:
    """Commit ``producer`` (u, a file, or d, a directory) alone; d is committed symlink first, so
    the cache holds its complete whole tree."""
    root, _ = helpers.git_project(directory)
    if producer == "d":
        agreement._configure(root, {"cache.checkout_mode": ["symlink", "hardlink", "copy"]})
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "seed.txt").write_text("seed\n")
    (root / "pipeline.py").write_text(
        _HEADER + f"with Pipeline('p') as pipeline:\n    {producer}(pipeline.input('seed.txt'))\n"
    )
    agreement._seed(root)


def _helper_seeded(
    projects: helpers.SharedProjects, directory: pathlib.Path, producer: str
) -> pathlib.Path:
    root, _ = projects.git_project(
        producer, functools.partial(_helper_seed, producer), directory / "case"
    )
    return root


def _helper_consumer(root: pathlib.Path, producer: str, declared: str) -> None:
    (root / "pipeline.py").write_text(
        _HEADER + _CONSUMER.replace("DECLARED", repr(declared)).replace("PRODUCER", producer)
    )


def _helper_completed(ran: agreement._Ran, stage: str) -> dict[str, object]:
    return next(
        event
        for event in ran.events
        if event["type"] == "stage_complete" and event["stage"] == stage
    )


def _helper_assert_reasons(
    predictions: dict[str, restored._Prediction], ran: agreement._Ran
) -> None:
    """Each surface gives each stage the first line of the run's reason: a prediction that
    refuses a restore's step can keep the run's outcome and run key, and name the refusal only
    in its reason."""
    reasons = {
        stage: str(_helper_completed(ran, stage)["reason"]).split("\n", 1)[0] for stage in ran
    }
    for surface, prediction in predictions.items():
        assert {stage: prediction.reasons[stage] for stage in ran} == reasons, (surface, prediction)


@pytest.mark.parametrize(
    ("producer", "modes", "declared", "drop_tree", "links", "plain", "reason"),
    [
        pytest.param(
            "d",
            ["symlink", "hardlink", "copy"],
            "data/p/d/../probe.txt",
            False,
            ["data/p/d"],
            [],
            "code file not found: data/p/d/../probe.txt",
            id="whole-tree-symlink",
        ),
        pytest.param(
            "u",
            ["symlink", "copy"],
            "data/p/u.txt/../probe.txt",
            False,
            ["data/p/u.txt"],
            [],
            "code file not found: data/p/u.txt/../probe.txt",
            id="single-file-symlink",
        ),
        pytest.param(
            "d",
            ["symlink", "copy"],
            "data/p/d/member.txt/../../probe.txt",
            True,
            ["data/p/d/member.txt"],
            ["data/p/d"],
            "code file not found: data/p/d/member.txt/../../probe.txt",
            id="filewise-member-symlink",
        ),
        pytest.param(
            "d",
            ["copy"],
            "data/p/d/../probe.txt",
            False,
            [],
            ["data/p/d", "data/p/d/member.txt"],
            None,
            id="copied-tree-control",
        ),
    ],
)
def test_predictions_follow_the_links_an_upstream_restore_makes(  # noqa: PLR0913 - one value per column
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    producer: str,
    modes: list[str],
    declared: str,
    drop_tree: bool,
    links: list[str],
    plain: list[str],
    reason: str | None,
) -> None:
    """A ``..`` after a restored link leads to the parent of the link's target in the cache, not
    to the project directory that holds the link; a copy has no such target."""
    root = _helper_seeded(projects, tmp_path, producer)
    agreement._configure(root, {"cache.checkout_mode": modes})
    (root / "data" / "p" / "probe.txt").write_bytes(_PROBE)
    (record,) = shared._lock_data(root, f"p/{producer}")["output_hashes"].values()
    tree = cache.tree_path(root / ".pivot" / "cache" / "files", record["hash"])
    output = root / "data" / "p" / ("d" if producer == "d" else "u.txt")
    removal.clear_path(output)
    if drop_tree:
        # Without the whole tree a symlink-first restore links each member to its object.
        removal.clear_path(tree)
    _helper_consumer(root, producer, declared)

    predictions = restored._helper_ordinary_predictions(root, _surfaces(request, _ORDINARY))
    assert not output.exists()
    ran = restored._helper_run(root, ("repro",))

    assert ran[f"p/{producer}"].outcome == "restore", ran.events
    assert [path for path in links if (root / path).is_symlink()] == links
    assert all(
        (root / path).resolve().is_relative_to(root / ".pivot" / "cache") for path in links
    ), links
    assert [path for path in plain if (root / path).is_symlink()] == []
    if drop_tree:
        assert not tree.exists(), "the restore built the whole tree again"
    if reason is None:
        assert ran.returncode == 0, ran.stderr
        assert ran["p/n"].outcome == "run", ran.events
        assert (root / "data" / "p" / "n.txt").read_text() == "consumer\n"
        assert shared._lock_data(root, "p/n")["code_manifest"]["file:data/p/probe.txt"] == (
            xxhash.xxh64(_PROBE).hexdigest()
        )
    else:
        assert ran.returncode == 1, ran.stderr
        assert ran["p/n"] == agreement.Seen("cannot_run", None, []), ran.events
        assert _helper_completed(ran, "p/n")["reason"] == (
            f"Stage 'p/n': fingerprinting failed: {reason}"
        )
        assert not (root / "data" / "p" / "n.txt").exists()
    restored._helper_assert_predictions(predictions, ran)


def _helper_remove_parent(root: pathlib.Path) -> None:
    removal.clear_path(root / "data" / "p")


def _helper_keep_parent(root: pathlib.Path) -> None:
    (root / "data" / "p" / "u.txt").unlink()
    assert list((root / "data" / "p").iterdir()) == []


@pytest.mark.parametrize(
    "remove",
    [
        pytest.param(_helper_remove_parent, id="recreated-parent"),
        pytest.param(_helper_keep_parent, id="empty-parent-control"),
    ],
)
def test_a_code_dependency_on_a_parent_an_upstream_restore_recreates_is_a_directory(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    remove: Callable[[pathlib.Path], None],
) -> None:
    """u's restore makes data/p again to write data/p/u.txt in it, so n's code dependency on
    data/p is a directory, whether the directory was gone or stayed empty."""
    root = _helper_seeded(projects, tmp_path, "u")
    _helper_consumer(root, "u", "data/p")
    remove(root)

    predictions = restored._helper_ordinary_predictions(root, _surfaces(request, _ORDINARY))
    assert not (root / "data" / "p" / "u.txt").exists()
    ran = restored._helper_run(root, ("repro",))

    assert ran.returncode == 1, ran.stderr
    assert ran["p/u"].outcome == "restore", ran.events
    assert ran["p/n"] == agreement.Seen("cannot_run", None, []), ran.events
    assert _helper_completed(ran, "p/n")["reason"] == (
        f"Stage 'p/n': fingerprinting failed: [Errno 21] Is a directory: '{root / 'data' / 'p'}'"
    )
    assert (root / "data" / "p" / "u.txt").read_text() == "seed\nu\n"
    assert not (root / "data" / "p" / "n.txt").exists()
    restored._helper_assert_predictions(predictions, ran)


_READER = """\
import pathlib

from pivot import Pipeline, stage


@stage
def r(seen: pathlib.Path) -> dict[str, str]:
    return {str(path.relative_to(seen)): path.read_text() for path in seen.rglob('*')}


with Pipeline('p') as pipeline:
    r(pipeline.input('q', path='data/q', t=pathlib.Path))
"""


def _helper_sidecar_seed(directory: pathlib.Path) -> None:
    """A root-level seed.pvt whose path names data/q/f.txt, its object cached, and no data/q:
    discovery takes the sidecar with a warning and still restores the file it names."""
    root, home = helpers.git_project(directory)
    held = root / "data" / "q"
    held.mkdir(parents=True)
    (held / "f.txt").write_text("f\n")
    (root / "pipeline.py").write_text(_READER)
    helpers.ok(helpers.run_pivot(root, home, "track", "data/q/f.txt"))
    document = yaml.safe_load((held / "f.txt.pvt").read_text())
    document["path"] = "data/q/f.txt"
    (root / "seed.pvt").write_text(yaml.safe_dump(document, sort_keys=False))
    removal.clear_path(held)


def _helper_absent_parent(root: pathlib.Path) -> None:
    """Leave data/q absent."""


def _helper_empty_parent(root: pathlib.Path) -> None:
    (root / "data" / "q").mkdir()


@pytest.mark.parametrize(
    "parent",
    [
        pytest.param(_helper_absent_parent, id="recreated-parent"),
        pytest.param(_helper_empty_parent, id="empty-parent-control"),
    ],
)
def test_a_directory_input_holds_the_file_the_start_restores_into_its_recreated_parent(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    parent: Callable[[pathlib.Path], None],
) -> None:
    """With --checkout-missing the run's start restores data/q/f.txt, making data/q where it was
    absent, so p/r's input data/q holds that file, as it does where data/q stayed empty."""
    root, _ = projects.git_project("sidecar", _helper_sidecar_seed, tmp_path / "case")
    parent(root)
    command = ("repro", "--checkout-missing")

    predictions = restored._helper_command_predictions(root, command, _surfaces(request, _COMMAND))
    assert not (root / "data" / "q" / "f.txt").exists()
    ran = restored._helper_run(root, command)

    assert ran.returncode == 0, ran.stderr
    assert ran["p/r"].outcome == "run", ran.events
    assert ran["p/r"].run_key is not None
    assert (root / "data" / "q" / "f.txt").read_text() == "f\n"
    assert yaml.safe_load((root / "data" / "p" / "r.yaml").read_text()) == {"f.txt": "f\n"}
    restored._helper_assert_predictions(predictions, ran)


def _helper_csv_seed(directory: pathlib.Path) -> None:
    """h/inc writes data/h/inc.csv, which is data/inc.csv through data/h -> .; committed, then
    data/inc.csv tracked while h/inc was not declared."""
    root, home = helpers.git_project(directory)
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "h").symlink_to(".", target_is_directory=True)
    (root / "pipeline.py").write_text(_CSV)
    agreement._seed(root)
    assert (root / "data" / "inc.csv").read_text() == "value\n1\n"
    (root / "pipeline.py").write_text("from pivot import Pipeline\npipeline = Pipeline('h')\n")
    helpers.ok(helpers.run_pivot(root, home, "track", "data/inc.csv"))
    (root / "pipeline.py").write_text(_CSV)


@pytest.mark.parametrize(
    "missing", [True, False], ids=["restored-output", "present-output-control"]
)
def test_an_output_the_start_restores_from_its_sidecar_matches_its_lock(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
) -> None:
    """With --checkout-missing the run's start restores data/inc.csv from its .pvt, so h/inc's
    output matches its lock and h/inc skips, keeping the output."""
    root, _ = projects.git_project("csv", _helper_csv_seed, tmp_path / "case")
    before = shared._lock_data(root, "h/inc")
    output = root / "data" / "inc.csv"
    if missing:
        output.unlink()
    command = ("repro", "--checkout-missing")

    predictions = restored._helper_command_predictions(root, command, _surfaces(request, _COMMAND))
    assert output.exists() is not missing
    ran = restored._helper_run(root, command)

    assert ran.returncode == 0, ran.stderr
    assert ran["h/inc"] == agreement.Seen("skip", ran["h/inc"].run_key, []), ran.events
    assert ran["h/inc"].run_key is not None
    assert _helper_completed(ran, "h/inc")["reason"] == "unchanged", ran.events
    assert (root / "data" / "h").resolve() == root / "data"
    assert output.read_text() == "value\n1\n"
    assert (root / "data" / "inc.csv.pvt").is_file()
    assert shared._lock_data(root, "h/inc") == before
    restored._helper_assert_predictions(predictions, ran)
    assert {surface: found.reasons["h/inc"] for surface, found in predictions.items()} == (
        dict.fromkeys(predictions, "unchanged")
    )


_DIRECTORY_OUTPUT = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def q() -> Annotated[dict[str, str], directory]:
    return {'f.txt': 'f\\n'}


with Pipeline('p') as pipeline:
    q()
"""


def _helper_directory_output_seed(directory: pathlib.Path) -> None:
    """p/q writes data/p/q/f.txt; then, while p/q was not declared, data/p/q/f.txt was tracked
    by seed.pvt, a sidecar outside p/q's output, so removing that output keeps its sidecar."""
    root, home = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_DIRECTORY_OUTPUT)
    agreement._seed(root)
    (root / "pipeline.py").write_text("from pivot import Pipeline\npipeline = Pipeline('p')\n")
    helpers.ok(helpers.run_pivot(root, home, "track", "data/p/q/f.txt"))
    sidecar = root / "data" / "p" / "q" / "f.txt.pvt"
    document = yaml.safe_load(sidecar.read_text())
    document["path"] = "data/p/q/f.txt"
    (root / "seed.pvt").write_text(yaml.safe_dump(document, sort_keys=False))
    sidecar.unlink()
    (root / "pipeline.py").write_text(_DIRECTORY_OUTPUT)


def _helper_remove_directory_output(root: pathlib.Path) -> None:
    removal.clear_path(root / "data" / "p" / "q")


def _helper_empty_directory_output(root: pathlib.Path) -> None:
    (root / "data" / "p" / "q" / "f.txt").unlink()


def _helper_keep_directory_output(root: pathlib.Path) -> None:
    """Leave p/q's output in place."""


@pytest.mark.parametrize(
    ("change", "restores"),
    [
        pytest.param(_helper_remove_directory_output, True, id="recreated-parent"),
        pytest.param(_helper_empty_directory_output, True, id="kept-parent"),
        pytest.param(_helper_keep_directory_output, False, id="present-output-control"),
    ],
)
def test_an_output_directory_the_start_restores_a_file_into_matches_its_lock(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    change: Callable[[pathlib.Path], None],
    restores: bool,
) -> None:
    """With --checkout-missing the run's start restores data/p/q/f.txt from seed.pvt, making
    data/p/q where it was absent, so p/q's output directory matches its lock and p/q skips, as
    where data/p/q stayed or f.txt stood."""
    root, _ = projects.git_project(
        "directory-output", _helper_directory_output_seed, tmp_path / "case"
    )
    before = shared._lock_data(root, "p/q")
    output = root / "data" / "p" / "q"
    change(root)
    command = ("repro", "--checkout-missing")

    predictions = restored._helper_command_predictions(root, command, _surfaces(request, _COMMAND))
    assert (output / "f.txt").exists() is not restores
    ran = restored._helper_run(root, command)

    assert ran.returncode == 0, ran.stderr
    assert ran["p/q"] == agreement.Seen("skip", ran["p/q"].run_key, []), ran.events
    assert ran["p/q"].run_key is not None
    assert {path.name: path.read_text() for path in output.iterdir()} == {"f.txt": "f\n"}
    assert shared._lock_data(root, "p/q") == before
    restored._helper_assert_predictions(predictions, ran)
    _helper_assert_reasons(predictions, ran)


_OTHER = "x,y\n1,2\n"
_SIDECAR_LINK = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a() -> Annotated[dict[str, str], directory]:
    return {'meta.pvt': SIDECAR}


@stage
def b(parts: dict[str, str]) -> str:
    return 'b:' + str(len(parts))


with Pipeline('p') as pipeline:
    b(a())
"""


def _helper_sidecar_link_seed(directory: pathlib.Path) -> None:
    """p/a writes data/p/a/meta.pvt, the sidecar `pivot track` writes for other.csv in a project
    of its own, and p/b, which reads p/a's output, writes data/p/b.txt; both run and committed."""
    side = directory / "side"
    side.mkdir()
    side_root, side_home = helpers.git_project(side)
    (side_root / "other.csv").write_text(_OTHER)
    helpers.ok(helpers.run_pivot(side_root, side_home, "track", "other.csv"))
    sidecar = (side_root / "other.csv.pvt").read_text()
    removal.clear_path(side)
    root, home = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_SIDECAR_LINK.replace("SIDECAR", repr(sidecar)))
    agreement._seed(root)
    for args in (("add", "-A"), ("commit", "-qm", "seeded")):
        helpers.ok(helpers.run_cli(root, home, "git", *args))


def _helper_remove_output(root: pathlib.Path) -> None:
    removal.clear_path(root / "data" / "p" / "a")


def _helper_keep_output(root: pathlib.Path) -> None:
    """Leave p/a's output in place."""


@pytest.mark.parametrize(
    ("remove", "producer_outcome"),
    [
        pytest.param(_helper_remove_output, "restore", id="restored-target"),
        pytest.param(_helper_keep_output, "skip", id="present-target-control"),
    ],
)
def test_a_sidecar_link_is_read_after_the_restore_that_writes_its_target(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    remove: Callable[[pathlib.Path], None],
    producer_outcome: str,
) -> None:
    """data/p/b.txt.pvt is a user's link to a/meta.pvt, which p/a writes. The run restores p/a's
    output before it reads the link, so the link tracks other.csv, not p/b's output, and p/b's
    restore replaces nothing a user owns, as where p/a's output stood."""
    root, _ = projects.git_project("sidecar-link", _helper_sidecar_link_seed, tmp_path / "case")
    produced = root / "data" / "p"
    sidecar = (produced / "a" / "meta.pvt").read_text()
    assert yaml.safe_load(sidecar)["path"] == "other.csv"
    (produced / "b.txt").unlink()
    remove(root)
    link = produced / "b.txt.pvt"
    link.symlink_to("a/meta.pvt")
    (produced / "other.csv").write_text(_OTHER)

    predictions = restored._helper_ordinary_predictions(root, _surfaces(request, _ORDINARY))
    assert not (produced / "b.txt").exists()
    ran = restored._helper_run(root, ("repro",))

    assert ran.returncode == 0, ran.stderr
    assert ran["p/a"].outcome == producer_outcome, ran.events
    assert ran["p/b"].outcome == "restore", ran.events
    assert (produced / "b.txt").read_text() == "b:1"
    assert link.readlink().as_posix() == "a/meta.pvt"
    assert link.read_text() == sidecar
    restored._helper_assert_predictions(predictions, ran)
    _helper_assert_reasons(predictions, ran)


_LINKED_OUTPUT = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def s() -> Annotated[dict[str, str], directory]:
    return {'a.txt': 'a\\n'}


with Pipeline('p') as pipeline:
    s()
"""


def _helper_linked_output_seed(directory: pathlib.Path) -> None:
    """p/s run, then data/d tracked and committed, then a user's link data/p/s/x.pvt -> ../../d
    put in p/s's output; a.txt is edited too, since a link named *.pvt is no part of the output's
    hash, so p/s's output differs from its lock."""
    root, home = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_LINKED_OUTPUT)
    agreement._seed(root)
    tracked = root / "data" / "d"
    tracked.mkdir()
    (tracked / "f.txt").write_text("tracked\n")
    helpers.ok(helpers.run_pivot(root, home, "track", "data/d"))
    for args in (("add", "-A"), ("commit", "-qm", "tracked data/d")):
        helpers.ok(helpers.run_cli(root, home, "git", *args))
    output = root / "data" / "p" / "s"
    (output / "x.pvt").symlink_to("../../d")
    # A new file: the old one may be a read-only link of its cache object
    (output / "a.txt").unlink()
    (output / "a.txt").write_text("edited\n")


def _helper_remove_tracked(root: pathlib.Path) -> None:
    removal.clear_path(root / "data" / "d")


def _helper_keep_tracked(root: pathlib.Path) -> None:
    """Leave data/d in place."""


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(("repro", "--checkout-missing"), id="repro"),
        pytest.param(("repro", "--keep-going", "--checkout-missing"), id="keep-going"),
        pytest.param(("repro", "--all", "--keep-going", "--checkout-missing"), id="leave-out"),
    ],
)
@pytest.mark.parametrize(
    "remove",
    [
        pytest.param(_helper_remove_tracked, id="restored-target"),
        pytest.param(_helper_keep_tracked, id="present-target-control"),
    ],
)
def test_an_output_holding_a_link_to_a_directory_the_start_restores_is_restored(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    remove: Callable[[pathlib.Path], None],
    command: tuple[str, ...],
) -> None:
    """p/s's output holds a user's link x.pvt to data/d, a tracked directory. The run's start
    restores data/d before p/s's turn, so the link names a directory, not a sidecar, and p/s's
    restore replaces nothing a user owns, as where data/d stood."""
    root, _ = projects.git_project("linked-output", _helper_linked_output_seed, tmp_path / "case")
    remove(root)
    tracked = root / "data" / "d"
    output = root / "data" / "p" / "s"
    present = tracked.exists()

    predictions = restored._helper_command_predictions(root, command, _surfaces(request, _COMMAND))
    assert (tracked.exists(), (output / "a.txt").read_text()) == (present, "edited\n")
    ran = restored._helper_run(root, command)

    assert ran.returncode == 0, ran.stderr
    assert ran["p/s"].outcome == "restore", ran.events
    assert (tracked / "f.txt").read_text() == "tracked\n"
    assert (output / "a.txt").read_text() == "a\n"
    restored._helper_assert_predictions(predictions, ran)
    _helper_assert_reasons(predictions, ran)


_EDITED_DIRECTORY = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a(raw: str) -> Annotated[dict[str, str], directory]:
    return {"out.txt": raw.upper()}


@stage
def b(files: dict[str, str]) -> str:
    return "".join(files[name] for name in sorted(files)) + "!"


with Pipeline("p") as pipeline:
    b(a(pipeline.input("seed.txt")))
"""


def _helper_edited_directory_seed(mode: str, directory: pathlib.Path) -> None:
    """p/a writes the directory data/p/a holding out.txt, checked out of the cache by ``mode``
    alone, and p/b reads it; both ran."""
    root, _ = helpers.git_project(directory)
    agreement._configure(root, {"cache.checkout_mode": [mode]})
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "seed.txt").write_text("seed\n")
    (root / "pipeline.py").write_text(_EDITED_DIRECTORY)
    agreement._seed(root)


@pytest.mark.parametrize(
    ("mode", "hidden"),
    [
        pytest.param("hardlink", False, id="hard-link-edited"),
        pytest.param("hardlink", True, id="hard-link-hidden-edit"),
        pytest.param("copy", False, id="copy-control"),
    ],
)
def test_a_directory_restore_from_an_object_edited_through_its_hard_link_ends_as_foreseen(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    mode: str,
    hidden: bool,
) -> None:
    """p/a's output data/p/a holds out.txt, checked out by ``mode``; the user makes out.txt
    writable and edits it in place. As a hard link, out.txt is its cache object's inode, so the
    edit changes the object, which then counts as missing: p/a runs again and p/b skips. Where
    the edit is ``hidden``, the run's restore of p/a stages out.txt from the edited object,
    finds its staging unlike the listing and fails, and p/b is blocked. As a copy, the object
    stays intact: the run restores p/a and p/b skips. Each prediction foresees the same."""
    root, _ = projects.git_project(
        f"edited-directory-{mode}",
        functools.partial(_helper_edited_directory_seed, mode),
        tmp_path / "case",
    )
    member = root / "data" / "p" / "a" / "out.txt"
    assert member.stat().st_nlink == (2 if mode == "hardlink" else 1)
    helpers.write_in_place(member, b"EDIT\n", hidden=hidden)

    predictions = restored._helper_ordinary_predictions(root, _surfaces(request, _ORDINARY))
    ran = restored._helper_run(root, ("repro",))

    if mode == "copy":
        assert ran.returncode == 0, ran.stderr
        assert (ran["p/a"].outcome, ran["p/b"].outcome) == ("restore", "skip"), ran.events
        assert member.read_bytes() == b"SEED\n"
        restored._helper_assert_predictions(predictions, ran)
        return
    reason = str(_helper_completed(ran, "p/a")["reason"]).split("\n", 1)[0]
    if hidden:
        assert ran.returncode == 1, ran.stderr
        assert _helper_completed(ran, "p/a")["status"] == "failed", ran.events
        assert "p/b" not in ran, ran.events
        assert reason.startswith(
            f"Cannot restore {root / 'data' / 'p' / 'a'}: staged directory does not match its "
            + "recorded listing: file 'out.txt' has content hash "
        ), reason
    else:
        assert ran.returncode == 0, ran.stderr
        assert (ran["p/a"].outcome, ran["p/b"].outcome) == ("run", "skip"), ran.events
        assert member.read_bytes() == b"SEED\n"
    for surface, prediction in predictions.items():
        assert (prediction.decisions["p/a"], prediction.reasons["p/a"]) == (ran["p/a"], reason), (
            surface,
            prediction,
        )
        assert prediction.decisions["p/b"].waits_on == ["p/a"], (surface, prediction)


_CROSS_OUTPUT = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Made(TypedDict):
    a_missing: Annotated[dict[str, str], directory]
    z_evidence: Annotated[dict[str, str], directory]


@stage
def a(raw: str) -> Made:
    return {"a_missing": {"member.txt": raw.upper()}, "z_evidence": {"member.txt": raw.upper()}}


@stage
def use_missing(files: dict[str, str]) -> str:
    return files["member.txt"] + "missing"


@stage
def use_evidence(files: dict[str, str]) -> str:
    return files["member.txt"] + "evidence"


with Pipeline("p") as pipeline:
    made = a(pipeline.input("seed.txt"))
    use_missing(made.a_missing)
    use_evidence(made.z_evidence)
"""


def _helper_cross_output_seed(directory: pathlib.Path) -> None:
    """p/a writes the directories data/p/a/a_missing and data/p/a/z_evidence, each holding
    member.txt with the same bytes, hard links of one cache object; both consumers ran."""
    root, _ = helpers.git_project(directory)
    agreement._configure(root, {"cache.checkout_mode": ["hardlink"]})
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "seed.txt").write_text("seed\n")
    (root / "pipeline.py").write_text(_CROSS_OUTPUT)
    agreement._seed(root)


@pytest.mark.parametrize(
    ("private", "hidden"),
    [
        pytest.param(False, False, id="shared-object"),
        pytest.param(False, True, id="shared-object-hidden-edit"),
        pytest.param(True, False, id="private-copy-control"),
    ],
)
def test_a_restore_meets_the_edit_another_outputs_check_read_in_their_object(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    private: bool,
    hidden: bool,
) -> None:
    """p/a's directory outputs a_missing and z_evidence hold member.txt, both hard links of one
    cache object. a_missing is deleted and z_evidence/member.txt edited in place. p/a's check of
    its outputs reads the edit in z_evidence before its restore of a_missing, the first output,
    looks for member.txt's object: the edit changed the object, which counts as missing, so p/a
    runs again and both consumers skip. Where the edit is ``hidden``, that restore stages
    member.txt from the object and fails, and both consumers are blocked. Where member.txt was
    first made a private copy, the object stays intact: the run restores both outputs and the
    consumers skip. Each prediction foresees the same."""
    root, _ = projects.git_project("cross-output", _helper_cross_output_seed, tmp_path / "case")
    missing = root / "data" / "p" / "a" / "a_missing"
    evidence = root / "data" / "p" / "a" / "z_evidence" / "member.txt"
    assert evidence.samefile(missing / "member.txt")
    removal.clear_path(missing)
    if private:
        evidence.unlink()
        evidence.write_bytes(b"SEED\n")
    helpers.write_in_place(evidence, b"EDIT\n", hidden=hidden)

    predictions = restored._helper_ordinary_predictions(root, _surfaces(request, _ORDINARY))
    assert not missing.exists()
    ran = restored._helper_run(root, ("repro",))

    if private:
        assert ran.returncode == 0, ran.stderr
        assert (ran["p/a"].outcome, ran["p/use_missing"].outcome) == ("restore", "skip"), ran.events
        assert (missing / "member.txt").read_bytes() == b"SEED\n"
        restored._helper_assert_predictions(predictions, ran)
        return
    reason = str(_helper_completed(ran, "p/a")["reason"]).split("\n", 1)[0]
    if hidden:
        assert ran.returncode == 1, ran.stderr
        assert _helper_completed(ran, "p/a")["status"] == "failed", ran.events
        assert str(missing) in reason and "member.txt" in reason, reason
        assert "p/use_missing" not in ran and "p/use_evidence" not in ran, ran.events
    else:
        assert ran.returncode == 0, ran.stderr
        assert [ran[f"p/{name}"].outcome for name in ("a", "use_missing", "use_evidence")] == [
            "run",
            "skip",
            "skip",
        ], ran.events
        assert (missing / "member.txt").read_bytes() == evidence.read_bytes() == b"SEED\n"
    for surface, prediction in predictions.items():
        assert (prediction.decisions["p/a"], prediction.reasons["p/a"]) == (ran["p/a"], reason), (
            surface,
            prediction,
        )
        for consumer in ("p/use_missing", "p/use_evidence"):
            assert prediction.decisions[consumer].waits_on == ["p/a"], (surface, prediction)


def test_restored_entry_parts_cover_every_prediction() -> None:
    """Each part (``_PARTS``) names a test of this module and is a part of the predictions that
    test makes; between them the parts hold every prediction; the regression rows of each test of
    ``_REGRESSION_GROUPS`` hold every prediction of that test between them, and each lone row of
    ``_FIRST_SEEN`` the prediction its defect was first seen on. A set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)

    for case, part in _PARTS.items():
        test = case.partition("[")[0]
        assert test in globals(), case
        assert part and set(part) <= set(_ORDINARY if test in _ORDINARY_TESTS else _COMMAND), case
    assert {surface for part in _PARTS.values() for surface in part} == set(_ORDINARY)
    for test, rows in _REGRESSION_GROUPS.items():
        every = _ORDINARY if test in _ORDINARY_TESTS else _COMMAND
        assert {surface for row in rows for surface in _PARTS[row]} == set(every), test
    for case, surface in _FIRST_SEEN.items():
        assert surface in _PARTS[case], case
    assert outside is None, outside
