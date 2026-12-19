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

    predictions = restored._helper_ordinary_predictions(root)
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
    projects: helpers.SharedProjects,
    remove: Callable[[pathlib.Path], None],
) -> None:
    """u's restore makes data/p again to write data/p/u.txt in it, so n's code dependency on
    data/p is a directory, whether the directory was gone or stayed empty."""
    root = _helper_seeded(projects, tmp_path, "u")
    _helper_consumer(root, "u", "data/p")
    remove(root)

    predictions = restored._helper_ordinary_predictions(root)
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
    projects: helpers.SharedProjects,
    parent: Callable[[pathlib.Path], None],
) -> None:
    """With --checkout-missing the run's start restores data/q/f.txt, making data/q where it was
    absent, so p/r's input data/q holds that file, as it does where data/q stayed empty."""
    root, _ = projects.git_project("sidecar", _helper_sidecar_seed, tmp_path / "case")
    parent(root)
    command = ("repro", "--checkout-missing")

    predictions = restored._helper_command_predictions(root, command)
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
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, missing: bool
) -> None:
    """With --checkout-missing the run's start restores data/inc.csv from its .pvt, so h/inc's
    output matches its lock and h/inc skips, keeping the output."""
    root, _ = projects.git_project("csv", _helper_csv_seed, tmp_path / "case")
    before = shared._lock_data(root, "h/inc")
    output = root / "data" / "inc.csv"
    if missing:
        output.unlink()
    command = ("repro", "--checkout-missing")

    predictions = restored._helper_command_predictions(root, command)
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
    assert {surface: found.reasons["h/inc"] for surface, found in predictions.items()} == {
        "dry_run": "unchanged",
        "explain": "unchanged",
    }
