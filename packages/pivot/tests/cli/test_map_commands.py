"""The commands on a pipeline mapped over a directory output (``Pipeline.map``), end to end.

Each test drives the installed ``pivot`` binary in a real git project, as a user does. The
producer ``p/plan`` writes one file per key of ``data/raw/plan.yaml``; ``p/cut`` is mapped over
those files and ``p/build`` over ``p/cut``'s instances. A command expands each mapped stage as a
run would: from the listing the producer's lock records, when the producer is current; until then
it shows the mapped stage as not yet expanded.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import uuid
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast

import boto3
import pytest
import xxhash
import yaml

from pivot.storage import cache
from pivot.storage import listing as listing_mod
from tests import helpers
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Callable, Mapping

_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


@stage
def build(cut: dict[str, int]) -> dict[str, int]:
    return {"built": cut["cut"] + 1000}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    build(cut(pipeline.map(planned)))
"""

# The mapped pipeline with an independent stage, p/plain, beside it
_PIPELINE_WITH_PLAIN = (
    _PIPELINE.split('with Pipeline("p")')[0]
    + """@stage
def plain(value: str) -> str:
    return value


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    build(cut(pipeline.map(planned)))
    plain(pipeline.input("plain.txt", t=str))
"""
)

# The mapped pipeline with a second mapped stage over p/plan's files, p/pair (declared after
# p/cut, two outputs), and p/explode mapped over p/pair's instances (a directory output)
_PIPELINE_WITH_PAIR = (
    _PIPELINE.split('with Pipeline("p")')[0].replace(
        "from typing import Annotated", "from typing import Annotated, TypedDict"
    )
    + """class Pair(TypedDict):
    left: dict[str, int]
    right: dict[str, int]


@stage
def pair(entry: dict[str, int]) -> Pair:
    return {"left": {"left": entry["value"]}, "right": {"right": entry["value"] + 1}}


@stage
def explode(
    left: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in left.items()}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    build(cut(pipeline.map(planned)))
    explode(pair(pipeline.map(planned))["left"])
"""
)

# The mapped pipeline with p/own mapped over p/plan's files: each instance writes a directory
# holding `value.txt` and its own `fake.pvt`, a sidecar-shaped file whose `path:` is NAMED and
# whose hash is HASH
_PIPELINE_WITH_OWN_MEMBER = (
    _PIPELINE.split('with Pipeline("p")')[0]
    + """@stage
def own(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {
        "value.txt": str(entry["value"]),
        "fake.pvt": "path: NAMED\\nhash: HASH\\nsize: 1\\n",
    }


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    own(pipeline.map(planned))
"""
)

_INSTANCES = ["p/cut@a", "p/cut@b", "p/cut@c"]
_CHAINS = sorted([*_INSTANCES, "p/build@a", "p/build@b", "p/build@c"])


def _ok(proc: subprocess.CompletedProcess[str]) -> str:
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    return out


def _stdout(proc: subprocess.CompletedProcess[str]) -> str:
    """A command's stdout, once it succeeded: a ``--json`` document; notes go to stderr."""
    _ok(proc)
    return proc.stdout


def _new_project(
    directory: pathlib.Path, plan: Mapping[str, int]
) -> tuple[pathlib.Path, pathlib.Path]:
    """A git project in ``directory`` holding the mapped pipeline, and the HOME its commands run
    with."""
    home = directory / "home"
    home.mkdir()
    root = directory / "project"
    root.mkdir()
    for args in (
        ("git", "init", "-q"),
        ("git", "config", "user.email", "t@example.com"),
        ("git", "config", "user.name", "t"),
    ):
        _ok(helpers.run_cli(root, home, *args))
    _ok(helpers.run_pivot(root, home, "init"))
    (root / "pipeline.py").write_text(_PIPELINE)
    _write_plan(root, plan)
    return root, home


class _Write(NamedTuple):
    """A step of a shared project's build (``_project``): the file at ``path`` from the project
    root written with ``text``."""

    path: str
    text: str


_SHARED_REMOTE = "s3://map-shared/cache"
"""The default remote of a shared project's build (``_REMOTE``), whose bucket no test makes:
each test points it at a bucket of its own (``_bucket``)."""

_REMOTE = (
    ("config", "set", "remotes.origin", _SHARED_REMOTE),
    ("config", "set", "default_remote", "origin"),
)
"""The `pivot` commands that make ``_SHARED_REMOTE`` the project's default remote."""

_RAN_WITH_REMOTE = (*_REMOTE, ("repro",))
"""The steps of a build that makes ``_SHARED_REMOTE`` the default remote, then runs every
stage."""


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "map-commands-projects")


def _built(
    plan: Mapping[str, int],
    code: str,
    steps: tuple[tuple[str, ...] | _Write, ...],
    directory: pathlib.Path,
) -> None:
    root, home = _new_project(directory, plan)
    (root / "pipeline.py").write_text(code)
    for step in steps:
        if isinstance(step, _Write):
            (root / step.path).write_text(step.text)
        else:
            _ok(helpers.run_pivot(root, home, *step))


def _project(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    plan: Mapping[str, int],
    *steps: tuple[str, ...] | _Write,
    code: str = _PIPELINE,
) -> tuple[pathlib.Path, pathlib.Path]:
    """A copy in ``tmp_path`` of the git project holding ``code`` over ``plan``
    (``_new_project``) after each of ``steps`` in order, a `pivot` command or a file it writes,
    built once a session (``helpers.SharedProjects``); and the HOME its commands run with."""
    key = hashlib.sha256(repr((sorted(plan.items()), code, steps)).encode()).hexdigest()[:16]
    build = functools.partial(_built, dict(plan), code, steps)
    return projects.git_project(f"mapped-{key}", build, tmp_path)


def _project_with_plain(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    plan: Mapping[str, int],
    *steps: tuple[str, ...] | _Write,
) -> tuple[pathlib.Path, pathlib.Path]:
    """A mapped project with an independent plain stage (``_project``)."""
    return _project(
        projects,
        tmp_path,
        plan,
        _Write("data/raw/plain.txt", "plain\n"),
        *steps,
        code=_PIPELINE_WITH_PLAIN,
    )


def _write_plan(root: pathlib.Path, plan: Mapping[str, int]) -> None:
    (root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (root / "data" / "raw" / "plan.yaml").write_text(yaml.safe_dump(dict(plan)))


def _status_rows(root: pathlib.Path, home: pathlib.Path, *targets: str) -> dict[str, str]:
    """Each row of ``pivot status --json``: name -> status."""
    ran = helpers.run_pivot(root, home, "status", "--stages-only", "--json", *targets)
    rows = json.loads(_stdout(ran))["stages"]
    return {row["name"]: row["status"] for row in rows}


def _read(root: pathlib.Path, stage: str) -> object:
    return yaml.safe_load((root / "data" / "p" / f"{stage}.yaml").read_text())


# =============================================================================
# Before the producer has run
# =============================================================================


def test_commands_show_mapped_stages_not_yet_expanded_before_the_producer_ran(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2})

    status = _ok(helpers.run_pivot(root, home, "status", "--stages-only"))
    rows = _status_rows(root, home)
    listed = json.loads(_stdout(helpers.run_pivot(root, home, "list", "--json")))
    listed_text = _ok(helpers.run_pivot(root, home, "list"))
    dag = _ok(helpers.run_pivot(root, home, "dag", "--stages"))
    explain = _ok(helpers.run_pivot(root, home, "status", "--explain", "--stages-only"))
    dry_run = _ok(helpers.run_pivot(root, home, "repro", "--dry-run"))

    assert rows == {"p/plan": "stale", "p/cut": "not_expanded", "p/build": "not_expanded"}, rows
    assert "2 mapped stages not yet expanded" in status, status
    assert "Not yet expanded: waits for 'p/plan': No previous run" in status, status
    assert [stage["name"] for stage in listed["stages"]] == ["p/plan"], listed
    assert [(t["name"], t["expanded"], t["instances"]) for t in listed["templates"]] == [
        ("p/cut", False, []),
        ("p/build", False, []),
    ], listed
    assert listed["templates"][0]["source"] == "p/plan", listed
    assert "Mapped stages, not yet expanded (2):" in listed_text, listed_text
    assert "p/cut (not yet expanded)" in dag, dag
    # Each mapped stage waits on its producer, so both explanations label it by that outcome
    for shown in (explain, _ok(helpers.run_pivot(root, home, "repro", "--explain"))):
        assert "Stage: p/cut\n  Status: WAITS" in shown, shown
        assert "Stage: p/build\n  Status: WAITS" in shown, shown
    assert "1 will run, 0 unchanged, 2 not yet" in explain, explain
    assert "p/cut: would expand (Not yet expanded: waits for 'p/plan'" in dry_run, dry_run


# =============================================================================
# Runs and targets
# =============================================================================


def test_after_a_run_the_commands_list_each_instance(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2, "c": 3})

    repro = _ok(helpers.run_pivot(root, home, "repro"))
    rows = _status_rows(root, home)
    listed = json.loads(_stdout(helpers.run_pivot(root, home, "list", "--json")))
    dag = _ok(helpers.run_pivot(root, home, "dag", "--stages"))
    explain = _ok(helpers.run_pivot(root, home, "status", "--explain", "--stages-only"))

    assert "p/cut: expanded into 3 stages" in repro or "expanded" in repro, repro
    assert _read(root, "build@c") == {"built": 1006}
    assert rows == dict.fromkeys(["p/plan", *_CHAINS], "cached"), rows
    assert sorted(stage["name"] for stage in listed["stages"]) == sorted(["p/plan", *_CHAINS])
    assert [(t["name"], t["expanded"], t["instances"]) for t in listed["templates"]] == [
        ("p/cut", True, _INSTANCES),
        ("p/build", True, ["p/build@a", "p/build@b", "p/build@c"]),
    ], listed
    assert "p/cut@b" in dag and "not yet expanded" not in dag, dag
    assert "Stage: p/build@a" in explain and "NOT YET EXPANDED" not in explain, explain


def test_an_edit_to_one_key_reruns_only_its_chain(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2, "c": 3})
    _ok(helpers.run_pivot(root, home, "repro"))
    _write_plan(root, {"a": 1, "b": 20, "c": 3})

    before = _status_rows(root, home)
    ran = json.loads(
        _stdout(helpers.run_pivot(root, home, "repro", "--json")).strip().splitlines()[-1]
    )

    assert before == {"p/plan": "stale", "p/cut": "not_expanded", "p/build": "not_expanded"}
    assert sorted(ran["failed_stages"]) == [], ran
    assert ran["ran"] == 3, ran  # p/plan, p/cut@b, p/build@b
    assert _read(root, "build@b") == {"built": 1040}
    assert _status_rows(root, home) == dict.fromkeys(["p/plan", *_CHAINS], "cached")


def test_repro_and_status_take_a_mapped_stage_or_an_instance_as_target(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2})

    _ok(helpers.run_pivot(root, home, "repro", "p/cut"))

    assert (root / "data" / "p" / "cut@a.yaml").is_file()
    assert not (root / "data" / "p" / "build@a.yaml").exists(), "p/build is not upstream of p/cut"
    assert _status_rows(root, home, "p/cut@b") == {"p/plan": "cached", "p/cut@b": "cached"}
    assert _status_rows(root, home, "cut") == {
        "p/plan": "cached",
        "p/cut@a": "cached",
        "p/cut@b": "cached",
    }
    bare_instance = _ok(helpers.run_pivot(root, home, "repro", "build@a"))
    assert (root / "data" / "p" / "build@a.yaml").is_file(), bare_instance
    assert not (root / "data" / "p" / "build@b.yaml").exists(), "an instance runs its chain only"
    unknown = helpers.run_pivot(root, home, "status", "p/cut@zzz")
    assert unknown.returncode != 0 and "p/cut@zzz" in unknown.stderr, unknown.stderr


def test_repro_takes_an_instance_output_path_as_pivot_dag_does(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """A path target resolves through the expansion: the instance writing it runs with its chain
    alone. Before the producer is current no instance writes it, and the refusal names the
    mapped stages not yet expanded."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2})

    waiting = helpers.run_pivot(root, home, "repro", "--dry-run", "data/p/cut@a.yaml")
    _ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    dag = _ok(helpers.run_pivot(root, home, "dag", "--stages", "data/p/cut@a.yaml"))
    dry_run = _ok(helpers.run_pivot(root, home, "repro", "--dry-run", "data/p/cut@a.yaml"))
    _ok(helpers.run_pivot(root, home, "repro", "data/p/build@b.yaml"))

    assert waiting.returncode != 0, waiting.stdout
    assert "Unknown target(s): 'data/p/cut@a.yaml'" in waiting.stderr, waiting.stderr
    assert "not yet expanded: p/cut, p/build" in waiting.stderr, waiting.stderr
    assert "p/cut@a" in dag, dag
    assert "p/cut@a" in dry_run and "p/cut@b" not in dry_run, dry_run
    assert (root / "data" / "p" / "build@b.yaml").is_file()
    assert not (root / "data" / "p" / "cut@a.yaml").exists(), "the path's chain runs alone"


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(("repro", "--dry-run"), id="repro"),
        pytest.param(("dag", "--stages"), id="dag"),
    ],
)
def test_the_output_path_a_mapped_stage_declares_is_refused(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, command: tuple[str, ...]
) -> None:
    """No stage writes `data/p/cut.yaml`: each instance of `p/cut` writes its own. Before the
    producer runs and after, `repro` and `dag` refuse the target alike, naming the mapped stage
    and its instances' path."""
    root, home = _project(projects, tmp_path, {"a": 1})

    before = helpers.run_pivot(root, home, *command, "data/p/cut.yaml")
    _ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    after = helpers.run_pivot(root, home, *command, "data/p/cut.yaml")

    for refused in (before, after):
        assert refused.returncode != 0, refused.stdout
        message = " ".join(refused.stderr.split())
        assert (
            "'data/p/cut.yaml' is the output path of mapped stage 'p/cut', which no stage "
            + "writes: each instance writes its own (data/p/cut@<key>.yaml)"
        ) in message, refused.stderr


def test_a_run_targeted_at_the_producer_expands_nothing(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2})

    _ok(helpers.run_pivot(root, home, "repro", "p/plan"))

    assert (root / "data" / "p" / "plan" / "a.yaml").is_file()
    assert not (root / "data" / "p" / "cut@a.yaml").exists()
    # The producer is current now, so the commands expand the mapped stages from its listing
    assert _status_rows(root, home)["p/cut@a"] == "stale"


def test_commit_reports_what_it_committed_before_a_refused_instance(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """`pivot commit` commits the producer before it can know the keys, so an instance whose
    key the producer has no file for is refused after it: the output names both."""
    root, home = _project(projects, tmp_path, {"a": 1})
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit"))

    refused = helpers.run_pivot(root, home, "commit", "p/plan", "p/cut@zzz")

    out = refused.stdout + refused.stderr
    assert refused.returncode != 0, out
    assert "Committed 1 stage(s):\n  p/plan" in out
    assert "Unknown stage(s): p/cut@zzz" in out
    assert _status_rows(root, home)["p/plan"] == "cached"


def test_commit_of_a_mapped_stage_commits_its_instances(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, ("repro", "--no-commit"))

    committed = _ok(helpers.run_pivot(root, home, "commit", "plan", "cut"))

    assert "Committed 3 stage(s)" in committed, committed
    rows = _status_rows(root, home)
    assert rows["p/cut@a"] == rows["p/cut@b"] == "cached", rows
    assert rows["p/build@a"] == "stale", rows


def test_commit_refuses_an_instance_whose_file_changed_since_its_no_commit_run(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """A mapped instance reads one file of its producer's directory. After `repro --no-commit`,
    the plan changes and the producer is run and committed again: `pivot commit p/cut@a` refuses
    the instance, naming the file it read, since its output came from the old file."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, ("repro", "--no-commit"))
    _write_plan(root, {"a": 5, "b": 2})
    _ok(helpers.run_pivot(root, home, "repro", "p/plan"))

    refused = helpers.run_pivot(root, home, "commit", "p/cut@a")

    out = " ".join((refused.stdout + refused.stderr).split())
    assert refused.returncode == 1, out
    assert (
        "Stage 'p/cut@a': inputs changed since the --no-commit run that wrote its outputs: "
        + "p/plan:a.yaml; run it again — skipping"
    ) in out
    assert _status_rows(root, home)["p/cut@a"] != "cached"


def _corrupt_listing(root: pathlib.Path) -> pathlib.Path:
    """Make `p/plan`'s listing unusable: the cache loses its copy, and the committed file beside
    the lock holds bytes that are no listing. Returns that file, which a refusal names."""
    map_removal_project.drop_cached_listing(root)
    committed = root / ".pivot" / "stages" / "p" / "plan=.listing"
    committed.write_bytes(b"not a listing\n")
    return committed


def _unsearchable_listing(root: pathlib.Path) -> pathlib.Path:
    """Make the cache directory that holds `p/plan`'s listing object unsearchable (mode 0o000),
    so a lookup of that object raises ``OSError``. Returns that directory, inside which the
    error's path lies."""
    listing_hash = map_removal_project.recorded_listing(root / ".pivot" / "stages" / "p/plan.lock")
    held = cache.get_cache_path(root / ".pivot" / "cache" / "files", listing_hash)
    objects = [entry.name for entry in held.parent.iterdir() if not entry.name.startswith(".")]
    assert objects == [held.name], "no other object shares the directory of p/plan's listing"
    held.parent.chmod(0)
    return held.parent


_LISTING_DAMAGE = [
    pytest.param(_corrupt_listing, id="corrupt"),
    pytest.param(
        _unsearchable_listing,
        id="lookup-raises",
        marks=pytest.mark.skipif(os.geteuid() == 0, reason="root searches a mode-0 directory"),
    ),
]
"""What leaves `p/cut` refused while `p/plan` is current: a listing that cannot be used, or one
whose lookup raises ``OSError``. Each returns the path the refusal names."""


def _naming_lines(out: str, *words: str) -> list[str]:
    """Each line of ``out`` that holds every one of ``words``."""
    return [line for line in out.splitlines() if all(word in line for word in words)]


@pytest.mark.parametrize("damage", _LISTING_DAMAGE)
def test_commit_fails_a_mapped_stage_whose_listing_cannot_be_read(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    damage: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    """`p/plan` is current and nothing is stale, but `p/cut` cannot expand: `pivot commit` lists
    it among the stages it failed, with the reason, which names the listing, and exits 1."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, ("repro",))
    named = str(damage(root))

    refused = helpers.run_pivot(root, home, "commit")

    out = refused.stdout + refused.stderr
    assert refused.returncode == 1, out
    assert "Failed 1 stage(s):\n  p/cut\n" in refused.stdout, out
    assert len(_naming_lines(out, "Stage 'p/cut': ", named, " — skipping")) == 1, out


def test_params_show_takes_a_mapped_stage_once_it_expands(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2})

    waiting = helpers.run_pivot(root, home, "params", "show", "p/cut")
    _ok(helpers.run_pivot(root, home, "repro"))
    shown = helpers.run_pivot(root, home, "params", "show", "--json", "cut")

    assert waiting.returncode != 0
    assert "'p/cut' is not yet expanded: waits for 'p/plan'" in waiting.stderr, waiting.stderr
    assert json.loads(_stdout(shown)) == {}, "p/cut declares no params"


_PARAMS_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, StageParams, directory, loaders, stage


class CutParams(StageParams):
    factor: int = 2


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int], params: CutParams) -> dict[str, int]:
    return {"cut": entry["value"] * params.factor}


@stage
def build(cut: dict[str, int]) -> dict[str, int]:
    return {"built": cut["cut"] + 1000}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    build(cut(pipeline.map(planned), params=CutParams()))
"""


def test_params_without_targets_name_the_mapped_stages_not_yet_expanded(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """Before the producer has run, the parameters of `p/cut`'s instances cannot be read: `params
    show` and `params diff` say so in place of finding no parameters, beside `--json` on stderr,
    where `params diff --json` writes the empty list of changes. `p/build` takes no parameters,
    so it hides none."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2})
    (root / "pipeline.py").write_text(_PARAMS_PIPELINE)
    note = "Mapped stages, not yet expanded (1):\n  p/cut\n    waits for 'p/plan'"

    shown = _ok(helpers.run_pivot(root, home, "params", "show"))
    as_json = helpers.run_pivot(root, home, "params", "show", "--json")
    diffed = _ok(helpers.run_pivot(root, home, "params", "diff"))
    diffed_json = helpers.run_pivot(root, home, "params", "diff", "--json")
    _ok(helpers.run_pivot(root, home, "repro"))
    expanded = _ok(helpers.run_pivot(root, home, "params", "show"))

    for output in (shown, diffed):
        assert note in output, output
        assert "No parameter" not in output, output
        assert "p/build" not in output, output
    assert json.loads(_stdout(as_json)) == {}, as_json.stdout
    assert note in as_json.stderr, as_json.stderr
    assert json.loads(_stdout(diffed_json)) == [], diffed_json.stdout
    assert note in diffed_json.stderr, diffed_json.stderr
    assert "p/cut@a" in expanded and "p/cut@b" in expanded, expanded
    assert "not yet expanded" not in expanded, expanded


def test_a_key_found_missing_after_the_producer_ran_prints_after_the_producer(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """The run fails `p/cut` only once `p/plan` has run and written no file for the key, so the
    report prints `p/plan`'s line first."""
    root, home = _project(projects, tmp_path, {"a": 1})

    failed = helpers.run_pivot(root, home, "repro", "p/cut@zzz")

    assert failed.returncode == 1, failed.stdout + failed.stderr
    lines = failed.stdout.splitlines()
    plan = [number for number, line in enumerate(lines) if "p/plan" in line and "done" in line]
    cut = [number for number, line in enumerate(lines) if "p/cut" in line and "FAILED" in line]
    assert len(plan) == 1 and len(cut) == 1, failed.stdout
    assert plan[0] < cut[0], failed.stdout


# =============================================================================
# Outputs: checkout, verify, push and pull
# =============================================================================


def test_checkout_restores_the_instances_and_refuses_a_mapped_stage_not_expanded(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, ("repro",))
    (root / "data" / "p" / "cut@a.yaml").unlink()
    (root / "data" / "p" / "build@b.yaml").unlink()

    _ok(helpers.run_pivot(root, home, "checkout", "p/cut"))
    assert _read(root, "cut@a") == {"cut": 2}
    assert not (root / "data" / "p" / "build@b.yaml").exists(), "only p/cut's instances"
    _ok(helpers.run_pivot(root, home, "checkout"))
    assert _read(root, "build@b") == {"built": 1004}

    _write_plan(root, {"a": 1, "b": 3})
    refused = helpers.run_pivot(root, home, "checkout", "p/build")
    assert refused.returncode != 0, refused.stdout + refused.stderr
    assert (
        "'p/build' is not yet expanded: mapped over the instances of 'p/cut', which is not "
        + "expanded"
    ) in refused.stderr, refused.stderr
    refused_cut = helpers.run_pivot(root, home, "checkout", "p/cut")
    assert "'p/cut' is not yet expanded: waits for 'p/plan'" in refused_cut.stderr


def test_verify_fails_a_mapped_stage_not_expanded(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1}, ("repro",))
    passed = _ok(helpers.run_pivot(root, home, "verify"))
    assert "p/build@a: passed" in passed, passed

    _write_plan(root, {"a": 5})
    failed = helpers.run_pivot(root, home, "verify")

    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert "p/cut: failed" in failed.stdout, failed.stdout
    assert "Not yet expanded: waits for 'p/plan'" in failed.stdout, failed.stdout


@pytest.mark.parametrize("damage", _LISTING_DAMAGE)
def test_verify_fails_a_mapped_stage_whose_listing_cannot_be_read(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    damage: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1}, ("repro",))
    named = str(damage(root))

    failed = helpers.run_pivot(root, home, "verify")

    out = failed.stdout + failed.stderr
    assert failed.returncode == 1, out
    assert named in out, out


def _bucket(root: pathlib.Path, endpoint: str) -> dict[str, str]:
    """Point the default remote of the project at ``root``, ``_SHARED_REMOTE`` (``_REMOTE``), at
    a new moto bucket, and return the env that reaches it."""
    env = {
        "AWS_ENDPOINT_URL": endpoint,
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }
    bucket = f"map-{uuid.uuid4().hex[:8]}"
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name="us-east-1",
        aws_access_key_id="x",
        aws_secret_access_key="x",
    )
    s3.create_bucket(Bucket=bucket)  # pyright: ignore[reportAttributeAccessIssue] - boto3 ships no stubs
    config = root / ".pivot" / "config.yaml"
    text = config.read_text()
    assert text.count(_SHARED_REMOTE) == 1, text
    config.write_text(text.replace(_SHARED_REMOTE, f"s3://{bucket}/cache"))
    return env


@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize("damage", _LISTING_DAMAGE)
def test_a_row_push_warns_of_a_mapped_stage_whose_listing_cannot_be_read(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    damage: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    """`pivot push --remote-run-cache` pushes the row of each stage, an instance's too, once the
    mapped stages expand. `p/cut` cannot, so the push leaves its instances' rows out, and says so
    once, naming `p/cut` and the reason, which names the listing."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, ("repro",), *_REMOTE)
    env = _bucket(root, moto_services["s3"])
    named = str(damage(root))

    pushed = helpers.run_pivot(root, home, "push", "--remote-run-cache", extra_env=env)

    out = pushed.stdout + pushed.stderr
    assert len(_naming_lines(out, "'p/cut'", "run-cache rows", named)) == 1, out


def _clone(root: pathlib.Path, home: pathlib.Path, dest: pathlib.Path) -> pathlib.Path:
    """Commit the project as a user does (locks and listings, not outputs) and clone it."""
    (root / ".gitignore").write_text("/data/p/\n")
    _ok(helpers.run_cli(root, home, "git", "add", "-A"))
    _ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    _ok(helpers.run_cli(root.parent, home, "git", "clone", "-q", str(root), str(dest)))
    return dest


@pytest.mark.usefixtures("moto_services")
def test_a_clone_expands_from_the_committed_listing_and_pull_restores_the_instances(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """The clone holds no output and no cache, so the skip decision runs p/plan, though a pull
    would restore it: `pivot status` names no instance, each mapped stage waiting for p/plan.
    `pivot list`, `pivot verify --allow-missing` and `pivot pull` count p/plan current, since a
    pull brings it up to date, and expand from the committed listing: list names each instance,
    verify passes each one, as the remote holds its outputs, and a pull restores both its
    outputs and p/plan's."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")

    rows = {
        row["name"]: row
        for row in json.loads(
            _stdout(
                helpers.run_pivot(clone, home, "status", "--stages-only", "--json", extra_env=env)
            )
        )["stages"]
    }
    listed = json.loads(_stdout(helpers.run_pivot(clone, home, "list", "--json", extra_env=env)))
    allowed = helpers.run_pivot(clone, home, "verify", "--allow-missing", "--json", extra_env=env)
    verified = json.loads(_stdout(allowed))
    pulled_target = _ok(helpers.run_pivot(clone, home, "pull", "p/build", extra_env=env))

    assert rows["p/plan"]["reason"] == "Outputs missing from cache", rows
    assert rows["p/plan"]["recovery"] == "pull_outputs", rows
    assert sorted(rows) == ["p/build", "p/cut", "p/plan"], rows
    assert rows["p/cut"]["status"] == "not_expanded", rows["p/cut"]
    assert rows["p/cut"]["reason"].startswith("Not yet expanded: waits for 'p/plan'"), rows
    instances = {"p/cut@a", "p/cut@b", "p/build@a", "p/build@b"}
    assert instances <= {stage["name"] for stage in listed["stages"]}, listed
    assert verified["passed"] is True, verified
    assert instances <= {
        stage["name"] for stage in verified["stages"] if stage["status"] == "passed"
    }, verified
    assert _read(clone, "build@a") == {"built": 1002}, pulled_target
    assert _read(clone, "build@b") == {"built": 1004}, pulled_target
    _ok(helpers.run_pivot(clone, home, "pull", extra_env=env))
    assert _read(clone, "cut@b") == {"cut": 4}
    assert "Verification passed" in _ok(helpers.run_pivot(clone, home, "verify", extra_env=env))


@pytest.mark.usefixtures("moto_services")
def test_pull_fetches_a_listing_the_clone_lacks_before_it_expands(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """`pivot status` shows p/cut waiting for p/plan, which the skip decision runs. `pivot
    list`, which counts p/plan current since a pull brings it up to date, names the listing the
    clone lacks, and `pivot pull p/cut` fetches it before it expands."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", "p/plan", "p/cut", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    stages_dir = clone / ".pivot" / "stages" / "p"
    for listing in stages_dir.glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed

    status = _ok(helpers.run_pivot(clone, home, "status", "--stages-only", extra_env=env))
    listed = _ok(helpers.run_pivot(clone, home, "list", extra_env=env))
    pulled = _ok(helpers.run_pivot(clone, home, "pull", "p/cut", extra_env=env))

    assert "waits for 'p/plan'" in status, status
    assert "the listing of 'p/plan' is missing" in listed, listed
    assert _read(clone, "cut@a") == {"cut": 2}, pulled
    assert _read(clone, "cut@b") == {"cut": 4}, pulled


@pytest.mark.usefixtures("moto_services")
def test_untargeted_pull_fetches_a_producer_listing_the_clone_lacks_then_its_files(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """`pivot pull` with no targets reads the committed locks, the instances' included, and
    expands nothing: in a clone without the producer's committed listing it names that listing
    and the instances' outputs in its first round, then p/plan's files once the listing is in
    the cache. Its dry run counts the same files: the listing, p/plan's two files, and the
    outputs of p/cut's and p/build's two instances."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    for listing in (clone / ".pivot" / "stages" / "p").glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed

    dry_run = _ok(helpers.run_pivot(clone, home, "pull", "--dry-run", extra_env=env))
    pulled = _ok(helpers.run_pivot(clone, home, "pull", extra_env=env))

    assert "Would pull 7 file(s)" in dry_run, dry_run
    assert "7 transferred, 0 skipped, 0 failed" in pulled, pulled
    assert _read(clone, "cut@a") == {"cut": 2}, pulled
    assert _read(clone, "build@b") == {"built": 1004}, pulled


_TRACKED_INPUT_RAN = (
    _Write(".gitignore", "/data/p/\n/data/raw/plan.yaml\n"),
    ("track", "data/raw/plan.yaml"),
    ("repro",),
)
"""A build's steps that make git ignore the outputs and p/plan's input, track that input with
`pivot track`, then run every stage."""


@pytest.mark.usefixtures("moto_services")
def test_untargeted_pull_restores_the_instances_when_the_producer_reads_a_tracked_input(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """p/plan's input, data/raw/plan.yaml, is tracked with `pivot track` and git ignores it, so a
    fresh clone lacks it until the pull restores it. One `pivot pull` with no targets still
    downloads everything a `pivot checkout` with no targets then restores, the instances'
    outputs included, and its dry run counts them: after it, checkout finds nothing missing,
    `pivot status --remote` has nothing left to pull, and a run reruns no instance. The objects
    are the tracked input, p/plan's two files, and p/cut's and p/build's two outputs each; the
    listing is stored from the committed file."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_REMOTE, *_TRACKED_INPUT_RAN)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    _ok(helpers.run_cli(root, home, "git", "add", "-A"))
    _ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    clone = tmp_path / "clone"
    _ok(helpers.run_cli(root.parent, home, "git", "clone", "-q", str(root), str(clone)))
    assert not (clone / "data" / "raw" / "plan.yaml").exists(), "git should not hold the input"

    dry_run = _ok(helpers.run_pivot(clone, home, "pull", "--dry-run", extra_env=env))
    pulled = _ok(helpers.run_pivot(clone, home, "pull", extra_env=env))
    checkout = helpers.run_pivot(clone, home, "checkout", extra_env=env)
    status = json.loads(
        _stdout(helpers.run_pivot(clone, home, "status", "--remote-only", "--json", extra_env=env))
    )
    rerun = _ok(helpers.run_pivot(clone, home, "repro", "--dry-run", extra_env=env))

    assert "Would pull 7 file(s)" in dry_run, dry_run
    assert "7 transferred," in pulled and " 0 failed" in pulled, pulled
    assert _read(clone, "cut@a") == {"cut": 2}, pulled
    assert _read(clone, "build@b") == {"built": 1004}, pulled
    assert checkout.returncode == 0, checkout.stdout + checkout.stderr
    assert status["remote"]["pull_count"] == 0, status
    assert "would run" not in rerun, rerun


@pytest.mark.usefixtures("moto_services")
def test_untargeted_pull_alone_restores_the_instances_when_the_producer_reads_a_tracked_input(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """`pivot pull` is a fetch and then a checkout. p/plan's input, data/raw/plan.yaml, is
    tracked with `pivot track` and git ignores it, so a fresh clone lacks it until the pull
    restores it. One `pivot pull` with no targets restores the instances' outputs itself,
    as it restores every other output: no later `pivot checkout` has anything to restore."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_REMOTE, *_TRACKED_INPUT_RAN)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    _ok(helpers.run_cli(root, home, "git", "add", "-A"))
    _ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    clone = tmp_path / "clone"
    _ok(helpers.run_cli(root.parent, home, "git", "clone", "-q", str(root), str(clone)))

    pulled = _ok(helpers.run_pivot(clone, home, "pull", extra_env=env))
    outputs = ("cut@a", "cut@b", "build@a", "build@b")
    restored = {stage: (clone / "data" / "p" / f"{stage}.yaml").is_file() for stage in outputs}
    checkout = _ok(helpers.run_pivot(clone, home, "checkout", extra_env=env))

    assert restored == dict.fromkeys(outputs, True), pulled
    assert "Restored" not in checkout, checkout


@pytest.mark.usefixtures("moto_services")
def test_push_of_a_mapped_stage_sends_the_listing_a_clone_needs_to_expand_it(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """`pivot pull p/cut` in a clone without the producer's committed listing fetches that
    listing to expand p/cut, so `pivot push p/cut` sends it beside the instances' outputs."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", "p/cut", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    for listing in (clone / ".pivot" / "stages" / "p").glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed

    pulled = _ok(helpers.run_pivot(clone, home, "pull", "p/cut", extra_env=env))

    assert _read(clone, "cut@a") == {"cut": 2}, pulled
    assert _read(clone, "cut@b") == {"cut": 4}, pulled


def _cache_objects(root: pathlib.Path) -> list[pathlib.Path]:
    """Every content object in the project's cache, not its lock files."""
    files = root / ".pivot" / "cache" / "files"
    if not files.is_dir():
        return []
    return sorted(p for p in files.rglob("*") if p.is_file() and not p.name.startswith("."))


@pytest.mark.usefixtures("moto_services")
def test_pull_dry_run_of_a_mapped_stage_counts_what_the_pull_fetches(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """In a clone without the producer's committed listing, `pivot pull --dry-run p/cut` reads
    that listing from the remote into memory to expand p/cut, leaves the cache
    as it was, and counts what the pull fetches: the listing and the instances' outputs."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", "p/cut", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    for listing in (clone / ".pivot" / "stages" / "p").glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed

    dry_run = _ok(helpers.run_pivot(clone, home, "pull", "--dry-run", "p/cut", extra_env=env))
    after_dry_run = _cache_objects(clone)
    pulled = _ok(helpers.run_pivot(clone, home, "pull", "p/cut", extra_env=env))

    assert "Would pull 3 file(s)" in dry_run, dry_run
    assert after_dry_run == [], "the dry run wrote into the cache"
    assert "3 transferred" in pulled, pulled
    assert len(_cache_objects(clone)) == 3, pulled


@pytest.mark.usefixtures("moto_services")
def test_fetch_of_a_plain_stage_fetches_no_listing_of_an_unrelated_mapped_stage(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """`pivot fetch p/plain` transfers p/plain's output alone, in a clone that lacks the
    listing an unrelated mapped stage expands over, and its summary counts what it moved."""
    root, home = _project_with_plain(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    for listing in (clone / ".pivot" / "stages" / "p").glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed

    dry_run = _ok(helpers.run_pivot(clone, home, "fetch", "--dry-run", "p/plain", extra_env=env))
    fetched = _ok(helpers.run_pivot(clone, home, "fetch", "p/plain", extra_env=env))

    assert "Would fetch 1 file(s)" in dry_run, dry_run
    assert "1 transferred" in fetched, fetched
    assert len(_cache_objects(clone)) == 1, _cache_objects(clone)


@pytest.mark.usefixtures("moto_services")
def test_pull_of_a_mapped_stage_fails_naming_a_listing_the_remote_lacks(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """The listing p/cut expands over is neither committed nor on the remote: `pivot pull p/cut`
    and its dry run exit 1, naming the listing and the mapped stage, and transfer and restore
    nothing. `pivot pull` with no targets transfers what the remote holds, p/plain's output,
    leaves p/cut unexpanded as checkout does, and exits 1 through checkout, which cannot restore
    p/plan's output; its dry run and `pivot status --remote` count that one file."""
    root, home = _project_with_plain(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", "p/plain", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    for listing in (clone / ".pivot" / "stages" / "p").glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed

    for args in (("pull", "--dry-run", "p/cut"), ("pull", "p/cut")):
        proc = helpers.run_pivot(clone, home, *args, extra_env=env)
        out = proc.stdout + proc.stderr
        assert proc.returncode == 1, out
        assert "listing" in out and "p/cut" in out and "p/plan" in out, out
    assert _cache_objects(clone) == []
    status = json.loads(
        _stdout(helpers.run_pivot(clone, home, "status", "--remote-only", "--json", extra_env=env))
    )
    dry_run = _ok(helpers.run_pivot(clone, home, "pull", "--dry-run", extra_env=env))
    pulled = helpers.run_pivot(clone, home, "pull", extra_env=env)
    out = pulled.stdout + pulled.stderr

    assert status["remote"]["pull_count"] == 1, status
    assert "Would pull 1 file(s)" in dry_run, dry_run
    assert pulled.returncode == 1, out
    assert "1 transferred, 0 skipped, 0 failed" in out, out
    assert (clone / "data" / "p" / "plain.txt").is_file(), out
    assert not (clone / "data" / "p" / "cut@a.yaml").exists(), out


@pytest.mark.usefixtures("moto_services")
def test_untargeted_fetch_gets_the_instances_when_a_producer_cannot_be_fingerprinted(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """In a clone whose producer p/plan now reads a module-level dict, which fingerprinting
    refuses, no mapped stage can be expanded. `pivot fetch` with no targets reads the committed
    locks, not the pipeline, so it still fetches every instance's output, and `pivot status
    --remote` counts the same files; checkout and a run still report the error. A checkout that
    names p/cut, the mapped stage over p/plan, fails it with that error too, and crashes on
    nothing."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    pipeline_py = clone / "pipeline.py"
    pipeline_py.write_text(
        pipeline_py.read_text()
        .replace("@stage\ndef plan(", 'SCALE = {"factor": 1}\n\n\n@stage\ndef plan(', 1)
        .replace('{"value": value}', '{"value": value * SCALE["factor"]}', 1)
    )

    status = json.loads(
        _stdout(helpers.run_pivot(clone, home, "status", "--remote-only", "--json", extra_env=env))
    )
    fetched = _ok(helpers.run_pivot(clone, home, "fetch", extra_env=env))
    checkout = helpers.run_pivot(clone, home, "checkout", extra_env=env)
    refused = checkout.stdout + checkout.stderr
    named = helpers.run_pivot(clone, home, "checkout", "p/cut", extra_env=env)
    named_out = named.stdout + named.stderr

    assert checkout.returncode != 0 and "SCALE" in refused, refused
    assert named.returncode == 1, named_out
    assert "Stage 'p/cut' not restored: Stage 'p/plan': fingerprinting failed" in named_out, (
        named_out
    )
    assert "SCALE" in named_out and "Traceback" not in named_out, named_out
    # p/plan's two files and p/cut's and p/build's two outputs each; the listing is committed
    assert status["remote"]["pull_count"] == 6, status
    assert "6 transferred, 1 skipped, 0 failed" in fetched, fetched
    assert len(_cache_objects(clone)) == 7, fetched


@pytest.mark.usefixtures("moto_services")
def test_untargeted_pull_lets_a_rerun_of_an_edited_producer_reuse_the_instances(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """The clone edits p/plan's code without changing what it writes, so p/plan is not current
    and its mapped stages do not expand before it runs again. `pivot pull` with no targets
    still fetches the outputs the instances' committed locks record, so the run that follows
    reruns p/plan alone and finds every instance cached."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    pipeline_py = clone / "pipeline.py"
    pipeline_py.write_text(
        pipeline_py.read_text().replace(
            'return {f"{name}.yaml": {"value": value} for name, value in entries.items()}',
            'return {f"{key}.yaml": {"value": count} for key, count in entries.items()}',
            1,
        )
    )

    pulled = _ok(helpers.run_pivot(clone, home, "pull", extra_env=env))
    rerun = _ok(helpers.run_pivot(clone, home, "repro", extra_env=env))

    assert "6 transferred, 1 skipped, 0 failed" in pulled, pulled
    assert "1 ran, 4 cached" in rerun, rerun


@pytest.mark.usefixtures("moto_services")
def test_untargeted_pull_and_checkout_warn_once_about_an_unreadable_pvt(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """A committed `junk.pvt` that does not parse is reported once by a bare `pivot pull`, and
    once by a bare `pivot checkout`, of a pipeline with a mapped stage. The pull reads the
    project's `.pvt` files twice, to name what to fetch and in the checkout it runs, and both
    reads share the set of warnings the command printed, so without that set the pull's half
    fails. The checkout reads them once, before the mapped stages expand, so a second read in
    it would fail its half."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    (root / "junk.pvt").write_text("not a pvt\n")
    clone = _clone(root, home, tmp_path / "clone")

    pulled = helpers.run_pivot(clone, home, "pull", extra_env=env)
    shutil.rmtree(clone / "data" / "p")
    checked_out = helpers.run_pivot(clone, home, "checkout", extra_env=env)

    for proc in (pulled, checked_out):
        out = proc.stdout + proc.stderr
        skipped = [line for line in out.splitlines() if "Skipping" in line and "junk.pvt" in line]
        assert len(skipped) == 1, out
    assert _read(clone, "cut@b") == {"cut": 4}


@pytest.mark.usefixtures("moto_services")
def test_untargeted_pull_warns_once_about_git_history_it_cannot_read(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """In a clone whose git format the reader does not know and without the producer's
    committed listing, a bare pull takes a second round, for the listing's files. It says once
    that it does not fetch what git HEAD's locks record, and still fetches every file."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    for listing in (clone / ".pivot" / "stages" / "p").glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed
    _ok(helpers.run_cli(clone, home, "git", "config", "core.repositoryformatversion", "1"))
    _ok(helpers.run_cli(clone, home, "git", "config", "extensions.partialClone", "origin"))

    pulled = _ok(helpers.run_pivot(clone, home, "pull", extra_env=env))

    assert pulled.count("Not fetching what git HEAD's locks record") == 1, pulled
    assert "7 transferred, 0 skipped, 0 failed" in pulled, pulled


def _helper_no_commit_member(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, named: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """A project whose instances p/own@a and p/own@b each wrote `value.txt` and their own
    `fake.pvt` (naming ``named``) in a `--no-commit` run: p/plan has a lock, the instances only
    a `nocommit:` record listing their `fake.pvt`. The `fake.pvt` records the hash of `2`,
    which a tracked `two.txt` puts in the cache: a restore that took `fake.pvt` for a tracked
    file could write it."""
    two = xxhash.xxh64(b"2").hexdigest()
    root, home = _project(
        projects,
        tmp_path,
        {"a": 1, "b": 2},
        ("repro", "p/plan"),
        ("repro", "--no-commit"),
        _Write("two.txt", "2"),
        ("track", "two.txt"),
        code=_PIPELINE_WITH_OWN_MEMBER.replace("NAMED", named).replace("HASH", two),
    )
    stages = root / ".pivot" / "stages" / "p"
    assert (stages / "plan.lock").is_file(), "p/plan's lock is where the glob below looks"
    assert not list(stages.glob("own@*.lock")), "no instance lock"
    assert (root / "data" / "p" / "own@a" / "fake.pvt").is_file(), "the instance's own fake.pvt"
    assert (root / ".pivot" / "cache" / "files" / two[:2] / two[2:]).is_file(), "`2` is cached"
    return root, home


@pytest.mark.parametrize("named", ["value.txt", "ghost.txt"])
def test_untargeted_checkout_leaves_a_no_commit_instances_own_pvt_to_it(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, named: str
) -> None:
    """After `repro --no-commit`, each instance's `fake.pvt` is its own member, which only its
    `nocommit:` record lists: a bare `pivot checkout`, which reads the `.pvt` files before the
    mapped stages expand, restores nothing it names. Naming `value.txt`, it does not try to
    replace the instance's `value.txt`; naming `ghost.txt`, which does not exist, it reports
    nothing missing. With `--force`, which would write the cached `2` there for a tracked file,
    `value.txt` still holds `1` and `ghost.txt` is not written."""
    root, home = _helper_no_commit_member(projects, tmp_path, named)

    proc = helpers.run_pivot(root, home, "checkout")
    forced = helpers.run_pivot(root, home, "checkout", "--force")
    out = proc.stdout + proc.stderr
    forced_out = forced.stdout + forced.stderr

    assert proc.returncode == 0, out
    assert "already exists" not in out and "Missing" not in out, out
    assert forced.returncode == 0, forced_out
    assert (root / "data" / "p" / "own@a" / "value.txt").read_text() == "1", forced_out
    assert not (root / "data" / "p" / "own@a" / "ghost.txt").exists(), forced_out


def test_repro_after_no_commit_does_not_take_an_instances_own_pvt_for_a_missing_tracked_file(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """The run's pre-flight reads the `.pvt` files before the mapped stages expand. An
    instance's own `fake.pvt` naming `ghost.txt`, which only its `nocommit:` record lists, is no
    tracked file, so `pivot repro` does not stop for a missing `ghost.txt`."""
    root, home = _helper_no_commit_member(projects, tmp_path, "ghost.txt")

    proc = helpers.run_pivot(root, home, "repro")
    out = proc.stdout + proc.stderr

    assert proc.returncode == 0, out
    assert "tracked files are missing" not in out, out


def test_untargeted_checkout_restores_the_rest_beside_a_tracked_directory_whose_listing_is_corrupt(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """A tracked directory `images/` holds one file, but its `.pvt` records two, so its listing
    is corrupt. With both it and the stage outputs removed, `pivot checkout` with no targets
    names `images` as not restorable and exits 1, and still restores the mapped stage's
    outputs: one corrupt tracked path does not stop the checkout before the others."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, ("repro",))
    (root / "images").mkdir()
    (root / "images" / "one.png").write_text("image\n")
    _ok(helpers.run_pivot(root, home, "track", "images"))
    pvt = root / "images.pvt"
    pvt.write_text(pvt.read_text().replace("nfiles: 1", "nfiles: 2"))
    assert "nfiles: 2" in pvt.read_text(), pvt.read_text()
    for removed in (root / "images", root / "data" / "p"):
        shutil.rmtree(removed)

    proc = helpers.run_pivot(root, home, "checkout")
    out = proc.stdout + proc.stderr

    assert proc.returncode == 1, out
    assert "images" in out, out
    assert _read(root, "cut@a") == {"cut": 2}, out
    assert _read(root, "build@b") == {"built": 1004}, out
    assert not (root / "images").exists(), out


def test_get_rev_restores_from_the_cache_in_a_blobless_clone(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """A blobless clone (`--filter=blob:none`) holds every commit and tree but only the blobs it
    checked out, so p/plan's committed listing at the first commit is a blob it lacks. With the
    cache holding that revision's files, as a cache shared with another checkout does, `pivot get
    --rev` of the first commit reads the listing it lacks as not in git, and restores p/plan's
    files from the cache."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2})
    (root / ".gitignore").write_text("/data/p/\n")
    _ok(helpers.run_pivot(root, home, "repro"))
    _ok(helpers.run_cli(root, home, "git", "add", "-A"))
    _ok(helpers.run_cli(root, home, "git", "commit", "-qm", "v1"))
    first = _stdout(helpers.run_cli(root, home, "git", "rev-parse", "HEAD")).strip()
    _write_plan(root, {"a": 5, "b": 6})
    _ok(helpers.run_pivot(root, home, "repro"))
    _ok(helpers.run_cli(root, home, "git", "add", "-A"))
    _ok(helpers.run_cli(root, home, "git", "commit", "-qm", "v2"))
    _ok(helpers.run_cli(root, home, "git", "config", "uploadpack.allowFilter", "true"))
    clone = tmp_path / "blobless"
    _ok(
        helpers.run_cli(
            tmp_path, home, "git", "clone", "-q", "--filter=blob:none", f"file://{root}", str(clone)
        )
    )
    # git fetches the first commit's lock on demand, as a `git diff` of it does; its listing
    # stays an object the clone lacks. `ls-tree` names the listing's blob without fetching it.
    lock_path = ".pivot/stages/p/plan.lock"
    _ok(helpers.run_cli(clone, home, "git", "diff", first, "HEAD", "--", lock_path))
    entries = _stdout(helpers.run_cli(clone, home, "git", "ls-tree", first, ".pivot/stages/p/"))
    listing_blobs = [line.split()[2] for line in entries.splitlines() if line.endswith(".listing")]
    missing = _stdout(
        helpers.run_cli(clone, home, "git", "rev-list", "--objects", "--missing=print", first)
    )
    assert listing_blobs, entries
    assert all(f"?{blob}" in missing.splitlines() for blob in listing_blobs), missing
    shutil.copytree(root / ".pivot" / "cache", clone / ".pivot" / "cache", dirs_exist_ok=True)

    proc = helpers.run_pivot(clone, home, "get", "--rev", first, "p/plan", "-o", "old-plan")
    out = proc.stdout + proc.stderr

    assert proc.returncode == 0, out
    assert yaml.safe_load((clone / "old-plan" / "b.yaml").read_text()) == {"value": 2}, out


@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize(
    ("args", "line"),
    [
        (("pull",), "2 transferred"),
        (("pull", "--dry-run"), "Would pull 2 file(s)"),
        (("fetch",), "2 transferred"),
        (("fetch", "--dry-run"), "Would fetch 2 file(s)"),
    ],
)
def test_sync_of_an_instance_output_path_fetches_the_listing_it_expands_over(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    args: tuple[str, ...],
    line: str,
) -> None:
    """`data/p/cut@a.yaml` is p/cut@a's output. In a clone without the producer's committed
    listing, pull, fetch and their dry runs of that path get the listing p/cut expands over,
    then the output, as they do for `p/cut@a`: two files."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    for listing in (clone / ".pivot" / "stages" / "p").glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed

    out = _ok(helpers.run_pivot(clone, home, *args, "data/p/cut@a.yaml", extra_env=env))

    assert line in out, out
    if args == ("pull",):
        assert _read(clone, "cut@a") == {"cut": 2}, out


def _cache_bytes(root: pathlib.Path) -> dict[str, bytes]:
    """Every file under the project's cache, lock files included, by its path there."""
    cache = root / ".pivot" / "cache"
    if not cache.is_dir():
        return {}
    return {str(p.relative_to(cache)): p.read_bytes() for p in cache.rglob("*") if p.is_file()}


@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize(
    ("args", "row_lines"),
    [
        pytest.param(("pull", "--dry-run", "p/cut"), [], id="pull-mapped-stage"),
        pytest.param(("fetch", "--dry-run", "p/cut"), [], id="fetch-mapped-stage"),
        pytest.param(("push", "--dry-run", "p/cut"), [], id="push-mapped-stage"),
        pytest.param(("pull", "--dry-run", "p/plan"), [], id="pull-producer"),
        pytest.param(("pull", "--dry-run"), [], id="pull-all"),
        pytest.param(("fetch", "--dry-run"), [], id="fetch-all"),
        pytest.param(("push", "--dry-run", "p/plan"), [], id="push-producer"),
        pytest.param(
            ("push", "--remote-run-cache", "--dry-run", "p/plan"),
            ["Would push no run-cache rows to 'origin'"],
            id="push-producer-rows",
        ),
    ],
)
def test_a_dry_run_reads_a_committed_listing_without_caching_it(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    args: tuple[str, ...],
    row_lines: list[str],
) -> None:
    """A clone holds p/plan's committed listing and nothing in its cache. A dry run of the
    mapped stage, of the directory output it is mapped over, or of every referenced object,
    reads that listing without storing it as a cache object: the cache is byte for byte as it
    was. A push dry run with --remote-run-cache reads it so for p/plan's row too, and asks the
    remote itself for p/plan's objects, which it holds: the clone has no local row, so it would
    push no row, and it fails none."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    before = _cache_bytes(clone)

    proc = helpers.run_pivot(clone, home, *args, extra_env=env)

    _ok(proc)
    assert _cache_bytes(clone) == before
    assert [line for line in proc.stdout.splitlines() if "run-cache rows" in line] == row_lines


@pytest.mark.usefixtures("moto_services")
def test_a_row_enabled_push_dry_run_counts_a_committed_listing_the_push_sends_from_memory(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """P20g: the mapped project ran and pushed nothing; then its cache lost p/plan's listing,
    whose committed file stays beside the lock, and kept the objects of the directory's files.
    `pivot push --remote-run-cache --dry-run p/plan` counts that listing as one the push sends,
    as the push that follows sends it from the committed file's bytes, held in memory: the dry
    run would push p/plan's row, exits 0, stores nothing in the cache and writes nothing on the
    remote; the push then sends the listing, creates the row and stores nothing in the cache
    either."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, moto_services["s3"])
    listing_hash = map_removal_project.drop_cached_listing(root)
    before = _cache_bytes(root)

    dry = helpers.run_pivot(
        root, home, "push", "--remote-run-cache", "--dry-run", "p/plan", extra_env=env
    )
    cache_after_dry = _cache_bytes(root)
    remote_after_dry = _remote_keys(root, home, env, "")
    pushed = helpers.run_pivot(root, home, "push", "--remote-run-cache", "p/plan", extra_env=env)
    cache_after_push = _cache_bytes(root)

    _ok(dry)
    assert [line for line in dry.stdout.splitlines() if "run-cache rows" in line] == [
        "Would push run-cache rows to 'origin': p/plan"
    ], dry.stdout
    assert cache_after_dry == before, "the dry run stores nothing in the cache"
    assert remote_after_dry == [], "the dry run writes nothing on the remote"
    _ok(pushed)
    assert _pushed_rows(pushed, root, home, env) == _Rows(_rows_line(created=1), ["p/plan"])
    assert listing_hash in _remote_objects(root, home, env)
    assert cache_after_push == before, "the push sends the listing without storing it"


@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize("dry_run", [False, True], ids=["pull", "dry-run"])
@pytest.mark.parametrize(
    ("target", "count", "restored", "content"),
    [
        ("p/pair@a", 3, "pair@a/left.yaml", {"left": 1}),
        ("p/pair", 5, "pair@b/right.yaml", {"right": 3}),
        # p/plan's listing and left.yaml; p/explode@a's own listing is committed, so the pull
        # stores it from that file rather than fetching it
        ("p/explode@a", 2, "explode@a/left.yaml", {"value": 1}),
        ("data/p/pair@a/left.yaml", 2, "pair@a/left.yaml", {"left": 1}),
        ("data/p/explode@a", 2, "explode@a/left.yaml", {"value": 1}),
    ],
)
def test_pull_of_a_second_mapped_stage_over_one_producer_fetches_the_listing(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    dry_run: bool,
    target: str,
    count: int,
    restored: str,
    content: dict[str, int],
) -> None:
    """p/pair is mapped over p/plan's files after p/cut, and p/explode over p/pair's instances.
    In a clone without p/plan's committed listing, a pull of either, by stage, instance or
    output path, fetches that listing first, then the target's outputs; its dry run counts the
    same files and restores nothing."""
    root, home = _project(
        projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE, code=_PIPELINE_WITH_PAIR
    )
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    for listing in (clone / ".pivot" / "stages" / "p").glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed
    args = ("pull", "--dry-run", target) if dry_run else ("pull", target)

    out = _ok(helpers.run_pivot(clone, home, *args, extra_env=env))

    output = clone / "data" / "p" / restored
    if dry_run:
        assert f"Would pull {count} file(s)" in out, out
        assert not output.exists(), out
    else:
        assert f"{count} transferred" in out, out
        assert yaml.safe_load(output.read_text()) == content, out


def _clone_without_listing(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, endpoint: str
) -> tuple[pathlib.Path, pathlib.Path, dict[str, str]]:
    """A clone of the run, pushed mapped project (keys a and b) without p/plan's committed
    listing; returns the clone, the HOME and the env that reaches the remote."""
    root, home = _project(projects, tmp_path, {"a": 1, "b": 2}, *_RAN_WITH_REMOTE)
    env = _bucket(root, endpoint)
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    clone = _clone(root, home, tmp_path / "clone")
    for listing in (clone / ".pivot" / "stages" / "p").glob("plan=*.listing"):
        listing.unlink()  # as if the listing was never committed
    return clone, home, env


@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize(
    "args",
    [
        ("pull", "p/cut@zz"),
        ("pull", "data/p/cut@zz.yaml"),
        ("pull", "--dry-run", "p/cut@zz"),
        ("fetch", "data/p/cut@zz.yaml"),
    ],
)
def test_a_key_the_mapped_stage_lacks_is_refused_naming_the_instance(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    args: tuple[str, ...],
) -> None:
    """p/cut has keys a and b. A target naming key zz, by instance name or output path, reads
    the listing it expands from, then fails saying p/cut has no such instance, and transfers no
    output. A pull or fetch keeps the listing it downloaded to check the key; a dry run reads
    it into a temporary directory and stores nothing."""
    clone, home, env = _clone_without_listing(projects, tmp_path, moto_services["s3"])

    proc = helpers.run_pivot(clone, home, *args, extra_env=env)
    out = proc.stdout + proc.stderr

    assert proc.returncode == 1, out
    assert "mapped stage 'p/cut' has no instance 'p/cut@zz'" in out, out
    assert "transferred" not in out and "Would" not in out, out
    cached = {path.parent.name + path.name for path in _cache_objects(clone)}
    # 9c83a0cb164bf36d is p/plan's listing of a.yaml and b.yaml
    assert cached == (set[str]() if "--dry-run" in args else {"9c83a0cb164bf36d"}), out


@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize("target", ["data/p/cut@a.yaml", "p/cut@a"])
def test_push_of_an_instance_without_its_listing_names_the_listing(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    target: str,
) -> None:
    """Push fetches nothing, so without p/plan's committed listing or its cache object p/cut
    cannot expand: a push of an instance, by name or output path, fails naming that listing."""
    clone, home, env = _clone_without_listing(projects, tmp_path, moto_services["s3"])

    proc = helpers.run_pivot(clone, home, "push", target, extra_env=env)
    out = proc.stdout + proc.stderr

    assert proc.returncode == 1, out
    assert "'p/cut' is not yet expanded: the listing of 'p/plan' is missing" in out, out


def test_a_mapped_stage_or_an_instance_is_refused_by_pivot_run(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _project(projects, tmp_path, {"a": 1})

    template = helpers.run_pivot(root, home, "run", "p/cut")
    instance = helpers.run_pivot(root, home, "run", "cut@a")

    assert template.returncode != 0
    assert "pivot repro p/cut" in template.stdout + template.stderr, template.stderr
    assert instance.returncode != 0
    assert "'cut@a' is mapped over the files of 'p/plan'" in instance.stderr, instance.stderr


# A stage with a lock in both stages directories after `core.state_dir` moved the state from
# `.pivot` to `.state` (`map_removal_project`'s mapped project: `p/pack` mapped over `p/plan`)


_CACHE_COPY_ONLY = "only the cache's copy of that listing is transferred"
"""What a pull or fetch writes after a committed listing it cannot use, naming the listing
object alone and leaving its files to a second round."""


_PUSH_TARGETS = [
    pytest.param("p/plan", id="stage"),
    pytest.param("data/p/plan", id="output-path"),
    pytest.param("p/pack", id="mapped-stage"),
]
"""A push target that names `p/plan`'s directory: the stage, its output path, or the stage
mapped over it, whose instances name the listing they expand from."""


class _S3Lister(Protocol):
    """The boto3 call these tests make to list a bucket; boto3 ships no stubs."""

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]: ...


def _remote_keys(
    root: pathlib.Path, home: pathlib.Path, env: Mapping[str, str], under: str
) -> list[str]:
    """Each key the bucket of the project's remote (``_s3_remote``) holds under ``under`` below
    the prefix of its URL, without that prefix, sorted."""
    shown = json.loads(
        _stdout(helpers.run_pivot(root, home, "config", "get", "--json", "remotes.origin"))
    )
    bucket = str(shown["value"]).removeprefix("s3://").split("/")[0]
    s3 = cast(
        "_S3Lister",
        boto3.client(
            "s3",
            endpoint_url=env["AWS_ENDPOINT_URL"],
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="x",
        ),
    )
    listed = s3.list_objects_v2(Bucket=bucket, Prefix=f"cache/{under}")
    contents = cast("list[dict[str, str]]", listed.get("Contents", []))
    return sorted(item["Key"].removeprefix(f"cache/{under}") for item in contents)


def _remote_objects(root: pathlib.Path, home: pathlib.Path, env: Mapping[str, str]) -> set[str]:
    """The hash of each cache object the project's remote (``_s3_remote``) holds, at
    ``files/<first two characters>/<the rest>`` below the prefix of its URL."""
    return {key.replace("/", "") for key in _remote_keys(root, home, env, "files/")}


def _remote_row_stages(root: pathlib.Path, home: pathlib.Path, env: Mapping[str, str]) -> list[str]:
    """The stage of each run-cache row the project's remote (``_s3_remote``) holds, at
    ``ac/<stage>/<run key>.json`` below the prefix of its URL, sorted."""
    return [key.rsplit("/", 1)[0] for key in _remote_keys(root, home, env, "ac/")]


class _Rows(NamedTuple):
    """What a push did with run-cache rows (``_pushed_rows``)."""

    line: str | None  # the line it printed of them; None for none
    stages: list[str]  # the stage of each row the remote then holds, sorted


_ROW_LINE_HEAD = "Run-cache rows to 'origin': "


def _rows_line(*, created: int = 0, no_row: int = 0) -> str:
    """The line `pivot push --remote-run-cache` prints of its rows to the remote ``origin``."""
    return (
        f"{_ROW_LINE_HEAD}{created} created, 0 already on the remote, 0 repaired, 0 replaced, "
        + f"0 unreadable, {no_row} without a row, 0 failed"
    )


def _pushed_rows(
    proc: subprocess.CompletedProcess[str],
    root: pathlib.Path,
    home: pathlib.Path,
    env: Mapping[str, str],
) -> _Rows:
    """What the push ``proc`` did with run-cache rows: the line it printed of them, and the stage
    of each row the project's remote then holds (``_remote_row_stages``)."""
    lines = [line for line in proc.stdout.splitlines() if line.startswith(_ROW_LINE_HEAD)]
    return _Rows(lines[0] if lines else None, _remote_row_stages(root, home, env))


# What a push does with rows without --remote-run-cache: it prints no row line and writes no row
_NO_ROWS = _Rows(None, [])
# By target (`_PUSH_TARGETS`), what a push without --remote-run-cache does with rows
_NO_ROWS_BY_TARGET = dict.fromkeys(("p/plan", "data/p/plan", "p/pack"), _NO_ROWS)


def _cached_hashes(root: pathlib.Path) -> set[str]:
    """The hash of each object in the cache of either state directory, `.pivot` and `.state`."""
    return {
        path.parent.name + path.name
        for state_dir in (".pivot", ".state")
        for path in (root / state_dir / "cache" / "files").glob("*/*")
        if len(path.parent.name) == 2 and path.is_file() and not path.name.startswith(".")
    }


def _rerun_after_the_move(directory: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The mapped project (`map_removal_project.ONE_FILE_MAPPED`) run under `.pivot` over keys
    a, b and c; then `core.state_dir` set to `.state` and a run over keys a (now 10), b and c,
    which writes `p/plan`'s lock and listing in `.state/stages`. That lock is current, and
    `.pivot/stages` keeps the older lock and listing."""
    root, home = map_removal_project.project(directory, map_removal_project.ONE_FILE_MAPPED)
    map_removal_project.move_state_dir(root, home)
    map_removal_project.write_plan(root, {"a": 10, "b": 2, "c": 3})
    _ok(helpers.run_pivot(root, home, "repro"))
    return root, home


def _rerun_over_the_same_entries(directory: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The mapped project (`map_removal_project.ONE_FILE_MAPPED`) run under `.pivot`; then
    `core.state_dir` set to `.state` and a run after an edit to `data/raw/plan.yaml` that leaves
    its entries as they were, which reruns `p/plan`, writing the same files."""
    root, home = map_removal_project.project(directory, map_removal_project.ONE_FILE_MAPPED)
    map_removal_project.move_state_dir(root, home)
    plan_file = root / "data" / "raw" / "plan.yaml"
    plan_file.write_text(plan_file.read_text() + "# the same entries\n")
    _ok(helpers.run_pivot(root, home, "repro"))
    return root, home


def _with_remote(
    build: Callable[[pathlib.Path], tuple[pathlib.Path, pathlib.Path]], directory: pathlib.Path
) -> None:
    root, home = build(directory)
    for step in _REMOTE:
        _ok(helpers.run_pivot(root, home, *step))


def _remote_project(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    build: Callable[[pathlib.Path], tuple[pathlib.Path, pathlib.Path]],
) -> tuple[pathlib.Path, pathlib.Path]:
    """A copy in ``tmp_path`` of the project ``build`` makes, then with ``_SHARED_REMOTE`` its
    default remote (``_REMOTE``), built once a session; and the HOME its commands run with."""
    return projects.git_project(
        f"remote-{build.__name__}", functools.partial(_with_remote, build), tmp_path
    )


# By target (`_PUSH_TARGETS`), what `pivot push --remote-run-cache` does with rows after the
# fallback run (`map_removal_project.fallen_back_project`)
_ROWS_AFTER_THE_FALLBACK = {
    "p/plan": _Rows(_rows_line(no_row=1), []),
    "data/p/plan": _Rows(_rows_line(no_row=1), []),
    "p/pack": _Rows(_rows_line(created=1, no_row=1), ["p/pack@a"]),
}


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize("target", _PUSH_TARGETS)
@pytest.mark.parametrize(
    ("options", "rows"),
    [
        pytest.param((), _NO_ROWS_BY_TARGET, id="objects"),
        pytest.param(("--remote-run-cache",), _ROWS_AFTER_THE_FALLBACK, id="rows"),
    ],
)
def test_push_sends_the_listing_beside_the_producers_current_lock(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    target: str,
    options: tuple[str, ...],
    rows: Mapping[str, _Rows],
) -> None:
    """After a run that fell back to `.pivot` while `.state` could not be written
    (`map_removal_project.fallen_back_project`), `p/plan`'s current lock is its `.pivot` one, over
    keys a and c, and `.state/stages` keeps the older lock and listing over a, b and c. With no
    copy of the current listing in the cache, `pivot push` of `p/plan`'s directory, by stage,
    output path or the stage mapped over it, reads that listing from beside the current lock, in
    `.pivot/stages`, never the older one in `.state/stages`: it succeeds, the remote then holds
    the listing's object, and nothing says that a committed listing does not hash to its lock's
    record.

    With --remote-run-cache each stage's row follows its objects: the local row at its current
    lock's run key in `.state`, the push's state directory. The fallback run filed `p/plan`'s row
    in `.pivot`, so `p/plan` has none to push, where a push that read the older lock would send
    the row the run in `.state` filed. Of `p/pack`'s instances, `p/pack@a` has its row there, and
    `p/pack@c`, whose only row the first run filed in `.pivot`, has none."""
    root, home = _remote_project(projects, tmp_path, map_removal_project.fallen_back_project)
    listing_hash = map_removal_project.drop_cached_listing(root)
    env = _bucket(root, moto_services["s3"])

    proc = helpers.run_pivot(root, home, "push", *options, target, extra_env=env)
    out = proc.stdout + proc.stderr

    assert {
        "exit": proc.returncode,
        "listing_on_remote": listing_hash in _remote_objects(root, home, env),
        "stale_listing": map_removal_project.STALE_LISTING in out,
        "rows": _pushed_rows(proc, root, home, env),
    } == {
        "exit": 0,
        "listing_on_remote": True,
        "stale_listing": False,
        "rows": rows[target],
    }, out


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize(
    ("command", "restores"),
    [pytest.param("pull", True, id="pull"), pytest.param("fetch", False, id="fetch")],
)
def test_pull_and_fetch_read_the_listing_beside_the_producers_current_lock(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    command: str,
    restores: bool,
) -> None:
    """After a run that fell back to `.pivot` while `.state` could not be written
    (`map_removal_project.fallen_back_project`), `p/plan`'s current lock is its `.pivot` one, over
    keys a and c, and `.state/stages` keeps the older lock and listing over a, b and c. Every
    cached object is pushed; then the cache loses the current listing's object and the objects
    of the files it names, and the workspace loses `p/plan`'s output. `pivot pull p/plan` and
    `pivot fetch p/plan` read that listing from beside the current lock, in `.pivot/stages`,
    never the older one in `.state/stages`: the cache gets that listing and the objects of a and
    c, and nothing else; the pull restores those two files with the bytes the lock records; and
    neither command says that a committed listing does not hash to its lock's record, or that
    it transfers the listing object alone."""
    root, home = _remote_project(projects, tmp_path, map_removal_project.fallen_back_project)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    plan = root / "data" / "p" / "plan"
    committed = map_removal_project.files_under(plan)
    listing_hash = map_removal_project.drop_cached_listing(root)
    members = listing_mod.decode((root / ".pivot" / "stages" / "p" / "plan=.listing").read_bytes())
    member_hashes = {entry["hash"] for entry in members["files"]}
    map_removal_project.drop_cached(root, member_hashes)
    shutil.rmtree(plan)
    before = _cached_hashes(root)

    proc = helpers.run_pivot(root, home, command, "p/plan", extra_env=env)
    out = proc.stdout + proc.stderr

    assert {
        "exit": proc.returncode,
        "fetched": _cached_hashes(root) - before,
        "workspace": map_removal_project.files_under(plan),
        "stale_listing": map_removal_project.STALE_LISTING in out,
        "cache_copy_only": _CACHE_COPY_ONLY in out,
    } == {
        "exit": 0,
        "fetched": {listing_hash, *member_hashes},
        "workspace": committed if restores else {},
        "stale_listing": False,
        "cache_copy_only": False,
    }, out


# By target (`_PUSH_TARGETS`), what `pivot push --remote-run-cache` does with rows after the run
# in `.state` (`_rerun_after_the_move`)
_ROWS_AFTER_THE_MOVE = {
    "p/plan": _Rows(_rows_line(created=1), ["p/plan"]),
    "data/p/plan": _Rows(_rows_line(created=1), ["p/plan"]),
    "p/pack": _Rows(_rows_line(created=1, no_row=2), ["p/pack@a"]),
}


@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize("target", _PUSH_TARGETS)
@pytest.mark.parametrize(
    ("options", "rows"),
    [
        pytest.param((), _NO_ROWS_BY_TARGET, id="objects"),
        pytest.param(("--remote-run-cache",), _ROWS_AFTER_THE_MOVE, id="rows"),
    ],
)
def test_push_reads_no_older_listing_when_the_current_locks_listing_is_gone(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    target: str,
    options: tuple[str, ...],
    rows: Mapping[str, _Rows],
) -> None:
    """`p/plan`'s lock in `.state/stages` is current, over keys a (now 10), b and c, and
    `.pivot/stages` keeps the older lock and listing (`_rerun_after_the_move`). With the listing
    beside the current lock deleted, `pivot push` of `p/plan`'s directory, by stage, output path
    or the stage mapped over it, takes that listing from the cache, never from beside the older
    lock: it succeeds, the remote then holds the object of the listing the current lock records,
    and nothing says that a committed listing does not hash to its lock's record.

    With --remote-run-cache each stage's row follows its objects: the local row at its current
    lock's run key in `.state`, the push's state directory. `p/plan` has its row there, filed by
    the run that wrote that lock, where a push that read the older lock would find none. Of
    `p/pack`'s instances, `p/pack@a`, which that run ran again over a's new file, has its row
    there; `p/pack@b` and `p/pack@c`, which it skipped on their locks in `.pivot/stages`, have
    their rows in `.pivot` alone and none to push."""
    root, home = _remote_project(projects, tmp_path, _rerun_after_the_move)
    stages = root / ".state" / "stages" / "p"
    listing_hash = map_removal_project.recorded_listing(stages / "plan.lock")
    (stages / "plan=.listing").unlink()
    env = _bucket(root, moto_services["s3"])

    proc = helpers.run_pivot(root, home, "push", *options, target, extra_env=env)
    out = proc.stdout + proc.stderr

    assert {
        "exit": proc.returncode,
        "listing_on_remote": listing_hash in _remote_objects(root, home, env),
        "stale_listing": map_removal_project.STALE_LISTING in out,
        "rows": _pushed_rows(proc, root, home, env),
    } == {
        "exit": 0,
        "listing_on_remote": True,
        "stale_listing": False,
        "rows": rows[target],
    }, out


@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize(
    ("command", "restores"),
    [pytest.param("pull", True, id="pull"), pytest.param("fetch", False, id="fetch")],
)
def test_pull_and_fetch_read_no_older_listing_when_the_current_locks_listing_is_gone(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    command: str,
    restores: bool,
) -> None:
    """`p/plan`'s lock in `.state/stages` is current, over keys a (now 10), b and c, and
    `.pivot/stages` keeps the older lock and listing (`_rerun_after_the_move`). Every cached
    object is pushed while the listing beside the current lock still stands; then that listing
    file is deleted, the cache loses the listing's object and the objects of the files it names,
    and the workspace loses `p/plan`'s output. `pivot pull p/plan` and `pivot fetch p/plan` take
    that listing from the remote, never from beside the older lock: the cache gets the listing
    and the objects of a, b and c, and nothing else; the pull restores those three files with
    the bytes the current lock records; and neither command says that a committed listing does
    not hash to its lock's record, or that it transfers the listing object alone."""
    root, home = _remote_project(projects, tmp_path, _rerun_after_the_move)
    env = _bucket(root, moto_services["s3"])
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    plan = root / "data" / "p" / "plan"
    committed = map_removal_project.files_under(plan)
    stages = root / ".state" / "stages" / "p"
    listing_hash = map_removal_project.recorded_listing(stages / "plan.lock")
    members = listing_mod.decode((stages / "plan=.listing").read_bytes())
    member_hashes = {entry["hash"] for entry in members["files"]}
    (stages / "plan=.listing").unlink()
    map_removal_project.drop_cached(root, {listing_hash, *member_hashes})
    shutil.rmtree(plan)
    before = _cached_hashes(root)

    proc = helpers.run_pivot(root, home, command, "p/plan", extra_env=env)
    out = proc.stdout + proc.stderr

    assert {
        "exit": proc.returncode,
        "fetched": _cached_hashes(root) - before,
        "workspace": map_removal_project.files_under(plan),
        "stale_listing": map_removal_project.STALE_LISTING in out,
        "cache_copy_only": _CACHE_COPY_ONLY in out,
    } == {
        "exit": 0,
        "fetched": {listing_hash, *member_hashes},
        "workspace": committed if restores else {},
        "stale_listing": False,
        "cache_copy_only": False,
    }, out


@pytest.mark.usefixtures("moto_services")
@pytest.mark.parametrize(
    ("options", "rows"),
    [
        pytest.param((), _NO_ROWS, id="objects"),
        pytest.param(("--remote-run-cache",), _Rows(_rows_line(created=1), ["p/plan"]), id="rows"),
    ],
)
def test_push_takes_a_matching_listing_beside_the_older_lock_when_the_current_one_is_gone(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    options: tuple[str, ...],
    rows: _Rows,
) -> None:
    """The mapped project runs under `.pivot`; then `core.state_dir` is set to `.state`, and a run
    after an edit to `data/raw/plan.yaml` that leaves its entries as they were reruns `p/plan`,
    which writes the same files. Its lock in `.state/stages` is then current and records the
    same listing as the older lock in `.pivot/stages`, beside which the same listing file
    stands. With the listing file beside the current lock deleted and no copy of it in the
    cache, `pivot push p/plan` sends the listing from the file beside the older lock, whose
    bytes hash to the current lock's record: it succeeds, the remote then holds the listing's
    object, and nothing says that a committed listing does not hash to its lock's record. With
    --remote-run-cache the row of `p/plan` follows, the local row in `.state` at its current
    lock's run key."""
    root, home = _remote_project(projects, tmp_path, _rerun_over_the_same_entries)
    stages = root / ".state" / "stages" / "p"
    listing_hash = map_removal_project.recorded_listing(stages / "plan.lock")
    older = map_removal_project.recorded_listing(root / ".pivot" / "stages" / "p" / "plan.lock")
    assert older == listing_hash, "both locks of p/plan must record the same listing"
    (stages / "plan=.listing").unlink()
    map_removal_project.drop_cached(root, {listing_hash})
    env = _bucket(root, moto_services["s3"])

    proc = helpers.run_pivot(root, home, "push", *options, "p/plan", extra_env=env)
    out = proc.stdout + proc.stderr

    assert {
        "exit": proc.returncode,
        "listing_on_remote": listing_hash in _remote_objects(root, home, env),
        "stale_listing": map_removal_project.STALE_LISTING in out,
        "rows": _pushed_rows(proc, root, home, env),
    } == {"exit": 0, "listing_on_remote": True, "stale_listing": False, "rows": rows}, out
