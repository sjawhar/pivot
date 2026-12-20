"""Each surface resolves the names a user gives as targets by the run's one rule
(``names.resolve_target``), so `pivot repro --dry-run --json`, `pivot status --json` and
``pivot.api.stage_decisions`` decide the stages `pivot repro --jsonl` decides for every form of
a name of a stage, a mapped stage or an instance, qualified, partly qualified or bare, and each
refuses a name that names nothing, or more than one, as its own run refuses it.

`pivot repro` also takes output paths, so its refusal of a target that is neither a name nor a
path is its own, with hints about paths; `pivot status`, `pivot run` and ``stage_decisions``
take names alone and refuse with the error the resolver raises. Every command runs in this
process (``click.testing.CliRunner``), where the class of the error it raised can be read.

The normal test job reads each case on a part of the surfaces of its test (``_PARTS``); between
them the parts read each surface. ``PIVOT_DIFFERENTIAL_SEEDS=N`` reads every surface of its test
in cases 0 to N-1 of the full grid (``_FULL``), and ``=A:B`` in cases A to B-1; a range that is
empty or reaches past the grid fails ``test_target_forms_parts_cover_every_surface``.
"""

from __future__ import annotations

import contextlib
import json
from typing import TYPE_CHECKING, Any, NamedTuple

import click
import click.testing
import pytest

from pivot import api, cli, discovery, exceptions, project
from pivot.cli import errors as cli_errors
from tests import helpers
from tests.cli import keep_going_agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Sequence

_SUB_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def part() -> str:
    return "sub part"


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str) -> str:
    return entry * 2


@stage
def shard(entry: str) -> str:
    return entry * 3


with Pipeline("lib/sub") as pipeline:
    part()
    planned = plan()
    cut(pipeline.map(planned))
    shard(pipeline.map(planned))
"""

_ROOT_PIPELINE = """\
from pivot import Pipeline, stage
from sub.pipeline import pipeline as sub


@stage
def total() -> str:
    return "total"


@stage
def part() -> str:
    return "root part"


@stage
def shard() -> str:
    return "root shard"


with Pipeline("root") as pipeline:
    total()
    part()
    shard()
    pipeline.include(sub)
"""
"""Pipeline `root`'s stages `root/total`, `root/part` and `root/shard`, and those of pipeline
`lib/sub` it includes: `lib/sub/part`, `lib/sub/plan`, and the mapped stages `lib/sub/cut` and
`lib/sub/shard` over `lib/sub/plan`'s files `a.txt` and `b.txt`. A bare `part` names two stages;
a bare `shard` names a stage and a mapped stage."""


@pytest.fixture(scope="module")
def base_project(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """The two pipelines in a project of their own after one run of every stage, so every
    mapped stage has expanded; each test runs in a copy of it."""
    root = tmp_path_factory.mktemp("target-forms") / "base"
    for directory in (".pivot", ".git", "sub"):
        (root / directory).mkdir(parents=True)
    (root / "sub" / "pipeline.py").write_text(_SUB_PIPELINE)
    (root / "pipeline.py").write_text(_ROOT_PIPELINE)
    result = _invoke(root, ["repro"])
    assert result.exit_code == 0, result.output
    return root


def _copy(base: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "project"
    helpers.copy_tree(base, root)
    return root


def _invoke(root: pathlib.Path, argv: Sequence[str]) -> click.testing.Result:
    """`pivot <argv>` in project ``root``, in this process."""
    with contextlib.chdir(root):
        project._project_root_cache = None
        return click.testing.CliRunner().invoke(cli.cli, list(argv))


def _decided(root: pathlib.Path, targets: Sequence[str]) -> list[dict[str, Any]]:
    """``stage_decisions`` of ``targets`` of the pipeline loaded as a command loads it."""
    with contextlib.chdir(root), api.project_scope(root):
        project._project_root_cache = None
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None
        return [dict(row) for row in api.stage_decisions(pipeline, list(targets))]


def _raised(result: click.testing.Result) -> BaseException | None:
    """The error a command raised: the first in the chain from what ended it that is no exit
    and no click error, else the click error the command raised itself."""
    chain = list[BaseException]()
    error = result.exception
    while error is not None and error not in chain:
        chain.append(error)
        error = error.__cause__ or error.__context__
    found = next((e for e in chain if not isinstance(e, SystemExit | click.ClickException)), None)
    if found is not None:
        return found
    clicks = [e for e in chain if isinstance(e, click.ClickException)]
    return clicks[-1] if clicks else None


class _Refusal(NamedTuple):
    error: str
    """The error's class."""
    message: str
    """The error as the command line shows it, from its `Error: ` line on."""


def _shown_refusal(result: click.testing.Result, root: pathlib.Path) -> _Refusal | None:
    error = _raised(result)
    if error is None:
        return None
    return _Refusal(type(error).__qualname__, keep_going_agreement._error(result.stderr, [root]))


def _decided_refusal(root: pathlib.Path, targets: Sequence[str]) -> _Refusal | None:
    """The error ``stage_decisions`` of ``targets`` raises, as the command line would show it;
    None where it decides them."""
    try:
        _decided(root, targets)
    except exceptions.PivotError as error:
        shown = f"Error: {cli_errors.format_pivot_error(error)}"
        return _Refusal(type(error).__qualname__, keep_going_agreement._normal(shown, [root]))
    return None


def _ran(result: click.testing.Result) -> set[str]:
    """Each stage a `--jsonl` run reports completing (``stage_complete``)."""
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    return {event["stage"] for event in events if event["type"] == "stage_complete"}


def _dry_run_decides(root: pathlib.Path, targets: Sequence[str]) -> set[str]:
    """The stages `pivot repro <targets> --dry-run --json` names, which must exit 0."""
    shown = _invoke(root, ["repro", *targets, "--dry-run", "--json"])
    assert shown.exit_code == 0, shown.output
    return set(json.loads(shown.stdout)["stages"])


def _status_decides(root: pathlib.Path, targets: Sequence[str]) -> set[str]:
    """The stages `pivot status <targets> --json` names, which must exit 0."""
    shown = _invoke(root, ["status", *targets, "--json"])
    assert shown.exit_code == 0, shown.output
    return {row["name"] for row in json.loads(shown.stdout)["stages"]}


def _api_decides(root: pathlib.Path, targets: Sequence[str]) -> set[str]:
    """The stages ``stage_decisions`` of ``targets`` names."""
    return {row["stage"] for row in _decided(root, targets)}


# The stages each surface decides for targets, by surface
_DECIDES: dict[str, Callable[[pathlib.Path, Sequence[str]], set[str]]] = {
    "dry_run": _dry_run_decides,
    "status": _status_decides,
    "api": _api_decides,
}

# The command each surface that refuses targets as a command runs, by surface, its targets after
# the first word: `pivot repro --dry-run` in text and JSON, and `pivot status --json`
_REFUSING: dict[str, tuple[str, ...]] = {
    "dry_run_text": ("repro", "--dry-run"),
    "dry_run": ("repro", "--dry-run", "--json"),
    "status": ("status", "--json"),
}

# The surfaces each test can read: ``_DECIDES``, or ``_REFUSING`` and ``stage_decisions``
_EVERY: dict[str, tuple[str, ...]] = {
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form": tuple(_DECIDES),
    "test_each_surface_refuses_a_target_its_run_refuses": (*_REFUSING, "api"),
}

# The part each case of those tests reads in the normal test job, by its node name
_PARTS: dict[str, tuple[str, ...]] = {
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form[qualified_stage]": (
        "dry_run",
    ),
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form[bare_stage]": (
        "status",
    ),
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form"
    + "[partly_qualified_stage]": ("api",),
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form"
    + "[qualified_mapped_stage]": ("status",),
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form"
    + "[bare_mapped_stage]": ("api",),
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form"
    + "[partly_qualified_mapped_stage]": ("dry_run",),
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form"
    + "[qualified_instance]": ("api",),
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form[bare_instance]": (
        "dry_run",
    ),
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form"
    + "[partly_qualified_instance]": ("status",),
    "test_each_surface_decides_the_stages_the_run_decides_for_a_target_form"
    + "[stage_and_instance]": ("dry_run",),
    "test_each_surface_refuses_a_target_its_run_refuses[unknown]": ("dry_run_text",),
    "test_each_surface_refuses_a_target_its_run_refuses[two_stages]": ("dry_run",),
    "test_each_surface_refuses_a_target_its_run_refuses[stage_and_mapped_stage]": ("api",),
    "test_each_surface_refuses_a_target_its_run_refuses[known_and_unknown]": ("status",),
    "test_each_surface_refuses_a_target_its_run_refuses[instance_the_expansion_did_not_add]": (
        "status",
        "api",
    ),
}

# The full grid: each of those cases, reading every surface of its test
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every surface of their test
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The surfaces the case of ``request`` reads: every one its test can read (``_EVERY``) where
    the range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    case = request.node.name
    return _EVERY[case.partition("[")[0]] if case in _SEEDED else _PARTS[case]


_PLAN = "lib/sub/plan"
_CUT = frozenset({_PLAN, "lib/sub/cut@a", "lib/sub/cut@b"})
_CUT_A = frozenset({_PLAN, "lib/sub/cut@a"})

_NAMED = [
    pytest.param(("root/total",), {"root/total"}, id="qualified_stage"),
    pytest.param(("total",), {"root/total"}, id="bare_stage"),
    pytest.param(("sub/part",), {"lib/sub/part"}, id="partly_qualified_stage"),
    pytest.param(("lib/sub/cut",), _CUT, id="qualified_mapped_stage"),
    pytest.param(("cut",), _CUT, id="bare_mapped_stage"),
    pytest.param(("sub/cut",), _CUT, id="partly_qualified_mapped_stage"),
    pytest.param(("lib/sub/cut@a",), _CUT_A, id="qualified_instance"),
    pytest.param(("cut@a",), _CUT_A, id="bare_instance"),
    pytest.param(("sub/cut@a",), _CUT_A, id="partly_qualified_instance"),
    pytest.param(
        ("total", "shard@b"), {"root/total", _PLAN, "lib/sub/shard@b"}, id="stage_and_instance"
    ),
]


@pytest.mark.parametrize(("targets", "names"), _NAMED)
def test_each_surface_decides_the_stages_the_run_decides_for_a_target_form(
    base_project: pathlib.Path,
    tmp_path: pathlib.Path,
    targets: tuple[str, ...],
    names: set[str],
    request: pytest.FixtureRequest,
) -> None:
    """The run of ``targets`` decides ``names``, and so does each surface of its dry run, `pivot
    status` and ``stage_decisions`` that the case reads (``_PARTS``)."""
    root = _copy(base_project, tmp_path)
    decided = {surface: _DECIDES[surface](root, targets) for surface in _surfaces(request)}
    ran = _invoke(root, ["repro", *targets, "--jsonl"])

    assert ran.exit_code == 0, ran.output
    assert _ran(ran) == names, ran.stdout
    assert decided == dict.fromkeys(decided, names), decided


_REFUSED = [
    pytest.param(("nosuch",), "run", id="unknown"),
    pytest.param(("part",), "run", id="two_stages"),
    pytest.param(("shard",), "run", id="stage_and_mapped_stage"),
    pytest.param(("total", "nosuch"), "run", id="known_and_unknown"),
    pytest.param(("cut@zz",), "repro", id="instance_the_expansion_did_not_add"),
]
"""Targets every surface refuses, each with the command whose refusal `pivot status` and
``stage_decisions`` give: `pivot run`, where the `pivot repro` run goes on to read the target as
an output path, else the `pivot repro` run."""


@pytest.mark.parametrize(("targets", "named_by"), _REFUSED)
def test_each_surface_refuses_a_target_its_run_refuses(
    base_project: pathlib.Path,
    tmp_path: pathlib.Path,
    targets: tuple[str, ...],
    named_by: str,
    request: pytest.FixtureRequest,
) -> None:
    """The `pivot repro` run of ``targets`` refuses them before any stage, and its dry run, in
    text and JSON, refuses as it does. `pivot status` and ``stage_decisions`` refuse with the
    error class and message of the run ``named_by`` names, a ``StageNotFoundError`` naming the
    target that names nothing or more than one. The case reads the surfaces of its part
    (``_PARTS``)."""
    surfaces = _surfaces(request)
    root = _copy(base_project, tmp_path)
    shown = {
        surface: _invoke(root, [command, *targets, *options])
        for surface, (command, *options) in _REFUSING.items()
        if surface in surfaces
    }
    decided = _decided_refusal(root, targets) if "api" in surfaces else None
    runs = {
        "run": _invoke(root, ["run", *targets, "--jsonl"]),
        "repro": _invoke(root, ["repro", *targets, "--jsonl"]),
    }

    repro = runs["repro"]
    assert repro.exit_code == 1, repro.output
    assert not _ran(repro), repro.stdout
    refused = _shown_refusal(repro, root)
    assert refused is not None, repro.output
    named = _shown_refusal(runs[named_by], root)
    assert named is not None, runs[named_by].output
    assert named.error == exceptions.StageNotFoundError.__qualname__, named
    assert targets[-1] in named.message, named
    wanted = {"dry_run_text": refused, "dry_run": refused, "status": named}
    assert {surface: _shown_refusal(result, root) for surface, result in shown.items()} == {
        surface: wanted[surface] for surface in shown
    }, {surface: result.output for surface, result in shown.items()}
    assert "api" not in surfaces or decided == named, decided


def test_target_forms_parts_cover_every_surface() -> None:
    """Each case of the tests above has a part (``_PARTS``) of the surfaces its test can read
    (``_EVERY``), never empty, and no part names another case; between them the parts read each
    surface. A range ``PIVOT_DIFFERENTIAL_SEEDS`` names is one of the full grid (``_FULL``)."""
    decides_test = test_each_surface_decides_the_stages_the_run_decides_for_a_target_form.__name__
    refuses_test = test_each_surface_refuses_a_target_its_run_refuses.__name__
    cases = {
        *(f"{decides_test}[{param.id}]" for param in _NAMED),
        *(f"{refuses_test}[{param.id}]" for param in _REFUSED),
    }
    outside = helpers.seeded_range_outside(_FULL)

    assert set(_EVERY) == {decides_test, refuses_test}
    assert set(_PARTS) == cases
    for case, part in _PARTS.items():
        assert part and set(part) <= set(_EVERY[case.partition("[")[0]]), case
    assert {surface for part in _PARTS.values() for surface in part} == {
        surface for every in _EVERY.values() for surface in every
    }
    assert outside is None, outside
