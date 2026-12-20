"""The table of a stage whose step fails after its decision, or whose remote row the run gives
up before any step fails, on every surface
(``test_a_step_that_fails_after_its_decision_ends_alike_on_every_surface``).

Each row is a project (``_INPUTS``) and each column a surface that predicts or reports what a
run decides (``_SURFACES``): `pivot status`, its `--explain`, the dry runs, `pivot.api`'s
``stage_decisions``, the RPC `explain` query, `pivot verify` and `pivot pull --remote-run-cache`.
Each test runs in this process. A project with a remote has one, ``origin``, a fresh bucket on
the in-process moto server: clone A runs it with `pivot repro --push`, which sends each stage's
objects and row there, and clone B, at another path, holds the project alone. A project without
a remote is built once a session, by the installed `pivot`. The surfaces read one copy of an
input's project, and each run takes a copy of its own.

The normal test job reads each input on its part of the surfaces, with its part of the runs
(``_PARTS``): between them the parts read every surface and make every run, and so do the parts
of the regression rows alone (``_REGRESSION_ROWS``). ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0
to N-1 of the full grid (``_FULL``: each input on every surface, with every run) in place of
those inputs' fixed cases, and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; each other input
runs as in the normal test job. A value that is neither fails the run. Every module a test file
imports reads the one variable, so each module takes the part of the range inside its own grid,
and only the coverage test of the module being run fails on a range that is empty or reaches
past its grid.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import json
import os
import re
import shutil
import subprocess
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import anyio
import pytest
import xxhash
import yaml

from pivot import api, cli, discovery, registry, types
from pivot.engine import agent_rpc
from pivot.engine import engine as engine_mod
from pivot.storage import cache
from tests import buckets, conftest, helpers
from tests.cli import keep_going_agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterable, Iterator, Mapping

    import click.testing
    from _pytest.mark import ParameterSet

    from pivot.registry import PipelineLike

# The remote of a project with one
_REMOTE = "origin"
# Where every bucket here holds its run-cache rows (``buckets.s3_bucket``'s ``<bucket>/cache``)
_ROWS_PREFIX = "cache/ac/"

# p/first -> p/second -> p/third over the input in.txt
_CHAIN_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


@stage
def second(first: str) -> str:
    return first + "!"


@stage
def third(second: str) -> str:
    return second * 2


with Pipeline("p") as pipeline:
    third(second(first(pipeline.input("in.txt", t=str))))
"""
_IN_FILES = {"data/raw/in.txt": "hello\n"}

# p/plan writes a directory output; p/pick reads one file of it, and p/cut is mapped over it
_TREE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pick(entry: dict[str, int]) -> dict[str, int]:
    return {"picked": entry["value"]}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    pick(planned["a.yaml"])
    cut(pipeline.map(planned))
"""
_TREE_FILES = {"data/raw/plan.yaml": "a: 1\nb: 2\n"}

# p/split writes a directory output, then a file output (its outputs in that order), and p/use
# reads the file
_SPLIT_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Split(TypedDict):
    tree: Annotated[dict[str, str], directory]
    note: str


@stage
def split(text: str) -> Split:
    return {"tree": {"a.txt": text}, "note": text.upper()}


@stage
def use(note: str) -> str:
    return note + "!"


with Pipeline("p") as pipeline:
    use(split(pipeline.input("in.txt", t=str)).note)
"""

# p/read reads by hash the object its pin names and writes it in capitals, another object, and
# stands in for an object it cannot read, so its run in a clone without that object ends; p/use
# reads p/read's output
_READ_PIPELINE = """\
import pivot
from pivot import Pipeline, exceptions, stage


@stage
def read(pin: str) -> str:
    try:
        return pivot.read_by_hash(pin.strip()).read_text().upper()
    except (OSError, exceptions.PivotError):
        return "unreadable\\n"


@stage
def use(read: str) -> str:
    return read + "!"


with Pipeline("p") as pipeline:
    use(read(pipeline.input("pin.txt", t=str)))
"""
# The object p/read reads, put in the cache by hand, and its content hash
_READ_OBJECT = b"snapshot\n"
_READ_HASH = xxhash.xxh64(_READ_OBJECT).hexdigest()
_READ_FILES = {
    "data/raw/pin.txt": _READ_HASH,
    f".pivot/cache/files/{_READ_HASH[:2]}/{_READ_HASH[2:]}": _READ_OBJECT.decode(),
}


@pytest.fixture
def bucket(moto_services: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> buckets.S3Bucket:
    """A fresh bucket on the in-process moto server (``buckets.reached_s3_bucket``), as the
    remote ``s3://<bucket>/cache``."""
    return buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "step-failure-projects")


def _ok(result: click.testing.Result) -> click.testing.Result:
    assert result.exit_code == 0, result.output
    return result


def _loaded(root: pathlib.Path) -> tuple[PipelineLike, list[str]]:
    """The pipeline of the project at ``root``, discovered as a command discovers it, and its
    stages."""
    pipeline = discovery.discover_pipeline(root)
    assert pipeline is not None
    return pipeline, pipeline.list_stages()


def _pushed_keys(bucket: buckets.S3Bucket) -> dict[str, str]:
    """The 64-hex run key of each row on the remote, by stage, from the bucket's own listing."""
    listed = bucket.client.list_objects_v2(Bucket=bucket.name, Prefix=_ROWS_PREFIX)
    pushed = dict[str, str]()
    for item in listed.get("Contents", []):
        stage, run_key = str(item["Key"]).removeprefix(_ROWS_PREFIX).rsplit("/", 1)
        pushed[stage] = run_key.removesuffix(".json")
    return pushed


# =============================================================================
# The inputs, and the copies of their projects
# =============================================================================


class _Arranged(NamedTuple):
    """A copy of an input's project, arranged."""

    root: pathlib.Path
    named: str | None
    """The path the error of the producer's failing step names; None where none fails."""
    remote: bool
    """Whether the project has a remote, whose rows a command reads with ``--remote-run-cache``."""


class _Project(NamedTuple):
    """What a test of the table makes the copies of its input's project with."""

    runner: click.testing.CliRunner
    tmp_path: pathlib.Path
    monkeypatch: pytest.MonkeyPatch
    url: str
    """The URL of the bucket a project with a remote has as ``origin``."""
    projects: helpers.SharedProjects


# Makes one copy of an input's project, arranged, the working directory while it is open
type _Copy = Callable[[], contextlib.AbstractContextManager[_Arranged]]


@contextlib.contextmanager
def _edited_copy(
    fault: Callable[[pathlib.Path, pytest.MonkeyPatch], str], project: _Project
) -> Iterator[_Arranged]:
    """A copy of ``helpers.edited_producer``'s project (built once a session,
    ``helpers.edited_producer_installed``), with no remote, under ``fault``, which makes the
    restore of p/make's locked output fail after its decision."""
    with conftest.isolated_pivot_dir(project.runner, project.tmp_path) as root:
        project.projects.isolated_project(
            "edited-producer", helpers.edited_producer_installed, root
        )
        yield _Arranged(root, fault(root, project.monkeypatch), remote=False)


def _edited_producer(
    fault: Callable[[pathlib.Path, pytest.MonkeyPatch], str], project: _Project
) -> _Copy:
    """How to make a copy of ``helpers.edited_producer``'s project under ``fault``."""
    return functools.partial(_edited_copy, fault, project)


@contextlib.contextmanager
def _clone(project: _Project, pipeline: str, files: Mapping[str, str]) -> Iterator[pathlib.Path]:
    """A clone of the project of ``pipeline`` with ``files``, whose one remote is the bucket, at
    a path of its own, with no retry of a failed request."""
    with conftest.isolated_pivot_dir(project.runner, project.tmp_path) as root:
        (root / "pipeline.py").write_text(pipeline)
        for relpath, text in files.items():
            (root / relpath).parent.mkdir(parents=True, exist_ok=True)
            (root / relpath).write_text(text)
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {_REMOTE: project.url}, "remote": {"retries": 0}})
        )
        yield root


# Arranges clone B, given clone A, clone B and the test's monkeypatch: the path the error of the
# producer's failing step names, or None where no step fails
type _CloneFault = Callable[[pathlib.Path, pathlib.Path, pytest.MonkeyPatch], str | None]


@contextlib.contextmanager
def _clone_b(
    pipeline: str,
    files: Mapping[str, str],
    fault: _CloneFault,
    project: _Project,
    clone_a: pathlib.Path,
) -> Iterator[_Arranged]:
    """Clone B of ``pipeline`` with ``files``, after clone A pushed it, under ``fault``."""
    with _clone(project, pipeline, files) as root:
        yield _Arranged(root, fault(clone_a, root, project.monkeypatch), remote=True)


def _remote_clone(
    pipeline: str, files: Mapping[str, str], fault: _CloneFault, project: _Project
) -> _Copy:
    """Clone A of ``pipeline`` with ``files``, which runs it with `pivot repro --push`, and how
    to make a clone B under ``fault``."""
    with _clone(project, pipeline, files) as clone_a:
        _ok(project.runner.invoke(cli.cli, ["repro", "--push"]))
    return functools.partial(_clone_b, pipeline, files, fault, project, clone_a)


def _copy_cache(clone_a: pathlib.Path, root: pathlib.Path) -> None:
    """Give the clone at ``root`` every object, and every listing, of clone A's cache."""
    shutil.copytree(clone_a / ".pivot" / "cache", root / ".pivot" / "cache", dirs_exist_ok=True)


def _read_only_output(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Make p/first's output directory a read-only mount, so the restore of its row raises
    EROFS: the run downloads the row's objects first, which clone B's cache lacks. The path the
    error names."""
    del clone_a
    output_dir = root / "data" / "p"
    output_dir.mkdir(parents=True)
    helpers.mount_read_only(monkeypatch, output_dir)
    return str(output_dir / "first.txt")


def _read_only_output_with_cached_objects(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    """``_read_only_output``, with clone A's cache in clone B, so the restore downloads nothing."""
    _copy_cache(clone_a, root)
    return _read_only_output(clone_a, root, monkeypatch)


def _unrecorded_empty_directory(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Give clone B clone A's cache, and p/plan's output as clone A's run wrote it with an empty
    directory the row's listing does not record, which a restore of the row would delete: the
    run's restore refuses the row, so the run forgets it and decides again, and no step fails."""
    del monkeypatch
    _copy_cache(clone_a, root)
    output = root / "data" / "p" / "plan"
    shutil.copytree(clone_a / "data" / "p" / "plan", output)
    (output / "unrecorded").mkdir()


def _unrecorded_empty_directory_then_read_only_output(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Give clone B clone A's cache, p/split's directory output as clone A's run wrote it with an
    empty directory the row's listing does not record, and its file output's directory as a
    read-only mount: the run's restore refuses the row at the directory, the first output, and
    forgets it before it meets the mount, so no step fails."""
    _copy_cache(clone_a, root)
    tree = root / "data" / "p" / "split" / "tree"
    shutil.copytree(clone_a / tree.relative_to(root), tree)
    (tree / "unrecorded").mkdir()
    helpers.mount_read_only(monkeypatch, tree.parent)


def _read_object_held_by_a_directory(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Put a directory where clone B's cache would hold the object p/read's row read, which the
    remote index does not record: the run's download of the row's objects keeps what stands at
    that path, so the run finds the read unavailable, forgets the row and runs p/read, and no
    step fails."""
    del clone_a, monkeypatch
    held = cache.get_cache_path(root / ".pivot" / "cache" / "files", _READ_HASH)
    held.unlink()
    helpers.occupy(held, "directory")


def _readlink_failing(
    real: Callable[..., str | bytes],
    link: str,
    path: str | os.PathLike[str],
    *,
    dir_fd: int | None = None,
) -> str | bytes:
    """``real``'s ``os.readlink``, failing with EIO for ``link``, a link Pivot then cannot
    classify."""
    if dir_fd is None and os.path.abspath(path) == link:
        raise OSError(errno.EIO, os.strerror(errno.EIO), os.fspath(path))
    return real(path, dir_fd=dir_fd)


def _unclassifiable_link(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Put in p/plan's output directory a link Pivot cannot classify (its read fails with EIO),
    so the restore of the row raises ``UnreadableLinkError``. The link's path."""
    del clone_a
    output = root / "data" / "p" / "plan"
    output.mkdir(parents=True)
    link = output / "a.yaml"
    link.symlink_to(root / "data" / "raw" / "plan.yaml")
    monkeypatch.setattr(
        os, "readlink", functools.partial(_readlink_failing, os.readlink, str(link))
    )
    return str(link)


def _directory_of_another_user(
    mode: int, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Make p/make's output directory in ``helpers.edited_producer``'s project at ``root`` one
    of mode ``mode`` that another user owns (``helpers.owned_by_another_user``): the restore of
    p/make's locked output replaces the edited file there, which this user cannot do, nor make
    the directory writable. The path the error names: that directory."""
    helpers.owned_by_another_user(monkeypatch, root / "data" / "p", mode)
    return str(root / "data" / "p")


def _hardlink_to_an_executable_object(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Check out by hard link alone (``cache.checkout_mode: [hardlink]``) in
    ``helpers.edited_producer``'s project at ``root``, and make the cache object of p/make's
    locked output executable (``helpers.locked_object``), which its lock records not executable:
    the restore can neither link the output to that object nor copy it. The path the error
    names."""
    del monkeypatch
    helpers.locked_object(root).chmod(0o555)
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"cache": {"checkout_mode": ["hardlink"]}})
    )
    return str(root / "data" / "p" / "make.txt")


def _output_directory_linked_to_nothing(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Put a symlink to nothing in place of p/make's output directory in
    ``helpers.edited_producer``'s project at ``root``: the restore of p/make's locked output
    cannot make that directory. The path the error names."""
    del monkeypatch
    output_dir = root / "data" / "p"
    shutil.rmtree(output_dir)
    output_dir.symlink_to(root / "data" / "nowhere")
    return str(output_dir)


class _Command(NamedTuple):
    """A command of the table, as a project runs it."""

    argv: tuple[str, ...]
    rows: bool
    """Whether it reads the remote's rows: given ``--remote-run-cache`` in a project with a
    remote. `pivot run`, `verify` and the RPC `explain` read none."""
    targets: bool = False
    """Whether it names each stage (no mapped stage) as a target, as `pivot run` takes them."""


_KEPT_GOING = _Command(("repro", "--all", "--keep-going", "--jsonl"), rows=True)
_REPRO = _Command(("repro", "--jsonl"), rows=True)
_RUN = _Command(("run", "--jsonl"), rows=False, targets=True)
# The runs of every input, each on its own copy of the project
_RUNS = (_KEPT_GOING, _REPRO, _RUN)


class _Producer(NamedTuple):
    """What the run decides for the producer of an input: its outcome and source, and whether
    its step then fails with the input's error."""

    outcome: str
    source: str | None
    fails: bool


class _Input(NamedTuple):
    """A row of the table: a project and what the run decides there."""

    arrange: Callable[[_Project], _Copy]
    """Makes what every copy of the project shares, and returns how to make one copy."""
    producer: str
    waiting: Mapping[str, tuple[str, ...]]
    """Each stage and mapped stage below the producer, with the stages it waits on."""
    mapped: tuple[str, ...]
    """The mapped stages among ``waiting``."""
    with_rows: _Producer
    """The producer's decision where the command reads the remote's rows."""
    without_rows: _Producer
    """The producer's decision where the command reads none."""


# Restored from its lock, whose restore fails after the decision
_RESTORE_FAILS = _Producer("restore", "local", fails=True)
# Restored from the remote's row, whose restore fails after the decision
_ROW_FAILS = _Producer("run_cache", "remote", fails=True)
# Run: no lock, no local row, and no row read or kept
_RAN = _Producer("run", None, fails=False)

_MAKE_USE_WAITING = {"p/use": ("p/make",)}
_CHAIN_WAITING = {"p/second": ("p/first",), "p/third": ("p/second",)}
_TREE_WAITING = {"p/pick": ("p/plan",), "p/cut": ("p/plan",)}
_SKIP_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")


def _edited_input(fault: Callable[[pathlib.Path, pytest.MonkeyPatch], str]) -> _Input:
    """The row of ``helpers.edited_producer``'s project under ``fault``: p/make is decided
    ``restore`` and its restore fails after the decision."""
    return _Input(
        functools.partial(_edited_producer, fault),
        "p/make",
        _MAKE_USE_WAITING,
        (),
        _RESTORE_FAILS,
        _RESTORE_FAILS,
    )


# Each input: a matching lock whose restore fails after its decision (each fault of
# ``helpers.RESTORE_FAULTS``, an edited output in a directory another user owns, an executable
# object only a hard link may check out, and an output directory replaced by a symlink to
# nothing); a remote row whose restore fails after its decision (a read-only output directory,
# with or without the row's objects cached, and a link Pivot cannot classify); and a remote
# row the run gives up before any step fails (an empty directory its listing does not record,
# alone or before a read-only output, and a read object the download cannot put in the cache)
_INPUTS = [
    *(
        pytest.param(
            _edited_input(cast("Callable[[pathlib.Path, pytest.MonkeyPatch], str]", fault)),
            id=param.id,
            marks=param.marks,
        )
        for param in helpers.RESTORE_FAULTS
        for (fault,) in [param.values]
    ),
    pytest.param(
        _edited_input(functools.partial(_directory_of_another_user, 0o755)),
        id="another-users-directory-owner-bit-set",
        marks=_SKIP_ROOT,
    ),
    pytest.param(
        _edited_input(functools.partial(_directory_of_another_user, 0o555)),
        id="another-users-directory-owner-bit-clear",
        marks=_SKIP_ROOT,
    ),
    pytest.param(
        _edited_input(_hardlink_to_an_executable_object), id="hardlink-to-an-executable-object"
    ),
    pytest.param(
        _edited_input(_output_directory_linked_to_nothing),
        id="output-directory-linked-to-nothing",
    ),
    pytest.param(
        _Input(
            functools.partial(_remote_clone, _CHAIN_PIPELINE, _IN_FILES, _read_only_output),
            "p/first",
            _CHAIN_WAITING,
            (),
            _ROW_FAILS,
            _RAN,
        ),
        id="remote-row-read-only-output",
    ),
    pytest.param(
        _Input(
            functools.partial(
                _remote_clone, _CHAIN_PIPELINE, _IN_FILES, _read_only_output_with_cached_objects
            ),
            "p/first",
            _CHAIN_WAITING,
            (),
            _ROW_FAILS,
            _RAN,
        ),
        id="remote-row-read-only-output-objects-cached",
    ),
    pytest.param(
        _Input(
            functools.partial(_remote_clone, _TREE_PIPELINE, _TREE_FILES, _unclassifiable_link),
            "p/plan",
            _TREE_WAITING,
            ("p/cut",),
            _ROW_FAILS,
            _RAN,
        ),
        id="remote-row-unclassifiable-link",
    ),
    pytest.param(
        _Input(
            functools.partial(
                _remote_clone, _TREE_PIPELINE, _TREE_FILES, _unrecorded_empty_directory
            ),
            "p/plan",
            _TREE_WAITING,
            ("p/cut",),
            _RAN,
            _RAN,
        ),
        id="remote-row-unrecorded-empty-directory",
    ),
    pytest.param(
        _Input(
            functools.partial(
                _remote_clone,
                _SPLIT_PIPELINE,
                _IN_FILES,
                _unrecorded_empty_directory_then_read_only_output,
            ),
            "p/split",
            {"p/use": ("p/split",)},
            (),
            _RAN,
            _RAN,
        ),
        id="remote-row-unrecorded-empty-directory-then-read-only-output",
    ),
    pytest.param(
        _Input(
            functools.partial(
                _remote_clone, _READ_PIPELINE, _READ_FILES, _read_object_held_by_a_directory
            ),
            "p/read",
            {"p/use": ("p/read",)},
            (),
            _RAN,
            _RAN,
        ),
        id="remote-row-read-object-held-by-a-directory",
    ),
]


# =============================================================================
# The surfaces
# =============================================================================


# What a surface does not show of a stage
_UNSHOWN: Any = ...


class _Said(NamedTuple):
    """What one surface says of one stage, ``_UNSHOWN`` for what it does not show."""

    outcome: object = _UNSHOWN
    run_key: object = _UNSHOWN
    source: object = _UNSHOWN
    reason: object = _UNSHOWN
    current: object = _UNSHOWN
    """Whether it counts the stage as current: cached, not stale and not failed."""
    waits_on: object = _UNSHOWN


class _Asked(NamedTuple):
    """What a surface is asked in one project of the table."""

    runner: click.testing.CliRunner
    pipeline: PipelineLike
    remote: bool
    stages: tuple[str, ...]
    """Each stage, but the mapped stages, in the order a run takes them."""
    mapped: tuple[str, ...]

    def argv(self, command: _Command) -> list[str]:
        """``command`` as this project runs it."""
        flag = ["--remote-run-cache"] if command.rows and self.remote else []
        return [*command.argv, *flag, *(self.stages if command.targets else ())]


class _Shown(NamedTuple):
    """What one surface showed: what it says of each stage it names, its counts, the result of
    its command, and each way it departs from itself."""

    stages: dict[str, _Said]
    counts: dict[str, int] | None = None
    result: click.testing.Result | None = None
    departures: tuple[str, ...] = ()


def _invoked(asked: _Asked, command: _Command, exit_code: int = 0) -> click.testing.Result:
    result = asked.runner.invoke(cli.cli, asked.argv(command))
    assert result.exit_code == exit_code, (command, result.output)
    return result


def _source(row: Mapping[str, Any], command: _Command, asked: _Asked) -> object:
    """The source a JSON row names, which a command shows only with ``--remote-run-cache``."""
    if not (command.rows and asked.remote):
        return _UNSHOWN
    return row["source"] if "source" in row else None


def _decided_surface(asked: _Asked) -> _Shown:
    """``pivot.api.stage_decisions``, reading the remote's rows where the project has one."""
    rows = api.stage_decisions(asked.pipeline, remote_run_cache=asked.remote)
    stages = {
        row["stage"]: _Said(
            row["outcome"], row["run_key"], row["source"], row["reason"], waits_on=row["waits_on"]
        )
        for row in rows
    }
    return _Shown(stages)


def _status_json_surface(asked: _Asked, explain: tuple[str, ...] = ()) -> _Shown:
    """`pivot status --json`, or with ``explain`` its `--explain --json`: a mapped stage not yet
    expanded names no stage in ``upstream_stale``. Under ``--explain`` each row's ``will_run``
    says the stage is not current where its ``status`` does."""
    command = _Command(("status", "--json", *explain), rows=True)
    stages = dict[str, _Said]()
    departures = list[str]()
    for row in json.loads(_invoked(asked, command).stdout)["stages"]:
        current = row["status"] == "cached"
        if "will_run" in row and row["will_run"] is current:
            departures.append(f"{row['name']}'s will_run {row['will_run']} beside {row['status']}")
        stages[row["name"]] = _Said(
            row["outcome"],
            row["run_key"],
            _source(row, command, asked),
            row["reason"],
            current,
            _UNSHOWN if row["status"] == "not_expanded" else row["upstream_stale"],
        )
    return _Shown(stages, departures=tuple(departures))


def _status_text_surface(asked: _Asked) -> _Shown:
    """`pivot status`'s Pipeline Status section: each stage's icon (the check mark of a cached
    stage) and reason, its counts, and how many stages its note names in the remote run cache."""
    section = helpers.pipeline_section(_invoked(asked, _Command(("status",), rows=True)).stdout)
    stages = {
        name: _Said(reason=line.reason, current=line.icon == "\u2713")
        for name, line in section.stages.items()
    }
    hits = [re.match(r"\s*\u21e3 (\d+) ", note) for note in section.notes]
    in_remote = sum(int(hit[1]) for hit in hits if hit is not None)
    return _Shown(stages, {**section.counts, "in the remote run cache": in_remote})


def _explain_text_surface(asked: _Asked, command: _Command) -> _Shown:
    """``command`` with ``--explain``: each stage's outcome, by its Status label
    (``helpers.EXPLAINED_OUTCOMES``; an unknown label as itself), its run key and reason, and
    its summary."""
    result = _invoked(asked, command._replace(argv=(*command.argv, "--explain")))
    stages = {
        name: _Said(
            helpers.EXPLAINED_OUTCOMES.get(block["Status"], block["Status"]),
            block["Run key"] if "Run key" in block else None,
            reason=block["Reason"],
        )
        for name, block in helpers.explained_stages(result.stderr).items()
    }
    return _Shown(stages, helpers.explain_summary(result.stderr))


def _dry_run_surface(asked: _Asked, command: _Command) -> _Shown:
    """The JSON document of ``command``, a dry run."""
    result = _invoked(asked, command)
    stages = {
        name: _Said(
            row["outcome"],
            row["run_key"],
            _source(row, command, asked),
            row["reason"],
            not row["would_run"],
        )
        for name, row in json.loads(result.stdout)["stages"].items()
    }
    return _Shown(stages, result=result)


# A stage's line of a dry run's text: its name, its word, and its reason in parentheses
_DRY_RUN_LINE = re.compile(r"  (?P<name>\S+): (?P<word>would [a-z ]+?) \((?P<reason>.*)\)")


def _dry_run_text_surface(asked: _Asked, command: _Command) -> _Shown:
    """``command``, a dry run, in text: each stage's word, which stands for its outcome
    (``_Surface.words``), and its reason."""
    lines = _invoked(asked, command).stdout.splitlines()
    shown = (_DRY_RUN_LINE.fullmatch(line) for line in lines[lines.index("Would run:") + 1 :])
    stages = {
        found["name"]: _Said(found["word"], reason=found["reason"])
        for found in shown
        if found is not None
    }
    return _Shown(stages)


async def _rpc_explained(
    pipeline: PipelineLike, stages: Iterable[str]
) -> dict[str, types.StageExplanation]:
    """Each of ``stages`` as the RPC `explain` query of a session serving ``pipeline`` answers
    it, in this process, by stage."""
    async with engine_mod.Engine(pipeline=pipeline) as served:
        handler = agent_rpc.AgentRpcHandler(engine=served)
        return {
            stage: cast(
                "types.StageExplanation", await handler.handle_query("explain", {"stage": stage})
            )
            for stage in stages
        }


def _rpc_surface(asked: _Asked) -> _Shown:
    """The RPC `explain` answer of each stage, each mapped stage and its instance of key a. The
    serving session reads no remote row and names no source."""
    names = (*asked.stages, *asked.mapped, *(f"{name}@a" for name in asked.mapped))
    answered = anyio.run(_rpc_explained, asked.pipeline, names)
    stages = {
        name: _Said(
            answer["outcome"] if "outcome" in answer else None,
            answer["run_key"] if "run_key" in answer else None,
            _UNSHOWN,
            answer["reason"],
            not answer["will_run"],
            answer["waits_on"] if "waits_on" in answer else None,
        )
        for name, answer in answered.items()
    }
    return _Shown(stages)


def _verify_surface(asked: _Asked) -> _Shown:
    """`pivot verify --json`, which fails: whether it passes each stage, and its reason."""
    verified = json.loads(_invoked(asked, _Command(("verify", "--json"), rows=False), 1).stdout)
    stages = {
        row["name"]: _Said(reason=row["reason"], current=row["status"] == "passed")
        for row in verified["stages"]
    }
    return _Shown(stages, {"passed": int(verified["passed"])})


def _pull_surface(asked: _Asked) -> _Shown:
    """`pivot pull --remote-run-cache`: the counts of its row line, and why it fetches no row of
    each stage it names."""
    lines = _invoked(asked, _Command(("pull",), rows=True)).stdout.splitlines()
    (counted,) = [line for line in lines if line.startswith("Run-cache rows from ")]
    counts = {label: int(number) for number, label in re.findall(r"(\d+) ([a-z ]+)", counted)}
    named = (re.fullmatch(r"  (\S+): (.*)", line) for line in lines)
    stages = {found[1]: _Said(reason=found[2]) for found in named if found is not None}
    return _Shown(stages, counts)


class _Surface(NamedTuple):
    """A surface of the table: how it is read, whether it reads the remote's rows, which stages
    it names (``"stages"``, ``"mapped"``, ``"instances"``), its counts for an input where the
    producer is decided as given, and whether it shows a stage's outcome as a dry run's word
    (``_shown_outcome``)."""

    read: Callable[[_Asked], _Shown]
    rows: bool
    names: tuple[str, ...]
    counts: Callable[[_Input, _Producer], dict[str, int]] | None = None
    remote_only: bool = False
    words: bool = False


def _plain(case: _Input) -> list[str]:
    """The stages of ``case``'s project, no mapped stage among them, in the order a run takes
    them."""
    return [case.producer, *(name for name in case.waiting if name not in case.mapped)]


def _status_counts(case: _Input, decided: _Producer) -> dict[str, int]:
    """`pivot status`'s counts in ``case``'s project: no stage is current, and the remote run
    cache resolves none."""
    stages = len(_plain(case))
    return {"stages": stages, "cached": 0, "stale": stages, "in the remote run cache": 0}


def _summary(case: _Input, decided: _Producer) -> dict[str, int]:
    """An explanations' summary in ``case``'s project, the producer decided ``decided``: every
    stage will run, and each mapped stage is one the run blocks where the producer's step fails
    (``cli.status.BLOCKED_ROW``), else not yet expanded."""
    shown = {"will run": len(_plain(case)), "unchanged": 0}
    if not case.mapped:
        return shown
    return shown | {("will be blocked" if decided.fails else "not yet expanded"): len(case.mapped)}


def _run_summary(case: _Input, decided: _Producer) -> dict[str, int]:
    """`pivot run --explain`'s summary in ``case``'s project, which names no mapped stage."""
    return {"will run": len(_plain(case)), "unchanged": 0}


def _verify_counts(case: _Input, decided: _Producer) -> dict[str, int]:
    """`pivot verify` passes no project of the table: none of its stages is current."""
    return {"passed": 0}


def _pull_counts(case: _Input, decided: _Producer) -> dict[str, int]:
    """`pivot pull --remote-run-cache` fetches no row: each stage has no lock and none it can
    fetch."""
    return {"fetched": 0, "without a row": len(_plain(case)), "failed": 0}


_EVERY = ("stages", "mapped")
_LEFT_OUT = _Command((*helpers.DRY_RUN_KEEP_GOING,), rows=True)


_SURFACES = {
    "stage_decisions": _Surface(_decided_surface, True, _EVERY),
    "status --json": _Surface(_status_json_surface, True, _EVERY),
    "status --explain --json": _Surface(
        functools.partial(_status_json_surface, explain=("--explain",)), True, _EVERY
    ),
    "status": _Surface(_status_text_surface, True, _EVERY, _status_counts),
    "status --explain": _Surface(
        functools.partial(_explain_text_surface, command=_Command(("status",), rows=True)),
        True,
        _EVERY,
        _summary,
    ),
    "repro --explain": _Surface(
        functools.partial(_explain_text_surface, command=_Command(("repro",), rows=True)),
        True,
        _EVERY,
        _summary,
    ),
    "run --explain": _Surface(
        functools.partial(
            _explain_text_surface, command=_Command(("run",), rows=False, targets=True)
        ),
        False,
        ("stages",),
        _run_summary,
    ),
    "repro --dry-run --json": _Surface(
        functools.partial(
            _dry_run_surface, command=_Command(("repro", "--dry-run", "--json"), rows=True)
        ),
        True,
        _EVERY,
    ),
    "run --dry-run --json": _Surface(
        functools.partial(
            _dry_run_surface,
            command=_Command(("run", "--dry-run", "--json"), rows=False, targets=True),
        ),
        False,
        ("stages",),
    ),
    "repro --dry-run": _Surface(
        functools.partial(
            _dry_run_text_surface, command=_Command(("repro", "--dry-run"), rows=True)
        ),
        True,
        _EVERY,
        words=True,
    ),
    "run --dry-run": _Surface(
        functools.partial(
            _dry_run_text_surface, command=_Command(("run", "--dry-run"), rows=False, targets=True)
        ),
        False,
        ("stages",),
        words=True,
    ),
    "the leave-out dry run": _Surface(
        functools.partial(_dry_run_surface, command=_LEFT_OUT), True, _EVERY
    ),
    "the RPC explain": _Surface(_rpc_surface, False, ("stages", "mapped", "instances")),
    "verify": _Surface(_verify_surface, False, _EVERY, _verify_counts),
    "pull --remote-run-cache": _Surface(
        _pull_surface, True, ("stages",), _pull_counts, remote_only=True
    ),
}


def _read_surfaces(asked: _Asked, labels: Iterable[str]) -> dict[str, _Shown]:
    """What each surface of ``labels`` shows in ``asked``'s project, but the pull in a project
    with no remote."""
    return {
        label: _SURFACES[label].read(asked)
        for label in labels
        if asked.remote or not _SURFACES[label].remote_only
    }


# =============================================================================
# What each surface and each run departs from
# =============================================================================


class _Ran(NamedTuple):
    """A run of the table, on its own copy of the project."""

    command: _Command
    arranged: _Arranged
    result: click.testing.Result

    def reads_rows(self) -> bool:
        """Whether this run reads the remote's rows."""
        return self.command.rows and self.arranged.remote

    def made(self, producer: str) -> dict[str, object]:
        """The `stage_complete` event of ``producer``, empty where the run reports none."""
        completed = helpers.completed_stages(self.result.stdout)
        return completed[producer] if producer in completed else {}


def _named(case: _Input, names: tuple[str, ...]) -> list[str]:
    """The stages a surface that names ``names`` names in ``case``'s project."""
    found = list[str]()
    for kind in names:
        match kind:
            case "stages":
                found += _plain(case)
            case "mapped":
                found += case.mapped
            case _:
                found += [f"{name}@a" for name in case.mapped]
    return found


def _expected(case: _Input, name: str, decided: _Producer, run_key: str) -> tuple[_Said, list[str]]:
    """What every surface says of stage ``name`` (an instance as its mapped stage), where the
    producer is decided ``decided`` at ``run_key``, but its reason; and the stages a stage below
    the producer waits on, which its reason names."""
    stage = registry.template_of(name, case.mapped) or name
    if stage == case.producer:
        return _Said(decided.outcome, run_key, decided.source, current=False, waits_on=[]), []
    waits_on = list(case.waiting[stage])
    return _Said("waits", None, None, current=False, waits_on=waits_on), waits_on


def _shown_outcome(case: _Input, name: str, outcome: object, decided: _Producer) -> object:
    """``outcome``, stage ``name``'s, as a dry run's text shows it: a mapped stage not yet
    expanded is one the run blocks where the producer, decided ``decided``, fails its step, else
    one it expands (``cli.status.DRY_RUN_SHOWN``), and every other stage takes its outcome's word
    (``helpers.DRY_RUN_WORDS``)."""
    if name not in case.mapped:
        return helpers.DRY_RUN_WORDS[str(outcome)]
    return "would be blocked" if decided.fails else "would expand"


def _surface_departures(  # noqa: PLR0913 - the surface beside what its run gives
    case: _Input,
    label: str,
    shown: _Shown,
    run: _Ran,
    run_key: str,
    roots: tuple[pathlib.Path, ...],
) -> list[str]:
    """Each way surface ``label``'s ``shown`` departs from the row ``case`` gives it and from
    ``run``, the run that reads the remote's rows as the surface does: the producer's reason is
    that run's, whole, each copy's root read alike (``keep_going_agreement._normal``)."""
    surface = _SURFACES[label]
    decided = case.with_rows if run.reads_rows() else case.without_rows
    names = _named(case, surface.names)
    found = [f"{label}: {departure}" for departure in shown.departures]
    if sorted(shown.stages) != sorted(names):
        found.append(f"{label} names {sorted(shown.stages)}, not {sorted(names)}")
    if surface.counts is not None and shown.counts != surface.counts(case, decided):
        found.append(f"{label} counts {shown.counts}, not {surface.counts(case, decided)}")
    reason = keep_going_agreement._normal(str(run.made(case.producer).get("reason")), roots)
    for name in names:
        said = shown.stages.get(name)
        if said is None:
            continue
        expected, waited = _expected(case, name, decided, run_key)
        if surface.words:
            shown_outcome = _shown_outcome(case, name, expected.outcome, decided)
            expected = expected._replace(outcome=shown_outcome)
        for field in _Said._fields:
            value = getattr(said, field)
            if field != "reason" and value is not _UNSHOWN and value != getattr(expected, field):
                found.append(
                    f"{label}: {name}'s {field} is {value!r}, not {getattr(expected, field)!r}"
                )
        if said.reason is _UNSHOWN:
            continue
        said_reason = keep_going_agreement._normal(str(said.reason), roots)
        if name == case.producer and said_reason != reason:
            found.append(f"{label}: {name}'s reason is {said_reason!r}, not the run's {reason!r}")
        found += [
            f"{label}: {name}'s reason names no {each}: {said_reason!r}"
            for each in waited
            if each not in said_reason
        ]
    return found


def _run_departures(case: _Input, run: _Ran, run_key: str) -> list[str]:
    """Each way ``run`` departs from the row ``case`` gives it: it ends the producer as decided
    at ``run_key``, failing it with the error where its step fails, and blocks each stage below
    it there, else blocks none."""
    decided = case.with_rows if run.reads_rows() else case.without_rows
    completed = helpers.completed_stages(run.result.stdout)
    label = " ".join(run.command.argv)
    made = run.made(case.producer)
    ended = {field: made[field] if field in made else None for field in ("status", "outcome")}
    expected = {"status": "failed" if decided.fails else "ran", "outcome": decided.outcome}
    found = [f"{label}: {case.producer} ends {ended}, not {expected}"] if ended != expected else []
    if "run_key" not in made or made["run_key"] != run_key:
        found.append(f"{label}: {case.producer}'s run key is not {run_key}: {made}")
    named = run.arranged.named
    if decided.fails and str(named) not in str(made["reason"] if "reason" in made else ""):
        found.append(f"{label}: {case.producer}'s reason names no {named}: {made}")
    if run.result.exit_code != int(decided.fails):
        found.append(f"{label} exits {run.result.exit_code}\n{run.result.output}")
    for name in case.waiting:
        event = completed[name] if name in completed else None
        blocked = event is not None and event["status"] == "blocked" and "outcome" not in event
        if decided.fails and not blocked:
            found.append(f"{label} does not block {name}: {event}")
        if not decided.fails and event is not None and event["status"] == "blocked":
            found.append(f"{label} blocks {name}: {event}")
    return found


def _completed(
    argv: Iterable[str], result: click.testing.Result
) -> subprocess.CompletedProcess[str]:
    """``result`` of ``argv``, a command run in this process, as the installed `pivot`'s."""
    return subprocess.CompletedProcess(list(argv), result.exit_code, result.stdout, result.stderr)


def _key_departures(
    asked: _Asked, bucket: buckets.S3Bucket, producer: str, run_key: str
) -> list[str]:
    """In a project with a remote, ``producer``'s ``run_key`` is the key of its row there."""
    if not asked.remote:
        return []
    pushed = _pushed_keys(bucket)[producer]
    return [] if pushed == run_key else [f"the run key {run_key} is not the remote's {pushed}"]


type _Values = tuple[_Input, tuple[str, ...], tuple[_Command, ...]]
"""A case's values: its input, the surfaces read in its project, and the runs made of it."""

_FULL = [
    pytest.param(param.values[0], tuple(_SURFACES), _RUNS, id=param.id, marks=param.marks)
    for param in _INPUTS
]
"""Each input on every surface, with every run."""

_REGRESSION_ROWS = frozenset(
    {
        "unreadable-object",
        "read-only-mount",
        "remote-row-read-only-output",
        "remote-row-read-only-output-objects-cached",
        "remote-row-unclassifiable-link",
        "remote-row-unrecorded-empty-directory",
    }
)
"""The inputs written to catch a fixed defect: a matching lock whose restore fails after its
decision, and a remote row whose restore fails after its decision or that the run gives up
before any step fails. Every surface runs the one decision, so each still fails on its part;
between them their parts read every surface and make every run."""

_PARTS: dict[str, tuple[tuple[str, ...], tuple[_Command, ...]]] = {
    "unreadable-object": (("run --explain", "run --dry-run", "verify"), (_KEPT_GOING, _RUN)),
    "read-only-mount": (("run --dry-run --json", "the RPC explain"), (_KEPT_GOING, _RUN)),
    "remote-row-read-only-output": (
        ("stage_decisions", "status --json", "pull --remote-run-cache"),
        (_KEPT_GOING, _REPRO),
    ),
    "remote-row-read-only-output-objects-cached": (
        ("status --explain --json", "repro --explain"),
        (_KEPT_GOING,),
    ),
    "remote-row-unclassifiable-link": (("status", "repro --dry-run --json"), (_KEPT_GOING,)),
    "remote-row-unrecorded-empty-directory": (
        ("status --explain", "repro --dry-run", "pull --remote-run-cache"),
        (_KEPT_GOING,),
    ),
    "another-users-directory-owner-bit-set": (
        ("stage_decisions", "status", "run --explain", "the RPC explain"),
        _RUNS,
    ),
    "another-users-directory-owner-bit-clear": (
        ("status --json", "repro --explain", "run --dry-run --json"),
        _RUNS,
    ),
    "hardlink-to-an-executable-object": (
        ("status --explain --json", "repro --dry-run --json", "run --dry-run"),
        _RUNS,
    ),
    "output-directory-linked-to-nothing": (
        ("status --explain", "repro --dry-run", "verify"),
        _RUNS,
    ),
    "remote-row-unrecorded-empty-directory-then-read-only-output": (
        (
            "stage_decisions",
            "status --explain --json",
            "status --explain",
            "repro --dry-run",
            "pull --remote-run-cache",
        ),
        (_KEPT_GOING,),
    ),
    "remote-row-read-object-held-by-a-directory": (
        ("status --json", "status", "repro --explain", "repro --dry-run --json"),
        (_KEPT_GOING,),
    ),
}
"""The surfaces the normal test job reads each input on, beside the leave-out dry run, and its
runs. A remote row meets its fault only on a surface that reads the remote's rows, so the parts
of the remote rows hold only such surfaces and are run with the keep-going run, and the
surfaces that read no row are the local inputs', run with `pivot run` beside it."""


def _fixed(param: ParameterSet) -> ParameterSet:
    """``param``, a case of the full grid, as the normal test job runs it: on its part
    (``_PARTS``), with the leave-out dry run."""
    surfaces, commands = _PARTS[str(param.id)]
    return pytest.param(
        param.values[0],
        (*surfaces, "the leave-out dry run"),
        commands,
        id=param.id,
        marks=param.marks,
    )


def _cases() -> list[ParameterSet]:
    """Each case of the full grid in the range ``PIVOT_DIFFERENTIAL_SEEDS`` names, and each other
    input as the normal test job runs it (``_fixed``)."""
    seeded = helpers.seeded_cases(_FULL, [])
    return [param if param in seeded else _fixed(param) for param in _FULL]


@pytest.mark.parametrize(("case", "surfaces", "commands"), _cases())
def test_a_step_that_fails_after_its_decision_ends_alike_on_every_surface(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    bucket: buckets.S3Bucket,
    projects: helpers.SharedProjects,
    case: _Input,
    surfaces: tuple[str, ...],
    commands: tuple[_Command, ...],
) -> None:
    """The table of a step that fails after its decision: an input (``_INPUTS``) on
    ``surfaces`` (of ``_SURFACES``), then each of ``commands`` (of ``_RUNS``, the keep-going run
    first) on a copy of its own. Each surface names the producer with the outcome, run key and
    source the run decides, and the reason of the run that reads the remote's rows as the
    surface does: the error its step fails with, where it fails; each stage and mapped stage
    below it waits on the stages above it, with no run key; every surface counts each stage as
    not current, where it counts one that cannot run (a stage whose step failed is not current).
    A surface that reads no remote row decides the producer as the run that reads none
    (``_Input.without_rows``). Each run fails the producer with that error and blocks the stages
    below it, or runs it and blocks none; the leave-out dry run agrees with the keep-going run
    (``keep_going_agreement.disagreements``)."""
    copy = case.arrange(_Project(runner, tmp_path, monkeypatch, bucket.remote.url, projects))
    with copy() as arranged:
        pipeline, all_stages = _loaded(arranged.root)
        asked = _Asked(runner, pipeline, arranged.remote, tuple(_plain(case)), case.mapped)
        assert set(all_stages) == set(asked.stages), all_stages
        shown = _read_surfaces(asked, surfaces)
        producers = keep_going_agreement.discovered_producers(arranged.root)
    runs = list[_Ran]()
    for command in commands:
        with copy() as ran_in:
            runs.append(_Ran(command, ran_in, runner.invoke(cli.cli, asked.argv(command))))

    roots = (arranged.root, *(run.arranged.root for run in runs))
    run_key = str(runs[0].made(case.producer).get("run_key"))
    found = _key_departures(asked, bucket, case.producer, run_key)
    for label, seen in shown.items():
        reads_rows = _SURFACES[label].rows and arranged.remote
        like = next(run for run in runs if run.reads_rows() == reads_rows)
        found += _surface_departures(case, label, seen, like, run_key, roots)
    for run in runs:
        found += _run_departures(case, run, run_key)
    left_out = shown["the leave-out dry run"].result
    assert left_out is not None, "the leave-out dry run keeps its result"
    found += keep_going_agreement.disagreements(
        _completed(asked.argv(_LEFT_OUT), left_out),
        _completed(asked.argv(_KEPT_GOING), runs[0].result),
        roots=(arranged.root, runs[0].arranged.root),
        mapped=case.mapped,
        producers=producers,
    )
    assert found == [], "\n".join(found)


def test_step_failure_fixed_cases_cover_every_input_surface_and_run() -> None:
    """The fixed cases are those of the full grid, each on surfaces and with runs of its case
    there, the keep-going run first and the leave-out dry run among the surfaces, and a run that
    reads no remote row wherever a surface reads none. Each input has a part, none reads every
    surface with every run, and the parts hold between them every surface and every run, as the
    regression rows' parts alone do (``_REGRESSION_ROWS``). The cases this run takes
    (``_cases``) hold each input once, on its fixed case's surfaces with its runs at least. A set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    full = {param.id: cast("_Values", param.values) for param in _FULL}
    fixed = {param.id: cast("_Values", _fixed(param).values) for param in _FULL}
    taken = {param.id: cast("_Values", param.values) for param in _cases()}
    outside = helpers.seeded_range_outside(_FULL)

    assert set(_PARTS) == set(full)
    assert [name for name, values in fixed.items() if values == full[name]] == []
    assert set(full) >= _REGRESSION_ROWS
    regression = [values for name, values in fixed.items() if name in _REGRESSION_ROWS]
    assert {label for _, surfaces, _ in regression for label in surfaces} == set(_SURFACES)
    assert {command for _, _, commands in regression for command in commands} == set(_RUNS)
    for name, (_, surfaces, commands) in fixed.items():
        assert set(surfaces) <= set(_SURFACES), name
        assert set(commands) <= set(_RUNS), name
        assert commands[0] == _KEPT_GOING, name
        assert "the leave-out dry run" in surfaces, name
        assert all(_SURFACES[label].rows for label in surfaces) or _RUN in commands, name
    assert {label for _, surfaces, _ in fixed.values() for label in surfaces} == set(_SURFACES)
    assert {command for _, _, commands in fixed.values() for command in commands} == set(_RUNS)
    assert len(_cases()) == len(taken) == len(full)
    for name, (_, surfaces, commands) in fixed.items():
        assert set(surfaces) <= set(taken[name][1]), name
        assert set(commands) <= set(taken[name][2]), name
    assert outside is None, outside
