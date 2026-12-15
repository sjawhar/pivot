"""Each prediction of a run refuses, or fails a stage, exactly when and as the run does, on a grid
of causes built from the run's start (``engine.start.plan``), the expansion refusals, the
pipeline's load and the commands' resolution of their targets (``start_agreement_cases``).

Each case is set up in copies of one project (``_PIPELINE``, run once). On the first copy run
the five predictions: `pivot repro --dry-run --json` and `--explain`, `pivot run --dry-run
--json` and `--explain` (with targets), and `pivot repro --all --keep-going --dry-run --json`;
then `pivot status --json` and ``pivot.api.stage_decisions``; then the run `pivot repro --jsonl`.
`pivot run --jsonl` and `pivot repro --all --keep-going --jsonl` each run on a copy of its own.
Every command runs in this process (``click.testing.CliRunner``): a mount table, a cache
register on a read-only mount and an embedder's hook (``pivot.hooks``) reach no command started
as a process of its own, and the class of the error a command raised is read in this process
alone (``_raised``), the same way for each command. An exception group of one error reads as
that error, as the command line shows it (``cli.decorators.with_error_handling``): a run raises
its start's refusal in one; a group of more reads as the group with each error's class, in
order (``_class_name``).

A prediction and its run agree (``_disagreements``) on the exit code, the class of the error
raised, the whole message from its last ``Error:`` line on, each copy's root read as
``<root>``, the stages that message names, and whether it ended before showing anything: a run
that refuses starts no stage and reports no result (no ``stage_start``, ``stage_complete`` or
``execution_result`` event), and its prediction refuses before it shows anything (no document,
no ``Stage:`` line). A run that raises no error exits as its stages end, and is predicted by a
prediction that raises none and exits 0, which shows a mapped stage the run fails as it expands
as failing with the run's reason, or waiting for a producer that runs first
(``docs/cli/index.md``, "Decision fields and output words"), with no instance, and a stage the
run decides cannot run as one that cannot. `pivot status --json` and ``stage_decisions`` name
each stage's outcome alike and take none of these refusals, but those ``Kind.status_refuses``
and ``Kind.decisions_refuse`` name: the pipeline's load and a target that names no stage, which
every command refuses, params.yaml, which both read as the run does
(``test_incremental_checks.test_a_structural_error_on_an_instance_key_still_refuses_every_surface``),
and, for ``stage_decisions`` alone, a state directory moved since the load (its docstring).

The fixed cases run in the normal test job. ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0 to N-1
of the full grid in their place, and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import re
import stat
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import click
import click.testing
import pytest
import yaml

from pivot import api, cli, discovery, exceptions, hooks, project
from pivot.storage import cache, mounts, track
from tests import helpers
from tests import test_incremental_checks as incremental
from tests.cli import keep_going_agreement, start_agreement_cases
from tests.cli import test_dry_run_keep_going_generated as generated
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence


_PIPELINE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, StageParams, directory, incremental, stage


class CutParams(StageParams):
    suffix: str = ""


@stage
def grow(raw: str, previous: str) -> Annotated[str, incremental]:
    return previous + raw


@stage
def grow2(raw: str, previous: str) -> Annotated[str, incremental]:
    return previous + raw + "2"


@stage
def copy(raw: str) -> str:
    return raw + " copied"


@stage
def other(raw: str) -> str:
    return raw + " other"


@stage
def make(raw: str) -> str:
    return raw + " made"


@stage
def score(made: str) -> str:
    return made + " scored"


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str, previous: str, params: CutParams) -> Annotated[str, incremental]:
    return previous + entry + params.suffix + "!"


@stage
def reada(text: str) -> str:
    return text.upper()


@stage
def readb(text: str) -> str:
    return text.upper()


@stage
def scan(folder: pathlib.Path) -> str:
    return ",".join(sorted(entry.name for entry in folder.iterdir()))


with Pipeline("p") as pipeline:
    grow(pipeline.input("in.txt"), pipeline.previous())
    grow2(pipeline.input("in.txt"), pipeline.previous())
    copy(pipeline.input("in.txt"))
    other(pipeline.input("other.txt"))
    score(make(pipeline.input("in.txt")))
    cut(pipeline.map(plan()), pipeline.previous(), params=CutParams())
    reada(pipeline.input("ka/a.txt", t=str))
    readb(pipeline.input("kb/b.txt", t=str))
    scan(pipeline.input("corpus", t=pathlib.Path))
"""
"""The stages of the pipelines of ``test_incremental_checks`` in one: `p/grow` and `p/grow2` keep
an incremental output; `p/copy` and `p/other` are plain, each over an input of its own; `p/score`
reads `p/make`'s output; `p/cut` is mapped over `p/plan`'s files, with an incremental output and
a params class whose `suffix` is a str; `p/reada`, `p/readb` and `p/scan` each read a tracked
path of their own (``_TRACKED``). No output holds the bytes of a tracked path, so a change to a
tracked path's cache object changes no output."""

_CONFIG: dict[str, Any] = {"resources": {"gpu": 2}}

_INPUTS = {
    "data/raw/in.txt": "in",
    "data/raw/other.txt": "other",
    "data/raw/ka/a.txt": "tracked a",
    "data/raw/kb/b.txt": "tracked b",
    "data/raw/corpus/x.txt": "corpus x",
    "data/raw/corpus/y.txt": "corpus y",
}

_TRACKED = {
    "p/reada": "data/raw/ka/a.txt",
    "p/readb": "data/raw/kb/b.txt",
    "p/scan": "data/raw/corpus",
}
"""The tracked path each reader reads."""

_INPUT_OF = {"p/other": "data/raw/other.txt"}

_LOCKED_OUT = os.geteuid() != 0

_SEEDS_VARIABLE = "PIVOT_DIFFERENTIAL_SEEDS"

_FULL = start_agreement_cases.full(locked_out=_LOCKED_OUT)

_INDEX = {case: index for index, case in enumerate(_FULL)}


def _cases() -> list[start_agreement_cases.Case]:
    """The fixed cases, or the cases of the full grid ``PIVOT_DIFFERENTIAL_SEEDS`` names (``N``
    or ``A:B``)."""
    value = os.environ.get(_SEEDS_VARIABLE)
    if value is None:
        return start_agreement_cases.fixed(locked_out=_LOCKED_OUT)
    start, colon, stop = value.partition(":")
    return _FULL[int(start) : int(stop)] if colon else _FULL[: int(value)]


# =============================================================================
# Running a command in this process
# =============================================================================


@contextlib.contextmanager
def _after_load_edit(root: pathlib.Path, edits: Mapping[str, Any]) -> Iterator[Callable[..., None]]:
    """An embedder's ``after_load`` hook, installed for the block, that sets ``edits`` in the
    project config of ``root`` once the command has loaded its pipeline; the config's bytes are
    put back after the block."""
    config = root / ".pivot" / "config.yaml"
    before = config.read_bytes()

    def after_load(_pipeline: object) -> None:
        document = yaml.safe_load(before) or {}
        for section, values in edits.items():
            document[section] = {**document.get(section, {}), **values}
        config.write_text(yaml.safe_dump(document))

    try:
        with hooks.installed(hooks.Hooks(after_load=after_load)):
            yield after_load
    finally:
        config.write_bytes(before)


def _own_mount(patch: pytest.MonkeyPatch, root: pathlib.Path) -> None:
    """Make the cache's object store of ``root`` the root of a mount of its own: a bind mount
    of the directory onto itself keeps its device, so this process's mount table alone shows it
    (the own-mount fake of ``test_all_pipelines``)."""
    store = root / ".pivot" / "cache" / "files"
    table = root.parent / f"{root.name}-mounts"
    table.write_text(f"/dev/root / ext4 rw 0 0\n/dev/root {os.path.realpath(store)} ext4 rw 0 0\n")
    patch.setattr(mounts, "_MOUNTS_TABLE", table)
    patch.setattr(mounts, "_SHARED_MOUNT_WATCH", mounts._SharedMountWatch())


def _read_only_register(patch: pytest.MonkeyPatch, root: pathlib.Path) -> None:
    helpers.register_on_a_read_only_mount(patch, root / ".pivot" / "cache")


# What a kind changes in this process while each command runs
_PATCHES: dict[str, Callable[[pytest.MonkeyPatch, pathlib.Path], None]] = {
    "own_mount_store": _own_mount,
    "register_read_only_copy": _read_only_register,
    "register_read_only_no_copy": _read_only_register,
}

# What a kind's `after_load` hook sets in the project config
_AFTER_LOAD: dict[str, dict[str, Any]] = {
    "state_dir_moved": {"core": {"state_dir": ".state"}},
}


@contextlib.contextmanager
def _around(
    case: start_agreement_cases.Case, root: pathlib.Path
) -> Iterator[Callable[..., None] | None]:
    """What ``case``'s causes change in this process while a command runs in ``root``; gives
    the ``after_load`` hook installed, if any."""
    edits = dict[str, dict[str, Any]]()
    for cause in case.causes:
        for section, values in _AFTER_LOAD.get(cause.kind, {}).items():
            edits[section] = {**edits.get(section, {}), **values}
    with pytest.MonkeyPatch.context() as patch, contextlib.ExitStack() as stack:
        for cause in case.causes:
            if cause.kind in _PATCHES:
                _PATCHES[cause.kind](patch, root)
        yield stack.enter_context(_after_load_edit(root, edits)) if edits else None


def _invoke(
    root: pathlib.Path, argv: Sequence[str], case: start_agreement_cases.Case | None = None
) -> click.testing.Result:
    """`pivot <argv>` in project ``root``, in this process, with ``case``'s causes."""
    with contextlib.chdir(root), _around(case, root) if case else contextlib.nullcontext():
        project._project_root_cache = None
        return click.testing.CliRunner().invoke(cli.cli, list(argv))


def _raised(result: click.testing.Result) -> BaseException | None:
    """The error the command raised: the first error in the chain from what ended it that is no
    exit and no click error (a ``PivotError``, an ``OSError``), else the click error the command
    itself raised; None where it ended with no error (an exit for the stages it ran)."""
    chain = list[BaseException]()
    error = result.exception
    while error is not None and not any(error is seen for seen in chain):
        chain.append(error)
        error = error.__cause__ or error.__context__
    found = next((e for e in chain if not isinstance(e, SystemExit | click.ClickException)), None)
    if found is not None:
        return found
    clicks = [e for e in chain if isinstance(e, click.ClickException)]
    return clicks[-1] if clicks else None


def _class_name(error: BaseException | None) -> str | None:
    """The class of ``error``; a group of one error reads as that error, as the command line
    shows it (``cli.decorators.with_error_handling``), and a group of more as the group with
    the class of each error it holds, in order."""
    if error is None:
        return None
    name = f"{type(error).__module__}.{type(error).__qualname__}"
    if not isinstance(error, BaseExceptionGroup):
        return name
    members = cast("tuple[BaseException, ...]", error.exceptions)
    if len(members) == 1:
        return _class_name(members[0])
    return f"{name}[{', '.join(str(_class_name(member)) for member in members)}]"


# =============================================================================
# Setting a case up
# =============================================================================


@pytest.fixture(scope="module")
def base_project(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """``_PIPELINE`` in a project of its own, its tracked paths tracked, after one run of every
    stage; each case starts from copies of it."""
    root = tmp_path_factory.mktemp("start-agreement") / "base"
    for directory in (".pivot", ".git"):
        (root / directory).mkdir(parents=True)
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump(_CONFIG))
    for relpath, text in _INPUTS.items():
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_text(text)
    for argv in (["track", *_TRACKED.values()], ["repro"]):
        result = _invoke(root, argv)
        assert result.exit_code == 0, result.output
    return root


type _Modes = list[tuple[pathlib.Path, int]]
"""Each (path, mode) a setup sets once every other change is made."""


def _tracked(root: pathlib.Path, reader: str) -> pathlib.Path:
    return root / _TRACKED[reader]


def _cache_object(root: pathlib.Path, reader: str) -> pathlib.Path:
    record = track.read_pvt_file(track.get_pvt_path(_tracked(root, reader)))
    assert record is not None
    return cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"])


def _drop_cached_copies(root: pathlib.Path, listing_path: pathlib.Path) -> None:
    """Remove from the cache each object holding the bytes of listing ``listing_path``."""
    listing_bytes = listing_path.read_bytes()
    cached = [
        entry
        for entry in (root / ".pivot" / "cache" / "files").rglob("*")
        if entry.is_file() and entry.read_bytes() == listing_bytes
    ]
    assert cached, f"the cache holds {listing_path}"
    for entry in cached:
        entry.unlink()


def _merge_config(root: pathlib.Path, section: str, values: Mapping[str, Any]) -> None:
    path = root / ".pivot" / "config.yaml"
    document = yaml.safe_load(path.read_text()) or {}
    document[section] = {**document.get(section, {}), **values}
    path.write_text(yaml.safe_dump(document))


def _set_params(root: pathlib.Path, key: str, values: Mapping[str, Any]) -> None:
    path = root / "params.yaml"
    document = yaml.safe_load(path.read_text()) if path.exists() else {}
    document[key] = dict(values)
    path.write_text(yaml.safe_dump(document))


def _nothing(root: pathlib.Path, subject: str) -> _Modes:
    return []


def _ghost(root: pathlib.Path, subject: str) -> _Modes:
    helpers.track_without_data(root / "data" / "raw" / "ghost.txt")
    return []


def _tracked_output(root: pathlib.Path, subject: str) -> _Modes:
    output = root / "data" / f"{subject}.txt"
    output.unlink()
    helpers.track_without_data(output)
    return []


def _remove_tracked(root: pathlib.Path, subject: str) -> _Modes:
    cache.remove_output(_tracked(root, subject))
    return []


def _remove_input(root: pathlib.Path, subject: str) -> _Modes:
    (root / _INPUT_OF[subject]).unlink()
    return []


def _guarded(guard: str) -> Callable[[pathlib.Path, str], _Modes]:
    def setup(root: pathlib.Path, subject: str) -> _Modes:
        incremental._guarded(root, subject, guard)
        return []

    return setup


def _requests(amount: int) -> Callable[[pathlib.Path, str], _Modes]:
    """A setup that makes the stage of the subject (the mapped stage of an instance) request
    ``amount`` units of gpu."""

    def setup(root: pathlib.Path, subject: str) -> _Modes:
        function = subject.partition("@")[0].removeprefix("p/")
        path = root / "pipeline.py"
        text = path.read_text()
        bare = f"@stage\ndef {function}("
        assert text.count(bare) == 1, function
        path.write_text(
            text.replace(bare, f'@stage(resources={{"gpu": {amount}}})\ndef {function}(')
        )
        return []

    return setup


def _params(
    values: Callable[[str], tuple[str, dict[str, Any]]],
) -> Callable[[pathlib.Path, str], _Modes]:
    def setup(root: pathlib.Path, subject: str) -> _Modes:
        _set_params(root, *values(subject))
        return []

    return setup


def _plan_listing(root: pathlib.Path) -> pathlib.Path:
    return root / ".pivot" / "stages" / "p" / "plan=.listing"


def _listing_missing(root: pathlib.Path, subject: str) -> _Modes:
    committed = _plan_listing(root)
    _drop_cached_copies(root, committed)
    committed.unlink()
    return []


def _listing_unreadable(root: pathlib.Path, subject: str) -> _Modes:
    committed = _plan_listing(root)
    _drop_cached_copies(root, committed)
    return [(committed, 0)]


def _occupied(kind: str) -> Callable[[pathlib.Path, str], _Modes]:
    def setup(root: pathlib.Path, subject: str) -> _Modes:
        path = _tracked(root, subject)
        path.unlink()
        helpers.occupy(path, kind)
        return []

    return setup


def _object_missing(root: pathlib.Path, subject: str) -> _Modes:
    _cache_object(root, subject).unlink()
    return _remove_tracked(root, subject)


def _object_unreadable(root: pathlib.Path, subject: str) -> _Modes:
    found = _cache_object(root, subject)
    _remove_tracked(root, subject)
    return [(found, 0)]


def _listing_unavailable(root: pathlib.Path, subject: str) -> _Modes:
    """The tracked directory is missing, its committed listing is stale and the cache holds no
    copy of its listing."""
    directory = _tracked(root, subject)
    committed = directory.with_name(f"{directory.name}.pvt.listing")
    _drop_cached_copies(root, committed)
    stale = committed.read_bytes().replace(b"x.txt", b"z.txt")
    committed.unlink()
    committed.write_bytes(stale)
    return _remove_tracked(root, subject)


def _read_only_directory(root: pathlib.Path, subject: str) -> _Modes:
    path = _tracked(root, subject)
    _remove_tracked(root, subject)
    return [(path.parent, 0o555)]


def _checkout_modes(modes: list[str]) -> Callable[[pathlib.Path, str], _Modes]:
    def setup(root: pathlib.Path, subject: str) -> _Modes:
        _merge_config(root, "cache", {"checkout_mode": modes})
        return _remove_tracked(root, subject)

    return setup


def _cache_in_data(root: pathlib.Path, subject: str) -> _Modes:
    """The project's cache is data/, which holds every stage output and pipeline input."""
    _merge_config(root, "cache", {"dir": "data"})
    return []


# How each kind is set up in a copy of the project, but for the modes it sets, which it returns
_SETUP: dict[str, Callable[[pathlib.Path, str], _Modes]] = {
    "state_dir_moved": _nothing,
    "cache_overlap": _cache_in_data,
    "own_mount_store": _nothing,
    "missing_tracked_unread": _ghost,
    "missing_tracked_output": _tracked_output,
    "missing_tracked_read": _remove_tracked,
    "missing_input": _remove_input,
    "uncached": _guarded("uncached"),
    "restart_proof": _guarded("restart-proof"),
    "resource_over": _requests(3),
    "resource_lowered": _requests(2),
    "params_unknown_key": _params(lambda subject: ("p/nosuchstage", {"suffix": "x"})),
    "params_unknown_field": _params(lambda subject: (subject, {"sufix": "x"})),
    "instance_restart_proof": _guarded("restart-proof"),
    "instance_uncached": _guarded("uncached"),
    "listing_missing": _listing_missing,
    "listing_unreadable": _listing_unreadable,
    "instance_value_rejected": _params(lambda subject: (subject, {"suffix": {}})),
    "fifo": _occupied("fifo"),
    "socket": _occupied("socket"),
    "symlink_to_fifo": _occupied("symlink_to_fifo"),
    "object_missing": _object_missing,
    "object_unreadable": _object_unreadable,
    "listing_unavailable": _listing_unavailable,
    "restore_target_read_only": _read_only_directory,
    "register_read_only_copy": _checkout_modes(["hardlink", "copy"]),
    "register_read_only_no_copy": _checkout_modes(["hardlink", "symlink"]),
    "unknown_target": _nothing,
    "mapped_target_run": _nothing,
    "malformed_resources": _nothing,
}


def _prepare(case: start_agreement_cases.Case, base: pathlib.Path, root: pathlib.Path) -> None:
    """A copy of ``base`` at ``root`` with ``case``'s causes set up, the modes they set last."""
    generated._copy_tree(base, root)
    modes = [mode for cause in case.causes for mode in _SETUP[cause.kind](root, cause.subject)]
    for path, mode in modes:
        path.chmod(mode)


# =============================================================================
# What each command shows
# =============================================================================


class _Surface(NamedTuple):
    group: start_agreement_cases.Group
    argv: tuple[str, ...]
    text: bool = False
    """An `--explain`, whose rows are text on stderr, not a JSON document."""


def _group_argv(case: start_agreement_cases.Case, group: start_agreement_cases.Group) -> list[str]:
    """The run of ``group`` with ``case``'s targets and flags, but the output format."""
    targets = case.target_names()
    flags = case.flag_args()
    if group == "repro":
        return ["repro", *targets, *flags]
    if group == "run":
        return ["run", *targets, *flags]
    return ["repro", "--all", "--keep-going", *targets, *[f for f in flags if f != "--keep-going"]]


def _groups(case: start_agreement_cases.Case) -> list[start_agreement_cases.Group]:
    """The runs a case reaches: `pivot run` only with targets."""
    return ["repro", "run", "leave-out"] if case.target_names() else ["repro", "leave-out"]


def _predictions(case: start_agreement_cases.Case) -> dict[str, _Surface]:
    found = dict[str, _Surface]()
    for group in _groups(case):
        argv = _group_argv(case, group)
        found[f"{' '.join(argv)} --dry-run --json"] = _Surface(
            group, (*argv, "--dry-run", "--json")
        )
        if group != "leave-out":
            found[f"{' '.join(argv)} --explain"] = _Surface(group, (*argv, "--explain"), text=True)
    return found


class _Seen(NamedTuple):
    """How a command ended, read from it alone."""

    exit_code: int
    error: str | None
    """The class of the error it raised (``_raised``)."""
    message: str
    """Its stderr from its last ``Error:`` line on, each root read as ``<root>``."""
    named: tuple[str, ...]
    """The stages ``message`` names, in order."""
    before_any_stage: bool
    """It raised an error before it showed anything (a prediction: ``_shown``), or before it
    started or completed a stage or reported its result (a run: ``_reported``)."""


# A stage, mapped stage or instance name of the pipeline, not a part of a path
_STAGE_NAME = re.compile(r"(?<![\w./-])p/\w+(?:@\w+)?")


def _error_parts(
    result: click.testing.Result, roots: Sequence[pathlib.Path]
) -> tuple[str | None, str, tuple[str, ...]]:
    message = keep_going_agreement._error(result.stderr, _longest_first(roots))
    return (
        _class_name(_raised(result)),
        message,
        tuple(dict.fromkeys(_STAGE_NAME.findall(message))),
    )


def _longest_first(roots: Sequence[pathlib.Path]) -> list[pathlib.Path]:
    return sorted(roots, key=lambda root: len(str(root)), reverse=True)


def _shown(result: click.testing.Result) -> bool:
    """Whether a prediction showed anything: a document or text on stdout, or a stage of
    `--explain` on stderr."""
    return bool(result.stdout.strip()) or any(
        line.startswith("Stage: ") for line in result.stderr.splitlines()
    )


def _events(result: click.testing.Result) -> list[dict[str, Any]]:
    return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]


def _reported(events: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a run started or completed a stage or reported its result."""
    return any(
        event["type"] in ("stage_start", "stage_complete", "execution_result") for event in events
    )


def _seen_prediction(result: click.testing.Result, roots: Sequence[pathlib.Path]) -> _Seen:
    error, message, named = _error_parts(result, roots)
    return _Seen(result.exit_code, error, message, named, error is not None and not _shown(result))


def _seen_run(result: click.testing.Result, roots: Sequence[pathlib.Path]) -> _Seen:
    error, message, named = _error_parts(result, roots)
    return _Seen(
        result.exit_code,
        error,
        message,
        named,
        error is not None and not _reported(_events(result)),
    )


# =============================================================================
# Comparing them
# =============================================================================


def _rows(surface: _Surface, result: click.testing.Result) -> dict[str, Any]:
    """The stage rows a prediction shows: each JSON row, or each `--explain` row as
    ``test_skip_decision_agreement._text_rows`` reads it."""
    if surface.text:
        return dict(agreement._text_rows(result.stderr))
    if not result.stdout.strip():
        return {}
    return dict(json.loads(result.stdout)["stages"])


def _outcome(surface: _Surface, row: Any) -> str | None:
    return row.outcome if surface.text else row.get("outcome")


def _shown_disagreements(
    name: str,
    surface: _Surface,
    result: click.testing.Result,
    events: Sequence[Mapping[str, Any]],
    roots: Sequence[pathlib.Path],
) -> list[str]:
    """Each mapped stage the run fails as it expands (a failed event with no decision) is shown
    failing with the run's reason, with no instance; each stage the run decides cannot run is
    shown so; each mapped stage shown failing as it expands is one the run does not expand.
    A mapped stage shown waiting (``docs/cli/index.md``, "Decision fields and output words")
    waits on a producer the run runs, and its instances are shown none: what the run then
    decides of them, or fails them for, is not compared."""
    found = list[str]()
    rows = _rows(surface, result)
    completed = {event["stage"]: event for event in events if event["type"] == "stage_complete"}
    expanded = {event["template"] for event in events if event["type"] == "stages_expanded"}
    ordered = _longest_first(roots)
    failed = {
        stage: keep_going_agreement._normal(event["reason"], ordered)
        for stage, event in completed.items()
        if event["status"] == "failed" and "outcome" not in event
    }
    templates = {stage.partition("@")[0] for stage in completed if "@" in stage}
    waiting = set[str]()
    for template in sorted(templates | set(failed) | expanded):
        row = rows.get(template)
        if row is None or _outcome(surface, row) != "waits":
            continue
        waiting.add(template)
        # A JSON row names its producers in `waits_on` where it has one, else in its reason
        if surface.text:
            producers = list(row.waits_on)
        else:
            producers = list(row.get("waits_on") or agreement._waits(row["reason"]))
        if not any(completed.get(producer, {}).get("status") == "ran" for producer in producers):
            found.append(
                f"{name} shows {template} waiting on {producers}; the run runs none of them"
            )
        instances = [stage for stage in rows if stage.startswith(f"{template}@")]
        if instances:
            found.append(f"{name} shows {instances}, of {template}, which it shows waiting")
    for template, reason in failed.items():
        if template in waiting:
            continue
        row = rows.get(template)
        outcome = None if row is None else _outcome(surface, row)
        instances = [stage for stage in rows if stage.startswith(f"{template}@")]
        if instances:
            found.append(f"{name} shows {instances}, of {template}, which the run fails: {reason}")
        if surface.text:
            shown = keep_going_agreement._normal(result.stderr, ordered)
            agrees = outcome == "cannot_run" and reason.splitlines()[0] in shown
        else:
            shown = None if row is None else {**row, "reason": _normal_reason(row, ordered)}
            agrees = shown == helpers.refused_row(reason)
        if not agrees:
            found.append(f"{name} shows {template} as {row!r}; the run fails it: {reason}")
    for stage, event in completed.items():
        if "outcome" not in event or stage.partition("@")[0] in waiting - {stage}:
            continue
        row = rows.get(stage)
        outcome = None if row is None else _outcome(surface, row)
        if (event["outcome"] == "cannot_run") != (outcome == "cannot_run"):
            found.append(
                f"{name} shows {stage} as {outcome}; the run decides it {event['outcome']}"
            )
    for template, row in rows.items():
        refused = _outcome(surface, row) == "cannot_run" and (
            surface.text or row.get("run_key") is None
        )
        if template in expanded and refused and not any(s.startswith(f"{template}@") for s in rows):
            found.append(f"{name} shows {template} failing; the run expands it")
    return found


def _disagreements(
    case: start_agreement_cases.Case,
    predicted: Mapping[str, click.testing.Result],
    ran: Mapping[start_agreement_cases.Group, click.testing.Result],
    roots: Sequence[pathlib.Path],
) -> list[str]:
    """Each way a prediction of ``case`` ends otherwise than its run (the module's docstring)."""
    found = list[str]()
    surfaces = _predictions(case)
    for name, result in predicted.items():
        surface = surfaces[name]
        run = ran[surface.group]
        seen = _seen_prediction(result, roots)
        run_seen = _seen_run(run, roots)
        expected = run_seen if run_seen.error is not None else _Seen(0, None, "", (), False)
        if seen != expected:
            found.append(
                f"{name} ends as {seen}; its run, `pivot {' '.join(_group_argv(case, surface.group))} "
                + f"--jsonl`, ends as {run_seen}"
            )
        elif not seen.before_any_stage:
            found += _shown_disagreements(name, surface, result, _events(run), roots)
    return found


type _Refusal = tuple[str | None, str]
"""The class of an error and its whole message, each root read as ``<root>``."""


def _decided_refusal(
    decided: list[dict[str, Any]] | exceptions.PivotError, roots: Sequence[pathlib.Path]
) -> _Refusal | None:
    if isinstance(decided, list):
        return None
    return _class_name(decided), keep_going_agreement._normal(str(decided), _longest_first(roots))


def _status_disagreements(
    case: start_agreement_cases.Case,
    status: click.testing.Result,
    decided: list[dict[str, Any]] | exceptions.PivotError,
    roots: Sequence[pathlib.Path],
    alone: Mapping[start_agreement_cases.Cause, tuple[_Refusal | None, _Refusal | None]],
) -> list[str]:
    """`pivot status --json` and ``stage_decisions`` refuse a case exactly when one of its
    causes is a kind they refuse (``Kind.status_refuses``, ``Kind.decisions_refuse``), each with
    the error, class and whole message, that one such cause alone gives it (``alone``: of each
    cause of a pair, what status and ``stage_decisions`` refuse it with, alone, with the case's
    targets, the causes in params.yaml together, ``_refused_alone``; a case of one cause is that
    cause alone); which of two such causes each meets first is no rule. Where neither refuses
    they name each stage's outcome alike."""
    kinds = start_agreement_cases.KINDS
    status_error, message, _ = _error_parts(status, roots)
    status_refusal = None if status_error is None else (status_error, message)
    decided_refusal = _decided_refusal(decided, roots)
    if len(case.causes) == 1:
        alone = {case.causes[0]: (status_refusal, decided_refusal)}
    found = list[str]()
    for refusal, index, who in (
        (status_refusal, 0, "pivot status --json"),
        (decided_refusal, 1, "stage_decisions"),
    ):
        refusing = [
            cause
            for cause in case.causes
            if (kinds[cause.kind].status_refuses, kinds[cause.kind].decisions_refuse)[index]
        ]
        given = [alone[cause][index] for cause in refusing]
        if refusing and (refusal is None or refusal not in given):
            found.append(f"{who} gives {refusal!r}; each refusing cause alone gives {given!r}")
        if not refusing and refusal is not None:
            found.append(f"{who} refuses with {refusal!r}; it takes none of these refusals")
    if status.exit_code != 0 and status_refusal is None:
        found.append(f"pivot status --json exits {status.exit_code} with no error")
    if found or status_refusal is not None:
        return found
    shown = dict[str, str]()
    for row in json.loads(status.stdout)["stages"]:
        if "outcome" in row:
            shown[row["name"]] = row["outcome"]
        else:
            found.append(f"pivot status --json names no outcome for {row['name']}: {row}")
    if isinstance(decided, list):
        named = {row["stage"]: row["outcome"] for row in decided}
        if shown != named:
            found.append(f"pivot status --json names {shown}; stage_decisions names {named}")
    return found


def _normal_reason(row: Mapping[str, Any], roots: Sequence[pathlib.Path]) -> Any:
    reason = row.get("reason")
    return keep_going_agreement._normal(reason, roots) if isinstance(reason, str) else reason


def _alone_problems(
    case: start_agreement_cases.Case,
    ran: Mapping[start_agreement_cases.Group, click.testing.Result],
    run_roots: Mapping[start_agreement_cases.Group, pathlib.Path],
) -> list[str]:
    """Where ``case`` is a cause alone on its default subject, in its first target mode, with no
    flag but those it needs, its run does what ``Kind.alone`` says, so no case passes on a cause
    it did not set up."""
    if len(case.causes) != 1:
        return []
    (cause,) = case.causes
    kind = start_agreement_cases.KINDS[cause.kind]
    first = start_agreement_cases.target_modes(case.causes)[0]
    if (cause.subject, case.targets, case.flags) != (kind.subjects[0], first, kind.needs):
        return []
    group, effect = kind.alone
    result = ran[group]
    events = _events(result)
    seen = _seen_run(result, list(run_roots.values()))
    if effect == "start":
        done = seen.error is not None and seen.before_any_stage
    elif effect == "expansion":
        done = any(
            event["type"] == "stage_complete"
            and event["stage"] == cause.subject.partition("@")[0]
            and event["status"] == "failed"
            and "outcome" not in event
            for event in events
        )
    elif effect == "decision":
        done = any(
            event["type"] == "stage_complete"
            and event.get("outcome") == "cannot_run"
            and (event["stage"] == cause.subject or event["stage"].startswith(f"{cause.subject}@"))
            for event in events
        )
    else:
        restored = _tracked(run_roots[group], cause.subject)
        done = seen.error is None and stat.S_ISREG(os.lstat(restored).st_mode)
    if done:
        return []
    return [f"{cause} alone: the {group} run does not end in {effect} ({seen})"]


def _report(
    case: start_agreement_cases.Case,
    found: list[str],
    outputs: Mapping[str, click.testing.Result],
    roots: Sequence[pathlib.Path],
) -> str:
    """What a failure prints: the case, how to run it alone, each disagreement, and each
    command's output."""
    index = _INDEX[case]
    user = "a user who is not root" if _LOCKED_OUT else "root"
    shown = "".join(
        f"--- pivot {name} (exit {result.exit_code}, raised {_class_name(_raised(result))})\n"
        + keep_going_agreement._normal(result.stdout + result.stderr, _longest_first(roots))
        for name, result in outputs.items()
    )
    return (
        f"case {case}: {len(found)} disagreements; run it alone with "
        + f"{_SEEDS_VARIABLE}={index}:{index + 1} as {user}\n"
        + "".join(f"  - {problem}\n" for problem in found)
        + shown
    )


# =============================================================================
# The tests
# =============================================================================


def _decided(
    case: start_agreement_cases.Case, root: pathlib.Path, targets: Sequence[str]
) -> list[dict[str, Any]] | exceptions.PivotError:
    """``stage_decisions`` of ``targets`` in ``root``, with ``case``'s causes, of the pipeline
    loaded as a command loads it, the ``after_load`` hook called on it; or the error the load or
    the call raises."""
    with contextlib.chdir(root), _around(case, root) as after_load, api.project_scope(root):
        project._project_root_cache = None
        try:
            pipeline = discovery.discover_pipeline(project_root=root)
            assert pipeline is not None
            if after_load is not None:
                after_load(pipeline)
            return [dict(row) for row in api.stage_decisions(pipeline, list(targets) or None)]
        except exceptions.PivotError as error:
            return error


def _refused_alone(
    case: start_agreement_cases.Case, base: pathlib.Path, scratch: pathlib.Path
) -> tuple[
    dict[start_agreement_cases.Cause, tuple[_Refusal | None, _Refusal | None]],
    list[pathlib.Path],
]:
    """What `pivot status --json` and ``stage_decisions`` refuse each cause of ``case`` with
    that status or ``stage_decisions`` refuses (``Kind.status_refuses``,
    ``Kind.decisions_refuse``), set up alone in a copy of ``base`` under ``scratch``, with the
    case's targets; and the root of each copy. The causes set in params.yaml (step 11) are set
    up together: every reader loads the file whole and refuses it with one error naming each
    problem."""
    targets = case.target_names()
    kinds = start_agreement_cases.KINDS
    refusing = [
        cause
        for cause in case.causes
        if kinds[cause.kind].status_refuses or kinds[cause.kind].decisions_refuse
    ]
    params = tuple(c for c in refusing if kinds[c.kind].reaches.startswith("step 11"))
    groups = [(c,) for c in refusing if c not in params] + ([params] if params else [])
    found = dict[start_agreement_cases.Cause, tuple[_Refusal | None, _Refusal | None]]()
    roots = list[pathlib.Path]()
    for index, group in enumerate(groups):
        alone = case._replace(causes=group)
        root = scratch / f"alone-{index}"
        _prepare(alone, base, root)
        roots.append(root)
        status = _invoke(root, ["status", *targets, "--json"], alone)
        error, message, _ = _error_parts(status, [root])
        refusals = (
            None if error is None else (error, message),
            _decided_refusal(_decided(alone, root, targets), [root]),
        )
        found.update(dict.fromkeys(group, refusals))
    return found, roots


@pytest.mark.parametrize("case", _cases(), ids=str)
def test_each_prediction_refuses_or_fails_exactly_as_its_run_does(
    case: start_agreement_cases.Case, tmp_path: pathlib.Path, base_project: pathlib.Path
) -> None:
    """On ``case``, each prediction ends as the run it predicts, `pivot status --json` and
    ``stage_decisions`` name each stage's outcome alike, and a cause alone does what its kind
    says (the module's docstring)."""
    run_roots: dict[start_agreement_cases.Group, pathlib.Path] = {
        group: tmp_path / group for group in _groups(case)
    }
    for root in run_roots.values():
        _prepare(case, base_project, root)
    predicting = run_roots["repro"]
    roots = list(run_roots.values())

    predicted = {
        name: _invoke(predicting, surface.argv, case)
        for name, surface in _predictions(case).items()
    }
    status = _invoke(predicting, ["status", *case.target_names(), "--json"], case)
    decided = _decided(case, predicting, case.target_names())
    alone, alone_roots = (
        _refused_alone(case, base_project, tmp_path) if len(case.causes) > 1 else ({}, [])
    )
    ran: dict[start_agreement_cases.Group, click.testing.Result] = {
        group: _invoke(root, [*_group_argv(case, group), "--jsonl"], case)
        for group, root in run_roots.items()
    }

    found = [
        *_disagreements(case, predicted, ran, roots),
        *_status_disagreements(case, status, decided, [*roots, *alone_roots], alone),
        *_alone_problems(case, ran, run_roots),
    ]
    outputs = {
        **predicted,
        "status --json": status,
        **{
            " ".join([*_group_argv(case, group), "--jsonl"]): result
            for group, result in ran.items()
        },
    }
    assert not found, _report(case, found, outputs, roots)


def test_start_agreement_fixed_cases_cover_every_cause_pair_kind_and_mode() -> None:
    """The fixed cases are cases of the full grid, and hold between them each cause alone and
    with each flag that reaches it, each kind of pair, each target mode and each flag
    (``start_agreement_cases.expected_coverage``); and each step of ``engine.start.plan`` is
    reached by a kind or named as reached by none, with why."""
    fixed = start_agreement_cases.fixed(locked_out=True)
    full = set(start_agreement_cases.full(locked_out=True))

    assert [str(case) for case in fixed if case not in full] == []
    missing = start_agreement_cases.expected_coverage(
        locked_out=True
    ) - start_agreement_cases.covered(fixed)
    assert sorted(missing) == []
    reached = {
        step
        for kind in start_agreement_cases.KINDS.values()
        for step in re.findall(r"step \d+", kind.reaches)
    }
    assert reached.isdisjoint(start_agreement_cases.NOT_REACHED)
    assert reached | set(start_agreement_cases.NOT_REACHED) == {f"step {n}" for n in range(1, 12)}
