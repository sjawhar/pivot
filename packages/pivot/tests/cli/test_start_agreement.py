"""Each prediction of a run refuses, or fails a stage, exactly when and as the run does, on a grid
of causes built from the run's start (``engine.start.plan``), the expansion refusals, the
pipeline's load and the commands' resolution of their targets (``start_agreement_cases``).

Each case is set up in copies of one project (``_PIPELINE``, run once), one for each run: `pivot
repro --jsonl`, `pivot run --jsonl` (with targets) and `pivot repro --all --keep-going --jsonl`.
On each copy, before its run, run its predictions: `pivot repro --dry-run --json` and
`--explain`, `pivot run --dry-run --json` and `--explain`, and `pivot repro --all --keep-going
--dry-run --json`; on the first, `pivot status --json` and ``pivot.api.stage_decisions`` too.
None of these writes anything there (``_state_of``). Every command of the grid runs in this
process (``click.testing.CliRunner``): a mount table, a cache register on a read-only mount and
an embedder's hook (``pivot.hooks``) reach no command started as a process of its own, and the
class of the error a command raised is read in this process alone (``_raised``), the same way
for each command. An exception group of one error reads as that error, as the command line
shows it (``cli.decorators.with_error_handling``): a run raises its start's refusal in one; a
group of more reads as the group with each error's class, in order (``_class_name``). Two
cases (``start_agreement_cases.processes``) also run each prediction and each run as a process
of its own, as a user runs them, where the error's message stands for its class.

A prediction and its run agree (``_disagreements``) on their `Skipping:` lines, the exit code,
the class of the error raised, the whole message from its last ``Error:`` line on, each copy's
root read as ``<root>``, and whether it ended before showing anything: a run that refuses starts
no stage and reports no result (no ``stage_start``, ``stage_complete`` or ``execution_result``
event), and its prediction refuses before it shows anything (no document, no ``Stage:`` line).
A run that raises no error exits as its stages end, and is predicted by a prediction that raises
none and exits 0 and shows each stage the run decides with the run's outcome and run key, and
the run's reason where it cannot run; a mapped stage the run fails as it expands as failing with
the run's reason and no instance; and a mapped stage whose producer the run runs first as
waiting for it (``docs/cli/index.md``, "Decision fields and output words"), with no instance.

``stage_decisions`` names the outcome and run key of each stage `pivot repro` decides, but where
the run restores tracked paths first, which it does not; and `pivot status --json` names each
stage's outcome as ``stage_decisions`` without ``force`` does. Both take none of these refusals
but those ``Kind.status_refuses`` and ``Kind.decisions_refuse`` name, each with the error of a
run of the case: the pipeline's load and a target that names no stage, which every command
refuses, params.yaml, which both read as the run does
(``test_incremental_checks.test_a_structural_error_on_an_instance_key_still_refuses_every_surface``),
and, for ``stage_decisions`` alone, a state directory moved since the load (its docstring).

The fixed cases run in the normal test job, with the two run as processes. Each reads a part of
its case's surfaces (``_PARTS``, ``_PROCESS_PARTS``), and runs only the runs that part is held
to; between them the fixed cases read every surface (``_SURFACES``).
``PIVOT_DIFFERENTIAL_SEEDS=N`` runs, beside the fixed cases, cases 0 to N-1 of the full grid, each
on every surface, and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a range that is empty or
reaches past the grid fails the run, in its coverage test
(``test_start_agreement_fixed_cases_cover_every_cause_pair_kind_mode_and_surface``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import posixpath
import re
import stat
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import click
import click.testing
import pytest
import yaml

from pivot import api, cli, discovery, exceptions, hooks, project
from pivot.engine import start
from pivot.storage import cache, mounts, state, track
from tests import helpers
from tests import test_incremental_checks as incremental
from tests.cli import keep_going_agreement, start_agreement_cases
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from pivot.run_history import RunManifest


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
def plan(names: str) -> Annotated[dict[str, str], directory]:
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
    cut(pipeline.map(plan(pipeline.input("plan.txt"))), pipeline.previous(), params=CutParams())
    reada(pipeline.input("ka/a.txt", t=str))
    readb(pipeline.input("kb/b.txt", t=str))
    scan(pipeline.input("corpus", t=pathlib.Path))
"""
"""The stages of the pipelines of ``test_incremental_checks`` in one: `p/grow` and `p/grow2` keep
an incremental output; `p/copy` and `p/other` are plain, each over an input of its own; `p/score`
reads `p/make`'s output; `p/cut` is mapped over the files of `p/plan`, which reads an input of its
own, with an incremental output and a params class whose `suffix` is a str; `p/reada`, `p/readb`
and `p/scan` each read a tracked path of their own (``_TRACKED``). No output holds the bytes of a
tracked path, so a change to a tracked path's cache object changes no output."""

_CONFIG: dict[str, Any] = {"resources": {"gpu": 2}}

_INPUTS = {
    "data/raw/in.txt": "in",
    "data/raw/other.txt": "other",
    "data/raw/plan.txt": "plan",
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

_INPUT_OF = {"p/other": "data/raw/other.txt", "p/cut": "data/raw/plan.txt"}
"""The input each stage, or the producer of each mapped stage, reads of its own."""

_LOCKED_OUT = os.geteuid() != 0

_FULL = start_agreement_cases.full(locked_out=_LOCKED_OUT)

_INDEX = {case: index for index, case in enumerate(_FULL)}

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


def _built_base(root: pathlib.Path) -> dict[str, str]:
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
    return {}


@pytest.fixture(scope="module")
def base_project(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """``_PIPELINE`` in a project of its own, its tracked paths tracked, after one run of every
    stage, built once a session (``helpers.built_once``); each case starts from copies of it."""
    root = helpers.shared_directory(tmp_path_factory, "start-agreement") / "base"
    helpers.built_once(root, _built_base)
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
    (root / _INPUT_OF[subject.partition("@")[0]]).unlink()
    return []


def _guarded(guard: str) -> Callable[[pathlib.Path, str], _Modes]:
    """A setup that guards the subject, or each instance of a mapped stage, as
    ``test_incremental_checks._guarded`` does."""

    def setup(root: pathlib.Path, subject: str) -> _Modes:
        for stage in start_agreement_cases.INSTANCES.get(subject, (subject,)):
            incremental._guarded(root, stage, guard)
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
    helpers.copy_tree(base, root)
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

    @property
    def name(self) -> str:
        """Its name in a part of a case's surfaces (``_SURFACES``): its group and its form."""
        return f"{self.group} {'--explain' if self.text else '--dry-run --json'}"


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


_STATUS = "status --json"
_DECISIONS = "stage_decisions"

_SURFACES: tuple[str, ...] = (
    "repro --dry-run --json",
    "repro --explain",
    "run --dry-run --json",
    "run --explain",
    "leave-out --dry-run --json",
    _STATUS,
    _DECISIONS,
)
"""Each surface a case may read, by name: each prediction of a run (``_Surface.name``), `pivot
run`'s only where the case names targets (``_groups``), then `pivot status --json` and
``stage_decisions``."""

_PARTS: dict[str, tuple[str, ...]] = {
    "state_dir_moved@p/copy|none": ("repro --explain", _DECISIONS),
    "cache_overlap@p/copy|none": ("repro --dry-run --json", _STATUS),
    "own_mount_store@p/copy|none": ("leave-out --dry-run --json",),
    "missing_tracked_unread@p/copy|none": ("repro --explain",),
    "missing_tracked_output@p/copy|none": ("repro --dry-run --json",),
    "missing_tracked_read@p/reada|none": ("leave-out --dry-run --json",),
    "missing_input@p/other|none": ("repro --explain", _STATUS),
    "uncached@p/grow|none": ("repro --dry-run --json",),
    "restart_proof@p/grow|none": ("leave-out --dry-run --json", _DECISIONS),
    "resource_over@p/copy|none": ("repro --explain",),
    "resource_lowered@p/other|none|resources-lower": ("repro --dry-run --json",),
    "params_unknown_key@p/copy|none": ("leave-out --dry-run --json", _STATUS),
    "params_unknown_field@p/cut@a|none": ("repro --explain", _DECISIONS),
    "instance_restart_proof@p/cut@a|none": (
        "repro --dry-run --json",
        "leave-out --dry-run --json",
    ),
    "instance_uncached@p/cut@a|none": ("repro --explain", _DECISIONS),
    "listing_missing@p/cut|none": ("leave-out --dry-run --json", _STATUS),
    "listing_unreadable@p/cut|none": ("repro --dry-run --json", _DECISIONS),
    "instance_value_rejected@p/cut@a|none": ("repro --explain", "leave-out --dry-run --json"),
    "fifo@p/reada|none|checkout-missing": ("repro --dry-run --json",),
    "socket@p/reada|none|checkout-missing": ("repro --explain",),
    "symlink_to_fifo@p/reada|none|checkout-missing": ("leave-out --dry-run --json",),
    "object_missing@p/reada|none|checkout-missing": ("repro --dry-run --json", _STATUS),
    "object_unreadable@p/reada|none|checkout-missing": ("repro --explain",),
    "listing_unavailable@p/scan|none|checkout-missing": ("leave-out --dry-run --json",),
    "restore_target_read_only@p/reada|none|checkout-missing": ("repro --dry-run --json",),
    "register_read_only_copy@p/reada|none|checkout-missing": ("repro --explain", _STATUS),
    "register_read_only_no_copy@p/reada|none|checkout-missing": ("leave-out --dry-run --json",),
    "unknown_target@p/nosuch|given": ("run --dry-run --json", _STATUS, _DECISIONS),
    "mapped_target_run@p/cut|given": ("run --dry-run --json", "run --explain"),
    "malformed_resources@p/copy|none|resources-malformed": ("repro --dry-run --json", _DECISIONS),
    "resource_over@p/make+resource_over@p/score|reversed": (
        "repro --dry-run --json",
        "run --explain",
    ),
    "uncached@p/grow+instance_restart_proof@p/cut@a|given|allow-uncached": (
        "run --dry-run --json",
        "leave-out --dry-run --json",
    ),
    "resource_over@p/copy+params_unknown_key@p/copy|none|resources-lift": (_STATUS, _DECISIONS),
    "instance_restart_proof@p/cut@a|none|force,keep-going": (
        "repro --dry-run --json",
        "leave-out --dry-run --json",
    ),
}
"""The surfaces each fixed case run in this process reads in the normal test job, by the case.
Those `pivot status --json` and ``stage_decisions`` refuse read them; the expansion refusals read
the leave-out dry run, which keeps going past them."""

_PROCESS_PARTS: dict[str, tuple[str, ...]] = {
    "resource_over@p/copy|given": ("repro --dry-run --json", "leave-out --dry-run --json"),
    "uncached@p/grow|given|allow-uncached": (
        "repro --explain",
        "run --dry-run --json",
        "run --explain",
    ),
}
"""The predictions each case run as processes reads in the normal test job, by the case."""

_SEEDED = set(helpers.seeded_cases(_FULL, []))
"""The cases of the range ``PIVOT_DIFFERENTIAL_SEEDS`` names, each read on every surface."""


def _every(case: start_agreement_cases.Case) -> tuple[str, ...]:
    """Each surface of ``case`` (``_SURFACES``): `pivot run`'s only where it names targets."""
    shown = {surface.name for surface in _predictions(case).values()}
    return tuple(name for name in _SURFACES if name in shown or name in (_STATUS, _DECISIONS))


def _part(case: start_agreement_cases.Case) -> tuple[str, ...]:
    """The surfaces ``case``, run in this process, reads: each one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    return _every(case) if case in _SEEDED else _PARTS[str(case)]


def _process_part(case: start_agreement_cases.Case) -> tuple[str, ...]:
    """The predictions ``case``, run as processes, reads: each one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PROCESS_PARTS``)."""
    if case in _SEEDED:
        return tuple(surface.name for surface in _predictions(case).values())
    return _PROCESS_PARTS[str(case)]


def _groups_read(
    case: start_agreement_cases.Case,
    part: tuple[str, ...],
    *also: start_agreement_cases.Group,
) -> list[start_agreement_cases.Group]:
    """The runs of ``case`` (``_groups``) that ``part`` reads, a run for each prediction of it,
    and each run of ``also``."""
    read = {*also, *(s.group for s in _predictions(case).values() if s.name in part)}
    return [group for group in _groups(case) if group in read]


class _Seen(NamedTuple):
    """How a command ended, read from it alone."""

    exit_code: int
    error: str | None
    """The class of the error it raised (``_raised``)."""
    message: str
    """Its stderr from its last ``Error:`` line on, each root read as ``<root>``."""
    before_any_stage: bool
    """It raised an error before it showed anything (a prediction: ``_shown``), or before it
    started or completed a stage or reported its result (a run: ``_reported``)."""


def _error_parts(
    result: click.testing.Result, roots: Sequence[pathlib.Path]
) -> tuple[str | None, str]:
    return (
        _class_name(_raised(result)),
        keep_going_agreement._error(result.stderr, _longest_first(roots)),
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
    error, message = _error_parts(result, roots)
    return _Seen(result.exit_code, error, message, error is not None and not _shown(result))


def _seen_run(result: click.testing.Result, roots: Sequence[pathlib.Path]) -> _Seen:
    error, message = _error_parts(result, roots)
    return _Seen(
        result.exit_code, error, message, error is not None and not _reported(_events(result))
    )


type _State = tuple[dict[str, tuple[str, str | None]], list[RunManifest], list[Any]]


def _state_of(root: pathlib.Path) -> _State:
    """Each entry under project ``root``, by its path there, with its type and permissions and
    a digest of its bytes (a symlink's target; none where this user cannot read it, or for any
    other entry), then the runs and run-cache rows its state database records. Left out: the
    bytecode Python writes as it imports a pipeline.py a case changed (``__pycache__``), and the
    state database's own files, where a read saves the file hashes it made best-effort
    (``status._save_file_hashes``)."""
    entries = dict[str, tuple[str, str | None]]()
    for path in root.rglob("*"):
        relpath = path.relative_to(root)
        if "__pycache__" in relpath.parts or relpath.parts[:2] == (".pivot", "state.lmdb"):
            continue
        mode = path.lstat().st_mode
        held = None
        if stat.S_ISLNK(mode):
            held = os.readlink(path)
        elif stat.S_ISREG(mode) and os.access(path, os.R_OK):
            held = hashlib.sha256(path.read_bytes()).hexdigest()
        entries[str(relpath)] = (stat.filemode(mode), held)
    with state.StateDB(root / ".pivot", readonly=True) as db:
        return entries, db.list_runs(), db.list_run_cache_rows()


def _writes(who: str, root: pathlib.Path, before: _State) -> list[str]:
    """What ``who`` wrote in ``root`` since ``before`` (``_state_of``)."""
    after = _state_of(root)
    changed = sorted(
        path
        for path in before[0].keys() | after[0].keys()
        if before[0].get(path) != after[0].get(path)
    )
    found = [
        f"{who} writes {path}: {before[0].get(path)} -> {after[0].get(path)}" for path in changed
    ]
    if before[1:] != after[1:]:
        found.append(f"{who} writes a run or a run-cache row in the state database")
    return found


# =============================================================================
# Comparing them
# =============================================================================


def _flat(text: str, roots: Sequence[pathlib.Path]) -> str:
    """``text`` with each root read as ``<root>`` and each run of whitespace as one space."""
    return " ".join(keep_going_agreement._normal(text, _longest_first(roots)).split())


class _Row(NamedTuple):
    """A stage's row as a prediction shows it."""

    outcome: str
    run_key: str | None
    reason: str
    """Its reason, as ``_flat`` reads it."""
    waits_on: list[str] | None
    """Its ``waits_on``, where a JSON row carries the field."""
    document: dict[str, Any] | None
    """A JSON row whole, its reason with each root read as ``<root>``."""


# What follows a row's reason in `--explain` (``cli.console.Console``): a list of its changes,
# or the summary after the last row; a reason holds blank lines of its own
_AFTER_REASON = re.compile(r"  [A-Z][\w ]*:$|Summary: ")


def _explained_reasons(stderr: str) -> dict[str, str]:
    """The reason of each `--explain` row: its ``Reason:`` line and the lines of the reason
    after it, up to the row's list of changes, the next row or the summary."""
    found = dict[str, str]()
    for block in re.split(r"(?:^|\n)Stage: ", stderr)[1:]:
        name, _, body = block.partition("\n")
        lines = body.splitlines()
        starts = [index for index, line in enumerate(lines) if line.startswith("  Reason: ")]
        if not starts:
            continue
        reason = [lines[starts[0]].removeprefix("  Reason: ")]
        for line in lines[starts[0] + 1 :]:
            if _AFTER_REASON.match(line):
                break
            reason.append(line)
        found[name] = "\n".join(reason)
    return found


def _rows(
    surface: _Surface, result: click.testing.Result, roots: Sequence[pathlib.Path]
) -> dict[str, _Row]:
    """The stage rows a prediction shows: each JSON row, or each `--explain` row as
    ``test_skip_decision_agreement._text_rows`` reads it, with its reason."""
    if surface.text:
        reasons = _explained_reasons(result.stderr)
        return {
            name: _Row(seen.outcome, seen.run_key, _flat(reasons.get(name, ""), roots), None, None)
            for name, seen in agreement._text_rows(result.stderr).items()
        }
    if not result.stdout.strip():
        return {}
    ordered = _longest_first(roots)
    return {
        name: _Row(
            row["outcome"],
            row["run_key"],
            _flat(row["reason"], roots),
            row["waits_on"] if "waits_on" in row else None,
            {**row, "reason": keep_going_agreement._normal(row["reason"], ordered)},
        )
        for name, row in json.loads(result.stdout)["stages"].items()
    }


type _Decision = tuple[str, str | None]
"""An outcome and its run key."""

type _Waiting = dict[str, dict[str, _Decision]]
"""For each mapped stage ``stage_decisions`` names waiting, the decision it names each of its
instances once the stages it waits on have run (``_once_ran``)."""


def _instances_ran(
    template: str, completed: Mapping[str, Mapping[str, Any]]
) -> dict[str, _Decision]:
    """The decision a run made of each instance of ``template`` it decided."""
    return {
        stage: (event["outcome"], event["run_key"])
        for stage, event in completed.items()
        if stage.startswith(f"{template}@") and "outcome" in event
    }


def _shown_disagreements(  # noqa: C901 - one rule for each kind of row
    name: str,
    surface: _Surface,
    result: click.testing.Result,
    events: Sequence[Mapping[str, Any]],
    roots: Sequence[pathlib.Path],
    decided: Mapping[str, Mapping[str, Any]],
    waiting: _Waiting,
) -> list[str]:
    """What a prediction shows of the stages of a run that raised no error. A mapped stage shown
    waiting (``docs/cli/index.md``, "Decision fields and output words") waits, in its reason and
    in its ``waits_on`` where its row carries one, on what ``stage_decisions`` names it waiting
    on, a producer the run runs; it is shown with no instance, and each instance the run decides
    is decided as ``stage_decisions`` names it once those stages ran, where ``_once_ran`` can
    read that. Each mapped stage the run fails as it expands (a failed event with no decision) is
    shown failing with the run's reason, no run key and no instance. Each other stage the run
    decides is shown with the run's outcome and run key, and the run's reason where it cannot
    run; or waiting on a stage upstream of it, as it is run or skipped once that stage has run.
    Each mapped stage shown failing as it expands is one the run does not expand, and each other
    stage shown is one the run reports (a ``stage_complete`` event): a stage it leaves out is
    shown by neither."""
    found = list[str]()
    rows = _rows(surface, result, roots)
    completed = {event["stage"]: event for event in events if event["type"] == "stage_complete"}
    expanded = {event["template"] for event in events if event["type"] == "stages_expanded"}
    waits = set[str]()
    for template in start_agreement_cases.INSTANCES:
        row = rows.get(template)
        if row is None or row.outcome != "waits":
            continue
        waits.add(template)
        named = decided[template]["waits_on"] if template in decided else None
        producers = agreement._waits(row.reason)
        if producers != named or row.waits_on not in (None, named):
            found.append(
                f"{name} shows {template} waiting on {producers} (waits_on {row.waits_on}); "
                + f"stage_decisions names {decided.get(template)}"
            )
        if not any(completed.get(producer, {}).get("status") == "ran" for producer in producers):
            found.append(
                f"{name} shows {template} waiting on {producers}; the run runs none of them"
            )
        instances = [stage for stage in rows if stage.startswith(f"{template}@")]
        if instances:
            found.append(f"{name} shows {instances}, of {template}, which it shows waiting")
        if template not in waiting:
            continue
        ran = _instances_ran(template, completed)
        expected = waiting[template]
        if any(expected.get(stage) != decision for stage, decision in ran.items()):
            found.append(
                f"the run {name} predicts decides {ran} of {template}; stage_decisions, once "
                + f"{producers} ran, names {expected}"
            )
    ordered = _longest_first(roots)
    for template, event in completed.items():
        if template in waits or event["status"] != "failed" or "outcome" in event:
            continue
        reason = event["reason"]
        row = rows.get(template)
        instances = [stage for stage in rows if stage.startswith(f"{template}@")]
        if instances:
            found.append(f"{name} shows {instances}, of {template}, which the run fails: {reason}")
        failing = ("cannot_run", None, _flat(reason, roots))
        document = helpers.refused_row(keep_going_agreement._normal(reason, ordered))
        if row is None or row[:3] != failing or row.document not in (None, document):
            found.append(f"{name} shows {template} as {row}; the run fails it: {reason}")
    for stage, event in completed.items():
        if "outcome" not in event or stage.partition("@")[0] in waits:
            continue
        decision = (event["outcome"], event["run_key"])
        row = rows.get(stage)
        if row is None:
            found.append(f"{name} shows no row for {stage}; the run decides it {decision}")
        elif row.outcome == "waits":
            if event["status"] not in ("ran", "skipped"):
                found.append(f"{name} shows {stage} waiting; the run {event['status']} it")
        elif (row.outcome, row.run_key) != decision or (
            row.outcome == "cannot_run" and row.reason != _flat(event["reason"], roots)
        ):
            found.append(
                f"{name} shows {stage} as {row}; the run decides it {decision}: {event['reason']}"
            )
    for template, row in rows.items():
        refused = row.outcome == "cannot_run" and row.run_key is None
        if template in expanded and refused and not any(s.startswith(f"{template}@") for s in rows):
            found.append(f"{name} shows {template} failing; the run expands it")
    unreported = [stage for stage in rows if stage not in completed and stage not in waits]
    if unreported:
        found.append(f"{name} shows {unreported}, which the run does not report")
    return found


def _disagreements(
    case: start_agreement_cases.Case,
    predicted: Mapping[str, click.testing.Result],
    ran: Mapping[start_agreement_cases.Group, click.testing.Result],
    roots: Sequence[pathlib.Path],
    decided: Mapping[str, Mapping[str, Any]],
    waiting: _Waiting,
) -> list[str]:
    """Each way a prediction of ``case`` ends otherwise than its run (the module's docstring)."""
    found = list[str]()
    surfaces = _predictions(case)
    ordered = _longest_first(roots)
    for name, result in predicted.items():
        surface = surfaces[name]
        run = ran[surface.group]
        command = f"`pivot {' '.join(_group_argv(case, surface.group))} --jsonl`"
        warned = [
            keep_going_agreement._normal("\n".join(helpers.skipping_lines(each.stderr)), ordered)
            for each in (result, run)
        ]
        if warned[0] != warned[1]:
            found.append(f"{name} warns {warned[0]!r}; its run, {command}, warns {warned[1]!r}")
        seen = _seen_prediction(result, roots)
        run_seen = _seen_run(run, roots)
        expected = run_seen if run_seen.error is not None else _Seen(0, None, "", False)
        if seen != expected:
            found.append(f"{name} ends as {seen}; its run, {command}, ends as {run_seen}")
        elif not seen.before_any_stage:
            found += _shown_disagreements(
                name, surface, result, _events(run), roots, decided, waiting
            )
    return found


type _Refusal = tuple[str | None, str]
"""The class of an error and its whole message, each root read as ``<root>``."""


def _refusal_of(error: BaseException | None, roots: Sequence[pathlib.Path]) -> _Refusal | None:
    """The class of ``error`` and its text, each root read as ``<root>``; an exception group of
    one error reads as that error, as ``_class_name`` reads it."""
    while isinstance(error, BaseExceptionGroup):
        members = cast("tuple[BaseException, ...]", error.exceptions)
        if len(members) != 1:
            break
        error = members[0]
    if error is None:
        return None
    return _class_name(error), keep_going_agreement._normal(str(error), _longest_first(roots))


def _shown_refusal(result: click.testing.Result, roots: Sequence[pathlib.Path]) -> _Refusal | None:
    """The class of the error a command raised and its message as its stderr shows it."""
    error, message = _error_parts(result, roots)
    return None if error is None else (error, message)


def _decided_refusal(
    decided: list[dict[str, Any]] | exceptions.PivotError, roots: Sequence[pathlib.Path]
) -> _Refusal | None:
    return None if isinstance(decided, list) else _refusal_of(decided, roots)


def _status_disagreements(
    case: start_agreement_cases.Case,
    status: click.testing.Result | None,
    decided: list[dict[str, Any]] | exceptions.PivotError,
    roots: Sequence[pathlib.Path],
    alone: Mapping[start_agreement_cases.Cause, tuple[_Refusal | None, _Refusal | None]],
    ran: Mapping[start_agreement_cases.Group, click.testing.Result],
    *,
    reads_decisions: bool,
) -> list[str]:
    """`pivot status --json` (``status``, where the case reads it) and ``stage_decisions``
    (where ``reads_decisions``) refuse a case exactly when one of its causes is a kind they
    refuse (``Kind.status_refuses``, ``Kind.decisions_refuse``). A case of one cause each
    refuses with the error, class and whole message of a run of the case (of ``ran``): status
    as that run's stderr shows it, ``stage_decisions`` as that run raised it. A case of two each
    refuses with what it gives one such cause alone (``alone``: of each cause of a pair, what
    status and ``stage_decisions`` refuse it with alone, with the case's targets, the causes in
    params.yaml together, ``_refused_alone``); which of two such causes each meets first is no
    rule. Where neither refuses they name each stage's outcome alike."""
    kinds = start_agreement_cases.KINDS
    status_refusal = None if status is None else _shown_refusal(status, roots)
    decided_refusal = _decided_refusal(decided, roots)
    of_runs = (
        [_shown_refusal(run, roots) for run in ran.values()],
        [_refusal_of(_raised(run), roots) for run in ran.values()],
    )
    found = list[str]()
    for refusal, index, who, read in (
        (status_refusal, 0, "pivot status --json", status is not None),
        (decided_refusal, 1, "stage_decisions", reads_decisions),
    ):
        if not read:
            continue
        refusing = [
            cause
            for cause in case.causes
            if (kinds[cause.kind].status_refuses, kinds[cause.kind].decisions_refuse)[index]
        ]
        given = (
            of_runs[index] if len(case.causes) == 1 else [alone[cause][index] for cause in refusing]
        )
        if refusing and (refusal is None or refusal not in given):
            found.append(f"{who} gives {refusal!r}; it must give one of {given!r}")
        if not refusing and refusal is not None:
            found.append(f"{who} refuses with {refusal!r}; it takes none of these refusals")
    if status is None:
        return found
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


def _decision_disagreements(
    case: start_agreement_cases.Case,
    decided: Mapping[str, Mapping[str, Any]],
    waiting: _Waiting,
    run: click.testing.Result,
    roots: Sequence[pathlib.Path],
) -> list[str]:
    """``stage_decisions`` of the case's targets, with ``force`` where the case forces
    (``_decided_as_run``), names the outcome and run key of each stage `pivot repro` decides,
    and the run's reason where it cannot run; a stage it names waiting, the run runs or skips
    once the stages it waits on have run, and each instance of a mapped stage it names waiting
    the run decides as ``stage_decisions`` names it once they have, where ``waiting`` reads that
    (``_once_ran``). It restores no tracked path, so a run with ``--checkout-missing`` is not held
    to it, nor a run with ``--allow-uncached-incremental``, which keeps an instance's incremental
    output the cache lacks that ``stage_decisions``, predicting a run without that option,
    refuses."""
    if "checkout-missing" in case.flags or "allow-uncached" in case.flags:
        return []
    waits = {
        template
        for template in start_agreement_cases.INSTANCES
        if template in decided and decided[template]["outcome"] == "waits"
    }
    found = list[str]()
    for event in _events(run):
        if event["type"] != "stage_complete" or "outcome" not in event:
            continue
        stage = event["stage"]
        decision = (event["outcome"], event["run_key"])
        template = stage.partition("@")[0]
        row = decided.get(stage)
        if template in waits:
            if template not in waiting:
                continue
            expected = waiting[template].get(stage)
            if expected != decision:
                found.append(
                    f"stage_decisions names {stage} {expected} once {template}'s producers ran; "
                    + f"the run decides it {decision}"
                )
        elif row is None:
            found.append(f"stage_decisions names no {stage}; the run decides it {decision}")
        elif row["outcome"] == "waits":
            if event["status"] not in ("ran", "skipped"):
                found.append(f"stage_decisions names {stage} waiting; the run {event['status']} it")
        elif (row["outcome"], row["run_key"]) != decision or (
            row["outcome"] == "cannot_run"
            and _flat(row["reason"], roots) != _flat(event["reason"], roots)
        ):
            found.append(
                f"stage_decisions names {stage} {row}; the run decides it {decision}: "
                + event["reason"]
            )
    return found


def _proven(case: start_agreement_cases.Case) -> start_agreement_cases.Cause | None:
    """The cause of ``case`` where it is that cause alone on its default subject, in its first
    target mode, with no flag but those it needs: the case whose run ``Kind.alone`` describes."""
    if len(case.causes) != 1:
        return None
    (cause,) = case.causes
    kind = start_agreement_cases.KINDS[cause.kind]
    first = start_agreement_cases.target_modes(case.causes)[0]
    if (cause.subject, case.targets, case.flags) != (kind.subjects[0], first, kind.needs):
        return None
    return cause


def _alone_problems(
    case: start_agreement_cases.Case,
    ran: Mapping[start_agreement_cases.Group, click.testing.Result],
    run_roots: Mapping[start_agreement_cases.Group, pathlib.Path],
) -> list[str]:
    """Where ``case`` proves its cause (``_proven``), its run does what ``Kind.alone`` says, so
    no case passes on a cause it did not set up: it refuses at its start with the error
    ``Kind.refusal`` names, whose message names what the cause changes; fails the cause's mapped
    stage as it expands; decides the cause's stage cannot run; or restores the cause's tracked
    path as a regular file, and, where it restores it as a copy, as a file of its own, no link to
    its cache object."""
    cause = _proven(case)
    if cause is None:
        return []
    kind = start_agreement_cases.KINDS[cause.kind]
    group, effect = kind.alone
    result = ran[group]
    events = _events(result)
    seen = _seen_run(result, list(run_roots.values()))
    stage = cause.subject.partition("@")[0]
    match effect:
        case "start":
            error, names = kind.refusal
            named = names.format(
                subject=cause.subject,
                stage=stage,
                tracked=f"<root>/{_TRACKED.get(cause.subject, '')}",
                tracked_directory=f"<root>/{posixpath.dirname(_TRACKED.get(cause.subject, ''))}",
                input=_INPUT_OF.get(stage, ""),
            )
            done = seen.before_any_stage and seen.error == error and named in seen.message
        case "expansion":
            done = any(
                event["type"] == "stage_complete"
                and event["stage"] == stage
                and event["status"] == "failed"
                and "outcome" not in event
                for event in events
            )
        case "decision":
            done = any(
                event["type"] == "stage_complete"
                and event.get("outcome") == "cannot_run"
                and (
                    event["stage"] == cause.subject
                    or event["stage"].startswith(f"{cause.subject}@")
                )
                for event in events
            )
        case "restored" | "copied":
            path = _tracked(run_roots[group], cause.subject)
            restored = os.lstat(path) if os.path.lexists(path) else None
            done = (
                seen.error is None
                and restored is not None
                and stat.S_ISREG(restored.st_mode)
                and (effect == "restored" or restored.st_nlink == 1)
            )
    if done:
        return []
    return [f"{cause} alone: the {group} run does not end in {effect} ({seen})"]


def _report(
    case: start_agreement_cases.Case,
    found: list[str],
    outputs: Mapping[str, click.testing.Result],
    roots: Sequence[pathlib.Path],
) -> str:
    """What a failure prints: the case, how to run it again, each disagreement, and each
    command's output."""
    index = _INDEX[case]
    user = "a user who is not root" if _LOCKED_OUT else "root"
    shown = "".join(
        f"--- pivot {name} (exit {result.exit_code}, raised {_class_name(_raised(result))})\n"
        + keep_going_agreement._normal(result.stdout + result.stderr, _longest_first(roots))
        for name, result in outputs.items()
    )
    return (
        f"case {case}: {len(found)} disagreements; run it again with "
        + f"{helpers.SEEDS_VARIABLE}={index}:{index + 1} as {user}\n"
        + "".join(f"  - {problem}\n" for problem in found)
        + shown
    )


# =============================================================================
# The tests
# =============================================================================


def _decided(
    case: start_agreement_cases.Case, root: pathlib.Path, targets: Sequence[str], *, force: bool
) -> list[dict[str, Any]] | exceptions.PivotError:
    """``stage_decisions`` of ``targets`` in ``root``, with ``force``, with ``case``'s causes, of
    the pipeline loaded as a command loads it, the ``after_load`` hook called on it; or the error
    the load or the call raises."""
    with contextlib.chdir(root), _around(case, root) as after_load, api.project_scope(root):
        project._project_root_cache = None
        try:
            pipeline = discovery.discover_pipeline(project_root=root)
            assert pipeline is not None
            if after_load is not None:
                after_load(pipeline)
            return [
                dict(row)
                for row in api.stage_decisions(pipeline, list(targets) or None, force=force)
            ]
        except exceptions.PivotError as error:
            return error


def _decided_as_run(
    case: start_agreement_cases.Case,
    root: pathlib.Path,
    decided: list[dict[str, Any]] | exceptions.PivotError,
) -> dict[str, dict[str, Any]]:
    """Each row of ``stage_decisions`` of `pivot repro` of ``case`` in ``root``, by its stage:
    ``decided`` (without ``force``) or, where the case forces, with ``force``; none where it
    refuses."""
    if "force" in case.flags:
        decided = _decided(case, root, case.target_names(), force=True)
    return {} if isinstance(decided, exceptions.PivotError) else {r["stage"]: r for r in decided}


def _once_ran(
    case: start_agreement_cases.Case,
    base: pathlib.Path,
    scratch: pathlib.Path,
    decided: Mapping[str, Mapping[str, Any]],
) -> _Waiting:
    """For each mapped stage ``decided`` names waiting, the decision ``stage_decisions`` of the
    whole pipeline, without ``force``, names each of its instances in a copy of ``base`` under
    ``scratch`` with ``case``'s causes set up, once the stages it waits on have run there with
    the case's flags, in leave-out mode, which runs them where another cause of the case makes
    `pivot repro` of them refuse; where the case forces, as ``_as_forced`` reads it. A forced case
    with a restart proof beside one of a mapped stage's instance locks leaves that mapped stage
    out: a plan without ``force`` refuses it at its expansion on that proof, so it names no
    instance to read, and a plan with ``force`` forces its producers again, so it waits."""
    found: _Waiting = {}
    forced = "force" in case.flags
    flags = [arg for arg in case.flag_args() if arg != "--keep-going"]
    for template in start_agreement_cases.INSTANCES:
        if forced and any(
            cause.kind == "instance_restart_proof" and cause.subject.partition("@")[0] == template
            for cause in case.causes
        ):
            continue
        if template not in decided or decided[template]["outcome"] != "waits":
            continue
        root = scratch / "producers-ran"
        _prepare(case, base, root)
        producers = decided[template]["waits_on"]
        _invoke(root, ["repro", "--all", "--keep-going", *producers, *flags], case)
        after = _decided(case, root, [], force=False)
        rows = [] if isinstance(after, exceptions.PivotError) else after
        found[template] = {
            row["stage"]: _as_forced((row["outcome"], row["run_key"]), forced=forced)
            for row in rows
            if row["stage"].startswith(f"{template}@")
        }
    return found


def _as_forced(decision: _Decision, *, forced: bool) -> _Decision:
    """The decision a forced run makes of an instance that ``stage_decisions``, without
    ``force``, decides as ``decision`` once its producer has run: its outcome is `run`, as
    ``--force`` reruns each stage (``pivot repro --help``), and its run key the one
    ``stage_decisions`` names, which ``force`` leaves as it is. An instance with no run key
    (``cannot_run`` for what it reads) is decided so with ``force`` too. ``stage_decisions``
    names no forced instance itself: with ``force`` it forces the producer again, and names the
    mapped stage waiting again, and single-stage mode refuses an instance."""
    return ("run", decision[1]) if forced and decision[1] is not None else decision


class _ProcessError(Exception):
    """An error a command run as a process of its own ended with: its class does not reach this
    process, so its message (``_error_parts``) stands for it."""


def _process(root: pathlib.Path, home: pathlib.Path, argv: Sequence[str]) -> click.testing.Result:
    """`pivot <argv>` in project ``root``, a process of its own (``helpers.run_pivot``), read as
    a command run in this process is (``_invoke``): an `Error:` line it ends with, exiting
    non-zero, stands for the error it raised (``_ProcessError``)."""
    proc = helpers.run_pivot(root, home, *argv)
    message = keep_going_agreement._error(proc.stderr, ())
    return click.testing.Result(
        runner=click.testing.CliRunner(),
        stdout_bytes=proc.stdout.encode(),
        stderr_bytes=proc.stderr.encode(),
        output_bytes=(proc.stdout + proc.stderr).encode(),
        return_value=None,
        exit_code=proc.returncode,
        exception=_ProcessError(message) if message and proc.returncode else None,
    )


def _refused_alone(
    case: start_agreement_cases.Case, base: pathlib.Path, scratch: pathlib.Path
) -> tuple[
    dict[start_agreement_cases.Cause, tuple[_Refusal | None, _Refusal | None]],
    list[pathlib.Path],
]:
    """What `pivot status --json` and ``stage_decisions`` refuse each cause of ``case`` with
    that status or ``stage_decisions`` refuses (``Kind.status_refuses``,
    ``Kind.decisions_refuse``), set up alone in a copy of ``base`` under ``scratch``, with the
    case's targets; and the root of each copy. The causes set in params.yaml, which
    ``engine.start``'s params step refuses (``start._params``), are set up together: every reader
    loads the file whole and refuses it with one error naming each problem."""
    targets = case.target_names()
    kinds = start_agreement_cases.KINDS
    refusing = [
        cause
        for cause in case.causes
        if kinds[cause.kind].status_refuses or kinds[cause.kind].decisions_refuse
    ]
    params = tuple(c for c in refusing if start._params in kinds[c.kind].steps)
    groups = [(c,) for c in refusing if c not in params] + ([params] if params else [])
    found = dict[start_agreement_cases.Cause, tuple[_Refusal | None, _Refusal | None]]()
    roots = list[pathlib.Path]()
    for index, group in enumerate(groups):
        alone = case._replace(causes=group)
        root = scratch / f"alone-{index}"
        _prepare(alone, base, root)
        roots.append(root)
        status = _invoke(root, ["status", *targets, "--json"], alone)
        refusals = (
            _shown_refusal(status, [root]),
            _decided_refusal(_decided(alone, root, targets, force=False), [root]),
        )
        found.update(dict.fromkeys(group, refusals))
    return found, roots


@pytest.mark.parametrize(
    ("case", "part"),
    [
        pytest.param(case, _part(case), id=str(case))
        for case in helpers.seeded_cases(_FULL, start_agreement_cases.fixed(locked_out=_LOCKED_OUT))
    ],
)
def test_each_prediction_refuses_or_fails_exactly_as_its_run_does(
    case: start_agreement_cases.Case,
    part: tuple[str, ...],
    tmp_path: pathlib.Path,
    base_project: pathlib.Path,
) -> None:
    """On ``case``, each prediction of ``part`` (``_SURFACES``), on its run's copy, writes
    nothing there and ends as its run; `pivot status --json` and ``stage_decisions``, each where
    ``part`` holds it, write nothing, refuse with the run's error and name its decisions; and a
    cause alone does what its kind says (the module's docstring). `pivot repro` runs, and
    ``stage_decisions`` reads its copy, whatever ``part`` holds: a prediction that shows a mapped
    stage waiting names what ``stage_decisions`` names it waiting on (``_shown_disagreements``).
    """
    proven = _proven(case)
    alone_group = () if proven is None else (start_agreement_cases.KINDS[proven.kind].alone[0],)
    run_roots: dict[start_agreement_cases.Group, pathlib.Path] = {
        group: tmp_path / group for group in _groups_read(case, part, "repro", *alone_group)
    }
    for root in run_roots.values():
        _prepare(case, base_project, root)
    roots = list(run_roots.values())
    targets = case.target_names()
    repro_root = run_roots["repro"]
    reads_decisions = _DECISIONS in part

    written = list[str]()
    predicted = dict[str, click.testing.Result]()
    for name, surface in _predictions(case).items():
        if surface.name not in part:
            continue
        before = _state_of(run_roots[surface.group])
        predicted[name] = _invoke(run_roots[surface.group], surface.argv, case)
        written += _writes(name, run_roots[surface.group], before)
    status = None
    if _STATUS in part:
        before = _state_of(repro_root)
        status = _invoke(repro_root, ["status", *targets, "--json"], case)
        written += _writes("pivot status --json", repro_root, before)
    before = _state_of(repro_root) if reads_decisions else None
    decided = _decided(case, repro_root, targets, force=False)
    as_run = _decided_as_run(case, repro_root, decided)
    if before is not None:
        written += _writes("stage_decisions", repro_root, before)
    waiting = _once_ran(case, base_project, tmp_path, as_run)
    alone, alone_roots = (
        _refused_alone(case, base_project, tmp_path)
        if len(case.causes) > 1 and (status is not None or reads_decisions)
        else ({}, [])
    )
    ran: dict[start_agreement_cases.Group, click.testing.Result] = {
        group: _invoke(root, [*_group_argv(case, group), "--jsonl"], case)
        for group, root in run_roots.items()
    }

    found = [
        *written,
        *_disagreements(case, predicted, ran, roots, as_run, waiting),
        *_status_disagreements(
            case,
            status,
            decided,
            [*roots, *alone_roots],
            alone,
            ran,
            reads_decisions=reads_decisions,
        ),
        *(
            _decision_disagreements(case, as_run, waiting, ran["repro"], roots)
            if reads_decisions
            else []
        ),
        *_alone_problems(case, ran, run_roots),
    ]
    outputs = {
        **predicted,
        **({} if status is None else {"status --json": status}),
        **{
            " ".join([*_group_argv(case, group), "--jsonl"]): result
            for group, result in ran.items()
        },
    }
    assert not found, _report(case, found, outputs, roots)


@pytest.mark.parametrize(
    ("case", "part"),
    [
        pytest.param(case, _process_part(case), id=str(case))
        for case in start_agreement_cases.processes()
    ],
)
def test_each_prediction_run_as_a_process_ends_as_its_run_does(
    case: start_agreement_cases.Case,
    part: tuple[str, ...],
    tmp_path: pathlib.Path,
    base_project: pathlib.Path,
) -> None:
    """On ``case``, each prediction of ``part`` (``_SURFACES``), a process of its own on its
    run's copy, writes nothing there and ends as its run, a process of its own too: with its
    `Skipping:` lines, exit code and error message, before it shows anything where the run
    starts no stage, else with the run's outcome and run key for each stage
    (``_disagreements``)."""
    home = tmp_path / "home"
    home.mkdir()
    run_roots: dict[start_agreement_cases.Group, pathlib.Path] = {
        group: tmp_path / group for group in _groups_read(case, part)
    }
    for root in run_roots.values():
        _prepare(case, base_project, root)
    roots = list(run_roots.values())

    written = list[str]()
    predicted = dict[str, click.testing.Result]()
    for name, surface in _predictions(case).items():
        if surface.name not in part:
            continue
        before = _state_of(run_roots[surface.group])
        predicted[name] = _process(run_roots[surface.group], home, surface.argv)
        written += _writes(name, run_roots[surface.group], before)
    ran: dict[start_agreement_cases.Group, click.testing.Result] = {
        group: _process(root, home, [*_group_argv(case, group), "--jsonl"])
        for group, root in run_roots.items()
    }

    found = [*written, *_disagreements(case, predicted, ran, roots, {}, {})]
    outputs = {
        **predicted,
        **{
            " ".join([*_group_argv(case, group), "--jsonl"]): result
            for group, result in ran.items()
        },
    }
    assert not found, _report(case, found, outputs, roots)


def test_start_agreement_fixed_cases_cover_every_cause_pair_kind_mode_and_surface() -> None:
    """The fixed cases this user runs, those run in this process and those run as processes of
    their own, are cases of the full grid and hold between them each kind alone in the case
    whose run ``Kind.alone`` describes, each pair type, each target mode and each flag
    (``start_agreement_cases.expected_coverage``), and the full grid holds
    ``start_agreement_cases.full_coverage``, each for a user who is not root: as root, the kinds
    that need one drop out, and this fails. Each case run as processes names targets, so it has
    each of the five predictions, two as text and three as JSON, and the three runs. Each fixed
    case reads a part of its surfaces (``_PARTS``, ``_PROCESS_PARTS``): those run in this
    process that root runs too read every surface between them (``_SURFACES``), and those run as
    processes each prediction. Each step of ``engine.start.STEPS`` is reached by a kind or named
    as reached by none, with why. A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full
    grid, at least one."""
    processes = start_agreement_cases.processes()
    fixed = [*start_agreement_cases.fixed(locked_out=_LOCKED_OUT), *processes]
    full = set(_FULL)
    outside = helpers.seeded_range_outside(_FULL)
    in_process = start_agreement_cases.fixed(locked_out=True)
    predictions = set(_SURFACES) - {_STATUS, _DECISIONS}

    assert outside is None, outside
    assert [str(case) for case in fixed if case not in full] == []
    for case in processes:
        shown = sorted((surface.group, surface.text) for surface in _predictions(case).values())
        assert shown == [
            ("leave-out", False),
            ("repro", False),
            ("repro", True),
            ("run", False),
            ("run", True),
        ], case
    assert sorted(_PARTS) == sorted(str(case) for case in in_process)
    assert sorted(_PROCESS_PARTS) == sorted(str(case) for case in processes)
    for case in in_process:
        assert _PARTS[str(case)] and set(_PARTS[str(case)]) <= set(_every(case)), case
    for case in processes:
        assert _PROCESS_PARTS[str(case)] and set(_PROCESS_PARTS[str(case)]) <= predictions, case
    as_root = start_agreement_cases.fixed(locked_out=False)
    assert {surface for case in as_root for surface in _PARTS[str(case)]} == set(_SURFACES)
    assert {surface for part in _PROCESS_PARTS.values() for surface in part} == predictions
    expected = start_agreement_cases.expected_coverage(locked_out=True)
    assert sorted(expected - start_agreement_cases.covered(fixed)) == []
    planned = start_agreement_cases.full_coverage(locked_out=True)
    assert sorted(planned - start_agreement_cases.covered(_FULL)) == []
    reached = {step for kind in start_agreement_cases.KINDS.values() for step in kind.steps}
    assert reached.isdisjoint(start_agreement_cases.NOT_REACHED)
    assert reached | set(start_agreement_cases.NOT_REACHED) == set(start.STEPS)
