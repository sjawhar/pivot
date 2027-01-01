"""The project's state directory: where ``core.state_dir`` points, and Pivot's single creator of it.

Resolution reads ``<root>/.pivot/config.yaml`` through ``pivot.config_files`` only, so this module
never loads the ``pivot.config`` package. ``config.io`` imports this module for its
state-directory transitions and effective cache; nothing here imports ``pivot.config``.
"""

import contextlib
import contextvars
import copy
import errno
import logging
import os
import pathlib
import shlex
import stat
import typing
from collections.abc import Callable, Iterator, Mapping

from pivot import config_files, exceptions, project, read_warnings

if typing.TYPE_CHECKING:
    from pivot.storage.lock import DirectoryRecord
    from pivot.storage.restore_record import RestoredAt, Written
    from pivot.storage.state import StateDB
    from pivot.types import HashAndBit

logger = logging.getLogger(__name__)


class StateDirWarnings(typing.TypedDict):
    """What one invocation has already reported about the state directory."""

    # Configured state directories whose 0.5.2 lock layout was reported.
    legacy: set[pathlib.Path]
    # Effective cache directories reported as overlapping the stage-lock directory.
    cache_stage_overlap: set[tuple[pathlib.Path, pathlib.Path]]
    # Cache directories in the project reported as having no ignore file.
    unignored_caches: set[pathlib.Path]
    # Configured state directories whose stale ``.pivot`` locks were reported.
    stale: set[pathlib.Path]


# One project root's ``core.state_dir`` as a record resolved it: the directory the value names
# (``<root>/.pivot`` when it is unset), or the error that says why it cannot be used. A value
# that names a path which cannot become a directory this process writes is kept as
# ``StateDirTargetError``, with the outcome decided with the value: the stages keep their state
# in ``.pivot``, and a command that needs the configured directory falls back to ``.pivot`` too
# or keeps the path (``StateDirTargetError.fallback``), where a run refuses before any stage
# when it cannot make its state database there (``start_refusal``).
type StateDirResolution = pathlib.Path | exceptions.ConfigError | UnicodeDecodeError


class StageRunMention(typing.TypedDict):
    """One run's record of a stage in one state directory's database."""

    run_id: str
    input_hash: str
    # Whether that run ran the stage (and wrote its lock), rather than keeping or restoring it.
    ran: bool
    # The state directory whose database recorded the run.
    state_dir: str


class OrderingView(typing.TypedDict):
    """A project's run records in both of its state databases, as one record read them."""

    # The state directories whose database exists, in the order their entries are looked up.
    dirs: tuple[str, ...]
    # Each database's newest run ID when its runs were listed.
    newest: tuple[str | None, ...]
    # Each stage's runs that ran or kept it, newest first across both databases.
    mentions: dict[str, list[StageRunMention]]
    # Each database's last committed write when the view was read or last checked.
    markers: tuple[int, ...]
    # Per stage, each output's hash and executable bit, sorted, as the run-cache entry of its
    # newest run records them, from the first database that has one (None when none has). None as
    # a whole after a write that recorded no run, as during a run: the entries are then looked up
    # per stage.
    first_outputs: "dict[str, list[HashAndBit] | None] | None"


class LockOrdering(typing.TypedDict):
    """What one record keeps to tell which of a stage's two locks is current.

    A lock in both of a project's state directories is ordered by the run records of both
    databases (``lock.resolve_stage_lock_path``), except that during a run a stage whose lock
    that run wrote takes that lock. The record keeps what that reads, so a command opens each
    database at most once, lists its runs once, and, while nothing writes, orders every stage
    without a database transaction.
    """

    # Each state directory's database, opened read-only at most once per record by the process
    # that holds the entry (its ID, then the data file's inode, then the database), and closed
    # when the record ends. A replaced data file adds an entry; the last one is current.
    databases: "dict[str, list[tuple[int, int, StateDB]]]"
    # Per pair of state directories, both databases' run records (``OrderingView``). Kept while
    # neither database commits a write; listed again when either records a new run, as during a
    # ``--watch`` session.
    views: dict[tuple[str, ...], OrderingView]
    # Per lock in the configured directory: what its answer was read from (both lock files'
    # identities, both databases' last committed writes and the stage's ``written`` entry) and
    # whether the other directory's lock is the current one. A changed file, any write or a
    # changed entry reads the answer again.
    decisions: dict[str, tuple[object, bool]]
    # Per stage name, the state directory whose lock the run under way wrote for it, as the
    # engine named it (``lock.record_lock_written``): the lock there is current for the rest of
    # the run, the order comparing real paths. Set after a result's writes are applied, cleared
    # when a run starts and when it ends, so empty outside a run.
    written: dict[str, str]
    # Configured state directories with a stage whose ``.pivot`` lock is not the current one; the
    # notice naming every such lock is printed once, when the record ends.
    stale: set[pathlib.Path]
    # Per state directory, the rows its database gets when the record ends: the forms of the lock
    # files this record read as YAML (``lock_forms``), by stage name.
    forms: dict[pathlib.Path, dict[str, bytes]]


class StateDirInvocation(typing.TypedDict):
    """One invocation's state-directory record: what it resolved, and what it reported."""

    # Each project root's resolution, read from its config once per invocation, the check that
    # the path it names can be used included. Everything derived from a state directory is
    # derived from this where it is used, the default cache ``<state dir>/cache`` included
    # (``config.io.locate_cache_dir``).
    resolved: dict[pathlib.Path, StateDirResolution]
    # The directory ``locate_state_dir`` answers for a root whose ``core.state_dir`` is ``''``:
    # the fallback ``state_dir_or_default`` decided for it, once per invocation.
    fallback: dict[pathlib.Path, pathlib.Path]
    # None under --quiet and for a worker's stage: these warnings stay silent.
    reported: StateDirWarnings | None
    # A library entry point's record (``entry_invocation``): it reports only a path that cannot
    # become a directory, at its pipeline's load (``report_unusable_path_to_library``).
    library: bool
    # What ordering a stage's two locks needs, kept for the whole record
    # (``lock.resolve_stage_lock_path``).
    lock_ordering: LockOrdering
    # Per lock file decoded for the directory outputs it records (``lock.recorded_directories``):
    # the file's identity when it was decoded (device, inode, size, change time) and what it
    # records. A file whose identity changed is decoded again, as during a ``--watch`` session.
    recorded_locks: "dict[str, tuple[tuple[int, int, int, int], tuple[DirectoryRecord, ...]]]"
    # The listed caches a naming step of this record could not reach and already warned about
    # (``first_unreachable_cache_report``).
    unreachable_caches: set[str]
    # Per project root, the cache root ``config.make_dirs`` found for it (None when its config
    # names none it can use) and whether that root was seen to exist: a shard below an existing
    # cache then costs no second resolution. Forgotten with the resolutions
    # (``clear_state_dir_cache``).
    cache_roots: dict[pathlib.Path, tuple[pathlib.Path | None, bool]]
    # Per project root, the refusal of a run before any stage on its state directory, or None
    # (``start_refusal``), decided once per record and forgotten with the resolutions.
    refusals: dict[pathlib.Path, exceptions.StateDirTargetError | OSError | None]
    # The directories ``config.make_dirs`` made or found during this record's run, by
    # ``os.fspath``, which it then makes no more: an open, create or listing in one that finds it
    # gone, another process having removed it, makes it again (``config.again_in_made_dir``). The
    # run forgets them once its start is planned, inside the ``try`` that stops remembering them,
    # and once the outputs of an instance no plan holds are removed (``config.forget_made_dirs``).
    # None outside a run, before one starts here and once it ends
    # (``config.stop_remembering_made_dirs``), so a worker's stage, a command that runs no stage
    # and a make after the run each read the disk.
    made_dirs: set[str] | None


# Set by the CLI callback for one CLI invocation, by a worker for one stage, and by a library
# entry point that no invocation covers (``entry_invocation``): an engine run, a pipeline's load
# and each of its fingerprints, discovery, and each ``fingerprint.get_stage_fingerprint_cached``
# call. Outside one (shell completion, a low-level call such as
# ``fingerprint.get_stage_fingerprint`` by hand), every lookup reads and resolves the config
# again and nothing is reported. Nothing else in the process remembers a resolution or anything
# derived from one.
_invocation = contextvars.ContextVar[StateDirInvocation | None](
    "state_dir_invocation", default=None
)


def _reported() -> StateDirWarnings | None:
    invocation = _invocation.get()
    return None if invocation is None else invocation["reported"]


def recorded_cache_roots() -> dict[pathlib.Path, tuple[pathlib.Path | None, bool]] | None:
    """This record's cache roots, kept by ``config.make_dirs``, or None outside a record."""
    invocation = _invocation.get()
    return None if invocation is None else invocation["cache_roots"]


def recorded_made_dirs() -> set[str] | None:
    """This record's remembered directories (``config.make_dirs``), or None where none are
    remembered: outside a record, and outside a run in one."""
    invocation = _invocation.get()
    return None if invocation is None else invocation["made_dirs"]


def remember_made_dirs() -> None:
    """Remember directories in this record afresh, none yet (``config.forget_made_dirs``);
    outside a record, nothing."""
    invocation = _invocation.get()
    if invocation is not None:
        invocation["made_dirs"] = set[str]()


def stop_remembering_made_dirs() -> None:
    """Remember no directory in this record (``config.stop_remembering_made_dirs``); outside a
    record, nothing."""
    invocation = _invocation.get()
    if invocation is not None:
        invocation["made_dirs"] = None


def first_unreachable_cache_report(cache_id: str) -> bool:
    """Whether to warn now that a naming step could not reach ``cache_id``, a cache the project
    lists (``naming._warn_unreachable``): once per record that reports (a CLI invocation that is
    not ``--quiet``, a library entry point's record), at every step outside any record, and
    never in a worker's stage, whose command's own naming step reaches the same caches first."""
    invocation = _invocation.get()
    if invocation is None:
        return True
    if (invocation["reported"] is None and not invocation["library"]) or (
        cache_id in invocation["unreachable_caches"]
    ):
        return False
    invocation["unreachable_caches"].add(cache_id)
    return True


def lock_ordering() -> LockOrdering | None:
    """The current record's lock-ordering state; None outside a record."""
    invocation = _invocation.get()
    return None if invocation is None else invocation["lock_ordering"]


def recorded_locks() -> (
    "dict[str, tuple[tuple[int, int, int, int], tuple[DirectoryRecord, ...]]] | None"
):
    """The current record's lock files read for their recorded directory outputs; None outside
    a record."""
    invocation = _invocation.get()
    return None if invocation is None else invocation["recorded_locks"]


# Called with a record as it ends (``end_invocation``), before the record it replaced returns.
# ``storage.lock`` reports the stale locks the record found and closes the databases it held.
_record_end_hooks = list[Callable[["StateDirInvocation"], None]]()


def on_record_end(hook: Callable[["StateDirInvocation"], None]) -> None:
    """Call ``hook`` with each record as it ends."""
    _record_end_hooks.append(hook)


# Pivot 0.5.2's released ignore file, byte for byte, its comments included: `pivot init --force`
# warns before it overwrites a file with other bytes, so changing a line here warns every
# project made since. tests/cli/test_cli_init.py's byte test pins it.
STATE_GITIGNORE_CONTENT = """\
# Cache directory (stage outputs, file hashes)
/cache/

# State database (file hashes, generation counters)
/state.lmdb/

# Artifact and restore locks (flock files for concurrent execution)
/locks/

# Agent RPC socket (left behind by TUI and --serve sessions)
/agent.sock

# Config lock (held while editing config.yaml)
/config.yaml.lock

# Generated plots gallery (pivot plots show)
/plots/

# Key for secret params' digests in lock files; never commit it
/secret.key
"""


def control_paths(state_dir: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Persistent state and coordination entries, not regenerable galleries or stage outputs."""
    return tuple(
        state_dir / name
        for name in ("state.lmdb", "locks", "agent.sock", "config.yaml.lock", "secret.key")
    )


def resolve_state_dir_value(root: pathlib.Path, value: str) -> pathlib.Path:
    """Return the directory a ``core.state_dir`` value names, as the kernel will open it.

    Existing components are resolved, symbolic links included, so ``link/../state`` names the
    link target's sibling; ``..`` after a missing component applies to the path so far. Every
    reader and writer uses this result, never a lexical spelling of the value. A value holding a
    NUL byte names nothing the kernel can open, so it is kept as spelled
    (``state_dir_target_problem`` reports it).
    """
    if "\0" in value:
        return root / value
    return pathlib.Path(os.path.realpath(root / value))


def state_dir_for(root: pathlib.Path) -> pathlib.Path:
    """Return the state directory configured for ``root``.

    ``core.state_dir`` comes from ``<root>/.pivot/config.yaml`` only: a state directory belongs
    to one project, so a global value is ignored, and reported once per invocation when the CLI
    enabled that. A configured value is resolved with ``resolve_state_dir_value``; absent
    configuration keeps state in ``<root>/.pivot``. The ``.pivot`` marker and its configuration
    always remain at the project root. A value that cannot be used raises: ``ConfigError``
    (``EmptyStateDirError`` for ``''``), or ``UnicodeDecodeError`` for a config that is not
    UTF-8. A path that cannot become a directory is returned as the value names it, unreported:
    it is the directory configured, which ``config set`` and ``config unset`` read to tell what
    the old value leaves behind. A command that uses the state directory looks it up with
    ``locate_state_dir``, which answers and reports as the record decided. Within one
    invocation (``begin_invocation``, ``entry_invocation``), each root's config is read and
    resolved once and the record keeps the outcome, an error included, so every later lookup
    answers or raises from it; outside one, every call reads and resolves it again.
    """
    resolution = resolution_for(root)
    if isinstance(resolution, pathlib.Path):
        return resolution
    if isinstance(resolution, exceptions.StateDirTargetError):
        return resolution.path
    # A fresh copy each time, so lookups never share one exception's traceback or context.
    raise copy.copy(resolution)


def resolution_for(root: pathlib.Path) -> StateDirResolution:
    """``root``'s resolution: the record's, or read and resolved now (and kept in the record).

    A worker's record starts with its Pivot process's resolution, so it takes every answer,
    the outcome for a path that cannot be used included, from the same decision.
    """
    invocation = _invocation.get()
    resolution = None if invocation is None else invocation["resolved"].get(root)
    if resolution is None:
        resolution = _resolve_state_dir(root)
        if invocation is not None:
            invocation["resolved"][root] = resolution
    return resolution


def current_resolution(root: pathlib.Path) -> StateDirResolution:
    """``root``'s resolution read from its config now, whatever the current record holds: for a
    check that a resolution kept from earlier (a loaded pipeline's) still holds."""
    return _resolve_state_dir(root)


def _resolve_state_dir(root: pathlib.Path) -> StateDirResolution:
    """Read and resolve ``root``'s ``core.state_dir``: the directory, or why it cannot be used."""
    config_path = root / ".pivot" / "config.yaml"
    try:
        present, configured = config_files.read_config_file_value(config_path, "core.state_dir")
    except (exceptions.ConfigError, UnicodeDecodeError) as e:
        return e.with_traceback(None)
    if configured is None:
        state_dir = root / ".pivot"
    elif is_valid_state_dir_value(configured):
        state_dir = resolve_state_dir_value(root, typing.cast("str", configured))
    elif configured == "":
        return exceptions.EmptyStateDirError(f"core.state_dir in {config_path} must be a path")
    else:
        return exceptions.ConfigError(f"core.state_dir in {config_path} must be a path")

    if state_dir != root / ".pivot":
        target_problem = state_dir_target_problem(state_dir)
        if target_problem is not None:
            # An unusable local state directory owns the one warning, as an unusable value does.
            return exceptions.StateDirTargetError(
                f"{target_problem} (core.state_dir in {config_path})",
                state_dir,
                _ran_in_052(state_dir),
            )
    warn_if_global_state_dir_ignored(root, shadowed=present)
    # A usable state directory shows each problem warned about before gone, so it is named
    # again if it comes back while the files keep their state (a permission put back).
    read_warnings.forget(logger, config_path)
    entry = _nearest_existing(state_dir)
    if entry is not None:
        read_warnings.forget(logger, entry)
    return state_dir


def _nearest_existing(path: pathlib.Path) -> pathlib.Path | None:
    """The nearest of ``path`` and its parents that exists (``os.path.lexists``), or None."""
    return next((entry for entry in (path, *path.parents) if os.path.lexists(entry)), None)


def _warned_path(
    root: pathlib.Path, resolution: exceptions.ConfigError | UnicodeDecodeError
) -> pathlib.Path:
    """The file a warning that ``root``'s state directory cannot be used is about, which keys it
    (``read_warnings.warn_once``): for a path that cannot become the state directory, the
    nearest of it and its parents that exists, which the warning names
    (``state_dir_target_problem``); for a value, ``.pivot/config.yaml``."""
    if isinstance(resolution, exceptions.StateDirTargetError) and "\0" not in os.fspath(
        resolution.path
    ):
        entry = _nearest_existing(resolution.path)
        if entry is not None:
            return entry
    return root / ".pivot" / "config.yaml"


# What Pivot 0.5.2 opened under the state directory at the start of a state-using command: its
# database, and the directory of its artifact locks. 0.5.2 created each when it was missing.
_052_STATE_ENTRIES = ("state.lmdb", "locks")


def _ran_in_052(state_dir: pathlib.Path) -> bool:
    """Whether Pivot 0.5.2 ran a state-using command with ``state_dir``, which cannot be written.

    0.5.2 opened ``<state_dir>/state.lmdb`` and ``<state_dir>/locks`` there, and created each
    when it was missing, so it ran only where both are already directories it can write. Then
    its state is there and the command's work goes to ``.pivot``: the fallback. Where 0.5.2
    would have had to create one of them, it failed, and so does the command: it gets the path
    and fails where it opens it.
    """
    return all(
        os.path.isdir(state_dir / entry) and effective_access(state_dir / entry, os.W_OK | os.X_OK)
        for entry in _052_STATE_ENTRIES
    )


def resolved_state_dir(root: pathlib.Path, resolution: StateDirResolution) -> pathlib.Path:
    """The directory one resolution keeps ``root``'s state in, as ``state_dir_or_default`` does.

    The directory the value names, or the default ``<root>/.pivot`` when the value, or the path
    it names, cannot be used: the directory a pipeline loaded with this resolution records on
    its stages.
    """
    return resolution if isinstance(resolution, pathlib.Path) else root / ".pivot"


def state_dir_or_default(root: pathlib.Path, *, warn: bool = True) -> pathlib.Path:
    """The state directory of a command that 0.5.2 ran without one; nothing is created here.

    The configured directory when ``<root>/.pivot/config.yaml`` can be read, its
    ``core.state_dir`` is a path, and that path is or can become a directory this process
    writes (``state_dir_target_problem``), as the record found them when it resolved the value.
    Otherwise the default ``<root>/.pivot``. Callers that merely display stored configuration
    pass ``warn=False``; a command that reads or writes state uses the warning-enabled resolver
    and then fails where 0.5.2 failed.
    """
    return _state_dir_or_default(root, resolution_for(root), warn=warn)


def _state_dir_or_default(
    root: pathlib.Path, resolution: StateDirResolution, *, warn: bool
) -> pathlib.Path:
    if isinstance(resolution, pathlib.Path):
        return resolution
    if warn and _reported() is not None:
        warned = _warned_path(root, resolution)
        read_warnings.warn_once(
            logger, warned, read_warnings.mtime_ns(warned), _unusable_message(root, resolution)
        )
    return root / ".pivot"


def _unusable_message(
    root: pathlib.Path, resolution: exceptions.ConfigError | UnicodeDecodeError
) -> str:
    """The one warning about a value, or the path it names, that cannot be used."""
    reason = "The state directory is unknown"
    if isinstance(resolution, UnicodeDecodeError):
        problem = f"{root / '.pivot' / 'config.yaml'} is not valid UTF-8: {resolution}"
    else:
        problem = str(resolution)
        if isinstance(resolution, exceptions.StateDirTargetError):
            reason = "The state directory cannot be used"
    return f"{problem}. {reason}; Pivot uses the default .pivot."


def report_unusable_path_to_library(root: pathlib.Path, resolution: StateDirResolution) -> None:
    """Warn a library caller, at a pipeline load, that the configured path cannot be used: once
    per process while that path is unchanged on disk (``_warned_path``), so the loads of every
    pipeline file of one project, and of each pipeline again, give one line.

    The pipeline keeps the outcome its load decided: its runs and the commands that decide them
    fall back to ``.pivot`` or refuse as ``pivot repro`` does (``start_refusal``), and a run of
    it refuses once the path can be used (``discovery.require_current_state_dirs``), so the
    caller gets the warning a command prints: where the run refuses, the one line it refuses
    with, as no ``.pivot`` is used. Silent under a CLI invocation, which reports it itself, and
    in a worker.
    """
    invocation = _invocation.get()
    if (
        invocation is not None
        and invocation["library"]
        and isinstance(resolution, exceptions.StateDirTargetError)
    ):
        refusal = start_refusal(root)
        warned = _warned_path(root, resolution)
        read_warnings.warn_once(
            logger,
            warned,
            read_warnings.mtime_ns(warned),
            _unusable_message(root, resolution)
            if refusal is None
            else exceptions.describe_error(refusal),
        )


def _unusable_target(
    root: pathlib.Path, resolution: exceptions.StateDirTargetError
) -> pathlib.Path:
    """The state directory of a command that needs one, for a path the record found unusable.

    The record decided it with the value, and nothing checks the path again. ``.pivot``, where
    the stages keep their state, when the path falls back (it holds a database this process can
    write, so 0.5.2 ran the command); otherwise the path, which ``ensure_state_dir`` leaves
    uncreated: a run, and each command that predicts or decides one, refuses on it before any
    stage where no state database can be made there (``start_refusal``), and any other
    command fails where it opens it, as 0.5.2 did. Either way the command reports the path
    once, as every command that uses the state directory does.
    """
    default = _state_dir_or_default(root, resolution, warn=True)
    return default if resolution.fallback else resolution.path


def start_refusal(root: pathlib.Path) -> exceptions.ConfigError | OSError | None:
    """Why a run of ``root``'s pipelines refuses before any stage on its state directory, or
    None: the one check that the run, each prediction of it, ``pivot status``, ``pivot verify``,
    ``pivot commit`` and ``stage_decisions`` make first. It writes nothing and opens nothing.

    The run opens its state database to write in the directory the record answers
    (``locate_state_dir``): the one configured, or ``.pivot`` where the record falls back (an
    empty value, a path ``StateDirTargetError.fallback`` sends there). Where there is no
    database there and none can be made, as reads tell (``database_creation_problem``), the run
    refuses: for a path the record keeps although it cannot be used, with the record's
    ``StateDirTargetError``, which names ``core.state_dir`` and why; else with that problem.
    None where a database is there, or can be made, as in a directory that lost its write
    permission but keeps a database: whether this user can write a database that is there, and
    whether its filesystem takes the ``flock()`` every write takes, is the start's state-database
    step's (``storage.state.database_refusal``), which the run and
    its predictions take and ``pivot status`` and ``stage_decisions`` do not. Where
    ``.pivot/config.yaml`` cannot be opened or read, the run fails on it before any stage, so
    this refuses with that error (``exceptions.ConfigReadError``); a config that is read but
    holds a value that cannot be used gives None, and fails each command where it reads it.
    Decided once per record.
    """
    resolution = resolution_for(root)
    if isinstance(resolution, exceptions.ConfigReadError):
        return copy.copy(resolution)
    if isinstance(resolution, UnicodeDecodeError) or (
        isinstance(resolution, exceptions.ConfigError)
        and not isinstance(
            resolution, exceptions.EmptyStateDirError | exceptions.StateDirTargetError
        )
    ):
        return None
    invocation = _invocation.get()
    if invocation is not None and root in invocation["refusals"]:
        refusal = invocation["refusals"][root]
    else:
        kept = (
            resolution
            if isinstance(resolution, exceptions.StateDirTargetError) and not resolution.fallback
            else None
        )
        # The directory ``locate_state_dir`` answers, read without its warning: a command that
        # refuses here says so in one line, before any load warns
        if isinstance(resolution, pathlib.Path):
            state_dir = resolution
        elif kept is not None:
            state_dir = kept.path
        else:
            state_dir = root / ".pivot"
        problem = database_creation_problem(state_dir)
        refusal = kept if problem is not None and kept is not None else problem
        if invocation is not None:
            invocation["refusals"][root] = refusal
    # A fresh copy each time, so refusals never share one exception's traceback
    return None if refusal is None else copy.copy(refusal)


def require_usable_state_dir(root: pathlib.Path) -> None:
    """Raise ``start_refusal``'s refusal: a command that refuses where the run refuses."""
    refusal = start_refusal(root)
    if refusal is not None:
        raise refusal


def ensure_state_dir_or_default(root: pathlib.Path) -> pathlib.Path:
    """``state_dir_or_default``, created as ``ensure_state_dir`` creates it.

    For a command that 0.5.2 ran and that writes where 0.5.2 wrote to ``.pivot`` (the plot
    gallery, the secret key).
    """
    state_dir = state_dir_or_default(root)
    if state_dir != root / ".pivot":
        ensure_state_dir(root)
    return state_dir


# Read once, from the real ``os.access``: a stand-in that a test patches in is in no such set
_EFFECTIVE_IDS = os.access in os.supports_effective_ids


def effective_access(path: str | os.PathLike[str], mode: int) -> bool:
    """``os.access`` of ``path`` for ``mode`` as this process's effective user and groups, the
    ids its opens and writes use, so the read tells what the open meets also where the real ids
    differ (a setuid program); with the real ids where the platform offers no ``effective_ids``.
    On Linux ``effective_ids`` is exact only through ``faccessat2`` (Linux 5.8 and glibc 2.33 or
    later). Without it, glibc answers from the file's owner, group and mode bits alone, with no
    access control list, capability other than root's, or read-only mount, only for a
    secure-exec process (a setuid or setgid program); any other process gets the plain
    ``faccessat`` call, which reads the real ids (glibc ``sysdeps/unix/sysv/linux/faccessat.c``).
    Under gVisor, ``access(2)`` refuses a write on a read-only mount for a FIFO or a device too,
    which Linux and the open allow, so a check there can refuse a lock the run opens."""
    return os.access(path, mode, effective_ids=_EFFECTIVE_IDS)


class View(typing.Protocol):
    """How a check reads the workspace: the disk itself, for the run (``storage.disk.DISK``),
    or the disk as the run's earlier writes leave it, for a prediction, which makes none of them
    (``storage.workspace.Foreseen``: each entry those writes remove is absent, each entry they
    restore reads as restored (``restored``), and each owner write bit their chmods set counts).
    Every check a prediction shares with the run reads through one."""

    def removed(self, path: pathlib.Path) -> bool:
        """Whether the run's earlier writes remove what a read through ``path`` reaches: the
        entry, a directory above it, a link on the way, or the link's target."""
        ...

    def lexists(self, path: pathlib.Path) -> bool:
        """Whether an entry stands at ``path`` (``os.path.lexists``)."""
        ...

    def lstat(self, path: str | os.PathLike[str]) -> os.stat_result:
        """``os.lstat`` of ``path``; ``FileNotFoundError`` for an entry the writes remove."""
        ...

    def readlink(self, path: pathlib.Path) -> str:
        """``os.readlink`` of ``path``: what the symlink there names, a restore's link where one
        writes it; the error the lookup meets (``FileNotFoundError`` for an entry the writes
        remove), ``EINVAL`` for an entry that is no symlink."""
        ...

    def stat(self, path: str | os.PathLike[str]) -> os.stat_result:
        """``os.stat`` of ``path``; ``FileNotFoundError`` where the writes remove what it
        reaches (``removed``)."""
        ...

    def access(self, path: pathlib.Path, mode: int) -> bool:
        """``effective_access`` of ``path``; False where the writes remove what it reaches."""
        ...

    def writable(self, directory: pathlib.Path) -> bool:
        """Whether this user can write in and search ``directory`` (``writable``)."""
        ...

    def resolve(self, path: pathlib.Path) -> pathlib.Path:
        """``os.path.realpath`` of ``path`` once the writes ran: an entry they remove, and all
        below it, is absent, and realpath goes on past it by name, as past any missing
        component, so a link they remove, or one whose target they remove, dangles."""
        ...

    def realpath(self, path: str) -> str:
        """``resolve`` of the path spelled ``path``, as a string: ``os.path.realpath`` of it once
        the writes ran."""
        ...

    def resolve_problem(self, path: pathlib.Path) -> OSError | None:
        """The error the kernel meets resolving ``path`` as an open that makes its entry where
        none stands walks it (``O_CREAT``, each symlink followed, the last one included), once
        the writes ran; None where the walk reaches the directory of the entry ``resolve``
        names, whether that entry stands there or not. These are the steps ``resolve`` takes by
        name: ``ENOENT`` at a missing or removed component with more after it, ``ENOTDIR`` at one
        that is no directory, ``EACCES`` at a directory this user cannot search, ``ELOOP`` at a
        loop or past 40 links; and ``EISDIR`` where the entry's name is written as a directory (a
        trailing slash, ``.`` or ``..``), which such an open refuses whatever stands there."""
        ...

    def restored(self, path: str | os.PathLike[str]) -> "RestoredAt | None":
        """What a restore of the run's earlier writes leaves at ``path``: the restored entry that
        is or holds what a read of ``path`` reaches, by ``path`` as given or resolved through the
        view, with ``path``'s relpath inside it (``storage.restore_record.RestoredAt``). Where the
        kernel's lookup of ``path`` stops on its way, only the restore that leaves nothing where it
        stops (``RestoredAt.holds`` False), at or below that point, answers. None where no such
        restore writes it, or a later removal of the writes deleted what it wrote: the read takes
        the disk through the view (``unrestored_bytes``). None too where ``path``, a string as a
        caller spells it, reaches nothing as the kernel reads that spelling: the empty name, or a
        name ending in ``/`` whose entry is no directory (``pathlib.Path`` would read ``.`` or
        drop the ``/``). The disk answers None: it holds what the run restored."""
        ...

    def unrestored_bytes(self, path: str | os.PathLike[str]) -> bytes:
        """The bytes a read of the file ``path`` gets where no restore of the writes leaves it
        (``restored`` None), raising the ``OSError`` that read meets: the disk's own read of
        ``path`` as spelled; where the writes leave something on its way, the disk's own read of
        the file the read reaches through them, a device or FIFO read as the run reads it."""
        ...

    def writes_inside(self, directory: pathlib.Path) -> "Written":
        """Each of the run's earlier writes that lands strictly inside ``directory`` and that no
        later write replaced, by its relpath there, the shallower first: the entry a restore
        writes there, or None where a removal deletes what stands there and all below it, which a
        later restore below writes again. One that stays below another came after it, so a
        listing of the directory before them, a restore's or the disk's, gives what the run then
        finds there once they apply to it in that order
        (``storage.restore_record.written_listing``). The disk answers none."""
        ...

    def listdir(self, directory: pathlib.Path) -> list[str]:
        """The names ``entries`` gives, in its order."""
        ...

    def entries(self, directory: pathlib.Path) -> list[tuple[str, int]]:
        """Each entry ``os.scandir(directory)`` lists once the writes ran, sorted by name, with
        its file type as ``lstat`` reads it: ``stat.S_IFDIR``, ``stat.S_IFLNK``,
        ``stat.S_IFREG``, or 0 for any other type or one the listing cannot read. Of a directory
        a restore writes, or one holding a path a restore writes: what that restore lists there,
        then the writes inside it (``writes_inside``); of one on the disk, its entries, then the
        writes inside it. Raises the ``OSError`` the listing meets; the disk answers with one
        ``os.scandir`` of ``directory``."""
        ...

    def entries_strict(self, directory: pathlib.Path) -> list[tuple[str, int]]:
        """``entries`` with each entry's type-read error raised, as ``os.DirEntry`` raises it,
        naming that entry as the disk's listing of ``directory`` names it: for a hash, whose
        member an entry of unread type would drop."""
        ...

    def open_regular(self, path: str | os.PathLike[str]) -> int:
        """A descriptor, open for reading, of the regular file a read of ``path`` reaches once
        the writes ran (``storage.regular_file.open_regular_file``, each symlink followed): where
        a restore of the writes leaves a file there (``restored``), of the cache object it checks
        that file out of, as the cache holds it now; ``FileNotFoundError`` where the writes
        remove what the read reaches; else the disk's own, of ``path`` as spelled. A string
        keeps its spelling: the empty name fails with ``ENOENT`` and a name ending in ``/``
        whose entry is no directory with ``ENOTDIR``, as the kernel's open fails, each error
        naming ``path``. The caller closes it."""
        ...

    def walk(
        self, directory: pathlib.Path, on_error: Callable[[OSError], None] | None = None
    ) -> Iterator[tuple[str, int]]:
        """Each entry under ``directory`` as the writes leave it, top down: its ``/``-joined
        relpath and its type (``entries``), each directory's entries in their order, then each of
        them of type ``stat.S_IFDIR`` entered in that order; a symlink is never entered. A
        directory whose listing fails, one whose path holds a NUL byte among them, is not entered,
        and its ``OSError`` (``EINVAL`` for that path) goes to ``on_error`` where one is given."""
        ...

    def read_only(self, path: pathlib.Path) -> bool:
        """Whether ``path``, or the nearest directory above it that stands once the writes ran,
        where a write would make it, lies on a filesystem mounted read-only here
        (``os.statvfs``'s ``ST_RDONLY``): an entry the writes remove, or one only a restore of
        them writes (a copy, a directory), which its restore stages beside it, stands no more
        on its own, so the walk goes on above it. Raises the ``OSError`` of ``statvfs`` but "no
        such file"."""
        ...

    def standing(self, path: pathlib.Path) -> bool:
        """Whether an entry stands at ``path`` on the disk itself and the writes leave it there:
        neither removed nor in the place of an entry a restore writes, so a read may open it."""
        ...

    def within(self, directory: pathlib.Path) -> "View":
        """The view that reads what lies at or below ``directory``, through no symlink below it,
        as this one does, with no lookup in the writes' record per entry: the disk itself
        (``storage.disk.DISK``) where ``directory``, as given and as this view resolves it,
        meets nothing the writes leave on its way, holds no write at or below it, and neither it
        nor a directory below it has an owner write bit a chmod of the writes set; else this
        view. A walk asks it once for each directory it enters. The disk answers itself."""
        ...


def writable(directory: pathlib.Path, bit_kept: Callable[[pathlib.Path], bool]) -> bool:
    """Whether this user can write in and search ``directory``, as ``effective_access`` reads
    both, or can search it where a chmod of the run set its owner write bit before
    (``bit_kept``, asked only where the write is refused): the one rule of every foreseen write
    into a directory (``View.writable``)."""
    return effective_access(directory, os.W_OK | os.X_OK) or (
        bit_kept(directory) and effective_access(directory, os.X_OK)
    )


def nearest_entry_problem(path: pathlib.Path) -> tuple[pathlib.Path, str] | None:
    """Why no entry can be made at or below ``path``, or None: the nearest of ``path`` and its
    parents that exists (``os.path.lexists``), where the first directory missing on the way, or
    the first new entry, is made, with what keeps it from taking one: it "must be a directory",
    or it "is not a writable, searchable directory" (this process cannot create entries in it
    and search it, ``W_OK | X_OK``). None when it is such a directory, or when nothing on the
    way exists. A state directory is checked here (``state_dir_target_problem``), and so is the
    state database a run makes where there is none (``database_creation_problem``)."""
    for candidate in (path, *path.parents):
        if not os.path.lexists(candidate):
            continue
        if not os.path.isdir(candidate):
            return candidate, "must be a directory"
        if not effective_access(candidate, os.W_OK | os.X_OK):
            return candidate, "is not a writable, searchable directory"
        return None
    return None


def state_dir_target_problem(target: pathlib.Path) -> str | None:
    """Why ``target`` cannot become a state directory, or None when it is or can be one.

    Its nearest existing entry must be a directory this process can create entries in and
    search (``nearest_entry_problem``). A path holding a NUL byte cannot be opened at all, as
    0.5.2 found where it created it.
    """
    if "\0" in os.fspath(target):
        return f"core.state_dir holds a NUL byte, which no path can: {os.fspath(target)!r}"
    problem = nearest_entry_problem(target)
    if problem is None:
        return None
    entry, why = problem
    role = "core.state_dir" if entry == target else "core.state_dir parent"
    return f"{role} {why}: {entry}"


def is_valid_state_dir_value(value: object) -> bool:
    """Whether a configured ``core.state_dir`` value names a path, as ``state_dir_for`` requires."""
    return isinstance(value, str) and bool(value)


def state_dir_is_configured(root: pathlib.Path) -> bool:
    """Return whether the local configuration explicitly contains core.state_dir."""
    config_path = root / ".pivot" / "config.yaml"
    return config_files.read_config_file_value(config_path, "core.state_dir")[0]


def get_state_dir() -> pathlib.Path:
    """Return the configured state directory of the current project."""
    return state_dir_for(project.get_project_root())


def other_state_dir_for(state_dir: pathlib.Path) -> pathlib.Path | None:
    """The project's other state directory, where state it recorded earlier can still be.

    One resolver answers "where does this project's recorded state live for reading", in both
    directions. A reader that misses an entry under ``state_dir`` looks there.
    Writers may update or remove an existing ``nocommit:`` record there. A
    committed variant can clear stale instance membership from its lock there
    (``storage.lock.StageLock``), but no run creates a new lock there.
    ``.pivot`` for the configured directory: Pivot 0.5.2 kept its state there, and so
    does a run made before ``core.state_dir`` was set or while it cannot be used. The
    configured path for ``.pivot``, when the record fell back to ``.pivot`` because that path
    cannot be written although it still holds this project's state
    (``StateDirTargetError.fallback``): reading it needs no write permission, so a run
    recorded there stays readable. Returns None when this project has no other directory.
    """
    try:
        root = project.get_project_root()
    except exceptions.ProjectNotInitializedError:
        return None
    resolution = resolution_for(root)
    default = root / ".pivot"
    if isinstance(resolution, exceptions.StateDirTargetError):
        if resolution.fallback and state_dir == default:
            return resolution.path
        configured = resolution.path
    elif isinstance(resolution, pathlib.Path):
        configured = resolution
    else:
        return None
    if configured != state_dir or configured == default:
        return None
    return default


def readable_state_dirs(state_dir: pathlib.Path) -> list[pathlib.Path]:
    """``state_dir`` and the project's other one (``other_state_dir_for``), when it has one:
    every state directory that can hold a ``nocommit:`` record of a stage whose state is in
    ``state_dir``, both readable during a ``core.state_dir`` move."""
    other = other_state_dir_for(state_dir)
    return [state_dir] if other is None else [state_dir, other]


def other_stages_dir_for(stages_dir: pathlib.Path) -> pathlib.Path | None:
    """The other stages directory of the project whose locks are in ``stages_dir``."""
    other = other_state_dir_for(stages_dir.parent)
    return None if other is None else other / "stages"


def other_cache_files_dir_for(cache_files_dir: pathlib.Path) -> pathlib.Path | None:
    """The other cache-object directory paired with a default configured cache."""
    other = other_state_dir_for(cache_files_dir.parent.parent)
    if other is None:
        return None
    return other / "cache" / "files"


def report_legacy_state_dir(state_dir: pathlib.Path) -> None:
    """Warn once per invocation that reads fall back to ``.pivot`` for ``state_dir``.

    ``.pivot`` holds stage locks or cache objects while ``core.state_dir`` names another
    directory. Earlier Pivot releases kept them there, and so does a run while
    ``core.state_dir`` is unset or cannot be used (``''``, or a path that cannot become a
    directory). The files cannot tell these apart, so the notice names them all. When
    ``.pivot/stages`` exists, it says how to move the locks: with ``mv`` and absolute paths,
    which works whether or not git tracks them and from any directory, while ``state_dir`` is a
    directory without ``stages``; otherwise ``mv`` would put the directory inside the existing
    one, or fail, so it says to move the lock files into ``<state_dir>/stages``. Reading the
    other way round, from ``.pivot`` into a configured path that cannot be written, says
    nothing: the command already reported that path once.
    """
    reported = _reported()
    if reported is None or state_dir in reported["legacy"]:
        return
    legacy = other_state_dir_for(state_dir)
    if legacy is None or legacy != project.get_project_root() / ".pivot":
        return
    reported["legacy"].add(state_dir)
    source, destination = legacy / "stages", state_dir / "stages"
    delete = ", or delete them if a run that could not use core.state_dir made them"
    if not os.path.isdir(source):
        advice = ""
    elif os.path.isdir(state_dir) and not os.path.lexists(destination):
        command = f"mv {shlex.quote(str(source))} {shlex.quote(str(destination))}"
        advice = f"; move the locks with `{command}`{delete}"
    else:
        advice = f"; move the lock files under {source} into {destination}{delete}"
    logger.warning(
        "core.state_dir is %s, but %s holds stage locks or cache objects of this project: earlier Pivot releases kept them there, and so does a run while core.state_dir is unset or cannot be used (an empty value, or a path that is not a writable directory). Pivot reads missing locks and cache entries there%s.",
        state_dir,
        legacy,
        advice,
    )


def report_stale_locks(
    state_dir: pathlib.Path,
    find_stale: Callable[[pathlib.Path, pathlib.Path], tuple[list[pathlib.Path], bool] | None],
) -> None:
    """Warn once per invocation that ``.pivot/stages`` holds locks the configured ones replaced.

    ``find_stale(stages_dir, legacy_stages_dir)`` names each lock in ``<root>/.pivot/stages``
    whose stage also has a lock in ``<state_dir>/stages`` and whose run records make that one
    current, and says whether those are every lock there; None when it cannot tell. A run made
    before ``core.state_dir`` was set, or while it could not be used, left such a lock. Pivot
    reads neither outputs nor parameters from it, but reads both directories' run records to
    find which lock is current, on every command that reads the stage. So the notice gives the
    exact command that removes them: ``rm -r`` of ``.pivot/stages`` when every lock there is
    stale, or ``rm`` of each stale lock, which has to come before moving any other lock out of
    ``.pivot/stages`` (``report_legacy_state_dir``) so that none replaces a current one. It is
    looked for only once per invocation, and only in this direction: a configured lock older
    than its ``.pivot`` lock is the notice about locks in ``.pivot``.
    """
    reported = _reported()
    if reported is None or state_dir in reported["stale"]:
        return
    legacy = other_state_dir_for(state_dir)
    if legacy is None or legacy != project.get_project_root() / ".pivot":
        return
    reported["stale"].add(state_dir)
    source = legacy / "stages"
    found = find_stale(state_dir / "stages", source)
    if found is None or not found[0]:
        return
    stale, every_lock = found
    if every_lock:
        command = f"rm -r {shlex.quote(str(source))}"
        order = ""
    else:
        command = "rm " + " ".join(shlex.quote(str(path)) for path in stale)
        order = f", before moving any other lock out of {source}"
    stages = "stage" if len(stale) == 1 else "stages"
    logger.warning(
        "core.state_dir is %s, and %s also holds older locks of %d %s whose current lock is in %s: a run made before core.state_dir was set, or while it could not be used, left them. Pivot uses none of them, but reads both directories' run records to tell which lock is current on every command that reads these stages; remove them with `%s`%s.",
        state_dir,
        source,
        len(stale),
        stages,
        state_dir / "stages",
        command,
        order,
    )


def report_cache_stage_overlap(
    cache_dir: pathlib.Path, stages_dir: pathlib.Path, fallback_cache_dir: pathlib.Path
) -> None:
    """Warn once per invocation that an effective cache directory overlaps durable stage locks."""
    reported = _reported()
    if reported is None:
        return
    key = (cache_dir, stages_dir)
    if key in reported["cache_stage_overlap"]:
        return
    reported["cache_stage_overlap"].add(key)
    logger.warning(
        "cache directory %s overlaps the stage-lock directory %s; Pivot uses %s.",
        cache_dir,
        stages_dir,
        fallback_cache_dir,
    )


def report_cache_without_ignore_file(cache_dir: pathlib.Path) -> None:
    """Warn once per invocation that the cache ``cache_dir``, inside the project, has no ignore
    file, and give the line that adds one."""
    reported = _reported()
    if reported is None or cache_dir in reported["unignored_caches"]:
        return
    reported["unignored_caches"].add(cache_dir)
    logger.warning(
        "cache directory %s has no .gitignore, so git lists the cache objects in it unless "
        + "another ignore file covers them. Pivot adds that file only to a cache directory it "
        + "creates; if this one holds nothing but the cache, add it with: echo '*' > %s",
        cache_dir,
        shlex.quote(os.fspath(cache_dir / ".gitignore")),
    )


def begin_invocation(
    *,
    report: bool,
    state_dirs: Mapping[pathlib.Path, StateDirResolution] | None = None,
    library: bool = False,
) -> contextvars.Token[StateDirInvocation | None]:
    """Start one invocation's record, used until the returned token is reset.

    Its resolutions start with ``state_dirs`` and it reads the config of any other project
    afresh. A worker's stage passes the resolution its Pivot process decided for the command,
    the outcome for a path that cannot be used included, so the worker reads every state file
    where its Pivot process does. A ``core.state_dir`` edited during a ``--watch`` session
    reaches a worker only through the reload the edit starts, whose pipeline resolves it again.
    With ``report``, each state-directory problem is warned once (one about a file, the config
    file or the path it names, once per process while that file is unchanged on disk); without
    it, none is, except that a ``library`` record reports an unusable path at its pipeline's
    load.
    """
    reported = (
        StateDirWarnings(
            legacy=set[pathlib.Path](),
            cache_stage_overlap=set[tuple[pathlib.Path, pathlib.Path]](),
            unignored_caches=set[pathlib.Path](),
            stale=set[pathlib.Path](),
        )
        if report
        else None
    )
    return _invocation.set(
        StateDirInvocation(
            resolved=dict[pathlib.Path, StateDirResolution](state_dirs or {}),
            fallback=dict[pathlib.Path, pathlib.Path](),
            reported=reported,
            library=library,
            lock_ordering=LockOrdering(
                databases=dict[str, list[tuple[int, int, "StateDB"]]](),
                views=dict[tuple[str, ...], OrderingView](),
                decisions=dict[str, tuple[object, bool]](),
                written=dict[str, str](),
                stale=set[pathlib.Path](),
                forms=dict[pathlib.Path, dict[str, bytes]](),
            ),
            recorded_locks=dict[
                str, tuple[tuple[int, int, int, int], tuple["DirectoryRecord", ...]]
            ](),
            unreachable_caches=set[str](),
            cache_roots=dict[pathlib.Path, tuple[pathlib.Path | None, bool]](),
            refusals=dict[pathlib.Path, exceptions.StateDirTargetError | OSError | None](),
            made_dirs=None,
        )
    )


def end_invocation(token: contextvars.Token[StateDirInvocation | None]) -> None:
    """End an invocation, restoring whatever record ``begin_invocation`` replaced.

    The record's end hooks (``on_record_end``) run first, while it is still the current record.
    """
    invocation = _invocation.get()
    try:
        if invocation is not None:
            for hook in _record_end_hooks:
                hook(invocation)
    finally:
        _invocation.reset(token)


@contextlib.contextmanager
def entry_invocation(
    state_dirs: Mapping[pathlib.Path, StateDirResolution] | None = None,
) -> Iterator[Mapping[pathlib.Path, StateDirResolution]]:
    """Hold one library entry point's record for its whole call, when no invocation holds one.

    A library caller has no CLI invocation. Each public entry point that produces cache entries
    or writes state (an engine run, discovery, a pipeline's load, ``Pipeline.ensure_fingerprint``,
    ``fingerprint.get_stage_fingerprint_cached``) holds this record, so every lookup in the
    call, in the threads that copy this context as well, reads the record: each root's
    ``core.state_dir`` is read and resolved once per call, as the kernel opens it then, the
    check that the path can be a directory included, and an edit of the value during the call
    moves nothing. The record starts with ``state_dirs``; a pipeline passes the resolutions it
    made when it was loaded, a value or a path it could not use included with the outcome the
    load decided, so its fingerprints and its runs use the directory its stages' locks are in,
    or refuse as ``pivot repro`` does, and read no config. A CLI invocation, or an entry point
    already in progress, holds the record for the whole call, and this leaves it alone. The
    record reports one thing: a pipeline loaded under it warns when the path ``core.state_dir``
    names cannot be used (``report_unusable_path_to_library``), as a command would, once per
    process while that path is unchanged; a library caller's other state-directory warnings
    stay silent.

    Yields the record's resolutions by project root, so the caller can keep them.
    """
    invocation = _invocation.get()
    if invocation is not None:
        yield invocation["resolved"]
        return
    token = begin_invocation(report=False, state_dirs=state_dirs, library=True)
    try:
        yield typing.cast("StateDirInvocation", _invocation.get())["resolved"]
    finally:
        end_invocation(token)


def clear_state_dir_cache() -> None:
    """Forget this invocation's resolved state directories, so the next lookup reads the config."""
    invocation = _invocation.get()
    if invocation is not None:
        invocation["resolved"].clear()
        invocation["fallback"].clear()
        invocation["cache_roots"].clear()
        invocation["refusals"].clear()


def install_resolution(root: pathlib.Path, resolution: StateDirResolution) -> None:
    """Install an accepted resolution in this record, preserving its warning history."""
    invocation = _invocation.get()
    if invocation is None:
        return
    clear_state_dir_cache()
    invocation["resolved"][root] = resolution
    _state_dir_or_default(root, resolution, warn=True)


def ignored_global_state_dir_message(
    global_path: pathlib.Path, root: pathlib.Path | None, *, shadowed: bool
) -> str:
    """The one-line notice that a global ``core.state_dir`` has no effect."""
    local_path = (
        "the project's .pivot/config.yaml" if root is None else root / ".pivot" / "config.yaml"
    )
    if shadowed:
        return f"core.state_dir in {global_path} is shadowed by {local_path} and ignored"
    return f"core.state_dir in {global_path} is ignored; set it in {local_path}"


def warn_if_global_state_dir_ignored(root: pathlib.Path, *, shadowed: bool) -> None:
    """Log that the global config's ``core.state_dir`` is ignored, once per process while the
    global config file is unchanged on disk.

    Silent outside an invocation that reports (``begin_invocation``). ``shadowed`` says the
    project sets its own value. The global file is read only to decide whether to warn: when it
    cannot be read, this says nothing, and reporting that stays with the normal config load.
    """
    if _reported() is None:
        return
    global_path = config_files.get_global_config_path()
    try:
        present, _ = config_files.read_config_file_value(global_path, "core.state_dir")
    except (exceptions.ConfigError, UnicodeDecodeError):
        return
    if not present:
        # A global file that sets no core.state_dir shows the warning given before gone
        read_warnings.forget(logger, global_path)
        return
    read_warnings.warn_once(
        logger,
        global_path,
        read_warnings.mtime_ns(global_path),
        ignored_global_state_dir_message(global_path, root, shadowed=shadowed),
    )


def report_ignored_global_state_dir() -> bool:
    """Report an ignored global value from a config command; return whether a project ignores it.

    Outside a project nothing ignores the value, so nothing is reported. Neither config file has
    to load here: when the local one cannot be read, the warning is left out.
    """
    try:
        root = project.get_project_root()
    except exceptions.ProjectNotInitializedError:
        return False
    try:
        shadowed = state_dir_is_configured(root)
    except (exceptions.ConfigError, UnicodeDecodeError):
        return True
    warn_if_global_state_dir_ignored(root, shadowed=shadowed)
    return True


def create_gitignore_if_absent(path: pathlib.Path, content: str = STATE_GITIGNORE_CONTENT) -> bool:
    """Write ``content``, the default ignore template unless given, to ``path`` only if nothing
    exists there.

    ``O_EXCL`` fails on any existing entry, including a dangling symlink, and never follows one.
    Returns whether the file was created.
    """
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w") as gitignore:
        gitignore.write(content)
    return True


def nul_problem(state_dir: pathlib.Path) -> OSError | None:
    """The error every open of ``state_dir`` meets when its path holds a NUL byte, which no path
    can, or None: an ``OSError``, not the ``ValueError`` the kernel interface raises, so a
    best-effort writer skips it as it skips every other unusable state directory."""
    if "\0" in os.fspath(state_dir):
        return OSError(errno.EINVAL, "core.state_dir holds a NUL byte", os.fspath(state_dir))
    return None


def make_state_dir(state_dir: pathlib.Path) -> pathlib.Path:
    """Create ``state_dir`` and its default ignore file when this call makes the directory.

    A path holding a NUL byte fails with ``nul_problem``'s error.
    """
    if (problem := nul_problem(state_dir)) is not None:
        raise problem
    try:
        state_dir.mkdir(parents=True)
    except FileExistsError:
        return state_dir
    create_gitignore_if_absent(state_dir / ".gitignore")
    return state_dir


def entry_on_read_only(view: View, path: pathlib.Path) -> bool:
    """Whether a write that replaces or removes the entry at ``path`` (an unlink, a rename onto
    it, a new entry beside it) lands on a filesystem mounted read-only here, as reads through
    ``view`` tell: for a symlink, the directory that holds the link, never the link's target,
    since such a write changes the directory alone; for any other entry, ``View.read_only``'s
    answer."""
    return view.read_only(path.parent if is_symlink(view, path) else path)


def is_symlink(view: View, path: pathlib.Path) -> bool:
    """``Path.is_symlink`` of ``path`` read through ``view``: False where its ``lstat`` meets no
    file (``NO_FILE_ERRNO``), an entry the run's earlier writes remove included, or the path
    cannot be encoded, and any other error raised, as that method gives them."""
    try:
        return stat.S_ISLNK(view.lstat(path).st_mode)
    except OSError as error:
        if error.errno not in NO_FILE_ERRNO:
            raise
        return False
    except ValueError:
        return False


def creation_errno(directory: pathlib.Path, view: View) -> int | None:
    """The error number a new entry in ``directory``, or below it, meets, as reads through
    ``view`` tell: a filesystem mounted read-only, which the kernel answers first (``EROFS``), or
    a nearest existing entry at or above it that is not a directory this user can write in and
    search (``EACCES``, ``View.writable``), the run's earlier writes counting where ``view`` is a
    prediction's: an entry they remove is not there, and a write bit they set counts."""
    if view.read_only(directory):
        return errno.EROFS
    for candidate in (directory, *directory.parents):
        if not view.lexists(candidate):
            continue
        if is_dir_lenient(view, candidate) and view.writable(candidate):
            return None
        return errno.EACCES
    return None


def is_dir_lenient(view: View, path: pathlib.Path) -> bool:
    """``os.path.isdir`` through ``view``: every lookup error gives False."""
    try:
        return stat.S_ISDIR(view.stat(path).st_mode)
    except (OSError, ValueError):
        return False


def is_dir_strict(view: View, path: pathlib.Path) -> bool:
    """``Path.is_dir`` of ``path`` on Python 3.13, read through ``view`` (``_is_kind_strict``),
    where ``is_dir_lenient`` hides each error."""
    return _is_kind_strict(view, path, stat.S_ISDIR)


def is_file_strict(view: View, path: pathlib.Path) -> bool:
    """``Path.is_file`` of ``path`` on Python 3.13, read through ``view`` (``_is_kind_strict``),
    where ``is_file_lenient`` hides each error."""
    return _is_kind_strict(view, path, stat.S_ISREG)


def _is_kind_strict(view: View, path: pathlib.Path, is_kind: Callable[[int], bool]) -> bool:
    """Whether ``is_kind`` holds of the mode ``stat`` of ``path`` reads through ``view``: False
    where that ``stat`` meets no file (``NO_FILE_ERRNO``), an entry the run's earlier writes
    remove included, or the path cannot be encoded, and any other error raised, such as the
    ``EACCES`` of a directory on the way this user cannot search."""
    try:
        return is_kind(view.stat(path).st_mode)
    except OSError as error:
        if error.errno not in NO_FILE_ERRNO:
            raise
        return False
    except ValueError:
        return False


# What ``Path.exists()``, ``Path.is_dir()``, ``Path.is_file()`` and ``Path.is_symlink()`` read as
# "no such file" on Python 3.13 (pathlib's ``_IGNORED_ERRNOS``). ``exists``, ``is_dir_strict``,
# ``is_file_strict`` and ``is_symlink`` test errno themselves, not through pathlib: from Python
# 3.14 those methods hide every error, as ``os.path`` does:
# https://github.com/python/cpython/blob/v3.14.0/Lib/pathlib/__init__.py#L690-L696
NO_FILE_ERRNO = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP})


def is_file_lenient(view: View, path: pathlib.Path) -> bool:
    """``os.path.isfile`` of ``path`` read through ``view``, which hides every error: a regular
    file, or a symlink that resolves to one, where nothing the run's writes before the read
    remove is on the way. The run and each prediction of it read a restart proof or a listing
    with it alike (``storage.lock``), each with its own view."""
    try:
        return stat.S_ISREG(view.stat(path).st_mode)
    except (OSError, ValueError):
        return False


def exists(view: View, path: pathlib.Path) -> bool:
    """``pathlib.Path.exists`` of ``path`` read through ``view``: False where its ``stat``
    meets no file (``NO_FILE_ERRNO``) or the path cannot be encoded, and any other error raised,
    as that method gives them."""
    try:
        view.stat(path)
    except OSError as error:
        if error.errno not in NO_FILE_ERRNO:
            raise
        return False
    except ValueError:
        return False
    return True


def resolver(view: View) -> Callable[[str], str]:
    """``os.path.realpath`` of a path spelled as a string, as reads through ``view`` resolve it
    (``View.realpath``): for an origin compared where ``view`` reads the workspace
    (``import_origin.of_spec``) and for a lookup of the module loaded from a file
    (``loaded_source.modules_without_one_run``, ``loaded_source.modules_from_files``)."""
    return view.realpath


def written(view: View, path: pathlib.Path) -> bool:
    """Whether the run's earlier writes restore or remove what a read of `path` reaches."""
    return view.removed(path) or view.restored(path) is not None


def make_problem(state_dir: pathlib.Path, view: View) -> OSError | None:
    """The error ``make_state_dir`` meets making ``state_dir``, as reads through ``view`` tell,
    or None: the one ``made_dirs_problem`` gives, but an entry standing at ``state_dir`` or at a
    directory on the way (``EEXIST``), which ``make_state_dir`` passes over as made."""
    problem = made_dirs_problem(state_dir, view)
    return None if problem is not None and problem.errno == errno.EEXIST else problem


def made_dirs_problem(directory: pathlib.Path, view: View) -> OSError | None:
    """The error ``directory.mkdir(parents=True, exist_ok=True)`` meets (``config.make_dirs``),
    as reads through ``view`` tell, or None: a NUL byte in the path (``nul_problem``); else the
    make of each missing directory from the nearest one that exists, named by the one it fails
    at. An entry there other than a directory, symlinks followed, is ``EEXIST``; a walk to it that
    fails (a file or a symlink loop on the way, a directory this user cannot search) fails the
    make alike; a new directory meets ``creation_errno`` of the directory it goes in."""
    if (problem := nul_problem(directory)) is not None:
        return problem
    return _made_dirs_problem(directory, view)


def _made_dirs_problem(directory: pathlib.Path, view: View) -> OSError | None:
    try:
        view.lstat(directory)
    except FileNotFoundError:
        parent = directory.parent
        if not is_dir_lenient(view, parent):
            return _made_dirs_problem(parent, view)
        number = creation_errno(parent, view)
        return None if number is None else os_error(number, directory)
    except OSError as error:
        return OSError(error.errno, error.strerror, os.fspath(directory))
    return None if is_dir_lenient(view, directory) else os_error(errno.EEXIST, directory)


def os_error(number: int, path: str | os.PathLike[str]) -> OSError:
    """The ``OSError`` of error number ``number`` that a call on ``path`` raises, as a foreseen
    write gives it."""
    return OSError(number, os.strerror(number), os.fspath(path))


def database_creation_problem(state_dir: pathlib.Path) -> OSError | None:
    """The error a run meets making the state database in ``state_dir`` where there is none, as
    reads tell, or None: a NUL byte in the path (``nul_problem``); a missing database that cannot
    be made (``nearest_entry_problem``), a read-only filesystem included, as ``os.access`` reads
    it. None where a database is there."""
    if (problem := nul_problem(state_dir)) is not None:
        return problem
    data = state_dir / "state.lmdb" / "data.mdb"
    if os.path.lexists(data):
        return None
    if (found := nearest_entry_problem(data)) is not None:
        entry, why = found
        return PermissionError(
            errno.EACCES, f"the state database cannot be made: {entry} {why}", str(data)
        )
    return None


def database_write_problem(state_dir: pathlib.Path) -> PermissionError | None:
    """The error the open of the state database in ``state_dir`` to write meets where one is
    there that this user cannot write, as ``os.access`` reads it (a read-only filesystem
    included): its data file, then its lock file, or, where the lock file is absent, the
    database's directory, in which the open makes it. None where there is none, or this user can
    write each."""
    lmdb_path = state_dir / "state.lmdb"
    data = lmdb_path / "data.mdb"
    if not os.path.lexists(data):
        return None
    lock_path = lmdb_path / "lock.mdb"
    checks = [(data, os.W_OK), (lock_path, os.W_OK)]
    if not os.path.lexists(lock_path):
        checks[1] = (lmdb_path, os.W_OK | os.X_OK)
    for path, needs in checks:
        if not effective_access(path, needs):
            return PermissionError(
                errno.EACCES, "this user cannot open the state database to write", str(path)
            )
    return None


def locate_state_dir(root: pathlib.Path) -> pathlib.Path:
    """Return an initialized project's state directory without creating anything.

    An empty hand-edited ``core.state_dir`` falls back to ``<root>/.pivot`` through
    ``state_dir_or_default``, decided once per invocation and kept in its record. A path that
    cannot become a directory answers as the record decided it (``_unusable_target``). Other
    invalid config values still raise ``ConfigError``.
    """
    resolution = resolution_for(root)
    if isinstance(resolution, pathlib.Path):
        return resolution
    if isinstance(resolution, exceptions.StateDirTargetError):
        return _unusable_target(root, resolution)
    if not isinstance(resolution, exceptions.EmptyStateDirError):
        raise copy.copy(resolution)
    invocation = _invocation.get()
    if invocation is None:
        return _state_dir_or_default(root, resolution, warn=True)
    fallback = invocation["fallback"].get(root)
    if fallback is None:
        fallback = _state_dir_or_default(root, resolution, warn=True)
        invocation["fallback"][root] = fallback
    return fallback


def ensure_state_dir(root: pathlib.Path) -> pathlib.Path:
    """``locate_state_dir``, created when absent.

    A directory this call creates gets the default ``.gitignore``. One that already exists is
    left as it is, so a deleted ``.pivot/.gitignore`` stays deleted until ``init`` writes it. A
    path the record found unable to become a directory is left uncreated: the command gets
    ``.pivot`` or the path, as the record decided, and fails where it opens the path, as 0.5.2
    did.
    """
    state_dir = locate_state_dir(root)
    if (
        os.path.isdir(state_dir)
        or not (root / ".pivot").is_dir()
        or isinstance(resolution_for(root), exceptions.StateDirTargetError)
    ):
        return state_dir
    return make_state_dir(state_dir)


# --- `config set` / `config unset` of core.state_dir ---


def _refuse_dangling_component(root: pathlib.Path, value: str) -> None:
    """Refuse a value whose path reaches a dangling symbolic link.

    Components are walked as the kernel walks them: ``..`` applies to the directory reached so
    far, through any link already followed, so ``link/../state`` checks the link target's
    sibling. A dangling link anywhere on that walk can never become a directory.
    """
    written = pathlib.Path(value)
    if written.is_absolute():
        current = pathlib.Path(written.anchor)
        parts = written.parts[1:]
    else:
        current = root
        parts = written.parts
    for index, part in enumerate(parts):
        if part == ".":
            continue
        if part == "..":
            current = current.parent
            continue
        current = current / part
        try:
            is_link = current.is_symlink()
        except OSError:
            # An unsearchable parent: the access check below refuses it.
            is_link = False
        if not is_link:
            # A real or missing directory: a later ``..`` steps back past it, as realpath does.
            continue
        if not current.exists():
            role = "core.state_dir" if index == len(parts) - 1 else "core.state_dir parent"
            raise exceptions.ConfigValidationError(f"{role} is a dangling symlink: {current}")
        current = pathlib.Path(os.path.realpath(current))


def validate_state_dir_target(value: str) -> None:
    """Reject state-directory paths that cannot become a usable directory, before persistence.

    A dangling link on the path is refused. Then the path the resolver will use
    (``resolve_state_dir_value``) must pass ``state_dir_target_problem``.
    """
    root = project.get_project_root()
    _refuse_dangling_component(root, value)

    problem = state_dir_target_problem(resolve_state_dir_value(root, value))
    if problem is not None:
        raise exceptions.ConfigValidationError(problem)


def _has_runtime_state(state_dir: pathlib.Path) -> bool:
    """Whether a previous state directory holds more than the project's marker files."""
    marker_files = {"config.yaml", "config.yaml.lock", ".gitignore"}
    return any(path.name not in marker_files for path in state_dir.iterdir())


def current_state_dir() -> pathlib.Path | None:
    """The project's state directory, or None when the configured value cannot be used or the
    project file is not UTF-8 (the read of ``config.io`` that follows then refuses that file in
    one line naming it)."""
    try:
        return get_state_dir()
    except (exceptions.ConfigError, UnicodeDecodeError):
        return None


def transition_local_state_dir(old_state_dir: pathlib.Path | None) -> list[str]:
    """Initialize the new directory without moving or discarding prior project state.

    ``.pivot/.gitignore`` is never touched: ``.pivot`` still holds the config and its lock. An
    old value that names no readable directory is reported as invalid, as 0.5.2 never read it.
    """
    root = project.get_project_root()
    new_state_dir = ensure_state_dir(root)
    invalid = ["The previous core.state_dir was invalid; nothing was moved."]
    if old_state_dir is None:
        return invalid
    if old_state_dir == new_state_dir:
        return []
    try:
        has_runtime_state = _has_runtime_state(old_state_dir)
    except FileNotFoundError:
        return []
    except OSError:
        return invalid
    if has_runtime_state:
        return [f"Existing state at {old_state_dir} is no longer used."]
    return []


def global_state_dir_refusal() -> str:
    """The refusal of a global ``core.state_dir`` write, worded as the ignored-value warning.

    A project file that is not UTF-8 raises ``config_files.not_utf8_error`` naming it: whether
    the project sets its own value cannot be read.
    """
    try:
        root: pathlib.Path | None = project.get_project_root()
    except exceptions.ProjectNotInitializedError:
        root = None
    shadowed = False
    if root is not None:
        try:
            shadowed = state_dir_is_configured(root)
        except UnicodeDecodeError as e:
            raise config_files.not_utf8_error(root / ".pivot" / "config.yaml") from e
    return ignored_global_state_dir_message(
        config_files.get_global_config_path(), root, shadowed=shadowed
    )
