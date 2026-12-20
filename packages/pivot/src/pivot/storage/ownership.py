"""Keep Pivot from deleting tracked and imported files that overlap stage outputs.

A stage output is Pivot's to replace. A tracked file, an imported file and their ``.pvt``
sidecars are the user's. ``track`` and ``import`` refuse a new path inside any pipeline's
declared output (``discovery.declared_outputs``). A project can still hold one from before that
check, so every write, restore or commit that replaces an output first looks for sidecars where
the replacement reaches and fails, naming them, before anything is removed. A forced restore of a
tracked path replaces that path's own content and nothing else: it fails the same way before it
would remove another tracked file, import or sidecar beneath it.

A stage may write a ``*.pvt`` file in a directory output. Such a file is the stage's when the
stage records it at that path (``stage_members``, the one rule every caller uses): its lock, the
hash a restore writes, its ``nocommit:<stage>`` record, or what this run writes lists it there,
and it is a sidecar Pivot cannot parse or a file whose content the stage recorded there. Pivot
adds a member to that record before it writes the file (``record_members``), so no member it
writes is ever unrecorded. A member is no tracked file: discovery leaves it out
(``member_skip.own_member_skip``). Every other ``*.pvt`` under an output is the user's, for
``pivot commit`` too, but where a run, its predictions and ``pivot status`` decide what runs, an
output whose stage's lock cannot be read: each ``*.pvt`` there is that stage's, which its decision
then fails (``members_reader``). ``forced_restore_refusal`` is the one decision behind every forced
restore, and ``swap_refusal`` makes it again at each target's swap, over the entry the swap removes.
"""

from __future__ import annotations

import enum
import functools
import logging
import os
import pathlib
import stat
from typing import TYPE_CHECKING, NamedTuple, NoReturn, NotRequired, TypedDict, final

import lmdb

from pivot import config, display, exceptions, project, types
from pivot import state_dir as state_dir_mod
from pivot.config import io as config_io
from pivot.storage import (
    cache,
    listing,
    lock,
    naming,
    path_forms,
    restore_record,
    state,
    track,
    workspace,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from pivot.registry import RegistryStageInfo
    from pivot.storage.store import WorkspaceStore

# The ``*.pvt`` files a stage claims in its outputs: path -> the content hashes the stage
# recorded at that path (none for a path this run returns, before it writes it). A ``*.pvt`` at a
# listed path is the stage's when it does not parse as a sidecar, or when its content is a
# recorded one.
type StageMembers = dict[pathlib.Path, frozenset[str]]

# Records ``*.pvt`` files (path -> content hash) as one stage's own before Pivot writes them:
# ``record_members`` bound to that stage.
type MemberRecorder = Callable[[Mapping[pathlib.Path, str]], None]


class StageClaims(TypedDict):
    """What one stage has recorded as its own ``*.pvt`` files, across its outputs.

    Read once per run or command (``stage_claims``, ``read_stage_claims``); ``stage_members``
    turns it into one output's members.
    """

    locked: Mapping[pathlib.Path, types.HashInfo]
    """Each output's ``normalized`` path -> the hash the stage's lock records for it."""
    no_commit: StageMembers
    """The members the stage's ``nocommit:`` record lists that still hold the recorded content."""
    recorder: MemberRecorder | None
    """Records the ``*.pvt`` files Pivot writes for the stage before it writes them; None when
    the caller writes none."""
    cache_dir: pathlib.Path | None
    """The cache object root (``<cache.dir>/files``) the stage's outputs are cached in."""
    locked_members: NotRequired[Callable[[pathlib.Path], listing.DirListing | None]]
    """An output's ``normalized`` path -> the listing of the directory the lock records for it,
    read from the listing file committed beside the lock (byte-checked, else the cache's copy;
    ``stage_claims``), or None when neither can be read. Without it, or with None, the listing is
    read from the cache alone."""
    published: cache.Published
    """The cache view at these ownership reads; downloads are recorded only by the row reader."""
    view: state_dir_mod.View
    """How the claims read the workspace: a prediction's walk's view, as the run's writes before
    each read leave it; the disk (``workspace.DISK``) for the run and every command outside a
    decision."""


class ReplacementKind(enum.StrEnum):
    """What a replaced path is: it decides where the check looks and how a refusal reads."""

    STAGE_OUTPUT = "stage_output"
    """A stage output: everything beneath it, and the sidecar for it and for each parent."""
    TRACKED = "tracked"
    """A tracked or git path restored to its own place: only what lies beneath it."""
    DESTINATION = "destination"
    """A path the user named (``pivot get --output``)."""


class Replacement(TypedDict):
    """A path Pivot is about to remove or replace."""

    path: pathlib.Path
    stage: str | None
    """The stage whose output ``path`` is, when the caller knows it."""
    kind: ReplacementKind


class DeclaredOutput(TypedDict):
    """A stage output some pipeline declares: its resolved path and the stage that writes it."""

    resolved: pathlib.Path
    stage: str


class SidecarOverlap(TypedDict):
    """A ``.pvt`` sidecar that replacing ``replacement`` would remove or orphan."""

    tracked_path: pathlib.Path | None
    """The path the sidecar tracks; None when Pivot cannot parse the sidecar."""
    pvt_path: pathlib.Path
    replacement: Replacement


class UnreadableOverlap(TypedDict):
    """A directory beneath ``replacement`` Pivot cannot read, so it cannot prove no tracked file
    hides inside it. A blocking overlap: Pivot refuses rather than delete what it cannot see."""

    unreadable_dir: pathlib.Path
    replacement: Replacement


class ForcedRestore(TypedDict):
    """A path a restore replaces (``checkout``, ``pull``, ``get`` or a stage write)."""

    replacement: Replacement
    restored: types.HashInfo | None
    """The hash the restore writes; None for a file restored from git or a stage output."""
    restored_members: NotRequired[listing.DirListing]
    """The listing of a restored directory, when the caller has read it (a committed listing
    file); without it the listing is read by ``read_restored_members``, else from the cache at
    the restored hash."""
    read_restored_members: NotRequired[Callable[[], listing.DirListing]]
    """Reads the listing of a restored directory (``restored_members``), called only when the
    path holds a ``*.pvt``; an error reading it leaves the listing to the cache."""
    claims: Callable[[], StageClaims] | None
    """For a stage output restored to its own path: reads the stage's claims, called only when
    the path holds a ``*.pvt``."""
    published: cache.Published
    """The cache the restore reads its ``.pvt`` files in, as the run's downloads leave it: a
    decision's for a stage output a prediction restores; for every other restore, which no
    download precedes, the cache at its object root as it stands. A sidecar read takes it here,
    never through ``claims``."""
    view: state_dir_mod.View
    """How the restore's checks read the workspace: a prediction's restore's, as the run's
    writes before it leave it; the disk (``workspace.DISK``) for every other restore."""
    written: NotRequired[StageMembers]
    """The ``*.pvt`` members a stage is about to write there."""
    metadata_checked: NotRequired[tuple[pathlib.Path, pathlib.Path]]
    """Successful stage metadata preflight, bound to its project root and replacement path.
    Only metadata is settled; every later check still inspects user-owned files."""


# A path a replacement must not remove: a user ``.pvt`` sidecar, or a directory Pivot could not
# read and so cannot clear of user files.
type OutputOverlap = SidecarOverlap | UnreadableOverlap


def overlap_path(overlap: OutputOverlap) -> pathlib.Path:
    """The path an overlap names: its ``.pvt`` sidecar, or the directory Pivot could not read."""
    if "unreadable_dir" in overlap:
        return overlap["unreadable_dir"]
    return overlap["pvt_path"]


def stage_output(path: pathlib.Path, stage: str | None = None) -> Replacement:
    return Replacement(path=path, stage=stage, kind=ReplacementKind.STAGE_OUTPUT)


def tracked_restore(path: pathlib.Path) -> Replacement:
    return Replacement(path=path, stage=None, kind=ReplacementKind.TRACKED)


def destination(path: pathlib.Path) -> Replacement:
    return Replacement(path=path, stage=None, kind=ReplacementKind.DESTINATION)


def normalized(path: pathlib.Path) -> pathlib.Path:
    """The logical absolute path the ownership walk compares (symlinks kept)."""
    return pathlib.Path(os.path.normpath(path.absolute()))


def _cached_listing(
    output_hash: types.DirHash, cache_dir: pathlib.Path | None, published: cache.Published
) -> listing.DirListing | None:
    """The listing the cache holds for a directory hash (``cache_dir``, else the configured
    cache, read as it stands: no download precedes a read with no cache directory) as the run's
    downloads leave it (``listing.read`` with ``published``), or None when it holds no usable
    copy: the directory's members are then unknown, so no ``*.pvt`` in it counts as the stage's
    and each is refused as the user's."""
    try:
        files_dir = cache_dir if cache_dir is not None else config.locate_cache_dir() / "files"
        return listing.read(None, output_hash, files_dir, view=workspace.DISK, published=published)
    except (
        exceptions.ListingMissingError,
        exceptions.CorruptListingError,
        exceptions.ProjectNotInitializedError,
    ):
        return None


def member_hashes(
    output_path: pathlib.Path,
    output_hash: types.HashInfo | None,
    *,
    members: listing.DirListing | None = None,
    cache_dir: pathlib.Path | None = None,
    published: cache.Published,
) -> dict[pathlib.Path, str]:
    """The ``*.pvt`` files ``output_hash`` puts in ``output_path``, each with its content hash.

    Only a directory hash lists files, whatever the output's tag is. Its files are in its
    listing: ``members`` when the caller has read it, else the cache's copy (``cache_dir``; None
    for the configured cache, read as it stands) as the run's downloads leave it
    (``published``)."""
    if output_hash is None or not types.is_dir_hash(output_hash):
        return {}
    if members is None:
        members = _cached_listing(output_hash, cache_dir, published)
        if members is None:
            return {}
    root = normalized(output_path)
    return {
        root / entry["relpath"]: entry["hash"]
        for entry in members["files"]
        if entry["relpath"].endswith(".pvt")
    }


def _hash_members(
    output_path: pathlib.Path,
    hashes: Iterable[tuple[types.HashInfo | None, listing.DirListing | None]],
    cache_dir: pathlib.Path | None,
    published: cache.Published,
) -> StageMembers:
    """The ``*.pvt`` files ``hashes`` put in ``output_path``, each with every hash recorded; each
    hash comes with its listing when the caller has read it (``member_hashes``)."""
    found = dict[pathlib.Path, set[str]]()
    for output_hash, members in hashes:
        listed = member_hashes(
            output_path, output_hash, members=members, cache_dir=cache_dir, published=published
        )
        for path, content_hash in listed.items():
            found.setdefault(path, set[str]()).add(content_hash)
    return {path: frozenset(recorded) for path, recorded in found.items()}


def _current_hash(
    path: pathlib.Path, published: cache.Published, view: state_dir_mod.View
) -> str | None:
    """The content hash of the file at ``path`` as the run's downloads leave it
    (``cache.hash_file_record``, which reads a symlink to an object a download publishes as that
    object), or None where no file is there: nothing, a directory, a FIFO, a socket or a device,
    and, read through ``view``, an entry the run's writes before the read remove or a link whose
    resolution meets one (``View.removed``). A regular file there that cannot be read raises."""
    if (restored := view.restored(path)) is not None:
        record = restored.file()
        return None if record is None else record["hash"]
    if view.removed(path):
        return None
    try:
        return cache.hash_file_record(path, published=published, view=view)["hash"]
    except OSError:
        if path.is_file():
            raise
        return None


def stage_members(
    output_path: pathlib.Path,
    claims: StageClaims | None,
    *,
    restored: types.HashInfo | None = None,
    restored_members: listing.DirListing | None = None,
    returned: StageMembers | None = None,
    moved_to: pathlib.Path | None = None,
) -> StageMembers:
    """The stage's own ``*.pvt`` files in ``output_path``: the one rule every write, restore,
    commit and warning uses.

    A file is listed when the hash the stage's lock records for the output lists it, or the hash
    a restore writes (``restored``), or the stage's ``nocommit:`` record, or what this run writes
    (``returned``). Whether the output is a directory is read from those hashes and from what
    the run writes, never from the output's tag: a ``PathOnly`` output can be a directory too.

    At a path the lock or the restored hash lists, the file's current content is recorded too
    when Pivot holds it in the cache: a lock that changed through git lists the content of
    another run there, and the stage's own file from the run before is cached. Replacing such a
    file loses nothing the cache cannot restore. That content is read under ``moved_to`` when a
    restore has renamed the output there to swap the restored one in.
    """
    found = dict[pathlib.Path, set[str]]()
    root = normalized(output_path)
    locked = claims["locked"].get(root) if claims is not None else None
    cache_dir = claims["cache_dir"] if claims is not None else None
    published = claims["published"] if claims is not None else cache.Published(cache_dir)
    locked_members = (
        claims["locked_members"](root)
        if claims is not None and locked is not None and "locked_members" in claims
        else None
    )
    hashes = ((restored, restored_members), (locked, locked_members))
    for path, recorded in _hash_members(output_path, hashes, cache_dir, published).items():
        found[path] = set(recorded)
        located = path if moved_to is None else moved_to / path.relative_to(root)
        content = (
            None
            if claims is None or cache_dir is None
            else _current_hash(located, published, claims["view"])
        )
        if content is not None and content not in recorded and published.holds(content):
            found[path].add(content)
    sources = list[StageMembers]()
    if claims is not None:
        sources.append(claims["no_commit"])
    if returned is not None:
        sources.append(returned)
    for source in sources:
        for path, recorded in source.items():
            found.setdefault(path, set[str]()).update(recorded)
    return {path: frozenset(recorded) for path, recorded in found.items()}


def record_members(
    project_root: pathlib.Path,
    state_dir: pathlib.Path,
    stage_name: str,
    members: Mapping[pathlib.Path, str],
) -> None:
    """Record ``members`` (path -> content hash), ``*.pvt`` files Pivot is about to write in the
    stage's outputs, as the stage's own, in its ``nocommit:<stage>`` record.

    Every path that writes such a file calls this first, so a crash leaves at worst a record
    without a file, which claims nothing. Opens no StateDB when there is nothing to record.

    Raises:
        exceptions.MemberRecordError: The record could not be written (the write lock timed
            out, the database is full or read-only, or it cannot be opened). The caller must not
            write the members; it fails, naming the stage and the reason.
    """
    if not members:
        return
    root = normalized(project_root)
    relative = {
        normalized(path).relative_to(root).as_posix(): content_hash
        for path, content_hash in members.items()
    }
    try:
        with state.StateDB(state_dir) as state_db:
            state_db.add_no_commit_pvt_members(stage_name, relative)
    except (
        exceptions.PivotDBWriteTimeoutError,
        state.StateDBError,
        lmdb.Error,
        OSError,
        RuntimeError,
    ) as exc:
        raise exceptions.MemberRecordError(
            f"Stage '{stage_name}' cannot record its .pvt output files "
            + f"({', '.join(sorted(relative))}) as its own before writing them: {exc}. "
            + "Pivot wrote none of them; fix the state database and rerun."
        ) from exc


def record_restored(
    read_claims: Callable[[], StageClaims],
    output_path: pathlib.Path,
    restored: types.HashInfo,
    members: listing.DirListing | None = None,
    *,
    cache_dir: pathlib.Path | None,
) -> None:
    """Record the ``*.pvt`` files restoring ``restored`` writes in ``output_path`` as the stage's,
    before the restore writes them, unless the stage's lock records that hash for the output
    (the lock already lists them). ``members`` is a restored directory's listing when the caller
    has read it, else the listing in the cache at ``cache_dir`` (the object root) as it stands:
    a restore is the run's own, which no download precedes here. Reads the claims only when
    there is a file to record."""
    members_written = member_hashes(
        output_path,
        restored,
        members=members,
        cache_dir=cache_dir,
        published=cache.Published(cache_dir),
    )
    if not members_written:
        return
    claims = read_claims()
    if claims["recorder"] is None or claims["locked"].get(normalized(output_path)) == restored:
        return
    claims["recorder"](members_written)


def _no_commit_members(
    project_root: pathlib.Path,
    record: types.NoCommitRecord | None,
    published: cache.Published,
    view: state_dir_mod.View,
) -> StageMembers:
    """The ``*.pvt`` members the stage's ``nocommit:`` record lists that still hold what Pivot
    wrote there, each with that content hash, read through ``view`` (``_current_hash``).

    A record outlives a write the lock's outputs later replace, so a member counts only while
    its content is the recorded one: a user's file put at that path later stays the user's.
    """
    if record is None or "pvt_members" not in record:
        return {}
    root = normalized(project_root)
    members = dict[pathlib.Path, frozenset[str]]()
    for relpath, content_hash in record["pvt_members"].items():
        path = root / relpath
        if _current_hash(path, published, view) == content_hash:
            members[path] = frozenset([content_hash])
    return members


def stage_claims(
    project_root: pathlib.Path,
    locked: Mapping[pathlib.Path, types.HashInfo],
    no_commit_record: types.NoCommitRecord | None,
    *,
    cache_dir: pathlib.Path | None,
    recorder: MemberRecorder | None = None,
    listing_readers: Mapping[pathlib.Path, Callable[[], listing.DirListing]] | None = None,
    published: cache.Published,
    view: state_dir_mod.View,
) -> StageClaims:
    """A stage's claims: ``locked`` maps each output path to the hash the stage's lock records
    for it, and ``no_commit_record`` is the stage's ``nocommit:`` record, both read in the cache
    as the run's downloads leave it (``published``) and the workspace through ``view``.
    ``listing_readers`` maps a directory output's path to a reader of the listing committed
    beside the lock (``listing.read``); each is called at most once, when an output holds a
    ``*.pvt``."""
    readers = {normalized(path): reader for path, reader in (listing_readers or {}).items()}

    @functools.cache
    def locked_members(output_path: pathlib.Path) -> listing.DirListing | None:
        reader = readers.get(output_path)
        if reader is None:
            return None
        try:
            return reader()
        except (exceptions.PivotError, OSError):
            # Neither the committed file nor the cache gives the listing: its members are
            # unknown, so every *.pvt there is refused as the user's
            return None

    return StageClaims(
        locked={normalized(path): output_hash for path, output_hash in locked.items()},
        no_commit=_no_commit_members(project_root, no_commit_record, published, view),
        recorder=recorder,
        cache_dir=cache_dir,
        locked_members=locked_members,
        published=published,
        view=view,
    )


def read_stage_claims(
    project_root: pathlib.Path,
    stage_name: str,
    state_dir: pathlib.Path,
    locked: Mapping[pathlib.Path, types.HashInfo],
    *,
    cache_dir: pathlib.Path | None,
    recorder: MemberRecorder | None = None,
    listing_readers: Mapping[pathlib.Path, Callable[[], listing.DirListing]] | None = None,
) -> StageClaims:
    """``stage_claims``, reading the stage's ``nocommit:`` record (``_no_commit_record``), in the
    cache as it stands and the workspace on the disk: its one caller, ``storage.restore``, which
    only `pivot pull` and `pivot get` reach, decides no stage."""
    return stage_claims(
        project_root,
        locked,
        _no_commit_record(stage_name, state_dir),
        cache_dir=cache_dir,
        recorder=recorder,
        listing_readers=listing_readers,
        published=cache.Published(cache_dir),
        view=workspace.DISK,
    )


def _no_commit_record(stage_name: str, state_dir: pathlib.Path) -> types.NoCommitRecord | None:
    """The stage's ``nocommit:`` record in the StateDB in ``state_dir`` (opened read-only, never
    created; ``state.open_readonly``), or None.

    A record that cannot be read (a damaged or unwritable database) is taken as absent: a
    ``*.pvt`` only it lists is then the user's, which every restore refuses, and the members the
    lock lists are still the stage's. A command never fails for want of the record.
    """
    try:
        with state.open_readonly(state_dir, create=False) as state_db:
            if state_db is not None:
                return state_db.get_no_commit_record(stage_name)
    except (OSError, lmdb.Error) as error:
        logger.debug("No nocommit: record for %s in %s: %s", stage_name, state_dir, error)
    return None


def lock_listing_readers(
    stage_lock: lock.StageLock,
    lock_data: types.LockData | None,
    paths: Mapping[types.ArtifactIdentity, pathlib.Path],
    cache_dir: pathlib.Path | None,
    *,
    published: cache.Published,
    view: state_dir_mod.View,
) -> dict[pathlib.Path, Callable[[], listing.DirListing]]:
    """For each directory output ``lock_data`` records at one of ``paths``, a reader of its
    listing: the file committed beside the lock (``StageLock.output_listing_path``), read through
    ``view`` and byte-checked, else the cache's copy as the run's downloads leave it
    (``listing.read`` with ``published``). A lock an older pivot wrote listed each directory
    inline, and ``StageLock.read`` put that listing in the cache, so only the cache is read
    (``lock.committed_listing``)."""
    readers: dict[pathlib.Path, Callable[[], listing.DirListing]] = {}
    if lock_data is None:
        return readers
    for identity, output_hash in lock_data["output_hashes"].items():
        path = paths.get(identity)
        if path is None or not types.is_dir_hash(output_hash):
            continue
        committed = lock.committed_listing(lock_data, stage_lock.output_listing_path(identity))
        readers[path] = functools.partial(
            listing.read, committed, output_hash, cache_dir, view=view, published=published
        )
    return readers


def _same_location(path_a: pathlib.Path, path_b: pathlib.Path) -> bool:
    if path_a == path_b:
        return True
    # samefile when both exist (handles hardlinks, case-insensitivity)
    if path_a.exists() and path_b.exists():
        try:
            return path_a.samefile(path_b)
        except OSError:
            return False
    return False


def paths_overlap(path_a: pathlib.Path, path_b: pathlib.Path) -> bool:
    """Whether two paths are the same location, or one lies inside the other."""
    return (
        _same_location(path_a, path_b)
        or path_a.is_relative_to(path_b)
        or path_b.is_relative_to(path_a)
    )


def _lstat_mode(path: str | pathlib.Path, view: state_dir_mod.View) -> int | None:
    """``lstat(path).st_mode`` read through ``view``, None when nothing is at ``path``, or 0 (no
    file type) when ``lstat`` fails otherwise.

    The checks below ask this first, so a path where nothing is costs one read. Only
    ``_find_sidecars`` reads on past a 0: it asks ``state_dir.is_file`` and
    ``state_dir.is_symlink`` through ``view`` whether a sidecar stands there, and the last raises
    each error but no file and a path it cannot encode. ``_find_in_tree`` walks only a path this
    reads as a directory. Through the disk (``workspace.DISK``, the run's view) it is
    ``os.lstat`` of ``path`` itself, as ``Disk.lstat`` reads: a string ``_find_sidecars`` gives is
    normalized and ends in ``.pvt``, so a path object made of it names the same entry.
    """
    try:
        if view is workspace.DISK:
            return os.lstat(path).st_mode
        return view.lstat(pathlib.Path(path)).st_mode
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return 0


def _member(directory: str, name: str) -> str:
    """The relpath of ``name`` in the directory ``directory`` (``"."``, the walk's root, or a
    relpath under it)."""
    return name if directory == "." else f"{directory}/{name}"


def is_stage_member(
    pvt_path: pathlib.Path,
    data: track.PvtData | None,
    members: StageMembers,
    located: pathlib.Path,
    cache_dir: pathlib.Path,
) -> bool:
    """Whether the ``*.pvt`` at ``pvt_path``, whose bytes are at ``located``, is a member, read in
    the cache at ``cache_dir`` (the object root) and on the disk as they stand (``_is_member``):
    the start's member check, before the run writes anything."""
    return _is_member(pvt_path, data, members, located, cache.Published(cache_dir), workspace.DISK)


def _is_member(  # noqa: PLR0913 - the sidecar beside where its content is read
    pvt_path: pathlib.Path,
    data: track.PvtData | None,
    members: StageMembers,
    located: pathlib.Path,
    published: cache.Published,
    view: state_dir_mod.View,
) -> bool:
    """Whether the ``*.pvt`` at ``pvt_path``, whose bytes are at ``located`` and parse to
    ``data``, is a member: listed, and either unparsed or holding a recorded content as the
    run's downloads leave it (``published``) and as read through ``view`` (``_current_hash``)."""
    if pvt_path not in members:
        return False
    return data is None or _current_hash(located, published, view) in members[pvt_path]


def read_sidecar(
    path: pathlib.Path, published: cache.Published, view: state_dir_mod.View
) -> track.PvtData | None:
    """The ``.pvt`` at ``path`` as the run reads it once its downloads and its writes before the
    read ran (``track.read_pvt_file``): a symlink whose resolution the writes remove reads
    nothing, as the run's read of a link left dangling (``View.removed``), whatever its target
    is; a symlink to an object a download publishes, which the cache lacks now, reads that
    object's bytes (``cache.Published.linked_bytes``, ``track.read_pvt_bytes``); None where
    those bytes are not read either."""
    if (restored := view.restored(path)) is not None:
        record = restored.file()
        if record is None:
            return None
        try:
            return track.read_pvt_bytes(published.file_bytes(record["hash"]), path)
        except OSError:
            return None
    if view.removed(path):
        return None
    data = track.read_pvt_file(path)
    if data is not None or not path.is_symlink():
        return data
    linked = published.linked_bytes(path, view)
    return None if linked is None else track.read_pvt_bytes(linked, path)


def _find_sidecars(  # noqa: PLR0913 - the walk's bounds beside what it reads
    root: str,
    replacement: Replacement,
    output_path: pathlib.Path,
    found: dict[pathlib.Path, OutputOverlap],
    checked: set[str],
    published: cache.Published,
    view: state_dir_mod.View,
) -> None:
    """Add to ``found`` each sidecar that claims ``output_path`` or a directory above it, up to
    the project root ``root``, read as the run's downloads leave it (``published``,
    ``read_sidecar``) and through ``view``; a tracked path's own restore looks at none.
    ``checked`` holds the paths already looked at."""
    root_prefix = os.path.join(root, "")
    # Normalized absolute strings: is_relative_to is a prefix test, parent is dirname
    current = str(output_path) if replacement["kind"] is not ReplacementKind.TRACKED else root
    while current != root and current.startswith(root_prefix) and current not in checked:
        checked.add(current)
        # The sidecar get_pvt_path names: the path's own name with ".pvt" appended
        mode = _lstat_mode(current + ".pvt", view)
        if mode is not None:
            current_path = pathlib.Path(current)
            pvt_path = track.get_pvt_path(current_path)
            if (
                stat.S_ISREG(mode)
                or stat.S_ISLNK(mode)
                or (
                    mode == 0
                    and (
                        state_dir_mod.is_file(view, pvt_path)
                        or state_dir_mod.is_symlink(view, pvt_path)
                    )
                )
            ):
                data = read_sidecar(pvt_path, published, view)
                if data is None or pvt_path.parent / data["path"] == current_path:
                    found[pvt_path] = SidecarOverlap(
                        tracked_path=None if data is None else current_path,
                        pvt_path=pvt_path,
                        replacement=replacement,
                    )
        current = os.path.dirname(current)


def _find_in_tree(  # noqa: PLR0913 - the walk's place beside what it reads
    output_path: pathlib.Path,
    replacement: Replacement,
    members_of: Callable[[pathlib.Path], StageMembers] | None,
    found: dict[pathlib.Path, OutputOverlap],
    published: cache.Published,
    view: state_dir_mod.View,
    moved_to: pathlib.Path | None = None,
) -> None:
    """Add to ``found`` each ``*.pvt`` under ``output_path`` that is not one of its members, read
    as the run's downloads leave it (``published``, ``read_sidecar``, ``_is_member``), and each
    directory there Pivot cannot read, as the run's walk meets them once its earlier writes ran
    (``_walk_viewed``, through ``view``).

    ``moved_to`` is where the entry at ``output_path`` is now, when a restore has renamed it
    aside to swap the restored one in: the walk reads it there, and still names each file at its
    place under ``output_path``.
    """
    walked = output_path if moved_to is None else moved_to
    # A file output, or nothing, is the common case: one lstat answers it. A link is replaced,
    # not followed, and another non-directory holds no file.
    mode = _lstat_mode(walked, view)
    if mode is None or not stat.S_ISDIR(mode):
        return
    members: StageMembers | None = None
    unreadable = list[OSError]()
    for parent, name, is_dir in _walk_viewed(walked, view, unreadable.append):
        if is_dir or not name.endswith(".pvt"):
            continue
        located = parent / name
        if not view.lexists(located):
            continue
        pvt_path = located if moved_to is None else output_path / located.relative_to(moved_to)
        data = read_sidecar(located, published, view)
        if members is None:
            members = members_of(output_path) if members_of is not None else {}
        if _is_member(pvt_path, data, members, located, published, view):
            continue
        found[pvt_path] = SidecarOverlap(
            tracked_path=None if data is None else pvt_path.parent / data["path"],
            pvt_path=pvt_path,
            replacement=replacement,
        )
    # A directory the walk could not enter may hide a tracked file; block it, never skip it.
    for error in unreadable:
        if error.filename is None:
            continue
        blocked = pathlib.Path(error.filename)
        if moved_to is not None:
            blocked = output_path / blocked.relative_to(moved_to)
        found.setdefault(
            blocked, UnreadableOverlap(unreadable_dir=blocked, replacement=replacement)
        )


def _walk_viewed(
    directory: pathlib.Path,
    view: state_dir_mod.View,
    on_error: Callable[[OSError], None] | None = None,
) -> Iterator[tuple[pathlib.Path, str, bool]]:
    """Each entry under ``directory`` that the run's walk of it (``os.walk``, top down, entering
    no symlink) meets once the run's earlier writes ran, read through ``view``: the directory
    holding it, its name, and whether the walk sorts it as a directory, as ``os.walk`` sorts a
    symlink by following it.

    The disk's entries come first, each directory's before those of its subdirectories, but
    those the run's writes touch, which a prediction's view leaves out unread: each entry its
    removals delete (``View.skipped``), each one a restore of them writes (``View.restored_in``),
    and all of them where a restore writes ``directory`` or a directory holding it
    (``View.restored``). A symlink is sorted by what it names once those writes ran
    (``state_dir.is_dir`` through ``view``): one naming a directory, a restored one included, is
    a directory the walk does not enter, and any other a file, one whose resolution meets a
    removed entry included. Then each file and empty directory those restores leave in
    ``directory`` (``_restored_entries``), each after any directory holding it that no entry
    before it gave; a directory a restore links as the cache's whole tree is not given.

    Each error the walk meets on the disk goes to ``on_error`` as the walk meets it, as
    ``os.walk``'s ``onerror``, but one the run's walk does not meet (``_walk_meets``); without
    ``on_error`` the walk goes on past it."""
    skipped = view.skipped(directory)
    restored = {relpath for relpath, _ in view.restored_in(directory)}
    # The directories given, by path, so the directories holding restored entries come once
    given = set[str]()
    pending = [os.fspath(directory)] if view.restored(directory) is None else []
    while pending:
        top = pending.pop()
        try:
            with os.scandir(top) as listed:
                entries = list(listed)
        except OSError as error:
            if on_error is not None and _walk_meets(error, view):
                on_error(error)
            continue
        parent = pathlib.Path(top)
        relative = os.path.relpath(top, directory)
        entered = list[str]()
        for entry in entries:
            try:
                is_link = entry.is_symlink()
                is_dir = entry.is_dir()
            except OSError:
                is_link, is_dir = False, False
            if (skipped is not None or restored) and _left_out(
                _member(relative, entry.name), is_dir, skipped, restored
            ):
                continue
            if is_link:
                is_dir = state_dir_mod.is_dir(view, pathlib.Path(entry.path))
            elif is_dir:
                entered.append(entry.path)
            if is_dir and restored:
                given.add(entry.path)
            yield parent, entry.name, is_dir
        pending.extend(reversed(entered))
    for relpath, is_dir in _restored_entries(directory, view):
        parts = relpath.split("/")
        for depth in range(1, len(parts) + 1 if is_dir else len(parts)):
            holder = directory.joinpath(*parts[:depth])
            if os.fspath(holder) not in given:
                given.add(os.fspath(holder))
                yield holder.parent, holder.name, True
        if not is_dir:
            yield directory.joinpath(*parts[:-1]), parts[-1], False


def _walk_meets(error: OSError, view: state_dir_mod.View) -> bool:
    """Whether the run's walk meets ``error``, which the walk met on the disk: not one naming a
    directory the run's earlier writes remove (``View.removed``), nor a ``FileNotFoundError``
    for a directory ``view`` holds, which a restore of those writes makes."""
    if error.filename is None:
        return True
    failed = pathlib.Path(error.filename)
    return not view.removed(failed) and not (
        isinstance(error, FileNotFoundError) and state_dir_mod.is_dir(view, failed)
    )


def _left_out(
    relpath: str,
    is_dir: bool,
    skipped: Callable[[str, bool], bool] | None,
    restored: set[str],
) -> bool:
    """Whether the walk leaves out the entry at ``relpath``: one the view's removals delete
    (``skipped``), or one a restore writes (``restored``), which ``_restored_entries`` gives."""
    return relpath in restored or (skipped is not None and skipped(relpath, is_dir))


def _restored_entries(directory: pathlib.Path, view: state_dir_mod.View) -> list[tuple[str, bool]]:
    """Each file (False) and empty directory (True), by its relpath, that the run's earlier
    restores leave inside ``directory``, still standing after any later removal, in listing
    order: the listing a restore that writes ``directory`` or a directory holding it leaves there
    (``View.restored``), as each restore inside it then writes over it
    (``restore_record.restored_listing``, ``View.restored_in``)."""
    entries = view.restored_in(directory)
    enclosing = view.restored(directory)
    base = None if enclosing is None else enclosing.directory()
    if base is None and not entries:
        return []
    members = restore_record.restored_listing(
        listing.DirListing(files=[], empty_dirs=[]) if base is None else base, entries
    )
    found = [(entry["relpath"], False) for entry in members["files"]]
    found.extend((relpath, True) for relpath in members["empty_dirs"])
    return [(relpath, is_dir) for relpath, is_dir in found if not view.removed(directory / relpath)]


def find_output_overlaps(
    project_root: pathlib.Path,
    replacements: Sequence[Replacement],
    members_of: Callable[[pathlib.Path], StageMembers] | None = None,
    *,
    published: cache.Published,
    view: state_dir_mod.View,
) -> list[OutputOverlap]:
    """Find what replacing each path would remove or orphan: a user ``.pvt`` sidecar, or a
    directory Pivot cannot read, each ``.pvt`` read as the run's downloads leave the cache
    (``published``; the run's is empty), and the workspace through ``view``: a prediction's, as
    the run's writes before it leave it; the disk for the run.

    Looks only where a replacement reaches. For a stage output or a destination, at the path and
    at each directory above it up to the project root, the sidecar Pivot would write for that
    path counts unless it parses and names another path; a tracked path's own restore leaves its
    own sidecar and those above it as they are. Under a path that is a real directory (removing a
    symlink removes nothing it points to), every ``*.pvt`` file counts unless it is one of the
    path's own members: ``members_of`` maps a replaced path to them and is called only for a path
    that holds a ``*.pvt``.

    A directory under such a path that Pivot cannot read blocks the replacement too (the walk
    reports it, ``_walk_viewed``): Pivot cannot prove no tracked file hides inside, so it refuses
    rather than skip it.

    It never walks the rest of the project, so it does not see a hand-edited ``.pvt`` elsewhere
    whose ``path`` names a file inside an output; Pivot never writes one.
    """
    root = str(normalized(project_root))
    found = dict[pathlib.Path, OutputOverlap]()
    checked = set[str]()
    for replacement in replacements:
        output_path = normalized(replacement["path"])
        _find_sidecars(root, replacement, output_path, found, checked, published, view)
        _find_in_tree(output_path, replacement, members_of, found, published, view)
    return sorted(found.values(), key=overlap_path)


def display_path(path: pathlib.Path, project_root: pathlib.Path) -> str:
    """``path`` relative to ``project_root`` when it lies inside it, else as given."""
    relative = project.relative_within(path, project_root)
    return str(path if relative is None else relative)


def _label(replacement: Replacement, project_root: pathlib.Path) -> str:
    path = display_path(replacement["path"], project_root)
    match replacement["kind"]:
        case ReplacementKind.DESTINATION:
            return f"destination '{path}'"
        case ReplacementKind.TRACKED:
            return f"restored path '{path}'"
        case ReplacementKind.STAGE_OUTPUT:
            if replacement["stage"] is None:
                return f"stage output '{path}'"
            return f"output '{path}' of stage '{replacement['stage']}'"


def _relation(path: pathlib.Path, replaced: pathlib.Path) -> str:
    if path == replaced:
        return "is"
    if path.is_relative_to(replaced):
        return "is inside"
    return "contains"


def _describe(overlap: OutputOverlap, project_root: pathlib.Path) -> str:
    label = _label(overlap["replacement"], project_root)
    replaced = normalized(overlap["replacement"]["path"])
    if "unreadable_dir" in overlap:
        directory = display_path(overlap["unreadable_dir"], project_root)
        relation = _relation(normalized(overlap["unreadable_dir"]), replaced)
        return (
            f"directory '{directory}', which Pivot cannot read, {relation} {label}; "
            + "Pivot cannot tell whether a tracked file is inside it"
        )
    pvt = display_path(overlap["pvt_path"], project_root)
    tracked_path = overlap["tracked_path"]
    if tracked_path is not None:
        tracked = display_path(tracked_path, project_root)
        relation = _relation(normalized(tracked_path), replaced)
        return f"tracked path '{tracked}' (sidecar '{pvt}') {relation} {label}"
    unreadable = f"sidecar '{pvt}', which this version of Pivot cannot read,"
    if overlap["pvt_path"].is_relative_to(replaced):
        return f"{unreadable} is inside {label}"
    data_path = track.get_data_path(overlap["pvt_path"])
    if data_path == replaced:
        return f"{unreadable} may track {label} itself"
    shown = display_path(data_path, project_root)
    return f"{unreadable} may track '{shown}', which contains {label}"


def refuse_output_replacements(
    project_root: pathlib.Path,
    replacements: Sequence[Replacement],
    members_of: Callable[[pathlib.Path], StageMembers] | None = None,
    *,
    published: cache.Published,
    view: state_dir_mod.View,
) -> None:
    """Fail, naming each one, before replacing these paths would remove a user's sidecar, read
    as the run's downloads leave the cache (``published``) and through ``view``
    (``find_output_overlaps``)."""
    overlaps = find_output_overlaps(
        project_root, replacements, members_of, published=published, view=view
    )
    if overlaps:
        raise ownership_error(project_root, overlaps)


def ownership_error(
    project_root: pathlib.Path, overlaps: Sequence[OutputOverlap]
) -> exceptions.OutputOwnershipError:
    """The refusal naming each overlap; its first and last lines fit the kinds of path replaced."""
    details = display.join(
        "\n", [f"  - {_describe(overlap, project_root)}" for overlap in overlaps]
    )
    kinds = {overlap["replacement"]["kind"] for overlap in overlaps}
    if kinds == {ReplacementKind.DESTINATION}:
        header = "Refusing to replace a path that holds user-owned files:"
        remedy = "Choose another --output path, or move each tracked path and its sidecar first."
    elif kinds == {ReplacementKind.TRACKED}:
        header = "Refusing to restore a path over other user-owned files beneath it:"
        remedy = "Move each tracked path and its sidecar out of the restored path, then rerun."
    elif kinds == {ReplacementKind.STAGE_OUTPUT}:
        header = "Refusing to replace a stage output that holds user-owned files:"
        remedy = (
            "Move each tracked path and its sidecar outside every stage output (for example "
            + "under data/raw/), then rerun."
        )
    else:
        header = "Refusing to replace paths that hold user-owned files:"
        remedy = (
            "Move each tracked path and its sidecar outside every stage output and every "
            + "restored path (for example under data/raw/), then rerun."
        )
    return exceptions.OutputOwnershipError(
        display.compose(
            "{header}\n{details}\n{remedy}", header=header, details=details, remedy=remedy
        )
    )


def _restored_listing(target: ForcedRestore) -> listing.DirListing | None:
    """The listing of the directory ``target`` restores, when its caller read it or gave a reader;
    None leaves the listing to the cache (``member_hashes``)."""
    members = target.get("restored_members")
    if members is not None or "read_restored_members" not in target:
        return members
    try:
        return target["read_restored_members"]()
    except (exceptions.PivotError, OSError):
        return None


def _restore_members(
    target: ForcedRestore, output_path: pathlib.Path, *, moved_to: pathlib.Path | None = None
) -> StageMembers:
    """The ``*.pvt`` files under a restored path that its restore may replace; ``moved_to`` is
    where the entry at the path is now (``stage_members``)."""
    match target["replacement"]["kind"]:
        case ReplacementKind.STAGE_OUTPUT:
            claims = target["claims"]() if target["claims"] is not None else None
            return stage_members(
                output_path,
                claims,
                restored=target["restored"],
                restored_members=_restored_listing(target),
                returned=target.get("written"),
                moved_to=moved_to,
            )
        case ReplacementKind.TRACKED:
            # A tracked path's own content: what the restore writes and what its sidecar lists now
            published = target["published"]
            current = read_sidecar(track.get_pvt_path(output_path), published, target["view"])
            return _hash_members(
                output_path,
                (
                    (target["restored"], _restored_listing(target)),
                    (track.pvt_to_hash_info(current) if current is not None else None, None),
                ),
                published.cache_dir,
                published,
            )
        case ReplacementKind.DESTINATION:
            return {}


def _restore_overlaps(
    project_root: pathlib.Path, target: ForcedRestore, entry: pathlib.Path
) -> list[OutputOverlap]:
    """Find user-owned files the restore of ``target`` removes from ``entry``, each ``.pvt``
    read in the cache its target names (``ForcedRestore.published``) and the workspace through
    its view (``ForcedRestore.view``); the stage's claims are read only where a ``*.pvt`` is
    found under the path (``ForcedRestore.claims``).

    ``entry`` is either the target path before its replacement or the old directory renamed aside
    for its swap. In the latter case, ``moved_to`` makes each reported path read as where it was
    beneath the target, not the temporary backup name.
    """
    view = target["view"]
    if not view.lexists(entry):
        return []
    replacement = target["replacement"]
    output_path = normalized(replacement["path"])
    location = normalized(entry)
    moved_to = None if location == output_path else location
    published = target["published"]
    found = dict[pathlib.Path, OutputOverlap]()
    _find_sidecars(
        str(normalized(project_root)),
        replacement,
        output_path,
        found,
        set[str](),
        published,
        view,
    )
    _find_in_tree(
        output_path,
        replacement,
        functools.partial(_restore_members, target, moved_to=moved_to),
        found,
        published,
        view,
        moved_to,
    )
    return sorted(found.values(), key=overlap_path)


def _replaced_control_directory(
    path: pathlib.Path, project_root: pathlib.Path, view: state_dir_mod.View
) -> pathlib.Path | None:
    """A real control-named directory the target would replace, not a file beneath one, read
    through ``view``."""
    if path.name not in {".git", ".pivot"} or not path.is_relative_to(project_root):
        return None
    if state_dir_mod.is_symlink(view, path) or not state_dir_mod.is_dir_strict(view, path):
        return None
    return path


class _Protected(NamedTuple):
    """A location no replacement may reach (``_metadata_controls``, ``control_path_refusal``)."""

    control: pathlib.Path
    """The control path a refusal names."""
    value: str
    """The location, a normalized absolute path, as a string."""
    prefix: str
    """``value`` with a separator after it, so a prefix test keeps component boundaries."""
    inside: bool
    """Whether a replacement inside the location is refused too: for a control path and where
    one resolves; not for an entry a control path's resolution only walks through, whose other
    contents are no control path's."""


@functools.lru_cache(maxsize=64)
def _metadata_controls(
    root: pathlib.Path,
    physical_root: pathlib.Path,
    state_dirs: tuple[pathlib.Path, ...],
    cache_root: pathlib.Path,
    layout: naming.StoreLayout,
) -> tuple[_Protected, ...]:
    """Resolve controls once per logical/physical root, readable state directories, cache
    location and store layout: each control path and where it resolves, named by that control
    path, then each other entry its resolution walks through on the disk
    (``workspace.walked_entries``), named by the first control path whose walk meets it.
    Replacing such an entry, or a directory holding it, cuts the control path off as replacing
    the control path does: a symlink on the way, or a directory the walk leaves again by ``..``.
    The refusal keeps every write of the run from removing one of them, so the disk shows them as
    the run and every prediction alike find them. The state directory's control paths are those
    of each readable state directory (``state_dirs``, ``state_dir.readable_state_dirs``, the
    located one first): a removal reads and clears ``nocommit:`` records in the other one's
    database too.

    The physical root, the readable state directories and the layout are cache-key inputs:
    repointing a root or linked object store, or a config change that moves the other state
    directory (``core.state_dir`` and its fallback), must not reuse the controls resolved
    through its previous binding.
    """
    state_root = state_dirs[0]
    marker_is_state = state_root.resolve() == (root / ".pivot").resolve()
    controls = sorted(
        {
            *(base / ".git" for base in {root, physical_root}),
            *(base / ".pivot" for base in {root, physical_root} if marker_is_state),
            *config_io.control_paths(root),
            *(
                control
                for state_dir in state_dirs
                for control in state_dir_mod.control_paths(state_dir)
            ),
            lock.get_stages_dir(state_root),
            *naming.control_paths(cache_root, layout),
        }
    )
    located = dict[pathlib.Path, pathlib.Path]()
    for control in controls:
        for location in (control, control.resolve()):
            located.setdefault(location, control)
    walked = dict[pathlib.Path, pathlib.Path]()
    for control in controls:
        for entry in workspace.walked_entries(control):
            walked.setdefault(entry, control)
    return (
        *(
            _Protected(control, os.fspath(location), os.path.join(location, ""), True)
            for location, control in sorted(located.items())
        ),
        *(
            _Protected(control, os.fspath(entry), os.path.join(entry, ""), False)
            for entry, control in sorted(walked.items())
            if entry not in located
        ),
    )


def control_path_refusal(
    project_root: pathlib.Path, replacements: Iterable[Replacement], view: state_dir_mod.View
) -> exceptions.OutputOwnershipError | None:
    """Refuse actual project controls and replacement of unowned control-named directories.

    A tracked file beneath a nested .git/.pivot is data, unless it is in an actual control path.
    Stage-owned members stay data. Leaf symlinks are replaced, not followed. A replaced path's
    directory is resolved through ``view`` (``View.resolve``): a prediction's, so a link the
    run's writes before the restore remove leads nowhere, as it does for the run; the disk for
    the run and every command. A replacement that is or holds an entry a control path's
    resolution walks through is refused as overlapping the way to that control path
    (``_metadata_controls``).
    """
    root = normalized(project_root)
    physical_root = view.resolve(root)
    state_root = state_dir_mod.locate_state_dir(root)
    cache_root = (
        config.locate_cache_dir(root)
        if state_dir_mod.is_dir(view, root / ".pivot")
        else state_root / "cache"
    )
    protected = _metadata_controls(
        root,
        physical_root,
        tuple(state_dir_mod.readable_state_dirs(state_root)),
        cache_root,
        naming.store_layout(cache_root),
    )
    refused = list[str]()
    for replacement in replacements:
        value = replacement["path"]
        path = normalized(value if value.is_absolute() else root / value)
        locations = (path, view.resolve(path.parent) / path.name)
        control = (
            None
            if replacement["kind"] == ReplacementKind.STAGE_OUTPUT
            else (
                _replaced_control_directory(path, root, view)
                or _replaced_control_directory(locations[1], physical_root, view)
            )
        )
        way = False
        if control is None:
            # Like _find_sidecars, compare normalized absolute strings at separator boundaries.
            # Python 3.13's is_relative_to allocates a Path for every ancestor.
            located = [(os.fspath(entry), os.path.join(entry, "")) for entry in locations]
            reached = next(
                (
                    item
                    for item in protected
                    if any(
                        entry == item.value
                        or (item.inside and entry.startswith(item.prefix))
                        or item.value.startswith(parent)
                        for entry, parent in located
                    )
                ),
                None,
            )
            if reached is not None:
                control, way = reached.control, not reached.inside
        if (
            control is None
            and replacement["kind"] != ReplacementKind.STAGE_OUTPUT
            and state_dir_mod.is_dir_strict(view, path)
            and not state_dir_mod.is_symlink(view, path)
            and (path.is_relative_to(root) or locations[1].is_relative_to(physical_root))
        ):
            try:
                control = _nested_control(path, view)
            except OSError as error:
                return exceptions.OutputOwnershipError(
                    f"Refusing to replace '{display_path(path, root)}': cannot inspect it for "
                    + f"Git or Pivot control paths: {error}"
                )
        if control is not None:
            overlaps = "overlaps the way to control path" if way else "overlaps control path"
            refused.append(
                f"  - '{display_path(path, root)}' {overlaps} '{display_path(control, root)}'"
            )
    if not refused:
        return None
    return exceptions.OutputOwnershipError(
        display.compose(
            "Refusing to restore Git or Pivot control paths, even with --force:\n{refused}\n"
            + "Choose a data path outside metadata; correct its .pvt sidecar or stage output "
            + "declaration.",
            refused=display.join("\n", refused),
        )
    )


def _nested_control(path: pathlib.Path, view: state_dir_mod.View) -> pathlib.Path | None:
    """The first directory named ``.git`` or ``.pivot`` under ``path`` as the run's earlier
    writes leave it (``_walk_viewed``), a symlink of that name being none, or None. The first
    error the walk meets raises: a control directory may lie past it."""
    for parent, name, is_dir in _walk_viewed(path, view, _raise_walk_error):
        if (
            is_dir
            and name in {".git", ".pivot"}
            and not state_dir_mod.is_symlink(view, parent / name)
        ):
            return parent / name
    return None


def _raise_walk_error(error: OSError) -> NoReturn:
    raise error


def _metadata_preflighted(root: pathlib.Path, target: ForcedRestore) -> bool:
    return (
        target["replacement"]["kind"] == ReplacementKind.STAGE_OUTPUT
        and "metadata_checked" in target
        and target["metadata_checked"] == (root, target["replacement"]["path"])
    )


def forced_restore_refusal(
    project_root: pathlib.Path, targets: Iterable[ForcedRestore]
) -> exceptions.OutputOwnershipError | None:
    """The refusal naming every target whose restore would remove a user's file, with each file
    that blocks it, or None: the one decision behind ``checkout``, ``pull`` and ``get``.

    A command checks every target with it before it replaces any, and checks each target again,
    under that target's restore lock, just before it builds its replacement: a user file that
    appears in the meantime refuses that target alone, before any work is spent on it. The swap
    itself checks once more (``swap_refusal``). Only a path that exists (or is a symlink) is
    replaced, so only such a path is checked. Each target is checked on its own, so the refusal
    names every refused one. A stage output is checked with ``stage_members`` of its stage's
    claims and the restored hash; a tracked path as its own restore, whose members are its own
    content (the restored hash's and its current sidecar's); a destination with none.
    """
    root = normalized(project_root)
    targets = tuple(targets)
    unchecked = [target for target in targets if not _metadata_preflighted(root, target)]
    if unchecked:
        # A command's targets read one workspace: its own restores' view
        view = unchecked[0]["view"]
        assert all(target["view"] is view for target in unchecked), "the targets share one view"
        refusal = control_path_refusal(root, (target["replacement"] for target in unchecked), view)
        if refusal is not None:
            return refusal
        for target in unchecked:
            if target["replacement"]["kind"] == ReplacementKind.STAGE_OUTPUT:
                target["metadata_checked"] = (root, target["replacement"]["path"])
    overlaps = dict[tuple[pathlib.Path, pathlib.Path], OutputOverlap]()
    for target in targets:
        path = target["replacement"]["path"]
        for overlap in _restore_overlaps(project_root, target, path):
            overlaps.setdefault((overlap_path(overlap), normalized(path)), overlap)
    if not overlaps:
        return None
    return ownership_error(project_root, [overlaps[key] for key in sorted(overlaps)])


def refuse_swap(project_root: pathlib.Path, target: ForcedRestore, entry: pathlib.Path) -> None:
    """Raise ``swap_refusal``'s refusal, the ``OutputOwnershipError`` it is, for the entry the
    swap of ``target`` removes, now at ``entry``: the one check every swap, removal and cleanup of
    a backup a killed command left makes, in a run and in its plan. A cleanup keeps a backup this
    refuses, with a warning (``cache._remove_backup_left``)."""
    refusal = swap_refusal(project_root, target, entry)
    if refusal is not None:
        raise refusal


def swap_refusal(
    project_root: pathlib.Path, target: ForcedRestore, entry: pathlib.Path
) -> exceptions.OutputOwnershipError | None:
    """The refusal for ``target`` at its swap, or None: ``forced_restore_refusal``'s check of the
    entry the swap removes, made once the replacement is built, just before it takes the path.

    ``entry`` is where that entry is now. A restore that puts a directory in place, or removes
    one, first renames the entry at the path aside, beside it, and passes where: once renamed, a
    writer that names its files by path can no longer add one to it, so this walk sees every
    file the swap removes. Each file is still named at its place under the target's path. A file
    that replaces a file or symlink is checked in place, ``entry`` being the path itself.
    """
    root = normalized(project_root)
    if not _metadata_preflighted(root, target):
        replacement = target["replacement"]
        refusal = control_path_refusal(
            root,
            (
                replacement,
                Replacement(path=entry, stage=replacement["stage"], kind=replacement["kind"]),
            ),
            target["view"],
        )
        if refusal is not None:
            return refusal
    overlaps = _restore_overlaps(root, target, entry)
    return None if not overlaps else ownership_error(project_root, overlaps)


def find_declared_overlap(
    path: pathlib.Path, outputs: Mapping[str, DeclaredOutput], project_root: pathlib.Path
) -> str | None:
    """Say how ``path`` overlaps the first declared output it overlaps, or return None.

    Paths are compared resolved, so a path that reaches an output through a symlink overlaps it.
    """
    resolved = path.resolve()
    for output, declared in outputs.items():
        out_resolved = declared["resolved"]
        if not paths_overlap(resolved, out_resolved):
            continue
        if _same_location(resolved, out_resolved):
            relation = "is"
        elif resolved.is_relative_to(out_resolved):
            relation = "is inside"
        else:
            relation = "contains"
        resolves = None
        if resolved != normalized(path) or out_resolved != pathlib.Path(output):
            resolves = (resolved, out_resolved)
        return _overlap_description(
            relation, pathlib.Path(output), declared["stage"], project_root, resolves
        )
    return None


def _overlap_description(
    relation: str,
    output: pathlib.Path,
    stage: str,
    project_root: pathlib.Path,
    resolves: tuple[pathlib.Path, pathlib.Path] | None,
) -> str:
    """How a path overlaps output ``output`` of ``stage``: "it ``relation`` output ...", the
    relation being "is", "is inside" or "contains", and, with ``resolves``, what the path and
    the output resolve to. ``find_declared_overlap`` and ``_tracked_output_overlaps`` both say
    it here."""
    text = f"it {relation} output '{display_path(output, project_root)}' of stage '{stage}'"
    if resolves is not None:
        text += f" (the path resolves to '{resolves[0]}'; the output resolves to '{resolves[1]}')"
    return text


def stage_output_paths(
    project_root: pathlib.Path, stages: Mapping[str, RegistryStageInfo]
) -> dict[pathlib.Path, str]:
    """The ``normalized`` path of each output of ``stages``, with the stage that writes it: the
    ``outputs`` that ``tracked_output_refusal`` takes. ``store.relative_output_path`` places each
    output in the project, as ``member_skip.own_member_skip`` places it."""
    # store imports this module
    from pivot.storage import store as store_mod

    return {
        normalized(project_root / store_mod.relative_output_path(out)): stage_name
        for stage_name, info in stages.items()
        for out in info["outs"]
    }


class MissingTracked(NamedTuple):
    """The tracked files a run start leaves missing, which only leave-out mode does (any other
    run stops on one), with what its restore did: what a refusal of a stage whose output
    overlaps one of them names (``tracked_output_refusal``). The run start gives it
    (``executor.core.verify_tracked_files``), each prediction gets it from that function with its
    writes off, and the checks of a mapped stage's instances take it
    (``expansion.InstanceChecks``)."""

    paths: list[str]
    """Each missing tracked path, absolute and normalized as ``track.discover_pvt_files``
    gives it, sorted."""
    checkout_attempted: bool
    """Whether a ``--checkout-missing`` restore tried ``paths`` first."""
    failed: frozenset[str] = frozenset()
    """Each path of ``paths`` whose ``--checkout-missing`` restore failed
    (``executor.tracked_restore.Outcome.FAILED``), which a refusal names as such rather than as
    one the local cache lacks; none by default."""


def tracked_output_refusal(
    missing: MissingTracked,
    outputs: Mapping[pathlib.Path, str],
    project_root: pathlib.Path,
    *,
    view: state_dir_mod.View,
) -> exceptions.TrackedFileMissingError | None:
    """The refusal of the stages whose outputs ``outputs`` holds, or None: a path of
    ``missing`` is, lies inside or contains one of those outputs, so that stage's write would
    delete the path's sidecar. ``outputs`` maps the ``normalized`` path of each output to the
    stage that writes it (``stage_output_paths``). The error names each such path and how it
    overlaps (``_tracked_output_overlaps``), whether a restore tried it first, and whether that
    restore failed. Every check of missing tracked files against stage outputs builds its
    refusal here: the run start's check of the loaded stages
    (``executor.core.verify_tracked_files``), the run's check of a mapped stage's planned
    instances (``Engine._expand_template``) and the dry run's check of both
    (``pivot repro --dry-run``), so all of them agree. With no missing path it reads nothing.
    Each path is resolved through ``view`` (``_tracked_output_overlaps``): a prediction's, as
    the run's writes before the check leave the workspace; the disk for the run.
    """
    if not missing.paths:
        return None
    overlaps = _tracked_output_overlaps(missing.paths, outputs, project_root, view)
    if not overlaps:
        return None
    return exceptions.TrackedFileMissingError(
        list(overlaps),
        checkout_attempted=missing.checkout_attempted,
        overlaps=overlaps,
        restore_failed=missing.failed,
    )


def _tracked_output_overlaps(
    missing: Iterable[str],
    outputs: Mapping[pathlib.Path, str],
    project_root: pathlib.Path,
    view: state_dir_mod.View,
) -> dict[str, str]:
    """Say how each missing tracked path overlaps an output, for each one that overlaps one.

    A path overlaps an output when it is that output, lies inside it or contains it, by their
    normalized paths or by their resolved ones (``storage.path_forms``): a path that reaches an
    output through a symlink overlaps it, and its description then says what both resolve to,
    as ``find_declared_overlap`` says. When a path overlaps more than one output, its
    description names the first of them in sorted path order: the outermost output that is or
    holds the path, else the first output inside the path (``path_forms.overlapping``). The
    normalized paths are asked first, and the resolved ones only when they overlap no output,
    each form against the outputs' same form: so a description says what both resolve to only
    where the normalized paths overlap no output. Each resolved path is ``view``'s
    (``View.resolve``): a link the run's writes before the check remove leads nowhere.
    """
    real_outputs = {output: view.resolve(output) for output in outputs}
    lexical = path_forms.parts_trie((output, output) for output in real_outputs)
    resolved = path_forms.parts_trie((real, output) for output, real in real_outputs.items())
    overlaps = dict[str, str]()
    for missing_path in missing:
        path = pathlib.Path(missing_path)
        output = path_forms.overlapping(lexical, path)
        if output is not None:
            relation = _relation(path, output)
            resolves = None
        else:
            real_path = view.resolve(path)
            output = path_forms.overlapping(resolved, real_path)
            if output is None:
                continue
            relation = _relation(real_path, real_outputs[output])
            resolves = (real_path, real_outputs[output])
        overlaps[missing_path] = _overlap_description(
            relation, output, outputs[output], project_root, resolves
        )
    return overlaps


def _warning(overlap: OutputOverlap, project_root: pathlib.Path) -> str:
    if "unreadable_dir" in overlap:
        moved = "it"
    else:
        moved = "the tracked path and its sidecar" if overlap["tracked_path"] is not None else "it"
    return (
        f"Warning: {_describe(overlap, project_root)}. Move {moved} outside every stage output "
        + "(for example under data/raw/); until then Pivot refuses to replace that output."
    )


class LockedOutput(NamedTuple):
    """What a stage's lock records for one of its outputs, for ``members_reader``."""

    stage_name: str
    state_dir: pathlib.Path
    """The state directory holding the stage's lock and ``nocommit:`` record."""
    output_hash: types.HashInfo | None
    """The hash the lock records for the output; None when it records none."""
    read_listing: Callable[[], listing.DirListing] | None
    """A reader of the directory's listing (committed beside the lock, else the cache's copy)."""
    unreadable: OSError | None = None
    """The error reading the stage's lock raised (``locked_output``), else None. The lock then
    records nothing here, and ``members_reader`` says what that leaves the output's members."""


@final
class ListingLookupError(OSError):
    """The ``OSError`` of looking up the listing that decides an output's ``*.pvt`` members,
    raised only where checkout asks for it (``members_reader``'s ``attribute_listing_errors``),
    so checkout can fail that output and the members it cannot decide. Its text is the error's.
    """

    def __init__(self, output_path: pathlib.Path, error: OSError) -> None:
        super().__init__(*error.args)
        self.filename = error.filename
        self.filename2 = error.filename2
        self.output_path = output_path
        self.error = error


def _current_members(
    output_path: pathlib.Path, published: cache.Published, view: state_dir_mod.View
) -> StageMembers:
    """Each ``*.pvt`` file under ``output_path`` with its content now, as a member: what a stage
    whose lock cannot be read claims (``members_reader``). Read through ``view`` as the run's
    earlier writes leave it (``_walk_viewed``), each content as the run reads it then
    (``_current_hash``). A file whose content cannot be read is listed with none, which still
    claims it while it does not parse."""
    members = dict[pathlib.Path, frozenset[str]]()
    for parent, name, is_dir in _walk_viewed(normalized(output_path), view):
        if is_dir or not name.endswith(".pvt"):
            continue
        path = parent / name
        try:
            content = _current_hash(path, published, view)
        except OSError:
            content = None
        members[path] = frozenset[str]() if content is None else frozenset([content])
    return members


def members_reader(
    project_root: pathlib.Path,
    locked: Callable[[pathlib.Path], LockedOutput],
    cache_dir: pathlib.Path,
    *,
    foresee: lock.ForeseenStores | None,
    attribute_listing_errors: bool = False,
    refuse_unreadable_lock: bool = False,
) -> Callable[[pathlib.Path], StageMembers]:
    """A reader of an output's own ``*.pvt`` members: ``stage_members`` of the claims that
    ``locked`` gives for the output (the hash its stage's lock records and that directory's
    listing) and the stage's ``nocommit:`` record, with ``cache_dir`` the cache object root.
    Each output's claims are read once, when asked, in the cache as ``foresee`` leaves it and the
    workspace through its view (``lock.view_of``): a prediction's, as the run's writes before the
    read leave them; None reads both as they stand, the run's and a command's that decides no
    stage.

    With ``attribute_listing_errors`` (checkout's), an ``OSError`` from looking up that listing
    raises ``ListingLookupError`` naming the output, rather than leaving every ``*.pvt`` in it
    to be decided without the listing. Every other caller reads as before.

    An output whose stage's lock raises ``OSError`` (``LockedOutput.unreadable``) has each
    ``*.pvt`` under it for the stage's (``_current_members``), as the run, its predictions and
    ``pivot status`` decide what runs: the stage's own decision reads the lock again and gives it
    ``cannot_run``, so the run fails it alone, and none of those files is taken for a missing
    tracked file that would stop the run. With ``refuse_unreadable_lock`` that error raises
    instead, naming the lock: a command that acts on the files (checkout, verify, track, update,
    gc, push, pull, fetch) cannot tell its stage's members from a user's tracked files without
    it."""
    published = cache.Published(cache_dir) if foresee is None else foresee.published
    view = lock.view_of(foresee)

    @functools.cache
    def members_of(output_path: pathlib.Path) -> StageMembers:
        output = locked(output_path)
        if output.unreadable is not None:
            if refuse_unreadable_lock:
                raise output.unreadable
            return _current_members(output_path, published, view)
        if (
            attribute_listing_errors
            and output.output_hash is not None
            and types.is_dir_hash(output.output_hash)
        ):
            try:
                members = (
                    output.read_listing()
                    if output.read_listing is not None
                    else _cached_listing(output.output_hash, cache_dir, published)
                )
            except exceptions.PivotError:
                members = None
            except OSError as error:
                raise ListingLookupError(output_path, error) from error
            if members is not None:
                output = output._replace(read_listing=lambda: members)
        claims = stage_claims(
            project_root,
            {} if output.output_hash is None else {output_path: output.output_hash},
            _no_commit_record(output.stage_name, output.state_dir),
            cache_dir=cache_dir,
            listing_readers=(
                {} if output.read_listing is None else {output_path: output.read_listing}
            ),
            published=published,
            view=view,
        )
        return stage_members(output_path, claims)

    return members_of


class RegistryOutput(NamedTuple):
    """An output a registered stage writes (``registry_outputs``)."""

    stage_name: str
    identity: types.ArtifactIdentity
    state_dir: pathlib.Path


def registry_outputs(
    stages: Mapping[str, RegistryStageInfo],
    placed: Callable[[types.ArtifactRef], pathlib.Path],
    default_state_dir: pathlib.Path,
) -> dict[pathlib.Path, RegistryOutput]:
    """Each output these stages write, ``normalized`` at the path ``placed`` gives."""
    return {
        normalized(placed(out)): RegistryOutput(
            stage_name, out.identity, stage_info["state_dir"] or default_state_dir
        )
        for stage_name, stage_info in stages.items()
        for out in stage_info["outs"]
    }


def locked_output(
    output_path: pathlib.Path,
    output: RegistryOutput,
    cache_dir: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> LockedOutput:
    """What the stage's lock (``StageLock.read``) records for a registered output: nothing, with
    the error, when reading that lock raises ``OSError`` (``LockedOutput.unreadable``). The lock
    and its listings are read with ``foresee``, through its view (``lock.view_of``): a
    prediction's keeps the listings an older pivot's lock holds inline in its model of the cache,
    which the output's listing reader reads, writing nothing; None reads the disk and stores them
    in the cache."""
    stage_lock = lock.StageLock(output.stage_name, lock.get_stages_dir(output.state_dir))
    try:
        lock_data = stage_lock.read(cache_dir=cache_dir, foresee=foresee)
    except OSError as error:
        return LockedOutput(output.stage_name, output.state_dir, None, None, unreadable=error)
    output_hash = (
        lock_data["output_hashes"][output.identity]
        if lock_data is not None and output.identity in lock_data["output_hashes"]
        else None
    )
    readers = lock_listing_readers(
        stage_lock,
        lock_data,
        {output.identity: output_path},
        cache_dir,
        published=cache.Published(cache_dir) if foresee is None else foresee.published,
        view=lock.view_of(foresee),
    )
    return LockedOutput(output.stage_name, output.state_dir, output_hash, readers.get(output_path))


def saved_input_warnings(
    project_root: pathlib.Path,
    stages: Mapping[str, RegistryStageInfo],
    store: WorkspaceStore,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> list[str]:
    """One warning per user sidecar already inside or beside an output these stages write.

    A stage's own ``*.pvt`` members (``stage_members``, with ``cache_dir`` the cache object
    root) draw no warning. The stage's claims are read only for an output that holds a
    ``*.pvt``, so a project with none pays one walk per directory output. Only a run's start, its
    predictions and ``pivot status`` warn, so a stage whose lock raises ``OSError`` claims each
    ``*.pvt`` in its outputs (``members_reader``). Each lock, and the members its stage claims,
    are read with ``foresee`` (``locked_output``, ``members_reader``), the cache read as it
    leaves it and the workspace through its view (``lock.view_of``).
    """
    outputs = registry_outputs(stages, store.resolve_display_path, default_state_dir)
    members_of = members_reader(
        project_root,
        lambda path: locked_output(path, outputs[path], cache_dir, foresee),
        cache_dir,
        foresee=foresee,
    )
    replacements = [stage_output(path, output.stage_name) for path, output in outputs.items()]
    return [
        _warning(overlap, project_root)
        for overlap in find_output_overlaps(
            project_root,
            replacements,
            members_of,
            published=cache.Published(cache_dir) if foresee is None else foresee.published,
            view=lock.view_of(foresee),
        )
    ]
