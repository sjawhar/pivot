"""Which ``*.pvt`` files tracked-file discovery leaves out as a stage's own members.

A stage may write a ``*.pvt`` file in a directory output; ``ownership.stage_members`` says when
that file is the stage's. Such a member is no tracked file, so every command that discovers the
project's ``.pvt`` files passes ``own_member_skip`` to ``track.discover_pvt_files``.

The command's own stages decide their outputs from the registry. Any other ``.pvt`` is decided
from what runs left behind, never by importing another ``pipeline.py``: the directory outputs
that other stages' locks record (``lock.recorded_directories``), and the members their
``--no-commit`` records list (``_no_commit_members``). A lock outlives its stage, so the files a
deleted stage wrote stay its members; ``pivot track`` refuses a path whose sidecar such a
stage's lock records (``orphaned_member``), since a sidecar written there could be one no
command reads.
"""

from __future__ import annotations

import functools
import logging
import os
import pathlib
from typing import TYPE_CHECKING, NamedTuple

import lmdb

from pivot import state_dir as state_dir_mod
from pivot import types
from pivot.storage import cache, lock, ownership, state, track
from pivot.storage import store as store_mod

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    from pivot.registry import RegistryStageInfo

logger = logging.getLogger(__name__)


class _Recorded(NamedTuple):
    """The directory outputs other stages' locks record, and their members; and the members
    other stages' ``nocommit:`` records list."""

    outputs: dict[pathlib.Path, lock.RecordedDirectory]
    """By ``ownership.normalized`` path inside the project."""
    members_of: Callable[[pathlib.Path], ownership.StageMembers]
    no_commit: ownership.StageMembers
    """The content hashes the ``--no-commit`` records of stages not declared list for each
    ``*.pvt`` such a run wrote as its own, by path: a stage with no lock yet, such as an instance
    of a mapped stage before the pipeline is expanded, leaves only that record."""


def _recorded(
    project_root: pathlib.Path,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    declared: Collection[str],
    *,
    attribute_listing_errors: bool = False,
) -> _Recorded:
    """``lock.recorded_directories`` for every stage not ``declared``, placed in the project,
    with a reader of each output's own members (``ownership.members_reader``), and the members
    the ``nocommit:`` records of those stages list (``_no_commit_members``)."""
    root = ownership.normalized(project_root)
    outputs = dict[pathlib.Path, lock.RecordedDirectory]()
    stages_dir = lock.get_stages_dir(default_state_dir)
    for relative, recorded in lock.recorded_directories(stages_dir, declared).items():
        path = pathlib.Path(os.path.normpath(root / relative))
        if path != root and path.is_relative_to(root):
            outputs[path] = recorded

    def locked(output_path: pathlib.Path) -> ownership.LockedOutput:
        recorded = outputs[output_path]
        return ownership.LockedOutput(
            recorded.stage_name,
            recorded.state_dir,
            recorded.record.output_hash,
            functools.partial(recorded.read_listing, cache_dir),
        )

    return _Recorded(
        outputs,
        ownership.members_reader(
            project_root,
            locked,
            cache_dir,
            foresee=None,
            attribute_listing_errors=attribute_listing_errors,
        ),
        _no_commit_members(project_root, default_state_dir, declared),
    )


def _no_commit_members(
    project_root: pathlib.Path, state_dir: pathlib.Path, declared: Collection[str]
) -> ownership.StageMembers:
    """The content hashes the ``nocommit:`` record of each stage not ``declared`` lists for its
    ``*.pvt`` members, in the StateDB at ``state_dir`` (opened read-only, never created), by
    path. Nothing is hashed here: the skip hashes a ``.pvt`` once, when discovery meets it. A
    database that cannot be read gives none: such a ``*.pvt`` is then the user's, as
    ``ownership.read_stage_claims`` takes it."""
    records = list[types.NoCommitRecord]()
    try:
        with state.open_readonly(state_dir, create=False) as state_db:
            if state_db is not None:
                for stage_name in state_db.no_commit_stages(""):
                    if stage_name in declared:
                        continue
                    record = state_db.get_no_commit_record(stage_name)
                    if record is not None:
                        records.append(record)
    except (OSError, lmdb.Error) as error:
        logger.debug("No nocommit: records in %s: %s", state_dir, error)
    root = ownership.normalized(project_root)
    members = dict[pathlib.Path, frozenset[str]]()
    for record in records:
        for relpath, content_hash in record.get("pvt_members", {}).items():
            path = root / relpath
            members[path] = members.get(path, frozenset[str]()) | {content_hash}
    return members


def own_member_skip(
    project_root: pathlib.Path,
    stages: Mapping[str, RegistryStageInfo],
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    *,
    attribute_listing_errors: bool = False,
    refuse_unreadable_lock: bool = False,
    foresee: lock.ForeseenStores | None,
) -> Callable[[pathlib.Path, track.PvtData | None], bool]:
    """Whether a ``*.pvt`` file is a stage's own member of its output
    (``ownership.stage_members``, the rule every write, restore and commit uses): ``skip`` for
    ``track.discover_pvt_files``, with ``cache_dir`` the cache object root. ``data`` is the
    file's parsed content, or None for one that does not parse, which is a member wherever the
    stage records a member at its path (`pivot gc` asks this of a ``.pvt`` it cannot read).

    A ``*.pvt`` in an output of ``stages`` (the command's) is decided by the registry and the
    stage's lock. Any other is a member when a directory output that another stage's lock
    records holds it, and that lock's listing or the stage's ``nocommit:`` record lists it with
    its current content, or when another stage's ``nocommit:`` record lists it with its current
    content though that stage has no lock yet (a ``--no-commit`` run of an instance of a mapped
    stage, read before the pipeline is expanded). Those locks and records are read at the first
    such ``*.pvt``, never for a command that meets none. When ``stages`` is every pipeline's
    (``--all``, ``track``), only the locks and records of stages no pipeline declares are read.

    Any other ``*.pvt`` in an output is the user's: discovery keeps it, and every restore of that
    output refuses it. A stage's claims are read only for an output that holds a ``*.pvt``.
    ``attribute_listing_errors`` (checkout's) raises ``ownership.ListingLookupError`` for an
    output whose listing lookup fails (``ownership.members_reader``). A stage of ``stages`` whose
    lock raises ``OSError`` claims each ``*.pvt`` in its outputs, and its decision fails it on
    that lock, as the run, its predictions and ``pivot status`` take it; with
    ``refuse_unreadable_lock`` (checkout, verify, track, update, gc, push, pull and fetch, which
    act on the files) that error raises here, naming the lock (``ownership.members_reader``).
    Each lock of a stage of ``stages``, and the members it claims, are read with ``foresee``
    (``ownership.locked_output``, ``ownership.members_reader``): a prediction's start writes
    nothing and reads the workspace through its view; the run's start and commands that act
    on files pass None. ``pivot status`` passes the stores before any write
    (``lock.ForeseenStores.empty``), as it reports the tracked files as the disk holds them.
    Other stages' recorded outputs are read on the disk, as the start's discovery finds them.
    """
    outputs = ownership.registry_outputs(
        stages, lambda out: project_root / store_mod.relative_output_path(out), default_state_dir
    )
    members_of = ownership.members_reader(
        project_root,
        lambda path: ownership.locked_output(path, outputs[path], cache_dir, foresee),
        cache_dir,
        foresee=foresee,
        attribute_listing_errors=attribute_listing_errors,
        refuse_unreadable_lock=refuse_unreadable_lock,
    )
    recorded = functools.cache(
        functools.partial(
            _recorded,
            project_root,
            default_state_dir,
            cache_dir,
            stages,
            attribute_listing_errors=attribute_listing_errors,
        )
    )
    published = cache.Published(cache_dir) if foresee is None else foresee.published
    view = lock.view_of(foresee)

    def skip(pvt_path: pathlib.Path, data: track.PvtData | None) -> bool:
        path = ownership.normalized(pvt_path)
        loaded = [output for output in path.parents if output in outputs]
        if loaded:
            return any(
                ownership.is_stage_member(path, data, members_of(output), path, published, view)
                for output in loaded
            )
        other = recorded()
        # A --no-commit member counts while it holds what the stage wrote, whether or not it
        # parses (``ownership._no_commit_members``): its one hash decides
        recorded_hashes = other.no_commit.get(path)
        if (
            recorded_hashes is not None
            and state_dir_mod.is_file_strict(view, path)
            and cache.hash_file_through(path, view=view)[0] in recorded_hashes
        ):
            return True
        return any(
            ownership.is_stage_member(path, data, other.members_of(output), path, published, view)
            for output in path.parents
            if output in other.outputs
        )

    return skip


class OrphanedMember(NamedTuple):
    """A sidecar path that the lock of a stage no pipeline declares records as that stage's."""

    sidecar: pathlib.Path
    stage_name: str
    lock_files: tuple[pathlib.Path, ...]


def orphaned_member(
    project_root: pathlib.Path,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    declared: Collection[str],
) -> Callable[[pathlib.Path], OrphanedMember | None]:
    """A reader that says, for a path ``pivot track`` is asked to track, whether the lock of a
    stage not ``declared`` lists that path's sidecar (``<path>.pvt``) among the members of its
    output (``OrphanedMember``), or None.

    ``own_member_skip`` skips such a stage's members by its lock or its ``--no-commit`` record,
    so a sidecar ``track`` wrote at a path the lock lists could carry the bytes the lock records
    and then be one no command reads: the listed path decides, whatever is there now. A member
    only a ``--no-commit`` record lists is not refused here. The sidecar is spelled as the
    ``.pvt`` walk reaches it: its directory where it really lies, below the project root, so a
    path typed through a symlinked directory is caught, and an output reached only through a
    symlinked parent is not one the walk (or the skip) would read it in. The sidecar itself is
    not resolved, as the walk does not resolve it: a member that is a symlink to its cache object
    (a checkout across filesystems) is still that member. Any other path in that output tracks
    as before. The locks are read at the first path asked about.
    """
    recorded = functools.cache(
        functools.partial(_recorded, project_root, default_state_dir, cache_dir, declared)
    )

    def claim(path: pathlib.Path) -> OrphanedMember | None:
        pvt = track.get_pvt_path(path)
        real = pvt.parent.resolve() / pvt.name
        real_root = project_root.resolve()
        if not real.is_relative_to(real_root):
            return None
        sidecar = ownership.normalized(project_root) / real.relative_to(real_root)
        found = recorded()
        for output in sidecar.parents:
            if output not in found.outputs or sidecar not in found.members_of(output):
                continue
            output_record = found.outputs[output]
            return OrphanedMember(sidecar, output_record.stage_name, output_record.lock_files)
        return None

    return claim
