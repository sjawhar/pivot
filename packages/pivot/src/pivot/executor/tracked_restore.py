"""The restore of a missing tracked path from the local cache, and a prediction's check of it.

The pre-flight's ``--checkout-missing`` restore (``executor.core.verify_tracked_files``) restores
through ``restore_tracked``. Each prediction (``executor.core.verify_tracked_files`` without
``writes``) asks ``check_tracked``, which writes nothing. Both
find an entry at the path that the restore in leave-out mode does not replace through one check,
``_occupied``, and what the restore links through one read, ``_source``. ``check_tracked``
predicts the rest of the restore (how it checks each cache object out, which objects it reads,
whether it can write the path, where it refuses to link from a cache it could not register in,
and where, with no COPY among the checkout modes, it refuses to link a file to a cache object
whose owner execute bit is not the one its record holds) from reads alone; the agreement tests,
which give a dry run and a run the same tree, guard that prediction.
"""

from __future__ import annotations

import enum
import functools
import logging
from typing import TYPE_CHECKING, Literal, NamedTuple

from pivot import config, exceptions, types
from pivot.storage import cache, ownership, restore_record, run_writes, track, workspace

if TYPE_CHECKING:
    import os
    import pathlib

    from pivot import state_dir as state_dir_mod
    from pivot.storage import listing

logger = logging.getLogger(__name__)


class Outcome(enum.Enum):
    """How the restore of a missing tracked path ends (``restore_tracked``), or would end
    (``check_tracked``)."""

    RESTORED = enum.auto()
    """The path is back."""
    ABSENT = enum.auto()
    """The local cache lacks what the restore links: the path's object, a member's object, or a
    directory's listing that no committed listing file holds either."""
    FAILED = enum.auto()
    """The restore failed, which only leave-out mode tolerates, with a ``Cannot restore``
    warning naming the path and why: an entry it does not replace stands at the path
    (``_occupied``), the directory's listing is unavailable
    (``exceptions.ListingUnavailableError``), or reading the cache or writing the path fails
    with ``OSError``."""


class Check(NamedTuple):
    """What the restore of a missing tracked path would do (``check_tracked``)."""

    outcome: Outcome
    restored: restore_record.Restored | None = None
    """With ``Outcome.RESTORED``, the entry its restore writes; None for any other outcome."""


class _Source(NamedTuple):
    """What the restore of a missing tracked path links from the cache (``_source``)."""

    hash: types.HashInfo
    members: listing.DirListing | None
    """A directory's listing; None for a file."""


def _source(
    path: pathlib.Path,
    track_data: track.PvtData,
    cache_dir: pathlib.Path,
    *,
    tolerate_missing: bool,
    view: state_dir_mod.View,
    published: cache.Published,
) -> _Source | Outcome:
    """What the restore of missing tracked path ``path`` links from ``cache_dir``: its hash and,
    for a directory, its committed listing file, else the cache's listing object, each read
    through ``view`` and the cache as ``published`` leaves it (``track.tracked_members``): the
    disk and the cache itself, for the run's restore; for its plan, the workspace as the restores
    before this one leave it, and the cache as the run's reads before step 4 leave it, a listing
    a lock an older pivot wrote holds inline included (``engine.start``'s one foresight).
    ``Outcome.ABSENT`` for a directory whose listing neither holds: no restore brings it back.

    A corrupt listing raises ``CorruptListingError``. With ``tolerate_missing`` (leave-out
    mode), two failures of the read give ``Outcome.FAILED`` instead, with a warning naming the
    path: a listing that is unavailable (``exceptions.ListingUnavailableError``), with the
    warning ``pivot checkout`` gives, whose remedy follows by the class's rule
    (``CorruptListingError.with_remedy``): after a committed listing file that was refused, and
    not after a cache object that cannot be read (``__cause__`` is the ``OSError``); and an
    ``OSError``, such as the one a prefix directory of the cache this user cannot search gives,
    which ``storage.listing`` raises as it is. Without it, both raise. ``restore_tracked`` and
    ``check_tracked`` both read it here."""
    output_hash = track.pvt_to_hash_info(track_data)
    if not types.is_dir_hash(output_hash):
        return _Source(output_hash, None)
    try:
        members = track.tracked_members(path, track_data, cache_dir, published=published, view=view)
        return _Source(output_hash, members)
    except exceptions.ListingMissingError:
        return Outcome.ABSENT
    except exceptions.ListingUnavailableError as e:
        if not tolerate_missing:
            raise
        _warn_failed(path, e.with_remedy())
        return Outcome.FAILED
    except OSError as e:
        if not tolerate_missing:
            raise
        _warn_failed(path, e)
        return Outcome.FAILED


def restore_tracked(
    path: pathlib.Path,
    track_data: track.PvtData,
    cache_dir: pathlib.Path,
    project_root: pathlib.Path,
    state_dir: pathlib.Path,
    recorded: list[tuple[pathlib.Path, os.stat_result, str]],
    *,
    tolerate_missing: bool,
) -> Outcome:
    """Restore missing tracked path ``path``, a file or a directory, from cache without
    replacing a user file that lands while staging, and say how it ended.

    Each restored file is appended to ``recorded`` for the caller to record in StateDB
    (``cache.restore_from_cache``). A directory is restored from its committed listing file,
    else the cache's listing object (``_source``). With ``tolerate_missing`` (leave-out mode),
    an entry the restore does not replace at the path (``_occupied``: a socket, a FIFO or a
    device, or a symlink to one), a directory whose listing is unavailable and a restore that
    fails with ``OSError`` give ``Outcome.FAILED``, leaving the path as it is, missing, each with
    a warning naming the path; a refusal (a ``PivotError``, never an ``OSError``) and a corrupt
    listing still raise. Without it, they raise, and the restore replaces such an entry, as in
    0.10.4. Once the restore wrote, the run's later lookups of modules and memo of disk reads
    read the disk again (``run_writes.noting``).
    """
    if tolerate_missing and _occupied(path, workspace.DISK):
        return Outcome.FAILED
    source = _source(
        path,
        track_data,
        cache_dir,
        tolerate_missing=tolerate_missing,
        view=workspace.DISK,
        published=cache.Published(cache_dir),
    )
    if isinstance(source, Outcome):
        return source
    target = ownership.ForcedRestore(
        replacement=ownership.tracked_restore(path),
        restored=source.hash,
        claims=None,
        published=cache.Published(cache_dir),
        view=workspace.DISK,
    )
    if source.members is not None:
        target["restored_members"] = source.members

    checkout_modes = config.get_checkout_mode_order()
    restored: bool | None = None
    # Outside the note, so the note re-raises the restore's own error over a refused cache drop;
    # a note's error after a completed restore is not the restore's.
    try:
        with run_writes.noting():
            restored = cache.restore_from_cache(
                path,
                source.hash,
                cache_dir,
                checkout_modes=checkout_modes,
                state_dir=state_dir,
                members=source.members,
                before_swap=functools.partial(ownership.refuse_swap, project_root, target),
                recorded=recorded,
            )
    except OSError as e:
        if not tolerate_missing or restored is not None:
            raise
        _warn_failed(path, e)
        return Outcome.FAILED
    return Outcome.RESTORED if restored else Outcome.ABSENT


def check_tracked(  # noqa: PLR0913 - the path's record beside where and how it is restored
    path: pathlib.Path,
    track_data: track.PvtData,
    cache_root: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    *,
    foreseen: cache.ForeseenRestores,
    published: cache.Published,
    project_root: pathlib.Path,
    tolerate_failed: bool = True,
) -> Check:
    """How ``restore_tracked`` ends for missing tracked path ``path``, restored from the cache
    ``cache_root``, told from reads alone: the restore's plan, which the run's restore follows
    before it writes (``executor.core.verify_tracked_files``) and each prediction of the run
    reads (the same function without ``writes``). ``tolerate_failed`` is the run's
    ``tolerate_failed_restore``: in leave-out mode a failure is ``Outcome.FAILED`` with the
    restore's warning; outside it, the restore raises where it fails. The cache is read as the
    run's reads before the restore leave it (``published``).

    The rules of a tracked path come first: in leave-out mode no entry the restore does not
    replace may stand at the path (``_occupied``, the read the restore makes first); the
    restore's own source (``_source``) must be found (an unavailable listing fails, a missing one
    is absent). Then it foresees ``cache.restore_from_cache`` itself, which ``restore_tracked``
    calls with no check of its own first (``foresee_restore``, with the caller's ``foreseen``,
    whose ``workspace`` keeps this path's write bits and its restored entry only where it comes
    back, since the run attempts no other path): an object the call finds missing where it
    returns False leaves the path absent; an ``OSError`` fails the restore (``_failed``); and a
    refusal (a ``CacheError``: a link into a cache whose links the run's registration refuses,
    with no COPY among ``checkout_modes``, or a link to an object whose owner execute bit is not
    the one its record holds) is raised, as the restore raises it. ``Check.restored`` is the
    entry the restore writes, its listing read as the restores before it leave the workspace
    (``foreseen.workspace``), with each symlink its checkout makes.

    Raises:
        CacheError: The refusal the restore raises (``cache.restore_problem``).
    """
    if tolerate_failed and _occupied(path, foreseen.workspace):
        return Check(Outcome.FAILED)
    cache_dir = cache_root / "files"
    source = _source(
        path,
        track_data,
        cache_dir,
        tolerate_missing=tolerate_failed,
        view=foreseen.workspace,
        published=published,
    )
    if isinstance(source, Outcome):
        return Check(source)
    restored = foresee_restore(
        path,
        source.hash,
        source.members,
        cache_dir,
        checkout_modes,
        foreseen=foreseen,
        published=published,
        project_root=project_root,
    )
    if restored is False:
        return Check(Outcome.ABSENT)
    if isinstance(restored, exceptions.CacheError):
        raise restored
    if isinstance(restored, OSError):
        return _failed(path, restored, tolerate_failed=tolerate_failed)
    return Check(Outcome.RESTORED, restored)


def foresee_restore(  # noqa: PLR0913 - the path's record beside where and how it is restored
    path: pathlib.Path,
    record: types.HashInfo,
    members: listing.DirListing | None,
    cache_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    *,
    foreseen: cache.ForeseenRestores,
    published: cache.Published,
    project_root: pathlib.Path,
) -> restore_record.Restored | OSError | exceptions.CacheError | Literal[False]:
    """What ``cache.restore_from_cache`` of tracked path ``path`` (``record``, a directory listed
    as ``members``), missing, or present where `pivot checkout --force` replaces it, from the
    cache object root ``cache_dir`` with ``checkout_modes`` meets, as ``restore_tracked`` and
    `pivot checkout` call it, from reads alone, in that call's order (``cache.restore_problem``):
    with ``foreseen``, the caches whose links the run's registration refuses, the restore's lock
    in its state directory and the directories the restores started before this one make
    writable; with the swap check of ``project_root`` that each backup a killed restore left meets
    (``ownership.refuse_swap``), each ``.pvt`` read as the run's reads before it leave the cache
    (``published``); and with only the objects the cache holds or those reads put there. It
    returns the error the call raises, False where it returns False, else the entry it writes,
    with each symlink its checkout makes (``restore_record.Restored``). The call is foreseen on a
    trial of ``foreseen.workspace`` (``workspace.Foreseen.trial``), whose bits join
    ``foreseen.workspace`` only where the restore meets nothing, as does the entry it writes
    (``workspace.Foreseen.restore``): the run's plan (``check_tracked``) and `pivot checkout`'s
    expansion (``cli.helpers.restorable_tracked_files``) each give the restores they start after
    it, and the reads after them, the bits and entries of the ones that come back. Each entry the
    call deletes joins ``foreseen.workspace`` and its recordings through the trial, whatever it
    meets after, as the run keeps that removal. A present file that already is the checkout of a
    mode the restore tries is left as it is, setting no bit (``cache.restore_problem``)."""
    trial = foreseen._replace(workspace=foreseen.workspace.trial())
    target = ownership.ForcedRestore(
        replacement=ownership.tracked_restore(path),
        restored=record,
        claims=None,
        published=published,
        view=trial.workspace,
    )
    if members is not None:
        target["restored_members"] = members
    try:
        restored = cache.restore_problem(
            path,
            record,
            cache_dir,
            trial,
            published=published,
            members=members,
            checkout_modes=checkout_modes,
            before_swap=functools.partial(ownership.refuse_swap, project_root, target),
            held_only=True,
        )
    except OSError as error:
        return error
    if not isinstance(restored, restore_record.Restored):
        return restored
    foreseen.workspace.add_bits(trial.workspace.bits())
    foreseen.workspace.restore(path, restored)
    return restored


def _failed(path: pathlib.Path, error: OSError, *, tolerate_failed: bool) -> Check:
    """The end of a restore of missing tracked path ``path`` whose read fails with ``error``:
    in leave-out mode (``tolerate_failed``) ``Outcome.FAILED``, with the restore's warning;
    outside it the restore stops on ``error``, so it is raised."""
    if not tolerate_failed:
        raise error
    _warn_failed(path, error)
    return Check(Outcome.FAILED)


def _occupied(path: pathlib.Path, view: state_dir_mod.View) -> bool:
    """Whether the restore of missing tracked path ``path`` in leave-out mode fails before it
    reads the cache, warning that it fails (``_warn_failed``): an entry stands at the path, as
    ``view`` reads it (the disk for the run's restore; for its plan, the workspace as the
    restores before this one leave it), that makes the pre-flight count it missing and that the
    restore does not replace (``track.occupant``: a socket, a FIFO or a device, or a symlink to
    one). The restore never replaces such an entry, which another program may be using, and
    never opens it; the run leaves its readers out. Where nothing is at the path, or a symlink to
    nothing (a symlink checkout whose cache object is gone leaves one), the restore goes on and
    replaces it. Where a regular file or a directory landed after the pre-flight found the path
    missing, it goes on too, and its own check at its swap meets that entry
    (``ownership.swap_refusal``). One ``stat`` decides, and an ``OSError`` of it other than "no
    such file" fails the restore too; an ``lstat`` only words the warning ("a symlink to
    ...")."""
    try:
        occupant = track.occupant(path, view=view)
    except OSError as e:
        _warn_failed(path, e)
        return True
    if occupant is None:
        return False
    _warn_failed(path, f"{occupant} is in its place, which the restore does not replace")
    return True


def _warn_failed(path: pathlib.Path, reason: object) -> None:
    """Warn that the restore of missing tracked path ``path`` fails for ``reason``: the one
    ``Cannot restore`` line the restore (``restore_tracked``) and its prediction
    (``check_tracked``) give."""
    logger.warning("Cannot restore %s: %s", path, reason)
