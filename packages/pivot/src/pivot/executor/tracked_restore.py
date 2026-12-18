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
import itertools
import logging
import pathlib
from typing import TYPE_CHECKING, NamedTuple

from pivot import config, exceptions, types
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, ownership, track

if TYPE_CHECKING:
    import os
    from collections.abc import Mapping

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
    created: set[tuple[str, ...]]
    """With ``Outcome.RESTORED``, every path the restore creates inside the path, each as its
    parts relative to it: for a directory, each file and empty directory its listing holds and
    each directory on the way to them; for a file, none. Empty for any other outcome."""
    linked: bool = False
    """With ``Outcome.RESTORED``, whether the restore links the cache's whole tree of the
    directory as it is (``cache.linked_tree``): the path becomes a symlink to that tree, which
    the hash of a directory holding the path leaves out (``cache.walk_artifact_members``)."""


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
) -> _Source | Outcome:
    """What the restore of missing tracked path ``path`` links from ``cache_dir``: its hash and,
    for a directory, its committed listing file, else the cache's listing object.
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
        return _Source(output_hash, track.tracked_members(path, track_data, cache_dir))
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
    0.10.4.
    """
    if tolerate_missing and _occupied(path):
        return Outcome.FAILED
    source = _source(path, track_data, cache_dir, tolerate_missing=tolerate_missing)
    if isinstance(source, Outcome):
        return source
    target = ownership.ForcedRestore(
        replacement=ownership.tracked_restore(path),
        restored=source.hash,
        claims=None,
    )
    if source.members is not None:
        target["restored_members"] = source.members

    def before_swap(entry: pathlib.Path) -> None:
        refusal = ownership.swap_refusal(project_root, target, entry)
        if refusal is not None:
            raise refusal

    checkout_modes = config.get_checkout_mode_order()
    try:
        restored = cache.restore_from_cache(
            path,
            source.hash,
            cache_dir,
            checkout_modes=checkout_modes,
            state_dir=state_dir,
            members=source.members,
            before_swap=before_swap,
            recorded=recorded,
        )
    except OSError as e:
        if not tolerate_missing:
            raise
        _warn_failed(path, e)
        return Outcome.FAILED
    return Outcome.RESTORED if restored else Outcome.ABSENT


def check_tracked(
    path: pathlib.Path,
    track_data: track.PvtData,
    cache_root: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    *,
    state_dir: pathlib.Path,
    links_refused: Mapping[str, str],
    tolerate_failed: bool = True,
) -> Check:
    """How ``restore_tracked`` ends for missing tracked path ``path``, restored from the cache
    ``cache_root``, told from reads alone: the restore's plan, which the run's restore follows
    before it writes (``executor.core.verify_tracked_files``) and each prediction of the run
    reads (the same function without ``writes``). ``tolerate_failed`` is the run's
    ``tolerate_failed_restore``: in leave-out mode a failure is ``Outcome.FAILED`` with the
    restore's warning; outside it, the restore raises where it fails.

    The rules of a tracked path come first: in leave-out mode no entry the restore does not
    replace may stand at the path (``_occupied``, the read the restore makes first); the
    restore's own source (``_source``) must be found (an unavailable listing fails, a missing one
    is absent); and every object it links must be in the cache (``_absent``), which the restore
    looks up before it links or copies anything, so one the cache lacks leaves the path absent,
    with no warning. Then the restore meets what any restore from the cache meets
    (``cache.restore_from_cache``), as the stages' restores foresee it (``cache.restore_problem``,
    with ``links_refused`` and the restore's lock in ``state_dir``): an ``OSError`` fails the
    restore (``_failed``), and a refusal (a ``CacheError``: a link into a cache whose links the
    run's registration refuses, with no COPY among ``checkout_modes``, or a link to an object
    whose owner execute bit is not the one its record holds) is raised, as the restore raises
    it. ``Check.linked`` says whether the restore links the cache's whole tree of a directory as
    it is (``_linked_tree``).

    Raises:
        CacheError: The refusal the restore raises (``cache.restore_problem``).
    """
    if tolerate_failed and _occupied(path):
        return Check(Outcome.FAILED, set())
    cache_dir = cache_root / "files"
    source = _source(path, track_data, cache_dir, tolerate_missing=tolerate_failed)
    if isinstance(source, Outcome):
        return Check(source, set())
    try:
        tree = _linked_tree(source, cache_dir, checkout_modes, links_refused)
        if _absent(path, source, tree, cache_dir, links_refused):
            return Check(Outcome.ABSENT, set())
        problem = cache.restore_problem(
            path,
            source.hash,
            cache_dir,
            cache.ForeseenRestores(links_refused, set[pathlib.Path](), state_dir),
            members=source.members,
            checkout_modes=checkout_modes,
        )
    except OSError as e:
        return _failed(path, e, tolerate_failed=tolerate_failed)
    if isinstance(problem, exceptions.CacheError):
        raise problem
    if problem is not None:
        return _failed(path, problem, tolerate_failed=tolerate_failed)
    return Check(Outcome.RESTORED, _created_inside(source.members), linked=tree is not None)


def _absent(
    path: pathlib.Path,
    source: _Source,
    tree: pathlib.Path | None,
    cache_dir: pathlib.Path,
    links_refused: Mapping[str, str],
) -> bool:
    """Whether the cache at ``cache_dir`` lacks an object the restore of ``source`` at ``path``
    links, as the restore looks them up before it links or copies any (``cache.restore_from_cache``
    returns False): a file's object; for a directory, each member's wherever the restore goes
    file by file, which is unless it links ``tree``, the cache's whole tree of it, as it is
    (``_linked_tree``) and either refuses that link (``cache.link_refusal``, with
    ``links_refused``) or its swap meets nothing (``cache.swap_problem``): with no tree, with a
    tree it does not link, and where the tree's swap fails, as the restore falls back."""
    if not types.is_dir_hash(source.hash):
        return cache.resolve_cache_object_path(cache_dir, source.hash["hash"], notice=False) is None
    assert source.members is not None, "a directory is restored from its listing"
    if tree is not None and (
        cache.link_refusal(tree, path, links_refused) is not None
        or cache.swap_problem(path) is None
    ):
        return False
    return any(
        cache.resolve_cache_object_path(cache_dir, entry["hash"], notice=False) is None
        for entry in source.members["files"]
    )


def _linked_tree(
    source: _Source,
    cache_dir: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    links_refused: Mapping[str, str],
) -> pathlib.Path | None:
    """The cache's whole tree of the directory ``source`` restores that a restore with
    ``checkout_modes`` links as it is (``cache.linked_tree``, its files stat'd as a restore that
    records what it writes finds them, with ``links_refused`` as the restore reads it), else
    None, as for a file."""
    if not types.is_dir_hash(source.hash) or source.members is None:
        return None
    return cache.linked_tree(
        source.hash,
        source.members,
        cache_dir,
        checkout_modes,
        stat_files=True,
        refused=links_refused,
    )


def links_tree(
    path: pathlib.Path,
    record: types.DirHash,
    members: listing.DirListing,
    cache_root: pathlib.Path,
    checkout_modes: list[cache.CheckoutMode],
    *,
    links_refused: Mapping[str, str],
) -> bool:
    """Whether a restore of missing tracked directory ``path`` (``record``, listed as
    ``members``) from the cache ``cache_root`` with ``checkout_modes`` links the cache's whole
    tree of it as it is, making the path a symlink to that tree, as ``check_tracked`` finds it
    for a directory it brings back (``Check.linked``): for a caller that decides by its own rule
    which paths it restores (``cli.helpers.restorable_tracked_files``). With ``links_refused``
    (``naming.register_refuses_links``) it reads each tree as ``check_tracked`` does: a tree in
    such a cache is copied file by file with COPY among the modes, and its link refused with
    none. Raises the ``OSError`` of the tree's lookup, as the restore meets it."""
    tree = _linked_tree(
        _Source(record, members), cache_root / "files", checkout_modes, links_refused
    )
    # A refused link, or a link into a directory the restore cannot write in, links no tree
    return (
        tree is not None
        and cache.link_refusal(tree, path, links_refused) is None
        and state_dir_mod.nearest_entry_problem(path.parent) is None
    )


def _failed(path: pathlib.Path, error: OSError, *, tolerate_failed: bool) -> Check:
    """The end of a restore of missing tracked path ``path`` whose read fails with ``error``:
    in leave-out mode (``tolerate_failed``) ``Outcome.FAILED``, with the restore's warning;
    outside it the restore stops on ``error``, so it is raised."""
    if not tolerate_failed:
        raise error
    _warn_failed(path, error)
    return Check(Outcome.FAILED, set())


def _occupied(path: pathlib.Path) -> bool:
    """Whether the restore of missing tracked path ``path`` in leave-out mode fails before it
    reads the cache, warning that it fails (``_warn_failed``): an entry stands at the path that
    makes the pre-flight count it missing and that the restore does not replace
    (``track.occupant``: a socket, a FIFO or a device, or a symlink to one). The restore never
    replaces such an entry, which another program may be using, and never opens it; the run
    leaves its readers out. Where nothing is at the path, or a symlink to nothing (a symlink
    checkout whose cache object is gone leaves one), the restore goes on and replaces it. Where a
    regular file or a directory landed after the pre-flight found the path missing, it goes on
    too, and its own check at its swap meets that entry (``ownership.swap_refusal``). One
    ``stat`` decides, and an ``OSError`` of it other than "no such file" fails the restore too;
    an ``lstat`` only words the warning ("a symlink to ...")."""
    try:
        occupant = track.occupant(path)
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


def _created_inside(members: listing.DirListing | None) -> set[tuple[str, ...]]:
    """The paths the restore of a missing tracked path creates inside it, each as its parts
    relative to it: for a directory with listing ``members``, each file and empty directory the
    listing holds and each directory on the way to them; for a file (no listing), none."""
    created = set[tuple[str, ...]]()
    if members is None:
        return created
    files = (entry["relpath"] for entry in members["files"])
    for relpath in itertools.chain(files, members["empty_dirs"]):
        parts = pathlib.PurePath(relpath).parts
        # A path held already came with the directories on the way to it
        while parts and parts not in created:
            created.add(parts)
            parts = parts[:-1]
    return created
