from __future__ import annotations

import dataclasses
import functools
import os
import pathlib
from typing import TYPE_CHECKING, NamedTuple, TypedDict

from pivot import config, ignore, loaders, types
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, disk, listing, ownership, restore_record, run_writes, workspace
from pivot.storage import state as state_mod

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Iterable, Mapping


def _record(
    hashed: listing.HashedDirectory, hashed_dirs: dict[str, listing.HashedDirectory] | None
) -> types.DirHash:
    """A hashed directory's record, the directory kept in ``hashed_dirs`` (by hash) if given."""
    if hashed_dirs is not None:
        hashed_dirs[hashed["record"]["hash"]] = hashed
    return hashed["record"]


class StoreSpec(TypedDict):
    """What a worker needs to build the project's ``WorkspaceStore`` (``store_from_spec``)."""

    cache_dir: str
    project_root: str
    pipeline_name: str
    input_bindings: dict[str, str]
    checkout_modes: list[config.CheckoutMode]


class _RestoreTarget(NamedTuple):
    """What a restore of one output writes, once the checks it makes before
    ``cache.restore_from_cache`` passed (``WorkspaceStore._restore_target``)."""

    path: pathlib.Path
    target: ownership.ForcedRestore
    members: listing.DirListing | None


class WorkspaceStore:
    _project_root: pathlib.Path
    _pipeline_name: str
    _input_bindings: dict[str, str]
    _path_map: dict[str, types.ArtifactIdentity]
    _output_paths: dict[types.ArtifactRef, pathlib.Path]
    _cache_dir: pathlib.Path | None
    _checkout_modes: list[config.CheckoutMode] | None
    _ignore_filter: ignore.IgnoreFilter

    def __init__(
        self,
        project_root: pathlib.Path,
        pipeline_name: str,
        input_bindings: dict[str, str],
        cache_dir: pathlib.Path | None = None,
        checkout_modes: list[config.CheckoutMode] | None = None,
        ignore_filter: ignore.IgnoreFilter | None = None,
    ) -> None:
        """``checkout_modes`` orders how outputs are linked to the cache; None means the default.

        ``ignore_filter`` names the files of a directory input that its hash leaves out; pass
        the command's one filter where it has one. None makes one for this project's
        ``.pivotignore``, read when a directory input is first hashed.
        """
        self._project_root = project_root.resolve()
        self._pipeline_name = pipeline_name
        self._input_bindings = input_bindings.copy()
        self._path_map = {}
        self._output_paths = {}
        self._cache_dir = cache_dir.resolve() if cache_dir is not None else None
        self._checkout_modes = checkout_modes
        self._ignore_filter = (
            ignore_filter if ignore_filter is not None else ignore.IgnoreFilter(self._project_root)
        )

    @property
    def cache_dir(self) -> pathlib.Path | None:
        """The cache object root (``<cache.dir>/files``), or None when this store has no cache."""
        return self._cache_dir

    @property
    def hard_links_outputs(self) -> bool:
        """Whether a commit first tries to make each output a hard link to its cache object."""
        modes = self._checkout_modes or config.DEFAULT_CHECKOUT_MODE_ORDER
        return self._cache_dir is not None and modes[0] is config.CheckoutMode.HARDLINK

    def _input_binding(self, identity: types.ArtifactIdentity) -> str:
        """An input's path relative to the project root."""
        name = identity.producer
        if name in self._input_bindings:
            return self._input_bindings[name]
        return f"data/raw/{name}"

    def _resolve_input_path(self, ref: types.ArtifactRef) -> pathlib.Path:
        return self._project_root / self._input_binding(ref.identity)

    def input_member_filter(self, identity: types.ArtifactIdentity) -> ignore.MemberFilter | None:
        """The ``.pivotignore`` rule for the files of input directory ``identity``.

        Each file is matched on its path inside the project (the input's binding plus its
        relpath), never on a symlink target. None when no file of it can be left out
        (``ignore.IgnoreFilter.member_filter``).
        """
        return self._ignore_filter.member_filter(os.path.normpath(self._input_binding(identity)))

    def _input_member_filter(
        self,
        ref: types.ArtifactRef,
        view: state_dir_mod.View,
        published: cache.Published | None,
    ) -> ignore.MemberFilter | None:
        """The ``.pivotignore`` rule for the files of directory dependency ``ref``, with
        ``.pivotignore`` read as the run reads it at the decision, through ``view`` and the cache
        as ``published`` leaves it (``ignore.IgnoreFilter.member_filter_through``).

        Only a pipeline input has one. A stage output has none: its dependency hash is the
        hash its producer records, which is cached and restored whole.
        """
        if ref.tag is not types.ArtifactTag.INPUT:
            return None
        return self._ignore_filter.member_filter_through(
            os.path.normpath(self._input_binding(ref.identity)), view, published
        )

    def _resolve_output_path(self, ref: types.ArtifactRef) -> pathlib.Path:
        # A stage asks for each output's path several times (its write, each ownership check,
        # its commit), and the placement depends on the ref alone: compute it once per ref
        cached = self._output_paths.get(ref)
        if cached is not None:
            return cached
        path = self._project_root / relative_output_path(ref)
        logical_path = pathlib.Path(os.path.normpath(path))
        if not logical_path.is_relative_to(self._project_root):
            raise ValueError(
                f"Output {types.identity_key(ref.identity)!r} maps outside project root: {path}"
            )
        self._output_paths[ref] = path
        return path

    def _resolve_path(self, ref: types.ArtifactRef) -> pathlib.Path:
        if ref.tag is types.ArtifactTag.INPUT:
            path = self._resolve_input_path(ref)
        else:
            path = self._resolve_output_path(ref)

        # Logical path, not resolve(): two declared paths that are symlinks to one file (a
        # symlink checkout, two symlinked inputs) are distinct artifacts.
        logical = os.path.normpath(path)
        existing = self._path_map.get(logical)
        if existing is not None and existing != ref.identity:
            raise ValueError(
                f"Collision detected: {ref.identity} maps to {logical} already used by {existing}"
            )
        self._path_map[logical] = ref.identity
        return path

    def checkout(self, ref: types.ArtifactRef) -> pathlib.Path:
        return self._resolve_path(ref)

    def refuse_output_replacements(
        self,
        refs: Iterable[types.ArtifactRef],
        claims: ownership.StageClaims | None = None,
        returned: Mapping[types.ArtifactRef, ownership.StageMembers] | None = None,
    ) -> None:
        """Fail before replacing these outputs removes a user's tracked path or `.pvt` sidecar.

        Each output's own ``*.pvt`` files are ``ownership.stage_members`` of ``claims`` (the
        stage's) and of what this run writes there (``returned``), read in the cache as it
        stands: only a run or a commit writes an output, and the cache holds what it downloaded.
        """
        replacements = list[ownership.Replacement]()
        written = dict[pathlib.Path, ownership.StageMembers]()
        for ref in refs:
            path = ownership.normalized(self._resolve_output_path(ref))
            replacements.append(ownership.stage_output(path, ref.identity.producer))
            if returned is not None and ref in returned:
                written[path] = returned[ref]
        ownership.refuse_output_replacements(
            self._project_root,
            replacements,
            lambda path: ownership.stage_members(path, claims, returned=written.get(path)),
            published=cache.Published(self._cache_dir),
            view=disk.DISK,
        )

    def _write_target(
        self,
        ref: types.ArtifactRef,
        claims: ownership.StageClaims | None,
        returned: ownership.StageMembers | None,
    ) -> ownership.ForcedRestore:
        """The forced-restore target for a stage write of ``ref``: its own ``*.pvt`` files are
        ``ownership.stage_members`` of ``claims`` and of what this run writes (``returned``),
        read in the cache as it stands and the workspace on the disk: only a run or a commit
        writes an output, and the cache holds what it downloaded."""
        return self._output_target(
            self._resolve_output_path(ref),
            ref.identity.producer,
            claims,
            returned,
            cache.Published(self._cache_dir),
            disk.DISK,
        )

    def _output_target(
        self,
        path: pathlib.Path,
        stage: str,
        claims: ownership.StageClaims | None,
        returned: ownership.StageMembers | None,
        published: cache.Published,
        view: state_dir_mod.View,
    ) -> ownership.ForcedRestore:
        """The forced-restore target for replacing ``stage``'s output at ``path``, whose ``.pvt``
        files are read in the cache as ``published`` leaves it (``ForcedRestore.published``) and
        the workspace through ``view`` (``ForcedRestore.view``)."""
        target = ownership.ForcedRestore(
            replacement=ownership.stage_output(ownership.normalized(path), stage),
            restored=None,
            claims=None if claims is None else lambda: claims,
            published=published,
            view=view,
            written={} if returned is None else returned,
        )
        refusal = ownership.control_path_refusal(self._project_root, [target["replacement"]], view)
        if refusal is not None:
            raise refusal
        target["metadata_checked"] = (self._project_root, target["replacement"]["path"])
        return target

    def refuse_output_replacement_at_write(
        self,
        ref: types.ArtifactRef,
        claims: ownership.StageClaims | None = None,
        returned: ownership.StageMembers | None = None,
    ) -> None:
        """Run the forced-restore refusal after an output is prepared and before the stage's
        new output, written beside it, is renamed into place, so a user file that landed in that
        window is named instead of being replaced."""
        target = self._write_target(ref, claims, returned)
        refusal = ownership.forced_restore_refusal(self._project_root, [target])
        if refusal is not None:
            raise refusal

    def prepare_output(
        self,
        ref: types.ArtifactRef,
        claims: ownership.StageClaims | None = None,
        returned: ownership.StageMembers | None = None,
        *,
        state_dir: pathlib.Path | None = None,
    ) -> pathlib.Path:
        """Clear the output's path for the stage's new output, refusing first if that would
        remove a user's file (``refuse_output_replacements``).

        The old output is checked again just before it is removed (``cache.remove_output_checked``,
        ``ownership.swap_refusal``): a directory renamed aside, so a user's file copied into it
        after the first check is named and put back with the output, never deleted; a file in
        place, just before it is unlinked. Only the first check sees a sidecar that names a path
        holding nothing. With ``state_dir`` the removal holds the path's restore lock and first
        removes, once checked the same way, the backup a killed stage write of the path left.
        """
        self.refuse_output_replacements(
            [ref], claims, None if returned is None else {ref: returned}
        )
        path = self._resolve_path(ref)
        target = self._write_target(ref, claims, returned)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._remove_checked(target, path, state_dir)
        if ref.tag is types.ArtifactTag.DIRECTORY:
            path.mkdir(exist_ok=True)
        return path

    def remove_outputs(
        self,
        stage: str,
        paths: list[pathlib.Path],
        claims: ownership.StageClaims,
        *,
        state_dir: pathlib.Path,
    ) -> None:
        """Remove the outputs at ``paths`` of ``stage``, a stage that no longer exists (an
        instance no plan holds), from the workspace, in order, each checked just before it is
        removed as ``prepare_output`` checks it (each path's own ``*.pvt`` files being
        ``ownership.stage_members`` of ``claims``, read in the cache as ``claims`` reads it),
        under the path's restore lock in ``state_dir``, whose open makes the lock directory again
        where an earlier removal took it (``cache.restore_lock``, ``config.again_in_made_dir``).
        Its caller refuses first, before any removal, where one would remove a user's file
        (``orphans.orphan_removal``). The cache keeps every object."""
        for path in paths:
            target = self._output_target(path, stage, claims, None, claims["published"], disk.DISK)
            self._remove_checked(target, path, state_dir)

    def remove_outputs_problem(
        self,
        stage: str,
        paths: list[pathlib.Path],
        claims: ownership.StageClaims,
        *,
        foreseen: cache.ForeseenRestores,
        state_dir: pathlib.Path,
    ) -> OSError | None:
        """The error ``remove_outputs`` of ``paths`` with its locks in ``state_dir``, the stage's
        state directory, raises, as reads through ``foreseen.workspace`` tell, or None: each path's
        removal in order, with its check (``cache.remove_output_problem``, in the cache as
        ``claims`` reads it, the workspace through that view), each chmod it makes kept in that
        view and each entry it deletes, also before it fails, joining that view as it goes. A
        check's refusal is raised, as ``remove_outputs`` raises it."""
        for path in paths:
            target = self._output_target(
                path, stage, claims, None, claims["published"], foreseen.workspace
            )
            removed = list[pathlib.Path]()
            try:
                problem = cache.remove_output_problem(
                    path,
                    functools.partial(ownership.refuse_swap, self._project_root, target),
                    foreseen,
                    removed,
                    state_dir=state_dir,
                )
            finally:
                foreseen.workspace.remove(removed)
            if problem is not None:
                return problem
        return None

    def _remove_checked(
        self,
        target: ownership.ForcedRestore,
        path: pathlib.Path,
        state_dir: pathlib.Path | None,
    ) -> None:
        """Remove the entry at ``path`` (``cache.remove_output_checked``), checking what it
        removes just before as a replacement of ``target`` (``ownership.swap_refusal``)."""

        cache.remove_output_checked(
            path, functools.partial(ownership.refuse_swap, self._project_root, target), state_dir
        )

    def prepare_commit(
        self,
        ref: types.ArtifactRef,
        path: pathlib.Path,
        *,
        state_dir: pathlib.Path | None = None,
        warn_left_out_symlinks: bool = True,
        hashed_dirs: dict[str, listing.HashedDirectory] | None = None,
        hashed_files: dict[str, os.stat_result] | None = None,
        claims: ownership.StageClaims | None = None,
        written: ownership.StageMembers | None = None,
    ) -> types.FileHash | listing.HashedDirectory:
        """Hash a written output and publish its cache objects, outside any naming-lock unit.

        ``warn_left_out_symlinks`` logs the warning naming the symlinks a directory output
        leaves out; a quiet command turns it off. ``hashed_dirs`` receives a hashed directory by
        its hash, so ``finish_commit`` and the lock writer have its listing. ``hashed_files``
        receives the stat of each file read, as it was before the read, for
        ``cache.known_file_hashes``. The stage's own ``*.pvt`` files in the output are
        ``ownership.stage_members`` of ``claims`` and of the ones this run wrote there
        (``written``); every other ``*.pvt`` there is a user's, and the commit refuses here,
        before anything is published, since linking the output to the cache would replace it.
        ``finish_commit`` must follow inside the caller's unit before a record names the returned
        hash.
        """
        hashed: types.FileHash | listing.HashedDirectory
        read = list[tuple[pathlib.Path, os.stat_result, str]]()
        if path.is_dir():
            hashed = cache.hash_directory(
                path,
                None,
                cache_dir=self._cache_dir,
                warn_left_out_symlinks=warn_left_out_symlinks,
                pending=read,
                view=disk.DISK,
                published=None,
            )
        else:
            hashed = cache.hash_file_record(
                path, None, pending=read, view=disk.DISK, published=None
            )
        stats = {os.fspath(file_path): file_stat for file_path, file_stat, _ in read}
        if hashed_files is not None:
            hashed_files.update(stats)
        if self._cache_dir is not None and ref.tag is not types.ArtifactTag.METRIC:
            # Linking to the cache replaces each workspace file (symlink mode: the directory)
            self.refuse_output_replacements(
                [ref], claims, None if written is None else {ref: written}
            )
            cache.publish_hashed_output(
                path,
                hashed,
                self._cache_dir,
                self._checkout_modes,
                state_dir=state_dir,
                hashed_files=stats,
            )
        if "listing" in hashed:
            _ = _record(hashed, hashed_dirs)
        return hashed

    def finish_commit(
        self,
        ref: types.ArtifactRef,
        path: pathlib.Path,
        hashed: types.FileHash | listing.HashedDirectory,
        *,
        state_dir: pathlib.Path | None = None,
        claims: ownership.StageClaims | None = None,
        written: ownership.StageMembers | None = None,
    ) -> types.HashInfo:
        """Inside the caller's naming-lock unit: re-check, publish any missing object, link, and
        return the record a lock keeps for ``hashed``.

        The objects ``prepare_commit`` published may have been removed by a collection run
        before the unit was taken. ``store_hashed_output`` finds each object that remains with a
        cheap existence check and publishes any that is gone again from ``path`` before it links
        the workspace output, so the record that follows names only objects in the cache. A
        directory that symlink mode replaces by a link to its cache tree is renamed aside and
        checked again there (``claims`` and ``written`` as ``prepare_commit`` says), as
        ``prepare_output`` does, and goes back when that check refuses.
        """
        if self._cache_dir is not None and ref.tag is not types.ArtifactTag.METRIC:
            target = self._write_target(ref, claims, written)
            # A checkout can replace only part of an output before it fails. A removal's
            # earlier note does not cover the links made after that removal.
            with run_writes.noting([path]):
                cache.store_hashed_output(
                    path,
                    hashed,
                    self._cache_dir,
                    self._checkout_modes,
                    state_dir=state_dir,
                    verify=True,
                    before_remove=functools.partial(
                        ownership.refuse_swap, self._project_root, target
                    ),
                )
        return hashed["record"] if "listing" in hashed else hashed

    def cached_listing(
        self,
        output_hash: types.DirHash,
        *,
        published: cache.Published | None,
        recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
    ) -> listing.DirListing | None:
        """The cached directory listing as the run's downloads leave the cache (``published``;
        None outside a decision), or None; hash, count and size refusals name ``recorded_by``
        (``cache.cached_listing``)."""
        if self._cache_dir is None:
            return None
        return cache.cached_listing(
            self._cache_dir, output_hash, published=published, recorded_by=recorded_by
        )

    def restore_from_cache(
        self,
        ref: types.ArtifactRef,
        output_hash: types.HashInfo,
        *,
        state_dir: pathlib.Path | None = None,
        checkout_modes: list[config.CheckoutMode] | None = None,
        members: listing.DirListing | None = None,
        claims: ownership.StageClaims | None = None,
        recorded: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
        stop: threading.Event | None = None,
        published: cache.Published,
    ) -> bool:
        """Restore ``ref`` from the cache, refusing a user file at the initial and swap checks.

        The stage's own ``*.pvt`` files are ``ownership.stage_members`` of ``claims`` and the
        restored hash, whose files a directory's listing names: ``members``, else the cache's
        listing, read once here for the checks and the restore. The checks before any write are
        ``_restore_target``'s (``cache.restore_preflight_problem``), which a prediction makes too,
        reading the cache as the run's downloads leave it (``published``; the run's is empty).
        ``ownership.record_restored`` records the ones ``output_hash`` writes that the stage's
        lock does not list before the restore writes them. ``recorded`` and ``stop`` are as
        ``cache.restore_from_cache`` says.
        """
        checked = self._restore_target(ref, output_hash, members, claims, None, published)
        if checked is None:
            return False
        output_path, target, members = checked
        assert self._cache_dir is not None, "a restore target has a cache"
        if claims is not None:
            ownership.record_restored(
                lambda: claims, output_path, output_hash, members, cache_dir=self._cache_dir
            )
        return cache.restore_from_cache(
            output_path,
            output_hash,
            self._cache_dir,
            checkout_modes=checkout_modes if checkout_modes is not None else self._checkout_modes,
            state_dir=state_dir,
            members=members,
            before_swap=functools.partial(ownership.refuse_swap, self._project_root, target),
            recorded=recorded,
            stop=stop,
        )

    def restore_problem(
        self,
        ref: types.ArtifactRef,
        output_hash: types.HashInfo,
        *,
        members: listing.DirListing | None = None,
        claims: ownership.StageClaims | None = None,
        foreseen: cache.ForeseenRestores,
        published: cache.Published,
    ) -> None:
        """Raise what ``restore_from_cache`` of ``ref`` meets before it writes anything, as reads
        tell: a prediction, which restores nothing, ends where and as the restore ends, reading
        the cache as the run's downloads leave it (``published``). The refusal of a control path
        or of a user's file in the output (``_output_target``,
        ``ownership.refuse_output_replacements``), the checks the restore makes before it calls
        ``cache.restore_from_cache`` (``cache.restore_preflight_problem``), then what that call
        meets that a read tells (``cache.restore_problem``). Every check reads the workspace
        through ``foreseen``'s view (``cache.ForeseenRestores.workspace``), as the run's writes
        before it leave it; where they pass, that view records the entry the restore writes
        (``workspace.Foreseen.restore``), with each symlink its checkout makes, which the run's
        reads after it find."""
        stale_cleanup = workspace.Effects.none()
        checked = self._restore_target(
            ref, output_hash, members, claims, foreseen, published, stale_cleanup
        )
        if checked is None:
            return
        assert self._cache_dir is not None, "a restore target has a cache"
        found = cache.restore_problem(
            checked.path,
            output_hash,
            self._cache_dir,
            foreseen,
            published=published,
            members=checked.members,
            checkout_modes=self._checkout_modes,
            before_swap=functools.partial(
                ownership.refuse_swap, self._project_root, checked.target
            ),
            stale_cleanup=stale_cleanup,
        )
        if not isinstance(found, restore_record.Restored):
            raise found
        foreseen.workspace.restore(checked.path, found)

    def _restore_target(
        self,
        ref: types.ArtifactRef,
        output_hash: types.HashInfo,
        members: listing.DirListing | None,
        claims: ownership.StageClaims | None,
        foreseen: cache.ForeseenRestores | None,
        published: cache.Published,
        stale_cleanup: workspace.Effects | None = None,
    ) -> _RestoreTarget | None:
        """The checks a restore of ``ref`` makes before it calls ``cache.restore_from_cache``,
        all reads (``restore_problem``), each ``.pvt`` read as the run's downloads leave the
        cache (``published``) and the workspace through a prediction's ``foreseen`` view
        (``cache.ForeseenRestores.workspace``; the disk for the run); ``stale_cleanup``, where
        given, gains the entries the restore's removal of stale temporaries deletes and the write
        bits it sets (``cache.restore_preflight_problem``). Gives what the restore writes, or None
        where it restores nothing: no cache, a metric, a directory whose listing the cache lacks."""
        if self._cache_dir is None:
            return None
        if ref.tag is types.ArtifactTag.METRIC:
            return None
        if members is None and types.is_dir_hash(output_hash):
            members = self.cached_listing(output_hash, published=published)
            if members is None:
                return None
        view = disk.DISK if foreseen is None else foreseen.workspace
        output_path = self._resolve_output_path(ref)
        target = self._output_target(
            output_path, ref.identity.producer, claims, None, published, view
        )
        target["restored"] = output_hash
        replacement = target["replacement"]
        if members is not None:
            target["restored_members"] = members
        ownership.refuse_output_replacements(
            self._project_root,
            [replacement],
            lambda path: ownership.stage_members(
                path, claims, restored=output_hash, restored_members=members
            ),
            published=published,
            view=view,
        )

        problem = cache.restore_preflight_problem(
            output_path,
            output_hash,
            self._cache_dir,
            foreseen,
            checkout_modes=self._checkout_modes,
            stale_cleanup=stale_cleanup,
        )
        if problem is not None:
            raise problem
        return _RestoreTarget(output_path, target, members)

    def hash_artifact(
        self,
        ref: types.ArtifactRef,
        state_db: state_mod.StateDB | None = None,
        *,
        pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
        hashed_dirs: dict[str, listing.HashedDirectory] | None = None,
        published: cache.Published | None,
        view: state_dir_mod.View,
    ) -> types.HashInfo:
        """Hash dependency ``ref`` as it is in the workspace, as the run's downloads leave it
        (``published``, a decision's, ``cache.hash_directory``); a caller outside a decision (the
        worker after a run, a commit) passes None, which answers as an empty one (the run's) does.

        A directory input leaves out the files ``.pivotignore`` names, read through ``view``
        (``_input_member_filter``), and a directory is hashed as the run's earlier writes inside
        it leave it, in their order (``cache.hash_directory`` through
        ``state_dir.View.writes_inside``: a prediction's; the disk, ``disk.DISK``, records
        none), each entry they remove left out unread.
        A file input that is a FIFO, a socket or a device raises ``exceptions.NotAFileError``
        without being opened (``cache.hash_file_through``, by the rule
        ``regular_file.open_regular_file`` states), so the dependency is unreadable.
        """
        path = self._resolve_path(ref)
        if ref.directory is None and (
            ref.tag == types.ArtifactTag.DIRECTORY or state_dir_mod.is_dir_lenient(view, path)
        ):
            ignored = self._input_member_filter(ref, view, published)
            hashed = cache.hash_directory(
                path,
                state_db,
                cache_dir=self._cache_dir,
                pending=pending,
                ignored=ignored,
                published=published,
                view=view,
            )
            return _record(hashed, hashed_dirs)
        return cache.hash_file_record(
            path, state_db, pending=pending, published=published, view=view
        )

    def recorded_input_hash(
        self,
        ref: types.ArtifactRef,
        recorded: types.DirHash,
        read_members: Callable[[], listing.DirListing],
        *,
        view: state_dir_mod.View,
        published: cache.Published | None,
    ) -> types.DirHash:
        """The dependency hash ``hash_artifact`` gives directory input ``ref`` when it holds the
        directory ``recorded``, through ``view`` and ``published``, as ``hash_artifact`` takes
        them.

        ``recorded`` keeps every file, as a ``.pvt`` records a tracked directory; when
        ``.pivotignore`` names files of the input, the files of its listing (``read_members``,
        read only then) are taken out of it (``cache.filter_listing``).
        """
        ignored = self._input_member_filter(ref, view, published)
        if ignored is None:
            return recorded
        return cache.filter_listing(read_members(), ignored)["record"]

    def input_relpath(self, ref: types.ArtifactRef) -> str:
        """A pipeline input's path relative to the project root, POSIX form: the name of its
        listing file when it is a directory."""
        relpath = os.path.relpath(self._resolve_input_path(ref), self._project_root)
        return pathlib.PurePath(relpath).as_posix()

    def cache_contains(
        self,
        ref: types.ArtifactRef,
        output_hash: types.HashInfo,
        members: listing.DirListing | None,
        published: cache.Published,
    ) -> bool:
        """Whether this output can be restored from the local cache once the run's downloads ran
        (``published``, ``cache.Published.holds``; the run's is empty): never a metric.

        ``members`` is a directory's listing; None reads the cache's listing object.
        """
        if self._cache_dir is None or ref.tag is types.ArtifactTag.METRIC:
            return False
        if types.is_dir_hash(output_hash):
            if members is None:
                members = self.cached_listing(output_hash, published=published)
            return members is not None and all(
                published.holds(entry["hash"], notice=True) for entry in members["files"]
            )
        return published.holds(output_hash["hash"], notice=True)

    def resolve_display_path(self, ref: types.ArtifactRef) -> pathlib.Path:
        """Resolve the workspace path for an artifact, for display/CLI use.

        Unlike ``checkout``/``prepare_output``, this does not mutate internal
        state (collision map, output producers set).  It always treats the ref
        as an output, which is correct for stage-produced artifacts shown in
        CLI commands.
        """
        return self._resolve_output_path(ref)

    def output_identities_by_path(
        self, outs: Iterable[types.ArtifactRef]
    ) -> dict[str, types.ArtifactIdentity]:
        """Map each output's workspace path (relative to the project root) to its identity.

        The inverse of ``resolve_display_path`` over stage outputs, for resolving a
        user-typed file path to the artifact it belongs to.
        """
        return {
            str(self.resolve_display_path(out).relative_to(self._project_root)): out.identity
            for out in outs
        }

    def exists(self, ref: types.ArtifactRef) -> bool:
        path = self._resolve_path(ref)
        return path.exists()


def relative_output_path(ref: types.ArtifactRef) -> pathlib.Path:
    """Return an output's workspace path relative to the project root.

    This is the one rule that places outputs: ``<prefix>/<stage>.<ext>`` for a single output,
    ``<prefix>/<stage>/<key>.<ext>`` for a keyed one, and no extension for a directory. The
    prefix is ``metrics`` or ``plots`` for tagged outputs and ``data`` otherwise. One file of a
    directory output is placed at its path inside the directory (its key ends with that path).
    """
    stage_name = ref.identity.producer
    prefix = "data"
    if ref.tag == types.ArtifactTag.METRIC:
        prefix = "metrics"
    elif ref.tag == types.ArtifactTag.PLOT:
        prefix = "plots"

    key = ref.identity.key
    if ref.tag == types.ArtifactTag.DIRECTORY:
        if key is None:
            return pathlib.Path(prefix) / stage_name
        return pathlib.Path(prefix) / stage_name / key

    ext = loaders.format_extension(ref.format)
    if key is None:
        return pathlib.Path(prefix) / f"{stage_name}.{ext}"
    return pathlib.Path(prefix) / stage_name / f"{key}.{ext}"


# The key an instance output is placed with, to find where a key goes in its path. A key holds no
# NUL (``lock.variant_name_error``), so it is never mistaken for one.
_OPEN_KEY = "\x00"


class InstancePlacement(TypedDict):
    """Where every instance of one output of a mapped stage is placed (``instance_placement``):
    ``data/p/cut@<key>.yaml`` is ``directory`` ``data/p``, ``name_prefix`` ``cut@`` and ``tail``
    ``.yaml``.
    """

    directory: pathlib.Path
    """The directory every instance output lies in: a key holds no ``/``."""
    name_prefix: str
    """The start of the name the key goes in, in ``directory``."""
    tail: str
    """The path after the key: an extension, a keyed output's ``/<key>.<ext>``, a keyed
    directory output's ``/<key>``, or nothing (a directory output)."""


def instance_placement(template: str, ref: types.ArtifactRef) -> InstancePlacement:
    """Where each instance of mapped stage ``template`` places its output ``ref``, the key left
    open: ``relative_output_path`` of the output with the instance key ``_OPEN_KEY``, split at
    the key. The instances need not be expanded, so it holds for keys that do not exist yet."""
    open_identity = types.ArtifactIdentity(f"{template}@{_OPEN_KEY}", ref.identity.key)
    placed = relative_output_path(dataclasses.replace(ref, identity=open_identity))
    head, _, tail = placed.as_posix().partition(_OPEN_KEY)
    directory, _, name_prefix = head.rpartition("/")
    return InstancePlacement(directory=pathlib.Path(directory), name_prefix=name_prefix, tail=tail)


def store_from_spec(
    spec: StoreSpec, *, ignore_filter: ignore.IgnoreFilter | None = None
) -> WorkspaceStore:
    """Build the store ``spec`` describes; ``ignore_filter`` is the command's ``.pivotignore``
    filter, as ``WorkspaceStore`` takes it."""
    cache_dir_str = spec.get("cache_dir")
    return WorkspaceStore(
        project_root=pathlib.Path(spec["project_root"]),
        pipeline_name=spec["pipeline_name"],
        input_bindings=spec["input_bindings"],
        cache_dir=pathlib.Path(cache_dir_str) if cache_dir_str else None,
        checkout_modes=spec["checkout_modes"],
        ignore_filter=ignore_filter,
    )
