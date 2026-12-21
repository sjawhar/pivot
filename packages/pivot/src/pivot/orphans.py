"""Removing the instances no plan holds: the one decision the run and every prediction of it take.

An instance whose key its template's source listing no longer holds is orphaned
(``orphaned_instances``): its lock, listings and outputs belong to no stage. The run that expands
its template removes them, and each prediction of the run decides the stages after it without
them, by one decision (``orphans_to_remove``, ``orphan_removal``); before it, ``pivot status``
and ``pivot repro --dry-run`` name each instance the run removes, as their walk decides it. A
template that does not expand removes nothing, since no plan is known for it. An instance a stage
keeps from when it was mapped is orphaned too, once the pipeline registers that stage under the
same name with no ``pipeline.map`` (``old_instances``): a run of that stage removes it before any
stage, by the same decision.
Either way, a leftover is an instance only when its lock and every ``nocommit:`` record of it
name the mapped stage in ``instance_of``, which every writer of an instance's lock and record
writes from the registration (``expansion.recorded_instance_of``); one that names none, or where
they disagree, is a removed stage's.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
from typing import TYPE_CHECKING, NamedTuple, final

import lmdb

from pivot import config, exceptions, expansion, path_policy, read_warnings, registry, types
from pivot import state_dir as state_dir_mod
from pivot.storage import artifact_lock, cache, lock, ownership, path_forms, workspace
from pivot.storage import removal as removal_mod
from pivot.storage import state as state_mod

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping

    import pygtrie

    from pivot.executor import settle
    from pivot.storage import store as store_mod


_logger = read_warnings.holdable_logger(__name__)


def current_keys(
    source: types.ArtifactIdentity,
    producer: registry.RegistryStageInfo,
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
) -> list[tuple[str, str]]:
    """The keys of directory output ``source`` by the lock ``producer`` has now, the cache read
    as it stands and the workspace on the disk (``expansion.read_keys``): what the run reads
    again before it removes the instances whose key left its plan (``orphans_to_remove``). Its
    read of a lock an older pivot wrote stores that lock's inline listings in the cache; a
    prediction's walk reads the producer's lock as it decided it (``status._Walk._source_keys``).

    Raises:
        OSError: The lock or the listing cannot be looked up.
        PivotError: ``expansion.read_keys``' refusals.
    """
    return expansion.read_keys(
        source,
        producer,
        expansion.stage_lock(producer, default_state_dir).read(cache_dir=cache_dir, foresee=None),
        default_state_dir=default_state_dir,
        cache_dir=cache_dir,
        published=cache.Published(cache_dir),
        view=workspace.DISK,
    )


def instance_files(
    stages: Iterable[registry.RegistryStageInfo],
    *,
    default_state_dir: pathlib.Path,
    view: state_dir_mod.View,
) -> dict[str, list[pathlib.Path]]:
    """Each instance of a stage of ``stages`` (a template's info, or a stage that was mapped)
    that keeps a file beside its lock, by name: its locks, listings and restart proofs, every
    lock last (``lock.instance_files``), in its stage's state directory's stages directory and in
    the project's other one, of the 0.5.2 layout, when it has one
    (``state_dir.other_stages_dir_for``), each file as ``view`` reads it. Each directory is
    listed once."""
    names = dict[pathlib.Path, set[str]]()
    for info in stages:
        stages_dir = lock.get_stages_dir(registry.get_stage_state_dir(info, default_state_dir))
        names.setdefault(stages_dir, set[str]()).add(info["name"])
    found = dict[str, list[pathlib.Path]]()
    for stages_dir, stage_names in names.items():
        other = state_dir_mod.other_stages_dir_for(stages_dir)
        found.update(
            lock.instance_files(
                [stages_dir] if other is None else [stages_dir, other], stage_names, view
            )
        )
    return found


def no_commit_record_dirs(
    stages: Iterable[registry.RegistryStageInfo], *, default_state_dir: pathlib.Path
) -> dict[str, list[pathlib.Path]]:
    """Each instance of a stage of ``stages`` (a template's info, or a stage that was mapped)
    that has a ``nocommit:`` record, mapped to every state directory that holds one
    (``state_dir.readable_state_dirs``): a ``--no-commit`` run wrote its outputs, which no lock
    may record. A database that cannot be read contributes none, as
    ``ownership.read_stage_claims`` reads it. Each database is read once."""
    names = dict[pathlib.Path, set[str]]()
    for info in stages:
        state_dir = registry.get_stage_state_dir(info, default_state_dir)
        names.setdefault(state_dir, set[str]()).add(info["name"])
    records = dict[str, list[pathlib.Path]]()
    for state_dir, stage_names in names.items():
        prefix = os.path.commonprefix([f"{name}@" for name in stage_names])
        for candidate in state_dir_mod.readable_state_dirs(state_dir):
            try:
                with state_mod.open_readonly(candidate, create=False) as state_db:
                    found = [] if state_db is None else state_db.no_commit_stages(prefix)
            except (OSError, lmdb.Error, state_mod.StateDBError):
                continue
            for stage in found:
                # An instance's key holds no "@", so it names its stage alone (registry.template_of)
                base, _, key = stage.rpartition("@")
                if base in stage_names and lock.variant_name_error(key) is None:
                    records.setdefault(stage, []).append(candidate)
    return records


def orphaned_instances(
    template: registry.MapTemplate,
    keep: Collection[str],
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> dict[str, str]:
    """The instances of ``template`` not in ``keep``, the instances its producer's listing
    holds, sorted, each mapped to ``template``: each that keeps a file beside a lock
    (``instance_files``) or has a ``nocommit:`` record (``no_commit_record_dirs``), and whose
    recorded membership names ``template`` (``expansion.recorded_instance_of``), each lock read
    with ``foresee`` (``instance_records``). Its key left that listing, so the run that expands
    ``template`` removes it."""
    info = template["info"]
    return _recorded_instances(
        {info["name"]: info},
        keep,
        default_state_dir=default_state_dir,
        cache_dir=cache_dir,
        foresee=foresee,
    )


_OUTPUT_ROOTS = ("data", "metrics", "plots")
"""The directories ``store.relative_output_path`` places every output under."""


def orphan_outputs(
    instance: str,
    lock_data: types.LockData | None,
    records: Iterable[types.NoCommitRecord],
) -> dict[types.ArtifactIdentity, set[str]]:
    """Every recorded path of each output of ``instance``, an instance of a mapped stage whose
    key left the plan or of a stage that is no longer mapped, relative to the project root. A
    lock and a later `nocommit:` record may record different paths for the same output; both
    belong to the instance.

    An older `nocommit:` record has no output paths. It proves a run wrote outputs but cannot
    prove which paths current code owns, so this refuses its removal rather than infer a current
    output path and delete a user's file.

    Raises:
        ValidationError: A record lacks a path, or records a path not under ``data``, ``metrics``
            or ``plots`` named by ``instance``.
    """
    identities = set[types.ArtifactIdentity]()
    paths = dict[types.ArtifactIdentity, set[str]]()
    if lock_data is not None:
        identities.update(lock_data["output_hashes"])
        if "output_paths" not in lock_data:
            raise exceptions.ValidationError("its lock records outputs without their paths")
        for identity, path in lock_data["output_paths"].items():
            paths.setdefault(identity, set[str]()).add(path)
    for record in records:
        if "output_hashes" not in record:
            continue
        if "output_paths" not in record:
            raise exceptions.ValidationError("its --no-commit record records outputs without paths")
        identities.update(types.identity_from_key(key) for key in record["output_hashes"])
        for identity, path in record["output_paths"].items():
            paths.setdefault(types.identity_from_key(identity), set[str]()).add(path)
    outputs = dict[types.ArtifactIdentity, set[str]]()
    for identity in identities:
        recorded = paths.get(identity)
        if identity.producer != instance:
            continue
        if not recorded:
            raise exceptions.ValidationError(
                f"its record has no path for '{types.identity_key(identity)}'"
            )
        for path in recorded:
            root, _, rest = path.partition("/")
            if (
                path_policy.recorded_path_error(path) is not None
                or root not in _OUTPUT_ROOTS
                or not (rest == instance or rest.startswith((f"{instance}.", f"{instance}/")))
            ):
                raise exceptions.ValidationError(
                    f"its record has the output path '{path}', which no output of it can have"
                )
        outputs[identity] = recorded
    return outputs


def _output_paths(
    outputs: Mapping[types.ArtifactIdentity, set[str]], project_root: pathlib.Path
) -> list[pathlib.Path]:
    """The workspace path of each recorded path of ``outputs`` (``orphan_outputs``), absolute,
    sorted."""
    return sorted(project_root / path for recorded in outputs.values() for path in recorded)


def instance_paths(
    template: registry.MapTemplate,
    *,
    project_root: pathlib.Path,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> pygtrie.Trie[str]:
    """Each workspace path an existing instance of ``template`` holds, in both forms through
    ``foresee``'s view (``lock.view_of``, ``path_forms.forms_trie``): of each instance the orphan
    scan finds, keeping none (``orphaned_instances``), the paths of its outputs as its removal
    takes them, from its lock and its ``nocommit:`` records as the scan read them
    (``orphan_outputs``, ``_output_paths``), each lock read with ``foresee``
    (``instance_records``). An instance whose records the removal refuses holds none."""
    info = template["info"]
    paths = list[str]()
    for instance, found in _found_instances(
        {info["name"]: info},
        (),
        default_state_dir=default_state_dir,
        cache_dir=cache_dir,
        foresee=foresee,
    ).items():
        try:
            outputs = orphan_outputs(instance, found.lock_data, found.records.values())
        except exceptions.PivotError:
            continue
        paths.extend(str(path) for path in _output_paths(outputs, project_root))
    view: state_dir_mod.View = lock.view_of(foresee)
    return path_forms.forms_trie(view, paths)


class InstanceRecords(NamedTuple):
    """What an instance's lock and `nocommit:` records record (``instance_records``)."""

    lock_data: types.LockData | None
    records: dict[pathlib.Path, types.NoCommitRecord]
    """Its record in each state directory that holds one, by that directory."""
    lock_elsewhere: bool
    """The lock came from the project's other stages directory (``lock.StageLock.read_elsewhere``)."""

    @property
    def membership(self) -> str | None:
        """The mapped stage these records agree on (``expansion.recorded_instance_of``)."""
        return expansion.recorded_instance_of(
            self.lock_data, self.records.values(), lock_elsewhere=self.lock_elsewhere
        )


def instance_records(
    stage_lock: lock.StageLock,
    record_dirs: Iterable[pathlib.Path],
    *,
    cache_dir: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> InstanceRecords:
    """The lock of an instance, ``stage_lock``, read with ``foresee`` (a prediction's, through
    its view: a lock an older pivot wrote keeps its inline listings in the walk's model of the
    cache, writing nothing; None reads the disk and stores them, ``lock.StageLock.read``), and
    its `nocommit:` record in each of ``record_dirs`` that holds one, by state directory: what
    ``orphan_outputs`` reads its outputs' paths from, and what ``expansion.recorded_instance_of``
    decides its membership from."""
    lock_data = stage_lock.read(
        cache_dir=cache_dir,
        warn_old_format=False,
        warn_newer_format=False,
        foresee=foresee,
    )
    records = dict[pathlib.Path, types.NoCommitRecord]()
    for directory in record_dirs:
        with state_mod.open_readonly(directory, create=False) as state_db:
            if state_db is not None:
                record = state_db.get_no_commit_record(stage_lock.stage_name)
                if record is not None:
                    records[directory] = record
    return InstanceRecords(lock_data, records, stage_lock.read_elsewhere)


def _recorded_instances(
    stages: Mapping[str, registry.RegistryStageInfo],
    excluded: Collection[str],
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> dict[str, str]:
    """Each instance ``_found_instances`` finds, sorted, mapped to its stage."""
    return {
        instance: instance.rpartition("@")[0]
        for instance in _found_instances(
            stages,
            excluded,
            default_state_dir=default_state_dir,
            cache_dir=cache_dir,
            foresee=foresee,
        )
    }


def _found_instances(
    stages: Mapping[str, registry.RegistryStageInfo],
    excluded: Collection[str],
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> dict[str, InstanceRecords]:
    """Each ``<stage>@<key>`` of a stage of ``stages``, not in ``excluded``, that keeps a file
    beside a lock (``instance_files``, through ``foresee``'s view, ``lock.view_of``) or has a
    ``nocommit:`` record (``no_commit_record_dirs``) and is an instance of that stage
    (``expansion.recorded_instance_of``), sorted, with what its lock, read with ``foresee``
    (``instance_records``), and records hold as this scan read them. A lock or record that
    cannot be read proves nothing, so its stage's files stay. The removal reads each instance's
    lock, records and files again under the lock it takes on its outputs (``orphan_removal``),
    so nothing this scan read is passed to it."""
    infos = list(stages.values())
    files = instance_files(infos, default_state_dir=default_state_dir, view=lock.view_of(foresee))
    record_dirs = no_commit_record_dirs(infos, default_state_dir=default_state_dir)
    instances = dict[str, InstanceRecords]()
    for instance in sorted(set(files).union(record_dirs).difference(excluded)):
        stage = instance.rpartition("@")[0]
        state_dir = registry.get_stage_state_dir(stages[stage], default_state_dir)
        try:
            found = instance_records(
                lock.StageLock(instance, lock.get_stages_dir(state_dir)),
                record_dirs.get(instance, []),
                cache_dir=cache_dir,
                foresee=foresee,
            )
        except (exceptions.PivotError, state_mod.StateDBError, lmdb.Error, OSError):
            continue
        if found.membership == stage:
            instances[instance] = found
    return instances


def old_instances(
    stages: Mapping[str, registry.RegistryStageInfo],
    registered: Collection[str],
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    foresee: lock.ForeseenStores | None,
) -> dict[str, str]:
    """Each instance that a stage of ``stages``, none of them mapped, keeps from when it was,
    sorted, each mapped to that stage: each ``<stage>@<key>`` that keeps a file beside a lock
    (``instance_files``) or has a ``nocommit:`` record (``no_commit_record_dirs``), names no
    stage or template of ``registered`` (the pipeline's), and whose recorded membership names
    the stage (``expansion.recorded_instance_of``), each lock read with ``foresee``
    (``instance_records``). The run removes each before any stage (``orphan_removal``), refusing
    one whose records name a path no instance of the stage writes (``orphan_outputs``), and
    ``pivot status`` and ``pivot repro --dry-run`` name each first, by this one rule."""
    return _recorded_instances(
        stages,
        registered,
        default_state_dir=default_state_dir,
        cache_dir=cache_dir,
        foresee=foresee,
    )


KEY_LEFT_THE_PLAN = "whose key left the plan"
"""Why an instance of a template goes when its template expands, for a removal's warning."""


def no_longer_mapped(stage: str) -> str:
    """Why an instance that ``stage``, no longer mapped, keeps from when it was goes, for a
    removal's warning."""
    return f"an instance of '{stage}', which is no longer mapped"


@final
class RemovalWrites:
    """Each write point of a removal of instances no plan holds, one method each, in the one
    sequence the run's engine and each prediction's walk take (``orphans_to_remove``,
    ``orphan_removal``): made, as the run makes it, or foreseen (the walk's ``foresight``
    given), as a prediction checks it.

    A foreseen write makes nothing: it raises the error the write meets as reads tell, so the
    removal ends where and as the run's ends, with the run's warning. What only the write tells
    (another writer holding the database past the wait, a full disk or database, a change
    between the read and the write) is the run's alone. A foreseen lock holds nothing and waits
    for no other process. Each foreseen write reads the workspace through the walk's view
    (``view``, ``settle.Foresight.workspace``), and each entry the foreseen removal of the
    outputs or of the files deletes before whatever it meets next joins that view as it is
    deleted, with each write bit its chmods set, as the run keeps them."""

    def __init__(
        self,
        store: store_mod.WorkspaceStore,
        *,
        stop: threading.Event | None = None,
        foresight: settle.Foresight | None,
    ) -> None:
        self._store: store_mod.WorkspaceStore = store
        self._stop: threading.Event | None = stop
        self._foresight: settle.Foresight | None = foresight

    @property
    def _foreseen(self) -> cache.ForeseenRestores | None:
        """The walk's foreseen restores, a prediction's; None for the run."""
        return None if self._foresight is None else self._foresight.restores

    @property
    def view(self) -> state_dir_mod.View:
        """How the removal's checks read the workspace: the walk's view, a prediction's, else the
        disk."""
        return workspace.DISK if self._foreseen is None else self._foreseen.workspace

    def lock_stores(self) -> lock.ForeseenStores | None:
        """How the removal's lock reads keep the listings a lock an older pivot wrote holds
        inline (``lock.StageLock.read``): the run's store them in the cache and read the disk
        (None); a prediction's are its walk's (``settle.Foresight.lock_stores``)."""
        return None if self._foresight is None else self._foresight.lock_stores()

    def hold(
        self, lock_dir: pathlib.Path, requests: list[artifact_lock.LockRequest]
    ) -> contextlib.AbstractContextManager[object]:
        """Hold the artifact locks of ``requests`` in ``lock_dir``
        (``artifact_lock.LocalFlockLockService.acquire_many``; once the run's ``stop`` is set, a
        wait for them ends with ``exceptions.RunStopped``). Foreseen: the error taking them meets
        (``artifact_lock.acquire_problem``), raised, and nothing held."""
        if self._foreseen is None:
            return artifact_lock.LocalFlockLockService(lock_dir).acquire_many(
                requests, stop=self._stop
            )
        problem = artifact_lock.acquire_problem(lock_dir, requests, self._foreseen.workspace)
        if problem is not None:
            raise problem
        return contextlib.nullcontext()

    def remove_outputs(self, instance: str, removal: OrphanRemoval) -> None:
        """Remove the outputs of ``instance`` that ``removal`` names, in order
        (``WorkspaceStore.remove_outputs``, which checks each again just before it removes it),
        forgetting the directories the run remembers (``config.forget_made_dirs``) before each
        removal and once the last ends or one fails: each can take one, and the next makes the
        directory of its restore lock through what the run remembers. Foreseen:
        ``WorkspaceStore.remove_outputs_problem``, raised, each entry it deletes before joining
        the view as it goes."""
        if self._foreseen is None:
            try:
                for path in removal.paths:
                    config.forget_made_dirs()
                    self._store.remove_outputs(
                        instance, [path], removal.claims, state_dir=removal.state_dir
                    )
            finally:
                config.forget_made_dirs()
            return
        problem = self._store.remove_outputs_problem(
            instance,
            removal.paths,
            removal.claims,
            foreseen=self._foreseen,
            state_dir=removal.state_dir,
        )
        if problem is not None:
            raise problem

    def clear_record(self, instance: str, state_dir: pathlib.Path) -> None:
        """Clear the ``nocommit:`` record of ``instance`` in the state database of
        ``state_dir`` (``state.StateDB``). Foreseen: ``state.StateDB.write_problem``, raised."""
        if self._foreseen is None:
            with state_mod.StateDB(state_dir) as state_db:
                state_db.apply_deferred_writes(
                    instance, types.DeferredWrites(clear_no_commit_record=True)
                )
            return
        problem = state_mod.StateDB.write_problem(state_dir, self._foreseen.workspace)
        if problem is not None:
            raise problem

    def remove_files(self, files: list[pathlib.Path]) -> None:
        """Unlink ``files`` in order, passing over one already gone
        (``lock.remove_stage_files``). Foreseen: each unlink as reads tell
        (``removal.plain_unlink_problem``), the first error raised, each file unlinked before it
        joining the view, so a later read, such as the report of the lock files left, finds it
        gone as the run leaves it."""
        if self._foreseen is None:
            lock.remove_stage_files(files)
            return
        view = self._foreseen.workspace
        for path in files:
            present = view.lexists(path)
            problem = removal_mod.plain_unlink_problem(path, view)
            if problem is not None:
                raise problem
            if present:
                view.remove([path])


@contextlib.contextmanager
def orphans_to_remove(  # noqa: PLR0913 - the template and its plan beside where its files are
    template: registry.MapTemplate,
    producer: registry.RegistryStageInfo,
    planned: Collection[str],
    current: Callable[[], list[tuple[str, str]]],
    *,
    writes: RemovalWrites,
    removes: bool,
    project_root: pathlib.Path,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
) -> Iterator[list[str]]:
    """The instances of ``template`` the run that expands it removes, sorted, given while READ
    on its source, a directory output of ``producer``, is held: each orphaned instance
    (``orphaned_instances``) whose key is neither among ``planned``, the instances of the keys of
    the listing it expanded from, nor in its producer's listing as ``current`` reads it then.
    Each goes, or stays, by ``orphan_removal``. The one rule the run's engine and each
    prediction's walk follow when a template expands; where the run removes nothing (``removes``
    False: ``--no-commit``, which commits no lock), none.

    ``writes`` holds that READ in the producer's state directory (``RemovalWrites.hold``), the
    lock a run writing the directory holds: the run's takes it, kept until the caller's removals
    end, since another run that wrote the producer since this one read it may have brought a key
    back; a prediction's foresees it and ``current`` reads the producer's lock as its walk
    decided it. Both are asked only where an instance outside ``planned`` is orphaned. A lock
    that cannot be taken (``OSError``), or a lock or listing ``current`` cannot read, removes
    nothing, with a warning in the words of a listing that cannot be looked up: this read decides
    removal alone, after the template expanded. ``exceptions.RunStopped``, which the run's hold
    raises once the run stops, passes. The scans read each instance's lock as ``writes`` reads
    one (``RemovalWrites.lock_stores``), a prediction's keeping an older pivot's inline listings
    in its walk's model of the cache."""
    name = template["info"]["name"]
    if not removes or not orphaned_instances(
        template,
        planned,
        default_state_dir=default_state_dir,
        cache_dir=cache_dir,
        foresee=writes.lock_stores(),
    ):
        yield []
        return
    source = template["source"]
    output = next(out for out in producer["outs"] if out.identity == source)
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(
                writes.hold(
                    registry.get_stage_state_dir(producer, default_state_dir) / "locks",
                    artifact_lock.expand_lock_requests({"source": output}, [], project_root),
                )
            )
        except OSError as error:
            keys = None
            _keep_every_instance(template, expansion.lookup_refusal_reason(producer["name"], error))
        else:
            keys = _current_keys(template, current)
        yield (
            []
            if keys is None
            else list(
                orphaned_instances(
                    template,
                    {*planned, *expansion.listed_instances(name, keys)},
                    default_state_dir=default_state_dir,
                    cache_dir=cache_dir,
                    foresee=writes.lock_stores(),
                )
            )
        )


def _current_keys(
    template: registry.MapTemplate, current: Callable[[], list[tuple[str, str]]]
) -> list[tuple[str, str]] | None:
    """The keys ``current`` reads of ``template``'s source; None, with a warning, where its lock
    or listing cannot be read."""
    source = template["source"]
    try:
        return current()
    except exceptions.PivotError as error:
        why = expansion.refusal_reason(source, error)
    except OSError as error:
        why = expansion.lookup_refusal_reason(source.producer, error)
    _keep_every_instance(template, why)
    return None


def _keep_every_instance(template: registry.MapTemplate, why: str) -> None:
    """Warn that the expansion of ``template`` removes none of its instances, for ``why``."""
    _logger.warning(
        "Cannot remove the instances of '%s' %s: %s",
        template["info"]["name"],
        KEY_LEFT_THE_PLAN,
        why,
    )


class OrphanRemoval(NamedTuple):
    """What the removal of one instance no plan holds deletes (``orphan_removal``)."""

    paths: list[pathlib.Path]
    """Each workspace path of its outputs, absolute, sorted: the run removes them in this order,
    and a prediction foresees them in it, whatever the process's string hashing
    (``PYTHONHASHSEED``), so a removal that fails partway leaves the same outputs in both."""
    claims: ownership.StageClaims
    """Its claims on the ``*.pvt`` files in those outputs, which the removal's checks take as its
    own (``ownership.stage_members``)."""
    record_dirs: list[pathlib.Path]
    """Each state directory whose ``nocommit:`` record of it goes."""
    files: list[pathlib.Path]
    """Its locks, listings and restart proofs, every lock last (``instance_files``)."""
    state_dir: pathlib.Path
    """Its stage's state directory, which holds its lock, the artifact locks of its outputs and
    each output's restore lock."""


def orphan_removal(  # noqa: PLR0913 - the instance beside the run's locks and writes
    info: registry.RegistryStageInfo,
    instance: str,
    why: str,
    *,
    writes: RemovalWrites,
    project_root: pathlib.Path,
    cache_dir: pathlib.Path,
    default_state_dir: pathlib.Path,
    published: cache.Published,
) -> OrphanRemoval | None:
    """What the removal of ``instance``, an instance of ``info``'s stage that no plan holds,
    deletes, deleted through ``writes`` (``_delete``): the run's writes, or a prediction's
    foresight of them, which writes nothing and raises the first problem those writes meet. One
    whose key left the plan of a mapped stage (``info`` the template's, ``why``
    ``KEY_LEFT_THE_PLAN``), or one a stage that is no longer mapped keeps from when it was
    (``no_longer_mapped``). The one decision and the one sequence of writes the run's engine and
    each prediction's walk take for each such instance.

    It holds WRITE on the instance's outputs (``RemovalWrites.hold``), the lock a run writing
    them holds, so a run of an older plan still writing the instance finishes first and the
    outputs it wrote go too. Under that lock it reads the lock and the records of every state
    directory again, and keeps the instance when they no longer name ``info``'s stage
    (``expansion.recorded_instance_of``): a ``--no-commit`` run of a variant of the same name,
    between the scan and the lock, makes these files that variant's. It lists the instance's
    files under the lock too, so a lock or listing written since the scan goes with them. Each
    read of its lock keeps the listings an older pivot's lock holds inline as ``writes`` keeps
    them (``RemovalWrites.lock_stores``: a prediction's, in its walk's model of the cache). Its
    outputs go at the paths its lock and ``nocommit:`` records prove it wrote
    (``orphan_outputs``). An output holding a user's file
    (``ownership.refuse_output_replacements``, each output's own ``*.pvt`` files being members of
    its claims, every ``*.pvt`` read as ``published`` leaves the cache), a legacy record with no
    paths, a lock or record that cannot be read, a lock that cannot be taken or a write that fails
    keeps the instance, with a warning: None. ``exceptions.RunStopped``, which the run's hold
    raises once the run stops, passes, and the instance stays."""
    of = info["name"]
    state_dir = registry.get_stage_state_dir(info, default_state_dir)
    stage_lock = lock.StageLock(instance, lock.get_stages_dir(state_dir))
    record_dirs = state_dir_mod.readable_state_dirs(state_dir)
    try:
        before = instance_records(
            stage_lock,
            record_dirs,
            cache_dir=cache_dir,
            foresee=writes.lock_stores(),
        )
        requests = [
            artifact_lock.LockRequest(
                key=types.identity_key(identity), mode=artifact_lock.LockMode.WRITE
            )
            for identity in orphan_outputs(instance, before.lock_data, before.records.values())
        ]
        with writes.hold(state_dir / "locks", requests):
            found = instance_records(
                stage_lock,
                record_dirs,
                cache_dir=cache_dir,
                foresee=writes.lock_stores(),
            )
            if found.membership != of:
                _logger.info(
                    "Keeping '%s', %s: what it records now names no instance of '%s'",
                    instance,
                    why,
                    of,
                )
                return None
            removal = _removal_of(
                instance,
                stage_lock,
                found,
                files=instance_files(
                    [info], default_state_dir=default_state_dir, view=writes.view
                ).get(instance, []),
                state_dir=state_dir,
                project_root=project_root,
                cache_dir=cache_dir,
                published=published,
                view=writes.view,
            )
            _delete(instance, removal, writes)
            return removal
    except (exceptions.PivotError, state_mod.StateDBError, OSError) as exc:
        _logger.warning("Cannot remove '%s', %s: %s", instance, why, exc)
    return None


def _delete(instance: str, removal: OrphanRemoval, writes: RemovalWrites) -> None:
    """Delete what ``removal`` of ``instance`` names, through ``writes``: its outputs, then every
    ``nocommit:`` record, then its listings, restart proof and lock, the lock last, so a removal
    cut short leaves what names the instance to the next run. The cache keeps every object."""
    writes.remove_outputs(instance, removal)
    for state_dir in removal.record_dirs:
        writes.clear_record(instance, state_dir)
    writes.remove_files(removal.files)


def _removal_of(  # noqa: PLR0913 - what the instance records beside where its files are
    instance: str,
    stage_lock: lock.StageLock,
    found: InstanceRecords,
    *,
    files: list[pathlib.Path],
    state_dir: pathlib.Path,
    project_root: pathlib.Path,
    cache_dir: pathlib.Path,
    published: cache.Published,
    view: state_dir_mod.View,
) -> OrphanRemoval:
    """What removing ``instance``, whose lock is ``stage_lock`` and whose stage keeps its state in
    ``state_dir``, deletes by what it records (``found``), its ``files`` beside its lock among it,
    its outputs' check reading the workspace through ``view`` (the walk's, as the run's writes
    before the removal leave it; the disk for the run).

    Raises:
        ValidationError: A record with no paths, or one no output of it can have
            (``orphan_outputs``).
        OutputOwnershipError: An output holds a user's file.
    """
    lock_data, records = found.lock_data, found.records
    outputs = orphan_outputs(instance, lock_data, records.values())
    paths = _output_paths(outputs, project_root)
    committed_paths = dict[types.ArtifactIdentity, pathlib.Path]()
    locked = dict[pathlib.Path, types.HashInfo]()
    if lock_data is not None and "output_paths" in lock_data:
        for identity, path in lock_data["output_paths"].items():
            if identity in outputs:
                committed_paths[identity] = project_root / path
                locked[project_root / path] = lock_data["output_hashes"][identity]
    claims = ownership.stage_claims(
        project_root,
        locked,
        types.NoCommitRecord(
            pvt_members={
                path: hash_
                for record in records.values()
                if "pvt_members" in record
                for path, hash_ in record["pvt_members"].items()
            }
        ),
        cache_dir=cache_dir,
        listing_readers=ownership.lock_listing_readers(
            stage_lock, lock_data, committed_paths, cache_dir, published=published, view=view
        ),
        published=published,
        view=view,
    )
    ownership.refuse_output_replacements(
        project_root,
        [ownership.stage_output(ownership.normalized(path), instance) for path in paths],
        lambda path: ownership.stage_members(path, claims),
        published=published,
        view=view,
    )
    return OrphanRemoval(paths, claims, list(records), files, state_dir)


def orphan_reason(pipeline: registry.PipelineLike, stage: str) -> str:
    """Why an instance of ``stage`` is orphaned, in the one wording ``pivot status`` and
    ``pivot repro --dry-run`` use: its key left the listing of mapped stage ``stage``'s source
    (``orphaned_instances``), or ``stage`` is no longer mapped (``old_instances``)."""
    if stage in pipeline.list_templates():
        source = pipeline.get_template(stage)["source"]
        return f"its key left the listing of '{types.identity_key(source)}'"
    return f"'{stage}' is no longer mapped"
