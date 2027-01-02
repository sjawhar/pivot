"""Commit current workspace state for pipeline stages.

Computes hashes from current disk state, writes lock files, caches outputs,
and updates StateDB. Used by `pivot commit` to record state after running
stages with --no-commit or making manual edits.
"""

from __future__ import annotations

import functools
import logging
import os
import pathlib
from typing import TYPE_CHECKING, Any, NamedTuple

from pivot import (
    config,
    decision_inputs,
    display,
    exceptions,
    explain,
    lock_record,
    parameters,
    project,
    reads,
    registry,
    run_history,
    skip,
    stage_code,
    types,
    undeclared,
)
from pivot import fingerprint as fingerprint_mod
from pivot import state_dir as state_dir_mod
from pivot.executor import settle
from pivot.storage import artifact_lock, cache, disk, listing, lock, naming, stage_files
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import ArtifactTag, DeferredWrites, HashInfo, LockData

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)


def commit_stages(
    pipeline: registry.PipelineLike,
    stage_names: list[str] | None = None,
    force: bool = False,
    *,
    stale_only: bool = False,
    warn_left_out_symlinks: bool = True,
    fingerprinting: threading.Lock | None = None,
) -> tuple[list[str], list[str]]:
    """Commit current workspace state for stages.

    Hashes current deps and outputs on disk, writes lock files, caches outputs,
    and updates StateDB.

    Note: Commits are NOT atomic across stages. If a later stage fails, earlier
    stages' lock files and cache entries remain written.

    Args:
        pipeline: The pipeline whose stages are committed.
        stage_names: Specific stages to commit. None means each stage whose decision from the
            workspace as it stands, each stage decided alone, is not skip or restore, and each
            skipped or restored stage whose outputs a ``--no-commit`` run wrote (its
            ``nocommit:`` record); a stage whose decision is cannot_run fails, with its reason.
        force: If True, commit even if lock file is unchanged.
        stale_only: Commit only those of ``stage_names`` that None would commit: ``pivot
            commit`` commits the instances of mapped stages (``Pipeline.map``) this way once
            their producers are committed.
        warn_left_out_symlinks: Log the warning naming symlinks a directory output leaves
            out. A quiet command turns it off.
        fingerprinting: Held around each stage's fingerprint alone, where given
            (``engine.Engine.fingerprinting``).

    Returns:
        Tuple of (committed, failed) stage name lists.

    A library caller's commit holds one state-directory record, started with the directories
    the pipeline resolved when it loaded (``state_dir.entry_invocation``), so its locks, its
    database writes and its fingerprints use the directory its stages' locks are in. Where a run
    refuses before any stage on that state directory, the commit refuses with the same error
    before it records any stage (``state_dir.start_refusal``), and so where this user cannot
    write the state database there, or its filesystem refuses the ``flock()`` every write takes
    (``state.open_state_database``).
    """
    with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
        return _commit_stages(
            pipeline,
            stage_names,
            force,
            stale_only=stale_only or stage_names is None,
            warn_left_out_symlinks=warn_left_out_symlinks,
            fingerprinting=fingerprinting,
        )


def _commit_stages(
    pipeline: registry.PipelineLike,
    stage_names: list[str] | None,
    force: bool,
    *,
    stale_only: bool,
    warn_left_out_symlinks: bool,
    fingerprinting: threading.Lock | None,
) -> tuple[list[str], list[str]]:
    state_dir_mod.require_usable_state_dir(project.get_project_root())
    default_state_dir = config.locate_state_dir()
    state_mod.open_state_database(default_state_dir, writes=True)
    all_stage_names = pipeline.list_stages()

    # Resolve target stages
    if stage_names is not None:
        registered = set(all_stage_names)
        unknown = [s for s in stage_names if s not in registered]
        if unknown:
            raise exceptions.StageNotFoundError(unknown, available_stages=all_stage_names)
        targets = stage_names
    else:
        targets = all_stage_names

    project_root = project.get_project_root()
    store = store_mod.WorkspaceStore(
        project_root=project_root,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
        cache_dir=config.get_cache_dir() / "files",
        checkout_modes=config.get_checkout_mode_order(),
    )

    committed = list[str]()
    failed = list[str]()
    # As the run loads it: a value one stage's params class rejects fails that stage alone
    overrides = parameters.load_params_yaml(pipeline, validate_values=False, foresee=None)

    state_dbs = decision_inputs.StateDBs()
    asker = undeclared.asker(project_root, store, pipeline)

    try:
        for stage_name in targets:
            stage_info = pipeline.get_stage(stage_name)
            stage_state_dir = registry.get_stage_state_dir(stage_info, default_state_dir)
            step = decision_inputs.Step(
                stage_name,
                store=store,
                state_dir=stage_state_dir,
                project_root=project_root,
                force=force,
            )
            checked = step.run(
                functools.partial(
                    _check,
                    step,
                    pipeline,
                    stage_info,
                    overrides=overrides,
                    open_db=state_dbs.write,
                    stale_only=stale_only,
                    fingerprinting=fingerprinting,
                ),
                _refused,
            )
            if checked is None:
                continue
            if isinstance(checked, str):
                # A fingerprint's error already names the stage this line names
                logger.error(
                    "Stage '%s': %s — skipping",
                    stage_name,
                    fingerprint_mod.without_stage_prefix(checked, stage_name),
                )
                failed.append(stage_name)
                continue
            fingerprint = checked.prepared.code.manifest
            stage_db = checked.stage_db
            current_params = checked.params
            dep_hashes = checked.dep_hashes
            hashed_dirs = checked.hashed_dirs
            dep_hashes_by_identity = {
                types.identity_from_key(key): info for key, info in dep_hashes.items()
            }
            stage_outs = stage_info["outs"]
            production_lock = checked.stage_lock
            previous_lock = checked.previous_lock
            # A --no-commit run left a record of the code it ran on which inputs; it decides once
            # the outputs are hashed, so a stage with one is never skipped by its lock
            # (``_check``). The run writes its keys together and the reader drops a malformed key
            # on its own, so a record without the manifest and the output hashes (one holding
            # only another feature's key) decides nothing. The run's outputs and inputs are each
            # taken by hash and executable bit (``_recorded_hashes_and_bits``). A record an older
            # Pivot wrote holds no inputs or no bits (``run_lacks``): its outputs are matched by
            # their bytes alone, and they cannot be checked against the inputs of now.
            run_record = checked.run_record
            run_manifest: dict[str, str] | None = None
            run_outputs: dict[str, types.HashAndBit] | None = None
            run_inputs: tuple[dict[str, types.HashAndBit], dict[str, object]] | None = None
            run_lacks: str | None = None
            if (
                run_record is not None
                and "code_manifest" in run_record
                and "output_hashes" in run_record
            ):
                run_manifest = run_record["code_manifest"]
                dep_bits = run_record["dep_isexec"] if "dep_isexec" in run_record else None
                output_bits = run_record["output_isexec"] if "output_isexec" in run_record else None
                run_outputs = _recorded_hashes_and_bits(run_record["output_hashes"], output_bits)
                if "dep_hashes" not in run_record or "params" not in run_record:
                    run_lacks = "holds no inputs"
                elif dep_bits is None or output_bits is None:
                    run_lacks = "holds no executable bits"
                else:
                    run_inputs = (
                        _recorded_hashes_and_bits(run_record["dep_hashes"], dep_bits),
                        run_record["params"],
                    )
            # The stage's own *.pvt files are the ones its lock or its nocommit: record lists.
            # Every other *.pvt in an output is a user's: the commit refuses before it would
            # claim one, so a later run cannot delete it as the stage's.
            claims = stage_files.stage_claims(
                store,
                stage_outs,
                previous_lock,
                run_record,
                project_root,
                stage_lock=production_lock,
                published=cache.Published(store.cache_dir),
                view=disk.DISK,
            )

            # 5. Hash and publish every output before the naming unit, so a large output's
            # reading and copying holds no lock a waiting collection would turn into a stall for
            # every other commit on the cache.
            prepared = dict[
                types.ArtifactIdentity,
                tuple[pathlib.Path, types.FileHash | listing.HashedDirectory],
            ]()
            hashed_files = dict[str, os.stat_result]()
            output_failed = False
            for out in stage_outs:
                identity_key = types.identity_key(out.identity)
                out_path = store.resolve_display_path(out)
                try:
                    prepared[out.identity] = (
                        out_path,
                        store.prepare_commit(
                            out,
                            out_path,
                            state_dir=default_state_dir,
                            warn_left_out_symlinks=warn_left_out_symlinks,
                            hashed_dirs=hashed_dirs,
                            hashed_files=hashed_files,
                            claims=claims,
                        ),
                    )
                except (exceptions.OutputOwnershipError, exceptions.CacheError, OSError) as exc:
                    logger.error(
                        "Stage '%s': %s", stage_name, _output_failure(identity_key, out_path, exc)
                    )
                    output_failed = True
                    break

            if output_failed:
                failed.append(stage_name)
                continue

            # The outputs on disk are the ones a --no-commit run wrote: they came from the inputs
            # it read, so a lock may record them only with those inputs. An input or param that
            # changed since refuses the stage, before the unit, so nothing names these outputs,
            # as does a record that holds no inputs or no executable bits to check. Unless the
            # record is stale (its inputs or its code are not the ones on disk now; a run that
            # skips the stage from its lock leaves an earlier run's record) and the previous lock
            # records these same outputs with the inputs of now: the lock then certifies where the
            # outputs came from, so the stage commits with its code manifest and reads, which
            # retires the record; running it again would only skip it again. A record of the
            # inputs and code on disk now is where the outputs came from, and is recorded as it
            # is. Outputs and inputs compare by hash and executable bit, so a `chmod` of an input
            # since the run is an input change, and one of an output makes the outputs others than
            # the run wrote (the "trust me" commit below records the bit on disk).
            output_hashes_and_bits = {
                types.identity_key(identity): types.hash_and_bit(
                    hashed["record"] if "listing" in hashed else hashed
                )
                for identity, (_, hashed) in prepared.items()
            }
            current_deps = {key: types.hash_and_bit(info) for key, info in dep_hashes.items()}
            lock_records_these = (
                previous_lock is not None
                and not lock_record.param_changes(previous_lock["params"], current_params)
                and not lock_record.other_files(
                    _hashes_and_bits(previous_lock["dep_hashes"]), current_deps
                )
                and not lock_record.other_files(
                    _hashes_and_bits(previous_lock["output_hashes"]), output_hashes_and_bits
                )
            )
            # The run's record names these outputs: each key with its bytes and, where the record
            # holds the bit, its executable bit (``types.bits_agree``)
            run_wrote_these = run_outputs is not None and not lock_record.other_files(
                run_outputs, output_hashes_and_bits, bits_known=False
            )
            writer_manifest = run_manifest if run_wrote_these else None
            run_reads = (
                run_record["reads"] if run_record is not None and "reads" in run_record else []
            )
            lock_reads = (
                previous_lock["reads"]
                if previous_lock is not None and "reads" in previous_lock
                else []
            )
            writer_reads = run_reads
            if writer_manifest is not None:
                changed = list[str]()
                if run_inputs is not None:
                    run_deps, run_params = run_inputs
                    changed = lock_record.other_files(run_deps, current_deps)
                    changed += [
                        f"params.{change['key']}"
                        for change in lock_record.param_changes(run_params, current_params)
                    ]
                fresh = (
                    run_inputs is not None
                    and not changed
                    and not lock_record.code_changes(
                        skip.strip_rerun_marks(writer_manifest), fingerprint
                    )
                )
                if not fresh and previous_lock is not None and lock_records_these:
                    # A mark only adds reruns: keep the run's when its static code is the lock's.
                    writer_manifest = skip.carry_rerun_marks(
                        writer_manifest, previous_lock["code_manifest"]
                    )
                    writer_reads = lock_reads
                elif run_lacks is not None:
                    logger.error(
                        "Stage '%s': its --no-commit record %s (an older Pivot wrote it), so its "
                        + "outputs cannot be checked against the inputs of now; run it again — "
                        + "skipping",
                        stage_name,
                        run_lacks,
                    )
                    failed.append(stage_name)
                    continue
                elif changed:
                    logger.error(
                        "Stage '%s': inputs changed since the --no-commit run that wrote its "
                        + "outputs: %s; run it again — skipping",
                        stage_name,
                        ", ".join(changed),
                    )
                    failed.append(stage_name)
                    continue

            # The "trust me" commit records the fingerprint. Only a run's import hook sees an
            # import the fingerprint does not cover, or a module whose source pivot cannot read,
            # and which modules a run imports can depend on its inputs; and only a run sees that
            # an input changed while it read it. The previous lock and the
            # --no-commit record each speak for a run of their own static code on their own
            # inputs: when either is of the code and the inputs now, the commit keeps its marks.
            # When neither is, and one holds such a mark for other code, nothing can say whether
            # it applies to the code now, and the bare fingerprint would let an edit to a module
            # only that run saw serve these outputs as cached. Refuse the stage before the unit
            # instead: a run decides its marks afresh. A manifest that already carries such a mark
            # reruns the stage anyway. An `edited-source:` mark alone refuses nothing: it says
            # only that the run's modules changed after pivot loaded them, and a run in a new
            # pivot process would record the same fingerprint without it. A lock of the code
            # now on other inputs, with no mark anywhere, commits unmarked: no run saw the code now
            # on the inputs now, so there is no mark to keep (a stated limit).
            lock_manifest = previous_lock["code_manifest"] if previous_lock is not None else None
            carried = skip.carry_rerun_marks(
                run_manifest, skip.carry_rerun_marks(lock_manifest, fingerprint)
            )
            of_the_code_and_inputs_now = (
                previous_lock is not None
                and _is_of(
                    fingerprint,
                    current_params,
                    previous_lock["code_manifest"],
                    previous_lock["params"],
                )
                and not lock_record.other_files(
                    _hashes_and_bits(previous_lock["dep_hashes"]), current_deps
                )
            ) or (
                run_manifest is not None
                and run_inputs is not None
                and _is_of(fingerprint, current_params, run_manifest, run_inputs[1])
                and not lock_record.other_files(run_inputs[0], current_deps)
            )
            if (
                writer_manifest is None
                and skip.run_only_mark_reason(carried) is None
                and not of_the_code_and_inputs_now
            ):
                refusal: tuple[str, str] | None = None
                for source, manifest in (
                    ("its lock records", lock_manifest),
                    ("its --no-commit record holds", run_manifest),
                ):
                    mark_reason = None if manifest is None else skip.run_only_mark_reason(manifest)
                    if mark_reason is not None:
                        refusal = (source, mark_reason)
                        break
                if refusal is not None:
                    logger.error(
                        "Stage '%s': its code changed since the run %s, which marked it to rerun "
                        + "(%s); committing these outputs would drop that mark; run it again "
                        + "— skipping",
                        stage_name,
                        *refusal,
                    )
                    failed.append(stage_name)
                    continue

            # A read by hash names nothing until a lock does: an object the run read (its
            # nocommit: record's, or the previous lock's that a trust-me commit keeps) may have
            # left the cache since. Fetch each again before the unit (no download inside one);
            # inside it, the reads the lock will record must be in the cache.
            fetches = reads.Recording(store.cache_dir)
            unfetched = reads.fetch_missing([*run_reads, *lock_reads], fetches)

            # 6. Under the naming lock (shared), the naming step only: re-check and link each
            # output (an object a collection removed since is published again), record its
            # materialized file hash, then write the lock and the listings that name them.
            with naming.naming_unit(
                config.get_cache_dir(), project=(project_root, config.get_state_dir())
            ):
                output_hashes_by_key = dict[str, HashInfo]()
                output_hashes_by_identity = dict[types.ArtifactIdentity, HashInfo]()
                output_paths_by_identity = dict[types.ArtifactIdentity, str]()
                file_hash_entries = list[types.FileHashEntry]()
                for out in stage_outs:
                    identity_key = types.identity_key(out.identity)
                    out_path, hashed = prepared[out.identity]
                    try:
                        hash_info = store.finish_commit(
                            out, out_path, hashed, state_dir=default_state_dir, claims=claims
                        )
                        file_hash_entries.extend(
                            cache.deferred_file_hash_entries(
                                cache.known_file_hashes(
                                    out_path,
                                    hash_info,
                                    hashed_dirs[hash_info["hash"]]["listing"]
                                    if types.is_dir_hash(hash_info)
                                    else None,
                                    cache_dir=store.cache_dir,
                                    hashed=hashed_files,
                                )
                            )
                        )
                    except (exceptions.OutputOwnershipError, exceptions.CacheError, OSError) as exc:
                        logger.error(
                            "Stage '%s': %s",
                            stage_name,
                            _output_failure(identity_key, out_path, exc),
                        )
                        output_failed = True
                        break
                    output_hashes_by_key[identity_key] = hash_info
                    output_hashes_by_identity[out.identity] = hash_info
                    output_paths_by_identity[out.identity] = out_path.relative_to(
                        project_root
                    ).as_posix()

                if output_failed:
                    failed.append(stage_name)
                    continue

                # The outputs a --no-commit run wrote, on the inputs it read (checked above), came
                # from the code that run fingerprinted, which may differ from the code on disk now:
                # record that run's manifest, its marks included, and the objects it read by hash
                # (or, for a stale record, the previous lock's). Otherwise (no record, or outputs
                # edited since) record the outputs on disk against the current code, the "trust
                # me" commit. A run that executed code the fingerprint does not describe marked
                # its lock or its --no-commit record; committing outputs of the same static code
                # keeps those marks, so the stage is still not reusable. The previous lock's
                # `reads` stay only when it records this whole provenance: the same code, params,
                # dependencies and outputs. A changed input (a new pin) can leave the outputs'
                # bytes alone while naming other objects, and the old list would have status check
                # what the old pin named and never what the new one does; then no reads are
                # recorded, and only a fresh run or a matching --no-commit record records them.
                # A lock written before Pivot recorded executable bits holds none to compare, and
                # its `reads` stay while the bytes are the same.
                read_hashes = list[str]()
                if writer_manifest is not None:
                    code_manifest = writer_manifest
                    read_hashes = writer_reads
                else:
                    code_manifest = carried
                    if (
                        previous_lock is not None
                        and "reads" in previous_lock
                        and _is_of(
                            fingerprint,
                            current_params,
                            previous_lock["code_manifest"],
                            previous_lock["params"],
                        )
                        and not lock_record.input_changes(
                            previous_lock["dep_hashes"], dep_hashes_by_identity
                        )
                        and not lock_record.input_changes(
                            previous_lock["output_hashes"], output_hashes_by_identity
                        )
                    ):
                        read_hashes = previous_lock["reads"]
                reusable = skip.rerun_mark_reason(code_manifest) is None
                input_hash = run_history.stage_input_hash(
                    skip.strip_rerun_marks(code_manifest),
                    current_params,
                    stage_info["deps"].values(),
                    dep_hashes_by_identity,
                    stage_outs,
                )

                try:
                    reads.require_cached(read_hashes, fetches.cache_dir, unfetched)
                except exceptions.ObjectReadError as exc:
                    logger.error("Stage '%s': %s — skipping", stage_name, exc)
                    failed.append(stage_name)
                    continue

                # 7. Write production lock
                new_lock_data = LockData(
                    code_manifest=code_manifest,
                    params=current_params,
                    dep_hashes=dict(sorted(dep_hashes_by_identity.items())),
                    output_hashes=dict(sorted(output_hashes_by_identity.items())),
                    output_paths=output_paths_by_identity,
                )
                if read_hashes:
                    new_lock_data["reads"] = read_hashes
                if "instance_of" in stage_info:
                    new_lock_data["instance_of"] = stage_info["instance_of"]
                try:
                    production_lock.write(
                        new_lock_data,
                        hashed_dirs=hashed_dirs,
                        input_paths=stage_files.input_listing_paths(
                            stage_info["deps"], store, new_lock_data["dep_hashes"]
                        ),
                        cache_dir=store.cache_dir,
                        outs=stage_outs,
                    )
                except exceptions.InvalidPathError as exc:
                    logger.error("%s — skipping", exc)
                    failed.append(stage_name)
                    continue

            # 8. Update StateDB
            run_id = run_history.generate_run_id()

            # An unsafe fingerprint may match a run whose captured values differed, and a carried
            # rerun mark means the outputs came from code the fingerprint does not describe: never
            # file either. A carried mark also removes any entry an earlier run filed at this key.
            deferred = DeferredWrites(clear_no_commit_record=True)
            if asker is not None and store.cache_dir is not None:
                # A person vouches for this result, whatever the run that made it used
                asker.keep(
                    store.cache_dir,
                    undeclared.use_of(input_hash, output_hashes_by_key, None),
                    stage_db,
                    file_hash_entries,
                )
            if reusable and not checked.prepared.code.unsafe_fingerprint:
                cached_paths = {
                    types.identity_key(out.identity)
                    for out in stage_outs
                    if out.tag is not ArtifactTag.METRIC
                }
                output_entries = [
                    run_history.output_hash_to_entry(path, oh)
                    for path, oh in output_hashes_by_key.items()
                    if path in cached_paths
                ]
                if output_entries:
                    deferred["run_cache_input_hash"] = input_hash
                    deferred["run_cache_entry"] = run_history.RunCacheEntry(
                        run_id=run_id,
                        output_hashes=output_entries,
                    )
                    if read_hashes:
                        deferred["run_cache_entry"]["reads"] = read_hashes
            if not reusable:
                deferred["run_cache_delete_input_hashes"] = [input_hash]
            if file_hash_entries:
                deferred["file_hash_entries"] = file_hash_entries
            if fetched := fetches.fetched():
                deferred["remote_hashes"] = fetched

            stage_db.apply_deferred_writes(stage_name, deferred)

            committed.append(stage_name)
    finally:
        state_dbs.close()

    return committed, failed


class _Checked(NamedTuple):
    """A stage the commit records, as its step read it (``_check``)."""

    prepared: stage_code.Prepared
    params: dict[str, Any]
    stage_db: state_mod.StateDB
    stage_lock: lock.StageLock
    previous_lock: LockData | None
    run_record: types.NoCommitRecord | None
    dep_hashes: dict[str, HashInfo]
    hashed_dirs: dict[str, listing.HashedDirectory]


def _check(  # noqa: PLR0913 - the stage's step beside where the commit reads it
    step: decision_inputs.Step,
    pipeline: registry.PipelineLike,
    stage_info: registry.RegistryStageInfo,
    *,
    overrides: parameters.ParamsOverrides,
    open_db: Callable[[pathlib.Path], state_mod.StateDB],
    stale_only: bool,
    fingerprinting: threading.Lock | None,
) -> _Checked | str | None:
    """The stage the commit records, through its step (``decision_inputs.Step``), opened as the
    run's settle opens it (``settle.open_step``), its state directory made by its database's open
    (``open_db``): the reason it refuses it, for a failed stage; or None for a stage it leaves as
    it is. Params that do not validate refuse it first, as they do in the run.

    A commit of the stale stages (``stale_only``) fails a stage where the run would take its
    artifact locks and could not (``settle.StepWrites.lock``, foreseen: it takes none), takes
    each refusal from the decision (``skip.decide``'s cannot_run, a restart proof and an output
    link it cannot read included), and leaves a stage the decision skips or restores, unless a
    ``--no-commit`` run's record is left for it, which only the outputs' hashes can settle. A
    commit of named stages asks no decision: it refuses only what it cannot record (params that
    do not validate, a missing or unreadable dependency). ``fingerprinting``, where given, is
    held around the stage's fingerprint alone (``commit_stages``)."""
    # The commit downloads nothing: its step reads the cache as it is
    published = cache.Published(step.store.cache_dir)
    opened = settle.open_step(
        step,
        None,
        functools.partial(
            stage_code.prepare_held,
            fingerprinting,
            pipeline,
            stage_info,
            overrides=overrides,
            project_root=step.project_root,
            foresee=None,
        ),
        None,
        published=published,
        view=disk.DISK,
    )
    params = opened.params
    if isinstance(params, skip.Decision):
        return params.reason
    stage_db = open_db(step.state_dir)
    hashed_dirs = dict[str, listing.HashedDirectory]()
    dep_hashes, missing, unreadable, _ = stage_files.hash_dependencies(
        stage_info["deps"],
        step.store,
        stage_db,
        hashed_dirs=hashed_dirs,
        published=published,
        view=disk.DISK,
    )
    run_record = stage_db.get_no_commit_record(step.name)
    if stale_only:
        stage = opened.prepared.stage
        settle.StepWrites(run=None, published=published, foresight=None).lock(
            step, stage, artifact_lock.LockMode.READ
        )
        decided = step.decide(
            stage,
            functools.partial(open_db, step.state_dir),
            known={types.identity_from_key(key): info for key, info in dep_hashes.items()},
            tracked=explain.UNTRACKED,
            published=published,
            foresee=None,
        )
        decision = decided.decision
        stage_lock, previous_lock = decided.stage_lock, decided.lock_data
        if decision.outcome == "cannot_run":
            return decision.reason
        records_a_run = (
            run_record is not None
            and "code_manifest" in run_record
            and "output_hashes" in run_record
        )
        if decision.outcome in ("skip", "restore") and not records_a_run:
            return None
    else:
        stage_lock, previous_lock = step.read_lock(None)
    if missing:
        return skip.missing_deps_reason(missing)
    if unreadable:
        return skip.unreadable_deps_reason(unreadable)
    return _Checked(
        opened.prepared,
        params,
        stage_db,
        stage_lock,
        previous_lock,
        run_record,
        dep_hashes,
        hashed_dirs,
    )


def _refused(decision: skip.Decision, error: Exception) -> str:
    """The reason a stage whose step failed is refused (``decision_inputs.Step.run``)."""
    del error
    return decision.reason


def _recorded_hashes_and_bits(
    hashes: dict[str, str], bits: dict[str, bool] | None
) -> dict[str, types.HashAndBit]:
    """Each entry of a ``--no-commit`` record's ``hashes`` by its hash and executable bit, from
    ``bits`` (its ``dep_isexec`` or ``output_isexec``): None for a key the map does not hold (a
    directory, whose listing holds its files' bits), and for every key without the map (a record
    an older Pivot wrote)."""
    return {
        key: (content_hash, None if bits is None or key not in bits else bits[key])
        for key, content_hash in hashes.items()
    }


def _hashes_and_bits(
    records: Mapping[types.ArtifactIdentity, HashInfo],
) -> dict[str, types.HashAndBit]:
    return {types.identity_key(one): types.hash_and_bit(info) for one, info in records.items()}


def _is_of(
    fingerprint: dict[str, str],
    params: dict[str, Any],
    run_manifest: dict[str, str],
    run_params: dict[str, Any],
) -> bool:
    """Whether a run was of the code and the params of now."""
    return not (
        lock_record.code_changes(skip.strip_rerun_marks(run_manifest), fingerprint)
        or lock_record.param_changes(run_params, params)
    )


def _output_failure(
    identity_key: str,
    out_path: pathlib.Path,
    exc: exceptions.OutputOwnershipError | exceptions.CacheError | OSError,
) -> str:
    """Describe why an output cannot be committed.

    A ``FileNotFoundError`` reports an output as missing if nothing stands at ``out_path`` or
    ``_missing_under`` identifies a missing path. The message names that path only when
    something stands at ``out_path`` and the path differs from ``out_path`` itself. A first
    path whose name is a restore staging name (``cache.is_restore_staging_name``, which a
    restore lock's name is not) is not named as a missing member: its gone directory may be
    named instead. Other ``FileNotFoundError`` cases report the error and its paths. A
    ``CacheError`` other than ``UnreadableLinkError``, which names its link, is reported after the
    output's key with its own message: a ``CacheModeCollisionError`` (no checkout mode can give a
    file the executable bit it needs from its cache object) names the file and the object.
    """
    if isinstance(exc, FileNotFoundError):
        missing = _missing_under(exc, out_path)
        output_stands = os.path.lexists(out_path)
        if missing is not None and missing != out_path and output_stands:
            return f"output missing: {identity_key} ({missing} is gone) — skipping"
        if missing is not None or not output_stands:
            return f"output missing: {identity_key} — skipping"
    if isinstance(exc, exceptions.OutputOwnershipError):
        return display.text_of(exc)
    if isinstance(exc, exceptions.UnreadableLinkError):
        return f"{exc} — skipping"
    return f"cannot commit output {identity_key}: {exceptions.describe_error(exc)} — skipping"


def _missing_under(exc: FileNotFoundError, out_path: pathlib.Path) -> pathlib.Path | None:
    """Identify the missing output path from ``exc``, or return None.

    For the first path, at or under ``out_path``: its directory when that directory is at or
    under ``out_path`` and gone (a member's directory that vanished, whether the error names the
    member, as a staged entry's replace does, or its restore staging name); else the path
    itself where it is gone and is no restore staging name. A replace whose staged source
    vanished names the member it replaces, which stands. Otherwise use the second path's
    directory only when the second path is at or under ``out_path`` and that directory is gone.
    """
    if _is_under(exc.filename, out_path):
        source = pathlib.Path(os.fsdecode(exc.filename))
        parent = source.parent
        if parent.is_relative_to(out_path) and not os.path.lexists(parent):
            return parent
        if not cache.is_restore_staging_name(source.name) and not os.path.lexists(source):
            return source
    if _is_under(exc.filename2, out_path):
        directory = os.path.dirname(os.fsdecode(exc.filename2))
        if not os.path.lexists(directory):
            return pathlib.Path(directory)
    return None


def _is_under(name: object, out_path: pathlib.Path) -> bool:
    """Whether ``name``, a path an ``OSError`` names, is ``out_path`` or a path under it."""
    return isinstance(name, str | bytes | os.PathLike) and pathlib.Path(
        os.fsdecode(name)
    ).is_relative_to(out_path)
