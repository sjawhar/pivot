"""Expanding mapped stages (``Pipeline.map``): the one rule a run and every command follow.

A template (``registry.MapTemplate``) stands for one instance per file of a directory output, its
source. It expands only when the source's producer is current, and then from the listing the
producer's lock records for that directory (``read_keys``): the listing committed beside the lock,
else the cache's object at the directory's hash (``listing.read``). Those are the bytes restore,
push and pull read, so a clone that holds the lock and its listing expands a template as the run
that wrote them did, whether or not the directory is on disk.

A run decides "current" as it goes: the producer ran or was skipped in it (``engine``). A command
decides it by the explain path ``status`` uses (``status.expand_current``): the producer's lock
matches and its outputs are on disk or in the cache, or a run-cache row restores it
(``skip.decide`` names it skip, restore or run_cache). A command that checks or moves what a pull
brings (``pivot verify --allow-missing``, the targets of ``pivot pull``, ``fetch`` and ``push``)
also counts current a producer whose outputs a pull restores from the remote.

An instance whose key that listing no longer holds is orphaned (``orphaned_instances``): its lock,
listings and outputs belong to no stage. The run that expands its template removes them, and each
prediction of the run decides the stages after it without them, by one decision
(``orphans_to_remove``, ``orphan_removal``); before it, ``pivot status`` lists the instance and
``pivot repro --dry-run`` names it. A template that does not expand removes nothing, since no plan
is known for it. An instance a stage keeps from when it was mapped is orphaned too, once the
pipeline registers that stage under the same name with no ``pipeline.map`` (``old_instances``): a
run of that stage removes it before any stage, by the same decision.
Either way, a leftover is an instance only when its lock and every ``nocommit:`` record of it
name the mapped stage in ``instance_of``, which every writer of an instance's lock and record
writes from the registration (``recorded_instance_of``); one that names none, or where they
disagree, is a removed stage's.
"""

from __future__ import annotations

import contextlib
import logging
import os
import pathlib
from typing import TYPE_CHECKING, NamedTuple, TypedDict

import lmdb

from pivot import (
    display,
    exceptions,
    incremental_checks,
    names,
    path_policy,
    project,
    registry,
    types,
)
from pivot import state_dir as state_dir_mod
from pivot.storage import artifact_lock, cache, listing, lock, ownership
from pivot.storage import state as state_mod

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    from pivot.explain import ResolvedListingLookup
    from pivot.storage import store as store_mod


_logger = logging.getLogger(__name__)


class MissingListing(NamedTuple):
    """A directory listing that neither the committed file, the cache nor a pull dry run's
    ``fetched`` holds (``Expansion["listings"]``)."""

    record: types.DirHash
    """The directory's record: the cache object at its hash is the listing a pull fetches."""
    recorded_by: str
    """The words for hash, count and size refusals: ``listing.RUN_CACHE_ROW_RECORDS`` for a
    producer the run-cache walk resolved from a row, else ``listing.LOCK_OR_PVT_RECORDS``."""


class Expansion(TypedDict):
    """What expanding a pipeline's templates gave.

    Attributes:
        expanded: Each expanded template's instances, in key order.
        listed: Each template of ``expanded`` with the instance of each key its producer's
            listing holds, in key order: an instance of the template that is not one of them is
            orphaned (``orphaned_instances``). ``expanded`` holds the same instances unless a
            run's ``checks`` kept some keys alone (``plan_instances``: a run whose targets name
            instances adds those alone).
        not_expanded: Each template left unexpanded, with why.
        listings: For a template whose producer is current but whose listing neither the
            committed file nor the cache holds, its record and recorder (``MissingListing``).
            A pull fetches the cache object at the record's hash before it expands again.
        refused: Each template of ``not_expanded`` that a refusal left unexpanded (a listing
            that cannot be read, a file whose key cannot name a stage, a refusal of
            ``plan_instances``, an instance another stage's name or output path holds); its
            reason is the one ``not_expanded`` gives. With a run's ``checks`` and, for a
            ``--no-commit`` run, its ``workspace``, these are the templates that run fails, with
            the reasons it gives: it skips the same producers, reads the keys read here, and plans
            and adds the instances as here. A template mapped over the instances of one of them,
            directly or through other templates, is not in it: the run blocks that template.
    """

    expanded: dict[str, list[str]]
    listed: dict[str, list[str]]
    not_expanded: dict[str, str]
    listings: dict[str, MissingListing]
    refused: set[str]


def empty_expansion() -> Expansion:
    """The expansion of no template."""
    return Expansion(expanded={}, listed={}, not_expanded={}, listings={}, refused=set[str]())


class InstanceChecks(NamedTuple):
    """What a run checks a template's instances against before it adds them
    (``plan_instances``). The run (``engine``) builds one from its targets and its start, each
    prediction of the run takes the same from the same start, and ``pivot status`` builds one
    that refuses nothing (``refuses``)."""

    wanted: dict[str, dict[str, set[str]]]
    """The keys each template expands when the run's targets name instances, each with the
    targets that need it (``mapped_targets``); a template it does not hold expands every key."""
    missing_tracked: ownership.MissingTracked
    """The tracked files the run start left missing for the stages that read them, with those
    whose ``--checkout-missing`` restore failed (``executor.core.verify_tracked_files``'
    ``tolerate_missing``): in leave-out mode, and in a run given target stages, where no loaded
    stage reads them; none in any other run, which stops on a missing tracked file."""
    allow_uncached_incremental: bool
    force: bool
    refuses: bool = True
    """Whether an instance's output over a missing tracked file or its incremental output
    refuses the template, as in a run; a surface that names outcomes takes neither."""


class Reached(NamedTuple):
    """What expanding a template when its run reaches it gives (``plan_reached``)."""

    planned: list[tuple[str, str]] | str
    """The (key, file key) of each instance to add, or why the template fails."""
    keys: list[tuple[str, str]] | None
    """The (key, file key) of each file of its source, None where they could not be read."""
    unknown: list[str]
    """Each instance the run's targets name whose key no file of the source has."""


def plan_reached(
    template: registry.MapTemplate,
    read: Callable[[], list[tuple[str, str]]],
    *,
    keys_by_source: dict[types.ArtifactIdentity, list[tuple[str, str]]],
    checks: InstanceChecks,
) -> Reached:
    """The step that expands ``template`` once its producer is current, which the run's engine
    and each walk of a prediction share: the keys of its source, read by ``read`` from the
    producer's current lock (the one the run just wrote or matched, or the one the walk decided)
    and its listing, or from the workspace under ``--no-commit``, once for a source
    (``keys_by_source``), then the instances ``plan_instances`` plans over ``checks``. A read that
    raises ``OSError`` or a ``PivotError`` fails the template with its reason
    (``lookup_refusal_reason``, ``refusal_reason``). The instances are added next
    (``add_instances``)."""
    source = template["source"]
    keys = keys_by_source.get(source)
    if keys is None:
        try:
            keys = read()
        except OSError as error:
            return Reached(lookup_refusal_reason(source.producer, error), None, [])
        except exceptions.PivotError as error:
            return Reached(refusal_reason(source, error), None, [])
        keys_by_source[source] = keys
    wanted = checks.wanted.get(template["info"]["name"], {})
    present = {key for key, _ in keys}
    unknown = sorted(
        {target for key, targets in wanted.items() if key not in present for target in targets}
    )
    return Reached(plan_instances(template, keys, checks), keys, unknown)


def add_instances(
    pipeline: registry.PipelineLike, name: str, planned: list[tuple[str, str]] | str
) -> list[str] | str:
    """The instances of template ``name`` added to ``pipeline`` for the (key, file key) of each of
    ``planned`` (``registry.StageRegistry.expand``, all or none), or why the template fails, in
    the words a run gives: ``planned`` itself where it is a refusal (``plan_reached``), else the
    addition's refusal of an instance whose name or output path another stage holds
    (``refusal_reason``). The one addition the run's engine, each walk of a prediction and
    ``expand_current`` make."""
    if isinstance(planned, str):
        return planned
    try:
        return pipeline.expand_template(name, planned)
    except exceptions.PivotError as error:
        return refusal_reason(pipeline.get_template(name)["source"], error)


def listed_instances(name: str, keys: list[tuple[str, str]]) -> list[str]:
    """The instance of template ``name`` of each of ``keys``, the (key, file key) of each file of
    its source (``Expansion["listed"]``)."""
    return [f"{name}@{key}" for key, _ in keys]


def single_stage_refusal(
    target: str, template: registry.MapTemplate
) -> exceptions.PipelineConfigError:
    """Why a run of named stages only (``pivot run``) cannot take ``target``, which names
    ``template`` or one of its instances: a template expands only in a run that finds its
    producer current, and such a run resolves no producer."""
    source = template["source"]
    return exceptions.PipelineConfigError(
        f"'{target}' is mapped over the files of '{types.identity_key(source)}': it expands only "
        + f"in a run that also runs or skips '{source.producer}'. Run "
        + f"`pivot repro {template['info']['name']}`."
    )


def single_stage_targets(pipeline: registry.PipelineLike, targets: Sequence[str]) -> list[str]:
    """The stages ``pivot run`` takes for ``targets``, named as ``names.resolve_targets`` names
    them.

    Raises:
        StageNotFoundError: A target names nothing, or more than one.
        PipelineConfigError: The first target that names a mapped stage (``Pipeline.map``) or one
            of its instances, which expands only in a run that also decides its producer
            (``single_stage_refusal``).
    """
    templates = pipeline.list_templates()
    resolved = names.resolve_targets(targets, dict.fromkeys(pipeline.list_stages()), templates)
    for target, name in zip(targets, resolved, strict=True):
        template = registry.run_target(name, templates)
        if template in templates:
            raise single_stage_refusal(target, pipeline.get_template(template))
    return resolved


def refusal_reason(source: types.ArtifactIdentity, error: exceptions.PivotError) -> str:
    """Why a template cannot expand over the files of directory output ``source``, in the one
    wording a run and every command use: a listing that is missing names the commands that
    bring it back, and any other refusal (a file whose key cannot name a stage, an unusable
    listing, an instance another stage's name or output path holds, an instance output over a
    missing tracked file, an instance's incremental output a run would lose) is given as it
    is."""
    shown = types.identity_key(source)
    if isinstance(error, exceptions.ListingMissingError):
        return display.compose(
            "the listing of '{shown}' is missing ({error}): `pivot pull` fetches it from a "
            + "remote that holds it, and `pivot repro --force {producer}` writes it again",
            shown=shown,
            error=display.text_of(error),
            producer=source.producer,
        )
    return display.compose(
        "cannot expand over the files of '{shown}': {error}",
        shown=shown,
        error=display.text_of(error),
    )


def lookup_refusal_reason(producer: str, error: OSError) -> str:
    """Why a template cannot expand over a directory output of ``producer`` whose lock or
    listing the run cannot read (``error``), in the one wording a run and every command use."""
    return display.compose(
        "the listing of '{producer}' cannot be looked up: {why}",
        producer=producer,
        why=exceptions.describe_error(error),
    )


def plan_instances(
    template: registry.MapTemplate, keys: list[tuple[str, str]], checks: InstanceChecks
) -> list[tuple[str, str]] | str:
    """The (key, file key) of each instance a run adds for ``template``, of the (key, file key)
    ``keys`` of each file of its source, or why the run fails the template, in the words the run
    gives. The one owner of what a run checks before it adds a template's instances: the run
    (``engine``) and each walk of its predictions (``status.walk_plan``) call it through
    ``plan_reached`` with the same ``checks``, so both fail the same templates.

    When the run's targets name instances of ``template`` (``checks.wanted``), only their keys
    are kept, and a named key no file has fails the template, as `pivot status` refuses the
    instance's name. The instances of the keys kept (``registry.instantiate``) fail it when an
    output is, lies inside or contains a missing tracked file, whose sidecar its write would
    delete (``ownership.tracked_output_refusal``), and when an incremental output on disk is not
    in the cache or was restarted by an older pivot (``incremental_checks.incremental_refusal``),
    each given by ``refusal_reason``. An instance whose lock raises ``OSError`` fails none of
    them: the run adds it, and its own decision gives it ``cannot_run``. Adding the instances can
    still fail, on a name or an output path another stage holds
    (``registry.StageRegistry.expand``).
    """
    name = template["info"]["name"]
    if name in checks.wanted:
        wanted = checks.wanted[name]
        unknown = sorted(wanted.keys() - {key for key, _ in keys})
        if unknown:
            return _unknown_keys_reason(name, unknown, wanted)
        keys = [(key, file_key) for key, file_key in keys if key in wanted]
    project_root = project.get_project_root()
    try:
        planned = {
            info["name"]: info
            for info in (registry.instantiate(template, key, file_key) for key, file_key in keys)
        }
    except registry.InstanceParametersTooDeepError as error:
        return refusal_reason(template["source"], error)
    refusal: exceptions.PivotError | None
    try:
        refusal = (
            ownership.tracked_output_refusal(
                checks.missing_tracked,
                ownership.stage_output_paths(project_root, planned),
                project_root,
            )
            if checks.missing_tracked.paths and checks.refuses
            else None
        )
        if refusal is None and checks.refuses:
            refusal = incremental_checks.incremental_refusal(
                list(planned),
                planned,
                allow_uncached_incremental=checks.allow_uncached_incremental,
                force=checks.force,
            )
    except exceptions.PivotError as error:
        # An error a check raises fails the template with it, as a refusal does
        refusal = error
    return keys if refusal is None else refusal_reason(template["source"], refusal)


def _unknown_keys_reason(template: str, missing: list[str], wanted: dict[str, set[str]]) -> str:
    """Why a run whose targets name keys ``missing`` of ``template`` fails it: those instances,
    as `pivot status` refuses their names, and each target further down the chain that needs
    them."""
    unknown = [f"{template}@{key}" for key in missing]
    reason = str(exceptions.StageNotFoundError(unknown))
    needing = sorted({target for key in missing for target in wanted[key]}.difference(unknown))
    if needing:
        noun = "target" if len(needing) == 1 else "targets"
        reason += f", needed by the {noun} {', '.join(needing)}"
    return reason


def workspace_keys(
    directory: pathlib.Path, *, project_root: pathlib.Path, cache_dir: pathlib.Path | None
) -> list[tuple[str, str]]:
    """The (instance key, file key) of each file of a template's source directory as the
    workspace holds it at ``directory``, hashed as recording a listing hashes it
    (``cache.hash_directory``, ``cache_dir`` the object root). A ``--no-commit`` run writes no
    listing, so once the producer has finished it reads the keys here, holding the READ lock on
    the directory (``engine``); its dry run reads here, with no lock, the keys of a directory
    whose listing neither the committed file nor the cache holds in a usable form, of a producer
    the run skips (``expand_current``'s ``workspace``).

    Raises:
        ListingMissingError: The directory is missing.
        PipelineConfigError: A file's key cannot name a stage, or two files share a key.
    """
    try:
        hashed = cache.hash_directory(directory, cache_dir=cache_dir)
    except FileNotFoundError:
        shown = project.to_relative_path(directory, project_root)
        raise exceptions.ListingMissingError(f"the directory {shown} is missing") from None
    return keys_of(hashed["listing"])


def mapped_targets(
    stages: list[str], templates: Mapping[str, registry.MapTemplate]
) -> tuple[list[str], dict[str, dict[str, set[str]]]]:
    """Run targets ``stages`` with each instance name (``<template>@<key>``) replaced by its
    template, and the keys each template expands so the run adds the named instances alone,
    each with its chain: an instance's key for its template and for every template that one is
    mapped over, each key with the targets that need it. A template named itself, or upstream
    of one named itself, expands every key and has no entry; so does every template when no
    target names an instance.

    The instances of a run's expansions are gone when this is called (``reset_expansions``), so
    a watch run's affected instance and a name the user gave are both reached this way. The run
    (``Engine``) and its dry run (``pivot repro --dry-run``) both take the keys from here.
    """
    # Each template's keys, each with the targets that need it; None for every key
    wanted = dict[str, dict[str, set[str]] | None]()
    targets = list[str]()
    for stage in stages:
        target = registry.run_target(stage, templates)
        targets.append(target)
        if target not in templates:
            continue
        if target == stage:
            wanted[target] = None
            continue
        keys = wanted.setdefault(target, dict[str, set[str]]())
        if keys is not None:
            keys.setdefault(stage.removeprefix(f"{target}@"), set[str]()).add(stage)
    pending = list(wanted)
    while pending:
        name = pending.pop()
        keys = wanted[name]
        for upstream in {dep for dep in templates[name]["mapped_deps"].values() if dep is not None}:
            before = wanted.get(upstream, dict[str, set[str]]())
            if upstream in wanted and before is None:
                continue
            if keys is None:
                wanted[upstream] = None
                pending.append(upstream)
                continue
            merged = {key: set(needing) for key, needing in (before or {}).items()}
            for key, needing in keys.items():
                merged.setdefault(key, set[str]()).update(needing)
            if upstream in wanted and merged == before:
                continue
            wanted[upstream] = merged
            pending.append(upstream)
    filtered = {name: keys for name, keys in wanted.items() if keys is not None}
    return list(dict.fromkeys(targets)), filtered


class KeptTargets(NamedTuple):
    """What a run in leave-out mode keeps of its targets (``keep_targets``)."""

    left_out_targets: dict[str, exceptions.DependencyNotFoundError]
    """Each target, as given, whose stage the run leaves out, with that stage's cause."""
    targets: list[str]
    """The other targets, as given, in their order."""
    stages: list[str]
    """``targets`` with each instance name replaced by its template, each once
    (``mapped_targets``)."""
    wanted: dict[str, dict[str, set[str]]]
    """The keys each template expands for ``targets`` (``mapped_targets``)."""


def keep_targets(
    targets: list[str],
    templates: Mapping[str, registry.MapTemplate],
    left_out: Mapping[str, exceptions.DependencyNotFoundError],
) -> KeptTargets:
    """Run targets ``targets`` split into those whose stage a run leaves out, each with that
    stage's cause, and the others, with what ``mapped_targets`` gives for the others. ``left_out``
    holds the stages a run in leave-out mode leaves out for a missing input
    (``engine.graph.get_runnable_stages``); an instance target (``<template>@<key>``) stands for
    its template (``registry.run_target``). The run (``Engine``) and its dry run
    (``pivot repro --dry-run``) both call this, so they leave out the same targets and expand
    the same keys for the others."""
    found = dict[str, exceptions.DependencyNotFoundError]()
    for target in targets:
        stage = registry.run_target(target, templates)
        if stage in left_out:
            found[target] = left_out[stage]
    kept = [target for target in targets if target not in found]
    stages, wanted = mapped_targets(kept, templates)
    return KeptTargets(left_out_targets=found, targets=kept, stages=stages, wanted=wanted)


def stage_lock(
    producer: registry.RegistryStageInfo, default_state_dir: pathlib.Path
) -> lock.StageLock:
    """The lock of ``producer``, beside the listings of its directory outputs."""
    return lock.StageLock(
        producer["name"],
        lock.get_stages_dir(registry.get_stage_state_dir(producer, default_state_dir)),
    )


def recorded_directory(
    source: types.ArtifactIdentity, lock_data: types.LockData | None
) -> types.DirHash | None:
    """The record ``lock_data`` keeps for directory output ``source``, or None when the lock
    is missing or records no directory there."""
    if lock_data is None:
        return None
    record = lock_data["output_hashes"].get(source)
    return record if record is not None and types.is_dir_hash(record) else None


def keys_of(members: listing.DirListing) -> list[tuple[str, str]]:
    """Each file of a listing as (instance key, file key) (``registry.map_instance_keys``)."""
    return registry.map_instance_keys(entry["relpath"] for entry in members["files"])


def read_keys(  # noqa: PLR0913 - the source and its producer beside where its listing is read
    source: types.ArtifactIdentity,
    producer: registry.RegistryStageInfo,
    lock_data: types.LockData | None,
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
    published: cache.Published,
) -> list[tuple[str, str]]:
    """The (instance key, file key) of each file of directory output ``source``, by the listing
    ``producer``'s lock (``lock_data``) records for it: the listing committed beside the lock
    that is current (``lock.current_stages_dir``), else the cache's copy as the run's downloads
    leave it, also past a committed listing the read refuses (``listing.read`` with
    ``published``; the run's is empty).

    Raises:
        ListingMissingError: The lock records no such directory, or neither the committed
            listing nor the cache (``cache_dir``, the object root) holds its listing.
        CorruptListingError: The listing cannot be used (``listing.read``).
        PipelineConfigError: A file's key cannot name a stage, or two files share a key.
    """
    record = recorded_directory(source, lock_data)
    if record is None or lock_data is None:
        raise exceptions.ListingMissingError(
            f"the lock of '{producer['name']}' records no directory "
            + f"'{types.identity_key(source)}'"
        )
    stages_dir = lock.get_stages_dir(registry.get_stage_state_dir(producer, default_state_dir))
    committed = lock.committed_listing(
        lock_data,
        listing.output_listing_path(lock.current_stages_dir(stages_dir, producer["name"]), source),
    )
    return keys_of(listing.read(committed, record, cache_dir, published=published))


def current_keys(
    source: types.ArtifactIdentity,
    producer: registry.RegistryStageInfo,
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
) -> list[tuple[str, str]]:
    """The keys of directory output ``source`` by the lock ``producer`` has now, the cache read
    as it stands (``read_keys``): what the run reads again before it removes the instances whose
    key left its plan (``orphans_to_remove``).

    Raises:
        OSError: The lock or the listing cannot be looked up.
        PivotError: ``read_keys``' refusals.
    """
    return read_keys(
        source,
        producer,
        stage_lock(producer, default_state_dir).read(cache_dir=cache_dir),
        default_state_dir=default_state_dir,
        cache_dir=cache_dir,
        published=cache.Published(cache_dir),
    )


UPSTREAM_NOT_EXPANDED_REASON = "mapped over the instances of '{}', which is not expanded"
"""Why a template mapped over the instances of another template, which ``format`` names, is not
expanded: that one is not (``upstream_reason``)."""

NOT_RUN = "it has not run"
"""Why a producer the walk has not decided is not current (``waits_reason``)."""


def upstream_reason(template: registry.MapTemplate, expanded: Collection[str]) -> str | None:
    """Why ``template`` is not expanded while a template it is mapped over is not, of
    ``expanded`` (the first in name order, ``UPSTREAM_NOT_EXPANDED_REASON``); None where each is.
    The first gate of an expansion, before its producer's (``waits_reason``), in the prediction
    walk and in ``expand_current``; the run's schedule holds such a template until those finish."""
    upstream = sorted(
        {dep for dep in template["mapped_deps"].values() if dep is not None} - set(expanded)
    )
    return None if not upstream else UPSTREAM_NOT_EXPANDED_REASON.format(upstream[0])


def waits_reason(producer: str, why: str) -> str:
    """Why a template is not expanded while its source's ``producer`` is not current, ``why``
    saying why that one is not (its reason, ``NOT_RUN`` for one not decided): the second gate of
    an expansion (``upstream_reason``)."""
    return display.compose("waits for '{producer}': {why}", producer=producer, why=why)


def expand_current(
    pipeline: registry.PipelineLike,
    locks: Mapping[str, types.LockData | None],
    waiting: Mapping[str, str],
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
    fetched: Mapping[str, listing.DirListing] | None = None,
    resolved: ResolvedListingLookup | None = None,
    listing_errors: dict[types.ArtifactIdentity, OSError] | None = None,
    unfingerprinted: Mapping[str, str] | None = None,
) -> Expansion:
    """Expand afresh each template of ``pipeline`` whose source's producer is current.

    ``locks`` holds the lock of each current producer, by name; ``waiting`` says, by producer
    name, why a producer is not current, which its templates report. Every expansion of an
    earlier call is removed first (``reset_expansions``), so a command sees the plan as it
    stands. A template mapped over an upstream template's instances expands with it, over the
    same keys, and stays unexpanded when that one does: each is taken after every template it
    is mapped over (``mapped_order``), as a run expands it, whatever order the pipeline holds
    them in, and the result holds them in the pipeline's order. Each template expands all or
    nothing (``registry.StageRegistry.expand``); a refusal leaves it unexpanded with the reason,
    and names it in ``refused``. ``resolved`` looks up the run-cache walk's listing for the source
    of a producer whose lock the walk synthesized from a row (``explain.WalkListing``): the
    listing it read, else the cache's object, as a restore of the row reads it; never the
    committed file, which is the producer's older lock's and can hash to another record.
    ``fetched`` holds listings read from the remote for a pull dry run, by directory hash,
    consulted only when neither the committed file nor the cache holds the listing (a corrupt
    committed listing still refuses). If none of these holds the listing, it is named in
    ``listings`` for every template mapped over that source, the ones that reuse its read
    included.
    A source whose listing lookup raises ``OSError`` leaves its templates unexpanded and refused
    (``lookup_refusal_reason``), as a run fails them, and the templates after them still expand;
    ``listing_errors``, which only checkout passes, receives that ``OSError``, by source. A
    producer whose fingerprint cannot be computed (``unfingerprinted``: its name to its reason)
    leaves its templates unexpanded and refused the same way, with that reason.
    """
    pipeline.reset_expansions()
    result = empty_expansion()
    read_by_source = dict[types.ArtifactIdentity, SourceKeys | OSError]()
    for name in mapped_order(pipeline):
        template = pipeline.get_template(name)
        source = template["source"]
        producer = source.producer
        why = upstream_reason(template, result["expanded"])
        if why is not None:
            result["not_expanded"][name] = why
            continue
        if unfingerprinted is not None and producer in unfingerprinted:
            result["not_expanded"][name] = unfingerprinted[producer]
            result["refused"].add(name)
            continue
        if producer not in locks:
            result["not_expanded"][name] = waits_reason(
                producer, waiting[producer] if producer in waiting else NOT_RUN
            )
            continue
        read = read_by_source.get(source)
        if read is None:
            try:
                read = _fetched_keys(
                    source_keys(
                        source,
                        pipeline.get_stage(producer),
                        locks[producer],
                        default_state_dir=default_state_dir,
                        cache_dir=cache_dir,
                        published=cache.Published(cache_dir),
                        resolved=resolved,
                        workspace=None,
                    ),
                    fetched,
                    cache_dir,
                )
            except OSError as error:
                read = error
                if listing_errors is not None:
                    listing_errors[source] = error
            read_by_source[source] = read
        if isinstance(read, OSError):
            result["not_expanded"][name] = lookup_refusal_reason(producer, read)
            result["refused"].add(name)
            continue
        if read.missing is not None:
            result["listings"][name] = read.missing
        keys = read.keys
        if isinstance(keys, exceptions.PivotError):
            result["not_expanded"][name] = refusal_reason(source, keys)
            result["refused"].add(name)
            continue
        added = add_instances(pipeline, name, keys)
        if isinstance(added, str):
            result["not_expanded"][name] = added
            result["refused"].add(name)
            continue
        result["expanded"][name] = added
        result["listed"][name] = listed_instances(name, keys)
    return _in_order(result, pipeline.list_templates())


def mapped_order(pipeline: registry.PipelineLike) -> list[str]:
    """The templates of ``pipeline`` in an order a run could expand them in: each after every
    template it is mapped over (its ``mapped_deps``). Of the templates that can come next, the
    one the pipeline holds first comes first, so a pipeline that holds each template after the
    ones it is mapped over keeps its order, and their instances register (``list_stages``,
    ``pivot list``) in the order 0.10.4 registers them."""
    import networkx as nx

    names = pipeline.list_templates()
    position = {name: index for index, name in enumerate(names)}
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_nodes_from(names)
    # A template the pipeline lacks never expands, so neither does its reader, which reports it
    # (``expand_current``)
    graph.add_edges_from(
        (upstream, name)
        for name in names
        for upstream in pipeline.get_template(name)["mapped_deps"].values()
        if upstream is not None and upstream in position
    )
    return list(nx.lexicographical_topological_sort(graph, key=position.__getitem__))


def _in_order(result: Expansion, names: list[str]) -> Expansion:
    """``result`` with the templates of each field in the order of ``names``."""
    return Expansion(
        expanded={name: result["expanded"][name] for name in names if name in result["expanded"]},
        listed={name: result["listed"][name] for name in names if name in result["listed"]},
        not_expanded={
            name: result["not_expanded"][name] for name in names if name in result["not_expanded"]
        },
        listings={name: result["listings"][name] for name in names if name in result["listings"]},
        refused=result["refused"],
    )


class SourceKeys(NamedTuple):
    """What ``source_keys`` read of a template's source directory."""

    keys: list[tuple[str, str]] | exceptions.PivotError
    """The (key, file key) of each file of the directory, or why its templates cannot expand
    (``refusal_reason`` words it): ``ListingMissingError`` or ``CorruptListingError`` when no
    listing could be read, ``PipelineConfigError`` when a file's key cannot name a stage."""
    missing: MissingListing | None
    """The missing listing's record and recorder, else None when the committed file or the cache,
    as the run's downloads leave it, holds it."""


def source_keys(  # noqa: PLR0913 - the source and its producer beside where its listing is read
    source: types.ArtifactIdentity,
    producer: registry.RegistryStageInfo,
    lock_data: types.LockData | None,
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
    published: cache.Published,
    resolved: ResolvedListingLookup | None,
    workspace: store_mod.WorkspaceStore | None,
) -> SourceKeys:
    """The (key, file key) of each file of directory output ``source`` of ``producer``, whose
    lock is ``lock_data``, as ``expand_current`` reads them: for a producer the run-cache walk
    resolved from a row (``resolved``, ``explain.WalkListing``), from the listing the walk read,
    else the cache's object, as a restore of the row reads it, never an older lock's committed
    file; for any other, ``read_keys``. The cache is read as the run's downloads leave it
    (``published``, the walk's; the run's is empty), so a listing a row's read downloaded stands
    in for the object the cache lacks, past a committed file that is missing or refused alike.
    Then ``workspace``. A listing the walk read is checked against the record as the run's read
    of that cache object checks it (``listing.read_downloaded``). Or why its templates cannot
    expand, with the record of a listing that none holds, including the words for hash, count
    and size refusals: a run-cache row's for a producer the walk resolved from a row, its lock's
    for any other."""
    record = recorded_directory(source, lock_data)
    walked = None if record is None or resolved is None else resolved(source, record["hash"])
    recorded_by = listing.LOCK_OR_PVT_RECORDS if walked is None else listing.RUN_CACHE_ROW_RECORDS
    try:
        if record is not None and walked is not None:
            if walked.members is None:
                members = listing.read(
                    None, record, cache_dir, recorded_by=recorded_by, published=published
                )
            else:
                assert cache_dir is not None, "the walk reads a row's listings into a cache"
                members = listing.read_downloaded(
                    walked.members, record, cache_dir, recorded_by=recorded_by
                )
            return SourceKeys(keys_of(members), None)
        return SourceKeys(
            read_keys(
                source,
                producer,
                lock_data,
                default_state_dir=default_state_dir,
                cache_dir=cache_dir,
                published=published,
            ),
            None,
        )
    except (exceptions.ListingMissingError, exceptions.CorruptListingError) as e:
        if workspace is not None:
            output = next(out for out in producer["outs"] if out.identity == source)
            try:
                keys = workspace_keys(
                    workspace.resolve_display_path(output),
                    project_root=project.get_project_root(),
                    cache_dir=cache_dir,
                )
            except (exceptions.ListingMissingError, exceptions.PipelineConfigError) as error:
                return SourceKeys(error, None)
            return SourceKeys(keys, None)
        if isinstance(e, exceptions.CorruptListingError) or record is None:
            return SourceKeys(e, None)
        return SourceKeys(e, MissingListing(record, recorded_by))
    except exceptions.PipelineConfigError as e:
        return SourceKeys(e, None)


def _fetched_keys(
    read: SourceKeys,
    fetched: Mapping[str, listing.DirListing] | None,
    cache_dir: pathlib.Path | None,
) -> SourceKeys:
    """``read``, or where the listing it names missing is one a pull dry run fetched from the
    remote (``fetched``, by directory hash), that listing's keys, checked against its record as
    the pull's read of the cache object it downloads under ``cache_dir`` checks it
    (``listing.read_downloaded``). A pull fetches only a missing listing, so a committed listing
    ``read`` refused still refuses."""
    missing = read.missing
    members = None if missing is None or fetched is None else fetched.get(missing.record["hash"])
    if missing is None or members is None:
        return read
    assert cache_dir is not None, "a pull fetches listings into a cache"
    try:
        return SourceKeys(
            keys_of(
                listing.read_downloaded(
                    members, missing.record, cache_dir, recorded_by=missing.recorded_by
                )
            ),
            None,
        )
    except (exceptions.CorruptListingError, exceptions.PipelineConfigError) as error:
        return SourceKeys(error, None)


def instance_files(
    stages: Iterable[registry.RegistryStageInfo], *, default_state_dir: pathlib.Path
) -> dict[str, list[pathlib.Path]]:
    """Each instance of a stage of ``stages`` (a template's info, or a stage that was mapped)
    that keeps a file beside its lock, by name: its locks, listings and restart proofs, every
    lock last (``lock.instance_files``), in its stage's state directory's stages directory and in
    the project's other one, of the 0.5.2 layout, when it has one
    (``state_dir.other_stages_dir_for``). Each directory is listed once."""
    names = dict[pathlib.Path, set[str]]()
    for info in stages:
        stages_dir = lock.get_stages_dir(registry.get_stage_state_dir(info, default_state_dir))
        names.setdefault(stages_dir, set[str]()).add(info["name"])
    found = dict[str, list[pathlib.Path]]()
    for stages_dir, stage_names in names.items():
        other = state_dir_mod.other_stages_dir_for(stages_dir)
        found.update(
            lock.instance_files([stages_dir] if other is None else [stages_dir, other], stage_names)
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
) -> dict[str, str]:
    """The instances of ``template`` not in ``keep``, the instances its producer's listing
    holds, sorted, each mapped to ``template``: each that keeps a file beside a lock
    (``instance_files``) or has a ``nocommit:`` record (``no_commit_record_dirs``), and whose
    recorded membership names ``template`` (``recorded_instance_of``). Its key left that
    listing, so the run that expands ``template`` removes it."""
    info = template["info"]
    return _recorded_instances(
        {info["name"]: info}, keep, default_state_dir=default_state_dir, cache_dir=cache_dir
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


class InstanceRecords(NamedTuple):
    """What an instance's lock and `nocommit:` records record (``instance_records``)."""

    lock_data: types.LockData | None
    records: dict[pathlib.Path, types.NoCommitRecord]
    """Its record in each state directory that holds one, by that directory."""
    lock_elsewhere: bool
    """The lock came from the project's other stages directory (``lock.StageLock.read_elsewhere``)."""

    @property
    def membership(self) -> str | None:
        """The mapped stage these records agree on (``recorded_instance_of``)."""
        return recorded_instance_of(
            self.lock_data, self.records.values(), lock_elsewhere=self.lock_elsewhere
        )


def instance_records(
    stage_lock: lock.StageLock, record_dirs: Iterable[pathlib.Path], *, cache_dir: pathlib.Path
) -> InstanceRecords:
    """The lock of an instance, ``stage_lock``, and its `nocommit:` record in each of
    ``record_dirs`` that holds one, by state directory: what ``orphan_outputs`` reads its
    outputs' paths from, and what ``recorded_instance_of`` decides its membership from."""
    lock_data = stage_lock.read(cache_dir=cache_dir, warn_old_format=False, warn_newer_format=False)
    records = dict[pathlib.Path, types.NoCommitRecord]()
    for directory in record_dirs:
        with state_mod.open_readonly(directory, create=False) as state_db:
            if state_db is not None:
                record = state_db.get_no_commit_record(stage_lock.stage_name)
                if record is not None:
                    records[directory] = record
    return InstanceRecords(lock_data, records, stage_lock.read_elsewhere)


def recorded_instance_of(
    lock_data: types.LockData | None,
    records: Iterable[types.NoCommitRecord],
    *,
    lock_elsewhere: bool = False,
) -> str | None:
    """The mapped stage that every recorded membership of a leftover stage names in
    ``instance_of``: its lock's, when it has one, and each ``nocommit:`` record's. None when they
    disagree or one names none, as for a deleted variant or second call of the same name
    (``p/pack@b``, ``p/pack@1``), a lock written before locks recorded the field, or a record
    another stage of the name left: nothing proves the files an instance's, so they stay as a
    removed stage's, and ``pivot status`` reports its lock and listings. A committed run removes
    the stage's records, and a committed run that skips the stage writes the membership it gives
    the lock into each record (``executor.settle.record_membership``); a record can still be older
    than the lock, so neither decides alone.

    ``lock_elsewhere``, a lock read from the project's other stages directory during a
    ``core.state_dir`` move (``lock.StageLock.read_elsewhere``), is not evidence for
    removal. A committed skip can clear membership there but cannot add it."""
    if lock_elsewhere:
        return None
    named = {record["instance_of"] if "instance_of" in record else None for record in records}
    if lock_data is not None:
        named.add(lock_data["instance_of"] if "instance_of" in lock_data else None)
    return named.pop() if len(named) == 1 else None


def _recorded_instances(
    stages: Mapping[str, registry.RegistryStageInfo],
    excluded: Collection[str],
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
) -> dict[str, str]:
    """Each ``<stage>@<key>`` of a stage of ``stages``, not in ``excluded``, that keeps a file
    beside a lock (``instance_files``) or has a ``nocommit:`` record (``no_commit_record_dirs``)
    and is an instance of that stage (``recorded_instance_of``), sorted, mapped to that stage. A
    lock or record that cannot be read proves nothing, so its stage's files stay. The removal
    reads each instance's lock, records and files again under the lock it takes on its outputs
    (``orphan_removal``), so nothing this scan read is passed to it."""
    infos = list(stages.values())
    files = instance_files(infos, default_state_dir=default_state_dir)
    record_dirs = no_commit_record_dirs(infos, default_state_dir=default_state_dir)
    instances = dict[str, str]()
    for instance in sorted(set(files).union(record_dirs).difference(excluded)):
        stage = instance.rpartition("@")[0]
        state_dir = registry.get_stage_state_dir(stages[stage], default_state_dir)
        try:
            found = instance_records(
                lock.StageLock(instance, lock.get_stages_dir(state_dir)),
                record_dirs.get(instance, []),
                cache_dir=cache_dir,
            )
        except (exceptions.PivotError, state_mod.StateDBError, lmdb.Error, OSError):
            continue
        if found.membership == stage:
            instances[instance] = stage
    return instances


def old_instances(
    stages: Mapping[str, registry.RegistryStageInfo],
    registered: Collection[str],
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
) -> dict[str, str]:
    """Each instance that a stage of ``stages``, none of them mapped, keeps from when it was,
    sorted, each mapped to that stage: each ``<stage>@<key>`` that keeps a file beside a lock
    (``instance_files``) or has a ``nocommit:`` record (``no_commit_record_dirs``), names no
    stage or template of ``registered`` (the pipeline's), and whose recorded membership names
    the stage (``recorded_instance_of``). The run removes each before any stage
    (``orphan_removal``), refusing one whose records name a path no instance of the stage writes
    (``orphan_outputs``), and ``pivot status`` and ``pivot repro --dry-run`` name each first, by
    this one rule."""
    return _recorded_instances(
        stages, registered, default_state_dir=default_state_dir, cache_dir=cache_dir
    )


KEY_LEFT_THE_PLAN = "whose key left the plan"
"""Why an instance of a template goes when its template expands, for a removal's warning."""


def no_longer_mapped(stage: str) -> str:
    """Why an instance that ``stage``, no longer mapped, keeps from when it was goes, for a
    removal's warning."""
    return f"an instance of '{stage}', which is no longer mapped"


type Hold = Callable[
    [pathlib.Path, list[artifact_lock.LockRequest]], contextlib.AbstractContextManager[object]
]
"""What holds the artifact locks of the requests, in the lock directory, for a removal: the
run's takes them (``LocalFlockLockService.acquire_many``), a prediction's foresees them
(``foreseen_hold``)."""


def foreseen_hold(
    lock_dir: pathlib.Path, requests: list[artifact_lock.LockRequest]
) -> contextlib.nullcontext[None]:
    """A prediction's ``Hold``: the error taking the locks of ``requests`` in ``lock_dir`` meets,
    as reads tell (``artifact_lock.acquire_problem``), raised; else nothing held."""
    problem = artifact_lock.acquire_problem(lock_dir, requests)
    if problem is not None:
        raise problem
    return contextlib.nullcontext()


@contextlib.contextmanager
def orphans_to_remove(  # noqa: PLR0913 - the template and its plan beside where its files are
    template: registry.MapTemplate,
    planned: Collection[str],
    current: Callable[[], list[tuple[str, str]]],
    *,
    no_commit: bool,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    hold: Callable[[], contextlib.AbstractContextManager[object]] | None = None,
) -> Iterator[list[str]]:
    """The instances of ``template`` the run that expands it removes, sorted, given while
    ``hold`` is held: each orphaned instance (``orphaned_instances``) whose key is neither among
    ``planned``, the instances of the keys of the listing it expanded from, nor in its producer's
    listing as ``current`` reads it then. Each goes, or stays, by ``orphan_removal``. The one
    rule the run's engine and each prediction's walk follow when a template expands; under
    ``--no-commit`` (``no_commit``), which commits no lock, none.

    ``current`` reads the producer's listing again, holding ``hold``: the run's READ on the
    producer's directory, the lock a run writing it holds, kept until the caller's removals end,
    since another run that wrote the producer since this one read it may have brought a key back;
    a prediction holds none, and reads the producer's lock as its walk decided it. It is read
    only where an instance outside ``planned`` is orphaned. A lock or listing it cannot read
    removes nothing, with a warning: this read decides removal alone, after the template
    expanded."""
    name = template["info"]["name"]
    if no_commit or not orphaned_instances(
        template, planned, default_state_dir=default_state_dir, cache_dir=cache_dir
    ):
        yield []
        return
    with contextlib.nullcontext() if hold is None else hold():
        keys = _current_keys(template, current)
        yield (
            []
            if keys is None
            else list(
                orphaned_instances(
                    template,
                    {*planned, *listed_instances(name, keys)},
                    default_state_dir=default_state_dir,
                    cache_dir=cache_dir,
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
        why = refusal_reason(source, error)
    except OSError as error:
        why = lookup_refusal_reason(source.producer, error)
    _logger.warning(
        "Cannot remove the instances of '%s' %s: %s",
        template["info"]["name"],
        KEY_LEFT_THE_PLAN,
        why,
    )
    return None


class OrphanRemoval(NamedTuple):
    """What the removal of one instance no plan holds deletes (``orphan_removal``)."""

    paths: list[pathlib.Path]
    """Each workspace path of its outputs, absolute."""
    claims: ownership.StageClaims
    """Its claims on the ``*.pvt`` files in those outputs, which the removal's checks take as its
    own (``ownership.stage_members``)."""
    record_dirs: list[pathlib.Path]
    """Each state directory whose ``nocommit:`` record of it goes."""
    files: list[pathlib.Path]
    """Its locks, listings and restart proofs, every lock last (``instance_files``)."""


def orphan_removal(  # noqa: PLR0913 - the instance beside the run's locks and writes
    info: registry.RegistryStageInfo,
    instance: str,
    why: str,
    *,
    hold: Hold,
    apply: Callable[[OrphanRemoval], None] | None,
    project_root: pathlib.Path,
    cache_dir: pathlib.Path,
    default_state_dir: pathlib.Path,
    published: cache.Published,
) -> OrphanRemoval | None:
    """What the removal of ``instance``, an instance of ``info``'s stage that no plan holds,
    deletes, handed to ``apply`` (the run's writes; a prediction passes None and writes nothing):
    one whose key left the plan of a mapped stage (``info`` the template's, ``why``
    ``KEY_LEFT_THE_PLAN``), or one a stage that is no longer mapped keeps from when it was
    (``no_longer_mapped``). The one decision the run's engine and each prediction's walk take
    for each such instance.

    It holds WRITE on the instance's outputs (``hold``), the lock a run writing them holds, so a
    run of an older plan still writing the instance finishes first and the outputs it wrote go
    too. Under that lock it reads the lock and the records of every state directory again, and
    keeps the instance when they no longer name ``info``'s stage (``recorded_instance_of``): a
    ``--no-commit`` run of a variant of the same name, between the scan and the lock, makes these
    files that variant's. It lists the instance's files under the lock too, so a lock or listing
    written since the scan goes with them. Its outputs go at the paths its lock and ``nocommit:``
    records prove it wrote (``orphan_outputs``). An output holding a user's file
    (``ownership.refuse_output_replacements``, each output's own ``*.pvt`` files being members of
    its claims, every ``*.pvt`` read as ``published`` leaves the cache), a legacy record with no
    paths, a lock or record that cannot be read, a lock ``hold`` cannot take or an error of
    ``apply`` keeps the instance, with a warning: None. ``exceptions.RunStopped``, which ``hold``
    raises once the run stops, passes, and the instance stays."""
    of = info["name"]
    state_dir = registry.get_stage_state_dir(info, default_state_dir)
    stage_lock = lock.StageLock(instance, lock.get_stages_dir(state_dir))
    record_dirs = state_dir_mod.readable_state_dirs(state_dir)
    try:
        before = instance_records(stage_lock, record_dirs, cache_dir=cache_dir)
        requests = [
            artifact_lock.LockRequest(
                key=types.identity_key(identity), mode=artifact_lock.LockMode.WRITE
            )
            for identity in orphan_outputs(instance, before.lock_data, before.records.values())
        ]
        with hold(state_dir / "locks", requests):
            found = instance_records(stage_lock, record_dirs, cache_dir=cache_dir)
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
                files=instance_files([info], default_state_dir=default_state_dir).get(instance, []),
                project_root=project_root,
                cache_dir=cache_dir,
                published=published,
            )
            if apply is not None:
                apply(removal)
            return removal
    except (exceptions.PivotError, state_mod.StateDBError, OSError) as exc:
        _logger.warning("Cannot remove '%s', %s: %s", instance, why, exc)
    return None


def _removal_of(  # noqa: PLR0913 - what the instance records beside where its files are
    instance: str,
    stage_lock: lock.StageLock,
    found: InstanceRecords,
    *,
    files: list[pathlib.Path],
    project_root: pathlib.Path,
    cache_dir: pathlib.Path,
    published: cache.Published,
) -> OrphanRemoval:
    """What removing ``instance``, whose lock is ``stage_lock``, deletes by what it records
    (``found``), its ``files`` beside its lock among it.

    Raises:
        ValidationError: A record with no paths, or one no output of it can have
            (``orphan_outputs``).
        OutputOwnershipError: An output holds a user's file.
    """
    lock_data, records = found.lock_data, found.records
    outputs = orphan_outputs(instance, lock_data, records.values())
    paths = [project_root / path for recorded in outputs.values() for path in recorded]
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
            stage_lock, lock_data, committed_paths, cache_dir, published=published
        ),
        published=published,
    )
    ownership.refuse_output_replacements(
        project_root,
        [ownership.stage_output(ownership.normalized(path), instance) for path in paths],
        lambda path: ownership.stage_members(path, claims),
        published=published,
    )
    return OrphanRemoval(paths, claims, list(records), files)


def orphan_reason(pipeline: registry.PipelineLike, stage: str) -> str:
    """Why an instance of ``stage`` is orphaned, in the one wording ``pivot status`` and
    ``pivot repro --dry-run`` use: its key left the listing of mapped stage ``stage``'s source
    (``orphaned_instances``), or ``stage`` is no longer mapped (``old_instances``)."""
    if stage in pipeline.list_templates():
        source = pipeline.get_template(stage)["source"]
        return f"its key left the listing of '{types.identity_key(source)}'"
    return f"'{stage}' is no longer mapped"
