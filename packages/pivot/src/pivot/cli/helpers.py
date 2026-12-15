from __future__ import annotations

import collections
import enum
import importlib
import pathlib
import sys
from typing import TYPE_CHECKING, Any, NamedTuple, cast, override

import click
from tqdm.asyncio import tqdm as async_tqdm

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping

    from networkx import DiGraph

    from pivot.cli import CliContext
    from pivot.config import CheckoutMode
    from pivot.executor.core import MissingTrackedFiles
    from pivot.expansion import Expansion, InstanceChecks
    from pivot.registry import PipelineLike, RegistryStageInfo
    from pivot.remote.run_cache import RemoteRef, RowPush
    from pivot.status import WalkResult
    from pivot.storage import listing, track
    from pivot.storage.store import WorkspaceStore
    from pivot.types import ArtifactIdentity, StageExplanation

from pivot import display, exceptions, incremental_checks, names, project
from pivot.cli import decorators as cli_decorators

_WARNED_CONTEXT_KEY = "_pivot_warned"
"""The key of a command's ``warned_in_context`` set in its click context object."""


class NoPipelineError(exceptions.PivotError):
    """Raised when no Pipeline is available in context."""

    @override
    def format_user_message(self) -> str:
        return display.compose(
            "No pipeline definition found.\n"
            + "\n"
            + "This command requires a pipeline to be defined in one of:\n"
            + "  - pipeline.py"
        )


def get_pipeline() -> PipelineLike:
    """Get Pipeline from context, raising NoPipelineError if not found."""
    pipeline = cli_decorators.get_pipeline_from_context()
    if pipeline is None:
        raise NoPipelineError()
    return pipeline


def list_stages() -> list[str]:
    """List stage names from Pipeline in context."""
    return get_pipeline().list_stages()


def get_stage(name: str) -> RegistryStageInfo:
    """Get stage info from Pipeline in context."""
    return get_pipeline().get_stage(name)


def get_all_stages() -> dict[str, RegistryStageInfo]:
    """Get all stages as a dict from Pipeline in context."""
    pipeline = get_pipeline()
    return {name: pipeline.get_stage(name) for name in pipeline.list_stages()}


def build_dag() -> DiGraph[str]:
    """Build DAG from Pipeline in context."""
    return get_pipeline().build_dag()


def get_graph_stages(expanded: Collection[str] = ()) -> dict[str, RegistryStageInfo]:
    """Every stage, and every template (``Pipeline.map``) not in ``expanded``, as a run's graph
    holds them: such a template stands for its instances and reads its whole source directory."""
    pipeline = get_pipeline()
    return {
        **get_all_stages(),
        **{
            name: pipeline.get_template(name)["info"]
            for name in pipeline.list_templates()
            if name not in expanded
        },
    }


def expand_mapped_stages(
    *,
    force: bool = False,
    allow_missing: bool = False,
    fetched: Mapping[str, listing.DirListing] | None = None,
    restorable: Mapping[str, track.PvtData] | None = None,
    linked: Collection[str] = (),
    checks: InstanceChecks | None = None,
    no_commit: bool = False,
    pullable: bool = False,
    pull_current: bool = False,
    listing_errors: dict[ArtifactIdentity, OSError] | None = None,
) -> tuple[Expansion, dict[str, StageExplanation]]:
    """Expand each mapped stage of the Pipeline in context whose producer is current, as a run
    would (``status.expand_current``, a listing the cache lacks taken from ``fetched``, the
    missing tracked files of ``restorable`` counted as present, the restore linking those of
    ``linked`` as the cache's whole tree, the instances ``expansion.plan_instances`` plans over
    ``checks`` added, the keys read as a ``--no-commit`` run reads them with ``no_commit``), and
    return the expansion with the explanations it read. A command that lists stages calls it
    first, so the stages it lists hold the instances.
    ``pullable`` (the commands that show or move stages rather than predict a run) and
    ``pull_current`` (verify --allow-missing) also count current a producer a pull brings up to
    date (``status.expand_current``).
    ``listing_errors``, which only checkout passes, receives, by source, the ``OSError`` of each
    mapped source whose listing lookup raised one; the expansion goes on past it
    (``expansion.expand_current``)."""
    from pivot import status as status_mod

    return status_mod.expand_current(
        get_pipeline(),
        force=force,
        allow_missing=allow_missing,
        fetched=fetched,
        restorable=restorable,
        linked=linked,
        checks=checks,
        no_commit=no_commit,
        pullable=pullable,
        pull_current=pull_current,
        listing_errors=listing_errors,
    )


def expand_mapped_stages_walked(
    remote: RemoteRef | None,
    *,
    force: bool = False,
    allow_missing: bool = False,
    fetched: Mapping[str, listing.DirListing] | None = None,
    restorable: Mapping[str, track.PvtData] | None = None,
    linked: Collection[str] = (),
    checks: InstanceChecks | None = None,
    no_commit: bool = False,
    known: WalkResult | None = None,
    jobs: int | None = None,
    pullable: bool = False,
    pull_current: bool = False,
) -> tuple[Expansion, WalkResult]:
    """``expand_mapped_stages`` under ``--remote-run-cache``: the run-cache walk on ``remote``
    decides whether each producer is current (``status.expand_current_walked``, ``jobs``
    requests at once: `pivot pull`'s limit, None for the backends' default), keeping the
    decisions of ``known``, what an earlier such walk of the command settled
    (``WalkResult.settled``), with ``pullable`` and ``pull_current`` as ``expand_mapped_stages``
    takes them. Returns the expansion with the walk, which the command passes on as ``walked``."""
    # The CLI keeps pivot.remote out of import time, so the default is read here
    from pivot import status as status_mod
    from pivot.remote import batch

    return status_mod.expand_current_walked(
        get_pipeline(),
        remote,
        force=force,
        allow_missing=allow_missing,
        fetched=fetched,
        restorable=restorable,
        linked=linked,
        checks=checks,
        no_commit=no_commit,
        known=known,
        jobs=batch.DEFAULT_CONCURRENCY if jobs is None else jobs,
        pullable=pullable,
        pull_current=pull_current,
    )


def template_target(name: str, templates: list[str]) -> str | None:
    """The template (``Pipeline.map``) a target names, itself or as an instance
    (``<template>@<key>``), qualified or bare as ``names.resolve_stage_name`` takes a stage
    name; None when it names none, or more than one by a bare name."""
    from pivot import registry

    resolved = names.resolve_stage_name(name, dict.fromkeys(templates))
    if resolved in templates:
        return resolved
    template = registry.template_of(name, templates)
    if template is not None:
        return template
    bare = [t for t in templates if registry.template_of(name, [t.rsplit("/", 1)[-1]])]
    return bare[0] if len(bare) == 1 else None


def templates_and_upstream(templates: Iterable[str], pipeline: PipelineLike) -> list[str]:
    """``templates`` (``Pipeline.map``) and every template each one is mapped over,
    transitively, each once, in the order a depth-first walk from them meets it."""
    walked = list[str]()
    pending = list(templates)
    while pending:
        current = pending.pop()
        if current in walked:
            continue
        walked.append(current)
        mapped_deps = pipeline.get_template(current)["mapped_deps"].values()
        pending.extend(dep for dep in mapped_deps if dep is not None)
    return walked


def mapped_name(name: str, templates: list[str]) -> str | None:
    """The qualified name of the template (``Pipeline.map``) or instance a target names, bare or
    qualified (``template_target``): the template's own name, or ``<template>@<key>``; None when
    it names neither."""
    from pivot import registry

    template = template_target(name, templates)
    if template is None:
        return None
    if names.resolve_stage_name(name, dict.fromkeys(templates)) == template:
        return template
    if registry.template_of(name, [template]) == template:
        return name
    return f"{template}{name[len(template.rsplit('/', 1)[-1]) :]}"


def resolve_run_targets(targets: list[str]) -> list[str]:
    """``targets`` for a run that expands mapped stages (``Pipeline.map``) as it goes,
    ``pivot repro``.

    A name of a template or of one of its instances, bare or qualified, becomes its qualified
    name (``mapped_name``); the run reaches an instance through its template and adds that
    instance alone of the template's, with its chain. An instance is checked as ``pivot status``
    checks it (``resolve_mapped_targets``): when its template expands now, the expansion must
    add it. Any other target is left for the caller to resolve as a stage or a path.

    Raises:
        StageNotFoundError: Naming every instance whose template expands now without it, as
            ``pivot status`` names it.
    """
    from pivot import registry

    pipeline = get_pipeline()
    registered = dict.fromkeys(pipeline.list_stages())
    templates = pipeline.list_templates()
    named = list[str]()
    # Each instance named, by the target naming it
    instances = dict[str, str]()
    for target in targets:
        name = None if target in registered else mapped_name(target, templates)
        named.append(target if name is None else name)
        if name is not None and name not in templates:
            instances[target] = name
    if not instances:
        return named
    result, _ = expand_mapped_stages()
    available = [*pipeline.list_stages(), *templates]
    pipeline.reset_expansions()
    unknown = list[str]()
    for target, name in instances.items():
        template = registry.template_of(name, templates)
        if template in result["expanded"] and name not in result["expanded"][template]:
            unknown.append(target)
    if unknown:
        raise exceptions.StageNotFoundError(unknown, available_stages=available)
    return named


def refuse_template_output_targets(targets: list[str]) -> None:
    """Refuse a target that is an output path a mapped stage (``Pipeline.map``) declares. No
    stage writes it, since each instance writes its own, so it names no stage, whether or not
    the mapped stage has expanded.

    Raises:
        click.ClickException: Naming each such target, its mapped stage and the path each of
            its instances writes instead.
    """
    from pivot import registry
    from pivot.storage import store as store_mod

    pipeline = get_pipeline()
    templates = pipeline.list_templates()
    if not templates:
        return
    store = require_workspace_store()
    declared = store.output_identities_by_path(
        out for name in templates for out in pipeline.get_template(name)["info"]["outs"]
    )
    proj_root = project.get_project_root()
    refusals = list[str]()
    for target in targets:
        path = project.to_relative_path(project.normalize_path(target), proj_root)
        if path not in declared:
            continue
        name = declared[path].producer
        instance = registry.instantiate(pipeline.get_template(name), "<key>", "<key>")
        written = ", ".join(str(store_mod.relative_output_path(out)) for out in instance["outs"])
        refusals.append(
            f"'{target}' is the output path of mapped stage '{name}', which no stage writes: "
            + f"each instance writes its own ({written})"
        )
    if refusals:
        raise click.ClickException(display.join("\n", refusals))


def mapped_target_names(targets: list[str], result: Expansion) -> list[str]:
    """``targets`` with each name of a template (``Pipeline.map``) replaced after an expansion
    (``expand_mapped_stages``): an expanded template by its instances, a template not expanded,
    or an instance named for one, by the template. Any other target, an instance of an expanded
    template among them, is left for the caller to resolve as a stage or a path."""
    pipeline = get_pipeline()
    registered = dict.fromkeys(pipeline.list_stages())
    templates = pipeline.list_templates()
    named = list[str]()
    for target in targets:
        template = None if target in registered else template_target(target, templates)
        if template is None:
            named.append(target)
        elif template not in result["expanded"]:
            named.append(template)
        elif names.resolve_stage_name(target, dict.fromkeys(templates)) == template:
            named.extend(result["expanded"][template])
        else:
            named.append(target)
    return named


def not_expanded_target_message(name: str, result: Expansion) -> str:
    """The refusal of a target naming mapped stage ``name``, which ``result`` did not expand,
    saying what it waits for."""
    return display.compose(
        "'{name}' is not yet expanded: {reason}", name=name, reason=result["not_expanded"][name]
    )


def require_expanded_targets(targets: tuple[str, ...], result: Expansion) -> tuple[str, ...]:
    """``mapped_target_names`` for a command that transfers or restores outputs, which a mapped
    stage not yet expanded has none of.

    Raises:
        click.ClickException: A target names such a mapped stage, saying what it waits for.
    """
    named = mapped_target_names(list(targets), result)
    waiting = dict.fromkeys(name for name in named if name in result["not_expanded"])
    if waiting:
        raise click.ClickException(
            display.join("; ", (not_expanded_target_message(name, result) for name in waiting))
        )
    return tuple(named)


def not_expanded_note(waiting: Mapping[str, str]) -> str:
    """The note that names each mapped stage not yet expanded in ``waiting`` (its name to what it
    waits for) under a header that counts them, as `pivot list` and `pivot params` print it, with
    no trailing newline: each reason with its control characters escaped and its URL user-info
    hidden."""
    lines = [f"Mapped stages, not yet expanded ({len(waiting)}):"]
    for name, why in waiting.items():
        shown = display.safe_line(why)
        lines.extend((f"  {name}", f"    {shown}"))
    return "\n".join(lines)


def resolve_mapped_targets(
    stages: list[str] | None, result: Expansion
) -> tuple[list[str] | None, list[str] | None]:
    """Resolve stage targets after an expansion (``expand_mapped_stages``).

    A bare or qualified name of a stage is resolved as ``resolve_stage_names`` does. An expanded
    template stands for its instances. A template not expanded, or an instance named for one
    (``<template>@<key>``), stands for its producer, whose run would expand it, and is returned
    beside the stages with every template it is mapped over, to show as not yet expanded.
    Returns (stage targets, templates to show; None for every unexpanded one when no target).

    Raises:
        StageNotFoundError: Naming every target that matches no stage or template, an instance
            of an expanded template that has no such key included.
    """
    if not stages:
        return stages, None
    pipeline = get_pipeline()
    registered = pipeline.list_stages()
    templates = pipeline.list_templates()
    known = dict.fromkeys(registered)
    resolved = list[str]()
    shown = list[str]()
    unknown = list[str]()
    for stage in stages:
        name = names.resolve_stage_name(stage, known)
        if name in known:
            resolved.append(name)
            continue
        template = template_target(stage, templates)
        if template is None:
            unknown.append(stage)
        elif template in result["expanded"]:
            if names.resolve_stage_name(stage, dict.fromkeys(templates)) == template:
                resolved.extend(result["expanded"][template])
            else:
                unknown.append(stage)  # an instance of a key the expansion did not add
        else:
            for current in templates_and_upstream([template], pipeline):
                if current not in shown:
                    shown.append(current)
                    resolved.append(pipeline.get_template(current)["source"].producer)
    if unknown:
        raise exceptions.StageNotFoundError(unknown, available_stages=[*registered, *templates])
    return list(dict.fromkeys(resolved)), shown


def run_order(
    targets: list[str] | None, stages: dict[str, RegistryStageInfo] | None = None
) -> list[str]:
    """The execution order a ``pivot repro`` of ``targets`` uses before a template expands:
    stages and templates, an instance target standing for its template
    (``registry.run_target``). A target is a name as a command takes it, bare or qualified.
    ``stages`` is the run's graph, its own stages and templates; None for every one (a run in
    leave-out mode leaves some out, ``engine.graph.get_runnable_stages``)."""
    from pivot import registry
    from pivot.engine import graph as engine_graph

    pipeline = get_pipeline()
    templates = pipeline.list_templates()
    if stages is None:
        # The run's graph: the pipeline's own stages, each template standing for its instances
        stages = {
            name: info
            for name, info in get_graph_stages().items()
            if name in templates or registry.template_of(name, templates) is None
        }
    named = None
    if targets is not None:
        named = [
            registry.run_target(
                mapped_name(target, templates) or names.resolve_stage_name(target, stages),
                templates,
            )
            for target in targets
        ]
        named = list(dict.fromkeys(name for name in named if name in stages))
        if not named:
            return []
    return engine_graph.get_execution_order(
        engine_graph.get_stage_dag(engine_graph.build_graph(stages)), named, single_stage=False
    )


def single_stage_order(stages: list[str]) -> list[str]:
    """The execution order of a ``pivot run`` of ``stages`` (qualified names, no template):
    each after the others whose outputs it reads, otherwise as given (``Engine``'s
    ``single_stage`` order)."""
    from pivot.engine import graph as engine_graph

    return engine_graph.get_execution_order(
        engine_graph.get_stage_dag(engine_graph.build_graph(get_graph_stages())),
        stages,
        single_stage=True,
    )


def run_templates(targets: list[str] | None) -> list[str]:
    """The templates (``Pipeline.map``) a ``pivot repro`` of ``targets`` expands, in the order
    the run reaches them (``run_order``). A run targeted at a producer holds only it and its
    upstream stages, so it expands none."""
    templates = set(get_pipeline().list_templates())
    return [name for name in run_order(targets) if name in templates]


def run_start_tracked_files(*, tolerated: bool, checkout_missing: bool) -> MissingTrackedFiles:
    """The tracked files the run's check before any stage leaves missing
    (``executor.core.verify_tracked_files``), read as that check finds them, without restoring:
    with the run's skip of the loaded stages' own members, a file that ``checkout_missing``
    restores counting as present (``executor.core.find_missing_tracked_files``, whose
    ``restorable`` and ``restored`` name those files), by the restore outside leave-out mode,
    which replaces a socket or FIFO in a tracked file's place and stops on a failure. A run that
    ``tolerated`` a missing file (one given targets) keeps the rest, which its expansions check
    instance outputs against (``expansion.InstanceChecks``). First, as the run's registration in
    the cache does, it refuses a cache whose object store is a mount of its own.

    Raises:
        CacheError: The cache's object store is the root of a mount of its own
            (``naming.require_shared_store``).
        TrackedFileMissingError: The run's refusal: in a run that ``tolerated`` a missing file,
            for one that is, lies inside or holds an output of a loaded stage
            (``ownership.tracked_output_refusal``); in any other run, for every one.
    """
    from pivot import config
    from pivot.executor import core as executor_core
    from pivot.storage import member_skip, naming, ownership

    cache_dir = config.locate_cache_dir()
    naming.require_shared_store(cache_dir)
    # The loaded stages, as the run's start holds them: no instance
    get_pipeline().reset_expansions()
    loaded = get_all_stages()
    project_root = project.get_project_root()
    found = executor_core.find_missing_tracked_files(
        project_root,
        skip=member_skip.own_member_skip(
            project_root, loaded, config.locate_state_dir(), cache_dir / "files"
        ),
        checkout_missing=checkout_missing,
        tolerate_failed_restore=False,
    )
    if found.missing.paths and not tolerated:
        raise exceptions.TrackedFileMissingError(
            found.missing.paths, checkout_attempted=checkout_missing
        )
    if found.missing.paths:
        refusal = ownership.tracked_output_refusal(
            found.missing, ownership.stage_output_paths(project_root, loaded), project_root
        )
        if refusal is not None:
            raise refusal
    return found


def run_dependency_refusal(
    found: MissingTrackedFiles, *, scoped: bool
) -> exceptions.PivotError | None:
    """The refusal a run outside leave-out mode raises before any stage starts over a dependency
    of a stage or template of its graph that no stage produces and that is missing, or None, as
    the run checks it after its restore (``Engine._orchestrate_execution``,
    ``engine.graph.get_runnable_stages``, each path ``found``'s restore creates counting as
    present): a run given target stages (``scoped``) stops on the tracked files that stay
    missing (``run_start_tracked_files``) that a stage reads, naming them; then a run stops on
    the one missing dependency, or on every one."""
    from pivot import registry, types
    from pivot.engine import graph as engine_graph

    templates = get_pipeline().list_templates()
    # The run's graph before it expands: its stages and templates, no instance
    stages = {
        name: info
        for name, info in get_graph_stages().items()
        if name in templates or registry.template_of(name, templates) is None
    }
    store = get_workspace_store()
    assert store is not None, "a run's prediction has a pipeline"
    errors = engine_graph.get_runnable_stages(
        stages,
        store,
        all_pipelines=False,
        on_error=types.OnError.FAIL,
        missing_tracked=found.missing.paths,
        restored_tracked=found.restored,
    ).errors
    if scoped and found.missing.paths:
        read = engine_graph.read_tracked_files(errors, found.missing.paths)
        if read:
            return exceptions.TrackedFileMissingError(
                read,
                checkout_attempted=found.missing.checkout_attempted,
                restore_failed=found.missing.failed,
            )
    if not errors:
        return None
    if len(errors) == 1:
        return errors[0]
    return exceptions.MultipleDependencyError(errors)


def run_start_refusal(
    order: list[str],
    *,
    allow_uncached_incremental: bool,
    force: bool,
    resource_capacity: Mapping[str, int],
    stages: dict[str, RegistryStageInfo] | None = None,
) -> exceptions.PivotError | None:
    """The refusal a run whose execution order is ``order`` raises before any stage starts, or
    None, in the order the run checks them (``Engine``): ``incremental_checks.incremental_refusal``
    over its stages (a template's instances are checked when it expands,
    ``expansion.plan_instances``), then ``run_resource_refusal``. ``stages``: the run's graph,
    which ``order`` is over, as ``run_order`` takes it."""
    templates = set(get_pipeline().list_templates())
    if stages is None:
        stages = get_graph_stages()
    static = [name for name in order if name not in templates]
    refusal = incremental_checks.incremental_refusal(
        static,
        {name: stages[name] for name in static},
        allow_uncached_incremental=allow_uncached_incremental,
        force=force,
    )
    if refusal is not None:
        return refusal
    return run_resource_refusal(order, resource_capacity=resource_capacity, stages=stages)


def run_resource_refusal(
    order: list[str],
    *,
    resource_capacity: Mapping[str, int],
    stages: dict[str, RegistryStageInfo] | None = None,
) -> exceptions.ValidationError | None:
    """The refusal a run whose execution order is ``order`` raises before any stage starts when
    one of its stages or templates requests more of a resource than its capacity, or None
    (``resources.refusal``, ``resource_capacity`` being ``--resources``): its stages first,
    then its templates, each in ``order``, as the run resolves them (``Engine``), so both name
    the same one. ``stages``: as ``run_start_refusal`` takes it."""
    from pivot import resources

    pipeline = get_pipeline()
    templates = set(pipeline.list_templates())
    if stages is None:
        stages = get_graph_stages()
    held = [stages[name] for name in order if name not in templates]
    held += [pipeline.get_template(name)["info"] for name in order if name in templates]
    return resources.refusal(held, resource_capacity)


def removing_stages(
    result: Expansion,
    order: list[str],
    *,
    force: bool = False,
    allow_uncached_incremental: bool = False,
    resource_capacity: Mapping[str, int] | None = None,
    stages: dict[str, RegistryStageInfo] | None = None,
) -> list[str]:
    """The stages and templates of a run whose execution order is ``order`` (``run_order`` of
    its targets) that can lose an orphan in it, in that order: when the run starts
    (``run_start_refusal``, ``resource_capacity`` being ``--resources``, None for none), each
    stage, which loses the instances it keeps from when it was mapped
    (``status.orphaned_instances``), and each template that no template incremental-output
    refusal stops, itself or one it is mapped over, which loses each instance whose key left its
    producer's listing when it expands. Status and ``repro --dry-run`` use this rule so neither
    promises a removal a run never reaches. ``stages``: the run's graph, which ``order`` is
    over, as ``run_order`` takes it."""
    pipeline = get_pipeline()
    templates = set(pipeline.list_templates())
    if run_start_refusal(
        order,
        allow_uncached_incremental=allow_uncached_incremental,
        force=force,
        resource_capacity=resource_capacity or {},
        stages=stages,
    ):
        return []
    refused = set[str]()
    for name in (name for name in order if name in templates):
        upstream = {dep for dep in pipeline.get_template(name)["mapped_deps"].values() if dep}
        instances = {stage: pipeline.get_stage(stage) for stage in result["expanded"].get(name, [])}
        if upstream & refused or incremental_checks.incremental_refusal(
            list(instances),
            instances,
            allow_uncached_incremental=allow_uncached_incremental,
            force=force,
        ):
            refused.add(name)
    return [name for name in order if name not in refused]


def get_workspace_store() -> WorkspaceStore | None:
    """Get a WorkspaceStore for display/path resolution, or None if no pipeline."""
    store_mod = importlib.import_module("pivot.storage.store")

    pipeline = cli_decorators.get_pipeline_from_context()
    if pipeline is None:
        return None
    return store_mod.WorkspaceStore(
        project_root=project.get_project_root(),
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    )


def require_workspace_store() -> WorkspaceStore:
    """Get the WorkspaceStore for the Pipeline in context, raising NoPipelineError if none."""
    store = get_workspace_store()
    if store is None:
        raise NoPipelineError()
    return store


def own_member_skip(
    cache_dir: pathlib.Path, *, attribute_listing_errors: bool = False
) -> track.PvtSkip:
    """The skip that leaves a stage's own ``*.pvt`` member out of what this command discovers
    (``member_skip.own_member_skip``): the loaded pipeline's stages (none without a pipeline)
    decide their outputs, and every other stage's recorded lock or ``--no-commit`` record
    decides its own. ``cache_dir`` is the cache object root. ``attribute_listing_errors``
    (checkout's) raises ``ownership.ListingLookupError`` for an output whose listing lookup
    fails (``ownership.members_reader``)."""
    from pivot import config
    from pivot.storage import member_skip

    pipeline = cli_decorators.get_pipeline_from_context()
    return member_skip.own_member_skip(
        project.get_project_root(),
        get_all_stages() if pipeline is not None else {},
        config.locate_state_dir(),
        cache_dir,
        attribute_listing_errors=attribute_listing_errors,
    )


class RestorableTracked(NamedTuple):
    """The tracked paths an untargeted checkout restores before any stage reads them
    (``restorable_tracked_files``)."""

    files: dict[str, track.PvtData]
    """Each such path, with its ``.pvt`` data."""
    linked: frozenset[str]
    """Each directory of ``files`` that the restore links as the cache's whole tree, a symlink
    to that tree (``executor.tracked_restore.links_tree``)."""


def restorable_tracked_files(
    cache_dir: pathlib.Path,
    tracked: Mapping[str, track.PvtData],
    *,
    checkout_modes: list[CheckoutMode],
    listing_errors: dict[pathlib.Path, OSError] | None = None,
) -> RestorableTracked:
    """The paths of ``tracked`` (the checkout's discovered ``.pvt`` files) the workspace lacks
    whose objects the cache at ``cache_dir`` (the cache object root) holds: a file's object, or
    a directory's listing and every file object it names; with each directory that the restore
    with ``checkout_modes`` links as the cache's whole tree. A checkout with no targets
    restores them before any stage reads them, so its expansion of the mapped stages
    (``expand_mapped_stages``'s ``restorable`` and ``linked``) counts them as present at their
    recorded hash, and a linked one as the symlink it becomes.

    This is not the run's rule (``executor.core.find_missing_tracked_files``): the run stops
    before any stage when one tracked path cannot be restored, while checkout restores and
    reports each path itself, so one corrupt or missing listing leaves that path out here and
    every other path is still restored. ``listing_errors``, which only checkout passes,
    receives each directory whose listing lookup raised an ``OSError``, left out here too;
    without it that ``OSError`` propagates."""
    from pivot import types
    from pivot.executor import tracked_restore
    from pivot.storage import cache as cache_mod
    from pivot.storage import naming
    from pivot.storage import track as track_mod

    links_refused = naming.register_refuses_links(cache_dir.parent)
    files = dict[str, track_mod.PvtData]()
    linked = set[str]()
    for path, data in tracked.items():
        if pathlib.Path(path).exists():
            continue
        record = track_mod.pvt_to_hash_info(data)
        if not types.is_dir_hash(record):
            if cache_mod.resolve_cache_object_path(cache_dir, record["hash"]) is not None:
                files[path] = data
            continue
        try:
            members = track_mod.tracked_members(pathlib.Path(path), data, cache_dir)
        except (exceptions.ListingMissingError, exceptions.CorruptListingError):
            continue
        except OSError as error:
            if listing_errors is None:
                raise
            listing_errors[pathlib.Path(path)] = error
            continue
        if not all(
            cache_mod.resolve_cache_object_path(cache_dir, entry["hash"]) is not None
            for entry in members["files"]
        ):
            continue
        files[path] = data
        if tracked_restore.links_tree(
            pathlib.Path(path),
            record,
            members,
            cache_dir.parent,
            checkout_modes,
            links_refused=links_refused,
        ):
            linked.add(path)
    return RestorableTracked(files, frozenset(linked))


def warned_in_context() -> set[str]:
    """The warnings about ``.pvt`` files this command has printed, kept in its click context
    (``track.discover_pvt_files``' ``warned``): a pull and the checkout it runs, or a status and
    the pull count it shows, discover the files twice and say each thing they skip once. A new
    command starts with none; outside a command the set is a new one each time."""
    ctx = click.get_current_context(silent=True)
    if ctx is None:
        return set[str]()
    if ctx.obj is None:
        ctx.obj = {}
    obj = cast("dict[str, Any]", ctx.obj)
    warned = obj.get(_WARNED_CONTEXT_KEY)
    if not isinstance(warned, set):
        warned = obj[_WARNED_CONTEXT_KEY] = set[str]()
    return cast("set[str]", warned)


def _json_default(obj: Any) -> Any:  # noqa: ANN401 - json.dumps default requires Any
    """Handle non-standard JSON types in JSONL output."""
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, set):
        # Convert to sorted list for JSON serialization (deterministic output)
        # Cast needed because isinstance(obj, set) doesn't narrow the element type
        return sorted(cast("set[Any]", obj), key=str)
    # Let json.dumps raise TypeError for truly unserializable types
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def emit_jsonl(event: object) -> None:
    """Emit a single JSONL event to stdout with flush for streaming.

    Handles StrEnum values automatically. Sets are converted to sorted lists. A non-finite
    float is written as a string (``display.to_json``). Other non-serializable types will
    raise TypeError.
    """
    print(display.to_json(event, default=_json_default), flush=True)


def get_cli_context(ctx: click.Context) -> CliContext:
    """Get CLI context with defaults if not set."""
    if ctx.obj:
        return ctx.obj
    # Return dict matching CliContext structure to avoid circular import
    return {"verbose": False, "quiet": False}


def stages_to_list(stages: tuple[str, ...]) -> list[str] | None:
    """Convert Click's stage tuple to list or None if empty."""
    return list(stages) if stages else None


def resolve_stage_names(stages: list[str] | None) -> list[str] | None:
    """Resolve bare or pipeline-qualified stage names to registered stage names.

    Raises StageNotFoundError naming every target that matches no registered stage.
    """
    if not stages:
        return stages
    registered = list_stages()
    known = dict.fromkeys(registered)
    resolved = [names.resolve_stage_name(stage, known) for stage in stages]
    unknown = [stage for stage, name in zip(stages, resolved, strict=True) if name not in known]
    if unknown:
        raise exceptions.StageNotFoundError(unknown, available_stages=registered)
    return resolved


def remote_run_cache_ref(flag: bool | None, *, remote_name: str | None = None) -> RemoteRef | None:
    """The remote whose run-cache rows the command reads (`pivot repro`, `status`, `pull`) or
    sends (`pivot push`): the remote ``remote_name`` (`push -r NAME`; None: the default remote)
    when ``--remote-run-cache`` is given (``flag`` True), or when neither it nor
    ``--no-remote-run-cache`` is (``flag`` None) and ``remote.run_cache`` is true; None
    otherwise. A remote it cannot open is refused (``_remote_ref``)."""
    from pivot import config

    return _remote_ref(
        flag, "--remote-run-cache", "remote.run_cache", config.get_remote_run_cache, remote_name
    )


def push_ref(flag: bool | None) -> RemoteRef | None:
    """The remote `pivot repro` pushes each stage it finishes to: the default remote when
    ``--push`` is given (``flag`` True), or when neither it nor ``--no-push`` is (``flag`` None)
    and ``remote.push_on_repro`` is true; None otherwise. Refused as ``remote_run_cache_ref``
    refuses."""
    from pivot import config

    return _remote_ref(
        flag, "--push", "remote.push_on_repro", config.get_remote_push_on_repro, None
    )


def _remote_ref(
    flag: bool | None,
    option: str,
    key: str,
    configured: Callable[[], bool],
    remote_name: str | None,
) -> RemoteRef | None:
    """The remote ``remote_name`` (None: the default remote) when ``flag`` asks for it
    (``option`` given: True; its ``--no-`` form: False), or when there is no flag (None) and the
    config ``key`` is true (``configured``, read only then); None otherwise. The remote is opened
    once (``sync.create_remote_from_name``); one it cannot open (no remote configured, several
    and no ``default_remote``, no remote of that name, the backend's library not installed) is
    refused, exit 1, naming what asked for it (and, for ``key``, how to turn it off), then the
    cause, which names the setting to fix."""
    from pivot.remote import run_cache

    try:
        return run_cache.configured_remote(
            flag, remote_name=remote_name, option=option, key=key, configured=configured
        )
    except exceptions.RemoteError as error:
        raise click.ClickException(error.format_user_message()) from error


# A --watch, --serve or --tui session takes neither remote option: the refusal of either one
# there, and the note for a config key that would turn one on
_REMOTE_OPTIONS_IN_A_SESSION = (
    "--push and --remote-run-cache do not work with --watch, --serve or --tui: "
    + "use a one-shot repro command."
)
_REMOTE_KEYS_IN_A_SESSION = (
    "remote.run_cache and remote.push_on_repro do not apply with --watch, --serve or --tui: this "
    + "session reads and pushes no run-cache row."
)


def repro_remote_refs(  # noqa: PLR0913 - one flag per mode that decides
    remote_run_cache: bool | None,
    push: bool | None,
    *,
    watch: bool,
    serve: bool,
    tui: bool,
    dry_run: bool,
    explain: bool,
) -> tuple[RemoteRef | None, RemoteRef | None]:
    """The remotes a `pivot repro` run reads run-cache rows from (``remote_run_cache_ref``) and
    pushes each stage it finishes to (``push_ref``), from ``--remote-run-cache`` and ``--push``
    (None: neither form given) and their config keys, each resolved once, before any stage.

    A --watch, --serve or --tui session takes neither option, with --dry-run or --explain too:
    either one given is refused (exit 2), and a config key that would turn one on there is named
    once on stderr and gives no remote. Else --dry-run and --explain finish no stage: ``--push``
    with either is refused (exit 2), and ``remote.push_on_repro`` there is named once on stderr
    and pushes nothing; they read the remote's rows through the run-cache walk
    (``status.walk_run_cache``) and push nothing. Only a one-shot run, and --dry-run and
    --explain outside those sessions, get the remote they read rows from."""
    from pivot import config

    if watch or serve or tui:
        if remote_run_cache or push:
            raise click.UsageError(_REMOTE_OPTIONS_IN_A_SESSION)
        if (remote_run_cache is None and config.get_remote_run_cache()) or (
            push is None and config.get_remote_push_on_repro()
        ):
            click.echo(_REMOTE_KEYS_IN_A_SESSION, err=True)
        return None, None
    if dry_run or explain:
        option = "--explain" if explain else "--dry-run"
        if push:
            why = "it finishes no stage" if explain else "a dry run finishes no stage"
            raise click.UsageError(f"--push cannot be used with {option}: {why}")
        if push is None and config.get_remote_push_on_repro():
            click.echo(
                f"remote.push_on_repro does not apply to {option}: it pushes nothing", err=True
            )
        return remote_run_cache_ref(remote_run_cache), None
    return remote_run_cache_ref(remote_run_cache), push_ref(push)


def row_pushes_line(head: str, pushes: Iterable[RowPush], *, not_committed: bool) -> str:
    """``head``, then how many of ``pushes`` had each outcome, in the order of
    ``RowPush.outcome``; ``not committed`` only where a run counts it (`pivot repro --push`)."""
    counts = collections.Counter(pushed.outcome for pushed in pushes)
    parts = [
        f"{counts['created']} created",
        f"{counts['already']} already on the remote",
        f"{counts['repaired']} repaired",
        f"{counts['replaced']} replaced",
        f"{counts['unreadable']} unreadable",
        f"{counts['no_row']} without a row",
        *([f"{counts['not_committed']} not committed"] if not_committed else []),
        f"{counts['failed']} failed",
    ]
    return f"{head}: {', '.join(parts)}"


class TransferProgress:
    """Context manager for transfer progress bars."""

    _action: str
    _bar: async_tqdm[Any] | None
    _show: bool

    def __init__(self, action: str, *, quiet: bool = False) -> None:
        self._action = action
        self._bar = None
        self._show = sys.stderr.isatty() and not quiet

    def __enter__(self) -> TransferProgress:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        if self._bar is not None:
            self._bar.close()

    def callback(self, completed: int, total: int, filename: str) -> None:
        if not self._show:
            return
        if self._bar is None:
            self._bar = async_tqdm(
                total=total,
                file=sys.stderr,
                dynamic_ncols=True,
                leave=False,
                unit="file",
            )
        self._bar.desc = f"{self._action} {display.escape_control(filename)}"
        self._bar.update(completed - self._bar.n)


def print_transfer_errors(errors: list[str], max_shown: int = 5) -> None:
    """Print transfer errors with truncation for long lists."""
    if not errors:
        return
    for err in errors[:max_shown]:
        shown = display.safe_line(err)
        click.echo(f"  Error: {shown}", err=True)
    if len(errors) > max_shown:
        click.echo(f"  ... and {len(errors) - max_shown} more errors", err=True)
