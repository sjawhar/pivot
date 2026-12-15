"""The start of a run: every check ``Engine._orchestrate_execution`` makes before its first
stage, in its order, as the one function (``plan``) that the run and each prediction of it call:
``pivot repro --dry-run`` and ``--explain``, ``pivot run --dry-run`` and ``--explain``, and the
dry run and ``--explain`` of ``pivot repro --all --keep-going``. So each prediction refuses or
fails exactly when, and as, its run does, and decides with the plan the run decides with.
``pivot status`` and ``pivot.api.stage_decisions`` name each stage's outcome and take none of
these refusals; status asks only whether a run of the same targets starts, so it promises no
removal of an orphan that run never reaches.

The run passes ``writes``: it registers the project in the cache (``naming.register_use``) and
restores the missing tracked files that ``--checkout-missing`` brings back
(``executor.core.verify_tracked_files``, which plans each restore before it writes). A
prediction passes the read-only versions of both (``naming.check_use``,
``executor.core.find_missing_tracked_files``), which make every check the writing ones make
before their first write. A failure only a write meets (a full disk, an I/O error, a change
between a read and the write, a register this user cannot write on a writable filesystem) is
the run's alone.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple

from pivot import (
    config,
    discovery,
    display,
    exceptions,
    expansion,
    incremental_checks,
    parameters,
    project,
    registry,
    resources,
)
from pivot import state_dir as state_dir_mod
from pivot.engine import graph as engine_graph
from pivot.executor import core as executor_core
from pivot.storage import member_skip, naming, ownership
from pivot.storage import store as store_mod

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping

    from networkx import DiGraph

    from pivot.registry import PipelineLike, RegistryStageInfo
    from pivot.types import OnError

_logger = logging.getLogger(__name__)

RELOAD_THE_SESSION = (
    "Save .pivot/config.yaml or pipeline.py to reload the pipeline, or start the session again"
)
"""The remedy a watch or serve session gives for a pipeline its state no longer matches."""


class Start(NamedTuple):
    """The plan a run starts with (``plan``). An empty ``execution_order`` runs nothing."""

    found: executor_core.MissingTrackedFiles
    """The missing tracked files the run keeps going with, and, for a prediction, those the
    ``--checkout-missing`` restore would bring back, which it decides as present. The run has
    restored them already, so it lists none."""
    stages: dict[str, RegistryStageInfo]
    """The stages and mapped stages (templates) of the run's graph that it keeps."""
    left_out: dict[str, exceptions.DependencyNotFoundError]
    """Each stage and template the run leaves out for a missing input (leave-out mode)."""
    targets: list[str]
    """The targets as given, those the run keeps in leave-out mode: its history records them."""
    left_out_targets: dict[str, exceptions.DependencyNotFoundError]
    """Each target the run leaves out, as given, with its cause (leave-out mode)."""
    store: store_mod.WorkspaceStore
    graph: DiGraph[str]
    """The bipartite graph of the stages and templates the run keeps."""
    stage_dag: DiGraph[str]
    execution_order: list[str]
    """The stages and templates the run reaches, in its order; none when it runs nothing."""
    run_templates: list[str]
    """The templates of ``execution_order``, which the run expands."""
    stage_order: list[str]
    """The stages of ``execution_order``."""
    stage_resources: dict[str, dict[str, int]]
    capacities: dict[str, int]
    overrides: parameters.ParamsOverrides
    checks: expansion.InstanceChecks
    """What the run checks each template's instances against when it expands it."""


class StartInvalid(Exception):  # noqa: N818 - a watch session's signal, not an error it shows
    """In a watch or serve session (``watching``), a start check the session answers by
    invalidating its pipeline, not by raising: ``message`` is what it shows, and a missing
    input carries the missing dependencies, which the session waits for (``dep_errors``)."""

    def __init__(
        self, message: str, *, dep_errors: list[exceptions.DependencyNotFoundError] | None = None
    ) -> None:
        super().__init__(message)
        self.message: str = message
        self.dep_errors: list[exceptions.DependencyNotFoundError] | None = dep_errors


def plan(  # noqa: C901, PLR0912, PLR0913, PLR0915 - the run's steps, in its order, and its options
    pipeline: PipelineLike,
    stages: list[str] | None,
    *,
    single_stage: bool,
    force: bool,
    on_error: OnError,
    all_pipelines: bool,
    allow_uncached_incremental: bool,
    checkout_missing: bool,
    resource_capacity: Mapping[str, int],
    cpu_capacity: int,
    cache_dir: pathlib.Path,
    writes: bool,
    watching: bool = False,
    awaiting_inputs: bool = False,
    on_inputs_met: Callable[[], None] | None = None,
    allow_missing: bool = False,
    warn: bool = True,
) -> Start:
    """The checks a run of ``stages`` (resolved names, an instance's included; None for every
    stage) makes before its first stage, in its order, and the plan it starts with. Each check
    refuses with the run's own error.

    In order:
    1. The pipeline's state directories and source files are the ones it loaded with, and no
       cache in the project hides one of its workspace paths (``discovery``).
    2. The registration in ``cache_dir`` (``writes``: ``naming.register_use``; else
       ``naming.check_use``).
    3. The mapped targets: an instance target stands for its template, which adds that instance
       alone (``expansion.mapped_targets``).
    4. The tracked files (``writes``: ``executor.core.verify_tracked_files``, restoring with
       ``checkout_missing``; else ``executor.core.find_missing_tracked_files``, then
       ``executor.core.tolerated_missing``), a missing one tolerated in leave-out mode and in a
       run given targets, whose restore keeps stopping on a failure.
    5. A warning for each tracked file saved inside a stage output before ``track`` refused that
       (``ownership.saved_input_warnings``).
    6. The missing inputs (``engine.graph.get_runnable_stages``): a run given targets stops on a
       missing tracked file a stage reads; a run in leave-out mode leaves out each stage with a
       missing input, with a ``Skipping:`` warning each, and every target whose stage it leaves
       out (``expansion.keep_targets``); any other run stops on the one missing input, or on
       every one. ``allow_missing``, which only a prediction takes, skips 4 and 6.
    7. An unknown target stage, and, for a run of named stages only (``single_stage``), a
       target that is a template (``expansion.single_stage_refusal``).
    8. The execution order; with none, the run runs nothing and the start ends here.
    9. The incremental outputs of its stages (``incremental_checks.incremental_refusal``).
    10. Each stage's and template's resource request against ``resource_capacity``
        (``--resources``) over the configured capacities, ``cpu`` being ``cpu_capacity``
        (``resources.resolve``), plain stages first.
    11. ``params.yaml`` (``parameters.load_params_yaml``; a value a params class rejects is
        that stage's ``cannot_run``, not an error here).

    ``watching``: a watch or serve session, which reloads where 1 refuses and waits for a
    missing input or an edit where 6, 10 or 11 refuse (``StartInvalid``). ``awaiting_inputs``:
    the session replays a run that missing inputs stopped, so a target still missing one stays
    out, and ``on_inputs_met`` is called once 6 passes. Without ``warn`` (``pivot status``,
    which asks only whether the run starts) neither 5 nor 6 warns.

    Raises:
        StartInvalid: With ``watching``, where the session invalidates its pipeline.
        PivotError: The refusal of the check that refuses, as the run gives it.
        OSError: With ``writes``, a write that fails.
    """
    project_root = project.get_project_root()
    remedy = {"remedy": RELOAD_THE_SESSION} if watching else {}
    try:
        discovery.require_current_state_dirs(pipeline, **remedy)
        discovery.require_current_source_files(pipeline, **remedy)
        discovery.refuse_cache_overlaps(pipeline, project_root)
    except exceptions.PipelineConfigError as exc:
        if not watching:
            raise
        raise StartInvalid(display.text_of(exc)) from exc

    if writes:
        # Register the project before any stage runs or restores. A stage that executes takes
        # its first naming unit at its commit, possibly hours later; a stage skipped with its
        # outputs in place takes none; and a peer's `pivot gc` reads only registered projects.
        naming.register_use(cache_dir, project_root, state_dir_mod.locate_state_dir(project_root))
    else:
        naming.check_use(cache_dir)

    pipeline.reset_expansions()
    all_stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}
    templates = {name: pipeline.get_template(name) for name in pipeline.list_templates()}
    targets = list(stages) if stages else list[str]()
    wanted = dict[str, dict[str, set[str]]]()
    if stages:
        stages, wanted = expansion.mapped_targets(stages, templates)
    leave_out = engine_graph.is_leave_out_mode(
        all_pipelines=all_pipelines, on_error=on_error, watching=watching
    )
    scoped = bool(stages) and not leave_out and not watching
    tolerate_missing = leave_out or scoped
    outputs = ownership.stage_output_paths(project_root, all_stages) if tolerate_missing else None
    state_dir = config.get_state_dir()
    skip = member_skip.own_member_skip(project_root, all_stages, state_dir, cache_dir / "files")
    found = executor_core.MissingTrackedFiles(
        missing=ownership.MissingTracked(paths=[], checkout_attempted=checkout_missing),
        restorable={},
        restored={},
    )
    if writes and not allow_missing:
        found = found._replace(
            missing=executor_core.verify_tracked_files(
                project_root,
                checkout_missing=checkout_missing,
                skip=skip,
                tolerate_missing=tolerate_missing,
                # A targeted run keeps the restore that stops on a failure and replaces a socket
                # or FIFO in a tracked file's place, as outside leave-out mode
                tolerate_failed_restore=leave_out,
                outputs=outputs,
            )
        )
    elif not allow_missing:
        found = executor_core.find_missing_tracked_files(
            project_root,
            skip=skip,
            checkout_missing=checkout_missing,
            tolerate_failed_restore=leave_out,
        )
        found = found._replace(
            missing=executor_core.tolerated_missing(
                found.missing, project_root, tolerate_missing=tolerate_missing, outputs=outputs
            )
        )

    # The bipartite graph: a template is a node of it, reading its source directory, until the
    # run expands it
    graph_stages = {**all_stages, **{name: t["info"] for name, t in templates.items()}}
    graph = engine_graph.build_graph(graph_stages)
    store = store_mod.WorkspaceStore(
        project_root=project_root,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    )
    # Warn once per run about a tracked file saved inside one of these outputs before track
    # refused that; the store fails the stage before it would remove the file
    for warning in (
        ownership.saved_input_warnings(
            project_root, all_stages, store, state_dir, cache_dir / "files"
        )
        if warn
        else []
    ):
        _logger.warning(warning)

    runnable: dict[str, RegistryStageInfo] | None = graph_stages
    dep_errors = list[exceptions.DependencyNotFoundError]()
    left_out = dict[str, exceptions.DependencyNotFoundError]()
    if not allow_missing:
        runnable, dep_errors, left_out, _ = engine_graph.get_runnable_stages(
            graph_stages,
            store,
            all_pipelines=all_pipelines,
            on_error=on_error,
            missing_tracked=found.missing.paths,
            restored_tracked=found.restored,
        )
    if scoped and found.missing.paths:
        read = engine_graph.read_tracked_files(dep_errors, found.missing.paths)
        if read:
            raise exceptions.TrackedFileMissingError(
                read,
                checkout_attempted=found.missing.checkout_attempted,
                restore_failed=found.missing.failed,
            )
        _logger.debug(
            "Tracked files missing that no loaded stage reads: %s", ", ".join(found.missing.paths)
        )
    if runnable is not None:
        # Skip broken stages but continue with healthy pipelines
        for error in dep_errors:
            if warn:
                _logger.warning("Skipping: %s", error.format_user_message())
    if runnable is None or (dep_errors and not runnable):
        missing = (
            dep_errors[0]
            if runnable is None and len(dep_errors) == 1
            else exceptions.MultipleDependencyError(dep_errors)
        )
        if not watching:
            raise missing
        raise StartInvalid(missing.format_user_message(), dep_errors=dep_errors)
    if on_inputs_met is not None:
        on_inputs_met()

    left_out_targets = dict[str, exceptions.DependencyNotFoundError]()
    stage_dag = engine_graph.get_stage_dag(graph)
    nothing = Start(
        found=found,
        stages=runnable,
        left_out=left_out,
        targets=targets,
        left_out_targets=left_out_targets,
        store=store,
        graph=graph,
        stage_dag=stage_dag,
        execution_order=[],
        run_templates=[],
        stage_order=[],
        stage_resources={},
        capacities={},
        overrides={},
        checks=expansion.InstanceChecks(
            wanted=wanted,
            missing_tracked=found.missing,
            allow_uncached_incremental=allow_uncached_incremental,
            force=force,
        ),
    )
    if awaiting_inputs and stages and dep_errors:
        # Across all pipelines with keep-going, a stage still missing an input stays out
        stages = [stage for stage in stages if stage in runnable]
        targets = [t for t in targets if registry.run_target(t, templates) in runnable]
        if not stages:
            return nothing._replace(targets=targets)
    if leave_out and targets:
        # A target left out for a missing input, its stage's or one upstream of it, is no
        # unknown stage: the run runs the other targets, and the command then fails naming it
        kept = expansion.keep_targets(targets, templates, left_out)
        left_out_targets = kept.left_out_targets
        if not kept.targets:
            return nothing._replace(left_out_targets=left_out_targets)
        targets, stages, wanted = kept.targets, kept.stages, kept.wanted
    if dep_errors:
        graph = engine_graph.build_graph(runnable)
        stage_dag = engine_graph.get_stage_dag(graph)

    if stages:
        registered = set(stage_dag.nodes())
        unknown = [stage for stage in stages if stage not in registered]
        if unknown:
            raise exceptions.StageNotFoundError(unknown, available_stages=list(registered))
        if single_stage:
            for name in stages:
                if name in templates:
                    raise expansion.single_stage_refusal(name, templates[name])

    nothing = nothing._replace(
        targets=targets,
        left_out_targets=left_out_targets,
        graph=graph,
        stage_dag=stage_dag,
        checks=nothing.checks._replace(wanted=wanted),
    )
    execution_order = engine_graph.get_execution_order(stage_dag, stages, single_stage=single_stage)
    if not execution_order:
        return nothing
    run_templates = [name for name in execution_order if name in templates]
    stage_order = [name for name in execution_order if name not in templates]

    refusal = incremental_checks.incremental_refusal(
        stage_order,
        all_stages,
        allow_uncached_incremental=allow_uncached_incremental,
        force=force,
    )
    if refusal is not None:
        raise refusal

    try:
        stage_resources, capacities = resources.resolve(
            [all_stages[name] for name in stage_order],
            cpu_capacity,
            resource_capacity,
            templates=[templates[name]["info"] for name in run_templates],
        )
    except exceptions.ValidationError as exc:
        if not watching:
            raise
        raise StartInvalid(display.text_of(exc)) from exc
    # A template holds no resource: it runs nothing, its instances do
    stage_resources.update({name: {} for name in run_templates})

    try:
        overrides = parameters.load_params_yaml(pipeline, validate_values=False)
    except (exceptions.ParamsError, exceptions.PipelineConfigError) as exc:
        if not watching:
            raise
        raise StartInvalid(display.text_of(exc)) from exc

    return nothing._replace(
        execution_order=execution_order,
        run_templates=run_templates,
        stage_order=stage_order,
        stage_resources=stage_resources,
        capacities=capacities,
        overrides=overrides,
    )
