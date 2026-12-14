"""The dry run and ``--explain`` of ``pivot repro`` in leave-out mode
(``engine.graph.is_leave_out_mode``: ``--all --keep-going``, outside a watch session): the
decisions that run makes before it expands a mapped stage (``plan_run``), reading only, and what
it would then run (``explanations``), as ``Engine._orchestrate_execution`` decides both, with a
row for each mapped stage that does not expand, of the kind the run's decision about it gives
(``status_cli.explain_rows``). Any other mode is shown by ``cli/repro.py`` ``_get_explanations``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple

from pivot import config, exceptions, expansion, project
from pivot.cli import helpers as cli_helpers
from pivot.engine import graph as engine_graph
from pivot.types import OnError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pivot.cli.status import Explained
    from pivot.executor.core import MissingTrackedFiles
    from pivot.registry import RegistryStageInfo
    from pivot.remote.run_cache import RemoteRef
    from pivot.status import WalkResult
    from pivot.types import StageExplanation

_logger = logging.getLogger(__name__)


class Plan(NamedTuple):
    """What a run in leave-out mode decides before it expands a mapped stage (``plan_run``)."""

    found: MissingTrackedFiles
    """The missing tracked files, split by whether the ``--checkout-missing`` restore brings them
    back (``executor.core.find_missing_tracked_files``, by the rule
    ``MissingTrackedFiles.restorable`` gives). A path it brings back counts as present, however
    a stage reads it, and nothing restores it; any other stays missing, as in the run."""
    stages: dict[str, RegistryStageInfo]
    """The run's own stages and templates that it keeps."""
    left_out: dict[str, exceptions.DependencyNotFoundError]
    """Each stage and template the run leaves out, with its cause."""
    targets: list[str] | None
    """The targets the run keeps; None for every stage."""
    left_out_targets: dict[str, exceptions.DependencyNotFoundError]
    """Each target the run leaves out, as given, with its cause."""
    wanted: dict[str, dict[str, set[str]]]
    """The keys each template expands when the kept targets name instances
    (``expansion.mapped_targets``)."""


def plan_run(stages_list: list[str] | None, *, checkout_missing: bool) -> Plan:
    """The decisions ``pivot repro --all --keep-going`` makes before it expands a mapped stage,
    made in its order (``Engine._orchestrate_execution`` in leave-out mode), reading only.

    It refuses a cache whose object store is a mount of its own, as the run's registration in
    the cache does before anything else (``naming.require_shared_store``); finds the missing
    tracked files with the run's skip, built from the loaded stages
    (``executor.core.find_missing_tracked_files``; with ``checkout_missing`` each tracked path
    that the restore brings back counts as present, as ``Plan.found`` says, and nothing is
    restored); stops on one that is, lies inside or contains an output of a loaded stage
    (``ownership.tracked_output_refusal``), as the run start does; leaves out each stage with a
    missing input and every stage downstream of it, with one ``Skipping:`` warning per missing
    input (``engine.graph.get_runnable_stages``); and leaves out each target whose stage it
    leaves out (``expansion.keep_targets``, which the run calls too).

    Raises:
        CacheError: The cache's object store is the root of a mount of its own.
        TrackedFileMissingError: A missing tracked file that the restore does not bring back
            overlaps an output of a loaded stage.
        MultipleDependencyError: Every stage is left out.
    """
    from pivot.executor import core as executor_core
    from pivot.storage import member_skip, naming, ownership

    cache_dir = config.locate_cache_dir()
    naming.require_shared_store(cache_dir)
    pipeline = cli_helpers.get_pipeline()
    # The loaded stages, as the run start holds them: no instance
    pipeline.reset_expansions()
    loaded = cli_helpers.get_all_stages()
    templates = {name: pipeline.get_template(name) for name in pipeline.list_templates()}
    project_root = project.get_project_root()
    found = executor_core.find_missing_tracked_files(
        project_root,
        skip=member_skip.own_member_skip(
            project_root, loaded, config.locate_state_dir(), cache_dir / "files"
        ),
        checkout_missing=checkout_missing,
    )
    if found.missing.paths:
        refusal = ownership.tracked_output_refusal(
            found.missing, ownership.stage_output_paths(project_root, loaded), project_root
        )
        if refusal is not None:
            raise refusal
    runnable, errors, left_out, _ = engine_graph.get_runnable_stages(
        cli_helpers.get_graph_stages(),
        cli_helpers.require_workspace_store(),
        all_pipelines=True,
        on_error=OnError.KEEP_GOING,
        missing_tracked=found.missing.paths,
        restored_tracked=found.restored,
    )
    for error in errors:
        _logger.warning("Skipping: %s", error.format_user_message())
    if runnable is None or (errors and not runnable):
        raise exceptions.MultipleDependencyError(errors)
    kept = expansion.keep_targets(stages_list or [], templates, left_out)
    return Plan(
        found=found,
        stages=runnable,
        left_out=left_out,
        targets=None if stages_list is None else kept.targets,
        left_out_targets=kept.left_out_targets,
        wanted=kept.wanted,
    )


def _scheduled(
    plan: Plan, kept: expansion.Expansion, order: list[str]
) -> tuple[list[str] | None, list[str] | None]:
    """The stages the leave-out dry run explains for the targets it keeps, and the mapped stages
    it shows a row for, as the run's own execution order holds them: ``order``, the order the
    run schedules for those targets over the stages and mapped stages it keeps
    (``cli_helpers.run_order``, as ``Engine._orchestrate_execution`` orders them, each instance
    target standing for its mapped stage), every stage upstream of a mapped stage included.
    Each stage of it is explained, and so is every instance of each mapped stage of it that
    expands (``kept``), which the run adds and runs; each mapped stage of it that does not
    expand has a row. With no target the order holds every stage and mapped stage the run
    keeps, for which None and None stand: every stage explained, every row shown."""
    if plan.targets is None:
        return None, None
    templates = set(cli_helpers.get_pipeline().list_templates())
    stages = [name for name in order if name not in templates]
    stages += [
        instance
        for name in order
        if name in kept["expanded"]
        for instance in kept["expanded"][name]
    ]
    return stages, [name for name in order if name in templates and name not in kept["expanded"]]


def explanations(  # noqa: PLR0913 - the run's options, each shown as the run takes it
    stages_list: list[str] | None,
    *,
    force: bool,
    no_commit: bool,
    allow_uncached_incremental: bool,
    resource_capacity: Mapping[str, int],
    checkout_missing: bool,
    remote: RemoteRef | None = None,
) -> Explained:
    """What ``pivot repro --all --keep-going`` of ``stages_list`` would do, for ``--dry-run``
    and ``--explain``: the stage explanations, a row for each mapped stage that does not expand
    (``status_cli.explain_rows``), each orphaned instance the run would remove, mapped to its
    stage or mapped stage (``status.orphaned_instances``: of each stage the run holds and each
    mapped stage it expands without refusing, ``cli_helpers.removing_stages``, unless it commits
    nothing), and each target it leaves out. The command refuses ``--allow-missing`` in this
    mode, so no missing input is allowed.

    The run's decisions before it expands (``plan_run``) leave out stages and targets; when
    targets were left out and none is left, nothing is explained, as the run runs nothing. The
    run's refusals before any stage starts, of an incremental output and of a resource request
    over its capacity (``resource_capacity`` being ``--resources``), are raised, before anything
    is shown, exactly when the run raises them (``cli_helpers.run_start_refusal`` over the stages
    it keeps). The mapped stages expand as the run would expand them, each over a producer that
    ``skip.decide`` names skip, restore or run_cache (a template whose producer the run runs
    waits for it, also when a pull would bring that producer up to date), each template adding
    the instances ``expansion.plan_instances`` plans over the run's checks, or failing with its
    reason, and with ``no_commit`` the keys are read as that run reads them. A template the run
    fails (``expansion.Expansion``'s ``refused``) has a row that says so, not a not-expanded
    one, and so does each template the run blocks behind it. The targets stand for the run's own
    execution order for them (``_scheduled``): each stage of it, every stage upstream of a
    mapped stage included, the instances of each mapped stage of it that expands, and a row for
    each mapped stage of it that does not. A left-out stage, every
    instance of a left-out mapped stage, its row and its orphaned instances are not shown, and a
    left-out stage changes no orphan the run would remove (``cli_helpers.removing_stages`` over
    the stages the run keeps). Each stage, the producers of the mapped stages included, is
    decided as if each missing tracked file the ``--checkout-missing`` restore brings back were
    present (``Plan.found``), however the stage reads it (``status.walk_run_cache``).
    With ``remote`` (``--remote-run-cache``), the run-cache walk on it decides each stage, the
    mapped stages' producers included (``status.walk_run_cache``), as for any other mode.
    """
    from pivot import status as status_mod
    from pivot.cli import status as status_cli

    plan = plan_run(stages_list, checkout_missing=checkout_missing)
    if plan.left_out_targets and not plan.targets:
        # Every target is left out; no target would explain every stage
        return status_cli.Explained(
            explanations=[], rows=[], orphans={}, left_out_targets=plan.left_out_targets
        )
    pipeline = cli_helpers.get_pipeline()
    # The run's own execution order for its targets, which its refusal before any stage starts,
    # the orphans it removes and the stages shown for its targets all follow
    order = cli_helpers.run_order(plan.targets, plan.stages)
    refusal = cli_helpers.run_start_refusal(
        order,
        allow_uncached_incremental=allow_uncached_incremental,
        force=force,
        resource_capacity=resource_capacity,
        stages=plan.stages,
    )
    if refusal is not None:
        raise refusal
    checks = expansion.InstanceChecks(
        wanted=plan.wanted,
        missing_tracked=plan.found.missing,
        allow_uncached_incremental=allow_uncached_incremental,
        force=force,
    )
    known: dict[str, StageExplanation] | None = None
    walked: WalkResult | None = None
    if remote is None:
        result, known = cli_helpers.expand_mapped_stages(
            force=force,
            restorable=plan.found.restorable,
            linked=plan.found.linked,
            checks=checks,
            no_commit=no_commit,
        )
    else:
        result, walked = cli_helpers.expand_mapped_stages_walked(
            remote,
            force=force,
            restorable=plan.found.restorable,
            linked=plan.found.linked,
            checks=checks,
            no_commit=no_commit,
        )
    kept = expansion.without_templates(result, plan.left_out)
    removing = (
        []
        if no_commit
        else cli_helpers.removing_stages(
            kept,
            order,
            force=force,
            allow_uncached_incremental=allow_uncached_incremental,
            resource_capacity=resource_capacity,
            stages=plan.stages,
        )
    )
    orphans = status_mod.orphaned_instances(pipeline, kept, removing)
    targets, shown_templates = _scheduled(plan, kept, order)
    # Each left-out stage and template, and every instance of a left-out template
    hidden = set(plan.left_out).union(
        *(result["expanded"][name] for name in plan.left_out if name in result["expanded"])
    )
    all_stages = {
        name: info for name, info in cli_helpers.get_all_stages().items() if name not in hidden
    }
    stage_explanations = status_mod.get_pipeline_explanations(
        targets,
        single_stage=False,
        all_stages=all_stages,
        pipeline=pipeline,
        force=force,
        # No dependency check: ``plan_run`` already reported each missing dependency and left
        # out its stages
        graph=engine_graph.build_graph(all_stages),
        known=known,
        restorable=plan.found.restorable,
        linked=plan.found.linked,
        remote=remote,
        walked=walked,
    )
    rows = status_cli.explain_rows(kept, shown_templates, pipeline)
    return status_cli.Explained(
        explanations=stage_explanations,
        rows=rows,
        orphans=orphans,
        left_out_targets=plan.left_out_targets,
    )
