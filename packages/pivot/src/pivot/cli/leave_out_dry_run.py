"""The dry run and ``--explain`` of ``pivot repro`` in leave-out mode
(``engine.graph.is_leave_out_mode``: ``--all --keep-going``, outside a watch session): what
that run would run (``explanations``), from the plan it starts with (``engine.start.plan``,
read-only), with a row for each mapped stage that does not expand, of the kind the run's
decision about it gives (``status_cli.explain_rows``). Any other mode is shown by
``cli/repro.py`` ``_get_explanations``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pivot import expansion
from pivot.cli import helpers as cli_helpers
from pivot.engine import graph as engine_graph
from pivot.types import OnError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pivot.cli.status import Explained
    from pivot.remote.run_cache import RemoteRef
    from pivot.status import WalkResult
    from pivot.types import StageExplanation


def _scheduled(
    targets_given: bool, kept: expansion.Expansion, order: list[str]
) -> tuple[list[str] | None, list[str] | None]:
    """The stages the leave-out dry run explains for the targets it keeps, and the mapped stages
    it shows a row for, as the run's own execution order holds them: ``order``, the order the
    run schedules for those targets over the stages and mapped stages it keeps
    (``engine.start.Start.execution_order``, each instance target standing for its mapped
    stage), every stage upstream of a mapped stage included. Each stage of it is explained, and
    so is every instance of each mapped stage of it that expands (``kept``), which the run adds
    and runs; each mapped stage of it that does not expand has a row. With no target
    (``targets_given`` false) the order holds every stage and mapped stage the run keeps, for
    which None and None stand: every stage explained, every row shown."""
    if not targets_given:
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

    The run's start, read-only (``cli_helpers.predicted_start``), raises each refusal of the run
    before any stage, before anything is shown, exactly when and as the run raises it; it leaves
    out each stage with a missing input, with a ``Skipping:`` warning each, and each target whose
    stage it leaves out; when targets were left out and none is left, nothing is explained, as
    the run runs nothing. The mapped stages expand as the run would expand them, each over a
    producer that ``skip.decide`` names skip, restore or run_cache (a template whose producer the
    run runs waits for it, also when a pull would bring that producer up to date), each template
    adding the instances ``expansion.plan_instances`` plans over the run's checks
    (``engine.start.Start.checks``), or failing with its reason, and with ``no_commit`` the keys
    are read as that run reads them. A template the run fails (``expansion.Expansion``'s
    ``refused``) has a row that says so, not a not-expanded one, and so does each template the
    run blocks behind it. The targets stand for the run's own execution order for them
    (``_scheduled``): each stage of it, every stage upstream of a mapped stage included, the
    instances of each mapped stage of it that expands, and a row for each mapped stage of it
    that does not. A left-out stage, every instance of a left-out mapped stage, its row and its
    orphaned instances are not shown, and a left-out stage changes no orphan the run would
    remove (``cli_helpers.removing_stages`` over the run's order). Each stage, the producers of
    the mapped stages included, is decided as if each missing tracked file the
    ``--checkout-missing`` restore brings back were present (``engine.start.Start.found``),
    however the stage reads it (``status.walk_run_cache``). With ``remote``
    (``--remote-run-cache``), the run-cache walk on it decides each stage, the mapped stages'
    producers included (``status.walk_run_cache``), as for any other mode.
    """
    from pivot import status as status_mod
    from pivot.cli import status as status_cli

    started = cli_helpers.predicted_start(
        stages_list,
        single_stage=False,
        force=force,
        on_error=OnError.KEEP_GOING,
        all_pipelines=True,
        allow_uncached_incremental=allow_uncached_incremental,
        checkout_missing=checkout_missing,
        resource_capacity=resource_capacity,
    )
    if not started.execution_order:
        # Every target is left out, or no stage is kept: the run runs nothing
        return status_cli.Explained(
            explanations=[], rows=[], orphans={}, left_out_targets=started.left_out_targets
        )
    pipeline = cli_helpers.get_pipeline()
    found = started.found
    known: dict[str, StageExplanation] | None = None
    walked: WalkResult | None = None
    if remote is None:
        result, known = cli_helpers.expand_mapped_stages(
            force=force,
            restorable=found.restorable,
            linked=found.linked,
            checks=started.checks,
            no_commit=no_commit,
        )
    else:
        result, walked = cli_helpers.expand_mapped_stages_walked(
            remote,
            force=force,
            restorable=found.restorable,
            linked=found.linked,
            checks=started.checks,
            no_commit=no_commit,
        )
    kept = expansion.without_templates(result, started.left_out)
    order = started.execution_order
    removing = (
        []
        if no_commit
        else cli_helpers.removing_stages(
            kept, order, force=force, allow_uncached_incremental=allow_uncached_incremental
        )
    )
    orphans = status_mod.orphaned_instances(pipeline, kept, removing)
    targets, shown_templates = _scheduled(stages_list is not None, kept, order)
    # Each left-out stage and template, and every instance of a left-out template
    hidden = set(started.left_out).union(
        *(result["expanded"][name] for name in started.left_out if name in result["expanded"])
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
        # No dependency check: the start already reported each missing dependency and left out
        # its stages
        graph=engine_graph.build_graph(all_stages),
        known=known,
        restorable=found.restorable,
        linked=found.linked,
        remote=remote,
        walked=walked,
    )
    rows = status_cli.explain_rows(kept, shown_templates, pipeline)
    return status_cli.Explained(
        explanations=stage_explanations,
        rows=rows,
        orphans=orphans,
        left_out_targets=started.left_out_targets,
    )
