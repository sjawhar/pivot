"""The stage names the RPC queries take, and what ``stage_info`` and ``explain`` answer.

A mapped stage (``Pipeline.map``) is a template, not a stage: a run expands it into one instance
per file of its producer's directory, ``<template>@<key>``. A run, ``stage_info`` and
``explain`` take a template's name, and an instance's before a run added it. ``stage_info`` of a
template gives the stage as declared; ``explain`` of an expanded template explains its
instances. ``stage_info`` answers a template or an instance not expanded with what it waits for:
the failure of the run that could not expand it, the run's targets that left it out, or the
producer a run must find current. The engine keeps what its running or latest run read and
failed (``Engine.expansion_keys``, ``Engine.expansion_failure``).

``explain`` decides as ``pivot status`` decides, through the walk of the plan that refuses nothing
(``status.walk_decisions``), in a worker thread while run starts and expansions wait
(``Engine.reading_registry``), holding the lock a run's settles fingerprint under
(``Engine.fingerprinting``) around each fingerprint alone, on a copy of the registry that other
readers never see (``compose.Pipeline.expansion_copy``). It names each template and instance,
expanded or not, what ``pivot.api.stage_decisions`` names it, never from the latest run's
expansion or its record: it explains an expanded template by its instances, or names it cannot
run while the walk's expansion refuses it, or waits for what that expansion says it waits for,
or refuses an instance that expansion does not add as ``stage_decisions`` refuses it. An
expanded template's summary of its instances carries no outcome of its own.
"""

from __future__ import annotations

import contextlib
import functools
from typing import TYPE_CHECKING

import anyio.to_thread

from pivot import exceptions
from pivot import registry as registry_mod
from pivot.engine import graph as engine_graph
from pivot.engine import start as start_mod
from pivot.types import StageExplanation

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Collection

    from pivot.engine.engine import Engine, RunPrediction
    from pivot.registry import PipelineLike, RegistryStageInfo
    from pivot.remote.run_cache import RemoteRef
    from pivot.status import WalkResult

__all__ = ["explain", "stage_info", "unknown_run_stages"]


def unknown_run_stages(pipeline: PipelineLike, stages: list[str]) -> list[str]:
    """Each of ``stages`` a run cannot take. A run takes a stage, a template, and an instance
    of a template, which it reaches through the template that adds it when the run expands it.
    """
    templates = pipeline.list_templates()
    available = {*pipeline.list_stages(), *templates}
    return [
        stage
        for stage in stages
        if stage not in available and registry_mod.template_of(stage, templates) is None
    ]


def stage_info(engine: Engine, pipeline: PipelineLike, stage: str) -> RegistryStageInfo:
    """``stage``'s registry entry. A template's is the stage as declared, reading its
    producer's whole directory.

    Raises:
        ValueError: ``stage`` names no stage or template, or an instance its template has not
            added (``_not_expanded_reason``).
    """
    with contextlib.suppress(KeyError):
        return pipeline.get_stage(stage)
    if stage in pipeline.list_templates():
        return pipeline.get_template(stage)["info"]
    why = _not_expanded_reason(engine, pipeline, stage)
    raise ValueError(f"'{stage}' is not yet expanded: {why}")


async def explain(engine: Engine, pipeline: PipelineLike, stage: str) -> StageExplanation:
    """Why ``stage`` would run in the run the serving engine predicts (``Engine.run_prediction``:
    a one-shot engine's own run, else the session's rerun of the stages a reload reruns), as
    ``pivot status --explain`` says it with that run's remote, targets and options, decided
    afresh on a copy of the registry (``_decided_explanation``), as that run decides it from the
    start. The engine's state names that run on the event loop, with the copy; the worker
    thread names a session rerun's stages, which reads their inputs on disk
    (``RunPrediction.predicted``).

    Raises:
        ValueError: ``stage`` names no stage, template or instance; an instance whose key the
            expansion finds no file for, of a mapped stage that run does not fail; params.yaml
            cannot be loaded; or a pipeline that is no ``compose.Pipeline`` cannot copy its
            registry to decide a pipeline with templates.
    """
    from pivot import compose

    templates = pipeline.list_templates()
    template = stage if stage in templates else registry_mod.template_of(stage, templates)
    if template is None and stage not in pipeline.list_stages():
        raise ValueError(f"Unknown stage: {stage}")
    if not isinstance(pipeline, compose.Pipeline) and templates:
        raise ValueError(
            f"Explaining '{stage}' decides on a copy of the pipeline, which a "
            + f"{type(pipeline).__name__} cannot make"
        )
    async with engine.reading_registry():
        copy = pipeline.expansion_copy() if isinstance(pipeline, compose.Pipeline) else pipeline
        return await anyio.to_thread.run_sync(
            functools.partial(
                _decided_explanation,
                engine.fingerprinting,
                copy,
                stage,
                template,
                engine.run_prediction(),
            )
        )


def _decided_explanation(
    fingerprinting: threading.Lock,
    pipeline: PipelineLike,
    stage: str,
    template: str | None,
    prediction: RunPrediction,
) -> StageExplanation:
    """``stage``'s explanation from the walk of ``pipeline``, a copy no other reader sees, with
    the rows of the remote the run reads: a stage's or an instance's, as decided; an expanded
    template's, by its instances; else the outcome and reason ``status.template_decision``
    gives ``template``. The walk is of the run the engine predicts (``prediction``, named whole
    here): its targets as given, an instance target adding that instance alone, as the run adds
    it (``expansion.mapped_targets``), its ``--force``, ``--no-commit`` and
    ``--checkout-missing``, whose restore the walk foresees without a write, its
    ``--allow-uncached-incremental``, which each mapped stage's expansion reads
    (``expansion.plan_instances``), a run of named stages only (``pivot run``'s, which hashes a
    dependency outside its targets from the workspace's bytes), and a one-shot run's leave-out
    mode, where it leaves out the stages a missing input, a missing tracked file included,
    breaks, since a stage that run settles before ``stage`` can change what ``stage`` reads (a
    directory its restore makes writable, an instance an expansion removes). The options the
    run's start reads only to refuse (its resources and workers) go unread, as ``pivot status``
    leaves them, and so does the cache the request names (``RunRequested.cache_dir``): the walk
    reads the cache the project's configuration locates. An instance target whose key its mapped
    stage's source no longer holds fails that mapped stage with the run's reason, as the run
    fails it (``expansion.plan_instances``), and the walk explains the mapped stage and each
    instance of it so. A stage outside that run, an instance it does not add among them, is
    explained by the walk of its own run with the same options, out of leave-out mode, which
    refuses an instance whose key no file has as ``pivot status`` does; so is every stage where
    that run takes none (a session whose targets a reload removed).

    The session's walk gives the warnings logged while it decides ``stage`` and the stages and
    mapped stages its own run takes (``_in_closure``), which a query of ``stage`` gave before
    it walked the session, and holds back, in its own thread, the warnings its steps and
    removals give of every other stage (``read_warnings.held_back_in_context``). Each walk
    saves every file hash it read, as ``pivot status`` saves those of every stage it walks: each
    query walks every stage of the session's run, and its next query and the session's next run
    read the same files, which a saved hash spares them hashing again. The walk holds
    ``fingerprinting`` (``Engine.fingerprinting``) around each fingerprint: the copy shares each
    stage's entry with the registry whose stages a run's settles fingerprint. It holds it no
    longer, so a settle never waits on the walk's hashing or row reads.
    """
    # The walk's module imports the remote clients, which the engine's own import never needs:
    # a project module that shadows one of their imports fails only the command that reads one
    from pivot import status as status_mod

    predicted = prediction.predicted()
    request = predicted.request
    remote = request["remote_run_cache"]
    templates = pipeline.list_templates()
    options = start_mod.PredictedRunOptions(
        no_commit=request["no_commit"],
        checkout_missing=request["checkout_missing"],
        allow_uncached_incremental=request["allow_uncached_incremental"],
    )
    run = functools.partial(
        _walked,
        pipeline,
        remote=remote,
        fingerprinting=fingerprinting,
        force=request["force"],
        single_stage=request["single_stage"],
    )
    try:
        walked = (
            None
            if predicted.targets == []
            else run(
                predicted.targets,
                options._replace(leave_out=predicted.leave_out, refuses_unknown=False),
                shown=functools.partial(_in_closure, _closure(pipeline, stage), stage, templates),
            )
        )
        if walked is None or not _decides(walked, stage, template):
            walked = run([stage], options)
    except exceptions.StageNotFoundError as unknown:
        raise ValueError(unknown.format_user_message()) from None
    if template is not None and template not in walked.mapped["expanded"]:
        decided = status_mod.template_decision(walked.mapped, template)
        explanation = _not_expanded_explanation(stage, decided.reason)
        explanation["outcome"] = decided.outcome
        explanation["run_key"] = None
        explanation["waits_on"] = decided.waits_on
        return explanation
    if template == stage:
        instances = [
            status_mod.shown_explanation(walked, name, remote)
            for name in walked.mapped["expanded"][stage]
        ]
        return _template_explanation(
            stage, instances, [exp for exp in instances if exp["will_run"]]
        )
    return status_mod.shown_explanation(walked, stage, remote)


def _walked(  # noqa: PLR0913 - the run's targets beside the walk's options
    pipeline: PipelineLike,
    targets: list[str] | None,
    options: start_mod.PredictedRunOptions,
    *,
    remote: RemoteRef | None,
    fingerprinting: threading.Lock,
    force: bool,
    single_stage: bool,
    shown: Callable[[str], bool] | None = None,
) -> WalkResult:
    """The walk of a run of ``targets`` (None: every stage) with ``options``, as ``pivot
    status`` walks it (``status.walk_decisions``), which saves the file hashes it read;
    ``single_stage``, ``options`` and ``shown`` are ``walk_decisions``'.

    Raises:
        StageNotFoundError: As ``status.walk_decisions`` raises it.
    """
    from pivot import status as status_mod

    resolved = (
        None
        if targets is None
        else status_mod.decision_targets(pipeline, targets, single_stage=single_stage)
    )
    _, walked = status_mod.walk_decisions(
        pipeline,
        targets,
        resolved,
        remote,
        single_stage=single_stage,
        force=force,
        fingerprinting=fingerprinting,
        options=options,
        shown=shown,
    )
    return walked


def _closure(pipeline: PipelineLike, stage: str) -> frozenset[str]:
    """The stages and mapped stages a run of ``stage`` alone takes: it and every one above it in
    the graph of the pipeline's stages and mapped stages, an instance taken through its mapped
    stage (``registry.run_target``)."""
    templates = pipeline.list_templates()
    graph_stages = {
        name: pipeline.get_stage(name)
        for name in pipeline.list_stages()
        if registry_mod.template_of(name, templates) is None
    }
    graph_stages.update({name: pipeline.get_template(name)["info"] for name in templates})
    stage_dag = engine_graph.get_stage_dag(engine_graph.build_graph(graph_stages))
    return frozenset(
        engine_graph.get_execution_order(
            stage_dag, [registry_mod.run_target(stage, templates)], single_stage=False
        )
    )


def _in_closure(closure: frozenset[str], stage: str, templates: Collection[str], name: str) -> bool:
    """Whether stage or mapped stage ``name`` is one a run of ``stage`` alone takes: ``stage``,
    one of ``closure`` (``_closure``), or an instance of a mapped stage of ``closure``, of
    ``stage``'s own key where ``stage`` is an instance, since a mapped stage over another's
    instances maps each key over the same key."""
    if name == stage or name in closure:
        return True
    template = registry_mod.template_of(name, templates)
    if template is None or template not in closure:
        return False
    asked = registry_mod.template_of(stage, templates)
    return asked is None or name.removeprefix(f"{template}@") == stage.removeprefix(f"{asked}@")


def _decides(walked: WalkResult, stage: str, template: str | None) -> bool:
    """Whether ``walked`` explains ``stage``: decides it, or, for a mapped stage or one of its
    instances, holds that mapped stage expanded, an instance it expanded into, or unexpanded."""
    if stage in walked.explanations:
        return True
    if template is None:
        return False
    if template in walked.mapped["expanded"]:
        return stage == template
    return template in walked.mapped["not_expanded"]


def _not_expanded_reason(engine: Engine, pipeline: PipelineLike, stage: str) -> str:
    """What ``stage`` waits for, naming no registered stage: a template (``Pipeline.map``) not
    expanded, or an instance its template has not added. The failure of the running or latest
    run that could not expand the template, or a template it is mapped over, comes first; then,
    for an instance, that the run's targets left it out; else that a run must find the producer
    current.

    Raises:
        ValueError: ``stage`` names no stage, template or instance. An instance whose key no
            file has, of those the run read to expand its template (``Engine.expansion_keys``),
            is refused as ``pivot status`` refuses its name.
    """
    templates = pipeline.list_templates()
    template = stage if stage in templates else registry_mod.template_of(stage, templates)
    if template is None:
        raise ValueError(f"Unknown stage: {stage}")
    if template != stage:
        keys = engine.expansion_keys(template)
        if keys is not None and stage[len(template) + 1 :] not in keys:
            unknown = exceptions.StageNotFoundError(
                [stage], available_stages=[*pipeline.list_stages(), *templates]
            )
            raise ValueError(unknown.format_user_message())
    failed = _failed_template(engine, pipeline, template)
    if failed is not None:
        failure = f"failed in the latest run: {engine.expansion_failure(failed)}"
        if failed == template:
            return f"'{template}' {failure}"
        return f"'{template}' is mapped over '{failed}', which {failure}"
    if template != stage and pipeline.instances_of(template):
        return f"'{template}' added only the instances its run's targets name"
    producer = pipeline.get_template(template)["source"].producer
    return f"'{template}' adds its instances when a run finds '{producer}' current"


def _failed_template(engine: Engine, pipeline: PipelineLike, template: str) -> str | None:
    """``template``, or the nearest template it is mapped over, that the running or latest run
    failed (``Engine.expansion_failure``); None when the run failed none of them."""
    pending = [template]
    seen = set[str]()
    while pending:
        name = pending.pop(0)
        if name in seen:
            continue
        seen.add(name)
        if engine.expansion_failure(name) is not None:
            return name
        mapped_deps = pipeline.get_template(name)["mapped_deps"].values()
        pending.extend(upstream for upstream in mapped_deps if upstream is not None)
    return None


def _not_expanded_explanation(stage: str, reason: str) -> StageExplanation:
    """The explanation of a template or instance not yet expanded, with ``reason``, the one
    ``status.template_decision`` gives: a run would expand it, then run its instances."""
    return StageExplanation(
        stage_name=stage,
        will_run=True,
        is_forced=False,
        reason=reason,
        code_changes=[],
        param_changes=[],
        dep_changes=[],
        upstream_stale=[],
    )


def _template_explanation(
    template: str, explanations: list[StageExplanation], running: list[StageExplanation]
) -> StageExplanation:
    """A template's explanation from its instances' (``explanations``): it would run when one
    will run (``running``, each whose ``will_run`` is set), as for one that cannot run, and its
    reason names each of those with its own reason."""
    noun = "stage" if len(explanations) == 1 else "stages"
    reason = f"Expanded into {len(explanations)} {noun}; " + (
        "would run: " + ", ".join(f"{exp['stage_name']} ({exp['reason']})" for exp in running)
        if running
        else "none would run"
    )
    return StageExplanation(
        stage_name=template,
        will_run=bool(running),
        is_forced=any(exp["is_forced"] for exp in running),
        reason=reason,
        code_changes=[],
        param_changes=[],
        dep_changes=[],
        upstream_stale=[],
    )
