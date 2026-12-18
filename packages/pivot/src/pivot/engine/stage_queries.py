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
from pivot.types import StageExplanation

if TYPE_CHECKING:
    import threading

    from pivot.engine.engine import Engine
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
    """Why ``stage`` would run in a run of the serving session, as ``pivot status --explain``
    says it with that session's remote (``_session_remote``), decided afresh on a copy of the
    registry (``_decided_explanation``), as the serving session's next run, of its targets
    (``Engine.session_targets``), decides it from the start.

    Raises:
        ValueError: ``stage`` names no stage, template or instance; an instance whose key the
            expansion finds no file for; params.yaml cannot be loaded; or a pipeline that is no
            ``compose.Pipeline`` cannot copy its registry to decide a pipeline with templates.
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
                _session_remote(engine),
                engine.session_targets(),
            )
        )


def _decided_explanation(  # noqa: PLR0913 - the stage beside the session's walk of it
    fingerprinting: threading.Lock,
    pipeline: PipelineLike,
    stage: str,
    template: str | None,
    remote: RemoteRef | None,
    targets: list[str] | None,
) -> StageExplanation:
    """``stage``'s explanation from the walk of ``pipeline``, a copy no other reader sees, with
    ``remote``'s rows: a stage's or an instance's, as decided; an expanded template's, by its
    instances; else the outcome and reason ``status.template_decision`` gives ``template``. The
    walk is of the session's run, of ``targets`` (None: every stage), since a stage that run
    settles before ``stage`` can change what ``stage`` reads (a directory its restore makes
    writable, an instance an expansion removes); a stage outside that run is explained by the
    walk of its own run. The walk holds ``fingerprinting`` (``Engine.fingerprinting``) around
    each fingerprint: the copy shares each stage's entry with the registry whose stages a run's
    settles fingerprint. It holds it no longer, so a settle never waits on the walk's hashing or
    row reads.
    """
    # The walk's module imports the remote clients, which the engine's own import never needs:
    # a project module that shadows one of their imports fails only the command that reads one
    from pivot import status as status_mod

    def walk(names: list[str] | None, resolved: list[str] | None) -> status_mod.WalkResult:
        _, walked = status_mod.walk_decisions(
            pipeline,
            names,
            resolved,
            remote,
            single_stage=False,
            force=False,
            fingerprinting=fingerprinting,
        )
        return walked

    try:
        walked = walk(
            targets,
            None
            if targets is None
            else status_mod.decision_targets(pipeline, targets, single_stage=False),
        )
        if not _decides(walked, stage, template):
            walked = walk([stage], [stage])
    except exceptions.StageNotFoundError as unknown:
        raise ValueError(unknown.format_user_message()) from None
    if template is not None and template not in walked.mapped["expanded"]:
        decided = status_mod.template_decision(pipeline, walked.mapped, template)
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


def _session_remote(engine: Engine) -> RemoteRef | None:
    """The remote whose run-cache rows the serving session's runs read (None: none), so the
    query predicts what that session's run of a stage does, not what one-shot `pivot repro`
    does under ``remote.run_cache``."""
    return engine.session_request(None, force=False, reason="explain")["remote_run_cache"]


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
