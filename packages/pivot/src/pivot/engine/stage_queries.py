"""The stage names the RPC queries take, and what ``stage_info`` and ``explain`` answer.

A mapped stage (``Pipeline.map``) is a template, not a stage: a run expands it into one instance
per file of its producer's directory, ``<template>@<key>``. A run, ``stage_info`` and
``explain`` take a template's name, and an instance's before a run added it. ``stage_info`` of a
template gives the stage as declared; ``explain`` of an expanded template explains its
instances. ``stage_info`` answers a template or an instance not expanded with what it waits for:
the failure of the run that could not expand it, the run's targets that left it out, or the
producer a run must find current. The engine keeps what its running or latest run read and
failed (``Engine.expansion_keys``, ``Engine.expansion_failure``).

``explain`` walks the same predictions as status in a worker thread, while run starts and
expansions wait (``Engine.reading_registry``). It names each template or instance not expanded
what ``pivot.api.stage_decisions`` names it: one the latest run failed cannot run, and one
mapped over it waits for it; any other is expanded as ``pivot status`` expands it, on a copy of
the registry that other readers never see (``compose.Pipeline.expansion_copy``), and explained
by its instances, or waits for what that expansion says it waits for. An expanded template's
summary of its instances carries no outcome of its own.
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
    from pivot.engine.engine import Engine
    from pivot.registry import PipelineLike, RegistryStageInfo
    from pivot.remote.run_cache import RemoteRef
    from pivot.types import DecisionOutcome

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
    says it with that session's remote (``_session_remote``). An expanded template is explained
    by the instances it expanded into; a template not expanded, or an instance its template has
    not added, with the outcome ``stage_decisions`` names it (``_explain_not_expanded``).

    Raises:
        ValueError: ``stage`` names no stage, template or instance (``_not_expanded_reason``),
            or an instance whose key the expansion finds no file for; params.yaml cannot be
            loaded; or a pipeline that is no ``compose.Pipeline`` cannot copy its registry to
            expand a template not expanded.
    """
    stages = list[str]()
    with contextlib.suppress(KeyError):
        _ = pipeline.get_stage(stage)
        stages = [stage]
    if not stages and stage in pipeline.list_templates():
        stages = pipeline.instances_of(stage)
    if not stages:
        return await _explain_not_expanded(engine, pipeline, stage)
    async with engine.reading_registry():
        predictions = await anyio.to_thread.run_sync(
            functools.partial(_walk_explanations, pipeline, stages, _session_remote(engine))
        )
    wanted = set(stages)
    explanations = [exp for exp in predictions if exp["stage_name"] in wanted]
    if stages == [stage]:
        return explanations[0]
    return _template_explanation(stage, explanations)


async def _explain_not_expanded(
    engine: Engine, pipeline: PipelineLike, stage: str
) -> StageExplanation:
    """The explanation of ``stage``, a template the registry holds no instance of, or an
    instance its template has not added, with the outcome ``stage_decisions`` names it."""
    why = _not_expanded_reason(engine, pipeline, stage)
    templates = pipeline.list_templates()
    template = stage if stage in templates else registry_mod.template_of(stage, templates)
    assert template is not None, "the not-expanded reason resolved the template"
    failed = _failed_template(engine, pipeline, template)
    if failed is not None:
        if failed == template:
            return _decided(_not_expanded_explanation(stage, why), "cannot_run", [])
        upstream = _unexpanded_upstream(pipeline, template)
        return _decided(_not_expanded_explanation(stage, why), "waits", upstream)
    from pivot import compose

    if not isinstance(pipeline, compose.Pipeline):
        raise ValueError(
            f"'{stage}' is not yet expanded: {why}; explaining it expands a copy of the "
            + f"pipeline, which a {type(pipeline).__name__} cannot make"
        )
    async with engine.reading_registry():
        return await anyio.to_thread.run_sync(
            functools.partial(
                _expanded_explanation,
                pipeline.expansion_copy(),
                stage,
                template,
                _session_remote(engine),
            )
        )


def _expanded_explanation(
    pipeline: PipelineLike, stage: str, template: str, remote: RemoteRef | None
) -> StageExplanation:
    """``stage``'s explanation once ``pipeline``, a copy no other reader sees, expands as
    ``pivot status`` expands it with ``remote``: an expanded template's, by its instances; an
    instance's, as decided; else what the expansion says ``template`` waits for, or why it
    refuses it."""
    from pivot import status as status_mod

    result, _ = status_mod.expand_current_walked(pipeline, remote)
    if template not in result["expanded"]:
        why = result["not_expanded"][template]
        if template in result["refused"]:
            return _decided(_not_expanded_explanation(stage, why), "cannot_run", [])
        waits_on = status_mod.template_waits_on(pipeline, result, template)
        return _decided(_not_expanded_explanation(stage, why), "waits", waits_on)
    instances = result["expanded"][template]
    if stage != template and stage not in instances:
        unknown = exceptions.StageNotFoundError(
            [stage], available_stages=[*pipeline.list_stages(), *pipeline.list_templates()]
        )
        raise ValueError(unknown.format_user_message())
    wanted = instances if stage == template else [stage]
    named = set(wanted)
    explanations = [
        exp for exp in _walk_explanations(pipeline, wanted, remote) if exp["stage_name"] in named
    ]
    if stage == template:
        return _template_explanation(template, explanations)
    return explanations[0]


def _unexpanded_upstream(pipeline: PipelineLike, template: str) -> list[str]:
    """The mapped stages ``template`` is mapped over that the registry holds no instance of,
    which it waits for, as ``status.template_waits_on`` names them."""
    info = pipeline.get_template(template)
    upstream = [
        dep
        for dep in info["mapped_deps"].values()
        if dep is not None and not pipeline.instances_of(dep)
    ]
    return list(dict.fromkeys(upstream or [info["source"].producer]))


def _decided(
    explanation: StageExplanation, outcome: DecisionOutcome, waits_on: list[str]
) -> StageExplanation:
    """``explanation`` with the outcome ``stage_decisions`` names a mapped stage that does not
    expand, which has no run key."""
    explanation["outcome"] = outcome
    explanation["run_key"] = None
    explanation["waits_on"] = waits_on
    return explanation


def _walk_explanations(
    pipeline: PipelineLike, stages: list[str], remote: RemoteRef | None
) -> list[StageExplanation]:
    # The walk's module imports the remote clients, which the engine's own import never needs:
    # a project module that shadows one of their imports fails only the command that reads one
    from pivot import status as status_mod

    return status_mod.get_pipeline_explanations(
        stages,
        single_stage=False,
        all_stages={name: pipeline.get_stage(name) for name in pipeline.list_stages()},
        pipeline=pipeline,
        remote=remote,
    )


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


def _not_expanded_explanation(stage: str, why: str) -> StageExplanation:
    """The explanation of a template or instance not yet expanded, as ``pivot status`` gives it:
    a run would expand it, then run its instances."""
    from pivot import status as status_mod

    return StageExplanation(
        stage_name=stage,
        will_run=True,
        is_forced=False,
        reason=f"{status_mod.NOT_EXPANDED_REASON_PREFIX}: {why}",
        code_changes=[],
        param_changes=[],
        dep_changes=[],
        upstream_stale=[],
    )


def _template_explanation(template: str, explanations: list[StageExplanation]) -> StageExplanation:
    """A template's explanation from its instances': it would run when one would, and its reason
    names each of those with its own reason."""
    running = [exp for exp in explanations if exp["will_run"]]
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
