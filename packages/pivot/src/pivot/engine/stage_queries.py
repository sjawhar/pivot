"""The stage names the RPC queries take, and what ``stage_info`` and ``explain`` answer.

A mapped stage (``Pipeline.map``) is a template, not a stage: a run expands it into one instance
per file of its producer's directory, ``<template>@<key>``. A run, ``stage_info`` and
``explain`` take a template's name, and an instance's before a run added it. ``stage_info`` of a
template gives the stage as declared; ``explain`` of an expanded template explains its
instances. A template or an instance not expanded is answered with what it waits for: the
failure of the run that could not expand it, the run's targets that left it out, or the producer
a run must find current. The engine keeps what its running or latest run read and failed
(``Engine.expansion_keys``, ``Engine.expansion_failure``).

``explain`` walks the same predictions as status in a worker thread, while run starts and
expansions wait (``Engine.reading_registry``). Expanded templates summarize their instances;
refusal and expansion summaries carry no invented stage decision.
"""

from __future__ import annotations

import contextlib
import functools
from typing import TYPE_CHECKING

import anyio.to_thread

from pivot import exceptions
from pivot import registry as registry_mod
from pivot.remote import run_cache
from pivot.types import StageExplanation

if TYPE_CHECKING:
    from pivot.engine.engine import Engine
    from pivot.registry import PipelineLike, RegistryStageInfo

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
    """Why ``stage`` would run, as ``pivot status --explain`` says it. An expanded template is
    explained by the instances it expanded into; a template not expanded, or an instance its
    template has not added, by what it waits for.

    Raises:
        ValueError: ``stage`` names no stage, template or instance (``_not_expanded_reason``),
            or params.yaml cannot be loaded.
    """
    stages = list[str]()
    with contextlib.suppress(KeyError):
        _ = pipeline.get_stage(stage)
        stages = [stage]
    if not stages and stage in pipeline.list_templates():
        stages = pipeline.instances_of(stage)
    if not stages:
        why = _not_expanded_reason(engine, pipeline, stage)
        explanation = _not_expanded_explanation(stage, why)
        templates = pipeline.list_templates()
        template = stage if stage in templates else registry_mod.template_of(stage, templates)
        assert template is not None, "the not-expanded reason resolved the template"
        if _failed_template(engine, pipeline, template) is not None or (
            template != stage and pipeline.instances_of(template)
        ):
            return explanation
        producer = pipeline.get_template(template)["source"].producer
        if producer not in pipeline.list_stages():
            return explanation
        async with engine.reading_registry():
            predictions = await anyio.to_thread.run_sync(
                functools.partial(_walk_explanations, pipeline, [producer])
            )
        upstream = next(exp for exp in predictions if exp["stage_name"] == producer)
        assert "outcome" in upstream, "the prediction walk decided the producer"
        if upstream["outcome"] in ("run", "waits", "cannot_run"):
            from pivot import status as status_mod

            explanation["reason"] = (
                f"{status_mod.NOT_EXPANDED_REASON_PREFIX}: waits for '{producer}': "
                + upstream["reason"]
            )
            explanation["outcome"] = "waits"
            explanation["run_key"] = None
            explanation["waits_on"] = [producer]
        return explanation
    async with engine.reading_registry():
        predictions = await anyio.to_thread.run_sync(
            functools.partial(_walk_explanations, pipeline, stages)
        )
    wanted = set(stages)
    explanations = [exp for exp in predictions if exp["stage_name"] in wanted]
    if stages == [stage]:
        return explanations[0]
    return _template_explanation(stage, explanations)


def _walk_explanations(pipeline: PipelineLike, stages: list[str]) -> list[StageExplanation]:
    # The walk's module imports the remote clients, which the engine's own import never needs:
    # a project module that shadows one of their imports fails only the command that reads one
    from pivot import status as status_mod

    return status_mod.get_pipeline_explanations(
        stages,
        single_stage=False,
        all_stages={name: pipeline.get_stage(name) for name in pipeline.list_stages()},
        pipeline=pipeline,
        remote=run_cache.configured_remote(None),
    )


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
