"""Stage name display, and the one resolution of the names a user gives as targets.

In single-pipeline mode the ``{pipeline}/`` prefix is noise. ``display_stage_name`` strips it
for display; ``resolve_target`` takes a name typed by the user, qualified or bare, back to the
stage, mapped stage or instance it names, for every command and ``pivot.api``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pivot import exceptions, registry

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence


def display_stage_name(stage_name: str, strip_prefix: str | None) -> str:
    """Strip pipeline prefix for single-pipeline display.

    Returns *stage_name* unchanged when *strip_prefix* is ``None`` or the
    name doesn't start with ``{strip_prefix}/``.
    """
    if strip_prefix and stage_name.startswith(f"{strip_prefix}/"):
        return stage_name[len(strip_prefix) + 1 :]
    return stage_name


def resolve_target(target: str, stages: Collection[str], templates: Collection[str]) -> str | None:
    """The name of what ``target`` names among ``stages``, mapped stages ``templates``
    (``Pipeline.map``) and their instances (``<template>@<key>``, with a key
    ``registry.template_of`` allows): that name itself, else the one name whose part after a
    ``/`` it is. An instance's such part is that of its mapped stage's name, then ``@`` and the
    key, so ``cut@a`` names ``p/cut@a`` whether or not ``p/cut`` has expanded. None when
    ``target`` names none, or more than one (``a/x`` and ``b/x`` for ``x``, a stage and a mapped
    stage alike)."""
    if target in stages or target in templates or registry.template_of(target, templates):
        return target
    tail = f"/{target}"
    named = {name for group in (stages, templates) for name in group if name.endswith(tail)}
    prefix, at, key = target.rpartition("@")
    if at and registry.template_of(target, [prefix]):
        named.update(
            f"{template}@{key}" for template in templates if template.endswith(f"/{prefix}")
        )
    return next(iter(named)) if len(named) == 1 else None


def resolve_targets(
    targets: Sequence[str], stages: Collection[str], templates: Collection[str]
) -> list[str]:
    """``resolve_target`` of each of ``targets``, in their order.

    Raises:
        StageNotFoundError: Naming every target that names nothing, or more than one, with
            ``stages`` and ``templates`` to suggest from.
    """
    resolved = [resolve_target(target, stages, templates) for target in targets]
    unknown = [target for target, name in zip(targets, resolved, strict=True) if name is None]
    if unknown:
        # An instance a call's expansion left registered is no suggestion, so the same targets
        # get the same message whatever was expanded before.
        declared = [name for name in stages if registry.template_of(name, templates) is None]
        raise exceptions.StageNotFoundError(unknown, available_stages=[*declared, *templates])
    return [name for name in resolved if name is not None]
