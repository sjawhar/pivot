"""What each stage requests of the scheduler, against the capacity of each resource.

A run resolves the requests of the stages and mapped stages it holds before it starts any stage,
and refuses the run when one requests more of a resource than its capacity (``engine``); each
prediction of the run checks the same (``refusal``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pivot import config, exceptions

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from pivot.registry import RegistryStageInfo


def stage_request(info: RegistryStageInfo, capacities: dict[str, int]) -> dict[str, int]:
    """A stage's scheduler request: one cpu plus its declared resources, ``"all"`` being the
    resource's capacity. A resource with no capacity gets capacity 1 in ``capacities``.

    Raises:
        ValidationError: The stage requests more of a resource than its capacity.
    """
    request = {"cpu": 1}
    # compose validated each request: a positive int, or "all" for cpu only.
    for resource, amount in info["resources"].items():
        capacity = capacities.setdefault(resource, 1)
        request[resource] = capacity if amount == "all" else int(amount)
    for resource, amount in request.items():
        capacity = capacities[resource]
        if amount > capacity:
            msg = f"Stage {info['name']!r} requests {amount} units of resource {resource!r}, but its capacity is {capacity}"
            raise exceptions.ValidationError(msg)
    return request


def resolve(
    stages: Iterable[RegistryStageInfo],
    cpu_capacity: int,
    cli_capacity: Mapping[str, int],
    *,
    templates: Iterable[RegistryStageInfo] = (),
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """Each of ``stages``' scheduler request (``stage_request``), by name, and the capacities
    they are resolved against: configured, then ``cli_capacity`` (``--resources``) over them, and
    ``cpu`` ``cpu_capacity`` (the worker count) unless either sets it. Each of ``templates``
    (``Pipeline.map``) is resolved as its instances will be, so a resource only they name has a
    capacity and a request above it fails before the run starts; it gets no request of its own.

    Raises:
        ValidationError: A stage or template requests more of a resource than its capacity.
    """
    capacities = {
        name.casefold(): capacity for name, capacity in config.get_resource_capacities().items()
    }
    capacities.update({name.casefold(): capacity for name, capacity in cli_capacity.items()})
    capacities.setdefault("cpu", cpu_capacity)
    requests = {info["name"]: stage_request(info, capacities) for info in stages}
    for template in templates:
        _ = stage_request(template, capacities)
    return requests, capacities


def refusal(
    stages: Iterable[RegistryStageInfo], cli_capacity: Mapping[str, int]
) -> exceptions.ValidationError | None:
    """The refusal a ``pivot repro`` or ``pivot run`` holding ``stages`` (stages and mapped
    stages) raises before any stage starts, or None: those commands run in parallel, so the
    ``cpu`` capacity is the configured worker count (``executor.core.configured_worker_count``)."""
    # The executor loads its process pool library, which no other use of this module needs
    from pivot.executor import core as executor_core

    try:
        _ = resolve(stages, executor_core.configured_worker_count(), cli_capacity)
    except exceptions.ValidationError as error:
        return error
    return None
