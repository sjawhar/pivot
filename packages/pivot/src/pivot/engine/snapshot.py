"""The snapshot a watch or serve session takes of its pipeline before its first run and after each
reload, and that a prediction of such a session's run takes as its start's first step
(``engine.start.plan``): each stage's fingerprint, then ``params.yaml``."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

from pivot import exceptions, fingerprint, parameters

if TYPE_CHECKING:
    import threading

    from pivot.registry import PipelineLike
    from pivot.storage import lock

PARAMS_ERRORS = (exceptions.ParamsError, exceptions.PipelineConfigError)
"""What ``params.yaml`` refuses with before any stage (``parameters.load_params_yaml``); a value
a stage's params class rejects is no such error, but that stage's ``cannot_run``."""


def snapshot_error(
    pipeline: PipelineLike, stage_name: str, fingerprinting: threading.Lock | None
) -> exceptions.PivotError | None:
    """The error of ``stage_name``'s fingerprint, holding ``fingerprinting`` where given, or None
    where it computes: the check a watch or serve session's snapshot makes of each stage
    (``snapshot_errors``)."""
    try:
        with fingerprinting or contextlib.nullcontext():
            pipeline.ensure_fingerprint(stage_name)
    except exceptions.PivotError as error:
        return error
    return None


def params_error(
    pipeline: PipelineLike, *, foresee: lock.ForeseenStores | None
) -> exceptions.PivotError | None:
    """The error ``params.yaml`` refuses with before any stage, or None (``PARAMS_ERRORS``),
    read through ``foresee`` (``parameters.load_params_yaml``): a prediction's empty foresight
    at step 0 of ``engine.start.plan``, or the disk (None) in the run and a session's own
    snapshot."""
    try:
        parameters.load_params_yaml(pipeline, validate_values=False, foresee=foresee)
    except PARAMS_ERRORS as error:
        return error
    return None


def snapshot_errors(
    pipeline: PipelineLike,
    fingerprinting: threading.Lock | None,
    *,
    foresee: lock.ForeseenStores | None,
) -> list[exceptions.PivotError]:
    """What a watch or serve session's snapshot of ``pipeline`` finds, which leaves it waiting
    with the pipeline invalid until an edit: the error of each stage whose fingerprint cannot be
    computed (``snapshot_error``), in the pipeline's order, then ``params.yaml``'s, read through
    ``foresee`` (``params_error``). The session takes it at its start and after each reload, and
    step 0 of ``engine.start.plan`` under ``watching``, so a session's prediction refuses with
    what the session shows. A value one stage's params class rejects is that stage's
    ``cannot_run``, not an error here."""
    with fingerprint.fingerprint_pass():
        errors = [
            error
            for name in pipeline.list_stages()
            if (error := snapshot_error(pipeline, name, fingerprinting)) is not None
        ]
    params = params_error(pipeline, foresee=foresee)
    return errors if params is None else [*errors, params]
