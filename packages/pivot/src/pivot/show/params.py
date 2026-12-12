from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any, TypedDict, cast

from pivot import display, exceptions, gc_guard, git, parameters
from pivot.show import common
from pivot.types import ChangeType, OutputFormat

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

# Recursive type for JSON-compatible parameter values
type ParamValue = str | int | float | bool | None | list[ParamValue] | dict[str, ParamValue]

# Stage params: {param_key: value}
type StageParams = dict[str, ParamValue]


class ParamDiff(TypedDict):
    """Diff info for a single parameter value."""

    stage: str
    key: str
    old: ParamValue
    new: ParamValue
    change_type: ChangeType


def collect_params_from_stages(
    stages: Sequence[str] | None = None,
) -> dict[str, StageParams]:
    """Collect current effective params for registered stages (all stages when None)."""
    from pivot.cli import helpers as cli_helpers

    result = dict[str, StageParams]()
    overrides = parameters.load_params_yaml(cli_helpers.get_pipeline())

    stage_list = list(stages) if stages else cli_helpers.list_stages()
    for stage_name in stage_list:
        stage_info = cli_helpers.get_stage(stage_name)
        effective = parameters.get_effective_params(stage_info["params"], stage_name, overrides)
        if effective:
            result[stage_name] = cast("StageParams", effective)

    return result


class HeadResult(TypedDict):
    """Result from get_params_from_head."""

    params: dict[str, StageParams]
    git_available: bool


def get_params_from_head(
    stages: Sequence[str] | None = None,
) -> HeadResult:
    """Read params from lock files at git HEAD.

    Returns HeadResult with params dict and git availability flag.
    """
    from pivot.cli import helpers as cli_helpers

    result = dict[str, StageParams]()

    stage_list = list(stages) if stages else cli_helpers.list_stages()
    if not stage_list:
        return HeadResult(params=result, git_available=True)

    lock_data_map = common.read_lock_files_from_head(stage_list)

    # If all lock files are None, check if git is available
    git_available = (
        any(v is not None for v in lock_data_map.values()) or git.is_git_repo_with_head()
    )

    for stage_name in stage_list:
        at_head = lock_data_map.get(stage_name)
        if at_head is None:
            continue
        lock_data = at_head.committed.data

        if "params" not in lock_data:
            continue

        raw_params = lock_data["params"]
        if raw_params:
            result[stage_name] = cast("StageParams", raw_params)

    return HeadResult(params=result, git_available=git_available)


def diff_params(
    old: Mapping[str, Mapping[str, ParamValue]],
    new: Mapping[str, Mapping[str, ParamValue]],
) -> list[ParamDiff]:
    """Compare old vs new params. Returns list of diffs."""
    diffs = list[ParamDiff]()
    all_stages = set(old.keys()) | set(new.keys())

    for stage in sorted(all_stages):
        old_params = old.get(stage, {})
        new_params = new.get(stage, {})
        all_keys = set(old_params.keys()) | set(new_params.keys())

        for key in sorted(all_keys):
            old_val = old_params.get(key)
            new_val = new_params.get(key)

            if key not in old_params:
                diffs.append(
                    ParamDiff(
                        stage=stage, key=key, old=None, new=new_val, change_type=ChangeType.ADDED
                    )
                )
            elif key not in new_params:
                diffs.append(
                    ParamDiff(
                        stage=stage, key=key, old=old_val, new=None, change_type=ChangeType.REMOVED
                    )
                )
            else:
                with _refusing_deep_param(stage, key, "compare"):
                    equal = _values_equal(old_val, new_val)
                if not equal:
                    diffs.append(
                        ParamDiff(
                            stage=stage,
                            key=key,
                            old=old_val,
                            new=new_val,
                            change_type=ChangeType.MODIFIED,
                        )
                    )

    return diffs


@contextlib.contextmanager
def _refusing_deep_param(stage: str, key: str, action: str) -> Generator[None]:
    """Refuse ``stage``'s parameter ``key`` as nested too deep to ``action`` when the walk in the
    block passes Python's recursion limit."""
    try:
        with gc_guard.pause_gc():
            yield
    except RecursionError:
        raise exceptions.PivotError(
            f"Parameter '{key}' of stage '{stage}' is nested too deep to {action}"
        ) from None


def _values_equal(a: ParamValue, b: ParamValue) -> bool:
    """Compare values using JSON serialization for consistency."""
    return display.to_json(a, sort_keys=True) == display.to_json(b, sort_keys=True)


def _apply_precision(value: ParamValue, precision: int) -> ParamValue:
    """Recursively apply precision to float values."""
    if isinstance(value, float):
        return round(value, precision)
    if isinstance(value, dict):
        return {k: _apply_precision(v, precision) for k, v in value.items()}
    if isinstance(value, list):
        return [_apply_precision(v, precision) for v in value]
    return value


def _format_json_values(
    payload: Mapping[str, Any] | list[Any],
    entries: Iterable[tuple[str, str, ParamValue]],
) -> str:
    """Serialize ``payload`` as JSON. If recursion overflows, name the first of ``entries``, the
    ``(stage, key, value)`` triples ``payload`` holds in order, too deep to serialize alone."""
    try:
        with gc_guard.pause_gc():
            return common.format_json(payload)
    except RecursionError:
        for stage, key, value in entries:
            with _refusing_deep_param(stage, key, "format"):
                # Same wrappers and frames as ``payload``: a boundary depth names its key.
                common.format_json({stage: {key: value}})
        raise exceptions.PivotError("Parameters are nested too deep to format") from None


def format_params_table(
    params: Mapping[str, Mapping[str, ParamValue]],
    output_format: OutputFormat | None,
    precision: int = 5,
) -> str:
    """Format params for display. output_format: None (plain), 'json', or 'md'."""
    if output_format == OutputFormat.JSON:
        rounded = dict[str, dict[str, ParamValue]]()
        for stage, stage_params in params.items():
            rounded[stage] = {}
            for key, value in stage_params.items():
                with _refusing_deep_param(stage, key, "format"):
                    rounded[stage][key] = _apply_precision(value, precision)
        entries = (
            (stage, key, value)
            for stage, stage_params in rounded.items()
            for key, value in stage_params.items()
        )
        return _format_json_values(rounded, entries)

    rows = list[list[str]]()
    for stage, stage_params in sorted(params.items()):
        for key, value in sorted(stage_params.items()):
            with _refusing_deep_param(stage, key, "format"):
                rows.append([stage, key, _format_value(value, precision)])

    return common.format_table(
        rows, ["Stage", "Key", "Value"], output_format, "No parameters found."
    )


def format_diff_table(
    diffs: list[ParamDiff],
    output_format: OutputFormat | None,
    precision: int = 5,
) -> str:
    """Format param diffs for display."""
    if output_format == OutputFormat.JSON:
        rounded_diffs = list[ParamDiff]()
        for d in diffs:
            stage = d["stage"]
            key = d["key"]
            with _refusing_deep_param(stage, key, "format"):
                old_val = _apply_precision(d["old"], precision)
                new_val = _apply_precision(d["new"], precision)
            rounded_diffs.append(
                ParamDiff(
                    stage=stage,
                    key=key,
                    old=old_val,
                    new=new_val,
                    change_type=d["change_type"],
                )
            )
        entries = (
            (d["stage"], d["key"], value) for d in rounded_diffs for value in (d["old"], d["new"])
        )
        return _format_json_values(rounded_diffs, entries)

    rows = list[list[str]]()
    for diff in diffs:
        stage = diff["stage"]
        key = diff["key"]
        with _refusing_deep_param(stage, key, "format"):
            old_text = _format_value(diff["old"], precision)
            new_text = _format_value(diff["new"], precision)
        rows.append([stage, key, old_text, new_text, diff["change_type"]])

    return common.format_table(
        rows, ["Stage", "Key", "Old", "New", "Change"], output_format, "No parameter changes."
    )


def _format_value(value: ParamValue, precision: int) -> str:
    """Format value with precision for floats, '-' for None."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{precision}f}"
    if isinstance(value, dict | list):
        return display.to_json(value)
    return str(value)
