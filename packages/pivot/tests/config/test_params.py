from __future__ import annotations

import collections.abc  # noqa: TC003 - pydantic resolves the field annotations at runtime
import functools
import hashlib
import hmac
import json
import os
import subprocess
import sys
import threading
import time
import typing
from typing import TYPE_CHECKING, Annotated, ClassVar, cast

import pydantic
import pytest
import yaml
from pydantic import BaseModel, ValidationError
from tests import deep_input_support, helpers
from tests import recursion_gc_support as recursion_support

from pivot import (
    decision_inputs,
    exceptions,
    explain,
    fingerprint,
    parameters,
    project,
    skip,
    stage_code,
    stage_def,
    types,
    yaml_config,
)
from pivot.compose import Pipeline, stage
from pivot.executor import settle
from pivot.storage import cache, lock, workspace
from pivot.storage import store as store_mod

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


# -----------------------------------------------------------------------------
# Test Pydantic models
# -----------------------------------------------------------------------------


class TrainParams(BaseModel):
    learning_rate: float = 0.01
    epochs: int = 100
    batch_size: int = 32


class RequiredParams(BaseModel):
    name: str  # Required - no default
    value: int = 10


class NestedParams(BaseModel):
    lr: float = 0.001
    optimizer: str = "adam"


class ComplexParams(BaseModel):
    training: NestedParams = NestedParams()
    debug: bool = False


class TupleParams(BaseModel):
    token_range: tuple[float, float] = (5000.0, 100000000.0)
    time_buckets: list[tuple[int, int]] = [(1, 15), (16, 60), (60, 240)]


# -----------------------------------------------------------------------------
# load_params_yaml tests
# -----------------------------------------------------------------------------


class _LoadParams(stage_def.StageParams):
    lr: float = 0.01


@stage
def _load_stage(params: _LoadParams) -> None:
    pass


def _pipeline(tmp_path: Path, name: str = "p") -> Pipeline:
    """A pipeline with stages '<name>/_load_stage' and '<name>/_load_stage@v'."""
    with Pipeline(name, root=tmp_path) as pipeline:
        _load_stage(params=_LoadParams())
        with pipeline.variant("v"):
            _load_stage(params=_LoadParams())
    return pipeline


def test_load_params_yaml_missing_file(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch.object(project, "get_project_root", return_value=tmp_path)
    result = parameters.load_params_yaml(_pipeline(tmp_path), foresee=None)
    assert result == {}, "Missing params.yaml should return empty dict"


def test_load_params_yaml_from_explicit_path(tmp_path: Path) -> None:
    params_file = tmp_path / "params.yaml"
    params_file.write_text("p/_load_stage:\n  lr: 0.001\n")

    result = parameters.load_params_yaml(_pipeline(tmp_path), params_file, foresee=None)
    assert result == {"p/_load_stage": {"lr": 0.001}}


def test_load_params_yaml_from_project_root(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch.object(project, "get_project_root", return_value=tmp_path)
    params_file = tmp_path / "params.yaml"
    params_file.write_text("p/_load_stage:\n  lr: 0.01\np/_load_stage@v:\n  lr: 0.5\n")

    result = parameters.load_params_yaml(_pipeline(tmp_path), foresee=None)
    assert result == {"p/_load_stage": {"lr": 0.01}, "p/_load_stage@v": {"lr": 0.5}}


def test_load_params_yaml_non_dict_root_raises(tmp_path: Path) -> None:
    """Non-dict root should raise ParamsError."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text("- item1\n- item2\n")

    with pytest.raises(exceptions.ParamsError, match="root must be a dict"):
        parameters.load_params_yaml(_pipeline(tmp_path), params_file, foresee=None)


def test_load_params_yaml_refuses_non_dict_stage_value(tmp_path: Path) -> None:
    params_file = tmp_path / "params.yaml"
    params_file.write_text("p/_load_stage: 3\n")

    with pytest.raises(
        exceptions.PipelineConfigError,
        match="params.yaml key 'p/_load_stage' must map parameter names to values, got int",
    ):
        parameters.load_params_yaml(_pipeline(tmp_path), params_file, foresee=None)


def test_load_params_yaml_invalid_yaml_raises(tmp_path: Path) -> None:
    """Invalid YAML should raise ParamsError, not silently return empty dict."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text("invalid: yaml: content: ::::")

    with pytest.raises(exceptions.ParamsError, match="Failed to parse"):
        parameters.load_params_yaml(_pipeline(tmp_path), params_file, foresee=None)


def test_load_params_yaml_lists_every_bad_key(tmp_path: Path) -> None:
    """A bare key, a typo and a non-mapping value are all reported in one error."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text("_load_stage:\n  lr: 1\np/_load_stgae:\n  lr: 2\np/_load_stage@v: [1]\n")

    with pytest.raises(exceptions.PipelineConfigError) as exc_info:
        parameters.load_params_yaml(_pipeline(tmp_path), params_file, foresee=None)

    assert str(exc_info.value).splitlines() == [
        "params.yaml key '_load_stage' names no stage; keys are '<pipeline>/<stage>', "
        + "e.g. 'p/_load_stage'",
        "params.yaml key 'p/_load_stgae' names no stage in pipeline 'p'; "
        + "did you mean 'p/_load_stage' or 'p/_load_stage@v'?",
        "params.yaml key 'p/_load_stage@v' must map parameter names to values, got list",
    ]


def test_load_params_yaml_skips_key_for_pipeline_not_loaded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    params_file = tmp_path / "params.yaml"
    params_file.write_text("other/train:\n  lr: 1\nnested/other/train:\n  lr: 2\n")

    with caplog.at_level("DEBUG", logger="pivot.parameters"):
        result = parameters.load_params_yaml(_pipeline(tmp_path), params_file, foresee=None)

    assert result == {"other/train": {"lr": 1}, "nested/other/train": {"lr": 2}}
    assert "pipeline 'other' is not loaded in this run; skipping" in caplog.text
    assert "pipeline 'nested/other' is not loaded in this run; skipping" in caplog.text


def test_load_params_yaml_typo_without_close_match_points_to_list(tmp_path: Path) -> None:
    params_file = tmp_path / "params.yaml"
    params_file.write_text("p/zzz:\n  lr: 1\n")

    with pytest.raises(
        exceptions.PipelineConfigError,
        match="names no stage in pipeline 'p'; run 'pivot list' to see its stages",
    ):
        parameters.load_params_yaml(_pipeline(tmp_path), params_file, foresee=None)


def test_load_params_yaml_checks_keys_of_included_pipelines(tmp_path: Path) -> None:
    combined = Pipeline("all", root=tmp_path)
    combined.include(_pipeline(tmp_path, "a"))
    params_file = tmp_path / "params.yaml"
    params_file.write_text("a/_load_stage:\n  lr: 1\na/_load_stag:\n  lr: 2\n")

    with pytest.raises(exceptions.PipelineConfigError, match="names no stage in pipeline 'a'"):
        parameters.load_params_yaml(combined, params_file, foresee=None)


def test_load_params_yaml_refuses_bad_values_naming_stage_field_and_value(tmp_path: Path) -> None:
    """A value its field rejects is refused at load, with every bad key listed in one error."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text(
        "p/_load_stage:\n  lr: fast\np/_load_stage@v:\n  lr: [1]\np/_load_stgae:\n  lr: 2\n"
    )

    with pytest.raises(exceptions.PipelineConfigError) as exc_info:
        parameters.load_params_yaml(_pipeline(tmp_path), params_file, foresee=None)

    assert str(exc_info.value).splitlines() == [
        "params.yaml key 'p/_load_stage': field 'lr' value 'fast' is invalid for _LoadParams: "
        + "Input should be a valid number, unable to parse string as a number",
        "params.yaml key 'p/_load_stage@v': field 'lr' value [1] is invalid for _LoadParams: "
        + "Input should be a valid number",
        "params.yaml key 'p/_load_stgae' names no stage in pipeline 'p'; "
        + "did you mean 'p/_load_stage' or 'p/_load_stage@v'?",
    ]


def test_load_params_yaml_accepts_a_bad_base_value_every_variant_replaces(
    tmp_path: Path,
) -> None:
    """A key is checked as each stage sees it: base value merged under the variant's key."""
    with Pipeline("q", root=tmp_path) as pipeline, pipeline.variant("v"):
        _load_stage(params=_LoadParams())
    params_file = tmp_path / "params.yaml"
    params_file.write_text("q/_load_stage:\n  lr: fast\nq/_load_stage@v:\n  lr: 0.25\n")

    assert parameters.load_params_yaml(pipeline, params_file, foresee=None) == {
        "q/_load_stage": {"lr": "fast"},
        "q/_load_stage@v": {"lr": 0.25},
    }


def test_load_params_yaml_refuses_an_unknown_field_with_close_matches(tmp_path: Path) -> None:
    """A field typo is refused naming the field and what it could mean, beside other errors."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text("p/_load_stage:\n  lrr: 0.5\np/_load_stage@v:\n  zzz: 1\n  lr: x\n")

    with pytest.raises(exceptions.PipelineConfigError) as exc_info:
        parameters.load_params_yaml(_pipeline(tmp_path), params_file, foresee=None)

    assert str(exc_info.value).splitlines() == [
        "params.yaml key 'p/_load_stage': field 'lrr' is not a field of _LoadParams; "
        + "did you mean 'lr'?",
        "params.yaml key 'p/_load_stage@v': field 'lr' value 'x' is invalid for _LoadParams: "
        + "Input should be a valid number, unable to parse string as a number",
        "params.yaml key 'p/_load_stage@v': field 'zzz' is not a field of _LoadParams; "
        + "its fields are 'lr'",
    ]


def test_stage_params_refuses_an_unknown_field_in_code() -> None:
    """The same typo in code is refused too: StageParams forbids extra fields."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _LoadParams(lrr=0.5)  # pyright: ignore[reportCallIssue] - the typo under test


class _LooseParams(stage_def.StageParams):
    model_config: ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(extra="allow")
    lr: float = 0.01


@stage
def _loose_stage(params: _LooseParams) -> None:
    pass


def test_stage_params_subclass_may_allow_extra_fields(tmp_path: Path) -> None:
    """A subclass that sets its own extra= keeps it; params.yaml extras then pass through."""
    with Pipeline("loose", root=tmp_path) as pipeline:
        _loose_stage(params=_LooseParams())
    params_file = tmp_path / "params.yaml"
    params_file.write_text("loose/_loose_stage:\n  extra: 1\n")

    assert parameters.load_params_yaml(pipeline, params_file, foresee=None) == {
        "loose/_loose_stage": {"extra": 1}
    }


class _DerivedParams(stage_def.StageParams):
    lr: float = 0.01

    @pydantic.computed_field
    @property
    def half_lr(self) -> float:
        return self.lr / 2


def test_apply_overrides_keeps_computed_fields_out_of_validation() -> None:
    """A computed field is dumped but is not an input; with extra='forbid' it must not be fed back."""
    result = parameters.apply_overrides(_DerivedParams(), "p/s", {"p/s": {"lr": 0.5}})

    assert result.half_lr == 0.25


class _OptimizerParams(stage_def.StageParams):
    momentum: float = 0.9


class _NestedLoadParams(stage_def.StageParams):
    optimizer: _OptimizerParams = _OptimizerParams()


@stage
def _nested_stage(params: _NestedLoadParams) -> None:
    pass


def test_load_params_yaml_names_the_nested_model_of_an_unknown_field(tmp_path: Path) -> None:
    with Pipeline("n", root=tmp_path) as pipeline:
        _nested_stage(params=_NestedLoadParams())
    params_file = tmp_path / "params.yaml"
    params_file.write_text("n/_nested_stage:\n  optimizer:\n    momentm: 0.5\n")

    with pytest.raises(
        exceptions.PipelineConfigError,
        match=r"^params\.yaml key 'n/_nested_stage': field 'optimizer\.momentm' is not a field "
        + r"of _OptimizerParams; did you mean 'momentum'\?$",
    ):
        parameters.load_params_yaml(pipeline, params_file, foresee=None)


class _PlainOptimizer(BaseModel):
    momentum: float = 0.9


class _AllowingOptimizer(BaseModel):
    model_config: ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(extra="allow")
    momentum: float = 0.9
    inner: _PlainOptimizer = _PlainOptimizer()


class _PlainNestedParams(stage_def.StageParams):
    optimizer: _PlainOptimizer = _PlainOptimizer()
    layers: list[_PlainOptimizer] = []
    named: dict[str, _PlainOptimizer] = {}
    loose: _AllowingOptimizer = _AllowingOptimizer()


@stage
def _plain_nested_stage(params: _PlainNestedParams) -> None:
    pass


def _plain_nested_pipeline(tmp_path: Path) -> Pipeline:
    with Pipeline("n", root=tmp_path) as pipeline:
        _plain_nested_stage(params=_PlainNestedParams())
    return pipeline


@pytest.mark.parametrize(
    ("params_yaml", "path"),
    [
        ("  optimizer:\n    momentm: 0.5\n", "optimizer.momentm"),
        ("  layers:\n  - momentm: 0.5\n", "layers.0.momentm"),
        ("  named:\n    a:\n      momentm: 0.5\n", "named.a.momentm"),
        ("  loose:\n    inner:\n      momentm: 0.5\n", "loose.inner.momentm"),
    ],
    ids=["model", "list-of-models", "dict-of-models", "inside-an-allowing-model"],
)
def test_load_params_yaml_refuses_a_typo_inside_a_plain_nested_model(
    tmp_path: Path, params_yaml: str, path: str
) -> None:
    """Pydantic ignores an unknown key in a plain BaseModel, so the typo would run the default."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text("n/_plain_nested_stage:\n" + params_yaml)

    with pytest.raises(exceptions.PipelineConfigError) as exc_info:
        parameters.load_params_yaml(_plain_nested_pipeline(tmp_path), params_file, foresee=None)

    assert str(exc_info.value) == (
        f"params.yaml key 'n/_plain_nested_stage': field '{path}' is not a field of "
        + "_PlainOptimizer; did you mean 'momentum'?"
    )


def test_load_params_yaml_lets_a_nested_model_that_allows_extra_fields_take_one(
    tmp_path: Path,
) -> None:
    pipeline = _plain_nested_pipeline(tmp_path)
    params_file = tmp_path / "params.yaml"
    params_file.write_text("n/_plain_nested_stage:\n  loose:\n    extra: 1\n")

    overrides = parameters.load_params_yaml(pipeline, params_file, foresee=None)

    effective = parameters.get_effective_params(
        pipeline.get_stage("n/_plain_nested_stage")["params"], "n/_plain_nested_stage", overrides
    )
    assert effective["loose"] == {"momentum": 0.9, "inner": {"momentum": 0.9}, "extra": 1}


class _AliasedOptimizer(stage_def.StageParams):
    momentum: float = pydantic.Field(0.9, alias="mom")


class _AliasedParams(stage_def.StageParams):
    learning_rate: float = pydantic.Field(0.01, alias="lr")
    epochs: int = 3
    optimizer: _AliasedOptimizer = _AliasedOptimizer.model_validate({})


class _ByNameParams(stage_def.StageParams):
    model_config: ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(populate_by_name=True)
    learning_rate: float = pydantic.Field(0.01, alias="lr")


@pytest.mark.parametrize(
    ("params", "override", "expected"),
    [
        (
            _AliasedParams(lr=0.5),
            {"epochs": 4},
            {"learning_rate": 0.5, "epochs": 4, "optimizer": {"momentum": 0.9}},
        ),
        (
            _AliasedParams(lr=0.5),
            {"lr": 0.2},
            {"learning_rate": 0.2, "epochs": 3, "optimizer": {"momentum": 0.9}},
        ),
        (
            _AliasedParams(lr=0.5),
            {"learning_rate": 0.2},
            {"learning_rate": 0.2, "epochs": 3, "optimizer": {"momentum": 0.9}},
        ),
        (
            _AliasedParams(lr=0.5),
            {"optimizer": {"mom": 0.1}},
            {"learning_rate": 0.5, "epochs": 3, "optimizer": {"momentum": 0.1}},
        ),
        (
            _AliasedParams(lr=0.5),
            {"optimizer": {"momentum": 0.1}},
            {"learning_rate": 0.5, "epochs": 3, "optimizer": {"momentum": 0.1}},
        ),
        (
            _ByNameParams.model_validate({"learning_rate": 0.5}),
            {"learning_rate": 0.2},
            {"learning_rate": 0.2},
        ),
        (_ByNameParams.model_validate({"learning_rate": 0.5}), {"lr": 0.2}, {"learning_rate": 0.2}),
    ],
    ids=[
        "other-field",
        "by-alias",
        "by-name",
        "nested-by-alias",
        "nested-by-name",
        "populate-by-name-by-name",
        "populate-by-name-by-alias",
    ],
)
def test_override_reaches_an_aliased_field_by_alias_or_by_name(
    params: stage_def.StageParams, override: dict[str, object], expected: dict[str, object]
) -> None:
    """The code's values for aliased fields survive, and either name in params.yaml applies."""
    assert parameters.get_effective_params(params, "p/s", {"p/s": override}) == expected


class _SplitAliasParams(stage_def.StageParams):
    model_config: ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(serialize_by_alias=True)
    sep: str = pydantic.Field(",", validation_alias="sep_in", serialization_alias="sep_out")
    header: bool = True


def test_override_keeps_a_field_whose_input_and_output_aliases_differ() -> None:
    """The value from code survives an override of another field, whatever the field dumps as."""
    effective = parameters.apply_overrides(
        _SplitAliasParams.model_validate({"sep_in": ";"}), "p/s", {"p/s": {"header": False}}
    )

    assert (effective.sep, effective.header) == (";", False)


class _ChoiceParams(stage_def.StageParams):
    learning_rate: float = pydantic.Field(
        0.01, validation_alias=pydantic.AliasChoices("lr", "rate")
    )
    epochs: int = 3


class _PathParams(stage_def.StageParams):
    sep: str = pydantic.Field(",", validation_alias=pydantic.AliasPath("csv", "sep"))
    header: bool = True


@pytest.mark.parametrize(
    ("params", "override", "expected"),
    [
        (
            _ChoiceParams.model_validate({"rate": 0.5}),
            {"epochs": 4},
            {"learning_rate": 0.5, "epochs": 4},
        ),
        (
            _ChoiceParams.model_validate({"rate": 0.5}),
            {"rate": 0.2},
            {"learning_rate": 0.2, "epochs": 3},
        ),
        (
            _ChoiceParams.model_validate({"rate": 0.5}),
            {"lr": 0.2},
            {"learning_rate": 0.2, "epochs": 3},
        ),
        (
            _PathParams.model_validate({"csv": {"sep": ";"}}),
            {"header": False},
            {"sep": ";", "header": False},
        ),
        (
            _PathParams.model_validate({"csv": {"sep": ";"}}),
            {"sep": "|"},
            {"sep": "|", "header": True},
        ),
    ],
    ids=[
        "choices-other-field",
        "choices-second-choice",
        "choices-first-choice",
        "path-other-field",
        "path-by-name",
    ],
)
def test_override_reaches_a_field_with_alias_choices_or_an_alias_path(
    params: stage_def.StageParams, override: dict[str, object], expected: dict[str, object]
) -> None:
    assert parameters._override_errors(params, "p/s", {"p/s": override}) == []
    assert parameters.get_effective_params(params, "p/s", {"p/s": override}) == expected


@pytest.mark.parametrize(
    ("override", "message"),
    [
        (
            {"rat": 0.2},
            "field 'rat' is not a field of _ChoiceParams; did you mean 'rate'?",
        ),
        (
            {"rate": 0.2, "lr": 0.3},
            "field 'learning_rate' is set twice, as 'rate' and as 'lr'",
        ),
    ],
    ids=["typo", "two-choices"],
)
def test_alias_choices_typo_and_double_setting_are_refused(
    override: dict[str, object], message: str
) -> None:
    params = _ChoiceParams.model_validate({"rate": 0.5})

    assert parameters._override_errors(params, "p/s", {"p/s": override}) == [
        ("p/s", f"params.yaml key 'p/s': {message}")
    ]


def test_aliased_field_typo_is_refused_suggesting_the_alias() -> None:
    errors = parameters._override_errors(_AliasedParams(lr=0.5), "p/s", {"p/s": {"lrr": 0.2}})

    assert errors == [
        (
            "p/s",
            "params.yaml key 'p/s': field 'lrr' is not a field of _AliasedParams; "
            + "did you mean 'lr'?",
        )
    ]


def test_variant_key_by_field_name_replaces_base_key_by_alias() -> None:
    """Both spellings name one field, so the variant's key wins over the base key's."""
    overrides = {"p/s": {"lr": 0.2}, "p/s@v": {"learning_rate": 0.3}}

    effective = parameters.get_effective_params(_AliasedParams(lr=0.5), "p/s@v", overrides)

    assert effective["learning_rate"] == 0.3


def test_one_key_setting_a_field_by_name_and_by_alias_is_refused() -> None:
    errors = parameters._override_errors(
        _AliasedParams(lr=0.5), "p/s", {"p/s": {"lr": 0.2, "learning_rate": 0.3}}
    )

    assert errors == [
        (
            "p/s",
            "params.yaml key 'p/s': field 'learning_rate' is set twice, "
            + "as 'lr' and as 'learning_rate'",
        )
    ]


@stage
def _aliased_stage(params: _AliasedParams) -> None:
    pass


def test_load_params_yaml_accepts_an_aliased_field_by_either_name(tmp_path: Path) -> None:
    with Pipeline("a", root=tmp_path) as pipeline:
        _aliased_stage(params=_AliasedParams(lr=0.5))
    params_file = tmp_path / "params.yaml"
    params_file.write_text("a/_aliased_stage:\n  lr: 0.2\n  optimizer:\n    momentum: 0.1\n")

    overrides = parameters.load_params_yaml(pipeline, params_file, foresee=None)

    assert parameters.get_effective_params(
        pipeline.get_stage("a/_aliased_stage")["params"], "a/_aliased_stage", overrides
    ) == {"learning_rate": 0.2, "epochs": 3, "optimizer": {"momentum": 0.1}}


# -----------------------------------------------------------------------------
# load_params_yaml(validate_values=False): only a stage's rejected values are left to it
# -----------------------------------------------------------------------------


def _aliased_pipeline(tmp_path: Path) -> Pipeline:
    with Pipeline("a", root=tmp_path) as pipeline:
        _aliased_stage(params=_AliasedParams(lr=0.5))
    return pipeline


def test_load_params_yaml_can_leave_a_rejected_value_to_the_stage_that_reads_it(
    tmp_path: Path,
) -> None:
    """With ``validate_values=False`` a value a stage's params class rejects is returned as
    written, for that stage's decision to refuse: validating the stage's merged values still
    fails there, on that value. Each stage is checked as it reads its keys, so the variant whose
    own key replaces the bad base value stays valid. The default load refuses the same file."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text("p/_load_stage:\n  lr: fast\np/_load_stage@v:\n  lr: 0.25\n")
    pipeline = _pipeline(tmp_path)

    overrides = parameters.load_params_yaml(
        pipeline, params_file, validate_values=False, foresee=None
    )

    assert overrides == {"p/_load_stage": {"lr": "fast"}, "p/_load_stage@v": {"lr": 0.25}}
    with pytest.raises(ValidationError) as rejected:
        parameters.get_effective_params(
            pipeline.get_stage("p/_load_stage")["params"], "p/_load_stage", overrides
        )
    assert [(error["loc"], error["input"]) for error in rejected.value.errors()] == [
        (("lr",), "fast")
    ]
    assert parameters.get_effective_params(
        pipeline.get_stage("p/_load_stage@v")["params"], "p/_load_stage@v", overrides
    ) == {"lr": 0.25}
    with pytest.raises(exceptions.PipelineConfigError) as refused:
        parameters.load_params_yaml(pipeline, params_file, foresee=None)
    assert str(refused.value) == (
        "params.yaml key 'p/_load_stage': field 'lr' value 'fast' is invalid for _LoadParams: "
        + "Input should be a valid number, unable to parse string as a number"
    )


@pytest.mark.parametrize("force", [False, True], ids=["unforced", "forced"])
def test_load_params_yaml_leaves_a_variants_rejected_value_to_its_decision(
    tmp_path: Path, force: bool
) -> None:
    """An ordinary variant is one of the pipeline's own stages: with ``validate_values=False``
    the value its params class rejects reaches its decision, which names it cannot_run with no
    run key, forced or not. The stage it is a variant of, which the variant's key does not
    reach, keeps its own values."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text("p/_load_stage@v:\n  lr: fast\n")
    pipeline = _pipeline(tmp_path)
    with pytest.raises(ValidationError) as invalid:
        _LoadParams.model_validate({"lr": "fast"})

    overrides = parameters.load_params_yaml(
        pipeline, params_file, validate_values=False, foresee=None
    )
    decision = skip.decide(
        skip.DecisionStage.of(
            pipeline.get_stage("p/_load_stage@v"),
            fingerprint={},
            unsafe_fingerprint=False,
            overrides=overrides,
        ),
        None,
        decision_inputs.Observer(
            helpers.workspace_store(tmp_path, {}),
            None,
            state_dir=tmp_path / ".pivot",
            project_root=tmp_path,
            tracked=explain.UNTRACKED,
            published=cache.Published(tmp_path / ".pivot" / "cache" / "files"),
            view=workspace.DISK,
        ),
        force=force,
    )

    assert overrides == {"p/_load_stage@v": {"lr": "fast"}}
    assert (decision.outcome, decision.reason, decision.run_key) == (
        "cannot_run",
        "Invalid params.yaml:\n" + parameters.describe_validation_error(_LoadParams, invalid.value),
        None,
    )
    assert parameters.get_effective_params(
        pipeline.get_stage("p/_load_stage")["params"], "p/_load_stage", overrides
    ) == {"lr": 0.01}


@pytest.mark.parametrize(
    ("make_pipeline", "text", "lines"),
    [
        pytest.param(
            _pipeline,
            "p/_load_stgae:\n  lr: 2\np/_load_stage:\n  lr: fast\n",
            [
                "params.yaml key 'p/_load_stgae' names no stage in pipeline 'p'; "
                + "did you mean 'p/_load_stage' or 'p/_load_stage@v'?"
            ],
            id="stage-name",
        ),
        pytest.param(
            _pipeline,
            "p/_load_stage: 3\np/_load_stage@v:\n  lr: fast\n",
            ["params.yaml key 'p/_load_stage' must map parameter names to values, got int"],
            id="stage-value-not-a-mapping",
        ),
        pytest.param(
            _pipeline,
            "p/_load_stage:\n  lrr: 0.5\np/_load_stage@v:\n  zzz: 1\n  lr: x\n",
            [
                "params.yaml key 'p/_load_stage': field 'lrr' is not a field of _LoadParams; "
                + "did you mean 'lr'?",
                "params.yaml key 'p/_load_stage@v': field 'zzz' is not a field of _LoadParams; "
                + "its fields are 'lr'",
            ],
            id="field-name",
        ),
        pytest.param(
            _plain_nested_pipeline,
            "n/_plain_nested_stage:\n  layers:\n  - momentm: 0.5\n  optimizer:\n    momentum: x\n",
            [
                "params.yaml key 'n/_plain_nested_stage': field 'layers.0.momentm' is not a "
                + "field of _PlainOptimizer; did you mean 'momentum'?"
            ],
            id="nested-field-name",
        ),
        pytest.param(
            _aliased_pipeline,
            "a/_aliased_stage:\n  lrr: 0.2\n  epochs: many\n",
            [
                "params.yaml key 'a/_aliased_stage': field 'lrr' is not a field of "
                + "_AliasedParams; did you mean 'lr'?"
            ],
            id="alias-typo",
        ),
        pytest.param(
            _aliased_pipeline,
            "a/_aliased_stage:\n  lr: 0.2\n  learning_rate: 0.3\n  epochs: many\n",
            [
                "params.yaml key 'a/_aliased_stage': field 'learning_rate' is set twice, "
                + "as 'lr' and as 'learning_rate'"
            ],
            id="set-twice",
        ),
    ],
)
def test_load_params_yaml_without_value_validation_still_refuses_names_and_shapes(
    tmp_path: Path,
    make_pipeline: collections.abc.Callable[[Path], Pipeline],
    text: str,
    lines: list[str],
) -> None:
    """``validate_values=False`` leaves only rejected values to the stages that read them. A key
    that names no stage or maps to no values, and a field name, nested field name or alias that
    names no field or sets one twice, is still refused at load, beside a rejected value it no
    longer reports."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text(text)

    with pytest.raises(exceptions.PipelineConfigError) as refused:
        parameters.load_params_yaml(
            make_pipeline(tmp_path), params_file, validate_values=False, foresee=None
        )

    assert str(refused.value).splitlines() == lines


def _write_malformed_yaml(path: Path) -> None:
    path.write_text("invalid: yaml: content: ::::")


def _write_list_root(path: Path) -> None:
    path.write_text("- item1\n- item2\n")


def _make_directory(path: Path) -> None:
    path.mkdir()


@pytest.mark.parametrize(
    ("write", "prefix"),
    [
        pytest.param(_write_malformed_yaml, "Failed to parse {path}: ", id="malformed"),
        pytest.param(_make_directory, "Failed to read {path}: ", id="unreadable"),
        pytest.param(
            _write_list_root, "params.yaml root must be a dict, got list", id="root-not-a-mapping"
        ),
    ],
)
def test_load_params_yaml_without_value_validation_still_refuses_a_file_it_cannot_use(
    tmp_path: Path, write: collections.abc.Callable[[Path], None], prefix: str
) -> None:
    params_file = tmp_path / "params.yaml"
    write(params_file)

    with pytest.raises(exceptions.ParamsError) as refused:
        parameters.load_params_yaml(
            _pipeline(tmp_path), params_file, validate_values=False, foresee=None
        )

    assert str(refused.value).startswith(prefix.format(path=params_file)), refused.value


def test_load_params_yaml_without_value_validation_keeps_an_allowed_extra_field(
    tmp_path: Path,
) -> None:
    """A params class that allows extra fields takes one with ``validate_values=False`` too; only
    the value its class rejects is left to the stage."""
    with Pipeline("loose", root=tmp_path) as pipeline:
        _loose_stage(params=_LooseParams())
    params_file = tmp_path / "params.yaml"
    params_file.write_text("loose/_loose_stage:\n  extra: 1\n  lr: fast\n")

    overrides = parameters.load_params_yaml(
        pipeline, params_file, validate_values=False, foresee=None
    )

    assert overrides == {"loose/_loose_stage": {"extra": 1, "lr": "fast"}}
    with pytest.raises(ValidationError) as rejected:
        parameters.get_effective_params(
            pipeline.get_stage("loose/_loose_stage")["params"], "loose/_loose_stage", overrides
        )
    assert [error["loc"] for error in rejected.value.errors()] == [("lr",)]


class _Head(BaseModel):
    size: int = pydantic.Field(8, alias="sz")


class _ShapesParams(stage_def.StageParams):
    maybe: list[_Head] | None = None
    seq: collections.abc.Sequence[_Head] = ()
    pair: tuple[_Head, _Head] = (_Head.model_validate({}), _Head.model_validate({}))
    annotated: list[Annotated[_Head, pydantic.Field(description="a head")]] = []
    either: _Head | int = 0


_SHAPES: list[tuple[str, object, str]] = [
    ("maybe", [{}], "maybe.0"),
    ("seq", [{}], "seq.0"),
    ("pair", [{"size": 1}, {}], "pair.1"),
    ("annotated", [{}], "annotated.0"),
    ("either", {}, "either"),
]
_SHAPE_IDS = ["list-or-none", "sequence", "fixed-tuple", "annotated-items", "model-or-int"]


def _with_key(value: object, key: str, item: object) -> object:
    """``value`` with ``key: item`` added to its last mapping."""
    if isinstance(value, dict):
        return {**value, key: item}
    items = list(cast("list[dict[str, object]]", value))
    return [*items[:-1], {**items[-1], key: item}]


@pytest.mark.parametrize(("field", "value", "path"), _SHAPES, ids=_SHAPE_IDS)
def test_typo_inside_a_model_in_any_container_shape_is_refused(
    field: str, value: object, path: str
) -> None:
    errors = parameters._override_errors(
        _ShapesParams(), "p/s", {"p/s": {field: _with_key(value, "siez", 3)}}
    )

    assert errors == [
        (
            "p/s",
            f"params.yaml key 'p/s': field '{path}.siez' is not a field of _Head; "
            + "did you mean 'size' or 'sz'?",
        )
    ]


@pytest.mark.parametrize(("field", "value", "path"), _SHAPES, ids=_SHAPE_IDS)
@pytest.mark.parametrize("spelling", ["sz", "size"])
def test_alias_inside_a_model_in_any_container_shape_applies(
    field: str, value: object, path: str, spelling: str
) -> None:
    del path
    override = {"p/s": {field: _with_key(value, spelling, 16)}}

    assert parameters._override_errors(_ShapesParams(), "p/s", override) == []
    effective = parameters.apply_overrides(_ShapesParams(), "p/s", override)
    held = getattr(effective, field)
    last = held if isinstance(held, _Head) else list(held)[-1]
    assert last.size == 16


@pytest.mark.parametrize(("field", "value", "path"), _SHAPES, ids=_SHAPE_IDS)
def test_nested_field_set_by_name_and_alias_in_any_container_shape_is_refused(
    field: str, value: object, path: str
) -> None:
    both = _with_key(_with_key(value, "sz", 1), "size", 2)

    assert parameters._override_errors(_ShapesParams(), "p/s", {"p/s": {field: both}}) == [
        ("p/s", f"params.yaml key 'p/s': field '{path}.size' is set twice, as 'sz' and as 'size'")
    ]


@pytest.mark.parametrize(
    ("base", "variant", "expected"),
    [
        ({"lr": 0.2}, {"learning_rate": 0.3}, 0.3),
        ({"learning_rate": 0.2}, {"lr": 0.3}, 0.3),
    ],
    ids=["base-by-alias", "base-by-name"],
)
def test_variant_key_replaces_base_key_whichever_spells_the_field(
    base: dict[str, object], variant: dict[str, object], expected: float
) -> None:
    overrides = {"p/s": base, "p/s@v": variant}
    params = _AliasedParams(lr=0.5)

    assert parameters._override_errors(params, "p/s@v", overrides) == []
    assert parameters.get_effective_params(params, "p/s@v", overrides)["learning_rate"] == expected
    assert parameters.get_effective_params(params, "p/s", overrides)["learning_rate"] == 0.2


def test_variant_key_replaces_base_key_spelling_a_nested_field_differently() -> None:
    overrides = {"p/s": {"optimizer": {"mom": 0.1}}, "p/s@v": {"optimizer": {"momentum": 0.2}}}
    params = _AliasedParams(lr=0.5)

    assert parameters._override_errors(params, "p/s@v", overrides) == []
    assert parameters.get_effective_params(params, "p/s@v", overrides)["optimizer"] == {
        "momentum": 0.2
    }


# -----------------------------------------------------------------------------
# build_params_instance tests
# -----------------------------------------------------------------------------


def test_build_params_instance_defaults_only() -> None:
    instance = parameters.build_params_instance(TrainParams, "train", None)
    assert isinstance(instance, TrainParams)
    assert instance.learning_rate == 0.01
    assert instance.epochs == 100
    assert instance.batch_size == 32


def test_build_params_instance_with_yaml_overrides() -> None:
    yaml_overrides = {"train": {"learning_rate": 0.001, "epochs": 200}}
    instance = parameters.build_params_instance(TrainParams, "train", yaml_overrides)
    assert isinstance(instance, TrainParams)
    assert instance.learning_rate == 0.001, "YAML should override default"
    assert instance.epochs == 200, "YAML should override default"
    assert instance.batch_size == 32, "Unspecified fields keep defaults"


def test_build_params_instance_missing_stage_in_yaml() -> None:
    yaml_overrides = {"other_stage": {"lr": 0.1}}
    instance = parameters.build_params_instance(TrainParams, "train", yaml_overrides)
    assert isinstance(instance, TrainParams)
    assert instance.learning_rate == 0.01, "Should use defaults when stage not in YAML"


def test_build_params_instance_extra_yaml_fields_ignored() -> None:
    yaml_overrides = {"train": {"learning_rate": 0.002, "extra_field": "ignored"}}
    instance = parameters.build_params_instance(TrainParams, "train", yaml_overrides)
    assert isinstance(instance, TrainParams)
    assert instance.learning_rate == 0.002
    assert not hasattr(instance, "extra_field"), "Extra fields should be ignored"


def test_build_params_instance_required_field_from_yaml() -> None:
    yaml_overrides = {"process": {"name": "my_process"}}
    instance = parameters.build_params_instance(RequiredParams, "process", yaml_overrides)
    assert isinstance(instance, RequiredParams)
    assert instance.name == "my_process"
    assert instance.value == 10


def test_build_params_instance_required_field_missing_raises() -> None:
    with pytest.raises(ValidationError):
        parameters.build_params_instance(RequiredParams, "process", {})


def test_build_params_instance_type_mismatch_raises() -> None:
    yaml_overrides = {"train": {"epochs": "not_an_int"}}
    with pytest.raises(ValidationError):
        parameters.build_params_instance(TrainParams, "train", yaml_overrides)


def test_build_params_instance_nested_model() -> None:
    yaml_overrides = {"complex": {"debug": True}}
    instance = parameters.build_params_instance(ComplexParams, "complex", yaml_overrides)
    assert isinstance(instance, ComplexParams)
    assert instance.debug is True
    assert instance.training.lr == 0.001
    assert instance.training.optimizer == "adam"


# -----------------------------------------------------------------------------
# get_effective_params tests
# -----------------------------------------------------------------------------


def test_get_effective_params_with_instance() -> None:
    """get_effective_params returns dict from instance."""
    instance = TrainParams(learning_rate=0.05, epochs=50)
    params_dict = parameters.get_effective_params(instance, "train", None)
    assert params_dict == {"learning_rate": 0.05, "epochs": 50, "batch_size": 32}


def test_get_effective_params_normalizes_tuples_to_lists() -> None:
    """get_effective_params converts tuples to lists via model_dump(mode='json')."""
    instance = TupleParams()
    result = parameters.get_effective_params(instance, "plot", None)

    # Top-level tuple should be converted to list
    assert isinstance(result["token_range"], list), "token_range should be a list"
    assert result["token_range"] == [5000.0, 100000000.0]

    # Nested tuples in list should be converted to lists
    assert isinstance(result["time_buckets"], list), "time_buckets should be a list"
    assert isinstance(result["time_buckets"][0], list), "time_buckets[0] should be a list"
    assert result["time_buckets"] == [[1, 15], [16, 60], [60, 240]]


# -----------------------------------------------------------------------------
# model_dump tests (Pydantic built-in, replacing params_to_dict)
# -----------------------------------------------------------------------------


def test_params_to_dict_simple() -> None:
    instance = TrainParams(learning_rate=0.05, epochs=50, batch_size=16)
    result = instance.model_dump()
    assert result == {"learning_rate": 0.05, "epochs": 50, "batch_size": 16}


def test_params_to_dict_nested() -> None:
    instance = ComplexParams(debug=True, training=NestedParams(lr=0.01, optimizer="sgd"))
    result = instance.model_dump()
    assert result == {
        "debug": True,
        "training": {"lr": 0.01, "optimizer": "sgd"},
    }


# -----------------------------------------------------------------------------
# validate_params_cls tests
# -----------------------------------------------------------------------------


def test_validate_params_cls_with_basemodel() -> None:
    assert parameters.validate_params_cls(TrainParams) is True


def test_validate_params_cls_with_non_class() -> None:
    assert parameters.validate_params_cls("not a class") is False


def test_validate_params_cls_with_regular_class() -> None:
    class RegularClass:
        pass

    assert parameters.validate_params_cls(RegularClass) is False


def test_validate_params_cls_with_dict() -> None:
    assert parameters.validate_params_cls(dict) is False


# -----------------------------------------------------------------------------
# apply_overrides tests (replacing extract_stage_params)
# -----------------------------------------------------------------------------


def test_apply_overrides_with_pydantic_model() -> None:
    instance = TrainParams()  # All defaults
    overrides = {"train": {"learning_rate": 0.005}}
    result = parameters.apply_overrides(instance, "train", overrides)
    assert isinstance(result, TrainParams)
    assert result.learning_rate == 0.005
    assert result.epochs == 100
    assert result.batch_size == 32


def test_apply_overrides_no_overrides() -> None:
    instance = TrainParams(learning_rate=0.02)
    result = parameters.apply_overrides(instance, "train", None)
    assert result is instance, "Should return same instance when no overrides"


def test_apply_overrides_preserves_unspecified_fields() -> None:
    instance = TrainParams(learning_rate=0.02, epochs=50)
    overrides = {"train": {"learning_rate": 0.005}}
    result = parameters.apply_overrides(instance, "train", overrides)
    assert result.learning_rate == 0.005
    assert result.epochs == 50, "Unspecified fields should be preserved"


def test_get_effective_params_with_overrides() -> None:
    instance = TrainParams()
    overrides = {"train": {"learning_rate": 0.002}}
    params_dict = parameters.get_effective_params(instance, "train", overrides)
    assert params_dict == {"learning_rate": 0.002, "epochs": 100, "batch_size": 32}


def test_get_effective_params_no_instance() -> None:
    params_dict = parameters.get_effective_params(None, "train", None)
    assert params_dict == {}


class _SecretParams(stage_def.StageParams):
    token: pydantic.SecretStr = pydantic.SecretStr("code-token")
    raw: pydantic.SecretBytes = pydantic.SecretBytes(b"code-bytes")
    keys: list[pydantic.SecretStr] = []
    epochs: int = 3


_SECRET_KEY = "ab" * 32


def _hmac_digest(key_hex: str, value: bytes) -> str:
    return "hmac:" + hmac.new(bytes.fromhex(key_hex), value, hashlib.sha256).hexdigest()[:16]


def test_get_effective_params_records_a_secret_as_a_keyed_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A masked secret ('**********') hid a changed value from change detection; an unkeyed
    hash of the value would let anyone with the lock file test guesses offline."""
    monkeypatch.setenv("PIVOT_SECRET_KEY", _SECRET_KEY)
    first = parameters.get_effective_params(
        _SecretParams(), "p/s", {"p/s": {"token": "first-token", "keys": ["k1"]}}
    )
    second = parameters.get_effective_params(
        _SecretParams(), "p/s", {"p/s": {"token": "second-token", "keys": ["k1"]}}
    )

    assert first["token"] == _hmac_digest(_SECRET_KEY, b"first-token")
    assert first["raw"] == _hmac_digest(_SECRET_KEY, b"code-bytes")
    assert first["keys"] == [_hmac_digest(_SECRET_KEY, b"k1")]
    assert first["epochs"] == 3
    assert first["token"] != second["token"]
    assert first["raw"] == second["raw"]
    text = json.dumps([first, second])
    for value in (b"first-token", b"second-token", b"code-bytes", b"k1"):
        assert value.decode() + '"' not in text
        assert hashlib.sha256(value).hexdigest()[:16] not in text, "derivable without the key"


def test_secret_key_is_created_once_private_and_gitignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PIVOT_SECRET_KEY", raising=False)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    gitignore = tmp_path / ".pivot" / ".gitignore"
    gitignore.write_text("/cache/\n")

    first = parameters.get_effective_params(_SecretParams(), "p/s", None)
    second = parameters.get_effective_params(_SecretParams(), "p/s", None)

    key_file = tmp_path / ".pivot" / "secret.key"
    assert key_file.stat().st_mode & 0o777 == 0o600
    key_hex = key_file.read_text().strip()
    assert len(bytes.fromhex(key_hex)) == 32
    assert first == second
    assert first["token"] == _hmac_digest(key_hex, b"code-token")
    assert gitignore.read_text().splitlines() == ["/cache/", "/secret.key"]


def test_secret_key_from_the_environment_overrides_the_key_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".pivot" / "secret.key").write_text("cd" * 32 + "\n")
    monkeypatch.setenv("PIVOT_SECRET_KEY", _SECRET_KEY)

    effective = parameters.get_effective_params(_SecretParams(), "p/s", None)

    assert effective["token"] == _hmac_digest(_SECRET_KEY, b"code-token")


@pytest.mark.parametrize("bad", ["not-hex", "abcd"], ids=["not-hex", "too-short"])
def test_secret_key_from_the_environment_must_be_32_hex_bytes(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    monkeypatch.setenv("PIVOT_SECRET_KEY", bad)

    with pytest.raises(exceptions.ParamsError, match="PIVOT_SECRET_KEY must be"):
        parameters.get_effective_params(_SecretParams(), "p/s", None)


def test_params_without_secrets_never_create_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PIVOT_SECRET_KEY", raising=False)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()

    _ = parameters.get_effective_params(TrainParams(), "p/s", None)

    assert not (tmp_path / ".pivot" / "secret.key").exists()


@pytest.mark.parametrize("target_exists", [True, False], ids=["to-a-key", "dangling"])
def test_symlinked_secret_key_is_refused_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_exists: bool
) -> None:
    monkeypatch.delenv("PIVOT_SECRET_KEY", raising=False)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    elsewhere = tmp_path / "elsewhere.key"
    if target_exists:
        elsewhere.write_text("ab" * 32 + "\n")
    key_file = tmp_path / ".pivot" / "secret.key"
    key_file.symlink_to(elsewhere)

    with pytest.raises(exceptions.ParamsError, match="secret.key is a symbolic link"):
        parameters.get_effective_params(_SecretParams(), "p/s", None)

    assert key_file.is_symlink()
    assert elsewhere.exists() == target_exists


def test_symlinked_gitignore_is_refused_before_a_key_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PIVOT_SECRET_KEY", raising=False)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    elsewhere = tmp_path / "elsewhere.gitignore"
    elsewhere.write_text("/cache/\n")
    (tmp_path / ".pivot" / ".gitignore").symlink_to(elsewhere)

    with pytest.raises(exceptions.ParamsError, match=r"\.gitignore is a symbolic link"):
        parameters.get_effective_params(_SecretParams(), "p/s", None)

    assert elsewhere.read_text() == "/cache/\n"
    assert not (tmp_path / ".pivot" / "secret.key").exists()
    assert not list((tmp_path / ".pivot").glob(".secret-key-*"))


_OLD_GITIGNORE = "# Cache directory\n/cache/\n\n/state.lmdb/\n/locks/\n/agent.sock\n/plots/\n"


def _assert_gitignore_kept(root: Path, keys: set[str]) -> None:
    lines = (root / ".pivot" / ".gitignore").read_text().splitlines()
    assert [line for line in _OLD_GITIGNORE.splitlines() if line not in lines] == []
    assert lines.count("/secret.key") == 1, lines
    assert keys == {(root / ".pivot" / "secret.key").read_text().strip()}


def _create_key_at(barrier: threading.Barrier, keys: list[str]) -> None:
    barrier.wait()
    keys.append(parameters._secret_key().hex())


def test_racing_threads_keep_every_gitignore_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pivot status` explains stages in a thread pool; each thread that finds no key used to
    rewrite .gitignore, and a reader during the truncation wrote back '/secret.key' alone."""
    monkeypatch.delenv("PIVOT_SECRET_KEY", raising=False)
    for trial in range(20):
        root = tmp_path / f"trial{trial}"
        (root / ".pivot").mkdir(parents=True)
        (root / ".pivot" / ".gitignore").write_text(_OLD_GITIGNORE)
        monkeypatch.setattr(project, "_project_root_cache", root)
        barrier = threading.Barrier(16)
        keys = list[str]()
        threads = [threading.Thread(target=_create_key_at, args=(barrier, keys)) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        _assert_gitignore_kept(root, set(keys))


class _SecretDefault(stage_def.StageParams):
    token: pydantic.SecretStr = pydantic.SecretStr("unset")


_SECRET_CREDS = _SecretDefault(token=pydantic.SecretStr("value"))


def _uses_secret_default(creds: _SecretDefault = _SECRET_CREDS) -> int:
    return len(creds.token.get_secret_value())


def _fingerprint_at(barrier: threading.Barrier, digests: list[str]) -> None:
    barrier.wait()
    manifest = fingerprint.get_stage_fingerprint(_uses_secret_default)
    digests.append(manifest[f"default:{__name__}._uses_secret_default.creds"])


def test_racing_fingerprints_create_one_key_and_keep_every_gitignore_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A secret in a helper default is digested while fingerprinting, which may be the first
    use of the key: racing fingerprints must share one key and leave .gitignore whole."""
    monkeypatch.delenv("PIVOT_SECRET_KEY", raising=False)
    for trial in range(10):
        root = tmp_path / f"trial{trial}"
        (root / ".pivot").mkdir(parents=True)
        (root / ".pivot" / ".gitignore").write_text(_OLD_GITIGNORE)
        monkeypatch.setattr(project, "_project_root_cache", root)
        barrier = threading.Barrier(16)
        digests = list[str]()
        threads = [
            threading.Thread(target=_fingerprint_at, args=(barrier, digests)) for _ in range(16)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(digests) == 16 and len(set(digests)) == 1, digests
        assert (root / ".pivot" / "secret.key").exists(), "fingerprinting should create the key"
        _assert_gitignore_kept(root, {parameters._secret_key().hex()})


_KEY_CHILD = """\
import pathlib, sys, time
from pivot import parameters, project
root, ready, go = (pathlib.Path(arg) for arg in sys.argv[1:4])
project._project_root_cache = root
ready.touch()
while not go.exists():
    time.sleep(0.0005)
print(parameters._secret_key().hex())
"""


def test_racing_processes_keep_every_gitignore_line(tmp_path: Path) -> None:
    child = tmp_path / "child.py"
    child.write_text(_KEY_CHILD)
    env = {key: value for key, value in os.environ.items() if key != "PIVOT_SECRET_KEY"}
    for trial in range(8):
        root = tmp_path / f"trial{trial}"
        (root / ".pivot").mkdir(parents=True)
        (root / ".pivot" / ".gitignore").write_text(_OLD_GITIGNORE)
        go = root / "go"
        readies = [root / f"ready{index}" for index in range(8)]
        processes = [
            subprocess.Popen(
                [sys.executable, str(child), str(root), str(ready), str(go)],
                stdout=subprocess.PIPE,
                env=env,
                text=True,
            )
            for ready in readies
        ]
        deadline = time.monotonic() + 60
        while not all(ready.exists() for ready in readies):
            assert time.monotonic() < deadline, "children did not start"
            time.sleep(0.005)
        go.touch()
        keys = {process.communicate(timeout=60)[0].strip() for process in processes}
        assert all(process.returncode == 0 for process in processes)

        _assert_gitignore_kept(root, keys)


def test_secret_key_entry_goes_on_its_own_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PIVOT_SECRET_KEY", raising=False)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".pivot" / ".gitignore").write_text("/cache/")

    _ = parameters.get_effective_params(_SecretParams(), "p/s", None)

    assert (tmp_path / ".pivot" / ".gitignore").read_text() == "/cache/\n/secret.key\n"


class _PinHolder(BaseModel):
    pin: pydantic.Secret[int] = pydantic.Secret[int](1)
    label: str = "x"


type _Token = pydantic.SecretStr
type _Tokens = list[_Token]
type _Box[T] = list[T]


class _InvalidSecretParams(stage_def.StageParams):
    pin: pydantic.Secret[int] = pydantic.Secret[int](1)
    token: pydantic.SecretStr | None = None
    keys: list[pydantic.SecretStr] = []
    holder: _PinHolder = _PinHolder()
    aliased: _Token = pydantic.SecretStr("a")
    aliased_list: _Tokens = []
    boxed: _Box[pydantic.SecretStr] = []
    annotated: Annotated[_Token, pydantic.Field(description="x")] = pydantic.SecretStr("b")
    epochs: int = 3


@pytest.mark.parametrize(
    ("override", "path", "plaintext"),
    [
        ({"pin": "99x999"}, "pin", "99x999"),
        ({"token": 424242}, "token", "424242"),
        ({"keys": [7777777]}, "keys.0", "7777777"),
        ({"holder": {"pin": "55y555"}}, "holder.pin", "55y555"),
        ({"aliased": ["leak-4"]}, "aliased", "leak-4"),
        ({"aliased_list": [8888888]}, "aliased_list.0", "8888888"),
        ({"boxed": [6666666]}, "boxed.0", "6666666"),
        ({"annotated": 3333333}, "annotated", "3333333"),
    ],
    ids=[
        "secret",
        "optional-secret",
        "list-of-secrets",
        "nested-secret",
        "type-alias",
        "list-type-alias",
        "generic-type-alias",
        "annotated-type-alias",
    ],
)
def test_an_invalid_secret_value_is_not_echoed_in_the_error(
    override: dict[str, object], path: str, plaintext: str
) -> None:
    errors = parameters._override_errors(_InvalidSecretParams(), "p/s", {"p/s": override})

    assert len(errors) == 1, errors
    message = errors[0][1]
    assert message.startswith(
        f"params.yaml key 'p/s': field '{path}' value '**********' is invalid"
    )
    assert plaintext not in message


def test_an_invalid_plain_value_is_still_shown() -> None:
    errors = parameters._override_errors(_InvalidSecretParams(), "p/s", {"p/s": {"epochs": "ten"}})

    assert errors == [
        (
            "p/s",
            "params.yaml key 'p/s': field 'epochs' value 'ten' is invalid for "
            + "_InvalidSecretParams: Input should be a valid integer, unable to parse string as an "
            + "integer",
        )
    ]


# -----------------------------------------------------------------------------
# List replacement tests (deepmerge should replace, not append)
# -----------------------------------------------------------------------------


class ListParams(BaseModel):
    files: list[str] = ["default.csv"]
    tags: list[str] = ["a", "b"]


def test_params_override_replaces_lists() -> None:
    """Override list replaces base list entirely, not append."""
    instance = ListParams()
    overrides = {"stage": {"files": ["override.csv"], "tags": ["x"]}}
    result = parameters.apply_overrides(instance, "stage", overrides)

    # Lists should be replaced, not appended
    assert result.files == ["override.csv"], "List should be replaced, not appended"
    assert result.tags == ["x"], "List should be replaced, not appended"


def test_params_deep_merge_replaces_nested_lists() -> None:
    """Deep merge replaces nested lists instead of appending."""

    class NestedListParams(BaseModel):
        config: dict[str, list[str]] = {"items": ["a", "b"]}

    instance = NestedListParams()
    overrides = {"stage": {"config": {"items": ["x", "y", "z"]}}}
    result = parameters.apply_overrides(instance, "stage", overrides)

    # Nested list should be replaced
    assert result.config["items"] == ["x", "y", "z"], "Nested list should be replaced"


class _HelperDeepParams(stage_def.StageParams):
    data: typing.Any = None


class _HelperSecretValueParams(stage_def.StageParams):
    token: pydantic.Secret[typing.Any]


class _HelperIntValidator:
    def __get_pydantic_core_schema__(
        self, _source: object, handler: pydantic.GetCoreSchemaHandler
    ) -> typing.Any:
        return handler(int)


def _helper_deep_value(depth: int, leaf: object = "private-leaf") -> typing.Any:
    value = leaf
    for _ in range(depth):
        value = [value]
    return value


def _helper_alias_params(depth: int) -> type[pydantic.BaseModel]:
    make_alias: typing.Any = typing.TypeAliasType
    make_annotated: typing.Any = Annotated
    annotation: typing.Any = pydantic.SecretStr
    for index in range(depth):
        annotation = make_alias(f"SecretAlias{index}", annotation)
    field_type: typing.Any = make_annotated[annotation, _HelperIntValidator()]
    return pydantic.create_model("AliasParams", data=(field_type, 1))


def test_holds_secret_deep_annotation_refuses_naming_stage_and_parameter() -> None:
    params_cls = _helper_alias_params(1100)
    with pytest.raises(exceptions.PipelineConfigError) as caught:
        parameters._override_errors(
            params_cls(), "p/s", {"p/s": {"data": "never-echo-this-secret"}}
        )
    assert str(caught.value) == (
        "params.yaml key 'p/s': parameter 'data' of stage 'p/s' has an annotation nested too deep"
    )
    deep_input_support.assert_no_generic_report(str(caught.value))
    assert "never-echo-this-secret" not in str(caught.value)


def test_describe_validation_error_deep_annotation_names_stage() -> None:
    params_cls = _helper_alias_params(1100)
    with pytest.raises(pydantic.ValidationError) as invalid:
        params_cls.model_validate({"data": "never-echo-this-secret"})
    with pytest.raises(exceptions.PipelineConfigError) as caught:
        parameters.describe_validation_error(params_cls, invalid.value, stage_name="p/s")
    assert str(caught.value) == ("Stage 'p/s': parameter 'data' has an annotation nested too deep")
    deep_input_support.assert_no_generic_report(str(caught.value))


def test_describe_validation_error_deep_value_names_stage() -> None:
    params_cls = pydantic.create_model("ValueParams", data=(int, 1))
    with pytest.raises(pydantic.ValidationError) as invalid:
        params_cls.model_validate({"data": _helper_deep_value(15000)})
    with pytest.raises(exceptions.PipelineConfigError) as unnamed:
        parameters.describe_validation_error(params_cls, invalid.value)
    assert str(unnamed.value) == "Stage 'ValueParams': parameter 'data' has a value nested too deep"
    with pytest.raises(exceptions.PipelineConfigError) as caught:
        parameters.describe_validation_error(params_cls, invalid.value, stage_name="p/s")
    assert str(caught.value) == "Stage 'p/s': parameter 'data' has a value nested too deep"
    deep_input_support.assert_no_generic_report(str(caught.value))
    assert "private-leaf" not in str(caught.value)


def test_describe_validation_error_stack_safe_value_keeps_description() -> None:
    # Highest passing offset at base 806b3ef, the same on CPython 3.13.5 and 3.13.18: +14 under
    # `pytest` and `pytest --cov` (stack 32, 9,982 lists), +13 under `python -m pytest`, +12 under
    # CI's `pytest -n auto --cov`. Offset +2 keeps a margin of 10 below the shallowest.
    depth = 10 * sys.getrecursionlimit() - recursion_support._helper_stack_depth() + 2
    params_cls = pydantic.create_model("ValueParams", data=(int, 1))
    with pytest.raises(pydantic.ValidationError) as invalid:
        params_cls.model_validate({"data": _helper_deep_value(depth)})
    shown = "[" * depth + "'private-leaf'" + "]" * depth
    assert parameters.describe_validation_error(params_cls, invalid.value) == (
        f"field 'data' value {shown} is invalid for ValueParams: Input should be a valid integer"
    )


def test_holds_secret_stack_safe_annotation_keeps_masked_validation_error() -> None:
    depth = sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 40
    params_cls = _helper_alias_params(depth)
    assert parameters._override_errors(params_cls(), "p/s", {"p/s": {"data": "private"}}) == [
        (
            "p/s",
            "params.yaml key 'p/s': field 'data' value '**********' is invalid for AliasParams: "
            + "Input should be a valid integer, unable to parse string as an integer",
        )
    ]


type _HelperCyclicAlias = list[_HelperCyclicAlias] | pydantic.SecretStr
type _HelperCyclicPlainAlias = list[_HelperCyclicPlainAlias] | int


class _HelperCyclicModel(pydantic.BaseModel):
    child: _HelperCyclicModel | None = None
    secret: pydantic.SecretStr


class _HelperCyclicPlainModel(pydantic.BaseModel):
    child: _HelperCyclicPlainModel | None = None
    count: int = 1


def test_holds_secret_preserves_cyclic_aliases_and_models() -> None:
    assert parameters._holds_secret(_HelperCyclicAlias, set()) is True
    assert parameters._holds_secret(_HelperCyclicPlainAlias, set()) is False
    assert parameters._holds_secret(_HelperCyclicModel, set()) is True
    assert parameters._holds_secret(_HelperCyclicPlainModel, set()) is False


def test_settle_of_a_deep_param_annotation_fails_naming_stage_and_parameter(
    tmp_path: Path,
) -> None:
    """The run's settle fails the stage cannot_run, with no run key, for a param annotation
    nested too deep: the error names the stage and the parameter, and echoes no value."""
    params_cls = _helper_alias_params(1100)
    state_dir = tmp_path / ".pivot"
    lock.StageLock("p/s", lock.get_stages_dir(state_dir)).write(
        types.LockData(
            code_manifest={"self:s": "abc"},
            params={"data": 1},
            dep_hashes={},
            output_hashes={},
        )
    )
    params_stage = skip.DecisionStage(
        name="p/s",
        fingerprint={"self:s": "abc"},
        params_instance=params_cls(),
        overrides={"p/s": {"data": "never-echo-this-secret"}},
        deps={},
        outs=[],
        incremental=False,
        unsafe_fingerprint=False,
        instance_of=None,
    )
    code = stage_code.StageCode(
        manifest=params_stage.fingerprint,
        effective=params_stage.fingerprint,
        sources_token="",
        sources=None,
        declared_code_files=(),
        unsafe_fingerprint=False,
        read_submodules=(),
    )
    request = settle.SettleRequest(
        prepare=functools.partial(stage_code.Prepared, params_stage, code),
        run_id="test_run",
        force=False,
        no_commit=True,
        project_root=tmp_path,
        state_dir=state_dir,
        store_spec=store_mod.StoreSpec(
            cache_dir=str(state_dir / "cache" / "files"),
            project_root=str(tmp_path),
            pipeline_name="skip",
            input_bindings={},
            checkout_modes=cache.DEFAULT_CHECKOUT_MODE_ORDER.copy(),
        ),
    )

    settled = settle.settle_stage(
        "p/s", request, state_dir / "cache", remote=None, remote_unreachable=threading.Event()
    )

    assert settled.result is not None, settled
    assert (settled.result["status"], settled.decision.outcome, settled.decision.run_key) == (
        types.StageStatus.FAILED,
        "cannot_run",
        None,
    )
    assert settled.decision.reason == (
        "Stage 'p/s': parameter 'data' has an annotation nested too deep"
    )
    deep_input_support.assert_no_generic_report(settled.decision.reason)
    assert "never-echo-this-secret" not in settled.decision.reason


def test_load_params_yaml_deep_file_under_safeloader_refuses_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "params.yaml"
    path.write_text("".join("  " * index + "x:\n" for index in range(550)))
    before = path.read_bytes()
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    with pytest.raises(exceptions.ParamsError) as caught:
        parameters.load_params_yaml(_pipeline(tmp_path), path, foresee=None)
    assert str(caught.value) == f"Failed to parse {path}: YAML is nested too deep"
    deep_input_support.assert_no_generic_report(str(caught.value))
    assert path.read_bytes() == before


def test_load_params_yaml_stack_safe_safeloader_keeps_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    depth = (sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 40) // 2
    path = tmp_path / "params.yaml"
    path.write_text(
        "unloaded/s:\n  data:\n"
        + "".join("  " * (index + 2) + "x:\n" for index in range(depth - 4))
    )
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    loaded = parameters.load_params_yaml(_pipeline(tmp_path), path, foresee=None)
    value = loaded["unloaded/s"]["data"]
    for _ in range(depth - 4):
        assert isinstance(value, dict)
        value = value["x"]
    assert value is None


def test_encode_params_deep_secret_refuses_by_stage_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIVOT_SECRET_KEY", _SECRET_KEY)
    params = _HelperSecretValueParams(token=pydantic.Secret(_helper_deep_value(10005)))
    with pytest.raises(exceptions.PipelineConfigError) as caught:
        parameters.get_effective_params(params, "p/s")
    assert str(caught.value) == "Secret parameter for stage 'p/s' is nested too deep to hash"
    deep_input_support.assert_no_generic_report(str(caught.value))
    assert "private-leaf" not in str(caught.value)


def test_secret_digest_library_boundary_keeps_digest() -> None:
    # CPython 3.13 Py_C_RECURSION_LIMIT=10000; base measured max=9983 under pytest (stack=32).
    depth = 10_000 - recursion_support._helper_stack_depth() - 20
    secret = pydantic.Secret(_helper_deep_value(depth, 1))
    digest = parameters._secret_digest(bytes.fromhex(_SECRET_KEY), secret)
    expected = _hmac_digest(_SECRET_KEY, ("[" * depth + "1" + "]" * depth).encode())
    assert digest == expected


def test_encode_params_pydantic_boundary_keeps_values() -> None:
    params = _HelperDeepParams(data=_helper_deep_value(254, 1))
    encoded = parameters.get_effective_params(params, "p/s")
    value = encoded["data"]
    for _ in range(254):
        assert isinstance(value, list)
        value = value[0]
    assert value == 1


def test_merge_overrides_stack_safe_copy_keeps_value_and_input() -> None:
    depth = (sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 40) // 2
    value = _helper_deep_value(depth - 4, 1)
    params = _HelperDeepParams()
    changed = parameters.apply_overrides(params, "p/s", {"p/s": {"data": value}})
    assert params.data is None
    assert changed.data is not value
    copied = changed.data
    for _ in range(depth - 4):
        copied = copied[0]
    assert copied == 1


def test_merge_overrides_stack_safe_mapping_keeps_values() -> None:
    depth = (sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 40) // 3
    value: typing.Any = 1
    for _ in range(depth - 4):
        value = {"x": value}
    changed = parameters.apply_overrides(
        _HelperDeepParams(data=value), "p/s", {"p/s": {"data": value}}
    )
    copied = changed.data
    for _ in range(depth - 4):
        copied = copied["x"]
    assert copied == 1


class _HelperBadDumpParams(stage_def.StageParams):
    x: int = 1

    @pydantic.model_serializer
    def _fail(self) -> dict[str, int]:
        raise ValueError("custom serialization failure")


def test_encode_params_propagates_non_depth_value_error() -> None:
    with pytest.raises(ValueError, match="custom serialization failure"):
        parameters.get_effective_params(_HelperBadDumpParams(), "p/s")
    cycle = list[typing.Any]()
    cycle.append(cycle)
    with pytest.raises(ValueError, match="id repeated"):
        parameters.get_effective_params(_HelperDeepParams(data=cycle), "p/s")


class _HelperTwoFieldDeepParams(stage_def.StageParams):
    data: typing.Any = None
    other: int = 0


def test_merge_overrides_preserves_cyclic_deepcopy_memo() -> None:
    cycle = list[typing.Any]()
    cycle.append(cycle)
    changed = parameters.apply_overrides(
        _HelperTwoFieldDeepParams(data=cycle), "p/s", {"p/s": {"other": 2}}
    )
    assert changed.other == 2
    assert changed.data[0] is changed.data
