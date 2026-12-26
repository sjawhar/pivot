"""Every prediction surface decides each stage as its run does (``_prediction``,
``assert_agree``).

The tests of ``_FIXED`` run their fixed cases in the normal test job, which between them reach
each fault, read site and mode the cases of the full grid (``_FULL``) reach; a fixed case of
``_PARTS`` reads a part of the surfaces. Each test of a row that the check c-tests names
(``_C_TESTS_ROWS``: a row of the spec's Design table, or of its Decision on a third-party import
finder, ``_FINDER_TESTS``) reads every surface in the normal test job, and the fixed cases of the
other tests read every surface between them. One test holds several Design rows, a case each, all
reading the one prediction and run of the ``variants`` project (``_Seeds.variants``).
``PIVOT_DIFFERENTIAL_SEEDS=N`` runs, beside the fixed cases, cases 0 to N-1 of the full grid on
every surface, and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a range that is empty or
reaches past the grid fails ``test_skip_decision_fixed_cases_cover_every_fault_site_and_mode``.
"""

from __future__ import annotations

import base64
import contextlib
import errno
import functools
import http.client
import http.server
import importlib.util
import inspect
import itertools
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple, TypedDict, cast, override

import anyio
import pydantic
import pytest
import yaml

import pivot
from pivot import (
    api,
    compose,
    decision_inputs,
    discovery,
    explain,
    parameters,
    run_history,
    skip,
    stage_def,
    types,
)
from pivot.engine import agent_rpc, engine, sinks, sources
from pivot.remote import keys
from pivot.storage import cache, disk, listing, lock, naming, state
from tests import buckets, editable_finders, helpers
from tests.cli import keep_going_agreement
from tests.cli import test_cli_params as params_tests
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_remote_run_cache as restores

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
    from types import ModuleType

    from _pytest.mark import ParameterSet


class Seen(NamedTuple):
    outcome: str
    run_key: str | None
    waits_on: list[str]


class _Ran(dict[str, Seen]):
    """The run of ``proc``: each stage it decides, by the outcome and run key its completion
    carries. A mapped stage of ``refused``, whose expansion the run refuses, fails with no outcome
    or run key of its own: it cannot run. Any other completion without them raises."""

    stderr: str
    events: list[dict[str, Any]]
    returncode: int

    def __init__(
        self, proc: subprocess.CompletedProcess[str], refused: Collection[str] = ()
    ) -> None:
        events = helpers.jsonl_events(proc.stdout)
        super().__init__(
            {
                event["stage"]: _refused_expansion(event)
                if event["stage"] in refused
                else _seen(event, [])
                for event in events
                # A stage the run blocks behind a failure is never decided: it has no outcome
                if event["type"] == "stage_complete" and event["status"] != "blocked"
            }
        )
        self.stderr = proc.stderr
        self.events = events
        self.returncode = proc.returncode


def _refused_expansion(event: dict[str, Any]) -> Seen:
    """The completion ``event`` of a mapped stage whose expansion the run refuses: a failure with
    no outcome or run key."""
    assert (event["status"], "outcome" in event, "run_key" in event) == ("failed", False, False)
    return Seen("cannot_run", None, [])


class _Predicted(dict[str, dict[str, Seen]]):
    root: pathlib.Path
    commands: dict[str, subprocess.CompletedProcess[str]]
    api_rows: list[dict[str, Any]]
    rows: dict[str, dict[str, dict[str, Any]]]
    before_run: pathlib.Path | None
    leave_out_ran: _Ran | None

    def __init__(self, root: pathlib.Path) -> None:
        super().__init__()
        self.root = root
        self.commands = {}
        self.api_rows = []
        self.rows = {}
        self.before_run = None
        self.leave_out_ran = None


class _Params(stage_def.StageParams):
    value: str = "a"


class _DeepParams(stage_def.StageParams):
    data: Any = None


def _helper_value(params: _Params) -> str:
    return params.value


def _helper_deep(params: _DeepParams) -> str:
    return str(params.data)


def _helper_read(raw: str) -> str:
    return raw.upper()


def _helper_tail(raw: str) -> str:
    return raw + "!"


def _helper_last(raw: str) -> str:
    return raw + "?"


def _helper_unsafe(params: _Params) -> str:
    return params.value + _UNSAFE[0]


_UNSAFE = ["!"]


def _helper_metric(params: _Params) -> Annotated[str, compose.metric]:
    return params.value


def _helper_grow(raw: str, previous: str) -> Annotated[str, compose.incremental]:
    return previous + raw


def _helper_plan(params: _Params) -> Annotated[dict[str, str], compose.directory]:
    return {f"{name}.txt": name for name in params.value.split()}


def _helper_names(params: _Params) -> Annotated[dict[str, str], compose.directory]:
    return {f"{name}.txt": name for name in params.value.split()}


def _helper_pack(raw: str) -> Annotated[dict[str, str], compose.directory]:
    return {"entry.txt": raw}


def _helper_use(raw: str, seen: str) -> str:
    return raw + seen


def _helper_mid(raw: dict[str, str]) -> Annotated[dict[str, str], compose.directory]:
    return dict(raw)


def _helper_wrap(raw: dict[str, str]) -> Annotated[dict[str, str], compose.directory]:
    return dict(raw)


def _helper_pack_shared(raw: str, shared: str) -> Annotated[dict[str, str], compose.directory]:
    return {"entry.txt": raw + shared}


def _helper_collect(raw: str, parts: list[dict[str, str]]) -> str:
    return raw + "".join(text for part in parts for text in part.values())


# The file of test/pack@x that each instance of test/use reads, as an input of its own and no
# stage's output
_REMOVABLE = "data/test/pack@x/entry.txt"

# Each pipeline like ``removable`` (``_project``), with the file each instance of test/use reads
# in it: that of test/pack@x, or in ``removable_wrap`` that of test/wrap@x
_REMOVABLE_READS = {
    "removable": _REMOVABLE,
    "removable_mid": _REMOVABLE,
    "removable_wrap": "data/test/wrap@x/entry.txt",
    "removable_shared": _REMOVABLE,
    "removable_collect": _REMOVABLE,
}


def _helper_hash_read(pin: str) -> str:
    return pivot.read_by_hash(pin.strip()).read_text()


class _Pair(TypedDict):
    left: str
    right: str


_PAIR_CODE = "class _Pair(TypedDict):\n    left: str\n    right: str\n"


def _helper_pair(params: _Params) -> _Pair:
    return {"left": params.value, "right": params.value + "!"}


# Past pydantic's serialization depth: the decision refuses the params
_TOO_DEEP_TO_SERIALIZE = 255
# The deepest param the decision encodes
_DEEPEST = _TOO_DEEP_TO_SERIALIZE - 1
# Past the C JSON encoder's depth: the lock comparison cannot encode a locked value this deep
_TOO_DEEP_TO_COMPARE = 10_005
_DEEP_PARAMS_CODE = """\
class _DeepParams(stage_def.StageParams):
    data: Any = None


def _nested(depth, leaf="private-leaf"):
    value = leaf
    for _ in range(depth):
        value = [value]
    return value
"""


def _home(root: pathlib.Path) -> pathlib.Path:
    home = root.parent / "home"
    home.mkdir(exist_ok=True)
    return home


def _cli(root: pathlib.Path, *args: str) -> subprocess.CompletedProcess[str]:
    return helpers.run_pivot(root, _home(root), *args)


def _seed(root: pathlib.Path, *args: str) -> dict[str, str]:
    """`pivot repro` with ``args``, which must exit 0: the run key each stage it reports."""
    ran = _cli(root, "repro", "--jsonl", *args)
    helpers.ok(ran)
    return helpers.run_keys(ran.stdout)


def _project(
    tmp_path: pathlib.Path, pipeline: str = "value", *, beside: bool = False
) -> pathlib.Path:
    """With ``beside`` (the ``input`` and ``incremental`` pipelines alone), test/first, a stage
    independent of the pipeline's own, registered before it."""
    root, _ = helpers.git_project(tmp_path)
    params = 'class _Params(stage_def.StageParams):\n    value: str = "a"\n'
    assert not beside or pipeline in ("input", "incremental")
    first: list[Callable[..., str]] = [_helper_value] if beside else []
    first_code = params if beside else ""
    if pipeline == "chain":
        helpers.create_pipeline_py(
            [_helper_value, _helper_read, _helper_tail],
            path=root,
            names={"_helper_value": "a", "_helper_read": "b", "_helper_tail": "c"},
            extra_code=params,
            args={"b": {"raw": "a_out"}, "c": {"raw": "b_out"}},
        )
    elif pipeline == "input":
        helpers.create_pipeline_py(
            [*first, _helper_read],
            path=root,
            names={"_helper_value": "first", "_helper_read": "read"},
            extra_code=first_code,
            args={
                "read": {"raw": "pipeline.input('data/raw/input.txt', path='data/raw/input.txt')"}
            },
        )
        (root / "data/raw").mkdir(parents=True, exist_ok=True)
        (root / "data/raw/input.txt").write_text("a")
    elif pipeline == "pair":
        helpers.create_pipeline_py(
            [_helper_pair],
            path=root,
            names={"_helper_pair": "value"},
            extra_code=params + _PAIR_CODE,
        )
    elif pipeline == "commit":
        helpers.create_pipeline_py(
            [_helper_value, _helper_metric],
            path=root,
            names={"_helper_value": "value", "_helper_metric": "metric"},
            extra_code=params,
        )
    elif pipeline == "metric":
        helpers.create_pipeline_py(
            [_helper_metric],
            path=root,
            names={"_helper_metric": "value"},
            extra_code=params,
        )
    elif pipeline == "incremental":
        helpers.create_pipeline_py(
            [*first, _helper_grow],
            path=root,
            names={"_helper_value": "first", "_helper_grow": "grow"},
            extra_code=first_code,
            args={
                "grow": {"raw": "pipeline.input('input.txt')", "previous": "pipeline.previous()"}
            },
        )
        (root / "data/raw").mkdir(parents=True, exist_ok=True)
        (root / "data/raw/input.txt").write_text("a")
    elif pipeline == "mapped":
        helpers.create_pipeline_py(
            [_helper_plan, _helper_read],
            path=root,
            names={"_helper_plan": "plan", "_helper_read": "read"},
            extra_code=params,
            args={"read": {"raw": "pipeline.map(plan_out)"}},
        )
        _params(root, {"test/plan": {"value": "a b"}})
    elif pipeline in _REMOVABLE_READS:
        # test/pack is mapped over test/plan's files and test/use over test/names'; the run and
        # every prediction reach test/pack before test/use, and test/use's instances after both.
        # ``removable_mid`` maps test/pack over the files of test/mid, a stage that copies
        # test/plan's; ``removable_wrap`` maps test/wrap over the instances of test/pack;
        # ``removable_shared`` gives each instance of test/pack the output of test/xs too;
        # ``removable_collect`` maps test/collect over test/plan's files, each instance reading
        # its file and test/pack's instance of its key
        mid = [_helper_mid] if pipeline == "removable_mid" else []
        wrap = [_helper_wrap] if pipeline == "removable_wrap" else []
        collect = [_helper_collect] if pipeline == "removable_collect" else []
        shared_input = pipeline == "removable_shared"
        pack = _helper_pack_shared if shared_input else _helper_pack
        xs = [_helper_value] if shared_input else []
        helpers.create_pipeline_py(
            [_helper_plan, *mid, *xs, pack, *wrap, *collect, _helper_names, _helper_use],
            path=root,
            names={
                "_helper_plan": "plan",
                "_helper_mid": "mid",
                "_helper_value": "xs",
                "_helper_pack": "pack",
                "_helper_pack_shared": "pack",
                "_helper_wrap": "wrap",
                "_helper_collect": "collect",
                "_helper_names": "names",
                "_helper_use": "use",
            },
            extra_code=params,
            args={
                "mid": {"raw": "plan_out"},
                "pack": {
                    "raw": "pipeline.map(mid_out)" if mid else "pipeline.map(plan_out)",
                    "shared": "xs_out",
                },
                "wrap": {"raw": "pack_out"},
                "collect": {"raw": "pipeline.map(plan_out)", "parts": "[pack_out]"},
                "use": {
                    "raw": "pipeline.map(names_out)",
                    "seen": f"pipeline.input('seen', path='{_REMOVABLE_READS[pipeline]}')",
                },
            },
        )
        _params(root, {"test/plan": {"value": "a b x"}, "test/names": {"value": "k"}})
        # With more workers a run can settle test/use's instances before test/pack expands
        _configure(root, {"core.max_workers": 1})
    elif pipeline == "hash":
        helpers.create_pipeline_py(
            [_helper_hash_read],
            path=root,
            extra_imports="import pivot",
            names={"_helper_hash_read": "read"},
            args={"read": {"pin": "pipeline.input('pin.txt')"}},
        )
        (root / "data/raw").mkdir(parents=True, exist_ok=True)
    elif pipeline == "unsafe":
        helpers.create_pipeline_py(
            [_helper_unsafe],
            path=root,
            names={"_helper_unsafe": "value"},
            extra_code=params + '\n_UNSAFE = ["!"]\n',
        )
        _configure(root, {"core.unsafe_fingerprinting": True})
    elif pipeline in ("deep", "deepest"):
        value = (
            f"_nested({_TOO_DEEP_TO_SERIALIZE})"
            if pipeline == "deep"
            else f"_nested({_DEEPEST}, 'a')"
        )
        helpers.create_pipeline_py(
            [_helper_deep],
            path=root,
            extra_imports="from typing import Any",
            names={"_helper_deep": "value"},
            extra_code=_DEEP_PARAMS_CODE,
            args={"value": {"params": f"_DeepParams(data={value})"}},
        )
    else:
        assert pipeline == "value"
        helpers.create_pipeline_py(
            [_helper_value],
            path=root,
            names={"_helper_value": "value"},
            extra_code=params,
        )
    return root


def _params(root: pathlib.Path, values: dict[str, dict[str, object]]) -> None:
    (root / "params.yaml").write_text(yaml.safe_dump(values))


def _configure(root: pathlib.Path, values: Mapping[str, object]) -> None:
    """Set each dotted key of ``values`` in the project config of ``root`` to its value, typed
    as `pivot config set` stores it."""
    path = root / ".pivot" / "config.yaml"
    document: dict[str, Any] = (yaml.safe_load(path.read_text()) if path.exists() else None) or {}
    for key, value in values.items():
        *sections, name = key.split(".")
        nested = document
        for section in sections:
            nested = nested.setdefault(section, {})
        nested[name] = value
    path.write_text(yaml.safe_dump(document))


def _seed_project(base: pathlib.Path, name: str, *, seeded: bool, beside: bool) -> dict[str, Any]:
    """The project ``name`` names, built under ``base``: ``_commit_project``'s for ``commit``,
    else ``_project``'s pipeline of that name (with ``beside``), run once (``_seed``) where
    ``seeded``, each pipeline like ``removable`` after a run in leave-out mode; recorded as its
    root, relative to ``base``, and the run key of each stage that run reported (none for
    ``commit``, nor for a project not seeded)."""
    base.mkdir()
    if name == "commit":
        return {"root": str(_commit_project(base).relative_to(base)), "run_keys": {}}
    root = _project(base, name, beside=beside)
    if seeded and name in _REMOVABLE_READS:
        # A run refuses to start without the file of an instance that test/use reads as an
        # input; one in leave-out mode leaves test/use out and runs the mapped stages
        _seed(root, "--all", "--keep-going")
    return {"root": str(root.relative_to(base)), "run_keys": _seed(root) if seeded else {}}


# The params value of each variant of test/value and test/metric in the ``variants`` project, by
# stage: each output holds bytes of its own, so no two share a cache object
_VARIANT_VALUES = {
    "test/value@skip": "skip",
    "test/value@edited": "edited",
    "test/value@missing": "missing",
    "test/value@lost": "lost",
    "test/value@row": "row",
    "test/value@rerun": "rerun",
    "test/metric@changed": "metric-changed",
    "test/metric@missing": "metric-missing",
    "test/metric@cached": "metric-cached",
}

# What every surface and the run decide for each variant of the ``variants`` project, by stage
_VARIANT_OUTCOMES = {
    "test/value@skip": "skip",
    "test/value@edited": "restore",
    "test/value@missing": "restore",
    "test/value@lost": "run",
    "test/value@row": "run_cache",
    "test/value@rerun": "run",
    "test/metric@changed": "run",
    "test/metric@missing": "run",
    "test/metric@cached": "run",
}

# The options of each prediction the ``variants`` project records
_VARIANT_EXTRAS: tuple[tuple[str, ...], ...] = ((), ("--allow-missing",))


def _variants_project(base: pathlib.Path) -> dict[str, Any]:
    """The ``variants`` project, built under ``base``: each variant of ``_VARIANT_VALUES``,
    independent of the others, run once; test/value@row run again at other params, then given
    its own back, so its local row restores it; then test/value@skip left as it is, the output
    of test/value@edited edited by hand and that of test/value@missing deleted (the cache holds
    both), that of test/value@lost gone from the disk and the cache, a rerun mark in the lock of
    test/value@rerun, the metric output of test/metric@changed edited by hand and those of
    test/metric@missing and test/metric@cached deleted, where an unrelated tracked file,
    copy.json, caches the bytes of the last. Its prediction on every surface (``_prediction``)
    with the options of each of ``_VARIANT_EXTRAS``, then its run. Recorded as its root, relative
    to ``base``, the run key of each stage the first run reported, each prediction
    (``_prediction_record``), by its options joined with spaces, the run (``_ran_record``) and
    the text of each output of test/value after the run."""
    base.mkdir()
    root = _project(base, "commit")
    path = root / "pipeline.py"
    code = path.read_text()
    for name in ("value", "metric"):
        call = f"    {name}_out = {name}(params=_Params())"
        assert call in code
        variants = [
            stage.rpartition("@")[2]
            for stage in _VARIANT_VALUES
            if stage.startswith(f"test/{name}@")
        ]
        blocks = [
            f'    with pipeline.variant("{variant}"):\n        {name}(params=_Params())'
            for variant in variants
        ]
        code = code.replace(call, "\n".join(blocks))
    path.write_text(code)
    values: dict[str, dict[str, object]] = {
        stage: {"value": value} for stage, value in _VARIANT_VALUES.items()
    }
    _params(root, values)
    run_keys = _seed(root)
    _params(root, {**values, "test/value@row": {"value": "row-b"}})
    _seed(root)
    _params(root, values)
    for stage in ("test/value@edited", "test/value@missing"):
        (root / f"data/{stage}.txt").unlink()
    _helper_other_bytes(root / "data/test/value@edited.txt")
    _lost_output(root, "test/value@lost")
    marked = lock.StageLock("test/value@rerun", root / ".pivot" / "stages").path
    body = yaml.safe_load(marked.read_text())
    body["code_manifest"][f"{skip.UNCOVERED_IMPORT_KEY_PREFIX}pipeline"] = "1"
    marked.write_text(yaml.safe_dump(body))
    with _loaded(root) as pipeline:
        metrics = {
            stage: helpers.get_output_path(stage, pipeline=pipeline)
            for stage in _VARIANT_VALUES
            if stage.startswith("test/metric@")
        }
    (root / "copy.json").write_bytes(metrics["test/metric@cached"].read_bytes())
    helpers.ok(_cli(root, "track", "copy.json"))
    for output in metrics.values():
        output.unlink()
    _helper_other_bytes(metrics["test/metric@changed"])
    predictions = {extra: _prediction(root, extra=extra) for extra in _VARIANT_EXTRAS}
    ran = _run(root)
    return {
        "root": str(root.relative_to(base)),
        "run_keys": run_keys,
        "predictions": {
            " ".join(extra): _prediction_record(predicted)
            for extra, predicted in predictions.items()
        },
        "ran": _ran_record(ran),
        "outputs": {
            stage: (root / f"data/{stage}.txt").read_text()
            for stage in _VARIANT_VALUES
            if stage.startswith("test/value@")
        },
    }


class _Variants(NamedTuple):
    """The ``variants`` project as ``_variants_project`` recorded it: its root, the run key of
    each stage its first run reported, its prediction with the options of each of
    ``_VARIANT_EXTRAS``, by those options, the run after them, and the text of each output of
    test/value after that run, by stage."""

    root: pathlib.Path
    run_keys: dict[str, str]
    predictions: dict[tuple[str, ...], _Predicted]
    ran: _Ran
    outputs: dict[str, str]


def _process_record(proc: subprocess.CompletedProcess[str]) -> list[object]:
    return [proc.returncode, proc.stdout, proc.stderr]


def _recorded_process(record: Sequence[Any]) -> subprocess.CompletedProcess[str]:
    returncode, stdout, stderr = record
    return subprocess.CompletedProcess[str]([], returncode, stdout, stderr)


def _ran_record(ran: dict[str, Seen]) -> list[object]:
    """``ran`` (``_Ran``) as JSON holds it (``_recorded_ran``)."""
    assert isinstance(ran, _Ran)
    stdout = "".join(json.dumps(event) + "\n" for event in ran.events)
    return _process_record(subprocess.CompletedProcess([], ran.returncode, stdout, ran.stderr))


def _recorded_ran(record: Sequence[Any]) -> _Ran:
    return _Ran(_recorded_process(record))


def _prediction_record(predicted: dict[str, dict[str, Seen]]) -> dict[str, Any]:
    """``predicted`` (``_prediction``), which names no stage that waits, as JSON holds it
    (``_recorded_prediction``)."""
    assert isinstance(predicted, _Predicted)
    assert predicted.before_run is None
    return {
        "surfaces": dict(predicted),
        "rows": predicted.rows,
        "api_rows": predicted.api_rows,
        "commands": {
            surface: _process_record(proc) for surface, proc in predicted.commands.items()
        },
        "leave_out_ran": None
        if predicted.leave_out_ran is None
        else _ran_record(predicted.leave_out_ran),
    }


def _recorded_prediction(root: pathlib.Path, record: Mapping[str, Any]) -> _Predicted:
    """The prediction of the project at ``root`` that ``record`` (``_prediction_record``)
    holds."""
    predicted = _Predicted(root)
    for surface, rows in record["surfaces"].items():
        predicted[surface] = {stage: Seen(*seen) for stage, seen in rows.items()}
    predicted.rows = record["rows"]
    predicted.api_rows = record["api_rows"]
    predicted.commands = {
        surface: _recorded_process(proc) for surface, proc in record["commands"].items()
    }
    if record["leave_out_ran"] is not None:
        predicted.leave_out_ran = _recorded_ran(record["leave_out_ran"])
    return predicted


class _Seeds:
    """The projects tests start from: each built once in ``base`` (``_seed_project``), the
    first time a test asks for it, for every xdist worker that shares ``base``
    (``helpers.built_once``), and copied for each test; the prediction of a seeded project,
    held to its run, made once for those workers (``agreed``); and the ``variants`` project,
    predicted and run once for them (``variants``)."""

    _base: pathlib.Path
    _seeded: dict[tuple[str, bool, bool], tuple[pathlib.Path, dict[str, str]]]

    def __init__(self, base: pathlib.Path) -> None:
        self._base = base
        self._seeded = dict[tuple[str, bool, bool], tuple[pathlib.Path, dict[str, str]]]()

    def copy(
        self,
        directory: pathlib.Path,
        name: str = "value",
        *,
        seeded: bool = True,
        beside: bool = False,
    ) -> tuple[pathlib.Path, dict[str, str]]:
        """A copy, made as ``directory``'s project, of the project ``name``, ``seeded`` and
        ``beside`` name (``_seed_project``), and the run key of each stage its seed reported."""
        key = (name, seeded, beside)
        if key not in self._seeded:
            built = self._base / "-".join([name, *(["seeded"] * seeded), *(["beside"] * beside)])
            record = helpers.built_once(
                built,
                functools.partial(_seed_project, name=name, seeded=seeded, beside=beside),
            )
            self._seeded[key] = (built / record["root"], record["run_keys"])
        source, run_keys = self._seeded[key]
        directory.mkdir(parents=True, exist_ok=True)
        root = directory / source.name
        shutil.copytree(source, root, symlinks=True)
        return root, dict(run_keys)

    def agreed(self, name: str) -> _Predicted:
        """Every surface's prediction (``_prediction``) of the seeded project ``name`` names,
        made once (``helpers.built_once``), the first time a test asks for it, on a copy of its
        own, and held to the run of a copy of that copy (``_compare_copy``)."""
        record = helpers.built_once(
            self._base / f"agreed-{name}", functools.partial(self._agree, name=name)
        )
        return _recorded_prediction(pathlib.Path(record["root"]), record["predicted"])

    def _agree(self, built: pathlib.Path, name: str) -> dict[str, Any]:
        del built
        # Each attempt copies into a directory of its own: after one that failed, the next
        # test that asks meets that failure again, not the copy it left
        attempt = pathlib.Path(tempfile.mkdtemp(dir=self._base, prefix=f"agreed-{name}-"))
        root, _ = self.copy(attempt, name)
        predicted = _prediction(root)
        _compare_copy(predicted)
        return {"root": str(root), "predicted": _prediction_record(predicted)}

    def variants(self) -> _Variants:
        """The ``variants`` project (``_variants_project``), built, predicted and run once
        (``helpers.built_once``), the first time a test asks for it."""
        built = self._base / "shared-variants"
        record = helpers.built_once(built, _variants_project)
        root = built / record["root"]
        return _Variants(
            root,
            record["run_keys"],
            {
                tuple(options.split()): _recorded_prediction(root, predicted)
                for options, predicted in record["predictions"].items()
            },
            _recorded_ran(record["ran"]),
            record["outputs"],
        )


@pytest.fixture(scope="module")
def seeds(tmp_path_factory: pytest.TempPathFactory) -> _Seeds:
    return _Seeds(helpers.shared_directory(tmp_path_factory, "skip-decision-seeds"))


def _waits(reason: str) -> list[str]:
    ordinary = re.fullmatch(r"Upstream stale \(([^)]+)\)", reason)
    if ordinary is not None:
        return ordinary[1].split(", ")
    # A mapped stage that waits names each stage and mapped stage it waits on
    return re.findall(
        r"(?:^Not yet expanded: |; )(?:waits for|mapped over the instances of) '([^']+)'", reason
    )


def _seen(row: dict[str, Any], waits_on: list[str] | None = None) -> Seen:
    return Seen(
        row["outcome"], row["run_key"], _waits(row["reason"]) if waits_on is None else waits_on
    )


@contextlib.contextmanager
def _loaded(root: pathlib.Path) -> Iterator[api.PipelineLike]:
    with pytest.MonkeyPatch.context() as patch, api.project_scope(root):
        patch.chdir(root)
        patch.syspath_prepend(str(root))
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None
        yield pipeline


def _api_rows(
    root: pathlib.Path,
    targets: Sequence[str] = (),
    *,
    run_mode: bool = False,
    force: bool = False,
) -> list[dict[str, Any]]:
    with _loaded(root) as pipeline:
        decide = cast("Callable[..., list[dict[str, Any]]]", api.stage_decisions)
        return decide(pipeline, list(targets) or None, single_stage=run_mode, force=force)


async def _rpc_rows(pipeline: api.PipelineLike, api_stages: list[str]) -> dict[str, dict[str, Any]]:
    """What a client of the engine's RPC is told: the ``explain`` of each stage, mapped stage
    and instance the ``stages`` query lists, and of each stage ``api_stages`` names, the
    instances of a mapped stage included. A mapped stage the engine explains as expanded (a
    summary with no outcome) stands for its instances: the summary counts those
    ``api_stages`` names."""
    async with engine.Engine(pipeline=pipeline) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        listed = cast("dict[str, Any]", cast("object", await handler.handle_query("stages")))
        templates = cast("dict[str, list[str]]", listed["templates"])
        names = [*listed["stages"], *templates, *itertools.chain(*templates.values()), *api_stages]
        rows = dict[str, dict[str, Any]]()
        for name in dict.fromkeys(names):
            row = cast(
                "dict[str, Any]",
                cast("object", await handler.handle_query("explain", {"stage": name})),
            )
            if "outcome" in row:
                rows[name] = row
                continue
            assert name in templates, row
            instances = [
                stage
                for stage in api_stages
                if stage.startswith(f"{name}@") and "/" not in stage[len(name) + 1 :]
            ]
            assert re.match(rf"Expanded into {len(instances)} stages?;", row["reason"]), (
                row,
                instances,
            )
        return rows


def _text_rows(text: str) -> dict[str, Seen]:
    rows = dict[str, Seen]()
    for block in re.split(r"(?:^|\n)Stage: ", text)[1:]:
        name, _, body = block.partition("\n")
        status = re.search(r"^  Status: (.+)$", body, re.MULTILINE)
        assert status is not None, block
        # An orphaned instance carries no decision, as on `status --json`
        if status[1] == "ORPHANED (WILL BE REMOVED)":
            continue
        key = re.search(r"^  Run key: ([0-9a-f]{64})$", body, re.MULTILINE)
        reason = re.search(r"^  Reason: (.+)$", body, re.MULTILINE)
        rows[name] = Seen(
            helpers.EXPLAINED_OUTCOMES[status[1]],
            key[1] if key else None,
            _waits(reason[1]) if reason else [],
        )
    return rows


def _assert_unshown(proc: subprocess.CompletedProcess[str], refusal: str) -> None:
    """An ``--explain`` surface that refuses to show a param change too deep to show exits 1
    with nothing on stdout and one error, which starts with ``refusal``: the stage and the key."""
    assert (proc.returncode, proc.stdout) == (1, ""), proc.stderr
    errors = [line for line in proc.stderr.splitlines() if line.startswith("Error: ")]
    assert len(errors) == 1, proc.stderr
    assert errors[0].startswith(f"Error: {refusal}"), proc.stderr


def _copy_file(source: str, destination: str) -> None:
    """Copy one file of a project, a named pipe as a new one (shutil refuses to read it), and a
    file this user cannot read as one with its bytes and its mode."""
    if pathlib.Path(source).is_fifo():
        os.mkfifo(destination)
        return
    mode = stat.S_IMODE(os.stat(source).st_mode)
    if os.access(source, os.R_OK):
        shutil.copy2(source, destination)
        return
    os.chmod(source, mode | stat.S_IRUSR)
    try:
        shutil.copy2(source, destination)
    finally:
        os.chmod(source, mode)
    os.chmod(destination, mode)


def _exits_as_it_fails(ran: _Ran) -> None:
    """A run exits 1 exactly when it fails a stage."""
    failed = any(
        event["type"] == "stage_complete" and event["status"] == "failed" for event in ran.events
    )
    assert ran.returncode == (1 if failed else 0), ran.stderr


def _assert_leave_out_refused(
    dry: subprocess.CompletedProcess[str], ran: _Ran, *, roots: Sequence[pathlib.Path]
) -> None:
    """The leave-out dry run ``dry`` refuses before it shows any stage, as its run ``ran``
    refuses before any stage starts: each exits 1 and ends with the same error (each copy's root,
    of ``roots``, read as one), and the run starts no stage."""
    assert (dry.returncode, dry.stdout) == (1, ""), dry.stdout + dry.stderr
    assert ran.returncode == 1, ran.stderr
    assert [event for event in ran.events if event["type"] == "stage_start"] == [], ran.events
    error = keep_going_agreement._error(dry.stderr, roots)
    assert error != "", dry.stderr
    assert keep_going_agreement._error(ran.stderr, roots) == error, (dry.stderr, ran.stderr)


def _assert_leave_out_agrees(
    predicted: _Predicted, ran: _Ran, unforeseen: Mapping[str, Seen]
) -> None:
    """The leave-out run ``ran`` holds each stage the leave-out dry run shows, a mapped stage
    that waits by the instances it expands into, and no stage the dry run leaves out. It gives
    each stage the outcome and run key the dry run names, or for a stage of ``unforeseen`` the
    ones named there, but a stage whose row waits: that row is the reference's (``_reference``),
    as on every surface (``assert_agree``, which replays it against this run too)."""
    rows = predicted["leave_out"]
    reference = _reference(predicted)
    completed = [event["stage"] for event in ran.events if event["type"] == "stage_complete"]
    assert {
        stage if stage in rows or "@" not in stage else stage.rpartition("@")[0]
        for stage in completed
    } == set(rows), (sorted(completed), sorted(rows))
    for name, seen in rows.items():
        if seen.outcome == "waits":
            assert seen == reference[name], name
            assert seen.run_key is None
            assert seen.waits_on != []
        else:
            assert (unforeseen[name] if name in unforeseen else seen) == ran.get(name), name
    _exits_as_it_fails(ran)


def _assert_dry_run_text(predicted: _Predicted, reference: Mapping[str, Seen], stdout: str) -> None:
    """The `--dry-run` text ``stdout`` shows each stage of ``reference`` with the words of its
    outcome. A mapped stage that waits shows as one the run would expand, or as one it blocks
    where the dry run's row names what it waits on (``cli.status.BLOCKED_ROW``); one whose
    expansion its steps refuse shows as one that would fail."""
    words = {
        "skip": "would skip",
        "restore": "would restore",
        "run_cache": "would restore",
        "run": "would run",
        "cannot_run": "would fail",
        "waits": "would wait",
    }
    listed = "|".join([*words.values(), "would expand", "would be blocked"])
    shown = dict(re.findall(rf"^  ([^:\n]+): ({listed}) \(", stdout, re.MULTILINE))
    for name, seen in reference.items():
        mapped = (
            seen.outcome == "waits"
            and "status" in predicted.rows
            and name in predicted.rows["status"]
            and predicted.rows["status"][name]["status"] == "not_expanded"
        )
        blocked = mapped and "waits_on" in predicted.rows["dry_run"][name]
        expected = (
            "would be blocked" if blocked else "would expand" if mapped else words[seen.outcome]
        )
        assert shown[name] == expected, (name, stdout)


_COMMAND_SURFACES = (
    "status",
    "status_explain",
    "explain_text",
    "dry_run",
    "dry_run_text",
    "leave_out",
)
"""The surfaces ``_prediction`` reads through a `pivot` command, by the name it gives each:
`status --json`, `status --explain --json`, `--explain`, `--dry-run --json`, `--dry-run`, and the
leave-out dry run, held to its own run."""

_SURFACES = ("api", "rpc", *_COMMAND_SURFACES)
"""Every surface ``_prediction`` reads: `stage_decisions` and the RPC's `explain`, in the test's
process, then each of ``_COMMAND_SURFACES``."""


def _reference(predicted: _Predicted) -> dict[str, Seen]:
    """The rows each surface of ``predicted`` must give a stage that waits, and whose stages
    that wait ``assert_agree`` replays: `stage_decisions`'s where ``predicted`` holds them, else
    those of `--dry-run --json`, else those of its first surface. Every surface names the same
    stages, and each stage that waits alike, so any one of them serves."""
    held = [surface for surface in ("api", "dry_run", *predicted) if surface in predicted]
    assert held, "no surface of the prediction gave rows"
    return predicted[held[0]]


def _prediction(
    root: pathlib.Path,
    *,
    targets: Sequence[str] = (),
    run_mode: bool = False,
    extra: tuple[str, ...] = (),
    unshown: str | None = None,
    refused: bool = False,
    unforeseen: Mapping[str, Seen] | None = None,
    refused_expansions: Collection[str] = (),
    surfaces: Collection[str] = _SURFACES,
) -> dict[str, dict[str, Seen]]:
    """The prediction of each surface of ``surfaces`` (of ``_SURFACES``, every one by default)
    that predicts the command: `stage_decisions` (``api``), the RPC (``rpc``) and each command
    surface. The RPC explains each stage `stage_decisions` names, and ``refused`` checks that
    `stage_decisions` names a stage that cannot run, so each reads `stage_decisions` where
    ``surfaces`` lack it, which then gives no prediction. `stage_decisions`, the RPC and
    `pivot status` take neither `--allow-missing` nor `--checkout-missing`, so none of them
    predicts a command with either; the RPC's `explain` takes no targets, so it predicts no
    command that names any. With ``unshown``, each ``--explain`` surface must refuse to show a
    change (``_assert_unshown``) and gives no prediction. With ``refused``, the run refuses
    before any stage starts (a missing dependency, a restart proof), so each command that
    predicts it refuses too and gives no prediction (``_assert_refused`` checks its words);
    without it, each must succeed. ``surfaces`` that hold the `--dry-run` text hold
    `status --json` and `--dry-run --json` too: the text shows a mapped stage that waits as one
    the run expands, or blocks where the dry run's row names what it waits on.

    The leave-out dry run of the command's targets is held to its own run, the leave-out run of
    those targets, on a fresh copy of the project: where the dry run refuses, which only a
    ``refused`` one may, that run refuses as it does (``_assert_leave_out_refused``); else that
    run agrees with each row the dry run shows (``_assert_leave_out_agrees``), but that it gives
    each stage of ``unforeseen`` the outcome and run key named there, which no prediction can
    foresee. That run refuses the expansion of each mapped stage of ``refused_expansions``
    (``_Ran``)."""
    predicted = _Predicted(root)
    allow_missing = "--allow-missing" in extra
    force = "--force" in extra
    tracked_options = allow_missing or "--checkout-missing" in extra
    reads_rpc = (
        "rpc" in surfaces and not targets and not run_mode and not force and not tracked_options
    )
    rpc = dict[str, dict[str, Any]]()
    if not tracked_options and ("api" in surfaces or reads_rpc or refused):
        with _loaded(root) as pipeline:
            decide = cast("Callable[..., list[dict[str, Any]]]", api.stage_decisions)
            api_rows = decide(pipeline, list(targets) or None, single_stage=run_mode, force=force)
        decided = {row["stage"]: _seen(row, row["waits_on"]) for row in api_rows}
        if "api" in surfaces:
            predicted.api_rows = api_rows
            predicted["api"] = decided
        # A run refuses before any stage starts over a stage that cannot run
        assert not refused or "cannot_run" in {seen.outcome for seen in decided.values()}
        if reads_rpc:
            # A client's own engine, on a pipeline it discovered, as `pivot` starts one
            with _loaded(root) as pipeline:
                rpc = anyio.run(_rpc_rows, pipeline, list(decided))
    if not run_mode and not force and not tracked_options:
        for surface, options in (("status", ()), ("status_explain", ("--explain",))):
            if surface not in surfaces:
                continue
            proc = _cli(root, "status", *targets, *options, "--json")
            predicted.commands[surface] = proc
            if options and unshown is not None:
                _assert_unshown(proc, unshown)
                continue
            helpers.ok(proc)
            rows = {
                row["name"]: row
                for row in json.loads(proc.stdout)["stages"]
                if row["status"] != "orphaned"
            }
            predicted.rows[surface] = rows
            predicted[surface] = {
                name: _seen(row, row["upstream_stale"] if row["status"] != "not_expanded" else None)
                for name, row in rows.items()
            }
        if reads_rpc:
            predicted.rows["rpc"] = rpc
            predicted["rpc"] = {name: _seen(row, row["waits_on"]) for name, row in rpc.items()}
    command = "run" if run_mode else "repro"
    for surface, options in (
        ("explain_text", ("--explain",)),
        ("dry_run", ("--dry-run", "--json")),
    ):
        if surface not in surfaces:
            continue
        proc = _cli(root, command, *targets, *options, *extra)
        predicted.commands[surface] = proc
        if options == ("--explain",) and unshown is not None:
            _assert_unshown(proc, unshown)
            continue
        if refused:
            assert (proc.returncode, proc.stdout) == (1, ""), proc.stdout + proc.stderr
            continue
        helpers.ok(proc)
        if surface == "explain_text":
            predicted[surface] = _text_rows(proc.stderr)
        else:
            rows = json.loads(proc.stdout)["stages"]
            predicted.rows[surface] = rows
            predicted[surface] = {name: _seen(row) for name, row in rows.items()}
    if not run_mode and not allow_missing and "leave_out" in surfaces:
        proc = _cli(root, "repro", *targets, "--all", "--keep-going", "--dry-run", "--json", *extra)
        predicted.commands["leave_out"] = proc
        with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
            copied = pathlib.Path(scratch) / "project"
            shutil.copytree(root, copied, symlinks=True, copy_function=_copy_file)
            ran = _Ran(
                _cli(copied, "repro", *targets, "--all", "--keep-going", "--json", *extra),
                refused_expansions,
            )
        if refused and proc.returncode != 0:
            _assert_leave_out_refused(proc, ran, roots=(root, copied))
        else:
            helpers.ok(proc)
            rows = json.loads(proc.stdout)["stages"]
            predicted.rows["leave_out"] = rows
            predicted["leave_out"] = {
                name: _seen(row, row["waits_on"] if "waits_on" in row else None)
                for name, row in rows.items()
            }
            predicted.leave_out_ran = ran
            _assert_leave_out_agrees(predicted, ran, unforeseen or {})
    if "dry_run_text" in surfaces:
        text = _cli(root, command, *targets, "--dry-run", *extra)
        predicted.commands["dry_run_text"] = text
        if refused:
            assert text.returncode == 1, text.stdout + text.stderr
        else:
            helpers.ok(text)
            _assert_dry_run_text(predicted, _reference(predicted), text.stdout)
    if any(seen.outcome == "waits" for rows in predicted.values() for seen in rows.values()):
        scratch = pathlib.Path(tempfile.mkdtemp(dir=root.parent))
        predicted.before_run = scratch / "project"
        shutil.copytree(root, predicted.before_run, symlinks=True, copy_function=_copy_file)
    return predicted


def _run(
    root: pathlib.Path,
    *,
    targets: Sequence[str] = (),
    run_mode: bool = False,
    extra: tuple[str, ...] = (),
    refused_expansions: Collection[str] = (),
) -> dict[str, Seen]:
    """The run of ``root`` (``_Ran``), which refuses the expansion of each mapped stage of
    ``refused_expansions``; it exits 1 exactly when it fails a stage."""
    command = "run" if run_mode else "repro"
    ran = _Ran(_cli(root, command, *targets, "--json", *extra), refused_expansions)
    _exits_as_it_fails(ran)
    return ran


def assert_agree(predicted: dict[str, dict[str, Seen]], ran: dict[str, Seen]) -> None:
    assert isinstance(predicted, _Predicted)
    reference = _reference(predicted)
    # The run reports each stage the predictions name; a mapped stage that waits, by the
    # instances it expands into
    assert {
        stage if stage in reference or "@" not in stage else stage.rpartition("@")[0]
        for stage in ran
    } == set(reference), (sorted(ran), sorted(reference))
    for surface, rows in predicted.items():
        assert set(rows) == set(reference), surface
        # Each surface names what its own run gives: the leave-out dry run, the leave-out run
        own = predicted.leave_out_ran if surface == "leave_out" else ran
        assert own is not None
        for name, seen in rows.items():
            if seen.outcome != "waits":
                assert seen == own[name], (surface, name)
                continue
            assert seen == reference[name], (surface, name)
            assert seen.run_key is None
            assert seen.waits_on != []
    # Replay from the state before the full run, then decide only with known upstream bytes. A
    # stage that waits on the stage replayed last alone replays on that replay's copy: its run,
    # exiting 0, left the copy as `pivot repro <that stage>` leaves the state before the run.
    with contextlib.ExitStack() as stack:
        last: tuple[str, pathlib.Path] | None = None
        for name, seen in reference.items():
            if seen.outcome != "waits":
                continue
            if last is not None and seen.waits_on == [last[0]]:
                copied = last[1]
            else:
                scratch = stack.enter_context(
                    tempfile.TemporaryDirectory(dir=predicted.root.parent)
                )
                copied = pathlib.Path(scratch) / "project"
                assert predicted.before_run is not None
                shutil.copytree(predicted.before_run, copied, symlinks=True)
                _seed(copied, *seen.waits_on)
            after = _api_rows(copied, [name])
            actual = _run(copied, targets=[name])
            assert isinstance(actual, _Ran)
            selected = [
                row for row in after if row["stage"] == name or row["stage"].startswith(f"{name}@")
            ]
            assert (
                {row["stage"] for row in selected}
                == {stage for stage in actual if stage == name or stage.startswith(f"{name}@")}
                == {stage for stage in ran if stage == name or stage.startswith(f"{name}@")}
            )
            assert selected != []
            for row in selected:
                assert _seen(row, row["waits_on"]) == actual[row["stage"]] == ran[row["stage"]]
                if predicted.leave_out_ran is not None:
                    assert actual[row["stage"]] == predicted.leave_out_ran[row["stage"]]
            last = (name, copied) if actual.returncode == 0 else None
    if predicted.before_run is not None:
        shutil.rmtree(predicted.before_run.parent)


def _compare_copy(predicted: dict[str, dict[str, Seen]]) -> None:
    assert isinstance(predicted, _Predicted)
    with tempfile.TemporaryDirectory(dir=predicted.root.parent) as scratch:
        copied = pathlib.Path(scratch) / "project"
        shutil.copytree(predicted.root, copied, symlinks=True)
        assert_agree(predicted, _run(copied))


def _outcome(predicted: dict[str, dict[str, Seen]], expected: dict[str, str]) -> None:
    for surface, rows in predicted.items():
        assert {name: seen.outcome for name, seen in rows.items()} == expected, surface


def _reason(predicted: dict[str, dict[str, Seen]], stage: str, reason: str) -> None:
    assert isinstance(predicted, _Predicted)
    for rows in predicted.rows.values():
        if stage in rows:
            assert rows[stage]["reason"] == reason
    for row in predicted.api_rows:
        if row["stage"] == stage:
            assert row["reason"] == reason


def _lost_output(root: pathlib.Path, stage: str) -> None:
    output = root / f"data/{stage}.txt"
    output.unlink()
    (record,) = shared._lock_data(root, stage)["output_hashes"].values()
    cache.get_cache_path(root / ".pivot/cache/files", record["hash"]).unlink()


def _drop_local_rows(root: pathlib.Path) -> None:
    """Delete every local run-cache row, as the coordinator deletes one a run cannot reuse."""
    with state.StateDB(root / ".pivot") as db:
        for name, _ in db.list_run_cache_rows():
            stage, _, input_hash = name.rpartition(":")
            db.apply_deferred_writes(
                stage, types.DeferredWrites(run_cache_delete_input_hashes=[input_hash])
            )
        assert db.list_run_cache_rows() == []


def _deep_lock_param(root: pathlib.Path, stage: str, key: str, depth: int) -> None:
    """Record param ``key`` in ``stage``'s lock as a list nested ``depth`` deep, built through
    anchors so the YAML stays flat."""
    path = root / f".pivot/stages/{stage}.lock"
    document = yaml.safe_load(path.read_text())
    del document["params"]
    anchors = "_a0: &a0 [1]\n" + "".join(f"_a{i}: &a{i} [*a{i - 1}]\n" for i in range(1, depth))
    path.write_text(anchors + yaml.safe_dump(document) + f"params:\n  {key}: *a{depth - 1}\n")


def _deepest_leaf(root: pathlib.Path, leaf: str) -> None:
    """Set the ``deepest`` pipeline's param in params.yaml to the same nesting with ``leaf`` at
    its innermost level, written in flow style so no YAML dumper walks it."""
    nested = "[" * _DEEPEST + json.dumps(leaf) + "]" * _DEEPEST
    (root / "params.yaml").write_text(f"test/value:\n  data: {nested}\n")


class _Case(NamedTuple):
    """A case of a test of ``_FIXED``: the test, the case's id, and each fault, read site and
    mode it reaches."""

    test: str
    id: str
    reaches: frozenset[str]


_KEEP_GOING = "mode: keep-going"
_PRODUCER_CANNOT_RUN = "fault: the producer cannot run"

# The tests of the rows of the spec's Decision on a third-party import finder: a module that an
# editable install's import finder alone maps
_FINDER_TESTS = (
    "test_a_module_setuptools_editable_finder_maps_is_found_as_its_run_finds_it",
    "test_a_held_module_setuptools_editable_finder_maps_is_placed_for_a_worker_as_its_run_does",
    "test_a_root_file_hiding_a_module_setuptools_editable_finder_maps_is_refused_as_its_run_does",
    "test_a_module_the_editables_finder_maps_is_found_as_its_run_finds_it",
    "test_a_setuptools_finder_table_pivot_does_not_read_is_asked_as_the_disk_stands",
)

# The test of each row the check c-tests names: each row of the Design table, one test holding
# rows 1 to 7 and 15, and each row of the Decision on a third-party import finder
# (``_FINDER_TESTS``). Each runs on every surface in the normal test job, with a fixed case
# outside ``_PARTS`` where it is a test of ``_FIXED``
_C_TESTS_ROWS = frozenset(
    {
        "test_a_variant_is_decided_on_every_surface_as_its_run_decides",
        "test_a_matching_lock_with_lost_output_does_not_restore_a_different_local_row",
        "test_params_a_b_a_with_an_output_the_cache_lacks_is_run",
        "test_a_remote_row_is_run_cache_from_the_remote",
        "test_a_remote_row_without_the_remote_tier_is_run",
        "test_a_remote_object_whose_bytes_fail_their_hash_is_the_one_difference",
        "test_a_remote_row_miss_is_run_and_named_once",
        "test_an_unreachable_remote_is_run_and_named_once",
        "test_force_is_run",
        "test_an_incremental_metric_or_unsafe_stage_with_no_matching_lock_reads_no_row",
        "test_a_missing_dependency_is_cannot_run_and_refused_before_any_stage",
        "test_dry_run_allow_missing_decides_a_missing_dependency_as_if_it_were_back",
        "test_an_unreadable_dependency_is_cannot_run",
        "test_params_that_do_not_validate_are_cannot_run",
        "test_a_restart_proof_is_cannot_run_and_refused_before_any_stage",
        "test_absent_objects_read_by_hash_are_run",
        "test_dry_run_allow_missing_with_absent_objects_read_by_hash_is_run",
        "test_read_objects_known_on_the_current_remote_are_skip",
        "test_a_chain_below_a_stage_that_runs_waits",
        "test_a_mapped_stage_whose_producer_is_not_current_waits",
        "test_a_mapped_stage_that_waits_names_each_producer_of_its_inputs_not_current",
        "test_a_mapped_stage_whose_producer_is_current_or_restored_from_a_row_is_expanded",
        "test_a_stage_reading_a_path_of_a_mapped_stage_the_run_never_expands_is_decided_as_it_runs",
        "test_a_mapped_stage_reading_a_stage_that_cannot_run_waits_and_removes_nothing",
        "test_a_mapped_stage_whose_expansion_its_steps_refuse_cannot_run",
        "test_pivot_run_after_an_upstream_output_edited_by_hand_is_run",
        "test_commit_with_no_stage_named_commits_what_the_decision_does_not_skip_or_restore",
        "test_commit_commits_a_stage_with_a_no_commit_record",
        "test_verify_passes_only_skip_and_restore",
        "test_verify_allow_missing_passes_outputs_only_on_the_remote",
        *_FINDER_TESTS,
    }
)

# The tests that read none of ``_prediction``'s surfaces, so take no part of them: one reads a
# prediction of its own (`pivot status --remote`), and the coverage test reads none
_NO_SURFACES = frozenset(
    {
        "test_status_remote_decides_on_the_remote_index_it_corrects",
        "test_skip_decision_fixed_cases_cover_every_fault_site_and_mode",
    }
)

# What each case of the full grid reaches, by test, in the order of the module, and by id
_REACHES: dict[str, dict[str, frozenset[str]]] = {
    "test_params_a_b_a_with_an_output_the_cache_lacks_is_run": {
        "local-only": frozenset({"fault: a local row names an object the cache lacks"}),
        "remote-also-holds-row": frozenset(
            {
                "fault: a local row names an object the cache lacks",
                "mode: the remote run cache asked, the remote holding the row and its objects",
            }
        ),
    },
    "test_a_locked_param_too_deep_to_compare_is_changed": {
        "local-row": frozenset(
            {"fault: a locked param too deep to compare", "site: the local row at the current key"}
        ),
        "no-row": frozenset(
            {"fault: a locked param too deep to compare", "site: the local row at the current key"}
        ),
    },
    "test_a_deepest_param_changed_only_at_its_innermost_level_runs_and_back_is_run_cache": {
        "a_b_a": frozenset({"fault: a param as deep as the decision encodes changed innermost"}),
    },
    # A kind of row miss (``run_cache.MissKind``) reaches the walk and the run through one of
    # three reads: the row's GET, the check of the body it brings, or the HEAD of the objects it
    # names. Kinds of one read differ only in how ``run_cache`` names the miss, which
    # tests/remote/test_remote_run_cache.py holds kind by kind.
    "test_a_remote_row_miss_is_run_and_named_once": {
        "unreadable": frozenset({"fault: a remote row whose body the restore refuses"}),
        "other_outputs": frozenset({"fault: a remote row whose body the restore refuses"}),
        "object_missing": frozenset({"fault: a remote row naming an object the remote lacks"}),
        "refused": frozenset({"fault: a remote row read the remote fails"}),
        "error": frozenset({"fault: a remote row read the remote fails"}),
    },
    # Each kind is one term of the expression by which ``skip.decide`` reads no row for a stage,
    # which tests/core/test_skip.py holds term by term
    "test_an_incremental_metric_or_unsafe_stage_with_no_matching_lock_reads_no_row": {
        "incremental": frozenset({"fault: a stage no row may restore, its lock not matching"}),
        "metric": frozenset({"fault: a stage no row may restore, its lock not matching"}),
        "unsafe": frozenset({"fault: a stage no row may restore, its lock not matching"}),
    },
    "test_an_unreadable_dependency_is_cannot_run": {
        "fifo": frozenset({"fault: a dependency that is a FIFO"}),
        "tracked_file_this_user_cannot_read": frozenset(
            {"fault: a tracked dependency this user cannot read"}
        ),
    },
    "test_params_too_deep_to_serialize_are_refused_before_any_write": {
        "nested_past_the_limit": frozenset({"fault: params too deep to serialize"}),
    },
    "test_absent_objects_read_by_hash_are_run": {
        "absent": frozenset({"fault: an object read by hash absent, indexed for no URL"}),
        "other_url": frozenset({"fault: an object read by hash absent, indexed for another URL"}),
    },
    "test_a_lock_that_cannot_be_read_fails_that_stage_alone": {
        "a_directory_at_the_lock": frozenset({"fault: a lock that cannot be read"}),
    },
    "test_a_mapped_stage_whose_producer_is_not_current_waits": {
        "params_changed": frozenset({"fault: the producer's params changed"}),
        "output_lost": frozenset(
            {"fault: the producer's directory output gone from disk and cache"}
        ),
        "output_lost_on_remote": frozenset(
            {
                "fault: the producer's directory output gone from disk and cache",
                "mode: a remote holding the producer's output and row",
            }
        ),
    },
    "test_a_mapped_stage_whose_producer_is_current_or_restored_from_a_row_is_expanded": {
        "current": frozenset({"site: an expansion over the listing of a producer that skips"}),
        "restore": frozenset({"site: an expansion over the listing of a producer that restores"}),
        "row": frozenset({"site: an expansion over the listing a producer's row restores"}),
    },
    "test_a_stage_reading_a_path_a_waiting_mapped_stage_may_remove_waits_on_it": {
        "producer_params_changed": frozenset(
            {"site: a reader of a file the expansion of a mapped stage that waits may remove"}
        ),
    },
    "test_a_stage_reading_a_path_an_expanded_mapped_stage_keeps_does_not_wait": {
        "producer_current": frozenset(
            {
                "site: an expansion over the listing of a producer that skips",
                "site: a later reader of a file of an instance the expansion keeps",
            }
        ),
    },
    "test_a_stage_reading_a_path_of_a_mapped_stage_the_run_never_expands_is_decided_as_it_runs": {
        "producer_cannot_run": frozenset({_PRODUCER_CANNOT_RUN, _KEEP_GOING}),
        "through_a_stage_that_waits": frozenset(
            {
                _PRODUCER_CANNOT_RUN,
                "site: a stage that waits between the producer and the mapped stage",
                _KEEP_GOING,
            }
        ),
        "through_a_mapped_stage_that_waits": frozenset(
            {
                _PRODUCER_CANNOT_RUN,
                "site: a mapped stage over the instances of a mapped stage that waits",
                _KEEP_GOING,
            }
        ),
        "producer_step_fails": frozenset(
            {"fault: the producer's restore fails after its decision", _KEEP_GOING}
        ),
        "producer_current": frozenset(
            {"site: a later reader of a file of an instance the expansion keeps", _KEEP_GOING}
        ),
    },
    "test_a_prediction_refuses_a_hidden_module_where_its_run_sends_that_reader_to_a_worker": {
        "json_py_in_the_project": frozenset(
            {"fault: a project file that hides a module the workers import", _KEEP_GOING}
        ),
    },
    "test_a_mapped_stage_reading_a_stage_that_cannot_run_waits_and_removes_nothing": {
        "shared_input_cannot_run": frozenset(
            {"fault: the producer of a mapped stage's shared input cannot run", _KEEP_GOING}
        ),
        "shared_input_current": frozenset(
            {"site: a removal the expansion over a shared input's producer makes", _KEEP_GOING}
        ),
    },
    "test_a_mapped_stage_that_waits_names_each_producer_of_its_inputs_not_current": {
        "producer_and_shared_input_not_current": frozenset(
            {"site: the waits_on of a mapped stage reading a shared input not current"}
        ),
        "mapped_over_a_mapped_stage_that_waits": frozenset(
            {"site: the waits_on of a mapped stage over a mapped stage's instances"}
        ),
        "mapped_over_a_mapped_stage_and_its_producer": frozenset(
            {"site: the waits_on of a mapped stage over a producer's files and its instances"}
        ),
    },
    "test_a_mapped_stage_whose_expansion_its_steps_refuse_cannot_run": {
        "a_key_that_cannot_name_a_stage": frozenset(
            {"fault: an expansion its steps refuse", _KEEP_GOING}
        ),
    },
    "test_a_matching_lock_with_lost_output_does_not_restore_a_different_local_row": {
        "cached-b-at-the-same-key": frozenset(
            {
                "fault: a matching lock loses its output while its local row restores other bytes",
                "mode: pivot run with a matching lock and lost output",
            }
        ),
    },
}

_FULL = tuple(
    _Case(test, case, reaches)
    for test, cases in _REACHES.items()
    for case, reaches in cases.items()
)

# The cases of each test the normal test job runs, by id
_FIXED: dict[str, frozenset[str]] = {
    "test_params_a_b_a_with_an_output_the_cache_lacks_is_run": frozenset({"remote-also-holds-row"}),
    "test_a_locked_param_too_deep_to_compare_is_changed": frozenset({"local-row"}),
    "test_a_deepest_param_changed_only_at_its_innermost_level_runs_and_back_is_run_cache": (
        frozenset({"a_b_a"})
    ),
    "test_a_remote_row_miss_is_run_and_named_once": frozenset(
        {"unreadable", "object_missing", "refused"}
    ),
    "test_an_incremental_metric_or_unsafe_stage_with_no_matching_lock_reads_no_row": frozenset(
        {"incremental"}
    ),
    "test_an_unreadable_dependency_is_cannot_run": frozenset(
        {"fifo", "tracked_file_this_user_cannot_read"}
    ),
    "test_params_too_deep_to_serialize_are_refused_before_any_write": frozenset(
        {"nested_past_the_limit"}
    ),
    "test_absent_objects_read_by_hash_are_run": frozenset({"other_url"}),
    "test_a_lock_that_cannot_be_read_fails_that_stage_alone": frozenset(
        {"a_directory_at_the_lock"}
    ),
    "test_a_mapped_stage_whose_producer_is_not_current_waits": frozenset(
        {"params_changed", "output_lost_on_remote"}
    ),
    "test_a_mapped_stage_whose_producer_is_current_or_restored_from_a_row_is_expanded": frozenset(
        {"restore", "row"}
    ),
    "test_a_stage_reading_a_path_a_waiting_mapped_stage_may_remove_waits_on_it": frozenset(
        {"producer_params_changed"}
    ),
    "test_a_stage_reading_a_path_an_expanded_mapped_stage_keeps_does_not_wait": frozenset(
        {"producer_current"}
    ),
    "test_a_stage_reading_a_path_of_a_mapped_stage_the_run_never_expands_is_decided_as_it_runs": (
        frozenset(
            {
                "producer_cannot_run",
                "through_a_stage_that_waits",
                "through_a_mapped_stage_that_waits",
                "producer_step_fails",
            }
        )
    ),
    "test_a_prediction_refuses_a_hidden_module_where_its_run_sends_that_reader_to_a_worker": (
        frozenset({"json_py_in_the_project"})
    ),
    "test_a_mapped_stage_reading_a_stage_that_cannot_run_waits_and_removes_nothing": frozenset(
        {"shared_input_cannot_run", "shared_input_current"}
    ),
    "test_a_mapped_stage_that_waits_names_each_producer_of_its_inputs_not_current": frozenset(
        {
            "producer_and_shared_input_not_current",
            "mapped_over_a_mapped_stage_that_waits",
            "mapped_over_a_mapped_stage_and_its_producer",
        }
    ),
    "test_a_mapped_stage_whose_expansion_its_steps_refuse_cannot_run": frozenset(
        {"a_key_that_cannot_name_a_stage"}
    ),
    "test_a_matching_lock_with_lost_output_does_not_restore_a_different_local_row": frozenset(
        {"cached-b-at-the-same-key"}
    ),
}

# The surfaces of ``_SURFACES`` each fixed case named here reads in the normal test job,
# by test and id; each other fixed case reads every one. A part holds each surface whose rows its
# test's own assertions read, and between them the fixed cases of the tests outside
# ``_C_TESTS_ROWS`` read every surface.
_PARTS: dict[str, dict[str, tuple[str, ...]]] = {
    "test_a_locked_param_too_deep_to_compare_is_changed": {
        "local-row": ("api", "status_explain", "explain_text"),
    },
    "test_a_deepest_param_changed_only_at_its_innermost_level_runs_and_back_is_run_cache": {
        "a_b_a": ("dry_run",),
    },
    "test_a_remote_row_miss_is_run_and_named_once": {
        "object_missing": ("api", "dry_run"),
        "refused": ("api", "status"),
    },
    "test_an_unreadable_dependency_is_cannot_run": {
        "tracked_file_this_user_cannot_read": ("status",),
    },
    "test_params_too_deep_to_serialize_are_refused_before_any_write": {
        "nested_past_the_limit": ("status",),
    },
    "test_a_lock_that_cannot_be_read_fails_that_stage_alone": {
        "a_directory_at_the_lock": ("rpc", "status"),
    },
    "test_a_mapped_stage_whose_producer_is_not_current_waits": {
        "output_lost_on_remote": ("status", "leave_out"),
    },
    "test_a_mapped_stage_whose_producer_is_current_or_restored_from_a_row_is_expanded": {
        "row": ("leave_out",),
    },
    "test_a_stage_reading_a_path_a_waiting_mapped_stage_may_remove_waits_on_it": {
        "producer_params_changed": ("api", "status", "dry_run", "dry_run_text", "leave_out"),
    },
    "test_a_stage_reading_a_path_an_expanded_mapped_stage_keeps_does_not_wait": {
        "producer_current": ("status",),
    },
    "test_a_prediction_refuses_a_hidden_module_where_its_run_sends_that_reader_to_a_worker": {
        "json_py_in_the_project": ("dry_run",),
    },
}


def _cases(test: str, params: Sequence[ParameterSet]) -> list[ParameterSet]:
    """The params of ``test``'s cases this run takes, of ``params``, which hold one for each case
    of ``test`` in ``_FULL``, in its order, by its id; each with the surfaces its case reads
    (``_prediction``) as its last value. The normal test job takes the fixed cases, each on its
    part of the surfaces (``_PARTS``) or on every surface; ``PIVOT_DIFFERENTIAL_SEEDS`` adds the
    cases of its range (``helpers.seeded_cases``), each on every surface."""
    assert [param.id for param in params] == [case.id for case in _FULL if case.test == test], test
    fixed = [case for case in _FULL if case.id in _FIXED[case.test]]
    named = {case.id for case in helpers.seeded_cases(_FULL, fixed) if case.test == test}
    ranged = {case.id for case in helpers.seeded_cases(_FULL, []) if case.test == test}
    parts = _PARTS[test] if test in _PARTS else {}
    return [
        pytest.param(
            *param.values,
            parts[str(param.id)] if param.id in parts and param.id not in ranged else _SURFACES,
            id=param.id,
            marks=param.marks,
        )
        for param in params
        if param.id in named
    ]


def _helper_other_bytes(output: pathlib.Path) -> None:
    output.write_text("other")


def _helper_no_remote(
    root: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configure no remote for the project at ``root``."""


def _helper_remote_holds_row(
    root: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Give the project at ``root`` a remote, with its run cache on, and push its rows and
    objects there."""
    remote = shared._remote_for(request, "s3")
    for name, value in remote.env.items():
        monkeypatch.setenv(name, value)
    _configure(root, {"remotes.origin": remote.url, "remote.run_cache": True})
    helpers.ok(_cli(root, "push", "--remote-run-cache"))


@pytest.mark.parametrize(
    ("arrange", "surfaces"),
    _cases(
        "test_params_a_b_a_with_an_output_the_cache_lacks_is_run",
        [
            pytest.param(_helper_no_remote, id="local-only"),
            pytest.param(_helper_remote_holds_row, id="remote-also-holds-row"),
        ],
    ),
)
def test_params_a_b_a_with_an_output_the_cache_lacks_is_run(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    arrange: Callable[[pathlib.Path, pytest.FixtureRequest, pytest.MonkeyPatch], None],
    surfaces: tuple[str, ...],
) -> None:
    """Params a, b, then a again: the local row of a names two outputs, and the cache lacks
    the object of one. No surface and no run restores from that row: the stage runs, at a's
    key. A remote that holds the row and both objects changes nothing, since only a key with
    no local row may read the remote."""
    root, run_keys = seeds.copy(tmp_path, "pair")
    key = run_keys["test/value"]
    arrange(root, request, monkeypatch)
    _params(root, {"test/value": {"value": "b"}})
    _seed(root)
    _params(root, {"test/value": {"value": "a"}})
    with state.StateDB(root / ".pivot", readonly=True) as db:
        (body,) = [
            body
            for name, body in db.list_run_cache_rows()
            if name == f"test/value:{run_history.local_run_cache_key(key)}"
        ]
    first, second = sorted(json.loads(body)["output_hashes"], key=lambda output: output["path"])
    assert cache.get_cache_path(root / ".pivot/cache/files", first["hash"]).exists()
    cache.get_cache_path(root / ".pivot/cache/files", second["hash"]).unlink()
    predicted = _prediction(root, surfaces=surfaces)
    _outcome(predicted, {"test/value": "run"})
    assert {rows["test/value"].run_key for rows in predicted.values()} == {key}
    assert_agree(predicted, _run(root))


def _helper_keep_local_rows(root: pathlib.Path) -> None:
    """Keep the local run-cache rows of the project at ``root``."""


@pytest.mark.parametrize(
    ("rows", "outcome", "reason", "surfaces"),
    _cases(
        "test_a_locked_param_too_deep_to_compare_is_changed",
        [
            pytest.param(_helper_keep_local_rows, "run_cache", "local run cache", id="local-row"),
            pytest.param(_drop_local_rows, "run", "Params changed", id="no-row"),
        ],
    ),
)
def test_a_locked_param_too_deep_to_compare_is_changed(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    rows: Callable[[pathlib.Path], None],
    outcome: str,
    reason: str,
    surfaces: tuple[str, ...],
) -> None:
    """A locked param nested past the C JSON encoder's depth cannot equal the current params, so
    the lock does not match: the seed's local row at the current key restores the stage, and with
    no row the stage runs. Each ``--explain`` surface refuses to show the change, naming the
    stage and the key. In each case `stage_decisions` decides a copy with no row: it runs the
    stage at the key, for changed params."""
    root, run_keys = seeds.copy(tmp_path)
    key = run_keys["test/value"]
    rows(root)
    _deep_lock_param(root, "test/value", "value", _TOO_DEEP_TO_COMPARE)
    # The normal test job runs the local-row case alone, so this holds there what only the
    # no-row case's prediction holds
    bare = tmp_path / "no-row"
    shutil.copytree(root, bare, symlinks=True)
    _drop_local_rows(bare)
    assert [(row["outcome"], row["run_key"], row["reason"]) for row in _api_rows(bare)] == [
        ("run", key, "Params changed")
    ]
    predicted = _prediction(
        root,
        unshown="Parameter 'value' of stage 'test/value' is nested too deep to ",
        surfaces=surfaces,
    )
    _outcome(predicted, {"test/value": outcome})
    _reason(predicted, "test/value", reason)
    assert {rows["test/value"].run_key for rows in predicted.values()} == {key}
    assert_agree(predicted, _run(root))


@pytest.mark.parametrize(
    "surfaces",
    _cases(
        "test_a_deepest_param_changed_only_at_its_innermost_level_runs_and_back_is_run_cache",
        [pytest.param(id="a_b_a")],
    ),
)
def test_a_deepest_param_changed_only_at_its_innermost_level_runs_and_back_is_run_cache(
    tmp_path: pathlib.Path, seeds: _Seeds, surfaces: tuple[str, ...]
) -> None:
    """A param as deep as the decision encodes, changed only at its innermost value, gets another
    run key: every surface the case reads (``_cases``) runs the stage, with no restore. Changed
    back (a, b, a), each restores it from the first run's local row, at the first run's key."""
    root, run_keys = seeds.copy(tmp_path, "deepest")
    key = run_keys["test/value"]
    _deepest_leaf(root, "b")
    changed = _prediction(root, surfaces=surfaces)
    _outcome(changed, {"test/value": "run"})
    _reason(changed, "test/value", "Params changed")
    assert key not in {rows["test/value"].run_key for rows in changed.values()}
    assert_agree(changed, _run(root))
    _deepest_leaf(root, "a")
    back = _prediction(root, surfaces=surfaces)
    _outcome(back, {"test/value": "run_cache"})
    _reason(back, "test/value", "local run cache")
    assert {rows["test/value"].run_key for rows in back.values()} == {key}
    assert_agree(back, _run(root))


def _bucket_record(bucket: buckets.S3Bucket) -> dict[str, Any]:
    """``bucket`` as a seed's record holds it: its name, its remote's URL and each object it
    holds, by key, in base64."""
    return {
        "bucket": bucket.name,
        "url": bucket.remote.url,
        "objects": {
            key: base64.b64encode(shared._bucket_read(bucket, key)).decode()
            for key in shared._bucket_keys(bucket, "")
        },
    }


def _chain_project(base: pathlib.Path, endpoint: str, length: int) -> dict[str, Any]:
    """The chain of the first ``length`` of p/first, p/second and p/third, committed and cloned
    twice under ``base`` (``shared._clones``) with a fresh bucket on the moto server at
    ``endpoint`` as its remote; clone A ran it and pushed its objects and rows there
    (``shared._run_and_push``). Recorded as the path of each of ``shared._Clones``, relative
    to ``base``, the run key of each stage clone A ran, and the bucket after the push
    (``_bucket_record``)."""
    bucket = buckets.s3_bucket(endpoint)
    source = base / "source"
    source.mkdir(parents=True)
    stages = [_helper_read, _helper_tail, _helper_last][:length]
    path = helpers.create_pipeline_py(
        stages,
        path=source,
        names={"_helper_read": "first", "_helper_tail": "second", "_helper_last": "third"},
        args={
            "first": {"raw": "pipeline.input('in.txt')"},
            "second": {"raw": "first_out"},
            "third": {"raw": "second_out"},
        },
    )
    code = path.read_text().replace('Pipeline("test")', 'Pipeline("p")')
    made = shared._clones(base, bucket.remote, code, {"data/raw/in.txt": "hello\n"})
    run_keys = shared._run_and_push(made, bucket.remote)
    return {
        "made": [str(clone.relative_to(base)) for clone in made],
        "run_keys": run_keys,
        **_bucket_record(bucket),
    }


def _missing_read_project(base: pathlib.Path, endpoint: str) -> dict[str, Any]:
    """The ``hash`` pipeline, whose test/read reads by hash the object of a tracked file, run
    under ``base`` with a fresh bucket on the moto server at ``endpoint`` as its remote, pushed
    there, and committed with that tracked file deleted; and a fresh clone of that commit,
    holding test/read's output alone, with the remote. Recorded as the clone's path, relative to
    ``base``, and the bucket after the push (``_bucket_record``)."""
    base.mkdir()
    root = _project(base, "hash")
    bucket = buckets.s3_bucket(endpoint)
    remote = bucket.remote
    _configure(root, {"remotes.origin": remote.url, "default_remote": "origin"})
    snapshot = root / "snapshot.txt"
    snapshot.write_text("snapshot")
    helpers.ok(_cli(root, "track", "snapshot.txt"))
    tracked = yaml.safe_load((root / "snapshot.txt.pvt").read_text())
    (root / "data/raw/pin.txt").write_text(tracked["hash"])
    _seed(root)
    helpers.ok(helpers.run_pivot(root, _home(root), "push", extra_env=remote.env))
    snapshot.unlink()
    (root / "snapshot.txt.pvt").unlink()
    (root / ".gitignore").write_text("/data/test/\n__pycache__/\n")
    helpers.ok(helpers.run_cli(root, _home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, _home(root), "git", "commit", "-qm", "run"))
    cold = base / "fresh"
    helpers.ok(helpers.run_cli(base, _home(root), "git", "clone", "-q", str(root), str(cold)))
    output = cold / "data/test/read.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "data/test/read.txt", output)
    return {"cold": str(cold.relative_to(base)), **_bucket_record(bucket)}


def _helper_index_nothing(root: pathlib.Path, remote: buckets.Remote) -> None:
    """Leave the remote index of the clone at ``root`` empty."""


def _helper_index_for_another_url(root: pathlib.Path, remote: buckets.Remote) -> None:
    """Record in the remote index of the clone at ``root`` the object test/read reads, for a URL
    other than ``remote``'s."""
    _index_read_object(root, remote.url + "-other")


def _helper_index_for_the_remote(root: pathlib.Path, remote: buckets.Remote) -> None:
    """Record in the remote index of the clone at ``root`` the object test/read reads, for
    ``remote``'s URL."""
    _index_read_object(root, remote.url)


def _index_read_object(root: pathlib.Path, url: str) -> None:
    """Record in the remote index of the clone at ``root`` the object test/read reads, for the
    remote origin at ``url``."""
    pin = (root / "data/raw/pin.txt").read_text()
    with state.StateDB(root / ".pivot") as db:
        db.remote_set_url("origin", url)
        db.remote_hashes_add("origin", [pin])


class _Chain(NamedTuple):
    """A chain project as ``_chain_project`` recorded it in ``base``: its clones, their bucket on
    this process's moto server, the run key of each stage clone A ran, and the bucket's objects
    after its push, by key."""

    base: pathlib.Path
    made: shared._Clones
    bucket: buckets.S3Bucket
    run_keys: dict[str, str]
    objects: dict[str, bytes]


class _RemoteSeeds:
    """The projects this module's remote tests start from, each built once in ``base``, the
    first time a test asks for it, for every xdist worker that shares ``base``
    (``helpers.built_once``), and copied for each test. Each xdist worker serves moto of its own
    at ``endpoint``, so each worker makes there the bucket of each seed it copies (``_bucket``)."""

    _base: pathlib.Path
    _endpoint: str
    _chains: dict[int, _Chain]
    _missing_read: tuple[pathlib.Path, buckets.Remote] | None
    _reach: buckets.S3Bucket | None

    def __init__(self, base: pathlib.Path, endpoint: str) -> None:
        self._base = base
        self._endpoint = endpoint
        self._chains = dict[int, _Chain]()
        self._missing_read = None
        self._reach = None

    def _bucket(self, record: Mapping[str, Any]) -> tuple[buckets.S3Bucket, dict[str, bytes]]:
        """The bucket a seed's ``record`` names (``_bucket_record``) on this process's moto
        server, holding the record's objects, and those objects. The bucket of a seed this
        process built is there already, and making it again keeps it."""
        if self._reach is None:
            # A client of the server, and the environment that reaches it
            self._reach = buckets.s3_bucket(self._endpoint)
        client, name = self._reach.client, record["bucket"]
        objects = {key: base64.b64decode(body) for key, body in record["objects"].items()}
        client.create_bucket(Bucket=name)
        for key, body in objects.items():
            client.put_object(Bucket=name, Key=key, Body=body)
        remote = buckets.Remote(record["url"], self._reach.remote.env)
        return buckets.S3Bucket(remote, client, name), objects

    def chain(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, length: int
    ) -> tuple[shared._Clones, buckets.S3Bucket, dict[str, str]]:
        """A copy in ``tmp_path`` of the chain of ``length`` stages (``_chain_project``), whose
        bucket holds again what clone A's push left there, which this process's environment
        reaches; and the run key of each stage clone A ran."""
        if length not in self._chains:
            base = self._base / f"chain-{length}"
            record = helpers.built_once(
                base, functools.partial(_chain_project, endpoint=self._endpoint, length=length)
            )
            bucket, objects = self._bucket(record)
            made = shared._Clones(*(base / path for path in record["made"]))
            self._chains[length] = _Chain(base, made, bucket, record["run_keys"], objects)
        built = self._chains[length]
        client, name = built.bucket.client, built.bucket.name
        for key in shared._bucket_keys(built.bucket, ""):
            client.delete_object(Bucket=name, Key=key)
        for key, body in built.objects.items():
            client.put_object(Bucket=name, Key=key, Body=body)
        for variable, value in built.bucket.remote.env.items():
            monkeypatch.setenv(variable, value)
        shutil.copytree(built.base, tmp_path, symlinks=True, dirs_exist_ok=True)
        made = built.made
        copied = shared._Clones(
            tmp_path / made.home.relative_to(built.base),
            tmp_path / made.a.relative_to(built.base),
            tmp_path / made.b.relative_to(built.base),
            tmp_path / made.log.relative_to(built.base),
        )
        return copied, built.bucket, dict(built.run_keys)

    def missing_read(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        index: Callable[[pathlib.Path, buckets.Remote], None],
    ) -> tuple[pathlib.Path, buckets.Remote]:
        """A copy in ``tmp_path`` of the fresh clone ``_missing_read_project`` makes, whose
        remote this process's environment reaches, and that remote. ``index`` sets up the copy's
        remote index for that remote (``_helper_index_nothing``, ``_helper_index_for_the_remote``,
        ``_helper_index_for_another_url``)."""
        if self._missing_read is None:
            base = self._base / "missing-read"
            record = helpers.built_once(
                base, functools.partial(_missing_read_project, endpoint=self._endpoint)
            )
            bucket, _ = self._bucket(record)
            self._missing_read = (base / record["cold"], bucket.remote)
        cold, remote = self._missing_read
        for variable, value in remote.env.items():
            monkeypatch.setenv(variable, value)
        copied = tmp_path / "fresh"
        shutil.copytree(cold, copied, symlinks=True)
        index(copied, remote)
        return copied, remote


@pytest.fixture(scope="module")
def remote_seeds(
    tmp_path_factory: pytest.TempPathFactory, moto_services: dict[str, str]
) -> _RemoteSeeds:
    return _RemoteSeeds(
        helpers.shared_directory(tmp_path_factory, "skip-decision-remote-seeds"),
        moto_services["s3"],
    )


def _remote_project(
    tmp_path: pathlib.Path,
    remote_seeds: _RemoteSeeds,
    monkeypatch: pytest.MonkeyPatch,
    *,
    asked: bool = True,
    length: int = 3,
) -> tuple[shared._Clones, buckets.S3Bucket, dict[str, str]]:
    """The chain of ``length`` stages that clone A ran and pushed (``_RemoteSeeds.chain``),
    with the remote run cache on in clone B where ``asked``."""
    made, bucket, run_keys = remote_seeds.chain(tmp_path, monkeypatch, length)
    if asked:
        _configure(made.b, {"remote.run_cache": True})
    return made, bucket, run_keys


async def _session_results(pipeline: api.PipelineLike) -> dict[str, dict[str, Any]]:
    """Each stage's completion in a run of the engine with its session's run options
    (`Engine.session_request`), as an RPC `run` and a watch start one."""
    async with engine.Engine(pipeline=pipeline) as eng:
        collector = sinks.ResultCollectorSink()
        eng.add_sink(collector)
        eng.add_source(
            sources.OneShotSource.from_request(
                eng.session_request(None, force=False, reason="test")
            )
        )
        await eng.run(exit_on_completion=True)
        return cast("dict[str, dict[str, Any]]", cast("object", await collector.get_results()))


def _pop_rpc_reading_no_remote_row(
    predicted: dict[str, dict[str, Seen]], run_keys: Mapping[str, str]
) -> dict[str, Seen]:
    """Take the RPC surface out of ``predicted``, the prediction of clone B, whose remote holds
    each stage's row, and hold it to the rule of the session that serves the RPC: that
    session's runs read no remote run-cache row (`Engine.session_request`), so `explain` names
    what such a run does, not what one-shot `pivot repro` does. p/first runs at its inputs'
    key and each stage below waits for its producer."""
    assert isinstance(predicted, _Predicted)
    del predicted.rows["rpc"]
    rpc = predicted.pop("rpc")
    assert rpc == {
        "p/first": Seen("run", run_keys["p/first"], []),
        "p/second": Seen("waits", None, ["p/first"]),
        "p/third": Seen("waits", None, ["p/second"]),
    }, rpc
    return rpc


def _assert_rpc_runs_as_the_session(
    predicted: dict[str, dict[str, Seen]], made: shared._Clones, run_keys: Mapping[str, str]
) -> None:
    """``_pop_rpc_reading_no_remote_row``, and a session's run of a copy of clone B, in this
    process, runs each stage at the key clone A's run reported (``run_keys``), p/first as the
    RPC names it."""
    rpc = _pop_rpc_reading_no_remote_row(predicted, run_keys)
    copied = made.b.parent / "session"
    shutil.copytree(made.b, copied, symlinks=True)
    with _loaded(copied) as pipeline:
        results = anyio.run(_session_results, pipeline)
    ran = {stage: _seen(row, []) for stage, row in results.items()}
    assert ran == {stage: Seen("run", run_keys[stage], []) for stage in shared._CHAIN}, ran
    assert rpc["p/first"] == ran["p/first"]


def test_a_remote_row_is_run_cache_from_the_remote(
    tmp_path: pathlib.Path, remote_seeds: _RemoteSeeds, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One-shot `pivot repro` restores each stage from the remote's row, as every surface but
    the RPC predicts; the RPC predicts the run of the session that serves it, which reads no
    remote row (``_assert_rpc_runs_as_the_session``)."""
    made, _, run_keys = _remote_project(tmp_path, remote_seeds, monkeypatch)
    predicted = _prediction(made.b)
    _assert_rpc_runs_as_the_session(predicted, made, run_keys)
    _outcome(predicted, dict.fromkeys(shared._CHAIN, "run_cache"))
    assert isinstance(predicted, _Predicted)
    assert [row["source"] for row in predicted.api_rows] == ["remote"] * 3
    for surface in ("status", "status_explain", "dry_run", "leave_out"):
        for row in predicted.rows[surface].values():
            assert {"source", "outcome", "run_key"} <= set(row), (surface, row)
        assert [row["source"] for row in predicted.rows[surface].values()] == ["remote"] * 3
    assert_agree(predicted, _run(made.b))


def test_a_remote_row_without_the_remote_tier_is_run(
    tmp_path: pathlib.Path, remote_seeds: _RemoteSeeds, monkeypatch: pytest.MonkeyPatch
) -> None:
    made, _, _ = _remote_project(tmp_path, remote_seeds, monkeypatch, asked=False)
    predicted = _prediction(made.b)
    _outcome(predicted, {"p/first": "run", "p/second": "waits", "p/third": "waits"})
    assert_agree(predicted, _run(made.b))


def test_a_remote_object_whose_bytes_fail_their_hash_is_the_one_difference(
    tmp_path: pathlib.Path,
    remote_seeds: _RemoteSeeds,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made, bucket, run_keys = _remote_project(tmp_path, remote_seeds, monkeypatch)
    (content_hash,) = shared._output_hashes(made.a, "p/first")
    bucket.client.put_object(
        Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, content_hash), Body=b"corrupt"
    )
    key = run_keys["p/first"]
    # The leave-out run, as the run, reads the bytes, finds they fail their hash and runs p/first
    predicted = _prediction(made.b, unforeseen={"p/first": Seen("run", key, [])})
    # The session that serves the RPC reads no remote row (`Engine.session_request`), and only a
    # row's restore reads the remote's objects, so the corrupt object cannot reach its run:
    # test_a_remote_row_is_run_cache_from_the_remote runs that session on the same clone B,
    # where a read of the row would restore p/first, and finds every stage run.
    _pop_rpc_reading_no_remote_row(predicted, run_keys)
    _outcome(predicted, dict.fromkeys(shared._CHAIN, "run_cache"))
    ran = _run(made.b)
    assert isinstance(ran, _Ran)
    assert ran["p/first"] == Seen("run", key, [])
    warnings = [
        line
        for line in ran.stderr.splitlines()
        if line.startswith("Stage 'p/first': remote run cache miss")
    ]
    assert len(warnings) == 1
    assert re.findall(r"Hash mismatch: expected ([0-9a-f]{16})", warnings[0]) == [content_hash]
    for surface, rows in predicted.items():
        assert rows["p/first"] == Seen("run_cache", key, []), surface
        assert {stage: rows[stage] for stage in shared._CHAIN[1:]} == {
            stage: ran[stage] for stage in shared._CHAIN[1:]
        }, surface


class _FaultServer(http.server.ThreadingHTTPServer):
    fault: str

    def __init__(self, fault: str) -> None:
        self.fault = fault
        super().__init__(("127.0.0.1", 0), _FaultHandler)


class _FaultHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server = cast("_FaultServer", self.server)
        status, code = (
            (403, "AccessDenied") if server.fault == "refused" else (400, "InvalidRequest")
        )
        body = f"<Error><Code>{code}</Code><Message>row read refused</Message></Error>".encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass


class _RecordingServer(http.server.ThreadingHTTPServer):
    """A remote's endpoint that records each request line and passes the request on to
    ``upstream``, the remote's own endpoint."""

    upstream: str
    requests: list[str]

    def __init__(self, upstream: str) -> None:
        self.upstream = upstream
        self.requests = []
        super().__init__(("127.0.0.1", 0), _RecordingHandler)


class _RecordingHandler(http.server.BaseHTTPRequestHandler):
    def _forward(self) -> None:
        server = cast("_RecordingServer", self.server)
        server.requests.append(self.requestline)
        length = int(self.headers.get("Content-Length", "0"))
        upstream = http.client.HTTPConnection(urllib.parse.urlsplit(server.upstream).netloc)
        try:
            upstream.request(
                self.command,
                self.path,
                body=self.rfile.read(length) if length else None,
                headers=dict(self.headers),
            )
            response = upstream.getresponse()
            body = response.read()
        finally:
            upstream.close()
        self.send_response(response.status)
        for name, value in response.getheaders():
            if name.lower() not in ("connection", "transfer-encoding"):
                self.send_header(name, value)
        if response.getheader("Content-Length") is None:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:
        self._forward()

    def do_HEAD(self) -> None:
        self._forward()

    def do_PUT(self) -> None:
        self._forward()

    def do_POST(self) -> None:
        self._forward()

    def do_DELETE(self) -> None:
        self._forward()

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass


@contextlib.contextmanager
def _serving[S: http.server.ThreadingHTTPServer](server: S) -> Iterator[S]:
    # `shutdown` waits for the serving loop's next poll, half a second apart by default
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert thread.is_alive() is False


# How a test spoils p/first's row read: given clone A and B, their bucket, p/first's run key, the
# test's exit stack and its monkeypatch, it returns the cause each surface names for the miss
type _RowMiss = Callable[
    [shared._Clones, buckets.S3Bucket, str, contextlib.ExitStack, pytest.MonkeyPatch], str
]


def _helper_put_row(bucket: buckets.S3Bucket, key: str, body: bytes) -> None:
    """Put ``body`` on the remote as p/first's row at run key ``key``."""
    row_key = keys.run_cache_key(shared._PREFIX, "p/first", key)
    bucket.client.put_object(Bucket=bucket.name, Key=row_key, Body=body)


def _helper_row_not_json(
    made: shared._Clones,
    bucket: buckets.S3Bucket,
    key: str,
    stack: contextlib.ExitStack,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    _helper_put_row(bucket, key, b"not json")
    return "the row cannot be read: Expecting value: line 1 column 1 (char 0)"


def _helper_row_of_other_outputs(
    made: shared._Clones,
    bucket: buckets.S3Bucket,
    key: str,
    stack: contextlib.ExitStack,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    entry = json.loads(shared._local_row(made.a, "p/first"))
    (output,) = entry["output_hashes"]
    entry["output_hashes"] = [{**output, "path": "p/other"}]
    _helper_put_row(bucket, key, json.dumps(entry).encode())
    return "the row names the outputs p/other, and the stage declares p/first"


def _helper_row_object_missing(
    made: shared._Clones,
    bucket: buckets.S3Bucket,
    key: str,
    stack: contextlib.ExitStack,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    (content_hash,) = shared._output_hashes(made.a, "p/first")
    bucket.client.delete_object(
        Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, content_hash)
    )
    return f"the remote lacks the object {content_hash} that the row names"


def _helper_fault_endpoint(
    stack: contextlib.ExitStack, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Serve, until ``stack`` closes, an endpoint that answers each read with ``fault``
    (``_FaultServer``), and point this process's environment at it."""
    server = stack.enter_context(_serving(_FaultServer(fault)))
    monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")


def _helper_row_read_refused(
    made: shared._Clones,
    bucket: buckets.S3Bucket,
    key: str,
    stack: contextlib.ExitStack,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    _helper_fault_endpoint(stack, monkeypatch, "refused")
    return f"Access denied to read {bucket.remote.url}/ac/p/first/{key}.json. Check AWS credentials"


def _helper_row_read_error(
    made: shared._Clones,
    bucket: buckets.S3Bucket,
    key: str,
    stack: contextlib.ExitStack,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    _helper_fault_endpoint(stack, monkeypatch, "error")
    return (
        f"S3 read error for {bucket.remote.url}/ac/p/first/{key}.json: An error occurred "
        "(InvalidRequest) when calling the GetObject operation: row read refused"
    )


@pytest.mark.parametrize(
    ("spoil", "surfaces"),
    _cases(
        "test_a_remote_row_miss_is_run_and_named_once",
        [
            pytest.param(_helper_row_not_json, id="unreadable"),
            pytest.param(_helper_row_of_other_outputs, id="other_outputs"),
            pytest.param(_helper_row_object_missing, id="object_missing"),
            pytest.param(_helper_row_read_refused, id="refused"),
            pytest.param(_helper_row_read_error, id="error"),
        ],
    ),
)
def test_a_remote_row_miss_is_run_and_named_once(
    tmp_path: pathlib.Path,
    remote_seeds: _RemoteSeeds,
    monkeypatch: pytest.MonkeyPatch,
    spoil: _RowMiss,
    surfaces: tuple[str, ...],
) -> None:
    made, bucket, run_keys = _remote_project(tmp_path, remote_seeds, monkeypatch)
    key = run_keys["p/first"]
    with contextlib.ExitStack() as stack:
        cause = spoil(made, bucket, key, stack, monkeypatch)
        _configure(made.b, {"remote.retries": 0})
        predicted = _prediction(made.b, surfaces=surfaces)
        assert predicted["api"]["p/first"].outcome == "run"
        assert isinstance(predicted, _Predicted)
        assert predicted.api_rows[0]["reason"] == f"No previous run; remote run cache: {cause}"
        warning = f"Stage 'p/first': remote run cache miss at {bucket.remote.url}/ac/p/first/{key}.json: {cause}. The stage runs."
        for proc in predicted.commands.values():
            assert [
                line
                for line in proc.stderr.splitlines()
                if line.startswith("Stage 'p/first': remote run cache miss")
            ] == [warning]
        ran = _run(made.b)
        assert isinstance(ran, _Ran)
        assert [
            line
            for line in ran.stderr.splitlines()
            if line.startswith("Stage 'p/first': remote run cache miss")
        ] == [warning]
        assert_agree(predicted, ran)


def test_an_unreachable_remote_is_run_and_named_once(
    tmp_path: pathlib.Path, remote_seeds: _RemoteSeeds, monkeypatch: pytest.MonkeyPatch
) -> None:
    made, bucket, run_keys = _remote_project(tmp_path, remote_seeds, monkeypatch)
    _configure(made.b, {"remote.retries": 0})
    with restores._resetting_server() as (endpoint, requests):
        monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint)
        predicted = _prediction(made.b)
        assert predicted["api"]["p/first"].outcome == "run"
        assert isinstance(predicted, _Predicted)
        for proc in predicted.commands.values():
            assert (
                len(
                    [
                        line
                        for line in proc.stderr.splitlines()
                        if line.startswith("Remote 'origin'")
                    ]
                )
                == 1
            )
        before = len(requests)
        ran = _run(made.b)
        first = f"GET /{bucket.name}/cache/ac/p/first/{run_keys['p/first']}.json HTTP/1.1"
        # p/first's row read finds the remote unreachable, and no later stage reads it again
        assert requests[before:] != [], requests
        assert set(requests[before:]) == {first}, requests[before:]
        assert {name: seen.outcome for name, seen in ran.items()} == dict.fromkeys(
            shared._CHAIN, "run"
        )
        assert isinstance(ran, _Ran)
        assert (
            len([line for line in ran.stderr.splitlines() if line.startswith("Remote 'origin'")])
            == 1
        )
        assert_agree(predicted, ran)


def test_force_is_run(tmp_path: pathlib.Path, seeds: _Seeds) -> None:
    root, run_keys = seeds.copy(tmp_path)
    key = run_keys["test/value"]
    predicted = _prediction(root, extra=("--force",))
    _outcome(predicted, {"test/value": "run"})
    _reason(predicted, "test/value", "forced")
    assert predicted["api"]["test/value"].run_key == key
    assert_agree(predicted, _run(root, extra=("--force",)))


@pytest.mark.parametrize(
    ("kind", "stage", "surfaces"),
    _cases(
        "test_an_incremental_metric_or_unsafe_stage_with_no_matching_lock_reads_no_row",
        [
            pytest.param("incremental", "test/grow", id="incremental"),
            pytest.param("metric", "test/value", id="metric"),
            pytest.param("unsafe", "test/value", id="unsafe"),
        ],
    ),
)
def test_an_incremental_metric_or_unsafe_stage_with_no_matching_lock_reads_no_row(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    stage: str,
    surfaces: tuple[str, ...],
) -> None:
    """A row an ordinary run filed, locally and on the remote, at the key of a stage whose
    decision reads no row, and the stage's output on disk with the bytes the row records, so the
    row would bring the stage up to date if the decision read it: every surface and the run run
    the stage, and no request reaches the remote."""
    ordinary, _ = seeds.copy(tmp_path / "ordinary")
    with state.StateDB(ordinary / ".pivot", readonly=True) as db:
        ((_, body),) = db.list_run_cache_rows()
    entry = run_history.deserialize_run_cache_entry(body)
    root, _ = seeds.copy(tmp_path, kind, seeded=False)
    (decision,) = _api_rows(root)
    key = decision["run_key"]
    (old_output,) = entry["output_hashes"]
    record = run_history.entry_to_output_hash(old_output)
    assert record is not None
    entry["output_hashes"] = [run_history.output_hash_to_entry(stage, record)]
    destination = cache.get_cache_path(root / ".pivot/cache/files", record["hash"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        cache.get_cache_path(ordinary / ".pivot/cache/files", record["hash"]), destination
    )
    with _loaded(root) as pipeline:
        output = helpers.get_output_path(stage, pipeline=pipeline)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("a")
    assert cache.hash_file(output)[0] == record["hash"], "the row records the output on disk"
    # This external row came from an ordinary run, not from the ineligible stage's writer.
    with state.StateDB(root / ".pivot") as db:
        db.apply_deferred_writes(
            stage,
            types.DeferredWrites(
                run_cache_input_hash=run_history.local_run_cache_key(key),
                run_cache_entry=entry,
            ),
        )
    bucket = buckets.reached_s3_bucket(request.getfixturevalue("moto_services")["s3"], monkeypatch)
    bucket.client.put_object(
        Bucket=bucket.name,
        Key=keys.run_cache_key(shared._PREFIX, stage, key),
        Body=json.dumps(entry).encode(),
    )
    bucket.client.put_object(
        Bucket=bucket.name,
        Key=keys.hash_to_key(shared._PREFIX, record["hash"]),
        Body=destination.read_bytes(),
    )
    _configure(root, {"remotes.origin": bucket.remote.url, "remote.run_cache": True})
    with _serving(_RecordingServer(bucket.remote.env["AWS_ENDPOINT_URL"])) as remote:
        monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{remote.server_port}")
        predicted = _prediction(root, extra=("--allow-uncached-incremental",), surfaces=surfaces)
        _outcome(predicted, {stage: "run"})
        assert_agree(predicted, _run(root, extra=("--allow-uncached-incremental",)))
    assert remote.requests == []


def _assert_refused(
    predicted: dict[str, dict[str, Seen]],
    stage: str,
    reason: str,
    *,
    missing_input: str | None = None,
) -> None:
    """Each command that runs ``stage`` or predicts its run, `repro` and `run` alike, refuses
    before any stage starts: it exits 1, starts no stage, and gives the run's words. The `repro`
    predictions are the commands ``_prediction`` ran for ``predicted``; the rest run here."""
    assert isinstance(predicted, _Predicted)
    commands: dict[tuple[str, ...], subprocess.CompletedProcess[str]] = {
        args: _cli(predicted.root, *args)
        for args in (
            ("repro", "--json"),
            ("run", stage, "--json"),
            ("run", stage, "--dry-run", "--json"),
            ("run", stage, "--explain"),
        )
    }
    commands["repro", "--dry-run", "--json"] = predicted.commands["dry_run"]
    commands["repro", "--explain"] = predicted.commands["explain_text"]
    if missing_input is None:
        # A restart proof refuses the leave-out run too; there a missing input leaves out its
        # stage alone (`_prediction` holds that dry run to its run either way)
        leave_out = ("repro", "--all", "--keep-going", "--dry-run", "--json")
        commands[leave_out] = predicted.commands["leave_out"]
    for args, proc in commands.items():
        assert proc.returncode == 1, (args, proc.stdout + proc.stderr)
        streamed = "--json" in args and "--dry-run" not in args
        events = helpers.jsonl_events(proc.stdout) if streamed else []
        assert [event for event in events if event["type"] == "stage_start"] == [], args
        lines = (proc.stdout + proc.stderr).splitlines()
        if missing_input is not None:
            expected = (
                f"Stage '{stage}' depends on input '{missing_input}' "
                f"(path {missing_input}), which does not exist"
            )
            assert expected in proc.stderr, (args, proc.stderr)
        else:
            assert [line.strip() for line in lines if line.strip().startswith(f"- {stage}:")] == [
                f"- {stage}: {reason}"
            ], args


def _assert_first_runs(predicted: dict[str, dict[str, Seen]], stage: str) -> None:
    """test/first comes before ``stage`` in the run's execution order, and the run would run
    it: a run that started it before it refused ``stage`` would show its `stage_start`."""
    assert list(predicted["api"]) == ["test/first", stage]
    assert predicted["api"]["test/first"].outcome == "run"


def test_a_missing_dependency_is_cannot_run_and_refused_before_any_stage(
    tmp_path: pathlib.Path, seeds: _Seeds
) -> None:
    root, _ = seeds.copy(tmp_path, "input", seeded=False, beside=True)
    (root / "data/raw/input.txt").unlink()
    predicted = _prediction(root, refused=True)
    _assert_first_runs(predicted, "test/read")
    first = predicted["api"]["test/first"]
    for surface in ("status", "status_explain", "rpc", "api"):
        assert predicted[surface] == {
            "test/first": first,
            "test/read": Seen("cannot_run", None, []),
        }, surface
    # Leave-out mode leaves out test/read alone, and its run goes on with test/first
    assert predicted["leave_out"] == {"test/first": first}
    _reason(predicted, "test/read", "Missing deps: data/raw/input.txt")
    _assert_refused(
        predicted,
        "test/read",
        "Missing deps: data/raw/input.txt",
        missing_input="data/raw/input.txt",
    )


def _helper_tracked_back(root: pathlib.Path, back: str) -> None:
    """Write ``back`` to data/raw/input.txt and track it, so its ``.pvt`` records ``back``."""
    (root / "data/raw/input.txt").write_text(back)
    helpers.ok(_cli(root, "track", "data/raw/input.txt"))


def _helper_untracked(root: pathlib.Path, back: str) -> None:
    """Leave data/raw/input.txt untracked: only test/read's lock records its bytes."""


@pytest.mark.parametrize(
    ("record", "back", "outcome"),
    [
        pytest.param(_helper_tracked_back, "b", "run", id="pvt"),
        pytest.param(_helper_untracked, "a", "skip", id="lock"),
    ],
)
def test_dry_run_allow_missing_decides_a_missing_dependency_as_if_it_were_back(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    record: Callable[[pathlib.Path, str], None],
    back: str,
    outcome: str,
) -> None:
    """With ``--allow-missing``, a missing input is decided as if the bytes ``back`` were on
    disk: the ones its ``.pvt`` records, which differ from the ones the lock records, so the
    stage runs; or, with no ``.pvt``, the lock's, so it skips. Each surface that takes the option
    decides it as `stage_decisions` does with those bytes on disk, and the run with them back
    agrees."""
    root, _ = seeds.copy(tmp_path, "input")
    raw = root / "data/raw/input.txt"
    record(root, back)
    expected = {row["stage"]: _seen(row, row["waits_on"]) for row in _api_rows(root)}
    assert {name: seen.outcome for name, seen in expected.items()} == {"test/read": outcome}
    raw.unlink()
    predicted = _prediction(root, extra=("--allow-missing",))
    for rows in predicted.values():
        assert rows == expected
    raw.write_text(back)
    assert_agree(predicted, _run(root))


def _helper_fifo_in_place(root: pathlib.Path) -> None:
    raw = root / "data/raw/input.txt"
    raw.unlink()
    os.mkfifo(raw)


def _helper_tracked_and_unreadable(root: pathlib.Path) -> None:
    """data/raw/input.txt tracked, then rewritten, so no hash saved for it serves it, and made
    unreadable to this user."""
    helpers.ok(_cli(root, "track", "data/raw/input.txt"))
    raw = root / "data/raw/input.txt"
    raw.write_text("changed")
    raw.chmod(0)


@pytest.mark.parametrize(
    ("make", "reason", "surfaces"),
    _cases(
        "test_an_unreadable_dependency_is_cannot_run",
        [
            pytest.param(
                _helper_fifo_in_place,
                "Unreadable deps: data/raw/input.txt (a FIFO, not a file)",
                id="fifo",
            ),
            pytest.param(
                _helper_tracked_and_unreadable,
                "Unreadable deps: data/raw/input.txt",
                id="tracked_file_this_user_cannot_read",
                marks=pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 file"),
            ),
        ],
    ),
)
def test_an_unreadable_dependency_is_cannot_run(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    make: Callable[[pathlib.Path], None],
    reason: str,
    surfaces: tuple[str, ...],
) -> None:
    """A dependency this user cannot read, a tracked file among them, makes its stage
    ``cannot_run`` on every surface the case reads (``_cases``): the run starts no stage and
    fails it, each prediction and `pivot status` name it so, and no surface refuses the run for
    the tracked file's read."""
    root, _ = seeds.copy(tmp_path, "input", seeded=False)
    make(root)
    predicted = _prediction(root, surfaces=surfaces)
    _outcome(predicted, {"test/read": "cannot_run"})
    for rows in predicted.values():
        assert rows["test/read"].run_key is None
    _reason(predicted, "test/read", reason)
    ran = _run(root)
    assert_agree(predicted, ran)
    assert isinstance(ran, _Ran)
    assert [event for event in ran.events if event["type"] == "stage_start"] == []


def test_params_that_do_not_validate_are_cannot_run(tmp_path: pathlib.Path, seeds: _Seeds) -> None:
    root, _ = seeds.copy(tmp_path, seeded=False)
    _params(root, {"test/value": {"value": {}}})
    predicted = _prediction(root)
    _outcome(predicted, {"test/value": "cannot_run"})
    for rows in predicted.values():
        assert rows["test/value"].run_key is None
    ran = _run(root)
    assert_agree(predicted, ran)
    assert isinstance(ran, _Ran)
    assert [event for event in ran.events if event["type"] == "stage_start"] == []
    assert isinstance(predicted, _Predicted)
    with pytest.raises(pydantic.ValidationError) as invalid:
        _Params.model_validate({"value": {}})
    _reason(
        predicted,
        "test/value",
        "Invalid params.yaml:\n" + parameters.describe_validation_error(_Params, invalid.value),
    )


@pytest.mark.parametrize(
    "surfaces",
    _cases(
        "test_params_too_deep_to_serialize_are_refused_before_any_write",
        [pytest.param(id="nested_past_the_limit")],
    ),
)
def test_params_too_deep_to_serialize_are_refused_before_any_write(
    tmp_path: pathlib.Path, seeds: _Seeds, surfaces: tuple[str, ...]
) -> None:
    """Params nested past pydantic's serialization depth: every surface the case reads
    (``_cases``) names the stage cannot_run with no run key, for the one refusal, and the run
    refuses it before it starts the stage or writes a project file, its artifact locks' flock
    files included."""
    refusal = "Parameters for stage 'test/value' are nested too deep to serialize"
    root, _ = seeds.copy(tmp_path, "deep", seeded=False)
    predicted = _prediction(root, surfaces=surfaces)
    _outcome(predicted, {"test/value": "cannot_run"})
    for rows in predicted.values():
        assert rows["test/value"].run_key is None
    before = params_tests._helper_project_files(root)
    ran = _run(root)
    assert params_tests._helper_project_files(root) == before
    assert_agree(predicted, ran)
    assert isinstance(ran, _Ran)
    assert [event for event in ran.events if event["type"] == "stage_start"] == []
    (completed,) = [event for event in ran.events if event["type"] == "stage_complete"]
    assert completed["reason"] == refusal
    _reason(predicted, "test/value", completed["reason"])
    assert f"Stage test/value failed: {refusal}" in ran.stderr.splitlines(), ran.stderr
    assert isinstance(predicted, _Predicted)
    for proc in predicted.commands.values():
        assert "private-leaf" not in proc.stdout + proc.stderr
    assert "private-leaf" not in ran.stderr


def test_a_restart_proof_is_cannot_run_and_refused_before_any_stage(
    tmp_path: pathlib.Path, seeds: _Seeds
) -> None:
    """An older pivot rewrote test/grow's lock after this pivot wrote it, beside its restart
    proof: the run refuses before any stage with a reason naming the lock, the proof and the
    forced rerun, and every prediction gives the run's own reason."""
    root, _ = seeds.copy(tmp_path, "incremental", seeded=False, beside=True)
    _seed(root, "test/grow")
    path = root / ".pivot/stages/test/grow.lock"
    body = yaml.safe_load(path.read_text())
    body.update(body.pop("records", {}))
    body["schema_version"] = 2
    path.write_text(yaml.safe_dump(body, sort_keys=False))
    predicted = _prediction(root, refused=True)
    ran = _cli(root, "repro", "--json")
    assert ran.returncode == 1, ran.stdout + ran.stderr
    (line,) = [
        line.strip()
        for line in (ran.stdout + ran.stderr).splitlines()
        if line.strip().startswith("- test/grow: ")
    ]
    reason = line.removeprefix("- test/grow: ")
    for named in (
        ".pivot/stages/test/grow.lock",
        ".pivot/stages/test/grow.incremental",
        "pivot repro --force test/grow",
    ):
        assert named in reason, reason
    _assert_first_runs(predicted, "test/grow")
    for surface in ("status", "status_explain", "rpc", "api"):
        assert predicted[surface]["test/first"] == predicted["api"]["test/first"], surface
        assert predicted[surface]["test/grow"].outcome == "cannot_run"
    _reason(predicted, "test/grow", f"Refused: {reason}")
    _assert_refused(predicted, "test/grow", reason)


@pytest.mark.parametrize(
    ("index", "surfaces"),
    _cases(
        "test_absent_objects_read_by_hash_are_run",
        [
            pytest.param(_helper_index_nothing, id="absent"),
            pytest.param(_helper_index_for_another_url, id="other_url"),
        ],
    ),
)
def test_absent_objects_read_by_hash_are_run(
    tmp_path: pathlib.Path,
    remote_seeds: _RemoteSeeds,
    monkeypatch: pytest.MonkeyPatch,
    index: Callable[[pathlib.Path, buckets.Remote], None],
    surfaces: tuple[str, ...],
) -> None:
    """The fresh clone's cache lacks the object test/read read by hash, and no remote index entry
    records it for the remote's URL: every surface runs the stage, and each that shows a recovery
    names `pivot pull`. That check asks the remote nothing: while every surface predicts, the
    remote sees one request, the leave-out run's read of the object, which the run makes too."""
    root, remote = remote_seeds.missing_read(tmp_path, monkeypatch, index)
    pin = (root / "data/raw/pin.txt").read_text()
    bucket = urllib.parse.urlsplit(remote.url).netloc
    read = f"GET /{bucket}/{keys.hash_to_key(shared._PREFIX, pin)} HTTP/1.1"
    with _serving(_RecordingServer(remote.env["AWS_ENDPOINT_URL"])) as server:
        monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
        predicted = _prediction(root, surfaces=surfaces)
        predicting = list(server.requests)
        ran = _run(root)
    assert predicting == [read], predicting
    assert server.requests[len(predicting) :] == [read], server.requests
    _outcome(predicted, {"test/read": "run"})
    assert isinstance(predicted, _Predicted)
    for surface in ("status", "status_explain", "rpc"):
        assert predicted.rows[surface]["test/read"]["recovery"] == "pull_reads"
    assert_agree(predicted, ran)


def test_dry_run_allow_missing_with_absent_objects_read_by_hash_is_run(
    tmp_path: pathlib.Path, remote_seeds: _RemoteSeeds, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first case of the test above, which the normal test job does not run, with
    `--allow-missing` on each surface that takes it: each runs test/read, as the run does.
    `pivot status` decides it alike and names `pivot pull` as its recovery. No prediction asks
    the remote anything: the remote sees one request, the run's read of the object."""
    root, remote = remote_seeds.missing_read(tmp_path, monkeypatch, _helper_index_nothing)
    pin = (root / "data/raw/pin.txt").read_text()
    bucket = urllib.parse.urlsplit(remote.url).netloc
    read = f"GET /{bucket}/{keys.hash_to_key(shared._PREFIX, pin)} HTTP/1.1"
    with _serving(_RecordingServer(remote.env["AWS_ENDPOINT_URL"])) as server:
        monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
        predicted = _prediction(root, extra=("--allow-missing",))
        status = _cli(root, "status", "--json")
        predicting = list(server.requests)
        ran = _run(root)
    assert predicting == [], predicting
    assert server.requests == [read], server.requests
    _outcome(predicted, {"test/read": "run"})
    helpers.ok(status)
    (row,) = json.loads(status.stdout)["stages"]
    assert (row["name"], _seen(row, row["upstream_stale"])) == ("test/read", ran["test/read"])
    assert row["recovery"] == "pull_reads"
    assert_agree(predicted, ran)


def test_read_objects_known_on_the_current_remote_are_skip(
    tmp_path: pathlib.Path,
    remote_seeds: _RemoteSeeds,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _ = remote_seeds.missing_read(tmp_path, monkeypatch, _helper_index_for_the_remote)
    # A read of the object through the resetting endpoint fails at its first reset, not after
    # retries that outlast the command's timeout
    _configure(root, {"remote.retries": 0})
    with restores._resetting_server() as (endpoint, requests):
        monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint)
        # Before `_prediction`, whose leave-out run runs the stage when the decision says run
        assert [(row["stage"], row["outcome"]) for row in _api_rows(root)] == [
            ("test/read", "skip")
        ]
        predicted = _prediction(root)
        _outcome(predicted, {"test/read": "skip"})
        _reason(predicted, "test/read", "unchanged")
        assert isinstance(predicted, _Predicted)
        for surface in ("status", "status_explain", "rpc"):
            assert "recovery" not in predicted.rows[surface]["test/read"]
        assert_agree(predicted, _run(root))
        assert requests == []


def test_status_remote_decides_on_the_remote_index_it_corrects(
    tmp_path: pathlib.Path,
    remote_seeds: _RemoteSeeds,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fresh clone's cache lacks the object test/read read by hash, and its remote index
    records that object on its remote, which holds nothing: a decision skips test/read on the
    index's word. `pivot status --remote` corrects the index to the remote's listing, dropping
    that entry, before it decides the stages it shows: it runs test/read, as the `pivot repro`
    after it does, at the same run key."""
    root, remote = remote_seeds.missing_read(tmp_path, monkeypatch, _helper_index_nothing)
    lost = buckets.s3_bucket(remote.env["AWS_ENDPOINT_URL"]).remote
    _configure(root, {"remotes.origin": lost.url})
    _index_read_object(root, lost.url)
    assert [(row["stage"], row["outcome"]) for row in _api_rows(root)] == [("test/read", "skip")]
    shown = _cli(root, "status", "--remote", "--json")
    helpers.ok(shown)
    rows = json.loads(shown.stdout)["stages"]
    ran = _run(root)
    assert {row["name"]: _seen(row, row["upstream_stale"]) for row in rows} == {
        "test/read": ran["test/read"]
    }
    assert ran["test/read"].outcome == "run"


def test_a_chain_below_a_stage_that_runs_waits(tmp_path: pathlib.Path, seeds: _Seeds) -> None:
    """test/a's params change, so it runs: every prediction of `pivot repro`, and of `pivot run`
    naming every stage, names test/b waiting on test/a and test/c on test/b, and so does
    `stage_decisions(single_stage=True)` with no target, which decides as that `pivot run`.
    Each run agrees with its predictions."""
    root, _ = seeds.copy(tmp_path, "chain")
    _params(root, {"test/a": {"value": "new"}})
    no_target = {
        row["stage"]: _seen(row, row["waits_on"]) for row in _api_rows(root, run_mode=True)
    }
    every = ("test/a", "test/b", "test/c")
    named = _prediction(root, targets=every, run_mode=True)
    predicted = _prediction(root)
    for rows in (*predicted.values(), *named.values(), no_target):
        assert rows["test/b"] == Seen("waits", None, ["test/a"])
        assert rows["test/c"] == Seen("waits", None, ["test/b"])
        assert rows["test/a"].outcome == "run"
    assert all(rows == no_target for rows in named.values()), (no_target, dict(named))
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        copied = pathlib.Path(scratch) / "project"
        shutil.copytree(root, copied, symlinks=True)
        assert_agree(named, _run(copied, targets=every, run_mode=True))
    assert_agree(predicted, _run(root))


@pytest.mark.parametrize(
    "surfaces",
    _cases(
        "test_a_lock_that_cannot_be_read_fails_that_stage_alone",
        [pytest.param(id="a_directory_at_the_lock")],
    ),
)
def test_a_lock_that_cannot_be_read_fails_that_stage_alone(
    tmp_path: pathlib.Path, seeds: _Seeds, surfaces: tuple[str, ...]
) -> None:
    """A directory where test/b's lock belongs: every surface the case reads (``_cases``) names
    test/b cannot_run with no run key, test/a skip, and test/c waiting on test/b. The run skips
    test/a, fails test/b alone with the read's error, and blocks test/c behind it."""
    root, run_keys = seeds.copy(tmp_path, "chain")
    key = run_keys["test/a"]
    path = lock.StageLock("test/b", root / ".pivot" / "stages").path
    path.unlink()
    path.mkdir()
    predicted = _prediction(root, surfaces=surfaces)
    for surface, rows in predicted.items():
        assert rows == {
            "test/a": Seen("skip", key, []),
            "test/b": Seen("cannot_run", None, []),
            "test/c": Seen("waits", None, ["test/b"]),
        }, surface
    error = f"{os.strerror(errno.EISDIR)}: {path}"
    ran = _run(root)
    assert isinstance(ran, _Ran)
    # Not `assert_agree`: its replay for test/c seeds test/b, which cannot run
    assert ran == {"test/a": Seen("skip", key, []), "test/b": Seen("cannot_run", None, [])}
    completed = {event["stage"]: event for event in ran.events if event["type"] == "stage_complete"}
    assert completed["test/b"]["reason"] == error
    _reason(predicted, "test/b", completed["test/b"]["reason"])
    assert (completed["test/c"]["status"], completed["test/c"]["reason"]) == (
        "blocked",
        "upstream 'test/b' failed",
    )
    assert "test/c" not in {
        event["stage"] for event in ran.events if event["type"] == "stage_start"
    }


def _lost_directory(root: pathlib.Path, stage: str) -> None:
    """Remove ``stage``'s directory output from the disk, and every object from the cache."""
    with _loaded(root) as pipeline:
        output = helpers.get_output_path(stage, pipeline=pipeline)
    shutil.rmtree(output)
    shutil.rmtree(root / ".pivot/cache/files")


def _helper_plan_params_changed(
    root: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    _params(root, {"test/plan": {"value": "a c"}})


def _helper_plan_output_lost(
    root: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    _lost_directory(root, "test/plan")


def _helper_plan_output_lost_on_remote(
    root: pathlib.Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    _helper_remote_holds_row(root, request, monkeypatch)
    _lost_directory(root, "test/plan")


@pytest.mark.parametrize(
    ("producer", "recovery", "instances", "surfaces"),
    _cases(
        "test_a_mapped_stage_whose_producer_is_not_current_waits",
        [
            pytest.param(
                _helper_plan_params_changed,
                None,
                {"test/read@a": "skip", "test/read@c": "run"},
                id="params_changed",
            ),
            pytest.param(
                _helper_plan_output_lost,
                "pull_outputs",
                {"test/read@a": "skip", "test/read@b": "skip"},
                id="output_lost",
            ),
            pytest.param(
                _helper_plan_output_lost_on_remote,
                "pull_outputs",
                {"test/read@a": "skip", "test/read@b": "skip"},
                id="output_lost_on_remote",
            ),
        ],
    ),
)
def test_a_mapped_stage_whose_producer_is_not_current_waits(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    producer: Callable[[pathlib.Path, pytest.FixtureRequest, pytest.MonkeyPatch], None],
    recovery: str | None,
    instances: dict[str, str],
    surfaces: tuple[str, ...],
) -> None:
    """The skip decision runs test/plan: its params changed, or its directory output is gone
    from the disk and the cache, also where a remote holds that output and its run-cache row,
    so a pull would restore it. A run never pulls: it runs test/plan, then expands test/read. So
    every surface the case reads (``_cases``) gives test/read `waits` on test/plan and lists none
    of its instances, and `pivot status` names the pull as test/plan's recovery where a pull
    would restore it.

    Each instance depends on its own file alone: test/read@a, whose file test/plan writes again
    with the bytes test/read@a's lock records, skips, as does test/read@b where test/plan's params
    stay, and test/read@c, whose file only the changed params make, runs. The run gives each
    stage that outcome, the leave-out run gives each the same outcome at the run key the run
    reports, and the decision after the run skips each stage at that key."""
    root, _ = seeds.copy(tmp_path, "mapped")
    producer(root, request, monkeypatch)
    predicted = _prediction(root, surfaces=surfaces)
    _outcome(predicted, {"test/plan": "run", "test/read": "waits"})
    for rows in predicted.values():
        assert rows["test/read"] == Seen("waits", None, ["test/plan"])
    assert isinstance(predicted, _Predicted)
    assert predicted.rows["status"]["test/read"]["status"] == "not_expanded"
    plan = predicted.rows["status"]["test/plan"]
    assert (plan["recovery"] if "recovery" in plan else None) == recovery
    ran = _run(root)
    assert_agree(predicted, ran)
    expected = {
        stage: Seen(outcome, ran[stage].run_key, [])
        for stage, outcome in {"test/plan": "run", **instances}.items()
    }
    assert ran == expected
    assert predicted.leave_out_ran == expected
    after = _api_rows(root)
    assert [row["stage"] for row in after] == list(expected)
    assert {row["stage"]: _seen(row, row["waits_on"]) for row in after} == {
        stage: Seen("skip", seen.run_key, []) for stage, seen in expected.items()
    }


def _helper_mapped_current(seeds: _Seeds, tmp_path: pathlib.Path) -> pathlib.Path:
    root, _ = seeds.copy(tmp_path, "mapped")
    return root


def _helper_mapped_directory_gone(seeds: _Seeds, tmp_path: pathlib.Path) -> pathlib.Path:
    """The mapped project, test/plan's directory output gone from the disk alone."""
    root, _ = seeds.copy(tmp_path, "mapped")
    with _loaded(root) as pipeline:
        shutil.rmtree(helpers.get_output_path("test/plan", pipeline=pipeline))
    return root


def _helper_mapped_local_row(seeds: _Seeds, tmp_path: pathlib.Path) -> pathlib.Path:
    """The mapped project, run again at test/plan's params c d, then given its own back."""
    root, _ = seeds.copy(tmp_path, "mapped")
    _params(root, {"test/plan": {"value": "c d"}})
    _seed(root)
    _params(root, {"test/plan": {"value": "a b"}})
    return root


@pytest.mark.parametrize(
    ("producer", "outcome", "instance", "surfaces"),
    _cases(
        "test_a_mapped_stage_whose_producer_is_current_or_restored_from_a_row_is_expanded",
        [
            pytest.param(_helper_mapped_current, "skip", "skip", id="current"),
            pytest.param(_helper_mapped_directory_gone, "restore", "skip", id="restore"),
            pytest.param(_helper_mapped_local_row, "run_cache", "run_cache", id="row"),
        ],
    ),
)
def test_a_mapped_stage_whose_producer_is_current_or_restored_from_a_row_is_expanded(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    producer: Callable[[_Seeds, pathlib.Path], pathlib.Path],
    outcome: str,
    instance: str,
    surfaces: tuple[str, ...],
) -> None:
    """test/plan's outcome brings it up to date without running it (skip; restore, its
    directory output gone from the disk alone; run_cache): every surface the case reads
    (``_cases``), the RPC of a client's engine included, decides each instance of test/read as
    the run does.

    Each instance depends on its own file alone, which test/plan's outcome leaves, or brings
    back, with the bytes of the seed's run. Where the seed's locks stand, test/read@a and
    test/read@b skip, the restored directory included. In the row case the run at params c d
    removed both instances, their locks and outputs, as no longer in the plan, and left the
    seed's local rows and objects: each instance is restored from its row. The run and the
    leave-out run give each stage that outcome, every surface names it at the run key the run
    reports, and the decision after the run skips each stage at that key."""
    root = producer(seeds, tmp_path)
    predicted = _prediction(root, surfaces=surfaces)
    outcomes = {"test/plan": outcome, "test/read@a": instance, "test/read@b": instance}
    _outcome(predicted, outcomes)
    assert isinstance(predicted, _Predicted)
    ran = _run(root)
    assert_agree(predicted, ran)
    expected = {stage: Seen(decided, ran[stage].run_key, []) for stage, decided in outcomes.items()}
    assert ran == expected
    assert None not in {seen.run_key for seen in expected.values()}
    assert predicted.leave_out_ran == expected
    after = _api_rows(root)
    assert [row["stage"] for row in after] == list(expected)
    assert {row["stage"]: _seen(row, row["waits_on"]) for row in after} == {
        stage: Seen("skip", seen.run_key, []) for stage, seen in expected.items()
    }


@pytest.mark.parametrize(
    "surfaces",
    _cases(
        "test_a_stage_reading_a_path_a_waiting_mapped_stage_may_remove_waits_on_it",
        [pytest.param(id="producer_params_changed")],
    ),
)
def test_a_stage_reading_a_path_a_waiting_mapped_stage_may_remove_waits_on_it(
    tmp_path: pathlib.Path, seeds: _Seeds, surfaces: tuple[str, ...]
) -> None:
    """test/plan's params go from keys a, b and x to a and b, so it runs, and its new listing is
    known only once it has run: test/pack, mapped over its files, waits. test/use, mapped over the
    files of test/names, which is current, expands into test/use@k, which comes after test/pack
    in the order and reads, with no producer, the file test/pack@x's lock records
    (``_REMOVABLE``). With one worker the run runs test/plan, expands test/pack, removing
    test/pack@x, and fails test/use@k, whose input is gone; with more, test/use@k can settle
    first and skip. So every surface the case reads (``_cases``) gives test/use@k `waits` on
    test/pack, whose expansion can remove that file, and no run key. Once test/pack has run, the
    decision of test/use@k is the run's (`cannot_run`), and a run of test/use@k alone refuses
    before any stage, its input gone."""
    root, _ = seeds.copy(tmp_path, "removable")
    _params(root, {"test/plan": {"value": "a b"}, "test/names": {"value": "k"}})
    predicted = _prediction(root, surfaces=surfaces)
    _outcome(
        predicted,
        {"test/plan": "run", "test/names": "skip", "test/pack": "waits", "test/use@k": "waits"},
    )
    for rows in predicted.values():
        assert rows["test/pack"] == Seen("waits", None, ["test/plan"])
        assert rows["test/use@k"] == Seen("waits", None, ["test/pack"])
    ran = _run(root)
    assert ran["test/plan"] == predicted["api"]["test/plan"]
    assert ran["test/use@k"] == Seen("cannot_run", None, [])
    assert isinstance(predicted, _Predicted)
    assert predicted.leave_out_ran is not None
    assert predicted.leave_out_ran["test/use@k"] == ran["test/use@k"]
    before = predicted.before_run
    assert before is not None
    _seed(before, "test/pack")
    after = {row["stage"]: _seen(row, row["waits_on"]) for row in _api_rows(before, ["test/use@k"])}
    assert after["test/use@k"] == ran["test/use@k"]
    refused = _cli(before, "repro", "test/use@k", "--json")
    assert refused.returncode == 1, refused.stdout + refused.stderr
    events = helpers.jsonl_events(refused.stdout)
    assert [event for event in events if event["type"] == "stage_start"] == [], events


@pytest.mark.parametrize(
    "surfaces",
    _cases(
        "test_a_stage_reading_a_path_an_expanded_mapped_stage_keeps_does_not_wait",
        [pytest.param(id="producer_current")],
    ),
)
def test_a_stage_reading_a_path_an_expanded_mapped_stage_keeps_does_not_wait(
    tmp_path: pathlib.Path, seeds: _Seeds, surfaces: tuple[str, ...]
) -> None:
    """The control of the test above: test/plan is current, so test/pack expands over keys a, b
    and x and keeps test/pack@x. test/use@k, reading the file test/pack@x's lock records, waits
    on nothing: every surface the case reads (``_cases``) skips it, as the run does, and every
    other stage too."""
    root, _ = seeds.copy(tmp_path, "removable")
    predicted = _prediction(root, surfaces=surfaces)
    stages = ("test/plan", "test/names", "test/pack@a", "test/pack@b", "test/pack@x", "test/use@k")
    _outcome(predicted, dict.fromkeys(stages, "skip"))
    assert_agree(predicted, _run(root))


def _reader_changed(root: pathlib.Path) -> None:
    """Change test/use's code, so no run of test/use@k matches it: a run sends it to a worker."""
    path = root / "pipeline.py"
    code = path.read_text()
    assert "return raw + seen" in code
    path.write_text(code.replace("return raw + seen", "return seen + raw"))


def _helper_plan_invalid(root: pathlib.Path) -> None:
    _params(root, {"test/plan": {"value": {}}, "test/names": {"value": "k"}})


def _helper_plan_current(root: pathlib.Path) -> None:
    del root


def _helper_plan_restore_fails(root: pathlib.Path) -> None:
    """test/plan's lock matches and its directory output is gone from the workspace. The cache
    holds its listing, readable, and the object of its file x.txt, which this user cannot read.
    A restore copies each file (``cache.checkout_mode: [copy]``), so test/plan is decided
    `restore`, and its restore fails after the decision."""
    files = root / ".pivot/cache/files"
    (record,) = shared._lock_data(root, "test/plan")["output_hashes"].values()
    assert types.is_dir_hash(record)
    (entry,) = [
        entry
        for entry in listing.read(None, record, files, view=disk.DISK, published=None)["files"]
        if entry["relpath"] == "x.txt"
    ]
    cache.get_cache_path(files, entry["hash"]).chmod(0)
    with _loaded(root) as pipeline:
        shutil.rmtree(helpers.get_output_path("test/plan", pipeline=pipeline))
    config = root / ".pivot/config.yaml"
    settings = yaml.safe_load(config.read_text())
    settings["cache"] = {"checkout_mode": ["copy"]}
    config.write_text(yaml.safe_dump(settings))


_PLAN_FAILS = {"test/plan": "cannot_run", "test/names": "skip", "test/use@k": "run"}


@pytest.mark.parametrize(
    ("pipeline", "arrange", "waiting", "decided", "surfaces"),
    _cases(
        "test_a_stage_reading_a_path_of_a_mapped_stage_the_run_never_expands_is_decided_as_it_runs",
        [
            pytest.param(
                "removable",
                _helper_plan_invalid,
                {"test/pack": Seen("waits", None, ["test/plan"])},
                _PLAN_FAILS,
                id="producer_cannot_run",
            ),
            pytest.param(
                "removable_mid",
                _helper_plan_invalid,
                {
                    "test/mid": Seen("waits", None, ["test/plan"]),
                    "test/pack": Seen("waits", None, ["test/mid"]),
                },
                _PLAN_FAILS,
                id="through_a_stage_that_waits",
            ),
            pytest.param(
                "removable_wrap",
                _helper_plan_invalid,
                {
                    "test/pack": Seen("waits", None, ["test/plan"]),
                    "test/wrap": Seen("waits", None, ["test/pack"]),
                },
                _PLAN_FAILS,
                id="through_a_mapped_stage_that_waits",
            ),
            pytest.param(
                "removable",
                _helper_plan_restore_fails,
                {"test/pack": Seen("waits", None, ["test/plan"])},
                {"test/plan": "restore", "test/names": "skip", "test/use@k": "run"},
                id="producer_step_fails",
                marks=pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 file"),
            ),
            pytest.param(
                "removable",
                _helper_plan_current,
                {},
                {
                    "test/plan": "skip",
                    "test/pack@a": "skip",
                    "test/pack@b": "skip",
                    "test/pack@x": "skip",
                    "test/names": "skip",
                    "test/use@k": "run",
                },
                id="producer_current",
            ),
        ],
    ),
)
def test_a_stage_reading_a_path_of_a_mapped_stage_the_run_never_expands_is_decided_as_it_runs(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    pipeline: str,
    arrange: Callable[[pathlib.Path], None],
    waiting: dict[str, Seen],
    decided: dict[str, str],
    surfaces: tuple[str, ...],
) -> None:
    """test/plan cannot run (its params do not validate), or its restore fails after its
    decision. With `--keep-going` the run fails it and blocks each stage and mapped stage that
    waits on it, directly or through others that wait: test/mid, a stage between it and
    test/pack, or test/pack under test/wrap, which is mapped over test/pack's instances. So the
    run never expands test/pack or test/wrap, nor removes an instance of either. test/use@k reads
    the file that instance x of the last of them holds from an earlier run, and its code changed,
    so the run runs it. Every surface the case reads (``_cases``) shows each stage and mapped
    stage that waits as `waits`, with no run key, and test/use@k as the run decides it, at the
    run's key: no `waits` on a mapped stage the run never expands. The dry run lists each mapped
    stage the run blocks as one it blocks, naming what it waits on. In the control test/plan is
    current, so test/pack expands and keeps test/pack@x, and every surface agrees with the run."""
    root, _ = seeds.copy(tmp_path, pipeline)
    arrange(root)
    _reader_changed(root)
    predicted = _prediction(root, extra=("--keep-going",), surfaces=surfaces)
    ran = _run(root, extra=("--keep-going",))
    assert isinstance(ran, _Ran)
    assert {name: seen.outcome for name, seen in ran.items()} == decided
    assert ran["test/use@k"].run_key is not None
    blocked = {
        event["stage"]
        for event in ran.events
        if event["type"] == "stage_complete" and event["status"] == "blocked"
    }
    assert blocked == set(waiting)
    assert isinstance(predicted, _Predicted)
    shown_blocked = {name for name, row in predicted.rows["dry_run"].items() if "waits_on" in row}
    assert shown_blocked == {
        name for name in blocked if predicted.rows["status"][name]["status"] == "not_expanded"
    }
    for surface, rows in predicted.items():
        assert rows == {**ran, **waiting}, surface


@pytest.mark.parametrize(
    "surfaces",
    _cases(
        "test_a_prediction_refuses_a_hidden_module_where_its_run_sends_that_reader_to_a_worker",
        [pytest.param(id="json_py_in_the_project")],
    ),
)
def test_a_prediction_refuses_a_hidden_module_where_its_run_sends_that_reader_to_a_worker(
    tmp_path: pathlib.Path, seeds: _Seeds, surfaces: tuple[str, ...]
) -> None:
    """The first case of the test above, with a project file that hides a module Pivot's
    workers import (`json.py`). With `--keep-going` the run fails test/plan and blocks test/pack.
    It then sends test/use@k to a worker, and the pool start refuses that file before test/use@k
    starts. Each prediction of that run the case reads (``_cases``) decides test/use@k `run` and
    refuses with the run's exit code and error; the leave-out dry run and its run do the same.
    Each run starts from a copy of its own."""
    root, _ = seeds.copy(tmp_path, "removable")
    _helper_plan_invalid(root)
    _reader_changed(root)
    (root / "json.py").write_text("")
    predictions = {
        ("repro", "--keep-going", "--json"): {
            "dry_run": ("repro", "--keep-going", "--dry-run", "--json"),
            "dry_run_text": ("repro", "--keep-going", "--dry-run"),
            "explain_text": ("repro", "--keep-going", "--explain"),
        },
        ("repro", "--all", "--keep-going", "--json"): {
            "leave_out": ("repro", "--all", "--keep-going", "--dry-run", "--json"),
        },
    }
    read = {
        run: [args for surface, args in commands.items() if surface in surfaces]
        for run, commands in predictions.items()
        if not commands.keys().isdisjoint(surfaces)
    }
    assert read != {}
    for run, predicted in read.items():
        copied = pathlib.Path(tempfile.mkdtemp(dir=root.parent)) / "project"
        shutil.copytree(root, copied, symlinks=True)
        ran = _Ran(_cli(copied, *run))
        refusal = keep_going_agreement._error(ran.stderr, (root, copied))
        assert ran.returncode == 1, ran.stderr
        assert "json.py" in refusal, ran.stderr
        started = [event["stage"] for event in ran.events if event["type"] == "stage_start"]
        assert "test/use@k" not in started, ran.events
        for args in predicted:
            proc = _cli(root, *args)
            shown = (proc.returncode, keep_going_agreement._error(proc.stderr, (root, copied)))
            assert shown == (1, refusal), (args, proc.stdout + proc.stderr)


_FINDER_BODY = "VALUE = 1\n"
_FINDER_REFUSAL = (
    "imports user module 'gen_mod' in its body, but pipeline discovery did not load it"
)
_FINDER_USE = """\
from pivot import Pipeline, stage


@stage
def use() -> str:
    import gen_mod

    return str(gen_mod.VALUE)


with Pipeline("p") as pipeline:
    use()
"""
_FINDER_STAGE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Made(TypedDict):
    pkg: Annotated[dict[str, str], directory]
    note: str


@stage
def u(raw: str) -> Made:
    return {"pkg": {"__init__.py": "VALUE = 1\\n"}, "note": raw.upper()}


@stage
def s(note: str) -> str:
    import gen_mod

    return note + str(gen_mod.VALUE)


with Pipeline("p") as pipeline:
    made = u(pipeline.input("seed.txt"))
    s(made.note)
"""
_FINDER_NAMED = """\
from typing import Annotated, TypedDict

import gen_mod
from pivot import Pipeline, directory, stage


class Made(TypedDict):
    pkg: Annotated[dict[str, str], directory]
    note: str


@stage
def u(raw: str) -> Made:
    return {"pkg": {"__init__.py": "VALUE = 1\\n"}, "note": raw.upper()}


@stage
def s(note: str) -> str:
    return note + str(gen_mod.VALUE)


with Pipeline("p") as pipeline:
    made = u(pipeline.input("seed.txt"))
    s(made.note)
"""
# p/use writes its output with a writer whose first save imports gen_ext, so each worker does
_FINDER_WRITER = """\
import dataclasses
import pathlib
from typing import Annotated, ClassVar

from pivot import Pipeline, loaders, stage


@dataclasses.dataclass(frozen=True)
class Noted(loaders.Writer[str]):
    imports_on_save: ClassVar[frozenset[str]] = frozenset({"gen_ext"})

    def save(self, data: str, path: pathlib.Path) -> None:
        path.write_text(data)


@stage
def use(raw: str) -> Annotated[str, Noted()]:
    return raw.upper()


with Pipeline("p") as pipeline:
    use(pipeline.input("seed.txt"))
"""
_FINDER_MAPPED_CUT = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"g.txt": "g"}


@stage
def cut(entry: str) -> Annotated[dict[str, str], directory]:
    return {"gen_mod/__init__.py": "VALUE = 1\\n"}


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()))
"""
_FINDER_UNMAPPED_CUT = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"g.txt": "g"}


@stage
def cut() -> str:
    return "unmapped\\n"


@stage
def use(note: str) -> str:
    try:
        import gen_mod
    except ImportError:
        return "absent"
    return note + str(gen_mod.VALUE)


with Pipeline("p") as pipeline:
    plan()
    use(cut())
"""
# The program that runs Pivot holds gen_mod from a library file that no worker's sys.path
# reaches; neither a worker nor an interpreter that checks a worker's imports holds it
_HELD_STARTUP = """\
import importlib.util
import os
import sys

if len(sys.orig_argv) > 1 and os.path.basename(sys.orig_argv[1]) == "pivot":
    spec = importlib.util.spec_from_file_location("gen_mod", {path!r})
    held = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(held)
    sys.modules["gen_mod"] = held
"""
# setuptools' finder with a table of `pathlib.Path`s, a form Pivot does not read, from which the
# finder answers as it does from strings
_UNREAD_STARTUP = """\
import pathlib
import sys

_unread = sys.modules[{module!r}]
_unread.MAPPING = {{name: pathlib.Path(path) for name, path in _unread.MAPPING.items()}}
"""
# The directory of a test's own that its project is copied into
_SEEDED = "seeded"


def _finder_root(directory: pathlib.Path) -> pathlib.Path:
    """The root of the project a finder test copies into its ``directory``."""
    return directory / _SEEDED / "project"


def _finder_startup(monkeypatch: pytest.MonkeyPatch, directory: pathlib.Path, text: str) -> None:
    """Write the ``sitecustomize`` ``text`` in ``directory``'s ``startup`` directory, first on the
    ``PYTHONPATH`` of each command this test starts, so every interpreter runs it: each `pivot`
    command's, its workers' and each interpreter it starts to check a worker's imports."""
    startup = directory / "startup"
    startup.mkdir(exist_ok=True)
    (startup / "sitecustomize.py").write_text(text)
    held = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(startup), held]) if held else str(startup)
    )


def _module_from(name: str, path: pathlib.Path) -> ModuleType:
    """Module ``name``, loaded from the file ``path``."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _helper_setuptools_finder(
    monkeypatch: pytest.MonkeyPatch,
    directory: pathlib.Path,
    module: str,
    *,
    unread: bool = False,
    held: bool = False,
) -> None:
    """setuptools' editable finder as the installed setuptools writes it (``editable_finders``),
    its table mapping ``gen_mod`` to the project file ``module`` without its suffix, or to its
    package's directory: installed in this process for the project of ``directory``
    (``_finder_root``), and in every interpreter a command starts for the project that
    interpreter starts in. With ``unread``, the table holds `pathlib.Path`s
    (``_UNREAD_STARTUP``). With ``held``, this process and each `pivot` command hold module
    ``gen_mod`` from a library file outside every ``sys.path`` (``_HELD_STARTUP``)."""
    file = pathlib.PurePosixPath(module)
    relpath = str(file.parent if file.name == "__init__.py" else file.with_suffix(""))
    path = _finder_root(directory) / relpath
    finder = editable_finders.install_setuptools(monkeypatch, "gen", {"gen_mod": str(path)})
    text = editable_finders.setuptools_site(
        directory / "startup" / "site-packages", "gen", {"gen_mod": relpath}, under_cwd=True
    )
    if unread:
        monkeypatch.setattr(finder, "MAPPING", {"gen_mod": path})
        text += _UNREAD_STARTUP.format(module=editable_finders.setuptools_module("gen"))
    if held:
        library = directory / "held" / "site-packages" / "gen_mod.py"
        library.parent.mkdir(parents=True)
        library.write_text("VALUE = 2\n")
        text += _HELD_STARTUP.format(path=str(library))
        monkeypatch.setitem(sys.modules, "gen_mod", _module_from("gen_mod", library))
    _finder_startup(monkeypatch, directory, text)


def _helper_editables_finder(
    monkeypatch: pytest.MonkeyPatch, directory: pathlib.Path, module: str
) -> None:
    """The ``editables`` package's finder (``editable_finders``), mapping ``gen_mod`` to the
    project file ``module``: installed in this process for the project of ``directory``
    (``_finder_root``), and in every interpreter a command starts for the project that
    interpreter starts in."""
    editable_finders.install_editables(
        monkeypatch, "gen", {"gen_mod": str(_finder_root(directory) / module)}
    )
    site = editable_finders.editables_site(
        directory / "startup" / "site-packages", "gen", {"gen_mod": module}, under_cwd=True
    )
    _finder_startup(monkeypatch, directory, site)


class _Finder(NamedTuple):
    """The editable finder a test installs: its kind, which keys the projects seeded with it
    installed (``_seeded``), and ``install``, given the project file it maps ``gen_mod`` to."""

    kind: str
    install: Callable[[str], None]


class _FinderProject(NamedTuple):
    """A project of a finder test: its root, the options of its run, and the file of the module
    the finder maps, relative to the root."""

    root: pathlib.Path
    extra: tuple[str, ...]
    module: str


@pytest.fixture(scope="module")
def finder_projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "skip-decision-finder-projects")


def _seeded(
    projects: helpers.SharedProjects,
    directory: pathlib.Path,
    finder: _Finder,
    form: str,
    build: Callable[[pathlib.Path], object],
) -> pathlib.Path:
    """A copy into ``directory`` (``_finder_root``) of the project ``build`` makes, built once
    for each kind of finder (``projects``) with that finder installed, as each test installs it
    before it asks; the copy's root. A copy maps the finder's names to its own files: each
    interpreter makes the finder's table for the project it starts in."""
    root, _ = projects.git_project(f"finder-{finder.kind}-{form}", build, directory / _SEEDED)
    return root


def _committed(root: pathlib.Path, message: str) -> None:
    """Commit every file of the project at ``root`` in git."""
    for args in (("git", "add", "-A"), ("git", "commit", "-qm", message)):
        helpers.ok(helpers.run_cli(root, _home(root), *args))


def _seed_at_start(directory: pathlib.Path) -> None:
    """p/use, which imports ``gen_mod`` in its body, and src/gen_mod.py, tracked; committed."""
    root, _ = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_FINDER_USE)
    (root / "src").mkdir()
    (root / "src/gen_mod.py").write_text(_FINDER_BODY)
    helpers.ok(_cli(root, "track", "src/gen_mod.py"))
    _committed(root, "tracked")


def _helper_at_start(
    projects: helpers.SharedProjects, directory: pathlib.Path, finder: _Finder, changed: bool
) -> _FinderProject:
    """p/use imports ``gen_mod`` in its body, which ``finder`` alone maps, to src/gen_mod.py, a
    tracked file outside ``sys.path`` (``_seed_at_start``, copied by ``_seeded``). Where
    ``changed``, the file is deleted, so the start of `pivot repro --checkout-missing` restores it
    before any stage."""
    module = "src/gen_mod.py"
    finder.install(module)
    root = _seeded(projects, directory, finder, "at-start", _seed_at_start)
    if changed:
        (root / module).unlink()
    return _FinderProject(root, ("--checkout-missing",), module)


def _seed_by_stage(
    directory: pathlib.Path, *, code: str = _FINDER_STAGE, locked: bool = False
) -> None:
    """``code``'s p/u and p/s: p/u run, then its package ``pkg`` moved out of the project, to
    ``held-pkg`` beside it; with ``locked``, p/s committed while ``gen_mod`` was found nowhere,
    so its lock and manifest-cache row name it by name, absent."""
    root, _ = helpers.git_project(directory)
    (root / "data/raw").mkdir(parents=True)
    (root / "data/raw/seed.txt").write_text("seed\n")
    (root / "pipeline.py").write_text(code)
    _seed(root, "p/u")
    os.rename(root / "data/p/u/pkg", directory / "held-pkg")
    if locked:
        (root / "data/p/s.txt").write_text("x")
        helpers.ok(_cli(root, "commit", "p/s"))


def _by_stage(root: pathlib.Path, changed: bool, module: str) -> _FinderProject:
    """The project of ``_seed_by_stage`` at ``root``: where ``changed``, ``pkg`` stays away, so
    the run's p/u restores it before p/s's turn; else it is put back."""
    if not changed:
        os.rename(root.parent / "held-pkg", root / "data/p/u/pkg")
    return _FinderProject(root, (), module)


def _helper_by_stage(
    projects: helpers.SharedProjects, directory: pathlib.Path, finder: _Finder, changed: bool
) -> _FinderProject:
    """p/s imports ``gen_mod`` in its body, which ``finder`` alone maps, to package ``pkg``, the
    directory output of p/u (``_seed_by_stage``, copied by ``_seeded``; ``_by_stage``)."""
    module = "data/p/u/pkg/__init__.py"
    finder.install(module)
    root = _seeded(projects, directory, finder, "by-stage", _seed_by_stage)
    return _by_stage(root, changed, module)


def _helper_behind_a_lock(
    projects: helpers.SharedProjects, directory: pathlib.Path, finder: _Finder, changed: bool
) -> _FinderProject:
    """``_helper_by_stage`` where p/s's lock and manifest-cache row name ``gen_mod`` by name,
    absent (``_seed_by_stage`` with ``locked``). Built in place, not copied: the row records its
    source's provenance, which a copy of the project at another path does not match, so a copy's
    prediction would take no hit and never re-ask the row's lookup."""
    del projects
    module = "data/p/u/pkg/__init__.py"
    finder.install(module)
    (directory / _SEEDED).mkdir()
    _seed_by_stage(directory / _SEEDED, locked=True)
    return _by_stage(_finder_root(directory), changed, module)


def _helper_named_by_stage(
    projects: helpers.SharedProjects, directory: pathlib.Path, finder: _Finder, changed: bool
) -> _FinderProject:
    """``_helper_by_stage`` where p/s reads by name the ``gen_mod`` that ``pipeline.py`` imports
    (``_FINDER_NAMED``)."""
    module = "data/p/u/pkg/__init__.py"
    finder.install(module)
    build = functools.partial(_seed_by_stage, code=_FINDER_NAMED)
    root = _seeded(projects, directory, finder, "named-by-stage", build)
    return _by_stage(root, changed, module)


def _seed_with_an_instance(directory: pathlib.Path) -> None:
    """p/cut, mapped over p/plan's ``g.txt``, wrote package ``gen_mod`` into the output of its
    instance p/cut@g; then p/cut is no longer mapped, so a run's start removes that old instance,
    and p/use, which reads p/cut's output, imports ``gen_mod`` in its body, returning "absent"
    where no module is found. The unmapped p/cut is committed by hand, so the run decides p/use
    after it. A package ``gen_mod`` stands in edsrc too, outside every path the run removes."""
    root, _ = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_FINDER_MAPPED_CUT)
    _seed(root)
    assert (root / "data/p/cut@g/gen_mod/__init__.py").is_file()
    (root / "edsrc/gen_mod").mkdir(parents=True)
    (root / "edsrc/gen_mod/__init__.py").write_text(_FINDER_BODY)
    (root / "pipeline.py").write_text(_FINDER_UNMAPPED_CUT)
    (root / "data/p/cut.txt").write_text("unmapped\n")
    helpers.ok(_cli(root, "commit", "p/cut"))
    _committed(root, "unmapped")


def _helper_with_an_instance(
    projects: helpers.SharedProjects, directory: pathlib.Path, finder: _Finder, changed: bool
) -> _FinderProject:
    """The project of ``_seed_with_an_instance`` (copied by ``_seeded``). Where ``changed``,
    ``finder`` maps ``gen_mod`` into p/cut@g's output, which the run's start removes; else to
    edsrc's package."""
    module = "data/p/cut@g/gen_mod/__init__.py" if changed else "edsrc/gen_mod/__init__.py"
    finder.install(module)
    root = _seeded(projects, directory, finder, "with-an-instance", _seed_with_an_instance)
    return _FinderProject(root, (), module)


def _assert_finder_row(
    project: _FinderProject, decided: Mapping[str, str], refusal: str = _FINDER_REFUSAL
) -> None:
    """Every surface predicts the run of ``project`` (``_prediction``), leaving the module's file
    as it stood, and decides each stage as the run does (``assert_agree``). The run decides each
    stage as ``decided`` names, and refuses each stage it cannot run with ``refusal``: by default
    that over its body import."""
    stood = os.path.lexists(project.root / project.module)
    predicted = _prediction(project.root, extra=project.extra)
    assert os.path.lexists(project.root / project.module) == stood, "a prediction wrote"
    ran = _run(project.root, extra=project.extra)
    assert isinstance(ran, _Ran)
    assert {name: seen.outcome for name, seen in ran.items()} == decided, ran.events
    for event in ran.events:
        if event["type"] == "stage_complete" and event.get("outcome") == "cannot_run":
            assert refusal in event["reason"], event
    assert_agree(predicted, ran)


_RESTORED_BY_A_STAGE = {"p/u": "restore", "p/s": "cannot_run"}
_PRESENT_FOR_A_STAGE = {"p/u": "skip", "p/s": "cannot_run"}


@pytest.mark.parametrize(
    ("build", "changed", "decided"),
    [
        pytest.param(_helper_at_start, True, {"p/use": "cannot_run"}, id="restored_at_start"),
        pytest.param(_helper_at_start, False, {"p/use": "cannot_run"}, id="present_at_start"),
        pytest.param(_helper_by_stage, True, _RESTORED_BY_A_STAGE, id="restored_by_a_stage"),
        pytest.param(_helper_by_stage, False, _PRESENT_FOR_A_STAGE, id="present_for_a_stage"),
        pytest.param(
            _helper_behind_a_lock, True, _RESTORED_BY_A_STAGE, id="restored_behind_a_lock"
        ),
        pytest.param(
            _helper_behind_a_lock, False, _PRESENT_FOR_A_STAGE, id="present_behind_a_lock"
        ),
        pytest.param(
            _helper_with_an_instance,
            True,
            {"p/plan": "skip", "p/cut": "skip", "p/use": "run"},
            id="removed_with_an_instance",
        ),
        pytest.param(
            _helper_with_an_instance,
            False,
            {"p/plan": "skip", "p/cut": "skip", "p/use": "cannot_run"},
            id="kept_outside_the_instance",
        ),
    ],
)
def test_a_module_setuptools_editable_finder_maps_is_found_as_its_run_finds_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    finder_projects: helpers.SharedProjects,
    build: Callable[[helpers.SharedProjects, pathlib.Path, _Finder, bool], _FinderProject],
    changed: bool,
    decided: dict[str, str],
) -> None:
    """A stage imports ``gen_mod`` in its body, which setuptools' editable finder alone maps to
    a project file. Where ``changed``, the run restores that file before the stage: at its start
    (`--checkout-missing`), by p/u's restore, or by p/u's restore where p/s's lock names
    ``gen_mod`` by name, absent; or it removes the file with an old instance. Every surface reads
    the finder's table and resolves the files the finder tries through its view of those writes,
    so it decides each stage as the run does (``_assert_finder_row``): the run refuses the stage
    once the file stands, and runs it once the removal ran. Each control keeps the file as it
    stands, outside every restore and removal, and every surface refuses the stage as the run
    does."""
    finder = _Finder(
        "setuptools", functools.partial(_helper_setuptools_finder, monkeypatch, tmp_path)
    )
    _assert_finder_row(build(finder_projects, tmp_path, finder, changed), decided)


_WORKER_REFUSAL = "in this process, but a worker would import"


@pytest.mark.parametrize(
    ("changed", "decided"),
    [
        pytest.param(True, _RESTORED_BY_A_STAGE, id="restored_by_a_stage"),
        pytest.param(False, _PRESENT_FOR_A_STAGE, id="present_for_a_stage"),
    ],
)
def test_a_held_module_setuptools_editable_finder_maps_is_placed_for_a_worker_as_its_run_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    finder_projects: helpers.SharedProjects,
    changed: bool,
    decided: dict[str, str],
) -> None:
    """The program that runs Pivot (this process, and each `pivot` command) holds ``gen_mod``
    from a library file that no worker's ``sys.path`` reaches, and p/s reads it by name, while
    setuptools' editable finder alone maps ``gen_mod`` to p/u's package, which a worker would
    import (``_helper_named_by_stage``). Where ``changed``, p/u's restore brings the package back
    before p/s's turn: the run's lookup of where a worker would import ``gen_mod`` finds it there
    and refuses p/s, and every surface's same lookup reads the finder's table through its view of
    that restore and refuses p/s as the run does. The control keeps the package on the disk."""
    finder = _Finder(
        "held", functools.partial(_helper_setuptools_finder, monkeypatch, tmp_path, held=True)
    )
    project = _helper_named_by_stage(finder_projects, tmp_path, finder, changed)
    _assert_finder_row(project, decided, refusal=_WORKER_REFUSAL)


def _seed_hiding(directory: pathlib.Path) -> None:
    """p/use, which writes with ``Noted`` (``_FINDER_WRITER``); the project file gen_mod.py at
    the root; and src/gen_mod.py, tracked; committed."""
    root, _ = helpers.git_project(directory)
    (root / "data/raw").mkdir(parents=True)
    (root / "data/raw/seed.txt").write_text("seed\n")
    (root / "pipeline.py").write_text(_FINDER_WRITER)
    (root / "gen_mod.py").write_text(_FINDER_BODY)
    (root / "src").mkdir()
    (root / "src/gen_mod.py").write_text(_FINDER_BODY)
    helpers.ok(_cli(root, "track", "src/gen_mod.py"))
    _committed(root, "tracked")


@pytest.mark.parametrize(
    "changed",
    [pytest.param(True, id="restored_at_start"), pytest.param(False, id="present_at_start")],
)
def test_a_root_file_hiding_a_module_setuptools_editable_finder_maps_is_refused_as_its_run_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    finder_projects: helpers.SharedProjects,
    changed: bool,
) -> None:
    """The project file ``gen_mod.py`` at the root is named like ``gen_mod``, which setuptools'
    editable finder alone maps, to src/gen_mod.py, a tracked file (``_seed_hiding``, copied by
    ``_seeded``). p/use writes with a writer whose first save imports ``gen_ext``, a library
    module that imports ``gen_mod``, so a worker, which starts with the project root first on its
    path, would import the root's file in its place. Where ``changed``, src/gen_mod.py is
    deleted, so the start of `pivot repro --checkout-missing` restores it before the run's pool
    starts: the pool's check then finds ``gen_mod`` through the finder and refuses the whole run.
    So each prediction is held to its run by exit code and error, not by each stage's outcome
    and run key: the dry run, its text and `--explain` to `pivot repro --json`, and the leave-out
    dry run to the leave-out run. Each makes that check asking the finder through its view of the
    restore. Each run starts from a copy of its own. The control keeps src/gen_mod.py on the
    disk."""
    module = "src/gen_mod.py"
    finder = _Finder(
        "setuptools", functools.partial(_helper_setuptools_finder, monkeypatch, tmp_path)
    )
    finder.install(module)
    (tmp_path / "startup" / "site-packages" / "gen_ext.py").write_text("import gen_mod\n")
    root = _seeded(finder_projects, tmp_path, finder, "hiding", _seed_hiding)
    if changed:
        (root / module).unlink()
    restore = ("--checkout-missing",)
    predictions = {
        ("repro", *restore, "--json"): (
            ("repro", *restore, "--dry-run", "--json"),
            ("repro", *restore, "--dry-run"),
            ("repro", *restore, "--explain"),
        ),
        ("repro", "--all", "--keep-going", *restore, "--json"): (
            ("repro", "--all", "--keep-going", *restore, "--dry-run", "--json"),
        ),
    }
    for run, predicted in predictions.items():
        copied = pathlib.Path(tempfile.mkdtemp(dir=root.parent)) / "project"
        shutil.copytree(root, copied, symlinks=True)
        ran = _Ran(_cli(copied, *run))
        refusal = keep_going_agreement._error(ran.stderr, (root, copied))
        assert ran.returncode == 1, ran.stderr
        assert "gen_mod.py would replace module 'gen_mod'" in " ".join(refusal.split()), refusal
        assert (copied / module).is_file(), ran.stderr
        started = [event["stage"] for event in ran.events if event["type"] == "stage_start"]
        assert "p/use" not in started, ran.events
        for args in predicted:
            proc = _cli(root, *args)
            shown = (proc.returncode, keep_going_agreement._error(proc.stderr, (root, copied)))
            assert shown == (1, refusal), (args, proc.stdout + proc.stderr)
    assert os.path.lexists(root / module) != changed, "a prediction wrote"


@pytest.mark.parametrize(
    ("build", "changed", "decided"),
    [
        pytest.param(_helper_at_start, True, {"p/use": "cannot_run"}, id="restored_at_start"),
        pytest.param(_helper_at_start, False, {"p/use": "cannot_run"}, id="present_at_start"),
        pytest.param(_helper_by_stage, True, _RESTORED_BY_A_STAGE, id="restored_by_a_stage"),
        pytest.param(_helper_by_stage, False, _PRESENT_FOR_A_STAGE, id="present_for_a_stage"),
        pytest.param(
            _helper_with_an_instance,
            True,
            {"p/plan": "skip", "p/cut": "skip", "p/use": "cannot_run"},
            id="removed_with_an_instance",
        ),
        pytest.param(
            _helper_with_an_instance,
            False,
            {"p/plan": "skip", "p/cut": "skip", "p/use": "cannot_run"},
            id="kept_outside_the_instance",
        ),
    ],
)
def test_a_module_the_editables_finder_maps_is_found_as_its_run_finds_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    finder_projects: helpers.SharedProjects,
    build: Callable[[helpers.SharedProjects, pathlib.Path, _Finder, bool], _FinderProject],
    changed: bool,
    decided: dict[str, str],
) -> None:
    """The forms of ``test_a_module_setuptools_editable_finder_maps_is_found_as_its_run_finds_it``
    but the lock's, with the ``editables`` package's finder, which maps ``gen_mod`` to its file
    and answers with that file whether or not it stands, so no lock changes its answer. Every
    surface asks the finder as it is and decides each stage as the run does
    (``_assert_finder_row``): the run refuses the stage in each form, also once the removal ran,
    since the finder still names the file."""
    finder = _Finder(
        "editables", functools.partial(_helper_editables_finder, monkeypatch, tmp_path)
    )
    _assert_finder_row(build(finder_projects, tmp_path, finder, changed), decided)


@pytest.mark.parametrize(
    "changed",
    [pytest.param(True, id="restored_by_a_stage"), pytest.param(False, id="present_for_a_stage")],
)
def test_a_setuptools_finder_table_pivot_does_not_read_is_asked_as_the_disk_stands(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    finder_projects: helpers.SharedProjects,
    changed: bool,
) -> None:
    """setuptools' editable finder, its table of `pathlib.Path`s, a form Pivot does not read,
    maps ``gen_mod`` to p/u's package (``_helper_by_stage``). Every surface completes, with the
    finder's answer as the disk stands before the run. With the package present, that is the
    run's answer, and every surface decides each stage as the run does. Where p/u's restore
    brings the package back, every surface gives p/s the outcome it gives with the module absent,
    `run`, at one run key, while the run refuses p/s: the difference `docs/concepts/caching.md`
    names for such a finder. Every surface decides p/u as the run does."""
    finder = _Finder(
        "unread",
        functools.partial(_helper_setuptools_finder, monkeypatch, tmp_path, unread=True),
    )
    project = _helper_by_stage(finder_projects, tmp_path, finder, changed)
    if not changed:
        _assert_finder_row(project, _PRESENT_FOR_A_STAGE)
        return
    refused = Seen("cannot_run", None, [])
    predicted = _prediction(project.root, unforeseen={"p/s": refused})
    ran = _run(project.root)
    assert isinstance(predicted, _Predicted)
    assert isinstance(ran, _Ran)
    assert ran == {"p/u": ran["p/u"], "p/s": refused}, ran.events
    assert ran["p/u"].outcome == "restore"
    (event,) = [
        event
        for event in ran.events
        if event["type"] == "stage_complete" and event["stage"] == "p/s"
    ]
    assert _FINDER_REFUSAL in event["reason"], event
    (key,) = {rows["p/s"].run_key for rows in predicted.values()}
    assert key is not None
    for surface, rows in predicted.items():
        own = predicted.leave_out_ran if surface == "leave_out" else ran
        assert own is not None
        assert rows == {**own, "p/s": Seen("run", key, [])}, surface


def _helper_shared_cannot_run(root: pathlib.Path) -> None:
    _params(
        root,
        {"test/plan": {"value": "a b"}, "test/xs": {"value": {}}, "test/names": {"value": "k"}},
    )


def _helper_shared_current(root: pathlib.Path) -> None:
    del root


@pytest.mark.parametrize(
    ("arrange", "waiting", "decided", "removed", "surfaces"),
    _cases(
        "test_a_mapped_stage_reading_a_stage_that_cannot_run_waits_and_removes_nothing",
        [
            pytest.param(
                _helper_shared_cannot_run,
                {"test/pack": Seen("waits", None, ["test/xs"])},
                {
                    "test/plan": "skip",
                    "test/xs": "cannot_run",
                    "test/names": "skip",
                    "test/use@k": "run",
                },
                False,
                id="shared_input_cannot_run",
            ),
            pytest.param(
                _helper_shared_current,
                {},
                {
                    "test/plan": "skip",
                    "test/xs": "skip",
                    "test/pack@a": "skip",
                    "test/pack@b": "skip",
                    "test/names": "skip",
                    "test/use@k": "cannot_run",
                },
                True,
                id="shared_input_current",
            ),
        ],
    ),
)
def test_a_mapped_stage_reading_a_stage_that_cannot_run_waits_and_removes_nothing(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    arrange: Callable[[pathlib.Path], None],
    waiting: dict[str, Seen],
    decided: dict[str, str],
    removed: bool,
    surfaces: tuple[str, ...],
) -> None:
    """test/pack is mapped over test/plan's files and reads test/xs's output, an input each of
    its instances shares. A run of test/plan alone over keys a and b expanded nothing, so
    test/pack@x keeps its lock and its file, which test/use@k reads; test/use's code changed.
    Where test/xs's params do not validate, test/plan is current but test/xs cannot run: with
    `--keep-going` the run fails test/xs, blocks test/pack, and so neither expands it nor removes
    test/pack@x, and runs test/use@k. Every surface the case reads (``_cases``) shows test/pack as
    `waits` on test/xs, with no instance (`pivot status --json`: status `not_expanded`), the dry
    run lists it as one the run blocks, naming test/xs, every surface foresees no removal, and
    decides test/use@k as the run does. In the control test/xs is current: test/pack expands over
    a and b and removes test/pack@x, and test/use@k cannot run, its input gone, on every surface
    the case reads and in the run."""
    root, _ = seeds.copy(tmp_path, "removable_shared")
    _params(root, {"test/plan": {"value": "a b"}, "test/names": {"value": "k"}})
    _seed(root, "test/plan")
    assert (root / _REMOVABLE).is_file()
    arrange(root)
    _reader_changed(root)
    predicted = _prediction(root, extra=("--keep-going",), surfaces=surfaces)
    assert isinstance(predicted, _Predicted)
    would_remove = json.loads(predicted.commands["dry_run"].stdout).get("would_remove", {})
    orphaned = [
        row["name"]
        for row in json.loads(predicted.commands["status"].stdout)["stages"]
        if row["status"] == "orphaned"
    ]
    ran = _run(root, extra=("--keep-going",))
    assert isinstance(ran, _Ran)
    assert {name: seen.outcome for name, seen in ran.items()} == decided
    blocked = {
        event["stage"]
        for event in ran.events
        if event["type"] == "stage_complete" and event["status"] == "blocked"
    }
    assert blocked == set(waiting)
    for surface, rows in predicted.items():
        assert rows == {**ran, **waiting}, surface
        assert rows["test/use@k"] == ran["test/use@k"], surface
    statuses = {name: predicted.rows["status"][name]["status"] for name in waiting}
    assert statuses == dict.fromkeys(waiting, "not_expanded")
    shown_blocked = {name for name, row in predicted.rows["dry_run"].items() if "waits_on" in row}
    assert shown_blocked == set(waiting)
    assert ("test/pack@x" in would_remove) is removed, would_remove
    assert ("test/pack@x" in orphaned) is removed, orphaned
    assert (root / _REMOVABLE).exists() is not removed


@pytest.mark.parametrize(
    ("pipeline", "params", "waiting", "surfaces"),
    _cases(
        "test_a_mapped_stage_that_waits_names_each_producer_of_its_inputs_not_current",
        [
            pytest.param(
                "removable_shared",
                {
                    "test/plan": {"value": "a b x c"},
                    "test/xs": {"value": "b"},
                    "test/names": {"value": "k"},
                },
                {"test/pack": Seen("waits", None, ["test/plan", "test/xs"])},
                id="producer_and_shared_input_not_current",
            ),
            pytest.param(
                "removable_wrap",
                {"test/plan": {"value": "a b x c"}, "test/names": {"value": "k"}},
                {
                    "test/pack": Seen("waits", None, ["test/plan"]),
                    "test/wrap": Seen("waits", None, ["test/pack"]),
                },
                id="mapped_over_a_mapped_stage_that_waits",
            ),
            pytest.param(
                "removable_collect",
                {"test/plan": {"value": "a b x c"}, "test/names": {"value": "k"}},
                {
                    "test/pack": Seen("waits", None, ["test/plan"]),
                    "test/collect": Seen("waits", None, ["test/plan", "test/pack"]),
                },
                id="mapped_over_a_mapped_stage_and_its_producer",
            ),
        ],
    ),
)
def test_a_mapped_stage_that_waits_names_each_producer_of_its_inputs_not_current(
    tmp_path: pathlib.Path,
    seeds: _Seeds,
    pipeline: str,
    params: dict[str, dict[str, object]],
    waiting: dict[str, Seen],
    surfaces: tuple[str, ...],
) -> None:
    """test/plan's params change, so it runs. A mapped stage that waits names the producer of
    each input it declares that is not current, in the order it declares them, on every surface
    the case reads (``_cases``), `stage_decisions` among them. test/pack, mapped over test/plan's
    files, also reads test/xs's output, an input each of its instances shares, and test/xs's
    params change too: test/pack waits on both. test/wrap, mapped over test/pack's instances
    alone, waits on test/pack. test/collect, mapped over test/plan's files, reads its file and
    test/pack's instance of its key: it waits on test/plan, then test/pack. The run runs each
    producer that is not current, then expands each mapped stage that waits on it."""
    root, _ = seeds.copy(tmp_path, pipeline)
    _params(root, params)
    predicted = _prediction(root, surfaces=surfaces)
    for surface, rows in predicted.items():
        assert {name: rows[name] for name in waiting} == waiting, surface
    assert isinstance(predicted, _Predicted)
    decided = {
        row["stage"]: row["waits_on"] for row in predicted.api_rows if row["stage"] in waiting
    }
    assert decided == {name: seen.waits_on for name, seen in waiting.items()}
    ran = _run(root)
    producers = {read for seen in waiting.values() for read in seen.waits_on} - set(waiting)
    assert {name: ran[name].outcome for name in producers} == dict.fromkeys(producers, "run")
    assert set(waiting) <= {stage.rpartition("@")[0] for stage in ran if "@" in stage}


@pytest.mark.parametrize(
    "surfaces",
    _cases(
        "test_a_mapped_stage_whose_expansion_its_steps_refuse_cannot_run",
        [pytest.param(id="a_key_that_cannot_name_a_stage")],
    ),
)
def test_a_mapped_stage_whose_expansion_its_steps_refuse_cannot_run(
    tmp_path: pathlib.Path, seeds: _Seeds, surfaces: tuple[str, ...]
) -> None:
    """test/plan, run alone after the seed, is current, and one of its files, c@d.txt, has a key
    that cannot name a stage. With `--keep-going` the run refuses test/pack's expansion and fails
    it, with the refusal as its reason, adding and removing no instance. test/use@k reads the
    file test/pack@x holds from the seed, and its code changed, so the run runs it. Every surface
    the case reads (``_cases``) names test/pack `cannot_run`, with no run key and that reason,
    and decides test/use@k as the run does; `pivot status --json` keeps test/pack's status
    `not_expanded`."""
    root, _ = seeds.copy(tmp_path, "removable")
    _params(root, {"test/plan": {"value": "a b x c@d"}, "test/names": {"value": "k"}})
    _seed(root, "test/plan")
    _reader_changed(root)
    predicted = _prediction(
        root, extra=("--keep-going",), refused_expansions=("test/pack",), surfaces=surfaces
    )
    ran = _run(root, extra=("--keep-going",), refused_expansions=("test/pack",))
    assert isinstance(ran, _Ran)
    assert {name: seen.outcome for name, seen in ran.items()} == {
        "test/plan": "skip",
        "test/names": "skip",
        "test/pack": "cannot_run",
        "test/use@k": "run",
    }
    assert ran["test/pack"] == Seen("cannot_run", None, [])
    for surface, rows in predicted.items():
        assert rows == ran, surface
        assert rows["test/use@k"] == ran["test/use@k"], surface
    completed = {event["stage"]: event for event in ran.events if event["type"] == "stage_complete"}
    assert completed["test/pack"]["status"] == "failed"
    assert isinstance(predicted, _Predicted)
    assert predicted.rows["status"]["test/pack"]["status"] == "not_expanded"
    (decision,) = [row for row in predicted.api_rows if row["stage"] == "test/pack"]
    assert decision["reason"] == completed["test/pack"]["reason"]
    assert "cannot name a stage" in decision["reason"]
    assert (root / _REMOVABLE).is_file()


def test_pivot_run_after_an_upstream_output_edited_by_hand_is_run(
    tmp_path: pathlib.Path, seeds: _Seeds
) -> None:
    root, _ = seeds.copy(tmp_path, "chain")
    output = root / "data/test/a.txt"
    output.unlink()
    output.write_text("hand edited")
    repro = _prediction(root)
    _outcome(repro, {"test/a": "restore", "test/b": "skip", "test/c": "skip"})
    predicted = _prediction(root, targets=["test/b"], run_mode=True)
    _outcome(predicted, {"test/b": "run"})
    assert_agree(predicted, _run(root, targets=["test/b"], run_mode=True))
    assert output.read_text() == "hand edited"


@pytest.mark.parametrize(
    "surfaces",
    _cases(
        "test_a_matching_lock_with_lost_output_does_not_restore_a_different_local_row",
        [pytest.param(id="cached-b-at-the-same-key")],
    ),
)
def test_a_matching_lock_with_lost_output_does_not_restore_a_different_local_row(
    tmp_path: pathlib.Path, seeds: _Seeds, surfaces: tuple[str, ...]
) -> None:
    """A matching lock loses a, while a usable local row at the same input key holds b: every
    prediction and both run commands run the unchanged stage, producing a, never restoring b.
    Verify fails for the lost output, and commit refuses to record an absent workspace output."""
    root, run_keys = seeds.copy(tmp_path)
    name = "test/value"
    key = run_keys[name]
    local_key = run_history.local_run_cache_key(key)
    locked = shared._lock_data(root, name)
    (original,) = locked["output_hashes"].values()
    entry = run_history.deserialize_run_cache_entry(shared._local_row(root, name))
    workspace = helpers.workspace_store(root, {})
    with _loaded(root) as pipeline:
        info = pipeline.get_stage(name)
        computed = api.stage_fingerprint(name, info)
        stage = skip.DecisionStage.of(
            info,
            fingerprint=computed.manifest,
            unsafe_fingerprint=computed.unsafe,
            overrides=None,
        )
        params = parameters.get_effective_params(stage.params_instance, name)
    (ref,) = stage.outs
    assert not stage.incremental and not stage.unsafe_fingerprint
    assert run_history.run_cache_restores(stage.outs)
    output = workspace.resolve_display_path(ref)
    assert output.read_text() == "a"
    _lost_output(root, name)
    output.write_text("b")
    prepared = workspace.prepare_commit(ref, output, state_dir=root / ".pivot")
    with naming.naming_unit(root / ".pivot/cache", project=(root, root / ".pivot")):
        cached = workspace.finish_commit(ref, output, prepared, state_dir=root / ".pivot")
        entry["output_hashes"] = [
            run_history.output_hash_to_entry(types.identity_key(ref.identity), cached)
        ]
        with state.StateDB(root / ".pivot") as db:
            db.apply_deferred_writes(
                name,
                types.DeferredWrites(run_cache_input_hash=local_key, run_cache_entry=entry),
            )
    output.unlink()
    assert cached["hash"] != original["hash"]
    assert cache.get_cache_path(root / ".pivot/cache/files", cached["hash"]).read_text() == "b"
    body = shared._local_row(root, name)
    assert run_history.deserialize_run_cache_entry(body) == entry
    with state.StateDB(root / ".pivot", readonly=True) as db:
        assert db.list_run_cache_rows() == [(f"{name}:{local_key}", body)]
        assert decision_inputs.run_cache_row(db, name, local_key) == entry
        observer = decision_inputs.Observer(
            workspace,
            db,
            state_dir=root / ".pivot",
            project_root=root,
            tracked=explain.UNTRACKED,
            view=disk.DISK,
            published=cache.Published(workspace.cache_dir),
        )
        dependencies = observer.dependency_hashes(stage, locked, waiting=False)
        assert dependencies.missing == dependencies.unreadable == []
        comparison = skip.check_stage(
            locked, stage.fingerprint, params, dependencies.hashes, [ref.identity]
        )
        assert not comparison["changed"]
        assert (
            run_history.stage_run_key(
                stage.fingerprint, params, stage.deps.values(), dependencies.hashes, stage.outs
            )
            == key
        )
        assert observer.unavailable_reads(locked) is None
        unavailable = observer.outputs(stage, locked)
        assert not unavailable.available
        assert unavailable.unavailable == [ref]
        found = observer.local_row(stage, local_key, params=params, hashes=dependencies.hashes)
        assert isinstance(found, skip.RowFound)
        assert found.entry == entry
        assert found.output_hashes == {types.identity_key(ref.identity): cached}
    assert shared._lock_data(root, name) == locked
    assert not output.exists()
    assert not cache.get_cache_path(root / ".pivot/cache/files", original["hash"]).exists()

    predicted = _prediction(root, surfaces=surfaces)
    _outcome(predicted, {name: "run"})
    _reason(predicted, name, "Outputs missing from cache")
    assert {rows[name].run_key for rows in predicted.values()} == {key}
    assert isinstance(predicted, _Predicted)
    assert predicted.rows["status"][name]["recovery"] == "pull_outputs"
    direct = _prediction(root, targets=[name], run_mode=True, surfaces=surfaces)
    _outcome(direct, {name: "run"})
    _reason(direct, name, "Outputs missing from cache")
    assert {rows[name].run_key for rows in direct.values()} == {key}
    for prediction in (predicted, direct):
        assert isinstance(prediction, _Predicted)
        assert "  Reason: Outputs missing from cache" in prediction.commands["explain_text"].stderr

    copied = tmp_path / "commit-and-run"
    shutil.copytree(root, copied, symlinks=True)
    before = _project_state(copied)
    verified = _cli(copied, "verify", "--json")
    assert verified.returncode == 1, verified.stdout + verified.stderr
    assert [
        (row["name"], row["status"], row["reason"]) for row in json.loads(verified.stdout)["stages"]
    ] == [(name, "failed", "Outputs missing from cache")]
    assert _project_state(copied) == before
    before_locks = _lock_files(copied)
    committed = _cli(copied, "commit")
    assert committed.returncode == 1, committed.stdout + committed.stderr
    assert "Failed 1 stage(s)" in committed.stdout
    commit_output = " ".join((committed.stdout + committed.stderr).split())
    assert "output missing: test/value" in commit_output
    assert _lock_files(copied) == before_locks
    assert shared._local_row(copied, name) == body
    assert not (copied / "data/test/value.txt").exists()
    direct_ran = _run(copied, targets=[name], run_mode=True)
    assert_agree(direct, direct_ran)
    assert direct_ran == {name: Seen("run", key, [])}
    assert (copied / "data/test/value.txt").read_text() == "a"
    assert isinstance(direct_ran, _Ran)
    assert [
        (event["stage"], event["status"])
        for event in direct_ran.events
        if event["type"] == "stage_complete"
    ] == [(name, "ran")]
    ran = _run(root)
    assert_agree(predicted, ran)
    assert ran == {name: Seen("run", key, [])}
    assert output.read_text() == "a"
    assert isinstance(ran, _Ran)
    assert [
        (event["stage"], event["status"])
        for event in ran.events
        if event["type"] == "stage_complete"
    ] == [(name, "ran")]


def _commit_project(tmp_path: pathlib.Path) -> pathlib.Path:
    """Four variants of test/value, one per outcome, and test/metric, whose metric output is
    edited by hand under a matching lock: a lock comparison alone finds it current, and
    ``decide`` runs it."""
    root = _project(tmp_path, "commit")
    path = root / "pipeline.py"
    text = path.read_text().replace(
        "    value_out = value(params=_Params())",
        "".join(
            f'    with pipeline.variant("{variant}"):\n        value(params=_Params())\n'
            for variant in ("skip", "restore", "run", "row")
        ).rstrip(),
    )
    path.write_text(text)
    _seed(root)
    _params(root, {"test/value@row": {"value": "b"}})
    _seed(root)
    _params(root, {"test/value@row": {"value": "a"}, "test/value@run": {"value": "new"}})
    output = root / "data/test/value@restore.txt"
    output.unlink()
    output.write_text("hand edited")
    with _loaded(root) as pipeline:
        metric = helpers.get_output_path("test/metric", pipeline=pipeline)
    metric.unlink()
    metric.write_text("hand edited")
    return root


def _disk_output_hashes(root: pathlib.Path, stages: Collection[str]) -> dict[str, str]:
    """The hash of the bytes on disk at the one output of each of ``stages``."""
    with _loaded(root) as pipeline:
        return {
            stage: cache.hash_file(helpers.get_output_path(stage, pipeline=pipeline))[0]
            for stage in stages
        }


def _lock_files(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """The bytes of each lock file in the project's stages directory, by path."""
    return {path: path.read_bytes() for path in (root / ".pivot" / "stages").rglob("*.lock")}


# The records a command that reads the workspace saves as it reads: the file-hash cache, which
# storage/AGENTS.md asks every command but a run's predictions to fill, and the fingerprint
# caches. Each spares a later read; no decision depends on them.
_READ_CACHES = (state._HASH_PREFIX, state._INODE_PREFIX, state._FP_PREFIX, state._SM_PREFIX)


def _project_state(root: pathlib.Path) -> dict[str, bytes]:
    """What a command that only reads leaves as it found in the project at ``root``: the bytes
    of each project file (``params_tests._helper_project_files``), its locks among them, by
    path, and each record of its state database outside the caches a read fills
    (``_READ_CACHES``), by ``state.lmdb`` and the record's key."""
    with state.StateDB(root / ".pivot", readonly=True) as db:
        records = {
            f"state.lmdb {key!r}": value
            for key, value in db.iter_prefix(b"")
            if not key.startswith(_READ_CACHES)
        }
    return {**params_tests._helper_project_files(root), **records}


def _assert_commit_locks(
    root: pathlib.Path, run_keys: Mapping[str, str | None], outputs: Mapping[str, str]
) -> None:
    """The lock of each stage of ``run_keys`` records the inputs of the run key named there, so
    the decision after commit skips the stage at that key, and, as its one output, the hash
    ``outputs`` names."""
    decided = {row["stage"]: row for row in _api_rows(root, run_mode=True)}
    assert {
        stage: (decided[stage]["outcome"], decided[stage]["run_key"]) for stage in run_keys
    } == {stage: ("skip", run_key) for stage, run_key in run_keys.items()}
    for stage in run_keys:
        locked = lock.StageLock(stage, root / ".pivot" / "stages").read(foresee=None)
        assert locked is not None, stage
        assert [record["hash"] for record in locked["output_hashes"].values()] == [
            outputs[stage]
        ], stage


def test_commit_with_no_stage_named_commits_what_the_decision_does_not_skip_or_restore(
    tmp_path: pathlib.Path, seeds: _Seeds
) -> None:
    """`pivot commit` writes the lock of each stage that `stage_decisions(single_stage=True)`
    does not name skip or restore, and no other lock. Each lock it writes records the run key
    that `pivot run` of the same workspace reports for the stage, and the bytes on disk as its
    output: commit records the workspace's outputs, where that run writes its own."""
    root, _ = seeds.copy(tmp_path, "commit")
    rows = _api_rows(root, run_mode=True)
    assert {row["stage"]: row["outcome"] for row in rows} == {
        "test/value@skip": "skip",
        "test/value@restore": "restore",
        "test/value@run": "run",
        "test/metric": "run",
        "test/value@row": "run_cache",
    }
    expected = {row["stage"] for row in rows if row["outcome"] not in ("skip", "restore")}
    seeds.agreed("commit")
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        copied = pathlib.Path(scratch) / "project"
        shutil.copytree(root, copied, symlinks=True)
        ran = _run(copied, targets=[row["stage"] for row in rows], run_mode=True)
    outputs = _disk_output_hashes(root, expected)
    before = _lock_files(root)
    helpers.ok(_cli(root, "commit"))
    after = _lock_files(root)
    assert {
        path for path in before.keys() | after.keys() if before.get(path) != after.get(path)
    } == {lock.StageLock(stage, root / ".pivot" / "stages").path for stage in expected}
    _assert_commit_locks(root, {stage: ran[stage].run_key for stage in expected}, outputs)


def test_commit_commits_a_stage_with_a_no_commit_record(
    tmp_path: pathlib.Path, seeds: _Seeds
) -> None:
    """A forced --no-commit run leaves its record, and the decision skips test/value: commit
    still commits it, retiring the record, and the one lock in the project records the run key
    that run reported and the bytes it wrote. The seed's lock already holds that key and those
    bytes, so only the record and the commit's report show the commit took the stage."""
    root, _ = seeds.copy(tmp_path)
    recorded = _run(root, extra=("--force", "--no-commit"))
    with state.StateDB(root / ".pivot", readonly=True) as db:
        assert db.get_no_commit_record("test/value") is not None
    rows = _api_rows(root, run_mode=True)
    assert [(row["stage"], row["outcome"]) for row in rows] == [("test/value", "skip")]
    _compare_copy(_prediction(root))
    outputs = _disk_output_hashes(root, ["test/value"])
    committed = helpers.ok(_cli(root, "commit"))
    assert "Committed 1 stage(s)" in committed, committed
    with state.StateDB(root / ".pivot", readonly=True) as db:
        assert db.get_no_commit_record("test/value") is None
    assert list(_lock_files(root)) == [
        lock.StageLock("test/value", root / ".pivot" / "stages").path
    ]
    _assert_commit_locks(root, {"test/value": recorded["test/value"].run_key}, outputs)


def test_verify_passes_only_skip_and_restore(tmp_path: pathlib.Path, seeds: _Seeds) -> None:
    """`pivot verify` passes each stage every surface predicts skip or restore and fails each
    other, and leaves the project as it was (``_project_state``): its files, locks among them,
    and each record of its state database but the caches a read fills."""
    root, _ = seeds.copy(tmp_path, "commit")
    predicted = seeds.agreed("commit")
    _outcome(
        predicted,
        {
            "test/value@skip": "skip",
            "test/value@restore": "restore",
            "test/value@run": "run",
            "test/metric": "run",
            "test/value@row": "run_cache",
        },
    )
    before = _project_state(root)
    for target, passes in (
        ("test/value@skip", True),
        ("test/value@restore", True),
        ("test/value@row", False),
        ("test/value@run", False),
        ("test/metric", False),
    ):
        proc = _cli(root, "verify", target, "--json")
        assert proc.returncode == (0 if passes else 1), proc.stdout + proc.stderr
        assert [(row["name"], row["status"]) for row in json.loads(proc.stdout)["stages"]] == [
            (target, "passed" if passes else "failed")
        ]
    after = _project_state(root)
    assert {
        name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
    } == set(), "verify writes nothing but the caches a read fills"


def test_verify_allow_missing_passes_outputs_only_on_the_remote(
    tmp_path: pathlib.Path, remote_seeds: _RemoteSeeds, monkeypatch: pytest.MonkeyPatch
) -> None:
    made, bucket, _ = _remote_project(tmp_path, remote_seeds, monkeypatch, asked=False, length=2)
    # Commit locks and listings, but not ignored data or the local object store.
    helpers.ok(helpers.run_cli(made.a, made.home, "git", "add", ".pivot/stages"))
    helpers.ok(
        helpers.run_cli(
            made.a,
            made.home,
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "commit",
            "-qm",
            "locks",
        )
    )
    cold = tmp_path / "cold"
    helpers.ok(helpers.run_cli(tmp_path, made.home, "git", "clone", "-q", str(made.a), str(cold)))
    predicted = _prediction(cold)
    assert predicted["api"]["p/first"].outcome == "run"
    proc = _cli(cold, "verify", "--allow-missing")
    helpers.ok(proc)
    _compare_copy(predicted)
    (lost,) = shared._output_hashes(made.a, "p/first")
    bucket.client.delete_object(Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, lost))
    failed = _cli(cold, "verify", "--allow-missing", "--json")
    assert failed.returncode == 1
    first = {row["name"]: row for row in json.loads(failed.stdout)["stages"]}["p/first"]
    assert first["missing_files"] == ["data/p/first.txt"]


# Last in the module: a worker that reaches a case while another builds the ``variants`` project
# waits on that build, and here the other workers are mostly still in longer tests.


def _explained_status(text: str, stage: str) -> list[str]:
    """The ``Status:`` lines of the block of ``stage`` in the `--explain` text ``text``."""
    (body,) = [
        block.partition("\n")[2]
        for block in re.split(r"(?:^|\n)Stage: ", text)[1:]
        if block.partition("\n")[0] == stage
    ]
    return re.findall(r"^  Status: (.+)$", body, re.MULTILINE)


def _helper_reason_is(reason: str, predicted: _Predicted, variants: _Variants, stage: str) -> None:
    """Every row of ``predicted`` and `stage_decisions` give ``stage`` ``reason``."""
    _reason(predicted, stage, reason)


def _helper_restored(predicted: _Predicted, variants: _Variants, stage: str) -> None:
    """``stage`` is restored from the cache: every row says so, the `--explain` text shows it as
    ``RESTORE``, and the run brings back the bytes of its own first run."""
    _reason(predicted, stage, "restore outputs from cache")
    assert variants.outputs[stage] == _VARIANT_VALUES[stage]
    assert _explained_status(predicted.commands["explain_text"].stderr, stage) == ["RESTORE"]


def _helper_outputs_lost(predicted: _Predicted, variants: _Variants, stage: str) -> None:
    """``stage`` runs for outputs the cache lacks, and `pivot status` names a pull as its
    recovery."""
    _reason(predicted, stage, "Outputs missing from cache")
    assert predicted.rows["status"][stage]["recovery"] == "pull_outputs"


def _helper_agrees(predicted: _Predicted, variants: _Variants, stage: str) -> None:
    """Hold nothing of ``stage`` beyond the outcome and the agreement every case holds."""


def _helper_from_the_local_row(predicted: _Predicted, variants: _Variants, stage: str) -> None:
    """``stage`` is restored from its local row, at the run key of its first run."""
    _reason(predicted, stage, "local run cache")
    assert [
        (row["source"], row["run_key"]) for row in predicted.api_rows if row["stage"] == stage
    ] == [("local", variants.run_keys[stage])]


@pytest.mark.parametrize(
    ("stage", "extra", "check"),
    [
        pytest.param(
            "test/value@skip",
            (),
            functools.partial(_helper_reason_is, "unchanged"),
            id="a_matching_lock_with_every_output_on_disk_is_skip",
        ),
        pytest.param(
            "test/value@edited", (), _helper_restored, id="an_output_edited_by_hand_is_restore"
        ),
        pytest.param(
            "test/value@missing", (), _helper_restored, id="an_output_missing_from_disk_is_restore"
        ),
        pytest.param(
            "test/value@lost",
            (),
            _helper_outputs_lost,
            id="an_output_on_neither_disk_nor_cache_is_run",
        ),
        pytest.param(
            "test/value@lost",
            ("--allow-missing",),
            _helper_agrees,
            id="dry_run_allow_missing_with_an_output_on_neither_disk_nor_cache_is_run",
        ),
        pytest.param(
            "test/metric@changed",
            (),
            functools.partial(_helper_reason_is, "Metric output changed: test/metric@changed"),
            id="a_changed_metric_output_is_run",
        ),
        pytest.param(
            "test/metric@missing",
            (),
            functools.partial(_helper_reason_is, "Metric output missing: test/metric@missing"),
            id="a_missing_metric_output_is_run",
        ),
        pytest.param(
            "test/metric@cached",
            (),
            functools.partial(_helper_reason_is, "Metric output missing: test/metric@cached"),
            id="a_deleted_metric_output_is_run_even_when_the_cache_holds_its_bytes",
        ),
        pytest.param(
            "test/value@row",
            (),
            _helper_from_the_local_row,
            id="params_a_b_a_is_run_cache_from_the_local_row",
        ),
        pytest.param(
            "test/value@rerun",
            (),
            functools.partial(
                _helper_reason_is,
                "Previous run imported modules its fingerprint does not cover: pipeline",
            ),
            id="a_lock_with_a_rerun_mark_is_run_and_reads_no_row",
        ),
    ],
)
def test_a_variant_is_decided_on_every_surface_as_its_run_decides(
    seeds: _Seeds,
    stage: str,
    extra: tuple[str, ...],
    check: Callable[[_Predicted, _Variants, str], None],
) -> None:
    """Rows 1 to 7 and 15 of the Design table, and a metric output deleted while an unrelated
    tracked file caches its bytes, which cannot make it restorable: each case reads one variant,
    ``stage``, of the ``variants`` project (``_Seeds.variants``). Every surface of its prediction
    with the options ``extra`` decides each variant as ``_VARIANT_OUTCOMES`` names and as the run
    does (``assert_agree``); ``check`` holds what the case asserts of ``stage`` beyond that."""
    variants = seeds.variants()
    predicted = variants.predictions[extra]
    _outcome(predicted, _VARIANT_OUTCOMES)
    check(predicted, variants, stage)
    assert_agree(predicted, variants.ran)


# What a test the normal test job runs whole reaches of what a case of the full grid reaches
_REACHED_ELSEWHERE: dict[str, Callable[..., None]] = {
    "fault: an object read by hash absent, indexed for no URL": (
        test_dry_run_allow_missing_with_absent_objects_read_by_hash_is_run
    ),
}


def _taken() -> dict[tuple[str, str], object]:
    """The surfaces this run reads each case of the full grid it takes on (``_cases``), by its
    test and id."""
    return {
        (test, str(param.id)): param.values[-1]
        for test in _FIXED
        for param in _cases(test, [pytest.param(id=case.id) for case in _FULL if case.test == test])
    }


def test_skip_decision_fixed_cases_cover_every_fault_site_and_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fixed cases of each test of ``_FIXED``, a test of this module, are cases of the full
    grid, one or more of each, and they reach, with the tests outside the grid that
    ``_REACHED_ELSEWHERE`` names, each fault, read site and mode a case of the full grid
    reaches. Each test ``_REACHED_ELSEWHERE`` names is a test function of this module with no
    mark, so every run that collects this module runs it whole. A fixed case of ``_PARTS`` reads
    a part of ``_SURFACES``, with `status --json` and `--dry-run --json` where it reads
    the `--dry-run` text (``_prediction``). Each test of ``_C_TESTS_ROWS`` reads every surface:
    one of ``_FIXED`` has a fixed case outside ``_PARTS``, and any other takes no surfaces. Each
    test that takes surfaces is one of ``_FIXED``, and the fixed cases of those outside
    ``_C_TESTS_ROWS`` read every surface between them. Each other test that takes no surfaces is
    one of ``_NO_SURFACES``, which make no prediction of ``_prediction``'s, so no test reads
    every surface without being a row c-tests names. A set ``PIVOT_DIFFERENTIAL_SEEDS`` names
    one or more cases of the full grid and none past it, and the tests run those on every
    surface beside their fixed cases (``_cases``): a range of one case that is not fixed runs it
    and every fixed case, and a range of one fixed case of ``_PARTS`` reads it on every
    surface."""
    outside = helpers.seeded_range_outside(_FULL)
    assert outside is None, outside
    ids = dict[str, set[str]]()
    for case in _FULL:
        ids.setdefault(case.test, set()).add(case.id)
    assert set(_FIXED) == set(ids)
    assert sorted(test for test in ids if not callable(globals().get(test))) == []
    for test, fixed in _FIXED.items():
        assert fixed, test
        assert sorted(fixed - ids[test]) == [], test
    assert set(_PARTS) <= set(_FIXED)
    for test, parts in _PARTS.items():
        assert sorted(set(parts) - _FIXED[test]) == [], test
        for case, part in parts.items():
            assert set(part) < set(_SURFACES), (test, case)
            assert part, (test, case)
            assert "dry_run_text" not in part or {"status", "dry_run"} <= set(part), (test, case)
    tests = {
        name: inspect.signature(value).parameters
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    }
    assert sorted(_C_TESTS_ROWS - set(tests)) == []
    for test in _C_TESTS_ROWS:
        if test in _FIXED:
            assert _FIXED[test] - set(_PARTS.get(test, {})), test
        else:
            assert "surfaces" not in tests[test], test
    assert (
        sorted(test for test, takes in tests.items() if "surfaces" in takes and test not in _FIXED)
        == []
    )
    assert sorted(_NO_SURFACES - set(tests)) == []
    assert _NO_SURFACES.isdisjoint(_C_TESTS_ROWS)
    for test in _NO_SURFACES:
        assert "_prediction" not in globals()[test].__code__.co_names, test
    assert (
        sorted(
            test
            for test, takes in tests.items()
            if "surfaces" not in takes and test not in _C_TESTS_ROWS | _NO_SURFACES
        )
        == []
    )
    met = {
        surface
        for test in set(_FIXED) - _C_TESTS_ROWS
        for case in _FIXED[test]
        for surface in _PARTS.get(test, {}).get(case, _SURFACES)
    }
    assert met == set(_SURFACES), met
    assert {test.__name__ for test in _REACHED_ELSEWHERE.values()}.isdisjoint(ids)
    for label, test in _REACHED_ELSEWHERE.items():
        assert test.__name__.startswith("test_"), label
        assert globals().get(test.__name__) is test, label
        assert getattr(test, "pytestmark", []) == [], label
    reached = set(_REACHED_ELSEWHERE).union(
        *(case.reaches for case in _FULL if case.id in _FIXED[case.test])
    )
    assert sorted(set[str]().union(*(case.reaches for case in _FULL)) - reached) == []
    fixed_surfaces: dict[tuple[str, str], object] = {
        (case.test, case.id): _PARTS[case.test][case.id]
        if case.test in _PARTS and case.id in _PARTS[case.test]
        else _SURFACES
        for case in _FULL
        if case.id in _FIXED[case.test]
    }
    named = next(index for index, case in enumerate(_FULL) if case.id not in _FIXED[case.test])
    monkeypatch.setenv(helpers.SEEDS_VARIABLE, f"{named}:{named + 1}")
    assert _taken() == {
        **fixed_surfaces,
        (_FULL[named].test, _FULL[named].id): _SURFACES,
    }
    parted = next(
        index
        for index, case in enumerate(_FULL)
        if case.test in _PARTS and case.id in _PARTS[case.test]
    )
    monkeypatch.setenv(helpers.SEEDS_VARIABLE, f"{parted}:{parted + 1}")
    assert _taken() == {
        **fixed_surfaces,
        (_FULL[parted].test, _FULL[parted].id): _SURFACES,
    }
