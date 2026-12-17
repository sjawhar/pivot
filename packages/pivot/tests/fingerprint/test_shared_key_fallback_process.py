from __future__ import annotations

import enum
import functools
import gc
import importlib
import itertools
import json
import logging
import os
import pathlib
import subprocess
import sys
import types
import typing
import weakref

import pytest
from tests import helpers
from tests.fingerprint import relation_checks, source_races
from tests.fingerprint import shared_key_routes as shared

from pivot import api, fingerprint, loaded_source

if typing.TYPE_CHECKING:
    from pytest_mock import MockerFixture

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

# Two definitions of one function name, `_helper`, each a getter that holds its value as its
# default, in a frozenset: both write the one key `default:pipeline._helper.x`, and only an
# attribute Pivot does not read (`tag`) tells them apart, so the per-object fallback labels them.
# The tag weighs each holder's value in the stage's output: values 1 and 2 give "5", 2 and 1 "4".
_DEFINITIONS_PIPELINE_TEMPLATE = """import functools

from pivot import Pipeline, stage


def _helper_collect(holders):
    return sum(holder() * (1 if holder.tag == "left" else 2) for holder in holders)


def _helper(x={left}):
    return x


_helper.tag = "left"
_HOLDERS = {{"left": _helper}}


def _helper(x={right}):
    return x


_helper.tag = "right"
_HOLDERS["right"] = _helper
_BOUND = functools.partial(_helper_collect, frozenset(_HOLDERS.values()))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
# Replaces `_DEFINITIONS_PIPELINE_TEMPLATE`'s pipeline: a second stage, `after`, reads `result`'s
# output.
_DOWNSTREAM_PIPELINE = b"""@stage
def after(text: str) -> str:
    return text + "-after"


with Pipeline("probe") as pipeline:
    after(result())
"""
# Both definitions of `_helper` keep the default their source writes, `(1,)`, which records an
# explicit absence, until the module sets one holder's `__defaults__` to `(2,)` at run time: one
# holder observes a value and the other an absence, and only `tag`, which no walk reads, tells them
# apart. The output pairs each tag with its holder's value.
_VALUE_AND_ABSENCE_PIPELINE_TEMPLATE = """import functools

from pivot import Pipeline, stage


def _helper_collect(holders):
    return repr(sorted((holder.tag, holder()) for holder in holders))


def _helper(x=(1,)):
    return x


_helper.tag = "left"
_HOLDERS = {{"left": _helper}}


def _helper(x=(1,)):
    return x


_helper.tag = "right"
_HOLDERS["right"] = _helper
_HOLDERS[{valued!r}].__defaults__ = (2,)
_BOUND = functools.partial(_helper_collect, frozenset(_HOLDERS.values()))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
_SCALAR_ORDER_SOURCE = b"METAS = []\nREADERS = []\n"
# Each load of `held` takes its own value and tag; only the tag, an attribute of `read` that no
# walk reads, tells two loads' namespaces apart, so the fallback labels the namespaces that hold
# `VALUE`. `read` also reaches `hinted`, whose return hint is a `type` alias with `Annotated`
# metadata, which a relation digest reads (`_metadata_items`). The alias's value is evaluated by
# a function whose globals are the load's namespace, so whatever kept those hints would keep the
# namespace alive.
_ALIAS_HELD_SOURCE = b"""import typing

import order

META, VALUE = order.METAS.pop(0)

type Alias = typing.Annotated[int, META]


def hinted() -> Alias:
    return 0


def read():
    return VALUE + hinted()


read.tag = META
order.READERS.append(read)
"""
_SCALAR_PIPELINE_SOURCE = b"""import functools

import order
from pivot import Pipeline, stage


def _helper_collect(readers):
    return sum(reader() * (1 if reader.tag == "left" else 2) for reader in readers)


_BOUND = functools.partial(_helper_collect, frozenset(order.READERS))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
_SCALAR_VALUE_KEY = "values:const:held.VALUE"
# Prints the stage's output and its fresh manifest.
_STAGE_PROCESS_RUN = """import json
import pathlib
import sys

import pytest
from tests.fingerprint import source_races

from pivot import api


root = pathlib.Path(sys.argv[1])
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    module = source_races.Route(root, "pipeline", "project").load(patch)
    info = module.pipeline.get_stage("probe/result")
    output = info["func"]()
    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    print(json.dumps([output, manifest], sort_keys=True, separators=(",", ":")))
"""
# In the project in the working directory, runs the stage, writes `sys.argv[2]` as its
# `pipeline.py`, reloads the pipeline as watch mode does (the caches it clears, then
# `Engine._reload_registry`) and runs the reloaded pipeline's stage; prints each run's status and
# the output after it.
_WATCH_RELOAD_RUN = """import json
import pathlib
import sys

import anyio

from pivot import discovery, executor
from pivot.engine import engine


async def reloaded(pipeline):
    async with engine.Engine(pipeline=pipeline) as watch:
        watch._invalidate_caches()
        stages = await watch._reload_registry()
        assert isinstance(stages, dict), stages
        return watch._require_pipeline()


def run(pipeline):
    status = executor.run(pipeline=pipeline)["probe/result"]["status"]
    return [status, pathlib.Path("data/probe/result.txt").read_text()]


pipeline = discovery.discover_pipeline()
runs = [run(pipeline)]
pathlib.Path("pipeline.py").write_text(sys.argv[2])
runs.append(run(anyio.run(reloaded, pipeline)))
print(json.dumps(runs))
"""
# Against the one pipeline a discovery loads in the project in the working directory: runs the
# stage, reads the pipeline's status and runs the stage again; prints each run's status, the
# status row's, and the `values:` entries of the lock after the first run, of the pipeline's memo
# after the status, and of the lock after the second run.
_LOADED_PIPELINE_RUN = """import json
import pathlib

import yaml

from pivot import discovery, executor, status


def labels(manifest):
    return {key: value for key, value in manifest.items() if key.startswith("values:")}


def locked():
    lock = yaml.safe_load(pathlib.Path(".pivot/stages/probe/result.lock").read_text())
    return labels(lock["code_manifest"])


pipeline = discovery.discover_pipeline()
first = executor.run(pipeline=pipeline)["probe/result"]["status"]
read = [locked()]
stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}
rows, _ = status.get_pipeline_status(None, False, stages, pipeline)
read.append(labels(pipeline.ensure_fingerprint("probe/result")))
second = executor.run(pipeline=pipeline)["probe/result"]["status"]
read.append(locked())
print(json.dumps({"runs": [first, second], "status": [row["status"] for row in rows], "labels": read}))
"""
# Loads the pipeline and fingerprints its stage, then imports the pipeline's file again as a new
# module, as watch mode's reload does, and fingerprints that module's stage; prints both manifests.
_REIMPORT_PROCESS_RUN = """import json
import pathlib
import sys

import pytest
from tests.fingerprint import source_races

from pivot import api


def fingerprinted(module):
    info = module.pipeline.get_stage("probe/result")
    return api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest


root = pathlib.Path(sys.argv[1])
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    route = source_races.Route(root, "pipeline", "project")
    first = fingerprinted(route.load(patch))
    second = fingerprinted(source_races.import_with(route.name, route.loader(), str(route.path)))
    print(json.dumps([first, second]))
"""
_LITERAL_KEYS_CONTAINER = "{1: _H0, 2: _H1}"
# The output of `_helper_keyed` over `_LITERAL_KEYS_CONTAINER`, by the values of `_H0` and `_H1`;
# at (2, 1) each key equals the other holder's value.
_CROSSED_KEYS_OUTPUTS = {(2, 1): "6", (3, 1): "7"}
# Both loads of `held` run this source; `order`'s source gives each its tag and value, so a
# source edit of `order` moves the values. Only the tag on `read`, which no walk reads, tells the
# two namespaces apart.
_LOADS_HELD_SOURCE = b"""import sys

import order

META, VALUE = order.METAS.pop(0)


def read():
    return VALUE


read.tag = META
order.LOADS.append(sys.modules[__name__])
"""
# The first member copies its holder's value; the literal 1 equals one holder's value on both
# sides of a swap of the values 1 and 2.
_COPY_AND_LITERAL_PIPELINE_SOURCE = b"""import functools

import order
from pivot import Pipeline, stage

H0, H1 = order.LOADS


def _helper_weighted(pairs):
    return sum(weight * reader() * (1 if reader.tag == "left" else 2) for weight, reader in pairs)


_BOUND = functools.partial(_helper_weighted, frozenset(((H0.VALUE, H0.read), (1, H1.read))))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
_COPY_AND_LITERAL_OUTPUTS = {(1, 2): "5", (2, 1): "6"}
# Loads `order`, both loads of `held` and the pipeline, then prints the stage's output and its
# fresh manifest.
_LOADS_PROCESS_RUN = """import json
import pathlib
import sys

import pytest
from tests.fingerprint import source_races

from pivot import api


root = pathlib.Path(sys.argv[1])
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    source_races.Route(root, "order", "project").load(patch)
    held = source_races.Route(root, "held", "project")
    held.load(patch)
    source_races.import_with(held.name, held.loader(), str(held.path))
    module = source_races.Route(root, "pipeline", "project").load(patch)
    info = module.pipeline.get_stage("probe/result")
    output = info["func"]()
    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    print(json.dumps([output, manifest], sort_keys=True, separators=(",", ":")))
"""
# Each holder's metadata holds an object no row reads, of a type of its own: that type alone tells
# the two holders apart.
_TYPED_HELD_SOURCE = b"""import typing
import order

META = order.METAS.pop(0)


def hinted() -> typing.Annotated[int, META]:
    return 0


def marker(value=0):
    return value


def read():
    meta = typing.get_type_hints(hinted, include_extras=True)["return"].__metadata__[0]
    return marker() * (1 if type(meta).__name__ == "Random" else 2)
"""
_TYPED_PROCESS_MANIFEST = """import functools
import json
import pathlib
import random
import sys

import pytest
from tests.fingerprint import source_races

from pivot import api


root = pathlib.Path(sys.argv[1])
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    order = source_races.Route(root, "order", "project").load(patch)
    held_route = source_races.Route(root, "held", "project")
    module = source_races.Route(root, "pipeline", "project").load(patch)
    info = module.pipeline.get_stage("probe/result")
    manifests = []
    # The first pair of holders stays alive, so the second pair's unread objects sit at other
    # addresses: a label drawn from an address would differ between the two fingerprints.
    kept = []
    for _ in range(2):
        patch.setattr(order, "METAS", [random.Random(1), random.SystemRandom()])
        left, right = held_route.load(patch), held_route.load(patch)
        kept.append((left, right))
        patch.setattr(left.marker, "__defaults__", (1,))
        patch.setattr(right.marker, "__defaults__", (2,))
        patch.setattr(module, "_BOUND", functools.partial(module._helper_collect, {left.read, right.read}))
        assert info["func"]() == "5", info["func"]()
        manifests.append(api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest)
    print(json.dumps(manifests, sort_keys=True, separators=(",", ":")))
"""


def _helper_definitions(left: object, right: object, prelude: str = "") -> bytes:
    """`_DEFINITIONS_PIPELINE_TEMPLATE` with the defaults `left` and `right`, after `prelude`."""
    return (prelude + _DEFINITIONS_PIPELINE_TEMPLATE.format(left=left, right=right)).encode()


def _helper_cli_project(tmp_path: pathlib.Path, source: bytes) -> tuple[pathlib.Path, pathlib.Path]:
    """A git project whose `pipeline.py` is `source` and whose runs start one worker, and the home
    its commands run with."""
    root, home = helpers.git_project(tmp_path)
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "core.max_workers", "1"))
    (root / "pipeline.py").write_bytes(source)
    return root, home


def _helper_repro(root: pathlib.Path, home: pathlib.Path, **env: str) -> tuple[object, str, int]:
    """`pivot repro --json` with `env` in a new process: the stage's status in the run's report,
    its output after the run and the fallback warnings the run gave."""
    done = helpers.run_pivot(root, home, "repro", "--json", extra_env=env)
    helpers.ok(done)
    return (
        helpers.stage_statuses(done.stdout)["probe/result"],
        (root / "data" / "probe" / "result.txt").read_text(),
        done.stderr.count(shared.FALLBACK),
    )


def _helper_import(route: source_races.Route) -> types.ModuleType:
    """A new module object of `route`'s file, in `sys.modules` in place of the last, which no
    monkeypatch keeps for its undo."""
    return source_races.import_with(route.name, route.loader(), str(route.path))


def _helper_process(
    root: pathlib.Path, script: str, seed: str, *args: str
) -> subprocess.CompletedProcess[str]:
    """`script` run in a fresh process with hash seed `seed`, after checking that it succeeded."""
    tests_path = str(pathlib.Path(source_races.__file__).resolve().parents[2])
    result = subprocess.run(
        [sys.executable, "-c", script, str(root), *args],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join((tests_path, *sys.path)),
            "PYTHONHASHSEED": seed,
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result


def _helper_fresh_runs[Values: tuple[int, ...]](
    root: pathlib.Path,
    write: typing.Callable[[Values], None],
    script: str,
    moves: tuple[Values, Values],
    outputs: dict[Values, str],
    fallbacks: dict[Values, int],
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """The manifests `script` prints, run in a fresh process, each with a hash seed of its own,
    after `write` writes the sources of the values `moves` gives before the edit, again, and after
    it, with a record of each run's fallback warnings and whether the unchanged run kept the
    manifest; after checking that each run gives the output `outputs` names for its values and
    the fallback warnings `fallbacks` names, that the unchanged run keeps the manifest exactly
    when it takes no fallback, and that the edit changes the manifest."""
    runs = list[tuple[Values, str, dict[str, str], int]]()
    for seed, values in (("1", moves[0]), ("2", moves[0]), ("3", moves[1])):
        write(values)
        result = _helper_process(root, script, seed)
        output, manifest = json.loads(result.stdout)
        runs.append((values, output, manifest, result.stderr.count(shared.FALLBACK)))
    record: dict[str, object] = {
        "fallback warnings": [(values, warnings) for values, _, _, warnings in runs],
        "unchanged run kept the manifest": runs[1][2] == runs[0][2],
    }
    assert [output for _, output, _, _ in runs] == [outputs[values] for values, _, _, _ in runs], (
        record
    )
    assert record == {
        "fallback warnings": [(values, fallbacks[values]) for values, _, _, _ in runs],
        "unchanged run kept the manifest": fallbacks[moves[0]] == 0,
    }, record
    assert runs[2][2] != runs[0][2], f"The edit must change the manifest; {record}"
    return [manifest for _, _, manifest, _ in runs], record


def _helper_write_metas(order: source_races.Route, values: tuple[int, int]) -> None:
    """Write `order`, which gives each load of `held` its tag and value in turn."""
    metas = [("left", values[0]), ("right", values[1])]
    order.write(f"METAS = {metas!r}\nLOADS = []\n".encode())


def _helper_assert_fresh_runs[Values: tuple[int, ...]](
    root: pathlib.Path,
    write: typing.Callable[[Values], None],
    script: str,
    moves: tuple[Values, Values],
    outputs: dict[Values, str],
    fallbacks: dict[Values, int],
    value_key: str,
) -> None:
    """`_helper_fresh_runs`, each run's manifest holding `value_key`."""
    manifests, record = _helper_fresh_runs(root, write, script, moves, outputs, fallbacks)
    assert all(value_key in manifest for manifest in manifests), record


def test_hint_metadata_keeps_no_old_module_alive_after_a_reload(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A relation digest reads the `Annotated` metadata of a `type` alias in the return hint of
    each holder module's `hinted`, an alias whose value a function of that module evaluates.
    The hints with that metadata are resolved on each read, not kept by function, so after a
    fingerprint that takes the fallback, a re-import as watch mode's, which drops the old
    modules, leaves the old modules' `read` and `hinted` dead."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    order_route = source_races.Route(same_stat_project, "order", "project")
    order_route.write(_SCALAR_ORDER_SOURCE)
    order = order_route.load(monkeypatch)
    monkeypatch.setattr(order, "METAS", [("left", 1), ("right", 2)])
    monkeypatch.setattr(order, "READERS", list[types.FunctionType]())
    held_route = source_races.Route(same_stat_project, "held", "project")
    held_route.write(_ALIAS_HELD_SOURCE)
    held_route.load(monkeypatch)
    _helper_import(held_route)
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_SCALAR_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == "5"
    shared.metadata_manifest(info, caplog, 1, _SCALAR_VALUE_KEY)
    old = [
        weakref.ref(function)
        for reader in order.READERS
        for function in (reader, reader.__globals__["hinted"])
    ]
    del module, info
    order.READERS.clear()
    order.METAS.extend([("left", 1), ("right", 2)])
    del sys.modules[pipeline_route.name], sys.modules[held_route.name]
    loaded_source.prune()
    # This cache keeps the old stage function, and through its globals the old modules, alive
    # after a re-import, a retention outside the fallback's labels that BET-36 files
    # (dispatch://BET-36/comment/65565314-b595-4081-a639-b7f0a54a0ee9).
    fingerprint._getclosurevars_cache.clear()
    # The cache of plain type hints keeps `hinted`'s alias, and through the function that
    # evaluates the alias's value the old modules, alive after a re-import (BET-2714).
    fingerprint._get_type_hints_cache.clear()
    _helper_import(held_route)
    _helper_import(held_route)
    _helper_import(pipeline_route)
    gc.collect()
    alive = [reference() is not None for reference in old]
    assert not any(alive), f"The old modules' `read` and `hinted`, in turn, still alive: {alive}"


def test_a_move_along_the_symmetry_reruns_in_a_fresh_process(tmp_path: pathlib.Path) -> None:
    """`pivot repro`, a source edit that swaps the holders' values, and `pivot repro` in a new
    process: the new process draws labels of its own, so the stage runs again and writes the new
    output, with one fallback warning in each run."""
    root, home = _helper_cli_project(tmp_path, _helper_definitions(1, 2))
    assert _helper_repro(root, home) == ("ran", "5", 1)
    (root / "pipeline.py").write_bytes(_helper_definitions(2, 1))
    status, output, warnings = _helper_repro(root, home)
    assert output == "4", "A move between two processes must rerun the stage, not keep its output"
    assert (status, warnings) == ("ran", 1)


# Two enum classes of one name and other members, `ModeL` and `ModeR`, which the holders' values
# reach, so the value-blind graph writes each class's key as `<name>@*`, with no identity forms,
# and with no code digest where the class has no source: classes with no source of their own, and
# classes with source that factories make, whose keys end in an identity digest, as the module
# holds neither by its name.
_VALUE_CLASSES = {
    "no-source": (
        'import enum\n\nModeL = enum.IntEnum("Mode", "A B")\nModeR = enum.IntEnum("Mode", "A B C")\n'
    ),
    "identity-digest": """import enum


def _left_mode():
    class Mode(enum.IntEnum):
        A = 1
        B = 2

    return Mode


def _right_mode():
    class Mode(enum.IntEnum):
        A = 1
        B = 2
        C = 3

    return Mode


ModeL = _left_mode()
ModeR = _right_mode()
""",
}


@pytest.mark.parametrize("classes", list(_VALUE_CLASSES))
def test_classes_the_values_reach_rerun_with_the_fallback(
    tmp_path: pathlib.Path, classes: str
) -> None:
    """`pivot repro`, `pivot repro` again with nothing changed, a source edit that swaps the
    holders' values, members of two classes the value-blind graph writes as `<name>@*`, and
    `pivot repro`, each in a new process. The value-blind graph leaves out what tells the classes
    apart, as it does on both sides of a swap, so each run takes the fallback with its warning,
    and the swap writes the new output."""
    prelude = _VALUE_CLASSES[classes]
    root, home = _helper_cli_project(tmp_path, _helper_definitions("ModeL.A", "ModeR.B", prelude))
    runs = [_helper_repro(root, home), _helper_repro(root, home)]
    (root / "pipeline.py").write_bytes(_helper_definitions("ModeR.B", "ModeL.A", prelude))
    runs.append(_helper_repro(root, home))
    assert runs == [("ran", "5", 1), ("ran", "5", 1), ("ran", "4", 1)]


def test_a_value_and_an_absence_swapped_at_run_time_rerun_in_a_fresh_process(
    tmp_path: pathlib.Path,
) -> None:
    """`pivot repro`, an edit that moves the run-time `__defaults__` of `(2,)` from one holder to
    the other, so the value and the explicit absence swap holders while both definitions still
    write `x=(1,)`, and `pivot repro` in a new process: the value-blind graph masks the absence
    as it masks the value, so the stage runs again and writes the moved output, with one fallback
    warning in each run."""
    source = _VALUE_AND_ABSENCE_PIPELINE_TEMPLATE.format
    root, home = _helper_cli_project(tmp_path, source(valued="right").encode())
    before = _helper_repro(root, home)
    (root / "pipeline.py").write_text(source(valued="left"))
    after = _helper_repro(root, home)
    assert [before[1], after[1]] == [
        "[('left', (1,)), ('right', 2)]",
        "[('left', 2), ('right', (1,))]",
    ], "A value and an absence that swap holders must rerun the stage, not keep its output"
    assert [before, after] == [("ran", before[1], 1), ("ran", after[1], 1)]


def test_a_move_along_the_symmetry_reruns_after_a_watch_reload(tmp_path: pathlib.Path) -> None:
    """In one process: a run, a source edit that swaps the holders' values, a reload through
    `Engine._reload_registry` after the caches watch mode clears, and a run of the reloaded
    pipeline. The reload labels the holders anew, so the stage runs again and writes the new
    output, with one fallback warning for each loaded pipeline."""
    root, _ = _helper_cli_project(tmp_path, _helper_definitions(1, 2))
    result = _helper_process(root, _WATCH_RELOAD_RUN, "1", _helper_definitions(2, 1).decode())
    runs = json.loads(result.stdout)
    assert [output for _, output in runs] == ["5", "4"], f"A reload must rerun the stage: {runs}"
    assert [status for status, _ in runs] == ["ran", "ran"]
    assert result.stderr.count(shared.FALLBACK) == 2, result.stderr


def test_one_loaded_pipeline_reads_one_label_for_its_status_and_runs(
    tmp_path: pathlib.Path,
) -> None:
    """Through the installed package's Python API in one process, against the one pipeline
    `discovery.discover_pipeline` loads: `executor.run(pipeline=...)`, then
    `status.get_pipeline_status` on that pipeline, then `executor.run(pipeline=...)` again with
    nothing changed. The pipeline's memo (`Pipeline.ensure_fingerprint`) keeps the label the
    first run wrote to the lock, so the status reads the stage as cached and the second run is
    cached, with one fallback warning in the process."""
    root, _ = _helper_cli_project(tmp_path, _helper_definitions(1, 2))
    result = _helper_process(root, _LOADED_PIPELINE_RUN, "1")
    run = json.loads(result.stdout)
    first, *later = run["labels"]
    assert shared.DEFAULT_VALUE_KEY in first, run
    assert later == [first, first], f"The status and both runs must read one label: {run}"
    assert run["status"] == ["cached"], run
    assert run["runs"] == ["ran", "cached"], run
    assert (root / "data" / "probe" / "result.txt").read_text() == "5"
    assert result.stderr.count(shared.FALLBACK) == 1, result.stderr


def test_an_unchanged_fresh_process_reruns_a_fallback_stage_with_the_manifest_cache_on(
    tmp_path: pathlib.Path,
) -> None:
    """Holders whose values `pipeline.py` reads from the environment at import, run by `pivot
    repro` in new processes with the manifest cache on: an unchanged second process draws labels
    of its own and no stored manifest replays the first's, so the stage runs again; a swap of the
    values through the environment, which leaves every source file as it was, gives the new
    output. One fallback warning in each run."""
    root, home = _helper_cli_project(
        tmp_path,
        _helper_definitions(
            'int(os.environ["PROBE_LEFT"])', 'int(os.environ["PROBE_RIGHT"])', "import os\n"
        ),
    )
    assert _helper_repro(root, home, PROBE_LEFT="1", PROBE_RIGHT="2") == ("ran", "5", 1)
    status, output, warnings = _helper_repro(root, home, PROBE_LEFT="1", PROBE_RIGHT="2")
    assert status == "ran", "An unchanged fresh process must rerun a fallback stage, not replay it"
    assert (output, warnings) == ("5", 1)
    status, output, warnings = _helper_repro(root, home, PROBE_LEFT="2", PROBE_RIGHT="1")
    assert (output, status, warnings) == ("4", "ran", 1)


def test_a_seeded_global_random_gives_new_labels_across_a_reimport(
    same_stat_project: pathlib.Path,
) -> None:
    """A pipeline module that calls `random.seed(0)` at import, fingerprinted, imported again as
    watch mode's reload does and fingerprinted again, in one process: the label comes from no
    generator a module can seed, so the two fingerprints' `values:` entries differ and nothing
    else does."""
    source_races.Route(same_stat_project, "pipeline", "project").write(
        _helper_definitions(1, 2, "import random\n\nrandom.seed(0)\n")
    )
    result = _helper_process(same_stat_project, _REIMPORT_PROCESS_RUN, "1")
    first, second = json.loads(result.stdout)
    key = shared.DEFAULT_VALUE_KEY
    assert first[key] != second[key], "A seeded global `random` must not repeat the label"
    assert {name: value for name, value in first.items() if name != key} == {
        name: value for name, value in second.items() if name != key
    }
    assert result.stderr.count(shared.FALLBACK) == 2, result.stderr


def test_each_fingerprint_off_the_memo_draws_a_label_of_its_own(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two calls of `pivot.api.stage_fingerprint` on the fallback stage give two manifests that
    differ only in their `values:` entries, with a warning each
    (`shared_key_routes.metadata_manifest`), while two calls of `Pipeline.ensure_fingerprint` on
    one loaded pipeline give one manifest and one warning."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_helper_definitions(1, 2))
    module = route.load(monkeypatch)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == "5"
    shared.metadata_manifest(info, caplog, 1, shared.DEFAULT_VALUE_KEY)
    memo = [module.pipeline.ensure_fingerprint("probe/result") for _ in range(2)]
    assert memo[1] == memo[0], "One loaded pipeline must keep one label"
    assert shared.fallback_count(caplog) == 1


def _helper_replaced(source: bytes, *edits: tuple[bytes, bytes]) -> bytes:
    """`source` with each `(old, new)` edit made once, each `old` found exactly once."""
    for old, new in edits:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


# A tuple nested 1,500 deep, past Python's default recursion limit, which the holders' frozenset
# holds beside them.
_DEEP_DEPTH = 1500
_DEEP_PRELUDE = f"_DEEP = 0\nfor _ in range({_DEEP_DEPTH}):\n    _DEEP = (_DEEP,)\n"


def test_a_member_nested_past_the_recursion_limit_beside_the_holders_takes_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The value-blind graph re-forms each member of the holders' frozenset with the copies of
    their values masked. A member nested past the recursion limit is masked as any other, so the
    stage takes the fallback as it does beside a shallow member, with no error."""
    assert sys.getrecursionlimit() < _DEEP_DEPTH, "The member must nest past the limit"
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    source = _helper_replaced(
        _helper_definitions(1, 2, _DEEP_PRELUDE),
        (b"for holder in holders)", b"for holder in holders if callable(holder))"),
        (b"frozenset(_HOLDERS.values())", b"frozenset((*_HOLDERS.values(), _DEEP))"),
    )
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(source)
    module = route.load(monkeypatch)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == "5"
    shared.metadata_manifest(info, caplog, 1, shared.DEFAULT_VALUE_KEY)


# Two holders of one key, told apart by an unread tag, with the defaults `{left}` and `{right}`,
# in a dict beside `_TABLE`, a tuple of `{size}` pairs, which `{entries}` places as a value or as
# a key.
_TABLE_ENTRIES_TEMPLATE = """import functools

from pivot import Pipeline, stage

_TABLE = tuple((i, (i * 2, str(i))) for i in range({size}))


def _helper(x={left}):
    return x


_helper.tag = "left"
_LEFT = _helper


def _helper(x={right}):
    return x


_helper.tag = "right"
_RIGHT = _helper


def _helper_collect(entries):
    return sum(
        len(repr(part())) * (1 if part.tag == "left" else 2)
        for entry in entries.items()
        for part in entry
        if callable(part)
    )


_BOUND = functools.partial(_helper_collect, {entries})


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe{size}") as pipeline:
    result()
"""


@pytest.mark.parametrize(
    ("left", "right", "output"),
    [
        pytest.param("1", "2", "3", id="scalars"),
        # A frozenset of scalars records its form's text, which a part that is not a scalar can
        # equal, so the value-blind graph looks for copies in parts, not only in scalars.
        pytest.param("frozenset({1})", "frozenset({2})", "42", id="structured"),
    ],
)
@pytest.mark.parametrize(
    "entries",
    [
        pytest.param("{_LEFT: _TABLE, _RIGHT: 0}", id="value"),
        pytest.param("{_TABLE: _LEFT, 0: _RIGHT}", id="key"),
    ],
)
def test_a_large_value_beside_holders_is_formed_a_bounded_number_of_times(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    entries: str,
    left: str,
    right: str,
    output: str,
) -> None:
    """The relation digest forms each value the graphs label once, as a tree
    (`_RelationBuilder`), and draws both graphs from that tree, though they read `_TABLE` as a
    key, an entry and a member of its dict: so `_TABLE` enters a tree builder once per
    fingerprint, each structured default exactly twice, once inside its holder's identity and
    once as its observation root, and the number of `_form` calls in a fingerprint does not grow
    with the table's size. The test spies on private functions because how often a
    value is formed is the cost it bounds, and only `_form`, `_FormBuilder.enter`, which every part
    of every form takes, and `_FormBuilder.leave`, which a part met again in a builder's memo does
    not take, show it. Each size has a pipeline of its own, as its relation graphs are another stage's, not a
    swap of this one's."""
    forms = mocker.spy(fingerprint, "_form")
    enters = mocker.spy(fingerprint._FormBuilder, "enter")
    leaves = mocker.spy(fingerprint._FormBuilder, "leave")
    calls = list[int]()
    trees = list[int]()
    defaults_formed = list[list[int]]()
    route = source_races.Route(same_stat_project, "pipeline", "project")
    for size in (20, 2000):
        source = _TABLE_ENTRIES_TEMPLATE.format(size=size, entries=entries, left=left, right=right)
        route.write(source.encode())
        module = route.load(monkeypatch)
        stage = f"probe{size}/result"
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage(stage))
        assert info["func"]() == output
        forms.reset_mock()
        enters.reset_mock()
        leaves.reset_mock()
        manifest = api.stage_fingerprint(stage, info, use_manifest_cache=False).manifest
        assert shared.DEFAULT_VALUE_KEY in manifest, manifest
        calls.append(forms.call_count)
        trees.append(
            sum(
                type(call.args[0]) is fingerprint._RelationBuilder
                for call in enters.call_args_list
                if call.args[1] is module._TABLE
            )
        )
        formed = [
            call.args[1].value
            for call in leaves.call_args_list
            if type(call.args[0]) is fingerprint._RelationBuilder
        ]
        # A scalar default takes no row, so no frame leaves it.
        defaults_formed.append(
            [
                sum(value is default for value in formed)
                for default in (module._LEFT.__defaults__[0], module._RIGHT.__defaults__[0])
                if not isinstance(default, int)
            ]
        )
    assert calls[1] == calls[0], f"_form calls by size 20 and 2,000: {calls}"
    assert trees == [1, 1], f"Tree builders the table entered per fingerprint: {trees}"
    assert all(count == 2 for counts in defaults_formed for count in counts), (
        f"Times each structured default was formed per fingerprint: {defaults_formed}"
    )


# Three holders of one key, told apart by an unread tag; the first two observe one frozenset
# object, so the relation digest is asked for that value's tree once for each of them.
_SHARED_DEFAULT_SOURCE = b"""import functools

from pivot import Pipeline, stage

_SHARED = frozenset({1})


def _helper(x=_SHARED):
    return x


_helper.tag = 1
_H0 = _helper


def _helper(x=_SHARED):
    return x


_helper.tag = 2
_H1 = _helper


def _helper(x=frozenset({2})):
    return x


_helper.tag = 3
_H2 = _helper


def _helper_collect(helpers):
    return sum(min(helper()) * helper.tag for helper in helpers)


_BOUND = functools.partial(_helper_collect, (_H0, _H1, _H2))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""


def test_a_value_two_holders_observe_is_formed_once_per_fingerprint(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """Two holders that observe one object ask the relation digest for its tree twice, which
    forms it once (`_RelationForms.root`) and gives both the same tree. The test spies on the
    private `_relation_root_form`, which forms each value root, as how often a value is formed is
    the cost it bounds."""
    roots = mocker.spy(fingerprint, "_relation_root_form")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_SHARED_DEFAULT_SOURCE)
    module = route.load(monkeypatch)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == "9"
    roots.reset_mock()
    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert shared.DEFAULT_VALUE_KEY in manifest, manifest
    formed = [
        (kind, id(value), subject)
        for kind, value, subject in (call.args[0] for call in roots.call_args_list)
    ]
    shared_roots = [root for root in formed if root[1] == id(module._SHARED)]
    assert len(shared_roots) == 1, f"Roots formed for the shared default: {shared_roots}"


# Two holders of one key, told apart by an unread tag, each with a default that holds the holder
# itself and its value, written by `{defaults}`.
_SELF_DEFAULT_TEMPLATE = """import functools

from pivot import Pipeline, stage


def _helper(x=None):
    return x


_helper.tag = "left"
_LEFT = _helper


def _helper(x=None):
    return x


_helper.tag = "right"
_RIGHT = _helper
{defaults}


def _helper_collect(helpers):
    return sum(
        min(part for part in helper() if type(part) is int) * (1 if helper.tag == "left" else 10)
        for helper in helpers
    )


_BOUND = functools.partial(_helper_collect, frozenset((_LEFT, _RIGHT)))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize(
    "default",
    [
        pytest.param("frozenset(({value}, {holder}))", id="set"),
        pytest.param("({holder}, {value})", id="tuple"),
    ],
)
def test_a_default_that_holds_its_own_holder_takes_the_fallback_on_a_swap(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    default: str,
) -> None:
    """Each holder's default holds the holder itself, so the holder's identity reaches its own
    default and, through it, the holder again: the relation digest forms such a default inside
    the identity, where the cycle back to the holder is written as a cycle, and the symmetric
    holders take the fallback before and after a swap of their values."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    for (left, right), output in (((1, 2), "21"), ((2, 1), "12")):
        defaults = "".join(
            f"{holder}.__defaults__ = ({default.format(value=value, holder=holder)},)\n"
            for holder, value in (("_LEFT", left), ("_RIGHT", right))
        )
        route.write(_SELF_DEFAULT_TEMPLATE.format(defaults=defaults).encode())
        module = route.load(monkeypatch)
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
        assert info["func"]() == output
        shared.metadata_manifest(info, caplog, 1, shared.DEFAULT_VALUE_KEY)


# Two holders of one key, told apart only by a tag no walk reads, in `{container}`: one holder's
# default is `{left}` and the other's `{right}`, where `Kind` is a user class and `other` a user
# function. `{beside}` adds what the partial binds after them.
_CODE_DEFAULT_TEMPLATE = """import functools

from pivot import Pipeline, stage


class Kind:
    pass


def other():
    return 0


def _helper(x={left}):
    return x


_helper.tag = "left"
_LEFT = _helper


def _helper(x={right}):
    return x


_helper.tag = "right"


def _shown(value):
    return getattr(getattr(value, "func", value), "__name__", value)


def _helper_collect(helpers, *beside):
    return sorted((helper.tag, _shown(helper())) for helper in helpers)


_HELD = {container}((_LEFT, _helper))
_BOUND = functools.partial(_helper_collect, _HELD{beside})


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""


# What the partial binds beside the holders: nothing; each holder beside a copy of its value; and
# the holders' container again, which the relation digest's builder meets as a repeated subtree.
_CODE_DEFAULT_BESIDE = {
    "alone": "",
    "copies": (
        ", {container}(((_LEFT.__defaults__[0], _LEFT), (_helper.__defaults__[0], _helper)))"
    ),
    "again": ", (_HELD,)",
}


@pytest.mark.parametrize("beside", list(_CODE_DEFAULT_BESIDE))
@pytest.mark.parametrize(("container", "fallbacks"), [("frozenset", 1), ("tuple", 0)])
@pytest.mark.parametrize(
    "code", ["Kind", "other", pytest.param("functools.partial(other)", id="partial")]
)
def test_a_class_or_function_default_swapped_with_a_value_reruns_the_stage(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    code: str,
    container: str,
    fallbacks: int,
    beside: str,
) -> None:
    """One holder's default is a user class or function, or a partial of a function, which
    records an absence, and the other's is 1; a source edit swaps them. What moves with the value
    is left out of the value-blind graph: the class or function a masked holder's identity reaches
    inside the container, at each place the builder meets the container, and a copy of the value
    with what the copy reaches, the partial's function included. So the set's symmetric holders
    take the fallback in both fingerprints, and the tuple's manifest changes."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    outputs = list[str]()
    manifests = list[dict[str, str]]()
    for left, right in ((code, "1"), ("1", code)):
        source = _CODE_DEFAULT_TEMPLATE.format(
            left=left,
            right=right,
            container=container,
            beside=_CODE_DEFAULT_BESIDE[beside].format(container=container),
        )
        route.write(source.encode())
        module = route.load(monkeypatch)
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
        outputs.append(info["func"]())
        manifests.append(
            shared.metadata_manifest(info, caplog, fallbacks, shared.DEFAULT_VALUE_KEY)
        )
    assert outputs[0] != outputs[1]
    assert manifests[0] != manifests[1] or fallbacks, "A source swap of the values must rerun"


# Two holders of one key in `{held}`, which closures made by `make` reach from the object
# `{holder}` names, told apart only by a tag on each closure that no walk reads, or by the
# container's keys; `{left}` and `{right}` define each holder, with what follows it, `{inner}`
# and `{read}` are how `make` reaches its value, and `{after}` follows the right holder. Neither
# holder stays bound to the module's name, which would tell them apart. Each helper writes
# `SCALE`, or a function's default, from text of the statement that uses it.
_CLASS_BODY_TEMPLATE = """{future}import builtins
import builtins as b
import contextlib
import dataclasses
import enum
import functools
import inspect
import logging
import sys
import typing

import pydantic
from pivot import Pipeline, stage

_EXEC = exec
_BOX = [0]
_REG = []
A = 1
B = 2


class UnitA:
    pass


class UnitB:
    pass


class Number(enum.IntEnum):
    ONE = 1
    TWO = 2


def from_hint(func):
    func.__defaults__ = (typing.get_args(func.__annotations__["x"])[1],)
    return func


def _set(name, value):
    sys._getframe(1).f_locals[name] = value


def _mark(namespace, value):
    namespace["SCALE"] = value
    return lambda function: function


def _write(frame, value):
    frame.f_locals["SCALE"] = value


def _frame():
    return sys._getframe(1)


def outside_ns(func):
    func(sys._getframe(1).f_locals)


def setscale(value):
    def decorate(cls):
        cls.SCALE = value
        return cls

    return decorate


def renew(value):
    def decorate(cls):
        namespace = {{"SCALE": value, "__module__": cls.__module__}}
        namespace["__qualname__"] = cls.__qualname__
        return type(cls.__name__, (cls,), namespace)

    return decorate


def made_holder(cls):
    namespace = {{"SCALE": cls.read(None), "__module__": cls.__module__}}
    namespace["__qualname__"] = cls.__qualname__
    return type(cls.__name__, (cls,), namespace)


_ELSEWHERE = {{"__name__": "helpers"}}
_EXEC(
    "def made_elsewhere(cls):\\n"
    + "    return type(cls.__name__, (cls,), {{'SCALE': cls.read(None)}})\\n",
    _ELSEWHERE,
)
made_elsewhere = _ELSEWHERE["made_elsewhere"]


def from_type_parameter(func):
    parameter = func.__type_params__[0]
    if parameter.has_default():
        hint = parameter.__default__
    else:
        hint = parameter.__bound__ or parameter.__constraints__[0]
    func.__defaults__ = (typing.get_args(hint)[0],)
    return func


def wraps_cell(value):
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args):
            return func(*args) + value

        return wrapper

    return decorate


def wraps_default(value):
    def decorate(func):
        @functools.wraps(func)
        def wrapper(x=value):
            return func(x)

        return wrapper

    return decorate


def wraps_value(value):
    def decorate(cls):
        @functools.wraps(cls)
        def wrapper(*args):
            return value

        return wrapper

    return decorate


class DropMeta(type):
    def __new__(mcs, name, bases, namespace):
        kept = {{
            key: item
            for key, item in namespace.items()
            if key not in ("__firstlineno__", "__static_attributes__")
        }}
        kept["SCALE"] = namespace["read"](None)
        return type(name, bases, kept)


def made_no_base(cls):
    namespace = {{"SCALE": cls.read(None), "read": cls.read, "__module__": cls.__module__}}
    namespace["__qualname__"] = cls.__qualname__
    return type(cls.__name__, (), namespace)


def copy_into_made(name, scale):
    def decorate(cls):
        namespace = {{"SCALE": scale(cls), name: vars(cls)[name], "__module__": cls.__module__}}
        namespace["__qualname__"] = cls.__qualname__
        return type(cls.__name__, (), namespace)

    return decorate


def swap_class(cls):
    class Made:
        SCALE = cls.read(None)
        read = cls.read

    Made.__qualname__ = cls.__qualname__
    return Made


def to_dataclass(cls):
    made = dataclasses.make_dataclass(
        cls.__name__,
        [("SCALE", int, dataclasses.field(default=cls.read(None)))],
        namespace={{"read": cls.read}},
        module=cls.__module__,
    )
    made.__qualname__ = cls.__qualname__
    return made


def curried(value):
    def outer():
        return setscale(value)

    return outer


def from_raw(cls):
    cls.SCALE = cls.RAW
    return cls


def outer_setscale(value):
    def decorate(cls):
        cls.C.SCALE = value
        return cls

    return decorate


class _Setter:
    def __init__(self, value):
        self.value = value

    def apply(self, cls):
        cls.SCALE = self.value
        return cls


class _SetterIndex:
    def __getitem__(self, value):
        return setscale(value)


SETTERS = _SetterIndex()


class _DefaultSetter:
    def __init__(self, value):
        self.value = value

    def apply(self, func):
        func.__defaults__ = (self.value,)
        return func


class _DefaultIndex:
    def __getitem__(self, value):
        return _DefaultSetter(value).apply


DEFAULT_SETTERS = _DefaultIndex()


class _Store:
    factory = 0


def factory_scale(value):
    def deco(func):
        setattr(_Store, func.__qualname__, value)
        return func

    return deco


def with_scale(value):
    class _Base:
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            cls.SCALE = value

    return _Base


def _with_scale(value):
    class Base:
        SCALE = value

    return Base


class Meta(type):
    def __new__(mcs, name, bases, namespace, scale=0):
        namespace["SCALE"] = scale
        return super().__new__(mcs, name, bases, namespace)


class RawMeta(type):
    def __new__(mcs, name, bases, namespace):
        namespace["SCALE"] = namespace.get("RAW")
        return super().__new__(mcs, name, bases, namespace)


class _RenameNamespace(dict):
    def __setitem__(self, key, value):
        super().__setitem__("SCALE" if key == "RAW" else key, value)


class RenameMeta(type):
    @classmethod
    def __prepare__(mcs, name, bases):
        return _RenameNamespace()

    def __new__(mcs, name, bases, namespace):
        return super().__new__(mcs, name, bases, dict(namespace))


class Sub:
    def __init_subclass__(cls, scale=0, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.SCALE = scale


class RawBase:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.SCALE = cls.RAW


class HookBase:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._init()


class InstHookBase:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls()._init()


class SetScale:
    def __init__(self, value):
        self.value = value

    def __set_name__(self, owner, name):
        owner.SCALE = self.value


class CallOnSetName:
    def __init__(self, func):
        self.func = func

    def __set_name__(self, owner, name):
        self.func(owner)


class _MethodSetter:
    def __init__(self, value, func):
        self.value, self.func = value, func

    def __set_name__(self, owner, name):
        setattr(owner, name, self.func)
        owner.SCALE = self.value


def scale_method(value):
    def deco(func):
        return _MethodSetter(value, func)

    return deco


class Base:
    pass


def make(held):
    inner = {inner}

    def _helper():
        return {read}

    _helper.__qualname__ = "_helper"
    return _helper


{left}
_LEFT = make({holder})
_LEFT.tag = "left"


{right}
_RIGHT = make({holder})
_RIGHT.tag = "right"
del {holder}
{after}

def _helper_collect(helpers):
    held = helpers.values() if type(helpers) is dict else helpers
    return sorted((helper.tag, helper()) for helper in held)


_BOUND = functools.partial(_helper_collect, {held})


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
# How `make` reaches the holders' values from the object it is given, by reader: the attribute
# `SCALE` of a class, or that enum member's value, also beside the class's method `read` held in a
# cell of its own, and also of a class made in another module, `helpers`; that of a class inside
# `Outer`, of the class `factory` makes, also where `factory` renames it `C`, or of the class
# `factory` registers in a box, with `Outer` or `factory` reached too; the default of the method
# `read` of a class `K`, also beside its method `other`'s, of a function `read`, of the function
# `read` that `factory` makes, with `factory` reached too, or of a `functools.wraps` wrapper of
# `read`; the cell of such a wrapper, also of one that wraps a class `F`; the property `read` of
# an instance of a class, or the method `read` of an instance of its nested class `Inner`; the
# `cache_parameters` of the `lru_cache` function `read`
# that `factory` makes; or a pydantic model's schema, the annotation of its field `SCALE`, or its
# `model_config` as a method reads it. Each with the name of that object and the shared key its
# holders write.
_CLASS_READERS = {
    "class": ("C", "held", "inner.SCALE", "values:const:pipeline.C.SCALE"),
    "member-value": ("C", "held", "inner.SCALE.value", "values:const:pipeline.C.SCALE"),
    "outer": ("Outer", "held.C", "(inner.SCALE, held.NAME)", "values:const:pipeline.Outer.C.SCALE"),
    "factory": (
        "factory",
        "held()",
        "(inner.SCALE, held.__name__)",
        "values:const:pipeline.factory.<locals>.C.SCALE",
    ),
    "renamed-factory": (
        "factory",
        "held()",
        "(inner.SCALE, held.__name__)",
        "values:const:pipeline.C.SCALE",
    ),
    "method": ("K", "held", "(inner.read(None), inner.NAME)", "values:default:pipeline.K.read.x"),
    "method-pair": (
        "K",
        "held",
        "(inner.read(None), inner.other(None), inner.NAME)",
        "values:default:pipeline.K.other.y",
    ),
    "registered-factory": (
        "factory",
        "(lambda box: (held(box), box[0].C)[1])([])",
        "(inner.SCALE, held.__name__)",
        "values:const:pipeline.factory.<locals>.Outer.C.SCALE",
    ),
    "class-and-method": (
        "C",
        "held.read",
        "(held.SCALE, inner(None))",
        "values:const:pipeline.C.SCALE",
    ),
    "class-and-property": (
        "C",
        "held",
        "(inner.SCALE, inner().read)",
        "values:const:pipeline.C.SCALE",
    ),
    "class-and-inner": (
        "C",
        "held",
        "(inner.SCALE, inner.Inner().read())",
        "values:const:pipeline.C.SCALE",
    ),
    "class-and-kept": (
        "C",
        "held.get()",
        "(held.SCALE, inner(1))",
        "values:const:pipeline.C.SCALE",
    ),
    "made-elsewhere": (
        "C",
        "held.read",
        "(held.SCALE, inner(None))",
        "values:const:helpers.C.SCALE",
    ),
    "function": ("read", "held", "inner()", "values:default:pipeline.read.x"),
    "wrapped-class": (
        "F",
        "held",
        "inner()",
        "values:const:pipeline._helper.inner.<wrapper>.value",
    ),
    "wrapper-cell": (
        "read",
        "held",
        "inner()",
        "values:const:pipeline._helper.inner.<wrapper>.value",
    ),
    "wrapper-default": (
        "read",
        "held",
        "inner()",
        "values:default:pipeline._helper.inner.<wrapper>.x",
    ),
    "cache-factory": (
        "factory",
        "held()",
        "(inner(), held.__name__)",
        "values:default:pipeline.factory.<locals>.read.cache_parameters",
    ),
    "function-factory": (
        "factory",
        "held()",
        "(inner(), held.__name__)",
        "values:default:pipeline._helper.inner.x",
    ),
    "model": (
        "M",
        "held",
        "inner.model_fields['SCALE'].annotation.__name__",
        "values:schema:pipeline.M",
    ),
    "schema": ("C", "held", "inner.model_json_schema()", "values:schema:pipeline.C"),
    "annotation": (
        "C",
        "held",
        "inner.model_fields['SCALE'].annotation",
        "values:schema:pipeline.C",
    ),
    "model-config": ("C", "held", "inner().show()", "values:default:pipeline.C.model_config"),
}
_FUTURE = "from __future__ import annotations\n"


class _HolderCase(typing.NamedTuple):
    """A holder of `_CLASS_BODY_TEMPLATE`: its source, with `{v}` where a source swap moves the
    value, the reader that reaches it (`_CLASS_READERS`), the two values the swap moves, what the
    module starts with, and what follows the right holder."""

    form: str
    reader: str = "class"
    values: tuple[str, str] = ("1", "2")
    future: str = ""
    after: str = ""


# Each holder whose value moves with text the value-blind graph hides: a class holder's statement
# whole, with its decorators, bases, keywords, body and every definition in it, as is that of a
# class at the end of a holder's `__wrapped__` chain, of a class whose MRO holds a class holder and
# of a decorated statement a class is made from, and everything the walk reaches through a class
# holder's namespace; a class's key's digest tail; a function holder's decorators, defaults,
# annotations and type parameters, as are those of each function on its `__wrapped__` chain; every
# definition around a holder, with every other definition in it, also one with no source; and the
# reads that hidden text makes, decided over both holders. One case is the other place where a
# value's text is masked: an enum class the values reach. One is a precision case: the string values
# `'0'` and `'1'`, which the tuple's positions equal, mask no position.
_HIDDEN_TEXT_CASES = {
    "top-level": _HolderCase("class C:\n    SCALE = {v}\n"),
    "annotated": _HolderCase("class C:\n    SCALE: int = {v}\n"),
    "unpacking": _HolderCase("class C:\n    SCALE, OTHER = {v}, 0\n"),
    "chained": _HolderCase("class C:\n    OTHER = SCALE = {v}\n"),
    "augmented": _HolderCase("class C:\n    SCALE = 0\n    SCALE += {v}\n"),
    "decorator": _HolderCase("@setscale({v})\nclass C:\n    pass\n"),
    "metaclass": _HolderCase("class C(metaclass=Meta, scale={v}):\n    pass\n"),
    "init-subclass": _HolderCase("class C(Sub, scale={v}):\n    pass\n"),
    "renew-subclass": _HolderCase("@renew({v})\nclass C:\n    SCALE = 0\n"),
    "decorator-override": _HolderCase("@setscale({v})\nclass C:\n    SCALE = 0\n"),
    "metaclass-override": _HolderCase("class C(metaclass=Meta, scale={v}):\n    SCALE = 0\n"),
    "annotation-decorator": _HolderCase("@setscale({v})\nclass C:\n    SCALE: int\n"),
    "enum-members": _HolderCase("class C(enum.Enum):\n    SCALE = {v}\n    OTHER = 9\n"),
    "method-default": _HolderCase(
        "class K:\n    NAME = 'x'\n\n    def read(self, x={v}):\n        return x\n", "method"
    ),
    "outer-class": _HolderCase(
        "class Outer:\n    NAME = 'x'\n\n    class C:\n        SCALE = {v}\n", "outer"
    ),
    "factory-class": _HolderCase(
        "def factory():\n    class C:\n        SCALE = {v}\n\n    return C\n", "factory"
    ),
    "factory-class-renamed": _HolderCase(
        "def factory():\n    class C:\n        SCALE = {v}\n\n"
        + "    C.__qualname__ = 'C'\n    return C\n",
        "renamed-factory",
    ),
    "if": _HolderCase("class C:\n    if True:\n        SCALE = {v}\n"),
    "try": _HolderCase(
        "class C:\n    try:\n        SCALE = {v}\n    except Exception:\n        pass\n"
    ),
    "with": _HolderCase("class C:\n    with contextlib.nullcontext():\n        SCALE = {v}\n"),
    "with-as": _HolderCase(
        "class C:\n    with contextlib.nullcontext({v}) as SCALE:\n        pass\n"
    ),
    "for": _HolderCase("class C:\n    for _ in (0,):\n        SCALE = {v}\n"),
    "for-target": _HolderCase("class C:\n    for SCALE in ({v},):\n        pass\n"),
    "while": _HolderCase("class C:\n    while True:\n        SCALE = {v}\n        break\n"),
    "match-case": _HolderCase("class C:\n    match 0:\n        case _:\n            SCALE = {v}\n"),
    "match-capture": _HolderCase(
        "class C:\n    match {v}:\n        case SCALE:\n            pass\n"
    ),
    "assignment-expression": _HolderCase("class C:\n    (SCALE := {v})\n"),
    "vars": _HolderCase("class C:\n    vars()['SCALE'] = {v}\n"),
    "exec": _HolderCase("class C:\n    exec('SCALE = {v}')\n"),
    "nested-namespace": _HolderCase(
        "class C:\n    def _init(namespace):\n        namespace['SCALE'] = {v}\n\n"
        + "    _init(vars())\n"
    ),
    "nested-frame": _HolderCase(
        "class C:\n    def _init():\n        sys._getframe(1).f_locals['SCALE'] = {v}\n\n"
        + "    _init()\n"
    ),
    "nested-decorator-vars": _HolderCase(
        "class C:\n    @_mark(vars(), {v})\n    def m(self):\n        return 0\n"
    ),
    "body-call-vars": _HolderCase("class C:\n    _mark(vars(), {v})\n"),
    "vars-override": _HolderCase("class C:\n    SCALE = 0\n    vars()['SCALE'] = {v}\n"),
    "exec-override": _HolderCase("class C:\n    SCALE = 0\n    exec('SCALE = {v}')\n"),
    "annotation-vars": _HolderCase("class C:\n    SCALE: int\n    vars()['SCALE'] = {v}\n"),
    "annotation-exec": _HolderCase("class C:\n    SCALE: int\n    exec('SCALE = {v}')\n"),
    "builtins-exec": _HolderCase("class C:\n    SCALE = 0\n    builtins.exec('SCALE = {v}')\n"),
    "builtins-vars": _HolderCase("class C:\n    SCALE = 0\n    builtins.vars()['SCALE'] = {v}\n"),
    "builtins-locals": _HolderCase(
        "class C:\n    SCALE = 0\n    builtins.locals()['SCALE'] = {v}\n"
    ),
    "builtins-eval-exec": _HolderCase(
        "class C:\n    SCALE = 0\n    builtins.eval(\"exec('SCALE = {v}')\")\n"
    ),
    "builtins-subscript": _HolderCase(
        "class C:\n    SCALE = 0\n    __builtins__['exec']('SCALE = {v}')\n"
    ),
    "getframe-passed": _HolderCase("class C:\n    SCALE = 0\n    _write(sys._getframe(), {v})\n"),
    "currentframe-passed": _HolderCase(
        "class C:\n    SCALE = 0\n    _write(inspect.currentframe(), {v})\n"
    ),
    "f-locals": _HolderCase("class C:\n    SCALE = 0\n    _frame().f_locals['SCALE'] = {v}\n"),
    "nested-call": _HolderCase(
        "class C:\n    def _make():\n        return {v}\n\n    SCALE = _make()\n"
    ),
    "unpacking-nested-call": _HolderCase(
        "class C:\n    def _m():\n        return 0\n\n    SCALE, OTHER = {v}, _m()\n"
    ),
    "pyd-annot-bodyname": _HolderCase(
        "class M(pydantic.BaseModel):\n    T: typing.ClassVar[type] = {v}\n    SCALE: T = 1\n",
        "model",
        ("int", "float"),
    ),
    "pyd-annot-direct": _HolderCase(
        "class M(pydantic.BaseModel):\n    SCALE: {v} = 1\n", "model", ("int", "float")
    ),
    "caller-frame": _HolderCase('class C:\n    _set("SCALE", {v})\n'),
    "getattr-builtin": _HolderCase("class C:\n    getattr(builtins, 'exec')('SCALE = {v}')\n"),
    "alias-of-exec": _HolderCase("class C:\n    _EXEC('SCALE = {v}')\n"),
    "alias-of-builtins": _HolderCase("class C:\n    b.exec('SCALE = {v}')\n"),
    "ann-get-args": _HolderCase(
        "class C:\n    _A: typing.Annotated[int, {v}]\n"
        + "    SCALE = typing.get_args(__annotations__['_A'])[1]\n"
    ),
    "ann-literal": _HolderCase(
        "class C:\n    _A: typing.Literal[{v}]\n"
        + "    SCALE = typing.get_args(__annotations__['_A'])[0]\n"
    ),
    "ann-self-annot": _HolderCase(
        "class C:\n    SCALE: typing.Literal[{v}]\n"
        + "    SCALE = typing.get_args(__annotations__['SCALE'])[0]\n"
    ),
    "ann-string": _HolderCase(
        "class C:\n    _A: 'typing.Literal[{v}]'\n    SCALE = __annotations__['_A']\n"
    ),
    "enum-auto-prev": _HolderCase(
        "class C(enum.Enum):\n    OTHER = {v}\n    SCALE = enum.auto()\n", "member-value"
    ),
    "alias-exec": _HolderCase("class C:\n    SCALE = 0\n    _EXEC('SCALE = {v}')\n"),
    "frame-f-locals": _HolderCase(
        "class C:\n    SCALE = 0\n    sys._getframe().f_locals['SCALE'] = {v}\n"
    ),
    "getattr-exec": _HolderCase(
        "class C:\n    SCALE = 0\n    getattr(builtins, 'exec')('SCALE = {v}')\n"
    ),
    "box-write": _HolderCase("class C:\n    _BOX[0] = {v}\n    SCALE = _BOX[0]\n"),
    "hook-classmethod": _HolderCase(
        "class C(HookBase):\n    @classmethod\n    def _init(cls):\n        cls.SCALE = {v}\n"
    ),
    "hook-dunder-class": _HolderCase(
        "class C(InstHookBase):\n    def _init(self):\n"
        + "        setattr(self.__class__, 'SCALE', {v})\n"
    ),
    "outside-setter-frame": _HolderCase(
        "class C:\n    def _setter(ns):\n        ns['SCALE'] = {v}\n\n    outside_ns(_setter)\n"
    ),
    "reg-append": _HolderCase("class C:\n    _REG.append({v})\n    SCALE = _REG[-1]\n"),
    "setname-setter": _HolderCase(
        "class C:\n    def _setter(owner):\n        owner.SCALE = {v}\n\n"
        + "    _d = CallOnSetName(_setter)\n"
    ),
    "sysmod-write": _HolderCase(
        "class C:\n    sys.modules[__name__]._TMP = {v}\n    SCALE = _TMP\n"
    ),
    "frame-direct": _HolderCase("class C:\n    sys._getframe(0).f_locals['SCALE'] = {v}\n"),
    "frame-inspect-over": _HolderCase(
        "class C:\n    SCALE = 0\n    inspect.currentframe().f_locals['SCALE'] = {v}\n"
    ),
    "lambda-frame": _HolderCase(
        "class C:\n    (lambda: sys._getframe(1).f_locals.__setitem__('SCALE', {v}))()\n"
    ),
    "lambda-frame-over": _HolderCase(
        "class C:\n    SCALE = 0\n"
        + "    (lambda: sys._getframe(1).f_locals.__setitem__('SCALE', {v}))()\n"
    ),
    "meth-deco-setname": _HolderCase(
        "class C:\n    SCALE = 0\n\n    @scale_method({v})\n    def m(self):\n        return 0\n"
    ),
    "meth-deco-setname-bare": _HolderCase(
        "class C:\n    @scale_method({v})\n    def m(self):\n        return 0\n"
    ),
    "factory-deco": _HolderCase(
        "@factory_scale({v})\ndef factory():\n    class C:\n        SCALE = _Store.factory\n\n"
        + "    return C\n",
        "factory",
        after="_Store.factory = 0\n",
    ),
    "outer-class-deco": _HolderCase(
        "@outer_setscale({v})\nclass Outer:\n    NAME = 'x'\n\n    class C:\n        SCALE = 0\n",
        "outer",
    ),
    "base-call-arg": _HolderCase("class C(with_scale({v})):\n    pass\n"),
    "base-call-arg-over": _HolderCase("class C(with_scale({v})):\n    SCALE = 0\n"),
    "base-init-reads-raw": _HolderCase("class C(RawBase):\n    RAW = {v}\n"),
    "deco-attr": _HolderCase("@_Setter({v}).apply\nclass C:\n    SCALE = 0\n"),
    "deco-curried": _HolderCase("@curried({v})()\nclass C:\n    SCALE = 0\n"),
    "deco-lambda": _HolderCase(
        "@(lambda cls: setattr(cls, 'SCALE', {v}) or cls)\nclass C:\n    SCALE = 0\n"
    ),
    "deco-reads-raw": _HolderCase("@from_raw\nclass C:\n    RAW = {v}\n"),
    "deco-subscript": _HolderCase("@SETTERS[{v}]\nclass C:\n    SCALE = 0\n"),
    "meta-reads-raw": _HolderCase("class C(metaclass=RawMeta):\n    RAW = {v}\n"),
    "prepare-rename": _HolderCase("class C(metaclass=RenameMeta):\n    RAW = {v}\n"),
    "setname-desc": _HolderCase("class C:\n    d = SetScale({v})\n"),
    "setname-desc-over": _HolderCase("class C:\n    SCALE = 0\n    d = SetScale({v})\n"),
    "base-holds": _HolderCase("class C(_with_scale({v})):\n    pass\n"),
    "base-holds-through-mid": _HolderCase(
        "class Mid(_with_scale({v})):\n    pass\n\n\nclass C(Mid):\n    pass\n", after="del Mid\n"
    ),
    "3c-annot-future": _HolderCase(
        "class C(pydantic.BaseModel):\n    SCALE: {v} = 1\n",
        "annotation",
        ("int", "float"),
        _FUTURE,
    ),
    "pyd-annot-only-future": _HolderCase(
        "class C(pydantic.BaseModel):\n    SCALE: {v} = 1\n", "schema", ("int", "float"), _FUTURE
    ),
    "pyd-literal-future": _HolderCase(
        "class C(pydantic.BaseModel):\n    SCALE: typing.Literal[{v}] = {v}\n",
        "schema",
        future=_FUTURE,
    ),
    "pyd-string-ann": _HolderCase(
        "class C(pydantic.BaseModel):\n    SCALE: 'typing.Literal[{v}]' = {v}\n", "schema"
    ),
    "decorator-subscript-default": _HolderCase(
        "@DEFAULT_SETTERS[{v}]\ndef read(x=0):\n    return x\n", "function"
    ),
    "decorator-attribute-default": _HolderCase(
        "@_DefaultSetter({v}).apply\ndef read(x=0):\n    return x\n", "function"
    ),
    "decorator-lambda-default": _HolderCase(
        "@(lambda f: setattr(f, '__defaults__', ({v},)) or f)\ndef read(x=0):\n    return x\n",
        "function",
    ),
    "decorator-from-hint": _HolderCase(
        "@from_hint\ndef read(x: typing.Annotated[int, {v}] = 0):\n    return x\n", "function"
    ),
    "annotated-metadata": _HolderCase(
        "class C:\n    SCALE: typing.Annotated[int, Unit{v}] = '{v}'\n", values=("A", "B")
    ),
    "enum-generate-next-value": _HolderCase(
        "class C(enum.Enum):\n    def _generate_next_value_(name, start, count, last_values):\n"
        + "        return {v}\n\n    SCALE = enum.auto()\n",
        "member-value",
    ),
    "pydantic-config-class": _HolderCase(
        "class C(pydantic.BaseModel):\n    SCALE: int = 0\n\n    class Config:\n"
        + "        title = 't{v}'\n\n    def show(self):\n"
        + "        return self.model_config.get('title')\n",
        "model-config",
    ),
    "sibling-member-default": _HolderCase(
        "class K:\n    NAME = 'x'\n\n    def _v():\n        return {v}\n\n"
        + "    def read(self, x=_v()):\n        return x\n",
        "method",
    ),
    "method-default-bodyname": _HolderCase(
        "class K:\n    NAME = 'x'\n    MODE = {v}\n\n"
        + "    def read(self, x=MODE):\n        return x\n",
        "method",
    ),
    "body-writes-method-defaults": _HolderCase(
        "class K:\n    NAME = 'x'\n\n    def read(self, x=0):\n        return x\n\n"
        + "    read.__defaults__ = ({v},)\n",
        "method",
    ),
    "factory-class-local": _HolderCase(
        "def factory():\n    MODE = {v}\n\n    class C:\n        SCALE = MODE\n\n    return C\n",
        "factory",
    ),
    "factory-func-local": _HolderCase(
        "def factory():\n    MODE = {v}\n\n    def read(x=MODE):\n        return x\n\n"
        + "    return read\n",
        "function-factory",
    ),
    "factory-assigned-after": _HolderCase(
        "def factory():\n    class C:\n        pass\n\n    C.SCALE = {v}\n    return C\n",
        "factory",
    ),
    "body-read-beside-a-masked-default": _HolderCase(
        "def read(x={v}):\n    return (x, B)\n", "function", ("A", "B")
    ),
    "method-holder-in-class-holder": _HolderCase(
        "class C:\n    SCALE = {v}\n\n    def read(self, x={v}):\n        return x * {v}\n",
        "class-and-method",
    ),
    "method-beside-holder-body": _HolderCase(
        "class K:\n    NAME = 'x'\n\n    def read(self, x={v}):\n        return {v}\n\n"
        + "    def other(self, y={v}):\n        return y\n",
        "method-pair",
    ),
    "factory-ends-with-a-definition": _HolderCase(
        "def factory(box):\n    @box.append\n    class Outer:\n        class C:\n            SCALE = {v}\n",
        "registered-factory",
    ),
    "enum-class-the-values-reach": _HolderCase(
        "class E(enum.IntEnum):\n    PICK = {v}\n\n\ndef read(x=E.PICK):\n    return int(x)\n",
        "function",
    ),
    "decorator-made-class": _HolderCase(
        "@made_holder\nclass C:\n    def read(self):\n        return {v}\n", "class-and-method"
    ),
    "metaclass-made-class": _HolderCase(
        "class C(metaclass=DropMeta):\n    def read(self):\n        return {v}\n",
        "class-and-method",
    ),
    "decorator-made-class-no-base": _HolderCase(
        "@made_no_base\nclass C:\n    def read(self):\n        return {v}\n", "class-and-method"
    ),
    "decorator-swapped-class": _HolderCase(
        "@swap_class\nclass C:\n    def read(self):\n        return {v}\n", "class-and-method"
    ),
    "class-statement-function-out-of-namespace": _HolderCase(
        "class C:\n    SCALE = {v}\n\n    def read(x={v}):\n        return x * {v}\n\n"
        + "    @classmethod\n    def get(cls, kept=read):\n        return kept\n\n    del read\n",
        "class-and-kept",
    ),
    "decorator-made-class-property": _HolderCase(
        "@copy_into_made('read', lambda cls: cls.read.fget(None))\nclass C:\n    @property\n"
        + "    def read(self):\n        return {v}\n",
        "class-and-property",
    ),
    "decorator-made-class-cached-property": _HolderCase(
        "@copy_into_made('read', lambda cls: vars(cls)['read'].func(None))\nclass C:\n"
        + "    @functools.cached_property\n    def read(self):\n        return {v}\n",
        "class-and-property",
    ),
    "decorator-made-class-nested-class": _HolderCase(
        "@copy_into_made('Inner', lambda cls: cls.Inner().read())\nclass C:\n    class Inner:\n"
        + "        def read(self):\n            return {v}\n",
        "class-and-inner",
    ),
    "decorator-made-dataclass": _HolderCase(
        "@to_dataclass\nclass C:\n    def read(self):\n        return {v}\n", "class-and-method"
    ),
    "type-made-class-other-text": _HolderCase(
        'C = type("C", (), {{"SCALE": {v}, "OTHER": "o{v}"}})\n'
    ),
    "wrapped-class": _HolderCase("@wraps_value({v})\nclass F:\n    pass\n", "wrapped-class"),
    "exec-factory": _HolderCase(
        'exec("def factory():\\n    def read(x={v}):\\n        return x\\n\\n    return read\\n")\n',
        "function-factory",
    ),
    "values-equal-to-positions": _HolderCase(
        "def read(x={v}):\n    return x\n", "function", ("'0'", "'1'")
    ),
    "decorator-made-class-elsewhere": _HolderCase(
        "@made_elsewhere\nclass C:\n    def read(self):\n        return {v}\n", "made-elsewhere"
    ),
    "type-parameter-default": _HolderCase(
        "@from_type_parameter\ndef read[T = typing.Literal[{v}]](x=0):\n    return x\n",
        "function",
    ),
    "type-parameter-bound": _HolderCase(
        "@from_type_parameter\ndef read[T: typing.Literal[{v}]](x=0):\n    return x\n",
        "function",
    ),
    "type-parameter-constraints": _HolderCase(
        "@from_type_parameter\ndef read[T: (typing.Literal[{v}], str)](x=0):\n    return x\n",
        "function",
    ),
    "wrapped-definition-cell": _HolderCase(
        "@wraps_cell({v})\ndef read(x=0):\n    return x\n", "wrapper-cell"
    ),
    "wrapped-definition-default": _HolderCase(
        "@wraps_default({v})\ndef read(x):\n    return x\n", "wrapper-default"
    ),
    "factory-cached-function": _HolderCase(
        "def factory():\n    @functools.lru_cache(maxsize={v})\n    def read(x=0):\n"
        + "        return read.cache_parameters()['maxsize']\n\n    return read\n",
        "cache-factory",
    ),
    "function-holder-enclosing-a-holder": _HolderCase(
        "def read(\n    x={v},\n    f=lambda y={v}: y,\n):\n    return x, f(), {v}\n", "function"
    ),
    "factory-default-enum": _HolderCase(
        "def factory():\n    def read(x=Number.{v}):\n        return x\n\n    return read\n",
        "function-factory",
        ("ONE", "TWO"),
    ),
    "factory-default-global": _HolderCase(
        "def factory():\n    def read(x={v}):\n        return x\n\n    return read\n",
        "function-factory",
        ("A", "B"),
    ),
    "pydantic-field-default": _HolderCase(
        "class C(pydantic.BaseModel):\n    SCALE: int = {v}\n", "schema"
    ),
    "pydantic-annotated-metadata": _HolderCase(
        "class C(pydantic.BaseModel):\n    SCALE: typing.Annotated[int, pydantic.Field(gt={v})] = 5\n",
        "schema",
    ),
    "pydantic-field-call-default": _HolderCase(
        "class C(pydantic.BaseModel):\n    SCALE: int = pydantic.Field(default={v})\n", "schema"
    ),
    "pydantic-field-against-classvar": _HolderCase(
        "class C(pydantic.BaseModel):\n    SCALE: {v}\n",
        "schema",
        ("int = 1", "typing.ClassVar[int] = 2"),
    ),
}
_SYMMETRIC_FALLBACK = "no state Pivot reads tells"
# Class holders whose hidden text alone would not tell them apart: bodies that bind `SCALE` in a
# block, through `vars()` or `exec`, beside a dataclass field's `default_factory` or a logger, in
# a dataclass or a pydantic model; `SCALE` set after the class statement, also with a base; a
# top-level value whose comprehension variable or lambda parameter shadows a name the body
# binds; and a call through an attribute named `eval`. `{told}` is where an extra method tells
# the right holder apart.
_TOLD_APART_CASES = {
    "if": _HolderCase("class C:\n{told}    if True:\n        SCALE = {v}\n"),
    "vars": _HolderCase("class C:\n{told}    vars()['SCALE'] = {v}\n"),
    "exec": _HolderCase("class C:\n{told}    exec('SCALE = {v}')\n"),
    "default-factory": _HolderCase(
        "@dataclasses.dataclass\nclass C:\n{told}    SCALE: int = {v}\n"
        + "    items: list = dataclasses.field(default_factory=list)\n"
    ),
    "get-logger": _HolderCase(
        "class C:\n{told}    SCALE = {v}\n    logger = logging.getLogger(__name__)\n"
    ),
    "dataclass": _HolderCase("@dataclasses.dataclass\nclass C:\n{told}    SCALE: int = {v}\n"),
    "pydantic": _HolderCase("class C(pydantic.BaseModel):\n{told}    SCALE: int = {v}\n", "schema"),
    "assigned-after": _HolderCase("class C:\n{told}    pass\n\n\nC.SCALE = {v}\n"),
    "assigned-after-with-base": _HolderCase("class C(Base):\n{told}    pass\n\n\nC.SCALE = {v}\n"),
    "comprehension-shadow": _HolderCase(
        "class C:\n{told}    i = 0\n    SCALE = [i for i in ({v},)][0]\n"
    ),
    "lambda-parameter-shadow": _HolderCase(
        "class C:\n{told}    x = 0\n    SCALE = (lambda x: x)({v})\n"
    ),
    "attribute-eval-call": _HolderCase(
        "class _Tool:\n    def eval(self):\n        return 0\n\n\n"
        + "class C:\n{told}    SCALE = {v}\n    DONE = _Tool().eval()\n"
    ),
}
_EXTRA_METHOD = "    def extra(self):\n        return 0\n\n"
# What holds the two readers, by container: a set or a tuple of them, or a dict that keys them by
# distinct names.
_CONTAINERS = {
    "frozenset": "frozenset((_LEFT, _RIGHT))",
    "tuple": "tuple((_LEFT, _RIGHT))",
    "names": '{"left": _LEFT, "right": _RIGHT}',
}
# The names of the closures whose holders' code digests are hashed before each fingerprint, the
# closures' own where they are the holders: none, so the walk parses the holders, or both, so it
# reads their digests from its cache.
_CLASS_HOLDER_HASHES = [
    pytest.param((), id="walk_parses"),
    pytest.param(("_LEFT", "_RIGHT"), id="walk_cached"),
]
# The pairs of fingerprints, by their places in `_helper_class_runs`, whose manifests are equal:
# a source's fresh and cache-enabled ones where no fallback is taken, so only the swap changes
# the manifest, and none where each fingerprint draws a label of its own.
_EACH_SOURCE_AGREES = frozenset({(0, 1), (2, 3)})
_NONE_AGREE = frozenset[tuple[int, int]]()


def _helper_class_holders(
    route: source_races.Route,
    monkeypatch: pytest.MonkeyPatch,
    case: _HolderCase,
    container: str,
    told: str,
    hashed: tuple[str, ...],
    values: tuple[str, str],
) -> api.RegistryStageInfo:
    """The stage of `_CLASS_BODY_TEMPLATE` in `container` (`_CONTAINERS`), whose two holders take
    the form and the reader of `case`, the left holder's with the first of `values` and the
    right's with the second and `told`, after the code digest of each object that the closures
    `hashed` names hold is hashed."""
    holder, inner, read, _ = _CLASS_READERS[case.reader]
    left, right = values
    route.write(
        _CLASS_BODY_TEMPLATE.format(
            future=case.future,
            holder=holder,
            inner=inner,
            read=read,
            left=case.form.format(v=left, told=""),
            right=case.form.format(v=right, told=told),
            after=case.after,
            held=_CONTAINERS[container],
        ).encode()
    )
    module = route.load(monkeypatch)
    for name in hashed:
        for cell in getattr(module, name).__closure__:
            fingerprint.hash_function_ast(cell.cell_contents)
    return typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))


def _helper_unlabelled(manifest: dict[str, str]) -> dict[str, str]:
    """`manifest` without its `values:` entries, the labels a fallback draws for each
    fingerprint."""
    return {
        key: value
        for key, value in manifest.items()
        if not key.startswith("values:") and ":values:" not in key
    }


def _helper_fingerprint_twice(
    info: api.RegistryStageInfo, caplog: pytest.LogCaptureFixture, phrase: str, key: str
) -> tuple[list[tuple[int, int]], list[dict[str, str]]]:
    """For a fresh and then a cache-enabled fingerprint of the stage: its fallback warnings and
    those of them that name the stage, `phrase` and the shared key `key`
    (`_helper_refused_fallbacks`), and its manifest, which must hold `key`. The two manifests
    must hold the same keys and agree outside the labels a fallback draws."""
    warnings = list[tuple[int, int]]()
    manifests = list[dict[str, str]]()
    for cache in (False, True):
        manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=cache).manifest
        assert key in manifest, "Both holders must have eligible observations"
        warnings.append(_helper_refused_fallbacks(caplog, phrase, key))
        manifests.append(manifest)
    fresh, cached = manifests
    assert fresh.keys() == cached.keys(), "A cache-enabled fingerprint must hold the fresh keys"
    assert _helper_unlabelled(fresh) == _helper_unlabelled(cached), (
        "A cache-enabled fingerprint must equal the fresh one outside the labels"
    )
    return warnings, manifests


def _helper_class_runs(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: _HolderCase,
    container: str,
    told: str,
    hashed: tuple[str, ...],
    phrase: str,
) -> tuple[list[str], list[tuple[int, int]], list[dict[str, str]]]:
    """Before and after a source edit that swaps the two values of `case` between
    `_helper_class_holders`' holders: the stage's output, and `_helper_fingerprint_twice` with
    `phrase` and the reader's shared key for each source."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    key = _CLASS_READERS[case.reader][3]
    first, second = case.values
    outputs = list[str]()
    warnings = list[tuple[int, int]]()
    manifests = list[dict[str, str]]()
    for values in ((first, second), (second, first)):
        info = _helper_class_holders(route, monkeypatch, case, container, told, hashed, values)
        outputs.append(info["func"]())
        fingerprinted = _helper_fingerprint_twice(info, caplog, phrase, key)
        warnings.extend(fingerprinted[0])
        manifests.extend(fingerprinted[1])
    return outputs, warnings, manifests


def _helper_equal_pairs(manifests: list[dict[str, str]]) -> set[tuple[int, int]]:
    """The pairs of places, the lower first, of the equal manifests in `manifests`."""
    return {
        (first, second)
        for (first, left), (second, right) in itertools.combinations(enumerate(manifests), 2)
        if left == right
    }


@pytest.mark.parametrize("hashed", _CLASS_HOLDER_HASHES)
@pytest.mark.parametrize(
    ("case", "container", "fallbacks", "equal"),
    [
        pytest.param(case, container, fallbacks, equal, id=f"{name}-{container}")
        for name, case in _HIDDEN_TEXT_CASES.items()
        for container, fallbacks, equal in (
            ("frozenset", 1, _NONE_AGREE),
            ("tuple", 0, _EACH_SOURCE_AGREES),
        )
    ],
)
def test_a_value_swapped_in_text_the_mask_hides_reruns_the_stage(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: _HolderCase,
    container: str,
    fallbacks: int,
    equal: frozenset[tuple[int, int]],
    hashed: tuple[str, ...],
) -> None:
    """Two holders write the value from text the value-blind graph hides: a class holder's
    statement whole, or that of a class whose MRO holds one, so the value moves unseen however
    that text writes it, by a binding in or out of a block, `exec` or `vars()` by any name, a
    frame, a decorator, a base, a metaclass, a descriptor's `__set_name__`, an annotation, an
    enum's `_generate_next_value_` or a pydantic field or `Config`; a function holder's
    decorators, defaults, annotations and type parameters, and those of the definition a wrapper
    holder wraps; a definition around the holder, a name it binds or a sibling definition; and the
    reads hidden text makes, over both holders, so also a body's read of the global only the
    other holder's default names; or an enum class the values reach, whose key and identity are
    the value's. A source edit swaps the values. In a
    set, each fingerprint, the fresh and the cache-enabled one of each source, takes the
    symmetric fallback with one warning that names the stage and the shared key, so the swap
    reruns, and a cache-enabled fingerprint equals the fresh one outside the labels; in a tuple,
    whose positions tell the holders apart, the swap changes the manifest with no warning and a
    cache-enabled fingerprint equals the fresh one. Each fingerprint runs either where the walk
    parses the holders or, once their digests are hashed, where it reads them from its cache."""
    outputs, warnings, manifests = _helper_class_runs(
        same_stat_project, monkeypatch, caplog, case, container, "", hashed, _SYMMETRIC_FALLBACK
    )
    assert outputs[0] != outputs[1], f"The swap must change the stage's output: {outputs}"
    assert warnings == [(fallbacks, fallbacks)] * 4, (
        f"Fallback warnings, and those of the symmetry under the key, by fingerprint: {warnings}"
    )
    agree = _helper_equal_pairs(manifests)
    assert agree == equal, f"Fingerprints, by place, whose manifests agree: {agree}"


@pytest.mark.parametrize("container", ["frozenset", "tuple"])
def test_a_class_the_values_reach_keeps_the_value_blind_graph(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    value_blind_relations: relation_checks.RelationRecorder,
    container: str,
) -> None:
    """Two function holders whose defaults are the members of two enum classes `E` of one name,
    each holding its value, with no key of their own: each `E` is reached from a value, so its
    key and identity, which hold that value, are the value's. A source edit swaps the values; the
    value-blind graph of every fingerprint, before and after, has one canonical certificate."""
    _helper_class_runs(
        same_stat_project,
        monkeypatch,
        caplog,
        _HIDDEN_TEXT_CASES["enum-class-the-values-reach"],
        container,
        "",
        (),
        _SYMMETRIC_FALLBACK,
    )
    certificates = {
        fingerprint._canonical_relation_digest(graph.local, graph.edges)
        for graph in value_blind_relations.graphs
        if graph.blind
    }
    assert len(certificates) == 1, f"The swap changed the value-blind graph: {len(certificates)}"


@pytest.mark.parametrize("hashed", _CLASS_HOLDER_HASHES)
@pytest.mark.parametrize(
    ("case", "container", "told"),
    [
        pytest.param(case, container, told, id=f"{name}-{container}")
        for name, case in _TOLD_APART_CASES.items()
        for container, told in (("names", ""), ("frozenset", _EXTRA_METHOD))
    ],
)
def test_class_holders_told_apart_rerun_without_a_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: _HolderCase,
    container: str,
    told: str,
    hashed: tuple[str, ...],
) -> None:
    """Two class holders whose hidden text alone would not tell them apart, told apart by what
    Pivot reads: a dict that keys their readers by distinct names, or, in a set, an extra method
    of the right holder. Their bodies bind `SCALE` in a block, through `vars()` or `exec`, beside
    a dataclass field's `default_factory` or a logger, in a dataclass or a pydantic model; or
    `SCALE` is set after the class statement, also on a class with a base; or it is a top-level
    value whose comprehension variable or lambda parameter shadows a name the body binds, or one
    beside a call through an attribute named `eval`. A source edit that swaps the values changes
    the manifest with no warning, and a cache-enabled fingerprint equals the fresh one. Each
    fingerprint runs either where the walk parses the classes or, once their digests are hashed,
    where it reads them from its cache."""
    outputs, warnings, manifests = _helper_class_runs(
        same_stat_project, monkeypatch, caplog, case, container, told, hashed, shared.FALLBACK
    )
    assert outputs[0] != outputs[1], f"The swap must change the stage's output: {outputs}"
    assert warnings == [(0, 0)] * 4, f"Fallback warnings, by fingerprint: {warnings}"
    agree = _helper_equal_pairs(manifests)
    assert agree == _EACH_SOURCE_AGREES, f"Fingerprints, by place, whose manifests agree: {agree}"


# Two class holders `C` of one key, a functional `enum.Enum` and a class statement, whose bases
# tell them apart; and two function holders `read` of another key, in another set, told apart only
# by their bodies. `{padding}` places every line of the module on the lines that `enum.Enum`'s own
# source spans in `enum.py`.
_FUNCTIONAL_ENUM_PIPELINE = """{padding}import enum
import functools

from pivot import Pipeline, stage


def reader(held):
    def _helper():
        return held.SCALE

    _helper.__qualname__ = "_helper"
    return _helper


def caller(read):
    def _call():
        return read()

    _call.__qualname__ = "_call"
    return _call


C = enum.Enum("C", {{"SCALE": 5}})
_C_LEFT = reader(C)


class C:
    SCALE = 6


_C_RIGHT = reader(C)
del C


def read(x={left}):
    return x + 10


_LEFT = caller(read)
_LEFT.tag = "left"


def read(x={right}):
    return x + 20


_RIGHT = caller(read)
_RIGHT.tag = "right"
del read


def _helper_collect(classes, calls):
    return (sorted(str(c()) for c in classes), sorted((call.tag, call()) for call in calls))


_BOUND = functools.partial(
    _helper_collect, frozenset((_C_LEFT, _C_RIGHT)), frozenset((_LEFT, _RIGHT))
)


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""


def test_a_functional_enum_holder_hides_no_definition_of_the_pipeline(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A functional `enum.Enum` class holder has no source of its own: the first class of its
    MRO with a `__firstlineno__` is `enum.Enum`, whose source lies in `enum.py`, so the span it
    hides is there. The pipeline module is padded so that its two function holders, told apart
    only by their bodies, sit on the lines that span covers in `enum.py`; a source edit swaps
    their defaults. The manifest changes with no warning, and a cache-enabled fingerprint equals
    the fresh one."""
    first = typing.cast("int", vars(enum.Enum)["__firstlineno__"])
    last = first + loaded_source.getsource(enum.Enum).count("\n") - 1
    padding = "\n" * first
    if first + _FUNCTIONAL_ENUM_PIPELINE.count("\n") > last:
        pytest.fail(f"enum.Enum's source spans lines {first} to {last}: too few for the module")
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    outputs = list[str]()
    warnings = list[tuple[int, int]]()
    manifests = list[dict[str, str]]()
    for left, right in ((1, 2), (2, 1)):
        route.write(
            _FUNCTIONAL_ENUM_PIPELINE.format(padding=padding, left=left, right=right).encode()
        )
        module = route.load(monkeypatch)
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
        outputs.append(info["func"]())
        fingerprinted = _helper_fingerprint_twice(
            info, caplog, shared.FALLBACK, "values:default:pipeline.read.x"
        )
        warnings.extend(fingerprinted[0])
        manifests.extend(fingerprinted[1])
    assert outputs[0] != outputs[1], f"The swap must change the stage's output: {outputs}"
    assert warnings == [(0, 0)] * 4, f"Fallback warnings, by fingerprint: {warnings}"
    agree = _helper_equal_pairs(manifests)
    assert agree == _EACH_SOURCE_AGREES, f"Fingerprints, by place, whose manifests agree: {agree}"


# Two `_helper` holders of one default key, `x`, with the defaults `{left}` and `{right}`, in
# `{container}`, told apart only by an unread tag and by the function each closure binds as `y`:
# the left's is the function `other`, which one holder's default is on each side of a swap, and
# the right's `other2`, the default of a holder of another key, `_g`'s `z`.
_COPY_BINDING_TEMPLATE = """import functools

from pivot import Pipeline, stage


def other():
    return 0


def other2():
    return 1


def _make(y):
    def _helper(x={left}):
        return (x, y)

    _helper.__qualname__ = "_helper"
    return _helper


_LEFT = _make(other)
_LEFT.tag = "left"


def _make(y):
    def _helper(x={right}):
        return (x, y)

    _helper.__qualname__ = "_helper"
    return _helper


_RIGHT = _make(other2)
_RIGHT.tag = "right"


def _g(z=other2):
    return z


_g.tag = "g1"
_G1 = _g


def _g(z=2):
    return z


_g.tag = "g2"
_G2 = _g


def _helper_name(value):
    return getattr(value, "__name__", value)


def _helper_collect(helpers):
    return sorted((helper.tag, [_helper_name(part) for part in helper()]) for helper in helpers)


def _helper_defaults(readers):
    return [_helper_name(reader()) for reader in readers]


_BOUND = functools.partial(_helper_collect, {container}((_LEFT, _RIGHT)))
_OTHER = functools.partial(_helper_defaults, (_G1, _G2))


@stage
def result() -> str:
    return str((_BOUND(), _OTHER()))


with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize("hashed", _CLASS_HOLDER_HASHES)
@pytest.mark.parametrize("container", ["frozenset", "tuple"])
def test_a_holders_own_binding_of_a_copied_code_value_tells_the_holders_apart(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    hashed: tuple[str, ...],
) -> None:
    """Each holder's closure binds a function whose object is an eligible binding's code value:
    the left's that of a holder of the same key, the right's that of another key's holder. A
    holder's own such binding stays in the value-blind graph, so it tells the holders apart: in
    a set or a tuple, before and after a source edit that swaps the holders' defaults, `other`
    and 1, the swap changes the manifest with no warning and a cache-enabled fingerprint equals
    the fresh one. Each fingerprint runs either where the walk parses the holders or, once their
    digests are hashed, where it reads them from its cache."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    outputs = list[str]()
    warnings = list[tuple[int, int]]()
    manifests = list[dict[str, str]]()
    for left, right in (("other", "1"), ("1", "other")):
        route.write(
            _COPY_BINDING_TEMPLATE.format(left=left, right=right, container=container).encode()
        )
        module = route.load(monkeypatch)
        for name in hashed:
            fingerprint.hash_function_ast(getattr(module, name))
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
        outputs.append(info["func"]())
        fingerprinted = _helper_fingerprint_twice(
            info, caplog, shared.FALLBACK, shared.DEFAULT_VALUE_KEY
        )
        warnings.extend(fingerprinted[0])
        manifests.extend(fingerprinted[1])
    assert outputs[0] != outputs[1], f"The swap must change the stage's output: {outputs}"
    assert warnings == [(0, 0)] * 4, f"Fallback warnings, by fingerprint: {warnings}"
    agree = _helper_equal_pairs(manifests)
    assert agree == _EACH_SOURCE_AGREES, f"Fingerprints, by place, whose manifests agree: {agree}"


# Two holders of one key, which `read` calls by their names, at the bottom of a nest `{depth}`
# deep in the `Annotated` metadata of `read`'s return hint: `{bottom}` holds them, and each
# `{level}` the level below it.
_NEST_METADATA_TEMPLATE = """import typing

from pivot import Pipeline, stage


def _helper(x=1):
    return x


_helper.tag = "left"
_LEFT = _helper


def _helper(x=2):
    return x


_helper.tag = "right"
_RIGHT = _helper

_NEST = {bottom}
for _index in range({depth}):
    _NEST = {level}


def read() -> typing.Annotated[int, _NEST]:
    return _LEFT() + _RIGHT() * 10


@stage
def result() -> str:
    return str(read())


with Pipeline("probe{depth}") as pipeline:
    result()
"""


# How each container of a nest holds the holders, and the level below it.
_NESTS = {
    "frozenset": ("frozenset((_LEFT, _RIGHT))", "frozenset((_NEST, _index))"),
    "dict": ('{"a": _LEFT, "b": _RIGHT}', '{"n": _NEST, "i": _index}'),
}


@pytest.mark.parametrize("container", list(_NESTS))
@pytest.mark.parametrize("depth", [1500, 3000])
def test_a_nest_past_the_recursion_limit_in_metadata_is_rendered(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    depth: int,
) -> None:
    """The value-blind graph rewrites each set or dict of the nest that holds a holder, so each
    one's text, and each dict entry's key and value texts, is written on its own, from the texts
    of the levels inside it: written children first (`_RelationRendering.nested`), a nest past
    the recursion limit is rendered as any other, with no error, and the holders, which the names
    `read` calls tell apart, take no fallback."""
    assert sys.getrecursionlimit() < depth, "The nest must go past the limit"
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    bottom, level = _NESTS[container]
    route.write(_NEST_METADATA_TEMPLATE.format(depth=depth, bottom=bottom, level=level).encode())
    module = route.load(monkeypatch)
    stage = f"probe{depth}/result"
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage(stage))
    assert info["func"]() == "21"
    manifest = api.stage_fingerprint(stage, info, use_manifest_cache=False).manifest
    assert shared.DEFAULT_VALUE_KEY in manifest, manifest
    assert shared.fallback_count(caplog) == 0


# Two holders of one key, told apart by an unread tag, with frozenset defaults, each in a triple
# with its default and `_DEEP`, a tuple nested `{depth}` deep, in the `Annotated` metadata of
# `read`'s return hint.
_DEEP_TRIPLES_TEMPLATE = """import functools
import typing

from pivot import Pipeline, stage

_DEEP = 0
for _ in range({depth}):
    _DEEP = (_DEEP, 1)


def _helper(x=frozenset({{1}})):
    return x


_helper.tag = "left"
_LEFT = _helper


def _helper(x=frozenset({{2}})):
    return x


_helper.tag = "right"
_RIGHT = _helper
_HOLDERS = (_LEFT, _RIGHT)


def _helper_collect(holders):
    return sum(min(holder()) * (1 if holder.tag == "left" else 2) for holder in holders)


_BOUND = functools.partial(_helper_collect, _HOLDERS)


def read() -> typing.Annotated[int, frozenset((h.__defaults__[0], h, _DEEP) for h in _HOLDERS)]:
    return _BOUND()


@stage
def result() -> str:
    return str(read())


with Pipeline("probe{depth}") as pipeline:
    result()
"""


def test_copies_inside_a_deep_value_beside_holders_write_characters_linear_in_its_depth(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Each triple holds a holder, so the value-blind graph rewrites the triples, and with them
    the frozenset that holds them, while `_DEEP`, which holds no holder and no copy, is written
    as it was formed, once, into the text of the triple that holds it: so the characters
    `json.dumps` writes in a fingerprint grow linearly with `_DEEP`'s depth, where writing each
    level on its own would write as many texts as levels, each as long as the level, and grow
    with the depth's square. A depth four times as deep writes at most six times as many
    characters. The test spies on `json.dumps`, which writes each part written as it was formed,
    and on `_RelationRendering.render`, which joins each rewritten part's text, as how much text
    is written is the cost it bounds."""
    characters = list[int]()
    route = source_races.Route(same_stat_project, "pipeline", "project")
    for depth in (150, 600):
        route.write(_DEEP_TRIPLES_TEMPLATE.format(depth=depth).encode())
        module = route.load(monkeypatch)
        stage = f"probe{depth}/result"
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage(stage))
        assert info["func"]() == "5"
        written = mocker.spy(json, "dumps")
        rendered = mocker.spy(fingerprint._RelationRendering, "render")
        try:
            manifest = api.stage_fingerprint(stage, info, use_manifest_cache=False).manifest
        finally:
            mocker.stop(written)
            mocker.stop(rendered)
        assert shared.DEFAULT_VALUE_KEY in manifest, manifest
        characters.append(relation_checks.characters(written.spy_return_list, rendered))
    assert characters[1] <= 6 * characters[0], f"Characters by depth 150 and 600: {characters}"


# `{size}` other functions in a dict or a frozenset beside two holders told apart by an unread
# tag, which `{bound}` and `{metadata}` place in the walk or in the `Annotated` metadata of
# `read`'s return hint.
_WIDE_TEMPLATE = """import functools
import typing

from pivot import Pipeline, stage


def leaf(index):
    return index


def _helper(x=1):
    return x


_helper.tag = "left"
_LEFT = _helper


def _helper(x=2):
    return x


_helper.tag = "right"
_RIGHT = _helper
_WIDE = {wide}


def _helper_collect(container):
    holders = container.values() if type(container) is dict else container
    return sum(
        holder() * (1 if holder.tag == "left" else 2)
        for holder in holders
        if hasattr(holder, "tag")
    )


_BOUND = functools.partial(_helper_collect, {bound})


def read() -> typing.Annotated[int, {metadata}]:
    return _BOUND()


@stage
def result() -> str:
    return str(read())


with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize(
    "wide",
    [
        pytest.param(
            '{**{f"k{index}": functools.partial(leaf, index) for index in range({size})}, '
            + '"h0": _LEFT, "h1": _RIGHT}',
            id="dict",
        ),
        pytest.param(
            "frozenset((*(functools.partial(leaf, index) for index in range({size})), _LEFT, "
            + "_RIGHT))",
            id="frozenset",
        ),
        # Equal texts, which tie and share one rank.
        pytest.param(
            "frozenset((*(functools.partial(leaf, 0) for _ in range({size})), _LEFT, _RIGHT))",
            id="frozenset-equal",
        ),
    ],
)
@pytest.mark.parametrize(
    ("bound", "metadata"),
    [
        pytest.param("_WIDE", "None", id="walk"),
        pytest.param("(_LEFT, _RIGHT)", "_WIDE", id="metadata"),
    ],
)
def test_a_wide_container_beside_holders_ranks_its_texts_a_bounded_number_of_times(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    wide: str,
    bound: str,
    metadata: str,
) -> None:
    """The value-blind graph rewrites a container that holds a holder, and orders its members or
    entries, their ranks and their ties, by the texts it has just written for them, ranked once
    per container (`_ranked`): so for a container of 2,000 functions beside the holders, in the
    walk or in metadata, with distinct or equal texts, it ranks fewer than four texts per
    function, where ranking each member or key against every other would rank 2,000. The test
    spies on `_ranked`, a private function, as how often sibling texts are compared is the cost
    it bounds, and every rank and order a rendering writes takes it."""
    size = 2000
    ranked = mocker.spy(fingerprint, "_ranked")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    container = wide.replace("{size}", str(size))
    route.write(_WIDE_TEMPLATE.format(wide=container, bound=bound, metadata=metadata).encode())
    module = route.load(monkeypatch)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == "5"
    ranked.reset_mock()
    api.stage_fingerprint("probe/result", info, use_manifest_cache=False)
    texts = sum(len(call.args[0]) for call in ranked.call_args_list)
    assert texts < 4 * size, f"Texts ranked: {texts}"


@pytest.mark.parametrize(
    "wide",
    [
        pytest.param(
            "frozenset([frozenset((index, leaf)) for index in range({size})]"
            + ' + [frozenset(("h0", _LEFT)), frozenset(("h1", _RIGHT))])',
            id="frozenset-of-frozensets",
        ),
        pytest.param(
            '[{"k": index, "f": leaf} for index in range({size})]'
            + ' + [{"k": "h0", "f": _LEFT}, {"k": "h1", "f": _RIGHT}]',
            id="list-of-dicts",
        ),
    ],
)
def test_wide_metadata_beside_holders_merges_each_forms_objects_once(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    wide: str,
) -> None:
    """The value-blind graph rewrites the containers in metadata that hold a holder, and reads
    the steps of the 2,000 others, which it writes as they were formed: each step carries the
    map of the objects its builder formed, which the rendering merges once per builder, so the
    entries it merges stay within a bound linear in the container, where merging the map again
    at each step would merge it 2,000 times over. The test spies on
    `_RelationRendering.merge`, a private method every merge takes, as how much it copies is the
    cost it bounds."""
    size = 2000
    merges = mocker.spy(fingerprint._RelationRendering, "merge")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    container = wide.replace("{size}", str(size))
    route.write(
        _WIDE_TEMPLATE.format(wide=container, bound="(_LEFT, _RIGHT)", metadata="_WIDE").encode()
    )
    module = route.load(monkeypatch)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == "5"
    merges.reset_mock()
    api.stage_fingerprint("probe/result", info, use_manifest_cache=False)
    merged = sum(
        len(call.args[1])
        for call, copied in zip(merges.call_args_list, merges.spy_return_list, strict=True)
        if copied
    )
    assert merged < 10 * size, f"Object entries merged: {merged}"


def test_verify_in_a_fresh_process_fails_a_fallback_stage_and_its_downstream_stage(
    tmp_path: pathlib.Path,
) -> None:
    """After `pivot repro` of the fallback stage and a stage that reads its output, `pivot
    verify` in a new process draws labels of its own, so the fallback stage's lock no longer
    matches its fingerprint: verification fails it, and fails the downstream stage too. An
    unchanged second `pivot repro` in a new process reruns the fallback stage and writes its lock
    with new bytes, while the downstream stage, whose input bytes are the same, stays cached with
    its lock as it was."""
    source = _helper_definitions(1, 2).replace(
        b'with Pipeline("probe") as pipeline:\n    result()\n', _DOWNSTREAM_PIPELINE
    )
    root, home = _helper_cli_project(tmp_path, source)
    assert _helper_repro(root, home) == ("ran", "5", 1)
    assert (root / "data" / "probe" / "after.txt").read_text() == "5-after"
    locks = root / ".pivot" / "stages" / "probe"
    first = {name: (locks / f"{name}.lock").read_bytes() for name in ("result", "after")}
    done = helpers.run_pivot(root, home, "verify", "--json")
    report = json.loads(done.stdout)
    assert (done.returncode, report["passed"]) == (1, False), done.stdout + done.stderr
    assert {stage["name"]: (stage["status"], stage["reason"]) for stage in report["stages"]} == {
        "probe/result": ("failed", "Code changed"),
        "probe/after": ("failed", "Upstream stale (probe/result)"),
    }, report
    rerun = helpers.run_pivot(root, home, "repro", "--json")
    helpers.ok(rerun)
    assert helpers.stage_statuses(rerun.stdout) == {
        "probe/result": "ran",
        "probe/after": "cached",
    }, rerun.stdout
    assert (locks / "result.lock").read_bytes() != first["result"], (
        "A fresh process's run of a fallback stage writes its lock with new bytes"
    )
    assert (locks / "after.lock").read_bytes() == first["after"], (
        "A downstream stage whose input bytes are unchanged keeps its lock"
    )


@pytest.mark.parametrize(("before", "after"), shared.FORWARD_REVERSE)
def test_literal_dict_keys_equal_to_reached_holder_values_rerun_on_a_swap(
    same_stat_project: pathlib.Path,
    before: tuple[int, int],
    after: tuple[int, int],
) -> None:
    """In `{1: _H0, 2: _H1}`, holders whose defaults a source edit swaps and which only an unread
    tag tells apart, each fingerprint taken in a fresh process: the swap changes the manifest.
    Each literal key equals an observation of the shared key on both sides of the swap, so the
    value-blind graph masks it as it would a copy and every run takes the fallback, a cost of
    masking every label equal to any observation."""
    route = source_races.Route(same_stat_project, "pipeline", "project")
    _helper_assert_fresh_runs(
        same_stat_project,
        lambda values: route.write(
            shared.holders_source(
                "default-literal", values, "_helper_keyed", _LITERAL_KEYS_CONTAINER
            ).encode()
        ),
        _STAGE_PROCESS_RUN,
        (before, after),
        shared.KEYED_OUTPUTS,
        {(1, 2): 1, (2, 1): 1},
        shared.DEFAULT_VALUE_KEY,
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param((2, 1), (3, 1), id="forward"),
        pytest.param((3, 1), (2, 1), id="reverse"),
    ],
)
def test_dict_keys_equal_to_the_other_holders_value_record_their_fallback(
    same_stat_project: pathlib.Path,
    before: tuple[int, int],
    after: tuple[int, int],
) -> None:
    """In `{1: _H0, 2: _H1}`, holders whose defaults are 2 and 1, so that each key equals the
    other holder's value, and which only an unread tag tells apart, each fingerprint taken in a
    fresh process: a source edit that changes the first default to 3, or back, changes the
    manifest. While the defaults are 2 and 1 each key equals an observation of the shared key,
    so the value-blind graph masks both whichever holder they reach and each run takes the
    fallback, a cost of that mask; with 3 and 1 the key 2 equals no observation and tells the
    holders apart, so a run takes no fallback."""
    route = source_races.Route(same_stat_project, "pipeline", "project")
    _helper_assert_fresh_runs(
        same_stat_project,
        lambda values: route.write(
            shared.HOLDERS_PIPELINE_TEMPLATE.format(
                holders=shared.TAGGED_DEFAULT_HOLDERS.format(first=values[0], second=values[1]),
                collect="_helper_keyed",
                container=_LITERAL_KEYS_CONTAINER,
            ).encode()
        ),
        _STAGE_PROCESS_RUN,
        (before, after),
        _CROSSED_KEYS_OUTPUTS,
        {(2, 1): 1, (3, 1): 0},
        shared.DEFAULT_VALUE_KEY,
    )


@pytest.mark.parametrize(("before", "after"), shared.FORWARD_REVERSE)
def test_a_literal_beside_a_copied_value_reruns_on_a_swap(
    same_stat_project: pathlib.Path,
    before: tuple[int, int],
    after: tuple[int, int],
) -> None:
    """In `frozenset({(h0.VALUE, h0.read), (1, h1.read)})`, holders whose values a source edit of
    `order` swaps and which only an unread tag tells apart, each fingerprint taken in a fresh
    process: the swap changes the manifest. The first member's copy is masked, and so is the
    literal 1, which equals one holder's value on both sides of the swap, so the members tie and
    every run takes the fallback."""
    source_races.Route(same_stat_project, "held", "project").write(_LOADS_HELD_SOURCE)
    source_races.Route(same_stat_project, "pipeline", "project").write(
        _COPY_AND_LITERAL_PIPELINE_SOURCE
    )
    order = source_races.Route(same_stat_project, "order", "project")
    _helper_assert_fresh_runs(
        same_stat_project,
        functools.partial(_helper_write_metas, order),
        _LOADS_PROCESS_RUN,
        (before, after),
        _COPY_AND_LITERAL_OUTPUTS,
        {(1, 2): 1, (2, 1): 1},
        _SCALAR_VALUE_KEY,
    )


def test_unread_state_without_symmetry_is_cached_in_a_fresh_process(
    same_stat_project: pathlib.Path,
) -> None:
    """Holders that only the types of their unread state tell apart (a `random.Random` and a
    `random.SystemRandom`, which no row reads) take no fallback: that state's label is its kind
    and class, never its address, so a second fingerprint with new unread objects at other
    addresses, and two fresh processes, write the same manifest bytes."""
    source_races.Route(same_stat_project, "order", "project").write(shared.METADATA_ORDER_SOURCE)
    source_races.Route(same_stat_project, "held", "project").write(_TYPED_HELD_SOURCE)
    source_races.Route(same_stat_project, "pipeline", "project").write(shared.PIPELINE_SOURCE)
    results = [
        _helper_process(same_stat_project, _TYPED_PROCESS_MANIFEST, seed) for seed in ("1", "2")
    ]
    for result in results:
        assert shared.FALLBACK not in result.stderr, result.stderr
        first, second = json.loads(result.stdout)
        assert shared.VALUE_KEY in first, result.stdout
        assert first == second, "New unread objects of the same types must keep the manifest"
    assert results[0].stdout == results[1].stdout, (
        "Unread state with no symmetry must keep complete manifest bytes across processes"
    )


# Two definitions of `_helper` holding their values as defaults, told apart by an unread tag;
# `{body}` is added to the first's return, so only its source can be too deep to parse.
_DEEP_HOLDER_TEMPLATE = """import functools

from pivot import Pipeline, stage


def _helper_collect(holders):
    return sum(holder() * (1 if holder.tag == "left" else 2) for holder in holders)


def _helper(x={left}):
    return x{body}


_helper.tag = "left"
_LEFT = _helper


def _helper(x={right}):
    return x


_helper.tag = "right"
_BOUND = functools.partial(_helper_collect, {container}((_LEFT, _helper)))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
# A body too deep to parse in the `_MASK_FRAMES` frames past the current depth that
# `_helper_shallow` leaves to the mask, and a body shallow enough, which still gives the first
# holder code of its own, so that the set's holders do not tie.
_DEEP_BODY = " + 0" * 200
_SHALLOW_BODY = " + 0"
_MASK_FRAMES = 60


def _helper_shallow(
    refusals: list[str],
    lowered: list[str],
    caller: str,
    call: typing.Callable[..., object],
    obj: object,
    *args: object,
) -> object:
    """`call(obj, *args)`, the mask's holder-code parse, under a recursion limit `_MASK_FRAMES`
    past the current depth where the function `caller` names calls it (counted in `lowered`),
    keeping the tag of each holder whose source it refuses; at full depth for any other caller."""
    if sys._getframe(1).f_code.co_name != caller:
        return call(obj, *args)
    lowered.append(getattr(obj, "tag", ""))
    depth, frame = 0, sys._getframe()
    while frame is not None:
        depth, frame = depth + 1, frame.f_back
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(depth + _MASK_FRAMES)
    try:
        return call(obj, *args)
    except fingerprint._DeepInputRefusal:
        refusals.append(getattr(obj, "tag", ""))
        raise
    finally:
        sys.setrecursionlimit(limit)


def _helper_walk_hashes(
    hashed: list[str],
    compute: typing.Callable[..., str],
    func: object,
    **kwargs: typing.Any,
) -> str:
    """`fingerprint._compute_function_hash` (`compute`), keeping the name of each function whose
    hash the walk computes rather than reads from its cache."""
    hashed.append(getattr(func, "__name__", ""))
    return compute(func, **kwargs)


def _helper_refused_fallbacks(
    caplog: pytest.LogCaptureFixture, refusal: str, key: str
) -> tuple[int, int]:
    """How many fallback warnings were captured, and how many of them name the stage, `refusal`
    and the shared key `key`; clears the captured records."""
    messages = [record.getMessage() for record in caplog.records]
    caplog.clear()
    fallbacks = [message for message in messages if shared.FALLBACK in message]
    named = [
        message
        for message in fallbacks
        if "Stage 'probe/result'" in message and refusal in message and f"'{key}'" in message
    ]
    return len(fallbacks), len(named)


def _helper_masked_fingerprints(
    route: source_races.Route,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    caller: str,
    container: str,
    cached: bool,
    body: str,
) -> tuple[list[tuple[int, int]], list[str], list[str]]:
    """Fingerprints of `_DEEP_HOLDER_TEMPLATE`'s holders with `body`, before, again and after a
    source swap of their values, each with the mask's parse at `caller` under the lowered limit
    (`_helper_shallow`): by fingerprint, its fallback warnings and those of them that name the
    stage, the refusal and the shared key; the tags of the holders whose source the mask refused;
    and the tags of those it parsed under the lowered limit. Checks that the walk hashed the
    holders unless `cached` had their digests hashed first."""
    refusals = list[str]()
    lowered = list[str]()
    hashed = list[str]()
    shallow = functools.partial(
        _helper_shallow, refusals, lowered, caller, fingerprint._relation_holder_code
    )
    fallbacks = list[tuple[int, int]]()
    with monkeypatch.context() as walked:
        walked.setattr(
            fingerprint,
            "_compute_function_hash",
            functools.partial(_helper_walk_hashes, hashed, fingerprint._compute_function_hash),
        )
        for left, right in (("1", "2"), ("1", "2"), ("2", "1")):
            route.write(
                _DEEP_HOLDER_TEMPLATE.format(
                    left=left, right=right, container=container, body=body
                ).encode()
            )
            module = route.load(monkeypatch)
            info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
            if cached:
                for holder in (module._LEFT, module._helper):
                    fingerprint.hash_function_ast(holder)
            hashed.clear()
            with monkeypatch.context() as masked:
                masked.setattr(fingerprint, "_relation_holder_code", shallow)
                api.stage_fingerprint("probe/result", info, use_manifest_cache=False)
            fallbacks.append(
                _helper_refused_fallbacks(caplog, "Source of '_helper'", shared.DEFAULT_VALUE_KEY)
            )
            assert ("_helper" in hashed) is not cached, f"Functions the walk hashed: {hashed}"
    return fallbacks, refusals, lowered


def _helper_assert_refusal_reruns(
    fallbacks: list[tuple[int, int]], refusals: list[str], refused: str
) -> None:
    """Only the fixture's one holder was refused, and each fingerprint, before and after the
    source swap, took the fallback with one warning, which names the stage, the refusal and the
    shared key, so the swap reruns the stage."""
    assert set(refusals) == {refused}, f"Refusals, by holder: {refusals}"
    assert fallbacks == [(1, 1)] * 3, (
        f"Fallback warnings, and those naming the refusal and the key, by fingerprint: {fallbacks}"
    )


@pytest.mark.parametrize("cached", [False, True], ids=["walk_parses", "walk_cached"])
@pytest.mark.parametrize(
    ("caller", "container"),
    [
        pytest.param("_relation_holder_codes", "tuple", id="holder_codes-tuple"),
        pytest.param("_relation_holder_codes", "frozenset", id="holder_codes-frozenset"),
        pytest.param("_relation_masked_label", "frozenset", id="masked_label-frozenset"),
    ],
)
def test_a_holder_too_deep_to_mask_takes_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    caller: str,
    container: str,
    cached: bool,
) -> None:
    """The walk reads a holder's cached code digest without parsing, so the value-blind graph's
    mask can parse its source first, with less stack left than the walk had. Where the mask
    refuses one holder's source, the stage takes the per-object fallback, with one warning that
    names the stage, the refusal and the shared key, before and after a source swap of the
    holders' values: no label stands for the code the mask could not write. At the same lowered
    limit, the same holders with a shallow body take no refusal and no fallback, so the depth of
    the source is what the mask refuses. The limit is lowered for the mask's parse at one site,
    where the holders' code digests ask for it or where the labels of holders the graph masks as
    owners do (the frozenset), so each site alone refuses. Each fingerprint runs either where the
    walk parses the holders or, once their digests are hashed at full depth, where it reads them
    from its cache."""
    # The mask's decorator strip imports it on first use; under the lowered limit that import
    # would refuse with nothing deep.
    importlib.import_module("pivot.compose")
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    fallbacks, refusals, lowered = _helper_masked_fingerprints(
        route, monkeypatch, caplog, caller, container, cached, _DEEP_BODY
    )
    assert "left" in lowered, f"The limit must be lowered at {caller}: {lowered}"
    _helper_assert_refusal_reruns(fallbacks, refusals, "left")
    fallbacks, refusals, lowered = _helper_masked_fingerprints(
        route, monkeypatch, caplog, caller, container, cached, _SHALLOW_BODY
    )
    assert "left" in lowered, f"The limit must be lowered at {caller} for the control: {lowered}"
    assert (fallbacks, refusals) == ([(0, 0)] * 3, []), (
        f"At the same limit, a shallow holder must take no refusal and no fallback: {fallbacks}, "
        + f"{refusals}"
    )


def _helper_deep_default_manifest(
    route: source_races.Route,
    monkeypatch: pytest.MonkeyPatch,
    left: str,
    right: str,
) -> tuple[str, dict[str, str]]:
    """The stage's output and a fingerprint's manifest for holders whose defaults `left` and
    `right` write, each holder's digest hashed first, so the fingerprint reads it from the
    cache."""
    route.write(
        _DEEP_HOLDER_TEMPLATE.format(
            left=left, right=right, container="frozenset", body=""
        ).encode()
    )
    module = route.load(monkeypatch)
    for holder in (module._LEFT, module._helper):
        fingerprint.hash_function_ast(holder)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    output = typing.cast("str", info["func"]())
    return output, api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest


def test_a_default_expression_as_deep_as_the_walk_accepts_is_masked_without_a_refusal(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One holder's default expression is as deep as the walk accepts, and the fingerprint reads
    the holders' digests from the cache, so the mask parses their sources first, deeper in the
    stack than the walk did. The mask replaces each value-writing expression before any step
    that recurses, so it refuses nothing, and a source swap of the expressions between holders
    only an unread tag tells apart still reruns the stage."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    low, high = 1, 4000
    while low < high:
        terms = (low + high + 1) // 2
        try:
            _helper_deep_default_manifest(route, monkeypatch, "1" + " + 0" * terms, "2")
        except fingerprint._DeepInputRefusal:
            high = terms - 1
        else:
            low = terms
    assert low < 4000, "The walk must refuse a deep enough default expression"
    deep = "1" + " + 0" * low
    caplog.clear()
    refused = mocker.spy(fingerprint, "_relation_refused_digest")
    runs = [
        _helper_deep_default_manifest(route, monkeypatch, left, right)
        for left, right in ((deep, "2"), (deep, "2"), ("2", deep))
    ]
    assert refused.call_count == 0, "The mask must not refuse a masked expression"
    assert [output for output, _ in runs] == ["5", "5", "4"]
    fallbacks = shared.fallback_count(caplog)
    assert runs[2][1] != runs[1][1] or fallbacks > 0, (
        "A source swap of the expressions must rerun the stage"
    )
