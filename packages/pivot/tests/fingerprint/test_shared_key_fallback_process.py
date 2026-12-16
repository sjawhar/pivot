from __future__ import annotations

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


# Two holders of one key in `{container}`, which closures made by `make` reach from the object
# `{holder}` names, told apart only by a tag on each closure that no walk reads; `{left}` and
# `{right}` define each holder, with what follows it, and `{inner}` and `{read}` are how `make`
# reaches its value. Neither holder stays bound to the module's name, which would tell them apart.
_CLASS_BODY_TEMPLATE = """import contextlib
import enum
import functools
import sys

from pivot import Pipeline, stage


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


class Meta(type):
    def __new__(mcs, name, bases, namespace, scale=0):
        namespace["SCALE"] = scale
        return super().__new__(mcs, name, bases, namespace)


class Sub:
    def __init_subclass__(cls, scale=0, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.SCALE = scale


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


def _helper_collect(helpers):
    return sorted((helper.tag, helper()) for helper in helpers)


_BOUND = functools.partial(_helper_collect, {container}((_LEFT, _RIGHT)))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
# How `make` reaches the holders' values from the object it is given, by reader: the attribute
# `SCALE` of a class; that of a class inside `Outer` or of the class `factory` makes, with
# `Outer` or `factory` reached too; or the default of the method `read` of a class `K`. Each
# with the name of that object and the shared key its holders write.
_CLASS_READERS = {
    "class": ("C", "held", "inner.SCALE", "values:const:pipeline.C.SCALE"),
    "outer": ("Outer", "held.C", "(inner.SCALE, held.NAME)", "values:const:pipeline.Outer.C.SCALE"),
    "factory": (
        "factory",
        "held()",
        "(inner.SCALE, held.__name__)",
        "values:const:pipeline.factory.<locals>.C.SCALE",
    ),
    "method": ("K", "held", "(inner.read(None), inner.NAME)", "values:default:pipeline.K.read.x"),
}
# Each place the value-blind mask replaces what writes the value, with the reader that reaches
# it: the value of a top-level assignment in the class body, of any form; a decorator's
# arguments, also over a body binding or a bare annotation; a class keyword, which a metaclass
# or `__init_subclass__` writes; an enum's member, whose class the value reaches; and the code
# of an enclosing class or function, which holds the holder's.
_CLASS_BODY_BINDINGS = {
    "top-level": ("class", "class C:\n    SCALE = {v}\n"),
    "annotated": ("class", "class C:\n    SCALE: int = {v}\n"),
    "unpacking": ("class", "class C:\n    SCALE, OTHER = {v}, 0\n"),
    "chained": ("class", "class C:\n    OTHER = SCALE = {v}\n"),
    "augmented": ("class", "class C:\n    SCALE = 0\n    SCALE += {v}\n"),
    "decorator": ("class", "@setscale({v})\nclass C:\n    pass\n"),
    "metaclass": ("class", "class C(metaclass=Meta, scale={v}):\n    pass\n"),
    "init-subclass": ("class", "class C(Sub, scale={v}):\n    pass\n"),
    "renew-subclass": ("class", "@renew({v})\nclass C:\n    SCALE = 0\n"),
    "decorator-override": ("class", "@setscale({v})\nclass C:\n    SCALE = 0\n"),
    "metaclass-override": ("class", "class C(metaclass=Meta, scale={v}):\n    SCALE = 0\n"),
    "annotation-decorator": ("class", "@setscale({v})\nclass C:\n    SCALE: int\n"),
    "enum-members": ("class", "class C(enum.Enum):\n    SCALE = {v}\n    OTHER = 9\n"),
    "method-default": (
        "method",
        "class K:\n    NAME = 'x'\n\n    def read(self, x={v}):\n        return x\n",
    ),
    "outer-class": ("outer", "class Outer:\n    NAME = 'x'\n\n    class C:\n        SCALE = {v}\n"),
    "factory-class": (
        "factory",
        "def factory():\n    class C:\n        SCALE = {v}\n\n    return C\n",
    ),
}
_SYMMETRIC_FALLBACK = "no state Pivot reads tells"
# Each class body that writes `SCALE` where the mask leaves the source that moves it whole, with
# the reason its warning names: a binding of `SCALE` in a block or as a target, where control
# flow can choose the value; a call that can write the namespace; or a replaced value that reads
# a function the body defines.
_BOUND_IN_A_BLOCK = "Class 'C' binds 'SCALE' outside a top-level assignment in its body"
_WRITTEN_BY_A_CALL = "Class 'C' can write 'SCALE' through a call in its body"
_CLASS_BODY_ESCAPES = {
    "if": ("class C:\n    if True:\n        SCALE = {v}\n", _BOUND_IN_A_BLOCK),
    "try": (
        "class C:\n    try:\n        SCALE = {v}\n    except Exception:\n        pass\n",
        _BOUND_IN_A_BLOCK,
    ),
    "with": (
        "class C:\n    with contextlib.nullcontext():\n        SCALE = {v}\n",
        _BOUND_IN_A_BLOCK,
    ),
    "with-as": (
        "class C:\n    with contextlib.nullcontext({v}) as SCALE:\n        pass\n",
        _BOUND_IN_A_BLOCK,
    ),
    "for": ("class C:\n    for _ in (0,):\n        SCALE = {v}\n", _BOUND_IN_A_BLOCK),
    "for-target": ("class C:\n    for SCALE in ({v},):\n        pass\n", _BOUND_IN_A_BLOCK),
    "while": ("class C:\n    while True:\n        SCALE = {v}\n        break\n", _BOUND_IN_A_BLOCK),
    "match-case": (
        "class C:\n    match 0:\n        case _:\n            SCALE = {v}\n",
        _BOUND_IN_A_BLOCK,
    ),
    "match-capture": (
        "class C:\n    match {v}:\n        case SCALE:\n            pass\n",
        _BOUND_IN_A_BLOCK,
    ),
    "assignment-expression": ("class C:\n    (SCALE := {v})\n", _BOUND_IN_A_BLOCK),
    "vars": ("class C:\n    vars()['SCALE'] = {v}\n", _WRITTEN_BY_A_CALL),
    "exec": ("class C:\n    exec('SCALE = {v}')\n", _WRITTEN_BY_A_CALL),
    "nested-namespace": (
        "class C:\n    def _init(namespace):\n        namespace['SCALE'] = {v}\n\n"
        + "    _init(vars())\n",
        _WRITTEN_BY_A_CALL,
    ),
    "nested-frame": (
        "class C:\n    def _init():\n        sys._getframe(1).f_locals['SCALE'] = {v}\n\n"
        + "    _init()\n",
        _WRITTEN_BY_A_CALL,
    ),
    "vars-override": ("class C:\n    SCALE = 0\n    vars()['SCALE'] = {v}\n", _WRITTEN_BY_A_CALL),
    "exec-override": ("class C:\n    SCALE = 0\n    exec('SCALE = {v}')\n", _WRITTEN_BY_A_CALL),
    "annotation-vars": (
        "class C:\n    SCALE: int\n    vars()['SCALE'] = {v}\n",
        _WRITTEN_BY_A_CALL,
    ),
    "annotation-exec": ("class C:\n    SCALE: int\n    exec('SCALE = {v}')\n", _WRITTEN_BY_A_CALL),
    "nested-call": (
        "class C:\n    def _make():\n        return {v}\n\n    SCALE = _make()\n",
        "Class 'C' computes 'SCALE' from '_make' of its body",
    ),
    "unpacking-nested-call": (
        "class C:\n    def _m():\n        return 0\n\n    SCALE, OTHER = {v}, _m()\n",
        "Class 'C' computes 'SCALE' from '_m' of its body",
    ),
}
# Each class whose body the class-body rule does not refuse: `SCALE` set after the class
# statement, which the body does not bind, also with a base; a replaced value whose
# comprehension variable or lambda parameter shadows a name the body binds; and a call through an
# attribute named `eval`, which reaches no name of the namespace. `{told}` is where an extra
# method tells the right holder apart.
_CLASS_BODY_UNREFUSED = {
    "assigned-after": "class C:\n{told}    pass\n\n\nC.SCALE = {v}\n",
    "assigned-after-with-base": "class C(Base):\n{told}    pass\n\n\nC.SCALE = {v}\n",
    "comprehension-shadow": "class C:\n{told}    i = 0\n    SCALE = [i for i in ({v},)][0]\n",
    "lambda-parameter-shadow": "class C:\n{told}    x = 0\n    SCALE = (lambda x: x)({v})\n",
    "attribute-eval-call": (
        "class _Tool:\n    def eval(self):\n        return 0\n\n\n"
        "class C:\n{told}    SCALE = {v}\n    DONE = _Tool().eval()\n"
    ),
}
_TOLD_APART = "    def extra(self):\n        return 0\n\n"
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
    case: tuple[str, str],
    container: str,
    told: str,
    hashed: tuple[str, ...],
    values: tuple[str, str],
) -> api.RegistryStageInfo:
    """The stage of `_CLASS_BODY_TEMPLATE` in `container`, whose two holders take the reader and
    the form of `case`, the left holder's with the first of `values` and the right's with the
    second and `told`, after the code digest of each object that the closures `hashed` names
    hold is hashed."""
    reader, form = case
    holder, inner, read, _ = _CLASS_READERS[reader]
    left, right = values
    route.write(
        _CLASS_BODY_TEMPLATE.format(
            holder=holder,
            inner=inner,
            read=read,
            left=form.format(v=left, told=""),
            right=form.format(v=right, told=told),
            container=container,
        ).encode()
    )
    module = route.load(monkeypatch)
    for name in hashed:
        for cell in getattr(module, name).__closure__:
            fingerprint.hash_function_ast(cell.cell_contents)
    return typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))


def _helper_fingerprint_twice(
    info: api.RegistryStageInfo, caplog: pytest.LogCaptureFixture, phrase: str, key: str
) -> tuple[list[tuple[int, int]], list[dict[str, str]]]:
    """For a fresh and then a cache-enabled fingerprint of the stage: its fallback warnings and
    those of them that name the stage, `phrase` and the shared key `key`
    (`_helper_refused_fallbacks`), and its manifest, which must hold `key`."""
    warnings = list[tuple[int, int]]()
    manifests = list[dict[str, str]]()
    for cache in (False, True):
        manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=cache).manifest
        assert key in manifest, "Both holders must have eligible observations"
        warnings.append(_helper_refused_fallbacks(caplog, phrase, key))
        manifests.append(manifest)
    return warnings, manifests


def _helper_class_runs(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: tuple[str, str],
    container: str,
    told: str,
    hashed: tuple[str, ...],
    phrase: str,
) -> tuple[list[str], list[tuple[int, int]], list[dict[str, str]]]:
    """Before and after a source edit that swaps the values 1 and 2 of `_helper_class_holders`'
    holders: the stage's output, and `_helper_fingerprint_twice` with `phrase` and the reader's
    shared key for each source."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    key = _CLASS_READERS[case[0]][3]
    outputs = list[str]()
    warnings = list[tuple[int, int]]()
    manifests = list[dict[str, str]]()
    for values in (("1", "2"), ("2", "1")):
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
        for name, case in _CLASS_BODY_BINDINGS.items()
        for container, fallbacks, equal in (
            ("frozenset", 1, _NONE_AGREE),
            ("tuple", 0, _EACH_SOURCE_AGREES),
        )
    ],
)
def test_a_class_attribute_swapped_between_class_holders_reruns_the_stage(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: tuple[str, str],
    container: str,
    fallbacks: int,
    equal: frozenset[tuple[int, int]],
    hashed: tuple[str, ...],
) -> None:
    """Two holders write the value from source that the value-blind graph writes masked: a
    top-level assignment of `SCALE` in a class body, of any form; a decorator's arguments, also
    over a body binding or a bare annotation; a class keyword that a metaclass or
    `__init_subclass__` writes; a decorator that returns a subclass of the same qualified name;
    an enum member; a method default, or a class body, inside an enclosing class or a factory
    function, whose code holds the holder's. A source edit swaps the values. In a set, each
    fingerprint, the fresh and the cache-enabled one of each source, takes the symmetric
    fallback with one warning that names the stage and the shared key, so the swap reruns; in a
    tuple, whose positions tell the holders apart, the swap changes the manifest with no warning
    and a cache-enabled fingerprint equals the fresh one. Each fingerprint runs either where the
    walk parses the holders or, once their digests are hashed, where it reads them from its
    cache."""
    outputs, warnings, manifests = _helper_class_runs(
        same_stat_project, monkeypatch, caplog, case, container, "", hashed, _SYMMETRIC_FALLBACK
    )
    assert outputs[0] != outputs[1], f"The swap must change the stage's output: {outputs}"
    assert warnings == [(fallbacks, fallbacks)] * 4, (
        f"Fallback warnings, and those of the symmetry under the key, by fingerprint: {warnings}"
    )
    agree = _helper_equal_pairs(manifests)
    assert agree == equal, f"Fingerprints, by place, whose manifests agree: {agree}"


@pytest.mark.parametrize("hashed", _CLASS_HOLDER_HASHES)
@pytest.mark.parametrize(
    ("case", "container", "refusal"),
    [
        pytest.param(("class", form), container, refusal, id=f"{name}-{container}")
        for name, (form, refusal) in _CLASS_BODY_ESCAPES.items()
        for container in ("frozenset", "tuple")
    ],
)
def test_a_class_attribute_that_escapes_the_mask_takes_the_fallback_on_every_fingerprint(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: tuple[str, str],
    container: str,
    refusal: str,
    hashed: tuple[str, ...],
) -> None:
    """Two class holders write `SCALE` where the mask leaves the source that moves the value
    whole: a binding in an `if`, `try`, `with`, `for`, `while` or `match` block, or as a `with
    ... as`, `for` or `case` target or an assignment expression, where control flow can choose
    the value; a call that can write the namespace (`vars()`, `exec`, a function the body defines
    and calls), also after `SCALE = 0` or a bare annotation; or a replaced value that reads a
    function the body defines, which the warning names with the attribute observed, also as an
    unpacking target. In a set or a tuple, each fingerprint, the fresh and the cache-enabled one
    of each source, before and after a source edit that swaps the values, takes the fallback and
    draws a label of its own, with one warning that names the stage, the class, the attribute,
    the reason and the shared key, so an unchanged stage and the swap both rerun. Each
    fingerprint runs either where the walk parses the classes or, once their digests are hashed,
    where it reads them from its cache."""
    outputs, warnings, manifests = _helper_class_runs(
        same_stat_project, monkeypatch, caplog, case, container, "", hashed, refusal
    )
    assert outputs[0] != outputs[1], f"The swap must change the stage's output: {outputs}"
    assert warnings == [(1, 1)] * 4, (
        f"Fallback warnings, and those naming the refusal and the key, by fingerprint: {warnings}"
    )
    agree = _helper_equal_pairs(manifests)
    assert agree == _NONE_AGREE, f"Each fingerprint must draw a label of its own: {agree} agree"


@pytest.mark.parametrize("hashed", _CLASS_HOLDER_HASHES)
@pytest.mark.parametrize(
    ("case", "container", "told"),
    [
        pytest.param(("class", form), container, told, id=f"{name}-{container}")
        for name, form in _CLASS_BODY_UNREFUSED.items()
        for container, told in (("frozenset", _TOLD_APART), ("tuple", ""))
    ],
)
def test_a_class_holder_the_class_body_rule_lets_through_reruns_without_a_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: tuple[str, str],
    container: str,
    told: str,
    hashed: tuple[str, ...],
) -> None:
    """Two class holders whose bodies the class-body rule does not refuse: `SCALE` set on the
    class after its statement, also on a class with a base, so the body does not bind it; and a
    replaced value whose comprehension variable or lambda parameter shadows a name the body
    binds, as that name is read in a scope of its own. A source edit swaps the values. In a
    tuple, and in a set where an extra method of the right holder tells the holders apart, the
    swap changes the manifest with no warning and a cache-enabled fingerprint equals the fresh
    one. Each fingerprint runs either where the walk parses the classes or, once their digests
    are hashed, where it reads them from its cache."""
    outputs, warnings, manifests = _helper_class_runs(
        same_stat_project, monkeypatch, caplog, case, container, told, hashed, shared.FALLBACK
    )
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
        characters.append(relation_checks.characters(written, rendered))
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
