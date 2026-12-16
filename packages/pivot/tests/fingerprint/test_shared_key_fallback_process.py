from __future__ import annotations

import collections
import gc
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
from tests.fingerprint import source_races
from tests.fingerprint import test_shared_key_hint_routes as routes

from pivot import api, fingerprint, loaded_source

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
        done.stderr.count(routes._FALLBACK),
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
        runs.append((values, output, manifest, result.stderr.count(routes._FALLBACK)))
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
    routes._helper_metadata_manifest(info, caplog, 1, _SCALAR_VALUE_KEY)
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
    assert result.stderr.count(routes._FALLBACK) == 2, result.stderr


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
    assert routes._DEFAULT_VALUE_KEY in first, run
    assert later == [first, first], f"The status and both runs must read one label: {run}"
    assert run["status"] == ["cached"], run
    assert run["runs"] == ["ran", "cached"], run
    assert (root / "data" / "probe" / "result.txt").read_text() == "5"
    assert result.stderr.count(routes._FALLBACK) == 1, result.stderr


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
    key = routes._DEFAULT_VALUE_KEY
    assert first[key] != second[key], "A seeded global `random` must not repeat the label"
    assert {name: value for name, value in first.items() if name != key} == {
        name: value for name, value in second.items() if name != key
    }
    assert result.stderr.count(routes._FALLBACK) == 2, result.stderr


def test_each_fingerprint_off_the_memo_draws_a_label_of_its_own(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two calls of `pivot.api.stage_fingerprint` on the fallback stage give two manifests that
    differ only in their `values:` entries, with a warning each (`_helper_metadata_manifest`),
    while two calls of `Pipeline.ensure_fingerprint` on one loaded pipeline give one manifest
    and one warning."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_helper_definitions(1, 2))
    module = route.load(monkeypatch)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == "5"
    routes._helper_metadata_manifest(info, caplog, 1, routes._DEFAULT_VALUE_KEY)
    memo = [module.pipeline.ensure_fingerprint("probe/result") for _ in range(2)]
    assert memo[1] == memo[0], "One loaded pipeline must keep one label"
    assert routes._helper_fallback_count(caplog) == 1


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
    routes._helper_metadata_manifest(info, caplog, 1, routes._DEFAULT_VALUE_KEY)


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
    entries: str,
    left: str,
    right: str,
    output: str,
) -> None:
    """The value-blind graph forms a dict's keys and values again with the owners and the copies
    of the holders' values masked. The owners' mask reaches nothing in `_TABLE`, so its masked
    form is its exact form, which the graph reads for its exact text too and masks part by part,
    forming no part on its own: the number of `_form` calls in a fingerprint does not grow with
    the table's size, and the table is built once, though the graph reads it as a key, an entry
    and a member of its dict. The test reads private functions because how often a value is
    formed is the cost it bounds, and only `_form` and `_FormBuilder.build`, which every form of
    a value takes, show it. Each size has a pipeline of its own, as its value-blind graph is
    another stage's, not a swap of this one's."""
    calls = list[int]()
    builds = list[collections.Counter[str]]()
    table = list[object]()
    form = fingerprint._form
    build = fingerprint._FormBuilder.build

    def counted(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        calls[-1] += 1
        return form(*args, **kwargs)

    def counted_build(builder: fingerprint._FormBuilder, value: object) -> typing.Any:
        if value is table[-1]:
            builds[-1]["masked" if builder.mask is not None else "exact"] += 1
        return build(builder, value)

    monkeypatch.setattr(fingerprint, "_form", counted)
    monkeypatch.setattr(fingerprint._FormBuilder, "build", counted_build)
    route = source_races.Route(same_stat_project, "pipeline", "project")
    for size in (20, 2000):
        source = _TABLE_ENTRIES_TEMPLATE.format(size=size, entries=entries, left=left, right=right)
        route.write(source.encode())
        module = route.load(monkeypatch)
        stage = f"probe{size}/result"
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage(stage))
        assert info["func"]() == output
        table.append(module._TABLE)
        calls.append(0)
        builds.append(collections.Counter[str]())
        manifest = api.stage_fingerprint(stage, info, use_manifest_cache=False).manifest
        assert routes._DEFAULT_VALUE_KEY in manifest, manifest
    assert calls[1] == calls[0], f"_form calls by size 20 and 2,000: {calls}"
    assert builds == [{"masked": 1}] * 2, f"Builds of the table per fingerprint: {builds}"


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


def test_copies_inside_a_deep_value_beside_holders_are_found_writing_a_bounded_number_of_texts(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each triple holds a holder, so the value-blind graph looks for copies of the holders'
    frozensets among its parts and those of `_DEEP`, each of which it reads by its exact text.
    It finds each part's text inside the text of the triple, not by writing the part again, so
    the number of texts written in a fingerprint does not grow with `_DEEP`'s depth, where
    writing each level on its own would write as many texts as levels, each as long as the
    level. The test counts `_FormBuilder.text`, which every written form takes, as how often a
    value is written is the cost it bounds."""
    texts = list[int]()
    text = fingerprint._FormBuilder.text

    def counted(builder: fingerprint._FormBuilder, form: object) -> str:
        texts[-1] += 1
        return text(builder, form)

    monkeypatch.setattr(fingerprint._FormBuilder, "text", counted)
    route = source_races.Route(same_stat_project, "pipeline", "project")
    for depth in (20, 600):
        route.write(_DEEP_TRIPLES_TEMPLATE.format(depth=depth).encode())
        module = route.load(monkeypatch)
        stage = f"probe{depth}/result"
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage(stage))
        assert info["func"]() == "5"
        texts.append(0)
        manifest = api.stage_fingerprint(stage, info, use_manifest_cache=False).manifest
        assert routes._DEFAULT_VALUE_KEY in manifest, manifest
    assert texts[1] == texts[0], f"Texts written by depth 20 and 600: {texts}"


class _CountedText(str):
    """A twin text that counts how often it is compared, equal or ordered."""

    comparisons: typing.ClassVar[int] = 0

    @typing.override
    def __hash__(self) -> int:
        return str.__hash__(self)

    @typing.override
    def __eq__(self, other: object) -> bool:
        _CountedText.comparisons += 1
        return str.__eq__(self, other)

    @typing.override
    def __lt__(self, other: str) -> bool:
        _CountedText.comparisons += 1
        return str.__lt__(self, other)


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
    ],
)
@pytest.mark.parametrize(
    ("bound", "metadata"),
    [
        pytest.param("_WIDE", "None", id="walk"),
        pytest.param("(_LEFT, _RIGHT)", "_WIDE", id="metadata"),
    ],
)
def test_a_wide_container_beside_holders_compares_twin_texts_a_bounded_number_of_times(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    wide: str,
    bound: str,
    metadata: str,
) -> None:
    """The value-blind graph reads each member's rank and each key's tie from its container's
    twin texts, counted and ranked once per container (`_RelationTally`), so for a container of
    2,000 functions beside the holders, in the walk or in metadata, it compares those texts
    fewer than 40 times per function, where comparing each member or key with every other would
    take 2,000. The test wraps each twin text, a private value, as how often texts are compared
    is the cost it bounds."""
    size = 2000
    twin = fingerprint._RelationTwins.twin

    def counted(twins: fingerprint._RelationTwins, value: object) -> str:
        return _CountedText(twin(twins, value))

    monkeypatch.setattr(fingerprint._RelationTwins, "twin", counted)
    route = source_races.Route(same_stat_project, "pipeline", "project")
    container = wide.replace("{size}", str(size))
    route.write(_WIDE_TEMPLATE.format(wide=container, bound=bound, metadata=metadata).encode())
    module = route.load(monkeypatch)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == "5"
    _CountedText.comparisons = 0
    api.stage_fingerprint("probe/result", info, use_manifest_cache=False)
    assert _CountedText.comparisons < 40 * size, _CountedText.comparisons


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


@pytest.mark.parametrize(("before", "after"), routes._FORWARD_REVERSE)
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
            routes._helper_holders_source(
                "default-literal", values, "_helper_keyed", _LITERAL_KEYS_CONTAINER
            ).encode()
        ),
        _STAGE_PROCESS_RUN,
        (before, after),
        routes._KEYED_OUTPUTS,
        {(1, 2): 1, (2, 1): 1},
        routes._DEFAULT_VALUE_KEY,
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
            routes._HOLDERS_PIPELINE_TEMPLATE.format(
                holders=routes._TAGGED_DEFAULT_HOLDERS.format(first=values[0], second=values[1]),
                collect="_helper_keyed",
                container=_LITERAL_KEYS_CONTAINER,
            ).encode()
        ),
        _STAGE_PROCESS_RUN,
        (before, after),
        _CROSSED_KEYS_OUTPUTS,
        {(2, 1): 1, (3, 1): 0},
        routes._DEFAULT_VALUE_KEY,
    )


@pytest.mark.parametrize(("before", "after"), routes._FORWARD_REVERSE)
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

    def _write(values: tuple[int, int]) -> None:
        metas = [("left", values[0]), ("right", values[1])]
        order.write(f"METAS = {metas!r}\nLOADS = []\n".encode())

    _helper_assert_fresh_runs(
        same_stat_project,
        _write,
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
    source_races.Route(same_stat_project, "order", "project").write(routes._METADATA_ORDER_SOURCE)
    source_races.Route(same_stat_project, "held", "project").write(_TYPED_HELD_SOURCE)
    source_races.Route(same_stat_project, "pipeline", "project").write(routes._PIPELINE_SOURCE)
    results = [
        _helper_process(same_stat_project, _TYPED_PROCESS_MANIFEST, seed) for seed in ("1", "2")
    ]
    for result in results:
        assert routes._FALLBACK not in result.stderr, result.stderr
        first, second = json.loads(result.stdout)
        assert routes._VALUE_KEY in first, result.stdout
        assert first == second, "New unread objects of the same types must keep the manifest"
    assert results[0].stdout == results[1].stdout, (
        "Unread state with no symmetry must keep complete manifest bytes across processes"
    )
