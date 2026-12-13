# pyright: reportImplicitStringConcatenation=false

"""The covered thread rule through the CLI: what a covered module's import starts belongs to it.

Each test drives the installed ``pivot`` CLI in a fresh project.

D1: a loaded user module whose top level starts a loader thread that imports another user module
(`plugin`) after the module's own import returns; the stage body-imports the module and joins the
loader before it returns. The loader is a covered thread, so the stage caches, with no warning,
and an edit to the module reruns it. A thread the stage itself starts after its covered import
returned is not covered: its import is counted.

D2: a covered module that joins its loader thread inside its own import, in a worker where an
upstream stage `a` already made `plugin` resident. The loader's hooked import of the resident
`plugin` is not counted, so `count` caches whether or not `a` ran first in that worker.

Straddle: the loader's import makes `plugin` resident while the covered import is open and
returns after it closed; the stage joins the loader or keeps working until it ends. It caches.

Further cases: a loader started from a covered module's loader thread (transitive); a pool
created before the covered import, whose thread is not covered (stated limit); a covered thread
of one stage still running in the next stage; the stage's own unhooked load of a module a covered
import then imports; and the AD2 hand-off shapes (`threading.Timer`, an asyncio loop on a thread,
`concurrent.futures.wait`, a daemon thread that outlives the stage).
"""

import json
import os
import pathlib
import subprocess
import sys
from typing import cast

import pytest
import yaml
from tests import helpers
from tests.fingerprint import source_races

from pivot import skip

_LINES = "Local Set Default Proof Using\nSet Default Proof Using\nLemma a\n"

# helpers/lib.py starts a loader named `plugin-loader*` at import time. The loader waits until the
# module has finished importing, then imports `plugin`. Two spellings: a thread with `__import__`,
# and a ThreadPoolExecutor task with `importlib.import_module`.
_LOADER_LIBS = {
    "thread-dunder-import": (
        "import threading\nimport time\n\n"
        "_ready = threading.Event()\n\n\n"
        "def _load_plugins():\n"
        "    _ready.wait(10)\n"
        "    time.sleep(0.05)\n"
        "    __import__('plugin')\n\n\n"
        "threading.Thread(target=_load_plugins, name='plugin-loader', daemon=True).start()\n\n"
        "VALUE = 1\n"
        "_ready.set()\n"
    ),
    "pool-import-module": (
        "import concurrent.futures\nimport importlib\nimport threading\nimport time\n\n"
        "_ready = threading.Event()\n\n\n"
        "def _load_plugins():\n"
        "    _ready.wait(10)\n"
        "    time.sleep(0.05)\n"
        "    importlib.import_module('plugin')\n\n\n"
        "_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix='plugin-loader')\n"
        "_pool.submit(_load_plugins)\n"
        "_pool.shutdown(wait=False)\n\n"
        "VALUE = 1\n"
        "_ready.set()\n"
    ),
}

_BODY_IMPORT_PIPELINE = """\
import threading

import helpers.lib
from pivot import Pipeline, stage


@stage
def count(text: str) -> dict:
    import helpers.lib

    for thread in threading.enumerate():
        if thread.name.startswith("plugin-loader"):
            thread.join(10)
    return {"v": helpers.lib.VALUE + len(text.splitlines())}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""

# A thread the stage starts after a covered import returns is not covered, so its import is counted.
_STAGE_THREAD_PIPELINE = """\
import threading

import helpers.lib
from pivot import Pipeline, stage


@stage
def count(text: str) -> dict:
    import helpers.lib

    worker = threading.Thread(target=lambda: __import__("plugin"))
    worker.start()
    worker.join()
    return {"v": helpers.lib.VALUE + len(text.splitlines())}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""


def _ok(result: subprocess.CompletedProcess[str]) -> str:
    assert result.returncode == 0, result.stdout + result.stderr
    return " ".join((result.stdout + result.stderr).split())


def _project(tmp_path: pathlib.Path, lib: str, pipeline: str) -> pathlib.Path:
    home = tmp_path / "home"
    project = tmp_path / "project"
    files = {
        "helpers/__init__.py": "",
        "helpers/lib.py": lib,
        "plugin.py": "FACTOR = 1\n",
        "pipeline.py": pipeline,
        "data/raw/lines.txt": _LINES,
    }
    for rel, text in files.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_text(text)
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    _ok(helpers.run_pivot(project, home, "init"))
    return project


def _value(project: pathlib.Path) -> object:
    return yaml.safe_load((project / "data" / "t" / "count.yaml").read_text())["v"]


@pytest.mark.parametrize("shape", sorted(_LOADER_LIBS))
def test_d1_body_import_of_module_whose_loader_thread_imports_after_it_returns_is_reused(
    tmp_path: pathlib.Path, shape: str
) -> None:
    """A loader thread a covered module starts may import after that module's import returns.
    Its import belongs to the covered import, so the stage emits no warning and reuses its result."""
    home = tmp_path / "home"
    project = _project(tmp_path, _LOADER_LIBS[shape], _BODY_IMPORT_PIPELINE)

    first = _ok(helpers.run_pivot(project, home, "repro"))
    again = helpers.run_pivot(project, home, "repro", "--json")
    _ok(again)

    assert "does not cover" not in first, first
    assert '"stage": "t/count", "status": "cached"' in again.stdout, again.stdout


@pytest.mark.parametrize("shape", sorted(_LOADER_LIBS))
def test_d1_loader_thread_stage_reruns_on_a_lib_edit(tmp_path: pathlib.Path, shape: str) -> None:
    """Once the stage reuses a loader thread's covered import, editing the covered module reruns
    the stage without an uncovered-import warning."""
    home = tmp_path / "home"
    project = _project(tmp_path, _LOADER_LIBS[shape], _BODY_IMPORT_PIPELINE)
    _ok(helpers.run_pivot(project, home, "repro"))
    _ok(helpers.run_pivot(project, home, "repro"))
    (project / "helpers" / "lib.py").write_text(
        _LOADER_LIBS[shape].replace("VALUE = 1\n", "VALUE = 100\n")
    )

    edited = _ok(helpers.run_pivot(project, home, "repro"))

    assert "does not cover" not in edited, edited
    assert _value(project) == 103


def test_d1_control_a_thread_the_stage_starts_after_the_covered_import_still_warns(
    tmp_path: pathlib.Path,
) -> None:
    """A thread the stage, rather than a covered module, starts after a covered import returns is
    not covered: its import is counted and the stage reruns."""
    home = tmp_path / "home"
    project = _project(tmp_path, "VALUE = 1\n", _STAGE_THREAD_PIPELINE)

    first = _ok(helpers.run_pivot(project, home, "repro"))
    again = helpers.run_pivot(project, home, "repro", "--json")
    _ok(again)

    assert "does not cover: plugin" in first, first
    assert '"stage": "t/count", "status": "ran"' in again.stdout, again.stdout


# A covered module starts and joins its loader during import, so the loader remains covered
# whether `plugin` was already resident.
_JOINED_THREAD_LIBS = {
    "thread-dunder-import": (
        "import threading\n\n"
        "_t = threading.Thread(target=lambda: __import__('plugin'))\n_t.start()\n_t.join()\n\n"
        "VALUE = 1\n"
    ),
    "pool-import-module": (
        "import concurrent.futures\nimport importlib\n\n"
        "with concurrent.futures.ThreadPoolExecutor(2) as _pool:\n"
        "    _plugins = list(_pool.map(importlib.import_module, ['plugin']))\n\n"
        "VALUE = 1\n"
    ),
}

# Stage `a` body-imports `plugin` (covered for `a`) and returns a value that does not depend on its
# text, so a data refresh reruns `a` with the same output. `count` consumes `a` and body-imports
# helpers.lib. With `core.max_workers 1`, `a` runs first in the worker `count` then uses.
_WARM_PIPELINE = """\
import helpers.lib
import plugin
from pivot import Pipeline, stage


@stage
def a(text: str) -> dict:
{a_body}


@stage
def count(a: dict) -> dict:
    import helpers.lib
    return {{"v": helpers.lib.VALUE + a["v"]}}


with Pipeline("t") as pipeline:
    count(a(pipeline.input("lines.txt", t=str)))
"""
_A_IMPORTS_PLUGIN = '    import plugin\n    return {"v": plugin.FACTOR + 0 * len(text)}'
_A_DOES_NOT_IMPORT_PLUGIN = '    return {"v": 1 + 0 * len(text)}'


def _warm_project(tmp_path: pathlib.Path, shape: str, a_body: str) -> pathlib.Path:
    home = tmp_path / "home"
    project = _project(tmp_path, _JOINED_THREAD_LIBS[shape], _WARM_PIPELINE.format(a_body=a_body))
    _ok(helpers.run_pivot(project, home, "config", "set", "core.max_workers", "1"))
    return project


def _refresh_input(project: pathlib.Path, index: int) -> None:
    path = project / "data" / "raw" / "lines.txt"
    path.write_text(path.read_text() + f"Lemma extra{index}\n")


@pytest.mark.parametrize("shape", sorted(_JOINED_THREAD_LIBS))
def test_d2_covered_import_whose_joined_thread_imports_a_module_an_upstream_stage_loaded_caches(
    tmp_path: pathlib.Path, shape: str
) -> None:
    """A covered module's joined loader imports a module an upstream stage already loaded.
    The loader remains covered, so `count` emits no warning and reuses across data refreshes."""
    home = tmp_path / "home"
    project = _warm_project(tmp_path, shape, _A_IMPORTS_PLUGIN)

    first = _ok(helpers.run_pivot(project, home, "repro"))
    _refresh_input(project, 1)
    refreshed = helpers.run_pivot(project, home, "repro", "--json")
    _ok(refreshed)

    assert "does not cover" not in first, first
    assert '"stage": "t/a", "status": "ran"' in refreshed.stdout, refreshed.stdout
    assert '"stage": "t/count", "status": "cached"' in refreshed.stdout, refreshed.stdout


@pytest.mark.parametrize("shape", sorted(_JOINED_THREAD_LIBS))
def test_d2_control_without_the_upstream_import_the_same_layout_caches(
    tmp_path: pathlib.Path, shape: str
) -> None:
    """Without the upstream import, `plugin` is not resident when `count`'s covered module starts
    its loader; `count` still reuses across data refreshes."""
    home = tmp_path / "home"
    project = _warm_project(tmp_path, shape, _A_DOES_NOT_IMPORT_PLUGIN)

    first = _ok(helpers.run_pivot(project, home, "repro"))
    _refresh_input(project, 1)
    refreshed = helpers.run_pivot(project, home, "repro", "--json")
    _ok(refreshed)

    assert "does not cover" not in first, first
    assert '"stage": "t/count", "status": "cached"' in refreshed.stdout, refreshed.stdout


# The AD2 hand-off shapes: how a covered module's import can hand work to a thread. Each value is
# the project files over `_project`'s defaults; every stage body-imports what it reads, so no
# thread or pool handle reaches a pickled module.
_JOIN_LOADERS = (
    "    for thread in threading.enumerate():\n"
    '        if thread.name.startswith("plugin-loader"):\n'
    "            thread.join(10)\n"
)
_KEEP_WORKING = "    time.sleep(1.5)\n"
_HANDOFF_PIPELINE = """\
import threading
import time

import helpers.lib
from pivot import Pipeline, stage


@stage
def count(text: str) -> dict:
    import helpers.lib

{wait}    return {{"v": helpers.lib.VALUE + len(text.splitlines())}}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""
# `plugin` is registered at once and returns 0.5 s later, after the covered import has returned.
_SLOW_PLUGIN = "import time\n\ntime.sleep(0.5)\n\nFACTOR = 1\n"
_WAIT_RESIDENT = "while 'plugin' not in sys.modules:\n    time.sleep(0.001)\n\n"
_STRADDLE_LIBS = {
    "dunder": (
        "import sys\nimport threading\nimport time\n\n"
        "_t = threading.Thread(target=lambda: __import__('plugin'), name='plugin-loader')\n"
        "_t.start()\ndel _t\n" + _WAIT_RESIDENT + "VALUE = 1\n"
    ),
    "pool-import-module": (
        "import concurrent.futures\nimport importlib\nimport sys\nimport time\n\n"
        "_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix='plugin-loader')\n"
        "_pool.submit(importlib.import_module, 'plugin')\n"
        "_pool.shutdown(wait=False)\ndel _pool\n" + _WAIT_RESIDENT + "VALUE = 1\n"
    ),
}
_TIMER_LIB = (
    "import threading\n\n"
    "_timer = threading.Timer(0.05, __import__, args=('plugin',))\n"
    "_timer.name = 'plugin-loader'\n_timer.start()\ndel _timer\n\n"
    "VALUE = 1\n"
)
_NESTED_THREAD_LIB = (
    "import threading\nimport time\n\n"
    "_ready = threading.Event()\n\n\n"
    "def _load_plugins():\n"
    "    _ready.wait(10)\n"
    "    time.sleep(0.05)\n"
    "    __import__('plugin')\n\n\n"
    "def _start_loader():\n"
    "    inner = threading.Thread(target=_load_plugins)\n"
    "    inner.start()\n"
    "    inner.join()\n\n\n"
    "threading.Thread(target=_start_loader, name='plugin-loader', daemon=True).start()\n\n"
    "VALUE = 1\n"
    "_ready.set()\n"
)
_ASYNCIO_LIB = (
    "import asyncio\nimport importlib\nimport threading\n\n\n"
    "async def _load_plugins():\n"
    "    await asyncio.sleep(0.05)\n"
    "    loop = asyncio.get_running_loop()\n"
    "    await loop.run_in_executor(None, importlib.import_module, 'plugin')\n\n\n"
    "threading.Thread(target=lambda: asyncio.run(_load_plugins()), name='plugin-loader').start()\n\n"
    "VALUE = 1\n"
)
_FUTURES_WAIT_LIB = (
    "import concurrent.futures\nimport importlib\n\n"
    "_pool = concurrent.futures.ThreadPoolExecutor(2)\n"
    "concurrent.futures.wait([_pool.submit(importlib.import_module, 'plugin')])\n"
    "_pool.shutdown()\ndel _pool\n\n"
    "VALUE = 1\n"
)
_DAEMON_LIB = (
    "import threading\nimport time\n\n\n"
    "def _load_plugins():\n"
    "    time.sleep(2)\n"
    "    __import__('plugin')\n\n\n"
    "threading.Thread(target=_load_plugins, daemon=True).start()\n\n"
    "VALUE = 1\n"
)
# Residual (i): `scaled` first imports `helpers.pool`, whose pool thread then exists in the worker
# before `count`'s covered import of `helpers.lib` hands it the import of `plugin`.
_POOL_BEFORE_FILES = {
    "helpers/pool.py": (
        "import concurrent.futures\n\n"
        "SIZE = 1\n"
        "POOL = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix='plugin-loader')\n"
        "POOL.submit(int).result()\n"
    ),
    "helpers/lib.py": (
        "import importlib\n\n"
        "from helpers.pool import POOL\n\n"
        "POOL.submit(importlib.import_module, 'plugin').result()\n\n"
        "VALUE = 1\n"
    ),
    "pipeline.py": """\
import helpers.lib
import helpers.pool
from pivot import Pipeline, stage


@stage
def scaled(text: str) -> str:
    import helpers.pool

    return text * helpers.pool.SIZE


@stage
def count(scaled: str) -> dict:
    import helpers.lib

    return {"v": helpers.lib.VALUE + len(scaled.splitlines())}


with Pipeline("t") as pipeline:
    count(scaled(pipeline.input("lines.txt", t=str)))
""",
}
# Limit (iv): `scaled`'s covered import of `helpers.loader` starts a daemon thread that imports
# `late` once `count`, the next stage in the same worker, opens the gate.
_NEXT_STAGE_FILES = {
    "helpers/loader.py": (
        "import pathlib\nimport threading\nimport time\n\n"
        "SIZE = 1\n\n\n"
        "def _load_late():\n"
        "    gate = pathlib.Path('go')\n"
        "    while not gate.exists():\n"
        "        time.sleep(0.01)\n"
        "    __import__('late')\n\n\n"
        "threading.Thread(target=_load_late, daemon=True).start()\n"
    ),
    "late.py": "VALUE = 0\n",
    "pipeline.py": """\
import pathlib
import time

import helpers.loader
from pivot import Pipeline, stage


@stage
def scaled(text: str) -> str:
    import helpers.loader

    return text * helpers.loader.SIZE


@stage
def count(scaled: str) -> dict:
    pathlib.Path("go").write_text("open")
    time.sleep(0.5)
    return {"v": len(scaled.splitlines())}


with Pipeline("t") as pipeline:
    count(scaled(pipeline.input("lines.txt", t=str)))
""",
}


def _handoff(lib: str, wait: str, plugin: str = "FACTOR = 1\n") -> dict[str, str]:
    return {
        "helpers/lib.py": lib,
        "plugin.py": plugin,
        "pipeline.py": _HANDOFF_PIPELINE.format(wait=wait),
    }


_HANDOFFS = {
    "thread-joined-in-import": _handoff(_JOINED_THREAD_LIBS["thread-dunder-import"], ""),
    "thread-joined-by-stage": _handoff(_LOADER_LIBS["thread-dunder-import"], _JOIN_LOADERS),
    "straddle-dunder-join": _handoff(_STRADDLE_LIBS["dunder"], _JOIN_LOADERS, _SLOW_PLUGIN),
    "straddle-dunder-work": _handoff(_STRADDLE_LIBS["dunder"], _KEEP_WORKING, _SLOW_PLUGIN),
    "timer": _handoff(_TIMER_LIB, _JOIN_LOADERS),
    "pool-in-import": _handoff(_LOADER_LIBS["pool-import-module"], _JOIN_LOADERS),
    "straddle-pool-import-module-join": _handoff(
        _STRADDLE_LIBS["pool-import-module"], _JOIN_LOADERS, _SLOW_PLUGIN
    ),
    "straddle-pool-import-module-work": _handoff(
        _STRADDLE_LIBS["pool-import-module"], _KEEP_WORKING, _SLOW_PLUGIN
    ),
    "pool-before-import": _POOL_BEFORE_FILES,
    "nested-thread": _handoff(_NESTED_THREAD_LIB, _JOIN_LOADERS),
    "asyncio-loop-thread": _handoff(_ASYNCIO_LIB, _JOIN_LOADERS),
    "futures-wait": _handoff(_FUTURES_WAIT_LIB, ""),
    "daemon-outlives-stage": _handoff(_DAEMON_LIB, ""),
    "covered-thread-in-next-stage": _NEXT_STAGE_FILES,
}
# Under the covered thread rule every shape caches except these two, which are counted.
_COUNTED_HANDOFFS = ("pool-before-import", "covered-thread-in-next-stage")
_COVERED_HANDOFFS = sorted(set(_HANDOFFS) - set(_COUNTED_HANDOFFS))


def _handoff_project(tmp_path: pathlib.Path, shape: str) -> pathlib.Path:
    home = tmp_path / "home"
    files = _HANDOFFS[shape]
    project = _project(tmp_path, files.get("helpers/lib.py", ""), files["pipeline.py"])
    for rel, text in files.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_text(text)
    _ok(helpers.run_pivot(project, home, "config", "set", "core.max_workers", "1"))
    return project


@pytest.mark.parametrize("shape", _COVERED_HANDOFFS)
def test_thread_a_covered_import_hands_work_to_is_covered(
    tmp_path: pathlib.Path, shape: str
) -> None:
    """Each way a covered module's import hands an import of `plugin` to a thread it starts (a
    thread whose import makes `plugin` resident inside the covered import and returns after it,
    joined by the stage or ending while the stage works; a thread started by such a thread; a
    `threading.Timer`; an asyncio loop on such a thread; futures it waits on; a daemon thread
    that outlives the stage): the stage warns nothing, caches, and reruns on a lib edit."""
    home = tmp_path / "home"
    project = _handoff_project(tmp_path, shape)

    first = _ok(helpers.run_pivot(project, home, "repro"))
    _assert_plugin_is_readable_in_first_lock(project)
    again = helpers.run_pivot(project, home, "repro", "--json")
    _ok(again)
    lib = project / "helpers" / "lib.py"
    lib.write_text(lib.read_text().replace("VALUE = 1\n", "VALUE = 100\n"))
    edited = _ok(helpers.run_pivot(project, home, "repro"))

    assert "does not cover" not in first, first
    assert '"stage": "t/count", "status": "cached"' in again.stdout, again.stdout
    assert "does not cover" not in edited, edited
    assert _value(project) == 103


def test_import_handed_to_a_thread_that_existed_before_the_covered_import_is_counted(
    tmp_path: pathlib.Path,
) -> None:
    """Stated limit (i): a thread that existed before the covered import (a pool an earlier
    stage's import started in the same worker) is not a covered thread, so the import a covered
    module hands it is counted; the warning names the module and the fix."""
    home = tmp_path / "home"
    project = _handoff_project(tmp_path, "pool-before-import")

    first = _ok(helpers.run_pivot(project, home, "repro"))

    assert (
        "Stage 't/count' imported user modules its fingerprint does not cover: plugin." in first
    ), first
    assert "Fix: import them statically" in first, first
    assert "Stage 't/scaled' imported" not in first, first


def test_covered_thread_of_one_stage_is_not_covered_in_the_next(tmp_path: pathlib.Path) -> None:
    """A thread `scaled`'s covered import started is covered only for `scaled`: its import while
    `count` runs next in the same worker is counted for `count`."""
    home = tmp_path / "home"
    project = _handoff_project(tmp_path, "covered-thread-in-next-stage")

    first = _ok(helpers.run_pivot(project, home, "repro"))

    assert "Stage 't/count' imported user modules its fingerprint does not cover: late." in first, (
        first
    )
    assert "Stage 't/scaled' imported" not in first, first


_OWN_LOAD_PIPELINE = """\
import pathlib

import helpers.lib
from pivot import Pipeline, stage

ROOT = str(pathlib.Path(__file__).resolve().parent)


@stage
def count(text: str) -> dict:
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("late", ROOT + "/late.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["late"] = module
    spec.loader.exec_module(module)

    import helpers.lib

    return {"v": helpers.lib.VALUE + sys.modules["late"].VALUE + len(text.splitlines())}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""


def test_module_the_stage_loads_by_hand_stays_counted_when_a_covered_import_then_imports_it(
    tmp_path: pathlib.Path,
) -> None:
    """The stage registers `late` with `exec_module` while no covered thread runs (the manual
    loader case), then first-imports the covered `helpers.lib`, whose top level imports `late`.
    The load is counted: the stage warns and reruns, and an edit to `late` is seen."""
    home = tmp_path / "home"
    project = _project(tmp_path, "import late\n\nVALUE = 1\n", _OWN_LOAD_PIPELINE)
    (project / "late.py").write_text("VALUE = 0\n")

    first = _ok(helpers.run_pivot(project, home, "repro"))
    again = helpers.run_pivot(project, home, "repro", "--json")
    _ok(again)
    (project / "late.py").write_text("VALUE = 100\n")
    _ok(helpers.run_pivot(project, home, "repro"))

    assert "does not cover: late." in first, first
    assert '"stage": "t/count", "status": "ran"' in again.stdout, again.stdout
    assert _value(project) == 104


def _manifest(project: pathlib.Path) -> dict[str, str]:
    document = yaml.safe_load((project / ".pivot" / "stages" / "t" / "count.lock").read_text())
    return document["code_manifest"]


def _assert_plugin_is_readable_in_first_lock(project: pathlib.Path) -> None:
    manifest = _manifest(project)
    assert "plugin" not in skip.unreadable_source_modules(manifest), manifest


def _race_project(
    tmp_path: pathlib.Path, order: str, caller: str
) -> tuple[pathlib.Path, dict[str, str | None]]:
    project = _handoff_project(tmp_path, "straddle-dunder-work")
    (project / "plugin.py").write_bytes(source_races.SOURCE)
    (project / "helpers" / "lib.py").write_text(
        "import _pivot_source_race\n\n_pivot_source_race.launch_cli_import()\n\nVALUE = 1\n"
    )
    (project / "pipeline.py").write_text(_HANDOFF_PIPELINE.format(wait=""))
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        source_races.load_runtime(pathlib.Path(source_races.__file__))
        + f"_module.install_cli({str(project)!r}, {order!r}, {caller!r})\n"
    )
    environment: dict[str, str | None] = {
        "PYTHONPATH": os.pathsep.join([str(startup), *sys.path]),
        "SOURCE_RACE_COORDINATOR": None,
    }
    return project, environment


def _check_race_cli(tmp_path: pathlib.Path, order: str, caller: str) -> dict[str, object]:
    project, environment = _race_project(tmp_path, order, caller)
    home = tmp_path / "home"
    first = _ok(helpers.run_pivot(project, home, "repro", extra_env=environment))
    _assert_plugin_is_readable_in_first_lock(project)
    first_manifest = _manifest(project)
    assert "plugin" not in skip.edited_source_modules(first_manifest), first_manifest
    reports = [json.loads(path.read_text()) for path in project.glob("source-race-*.json")]
    assert len(reports) == 1, reports
    (report,) = reports
    assert report["record"] == source_races.text(project / "plugin.py", source_races.SOURCE)
    assert report["unseen"] is False
    assert report["check"] == [[], []]
    assert _value(project) == 4
    again = helpers.run_pivot(project, home, "repro", "--json", extra_env=environment)
    _ok(again)
    assert '"stage": "t/count", "status": "cached"' in again.stdout, again.stdout
    lib = project / "helpers" / "lib.py"
    lib.write_text(lib.read_text().replace("VALUE = 1\n", "VALUE = 100\n"))
    edited = _ok(helpers.run_pivot(project, home, "repro", extra_env=environment))
    assert _value(project) == 103
    assert "does not cover" not in first, first
    assert "does not cover" not in edited, edited
    _assert_plugin_is_readable_in_first_lock(project)
    return report


@pytest.mark.parametrize("order", ("O1", "O2", "O3", "O4"))
def test_discovery_source_scan_respects_recorder_order(tmp_path: pathlib.Path, order: str) -> None:
    _check_race_cli(tmp_path, order, "discovery")


def test_discovery_source_scan_defers_pending_pivot_source(tmp_path: pathlib.Path) -> None:
    report = _check_race_cli(tmp_path, "O5", "discovery")
    assert "plugin" not in cast("dict[str, str]", report["before"])
    assert report["pending_check"] == [[], []]


@pytest.mark.parametrize("order", ("O1", "O2", "O3", "O4"))
def test_post_stage_source_scan_respects_recorder_order(tmp_path: pathlib.Path, order: str) -> None:
    _check_race_cli(tmp_path, order, "post-stage")


def test_a_pre_record_covered_import_caches_without_an_unreadable_mark(
    tmp_path: pathlib.Path,
) -> None:
    report = _check_race_cli(tmp_path, "O5", "post-stage")
    assert "plugin" not in cast("dict[str, str]", report["before"])
    assert report["pending_check"] == [[], []]


def _run_pending_difference(
    tmp_path: pathlib.Path, *, unreadable: bool
) -> tuple[dict[str, str], str]:
    project = _handoff_project(tmp_path, "straddle-dunder-work")
    (project / "plugin.py").write_bytes(source_races.SOURCE)
    (project / "helpers" / "lib.py").write_text(
        "import _pivot_source_race\n\nVALUE = _pivot_source_race.different_source_value()\n"
    )
    (project / "pipeline.py").write_text(_HANDOFF_PIPELINE.format(wait=""))
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        source_races.load_runtime(pathlib.Path(source_races.__file__))
        + f"_module.install_difference({str(project)!r}, {unreadable!r})\n"
    )
    environment: dict[str, str | None] = {
        "PYTHONPATH": os.pathsep.join([str(startup), *sys.path]),
        "SOURCE_RACE_COORDINATOR": None,
    }
    home = tmp_path / "home"
    _ok(helpers.run_pivot(project, home, "repro", extra_env=environment))
    first = _manifest(project)
    assert _value(project) == 203, "the worker must execute the changed source, not coordinator A"
    again = helpers.run_pivot(project, home, "repro", "--json", extra_env=environment)
    _ok(again)
    assert '"stage": "t/count", "status": "ran"' in again.stdout, again.stdout
    assert _value(project) == 203
    third = helpers.run_pivot(project, home, "repro", "--json", extra_env=environment)
    _ok(third)
    return first, third.stdout


def test_pending_source_does_not_hide_a_coordinator_worker_code_difference(
    tmp_path: pathlib.Path,
) -> None:
    first, third = _run_pending_difference(tmp_path, unreadable=False)
    assert "plugin" in skip.edited_source_modules(first), first
    assert "plugin" not in skip.unreadable_source_modules(first), first
    assert '"stage": "t/count", "status": "cached"' in third, third


def test_pending_source_does_not_hide_an_unreadable_coordinator_record(
    tmp_path: pathlib.Path,
) -> None:
    first, third = _run_pending_difference(tmp_path, unreadable=True)
    assert "plugin" in skip.unreadable_source_modules(first), first
    assert '"stage": "t/count", "status": "ran"' in third, third
