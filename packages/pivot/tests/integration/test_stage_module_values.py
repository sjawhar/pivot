"""What a stage reads of a module after it writes a value on it, in a worker, through the installed
``pivot`` CLI.

The worker gets the project's modules, and a module ``pipeline.py`` makes at run time, by value
with the functions of each that a stage reaches. A value a stage writes on such a module, through
the module or through one of its functions, is the one the module and all its functions read
afterwards, as in a plain program, until the stage's job ends. Only a worker loads a stage's call
as loky hands it over, so these tests run the CLI on a small project.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml

from tests import helpers

if TYPE_CHECKING:
    import pathlib

# The project's helpers.py, not this test package's `helpers`: a module global, functions that
# read and set it, a function that sets a global the module does not define, and a class whose
# method reads the global.
_HELPERS = """\
LIMIT = 10


def limit() -> int:
    return LIMIT


def set_limit(n: int) -> None:
    global LIMIT
    LIMIT = n


def set_extra() -> None:
    global EXTRA
    EXTRA = "a"


class Box:
    def get(self) -> int:
        return LIMIT
"""

_B = """\
X = 1


def get() -> int:
    return X
"""

# A module that holds b.py, so a stage reaches b.py's module and functions through it.
_A = """\
import b


def read() -> int:
    return b.X


def read_via_b() -> int:
    return b.get()
"""

# Each stage writes a value on a module and returns what the module and its functions read
# afterwards. `dyn` is a module made at run time, which `sys.modules` does not hold. The module
# names `limit` and `get` let a stage's code name a function before its module, so the pickle
# reaches the function first. `dict_write` writes through the module's `__dict__`, which default
# fingerprinting refuses, so it runs only with unsafe fingerprinting. The four `a_*` and `b_*`
# stages run on one worker (`core.max_workers` 1), each `b_*` after its `a_*`: each reports its
# worker's pid and what it reads of helpers.py.
_PIPELINE = """\
import os
import types

from pivot import Pipeline, stage

import a
import b
import helpers
from helpers import limit

dyn = types.ModuleType("dyn")
exec(
    '''
X = 1


def get():
    return X


def set_x(n):
    global X
    X = n
''',
    vars(dyn),
)
get = dyn.get


def _job_reading() -> str:
    extra = getattr(helpers, "EXTRA", None)
    return f"{os.getpid()} {helpers.limit()} {helpers.LIMIT} {extra} {helpers.Box().get()}"


@stage
def module_write() -> str:
    helpers.LIMIT = 2
    return f"{helpers.limit()} {helpers.LIMIT}"


@stage
def global_write() -> str:
    helpers.set_limit(3)
    return f"{helpers.limit()} {helpers.LIMIT}"


@stage
def no_write() -> str:
    return f"{helpers.limit()} {helpers.LIMIT}"


@stage
def setattr_write() -> str:
    setattr(helpers, "LIMIT", 2)
    return f"{helpers.limit()} {helpers.LIMIT}"


@stage
def vars_write() -> str:
    vars(helpers)["LIMIT"] = 2
    return f"{helpers.limit()} {helpers.LIMIT}"


@stage
def dict_write() -> str:
    helpers.__dict__["LIMIT"] = 2
    return f"{helpers.limit()} {helpers.LIMIT}"


@stage
def through_module() -> str:
    b.X = 7
    return f"{a.read()}"


@stage
def through_function() -> str:
    b.X = 7
    return f"{a.read_via_b()} {b.get()}"


@stage
def only_a() -> str:
    a.b.X = 7
    return f"{a.read()} {a.read_via_b()}"


@stage
def function_first() -> str:
    first = limit()
    helpers.LIMIT = 2
    return f"{first} {limit()} {helpers.limit()}"


@stage
def class_method() -> str:
    helpers.LIMIT = 2
    return f"{helpers.Box().get()}"


@stage
def dyn_module_write() -> str:
    dyn.X = 2
    return f"{dyn.get()} {dyn.X}"


@stage
def dyn_global_write() -> str:
    dyn.set_x(3)
    return f"{dyn.X} {dyn.get()}"


@stage
def dyn_function_first() -> str:
    got = get()
    dyn.set_x(3)
    return f"{got} {dyn.X} {get()}"


@stage
def a_module_write() -> str:
    helpers.LIMIT = 2
    helpers.EXTRA = "a"
    return _job_reading()


@stage
def b_after_module_write(previous: str) -> str:
    return _job_reading()


@stage
def a_global_write() -> str:
    helpers.set_limit(3)
    helpers.set_extra()
    return _job_reading()


@stage
def b_after_global_write(previous: str) -> str:
    return _job_reading()


with Pipeline("rows") as pipeline:
    module_write()
    global_write()
    no_write()
    setattr_write()
    vars_write()
    dict_write()
    through_module()
    through_function()
    only_a()
    function_first()
    class_method()
    dyn_module_write()
    dyn_global_write()
    dyn_function_first()
    b_after_module_write(a_module_write())
    b_after_global_write(a_global_write())
"""

_PROJECT = {"helpers.py": _HELPERS, "a.py": _A, "b.py": _B, "pipeline.py": _PIPELINE}


def _project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The project above in a ``helpers.git_project``: its root and the home its commands run
    with."""
    root, home = helpers.git_project(tmp_path)
    for name, text in _PROJECT.items():
        (root / name).write_text(text)
    return root, home


def _output(root: pathlib.Path, stage: str) -> str:
    """What stage ``stage`` of pipeline ``rows`` wrote."""
    return (root / "data" / "rows" / f"{stage}.txt").read_text()


@pytest.mark.parametrize(
    "command", [pytest.param("repro", id="via_repro"), pytest.param("run", id="via_run")]
)
@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        pytest.param("module_write", "2 2", id="row1-module_write"),
        pytest.param("global_write", "3 3", id="row3-global_write"),
        pytest.param("no_write", "10 10", id="row5-no_write"),
        pytest.param("setattr_write", "2 2", id="row7-setattr"),
        pytest.param("vars_write", "2 2", id="row7-vars"),
        pytest.param("through_module", "7", id="row8-through_module"),
        pytest.param("through_function", "7 7", id="row8-through_function"),
        pytest.param("only_a", "7 7", id="row8-only_a"),
        pytest.param("function_first", "10 2 2", id="order-function_first"),
        pytest.param("class_method", "2", id="class-method"),
        pytest.param("dyn_module_write", "2 2", id="row12-module_write"),
        pytest.param("dyn_global_write", "3 3", id="row12-global_write"),
        pytest.param("dyn_function_first", "1 3 3", id="row12-function_first"),
    ],
)
def test_a_stage_reads_the_module_value_it_wrote_in_a_worker(
    tmp_path: pathlib.Path, command: str, stage: str, expected: str
) -> None:
    """A value a stage writes on a module, through the module object (an attribute, ``setattr``,
    ``vars()``) or through a function of the module, is the one the module, its functions and its
    class's method read afterwards in the same stage, whichever the stage's code names first, for
    a module of the project, one the stage reaches only through another module, and one
    ``pipeline.py`` makes at run time."""
    root, home = _project(tmp_path)

    out = helpers.ok(helpers.run_pivot(root, home, command, f"rows/{stage}"))

    assert _output(root, stage) == expected, out


def test_a_write_through_the_modules_dict_reaches_its_functions_with_unsafe_fingerprinting(
    tmp_path: pathlib.Path,
) -> None:
    """Default fingerprinting refuses a stage that reads a module's ``__dict__``, naming it. With
    unsafe fingerprinting, a value the stage writes through ``helpers.__dict__`` is the one
    helpers.py's function reads afterwards."""
    root, home = _project(tmp_path)

    refused = helpers.run_pivot(root, home, "repro", "rows/dict_write")
    out = helpers.ok(
        helpers.run_pivot(
            root, home, "repro", "rows/dict_write", extra_env={"PIVOT_UNSAFE_FINGERPRINTING": "1"}
        )
    )

    assert refused.returncode != 0, refused.stdout + refused.stderr
    assert "captures non-scalar variable 'helpers.__dict__'" in refused.stderr, refused.stderr
    assert _output(root, "dict_write") == "2 2", out


def test_a_module_value_a_stage_wrote_ends_with_its_job(tmp_path: pathlib.Path) -> None:
    """Four stages run on one warm worker, each ``b_*`` after its ``a_*``. ``a_module_write``
    writes helpers.py's ``LIMIT`` and ``EXTRA``, a global only it creates, through the module, and
    ``a_global_write`` writes them through helpers.py's functions; each ``b_*`` stage reads
    helpers.py's own values through its function, the module and its class's method, and no
    ``EXTRA``."""
    root, home = _project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 1\n")

    out = helpers.ok(
        helpers.run_pivot(
            root, home, "repro", "rows/b_after_module_write", "rows/b_after_global_write"
        )
    )

    stages = ("a_module_write", "b_after_module_write", "a_global_write", "b_after_global_write")
    readings = {stage: _output(root, stage).split(" ", 1) for stage in stages}
    pids = {pid for pid, _ in readings.values()}
    after = [readings[stage][1] for stage in ("b_after_module_write", "b_after_global_write")]

    assert len(pids) == 1, f"one worker should run all four stages: {readings}"
    assert after == ["10 10 None 10", "10 10 None 10"], f"{readings}\n{out}"


# The `code_manifest` of the lock that Pivot at 5e3ce12b80fb2c49bb810387fe272d1341772465 writes for
# each of three stages of the project above, captured in a fresh virtual environment, where
# `$REPO` is a checkout of this repository:
#
#   cd "$(mktemp -d "$TMPDIR/pivot-capture.XXXX")"
#   uv venv -q -p python3.13 venv
#   git -C "$REPO" archive 5e3ce12b80fb2c49bb810387fe272d1341772465 packages/pivot | tar -x
#   VIRTUAL_ENV=$PWD/venv uv pip install -q --no-sources ./packages/pivot
#   mkdir home project  # then write `_PROJECT`'s files into project/
#   cd project && git init -q && HOME=$PWD/../home ../venv/bin/pivot init
#   HOME=$PWD/../home ../venv/bin/pivot repro rows/<stage>
#   # copy code_manifest from .pivot/stages/rows/<stage>.lock
#
# `--no-sources`, since `packages/pivot` names `pivot-tui` as a workspace source, which the
# archive does not hold. Any edit of `_PROJECT`'s files changes the manifests, which are then
# captured again.
_BASE_CODE_MANIFESTS = {
    "module_write": """\
const:helpers.LIMIT: '10'
func:helpers.limit: 90fe60ada9d53c7a
module:helpers: ''
out:rows/module_write:loader:pivot.loaders.Text:empty: f346543fc28fb29c
out:rows/module_write:loader:pivot.loaders.Text:load: 69b78870ffe7932d
out:rows/module_write:loader:pivot.loaders.Text:save: 952962a56fe6457b
out:rows/module_write:tag: data
self:module_write: a5e8a8b3df468931
""",
    "global_write": """\
const:helpers.LIMIT: '10'
func:helpers.limit: 90fe60ada9d53c7a
func:helpers.set_limit: 6ed1a4dfa0924acc
module:helpers: ''
out:rows/global_write:loader:pivot.loaders.Text:empty: f346543fc28fb29c
out:rows/global_write:loader:pivot.loaders.Text:load: 69b78870ffe7932d
out:rows/global_write:loader:pivot.loaders.Text:save: 952962a56fe6457b
out:rows/global_write:tag: data
self:global_write: 2eaa4912dfa784ee
""",
    "no_write": """\
const:helpers.LIMIT: '10'
func:helpers.limit: 90fe60ada9d53c7a
module:helpers: ''
out:rows/no_write:loader:pivot.loaders.Text:empty: f346543fc28fb29c
out:rows/no_write:loader:pivot.loaders.Text:load: 69b78870ffe7932d
out:rows/no_write:loader:pivot.loaders.Text:save: 952962a56fe6457b
out:rows/no_write:tag: data
self:no_write: d0374cdf0aed9f57
""",
}


def test_a_stage_keeps_the_code_manifest_the_base_gave_it(tmp_path: pathlib.Path) -> None:
    """Each of three stages writes the code manifest Pivot at 5e3ce12b wrote for it, whatever it
    writes on helpers.py, so a lock that Pivot wrote stays valid: a second ``pivot repro`` finds
    all three cached."""
    root, home = _project(tmp_path)
    targets = [f"rows/{stage}" for stage in _BASE_CODE_MANIFESTS]

    out = helpers.ok(helpers.run_pivot(root, home, "repro", *targets))
    again = helpers.run_pivot(root, home, "repro", "--json", *targets)

    locks = root / ".pivot" / "stages" / "rows"
    manifests = {
        stage: yaml.safe_load((locks / f"{stage}.lock").read_text())["code_manifest"]
        for stage in _BASE_CODE_MANIFESTS
    }
    assert manifests == {
        stage: yaml.safe_load(text) for stage, text in _BASE_CODE_MANIFESTS.items()
    }, out
    helpers.ok(again)
    assert helpers.stage_statuses(again.stdout) == dict.fromkeys(targets, "cached"), again.stdout
