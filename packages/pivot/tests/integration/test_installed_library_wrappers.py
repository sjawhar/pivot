"""How a stage calls a function of an installed library behind a `wrapt` decorator, through the
installed `pivot` CLI, against what a plain `python` run of the same code prints.

The library `wlib` (`_WLIB`) is a small setuptools distribution installed into a venv over this
test environment, never put on `PYTHONPATH`. Its decorator adds 1000 to what the function it wraps
returns, so a call of the wrapper gives 1009, and a wrapper sent to the worker as the plain
function it wraps gives 9. A wrapper the worker can import by its module and qualified name as the
same object runs as plain Python does, however the pipeline imports or binds it. A wrapper that the
stage reads from outside its own body, that the worker cannot import as the same object and whose
own type cannot be pickled whole fails the stage before its body runs, with one error that names
the binding, the wrapper's own type and the fix (make it inside the stage's code); so does a value
the stage's code reads directly that cannot be pickled (a lock, under unsafe fingerprinting, also
one that a static method of a class sent by value captures as its default). An unsendable value
reached only inside another value keeps the generic error of a task that cannot be pickled.

Every stage body writes the file `body-entered` first, so a refusal test sees whether the body
ran. Each test makes its own project and runs `pivot repro` or `pivot run -f`, so no cache hit can
pass it. The venv is made once for the module (`wlib_venv`). The routes that need unsafe
fingerprinting set `core.unsafe_fingerprinting` in the project's config, the switch that
`PIVOT_UNSAFE_FINGERPRINTING=1` also sets, since `installed_dists.run_pivot` keeps every `PIVOT*`
variable from the command it runs.
"""

from __future__ import annotations

import dataclasses
import re
import shlex
from typing import TYPE_CHECKING

import pytest

from tests import helpers, installed_dists, shared_namespace

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Callable, Mapping

# The library: `lsquare`, a function behind the decorator `add_thousand`; `lmethod_holder`, whose
# method `square` is behind it; `psquare`, behind a `functools.wraps` decorator; `runtime()`, which
# makes a new wrapper of `plain_square` on each call, one that no module holds under the name it
# forwards (`plain_square`), and `RUNTIME_W`, one such wrapper the library module holds under
# another name; `Holder.static_square`, a static method over the decorator, the same wrapper on
# each access through the class, and `ReboundHolder.static_square`, the decorator over a static
# method, a new bound wrapper on each access.
_WLIB = """\
import functools

import wrapt


@wrapt.decorator
def add_thousand(wrapped, instance, args, kwargs):
    return wrapped(*args, **kwargs) + 1000


@add_thousand
def lsquare(x):
    return x * x


class lmethod_holder:
    @add_thousand
    def square(self, x):
        return x * x


def _plus_thousand(func):
    @functools.wraps(func)
    def inner(*args, **kwargs):
        return func(*args, **kwargs) + 1000

    return inner


@_plus_thousand
def psquare(x):
    return x * x


def plain_square(x):
    return x * x


def runtime():
    return add_thousand(plain_square)


RUNTIME_W = runtime()


class Holder:
    @staticmethod
    @add_thousand
    def static_square(x):
        return x * x


class ReboundHolder:
    @add_thousand
    @staticmethod
    def static_square(x):
        return x * x
"""

# The project's `pipeline.py`: after the lines `{imports}`, the stage `installed_dists.STAGE`
# writes the file `{sentinel}` (`_SENTINEL`) in the project's root and then returns the text of
# `{expression}`, which `installed_dists.OUTPUT` holds once it runs.
_SENTINEL = "body-entered"
_PIPELINE = """\
import pathlib

{imports}

from pivot import Pipeline, stage


@stage
def make() -> str:
    pathlib.Path("{sentinel}").write_text("ran")
    return str({expression})


with Pipeline("p") as pipeline:
    make()
"""

# What every call of a wrapper gives, as the stage writes it and a plain run prints it.
_CALLED = "1009"
# The fix that the refusal of an object the worker cannot get ends with.
_FIX = "inside the stage"
# What loky gives in place of every other error of a task that cannot be pickled.
_GENERIC = "Could not pickle the task to send it to the workers."
_TRACEBACK = "Traceback (most recent call last)"

# The project config that turns on unsafe fingerprinting, under which a stage may read a lock or
# a list global, which default fingerprinting refuses.
_UNSAFE = {".pivot/config.yaml": "core:\n  unsafe_fingerprinting: true\n"}

# The project's part of the namespace package `company`, which `company-client` shares, holding
# a wrapper: a runtime wrapper `W`, or the library's `lsquare`; and the module `helper`, in a
# `PYTHONPATH` entry, which the worker imports by name, which imports the package alone and reads
# `company.local` through it. Only the coordinator's sent submodule gives the worker
# `company.local`: the stage's own pickle does not carry it.
_LOCAL_RUNTIME = "import wlib\n\nW = wlib.runtime()\n\n\ndef value():\n    return str(W(3))\n"
_LOCAL_LSQUARE = "from wlib import lsquare\n\n\ndef value():\n    return str(lsquare(3))\n"
_HELPER = {"helper.py": "import company\n\n\ndef value():\n    return company.local.value()\n"}
_SENT_SUBMODULE_IMPORTS = "import company.client\nimport company.local\nimport helper"

# The project's part of `company` holding a lock above the function that reads it and calls the
# library's `lsquare`, and a `helper` that imports `company.local` itself, so the worker loads the
# module from its file where the coordinator does not send it.
_LOCAL_LOCKED = (
    "import threading\n\nimport wlib\n\nLOCK = threading.Lock()\n\n\n"
    + "def value():\n    with LOCK:\n        return str(wlib.lsquare(3))\n"
)
_HELPER_IMPORTING_LOCAL = {
    "helper.py": "import company.local\n\n\ndef value():\n    return company.local.value()\n"
}

# A by-value class whose dictionary reaches its subclass through an `__init_subclass__` registry,
# so the pickler splits its state with the subclass probe, and holds `{fn}` as `fn`. Default
# fingerprinting refuses the registry, a dict class attribute the hook reads (`captures non-scalar
# variable 'pipeline.Tools.kinds' (type: dict)`) before anything is pickled, so its routes run
# under unsafe fingerprinting.
_CLASS_STATE = """\
import wlib


class Tools:
    kinds = {{}}
    fn = {fn}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        Tools.kinds[cls.__name__] = cls


class Special(Tools):
    pass"""

# A by-value class, sent without its module and with no subclass, that holds a lock, `LOCK`, whose
# name sorts before that of its static method `use`, whose positional default captures it, so
# cloudpickle, which sends a class's entries in the order of their names, sends the lock first. It
# runs under unsafe fingerprinting (`_UNSAFE`), under which a stage may read a lock.
_CLASS_DEFAULT = """\
import threading


class Holder:
    LOCK = threading.Lock()

    @staticmethod
    def use(lock=LOCK):
        return lock.locked()"""

# A helper whose closure holds `{fn}` as its free variable `fn`.
_CLOSURE = """\
{imports}


def maker(fn):
    def helper():
        return fn(3)

    return helper


helper = maker({fn})"""


@dataclasses.dataclass(frozen=True)
class _HelperCode:
    """A project whose `pipeline.py` (`_PIPELINE`) holds `imports` and whose stage returns the text
    of `expression`, with `files` in its root and `extra_files` in a `PYTHONPATH` entry outside it
    (`shared_namespace.pythonpath_entry`), each path relative to the directory that holds it."""

    imports: str
    expression: str
    files: Mapping[str, str] = dataclasses.field(default_factory=dict[str, str])
    extra_files: Mapping[str, str] = dataclasses.field(default_factory=dict[str, str])


# The two commands that run the stage, each in a new project.
_COMMANDS = [
    pytest.param(("repro",), id="repro"),
    pytest.param(("run", "-f", installed_dists.STAGE), id="run"),
]


@pytest.fixture(scope="module")
def wlib_venv(tmp_path_factory: pytest.TempPathFactory) -> installed_dists.Venv:
    """A venv over this test environment (`installed_dists.make_venv`) into which `wlib`
    (`_WLIB`), and `company-client` and `Fix_Lib` for the sent-submodule routes
    (`shared_namespace.install_client_and_fixlib`), are installed from their paths."""
    root = tmp_path_factory.mktemp("wlib")
    venv = installed_dists.make_venv(root / "venv")
    shared_namespace.install_client_and_fixlib(venv, root / "src", shared_namespace.CLIENT_FILES)
    installed_dists.install(
        venv, str(installed_dists.write_library(root / "src", "wlib", "wlib", _WLIB))
    )
    return venv


def _helper_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    venv: installed_dists.Venv,
    code: _HelperCode,
) -> installed_dists.Project:
    """A new project (`installed_dists.make_project_in`) run by `venv`, of `code`."""
    project = installed_dists.make_project_in(
        tmp_path,
        venv,
        _PIPELINE.format(imports=code.imports, expression=code.expression, sentinel=_SENTINEL),
    )
    shared_namespace.write_files(project.root, code.files)
    if code.extra_files:
        shared_namespace.write_files(
            shared_namespace.pythonpath_entry(tmp_path, monkeypatch), code.extra_files
        )
    return project


def _helper_written(project: installed_dists.Project) -> str | None:
    """What the stage wrote to `installed_dists.OUTPUT`, None where it wrote nothing."""
    output = project.root / installed_dists.OUTPUT
    return output.read_text() if output.exists() else None


def _helper_plain_run(project: installed_dists.Project, code: _HelperCode) -> str:
    """What the venv's plain `python`, run in the project's root, which is on its path, prints of
    `code`'s imports and expression; the test fails unless it exits 0."""
    ran = helpers.run_cli(
        project.root,
        project.home,
        str(project.venv.python),
        "-c",
        f"{code.imports}\nprint({code.expression})",
    )
    assert ran.returncode == 0, (
        f"a plain run of the code must succeed:\n{installed_dists.shown(ran)}"
    )
    return ran.stdout.strip()


def _helper_assert_runs_as_python(
    project: installed_dists.Project, code: _HelperCode, command: tuple[str, ...]
) -> None:
    """`pivot <command> --json` exits 0 and runs `installed_dists.STAGE` once, which writes what a
    plain run of `code` prints (`_helper_plain_run`), and both are `_CALLED`."""
    ran = installed_dists.run_pivot(project, *command, "--json")
    statuses = [
        event["status"]
        for event in installed_dists.stage_complete_events(ran)
        if event["stage"] == installed_dists.STAGE
    ]
    found = (ran.returncode, statuses, _helper_written(project), _helper_plain_run(project, code))

    assert found == (0, ["ran"], _CALLED, _CALLED), (
        f"`pivot {shlex.join(command)}` must run {installed_dists.STAGE} once and write what plain "
        + f"Python prints, {_CALLED} (exit, statuses, written, plain): {found}\n"
        + installed_dists.shown(ran)
    )


def _helper_names(text: str, name: str) -> bool:
    """Whether `text` holds `name` as a whole word: no word character next to it."""
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def _helper_reason(ran: subprocess.CompletedProcess[str], _type_name: str = "") -> str:
    """The reason of the one `stage_complete` event of `installed_dists.STAGE` that `pivot ...
    --json`, run as `ran`, printed; the test fails unless there is one and its stage failed.
    `_type_name` goes unread: it gives the signature of the readers of `_FORMATS`."""
    events = [
        event
        for event in installed_dists.stage_complete_events(ran)
        if event["stage"] == installed_dists.STAGE
    ]
    assert [event["status"] for event in events] == ["failed"], (
        f"{installed_dists.STAGE} must complete once, failed:\n{installed_dists.shown(ran)}"
    )
    return events[0]["reason"]


def _helper_line_of_type(ran: subprocess.CompletedProcess[str], type_name: str) -> str:
    """The one line of a plain `pivot ...` run, `ran`, that names `type_name` as a whole word; the
    test fails unless there is one and the run reports `installed_dists.STAGE` failed once."""
    failed = ran.stdout.count(f"{installed_dists.STAGE} FAILED")
    assert failed == 1, (
        f"{installed_dists.STAGE} must be reported failed once, not {failed} times:\n"
        + installed_dists.shown(ran)
    )
    named = [
        line for line in (ran.stdout + ran.stderr).splitlines() if _helper_names(line, type_name)
    ]
    assert len(named) == 1, (
        f"one line must name {type_name}, not {len(named)}:\n{installed_dists.shown(ran)}"
    )
    return named[0]


# The two output formats of a refusal: the command's flags, and how the diagnostic is read of its
# output, the stage being failed (the reason of its `stage_complete` event, or the one plain line
# that names the refused object's type).
_FORMATS = [
    pytest.param((), _helper_line_of_type, id="plain"),
    pytest.param(("--json",), _helper_reason, id="jsonl"),
]


def _helper_assert_never_ran(
    project: installed_dists.Project, ran: subprocess.CompletedProcess[str], what: str
) -> None:
    """`pivot ...`, run as `ran` (`what` in a failure), exits nonzero, and its stage
    `installed_dists.STAGE` neither entered its body, nor wrote its output, nor has a lock."""
    found = (
        ran.returncode != 0,
        (project.root / _SENTINEL).exists(),
        _helper_written(project),
        installed_dists.lock_path(project, installed_dists.STAGE).exists(),
    )

    assert found == (True, False, None, False), (
        f"`pivot {what}` must fail {installed_dists.STAGE} before its body runs (nonzero exit, "
        + f"body entered, written, lock): {found}\n{installed_dists.shown(ran)}"
    )


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize(
    "code",
    [
        pytest.param(_HelperCode("from wlib import lsquare", "lsquare(3)"), id="by-name"),
        pytest.param(_HelperCode("import wlib", "wlib.lsquare(3)"), id="module"),
        pytest.param(
            _HelperCode("from wlib import lmethod_holder", "lmethod_holder().square(3)"),
            id="library-class",
        ),
        pytest.param(_HelperCode("from wlib import psquare", "psquare(3)"), id="functools-wraps"),
        pytest.param(_HelperCode("import wlib\n\nsq = wlib.lsquare", "sq(3)"), id="rebound"),
        pytest.param(_HelperCode("import wlib", "wlib.runtime()(3)"), id="runtime-in-body"),
        pytest.param(
            _HelperCode("import wlib\n\nsq = wlib.Holder.static_square", "sq(3)"),
            id="dotted-static",
        ),
        pytest.param(
            _HelperCode("from wlib import ReboundHolder", "ReboundHolder.static_square(3)"),
            id="rebound-static-in-body",
        ),
    ],
)
def test_installed_wrapper_calls_match_python(
    wlib_venv: installed_dists.Venv,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    code: _HelperCode,
    command: tuple[str, ...],
) -> None:
    """A stage that calls `wlib`'s wrapped function imported by name (`by-name`), through the
    module (`module`), as a library class's method (`library-class`), behind `functools.wraps`
    (`functools-wraps`), rebound to a project global (`rebound`), made inside the stage's body
    (`runtime-in-body`), as a stable static method bound under a dotted name (`dotted-static`), or
    as a rebound static method called through its class inside the body
    (`rebound-static-in-body`): `pivot repro` and `pivot run -f` run it once and it writes 1009, as
    a plain `python` run of the same code prints. Were an importable wrapper pickled with its own
    reduce, the stage would fail with loky's generic pickling error."""
    project = _helper_project(tmp_path, monkeypatch, wlib_venv, code)

    _helper_assert_runs_as_python(project, code, command)


@pytest.mark.parametrize(("flags", "diagnostic_of"), _FORMATS)
@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize(
    ("code", "binding", "type_name"),
    [
        pytest.param(
            _HelperCode("import wlib\n\nW = wlib.runtime()", "W(3)"),
            "W",
            "FunctionWrapper",
            id="runtime-global",
        ),
        pytest.param(
            _HelperCode("from wlib import RUNTIME_W as renamed_W", "renamed_W(3)"),
            "renamed_W",
            "FunctionWrapper",
            id="import-alias",
        ),
        pytest.param(
            _HelperCode("import wlib\n\nsq = wlib.ReboundHolder.static_square", "sq(3)"),
            "sq",
            "BoundFunctionWrapper",
            id="rebound-static",
        ),
        # Default fingerprinting refuses a lock or a list global before anything is pickled. The
        # lock's own type is named with its module, `_thread.lock`, a name that the line of the
        # unsafe fingerprinting warning, `captures non-scalar variable 'LOCK' (type: lock)`, lacks.
        pytest.param(
            _HelperCode("import threading\n\nLOCK = threading.Lock()", "LOCK.locked()", _UNSAFE),
            "LOCK",
            "_thread.lock",
            id="unsafe-lock-global",
        ),
        pytest.param(
            _HelperCode("import wlib\n\nHELD = [wlib.runtime()]", "HELD[0](3)", _UNSAFE),
            "HELD[0]",
            "FunctionWrapper",
            id="unsafe-wrapper-in-list",
        ),
        pytest.param(
            _HelperCode(
                _SENT_SUBMODULE_IMPORTS,
                "helper.value()",
                {"company/local.py": _LOCAL_RUNTIME},
                _HELPER,
            ),
            "company.local.W",
            "FunctionWrapper",
            id="sent-submodule",
        ),
        pytest.param(
            _HelperCode(
                "import wlib\n\nW = wlib.runtime()\n\n\ndef helper():\n    return W(3)",
                "helper()",
            ),
            "W",
            "FunctionWrapper",
            id="helper-global",
        ),
        pytest.param(
            _HelperCode(
                "import wlib\n\n\ndef helper(fn=wlib.runtime()):\n    return fn(3)", "helper()"
            ),
            "fn",
            "FunctionWrapper",
            id="helper-default",
        ),
        pytest.param(
            _HelperCode(
                "import wlib\n\n\ndef helper(*, fn=wlib.runtime()):\n    return fn(3)", "helper()"
            ),
            "fn",
            "FunctionWrapper",
            id="helper-kwdefault",
        ),
        pytest.param(
            _HelperCode(_CLOSURE.format(imports="import wlib", fn="wlib.runtime()"), "helper()"),
            "fn",
            "FunctionWrapper",
            id="helper-closure",
        ),
        pytest.param(
            _HelperCode(
                "import functools\n\nimport wlib\n\nP = functools.partial(wlib.runtime(), 3)",
                "P()",
            ),
            "P.func",
            "FunctionWrapper",
            id="partial",
        ),
        pytest.param(
            _HelperCode(_CLASS_STATE.format(fn="wlib.runtime()"), "Tools.fn(3)", _UNSAFE),
            "Tools.fn",
            "FunctionWrapper",
            id="class-state",
        ),
        pytest.param(
            _HelperCode(_CLASS_DEFAULT, "Holder.use()", _UNSAFE),
            "Holder.LOCK",
            "_thread.lock",
            id="unsafe-class-default",
        ),
        pytest.param(
            _HelperCode(
                "import wrapt\n\n\n@wrapt.decorator\n"
                + "def add_thousand(wrapped, instance, args, kwargs):\n"
                + "    return wrapped(*args, **kwargs) + 1000\n\n\n"
                + "@add_thousand\ndef wsquare(x):\n    return x * x",
                "wsquare(3)",
            ),
            "wsquare",
            "FunctionWrapper",
            id="project-wrapper",
        ),
    ],
)
def test_unsendable_capture_fails_before_body(
    wlib_venv: installed_dists.Venv,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    code: _HelperCode,
    binding: str,
    type_name: str,
    command: tuple[str, ...],
    flags: tuple[str, ...],
    diagnostic_of: Callable[[subprocess.CompletedProcess[str], str], str],
) -> None:
    """A stage that reads from outside its body an object that the worker cannot import as the
    same object and whose own type cannot be pickled whole: a runtime wrapper as a global
    (`runtime-global`), the library's runtime wrapper imported under another name
    (`import-alias`), a new bound wrapper of a static method (`rebound-static`), a lock read
    directly (`unsafe-lock-global`), a runtime wrapper inside a list global
    (`unsafe-wrapper-in-list`), held by the project's part of a namespace package that only the
    coordinator sends (`sent-submodule`), a helper's global, positional default, keyword-only
    default or closure variable (`helper-*`), a partial's function (`partial`), a by-value class's
    attribute that the subclass probe reads (`class-state`), a lock that a by-value class's static
    method captures as its default, named through the class (`unsafe-class-default`), or a wrapper
    a project module defines (`project-wrapper`). `pivot repro` and `pivot run -f` exit nonzero,
    the stage fails before its body runs, writing nothing and leaving no lock, and its one error
    names the binding `binding`, the object's own type `type_name` and the fix, to make it inside
    the stage's code, in plain output and in the JSONL `stage_complete` reason alike, with no
    traceback and not loky's generic pickling error. Were the wrapper sent as the function it
    wraps, the stage would run and write 9; were the class's lock pickled before its static
    method's default is taken, the stage would fail with loky's generic error."""
    project = _helper_project(tmp_path, monkeypatch, wlib_venv, code)
    what = shlex.join((*command, *flags))

    ran = installed_dists.run_pivot(project, *command, *flags)

    _helper_assert_never_ran(project, ran, what)
    diagnostic = diagnostic_of(ran, type_name)
    shown = installed_dists.shown(ran)
    assert _helper_names(diagnostic, binding), f"the error must name {binding!r}:\n{shown}"
    assert _helper_names(diagnostic, type_name), f"the error must name {type_name}:\n{shown}"
    assert _FIX in diagnostic.lower(), f"the error must give the fix ({_FIX}):\n{shown}"
    assert _TRACEBACK not in ran.stdout + ran.stderr, (
        f"`pivot {what}` printed a traceback:\n{shown}"
    )
    assert "Could not pickle the task" not in ran.stdout + ran.stderr, (
        f"`pivot {what}` must not give loky's generic error:\n{shown}"
    )


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize(
    "code",
    [
        pytest.param(_HelperCode("from wlib import lsquare as sq", "sq(3)"), id="import-alias"),
        pytest.param(
            _HelperCode(
                "from wlib import lsquare\n\n\ndef helper():\n    return lsquare(3)", "helper()"
            ),
            id="helper-global",
        ),
        pytest.param(
            _HelperCode(
                "from wlib import lsquare\n\n\ndef helper(fn=lsquare):\n    return fn(3)",
                "helper()",
            ),
            id="helper-default",
        ),
        pytest.param(
            _HelperCode(
                "from wlib import lsquare\n\n\ndef helper(*, fn=lsquare):\n    return fn(3)",
                "helper()",
            ),
            id="helper-kwdefault",
        ),
        pytest.param(
            _HelperCode(
                _CLOSURE.format(imports="from wlib import lsquare", fn="lsquare"), "helper()"
            ),
            id="helper-closure",
        ),
        pytest.param(
            _HelperCode(
                "import functools\n\nimport wlib\n\nP = functools.partial(wlib.lsquare, 3)", "P()"
            ),
            id="partial",
        ),
        pytest.param(
            _HelperCode(_CLASS_STATE.format(fn="wlib.lsquare"), "Tools.fn(3)", _UNSAFE),
            id="class-state",
        ),
        pytest.param(
            _HelperCode(
                _SENT_SUBMODULE_IMPORTS,
                "helper.value()",
                {"company/local.py": _LOCAL_LSQUARE},
                _HELPER,
            ),
            id="sent-submodule",
        ),
        pytest.param(
            _HelperCode("import wlib\n\nHELD = [wlib.lsquare]", "HELD[0](3)", _UNSAFE),
            id="unsafe-wrapper-in-list",
        ),
    ],
)
def test_wrapper_binding_forms_match_python(
    wlib_venv: installed_dists.Venv,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    code: _HelperCode,
    command: tuple[str, ...],
) -> None:
    """The success twin of each route of `test_unsendable_capture_fails_before_body` that has one,
    holding the importable wrapper `lsquare`: imported under another name (`import-alias`), a
    helper's global, positional default, keyword-only default or closure variable (`helper-*`), a
    partial's function (`partial`), a by-value class's attribute that the subclass probe reads
    (`class-state`), held by the project's part of a namespace package that only the coordinator
    sends (`sent-submodule`), or inside a list global (`unsafe-wrapper-in-list`). `pivot repro` and
    `pivot run -f` run the stage once and it writes 1009, as a plain `python` run of the same code
    prints."""
    project = _helper_project(tmp_path, monkeypatch, wlib_venv, code)

    _helper_assert_runs_as_python(project, code, command)


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize(
    "code",
    [
        pytest.param(
            _HelperCode(
                "import threading\n\nHELD = [threading.Lock()]", "HELD[0].locked()", _UNSAFE
            ),
            id="list-held-lock",
        ),
    ],
)
def test_an_unsendable_value_inside_another_keeps_its_error(
    wlib_venv: installed_dists.Venv,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    code: _HelperCode,
    command: tuple[str, ...],
) -> None:
    """A stage that reads, under unsafe fingerprinting, a list global that holds a lock, an object
    without function metadata reached only inside another value: `pivot repro --json` and `pivot
    run -f --json` exit nonzero, the stage fails before its body runs, writing nothing, and its
    reason is loky's generic `Could not pickle the task to send it to the workers.`, not the error
    that names a binding and the fix."""
    project = _helper_project(tmp_path, monkeypatch, wlib_venv, code)
    what = shlex.join((*command, "--json"))

    ran = installed_dists.run_pivot(project, *command, "--json")

    _helper_assert_never_ran(project, ran, what)
    reason = _helper_reason(ran)
    assert reason == _GENERIC, (
        "the reason must be loky's generic error alone, not the error that gives the fix:\n"
        + installed_dists.shown(ran)
    )


@pytest.mark.parametrize("command", _COMMANDS)
def test_a_helper_that_imports_a_module_whose_function_reads_a_lock_runs_as_python(
    wlib_venv: installed_dists.Venv,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
) -> None:
    """A stage that calls, through a helper in a `PYTHONPATH` entry that imports `company.local`
    itself, the function of the project's part of a namespace package that reads, under unsafe
    fingerprinting, a lock its module holds above it: the coordinator's trial pickle of the module
    fails with pickle's own error, not with the refusal that only an object advertising a
    function's name gets there, so it does not send the module, and the worker's helper loads it
    from its file. `pivot repro` and `pivot run -f` run the stage once and it writes 1009, as a
    plain `python` run of the same code prints. Were the trial to count the lock its function reads
    as refused, the stage's own pickle would carry the module whole and refuse the stage before its
    body ran."""
    code = _HelperCode(
        _SENT_SUBMODULE_IMPORTS,
        "helper.value()",
        {"company/local.py": _LOCAL_LOCKED, **_UNSAFE},
        _HELPER_IMPORTING_LOCAL,
    )
    project = _helper_project(tmp_path, monkeypatch, wlib_venv, code)

    _helper_assert_runs_as_python(project, code, command)


@pytest.mark.parametrize("command", _COMMANDS)
def test_a_capture_with_only_reduce_fallback_runs_as_python(
    wlib_venv: installed_dists.Venv,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
) -> None:
    """A missing __reduce_ex__ must retain pickle's working __reduce__ fallback."""
    code = _HelperCode(
        """\
class Value:
    def __getattribute__(self, name):
        if name == "__reduce_ex__":
            raise AttributeError(name)
        return object.__getattribute__(self, name)

    def __reduce__(self):
        return type(self), ()

    def __call__(self, x):
        return x * x + 1000


VALUE = Value()
""",
        "VALUE(3)",
        _UNSAFE,
    )
    project = _helper_project(tmp_path, monkeypatch, wlib_venv, code)
    plain = helpers.run_cli(
        project.root,
        project.home,
        str(project.venv.python),
        "-c",
        "import pickle, pipeline; print(pickle.loads(pickle.dumps(pipeline.VALUE))(3))",
    )
    assert (plain.returncode, plain.stdout.strip()) == (0, _CALLED), (
        f"standard pickle must send this value with __reduce__:\n{installed_dists.shown(plain)}"
    )

    _helper_assert_runs_as_python(project, code, command)


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize(
    "reduction",
    [
        pytest.param("(int,)", id="short-tuple"),
        pytest.param("(int, [])", id="non-tuple-arguments"),
        pytest.param("NotImplemented", id="not-implemented"),
        pytest.param("'MISSING'", id="missing-global"),
    ],
)
def test_a_bad_own_reduction_names_the_directly_captured_value(
    wlib_venv: installed_dists.Venv,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
    reduction: str,
) -> None:
    """A directly read value whose reduction cannot pickle needs the contextual refusal."""
    code = _HelperCode(
        f"""\
class Value:
    def __reduce_ex__(self, protocol):
        return {reduction}

    def __call__(self, x):
        return x * x + 1000


VALUE = Value()
""",
        "VALUE(3)",
        _UNSAFE,
    )
    project = _helper_project(tmp_path, monkeypatch, wlib_venv, code)

    ran = installed_dists.run_pivot(project, *command, "--json")

    _helper_assert_never_ran(project, ran, shlex.join((*command, "--json")))
    reason = _helper_reason(ran)
    assert _helper_names(reason, "VALUE") and _helper_names(reason, "Value"), (
        f"the refusal must name VALUE and its own type:\n{installed_dists.shown(ran)}"
    )
    assert _FIX in reason.lower(), f"the refusal must give the inside-stage repair: {reason}"


_SHARED_CAPTURE = """\
import threading

LOCK = threading.Lock()
BOX = [LOCK]


def helper():
    return LOCK.locked()
"""


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize(
    ("code", "bindings"),
    [
        pytest.param(
            _HelperCode(_SHARED_CAPTURE, "(BOX[0].locked(), helper())", _UNSAFE),
            ("LOCK", "BOX[0]"),
            id="container-before-helper",
        ),
        pytest.param(
            _HelperCode(_SHARED_CAPTURE, "(helper(), BOX[0].locked())", _UNSAFE),
            ("LOCK", "BOX[0]"),
            id="helper-before-container",
        ),
        pytest.param(
            _HelperCode(
                """\
import threading

LOCK = threading.Lock()


class Outer:
    A = LOCK

    class Inner:
        @staticmethod
        def use(lock=LOCK):
            return lock.locked()
""",
                "Outer.Inner.use()",
                _UNSAFE,
            ),
            ("Outer.A", "LOCK", "'lock'"),
            id="outer-value-before-nested-method",
        ),
    ],
)
def test_direct_reads_ignore_capture_order(
    wlib_venv: installed_dists.Venv,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
    code: _HelperCode,
    bindings: tuple[str, ...],
) -> None:
    """A helper's direct read or nested method default must not depend on traversal order."""
    project = _helper_project(tmp_path, monkeypatch, wlib_venv, code)

    ran = installed_dists.run_pivot(project, *command, "--json")

    _helper_assert_never_ran(project, ran, shlex.join((*command, "--json")))
    reason = _helper_reason(ran)
    assert any(_helper_names(reason, binding) for binding in bindings), (
        f"the refusal must name a binding of the directly read lock:\n{installed_dists.shown(ran)}"
    )
    assert _helper_names(reason, "_thread.lock"), f"the refusal must name the own type: {reason}"
    assert _FIX in reason.lower(), f"the refusal must give the inside-stage repair: {reason}"


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize(
    "protocol",
    [
        pytest.param("-1", id="negative-one"),
        pytest.param("-2", id="negative-two"),
        pytest.param("pickle.HIGHEST_PROTOCOL", id="explicit-highest-control"),
    ],
)
def test_a_stage_using_lokys_negative_protocol_keeps_the_highest_protocol(
    wlib_venv: installed_dists.Venv,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
    protocol: str,
) -> None:
    """Negative protocol aliases must reach a stage's reducer as the highest protocol."""
    code = _HelperCode(
        """\
import pickle
from loky.backend import reduction


class Value:
    def __reduce_ex__(self, protocol):
        if protocol < pickle.HIGHEST_PROTOCOL:
            raise ValueError("highest protocol required")
        return int, (1009,)
""",
        f"pickle.loads(reduction.dumps(Value(), protocol={protocol}))",
    )
    project = _helper_project(tmp_path, monkeypatch, wlib_venv, code)
    assert _helper_plain_run(project, code) == _CALLED, (
        "plain loky must normalize the protocol before invoking the reducer"
    )

    _helper_assert_runs_as_python(project, code, command)
