from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
from typing import TYPE_CHECKING, cast

import pytest

from pivot.executor import core as executor_core
from tests import helpers, installed_dists
from tests.integration import test_state_dir_exit_flush as watch_helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from tests import conftest

pytestmark = pytest.mark.usefixtures("fact_check")

_STAGE = "test/use"
_EXTENSION = f"copy{importlib.machinery.EXTENSION_SUFFIXES[0]}"

_YAML_OUTPUT = """\
from typing import Annotated
from pivot import Pipeline, loaders, stage

@stage
def use() -> Annotated[dict[str, str], loaders.YAML()]:
    return {"result": "ran"}

with Pipeline("test") as pipeline:
    use()
"""
_YAML_INPUT = """\
from pivot import Pipeline, stage

@stage
def use(value: dict[str, str]) -> str:
    return value["result"]

with Pipeline("test") as pipeline:
    use(pipeline.input("input.yaml"))
"""
_MYLIB = """\
import mylib
from pivot import Pipeline, stage

@stage
def use() -> str:
    return mylib.VALUE

with Pipeline("test") as pipeline:
    use()
"""
_STARTUP = """\
import wi_startup
from pivot import Pipeline, stage

@stage
def use() -> str:
    return wi_startup.origin()

with Pipeline("test") as pipeline:
    use()
"""


def _helper_use() -> str:
    return "ran"


def _description(name: str) -> str:
    spec = importlib.util.find_spec(name)
    assert spec is not None, name
    if spec.has_location:
        assert spec.origin is not None
        return os.path.realpath(spec.origin)
    assert spec.submodule_search_locations is not None, name
    return "a namespace package in " + ", ".join(
        sorted(os.path.realpath(entry) for entry in spec.submodule_search_locations)
    )


def _items(entries: Sequence[tuple[str, str]]) -> list[str]:
    return [
        f"{shown} would replace module '{name}' ({_description(name)})"
        for shown, name in sorted(entries)
    ]


def _project(
    tmp_path: pathlib.Path, files: Mapping[str, str], pipeline: str | None = None
) -> tuple[pathlib.Path, pathlib.Path]:
    root, home = helpers.git_project(tmp_path)
    if pipeline is None:
        helpers.create_pipeline_py([_helper_use], path=root, names={"_helper_use": "use"})
    else:
        (root / "pipeline.py").write_text(pipeline)
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root, home


def _assert_process_refused(
    root: pathlib.Path,
    proc: subprocess.CompletedProcess[str],
    items: Sequence[str],
    *,
    extension: str = "txt",
) -> None:
    stderr = " ".join(proc.stderr.split())
    errors = [line for line in proc.stderr.splitlines() if line.startswith("Error: ")]
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert len(errors) == 1, proc.stderr
    error = " ".join(errors[0].split())
    assert stderr.count(" would replace module ") == len(items), stderr
    assert [stderr.count(item) for item in items] == [1] * len(items), stderr
    assert error.count(" would replace module ") == len(items), error
    assert [error.count(item) for item in items] == [1] * len(items), error
    assert error.count("Rename each of these files or folders.") == 1, error
    assert "child process" in error.lower(), error
    assert "working directory" in error.lower(), error
    assert "project folder" in error.lower(), error
    assert "could not" not in error.lower(), error
    assert "Traceback (most recent call last)" not in proc.stderr, proc.stderr
    assert _STAGE not in proc.stdout, proc.stdout
    assert not (root / "data" / "test" / f"use.{extension}").exists(), proc.stdout


def _assert_refused(
    root: pathlib.Path,
    home: pathlib.Path,
    entries: Sequence[tuple[str, str]],
    *,
    cwd: pathlib.Path | None = None,
    extension: str = "txt",
) -> None:
    items = _items(entries)
    for args in (("repro",), ("run", _STAGE)):
        proc = helpers.run_pivot(cwd or root, home, *args)
        _assert_process_refused(root, proc, items, extension=extension)


def _run_both(
    root: pathlib.Path,
    home: pathlib.Path,
    *,
    cwd: pathlib.Path | None = None,
    env: Mapping[str, str | None] | None = None,
    prefix: Sequence[str] = (helpers.PIVOT,),
) -> list[str]:
    output = root / "data" / "test" / "use.txt"
    texts = list[str]()
    for args in (("repro",), ("run", _STAGE, "--force")):
        output.unlink(missing_ok=True)
        proc = helpers.run_cli(cwd or root, home, *prefix, *args, extra_env=env)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert " would replace module " not in proc.stderr, proc.stderr
        texts.append(output.read_text())
    return texts


@pytest.mark.parametrize(
    ("files", "entries"),
    [
        pytest.param({"yaml/__init__.py": ""}, [("yaml/", "yaml")], id="row-1"),
        pytest.param({"random.py": ""}, [("random.py", "random")], id="row-2"),
        pytest.param({"copy.py": ""}, [("copy.py", "copy")], id="row-3"),
        pytest.param(
            {"yaml/__init__.py": "", "random.py": ""},
            [("random.py", "random"), ("yaml/", "yaml")],
            id="row-8",
        ),
        pytest.param({"random.pyc": "any bytes"}, [("random.pyc", "random")], id="row-9-pyc"),
        pytest.param({_EXTENSION: "any bytes"}, [(_EXTENSION, "copy")], id="row-9-extension"),
        pytest.param({"pivot/__init__.py": ""}, [("pivot/", "pivot")], id="row-10"),
        pytest.param({"ruamel/__init__.py": ""}, [("ruamel/", "ruamel")], id="row-11"),
        pytest.param({"click/__init__.py": ""}, [("click/", "click")], id="row-12"),
    ],
)
def test_a_child_dependency_is_refused(
    tmp_path: pathlib.Path, files: Mapping[str, str], entries: list[tuple[str, str]]
) -> None:
    """Rows 1-3, 8-12: each child dependency is named once before any stage runs."""
    root, home = _project(tmp_path, files)
    _assert_refused(root, home, entries)


@pytest.mark.parametrize(
    ("files", "entries"),
    [
        pytest.param({"calendar.py": ""}, [("calendar.py", "calendar")], id="row-4"),
        pytest.param({"pandas/__init__.py": ""}, [("pandas/", "pandas")], id="row-7"),
    ],
)
def test_yaml_output_adds_its_save_imports(
    tmp_path: pathlib.Path, files: Mapping[str, str], entries: list[tuple[str, str]]
) -> None:
    """Rows 4 and 7: a YAML output adds pandas and its calendar import to the refusal."""
    root, home = _project(tmp_path, files, _YAML_OUTPUT)
    _assert_refused(root, home, entries, extension="yaml")


@pytest.mark.parametrize(
    ("files", "pipeline"),
    [
        pytest.param({"calendar.py": ""}, None, id="row-5"),
        pytest.param(
            {"calendar.py": "", "data/raw/input.yaml": "result: ran\n"},
            _YAML_INPUT,
            id="row-6",
        ),
        pytest.param({"yaml/data.txt": "data"}, None, id="row-17"),
        pytest.param({"time.py": ""}, None, id="row-18"),
        pytest.param({"mylib/__init__.py": 'VALUE = "ran"\n'}, _MYLIB, id="row-19"),
        pytest.param({"src/yaml/__init__.py": ""}, None, id="row-20"),
        pytest.param({"html/__init__.py": "", "colorsys.py": ""}, None, id="row-22"),
    ],
)
def test_a_project_that_hides_no_child_import_runs(
    tmp_path: pathlib.Path, files: Mapping[str, str], pipeline: str | None
) -> None:
    """Rows 5, 6, 17-20 and 22: unused directions and non-child names do not prevent a run."""
    root, home = _project(tmp_path, files, pipeline)
    assert _run_both(root, home) == ["ran", "ran"]


@pytest.mark.parametrize(
    "command", [pytest.param(("repro",), id="repro"), pytest.param(("run", _STAGE), id="run")]
)
def test_a_dry_run_beside_an_unused_calendar_predicts_its_run(
    tmp_path: pathlib.Path, command: tuple[str, ...]
) -> None:
    """Row 5's dry runs: the root calendar.py that row 5's run never imports leaves each dry run
    to predict that run, the stage run with the key that run reports."""
    root, home = _project(tmp_path, {"calendar.py": ""})

    predicted = helpers.run_pivot(root, home, *command, "--dry-run", "--json")
    ran = helpers.run_pivot(root, home, *command, "--json")

    assert predicted.returncode == 0, predicted.stdout + predicted.stderr
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert (root / "data" / "test" / "use.txt").read_text() == "ran"
    rows = json.loads(predicted.stdout)["stages"]
    assert list(rows) == [_STAGE], predicted.stdout
    assert (rows[_STAGE]["outcome"], rows[_STAGE]["run_key"]) == (
        "run",
        helpers.run_keys(ran.stdout)[_STAGE],
    ), predicted.stdout


@pytest.mark.parametrize(
    "files",
    [
        pytest.param({"calendar.py": ""}, id="with-calendar"),
        pytest.param({}, id="without-calendar"),
    ],
)
def test_a_broken_optional_worker_import_runs_as_the_worker_does(
    tmp_path: pathlib.Path, files: Mapping[str, str]
) -> None:
    """Row 52: installed CLI regression with broken optional joblib and its no-calendar control."""
    root, home = _project(tmp_path, files)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "joblib.py").write_text('raise ImportError("this joblib cannot be imported")\n')
    assert _run_both(root, home, env={"PYTHONPATH": str(outside)}) == ["ran", "ran"]


def _assert_both_commands(
    root: pathlib.Path, home: pathlib.Path, outside: pathlib.Path, refused: Sequence[str]
) -> None:
    """Repro and a forced run with `outside` on PYTHONPATH. With no `refused` name, each exits 0
    and writes the stage's Text output. Otherwise each exits 1 before any child starts, with the
    one error that names, for each name, the root's `<name>.py` and the outside `<name>.py` that
    a clean import finds, not the module this test process would import."""
    env = {"PYTHONPATH": str(outside)}
    if not refused:
        assert _run_both(root, home, env=env) == ["ran", "ran"]
        return
    items = [
        f"{name}.py would replace module '{name}' ({os.path.realpath(outside / f'{name}.py')})"
        for name in sorted(refused)
    ]
    for args in (("repro",), ("run", _STAGE, "--force")):
        _assert_process_refused(root, helpers.run_pivot(root, home, *args, extra_env=env), items)


@pytest.mark.parametrize(
    ("files", "refused"),
    [
        pytest.param({}, (), id="row-57-no-candidate"),
        pytest.param({"calendar.py": ""}, (), id="row-57-unused-calendar"),
        pytest.param({"numpy.py": ""}, ("numpy",), id="row-57-root-numpy"),
    ],
)
def test_a_failed_clean_optional_import_keeps_the_project_winner(
    tmp_path: pathlib.Path, files: Mapping[str, str], refused: Sequence[str]
) -> None:
    """Row 57: with an outside numpy.py and joblib.py that each raise ImportError, the root's
    empty numpy.py stays numpy's winner when its clean load fails. With no candidate, or only an
    unused calendar.py, both commands run."""
    root, home = _project(tmp_path, files)
    outside = tmp_path / "outside"
    outside.mkdir()
    for name in ("numpy", "joblib"):
        (outside / f"{name}.py").write_text(f'raise ImportError("{name} cannot be imported")\n')
    _assert_both_commands(root, home, outside, refused)


# Appended to a copy of this interpreter's argparse, which keeps argparse's real API for the
# children's launchers: the copy uses calendar only when that import succeeds.
_CAUGHT_CALENDAR_IMPORT = """
try:
    import calendar
except ImportError:
    pass
else:
    calendar.day_abbr
"""


@pytest.mark.parametrize(
    ("files", "refused"),
    [
        pytest.param({}, (), id="row-58-no-candidate"),
        pytest.param({"calendar.py": ""}, ("calendar",), id="row-58-root-calendar"),
    ],
)
def test_a_startup_import_that_catches_a_failed_clean_load_keeps_the_project_winner(
    tmp_path: pathlib.Path, files: Mapping[str, str], refused: Sequence[str]
) -> None:
    """Row 58: PYTHONPATH holds a copy of this interpreter's argparse that catches the error of
    its calendar import, and a calendar.py, numpy.py and joblib.py that each raise ImportError.
    A child's start imports that argparse, whose import selects the root's calendar.py; the
    failed load of the outside calendar.py keeps that winner. Without the root's calendar.py,
    the console-script coordinator and its children start beside these files and both commands
    run."""
    root, home = _project(tmp_path, files)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "argparse.py").write_text(
        pathlib.Path(_description("argparse")).read_text() + _CAUGHT_CALENDAR_IMPORT
    )
    for name in ("calendar", "numpy", "joblib"):
        (outside / f"{name}.py").write_text(f'raise ImportError("{name} cannot be imported")\n')
    _assert_both_commands(root, home, outside, refused)


@pytest.mark.parametrize(
    ("file", "shown"),
    [
        pytest.param("sub/random.py", "sub/random.py", id="row-14"),
        pytest.param("random.py", "random.py", id="row-15"),
    ],
)
def test_random_on_either_child_path_is_refused(
    tmp_path: pathlib.Path, file: str, shown: str
) -> None:
    """Rows 14 and 15: cwd start imports and root worker imports are checked separately."""
    root, home = _project(tmp_path, {file: ""})
    sub = root / "sub"
    sub.mkdir(exist_ok=True)
    _assert_refused(root, home, [(shown, "random")], cwd=sub)


def test_a_cwd_module_absent_from_the_worker_path_runs(tmp_path: pathlib.Path) -> None:
    """Row 16: sub/csv.py cannot hide csv imported only after the worker path is installed."""
    root, home = _project(tmp_path, {"sub/csv.py": ""})
    assert _run_both(root, home, cwd=root / "sub") == ["ran", "ran"]


def test_an_import_held_at_interpreter_start_runs(tmp_path: pathlib.Path) -> None:
    """Row 21: sitecustomize's wi_startup stays held instead of the project's namesake."""
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text("import wi_startup\n")
    module = "def origin() -> str:\n    return __file__\n"
    (startup / "wi_startup.py").write_text(module)
    root, home = _project(tmp_path, {"wi_startup.py": module}, _STARTUP)
    env = {"PYTHONPATH": os.pathsep.join([str(startup), os.environ.get("PYTHONPATH", "")])}
    assert _run_both(root, home, env=env) == [os.path.realpath(startup / "wi_startup.py")] * 2


_ALL_LOADERS = """\
import importlib.machinery
import json
import os
import pathlib
import sys
import tempfile
from typing import Annotated, TypedDict
import matplotlib.figure
from pivot import Pipeline, loaders, stage

@stage
def csv(value: object) -> Annotated[object, loaders.CSV()]:
    return value

@stage
def json_value(value: object) -> Annotated[object, loaders.JSON()]:
    return value

@stage
def yaml_value(value: object) -> Annotated[object, loaders.YAML()]:
    return value

@stage
def text(value: str) -> str:
    return value

@stage
def jsonl(value: object) -> Annotated[object, loaders.JSONL()]:
    return value

@stage
def frame(value: object) -> Annotated[object, loaders.DataFrameJSONL()]:
    return value

@stage
def pickle_value(value: object) -> Annotated[object, loaders.Pickle()]:
    return value

@stage
def path(value: pathlib.Path) -> pathlib.Path:
    with tempfile.NamedTemporaryFile(delete=False) as result:
        result.write(value.read_bytes())
    return pathlib.Path(result.name)

class FigureResult(TypedDict):
    image: Annotated[matplotlib.figure.Figure, loaders.MatplotlibFigure()]
    ready: str

@stage
def figure() -> FigureResult:
    return {"image": matplotlib.figure.Figure(), "ready": "ready"}

@stage
def held(a: object, b: object, c: object, d: object, e: object,
         f: object, g: object, h: object, i: object) -> str:
    modules = {}
    for name, module in list(sys.modules.items()):
        if "." in name or name in ("__main__", "__mp_main__"):
            continue
        spec = getattr(module, "__spec__", None)
        if getattr(spec, "origin", None) in ("built-in", "frozen"):
            continue
        file = getattr(module, "__file__", None)
        places = [file] if isinstance(file, str) else list(getattr(module, "__path__", ()) or ())
        if places:
            modules[name] = [os.path.realpath(place) for place in places]
    return json.dumps({"modules": modules, "path": sys.path})

with Pipeline("test") as pipeline:
    a = csv(pipeline.input("rows.csv"))
    b = json_value(pipeline.input("value.json"))
    c = yaml_value(pipeline.input("value.yaml"))
    d = text(pipeline.input("value.txt"))
    e = jsonl(pipeline.input("records.jsonl", format=loaders.JSONL()))
    f = frame(pipeline.input("rows.jsonl"))
    g = pickle_value(pipeline.input("value.pkl"))
    h = path(pipeline.input("value.dat", format=loaders.PathOnly()))
    i = figure()
    held(a, b, c, d, e, f, g, h, i.ready)
"""

_PROBE_WORKER = """\
import json
import os
import pathlib
import sys
from pivot import discovery, loaded_source, registry, view_finder
from pivot.executor import admission, core
root = pathlib.Path(sys.argv[1])
pipeline = discovery.discover_pipeline(project_root=root)
assert pipeline is not None
path = json.loads(sys.argv[2])
path = [entry for entry in path if os.path.realpath(entry) != os.path.realpath(root)]
context = admission._ProbeContext(
    main={},
    worker_path=loaded_source.worker_path(),
    argv=tuple(sys.argv),
    flags=tuple(admission._launcher_flags()),
    candidates=(),
    changes=view_finder.OverlayRecords({}, (), None),
)
children, reason = admission._probe_children(
    {"worker": core.CHILD_MODULES["worker"]},
    path,
    registry.loader_modules(pipeline),
    {"worker": dict(os.environ)},
    context,
)
assert reason is None, reason
names = children["worker"]
print(json.dumps(sorted(names.start.keys() | names.other.keys())))
"""


def test_the_worker_probe_covers_every_builtin_loader(tmp_path: pathlib.Path) -> None:
    """Row 23: one worker runs every built-in loader; its non-startup library names are probed."""
    root, home = _project(
        tmp_path,
        {
            "data/raw/rows.csv": "n\n1\n",
            "data/raw/value.json": '{"n": 1}',
            "data/raw/value.yaml": "n: 1\n",
            "data/raw/value.txt": "ran",
            "data/raw/records.jsonl": '{"n": 1}\n',
            "data/raw/rows.jsonl": '{"n": 1}\n',
            "data/raw/value.dat": "ran",
        },
        _ALL_LOADERS,
    )
    # A protocol-zero pickle of a plain integer needs no imports when read.
    (root / "data" / "raw" / "value.pkl").write_bytes(b"I1\n.")
    (root / ".pivot/config.yaml").write_text("core:\n  max_workers: 1\n")
    for args in (("repro",), ("run", "test/held", "--force")):
        proc = helpers.run_pivot(root, home, *args)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        report = cast("dict[str, object]", json.loads((root / "data/test/held.txt").read_text()))
        modules = cast("dict[str, list[str]]", report["modules"])
        assert {"numpy", "yaml"} <= modules.keys(), modules
        baseline = helpers.run_cli(
            root,
            home,
            sys.executable,
            "-P",
            "-c",
            "import sys; names = list(sys.modules); import json; print(json.dumps(names))",
        )
        assert baseline.returncode == 0, baseline.stderr
        held = set(cast("list[str]", json.loads(baseline.stdout)))
        measured = helpers.run_cli(
            root,
            home,
            sys.executable,
            "-P",
            "-c",
            _PROBE_WORKER,
            str(root),
            json.dumps(report["path"]),
        )
        assert measured.returncode == 0, measured.stdout + measured.stderr
        names = set(cast("list[str]", json.loads(measured.stdout)))
        library_names = {
            name
            for name, paths in modules.items()
            if name not in held
            and not all(pathlib.Path(path).is_relative_to(root) for path in paths)
        }
        assert library_names - names == set(), sorted(library_names - names)


def test_renaming_the_refused_package_lets_both_commands_run(tmp_path: pathlib.Path) -> None:
    """Row 24: renaming yaml/ as the error advises makes repro and run succeed."""
    root, home = _project(tmp_path, {"yaml/__init__.py": ""})
    (root / "yaml").rename(root / "yaml_tools")
    assert _run_both(root, home) == ["ran", "ran"]


def test_list_starts_no_child_for_a_refused_project(tmp_path: pathlib.Path) -> None:
    """Row 25: list accepts yaml/ without starting children or running the stage."""
    root, home = _project(tmp_path, {"yaml/__init__.py": ""})
    proc = helpers.run_pivot(root, home, "list")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _STAGE in proc.stdout, proc.stdout
    assert proc.stderr.count(" would replace module ") == 0, proc.stderr
    assert not (root / "data/test/use.txt").exists(), proc.stdout


def test_an_up_to_date_run_starts_no_pool(tmp_path: pathlib.Path) -> None:
    """Row 26: adding yaml/ after a successful run does not refuse up-to-date stages."""
    root, home = _project(tmp_path, {})
    assert _run_both(root, home) == ["ran", "ran"]
    output = root / "data/test/use.txt"
    before = output.stat().st_mtime_ns
    (root / "yaml").mkdir()
    (root / "yaml/__init__.py").write_text("")
    for args in (("repro",), ("run", _STAGE)):
        proc = helpers.run_pivot(root, home, *args)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert output.read_text() == "ran"
        assert output.stat().st_mtime_ns == before
        assert proc.stderr.count(" would replace module ") == 0, proc.stderr


def _output_is(output: pathlib.Path, expected: str) -> bool:
    try:
        return output.read_text() == expected
    except FileNotFoundError:
        return False


def test_watch_survives_a_refusal_and_runs_after_the_rename(tmp_path: pathlib.Path) -> None:
    """Row 27: reload warns once without traceback, fails that run, then runs after a fix."""
    root, home = _project(tmp_path, {})
    pipeline = root / "pipeline.py"
    original = pipeline.read_text()
    output = root / "data/test/use.txt"
    log = tmp_path / "watch.log"
    with log.open("wb") as stream:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--debounce", "100"],
            cwd=root,
            env=helpers.cli_env(home),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    try:
        watch_helpers._wait_for(proc, log, lambda: _output_is(output, "ran"), "startup run")
        offset = log.stat().st_size
        helpers.publish_file(root / "random.py", "", staging=tmp_path)
        helpers.publish_file(pipeline, original.replace('"ran"', '"second"'), staging=tmp_path)
        item = _items([("random.py", "random")])[0]
        watch_helpers._wait_for(
            proc,
            log,
            lambda: " ".join(log.read_text()[offset:].split()).count(item) >= 2,
            "reload warning and run refusal",
        )
        refused = " ".join(log.read_text()[offset:].split())
        # One warning from restart and one error from the following run's start.
        assert refused.count(item) == 2, refused
        assert refused.count("Rename each of these files or folders.") == 2, refused
        assert "child process" in refused.lower(), refused
        assert "working directory" in refused.lower(), refused
        assert "project folder" in refused.lower(), refused
        assert "could not" not in refused.lower(), refused
        assert refused.count(" would replace module ") == 2, refused
        assert "Traceback (most recent call last)" not in refused, refused
        assert not _output_is(output, "second"), refused
        assert proc.poll() is None, refused
        (root / "random.py").rename(root / "random_tools.py")
        helpers.publish_file(pipeline, original.replace('"ran"', '"third"'), staging=tmp_path)
        watch_helpers._wait_for(proc, log, lambda: _output_is(output, "third"), "fixed run")
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0, log.read_text()
    assert output.read_text() == "third"


# Aliases: a root name that is a link to the very library module a child imports.


def _helper_link_pyyaml(root: pathlib.Path) -> None:
    """Make the root's `yaml/` a link to the installed PyYAML package."""
    (root / "yaml").symlink_to(os.path.dirname(_description("yaml")), target_is_directory=True)


def _helper_link_stdlib_copy(root: pathlib.Path) -> None:
    """Make the root's `copy.py` a link to the standard library's `copy.py`."""
    (root / "copy.py").symlink_to(_description("copy"))


@pytest.mark.parametrize(
    "link",
    [
        pytest.param(_helper_link_pyyaml, id="row-P5"),
        pytest.param(_helper_link_stdlib_copy, id="row-P6"),
    ],
)
def test_a_link_to_the_library_module_a_child_imports_runs(
    tmp_path: pathlib.Path, link: Callable[[pathlib.Path], None]
) -> None:
    """Rows P5 and P6: the root's `yaml/`, a link to the installed PyYAML package, or its
    `copy.py`, a link to the standard library's, gives each child the library's own code, so
    both commands of a project with only `Text` outputs run. The first command's children may
    write bytecode beside the link from the same source, which the second command reads."""
    root, home = _project(tmp_path, {})
    link(root)
    assert _run_both(root, home) == ["ran", "ran"]


def test_watch_runs_after_a_link_to_pyyaml_is_added(tmp_path: pathlib.Path) -> None:
    """Row P18: a watch session runs once beside a harmless root colorsys.py, whose check
    probes every child. The root then gains `yaml/`, a link to the installed PyYAML package,
    and the pipeline changes: the reload's check, which probes every child again, allows the
    link, and the run writes the new output with no refusal."""
    root, home = _project(tmp_path, {"colorsys.py": ""})
    pipeline = root / "pipeline.py"
    original = pipeline.read_text()
    output = root / "data/test/use.txt"
    log = tmp_path / "watch.log"
    with log.open("wb") as stream:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--debounce", "100"],
            cwd=root,
            env=helpers.cli_env(home),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    try:
        watch_helpers._wait_for(proc, log, lambda: _output_is(output, "ran"), "startup run")
        offset = log.stat().st_size
        _helper_link_pyyaml(root)
        helpers.publish_file(pipeline, original.replace('"ran"', '"second"'), staging=tmp_path)
        watch_helpers._wait_for(
            proc,
            log,
            lambda: (
                _output_is(output, "second") or " would replace module " in log.read_text()[offset:]
            ),
            "run after the link",
        )
        after = " ".join(log.read_text()[offset:].split())
        assert " would replace module " not in after, after
        assert "Traceback (most recent call last)" not in after, after
        assert _output_is(output, "second"), after
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0, log.read_text()


# Guarded programs run Pivot's command line through `pivot.api.main`. Each spawn manager runs
# such a program again as `__mp_main__`: from where the program was found, with its arguments
# and its interpreter flags.

_RUNNER = """\
import runner_util
from pivot import api

if __name__ == "__main__":
    api.main()
"""
_RUNNER_UTIL = 'import yaml\nVALUE = yaml.safe_load("1")\n'
_HELPER_DRIVER = """\
import local_helper
from pivot import api

if __name__ == "__main__":
    api.main()
"""
_ARGV_DRIVER = """\
import argparse
from pivot import api

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=("repro", "run"))
parser.parse_known_args()

if __name__ == "__main__":
    api.main()
"""
_OPTIMIZED_DRIVER = """\
import sys

if not sys.flags.optimize:
    import html
from pivot import api

if __name__ == "__main__":
    api.main()
"""


def _helper_module_main(root: pathlib.Path, outside: pathlib.Path) -> list[str]:
    return ["-m", "runner"]


def _helper_root_driver(root: pathlib.Path, outside: pathlib.Path) -> list[str]:
    return [str(root / "driver.py")]


def _helper_outside_driver(root: pathlib.Path, outside: pathlib.Path) -> list[str]:
    return [str(outside / "driver.py")]


def _helper_optimized_outside_driver(root: pathlib.Path, outside: pathlib.Path) -> list[str]:
    return ["-O", str(outside / "driver.py")]


@pytest.mark.parametrize(
    ("files", "outside", "command"),
    [
        pytest.param(
            {"runner.py": _RUNNER, "runner_util.py": _RUNNER_UTIL, "calendar.py": "VALUE = 1\n"},
            {},
            _helper_module_main,
            id="row-P2-module-main",
        ),
        pytest.param(
            {
                "driver.py": _HELPER_DRIVER,
                "local_helper.py": "VALUE = 1\n",
                "calendar.py": "VALUE = 1\n",
            },
            {},
            _helper_root_driver,
            id="row-P2-path-main-with-a-root-helper",
        ),
        pytest.param(
            {"calendar.py": "VALUE = 1\n"},
            {"driver.py": _ARGV_DRIVER},
            _helper_outside_driver,
            id="row-P4-main-parses-its-arguments",
        ),
        pytest.param(
            {"html.py": "VALUE = 1\n"},
            {"driver.py": _OPTIMIZED_DRIVER},
            _helper_optimized_outside_driver,
            id="main-inherits-interpreter-flags",
        ),
    ],
)
def test_a_guarded_wrapper_runs_beside_a_harmless_suspect(
    tmp_path: pathlib.Path,
    files: Mapping[str, str],
    outside: Mapping[str, str],
    command: Callable[[pathlib.Path, pathlib.Path], list[str]],
) -> None:
    """Rows P2 and P4: a guarded wrapper of `pivot.api.main`, beside a root module named
    like a library module that its manager does not import, runs both commands. The manager's
    probe runs main as that manager does: found where the coordinator found it, with the
    coordinator's arguments, and with its `-O`, under which the driver skips `import html`."""
    root, home = _project(tmp_path, files)
    driver_dir = tmp_path / "driver"
    driver_dir.mkdir()
    for name, text in outside.items():
        (driver_dir / name).write_text(text)
    assert _run_both(root, home, prefix=(sys.executable, *command(root, driver_dir))) == [
        "ran",
        "ran",
    ]


# The coordinator imports Pivot and PyYAML before `yaml/` exists: `python -m runner` puts the
# root first on the coordinator's own path, so a `yaml/` there from the start would replace
# PyYAML in this process before any check ran. The guard makes `yaml/` once the coordinator is
# warm, so the root holds it when the pool starts, and the refusal is the check's alone.
_COLLIDING_RUNNER = """\
import pathlib

import runner_util
from pivot import api

if __name__ == "__main__":
    package = pathlib.Path(__file__).parent / "yaml"
    package.mkdir()
    (package / "__init__.py").write_text('raise RuntimeError("the project yaml/ was imported")\\n')
    api.main()
"""


def test_a_guarded_module_main_still_refuses_a_root_package_its_manager_imports(
    tmp_path: pathlib.Path,
) -> None:
    """Row P3: run as `python -m runner`, whose root helper imports yaml, with `yaml/` in the
    root when the pool starts. The manager's probe runs `runner` from the root but measures
    PyYAML: one error names `yaml/` and PyYAML, not a failed probe, and no stage runs."""
    root, home = _project(
        tmp_path,
        {
            "runner.py": _COLLIDING_RUNNER,
            "runner_util.py": _RUNNER_UTIL,
            "calendar.py": "VALUE = 1\n",
        },
    )
    items = _items([("yaml/", "yaml")])
    for args in (("repro",), ("run", _STAGE)):
        shutil.rmtree(root / "yaml", ignore_errors=True)
        proc = helpers.run_cli(root, home, sys.executable, "-m", "runner", *args)
        _assert_process_refused(root, proc, items)


# Guarded mains named like a standard-library package, run by module name from the root: the
# root's `venv.py`, and `venv.runner` in the root's `venv/` package with a relative helper. The
# manager runs the root's module as its main, as the coordinator found it, never the standard
# library's `venv`, whose own `__main__` makes a virtual environment in each folder its
# arguments name.
_GUARDED_MAIN = """\
from pivot import api

if __name__ == "__main__":
    api.main()
"""
_PACKAGED_RUNNER = """\
from . import runner_helper
from pivot import api

if __name__ == "__main__":
    api.main()
"""


@pytest.mark.parametrize(
    ("files", "module"),
    [
        pytest.param({"venv.py": _GUARDED_MAIN}, "venv", id="module-venv"),
        pytest.param(
            {
                "venv/__init__.py": "",
                "venv/runner.py": _PACKAGED_RUNNER,
                "venv/runner_helper.py": "VALUE = 1\n",
            },
            "venv.runner",
            id="package-venv",
        ),
    ],
)
def test_a_guarded_main_named_like_a_library_module_runs_both_commands(
    tmp_path: pathlib.Path, files: Mapping[str, str], module: str
) -> None:
    """A guarded wrapper of `pivot.api.main` in the root, run as `python -m venv` or as
    `python -m venv.runner`, which imports its helper relative to the root's `venv/`. The
    manager's probe runs the root's module as main, as the manager does, and that run starts
    nothing: both commands run and write the stage's text, no probe fails, the root's `venv`
    is not refused, and no `repro/` is made in the root."""
    root, home = _project(tmp_path, files)
    assert _run_both(root, home, prefix=(sys.executable, "-m", module)) == ["ran", "ran"]
    assert not (root / "repro").exists(), "the standard library's venv never ran"


# `_COLLIDING_RUNNER` as `venv.runner` in the root's `venv/` package, its helper beside it.
_PACKAGED_COLLIDING_RUNNER = """\
import pathlib

from . import runner_util
from pivot import api

if __name__ == "__main__":
    package = pathlib.Path(__file__).parents[1] / "yaml"
    package.mkdir()
    (package / "__init__.py").write_text('raise RuntimeError("the project yaml/ was imported")\\n')
    api.main()
"""


def test_a_guarded_main_in_a_root_package_named_like_a_library_still_refuses_yaml(
    tmp_path: pathlib.Path,
) -> None:
    """Run as `python -m venv.runner` from the root's `venv/` package, whose relative helper
    imports yaml, with `yaml/` in the root when the pool starts. The manager's probe runs
    `venv.runner` from the root's package but measures PyYAML: one error names `yaml/` and
    PyYAML, neither main's own `venv/` package nor a failed probe, and no stage runs."""
    root, home = _project(
        tmp_path,
        {
            "venv/__init__.py": "",
            "venv/runner.py": _PACKAGED_COLLIDING_RUNNER,
            "venv/runner_util.py": _RUNNER_UTIL,
        },
    )
    items = _items([("yaml/", "yaml")])
    for args in (("repro",), ("run", _STAGE)):
        shutil.rmtree(root / "yaml", ignore_errors=True)
        proc = helpers.run_cli(root, home, sys.executable, "-m", "venv.runner", *args)
        _assert_process_refused(root, proc, items)


# Imports `html` at its top level only under the seed Pivot gives its children when the user
# sets none (`executor.core._ensure_deterministic_environment`).
_HASH_SEED_DRIVER = """\
import os

if os.environ.get("PYTHONHASHSEED") == "0":
    import html

    html.escape
from pivot import api

if __name__ == "__main__":
    api.main()
"""


def _helper_wrapper_project(
    tmp_path: pathlib.Path, driver_text: str
) -> tuple[pathlib.Path, pathlib.Path, str]:
    """A Text pipeline with a root html.py, run by a driver holding `driver_text` outside the
    root: the root, the home and the driver's path."""
    root, home = _project(tmp_path, {"html.py": "VALUE = 1\n"})
    driver = tmp_path / "driver" / "driver.py"
    driver.parent.mkdir()
    driver.write_text(driver_text)
    return root, home, str(driver)


def test_a_wrapper_main_is_probed_with_the_hash_seed_its_manager_inherits(
    tmp_path: pathlib.Path,
) -> None:
    """With no `PYTHONHASHSEED` of the user's, the coordinator skips the driver's
    `import html`, but Pivot gives its children `PYTHONHASHSEED=0`, so the manager's run of the
    driver imports html, and would take the root's html.py. The manager's probe runs main with
    the environment the manager inherits: one error names html.py and the standard library's
    html, not a failed probe, with no child traceback, and no stage runs."""
    root, home, driver = _helper_wrapper_project(tmp_path, _HASH_SEED_DRIVER)
    items = _items([("html.py", "html")])
    for args in (("repro",), ("run", _STAGE)):
        proc = helpers.run_cli(
            root, home, sys.executable, driver, *args, extra_env={"PYTHONHASHSEED": None}
        )
        _assert_process_refused(root, proc, items)


def test_a_wrapper_main_with_the_users_hash_seed_runs(tmp_path: pathlib.Path) -> None:
    """The user's own `PYTHONHASHSEED=1` is kept for the children, so neither
    the coordinator nor the manager imports html, and both commands run beside the root's
    html.py."""
    root, home, driver = _helper_wrapper_project(tmp_path, _HASH_SEED_DRIVER)
    texts = _run_both(root, home, prefix=(sys.executable, driver), env={"PYTHONHASHSEED": "1"})
    assert texts == ["ran", "ran"]


# Imports `html` at its top level only in safe-path mode, and, as it starts Pivot, sets
# `PYTHONSAFEPATH=1` only in the process's C environment: `os.environ` never shows it, but each
# child Pivot starts inherits it.
_PUTENV_SAFE_PATH_DRIVER = """\
import os
import sys

if sys.flags.safe_path:
    import html

    html.escape
from pivot import api

if __name__ == "__main__":
    os.putenv("PYTHONSAFEPATH", "1")
    api.main()
"""


def test_a_wrapper_mains_c_environment_reaches_the_managers_probe(
    tmp_path: pathlib.Path,
) -> None:
    """The coordinator starts outside safe-path mode and skips the driver's
    `import html`; the driver then sets `PYTHONSAFEPATH=1` with `os.putenv` alone. The manager
    inherits it, starts in safe-path mode and its run of the driver imports html, and would take
    the root's html.py. The manager's probe starts in the environment the manager inherits:
    one error names html.py and the standard library's html, not a failed probe, with no child
    traceback, and no stage runs."""
    root, home, driver = _helper_wrapper_project(tmp_path, _PUTENV_SAFE_PATH_DRIVER)
    items = _items([("html.py", "html")])
    for args in (("repro",), ("run", _STAGE)):
        proc = helpers.run_cli(
            root, home, sys.executable, driver, *args, extra_env={"PYTHONSAFEPATH": None}
        )
        _assert_process_refused(root, proc, items)


_FILE_CONTEXT_ALIAS = """\
import pathlib

if pathlib.Path(__file__).with_suffix(".flag").exists():
    import html

    html.escape("<alias>")
"""
_BYTECODE_FLAG_ALIAS = """\
import sys

if sys.dont_write_bytecode:
    import html

    html.escape("<alias>")
"""


def _helper_alias_wrapper_project(
    tmp_path: pathlib.Path, source: str
) -> tuple[pathlib.Path, pathlib.Path, str, dict[str, str | None]]:
    """Make an outside driver import a library helper that the project also holds as a link."""
    root, home = _project(tmp_path, {"html.py": ""})
    library = tmp_path / "site"
    library.mkdir()
    module = library / "probe_dep.py"
    module.write_text(source)
    (root / "probe_dep.py").symlink_to(module)
    driver = tmp_path / "driver" / "driver.py"
    driver.parent.mkdir()
    driver.write_text("import probe_dep\n" + _GUARDED_MAIN)
    env = {
        "PYTHONPATH": str(library),
        "PYTHONSAFEPATH": None,
        "PYTHONDONTWRITEBYTECODE": None,
        "PYTHONPYCACHEPREFIX": None,
    }
    return root, home, str(driver), env


def test_an_alias_file_context_refuses_the_dependency_before_children_start(
    tmp_path: pathlib.Path,
) -> None:
    """A manager's alias reads its project flag and imports html, unlike the library copy."""
    root, home, driver, env = _helper_alias_wrapper_project(tmp_path, _FILE_CONTEXT_ALIAS)
    (root / "probe_dep.flag").touch()
    items = _items([("html.py", "html")])

    for args in (("repro",), ("run", _STAGE, "--force")):
        proc = helpers.run_cli(root, home, sys.executable, driver, *args, extra_env=env)
        _assert_process_refused(root, proc, items)


def test_an_alias_without_the_file_context_that_imports_a_dependency_runs(
    tmp_path: pathlib.Path,
) -> None:
    """Without a flag at either location, the alias leaves html.py unused in both commands."""
    root, home, driver, env = _helper_alias_wrapper_project(tmp_path, _FILE_CONTEXT_ALIAS)

    assert _run_both(root, home, prefix=(sys.executable, driver), env=env) == ["ran", "ran"]


def test_an_alias_observes_the_real_childs_bytecode_write_flag(tmp_path: pathlib.Path) -> None:
    """Readonly checks must not make a working alias observe sys.dont_write_bytecode as True."""
    root, home, driver, env = _helper_alias_wrapper_project(tmp_path, _BYTECODE_FLAG_ALIAS)

    assert _run_both(root, home, prefix=(sys.executable, driver), env=env) == ["ran", "ran"]


_EDITABLE_MAIN_LAYOUT_CHECK = """\
import importlib.machinery
import importlib.util
import pathlib
import sys

source = pathlib.Path(sys.argv[1]).resolve()
assert source not in {pathlib.Path(entry).resolve() for entry in sys.path}
assert importlib.machinery.PathFinder.find_spec("driver_pkg") is None
spec = importlib.util.find_spec("driver_pkg")
assert spec is not None and spec.origin == str(source / "driver_pkg" / "__init__.py")
finders = [
    finder for finder in sys.meta_path
    if getattr(finder, "__module__", "").startswith("__editable___")
]
assert len(finders) == 1, sys.meta_path
assert sys.meta_path.index(finders[0]) > sys.meta_path.index(importlib.machinery.PathFinder)
runner = importlib.util.find_spec("driver_pkg.runner")
assert runner is not None and runner.origin == str(source / "driver_pkg" / "runner.py")
"""


def test_a_guarded_main_from_a_setuptools_editable_mapping_runs(tmp_path: pathlib.Path) -> None:
    """A mapped main outside sys.path remains importable through its installed meta-path finder."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    source = installed_dists.write_setuptools_project(
        tmp_path / "editable",
        "mapped_driver",
        "0.1",
        packages=["driver_pkg"],
        files={"driver_pkg/__init__.py": "", "driver_pkg/runner.py": _GUARDED_MAIN},
    )
    installed_dists.install_directory(venv, source, editable=True)
    installed = sorted(venv.site_packages.glob("__editable__*"))
    assert sorted(path.suffix for path in installed) == [".pth", ".py"], (
        f"setuptools must install a finder and its .pth file: {installed}"
    )
    root, home = _project(tmp_path, {"calendar.py": ""})
    env = {"PYTHONPATH": None, "PYTHONSAFEPATH": None}
    checked = helpers.run_cli(
        root,
        home,
        str(venv.python),
        "-c",
        _EDITABLE_MAIN_LAYOUT_CHECK,
        str(source),
        extra_env=env,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr

    assert _run_both(root, home, prefix=(str(venv.python), "-m", "driver_pkg.runner"), env=env) == [
        "ran",
        "ran",
    ]


def test_a_plain_module_alias_with_six_moves_runs_both_commands(tmp_path: pathlib.Path) -> None:
    """A six.py alias may supply six.moves through six's own importer without a package path."""
    linked = _description("six")
    root, home = _project(tmp_path, {})
    (root / "six.py").symlink_to(linked)
    driver = tmp_path / "driver" / "driver.py"
    driver.parent.mkdir()
    driver.write_text("import six.moves\n" + _GUARDED_MAIN)

    assert _run_both(
        root,
        home,
        prefix=(sys.executable, str(driver)),
        env={"PYTHONPATH": None, "PYTHONSAFEPATH": None},
    ) == ["ran", "ran"]


# Set while discovery runs `pipeline.py`, after the coordinator's own imports, so only the
# children it starts read this path.
_LATE_PYTHONPATH_PIPELINE = """\
import os
from pivot import Pipeline, stage

os.environ["PYTHONPATH"] = os.pathsep.join(
    [{library!r}, os.path.dirname(os.path.abspath(__file__))]
)


@stage
def use() -> str:
    return "ran"


with Pipeline("test") as pipeline:
    use()
"""
# Reports, without importing them, the files an ordinary interpreter selects for each name.
_START_PATH_WINNERS = """\
import importlib.util
import sys

assert not sys.flags.safe_path
assert not sys.flags.ignore_environment
for name, expected in zip(sys.argv[1::2], sys.argv[2::2]):
    spec = importlib.util.find_spec(name)
    assert spec is not None and spec.origin == expected, (name, expected, spec)
print("START_PATH_WINNERS_PASSED")
"""


def test_an_earlier_library_on_the_start_path_imports_a_hidden_root_module(
    tmp_path: pathlib.Path,
) -> None:
    """A library argparse.py ahead of the root on PYTHONPATH wins a worker's startup import and
    runs unchanged. Its import of calendar reaches the root's calendar.py, which alone is
    refused before any child starts."""
    library = tmp_path / "library"
    library.mkdir()
    library_argparse = library / "argparse.py"
    library_argparse.write_text(
        pathlib.Path(_description("argparse")).read_text()
        + "\nimport calendar\n\ncalendar.day_abbr\n"
    )
    root, home = _project(
        tmp_path,
        {"argparse.py": "VALUE = 1\n", "calendar.py": "VALUE = 1\n"},
        _LATE_PYTHONPATH_PIPELINE.format(library=str(library)),
    )
    sub = root / "sub"
    sub.mkdir()
    env = {"PYTHONPATH": None, "PYTHONSAFEPATH": None}
    control = helpers.run_cli(
        sub,
        home,
        sys.executable,
        "-c",
        _START_PATH_WINNERS,
        "argparse",
        str(library_argparse),
        "calendar",
        str(root / "calendar.py"),
        extra_env={**env, "PYTHONPATH": os.pathsep.join((str(library), str(root)))},
    )
    assert control.returncode == 0, (
        "fixture invalid: an ordinary interpreter must select the library argparse.py and the "
        + "root's calendar.py:\n"
        + control.stdout
        + control.stderr
    )
    assert "START_PATH_WINNERS_PASSED" in control.stdout, control.stdout
    items = _items([("calendar.py", "calendar")])

    for args in (("repro",), ("run", _STAGE)):
        proc = helpers.run_pivot(sub, home, *args, extra_env=env)
        assert " would replace module " in proc.stderr, (
            "Expected a measured pre-start refusal. Command output:\n" + proc.stdout + proc.stderr
        )
        assert "argparse.py would replace module" not in proc.stderr, (
            "the earlier library argparse.py is the first argparse on the worker's startup path"
        )
        _assert_process_refused(root, proc, items)


_STARTUP_CALENDAR_QUERY = """\
import importlib.util as _pivot_query_util
import sys as _pivot_query_sys

_pivot_calendar_spec = _pivot_query_util.find_spec("calendar")
assert _pivot_calendar_spec is not None
_PIVOT_CALENDAR_QUERY_ORIGIN = _pivot_calendar_spec.origin
_PIVOT_CALENDAR_QUERY_UNIMPORTED = "calendar" not in _pivot_query_sys.modules
assert _PIVOT_CALENDAR_QUERY_UNIMPORTED
"""
_STARTUP_CALENDAR_QUERY_CONTROL = """\
import sys

assert not sys.flags.safe_path
assert not sys.flags.ignore_environment
assert "calendar" not in sys.modules
for name in sys.argv[3:]:
    __import__(name)
import argparse

assert argparse.__file__ == sys.argv[1], (sys.argv[1], argparse.__file__)
assert argparse._PIVOT_CALENDAR_QUERY_ORIGIN == sys.argv[2], (
    sys.argv[2], argparse._PIVOT_CALENDAR_QUERY_ORIGIN
)
assert argparse._PIVOT_CALENDAR_QUERY_UNIMPORTED
assert "calendar" not in sys.modules
print("ARGPARSE_ORIGIN=" + argparse.__file__)
print("CALENDAR_QUERY_ORIGIN=" + argparse._PIVOT_CALENDAR_QUERY_ORIGIN)
print("CALENDAR_NOT_IMPORTED")
"""


def test_a_startup_spec_query_does_not_keep_the_winner_of_a_later_import(
    tmp_path: pathlib.Path,
) -> None:
    """A spec-only startup query cannot exempt a root calendar imported later through pandas."""
    library = tmp_path / "library"
    library.mkdir()
    library_argparse = library / "argparse.py"
    library_calendar = library / "calendar.py"
    library_argparse.write_text(
        pathlib.Path(_description("argparse")).read_text() + "\n" + _STARTUP_CALENDAR_QUERY
    )
    shutil.copyfile(_description("calendar"), library_calendar)
    late_pythonpath = """\
import os

os.environ["PYTHONPATH"] = os.pathsep.join(
    [{library!r}, os.path.dirname(os.path.abspath(__file__))]
)

"""
    root, home = _project(
        tmp_path,
        {"calendar.py": "VALUE = 1\n"},
        late_pythonpath.format(library=str(library)) + _YAML_OUTPUT,
    )
    sub = root / "sub"
    sub.mkdir()
    env = {"PYTHONPATH": None, "PYTHONSAFEPATH": None}
    control = helpers.run_cli(
        sub,
        home,
        sys.executable,
        "-c",
        _STARTUP_CALENDAR_QUERY_CONTROL,
        str(library_argparse),
        str(library_calendar),
        *executor_core.CHILD_MODULES["worker"].start,
        extra_env={**env, "PYTHONPATH": os.pathsep.join((str(library), str(root)))},
    )
    assert control.returncode == 0, (
        "fixture invalid: startup must query the outside calendar without importing it:\n"
        + control.stdout
        + control.stderr
    )
    assert f"ARGPARSE_ORIGIN={library_argparse}\n" in control.stdout, control.stdout
    assert f"CALENDAR_QUERY_ORIGIN={library_calendar}\n" in control.stdout, control.stdout
    assert "CALENDAR_NOT_IMPORTED\n" in control.stdout, control.stdout
    items = _items([("calendar.py", "calendar")])

    for args in (("repro",), ("run", _STAGE)):
        proc = helpers.run_pivot(sub, home, *args, extra_env=env)
        assert " would replace module " in proc.stderr, (
            "Expected a measured pre-start refusal. Command output:\n" + proc.stdout + proc.stderr
        )
        assert "Traceback (most recent call last)" not in proc.stdout, proc.stdout
        _assert_process_refused(root, proc, items, extension="yaml")


_SETTLED = (
    "import json\n\nfrom pivot import Pipeline, stage\n\n\n"
    + "@stage\ndef use() -> str:\n    return json.dumps(1)\n\n\n"
    + 'with Pipeline("p") as pipeline:\n    use()\n'
)


def test_a_settle_after_a_note_that_changed_nothing_takes_worker_lookups_by_their_facts(
    settled_around_a_note: Callable[[str], None], fact_check: conftest.FactCheck
) -> None:
    """A stage reads a library module by name, which a project module could hide, so its check
    asks where a worker imports it. A run's settle after a note that changed nothing takes that
    lookup by its facts, which this file's check mode compares with the lookup made in full:
    the file's other tests run Pivot in a process of its own, where check mode is off."""
    settled_around_a_note(_SETTLED)

    assert fact_check.compared >= 1, "check mode compared no lookup taken by its facts"
