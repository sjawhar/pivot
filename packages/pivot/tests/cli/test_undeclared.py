"""``core.watch_undeclared``: a stage runs again when something it used without declaring it changed."""

from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import ctypes
import dataclasses
import json
import os
import pathlib
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from moto.moto_server import werkzeug_app
from werkzeug import serving

from pivot import run_history, undeclared
from pivot.remote import run_cache
from pivot.storage import cache, state, used_records
from pivot.types import ArtifactTag, UndeclaredFind, UndeclaredUse
from tests import buckets, helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from wsgiref.types import StartResponse, WSGIEnvironment

    from pivot import registry

_IMPORTS = """\
from __future__ import annotations

import functools
import getpass
import os
import pathlib
import subprocess
import sys
import tempfile

from pivot.compose import Pipeline, stage
"""

_ONE_STAGE = """
@stage
def one(a: str) -> str:
    return a + {used}


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
"""


@dataclasses.dataclass
class _Project:
    """A project on disk with the setting on, driven by the installed ``pivot``."""

    root: pathlib.Path
    home: pathlib.Path
    env: dict[str, str | None] = dataclasses.field(default_factory=dict[str, "str | None"])

    def write(self, name: str, text: str) -> pathlib.Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def write_pipeline(self, body: str) -> None:
        self.write("pipeline.py", _IMPORTS + body)

    def pivot(self, *args: str, exit_code: int | None = 0) -> subprocess.CompletedProcess[str]:
        done = helpers.run_pivot(self.root, self.home, *args, extra_env=self.env)
        assert exit_code is None or done.returncode == exit_code, done.stdout + done.stderr
        return done

    def repro(self, *args: str, exit_code: int = 0) -> dict[str, str]:
        """The stages a repro ran, each with the reason it gave."""
        done = self.pivot("repro", "--jsonl", *args, exit_code=exit_code)
        events = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
        return {
            event["stage"].removeprefix("p/"): event["reason"]
            for event in events
            if event["type"] == "stage_complete" and event["outcome"] == "run"
        }

    def status(self) -> dict[str, dict[str, Any]]:
        """Each stage as ``pivot status --explain`` decides it."""
        done = self.pivot("status", "--stages-only", "--explain", "--json")
        shown = json.loads(done.stdout[done.stdout.index("{") :])
        return {one["name"].removeprefix("p/"): one for one in shown["stages"]}


@pytest.fixture
def project(tmp_path: pathlib.Path) -> _Project:
    made = _Project(tmp_path / "project", tmp_path / "home", {"PYTHONHASHSEED": None})
    made.home.mkdir()
    (made.root / ".git").mkdir(parents=True)
    made.pivot("init")
    made.pivot("config", "set", "core.watch_undeclared", "true")
    made.pivot("config", "set", "core.max_workers", "1")
    made.write("data/raw/a.txt", "1")
    return made


def _reason(name: str) -> str:
    return f"{name} changed; the result used it, and the stage does not declare it"


# ------------------------------------------------------------------------------------------------
# What the engine looks at
# ------------------------------------------------------------------------------------------------


def _change(name: str, text: str = "2") -> Callable[[_Project], object]:
    return lambda project: project.write(name, text)


def _remove(name: str) -> Callable[[_Project], object]:
    return lambda project: (project.root / name).unlink()


def _nothing(_project: _Project) -> None:
    pass


def _set(variable: str) -> Callable[[_Project], object]:
    return lambda project: project.env.update({variable: "2"})


@pytest.mark.parametrize(
    ("used", "files", "change", "name"),
    [
        pytest.param(
            'open("table.yaml").read()',
            {"table.yaml": "1"},
            _change("table.yaml"),
            "table.yaml",
            id="a-file-it-read",
        ),
        pytest.param(
            'str(os.path.exists("maybe.txt"))',
            {},
            _change("maybe.txt"),
            "maybe.txt",
            id="a-file-that-was-not-there",
        ),
        pytest.param(
            'str(os.path.exists("maybe.txt"))',
            {"maybe.txt": "1"},
            _remove("maybe.txt"),
            "maybe.txt",
            id="a-file-that-was-there",
        ),
        pytest.param(
            'str(sorted(os.listdir("extra")))',
            {"extra/one.txt": "1"},
            _change("extra/two.txt"),
            "extra",
            id="the-names-in-a-folder",
        ),
        pytest.param(
            'subprocess.run([sys.executable, "script.py"], capture_output=True, text=True).stdout',
            {"script.py": 'print(open("seen.txt").read())', "seen.txt": "1"},
            _change("seen.txt"),
            "seen.txt",
            id="a-file-that-a-program-read",
        ),
        pytest.param(
            'subprocess.run([sys.executable, "script.py"], capture_output=True, text=True).stdout',
            {"script.py": "print(1)"},
            _change("script.py", "print(2)"),
            "script.py",
            id="a-script-it-started",
        ),
        pytest.param(
            '(pathlib.Path("own").symlink_to("table.yaml"), open("own").read(), os.unlink("own"))[1]',
            {"table.yaml": "1"},
            _change("table.yaml"),
            "table.yaml",
            id="a-file-behind-a-link-it-made",
        ),
        pytest.param(
            'subprocess.check_output(["sh", "-c", "ln -sfn table.yaml own; cat own"], text=True)',
            {"table.yaml": "1"},
            _change("table.yaml"),
            "table.yaml",
            id="a-file-behind-a-link-that-a-program-made",
        ),
        pytest.param(
            'os.environ.get("LEVEL", "")',
            {},
            _set("LEVEL"),
            "the environment variable LEVEL",
            id="a-variable",
        ),
        pytest.param(
            'os.environ["PYTHONHASHSEED"]',
            {},
            _set("PYTHONHASHSEED"),
            "the environment variable PYTHONHASHSEED",
            id="the-hash-seed-that-pivot-gives-it",
        ),
        pytest.param(
            '(os.makedirs("own", exist_ok=True), open("own/a.txt", "w").close(), str(sorted(os.listdir("own"))))[2]',
            {},
            _change("own/b.txt"),
            "own",
            id="what-others-put-in-a-folder-it-made",
        ),
        pytest.param(
            'os.environ.setdefault("LEVEL", "1")[:0]',
            {},
            _set("LEVEL"),
            "the environment variable LEVEL",
            id="a-variable-it-gives-a-default",
        ),
        pytest.param(
            'subprocess.check_output(["sh", "work.sh"], text=True)',
            {"work.sh": ". ./level.sh", "level.sh": 'echo "$LEVEL"'},
            _set("LEVEL"),
            "the environment variable LEVEL",
            id="a-variable-of-a-script-it-started",
        ),
    ],
)
def test_change_of_something_undeclared_runs_the_stage(
    project: _Project,
    used: str,
    files: dict[str, str],
    change: Callable[[_Project], object],
    name: str,
) -> None:
    for path, text in files.items():
        project.write(path, text)
    project.write_pipeline(_ONE_STAGE.format(used=used))

    assert project.repro() == {"one": "No previous run"}
    assert project.repro() == {}, "nothing changed"

    change(project)
    assert project.repro() == {"one": _reason(name)}
    assert project.repro() == {}, "the new result used what is there now"


@pytest.mark.parametrize(
    ("used", "before", "after"),
    [
        pytest.param('str(os.path.exists("latest/x.txt"))', [], ["runs/1/x.txt"], id="it-comes"),
        pytest.param('str(os.path.exists("latest/x.txt"))', ["runs/1/x.txt"], [], id="it-goes"),
        pytest.param('str(os.path.exists("link.txt"))', [], ["runs/1/x.txt"], id="a-file-comes"),
        pytest.param('str(os.path.exists("link.txt"))', ["runs/1/x.txt"], [], id="a-file-goes"),
        pytest.param('str(os.path.isdir("latest"))', [], ["runs/1/"], id="a-folder-comes"),
        pytest.param(
            'str(subprocess.run(["test", "-e", "link.txt"]).returncode)',
            [],
            ["runs/1/x.txt"],
            id="a-program-looks",
        ),
        pytest.param('str(os.path.lexists("latest/"))', [], ["runs/1/"], id="a-slash-at-the-end"),
        pytest.param(
            'subprocess.run(["find", "latest/", "-name", "*.txt"], capture_output=True, text=True).stdout',
            [],
            ["runs/1/x.txt"],
            id="a-program-and-a-slash",
        ),
    ],
)
def test_look_through_a_link_counts_also_where_the_link_leads(
    project: _Project, used: str, before: list[str], after: list[str]
) -> None:
    def put(names: list[str]) -> None:
        shutil.rmtree(project.root / "runs", ignore_errors=True)
        for name in ("runs/", *names):
            if name.endswith("/"):
                (project.root / name).mkdir(parents=True)
            else:
                project.write(name, "1")

    (project.root / "latest").symlink_to("runs/1")
    (project.root / "link.txt").symlink_to("latest/x.txt")
    project.write_pipeline(_ONE_STAGE.format(used=used))

    put(before)
    assert project.repro() == {"one": "No previous run"}
    assert project.repro() == {}, "nothing changed"
    put(after)
    (reason,) = project.repro().values()
    assert " changed; the result used " in reason
    assert project.repro() == {}, "the new result used what is there now"


def test_name_that_no_record_can_hold_is_said_to_be_unknown(project: _Project) -> None:
    (project.root / "odd").symlink_to(os.fsdecode(b"a\xff"))
    project.write_pipeline(_ONE_STAGE.format(used='str(os.path.exists("odd"))'))
    project.repro()
    (unknown,) = (reason for reason in project.status()["one"]["unknown"] if "UTF-8" in reason)
    assert unknown.endswith("a\\udcff")


@pytest.mark.parametrize(
    ("used", "files", "change"),
    [
        pytest.param("getpass.getuser()", {}, _set("LOGNAME"), id="a-variable-of-a-library"),
        pytest.param(
            'subprocess.check_output(["sh", "work.sh"], text=True)',
            {"work.sh": "trap 'exit 1' TERM; echo done"},
            _set("TERM"),
            id="a-word-in-a-script-it-started",
        ),
        pytest.param(
            'subprocess.check_output(["sh", "work.sh"], text=True, env={**os.environ, "LEVEL": "1"})',
            {"work.sh": ". ./level.sh", "level.sh": 'echo "$LEVEL"'},
            _set("LEVEL"),
            id="a-variable-it-gives-a-script",
        ),
        pytest.param(
            'str(open("runs.log", "a").write("x"))',
            {},
            _nothing,
            id="what-it-changed-itself",
        ),
        pytest.param(
            " + ".join(
                [
                    'str(open("made.txt", "w").write("1"))',
                    'subprocess.check_output(["sh", "-c", "ln -sfn made.txt own; cat own"], text=True)',
                    'open("own").read()',
                ]
            ),
            {},
            _nothing,
            id="what-it-made-behind-its-own-link",
        ),
        pytest.param(
            'open("notes.txt").read()',
            {"notes.txt": "1", ".pivotignore": "notes.txt"},
            _change("notes.txt"),
            id="a-file-that-pivotignore-names",
        ),
        pytest.param(
            'os.environ.setdefault("LEVEL", "1")',
            {},
            _nothing,
            id="a-variable-it-set-itself",
        ),
        pytest.param(
            'pathlib.Path(tempfile.gettempdir(), "shared.txt").read_text()',
            {"../tmp/shared.txt": "1"},
            _change("../tmp/shared.txt"),
            id="a-temporary-file",
        ),
        pytest.param(
            "str(os.listdir(tempfile.gettempdir()))[:0]",
            {},
            _change("../tmp/new.txt"),
            id="the-temporary-folder",
        ),
        pytest.param(
            r'str([os.path.exists(b"no-\xff-text"), os.environb.get(b"NO\xffTEXT")])',
            {},
            _change(os.fsdecode(b"no-\xff-text")),
            id="a-name-that-is-not-utf-8",
        ),
    ],
)
def test_change_the_engine_leaves_out_keeps_the_stage(
    project: _Project,
    used: str,
    files: dict[str, str],
    change: Callable[[_Project], object],
) -> None:
    # A socket of the workers lies in there, whose path may have no more than 107 characters
    with tempfile.TemporaryDirectory() as temporary:
        (project.root.parent / "tmp").symlink_to(temporary)
        project.env.update({"LOGNAME": "1", "TMPDIR": temporary})
        for path, text in files.items():
            project.write(path, text)
        project.write_pipeline(_ONE_STAGE.format(used=used))
        project.repro()

        change(project)
        assert project.repro() == {}


_READS_ITS_OWN_BACK = """
@stage
def one(a: str) -> str:
    os.makedirs("runs/1", exist_ok=True)
    pathlib.Path("runs/1/made.txt").write_text(a)
    return subprocess.check_output(["cat", "latest/made.txt"], text=True) + open("latest/made.txt").read()


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
"""


def test_own_file_read_through_a_link_to_its_folder_keeps_the_stage(project: _Project) -> None:
    (project.root / "latest").symlink_to("runs/1")
    project.write_pipeline(_READS_ITS_OWN_BACK)
    project.repro()
    assert project.repro() == {}


_LOOK_BELOW_A_MISSING_FOLDER = """
import importlib.util


def look(a: str) -> str:
    found = [importlib.util.find_spec("seldom"), os.path.exists("packages/pivot/x.txt")]
    pathlib.Path("new").touch()
    os.replace("new", "latest")
    return a + str(found)


@stage
def one(a: str) -> str:
    return look(a)


@stage
def two(one: str) -> str:
    return look(one)


with Pipeline("p") as pipeline:
    two(one(pipeline.input("a.txt")))
"""


@pytest.mark.parametrize("name", ["seldom.py", "x.txt"])
def test_what_comes_to_a_folder_that_was_not_there_runs_the_stages(
    project: _Project, name: str
) -> None:
    """Until then they are kept, though their own names move the time of the folder above, and
    though Pivot makes Python forget after each stage what it did not find."""
    project.env["PYTHONPATH"] = "packages/pivot"
    project.write_pipeline(_LOOK_BELOW_A_MISSING_FOLDER)
    project.repro()
    assert project.repro() == {}

    project.write(f"packages/pivot/{name}", "")
    assert project.repro().keys() == {"one", "two"}
    assert project.repro() == {}


_TWO_IMPORT_ONE_MODULE = """
import tables


@stage
def one(a: str) -> str:
    import tables as loaded

    return a + tables.label() + loaded.label()


@stage
def two(a: str) -> str:
    import tables as loaded

    return a + tables.label() + loaded.label() + open("tables.py").read()[:0]


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
    two(pipeline.input("a.txt"))
"""

_TABLES = """\
import os

_ROOT = [os.environ.get("LEVEL"), os.path.exists("root.txt")]


def label() -> str:
    return "x"
"""


@pytest.mark.parametrize(
    ("change", "name"),
    [
        pytest.param(_set("LEVEL"), "the environment variable LEVEL", id="a-variable"),
        pytest.param(_change("root.txt"), "root.txt", id="a-look"),
    ],
)
def test_change_of_what_an_import_used_runs_each_stage_of_the_worker(
    project: _Project, change: Callable[[_Project], object], name: str
) -> None:
    project.write("tables.py", _TABLES)
    project.write_pipeline(_TWO_IMPORT_ONE_MODULE)
    assert list(project.repro()) == ["one", "two"]
    assert project.repro() == {}

    change(project)
    left = _reason(name).replace("the result", "an import or an earlier stage in its worker")
    assert project.repro() == {"one": _reason(name), "two": left}


_SEED_AT_IMPORT = """
import random

import {module}


@stage
def names_it(a: str) -> str:
    import {module} as loaded

    return a + {module}.label() + loaded.label()


@stage
def draws(a: str) -> str:
    return a + str(random.random())


with Pipeline("p") as pipeline:
    names_it(pipeline.input("a.txt"))
    draws(pipeline.input("a.txt"))
"""

_SEEDS = """\
import os
import random

random.seed(int(os.environ.get("SEED", "3")))


def label() -> str:
    return "x"
"""


@pytest.mark.parametrize("module", ["seeds", "needs_seeds"])
def test_a_seed_that_an_import_set_is_named_for_each_stage_that_does_not_get_there(
    project: _Project, module: str
) -> None:
    """Nothing shows that ``draws`` has its numbers from the seed: it is kept, and never silently.
    What ``pipeline.py`` imports goes to the worker by value, so the stage imports it once more."""
    project.write("seeds.py", _SEEDS)
    project.write("needs_seeds.py", "import seeds\n\n\ndef label() -> str:\n    return 'x'\n")
    project.write_pipeline(_SEED_AT_IMPORT.format(module=module))
    project.repro()
    assert project.repro() == {}
    seed = "the environment variable SEED"
    how = "only the import of seeds used it, and the stage's own code gets at nothing there"
    kept = {"draws"} if module == "seeds" else {"draws", "names_it"}
    shown = project.status()
    for name in ("draws", "names_it"):
        assert shown[name].get("uncounted") == ([f"{seed}: {how}"] if name in kept else None)
        assert "unknown" not in shown[name], "nothing has changed yet"
    assert f"    {seed}: {how}\n" in project.pivot("status", "--explain").stderr
    told = project.pivot("repro", "--dry-run", "--json").stdout
    dry = json.loads(told[told.index("{") :])["stages"]["p/draws"]
    assert dry["uncounted"] == [f"{seed}: {how}"]

    project.env["SEED"] = "4"
    why = f"{seed} changed, and nobody knows whether the stage has anything of it: {how}"
    shown = project.status()
    assert {name for name in shown if shown[name].get("unknown") == [why]} == kept
    for command in ("status", "verify"):
        done = project.pivot(command, exit_code=None)
        assert f"{len(kept)}: {why}\n" in done.stdout + done.stderr, command
    assert project.repro().keys() == {"draws", "names_it"} - kept
    assert {name for name, one in project.status().items() if "unknown" in one} == kept


_MADE_OF_A_SETTING = """
import derived


@stage
def by_a_number(a: str) -> str:
    import derived as loaded

    return a + str(derived.TWICE) + loaded.PLAIN


@stage
def by_a_function(a: str) -> str:
    return a + derived.label()


@stage
def by_a_class(a: str) -> str:
    return a + derived.Table().label()


@stage
def by_nothing(a: str) -> str:
    import derived as loaded

    return a + derived.PLAIN + loaded.PLAIN


with Pipeline("p") as pipeline:
    for work in (by_a_number, by_a_function, by_a_class, by_nothing):
        work(pipeline.input("a.txt"))
"""


def test_a_value_that_another_module_made_of_it_runs_the_stage(project: _Project) -> None:
    """No stage gets at ``settings``, but what ``derived`` made of it is in the fingerprint."""
    project.write("settings.py", "import os\n\nLEVEL = int(os.environ.get('LEVEL', '1')) + 1000\n")
    project.write(
        "derived.py",
        """\
import settings

TWICE = settings.LEVEL * 2
PLAIN = "x"


def label() -> str:
    return str(TWICE)


class Table:
    size = settings.LEVEL * 3

    def label(self) -> str:
        return str(self.size)
""",
    )
    project.write_pipeline(_MADE_OF_A_SETTING)
    project.repro()
    assert project.repro() == {}
    project.env["LEVEL"] = "2"
    assert project.repro().keys() == {"by_a_number", "by_a_function", "by_a_class"}
    (why,) = project.status()["by_nothing"]["unknown"]
    assert why.startswith("the environment variable LEVEL changed") and "settings" in why


def test_what_the_stage_asks_for_itself_counts_whatever_an_import_used(project: _Project) -> None:
    project.write("seeds.py", _SEEDS)
    project.write_pipeline("import seeds\n" + _ONE_STAGE.format(used='os.environ.get("SEED", "3")'))
    project.repro()
    assert "uncounted" not in project.status()["one"]
    project.env["SEED"] = "4"
    assert project.repro() == {"one": _reason("the environment variable SEED")}


_EACH_USES_ITS_OWN_PACKAGE = """
import early_package
import late_package


@stage
def one(a: str) -> str:
    return a + early_package.label()


@stage
def two(a: str) -> str:
    return a + late_package.label()


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
    two(pipeline.input("a.txt"))
"""


def test_what_a_package_reads_as_it_comes_with_a_later_stage_is_heard(
    project: _Project, tmp_path: pathlib.Path
) -> None:
    installed = tmp_path / "installed"  # outside the project: a worker imports it by its name
    installed.mkdir()
    for name in ("early", "late"):
        code = _TABLES.replace("LEVEL", name.upper())
        (installed / f"{name}_package.py").write_text(code)
    given = os.environ.get("PYTHONPATH", "")
    project.env["PYTHONPATH"] = os.pathsep.join([str(installed), given])
    project.write_pipeline(_EACH_USES_ITS_OWN_PACKAGE)
    assert list(project.repro()) == ["one", "two"]
    assert project.repro() == {}

    project.env["LATE"] = "2"
    left = _reason("the environment variable LATE")
    left = left.replace("the result", "an import or an earlier stage in its worker")
    assert project.repro() == {"two": left}


def test_file_of_an_imported_module_is_left_to_the_fingerprint(project: _Project) -> None:
    project.write("tables.py", _TABLES)
    project.write_pipeline(_TWO_IMPORT_ONE_MODULE)
    project.repro()

    project.write("tables.py", "# A comment\n" + _TABLES)
    assert project.repro() == {}


_TWO_THAT_USE_NOTHING = """
@stage
def a(a: str) -> str:
    return a


@stage
def b(b: str) -> str:
    return b


with Pipeline("p") as pipeline:
    a(pipeline.input("a.txt"))
    b(pipeline.input("b.txt"))
"""
_A_MAKES_WHAT_B_READS = """
@stage
def a(a: str) -> str:
    return a


@stage
def b(b: str) -> str:
    found = [path for path in pathlib.Path("data").rglob("*") if path.is_file()]
    made = [path for path in found if path.parts[1] != "raw"]
    return b + "".join(path.read_text() for path in made if "a" in path.parts[-1] or "a" in path.parts)[:0]


with Pipeline("p") as pipeline:
    a(pipeline.input("a.txt"))
    b(pipeline.input("b.txt"))
"""


def test_output_of_another_stage_is_not_compared(project: _Project) -> None:
    project.write("data/raw/b.txt", "1")
    project.write_pipeline(_A_MAKES_WHAT_B_READS)
    project.repro("p/a")
    project.repro()

    project.write("data/raw/a.txt", "2")
    assert set(project.repro()) == {"a"}

    for made in (project.root / "data").iterdir():
        if made.name != "raw":
            shutil.rmtree(made) if made.is_dir() else made.unlink()
    assert project.repro() == {}, "both outputs come back from the cache"


@pytest.mark.parametrize("declared", ["outs", "deps"])
def test_link_of_a_declared_folder_turned_during_the_command_frees_the_old_place(
    project: _Project, declared: str
) -> None:
    """A stage reads ``old/b.txt`` by its own path, or an earlier one in its worker did. That is no
    output and no input any more once ``data/p`` leads elsewhere, also where the command looked at
    what the stages declare before that."""
    for folder in ("old", "new", "data"):
        (project.root / folder).mkdir(exist_ok=True)
    place = project.root / "data" / "p"
    place.symlink_to("../old", target_is_directory=True)
    read = project.write("old/b.txt", "1")
    made = helpers.registry_stage_info(print)
    made["deps"], made["outs"], made["code_deps"] = {}, [], []
    bindings = dict[str, str]()
    if declared == "outs":
        made["outs"] = [helpers.artifact_ref("p/b")]
    else:
        made["deps"] = {"b": helpers.artifact_ref("b.txt", tag=ArtifactTag.INPUT)}
        bindings["b.txt"] = "data/p/b.txt"

    def get_stage(_name: str) -> registry.RegistryStageInfo:
        return made

    pipeline = SimpleNamespace(list_stages=lambda: ["p/b"], get_stage=get_stage)
    asker = undeclared.Asker(
        project.root, helpers.workspace_store(project.root, bindings), cast("Any", pipeline), {}
    )
    content, _ = cache.hash_file(read)
    find = UndeclaredFind(
        question={"file": "old/b.txt"}, answer=content, carried=declared == "deps"
    )
    use = UndeclaredUse(result="one", outputs=[], made="", finds=[find], unheard=[])
    with state.StateDB(project.root / ".pivot") as db:
        read.write_text("2")
        assert asker.change([use], db, []).changed is None, "another stage declares it"
        place.unlink()
        place.symlink_to("../new", target_is_directory=True)
        assert "old/b.txt changed" in str(asker.change([use], db, []).changed)


_B_GETS_WHAT_A_DECLARED = """
@stage
def a(a: str) -> str:
    return a + shared.kept()


@stage
def b(b: str) -> str:
    return b + shared.kept()


with Pipeline("p") as pipeline:
    a(pipeline.input("a.txt"))
    b(pipeline.input("b.txt"))
"""


@pytest.fixture
def b_got_what_a_declared(project: _Project) -> _Project:
    """Two stages that ran in one worker: what ``a`` declares and read, a module kept for ``b``."""
    project.write("data/raw/b.txt", "1")
    project.write(
        "shared.py",
        "import functools\nimport pathlib\n\n\n@functools.cache\ndef kept() -> str:\n"
        + '    return pathlib.Path("data/raw/a.txt").read_text()\n',
    )
    project.write_pipeline("import shared\n" + _B_GETS_WHAT_A_DECLARED)
    assert list(project.repro()) == ["a", "b"]
    return project


def test_input_of_an_earlier_stage_starts_only_the_stage_that_declares_it(
    b_got_what_a_declared: _Project,
) -> None:
    b_got_what_a_declared.write("data/raw/a.txt", "2")
    assert set(b_got_what_a_declared.repro()) == {"a"}


def test_input_of_an_earlier_stage_that_is_no_more_starts_nothing(
    b_got_what_a_declared: _Project,
) -> None:
    """As where a stage's name holds a hash of its input: an edit takes the stage away, and its
    files with it."""
    without_a = _B_GETS_WHAT_A_DECLARED.replace('    a(pipeline.input("a.txt"))\n', "")
    b_got_what_a_declared.write_pipeline("import shared\n" + without_a)
    (b_got_what_a_declared.root / "data" / "raw" / "a.txt").unlink()
    assert b_got_what_a_declared.repro() == {}


_A_BETWEEN_TWO_THAT_READ = """
def table() -> str:
    return pathlib.Path("table.txt").read_text()


@stage
def before(c: str) -> str:
    return c + table()


@stage
def a(before: str, a: str) -> str:
    pathlib.Path("table.txt").write_text(a)
    return "done"


@stage
def b(a: str) -> str:
    return a + table()


with Pipeline("p") as pipeline:
    b(a(before(pipeline.input("c.txt")), pipeline.input("a.txt")))
"""


def test_stage_after_one_that_wrote_what_it_reads_does_not_get_an_older_look(
    project: _Project,
) -> None:
    """``a`` writes what ``b`` reads and no stage declares. The run looked at it for ``before``,
    which it kept, and may not take that look for ``b``."""
    project.write("data/raw/c.txt", "")
    project.write("table.txt", "1")
    project.write_pipeline(_A_BETWEEN_TWO_THAT_READ)
    assert set(project.repro()) == {"before", "a", "b"}
    assert project.repro() == {}

    project.write("data/raw/a.txt", "2")
    ran = project.repro()
    assert set(ran) == {"a", "b"}
    assert ran["b"] == _reason("table.txt")


def test_undeclared_file_that_is_gone_starts_the_stage(project: _Project) -> None:
    project.write("table.yaml", "1")
    project.write_pipeline(_ONE_STAGE.format(used='open("table.yaml").read()'))
    project.repro()

    (project.root / "table.yaml").unlink()
    done = project.pivot("repro", exit_code=None)
    assert done.returncode != 0
    assert "table.yaml" in done.stdout + done.stderr


_WAITS_FOR_AN_EDIT = """
import time


@stage
def one(a: str) -> str:
    text = open("tables/table.yaml").read()
    signs = pathlib.Path(tempfile.gettempdir())
    (signs / "has-read").touch()
    while not (signs / "edited").exists():
        time.sleep(0.05)
    open("runs.log", "a").write("the stage's own file in the folder above\\n")
    return a + text


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
"""


_TAKES_TOOLS = """
@stage
def one(a: str) -> str:
    for number in (3, 4, 5):
        sys.monitoring.use_tool_id(number, "of the stage")
    text = open("table.yaml").read()
    for number in (3, 4, 5):
        sys.monitoring.free_tool_id(number)
    return a + text


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
"""


def test_stage_gets_the_monitoring_tools_it_asks_for_and_is_still_watched(
    project: _Project,
) -> None:
    project.write("table.yaml", "1")
    project.write_pipeline(_TAKES_TOOLS)
    assert project.repro() == {"one": "No previous run"}
    assert project.repro() == {}
    project.write("table.yaml", "2")
    assert project.repro() == {"one": _reason("table.yaml")}


def _repro_with_a_change_inside(project: _Project, change: Callable[[], object]) -> None:
    """Run the stage of `_WAITS_FOR_AN_EDIT`, with ``change`` made after its read."""
    signs = project.home / "signs"
    signs.mkdir()
    project.env["TMPDIR"] = str(signs)
    project.write("tables/table.yaml", "1")
    project.write_pipeline(_WAITS_FOR_AN_EDIT)

    def edit() -> None:
        while not (signs / "has-read").exists():
            time.sleep(0.05)
        change()
        (signs / "edited").touch()

    editor = threading.Thread(target=edit, daemon=True)
    editor.start()
    project.repro()
    editor.join()


def test_file_changed_while_the_stage_ran_runs_it_again(project: _Project) -> None:
    _repro_with_a_change_inside(project, lambda: project.write("tables/table.yaml", "2"))
    assert project.repro() == {"one": _reason("tables/table.yaml")}
    assert project.repro() == {}


_SHARED_FOLDER = """
import shutil


@stage
def one(a: str) -> str:
    {one}
    pathlib.Path("work/one.txt").write_text(a)
    return str(sorted(os.listdir("work")))


@stage
def two(one: str) -> str:
    {two}
    return one


with Pipeline("p") as pipeline:
    two(one(pipeline.input("a.txt")))
"""
_MAKES = 'os.makedirs("work", exist_ok=True)'
_EMPTIES = 'shutil.rmtree("work", ignore_errors=True); os.makedirs("work")'
_LISTS = 'pathlib.Path("work/two.txt").write_text("2"); one += str(sorted(os.listdir("work")))'
_IN_A_SCRIPT = (
    'subprocess.check_output(["sh", "-c", "rm -rf work; mkdir work; touch work/{}; ls work"])'
)


_SIDE_BY_SIDE = """
import shutil
import time


def made_and_listed(own: str, other: str) -> str:
    if EMPTIES:
        shutil.rmtree("work", ignore_errors=True)
    os.makedirs("work", exist_ok=True)
    pathlib.Path("work", own).touch()
    signs = pathlib.Path(tempfile.gettempdir())
    (signs / own).touch()
    latest = time.monotonic() + 3  # the other one may not run this time
    while not (signs / other).exists() and time.monotonic() < latest:
        time.sleep(0.02)
    return str(sorted(os.listdir("work")))[:0]


@stage
def one(a: str) -> str:
    return a + made_and_listed("one.txt", "two.txt")


@stage
def two(a: str) -> str:
    return a + made_and_listed("two.txt", "one.txt")


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
    two(pipeline.input("a.txt"))
"""


@pytest.mark.parametrize("empties", [False, True])
def test_stages_that_share_a_folder_side_by_side_come_to_rest(
    project: _Project, empties: bool
) -> None:
    """Each can see what the other one puts there meanwhile, and take it away."""
    signs = project.home / "signs"
    signs.mkdir()
    project.env["TMPDIR"] = str(signs)
    project.pivot("config", "set", "core.max_workers", "2")
    project.write_pipeline(f"EMPTIES = {empties}\n{_SIDE_BY_SIDE}")
    ran = list[dict[str, str]]()
    for _command in range(5):
        for sign in signs.glob("*.txt"):
            sign.unlink()
        ran.append(project.repro())
    assert ran[0].keys() == {"one", "two"}
    assert ran[-2:] == [{}, {}], ran


@pytest.mark.parametrize(
    ("one", "two", "again"),
    [
        pytest.param(_MAKES, 'shutil.rmtree("work")', set[str](), id="the-later-one-removes-it"),
        # The first run found nothing to remove there, so what the other one left counts once
        pytest.param(_EMPTIES, f"{_EMPTIES}; {_LISTS}", {"one"}, id="each-one-empties-it"),
        pytest.param(
            _IN_A_SCRIPT.format("one.txt"),
            _IN_A_SCRIPT.format("two.txt"),
            {"one"},
            id="a-script-of-each-one-empties-it",
        ),
    ],
)
def test_stages_that_share_a_folder_that_they_make_do_not_start_each_other(
    project: _Project, one: str, two: str, again: set[str]
) -> None:
    project.write_pipeline(_SHARED_FOLDER.format(one=one, two=two))
    assert set(project.repro()) == {"one", "two"}
    assert set(project.repro()) == again
    assert project.repro() == {}
    assert project.repro() == {}


_READER_AND_WRITER = """
import time


@stage
def reader(a: str) -> str:
    return a + open("table.txt").read()


@stage
def writer(b: str) -> str:
    signs = pathlib.Path(tempfile.gettempdir())
    while not (signs / "reads").exists():
        time.sleep(0.02)
    pathlib.Path("table.txt").write_text(b)
    (signs / "written").touch()
    return b


with Pipeline("p") as pipeline:
    reader(pipeline.input("a.txt"))
    writer(pipeline.input("b.txt"))
"""
# In pivot's own process: stops as it has looked at the file and begins to read it
_STOPS_IN_ITS_READ = """
import pathlib
import tempfile
import time

from pivot.storage import cache

real = cache.is_unwritten


def stops(now, then):
    unwritten, signs = real(now, then), pathlib.Path(tempfile.gettempdir())
    if now.st_ino == pathlib.Path("table.txt").stat().st_ino and not (signs / "written").exists():
        (signs / "reads").touch()
        while not (signs / "written").exists():
            time.sleep(0.02)
    return unwritten


cache.is_unwritten = stops
"""


def test_file_that_another_stage_writes_while_pivot_reads_it_runs_the_stage_again(
    project: _Project,
) -> None:
    """Pivot reads the file once its reader is over, and that is where the other stage writes."""
    signs, patch = project.home / "signs", project.home / "patch"
    signs.mkdir()
    patch.mkdir()
    (patch / "sitecustomize.py").write_text(_STOPS_IN_ITS_READ)
    project.env.update({"TMPDIR": str(signs), "PYTHONPATH": str(patch)})
    project.pivot("config", "set", "core.max_workers", "2")
    project.write("data/raw/b.txt", "2")
    project.write("table.txt", "1")
    project.write_pipeline(_READER_AND_WRITER)
    assert set(project.repro()) == {"reader", "writer"}
    assert (signs / "reads").exists(), "pivot read the file while the writer ran"

    assert project.repro() == {"reader": _reason("table.txt")}
    assert project.repro() == {}


def test_folder_removed_while_the_stage_ran_runs_it_again(project: _Project) -> None:
    """The stage writes in the folder above, so that folder's time does not tell who removed it."""
    _repro_with_a_change_inside(project, lambda: shutil.rmtree(project.root / "tables"))
    done = project.pivot("repro", exit_code=None)
    assert done.returncode != 0
    assert "tables/table.yaml" in done.stdout + done.stderr


@pytest.mark.parametrize("later", [[], ["notes.txt"]], ids=["as-it-was", "with-a-later-name"])
def test_folder_exchanged_while_the_stage_ran_runs_it_again(
    project: _Project, later: list[str]
) -> None:
    """The file that is there then is older than the run, and a later name in the folder moves both
    of its times alike, as if nobody had moved the folder."""
    project.write("other/table.yaml", "2")

    def exchange() -> None:
        (project.root / "tables").rename(project.root / "before")
        (project.root / "other").rename(project.root / "tables")
        for name in later:
            (project.root / "tables" / name).touch()

    _repro_with_a_change_inside(project, exchange)
    assert project.repro() == {"one": _reason("tables/table.yaml")}
    assert project.repro() == {}


_THREE_IN_A_ROW = """
def table() -> str:
    return pathlib.Path("table.bin").read_text()


@stage
def one(a: str) -> str:
    return a + table()


@stage
def two(a: str) -> str:
    return a + table()


@stage
def three(a: str) -> str:
    return a + table()


with Pipeline("p") as pipeline:
    three(two(one(pipeline.input("a.txt"))))
"""


@contextlib.contextmanager
def _opens(path: pathlib.Path) -> Generator[Callable[[], int]]:
    """Counts how often any process opened the file at ``path`` since the last call. The kernel
    joins events that are alike, so it tells of each close too, and no two may have it open."""
    opened, closed = 0x20, 0x08 | 0x10
    libc = ctypes.CDLL(None, use_errno=True)
    descriptor = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    assert descriptor >= 0, os.strerror(ctypes.get_errno())
    assert libc.inotify_add_watch(descriptor, os.fsencode(path), opened | closed) >= 0

    def count() -> int:
        found = 0
        while True:
            try:
                events = os.read(descriptor, 1 << 16)
            except BlockingIOError:
                return found
            found += sum(
                bool(mask & opened) for _, mask, _, _ in struct.iter_unpack("iIII", events)
            )

    try:
        yield count
    finally:
        os.close(descriptor)


def test_file_is_read_once_for_each_of_its_states(project: _Project) -> None:
    """However many stages used it, and in whichever command: as an input is."""
    table = project.write("table.bin", "1")
    project.write_pipeline(_THREE_IN_A_ROW)
    with _opens(table) as opens:
        assert set(project.repro()) == {"one", "two", "three"}
        assert opens() == 3 + 1, "each stage, and pivot once"
        assert project.repro() == {}
        assert {one["status"] for one in project.status().values()} == {"cached"}
        assert opens() == 0

        before = table.stat()
        table.write_text("2")
        os.utime(table, ns=(before.st_atime_ns, before.st_mtime_ns))
        opens()
        assert project.status()["one"]["reason"] == _reason("table.bin")
        assert opens() == 1, "pivot, for every stage that asks"
        assert project.repro()["one"] == _reason("table.bin")
        assert opens() == 3, "each stage: status kept what it read"
        assert project.repro() == {}
        assert opens() == 0


def test_other_state_directory_is_still_pivots_own(project: _Project) -> None:
    """Pivot looks into it too, since it can hold older locks: into ``.pivot`` once the state
    directory moved, and into the configured one while that cannot be written."""
    project.write_pipeline(_ONE_STAGE.format(used='""'))
    project.repro()
    project.pivot("config", "set", "core.state_dir", ".state")
    for text in ("2", "3"):
        project.write("data/raw/a.txt", text)
        assert set(project.repro()) == {"one"}
    assert project.repro() == {}
    (project.root / ".state").chmod(0o555)
    for text in ("4", "5"):
        project.write("data/raw/a.txt", text)
        assert set(project.repro()) == {"one"}
    assert project.repro() == {}


# ------------------------------------------------------------------------------------------------
# The three places that keep a stage, and the commands
# ------------------------------------------------------------------------------------------------


@pytest.fixture
def used_table(project: _Project) -> _Project:
    """A stage that read ``table.yaml`` without declaring it, run once."""
    project.write("table.yaml", "1")
    project.write_pipeline(_ONE_STAGE.format(used='open("table.yaml").read()'))
    project.repro()
    return project


def _outputs(project: _Project) -> list[pathlib.Path]:
    data = project.root / "data"
    return [path for path in data.rglob("*") if path.is_file() and "raw" not in path.parts]


def test_changed_result_is_not_restored(used_table: _Project) -> None:
    for path in _outputs(used_table):
        path.unlink()
    used_table.write("table.yaml", "2")

    assert used_table.repro() == {"one": _reason("table.yaml")}
    assert "12" in _outputs(used_table)[0].read_text()


def test_stored_run_whose_undeclared_file_changed_is_not_taken(used_table: _Project) -> None:
    used_table.write("data/raw/a.txt", "2")
    assert set(used_table.repro()) == {"one"}
    used_table.write("table.yaml", "2")
    assert set(used_table.repro()) == {"one"}

    used_table.write("data/raw/a.txt", "1")
    assert used_table.repro() == {"one": _reason("table.yaml")}
    used_table.write("data/raw/a.txt", "2")
    assert used_table.repro() == {}, "the stored run used the table of now"


def test_pull_is_not_promised_for_a_changed_result(used_table: _Project) -> None:
    for path in _outputs(used_table):
        path.unlink()
    shutil.rmtree(used_table.root / ".pivot" / "cache" / "files")
    assert used_table.status()["one"]["recovery"] == "pull_outputs"

    used_table.write("table.yaml", "2")
    shown = used_table.status()["one"]
    assert (shown["outcome"], shown["reason"]) == ("run", _reason("table.yaml"))
    assert "recovery" not in shown


def test_waiting_stage_whose_undeclared_file_changed_gets_no_pull(project: _Project) -> None:
    project.write("table.yaml", "1")
    project.write_pipeline("""
@stage
def first(a: str) -> str:
    return a


@stage
def second(a: str) -> str:
    return a + open("table.yaml").read()


with Pipeline("p") as pipeline:
    second(first(pipeline.input("a.txt")))
""")
    project.repro()
    for path in _outputs(project):
        path.unlink()
    shutil.rmtree(project.root / ".pivot" / "cache" / "files")
    assert project.status()["second"]["recovery"] == "pull_outputs"

    project.write("table.yaml", "2")
    shown = project.status()
    assert "recovery" in shown["first"]
    assert (shown["second"]["outcome"], "recovery" in shown["second"]) == ("waits", False)


def test_predictions_give_the_same_reason(used_table: _Project) -> None:
    used_table.write("table.yaml", "2")
    shown = used_table.status()["one"]

    assert (shown["outcome"], shown["reason"]) == ("run", _reason("table.yaml"))
    for command in (("repro", "-n", "--explain"), ("status", "--explain")):
        done = used_table.pivot(*command)
        assert _reason("table.yaml") in done.stdout + done.stderr
    assert used_table.pivot("verify", exit_code=None).returncode == 1


def test_commit_leaves_a_stage_alone_that_only_the_engine_runs(used_table: _Project) -> None:
    used_table.write("table.yaml", "2")
    used_table.pivot("commit")
    assert set(used_table.status()) == {"one"}
    assert used_table.status()["one"]["outcome"] == "run", "plain commit took no decision on it"

    used_table.pivot("commit", "p/one")
    shown = used_table.status()["one"]
    assert shown["outcome"] == "skip", "a person vouched for the result"
    assert shown["unknown"] == list(undeclared.NO_RECORD.unknown)


# ------------------------------------------------------------------------------------------------
# Where nobody knows whether something else changed
# ------------------------------------------------------------------------------------------------

_NOT_KNOWN = "it is not known whether something else it used changed"
_TOOL = """
#include <stdio.h>

int main(void) {
    FILE *file = fopen("table.yaml", "r");
    for (int c; file && (c = getc(file)) != EOF;) putchar(c);
    return !file;
}
"""


def _static_tool(project: _Project) -> None:
    """``tool``, a program that prints ``table.yaml``, linked without the C library: nobody hears
    it."""
    source = project.write("tool.c", _TOOL)
    made = subprocess.run(
        ["cc", "-static", "-o", str(project.root / "tool"), str(source)], capture_output=True
    )
    if made.returncode != 0:
        pytest.skip("no C compiler with a static C library")


@pytest.fixture
def used_tool(project: _Project) -> _Project:
    """A stage that read ``table.yaml`` with a program linked without the C library, which nobody
    hears, run once. The table changed since."""
    _static_tool(project)
    project.write("table.yaml", "1")
    project.write_pipeline(_ONE_STAGE.format(used='subprocess.check_output("./tool", text=True)'))
    project.repro()
    project.write("table.yaml", "2")
    return project


def test_stage_whose_program_nobody_hears_is_kept_and_named(used_tool: _Project) -> None:
    """That it is not known starts nothing, and no command calls the stage unchanged."""
    assert used_tool.repro() == {}
    shown = used_tool.status()["one"]
    (why,) = shown["unknown"]
    assert "tool" in why
    assert (shown["status"], shown["outcome"]) == ("cached", "skip")
    assert shown["reason"] == f"kept; {_NOT_KNOWN}: {why}"

    for command in (("status", "--explain"), ("repro", "--explain"), ("repro", "-n")):
        done = used_tool.pivot(*command)
        said = (done.stdout + done.stderr).replace("0 will run, 0 unchanged, 1 not known", "")
        assert shown["reason"] in said
        assert "unchanged" not in said
    for command in ("status", "verify"):
        said = used_tool.pivot(command).stdout
        assert f"stage {_NOT_KNOWN}:\n    1: {why}\n" in said
    for command in (("repro", "-n", "--json"), ("verify", "--json")):
        document = json.loads(used_tool.pivot(*command).stdout)
        (stage,) = document["stages"].values() if command[0] == "repro" else document["stages"]
        assert stage["unknown"] == [why]


_CALLS_ITSELF = """
#include <stdio.h>
static long call(long n, long a, long b, long c) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a), "S"(b), "d"(c) : "rcx", "r11", "memory");
    return r;
}
int main(void) {
    char text[64];
    long n = call(0, call(%s), (long)text, sizeof text);
    return fwrite(text, 1, n, stdout) != n;
}
"""


@pytest.mark.skipif(platform.machine() != "x86_64", reason="numbers of x86-64's calls")
@pytest.mark.parametrize(
    "opens",
    [
        pytest.param('2, (long)"table.yaml", 0, 0', id="by-the-old-call"),
        pytest.param('257, -100, (long)"table.yaml", 0', id="by-todays-call"),
    ],
)
def test_program_that_opens_a_file_without_the_c_library_is_named(
    project: _Project, opens: str
) -> None:
    """The C library is loaded and heard, but the program passes it by."""
    source = project.write("tool.c", _CALLS_ITSELF % opens)
    subprocess.run(["cc", "-O2", "-o", str(project.root / "tool"), str(source)], check=True)
    project.write("table.yaml", "1")
    project.write_pipeline(_ONE_STAGE.format(used='subprocess.check_output("./tool", text=True)'))
    project.repro()
    project.write("table.yaml", "2")
    assert project.repro() == {}
    (why,) = project.status()["one"]["unknown"]
    assert "tool" in why


def test_each_way_to_keep_a_result_says_that_not_all_is_known(used_tool: _Project) -> None:
    """Until a run that hears everything makes the same result."""
    (output,) = _outputs(used_tool)
    made = output.read_text()
    output.unlink()
    shown = used_tool.status()["one"]
    assert (shown["outcome"], "unknown" in shown) == ("restore", True)
    used_tool.write("data/raw/a.txt", "2")
    assert set(used_tool.repro()) == {"one"}
    used_tool.write("data/raw/a.txt", "1")
    shown = used_tool.status()["one"]
    assert (shown["outcome"], "unknown" in shown) == ("run_cache", True)

    used_tool.write("table.yaml", "1")
    used_tool.write("tool", "#!/bin/sh\ncat table.yaml\n")
    assert set(used_tool.repro("--force")) == {"one"}
    assert output.read_text() == made
    shown = used_tool.status()["one"]
    assert (shown["reason"], "unknown" in shown) == ("unchanged", False)
    used_tool.write("table.yaml", "2")
    assert used_tool.repro() == {"one": _reason("table.yaml")}


# ------------------------------------------------------------------------------------------------
# Records
# ------------------------------------------------------------------------------------------------


def _records(cache_dir: pathlib.Path) -> dict[str, list[UndeclaredUse]]:
    """The records that the cache at ``cache_dir`` keeps, by result, each newest first, as Pivot
    reads them (``used_records.read``)."""
    folders = sorted((cache_dir / used_records.USED_DIR).glob("??/*"))
    results = [folder.parent.name + folder.name for folder in folders]
    return {result: used_records.read(cache_dir / "files", result) for result in results}


def test_stage_that_uses_what_it_declares_leaves_an_empty_record(project: _Project) -> None:
    """What pivot hashed as an input is not digested a second time, for a record or a question.
    The record says that somebody watched, and what numpy does as it is loaded is not in it."""
    project.write("data/raw/tables/deep/b.txt", "1")
    project.write_pipeline("""
from typing import Annotated

from pivot import loaders


@stage
def one(a: str, tables: Annotated[pathlib.Path, loaders.PathOnly()]) -> str:
    import numpy

    return a + "".join(str(numpy.loadtxt(path)) for path in tables.rglob("*") if path.is_file())


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"), pipeline.input("tables"))
""")
    assert set(project.repro()) == {"one"}

    ((use,),) = _records(project.root / ".pivot" / "cache").values()
    assert (use["finds"], use["unheard"]) == ([], [])
    shown = project.status()["one"]
    assert (shown["reason"], "unknown" in shown) == ("unchanged", False)


def test_clone_with_the_cache_runs_the_stage_whose_file_changed(
    used_table: _Project, tmp_path: pathlib.Path
) -> None:
    """The record lies in the cache, and the clone has its copy."""
    clone = _Project(tmp_path / "clone", used_table.home)
    shutil.copytree(used_table.root, clone.root, ignore=shutil.ignore_patterns("state.lmdb"))
    clone.write("table.yaml", "2")

    assert clone.repro() == {"one": _reason("table.yaml")}
    assert clone.repro() == {}


def test_clone_without_the_records_of_the_cache_keeps_every_stage(
    used_table: _Project, tmp_path: pathlib.Path
) -> None:
    clone = _Project(tmp_path / "clone", used_table.home)
    left_behind = shutil.ignore_patterns("state.lmdb", used_records.USED_DIR)
    shutil.copytree(used_table.root, clone.root, ignore=left_behind)
    clone.write("table.yaml", "2")

    assert clone.repro() == {}, "nothing here says what the result used"
    assert clone.status()["one"]["unknown"] == list(undeclared.NO_RECORD.unknown)


def test_clone_that_needs_a_pull_passes_and_says_that_not_all_is_known(
    used_table: _Project, tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """`pivot verify --allow-missing` takes such a stage for one that is up to date."""
    remote = buckets.s3_bucket(moto_services["s3"]).remote
    used_table.env.update(remote.env)
    used_table.pivot("config", "set", "remotes.origin", remote.url)
    used_table.pivot("push")
    clone = _Project(tmp_path / "clone", used_table.home, used_table.env)
    left_behind = shutil.ignore_patterns("state.lmdb", "cache")
    shutil.copytree(used_table.root, clone.root, ignore=left_behind)
    for path in _outputs(clone):
        path.unlink()

    shown = clone.status()["one"]
    assert (shown["outcome"], shown["recovery"]) == ("run", "pull_outputs")
    assert _NOT_KNOWN not in shown["reason"], "why it runs is known"
    said = clone.pivot("status").stdout + clone.pivot("status", "--explain").stdout
    assert _NOT_KNOWN not in said, "nothing is kept without a pull"

    why = list(undeclared.NO_RECORD.unknown)
    (stage,) = json.loads(clone.pivot("verify", "--allow-missing", "--json").stdout)["stages"]
    assert (stage["status"], stage["unknown"]) == ("passed", why)
    said = clone.pivot("verify", "--allow-missing").stdout
    assert f"For 1 passed stage {_NOT_KNOWN}:\n    1: {why[0]}\n" in said


# ------------------------------------------------------------------------------------------------
# The record goes where the result goes
# ------------------------------------------------------------------------------------------------


@pytest.fixture
def pushed_from(used_table: _Project, moto_services: dict[str, str]) -> _Project:
    """``used_table`` with an empty remote."""
    remote = buckets.s3_bucket(moto_services["s3"]).remote
    used_table.env.update(remote.env)
    used_table.pivot("config", "set", "remotes.origin", remote.url)
    return used_table


def _empty_checkout(project: _Project, root: pathlib.Path) -> _Project:
    """Another checkout of ``project``, with its sources and lock files and nothing else."""
    made = _Project(root, project.home, project.env)
    left_behind = shutil.ignore_patterns("state.lmdb", "cache")
    shutil.copytree(project.root, made.root, ignore=left_behind)
    for path in _outputs(made):
        path.unlink()
    return made


# How S3 answers a request that it refuses
_ACCESS_DENIED = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b"<Error><Code>AccessDenied</Code><Message>Access Denied</Message></Error>"
)


@dataclasses.dataclass
class _Remote:
    """A fresh bucket of moto behind a server of the test's own, which keeps the method and path
    of each request (``sent``), and refuses with 403 each whose method ``refused`` names with a
    piece of its path."""

    bucket: buckets.S3Bucket
    sent: list[tuple[str, str]]
    refused: set[tuple[str, str]]

    def objects(self, under: str) -> dict[str, bytes]:
        """Each object whose key begins with ``under`` in the remote's prefix, by its key."""
        client, name = self.bucket.client, self.bucket.name
        listed = client.list_objects_v2(Bucket=name, Prefix=f"cache/{under}")
        found = [item["Key"] for item in listed.get("Contents", [])]
        return {key: client.get_object(Bucket=name, Key=key)["Body"].read() for key in found}

    def asked(self, piece: str, since: int = 0, until: int | None = None) -> list[str]:
        """The method of each request of ``sent[since:until]`` whose path holds ``piece``."""
        return [method for method, path in self.sent[since:until] if piece in path]


def _drained(environ: WSGIEnvironment) -> None:
    """Read the body of the request, so that the connection can take the next one."""
    body = environ["wsgi.input"]
    if environ.get("wsgi.input_terminated"):
        body.read()
    else:
        body.read(int(environ.get("CONTENT_LENGTH") or 0))


@pytest.fixture
def remote() -> Generator[_Remote]:
    sent, refused = list[tuple[str, str]](), set[tuple[str, str]]()
    moto = werkzeug_app.DomainDispatcherApplication(werkzeug_app.create_backend_app)

    def app(environ: WSGIEnvironment, start_response: StartResponse) -> Iterable[bytes]:
        method, path = environ["REQUEST_METHOD"], environ["PATH_INFO"]
        sent.append((method, path))
        if not any(method == by and piece in path for by, piece in refused):
            return moto(environ, start_response)
        _drained(environ)
        start_response("403 Forbidden", [("Content-Type", "application/xml")])
        return [_ACCESS_DENIED]

    server = serving.make_server("127.0.0.1", 0, app, threaded=True)
    serves = threading.Thread(target=server.serve_forever, daemon=True)
    serves.start()
    try:
        yield _Remote(buckets.s3_bucket(f"http://127.0.0.1:{server.server_port}"), sent, refused)
    finally:
        server.shutdown()
        serves.join()


def _to_remote(project: _Project, remote: _Remote) -> None:
    """Make ``remote`` the project's remote ``origin``."""
    project.env.update(remote.bucket.remote.env)
    project.pivot("config", "set", "remotes.origin", remote.bucket.remote.url)


@pytest.mark.parametrize("targets", [(), ("one",)], ids=["everything", "a-stage"])
def test_pulled_result_brings_what_its_run_used(
    pushed_from: _Project, tmp_path: pathlib.Path, targets: tuple[str, ...]
) -> None:
    pushed_from.pivot("push", *targets)
    clone = _empty_checkout(pushed_from, tmp_path / "clone")
    clone.pivot("pull", *targets)

    assert clone.repro() == {}
    assert "unknown" not in clone.status()["one"], "all that its run used is known here"
    clone.write("table.yaml", "2")
    assert clone.repro() == {"one": _reason("table.yaml")}


# p/cut is mapped over p/plan's directory, and each instance reads table.yaml undeclared
_MAPPED_READS_TABLE = """
from typing import Annotated

from pivot import directory


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str) -> str:
    return entry + open("table.yaml").read()


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()))
"""


@pytest.mark.parametrize("command", ["pull", "fetch"])
def test_instances_of_a_mapped_stage_bring_what_their_runs_used_without_targets(
    project: _Project, remote: _Remote, tmp_path: pathlib.Path, command: str
) -> None:
    """A push and then a pull or fetch, with no targets: each instance's records travel too,
    though the pipeline names an instance only once expanded."""
    project.write("table.yaml", "1")
    project.write_pipeline(_MAPPED_READS_TABLE)
    assert len(project.repro()) == 3
    made = _records(project.root / ".pivot" / "cache")
    assert len(made) >= 2, "each instance's record"
    _to_remote(project, remote)
    project.pivot("push")
    clone = _empty_checkout(project, tmp_path / "clone")

    clone.pivot(command)

    assert _records(clone.root / ".pivot" / "cache") == made


@pytest.mark.parametrize("command", ["pull", "fetch", "push"])
def test_mapped_stage_that_waits_for_its_producer_is_named_as_its_records_stay_behind(
    project: _Project, remote: _Remote, tmp_path: pathlib.Path, command: str
) -> None:
    project.write("table.yaml", "1")
    project.write_pipeline(_MAPPED_READS_TABLE)
    assert len(project.repro()) == 3
    _to_remote(project, remote)
    project.pivot("push")
    clone = _empty_checkout(project, tmp_path / "clone")
    clone.write_pipeline(_MAPPED_READS_TABLE.replace('"b.txt": "b"', '"b.txt": "c"'))

    done = clone.pivot(command)

    assert "'p/cut' cannot expand" in done.stderr
    assert "records of what their runs used" in done.stderr


def test_result_of_the_remote_run_cache_brings_what_its_run_used(
    pushed_from: _Project, tmp_path: pathlib.Path
) -> None:
    pushed_from.repro("--push")
    clones = [_empty_checkout(pushed_from, tmp_path / name) for name in ("same", "changed")]
    for clone in clones:
        shutil.rmtree(clone.root / ".pivot" / "stages")
    same, changed = clones
    changed.write("table.yaml", "2")

    assert same.repro("--remote-run-cache") == {}
    assert "unknown" not in same.status()["one"]
    assert changed.repro("--remote-run-cache") == {"one": _reason("table.yaml")}


def test_checkouts_that_share_a_cache_share_what_a_run_used(
    used_table: _Project, tmp_path: pathlib.Path
) -> None:
    cache_dir = tmp_path / "shared"
    used_table.pivot("config", "set", "cache.dir", str(cache_dir))
    used_table.repro("--force")
    other = _empty_checkout(used_table, tmp_path / "other")

    assert other.repro() == {}
    other.write("table.yaml", "2")
    assert other.repro() == {"one": _reason("table.yaml")}


@pytest.fixture
def apart() -> Generator[pathlib.Path]:
    """A folder that is not in pytest's own, which lies where each name is taken for another one in
    each session."""
    with tempfile.TemporaryDirectory(prefix=".apart-", dir=pathlib.Path(__file__).parent) as folder:
        yield pathlib.Path(folder)


def test_place_beside_the_project_is_asked_of_each_checkout(
    project: _Project, apart: pathlib.Path
) -> None:
    """It lies in the git checkout of the project, so another checkout has its own."""
    project.env["PYTHONPATH"] = None  # the suite puts this folder there, as if it were installed
    first, second = apart / "first", apart / "second"
    first.mkdir()
    shutil.move(project.root / ".git", first / ".git")
    project.root = pathlib.Path(shutil.move(project.root, first / "project"))
    (first / "table.yaml").write_text("1")
    (first / "tables").mkdir()
    project.write_pipeline("""
@stage
def one(a: str) -> str:
    return a + open("../table.yaml").read() + str(os.listdir("../tables"))


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
""")
    assert set(project.repro()) == {"one"}
    shutil.copytree(first, second, ignore=shutil.ignore_patterns("state.lmdb"))
    other = _Project(second / "project", project.home, project.env)

    (first / "table.yaml").write_text("2")
    assert other.repro() == {}
    (second / "table.yaml").write_text("2")
    assert other.repro() == {"one": _reason("../table.yaml")}
    (second / "tables" / "new.txt").touch()
    assert other.repro() == {"one": _reason("../tables")}


@pytest.mark.parametrize("heard", ["everything", "not-everything"])
def test_checkouts_that_differ_in_what_a_run_used_do_not_run_it_in_turns(
    project: _Project, tmp_path: pathlib.Path, heard: str
) -> None:
    """Each of them has the record of its own run, also where something else was not heard."""
    unheard = {"everything": "", "not-everything": "    dict(os.environ)\n"}[heard]
    project.write_pipeline(
        _ONE_STAGE.format(used='str(len(os.environ["LEVEL"]))').replace(
            "    return", f"{unheard}    return"
        )
    )
    project.pivot("config", "set", "cache.dir", str(tmp_path / "shared"))
    project.env["LEVEL"] = "1"
    project.repro()
    other = _empty_checkout(project, tmp_path / "other")
    other.env = {**project.env, "LEVEL": "2"}
    assert other.repro() == {"one": _reason("the environment variable LEVEL")}

    for _turn in range(2):
        assert project.repro() == {}
        assert other.repro() == {}
    other.env["LEVEL"] = "3"
    assert other.repro() == {"one": _reason("the environment variable LEVEL")}


_NEEDS_A_HOME = """
import places
import reports


@stage
def names_the_folder(a: str) -> str:
    import places

    return a + places.FOLDER[:0]


@stage
def names_a_report(a: str) -> str:
    import reports

    return a + reports.label()


with Pipeline("p") as pipeline:
    for work in (names_the_folder, names_a_report):
        work(pipeline.input("a.txt"))
"""


@pytest.mark.parametrize("name", ["HOME", "XDG_STATE_HOME"])
def test_another_home_directory_runs_the_stages_that_get_at_what_an_import_made_of_it(
    project: _Project, tmp_path: pathlib.Path, name: str
) -> None:
    """Every stage of a project can import such a module, by way of others, and use nothing of it."""
    project.write("places.py", f"import os\n\nFOLDER = os.environ[{name!r}] + '/reports'\n")
    project.write("reports.py", "import places\n\n\ndef label() -> str:\n    return 'x'\n")
    project.write_pipeline(_NEEDS_A_HOME)
    project.pivot("config", "set", "cache.dir", str(tmp_path / "shared"))
    project.env["XDG_STATE_HOME"] = str(tmp_path / "state")
    assert project.repro().keys() == {"names_the_folder", "names_a_report"}
    other = _empty_checkout(project, tmp_path / "other")
    assert other.repro() == {}, "the same home"

    there = _empty_checkout(project, tmp_path / "there")
    there.home = tmp_path / "another-home"
    there.home.mkdir()
    there.env = {**project.env, "XDG_STATE_HOME": str(there.home / "state")}

    assert there.repro() == {"names_the_folder": "Code changed"}, "its value is another one"
    unknown = there.status()["names_a_report"]["unknown"]
    (why,) = [one for one in unknown if one.startswith(f"the environment variable {name} changed")]
    assert "only the import of places" in why


def test_variable_changed_after_a_pull_runs_the_stage_and_is_named(
    project: _Project, remote: _Remote, tmp_path: pathlib.Path
) -> None:
    project.write_pipeline(_ONE_STAGE.format(used='os.environ.get("LEVEL", "")'))
    _to_remote(project, remote)
    project.repro()
    project.pivot("push")
    clone = _empty_checkout(project, tmp_path / "clone")
    clone.pivot("pull")

    assert clone.repro() == {}
    clone.env["LEVEL"] = "2"
    assert clone.repro() == {"one": _reason("the environment variable LEVEL")}


_WAITS_FOR_THE_OTHER_CHECKOUT = """
import time


@stage
def one(a: str) -> str:
    own = open("table.yaml").read()
    came = pathlib.Path(tempfile.gettempdir(), "came")
    came.mkdir(exist_ok=True)
    (came / own).touch()
    latest = time.monotonic() + 60
    while len(os.listdir(came)) < 2 and time.monotonic() < latest:
        time.sleep(0.05)
    pathlib.Path(tempfile.gettempdir(), f"{own} waited {time.monotonic() >= latest}").touch()
    return a


with Pipeline("p") as pipeline:
    one(pipeline.input("a.txt"))
"""


def test_two_checkouts_that_run_at_once_on_one_cache_each_keep_their_result(
    project: _Project, tmp_path: pathlib.Path
) -> None:
    """Each run read another table and made the same bytes: one result, with a record of each."""
    signs = project.home / "signs"
    signs.mkdir()
    project.env["TMPDIR"] = str(signs)
    project.pivot("config", "set", "cache.dir", str(tmp_path / "shared"))
    project.write("table.yaml", "1")
    project.write_pipeline(_WAITS_FOR_THE_OTHER_CHECKOUT)
    other = _empty_checkout(project, tmp_path / "other")
    other.write("table.yaml", "2")

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        ran = list(pool.map(_Project.repro, [project, other]))
    assert [set(one) for one in ran] == [{"one"}, {"one"}]
    assert {"1 waited False", "2 waited False"} <= set(os.listdir(signs)), "each saw the other run"
    (records,) = _records(tmp_path / "shared").values()
    assert len({json.dumps(record["finds"]) for record in records}) == 2, "a record of each run"

    assert project.repro() == {}
    assert other.repro() == {}


_SENDERS = ("repro --push", "push", "pull", "repro --remote-run-cache")


@pytest.mark.parametrize(
    ("kept", "watch"),
    [(False, False), (True, False), (True, True)],
    ids=["off", "off-after-a-run-with-it-on", "on-as-control"],
)
def test_setting_off_sends_and_asks_for_no_record(
    project: _Project, remote: _Remote, tmp_path: pathlib.Path, kept: bool, watch: bool
) -> None:
    """``kept``: a run with the setting on kept a record of the result in the cache before."""
    _to_remote(project, remote)
    project.write("table.yaml", "1")
    project.write_pipeline(_ONE_STAGE.format(used='open("table.yaml").read()'))
    if kept:
        project.pivot("config", "set", "core.watch_undeclared", "true")
        assert set(project.repro()) == {"one"}
    project.pivot("config", "set", "core.watch_undeclared", str(watch).lower())
    marks = [len(remote.sent)]
    assert set(project.repro("--push", "--force")) == {"one"}
    marks.append(len(remote.sent))
    project.pivot("push")
    marks.append(len(remote.sent))
    pulled = _empty_checkout(project, tmp_path / "pulled")
    pulled.pivot("pull")
    marks.append(len(remote.sent))
    restored = _empty_checkout(project, tmp_path / "restored")
    shutil.rmtree(restored.root / ".pivot" / "stages")
    assert restored.repro("--remote-run-cache") == {}
    marks.append(len(remote.sent))

    # The result of each row, as the read of a row names it
    rows = {key: run_cache.parse_row(body) for key, body in remote.objects("ac/").items()}
    (result,) = [
        used_records.result_key(
            run_history.local_run_cache_key(key.rsplit("/", 1)[1].removesuffix(".json")),
            {output["path"]: output["hash"] for output in row["output_hashes"]},
        )
        for key, row in rows.items()
        if not isinstance(row, run_cache.RowMiss)
    ]
    spans = list(zip(_SENDERS, marks, marks[1:], strict=False))
    assert all(until > since for _, since, until in spans), "the server saw each command"
    asked = {sender: bool(remote.asked(result, since, until)) for sender, since, until in spans}
    assert asked == dict.fromkeys(_SENDERS, watch)
    checkouts = (project, pulled, restored)
    folders = [one.root / ".pivot" / "cache" / used_records.USED_DIR for one in checkouts]
    assert [folder.exists() for folder in folders] == [kept or watch, watch, watch]


@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_failed_request_for_a_record_fails_push_and_names_the_stage(
    used_table: _Project, remote: _Remote, method: str
) -> None:
    _to_remote(used_table, remote)
    (result,) = _records(used_table.root / ".pivot" / "cache")
    remote.refused.add((method, result))

    done = used_table.pivot("push", exit_code=None)
    assert method in remote.asked(result), "the remote refused the request"
    assert done.returncode != 0, done.stdout + done.stderr
    assert "what the run of p/one used" in done.stdout + done.stderr


def test_failed_read_of_a_record_fails_pull_and_names_the_stage(
    used_table: _Project, remote: _Remote, tmp_path: pathlib.Path
) -> None:
    _to_remote(used_table, remote)
    used_table.pivot("push")
    (result,) = _records(used_table.root / ".pivot" / "cache")
    clone = _empty_checkout(used_table, tmp_path / "clone")
    remote.refused.add(("GET", result))

    done = clone.pivot("pull", exit_code=None)
    assert "GET" in remote.asked(result), "the remote refused the request"
    assert done.returncode != 0, done.stdout + done.stderr
    assert "what the run of p/one used" in done.stdout + done.stderr


def test_failed_read_of_a_record_makes_its_row_a_miss_and_the_stage_runs(
    used_table: _Project, remote: _Remote, tmp_path: pathlib.Path
) -> None:
    _to_remote(used_table, remote)
    used_table.pivot("push", "--remote-run-cache")
    (result,) = _records(used_table.root / ".pivot" / "cache")
    clone = _empty_checkout(used_table, tmp_path / "clone")
    shutil.rmtree(clone.root / ".pivot" / "stages")
    remote.refused.add(("GET", result))

    assert set(clone.repro("--remote-run-cache")) == {"one"}
    assert "GET" in remote.asked(result), "the remote refused the request"


def test_no_commit_leaves_no_record(project: _Project) -> None:
    project.write("table.yaml", "1")
    project.write_pipeline(_ONE_STAGE.format(used='open("table.yaml").read()'))
    project.repro("--no-commit")
    project.pivot("commit")
    project.write("table.yaml", "2")

    assert project.repro() == {}


def test_run_with_the_setting_off_leaves_the_record(used_table: _Project) -> None:
    used_table.pivot("config", "set", "core.watch_undeclared", "false")
    used_table.write("table.yaml", "2")
    assert used_table.repro() == {}, "nothing is asked"
    used_table.write("table.yaml", "1")
    assert set(used_table.repro("--force")) == {"one"}, "it makes the same result again"

    used_table.pivot("config", "set", "core.watch_undeclared", "true")
    used_table.write("table.yaml", "3")
    assert used_table.repro() == {"one": _reason("table.yaml")}
    assert used_table.repro() == {}


# ------------------------------------------------------------------------------------------------
# A result that a person vouched for in another checkout
# ------------------------------------------------------------------------------------------------

# What checkout A has first, what checkout B has as it vouches, and what A has then
_VALUES = ("made-up-value-one", "made-up-value-two", "made-up-value-three")


def _table(project: _Project, value: str) -> None:
    project.write("table.yaml", value)


def _level(project: _Project, value: str) -> None:
    project.env["LEVEL"] = value


def _beside(project: _Project, root: pathlib.Path) -> _Project:
    """Another checkout of ``project``, with its outputs and an environment of its own, and
    without its state and its cache in ``.pivot``."""
    made = _Project(root, project.home, dict(project.env))
    shutil.copytree(project.root, made.root, ignore=shutil.ignore_patterns("state.lmdb", "cache"))
    return made


def _answers(use: UndeclaredUse) -> dict[str, object]:
    return {json.dumps(find["question"]): find["answer"] for find in use["finds"]}


@pytest.mark.parametrize(
    ("used", "set_to", "name"),
    [
        pytest.param('open("table.yaml").read()', _table, "table.yaml", id="a-file"),
        pytest.param(
            'os.environ.get("LEVEL", "")[:0]',
            _level,
            "the environment variable LEVEL",
            id="a-variable",
        ),
    ],
)
def test_result_vouched_for_in_another_checkout_of_the_cache_runs_where_it_changed(
    project: _Project,
    tmp_path: pathlib.Path,
    used: str,
    set_to: Callable[[_Project, str], None],
    name: str,
) -> None:
    """B vouches for A's result with another value (``pivot commit``). Its record asks A's
    questions, with B's answers: so it keeps the result in B, and tells A of no change."""
    shared = tmp_path / "shared"
    project.pivot("config", "set", "cache.dir", str(shared))
    set_to(project, _VALUES[0])
    project.write_pipeline(_ONE_STAGE.format(used=used))
    assert set(project.repro()) == {"one"}
    other = _beside(project, tmp_path / "other")
    set_to(other, _VALUES[1])
    other.pivot("commit", "p/one")

    (records,) = _records(shared).values()
    vouched, made = records
    assert vouched["unheard"] == [used_records.NOBODY_WATCHED]
    assert _answers(vouched).keys() == _answers(made).keys(), "the questions of A's record"
    assert _answers(vouched) != _answers(made), "with B's answers"
    below = shared / used_records.USED_DIR
    kept = {str(path): path.read_bytes() for path in below.rglob("*") if path.is_file()}
    assert [_holding(kept, value) for value in _VALUES] == [[], [], []], "digests alone"

    assert other.repro() == {}, "B's own record"
    assert other.status()["one"]["unknown"] == [used_records.NOBODY_WATCHED]
    assert project.repro() == {}, "A's own record heard everything"
    set_to(project, _VALUES[2])
    assert project.repro() == {"one": _reason(name)}


def test_result_vouched_for_in_another_checkout_comes_with_a_pull_and_runs_where_it_changed(
    project: _Project, remote: _Remote, tmp_path: pathlib.Path
) -> None:
    """As ``test_result_vouched_for_in_another_checkout_of_the_cache_runs_where_it_changed``, with
    a cache of each checkout and a remote between them."""
    _to_remote(project, remote)
    _table(project, _VALUES[0])
    project.write_pipeline(_ONE_STAGE.format(used='open("table.yaml").read()'))
    assert set(project.repro()) == {"one"}
    project.pivot("push")
    other = _beside(project, tmp_path / "other")
    other.pivot("pull")
    _table(other, _VALUES[1])
    other.pivot("commit", "p/one")
    other.pivot("push")
    project.pivot("pull")

    assert other.repro() == {}, "B's own record"
    assert other.status()["one"]["unknown"] == [used_records.NOBODY_WATCHED]
    assert project.repro() == {}, "A's own record heard everything"
    _table(project, _VALUES[2])
    assert project.repro() == {"one": _reason("table.yaml")}


# ------------------------------------------------------------------------------------------------
# No value of a variable goes into a record
# ------------------------------------------------------------------------------------------------

# Made up for these tests: a variable that the stage asks for, and one that nobody asks for
_TOKEN = ("SERVICE_TOKEN", "made-up-token-of-a-test-0f1e2d3c")
_UNASKED = ("MADE_UP_UNASKED_VARIABLE", "made-up-value-that-nobody-asks-for-9a8b")
_ON_A_COMMAND_LINE = (
    'subprocess.run(["./tool", "--token=" + os.environ["SERVICE_TOKEN"]], capture_output=True,'
    " text=True).stdout"
)


def _script_tool(project: _Project) -> None:
    """``tool``, a script that prints ``table.yaml``: its shell is heard."""
    project.write("tool", "#!/bin/sh\ncat table.yaml\n").chmod(0o755)


def _files(files: dict[str, str]) -> Callable[[_Project], object]:
    return lambda project: [project.write(path, text) for path, text in files.items()]


def _forms(value: str) -> list[bytes]:
    """``value`` as it is, in base64 and in hex."""
    plain = value.encode()
    return [plain, base64.b64encode(plain), plain.hex().encode()]


def _holding(kept: dict[str, bytes], value: str) -> list[str]:
    """The name of each of ``kept`` whose bytes hold ``value`` in one of its ``_forms``."""
    forms = _forms(value)
    return sorted(name for name, body in kept.items() if any(form in body for form in forms))


def _kept_records(project: _Project, remote: _Remote) -> dict[str, bytes]:
    """Each file below the cache's folder of records and each object below the remote's ``ac/``,
    by its path or key."""
    below = project.root / ".pivot" / "cache" / used_records.USED_DIR
    files = {str(path): path.read_bytes() for path in below.rglob("*") if path.is_file()}
    return files | remote.objects("ac/")


def _planted(project: _Project, remote: _Remote) -> list[str]:
    """A record in the cache and one on the remote for each of ``_forms`` of the token, under the
    name of the variable that nobody asks for. Returns their paths and keys."""
    folder = project.root / ".pivot" / "cache" / used_records.USED_DIR / "ff" / ("f" * 62)
    folder.mkdir(parents=True)
    planted = list[str]()
    for number, form in enumerate(_forms(_TOKEN[1])):
        find = UndeclaredFind(
            question={"variable": _UNASKED[0]}, answer=form.decode(), carried=False
        )
        use = UndeclaredUse(result="f" * 64, outputs=[], made="", finds=[find], unheard=[])
        body = used_records.to_bytes([use])
        (folder / f"{number}.json").write_bytes(body)
        key = f"cache/ac/planted/{number}.json"
        remote.bucket.client.put_object(Bucket=remote.bucket.name, Key=key, Body=body)
        planted += [str(folder / f"{number}.json"), key]
    return sorted(planted)


def _unplanted(project: _Project, remote: _Remote) -> None:
    """Remove what ``_planted`` put in place."""
    shutil.rmtree(project.root / ".pivot" / "cache" / used_records.USED_DIR / "ff")
    for number in range(len(_forms(_TOKEN[1]))):
        key = f"cache/ac/planted/{number}.json"
        remote.bucket.client.delete_object(Bucket=remote.bucket.name, Key=key)


@pytest.mark.parametrize(
    ("used", "prepare", "named"),
    [
        pytest.param('os.environ["SERVICE_TOKEN"][:0]', _files({}), [_TOKEN[0]], id="by-its-name"),
        pytest.param("str(len(dict(os.environ)))[:0]", _files({}), [], id="all-at-once"),
        pytest.param(
            'subprocess.check_output(["sh", "token.sh"], text=True)',
            _files({"token.sh": 'test -n "$SERVICE_TOKEN" && echo given'}),
            [_TOKEN[0]],
            id="in-a-script",
        ),
        pytest.param(_ON_A_COMMAND_LINE, _script_tool, [_TOKEN[0]], id="on-a-command-line"),
        pytest.param(
            _ON_A_COMMAND_LINE,
            _static_tool,
            [_TOKEN[0]],
            id="on-the-command-line-of-a-program-nobody-hears",
        ),
    ],
)
def test_record_in_the_cache_and_on_the_remote_holds_no_value_of_a_variable(
    project: _Project,
    remote: _Remote,
    used: str,
    prepare: Callable[[_Project], object],
    named: list[str],
) -> None:
    """It names the variables that the stage's code or script asked for, and holds no value."""
    prepare(project)
    project.write("table.yaml", "1")
    project.write_pipeline(_ONE_STAGE.format(used=used))
    project.env.update(dict([_TOKEN, _UNASKED]))
    _to_remote(project, remote)
    assert set(project.repro("--push")) == {"one"}
    project.pivot("push")

    planted = _planted(project, remote)
    with_planted = _kept_records(project, remote)
    assert _holding(with_planted, _TOKEN[1]) == planted, "the search finds each form"
    assert _holding(with_planted, _UNASKED[0]) == planted, "the search finds the name"
    _unplanted(project, remote)

    kept = _kept_records(project, remote)
    ((result, (use,)),) = _records(project.root / ".pivot" / "cache").items()
    assert len([name for name in kept if result[2:] in name]) == 2, "the record here and there"
    assert _holding(kept, _TOKEN[1]) == []
    assert _holding(kept, _UNASKED[1]) == []
    assert _holding(kept, _UNASKED[0]) == [], "never the whole environment"
    questions = [find["question"] for find in use["finds"]]
    assert [question["variable"] for question in questions if "variable" in question] == named


# ------------------------------------------------------------------------------------------------
# Where nobody can watch
# ------------------------------------------------------------------------------------------------


def test_watch_that_cannot_start_is_said_once(project: _Project) -> None:
    blank = project.home / "with blank"
    blank.mkdir()
    project.env["TMPDIR"] = str(blank)
    project.write("data/raw/b.txt", "1")
    project.write_pipeline(_A_MAKES_WHAT_B_READS)

    done = project.pivot("repro")
    assert (done.stdout + done.stderr).count("core.watch_undeclared") == 1
    assert len(_outputs(project)) == 2
    assert os.listdir(blank) == [], "nothing is left behind"


def test_library_that_no_worker_can_load_is_said_once(project: _Project) -> None:
    project.pivot("config", "set", "core.max_workers", "2")
    patch = project.home / "patch"
    patch.mkdir()
    (patch / "sitecustomize.py").write_text(
        "import incremental_python\nincremental_python.watch_library = lambda: b'no library'\n"
    )
    project.env["PYTHONPATH"] = str(patch)
    project.write("data/raw/b.txt", "1")
    project.write_pipeline(_TWO_THAT_USE_NOTHING)

    done = project.pivot("repro")
    assert (done.stdout + done.stderr).count("core.watch_undeclared is on") == 1
    shown = project.status()
    assert ["unknown" in shown[name] for name in ("a", "b")] == [True, True]
