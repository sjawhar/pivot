"""The interpreter that confirms where a worker imports each module (`import_origin`
`.report_worker_origins`, started by `loaded_source._confirm`): a name's origin and its note as
unmodelled come from its own package's import, deferred loads run, whichever names it is asked
with; and the refusal of a held module that such a note leaves unconfirmed
(`loaded_source.check_worker_imports`)."""

import importlib
import pathlib
import sys

import pytest

from pivot import exceptions, fingerprint, import_origin, loaded_source, view_finder

# Every interpreter the test starts loads `.py` files of the directory `noted` through `OwnData`,
# whose `get_data` is its own, so the overlay notes each module it loads there.
_NOTED_HOOK = """\
import importlib.machinery
import os
import sys


class OwnData(importlib.machinery.SourceFileLoader):
    def get_data(self, path):
        with open(path, "rb") as opened:
            return opened.read()


_table = importlib.machinery.FileFinder.path_hook((OwnData, [".py"]))
_TAKEN = os.path.realpath({taken!r})


def _taken(path):
    if os.path.realpath(path) != _TAKEN:
        raise ImportError("a path entry this hook does not take", path=path)
    return _table(path)


sys.path_hooks.insert(0, _taken)
sys.path_importer_cache.pop({taken!r}, None)
"""


def _helper_tree(
    root: pathlib.Path, files: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of `files`, by its path below `root`, beside the directories `noted`, whose `.py`
    files every interpreter the test starts loads through `OwnData`, and `library`, a plain
    directory, both on the program's `sys.path`."""
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    for directory in ("noted", "library", "startup"):
        (root / directory).mkdir(exist_ok=True)
    (root / "startup" / "sitecustomize.py").write_text(
        _NOTED_HOOK.format(taken=str(root / "noted"))
    )
    monkeypatch.setenv("PYTHONPATH", str(root / "startup"))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "path", [str(root / "library"), str(root / "noted"), *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())


def _helper_confirmed(names: list[str]) -> dict[str, import_origin.Origin | None]:
    """The origin a new confirming interpreter, asked `names` in that order, gives each."""
    loaded_source._confirmed.clear()
    reports, failure = loaded_source._confirm(names, view_finder.OverlayRecords({}, (), None), None)
    assert failure is None
    return {name: origin for name, (origin, _started) in reports.items()}


@pytest.mark.parametrize(
    ("init", "reaches"),
    [
        pytest.param("import vr_nb\n", True, id="its-init-imports-the-noted-package"),
        pytest.param("import json\n", False, id="its-init-imports-a-library-control"),
    ],
)
def test_a_names_note_does_not_depend_on_the_names_asked_before_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, init: str, reaches: bool
) -> None:
    """`vr_nb`'s loader is noted wherever it loads. Where `vr_nc`'s `__init__` imports it,
    `vr_nc.z` is unmodelled with `vr_nb`'s note, whether the interpreter imported `vr_nb` first
    for `vr_nb.y` (so `vr_nc`'s import takes it from `sys.modules`) or loaded it in `vr_nc`'s
    import; where that `__init__` imports a library module, `vr_nc.z` is its file in either
    order."""
    root = tmp_path.resolve()
    _helper_tree(
        root,
        {
            "noted/vr_nb/__init__.py": "",
            "noted/vr_nb/y.py": "VALUE = 1\n",
            "library/vr_nc/__init__.py": init,
            "library/vr_nc/z.py": "VALUE = 1\n",
        },
        monkeypatch,
    )

    noted_first = _helper_confirmed(["vr_nb.y", "vr_nc.z"])
    package_first = _helper_confirmed(["vr_nc.z", "vr_nb.y"])

    noted = noted_first["vr_nb.y"]
    assert noted is not None and noted[0] == "unmodelled", noted
    assert "module 'vr_nb' loads through" in noted[1]
    assert package_first == noted_first
    assert noted_first["vr_nc.z"] == (
        noted if reaches else ("file", str(root / "library" / "vr_nc" / "z.py"))
    )


_LOAD_HELPER = "import importlib\n\n\ndef load(name):\n    return importlib.import_module(name)\n"


@pytest.mark.parametrize(
    ("files", "other", "lone"),
    [
        pytest.param(
            {
                "noted/vr_hn.py": "VALUE = 1\n",
                "library/vr_hh.py": _LOAD_HELPER,
                "library/vr_ha/__init__.py": "import vr_hh\nvr_hh.load('vr_hn')\n",
                "library/vr_ha/x.py": "VALUE = 1\n",
                "library/vr_hc/__init__.py": "import vr_hh\n",
                "library/vr_hc/z.py": "VALUE = 1\n",
            },
            "vr_ha.x",
            "vr_hc.z",
            id="a-helper-module-both-import-loads-it-for-the-other",
        ),
        pytest.param(
            {
                "noted/vr_gp/__init__.py": "",
                "noted/vr_gp/data.txt": "held\n",
                "library/vr_ga/__init__.py": "import pkgutil\n",
                "library/vr_ga/x.py": "VALUE = 1\n",
                "library/vr_gc/__init__.py": (
                    "import pkgutil\nDATA = pkgutil.get_data('vr_gp', 'data.txt')\n"
                ),
                "library/vr_gc/y.py": "VALUE = 1\n",
            },
            "vr_gc.y",
            "vr_ga.x",
            id="pkgutil-reads-a-data-file-for-the-other",
        ),
    ],
)
def test_a_note_reaches_a_name_only_through_its_own_packages_import(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    other: str,
    lone: str,
) -> None:
    """`other`'s package loads a module through a loader Pivot cannot measure, by a module that
    `lone`'s package imports too (a helper calling `importlib.import_module`, or `pkgutil`
    reading a data file), where `lone`'s own import loads nothing so. `lone` is its file
    whether its interpreter was asked `other` first or not."""
    root = tmp_path.resolve()
    _helper_tree(root, files, monkeypatch)

    both = _helper_confirmed([other, lone])
    alone = _helper_confirmed([lone])

    noted = both[other]
    assert noted is not None and noted[0] == "unmodelled", noted
    package, _, module = lone.rpartition(".")
    assert both[lone] == alone[lone] == ("file", str(root / "library" / package / f"{module}.py"))


def test_a_package_is_searched_in_the_path_its_own_import_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vr_pa`'s `__init__` puts the directory `shadow` first on `vr_pb.__path__`. `vr_pb.m` is
    searched in the path `vr_pb`'s own import leaves, whether its interpreter was asked `vr_pa.x`
    first or not, as a later check asks it alone."""
    root = tmp_path.resolve()
    shadow = root / "shadow"
    _helper_tree(
        root,
        {
            "library/vr_pa/__init__.py": (
                f"import vr_pb\nvr_pb.__path__.insert(0, {str(shadow)!r})\n"
            ),
            "library/vr_pa/x.py": "VALUE = 1\n",
            "library/vr_pb/__init__.py": "",
            "library/vr_pb/m.py": "VALUE = 1\n",
            "shadow/m.py": "VALUE = 2\n",
        },
        monkeypatch,
    )

    both = _helper_confirmed(["vr_pa.x", "vr_pb.m"])
    alone = _helper_confirmed(["vr_pb.m"])

    assert both["vr_pa.x"] == ("file", str(root / "library" / "vr_pa" / "x.py"))
    assert both["vr_pb.m"] == alone["vr_pb.m"] == ("file", str(root / "library" / "vr_pb" / "m.py"))


# Appended to the startup file: the directory `lazy` loads `.py` files through `LazyLoader` around
# the loader `{loader}`, so a package there runs its `__init__` at its first attribute read.
_LAZY_HOOK = """
import importlib.util


class OwnCode(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        with open(self.path, "rb") as opened:
            return compile(opened.read(), self.path, "exec")


_lazy = importlib.machinery.FileFinder.path_hook(
    (importlib.util.LazyLoader.factory({loader}), [".py"])
)
_LAZY = os.path.realpath({taken!r})


def _deferred(path):
    if os.path.realpath(path) != _LAZY:
        raise ImportError("a path entry this hook does not take", path=path)
    return _lazy(path)


sys.path_hooks.insert(0, _deferred)
sys.path_importer_cache.pop({taken!r}, None)
"""


@pytest.mark.parametrize(
    ("loader", "noted"),
    [
        pytest.param("OwnCode", True, id="its-code-read-with-open"),
        pytest.param(
            "importlib.machinery.SourceFileLoader", False, id="pythons-source-loader-control"
        ),
    ],
)
def test_a_package_whose_load_is_deferred_is_judged_by_the_load_a_worker_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, loader: str, noted: bool
) -> None:
    """Package `vr_lz` loads through `LazyLoader`, which runs its `__init__` at the first read of
    one of its attributes, as a worker's import of `vr_lz.m` reads its `__path__`. Where the
    loader `LazyLoader` wraps makes the code from a read with `open`, `vr_lz.m` is unmodelled,
    naming that loader; around Python's source loader, it is its file."""
    root = tmp_path.resolve()
    _helper_tree(
        root,
        {"lazy/vr_lz/__init__.py": "VALUE = 1\n", "lazy/vr_lz/m.py": "VALUE = 1\n"},
        monkeypatch,
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_LAZY_HOOK.format(loader=loader, taken=str(root / "lazy")))
    monkeypatch.setattr(sys, "path", [str(root / "lazy"), *sys.path])

    origin = _helper_confirmed(["vr_lz.m"])["vr_lz.m"]

    if noted:
        assert origin is not None and origin[0] == "unmodelled", origin
        assert "module 'vr_lz' loads through sitecustomize.OwnCode" in origin[1]
    else:
        assert origin == ("file", str(root / "lazy" / "vr_lz" / "m.py"))


# Appended to the startup file: the pid of the process its startup ran in, which a forked copy
# of that process does not share.
_STARTUP_MARK = """
STARTED = os.getpid()
"""

# Appended to the startup file after the mark: a thread left waiting on a lock it never gets.
_STARTUP_THREAD = """
import threading

_held = threading.Lock()
_held.acquire()
threading.Thread(target=_held.acquire, daemon=True).start()
"""


@pytest.mark.parametrize(
    ("startup_thread", "path"),
    [
        pytest.param(False, "copy", id="one-thread-forks-a-copy"),
        pytest.param(True, "started", id="a-startup-thread-starts-a-new-interpreter"),
    ],
)
def test_a_package_is_confirmed_apart_whatever_threads_its_interpreter_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, startup_thread: bool, path: str
) -> None:
    """`vr_ta`'s `__init__` starts a thread and marks whether it runs in a copy forked after
    startup (`copy`) or in a process whose own startup ran (`started`). Asked `vr_ta.x` before
    `vr_tb.m`, each name gets the answer it gets asked alone. With one thread after startup,
    `vr_ta` is imported in a forked copy; with a thread startup left running, a fork could copy a
    lock that thread holds, so `vr_ta` is imported in a new interpreter instead."""
    root = tmp_path.resolve()
    mark = root / "mark"
    _helper_tree(
        root,
        {
            "library/vr_ta/__init__.py": (
                "import os\nimport sitecustomize\nimport threading\n\n"
                + "threading.Thread(target=threading.Event().wait, daemon=True).start()\n"
                + f"with open({str(mark)!r}, 'w') as marked:\n"
                + "    marked.write('copy' if sitecustomize.STARTED != os.getpid() else 'started')\n"
            ),
            "library/vr_ta/x.py": "VALUE = 1\n",
            "library/vr_tb/__init__.py": "",
            "library/vr_tb/m.py": "VALUE = 1\n",
        },
        monkeypatch,
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_STARTUP_MARK + (_STARTUP_THREAD if startup_thread else ""))

    both = _helper_confirmed(["vr_ta.x", "vr_tb.m"])
    marked = mark.read_text()
    alone = {name: _helper_confirmed([name])[name] for name in ("vr_ta.x", "vr_tb.m")}

    assert marked == path
    assert (
        both
        == alone
        == {
            "vr_ta.x": ("file", str(root / "library" / "vr_ta" / "x.py")),
            "vr_tb.m": ("file", str(root / "library" / "vr_tb" / "m.py")),
        }
    )


@pytest.mark.parametrize(
    "noted",
    [
        pytest.param(True, id="a-loader-pivot-cannot-measure"),
        pytest.param(False, id="pythons-own-loader-control"),
    ],
)
def test_a_refusal_left_unconfirmed_by_a_loader_can_be_resolved_by_loading_through_python(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, noted: bool
) -> None:
    """The program holds `vr_nm.y` from `program`. A plain spec lookup finds `noted/vr_nm/y.py`,
    but importing its package extends the search path to `program`. A loader Pivot cannot
    measure leaves that confirmation unmodelled and the check refuses, naming the loader.
    Replacing that loader with Python's own source loader lets the confirming import see the
    held module's file and accept it. Python's own loader from the outset is the control."""
    root = tmp_path.resolve()
    for directory, value in (("program", 1), ("noted", 2)):
        (root / directory / "vr_nm").mkdir(parents=True)
        (root / directory / "vr_nm" / "__init__.py").write_text(
            f"__path__.insert(0, {str(root / 'program' / 'vr_nm')!r})\n"
        )
        (root / directory / "vr_nm" / "y.py").write_text(f"VALUE = {value}\n")
    startup = root / "startup"
    startup.mkdir()
    if noted:
        (startup / "sitecustomize.py").write_text(_NOTED_HOOK.format(taken=str(root / "noted")))
    monkeypatch.setenv("PYTHONPATH", str(startup))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    library = list(sys.path)
    monkeypatch.setattr(sys, "path", [str(root / "program"), *library])
    importlib.invalidate_caches()
    try:
        held = {name: importlib.import_module(name) for name in ("vr_nm", "vr_nm.y")}
        monkeypatch.setattr(loaded_source, "_held", held)
        monkeypatch.setattr(sys, "path", [str(root / "noted"), *library])
        monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
        monkeypatch.setattr(loaded_source, "_confirmed_held", type(loaded_source._confirmed_held)())
        if noted:
            with (
                pytest.raises(exceptions.StageDefinitionError) as raised,
                fingerprint.stage_fingerprint_scope("p/s", None),
            ):
                loaded_source.check_worker_imports({"module:vr_nm.y": ""}, ())
            message = str(raised.value)
            assert "module 'vr_nm' loads through sitecustomize.OwnData" in message
            assert "Python's own file loaders" in message.partition("Fix: ")[2]
            (startup / "sitecustomize.py").write_text("")
            loaded_source._confirmed.clear()
        with fingerprint.stage_fingerprint_scope("p/s", None):
            loaded_source.check_worker_imports({"module:vr_nm.y": ""}, ())
    finally:
        for name in ("vr_nm.y", "vr_nm"):
            sys.modules.pop(name, None)
