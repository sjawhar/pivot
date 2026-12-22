"""The interpreter that confirms where a worker imports each module (`import_origin`
`.report_worker_origins`, started by `loaded_source._confirm`): a name's origin and its note as
unmodelled come from its own package's import, deferred loads run, whichever names it is asked
with; a module startup imports, and each `.pth` file startup reads, is found as the run's
earlier writes leave the disk; and the refusal of a held module that such a note leaves
unconfirmed (`loaded_source.check_worker_imports`). The processes it starts for each package are
covered in `test_import_origin_processes.py`."""

import ast
import importlib
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import pkgutil
import site
import stat
import subprocess
import sys
from typing import TYPE_CHECKING, cast

import pytest
import xxhash

from pivot import (
    exceptions,
    fingerprint,
    import_origin,
    loaded_source,
    origin_processes,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot.storage import cache
from tests import editable_finders

if TYPE_CHECKING:
    from collections.abc import Callable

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


def _helper_confirmed(
    names: list[str], changes: view_finder.OverlayRecords | None = None
) -> dict[str, import_origin.Origin | None]:
    """The origin a new confirming interpreter, asked `names` in that order, gives each, reading
    the run's earlier writes as `changes` gives them (None: the run's own, on the disk)."""
    loaded_source._confirmed.clear()
    reports, failure = loaded_source._confirm(
        names, changes or view_finder.OverlayRecords({}, (), None), None
    )
    assert failure is None
    return {name: origin for name, (origin, _started) in reports.items()}


def _helper_restored(
    root: pathlib.Path, waits: "dict[pathlib.Path, Callable[[], object]]"
) -> view_finder.OverlayRecords:
    """The records of a prediction whose earlier writes restore each file of `waits` from an
    object only the run's download publishes, whose bytes Pivot gives once that file's wait
    returns."""
    digests = {file: xxhash.xxh64(file.read_bytes()).hexdigest() for file in waits}
    objects = {digests[file]: (file.read_bytes(), wait) for file, wait in waits.items()}

    def read_object(digest: str) -> bytes:
        data, wait = objects[digest]
        wait()
        return data

    published = cache.Published(root / "cache", read_object=read_object)
    published.add_row(list(objects), {})
    return view_finder.OverlayRecords(
        {
            str(file): restored_records.record(0o100444, restored_records.digest_payload(digest))
            for file, digest in digests.items()
        },
        (),
        view_finder.ObjectBytes(published, frozenset(objects)),
    )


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


_RAISING_INIT = "__path__.append('elsewhere')\nraise RuntimeError('init fails')\n"


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "deferred-by-lazyloader"])
def test_a_package_whose_init_raises_leaves_its_names_unknown_eager_or_deferred(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, lazy: bool
) -> None:
    """`vr_rd`'s `__init__` extends its `__path__`, then raises, so a worker's `import vr_rd.m`
    raises. `vr_rd.m` is unknown, naming that error, whether `vr_rd` loads eagerly or through
    `LazyLoader`, whose run of `__init__` leaves the module half run and readable."""
    root = tmp_path.resolve()
    directory = "lazy" if lazy else "library"
    _helper_tree(
        root,
        {f"{directory}/vr_rd/__init__.py": _RAISING_INIT, f"{directory}/vr_rd/m.py": "VALUE = 1\n"},
        monkeypatch,
    )
    if lazy:
        with (root / "startup" / "sitecustomize.py").open("a") as startup:
            startup.write(
                _LAZY_HOOK.format(
                    loader="importlib.machinery.SourceFileLoader", taken=str(root / "lazy")
                )
            )
        monkeypatch.setattr(sys, "path", [str(root / "lazy"), *sys.path])

    assert _helper_confirmed(["vr_rd.m"]) == {"vr_rd.m": ("unknown", "RuntimeError: init fails")}


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "deferred-by-lazyloader"])
def test_the_reporter_in_this_process_leaves_a_raising_packages_names_unknown(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, lazy: bool
) -> None:
    """`import_origin.report_worker_origins`, made in this process and importing there
    (`import_origin.HERE`), for `vr_re.m`, whose package's `__init__` extends its `__path__`, then
    raises: unknown, naming that error, whether `vr_re` loads eagerly or through `LazyLoader`."""
    entry = tmp_path.resolve() / "entry"
    (entry / "vr_re").mkdir(parents=True)
    (entry / "vr_re" / "__init__.py").write_text(_RAISING_INIT)
    (entry / "vr_re" / "m.py").write_text("VALUE = 1\n")
    monkeypatch.setattr(sys, "path_hooks", list(sys.path_hooks))
    if lazy:
        # Typeshed types `factory` as taking a loader, where it takes a loader class.
        factory = cast(
            "Callable[[type], type[importlib.machinery.SourceFileLoader]]",
            importlib.util.LazyLoader.factory,
        )
        loader = factory(importlib.machinery.SourceFileLoader)
        sys.path_hooks.insert(0, importlib.machinery.FileFinder.path_hook((loader, [".py"])))
    stdin = "\0".join(
        [
            import_origin.HERE,
            "1",
            "vr_re.m",
            *import_origin.environment_fields({}),
            *restored_records.fields({}, None),
            str(entry),
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(os.fsencode(stdin))))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(
        importlib.machinery.PathFinder,
        "_path_importer_cache",
        vars(importlib.machinery.PathFinder)["_path_importer_cache"],
    )
    monkeypatch.setattr(pkgutil, "extend_path", pkgutil.extend_path)
    read_fd, write_fd = os.pipe()
    try:
        import_origin.report_worker_origins(
            write_fd, restored_load, restored_records, path_walk, restored_archive, origin_processes
        )
    finally:
        for name in ("vr_re", "vr_re.m"):
            sys.modules.pop(name, None)
    with os.fdopen(read_fd) as report:
        envelope = cast("dict[str, object]", ast.literal_eval(report.read()))

    assert envelope["origins"] == {"vr_re.m": (("unknown", "RuntimeError: init fails"), False)}


# Appended to the startup file: module `vr_ns` imported from the search path entry `entry`.
_STARTUP_IMPORT = """
sys.path.append({entry!r})
import vr_ns
"""


@pytest.mark.parametrize("kind", ["namespace", "file"])
def test_a_module_startup_imports_is_found_as_the_runs_earlier_writes_leave_its_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Startup imports `vr_ns`, a namespace package or a module file, from the search path entry
    `link`, a link to `old`, which the run's earlier writes point at `new`; both hold `vr_ns`.
    A prediction's startup finds the module where the run's does, in `new`: through the link
    as those writes leave it."""
    root = tmp_path.resolve()
    _helper_tree(root, {}, monkeypatch)
    for directory in ("old", "new"):
        if kind == "namespace":
            (root / directory / "vr_ns").mkdir(parents=True)
        else:
            (root / directory).mkdir()
            (root / directory / "vr_ns.py").write_text("VALUE = 1\n")
    link = root / "link"
    link.symlink_to(root / "old")
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_STARTUP_IMPORT.format(entry=str(link)))
    monkeypatch.setattr(sys, "path", [*sys.path, str(link)])
    predicted = view_finder.OverlayRecords(
        {str(link): restored_records.record(stat.S_IFLNK | 0o777, link=str(root / "new"))},
        (),
        None,
    )

    prediction, failure = loaded_source._confirm(["vr_ns"], predicted, None)
    link.unlink()
    link.symlink_to(root / "new")
    run, run_failure = loaded_source._confirm(
        ["vr_ns"], view_finder.OverlayRecords({}, (), None), None
    )

    assert (failure, run_failure) == (None, None)
    placed = root / "new" / ("vr_ns" if kind == "namespace" else "vr_ns.py")
    assert prediction["vr_ns"] == run["vr_ns"] == ((kind, str(placed)), True)


# Appended to the startup file: the site directory `sites`, whose `.pth` files startup reads,
# then an import of `vr_px`, which a path entry of one of them makes possible.
_STARTUP_SITE = """
import site

site.addsitedir({sites!r})
try:
    import vr_px
except ImportError:
    pass
"""


@pytest.mark.parametrize("name", ["vr_px", "vr_pi"], ids=["path-entry", "import-line"])
def test_a_pth_file_the_runs_writes_add_is_read_by_startup_as_the_run_reads_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The run's earlier writes add `vr_extra.pth` to the site directory `sites` that startup
    adds: a path entry to `extra`, from which startup then imports `vr_px`, or an import line
    that imports `vr_pi` from `extra`. A prediction's startup lists that directory and reads
    that `.pth` file as the run's does, so the module is startup's, from `extra`, in both."""
    root = tmp_path.resolve()
    extra = root / "extra"
    _helper_tree(
        root, {"extra/vr_px.py": "VALUE = 1\n", "extra/vr_pi.py": "VALUE = 1\n"}, monkeypatch
    )
    sites = root / "sites"
    sites.mkdir()
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_STARTUP_SITE.format(sites=str(sites)))
    pth = sites / "vr_extra.pth"
    if name == "vr_px":
        text = f"{extra}\n"
    else:
        text = f"import sys; sys.path.append({str(extra)!r}); import vr_pi\n"
    pth.write_text(text)
    predicted = _helper_restored(root, {pth: lambda: None})
    pth.unlink()

    prediction, failure = loaded_source._confirm([name], predicted, None)
    pth.write_text(text)
    loaded_source._confirmed.clear()
    run, run_failure = loaded_source._confirm(
        [name], view_finder.OverlayRecords({}, (), None), None
    )

    assert (failure, run_failure) == (None, None)
    assert prediction == run == {name: (("file", str(extra / f"{name}.py")), True)}


def test_a_module_startup_imports_through_an_editable_finder_startup_installs_is_placed_by_the_writes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `.pth` file of a site directory startup adds installs setuptools' editable finder of
    `vr_ed`, which maps it to the package `mapped/vr_ed`, then startup imports `vr_ed`. The run's
    earlier writes restore that package's `__init__.py`: a prediction's startup imports it
    through that finder as those writes leave it, as the run's startup does, so `vr_ed` is
    startup's in both."""
    root = tmp_path.resolve()
    _helper_tree(root, {"mapped/vr_ed/__init__.py": "VALUE = 1\n"}, monkeypatch)
    init = root / "mapped" / "vr_ed" / "__init__.py"
    installed = editable_finders.setuptools_site(
        root / "editable", "vr-ed", {"vr_ed": str(init.parent)}
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(f"\n{installed}try:\n    import vr_ed\nexcept ImportError:\n    pass\n")
    predicted = _helper_restored(root, {init: lambda: None})
    init.unlink()

    prediction, failure = loaded_source._confirm(["vr_ed"], predicted, None)
    init.write_text("VALUE = 1\n")
    loaded_source._confirmed.clear()
    run, run_failure = loaded_source._confirm(
        ["vr_ed"], view_finder.OverlayRecords({}, (), None), None
    )

    assert (failure, run_failure) == (None, None)
    assert prediction == run == {"vr_ed": (("file", str(init)), True)}


def test_the_confirming_interpreter_writes_no_bytecode_where_startup_turned_writes_off(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup turns bytecode writes off (`sys.dont_write_bytecode`), so a worker's import of
    `vr_bc.m` caches no bytecode beside `vr_bc`; neither does the confirming interpreter's
    import of `vr_bc`."""
    root = tmp_path.resolve()
    _helper_tree(root, {"library/vr_bc/__init__.py": "", "library/vr_bc/m.py": ""}, monkeypatch)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE")
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write("\nsys.dont_write_bytecode = True\n")

    confirmed = _helper_confirmed(["vr_bc.m"])

    assert confirmed == {"vr_bc.m": ("file", str(root / "library" / "vr_bc" / "m.py"))}
    assert not (root / "library" / "vr_bc" / "__pycache__").exists()


def test_a_python_child_a_package_starts_takes_sites_startup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vr_fl`'s `__init__` writes to `mark` the interpreter flags `multiprocessing` starts a
    Python child with (`subprocess._args_from_interpreter_flags`). In the confirming interpreter,
    which starts without site's startup (`-S`), they leave `-S` out, as a worker's do, so such a
    child takes site's startup as a worker's child does."""
    root = tmp_path.resolve()
    mark = root / "mark"
    flags_written = (
        "import subprocess\n"
        + f"with open({str(mark)!r}, 'w') as marked:\n"
        + "    marked.write(repr(subprocess._args_from_interpreter_flags()))\n"
    )
    _helper_tree(
        root, {"library/vr_fl/__init__.py": flags_written, "library/vr_fl/m.py": ""}, monkeypatch
    )

    confirmed = _helper_confirmed(["vr_fl.m"])

    assert confirmed == {"vr_fl.m": ("file", str(root / "library" / "vr_fl" / "m.py"))}
    assert "-S" not in ast.literal_eval(mark.read_text())


def test_only_a_module_sites_startup_imported_is_marked_as_startups(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The confirming interpreter marks a module as one startup imported only where site's
    startup imported it: `vr_sc`, which the `sitecustomize` imports. `argparse`, which a worker's
    start imports after site's startup, and `importlib.util`, which loading Pivot's own files
    imports, are not marked."""
    root = tmp_path.resolve()
    _helper_tree(root, {"startup/vr_sc.py": "VALUE = 1\n"}, monkeypatch)
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write("\nimport vr_sc\n")
    names = ["argparse", "importlib.util", "vr_sc"]

    reports, failure = loaded_source._confirm(names, view_finder.OverlayRecords({}, (), None), None)

    assert failure is None
    assert reports["vr_sc"] == (("file", str(root / "startup" / "vr_sc.py")), True)
    assert {name: started for name, (_origin, started) in reports.items()} == {
        "argparse": False,
        "importlib.util": False,
        "vr_sc": True,
    }


# The `usercustomize` of `test_site_startup_through_an_overlay_of_no_writes_leaves_what_a_normal_one_does`,
# the last code site's startup runs: what that startup left, as JSON, in the file `VR_SHOWN` names.
_STARTUP_SHOWN = """\
import json
import os
import site
import sys

with open(os.environ["VR_SHOWN"], "w") as shown:
    json.dump({
        "path": sys.path,
        "no_user_site": sys.flags.no_user_site,
        "enable_user_site": site.ENABLE_USER_SITE,
        "modules": {
            name: module.__file__ for name, module in list(sys.modules.items())
            if isinstance(getattr(module, "__file__", None), str)
        },
    }, shown)
"""

# The `.pth` lines and the search path entries before `startup` of each start the parity row
# compares: `{extra}`, `{long}` (a name longer than the system takes) and `{locked}` (under a
# directory this user cannot search) are filled in by the row.
_PARITY_CASES: dict[str, tuple[list[str], list[str]]] = {
    "plain": (["{extra}", "import vr_pp"], []),
    "over-long-path-line": (["{long}", "{extra}", "import vr_pp"], []),
    "unsearchable-path-line": (["{locked}", "{extra}", "import vr_pp"], []),
    "addsitedir-beside-an-unsearchable-entry": (["{extra}", "import vr_pp"], ["{locked}"]),
    "addsitedir-beside-an-over-long-entry": (["{extra}", "import vr_pp"], ["{long}"]),
}


@pytest.mark.parametrize("case", list(_PARITY_CASES))
def test_site_startup_through_an_overlay_of_no_writes_leaves_what_a_normal_one_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Startup reads a `sitecustomize` that turns user site directories on, adds the site
    directory `sites`, then imports `vr_sc`. The `.pth` file there adds the path entry `extra`
    and imports `vr_pp`, after a path line that names no directory this user can reach (a name
    longer than the system takes, or one under a directory it cannot search), or with such an
    entry on the search path before `site.addsitedir` reads it: a normal start skips that line
    or entry. Site then runs the `usercustomize` beside it, which writes what startup left. With
    no write touching anything, the confirming interpreter `loaded_source._confirm` starts
    (`-S`, then site's startup through the overlay) leaves what a normal interpreter of this
    environment leaves: the same `sys.path` and user site settings, each module a normal
    startup imports, from the same file, and no other module of this test's own; and it marks
    `vr_sc` and `vr_pp` as startup's."""
    root = tmp_path.resolve()
    startup, sites, extra, locked = (
        root / name for name in ("startup", "sites", "extra", "locked")
    )
    for directory in (startup, sites, extra, locked / "inner"):
        directory.mkdir(parents=True)
    lines, entries = _PARITY_CASES[case]
    named = {"extra": extra, "long": root / ("x" * 300), "locked": locked / "inner"}
    (startup / "sitecustomize.py").write_text(
        "import site\n\nsite.ENABLE_USER_SITE = True\n"
        + f"site.addsitedir({str(sites)!r})\nimport vr_sc\n"
    )
    (startup / "usercustomize.py").write_text(_STARTUP_SHOWN)
    (startup / "vr_sc.py").write_text("VALUE = 1\n")
    (sites / "zz_vr.pth").write_text("".join(line.format(**named) + "\n" for line in lines))
    (sites / "vr_pp.py").write_text("VALUE = 1\n")
    entries = [entry.format(**named) for entry in entries]
    monkeypatch.chdir(root)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([*entries, str(startup)]))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())

    locked.chmod(0)
    try:
        subprocess.run(
            [sys.executable, "-c", "pass"],
            env={**os.environ, "VR_SHOWN": str(root / "normal.json")},
            check=True,
        )
        monkeypatch.setenv("VR_SHOWN", str(root / "confirming.json"))
        reports, failure = loaded_source._confirm(
            ["vr_sc", "vr_pp"], view_finder.OverlayRecords({}, (), None), None
        )
    finally:
        locked.chmod(0o755)

    assert failure is None
    assert reports == {
        "vr_sc": (("file", str(startup / "vr_sc.py")), True),
        "vr_pp": (("file", str(sites / "vr_pp.py")), True),
    }
    normal, through = (
        json.loads((root / name).read_text()) for name in ("normal.json", "confirming.json")
    )
    assert str(extra) in normal["path"]
    assert {key: through[key] for key in ("path", "no_user_site", "enable_user_site")} == {
        key: normal[key] for key in ("path", "no_user_site", "enable_user_site")
    }
    assert {name: through["modules"].get(name) for name in normal["modules"]} == normal["modules"]
    assert {name for name, file in through["modules"].items() if file.startswith(str(root))} == {
        name for name, file in normal["modules"].items() if file.startswith(str(root))
    }


def _helper_site_overlay(records: dict[str, str] | None = None) -> restored_load.Overlay:
    """The overlay site's startup runs through in a confirming interpreter, of `records`."""
    return restored_load.Overlay(
        restored_records.RecordsBackend(records or {}, path_walk), path_walk, restored_archive
    )


@pytest.mark.parametrize("check", ["exists", "isdir", "isfile"])
@pytest.mark.parametrize(
    "place", ["unsearchable", "over-long", "missing", "directory", "file", "under-a-file"]
)
def test_sites_path_checks_through_the_overlay_answer_as_os_path_does(
    tmp_path: pathlib.Path, check: str, place: str
) -> None:
    """Each check site's startup makes of a path (`os.path.exists`, `isdir`, `isfile`), made
    through the overlay of no writes, answers as `os.path`'s does, False included where the
    path cannot be reached: under a directory this user cannot search, or with a name longer
    than the system takes."""
    root = tmp_path.resolve()
    (root / "locked" / "inner").mkdir(parents=True)
    (root / "directory").mkdir()
    (root / "file").write_text("")
    path = {
        "unsearchable": root / "locked" / "inner",
        "over-long": root / ("x" * 300),
        "missing": root / "missing",
        "directory": root / "directory",
        "file": root / "file",
        "under-a-file": root / "file" / "inner",
    }[place]
    through = restored_load._SitePath(_helper_site_overlay(), os)

    (root / "locked").chmod(0)
    try:
        answers = (getattr(through, check)(str(path)), getattr(os.path, check)(path))
    finally:
        (root / "locked").chmod(0o755)

    assert answers[0] == answers[1]


class _FlaggedStat(tuple[int, ...]):
    """`os.stat_result` where it carries `st_flags` (macOS, BSD): a field the values given leave
    out reads None, as a ten-item `os.stat_result` gives there."""

    st_flags: int | None = None

    def __new__(
        cls, values: tuple[int, ...], given: dict[str, int] | None = None
    ) -> "_FlaggedStat":
        made = super().__new__(cls, values)
        for name, value in (given or {}).items():
            setattr(made, name, value)
        return made


@pytest.mark.parametrize("held", [False, True], ids=["only-the-records-hold-it", "on-the-disk"])
def test_a_pth_file_read_through_the_overlay_is_taken_where_stat_results_carry_flags(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    """Where a stat result carries `st_flags` (macOS, BSD), `site.addpackage` reads them from
    `os.lstat` of each `.pth` file to skip a hidden one. Run through the overlay, as the
    confirming interpreter runs site's startup, it takes the path line of a `.pth` file the disk
    holds, or one only the run's records hold: the overlay's stat result gives site flags it
    can read."""
    root = tmp_path.resolve()
    sites, extra = root / "sites", root / "extra"
    for directory in (sites, extra):
        directory.mkdir()
    pth = sites / "zz_vr.pth"
    records = dict[str, str]()
    if held:
        pth.write_text(f"{extra}\n")
    else:
        (root / "object").write_text(f"{extra}\n")
        records[str(pth)] = restored_records.record(
            0o100444, restored_records.file_payload("0" * 16, str(root / "object"))
        )
    changed = _helper_site_overlay(records)
    monkeypatch.setattr(os, "stat_result", _FlaggedStat)
    monkeypatch.setattr(site, "os", restored_load._SiteOs(changed, os))
    monkeypatch.setattr(site, "io", restored_load._SiteIo(changed, io))
    monkeypatch.setattr(sys, "path", list(sys.path))

    site.addpackage(str(sites), pth.name, set())

    assert sys.path[-1] == str(extra)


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
