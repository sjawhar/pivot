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
import posix
import site
import stat
import subprocess
import sys
import types
from typing import TYPE_CHECKING, cast, override

import pytest
import xxhash

from pivot import (
    depth_bound,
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


# Appended to `mark`, a line from each code that runs it: what it reads of the interpreter's flags,
# and the arguments a Python child it starts gets, through `subprocess` and through
# `multiprocessing`.
_FLAGS_WRITTEN = """
import multiprocessing.spawn
import subprocess
import sys

with open({mark!r}, "a") as marked:
    marked.write(repr({{
        "no_site": sys.flags.no_site,
        "optimize": sys.flags.optimize,
        "subprocess": "-S" in subprocess._args_from_interpreter_flags(),
        "multiprocessing": "-S" in multiprocessing.spawn.get_command_line(),
    }}) + "\\n")
"""


def test_startup_and_a_package_read_a_workers_flags_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `sitecustomize` and `vr_fl`'s `__init__` each write to `mark` what they read of the
    interpreter's flags, and whether a Python child they start gets `-S`. Every interpreter starts
    with `PYTHONOPTIMIZE=1`. The confirming interpreter, which starts with `-S`, reads a worker's
    flags from startup on, in a prediction and in the run: `no_site` 0, `optimize` 1, and no
    `-S` for a child started through `subprocess` or `multiprocessing`."""
    root = tmp_path.resolve()
    mark = root / "mark"
    written = _FLAGS_WRITTEN.format(mark=str(mark))
    _helper_tree(
        root, {"library/vr_fl/__init__.py": written, "library/vr_fl/m.py": ""}, monkeypatch
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(written)
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    restored = root / "library" / "vr_fl" / "m.py"
    predicted = _helper_restored(root, {restored: lambda: None})

    prediction = _helper_confirmed(["vr_fl.m"], predicted)
    run = _helper_confirmed(["vr_fl.m"])

    assert prediction == run == {"vr_fl.m": ("file", str(restored))}
    worker = {"no_site": 0, "optimize": 1, "subprocess": False, "multiprocessing": False}
    lines = [ast.literal_eval(line) for line in mark.read_text().splitlines()]
    assert (len(lines) >= 4, [line for line in lines if line != worker]) == (True, []), lines


@pytest.mark.parametrize(
    "startup",
    [
        pytest.param(
            "if sys.flags.no_site:\n    import colorsys\nelse:\n    import vr_sc\n",
            id="startup-branches-on-no-site",
        ),
        pytest.param("import vr_sc\n", id="startup-imports-the-modules-of-a-start-with-site"),
    ],
)
def test_startup_reads_the_flags_of_an_interpreter_that_ran_site(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, startup: str
) -> None:
    """The `sitecustomize` imports `vr_sc` where `sys.flags.no_site` reads 0, as in a worker, or
    imports it whatever the flags read (control). The confirming interpreter, which starts with
    `-S`, runs site's startup with a worker's flags, so `vr_sc` is startup's in both."""
    root = tmp_path.resolve()
    _helper_tree(root, {"startup/vr_sc.py": "VALUE = 1\n"}, monkeypatch)
    with (root / "startup" / "sitecustomize.py").open("a") as written:
        written.write("\n" + startup)

    reports, failure = loaded_source._confirm(
        ["vr_sc"], view_finder.OverlayRecords({}, (), None), None
    )

    assert failure is None
    assert reports == {"vr_sc": (("file", str(root / "startup" / "vr_sc.py")), True)}


def test_a_module_a_restore_leaves_in_the_working_directory_does_not_replace_a_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's earlier writes restore `types.py` into the working directory, the confirming
    interpreter's own search path entry under `-c`: it loads its own helpers with that entry off
    its search path, so the file replaces none of them, and it confirms where `json` comes from
    in the prediction, where the disk lacks the file, and in the run, where it stands, alike."""
    root = tmp_path.resolve()
    _helper_tree(root, {}, monkeypatch)
    monkeypatch.chdir(root)
    shadow = root / "types.py"
    shadow.write_text("VALUE = 1\n")
    predicted = _helper_restored(root, {shadow: lambda: None})
    shadow.unlink()

    prediction, failure = loaded_source._confirm(["json"], predicted, None)
    shadow.write_text("VALUE = 1\n")
    loaded_source._confirmed.clear()
    run, run_failure = loaded_source._confirm(
        ["json"], view_finder.OverlayRecords({}, (), None), None
    )

    assert (failure, run_failure) == (None, None)
    assert prediction == run
    origin, _started = run["json"]
    assert origin == ("file", os.path.realpath(json.__file__)), origin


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


def test_the_reporter_that_imports_each_package_itself_marks_only_what_sites_startup_imported(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`import_origin.report_worker_origins` given `import_origin.HERE`, which imports every
    package in its own process, run as a package group's new interpreter runs it: by Pivot's
    confirming program, started with `-S`, the start under which it runs site's startup itself.
    The `sitecustomize` adds the site directory `sites`, whose `.pth` import line imports
    `vr_st`: the reporter marks `vr_st` as startup's, and not `argparse`, which the program
    imports after startup, as a worker's start does."""
    root = tmp_path.resolve()
    startup, sites = root / "startup", root / "sites"
    for directory in (startup, sites):
        directory.mkdir()
    (startup / "sitecustomize.py").write_text(f"import site\n\nsite.addsitedir({str(sites)!r})\n")
    (sites / "zz_vr.pth").write_text("import vr_st\n")
    (sites / "vr_st.py").write_text("VALUE = 1\n")
    monkeypatch.chdir(root)
    env = view_finder.worker_environment({**os.environ, "PYTHONPATH": str(startup)})

    report, failure = view_finder.overlay_child(
        [
            sys.executable,
            "-S",
            "-c",
            loaded_source._CONFIRM_PROGRAM,
            origin_processes.__file__,
            import_origin.__file__,
        ],
        view_finder.OverlayRecords({}, (), None),
        [import_origin.HERE, "2", "vr_st", "argparse", *import_origin.environment_fields({})],
        [str(sites)],
        env=env,
    )

    assert failure is None
    assert report is not None
    origins = cast("dict[str, tuple[import_origin.Origin | None, bool]]", report["origins"])
    assert origins["vr_st"] == (("file", str(sites / "vr_st.py")), True)
    assert {name: started for name, (_origin, started) in origins.items()} == {
        "vr_st": True,
        "argparse": False,
    }


# The `usercustomize` of `test_site_startup_through_an_overlay_of_no_writes_leaves_what_a_normal_one_does`,
# the last code site's startup runs: what that startup left, as JSON, in the file `VR_SHOWN` names,
# with the modules held before startup ran where it runs through `restored_load.run_site` (that
# function's `before`; None in a normal start).
_STARTUP_SHOWN = """\
import json
import os
import site
import sys

frame = sys._getframe()
while frame is not None and frame.f_code.co_name != "run_site":
    frame = frame.f_back
with open(os.environ["VR_SHOWN"], "w") as shown:
    json.dump({
        "path": sys.path,
        "no_user_site": sys.flags.no_user_site,
        "enable_user_site": site.ENABLE_USER_SITE,
        "modules": {
            name: module.__file__ for name, module in list(sys.modules.items())
            if isinstance(getattr(module, "__file__", None), str)
        },
        "before_site": None if frame is None else sorted(frame.f_locals["before"]),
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


_AS_ROOT = pytest.mark.skipif(
    os.geteuid() == 0, reason="root searches a directory whatever its modes"
)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, marks=[_AS_ROOT] if "unsearchable" in case else [])
        for case in _PARITY_CASES
    ],
)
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
    startup imports, from the same file, and no other module but those it held before startup
    ran; and it marks `vr_sc` and `vr_pp` as startup's."""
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
    # The confirming program and Pivot's own files, which a worker's start does not load, import
    # their modules before startup runs: those are set aside, and every other module the
    # confirming interpreter holds is one a normal start holds, from the same file.
    aside = set(through["before_site"])
    assert {name: file for name, file in through["modules"].items() if name not in aside} == {
        name: file for name, file in normal["modules"].items() if name not in aside
    }


def _helper_site_overlay(records: dict[str, str] | None = None) -> restored_load.Overlay:
    """The overlay site's startup runs through in a confirming interpreter, of `records`."""
    return restored_load.Overlay(
        restored_records.RecordsBackend(records or {}, path_walk), path_walk, restored_archive
    )


@pytest.mark.parametrize("check", ["exists", "isdir", "isfile"])
@pytest.mark.parametrize(
    "place",
    [
        pytest.param("unsearchable", marks=_AS_ROOT),
        "over-long",
        "missing",
        "directory",
        "file",
        "under-a-file",
    ],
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


# The fields a stat result can carry: this platform's, and `st_flags`, which macOS and BSD add.
_STAT_FIELDS = frozenset({name for name in dir(os.stat_result) if name.startswith("st_")}) | {
    "st_flags"
}


class _FlaggedStat(tuple[int, ...]):
    """`os.stat_result` where it carries `st_flags` (macOS, BSD): a field the values given leave
    out reads None, as a ten-item `os.stat_result` gives there; a name no stat result has is
    refused."""

    st_flags: int | None = None

    def __new__(
        cls, values: tuple[int, ...], given: dict[str, int] | None = None
    ) -> "_FlaggedStat":
        made = super().__new__(cls, values)
        for name, value in (given or {}).items():
            if name not in _STAT_FIELDS:
                raise TypeError(f"no stat result has a field {name!r}")
            setattr(made, name, value)
        return made


class _Flagged:
    """A stat result of the disk's, `real`, that carries `st_flags`, as macOS and BSD give."""

    def __init__(self, real: os.stat_result, flags: int) -> None:
        self._real: os.stat_result = real
        self.st_flags: int = flags

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


def _helper_flagged(monkeypatch: pytest.MonkeyPatch, flags: dict[str, int]) -> None:
    """Stat results that carry `st_flags`, as on macOS and BSD: the disk's own `lstat` of each
    path, through the `posix` module Python's import system reads, with the flags `flags` gives
    it at that read (0 for any other)."""
    lstat = posix.lstat

    def flagged(path: str, *args: object, **kwargs: object) -> _Flagged:
        return _Flagged(lstat(path, *args, **kwargs), flags.get(os.fspath(path), 0))

    monkeypatch.setattr(posix, "stat_result", _FlaggedStat)
    monkeypatch.setattr(os, "stat_result", _FlaggedStat)
    monkeypatch.setattr(posix, "lstat", flagged)


def _helper_observed(
    records: dict[str, str] | None = None,
) -> tuple[restored_load.Overlay, list[tuple[str, str, object]]]:
    """`_helper_site_overlay` of `records`, and the facts it records, in order."""
    facts = list[tuple[str, str, object]]()
    overlay = restored_load.Overlay(
        restored_records.RecordsBackend(records or {}, path_walk),
        path_walk,
        restored_archive,
        observe=lambda op, path, answer: facts.append((op, path, answer)),
    )
    return overlay, facts


def test_sites_lstat_of_a_pth_file_records_the_files_entry(tmp_path: pathlib.Path) -> None:
    """`site.addpackage` reads `os.lstat` of each `.pth` file it found listed. Through the
    overlay that read records the file's entry, so a kept confirmation is not used once the
    file changes between site's listing of its directory and that read. Where stat results
    carry no flags, as on Linux, it records no flags."""
    pth = tmp_path.resolve() / "zz_vr.pth"
    pth.write_text("")
    overlay, facts = _helper_observed()

    restored_load._SiteOs(overlay, os).lstat(str(pth))

    assert [fact for fact in facts if fact[1] == str(pth)] == [
        ("entry", str(pth), pth.lstat().st_mode)
    ]


def test_sites_lstat_of_a_pth_file_records_its_flags_where_stat_results_carry_them(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where stat results carry `st_flags` (macOS, BSD), `site.addpackage` skips a `.pth` file
    they mark hidden. Through the overlay, `os.lstat` of the file gives `site` its flags and
    records them beside its entry; the fact asked again (`Overlay.fact`) answers the flags the
    file has then, so a kept confirmation is not used once its hidden flag changes."""
    pth = tmp_path.resolve() / "zz_vr.pth"
    pth.write_text("")
    flags = {str(pth): stat.UF_HIDDEN}
    _helper_flagged(monkeypatch, flags)
    overlay, facts = _helper_observed()

    shown = cast("_FlaggedStat", restored_load._SiteOs(overlay, os).lstat(str(pth)))
    flags[str(pth)] = 0

    assert shown.st_flags == stat.UF_HIDDEN
    assert [fact for fact in facts if fact[1] == str(pth)] == [
        ("entry", str(pth), pth.lstat().st_mode),
        ("flags", str(pth), stat.UF_HIDDEN),
    ]
    assert overlay.fact("flags", str(pth)) == 0


# A child started with `-S` that loads the shared lookup by its files, as Pivot's children do,
# with its own search path entry off the path, and runs site's startup through an overlay of
# the records `RECORDS` (`restored_load.run_site`); the lines `test_...` add follow.
_SITE_CHILD = """\
import sys

first = [] if sys.flags.safe_path else sys.path[:1]
del sys.path[: len(first)]


def run_file(name, file):
    module = type(sys)(name)
    with open(file, encoding="utf-8") as source:
        exec(compile(source.read(), file, "exec"), vars(module))
    return module


restored = run_file("_pivot_restored_load", sys.argv[1])
records = run_file("_pivot_restored_records", sys.argv[2])
walk = run_file("_pivot_path_walk", sys.argv[3])
archive = run_file("_pivot_restored_archive", sys.argv[4])
EXECUTABLE
overlay = restored.Overlay(records.RecordsBackend(RECORDS, walk), walk, archive)
restored.run_site(overlay, sys.modules["_frozen_importlib_external"].PathFinder, first)
"""


def _helper_site_child(
    tmp_path: pathlib.Path,
    after: str,
    records: dict[str, str] | None = None,
    executable: str = "",
    startup: pathlib.Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """`_SITE_CHILD` of `records`, its `sys.executable` set to `executable` where given, then
    `after`, run in `tmp_path`, with `startup` (where given) on `PYTHONPATH`."""
    program = _SITE_CHILD.replace("RECORDS", repr(records or {})).replace(
        "EXECUTABLE", f"sys.executable = {executable!r}" if executable else ""
    )
    return subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            program + after,
            restored_load.__file__,
            restored_records.__file__,
            path_walk.__file__,
            restored_archive.__file__,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": "" if startup is None else str(startup)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_a_sitecustomize_that_names_known_paths_by_keyword_runs_as_in_a_normal_start(
    tmp_path: pathlib.Path,
) -> None:
    """The `sitecustomize` reads `vr_kw.pth` with `site.addpackage(..., known_paths=None)`, as a
    normal start lets it: the path line adds `extra`, and the import line imports `vr_kw` from
    there, so startup through the overlay imports `vr_kw`, as a worker's does."""
    root = tmp_path.resolve()
    for directory in ("extra", "sites", "startup"):
        (root / directory).mkdir()
    (root / "extra" / "vr_kw.py").write_text("VALUE = 'kw'\n")
    (root / "sites" / "vr_kw.pth").write_text(f"{root / 'extra'}\nimport vr_kw\n")
    (root / "startup" / "sitecustomize.py").write_text(
        f"import site\nsite.addpackage({str(root / 'sites')!r}, 'vr_kw.pth', known_paths=None)\n"
    )

    proc = _helper_site_child(root, "print(sys.modules['vr_kw'].VALUE)\n", startup=root / "startup")

    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, ["kw"]), proc.stderr


@pytest.mark.parametrize(
    "disk",
    [
        pytest.param({}, id="a-restore-adds-the-module"),
        pytest.param(
            {"mapped/vr_ed/__init__.py": "VALUE = 'before'\n"}, id="a-restore-changes-the-module"
        ),
    ],
)
def test_a_later_line_of_a_pth_file_imports_through_the_finder_an_earlier_line_installs(
    tmp_path: pathlib.Path, disk: dict[str, str]
) -> None:
    """A `.pth` file's first line installs setuptools' editable finder, which maps `vr_ed` to
    `mapped/vr_ed`, and its next line imports `vr_ed`. The run's earlier writes add that
    package's `__init__.py`, or change the one the disk holds: startup through the overlay of
    their records imports it as those writes leave it, the finder looking through the overlay
    from the line after the one that installed it."""
    root = tmp_path.resolve()
    (root / "mapped" / "vr_ed").mkdir(parents=True)
    for relative, text in disk.items():
        (root / relative).write_text(text)
    (root / "startup").mkdir()
    (root / "startup" / "sitecustomize.py").write_text(
        editable_finders.setuptools_site(
            root / "editable", "vr-ed", {"vr_ed": str(root / "mapped" / "vr_ed")}
        )
    )
    (pth,) = (root / "editable").glob("*.pth")
    with pth.open("a") as written:
        written.write("import vr_ed\n")
    (root / "object").write_text("VALUE = 'restored'\n")
    records = {
        str(root / "mapped" / "vr_ed" / "__init__.py"): restored_records.record(
            0o100444, restored_records.file_payload("0" * 16, str(root / "object"))
        )
    }

    proc = _helper_site_child(
        root,
        "print(getattr(sys.modules.get('vr_ed'), 'VALUE', None))\n",
        records,
        startup=root / "startup",
    )

    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, ["restored"]), proc.stderr


@pytest.mark.parametrize(
    "disk",
    [
        pytest.param({}, id="a-restore-adds-it"),
        pytest.param({"venv/pyvenv.cfg": "home = /before\n"}, id="a-restore-changes-it"),
    ],
)
def test_site_reads_the_venvs_configuration_as_the_runs_writes_leave_it(
    tmp_path: pathlib.Path, disk: dict[str, str]
) -> None:
    """`site` reads the venv's `pyvenv.cfg` beside the interpreter's directory and keeps its
    `home` (`sys._home`). The run's earlier writes add that file, or change the one the disk
    holds: a prediction's startup, through the overlay of their records, reads it as those
    writes leave it."""
    root = tmp_path.resolve()
    (root / "venv" / "bin").mkdir(parents=True)
    for relative, text in disk.items():
        (root / relative).write_text(text)
    (root / "object").write_text("home = /restored\n")
    records = {
        str(root / "venv" / "pyvenv.cfg"): restored_records.record(
            0o100444, restored_records.file_payload("0" * 16, str(root / "object"))
        )
    }

    proc = _helper_site_child(
        root, "print(sys._home)\n", records, str(root / "venv" / "bin" / "python")
    )

    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, ["/restored"]), proc.stderr


# What a child shows of `sys.flags`: its repr, items, every field by name, the counts of its
# fields, and its type's names.
_FLAGS_SHOWN = """
import json

kind = type(sys.flags)
print(json.dumps({
    "repr": repr(sys.flags),
    "items": list(sys.flags),
    "length": len(sys.flags),
    "fields": {
        name: getattr(sys.flags, name)
        for name in dir(kind)
        if not name.startswith("_") and name not in ("count", "index")
    },
    "match_args": list(kind.__match_args__),
    "type": [kind.__module__, kind.__name__, kind.__qualname__],
}))
"""


def test_site_startup_through_the_overlay_leaves_a_workers_sys_flags(
    tmp_path: pathlib.Path,
) -> None:
    """A child Pivot starts with `-S` runs site's startup with `sys.flags` rebound: it shows
    what an interpreter started without `-S` shows, `no_site` 0 and every other field, count,
    item and name of its type as that interpreter's."""
    proc = _helper_site_child(tmp_path, _FLAGS_SHOWN)
    normal = subprocess.run(
        [sys.executable, "-c", "import sys\n" + _FLAGS_SHOWN],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )

    assert proc.returncode == 0, proc.stderr
    rebound = json.loads(proc.stdout.splitlines()[-1])
    assert rebound == json.loads(normal.stdout.splitlines()[-1])
    assert rebound["fields"]["no_site"] == 0


# A read of `__file__` takes this many frames to serve, as a long chain of hooks does.
_DEEP_READ = 300


def _helper_descend(frames: int, value: str) -> str:
    return value if frames == 0 else _helper_descend(frames - 1, value)


class _DeepModule(types.ModuleType):
    """A module whose program reads `__file__` as `served.py`, served `_DEEP_READ` frames deep;
    the module itself holds `held.py`."""

    @override
    def __getattribute__(self, name: str) -> object:
        if name == "__file__":
            return _helper_descend(_DEEP_READ, "served.py")
        return super().__getattribute__(name)


def _helper_frames() -> int:
    """How many frames the stack holds here."""
    depth = 0
    frame = sys._getframe()
    while frame is not None:
        depth += 1
        frame = frame.f_back
    return depth


def _helper_at_depth(left: int, call: "Callable[[], object]") -> object:
    return call() if left == 0 else _helper_at_depth(left - 1, call)


def test_a_module_read_that_reaches_the_recursion_bound_is_read_again_at_a_fixed_depth() -> None:
    """A module's `__file__` read reaches the recursion bound at its caller's depth, though not
    on a stack of a fixed depth: the read Pivot makes there gives the module's served file, as
    the read at a fixed depth (`depth_bound.first_at_caller_depth`) does, not the one the module
    holds."""
    module = _DeepModule("vr_deep")
    vars(module)["__file__"] = "held.py"
    left = sys.getrecursionlimit() - _helper_frames() - _DEEP_READ // 2

    found = _helper_at_depth(
        left,
        lambda: depth_bound.first_at_caller_depth(lambda: import_origin.file_of_module(module)),
    )

    assert found == "served.py"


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
