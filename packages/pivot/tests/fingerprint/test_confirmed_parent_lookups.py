"""A held module's parent packages as the interpreter that confirms a worker's imports runs them.

The program that runs Pivot holds a namespace package inside a parent package, and a stage covers
it. The check (`loaded_source.check_worker_imports`) confirms a suspect in a new interpreter that
imports each parent as a worker does, its `__init__` run (`loaded_source._confirm`). Each case
here makes that check three times, each time with the real interpreter and its process-wide
cache: through a prediction's view of a write the run makes before the stage; on the disk once
that write ran, after the run notes it (`run_writes.disk_written`); and on the disk again with
the cache cleared, as a new process makes it. The three agree with the outcome the case names.

The writes: a portion directory `pkgutil.extend_path` scans (``CP1``), the parent's `__init__`
at the same path between two disk checks (``CPI``), the parent's `__init__` and a scanned
portion together, with the same bytes or with other bytes that still extend (``CPU``, ``CPV``;
control ``CPU0``, the portion alone), a `.pkg` file alone (``CPK``), the first of two extending
`__init__` files (``CPR``; control ``CPR0``, the second is plain), an extending `__init__` written
into a namespace parent (``CPN``; control ``CPN0``, a plain one), and the parent's `__init__`
reached through a search path entry spelled with a `.` component (``CPD``, ``CPDA``; control
``CPD0``).

A kept confirmation whose child imported from an untouched zip archive, through zipimport's own
loader, is reused only while the archive's bytes replay to the same answer.

The confirming child takes the path hook a worker's startup installs: a stage is allowed where
that hook's `.custom`-only finder finds the held module (``CPH1``) and refused with the default
finder (``CPH0``). A restored extension module and a restored source file (``FX1``, ``FX0``)
each take one confirming interpreter: its reads and the parent's give one answer."""

import contextlib
import functools
import importlib
import importlib.machinery
import importlib.util
import io
import os
import pathlib
import pkgutil
import subprocess
import sys
import zipfile
from typing import TYPE_CHECKING, cast

import pytest
import xxhash
from tests import conftest

from pivot import (
    config,
    exceptions,
    fingerprint,
    import_origin,
    loaded_source,
    origin_processes,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    types,
    view_finder,
)
from pivot.storage import cache, listing, lock, restore_record, run_writes, workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pytest_mock import MockerFixture

    type _Hold = Callable[[list[str], list[str]], None]

pytestmark = pytest.mark.usefixtures("fact_check")

_EXTENDING = "import pkgutil\n\n__path__ = pkgutil.extend_path(__path__, __name__)\n"
_EXTENDING_OTHER = _EXTENDING + "VALUE = 2\n"
_PLAIN = "VALUE = 1\n"


class _Writes:
    """The writes of one case, recorded in a prediction's view and made on the disk."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root: pathlib.Path = root
        self.view: workspace.Foreseen = workspace.Foreseen.empty()
        self.published: cache.Published = cache.Published(root / "cache")
        self._made: list[tuple[pathlib.Path, bytes | pathlib.Path | None]] = []

    def file(self, relpath: str, text: str) -> None:
        """Restore file ``relpath`` holding ``text``, from a cache object of its bytes."""
        data = text.encode()
        digest = xxhash.xxh64(data).hexdigest()
        target = cache.get_cache_path(self.root / "cache", digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.view.restore(
            self.root / relpath,
            restore_record.Restored(
                types.FileHash(hash=digest, isexec=False), None, size=len(data)
            ),
        )
        self._made.append((self.root / relpath, data))

    def checked_out(self, relpath: str, data: bytes, mode: config.CheckoutMode) -> None:
        """Restore file ``relpath`` holding ``data`` from a cache object of its bytes, which the
        cache holds, checked out as ``mode``: a symlink naming that object, or a copy of it."""
        digest = xxhash.xxh64(data).hexdigest()
        target = cache.get_cache_path(self.root / "cache", digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.view.restore(
            self.root / relpath,
            restore_record.Restored(
                types.FileHash(hash=digest, isexec=False),
                None,
                size=len(data),
                checkouts={"": restore_record.Checkout(mode, target)},
            ),
        )
        linked = mode is config.CheckoutMode.SYMLINK
        self._made.append((self.root / relpath, target if linked else data))

    def checked_out_tree(
        self, relpath: str, files: dict[str, bytes], mode: config.CheckoutMode
    ) -> None:
        """Restore directory ``relpath`` holding ``files``: as one symlink to the cache's whole
        tree of it, which stands, or with each file copied from its object, which the cache
        holds."""
        tree = self.root / "cache" / "trees" / relpath
        checkouts = dict[str, restore_record.Checkout]()
        for name, data in files.items():
            if mode is config.CheckoutMode.SYMLINK:
                (tree / name).parent.mkdir(parents=True, exist_ok=True)
                (tree / name).write_bytes(data)
                continue
            target = cache.get_cache_path(self.root / "cache", xxhash.xxh64(data).hexdigest())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            checkouts[name] = restore_record.Checkout(mode, target)
            self._made.append((self.root / relpath / name, data))
        if mode is config.CheckoutMode.SYMLINK:
            checkouts[""] = restore_record.Checkout(mode, tree)
            self._made.append((self.root / relpath, tree))
        self.view.restore(
            self.root / relpath,
            restore_record.Restored(
                types.DirHash(
                    hash="fedcba9876543210",
                    size=sum(len(data) for data in files.values()),
                    nfiles=len(files),
                ),
                listing.DirListing(
                    files=[
                        types.DirManifestEntry(
                            relpath=name,
                            hash=xxhash.xxh64(data).hexdigest(),
                            size=len(data),
                            isexec=False,
                        )
                        for name, data in sorted(files.items())
                    ],
                    empty_dirs=[],
                ),
                checkouts=checkouts,
            ),
        )

    def directory(self, relpath: str, inner: str, text: str) -> None:
        """Restore directory ``relpath`` holding the file ``inner``, as a restore of an output
        leaves it."""
        data = text.encode()
        self.view.restore(
            self.root / relpath,
            restore_record.Restored(
                types.DirHash(hash="fedcba9876543210", size=len(data), nfiles=1),
                listing.DirListing(
                    files=[
                        types.DirManifestEntry(
                            relpath=inner,
                            hash=xxhash.xxh64(data).hexdigest(),
                            size=len(data),
                            isexec=False,
                        )
                    ],
                    empty_dirs=[],
                ),
            ),
        )
        self._made.append((self.root / relpath / inner, data))

    def removed(self, relpath: str) -> None:
        """Remove file ``relpath``."""
        self.view.remove([self.root / relpath])
        self._made.append((self.root / relpath, None))

    def foresee(self) -> lock.ForeseenStores:
        return lock.ForeseenStores(self.published, self.view)

    def run(self) -> None:
        """Make the writes on the disk, as the run does, and note them."""
        for path, data in self._made:
            if data is None:
                path.unlink()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(data, pathlib.Path):
                path.symlink_to(data)
            else:
                path.write_bytes(data)
        run_writes.disk_written()


def _layout(root: pathlib.Path, files: dict[str, str]) -> None:
    """Write ``files`` under ``root``; a name ending in ``/`` is a directory."""
    for relpath, text in files.items():
        path = root / relpath
        if relpath.endswith("/"):
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)


@pytest.fixture
def hold(monkeypatch: pytest.MonkeyPatch) -> "Iterator[_Hold]":
    """Hold modules as a program that imported them before it ran Pivot: `hold(entries, names)`
    puts ``entries`` first on `sys.path` and imports each of ``names`` with them; every module
    of the test's top-level packages is removed again once the test ends, and the confirmation
    caches start empty."""
    tops = set[str]()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")

    def held(entries: list[str], names: list[str]) -> None:
        monkeypatch.setattr(sys, "path", [*entries, *sys.path])
        monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
        importlib.invalidate_caches()
        modules = dict[str, object]()
        for name in names:
            tops.add(name.partition(".")[0])
            modules[name] = importlib.import_module(name)
        monkeypatch.setattr(loaded_source, "_held", modules)

    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    monkeypatch.setattr(loaded_source, "_confirmed_held", type(loaded_source._confirmed_held)())
    yield held
    for name in [name for name in sys.modules if name.partition(".")[0] in tops]:
        del sys.modules[name]


def _refused(name: str, foresee: lock.ForeseenStores | None) -> bool:
    """Whether the check of a stage covering held module ``name`` refuses it, where ``foresee``
    reads the workspace."""
    try:
        with fingerprint.stage_fingerprint_scope("p/s", foresee):
            loaded_source.check_worker_imports({f"module:{name}": ""}, ())
    except exceptions.StageDefinitionError as error:
        assert "but a worker would import" in str(error), error
        return True
    return False


def _three(name: str, writes: _Writes) -> tuple[bool, bool, bool]:
    """The check through the view of ``writes``, on the disk once they ran with the cache the
    first check left, and on the disk with the cache cleared."""
    predicted = _refused(name, writes.foresee())
    writes.run()
    ran = _refused(name, None)
    loaded_source._confirmed.clear()
    fresh = _refused(name, None)
    return predicted, ran, fresh


def test_a_scanned_portion_a_prediction_confirmed_is_confirmed_again_once_written(
    tmp_path: pathlib.Path, hold: "_Hold"
) -> None:
    """CP1: `cpa`'s `__init__` extends its path over ``a`` and ``b``, each with a portion of the
    held `cpa.ns`; ``c`` is on the path too. The run restores ``c/cpa/ns`` before the stage, so
    a worker's import of `cpa` extends over all three and the check refuses. The prediction's
    confirmation reads the disk before that write; the run's check after it confirms again."""
    root = tmp_path.resolve()
    _layout(root, {"a/cpa/__init__.py": _EXTENDING, "a/cpa/ns/": "", "b/cpa/ns/": "", "c/": ""})
    hold([str(root / "a"), str(root / "b"), str(root / "c")], ["cpa", "cpa.ns"])
    writes = _Writes(root)
    writes.directory("c/cpa", "ns/m.py", _PLAIN)

    assert _three("cpa.ns", writes) == (True, True, True)


def test_a_parent_init_written_between_two_disk_checks_is_confirmed_again(
    tmp_path: pathlib.Path, hold: "_Hold"
) -> None:
    """CPI: as CP1, without ``c``. A disk check confirms both portions; the run then writes a
    plain `cpb/__init__.py` at the same path, so a worker's `cpb.ns` has one portion, and the next
    disk check confirms again and refuses."""
    root = tmp_path.resolve()
    _layout(root, {"a/cpb/__init__.py": _EXTENDING, "a/cpb/ns/": "", "b/cpb/ns/": ""})
    hold([str(root / "a"), str(root / "b")], ["cpb", "cpb.ns"])
    assert not _refused("cpb.ns", None)
    init = str(root / "a" / "cpb" / "__init__.py")
    observed = {
        (op, path): answer
        for cached in loaded_source._confirmed.values()
        for op, path, answer in cached.reads
    }
    assert observed["bytes", init] == xxhash.xxh64(_EXTENDING.encode()).hexdigest()
    writes = _Writes(root)
    writes.file("a/cpb/__init__.py", _PLAIN)

    assert _three("cpb.ns", writes) == (True, True, True)


def test_a_held_module_only_the_view_moves_is_confirmed_with_the_sessions_first_check(
    tmp_path: pathlib.Path, hold: "_Hold", mocker: "MockerFixture"
) -> None:
    """`vrh_other` and `vrh_moved` are held from ``b``; the run restores both into ``a``, first
    on the path, so a worker imports them from there. The session's first check, of a stage
    covering `vrh_other`, also scans every held module through its view, where `vrh_moved` is
    elsewhere too, so its interpreter confirms both; the check of a stage covering `vrh_moved`
    through the same view takes that confirmation and refuses, starting none, as the run's check
    does once the restore wrote it."""
    root = tmp_path.resolve()
    _layout(root, {"a/": "", "b/vrh_other.py": _PLAIN, "b/vrh_moved.py": _PLAIN})
    hold([str(root / "a"), str(root / "b")], ["vrh_other", "vrh_moved"])
    writes = _Writes(root)
    writes.file("a/vrh_other.py", _PLAIN)
    writes.file("a/vrh_moved.py", _PLAIN)
    started = mocker.spy(subprocess, "run")

    assert _refused("vrh_other", writes.foresee())
    assert _refused("vrh_moved", writes.foresee())
    assert started.call_count == 1
    assert _three("vrh_moved", writes) == (True, True, True)


def test_a_check_after_a_note_that_changed_nothing_takes_the_workers_lookup_by_its_facts(
    tmp_path: pathlib.Path, hold: "_Hold", fact_check: conftest.FactCheck
) -> None:
    """As CPI, with no write: inside one fingerprint pass, the check made again after a note of
    the run's writes that changed nothing takes the worker's lookup of the held module by the
    facts it read, which check mode compares with the lookup made in full; both checks confirm
    both portions and allow the stage."""
    root = tmp_path.resolve()
    _layout(root, {"a/cpq/__init__.py": _EXTENDING, "a/cpq/ns/": "", "b/cpq/ns/": ""})
    hold([str(root / "a"), str(root / "b")], ["cpq", "cpq.ns"])

    with fingerprint.fingerprint_pass():
        first = _refused("cpq.ns", None)
        run_writes.disk_written()
        second = _refused("cpq.ns", None)

    assert (first, second) == (False, False)
    assert fact_check.compared >= 1, "check mode compared no lookup taken by its facts"


@pytest.mark.parametrize(
    ("init", "refused"),
    [
        pytest.param(_EXTENDING, True, id="CPU-same-init-and-portion"),
        pytest.param(_EXTENDING_OTHER, True, id="CPV-other-extending-init-and-portion"),
        pytest.param(None, True, id="CPU0-portion-alone"),
    ],
)
def test_a_parent_init_and_a_scanned_portion_written_together_are_both_read(
    tmp_path: pathlib.Path, hold: "_Hold", init: str | None, refused: bool
) -> None:
    """`cpc`'s `__init__` in ``a`` extends its path over ``a`` and ``b``; ``c`` is on the path
    without `cpc`. The run restores ``c/cpc/ns`` and, but for the control, `a/cpc/__init__.py`,
    with the same bytes or with others that still extend: a worker's `cpc.ns` has three portions,
    so every check refuses."""
    root = tmp_path.resolve()
    _layout(root, {"a/cpc/__init__.py": _EXTENDING, "a/cpc/ns/": "", "b/cpc/ns/": "", "c/": ""})
    hold([str(root / "a"), str(root / "b"), str(root / "c")], ["cpc", "cpc.ns"])
    writes = _Writes(root)
    if init is not None:
        writes.file("a/cpc/__init__.py", init)
    writes.directory("c/cpc", "ns/m.py", _PLAIN)

    assert _three("cpc.ns", writes) == (refused, refused, refused)


def test_a_pkg_file_written_alone_extends_the_path_a_worker_searches(
    tmp_path: pathlib.Path, hold: "_Hold"
) -> None:
    """CPK: as CPU0, but the run restores only ``a/cpd.pkg``, naming ``d/cpd``, which holds a
    portion of `cpd.ns` and is on no search path: `pkgutil.extend_path` adds it, so a worker's
    `cpd.ns` has three portions and every check refuses."""
    root = tmp_path.resolve()
    _layout(
        root,
        {"a/cpd/__init__.py": _EXTENDING, "a/cpd/ns/": "", "b/cpd/ns/": "", "d/cpd/ns/": ""},
    )
    hold([str(root / "a"), str(root / "b")], ["cpd", "cpd.ns"])
    writes = _Writes(root)
    writes.file("a/cpd.pkg", f"{root / 'd' / 'cpd'}\n")

    assert _three("cpd.ns", writes) == (True, True, True)


@pytest.mark.parametrize(
    ("second", "refused"),
    [
        pytest.param(_EXTENDING, False, id="CPR-first-of-two-extending-inits-removed"),
        pytest.param(_PLAIN, True, id="CPR0-the-second-init-plain"),
    ],
)
def test_a_parent_found_in_another_portion_once_its_init_is_removed_is_run_as_found(
    tmp_path: pathlib.Path, hold: "_Hold", second: str, refused: bool
) -> None:
    """`cpe` is held from ``mk``, whose `__init__` extends its path over ``libb``, and `cpe.ns`
    has a portion in each. The run removes `mk/cpe/__init__.py`: a worker imports `cpe` from
    ``libb``. Where that `__init__` extends its path too, back over ``mk``, the worker's `cpe.ns`
    keeps both portions and no check refuses; where it is plain, `cpe.ns` has one, and every
    check refuses."""
    root = tmp_path.resolve()
    _layout(
        root,
        {
            "mk/cpe/__init__.py": _EXTENDING,
            "mk/cpe/ns/": "",
            "libb/cpe/__init__.py": second,
            "libb/cpe/ns/": "",
        },
    )
    hold([str(root / "mk"), str(root / "libb")], ["cpe", "cpe.ns"])
    writes = _Writes(root)
    writes.removed("mk/cpe/__init__.py")

    assert _three("cpe.ns", writes) == (refused, refused, refused)


@pytest.mark.parametrize(
    ("init", "refused"),
    [
        pytest.param(_EXTENDING, False, id="CPN-extending-init-into-a-namespace-parent"),
        pytest.param(_PLAIN, True, id="CPN0-plain-init"),
    ],
)
def test_an_init_written_into_a_held_namespace_parent_is_run_as_a_worker_runs_it(
    tmp_path: pathlib.Path, hold: "_Hold", init: str, refused: bool
) -> None:
    """Namespace packages `cpf` and `cpf.sub` are held with portions in ``liba`` and ``mk``.
    The run restores `mk/cpf/__init__.py`, so a worker imports `cpf` as a regular package. Where
    that `__init__` extends its path over ``liba``, the worker's `cpf.sub` keeps both portions
    and no check refuses; where it is plain, `cpf.sub` has one, and every check refuses."""
    root = tmp_path.resolve()
    _layout(root, {"liba/cpf/sub/": "", "mk/cpf/sub/": ""})
    hold([str(root / "liba"), str(root / "mk")], ["cpf", "cpf.sub"])
    writes = _Writes(root)
    writes.file("mk/cpf/__init__.py", init)

    assert _three("cpf.sub", writes) == (refused, refused, refused)


@pytest.mark.parametrize(
    "spelling",
    [
        pytest.param("./a", id="CPD-relative-entry-with-a-dot"),
        pytest.param("{root}/./a", id="CPDA-absolute-entry-with-a-dot"),
        pytest.param("a", id="CPD0-relative-entry"),
    ],
)
def test_a_parent_init_is_read_as_written_whatever_the_entry_spelling(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, hold: "_Hold", spelling: str
) -> None:
    """PI1's shape: `cpg`'s `__init__` in ``a`` extends its path over ``a`` and ``b``, and the run
    restores it plain, so a worker's `cpg.ns` has one portion and every check refuses, whether
    the search path spells ``a`` with a `.` component or not."""
    root = tmp_path.resolve()
    _layout(root, {"a/cpg/__init__.py": _EXTENDING, "a/cpg/ns/": "", "b/cpg/ns/": ""})
    monkeypatch.chdir(root)
    hold([spelling.format(root=root), str(root / "b")], ["cpg", "cpg.ns"])
    writes = _Writes(root)
    writes.file("a/cpg/__init__.py", _PLAIN)

    assert _three("cpg.ns", writes) == (True, True, True)


@pytest.mark.parametrize("write", ["init", "removed", "added", "portion", "pkg", "untouched"])
def test_a_confirmed_imports_actual_reads_invalidate_fingerprint_reuse(
    tmp_path: pathlib.Path, hold: "_Hold", write: str
) -> None:
    """A disk check confirms the two held `cph.ns` portions. Its evidence includes the parent
    initializer and every directory or `.pkg` file its import actually consults. A restore,
    removal or edit of one rejects that evidence through the view and after the disk write,
    while an unrelated removal keeps it; the worker's spec-list origin remains unchanged."""
    root = tmp_path.resolve()
    _layout(
        root,
        {
            "a/cph/__init__.py": _EXTENDING,
            "a/cph/ns/": "",
            "b/cph/__init__.py": _EXTENDING,
            "b/cph/ns/": "",
            "c/": "",
            "d/cph/ns/": "",
            "other.txt": "other\n",
        },
    )
    hold([str(root / entry) for entry in ("a", "b", "c")], ["cph", "cph.ns"])
    with fingerprint.stage_fingerprint_scope("p/s", None) as scope:
        loaded_source.check_worker_imports({"module:cph.ns": ""}, ())
    evidence = scope["source_evidence"]
    assert evidence.reusable()
    writes = _Writes(root)
    if write == "init":
        writes.file("a/cph/__init__.py", _PLAIN)
    elif write == "removed":
        writes.removed("b/cph/__init__.py")
    elif write == "added":
        writes.file("c/cph/__init__.py", _PLAIN)
    elif write == "portion":
        writes.directory("c/cph", "ns/m.py", _PLAIN)
    elif write == "pkg":
        writes.file("a/cph.pkg", f"{root / 'd' / 'cph'}\n")
    else:
        writes.removed("other.txt")
    before = evidence.holds_through(writes.foresee())
    writes.run()
    assert (before, evidence.reusable()) == (write == "untouched", write == "untouched")


_STARTUP_HOOK = """\
import importlib.machinery
import importlib.util
import sys

entry = {entry!r}
package = {package!r}
kind = {kind!r}

class Finder:
    def find_spec(self, fullname, target=None):
        if fullname not in ("cps", "cps.child"):
            return None
        is_package = fullname == "cps"
        file = package + ("/__init__.custom" if is_package else "/child.custom")
        return importlib.util.spec_from_file_location(
            fullname, file,
            loader=importlib.machinery.SourceFileLoader(fullname, file),
            submodule_search_locations=[package] if is_package else None,
        )

def hook(path):
    if path not in (entry, package):
        raise ImportError(path)
    if kind == "other-finder":
        return Finder()
    return importlib.machinery.FileFinder(
        path, (importlib.machinery.SourceFileLoader, [".custom"])
    )

if kind != "default":
    sys.path_hooks.insert(0, hook)
    sys.path_importer_cache.pop(entry, None)
    sys.path_importer_cache.pop(package, None)
"""


def _helper_startup_hook(
    monkeypatch: pytest.MonkeyPatch, root: pathlib.Path, finder: str
) -> pathlib.Path:
    """`a/cps` with plain `__init__.custom` and `child.custom` under ``root``, and `b/cps/child.py`;
    a `sitecustomize` every interpreter this test starts runs, which, but for the ``default``
    `finder`, puts first in `sys.path_hooks` a hook for ``a`` and ``a/cps`` making Python's own
    `FileFinder` loading only `.custom` files (``custom-suffix``) or a finder of its own
    (``other-finder``); ``a`` first on this process's `sys.path`. The package directory."""
    entry = root / "a"
    package = entry / "cps"
    _layout(
        root,
        {"a/cps/__init__.custom": _PLAIN, "a/cps/child.custom": _PLAIN, "b/cps/child.py": _PLAIN},
    )
    startup = root / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        _STARTUP_HOOK.format(entry=str(entry), package=str(package), kind=finder)
    )
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join(filter(None, (str(startup), os.environ.get("PYTHONPATH"))))
    )
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "path", [str(entry), *sys.path])
    return package


def _helper_init(root: pathlib.Path) -> str:
    """An `__init__` that sets its package's path to `b/cps` under ``root``."""
    return f"__path__ = [{str(root / 'b' / 'cps')!r}]\n"


@pytest.mark.parametrize("finder", ["custom-suffix", "other-finder", "default"])
def test_a_confirming_child_uses_the_path_hook_installed_at_its_startup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, finder: str
) -> None:
    """Only the child installs the hook. Its custom finder ignores a restored `.py` initializer;
    the default finder runs it and follows its path to the other child module."""
    root = tmp_path.resolve()
    package = _helper_startup_hook(monkeypatch, root, finder)
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    init = _helper_init(root).encode()
    digest = xxhash.xxh64(init).hexdigest()
    held = root / "objects" / digest
    held.parent.mkdir()
    held.write_bytes(init)
    records = {
        str(package / "__init__.py"): restored_records.record(
            0o100444, restored_records.file_payload(digest, str(held))
        )
    }

    reported, failure = loaded_source._confirm(
        ["cps.child", "cps.missing"], view_finder.OverlayRecords(records, (), None), None
    )

    assert failure is None
    child = root / "b" / "cps" / "child.py" if finder == "default" else package / "child.custom"
    assert reported == {
        "cps.child": (("file", str(child)), False),
        "cps.missing": (None, False),
    }


@pytest.mark.parametrize(
    ("finder", "refused"),
    [
        pytest.param("custom-suffix", False, id="CPH1-custom-suffix-finder-at-startup"),
        pytest.param("default", True, id="CPH0-default-finder"),
    ],
)
def test_a_stage_is_refused_as_the_path_hook_installed_at_a_workers_startup_finds_its_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, finder: str, refused: bool
) -> None:
    """The program holds `cps.child` from `a/cps/child.custom`; `a/cps/child.py` stands beside
    it, so the prediction in this process, which has no startup hook, places a worker's module
    elsewhere and confirms it. The run restores `a/cps/__init__.py`, setting the package's path
    to `b/cps`. A worker whose startup hook makes a `.custom`-only finder for `a` never runs that
    file and imports the held module: the stage is allowed. With the default finder the worker
    runs it and imports `b/cps/child.py`: the stage is refused."""
    root = tmp_path.resolve()
    package = _helper_startup_hook(monkeypatch, root, finder)
    (package / "child.py").write_text(_PLAIN)
    held = importlib.util.spec_from_file_location(
        "cps.child",
        package / "child.custom",
        loader=importlib.machinery.SourceFileLoader("cps.child", str(package / "child.custom")),
    )
    assert held is not None and held.loader is not None
    module = importlib.util.module_from_spec(held)
    held.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "cps.child", module)
    monkeypatch.setattr(loaded_source, "_held", {"cps.child": module})
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    monkeypatch.setattr(loaded_source, "_confirmed_held", type(loaded_source._confirmed_held)())
    writes = _Writes(root)
    writes.file("a/cps/__init__.py", _helper_init(root))

    assert _refused("cps.child", writes.foresee()) is refused


def _helper_zip(archive: pathlib.Path, members: dict[str, str]) -> None:
    """Write ``members`` stored into the zip ``archive``, each with one fixed time, so a member
    written again with the same text keeps the same table entry and offset."""
    with zipfile.ZipFile(archive, "w") as written:
        for name, text in members.items():
            written.writestr(zipfile.ZipInfo(name, (2020, 1, 2, 3, 4, 6)), text)


@pytest.mark.parametrize(
    ("change", "differs"),
    [
        pytest.param("member", True, id="member-bytes"),
        pytest.param("added", True, id="member-added-after"),
        pytest.param(None, False, id="unchanged-control"),
    ],
)
def test_a_kept_confirmation_replays_the_archive_read_its_child_made(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    change: str | None,
    differs: bool,
) -> None:
    """`zpk` is a package in a zip archive the run does not touch, so the confirming child
    imports it through zipimport's own finder and loader, as a worker does, and records the
    archive's bytes. The kept confirmation is reused while that read replays to the same bytes.
    New bytes of `__init__.py`, or a member added after the others, change them, and the child
    is asked again; it answers the same origin."""
    archive = tmp_path.resolve() / "lib.zip"
    members = {"zpk/__init__.py": "VALUE = 1\n", "zpk/mod.py": _PLAIN}
    _helper_zip(archive, members)
    monkeypatch.setattr(sys, "path", [str(archive), *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    started = mocker.spy(subprocess, "run")

    first, failure = loaded_source._confirm(
        ["zpk.mod"], view_finder.OverlayRecords({}, (), None), None
    )
    assert failure is None
    assert first == {"zpk.mod": (("file", str(archive / "zpk" / "mod.py")), False)}
    (kept,) = loaded_source._confirmed.values()
    assert ("bytes", str(archive)) in {(op, key) for op, key, _answer in kept.reads}
    if change == "member":
        _helper_zip(archive, {**members, "zpk/__init__.py": "VALUE = 2\n"})
    elif change == "added":
        _helper_zip(archive, {**members, "zpk/extra.py": _PLAIN})

    replayed = any(
        fingerprint.import_read(op, key) != answer
        for op, key, answer in kept.reads
        if (op, key) == ("bytes", str(archive))
    )
    again, failure = loaded_source._confirm(
        ["zpk.mod"], view_finder.OverlayRecords({}, (), None), None
    )

    assert replayed is differs
    assert failure is None
    assert again == first
    assert started.call_count == (1 if change is None else 2)


def _helper_report_here(args: list[str], **_options: object) -> subprocess.CompletedProcess[bytes]:
    """`subprocess.run` of the confirming interpreter, made in this process: the reporter it
    runs (`import_origin.report_worker_origins`), given its stdin with the bounds dropped (an
    interpreter that imports every package itself takes none) and its report descriptor, asked
    to import in this process (`import_origin.HERE`)."""
    fields = cast("bytes", _options["input"]).split(b"\0")
    count = int(fields[0])
    del fields[count + 1 : count + 1 + len(import_origin.deadline_fields(0.0))]
    stdin = os.fsencode(import_origin.HERE + "\0") + b"\0".join(fields)
    held_path, held_stdin = list(sys.path), sys.stdin
    sys.stdin = io.TextIOWrapper(io.BytesIO(stdin))
    try:
        import_origin.report_worker_origins(
            os.dup(int(args[args.index(import_origin.__file__) + 1])),
            restored_load,
            restored_records,
            path_walk,
            restored_archive,
            origin_processes,
        )
    finally:
        sys.path = held_path
        sys.stdin = held_stdin
    return subprocess.CompletedProcess(args, 0, b"", b"")


def _helper_confirmed(
    name: str,
) -> "tuple[dict[str, tuple[import_origin.Origin | None, bool]], str | None]":
    """A worker's place of module `name`, predicted where the stage reads the workspace, then
    confirmed by an interpreter given the records of that view."""
    foresee = fingerprint.scope_foresee()
    with contextlib.ExitStack() as scratch:
        records = view_finder.overlay_records(foresee, scratch)
        loaded_source.worker_origin(name)
        return loaded_source._confirm([name], records, foresee)


@pytest.mark.parametrize(
    "suffix",
    [
        pytest.param(importlib.machinery.EXTENSION_SUFFIXES[0], id="FX1-restored-extension"),
        pytest.param(".py", id="FX0-restored-source"),
    ],
)
def test_a_restored_module_file_takes_one_confirming_interpreter(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture", suffix: str
) -> None:
    """A restore leaves `vr_fastmod` as an extension module, or as a source file, which a
    worker would import and the confirming interpreter locates. The parent's lookup through the
    view and the interpreter's read one answer for its bytes, its object's digest, so the
    fingerprint is computed once and one interpreter confirms it."""
    root = tmp_path.resolve()
    project = root / "proj"
    project.mkdir()
    writes = _Writes(root)
    writes.file(f"proj/vr_fastmod{suffix}", "\x7fELF not a real extension, never loaded\n")
    monkeypatch.setattr(sys, "path", [str(project), *sys.path])
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    path_finder = importlib.machinery.PathFinder
    monkeypatch.setattr(
        path_finder, "_path_importer_cache", vars(path_finder)["_path_importer_cache"]
    )
    monkeypatch.setattr(pkgutil, "extend_path", pkgutil.extend_path)
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    started = mocker.patch.object(subprocess, "run", autospec=True, side_effect=_helper_report_here)

    with fingerprint.stage_fingerprint_scope("p/s", writes.foresee()):
        (reported, failure), _evidence = fingerprint.until_current(
            functools.partial(_helper_confirmed, "vr_fastmod")
        )

    assert failure is None
    assert reported == {"vr_fastmod": (("file", str(project / f"vr_fastmod{suffix}")), False)}
    assert started.call_count == 1


def _helper_linked_init(
    root: pathlib.Path, writes: _Writes, mode: config.CheckoutMode
) -> tuple[str, str]:
    """`proj/vr_li/__init__.py`, beside `mod.py` on the disk, checked out as ``mode``; the search
    path entry and the module a worker imports."""
    _layout(root, {"proj/vr_li/mod.py": _PLAIN})
    writes.checked_out("proj/vr_li/__init__.py", _PLAIN.encode(), mode)
    return str(root / "proj"), "vr_li.mod"


def _helper_linked_pkg(
    root: pathlib.Path, writes: _Writes, mode: config.CheckoutMode
) -> tuple[str, str]:
    """`proj/vr_lp.pkg`, checked out as ``mode``, naming `extra/vr_lp`, which holds `mod.py`, for
    package `proj/vr_lp`, whose `__init__` extends its path (`pkgutil.extend_path`)."""
    _layout(root, {"proj/vr_lp/__init__.py": _EXTENDING, "extra/vr_lp/mod.py": _PLAIN})
    writes.checked_out("proj/vr_lp.pkg", f"{root / 'extra' / 'vr_lp'}\n".encode(), mode)
    return str(root / "proj"), "vr_lp.mod"


def _helper_linked_archive(
    root: pathlib.Path, writes: _Writes, mode: config.CheckoutMode
) -> tuple[str, str]:
    """`proj/lib.zip`, an entry of the search path holding package `vr_lz`, checked out as
    ``mode``."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        archive.writestr("vr_lz/__init__.py", _PLAIN)
        archive.writestr("vr_lz/mod.py", _PLAIN)
    _layout(root, {"proj/": ""})
    writes.checked_out("proj/lib.zip", held.getvalue(), mode)
    return str(root / "proj" / "lib.zip"), "vr_lz.mod"


def _helper_linked_tree(
    root: pathlib.Path, writes: _Writes, mode: config.CheckoutMode
) -> tuple[str, str]:
    """Package `proj/vr_lt`, holding `__init__.py` and `mod.py`, checked out as ``mode``: one
    symlink to the cache's whole tree of it, or each file copied."""
    _layout(root, {"proj/": ""})
    writes.checked_out_tree(
        "proj/vr_lt", {"__init__.py": _PLAIN.encode(), "mod.py": _PLAIN.encode()}, mode
    )
    return str(root / "proj"), "vr_lt.mod"


_LINKED = config.CheckoutMode.SYMLINK


@pytest.mark.parametrize(
    ("place", "mode"),
    [
        pytest.param(_helper_linked_init, _LINKED, id="LS-package-init-linked"),
        pytest.param(_helper_linked_init, config.CheckoutMode.COPY, id="LS-package-init-copied"),
        pytest.param(_helper_linked_pkg, _LINKED, id="LP-pkg-file-linked"),
        pytest.param(_helper_linked_archive, _LINKED, id="LZ-search-path-archive-linked"),
        pytest.param(_helper_linked_tree, _LINKED, id="LT-package-directory-linked"),
    ],
)
def test_a_file_a_restore_links_to_a_standing_object_takes_one_confirming_interpreter(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    place: "Callable[[pathlib.Path, _Writes, config.CheckoutMode], tuple[str, str]]",
    mode: config.CheckoutMode,
) -> None:
    """A restore leaves a file the confirming interpreter reads to import a package as a symlink
    to its object, which the cache holds (a cache on another device takes the symlink
    checkout): the package's `__init__` (a copy, as the control), a `.pkg` file its
    `pkgutil.extend_path` reads, an archive on the search path, or the package's directory as one
    link to the cache's whole tree. The interpreter reads a linked file's bytes on the disk, where
    the object stands, and the parent's read of that fact gives the same bytes, so one
    interpreter confirms the module, at the place a confirmation on the disk the run leaves
    gives."""
    root = tmp_path.resolve()
    writes = _Writes(root)
    entry, name = place(root, writes, mode)
    monkeypatch.setattr(sys, "path", [entry, *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    started = mocker.spy(subprocess, "run")
    confirmed = functools.partial(_helper_confirmed, name)

    with fingerprint.stage_fingerprint_scope("p/s", writes.foresee()):
        (predicted, failure), _evidence = fingerprint.until_current(confirmed)
    interpreters = started.call_count
    writes.run()
    with fingerprint.stage_fingerprint_scope("p/s", None):
        (ran, ran_failure), _evidence = fingerprint.until_current(confirmed)

    origin = ran[name][0]
    assert (failure, ran_failure) == (None, None)
    assert origin is not None and origin[0] == "file", ran
    assert predicted == ran
    assert interpreters == 1
